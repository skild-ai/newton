# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Compact contact rows for the sparse direct closure solve (``closure_direct_contacts="elim"``).

The contact rows' responses ``Y = K^-1 J^T`` come from the closure factor, refined
``closure_direct_contact_refinements`` times toward the response with the closures held exactly, so a contact
impulse moves the velocity along the closures' constraint manifold; the closure rows are not swept again, but the
sweep adds the closures' reaction to their impulses (``-W J_c dv``, or ``-W J_c sum_r cZ_r dlambda_r`` for refined
responses, see :func:`get_compact_pgs_kernel`). Only the contact and friction rows are stored, in a compact layout:

- ``J`` on its support. A contact row on body ``b`` is nonzero only on ``b``'s DOF root path, so it is stored by depth
  from the path's deepest DOF ``h``: ``cJ[w, r, s]`` is ``J`` at the ``s``-th ancestor of ``h`` (``s < na[h]``). The
  row's head ``chead[w, r]`` packs ``h + 1`` per side (16 bits each); side b is stored at depth offset ``KZ`` only
  when two bodies of the articulation can collide (self-contact), so ground contacts cost ``KZ`` floats per row.
- ``Y`` dense over the world's DOFs, ``cY[w, r, :]``: ``K^-1`` couples every DOF of a loop-connected articulation
  (the measured fill of a contact response is all of them).

Rows are indexed by ``r = slot - cbase[w]``, the slot past the world's closure rows, with capacity the contact-row
budget ``M_D`` minus the closure rows. Every offset is 64-bit. Row order is Steel's ordered (sorted) contact rows,
so it is deterministic; the kernels here use no atomics on the data path.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import warp as wp

from ...core.types import MAXVAL
from ...geometry.flags import ShapeFlags
from .closure_direct_sparse import CLOSURE_FLOATS, WARP_STATIC_SMEM, smem_limit
from .friction import FRICTION_PAIR_CUDA, contact_pair_reversed, contact_tangent_basis
from .friction_patches import WARP_DETERMINISM_OFF, FrictionPatches
from .kernels import (
    PGS_CONSTRAINT_TYPE_CONTACT,
    PGS_CONSTRAINT_TYPE_FRICTION,
    PGS_CONSTRAINT_TYPE_JOINT_LIMIT,
    PGS_CONSTRAINT_TYPE_MIMIC,
    ROW_SLOTS_COUNT,
    SweepField,
    _contact_points_world,
    contact_restitution_fires,
    contact_row_points,
    joint_limit_effective_gap,
    reserve_world_rows,
    warp_momentum,
)

wp.set_module_options({"enable_backward": False, **WARP_DETERMINISM_OFF})

# status entries written here (DirectSparseBuffers.status): rows past the compact capacity, self-contact sides
# dropped because the layout stores one side, rows of other types in the contact range.
STATUS_COMPACT_OVERFLOW = 4
STATUS_COMPACT_SIDE = 5
STATUS_COMPACT_TYPE = 6

# Worlds per warp of the compact contact sweep (``closure_compact_worlds_per_warp``): 32 / G lanes per world.
WORLDS_PER_WARP_CHOICES = (1, 2, 4, 8, 16, 32)
# Shared memory a block may declare statically [bytes]; the sweep's arrays are static.
STATIC_SMEM_LIMIT = 48 * 1024
# The automatic choice (see :func:`auto_worlds_per_warp`), fit on an RTX PRO 6000 Blackwell (188 SMs).
AUTO_MAX_WORLDS_PER_WARP = 8
AUTO_MIN_LANES = 4
AUTO_DOFS_PER_LANE = 4
AUTO_WARPS_PER_SM = 20
# Packing may not leave fewer than AUTO_MIN_RESIDENT_WARPS of the sweep's one-warp blocks resident per SM, so each
# doubling of G at least multiplies the resident worlds by 2 * 18 / 24 = 1.5. The residency model is sm_120's: at most
# 24 blocks, 100 KiB of shared memory per SM, 1 KiB reserved per block, 128-byte allocation granularity.
AUTO_MIN_RESIDENT_WARPS = 18
SM_MAX_BLOCKS = 24
SM_SHARED_MEMORY = 100 * 1024
SM_SMEM_PER_BLOCK_RESERVED = 1024
SM_SMEM_GRANULARITY = 128


def sweep_smem_bytes(D: int, C: int, G: int) -> int:
    """Shared memory [bytes] of one compact sweep block: velocity, impulses and row metadata of each of its worlds."""
    return 4 * G * (D + 2 * C)


def resident_sweep_warps(D: int, C: int, G: int) -> int:
    """One-warp sweep blocks of ``G`` worlds that the shared memory of one SM holds at once (at most ``SM_MAX_BLOCKS``).

    Registers can lower it further (the sweep uses 72 to 96 per thread, 20 to 24 blocks on sm_120); they are only
    known once the kernel is compiled, so the automatic choice counts shared memory alone.
    """
    smem = -(-sweep_smem_bytes(D, C, G) // SM_SMEM_GRANULARITY) * SM_SMEM_GRANULARITY
    return min(SM_MAX_BLOCKS, SM_SHARED_MEMORY // (smem + SM_SMEM_PER_BLOCK_RESERVED))


def auto_worlds_per_warp(D: int, C: int, W: int, sm_count: int) -> int:
    """Worlds per warp of the compact sweep when ``closure_compact_worlds_per_warp`` is ``"auto"``.

    One world per warp leaves most lanes idle on a small mechanism, but it gives each world the shortest sweep. Packing
    pays only once the warps no longer fit on the device at once, so G stays 1 up to ``AUTO_WARPS_PER_SM`` worlds per
    SM and then doubles until the packed warps fit, within three caps: at most ``AUTO_MAX_WORLDS_PER_WARP`` worlds, at
    least ``max(AUTO_MIN_LANES, D / AUTO_DOFS_PER_LANE)`` lanes per world, and at least ``AUTO_MIN_RESIDENT_WARPS``
    packed blocks resident per SM (:func:`resident_sweep_warps`). The block's shared memory grows with G and the
    contact-row capacity ``C``; once it limits the resident blocks, packing trades warps for worlds, and that pays only
    while each doubling still raises the resident worlds by half.

    Args:
        D: DOFs of the articulation.
        C: Contact-row capacity per world.
        W: Number of worlds.
        sm_count: Streaming multiprocessors of the device (0 if unknown: no packing).
    """
    if sm_count <= 0:
        return 1
    G = 1
    while (
        -(-W // G) > AUTO_WARPS_PER_SM * sm_count
        and 2 * G <= AUTO_MAX_WORLDS_PER_WARP
        and 32 // (2 * G) >= max(AUTO_MIN_LANES, D / AUTO_DOFS_PER_LANE)
        and resident_sweep_warps(D, C, 2 * G) >= AUTO_MIN_RESIDENT_WARPS
    ):
        G *= 2
    return G


def worlds_per_warp(D: int, C: int, W: int, device, request: int | str = "auto") -> int:
    """Worlds per warp of the compact sweep: ``request``, or the :func:`auto_worlds_per_warp` choice.

    The block's shared memory (:func:`sweep_smem_bytes`) must fit the device's per-block limit and the static limit;
    the automatic choice halves G until it does, an explicit G that does not fit raises :class:`ValueError`.
    """
    if request == "auto":
        G = auto_worlds_per_warp(D, C, W, int(getattr(device, "sm_count", 0) or 0)) if device.is_cuda else 1
        explicit = False
    else:
        G, explicit = int(request), True
        if G not in WORLDS_PER_WARP_CHOICES:
            raise ValueError(f"closure_compact_worlds_per_warp must be 'auto' or one of {WORLDS_PER_WARP_CHOICES}")
    if not device.is_cuda:
        return G
    budget = min(smem_limit(device), STATIC_SMEM_LIMIT - WARP_STATIC_SMEM)
    while G > 1 and sweep_smem_bytes(D, C, G) > budget:
        if explicit:
            raise ValueError(
                f"closure_compact_worlds_per_warp={G}: the compact contact sweep needs {sweep_smem_bytes(D, C, G)} "
                f"bytes of shared memory for {G} worlds of {D} DOFs and {C} contact rows, but {device} allows {budget}"
            )
        G //= 2
    return G


def self_contacts_possible(solver, art: int) -> bool:
    """Whether two shapes on different bodies of articulation ``art`` can collide (groups and filter pairs)."""
    model = solver.model
    if model.shape_count == 0:
        return False
    shape_body = model.shape_body.numpy()
    flags = model.shape_flags.numpy()
    group = model.shape_collision_group.numpy()
    body_art = solver._body_to_articulation.numpy()
    on_body = shape_body >= 0
    sel = np.flatnonzero(
        on_body
        & (body_art[np.maximum(shape_body, 0)] == art)
        & ((flags & int(ShapeFlags.COLLIDE_SHAPES)) != 0)
        & (group != 0)
    )
    if len(sel) < 2:
        return False
    g, b = group[sel].astype(np.int64), shape_body[sel]
    # Distinct groups (or a positive group shared) are the only candidates; one negative group never self-collides.
    if len(np.unique(g)) == 1 and g[0] < 0:
        return False
    i, j = np.triu_indices(len(sel), 1)
    gi, gj = g[i], g[j]
    collide = np.where(gi > 0, (gi == gj) | (gj < 0), np.where(gj > 0, True, gi != gj)) & (b[i] != b[j])
    pairs = np.stack([sel[i[collide]], sel[j[collide]]], axis=1).astype(np.int64)
    if len(pairs) == 0:
        return False
    filtered = model.shape_collision_filter_pairs.mask_pairs(pairs)
    return bool((~filtered).any())


@wp.func
def _compact_side_walk(
    world: int,
    rc: int,
    offset: int,
    body: int,
    sign: float,
    point_world: wp.vec3,
    origin: wp.vec3,
    direction: wp.vec3,
    dof_start: int,
    n_dofs: int,
    head: int,
    body_to_joint: wp.array[int],
    joint_ancestor: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_S_s: wp.array[wp.spatial_vector],
    na: wp.array[int],
    cJ: wp.array3d[float],
):
    """Write one side of a row by depth along the root path of its head DOF ``head`` (local)."""
    point_rel = point_world - origin
    depth = na[head]
    curr_joint = body_to_joint[body]
    while curr_joint >= 0:
        for global_dof in range(joint_qd_start[curr_joint], joint_qd_start[curr_joint + 1]):
            local = global_dof - dof_start
            if local >= 0 and local < n_dofs:
                S = joint_S_s[global_dof]
                v = wp.vec3(S[0], S[1], S[2]) + wp.cross(wp.vec3(S[3], S[4], S[5]), point_rel)
                cJ[world, rc, offset + depth - na[local]] = sign * wp.dot(direction, v)
        curr_joint = joint_ancestor[curr_joint]


@wp.func
def _compact_head(
    body: int,
    dof_start: int,
    n_dofs: int,
    body_to_joint: wp.array[int],
    joint_ancestor: wp.array[int],
    joint_qd_start: wp.array[int],
):
    """Deepest local DOF on the root path of ``body`` (the last DOF of the first joint with DOFs), or -1."""
    curr_joint = body_to_joint[body]
    while curr_joint >= 0:
        last = joint_qd_start[curr_joint + 1] - 1 - dof_start
        if joint_qd_start[curr_joint + 1] > joint_qd_start[curr_joint] and last >= 0 and last < n_dofs:
            return last
        curr_joint = joint_ancestor[curr_joint]
    return -1


@wp.kernel
def ds_compact_contact_rows(
    contact_count: wp.array[int],
    total_num_threads: int,
    contact_point0: wp.array[wp.vec3],
    contact_point1: wp.array[wp.vec3],
    contact_normal: wp.array[wp.vec3],
    contact_shape0: wp.array[int],
    contact_shape1: wp.array[int],
    contact_thickness0: wp.array[float],
    contact_thickness1: wp.array[float],
    contact_world: wp.array[int],
    contact_slot: wp.array[int],
    contact_art_a: wp.array[int],
    contact_art_b: wp.array[int],
    contact_path: wp.array[int],
    contact_slots_needed: wp.array[int],
    art_dof_start: wp.array[int],
    articulation_origin: wp.array[wp.vec3],
    body_to_joint: wp.array[int],
    joint_ancestor: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_S_s: wp.array[wp.spatial_vector],
    shape_body: wp.array[int],
    body_q: wp.array[wp.transform],
    friction_patches: FrictionPatches,
    contact_shared_anchor: int,
    contact_friction_shared_anchor: int,
    cbase: wp.array[int],
    na: wp.array[int],
    n_dofs: int,
    capacity: int,
    side_stride: int,
    two_sided: int,
    # outputs
    cJ: wp.array3d[float],
    chead: wp.array2d[int],
    status: wp.array[int],
):
    """Build each dense contact's rows in the compact layout: ``J`` by depth along each side's root path."""
    total_contacts = wp.min(contact_count[0], contact_point0.shape[0])
    for c in range(wp.tid(), total_contacts, total_num_threads):
        if contact_path[c] != 0:
            continue
        slot = contact_slot[c]
        if slot < 0:
            continue
        world = contact_world[c]
        rc0 = slot - cbase[world]
        art_a = contact_art_a[c]
        art_b = contact_art_b[c]
        normal = -contact_normal[c]
        shape_a = contact_shape0[c]
        shape_b = contact_shape1[c]
        body_a = -1
        body_b = -1
        if shape_a >= 0:
            body_a = shape_body[shape_a]
        if shape_b >= 0:
            body_b = shape_body[shape_b]
        point_a_world, point_b_world = _contact_points_world(
            c, body_a, body_b, normal, contact_point0, contact_point1, contact_thickness0, contact_thickness1, body_q
        )
        t0, t1 = contact_tangent_basis(normal, contact_pair_reversed(shape_body, shape_a, shape_b))
        normal_point_a, normal_point_b = contact_row_points(
            c, 0, point_a_world, point_b_world, contact_shared_anchor, contact_friction_shared_anchor, friction_patches
        )
        friction_point_a, friction_point_b = contact_row_points(
            c, 1, point_a_world, point_b_world, contact_shared_anchor, contact_friction_shared_anchor, friction_patches
        )
        # Heads of both sides (local DOFs); a side off the articulation or without DOFs stores nothing.
        head_a = int(-1)
        head_b = int(-1)
        if art_a >= 0 and body_a >= 0:
            head_a = _compact_head(body_a, art_dof_start[art_a], n_dofs, body_to_joint, joint_ancestor, joint_qd_start)
        if art_b >= 0 and body_b >= 0:
            head_b = _compact_head(body_b, art_dof_start[art_b], n_dofs, body_to_joint, joint_ancestor, joint_qd_start)
        if head_a >= 0 and head_b >= 0 and two_sided == 0:
            # The layout was sized for one side per row (no self-collisions expected): drop side b, flag it.
            wp.atomic_add(status, STATUS_COMPACT_SIDE, 1)
            head_b = -1
        row_count = contact_slots_needed[c]
        for row in range(row_count):
            rc = rc0 + row
            if rc < 0 or rc >= capacity:
                wp.atomic_add(status, STATUS_COMPACT_OVERFLOW, 1)
                continue
            direction = normal
            pa = normal_point_a
            pb = normal_point_b
            if row == 1:
                direction = t0
                pa = friction_point_a
                pb = friction_point_b
            elif row == 2:
                direction = t1
                pa = friction_point_a
                pb = friction_point_b
            stored = int(0)
            packed = int(0)
            if head_a >= 0:
                _compact_side_walk(
                    world,
                    rc,
                    0,
                    body_a,
                    1.0,
                    pa,
                    articulation_origin[art_a],
                    direction,
                    art_dof_start[art_a],
                    n_dofs,
                    head_a,
                    body_to_joint,
                    joint_ancestor,
                    joint_qd_start,
                    joint_S_s,
                    na,
                    cJ,
                )
                packed = head_a + 1
                stored = 1
            if head_b >= 0:
                _compact_side_walk(
                    world,
                    rc,
                    stored * side_stride,
                    body_b,
                    -1.0,
                    pb,
                    articulation_origin[art_b],
                    direction,
                    art_dof_start[art_b],
                    n_dofs,
                    head_b,
                    body_to_joint,
                    joint_ancestor,
                    joint_qd_start,
                    joint_S_s,
                    na,
                    cJ,
                )
                packed = packed | ((head_b + 1) << (16 * stored))
            chead[world, rc] = packed


@wp.func
def _compact_clear_row(world: int, rc: int, stride: int, cJ: wp.array3d[float]):
    for s in range(stride):
        cJ[world, rc, s] = 0.0


@wp.kernel
def ds_compact_joint_limit_rows(
    articulation_dof_start: wp.array[int],
    art_to_world: wp.array[int],
    group_to_art: wp.array[int],
    limit_q_index: wp.array[int],
    joint_limit_lower: wp.array[float],
    joint_limit_upper: wp.array[float],
    joint_q: wp.array[float],
    activation_gap: wp.array[float],
    joint_qd: wp.array[float],
    activation_speed_scale: float,
    dt: float,
    max_constraints: int,
    n_dofs: int,
    cbase: wp.array[int],
    capacity: int,
    stride: int,
    # outputs
    world_slot_counter: wp.array[int],
    world_row_type: wp.array2d[int],
    world_row_parent: wp.array2d[int],
    world_row_mu: wp.array2d[float],
    world_phi: wp.array2d[float],
    world_target_velocity: wp.array2d[float],
    row_slot_mode: int,
    element_row_cursor: wp.array[int],
    cJ: wp.array3d[float],
    chead: wp.array2d[int],
    status: wp.array[int],
):
    """``build_joint_limit_rows`` in the compact layout: each active bound is a row with head = its DOF, ``J = +-1``.

    Same candidate order (lower then upper bound of each limited DOF, in DOF order) and the same row metadata, so the
    rows are interchangeable with the dense ones; only ``J`` is stored differently (depth 0 of the DOF's own path).
    """
    group_idx = wp.tid()
    art = group_to_art[group_idx]
    world = art_to_world[art]
    dof_start = articulation_dof_start[art]
    for local_dof in range(n_dofs):
        dof = dof_start + local_dof
        q_index = limit_q_index[dof]
        if q_index < 0:
            continue
        q = joint_q[q_index]
        gap = joint_limit_effective_gap(activation_gap[dof], activation_speed_scale, dt, joint_qd[dof])
        for side in range(2):
            bound = joint_limit_lower[dof]
            phi = q - bound
            active = wp.abs(bound) < MAXVAL and q <= bound + gap
            sign = 1.0
            if side == 1:
                bound = joint_limit_upper[dof]
                phi = bound - q
                active = wp.abs(bound) < MAXVAL and q >= bound - gap
                sign = -1.0
            if not active:
                continue
            slot = reserve_world_rows(row_slot_mode, world_slot_counter, world, 1, element_row_cursor, art)
            if row_slot_mode == ROW_SLOTS_COUNT or slot >= max_constraints:
                continue
            world_row_type[world, slot] = PGS_CONSTRAINT_TYPE_JOINT_LIMIT
            world_row_parent[world, slot] = -1
            world_row_mu[world, slot] = 0.0
            world_phi[world, slot] = phi
            world_target_velocity[world, slot] = 0.0
            rc = slot - cbase[world]
            if rc < 0 or rc >= capacity:
                wp.atomic_add(status, STATUS_COMPACT_OVERFLOW, 1)
                continue
            _compact_clear_row(world, rc, stride, cJ)
            cJ[world, rc, 0] = sign
            chead[world, rc] = local_dof + 1


@wp.func
def _mimic_coefficients(
    k: int,
    mimic_equality: wp.array[int],
    mimic_owner: wp.array[int],
    equality_polycoef: wp.array2d[float],
    joint_mimic_coeffs: wp.array[wp.vec2],
):
    equality = mimic_equality[k]
    if equality >= 0:
        return wp.vec2(equality_polycoef[equality, 0], equality_polycoef[equality, 1])
    return joint_mimic_coeffs[mimic_owner[k]]


@wp.kernel
def ds_compact_mimic_rows(
    mimic_slot: wp.array[int],
    mimic_world: wp.array[int],
    mimic_local0: wp.array[int],
    mimic_local1: wp.array[int],
    mimic_depth1: wp.array[int],
    mimic_q0: wp.array[int],
    mimic_q1: wp.array[int],
    mimic_equality: wp.array[int],
    mimic_owner: wp.array[int],
    equality_polycoef: wp.array2d[float],
    joint_mimic_coeffs: wp.array[wp.vec2],
    joint_q: wp.array[float],
    cbase: wp.array[int],
    capacity: int,
    stride: int,
    side_stride: int,
    # outputs
    world_row_type: wp.array2d[int],
    world_row_parent: wp.array2d[int],
    world_row_mu: wp.array2d[float],
    world_phi: wp.array2d[float],
    world_target_velocity: wp.array2d[float],
    cJ: wp.array3d[float],
    chead: wp.array2d[int],
    status: wp.array[int],
):
    """``populate_mimic_J_for_size`` in the compact layout: ``J = e_follower - c1 e_leader``.

    The follower DOF is side a's head (depth 0). The leader is at depth ``mimic_depth1`` of the follower's path when
    it is an ancestor, else side b's head (two-sided layout).
    """
    k = wp.tid()
    slot = mimic_slot[k]
    if slot < 0:
        return
    world = mimic_world[k]
    c = _mimic_coefficients(k, mimic_equality, mimic_owner, equality_polycoef, joint_mimic_coeffs)
    world_row_type[world, slot] = PGS_CONSTRAINT_TYPE_MIMIC
    world_row_parent[world, slot] = -1
    world_row_mu[world, slot] = 0.0
    world_phi[world, slot] = joint_q[mimic_q0[k]] - c[1] * joint_q[mimic_q1[k]] - c[0]
    world_target_velocity[world, slot] = 0.0
    rc = slot - cbase[world]
    if rc < 0 or rc >= capacity:
        wp.atomic_add(status, STATUS_COMPACT_OVERFLOW, 1)
        return
    _compact_clear_row(world, rc, stride, cJ)
    cJ[world, rc, 0] = 1.0
    packed = mimic_local0[k] + 1
    depth = mimic_depth1[k]
    if depth >= 0:
        cJ[world, rc, depth] = -c[1]
    else:
        cJ[world, rc, side_stride] = -c[1]
        packed = packed | ((mimic_local1[k] + 1) << 16)
    chead[world, rc] = packed


@wp.func
def compact_row_dot(
    world: int,
    rc: int,
    chead: wp.array2d[int],
    cJ: wp.array3d[float],
    ancestors: wp.array2d[int],
    na: wp.array[int],
    side_stride: int,
    world_dof_indices: wp.array2d[int],
    velocity: wp.array[float],
):
    """Dot one compact row with a generalized velocity (global DOF indexing)."""
    packed = chead[world, rc]
    out = float(0.0)
    for side in range(2):
        head = ((packed >> (16 * side)) & 0xFFFF) - 1
        if head < 0:
            continue
        for s in range(na[head]):
            gd = world_dof_indices[world, ancestors[head, s]]
            if gd >= 0:
                out += cJ[world, rc, side * side_stride + s] * velocity[gd]
    return out


@wp.kernel
def ds_compact_contact_restitution(
    world_constraint_count: wp.array[int],
    max_constraints: int,
    cbase: wp.array[int],
    capacity: int,
    world_phi: wp.array2d[float],
    world_row_type: wp.array2d[int],
    world_target_velocity: wp.array2d[float],
    world_row_rebound_velocity: wp.array2d[float],
    world_incident_velocity: wp.array[float],
    world_dof_indices: wp.array2d[int],
    chead: wp.array2d[int],
    cJ: wp.array3d[float],
    ancestors: wp.array2d[int],
    na: wp.array[int],
    side_stride: int,
    dt: float,
    write_row_w: int,
    # in/out
    world_rhs: wp.array2d[float],
    world_row_w: wp.array2d[float],
):
    """Compact twin of ``apply_world_contact_restitution``: an impacting contact's bias becomes its rebound target."""
    world, rc = wp.tid()
    i = cbase[world] + rc
    if i >= wp.min(world_constraint_count[world], max_constraints):
        return
    if world_row_type[world, i] != PGS_CONSTRAINT_TYPE_CONTACT:
        return
    rebound_velocity = world_row_rebound_velocity[world, i]
    if rebound_velocity <= 0.0:
        return
    target_vel = world_target_velocity[world, i]
    relative_incident = (
        compact_row_dot(world, rc, chead, cJ, ancestors, na, side_stride, world_dof_indices, world_incident_velocity)
        - target_vel
    )
    if contact_restitution_fires(world_phi[world, i], relative_incident, dt):
        world_rhs[world, i] = -target_vel - rebound_velocity
        if write_row_w != 0:
            world_row_w[world, i] = 1.0


@cache
def get_compact_pgs_kernel(
    D: int,
    C: int,
    KS: int,
    KZ: int,
    NA: int,
    M_D: int,
    SIDES: int,
    KL: int,
    MAXR: int,
    KJ: int,
    CF: int,
    G: int = 1,
    NES: bool = False,
    REF: bool = False,
) -> wp.Kernel:
    """Projected Gauss-Seidel over a world's compact contact rows, ``G`` worlds per warp.

    Each world takes ``32 / G`` consecutive lanes of a one-warp block, with its own lane mask, reductions over those
    lanes only and its own slice of the shared memory, so the worlds of a warp sweep, exit early and finish
    independently. ``G = 1`` gives a world the whole warp.

    The update is the dense matrix-free sweep's for contact and friction rows (``_get_pgs_solve_mf_gs_kernel`` with
    ``friction_mode="fixed_normal"``): relaxed, regularized normal rows projected onto ``lambda >= 0``; each contact's
    tangent pair solved on the Coulomb disk of its (patch-pooled) normal load at its first tangent row; an exactly
    stationary sweep ends the launch once friction is on. ``J v`` and ``J_i Y_j`` run on the row's support, ``v += Y
    dlambda`` over the world's DOFs with the next row's ``Y`` prefetched into registers.

    The sweep's velocity change ``dv = K^-1 J_n^T lambda_n`` also loads the closure rows: with ``K = H + J_c^T W J_c``
    it splits as ``H dv = J_n^T lambda_n + J_c^T (-W J_c dv)``, so each closure row's impulse gains ``-W J_c dv``
    (from the closure solve's scaled rows ``sqrt(W) J_c`` and ``sqrt(W)``). The accumulated impulses then satisfy
    ``H (v_out - v_hat) = J^T lambda`` over all rows, which the outputs that read them (``body_parent_f``) rely on.
    With refined responses (``REF``, ``closure_direct_contact_refinements``) a row's response ``y_n`` satisfies
    ``H y_n = J_r^T - J_c^T W J_c sum_k y_k`` instead, so the closure rows gain ``-W J_c sum_r cZ_r dlambda_r`` over
    the launch's impulse changes, with ``cZ_r = sum_k y_k`` from the closure solve.
    """
    if G not in WORLDS_PER_WARP_CHOICES:
        raise ValueError(f"G must be one of {WORLDS_PER_WARP_CHOICES}, got {G}")
    L = 32 // G
    E = (D + L - 1) // L
    CONTACT = int(PGS_CONSTRAINT_TYPE_CONTACT)
    FRICTION = int(PGS_CONSTRAINT_TYPE_FRICTION)
    LIMIT = int(PGS_CONSTRAINT_TYPE_JOINT_LIMIT)
    MIMIC = int(PGS_CONSTRAINT_TYPE_MIMIC)

    def lanes(template: str) -> str:
        return "\n".join(
            template.replace("{k}", str(k)).replace("{d}", f"lane + {k * L}" if k else "lane") for k in range(E)
        )

    decl = lanes("    float pre_y{k} = 0.0f;")
    prefetch_first = lanes("        if ({d} < " + str(D) + ") pre_y{k} = Yw[{d}];")
    consume = lanes("            const float cur_y{k} = pre_y{k};")
    prefetch_next = lanes("                if ({d} < " + str(D) + ") pre_y{k} = Yn[{d}];")
    v_update = lanes("                if ({d} < " + str(D) + ") s_v[{d}] += cur_y{k} * delta_impulse;")
    side_loop = "\n".join(
        f"""        {{
            const int head = ((packed >> {16 * k}) & 0xFFFF) - 1;
            if (head >= 0) {{
                const int n = na.data[head];
                const int* apath = &ancestors.data[(size_t)head * {NA}];
                for (int s = lane; s < n; s += {L}) acc += Jr[{k * KZ} + s] * vec[apath[s]];
            }}
        }}"""
        for k in range(SIDES)
    )
    mask = "0xFFFFFFFFu" if G == 1 else f"(0x{(1 << L) - 1:X}u << (sub * {L}))"
    # nesterov_momentum: Steel's Nesterov momentum with gradient restart on the impulses and their affine velocity
    # image v = v0 + sum_r Y_r lambda_r, both kept in this world's shared memory.
    mom_decl, mom_step = warp_momentum(
        NES,
        [
            SweepField("s_lam[i]", "nc", C, True, patch_rows=("(s_meta[i] & 0xFF)", "((s_meta[{row}] >> 8) - 1)")),
            SweepField("s_v[i]", str(D), D),
        ],
        lanes=L,
        iteration="iter",
        restart="iter == friction_start_iteration",
    )
    # Refined responses: each row's impulse change over the launch replaces its impulse in s_lam, then
    # s_v = sum_r cZ_r dlambda_r replaces dv, so the closure rows' share below is -W J_c sum_r cZ_r dlambda_r.
    write_impulses = f"    for (int r = lane; r < nc; r += {L}) impulses.data[wrow + r] = s_lam[r];"
    if REF:
        write_impulses = f"""    for (int r = lane; r < nc; r += {L}) {{
        const float lam = s_lam[r];
        const float change = lam - impulses.data[wrow + r];
        impulses.data[wrow + r] = lam;
        s_lam[r] = change;
    }}
    __syncwarp(MASK);
    {{
        const float* Zw = &cZ.data[(size_t)world * {C * D}];
        for (int d = lane; d < {D}; d += {L}) {{
            float acc = 0.0f;
            for (int q = 0; q < nc; q++) acc += Zw[(size_t)q * {D} + d] * s_lam[q];
            s_v[d] = acc;
        }}
    }}"""
    snippet = f"""
#if defined(__CUDA_ARCH__)
{FRICTION_PAIR_CUDA}
    // World ``sub`` of this warp owns lanes [sub * L, sub * L + L); every sync, shuffle and ballot below stays on them.
    const int sub = threadIdx.x / {L};
    const int lane = threadIdx.x - sub * {L};
    const unsigned MASK = {mask};
    auto warp_sum = [&](float value) {{
        for (int offset = {L // 2}; offset > 0; offset >>= 1) value += __shfl_xor_sync(MASK, value, offset);
        return value;
    }};
    world = world * {G} + sub;
    if (world >= cbase.shape[0]) return;
    const int cb = cbase.data[world];
    int nc = min(constraint_count.data[world], {M_D}) - cb;
    if (nc > {C}) nc = {C};
    if (nc <= 0) return;
    const size_t wrow = (size_t)world * {M_D} + (size_t)cb;
    const float* Jw = &cJ.data[(size_t)world * {C * KS}];
    const float* Yw = &cY.data[(size_t)world * {C} * {D}];
    const int* Hw = &chead.data[(size_t)world * {C}];
    const int* dofi = &world_dof_indices.data[(size_t)world * {D}];
    __shared__ float s_v_all[{G * D}];
    __shared__ float s_lam_all[{G * C}];
    // Low byte: row type; above it, the compact parent row + 1 (0: none).
    __shared__ int s_meta_all[{G * C}];
    float* s_v = s_v_all + sub * {D};
    float* s_lam = s_lam_all + sub * {C};
    int* s_meta = s_meta_all + sub * {C};
    for (int d = lane; d < {D}; d += {L}) {{
        const int gd = dofi[d];
        s_v[d] = gd >= 0 ? v_out.data[gd] : 0.0f;
    }}
    for (int r = lane; r < nc; r += {L}) {{
        s_lam[r] = impulses.data[wrow + r];
        const int t = row_type.data[wrow + r];
        const int p = row_parent.data[wrow + r];
        const int pr = p >= cb && p - cb < nc ? p - cb : -1;
        s_meta[r] = (t & 0xFF) | ((pr + 1) << 8);
    }}
    __syncwarp(MASK);
    // J_r . vec on the row's support (vec indexed by local DOF).
    auto jdot = [&](int r, const float* vec) {{
        const int packed = Hw[r];
        const float* Jr = Jw + (size_t)r * {KS};
        float acc = 0.0f;
{side_loop}
        return warp_sum(acc);
    }};
{decl}
{mom_decl}
    for (int iter = 0; iter < iterations; iter++) {{
        int iteration_changed = 0;
{mom_step}
        {{
{prefetch_first}
        }}
        for (int i = 0; i < nc; i++) {{
{consume}
            if (i + 1 < nc) {{
                const float* Yn = Yw + (size_t)(i + 1) * {D};
{prefetch_next}
            }}
            const int meta = s_meta[i];
            const int row_type_i = meta & 0xFF;
            const int parent_idx = (meta >> 8) - 1;
            if (row_type_i != {CONTACT} && row_type_i != {FRICTION} && row_type_i != {LIMIT} && row_type_i != {MIMIC})
                continue;
            if (row_type_i == {FRICTION} && iter < friction_start_iteration) {{
                s_lam[i] = 0.0f;
                __syncwarp(MASK);
                continue;
            }}
            if (row_type_i == {FRICTION} && i != parent_idx + 1) continue;
            const float denom = diag.data[wrow + i];
            if (denom <= 0.0f && row_type_i != {FRICTION}) continue;
            const float jv = jdot(i, s_v);
            const float old_impulse = s_lam[i];
            const float residual = jv + rhs.data[wrow + i];
            const float w = regularize != 0 ? row_w.data[wrow + i] : 1.0f;
            const float delta = denom > 0.0f ? -residual / denom * w - (1.0f - w) * old_impulse : 0.0f;
            float new_impulse = old_impulse + omega * delta;
            if (row_type_i == {FRICTION}) {{
                // The first tangent row solves both tangents of its contact on the disk of the pooled normal load.
                const int sib = parent_idx + 2;
                float lambda_n = s_lam[parent_idx];
                for (int patch_row = (s_meta[parent_idx] >> 8) - 1; patch_row >= 0 && patch_row != parent_idx;
                     patch_row = (s_meta[patch_row] >> 8) - 1)
                    lambda_n += s_lam[patch_row];
                const float radius = fmaxf(row_mu.data[wrow + i] * lambda_n, 0.0f);
                const float* Ys = Yw + (size_t)sib * {D};
                // J_i . Y_sib needs Y_sib on row i's support only (local DOF indexing).
                const float sibling_residual = jdot(sib, s_v) + rhs.data[wrow + sib];
                const float cross = jdot(i, Ys);
                const float2 pair = friction_pair_candidate(denom, cross, diag.data[wrow + sib], residual,
                    sibling_residual, old_impulse, s_lam[sib], radius, omega);
                const float mag = sqrtf(pair.x * pair.x + pair.y * pair.y);
                const float scale = mag > radius ? radius / mag : 1.0f;
                new_impulse = pair.x * scale;
                const float sib_delta = pair.y * scale - s_lam[sib];
                __syncwarp(MASK);
                s_lam[sib] = pair.y * scale;
                if (sib_delta != 0.0f) {{
                    iteration_changed = 1;
                    for (int d = lane; d < {D}; d += {L}) s_v[d] += Ys[d] * sib_delta;
                }}
            }} else if (row_type_i != {MIMIC} && new_impulse < 0.0f) {{
                // Contact normal and joint-limit rows are unilateral; mimic rows are bilateral.
                new_impulse = 0.0f;
            }}
            const float delta_impulse = new_impulse - old_impulse;
            __syncwarp(MASK);
            s_lam[i] = new_impulse;
            if (delta_impulse != 0.0f) {{
                iteration_changed = 1;
{v_update}
            }}
            __syncwarp(MASK);
        }}
        if (iter >= friction_start_iteration && (__ballot_sync(MASK, iteration_changed != 0) & MASK) == 0u) break;
    }}
    // Write v and keep the sweep's velocity change dv in s_v.
    for (int d = lane; d < {D}; d += {L}) {{
        const int gd = dofi[d];
        float dv = 0.0f;
        if (gd >= 0) {{
            dv = s_v[d] - v_out.data[gd];
            v_out.data[gd] = s_v[d];
        }}
        s_v[d] = dv;
    }}
{write_impulses}
    __syncwarp(MASK);
    // The closure rows' share of the contact impulses, one row per lane: lambda_c -= W J_c dv, with sqrt(W) J_c and
    // sqrt(W) from the closure solve.
    const int kbase = world_closure_start.data[world];
    const float* Jb = &closure_J.data[(size_t)world * {KL * MAXR * KJ}];
    const float* SW = &closure_sw.data[(size_t)world * {KL * MAXR}];
    for (int i = lane; i < {KL * MAXR}; i += {L}) {{
        const int kl = i / {MAXR}, r = i - kl * {MAXR};
        const int k = kbase + kl;
        const int slot = connect_slot.data[k];
        if (r >= rows_local.data[kl] || slot < 0 || geom_closure.data[(size_t)k * {CF} + 7] == 0.0f) continue;
        const float* Jk = Jb + (size_t)i * {KJ};
        const int* sd = &sup_dof.data[kl * {KJ}];
        const int ns = sup_count.data[kl];
        float dot = 0.0f;
        for (int a = 0; a < ns; a++) dot += Jk[a] * s_v[sd[a]];
        impulses.data[(size_t)world * {M_D} + slot + r] -= SW[i] * dot;
    }}
#endif
"""

    @wp.func_native(snippet)
    def compact_pgs_native(
        world: int,
        constraint_count: wp.array[int],
        cbase: wp.array[int],
        world_dof_indices: wp.array2d[int],
        rhs: wp.array2d[float],
        diag: wp.array2d[float],
        row_type: wp.array2d[int],
        row_parent: wp.array2d[int],
        row_mu: wp.array2d[float],
        row_w: wp.array2d[float],
        chead: wp.array2d[int],
        cJ: wp.array3d[float],
        cY: wp.array3d[float],
        ancestors: wp.array2d[int],
        na: wp.array[int],
        iterations: int,
        omega: float,
        regularize: int,
        friction_start_iteration: int,
        world_closure_start: wp.array[int],
        connect_slot: wp.array[int],
        geom_closure: wp.array2d[float],
        rows_local: wp.array[int],
        sup_count: wp.array[int],
        sup_dof: wp.array[int],
        closure_J: wp.array2d[float],
        closure_sw: wp.array2d[float],
        cZ: wp.array3d[float],
        v_out: wp.array[float],
        impulses: wp.array2d[float],
    ): ...

    def compact_pgs(
        constraint_count: wp.array[int],
        cbase: wp.array[int],
        world_dof_indices: wp.array2d[int],
        rhs: wp.array2d[float],
        diag: wp.array2d[float],
        row_type: wp.array2d[int],
        row_parent: wp.array2d[int],
        row_mu: wp.array2d[float],
        row_w: wp.array2d[float],
        chead: wp.array2d[int],
        cJ: wp.array3d[float],
        cY: wp.array3d[float],
        ancestors: wp.array2d[int],
        na: wp.array[int],
        iterations: int,
        omega: float,
        regularize: int,
        friction_start_iteration: int,
        world_closure_start: wp.array[int],
        connect_slot: wp.array[int],
        geom_closure: wp.array2d[float],
        rows_local: wp.array[int],
        sup_count: wp.array[int],
        sup_dof: wp.array[int],
        closure_J: wp.array2d[float],
        closure_sw: wp.array2d[float],
        cZ: wp.array3d[float],
        v_out: wp.array[float],
        impulses: wp.array2d[float],
    ):
        world, _lane = wp.tid()
        compact_pgs_native(
            world,
            constraint_count,
            cbase,
            world_dof_indices,
            rhs,
            diag,
            row_type,
            row_parent,
            row_mu,
            row_w,
            chead,
            cJ,
            cY,
            ancestors,
            na,
            iterations,
            omega,
            regularize,
            friction_start_iteration,
            world_closure_start,
            connect_slot,
            geom_closure,
            rows_local,
            sup_count,
            sup_dof,
            closure_J,
            closure_sw,
            cZ,
            v_out,
            impulses,
        )

    name = (
        f"closure_ds_compact_pgs_{D}_{C}_{KS}_{KZ}_{NA}_{M_D}_{SIDES}_{KL}_{MAXR}_{KJ}_g{G}"
        f"{'_nes' if NES else ''}{'_ref' if REF else ''}"
    )
    compact_pgs.__name__ = name
    compact_pgs.__qualname__ = name
    return wp.kernel(enable_backward=False, module="unique", module_options=WARP_DETERMINISM_OFF)(compact_pgs)


def launch_rows(solver, state_in, state_aug, contacts, contact_build_threads: int) -> None:
    """Build the step's contact rows in the compact layout (after the contact slots are assigned)."""
    buf = solver._closure_direct_sparse
    model = solver.model
    wp.launch(
        ds_compact_contact_rows,
        dim=contact_build_threads,
        inputs=[
            (
                solver._vmm_step_contact_count(contacts)
                if getattr(solver, "_vmm_step_contact_count", None) is not None
                else contacts.rigid_contact_count
            ),
            contact_build_threads,
            contacts.rigid_contact_point0,
            contacts.rigid_contact_point1,
            contacts.rigid_contact_normal,
            contacts.rigid_contact_shape0,
            contacts.rigid_contact_shape1,
            contacts.rigid_contact_margin0,
            contacts.rigid_contact_margin1,
            solver._contact_world,
            solver._contact_slot,
            solver._contact_art_a,
            solver._contact_art_b,
            solver._contact_path,
            solver._contact_slots_needed,
            solver._articulation_dof_start,
            solver._articulation_origin,
            solver._body_to_joint,
            model.joint_ancestor,
            model.joint_qd_start,
            state_aug._joint_S_s,
            model.shape_body,
            state_in.body_q,
            solver._friction_patches.view,
            *solver._contact_anchor_args,
            buf.cbase,
            buf.na,
            buf.D,
            buf.C,
            buf.KZ,
            int(buf.sides == 2),
        ],
        outputs=[buf.cJ, buf.chead, buf.status],
        device=model.device,
    )


def launch_joint_limit_rows(solver, state_in, limit_q_index, dt: float, mode: int) -> None:
    """Joint-limit rows in the compact layout (one reservation pass of ``_reserve_rows``)."""
    buf = solver._closure_direct_sparse
    model = solver.model
    size = buf.size
    wp.launch(
        ds_compact_joint_limit_rows,
        dim=solver._n_arts_by_size[size],
        inputs=[
            solver._articulation_dof_start,
            solver._art_to_world,
            solver._group_to_art[size],
            limit_q_index,
            model.joint_limit_lower,
            model.joint_limit_upper,
            state_in.joint_q,
            solver._joint_limit_gap,
            solver._v_hat,
            solver._joint_limit_activation_speed_scale,
            float(dt),
            solver._articulation_constraint_max,
            size,
            buf.cbase,
            buf.C,
            buf.KS,
        ],
        outputs=[
            solver._slot_counter,
            solver._row_type,
            solver._row_parent,
            solver._row_mu,
            solver._phi,
            solver._target_velocity,
            mode,
            solver._row_cursor,
            buf.cJ,
            buf.chead,
            buf.status,
        ],
        device=model.device,
    )


def launch_mimic_rows(solver, state_in) -> None:
    """Mimic rows in the compact layout (``closure_direct_mimic="sweep"``)."""
    buf = solver._closure_direct_sparse
    wp.launch(
        ds_compact_mimic_rows,
        dim=solver._mimic_count,
        inputs=[
            solver._mimic_slot,
            solver._mimic_world,
            buf.mim_local0,
            buf.mim_local1,
            buf.mim_depth1,
            solver._mimic_q0,
            solver._mimic_q1,
            solver._mimic_equality,
            solver._mimic_owner,
            solver._equality_polycoef,
            solver._joint_mimic_coeffs,
            state_in.joint_q,
            buf.cbase,
            buf.C,
            buf.KS,
            buf.KZ,
        ],
        outputs=[
            solver._row_type,
            solver._row_parent,
            solver._row_mu,
            solver._phi,
            solver._target_velocity,
            buf.cJ,
            buf.chead,
            buf.status,
        ],
        device=solver.model.device,
    )


def launch_restitution(solver, dt: float) -> None:
    """Rebound targets of the impacting compact contact rows."""
    buf = solver._closure_direct_sparse
    wp.launch(
        ds_compact_contact_restitution,
        dim=(buf.W, buf.C),
        inputs=[
            solver._constraint_count,
            solver._articulation_constraint_max,
            buf.cbase,
            buf.C,
            solver._phi,
            solver._row_type,
            solver._target_velocity,
            solver._row_rebound_velocity,
            solver._v_hat,
            solver._world_dof_indices,
            buf.chead,
            buf.cJ,
            buf.ancestors,
            buf.na,
            buf.KZ,
            float(dt),
            int(solver._regularization_enabled),
        ],
        outputs=[solver._rhs, solver._row_w],
        device=solver.model.device,
    )


def launch_sweeps(solver, rhs: wp.array, iterations: int, friction_start_iteration: int) -> None:
    """Contact PGS on the compact rows after the sparse direct closure solve: ``iterations`` sweeps, friction rows
    solved from sweep ``friction_start_iteration`` on."""
    buf = solver._closure_direct_sparse
    kernel = get_compact_pgs_kernel(
        buf.D,
        buf.C,
        buf.KS,
        buf.KZ,
        buf.NA,
        buf.M_D,
        buf.sides,
        buf.KL,
        buf.MAXR,
        buf.KJ,
        CLOSURE_FLOATS,
        buf.compact_g,
        solver._nesterov_momentum,
        buf.refine > 0,
    )
    wp.launch_tiled(
        kernel,
        dim=[(buf.W + buf.compact_g - 1) // buf.compact_g],
        inputs=[
            solver._constraint_count,
            buf.cbase,
            solver._world_dof_indices,
            rhs,
            solver._diag,
            solver._row_type,
            solver._row_parent,
            solver._row_mu,
            solver._row_w,
            buf.chead,
            buf.cJ,
            buf.cY,
            buf.ancestors,
            buf.na,
            int(iterations),
            float(solver._relaxation),
            int(solver._regularization_enabled),
            int(min(friction_start_iteration, iterations)),
            *buf.closure_tables(solver),
            buf.rows_local,
            buf.sup_count,
            buf.sup_dof,
            buf.Jw,
            buf.swrow,
            buf.cZ,
        ],
        outputs=[solver._v_out, solver._impulses],
        block_dim=32,
        device=solver.model.device,
    )
