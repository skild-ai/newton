# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Matrix-free, active-set-compacted implicit PGS adjoint for differentiable Steel.

Eliminates all dense ``(worlds, rows, rows)`` allocations (``C``, ``C.grad``, ``M``) by:
1. Computing ``diag(J Y^T)`` in ``O(m * n_dofs)`` instead of dense ``C``.
2. Compacting each world to its active (non-frozen) rows ``m_act``.
3. Solving ``M_AA^T u_A = lam_bar_A`` via compact QR when ``m_act <= 128`` and via
   2x2-block-Jacobi right-preconditioned GMRES on matrix-free ``C^T q = Y (J^T q)`` when ``m_act > 128``.
4. Scattering the rank-1 ``C_bar = b_bar lam^T`` directly into ``J.grad`` and ``Y.grad`` in ``O(m * n_dofs)``.
"""

from __future__ import annotations

import warp as wp

from .differentiable_implicit import (
    LANES,
    LIMIT_ROW_HELD,
    LIMIT_ROW_INACTIVE,
    LIMIT_ROW_STUCK,
    ROW_ACTIVE,
    ROW_DRIVE,
    ROW_DRIVE_HELD,
    ROW_FROZEN,
    ROW_SLIDE_RADIAL,
    ROW_SLIDE_TANGENT,
    ROW_SPIN_SLIDE,
    ROW_SPIN_STICK,
    ROW_STICK,
    ROW_UNSUPPORTED,
    VELOCITY_LIMIT_HELD_TOLERANCE,
    _barrier,
    _immobile_held,
    _in_ring,
    _is_equality_kind,
    _solve_transposed,
    _solve_transposed_tiled,
    drive_row_bar,
    drive_row_class,
    drive_row_compliance,
    pair_first_row,
    pair_sticks,
    regularized_compliance,
    ring_load,
    spin_bound,
    spin_slide_entry,
    spin_sticks,
)
from .friction import friction_pair_candidate, patch_ellipsoid_solve
from .kernels import (
    PGS_CONSTRAINT_TYPE_CONTACT,
    PGS_CONSTRAINT_TYPE_CONTACT_ROLLING,
    PGS_CONSTRAINT_TYPE_CONTACT_SPIN,
    PGS_CONSTRAINT_TYPE_FRICTION,
    PGS_CONSTRAINT_TYPE_JOINT_LIMIT,
    PGS_CONSTRAINT_TYPE_JOINT_TARGET,
    PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT,
    PGS_CONSTRAINT_TYPE_MIMIC,
    PGS_CONSTRAINT_TYPE_TORSION,
    WARP_DETERMINISM_OFF,
)

wp.set_module_options({"enable_backward": False, **WARP_DETERMINISM_OFF})

IMPLICIT_LEAST_SQUARES = wp.constant(128)

COMPACT_MAX = wp.constant(128)
GMRES_K = wp.constant(32)
GMRES_RESTARTS = wp.constant(4)
GMRES_TOL = wp.constant(1.0e-6)
GMRES_FAIL_TOL = wp.constant(1.0e-3)


# ---------------------------------------------------------------------------
# Active-row zeroing (zeros only 0 <= row < row_count[world])
# ---------------------------------------------------------------------------


@wp.kernel
def mf_zero_active_world_rows(row_count: wp.array[int], arr: wp.array2d[float]):
    """Zero arr[world, i] for i < row_count[world]."""
    world, i = wp.tid()
    if i < row_count[world]:
        arr[world, i] = 0.0


@wp.kernel
def mf_zero_active_row_bank(row_count: wp.array[int], bank: wp.array3d[float], num_arrays: int):
    """Zero bank[k, world, i] for all k < num_arrays and i < row_count[world]."""
    world, i = wp.tid()
    if i < row_count[world]:
        for k in range(num_arrays):
            bank[k, world, i] = 0.0


@wp.kernel
def mf_zero_active_art_rows(
    row_count: wp.array[int],
    group_to_art: wp.array[int],
    art_to_world: wp.array[int],
    n_dofs: int,
    arr: wp.array3d[float],
):
    """Zero arr[g, row, :] for row < row_count[world(g)]."""
    g, row = wp.tid()
    if row < row_count[art_to_world[group_to_art[g]]]:
        for d in range(n_dofs):
            arr[g, row, d] = 0.0


@wp.kernel
def mf_zero_active_art_rows_pair(
    row_count: wp.array[int],
    group_to_art: wp.array[int],
    art_to_world: wp.array[int],
    n_dofs: int,
    arr_a: wp.array3d[float],
    arr_b: wp.array3d[float],
):
    """Zero arr_a[g, row, :] and arr_b[g, row, :] for row < row_count[world(g)]."""
    g, row = wp.tid()
    if row < row_count[art_to_world[group_to_art[g]]]:
        for d in range(n_dofs):
            arr_a[g, row, d] = 0.0
            arr_b[g, row, d] = 0.0


@wp.kernel
def mf_zero_active_mat_rows(row_count: wp.array[int], mat: wp.array3d[float]):
    """Zero mat[world, i, j] for i, j < row_count[world]."""
    world, i, j = wp.tid()
    m = row_count[world]
    if i < m and j < m:
        mat[world, i, j] = 0.0


# ---------------------------------------------------------------------------
# Diagonal-only Delassus build and adjoint (replaces dense C when matrix-free)
# ---------------------------------------------------------------------------


@wp.kernel
def delassus_diag_ordered(
    J: wp.array3d[float],
    Y: wp.array3d[float],
    world_group_start: wp.array[int],
    world_groups: wp.array[int],
    row_count: wp.array[int],
    n_dofs: int,
    diag_in: wp.array2d[float],
    diag_out: wp.array2d[float],
):
    """diag_out[world, i] = diag_in[world, i] + sum_{g in world} J[g, i] . Y[g, i]."""
    world, i = wp.tid()
    if i >= row_count[world]:
        return
    total = diag_in[world, i] if diag_in else 0.0
    for e in range(world_group_start[world], world_group_start[world + 1]):
        g = world_groups[e]
        for d in range(n_dofs):
            total += J[g, i, d] * Y[g, i, d]
    diag_out[world, i] = total


@wp.kernel
def delassus_diag_adjoint_jy(
    J: wp.array3d[float],
    Y: wp.array3d[float],
    group_to_art: wp.array[int],
    art_to_world: wp.array[int],
    row_count: wp.array[int],
    n_dofs: int,
    diag_bar: wp.array2d[float],
    J_bar: wp.array3d[float],
    Y_bar: wp.array3d[float],
):
    """Adjoint of diag = sum_g diag(J_g Y_g^T) into J_bar and Y_bar."""
    g, i, d = wp.tid()
    if d >= n_dofs:
        return
    world = art_to_world[group_to_art[g]]
    if i >= row_count[world]:
        return
    db = diag_bar[world, i]
    if db != 0.0:
        J_bar[g, i, d] = J_bar[g, i, d] + db * Y[g, i, d]
        Y_bar[g, i, d] = Y_bar[g, i, d] + db * J[g, i, d]


@wp.kernel
def diag_chain_adjoint(
    row_count: wp.array[int],
    diag_bar: wp.array2d[float],
    diag_in_bar: wp.array2d[float],
):
    world, i = wp.tid()
    if i < row_count[world]:
        diag_in_bar[world, i] = diag_in_bar[world, i] + diag_bar[world, i]


@wp.kernel
def copy_row_array(row_count: wp.array[int], src: wp.array2d[float], dst: wp.array2d[float]):
    world, i = wp.tid()
    if i < row_count[world]:
        dst[world, i] = src[world, i]


# ---------------------------------------------------------------------------
# Matrix-free C / C^T matvec primitives
# ---------------------------------------------------------------------------


@wp.kernel
def mf_art_dot_rows(
    M_arr: wp.array3d[float],
    vec: wp.array2d[float],
    group_to_art: wp.array[int],
    art_to_world: wp.array[int],
    row_count: wp.array[int],
    only_large: int,
    active_count: wp.array[int],
    out_art: wp.array2d[float],
):
    """out_art[g, d] = sum_{i < m} M_arr[g, i, d] * vec[world, i]."""
    g, d = wp.tid()
    world = art_to_world[group_to_art[g]]
    if only_large != 0 and active_count[world] <= COMPACT_MAX:
        return
    m = row_count[world]
    total = float(0.0)
    for i in range(m):
        v = vec[world, i]
        if v != 0.0:
            total += M_arr[g, i, d] * v
    out_art[g, d] = total


@wp.kernel
def mf_row_dot_art_add(
    M_arr: wp.array3d[float],
    art_vec: wp.array2d[float],
    world_group_start: wp.array[int],
    world_groups: wp.array[int],
    row_count: wp.array[int],
    n_dofs: int,
    only_large: int,
    active_count: wp.array[int],
    row_to_active: wp.array2d[int],
    out_row: wp.array2d[float],
):
    """out_row[world, i] += sum_{g in world} M_arr[g, i, :] . art_vec[g, :]."""
    world, i = wp.tid()
    if i >= row_count[world]:
        return
    if only_large != 0:
        if active_count[world] <= COMPACT_MAX or row_to_active[world, i] < 0:
            return
    total = float(0.0)
    for e in range(world_group_start[world], world_group_start[world + 1]):
        g = world_groups[e]
        for d in range(n_dofs):
            total += M_arr[g, i, d] * art_vec[g, d]
    out_row[world, i] = out_row[world, i] + total


# ---------------------------------------------------------------------------
# Row classification and active-set compaction
# ---------------------------------------------------------------------------


@wp.func
def _limit_row_state_mf(
    kind: int,
    world: int,
    i: int,
    diag_raw: wp.array2d[float],
    rhs: wp.array2d[float],
    w: wp.array2d[float],
    lam: wp.array2d[float],
) -> int:
    if kind == PGS_CONSTRAINT_TYPE_MIMIC:
        return LIMIT_ROW_HELD
    if lam[world, i] <= 0.0:
        return LIMIT_ROW_INACTIVE
    if kind != PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT:
        return LIMIT_ROW_HELD
    if w[world, i] <= VELOCITY_LIMIT_HELD_TOLERANCE * (wp.abs(rhs[world, i]) + diag_raw[world, i] * lam[world, i]):
        return LIMIT_ROW_HELD
    return LIMIT_ROW_STUCK


@wp.kernel
def mf_classify_and_compact(
    row_count: wp.array[int],
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    row_mu: wp.array2d[float],
    diag_raw: wp.array2d[float],
    rhs: wp.array2d[float],
    w: wp.array2d[float],
    lam: wp.array2d[float],
    torsion: int,
    torsion_group: wp.array2d[int],
    torsion_radius: wp.array2d[float],
    patches: int,
    ring: wp.array2d[int],
    regularization: float,
    slide_tolerance: float,
    freeze_stuck: int,
    # outputs
    row_class: wp.array2d[int],
    alpha_buf: wp.array2d[float],
    active_rows: wp.array2d[int],
    row_to_active: wp.array2d[int],
    active_count: wp.array[int],
    unsupported_flag: wp.array[int],
    singular_flag: wp.array[int],
):
    """Classify every row in each world and compact active (non-frozen) rows into active_rows[world, :m_act]."""
    world = wp.tid()
    m = row_count[world]
    active_count[world] = 0
    unsupported_flag[world] = 0
    singular_flag[world] = 0
    if m == 0:
        return

    unsupported = int(0)
    for i in range(m):
        row_class[world, i] = ROW_FROZEN
        alpha_buf[world, i] = 0.0
        row_to_active[world, i] = -1

    for i in range(m):
        kind = row_type[world, i]
        if _is_equality_kind(kind):
            state = _limit_row_state_mf(kind, world, i, diag_raw, rhs, w, lam)
            if state == LIMIT_ROW_HELD:
                row_class[world, i] = ROW_ACTIVE
            elif state == LIMIT_ROW_STUCK and freeze_stuck == 0:
                row_class[world, i] = ROW_UNSUPPORTED
                unsupported += 1
        elif kind == PGS_CONSTRAINT_TYPE_FRICTION or kind == PGS_CONSTRAINT_TYPE_CONTACT_ROLLING:
            parent = row_parent[world, i]
            if i == pair_first_row(kind, parent) and i + 1 < m:
                sib = i + 1
                load = float(0.0)
                if patches == 0:
                    load = lam[world, parent]
                else:
                    for j in range(m):
                        if _in_ring(row_type, ring, patches, world, parent, j):
                            load += lam[world, j]
                mu = row_mu[world, i]
                radius = mu * load
                t0 = lam[world, i]
                t1 = lam[world, sib]
                rho = wp.sqrt(t0 * t0 + t1 * t1)
                if radius > 0.0 and load > 0.0:
                    if pair_sticks(
                        t0,
                        t1,
                        w[world, i],
                        w[world, sib],
                        diag_raw[world, i],
                        diag_raw[world, sib],
                        radius,
                        slide_tolerance,
                        patches,
                    ):
                        row_class[world, i] = ROW_STICK
                        row_class[world, sib] = ROW_STICK
                    else:
                        d0 = t0 / rho
                        d1 = t1 / rho
                        alpha = wp.max(-(d0 * w[world, i] + d1 * w[world, sib]), 0.0) / rho
                        alpha += regularization * 0.5 * (diag_raw[world, i] + diag_raw[world, sib])
                        alpha_buf[world, sib] = alpha
                        row_class[world, i] = ROW_SLIDE_RADIAL
                        row_class[world, sib] = ROW_SLIDE_TANGENT
        elif kind == PGS_CONSTRAINT_TYPE_CONTACT_SPIN:
            parent = row_parent[world, i]
            bound = wp.max(row_mu[world, i] * ring_load(row_type, ring, patches, world, parent, m, lam), 0.0)
            tau = lam[world, i]
            if bound > 0.0 and diag_raw[world, i] > 0.0:
                if spin_sticks(tau, w[world, i], diag_raw[world, i], bound, slide_tolerance):
                    row_class[world, i] = ROW_SPIN_STICK
                else:
                    row_class[world, i] = ROW_SPIN_SLIDE
        elif kind == PGS_CONSTRAINT_TYPE_TORSION and torsion != 0:
            bound = spin_bound(
                world, i, m, row_type, row_parent, row_mu, torsion_group, torsion_radius, lam, slide_tolerance
            )
            tau = lam[world, i]
            if bound > 0.0 and diag_raw[world, i] > 0.0:
                if spin_sticks(tau, w[world, i], diag_raw[world, i], bound, slide_tolerance):
                    row_class[world, i] = ROW_SPIN_STICK
                else:
                    row_class[world, i] = ROW_SPIN_SLIDE
        else:
            row_class[world, i] = ROW_UNSUPPORTED
            unsupported += 1

    # Immobile held rows keep their impulse and add no equation.
    m_act = int(0)
    for i in range(m):
        cls = row_class[world, i]
        if _immobile_held(cls, diag_raw[world, i]):
            row_class[world, i] = ROW_FROZEN
            cls = ROW_FROZEN
        if cls != ROW_FROZEN and cls != ROW_UNSUPPORTED:
            active_rows[world, m_act] = i
            row_to_active[world, i] = m_act
            m_act += 1

    active_count[world] = m_act
    unsupported_flag[world] = unsupported


@wp.kernel
def mf_classify_rows(
    row_count: wp.array[int],
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    row_mu: wp.array2d[float],
    diag_raw: wp.array2d[float],
    rhs: wp.array2d[float],
    w: wp.array2d[float],
    lam: wp.array2d[float],
    torsion: int,
    torsion_group: wp.array2d[int],
    torsion_radius: wp.array2d[float],
    patches: int,
    ring: wp.array2d[int],
    regularization: float,
    slide_tolerance: float,
    freeze_stuck: int,
    ell_class: wp.array2d[int],
    ell_alpha: wp.array2d[float],
    drive_velocity_scale: wp.array2d[float],
    drive_impulse_scale: wp.array2d[float],
    drive_max_impulse: wp.array2d[float],
    # outputs
    row_class: wp.array2d[int],
    alpha_buf: wp.array2d[float],
    row_to_active: wp.array2d[int],
    unsupported_flag: wp.array[int],
):
    """Classify each (world, row) independently in parallel; ``ell_class`` rows take their class and shift from it.

    A drive row inside its effort bound stores its compliance ``D`` in ``alpha_buf``.
    """
    world, i = wp.tid()
    m = row_count[world]
    if i >= m:
        return

    cls = ROW_FROZEN
    alpha_buf[world, i] = 0.0
    row_to_active[world, i] = -1
    if ell_class:
        if ell_class[world, i] >= 0:
            cls = ell_class[world, i]
            alpha_buf[world, i] = ell_alpha[world, i]
            if _immobile_held(cls, diag_raw[world, i]):
                cls = ROW_FROZEN
            row_class[world, i] = cls
            return

    kind = row_type[world, i]
    if _is_equality_kind(kind):
        state = _limit_row_state_mf(kind, world, i, diag_raw, rhs, w, lam)
        if state == LIMIT_ROW_HELD:
            cls = ROW_ACTIVE
        elif state == LIMIT_ROW_STUCK and freeze_stuck == 0:
            cls = ROW_UNSUPPORTED
            wp.atomic_add(unsupported_flag, world, 1)
    elif kind == PGS_CONSTRAINT_TYPE_FRICTION or kind == PGS_CONSTRAINT_TYPE_CONTACT_ROLLING:
        parent = row_parent[world, i]
        first = pair_first_row(kind, parent)
        if (i == first or i == first + 1) and first + 1 < m:
            sib = first + 1
            load = float(0.0)
            if patches == 0:
                load = lam[world, parent]
            else:
                for j in range(m):
                    if _in_ring(row_type, ring, patches, world, parent, j):
                        load += lam[world, j]
            mu = row_mu[world, first]
            radius = mu * load
            t0 = lam[world, first]
            t1 = lam[world, sib]
            rho = wp.sqrt(t0 * t0 + t1 * t1)
            if radius > 0.0 and load > 0.0:
                if pair_sticks(
                    t0,
                    t1,
                    w[world, first],
                    w[world, sib],
                    diag_raw[world, first],
                    diag_raw[world, sib],
                    radius,
                    slide_tolerance,
                    patches,
                ):
                    cls = ROW_STICK
                else:
                    if i == first:
                        cls = ROW_SLIDE_RADIAL
                    else:
                        d0 = t0 / rho
                        d1 = t1 / rho
                        alpha = wp.max(-(d0 * w[world, first] + d1 * w[world, sib]), 0.0) / rho
                        alpha += regularization * 0.5 * (diag_raw[world, first] + diag_raw[world, sib])
                        alpha_buf[world, i] = alpha
                        cls = ROW_SLIDE_TANGENT
    elif kind == PGS_CONSTRAINT_TYPE_CONTACT_SPIN:
        parent = row_parent[world, i]
        bound = wp.max(row_mu[world, i] * ring_load(row_type, ring, patches, world, parent, m, lam), 0.0)
        tau = lam[world, i]
        if bound > 0.0 and diag_raw[world, i] > 0.0:
            if spin_sticks(tau, w[world, i], diag_raw[world, i], bound, slide_tolerance):
                cls = ROW_SPIN_STICK
            else:
                cls = ROW_SPIN_SLIDE
    elif kind == PGS_CONSTRAINT_TYPE_TORSION and torsion != 0:
        bound = spin_bound(
            world, i, m, row_type, row_parent, row_mu, torsion_group, torsion_radius, lam, slide_tolerance
        )
        tau = lam[world, i]
        if bound > 0.0 and diag_raw[world, i] > 0.0:
            if spin_sticks(tau, w[world, i], diag_raw[world, i], bound, slide_tolerance):
                cls = ROW_SPIN_STICK
            else:
                cls = ROW_SPIN_SLIDE
    elif kind == PGS_CONSTRAINT_TYPE_JOINT_TARGET:
        cls = drive_row_class(lam[world, i], drive_velocity_scale[world, i], drive_max_impulse[world, i])
        if cls == ROW_DRIVE:
            alpha_buf[world, i] = drive_row_compliance(drive_velocity_scale[world, i], drive_impulse_scale[world, i])
    else:
        cls = ROW_UNSUPPORTED
        wp.atomic_add(unsupported_flag, world, 1)

    if _immobile_held(cls, diag_raw[world, i]):
        cls = ROW_FROZEN
    row_class[world, i] = cls


@wp.kernel
def mf_compact_active_rows(
    row_count: wp.array[int],
    row_class: wp.array2d[int],
    active_rows: wp.array2d[int],
    row_to_active: wp.array2d[int],
    active_count: wp.array[int],
):
    """Compact non-frozen, non-unsupported rows in ascending order per world."""
    world = wp.tid()
    m = row_count[world]
    m_act = int(0)
    for i in range(m):
        cls = row_class[world, i]
        if cls != ROW_FROZEN and cls != ROW_UNSUPPORTED:
            active_rows[world, m_act] = i
            row_to_active[world, i] = m_act
            m_act += 1
    active_count[world] = m_act


@wp.kernel
def mf_compact_active_rows_tiled(
    row_count: wp.array[int],
    row_class: wp.array2d[int],
    active_rows: wp.array2d[int],
    row_to_active: wp.array2d[int],
    active_count: wp.array[int],
):
    """Block-parallel prefix-sum compaction preserving ascending row order per world."""
    world, lane = wp.tid()
    m = row_count[world]
    base = int(0)
    chunk = int(0)
    while chunk < m:
        idx = chunk + lane
        is_act = int(0)
        if idx < m:
            cls = row_class[world, idx]
            if cls != ROW_FROZEN and cls != ROW_UNSUPPORTED:
                is_act = int(1)
        t_flags = wp.tile(is_act)
        t_scan = wp.tile_scan_inclusive(t_flags)
        scan_val = wp.untile(t_scan)
        if is_act != 0:
            pos = base + scan_val - 1
            active_rows[world, pos] = idx
            row_to_active[world, idx] = pos
        t_total = wp.tile_extract(wp.tile_sum(t_flags), 0)
        base += t_total
        chunk += wp.block_dim()
    if lane == 0:
        active_count[world] = base


# ---------------------------------------------------------------------------
# Compact direct QR/LU path for worlds with 1 <= m_act <= COMPACT_MAX (128)
# ---------------------------------------------------------------------------


@wp.kernel
def mf_compact_zero_C(
    active_count: wp.array[int],
    unsupported_flag: wp.array[int],
    C_small: wp.array3d[float],
):
    world, a, b = wp.tid()
    m_act = active_count[world]
    if m_act == 0 or m_act > COMPACT_MAX or unsupported_flag[world] > 0:
        return
    if a < m_act and b < m_act:
        C_small[world, a, b] = 0.0


@wp.kernel
def mf_compact_accum_C(
    J: wp.array3d[float],
    Y: wp.array3d[float],
    world_group_start: wp.array[int],
    world_groups: wp.array[int],
    active_count: wp.array[int],
    unsupported_flag: wp.array[int],
    active_rows: wp.array2d[int],
    n_dofs: int,
    first_group: int,
    C_small: wp.array3d[float],
):
    """Accumulate symmetric C_small[world, a, b] = sum_{g in world} J[g, row_a] . Y[g, row_b] for m_act <= 128."""
    world, b = wp.tid()
    m_act = active_count[world]
    if m_act == 0 or m_act > COMPACT_MAX or unsupported_flag[world] > 0:
        return
    if b >= m_act:
        return
    row_b = active_rows[world, b]
    g_start = world_group_start[world]
    g_end = world_group_start[world + 1]
    for a in range(b, m_act):
        row_a = active_rows[world, a]
        total = float(0.0) if first_group != 0 else C_small[world, a, b]
        for e in range(g_start, g_end):
            g = world_groups[e]
            for d in range(n_dofs):
                total += J[g, row_a, d] * Y[g, row_b, d]
        C_small[world, a, b] = total
        if b < a:
            C_small[world, b, a] = total


@wp.func
def _apply_damping_transposed_compact(
    world: int,
    m_act: int,
    regularization: float,
    active_rows: wp.array2d[int],
    row_class: wp.array2d[int],
    diag_raw: wp.array2d[float],
    lam: wp.array2d[float],
    r_small: wp.array2d[float],
):
    for a in range(m_act):
        i = active_rows[world, a]
        cls = row_class[world, i]
        if cls == ROW_ACTIVE or cls == ROW_STICK or cls == ROW_SPIN_STICK:
            r_small[world, a] = regularization * diag_raw[world, i] * r_small[world, a]
        elif cls == ROW_SLIDE_TANGENT:
            # Radial row is always immediately preceding active index a - 1 because sliding pairs are active together.
            t0 = lam[world, i - 1]
            t1 = lam[world, i]
            rho = wp.sqrt(t0 * t0 + t1 * t1)
            shift = regularization * 0.5 * (diag_raw[world, i - 1] + diag_raw[world, i]) * r_small[world, a]
            r_small[world, a - 1] = -shift * t1 / rho
            r_small[world, a] = shift * t0 / rho
        elif cls != ROW_SLIDE_RADIAL:
            r_small[world, a] = 0.0


@wp.func
def _qr_apply_solve(
    M_small: wp.array3d[float],
    perm_small: wp.array2d[int],
    row_scale: wp.array2d[float],
    q_tau: wp.array2d[float],
    rz_tau: wp.array2d[float],
    world: int,
    m_act: int,
    rank: int,
    rhs: wp.array2d[float],
    u_out: wp.array2d[float],
):
    """Apply stored (Q, T, Z, P, row_scale) to solve M_AA^T u = rhs (minimum-norm when rank < m_act)."""
    for i in range(m_act):
        rhs[world, i] = rhs[world, i] / row_scale[world, i]
    for k in range(rank):
        dot = rhs[world, k]
        for i in range(k + 1, m_act):
            dot += M_small[world, i, k] * rhs[world, i]
        s = q_tau[world, k] * dot
        rhs[world, k] = rhs[world, k] - s
        for i in range(k + 1, m_act):
            rhs[world, i] = rhs[world, i] - s * M_small[world, i, k]
    total_sq = float(0.0)
    tail_sq = float(0.0)
    for i in range(m_act):
        ri = rhs[world, i]
        total_sq += ri * ri
        if i >= rank:
            tail_sq += ri * ri
    incompat_ratio = wp.sqrt(tail_sq / wp.max(total_sq, 1.0e-30))
    for i in range(rank, m_act):
        rhs[world, i] = 0.0
    for kk in range(rank):
        k = rank - 1 - kk
        val = rhs[world, k]
        for j in range(k + 1, rank):
            val -= M_small[world, k, j] * rhs[world, j]
        rhs[world, k] = val / M_small[world, k, k]
    if rank < m_act:
        for k in range(rank):
            tau = rz_tau[world, k]
            if tau == 0.0:
                continue
            dot = rhs[world, k]
            for j in range(rank, m_act):
                dot += M_small[world, k, j] * rhs[world, j]
            s = tau * dot
            rhs[world, k] = rhs[world, k] - s
            for j in range(rank, m_act):
                rhs[world, j] = rhs[world, j] - s * M_small[world, k, j]
    for i in range(m_act):
        u_out[world, perm_small[world, i]] = rhs[world, i]
    return incompat_ratio


@wp.func
def _qr_apply_solve_tiled(
    M_small: wp.array3d[float],
    perm_small: wp.array2d[int],
    row_scale: wp.array2d[float],
    q_tau: wp.array2d[float],
    rz_tau: wp.array2d[float],
    world: int,
    lane: int,
    m_act: int,
    rank: int,
    rhs: wp.array2d[float],
    u_out: wp.array2d[float],
):
    """Warp-tiled minimum-norm QR back-solve for M_AA^T u = rhs."""
    for i in range(lane, m_act, LANES):
        rhs[world, i] = rhs[world, i] / row_scale[world, i]
    _barrier()
    for k in range(rank):
        part = rhs[world, k] if lane == 0 else 0.0
        for i in range(k + 1 + ((lane - (k + 1) % LANES + LANES) % LANES), m_act, LANES):
            part += M_small[world, i, k] * rhs[world, i]
        s = wp.tile_extract(wp.tile_sum(wp.tile(part)), 0) * q_tau[world, k]
        if lane == 0:
            rhs[world, k] = rhs[world, k] - s
        for i in range(k + 1 + ((lane - (k + 1) % LANES + LANES) % LANES), m_act, LANES):
            rhs[world, i] = rhs[world, i] - s * M_small[world, i, k]
        _barrier()
    total_part = float(0.0)
    tail_part = float(0.0)
    for i in range(lane, m_act, LANES):
        ri = rhs[world, i]
        total_part += ri * ri
        if i >= rank:
            tail_part += ri * ri
    total_sq = wp.tile_extract(wp.tile_sum(wp.tile(total_part)), 0)
    tail_sq = wp.tile_extract(wp.tile_sum(wp.tile(tail_part)), 0)
    incompat_ratio = wp.sqrt(tail_sq / wp.max(total_sq, 1.0e-30))
    for i in range(rank + ((lane - rank % LANES + LANES) % LANES), m_act, LANES):
        rhs[world, i] = 0.0
    _barrier()
    if lane == 0:
        for kk in range(rank):
            k = rank - 1 - kk
            val = rhs[world, k]
            for j in range(k + 1, rank):
                val -= M_small[world, k, j] * rhs[world, j]
            rhs[world, k] = val / M_small[world, k, k]
    _barrier()
    if rank < m_act:
        for k in range(rank):
            tau = rz_tau[world, k]
            if tau == 0.0:
                continue
            part = rhs[world, k] if lane == 0 else 0.0
            for j in range(rank + ((lane - rank % LANES + LANES) % LANES), m_act, LANES):
                part += M_small[world, k, j] * rhs[world, j]
            s = wp.tile_extract(wp.tile_sum(wp.tile(part)), 0) * tau
            if lane == 0:
                rhs[world, k] = rhs[world, k] - s
            for j in range(rank + ((lane - rank % LANES + LANES) % LANES), m_act, LANES):
                rhs[world, j] = rhs[world, j] - s * M_small[world, k, j]
            _barrier()
    for i in range(lane, m_act, LANES):
        u_out[world, perm_small[world, i]] = rhs[world, i]
    _barrier()
    return incompat_ratio


@wp.kernel
def mf_compact_qr_solve(
    row_count: wp.array[int],
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    row_mu: wp.array2d[float],
    diag_raw: wp.array2d[float],
    lam: wp.array2d[float],
    lam_bar: wp.array2d[float],
    row_diag: wp.array2d[float],
    row_w: wp.array2d[float],
    regularize: int,
    torsion: int,
    torsion_group: wp.array2d[int],
    torsion_radius: wp.array2d[float],
    patches: int,
    ring: wp.array2d[int],
    regularization: float,
    refinement: int,
    row_class: wp.array2d[int],
    alpha_buf: wp.array2d[float],
    active_rows: wp.array2d[int],
    row_to_active: wp.array2d[int],
    active_count: wp.array[int],
    unsupported_flag: wp.array[int],
    C_small: wp.array3d[float],
    M_small: wp.array3d[float],
    perm_small: wp.array2d[int],
    row_scale: wp.array2d[float],
    q_tau: wp.array2d[float],
    rz_tau: wp.array2d[float],
    col_norms: wp.array2d[float],
    ref_norms: wp.array2d[float],
    u_small: wp.array2d[float],
    z_small: wp.array2d[float],
    r_small: wp.array2d[float],
    split_count: wp.array[int],
    split_z: wp.array3d[float],
    split_y: wp.array3d[float],
    # outputs
    u_full: wp.array2d[float],
    singular_flag: wp.array[int],
    rank_def_flag: wp.array[int],
    error: wp.array[float],
):
    """Build M_AA^T, factor with row-equilibrated column-pivoted QR + RZ min-norm for m_act <= 128.

    Consistent RHS returns min-norm M_AA^{T+} b; incompatible RHS returns argmin_{||u||} ||D^{-1}(M_AA^T u - b)||
    and sets bit 16 of rank_def_flag (counted in implicit_rank_deficient[1]) when ||Q_2^T D^{-1} b|| / ||D^{-1} b|| > 1e-3.
    """
    world = wp.tid()
    m_act = active_count[world]
    if m_act == 0 or m_act > COMPACT_MAX or unsupported_flag[world] > 0:
        return
    m = row_count[world]

    # Assemble A = M_AA^T directly: M_small[world, col, row] = (M_AA)[row, col].
    for a in range(m_act):
        i = active_rows[world, a]
        cls = row_class[world, i]
        if cls == ROW_ACTIVE:
            reg = (
                regularization * diag_raw[world, i]
                + regularized_compliance(world, i, regularize, row_type, row_w) * row_diag[world, i]
            )
            for b in range(m_act):
                M_small[world, b, a] = C_small[world, a, b] + wp.where(a == b, reg, 0.0)
        elif cls == ROW_STICK or cls == ROW_SPIN_STICK:
            reg = regularization * diag_raw[world, i]
            for b in range(m_act):
                M_small[world, b, a] = C_small[world, a, b] + wp.where(a == b, reg, 0.0)
        elif cls == ROW_DRIVE:
            reg = alpha_buf[world, i]
            for b in range(m_act):
                M_small[world, b, a] = C_small[world, a, b] + wp.where(a == b, reg, 0.0)
        elif cls == ROW_DRIVE_HELD:
            for b in range(m_act):
                M_small[world, b, a] = wp.where(a == b, 1.0, 0.0)
        elif cls == ROW_SLIDE_RADIAL:
            sib = i + 1
            a_sib = a + 1
            parent = row_parent[world, i]
            mu = row_mu[world, i]
            t0 = lam[world, i]
            t1 = lam[world, sib]
            rho = wp.sqrt(t0 * t0 + t1 * t1)
            d0 = t0 / rho
            d1 = t1 / rho
            p0 = -d1
            p1 = d0
            alpha = alpha_buf[world, sib]
            for b in range(m_act):
                j = active_rows[world, b]
                radial = wp.where(b == a, d0, 0.0) + wp.where(b == a_sib, d1, 0.0)
                M_small[world, b, a] = radial - wp.where(_in_ring(row_type, ring, patches, world, parent, j), mu, 0.0)
                M_small[world, b, a_sib] = (
                    p0 * C_small[world, a, b]
                    + p1 * C_small[world, a_sib, b]
                    + wp.where(b == a, alpha * p0, 0.0)
                    + wp.where(b == a_sib, alpha * p1, 0.0)
                )
        elif cls == ROW_SPIN_SLIDE:
            kind = row_type[world, i]
            tau = lam[world, i]
            if kind == PGS_CONSTRAINT_TYPE_CONTACT_SPIN:
                parent = row_parent[world, i]
                slope = -wp.sign(tau) * wp.max(row_mu[world, i], 0.0)
                for b in range(m_act):
                    j = active_rows[world, b]
                    M_small[world, b, a] = wp.where(b == a, 1.0, 0.0) + wp.where(
                        _in_ring(row_type, ring, patches, world, parent, j), slope, 0.0
                    )
            else:
                sign_radius = wp.sign(tau) * torsion_radius[world, i]
                for b in range(m_act):
                    j = active_rows[world, b]
                    M_small[world, b, a] = spin_slide_entry(
                        world, i, j, m, sign_radius, row_type, row_parent, row_mu, torsion_group, lam
                    )

    # The sweep-conserved split (differentiable_split): M_AA + Z Y^T, stored transposed.
    if split_count:
        for l in range(split_count[world]):
            for a in range(m_act):
                za = split_z[world, l, a]
                if za != 0.0:
                    for b in range(m_act):
                        M_small[world, b, a] = M_small[world, b, a] + za * split_y[world, l, b]

    # Row equilibration preserves the unscaled min-norm solution u.
    op_sq = float(0.0)
    b_sq = float(0.0)
    for i in range(m_act):
        r_sq = float(0.0)
        for j in range(m_act):
            v = M_small[world, i, j]
            r_sq += v * v
        s = wp.sqrt(r_sq)
        scale = s if s > 1.0e-20 else 1.0
        row_scale[world, i] = scale
        inv_s = 1.0 / scale
        for j in range(m_act):
            v = M_small[world, i, j] * inv_s
            M_small[world, i, j] = v
            op_sq += v * v
        bi = lam_bar[world, active_rows[world, i]]
        r_small[world, i] = bi
        b_sq += (bi * inv_s) * (bi * inv_s)
        perm_small[world, i] = i

    op_norm = wp.sqrt(op_sq)
    rank_tol = float(m_act) * 1.1920929e-7 * op_norm
    for j in range(m_act):
        c_sq = float(0.0)
        for i in range(m_act):
            v = M_small[world, i, j]
            c_sq += v * v
        col_norms[world, j] = c_sq
        ref_norms[world, j] = c_sq

    # Column-pivoted Householder QR: A_eq P = Q R.
    rank = int(0)
    for k in range(m_act):
        pivot = k
        best = col_norms[world, k]
        for j in range(k + 1, m_act):
            val = col_norms[world, j]
            if val > best:
                best = val
                pivot = j
        exact_sq = float(0.0)
        for i in range(k, m_act):
            v = M_small[world, i, pivot]
            exact_sq += v * v
        norm = wp.sqrt(exact_sq)
        if not (norm > rank_tol):
            break
        if pivot != k:
            for i in range(m_act):
                tmp = M_small[world, i, k]
                M_small[world, i, k] = M_small[world, i, pivot]
                M_small[world, i, pivot] = tmp
            tp = perm_small[world, k]
            perm_small[world, k] = perm_small[world, pivot]
            perm_small[world, pivot] = tp
            cn = col_norms[world, k]
            col_norms[world, k] = col_norms[world, pivot]
            col_norms[world, pivot] = cn
            rn = ref_norms[world, k]
            ref_norms[world, k] = ref_norms[world, pivot]
            ref_norms[world, pivot] = rn

        head = M_small[world, k, k]
        diag = -norm if head >= 0.0 else norm
        denom = head - diag
        tau = (diag - head) / diag
        q_tau[world, k] = tau
        M_small[world, k, k] = diag
        inv_denom = 1.0 / denom
        for i in range(k + 1, m_act):
            M_small[world, i, k] = M_small[world, i, k] * inv_denom

        for j in range(k + 1, m_act):
            dot = M_small[world, k, j]
            for i in range(k + 1, m_act):
                dot += M_small[world, i, k] * M_small[world, i, j]
            s = tau * dot
            M_small[world, k, j] = M_small[world, k, j] - s
            for i in range(k + 1, m_act):
                M_small[world, i, j] = M_small[world, i, j] - s * M_small[world, i, k]
            rkj = M_small[world, k, j]
            sq = col_norms[world, j] - rkj * rkj
            if sq <= 3.4526698e-4 * ref_norms[world, j]:
                sq = float(0.0)
                for i in range(k + 1, m_act):
                    v = M_small[world, i, j]
                    sq += v * v
                ref_norms[world, j] = sq
            col_norms[world, j] = sq
        rank += 1

    # Right orthogonal completion for minimum-norm solution when rank < m_act.
    if rank < m_act:
        for kk in range(rank):
            k = rank - 1 - kk
            tail_sq = float(0.0)
            for j in range(rank, m_act):
                v = M_small[world, k, j]
                tail_sq += v * v
            if tail_sq == 0.0:
                rz_tau[world, k] = 0.0
                continue
            head = M_small[world, k, k]
            norm = wp.sqrt(head * head + tail_sq)
            diag = -norm if head >= 0.0 else norm
            denom = head - diag
            tau = (diag - head) / diag
            rz_tau[world, k] = tau
            M_small[world, k, k] = diag
            inv_denom = 1.0 / denom
            for j in range(rank, m_act):
                M_small[world, k, j] = M_small[world, k, j] * inv_denom
            for i in range(k):
                dot = M_small[world, i, k]
                for j in range(rank, m_act):
                    dot += M_small[world, k, j] * M_small[world, i, j]
                s = tau * dot
                M_small[world, i, k] = M_small[world, i, k] - s
                for j in range(rank, m_act):
                    M_small[world, i, j] = M_small[world, i, j] - s * M_small[world, k, j]

    incompat = _qr_apply_solve(M_small, perm_small, row_scale, q_tau, rz_tau, world, m_act, rank, r_small, u_small)

    corrections = refinement
    if error and regularization > 0.0:
        corrections += 1
    if corrections > 0:
        for a in range(m_act):
            r_small[world, a] = u_small[world, a]
        for correction in range(corrections):
            _apply_damping_transposed_compact(
                world, m_act, regularization, active_rows, row_class, diag_raw, lam, r_small
            )
            _qr_apply_solve(M_small, perm_small, row_scale, q_tau, rz_tau, world, m_act, rank, r_small, z_small)
            for a in range(m_act):
                r_small[world, a] = z_small[world, a]
            if correction < refinement:
                for a in range(m_act):
                    u_small[world, a] = u_small[world, a] + r_small[world, a]
            else:
                delta_sq = float(0.0)
                u_sq = float(0.0)
                for a in range(m_act):
                    for b in range(m_act):
                        c_ab = C_small[world, a, b]
                        delta_sq += r_small[world, a] * c_ab * r_small[world, b]
                        u_sq += u_small[world, a] * c_ab * u_small[world, b]
                error[world] = wp.sqrt(wp.max(delta_sq, 0.0) / wp.max(u_sq, 1.0e-30))

    failed = int(0)
    if rank == 0 and b_sq > 1.0e-30:
        failed = 1
    for a in range(m_act):
        ua = u_small[world, a]
        if not wp.isfinite(ua):
            failed = 1
        u_full[world, active_rows[world, a]] = ua
    singular_flag[world] = failed
    incompat_bit = 65536 if (rank < m_act and incompat > 1.0e-3) else 0
    rank_def_flag[world] = ((m_act - rank) | incompat_bit) if failed == 0 else 0


@wp.kernel
def mf_compact_qr_solve_tiled(
    row_count: wp.array[int],
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    row_mu: wp.array2d[float],
    diag_raw: wp.array2d[float],
    lam: wp.array2d[float],
    lam_bar: wp.array2d[float],
    row_diag: wp.array2d[float],
    row_w: wp.array2d[float],
    regularize: int,
    torsion: int,
    torsion_group: wp.array2d[int],
    torsion_radius: wp.array2d[float],
    patches: int,
    ring: wp.array2d[int],
    regularization: float,
    refinement: int,
    row_class: wp.array2d[int],
    alpha_buf: wp.array2d[float],
    active_rows: wp.array2d[int],
    row_to_active: wp.array2d[int],
    active_count: wp.array[int],
    unsupported_flag: wp.array[int],
    C_small: wp.array3d[float],
    M_small: wp.array3d[float],
    perm_small: wp.array2d[int],
    row_scale: wp.array2d[float],
    q_tau: wp.array2d[float],
    rz_tau: wp.array2d[float],
    col_norms: wp.array2d[float],
    ref_norms: wp.array2d[float],
    u_small: wp.array2d[float],
    z_small: wp.array2d[float],
    r_small: wp.array2d[float],
    split_count: wp.array[int],
    split_z: wp.array3d[float],
    split_y: wp.array3d[float],
    # outputs
    u_full: wp.array2d[float],
    singular_flag: wp.array[int],
    rank_def_flag: wp.array[int],
    error: wp.array[float],
):
    """Warp-tiled row-equilibrated column-pivoted QR + RZ min-norm solve for m_act <= 128 (one warp per world).

    Consistent RHS returns min-norm M_AA^{T+} b; incompatible RHS returns argmin_{||u||} ||D^{-1}(M_AA^T u - b)||
    and sets bit 16 of rank_def_flag (counted in implicit_rank_deficient[1]) when ||Q_2^T D^{-1} b|| / ||D^{-1} b|| > 1e-3.
    """
    world, lane = wp.tid()
    m_act = active_count[world]
    if m_act == 0 or m_act > COMPACT_MAX or unsupported_flag[world] > 0:
        return
    m = row_count[world]

    for a in range(m_act):
        i = active_rows[world, a]
        cls = row_class[world, i]
        if cls == ROW_ACTIVE:
            reg = (
                regularization * diag_raw[world, i]
                + regularized_compliance(world, i, regularize, row_type, row_w) * row_diag[world, i]
            )
            for b in range(lane, m_act, LANES):
                M_small[world, b, a] = C_small[world, a, b] + wp.where(a == b, reg, 0.0)
        elif cls == ROW_STICK or cls == ROW_SPIN_STICK:
            reg = regularization * diag_raw[world, i]
            for b in range(lane, m_act, LANES):
                M_small[world, b, a] = C_small[world, a, b] + wp.where(a == b, reg, 0.0)
        elif cls == ROW_DRIVE:
            reg = alpha_buf[world, i]
            for b in range(lane, m_act, LANES):
                M_small[world, b, a] = C_small[world, a, b] + wp.where(a == b, reg, 0.0)
        elif cls == ROW_DRIVE_HELD:
            for b in range(lane, m_act, LANES):
                M_small[world, b, a] = wp.where(a == b, 1.0, 0.0)
        elif cls == ROW_SLIDE_RADIAL:
            sib = i + 1
            a_sib = a + 1
            parent = row_parent[world, i]
            mu = row_mu[world, i]
            t0 = lam[world, i]
            t1 = lam[world, sib]
            rho = wp.sqrt(t0 * t0 + t1 * t1)
            d0 = t0 / rho
            d1 = t1 / rho
            p0 = -d1
            p1 = d0
            alpha = alpha_buf[world, sib]
            for b in range(lane, m_act, LANES):
                j = active_rows[world, b]
                radial = wp.where(b == a, d0, 0.0) + wp.where(b == a_sib, d1, 0.0)
                M_small[world, b, a] = radial - wp.where(_in_ring(row_type, ring, patches, world, parent, j), mu, 0.0)
                M_small[world, b, a_sib] = (
                    p0 * C_small[world, a, b]
                    + p1 * C_small[world, a_sib, b]
                    + wp.where(b == a, alpha * p0, 0.0)
                    + wp.where(b == a_sib, alpha * p1, 0.0)
                )
        elif cls == ROW_SPIN_SLIDE:
            kind = row_type[world, i]
            tau = lam[world, i]
            if kind == PGS_CONSTRAINT_TYPE_CONTACT_SPIN:
                parent = row_parent[world, i]
                slope = -wp.sign(tau) * wp.max(row_mu[world, i], 0.0)
                for b in range(lane, m_act, LANES):
                    j = active_rows[world, b]
                    M_small[world, b, a] = wp.where(b == a, 1.0, 0.0) + wp.where(
                        _in_ring(row_type, ring, patches, world, parent, j), slope, 0.0
                    )
            else:
                sign_radius = wp.sign(tau) * torsion_radius[world, i]
                for b in range(lane, m_act, LANES):
                    j = active_rows[world, b]
                    M_small[world, b, a] = spin_slide_entry(
                        world, i, j, m, sign_radius, row_type, row_parent, row_mu, torsion_group, lam
                    )
    # The sweep-conserved split (differentiable_split): M_AA + Z Y^T, stored transposed.
    if split_count:
        for l in range(split_count[world]):
            for a in range(m_act):
                za = split_z[world, l, a]
                if za != 0.0:
                    for b in range(lane, m_act, LANES):
                        M_small[world, b, a] = M_small[world, b, a] + za * split_y[world, l, b]
    _barrier()

    # Row equilibration and initial RHS/permutation.
    op_part = float(0.0)
    b_part = float(0.0)
    for i in range(lane, m_act, LANES):
        r_sq = float(0.0)
        for j in range(m_act):
            v = M_small[world, i, j]
            r_sq += v * v
        s = wp.sqrt(r_sq)
        scale = s if s > 1.0e-20 else 1.0
        row_scale[world, i] = scale
        inv_s = 1.0 / scale
        for j in range(m_act):
            v = M_small[world, i, j] * inv_s
            M_small[world, i, j] = v
            op_part += v * v
        bi = lam_bar[world, active_rows[world, i]]
        r_small[world, i] = bi
        b_part += (bi * inv_s) * (bi * inv_s)
        perm_small[world, i] = i
    op_norm = wp.sqrt(wp.tile_extract(wp.tile_sum(wp.tile(op_part)), 0))
    b_sq = wp.tile_extract(wp.tile_sum(wp.tile(b_part)), 0)
    rank_tol = float(m_act) * 1.1920929e-7 * op_norm
    _barrier()

    for j in range(lane, m_act, LANES):
        c_sq = float(0.0)
        for i in range(m_act):
            v = M_small[world, i, j]
            c_sq += v * v
        col_norms[world, j] = c_sq
        ref_norms[world, j] = c_sq
    _barrier()

    rank = int(0)
    for k in range(m_act):
        best = float(-1.0)
        best_col = k
        for j in range(k + ((lane - k % LANES + LANES) % LANES), m_act, LANES):
            val = col_norms[world, j]
            if val > best:
                best = val
                best_col = j
        winner = wp.tile_extract(wp.tile_argmax(wp.tile(best)), 0)
        pivot = wp.tile_extract(wp.tile(best_col), winner)

        exact_part = float(0.0)
        for i in range(k + ((lane - k % LANES + LANES) % LANES), m_act, LANES):
            v = M_small[world, i, pivot]
            exact_part += v * v
        norm = wp.sqrt(wp.tile_extract(wp.tile_sum(wp.tile(exact_part)), 0))
        if not (norm > rank_tol):
            break
        if pivot != k:
            for i in range(lane, m_act, LANES):
                tmp = M_small[world, i, k]
                M_small[world, i, k] = M_small[world, i, pivot]
                M_small[world, i, pivot] = tmp
            if lane == 0:
                tp = perm_small[world, k]
                perm_small[world, k] = perm_small[world, pivot]
                perm_small[world, pivot] = tp
                cn = col_norms[world, k]
                col_norms[world, k] = col_norms[world, pivot]
                col_norms[world, pivot] = cn
                rn = ref_norms[world, k]
                ref_norms[world, k] = ref_norms[world, pivot]
                ref_norms[world, pivot] = rn
            _barrier()

        head = M_small[world, k, k]
        diag = -norm if head >= 0.0 else norm
        denom = head - diag
        tau = (diag - head) / diag
        inv_denom = 1.0 / denom
        if lane == 0:
            q_tau[world, k] = tau
            M_small[world, k, k] = diag
        for i in range(k + 1 + ((lane - (k + 1) % LANES + LANES) % LANES), m_act, LANES):
            M_small[world, i, k] = M_small[world, i, k] * inv_denom
        _barrier()

        for j in range(k + 1 + ((lane - (k + 1) % LANES + LANES) % LANES), m_act, LANES):
            dot = M_small[world, k, j]
            for i in range(k + 1, m_act):
                dot += M_small[world, i, k] * M_small[world, i, j]
            s = tau * dot
            M_small[world, k, j] = M_small[world, k, j] - s
            for i in range(k + 1, m_act):
                M_small[world, i, j] = M_small[world, i, j] - s * M_small[world, i, k]
            rkj = M_small[world, k, j]
            sq = col_norms[world, j] - rkj * rkj
            if sq <= 3.4526698e-4 * ref_norms[world, j]:
                sq = float(0.0)
                for i in range(k + 1, m_act):
                    v = M_small[world, i, j]
                    sq += v * v
                ref_norms[world, j] = sq
            col_norms[world, j] = sq
        _barrier()
        rank += 1

    if rank < m_act:
        for kk in range(rank):
            k = rank - 1 - kk
            tail_part = float(0.0)
            for j in range(rank + ((lane - rank % LANES + LANES) % LANES), m_act, LANES):
                v = M_small[world, k, j]
                tail_part += v * v
            tail_sq = wp.tile_extract(wp.tile_sum(wp.tile(tail_part)), 0)
            if tail_sq == 0.0:
                if lane == 0:
                    rz_tau[world, k] = 0.0
                _barrier()
                continue
            head = M_small[world, k, k]
            norm = wp.sqrt(head * head + tail_sq)
            diag = -norm if head >= 0.0 else norm
            denom = head - diag
            tau = (diag - head) / diag
            inv_denom = 1.0 / denom
            if lane == 0:
                rz_tau[world, k] = tau
                M_small[world, k, k] = diag
            for j in range(rank + ((lane - rank % LANES + LANES) % LANES), m_act, LANES):
                M_small[world, k, j] = M_small[world, k, j] * inv_denom
            _barrier()
            for i in range(lane, k, LANES):
                dot = M_small[world, i, k]
                for j in range(rank, m_act):
                    dot += M_small[world, k, j] * M_small[world, i, j]
                s = tau * dot
                M_small[world, i, k] = M_small[world, i, k] - s
                for j in range(rank, m_act):
                    M_small[world, i, j] = M_small[world, i, j] - s * M_small[world, k, j]
            _barrier()

    incompat = _qr_apply_solve_tiled(
        M_small, perm_small, row_scale, q_tau, rz_tau, world, lane, m_act, rank, r_small, u_small
    )

    corrections = refinement
    if error and regularization > 0.0:
        corrections += 1
    if corrections > 0:
        for a in range(lane, m_act, LANES):
            r_small[world, a] = u_small[world, a]
        _barrier()
        for correction in range(corrections):
            if lane == 0:
                _apply_damping_transposed_compact(
                    world, m_act, regularization, active_rows, row_class, diag_raw, lam, r_small
                )
            _barrier()
            _qr_apply_solve_tiled(
                M_small, perm_small, row_scale, q_tau, rz_tau, world, lane, m_act, rank, r_small, z_small
            )
            for a in range(lane, m_act, LANES):
                r_small[world, a] = z_small[world, a]
            _barrier()
            if correction < refinement:
                for a in range(lane, m_act, LANES):
                    u_small[world, a] = u_small[world, a] + r_small[world, a]
                _barrier()
            else:
                delta_sq = float(0.0)
                u_sq = float(0.0)
                for a in range(lane, m_act, LANES):
                    for b in range(m_act):
                        c_ab = C_small[world, a, b]
                        delta_sq += r_small[world, a] * c_ab * r_small[world, b]
                        u_sq += u_small[world, a] * c_ab * u_small[world, b]
                delta_sq = wp.tile_extract(wp.tile_sum(wp.tile(delta_sq)), 0)
                u_sq = wp.tile_extract(wp.tile_sum(wp.tile(u_sq)), 0)
                if lane == 0:
                    error[world] = wp.sqrt(wp.max(delta_sq, 0.0) / wp.max(u_sq, 1.0e-30))

    bad_part = int(0)
    if lane == 0 and rank == 0 and b_sq > 1.0e-30:
        bad_part = 1
    for a in range(lane, m_act, LANES):
        ua = u_small[world, a]
        if not wp.isfinite(ua):
            bad_part = 1
        u_full[world, active_rows[world, a]] = ua
    failed = int(wp.tile_extract(wp.tile_sum(wp.tile(bad_part)), 0) > 0)
    if lane == 0:
        singular_flag[world] = failed
        incompat_bit = 65536 if (rank < m_act and incompat > 1.0e-3) else 0
        rank_def_flag[world] = ((m_act - rank) | incompat_bit) if failed == 0 else 0


IMPLICIT_UNDETERMINED = wp.constant(8192)
# A null direction of the undamped system counts as moving the bodies when its velocity energy n^T C n exceeds this
# fraction of |n|^2 max(C_aa). Redundant rows that share one body point (four corners of a box, a pinch) give
# 1e-12 to 1e-9 in float32; a pusher's friction sharing the load of a sliding box gives 1e-2.
UNDETERMINED_VELOCITY_TOLERANCE = wp.constant(1.0e-5)
# Largest null space of the undamped compact system that mf_compact_null_projection handles.
NULL_MAX = wp.constant(16)


@wp.kernel
def mf_compact_null_projection(
    active_count: wp.array[int],
    active_rows: wp.array2d[int],
    unsupported_flag: wp.array[int],
    singular_flag: wp.array[int],
    rank_def_flag: wp.array[int],
    M_small: wp.array3d[float],
    row_scale: wp.array2d[float],
    q_tau: wp.array2d[float],
    C_small: wp.array3d[float],
    lam_bar: wp.array2d[float],
    # outputs
    lam_bar_out: wp.array2d[float],
    null_q: wp.array3d[float],
):
    """Project the right side of the damped compact solve onto the range of the undamped ``M_AA^T``.

    Reads the factors ``mf_compact_qr_solve`` left for ``eps = 0``: ``S^-1 M_AA^T P = Q R`` with ``rank`` Householder
    reflectors. Each trailing column ``q = Q e_k``, ``k >= rank``, is a direction of ``S^-1 lam_bar`` that no ``u``
    reaches, and ``n = S^-1 q`` is a null direction of ``M_AA``. The undamped solve drops that part of the right side
    (least squares); the damped solve ``(M_AA + E)^T u = lam_bar`` instead puts about ``(q . S^-1 lam_bar) / eps``
    along the null direction, which grows as the damping shrinks. The kernel removes it for the null directions that
    do not move the bodies (velocity energy ``n^T C n`` at most ``UNDETERMINED_VELOCITY_TOLERANCE`` of
    ``|n|^2 max(C_aa)``, as redundant rows on one body point give); a direction that moves them (a sliding split) keeps
    the damped solve's choice. Writes ``lam_bar - S sum_k q_k q_k^T S^-1 lam_bar`` on the active rows (other rows are
    the caller's copy of ``lam_bar``); ``null_q`` is scratch for the ``q_k``. The corrections of
    ``implicit_refinement`` are not projected: their right side ``E u`` is of order ``eps`` along a null direction, so
    the damped solve does not amplify it. A null space larger than ``NULL_MAX`` is left unprojected.
    """
    world = wp.tid()
    m_act = active_count[world]
    if m_act == 0 or m_act > COMPACT_MAX or unsupported_flag[world] > 0 or singular_flag[world] != 0:
        return
    nullity = rank_def_flag[world] & 65535
    if nullity == 0 or nullity > NULL_MAX:
        return
    rank = m_act - nullity
    c_max = float(0.0)
    for a in range(m_act):
        c_max = wp.max(c_max, C_small[world, a, a])
    if c_max <= 0.0:
        return
    count = int(0)
    for kk in range(nullity):
        k = rank + kk
        # q = Q e_k = H_0 ... H_(rank-1) e_k, H_j = I - tau_j v_j v_j^T, v_j = e_j + sum_(i > j) M[i, j] e_i.
        for i in range(m_act):
            null_q[world, count, i] = wp.where(i == k, 1.0, 0.0)
        for jj in range(rank):
            j = rank - 1 - jj
            dot = null_q[world, count, j]
            for i in range(j + 1, m_act):
                dot += M_small[world, i, j] * null_q[world, count, i]
            s = q_tau[world, j] * dot
            null_q[world, count, j] = null_q[world, count, j] - s
            for i in range(j + 1, m_act):
                null_q[world, count, i] = null_q[world, count, i] - s * M_small[world, i, j]
        n_sq = float(0.0)
        energy = float(0.0)
        for a in range(m_act):
            na = null_q[world, count, a] / row_scale[world, a]
            n_sq += na * na
            cn = float(0.0)
            for b in range(m_act):
                cn += C_small[world, a, b] * (null_q[world, count, b] / row_scale[world, b])
            energy += na * cn
        if n_sq > 0.0 and energy <= UNDETERMINED_VELOCITY_TOLERANCE * n_sq * c_max:
            count += 1
    for kk in range(count):
        dot = float(0.0)
        for i in range(m_act):
            dot += null_q[world, kk, i] * (lam_bar_out[world, active_rows[world, i]] / row_scale[world, i])
        for i in range(m_act):
            row = active_rows[world, i]
            lam_bar_out[world, row] = lam_bar_out[world, row] - dot * null_q[world, kk, i] * row_scale[world, i]


@wp.kernel
def mf_compact_undetermined_velocity(
    active_count: wp.array[int],
    unsupported_flag: wp.array[int],
    singular_flag: wp.array[int],
    rank_def_flag: wp.array[int],
    M_small: wp.array3d[float],
    row_scale: wp.array2d[float],
    q_tau: wp.array2d[float],
    C_small: wp.array3d[float],
    y: wp.array2d[float],
    # outputs
    measure: wp.array[float],
    flags: wp.array[int],
):
    """Whether the rank-deficient undamped compact solve leaves undetermined a direction that moves the bodies.

    Reads the factors ``mf_compact_qr_solve`` (or its tiled form) left for ``eps = 0``: ``S^-1 M_AA^T P = Q R`` with
    row scales ``S`` and ``rank`` Householder reflectors below the diagonal. The trailing columns ``Q e_k``,
    ``k >= rank``, span the null space of ``M_AA S^-1``, so ``n = S^-1 Q e_k`` are the null directions of ``M_AA``:
    impulse changes that satisfy every linearized row equation. One whose velocity energy ``n^T C n`` is not about
    zero changes the step's velocities, so the forward's split along it is set by the sweeps' path (their start and
    order), not by the fixed point the adjoint linearizes. ``measure`` gets the largest
    ``n^T C n / (|n|^2 max(C_aa))`` and ``flags`` the IMPLICIT_UNDETERMINED bit above the tolerance.
    """
    world = wp.tid()
    measure[world] = 0.0
    m_act = active_count[world]
    if m_act == 0 or m_act > COMPACT_MAX or unsupported_flag[world] > 0 or singular_flag[world] != 0:
        return
    nullity = rank_def_flag[world] & 65535
    if nullity == 0:
        return
    rank = m_act - nullity
    c_max = float(0.0)
    for a in range(m_act):
        c_max = wp.max(c_max, C_small[world, a, a])
    if c_max <= 0.0:
        return
    largest = float(0.0)
    for k in range(rank, m_act):
        for i in range(m_act):
            y[world, i] = wp.where(i == k, 1.0, 0.0)
        # Q e_k = H_0 ... H_(rank-1) e_k, H_j = I - tau_j v_j v_j^T, v_j = e_j + sum_(i > j) M[i, j] e_i.
        for jj in range(rank):
            j = rank - 1 - jj
            dot = y[world, j]
            for i in range(j + 1, m_act):
                dot += M_small[world, i, j] * y[world, i]
            s = q_tau[world, j] * dot
            y[world, j] = y[world, j] - s
            for i in range(j + 1, m_act):
                y[world, i] = y[world, i] - s * M_small[world, i, j]
        for i in range(m_act):
            y[world, i] = y[world, i] / row_scale[world, i]
        n_sq = float(0.0)
        energy = float(0.0)
        for a in range(m_act):
            n_sq += y[world, a] * y[world, a]
            row = float(0.0)
            for b in range(m_act):
                row += C_small[world, a, b] * y[world, b]
            energy += y[world, a] * row
        if n_sq > 0.0:
            largest = wp.max(largest, energy / (n_sq * c_max))
    measure[world] = largest
    if largest > UNDETERMINED_VELOCITY_TOLERANCE:
        flags[world] = flags[world] | IMPLICIT_UNDETERMINED


@wp.kernel
def mf_compact_lu_solve(
    row_count: wp.array[int],
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    row_mu: wp.array2d[float],
    diag_raw: wp.array2d[float],
    lam: wp.array2d[float],
    lam_bar: wp.array2d[float],
    row_diag: wp.array2d[float],
    row_w: wp.array2d[float],
    regularize: int,
    torsion: int,
    torsion_group: wp.array2d[int],
    torsion_radius: wp.array2d[float],
    patches: int,
    ring: wp.array2d[int],
    regularization: float,
    refinement: int,
    row_class: wp.array2d[int],
    alpha_buf: wp.array2d[float],
    active_rows: wp.array2d[int],
    row_to_active: wp.array2d[int],
    active_count: wp.array[int],
    unsupported_flag: wp.array[int],
    C_small: wp.array3d[float],
    M_small: wp.array3d[float],
    perm_small: wp.array2d[int],
    u_small: wp.array2d[float],
    z_small: wp.array2d[float],
    r_small: wp.array2d[float],
    # outputs
    u_full: wp.array2d[float],
    singular_flag: wp.array[int],
    error: wp.array[float],
):
    """Build M_AA, factor with partial pivoting, solve M_AA^T u_A = lam_bar_A (+ refinement) for m_act <= 64."""
    world = wp.tid()
    m_act = active_count[world]
    if m_act == 0 or m_act > COMPACT_MAX or unsupported_flag[world] > 0:
        return
    m = row_count[world]

    for a in range(m_act):
        i = active_rows[world, a]
        cls = row_class[world, i]
        if cls == ROW_ACTIVE:
            reg = (
                regularization * diag_raw[world, i]
                + regularized_compliance(world, i, regularize, row_type, row_w) * row_diag[world, i]
            )
            for b in range(m_act):
                M_small[world, a, b] = C_small[world, a, b] + wp.where(a == b, reg, 0.0)
        elif cls == ROW_STICK or cls == ROW_SPIN_STICK:
            reg = regularization * diag_raw[world, i]
            for b in range(m_act):
                M_small[world, a, b] = C_small[world, a, b] + wp.where(a == b, reg, 0.0)
        elif cls == ROW_DRIVE:
            reg = alpha_buf[world, i]
            for b in range(m_act):
                M_small[world, a, b] = C_small[world, a, b] + wp.where(a == b, reg, 0.0)
        elif cls == ROW_DRIVE_HELD:
            for b in range(m_act):
                M_small[world, a, b] = wp.where(a == b, 1.0, 0.0)
        elif cls == ROW_SLIDE_RADIAL:
            sib = i + 1
            a_sib = a + 1
            parent = row_parent[world, i]
            mu = row_mu[world, i]
            t0 = lam[world, i]
            t1 = lam[world, sib]
            rho = wp.sqrt(t0 * t0 + t1 * t1)
            d0 = t0 / rho
            d1 = t1 / rho
            p0 = -d1
            p1 = d0
            alpha = alpha_buf[world, sib]
            for b in range(m_act):
                j = active_rows[world, b]
                radial = wp.where(b == a, d0, 0.0) + wp.where(b == a_sib, d1, 0.0)
                M_small[world, a, b] = radial - wp.where(_in_ring(row_type, ring, patches, world, parent, j), mu, 0.0)
                M_small[world, a_sib, b] = (
                    p0 * C_small[world, a, b]
                    + p1 * C_small[world, a_sib, b]
                    + wp.where(b == a, alpha * p0, 0.0)
                    + wp.where(b == a_sib, alpha * p1, 0.0)
                )
        elif cls == ROW_SPIN_SLIDE:
            kind = row_type[world, i]
            tau = lam[world, i]
            if kind == PGS_CONSTRAINT_TYPE_CONTACT_SPIN:
                parent = row_parent[world, i]
                slope = -wp.sign(tau) * wp.max(row_mu[world, i], 0.0)
                for b in range(m_act):
                    j = active_rows[world, b]
                    M_small[world, a, b] = wp.where(b == a, 1.0, 0.0) + wp.where(
                        _in_ring(row_type, ring, patches, world, parent, j), slope, 0.0
                    )
            else:
                sign_radius = wp.sign(tau) * torsion_radius[world, i]
                for b in range(m_act):
                    j = active_rows[world, b]
                    M_small[world, a, b] = spin_slide_entry(
                        world, i, j, m, sign_radius, row_type, row_parent, row_mu, torsion_group, lam
                    )

    # Partial-pivoting LU on m_act x m_act.
    for a in range(m_act):
        perm_small[world, a] = a
        r_small[world, a] = lam_bar[world, active_rows[world, a]]

    singular = int(0)
    for k in range(m_act):
        pivot = k
        best = wp.abs(M_small[world, k, k])
        for a in range(k + 1, m_act):
            val = wp.abs(M_small[world, a, k])
            if val > best:
                best = val
                pivot = a
        if pivot != k:
            for b in range(m_act):
                tmp = M_small[world, k, b]
                M_small[world, k, b] = M_small[world, pivot, b]
                M_small[world, pivot, b] = tmp
            tp = perm_small[world, k]
            perm_small[world, k] = perm_small[world, pivot]
            perm_small[world, pivot] = tp
        diag = M_small[world, k, k]
        if diag == 0.0:
            singular += 1
            M_small[world, k, k] = 1.0
            diag = 1.0
        inv = 1.0 / diag
        for a in range(k + 1, m_act):
            factor = M_small[world, a, k] * inv
            M_small[world, a, k] = factor
            if factor != 0.0:
                for b in range(k + 1, m_act):
                    M_small[world, a, b] = M_small[world, a, b] - factor * M_small[world, k, b]

    _solve_transposed(M_small, perm_small, world, m_act, r_small, z_small, u_small)

    corrections = refinement
    if error:
        corrections += 1
    for a in range(m_act):
        r_small[world, a] = u_small[world, a]
    for correction in range(corrections):
        _apply_damping_transposed_compact(world, m_act, regularization, active_rows, row_class, diag_raw, lam, r_small)
        _solve_transposed(M_small, perm_small, world, m_act, r_small, z_small, r_small)
        if correction < refinement:
            for a in range(m_act):
                u_small[world, a] = u_small[world, a] + r_small[world, a]
        else:
            delta_sq = float(0.0)
            u_sq = float(0.0)
            for a in range(m_act):
                for b in range(m_act):
                    c_ab = C_small[world, a, b]
                    delta_sq += r_small[world, a] * c_ab * r_small[world, b]
                    u_sq += u_small[world, a] * c_ab * u_small[world, b]
            error[world] = wp.sqrt(wp.max(delta_sq, 0.0) / wp.max(u_sq, 1.0e-30))

    for a in range(m_act):
        u_full[world, active_rows[world, a]] = u_small[world, a]
    singular_flag[world] = singular


@wp.kernel
def mf_compact_lu_solve_tiled(
    row_count: wp.array[int],
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    row_mu: wp.array2d[float],
    diag_raw: wp.array2d[float],
    lam: wp.array2d[float],
    lam_bar: wp.array2d[float],
    row_diag: wp.array2d[float],
    row_w: wp.array2d[float],
    regularize: int,
    torsion: int,
    torsion_group: wp.array2d[int],
    torsion_radius: wp.array2d[float],
    patches: int,
    ring: wp.array2d[int],
    regularization: float,
    refinement: int,
    row_class: wp.array2d[int],
    alpha_buf: wp.array2d[float],
    active_rows: wp.array2d[int],
    row_to_active: wp.array2d[int],
    active_count: wp.array[int],
    unsupported_flag: wp.array[int],
    C_small: wp.array3d[float],
    M_small: wp.array3d[float],
    perm_small: wp.array2d[int],
    u_small: wp.array2d[float],
    z_small: wp.array2d[float],
    r_small: wp.array2d[float],
    # outputs
    u_full: wp.array2d[float],
    singular_flag: wp.array[int],
    error: wp.array[float],
):
    """Warp-tiled (32 lanes/world) compact LU solve for 1 <= m_act <= 64."""
    world, lane = wp.tid()
    m_act = active_count[world]
    if m_act == 0 or m_act > COMPACT_MAX or unsupported_flag[world] > 0:
        return
    m = row_count[world]

    for a in range(m_act):
        i = active_rows[world, a]
        cls = row_class[world, i]
        if cls == ROW_ACTIVE:
            reg = (
                regularization * diag_raw[world, i]
                + regularized_compliance(world, i, regularize, row_type, row_w) * row_diag[world, i]
            )
            for b in range(lane, m_act, LANES):
                M_small[world, a, b] = C_small[world, a, b] + wp.where(a == b, reg, 0.0)
        elif cls == ROW_STICK or cls == ROW_SPIN_STICK:
            reg = regularization * diag_raw[world, i]
            for b in range(lane, m_act, LANES):
                M_small[world, a, b] = C_small[world, a, b] + wp.where(a == b, reg, 0.0)
        elif cls == ROW_DRIVE:
            reg = alpha_buf[world, i]
            for b in range(lane, m_act, LANES):
                M_small[world, a, b] = C_small[world, a, b] + wp.where(a == b, reg, 0.0)
        elif cls == ROW_DRIVE_HELD:
            for b in range(lane, m_act, LANES):
                M_small[world, a, b] = wp.where(a == b, 1.0, 0.0)
        elif cls == ROW_SLIDE_RADIAL:
            sib = i + 1
            a_sib = a + 1
            parent = row_parent[world, i]
            mu = row_mu[world, i]
            t0 = lam[world, i]
            t1 = lam[world, sib]
            rho = wp.sqrt(t0 * t0 + t1 * t1)
            d0 = t0 / rho
            d1 = t1 / rho
            p0 = -d1
            p1 = d0
            alpha = alpha_buf[world, sib]
            for b in range(lane, m_act, LANES):
                j = active_rows[world, b]
                radial = wp.where(b == a, d0, 0.0) + wp.where(b == a_sib, d1, 0.0)
                M_small[world, a, b] = radial - wp.where(_in_ring(row_type, ring, patches, world, parent, j), mu, 0.0)
                M_small[world, a_sib, b] = (
                    p0 * C_small[world, a, b]
                    + p1 * C_small[world, a_sib, b]
                    + wp.where(b == a, alpha * p0, 0.0)
                    + wp.where(b == a_sib, alpha * p1, 0.0)
                )
        elif cls == ROW_SPIN_SLIDE:
            kind = row_type[world, i]
            tau = lam[world, i]
            if kind == PGS_CONSTRAINT_TYPE_CONTACT_SPIN:
                parent = row_parent[world, i]
                slope = -wp.sign(tau) * wp.max(row_mu[world, i], 0.0)
                for b in range(lane, m_act, LANES):
                    j = active_rows[world, b]
                    M_small[world, a, b] = wp.where(b == a, 1.0, 0.0) + wp.where(
                        _in_ring(row_type, ring, patches, world, parent, j), slope, 0.0
                    )
            else:
                sign_radius = wp.sign(tau) * torsion_radius[world, i]
                for b in range(lane, m_act, LANES):
                    j = active_rows[world, b]
                    M_small[world, a, b] = spin_slide_entry(
                        world, i, j, m, sign_radius, row_type, row_parent, row_mu, torsion_group, lam
                    )

    for a in range(lane, m_act, LANES):
        perm_small[world, a] = a
        r_small[world, a] = lam_bar[world, active_rows[world, a]]
    _barrier()

    singular = int(0)
    for k in range(m_act):
        best = float(-1.0)
        best_row = k
        for a in range(k + (lane - k % LANES + LANES) % LANES, m_act, LANES):
            val = wp.abs(M_small[world, a, k])
            if val > best:
                best = val
                best_row = a
        winner = wp.tile_extract(wp.tile_argmax(wp.tile(best)), 0)
        pivot = wp.tile_extract(wp.tile(best_row), winner)
        if pivot != k:
            for b in range(lane, m_act, LANES):
                tmp = M_small[world, k, b]
                M_small[world, k, b] = M_small[world, pivot, b]
                M_small[world, pivot, b] = tmp
            if lane == 0:
                tp = perm_small[world, k]
                perm_small[world, k] = perm_small[world, pivot]
                perm_small[world, pivot] = tp
        _barrier()
        diag = M_small[world, k, k]
        if diag == 0.0:
            singular += 1
            diag = 1.0
        _barrier()
        if lane == 0 and M_small[world, k, k] == 0.0:
            M_small[world, k, k] = 1.0
        inv = 1.0 / diag
        for a in range(k + 1 + ((lane - (k + 1) % LANES + LANES) % LANES), m_act, LANES):
            factor = M_small[world, a, k] * inv
            M_small[world, a, k] = factor
            if factor != 0.0:
                for b in range(k + 1, m_act):
                    M_small[world, a, b] = M_small[world, a, b] - factor * M_small[world, k, b]
    _barrier()

    _solve_transposed_tiled(M_small, perm_small, world, lane, m_act, r_small, z_small, u_small)

    corrections = refinement
    if error:
        corrections += 1
    for a in range(lane, m_act, LANES):
        r_small[world, a] = u_small[world, a]
    _barrier()
    for correction in range(corrections):
        if lane == 0:
            _apply_damping_transposed_compact(
                world, m_act, regularization, active_rows, row_class, diag_raw, lam, r_small
            )
        _barrier()
        _solve_transposed_tiled(M_small, perm_small, world, lane, m_act, r_small, z_small, r_small)
        if correction < refinement:
            for a in range(lane, m_act, LANES):
                u_small[world, a] = u_small[world, a] + r_small[world, a]
            _barrier()
        else:
            delta_sq = float(0.0)
            u_sq = float(0.0)
            for a in range(lane, m_act, LANES):
                for b in range(m_act):
                    c_ab = C_small[world, a, b]
                    delta_sq += r_small[world, a] * c_ab * r_small[world, b]
                    u_sq += u_small[world, a] * c_ab * u_small[world, b]
            delta_sq = wp.tile_extract(wp.tile_sum(wp.tile(delta_sq)), 0)
            u_sq = wp.tile_extract(wp.tile_sum(wp.tile(u_sq)), 0)
            if lane == 0:
                error[world] = wp.sqrt(wp.max(delta_sq, 0.0) / wp.max(u_sq, 1.0e-30))

    for a in range(lane, m_act, LANES):
        u_full[world, active_rows[world, a]] = u_small[world, a]
    if lane == 0:
        singular_flag[world] = singular


# ---------------------------------------------------------------------------
# Matrix-free right-preconditioned GMRES path for worlds with m_act > COMPACT_MAX
# ---------------------------------------------------------------------------


@wp.kernel
def gmres_vk_precond_to_q(
    row_count: wp.array[int],
    row_type: wp.array2d[int],
    row_class: wp.array2d[int],
    diag_raw: wp.array2d[float],
    row_diag: wp.array2d[float],
    row_w: wp.array2d[float],
    regularize: int,
    regularization: float,
    lam: wp.array2d[float],
    alpha_buf: wp.array2d[float],
    active_count: wp.array[int],
    unsupported_flag: wp.array[int],
    converged: wp.array[int],
    V: wp.array3d[float],
    k: int,
    z_out: wp.array2d[float],
    q_out: wp.array2d[float],
    y_out: wp.array2d[float],
):
    """Fused z = P^{-1} V[k], q = B^T z, y_out = 0 for m_act > 64 (replaces 3 launches per GMRES step)."""
    world, i = wp.tid()
    if active_count[world] <= COMPACT_MAX or unsupported_flag[world] > 0 or converged[world] != 0:
        return
    if i >= row_count[world]:
        return
    cls = row_class[world, i]
    y_out[world, i] = 0.0
    if cls == ROW_ACTIVE:
        d = (
            diag_raw[world, i] * (1.0 + regularization)
            + regularized_compliance(world, i, regularize, row_type, row_w) * row_diag[world, i]
        )
        z = V[world, k, i] / d if d > 1.0e-20 else V[world, k, i]
        z_out[world, i] = z
        q_out[world, i] = z
    elif cls == ROW_STICK or cls == ROW_SPIN_STICK:
        d = diag_raw[world, i] * (1.0 + regularization)
        z = V[world, k, i] / d if d > 1.0e-20 else V[world, k, i]
        z_out[world, i] = z
        q_out[world, i] = z
    elif cls == ROW_DRIVE:
        d = diag_raw[world, i] + alpha_buf[world, i]
        z = V[world, k, i] / d if d > 1.0e-20 else V[world, k, i]
        z_out[world, i] = z
        q_out[world, i] = z
    elif cls == ROW_DRIVE_HELD:
        z_out[world, i] = V[world, k, i]
        q_out[world, i] = 0.0
    elif cls == ROW_SPIN_SLIDE:
        z_out[world, i] = V[world, k, i]
        q_out[world, i] = 0.0
    elif cls == ROW_SLIDE_RADIAL:
        sib = i + 1
        t0 = lam[world, i]
        t1 = lam[world, sib]
        rho = wp.sqrt(t0 * t0 + t1 * t1)
        d0 = t0 / rho
        d1 = t1 / rho
        alpha = alpha_buf[world, sib]
        s0 = diag_raw[world, i] + alpha
        s1 = diag_raw[world, sib] + alpha
        det = d0 * d0 * s1 + d1 * d1 * s0
        xi = V[world, k, i]
        xs = V[world, k, sib]
        if det > 1.0e-20:
            zi = (d0 * s1 * xi + d1 * s0 * xs) / det
            zs = (-d1 * xi + d0 * xs) / det
        else:
            zi = xi
            zs = xs
        z_out[world, i] = zi
        z_out[world, sib] = zs
        q_out[world, i] = -d1 * zs
        q_out[world, sib] = d0 * zs
    elif cls != ROW_SLIDE_TANGENT:
        z_out[world, i] = 0.0
        q_out[world, i] = 0.0


@wp.kernel
def gmres_apply_precond(
    row_count: wp.array[int],
    row_type: wp.array2d[int],
    row_class: wp.array2d[int],
    diag_raw: wp.array2d[float],
    row_diag: wp.array2d[float],
    row_w: wp.array2d[float],
    regularize: int,
    regularization: float,
    lam: wp.array2d[float],
    alpha_buf: wp.array2d[float],
    active_count: wp.array[int],
    unsupported_flag: wp.array[int],
    converged: wp.array[int],
    x_in: wp.array2d[float],
    z_out: wp.array2d[float],
):
    """Apply diagonal / 2x2-sliding-block inverse P^{-1} to x_in -> z_out for m_act > 64."""
    world, i = wp.tid()
    if active_count[world] <= COMPACT_MAX or unsupported_flag[world] > 0 or converged[world] != 0:
        return
    if i >= row_count[world]:
        return
    cls = row_class[world, i]
    if cls == ROW_ACTIVE:
        d = (
            diag_raw[world, i] * (1.0 + regularization)
            + regularized_compliance(world, i, regularize, row_type, row_w) * row_diag[world, i]
        )
        z_out[world, i] = x_in[world, i] / d if d > 1.0e-20 else x_in[world, i]
    elif cls == ROW_STICK or cls == ROW_SPIN_STICK:
        d = diag_raw[world, i] * (1.0 + regularization)
        z_out[world, i] = x_in[world, i] / d if d > 1.0e-20 else x_in[world, i]
    elif cls == ROW_DRIVE:
        d = diag_raw[world, i] + alpha_buf[world, i]
        z_out[world, i] = x_in[world, i] / d if d > 1.0e-20 else x_in[world, i]
    elif cls == ROW_DRIVE_HELD:
        z_out[world, i] = x_in[world, i]
    elif cls == ROW_SPIN_SLIDE:
        z_out[world, i] = x_in[world, i]
    elif cls == ROW_SLIDE_RADIAL:
        sib = i + 1
        t0 = lam[world, i]
        t1 = lam[world, sib]
        rho = wp.sqrt(t0 * t0 + t1 * t1)
        d0 = t0 / rho
        d1 = t1 / rho
        alpha = alpha_buf[world, sib]
        s0 = diag_raw[world, i] + alpha
        s1 = diag_raw[world, sib] + alpha
        det = d0 * d0 * s1 + d1 * d1 * s0
        if det > 1.0e-20:
            xi = x_in[world, i]
            xs = x_in[world, sib]
            z_out[world, i] = (d0 * s1 * xi + d1 * s0 * xs) / det
            z_out[world, sib] = (-d1 * xi + d0 * xs) / det
        else:
            z_out[world, i] = x_in[world, i]
            z_out[world, sib] = x_in[world, sib]
    elif cls != ROW_SLIDE_TANGENT:
        z_out[world, i] = 0.0


@wp.kernel
def gmres_form_q_and_zero_y(
    row_count: wp.array[int],
    row_class: wp.array2d[int],
    lam: wp.array2d[float],
    active_count: wp.array[int],
    unsupported_flag: wp.array[int],
    converged: wp.array[int],
    x_in: wp.array2d[float],
    q_out: wp.array2d[float],
    y_out: wp.array2d[float],
):
    """Form q = B^T x_in (the vector multiplied by C^T) and zero y_out for m_act > 64."""
    world, i = wp.tid()
    if active_count[world] <= COMPACT_MAX or unsupported_flag[world] > 0 or converged[world] != 0:
        return
    if i >= row_count[world]:
        return
    cls = row_class[world, i]
    q = float(0.0)
    if cls == ROW_ACTIVE or cls == ROW_STICK or cls == ROW_SPIN_STICK or cls == ROW_DRIVE:
        q = x_in[world, i]
    elif cls == ROW_SLIDE_RADIAL:
        t0 = lam[world, i]
        t1 = lam[world, i + 1]
        q = -(t1 / wp.sqrt(t0 * t0 + t1 * t1)) * x_in[world, i + 1]
    elif cls == ROW_SLIDE_TANGENT:
        t0 = lam[world, i - 1]
        t1 = lam[world, i]
        q = (t0 / wp.sqrt(t0 * t0 + t1 * t1)) * x_in[world, i]
    q_out[world, i] = q
    y_out[world, i] = 0.0


@wp.kernel
def gmres_add_sparse_mt(
    row_count: wp.array[int],
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    row_mu: wp.array2d[float],
    diag_raw: wp.array2d[float],
    row_diag: wp.array2d[float],
    row_w: wp.array2d[float],
    regularize: int,
    regularization: float,
    torsion: int,
    torsion_group: wp.array2d[int],
    torsion_radius: wp.array2d[float],
    patches: int,
    ring: wp.array2d[int],
    lam: wp.array2d[float],
    row_class: wp.array2d[int],
    alpha_buf: wp.array2d[float],
    active_rows: wp.array2d[int],
    row_to_active: wp.array2d[int],
    active_count: wp.array[int],
    unsupported_flag: wp.array[int],
    converged: wp.array[int],
    x_in: wp.array2d[float],
    y_io: wp.array2d[float],
):
    """Add diagonal and sparse sliding/spin terms of M^T x_in into y_io (already holding C^T B^T x_in)."""
    world = wp.tid()
    m_act = active_count[world]
    if m_act <= COMPACT_MAX or unsupported_flag[world] > 0 or converged[world] != 0:
        return
    m = row_count[world]
    for a in range(m_act):
        i = active_rows[world, a]
        cls = row_class[world, i]
        xi = x_in[world, i]
        if cls == ROW_ACTIVE:
            reg = (
                regularization * diag_raw[world, i]
                + regularized_compliance(world, i, regularize, row_type, row_w) * row_diag[world, i]
            )
            y_io[world, i] = y_io[world, i] + reg * xi
        elif cls == ROW_STICK or cls == ROW_SPIN_STICK:
            y_io[world, i] = y_io[world, i] + regularization * diag_raw[world, i] * xi
        elif cls == ROW_DRIVE:
            y_io[world, i] = y_io[world, i] + alpha_buf[world, i] * xi
        elif cls == ROW_DRIVE_HELD:
            y_io[world, i] = y_io[world, i] + xi
        elif cls == ROW_SLIDE_RADIAL:
            sib = i + 1
            xs = x_in[world, sib]
            t0 = lam[world, i]
            t1 = lam[world, sib]
            rho = wp.sqrt(t0 * t0 + t1 * t1)
            d0 = t0 / rho
            d1 = t1 / rho
            p0 = -d1
            p1 = d0
            alpha = alpha_buf[world, sib]
            y_io[world, i] = y_io[world, i] + d0 * xi + alpha * p0 * xs
            y_io[world, sib] = y_io[world, sib] + d1 * xi + alpha * p1 * xs
            parent = row_parent[world, i]
            mu = row_mu[world, i]
            if patches == 0:
                if row_to_active[world, parent] >= 0:
                    y_io[world, parent] = y_io[world, parent] - mu * xi
            else:
                for b in range(m_act):
                    j = active_rows[world, b]
                    if _in_ring(row_type, ring, patches, world, parent, j):
                        y_io[world, j] = y_io[world, j] - mu * xi
        elif cls == ROW_SPIN_SLIDE:
            kind = row_type[world, i]
            tau = lam[world, i]
            if kind == PGS_CONSTRAINT_TYPE_CONTACT_SPIN:
                y_io[world, i] = y_io[world, i] + xi
                parent = row_parent[world, i]
                slope = -wp.sign(tau) * wp.max(row_mu[world, i], 0.0)
                if patches == 0:
                    if row_to_active[world, parent] >= 0:
                        y_io[world, parent] = y_io[world, parent] + slope * xi
                else:
                    for b in range(m_act):
                        j = active_rows[world, b]
                        if _in_ring(row_type, ring, patches, world, parent, j):
                            y_io[world, j] = y_io[world, j] + slope * xi
            elif torsion != 0:
                sign_radius = wp.sign(tau) * torsion_radius[world, i]
                for b in range(m_act):
                    j = active_rows[world, b]
                    val = spin_slide_entry(
                        world, i, j, m, sign_radius, row_type, row_parent, row_mu, torsion_group, lam
                    )
                    if val != 0.0:
                        y_io[world, j] = y_io[world, j] + val * xi


@wp.func
def _gmres_record_residual(residual: wp.array[float], world: int, res_norm: float, b_norm: float):
    """Raise ``residual[world]`` to the relative residual ``res_norm / ||b||``; a non-finite one stores NaN."""
    rel = float(0.0)
    if res_norm > 1.0e-30:
        rel = res_norm / wp.max(b_norm, 1.0e-30)
    if not wp.isfinite(rel):
        residual[world] = wp.nan
    elif rel > residual[world]:
        residual[world] = rel


@wp.kernel
def gmres_init_restart(
    active_rows: wp.array2d[int],
    active_count: wp.array[int],
    unsupported_flag: wp.array[int],
    singular_flag: wp.array[int],
    b_vec: wp.array2d[float],
    y_au: wp.array2d[float],
    is_first: int,
    V: wp.array3d[float],
    beta_buf: wp.array[float],
    b_norm_buf: wp.array[float],
    converged: wp.array[int],
    residual: wp.array[float],
):
    """Initialize GMRES Arnoldi vector V[world, 0, :] = r / ||r|| where r = b - A u.

    A converged world raises ``residual`` (optional) to its relative residual ``||r|| / ||b||``.
    """
    world = wp.tid()
    m_act = active_count[world]
    if m_act <= COMPACT_MAX or unsupported_flag[world] > 0 or singular_flag[world] > 0:
        converged[world] = 1
        return
    if is_first == 0 and converged[world] != 0:
        return
    r_sq = float(0.0)
    b_sq = float(0.0)
    for a in range(m_act):
        i = active_rows[world, a]
        bi = b_vec[world, i]
        b_sq += bi * bi
        ri = bi if is_first != 0 else (bi - y_au[world, i])
        V[world, 0, i] = ri
        r_sq += ri * ri
    b_norm = wp.sqrt(b_sq)
    if is_first != 0:
        b_norm_buf[world] = b_norm
    beta = wp.sqrt(r_sq)
    beta_buf[world] = beta
    if beta <= GMRES_TOL * wp.max(b_norm_buf[world], 1.0e-30) or beta <= 1.0e-30:
        converged[world] = 1
        if residual:
            _gmres_record_residual(residual, world, beta, b_norm_buf[world])
        return
    converged[world] = 0
    inv_beta = 1.0 / beta
    for a in range(m_act):
        i = active_rows[world, a]
        V[world, 0, i] = V[world, 0, i] * inv_beta


@wp.kernel
def gmres_copy_vk(
    active_rows: wp.array2d[int],
    active_count: wp.array[int],
    unsupported_flag: wp.array[int],
    converged: wp.array[int],
    V: wp.array3d[float],
    k: int,
    x_out: wp.array2d[float],
):
    world, a = wp.tid()
    m_act = active_count[world]
    if m_act <= COMPACT_MAX or unsupported_flag[world] > 0 or converged[world] != 0 or a >= m_act:
        return
    i = active_rows[world, a]
    x_out[world, i] = V[world, k, i]


@wp.kernel
def gmres_arnoldi_step(
    active_rows: wp.array2d[int],
    active_count: wp.array[int],
    unsupported_flag: wp.array[int],
    converged: wp.array[int],
    k: int,
    y_vec: wp.array2d[float],
    V: wp.array3d[float],
    H: wp.array3d[float],
):
    """2-pass Modified Gram-Schmidt for Arnoldi step k (one warp per world on CUDA, 1 thread on CPU)."""
    world = wp.tid()
    m_act = active_count[world]
    if m_act <= COMPACT_MAX or unsupported_flag[world] > 0 or converged[world] != 0:
        return
    for j in range(k + 1):
        H[world, j, k] = 0.0
    # Two MGS passes eliminate loss of orthogonality in float32.
    for _pass in range(2):
        for j in range(k + 1):
            dot = float(0.0)
            for a in range(m_act):
                i = active_rows[world, a]
                dot += y_vec[world, i] * V[world, j, i]
            H[world, j, k] = H[world, j, k] + dot
            for a in range(m_act):
                i = active_rows[world, a]
                y_vec[world, i] = y_vec[world, i] - dot * V[world, j, i]
    nrm_sq = float(0.0)
    for a in range(m_act):
        i = active_rows[world, a]
        v = y_vec[world, i]
        nrm_sq += v * v
    h_next = wp.sqrt(nrm_sq)
    H[world, k + 1, k] = h_next
    if h_next > 1.0e-12:
        inv_h = 1.0 / h_next
        for a in range(m_act):
            i = active_rows[world, a]
            V[world, k + 1, i] = y_vec[world, i] * inv_h
    else:
        for a in range(m_act):
            i = active_rows[world, a]
            V[world, k + 1, i] = 0.0


@wp.kernel
def gmres_arnoldi_step_tiled(
    active_rows: wp.array2d[int],
    active_count: wp.array[int],
    unsupported_flag: wp.array[int],
    converged: wp.array[int],
    k: int,
    y_vec: wp.array2d[float],
    V: wp.array3d[float],
    H: wp.array3d[float],
):
    """Warp-tiled 2-pass Modified Gram-Schmidt for Arnoldi step k."""
    world, lane = wp.tid()
    m_act = active_count[world]
    if m_act <= COMPACT_MAX or unsupported_flag[world] > 0 or converged[world] != 0:
        return
    if lane == 0:
        for j in range(k + 1):
            H[world, j, k] = 0.0
    _barrier()
    for _pass in range(2):
        for j in range(k + 1):
            part = float(0.0)
            for a in range(lane, m_act, LANES):
                i = active_rows[world, a]
                part += y_vec[world, i] * V[world, j, i]
            dot = wp.tile_extract(wp.tile_sum(wp.tile(part)), 0)
            if lane == 0:
                H[world, j, k] = H[world, j, k] + dot
            for a in range(lane, m_act, LANES):
                i = active_rows[world, a]
                y_vec[world, i] = y_vec[world, i] - dot * V[world, j, i]
    part_sq = float(0.0)
    for a in range(lane, m_act, LANES):
        i = active_rows[world, a]
        v = y_vec[world, i]
        part_sq += v * v
    h_next = wp.sqrt(wp.tile_extract(wp.tile_sum(wp.tile(part_sq)), 0))
    if lane == 0:
        H[world, k + 1, k] = h_next
    if h_next > 1.0e-12:
        inv_h = 1.0 / h_next
        for a in range(lane, m_act, LANES):
            i = active_rows[world, a]
            V[world, k + 1, i] = y_vec[world, i] * inv_h
    else:
        for a in range(lane, m_act, LANES):
            i = active_rows[world, a]
            V[world, k + 1, i] = 0.0


@wp.kernel
def gmres_solve_hessenberg_and_combine(
    active_rows: wp.array2d[int],
    active_count: wp.array[int],
    unsupported_flag: wp.array[int],
    converged: wp.array[int],
    K: int,
    beta_buf: wp.array[float],
    H: wp.array3d[float],
    V: wp.array3d[float],
    g_rhs: wp.array2d[float],
    y_coeff: wp.array2d[float],
    x_comb: wp.array2d[float],
):
    """Solve (K+1)xK upper-Hessenberg least squares via Givens rotations and form x_comb = V[:, :K] y."""
    world = wp.tid()
    m_act = active_count[world]
    if m_act <= COMPACT_MAX or unsupported_flag[world] > 0 or converged[world] != 0:
        return
    for j in range(K + 1):
        g_rhs[world, j] = 0.0
    g_rhs[world, 0] = beta_buf[world]

    for j in range(K):
        h0 = H[world, j, j]
        h1 = H[world, j + 1, j]
        r = wp.sqrt(h0 * h0 + h1 * h1)
        if r > 1.0e-30:
            cs = h0 / r
            sn = h1 / r
            for col in range(j, K):
                a_val = H[world, j, col]
                b_val = H[world, j + 1, col]
                H[world, j, col] = cs * a_val + sn * b_val
                H[world, j + 1, col] = -sn * a_val + cs * b_val
            ga = g_rhs[world, j]
            gb = g_rhs[world, j + 1]
            g_rhs[world, j] = cs * ga + sn * gb
            g_rhs[world, j + 1] = -sn * ga + cs * gb

    # Back substitution on upper triangular H[:K, :K].
    for jj in range(K):
        j = K - 1 - jj
        val = g_rhs[world, j]
        for col in range(j + 1, K):
            val -= H[world, j, col] * y_coeff[world, col]
        diag = H[world, j, j]
        y_coeff[world, j] = val / diag if wp.abs(diag) > 1.0e-20 else 0.0

    for a in range(m_act):
        i = active_rows[world, a]
        acc = float(0.0)
        for j in range(K):
            acc += V[world, j, i] * y_coeff[world, j]
        x_comb[world, i] = acc


@wp.kernel
def gmres_add_update(
    active_rows: wp.array2d[int],
    active_count: wp.array[int],
    unsupported_flag: wp.array[int],
    converged: wp.array[int],
    z_upd: wp.array2d[float],
    u_full: wp.array2d[float],
):
    world, a = wp.tid()
    m_act = active_count[world]
    if m_act <= COMPACT_MAX or unsupported_flag[world] > 0 or converged[world] != 0 or a >= m_act:
        return
    i = active_rows[world, a]
    u_full[world, i] = u_full[world, i] + z_upd[world, i]


@wp.kernel
def gmres_check_final_residual(
    active_rows: wp.array2d[int],
    active_count: wp.array[int],
    unsupported_flag: wp.array[int],
    b_vec: wp.array2d[float],
    y_au: wp.array2d[float],
    b_norm_buf: wp.array[float],
    converged: wp.array[int],
    singular_flag: wp.array[int],
    residual: wp.array[float],
):
    """Verify final relative residual ||b - A u|| / ||b|| for m_act > 64; flag non-converged worlds as singular.

    Raises ``residual`` (optional) to the world's relative residual.
    """
    world = wp.tid()
    m_act = active_count[world]
    if m_act <= COMPACT_MAX or unsupported_flag[world] > 0 or singular_flag[world] > 0:
        return
    if converged[world] != 0:
        return
    r_sq = float(0.0)
    for a in range(m_act):
        i = active_rows[world, a]
        diff = b_vec[world, i] - y_au[world, i]
        r_sq += diff * diff
    res_norm = wp.sqrt(r_sq)
    b_norm = b_norm_buf[world]
    if residual:
        _gmres_record_residual(residual, world, res_norm, b_norm)
    if (not wp.isfinite(res_norm)) or res_norm > GMRES_FAIL_TOL * wp.max(b_norm, 1.0e-30):
        singular_flag[world] = singular_flag[world] + 1
    else:
        converged[world] = 1


@wp.kernel
def gmres_apply_damping_transposed(
    active_rows: wp.array2d[int],
    active_count: wp.array[int],
    unsupported_flag: wp.array[int],
    singular_flag: wp.array[int],
    regularization: float,
    row_class: wp.array2d[int],
    diag_raw: wp.array2d[float],
    lam: wp.array2d[float],
    r_in: wp.array2d[float],
    r_out: wp.array2d[float],
):
    """r_out = E^T r_in on active rows for worlds with m_act > 64 (damping refinement / error estimate)."""
    world = wp.tid()
    m_act = active_count[world]
    if m_act <= COMPACT_MAX or unsupported_flag[world] > 0 or singular_flag[world] > 0:
        return
    for a in range(m_act):
        i = active_rows[world, a]
        cls = row_class[world, i]
        if cls == ROW_ACTIVE or cls == ROW_STICK or cls == ROW_SPIN_STICK:
            r_out[world, i] = regularization * diag_raw[world, i] * r_in[world, i]
        elif cls == ROW_SLIDE_TANGENT:
            t0 = lam[world, i - 1]
            t1 = lam[world, i]
            rho = wp.sqrt(t0 * t0 + t1 * t1)
            shift = regularization * 0.5 * (diag_raw[world, i - 1] + diag_raw[world, i]) * r_in[world, i]
            r_out[world, i - 1] = -shift * t1 / rho
            r_out[world, i] = shift * t0 / rho
        elif cls != ROW_SLIDE_RADIAL:
            r_out[world, i] = 0.0


@wp.kernel
def gmres_copy_active_vec(
    active_rows: wp.array2d[int],
    active_count: wp.array[int],
    unsupported_flag: wp.array[int],
    singular_flag: wp.array[int],
    src: wp.array2d[float],
    dst: wp.array2d[float],
    add_mode: int,
):
    """Copy or accumulate src into dst on active rows for worlds with m_act > 64."""
    world, a = wp.tid()
    m_act = active_count[world]
    if m_act <= COMPACT_MAX or unsupported_flag[world] > 0 or singular_flag[world] > 0 or a >= m_act:
        return
    i = active_rows[world, a]
    if add_mode != 0:
        dst[world, i] = dst[world, i] + src[world, i]
    else:
        dst[world, i] = src[world, i]


@wp.kernel
def gmres_compute_c_norm_error(
    active_rows: wp.array2d[int],
    active_count: wp.array[int],
    unsupported_flag: wp.array[int],
    singular_flag: wp.array[int],
    delta: wp.array2d[float],
    c_delta: wp.array2d[float],
    u_full: wp.array2d[float],
    c_u: wp.array2d[float],
    error: wp.array[float],
):
    """error[world] = sqrt(max(delta^T C delta, 0) / max(u^T C u, 1e-30)) for m_act > 64."""
    world = wp.tid()
    m_act = active_count[world]
    if m_act <= COMPACT_MAX or unsupported_flag[world] > 0 or singular_flag[world] > 0:
        return
    delta_sq = float(0.0)
    u_sq = float(0.0)
    for a in range(m_act):
        i = active_rows[world, a]
        delta_sq += delta[world, i] * c_delta[world, i]
        u_sq += u_full[world, i] * c_u[world, i]
    error[world] = wp.sqrt(wp.max(delta_sq, 0.0) / wp.max(u_sq, 1.0e-30))


# ---------------------------------------------------------------------------
# Rank-1 C_bar scatter directly into J.grad, Y.grad, rhs.grad, diag.grad
# ---------------------------------------------------------------------------


@wp.kernel
def mf_compute_b_bar(
    row_count: wp.array[int],
    row_type: wp.array2d[int],
    row_w: wp.array2d[float],
    regularize: int,
    lam: wp.array2d[float],
    row_class: wp.array2d[int],
    u_full: wp.array2d[float],
    unsupported_flag: wp.array[int],
    singular_flag: wp.array[int],
    rank_def_flag: wp.array[int],
    # outputs
    b_bar: wp.array2d[float],
    rhs_bar: wp.array2d[float],
    row_diag_bar: wp.array2d[float],
    status: wp.array[int],
    rank_def_status: wp.array[int],
    error: wp.array[float],
    flags: wp.array[int],
):
    """Compute b_bar = -B^T u, accumulate rhs_bar and row_diag_bar, poison unsupported/failed worlds."""
    world = wp.tid()
    m = row_count[world]
    if m == 0:
        return
    unsup = unsupported_flag[world]
    sing = singular_flag[world]
    if unsup > 0 or sing > 0:
        for i in range(m):
            b_bar[world, i] = 0.0
            rhs_bar[world, i] = wp.nan
        if error:
            error[world] = wp.nan
        wp.atomic_add(status, 0, unsup)
        wp.atomic_add(status, 1, sing)
        return
    rdef = rank_def_flag[world]
    dropped = rdef & 65535
    if dropped > 0:
        wp.atomic_add(rank_def_status, 0, dropped)
    if (rdef & 65536) != 0:
        wp.atomic_add(rank_def_status, 1, 1)
        if flags:
            wp.atomic_or(flags, world, IMPLICIT_LEAST_SQUARES)

    for i in range(m):
        cls = row_class[world, i]
        b = float(0.0)
        if cls == ROW_ACTIVE or cls == ROW_STICK or cls == ROW_SPIN_STICK or cls == ROW_DRIVE:
            b = -u_full[world, i]
            if cls == ROW_ACTIVE:
                compliance = regularized_compliance(world, i, regularize, row_type, row_w)
                if compliance != 0.0:
                    row_diag_bar[world, i] = row_diag_bar[world, i] + b * compliance * lam[world, i]
        elif cls == ROW_SLIDE_RADIAL:
            t0 = lam[world, i]
            t1 = lam[world, i + 1]
            rho = wp.sqrt(t0 * t0 + t1 * t1)
            b = (t1 / rho) * u_full[world, i + 1]
        elif cls == ROW_SLIDE_TANGENT:
            t0 = lam[world, i - 1]
            t1 = lam[world, i]
            rho = wp.sqrt(t0 * t0 + t1 * t1)
            b = -(t0 / rho) * u_full[world, i]
        b_bar[world, i] = b
        if b != 0.0:
            rhs_bar[world, i] = rhs_bar[world, i] + b


@wp.kernel
def mf_drive_row_bar(
    row_count: wp.array[int],
    row_type: wp.array2d[int],
    row_class: wp.array2d[int],
    lam: wp.array2d[float],
    u_full: wp.array2d[float],
    unsupported_flag: wp.array[int],
    singular_flag: wp.array[int],
    drive_bias: wp.array2d[float],
    drive_velocity_scale: wp.array2d[float],
    drive_impulse_scale: wp.array2d[float],
    # outputs, accumulated
    drive_bias_bar: wp.array2d[float],
    drive_velocity_scale_bar: wp.array2d[float],
    drive_impulse_scale_bar: wp.array2d[float],
    drive_max_impulse_bar: wp.array2d[float],
):
    """The drive update's parameter adjoints of each drive row; failed worlds get NaN, as their rhs adjoint does."""
    world, i = wp.tid()
    if i >= row_count[world] or row_type[world, i] != PGS_CONSTRAINT_TYPE_JOINT_TARGET:
        return
    if unsupported_flag[world] > 0 or singular_flag[world] > 0:
        drive_bias_bar[world, i] = wp.nan
        return
    drive_row_bar(
        world,
        i,
        row_class[world, i],
        lam[world, i],
        u_full[world, i],
        drive_bias,
        drive_velocity_scale,
        drive_impulse_scale,
        drive_bias_bar,
        drive_velocity_scale_bar,
        drive_impulse_scale_bar,
        drive_max_impulse_bar,
    )


@wp.kernel
def mf_row_mu_bar(
    row_count: wp.array[int],
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    patches: int,
    ring: wp.array2d[int],
    torsion: int,
    torsion_group: wp.array2d[int],
    torsion_radius: wp.array2d[float],
    lam: wp.array2d[float],
    row_class: wp.array2d[int],
    u_full: wp.array2d[float],
    unsupported_flag: wp.array[int],
    singular_flag: wp.array[int],
    # outputs, accumulated
    row_mu_bar: wp.array2d[float],
):
    """Accumulate the Coulomb coefficient adjoint of each sliding friction pair and sliding contact-torsion row.

    A sliding pair's radial equation ``d^T dlambda_t - mu dload = load dmu`` and a sliding spin row's
    ``dtau - s r (mu dL - sum d|lambda_t|) = s r L dmu`` (``L`` the group's normal load) are the only held equations
    in which the coefficient appears: sticking rows and normal rows do not depend on it. So ``mu_bar_i = load * u_i``
    on the pair's first row, which carries the coefficient, and ``s r L u_i`` on the spin row. Rolling and free-body
    spin rows keep theirs constant. Poisoned worlds get NaN, as their other input adjoints do.
    """
    world, i = wp.tid()
    m = row_count[world]
    if i >= m:
        return
    cls = row_class[world, i]
    kind = row_type[world, i]
    spin = cls == ROW_SPIN_SLIDE and kind == PGS_CONSTRAINT_TYPE_TORSION and torsion != 0
    if not spin and (cls != ROW_SLIDE_RADIAL or kind != PGS_CONSTRAINT_TYPE_FRICTION):
        return
    if unsupported_flag[world] > 0 or singular_flag[world] > 0:
        row_mu_bar[world, i] = wp.nan
        return
    load = float(0.0)
    if spin:
        for n in range(m):
            if row_type[world, n] == PGS_CONSTRAINT_TYPE_CONTACT and torsion_group[world, n] == i:
                load += wp.max(lam[world, n], 0.0)
        load = wp.sign(lam[world, i]) * torsion_radius[world, i] * load
    else:
        load = ring_load(row_type, ring, patches, world, row_parent[world, i], m, lam)
    row_mu_bar[world, i] = row_mu_bar[world, i] + load * u_full[world, i]


@wp.kernel
def mf_rank1_reduce(
    J: wp.array3d[float],
    Y: wp.array3d[float],
    lam: wp.array2d[float],
    b_bar: wp.array2d[float],
    group_to_art: wp.array[int],
    art_to_world: wp.array[int],
    row_count: wp.array[int],
    q_Y: wp.array2d[float],
    q_J: wp.array2d[float],
):
    """q_Y[g, d] = sum_j lam[w, j] Y[g, j, d]; q_J[g, d] = sum_j b_bar[w, j] J[g, j, d]."""
    g, d = wp.tid()
    world = art_to_world[group_to_art[g]]
    m = row_count[world]
    sy = float(0.0)
    sj = float(0.0)
    for j in range(m):
        lj = lam[world, j]
        bj = b_bar[world, j]
        if lj != 0.0:
            sy += lj * Y[g, j, d]
        if bj != 0.0:
            sj += bj * J[g, j, d]
    q_Y[g, d] = sy
    q_J[g, d] = sj


@wp.kernel
def mf_rank1_scatter(
    lam: wp.array2d[float],
    b_bar: wp.array2d[float],
    q_Y: wp.array2d[float],
    q_J: wp.array2d[float],
    group_to_art: wp.array[int],
    art_to_world: wp.array[int],
    row_count: wp.array[int],
    n_dofs: int,
    J_bar: wp.array3d[float],
    Y_bar: wp.array3d[float],
):
    """Rank-1 scatter of C_bar = b_bar lam^T into J_bar and Y_bar in O(m * n_dofs)."""
    g, i, d = wp.tid()
    if d >= n_dofs:
        return
    world = art_to_world[group_to_art[g]]
    if i >= row_count[world]:
        return
    bi = b_bar[world, i]
    li = lam[world, i]
    if bi != 0.0:
        J_bar[g, i, d] = J_bar[g, i, d] + bi * q_Y[g, d]
    if li != 0.0:
        Y_bar[g, i, d] = Y_bar[g, i, d] + li * q_J[g, d]


# ---------------------------------------------------------------------------
# Coupled patches (friction_patch_limit_surface="ellipsoid")
# ---------------------------------------------------------------------------
#
# A coupled patch's four tangent rows are solved on the ball |y| <= mu N of y = (F, kappa e.g) (see
# friction.patch_ellipsoid_solve). The adjoint rewrites those rows in the basis lambda = T lambda'' whose columns are
# M Q U[:, 0], M Q U[:, 1], the null couple M (0, e_perp) and M Q U[:, 2], with U = I while the patch sticks and an
# orthonormal U = (y_hat, p1, p2) while it slides. There the rows are a sticking triple and a null row, or two
# sliding pairs: (y_hat, p1) with radius mu N, and (null, p2) with radius zero, at lambda'' = (|y|, 0, |y|, 0).
# Gradients return through T; the twist axis e follows the operator, which adds a term the basis change omits.


@wp.func
def _ellipsoid_rows(i: int, first: int) -> wp.vec4i:
    return wp.vec4i(i, i + 1, first, first + 1)


@wp.func
def _mat16(block: wp.array3d[float], world: int, i: int) -> wp.mat44:
    return wp.mat44(
        block[world, i, 0], block[world, i, 1], block[world, i, 2], block[world, i, 3],
        block[world, i, 4], block[world, i, 5], block[world, i, 6], block[world, i, 7],
        block[world, i, 8], block[world, i, 9], block[world, i, 10], block[world, i, 11],
        block[world, i, 12], block[world, i, 13], block[world, i, 14], block[world, i, 15],
    )  # fmt: skip


@wp.func
def _store16(block: wp.array3d[float], world: int, i: int, value: wp.mat44):
    for a in range(4):
        for b in range(4):
            block[world, i, 4 * a + b] = value[a, b]


@wp.kernel
def mf_ellipsoid_accum_block(
    J: wp.array3d[float],
    Y: wp.array3d[float],
    world_group_start: wp.array[int],
    world_groups: wp.array[int],
    row_count: wp.array[int],
    ellipsoid_partner: wp.array2d[int],
    n_dofs: int,
    first_group: int,
    block: wp.array3d[float],
):
    """``block[world, i] = C`` on the four rows of the coupled patch whose lower anchor's first tangent row is i."""
    world, i = wp.tid()
    if i >= row_count[world] or ellipsoid_partner[world, i] < 0:
        return
    rows = _ellipsoid_rows(i, ellipsoid_partner[world, i])
    for a in range(4):
        for b in range(4):
            total = float(0.0)
            if first_group == 0:
                total = block[world, i, 4 * a + b]
            for e in range(world_group_start[world], world_group_start[world + 1]):
                g = world_groups[e]
                for d in range(n_dofs):
                    total += J[g, rows[a], d] * Y[g, rows[b], d]
            block[world, i, 4 * a + b] = total


@wp.kernel
def mf_ellipsoid_basis(
    row_count: wp.array[int],
    row_type: wp.array2d[int],
    row_mu: wp.array2d[float],
    ring: wp.array2d[int],
    ellipsoid_partner: wp.array2d[int],
    block: wp.array3d[float],
    lam: wp.array2d[float],
    lam_bar: wp.array2d[float],
    regularization: float,
    slide_tolerance: float,
    # outputs: the basis, the twist axis term, and the rewritten rows (the arrays hold copies of every other row)
    basis: wp.array3d[float],
    axis_term: wp.array3d[float],
    twist_row: wp.array2d[wp.vec3],
    w: wp.array2d[float],
    lam_t: wp.array2d[float],
    lam_bar_t: wp.array2d[float],
    mu_t: wp.array2d[float],
    diag_raw_t: wp.array2d[float],
    ell_class: wp.array2d[int],
    ell_alpha: wp.array2d[float],
):
    """Classify each coupled patch at the solved impulses and rewrite its four rows in the basis ``T``."""
    world, i = wp.tid()
    m = row_count[world]
    if i >= m or ellipsoid_partner[world, i] < 0:
        return
    first = ellipsoid_partner[world, i]
    rows = _ellipsoid_rows(i, first)
    # The operator from its upper triangle, as the forward solve forms it.
    C = _mat16(block, world, i)
    for a in range(4):
        for b in range(a):
            C[a, b] = C[b, a]
    x = wp.vec4(lam[world, rows[0]], lam[world, rows[1]], lam[world, rows[2]], lam[world, rows[3]])
    wx = wp.vec4(w[world, rows[0]], w[world, rows[1]], w[world, rows[2]], w[world, rows[3]])
    total = row_mu[world, rows[0]] + row_mu[world, rows[2]]
    s1 = float(0.5)
    if total > 0.0:
        s1 = row_mu[world, rows[0]] / total
    s2 = 1.0 - s1
    kappa = -row_mu[world, rows[1]]
    load = float(0.0)
    label = ring[world, i - 1]
    for j in range(m):
        if row_type[world, j] == PGS_CONSTRAINT_TYPE_CONTACT and ring[world, j] == label:
            load += lam[world, j]
    bound = total * load
    T = wp.identity(4, dtype=float)
    classes = wp.vec4i(ROW_FROZEN, ROW_FROZEN, ROW_FROZEN, ROW_FROZEN)
    alpha = wp.vec4(0.0)
    lam_new = x
    D_theta = wp.mat44(0.0)
    u2 = wp.vec3(0.0)
    if bound > 0.0 and kappa > 0.0:
        M = wp.mat44(s1, 0.0, -1.0, 0.0, 0.0, s1, 0.0, -1.0, s2, 0.0, 1.0, 0.0, 0.0, s2, 0.0, 1.0)
        Az = wp.transpose(M) * C * M
        ga = Az[2, 2]
        gc = Az[2, 3]
        gd = Az[3, 3]
        gap = wp.sqrt((ga - gd) * (ga - gd) + 4.0 * gc * gc)
        largest = 0.5 * (ga + gd + gap)
        e = wp.vec2(gc, largest - ga)
        if ga >= gd:
            e = wp.vec2(largest - gd, gc)
        if wp.length(e) > 0.0:
            e = wp.normalize(e)
        else:
            e = wp.vec2(1.0, 0.0)
        perp = wp.vec2(-e[1], e[0])
        q = 1.0 / kappa
        Q = wp.matrix(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, q * e[0], 0.0, 0.0, q * e[1], shape=(4, 3), dtype=float)
        g = wp.vec2(s1 * x[2] - s2 * x[0], s1 * x[3] - s2 * x[1])
        y = wp.vec3(x[0] + x[2], x[1] + x[3], kappa * wp.dot(e, g))
        MQ = M * Q
        wy = wp.transpose(MQ) * wx
        Ay = wp.transpose(Q) * Az * Q
        norm = wp.length(y)
        # The Jacobi trial, as pair_sticks takes it: a zero impulse has no slip direction and sticks.
        trial = y
        for k in range(3):
            if Ay[k, k] > 0.0:
                trial[k] = trial[k] - wy[k] / Ay[k, k]
        sticks = norm == 0.0 or wp.length(trial) < bound * (1.0 - slide_tolerance)
        U = wp.identity(3, dtype=float)
        if not sticks:
            unit = y / norm
            helper = wp.vec3(1.0, 0.0, 0.0)
            if wp.abs(unit[0]) > 0.6:
                helper = wp.vec3(0.0, 1.0, 0.0)
            p1 = wp.normalize(wp.cross(unit, helper))
            p2 = wp.cross(unit, p1)
            U = wp.matrix_from_cols(unit, p1, p2)
        MQU = MQ * U
        null = M * wp.vec4(0.0, 0.0, perp[0], perp[1])
        T = wp.matrix_from_cols(
            wp.vec4(MQU[0, 0], MQU[1, 0], MQU[2, 0], MQU[3, 0]),
            wp.vec4(MQU[0, 1], MQU[1, 1], MQU[2, 1], MQU[3, 1]),
            null,
            wp.vec4(MQU[0, 2], MQU[1, 2], MQU[2, 2], MQU[3, 2]),
        )
        y_t = wp.transpose(U) * y
        lam_new = wp.vec4(y_t[0], y_t[1], wp.dot(perp, g), y_t[2])
        Ct = wp.transpose(T) * C * T
        if sticks:
            classes = wp.vec4i(ROW_STICK, ROW_STICK, ROW_FROZEN, ROW_STICK)
        else:
            classes = wp.vec4i(ROW_SLIDE_RADIAL, ROW_SLIDE_TANGENT, ROW_SLIDE_RADIAL, ROW_SLIDE_TANGENT)
            lam_new = wp.vec4(norm, 0.0, norm, 0.0)
            nu = wp.max(-wp.dot(y, wy) / norm, 0.0) / norm
            alpha[1] = nu + regularization * 0.5 * (Ct[0, 0] + Ct[1, 1])
            alpha[3] = nu + regularization * 0.5 * (Ct[2, 2] + Ct[3, 3])
        for k in range(4):
            diag_raw_t[world, rows[k]] = Ct[k, k]
        # Twist-axis term: the twist row's velocity q e.(w_2 - w_1) turns with e, de = e_perp (e_perp^T dG e) / gap.
        if gap > 0.0:
            gv = wp.vec2(wx[2] - wx[0], wx[3] - wx[1])
            n0 = wp.vec4(-1.0, 0.0, 1.0, 0.0)
            n1 = wp.vec4(0.0, -1.0, 0.0, 1.0)
            D_theta = (q * wp.dot(perp, gv) / gap) * (
                perp[0] * e[0] * wp.outer(n0, n0)
                + (perp[0] * e[1] + perp[1] * e[0]) * wp.outer(n0, n1)
                + perp[1] * e[1] * wp.outer(n1, n1)
            )
        u2 = wp.vec3(U[2, 0], U[2, 1], U[2, 2])
    xb = wp.vec4(lam_bar[world, rows[0]], lam_bar[world, rows[1]], lam_bar[world, rows[2]], lam_bar[world, rows[3]])
    w_t = wp.transpose(T) * wx
    xb_t = wp.transpose(T) * xb
    for k in range(4):
        r = rows[k]
        w[world, r] = w_t[k]
        lam_t[world, r] = lam_new[k]
        lam_bar_t[world, r] = xb_t[k]
        ell_class[world, r] = classes[k]
        ell_alpha[world, r] = alpha[k]
    if bound <= 0.0 or kappa <= 0.0:
        for k in range(4):
            diag_raw_t[world, rows[k]] = C[k, k]
    mu_t[world, rows[0]] = total
    mu_t[world, rows[1]] = total
    mu_t[world, rows[2]] = 0.0
    mu_t[world, rows[3]] = total
    _store16(basis, world, i, T)
    _store16(axis_term, world, i, D_theta)
    twist_row[world, i] = u2


@wp.kernel
def mf_ellipsoid_rotate_rows(
    J: wp.array3d[float],
    Y: wp.array3d[float],
    group_to_art: wp.array[int],
    art_to_world: wp.array[int],
    row_count: wp.array[int],
    ellipsoid_partner: wp.array2d[int],
    basis: wp.array3d[float],
    n_dofs: int,
    J_t: wp.array3d[float],
    Y_t: wp.array3d[float],
):
    """``J_t = T^T J`` and ``Y_t = T^T Y`` on each coupled patch's rows; the arrays hold copies of every other row."""
    g, i, d = wp.tid()
    if d >= n_dofs:
        return
    world = art_to_world[group_to_art[g]]
    if i >= row_count[world] or ellipsoid_partner[world, i] < 0:
        return
    rows = _ellipsoid_rows(i, ellipsoid_partner[world, i])
    T = _mat16(basis, world, i)
    j = wp.vec4(J[g, rows[0], d], J[g, rows[1], d], J[g, rows[2], d], J[g, rows[3], d])
    y = wp.vec4(Y[g, rows[0], d], Y[g, rows[1], d], Y[g, rows[2], d], Y[g, rows[3], d])
    j_t = wp.transpose(T) * j
    y_t = wp.transpose(T) * y
    for k in range(4):
        J_t[g, rows[k], d] = j_t[k]
        Y_t[g, rows[k], d] = y_t[k]


@wp.kernel
def mf_ellipsoid_restore(
    row_count: wp.array[int],
    ellipsoid_partner: wp.array2d[int],
    basis: wp.array3d[float],
    axis_term: wp.array3d[float],
    twist_row: wp.array2d[wp.vec3],
    # outputs
    b_bar: wp.array2d[float],
    rhs_bar: wp.array2d[float],
    block_bar: wp.array3d[float],
):
    """Return a coupled patch's ``b_bar`` to its own rows, ``b = T b''``, and form the twist axis's ``C_bar`` block."""
    world, i = wp.tid()
    if i >= row_count[world] or ellipsoid_partner[world, i] < 0:
        return
    rows = _ellipsoid_rows(i, ellipsoid_partner[world, i])
    b_t = wp.vec4(b_bar[world, rows[0]], b_bar[world, rows[1]], b_bar[world, rows[2]], b_bar[world, rows[3]])
    b = _mat16(basis, world, i) * b_t
    for k in range(4):
        r = rows[k]
        b_bar[world, r] = b[k]
        rhs_bar[world, r] = rhs_bar[world, r] + (b[k] - b_t[k])
    # The twist row's equations, (U^T w_y)_k for the y columns, see q (e_perp . g_v) d theta in w_y[2].
    u2 = twist_row[world, i]
    gamma = u2[0] * b_t[0] + u2[1] * b_t[1] + u2[2] * b_t[3]
    _store16(block_bar, world, i, gamma * _mat16(axis_term, world, i))


@wp.kernel
def mf_ellipsoid_block_scatter(
    J: wp.array3d[float],
    Y: wp.array3d[float],
    group_to_art: wp.array[int],
    art_to_world: wp.array[int],
    row_count: wp.array[int],
    ellipsoid_partner: wp.array2d[int],
    block_bar: wp.array3d[float],
    n_dofs: int,
    J_bar: wp.array3d[float],
    Y_bar: wp.array3d[float],
):
    """Scatter each coupled patch's 4x4 ``C_bar`` block into ``J_bar`` and ``Y_bar`` (``C = J Y^T``)."""
    g, i, d = wp.tid()
    if d >= n_dofs:
        return
    world = art_to_world[group_to_art[g]]
    if i >= row_count[world] or ellipsoid_partner[world, i] < 0:
        return
    rows = _ellipsoid_rows(i, ellipsoid_partner[world, i])
    K = _mat16(block_bar, world, i)
    j = wp.vec4(J[g, rows[0], d], J[g, rows[1], d], J[g, rows[2], d], J[g, rows[3], d])
    y = wp.vec4(Y[g, rows[0], d], Y[g, rows[1], d], Y[g, rows[2], d], Y[g, rows[3], d])
    j_bar = K * y
    y_bar = wp.transpose(K) * j
    for k in range(4):
        J_bar[g, rows[k], d] = J_bar[g, rows[k], d] + j_bar[k]
        Y_bar[g, rows[k], d] = Y_bar[g, rows[k], d] + y_bar[k]


# ---------------------------------------------------------------------------
# Matrix-free forward residual & velocity-limit helpers (no dense C)
# ---------------------------------------------------------------------------


@wp.func
def _mf_row_dot_dv(
    J0: wp.array3d[float],
    wg_start0: wp.array[int],
    wg_groups0: wp.array[int],
    n_dofs0: int,
    dv0: wp.array2d[float],
    J1: wp.array3d[float],
    wg_start1: wp.array[int],
    wg_groups1: wp.array[int],
    n_dofs1: int,
    dv1: wp.array2d[float],
    world: int,
    row: int,
) -> float:
    """``J_row . dv`` over the world's articulations of both size groups."""
    total = float(0.0)
    for e in range(wg_start0[world], wg_start0[world + 1]):
        g = wg_groups0[e]
        for k in range(n_dofs0):
            total += J0[g, row, k] * dv0[g, k]
    if n_dofs1 > 0:
        for e in range(wg_start1[world], wg_start1[world + 1]):
            g = wg_groups1[e]
            for k in range(n_dofs1):
                total += J1[g, row, k] * dv1[g, k]
    return total


@wp.func
def _mf_row_dot_row(
    J0: wp.array3d[float],
    Y0: wp.array3d[float],
    wg_start0: wp.array[int],
    wg_groups0: wp.array[int],
    n_dofs0: int,
    J1: wp.array3d[float],
    Y1: wp.array3d[float],
    wg_start1: wp.array[int],
    wg_groups1: wp.array[int],
    n_dofs1: int,
    world: int,
    row_a: int,
    row_b: int,
) -> float:
    """``C[row_a, row_b] = J_a . Y_b`` over the world's articulations of both size groups."""
    total = float(0.0)
    for e in range(wg_start0[world], wg_start0[world + 1]):
        g = wg_groups0[e]
        for k in range(n_dofs0):
            total += J0[g, row_a, k] * Y0[g, row_b, k]
    if n_dofs1 > 0:
        for e in range(wg_start1[world], wg_start1[world + 1]):
            g = wg_groups1[e]
            for k in range(n_dofs1):
                total += J1[g, row_a, k] * Y1[g, row_b, k]
    return total


@wp.func
def _mf_apply_row(
    Y0: wp.array3d[float],
    wg_start0: wp.array[int],
    wg_groups0: wp.array[int],
    n_dofs0: int,
    dv0: wp.array2d[float],
    Y1: wp.array3d[float],
    wg_start1: wp.array[int],
    wg_groups1: wp.array[int],
    n_dofs1: int,
    dv1: wp.array2d[float],
    world: int,
    row: int,
    delta: float,
):
    """``dv += Y_row delta`` over the world's articulations of both size groups."""
    for e in range(wg_start0[world], wg_start0[world + 1]):
        g = wg_groups0[e]
        for k in range(n_dofs0):
            dv0[g, k] = dv0[g, k] + Y0[g, row, k] * delta
    if n_dofs1 > 0:
        for e in range(wg_start1[world], wg_start1[world + 1]):
            g = wg_groups1[e]
            for k in range(n_dofs1):
                dv1[g, k] = dv1[g, k] + Y1[g, row, k] * delta


@wp.kernel
def mf_forward_residual_gs_sweep(
    row_count: wp.array[int],
    diag: wp.array2d[float],
    rhs: wp.array2d[float],
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    row_mu: wp.array2d[float],
    row_w: wp.array2d[float],
    regularize: int,
    patches: int,
    ring: wp.array2d[int],
    ellipsoid: int,
    ellipsoid_partner: wp.array2d[int],
    lam_in: wp.array2d[float],
    # Up to 2 articulation size groups (covers single-robot and robot+free-body scenes).
    J0: wp.array3d[float],
    Y0: wp.array3d[float],
    wg_start0: wp.array[int],
    wg_groups0: wp.array[int],
    n_dofs0: int,
    dv0: wp.array2d[float],
    J1: wp.array3d[float],
    Y1: wp.array3d[float],
    wg_start1: wp.array[int],
    wg_groups1: wp.array[int],
    n_dofs1: int,
    dv1: wp.array2d[float],
    drive_bias: wp.array2d[float],
    drive_velocity_scale: wp.array2d[float],
    drive_impulse_scale: wp.array2d[float],
    drive_max_impulse: wp.array2d[float],
    # outputs
    lam_out: wp.array2d[float],
    dlam_out: wp.array2d[float],
):
    """Exact matrix-free Gauss-Seidel PGS sweep (matches _dense_pgs_sweep with zero dense C)."""
    world = wp.tid()
    m = row_count[world]
    if m == 0:
        return
    for i in range(m):
        lam_out[world, i] = lam_in[world, i]
        dlam_out[world, i] = 0.0

    for i in range(m):
        kind = row_type[world, i]
        d = diag[world, i]
        if kind == PGS_CONSTRAINT_TYPE_FRICTION or kind == PGS_CONSTRAINT_TYPE_CONTACT_ROLLING:
            parent = row_parent[world, i]
            if i == pair_first_row(kind, parent) and i + 1 < m:
                first = -1
                if ellipsoid != 0:
                    first = ellipsoid_partner[world, i]
                if first != -1:
                    # A coupled patch: the lower anchor solves both anchors' rows on the patch ellipsoid.
                    if first >= 0:
                        rows = wp.vec4i(i, i + 1, first, first + 1)
                        r = wp.vec4(0.0)
                        x = wp.vec4(0.0)
                        A = wp.mat44(0.0)
                        for a in range(4):
                            r[a] = rhs[world, rows[a]] + _mf_row_dot_dv(
                                J0,
                                wg_start0,
                                wg_groups0,
                                n_dofs0,
                                dv0,
                                J1,
                                wg_start1,
                                wg_groups1,
                                n_dofs1,
                                dv1,
                                world,
                                rows[a],
                            )
                            x[a] = lam_out[world, rows[a]]
                            for b in range(a, 4):
                                A[a, b] = _mf_row_dot_row(
                                    J0,
                                    Y0,
                                    wg_start0,
                                    wg_groups0,
                                    n_dofs0,
                                    J1,
                                    Y1,
                                    wg_start1,
                                    wg_groups1,
                                    n_dofs1,
                                    world,
                                    rows[a],
                                    rows[b],
                                )
                                A[b, a] = A[a, b]
                        load = float(0.0)
                        for j in range(m):
                            if _in_ring(row_type, ring, patches, world, parent, j):
                                load += lam_out[world, j]
                        total = row_mu[world, i] + row_mu[world, first]
                        share = float(0.5)
                        if total > 0.0:
                            share = row_mu[world, i] / total
                        solved = patch_ellipsoid_solve(
                            A, r, x, share, 1.0 - share, -row_mu[world, i + 1], wp.max(total * load, 0.0), 1.0
                        )
                        for a in range(4):
                            row = rows[a]
                            delta = solved[a] - lam_out[world, row]
                            lam_out[world, row] = solved[a]
                            dlam_out[world, row] = solved[a] - lam_in[world, row]
                            if delta != 0.0:
                                _mf_apply_row(
                                    Y0,
                                    wg_start0,
                                    wg_groups0,
                                    n_dofs0,
                                    dv0,
                                    Y1,
                                    wg_start1,
                                    wg_groups1,
                                    n_dofs1,
                                    dv1,
                                    world,
                                    row,
                                    delta,
                                )
                    continue
                sib = i + 1
                ds = diag[world, sib]
                if d <= 0.0 and ds <= 0.0:
                    continue
                w0 = rhs[world, i]
                w1 = rhs[world, sib]
                for e in range(wg_start0[world], wg_start0[world + 1]):
                    g = wg_groups0[e]
                    for k in range(n_dofs0):
                        w0 += J0[g, i, k] * dv0[g, k]
                        w1 += J0[g, sib, k] * dv0[g, k]
                if n_dofs1 > 0:
                    for e in range(wg_start1[world], wg_start1[world + 1]):
                        g = wg_groups1[e]
                        for k in range(n_dofs1):
                            w0 += J1[g, i, k] * dv1[g, k]
                            w1 += J1[g, sib, k] * dv1[g, k]
                load = lam_out[world, parent]
                if patches != 0:
                    load = float(0.0)
                    for j in range(m):
                        if _in_ring(row_type, ring, patches, world, parent, j):
                            load += lam_out[world, j]
                radius = wp.max(row_mu[world, i] * load, 0.0)
                l0 = lam_out[world, i]
                l1 = lam_out[world, sib]
                c01 = float(0.0)
                for e in range(wg_start0[world], wg_start0[world + 1]):
                    g = wg_groups0[e]
                    for k in range(n_dofs0):
                        c01 += J0[g, i, k] * Y0[g, sib, k]
                if n_dofs1 > 0:
                    for e in range(wg_start1[world], wg_start1[world + 1]):
                        g = wg_groups1[e]
                        for k in range(n_dofs1):
                            c01 += J1[g, i, k] * Y1[g, sib, k]
                trial = friction_pair_candidate(d, c01, ds, wp.vec2(w0, w1), wp.vec2(l0, l1), radius, 1.0)
                t0 = trial[0]
                t1 = trial[1]
                nrm = wp.sqrt(t0 * t0 + t1 * t1)
                if nrm > radius and nrm > 0.0:
                    s = radius / nrm
                    t0 *= s
                    t1 *= s
                if radius <= 0.0:
                    t0 = 0.0
                    t1 = 0.0
                d0 = t0 - l0
                d1 = t1 - l1
                lam_out[world, i] = t0
                lam_out[world, sib] = t1
                dlam_out[world, i] = t0 - lam_in[world, i]
                dlam_out[world, sib] = t1 - lam_in[world, sib]
                if d0 != 0.0 or d1 != 0.0:
                    for e in range(wg_start0[world], wg_start0[world + 1]):
                        g = wg_groups0[e]
                        for k in range(n_dofs0):
                            dv0[g, k] = dv0[g, k] + Y0[g, i, k] * d0 + Y0[g, sib, k] * d1
                    if n_dofs1 > 0:
                        for e in range(wg_start1[world], wg_start1[world + 1]):
                            g = wg_groups1[e]
                            for k in range(n_dofs1):
                                dv1[g, k] = dv1[g, k] + Y1[g, i, k] * d0 + Y1[g, sib, k] * d1
            continue
        if d <= 0.0:
            continue
        if (
            kind == PGS_CONSTRAINT_TYPE_CONTACT
            or kind == PGS_CONSTRAINT_TYPE_JOINT_LIMIT
            or kind == PGS_CONSTRAINT_TYPE_MIMIC
            or kind == PGS_CONSTRAINT_TYPE_CONTACT_SPIN
            or kind == PGS_CONSTRAINT_TYPE_JOINT_TARGET
        ):
            wi = rhs[world, i]
            for e in range(wg_start0[world], wg_start0[world + 1]):
                g = wg_groups0[e]
                for k in range(n_dofs0):
                    wi += J0[g, i, k] * dv0[g, k]
            if n_dofs1 > 0:
                for e in range(wg_start1[world], wg_start1[world + 1]):
                    g = wg_groups1[e]
                    for k in range(n_dofs1):
                        wi += J1[g, i, k] * dv1[g, k]
            li = lam_out[world, i]
            if kind == PGS_CONSTRAINT_TYPE_JOINT_TARGET:
                # The force-drive update of _dense_pgs_sweep: a drive row's rhs is J v_hat, so wi is J v.
                max_impulse = drive_max_impulse[world, i]
                target = wp.clamp(
                    li * drive_impulse_scale[world, i] + wi * drive_velocity_scale[world, i] + drive_bias[world, i],
                    -max_impulse,
                    max_impulse,
                )
            elif kind == PGS_CONSTRAINT_TYPE_MIMIC:
                target = li - wi / d
            elif kind == PGS_CONSTRAINT_TYPE_CONTACT_SPIN:
                spin_load = lam_out[world, row_parent[world, i]]
                if patches != 0:
                    spin_load = float(0.0)
                    for j in range(m):
                        if _in_ring(row_type, ring, patches, world, row_parent[world, i], j):
                            spin_load += lam_out[world, j]
                spin_radius = wp.max(row_mu[world, i] * spin_load, 0.0)
                target = wp.clamp(li - wi / d, -spin_radius, spin_radius)
            else:
                comp = regularized_compliance(world, i, regularize, row_type, row_w) * d
                target = wp.max(li - (wi + comp * li) / (d + comp), 0.0)
            delta = target - li
            lam_out[world, i] = target
            dlam_out[world, i] = target - lam_in[world, i]
            if delta != 0.0:
                for e in range(wg_start0[world], wg_start0[world + 1]):
                    g = wg_groups0[e]
                    for k in range(n_dofs0):
                        dv0[g, k] = dv0[g, k] + Y0[g, i, k] * delta
                if n_dofs1 > 0:
                    for e in range(wg_start1[world], wg_start1[world + 1]):
                        g = wg_groups1[e]
                        for k in range(n_dofs1):
                            dv1[g, k] = dv1[g, k] + Y1[g, i, k] * delta


@wp.kernel
def mf_max_abs_residual(
    row_count: wp.array[int],
    vel_change: wp.array2d[float],
    forward_residual: wp.array[float],
):
    """Per-world max_i |C (lambda' - lambda)|_i."""
    world, i = wp.tid()
    if i >= row_count[world]:
        return
    val = wp.abs(vel_change[world, i])
    if not wp.isfinite(val):
        val = wp.inf
    wp.atomic_max(forward_residual, world, val)


@wp.kernel
def mf_collect_vlim_rows(
    row_count: wp.array[int],
    row_type: wp.array2d[int],
    diag_raw: wp.array2d[float],
    active_rows: wp.array2d[int],
    active_count: wp.array[int],
    unsupported_flag: wp.array[int],
):
    """Collect ALL mobile velocity-limit rows into active_rows (no truncation)."""
    world = wp.tid()
    m = row_count[world]
    n = int(0)
    for i in range(m):
        if row_type[world, i] == PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT and diag_raw[world, i] > 0.0:
            active_rows[world, n] = i
            n += 1
    active_count[world] = n
    unsupported_flag[world] = 0


@wp.kernel
def mf_solve_vlim_compact(
    active_count: wp.array[int],
    active_rows: wp.array2d[int],
    C_small: wp.array3d[float],
    change: wp.array2d[float],
    impulses: wp.array2d[float],
):
    """PGS on compact velocity-limit block C_ll lambda_l = change for 1 <= n <= COMPACT_MAX."""
    world = wp.tid()
    n = active_count[world]
    if n == 0 or n > COMPACT_MAX:
        return
    scale = float(0.0)
    for a in range(n):
        scale = wp.max(scale, wp.abs(change[world, active_rows[world, a]]))
    tolerance = 1.0e-7 * scale
    for _sweep in range(256):
        moved = float(0.0)
        for a in range(n):
            i = active_rows[world, a]
            value = change[world, i]
            for b in range(n):
                if b != a:
                    value -= C_small[world, a, b] * impulses[world, active_rows[world, b]]
            diag = C_small[world, a, a]
            updated = wp.max(value / diag, 0.0)
            moved = wp.max(moved, diag * wp.abs(updated - impulses[world, i]))
            impulses[world, i] = updated
        if moved <= tolerance:
            break


@wp.kernel
def mf_solve_vlim_large(
    active_count: wp.array[int],
    active_rows: wp.array2d[int],
    diag_raw: wp.array2d[float],
    change: wp.array2d[float],
    J0: wp.array3d[float],
    Y0: wp.array3d[float],
    wg_start0: wp.array[int],
    wg_groups0: wp.array[int],
    n_dofs0: int,
    dv0: wp.array2d[float],
    J1: wp.array3d[float],
    Y1: wp.array3d[float],
    wg_start1: wp.array[int],
    wg_groups1: wp.array[int],
    n_dofs1: int,
    dv1: wp.array2d[float],
    impulses: wp.array2d[float],
):
    """Matrix-free Gauss-Seidel PGS on ALL mobile velocity-limit rows when n > COMPACT_MAX."""
    world = wp.tid()
    n = active_count[world]
    if n <= COMPACT_MAX:
        return
    scale = float(0.0)
    for a in range(n):
        i = active_rows[world, a]
        scale = wp.max(scale, wp.abs(change[world, i]))
    tolerance = 1.0e-7 * scale
    # Initialize dv from current velocity-limit impulses.
    for e in range(wg_start0[world], wg_start0[world + 1]):
        g = wg_groups0[e]
        for k in range(n_dofs0):
            s = float(0.0)
            for a in range(n):
                i = active_rows[world, a]
                s += Y0[g, i, k] * impulses[world, i]
            dv0[g, k] = s
    if n_dofs1 > 0:
        for e in range(wg_start1[world], wg_start1[world + 1]):
            g = wg_groups1[e]
            for k in range(n_dofs1):
                s = float(0.0)
                for a in range(n):
                    i = active_rows[world, a]
                    s += Y1[g, i, k] * impulses[world, i]
                dv1[g, k] = s
    for _sweep in range(256):
        moved = float(0.0)
        for a in range(n):
            i = active_rows[world, a]
            diag = diag_raw[world, i]
            old = impulses[world, i]
            cv = float(0.0)
            for e in range(wg_start0[world], wg_start0[world + 1]):
                g = wg_groups0[e]
                for k in range(n_dofs0):
                    cv += J0[g, i, k] * dv0[g, k]
            if n_dofs1 > 0:
                for e in range(wg_start1[world], wg_start1[world + 1]):
                    g = wg_groups1[e]
                    for k in range(n_dofs1):
                        cv += J1[g, i, k] * dv1[g, k]
            # value = change[i] - sum_{j != i} C_ij lam_j = change[i] - (cv - diag * old)
            updated = wp.max((change[world, i] - cv + diag * old) / diag, 0.0)
            delta = updated - old
            moved = wp.max(moved, diag * wp.abs(delta))
            impulses[world, i] = updated
            if delta != 0.0:
                for e in range(wg_start0[world], wg_start0[world + 1]):
                    g = wg_groups0[e]
                    for k in range(n_dofs0):
                        dv0[g, k] = dv0[g, k] + Y0[g, i, k] * delta
                if n_dofs1 > 0:
                    for e in range(wg_start1[world], wg_start1[world + 1]):
                        g = wg_groups1[e]
                        for k in range(n_dofs1):
                            dv1[g, k] = dv1[g, k] + Y1[g, i, k] * delta
        if moved <= tolerance:
            break


@wp.func
def _gmres_apply_precond_world(
    world: int,
    m_act: int,
    active_rows: wp.array2d[int],
    row_type: wp.array2d[int],
    row_class: wp.array2d[int],
    diag_raw: wp.array2d[float],
    row_diag: wp.array2d[float],
    row_w: wp.array2d[float],
    regularize: int,
    regularization: float,
    lam: wp.array2d[float],
    alpha_buf: wp.array2d[float],
    x_in: wp.array2d[float],
    z_out: wp.array2d[float],
):
    for a in range(m_act):
        i = active_rows[world, a]
        cls = row_class[world, i]
        if cls == ROW_ACTIVE:
            d = (
                diag_raw[world, i] * (1.0 + regularization)
                + regularized_compliance(world, i, regularize, row_type, row_w) * row_diag[world, i]
            )
            z_out[world, i] = x_in[world, i] / d if d > 1.0e-20 else x_in[world, i]
        elif cls == ROW_STICK or cls == ROW_SPIN_STICK:
            d = diag_raw[world, i] * (1.0 + regularization)
            z_out[world, i] = x_in[world, i] / d if d > 1.0e-20 else x_in[world, i]
        elif cls == ROW_DRIVE:
            d = diag_raw[world, i] + alpha_buf[world, i]
            z_out[world, i] = x_in[world, i] / d if d > 1.0e-20 else x_in[world, i]
        elif cls == ROW_DRIVE_HELD:
            z_out[world, i] = x_in[world, i]
        elif cls == ROW_SPIN_SLIDE:
            z_out[world, i] = x_in[world, i]
        elif cls == ROW_SLIDE_RADIAL:
            sib = i + 1
            t0 = lam[world, i]
            t1 = lam[world, sib]
            rho = wp.sqrt(t0 * t0 + t1 * t1)
            d0 = t0 / rho
            d1 = t1 / rho
            alpha = alpha_buf[world, sib]
            s0 = diag_raw[world, i] + alpha
            s1 = diag_raw[world, sib] + alpha
            det = d0 * d0 * s1 + d1 * d1 * s0
            xi = x_in[world, i]
            xs = x_in[world, sib]
            if det > 1.0e-20:
                z_out[world, i] = (d0 * s1 * xi + d1 * s0 * xs) / det
                z_out[world, sib] = (-d1 * xi + d0 * xs) / det
            else:
                z_out[world, i] = xi
                z_out[world, sib] = xs
        elif cls != ROW_SLIDE_TANGENT:
            z_out[world, i] = 0.0


@wp.func
def _gmres_apply_mt_world(
    world: int,
    m: int,
    m_act: int,
    active_rows: wp.array2d[int],
    row_to_active: wp.array2d[int],
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    row_mu: wp.array2d[float],
    diag_raw: wp.array2d[float],
    row_diag: wp.array2d[float],
    row_w: wp.array2d[float],
    regularize: int,
    regularization: float,
    torsion: int,
    torsion_group: wp.array2d[int],
    torsion_radius: wp.array2d[float],
    patches: int,
    ring: wp.array2d[int],
    lam: wp.array2d[float],
    row_class: wp.array2d[int],
    alpha_buf: wp.array2d[float],
    J0: wp.array3d[float],
    Y0: wp.array3d[float],
    wg_start0: wp.array[int],
    wg_groups0: wp.array[int],
    n_dofs0: int,
    dv0: wp.array2d[float],
    J1: wp.array3d[float],
    Y1: wp.array3d[float],
    wg_start1: wp.array[int],
    wg_groups1: wp.array[int],
    n_dofs1: int,
    dv1: wp.array2d[float],
    x_in: wp.array2d[float],
    q_tmp: wp.array2d[float],
    y_out: wp.array2d[float],
):
    for a in range(m_act):
        i = active_rows[world, a]
        cls = row_class[world, i]
        q = float(0.0)
        if cls == ROW_ACTIVE or cls == ROW_STICK or cls == ROW_SPIN_STICK or cls == ROW_DRIVE:
            q = x_in[world, i]
        elif cls == ROW_SLIDE_RADIAL:
            t0 = lam[world, i]
            t1 = lam[world, i + 1]
            q = -(t1 / wp.sqrt(t0 * t0 + t1 * t1)) * x_in[world, i + 1]
        elif cls == ROW_SLIDE_TANGENT:
            t0 = lam[world, i - 1]
            t1 = lam[world, i]
            q = (t0 / wp.sqrt(t0 * t0 + t1 * t1)) * x_in[world, i]
        q_tmp[world, i] = q
        y_out[world, i] = 0.0

    for e in range(wg_start0[world], wg_start0[world + 1]):
        g = wg_groups0[e]
        for d in range(n_dofs0):
            s = float(0.0)
            for a in range(m_act):
                i = active_rows[world, a]
                s += J0[g, i, d] * q_tmp[world, i]
            dv0[g, d] = s
        for a in range(m_act):
            i = active_rows[world, a]
            s = float(0.0)
            for d in range(n_dofs0):
                s += Y0[g, i, d] * dv0[g, d]
            y_out[world, i] = y_out[world, i] + s

    if n_dofs1 > 0:
        for e in range(wg_start1[world], wg_start1[world + 1]):
            g = wg_groups1[e]
            for d in range(n_dofs1):
                s = float(0.0)
                for a in range(m_act):
                    i = active_rows[world, a]
                    s += J1[g, i, d] * q_tmp[world, i]
                dv1[g, d] = s
            for a in range(m_act):
                i = active_rows[world, a]
                s = float(0.0)
                for d in range(n_dofs1):
                    s += Y1[g, i, d] * dv1[g, d]
                y_out[world, i] = y_out[world, i] + s

    for a in range(m_act):
        i = active_rows[world, a]
        cls = row_class[world, i]
        xi = x_in[world, i]
        if cls == ROW_ACTIVE:
            reg = (
                regularization * diag_raw[world, i]
                + regularized_compliance(world, i, regularize, row_type, row_w) * row_diag[world, i]
            )
            y_out[world, i] = y_out[world, i] + reg * xi
        elif cls == ROW_STICK or cls == ROW_SPIN_STICK:
            y_out[world, i] = y_out[world, i] + regularization * diag_raw[world, i] * xi
        elif cls == ROW_DRIVE:
            y_out[world, i] = y_out[world, i] + alpha_buf[world, i] * xi
        elif cls == ROW_DRIVE_HELD:
            y_out[world, i] = y_out[world, i] + xi
        elif cls == ROW_SLIDE_RADIAL:
            sib = i + 1
            xs = x_in[world, sib]
            t0 = lam[world, i]
            t1 = lam[world, sib]
            rho = wp.sqrt(t0 * t0 + t1 * t1)
            d0 = t0 / rho
            d1 = t1 / rho
            alpha = alpha_buf[world, sib]
            y_out[world, i] = y_out[world, i] + d0 * xi - alpha * d1 * xs
            y_out[world, sib] = y_out[world, sib] + d1 * xi + alpha * d0 * xs
            parent = row_parent[world, i]
            mu = row_mu[world, i]
            if patches == 0:
                if row_to_active[world, parent] >= 0:
                    y_out[world, parent] = y_out[world, parent] - mu * xi
            else:
                for b in range(m_act):
                    j = active_rows[world, b]
                    if _in_ring(row_type, ring, patches, world, parent, j):
                        y_out[world, j] = y_out[world, j] - mu * xi
        elif cls == ROW_SPIN_SLIDE:
            kind = row_type[world, i]
            tau = lam[world, i]
            if kind == PGS_CONSTRAINT_TYPE_CONTACT_SPIN:
                y_out[world, i] = y_out[world, i] + xi
                parent = row_parent[world, i]
                slope = -wp.sign(tau) * wp.max(row_mu[world, i], 0.0)
                if patches == 0:
                    if row_to_active[world, parent] >= 0:
                        y_out[world, parent] = y_out[world, parent] + slope * xi
                else:
                    for b in range(m_act):
                        j = active_rows[world, b]
                        if _in_ring(row_type, ring, patches, world, parent, j):
                            y_out[world, j] = y_out[world, j] + slope * xi
            elif torsion != 0:
                sign_radius = wp.sign(tau) * torsion_radius[world, i]
                for b in range(m_act):
                    j = active_rows[world, b]
                    val = spin_slide_entry(
                        world, i, j, m, sign_radius, row_type, row_parent, row_mu, torsion_group, lam
                    )
                    if val != 0.0:
                        y_out[world, j] = y_out[world, j] + val * xi


@wp.kernel
def mf_gmres_solve_large(
    row_count: wp.array[int],
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    row_mu: wp.array2d[float],
    diag_raw: wp.array2d[float],
    row_diag: wp.array2d[float],
    row_w: wp.array2d[float],
    regularize: int,
    regularization: float,
    torsion: int,
    torsion_group: wp.array2d[int],
    torsion_radius: wp.array2d[float],
    patches: int,
    ring: wp.array2d[int],
    lam: wp.array2d[float],
    row_class: wp.array2d[int],
    alpha_buf: wp.array2d[float],
    active_rows: wp.array2d[int],
    row_to_active: wp.array2d[int],
    active_count: wp.array[int],
    unsupported_flag: wp.array[int],
    J0: wp.array3d[float],
    Y0: wp.array3d[float],
    wg_start0: wp.array[int],
    wg_groups0: wp.array[int],
    n_dofs0: int,
    dv0: wp.array2d[float],
    J1: wp.array3d[float],
    Y1: wp.array3d[float],
    wg_start1: wp.array[int],
    wg_groups1: wp.array[int],
    n_dofs1: int,
    dv1: wp.array2d[float],
    b_vec: wp.array2d[float],
    V: wp.array3d[float],
    H: wp.array3d[float],
    g_rhs: wp.array2d[float],
    y_coeff: wp.array2d[float],
    beta_buf: wp.array[float],
    b_norm_buf: wp.array[float],
    x_tmp: wp.array2d[float],
    z_tmp: wp.array2d[float],
    q_tmp: wp.array2d[float],
    y_tmp: wp.array2d[float],
    sol_out: wp.array2d[float],
    converged: wp.array[int],
    singular_flag: wp.array[int],
    residual: wp.array[float],
):
    """Single-kernel restarted preconditioned GMRES for worlds with m_act > COMPACT_MAX (avoids graph launch explosion).

    Raises ``residual`` (optional) to the world's final relative residual, as the launched kernels do.
    """
    world = wp.tid()
    m_act = active_count[world]
    if m_act <= COMPACT_MAX or unsupported_flag[world] > 0 or singular_flag[world] > 0:
        converged[world] = 1
        return
    m = row_count[world]
    K = int(GMRES_K)
    converged[world] = 0

    for restart in range(int(GMRES_RESTARTS)):
        if restart > 0:
            if converged[world] != 0:
                break
            _gmres_apply_mt_world(
                world,
                m,
                m_act,
                active_rows,
                row_to_active,
                row_type,
                row_parent,
                row_mu,
                diag_raw,
                row_diag,
                row_w,
                regularize,
                regularization,
                torsion,
                torsion_group,
                torsion_radius,
                patches,
                ring,
                lam,
                row_class,
                alpha_buf,
                J0,
                Y0,
                wg_start0,
                wg_groups0,
                n_dofs0,
                dv0,
                J1,
                Y1,
                wg_start1,
                wg_groups1,
                n_dofs1,
                dv1,
                sol_out,
                q_tmp,
                y_tmp,
            )
        r_sq = float(0.0)
        b_sq = float(0.0)
        for a in range(m_act):
            i = active_rows[world, a]
            bi = b_vec[world, i]
            b_sq += bi * bi
            ri = bi if restart == 0 else (bi - y_tmp[world, i])
            V[world, 0, i] = ri
            r_sq += ri * ri
        if restart == 0:
            b_norm_buf[world] = wp.sqrt(b_sq)
        beta = wp.sqrt(r_sq)
        beta_buf[world] = beta
        if beta <= GMRES_TOL * wp.max(b_norm_buf[world], 1.0e-30) or beta <= 1.0e-30:
            converged[world] = 1
            if residual:
                _gmres_record_residual(residual, world, beta, b_norm_buf[world])
            break
        inv_beta = 1.0 / beta
        for a in range(m_act):
            i = active_rows[world, a]
            V[world, 0, i] = V[world, 0, i] * inv_beta

        for k in range(K):
            for a in range(m_act):
                i = active_rows[world, a]
                x_tmp[world, i] = V[world, k, i]
            _gmres_apply_precond_world(
                world,
                m_act,
                active_rows,
                row_type,
                row_class,
                diag_raw,
                row_diag,
                row_w,
                regularize,
                regularization,
                lam,
                alpha_buf,
                x_tmp,
                z_tmp,
            )
            _gmres_apply_mt_world(
                world,
                m,
                m_act,
                active_rows,
                row_to_active,
                row_type,
                row_parent,
                row_mu,
                diag_raw,
                row_diag,
                row_w,
                regularize,
                regularization,
                torsion,
                torsion_group,
                torsion_radius,
                patches,
                ring,
                lam,
                row_class,
                alpha_buf,
                J0,
                Y0,
                wg_start0,
                wg_groups0,
                n_dofs0,
                dv0,
                J1,
                Y1,
                wg_start1,
                wg_groups1,
                n_dofs1,
                dv1,
                z_tmp,
                q_tmp,
                y_tmp,
            )
            for j in range(k + 1):
                H[world, j, k] = 0.0
            for _pass in range(2):
                for j in range(k + 1):
                    dot = float(0.0)
                    for a in range(m_act):
                        i = active_rows[world, a]
                        dot += y_tmp[world, i] * V[world, j, i]
                    H[world, j, k] = H[world, j, k] + dot
                    for a in range(m_act):
                        i = active_rows[world, a]
                        y_tmp[world, i] = y_tmp[world, i] - dot * V[world, j, i]
            nrm_sq = float(0.0)
            for a in range(m_act):
                i = active_rows[world, a]
                v = y_tmp[world, i]
                nrm_sq += v * v
            h_next = wp.sqrt(nrm_sq)
            H[world, k + 1, k] = h_next
            if h_next > 1.0e-12:
                inv_h = 1.0 / h_next
                for a in range(m_act):
                    i = active_rows[world, a]
                    V[world, k + 1, i] = y_tmp[world, i] * inv_h
            else:
                for a in range(m_act):
                    i = active_rows[world, a]
                    V[world, k + 1, i] = 0.0

        for j in range(K + 1):
            g_rhs[world, j] = 0.0
        g_rhs[world, 0] = beta_buf[world]
        for j in range(K):
            h0 = H[world, j, j]
            h1 = H[world, j + 1, j]
            r = wp.sqrt(h0 * h0 + h1 * h1)
            if r > 1.0e-30:
                cs = h0 / r
                sn = h1 / r
                for col in range(j, K):
                    a_val = H[world, j, col]
                    b_val = H[world, j + 1, col]
                    H[world, j, col] = cs * a_val + sn * b_val
                    H[world, j + 1, col] = -sn * a_val + cs * b_val
                ga = g_rhs[world, j]
                gb = g_rhs[world, j + 1]
                g_rhs[world, j] = cs * ga + sn * gb
                g_rhs[world, j + 1] = -sn * ga + cs * gb
        for jj in range(K):
            j = K - 1 - jj
            val = g_rhs[world, j]
            for col in range(j + 1, K):
                val -= H[world, j, col] * y_coeff[world, col]
            diag = H[world, j, j]
            y_coeff[world, j] = val / diag if wp.abs(diag) > 1.0e-20 else 0.0
        for a in range(m_act):
            i = active_rows[world, a]
            acc = float(0.0)
            for j in range(K):
                acc += V[world, j, i] * y_coeff[world, j]
            x_tmp[world, i] = acc
        _gmres_apply_precond_world(
            world,
            m_act,
            active_rows,
            row_type,
            row_class,
            diag_raw,
            row_diag,
            row_w,
            regularize,
            regularization,
            lam,
            alpha_buf,
            x_tmp,
            z_tmp,
        )
        for a in range(m_act):
            i = active_rows[world, a]
            sol_out[world, i] = sol_out[world, i] + z_tmp[world, i]

    if converged[world] == 0:
        _gmres_apply_mt_world(
            world,
            m,
            m_act,
            active_rows,
            row_to_active,
            row_type,
            row_parent,
            row_mu,
            diag_raw,
            row_diag,
            row_w,
            regularize,
            regularization,
            torsion,
            torsion_group,
            torsion_radius,
            patches,
            ring,
            lam,
            row_class,
            alpha_buf,
            J0,
            Y0,
            wg_start0,
            wg_groups0,
            n_dofs0,
            dv0,
            J1,
            Y1,
            wg_start1,
            wg_groups1,
            n_dofs1,
            dv1,
            sol_out,
            q_tmp,
            y_tmp,
        )
        r_sq = float(0.0)
        for a in range(m_act):
            i = active_rows[world, a]
            diff = b_vec[world, i] - y_tmp[world, i]
            r_sq += diff * diff
        res_norm = wp.sqrt(r_sq)
        if residual:
            _gmres_record_residual(residual, world, res_norm, b_norm_buf[world])
        if (not wp.isfinite(res_norm)) or res_norm > GMRES_FAIL_TOL * wp.max(b_norm_buf[world], 1.0e-30):
            singular_flag[world] = singular_flag[world] + 1
        else:
            converged[world] = 1


# ---------------------------------------------------------------------------
# Contact-island decoupling for worlds with m_act > COMPACT_MAX
# ---------------------------------------------------------------------------


@wp.func
def _uf_find(parent: wp.array2d[int], world: int, x: int) -> int:
    while parent[world, x] != x:
        p = parent[world, x]
        parent[world, x] = parent[world, p]
        x = p
    return x


@wp.func
def _uf_union(parent: wp.array2d[int], world: int, a: int, b: int):
    ra = _uf_find(parent, world, a)
    rb = _uf_find(parent, world, b)
    if ra != rb:
        if ra < rb:
            parent[world, rb] = ra
        else:
            parent[world, ra] = rb


@wp.func
def _apply_damping_transposed_island(
    world: int,
    isl_off: int,
    isl_m: int,
    regularization: float,
    island_rows: wp.array2d[int],
    row_class: wp.array2d[int],
    diag_raw: wp.array2d[float],
    lam: wp.array2d[float],
    r_small: wp.array2d[float],
):
    for a in range(isl_m):
        i = island_rows[world, isl_off + a]
        cls = row_class[world, i]
        if cls == ROW_ACTIVE or cls == ROW_STICK or cls == ROW_SPIN_STICK:
            r_small[world, a] = regularization * diag_raw[world, i] * r_small[world, a]
        elif cls == ROW_SLIDE_RADIAL:
            t0 = lam[world, i]
            t1 = lam[world, i + 1]
            rho = wp.sqrt(t0 * t0 + t1 * t1)
            p0 = -t1 / rho
            p1 = t0 / rho
            # The pair's damping, as the classifier assembles it into its tangent row.
            s = regularization * 0.5 * (diag_raw[world, i] + diag_raw[world, i + 1]) * r_small[world, a + 1]
            r_small[world, a] = s * p0
            r_small[world, a + 1] = s * p1
        elif cls == ROW_SPIN_SLIDE or cls == ROW_DRIVE or cls == ROW_DRIVE_HELD:
            r_small[world, a] = 0.0


@wp.kernel
def mf_islands_union_dofs(
    J: wp.array3d[float],
    Y: wp.array3d[float],
    world_group_start: wp.array[int],
    world_groups: wp.array[int],
    active_count: wp.array[int],
    unsupported_flag: wp.array[int],
    active_rows: wp.array2d[int],
    n_dofs: int,
    first_group: int,
    island_parent: wp.array2d[int],
):
    """Union active rows sharing any nonzero (articulation, dof) in J or Y on m_act > COMPACT_MAX worlds."""
    world = wp.tid()
    m_act = active_count[world]
    if m_act <= COMPACT_MAX or unsupported_flag[world] > 0:
        return
    if first_group != 0:
        for a in range(m_act):
            island_parent[world, a] = a
    g_start = world_group_start[world]
    g_end = world_group_start[world + 1]
    for e in range(g_start, g_end):
        g = world_groups[e]
        for d in range(n_dofs):
            first_a = int(-1)
            for a in range(m_act):
                row_a = active_rows[world, a]
                if J[g, row_a, d] != 0.0 or Y[g, row_a, d] != 0.0:
                    if first_a < 0:
                        first_a = a
                    else:
                        _uf_union(island_parent, world, first_a, a)


@wp.kernel
def mf_islands_finalize(
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    torsion_group: wp.array2d[int],
    patches: int,
    ring: wp.array2d[int],
    row_class: wp.array2d[int],
    active_rows: wp.array2d[int],
    row_to_active: wp.array2d[int],
    active_count: wp.array[int],
    unsupported_flag: wp.array[int],
    can_island_qr: int,
    island_parent: wp.array2d[int],
    island_id: wp.array2d[int],
    # outputs
    island_rows: wp.array2d[int],
    island_offsets: wp.array2d[int],
    island_sizes: wp.array2d[int],
    island_count: wp.array[int],
    gmres_active_count: wp.array[int],
):
    """Add non-Delassus row couplings and pack independent islands <= COMPACT_MAX; route larger islands to GMRES."""
    world = wp.tid()
    gmres_active_count[world] = 0
    island_count[world] = 0
    m_act = active_count[world]
    if m_act <= COMPACT_MAX or unsupported_flag[world] > 0:
        return
    if can_island_qr == 0:
        gmres_active_count[world] = m_act
        return

    for a in range(m_act):
        i = active_rows[world, a]
        cls = row_class[world, i]
        if cls == ROW_SLIDE_RADIAL:
            if a + 1 < m_act:
                _uf_union(island_parent, world, a, a + 1)
            parent = row_parent[world, i]
            if parent >= 0:
                a_p = row_to_active[world, parent]
                if a_p >= 0:
                    _uf_union(island_parent, world, a, a_p)
                if patches != 0:
                    for b in range(m_act):
                        j = active_rows[world, b]
                        if _in_ring(row_type, ring, patches, world, parent, j):
                            _uf_union(island_parent, world, a, b)
        elif cls == ROW_SPIN_SLIDE:
            kind = row_type[world, i]
            if kind == PGS_CONSTRAINT_TYPE_CONTACT_SPIN:
                parent = row_parent[world, i]
                if parent >= 0:
                    a_p = row_to_active[world, parent]
                    if a_p >= 0:
                        _uf_union(island_parent, world, a, a_p)
                    if patches != 0:
                        for b in range(m_act):
                            j = active_rows[world, b]
                            if _in_ring(row_type, ring, patches, world, parent, j):
                                _uf_union(island_parent, world, a, b)
            else:
                for b in range(m_act):
                    j = active_rows[world, b]
                    j_kind = row_type[world, j]
                    if j_kind == PGS_CONSTRAINT_TYPE_CONTACT and torsion_group[world, j] == i:
                        _uf_union(island_parent, world, a, b)
                    elif j_kind == PGS_CONSTRAINT_TYPE_FRICTION:
                        pj = row_parent[world, j]
                        if pj >= 0 and torsion_group[world, pj] == i:
                            _uf_union(island_parent, world, a, b)
                            a_pj = row_to_active[world, pj]
                            if a_pj >= 0:
                                _uf_union(island_parent, world, a, a_pj)

    for a in range(m_act):
        island_parent[world, a] = _uf_find(island_parent, world, a)
        island_id[world, a] = -1
        island_sizes[world, a] = 0

    num_islands = int(0)
    for a in range(m_act):
        r = island_parent[world, a]
        cid = island_id[world, r]
        if cid < 0:
            cid = num_islands
            island_id[world, r] = cid
            num_islands += 1
        island_id[world, a] = cid
        island_sizes[world, cid] = island_sizes[world, cid] + 1

    max_sz = int(0)
    cursor = int(0)
    for cid in range(num_islands):
        sz = island_sizes[world, cid]
        if sz > max_sz:
            max_sz = sz
        island_offsets[world, cid] = cursor
        island_parent[world, cid] = cursor
        cursor += sz

    if max_sz > COMPACT_MAX:
        gmres_active_count[world] = m_act
        island_count[world] = 0
        return

    for a in range(m_act):
        cid = island_id[world, a]
        pos = island_parent[world, cid]
        island_rows[world, pos] = active_rows[world, a]
        island_parent[world, cid] = pos + 1

    island_count[world] = num_islands
    gmres_active_count[world] = 0


@wp.kernel
def mf_islands_qr_solve(
    row_count: wp.array[int],
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    row_mu: wp.array2d[float],
    diag_raw: wp.array2d[float],
    lam: wp.array2d[float],
    lam_bar: wp.array2d[float],
    row_diag: wp.array2d[float],
    row_w: wp.array2d[float],
    regularize: int,
    torsion: int,
    torsion_group: wp.array2d[int],
    torsion_radius: wp.array2d[float],
    patches: int,
    ring: wp.array2d[int],
    regularization: float,
    refinement: int,
    row_class: wp.array2d[int],
    alpha_buf: wp.array2d[float],
    unsupported_flag: wp.array[int],
    island_rows: wp.array2d[int],
    island_offsets: wp.array2d[int],
    island_sizes: wp.array2d[int],
    island_count: wp.array[int],
    J0: wp.array3d[float],
    Y0: wp.array3d[float],
    wg_s0: wp.array[int],
    wg_g0: wp.array[int],
    n0: int,
    J1: wp.array3d[float],
    Y1: wp.array3d[float],
    wg_s1: wp.array[int],
    wg_g1: wp.array[int],
    n1: int,
    J2: wp.array3d[float],
    Y2: wp.array3d[float],
    wg_s2: wp.array[int],
    wg_g2: wp.array[int],
    n2: int,
    J3: wp.array3d[float],
    Y3: wp.array3d[float],
    wg_s3: wp.array[int],
    wg_g3: wp.array[int],
    n3: int,
    C_small: wp.array3d[float],
    M_small: wp.array3d[float],
    perm_small: wp.array2d[int],
    row_scale: wp.array2d[float],
    q_tau: wp.array2d[float],
    rz_tau: wp.array2d[float],
    col_norms: wp.array2d[float],
    ref_norms: wp.array2d[float],
    u_small: wp.array2d[float],
    z_small: wp.array2d[float],
    r_small: wp.array2d[float],
    # outputs
    u_full: wp.array2d[float],
    singular_flag: wp.array[int],
    rank_def_flag: wp.array[int],
    error: wp.array[float],
    delta_full: wp.array2d[float],
):
    """Per-island compact column-pivoted QR + RZ min-norm solve for m_act > COMPACT_MAX worlds (CPU/non-tiled)."""
    world = wp.tid()
    n_isl = island_count[world]
    if n_isl == 0 or unsupported_flag[world] > 0:
        return
    m = row_count[world]
    world_failed = int(0)
    world_rank_def = int(0)
    world_incompat_bit = int(0)
    tot_delta_sq = float(0.0)
    tot_u_sq = float(0.0)

    for isl in range(n_isl):
        isl_off = island_offsets[world, isl]
        isl_m = island_sizes[world, isl]

        for a in range(isl_m):
            row_a = island_rows[world, isl_off + a]
            for b in range(a, isl_m):
                row_b = island_rows[world, isl_off + b]
                total = float(0.0)
                for e in range(wg_s0[world], wg_s0[world + 1]):
                    g = wg_g0[e]
                    for d in range(n0):
                        total += J0[g, row_a, d] * Y0[g, row_b, d]
                if n1 > 0:
                    for e in range(wg_s1[world], wg_s1[world + 1]):
                        g = wg_g1[e]
                        for d in range(n1):
                            total += J1[g, row_a, d] * Y1[g, row_b, d]
                if n2 > 0:
                    for e in range(wg_s2[world], wg_s2[world + 1]):
                        g = wg_g2[e]
                        for d in range(n2):
                            total += J2[g, row_a, d] * Y2[g, row_b, d]
                if n3 > 0:
                    for e in range(wg_s3[world], wg_s3[world + 1]):
                        g = wg_g3[e]
                        for d in range(n3):
                            total += J3[g, row_a, d] * Y3[g, row_b, d]
                C_small[world, a, b] = total
                if b > a:
                    C_small[world, b, a] = total

        for a in range(isl_m):
            i = island_rows[world, isl_off + a]
            cls = row_class[world, i]
            if cls == ROW_ACTIVE:
                reg = (
                    regularization * diag_raw[world, i]
                    + regularized_compliance(world, i, regularize, row_type, row_w) * row_diag[world, i]
                )
                for b in range(isl_m):
                    M_small[world, b, a] = C_small[world, a, b] + wp.where(a == b, reg, 0.0)
            elif cls == ROW_STICK or cls == ROW_SPIN_STICK:
                reg = regularization * diag_raw[world, i]
                for b in range(isl_m):
                    M_small[world, b, a] = C_small[world, a, b] + wp.where(a == b, reg, 0.0)
            elif cls == ROW_DRIVE:
                reg = alpha_buf[world, i]
                for b in range(isl_m):
                    M_small[world, b, a] = C_small[world, a, b] + wp.where(a == b, reg, 0.0)
            elif cls == ROW_DRIVE_HELD:
                for b in range(isl_m):
                    M_small[world, b, a] = wp.where(a == b, 1.0, 0.0)
            elif cls == ROW_SLIDE_RADIAL:
                sib = i + 1
                a_sib = a + 1
                parent = row_parent[world, i]
                mu = row_mu[world, i]
                t0 = lam[world, i]
                t1 = lam[world, sib]
                rho = wp.sqrt(t0 * t0 + t1 * t1)
                d0 = t0 / rho
                d1 = t1 / rho
                p0 = -d1
                p1 = d0
                alpha = alpha_buf[world, sib]
                for b in range(isl_m):
                    j = island_rows[world, isl_off + b]
                    radial = wp.where(b == a, d0, 0.0) + wp.where(b == a_sib, d1, 0.0)
                    M_small[world, b, a] = radial - wp.where(
                        _in_ring(row_type, ring, patches, world, parent, j), mu, 0.0
                    )
                    M_small[world, b, a_sib] = (
                        p0 * C_small[world, a, b]
                        + p1 * C_small[world, a_sib, b]
                        + wp.where(b == a, alpha * p0, 0.0)
                        + wp.where(b == a_sib, alpha * p1, 0.0)
                    )
            elif cls == ROW_SPIN_SLIDE:
                kind = row_type[world, i]
                tau = lam[world, i]
                if kind == PGS_CONSTRAINT_TYPE_CONTACT_SPIN:
                    parent = row_parent[world, i]
                    slope = -wp.sign(tau) * wp.max(row_mu[world, i], 0.0)
                    for b in range(isl_m):
                        j = island_rows[world, isl_off + b]
                        M_small[world, b, a] = wp.where(b == a, 1.0, 0.0) + wp.where(
                            _in_ring(row_type, ring, patches, world, parent, j), slope, 0.0
                        )
                else:
                    sign_radius = wp.sign(tau) * torsion_radius[world, i]
                    for b in range(isl_m):
                        j = island_rows[world, isl_off + b]
                        M_small[world, b, a] = spin_slide_entry(
                            world, i, j, m, sign_radius, row_type, row_parent, row_mu, torsion_group, lam
                        )

        op_sq = float(0.0)
        b_sq = float(0.0)
        for i in range(isl_m):
            r_sq = float(0.0)
            for j in range(isl_m):
                v = M_small[world, i, j]
                r_sq += v * v
            s = wp.sqrt(r_sq)
            scale = s if s > 1.0e-20 else 1.0
            row_scale[world, i] = scale
            inv_s = 1.0 / scale
            for j in range(isl_m):
                v = M_small[world, i, j] * inv_s
                M_small[world, i, j] = v
                op_sq += v * v
            bi = lam_bar[world, island_rows[world, isl_off + i]]
            r_small[world, i] = bi
            b_sq += (bi * inv_s) * (bi * inv_s)
            perm_small[world, i] = i
        rank_tol = float(isl_m) * 1.1920929e-7 * wp.sqrt(op_sq)

        for j in range(isl_m):
            c_sq = float(0.0)
            for i in range(isl_m):
                v = M_small[world, i, j]
                c_sq += v * v
            col_norms[world, j] = c_sq
            ref_norms[world, j] = c_sq

        rank = int(0)
        for k in range(isl_m):
            pivot = k
            best = col_norms[world, k]
            for j in range(k + 1, isl_m):
                val = col_norms[world, j]
                if val > best:
                    best = val
                    pivot = j
            exact_sq = float(0.0)
            for i in range(k, isl_m):
                v = M_small[world, i, pivot]
                exact_sq += v * v
            norm = wp.sqrt(exact_sq)
            if not (norm > rank_tol):
                break
            if pivot != k:
                for i in range(isl_m):
                    tmp = M_small[world, i, k]
                    M_small[world, i, k] = M_small[world, i, pivot]
                    M_small[world, i, pivot] = tmp
                tp = perm_small[world, k]
                perm_small[world, k] = perm_small[world, pivot]
                perm_small[world, pivot] = tp
                cn = col_norms[world, k]
                col_norms[world, k] = col_norms[world, pivot]
                col_norms[world, pivot] = cn
                rn = ref_norms[world, k]
                ref_norms[world, k] = ref_norms[world, pivot]
                ref_norms[world, pivot] = rn

            head = M_small[world, k, k]
            diag = -norm if head >= 0.0 else norm
            denom = head - diag
            tau = (diag - head) / diag
            inv_denom = 1.0 / denom
            q_tau[world, k] = tau
            M_small[world, k, k] = diag
            for i in range(k + 1, isl_m):
                M_small[world, i, k] = M_small[world, i, k] * inv_denom
            for j in range(k + 1, isl_m):
                dot = M_small[world, k, j]
                for i in range(k + 1, isl_m):
                    dot += M_small[world, i, k] * M_small[world, i, j]
                s = tau * dot
                M_small[world, k, j] = M_small[world, k, j] - s
                for i in range(k + 1, isl_m):
                    M_small[world, i, j] = M_small[world, i, j] - s * M_small[world, i, k]
                rkj = M_small[world, k, j]
                sq = col_norms[world, j] - rkj * rkj
                if sq <= 3.4526698e-4 * ref_norms[world, j]:
                    sq = float(0.0)
                    for i in range(k + 1, isl_m):
                        v = M_small[world, i, j]
                        sq += v * v
                    ref_norms[world, j] = sq
                col_norms[world, j] = sq
            rank += 1

        if rank < isl_m:
            for kk in range(rank):
                k = rank - 1 - kk
                tail_sq = float(0.0)
                for j in range(rank, isl_m):
                    v = M_small[world, k, j]
                    tail_sq += v * v
                if tail_sq == 0.0:
                    rz_tau[world, k] = 0.0
                    continue
                head = M_small[world, k, k]
                norm = wp.sqrt(head * head + tail_sq)
                diag = -norm if head >= 0.0 else norm
                denom = head - diag
                tau = (diag - head) / diag
                inv_denom = 1.0 / denom
                rz_tau[world, k] = tau
                M_small[world, k, k] = diag
                for j in range(rank, isl_m):
                    M_small[world, k, j] = M_small[world, k, j] * inv_denom
                for i in range(k):
                    dot = M_small[world, i, k]
                    for j in range(rank, isl_m):
                        dot += M_small[world, k, j] * M_small[world, i, j]
                    s = tau * dot
                    M_small[world, i, k] = M_small[world, i, k] - s
                    for j in range(rank, isl_m):
                        M_small[world, i, j] = M_small[world, i, j] - s * M_small[world, k, j]

        incompat = _qr_apply_solve(M_small, perm_small, row_scale, q_tau, rz_tau, world, isl_m, rank, r_small, u_small)

        corrections = refinement
        if error and regularization > 0.0:
            corrections += 1
        if corrections > 0:
            for a in range(isl_m):
                r_small[world, a] = u_small[world, a]
            for correction in range(corrections):
                _apply_damping_transposed_island(
                    world, isl_off, isl_m, regularization, island_rows, row_class, diag_raw, lam, r_small
                )
                _qr_apply_solve(M_small, perm_small, row_scale, q_tau, rz_tau, world, isl_m, rank, r_small, z_small)
                for a in range(isl_m):
                    r_small[world, a] = z_small[world, a]
                if correction < refinement:
                    for a in range(isl_m):
                        u_small[world, a] = u_small[world, a] + r_small[world, a]
                else:
                    for a in range(isl_m):
                        for b in range(isl_m):
                            c_ab = C_small[world, a, b]
                            tot_delta_sq += r_small[world, a] * c_ab * r_small[world, b]
                            tot_u_sq += u_small[world, a] * c_ab * u_small[world, b]

        failed = int(1) if (rank == 0 and b_sq > 1.0e-30) else int(0)
        for a in range(isl_m):
            ua = u_small[world, a]
            if not wp.isfinite(ua):
                failed = 1
            u_full[world, island_rows[world, isl_off + a]] = ua
            if delta_full and error and regularization > 0.0:
                delta_full[world, island_rows[world, isl_off + a]] = r_small[world, a]
        if failed != 0:
            world_failed = 1
        world_rank_def += isl_m - rank
        if rank < isl_m and incompat > 1.0e-3:
            world_incompat_bit = 65536

    if error and regularization > 0.0:
        error[world] = wp.sqrt(wp.max(tot_delta_sq, 0.0) / wp.max(tot_u_sq, 1.0e-30))
    singular_flag[world] = world_failed
    rank_def_flag[world] = (world_rank_def | world_incompat_bit) if world_failed == 0 else 0


@wp.kernel
def mf_islands_qr_solve_tiled(
    row_count: wp.array[int],
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    row_mu: wp.array2d[float],
    diag_raw: wp.array2d[float],
    lam: wp.array2d[float],
    lam_bar: wp.array2d[float],
    row_diag: wp.array2d[float],
    row_w: wp.array2d[float],
    regularize: int,
    torsion: int,
    torsion_group: wp.array2d[int],
    torsion_radius: wp.array2d[float],
    patches: int,
    ring: wp.array2d[int],
    regularization: float,
    refinement: int,
    row_class: wp.array2d[int],
    alpha_buf: wp.array2d[float],
    unsupported_flag: wp.array[int],
    island_rows: wp.array2d[int],
    island_offsets: wp.array2d[int],
    island_sizes: wp.array2d[int],
    island_count: wp.array[int],
    J0: wp.array3d[float],
    Y0: wp.array3d[float],
    wg_s0: wp.array[int],
    wg_g0: wp.array[int],
    n0: int,
    J1: wp.array3d[float],
    Y1: wp.array3d[float],
    wg_s1: wp.array[int],
    wg_g1: wp.array[int],
    n1: int,
    J2: wp.array3d[float],
    Y2: wp.array3d[float],
    wg_s2: wp.array[int],
    wg_g2: wp.array[int],
    n2: int,
    J3: wp.array3d[float],
    Y3: wp.array3d[float],
    wg_s3: wp.array[int],
    wg_g3: wp.array[int],
    n3: int,
    C_small: wp.array3d[float],
    M_small: wp.array3d[float],
    perm_small: wp.array2d[int],
    row_scale: wp.array2d[float],
    q_tau: wp.array2d[float],
    rz_tau: wp.array2d[float],
    col_norms: wp.array2d[float],
    ref_norms: wp.array2d[float],
    u_small: wp.array2d[float],
    z_small: wp.array2d[float],
    r_small: wp.array2d[float],
    # outputs
    u_full: wp.array2d[float],
    singular_flag: wp.array[int],
    rank_def_flag: wp.array[int],
    error: wp.array[float],
    delta_full: wp.array2d[float],
):
    """Warp-tiled per-island compact QR + RZ min-norm solve for m_act > COMPACT_MAX worlds (one warp per world)."""
    world, lane = wp.tid()
    n_isl = island_count[world]
    if n_isl == 0 or unsupported_flag[world] > 0:
        return
    m = row_count[world]
    world_failed = int(0)
    world_rank_def = int(0)
    world_incompat_bit = int(0)
    tot_delta_sq = float(0.0)
    tot_u_sq = float(0.0)

    for isl in range(n_isl):
        isl_off = island_offsets[world, isl]
        isl_m = island_sizes[world, isl]

        for a in range(isl_m):
            row_a = island_rows[world, isl_off + a]
            for b in range(a + ((lane - a % LANES + LANES) % LANES), isl_m, LANES):
                row_b = island_rows[world, isl_off + b]
                total = float(0.0)
                for e in range(wg_s0[world], wg_s0[world + 1]):
                    g = wg_g0[e]
                    for d in range(n0):
                        total += J0[g, row_a, d] * Y0[g, row_b, d]
                if n1 > 0:
                    for e in range(wg_s1[world], wg_s1[world + 1]):
                        g = wg_g1[e]
                        for d in range(n1):
                            total += J1[g, row_a, d] * Y1[g, row_b, d]
                if n2 > 0:
                    for e in range(wg_s2[world], wg_s2[world + 1]):
                        g = wg_g2[e]
                        for d in range(n2):
                            total += J2[g, row_a, d] * Y2[g, row_b, d]
                if n3 > 0:
                    for e in range(wg_s3[world], wg_s3[world + 1]):
                        g = wg_g3[e]
                        for d in range(n3):
                            total += J3[g, row_a, d] * Y3[g, row_b, d]
                C_small[world, a, b] = total
                if b > a:
                    C_small[world, b, a] = total
        _barrier()

        for a in range(isl_m):
            i = island_rows[world, isl_off + a]
            cls = row_class[world, i]
            if cls == ROW_ACTIVE:
                reg = (
                    regularization * diag_raw[world, i]
                    + regularized_compliance(world, i, regularize, row_type, row_w) * row_diag[world, i]
                )
                for b in range(lane, isl_m, LANES):
                    M_small[world, b, a] = C_small[world, a, b] + wp.where(a == b, reg, 0.0)
            elif cls == ROW_STICK or cls == ROW_SPIN_STICK:
                reg = regularization * diag_raw[world, i]
                for b in range(lane, isl_m, LANES):
                    M_small[world, b, a] = C_small[world, a, b] + wp.where(a == b, reg, 0.0)
            elif cls == ROW_DRIVE:
                reg = alpha_buf[world, i]
                for b in range(lane, isl_m, LANES):
                    M_small[world, b, a] = C_small[world, a, b] + wp.where(a == b, reg, 0.0)
            elif cls == ROW_DRIVE_HELD:
                for b in range(lane, isl_m, LANES):
                    M_small[world, b, a] = wp.where(a == b, 1.0, 0.0)
            elif cls == ROW_SLIDE_RADIAL:
                sib = i + 1
                a_sib = a + 1
                parent = row_parent[world, i]
                mu = row_mu[world, i]
                t0 = lam[world, i]
                t1 = lam[world, sib]
                rho = wp.sqrt(t0 * t0 + t1 * t1)
                d0 = t0 / rho
                d1 = t1 / rho
                p0 = -d1
                p1 = d0
                alpha = alpha_buf[world, sib]
                for b in range(lane, isl_m, LANES):
                    j = island_rows[world, isl_off + b]
                    radial = wp.where(b == a, d0, 0.0) + wp.where(b == a_sib, d1, 0.0)
                    M_small[world, b, a] = radial - wp.where(
                        _in_ring(row_type, ring, patches, world, parent, j), mu, 0.0
                    )
                    M_small[world, b, a_sib] = (
                        p0 * C_small[world, a, b]
                        + p1 * C_small[world, a_sib, b]
                        + wp.where(b == a, alpha * p0, 0.0)
                        + wp.where(b == a_sib, alpha * p1, 0.0)
                    )
            elif cls == ROW_SPIN_SLIDE:
                kind = row_type[world, i]
                tau = lam[world, i]
                if kind == PGS_CONSTRAINT_TYPE_CONTACT_SPIN:
                    parent = row_parent[world, i]
                    slope = -wp.sign(tau) * wp.max(row_mu[world, i], 0.0)
                    for b in range(lane, isl_m, LANES):
                        j = island_rows[world, isl_off + b]
                        M_small[world, b, a] = wp.where(b == a, 1.0, 0.0) + wp.where(
                            _in_ring(row_type, ring, patches, world, parent, j), slope, 0.0
                        )
                else:
                    sign_radius = wp.sign(tau) * torsion_radius[world, i]
                    for b in range(lane, isl_m, LANES):
                        j = island_rows[world, isl_off + b]
                        M_small[world, b, a] = spin_slide_entry(
                            world, i, j, m, sign_radius, row_type, row_parent, row_mu, torsion_group, lam
                        )
        _barrier()

        op_part = float(0.0)
        b_part = float(0.0)
        for i in range(lane, isl_m, LANES):
            r_sq = float(0.0)
            for j in range(isl_m):
                v = M_small[world, i, j]
                r_sq += v * v
            s = wp.sqrt(r_sq)
            scale = s if s > 1.0e-20 else 1.0
            row_scale[world, i] = scale
            inv_s = 1.0 / scale
            for j in range(isl_m):
                v = M_small[world, i, j] * inv_s
                M_small[world, i, j] = v
                op_part += v * v
            bi = lam_bar[world, island_rows[world, isl_off + i]]
            r_small[world, i] = bi
            b_part += (bi * inv_s) * (bi * inv_s)
            perm_small[world, i] = i
        op_norm = wp.sqrt(wp.tile_extract(wp.tile_sum(wp.tile(op_part)), 0))
        b_sq = wp.tile_extract(wp.tile_sum(wp.tile(b_part)), 0)
        rank_tol = float(isl_m) * 1.1920929e-7 * op_norm
        _barrier()

        for j in range(lane, isl_m, LANES):
            c_sq = float(0.0)
            for i in range(isl_m):
                v = M_small[world, i, j]
                c_sq += v * v
            col_norms[world, j] = c_sq
            ref_norms[world, j] = c_sq
        _barrier()

        rank = int(0)
        for k in range(isl_m):
            best = float(-1.0)
            best_col = k
            for j in range(k + ((lane - k % LANES + LANES) % LANES), isl_m, LANES):
                val = col_norms[world, j]
                if val > best:
                    best = val
                    best_col = j
            winner = wp.tile_extract(wp.tile_argmax(wp.tile(best)), 0)
            pivot = wp.tile_extract(wp.tile(best_col), winner)

            exact_part = float(0.0)
            for i in range(k + ((lane - k % LANES + LANES) % LANES), isl_m, LANES):
                v = M_small[world, i, pivot]
                exact_part += v * v
            norm = wp.sqrt(wp.tile_extract(wp.tile_sum(wp.tile(exact_part)), 0))
            if not (norm > rank_tol):
                break
            if pivot != k:
                for i in range(lane, isl_m, LANES):
                    tmp = M_small[world, i, k]
                    M_small[world, i, k] = M_small[world, i, pivot]
                    M_small[world, i, pivot] = tmp
                if lane == 0:
                    tp = perm_small[world, k]
                    perm_small[world, k] = perm_small[world, pivot]
                    perm_small[world, pivot] = tp
                    cn = col_norms[world, k]
                    col_norms[world, k] = col_norms[world, pivot]
                    col_norms[world, pivot] = cn
                    rn = ref_norms[world, k]
                    ref_norms[world, k] = ref_norms[world, pivot]
                    ref_norms[world, pivot] = rn
                _barrier()

            head = M_small[world, k, k]
            diag = -norm if head >= 0.0 else norm
            denom = head - diag
            tau = (diag - head) / diag
            inv_denom = 1.0 / denom
            if lane == 0:
                q_tau[world, k] = tau
                M_small[world, k, k] = diag
            for i in range(k + 1 + ((lane - (k + 1) % LANES + LANES) % LANES), isl_m, LANES):
                M_small[world, i, k] = M_small[world, i, k] * inv_denom
            _barrier()

            for j in range(k + 1 + ((lane - (k + 1) % LANES + LANES) % LANES), isl_m, LANES):
                dot = M_small[world, k, j]
                for i in range(k + 1, isl_m):
                    dot += M_small[world, i, k] * M_small[world, i, j]
                s = tau * dot
                M_small[world, k, j] = M_small[world, k, j] - s
                for i in range(k + 1, isl_m):
                    M_small[world, i, j] = M_small[world, i, j] - s * M_small[world, i, k]
                rkj = M_small[world, k, j]
                sq = col_norms[world, j] - rkj * rkj
                if sq <= 3.4526698e-4 * ref_norms[world, j]:
                    sq = float(0.0)
                    for i in range(k + 1, isl_m):
                        v = M_small[world, i, j]
                        sq += v * v
                    ref_norms[world, j] = sq
                col_norms[world, j] = sq
            _barrier()
            rank += 1

        if rank < isl_m:
            for kk in range(rank):
                k = rank - 1 - kk
                tail_part = float(0.0)
                for j in range(rank + ((lane - rank % LANES + LANES) % LANES), isl_m, LANES):
                    v = M_small[world, k, j]
                    tail_part += v * v
                tail_sq = wp.tile_extract(wp.tile_sum(wp.tile(tail_part)), 0)
                if tail_sq == 0.0:
                    if lane == 0:
                        rz_tau[world, k] = 0.0
                    _barrier()
                    continue
                head = M_small[world, k, k]
                norm = wp.sqrt(head * head + tail_sq)
                diag = -norm if head >= 0.0 else norm
                denom = head - diag
                tau = (diag - head) / diag
                inv_denom = 1.0 / denom
                if lane == 0:
                    rz_tau[world, k] = tau
                    M_small[world, k, k] = diag
                for j in range(rank + ((lane - rank % LANES + LANES) % LANES), isl_m, LANES):
                    M_small[world, k, j] = M_small[world, k, j] * inv_denom
                _barrier()
                for i in range(lane, k, LANES):
                    dot = M_small[world, i, k]
                    for j in range(rank, isl_m):
                        dot += M_small[world, k, j] * M_small[world, i, j]
                    s = tau * dot
                    M_small[world, i, k] = M_small[world, i, k] - s
                    for j in range(rank, isl_m):
                        M_small[world, i, j] = M_small[world, i, j] - s * M_small[world, k, j]
                _barrier()

        incompat = _qr_apply_solve_tiled(
            M_small, perm_small, row_scale, q_tau, rz_tau, world, lane, isl_m, rank, r_small, u_small
        )

        corrections = refinement
        if error and regularization > 0.0:
            corrections += 1
        if corrections > 0:
            for a in range(lane, isl_m, LANES):
                r_small[world, a] = u_small[world, a]
            _barrier()
            for correction in range(corrections):
                if lane == 0:
                    _apply_damping_transposed_island(
                        world, isl_off, isl_m, regularization, island_rows, row_class, diag_raw, lam, r_small
                    )
                _barrier()
                _qr_apply_solve_tiled(
                    M_small, perm_small, row_scale, q_tau, rz_tau, world, lane, isl_m, rank, r_small, z_small
                )
                for a in range(lane, isl_m, LANES):
                    r_small[world, a] = z_small[world, a]
                _barrier()
                if correction < refinement:
                    for a in range(lane, isl_m, LANES):
                        u_small[world, a] = u_small[world, a] + r_small[world, a]
                    _barrier()
                else:
                    delta_part = float(0.0)
                    u_part = float(0.0)
                    for a in range(lane, isl_m, LANES):
                        for b in range(isl_m):
                            c_ab = C_small[world, a, b]
                            delta_part += r_small[world, a] * c_ab * r_small[world, b]
                            u_part += u_small[world, a] * c_ab * u_small[world, b]
                    tot_delta_sq += wp.tile_extract(wp.tile_sum(wp.tile(delta_part)), 0)
                    tot_u_sq += wp.tile_extract(wp.tile_sum(wp.tile(u_part)), 0)

        bad_part = int(0)
        if lane == 0 and rank == 0 and b_sq > 1.0e-30:
            bad_part = 1
        for a in range(lane, isl_m, LANES):
            ua = u_small[world, a]
            if not wp.isfinite(ua):
                bad_part = 1
            u_full[world, island_rows[world, isl_off + a]] = ua
            if delta_full and error and regularization > 0.0:
                delta_full[world, island_rows[world, isl_off + a]] = r_small[world, a]
        failed = int(wp.tile_extract(wp.tile_sum(wp.tile(bad_part)), 0) > 0)
        if failed != 0:
            world_failed = 1
        world_rank_def += isl_m - rank
        if rank < isl_m and incompat > 1.0e-3:
            world_incompat_bit = 65536
        _barrier()

    if lane == 0:
        if error and regularization > 0.0:
            error[world] = wp.sqrt(wp.max(tot_delta_sq, 0.0) / wp.max(tot_u_sq, 1.0e-30))
        singular_flag[world] = world_failed
        rank_def_flag[world] = (world_rank_def | world_incompat_bit) if world_failed == 0 else 0
