# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Stick-slip friction on friction-patch anchors: a static bound while sticking, the kinetic one while sliding.

The stick/slip state is the anchors' own. An anchor that carries history into a step did not slip in the step
before, so it is sticking. :func:`~.friction_patches.finish_patch_impulses` releases an anchor that ends a step
saturated and slipping; :func:`record_slipped_anchors` remembers that release for one step, and a body pair with
such a release starts its new anchors sliding. Every other new anchor (a first touch, a relocated footprint, a
reset) starts sticking.

The row builders write the kinetic coefficient. :func:`apply_static_friction` raises the bound of the sticking
anchors once, before the solve, so a row's bound is fixed within a step. A pair's static bound is never below its
kinetic one: :func:`prepare_static_bounds` stores each contact's static bound, or zero for a pair without one, and
contacts share a friction patch only if these bounds are equal. The kernels are launched only by a solver
constructed with ``stick_slip_friction=True``.
"""

import warp as wp

from ...core.reset import reset_world_selected
from ...sim import ShapeFrictionMode
from ..solver import contact_friction_mode
from .friction import contact_tangent_basis
from .friction_patches import (
    WARP_DETERMINISM_OFF,
    FrictionPatches,
    _PatchFrame,
    _point_velocity,
    _sorted_range,
    patch_normal_load,
)
from .kernels import combine_shape_coefficients

wp.set_module_options({"enable_backward": False, **WARP_DETERMINISM_OFF})


@wp.func
def _region_anchor_count(
    patches: FrictionPatches,
    world: wp.array[int],
    slot: wp.array[int],
    path: wp.array[int],
    slots_needed: wp.array[int],
    route: int,
    c: int,
):
    """Count the anchors with friction rows in the region of anchor ``c``, as ``link_patch_rows`` counts them."""
    anchors = int(1)
    row = patches.next_contact[c]
    while row >= 0 and row != c:
        if slot[row] >= 0 and path[row] == route and world[row] == world[c]:
            if patches.weight[row] > 0.0 and slots_needed[row] >= 3:
                anchors += 1
        row = patches.next_contact[row]
    return anchors


@wp.kernel
def prepare_static_bounds(
    count: wp.array[int],
    shape0: wp.array[int],
    shape1: wp.array[int],
    shape_mu: wp.array[float],
    shape_mu_static: wp.array[float],
    shape_material_friction_mode: wp.array[wp.int32],
    friction_combine: int,
    bounds: wp.array[float],
):
    """Store each contact's static bound: the pair's static coefficient if it is above the kinetic one, else zero.

    A pair without kinetic friction, by its coefficients or its friction mode, has no static bound. Pairs whose
    static coefficient does not exceed the kinetic one all store zero, so stale static values that give the same
    Coulomb friction compare equal.
    """
    c = wp.tid()
    if c >= wp.min(count[0], wp.min(shape0.shape[0], bounds.shape[0])):
        return
    sa = shape0[c]
    sb = shape1[c]
    bound = float(0.0)
    if contact_friction_mode(shape_material_friction_mode, sa, sb) != int(ShapeFrictionMode.NONE):
        kinetic = combine_shape_coefficients(sa, sb, shape_mu, friction_combine)
        static = combine_shape_coefficients(sa, sb, shape_mu_static, friction_combine)
        if kinetic > 0.0 and static > kinetic:
            bound = static
    bounds[c] = bound


@wp.kernel
def apply_static_friction(
    count: wp.array[int],
    patches: FrictionPatches,
    frame: _PatchFrame,
    prev: _PatchFrame,
    slipped: wp.array[int],
    world: wp.array[int],
    slot: wp.array[int],
    path: wp.array[int],
    slots_needed: wp.array[int],
    route: int,
    mu: wp.array2d[float],
):
    """Raise the friction bound of this step's sticking anchors from the kinetic to the static coefficient.

    One thread per sorted contact. Match the kinetic split in ``link_patch_rows``. For two anchors with rows,
    multiply the static bound from :func:`prepare_static_bounds` by each anchor's share. Otherwise divide it
    equally among the anchors. Scaling by the ratio of the coefficients can overflow for tiny kinetic
    coefficients, and the kinetic row itself can round to zero. A pair without a static bound keeps its
    kinetic one, so a frictionless pair stays frictionless.
    """
    i = wp.tid()
    n = frame.center.shape[0]
    if i >= wp.min(count[0], n):
        return
    key = frame.keys[i]
    if key == wp.int64(0x7FFFFFFFFFFFFFFF):
        return
    c = frame.indices[i]
    if slot[c] < 0 or path[c] != route or slots_needed[c] < 3 or frame.valid[c] == 0:
        return
    static = frame.mu_static[c]
    if static <= 0.0:
        return
    if frame.source[c] < 0:
        # A new anchor slides only where the pair released an anchor by slipping in the previous step.
        start, stop = _sorted_range(prev.keys, n, key)
        for j in range(start, stop):
            if slipped[prev.indices[j]] != 0:
                return
    w = world[c]
    s = slot[c]
    share = static
    if patches.weight[c] > 0.0:
        anchors = _region_anchor_count(patches, world, slot, path, slots_needed, route, c)
        if anchors == 2:
            share *= patches.share[c]
        else:
            share /= float(anchors)
    mu[w, s + 1] = share
    mu[w, s + 2] = share


@wp.func
def _responds(body: int, body_slip_mobile: wp.array[wp.int32], body_to_articulation: wp.array[int]):
    """Whether friction moves ``body``: it can move relative to its nearest kinematic ancestor or the world."""
    if body < 0 or body_to_articulation[body] < 0:
        return False
    return body_slip_mobile[body] != 0


@wp.func
def _combined_row_dot(
    J: wp.array3d[float],
    Y: wp.array3d[float],
    dofs: int,
    world: int,
    row_i: int,
    pair_i: int,
    ci0: float,
    ci1: float,
    row_j: int,
    pair_j: int,
    cj0: float,
    cj1: float,
):
    """``(ci0 J_i + ci1 J_i+1) H^-1 (cj0 J_j + cj1 J_j+1)^T`` from the rows and their responses ``Y = H^-1 J^T``.

    ``row + 1`` is read only where ``pair_*`` is set: a held normal can be the last row of its world.
    """
    value = float(0.0)
    for dof in range(dofs):
        jt = ci0 * J[world, row_i, dof]
        if pair_i != 0:
            jt += ci1 * J[world, row_i + 1, dof]
        yt = cj0 * Y[world, row_j, dof]
        if pair_j != 0:
            yt += cj1 * Y[world, row_j + 1, dof]
        value += jt * yt
    return value


@wp.struct
class SlipRows:
    """This step's contact rows of one row family, as the slip inverse mass reads them.

    ``mode`` 1: dense rows ``J`` with their responses ``Y = H^-1 J^T`` over the world's degrees of freedom.
    ``mode`` 2: free-body rows, per body side ``J`` and ``M^-1 J^T`` (6 entries each) with the two bodies.
    ``mode`` 0: no rows of this step.
    """

    mode: int
    J: wp.array3d[float]
    Y: wp.array3d[float]
    dofs: wp.array[int]
    J_a: wp.array3d[float]
    J_b: wp.array3d[float]
    MiJt_a: wp.array3d[float]
    MiJt_b: wp.array3d[float]
    body_a: wp.array2d[wp.int32]
    body_b: wp.array2d[wp.int32]


@wp.func
def _free_side_dot(
    J: wp.array3d[float],
    M: wp.array3d[float],
    world: int,
    row_i: int,
    pair_i: int,
    ci0: float,
    ci1: float,
    row_j: int,
    pair_j: int,
    cj0: float,
    cj1: float,
):
    value = float(0.0)
    for k in range(6):
        jt = ci0 * J[world, row_i, k]
        if pair_i != 0:
            jt += ci1 * J[world, row_i + 1, k]
        mt = cj0 * M[world, row_j, k]
        if pair_j != 0:
            mt += cj1 * M[world, row_j + 1, k]
        value += jt * mt
    return value


@wp.func
def _row_entry(
    rows: SlipRows,
    world: int,
    row_i: int,
    pair_i: int,
    ci0: float,
    ci1: float,
    row_j: int,
    pair_j: int,
    cj0: float,
    cj1: float,
):
    """Entry of ``W = J H^-1 J^T`` between two rows: ``c0 row + c1 (row + 1)`` for a tangent pair (``pair`` set),
    ``c0 row`` for a single row (a normal, which may be the last row of its world)."""
    if rows.mode == 1:
        return _combined_row_dot(
            rows.J, rows.Y, rows.dofs[world], world, row_i, pair_i, ci0, ci1, row_j, pair_j, cj0, cj1
        )
    value = float(0.0)
    ai = rows.body_a[world, row_i]
    bi = rows.body_b[world, row_i]
    aj = rows.body_a[world, row_j]
    bj = rows.body_b[world, row_j]
    if ai >= 0 and ai == aj:
        value += _free_side_dot(rows.J_a, rows.MiJt_a, world, row_i, pair_i, ci0, ci1, row_j, pair_j, cj0, cj1)
    if ai >= 0 and ai == bj:
        value += _free_side_dot(rows.J_a, rows.MiJt_b, world, row_i, pair_i, ci0, ci1, row_j, pair_j, cj0, cj1)
    if bi >= 0 and bi == aj:
        value += _free_side_dot(rows.J_b, rows.MiJt_a, world, row_i, pair_i, ci0, ci1, row_j, pair_j, cj0, cj1)
    if bi >= 0 and bi == bj:
        value += _free_side_dot(rows.J_b, rows.MiJt_b, world, row_i, pair_i, ci0, ci1, row_j, pair_j, cj0, cj1)
    return value


@wp.func
def _tangent_coefficients(frame: _PatchFrame, c: int, direction: wp.vec3):
    """Coefficients of ``direction`` on contact ``c``'s two friction rows (their tangent basis, flipped as the rows)."""
    n = frame.normal[c]
    t0, t1 = contact_tangent_basis(n)
    if frame.flipped[c] != 0:
        # A flipped contact's rows act along the basis of -n with the opposite sense (as finish_patch_impulses
        # reads them), so its coefficients are negated to measure the same slip as an unflipped anchor's.
        t0, t1 = contact_tangent_basis(-n)
        return -wp.vec2(wp.dot(direction, t0), wp.dot(direction, t1))
    return wp.vec2(wp.dot(direction, t0), wp.dot(direction, t1))


# A slip response at or below this fraction of the tangential terms it is the difference of is roundoff of the
# single-precision elimination (the same bound as for a vanished normal pivot).
_SLIP_RESPONSE_ROUNDOFF = wp.constant(1.0e-5)


@wp.func
def _held_slip_inverse_mass(
    patches: FrictionPatches,
    frame: _PatchFrame,
    world: wp.array[int],
    slot: wp.array[int],
    path: wp.array[int],
    slots_needed: wp.array[int],
    route: int,
    rows: SlipRows,
    mu: wp.array2d[float],
    impulses: wp.array2d[float],
    c: int,
    direction: wp.vec3,
):
    """Slip speed per unit pooled friction impulse at anchor ``c``, with the region's normal rows held.

    With ``W = J H^-1 J^T`` over the region's tangent rows along ``direction`` (``t``) and its held normal rows (``n``),
    the response with the normals held is the Schur complement ``W_tt - W_tn W_nn^-1 W_nt``. The pooled friction
    acts at each anchor of the region in proportion to the anchor's friction bound in this step's rows (``mu`` of its
    first tangent row: the lever-rule share of the static or kinetic coefficient), so the value is the sum over the
    anchors ``j`` of that complement between ``c`` and ``j``, weighted by ``j``'s share of the pooled friction. A body
    that translates then has the same response at every anchor. The held normals are the anchor's own and up to three
    members at the footprint's extremes: the one farthest from the anchor and the farthest on either side of that line. Only members
    whose normal row carries an impulse this step are held: a speculative or separating member does not stop the
    bodies from moving toward it (a box on an edge whose far corners share the patch can still roll).
    Returns -1 if the rows show no response along the slip: ``W_tt <= 0``, or a complement that is not above the
    single-precision roundoff of the terms it is the difference of (``1e-5`` of the tangential terms before the
    normals are held). The caller then uses the movable bodies' inverse masses, as where no rows are stored.
    """
    w = world[c]
    # Region members: anchors (up to two) and the held normal members.
    anchor1 = int(-1)
    far = int(-1)
    far_distance = float(-1.0)
    origin = frame.center[c]
    normal = frame.normal[c]
    row = patches.next_contact[c]
    while row >= 0 and row != c:
        if slot[row] >= 0 and path[row] == route and world[row] == w:
            if anchor1 < 0 and patches.weight[row] > 0.0 and slots_needed[row] >= 3:
                anchor1 = row
            distance = wp.length_sq(frame.center[row] - origin)
            if impulses[w, slot[row]] > 0.0 and distance > far_distance:
                far_distance = distance
                far = row
        row = patches.next_contact[row]
    side_pos = int(-1)
    side_neg = int(-1)
    if far >= 0:
        axis = frame.center[far] - origin
        best_pos = float(0.0)
        best_neg = float(0.0)
        row = patches.next_contact[c]
        while row >= 0 and row != c:
            if (
                slot[row] >= 0
                and path[row] == route
                and world[row] == w
                and row != far
                and impulses[w, slot[row]] > 0.0
            ):
                side = wp.dot(wp.cross(axis, frame.center[row] - origin), normal)
                if side > best_pos:
                    best_pos = side
                    side_pos = row
                if side < best_neg:
                    best_neg = side
                    side_neg = row
            row = patches.next_contact[row]
    held = wp.vec4i(c, far, side_pos, side_neg)
    # Tangent rows of the two anchors along the slip.
    ta = _tangent_coefficients(frame, c, direction)
    tb = wp.vec2(0.0)
    if anchor1 >= 0:
        tb = _tangent_coefficients(frame, anchor1, direction)
    sa = slot[c] + 1
    sb = sa
    if anchor1 >= 0:
        sb = slot[anchor1] + 1
    # The share of the pooled friction that anchor ``c`` carries: its row's bound over the two anchors' bounds, as
    # finish_patch_impulses divides a coupled region's ellipsoid. Equal halves only where neither bound is positive.
    own = float(1.0)
    if anchor1 >= 0:
        own = 0.5
        total = wp.max(mu[w, sa], 0.0) + wp.max(mu[w, sb], 0.0)
        if total > 0.0:
            own = wp.max(mu[w, sa], 0.0) / total
    # M = W over [anchor tangent, other anchor tangent, held normals...]; unused entries stay zero.
    M = wp.spatial_matrix()
    # The anchors have three rows or more (slots_needed >= 3), so their tangent pair is ``slot + 1``, ``slot + 2``.
    M[0, 0] = _row_entry(rows, w, sa, 1, ta[0], ta[1], sa, 1, ta[0], ta[1])
    if anchor1 >= 0:
        M[0, 1] = _row_entry(rows, w, sa, 1, ta[0], ta[1], sb, 1, tb[0], tb[1])
        M[1, 0] = M[0, 1]
        M[1, 1] = _row_entry(rows, w, sb, 1, tb[0], tb[1], sb, 1, tb[0], tb[1])
    largest = float(0.0)
    for i in range(4):
        if held[i] >= 0:
            ri = slot[held[i]]
            # A held normal is one row: a member with slots_needed == 1 has no row after it.
            M[0, 2 + i] = _row_entry(rows, w, sa, 1, ta[0], ta[1], ri, 0, 1.0, 0.0)
            M[2 + i, 0] = M[0, 2 + i]
            if anchor1 >= 0:
                M[1, 2 + i] = _row_entry(rows, w, sb, 1, tb[0], tb[1], ri, 0, 1.0, 0.0)
                M[2 + i, 1] = M[1, 2 + i]
            for k in range(4):
                if held[k] >= 0:
                    M[2 + i, 2 + k] = _row_entry(rows, w, ri, 0, 1.0, 0.0, slot[held[k]], 0, 1.0, 0.0)
            largest = wp.max(largest, M[2 + i, 2 + i])
    if M[0, 0] <= 0.0:
        # The rows show no tangential response.
        return float(-1.0)
    # The tangential terms before the normals are held: the scale of the roundoff that the elimination leaves.
    before = M[0, 0]
    if anchor1 >= 0:
        before = own * M[0, 0] + (1.0 - own) * wp.abs(M[0, 1])
    # Hold the normals one at a time (the Schur complement by elimination). A footprint's normal rows are dependent
    # on a line or a point: a pivot that has vanished is a direction the earlier rows already hold; skip it.
    for k in range(2, 6):
        pivot = M[k, k]
        if largest > 1.0e-12 and pivot > 1.0e-5 * largest:
            for i in range(6):
                if i != k:
                    factor = M[i, k] / pivot
                    for j in range(6):
                        if j != k:
                            M[i, j] = M[i, j] - factor * M[k, j]
            for i in range(6):
                M[i, k] = 0.0
                M[k, i] = 0.0
    value = M[0, 0]
    if anchor1 >= 0:
        value = own * M[0, 0] + (1.0 - own) * M[0, 1]
    if value <= _SLIP_RESPONSE_ROUNDOFF * before:
        # The held normals cancel the response down to roundoff: no response along the slip.
        return float(-1.0)
    return value


@wp.func
def _bodies_inverse_mass(
    a: int,
    b: int,
    body_inv_mass: wp.array[float],
    body_slip_mobile: wp.array[wp.int32],
    body_to_articulation: wp.array[int],
):
    """Sum of the inverse masses of the bodies of a pair that respond to friction."""
    value = float(0.0)
    if _responds(a, body_slip_mobile, body_to_articulation):
        value += body_inv_mass[a]
    if _responds(b, body_slip_mobile, body_to_articulation):
        value += body_inv_mass[b]
    return value


@wp.kernel
def record_slipped_anchors(
    count: wp.array[int],
    patches: FrictionPatches,
    frame: _PatchFrame,
    world: wp.array[int],
    slot: wp.array[int],
    path: wp.array[int],
    slots_needed: wp.array[int],
    route: int,
    parents: wp.array2d[int],
    impulses: wp.array2d[float],
    shape_mu: wp.array[float],
    friction_combine: int,
    q_out: wp.array[wp.transform],
    qd_out: wp.array[wp.spatial_vector],
    com: wp.array[wp.vec3],
    body_inv_mass: wp.array[float],
    body_slip_mobile: wp.array[wp.int32],
    body_to_articulation: wp.array[int],
    contact_surface_velocity: wp.array[wp.vec3],
    rows: SlipRows,
    mu: wp.array2d[float],
    slip_inverse_mass: wp.array[float],
    slipped: wp.array[int],
):
    """Flag the anchors that ``finish_patch_impulses`` released while their region stayed loaded: they slipped.

    A release whose slip is slower than the speed the pair's kinetic friction removes at the anchor in one step is
    not flagged: at this step size it cannot be told from sticking, and an unconverged solve releases resting anchors
    at such speeds. That speed is ``kinetic * load * w``: ``load`` is the region's normal impulse and ``w`` the slip
    response per unit of the region's pooled friction impulse, with the region's normal rows held, and the pooled
    impulse split between the anchors as their rows' bounds ``mu`` split it (:func:`_held_slip_inverse_mass`). On a face, ``w`` is ``1/m`` for any body: the held normals take the friction
    torque. A link adds what its joints let it move along the slip. ``w`` is read from this step's dense articulated
    rows or free-body rows; with the option on, the solver keeps contact worlds out of the fused pair solves and the
    factor-coordinate paired route, so the dense rows hold every degree of freedom's response. Where they are not
    stored (``rows.mode == 0``), or give no response along the slip (``W_tt <= 0`` or a complement within
    roundoff of zero), ``w`` is the sum of the inverse masses of the bodies that can move relative to their nearest kinematic ancestor or the world
    (``body_slip_mobile``). ``slip_inverse_mass``, if sized, receives ``w`` for each anchor (diagnostics).
    """
    c = wp.tid()
    if c >= count[0] or slot[c] < 0 or path[c] != route or slots_needed[c] < 3:
        return
    if patches.weight[c] <= 0.0 or frame.valid[c] != 0:
        return
    load = patch_normal_load(parents, impulses, world[c], slot[c])
    if load <= 0.0:
        return
    a = frame.body_a[c]
    b = frame.body_b[c]
    speed = _point_velocity(q_out, qd_out, com, body_to_articulation, a, frame.anchor_a[c]) - _point_velocity(
        q_out, qd_out, com, body_to_articulation, b, frame.anchor_b[c]
    )
    if contact_surface_velocity:
        if frame.flipped[c] == 0:
            speed -= contact_surface_velocity[c]
        else:
            speed += contact_surface_velocity[c]
    n = frame.normal[c]
    speed -= n * wp.dot(speed, n)
    slip = wp.length(speed)
    if slip <= 0.0:
        return
    direction = speed / slip
    inv_mass = float(-1.0)
    if rows.mode != 0:
        inv_mass = _held_slip_inverse_mass(
            patches, frame, world, slot, path, slots_needed, route, rows, mu, impulses, c, direction
        )
    if inv_mass < 0.0:
        # No rows of this step in the world buffers, or rows with no positive response along the slip: the inverse
        # masses of the bodies that can move.
        inv_mass = _bodies_inverse_mass(a, b, body_inv_mass, body_slip_mobile, body_to_articulation)
    if slip_inverse_mass.shape[0] > 0:
        slip_inverse_mass[c] = inv_mass
    kinetic = combine_shape_coefficients(frame.shape_a[c], frame.shape_b[c], shape_mu, friction_combine)
    if slip > kinetic * load * inv_mass:
        slipped[c] = 1


@wp.kernel
def reset_slipped_anchors(
    world_mask: wp.array[wp.bool],
    world_count: int,
    body_world: wp.array[int],
    prev: _PatchFrame,
    slipped: wp.array[int],
):
    """Forget the slip of the selected worlds' anchors (every world without a mask), as ``_reset_history``."""
    c = wp.tid()
    if slipped[c] == 0:
        return
    if world_mask:
        selected = False
        a = prev.body_a[c]
        b = prev.body_b[c]
        if a >= 0 and reset_world_selected(body_world[a], world_mask, world_count):
            selected = True
        if b >= 0 and reset_world_selected(body_world[b], world_mask, world_count):
            selected = True
        if not selected:
            return
    slipped[c] = 0
