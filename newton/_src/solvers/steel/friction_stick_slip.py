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
    slipped: wp.array[int],
):
    """Flag the anchors that ``finish_patch_impulses`` released while their region stayed loaded: they slipped.

    A release whose slip is slower than the speed the pair's kinetic friction removes from the two bodies' masses
    in one step is not flagged: at this step size it cannot be told from sticking, and an unconverged solve
    releases resting anchors at such speeds. A body has a part in that speed only if it can move relative to its
    nearest kinematic ancestor or the world (``body_slip_mobile``): not a kinematic body, nor one fixed to the
    world or to a kinematic parent. Any other body, including an articulated link, enters with its own inverse
    mass, not the effective mass of its articulation.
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
    inv_mass = float(0.0)
    if a >= 0 and body_slip_mobile[a] != 0:
        inv_mass += body_inv_mass[a]
    if b >= 0 and body_slip_mobile[b] != 0:
        inv_mass += body_inv_mass[b]
    kinetic = combine_shape_coefficients(frame.shape_a[c], frame.shape_b[c], shape_mu, friction_combine)
    if wp.length(speed) > kinetic * load * inv_mass:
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
