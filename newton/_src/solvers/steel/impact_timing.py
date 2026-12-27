# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Time-of-impact integration of isolated restitution impacts of free rigid bodies.

By default a firing restitution row sets the end-of-step relative normal velocity to ``-e u0`` (``u0`` the
step-start closing velocity), and the step integrates positions with that velocity over the whole step. A contact
that starts at gap ``phi`` therefore ends ``(1 + e) phi`` farther out than a body that flies to the surface and
rebounds there, and the rebound does not depend on where in the step the impact falls, although the step's
forces act before the impact for part of the step and after it for the rest.

``restitution_time_of_impact=True`` splits the step of an isolated impact at its time of impact ``t_c``
(:func:`time_of_impact_law`). The integrator moves positions with the end-of-step velocity, so it reads
velocities at half steps: the step-start velocity ``u0`` holds half a step before the step and the unconstrained
velocity ``u_free`` (step-start velocity plus the step's force impulse) at its middle. With ``D = u_free - u0``
and ``s = t_c / dt``, the row rebounds the impact-time closing velocity ``u0 + (s + 1/2) D`` and adds the force
impulse of the rest of the step, and the positions follow free flight until ``t_c`` and the rebound afterwards:

- positions integrate with ``v_pos = v + alpha (v_free - v)``, ``v`` the solved velocity, with ``alpha`` set so
  the gap ends where the law puts it. ``v - v_free`` is the velocity change of the contact impulses, so the
  extra displacement ``alpha dt (v_free - v)`` conserves the momentum of a pair and moves no center of mass;
- without forces (``D = 0``) the rebound stays ``-e u0`` and ``alpha = s = phi / (-u0 dt)``: free flight to
  the surface, then the rebound velocity.

Under gravity alone this keeps a bouncing ball on the integrator's own free-flight parabola (the exact one shifted
by half a step) at every impact phase.

An impact is isolated when:

- each responding side is a free rigid body (one FREE root joint, no other joint on the body), not prescribed,
  and the contact takes the free-body rows;
- every contact of such a body that the step acts on (touching, or reaching the surface with the unconstrained
  or the solved velocity), and every contact with another responding body, is a firing restitution contact with
  a positive gap, whose rebound separates and does not return to the surface within the step;
- these contacts share one partner (the world, a shape without response DOFs, or one other such free body) and
  agree on ``alpha`` to within :data:`TIME_OF_IMPACT_SPREAD`.

Everything else keeps the default law, including resting, pressed, sliding, articulated and multi-partner
contacts. A body found to reach another contact only with its solved velocity keeps its timed rebound target and
the whole-step position integration.

The timing moves a body's end pose by at most ``alpha dt (|v_free - v| + 2 |w_free - w| r)`` from its default
end pose (``r`` the body's reach from its origin). This can bring it into contact with a shape without any reported
contact (a contact gap smaller than the displacement), so a timed body also keeps the whole-step position
integration, with its impact partner, when one of its shapes, at its timed end pose, ends within the other
shape's bound of any other colliding shape at that shape's default end pose (static and ground shapes have none;
the distance of the shape AABBs grown by the shape margins, a plane as a half-space). This needs no reported
contact with that shape. Exempt are only the shape pairs that the timed impact is reported to hit: a shape of the
timed partner body, which moves with the same fraction, and planes or convex ground shapes, each only for the
shape of the timed body that hit it. Another shape of the timed body keeps the guard against them. A triangle mesh
or height field can include an unreported wall beside the reported landing surface, so landing on one can disable
timing.

The timing replaces only the end orientation, for which the step computed the published angular velocity. The
published angular velocity is then expressed in the timed orientation (with ``free_rigid_rotation="midpoint"`` it
carries the same angular momentum there) and scaled down to at most the default law's kinetic energy
(:func:`republish_time_of_impact_angular_velocity`).
"""

import numpy as np
import warp as wp

from ...geometry.flags import ShapeFlags
from ...geometry.types import GeoType
from .kernels import (
    _CONTACT_END_GAP_SLOP,
    WARP_DETERMINISM_OFF,
    FrictionPatches,
    _contact_points_world,
    contact_rebound_velocity,
    contact_restitution_fires,
    contact_row_points,
    mixed_contact_restitution,
    surface_contact_target,
)

wp.set_module_options({"enable_backward": False, **WARP_DETERMINISM_OFF})

# Largest spread of the position fractions (``alpha``) of one body's impacting contacts that still counts as one
# impact (a box landing flat hits with four corners at once).
TIME_OF_IMPACT_SPREAD = 1.0e-3

_NO_PARTNER = wp.constant(-1)
_UNSET_PARTNER = wp.constant(2147483647)
_UNSET_PARTNER_MAX = wp.constant(-2)
_PLANE = wp.constant(int(GeoType.PLANE))
_CONVEX_MESH = wp.constant(int(GeoType.CONVEX_MESH))
_SPHERE = wp.constant(int(GeoType.SPHERE))
_BOX = wp.constant(int(GeoType.BOX))
_ELLIPSOID = wp.constant(int(GeoType.ELLIPSOID))
_CAPSULE = wp.constant(int(GeoType.CAPSULE))
_CYLINDER = wp.constant(int(GeoType.CYLINDER))
_CONE = wp.constant(int(GeoType.CONE))
_COLLIDE_SHAPES = wp.constant(int(ShapeFlags.COLLIDE_SHAPES))

# Extent of a body with an unbounded shape (a plane): large, so its timing displacement blocks every neighbour,
# but finite, so a body whose velocity the contacts do not change still has none.
UNBOUNDED_EXTENT = 1.0e15
_UNBOUNDED_EXTENT = wp.constant(UNBOUNDED_EXTENT)


def eligible_free_articulations(model, plan) -> tuple[np.ndarray, np.ndarray]:
    """Return a per-articulation 0/1 mask of unprescribed free rigid bodies with no other joint on the body,
    and each articulation's last tree joint (the FREE root of a free rigid body)."""
    eligible = (plan.is_free_rigid != 0).astype(np.int32)
    eligible[plan.prescribed_articulation != 0] = 0
    root_joint = (plan.articulation_joint_end.astype(np.int64) - 1).astype(np.int32)
    if np.any(eligible):
        joint_parent = model.joint_parent.numpy()
        joint_child = model.joint_child.numpy()
        references = np.zeros(max(model.body_count, 1), dtype=np.int64)
        np.add.at(references, joint_child[joint_child >= 0], 1)
        np.add.at(references, joint_parent[joint_parent >= 0], 1)
        for art in np.flatnonzero(eligible):
            if references[int(joint_child[int(root_joint[art])])] != 1:
                eligible[art] = 0
    return eligible, root_joint


@wp.func
def _free_point_normal_velocity(
    art: int,
    point: wp.vec3,
    normal: wp.vec3,
    articulation_origin: wp.array[wp.vec3],
    articulation_dof_start: wp.array[int],
    free_root_anchor: wp.array[wp.quat],
    velocity: wp.array[float],
):
    """Normal velocity of a free body's point from its ``[v, omega]`` at the origin, in the FREE anchor frame."""
    d = articulation_dof_start[art]
    anchor = free_root_anchor[art]
    v = wp.quat_rotate(anchor, wp.vec3(velocity[d + 0], velocity[d + 1], velocity[d + 2]))
    w = wp.quat_rotate(anchor, wp.vec3(velocity[d + 3], velocity[d + 4], velocity[d + 5]))
    return wp.dot(normal, v + wp.cross(w, point - articulation_origin[art]))


@wp.func
def _relative_normal_velocity(
    free_a: bool,
    art_a: int,
    point_a: wp.vec3,
    free_b: bool,
    art_b: int,
    point_b: wp.vec3,
    normal: wp.vec3,
    articulation_origin: wp.array[wp.vec3],
    articulation_dof_start: wp.array[int],
    free_root_anchor: wp.array[wp.quat],
    velocity: wp.array[float],
):
    u = float(0.0)
    if free_a:
        u += _free_point_normal_velocity(
            art_a, point_a, normal, articulation_origin, articulation_dof_start, free_root_anchor, velocity
        )
    if free_b:
        u -= _free_point_normal_velocity(
            art_b, point_b, normal, articulation_origin, articulation_dof_start, free_root_anchor, velocity
        )
    return u


@wp.func
def _moving_body(body: int, art: int, body_v_s: wp.array[wp.spatial_vector]):
    """Whether a body side moves at the start of the step (a kinematic or prescribed body)."""
    if body < 0 or art < 0:
        return False
    twist = body_v_s[body]
    return wp.length_sq(wp.spatial_top(twist)) + wp.length_sq(wp.spatial_bottom(twist)) > 0.0


@wp.func
def _record_side(
    art: int,
    partner: int,
    blocked: bool,
    alpha: float,
    split_events: wp.array[int],
    split_blocked: wp.array[int],
    split_alpha_min: wp.array[float],
    split_alpha_max: wp.array[float],
    split_partner_min: wp.array[int],
    split_partner_max: wp.array[int],
):
    if blocked:
        wp.atomic_add(split_blocked, art, 1)
        return
    wp.atomic_add(split_events, art, 1)
    wp.atomic_min(split_alpha_min, art, alpha)
    wp.atomic_max(split_alpha_max, art, alpha)
    wp.atomic_min(split_partner_min, art, partner)
    wp.atomic_max(split_partner_max, art, partner)


@wp.kernel
def reset_time_of_impact(
    split_events: wp.array[int],
    split_blocked: wp.array[int],
    split_alpha_min: wp.array[float],
    split_alpha_max: wp.array[float],
    split_partner_min: wp.array[int],
    split_partner_max: wp.array[int],
    split_fraction: wp.array[float],
):
    art = wp.tid()
    split_events[art] = 0
    split_blocked[art] = 0
    split_alpha_min[art] = 1.0e30
    split_alpha_max[art] = -1.0e30
    split_partner_min[art] = _UNSET_PARTNER
    split_partner_max[art] = _UNSET_PARTNER_MAX
    split_fraction[art] = 0.0


@wp.struct
class ContactGeometry:
    """The Contacts arrays and Steel's per-contact routing that the time-of-impact kernels read."""

    count: wp.array[int]
    point0: wp.array[wp.vec3]
    point1: wp.array[wp.vec3]
    normal: wp.array[wp.vec3]
    shape0: wp.array[int]
    shape1: wp.array[int]
    thickness0: wp.array[float]
    thickness1: wp.array[float]
    path: wp.array[int]
    art_a: wp.array[int]
    art_b: wp.array[int]
    # ``Contacts.rigid_contact_surface_velocity`` (may be null) and ``contact_surface_normal_velocity``.
    surface_velocity: wp.array[wp.vec3]
    surface_normal_velocity: int


@wp.struct
class FreeBodies:
    """Free-body metadata: eligibility, response DOFs, step-start origins and FREE anchor frames."""

    eligible: wp.array[int]
    response_dof_count: wp.array[int]
    origin: wp.array[wp.vec3]
    dof_start: wp.array[int]
    anchor: wp.array[wp.quat]


@wp.func
def _contact_sides(c: int, geo: ContactGeometry, bodies: FreeBodies, shape_body: wp.array[int]):
    """Return ``(body_a, body_b, responding_a, responding_b, free_a, free_b)`` of contact ``c``."""
    body_a = int(-1)
    body_b = int(-1)
    if geo.shape0[c] >= 0:
        body_a = shape_body[geo.shape0[c]]
    if geo.shape1[c] >= 0:
        body_b = shape_body[geo.shape1[c]]
    art_a = geo.art_a[c]
    art_b = geo.art_b[c]
    # A side without response DOFs is ground for the solve, and so it is here.
    resp_a = body_a >= 0 and art_a >= 0 and bodies.response_dof_count[art_a] > 0
    resp_b = body_b >= 0 and art_b >= 0 and bodies.response_dof_count[art_b] > 0
    free_a = resp_a and bodies.eligible[art_a] != 0
    free_b = resp_b and bodies.eligible[art_b] != 0
    return body_a, body_b, resp_a, resp_b, free_a, free_b


@wp.func
def time_of_impact_law(phi: float, u0: float, u_free: float, restitution: float, dt: float):
    """Return ``(rebound, fraction)`` of a timed impact, or a negative fraction when the impact cannot be timed.

    The step's velocity is read at half steps, as the integrator moves positions: the step-start closing velocity
    ``u0`` holds half a step before the step and ``u_free`` at its middle, so the closing velocity is
    ``u(t) = u0 + (t / dt + 1/2) D`` with ``D = u_free - u0``, and the gap ``phi + (u0 + D/2) t + D t^2 / (2 dt)``
    ends at ``phi + u_free dt`` like the free drift. With ``t_c`` its first zero and ``s = t_c / dt``:

    - the rebound target (the end-of-step relative normal velocity) is ``-e u(t_c) + (1/2 - s) D``;
    - the gap ends at ``g = -e u(t_c) (dt - t_c) + D (dt - t_c)^2 / (2 dt)``;
    - ``fraction`` is the ``alpha`` of ``v_pos = v + alpha (v_free - v)`` that ends the gap at ``g``.

    Without forces (``D = 0``) the rebound is ``-e u0`` and ``alpha = s``. An impact whose rebound does not
    separate, or that would come back to the surface within the step, is not timed.
    """
    d = u_free - u0
    b = u0 + 0.5 * d
    a = 0.5 * d / dt
    disc = wp.max(b * b - 4.0 * a * phi, 0.0)
    denominator = -b + wp.sqrt(disc)
    if denominator <= 0.0:
        return 0.0, -1.0
    t_c = wp.min(2.0 * phi / denominator, dt)
    s = t_c / dt
    u_impact = u0 + (s + 0.5) * d
    rebound = -restitution * u_impact + (0.5 - s) * d
    remaining = dt - t_c
    end_gap = -restitution * u_impact * remaining + 0.5 * d * remaining * remaining / dt
    if rebound <= 0.0 or end_gap < 0.0 or u_free >= rebound:
        return 0.0, -1.0
    fraction = ((end_gap - phi) / dt - rebound) / (u_free - rebound)
    if fraction < 0.0 or fraction > 1.0:
        return 0.0, -1.0
    return rebound, fraction


@wp.kernel
def classify_time_of_impact_contacts(
    geo: ContactGeometry,
    bodies: FreeBodies,
    shape_body: wp.array[int],
    body_q: wp.array[wp.transform],
    body_v_s: wp.array[wp.spatial_vector],
    shape_material_restitution: wp.array[float],
    restitution_combine: int,
    restitution_velocity_threshold: float,
    recovery_phi: wp.array[float],
    friction_patches: FrictionPatches,
    contact_shared_anchor: int,
    contact_friction_shared_anchor: int,
    free_velocity: wp.array[float],
    dt: float,
    # outputs
    split_events: wp.array[int],
    split_blocked: wp.array[int],
    split_alpha_min: wp.array[float],
    split_alpha_max: wp.array[float],
    split_partner_min: wp.array[int],
    split_partner_max: wp.array[int],
    contact_split: wp.array[int],
    contact_rebound: wp.array[float],
):
    """Record, per responding articulation, its timed impacts and the contacts that block timing.

    Mirrors the free-body normal row: the same witness points, gap, rebound and firing test
    (:func:`~newton._src.solvers.steel.kernels.contact_restitution_fires`) with the unconstrained velocity.
    A timed impact stores its time-of-impact rebound target in ``contact_rebound``.
    """
    c = wp.tid()
    if c >= geo.count[0]:
        return
    contact_split[c] = 0
    if geo.path[c] < 0:
        return
    body_a, body_b, resp_a, resp_b, free_a, free_b = _contact_sides(c, geo, bodies, shape_body)
    if not resp_a and not resp_b:
        return
    art_a = geo.art_a[c]
    art_b = geo.art_b[c]
    shape_a = geo.shape0[c]
    shape_b = geo.shape1[c]
    normal = -geo.normal[c]
    point_a_world, point_b_world = _contact_points_world(
        c, body_a, body_b, normal, geo.point0, geo.point1, geo.thickness0, geo.thickness1, body_q
    )
    phi = wp.dot(normal, point_a_world - point_b_world)
    restitution = mixed_contact_restitution(shape_a, shape_b, shape_material_restitution, restitution_combine)
    if recovery_phi and recovery_phi[c] <= 0.0:
        phi = recovery_phi[c]
        restitution = 0.0
    point_a_normal, point_b_normal = contact_row_points(
        c, 0, point_a_world, point_b_world, contact_shared_anchor, contact_friction_shared_anchor, friction_patches
    )

    # A responding side that is not a free body (an articulated link) cannot be timed; it blocks its partner.
    timed = (not resp_a or free_a) and (not resp_b or free_b)
    # A moving side without response DOFs (a kinematic body) is not ground: its motion is not in u_free.
    if not resp_a and _moving_body(body_a, art_a, body_v_s):
        timed = False
    if not resp_b and _moving_body(body_b, art_b, body_v_s):
        timed = False
    # The normal row's target: the surface's normal velocity with contact_surface_normal_velocity, else zero.
    normal_target = float(0.0)
    if geo.surface_normal_velocity != 0:
        normal_target = surface_contact_target(geo.surface_velocity, c, normal)
    # A surface moving along the normal is not ground either: the law assumes a still surface, so the contact
    # keeps the default law, whose row targets and rebounds the surface velocity.
    if normal_target != 0.0:
        timed = False
    split = False
    alpha = float(0.0)
    if timed:
        u_free = _relative_normal_velocity(
            free_a,
            art_a,
            point_a_normal,
            free_b,
            art_b,
            point_b_normal,
            normal,
            bodies.origin,
            bodies.dof_start,
            bodies.anchor,
            free_velocity,
        )
        rebound = contact_rebound_velocity(
            restitution,
            body_a,
            art_a,
            body_b,
            art_b,
            point_a_normal,
            point_b_normal,
            normal,
            bodies.origin,
            body_v_s,
            restitution_velocity_threshold,
            normal_target,
        )
        fires = rebound > 0.0 and contact_restitution_fires(phi, u_free, dt)
        ground = not resp_a or not resp_b
        if not fires and ground and phi > _CONTACT_END_GAP_SLOP and phi + dt * u_free > _CONTACT_END_GAP_SLOP:
            # A contact the free motion does not reach does not act. Against ground the timed body moves with a
            # convex combination of its solved and free velocities, so the post-solve check of the solved motion
            # covers it. Two bodies timed with different fractions do not, so such a contact blocks both.
            return
        # Only an impact that starts separated, on the free-body rows, has a time of impact inside the step.
        split = fires and phi > _CONTACT_END_GAP_SLOP and u_free < 0.0 and geo.path[c] == 1
        if split:
            # rebound = -e u0, so u0 = -rebound / e.
            u0 = -rebound / restitution
            rebound_timed, fraction = time_of_impact_law(phi, u0, u_free, restitution, dt)
            if fraction >= 0.0:
                contact_rebound[c] = rebound_timed
                contact_split[c] = 1
                alpha = fraction
            else:
                split = False
    partner_of_a = _NO_PARTNER
    partner_of_b = _NO_PARTNER
    if resp_b:
        partner_of_a = art_b
    if resp_a:
        partner_of_b = art_a
    if resp_a:
        _record_side(
            art_a,
            partner_of_a,
            not split,
            alpha,
            split_events,
            split_blocked,
            split_alpha_min,
            split_alpha_max,
            split_partner_min,
            split_partner_max,
        )
    if resp_b:
        _record_side(
            art_b,
            partner_of_b,
            not split,
            alpha,
            split_events,
            split_blocked,
            split_alpha_min,
            split_alpha_max,
            split_partner_min,
            split_partner_max,
        )


@wp.func
def _isolated(
    art: int,
    eligible: wp.array[int],
    split_events: wp.array[int],
    split_blocked: wp.array[int],
    split_alpha_min: wp.array[float],
    split_alpha_max: wp.array[float],
    split_partner_min: wp.array[int],
    split_partner_max: wp.array[int],
    spread: float,
):
    return (
        eligible[art] != 0
        and split_events[art] > 0
        and split_blocked[art] == 0
        and split_partner_min[art] == split_partner_max[art]
        and split_alpha_max[art] - split_alpha_min[art] <= spread
    )


@wp.kernel
def finalize_time_of_impact(
    eligible: wp.array[int],
    split_events: wp.array[int],
    split_blocked: wp.array[int],
    split_alpha_min: wp.array[float],
    split_alpha_max: wp.array[float],
    split_partner_min: wp.array[int],
    split_partner_max: wp.array[int],
    spread_fraction: float,
    # outputs
    split_fraction: wp.array[float],
):
    """Set ``alpha`` for each articulation whose impact, and its partner's, is isolated; else zero."""
    art = wp.tid()
    spread = spread_fraction
    if not _isolated(
        art,
        eligible,
        split_events,
        split_blocked,
        split_alpha_min,
        split_alpha_max,
        split_partner_min,
        split_partner_max,
        spread,
    ):
        return
    partner = split_partner_min[art]
    if partner >= 0:
        # The partner must be isolated with this body alone, so both see the same contact set.
        if not _isolated(
            partner,
            eligible,
            split_events,
            split_blocked,
            split_alpha_min,
            split_alpha_max,
            split_partner_min,
            split_partner_max,
            spread,
        ):
            return
        if split_partner_min[partner] != art:
            return
    # Keep the fraction positive so it marks a timed body even for an impact at the step start.
    split_fraction[art] = wp.max(0.5 * (split_alpha_min[art] + split_alpha_max[art]), 1.0e-30)


@wp.kernel
def apply_time_of_impact_rebound(
    geo: ContactGeometry,
    contact_world: wp.array[int],
    contact_slot: wp.array[int],
    contact_split: wp.array[int],
    contact_rebound: wp.array[float],
    split_fraction: wp.array[float],
    # outputs
    mf_row_rebound_velocity: wp.array2d[float],
):
    """Give the free-body normal row of each isolated impact its time-of-impact rebound target."""
    c = wp.tid()
    if c >= geo.count[0] or contact_split[c] == 0:
        return
    art_a = geo.art_a[c]
    art_b = geo.art_b[c]
    if (art_a >= 0 and split_fraction[art_a] > 0.0) or (art_b >= 0 and split_fraction[art_b] > 0.0):
        mf_row_rebound_velocity[contact_world[c], contact_slot[c]] = contact_rebound[c]


@wp.kernel
def block_time_of_impact_after_solve(
    geo: ContactGeometry,
    bodies: FreeBodies,
    shape_body: wp.array[int],
    body_q: wp.array[wp.transform],
    friction_patches: FrictionPatches,
    contact_shared_anchor: int,
    contact_friction_shared_anchor: int,
    contact_split: wp.array[int],
    split_partner_min: wp.array[int],
    solved_velocity: wp.array[float],
    dt: float,
    # in/out
    split_fraction: wp.array[float],
):
    """Untime the positions of a body that its solved velocity carries into another contact this step."""
    c = wp.tid()
    if c >= geo.count[0] or geo.path[c] < 0 or contact_split[c] != 0:
        return
    body_a, body_b, _resp_a, _resp_b, free_a, free_b = _contact_sides(c, geo, bodies, shape_body)
    timed_a = free_a and split_fraction[geo.art_a[c]] > 0.0
    timed_b = free_b and split_fraction[geo.art_b[c]] > 0.0
    if not timed_a and not timed_b:
        return
    normal = -geo.normal[c]
    point_a_world, point_b_world = _contact_points_world(
        c, body_a, body_b, normal, geo.point0, geo.point1, geo.thickness0, geo.thickness1, body_q
    )
    phi = wp.dot(normal, point_a_world - point_b_world)
    # The same points as the classification, so both checks see one convex combination of velocities.
    point_a, point_b = contact_row_points(
        c, 0, point_a_world, point_b_world, contact_shared_anchor, contact_friction_shared_anchor, friction_patches
    )
    u = _relative_normal_velocity(
        free_a,
        geo.art_a[c],
        point_a,
        free_b,
        geo.art_b[c],
        point_b,
        normal,
        bodies.origin,
        bodies.dof_start,
        bodies.anchor,
        solved_velocity,
    )
    if phi + dt * u > _CONTACT_END_GAP_SLOP:
        return
    for k in range(2):
        art = geo.art_a[c]
        if k == 1:
            art = geo.art_b[c]
        if art >= 0 and bodies.eligible[art] != 0 and split_fraction[art] > 0.0:
            partner = split_partner_min[art]
            split_fraction[art] = 0.0
            if partner >= 0:
                split_fraction[partner] = 0.0


@wp.func
def _shape_local_bounds(
    s: int,
    shape_type: wp.array[int],
    shape_scale: wp.array[wp.vec3],
    shape_lower: wp.array[wp.vec3],
    shape_upper: wp.array[wp.vec3],
):
    """Local AABB of a shape. A primitive's follows its current ``shape_scale``, like the broad phase, since
    ``shape_collision_aabb_*`` keep the scale of :meth:`~newton.ModelBuilder.finalize`; other shapes use those."""
    t = shape_type[s]
    scale = shape_scale[s]
    hi = wp.vec3(0.0)
    if t == _SPHERE:
        hi = wp.vec3(scale[0], scale[0], scale[0])
    elif t == _BOX or t == _ELLIPSOID:
        hi = scale
    elif t == _CAPSULE:
        hi = wp.vec3(scale[0], scale[0], scale[1] + scale[0])
    elif t == _CYLINDER:
        radial = scale[0]
        if scale[2] > 0.0 and scale[2] >= scale[1]:
            # A barrel: its side bulges out by the sagitta of the arc of radius scale[2].
            radial += (scale[1] * scale[1]) / (scale[2] + wp.sqrt(scale[2] * scale[2] - scale[1] * scale[1]))
        hi = wp.vec3(radial, radial, scale[1])
    elif t == _CONE:
        hi = wp.vec3(scale[0], scale[0], scale[1])
    else:
        return shape_lower[s], shape_upper[s]
    hi = wp.vec3(wp.abs(hi[0]), wp.abs(hi[1]), wp.abs(hi[2]))
    return -hi, hi


@wp.kernel
def accumulate_body_extent(
    shape_body: wp.array[int],
    shape_type: wp.array[int],
    shape_transform: wp.array[wp.transform],
    shape_scale: wp.array[wp.vec3],
    shape_lower: wp.array[wp.vec3],
    shape_upper: wp.array[wp.vec3],
    shape_margin: wp.array[float],
    body_com: wp.array[wp.vec3],
    # in/out, zeroed by the caller
    body_extent: wp.array[float],
):
    """Raise a body's extent to the reach of one of its shapes: the farthest local AABB corner plus the surface
    margin, from the body's center of mass; :data:`UNBOUNDED_EXTENT` for a plane or an unbounded shape."""
    s = wp.tid()
    body = shape_body[s]
    if body < 0:
        return
    if not _bounded_shape(s, shape_type, shape_lower, shape_upper):
        wp.atomic_max(body_extent, body, _UNBOUNDED_EXTENT)
        return
    lower, upper = _shape_local_bounds(s, shape_type, shape_scale, shape_lower, shape_upper)
    xform = shape_transform[s]
    com = body_com[body]
    reach = float(0.0)
    for i in range(8):
        corner = wp.vec3(lower[0], lower[1], lower[2])
        if i & 1:
            corner[0] = upper[0]
        if i & 2:
            corner[1] = upper[1]
        if i & 4:
            corner[2] = upper[2]
        reach = wp.max(reach, wp.length(wp.transform_point(xform, corner) - com))
    wp.atomic_max(body_extent, body, wp.min(reach + shape_margin[s], _UNBOUNDED_EXTENT))


def refresh_body_extents(model, body_extent: wp.array) -> None:
    """Recompute ``body_extent`` on the device from the model's current shapes, margins and centers of mass.

    Reads ``shape_transform``, ``shape_scale``, ``shape_margin``, the shapes' local collision AABBs and
    ``body_com``, so call it at construction and after :attr:`~newton.ModelFlags.SHAPE_PROPERTIES`,
    :attr:`~newton.ModelFlags.SHAPE_TYPE_AND_SOURCE` or :attr:`~newton.ModelFlags.BODY_INERTIAL_PROPERTIES`
    notifications. Graph-capture safe.
    """
    body_extent.zero_()
    if model.shape_count:
        wp.launch(
            accumulate_body_extent,
            dim=model.shape_count,
            inputs=[
                model.shape_body,
                model.shape_type,
                model.shape_transform,
                model.shape_scale,
                model.shape_collision_aabb_lower,
                model.shape_collision_aabb_upper,
                model.shape_margin,
                model.body_com,
            ],
            outputs=[body_extent],
            device=model.device,
        )


@wp.kernel
def time_of_impact_displacement_bound(
    bodies: FreeBodies,
    root_body: wp.array[int],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_extent: wp.array[float],
    free_velocity: wp.array[float],
    velocity: wp.array[float],
    split_fraction: wp.array[float],
    dt: float,
    # outputs
    displacement_bound: wp.array[float],
    neighbour_blocked: wp.array[int],
):
    """Bound, per timed articulation, how far any point of its body ends from where the default law puts it.

    The timed positions follow ``v_pos = v + alpha (v_free - v)``, so they differ from the default ones by the
    integration of ``alpha (v_free - v)`` over the step. A point at distance ``r`` from the step-start origin moves
    by at most ``alpha dt (|dv| + 2 |dw| r)``; the factor 2 covers the nonlinearity of the rotation update.
    """
    art = wp.tid()
    neighbour_blocked[art] = 0
    displacement_bound[art] = 0.0
    alpha = split_fraction[art]
    if alpha <= 0.0 or bodies.eligible[art] == 0:
        return
    d = bodies.dof_start[art]
    dv = wp.vec3(
        free_velocity[d + 0] - velocity[d + 0],
        free_velocity[d + 1] - velocity[d + 1],
        free_velocity[d + 2] - velocity[d + 2],
    )
    dw = wp.vec3(
        free_velocity[d + 3] - velocity[d + 3],
        free_velocity[d + 4] - velocity[d + 4],
        free_velocity[d + 5] - velocity[d + 5],
    )
    body = root_body[art]
    com = wp.transform_point(body_q[body], body_com[body])
    radius = wp.length(com - bodies.origin[art]) + body_extent[body]
    displacement_bound[art] = alpha * dt * (wp.length(dv) + 2.0 * wp.length(dw) * radius)


@wp.func
def _shape_world_transform(s: int, body: int, body_q: wp.array[wp.transform], shape_transform: wp.array[wp.transform]):
    if body < 0:
        return shape_transform[s]
    return wp.transform_multiply(body_q[body], shape_transform[s])


@wp.func
def _shape_world_box(
    s: int,
    body: int,
    body_q: wp.array[wp.transform],
    shape_transform: wp.array[wp.transform],
    shape_type: wp.array[int],
    shape_scale: wp.array[wp.vec3],
    shape_lower: wp.array[wp.vec3],
    shape_upper: wp.array[wp.vec3],
    shape_margin: wp.array[float],
):
    """Center and half extents of the world AABB of a shape at the pose ``body_q``, grown by its surface margin.

    A sphere's is its exact, rotation-invariant box; another shape's is the box of its rotated local AABB.
    """
    xform = _shape_world_transform(s, body, body_q, shape_transform)
    if shape_type[s] == _SPHERE:
        r = shape_scale[s][0] + shape_margin[s]
        return wp.transform_get_translation(xform), wp.vec3(r, r, r)
    lower, upper = _shape_local_bounds(s, shape_type, shape_scale, shape_lower, shape_upper)
    half_local = 0.5 * (upper - lower)
    rotation = wp.quat_to_matrix(wp.transform_get_rotation(xform))
    center = wp.transform_point(xform, 0.5 * (lower + upper))
    half = wp.vec3(0.0)
    for i in range(3):
        h = float(0.0)
        for j in range(3):
            h += wp.abs(rotation[i, j]) * half_local[j]
        half[i] = h + shape_margin[s]
    return center, half


@wp.func
def _bounded_shape(s: int, shape_type: wp.array[int], shape_lower: wp.array[wp.vec3], shape_upper: wp.array[wp.vec3]):
    if shape_type[s] == _PLANE:
        return False
    extent = shape_upper[s] - shape_lower[s]
    return wp.isfinite(extent[0] + extent[1] + extent[2] + shape_lower[s][0] + shape_lower[s][1] + shape_lower[s][2])


@wp.kernel
def reset_time_of_impact_shapes(
    # outputs
    impact_shape_min: wp.array[int],
    impact_shape_max: wp.array[int],
):
    s = wp.tid()
    impact_shape_min[s] = _UNSET_PARTNER
    impact_shape_max[s] = _UNSET_PARTNER_MAX


@wp.func
def _record_impact_pair(shape: int, other: int, impact_shape_min: wp.array[int], impact_shape_max: wp.array[int]):
    wp.atomic_min(impact_shape_min, shape, other)
    wp.atomic_max(impact_shape_max, shape, other)


@wp.kernel
def record_time_of_impact_shapes(
    geo: ContactGeometry,
    bodies: FreeBodies,
    shape_body: wp.array[int],
    contact_split: wp.array[int],
    split_fraction: wp.array[float],
    # outputs
    impact_shape_min: wp.array[int],
    impact_shape_max: wp.array[int],
):
    """Record, per shape of a timed body, the lowest and highest index of the shapes its timed contacts hit.

    The record is per shape pair: a reported hit exempts the hit shape from the neighbour guard only for the shape
    of the timed body that hit it, not for the body's other shapes.
    """
    c = wp.tid()
    if c >= geo.count[0] or contact_split[c] == 0:
        return
    shape_a = geo.shape0[c]
    shape_b = geo.shape1[c]
    if shape_a < 0 or shape_b < 0:
        return
    _body_a, _body_b, resp_a, resp_b, _free_a, _free_b = _contact_sides(c, geo, bodies, shape_body)
    if resp_a and split_fraction[geo.art_a[c]] > 0.0:
        _record_impact_pair(shape_a, shape_b, impact_shape_min, impact_shape_max)
    if resp_b and split_fraction[geo.art_b[c]] > 0.0:
        _record_impact_pair(shape_b, shape_a, impact_shape_min, impact_shape_max)


@wp.kernel
def block_time_of_impact_neighbours(
    bodies: FreeBodies,
    shape_body: wp.array[int],
    shape_world: wp.array[int],
    shape_world_start: wp.array[int],
    world_count: int,
    shape_type: wp.array[int],
    shape_flags: wp.array[int],
    shape_transform: wp.array[wp.transform],
    shape_scale: wp.array[wp.vec3],
    shape_lower: wp.array[wp.vec3],
    shape_upper: wp.array[wp.vec3],
    shape_margin: wp.array[float],
    body_to_articulation: wp.array[int],
    body_v_s: wp.array[wp.spatial_vector],
    end_body_q: wp.array[wp.transform],
    timed_body_q: wp.array[wp.transform],
    split_partner_min: wp.array[int],
    impact_shape_min: wp.array[int],
    impact_shape_max: wp.array[int],
    displacement_bound: wp.array[float],
    # outputs
    neighbour_blocked: wp.array[int],
):
    """Block the timing of a body that could reach any other shape, whether or not a contact was reported.

    ``end_body_q`` holds every body's end pose by the default law and ``timed_body_q`` the timed bodies' end poses
    by the timing. Another timed body ends at most its ``displacement_bound`` from its default end pose; static and
    ground shapes do not move. So a shape of a timed body can only end in contact with a shape whose distance from
    it, at its timed end pose and the other's default end pose (AABBs grown by the shape margins; a plane as a
    half-space), is at most the other's bound. Such a body keeps the default law. Exempt are only the shape pairs
    that the body's timed impact is reported to hit: a shape of its timed impact partner (both move with one
    fraction) or a plane or convex ground shape, each only for the shape of this body whose timed contact hit it
    (``impact_shape_min``/``impact_shape_max`` per shape). Another shape of the same body keeps the guard against
    it. Shapes that do not collide with shapes are skipped.
    """
    s = wp.tid()
    body = shape_body[s]
    if body < 0 or (shape_flags[s] & _COLLIDE_SHAPES) == 0:
        return
    art = body_to_articulation[body]
    if art < 0:
        return
    reach = displacement_bound[art]
    if reach <= 0.0:
        return
    bounded = _bounded_shape(s, shape_type, shape_lower, shape_upper)
    center = wp.vec3(0.0)
    half = wp.vec3(0.0)
    if bounded:
        center, half = _shape_world_box(
            s, body, timed_body_q, shape_transform, shape_type, shape_scale, shape_lower, shape_upper, shape_margin
        )
    world = shape_world[s]
    first_start = int(0)
    first_end = shape_world_start[world_count + 1]
    second_start = int(0)
    second_end = int(0)
    if world >= 0:
        first_start = shape_world_start[world]
        first_end = shape_world_start[world + 1]
        second_start = shape_world_start[world_count]
        second_end = shape_world_start[world_count + 1]
    partner = split_partner_min[art]
    hit_min = impact_shape_min[s]
    hit_max = impact_shape_max[s]
    # Replication can leave global shapes on either side of the per-world ranges.
    for k in range(3):
        start = first_start
        end = first_end
        if k == 1:
            start = second_start
            end = second_end
        elif k == 2:
            start = int(0)
            end = shape_world_start[0] if world >= 0 else int(0)
        for other in range(start, end):
            other_body = shape_body[other]
            if other_body == body or (shape_flags[other] & _COLLIDE_SHAPES) == 0:
                continue
            other_art = int(-1)
            if other_body >= 0:
                other_art = body_to_articulation[other_body]
            if other_art >= 0 and other_art == art:
                continue
            other_reach = float(0.0)
            if other_art >= 0:
                other_reach = displacement_bound[other_art]
            # Only the shape pairs of the timed impact are exempt: the hit shape, for the shape of this body that hit it.
            hit = other == hit_min or other == hit_max
            if hit and other_reach > 0.0 and other_art == partner and split_partner_min[other_art] == art:
                continue
            responding = other_art >= 0 and bodies.response_dof_count[other_art] > 0
            ground = not responding and not _moving_body(other_body, other_art, body_v_s)
            if ground and hit:
                # A floor and wall can share a mesh. A reported floor hit cannot exempt the wall.
                kind = shape_type[other]
                if (
                    kind == _PLANE
                    or kind == _BOX
                    or kind == _SPHERE
                    or kind == _CAPSULE
                    or kind == _CYLINDER
                    or kind == _CONE
                    or kind == _ELLIPSOID
                    or kind == _CONVEX_MESH
                ):
                    continue
            close = True
            if bounded and shape_type[other] == _PLANE:
                # A plane bounds the half-space behind it: the distance of the AABB from its surface.
                xform = _shape_world_transform(other, other_body, end_body_q, shape_transform)
                n = wp.quat_rotate(wp.transform_get_rotation(xform), wp.vec3(0.0, 0.0, 1.0))
                distance = wp.dot(n, center - wp.transform_get_translation(xform))
                distance -= wp.abs(n[0]) * half[0] + wp.abs(n[1]) * half[1] + wp.abs(n[2]) * half[2]
                close = distance - shape_margin[other] <= other_reach
            elif bounded and _bounded_shape(other, shape_type, shape_lower, shape_upper):
                other_center, other_half = _shape_world_box(
                    other,
                    other_body,
                    end_body_q,
                    shape_transform,
                    shape_type,
                    shape_scale,
                    shape_lower,
                    shape_upper,
                    shape_margin,
                )
                gap = wp.vec3(0.0)
                for i in range(3):
                    gap[i] = wp.max(wp.abs(other_center[i] - center[i]) - half[i] - other_half[i], 0.0)
                close = wp.length(gap) <= other_reach
            if close:
                neighbour_blocked[art] = 1
                return


@wp.kernel
def untime_time_of_impact_neighbours(
    neighbour_blocked: wp.array[int],
    split_partner_min: wp.array[int],
    # in/out
    split_fraction: wp.array[float],
):
    """Return a blocked body, and its impact partner, to the default law's whole-step positions."""
    art = wp.tid()
    if neighbour_blocked[art] == 0:
        return
    split_fraction[art] = 0.0
    partner = split_partner_min[art]
    if partner >= 0:
        split_fraction[partner] = 0.0


@wp.kernel
def time_of_impact_position_velocity(
    dof_articulation: wp.array[int],
    kinematic_dof_mask: wp.array[int],
    split_fraction: wp.array[float],
    free_velocity: wp.array[float],
    velocity: wp.array[float],
    # outputs
    position_velocity: wp.array[float],
):
    """``v_pos = v + s (v_free - v)`` on the dynamic DOFs of timed articulations; a copy of ``v`` elsewhere."""
    d = wp.tid()
    v = velocity[d]
    art = dof_articulation[d]
    if art >= 0 and kinematic_dof_mask[d] == 0:
        s = split_fraction[art]
        if s > 0.0:
            v = v + s * (free_velocity[d] - v)
    position_velocity[d] = v


@wp.kernel
def apply_time_of_impact_positions(
    root_joint: wp.array[int],
    joint_q_start: wp.array[int],
    split_fraction: wp.array[float],
    split_joint_q: wp.array[float],
    # outputs
    joint_q: wp.array[float],
    ordinary_rotation: wp.array[wp.quat],
):
    """Take the free root's coordinates from the time-of-impact integration on timed articulations.

    ``ordinary_rotation`` keeps the root rotation of the default law that this replaces, for
    :func:`republish_time_of_impact_angular_velocity`.
    """
    art = wp.tid()
    if split_fraction[art] <= 0.0:
        return
    start = joint_q_start[root_joint[art]]
    ordinary_rotation[art] = wp.quat(joint_q[start + 3], joint_q[start + 4], joint_q[start + 5], joint_q[start + 6])
    for k in range(7):
        joint_q[start + k] = split_joint_q[start + k]


@wp.func
def _isotropic(inertia: wp.mat33):
    return (
        inertia[0, 0] == inertia[1, 1]
        and inertia[1, 1] == inertia[2, 2]
        and inertia[0, 1] == 0.0
        and inertia[0, 2] == 0.0
        and inertia[1, 0] == 0.0
        and inertia[1, 2] == 0.0
        and inertia[2, 0] == 0.0
        and inertia[2, 1] == 0.0
    )


@wp.kernel
def republish_time_of_impact_angular_velocity(
    root_joint: wp.array[int],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_child: wp.array[int],
    joint_X_c: wp.array[wp.transform],
    body_inertia: wp.array[wp.mat33],
    split_fraction: wp.array[float],
    ordinary_rotation: wp.array[wp.quat],
    joint_q: wp.array[float],
    carry_momentum: int,
    # in/out
    joint_qd: wp.array[float],
):
    """Express a timed root's published angular velocity in its timed end orientation without adding energy.

    The step publishes the angular velocity for the default law's end orientation (with
    ``free_rigid_rotation="midpoint"`` the one that carries the step's angular momentum in that pose, capped by the
    energy budget). The timing replaces only the orientation, and the same world angular velocity carries a
    different kinetic energy ``w . R I R^T w`` in another pose. With ``carry_momentum`` the published velocity
    carries the default law's angular momentum in the timed pose; otherwise it stays the solved one. Either way it is
    scaled down to at most the default law's kinetic energy. Isotropic bodies are unaffected.
    """
    art = wp.tid()
    if split_fraction[art] <= 0.0:
        return
    joint = root_joint[art]
    inertia = body_inertia[joint_child[joint]]
    if _isotropic(inertia):
        return
    c = joint_q_start[joint]
    d = joint_qd_start[joint]
    timed = wp.quat(joint_q[c + 3], joint_q[c + 4], joint_q[c + 5], joint_q[c + 6])
    ordinary = ordinary_rotation[art]
    if timed[0] == ordinary[0] and timed[1] == ordinary[1] and timed[2] == ordinary[2] and timed[3] == ordinary[3]:
        return
    # Body frames in the joint's parent frame, the frame of the FREE joint's angular velocity.
    child_rotation = wp.quat_inverse(wp.transform_get_rotation(joint_X_c[joint]))
    frame_ordinary = ordinary * child_rotation
    frame_timed = timed * child_rotation
    w = wp.vec3(joint_qd[d + 3], joint_qd[d + 4], joint_qd[d + 5])
    w_body = wp.quat_rotate_inv(frame_ordinary, w)
    budget = wp.dot(w_body, inertia * w_body)
    published = w
    if carry_momentum != 0:
        # Carry momentum in the joint parent frame, then apply the inverse inertia in the timed body frame.
        momentum = wp.quat_rotate(frame_ordinary, inertia * w_body)
        published = wp.quat_rotate(frame_timed, wp.inverse(inertia) * wp.quat_rotate_inv(frame_timed, momentum))
    published_body = wp.quat_rotate_inv(frame_timed, published)
    energy = wp.dot(published_body, inertia * published_body)
    if energy > budget:
        published = published * wp.sqrt(budget / energy)
    for k in range(3):
        joint_qd[d + 3 + k] = published[k]
