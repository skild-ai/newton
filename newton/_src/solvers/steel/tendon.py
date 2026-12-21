# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""MuJoCo-style tendons for :class:`~newton.solvers.SolverSteel`.

A tendon is a scalar length ``L(q)`` read from the ``mujoco:tendon_*`` custom attributes the
MJCF and USD importers write (:meth:`~newton.solvers.SolverMuJoCo.register_custom_attributes`):

- a *fixed* tendon is a linear combination of 1-DoF joint coordinates, ``L = sum_i c_i q_i``;
- a *spatial* tendon is a path through sites, optionally wrapping spheres and cylinders and split
  into branches by pulley elements, ``L = sum_s |p_1 - p_0| / divisor_s``. Its generalized Jacobian
  is the sum of point-Jacobian projections onto each straight span (the wrap arcs contribute length
  only: with the tangent points held on the wrap body the arc derivative vanishes).

``range`` limits and ``frictionloss`` become dense rows with the Jacobian ``J = dL/dq`` up to sign: two
one-sided rows ``L - lo >= 0`` and ``hi - L >= 0`` solved like joint position limits, and one row boxed to
``[-f dt, f dt]`` like joint dry friction. Armature, the ``stiffness`` / ``damping`` spring-damper
(``springlength`` dead band) and actuators with a tendon transmission are folded into the mass matrix along
``J`` and into the joint forces, the way Steel treats joint drives (:func:`apply_tendon_mass_terms_for_size`).

Every touched DOF must belong to one articulation; sites on the world, or on kinematic bodies outside
that articulation, are prescribed and enter the row target through their velocity. MuJoCo's
solref/solimp softening is not modeled.
"""

from __future__ import annotations

import warnings

import numpy as np
import warp as wp

from ...core.reset import reset_world_selected
from ...exceptions import NewtonWarning
from ...geometry import GeoType
from ...sim import BodyFlags, JointType
from ..mujoco.enums import (
    _ActuatorBiasType,
    _ActuatorDynamicsType,
    _ActuatorGainType,
    _LimitedType,
    _TendonType,
    _TendonWrapType,
)
from .kernels import (
    PGS_CONSTRAINT_TYPE_JOINT_FRICTION,
    PGS_CONSTRAINT_TYPE_JOINT_LIMIT,
    WARP_DETERMINISM_OFF,
    _reserve_bilateral_rows,
)

# Steel orders its own reductions; Warp's deterministic lowering stays off (see test_determinism).
wp.set_module_options({"enable_backward": False, **WARP_DETERMINISM_OFF})

TENDON_ROW_LIMIT_LOWER = wp.constant(1)
TENDON_ROW_LIMIT_UPPER = wp.constant(2)
TENDON_ROW_FRICTION = wp.constant(4)

# The mujoco:* attribute encodings come from the MuJoCo solver's enum module, the schema both solvers read.
TENDON_TYPE_FIXED = wp.constant(int(_TendonType.FIXED))
TENDON_WRAP_SITE = wp.constant(int(_TendonWrapType.SITE))
TENDON_WRAP_GEOM = wp.constant(int(_TendonWrapType.GEOM))
TENDON_WRAP_PULLEY = wp.constant(int(_TendonWrapType.PULLEY))

_WRAP_MINVAL = wp.constant(1.0e-15)
_WRAP_MAXVAL = wp.constant(1.0e10)
_GEO_SPHERE = wp.constant(int(GeoType.SPHERE))
_GEO_CYLINDER = wp.constant(int(GeoType.CYLINDER))


# -----------------------------------------------------------------------------
# Wrap geometry: a port of MuJoCo's ``mju_wrap`` (via mujoco_warp ``util_misc``).
# -----------------------------------------------------------------------------


@wp.func
def _segments_intersect(p1: wp.vec2, p2: wp.vec2, p3: wp.vec2, p4: wp.vec2) -> bool:
    det = (p4[1] - p3[1]) * (p2[0] - p1[0]) - (p4[0] - p3[0]) * (p2[1] - p1[1])
    if wp.abs(det) < _WRAP_MINVAL:
        return False
    a = ((p4[0] - p3[0]) * (p1[1] - p3[1]) - (p4[1] - p3[1]) * (p1[0] - p3[0])) / det
    b = ((p2[0] - p1[0]) * (p1[1] - p3[1]) - (p2[1] - p1[1]) * (p1[0] - p3[0])) / det
    return a >= 0.0 and a <= 1.0 and b >= 0.0 and b <= 1.0


@wp.func
def _safe_div(x: float, y: float) -> float:
    if y == 0.0:
        return x / _WRAP_MINVAL
    return x / y


@wp.func
def _normalized(v: wp.vec2) -> wp.vec2:
    n = wp.length(v)
    if n < _WRAP_MINVAL:
        return v
    return v / n


@wp.func
def _circle_arc_length(p0: wp.vec2, p1: wp.vec2, ind: int, radius: float) -> float:
    angle = wp.acos(wp.clamp(wp.dot(_normalized(p0), _normalized(p1)), -1.0, 1.0))
    cross = p0[1] * p1[0] - p0[0] * p1[1]
    if (cross > 0.0 and ind != 0) or (cross < 0.0 and ind == 0):
        angle = 2.0 * wp.pi - angle
    return radius * angle


@wp.func
def _wrap_circle(end: wp.vec4, side: wp.vec2, radius: float) -> tuple[float, wp.vec2, wp.vec2]:
    """2D wrap of the segment ``end`` around a circle at the origin; length ``-1`` when the span is clear."""
    none = wp.vec2(_WRAP_MAXVAL, _WRAP_MAXVAL)
    valid_side = wp.length(side) < _WRAP_MAXVAL
    end0 = wp.vec2(end[0], end[1])
    end1 = wp.vec2(end[2], end[3])
    sqlen0 = wp.dot(end0, end0)
    sqlen1 = wp.dot(end1, end1)
    sqrad = radius * radius
    if sqlen0 < sqrad or sqlen1 < sqrad or radius < _WRAP_MINVAL:
        return -1.0, none, none
    dif = end1 - end0
    dd = wp.dot(dif, dif)
    if dd < _WRAP_MINVAL:
        return -1.0, none, none
    a = wp.clamp(-wp.dot(dif, end0) / dd, 0.0, 1.0)
    tmp = a * dif + end0
    if wp.dot(tmp, tmp) > sqrad and (not valid_side or wp.dot(side, tmp) >= 0.0):
        return -1.0, none, none

    sqrt0 = wp.sqrt(sqlen0 - sqrad)
    sqrt1 = wp.sqrt(sqlen1 - sqrad)
    sol00 = wp.vec2(
        _safe_div(end[0] * sqrad + radius * end[1] * sqrt0, sqlen0),
        _safe_div(end[1] * sqrad - radius * end[0] * sqrt0, sqlen0),
    )
    sol01 = wp.vec2(
        _safe_div(end[2] * sqrad - radius * end[3] * sqrt1, sqlen1),
        _safe_div(end[3] * sqrad + radius * end[2] * sqrt1, sqlen1),
    )
    sol10 = wp.vec2(
        _safe_div(end[0] * sqrad - radius * end[1] * sqrt0, sqlen0),
        _safe_div(end[1] * sqrad + radius * end[0] * sqrt0, sqlen0),
    )
    sol11 = wp.vec2(
        _safe_div(end[2] * sqrad + radius * end[3] * sqrt1, sqlen1),
        _safe_div(end[3] * sqrad - radius * end[2] * sqrt1, sqlen1),
    )
    good0 = float(0.0)
    good1 = float(0.0)
    if valid_side:
        good0 = wp.dot(_normalized(sol00 + sol01), side)
        good1 = wp.dot(_normalized(sol10 + sol11), side)
    else:
        good0 = -wp.dot(sol00 - sol01, sol00 - sol01)
        good1 = -wp.dot(sol10 - sol11, sol10 - sol11)
    if _segments_intersect(end0, sol00, end1, sol01):
        good0 = -10000.0
    if _segments_intersect(end0, sol10, end1, sol11):
        good1 = -10000.0
    pnt0 = sol10
    pnt1 = sol11
    ind = int(1)
    if good0 > good1:
        pnt0 = sol00
        pnt1 = sol01
        ind = 0
    if _segments_intersect(end0, pnt0, end1, pnt1):
        return -1.0, none, none
    return _circle_arc_length(pnt0, pnt1, ind, radius), pnt0, pnt1


@wp.func
def _wrap_inside(end: wp.vec4, radius: float) -> tuple[float, wp.vec2, wp.vec2]:
    """2D wrap with the side point inside the circle: the path touches the circle at one point."""
    none = wp.vec2(_WRAP_MAXVAL, _WRAP_MAXVAL)
    end0 = wp.vec2(end[0], end[1])
    end1 = wp.vec2(end[2], end[3])
    len0 = wp.length(end0)
    len1 = wp.length(end1)
    dif = end1 - end0
    dd = wp.dot(dif, dif)
    if len0 <= radius or len1 <= radius or radius < _WRAP_MINVAL or len0 < _WRAP_MINVAL or len1 < _WRAP_MINVAL:
        return -1.0, none, none
    if dd > _WRAP_MINVAL:
        a = -wp.dot(dif, end0) / dd
        if a > 0.0 and a < 1.0:
            if wp.length(end0 + a * dif) <= radius:
                return -1.0, none, none

    pnt = _normalized(0.5 * (end0 + end1)) * radius
    A = _safe_div(radius, len0)
    B = _safe_div(radius, len1)
    cos_g = _safe_div(len0 * len0 + len1 * len1 - dd, 2.0 * len0 * len1)
    if cos_g < -1.0 + _WRAP_MINVAL:
        return -1.0, pnt, pnt
    if cos_g > 1.0 - _WRAP_MINVAL:
        return 0.0, pnt, pnt
    G = wp.acos(cos_g)
    # Newton on phi = asin(z) from z = 1 (mujoco_warp 3.17): iterating on z from 1 - 1e-7 fails in float32.
    phi = float(0.5 * wp.pi)
    z = float(1.0)
    asin_az = wp.asin(A)
    asin_bz = wp.asin(B)
    f = asin_az + asin_bz - wp.pi + G
    if f > 0.0:
        return 0.0, pnt, pnt
    it = int(0)
    while it < 20 and wp.abs(f) > 1.0e-6:
        sq_z = z * z
        df = (
            wp.cos(phi)
            * (
                A / wp.max(_WRAP_MINVAL, wp.sqrt(1.0 - sq_z * A * A))
                + B / wp.max(_WRAP_MINVAL, wp.sqrt(1.0 - sq_z * B * B))
            )
            - 2.0
        )
        if df > -_WRAP_MINVAL:
            return 0.0, pnt, pnt
        phi1 = phi - _safe_div(f, df)
        if phi1 > phi:
            return 0.0, pnt, pnt
        phi = phi1
        z = wp.sin(phi)
        asin_az = wp.asin(A * z)
        asin_bz = wp.asin(B * z)
        f = asin_az + asin_bz - 2.0 * phi + G
        if f > 1.0e-6:
            return 0.0, pnt, pnt
        it += 1
    if it >= 20:
        return 0.0, pnt, pnt
    vec = end1
    ang = phi - asin_bz
    if end[0] * end[3] - end[1] * end[2] > 0.0:
        vec = end0
        ang = phi - asin_az
    vec = _normalized(vec)
    pnt = wp.vec2(
        radius * (wp.cos(ang) * vec[0] - wp.sin(ang) * vec[1]),
        radius * (wp.sin(ang) * vec[0] + wp.cos(ang) * vec[1]),
    )
    return 0.0, pnt, pnt


@wp.func
def tendon_wrap(
    x0: wp.vec3, x1: wp.vec3, X_geom: wp.transform, radius: float, is_cylinder: bool, side: wp.vec3
) -> tuple[float, wp.vec3, wp.vec3]:
    """Wrap the span ``x0 -> x1`` around a sphere or a Z-axis cylinder posed at ``X_geom`` [m].

    Returns the arc length (``-1`` when the straight span clears the geom) and the two world-frame
    tangent points. ``side`` is the world side-site position, or a component of ``1e10`` for none.
    """
    none = wp.vec3(_WRAP_MAXVAL, _WRAP_MAXVAL, _WRAP_MAXVAL)
    p0 = wp.transform_point(wp.transform_inverse(X_geom), x0)
    p1 = wp.transform_point(wp.transform_inverse(X_geom), x1)
    if wp.length(p0) < _WRAP_MINVAL or wp.length(p1) < _WRAP_MINVAL:
        return -1.0, none, none

    axis0 = wp.vec3(1.0, 0.0, 0.0)
    axis1 = wp.vec3(0.0, 1.0, 0.0)
    if not is_cylinder:
        axis0 = wp.normalize(p0)
        normal = wp.cross(p0, p1)
        nrm = wp.length(normal)
        if nrm < _WRAP_MINVAL:
            # (p0, p1) parallel: pick a normal off the largest component of axis0
            a = wp.vec3(wp.abs(axis0[0]), wp.abs(axis0[1]), wp.abs(axis0[2]))
            i = int(0)
            if a[1] > a[0] and a[1] > a[2]:
                i = 1
            if a[2] > a[0] and a[2] > a[1]:
                i = 2
            helper = wp.vec3(1.0, 1.0, 1.0)
            helper[i] = 0.0
            normal = wp.normalize(wp.cross(axis0, helper))
        else:
            normal = normal / nrm
        axis1 = wp.normalize(wp.cross(normal, axis0))

    end = wp.vec4(wp.dot(p0, axis0), wp.dot(p0, axis1), wp.dot(p1, axis0), wp.dot(p1, axis1))
    valid_side = wp.length(side) < _WRAP_MAXVAL
    sidepnt = wp.vec3(0.0, 0.0, 0.0)
    side2 = wp.vec2(_WRAP_MAXVAL, _WRAP_MAXVAL)
    if valid_side:
        sidepnt = wp.transform_point(wp.transform_inverse(X_geom), side)
        side2 = _normalized(wp.vec2(wp.dot(sidepnt, axis0), wp.dot(sidepnt, axis1))) * radius

    wlen = float(0.0)
    pnt0 = wp.vec2(0.0, 0.0)
    pnt1 = wp.vec2(0.0, 0.0)
    if valid_side and wp.length(sidepnt) < radius:
        wlen, pnt0, pnt1 = _wrap_inside(end, radius)
    else:
        wlen, pnt0, pnt1 = _wrap_circle(end, side2, radius)
    if wlen < 0.0:
        return -1.0, none, none

    res0 = axis0 * pnt0[0] + axis1 * pnt0[1]
    res1 = axis0 * pnt1[0] + axis1 * pnt1[1]
    if is_cylinder:
        # helix: spread the height change over the path proportionally to planar length
        l0 = wp.sqrt((p0[0] - res0[0]) * (p0[0] - res0[0]) + (p0[1] - res0[1]) * (p0[1] - res0[1]))
        l1 = wp.sqrt((p1[0] - res1[0]) * (p1[0] - res1[0]) + (p1[1] - res1[1]) * (p1[1] - res1[1]))
        res0[2] = p0[2] + (p1[2] - p0[2]) * _safe_div(l0, l0 + wlen + l1)
        res1[2] = p0[2] + (p1[2] - p0[2]) * _safe_div(l0 + wlen, l0 + wlen + l1)
        height = wp.abs(res1[2] - res0[2])
        wlen = wp.sqrt(wlen * wlen + height * height)
    return wlen, wp.transform_point(X_geom, res0), wp.transform_point(X_geom, res1)


# -----------------------------------------------------------------------------
# Length, Jacobian, and rows
# -----------------------------------------------------------------------------


@wp.func
def _shape_world_transform(
    shape: int, shape_body: wp.array[int], shape_transform: wp.array[wp.transform], body_q: wp.array[wp.transform]
):
    body = shape_body[shape]
    if body < 0:
        return shape_transform[shape]
    return body_q[body] * shape_transform[shape]


@wp.func
def _point_velocity(
    body: int,
    point: wp.vec3,
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
):
    if body < 0:
        return wp.vec3(0.0, 0.0, 0.0)
    twist = body_qd[body]
    x_com = wp.transform_point(body_q[body], body_com[body])
    return wp.spatial_top(twist) + wp.cross(wp.spatial_bottom(twist), point - x_com)


@wp.struct
class TendonRowContext:
    """Per-thread inputs for the tendon Jacobian accumulation (one articulation row).

    ``accumulate`` selects what :func:`evaluate_tendon` computes besides the length: ``0`` nothing, ``1`` the
    Jacobian ``dL/dq`` into ``J_group``, ``2`` the rate ``J qd`` added to the returned prescribed rate.
    """

    accumulate: int
    art: int
    group_idx: int
    slot: int
    dof_start: int
    origin: wp.vec3


@wp.func
def _accumulate_span(
    ctx: TendonRowContext,
    p0: wp.vec3,
    body0: int,
    p1: wp.vec3,
    body1: int,
    scale: float,
    body_to_articulation: wp.array[int],
    body_to_joint: wp.array[int],
    joint_ancestor: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_S_s: wp.array[wp.spatial_vector],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    qd: wp.array[float],
    J_group: wp.array3d[float],
) -> tuple[float, float]:
    """Add one straight span: returns its scaled length [m] and its prescribed rate [m/s].

    The span's generalized Jacobian ``scale * u . (Jp(body1, p1) - Jp(body0, p0))`` is added to the row,
    walking each end's ancestor joints; an end outside the articulation (the world, or a kinematic body)
    contributes its point velocity to the returned prescribed rate instead.
    """
    d = p1 - p0
    length = wp.length(d)
    rate = float(0.0)
    if ctx.accumulate == 0 or body0 == body1 or length < _WRAP_MINVAL:
        return scale * length, rate
    u = d / length
    for end in range(2):
        body = body0
        point = p0
        sign = -scale
        if end == 1:
            body = body1
            point = p1
            sign = scale
        if body < 0:
            continue
        if body_to_articulation[body] != ctx.art:
            rate += sign * wp.dot(u, _point_velocity(body, point, body_q, body_qd, body_com))
            continue
        rel = point - ctx.origin
        curr = body_to_joint[body]
        while curr != -1:
            for dof in range(joint_qd_start[curr], joint_qd_start[curr + 1]):
                S = joint_S_s[dof]
                lin = wp.vec3(S[0], S[1], S[2])
                ang = wp.vec3(S[3], S[4], S[5])
                jac = sign * wp.dot(u, lin + wp.cross(ang, rel))
                if ctx.accumulate == 1:
                    J_group[ctx.group_idx, ctx.slot, dof - ctx.dof_start] += jac
                else:
                    rate += jac * qd[dof]
            curr = joint_ancestor[curr]
    return scale * length, rate


@wp.func
def _site_position(
    shape: int, shape_body: wp.array[int], shape_transform: wp.array[wp.transform], body_q: wp.array[wp.transform]
) -> wp.vec3:
    return wp.transform_get_translation(_shape_world_transform(shape, shape_body, shape_transform, body_q))


@wp.func
def evaluate_tendon(
    ctx: TendonRowContext,
    tendon: int,
    tendon_type: wp.array[int],
    tendon_joint_adr: wp.array[int],
    tendon_joint_num: wp.array[int],
    tendon_joint: wp.array[int],
    tendon_coef: wp.array[float],
    tendon_wrap_adr: wp.array[int],
    tendon_wrap_num: wp.array[int],
    tendon_wrap_type: wp.array[int],
    tendon_wrap_shape: wp.array[int],
    tendon_wrap_sidesite: wp.array[int],
    tendon_wrap_prm: wp.array[float],
    tendon_length_offset: wp.array[float],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    shape_body: wp.array[int],
    shape_transform: wp.array[wp.transform],
    shape_type: wp.array[int],
    shape_scale: wp.array[wp.vec3],
    body_com: wp.array[wp.vec3],
    body_to_articulation: wp.array[int],
    body_to_joint: wp.array[int],
    joint_ancestor: wp.array[int],
    joint_S_s: wp.array[wp.spatial_vector],
    joint_q: wp.array[float],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    qd: wp.array[float],
    J_group: wp.array3d[float],
) -> tuple[float, float]:
    """Return the tendon length [m or rad] and its rate; accumulate ``dL/dq`` into the row (see ``accumulate``)."""
    length = float(0.0)
    rate = float(0.0)
    if tendon_type[tendon] == TENDON_TYPE_FIXED:
        # joint_q is MuJoCo's qpos minus the joint reference, so the offset sum(c * ref) restores MuJoCo's length.
        length = tendon_length_offset[tendon]
        adr = tendon_joint_adr[tendon]
        for e in range(adr, adr + tendon_joint_num[tendon]):
            joint = tendon_joint[e]
            coef = tendon_coef[e]
            length += coef * joint_q[joint_q_start[joint]]
            if ctx.accumulate == 1:
                J_group[ctx.group_idx, ctx.slot, joint_qd_start[joint] - ctx.dof_start] += coef
            elif ctx.accumulate == 2:
                rate += coef * qd[joint_qd_start[joint]]
        return length, rate

    adr = tendon_wrap_adr[tendon]
    num = tendon_wrap_num[tendon]
    scale = float(1.0)
    j = int(0)
    while j < num - 1:
        e = adr + j
        type0 = tendon_wrap_type[e]
        type1 = tendon_wrap_type[e + 1]
        if type0 == TENDON_WRAP_PULLEY:
            scale = 1.0 / tendon_wrap_prm[e]
            j += 1
            continue
        if type1 == TENDON_WRAP_PULLEY:
            j += 1
            continue
        site0 = tendon_wrap_shape[e]
        p0 = _site_position(site0, shape_body, shape_transform, body_q)
        b0 = shape_body[site0]
        if type1 == TENDON_WRAP_GEOM and j + 2 < num:
            geom = tendon_wrap_shape[e + 1]
            site1 = tendon_wrap_shape[e + 2]
            p1 = _site_position(site1, shape_body, shape_transform, body_q)
            b1 = shape_body[site1]
            bg = shape_body[geom]
            gtype = shape_type[geom]
            wlen = float(-1.0)
            g0 = p0
            g1 = p1
            if gtype == _GEO_SPHERE or gtype == _GEO_CYLINDER:
                side = wp.vec3(_WRAP_MAXVAL, _WRAP_MAXVAL, _WRAP_MAXVAL)
                sidesite = tendon_wrap_sidesite[e + 1]
                if sidesite >= 0:
                    side = _site_position(sidesite, shape_body, shape_transform, body_q)
                X_geom = _shape_world_transform(geom, shape_body, shape_transform, body_q)
                wlen, g0, g1 = tendon_wrap(p0, p1, X_geom, shape_scale[geom][0], gtype == _GEO_CYLINDER, side)
            if wlen >= 0.0:
                l0, r0 = _accumulate_span(
                    ctx, p0, b0, g0, bg, scale, body_to_articulation, body_to_joint, joint_ancestor,
                    joint_qd_start, joint_S_s, body_q, body_qd, body_com, qd, J_group,
                )  # fmt: skip
                l1, r1 = _accumulate_span(
                    ctx, g1, bg, p1, b1, scale, body_to_articulation, body_to_joint, joint_ancestor,
                    joint_qd_start, joint_S_s, body_q, body_qd, body_com, qd, J_group,
                )  # fmt: skip
                length += l0 + scale * wlen + l1
                rate += r0 + r1
            else:
                l0, r0 = _accumulate_span(
                    ctx, p0, b0, p1, b1, scale, body_to_articulation, body_to_joint, joint_ancestor,
                    joint_qd_start, joint_S_s, body_q, body_qd, body_com, qd, J_group,
                )  # fmt: skip
                length += l0
                rate += r0
            j += 2
            continue
        site1 = tendon_wrap_shape[e + 1]
        p1 = _site_position(site1, shape_body, shape_transform, body_q)
        l0, r0 = _accumulate_span(
            ctx, p0, b0, p1, shape_body[site1], scale, body_to_articulation, body_to_joint, joint_ancestor,
            joint_qd_start, joint_S_s, body_q, body_qd, body_com, qd, J_group,
        )  # fmt: skip
        length += l0
        rate += r0
        j += 1
    return length, rate


@wp.kernel
def fixed_tendon_length_offsets(
    tendon_type: wp.array[int],
    tendon_joint_adr: wp.array[int],
    tendon_joint_num: wp.array[int],
    tendon_joint: wp.array[int],
    tendon_coef: wp.array[float],
    joint_qd_start: wp.array[int],
    dof_ref: wp.array[float],
    # outputs
    tendon_length_offset: wp.array[float],
):
    """Each fixed tendon's length at zero joint coordinates, ``sum(c * ref)`` [m or rad]; 0 for spatial tendons."""
    k = wp.tid()
    offset = float(0.0)
    if tendon_type[k] == TENDON_TYPE_FIXED:
        adr = tendon_joint_adr[k]
        for e in range(adr, adr + tendon_joint_num[k]):
            offset += tendon_coef[e] * dof_ref[joint_qd_start[tendon_joint[e]]]
    tendon_length_offset[k] = offset


@wp.kernel
def eval_tendon_lengths(
    tendon_index: wp.array[int],
    tendon_type: wp.array[int],
    tendon_joint_adr: wp.array[int],
    tendon_joint_num: wp.array[int],
    tendon_joint: wp.array[int],
    tendon_coef: wp.array[float],
    tendon_wrap_adr: wp.array[int],
    tendon_wrap_num: wp.array[int],
    tendon_wrap_type: wp.array[int],
    tendon_wrap_shape: wp.array[int],
    tendon_wrap_sidesite: wp.array[int],
    tendon_wrap_prm: wp.array[float],
    tendon_length_offset: wp.array[float],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    shape_body: wp.array[int],
    shape_transform: wp.array[wp.transform],
    shape_type: wp.array[int],
    shape_scale: wp.array[wp.vec3],
    body_com: wp.array[wp.vec3],
    joint_q: wp.array[float],
    body_q: wp.array[wp.transform],
    no_int: wp.array[int],
    no_S: wp.array[wp.spatial_vector],
    no_J: wp.array3d[float],
    # outputs
    tendon_length: wp.array[float],
):
    """Evaluate the listed tendons' lengths [m or rad] from a joint/body state (no Jacobian; ``no_*`` are unread)."""
    tendon = tendon_index[wp.tid()]
    ctx = TendonRowContext()
    ctx.accumulate = 0
    length, _rate = evaluate_tendon(
        ctx, tendon, tendon_type, tendon_joint_adr, tendon_joint_num, tendon_joint, tendon_coef,
        tendon_wrap_adr, tendon_wrap_num, tendon_wrap_type, tendon_wrap_shape, tendon_wrap_sidesite,
        tendon_wrap_prm, tendon_length_offset, joint_q_start, joint_qd_start, shape_body, shape_transform, shape_type, shape_scale,
        body_com, no_int, no_int, no_int, no_S, joint_q, body_q, no_S, joint_q, no_J,
    )  # fmt: skip
    tendon_length[tendon] = length


@wp.kernel
def eval_tendon_rates(
    tendon_index: wp.array[int],
    tendon_type: wp.array[int],
    tendon_joint_adr: wp.array[int],
    tendon_joint_num: wp.array[int],
    tendon_joint: wp.array[int],
    tendon_coef: wp.array[float],
    tendon_wrap_adr: wp.array[int],
    tendon_wrap_num: wp.array[int],
    tendon_wrap_type: wp.array[int],
    tendon_wrap_shape: wp.array[int],
    tendon_wrap_sidesite: wp.array[int],
    tendon_wrap_prm: wp.array[float],
    tendon_length_offset: wp.array[float],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    shape_body: wp.array[int],
    shape_transform: wp.array[wp.transform],
    shape_type: wp.array[int],
    shape_scale: wp.array[wp.vec3],
    body_com: wp.array[wp.vec3],
    body_world: wp.array[int],
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    no_int: wp.array[int],
    no_S: wp.array[wp.spatial_vector],
    no_J: wp.array3d[float],
    # outputs
    tendon_rate: wp.array[float],
):
    """Evaluate the listed tendons' rates ``dL/dt`` from the joint velocities and the body twists FK derived from them.

    Spatial spans read every end's point velocity from ``body_qd`` (no articulation matches ``art = -2``).
    """
    i = wp.tid()
    ctx = TendonRowContext()
    ctx.accumulate = 2
    ctx.art = -2
    _length, rate = evaluate_tendon(
        ctx, tendon_index[i], tendon_type, tendon_joint_adr, tendon_joint_num, tendon_joint, tendon_coef,
        tendon_wrap_adr, tendon_wrap_num, tendon_wrap_type, tendon_wrap_shape, tendon_wrap_sidesite,
        tendon_wrap_prm, tendon_length_offset, joint_q_start, joint_qd_start, shape_body, shape_transform, shape_type,
        shape_scale, body_com, body_world, no_int, no_int, no_S, joint_q, body_q, body_qd, joint_qd, no_J,
    )  # fmt: skip
    tendon_rate[i] = rate


@wp.func
def _gate_limit_flags(
    flags: int, length: float, speed: float, gap: float, one_side: int, speed_scale: float, dt: float, bounds: wp.vec2
) -> tuple[int, int]:
    """Return a tendon's row flags and row count for this step; see :func:`gate_tendon_limit_rows`."""
    reach = float(gap)
    if speed_scale > 0.0 and not wp.isinf(gap):
        reach += speed_scale * dt * wp.abs(speed)
    lo = bounds[0]
    hi = bounds[1]
    lower = length <= lo + reach
    upper = length >= hi - reach
    if lower and upper and one_side != 0:
        predicted = length + dt * speed
        if predicted - lo <= hi - predicted:
            upper = False
        else:
            lower = False
    out = flags & ~(TENDON_ROW_LIMIT_LOWER | TENDON_ROW_LIMIT_UPPER)
    rows = int(0)
    if lower:
        out = out | TENDON_ROW_LIMIT_LOWER
        rows += 1
    if upper:
        out = out | TENDON_ROW_LIMIT_UPPER
        rows += 1
    if (out & TENDON_ROW_FRICTION) != 0:
        rows += 1
    return out, rows


@wp.kernel
def gate_tendon_limit_rows(
    tendon_list: wp.array[int],
    tendon_art: wp.array[int],
    tendon_flags: wp.array[int],
    tendon_gap: wp.array[float],
    tendon_one_side: wp.array[int],
    speed_scale: float,
    dt: float,
    tendon_range: wp.array[wp.vec2],
    articulation_origin: wp.array[wp.vec3],
    tendon_type: wp.array[int],
    tendon_joint_adr: wp.array[int],
    tendon_joint_num: wp.array[int],
    tendon_joint: wp.array[int],
    tendon_coef: wp.array[float],
    tendon_wrap_adr: wp.array[int],
    tendon_wrap_num: wp.array[int],
    tendon_wrap_type: wp.array[int],
    tendon_wrap_shape: wp.array[int],
    tendon_wrap_sidesite: wp.array[int],
    tendon_wrap_prm: wp.array[float],
    tendon_length_offset: wp.array[float],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    shape_body: wp.array[int],
    shape_transform: wp.array[wp.transform],
    shape_type: wp.array[int],
    shape_scale: wp.array[wp.vec3],
    body_com: wp.array[wp.vec3],
    body_to_articulation: wp.array[int],
    body_to_joint: wp.array[int],
    joint_ancestor: wp.array[int],
    joint_S_s: wp.array[wp.spatial_vector],
    joint_q: wp.array[float],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    v_hat: wp.array[float],
    no_J: wp.array3d[float],
    # outputs
    step_flags: wp.array[int],
    step_rows: wp.array[int],
    tendon_length: wp.array[float],
):
    """Choose the limit rows of this step for the listed limited tendons (one thread per tendon).

    A bound gets its row when the length is within the tendon's gap of it, widened by
    ``speed_scale * dt * |dL/dt|`` with the rate taken at the unconstrained velocity ``v_hat``. A
    one-sided tendon (range wider than twice its gap, so at most one limit row is reserved) keeps
    only the bound nearer the predicted end-of-step length. The friction-loss row is kept as is. Writes the
    length [m or rad], which the row writer skips for a tendon left without rows.
    """
    k = tendon_list[wp.tid()]
    flags = tendon_flags[k]
    ctx = TendonRowContext()
    ctx.accumulate = 2
    ctx.art = tendon_art[k]
    ctx.origin = articulation_origin[ctx.art]
    length, speed = evaluate_tendon(
        ctx, k, tendon_type, tendon_joint_adr, tendon_joint_num, tendon_joint, tendon_coef,
        tendon_wrap_adr, tendon_wrap_num, tendon_wrap_type, tendon_wrap_shape, tendon_wrap_sidesite,
        tendon_wrap_prm, tendon_length_offset, joint_q_start, joint_qd_start, shape_body, shape_transform, shape_type, shape_scale,
        body_com, body_to_articulation, body_to_joint, joint_ancestor, joint_S_s, joint_q, body_q, body_qd,
        v_hat, no_J,
    )  # fmt: skip
    tendon_length[k] = length
    new_flags, rows = _gate_limit_flags(
        flags, length, speed, tendon_gap[k], tendon_one_side[k], speed_scale, dt, tendon_range[k]
    )
    step_flags[k] = new_flags
    step_rows[k] = rows


@wp.kernel
def gate_fixed_tendon_limit_rows(
    tendon_list: wp.array[int],
    tendon_flags: wp.array[int],
    tendon_gap: wp.array[float],
    tendon_one_side: wp.array[int],
    speed_scale: float,
    dt: float,
    tendon_range: wp.array[wp.vec2],
    tendon_joint_adr: wp.array[int],
    tendon_joint_num: wp.array[int],
    tendon_joint: wp.array[int],
    tendon_coef: wp.array[float],
    tendon_length_offset: wp.array[float],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_q: wp.array[float],
    v_hat: wp.array[float],
    # outputs
    step_flags: wp.array[int],
    step_rows: wp.array[int],
    tendon_length: wp.array[float],
):
    """:func:`gate_tendon_limit_rows` for fixed tendons: ``L = sum c (q + ref)`` and ``dL/dt = sum c v_hat``."""
    k = tendon_list[wp.tid()]
    length = tendon_length_offset[k]
    speed = float(0.0)
    adr = tendon_joint_adr[k]
    for e in range(adr, adr + tendon_joint_num[k]):
        joint = tendon_joint[e]
        coef = tendon_coef[e]
        length += coef * joint_q[joint_q_start[joint]]
        speed += coef * v_hat[joint_qd_start[joint]]
    tendon_length[k] = length
    flags, rows = _gate_limit_flags(
        tendon_flags[k], length, speed, tendon_gap[k], tendon_one_side[k], speed_scale, dt, tendon_range[k]
    )
    step_flags[k] = flags
    step_rows[k] = rows


@wp.kernel
def allocate_tendon_slots(
    tendon_rows: wp.array[int],
    tendon_world: wp.array[int],
    max_constraints: int,
    # outputs
    tendon_slot: wp.array[int],
    world_slot_counter: wp.array[int],
    first_rejected_slot: wp.array[int],
    dropped_rows: wp.array[int],
    row_slot_mode: int,
    element_row_cursor: wp.array[int],
):
    """Reserve consecutive dense rows per tendon; a tendon that does not fit is dropped whole and counted."""
    k = wp.tid()
    tendon_slot[k] = -1
    rows = tendon_rows[k]
    if rows == 0:
        return
    tendon_slot[k] = _reserve_bilateral_rows(
        tendon_world[k],
        rows,
        max_constraints,
        world_slot_counter,
        first_rejected_slot,
        dropped_rows,
        row_slot_mode,
        element_row_cursor,
        k,
    )


@wp.func
def _free_root_axis_jacobian(
    axis: int,
    dof: int,
    rel: wp.vec3,
    joint_S_s: wp.array[wp.spatial_vector],
) -> float:
    """Entry of a FREE root DOF in the world-axis ``axis`` component of the COM linear (0-2) or angular (3-5)
    velocity; ``rel`` is the COM relative to the articulation origin."""
    S = joint_S_s[dof]
    lin = wp.vec3(S[0], S[1], S[2])
    ang = wp.vec3(S[3], S[4], S[5])
    if axis < 3:
        return (lin + wp.cross(ang, rel))[axis]
    return ang[axis - 3]


@wp.kernel
def allocate_tendon_free_root_velocity_limit_slots(
    bodies: wp.array[int],
    arts: wp.array[int],
    art_to_world: wp.array[int],
    body_flags: wp.array[wp.int32],
    max_linear_velocity: wp.array[float],
    max_angular_velocity: wp.array[float],
    articulation_start: wp.array[int],
    joint_qd_start: wp.array[int],
    articulation_origin: wp.array[wp.vec3],
    body_com: wp.array[wp.vec3],
    joint_S_s: wp.array[wp.spatial_vector],
    body_q: wp.array[wp.transform],
    v_hat: wp.array[float],
    velocity_limit_activation_fraction: float,
    max_constraints: int,
    articulation_rows_active: wp.array[int],
    # outputs
    slots: wp.array[int],
    signs: wp.array[float],
    world_slot_counter: wp.array[int],
    first_rejected_slot: wp.array[int],
    dropped_rows: wp.array[int],
    row_slot_mode: int,
    element_row_cursor: wp.array[int],
):
    """Reserve a lower and an upper dense row per limited world axis of a tendon-carrying free body.

    The articulation-path counterpart of :func:`~.kernels.allocate_rigid_velocity_limit_slots`, with the same
    rules: kinematic and sleeping bodies and non-positive or nonfinite limits reserve nothing, and a positive
    ``velocity_limit_activation_fraction`` reserves an axis only when its predicted speed reaches that fraction of
    the limit. Entry ``12 i + 2 axis + side`` of ``slots`` is the row (or -1) and of ``signs`` its sign.
    """
    i = wp.tid()
    for r in range(12):
        slots[12 * i + r] = -1
        signs[12 * i + r] = 0.0
    body = bodies[i]
    art = arts[i]
    world = art_to_world[art]
    if world < 0 or articulation_rows_active[art] == 0 or (body_flags[body] & BodyFlags.KINEMATIC) != 0:
        return
    qd_start = joint_qd_start[articulation_start[art]]
    rel = wp.transform_point(body_q[body], body_com[body]) - articulation_origin[art]
    for axis in range(6):
        limit = max_linear_velocity[body]
        if axis >= 3:
            limit = max_angular_velocity[body]
        if limit <= 0.0 or not wp.isfinite(limit):
            continue
        if velocity_limit_activation_fraction > 0.0:
            speed = float(0.0)
            for k in range(6):
                speed += _free_root_axis_jacobian(axis, qd_start + k, rel, joint_S_s) * v_hat[qd_start + k]
            if wp.abs(speed) < velocity_limit_activation_fraction * limit:
                continue
        slot = _reserve_bilateral_rows(
            world,
            2,
            max_constraints,
            world_slot_counter,
            first_rejected_slot,
            dropped_rows,
            row_slot_mode,
            element_row_cursor,
            i,
        )
        if slot >= 0:
            slots[12 * i + 2 * axis] = slot
            signs[12 * i + 2 * axis] = 1.0
            slots[12 * i + 2 * axis + 1] = slot + 1
            signs[12 * i + 2 * axis + 1] = -1.0


@wp.kernel
def populate_tendon_free_root_velocity_limit_rows_for_size(
    members: wp.array[int],
    bodies: wp.array[int],
    arts: wp.array[int],
    art_group_idx: wp.array[int],
    art_to_world: wp.array[int],
    articulation_dof_start: wp.array[int],
    n_dofs: int,
    max_linear_velocity: wp.array[float],
    max_angular_velocity: wp.array[float],
    articulation_start: wp.array[int],
    joint_qd_start: wp.array[int],
    articulation_origin: wp.array[wp.vec3],
    body_com: wp.array[wp.vec3],
    joint_S_s: wp.array[wp.spatial_vector],
    body_q: wp.array[wp.transform],
    slots: wp.array[int],
    signs: wp.array[float],
    # outputs
    J_group: wp.array3d[float],
    world_row_type: wp.array2d[int],
    world_row_parent: wp.array2d[int],
    world_row_mu: wp.array2d[float],
    world_phi: wp.array2d[float],
    world_target_velocity: wp.array2d[float],
):
    """Write the rows :func:`allocate_tendon_free_root_velocity_limit_slots` reserved (one thread per body).

    Each row is ``sign * e_axis . v >= -limit`` on the body's world COM linear or angular velocity: a one-sided
    joint-limit row at zero gap whose target velocity is ``-limit``, so its response comes from ``H``, tendon
    terms included.
    """
    i = members[wp.tid()]
    body = bodies[i]
    art = arts[i]
    world = art_to_world[art]
    g = art_group_idx[art]
    dof_start = articulation_dof_start[art]
    qd_start = joint_qd_start[articulation_start[art]]
    rel = wp.transform_point(body_q[body], body_com[body]) - articulation_origin[art]
    for axis in range(6):
        limit = max_linear_velocity[body]
        if axis >= 3:
            limit = max_angular_velocity[body]
        for side in range(2):
            slot = slots[12 * i + 2 * axis + side]
            if slot < 0:
                continue
            sign = signs[12 * i + 2 * axis + side]
            for d in range(n_dofs):
                J_group[g, slot, d] = 0.0
            for k in range(6):
                J_group[g, slot, qd_start + k - dof_start] = sign * _free_root_axis_jacobian(
                    axis, qd_start + k, rel, joint_S_s
                )
            _write_tendon_row(
                world, slot, PGS_CONSTRAINT_TYPE_JOINT_LIMIT, 0.0, 0.0, -limit,
                world_row_type, world_row_parent, world_row_mu, world_phi, world_target_velocity,
            )  # fmt: skip


@wp.func
def _write_tendon_row(
    world: int,
    slot: int,
    row_type: int,
    mu: float,
    phi: float,
    target: float,
    world_row_type: wp.array2d[int],
    world_row_parent: wp.array2d[int],
    world_row_mu: wp.array2d[float],
    world_phi: wp.array2d[float],
    world_target_velocity: wp.array2d[float],
):
    world_row_type[world, slot] = row_type
    world_row_parent[world, slot] = -1
    world_row_mu[world, slot] = mu
    world_phi[world, slot] = phi
    world_target_velocity[world, slot] = target


@wp.func
def _copy_row(J_group: wp.array3d[float], group_idx: int, src: int, dst: int, n_dofs: int, scale: float):
    for d in range(n_dofs):
        J_group[group_idx, dst, d] = scale * J_group[group_idx, src, d]


_vec6 = wp.types.vector(length=6, dtype=wp.float32)
_vec10 = wp.types.vector(length=10, dtype=wp.float32)
ACTUATOR_CTRL_LIMITED = wp.constant(1)
ACTUATOR_FORCE_LIMITED = wp.constant(2)
_GAIN_AFFINE = wp.constant(int(_ActuatorGainType.AFFINE))
_BIAS_AFFINE = wp.constant(int(_ActuatorBiasType.AFFINE))


@wp.struct
class TendonActuators:
    """Device tables for the actuators driving tendons (``mujoco:actuator_*`` with a TENDON transmission)."""

    start: wp.array[int]
    """Per tendon, the first index into ``actuator``; ``start[k + 1]`` ends the range."""
    actuator: wp.array[int]
    flags: wp.array[int]
    gear: wp.array[_vec6]
    gainprm: wp.array[_vec10]
    biasprm: wp.array[_vec10]
    gaintype: wp.array[int]
    biastype: wp.array[int]
    ctrlrange: wp.array[wp.vec2]
    forcerange: wp.array[wp.vec2]
    ctrl: wp.array[float]
    tendon_force_limited: wp.array[int]
    """Per tendon, nonzero when ``actuatorfrcrange`` caps the summed force of its actuators."""
    tendon_force_range: wp.array[wp.vec2]


@wp.kernel
def populate_tendon_rows_for_size(
    tendon_list: wp.array[int],
    tendon_art: wp.array[int],
    tendon_slot: wp.array[int],
    tendon_flags: wp.array[int],
    art_group_idx: wp.array[int],
    art_to_world: wp.array[int],
    articulation_dof_start: wp.array[int],
    articulation_origin: wp.array[wp.vec3],
    n_dofs: int,
    tendon_type: wp.array[int],
    tendon_joint_adr: wp.array[int],
    tendon_joint_num: wp.array[int],
    tendon_joint: wp.array[int],
    tendon_coef: wp.array[float],
    tendon_wrap_adr: wp.array[int],
    tendon_wrap_num: wp.array[int],
    tendon_wrap_type: wp.array[int],
    tendon_wrap_shape: wp.array[int],
    tendon_wrap_sidesite: wp.array[int],
    tendon_wrap_prm: wp.array[float],
    tendon_length_offset: wp.array[float],
    tendon_range: wp.array[wp.vec2],
    tendon_frictionloss: wp.array[float],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    shape_body: wp.array[int],
    shape_transform: wp.array[wp.transform],
    shape_type: wp.array[int],
    shape_scale: wp.array[wp.vec3],
    body_com: wp.array[wp.vec3],
    body_to_articulation: wp.array[int],
    body_to_joint: wp.array[int],
    joint_ancestor: wp.array[int],
    joint_S_s: wp.array[wp.spatial_vector],
    joint_q: wp.array[float],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    dt: float,
    # outputs
    J_group: wp.array3d[float],
    world_row_type: wp.array2d[int],
    world_row_parent: wp.array2d[int],
    world_row_mu: wp.array2d[float],
    world_phi: wp.array2d[float],
    world_target_velocity: wp.array2d[float],
    tendon_length: wp.array[float],
):
    """Write the limit and friction-loss rows of one size group's tendons (one thread per tendon).

    The Jacobian ``J = dL/dq`` is accumulated into the tendon's first slot and copied, with each row's sign,
    into the others. Rows come in the order lower limit, upper limit, friction loss. Limit rows bias like
    joint limits (Baumgarte on violation, speculative otherwise); the friction row is boxed to ``[-f dt, f dt]``.
    ``rate`` is the prescribed (non-DOF) part of ``J v`` and enters each row's target.
    """
    i = wp.tid()
    k = tendon_list[i]
    base = tendon_slot[k]
    ctx = TendonRowContext()
    if base < 0:
        if tendon_flags[k] != 0:
            # The rows were requested but dropped for capacity: still report the length of this step.
            ctx.accumulate = 0
            length, _rate = evaluate_tendon(
                ctx, k, tendon_type, tendon_joint_adr, tendon_joint_num, tendon_joint, tendon_coef,
                tendon_wrap_adr, tendon_wrap_num, tendon_wrap_type, tendon_wrap_shape, tendon_wrap_sidesite,
                tendon_wrap_prm, tendon_length_offset, joint_q_start, joint_qd_start, shape_body, shape_transform, shape_type, shape_scale,
                body_com, body_to_articulation, body_to_joint, joint_ancestor, joint_S_s, joint_q, body_q, body_qd,
                joint_q, J_group,
            )  # fmt: skip
            tendon_length[k] = length
        return
    art = tendon_art[k]
    world = art_to_world[art]
    ctx.accumulate = 1
    ctx.art = art
    ctx.group_idx = art_group_idx[art]
    ctx.slot = base
    ctx.dof_start = articulation_dof_start[art]
    ctx.origin = articulation_origin[art]
    for d in range(n_dofs):
        J_group[ctx.group_idx, base, d] = 0.0
    length, rate = evaluate_tendon(
        ctx, k, tendon_type, tendon_joint_adr, tendon_joint_num, tendon_joint, tendon_coef,
        tendon_wrap_adr, tendon_wrap_num, tendon_wrap_type, tendon_wrap_shape, tendon_wrap_sidesite,
        tendon_wrap_prm, tendon_length_offset, joint_q_start, joint_qd_start, shape_body, shape_transform, shape_type, shape_scale,
        body_com, body_to_articulation, body_to_joint, joint_ancestor, joint_S_s, joint_q, body_q, body_qd,
        joint_q, J_group,
    )  # fmt: skip
    tendon_length[k] = length

    g = ctx.group_idx
    flags = tendon_flags[k]
    slot = base
    # The base row holds +J. A lower limit keeps it; every other row is a signed copy. When the gate leaves only
    # the upper limit, that row negates the base slot in place, and later copies undo the sign.
    base_sign = float(1.0)
    if (flags & TENDON_ROW_LIMIT_LOWER) != 0:
        lo = tendon_range[k][0]
        _write_tendon_row(
            world, slot, PGS_CONSTRAINT_TYPE_JOINT_LIMIT, 0.0, length - lo, -rate,
            world_row_type, world_row_parent, world_row_mu, world_phi, world_target_velocity,
        )  # fmt: skip
        slot += 1
    if (flags & TENDON_ROW_LIMIT_UPPER) != 0:
        hi = tendon_range[k][1]
        _copy_row(J_group, g, base, slot, n_dofs, -1.0)
        if slot == base:
            base_sign = -1.0
        _write_tendon_row(
            world, slot, PGS_CONSTRAINT_TYPE_JOINT_LIMIT, 0.0, hi - length, rate,
            world_row_type, world_row_parent, world_row_mu, world_phi, world_target_velocity,
        )  # fmt: skip
        slot += 1
    if (flags & TENDON_ROW_FRICTION) != 0:
        if slot != base:
            _copy_row(J_group, g, base, slot, n_dofs, base_sign)
        bound = wp.max(tendon_frictionloss[k], 0.0) * dt
        _write_tendon_row(
            world, slot, PGS_CONSTRAINT_TYPE_JOINT_FRICTION, bound, 0.0, -rate,
            world_row_type, world_row_parent, world_row_mu, world_phi, world_target_velocity,
        )  # fmt: skip


@wp.func
def _actuator_affine(actuators: TendonActuators, act: int, x: float, dx: float) -> wp.vec3:
    """Unclamped force of an affine tendon actuator at coordinate ``x`` and rate ``dx``, and its stiffness and
    damping gains ``(force, k, b)``: the ``-d force/dx`` and ``-d force/d(dx)`` that enter the mass matrix."""
    u = actuators.ctrl[act]
    if (actuators.flags[act] & ACTUATOR_CTRL_LIMITED) != 0:
        u = wp.clamp(u, actuators.ctrlrange[act][0], actuators.ctrlrange[act][1])
    gp = actuators.gainprm[act]
    c0 = gp[0] * u
    c1 = float(0.0)
    c2 = float(0.0)
    if actuators.gaintype[act] == _GAIN_AFFINE:
        c1 += gp[1] * u
        c2 += gp[2] * u
    if actuators.biastype[act] == _BIAS_AFFINE:
        bp = actuators.biasprm[act]
        c0 += bp[0]
        c1 += bp[1]
        c2 += bp[2]
    return wp.vec3(c0 + c1 * x + c2 * dx, wp.max(-c1, 0.0), wp.max(-c2, 0.0))


@wp.func
def _cap_scale(total: float, cap: wp.vec2) -> float:
    """Scale bringing a tendon's summed actuator force ``total`` into ``cap`` (1 inside it)."""
    if total < cap[0] and total != 0.0:
        return cap[0] / total
    if total > cap[1] and total != 0.0:
        return cap[1] / total
    return 1.0


@wp.kernel
def invert_tendon_mass_factor_for_size(
    group_to_art: wp.array[int],
    mass_update_mask: wp.array[int],
    dense_response_art: wp.array[int],
    L_group: wp.array3d[float],
    n_dofs: int,
    Hinv_group: wp.array3d[float],
):
    """Form ``H^-1`` from the refreshed Cholesky factor, one thread per column.

    The propagation response of articulations with tendon mass terms applies it in place of the tree pass.
    """
    idx, c = wp.tid()
    art = group_to_art[idx]
    if mass_update_mask[art] == 0 or dense_response_art[art] == 0:
        return
    for i in range(n_dofs):
        val = float(0.0)
        if i == c:
            val = 1.0
        for k in range(i):
            val -= L_group[idx, i, k] * Hinv_group[idx, k, c]
        Hinv_group[idx, i, c] = val / L_group[idx, i, i]
    for i_rev in range(n_dofs):
        i = n_dofs - 1 - i_rev
        val = Hinv_group[idx, i, c]
        for k in range(i + 1, n_dofs):
            val -= L_group[idx, k, i] * Hinv_group[idx, k, c]
        Hinv_group[idx, i, c] = val / L_group[idx, i, i]


@wp.kernel
def project_tendon_link_impulses_for_size(
    group_to_art: wp.array[int],
    dense_response_art: wp.array[int],
    articulation_active: wp.array[int],
    articulation_start: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_qd_start: wp.array[int],
    body_to_joint: wp.array[int],
    joint_S_flat: wp.array2d[float],
    body_com_rel: wp.array2d[float],
    joint_impulse: wp.array[float],
    body_impulses: wp.array2d[float],
):
    """Project an articulation's accumulated link impulses to joint space, ``tau = X^T p``, and clear them."""
    art = group_to_art[wp.tid()]
    if dense_response_art[art] == 0:
        return
    joint_start = articulation_start[art]
    joint_end = articulation_start[art + 1]
    for g in range(joint_qd_start[joint_start], joint_qd_start[joint_end]):
        joint_impulse[g] = 0.0
    if articulation_active.shape[0] > 0:
        if articulation_active[art] == 0:
            return
    for joint in range(joint_start, joint_end):
        b = joint_child[joint]
        force = wp.vec3(body_impulses[b, 0], body_impulses[b, 1], body_impulses[b, 2])
        torque = wp.vec3(body_impulses[b, 3], body_impulses[b, 4], body_impulses[b, 5])
        if wp.length_sq(force) == 0.0 and wp.length_sq(torque) == 0.0:
            continue
        for r in range(6):
            body_impulses[b, r] = 0.0
        # Each joint on the link's root path sees the wrench about its own child's center of mass.
        walk = joint
        for _depth in range(joint_end - joint_start):
            if walk < 0:
                break
            c = joint_child[walk]
            offset = wp.vec3(
                body_com_rel[b, 0] - body_com_rel[c, 0],
                body_com_rel[b, 1] - body_com_rel[c, 1],
                body_com_rel[b, 2] - body_com_rel[c, 2],
            )
            moment = torque + wp.cross(offset, force)
            for g in range(joint_qd_start[walk], joint_qd_start[walk + 1]):
                tau = float(0.0)
                for r in range(3):
                    tau += joint_S_flat[g, r] * force[r] + joint_S_flat[g, 3 + r] * moment[r]
                joint_impulse[g] = joint_impulse[g] + tau
            parent = joint_parent[walk]
            walk = int(-1)
            if parent >= 0:
                walk = body_to_joint[parent]


@wp.kernel
def apply_tendon_mass_inverse_for_size(
    group_to_art: wp.array[int],
    dense_response_art: wp.array[int],
    articulation_dof_start: wp.array[int],
    Hinv_group: wp.array3d[float],
    n_dofs: int,
    joint_impulse: wp.array[float],
    v_out: wp.array[float],
):
    """Add ``H^-1 tau`` of the projected link impulses to the joint velocities, one thread per DOF."""
    idx, i = wp.tid()
    art = group_to_art[idx]
    if dense_response_art[art] == 0:
        return
    dof_start = articulation_dof_start[art]
    delta = float(0.0)
    for k in range(n_dofs):
        delta += Hinv_group[idx, i, k] * joint_impulse[dof_start + k]
    v_out[dof_start + i] = v_out[dof_start + i] + delta


@wp.kernel
def compute_tendon_link_response_for_size(
    group_to_art: wp.array[int],
    dense_response_art: wp.array[int],
    articulation_start: wp.array[int],
    articulation_dof_start: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_qd_start: wp.array[int],
    body_to_joint: wp.array[int],
    joint_S_flat: wp.array2d[float],
    body_com_rel: wp.array2d[float],
    body_has_rows: wp.array[int],
    L_group: wp.array3d[float],
    n_dofs: int,
    max_joints: int,
    Z: wp.array3d[float],
    body_response: wp.array3d[float],
):
    """Self-response ``X_b H^-1 X_b^T`` of each row-bearing link, with ``H`` holding the tendon mass terms.

    ``X_b`` is the link's center-of-mass Jacobian; one thread per articulation and link.
    """
    idx, local = wp.tid()
    art = group_to_art[idx]
    joint_start = articulation_start[art]
    joint_count = articulation_start[art + 1] - joint_start
    if dense_response_art[art] == 0 or local >= joint_count:
        return
    b = joint_child[joint_start + local]
    if body_has_rows[b] == 0:
        return
    dof_start = articulation_dof_start[art]
    z = idx * max_joints + local
    for i in range(n_dofs):
        for r in range(6):
            Z[z, i, r] = 0.0
    walk = joint_start + local
    for _depth in range(joint_count):
        if walk < 0:
            break
        c = joint_child[walk]
        offset = wp.vec3(
            body_com_rel[b, 0] - body_com_rel[c, 0],
            body_com_rel[b, 1] - body_com_rel[c, 1],
            body_com_rel[b, 2] - body_com_rel[c, 2],
        )
        for g in range(joint_qd_start[walk], joint_qd_start[walk + 1]):
            ang = wp.vec3(joint_S_flat[g, 3], joint_S_flat[g, 4], joint_S_flat[g, 5])
            lin = wp.vec3(joint_S_flat[g, 0], joint_S_flat[g, 1], joint_S_flat[g, 2]) + wp.cross(ang, offset)
            i = g - dof_start
            for r in range(3):
                Z[z, i, r] = lin[r]
                Z[z, i, 3 + r] = ang[r]
        parent = joint_parent[walk]
        walk = int(-1)
        if parent >= 0:
            walk = body_to_joint[parent]
    # Z <- L^-1 X^T; the response is Z^T Z.
    for r in range(6):
        for i in range(n_dofs):
            val = Z[z, i, r]
            for k in range(i):
                val -= L_group[idx, i, k] * Z[z, k, r]
            Z[z, i, r] = val / L_group[idx, i, i]
    for r in range(6):
        for c2 in range(6):
            acc = float(0.0)
            for i in range(n_dofs):
                acc += Z[z, i, r] * Z[z, i, c2]
            body_response[b, r, c2] = acc


@wp.kernel
def apply_tendon_mass_terms_for_size(
    tendon_list: wp.array[int],
    tendon_art: wp.array[int],
    tendon_armature: wp.array[float],
    tendon_stiffness: wp.array[float],
    tendon_damping: wp.array[float],
    tendon_spring_length: wp.array[wp.vec2],
    actuators: TendonActuators,
    art_group_idx: wp.array[int],
    articulation_dof_start: wp.array[int],
    articulation_origin: wp.array[wp.vec3],
    mass_update_mask: wp.array[int],
    n_dofs: int,
    tendon_type: wp.array[int],
    tendon_joint_adr: wp.array[int],
    tendon_joint_num: wp.array[int],
    tendon_joint: wp.array[int],
    tendon_coef: wp.array[float],
    tendon_wrap_adr: wp.array[int],
    tendon_wrap_num: wp.array[int],
    tendon_wrap_type: wp.array[int],
    tendon_wrap_shape: wp.array[int],
    tendon_wrap_sidesite: wp.array[int],
    tendon_wrap_prm: wp.array[float],
    tendon_length_offset: wp.array[float],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    shape_body: wp.array[int],
    shape_transform: wp.array[wp.transform],
    shape_type: wp.array[int],
    shape_scale: wp.array[wp.vec3],
    body_com: wp.array[wp.vec3],
    body_to_articulation: wp.array[int],
    body_to_joint: wp.array[int],
    joint_ancestor: wp.array[int],
    joint_S_s: wp.array[wp.spatial_vector],
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    dt: float,
    implicit_spring: int,
    scratch_index: wp.array[int],
    ordered: int,
    # in/out
    J_scratch: wp.array3d[float],
    J_prev: wp.array2d[float],
    J_prev_dt: wp.array[float],
    H_group: wp.array3d[float],
    joint_tau: wp.array[float],
    tendon_length: wp.array[float],
    tendon_force: wp.array2d[float],
    actuator_force: wp.array[float],
    mass_term: wp.array[wp.vec2],
):
    """Fold a tendon's armature, spring-damper and actuators into the mass matrix and the joint forces.

    This is the joint-style treatment (Steel's augmented drives and implicit passive joints) carried along
    the tendon Jacobian ``J``: every term adds ``K J^T J`` to the rebuilt mass matrix and ``J^T f`` to the
    joint forces, so the factorization solves the implicit step and no PGS row is needed.

    - Armature ``a``: ``K += a`` and ``f -= a dJ/dt qd`` (backward difference of ``J qd``, zero on the first
      step), as MuJoCo's tendon armature.
    - Spring-damper: ``f = -k (L - L_s) - b dL/dt`` (dead band ``[L_lo, L_hi]``); the damping is implicit
      (``K += b dt``) and, with ``implicit_spring``, the stiffness too (``K += k dt^2``, ``f -= k dt dL/dt``),
      as Steel's passive joint modes. Inside a dead band the spring is slack and adds no implicit stiffness.
    - Actuators on ``x = gear L``: the affine force ``f = c0 + c1 x + c2 dx/dt`` with its restoring part
      implicit like a joint drive (``K += gear^2 (k dt^2 + b dt)``, ``f -= k dt dx/dt``, ``k = max(-c1, 0)``,
      ``b = max(-c2, 0)``), the explicit force clamped to the force range as a drive's effort limit. A tendon's
      ``actuatorfrcrange`` scales its actuators' forces so their sum stays in range, as MuJoCo.

    The mass term is added only where CRBA rebuilt ``H`` this step; the forces every step.

    The tendons of an articulation add into the same entries of ``H`` and of the joint forces, so the sums
    depend on the order in which their threads arrive. With ``ordered`` the kernel stores ``(K, f)`` in
    ``mass_term`` instead, and :func:`accumulate_tendon_mass_terms_for_size` adds them in a fixed order.
    """
    i = wp.tid()
    k = tendon_list[i]
    art = tendon_art[k]
    ctx = TendonRowContext()
    ctx.accumulate = 1
    ctx.art = art
    # Row of this tendon in the spatial-only Jacobian scratch (-1 for fixed tendons, which never read it).
    s = scratch_index[k]
    ctx.group_idx = s
    ctx.slot = 0
    ctx.dof_start = articulation_dof_start[art]
    ctx.origin = articulation_origin[art]
    armature = tendon_armature[k]
    # A fixed tendon's Jacobian is its constant coefficient list: use it sparsely, without the dense scratch
    # row, and its armature has no dJ/dt term.
    fixed = tendon_type[k] == TENDON_TYPE_FIXED
    j_adr = tendon_joint_adr[k]
    j_end = j_adr + tendon_joint_num[k]
    length = float(0.0)
    rate = float(0.0)
    jqd = float(0.0)
    jqd_prev = float(0.0)
    if fixed:
        length = tendon_length_offset[k]
        for e in range(j_adr, j_end):
            joint = tendon_joint[e]
            coef = tendon_coef[e]
            length += coef * joint_q[joint_q_start[joint]]
            jqd += coef * joint_qd[joint_qd_start[joint]]
    else:
        for d in range(n_dofs):
            J_scratch[s, 0, d] = 0.0
        length, rate = evaluate_tendon(
            ctx, k, tendon_type, tendon_joint_adr, tendon_joint_num, tendon_joint, tendon_coef,
            tendon_wrap_adr, tendon_wrap_num, tendon_wrap_type, tendon_wrap_shape, tendon_wrap_sidesite,
            tendon_wrap_prm, tendon_length_offset, joint_q_start, joint_qd_start, shape_body, shape_transform, shape_type, shape_scale,
            body_com, body_to_articulation, body_to_joint, joint_ancestor, joint_S_s, joint_q, body_q, body_qd,
            joint_q, J_scratch,
        )  # fmt: skip
        for d in range(n_dofs):
            jd = J_scratch[s, 0, d]
            if jd != 0.0:
                jqd += jd * joint_qd[ctx.dof_start + d]
        if armature != 0.0 and J_prev_dt[k] > 0.0:
            for d in range(n_dofs):
                jqd_prev += J_prev[s, d] * joint_qd[ctx.dof_start + d]
    tendon_length[k] = length
    velocity = jqd + rate

    K = armature
    force = float(0.0)
    if not fixed and armature != 0.0 and J_prev_dt[k] > 0.0:
        # J_prev was taken one step ago, so the difference spans that step's dt.
        force -= armature * (jqd - jqd_prev) / J_prev_dt[k]

    stiffness = wp.max(tendon_stiffness[k], 0.0)
    damping = wp.max(tendon_damping[k], 0.0)
    if stiffness > 0.0 or damping > 0.0:
        band = tendon_spring_length[k]
        stretch = float(0.0)
        if length < band[0]:
            stretch = length - band[0]
        elif length > band[1]:
            stretch = length - band[1]
        spring = -stiffness * stretch - damping * velocity
        K += damping * dt
        # Inside a dead band [L_lo, L_hi] with L_lo < L_hi the spring is slack, so it adds no implicit stiffness.
        slack = band[0] < band[1] and length >= band[0] and length <= band[1]
        if implicit_spring != 0 and not slack:
            K += stiffness * dt * dt
            spring -= stiffness * dt * velocity
        tendon_force[k, 1] = spring
        force += spring

    # MuJoCo's actuator_force is c0 + c1 x + c2 dx/dt, scaled so the tendon's summed force stays in its
    # actuatorfrcrange and then clamped to the actuator's own force range, in that order (mj_fwdActuation). The
    # applied drive also carries the implicit gain's -k dt dx/dt and is limited the same way, as a joint drive's
    # effort limit.
    a_start = actuators.start[k]
    a_end = actuators.start[k + 1]
    total = float(0.0)
    total_drive = float(0.0)
    for e in range(a_start, a_end):
        act = actuators.actuator[e]
        gear = actuators.gear[act][0]
        dx = gear * velocity
        affine = _actuator_affine(actuators, act, gear * length, dx)
        total += affine[0]
        total_drive += affine[0] - affine[1] * dt * dx
        K += gear * gear * (affine[1] * dt * dt + affine[2] * dt)
    scale = float(1.0)
    scale_drive = float(1.0)
    if a_end > a_start and actuators.tendon_force_limited[k] != 0:
        cap = actuators.tendon_force_range[k]
        scale = _cap_scale(total, cap)
        scale_drive = _cap_scale(total_drive, cap)
    for e in range(a_start, a_end):
        act = actuators.actuator[e]
        gear = actuators.gear[act][0]
        dx = gear * velocity
        affine = _actuator_affine(actuators, act, gear * length, dx)
        actuator = scale * affine[0]
        drive = scale_drive * (affine[0] - affine[1] * dt * dx)
        if (actuators.flags[act] & ACTUATOR_FORCE_LIMITED) != 0:
            actuator = wp.clamp(actuator, actuators.forcerange[act][0], actuators.forcerange[act][1])
            drive = wp.clamp(drive, actuators.forcerange[act][0], actuators.forcerange[act][1])
        actuator_force[act] = actuator
        force += gear * drive

    # Only armature reads the previous Jacobian; without it, restart the backward difference cold.
    if not fixed:
        if armature != 0.0:
            for d in range(n_dofs):
                J_prev[s, d] = J_scratch[s, 0, d]
            J_prev_dt[k] = dt
        else:
            J_prev_dt[k] = 0.0
    if ordered != 0:
        mass_term[k] = wp.vec2(K, force)
        return

    # Every world's tendons add into the same H and joint forces, so the atomic adds contend: skip the zero
    # entries of J (a fixed tendon spans a few DOFs) rather than add zeros.
    g = art_group_idx[art]
    if fixed:
        if K != 0.0 and mass_update_mask[art] != 0:
            for e in range(j_adr, j_end):
                r = joint_qd_start[tendon_joint[e]] - ctx.dof_start
                jr = K * tendon_coef[e]
                for f in range(j_adr, j_end):
                    H_group[g, r, joint_qd_start[tendon_joint[f]] - ctx.dof_start] += jr * tendon_coef[f]
        if force != 0.0:
            for e in range(j_adr, j_end):
                joint_tau[joint_qd_start[tendon_joint[e]]] += tendon_coef[e] * force
        return
    if K != 0.0 and mass_update_mask[art] != 0:
        for r in range(n_dofs):
            jr = J_scratch[s, 0, r]
            if jr != 0.0:
                jr *= K
                for c in range(n_dofs):
                    jc = J_scratch[s, 0, c]
                    if jc != 0.0:
                        H_group[g, r, c] += jr * jc
    if force != 0.0:
        for d in range(n_dofs):
            jd = J_scratch[s, 0, d]
            if jd != 0.0:
                joint_tau[ctx.dof_start + d] += jd * force


@wp.kernel
def accumulate_tendon_mass_terms_for_size(
    art_list: wp.array[int],
    row_entry_start: wp.array[int],
    row_entry_tendon: wp.array[int],
    row_entry: wp.array[int],
    art_spatial_start: wp.array[int],
    art_spatial: wp.array[int],
    mass_term: wp.array[wp.vec2],
    art_group_idx: wp.array[int],
    articulation_dof_start: wp.array[int],
    mass_update_mask: wp.array[int],
    n_dofs: int,
    tendon_joint_adr: wp.array[int],
    tendon_joint_num: wp.array[int],
    tendon_joint: wp.array[int],
    tendon_coef: wp.array[float],
    joint_qd_start: wp.array[int],
    scratch_index: wp.array[int],
    J_scratch: wp.array3d[float],
    # in/out
    H_group: wp.array3d[float],
    joint_tau: wp.array[float],
):
    """Add the ``(K, f)`` terms of an articulation's tendons to one row of ``H`` and one joint force, in a fixed order.

    One thread owns row ``r`` of one articulation, so every sum has a fixed order: the
    ``deterministic=RUN_TO_RUN`` form of the accumulation in :func:`apply_tendon_mass_terms_for_size`, which
    leaves the terms in ``mass_term``. ``row_entry`` lists the fixed-tendon coefficients on that DOF by tendon
    index; the articulation's spatial tendons follow, also by index, with their dense Jacobian rows.
    """
    a, r = wp.tid()
    art = art_list[a]
    g = art_group_idx[art]
    dof_start = articulation_dof_start[art]
    update_mass = mass_update_mask[art] != 0
    tau = float(0.0)
    row = a * n_dofs + r
    for i in range(row_entry_start[row], row_entry_start[row + 1]):
        k = row_entry_tendon[i]
        K = mass_term[k][0]
        coef = tendon_coef[row_entry[i]]
        tau += coef * mass_term[k][1]
        if K != 0.0 and update_mass:
            jr = K * coef
            j_adr = tendon_joint_adr[k]
            for f in range(j_adr, j_adr + tendon_joint_num[k]):
                H_group[g, r, joint_qd_start[tendon_joint[f]] - dof_start] += jr * tendon_coef[f]
    for i in range(art_spatial_start[a], art_spatial_start[a + 1]):
        k = art_spatial[i]
        s = scratch_index[k]
        jr = J_scratch[s, 0, r]
        if jr != 0.0:
            K = mass_term[k][0]
            tau += jr * mass_term[k][1]
            if K != 0.0 and update_mass:
                jr *= K
                for c in range(n_dofs):
                    jc = J_scratch[s, 0, c]
                    if jc != 0.0:
                        H_group[g, r, c] += jr * jc
    if tau != 0.0:
        joint_tau[dof_start + r] += tau


@wp.kernel
def clear_tendon_armature_history(
    world_mask: wp.array[wp.bool],
    world_count: int,
    tendon_art: wp.array[int],
    articulation_world: wp.array[int],
    # outputs
    J_prev_dt: wp.array[float],
):
    """Restart the armature ``dJ/dt`` backward difference of the tendons in the worlds ``world_mask`` selects."""
    k = wp.tid()
    art = tendon_art[k]
    if art >= 0 and reset_world_selected(articulation_world[art], world_mask, world_count):
        J_prev_dt[k] = 0.0


@wp.kernel
def gather_tendon_forces(
    tendon_slot: wp.array[int],
    tendon_world: wp.array[int],
    tendon_flags: wp.array[int],
    world_impulses: wp.array2d[float],
    inv_dt: float,
    # outputs
    tendon_force: wp.array2d[float],
):
    """Split each tendon's solved impulses into limit, spring, and friction forces [N or N·m].

    Every column is the force along the tendon length (positive lengthens it); the limit column is the
    lower minus the upper limit row's push. The spring column is written by
    :func:`apply_tendon_mass_terms_for_size`, which applies the spring-damper.
    """
    k = wp.tid()
    tendon_force[k, 0] = 0.0
    tendon_force[k, 2] = 0.0
    slot = tendon_slot[k]
    if slot < 0:
        return
    world = tendon_world[k]
    flags = tendon_flags[k]
    limit = float(0.0)
    if (flags & TENDON_ROW_LIMIT_LOWER) != 0:
        limit += world_impulses[world, slot] * inv_dt
        slot += 1
    if (flags & TENDON_ROW_LIMIT_UPPER) != 0:
        limit -= world_impulses[world, slot] * inv_dt
        slot += 1
    tendon_force[k, 0] = limit
    if (flags & TENDON_ROW_FRICTION) != 0:
        tendon_force[k, 2] = world_impulses[world, slot] * inv_dt


def _ranges(adr: np.ndarray, num: np.ndarray, items: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The entries ``adr[i] .. adr[i] + num[i] - 1`` of each of ``items``, as (owner item, entry) pairs."""
    if items.size == 0:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty
    count = num[items].astype(np.int64)
    owner = np.repeat(items.astype(np.int64), count)
    first = np.repeat(adr[items].astype(np.int64) - (np.cumsum(count) - count), count)
    return owner, first + np.arange(owner.size, dtype=np.int64)


def model_declares_tendons(model) -> bool:
    """Return whether the model declares any ``mujoco:tendon_*`` tendon, enforced or not."""
    tendon_type = getattr(getattr(model, "mujoco", None), "tendon_type", None)
    return tendon_type is not None and tendon_type.shape[0] > 0


def spatial_tendon_body_mask(model, body_articulation: np.ndarray, articulation_dof_count: np.ndarray) -> np.ndarray:
    """Mark the moving bodies of the spatial tendons Steel enforces.

    A tendon is enforced when its moving bodies (dynamic, in an articulation with DOFs) all belong to one
    articulation and its pulley divisors are positive, as :meth:`TendonPlan.build` requires; the bodies of a
    tendon Steel ignores stay unmarked. The test reads the route only, not the tendon's values, so a term
    switched on later by a notification finds its bodies marked.
    """
    mask = np.zeros(model.body_count, dtype=bool)
    mujoco = getattr(model, "mujoco", None)
    wrap_shape = getattr(mujoco, "tendon_wrap_shape", None) if mujoco is not None else None
    tendon_type = getattr(mujoco, "tendon_type", None) if mujoco is not None else None
    if wrap_shape is None or wrap_shape.shape[0] == 0 or tendon_type is None or tendon_type.shape[0] == 0:
        return mask
    n = int(tendon_type.shape[0])
    spatial = np.flatnonzero(tendon_type.numpy() != int(TENDON_TYPE_FIXED))
    owner, entry = _ranges(mujoco.tendon_wrap_adr.numpy(), mujoco.tendon_wrap_num.numpy(), spatial)
    wrap_type = mujoco.tendon_wrap_type.numpy()[entry]
    shapes = wrap_shape.numpy()[entry]
    pulley = wrap_type == int(TENDON_WRAP_PULLEY)
    bad_divisor = np.zeros(n, dtype=bool)
    bad_divisor[owner[pulley & (mujoco.tendon_wrap_prm.numpy()[entry] <= 0.0)]] = True
    body = np.where(pulley | (shapes < 0), -1, model.shape_body.numpy()[np.maximum(shapes, 0)])
    art = np.where(body >= 0, body_articulation[np.maximum(body, 0)], -1)
    kinematic = (model.body_flags.numpy() & int(BodyFlags.KINEMATIC)) != 0
    moving = (art >= 0) & ~kinematic[np.maximum(body, 0)] & (articulation_dof_count[np.maximum(art, 0)] > 0)
    lowest = np.full(n, np.iinfo(np.int64).max, dtype=np.int64)
    highest = np.full(n, np.iinfo(np.int64).min, dtype=np.int64)
    np.minimum.at(lowest, owner[moving], art[moving])
    np.maximum.at(highest, owner[moving], art[moving])
    enforced = (lowest == highest) & ~bad_divisor
    mark = moving & enforced[owner]
    mask[body[mark]] = True
    return mask


class TendonPlan:
    """Static per-tendon tables for the tendon row family (host validation, device lookup arrays)."""

    def __init__(self):
        self.count = 0
        self.actuator_count = 0
        self.length = None
        self.length_index = None
        self.sizes: dict[int, wp.array] = {}
        self.mass_sizes: dict[int, wp.array] = {}
        self.has_rows = False
        self.has_friction_rows = False
        self.gated = False
        self.gate_fixed_index = None
        self.gate_spatial_index = None
        self.biasprm = None
        self.mass_order: dict[int, tuple] = {}
        self.mass_term = None
        self.auto_spring = False
        self.first_auto_spring_label = None

    @classmethod
    def build(
        cls,
        model,
        *,
        body_to_articulation: np.ndarray | None,
        art_to_world: np.ndarray | None,
        response_dof_count: np.ndarray,
        keep: TendonPlan | None = None,
    ) -> TendonPlan:
        """Validate the model's ``mujoco:tendon_*`` and tendon ``mujoco:actuator_*`` attributes and build tables.

        Tendons whose DOFs span several dynamic articulations, or that touch multi-DoF joints in a
        fixed tendon, warn and are ignored, with their actuators. Range limits and friction loss become
        rows; armature, the spring-damper and actuators become mass-matrix terms (``mass_sizes``). Every
        valid tendon's length is reported, including tendons without rows or mass terms.

        ``keep`` is the plan this one replaces: its friction-loss rows and mass terms stay in the new plan even
        when their values are now zero (a friction row boxed to 0 and zero mass terms are no-ops), so switching
        a term off and on again changes no solver structure.
        """
        plan = cls()
        mujoco = getattr(model, "mujoco", None)
        tendon_type_attr = getattr(mujoco, "tendon_type", None) if mujoco is not None else None
        if tendon_type_attr is None or tendon_type_attr.shape[0] == 0 or body_to_articulation is None:
            return plan
        n = int(tendon_type_attr.shape[0])

        def host(name, default=None):
            attr = getattr(mujoco, name, None)
            return attr.numpy() if attr is not None and attr.shape[0] else default

        ttype = tendon_type_attr.numpy()
        joint_adr, joint_num = host("tendon_joint_adr"), host("tendon_joint_num")
        tjoint = host("tendon_joint", np.zeros(0, dtype=np.int32))
        wrap_adr, wrap_num = host("tendon_wrap_adr"), host("tendon_wrap_num")
        wrap_type = host("tendon_wrap_type", np.zeros(0, dtype=np.int32))
        wrap_shape = host("tendon_wrap_shape", np.zeros(0, dtype=np.int32))
        wrap_prm = host("tendon_wrap_prm", np.zeros(0, dtype=np.float32))
        limited = host("tendon_limited", np.full(n, int(_LimitedType.AUTO), dtype=np.int32))
        trange = host("tendon_range", np.zeros((n, 2), dtype=np.float32))
        stiffness = host("tendon_stiffness", np.zeros(n, dtype=np.float32))
        damping = host("tendon_damping", np.zeros(n, dtype=np.float32))
        frictionloss = host("tendon_frictionloss", np.zeros(n, dtype=np.float32))
        armature = host("tendon_armature", np.zeros(n, dtype=np.float32))
        springlength = host("tendon_springlength", np.full((n, 2), -1.0, dtype=np.float32))
        margin = host("tendon_margin", np.zeros(n, dtype=np.float32))
        labels = list(getattr(mujoco, "tendon_label", None) or [])
        tendon_actuators = cls._tendon_actuators(mujoco, n)

        joint_articulation = model.joint_articulation.numpy()
        joint_q_start = model.joint_q_start.numpy()
        joint_qd_start = model.joint_qd_start.numpy()
        shape_body = model.shape_body.numpy()
        kinematic = (model.body_flags.numpy() & int(BodyFlags.KINEMATIC)) != 0

        art = np.full(n, -1, dtype=np.int32)
        fixed_type = ttype == int(TENDON_TYPE_FIXED)
        # Each tendon's moving articulations: one per fixed-tendon joint, one per non-pulley wrap on a dynamic body.
        owner_f, entry_f = _ranges(joint_adr, joint_num, np.flatnonzero(fixed_type))
        joints = tjoint[entry_f]
        one_dof = (np.diff(joint_qd_start)[joints] == 1) & (np.diff(joint_q_start)[joints] == 1)
        multi_dof = np.zeros(n, dtype=bool)
        multi_dof[owner_f[~one_dof]] = True
        owner_s, entry_s = _ranges(wrap_adr, wrap_num, np.flatnonzero(~fixed_type))
        pulley = wrap_type[entry_s] == int(TENDON_WRAP_PULLEY)
        bad_divisor = np.zeros(n, dtype=bool)
        bad_divisor[owner_s[pulley & (wrap_prm[entry_s] <= 0.0)]] = True
        body = np.where(pulley, -1, shape_body[np.where(pulley, 0, wrap_shape[entry_s])])
        body_art = np.where(body >= 0, body_to_articulation[np.maximum(body, 0)], -1)
        # A body welded to the world, or one whose articulation has no response DOFs, is a static anchor.
        moving = (body_art >= 0) & ~kinematic[np.maximum(body, 0)] & (response_dof_count[np.maximum(body_art, 0)] > 0)
        owner = np.concatenate((owner_f, owner_s[moving]))
        art_of = np.concatenate((joint_articulation[joints], body_art[moving])).astype(np.int64)
        touches = np.bincount(owner, minlength=n)
        lowest = np.full(n, np.iinfo(np.int64).max, dtype=np.int64)
        highest = np.full(n, np.iinfo(np.int64).min, dtype=np.int64)
        np.minimum.at(lowest, owner, art_of)
        np.maximum.at(highest, owner, art_of)
        one_art = (touches > 0) & (lowest == highest) & (lowest >= 0)
        for k in np.flatnonzero(multi_dof | bad_divisor | ~one_art):
            name = labels[k] if k < len(labels) and labels[k] else f"tendon_{k}"
            if multi_dof[k]:
                bad = [int(j) for j, ok in zip(joints[owner_f == k], one_dof[owner_f == k], strict=True) if not ok]
                warnings.warn(
                    f"SolverSteel: fixed tendon '{name}' references multi-DoF joints {bad}; ignored.",
                    NewtonWarning,
                    stacklevel=3,
                )
            elif bad_divisor[k]:
                warnings.warn(
                    f"SolverSteel: tendon '{name}' has a non-positive pulley divisor; ignored.",
                    NewtonWarning,
                    stacklevel=3,
                )
            else:
                warnings.warn(
                    f"SolverSteel: tendon '{name}' must move DOFs of exactly one articulation "
                    f"(touches {sorted({int(x) for x in art_of[owner == k]})}); cross-articulation and DOF-free "
                    "tendons are ignored.",
                    NewtonWarning,
                    stacklevel=3,
                )
        a_of = np.where(one_art, lowest, 0).astype(np.int32)
        valid = one_art & ~multi_dof & ~bad_divisor & (response_dof_count[a_of] > 0)
        autolimits_attr = getattr(mujoco, "autolimits", None)
        autolimits = bool(autolimits_attr.numpy()[0]) if autolimits_attr is not None else True
        limit_on = (limited == _LimitedType.TRUE) | (
            (limited == _LimitedType.AUTO) & autolimits & (trange[:, 0] < trange[:, 1])
        )
        flags = np.where(valid & limit_on, int(TENDON_ROW_LIMIT_LOWER) | int(TENDON_ROW_LIMIT_UPPER), 0)
        flags = (flags | np.where(valid & (frictionloss > 0.0), int(TENDON_ROW_FRICTION), 0)).astype(np.int32)
        actuated = np.bincount(tendon_actuators.tendon[tendon_actuators.tendon >= 0], minlength=n)[:n] > 0
        has_mass = valid & ((armature != 0.0) | (stiffness > 0.0) | (damping > 0.0) | actuated)
        if keep is not None and keep.count == n:
            # A term once present keeps its row or mass slot; its value alone switches it off.
            kept = valid & (keep.art_np >= 0)
            flags[kept] |= keep.flags_np[kept] & int(TENDON_ROW_FRICTION)
            has_mass[kept] |= keep.mass_np[kept]
        enforced = (flags != 0) | has_mass
        art[enforced] = a_of[enforced]

        with_margin = [
            labels[k] if k < len(labels) and labels[k] else f"tendon_{k}"
            for k in np.flatnonzero(valid & ((flags & int(TENDON_ROW_LIMIT_LOWER)) != 0) & (margin != 0.0))
        ]
        if with_margin:
            warnings.warn(
                f"SolverSteel: tendon margin is not supported and is ignored on {len(with_margin)} limited tendons "
                f"(first: '{with_margin[0]}'); tendon_limit_activation_gap sets when their limit rows activate.",
                NewtonWarning,
                stacklevel=3,
            )
        active = np.flatnonzero(art >= 0)
        # Tendons without rows or mass terms get their length from a length-only pass every step.
        length_only = np.flatnonzero(valid & (flags == 0) & ~has_mass)
        device = model.device
        if active.size or length_only.size:
            plan.length = wp.zeros(n, dtype=float, device=device)
            plan.length_offset = wp.zeros(n, dtype=float, device=device)
            plan.refresh_length_offset(model)
        if length_only.size:
            plan.length_index = wp.array(length_only.astype(np.int32), dtype=wp.int32, device=device)
        if active.size == 0:
            return plan
        actuator_count = tendon_actuators.actuator_count
        # Each enforced tendon's actuators, in actuator order.
        driven = np.flatnonzero(tendon_actuators.tendon >= 0)
        driven = driven[art[tendon_actuators.tendon[driven]] >= 0]
        driven_tendon = tendon_actuators.tendon[driven]
        actuator_list = driven[np.argsort(driven_tendon, kind="stable")]
        actuator_start = np.zeros(n + 1, dtype=np.int32)
        actuator_start[1:] = np.cumsum(np.bincount(driven_tendon, minlength=n)[:n])
        bits = (flags[:, None] >> np.arange(3, dtype=np.int32)) & 1
        rows = np.where(art >= 0, bits.sum(axis=1), 0).astype(np.int32)
        world = np.zeros(n, dtype=np.int32)
        world[active] = art_to_world[art[active]]

        plan.count = n
        plan.actuator_count = actuator_count
        plan.art_np = art
        plan.world_np = world
        plan.rows_np = rows
        plan.flags_np = flags
        plan.range_np = trange
        plan.springlength_np = springlength
        # Only a stiff tendon reads its rest band; a stiffness edit rebuilds the plan.
        auto_spring = np.flatnonzero((art >= 0) & (springlength[:, 0] == -1.0) & (stiffness > 0.0))
        plan.auto_spring = bool(auto_spring.size)
        if auto_spring.size:
            k = int(auto_spring[0])
            plan.first_auto_spring_label = labels[k] if k < len(labels) and labels[k] else f"tendon_{k}"
        plan.mass_np = has_mass & (art >= 0)
        plan._paths = (ttype, joint_adr, joint_num, tjoint, wrap_adr, wrap_num, wrap_type, wrap_shape)
        plan.art = wp.array(art, dtype=wp.int32, device=device)
        plan.world = wp.array(world, dtype=wp.int32, device=device)
        plan.rows = wp.array(rows, dtype=wp.int32, device=device)
        plan.flags = wp.array(flags, dtype=wp.int32, device=device)
        plan.slot = wp.full(n, -1, dtype=wp.int32, device=device)
        plan.force = wp.zeros((n, 3), dtype=float, device=device)
        plan.spring_length = wp.zeros(n, dtype=wp.vec2, device=device)
        plan.actuator_start = wp.array(actuator_start, dtype=wp.int32, device=device)
        plan.actuator_list = wp.array(
            np.asarray(actuator_list if actuator_list.size else [0], dtype=np.int32), dtype=wp.int32, device=device
        )
        plan.actuator_flags = wp.array(tendon_actuators.flags, dtype=wp.int32, device=device)
        plan.actuator_start_np = actuator_start
        plan.actuator_list_np = np.asarray(actuator_list, dtype=np.int32)
        cap_flag = host("tendon_actuator_force_limited", np.full(n, int(_LimitedType.AUTO), dtype=np.int32))
        cap_range = host("tendon_actuator_force_range", np.zeros((n, 2), dtype=np.float32))
        cap = (cap_flag == _LimitedType.TRUE) | (
            (cap_flag == _LimitedType.AUTO) & autolimits & (cap_range[:, 0] < cap_range[:, 1])
        )
        plan.tendon_force_limited = wp.array(cap.astype(np.int32), dtype=wp.int32, device=device)
        plan.actuator_force = wp.zeros(max(actuator_count, 1), dtype=float, device=device)
        sizes = response_dof_count[art[active]]
        plan.sizes = {
            int(size): wp.array(active[sizes == size].astype(np.int32), dtype=wp.int32, device=device)
            for size in np.unique(sizes)
        }
        mass_tendons = active[has_mass[active]]
        mass_sizes = response_dof_count[art[mass_tendons]]
        plan.mass_sizes = {
            int(size): wp.array(mass_tendons[mass_sizes == size].astype(np.int32), dtype=wp.int32, device=device)
            for size in np.unique(mass_sizes)
        }
        plan.has_rows = bool(rows.sum())
        plan.has_friction_rows = bool(np.any(flags[active] & int(TENDON_ROW_FRICTION)))
        plan.reserve_np = rows
        plan.step_flags = plan.flags
        plan.step_rows = plan.rows
        if plan.mass_sizes:
            # Only spatial tendons use the dense Jacobian scratch rows; a fixed tendon's Jacobian is its coefficients.
            spatial = mass_tendons[ttype[mass_tendons] != int(TENDON_TYPE_FIXED)]
            scratch_index = np.full(n, -1, dtype=np.int32)
            scratch_index[spatial] = np.arange(spatial.size, dtype=np.int32)
            max_size = int(response_dof_count[art[spatial]].max()) if spatial.size else 1
            rows_scratch = max(int(spatial.size), 1)
            plan.mass_scratch_index = wp.array(scratch_index, dtype=wp.int32, device=device)
            plan.mass_J = wp.zeros((rows_scratch, 1, max_size), dtype=float, device=device)
            plan.mass_J_prev = wp.zeros((rows_scratch, max_size), dtype=float, device=device)
            plan.mass_J_prev_dt = wp.zeros(n, dtype=float, device=device)
        return plan

    def build_mass_order(self, model) -> None:
        """Build the tables that add the mass terms in a fixed order with ``deterministic=RUN_TO_RUN``.

        Per size: the articulations with mass terms, for each of their mass-matrix rows the fixed-tendon
        coefficients on that DOF by tendon index, and each one's spatial tendons by index
        (:func:`accumulate_tendon_mass_terms_for_size`).
        """
        self.mass_order = {}
        if not self.mass_sizes:
            return
        device = model.device
        self.mass_term = wp.zeros(self.count, dtype=wp.vec2, device=device)
        ttype, joint_adr, joint_num, tjoint = self._paths[:4]
        art = self.art_np
        qd_start = model.joint_qd_start.numpy()
        art_dof_start = qd_start[model.articulation_start.numpy()[:-1]]
        for size, tendon_list in self.mass_sizes.items():
            tendons = np.sort(tendon_list.numpy())
            arts = np.unique(art[tendons])
            slot = np.searchsorted(arts, art[tendons])
            is_fixed = ttype[tendons] == int(TENDON_TYPE_FIXED)
            fixed = tendons[is_fixed]
            count = joint_num[fixed].astype(np.int64)
            entry_tendon = np.repeat(fixed, count)
            entry = (
                np.repeat(joint_adr[fixed], count) + np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
            )
            row = np.repeat(slot[is_fixed], count) * size + qd_start[tjoint[entry]] - art_dof_start[art[entry_tendon]]
            order = np.lexsort((entry, entry_tendon, row))
            row_start = np.searchsorted(row[order], np.arange(arts.size * size + 1))
            spatial_order = np.argsort(slot[~is_fixed], kind="stable")
            spatial_start = np.searchsorted(slot[~is_fixed][spatial_order], np.arange(arts.size + 1))
            tables = (
                arts,
                row_start,
                entry_tendon[order],
                entry[order],
                spatial_start,
                tendons[~is_fixed][spatial_order],
            )
            self.mass_order[size] = tuple(
                wp.array(np.asarray(values, dtype=np.int32), dtype=wp.int32, device=device)
                if len(values)
                else wp.zeros(1, dtype=wp.int32, device=device)
                for values in tables
            )

    def refresh_length_offset(self, model) -> None:
        """Re-read each fixed tendon's ``sum(c * ref)`` [m or rad] from ``mujoco:dof_ref`` on the device.

        MuJoCo's fixed tendon length is ``sum(c * qpos)``, and Newton's :attr:`~newton.State.joint_q` is
        ``qpos - ref`` after MJCF import, so the joint references enter the length as a constant offset.
        """
        if self.length is None:
            return
        ref = getattr(getattr(model, "mujoco", None), "dof_ref", None)
        if ref is None or ref.shape[0] == 0:
            self.length_offset.zero_()
            return
        inputs = self.model_inputs(model)
        wp.launch(
            fixed_tendon_length_offsets,
            dim=self.length_offset.shape[0],
            inputs=[inputs[0], *inputs[1:5], model.joint_qd_start, ref],
            outputs=[self.length_offset],
            device=model.device,
        )

    def reserve_history_snapshot(self) -> None:
        """Allocate the copy :meth:`snapshot_history` writes; call outside graph capture."""
        if getattr(self, "mass_J_prev_dt", None) is not None and getattr(self, "_history_snapshot", None) is None:
            self._history_snapshot = (wp.empty_like(self.mass_J_prev), wp.empty_like(self.mass_J_prev_dt))

    def snapshot_history(self) -> None:
        """Save the spatial-armature ``dJ/dt`` history so a repeated solve of the same step can restore it."""
        if getattr(self, "mass_J_prev_dt", None) is None:
            return
        self.reserve_history_snapshot()
        J_prev, J_prev_dt = self._history_snapshot
        wp.copy(J_prev, self.mass_J_prev)
        wp.copy(J_prev_dt, self.mass_J_prev_dt)

    def restore_history(self) -> None:
        """Restore the history saved by :meth:`snapshot_history`."""
        if getattr(self, "_history_snapshot", None) is None:
            return
        J_prev, J_prev_dt = self._history_snapshot
        wp.copy(self.mass_J_prev, J_prev)
        wp.copy(self.mass_J_prev_dt, J_prev_dt)

    def limited_np(self) -> np.ndarray:
        """Mask of the enforced tendons with range-limit rows."""
        limit = int(TENDON_ROW_LIMIT_LOWER) | int(TENDON_ROW_LIMIT_UPPER)
        return (self.art_np >= 0) & ((self.flags_np & limit) != 0)

    def touched_joints(self, model, k: int) -> set[int]:
        """Joints whose DOFs tendon ``k``'s length depends on: a fixed tendon's joints, or the tree joints above a
        spatial tendon's site and wrap bodies."""
        ttype, joint_adr, joint_num, tjoint, wrap_adr, wrap_num, wrap_type, wrap_shape = self._paths
        if int(ttype[k]) == int(TENDON_TYPE_FIXED):
            return {int(j) for j in tjoint[int(joint_adr[k]) : int(joint_adr[k]) + int(joint_num[k])]}
        if getattr(self, "_parent_joint", None) is None:
            tree = np.flatnonzero(model.joint_articulation.numpy() >= 0)
            self._parent_joint = dict(zip(model.joint_child.numpy()[tree].tolist(), tree.tolist(), strict=True))
            self._joint_parent = model.joint_parent.numpy()
            self._shape_body = model.shape_body.numpy()
        joints = set()
        for e in range(int(wrap_adr[k]), int(wrap_adr[k]) + int(wrap_num[k])):
            if int(wrap_type[e]) == int(TENDON_WRAP_PULLEY):
                continue
            body = int(self._shape_body[int(wrap_shape[e])])
            while body in self._parent_joint and self._parent_joint[body] not in joints:
                joint = self._parent_joint[body]
                joints.add(joint)
                body = int(self._joint_parent[joint])
        return joints

    def configure_limit_gate(self, gap: np.ndarray, device) -> None:
        """Gate the limit rows of the tendons with a finite ``gap`` [m or rad] (``inf`` keeps both rows every step).

        A gated tendon whose range is wider than twice its gap reserves one limit row instead of two: both bounds
        can be within the gap only when the range is at most twice it, so :func:`gate_tendon_limit_rows` keeps the
        bound nearer the predicted length. ``reserve_np`` is each tendon's most rows in any step.
        """
        if not self.count:
            return
        gated = self.limited_np() & np.isfinite(gap)
        if not gated.any():
            return
        width = self.range_np[:, 1].astype(np.float64) - self.range_np[:, 0]
        one_side = gated & (width > 2.0 * np.where(gated, gap, 0.0))
        self.gated = True
        self.reserve_np = self.rows_np - one_side.astype(np.int32)
        fixed = self._paths[0] == int(TENDON_TYPE_FIXED)
        self.gate_fixed_index = self._index_array(gated & fixed, device)
        self.gate_spatial_index = self._index_array(gated & ~fixed, device)
        self.gap = wp.array(np.where(gated, gap, np.inf).astype(np.float32), dtype=float, device=device)
        self.one_side = wp.array(one_side.astype(np.int32), dtype=wp.int32, device=device)
        self.step_flags = wp.array(self.flags_np, dtype=wp.int32, device=device)
        self.step_rows = wp.array(self.rows_np, dtype=wp.int32, device=device)
        self.no_J = wp.zeros((1, 1, 1), dtype=float, device=device)

    @staticmethod
    def _index_array(mask: np.ndarray, device) -> wp.array | None:
        return wp.array(np.flatnonzero(mask).astype(np.int32), dtype=wp.int32, device=device) if mask.any() else None

    class _ActuatorIndex:
        """Per actuator, the tendon it drives when Steel supports it (``tendon``, -1 otherwise), and its flags."""

        actuator_count = 0
        tendon = None
        flags = None

    @classmethod
    def _tendon_actuators(cls, mujoco, tendon_count: int) -> _ActuatorIndex:
        """Collect the TENDON-transmission actuators Steel supports; warn about the ones it cannot model."""
        index = cls._ActuatorIndex()
        index.tendon = np.zeros(0, dtype=np.int64)
        trntype_attr = getattr(mujoco, "actuator_trntype", None)
        if trntype_attr is None or trntype_attr.shape[0] == 0:
            index.flags = np.zeros(1, dtype=np.int32)
            return index
        from ..mujoco.solver_mujoco import SolverMuJoCo  # noqa: PLC0415

        trn_tendon = int(SolverMuJoCo.TrnType.TENDON)
        count = int(trntype_attr.shape[0])
        index.actuator_count = count
        index.tendon = np.full(count, -1, dtype=np.int64)
        trntype = trntype_attr.numpy()
        trnid = mujoco.actuator_trnid.numpy()
        dyntype = mujoco.actuator_dyntype.numpy()
        gaintype = mujoco.actuator_gaintype.numpy()
        biastype = mujoco.actuator_biastype.numpy()
        labels = list(getattr(mujoco, "actuator_label", None) or [])
        autolimits_attr = getattr(mujoco, "autolimits", None)
        autolimits = bool(autolimits_attr.numpy()[0]) if autolimits_attr is not None else True

        def limited(flag, has_range):
            return flag == _LimitedType.TRUE or (flag == _LimitedType.AUTO and autolimits and has_range != 0)

        ctrllimited = mujoco.actuator_ctrllimited.numpy()
        has_ctrlrange = mujoco.actuator_has_ctrlrange.numpy()
        forcelimited = mujoco.actuator_forcelimited.numpy()
        has_forcerange = mujoco.actuator_has_forcerange.numpy()
        flags = np.zeros(count, dtype=np.int32)
        for act in range(count):
            if int(trntype[act]) != trn_tendon:
                continue
            name = labels[act] if act < len(labels) and labels[act] else f"actuator_{act}"
            if (
                int(dyntype[act]) != _ActuatorDynamicsType.NONE
                or int(gaintype[act]) not in (_ActuatorGainType.FIXED, _ActuatorGainType.AFFINE)
                or int(biastype[act]) not in (_ActuatorBiasType.NONE, _ActuatorBiasType.AFFINE)
            ):
                warnings.warn(
                    f"SolverSteel: tendon actuator '{name}' needs activation dynamics or a non-affine gain/bias, "
                    "which Steel does not model; ignored.",
                    NewtonWarning,
                    stacklevel=4,
                )
                continue
            tendon = int(trnid[act][0])
            if not 0 <= tendon < tendon_count:
                continue
            if limited(int(ctrllimited[act]), int(has_ctrlrange[act])):
                flags[act] |= int(ACTUATOR_CTRL_LIMITED)
            if limited(int(forcelimited[act]), int(has_forcerange[act])):
                flags[act] |= int(ACTUATOR_FORCE_LIMITED)
            index.tendon[act] = tendon
        index.flags = flags
        return index

    def actuator_inputs(self, model, control) -> TendonActuators:
        """Device actuator tables for one step; ``ctrl`` comes from ``control.mujoco.ctrl`` (zero when absent)."""
        device = model.device
        actuators = TendonActuators()
        actuators.start = self.actuator_start
        actuators.actuator = self.actuator_list
        actuators.flags = self.actuator_flags
        m = getattr(model, "mujoco", None)
        if self.actuator_count and m is not None:
            actuators.gear = m.actuator_gear
            actuators.gainprm = m.actuator_gainprm
            actuators.biasprm = m.actuator_biasprm
            actuators.gaintype = m.actuator_gaintype
            actuators.biastype = m.actuator_biastype
            actuators.ctrlrange = m.actuator_ctrlrange
            actuators.forcerange = m.actuator_forcerange
            if self.biasprm is not None:
                actuators.biasprm = self.biasprm
            actuators.tendon_force_limited = self.tendon_force_limited
            actuators.tendon_force_range = getattr(m, "tendon_actuator_force_range", None)
            if actuators.tendon_force_range is None or actuators.tendon_force_range.shape[0] == 0:
                actuators.tendon_force_range = self._placeholder(device, self.count, wp.vec2)
            ctrl = getattr(getattr(control, "mujoco", None), "ctrl", None) if control is not None else None
            if ctrl is None:
                if getattr(self, "_zero_ctrl", None) is None:
                    self._zero_ctrl = wp.zeros(self.actuator_count, dtype=float, device=device)
                ctrl = self._zero_ctrl
            actuators.ctrl = ctrl
        else:
            if getattr(self, "_empty_actuators", None) is None:
                self._empty_actuators = (
                    wp.zeros(1, dtype=_vec6, device=device),
                    wp.zeros(1, dtype=_vec10, device=device),
                    wp.zeros(1, dtype=wp.int32, device=device),
                    wp.zeros(1, dtype=wp.vec2, device=device),
                    wp.zeros(1, dtype=float, device=device),
                )
            vec6, vec10, ints, vec2, floats = self._empty_actuators
            actuators.gear = vec6
            actuators.gainprm = vec10
            actuators.biasprm = vec10
            actuators.gaintype = ints
            actuators.biastype = ints
            actuators.ctrlrange = vec2
            actuators.forcerange = vec2
            actuators.ctrl = floats
            actuators.tendon_force_limited = ints
            actuators.tendon_force_range = vec2
        return actuators

    def _placeholder(self, device, shape, dtype) -> wp.array:
        """A cached zero array standing in for an absent kernel input, so steps allocate nothing."""
        cache = self.__dict__.setdefault("_placeholders", {})
        key = (str(device), shape, dtype)
        if key not in cache:
            cache[key] = wp.zeros(shape, dtype=dtype, device=device)
        return cache[key]

    def model_inputs(self, model) -> list:
        """The ``mujoco:tendon_*`` arrays every tendon kernel reads, in kernel argument order."""
        m = model.mujoco

        def arr(name, dtype):
            attr = getattr(m, name, None)
            if attr is None or attr.shape[0] == 0:
                return self._placeholder(model.device, 1, dtype)
            return attr

        return [
            m.tendon_type,
            arr("tendon_joint_adr", wp.int32),
            arr("tendon_joint_num", wp.int32),
            arr("tendon_joint", wp.int32),
            arr("tendon_coef", wp.float32),
            arr("tendon_wrap_adr", wp.int32),
            arr("tendon_wrap_num", wp.int32),
            arr("tendon_wrap_type", wp.int32),
            arr("tendon_wrap_shape", wp.int32),
            arr("tendon_wrap_sidesite", wp.int32),
            arr("tendon_wrap_prm", wp.float32),
            self.length_offset,
        ]

    def eval_lengths(self, model, joint_q: wp.array, body_q: wp.array, tendon_index: wp.array) -> None:
        """Write the lengths of the tendons in ``tendon_index`` at the given joint/body state into ``length``."""
        wp.launch(
            eval_tendon_lengths,
            dim=tendon_index.shape[0],
            inputs=[
                tendon_index,
                *self.model_inputs(model),
                model.joint_q_start,
                model.joint_qd_start,
                model.shape_body,
                model.shape_transform,
                model.shape_type,
                model.shape_scale,
                model.body_com,
                joint_q,
                body_q,
                self._placeholder(model.device, 1, wp.int32),
                self._placeholder(model.device, 1, wp.spatial_vector),
                self._placeholder(model.device, (1, 1, 1), float),
            ],
            outputs=[self.length],
            device=model.device,
        )

    def reference_pose(self, model, *, spring: bool) -> tuple[wp.array, wp.array]:
        """Joint coordinates and body transforms of MuJoCo's ``qpos0`` pose, or of ``qpos_spring`` with ``spring``.

        MuJoCo's ``qpos`` is ``joint_q + ref`` on PRISMATIC, REVOLUTE and D6 coordinates, so ``qpos0 = ref`` is
        ``joint_q = 0`` there and ``qpos_spring = springref`` is :attr:`~newton.Model.joint_rest_q`. BALL joints
        are at the identity (their rest rotation with ``spring``), and FREE and DISTANCE joints keep
        :attr:`~newton.Model.joint_q` in both poses, as in :class:`~newton.solvers.SolverMuJoCo`.
        """
        from ...sim.articulation import eval_fk  # noqa: PLC0415

        q = model.joint_q.numpy().astype(np.float32, copy=True)
        q_start = model.joint_q_start.numpy()
        joint_type = model.joint_type.numpy()
        coord_type = np.repeat(joint_type, np.diff(q_start))
        rest = model.joint_rest_q.numpy() if spring and model.joint_rest_q is not None else None
        scalar = (
            (coord_type == int(JointType.PRISMATIC))
            | (coord_type == int(JointType.REVOLUTE))
            | (coord_type == int(JointType.D6))
        )
        q[scalar] = rest[scalar] if rest is not None else 0.0
        for j in np.flatnonzero(joint_type == int(JointType.BALL)):
            s = int(q_start[j])
            quat = rest[s : s + 4] if rest is not None else None
            q[s : s + 4] = quat if quat is not None and float(np.dot(quat, quat)) > 0.0 else (0.0, 0.0, 0.0, 1.0)
        joint_q = wp.array(q, dtype=float, device=model.device)
        state = model.state()
        eval_fk(model, joint_q, model.joint_qd, state)
        return joint_q, state.body_q

    def resolve_dampratio(self, model) -> None:
        """Resolve each tendon position actuator's ``dampratio`` (a positive ``biasprm[2]``) to a damping gain.

        Follows MuJoCo's compiler: ``kv = dampratio * 2 sqrt(kp m)`` with the reflected inertia
        ``m = 1 / (gear^2 J M^-1 J^T)`` at MuJoCo's ``qpos0`` pose (:meth:`reference_pose`), where ``M`` includes
        the joint and tendon armature. ``M`` is Steel's full mass matrix, so tendon armature that couples sibling
        branches enters the inertia; MuJoCo's tree-sparse matrix drops that coupling and resolves a smaller gain
        there. The resolved gains go to a private ``biasprm`` copy; the model's arrays are unchanged.
        """
        previous, self.biasprm = self.biasprm, None
        if not self.count or not self.actuator_count:
            return
        m = model.mujoco
        bias = m.actuator_biasprm.numpy().copy()
        gain = m.actuator_gainprm.numpy()
        biastype = m.actuator_biastype.numpy()
        gear = m.actuator_gear.numpy()
        start, actuator_list = self.actuator_start_np, self.actuator_list_np
        resolve = []
        for k in np.flatnonzero(self.art_np >= 0):
            for e in range(int(start[k]), int(start[k + 1])):
                act = int(actuator_list[e])
                # MuJoCo reads a positive biasprm[2] on a position-like affine actuator as a dampratio.
                if (
                    int(biastype[act]) == _ActuatorBiasType.AFFINE
                    and bias[act, 2] > 0.0
                    and abs(gain[act, 0] + bias[act, 1]) <= 1.0e-15
                ):
                    resolve.append((act, int(k)))
        if not resolve:
            return
        armature_attr = getattr(m, "tendon_armature", None)
        armature = (
            armature_attr.numpy() if armature_attr is not None and armature_attr.shape[0] else np.zeros(self.count)
        )
        arts = {int(self.art_np[k]) for _, k in resolve}
        need = sorted(
            {k for _, k in resolve}
            | {int(k) for k in np.flatnonzero((self.art_np >= 0) & (armature != 0.0)) if int(self.art_np[k]) in arts}
        )
        joint_q0, body_q0 = self.reference_pose(model, spring=False)
        jacobian = self._jacobians_at(model, need, joint_q0)
        row = {k: i for i, k in enumerate(need)}

        from ...sim.articulation import eval_mass_matrix  # noqa: PLC0415

        state = model.state()
        wp.copy(state.body_q, body_q0)
        H = eval_mass_matrix(model, state).numpy().astype(np.float64)
        art_start = model.articulation_start.numpy()
        qd_start = model.joint_qd_start.numpy()
        size = {a: int(qd_start[art_start[a + 1]] - qd_start[art_start[a]]) for a in arts}
        mass = {a: H[a, : size[a], : size[a]].copy() for a in arts}
        for k in need:
            if armature[k] != 0.0:
                a = int(self.art_np[k])
                J = jacobian[row[k], : size[a]]
                mass[a] += float(armature[k]) * np.outer(J, J)
        for act, k in resolve:
            a = int(self.art_np[k])
            J = jacobian[row[k], : size[a]]
            inv_weight = float(gear[act, 0]) ** 2 * float(J @ np.linalg.solve(mass[a], J))
            kv = 0.0
            if inv_weight > 1.0e-15:
                kv = float(bias[act, 2]) * 2.0 * np.sqrt(float(gain[act, 0]) / inv_weight)
            bias[act, 2] = -kv
        if previous is not None and previous.shape[0] == bias.shape[0]:
            # Keep the array a captured step reads.
            previous.assign(bias)
            self.biasprm = previous
        else:
            self.biasprm = wp.array(bias, dtype=_vec10, device=model.device)

    def refresh_dampratio(self, model) -> bool:
        """Resolve the ``dampratio`` gains again after the reflected inertia changed; ``True`` when any exist."""
        if self.biasprm is None:
            return False
        self.resolve_dampratio(model)
        return self.biasprm is not None

    def _jacobians_at(self, model, tendons: list[int], joint_q: wp.array) -> np.ndarray:
        """Rows ``dL/dq`` [m or rad per DOF] of ``tendons`` at ``joint_q``, articulation-local.

        Column ``d`` is the rate of each tendon when every articulation moves only its ``d``-th DOF at unit speed.
        """
        from ...sim.articulation import eval_fk  # noqa: PLC0415

        device = model.device
        art_start = model.articulation_start.numpy()
        qd_start = model.joint_qd_start.numpy()
        dof0 = qd_start[art_start[:-1]]
        n_dofs = qd_start[art_start[1:]] - dof0
        width = int(max(n_dofs[int(self.art_np[k])] for k in tendons))
        index = wp.array(np.asarray(tendons, dtype=np.int32), dtype=wp.int32, device=device)
        rate = wp.zeros(len(tendons), dtype=float, device=device)
        state = model.state()
        jacobian = np.zeros((len(tendons), width), dtype=np.float64)
        for d in range(width):
            qd = np.zeros(model.joint_dof_count, dtype=np.float32)
            moving = n_dofs > d
            qd[dof0[moving] + d] = 1.0
            joint_qd = wp.array(qd, dtype=float, device=device)
            eval_fk(model, joint_q, joint_qd, state)
            wp.launch(
                eval_tendon_rates,
                dim=len(tendons),
                inputs=[
                    index,
                    *self.model_inputs(model),
                    model.joint_q_start,
                    model.joint_qd_start,
                    model.shape_body,
                    model.shape_transform,
                    model.shape_type,
                    model.shape_scale,
                    model.body_com,
                    model.body_world,
                    joint_q,
                    joint_qd,
                    state.body_q,
                    state.body_qd,
                    self._placeholder(device, 1, wp.int32),
                    self._placeholder(device, 1, wp.spatial_vector),
                    self._placeholder(device, (1, 1, 1), float),
                ],
                outputs=[rate],
                device=device,
            )
            jacobian[:, d] = rate.numpy()
        return jacobian

    def resolve_spring_lengths(self, model) -> None:
        """Fix each spring's rest band from ``springlength``.

        ``-1`` means the tendon's length at MuJoCo's ``qpos_spring`` pose (:meth:`reference_pose`): the scalar
        joints at :attr:`~newton.Model.joint_rest_q`, not at the initial :attr:`~newton.Model.joint_q`.
        """
        if not self.count:
            return
        joint_q, body_q = self.reference_pose(model, spring=True)
        self.eval_lengths(model, joint_q, body_q, wp.array(np.arange(self.count, dtype=np.int32), device=model.device))
        length0 = self.length.numpy()[: self.count]
        lo, hi = self.springlength_np[:, 0], self.springlength_np[:, 1]
        auto = lo == -1.0
        band = np.stack((np.where(auto, length0, lo), np.where(auto, length0, np.maximum(hi, lo))), axis=1)
        self.spring_length.assign(band.astype(np.float32))
