# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Hydroelastic tactile images: contact pressure and shear on sensor pads, from the collision pipeline's faces."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import warp as wp

from ..geometry.flags import ShapeFlags
from ..sim.collide import CollisionPipeline
from ..sim.contacts import Contacts, contact_surface_point
from ..sim.model import Model
from ..sim.state import State
from ..solvers.solver import SolverBase
from ..utils.selection import match_labels
from .sensor_tactile import _hydroelastic_counterpart_table

_SPLAT_GRID = wp.constant(16384)

# The point about which a solver writes the torque part of ``contact_f`` for a dynamic shape 0.
_TORQUE_ABOUT_COLLISION_COM = wp.constant(0)  # body 0's centre of mass at the step's input pose
_TORQUE_ABOUT_STATE_COM = wp.constant(1)  # body 0's centre of mass at the pose after the step
_TORQUE_IS_COUPLE = wp.constant(2)  # a pure couple, with the force at the contact point


def _contact_torque_reference(observables: SolverBase.Observables) -> int:
    """The point about which the solver behind ``observables`` writes ``contact_f`` torques.

    The documented convention is the torque about the centre of mass of shape 0's body
    (docs/concepts/solver_observables.rst). SolverMuJoCo and SolverKamino take that centre at the step's input
    pose; SolverVBD evaluates the wrench at its final iterate, and SolverXPBD accumulates it over iterates that
    end at the pose after the step. SolverSteel writes a couple.
    """
    from ..solvers.steel.solver_steel import SolverSteel  # noqa: PLC0415
    from ..solvers.vbd.solver_vbd import SolverVBD  # noqa: PLC0415
    from ..solvers.xpbd.solver_xpbd import SolverXPBD  # noqa: PLC0415

    solver = observables._solver
    if isinstance(solver, SolverSteel):
        return int(_TORQUE_IS_COUPLE)
    if isinstance(solver, (SolverVBD, SolverXPBD)):
        return int(_TORQUE_ABOUT_STATE_COM)
    return int(_TORQUE_ABOUT_COLLISION_COM)


@wp.func
def _body_world(
    shape_world: wp.array[wp.transform],
    shape_transform: wp.array[wp.transform],
    shape_body: wp.array[wp.int32],
    shape: int,
) -> wp.transform:
    """World pose of ``shape``'s body from the shape's world pose, identity for a static shape."""
    if shape_body[shape] < 0:
        return wp.transform_identity()
    return wp.transform_multiply(shape_world[shape], wp.transform_inverse(shape_transform[shape]))


@wp.func
def _counterpart_slot(counterparts: wp.array2d[wp.int32], s: int, shape: int) -> int:
    for k in range(counterparts.shape[1]):
        if counterparts[s, k] == shape:
            return k
    return -1


@wp.kernel(enable_backward=False)
def _image_frames_kernel(
    shape_world: wp.array[wp.transform],
    sensing_shapes: wp.array[wp.int32],
    image_xform: wp.array[wp.transform],
    # outputs
    world_to_image: wp.array[wp.transform],
):
    s = wp.tid()
    x_wi = wp.transform_multiply(shape_world[sensing_shapes[s]], image_xform[s])
    world_to_image[s] = wp.transform_inverse(x_wi)


@wp.kernel(enable_backward=False)
def _splat_faces_kernel(
    face_count: wp.array[wp.int32],
    face_capacity: int,
    face_point: wp.array[wp.vec3f],
    face_normal: wp.array[wp.vec3f],
    face_area: wp.array[wp.float32],
    face_pressure: wp.array[wp.float32],
    face_shape_pair: wp.array[wp.vec2i],
    shape_sensor: wp.array[wp.int32],
    counterparts: wp.array2d[wp.int32],
    world_to_image: wp.array[wp.transform],
    half_extent: wp.vec2,
    max_depth: float,
    # outputs
    slot_normal_force: wp.array4d[wp.float32],
    outside_force: wp.array[wp.vec3],
    slot_field_force: wp.array2d[wp.float32],
):
    """Bilinear splat of each face's compressive normal force [N] on the pad onto its counterpart's image.

    ``slot_field_force`` sums the normal force of all faces of each counterpart, inside the image or not.
    """
    rows = slot_normal_force.shape[2]
    cols = slot_normal_force.shape[3]
    n = wp.min(face_count[0], face_capacity)
    for i in range(wp.tid(), n, _SPLAT_GRID):
        pair = face_shape_pair[i]
        f_on_b = (face_area[i] * face_pressure[i]) * face_normal[i]
        for side in range(2):
            s = shape_sensor[pair[side]]
            if s < 0:
                continue
            k = _counterpart_slot(counterparts, s, pair[1 - side])
            if k < 0:
                continue
            f = f_on_b
            if side == 0:
                f = -f_on_b
            x = world_to_image[s]
            f = wp.transform_vector(x, f)
            p = wp.transform_point(x, face_point[i])
            wp.atomic_add(slot_field_force, s, k, -f[2])
            if wp.abs(p[2]) > max_depth or wp.abs(p[0]) > half_extent[0] or wp.abs(p[1]) > half_extent[1]:
                wp.atomic_add(outside_force, s, f)
                continue
            fn = -f[2]
            # continuous pixel coordinates with pixel centres at integers, clamped so the weights stay inside
            u = wp.clamp((p[0] + half_extent[0]) / (2.0 * half_extent[0]) * float(cols) - 0.5, 0.0, float(cols - 1))
            v = wp.clamp((p[1] + half_extent[1]) / (2.0 * half_extent[1]) * float(rows) - 0.5, 0.0, float(rows - 1))
            c0 = wp.min(int(wp.floor(u)), cols - 1)
            r0 = wp.min(int(wp.floor(v)), rows - 1)
            c1 = wp.min(c0 + 1, cols - 1)
            r1 = wp.min(r0 + 1, rows - 1)
            fu = u - float(c0)
            fv = v - float(r0)
            wp.atomic_add(slot_normal_force, s, k, r0, c0, fn * (1.0 - fu) * (1.0 - fv))
            wp.atomic_add(slot_normal_force, s, k, r0, c1, fn * fu * (1.0 - fv))
            wp.atomic_add(slot_normal_force, s, k, r1, c0, fn * (1.0 - fu) * fv)
            wp.atomic_add(slot_normal_force, s, k, r1, c1, fn * fu * fv)


# Threads of the area rasterizer: a face costs more than a splat, and more threads hide its memory latency.
_RASTER_GRID = wp.constant(4194304)


@wp.func
def _edge_in_unit_pixel(p: wp.vec2, q: wp.vec2) -> wp.vec3:
    """Moments ``(area, int x, int y)`` that the edge ``p -> q`` contributes to the part of its polygon inside the
    unit square ``[0, 1]^2``.

    By Green's theorem that part has area ``closed integral of g(x) [0 <= y <= 1] dy`` with ``g = clamp(x, 0, 1)``,
    and first moments ``closed integral of g^2 / 2 [..] dy`` and ``y g [..] dy`` over the polygon's boundary,
    positive for a counter-clockwise boundary. Each edge's part is integrated in closed form; every term is
    bounded by the pixel, so nothing cancels at the scale of the face.
    """
    dy = q[1] - p[1]
    if dy == 0.0:
        return wp.vec3(0.0)
    inv_dy = 1.0 / dy
    # parameter range of the edge inside the band 0 <= y <= 1
    ta = (0.0 - p[1]) * inv_dy
    tb = (1.0 - p[1]) * inv_dy
    t0 = wp.max(wp.min(ta, tb), 0.0)
    t1 = wp.min(wp.max(ta, tb), 1.0)
    if t1 <= t0:
        return wp.vec3(0.0)
    dx = q[0] - p[0]
    # split where the edge crosses x = 0 and x = 1
    u0 = t0
    u1 = t1
    if dx != 0.0:
        inv_dx = 1.0 / dx
        c0 = wp.clamp((0.0 - p[0]) * inv_dx, t0, t1)
        c1 = wp.clamp((1.0 - p[0]) * inv_dx, t0, t1)
        u0 = wp.min(c0, c1)
        u1 = wp.max(c0, c1)
    out = wp.vec3(0.0)
    for part in range(3):
        s0 = t0
        s1 = u0
        if part == 1:
            s0 = u0
            s1 = u1
        elif part == 2:
            s0 = u1
            s1 = t1
        if s1 > s0:
            g0 = p[0] + s0 * dx
            g1 = p[0] + s1 * dx
            mid = 0.5 * (g0 + g1)
            if mid <= 0.0:
                continue  # g = 0
            if mid >= 1.0:
                g0 = 1.0
                g1 = 1.0
            y0 = p[1] + s0 * dy
            y1 = p[1] + s1 * dy
            h = (s1 - s0) * dy
            out += h * wp.vec3(
                0.5 * (g0 + g1),
                (g0 * g0 + g0 * g1 + g1 * g1) / 6.0,
                (2.0 * g0 * y0 + g0 * y1 + g1 * y0 + 2.0 * g1 * y1) / 6.0,
            )
    return out


@wp.func
def _quad_in_pixel(p0: wp.vec2, p1: wp.vec2, p2: wp.vec2, p3: wp.vec2, corner: wp.vec2) -> wp.vec3:
    """Signed moments ``(area, int x, int y)``, about ``corner``, of the part of the quadrilateral ``p0 p1 p2 p3``
    (repeated vertices allowed) in the unit pixel whose lower corner is ``corner``."""
    return (
        _edge_in_unit_pixel(p0 - corner, p1 - corner)
        + _edge_in_unit_pixel(p1 - corner, p2 - corner)
        + _edge_in_unit_pixel(p2 - corner, p3 - corner)
        + _edge_in_unit_pixel(p3 - corner, p0 - corner)
    )


@wp.func
def _quad_moments(p0: wp.vec2, p1: wp.vec2, p2: wp.vec2, p3: wp.vec2) -> wp.vec3:
    """Signed moments ``(area, int x, int y)`` of the quadrilateral ``p0 p1 p2 p3`` (repeated vertices allowed)."""
    out = wp.vec3(0.0)
    for e in range(4):
        u = p0
        v = p1
        if e == 1:
            u = p1
            v = p2
        elif e == 2:
            u = p2
            v = p3
        elif e == 3:
            u = p3
            v = p0
        w = u[0] * v[1] - v[0] * u[1]
        out += wp.vec3(0.5 * w, w * (u[0] + v[0]) / 6.0, w * (u[1] + v[1]) / 6.0)
    return out


@wp.func
def _crossing(p: wp.vec2, q: wp.vec2, sp: float, sq: float) -> wp.vec2:
    return p + (sp / (sp - sq)) * (q - p)


@wp.func
def _deposit(
    slot_normal_force: wp.array4d[wp.float32],
    slot_moment: wp.array4d[wp.vec2],
    s: int,
    k: int,
    r: int,
    c: int,
    fn: float,
    centroid: wp.vec2,
    origin: wp.vec2,
    pixel: wp.vec2,
):
    """Add a force ``fn`` acting at ``centroid`` (continuous pixel coordinates) to pixel ``(r, c)``."""
    wp.atomic_add(slot_normal_force, s, k, r, c, fn)
    wp.atomic_add(slot_moment, s, k, r, c, fn * (origin + wp.cw_mul(centroid, pixel)))


@wp.kernel(enable_backward=False)
def _raster_faces_kernel(
    face_count: wp.array[wp.int32],
    face_capacity: int,
    face_point: wp.array[wp.vec3f],
    face_normal: wp.array[wp.vec3f],
    face_area: wp.array[wp.float32],
    face_pressure: wp.array[wp.float32],
    face_shape_pair: wp.array[wp.vec2i],
    face_vertex: wp.array2d[wp.vec3f],
    face_vertex_separation: wp.array[wp.vec3f],
    shape_sensor: wp.array[wp.int32],
    counterparts: wp.array2d[wp.int32],
    world_to_image: wp.array[wp.transform],
    half_extent: wp.vec2,
    max_depth: float,
    # outputs
    slot_normal_force: wp.array4d[wp.float32],
    slot_moment: wp.array4d[wp.vec2],
    outside_force: wp.array[wp.vec3],
    slot_field_force: wp.array2d[wp.float32],
):
    """Spread each face's compressive normal force [N] on the pad over the pixels its penetrating part covers.

    The penetrating part of the face (pair separation below zero, linear over the triangle) is projected onto
    the image plane; each pixel it overlaps receives the face's normal force times the share of the projected
    area inside it, and ``slot_moment`` the first moment of that force about the image origin. The area and
    moments of the part inside a pixel are boundary integrals over the part's edges (:func:`_edge_in_unit_pixel`),
    so no polygon is clipped. Shares outside the image go to
    ``outside_force``; a face's shares sum to one. ``slot_field_force`` is as in :func:`_splat_faces_kernel`.
    """
    rows = slot_normal_force.shape[2]
    cols = slot_normal_force.shape[3]
    pixel = wp.vec2(2.0 * half_extent[0] / float(cols), 2.0 * half_extent[1] / float(rows))
    origin = -half_extent
    n_faces = wp.min(face_count[0], face_capacity)
    for i in range(wp.tid(), n_faces, _RASTER_GRID):
        pair = face_shape_pair[i]
        f_on_b = (face_area[i] * face_pressure[i]) * face_normal[i]
        sep = face_vertex_separation[i]
        for side in range(2):
            s = shape_sensor[pair[side]]
            if s < 0:
                continue
            k = _counterpart_slot(counterparts, s, pair[1 - side])
            if k < 0:
                continue
            f = f_on_b
            if side == 0:
                f = -f_on_b
            x = world_to_image[s]
            f = wp.transform_vector(x, f)
            wp.atomic_add(slot_field_force, s, k, -f[2])
            p = wp.transform_point(x, face_point[i])
            if wp.abs(p[2]) > max_depth:
                wp.atomic_add(outside_force, s, f)
                continue
            fn = -f[2]
            # vertices in continuous pixel coordinates: pixel (r, c) is the unit square at (c, r)
            w0 = wp.transform_point(x, face_vertex[i, 0])
            w1 = wp.transform_point(x, face_vertex[i, 1])
            w2 = wp.transform_point(x, face_vertex[i, 2])
            v0 = wp.cw_div(wp.vec2(w0[0], w0[1]) - origin, pixel)
            v1 = wp.cw_div(wp.vec2(w1[0], w1[1]) - origin, pixel)
            v2 = wp.cw_div(wp.vec2(w2[0], w2[1]) - origin, pixel)
            s0 = sep[0]
            s1 = sep[1]
            s2 = sep[2]
            # Rotate so the odd vertex out (the only one inside, or the only one outside) comes first.
            inside_count = int(s0 < 0.0) + int(s1 < 0.0) + int(s2 < 0.0)
            if inside_count == 2:
                if s1 >= 0.0:
                    v0, v1, v2 = v1, v2, v0
                    s0, s1, s2 = s1, s2, s0
                elif s2 >= 0.0:
                    v0, v1, v2 = v2, v0, v1
                    s0, s1, s2 = s2, s0, s1
            elif inside_count == 1:
                if s1 < 0.0:
                    v0, v1, v2 = v1, v2, v0
                    s0, s1, s2 = s1, s2, s0
                elif s2 < 0.0:
                    v0, v1, v2 = v2, v0, v1
                    s0, s1, s2 = s2, s0, s1
            # penetrating part as a quadrilateral, in the triangle's winding (a triangle repeats a vertex)
            q0 = v0
            q1 = v1
            q2 = v2
            q3 = v2
            if inside_count == 2:  # v0 outside: v1, v2, crossing on v2-v0, crossing on v0-v1
                q0 = _crossing(v0, v1, s0, s1)
                q1 = v1
                q2 = v2
                q3 = _crossing(v2, v0, s2, s0)
            elif inside_count == 1:  # v0 inside: v0, crossing on v0-v1, crossing on v2-v0
                q1 = _crossing(v0, v1, s0, s1)
                q2 = _crossing(v2, v0, s2, s0)
                q3 = q2
            lo = wp.vec2(
                wp.min(wp.min(q0[0], q1[0]), wp.min(q2[0], q3[0])), wp.min(wp.min(q0[1], q1[1]), wp.min(q2[1], q3[1]))
            )
            hi = wp.vec2(
                wp.max(wp.max(q0[0], q1[0]), wp.max(q2[0], q3[0])), wp.max(wp.max(q0[1], q1[1]), wp.max(q2[1], q3[1]))
            )
            c0 = int(wp.floor(lo[0]))
            r0 = int(wp.floor(lo[1]))
            c1 = int(wp.ceil(hi[0])) - 1
            r1 = int(wp.ceil(hi[1])) - 1
            # work relative to the bounding box's lower pixel corner, for precision
            corner = wp.vec2(float(c0), float(r0))
            q0 = q0 - corner
            q1 = q1 - corner
            q2 = q2 - corner
            q3 = q3 - corner
            total = _quad_moments(q0, q1, q2, q3)
            area = total[0]
            span = (hi[0] - lo[0]) + (hi[1] - lo[1])
            if inside_count == 0 or wp.abs(area) <= 1.0e-6 * span * span:
                # Edge-on or degenerate: the whole force at the vertex mean's pixel.
                centroid = 0.25 * (q0 + q1 + q2 + q3) + corner
                c = int(wp.floor(centroid[0]))
                r = int(wp.floor(centroid[1]))
                if c < 0 or c >= cols or r < 0 or r >= rows:
                    wp.atomic_add(outside_force, s, f)
                else:
                    _deposit(slot_normal_force, slot_moment, s, k, r, c, fn, centroid, origin, pixel)
                continue
            inv_area = 1.0 / area
            if c0 >= 0 and r0 >= 0 and c1 < cols and r1 < rows and c0 >= c1 and r0 >= r1:
                # Inside one pixel of the image: no clipping.
                centroid = wp.vec2(total[1], total[2]) * inv_area + corner
                _deposit(slot_normal_force, slot_moment, s, k, r0, c0, fn, centroid, origin, pixel)
                continue
            inside = float(0.0)
            for c in range(wp.max(c0, 0), wp.min(c1, cols - 1) + 1):
                for r in range(wp.max(r0, 0), wp.min(r1, rows - 1) + 1):
                    cell = wp.vec2(float(c - c0), float(r - r0))
                    piece = _quad_in_pixel(q0, q1, q2, q3, cell)
                    share = piece[0] * inv_area
                    if share > 0.0:
                        inside += share
                        centroid = wp.vec2(piece[1], piece[2]) / piece[0] + cell + corner
                        _deposit(slot_normal_force, slot_moment, s, k, r, c, fn * share, centroid, origin, pixel)
            if c0 < 0 or r0 < 0 or c1 >= cols or r1 >= rows:
                outside = 1.0 - inside
                if outside > 0.0:
                    wp.atomic_add(outside_force, s, outside * f)


@wp.kernel(enable_backward=False)
def _solver_wrench_kernel(
    contact_count: wp.array[wp.int32],
    contact_shape0: wp.array[wp.int32],
    contact_shape1: wp.array[wp.int32],
    contact_point0: wp.array[wp.vec3],
    contact_point1: wp.array[wp.vec3],
    contact_offset0: wp.array[wp.vec3],
    contact_offset1: wp.array[wp.vec3],
    contact_f: wp.array[wp.spatial_vector],
    torque_reference: int,
    shape_world: wp.array[wp.transform],
    shape_transform: wp.array[wp.transform],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    shape_body: wp.array[wp.int32],
    shape_sensor: wp.array[wp.int32],
    counterparts: wp.array2d[wp.int32],
    world_to_image: wp.array[wp.transform],
    # outputs
    slot_force: wp.array2d[wp.vec3],
    slot_torque: wp.array2d[wp.vec3],
):
    """Sum the solver's contact wrench on each pad per counterpart, about the image origin, in the image frame.

    ``contact_f`` holds the force on shape 0's body and its torque about that body's centre of mass (the world
    origin for a static shape 0), or a pure couple whose force acts at the contact point; ``torque_reference``
    says which, and at which pose. The collision pose comes from the collision pass's shape poses
    ``shape_world``, the pose after the step from ``body_q`` (read only for ``_TORQUE_ABOUT_STATE_COM``).
    """
    c = wp.tid()
    if c >= contact_count[0]:
        return
    shape0 = contact_shape0[c]
    shape1 = contact_shape1[c]
    if shape0 < 0 or shape1 < 0:
        return
    if shape_sensor[shape0] < 0 and shape_sensor[shape1] < 0:
        return
    body0 = shape_body[shape0]
    x0 = _body_world(shape_world, shape_transform, shape_body, shape0)
    x1 = _body_world(shape_world, shape_transform, shape_body, shape1)
    f0 = wp.spatial_top(contact_f[c])
    # moment of the wrench on body 0 about the world origin
    reference = wp.vec3(0.0)
    if torque_reference == _TORQUE_IS_COUPLE:
        reference = 0.5 * (
            contact_surface_point(x0, contact_point0[c], contact_offset0[c])
            + contact_surface_point(x1, contact_point1[c], contact_offset1[c])
        )
    elif body0 >= 0:
        if torque_reference == _TORQUE_ABOUT_STATE_COM:
            reference = wp.transform_point(body_q[body0], body_com[body0])
        else:
            reference = wp.transform_point(x0, body_com[body0])
    moment = wp.spatial_bottom(contact_f[c]) + wp.cross(reference, f0)
    for side in range(2):
        pad = shape0
        other = shape1
        sign = 1.0
        if side == 1:
            pad = shape1
            other = shape0
            sign = -1.0
        s = shape_sensor[pad]
        if s < 0:
            continue
        k = _counterpart_slot(counterparts, s, other)
        if k < 0:
            continue
        x = world_to_image[s]
        origin = wp.transform_get_translation(wp.transform_inverse(x))
        wp.atomic_add(slot_force, s, k, wp.transform_vector(x, sign * f0))
        wp.atomic_add(slot_torque, s, k, wp.transform_vector(x, sign * (moment - wp.cross(origin, f0))))


@wp.func
def _pixel_center(r: int, c: int, rows: int, cols: int, half_extent: wp.vec2) -> wp.vec2:
    return wp.vec2(
        -half_extent[0] + (float(c) + 0.5) * 2.0 * half_extent[0] / float(cols),
        -half_extent[1] + (float(r) + 0.5) * 2.0 * half_extent[1] / float(rows),
    )


@wp.func
def _pixel_point(
    slot_normal_force: wp.array4d[wp.float32],
    slot_moment: wp.array4d[wp.vec2],
    s: int,
    k: int,
    r: int,
    c: int,
    half_extent: wp.vec2,
) -> wp.vec2:
    """Where a pixel's normal force acts: its centre, or with ``slot_moment`` the force's centroid in the pixel."""
    rows = slot_normal_force.shape[2]
    cols = slot_normal_force.shape[3]
    x = _pixel_center(r, c, rows, cols, half_extent)
    if slot_moment.shape[0] > 0:
        fn = slot_normal_force[s, k, r, c]
        if fn > 0.0:
            # kept inside the pixel, in case faces of opposite sign nearly cancel in it
            h = wp.vec2(half_extent[0] / float(cols), half_extent[1] / float(rows))
            m = slot_moment[s, k, r, c] / fn
            x = wp.vec2(wp.clamp(m[0], x[0] - h[0], x[0] + h[0]), wp.clamp(m[1], x[1] - h[1], x[1] + h[1]))
    return x


@wp.kernel(enable_backward=False)
def _slot_moments_kernel(
    slot_normal_force: wp.array4d[wp.float32],
    slot_moment: wp.array4d[wp.vec2],
    half_extent: wp.vec2,
    # outputs
    moments: wp.array2d[wp.vec3],
):
    """Accumulate sum(fn), sum(fn u) and sum(fn v) per sensor and counterpart."""
    s, k, r, c = wp.tid()
    fn = wp.max(slot_normal_force[s, k, r, c], 0.0)
    if fn > 0.0:
        x = _pixel_point(slot_normal_force, slot_moment, s, k, r, c, half_extent)
        wp.atomic_add(moments, s, k, wp.vec3(fn, fn * x[0], fn * x[1]))


@wp.kernel(enable_backward=False)
def _center_of_pressure_kernel(
    moments: wp.array2d[wp.vec3],
    # outputs
    center_of_pressure: wp.array2d[wp.vec2],
    normal_force: wp.array2d[wp.float32],
):
    s, k = wp.tid()
    m = moments[s, k]
    cop = wp.vec2(0.0)
    if m[0] > 0.0:
        cop = wp.vec2(m[1] / m[0], m[2] / m[0])
    center_of_pressure[s, k] = cop
    normal_force[s, k] = m[0]


@wp.kernel(enable_backward=False)
def _polar_moment_kernel(
    slot_normal_force: wp.array4d[wp.float32],
    slot_moment: wp.array4d[wp.vec2],
    center_of_pressure: wp.array2d[wp.vec2],
    half_extent: wp.vec2,
    # outputs
    polar_moment: wp.array2d[wp.float32],
):
    """Accumulate sum(fn |x - c|^2) about each counterpart's centre of pressure (a second pass, no cancellation)."""
    s, k, r, c = wp.tid()
    fn = wp.max(slot_normal_force[s, k, r, c], 0.0)
    if fn > 0.0:
        d = _pixel_point(slot_normal_force, slot_moment, s, k, r, c, half_extent) - center_of_pressure[s, k]
        wp.atomic_add(polar_moment, s, k, fn * wp.dot(d, d))


@wp.kernel(enable_backward=False)
def _slot_coefficients_kernel(
    normal_force: wp.array2d[wp.float32],
    center_of_pressure: wp.array2d[wp.vec2],
    polar_moment: wp.array2d[wp.float32],
    slot_force: wp.array2d[wp.vec3],
    slot_torque: wp.array2d[wp.vec3],
    min_polar_moment_per_force: float,
    slot_field_force: wp.array2d[wp.float32],
    min_field_share: float,
    # outputs
    normal_torque: wp.array2d[wp.float32],
    coefficients: wp.array2d[wp.vec4],
):
    """Per sensor and counterpart: the shear and pressure coefficients of a pixel's normal force fn.

    Translation ``fn / w * F_t``, rotation ``fn * M_n / J * z x (x - c)``, normal ``fn * (-F_n / w)``. All
    are zero when the field's normal force is below ``min_field_share`` of the solver's.
    """
    s, k = wp.tid()
    w = normal_force[s, k]
    cop = center_of_pressure[s, k]
    j = polar_moment[s, k]
    f = slot_force[s, k]
    t = slot_torque[s, k]
    # torque about the normal through the centre of pressure
    mn = t[2] - (cop[0] * f[1] - cop[1] * f[0])
    normal_torque[s, k] = mn
    q = wp.vec4(0.0)
    if w > 0.0 and slot_field_force[s, k] >= min_field_share * wp.max(-f[2], 0.0):
        q = wp.vec4(f[0] / w, f[1] / w, 0.0, -f[2] / w)
        # A pressure spot narrower than a fraction of a pixel cannot carry a torque.
        if j > min_polar_moment_per_force * w:
            q[2] = mn / j
    coefficients[s, k] = q


@wp.kernel(enable_backward=False)
def _pixels_kernel(
    slot_normal_force: wp.array4d[wp.float32],
    slot_moment: wp.array4d[wp.vec2],
    center_of_pressure: wp.array2d[wp.vec2],
    coefficients: wp.array2d[wp.vec4],
    half_extent: wp.vec2,
    inv_pixel_area: float,
    # outputs
    pressure: wp.array3d[wp.float32],
    solver_pressure: wp.array3d[wp.float32],
    shear: wp.array3d[wp.vec2],
):
    s, r, c = wp.tid()
    p = float(0.0)
    ps = float(0.0)
    t = wp.vec2(0.0)
    for k in range(slot_normal_force.shape[1]):
        fn = wp.max(slot_normal_force[s, k, r, c], 0.0)
        if fn > 0.0:
            q = coefficients[s, k]
            d = _pixel_point(slot_normal_force, slot_moment, s, k, r, c, half_extent) - center_of_pressure[s, k]
            p += fn
            ps += q[3] * fn
            t += fn * wp.vec2(q[0], q[1]) + (fn * q[2]) * wp.vec2(-d[1], d[0])
    pressure[s, r, c] = p * inv_pixel_area
    solver_pressure[s, r, c] = ps * inv_pixel_area
    shear[s, r, c] = t * inv_pixel_area


class SensorHydroelasticTactile:
    """Pressure and shear images of hydroelastic sensor pads, from the collision pipeline's contact surface.

    .. experimental::

    Each sensor is a hydroelastic shape (a pad) with a rectangular image on one of
    its faces. The image frame is ``image_xform`` in the pad shape's frame: origin at
    the image centre, x along image columns, y along image rows, z the outward
    normal of the sensing face. Every :meth:`update` rasterizes the contact-surface
    faces of the last collision pass, before contact reduction
    (:meth:`~newton.geometry.HydroelasticSDF.get_pressure_faces`), between the pad
    and each of its counterparts: the normal component of each face's hydroelastic
    force, ``area * pressure``, is spread onto the pixels (see ``footprint`` below), so
    the image integrates to the hydroelastic normal force on the pad, apart from faces
    outside the image (:attr:`outside_force`).

    Outputs, for ``S`` sensors and ``H x W`` pixels (``resolution``):

    - :attr:`pressure`: compressive normal traction of the hydroelastic pressure
      field. It does not depend on the solver. Its magnitude is physical only when
      the solver's contact force follows the pressure field (a compliant contact
      law).
    - :attr:`solver_pressure`: per counterpart, :attr:`pressure` scaled so it
      integrates to the solver's normal force from that counterpart. When only part
      of a counterpart's faces lie inside the image, its whole solver force is put
      on the inside part.
    - :attr:`shear`: tangential traction. Per counterpart, the solver's tangential
      force on the pad and its torque about the pad normal through that
      counterpart's centre of pressure ``c`` are distributed over that
      counterpart's pressure image, ``t_i A = fn_i / w F_t + fn_i (M_n / J) z x (r_i - c)``
      with ``fn_i`` the pixel's normal force, ``w = sum(fn_i)`` and
      ``J = sum(fn_i |r_i - c|^2)``, ``r_i`` the pixel's centre (with ``footprint="area"``
      the centroid of its normal force); the counterparts' images are summed. Each
      counterpart's part integrates to its friction force and normal torque. This
      is a rigid-traction model: it does not resolve stick and slip zones within a
      patch. When a counterpart's pressure spot is narrower than about a tenth of a
      pixel (``J`` below ``0.01 * w * pixel_area``), its normal torque cannot be
      represented and is dropped from :attr:`shear`; it stays in
      :attr:`counterpart_normal_torque`.

    The images show a contact only when the pressure field carries its load, which
    needs a contact law that lets the pads penetrate: with
    :class:`~newton.solvers.SolverSteel`, ``contact_compliance=True`` and a ``kh`` soft
    enough for the load. Under a law that keeps the penetration near zero (SolverSteel's
    default), :attr:`pressure` is empty or covers only a sliver of the true contact area,
    with a magnitude far below the load. Scaling such a sliver to the solver's force
    would put the whole load on a few faces, so a counterpart's part of
    :attr:`solver_pressure` and :attr:`shear` stays zero when the field's normal force
    from that counterpart (all its faces, inside the image or not) is below
    ``min_field_share`` (default 10 %) of the solver's normal force from it. The solver
    outputs per counterpart are still reported. To check a contact, compare
    :attr:`counterpart_normal_force` (the field in the image) with
    :attr:`counterpart_solver_force`; a pad with solver force but no field force
    carries load the images cannot show.

    How a face reaches the pixels is set by ``footprint``:

    - ``"centroid"`` (default): each face's normal force is splatted bilinearly at its
      centroid. Keep the pixels no smaller than the SDF voxels, else the images get
      spiky, although their totals and centres of pressure stay right. A face whose
      centroid lies outside the image goes wholly to :attr:`outside_force`.
    - ``"area"``: each face's penetrating part is projected onto the image plane and
      clipped to every pixel it covers; a pixel receives the face's normal force times
      the share of the projected area inside it, so the image is the pressure field
      integrated over each pixel, also for pixels finer than the SDF voxels. The part
      of a face beyond the image edge goes to :attr:`outside_force`. Each pixel also
      keeps the centroid of its force, which places the centres of pressure, polar
      moments and :attr:`shear` below the pixel size. Needs
      ``HydroelasticSDF.Config(output_pressure_face_vertices=True)``; costs a second
      per-pixel buffer and one closed-form boundary integral per covered pixel and face.

    In both modes each face's force is the pipeline's ``area * pressure``, so the
    image (plus :attr:`outside_force`) integrates to the hydroelastic force on the pad.

    Only solver contacts between the pad and a counterpart enter the solver
    outputs; contacts with other shapes, or with counterparts whose faces miss the
    image, do not move the image (they stay in the per-counterpart arrays).
    Solvers differ in what the torque part of ``contact_f`` means, and the sensor
    detects the solver behind the observables. Most write the torque of the contact
    force about the centre of mass ``com`` of shape 0's body (the world origin for a
    static shape 0), the convention in :ref:`solver_observables`, and the sensor takes
    the moment about its image origin as ``tau + (com - origin) x f``. They differ in
    the pose of that centre of mass, which moves during the step:

    - :class:`~newton.solvers.SolverMuJoCo` and :class:`~newton.solvers.SolverKamino`
      use the step's input pose, the pose of the collision pass. Other solvers are
      read the same way.
    - :class:`~newton.solvers.SolverVBD` evaluates the wrench at its final iterate, and
      :class:`~newton.solvers.SolverXPBD` sums it over its iterates, which end there.
      For these two, :meth:`update` reads ``com`` from the state the step wrote, so
      ``state`` is then required.
    - :class:`~newton.solvers.SolverSteel` writes a pure couple (zero, or the rolling
      and spin friction couple of free-body contacts, or the contact-torsion friction
      couple) with the force acting at the contact point. The sensor takes
      ``tau + (p - origin) x f``, with ``p`` the midpoint of the two effective surface
      points at the collision pose, as in :class:`~newton.sensors.SensorContact`.

    For SolverVBD and SolverXPBD on a moving body, the force then acts at the contact
    point where the step left the body, and the image shows the collision pose. When
    that point moves by ``d`` in the step, :attr:`counterpart_normal_torque` includes
    about ``d x f``.

    :class:`~newton.sensors.SensorTactile` searches the pressure balance along each
    taxel's normal and reports the skin's normal deformation [m] without a contact
    surface or solver; this sensor instead consumes the faces the collision
    pipeline already generated and the solver's contact forces and reports
    tractions [Pa] that integrate to contact forces, so the two differ in inputs,
    cost and outputs and are separate classes.

    The image frame and the contact points use the shape poses of the last collision
    pass (:attr:`~newton.geometry.HydroelasticSDF.PressureFaceData.shape_transform`),
    the poses at which the faces were written. Solvers such as
    :class:`~newton.solvers.SolverVBD` and :class:`~newton.solvers.SolverXPBD` change
    the body poses of their input state during a step, so reading the pads' poses
    from a state after the step would shift the image. The state passed to
    :meth:`update` does not move the image; it serves only the torque reference above.

    Memory: the per-counterpart images take ``4 * S * C * H * W`` bytes (``12 * S * C * H * W``
    with ``footprint="area"``), with ``C`` the
    largest number of counterparts of one sensor (every hydroelastic shape the
    pipeline can pair with the pad, per world, unless ``counterpart_shapes``
    restricts it); ``max_counterparts`` turns an unexpectedly large ``C`` into an
    error. Each face and contact searches its sensor's ``C`` counterparts, and each
    pixel sums over them.

    The face buffer has a fixed capacity; faces past it are dropped from the
    images. :attr:`face_count` above :attr:`face_capacity` marks an overflow (the
    pipeline also warns periodically); raise
    ``HydroelasticSDF.Config.pressure_face_buffer_fraction`` to make room. The images are
    summed with float atomics, so on GPU they are not bit-reproducible from run to
    run, also with a deterministic collision pipeline.

    Example:

        .. code-block:: python

            config = newton.geometry.HydroelasticSDF.Config(output_pressure_faces=True)
            pipeline = newton.CollisionPipeline(model, sdf_hydroelastic_config=config)
            sensor = SensorHydroelasticTactile(
                model,
                pipeline,
                "*/pad",
                image_xform=wp.transform((0.0, 0.0, 0.005), wp.quat_identity()),
                resolution=(32, 32),
                extent=(0.024, 0.024),
            )
            observables = solver.observables(kinds=sensor.solver_observable_kinds, contacts=contacts)

            # each step: collide, step, then read the sensor (images at the collision poses)
            pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, dt, observables=observables)
            sensor.update(state_1, contacts, observables=observables)
            state_0, state_1 = state_1, state_0
            pressure = sensor.pressure.numpy()  # (S, 32, 32) [Pa]
    """

    solver_observable_kinds = frozenset({SolverBase.ObservableKind.CONTACT_F})
    """Solver observables :meth:`update` reads for :attr:`shear` and :attr:`solver_pressure`.

    .. experimental::

        The solver observable API may change while additional observables are migrated to it.
    """

    def __init__(
        self,
        model: Model,
        collision_pipeline: CollisionPipeline,
        sensing_shapes: str | list[str] | re.Pattern[str] | list[int],
        *,
        image_xform: Any,
        resolution: tuple[int, int],
        extent: tuple[float, float],
        counterpart_shapes: str | list[str] | re.Pattern[str] | list[int] | None = None,
        max_counterparts: int | None = None,
        max_depth: float = 0.005,
        min_field_share: float = 0.1,
        footprint: str = "centroid",
    ):
        """Initialize SensorHydroelasticTactile.

        Args:
            model: The finalized model.
            collision_pipeline: Pipeline whose hydroelastic stage keeps pressure faces
                (``HydroelasticSDF.Config(output_pressure_faces=True)``).
            sensing_shapes: Hydroelastic pad shapes, one image each. Glob pattern, list of
                glob patterns, compiled regular expression, or list of shape indices.
            image_xform: Image frame in each pad shape's frame: one transform for all
                sensors (a :class:`warp.transform` or 7 floats ``(px, py, pz, qx, qy, qz, qw)``)
                or one per sensor.
            resolution: Image size ``(rows, cols)``.
            extent: Imaged size ``(width along image x, height along image y)`` [m].
            counterpart_shapes: Optional pattern or list of shape indices restricting the
                objects a sensor reads; by default every hydroelastic shape the pipeline
                pairs with the pad.
            max_counterparts: Optional upper bound on the counterparts of one sensor;
                construction fails if a sensor has more.
            max_depth: Faces farther than this from the image plane, along its normal, are
                ignored [m].
            min_field_share: Smallest share of the solver's normal force from a
                counterpart that the pressure field must carry for that counterpart to
                enter :attr:`solver_pressure` and :attr:`shear`, in [0, 1]. Zero keeps
                every counterpart with any field force.
            footprint: ``"centroid"`` splats each face at its centroid; ``"area"``
                spreads it over the pixels its penetrating part covers (see the class
                description).

        Raises:
            ValueError: If the pipeline belongs to another model or keeps no pressure
                faces, no or duplicate sensing shapes match, a sensing shape is not
                hydroelastic, a sensor has more than ``max_counterparts`` counterparts,
                ``max_depth`` is negative, ``min_field_share`` is outside [0, 1],
                ``footprint`` is unknown or is ``"area"`` without face vertices, or
                ``image_xform``, ``resolution`` or ``extent`` are malformed.
        """
        if getattr(collision_pipeline, "model", None) is not model:
            raise ValueError("The collision pipeline must belong to the sensor's model")
        hydro = getattr(collision_pipeline, "hydroelastic_sdf", None)
        if hydro is None or hydro.get_pressure_faces() is None:
            raise ValueError("SensorHydroelasticTactile needs HydroelasticSDF.Config(output_pressure_faces=True)")
        if footprint not in ("centroid", "area"):
            raise ValueError(f"footprint must be 'centroid' or 'area', got {footprint!r}")
        if footprint == "area" and hydro.get_pressure_faces().vertex is None:
            raise ValueError("footprint='area' needs HydroelasticSDF.Config(output_pressure_face_vertices=True)")
        shapes = [int(s) for s in match_labels(model.shape_label, sensing_shapes)]
        if not shapes:
            raise ValueError(f"No sensing shapes matched {sensing_shapes!r}")
        if len(set(shapes)) != len(shapes):
            raise ValueError("sensing_shapes contains duplicates")
        if min(shapes) < 0 or max(shapes) >= model.shape_count:
            raise ValueError(f"sensing_shapes indices must be in [0, {model.shape_count})")
        flags = model.shape_flags.numpy()
        for s in shapes:
            if not (int(flags[s]) & int(ShapeFlags.HYDROELASTIC)):
                raise ValueError(f"Sensing shape {s} is not hydroelastic")
        S = len(shapes)
        xforms = np.asarray(image_xform, dtype=np.float32)
        if xforms.shape == (7,):
            xforms = np.tile(xforms, (S, 1))
        if xforms.shape != (S, 7):
            raise ValueError(f"image_xform must be one transform or {S} transforms, got shape {xforms.shape}")
        rows, cols = (int(x) for x in resolution)
        if rows < 1 or cols < 1:
            raise ValueError(f"resolution must be positive, got {resolution!r}")
        width, height = (float(x) for x in extent)
        if not (width > 0.0 and height > 0.0):
            raise ValueError(f"extent must be positive, got {extent!r}")
        if not float(max_depth) >= 0.0:
            raise ValueError(f"max_depth must be non-negative, got {max_depth!r}")
        if not 0.0 <= float(min_field_share) <= 1.0:  # also rejects NaN
            raise ValueError(f"min_field_share must be in [0, 1], got {min_field_share!r}")
        table = _hydroelastic_counterpart_table(model, collision_pipeline, shapes, counterpart_shapes)
        counterpart_count = int(np.max(np.sum(table >= 0, axis=1))) if table.size else 0
        if max_counterparts is not None and counterpart_count > int(max_counterparts):
            raise ValueError(
                f"A sensor has {counterpart_count} counterpart shapes, more than max_counterparts={max_counterparts}; "
                "restrict them with counterpart_shapes"
            )

        self._model = model
        self._hydro = hydro
        self._device = model.device
        self.sensing_indices = shapes
        """Shape index of each sensor, matching the first axis of the outputs."""
        self.sensor_count = S
        """Number of sensors ``S``."""
        self.resolution = (rows, cols)
        """Image size ``(rows, cols)``."""
        self.extent = (width, height)
        """Imaged size ``(width, height)`` [m]."""
        self.pixel_area = width * height / (rows * cols)
        """Area of one pixel [m²]."""
        self.max_depth = float(max_depth)
        """Largest distance [m] of a rasterized face from the image plane."""
        self.min_field_share = float(min_field_share)
        """Smallest share of a counterpart's solver normal force the field must carry for the scaled images."""
        self.footprint = footprint
        """How faces reach the pixels: ``"centroid"`` or ``"area"``."""
        shape_sensor = np.full(model.shape_count, -1, np.int32)
        shape_sensor[shapes] = np.arange(S, dtype=np.int32)
        C = table.shape[1]
        with wp.ScopedDevice(self._device):
            self._sensing_shapes = wp.array(shapes, dtype=wp.int32)
            self._shape_sensor = wp.array(shape_sensor, dtype=wp.int32)
            self._image_xform = wp.array(xforms, dtype=wp.transform)
            self._world_to_image = wp.zeros(S, dtype=wp.transform)
            self._slot_normal_force = wp.zeros((S, C, rows, cols), dtype=wp.float32)
            # first moment of each pixel's normal force about the image origin, only with footprint="area"
            moment_shape = (S, C, rows, cols) if footprint == "area" else (0, 0, 0, 0)
            self._slot_moment = wp.zeros(moment_shape, dtype=wp.vec2)
            self._moments = wp.zeros((S, C), dtype=wp.vec3)
            self._slot_field_force = wp.zeros((S, C), dtype=wp.float32)
            self._coefficients = wp.zeros((S, C), dtype=wp.vec4)
            self.counterparts = wp.array(table, dtype=wp.int32)
            """Counterpart shape of each slot, ``-1`` for an empty slot, shape ``(S, C)``, dtype ``int32``."""
            self.pressure = wp.zeros((S, rows, cols), dtype=wp.float32)
            """Hydroelastic contact pressure [Pa], shape ``(S, H, W)``, dtype ``float32``."""
            self.solver_pressure = wp.zeros((S, rows, cols), dtype=wp.float32)
            """Pressure scaled per counterpart to the solver's normal force [Pa], shape ``(S, H, W)``, dtype
            ``float32``."""
            self.shear = wp.zeros((S, rows, cols), dtype=wp.vec2)
            """Tangential traction on the pad along image x and y [Pa], shape ``(S, H, W)``, dtype ``vec2``."""
            self.outside_force = wp.zeros(S, dtype=wp.vec3)
            """Hydroelastic force on each pad from counterpart faces outside its image, image frame [N], shape
            ``(S,)``, dtype ``vec3``."""
            self.counterpart_normal_force = wp.zeros((S, C), dtype=wp.float32)
            """Hydroelastic normal force on the pad in the image per counterpart [N], shape ``(S, C)``."""
            self.counterpart_center_of_pressure = wp.zeros((S, C), dtype=wp.vec2)
            """Centre of pressure per counterpart in the image frame [m], shape ``(S, C)``, dtype ``vec2``."""
            self.counterpart_polar_moment = wp.zeros((S, C), dtype=wp.float32)
            """Normal-force-weighted polar moment about the centre of pressure [N·m²], shape ``(S, C)``."""
            self.counterpart_solver_force = wp.zeros((S, C), dtype=wp.vec3)
            """Solver contact force on the pad per counterpart, image frame [N], shape ``(S, C)``, dtype ``vec3``."""
            self.counterpart_solver_torque = wp.zeros((S, C), dtype=wp.vec3)
            """Solver contact torque on the pad per counterpart about the image origin, image frame [N·m], shape
            ``(S, C)``, dtype ``vec3``."""
            self.counterpart_normal_torque = wp.zeros((S, C), dtype=wp.float32)
            """Solver torque about the pad normal through the counterpart's centre of pressure [N·m], shape
            ``(S, C)``."""

    @property
    def face_count(self) -> wp.array:
        """Faces generated by the last collision pass, shape ``(1,)``, dtype ``int32``; above
        :attr:`face_capacity` the excess faces were dropped."""
        return self._hydro.get_pressure_faces().count

    @property
    def face_capacity(self) -> int:
        """Capacity of the pipeline's pressure-face buffer."""
        return self._hydro.get_pressure_faces().capacity

    def update(
        self,
        state: State | None = None,
        contacts: Contacts | None = None,
        *,
        observables: SolverBase.Observables | None = None,
    ) -> None:
        """Rasterize the last collision pass onto the pad images.

        Performs no host synchronization.

        Args:
            state: The state the solver step wrote. The images do not depend on it: the
                pad and body poses are those of the last collision pass, kept with its
                faces. It is read only to translate the contact torques of
                :class:`~newton.solvers.SolverVBD` and :class:`~newton.solvers.SolverXPBD`,
                which are about the body centres of mass after the step, and is then
                required. Otherwise it is not read and may be None.
            contacts: The contacts of that pass, required with ``observables``.
            observables: Solver observables with
                :attr:`~newton.solvers.SolverBase.Observables.contact_f` for ``contacts``.
                Without them, :attr:`shear`, :attr:`solver_pressure` and the solver
                outputs are zero.

        Raises:
            ValueError: If ``observables`` belong to a different model, carry no
                contact forces, or were produced with a different ``contacts``
                instance, if only one of ``contacts`` and ``observables`` is given,
                or if ``state`` is None while the solver's contact torques need it.
        """
        contact_f = None
        torque_reference = int(_TORQUE_ABOUT_COLLISION_COM)
        body_q = None
        if observables is not None or contacts is not None:
            if observables is None or contacts is None:
                raise ValueError("Pass both contacts and observables, or neither.")
            if observables.model is not self._model:
                raise ValueError("Solver observables must belong to the sensor's model.")
            contact_f = observables.contact_f
            if contact_f is None:
                raise ValueError(
                    "SensorHydroelasticTactile requires contact-force solver observables. Request "
                    "SolverBase.ObservableKind.CONTACT_F and pass the SolverBase.Observables to update()."
                )
            if observables.contacts is not contacts:
                raise ValueError(
                    "Contact solver observables were produced with a different Contacts instance; "
                    "pass the Contacts used by the step that produced them."
                )
            torque_reference = _contact_torque_reference(observables)
            if torque_reference == int(_TORQUE_ABOUT_STATE_COM) and self._model.body_count > 0:
                if state is None:
                    raise ValueError(
                        f"{type(observables._solver).__name__} reports contact torques about the body centres of "
                        "mass after the step; pass the state that step wrote to update()."
                    )
                body_q = state.body_q
        model = self._model
        faces = self._hydro.get_pressure_faces()
        S, C = self.counterparts.shape
        rows, cols = self.resolution
        half = wp.vec2(0.5 * self.extent[0], 0.5 * self.extent[1])
        d = self._device
        for array in (
            self._slot_normal_force,
            self._slot_moment,
            self._moments,
            self._slot_field_force,
            self.outside_force,
            self.counterpart_polar_moment,
        ):
            array.zero_()
        self.counterpart_solver_force.zero_()
        self.counterpart_solver_torque.zero_()
        wp.launch(
            _image_frames_kernel,
            dim=S,
            inputs=[faces.shape_transform, self._sensing_shapes, self._image_xform],
            outputs=[self._world_to_image],
            device=d,
        )
        if self.footprint == "area":
            wp.launch(
                _raster_faces_kernel,
                dim=min(faces.capacity, int(_RASTER_GRID)),
                inputs=[
                    faces.count,
                    faces.capacity,
                    faces.point,
                    faces.normal,
                    faces.area,
                    faces.pressure,
                    faces.shape_pair,
                    faces.vertex,
                    faces.vertex_separation,
                    self._shape_sensor,
                    self.counterparts,
                    self._world_to_image,
                    half,
                    self.max_depth,
                ],
                outputs=[self._slot_normal_force, self._slot_moment, self.outside_force, self._slot_field_force],
                device=d,
            )
        else:
            wp.launch(
                _splat_faces_kernel,
                dim=min(faces.capacity, int(_SPLAT_GRID)),
                inputs=[
                    faces.count,
                    faces.capacity,
                    faces.point,
                    faces.normal,
                    faces.area,
                    faces.pressure,
                    faces.shape_pair,
                    self._shape_sensor,
                    self.counterparts,
                    self._world_to_image,
                    half,
                    self.max_depth,
                ],
                outputs=[self._slot_normal_force, self.outside_force, self._slot_field_force],
                device=d,
            )
        if contact_f is not None:
            wp.launch(
                _solver_wrench_kernel,
                dim=contacts.rigid_contact_max,
                inputs=[
                    contacts.rigid_contact_count,
                    contacts.rigid_contact_shape0,
                    contacts.rigid_contact_shape1,
                    contacts.rigid_contact_point0,
                    contacts.rigid_contact_point1,
                    contacts.rigid_contact_offset0,
                    contacts.rigid_contact_offset1,
                    contact_f,
                    torque_reference,
                    faces.shape_transform,
                    model.shape_transform,
                    body_q,
                    model.body_com,
                    model.shape_body,
                    self._shape_sensor,
                    self.counterparts,
                    self._world_to_image,
                ],
                outputs=[self.counterpart_solver_force, self.counterpart_solver_torque],
                device=d,
            )
        wp.launch(
            _slot_moments_kernel,
            dim=(S, C, rows, cols),
            inputs=[self._slot_normal_force, self._slot_moment, half],
            outputs=[self._moments],
            device=d,
        )
        wp.launch(
            _center_of_pressure_kernel,
            dim=(S, C),
            inputs=[self._moments],
            outputs=[self.counterpart_center_of_pressure, self.counterpart_normal_force],
            device=d,
        )
        wp.launch(
            _polar_moment_kernel,
            dim=(S, C, rows, cols),
            inputs=[self._slot_normal_force, self._slot_moment, self.counterpart_center_of_pressure, half],
            outputs=[self.counterpart_polar_moment],
            device=d,
        )
        wp.launch(
            _slot_coefficients_kernel,
            dim=(S, C),
            inputs=[
                self.counterpart_normal_force,
                self.counterpart_center_of_pressure,
                self.counterpart_polar_moment,
                self.counterpart_solver_force,
                self.counterpart_solver_torque,
                0.01 * self.pixel_area,
                self._slot_field_force,
                self.min_field_share,
            ],
            outputs=[self.counterpart_normal_torque, self._coefficients],
            device=d,
        )
        wp.launch(
            _pixels_kernel,
            dim=(S, rows, cols),
            inputs=[
                self._slot_normal_force,
                self._slot_moment,
                self.counterpart_center_of_pressure,
                self._coefficients,
                half,
                1.0 / self.pixel_area,
            ],
            outputs=[self.pressure, self.solver_pressure, self.shear],
            device=d,
        )
