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


def _contact_torque_is_couple(observables: SolverBase.Observables) -> bool:
    """Whether the solver behind ``observables`` reports ``contact_f`` torques as pure couples.

    The documented convention is the torque about the centre of mass of shape 0's body; SolverSteel documents
    a couple instead (docs/concepts/solver_observables.rst).
    """
    from ..solvers.steel.solver_steel import SolverSteel  # noqa: PLC0415

    return isinstance(observables._solver, SolverSteel)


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
    torque_is_couple: int,
    shape_world: wp.array[wp.transform],
    shape_transform: wp.array[wp.transform],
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
    origin for a static shape 0), or, with ``torque_is_couple``, a pure couple whose force acts at the contact
    point. Body poses are those of the collision pass, recovered from its shape poses ``shape_world``.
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
    if torque_is_couple != 0:
        reference = 0.5 * (
            contact_surface_point(x0, contact_point0[c], contact_offset0[c])
            + contact_surface_point(x1, contact_point1[c], contact_offset1[c])
        )
    elif body0 >= 0:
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


@wp.kernel(enable_backward=False)
def _slot_moments_kernel(
    slot_normal_force: wp.array4d[wp.float32],
    half_extent: wp.vec2,
    # outputs
    moments: wp.array2d[wp.vec3],
):
    """Accumulate sum(fn), sum(fn u) and sum(fn v) per sensor and counterpart."""
    s, k, r, c = wp.tid()
    fn = wp.max(slot_normal_force[s, k, r, c], 0.0)
    if fn > 0.0:
        x = _pixel_center(r, c, slot_normal_force.shape[2], slot_normal_force.shape[3], half_extent)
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
    center_of_pressure: wp.array2d[wp.vec2],
    half_extent: wp.vec2,
    # outputs
    polar_moment: wp.array2d[wp.float32],
):
    """Accumulate sum(fn |x - c|^2) about each counterpart's centre of pressure (a second pass, no cancellation)."""
    s, k, r, c = wp.tid()
    fn = wp.max(slot_normal_force[s, k, r, c], 0.0)
    if fn > 0.0:
        d = _pixel_center(r, c, slot_normal_force.shape[2], slot_normal_force.shape[3], half_extent)
        d = d - center_of_pressure[s, k]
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
    x = _pixel_center(r, c, pressure.shape[1], pressure.shape[2], half_extent)
    p = float(0.0)
    ps = float(0.0)
    t = wp.vec2(0.0)
    for k in range(slot_normal_force.shape[1]):
        fn = wp.max(slot_normal_force[s, k, r, c], 0.0)
        if fn > 0.0:
            q = coefficients[s, k]
            d = x - center_of_pressure[s, k]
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
    force, ``area * pressure``, is splatted bilinearly onto pixel centres, so the
    image integrates to the hydroelastic normal force on the pad, apart from faces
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
      ``J = sum(fn_i |r_i - c|^2)``; the counterparts' images are summed. Each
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

    Keep the pixels no smaller than the SDF voxels: each face is splatted at its
    centroid, so finer pixels make the images spiky, although their totals stay right.

    Only solver contacts between the pad and a counterpart enter the solver
    outputs; contacts with other shapes, or with counterparts whose faces miss the
    image, do not move the image (they stay in the per-counterpart arrays).
    Solvers differ in what the torque part of ``contact_f`` means.
    :class:`~newton.solvers.SolverMuJoCo` and :class:`~newton.solvers.SolverKamino`,
    and :class:`~newton.solvers.SolverVBD` by its documentation, write the torque of the
    contact force about the centre of mass of shape 0's body (the world origin for a
    static shape 0), the convention in :ref:`solver_observables`; the sensor takes the
    moment about its image origin as ``tau + (com - origin) x f``.
    :class:`~newton.solvers.SolverSteel` writes a pure couple instead (zero, or the
    rolling and spin friction couple of free-body contacts) with the force acting at
    the contact point; the sensor detects that solver and takes
    ``tau + (p - origin) x f``, with ``p`` the midpoint of the two effective surface
    points as in :class:`~newton.sensors.SensorContact`. Other solvers are read with
    the documented convention.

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
    from a state after the step would shift the image.

    Memory: the per-counterpart images take ``4 * S * C * H * W`` bytes, with ``C`` the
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

            # each step: collide, step, then read the sensor (at the collision poses)
            pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, dt, observables=observables)
            sensor.update(contacts=contacts, observables=observables)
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

        Raises:
            ValueError: If the pipeline belongs to another model or keeps no pressure
                faces, no or duplicate sensing shapes match, a sensing shape is not
                hydroelastic, a sensor has more than ``max_counterparts`` counterparts,
                ``max_depth`` is negative, ``min_field_share`` is outside [0, 1], or
                ``image_xform``, ``resolution`` or ``extent`` are malformed.
        """
        if getattr(collision_pipeline, "model", None) is not model:
            raise ValueError("The collision pipeline must belong to the sensor's model")
        hydro = getattr(collision_pipeline, "hydroelastic_sdf", None)
        if hydro is None or hydro.get_pressure_faces() is None:
            raise ValueError("SensorHydroelasticTactile needs HydroelasticSDF.Config(output_pressure_faces=True)")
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
        shape_sensor = np.full(model.shape_count, -1, np.int32)
        shape_sensor[shapes] = np.arange(S, dtype=np.int32)
        C = table.shape[1]
        with wp.ScopedDevice(self._device):
            self._sensing_shapes = wp.array(shapes, dtype=wp.int32)
            self._shape_sensor = wp.array(shape_sensor, dtype=wp.int32)
            self._image_xform = wp.array(xforms, dtype=wp.transform)
            self._world_to_image = wp.zeros(S, dtype=wp.transform)
            self._slot_normal_force = wp.zeros((S, C, rows, cols), dtype=wp.float32)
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
            state: Not read. The pad and body poses are those of the last collision
                pass, kept with its faces, so any state (or None) gives the same images.
            contacts: The contacts of that pass, required with ``observables``.
            observables: Solver observables with
                :attr:`~newton.solvers.SolverBase.Observables.contact_f` for ``contacts``.
                Without them, :attr:`shear`, :attr:`solver_pressure` and the solver
                outputs are zero.

        Raises:
            ValueError: If ``observables`` belong to a different model, carry no
                contact forces, or were produced with a different ``contacts``
                instance, or if only one of ``contacts`` and ``observables`` is given.
        """
        contact_f = None
        torque_is_couple = 0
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
            torque_is_couple = int(_contact_torque_is_couple(observables))
        model = self._model
        faces = self._hydro.get_pressure_faces()
        S, C = self.counterparts.shape
        rows, cols = self.resolution
        half = wp.vec2(0.5 * self.extent[0], 0.5 * self.extent[1])
        d = self._device
        for array in (
            self._slot_normal_force,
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
                    torque_is_couple,
                    faces.shape_transform,
                    model.shape_transform,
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
            inputs=[self._slot_normal_force, half],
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
            inputs=[self._slot_normal_force, self.counterpart_center_of_pressure, half],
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
                self.counterpart_center_of_pressure,
                self._coefficients,
                half,
                1.0 / self.pixel_area,
            ],
            outputs=[self.pressure, self.solver_pressure, self.shear],
            device=d,
        )
