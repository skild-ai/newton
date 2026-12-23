# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for the hydroelastic pressure and shear images of SensorHydroelasticTactile."""

import math
import unittest

import numpy as np
import warp as wp

import newton
from newton._src.sensors import sensor_hydroelastic_tactile as tactile_kernels
from newton.geometry import HydroelasticSDF
from newton.sensors import SensorHydroelasticTactile
from newton.solvers import SolverSteel
from newton.tests.unittest_utils import add_function_test, get_selected_cuda_test_devices, get_test_devices

RADIUS = 0.006
PAD_TOP = wp.transform((0.0, 0.0, 0.005), wp.quat_identity())  # image frame on the pad's top face


def _shape_config(kh):
    return newton.ModelBuilder.ShapeConfig(
        density=1000.0,
        mu=0.8,
        is_hydroelastic=True,
        kh=kh,
        gap=0.002,
        sdf_max_resolution=64,
        sdf_narrow_band_range=(-0.01, 0.01),
        sdf_padding=0.005,
    )


def _pad(builder, cfg, x=0.0):
    """A fixed 30 x 30 x 10 mm pad with its top face at z = 0."""
    return builder.add_shape_box(
        -1, xform=wp.transform((x, 0.0, -0.005), wp.quat_identity()), hx=0.015, hy=0.015, hz=0.005, cfg=cfg
    )


def _pipeline(model, **config):
    return newton.CollisionPipeline(
        model,
        rigid_contact_max=4096,
        sdf_hydroelastic_config=HydroelasticSDF.Config(reduce_contacts=True, **config),
    )


def _sphere_scene(device, kh=1.0e10, pads=(0.0,)):
    """One pad per entry of ``pads`` (x offsets [m]), each with a sphere touching it from above."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    cfg = _shape_config(kh)
    shapes = []
    for x in pads:
        shapes.append(_pad(builder, cfg, x))
        body = builder.add_body(xform=wp.transform((x, 0.0, RADIUS), wp.quat_identity()))
        builder.add_shape_sphere(body, radius=RADIUS, cfg=cfg)
    return builder.finalize(device=device), shapes


def _press(model, state, depth, offsets=None):
    q = state.body_q.numpy()
    for b in range(model.body_count):
        q[b, 2] = RADIUS - depth
        if offsets is not None:
            q[b, :2] += offsets[b]
    state.body_q.assign(q)


def _face_force_z(pipeline):
    faces = pipeline.hydroelastic_sdf.get_pressure_faces()
    count = min(int(faces.count.numpy()[0]), faces.capacity)
    force = faces.area.numpy()[:count, None] * faces.pressure.numpy()[:count, None] * faces.normal.numpy()[:count]
    return float(force[:, 2].sum())


def test_pressure_image_matches_face_sum_and_analytic(test, device):
    """Without a solver, each image integrates to its pad's face force and to the linear-law force."""
    kh, depth = 1.0e10, 5.0e-4
    model, pads = _sphere_scene(device, kh, pads=(-0.02, 0.02))
    pipeline = _pipeline(model, output_pressure_faces=True)
    # The pad is the second shape of each sphere-box pair; the second sensor's image is rotated by 90 degrees.
    rotated = wp.transform((0.0, 0.0, 0.005), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.5 * math.pi))
    sensor = SensorHydroelasticTactile(
        model, pipeline, pads, image_xform=[PAD_TOP, rotated], resolution=(32, 32), extent=(0.024, 0.024)
    )
    contacts = pipeline.contacts()
    state = model.state()
    _press(model, state, depth, offsets=np.array([[0.0, 0.0], [0.003, 0.0]]))
    pipeline.collide(state, contacts)
    sensor.update(state)

    test.assertLessEqual(int(sensor.face_count.numpy()[0]), sensor.face_capacity)
    images = sensor.pressure.numpy().sum(axis=(1, 2)) * sensor.pixel_area
    # Linear law: p = kh/2 * (depth - r^2 / 2R) over the contact disk, F = pi kh/2 R depth^2.
    analytic = math.pi * 0.5 * kh * RADIUS * depth**2
    np.testing.assert_allclose(images, analytic, rtol=0.1)
    np.testing.assert_allclose(images.sum(), _face_force_z(pipeline), rtol=1.0e-3)
    np.testing.assert_allclose(sensor.counterpart_normal_force.numpy().sum(axis=1), images, rtol=1.0e-5)
    # Shapes: pad 0, sphere 1, pad 2, sphere 3; each pad also pairs with the far sphere, which does not touch it.
    counterparts = sensor.counterparts.numpy()
    cops = sensor.counterpart_center_of_pressure.numpy()
    cop = [cops[s, int(np.flatnonzero(counterparts[s] == sphere)[0])] for s, sphere in ((0, 1), (1, 3))]
    np.testing.assert_allclose(cop[0], [0.0, 0.0], atol=1.0e-4)
    # The second sphere sits 3 mm along world x, which is the rotated image's -y axis.
    np.testing.assert_allclose(cop[1], [0.0, -0.003], atol=1.0e-4)
    np.testing.assert_array_equal(sensor.outside_force.numpy(), 0.0)
    np.testing.assert_array_equal(sensor.shear.numpy(), 0.0)


def test_faces_outside_the_image_and_overflow(test, device):
    """Report the force of faces outside the image, and a face count above the buffer capacity."""
    model, pads = _sphere_scene(device)
    pipeline = _pipeline(model, output_pressure_faces=True)
    sensor = SensorHydroelasticTactile(
        model, pipeline, pads, image_xform=PAD_TOP, resolution=(8, 8), extent=(0.003, 0.003)
    )
    contacts = pipeline.contacts()
    state = model.state()
    _press(model, state, 5.0e-4)
    pipeline.collide(state, contacts)
    sensor.update(state)
    image = sensor.pressure.numpy().sum() * sensor.pixel_area
    outside = -sensor.outside_force.numpy()[0, 2]
    test.assertGreater(outside, 0.1 * image)
    np.testing.assert_allclose(image + outside, _face_force_z(pipeline), rtol=1.0e-3)

    # A face buffer below the generated face count (the 64-face minimum) reports the overflow.
    small = _pipeline(model, output_pressure_faces=True, pressure_face_buffer_fraction=1.0e-9)
    sensor = SensorHydroelasticTactile(
        model, small, pads, image_xform=PAD_TOP, resolution=(8, 8), extent=(0.024, 0.024)
    )
    test.assertEqual(sensor.face_capacity, 64)
    small.collide(state, small.contacts())
    sensor.update(state)
    test.assertGreater(int(sensor.face_count.numpy()[0]), sensor.face_capacity)


def test_images_carry_each_counterparts_solver_wrench(test, device):
    """Two cubes dragged in opposite directions, one twisted: each shear part carries its cube's friction."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    cfg = _shape_config(1.0e8)
    pad = _pad(builder, cfg)
    for x in (-0.007, 0.007):
        body = builder.add_body(xform=wp.transform((x, 0.0, 0.005), wp.quat_identity()))
        builder.add_shape_box(body, hx=0.004, hy=0.004, hz=0.005, cfg=cfg)
        # heavy cubes settle where the field balances the load
        builder.body_mass[body] = 1.0
        builder.body_inv_mass[body] = 1.0
        builder.body_inertia[body] = wp.mat33(np.eye(3) * 1.0e-4)
        builder.body_inv_inertia[body] = wp.mat33(np.eye(3) * 1.0e4)
    model = builder.finalize(device=device)
    pipeline = _pipeline(
        model, output_pressure_faces=True, speculative_stiffness=HydroelasticSDF.SpeculativeStiffness.PATCH
    )
    solver = SolverSteel(model, contact_compliance=True, friction_anchor_beta=0.0, free_body_constraint_max=8192)
    contacts = pipeline.contacts()
    sensor = SensorHydroelasticTactile(
        model, pipeline, [pad], image_xform=PAD_TOP, resolution=(28, 28), extent=(0.028, 0.028)
    )
    # The same images without the field-share rule.
    ungated = SensorHydroelasticTactile(
        model, pipeline, [pad], image_xform=PAD_TOP, resolution=(28, 28), extent=(0.028, 0.028), min_field_share=0.0
    )
    observables = solver.observables(kinds=sensor.solver_observable_kinds, contacts=contacts)
    states = [model.state(), model.state()]
    control = model.control()
    wrench = np.zeros((2, 6), np.float32)
    steps, window = 360, 60
    drags = []
    for step in range(steps):
        ramp = min(1.0, 3.0 * step / steps)
        wrench[0] = [0.5 * ramp, 0.0, -5.0 * ramp, 0.0, 0.0, 0.0]
        wrench[1] = [-0.5 * ramp, 0.0, -5.0 * ramp, 0.0, 0.0, 0.003 * ramp]
        states[0].body_f.assign(wrench)
        pipeline.collide(states[0], contacts)
        solver.step(states[0], states[1], control, contacts, 1.0 / 240.0, observables=observables)
        if step >= steps - window:
            sensor.update(states[0], contacts, observables=observables)
            drags.append(sensor.counterpart_solver_force.numpy()[0, :, 0].copy())
        if step < steps - 1:
            states.reverse()
    ungated.update(states[0], contacts, observables=observables)

    with test.assertRaisesRegex(ValueError, "contacts"):
        sensor.update(states[0], None, observables=observables)
    with test.assertRaisesRegex(ValueError, "different Contacts"):
        sensor.update(states[0], pipeline.contacts(), observables=observables)

    area = sensor.pixel_area
    counterparts = sensor.counterparts.numpy()[0]
    slots = [int(np.flatnonzero(counterparts == shape)[0]) for shape in (1, 2)]
    force = sensor.counterpart_solver_force.numpy()[0]
    # The cubes still bounce on the soft pad, so one step's drag can dip through zero. Averaged over the last
    # quarter second, while the pushes act, each cube's friction carries its push: the first cube is pushed along
    # +x, so its drag on the pad points along +x, and the second cube's along -x.
    test.assertTrue(np.all(force[slots, 2] < -1.0))
    mean_drag = np.mean(drags, axis=0)[slots]
    test.assertGreater(mean_drag[0], 0.0)
    test.assertLess(mean_drag[1], 0.0)
    np.testing.assert_allclose(mean_drag, [0.5, -0.5], rtol=0.15)
    # The field carries the load here, so the field-share rule leaves the images as they are (up to the order of
    # the float atomics).
    for name in ("pressure", "solver_pressure", "shear"):
        image, reference = getattr(sensor, name).numpy(), getattr(ungated, name).numpy()
        test.assertGreater(np.abs(reference).max(), 0.0, msg=name)
        np.testing.assert_allclose(image, reference, rtol=1.0e-4, atol=1.0e-5 * np.abs(reference).max(), err_msg=name)
    # Left half of the image is the first cube's, right half the second's.
    shear = sensor.shear.numpy()[0]
    half = shear.shape[1] // 2
    left = shear[:, :half].sum(axis=(0, 1)) * area
    right = shear[:, half:].sum(axis=(0, 1)) * area
    np.testing.assert_allclose(left, force[slots[0], :2], rtol=1.0e-3, atol=1.0e-4)
    np.testing.assert_allclose(right, force[slots[1], :2], rtol=1.0e-3, atol=1.0e-4)
    # The twisted cube's torque about its centre of pressure is in its half of the shear image.
    cop = sensor.counterpart_center_of_pressure.numpy()[0, slots[1]]
    rows, cols = sensor.resolution
    u = -0.014 + (np.arange(cols) + 0.5) * 0.028 / cols
    v = -0.014 + (np.arange(rows) + 0.5) * 0.028 / rows
    du, dv = np.meshgrid(u - cop[0], v - cop[1])
    torque = ((du * shear[:, :, 1] - dv * shear[:, :, 0])[:, half:]).sum() * area
    normal_torque = sensor.counterpart_normal_torque.numpy()[0, slots[1]]
    test.assertGreater(abs(normal_torque), 1.0e-3)
    np.testing.assert_allclose(torque, normal_torque, rtol=1.0e-3, atol=1.0e-6)
    # The scaled pressure carries each cube's solver normal force. How close the field itself comes depends on the
    # contact law and its speculative stiffness, so only its presence is checked here.
    pressure = sensor.pressure.numpy()[0]
    scaled = sensor.solver_pressure.numpy()[0]
    normal = -force[slots, 2]
    np.testing.assert_allclose([scaled[:, :half].sum() * area, scaled[:, half:].sum() * area], normal, rtol=1.0e-3)
    test.assertTrue(np.all([pressure[:, :half].sum() > 0.0, pressure[:, half:].sum() > 0.0]))


def test_pressure_faces_off_by_default(test, device):
    """Allocate no face buffers by default, reject the sensor, and leave the contacts unchanged when enabled."""
    model, pads = _sphere_scene(device, kh=1.0e8)
    deterministic = wp.DeterministicMode.RUN_TO_RUN
    off = newton.CollisionPipeline(model, rigid_contact_max=4096, deterministic=deterministic)
    on = newton.CollisionPipeline(
        model,
        rigid_contact_max=4096,
        deterministic=deterministic,
        sdf_hydroelastic_config=HydroelasticSDF.Config(output_pressure_faces=True),
    )
    with_vertices = newton.CollisionPipeline(
        model,
        rigid_contact_max=4096,
        deterministic=deterministic,
        sdf_hydroelastic_config=HydroelasticSDF.Config(output_pressure_faces=True, output_pressure_face_vertices=True),
    )
    test.assertIsNone(off.hydroelastic_sdf.get_pressure_faces())
    # Nothing is allocated for the faces with the option off, the counter included.
    for name in ("count", "point", "normal", "area", "pressure", "shape_pair", "shape_transform"):
        test.assertEqual(getattr(off.hydroelastic_sdf, f"_pressure_face_{name}").size, 0, msg=name)
    with test.assertRaisesRegex(ValueError, "output_pressure_faces"):
        SensorHydroelasticTactile(model, off, pads, image_xform=PAD_TOP, resolution=(8, 8), extent=(0.024, 0.024))
    with test.assertRaisesRegex(ValueError, "image_xform"):
        SensorHydroelasticTactile(
            model, on, pads, image_xform=[PAD_TOP, PAD_TOP], resolution=(8, 8), extent=(0.02, 0.02)
        )
    for bad in (-0.1, 1.5, float("nan")):
        with test.assertRaisesRegex(ValueError, "min_field_share"):
            SensorHydroelasticTactile(
                model, on, pads, image_xform=PAD_TOP, resolution=(8, 8), extent=(0.02, 0.02), min_field_share=bad
            )

    state = model.state()
    _press(model, state, 3.0e-4)
    results = []
    for pipeline in (off, on, with_vertices):
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)
        count = int(contacts.rigid_contact_count.numpy()[0])
        names = ("rigid_contact_point0", "rigid_contact_normal", "rigid_contact_stiffness")
        results.append({name: getattr(contacts, name).numpy()[:count] for name in names})
    for name, values in results[0].items():
        np.testing.assert_array_equal(values, results[1][name], err_msg=name)
        np.testing.assert_array_equal(values, results[2][name], err_msg=name)


def test_torque_of_a_pressure_spot_narrower_than_a_pixel(test, device):
    """Drop the torque of a spot narrower than a pixel without dividing by a vanishing polar moment."""
    rows = cols = 8
    half = wp.vec2(0.004, 0.004)  # 1 mm pixels
    pixel_area = 1.0e-6
    for spread, carries_torque in ((1.0e-7, False), (0.5, True)):
        image = np.zeros((1, 1, rows, cols), np.float32)
        image[0, 0, 5, 6] = 1.0  # off the image centre
        image[0, 0, 5, 7] = spread
        with wp.ScopedDevice(device):
            normal_force = wp.array(image, dtype=wp.float32)
            no_moment = wp.zeros((0, 0, 0, 0), dtype=wp.vec2)  # pixel centres, as with footprint="centroid"
            moments = wp.zeros((1, 1), dtype=wp.vec3)
            cop = wp.zeros((1, 1), dtype=wp.vec2)
            w = wp.zeros((1, 1), dtype=wp.float32)
            j = wp.zeros((1, 1), dtype=wp.float32)
            mn = wp.zeros((1, 1), dtype=wp.float32)
            q = wp.zeros((1, 1), dtype=wp.vec4)
            force = wp.array([[wp.vec3(0.3, 0.1, -1.0)]], dtype=wp.vec3)
            torque = wp.array([[wp.vec3(0.0, 0.0, 0.01)]], dtype=wp.vec3)
            out = [wp.zeros((1, rows, cols), dtype=wp.float32) for _ in range(2)] + [
                wp.zeros((1, rows, cols), dtype=wp.vec2)
            ]
            wp.launch(
                tactile_kernels._slot_moments_kernel, (1, 1, rows, cols), [normal_force, no_moment, half], [moments]
            )
            wp.launch(tactile_kernels._center_of_pressure_kernel, (1, 1), [moments], [cop, w])
            wp.launch(
                tactile_kernels._polar_moment_kernel, (1, 1, rows, cols), [normal_force, no_moment, cop, half], [j]
            )
            field = wp.array([[1.0 + spread]], dtype=wp.float32)
            wp.launch(
                tactile_kernels._slot_coefficients_kernel,
                (1, 1),
                [w, cop, j, force, torque, 0.01 * pixel_area, field, 0.1],
                [mn, q],
            )
            wp.launch(
                tactile_kernels._pixels_kernel,
                (1, rows, cols),
                [normal_force, no_moment, cop, q, half, 1.0 / pixel_area],
                out,
            )
        shear = out[2].numpy()[0]
        test.assertTrue(np.all(np.isfinite(shear)))
        np.testing.assert_allclose(shear.sum(axis=(0, 1)) * pixel_area, [0.3, 0.1], rtol=1.0e-3)
        c = cop.numpy()[0, 0]
        u = -0.004 + (np.arange(cols) + 0.5) * 0.001
        du, dv = np.meshgrid(u - c[0], u - c[1])
        image_torque = (du * shear[:, :, 1] - dv * shear[:, :, 0]).sum() * pixel_area
        # torque about the centre of pressure: 0.01 about the origin minus the moment of the force at c
        expected = 0.01 - (c[0] * 0.1 - c[1] * 0.3)
        np.testing.assert_allclose(mn.numpy()[0, 0], expected, rtol=1.0e-5)
        np.testing.assert_allclose(image_torque, expected if carries_torque else 0.0, rtol=1.0e-3, atol=1.0e-8)


def test_worlds_are_separate(test, device):
    """A pad in one world sees only its own world's indenter."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    cfg = _shape_config(1.0e10)
    pads = []
    for _ in range(2):
        builder.begin_world()
        pads.append(_pad(builder, cfg))
        body = builder.add_body(xform=wp.transform((0.0, 0.0, RADIUS), wp.quat_identity()))
        builder.add_shape_sphere(body, radius=RADIUS, cfg=cfg)
        builder.end_world()
    model = builder.finalize(device=device)
    pipeline = _pipeline(model, output_pressure_faces=True)
    sensor = SensorHydroelasticTactile(
        model, pipeline, pads, image_xform=PAD_TOP, resolution=(16, 16), extent=(0.024, 0.024), max_counterparts=1
    )
    np.testing.assert_array_equal(sensor.counterparts.numpy()[:, 0], [1, 3])
    state = model.state()
    depths = (5.0e-4, 2.5e-4)
    q = state.body_q.numpy()
    q[:, 2] = RADIUS - np.array(depths)
    state.body_q.assign(q)
    pipeline.collide(state, pipeline.contacts())
    sensor.update(state)
    images = sensor.pressure.numpy().sum(axis=(1, 2)) * sensor.pixel_area
    analytic = math.pi * 0.5 * 1.0e10 * RADIUS * np.square(depths)
    np.testing.assert_allclose(images, analytic, rtol=0.1)
    with test.assertRaisesRegex(ValueError, "max_counterparts"):
        SensorHydroelasticTactile(
            model, pipeline, pads, image_xform=PAD_TOP, resolution=(8, 8), extent=(0.02, 0.02), max_counterparts=0
        )


def test_contact_torque_convention_of_a_second_solver(test, device):
    """Read MuJoCo's contact torque about body 0's centre of mass: a twisted cube's torque reaches the pad once."""
    builder = newton.ModelBuilder()
    cfg = _shape_config(1.0e8)
    pad = _pad(builder, cfg)
    body = builder.add_body(xform=wp.transform((0.003, 0.002, 0.005), wp.quat_identity()))
    builder.add_shape_box(body, hx=0.005, hy=0.005, hz=0.005, cfg=cfg)
    builder.body_mass[body] = 1.0
    builder.body_inv_mass[body] = 1.0
    builder.body_inertia[body] = wp.mat33(np.eye(3) * 1.0e-4)
    builder.body_inv_inertia[body] = wp.mat33(np.eye(3) * 1.0e4)
    model = builder.finalize(device=device)
    pipeline = _pipeline(model, output_pressure_faces=True)
    solver = newton.solvers.SolverMuJoCo(model, use_mujoco_contacts=False, nconmax=256, njmax=1536)
    contacts = pipeline.contacts()
    sensor = SensorHydroelasticTactile(
        model, pipeline, [pad], image_xform=PAD_TOP, resolution=(16, 16), extent=(0.028, 0.028)
    )
    observables = solver.observables(kinds=sensor.solver_observable_kinds, contacts=contacts)
    states = [model.state(), model.state()]
    control = model.control()
    twist = 0.002
    wrench = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, twist]], np.float32)
    for step in range(240):
        states[0].body_f.assign(wrench)
        pipeline.collide(states[0], contacts)
        solver.step(states[0], states[1], control, contacts, 1.0 / 240.0, observables=observables)
        if step < 239:
            states.reverse()
    sensor.update(states[0], contacts, observables=observables)
    slot = int(np.flatnonzero(sensor.counterparts.numpy()[0] == 1)[0])
    force = sensor.counterpart_solver_force.numpy()[0, slot]
    weight = float(model.body_mass.numpy()[0]) * 9.81
    np.testing.assert_allclose(-force[2], weight, rtol=0.05)
    # At rest the cube's friction holds the twist, so the pad carries +twist about its normal.
    np.testing.assert_allclose(sensor.counterpart_normal_torque.numpy()[0, slot], twist, rtol=0.1)


def test_images_are_empty_without_penetrating_faces(test, device):
    """Under SolverSteel's default contact law a resting cube barely penetrates: solver load, almost no field."""
    builder = newton.ModelBuilder()
    cfg = _shape_config(1.0e8)
    pad = _pad(builder, cfg)
    body = builder.add_body(xform=wp.transform((0.0, 0.0, 0.005), wp.quat_identity()))
    builder.add_shape_box(body, hx=0.005, hy=0.005, hz=0.005, cfg=cfg)
    builder.body_mass[body] = 1.0
    builder.body_inv_mass[body] = 1.0
    builder.body_inertia[body] = wp.mat33(np.eye(3) * 1.0e-4)
    builder.body_inv_inertia[body] = wp.mat33(np.eye(3) * 1.0e4)
    model = builder.finalize(device=device)
    pipeline = _pipeline(model, output_pressure_faces=True)
    solver = SolverSteel(model)
    contacts = pipeline.contacts()
    sensor = SensorHydroelasticTactile(
        model, pipeline, [pad], image_xform=PAD_TOP, resolution=(16, 16), extent=(0.028, 0.028)
    )
    observables = solver.observables(kinds=sensor.solver_observable_kinds, contacts=contacts)
    states = [model.state(), model.state()]
    control = model.control()
    for step in range(240):
        pipeline.collide(states[0], contacts)
        solver.step(states[0], states[1], control, contacts, 1.0 / 240.0, observables=observables)
        if step < 239:
            states.reverse()
    sensor.update(states[0], contacts, observables=observables)
    slot = int(np.flatnonzero(sensor.counterparts.numpy()[0] == 1)[0])
    weight = 9.81
    # The solver carries the cube's weight while the pressure field carries almost none of it, so the scaled
    # images stay empty: without the field-share rule a few faces with a trace of pressure would carry it all.
    np.testing.assert_allclose(-sensor.counterpart_solver_force.numpy()[0, slot, 2], weight, rtol=0.02)
    test.assertLess(float(sensor.counterpart_normal_force.numpy()[0, slot]), 1.0e-3 * weight)
    test.assertLess(float(sensor.pressure.numpy().sum()) * sensor.pixel_area, 1.0e-3 * weight)
    np.testing.assert_array_equal(sensor.solver_pressure.numpy(), 0.0)
    np.testing.assert_array_equal(sensor.shear.numpy(), 0.0)


def test_pressure_face_buffer_size(test, device):
    """Size the pressure-face buffer as a fraction of the face estimate, with a floor, and only when enabled."""
    kh = wp.zeros(2, dtype=wp.float32, device=device)

    def build(**config):
        return HydroelasticSDF(
            num_shape_pairs=1,
            total_num_tiles=64,
            total_num_active_tiles=8,
            shape_material_kh=kh,
            n_shapes=2,
            config=HydroelasticSDF.Config(**config),
            device=device,
        )

    full = build(output_pressure_faces=True, pressure_face_buffer_fraction=1.0)
    estimate = 2 * full.max_num_iso_voxels
    test.assertEqual(full.get_pressure_faces().capacity, estimate)
    default = build(output_pressure_faces=True)
    test.assertEqual(default.get_pressure_faces().capacity, max(int(0.05 * estimate), 64))
    test.assertEqual(default.get_pressure_faces().point.shape[0], default.get_pressure_faces().capacity)
    test.assertEqual(
        build(output_pressure_faces=True, pressure_face_buffer_fraction=1.0e-9).get_pressure_faces().capacity, 64
    )
    off = build()
    test.assertIsNone(off.get_pressure_faces())
    for name in ("count", "point", "normal", "area", "pressure", "shape_pair", "shape_transform"):
        test.assertEqual(getattr(off, f"_pressure_face_{name}").size, 0, msg=name)
    test.assertEqual(full.get_pressure_faces().count.size, 1)
    test.assertEqual(full.get_pressure_faces().shape_transform.size, 2)
    # Face vertices only on request, sized like the faces.
    test.assertIsNone(default.get_pressure_faces().vertex)
    test.assertIsNone(default.get_pressure_faces().vertex_separation)
    for hydro in (off, default):
        test.assertEqual(hydro._pressure_face_vertex.size, 0)
        test.assertEqual(hydro._pressure_face_vertex_separation.size, 0)
    faces = build(output_pressure_faces=True, output_pressure_face_vertices=True).get_pressure_faces()
    test.assertEqual(faces.vertex.shape, (faces.capacity, 3))
    test.assertEqual(faces.vertex_separation.shape, (faces.capacity,))
    with test.assertRaisesRegex(ValueError, "requires output_pressure_faces"):
        HydroelasticSDF.Config(output_pressure_face_vertices=True)
    for bad in (0.0, 1.5, float("nan")):
        with test.assertRaisesRegex(ValueError, "pressure_face_buffer_fraction"):
            build(output_pressure_faces=True, pressure_face_buffer_fraction=bad)


def test_pinch_images_carry_the_spin_couple(test, device):
    """Two pads pinch a rod off its centre of mass; the pads' normal torques together hold its twist m g d.

    The rod's weight twists it about the grasp axis. Steel holds that twist with contact-torsion spin rows, so
    the images show it only if ``CONTACT_F`` carries the rows' couple.
    """
    mass, offset, grip, dt = 0.05, 0.02, 5.0, 1.0 / 240.0
    cfg = newton.ModelBuilder.ShapeConfig(
        density=0.0,
        mu=0.5,
        kh=1.0e9,
        gap=0.002,
        margin=0.0,
        is_hydroelastic=True,
        sdf_max_resolution=64,
        sdf_narrow_band_range=(-0.01, 0.01),
        sdf_padding=0.005,
        friction_mode=newton.ShapeFrictionMode.SLIDING_TORSIONAL,
    )
    with wp.ScopedDevice(device):
        b = newton.ModelBuilder()
        SolverSteel.register_custom_attributes(b)
        pads = []
        for side in (1.0, -1.0):
            pose = wp.transform((side * 0.0151, 0.0, 0.0), wp.quat_identity())
            link = b.add_link(xform=pose, mass=0.1, inertia=wp.mat33(np.eye(3) * 1.0e-5))
            pads.append(
                b.add_shape_box(
                    link,
                    hx=0.005,
                    hy=0.015,
                    hz=0.015,
                    cfg=cfg,
                    custom_attributes={"steel:min_torsional_patch_radius": 1.0e-4},
                )
            )
            b.add_articulation([b.add_joint_prismatic(parent=-1, child=link, parent_xform=pose, axis=(1.0, 0.0, 0.0))])
        # The rod lies along y: a 10 mm radius capsule with an 80 mm cylinder.
        inertia = np.diag([mass * (3.0e-4 + 0.08**2) / 12.0, 0.5 * mass * 1.0e-4, mass * (3.0e-4 + 0.08**2) / 12.0])
        rod = b.add_body(
            xform=wp.transform((0.0, -offset, 0.0), wp.quat_identity()), mass=mass, inertia=wp.mat33(inertia)
        )
        b.add_shape_capsule(
            rod,
            xform=wp.transform((0.0, 0.0, 0.0), wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), -0.5 * math.pi)),
            radius=0.01,
            half_height=0.04,
            cfg=cfg,
            custom_attributes={"steel:min_torsional_patch_radius": 1.0e-4},
        )
        model = b.finalize()
        pipeline = newton.CollisionPipeline(
            model,
            sdf_hydroelastic_config=HydroelasticSDF.Config(
                output_pressure_faces=True, speculative_stiffness=HydroelasticSDF.SpeculativeStiffness.PATCH
            ),
        )
        contacts = pipeline.contacts()
        solver = SolverSteel(
            model,
            contact_compliance=True,
            friction_anchor_beta=0.0,
            enable_restitution=False,
            iterations=16,
            contact_torsion_device=True,
            articulation_constraint_max=1536,
            free_body_constraint_max=1536,
        )
        turn_z = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.5 * math.pi)
        image = [(-0.005, 0.0, 0.0, *wp.quat_inverse(turn_z)), (0.005, 0.0, 0.0, *turn_z)]
        sensor = SensorHydroelasticTactile(
            model, pipeline, pads, image_xform=np.array(image, np.float32), resolution=(48, 48), extent=(0.03, 0.03)
        )
        observables = solver.observables(kinds=sensor.solver_observable_kinds, contacts=contacts)
        s0, s1, control = model.state(), model.state(), model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
        control.joint_f.assign(np.array([-grip, grip, 0, 0, 0, 0, 0, 0], np.float32))
        torques = []
        for step in range(240):
            pipeline.collide(s0, contacts)
            solver.step(s0, s1, control, contacts, dt, observables=observables)
            sensor.update(s1, contacts, observables=observables)
            s0, s1 = s1, s0
            if step >= 180:
                torques.append(np.abs(sensor.counterpart_normal_torque.numpy().sum(axis=1)).sum())
        rod_z = float(s0.body_q.numpy()[rod, 2])
    test.assertGreater(rod_z, -0.001, "The pads must hold the rod")
    test.assertAlmostEqual(float(np.mean(torques)) / (mass * 9.81 * offset), 1.0, delta=0.05)


def test_image_frame_is_the_collision_pose(test, device):
    """A pad sliding under a fixed sphere: the image uses the collision pose, whatever state update() gets."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    cfg = _shape_config(1.0e10)
    cfg.mu = 0.0  # no friction, so the pad keeps its speed
    body = builder.add_body(xform=wp.transform((0.0, 0.0, -0.005), wp.quat_identity()))
    pad = builder.add_shape_box(body, hx=0.015, hy=0.015, hz=0.005, cfg=cfg)
    # a heavy pad, so the sphere's push barely moves it along the normal
    builder.body_mass[body] = 1.0
    builder.body_inv_mass[body] = 1.0
    builder.body_inertia[body] = wp.mat33(np.eye(3) * 1.0e-4)
    builder.body_inv_inertia[body] = wp.mat33(np.eye(3) * 1.0e4)
    depth, offset = 5.0e-4, 0.002
    sphere_xform = wp.transform((offset, 0.0, RADIUS - depth), wp.quat_identity())
    builder.add_shape_sphere(-1, xform=sphere_xform, radius=RADIUS, cfg=cfg)
    builder.color()
    model = builder.finalize(device=device)
    pipeline = _pipeline(model, output_pressure_faces=True)
    sensor = SensorHydroelasticTactile(
        model, pipeline, [pad], image_xform=PAD_TOP, resolution=(16, 16), extent=(0.016, 0.016)
    )
    contacts = pipeline.contacts()
    state_0, state_1 = model.state(), model.state()
    # 0.25 m/s for 4 ms moves the pad by one 1 mm pixel.
    state_0.body_qd.assign(np.array([[0.25, 0.0, 0.0, 0.0, 0.0, 0.0]], np.float32))
    pipeline.collide(state_0, contacts)
    # SolverVBD can also move the poses of its input state during the step.
    newton.solvers.SolverVBD(model).step(state_0, state_1, None, contacts, 0.004)
    test.assertGreater(abs(float(state_1.body_q.numpy()[0, 0])), 5.0e-4)
    for state in (state_0, state_1, None):
        sensor.update(state)
        # The sphere sits 2 mm along x from the pad centre at the collision pose.
        np.testing.assert_allclose(sensor.counterpart_center_of_pressure.numpy()[0, 0], [offset, 0.0], atol=1.0e-4)
        test.assertGreater(float(sensor.counterpart_normal_force.numpy()[0, 0]), 1.0)


def _moving_pad_torque(test, device, solver_name):
    """Step a sliding, spinning pad once under a fixed sphere; compare the pad's solver torque with the solver's.

    The pad is shape 0 of its contacts, so the sensor translates a torque about the pad's centre of mass, which
    moves by about 1 mm in the step. The solver's torque about the image origin is computed from the contact
    points and forces, at the pose where the solver applies them: after the step for SolverVBD and SolverXPBD,
    at the collision pose for SolverMuJoCo.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    cfg = _shape_config(1.0e10)
    cfg.mu_torsional = 0.0
    cfg.mu_rolling = 0.0
    body = builder.add_body(xform=wp.transform((0.0, 0.0, -0.005), wp.quat_identity()))
    pad = builder.add_shape_box(body, hx=0.015, hy=0.015, hz=0.005, cfg=cfg)
    builder.body_mass[body] = 1.0
    builder.body_inv_mass[body] = 1.0
    builder.body_inertia[body] = wp.mat33(np.eye(3) * 1.0e-4)
    builder.body_inv_inertia[body] = wp.mat33(np.eye(3) * 1.0e4)
    sphere_xform = wp.transform((0.002, 0.0, RADIUS - 5.0e-4), wp.quat_identity())
    sphere = builder.add_shape_sphere(-1, xform=sphere_xform, radius=RADIUS, cfg=cfg)
    builder.color()
    model = builder.finalize(device=device)
    pipeline = _pipeline(model, output_pressure_faces=True)
    contacts = pipeline.contacts()
    if solver_name == "vbd":
        solver = newton.solvers.SolverVBD(model, iterations=4)
    elif solver_name == "xpbd":
        solver = newton.solvers.SolverXPBD(model, iterations=4)
    else:
        solver = newton.solvers.SolverMuJoCo(model, use_mujoco_contacts=False, nconmax=256, njmax=1536)
    sensor = SensorHydroelasticTactile(
        model, pipeline, [pad], image_xform=PAD_TOP, resolution=(16, 16), extent=(0.016, 0.016)
    )
    observables = solver.observables(kinds=sensor.solver_observable_kinds, contacts=contacts)
    state_0, state_1 = model.state(), model.state()
    # 0.25 m/s along x; the spin about z makes the pad slip along y under the sphere, so friction has a y part.
    qd = np.array([0.25, 0.0, 0.0, 0.0, 0.0, 100.0], np.float32)
    state_0.body_qd.assign(qd[None])
    state_0.joint_qd.assign(qd)
    pipeline.collide(state_0, contacts)
    q_collision = state_0.body_q.numpy()[0].copy()
    solver.step(state_0, state_1, None, contacts, 0.004, observables=observables)
    q_after = state_1.body_q.numpy()[0]
    test.assertGreater(abs(q_after[0] - q_collision[0]), 5.0e-4)
    sensor.update(state_1, contacts, observables=observables)

    count = int(contacts.rigid_contact_count.numpy()[0])
    test.assertGreater(count, 0)
    np.testing.assert_array_equal(contacts.rigid_contact_shape0.numpy()[:count], pad)
    np.testing.assert_array_equal(contacts.rigid_contact_shape1.numpy()[:count], sphere)
    force = observables.contact_f.numpy()[:count, :3]  # on the pad

    def surface(q, point):
        x = wp.transform(q[:3], q[3:])
        return np.array([wp.transform_point(x, wp.vec3(*p)) for p in point])

    pad_point = contacts.rigid_contact_point0.numpy()[:count] + contacts.rigid_contact_offset0.numpy()[:count]
    if solver_name == "mujoco":
        # MuJoCo applies the force at the midpoint of the two surface points at the collision pose; the sphere is
        # static, so its points are in world frame.
        sphere_point = contacts.rigid_contact_point1.numpy()[:count] + contacts.rigid_contact_offset1.numpy()[:count]
        applied = 0.5 * (surface(q_collision, pad_point) + sphere_point)
    else:
        applied = surface(q_after, pad_point)
    # At the collision pose the image frame is the world frame.
    np.testing.assert_allclose(q_collision, [0.0, 0.0, -0.005, 0.0, 0.0, 0.0, 1.0], atol=1.0e-7)
    expected = np.cross(applied, force).sum(axis=0)
    np.testing.assert_allclose(sensor.counterpart_solver_force.numpy()[0, 0], force.sum(axis=0), rtol=1.0e-5)
    torque = sensor.counterpart_solver_torque.numpy()[0, 0]
    test.assertGreater(abs(expected[2]), 1.0e-4)
    # SolverXPBD sums its torque over iterates that end at the pose after the step, so it matches only closely.
    # The torque about the centre of mass at the collision pose is off by about a third here.
    atol = (0.03 if solver_name == "xpbd" else 1.0e-3) * np.abs(expected).max()
    np.testing.assert_allclose(torque, expected, rtol=0.02, atol=atol)

    # SolverVBD and SolverXPBD need the state their step wrote.
    if solver_name != "mujoco":
        with test.assertRaisesRegex(ValueError, "state"):
            sensor.update(None, contacts, observables=observables)


def test_moving_body_torque_uses_the_solvers_reference(test, device):
    """Translate SolverVBD's and SolverXPBD's contact torques about the centre of mass after the step."""
    for solver_name in ("vbd", "xpbd"):
        with test.subTest(solver=solver_name):
            _moving_pad_torque(test, device, solver_name)


def test_moving_body_torque_of_mujoco(test, device):
    """Translate SolverMuJoCo's contact torques about the centre of mass at the collision pose."""
    _moving_pad_torque(test, device, "mujoco")


def test_scaled_images_need_a_share_of_the_solver_force(test, device):
    """Keep a counterpart's solver_pressure and shear at zero when its field carries too little of the solver force."""
    rows = cols = 4
    half = wp.vec2(0.002, 0.002)  # 1 mm pixels
    pixel_area = 1.0e-6
    image = np.zeros((1, 1, rows, cols), np.float32)
    image[0, 0, 1:3, 1:3] = 0.01  # 0.04 N in the image
    for field_force, share, kept in ((0.04, 0.1, False), (0.2, 0.1, True), (0.04, 0.0, True), (0.1, 0.1, True)):
        with wp.ScopedDevice(device):
            normal_force = wp.array(image, dtype=wp.float32)
            no_moment = wp.zeros((0, 0, 0, 0), dtype=wp.vec2)  # pixel centres, as with footprint="centroid"
            moments = wp.zeros((1, 1), dtype=wp.vec3)
            cop = wp.zeros((1, 1), dtype=wp.vec2)
            w = wp.zeros((1, 1), dtype=wp.float32)
            j = wp.zeros((1, 1), dtype=wp.float32)
            mn = wp.zeros((1, 1), dtype=wp.float32)
            q = wp.zeros((1, 1), dtype=wp.vec4)
            # the solver presses the pad with 1 N and drags it with 0.3 N
            force = wp.array([[wp.vec3(0.3, 0.0, -1.0)]], dtype=wp.vec3)
            torque = wp.zeros((1, 1), dtype=wp.vec3)
            field = wp.array([[field_force]], dtype=wp.float32)
            out = [wp.zeros((1, rows, cols), dtype=wp.float32) for _ in range(2)] + [
                wp.zeros((1, rows, cols), dtype=wp.vec2)
            ]
            wp.launch(
                tactile_kernels._slot_moments_kernel, (1, 1, rows, cols), [normal_force, no_moment, half], [moments]
            )
            wp.launch(tactile_kernels._center_of_pressure_kernel, (1, 1), [moments], [cop, w])
            wp.launch(
                tactile_kernels._polar_moment_kernel, (1, 1, rows, cols), [normal_force, no_moment, cop, half], [j]
            )
            wp.launch(
                tactile_kernels._slot_coefficients_kernel,
                (1, 1),
                [w, cop, j, force, torque, 0.01 * pixel_area, field, share],
                [mn, q],
            )
            wp.launch(
                tactile_kernels._pixels_kernel,
                (1, rows, cols),
                [normal_force, no_moment, cop, q, half, 1.0 / pixel_area],
                out,
            )
        pressure, solver_pressure, shear = (a.numpy()[0] for a in out)
        np.testing.assert_allclose(pressure.sum() * pixel_area, 0.04, rtol=1.0e-5)
        if kept:
            np.testing.assert_allclose(solver_pressure.sum() * pixel_area, 1.0, rtol=1.0e-5)
            np.testing.assert_allclose(shear.sum(axis=(0, 1)) * pixel_area, [0.3, 0.0], rtol=1.0e-5, atol=1.0e-7)
        else:
            np.testing.assert_array_equal(solver_pressure, 0.0)
            np.testing.assert_array_equal(shear, 0.0)


def test_field_force_counts_faces_outside_the_image(test, device):
    """Sum each counterpart's field force over all its faces, also those outside the image."""
    with wp.ScopedDevice(device):
        # Two faces of pair (1, 0) pressing pad 0 along -z: one in the image, one 5 mm beside it.
        point = wp.array([wp.vec3(0.0, 0.0, 0.0), wp.vec3(0.005, 0.0, 0.0)], dtype=wp.vec3f)
        normal = wp.array([wp.vec3(0.0, 0.0, -1.0)] * 2, dtype=wp.vec3f)
        area = wp.array([1.0e-6, 1.0e-6], dtype=wp.float32)
        pressure = wp.array([1.0e5, 3.0e5], dtype=wp.float32)
        pair = wp.array([wp.vec2i(1, 0)] * 2, dtype=wp.vec2i)
        image = wp.zeros((1, 1, 4, 4), dtype=wp.float32)
        outside = wp.zeros(1, dtype=wp.vec3)
        field = wp.zeros((1, 1), dtype=wp.float32)
        wp.launch(
            tactile_kernels._splat_faces_kernel,
            2,
            [
                wp.array([2], dtype=wp.int32),
                2,
                point,
                normal,
                area,
                pressure,
                pair,
                wp.array([0, -1], dtype=wp.int32),
                wp.array([[1]], dtype=wp.int32),
                wp.array([wp.transform_identity()], dtype=wp.transform),
                wp.vec2(0.002, 0.002),
                0.005,
            ],
            [image, outside, field],
        )
    np.testing.assert_allclose(image.numpy().sum(), 0.1, rtol=1.0e-6)
    np.testing.assert_allclose(outside.numpy()[0], [0.0, 0.0, -0.3], rtol=1.0e-6)
    np.testing.assert_allclose(field.numpy()[0, 0], 0.4, rtol=1.0e-6)


def test_pipeline_must_belong_to_the_model(test, device):
    """Reject a pipeline built for another model, also one with the same shape indices."""

    def build():
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_shape_box(-1, hx=0.015, hy=0.015, hz=0.005, label="pad")
        body = builder.add_body()
        builder.add_shape_sphere(body, radius=RADIUS)
        return builder.finalize(device=device)

    model, other = build(), build()
    pipeline = newton.CollisionPipeline(other)
    with test.assertRaisesRegex(ValueError, "belong to the sensor's model"):
        SensorHydroelasticTactile(model, pipeline, [0], image_xform=PAD_TOP, resolution=(8, 8), extent=(0.02, 0.02))
    # The pipeline of the sensor's own model passes this check and fails on the missing faces.
    with test.assertRaisesRegex(ValueError, "output_pressure_faces"):
        SensorHydroelasticTactile(
            model, newton.CollisionPipeline(model), [0], image_xform=PAD_TOP, resolution=(8, 8), extent=(0.02, 0.02)
        )


def _penetrating_polygon(vertices, separation):
    """Part of a triangle where the separation, linear over it, is negative (float64)."""
    out = []
    for a in range(3):
        b = (a + 1) % 3
        if separation[a] < 0.0:
            out.append(vertices[a])
        if (separation[a] < 0.0) != (separation[b] < 0.0):
            t = separation[a] / (separation[a] - separation[b])
            out.append(vertices[a] + t * (vertices[b] - vertices[a]))
    return np.array(out)


def _clip(polygon, axis, bound, sign):
    out = []
    for i in range(len(polygon)):
        p, q = polygon[i], polygon[(i + 1) % len(polygon)]
        a, b = sign * (p[axis] - bound), sign * (q[axis] - bound)
        if a >= 0.0:
            out.append(p)
        if (a >= 0.0) != (b >= 0.0):
            out.append(p + a / (a - b) * (q - p))
    return np.array(out)


def _area_centroid(polygon):
    if len(polygon) < 3:
        return 0.0, np.zeros(2)
    x, y = polygon[:, 0], polygon[:, 1]
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    area = 0.5 * cross.sum()
    if area == 0.0:
        return 0.0, np.zeros(2)
    centroid = np.array([((x + np.roll(x, -1)) * cross).sum(), ((y + np.roll(y, -1)) * cross).sum()]) / (6.0 * area)
    return abs(area), centroid


def _raster_reference(vertices, separation, fn, half, rows, cols):
    """Reference area raster of one face in float64: each pixel's force and first moment, and the force outside."""
    polygon = _penetrating_polygon(vertices, separation)[:, :2]
    area, _ = _area_centroid(polygon)
    image = np.zeros((rows, cols))
    moment = np.zeros((rows, cols, 2))
    pixel = 2.0 * np.asarray(half) / (cols, rows)
    for r in range(rows):
        for c in range(cols):
            piece = polygon
            for axis, lo in ((0, -half[0] + c * pixel[0]), (1, -half[1] + r * pixel[1])):
                piece = _clip(piece, axis, lo, 1.0)
                if len(piece):
                    piece = _clip(piece, axis, lo + pixel[axis], -1.0)
            a, centroid = _area_centroid(piece) if len(piece) >= 3 else (0.0, None)
            if a > 0.0:
                image[r, c] = fn * a / area
                moment[r, c] = fn * a / area * centroid
    return image, moment, fn - image.sum()


def _launch_raster(device, vertices, separation, fn, half, rows, cols):
    """Rasterize faces pressing pad 0 (shape pair (0, 1), normal +z, so a face's normal force on the pad is +fn)."""
    n = len(fn)
    vertices = np.asarray(vertices, np.float32)
    area = np.array(
        [
            _area_centroid(_penetrating_polygon(v.astype(np.float64), np.asarray(s, np.float64))[:, :2])[0]
            for v, s in zip(vertices, separation, strict=True)
        ],
        np.float32,
    )
    with wp.ScopedDevice(device):
        image = wp.zeros((1, 1, rows, cols), dtype=wp.float32)
        moment = wp.zeros((1, 1, rows, cols), dtype=wp.vec2)
        outside = wp.zeros(1, dtype=wp.vec3)
        field = wp.zeros((1, 1), dtype=wp.float32)
        wp.launch(
            tactile_kernels._raster_faces_kernel,
            n,
            [
                wp.array([n], dtype=wp.int32),
                n,
                wp.array(vertices.mean(axis=1), dtype=wp.vec3f),
                wp.array([wp.vec3(0.0, 0.0, 1.0)] * n, dtype=wp.vec3f),
                wp.array(area, dtype=wp.float32),
                wp.array(np.asarray(fn, np.float32) / area, dtype=wp.float32),
                wp.array([wp.vec2i(0, 1)] * n, dtype=wp.vec2i),
                wp.array(vertices, dtype=wp.vec3f),
                wp.array(np.asarray(separation, np.float32), dtype=wp.vec3f),
                wp.array([0, -1], dtype=wp.int32),
                wp.array([[1]], dtype=wp.int32),
                wp.array([wp.transform_identity()], dtype=wp.transform),
                wp.vec2(*half),
                0.005,
            ],
            [image, moment, outside, field],
        )
    return image.numpy()[0, 0], moment.numpy()[0, 0], -outside.numpy()[0, 2], field.numpy()[0, 0]


def test_area_footprint_is_the_exact_pixel_coverage(test, device):
    """Spread each face's force over the pixels its penetrating part covers, the rest outside the image."""
    # 1 mm pixels, then 0.125 mm pixels, where each face covers tens to hundreds of pixels. The sliver is only
    # rasterized on the coarse pixels: in float32 its area is known to about 1e-4 of itself.
    for rows, cols, face_count in ((6, 8, 5), (48, 64, 4)):
        _check_area_footprint_coverage(test, device, rows, cols, face_count)


def _check_area_footprint_coverage(test, device, rows, cols, face_count):
    half = (0.004, 0.003)
    faces = [
        # (vertices [m], vertex separations [m], normal force [N])
        ([[-0.0031, -0.0022, 0.0], [0.0004, -0.0017, 0.0], [-0.0012, 0.0013, 0.0]], [-1.0e-4] * 3, 0.5),
        # partly penetrating: one vertex out, so the penetrating part is a quadrilateral
        ([[0.0002, 0.0001, 0.0], [0.0031, 0.0006, 0.0], [0.0011, 0.0024, 0.0]], [-2.0e-4, -1.0e-4, 3.0e-4], 0.3),
        # across the image's +x edge
        ([[0.0029, -0.0021, 0.0], [0.0052, -0.0016, 0.0], [0.0035, -0.0004, 0.0]], [-1.0e-4] * 3, 0.2),
        # inside one pixel
        ([[-0.0007, 0.0012, 0.0], [-0.0002, 0.0014, 0.0], [-0.0005, 0.0019, 0.0]], [-1.0e-4] * 3, 0.1),
        # a sliver much thinner than a pixel, along a diagonal
        ([[-0.0035, 0.0026, 0.0], [0.0001, -0.0009, 0.0], [-0.00349, 0.00261, 0.0]], [-1.0e-4] * 3, 0.05),
    ]
    faces = faces[:face_count]
    vertices = np.array([f[0] for f in faces])
    separation = np.array([f[1] for f in faces])
    fn = np.array([f[2] for f in faces])
    image, moment, outside, field = _launch_raster(device, vertices, separation, fn, half, rows, cols)
    reference = np.zeros((rows, cols))
    reference_moment = np.zeros((rows, cols, 2))
    reference_outside = 0.0
    for v, s, f in zip(vertices, separation, fn, strict=True):
        im, m, out = _raster_reference(v, s, f, half, rows, cols)
        reference += im
        reference_moment += m
        reference_outside += out
    np.testing.assert_allclose(image, reference, rtol=1.0e-4, atol=1.0e-5 * np.abs(reference).max())
    # moments about the image centre cancel near it, so compare them against their scale
    np.testing.assert_allclose(moment, reference_moment, rtol=1.0e-4, atol=1.0e-4 * np.abs(reference_moment).max())
    np.testing.assert_allclose(outside, reference_outside, rtol=1.0e-4)
    # Conservative: the image and the outside part sum to the faces' force, also with a face across the edge.
    test.assertGreater(outside, 0.05)
    # float32: about 1e-7 of a face's force per covered pixel
    np.testing.assert_allclose(image.sum() + outside, fn.sum(), rtol=1.0e-6 if rows < 10 else 1.0e-5)
    np.testing.assert_allclose(field, fn.sum(), rtol=1.0e-6)
    if face_count == 5:
        # The sliver spreads over the pixels along its diagonal instead of landing on one.
        sliver, _, _ = _raster_reference(vertices[4], separation[4], fn[4], half, rows, cols)
        test.assertGreater(int((sliver > 0.0).sum()), 3)


def test_area_footprint_partial_face_orderings(test, device):
    """Clip one or two penetrating vertices in each cyclic position and both windings."""
    half = (0.004, 0.003)
    vertices = np.array([[0.0002, 0.0001, 0.0], [0.0031, 0.0006, 0.0], [0.0011, 0.0024, 0.0]])
    for sign in (1, -1):
        separation = sign * np.array([-2.0e-4, -1.0e-4, 3.0e-4])
        for winding in (1, -1):
            for shift in range(3):
                order = np.roll(np.arange(3)[::winding], shift)
                v, s = vertices[order], separation[order]
                with test.subTest(sign=sign, winding=winding, shift=shift):
                    image, moment, _, _ = _launch_raster(device, v[None], s[None], np.array([0.3]), half, 6, 8)
                    ref, ref_moment, _ = _raster_reference(v, s, 0.3, half, 6, 8)
                    np.testing.assert_allclose(image, ref, rtol=1.0e-4, atol=1.0e-5 * np.abs(ref).max())
                    np.testing.assert_allclose(moment, ref_moment, rtol=1.0e-4, atol=1.0e-4 * np.abs(ref_moment).max())


def test_area_footprint_moves_smoothly_across_pixels(test, device):
    """Move a face across a pixel boundary: the pixel forces change continuously and the centre of pressure is exact."""
    rows, cols, half = 4, 4, wp.vec2(0.002, 0.002)  # 1 mm pixels
    triangle = np.array([[-0.0003, -0.0002, 0.0], [0.0004, -0.0001, 0.0], [0.0, 0.0005, 0.0]])
    shifts = np.linspace(0.0, 0.002, 41)
    images, cops = [], []
    for dx in shifts:
        vertices = [triangle + np.array([dx - 0.001, 0.0003, 0.0])]
        image, moment, outside, _ = _launch_raster(device, vertices, [[-1.0e-4] * 3], [1.0], (0.002, 0.002), rows, cols)
        test.assertAlmostEqual(outside, 0.0, delta=1.0e-6)
        with wp.ScopedDevice(device):
            moments = wp.zeros((1, 1), dtype=wp.vec3)
            cop = wp.zeros((1, 1), dtype=wp.vec2)
            w = wp.zeros((1, 1), dtype=wp.float32)
            wp.launch(
                tactile_kernels._slot_moments_kernel,
                (1, 1, rows, cols),
                [wp.array(image[None, None], dtype=wp.float32), wp.array(moment[None, None], dtype=wp.vec2), half],
                [moments],
            )
            wp.launch(tactile_kernels._center_of_pressure_kernel, (1, 1), [moments], [cop, w])
        images.append(image)
        cops.append(cop.numpy()[0, 0])
    images, cops = np.array(images), np.array(cops)
    centroid = triangle.mean(axis=0)[:2] + np.stack([shifts - 0.001, np.full_like(shifts, 0.0003)], axis=1)
    np.testing.assert_allclose(cops, centroid, atol=1.0e-7)
    # A pixel's force changes by at most the force of the strip that the 50 um step moves into it.
    strip = (shifts[1] - shifts[0]) * 0.0007 / _area_centroid(triangle[:, :2])[0]  # the triangle is 0.7 mm tall
    test.assertLess(np.abs(np.diff(images, axis=0)).max(), 1.01 * strip)


def test_area_footprint_needs_face_vertices(test, device):
    """Reject footprint='area' without face vertices and an unknown footprint; keep the vertices consistent."""
    model, pads = _sphere_scene(device)
    plain = _pipeline(model, output_pressure_faces=True)
    with test.assertRaisesRegex(ValueError, "output_pressure_face_vertices"):
        SensorHydroelasticTactile(
            model, plain, pads, image_xform=PAD_TOP, resolution=(8, 8), extent=(0.024, 0.024), footprint="area"
        )
    with test.assertRaisesRegex(ValueError, "footprint"):
        SensorHydroelasticTactile(
            model, plain, pads, image_xform=PAD_TOP, resolution=(8, 8), extent=(0.024, 0.024), footprint="box"
        )
    pipeline = _pipeline(model, output_pressure_faces=True, output_pressure_face_vertices=True)
    state = model.state()
    _press(model, state, 5.0e-4)
    pipeline.collide(state, pipeline.contacts())
    faces = pipeline.hydroelastic_sdf.get_pressure_faces()
    n = min(int(faces.count.numpy()[0]), faces.capacity)
    test.assertGreater(n, 100)
    vertices = faces.vertex.numpy()[:n].astype(np.float64)
    separation = faces.vertex_separation.numpy()[:n].astype(np.float64)
    np.testing.assert_allclose(vertices.mean(axis=1), faces.point.numpy()[:n], atol=1.0e-7)
    # The penetrating part of each triangle has the face's force area.
    area = []
    for v, s in zip(vertices, separation, strict=True):
        polygon = _penetrating_polygon(v, s)
        area.append(
            sum(
                0.5 * np.linalg.norm(np.cross(polygon[k] - polygon[0], polygon[k + 1] - polygon[0]))
                for k in range(1, len(polygon) - 1)
            )
        )
    np.testing.assert_allclose(area, faces.area.numpy()[:n], rtol=1.0e-3, atol=1.0e-12)


def test_area_footprint_resolves_pixels_finer_than_voxels(test, device):
    """With pixels finer than the SDF voxels, the area footprint follows the pressure field; centroids do not."""
    kh, depth, offset = 1.0e10, 5.0e-4, (1.3e-4, -0.7e-4)
    model, pads = _sphere_scene(device, kh)
    pipeline = _pipeline(model, output_pressure_faces=True, output_pressure_face_vertices=True)
    rows = cols = 96  # 0.125 mm pixels; the sphere's SDF voxels, which carry the faces, are about 0.34 mm
    extent = 0.012
    sensors = {
        footprint: SensorHydroelasticTactile(
            model,
            pipeline,
            pads,
            image_xform=PAD_TOP,
            resolution=(rows, cols),
            extent=(extent, extent),
            footprint=footprint,
        )
        for footprint in ("centroid", "area")
    }
    state = model.state()
    _press(model, state, depth, offsets=np.array([offset]))
    pipeline.collide(state, pipeline.contacts())
    # Linear law with equal stiffness: p = kh/2 * h, h the overlap depth, integrated over each pixel.
    sub = 8
    t = (np.arange(cols * sub) + 0.5) * extent / (cols * sub) - 0.5 * extent
    x, y = np.meshgrid(t - offset[0], t - offset[1])
    h = depth - RADIUS + np.sqrt(np.maximum(RADIUS**2 - x**2 - y**2, 0.0))
    reference = (0.5 * kh * np.maximum(h, 0.0)).reshape(rows, sub, cols, sub).mean(axis=(1, 3))
    errors = {}
    for footprint, sensor in sensors.items():
        sensor.update(state)
        image = sensor.pressure.numpy()[0]
        errors[footprint] = np.abs(image - reference).sum() / reference.sum()
        np.testing.assert_allclose(image.sum() * sensor.pixel_area, _face_force_z(pipeline), rtol=1.0e-3)
        np.testing.assert_allclose(
            sensor.counterpart_center_of_pressure.numpy()[0, 0], offset, atol=2.0e-5, err_msg=footprint
        )
    test.assertLess(errors["area"], 0.1)
    test.assertGreater(errors["centroid"], 0.3)


class TestSensorHydroelasticTactile(unittest.TestCase):
    pass


devices = get_selected_cuda_test_devices()
for _fn in (
    test_pressure_image_matches_face_sum_and_analytic,
    test_faces_outside_the_image_and_overflow,
    test_images_carry_each_counterparts_solver_wrench,
    test_pressure_faces_off_by_default,
    test_worlds_are_separate,
    test_images_are_empty_without_penetrating_faces,
    test_image_frame_is_the_collision_pose,
    test_moving_body_torque_uses_the_solvers_reference,
    test_area_footprint_needs_face_vertices,
    test_area_footprint_resolves_pixels_finer_than_voxels,
):
    add_function_test(TestSensorHydroelasticTactile, _fn.__name__, _fn, devices=devices)
for _fn in (test_contact_torque_convention_of_a_second_solver, test_moving_body_torque_of_mujoco):
    add_function_test(
        TestSensorHydroelasticTactile, _fn.__name__, _fn, devices=devices, requires=("mujoco", "mujoco_warp")
    )
add_function_test(
    TestSensorHydroelasticTactile,
    "test_pinch_images_carry_the_spin_couple",
    test_pinch_images_carry_the_spin_couple,
    devices=get_selected_cuda_test_devices(),
)
for _fn in (
    test_pressure_face_buffer_size,
    test_torque_of_a_pressure_spot_narrower_than_a_pixel,
    test_scaled_images_need_a_share_of_the_solver_force,
    test_field_force_counts_faces_outside_the_image,
    test_pipeline_must_belong_to_the_model,
    test_area_footprint_is_the_exact_pixel_coverage,
    test_area_footprint_partial_face_orderings,
    test_area_footprint_moves_smoothly_across_pixels,
):
    add_function_test(TestSensorHydroelasticTactile, _fn.__name__, _fn, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main(verbosity=2)
