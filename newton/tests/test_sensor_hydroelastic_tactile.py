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
        # heavy cubes settle where the field balances the load also with the default speculative stiffness
        builder.body_mass[body] = 1.0
        builder.body_inv_mass[body] = 1.0
        builder.body_inertia[body] = wp.mat33(np.eye(3) * 1.0e-4)
        builder.body_inv_inertia[body] = wp.mat33(np.eye(3) * 1.0e4)
    model = builder.finalize(device=device)
    pipeline = _pipeline(model, output_pressure_faces=True)
    solver = SolverSteel(model, contact_compliance=True, friction_anchor_beta=0.0, free_body_constraint_max=8192)
    contacts = pipeline.contacts()
    sensor = SensorHydroelasticTactile(
        model, pipeline, [pad], image_xform=PAD_TOP, resolution=(28, 28), extent=(0.028, 0.028)
    )
    observables = solver.observables(kinds=sensor.solver_observable_kinds, contacts=contacts)
    states = [model.state(), model.state()]
    control = model.control()
    wrench = np.zeros((2, 6), np.float32)
    steps = 360
    for step in range(steps):
        ramp = min(1.0, 3.0 * step / steps)
        wrench[0] = [0.5 * ramp, 0.0, -5.0 * ramp, 0.0, 0.0, 0.0]
        wrench[1] = [-0.5 * ramp, 0.0, -5.0 * ramp, 0.0, 0.0, 0.003 * ramp]
        states[0].body_f.assign(wrench)
        pipeline.collide(states[0], contacts)
        solver.step(states[0], states[1], control, contacts, 1.0 / 240.0, observables=observables)
        if step < steps - 1:
            states.reverse()
    sensor.update(states[0], contacts, observables=observables)

    with test.assertRaisesRegex(ValueError, "contacts"):
        sensor.update(states[0], None, observables=observables)
    with test.assertRaisesRegex(ValueError, "different Contacts"):
        sensor.update(states[0], pipeline.contacts(), observables=observables)

    area = sensor.pixel_area
    counterparts = sensor.counterparts.numpy()[0]
    slots = [int(np.flatnonzero(counterparts == shape)[0]) for shape in (1, 2)]
    force = sensor.counterpart_solver_force.numpy()[0]
    # The cubes still bounce on the soft pad, so the solver forces are only checked for direction: both press,
    # and their drags on the pad point in opposite directions.
    test.assertTrue(np.all(force[slots, 2] < -1.0))
    test.assertLess(force[slots[0], 0] * force[slots[1], 0], 0.0)
    # The first cube is pushed along +x, so its friction drags the pad along +x.
    test.assertGreater(force[slots[0], 0], 0.0)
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
    test.assertIsNone(off.hydroelastic_sdf.get_pressure_faces())
    with test.assertRaisesRegex(ValueError, "output_pressure_faces"):
        SensorHydroelasticTactile(model, off, pads, image_xform=PAD_TOP, resolution=(8, 8), extent=(0.024, 0.024))
    with test.assertRaisesRegex(ValueError, "image_xform"):
        SensorHydroelasticTactile(
            model, on, pads, image_xform=[PAD_TOP, PAD_TOP], resolution=(8, 8), extent=(0.02, 0.02)
        )

    state = model.state()
    _press(model, state, 3.0e-4)
    results = []
    for pipeline in (off, on):
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)
        count = int(contacts.rigid_contact_count.numpy()[0])
        names = ("rigid_contact_point0", "rigid_contact_normal", "rigid_contact_stiffness")
        results.append({name: getattr(contacts, name).numpy()[:count] for name in names})
    for name, values in results[0].items():
        np.testing.assert_array_equal(values, results[1][name], err_msg=name)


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
            wp.launch(tactile_kernels._slot_moments_kernel, (1, 1, rows, cols), [normal_force, half], [moments])
            wp.launch(tactile_kernels._center_of_pressure_kernel, (1, 1), [moments], [cop, w])
            wp.launch(tactile_kernels._polar_moment_kernel, (1, 1, rows, cols), [normal_force, cop, half], [j])
            wp.launch(
                tactile_kernels._slot_coefficients_kernel,
                (1, 1),
                [w, cop, j, force, torque, 0.01 * pixel_area],
                [mn, q],
            )
            wp.launch(
                tactile_kernels._pixels_kernel, (1, rows, cols), [normal_force, cop, q, half, 1.0 / pixel_area], out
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
    # The solver carries the cube's weight while the pressure field carries almost none of it. solver_pressure and
    # shear are not checked: when a few faces carry a trace of pressure, they put the whole solver force on them.
    np.testing.assert_allclose(-sensor.counterpart_solver_force.numpy()[0, slot, 2], weight, rtol=0.02)
    test.assertLess(float(sensor.counterpart_normal_force.numpy()[0, slot]), 1.0e-3 * weight)
    test.assertLess(float(sensor.pressure.numpy().sum()) * sensor.pixel_area, 1.0e-3 * weight)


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
    test.assertIsNone(build().get_pressure_faces())
    for bad in (0.0, 1.5, float("nan")):
        with test.assertRaisesRegex(ValueError, "pressure_face_buffer_fraction"):
            build(output_pressure_faces=True, pressure_face_buffer_fraction=bad)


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
):
    add_function_test(TestSensorHydroelasticTactile, _fn.__name__, _fn, devices=devices)
add_function_test(
    TestSensorHydroelasticTactile,
    "test_contact_torque_convention_of_a_second_solver",
    test_contact_torque_convention_of_a_second_solver,
    devices=devices,
    requires=("mujoco", "mujoco_warp"),
)
add_function_test(
    TestSensorHydroelasticTactile,
    "test_pressure_face_buffer_size",
    test_pressure_face_buffer_size,
    devices=get_test_devices(),
)
add_function_test(
    TestSensorHydroelasticTactile,
    "test_torque_of_a_pressure_spot_narrower_than_a_pixel",
    test_torque_of_a_pressure_spot_narrower_than_a_pixel,
    devices=get_test_devices(),
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
