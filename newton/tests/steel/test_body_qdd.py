# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""BODY_QDD of SolverSteel: the step-average body acceleration, as read by SensorIMU."""

import unittest

import numpy as np
import warp as wp

import newton
from newton.sensors import SensorIMU
from newton.solvers import SolverBase, SolverSteel
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices

QDD = SolverBase.ObservableKind.BODY_QDD
DT = 1.0 / 240.0
G = 9.81


def _box_scene(device, *, height=0.3, worlds=1, sleeping=False, **options):
    """A box with an IMU site above the ground in each world; it falls, hits the ground and comes to rest."""
    world = newton.ModelBuilder()
    SolverSteel.register_custom_attributes(world)
    body = world.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, height), wp.quat_identity()))
    world.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    world.add_site(body, label="imu")
    builder = newton.ModelBuilder()
    SolverSteel.register_custom_attributes(builder)
    builder.add_ground_plane()
    builder.replicate(world, worlds)
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(model)
    if sleeping:
        options.update(enable_sleeping=True, sleep_quiet_time=0.05)
    solver = SolverSteel(model, iterations=32, **options)
    return model, pipeline, solver


def _run(model, pipeline, solver, steps, *, kinds=(QDD,), in_place=False, imu=None):
    """Step ``steps`` times; return per-step (body_qd_in, body_qd_out, body_qdd, accelerometer) and the last state."""
    observables = solver.observables(set(kinds))
    contacts = pipeline.contacts()
    control = model.control()
    states = [model.state(), model.state()]
    records = []
    for _ in range(steps):
        state_in = states[0]
        state_out = states[0] if in_place else states[1]
        pipeline.collide(state_in, contacts)
        qd_in = state_in.body_qd.numpy().copy()
        solver.step(state_in, state_out, control, contacts, DT, observables=observables)
        qdd = observables.body_qdd.numpy().copy() if observables.body_qdd is not None else None
        acc = None
        if imu is not None:
            imu.update(state_out, observables=observables)
            acc = imu.accelerometer.numpy().copy()
        records.append((qd_in, state_out.body_qd.numpy().copy(), qdd, acc))
        if not in_place:
            states.reverse()
    return records, states[0]


def test_body_qdd_is_supported(test, device):
    """Steel offers BODY_QDD, so a SensorIMU can request its observables."""
    model, _pipeline, solver = _box_scene(device)
    test.assertIn(QDD, solver.supported_observables)
    imu = SensorIMU(model, sites=["imu"])
    observables = solver.observables(imu.solver_observable_kinds)
    test.assertIsNotNone(observables.body_qdd)
    test.assertEqual(observables.body_qdd.shape, (model.body_count,))


def test_body_qdd_is_the_step_average(test, device):
    """Free fall reads -g, the impact spike is the velocity jump over dt, and the box at rest reads zero."""
    model, pipeline, solver = _box_scene(device)
    imu = SensorIMU(model, sites=["imu"])
    records, _ = _run(model, pipeline, solver, 240, imu=imu)
    for qd_in, qd_out, qdd, _ in records:
        np.testing.assert_allclose(qdd, (qd_out - qd_in) * np.float32(1.0 / DT), rtol=1.0e-6, atol=1.0e-4)
    free_fall = records[5][2][0]
    np.testing.assert_allclose(free_fall, [0.0, 0.0, -G, 0.0, 0.0, 0.0], atol=1.0e-3)
    np.testing.assert_allclose(records[5][3][0], [0.0, 0.0, 0.0], atol=1.0e-3)
    test.assertGreater(max(abs(r[2][0][2]) for r in records), 100.0)
    rest = records[-1]
    test.assertLess(float(np.max(np.abs(rest[2][0]))), 1.0e-3)
    # The accelerometer reports specific force: +g up at rest.
    np.testing.assert_allclose(rest[3][0], [0.0, 0.0, G], atol=1.0e-3)


def test_body_qdd_in_place_step(test, device):
    """A step with ``state_in is state_out`` reports its own input-to-output step average, not zero."""
    records, _ = _run(*_box_scene(device), 120, in_place=True)
    for qd_in, qd_out, qdd, _ in records:
        np.testing.assert_array_equal(qdd, (qd_out - qd_in) * np.float32(1.0 / DT))
    np.testing.assert_allclose(records[5][2][0], [0.0, 0.0, -G, 0.0, 0.0, 0.0], atol=1.0e-3)


def test_body_qdd_leaves_the_step_unchanged(test, device):
    """Requesting BODY_QDD changes no simulated state bit."""
    _, with_qdd = _run(*_box_scene(device), 120)
    _, without = _run(*_box_scene(device), 120, kinds=())
    for name in ("body_q", "body_qd", "joint_q", "joint_qd"):
        np.testing.assert_array_equal(getattr(with_qdd, name).numpy(), getattr(without, name).numpy(), err_msg=name)


def test_body_qdd_per_world(test, device):
    """Each world reports its own body; boxes dropped from different heights hit the ground at different steps."""
    builder = newton.ModelBuilder()
    SolverSteel.register_custom_attributes(builder)
    builder.add_ground_plane()
    for height in (0.15, 0.6):
        builder.begin_world()
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, height), wp.quat_identity()))
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        builder.end_world()
    model = builder.finalize(device=device)
    solver = SolverSteel(model, iterations=32)
    records, _ = _run(model, newton.CollisionPipeline(model), solver, 60)
    for qd_in, qd_out, qdd, _ in records:
        np.testing.assert_allclose(qdd, (qd_out - qd_in) * np.float32(1.0 / DT), rtol=1.0e-6, atol=1.0e-4)
    # By step 40 the low box rests while the high one still falls.
    np.testing.assert_allclose(records[40][2][0][:3], [0.0, 0.0, 0.0], atol=1.0e-2)
    np.testing.assert_allclose(records[40][2][1][:3], [0.0, 0.0, -G], atol=1.0e-3)


def test_body_qdd_averages_over_all_substeps(test, device):
    """The observable spans the outer step even when the solver swaps intermediate states."""
    model, pipeline, solver = _box_scene(device, substeps=3)
    records, _ = _run(model, pipeline, solver, 4)
    for qd_in, qd_out, qdd, _ in records:
        np.testing.assert_allclose(qdd, (qd_out - qd_in) / DT, rtol=1.0e-6, atol=1.0e-4)
        test.assertAlmostEqual(float(qdd[0, 2]), -G, places=3)


def test_body_qdd_of_sleeping_bodies_is_zero(test, device):
    """Bodies that sleep keep their velocity, so they report exact zeros."""
    model, pipeline, solver = _box_scene(device, sleeping=True)
    records, _ = _run(model, pipeline, solver, 240, kinds=(QDD, SolverSteel.ObservableKind.BODY_AWAKE))
    test.assertFalse(bool(solver._sleeping.body_awake.numpy()[0]), "the box should be asleep")
    np.testing.assert_array_equal(records[-1][2], np.zeros_like(records[-1][2]))
    np.testing.assert_array_equal(records[-1][0], records[-1][1])


def test_body_qdd_rejects_non_positive_dt(test, device):
    """A zero, negative or non-finite dt raises ValueError before the step writes any output."""
    model, pipeline, solver = _box_scene(device)
    observables = solver.observables({QDD})
    contacts = pipeline.contacts()
    control = model.control()
    state_in, state_out = model.state(), model.state()
    pipeline.collide(state_in, contacts)
    observables.body_qdd.fill_(wp.spatial_vector(7.0, 7.0, 7.0, 7.0, 7.0, 7.0))
    sentinel = observables.body_qdd.numpy().copy()
    before = {name: getattr(state_out, name).numpy().copy() for name in ("body_q", "body_qd")}
    for dt in (0.0, -DT, float("nan"), float("inf")):
        with test.subTest(dt=dt), test.assertRaisesRegex(ValueError, "BODY_QDD requires a finite positive timestep"):
            solver.step(state_in, state_out, control, contacts, dt, observables=observables)
        np.testing.assert_array_equal(observables.body_qdd.numpy(), sentinel)
        for name, value in before.items():
            np.testing.assert_array_equal(getattr(state_out, name).numpy(), value, err_msg=name)
    # The solver stays usable: a valid step after the rejections reports free fall.
    solver.step(state_in, state_out, control, contacts, DT, observables=observables)
    np.testing.assert_allclose(observables.body_qdd.numpy()[0], [0.0, 0.0, -G, 0.0, 0.0, 0.0], atol=1.0e-3)


def _build_pendulum(device):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -G))
    parent = -1
    joints = []
    for i in range(2):
        body = builder.add_link(
            mass=1.0 + 0.5 * i, inertia=wp.mat33(np.diag([0.02, 0.03, 0.015])), com=wp.vec3(0.25, 0.0, 0.0)
        )
        joints.append(
            builder.add_joint_revolute(
                parent,
                body,
                parent_xform=wp.transform(wp.vec3(0.5 if parent >= 0 else 0.0, 0.0, 0.0), wp.quat_identity()),
                axis=(0.0, 1.0, 0.0),
                armature=0.01,
            )
        )
        parent = body
    builder.add_articulation(joints)
    return builder.finalize(device=device, requires_grad=True)


@wp.kernel
def _qdd_loss(body_qdd: wp.array[wp.spatial_vector], loss: wp.array[float]):
    i = wp.tid()
    a = body_qdd[i]
    wp.atomic_add(loss, 0, a[0] + 0.5 * a[2] - 0.25 * a[4])


def test_body_qdd_differentiable_step(test, device):
    """The differentiable step reports the step average, and its gradient matches finite differences."""
    model = _build_pendulum(device)
    options = newton.solvers.steel.DifferentiableOptions(pgs_adjoint="unrolled", forward="mirrored")
    solver = SolverSteel(
        model,
        differentiable=True,
        differentiable_options=options,
        nesterov_momentum=False,
        velocity_limit_mode="stateless",
    )
    observables = solver.observables({QDD}, requires_grad=True)

    def loss_of(joint_f, tape=None):
        control = model.control()
        control.joint_f = wp.array(joint_f, dtype=float, device=device, requires_grad=True)
        state_in, state_out = model.state(requires_grad=True), model.state(requires_grad=True)
        state_in.joint_qd.assign(np.array([0.7, -0.4], np.float32))
        newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)
        loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)
        with tape if tape is not None else wp.ScopedDevice(device):
            solver.step(state_in, state_out, control, None, DT, observables=observables)
            wp.launch(_qdd_loss, dim=model.body_count, inputs=[observables.body_qdd], outputs=[loss], device=device)
        return loss, control, state_in, state_out

    base = np.array([0.3, -0.2], np.float32)
    tape = wp.Tape()
    loss, control, state_in, state_out = loss_of(base, tape)
    np.testing.assert_allclose(
        observables.body_qdd.numpy(),
        (state_out.body_qd.numpy() - state_in.body_qd.numpy()) * np.float32(1.0 / DT),
        rtol=1.0e-5,
        atol=1.0e-3,
    )
    tape.backward(loss)
    analytic = control.joint_f.grad.numpy().copy()
    eps = 1.0e-2
    for k in range(2):
        step = np.zeros(2, np.float32)
        step[k] = eps
        fd = (loss_of(base + step)[0].numpy()[0] - loss_of(base - step)[0].numpy()[0]) / (2.0 * eps)
        with test.subTest(dof=k):
            test.assertGreater(abs(fd), 1.0e-2)
            test.assertAlmostEqual(float(analytic[k]), float(fd), delta=2.0e-2 * max(1.0, abs(fd)))


@wp.kernel
def _qdd_square_loss(body_qdd: wp.array[wp.spatial_vector], loss: wp.array[float]):
    i = wp.tid()
    a = body_qdd[i]
    wp.atomic_add(loss, 0, 1.0e-3 * (a[0] * a[0] + 0.5 * a[2] * a[2] - 0.25 * a[4] * a[4]))


def test_body_qdd_rejected_in_place_differentiable_step(test, device):
    """A rejected in-place differentiable step leaves BODY_QDD and the gradient of an earlier taped step intact."""
    model = _build_pendulum(device)
    options = newton.solvers.steel.DifferentiableOptions(pgs_adjoint="unrolled", forward="mirrored")
    solver = SolverSteel(
        model,
        differentiable=True,
        differentiable_options=options,
        nesterov_momentum=False,
        velocity_limit_mode="stateless",
    )
    observables = solver.observables({QDD}, requires_grad=True)
    control = model.control()
    control.joint_f = wp.array([0.3, -0.2], dtype=float, device=device, requires_grad=True)
    state_in, state_out = model.state(requires_grad=True), model.state(requires_grad=True)
    state_in.joint_qd.assign(np.array([0.7, -0.4], np.float32))
    newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)
    loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)
    tape = wp.Tape()
    with tape:
        solver.step(state_in, state_out, control, None, DT, observables=observables)
        # The adjoint of this nonlinear loss reads the forward BODY_QDD values.
        wp.launch(_qdd_square_loss, dim=model.body_count, inputs=[observables.body_qdd], outputs=[loss], device=device)
    qdd = observables.body_qdd.numpy().copy()
    tape.backward(loss)
    expected = control.joint_f.grad.numpy().copy()
    tape.zero()
    with tape:
        with test.assertRaisesRegex(ValueError, "distinct input and output states"):
            solver.step(state_out, state_out, control, None, DT, observables=observables)
    np.testing.assert_array_equal(observables.body_qdd.numpy(), qdd)
    tape.backward(loss)
    np.testing.assert_allclose(control.joint_f.grad.numpy(), expected, rtol=1.0e-5, atol=1.0e-7)


def test_body_qdd_graph_capture(test, device):
    """A captured step fills BODY_QDD on replay, as the eager step does."""
    eager, _ = _run(*_box_scene(device), 60)
    model, pipeline, solver = _box_scene(device)
    observables = solver.observables({QDD})
    contacts = pipeline.contacts()
    control = model.control()
    states = [model.state(), model.state()]
    # One eager step first, so the collision pipeline's lazily allocated buffers exist before capture.
    pipeline.collide(states[0], contacts)
    solver.step(states[0], states[1], control, contacts, DT, observables=observables)
    with wp.ScopedCapture(device) as capture:
        for i in (1, 0):
            pipeline.collide(states[i], contacts)
            solver.step(states[i], states[1 - i], control, contacts, DT, observables=observables)
    # Replay k runs steps 2k+1 and 2k+2.
    for k in range(29):
        wp.capture_launch(capture.graph)
        np.testing.assert_allclose(observables.body_qdd.numpy(), eager[2 * k + 2][2], rtol=1.0e-5, atol=1.0e-3)


def test_body_qdd_through_solver_coupled(test, device):
    """SolverCoupled offers BODY_QDD with a Steel entry and reports the falling box's -g."""
    from newton.tests.steel.test_coupled import _build_box_cloth, _coupled  # noqa: PLC0415

    model, boxes = _build_box_cloth(device, box_z=3.0)
    coupled = _coupled(model, boxes)
    test.assertIn(QDD, coupled.supported_observables)
    observables = coupled.observables({QDD})
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    coupled.prepare_contacts(contacts)
    control = model.control()
    states = [model.state(), model.state()]
    newton.eval_fk(model, model.joint_q, model.joint_qd, states[0])
    for _ in range(3):
        pipeline.collide(states[0], contacts)
        states[0].clear_forces()
        coupled.step(states[0], states[1], control, contacts, DT, observables=observables)
        states.reverse()
    np.testing.assert_allclose(observables.body_qdd.numpy()[boxes[0]], [0.0, 0.0, -G, 0.0, 0.0, 0.0], atol=1.0e-3)


def test_body_qdd_without_bodies(test, device):
    """An empty model and a ground-only model step with BODY_QDD requested, as they do without it."""
    for label in ("empty", "ground"):
        builder = newton.ModelBuilder()
        SolverSteel.register_custom_attributes(builder)
        if label == "ground":
            builder.add_ground_plane()
        model = builder.finalize(device=device)
        solver = SolverSteel(model)
        observables = solver.observables({QDD})
        with test.subTest(model=label):
            state_in, state_out = model.state(), model.state()
            test.assertIs(
                solver.step(state_in, state_out, model.control(), None, DT, observables=observables), state_out
            )


@wp.kernel
def _linear_x_loss(body_qdd: wp.array[wp.spatial_vector], body: int, loss: wp.array[float]):
    loss[0] = body_qdd[body][0]


def test_body_qdd_pass_through_gradient(test, device):
    """A body outside every articulation keeps its twist, so its acceleration has no gradient to the input twist."""
    for forward, adjoint in (("mirrored", "unrolled"), ("production", "implicit")):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        SolverSteel.register_custom_attributes(builder)
        free = builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.01))
        link = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.01))
        model = builder.finalize(device=device, requires_grad=True)
        options = newton.solvers.steel.DifferentiableOptions(pgs_adjoint=adjoint, forward=forward)
        solver = SolverSteel(model, differentiable=True, differentiable_options=options)
        observables = solver.observables({QDD}, requires_grad=True)

        def loss_of(body, vx, tape=None, solver=solver, model=model, observables=observables, link=link):
            state_in, state_out = model.state(requires_grad=True), model.state(requires_grad=True)
            if body == link:
                qd = state_in.body_qd.numpy()
                qd[body, 0] = vx
                state_in.body_qd.assign(qd)
            else:
                qd = state_in.joint_qd.numpy()
                qd[0] = vx
                state_in.joint_qd.assign(qd)
            loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)
            with tape if tape is not None else wp.ScopedDevice(device):
                if body != link:
                    # The free body's input twist follows its joint velocity, on the tape.
                    newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)
                solver.step(state_in, state_out, model.control(), None, DT, observables=observables)
                wp.launch(_linear_x_loss, 1, inputs=[observables.body_qdd, body], outputs=[loss], device=device)
            return loss, state_in

        for body in (link, free):
            with test.subTest(forward=forward, body=body):
                tape = wp.Tape()
                loss, state_in = loss_of(body, 1.0, tape)
                test.assertEqual(float(loss.numpy()[0]), 0.0)
                tape.backward(loss)
                if body == link:
                    analytic = float(state_in.body_qd.grad.numpy()[body, 0])
                else:
                    analytic = float(state_in.joint_qd.grad.numpy()[0])
                fd = (loss_of(body, 1.01)[0].numpy()[0] - loss_of(body, 0.99)[0].numpy()[0]) / 0.02
                test.assertEqual(float(fd), 0.0)
                test.assertAlmostEqual(analytic, 0.0, delta=1.0e-3)


class TestSteelBodyQdd(unittest.TestCase):
    pass


for _name in (
    "test_body_qdd_is_supported",
    "test_body_qdd_is_the_step_average",
    "test_body_qdd_in_place_step",
    "test_body_qdd_leaves_the_step_unchanged",
    "test_body_qdd_per_world",
    "test_body_qdd_averages_over_all_substeps",
    "test_body_qdd_of_sleeping_bodies_is_zero",
    "test_body_qdd_rejects_non_positive_dt",
    "test_body_qdd_differentiable_step",
    "test_body_qdd_through_solver_coupled",
    "test_body_qdd_without_bodies",
    "test_body_qdd_pass_through_gradient",
):
    add_function_test(TestSteelBodyQdd, _name, globals()[_name], devices=get_test_devices())
add_function_test(
    TestSteelBodyQdd, "test_body_qdd_graph_capture", test_body_qdd_graph_capture, devices=get_cuda_test_devices()
)
add_function_test(
    TestSteelBodyQdd,
    "test_body_qdd_rejected_in_place_differentiable_step",
    test_body_qdd_rejected_in_place_differentiable_step,
    devices=get_test_devices(),
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
