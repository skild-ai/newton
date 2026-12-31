# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Newton pre-solve of the contacts between free bodies in SolverSteel (``contact_newton_iterations``)."""

import math
import unittest

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverSteel
from newton.tests.unittest_utils import add_function_test, get_selected_cuda_test_devices, get_test_devices

_HALF = 0.05
_BUDGET = 32


def _boxes(builder, positions, masses, rotation=None, mu=0.5, half_height=_HALF):
    """Add boxes with a 10 cm square base, cubes by default, of the given masses."""
    for position, mass in zip(positions, masses, strict=True):
        body = builder.add_body(
            xform=wp.transform(wp.vec3(*(float(x) for x in position)), rotation or wp.quat_identity())
        )
        cfg = newton.ModelBuilder.ShapeConfig(density=float(mass) / (8.0 * _HALF * _HALF * half_height), mu=mu)
        builder.add_shape_box(body, hx=_HALF, hy=_HALF, hz=half_height, cfg=cfg)


def _builder(**options):
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z, **options)
    builder.rigid_gap = 0.005
    return builder


def _tower(device, masses, worlds=1, mu=0.5):
    """Boxes of ``masses`` (bottom first) resting on the ground and on each other."""
    builder = _builder()
    _boxes(builder, [(0.0, 0.0, _HALF * (2 * i + 1)) for i in range(len(masses))], masses, mu=mu)
    if worlds > 1:
        scene = newton.ModelBuilder(up_axis=newton.Axis.Z)
        scene.replicate(builder, worlds)
        builder = scene
    builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=mu))
    return builder.finalize(device=device)


class _Run:
    def __init__(self, model, **options):
        self.model = model
        self.solver = SolverSteel(model, **options)
        self.pipeline = newton.CollisionPipeline(model)
        self.contacts = self.pipeline.contacts()
        self.state_0, self.state_1, self.control = model.state(), model.state(), model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, self.state_0)

    def step(self, count=1, hz=60.0):
        for _ in range(count):
            self.pipeline.collide(self.state_0, self.contacts)
            self.state_0.clear_forces()
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, 1.0 / hz)
            self.state_0, self.state_1 = self.state_1, self.state_0

    def positions(self):
        return self.state_0.body_q.numpy()[:, :3].copy()


def _momentum(model, state):
    """Total linear and angular momentum about the origin."""
    q, qd = state.body_q.numpy().astype(np.float64), state.body_qd.numpy().astype(np.float64)
    mass, inertia = model.body_mass.numpy().astype(np.float64), model.body_inertia.numpy().astype(np.float64)
    linear, angular = np.zeros(3), np.zeros(3)
    for b in range(model.body_count):
        R = np.array(wp.quat_to_matrix(wp.quat(*(float(x) for x in q[b, 3:])))).reshape(3, 3)
        p = mass[b] * qd[b, :3]
        linear += p
        angular += np.cross(q[b, :3], p) + R @ inertia[b] @ R.T @ qd[b, 3:]
    return linear, angular


def test_contact_newton_validates_its_options(test, device):
    """The option is off by default, read-only, and rejects bad budgets and contact models it does not solve."""
    model = _tower(device, (1.0, 1.0))
    test.assertEqual(SolverSteel(model).contact_newton_iterations, 0)
    solver = SolverSteel(model, contact_newton_iterations=_BUDGET)
    test.assertEqual(solver.contact_newton_iterations, _BUDGET)
    with test.assertRaises(AttributeError):
        solver.contact_newton_iterations = 0
    for bad in (-1, 1.5):
        with test.assertRaisesRegex(ValueError, "non-negative integer"):
            SolverSteel(model, contact_newton_iterations=bad)
    with test.assertRaisesRegex(ValueError, "propagation"):
        SolverSteel(model, contact_newton_iterations=_BUDGET, articulated_contact_response="propagation")
    with test.assertRaisesRegex(ValueError, "contact_compliance"):
        SolverSteel(model, contact_newton_iterations=_BUDGET, contact_compliance=True, friction_anchor_beta=0.0)


def test_contact_newton_carries_heavy_boxes(test, device):
    """At 60 Hz and 12 iterations, light boxes hold heavy ones in place, as at rest they must."""
    for masses, limit_mm in (
        ((1.0, 1.0), 0.01),
        ((1.0, 10.0), 0.01),
        ((1.0, 100.0), 0.02),
        ((1.0, 1000.0), 0.1),
        ((1.0, 1.0, 100.0), 0.02),
        ((1.0, 1.0, 1000.0), 0.3),
        ((1000.0, 1.0, 1000.0), 0.1),
        ((1.0, 100.0) * 3, 0.05),
        ((1.0,) * 16, 0.05),
    ):
        with test.subTest(masses=masses):
            run = _Run(_tower(device, masses), contact_newton_iterations=_BUDGET)
            start = run.positions()
            run.step(120)
            moved_mm = 1.0e3 * np.linalg.norm(run.positions() - start, axis=1).max()
            test.assertLess(moved_mm, limit_mm)


def test_contact_newton_carries_an_offset_load_and_a_plate(test, device):
    """A heavy box off the light one's center, and a 1,000 kg plate on four 1 kg legs, stay in place."""
    ground = newton.ModelBuilder.ShapeConfig(mu=0.5)
    offset = _builder()
    offset.add_ground_plane(cfg=ground)
    _boxes(offset, [(0.0, 0.0, 0.05), (0.02, 0.01, 0.15)], (1.0, 100.0))
    plate = _builder()
    plate.add_ground_plane(cfg=ground)
    _boxes(plate, [(x, y, 0.05) for x in (-0.2, 0.2) for y in (-0.2, 0.2)], (1.0,) * 4)
    top = plate.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.15), wp.quat_identity()))
    cfg = newton.ModelBuilder.ShapeConfig(density=1000.0 / 0.036, mu=0.5)
    plate.add_shape_box(top, hx=0.3, hy=0.3, hz=0.05, cfg=cfg)
    for name, builder in (("offset", offset), ("plate", plate)):
        with test.subTest(scene=name):
            run = _Run(builder.finalize(device=device), contact_newton_iterations=_BUDGET)
            start = run.positions()
            run.step(120)
            test.assertLess(1.0e3 * np.linalg.norm(run.positions() - start, axis=1).max(), 0.05)


def test_contact_newton_slides_a_heavy_box_on_a_light_one(test, device):
    """Two boxes, 1 kg under 100 kg, slide down a 30 degree plane at g (sin - mu cos), together."""
    # Averaged friction: 0.3 on the plane, which slides, and 0.5 between the boxes, which stick.
    mu, angle = 0.3, math.radians(30.0)
    builder = _builder()
    normal = np.array([math.sin(angle), 0.0, math.cos(angle)])
    downhill = np.array([math.cos(angle), 0.0, -math.sin(angle)])
    builder.add_shape_plane(
        plane=(*(float(x) for x in normal), 0.0), width=0.0, length=0.0, cfg=newton.ModelBuilder.ShapeConfig(mu=0.1)
    )
    turn = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), angle)
    _boxes(builder, [_HALF * normal, 3.0 * _HALF * normal], (1.0, 100.0), rotation=turn, mu=0.5)
    run = _Run(builder.finalize(device=device), contact_newton_iterations=_BUDGET)
    run.step(60)
    speed = run.state_0.body_qd.numpy()[:, :3] @ downhill
    expected = 9.81 * (math.sin(angle) - mu * math.cos(angle))
    np.testing.assert_allclose(speed, expected, rtol=5.0e-3)


def test_contact_newton_sticks_at_low_mass_ratios(test, device):
    """Two boxes that slide down a plane and must not slip on each other move at g (sin - mu cos), at any ratio."""
    for ratio, degrees, mu_plane in ((1.0, 35.0, 0.1), (3.0, 35.0, 0.1), (5.0, 35.0, 0.1), (10.0, 25.0, 0.0)):
        with test.subTest(ratio=ratio):
            angle, mu_box, h = math.radians(degrees), 0.7, 0.02  # flat, so that they do not tip
            builder = _builder()
            normal = np.array([math.sin(angle), 0.0, math.cos(angle)])
            downhill = np.array([math.cos(angle), 0.0, -math.sin(angle)])
            cfg = newton.ModelBuilder.ShapeConfig(mu=mu_plane)
            builder.add_shape_plane(plane=(*(float(x) for x in normal), 0.0), width=0.0, length=0.0, cfg=cfg)
            turn = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), angle)
            _boxes(builder, [h * normal, 3.0 * h * normal], (1.0, ratio), rotation=turn, mu=mu_box, half_height=h)
            run = _Run(builder.finalize(device=device), contact_newton_iterations=64)
            run.step(60)
            position, speed = run.positions() @ downhill, run.state_0.body_qd.numpy()[:, :3] @ downhill
            mu = 0.5 * (mu_plane + mu_box)
            test.assertLess(1.0e3 * abs(position[1] - position[0]), 0.05)
            np.testing.assert_allclose(speed, 9.81 * (math.sin(angle) - mu * math.cos(angle)), rtol=1.0e-3)


def test_contact_newton_falls_back_to_the_sweeps(test, device):
    """A solve that does not converge within its budget changes nothing: the step is the default one bit for bit."""
    model = _tower(device, (1.0, 100.0))
    plain, short = _Run(model), _Run(model, contact_newton_iterations=2)
    plain.step(5)
    short.step(5)
    np.testing.assert_array_equal(plain.state_0.body_q.numpy(), short.state_0.body_q.numpy())
    np.testing.assert_array_equal(plain.state_0.body_qd.numpy(), short.state_0.body_qd.numpy())


def test_contact_newton_solves_many_free_bodies(test, device):
    """A world with the documented 64 free bodies steps at the default row capacity, and each stack stays in place."""
    for pairs in (8, 32):
        with test.subTest(bodies=2 * pairs):
            builder = _builder()
            builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.5))
            for k in range(pairs):
                x, y = 0.3 * (k % 8), 0.3 * (k // 8)
                _boxes(builder, [(x, y, _HALF), (x, y, 3.0 * _HALF)], (1.0, 100.0))
            run = _Run(builder.finalize(device=device), contact_newton_iterations=_BUDGET)
            test.assertEqual(run.solver._mf_impulses.shape[1], 1024)
            start = run.positions()
            run.step(30)
            test.assertLess(1.0e3 * np.linalg.norm(run.positions() - start, axis=1).max(), 0.05)


def test_contact_newton_solves_each_island(test, device):
    """A resting stack stays in place whatever the other stacks of its world do."""

    def tumbling(builder):
        rng = np.random.default_rng(0)
        for i in range(13):
            axis = rng.normal(size=3)
            turn = wp.quat_from_axis_angle(
                wp.normalize(wp.vec3(*(float(x) for x in axis))), math.radians(rng.uniform(0.0, 90.0))
            )
            position = (3.0 + rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03), 0.08 + 0.13 * i)
            _boxes(builder, [position], (10.0 ** rng.uniform(0.0, 2.0),), rotation=turn)

    def too_large(builder):  # more bodies in one island than the solve takes
        _boxes(builder, [(3.0 + 0.0995 * i, 0.0, _HALF) for i in range(17)], (1.0,) * 17)

    for add_neighbors in (tumbling, too_large):
        with test.subTest(neighbors=add_neighbors.__name__):
            builder = _builder()
            builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.5))
            _boxes(builder, [(0.0, 0.0, _HALF), (0.0, 0.0, 3.0 * _HALF)], (1.0, 100.0))
            add_neighbors(builder)
            run = _Run(builder.finalize(device=device), contact_newton_iterations=_BUDGET)
            start = run.positions()[:2]
            run.step(90)
            test.assertLess(1.0e3 * np.linalg.norm(run.positions()[:2] - start, axis=1).max(), 0.05)


def test_contact_newton_conserves_momentum(test, device):
    """Free boxes that collide without gravity keep their total linear and angular momentum."""
    builder = _builder(gravity=(0.0, 0.0, 0.0))
    _boxes(builder, [(0.0, 0.0, 0.0), (0.101, 0.02, 0.01), (0.203, -0.01, 0.0)], (100.0, 1.0, 50.0))
    model = builder.finalize(device=device)
    qd = model.joint_qd.numpy()
    qd[0:3] = (2.0, 0.3, 0.1)
    model.joint_qd.assign(qd)
    run = _Run(model, contact_newton_iterations=_BUDGET, free_rigid_rotation="midpoint")
    linear, angular = _momentum(model, run.state_0)
    run.step(1)
    v = run.state_0.body_qd.numpy()[:, 0]
    test.assertGreater(v[1], 1.0)  # the hit went through
    after_linear, after_angular = _momentum(model, run.state_0)
    np.testing.assert_allclose(after_linear, linear, atol=2.0e-3)
    plain = _Run(model, free_rigid_rotation="midpoint", iterations=200)
    plain.step(1)
    plain_angular = _momentum(model, plain.state_0)[1]
    error, reference = np.linalg.norm(after_angular - angular), np.linalg.norm(plain_angular - angular)
    test.assertLess(error, reference + 2.0e-3)


def test_contact_newton_leaves_other_worlds_alone(test, device):
    """Without a contact between two free bodies the step is the default one bit for bit."""
    builder = _builder()
    builder.add_ground_plane()
    _boxes(builder, [(0.0, 0.0, 0.049), (0.5, 0.0, 0.049)], (1.0, 100.0))
    model = builder.finalize(device=device)
    plain, newton_run = _Run(model), _Run(model, contact_newton_iterations=_BUDGET)
    plain.step(20)
    newton_run.step(20)
    np.testing.assert_array_equal(plain.state_0.body_q.numpy(), newton_run.state_0.body_q.numpy())
    np.testing.assert_array_equal(plain.state_0.body_qd.numpy(), newton_run.state_0.body_qd.numpy())


def test_contact_newton_solves_each_world(test, device):
    """Worlds of one model get the result of a model with that world alone."""
    single = _Run(_tower(device, (1.0, 1.0, 100.0)), contact_newton_iterations=_BUDGET)
    many = _Run(_tower(device, (1.0, 1.0, 100.0), worlds=4), contact_newton_iterations=_BUDGET)
    single.step(30)
    many.step(30)
    q = many.positions().reshape(4, 3, 3)
    np.testing.assert_allclose(q, np.broadcast_to(single.positions(), q.shape), atol=2.0e-5)


def test_contact_newton_graph_replay_matches_eager(test, device):
    """A captured step replays the eager result."""
    model = _tower(device, (1.0, 1.0, 100.0))
    options = {"contact_newton_iterations": _BUDGET, "deterministic": wp.DeterministicMode.RUN_TO_RUN}
    eager, replay = _Run(model, **options), _Run(model, **options)
    eager.step(22)
    replay.step(2)
    with wp.ScopedCapture(device=device) as capture:
        replay.step(2)
    for _ in range(9):
        wp.capture_launch(capture.graph)
    # The capture itself runs no kernel, so the replay is two steps behind until its last launch.
    wp.capture_launch(capture.graph)
    np.testing.assert_allclose(replay.positions(), eager.positions(), atol=1.0e-6)


class TestSteelContactNewton(unittest.TestCase):
    pass


for _fn in (
    test_contact_newton_validates_its_options,
    test_contact_newton_carries_heavy_boxes,
    test_contact_newton_carries_an_offset_load_and_a_plate,
    test_contact_newton_slides_a_heavy_box_on_a_light_one,
    test_contact_newton_sticks_at_low_mass_ratios,
    test_contact_newton_falls_back_to_the_sweeps,
    test_contact_newton_solves_many_free_bodies,
    test_contact_newton_solves_each_island,
    test_contact_newton_conserves_momentum,
    test_contact_newton_leaves_other_worlds_alone,
    test_contact_newton_solves_each_world,
):
    add_function_test(TestSteelContactNewton, _fn.__name__, _fn, devices=get_test_devices())

add_function_test(
    TestSteelContactNewton,
    "test_contact_newton_graph_replay_matches_eager",
    test_contact_newton_graph_replay_matches_eager,
    devices=get_selected_cuda_test_devices(),
)


if __name__ == "__main__":
    unittest.main()
