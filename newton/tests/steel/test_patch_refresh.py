# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""``SolverSteel(friction_patch_refresh=True)``: later substeps move the patches of nearly still pairs."""

import unittest

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverSteel
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices

_GRAVITY = 9.81
_FPS = 60
_VIEW_FIELDS = ("weight", "share", "point_a", "phi")


def _config(mu=0.5, density=1000.0):
    return newton.ModelBuilder.ShapeConfig(mu=mu, density=density)


def _add_box(builder, position, half=0.05, rotation=None, mu=0.5):
    body = builder.add_body(xform=wp.transform(position, rotation if rotation is not None else wp.quat_identity()))
    builder.add_shape_box(body, hx=half, hy=half, hz=half, cfg=_config(mu))
    return body


class _Run:
    """A stepped scene that records which builds kept or rebuilt their pairs."""

    def __init__(self, builder, device, *, refresh, velocity=None, compare=False, **options):
        self.model = builder.finalize(device=device)
        self.solver = SolverSteel(
            self.model,
            substeps=4,
            friction_patch_refresh=refresh,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            **options,
        )
        self.pipeline = newton.CollisionPipeline(self.model, deterministic=wp.DeterministicMode.RUN_TO_RUN)
        self.contacts = self.pipeline.contacts()
        self.state, self.next = self.model.state(), self.model.state()
        self.control = self.model.control()
        if velocity is not None:
            self.state.body_qd.assign(np.asarray(velocity, dtype=np.float32))
            newton.eval_ik(self.model, self.state, self.state.joint_q, self.state.joint_qd)
        self.patches = self.solver._friction_patches
        self.rebuilt = []  # per later substep: whether each contact's pair was rebuilt
        self.compared = []  # with ``compare``: row inputs of a refresh and of a full build from the same history
        build = self.patches.build
        rng = np.random.default_rng(7)

        def recording_build(*args, **kwargs):
            if compare and kwargs["same_contacts"]:
                # Give every anchor its own spring: resting anchors carry almost none.
                spring = self.patches.previous.displacement
                offset = np.zeros((*spring.shape, 3), dtype=np.float32)
                offset[:, :2] = rng.uniform(1.0e-6, 5.0e-6, offset[:, :2].shape)
                spring.assign(offset)
            build(*args, **kwargs)
            if not (refresh and kwargs["same_contacts"]):
                return
            count = int(self.contacts.rigid_contact_count.numpy()[0])
            first = self.patches._pair_first.numpy()[:count]
            self.rebuilt.append(self.patches.current.carry_failed.numpy()[first] != 0)
            if compare:
                refreshed = [getattr(self.patches.view, name).numpy()[:count].copy() for name in _VIEW_FIELDS]
                build(*args, **{**kwargs, "same_contacts": False})
                full = [getattr(self.patches.view, name).numpy()[:count].copy() for name in _VIEW_FIELDS]
                self.compared.append((refreshed, full))

        self.patches.build = recording_build

    def step(self, frames, force=None):
        velocities = []
        for _ in range(frames):
            self.state.clear_forces()
            if force is not None:
                self.state.body_f.assign(np.asarray(force, dtype=np.float32))
            self.pipeline.collide(self.state, self.contacts)
            self.solver.step(self.state, self.next, self.control, self.contacts, 1.0 / _FPS)
            self.state, self.next = self.next, self.state
            velocities.append(self.state.body_qd.numpy().copy())
        return np.stack(velocities)

    @property
    def poses(self):
        return self.state.body_q.numpy()


def _ground():
    builder = newton.ModelBuilder()
    builder.add_ground_plane(cfg=_config())
    return builder


def test_refresh_matches_a_full_build(test, device):
    """The refreshed anchors, springs and shares are those of a full build from the same history."""
    builder = _ground()
    # An elongated footprint has a distinct principal axis; a square's two diagonals tie for the anchors.
    for x, yaw in ((0.0, 0.0), (0.5, 0.3)):
        body = builder.add_body(xform=wp.transform((x, 0.0, 0.03), wp.quat_rpy(0.0, 0.0, yaw)))
        builder.add_shape_box(body, hx=0.08, hy=0.03, hz=0.03, cfg=_config())
    run = _Run(builder, device, refresh=True, compare=True)
    run.step(20, [[1.5, 1.0, 0.0, 0.0, 0.0, 0.03], [1.0, 1.5, 0.0, 0.0, 0.0, 0.03]])
    test.assertEqual(len(run.compared), 60)
    anchors = 0
    for refreshed, full in run.compared[-30:]:
        live, expected = refreshed[0] > 0.0, full[0] > 0.0
        test.assertEqual(np.count_nonzero(live), np.count_nonzero(expected))
        anchors += np.count_nonzero(live)
        # Contacts of one footprint edge tie for its anchor, so either may hold it: match anchors by position.
        points, expected_points = refreshed[2][live], full[2][expected]
        distance = np.linalg.norm(points[:, None] - expected_points[None], axis=2)
        match = distance.argmin(axis=1)
        test.assertEqual(len(set(match)), len(match))
        test.assertLess(distance.min(axis=1).max(), 2.0e-6)
        np.testing.assert_allclose(refreshed[1][live], full[1][expected][match], atol=1.0e-3, rtol=0.0)
        np.testing.assert_allclose(refreshed[3][live], full[3][expected][match], atol=1.0e-7, rtol=0.0)
        test.assertGreater(np.linalg.norm(full[3][expected], axis=1).min(), 1.0e-6)
    test.assertEqual(anchors, 30 * 4)
    test.assertFalse(np.concatenate(run.rebuilt[-30:]).any())


def test_moving_pairs_are_rebuilt_bitwise(test, device):
    """A sliding, spinning box is rebuilt at every substep, with the result of a run without the option."""
    results = []
    for refresh in (False, True):
        builder = _ground()
        _add_box(builder, wp.vec3(0.0, 0.0, 0.05))
        run = _Run(builder, device, refresh=refresh, velocity=[[3.0, 0.5, 0.0, 0.0, 0.0, 4.0]])
        velocities = run.step(15)
        results.append((velocities, run.poses))
        if refresh:
            test.assertTrue(np.concatenate(run.rebuilt).all())
    np.testing.assert_array_equal(results[0][0], results[1][0])
    np.testing.assert_array_equal(results[0][1], results[1][1])


def test_pairs_are_judged_separately(test, device):
    """A resting pair is refreshed while another pair of the same world slides."""
    builder = _ground()
    _add_box(builder, wp.vec3(0.0, 0.0, 0.05))
    _add_box(builder, wp.vec3(0.0, 1.0, 0.05))
    run = _Run(builder, device, refresh=True, velocity=[[0.0] * 6, [3.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    run.step(12)
    count = int(run.contacts.rigid_contact_count.numpy()[0])
    current = run.patches.current
    bodies = np.maximum(current.body_a.numpy()[:count], current.body_b.numpy()[:count])
    np.testing.assert_array_equal(run.rebuilt[-1], bodies == 1)
    test.assertEqual(set(bodies), {0, 1})


def test_static_friction_holds_below_the_limit(test, device):
    """A box pushed at 0.95 mu m g holds, and at 1.3 mu m g it accelerates at 0.3 mu g."""
    limit = 0.5 * _GRAVITY
    for ratio in (0.95, 1.3):
        builder = _ground()
        _add_box(builder, wp.vec3(0.0, 0.0, 0.05))
        run = _Run(builder, device, refresh=True)
        run.step(20)
        start = run.poses[0, 0]
        velocities = run.step(60, [[ratio * limit, 0.0, 0.0, 0.0, 0.0, 0.0]])[:, 0, 0]
        if ratio < 1.0:
            test.assertLess(abs(run.poses[0, 0] - start), 5.0e-6)
            test.assertFalse(run.rebuilt[-1].any())
        else:
            acceleration = (velocities[-1] - velocities[9]) * _FPS / 50.0
            test.assertAlmostEqual(acceleration / ((ratio - 1.0) * limit), 1.0, delta=1.0e-3)
            test.assertTrue(run.rebuilt[-1].all())


def test_turning_table_carries_a_box(test, device):
    """A refreshed pair whose two bodies move together keeps the box in place on a slowly turning table."""
    builder = newton.ModelBuilder()
    height = wp.transform((0.0, 0.0, 0.5), wp.quat_identity())
    table = builder.add_link(xform=height, mass=5.0, inertia=wp.mat33(0.1 * np.eye(3)))
    builder.add_shape_box(table, hx=0.2, hy=0.2, hz=0.02, cfg=_config(density=0.0))
    joint = builder.add_joint_revolute(
        -1, table, axis=(0.0, 0.0, 1.0), parent_xform=height, target_ke=0.0, target_kd=1.0e3, target_qd=0.2
    )
    builder.add_articulation([joint])
    _add_box(builder, wp.vec3(0.1, 0.0, 0.55), half=0.03)
    run = _Run(builder, device, refresh=True)

    def place():
        q = [wp.transform(*pose) for pose in run.poses]
        return np.array(wp.transform_get_translation(wp.transform_inverse(q[0]) * q[1]))

    run.step(20)
    start = place()
    velocities = run.step(120)
    test.assertAlmostEqual(velocities[-1, 1, 5], 0.2, delta=1.0e-3)
    test.assertLess(np.linalg.norm((place() - start)[:2]), 5.0e-6)
    test.assertFalse(run.rebuilt[-1].any())


def test_captured_step_matches_eager(test, device):
    """A captured graph decides per pair on the device: it refreshes at rest and rebuilds after a kick."""
    results = []
    for captured in (False, True):
        builder = _ground()
        _add_box(builder, wp.vec3(0.0, 0.0, 0.05))
        model = builder.finalize(device=device)
        solver = SolverSteel(
            model, substeps=4, friction_patch_refresh=True, deterministic=wp.DeterministicMode.RUN_TO_RUN
        )
        pipeline = newton.CollisionPipeline(model, deterministic=wp.DeterministicMode.RUN_TO_RUN)
        contacts = pipeline.contacts()
        state, other, control = model.state(), model.state(), model.control()

        def frame(state=state, other=other, solver=solver, pipeline=pipeline, contacts=contacts, control=control):
            for a, b in ((state, other), (other, state)):
                pipeline.collide(a, contacts)
                solver.step(a, b, control, contacts, 1.0 / _FPS)

        graph = None
        if captured:
            with wp.ScopedCapture(device=device) as capture:
                frame()
            graph = capture.graph
        else:
            frame()
        flags = []
        for i in range(12 if not captured else 13):
            if i == (6 if not captured else 7):
                velocity = np.array([[2.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
                state.body_qd.assign(velocity)
                newton.eval_ik(model, state, state.joint_q, state.joint_qd)
            if captured:
                wp.capture_launch(graph)
            else:
                frame()
            flags.append(bool(solver._friction_patches.current.carry_failed.numpy()[0]))
        test.assertFalse(flags[3])
        test.assertTrue(flags[-6])
        results.append(state.body_q.numpy())
    np.testing.assert_allclose(results[0], results[1], atol=1.0e-6)


def test_unsupported_combinations_raise(test, device):
    builder = _ground()
    _add_box(builder, wp.vec3(0.0, 0.0, 0.05))
    model = builder.finalize(device=device)
    for options in (
        {"friction_history_compact": True},
        {"friction_patch_limit_surface": "ellipsoid", "friction_patch_center_of_pressure": "solved"},
    ):
        with test.assertRaisesRegex(NotImplementedError, "friction_patch_refresh"):
            SolverSteel(model, substeps=2, friction_patch_refresh=True, **options)
    # One substep has nothing to refresh, so the option allocates nothing.
    test.assertFalse(SolverSteel(model, friction_patch_refresh=True)._friction_patches.refresh)


class TestSteelPatchRefresh(unittest.TestCase):
    pass


for _fn in (
    test_refresh_matches_a_full_build,
    test_moving_pairs_are_rebuilt_bitwise,
    test_pairs_are_judged_separately,
    test_static_friction_holds_below_the_limit,
    test_turning_table_carries_a_box,
    test_unsupported_combinations_raise,
):
    add_function_test(TestSteelPatchRefresh, _fn.__name__, _fn, devices=get_test_devices())
add_function_test(
    TestSteelPatchRefresh,
    "test_captured_step_matches_eager",
    test_captured_step_matches_eager,
    devices=get_cuda_test_devices(),
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
