# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Order-free solve of a friction patch's rows in SolverSteel (``contact_patch_jacobi``)."""

import math
import unittest

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverSteel
from newton.tests.unittest_utils import add_function_test, get_selected_cuda_test_devices, get_test_devices

_HALF = 0.05
_PER_CONTACT = (
    "rigid_contact_point_id",
    "rigid_contact_shape0",
    "rigid_contact_shape1",
    "rigid_contact_point0",
    "rigid_contact_point1",
    "rigid_contact_offset0",
    "rigid_contact_offset1",
    "rigid_contact_normal",
    "rigid_contact_margin0",
    "rigid_contact_margin1",
    "rigid_contact_tids",
)


def _stack_model(device, count: int, mu: float = 0.5, yaw_deg: float = 0.0, offset_mm: float = 0.0, gravity=None):
    """``count`` 10 cm boxes resting on the ground and on each other, turned by ``yaw_deg``.

    With ``offset_mm`` every box is shifted and turned by a fixed pseudo-random amount up to that size (and up to
    ``yaw_deg``)."""
    rng = np.random.default_rng(0)
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z, **({} if gravity is None else {"gravity": gravity}))
    builder.rigid_gap = 0.005
    builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=mu))
    for i in range(count):
        dx, dy = 1.0e-3 * offset_mm * rng.uniform(-1.0, 1.0, 2) if offset_mm else (0.0, 0.0)
        yaw = math.radians(yaw_deg) * (rng.uniform(-1.0, 1.0) if offset_mm else 1.0)
        body = builder.add_body(
            xform=wp.transform(
                wp.vec3(float(dx), float(dy), _HALF + 2.0 * _HALF * i),
                wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(yaw)),
            )
        )
        builder.add_shape_box(body, hx=_HALF, hy=_HALF, hz=_HALF, cfg=newton.ModelBuilder.ShapeConfig(mu=mu))
    return builder.finalize(device=device)


class _Run:
    """Steps a model eagerly; ``permute`` reorders each shape pair's contacts before the solve."""

    def __init__(self, model, deterministic=None, observe=False, **options):
        self.model = model
        if deterministic is not None:
            options["deterministic"] = deterministic
        self.solver = SolverSteel(model, **options)
        self.pipeline = (
            newton.CollisionPipeline(model)
            if deterministic is None
            else newton.CollisionPipeline(model, deterministic=deterministic)
        )
        self.contacts = self.pipeline.contacts()
        self.state_0, self.state_1, self.control = model.state(), model.state(), model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, self.state_0)
        self.observables = None
        if observe:
            kinds = {SolverSteel.ObservableKind.CONTACT_F}
            self.observables = self.solver.observables(kinds, contacts=self.contacts)

    def step(self, count=1, hz=60.0, permute=None):
        for _ in range(count):
            self.pipeline.collide(self.state_0, self.contacts)
            if permute is not None:
                _permute_within_pairs(self.contacts, permute)
            self.state_0.clear_forces()
            self.solver.step(
                self.state_0, self.state_1, self.control, self.contacts, 1.0 / hz, observables=self.observables
            )
            self.state_0, self.state_1 = self.state_1, self.state_0


def _permute_within_pairs(contacts, rng):
    """Reorder the contacts of every shape pair at random: the freedom a narrow phase has."""
    n = int(contacts.rigid_contact_count.numpy()[0])
    s0 = contacts.rigid_contact_shape0.numpy()[:n]
    s1 = contacts.rigid_contact_shape1.numpy()[:n]
    perm = np.arange(n)
    for key in {(int(a), int(b)) for a, b in zip(s0, s1, strict=True)}:
        idx = np.flatnonzero((s0 == key[0]) & (s1 == key[1]))
        perm[idx] = idx[rng.permutation(len(idx))]
    for name in _PER_CONTACT:
        array = getattr(contacts, name)
        values = array.numpy()
        values[:n] = values[perm]
        array.assign(values)


def test_contact_patch_jacobi_is_off_by_default(test, device):
    """The option defaults to off, is read-only and rejects contact compliance."""
    model = _stack_model(device, 1)
    test.assertFalse(SolverSteel(model).contact_patch_jacobi)
    solver = SolverSteel(model, contact_patch_jacobi=True)
    test.assertTrue(solver.contact_patch_jacobi)
    with test.assertRaises(AttributeError):
        solver.contact_patch_jacobi = False
    with test.assertRaisesRegex(ValueError, "contact_patch_jacobi=True does not support contact_compliance=True"):
        SolverSteel(model, contact_patch_jacobi=True, contact_compliance=True, friction_anchor_beta=0.0)


def test_contact_patch_jacobi_does_not_tip_an_aligned_stack(test, device):
    """One step from rest of a perfectly aligned frictionless stack gives no box a spin.

    The four corner contacts of a resting face are statically indeterminate; a sweep that solves them one after the
    other loads the corners it visits first more, a tipping torque (0.2-0.35 rad/s per box here with the option off).
    """
    run = _Run(_stack_model(device, 10, mu=0.0), iterations=12, contact_patch_jacobi=True)
    run.step()
    spin = float(np.abs(run.state_0.body_qd.numpy()[:, 3:]).max())
    test.assertLess(spin, 1.0e-4)


def test_contact_patch_jacobi_does_not_depend_on_contact_order(test, device):
    """The same state with each pair's contacts listed in another order gives the same next velocities.

    With the option off the spread is 0.07-0.15 rad/s for this 4-box stack (12 sweeps).
    """
    mode = wp.DeterministicMode.RUN_TO_RUN if wp.get_device(device).is_cuda else None
    velocities = []
    for seed in range(4):
        run = _Run(_stack_model(device, 4, yaw_deg=17.0), deterministic=mode, iterations=12, contact_patch_jacobi=True)
        run.step(permute=np.random.default_rng(seed) if seed else None)
        velocities.append(run.state_0.body_qd.numpy())
    spread = max(float(np.abs(v - velocities[0]).max()) for v in velocities[1:])
    test.assertLess(spread, 1.0e-4)


def test_contact_patch_jacobi_splits_a_resting_face_evenly(test, device):
    """A box at rest on the ground carries a quarter of its weight on each corner.

    With the option off the corner forces settle at 2.75 / 2.16 / 2.16 / 2.75 N: a diagonal mode that changes
    neither the force nor the moment, so the row-by-row sweep never corrects the split its order picked.
    """
    model = _stack_model(device, 1, yaw_deg=17.0)
    run = _Run(model, observe=True, iterations=12, contact_patch_jacobi=True)
    run.step(60)
    n = int(run.contacts.rigid_contact_count.numpy()[0])
    forces = run.observables.contact_f.numpy()[:n, 2]
    weight = float(model.body_mass.numpy()[0]) * 9.81
    test.assertEqual(n, 4)
    np.testing.assert_allclose(forces, -0.25 * weight, rtol=1.0e-3)


def test_contact_patch_jacobi_holds_a_box_on_a_steep_slope(test, device):
    """A cube on a slope at 0.95 of the friction angle stays put at the default 12 sweeps.

    The two friction anchors of the face are a redundant pair as well: a row-by-row sweep loads the one it visits
    first up to its friction disk, which then slips (0.2 mm of creep in 4 s here with the option off).
    """
    slope = math.atan(0.95 * 0.5)
    gravity = (0.0, -9.81 * math.sin(slope), -9.81 * math.cos(slope))
    run = _Run(
        _stack_model(device, 1, gravity=gravity), iterations=12, friction_anchor_beta=0.2, contact_patch_jacobi=True
    )
    run.step(60)
    start = run.state_0.body_q.numpy()[0].copy()
    run.step(180)
    end = run.state_0.body_q.numpy()[0]
    test.assertLess(1.0e3 * float(np.abs(end[:2] - start[:2]).max()), 0.02)


def test_contact_patch_jacobi_keeps_single_body_physics(test, device):
    """A box sliding to rest stops where it does with the option off."""
    for jacobi in (False, True):
        with test.subTest(contact_patch_jacobi=jacobi):
            model = _stack_model(device, 1, mu=0.4)
            run = _Run(model, contact_patch_jacobi=jacobi)
            run.state_0.joint_qd.assign(np.array([2.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32))
            newton.eval_fk(model, model.joint_q, run.state_0.joint_qd, run.state_0)
            run.step(90)
            # Coulomb stop distance v^2 / (2 mu g) = 0.51 m; the discrete slide stops at 0.493 m either way.
            np.testing.assert_allclose(run.state_0.body_q.numpy()[0, 0], 0.4931, atol=2.0e-3)
            test.assertLess(float(np.abs(run.state_0.body_qd.numpy()[0]).max()), 1.0e-3)


def test_contact_patch_jacobi_keeps_a_falling_stack_finite(test, device):
    """Keep stale friction rows out of a patch as a tilted stack falls and the active contact count changes."""
    run = _Run(_stack_model(device, 10, offset_mm=20.0, yaw_deg=17.0), iterations=12, contact_patch_jacobi=True)
    run.step(30)
    test.assertTrue(np.isfinite(run.state_0.body_q.numpy()).all())


def test_contact_patch_jacobi_builds_at_large_row_caps(test, device):
    """Omit the optional visit lists when they would exceed the block's shared memory budget."""
    run = _Run(
        _stack_model(device, 4),
        iterations=12,
        contact_patch_jacobi=True,
        articulation_constraint_max=800,
        free_body_constraint_max=4600,
    )
    run.step()
    test.assertTrue(np.isfinite(run.state_0.body_q.numpy()).all())


def test_contact_patch_jacobi_graph_replay_matches_eager(test, device):
    """A captured step with the option replays the eager result bit for bit (run-to-run deterministic mode)."""
    mode = wp.DeterministicMode.RUN_TO_RUN
    ends = []
    for graph in (False, True):
        run = _Run(
            _stack_model(device, 6, offset_mm=0.5, yaw_deg=2.0),
            deterministic=mode,
            iterations=12,
            contact_patch_jacobi=True,
        )
        if graph:
            run.step(2)
            with wp.ScopedCapture(device=device) as capture:
                run.step(2)
            for _ in range(14):
                wp.capture_launch(capture.graph)
        else:
            run.step(30)
        ends.append(run.state_0.body_q.numpy())
    np.testing.assert_array_equal(ends[1], ends[0])


def _split_box_model(device, free_support: bool, support_between: bool, slices: int = 2):
    """A 10 cm box made of ``slices`` slices along x resting on a support box, static or free on the ground.

    With ``support_between`` the support's shape is added after the first ``slices // 2`` slices, so the support's
    shape index lies between the box's and the narrow phase lists the box's contacts with the support with the two
    bodies in either order (the first slices' contacts have the box as body B, the others' as body A), while they all
    join one patch.
    """
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.rigid_gap = 0.005
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5)
    width = 2.0 * _HALF / slices
    support_z = -_HALF
    support = -1
    if free_support:
        builder.add_ground_plane(cfg=cfg)
        support_z = _HALF
        support = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, support_z), wp.quat_identity()))
    lift = 2.0 * _HALF if free_support else 0.0
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, _HALF + lift), wp.quat_identity()))

    def add_support():
        builder.add_shape_box(
            support,
            xform=wp.transform(wp.vec3(0.0, 0.0, 0.0 if free_support else support_z), wp.quat_identity()),
            hx=0.5,
            hy=0.5,
            hz=_HALF,
            cfg=cfg,
        )

    if not support_between:
        add_support()
    for k in range(slices):
        if support_between and k == slices // 2:
            add_support()
        x = -_HALF + width * (k + 0.5)
        builder.add_shape_box(
            body,
            xform=wp.transform(wp.vec3(x, 0.0, 0.0), wp.quat_identity()),
            hx=0.5 * width,
            hy=_HALF,
            hz=_HALF,
            cfg=cfg,
        )
    return builder.finalize(device=device), body


def test_contact_patch_jacobi_orients_rows_by_their_bodies(test, device):
    """A box of several shapes rests on a box whose shape index lies between them, with the option on.

    The box's contacts with the support all join one patch on one body pair, but the slices list the two bodies in
    opposite orders. Each row's Jacobians must be added on its own bodies' side: taking the patch head's order for
    every row launched the two-slice box (28 mm drop and 12.9 m/s on a static support, 71 mm and 48 m/s on a free
    one, on CPU). Ten slices give a 40-row patch, past the 32 rows the CUDA sweep keeps one per lane.
    """
    for slices in (2, 10):
        for free_support in (False, True):
            for support_between in (False, True):
                if slices != 2 and not support_between:
                    continue
                with test.subTest(slices=slices, free_support=free_support, support_between=support_between):
                    model, body = _split_box_model(device, free_support, support_between, slices)
                    run = _Run(model, iterations=12, contact_patch_jacobi=True)
                    start = run.state_0.body_q.numpy()[body, 2]
                    peak = 0.0
                    for _ in range(60):
                        run.step()
                        peak = max(peak, float(np.abs(run.state_0.body_qd.numpy()).max()))
                    drop_mm = 1.0e3 * float(start - run.state_0.body_q.numpy()[body, 2])
                    test.assertLess(abs(drop_mm), 0.05)
                    test.assertLess(peak, 0.01)


class TestSteelContactPatchJacobi(unittest.TestCase):
    pass


for _fn in (
    test_contact_patch_jacobi_keeps_a_falling_stack_finite,
    test_contact_patch_jacobi_is_off_by_default,
    test_contact_patch_jacobi_does_not_tip_an_aligned_stack,
    test_contact_patch_jacobi_does_not_depend_on_contact_order,
    test_contact_patch_jacobi_splits_a_resting_face_evenly,
    test_contact_patch_jacobi_holds_a_box_on_a_steep_slope,
    test_contact_patch_jacobi_keeps_single_body_physics,
    test_contact_patch_jacobi_orients_rows_by_their_bodies,
):
    add_function_test(TestSteelContactPatchJacobi, _fn.__name__, _fn, devices=get_test_devices())

add_function_test(
    TestSteelContactPatchJacobi,
    "test_contact_patch_jacobi_builds_at_large_row_caps",
    test_contact_patch_jacobi_builds_at_large_row_caps,
    devices=get_selected_cuda_test_devices(),
)
add_function_test(
    TestSteelContactPatchJacobi,
    "test_contact_patch_jacobi_graph_replay_matches_eager",
    test_contact_patch_jacobi_graph_replay_matches_eager,
    devices=get_selected_cuda_test_devices(),
)


if __name__ == "__main__":
    unittest.main()
