# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Loop closures, mimic joints, pre-elimination, springs, free roots and resets of SolverSteel."""

import contextlib
import functools
import inspect
import itertools
import unittest
import warnings
from unittest import mock

import numpy as np
import warp as wp

import newton
from newton._src.core.types import MAXVAL
from newton._src.solvers.steel import kernels as steel_kernels
from newton._src.solvers.steel._testing import kernel_overrides
from newton._src.solvers.steel.friction_patches import _CARRIED_HISTORY_FIELDS
from newton._src.solvers.steel.kernels import (
    PGS_CONSTRAINT_TYPE_CONNECT,
    PGS_CONSTRAINT_TYPE_CONTACT,
    PGS_CONSTRAINT_TYPE_FRICTION,
    PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT,
    PGS_CONSTRAINT_TYPE_MIMIC,
    integrate_generalized_joints,
    remove_free_root_transport_from_qdd,
    update_qdd_from_velocity,
)
from newton.solvers import SolverFeatherstone, SolverSteel
from newton.tests.steel._fixtures import (
    _CHILD_ANCHORS,
    _REL_P,
    _build_carried_load,
    _build_four_bar,
    _build_two_revolute_chain,
    _loop_anchor_gap,
    _tree,
    set_torsion_radius,
    steel_mode_options,
)
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices


def _run(device, steps: int = 720, crank_target: float = 0.6, **solver_kwargs):
    builder = _build_four_bar()
    model = builder.finalize(device=device)
    solver = SolverSteel(model, iterations=16, baumgarte=0.1, **solver_kwargs)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    targets = model.joint_target_q.numpy().copy()
    targets[0] = crank_target
    control.joint_target_q.assign(targets)
    dt = 1.0 / 240.0
    for _ in range(steps):
        state_0.clear_forces()
        solver.step(state_0, state_1, control, None, dt)
        state_0, state_1 = state_1, state_0
    return solver, model, state_0


def _build_interleaved_four_bar():
    """Four-bar tree, then a free-jointed object articulation, then the closure BALL joint.

    Importers that parse equalities after the scene tree append loop joints last, so the
    closure falls into a later articulation's joint range.
    """
    b = newton.ModelBuilder(up_axis=newton.Axis.Z)
    z0 = 0.6
    crank = b.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, z0 - 0.1), wp.quat_identity()))
    b.add_shape_box(crank, hx=0.02, hy=0.02, hz=0.1)
    j_crank = b.add_joint_revolute(
        parent=-1,
        child=crank,
        axis=wp.vec3(0.0, 1.0, 0.0),
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, z0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()),
    )
    coupler = b.add_link(xform=wp.transform(wp.vec3(0.2, 0.0, z0 - 0.2), wp.quat_identity()))
    b.add_shape_box(coupler, hx=0.2, hy=0.02, hz=0.02)
    j_coupler = b.add_joint_revolute(
        parent=crank,
        child=coupler,
        axis=wp.vec3(0.0, 1.0, 0.0),
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, -0.1), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(-0.2, 0.0, 0.0), wp.quat_identity()),
    )
    rocker = b.add_link(xform=wp.transform(wp.vec3(0.4, 0.0, z0 - 0.1), wp.quat_identity()))
    b.add_shape_box(rocker, hx=0.02, hy=0.02, hz=0.1)
    j_rocker = b.add_joint_revolute(
        parent=-1,
        child=rocker,
        axis=wp.vec3(0.0, 1.0, 0.0),
        parent_xform=wp.transform(wp.vec3(0.4, 0.0, z0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()),
    )
    b.add_articulation([j_crank, j_coupler, j_rocker], label="four_bar")

    body = b.add_link(xform=wp.transform(wp.vec3(1.0, 0.0, 0.5), wp.quat_identity()))
    b.add_shape_sphere(body, radius=0.05)
    j_free = b.add_joint_free(child=body)
    b.add_articulation([j_free], label="free_object")

    b.add_joint_ball(
        parent=coupler,
        child=rocker,
        parent_xform=wp.transform(wp.vec3(0.2, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, -0.1), wp.quat_identity()),
    )
    b.joint_target_ke[0] = 50.0
    b.joint_target_kd[0] = 5.0
    b.joint_target_mode[0] = int(newton.JointTargetMode.POSITION)
    return b


def _build_standalone_world_root():
    b = newton.ModelBuilder(up_axis=newton.Axis.Z)
    articulated = b.add_link()
    b.add_shape_box(articulated, hx=0.05, hy=0.05, hz=0.1)
    tree_joint = b.add_joint_revolute(parent=-1, child=articulated, axis=newton.Axis.Y)
    b.add_articulation([tree_joint], label="articulated")
    standalone = b.add_link()
    b.add_shape_box(standalone, hx=0.05, hy=0.05, hz=0.1)
    standalone_joint = b.add_joint_fixed(parent=-1, child=standalone)
    return b, standalone_joint


def test_loop_joint_presence_is_stable(test, device):
    """Keep a trailing BALL loop joint out of the tree solve without destabilizing it."""
    _, _, state = _run(device, steps=120, crank_target=0.0)
    test.assertTrue(np.isfinite(state.body_q.numpy()).all())
    test.assertTrue(np.isfinite(state.joint_qd.numpy()).all())


def test_loop_closure_is_enforced(test, device):
    """Hold the four-bar's loop anchors together with the connect rows under drive."""
    _, model, state = _run(device, steps=720, crank_target=0.6)
    test.assertTrue(np.isfinite(state.body_q.numpy()).all())
    gap = _loop_anchor_gap(model, state)
    test.assertLess(gap, 2.0e-3, f"loop anchor gap {gap * 1e3:.2f} mm: four-bar not closed")


def test_open_closure_at_a_singular_pose_closes(test, device, overrides=None, dense=None):
    """Close a loop authored 1.9 m open along the axis of a straight chain, which the tree cannot move to first order.

    ``overrides`` selects the sparse direct solve, which builds its rows in its own kernel; ``dense`` is its route.
    """
    model = _tree(device, 7, loop=True)
    for preelimination in (False, True) if overrides is None else (False,):
        with test.subTest(enable_bilateral_preelimination=preelimination):
            with kernel_overrides(overrides or {}):
                solver = SolverSteel(model, enable_bilateral_preelimination=preelimination)
            if overrides is not None:
                test.assertEqual(solver._closure_direct_sparse.dense, dense)
            state_0, state_1 = model.state(), model.state()
            newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
            control = model.control()
            peak = 0.0
            for _ in range(120):
                solver.step(state_0, state_1, control, None, DT)
                state_0, state_1 = state_1, state_0
                peak = max(peak, float(np.abs(state_0.body_qd.numpy()).max()))
            test.assertTrue(np.isfinite(state_0.body_q.numpy()).all())
            test.assertTrue(np.isfinite(state_0.body_qd.numpy()).all())
            test.assertLess(peak, 100.0)
            test.assertLess(_loop_anchor_gap(model, state_0), 1.0e-3)


def test_far_open_hinge_closure_closes(test, device):
    """Close a REVOLUTE loop authored 1.9 m open, whose point and hinge rows saturate by different amounts."""
    model = _tree(device, 7, loop=True, loop_hinge=True, loop_anchor=(0.1656, 0.0, -0.0928))
    for preelimination in (False, True):
        with test.subTest(enable_bilateral_preelimination=preelimination):
            solver = SolverSteel(model, enable_bilateral_preelimination=preelimination, baumgarte=0.2)
            state_0, state_1 = model.state(), model.state()
            newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
            control = model.control()
            for _ in range(240):
                solver.step(state_0, state_1, control, None, 1.0 / 60.0)
                state_0, state_1 = state_1, state_0
            test.assertTrue(np.isfinite(state_0.body_q.numpy()).all())
            test.assertLess(_loop_anchor_gap(model, state_0, newton.JointType.REVOLUTE), 1.0e-3)


def test_open_closure_errors_saturate_together(test, device, overrides=None, dense=None):
    """Scale an open closure's normalized errors by one factor, so its correction keeps its direction.

    A world anchor 0.3 m along x and 0.25 m along y from the tip of two hinged links leaves point rows above
    ``CONNECT_PHI_MAX`` by different amounts; clamping each row instead would change the ratio between them.
    """
    for basis in ("world", "eig"):
        with test.subTest(closure_row_basis=basis):
            b = newton.ModelBuilder()
            links = [b.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.01)) for _ in range(2)]
            joints = [
                b.add_joint_revolute(
                    -1 if i == 0 else links[0],
                    link,
                    axis=(0.0, 1.0, 0.0) if i == 0 else (1.0, 0.0, 0.0),
                    parent_xform=wp.transform((0.0, 0.0, 1.5) if i == 0 else (0.0, 0.0, -0.1), wp.quat_identity()),
                    child_xform=wp.transform((0.0, 0.0, 0.1), wp.quat_identity()),
                )
                for i, link in enumerate(links)
            ]
            b.add_articulation(joints)
            parent_anchor, child_anchor = np.array([0.3, 0.25, 1.2]), np.array([0.0, 0.0, -0.1])
            b.add_joint_ball(
                -1,
                links[1],
                parent_xform=wp.transform(wp.vec3(*parent_anchor), wp.quat_identity()),
                child_xform=wp.transform(wp.vec3(*child_anchor), wp.quat_identity()),
            )
            model = b.finalize(device=device)
            with kernel_overrides(overrides or {}):
                solver = SolverSteel(model, closure_row_basis=basis)
            if overrides is not None:
                test.assertEqual(solver._closure_direct_sparse.dense, dense)
            state_0, state_1 = model.state(), model.state()
            newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
            tip = state_0.body_q.numpy()[links[1]].astype(np.float64)
            gap = parent_anchor - (tip[:3] + _quat_rotate_np(tip[3:], child_anchor))
            solver.step(state_0, state_1, model.control(), None, DT)
            slot, world = int(solver._connect_slot.numpy()[0]), int(solver._connect_world.numpy()[0])
            inv_norm = solver._connect_row_inv_norm.numpy()[0, :3].astype(np.float64)
            dirs = solver._connect_row_dir.numpy()[0, :3].astype(np.float64)
            raw = (dirs @ gap) * inv_norm
            peak = np.abs(raw).max()
            test.assertGreater(peak, steel_kernels.CONNECT_PHI_MAX)
            test.assertGreater(np.sort(np.abs(raw))[-2], steel_kernels.CONNECT_PHI_MAX)
            phi = solver._phi.numpy()[world, slot : slot + 3]
            np.testing.assert_allclose(phi, raw * (steel_kernels.CONNECT_PHI_MAX / peak), rtol=1.0e-4, atol=1.0e-6)


def _quat_rotate_np(q_xyzw, v):
    """Rotate ``v`` by the unit quaternion ``q_xyzw`` (float64)."""
    xyz, w = np.asarray(q_xyzw[:3]), float(q_xyzw[3])
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


def test_nan_world_anchor_reaches_the_state(test, device, overrides=None, dense=None):
    """Carry a NaN in a world-parent closure anchor into the state, where finiteness checks see it.

    The closure error is saturated only when finite, so the NaN does not turn into a finite pull. A BALL closure's NaN
    anchor position reaches its point rows; a REVOLUTE closure's NaN child anchor rotation reaches only its hinge rows.
    """
    nan = float("nan")
    for closure, basis in itertools.product(("ball", "revolute"), ("eig", "world")):
        with test.subTest(closure=closure, closure_row_basis=basis):
            b = newton.ModelBuilder()
            links = [b.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.01)) for _ in range(2)]
            joints = [
                b.add_joint_revolute(
                    -1 if i == 0 else links[0],
                    link,
                    axis=(0.0, 1.0, 0.0) if i == 0 else (1.0, 0.0, 0.0),
                    parent_xform=wp.transform((0.0, 0.0, 1.5) if i == 0 else (0.0, 0.0, -0.1), wp.quat_identity()),
                    child_xform=wp.transform((0.0, 0.0, 0.1), wp.quat_identity()),
                )
                for i, link in enumerate(links)
            ]
            b.add_articulation(joints)
            if closure == "ball":
                b.add_joint_ball(
                    -1,
                    links[1],
                    parent_xform=wp.transform((nan, 0.0, 1.2), wp.quat_identity()),
                    child_xform=wp.transform((0.0, 0.0, -0.1), wp.quat_identity()),
                )
            else:
                b.add_joint_revolute(
                    -1,
                    links[1],
                    axis=(0.0, 0.0, 1.0),
                    parent_xform=wp.transform((0.0, 0.0, 1.2), wp.quat_identity()),
                    child_xform=wp.transform((0.0, 0.0, -0.1), wp.quat(nan, 0.0, 0.0, 1.0)),
                )
            model = b.finalize(device=device)
            with kernel_overrides(overrides or {}):
                solver = SolverSteel(model, closure_row_basis=basis)
            if overrides is not None:
                test.assertEqual(solver._closure_direct_sparse.dense, dense)
            state_0, state_1 = model.state(), model.state()
            newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
            solver.step(state_0, state_1, model.control(), None, DT)
            test.assertFalse(np.isfinite(state_1.body_qd.numpy()).all())


def test_nan_closure_jacobian_leaves_the_row_inert(test, device, overrides=None, dense=None):
    """Leave a world-parent closure row inert when a NaN anchor makes its Jacobian non-finite, as a degenerate row.

    A NaN child anchor position (BALL) reaches the point rows' lever arms, and a NaN parent anchor rotation (REVOLUTE)
    the hinge rows' directions; every route drops such a row, so the state stays finite.
    """
    nan = float("nan")
    ident = wp.quat_identity()
    for closure, basis in itertools.product(("ball", "revolute"), ("eig", "world")):
        with test.subTest(closure=closure, closure_row_basis=basis):
            b = newton.ModelBuilder()
            links = [b.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.01)) for _ in range(2)]
            joints = [
                b.add_joint_revolute(
                    -1 if i == 0 else links[0],
                    link,
                    axis=(0.0, 1.0, 0.0) if i == 0 else (1.0, 0.0, 0.0),
                    parent_xform=wp.transform((0.0, 0.0, 1.5) if i == 0 else (0.0, 0.0, -0.1), ident),
                    child_xform=wp.transform((0.0, 0.0, 0.1), ident),
                )
                for i, link in enumerate(links)
            ]
            b.add_articulation(joints)
            if closure == "ball":
                b.add_joint_ball(
                    -1,
                    links[1],
                    parent_xform=wp.transform((0.0, 0.0, 1.2), ident),
                    child_xform=wp.transform((nan, 0.0, -0.1), ident),
                )
            else:
                b.add_joint_revolute(
                    -1,
                    links[1],
                    axis=(0.0, 0.0, 1.0),
                    parent_xform=wp.transform((0.0, 0.0, 1.2), wp.quat(nan, 0.0, 0.0, 1.0)),
                    child_xform=wp.transform((0.0, 0.0, -0.1), ident),
                )
            model = b.finalize(device=device)
            with kernel_overrides(overrides or {}):
                solver = SolverSteel(model, closure_row_basis=basis)
            if overrides is not None:
                test.assertEqual(solver._closure_direct_sparse.dense, dense)
            state_0, state_1 = model.state(), model.state()
            newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
            solver.step(state_0, state_1, model.control(), None, DT)
            test.assertTrue(np.isfinite(state_1.body_qd.numpy()).all())


def test_nan_error_along_an_inert_row_stays_out_of_the_live_rows(test, device, overrides=None, dense=None):
    """Keep a NaN closure error along an inert world axis out of the live row, on both row bases.

    Two serial X-prismatic joints leave only the X point row live, and the eigenbasis rows are then the world axes.
    """
    nan = float("nan")
    ident = wp.quat_identity()
    for basis in ("eig", "world"):
        with test.subTest(closure_row_basis=basis):
            b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
            links = [b.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.01)) for _ in range(2)]
            joints = [
                b.add_joint_prismatic(-1 if i == 0 else links[0], link, axis=(1.0, 0.0, 0.0))
                for i, link in enumerate(links)
            ]
            b.add_articulation(joints)
            b.add_joint_ball(-1, links[1], parent_xform=wp.transform((0.0, nan, 0.0), ident))
            model = b.finalize(device=device)
            with kernel_overrides(overrides or {}):
                solver = SolverSteel(model, closure_row_basis=basis)
            if overrides is not None:
                test.assertEqual(solver._closure_direct_sparse.dense, dense)
            state_0, state_1 = model.state(), model.state()
            newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
            solver.step(state_0, state_1, model.control(), None, DT)
            test.assertTrue(np.isfinite(state_1.body_qd.numpy()).all())


def test_rocker_follows_crank(test, device):
    """Move the undriven rocker coherently with the driven crank through the loop."""
    _, _, state = _run(device, steps=720, crank_target=0.6)
    q = state.joint_q.numpy()
    # Parallel four-bar (equal crank and rocker lengths): the rocker angle tracks the crank angle.
    test.assertAlmostEqual(q[2], q[0], delta=0.08)
    test.assertGreater(abs(q[2]), 0.3, "rocker did not move: loop not transmitting")


def test_nesterov_closure_velocity_matches_impulses(test, device):
    """Two ball joints at opposite ends of a hinge pin constrain the same transverse motion."""
    builder = _build_four_bar()
    closure = builder.joint_count - 1
    along_pin = wp.transform(wp.vec3(0.0, 0.04, 0.0), wp.quat_identity())
    with test.assertWarnsRegex(newton.NewtonWarning, "another joint already connects these bodies"):
        builder.add_joint_ball(
            parent=builder.joint_parent[closure],
            child=builder.joint_child[closure],
            parent_xform=wp.transform_multiply(builder.joint_X_p[closure], along_pin),
            child_xform=wp.transform_multiply(builder.joint_X_c[closure], along_pin),
        )
    model = builder.finalize(device=device)
    state, control = model.state(), model.control()
    q = state.joint_q.numpy()
    q[:3] = (0.41, -0.7, 0.23)
    state.joint_q.assign(q)
    qd = state.joint_qd.numpy()
    qd[:3] = (0.3, 0.2, 0.1)
    state.joint_qd.assign(qd)
    target = control.joint_target_q.numpy()
    target[0] = 0.6
    control.joint_target_q.assign(target)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    for iterations, schedule in itertools.product((16, 512), ("interleaved", "phased")):
        with test.subTest(iterations=iterations, schedule=schedule):
            solver = SolverSteel(model, iterations=iterations, row_schedule=schedule, nesterov_momentum=True)
            solver.step(state, model.state(), control, None, 0.01)
            count = int(solver._constraint_count.numpy()[0])
            test.assertEqual(count, 6)
            dofs = solver._world_dof_indices.numpy()[0]
            response = solver._Y_world.numpy()[0, :count].astype(np.float64)
            impulses = solver._impulses.numpy()[0, :count].astype(np.float64)
            initial = solver._v_hat.numpy()[dofs].astype(np.float64)
            # The redundant rows can carry opposing impulses. Scale the roundoff bound before cancellation.
            scale = np.max(np.abs(initial) + np.abs(impulses) @ np.abs(response))
            np.testing.assert_allclose(
                solver._v_out.numpy()[dofs],
                initial + impulses @ response,
                atol=32 * np.finfo(np.float32).eps * scale,
                rtol=0,
            )


def test_four_bar_capture_matches_eager(test, device):
    """Replay the eager four-bar trajectory from a captured step."""
    model = _build_four_bar().finalize(device=device)
    control = model.control()
    targets = model.joint_target_q.numpy().copy()
    targets[0] = 0.6
    control.joint_target_q.assign(targets)
    eager = SolverSteel(model, iterations=16, baumgarte=0.1)
    captured = SolverSteel(model, iterations=16, baumgarte=0.1)
    e0, e1 = model.state(), model.state()
    c0, c1 = model.state(), model.state()

    def step_pair(solver, s0, s1):
        solver.step(s0, s1, control, None, 1.0 / 240.0)
        solver.step(s1, s0, control, None, 1.0 / 240.0)

    step_pair(captured, c0, c1)
    step_pair(eager, e0, e1)
    # Capturing records the launches without running them.
    with wp.ScopedCapture(device=device) as capture:
        step_pair(captured, c0, c1)
    for _ in range(60):
        wp.capture_launch(capture.graph)
        step_pair(eager, e0, e1)
    np.testing.assert_allclose(c0.joint_q.numpy(), e0.joint_q.numpy(), atol=2.0e-5)
    test.assertLess(_loop_anchor_gap(model, c0), 2.0e-3)


def test_connect_ownership_survives_interleaved_articulation(test, device):
    """Keep a deferred closure with its child body's articulation."""
    b = newton.ModelBuilder(up_axis=newton.Axis.Z)
    left = b.add_link()
    b.add_shape_box(left, hx=0.05, hy=0.05, hz=0.1)
    j_left = b.add_joint_revolute(parent=-1, child=left, axis=newton.Axis.Y)
    right = b.add_link()
    b.add_shape_box(right, hx=0.05, hy=0.05, hz=0.1)
    j_right = b.add_joint_revolute(parent=-1, child=right, axis=newton.Axis.Y)
    b.add_articulation([j_left, j_right], label="closed_linkage")

    foreign = b.add_link()
    b.add_shape_sphere(foreign, radius=0.05)
    j_foreign = b.add_joint_free(child=foreign)
    b.add_articulation([j_foreign], label="foreign")

    loop_joint = b.add_joint_ball(parent=left, child=right)
    model = b.finalize(device=device)
    solver = SolverSteel(model)

    test.assertEqual(int(model.joint_articulation.numpy()[loop_joint]), -1)
    np.testing.assert_array_equal(solver._model_plan.loop_joint_articulation, np.array([-1, -1, -1, 0], dtype=np.int32))
    np.testing.assert_array_equal(solver._model_plan.articulation_joint_end, np.array([2, 3], dtype=np.int32))
    np.testing.assert_array_equal(solver._connect_art.numpy(), np.array([0], dtype=np.int32))


def check_standalone_world_root_is_not_loop_joint(test, device, **solver_kwargs):
    """An unrelated unowned world-root joint is not a closure."""
    b, standalone_joint = _build_standalone_world_root()
    model = b.finalize(device=device, skip_validation_joints=True)
    test.assertEqual(model.joint_articulation.numpy().tolist(), [0, -1])
    test.assertEqual(standalone_joint, 1)
    solver = SolverSteel(model, **solver_kwargs)
    test.assertEqual(solver._connect_count, 0)
    np.testing.assert_array_equal(solver._model_plan.loop_joint_articulation, np.array([-1, -1], dtype=np.int32))


def test_standalone_world_root_is_not_loop_joint(test, device):
    """Do not treat an unowned world-root joint as a closure on the default path."""
    check_standalone_world_root_is_not_loop_joint(test, device)


def test_propagation_standalone_world_root_is_not_loop_joint(test, device):
    """Do not treat an unowned world-root joint as a closure with propagation responses."""
    check_standalone_world_root_is_not_loop_joint(test, device, articulated_contact_response="propagation")


def test_connect_survives_foreign_joint_between_tree_and_loop(test, device):
    """Attribute a loop joint by body ownership when another articulation's joint precedes it.

    Index-range attribution would assign the closure to the free object's articulation
    and leave the four-bar open.
    """
    model = _build_interleaved_four_bar().finalize(device=device)
    solver = SolverSteel(model, iterations=16, baumgarte=0.1)
    test.assertEqual(solver._connect_count, 1, "closure row lost: loop joint attributed to the wrong articulation")

    state_0, state_1 = model.state(), model.state()
    control = model.control()
    targets = model.joint_target_q.numpy().copy()
    targets[0] = 0.6
    control.joint_target_q.assign(targets)
    gap_max = 0.0
    for _ in range(360):
        state_0.clear_forces()
        solver.step(state_0, state_1, control, None, 1.0 / 240.0)
        state_0, state_1 = state_1, state_0
        gap_max = max(gap_max, _loop_anchor_gap(model, state_0))
    test.assertTrue(np.isfinite(state_0.body_q.numpy()).all())
    test.assertLess(gap_max, 2.0e-3, f"loop closure not enforced (anchor gap {gap_max:.4f} m)")


def test_unsupported_loop_joints_are_rejected(test, device):
    """Reject loop joints other than BALL, REVOLUTE and FIXED, and closures between two dynamic articulations."""
    b = _build_four_bar()
    _expect_one_warning(
        test,
        newton.NewtonWarning,
        "another joint already connects these bodies",
        lambda: b.add_joint_prismatic(parent=1, child=2),
    )
    with test.assertRaisesRegex(NotImplementedError, "only BALL, REVOLUTE and FIXED loop-closing joints"):
        SolverSteel(b.finalize(device=device))

    b = newton.ModelBuilder(up_axis=newton.Axis.Z)
    first = b.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()))
    second = b.add_body(xform=wp.transform(wp.vec3(0.5, 0.0, 1.0), wp.quat_identity()))
    for body in (first, second):
        b.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        b.add_joint_ball(parent=first, child=second)
    with test.assertRaisesRegex(NotImplementedError, "connects articulations"):
        SolverSteel(b.finalize(device=device))


def _hinge_chain(builder, link_count):
    links, joints = [], []
    for i in range(link_count):
        link = builder.add_link(xform=wp.transform(wp.vec3(0.1 * i, 0.0, 1.0), wp.quat_identity()))
        builder.add_shape_box(link, hx=0.04, hy=0.02, hz=0.02)
        joints.append(builder.add_joint_revolute(-1 if i == 0 else links[-1], link, axis=(0.0, 1.0, 0.0)))
        links.append(link)
    builder.add_articulation(joints)


def test_cyclic_joint_ancestry_is_reported(test, device):
    """Name the lowest body on a cyclic ancestor chain, its articulation and the revisited joint.

    Covered: every world cyclic in a large batch, and a cycle in a short articulation
    next to a much longer well-formed one (the walk must not wait for the long chain).
    """
    chain = newton.ModelBuilder()
    _hinge_chain(chain, 3)

    def corrupt(model, articulations, target_offset):
        ancestor = model.joint_ancestor.numpy()
        roots = model.articulation_start.numpy()[articulations]
        ancestor[roots] = roots + target_offset
        model.joint_ancestor.assign(ancestor)

    # Every root is its own ancestor, in 4,096 worlds.
    builder = newton.ModelBuilder()
    builder.replicate(chain, 4096)
    model = builder.finalize(device=device)
    corrupt(model, np.arange(model.articulation_count), 0)
    with test.assertRaisesRegex(ValueError, r"cyclic joint ancestry .*\(body 0, articulation 0, joint 0\)"):
        SolverSteel(model)

    # One cyclic three-joint articulation between well-formed ones, beside a 48-joint chain.
    builder = newton.ModelBuilder()
    long_chain = newton.ModelBuilder()
    _hinge_chain(long_chain, 48)
    builder.add_world(long_chain)
    for _ in range(8):
        builder.add_world(chain)
    model = builder.finalize(device=device)
    cyclic = 5
    start = int(model.articulation_start.numpy()[cyclic])
    # The root's ancestor is the articulation's last joint: all three bodies are on the cycle.
    corrupt(model, np.array([cyclic]), 2)
    body = int(model.joint_child.numpy()[start])
    with test.assertRaisesRegex(
        ValueError, rf"cyclic joint ancestry .*\(body {body}, articulation {cyclic}, joint {start}\)"
    ):
        SolverSteel(model)

    # The same models are accepted once the ancestry is restored.
    ancestor = model.joint_ancestor.numpy()
    ancestor[start] = -1
    model.joint_ancestor.assign(ancestor)
    SolverSteel(model)


def test_closure_row_overflow_is_reported(test, device):
    """Drop a closure that does not fit whole, and flag the overflow."""
    model = _build_four_bar().finalize(device=device)
    solver = SolverSteel(
        model,
        solve_mode="serial",
        articulation_constraint_max=2,
        joint_limit_activation_gap=0.0,
        warn_constraint_overflow=False,
    )
    state_0, state_1 = model.state(), model.state()
    solver.step(state_0, state_1, model.control(), None, 1.0 / 240.0)
    test.assertEqual(int(solver._connect_slot.numpy()[0]), -1)
    test.assertEqual(int(solver._constraint_count.numpy()[0]), 0)
    test.assertTrue(bool(solver.constraint_overflow.numpy()[0]))


def _anchor_gaps(model, state, joints):
    """World-space parent/child anchor distances [m] of the model's loop joint frames."""
    bq = state.body_q.numpy().astype(np.float64)
    jp = model.joint_parent.numpy()
    jc = model.joint_child.numpy()
    xp = model.joint_X_p.numpy()
    xc = model.joint_X_c.numpy()

    def anchor(body, local):
        if body < 0:
            return np.asarray(local, dtype=np.float64)
        t = wp.transform(wp.vec3(*bq[body, :3]), wp.quat(*bq[body, 3:]))
        w = wp.transform_point(t, wp.vec3(*local))
        return np.array([w[0], w[1], w[2]])

    return [float(np.linalg.norm(anchor(int(jp[j]), xp[j][:3]) - anchor(int(jc[j]), xc[j][:3]))) for j in joints]


def _set_joint_enabled(model, joints, enabled):
    """Write ``Model.joint_enabled`` in place, without a notification."""
    flags = model.joint_enabled.numpy()
    flags[np.asarray(joints, dtype=np.int64)] = enabled
    model.joint_enabled.assign(flags)


def _prescribe_carrier(model, state, articulation, t, v, omega):
    """Write the carrier's free-joint pose/velocity for time ``t`` and refresh its FK."""
    q = state.joint_q.numpy()
    qd = state.joint_qd.numpy()
    angle = float(np.linalg.norm(omega)) * t
    axis = np.asarray(omega, dtype=np.float64) / max(float(np.linalg.norm(omega)), 1.0e-12)
    rot = wp.quat_from_axis_angle(wp.vec3(*axis), angle)
    q[0:3] = np.array([0.0, 0.0, 1.0]) + np.asarray(v) * t
    q[3:7] = [rot[0], rot[1], rot[2], rot[3]]
    qd[0:3] = v
    qd[3:6] = omega
    state.joint_q.assign(q)
    state.joint_qd.assign(qd)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state, indices=articulation)


def test_kinematic_parent_closure_carries_load(test, device):
    """Carry a load pinned to a moving kinematic carrier along with it.

    The three point closures hold the load at its relative pose while the carrier
    translates and spins; the closure target carries the carrier's anchor velocity.
    """
    b, carrier, load, joints = _build_carried_load()
    model = b.finalize(device=device)
    solver = SolverSteel(model, iterations=16, baumgarte=0.2)
    articulation = wp.array([int(solver._body_to_articulation.numpy()[carrier])], dtype=wp.int32, device=device)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    dt = 1.0 / 240.0
    v = np.array([0.3, 0.0, 0.1])
    omega = np.array([0.0, 0.0, 1.5])
    for i in range(240):
        _prescribe_carrier(model, state_0, articulation, i * dt, v, omega)
        state_0.clear_forces()
        solver.step(state_0, state_1, control, None, dt)
        state_0, state_1 = state_1, state_0
    _prescribe_carrier(model, state_0, articulation, 240 * dt, v, omega)

    bq = state_0.body_q.numpy().astype(np.float64)
    test.assertTrue(np.isfinite(bq).all())
    carrier_t = wp.transform(wp.vec3(*bq[carrier, :3]), wp.quat(*bq[carrier, 3:]))
    expected = wp.transform_point(carrier_t, wp.vec3(*_REL_P))
    error = np.linalg.norm(bq[load, :3] - np.array([expected[0], expected[1], expected[2]]))
    test.assertLess(error, 3.0e-3, f"load lagged the carrier by {error:.4f} m")
    for gap in _anchor_gaps(model, state_0, joints):
        test.assertLess(gap, 3.0e-3)
    # The carrier actually moved, so the closure tracked a nonzero target velocity.
    test.assertGreater(np.linalg.norm(bq[carrier, :3] - np.array([0.0, 0.0, 1.0])), 0.25)


def test_world_parent_closure_holds_hanging_load(test, device):
    """Hold a load hanging from world anchors through three point closures."""
    b, _, load, joints = _build_carried_load(world_parent=True)
    model = b.finalize(device=device)
    solver = SolverSteel(model, iterations=16, baumgarte=0.2)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    for _ in range(240):
        state_0.clear_forces()
        solver.step(state_0, state_1, control, None, 1.0 / 240.0)
        state_0, state_1 = state_1, state_0
    bq = state_0.body_q.numpy().astype(np.float64)
    test.assertTrue(np.isfinite(bq).all())
    test.assertLess(np.linalg.norm(bq[load, :3] - (np.array([0.0, 0.0, 1.0]) + _REL_P)), 3.0e-3)
    for gap in _anchor_gaps(model, state_0, joints):
        test.assertLess(gap, 3.0e-3)


def test_world_parent_closure_holds_distance_root(test, device):
    """Keep a world closure shut while a root DISTANCE joint pulls its anchor back from past its bound."""
    cap, start = 0.005, 0.02
    child_anchor = np.array([0.0, 0.0, -0.2])
    b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = b.add_link(mass=1.0, com=wp.vec3(0.05, 0.0, -0.1), inertia=wp.mat33(np.eye(3) * 1.0e-3))
    b.add_articulation([b.add_joint_distance(-1, body, max_distance=cap)])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r".*another joint already connects these bodies")
        closure = b.add_joint_ball(
            -1,
            body,
            parent_xform=wp.transform(wp.vec3(*(child_anchor + np.array([0.0, start, 0.0]))), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(*child_anchor), wp.quat_identity()),
        )
    # The anchor starts past the bound with the closure shut.
    b.joint_q[0:3] = [0.0, start, 0.0]
    model = b.finalize(device=device)
    solver = SolverSteel(model, enable_joint_limits=True)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    gaps = []
    for _ in range(120):
        solver.step(state_0, state_1, control, None, 1.0 / 480.0)
        state_0, state_1 = state_1, state_0
        gaps.extend(_anchor_gaps(model, state_0, [closure]))
    test.assertTrue(np.isfinite(gaps).all())
    test.assertLess(max(gaps), 3.0e-3)
    test.assertAlmostEqual(float(np.linalg.norm(state_0.joint_q.numpy()[0:3])), cap, delta=1.0e-4)


def test_model_edits_release_and_reanchor_closures(test, device):
    """Release closures through Model.joint_enabled, re-anchor them through joint_X_p and engage them again."""
    b, carrier, load, joints = _build_carried_load()
    model = b.finalize(device=device)
    solver = SolverSteel(model, iterations=16, baumgarte=0.2)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    dt = 1.0 / 240.0

    def run(steps):
        nonlocal state_0, state_1
        for _ in range(steps):
            state_0.clear_forces()
            solver.step(state_0, state_1, control, None, dt)
            state_0, state_1 = state_1, state_0

    _set_joint_enabled(model, joints, False)
    z0 = float(state_0.body_q.numpy()[load, 2])
    run(48)
    bq = state_0.body_q.numpy().astype(np.float64)
    test.assertGreater(z0 - float(bq[load, 2]), 0.15, "released load should free-fall")

    carrier_t = wp.transform(wp.vec3(*bq[carrier, :3]), wp.quat(*bq[carrier, 3:]))
    load_t = wp.transform(wp.vec3(*bq[load, :3]), wp.quat(*bq[load, 3:]))
    rel = wp.transform_multiply(wp.transform_inverse(carrier_t), load_t)
    joint_X_p = model.joint_X_p.numpy()
    for j, c in zip(joints, _CHILD_ANCHORS, strict=True):
        p = wp.transform_point(rel, wp.vec3(*c))
        joint_X_p[j][:3] = (p[0], p[1], p[2])
    model.joint_X_p.assign(joint_X_p)
    _set_joint_enabled(model, joints, True)
    solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
    held_z = float(bq[load, 2])
    run(120)
    bq = state_0.body_q.numpy().astype(np.float64)
    test.assertTrue(np.isfinite(bq).all())
    test.assertLess(abs(float(bq[load, 2]) - held_z), 3.0e-3, "re-engaged closure should hold the load")
    for gap in _anchor_gaps(model, state_0, joints):
        test.assertLess(gap, 3.0e-3)

    _set_joint_enabled(model, joints, False)
    run(48)
    test.assertGreater(held_z - float(state_0.body_q.numpy()[load, 2]), 0.1, "released again: must fall")


def test_disabled_loop_joint_starts_released(test, device):
    """Start a loop joint disabled in Model.joint_enabled released, and engage it by enabling it."""
    b, _, load, joints = _build_carried_load(enabled=False, world_parent=True)
    model = b.finalize(device=device)
    solver = SolverSteel(model, iterations=16, baumgarte=0.2)
    state_0, state_1 = model.state(), model.state()
    z0 = float(state_0.body_q.numpy()[load, 2])
    for _ in range(48):
        solver.step(state_0, state_1, model.control(), None, 1.0 / 240.0)
        state_0, state_1 = state_1, state_0
    test.assertGreater(z0 - float(state_0.body_q.numpy()[load, 2]), 0.15)
    test.assertEqual(solver._connect_slot.numpy().tolist(), [-1, -1, -1])

    _set_joint_enabled(model, joints, True)
    solver.step(state_0, state_1, model.control(), None, 1.0 / 240.0)
    test.assertTrue(np.all(solver._connect_slot.numpy() >= 0))


def test_kinematic_parent_turning_dynamic_is_rejected(test, device):
    """Reject a body-flag change that would turn a prescribed-parent closure into a dynamic one.

    The carrier is a kinematic body of a partially dynamic articulation and the closure
    connects it to another articulation's free body. Clearing the carrier's kinematic flag
    would leave a one-way closure between two dynamic articulations, which construction
    rejects, so the notification raises too.
    """
    b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    root = b.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
    carrier = b.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)), is_kinematic=True)
    b.add_articulation([b.add_joint_revolute(-1, root), b.add_joint_prismatic(-1, carrier, axis=newton.Axis.X)])
    load = b.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
    loop_joint = b.add_joint_ball(carrier, load)
    model = b.finalize(device=device)
    solver = SolverSteel(model, joint_limit_activation_gap=0.0)
    test.assertEqual(solver._connect_parent_prescribed.numpy().tolist(), [1])
    state_0, state_1 = model.state(), model.state()
    solver.step(state_0, state_1, model.control(), None, 0.01)

    # Unrelated flag changes and an unchanged carrier are accepted.
    flags = model.body_flags.numpy()
    solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)
    flags[root] = int(newton.BodyFlags.KINEMATIC)
    model.body_flags.assign(flags)
    solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)
    flags[root] = int(newton.BodyFlags.DYNAMIC)
    model.body_flags.assign(flags)
    solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)

    flags[carrier] = int(newton.BodyFlags.DYNAMIC)
    model.body_flags.assign(flags)
    with test.assertRaisesRegex(NotImplementedError, f"loop-closing joint {loop_joint} .* no longer kinematic"):
        solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)
    with test.assertRaisesRegex(NotImplementedError, "connects articulations 0 and 1"):
        SolverSteel(model, joint_limit_activation_gap=0.0)


def test_imported_connect_equality_is_enforced(test, device):
    """Enforce an imported MuJoCo CONNECT through its converted loop joint; reject it unconverted."""
    mjcf = """
    <mujoco>
      <worldbody>
        <body name="link" pos="0 0 1">
          <joint name="hinge" type="hinge" axis="0 1 0"/>
          <geom type="box" pos="0.3 0 0" size="0.3 0.05 0.05"/>
        </body>
      </worldbody>
      <equality><connect body1="link" anchor="0.6 0 0"/></equality>
    </mujoco>
    """
    for convert in (True, False):
        b = newton.ModelBuilder()
        if convert:
            # The converted CONNECT becomes a BALL loop joint parallel to the hinge.
            _expect_one_warning(
                test,
                newton.NewtonWarning,
                "another joint already connects these bodies",
                functools.partial(b.add_mjcf, mjcf, convert_mjc_equality_constraints=True),
            )
        else:
            b.add_mjcf(mjcf, convert_mjc_equality_constraints=False)
        model = b.finalize(device=device)
        test.assertEqual(model.mujoco.equality_constraint_count, 1)
        if not convert:
            with test.assertRaisesRegex(NotImplementedError, "equality"):
                SolverSteel(model)
            continue
        solver = SolverSteel(model, iterations=16)
        test.assertEqual(solver._connect_count, 1)
        state_0, state_1 = model.state(), model.state()
        for _ in range(120):
            solver.step(state_0, state_1, model.control(), None, 1.0 / 240.0)
            state_0, state_1 = state_1, state_0
        # The closure at the free end holds the hinge against gravity.
        test.assertLess(abs(float(state_0.joint_q.numpy()[0])), 1.0e-2)


_LOOP_JOINT = 3  # The four-bar's BALL loop joint.


def _four_bar_setup(device, world_count=1, **solver_kwargs):
    """Return a driven four-bar model (``world_count`` worlds), its solver, states and control."""
    four_bar = _build_four_bar()
    if world_count == 1:
        builder = four_bar
    else:
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        builder.replicate(four_bar, world_count)
    model = builder.finalize(device=device)
    options = {"solve_mode": "serial", "iterations": 16, "baumgarte": 0.1, **solver_kwargs}
    solver = SolverSteel(model, **options)
    control = model.control()
    targets = model.joint_target_q.numpy().reshape(world_count, -1)
    targets[:, 0] = 0.6
    control.joint_target_q.assign(targets.reshape(-1))
    return model, solver, model.state(), model.state(), control


def _step_four_bar(solver, state_0, state_1, control, steps):
    for _ in range(steps):
        state_0.clear_forces()
        solver.step(state_0, state_1, control, None, 1.0 / 240.0)
        state_0, state_1 = state_1, state_0
    return state_0, state_1


def _four_bar_gaps(model, state, world_count):
    """Loop anchor gap of every world's four-bar [m]."""
    joints_per_world = model.joint_count // world_count
    return np.array(_anchor_gaps(model, state, [w * joints_per_world + _LOOP_JOINT for w in range(world_count)]))


def check_in_place_release(test, device, **solver_kwargs):
    """Close the four-bar, then release its closure through an in-place Model.joint_enabled edit."""
    model, solver, state_0, state_1, control = _four_bar_setup(device, **solver_kwargs)
    state_0, state_1 = _step_four_bar(solver, state_0, state_1, control, 240)
    test.assertLess(_four_bar_gaps(model, state_0, 1)[0], 2.0e-3)
    _set_joint_enabled(model, [_LOOP_JOINT], False)
    state_0, state_1 = _step_four_bar(solver, state_0, state_1, control, 120)
    test.assertEqual(int(solver._connect_slot.numpy()[0]), -1)
    test.assertGreater(_four_bar_gaps(model, state_0, 1)[0], 1.0e-2, "released closure still enforced")
    _set_joint_enabled(model, [_LOOP_JOINT], True)
    state_0, state_1 = _step_four_bar(solver, state_0, state_1, control, 480)
    test.assertTrue(np.isfinite(state_0.body_q.numpy()).all())
    test.assertLess(_four_bar_gaps(model, state_0, 1)[0], 2.0e-3, "re-enabled closure did not close")


def test_in_place_release(test, device):
    """Release and re-engage a four-bar closure by editing Model.joint_enabled in place."""
    check_in_place_release(test, device)


def test_in_place_release_with_preelimination(test, device):
    """Release and re-engage a pre-eliminated four-bar closure through Model.joint_enabled."""
    check_in_place_release(test, device, enable_bilateral_preelimination=True)


def test_world_parent_release(test, device):
    """Drop a load hung from world anchors once its closures are disabled in the model."""
    b, _, load, joints = _build_carried_load(world_parent=True)
    model = b.finalize(device=device)
    solver = SolverSteel(model, iterations=16, baumgarte=0.2)
    state_0, state_1 = model.state(), model.state()
    state_0, state_1 = _step_four_bar(solver, state_0, state_1, model.control(), 60)
    z_held = float(state_0.body_q.numpy()[load, 2])
    _set_joint_enabled(model, joints, False)
    state_0, state_1 = _step_four_bar(solver, state_0, state_1, model.control(), 48)
    test.assertGreater(z_held - float(state_0.body_q.numpy()[load, 2]), 0.15)


def test_reanchor_world_parent_closure(test, device):
    """Move a world-parent closure's anchors through joint_X_p and notify_model_changed."""
    b, _, load, joints = _build_carried_load(world_parent=True)
    model = b.finalize(device=device)
    solver = SolverSteel(model, iterations=16, baumgarte=0.2)
    state_0, state_1 = model.state(), model.state()
    shift = np.array([0.05, 0.0, 0.0])
    joint_X_p = model.joint_X_p.numpy()
    joint_X_p[joints, :3] += shift
    model.joint_X_p.assign(joint_X_p)
    solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
    state_0, state_1 = _step_four_bar(solver, state_0, state_1, model.control(), 360)
    expected = np.array([0.0, 0.0, 1.0]) + _REL_P + shift
    test.assertLess(np.linalg.norm(state_0.body_q.numpy()[load, :3] - expected), 3.0e-3)
    for gap in _anchor_gaps(model, state_0, joints):
        test.assertLess(gap, 3.0e-3)


@wp.kernel
def _release_even_worlds(loop_joint: int, joints_per_world: int, joint_enabled: wp.array[bool]):
    world = wp.tid()
    joint_enabled[world * joints_per_world + loop_joint] = world % 2 != 0


def test_captured_device_release(test, device):
    """Release half of 64 worlds' closures from a kernel between replays of one captured graph."""
    world_count = 64
    model, solver, state_0, state_1, control = _four_bar_setup(device, world_count=world_count)
    state_0, state_1 = _step_four_bar(solver, state_0, state_1, control, 2)
    with wp.ScopedCapture(device=device) as capture:
        _step_four_bar(solver, state_0, state_1, control, 2)
    for _ in range(120):
        wp.capture_launch(capture.graph)
    test.assertLess(float(_four_bar_gaps(model, state_0, world_count).max()), 2.0e-3)
    wp.launch(
        _release_even_worlds,
        dim=world_count,
        inputs=[_LOOP_JOINT, model.joint_count // world_count],
        outputs=[model.joint_enabled],
        device=device,
    )
    for _ in range(60):
        wp.capture_launch(capture.graph)
    gaps = _four_bar_gaps(model, state_0, world_count)
    test.assertGreater(float(gaps[0::2].min()), 1.0e-2, "released worlds stayed closed")
    test.assertLess(float(gaps[1::2].max()), 2.0e-3, "enforced worlds opened")
    slots = solver._connect_slot.numpy()
    test.assertTrue(np.all(slots[0::2] == -1))
    test.assertTrue(np.all(slots[1::2] >= 0))


def test_replaced_joint_enabled_array(test, device):
    """Read a replaced Model.joint_enabled array eagerly, and after recapturing a graph."""
    model, solver, state_0, state_1, control = _four_bar_setup(device)
    state_0, state_1 = _step_four_bar(solver, state_0, state_1, control, 240)
    released = model.joint_enabled.numpy()
    released[_LOOP_JOINT] = False
    model.joint_enabled = wp.array(released, dtype=bool, device=device)
    solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
    state_0, state_1 = _step_four_bar(solver, state_0, state_1, control, 120)
    test.assertGreater(_four_bar_gaps(model, state_0, 1)[0], 1.0e-2)

    # A graph records the array it was captured with; recapture after replacing it.
    model.joint_enabled = wp.array(np.ones(model.joint_count, dtype=bool), dtype=bool, device=device)
    solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
    with wp.ScopedCapture(device=device) as capture:
        _step_four_bar(solver, state_0, state_1, control, 2)
    for _ in range(240):
        wp.capture_launch(capture.graph)
    test.assertLess(_four_bar_gaps(model, state_0, 1)[0], 2.0e-3)


def test_release_matches_xpbd(test, device):
    """Release world-anchored closures like SolverXPBD: both hold the load, then let it fall alike."""
    dt = 1.0 / 240.0
    trajectories = {}
    for name in ("steel", "xpbd"):
        b, _, load, joints = _build_carried_load(world_parent=True)
        model = b.finalize(device=device)
        if name == "steel":
            solver = SolverSteel(model, iterations=16, baumgarte=0.2)
        else:
            solver = newton.solvers.SolverXPBD(model, iterations=8)
        state_0, state_1 = model.state(), model.state()
        control = model.control()
        state_0, state_1 = _step_four_bar(solver, state_0, state_1, control, 60)
        z = [float(state_0.body_q.numpy()[load, 2])]
        _set_joint_enabled(model, joints, False)
        for _ in range(24):
            solver.step(state_0, state_1, control, None, dt)
            state_0, state_1 = state_1, state_0
            z.append(float(state_0.body_q.numpy()[load, 2]))
        trajectories[name] = np.asarray(z)
    held = 1.0 + _REL_P[2]
    for name, z in trajectories.items():
        test.assertAlmostEqual(z[0], held, delta=3.0e-3, msg=name)
        test.assertGreater(z[0] - z[-1], 0.02, f"{name}: released load did not fall")
    np.testing.assert_allclose(trajectories["steel"], trajectories["xpbd"], atol=3.0e-3)


def test_closure_owner_stays_awake_and_releases(test, device):
    """Keep a closure's articulation awake under sleeping, so a released closure takes effect."""
    b = _build_four_bar()
    b.add_ground_plane()
    box = b.add_body(xform=wp.transform(wp.vec3(1.0, 0.0, 0.1), wp.quat_identity()))
    b.add_shape_box(box, hx=0.1, hy=0.1, hz=0.1)
    model = b.finalize(device=device)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64)
    contacts = pipeline.contacts()
    solver = SolverSteel(
        model,
        solve_mode="serial",
        iterations=16,
        baumgarte=0.1,
        enable_sleeping=True,
        sleep_quiet_time=0.05,
        friction_anchor_beta=0.0,
    )
    control = model.control()
    targets = model.joint_target_q.numpy()
    targets[0] = 0.6
    control.joint_target_q.assign(targets)
    states = [model.state(), model.state()]

    def advance(steps):
        for _ in range(steps):
            states[0].clear_forces()
            pipeline.collide(states[0], contacts)
            solver.step(states[0], states[1], control, contacts, 1.0 / 240.0)
            states.reverse()

    advance(480)
    # The box sleeps; the four-bar owns closure rows and stays awake.
    test.assertEqual(solver._sleeping.art_awake.numpy().tolist(), [1, 0])
    test.assertLess(_four_bar_gaps(model, states[0], 1)[0], 2.0e-3)
    _set_joint_enabled(model, [_LOOP_JOINT], False)
    advance(120)
    test.assertGreater(_four_bar_gaps(model, states[0], 1)[0], 1.0e-2)


def test_propagation_closures(test, device):
    """Solve loop closures as rows of the propagation sweep, and drop them once released."""
    for enabled in (True, False):
        gaps = {}
        for response in ("immediate", "propagation"):
            model, solver, state_0, state_1, control = _four_bar_setup(device, articulated_contact_response=response)
            _set_joint_enabled(model, [_LOOP_JOINT], enabled)
            state_0, _ = _step_four_bar(solver, state_0, state_1, control, 120)
            test.assertTrue(np.all(np.isfinite(state_0.body_q.numpy())))
            gaps[response] = float(_four_bar_gaps(model, state_0, 1)[0])
        if enabled:
            # The closure holds about as tightly as the dense rows hold it.
            test.assertLess(gaps["propagation"], max(2.0 * gaps["immediate"], 1.0e-3))


def test_disabled_tree_joint_is_reported(test, device):
    """Report a tree joint disabled after construction, eagerly and under capture, until reset."""
    world_count = 4
    model, solver, state_0, state_1, control = _four_bar_setup(device, world_count=world_count)
    joints_per_world = model.joint_count // world_count
    state_0, state_1 = _step_four_bar(solver, state_0, state_1, control, 2)
    solver.check_constraint_capacity()
    _set_joint_enabled(model, [2 * joints_per_world + 1], False)
    state_0, state_1 = _step_four_bar(solver, state_0, state_1, control, 1)
    with test.assertRaisesRegex(RuntimeError, r"tree joint in worlds \[2\]"):
        solver.check_constraint_capacity()
    _set_joint_enabled(model, [2 * joints_per_world + 1], True)
    mask = wp.array([False, False, True, False, False], dtype=wp.bool, device=device)
    solver.reset(state_0, world_mask=mask)
    solver.check_constraint_capacity()

    with wp.ScopedCapture(device=device) as capture:
        _step_four_bar(solver, state_0, state_1, control, 2)
    wp.capture_launch(capture.graph)
    solver.check_constraint_capacity()
    _set_joint_enabled(model, [joints_per_world], False)
    wp.capture_launch(capture.graph)
    with test.assertRaisesRegex(RuntimeError, r"tree joint in worlds \[1\]"):
        solver.check_constraint_capacity()

    with test.assertRaisesRegex(NotImplementedError, "disabled joints in an articulation tree"):
        SolverSteel(model)


def test_imported_weld_equality_holds_the_authored_pose(test, device):
    """Hold a tilted body where an imported MuJoCo WELD authors it instead of snapping it to the world axes."""
    mjcf = """
    <mujoco>
      <worldbody>
        <body name="paddle" pos="0 0 1" euler="0 45 0">
          <joint name="hinge" type="hinge" axis="0 1 0"/>
          <geom type="box" pos="0.3 0 0" size="0.3 0.05 0.05"/>
        </body>
      </worldbody>
      <equality><weld body1="paddle"/></equality>
    </mujoco>
    """
    b = newton.ModelBuilder()
    # The converted WELD becomes a FIXED loop joint parallel to the hinge.
    _expect_one_warning(
        test, newton.NewtonWarning, "another joint already connects these bodies", lambda: b.add_mjcf(mjcf)
    )
    model = b.finalize(device=device)
    solver = SolverSteel(model, iterations=16)
    test.assertEqual(solver._connect_count, 1)
    state_0, state_1, control = model.state(), model.state(), model.control()
    q_start = state_0.body_q.numpy()[0, 3:].copy()
    for _ in range(30):
        solver.step(state_0, state_1, control, None, 1.0 / 240.0)
        state_0, state_1 = state_1, state_0
    test.assertLess(abs(float(state_0.joint_q.numpy()[0])), 1.0e-3)
    test.assertGreater(abs(float(state_0.body_q.numpy()[0, 3:] @ q_start)), 1.0 - 1.0e-6)


def test_imported_weld_with_zero_torquescale_leaves_rotation_free(test, device):
    """Pin only the anchor of a MuJoCo weld with torquescale 0, so a paddle welded at its hinge swings freely."""
    mjcf = """
    <mujoco>
      <worldbody>
        <body name="paddle" pos="0 0 1" euler="0 45 0">
          <joint name="hinge" type="hinge" axis="0 1 0"/>
          <geom type="box" pos="0.3 0 0" size="0.3 0.05 0.05"/>
        </body>
      </worldbody>
      <equality><weld body1="paddle" anchor="0 0 1" torquescale="0"/></equality>
    </mujoco>
    """
    b = newton.ModelBuilder()
    # The BALL loop joint parallels the hinge.
    with test.assertLogs("newton", level="WARNING") as logs:
        _expect_one_warning(test, newton.NewtonWarning, "another joint already connects", lambda: b.add_mjcf(mjcf))
    test.assertTrue(any("torquescale=0" in line for line in logs.output))
    model = b.finalize(device=device)
    solver = SolverSteel(model, iterations=16)
    test.assertEqual(solver._connect_count, 1)
    test.assertEqual(int(solver._connect_rows_np[0]), 3)

    # Reference: a compound pendulum about the hinge, theta'' = m g r_x(theta) / I_pivot, integrated with RK4.
    dt, steps = 1.0 / 240.0, 30
    m = float(model.body_mass.numpy()[0])
    q0 = wp.quat(*model.body_q.numpy()[0, 3:])
    r0 = np.array(wp.quat_rotate(q0, wp.vec3(*model.body_com.numpy()[0])))
    i_pivot = float(model.body_inertia.numpy()[0][1, 1]) + m * (r0[0] ** 2 + r0[2] ** 2)

    def accel(th):
        return m * 9.81 * (np.cos(th) * r0[0] + np.sin(th) * r0[2]) / i_pivot

    th, w, h = 0.0, 0.0, dt / 20
    for _ in range(20 * steps):
        k1 = (w, accel(th))
        k2 = (w + 0.5 * h * k1[1], accel(th + 0.5 * h * k1[0]))
        k3 = (w + 0.5 * h * k2[1], accel(th + 0.5 * h * k2[0]))
        k4 = (w + h * k3[1], accel(th + h * k3[0]))
        th += h * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]) / 6
        w += h * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]) / 6

    state_0, state_1, control = model.state(), model.state(), model.control()
    for _ in range(steps):
        solver.step(state_0, state_1, control, None, dt)
        state_0, state_1 = state_1, state_0
    swing = float(state_0.joint_q.numpy()[0])
    test.assertGreater(abs(th), 0.1)
    # Semi-implicit Euler leads the exact swing by about one step, (N + 1) / N = 3.3 % for N = 30.
    test.assertAlmostEqual(swing, th, delta=0.05 * abs(th))


def test_imported_weld_with_unnormalized_relpose_holds_the_same_pose(test, device):
    """Normalize an imported weld's relpose quaternion, so a scaled one gives the same frames and held pose."""
    mjcf = """
    <mujoco>
      <worldbody>
        <body name="paddle" pos="0 0 1" euler="0 45 0">
          <joint name="hinge" type="hinge" axis="0 1 0"/>
          <geom type="box" pos="0.3 0 0" size="0.3 0.05 0.05"/>
        </body>
      </worldbody>
      <equality><weld body1="paddle" anchor="0 0 1" relpose="0 0 0 {quat}"/></equality>
    </mujoco>
    """
    held = {}
    for label, quat in (("unit", "0.9238795 0 -0.3826834 0"), ("scaled", "1.847759 0 -0.7653668 0")):
        b = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(b)
        # The FIXED loop joint parallels the hinge.
        _expect_one_warning(
            test,
            newton.NewtonWarning,
            "another joint already connects",
            lambda b=b, quat=quat: b.add_mjcf(mjcf.format(quat=quat)),
        )
        model = b.finalize(device=device)
        solver = SolverSteel(model, iterations=16)
        state_0, state_1, control = model.state(), model.state(), model.control()
        for _ in range(30):
            solver.step(state_0, state_1, control, None, 1.0 / 240.0)
            state_0, state_1 = state_1, state_0
        held[label] = (
            model.joint_X_p.numpy()[1],
            model.joint_X_c.numpy()[1],
            model.mujoco.equality_constraint_relpose.numpy()[0],
            state_0.body_q.numpy()[0],
        )
    for unit, scaled in zip(held["unit"], held["scaled"], strict=True):
        np.testing.assert_allclose(scaled, unit, atol=1.0e-6)
    # The relpose is the authored pose, so the weld holds the paddle against gravity at its 45 degree tilt.
    test.assertGreater(abs(float(held["unit"][3][3:] @ model.body_q.numpy()[0, 3:])), 1.0 - 1.0e-6)


def _expect_one_warning(test, category, pattern, call):
    """Return ``call()``, requiring it to emit exactly one warning, of ``category`` and matching ``pattern``."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = call()
    test.assertEqual(len(caught), 1, [f"{w.category.__name__}: {w.message}" for w in caught])
    test.assertIs(caught[0].category, category)
    test.assertRegex(str(caught[0].message), pattern)
    return result


def _build_floating_four_bar():
    """Build a free-floating planar four-bar, without gravity, whose crank is driven against a locked rocker."""
    b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    z0 = 0.6
    base = b.add_link(xform=wp.transform(wp.vec3(0.2, 0.0, z0), wp.quat_identity()))
    b.add_shape_box(base, hx=0.25, hy=0.02, hz=0.02)
    j_free = b.add_joint_free(child=base)
    crank = b.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, z0 - 0.1), wp.quat_identity()))
    b.add_shape_box(crank, hx=0.02, hy=0.02, hz=0.1)
    j_crank = b.add_joint_revolute(
        parent=base,
        child=crank,
        axis=wp.vec3(0.0, 1.0, 0.0),
        parent_xform=wp.transform(wp.vec3(-0.2, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()),
    )
    coupler = b.add_link(xform=wp.transform(wp.vec3(0.2, 0.0, z0 - 0.2), wp.quat_identity()))
    b.add_shape_box(coupler, hx=0.2, hy=0.02, hz=0.02)
    j_coupler = b.add_joint_revolute(
        parent=crank,
        child=coupler,
        axis=wp.vec3(0.0, 1.0, 0.0),
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, -0.1), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(-0.2, 0.0, 0.0), wp.quat_identity()),
    )
    rocker = b.add_link(xform=wp.transform(wp.vec3(0.4, 0.0, z0 - 0.1), wp.quat_identity()))
    b.add_shape_box(rocker, hx=0.02, hy=0.02, hz=0.1)
    j_rocker = b.add_joint_revolute(
        parent=base,
        child=rocker,
        axis=wp.vec3(0.0, 1.0, 0.0),
        parent_xform=wp.transform(wp.vec3(0.2, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()),
        limit_lower=0.0,
        limit_upper=0.0,
    )
    b.add_articulation([j_free, j_crank, j_coupler, j_rocker])
    b.add_joint_ball(
        parent=coupler,
        child=rocker,
        parent_xform=wp.transform(wp.vec3(0.2, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, -0.1), wp.quat_identity()),
    )
    crank_dof, crank_coord = 6, 7
    b.joint_target_ke[crank_dof] = 50.0
    b.joint_target_kd[crank_dof] = 1.0
    b.joint_target_mode[crank_dof] = int(newton.JointTargetMode.POSITION)
    b.joint_target_q[crank_coord] = 0.8
    return b


def _angular_momentum(model, state) -> np.ndarray:
    """Return the system's angular momentum about the world origin [kg m^2/s]."""
    mass, com, inertia = model.body_mass.numpy(), model.body_com.numpy(), model.body_inertia.numpy()
    body_q, body_qd = state.body_q.numpy(), state.body_qd.numpy()
    total = np.zeros(3)
    for b in range(model.body_count):
        rotation = np.array(wp.quat_to_matrix(wp.quat(*body_q[b, 3:]))).reshape(3, 3)
        x_com = body_q[b, :3] + rotation @ com[b]
        total += np.cross(x_com, mass[b] * body_qd[b, :3]) + rotation @ inertia[b] @ rotation.T @ body_qd[b, 3:]
    return total


def test_open_closure_on_floating_base_conserves_angular_momentum(test, device):
    """Keep a free-floating mechanism's angular momentum while its loop closure is loaded open."""
    model = _build_floating_four_bar().finalize(device=device)
    solver = SolverSteel(model, iterations=2, enable_joint_limits=True)
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    control = model.control()
    for _ in range(300):
        solver.step(state_0, state_1, control, None, 1.0 / 500.0)
        state_0, state_1 = state_1, state_0
    test.assertGreater(_loop_anchor_gap(model, state_0), 5.0e-3, "the closure should be loaded open")
    test.assertLess(np.linalg.norm(_angular_momentum(model, state_0)), 1.0e-3)


def test_open_world_closure_pulls_at_child_anchor(test, device):
    """Pull a free load toward an offset world anchor through its center of mass without spinning it."""
    b = newton.ModelBuilder(up_axis=newton.Axis.Z)
    load = b.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()))
    b.add_shape_box(load, hx=0.04, hy=0.04, hz=0.04)
    # The child anchor is the load's center of mass; the world anchor sits 5 cm to the side.
    _expect_one_warning(
        test,
        newton.NewtonWarning,
        "another joint already connects these bodies",
        lambda: b.add_joint_ball(
            parent=-1, child=load, parent_xform=wp.transform(wp.vec3(0.05, 0.0, 1.0), wp.quat_identity())
        ),
    )
    model = b.finalize(device=device)
    solver = SolverSteel(model, iterations=16, baumgarte=0.2)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    spin = 0.0
    for _ in range(120):
        solver.step(state_0, state_1, control, None, 1.0 / 240.0)
        state_0, state_1 = state_1, state_0
        spin = max(spin, float(np.linalg.norm(state_0.body_qd.numpy()[load, 3:])))
    test.assertLess(np.linalg.norm(state_0.body_q.numpy()[load, :3] - np.array([0.05, 0.0, 1.0])), 3.0e-3)
    test.assertLess(spin, 1.0e-3)


def test_open_closure_from_fixed_root_pulls_at_child_anchor(test, device):
    """Pull a pendulum load toward an anchor on its fixed root through its center of mass without spinning it."""
    b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    root_xform = wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity())
    root = b.add_link(xform=root_xform)
    b.add_shape_box(root, hx=0.05, hy=0.05, hz=0.05)
    load = b.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.8), wp.quat_identity()))
    b.add_shape_box(load, hx=0.04, hy=0.04, hz=0.04)
    b.add_articulation(
        [
            b.add_joint_fixed(parent=-1, child=root, parent_xform=root_xform),
            b.add_joint_ball(
                parent=root, child=load, child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.2), wp.quat_identity())
            ),
        ]
    )
    # The child anchor is the load's center of mass; the root anchor is 5 cm away and out of the rod's reach.
    _expect_one_warning(
        test,
        newton.NewtonWarning,
        "another joint already connects these bodies",
        lambda: b.add_joint_ball(
            parent=root, child=load, parent_xform=wp.transform(wp.vec3(0.03, 0.04, -0.2), wp.quat_identity())
        ),
    )
    model = b.finalize(device=device)
    solver = SolverSteel(model, iterations=16, baumgarte=0.2)
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    control = model.control()
    spin = 0.0
    for _ in range(120):
        solver.step(state_0, state_1, control, None, 1.0 / 240.0)
        state_0, state_1 = state_1, state_0
        body_q, body_qd = state_0.body_q.numpy(), state_0.body_qd.numpy()
        rod_axis = np.array(wp.quat_to_matrix(wp.quat(*body_q[load, 3:]))).reshape(3, 3)[:, 2]
        spin = max(spin, abs(float(rod_axis @ body_qd[load, 3:])))
    test.assertGreater(_loop_anchor_gap(model, state_0), 5.0e-3, "the closure should stay open")
    test.assertLess(spin, 1.0e-3)


def test_open_closure_from_kinematic_root_pulls_at_child_anchor(test, device):
    """Pull a pendulum load toward an anchor on its kinematic free root through its center of mass without spinning it."""
    b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    root = b.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()), is_kinematic=True)
    b.add_shape_box(root, hx=0.05, hy=0.05, hz=0.05)
    load = b.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.8), wp.quat_identity()))
    b.add_shape_box(load, hx=0.04, hy=0.04, hz=0.04)
    b.add_articulation(
        [
            b.add_joint_free(child=root),
            b.add_joint_ball(
                parent=root, child=load, child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.2), wp.quat_identity())
            ),
        ]
    )
    # The root's free joint keeps response DOFs, but they are kinematic, so only the load takes the impulse.
    _expect_one_warning(
        test,
        newton.NewtonWarning,
        "another joint already connects these bodies",
        lambda: b.add_joint_ball(
            parent=root, child=load, parent_xform=wp.transform(wp.vec3(0.03, 0.04, -0.2), wp.quat_identity())
        ),
    )
    model = b.finalize(device=device)
    solver = SolverSteel(model, iterations=16, baumgarte=0.2)
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    control = model.control()
    spin = 0.0
    for _ in range(120):
        solver.step(state_0, state_1, control, None, 1.0 / 240.0)
        state_0, state_1 = state_1, state_0
        body_q, body_qd = state_0.body_q.numpy(), state_0.body_qd.numpy()
        rod_axis = np.array(wp.quat_to_matrix(wp.quat(*body_q[load, 3:]))).reshape(3, 3)[:, 2]
        spin = max(spin, abs(float(rod_axis @ body_qd[load, 3:])))
    test.assertGreater(_loop_anchor_gap(model, state_0), 5.0e-3, "the closure should stay open")
    test.assertLess(spin, 1.0e-3)


class TestSteelConnect(unittest.TestCase):
    pass


class TestSteelPrescribedParentConnect(unittest.TestCase):
    pass


class TestSteelConnectPropagation(unittest.TestCase):
    pass


class TestSteelConnectModelEdits(unittest.TestCase):
    pass


cuda_devices = get_cuda_test_devices()


for _name in (
    "test_loop_joint_presence_is_stable",
    "test_loop_closure_is_enforced",
    "test_rocker_follows_crank",
    "test_four_bar_capture_matches_eager",
    "test_connect_ownership_survives_interleaved_articulation",
    "test_standalone_world_root_is_not_loop_joint",
    "test_connect_survives_foreign_joint_between_tree_and_loop",
    "test_unsupported_loop_joints_are_rejected",
    "test_cyclic_joint_ancestry_is_reported",
    "test_closure_row_overflow_is_reported",
    "test_imported_connect_equality_is_enforced",
    "test_imported_weld_equality_holds_the_authored_pose",
    "test_imported_weld_with_zero_torquescale_leaves_rotation_free",
    "test_imported_weld_with_unnormalized_relpose_holds_the_same_pose",
    "test_open_closure_on_floating_base_conserves_angular_momentum",
    "test_open_world_closure_pulls_at_child_anchor",
    "test_open_closure_from_fixed_root_pulls_at_child_anchor",
    "test_open_closure_from_kinematic_root_pulls_at_child_anchor",
):
    add_function_test(TestSteelConnect, _name, globals()[_name], devices=cuda_devices)


for _name in (
    "test_open_closure_at_a_singular_pose_closes",
    "test_far_open_hinge_closure_closes",
    "test_open_closure_errors_saturate_together",
    "test_nan_world_anchor_reaches_the_state",
    "test_nan_closure_jacobian_leaves_the_row_inert",
    "test_nan_error_along_an_inert_row_stays_out_of_the_live_rows",
):
    add_function_test(TestSteelConnect, _name, globals()[_name], devices=get_test_devices())


for _name in (
    "test_kinematic_parent_closure_carries_load",
    "test_world_parent_closure_holds_hanging_load",
    "test_world_parent_closure_holds_distance_root",
    "test_model_edits_release_and_reanchor_closures",
    "test_disabled_loop_joint_starts_released",
    "test_kinematic_parent_turning_dynamic_is_rejected",
):
    add_function_test(TestSteelPrescribedParentConnect, _name, globals()[_name], devices=cuda_devices)


for _name in (
    "test_in_place_release",
    "test_in_place_release_with_preelimination",
    "test_world_parent_release",
    "test_reanchor_world_parent_closure",
    "test_captured_device_release",
    "test_replaced_joint_enabled_array",
    "test_release_matches_xpbd",
    "test_closure_owner_stays_awake_and_releases",
    "test_propagation_closures",
    "test_disabled_tree_joint_is_reported",
):
    add_function_test(TestSteelConnectModelEdits, _name, globals()[_name], devices=cuda_devices)


add_function_test(
    TestSteelConnectPropagation,
    "test_propagation_standalone_world_root_is_not_loop_joint",
    test_propagation_standalone_world_root_is_not_loop_joint,
    devices=cuda_devices,
)


DT = 1.0 / 240.0


class TestPreeliminationSignature(unittest.TestCase):
    def test_options_are_keyword_only(self):
        """Expose the pre-elimination options as keyword-only, with the switch off by default."""
        parameters = inspect.signature(SolverSteel).parameters
        for name, default in (
            ("enable_bilateral_preelimination", False),
            ("bilateral_preelimination_include_mimics", True),
        ):
            with self.subTest(option=name):
                self.assertEqual(parameters[name].kind, inspect.Parameter.KEYWORD_ONLY)
                self.assertIs(parameters[name].default, default)


class TestPreeliminationKernels(unittest.TestCase):
    """Kernel-level contracts of the connect rows and the regularized elimination, on CPU."""

    def test_connect_rows_are_normalized(self):
        """Scale each connect row to a unit Jacobian so a short lever arm does not weaken it."""
        device = "cpu"

        def arr(values, dtype=int):
            return wp.array(values, dtype=dtype, device=device)

        J = wp.zeros((1, 3, 1), dtype=float, device=device)
        phi = wp.zeros((1, 3), dtype=float, device=device)
        target = wp.zeros((1, 3), dtype=float, device=device)
        inv_norm = wp.zeros((1, 3), dtype=float, device=device)
        # A world anchor and one rotational child DOF with a 2 mm lever arm.
        wp.launch(
            steel_kernels.populate_connect_J_for_size,
            dim=steel_kernels.CONNECT_MAX_ROWS,
            inputs=[
                arr([0]),
                arr([0]),
                arr([0]),
                arr([0]),
                1,
                arr([0]),
                arr([0]),
                arr([0]),
                arr([-1]),
                arr([0]),
                arr([3]),
                wp.zeros(1, dtype=wp.vec3, device=device),
                arr([[0.002, 0.001, 0.0, 0.0, 0.0, 0.0, 1.0]], wp.transform),
                arr([[0.002, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], wp.transform),
                arr([1]),
                arr([0]),
                arr([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], wp.transform),
                wp.zeros(1, dtype=wp.spatial_vector, device=device),
                wp.zeros(1, dtype=wp.vec3, device=device),
                arr([0]),
                arr([-1]),
                arr([0, 1]),
                arr([[0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], wp.spatial_vector),
                wp.zeros(2, dtype=wp.vec3, device=device),  # body_rel_t: body_q sits at the origin
                wp.zeros(1, dtype=wp.vec3, device=device),  # articulation_ref_t
                wp.zeros(1, dtype=wp.vec3, device=device),  # joint pivot: the hinge at the origin
                arr([int(newton.JointType.REVOLUTE)]),  # joint_type
                arr([0]),  # articulation_start
                arr([0]),  # joint_child
                arr([0, 0]),  # body_to_articulation
                0,  # defer
            ],
            outputs=[
                J,
                wp.zeros((1, 3), dtype=int, device=device),
                wp.zeros((1, 3), dtype=int, device=device),
                wp.zeros((1, 3), dtype=float, device=device),
                phi,
                target,
                inv_norm,
                wp.zeros(1, dtype=int, device=device),
                wp.zeros((1, 6), dtype=wp.vec3, device=device),
                wp.zeros((1, 2), dtype=wp.vec3, device=device),
            ],
            device=device,
        )
        # Unnormalized, the row would be J = -0.002 with phi = 0.001.
        self.assertAlmostEqual(float(J.numpy()[0, 1, 0]), -1.0, places=5)
        self.assertAlmostEqual(float(phi.numpy()[0, 1]), 0.5, places=5)
        self.assertAlmostEqual(float(inv_norm.numpy()[0, 1]), 500.0, delta=1.0e-2)

    def test_regularized_projection_leaves_documented_residual(self):
        """Leave the residual ``R (S + R)^-1 (J_B v + b_B)`` of the regularized block factor.

        With ``H = I``, a bilateral row ``J_B = [1, -1]`` (``S = 2``) and a second row
        ``[1, 0]``, the projection of ``v = [1, 0]`` and the corrected response of the second
        row both keep the factor ``R / (S + R)`` of their bilateral violation, with
        ``R = 1e-3 S + 1e-7``. The elimination is not exact.
        """
        device = "cpu"

        def arr(values, dtype=int):
            return wp.array(values, dtype=dtype, device=device)

        J = arr([[[1.0, -1.0], [1.0, 0.0]]], float)
        Y = arr(J.numpy(), float)
        slots = wp.full(8, -1, dtype=int, device=device)
        nB = wp.zeros(1, dtype=int, device=device)
        S = wp.zeros(64, dtype=float, device=device)
        reg = wp.zeros(8, dtype=float, device=device)
        LS = wp.zeros(64, dtype=float, device=device)
        reg_rel, reg_floor = 1.0e-3, 1.0e-7
        wp.launch(
            steel_kernels.preelim_setup_for_size,
            dim=1,
            inputs=[
                arr([0]),
                arr([0]),
                arr([0]),
                arr([0, 1]),
                arr([0]),
                1,
                arr([-1]),
                arr([-1]),
                arr([3]),
                0,
                J,
                Y,
                2,
                reg_rel,
                reg_floor,
            ],
            outputs=[slots, nB, S, reg, LS],
            device=device,
        )
        v = arr([1.0, 0.0], float)
        wp.launch(
            steel_kernels.preelim_project_velocity_for_size,
            dim=1,
            inputs=[
                arr([0]),
                arr([0]),
                arr([0]),
                arr([0]),
                slots,
                nB,
                LS,
                J,
                Y,
                wp.zeros((1, 2), dtype=float, device=device),
                2,
            ],
            outputs=[v],
            device=device,
        )
        wp.launch(
            steel_kernels.preelim_correct_Y_for_size,
            dim=2,
            inputs=[arr([0]), arr([0]), arr([0]), arr([2]), slots, nB, LS, J, 2, 2, 1],
            outputs=[Y],
            device=device,
        )
        s_block = 2.0
        regularizer = reg_rel * s_block + reg_floor
        self.assertAlmostEqual(float(reg.numpy()[0]), regularizer, places=7)
        expected = regularizer / (s_block + regularizer)
        residual = float(v.numpy()[0] - v.numpy()[1])
        leak = float(J.numpy()[0, 0] @ Y.numpy()[0, 1])
        np.testing.assert_allclose([residual, leak], [expected, expected], rtol=1.0e-3)
        self.assertGreater(residual, 0.0)


def _run_four_bar(device, steps: int = 720, crank_target: float = 0.6, iterations: int = 2, **solver_kwargs):
    """Drive the four-bar and track the worst loop-anchor gap.

    Runs at a low iteration count on purpose: with iterative connect rows the anchor gap
    is limited by convergence (about 0.5 mm at 2 iterations), while pre-elimination
    keeps it small at the same budget.
    """
    model = _build_four_bar().finalize(device=device)
    solver = SolverSteel(model, iterations=iterations, baumgarte=0.1, **solver_kwargs)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    targets = model.joint_target_q.numpy().copy()
    targets[0] = crank_target
    control.joint_target_q.assign(targets)
    gap_max = 0.0
    for _ in range(steps):
        state_0.clear_forces()
        solver.step(state_0, state_1, control, None, DT)
        state_0, state_1 = state_1, state_0
        gap_max = max(gap_max, _loop_anchor_gap(model, state_0))
    return solver, model, state_0, gap_max


def _build_overcapacity_mixed_bilateral_model(device):
    """Build one articulation with three connect rows and six mimic rows."""
    builder = _build_four_bar()
    # Six rows on one follower need joint equalities; joint-owned mimics allow one per joint.
    for _ in range(6):
        newton.solvers.mujoco.add_equality_joint(builder, 1, 0)
    return builder.finalize(device=device)


def test_default_preserves_all_bilateral_trajectory(test, device):
    """Match explicit elimination of every bilateral row with the implicit default."""
    builder = _build_four_bar()
    builder.set_joint_mimic(1, 0)
    model = builder.finalize(device=device)
    solvers = [
        SolverSteel(model, iterations=8, enable_bilateral_preelimination=True, **options)
        for options in ({}, {"bilateral_preelimination_include_mimics": True})
    ]
    states = [(model.state(), model.state()) for _ in solvers]
    control = model.control()
    targets = model.joint_target_q.numpy().copy()
    targets[0] = 0.6
    control.joint_target_q.assign(targets)
    for _ in range(32):
        for index, solver in enumerate(solvers):
            state_in, state_out = states[index]
            state_in.clear_forces()
            solver.step(state_in, state_out, control, None, DT)
            states[index] = (state_out, state_in)
        for attribute in ("joint_q", "joint_qd", "body_q", "body_qd"):
            a, b = [getattr(pair[0], attribute).numpy() for pair in states]
            test.assertTrue(np.isfinite(a).all())
            np.testing.assert_array_equal(a, b)
    for solver in solvers:
        test.assertTrue(solver.bilateral_preelimination_include_mimics)
        test.assertTrue(solver._preelim_active)
        count = int(solver._preelim_nB.numpy()[0])
        slots = solver._preelim_slots.numpy()[:count]
        selected_types = solver._row_type.numpy()[0, slots]
        test.assertEqual(int(np.count_nonzero(selected_types == PGS_CONSTRAINT_TYPE_MIMIC)), 1)
        test.assertGreater(int(np.count_nonzero(selected_types == PGS_CONSTRAINT_TYPE_CONNECT)), 0)


def test_mimics_can_remain_iterative_when_total_rows_exceed_capacity(test, device):
    """Eliminate the connect rows while excess mimic rows stay iterative."""
    model = _build_overcapacity_mixed_bilateral_model(device)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        solver_all = SolverSteel(model, enable_bilateral_preelimination=True)
    test.assertFalse(solver_all._preelim_active)
    test.assertTrue(any("9 bilateral rows" in str(w.message) for w in caught))

    solver = SolverSteel(
        model,
        solve_mode="serial",
        iterations=8,
        enable_bilateral_preelimination=True,
        bilateral_preelimination_include_mimics=False,
    )
    test.assertTrue(solver._preelim_active)
    test.assertEqual(solver._preelim_count, 1)

    state_0, state_1 = model.state(), model.state()
    control = model.control()
    for _ in range(16):
        state_0.clear_forces()
        solver.step(state_0, state_1, control, None, DT)
        state_0, state_1 = state_1, state_0

    test.assertTrue(np.isfinite(state_0.body_q.numpy()).all())
    count = int(solver._preelim_nB.numpy()[0])
    test.assertGreater(count, 0)
    test.assertLessEqual(count, 3)
    selected_types = solver._row_type.numpy()[0, solver._preelim_slots.numpy()[:count]]
    np.testing.assert_array_equal(selected_types, np.full(count, PGS_CONSTRAINT_TYPE_CONNECT))
    counts = solver._constraint_count.numpy()
    rows = solver._row_type.numpy()
    seen = {int(row) for world in range(rows.shape[0]) for row in rows[world, : counts[world]]}
    test.assertIn(int(PGS_CONSTRAINT_TYPE_CONNECT), seen)
    test.assertIn(int(PGS_CONSTRAINT_TYPE_MIMIC), seen)


def test_closure_held_at_low_iterations(test, device):
    """Hold the loop closure tight at a low iteration count with pre-elimination.

    At 2 iterations the iterative connect rows cannot converge (the anchor gap stays
    near half a millimetre); the regularized elimination holds the closure 100x tighter
    through the same driven stroke.
    """
    solver_off, _, _, gap_off = _run_four_bar(device)
    test.assertFalse(solver_off._preelim_active)
    solver_on, _, state_on, gap_on = _run_four_bar(device, enable_bilateral_preelimination=True)
    test.assertTrue(solver_on._preelim_active)
    test.assertEqual(solver_on._preelim_count, 1)

    test.assertTrue(np.isfinite(state_on.body_q.numpy()).all())
    test.assertGreater(gap_off, 1.0e-4, "iterative baseline unexpectedly tight; the comparison is meaningless")
    test.assertLess(gap_on, 2.0e-5, f"pre-eliminated closure gap {gap_on:.2e} m too loose")
    test.assertLess(gap_on, 0.01 * gap_off, f"expected >100x tightening, got {gap_off / max(gap_on, 1e-12):.1f}x")


def test_mimic_held_at_low_iterations(test, device):
    """Hold an eliminated mimic row coupled to a closure at one iteration.

    In the parallel four-bar the coupler joint angle is minus the crank angle; a mimic row
    stating the same relationship competes with the connect rows in an iterative sweep. The eliminated error is float32
    rounding of the joint angles (about 6e-8 rad per ulp at 0.6 rad): within 16 ulp with world-axis closure rows, and
    within 64 ulp with the default rows, whose in-plane directions the elimination regularizes differently.
    """
    for basis, bound in (("world", 1.0e-6), ("eig", 4.0e-6)):
        errors = []
        for enabled in (False, True):
            builder = _build_four_bar()
            builder.set_joint_mimic(1, 0, coeffs=(0.0, -1.0))
            model = builder.finalize(device=device)
            solver = SolverSteel(
                model,
                solve_mode="serial",
                iterations=1,
                baumgarte=0.1,
                enable_bilateral_preelimination=enabled,
                closure_row_basis=basis,
            )
            test.assertEqual(solver._preelim_active, enabled)
            state_0, state_1 = model.state(), model.state()
            control = model.control()
            targets = model.joint_target_q.numpy().copy()
            targets[0] = 0.6
            control.joint_target_q.assign(targets)
            worst = 0.0
            for _ in range(480):
                solver.step(state_0, state_1, control, None, DT)
                state_0, state_1 = state_1, state_0
                q = state_0.joint_q.numpy()
                worst = max(worst, abs(float(q[1] + q[0])))
            test.assertGreater(abs(float(q[0])), 0.5)
            errors.append(worst)
        with test.subTest(closure_row_basis=basis):
            test.assertGreater(
                errors[0], 1.0e-5, "iterative baseline unexpectedly tight; the comparison is meaningless"
            )
            test.assertLess(errors[1], bound)
            test.assertLess(errors[1], 0.01 * errors[0], f"iterative {errors[0]:.2e} vs eliminated {errors[1]:.2e}")


def test_preelimination_with_free_body_in_world(test, device):
    """Leave an eliminated, contacting four-bar unchanged by a free body elsewhere in its world.

    The four-bar's coupler rests on the ground, so its contact rows are corrected by the
    elimination. Adding a separate free box gives the world two size groups and the
    gathered (not aliased) world response; the correction must reach it.
    """
    trajectories = []
    for with_box in (False, True):
        builder = _build_four_bar()
        # The coupler's underside is at 0.38 m and starts in contact.
        builder.add_ground_plane(height=0.385)
        if with_box:
            box = builder.add_body(xform=wp.transform(wp.vec3(0.8, 0.0, 0.585), wp.quat_rpy(0.2, 0.1, 0.3)))
            builder.add_shape_box(box, hx=0.08, hy=0.08, hz=0.06)
        model = builder.finalize(device=device)
        solver = SolverSteel(
            model,
            solve_mode="serial",
            iterations=2,
            baumgarte=0.1,
            articulation_constraint_max=64,
            enable_bilateral_preelimination=True,
        )
        test.assertTrue(solver._preelim_active)
        test.assertEqual(solver._jy_world_aliased, not with_box)
        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()
        state_0, state_1 = model.state(), model.state()
        control = model.control()
        targets = model.joint_target_q.numpy().copy()
        targets[0] = 0.6
        control.joint_target_q.assign(targets)
        trajectory = []
        for _ in range(120):
            pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, DT)
            state_0, state_1 = state_1, state_0
            trajectory.append(state_0.joint_q.numpy()[:3].copy())
        test.assertTrue(np.isfinite(state_0.body_q.numpy()).all())
        test.assertFalse(bool(solver.constraint_overflow.numpy().any()))
        trajectories.append(np.asarray(trajectory))
    np.testing.assert_allclose(trajectories[1], trajectories[0], atol=1.0e-4)


def test_mechanism_behavior_preserved(test, device):
    """Keep the rocker tracking the crank through the closed loop (parallel four-bar)."""
    _, _, state, _ = _run_four_bar(device, enable_bilateral_preelimination=True, iterations=16)
    q = state.joint_q.numpy()
    test.assertAlmostEqual(q[2], q[0], delta=0.08)
    test.assertGreater(abs(q[2]), 0.3, "rocker did not move: loop not transmitting")


def test_rows_remain_allocated(test, device):
    """Keep eliminated rows in their dense slots and in the sweep."""
    solver, _, _, _ = _run_four_bar(device, steps=60, enable_bilateral_preelimination=True)
    counts = solver._constraint_count.numpy()
    rows = solver._row_type.numpy()
    seen = set()
    for w in range(rows.shape[0]):
        seen.update(rows[w, : counts[w]].tolist())
    test.assertIn(int(PGS_CONSTRAINT_TYPE_CONNECT), seen)


def test_prescribed_parent_closure_warns_and_falls_back(test, device):
    """Disable elimination for the whole solver when a closure has a kinematic parent; a world parent is eliminated."""
    b, _, _, _ = _build_carried_load()
    with test.assertWarnsRegex(newton.NewtonWarning, "kinematic parent.*whole solver"):
        solver = SolverSteel(b.finalize(device=device), enable_bilateral_preelimination=True)
    test.assertFalse(solver._preelim_active)
    test.assertEqual(solver._connect_count, 3)

    # An eligible four-bar is eliminated alone, and next to a world-parent closure too: the world does not move.
    eligible = SolverSteel(
        _build_four_bar().finalize(device=device), solve_mode="serial", enable_bilateral_preelimination=True
    )
    test.assertTrue(eligible._preelim_active)
    b = _build_four_bar()
    load = b.add_body(xform=wp.transform(wp.vec3(1.0, 0.0, 0.5), wp.quat_identity()))
    b.add_shape_box(load, hx=0.04, hy=0.04, hz=0.04)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r".*another joint already connects these bodies")
        b.add_joint_ball(-1, load, parent_xform=wp.transform(wp.vec3(1.0, 0.0, 0.5), wp.quat_identity()))
    with warnings.catch_warnings():
        warnings.simplefilter("error", newton.NewtonWarning)
        mixed = SolverSteel(b.finalize(device=device), enable_bilateral_preelimination=True)
    test.assertTrue(mixed._preelim_active)
    test.assertEqual(mixed._preelim_count, 2)
    test.assertEqual(mixed._connect_count, 2)


def _slide_on_world_closed_platform(device, platform_mass, closure, **solver_kwargs):
    """Return the platform's displacement [m], its spin [rad/s] and the box speed [m/s] after 16 steps at 240 Hz.

    An 8 kg box slides at 0.9 m/s (``mu`` 0.3), 0.5 m off the platform's center, on a platform link on a free tree
    joint that a loop closure to the world holds: ``"weld"`` (FIXED) or ``"hinge"`` (REVOLUTE about z). ``"tree_hinge"``
    is the reference: the platform on a tree REVOLUTE joint about z, without a closure.
    """
    b = newton.ModelBuilder(up_axis=newton.Axis.Z)
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.3, density=0.0)
    inertia = wp.mat33(np.eye(3, dtype=np.float32) * platform_mass)
    platform = b.add_link(mass=platform_mass, inertia=inertia)
    if closure == "tree_hinge":
        b.add_articulation([b.add_joint_revolute(parent=-1, child=platform, axis=(0.0, 0.0, 1.0))])
    else:
        b.add_articulation([b.add_joint_free(parent=-1, child=platform)])
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r".*another joint already connects these bodies")
            if closure == "weld":
                b.add_joint_fixed(parent=-1, child=platform)
            else:
                b.add_joint_revolute(parent=-1, child=platform, axis=(0.0, 0.0, 1.0))
    b.add_shape_box(platform, hx=5.0, hy=1.0, hz=0.05, cfg=cfg)
    box_inertia = wp.mat33(np.eye(3, dtype=np.float32) * (8.0 * 2.0 * 0.1 * 0.1 / 3.0))
    box = b.add_body(xform=wp.transform(wp.vec3(0.0, 0.5, 0.15), wp.quat_identity()), mass=8.0, inertia=box_inertia)
    b.add_shape_box(box, hx=0.1, hy=0.1, hz=0.1, cfg=cfg)
    model = b.finalize(device=device)
    solver = SolverSteel(model, **solver_kwargs)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    state_0, state_1, control = model.state(), model.state(), model.control()
    box_joint = int(np.flatnonzero(model.joint_child.numpy() == box)[0])
    joint_qd = state_0.joint_qd.numpy()
    joint_qd[model.joint_qd_start.numpy()[box_joint]] = 0.9
    state_0.joint_qd.assign(joint_qd)
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    for _ in range(16):
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, 1.0 / 240.0)
        state_0, state_1 = state_1, state_0
    body_q, body_qd = state_0.body_q.numpy(), state_0.body_qd.numpy()
    return float(np.linalg.norm(body_q[platform, :3])), float(body_qd[platform, 5]), float(body_qd[box, 0])


def test_preelimination_holds_a_light_world_welded_link(test, device):
    """Eliminate a closure to the world: a light platform welded to it holds under a heavy sliding box at 12 sweeps.

    Iteratively, a 0.05 kg platform welded to the world moved 11 mm in 16 steps under an 8 kg box at 12 sweeps, and
    the box received two thirds of its friction (0.769 instead of 0.704 m/s). A hinge closure that lets the platform
    turn follows the same platform on a tree hinge.
    """
    expected = 0.9 - 0.3 * 9.81 * 16 / 240.0
    options = {"iterations": 12, "enable_bilateral_preelimination": True}
    for mass in (1.0, 0.05, 0.01):
        with test.subTest(closure="weld", mass=mass):
            with warnings.catch_warnings():
                warnings.simplefilter("error", newton.NewtonWarning)
                drift, _spin, speed = _slide_on_world_closed_platform(device, mass, "weld", **options)
            test.assertLess(drift, 1.0e-5)
            test.assertAlmostEqual(speed, expected, delta=1.0e-3)
        with test.subTest(closure="hinge", mass=mass):
            drift, spin, speed = _slide_on_world_closed_platform(device, mass, "hinge", **options)
            _drift, ref_spin, ref_speed = _slide_on_world_closed_platform(device, mass, "tree_hinge", iterations=12)
            test.assertLess(drift, 1.0e-5)
            np.testing.assert_allclose(spin, ref_spin, rtol=5.0e-3)
            np.testing.assert_allclose(speed, ref_speed, rtol=1.0e-3)


def _spin_world_hinged_root(device, cap=None, linear_cap=None, edit_cap=None, notify=True, **solver_kwargs):
    """Return ``(solver, wz)``: a 1 kg free root held by a world REVOLUTE closure about z, after one 1/60 s step.

    The root starts at 5 rad/s about z without gravity; ``cap`` and ``linear_cap`` are its
    ``steel:rigid_body_max_angular_velocity`` [rad/s] and ``steel:rigid_body_max_linear_velocity`` [m/s] at
    construction. ``edit_cap`` sets the angular limit after construction, then notifies ``BODY_PROPERTIES`` if
    ``notify``.
    """
    b = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, 0.0))
    SolverSteel.register_custom_attributes(b)
    attributes = {}
    if cap is not None:
        attributes["steel:rigid_body_max_angular_velocity"] = cap
    if linear_cap is not None:
        attributes["steel:rigid_body_max_linear_velocity"] = linear_cap
    root = b.add_link(mass=1.0, inertia=wp.mat33(np.eye(3, dtype=np.float32) * 0.1), custom_attributes=attributes)
    b.add_articulation([b.add_joint_free(parent=-1, child=root)])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r".*another joint already connects these bodies")
        b.add_joint_revolute(parent=-1, child=root, axis=(0.0, 0.0, 1.0))
    model = b.finalize(device=device)
    solver = SolverSteel(model, **solver_kwargs)
    if edit_cap is not None:
        limits = model.steel.rigid_body_max_angular_velocity.numpy()
        limits[root] = edit_cap
        model.steel.rigid_body_max_angular_velocity.assign(limits)
        if notify:
            solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)
    state_0, state_1, control = model.state(), model.state(), model.control()
    joint_qd = state_0.joint_qd.numpy()
    joint_qd[5] = 5.0
    state_0.joint_qd.assign(joint_qd)
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    solver.step(state_0, state_1, control, None, 1.0 / 60.0)
    return solver, float(state_1.body_qd.numpy()[root, 5])


# One step of the default angular damping (0.05 1/s) at 1/60 s, applied after the speed limit.
_SPIN_DAMPING = 1.0 - 0.05 / 60.0


def test_preelimination_keeps_held_root_speed_limits(test, device):
    """A speed limit on a free root that a loop closure holds keeps the original layout and iterative closures."""
    options = {"enable_bilateral_preelimination": True}
    with test.assertWarnsRegex(newton.NewtonWarning, "rigid_body_max_angular_velocity on a free root.*whole solver"):
        solver, wz = _spin_world_hinged_root(device, cap=1.0, **options)
    test.assertFalse(solver._preelim_active)
    test.assertEqual(solver._free_rigid_body_count, 1)
    test.assertEqual(solver._model_plan.is_free_rigid.tolist(), [1])
    test.assertTrue(solver._has_rigid_body_velocity_limits)
    test.assertAlmostEqual(wz, 1.0 * _SPIN_DAMPING, delta=1.0e-6)
    _option_off, wz_off = _spin_world_hinged_root(device, cap=1.0)
    test.assertEqual(wz, wz_off)

    # A linear limit alone also keeps the layout; the closure holds the root's position.
    with test.assertWarnsRegex(newton.NewtonWarning, "rigid_body_max_linear_velocity"):
        solver, wz = _spin_world_hinged_root(device, linear_cap=1.0, **options)
    test.assertFalse(solver._preelim_active)
    test.assertEqual(solver._free_rigid_body_count, 1)
    test.assertAlmostEqual(wz, 5.0 * _SPIN_DAMPING, delta=1.0e-5)


def test_ineligible_preelimination_keeps_free_root_routing(test, device):
    """With elimination disabled by ``velocity_iterations``, a held free root keeps the free-body rows and its limit."""
    for cap, expected in ((1.0, 1.0 * _SPIN_DAMPING), (None, 5.0 * _SPIN_DAMPING)):
        with test.subTest(cap=cap):
            with test.assertWarnsRegex(newton.NewtonWarning, "velocity_iterations > 0"):
                solver, wz = _spin_world_hinged_root(
                    device, cap=cap, enable_bilateral_preelimination=True, velocity_iterations=1
                )
            test.assertFalse(solver._preelim_active)
            test.assertEqual(solver._free_rigid_body_count, 1)
            test.assertEqual(solver._model_plan.is_free_rigid.tolist(), [1])
            test.assertAlmostEqual(wz, expected, delta=1.0e-5)
            _option_off, wz_off = _spin_world_hinged_root(device, cap=cap, velocity_iterations=1)
            test.assertEqual(wz, wz_off)


def test_preelimination_routes_unlimited_held_root_dense(test, device):
    """Without a speed limit, an eliminated closure's free root takes the dense rows; a later limit is reported."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", newton.NewtonWarning)
        solver, wz = _spin_world_hinged_root(device, enable_bilateral_preelimination=True)
    test.assertTrue(solver._preelim_active)
    test.assertEqual(solver._free_rigid_body_count, 0)
    test.assertEqual(solver._model_plan.is_free_rigid.tolist(), [0])
    test.assertAlmostEqual(wz, 5.0 * _SPIN_DAMPING, delta=1.0e-5)
    with test.assertRaisesRegex(ValueError, "pre-eliminated loop closure"):
        _spin_world_hinged_root(device, edit_cap=1.0, enable_bilateral_preelimination=True)
    solver, _wz = _spin_world_hinged_root(device, edit_cap=1.0, notify=False, enable_bilateral_preelimination=True)
    with test.assertRaisesRegex(RuntimeError, "velocity limits"):
        solver.check_constraint_capacity()


def test_preelimination_capture_matches_eager(test, device):
    """Replay the pre-eliminated four-bar's eager trajectory from a CUDA graph."""
    model = _build_four_bar().finalize(device=device)
    control = model.control()
    targets = model.joint_target_q.numpy().copy()
    targets[0] = 0.6
    control.joint_target_q.assign(targets)
    options = {"iterations": 2, "baumgarte": 0.1, "enable_bilateral_preelimination": True}
    eager, captured = (
        SolverSteel(model, **options),
        SolverSteel(model, **options),
    )
    e0, e1 = model.state(), model.state()
    c0, c1 = model.state(), model.state()

    def step_pair(solver, s0, s1):
        solver.step(s0, s1, control, None, DT)
        solver.step(s1, s0, control, None, DT)

    step_pair(captured, c0, c1)
    step_pair(eager, e0, e1)
    # Capturing records the launches without running them.
    with wp.ScopedCapture(device=device) as capture:
        step_pair(captured, c0, c1)
    for _ in range(60):
        wp.capture_launch(capture.graph)
        step_pair(eager, e0, e1)
    np.testing.assert_allclose(c0.joint_q.numpy(), e0.joint_q.numpy(), atol=2.0e-5)
    test.assertLess(_loop_anchor_gap(model, c0), 2.0e-5)


def _run_loaded_four_bar(device, contact_warmstart):
    """Rest a 1 kg box on an eliminated four-bar's coupler; return the solver, worst gap and carried impulse."""
    builder = _build_four_bar()
    box = builder.add_body(xform=wp.transform(wp.vec3(0.2, 0.0, 0.4705), wp.quat_identity()))
    builder.add_shape_box(box, hx=0.05, hy=0.05, hz=0.05)
    model = builder.finalize(device=device)
    solver = SolverSteel(
        model,
        solve_mode="serial",
        iterations=1,
        baumgarte=0.1,
        articulation_constraint_max=64,
        friction_anchor_beta=0.0,
        enable_bilateral_preelimination=True,
        contact_warmstart=contact_warmstart,
    )
    pipeline = newton.CollisionPipeline(model, contact_matching="latest")
    contacts = pipeline.contacts()
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    gap_max = carried = 0.0
    for step in range(240):
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, DT)
        state_0, state_1 = state_1, state_0
        if step >= 20:
            gap_max = max(gap_max, _loop_anchor_gap(model, state_0))
        if contact_warmstart:
            history = solver._ws_prev_impulses.numpy()[0]
            contact_rows = solver._ws_prev_row_type.numpy()[0] == PGS_CONSTRAINT_TYPE_CONTACT
            carried = max(carried, float(np.abs(history[contact_rows]).max(initial=0.0)))
    return solver, model, state_0, box, gap_max, carried


def test_warmstart_with_preelimination_holds_a_loaded_closure(test, device):
    """Warm start a contact that loads an eliminated closure; the closure stays tight and the box rests.

    The carried contact impulse is installed into the velocity before the bilateral projection,
    so it cannot reopen the closure.
    """
    solver, model, state, box, gap_warm, carried = _run_loaded_four_bar(device, contact_warmstart=True)
    _, _, _, _, gap_cold, _ = _run_loaded_four_bar(device, contact_warmstart=False)
    test.assertTrue(solver._preelim_active)
    # The carried contact history is the box's weight impulse, m g dt.
    weight_impulse = float(model.body_mass.numpy()[box]) * 9.81 * DT
    test.assertAlmostEqual(carried, weight_impulse, delta=0.2 * weight_impulse)
    test.assertLess(gap_warm, 1.0e-6)
    test.assertLessEqual(gap_warm, gap_cold)
    test.assertAlmostEqual(float(state.body_q.numpy()[box, 2]), 0.47, delta=1.0e-3)


def test_propagation_keeps_iterative_mimic_rows(test, device):
    """Keep iterative mimic rows with the propagation responses; pre-elimination falls back with a warning."""
    builder, _, _ = _build_two_revolute_chain(0.0, 1.0)
    model = builder.finalize(device=device)
    for solve_mode in ("serial", "colored"):
        with test.subTest(solve_mode=solve_mode):
            with test.assertWarnsRegex(newton.NewtonWarning, "propagation"):
                solver = SolverSteel(
                    model,
                    solve_mode=solve_mode,
                    articulated_contact_response="propagation",
                    enable_bilateral_preelimination=True,
                )
            test.assertFalse(solver._preelim_active)
            test.assertGreater(solver._mimic_count, 0)


def test_propagation_loop_joints(test, device):
    """Run a loop-closing joint with the propagation response in both solve modes (serial on CPU)."""
    for solve_mode in ("serial", "colored") if wp.get_device(device).is_cuda else ("serial",):
        with test.subTest(solve_mode=solve_mode):
            model, solver, state_0, state_1, control = _four_bar_setup(
                device, solve_mode=solve_mode, articulated_contact_response="propagation"
            )
            state_0, _ = _step_four_bar(solver, state_0, state_1, control, 60)
            test.assertTrue(np.all(np.isfinite(state_0.body_q.numpy())))
            test.assertLess(float(_four_bar_gaps(model, state_0, 1)[0]), 1.0e-2)


class TestSteelPreelimination(unittest.TestCase):
    pass


class TestSteelPreeliminationPropagation(unittest.TestCase):
    pass


for _name in (
    "test_default_preserves_all_bilateral_trajectory",
    "test_mimics_can_remain_iterative_when_total_rows_exceed_capacity",
    "test_closure_held_at_low_iterations",
    "test_mimic_held_at_low_iterations",
    "test_preelimination_with_free_body_in_world",
    "test_mechanism_behavior_preserved",
    "test_rows_remain_allocated",
    "test_prescribed_parent_closure_warns_and_falls_back",
    "test_preelimination_capture_matches_eager",
    "test_warmstart_with_preelimination_holds_a_loaded_closure",
):
    add_function_test(TestSteelPreelimination, _name, globals()[_name], devices=cuda_devices)

for _name in (
    "test_preelimination_holds_a_light_world_welded_link",
    "test_preelimination_keeps_held_root_speed_limits",
    "test_ineligible_preelimination_keeps_free_root_routing",
    "test_preelimination_routes_unlimited_held_root_dense",
):
    add_function_test(TestSteelPreelimination, _name, globals()[_name], devices=get_test_devices())


add_function_test(
    TestSteelPreeliminationPropagation,
    "test_propagation_keeps_iterative_mimic_rows",
    test_propagation_keeps_iterative_mimic_rows,
    devices=cuda_devices,
)


add_function_test(
    TestSteelPreeliminationPropagation,
    "test_propagation_loop_joints",
    test_propagation_loop_joints,
    devices=get_test_devices(),
)


def _build_mimic_layout(joint_type):
    """Build a joint-owned mimic pair after a free base in one articulation."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    base = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
    joints = [builder.add_joint_free(child=base)]
    parent = base
    for _ in range(2):
        child = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        linear = []
        angular = []
        if joint_type == newton.JointType.PRISMATIC:
            linear = [newton.ModelBuilder.JointDofConfig(axis=newton.Axis.X)]
        elif joint_type == newton.JointType.REVOLUTE:
            angular = [newton.ModelBuilder.JointDofConfig(axis=newton.Axis.Z)]
        elif joint_type == newton.JointType.D6:
            linear = [
                newton.ModelBuilder.JointDofConfig(axis=axis) for axis in (newton.Axis.X, newton.Axis.Y, newton.Axis.Z)
            ]
            angular = [
                newton.ModelBuilder.JointDofConfig(axis=axis) for axis in (newton.Axis.X, newton.Axis.Y, newton.Axis.Z)
            ]
        if joint_type == newton.JointType.BALL:
            joint = builder.add_joint_ball(parent=parent, child=child)
        elif joint_type == newton.JointType.FREE:
            joint = builder.add_joint_free(parent=parent, child=child)
        elif joint_type == newton.JointType.DISTANCE:
            joint = builder.add_joint_distance(parent=parent, child=child)
        else:
            joint = builder.add_joint(joint_type, parent=parent, child=child, linear_axes=linear, angular_axes=angular)
        joints.append(joint)
        parent = child
    builder.add_articulation(joints)
    if joint_type in (newton.JointType.BALL, newton.JointType.FREE, newton.JointType.DISTANCE):
        # Bypass the authoring guard to exercise defensive solver handling of
        # unsupported metadata supplied directly by callers.
        builder.joint_mimic_joint[joints[2]] = joints[1]
        builder.joint_mimic_coeffs[joints[2]] = (0.1, -0.5)
    else:
        builder.set_joint_mimic(joints[2], joints[1], coeffs=(0.1, -0.5))
    return builder, joints[1], joints[2]


def _run_model(model, leader_target: float, steps: int, **solver_kwargs):
    solver = SolverSteel(model, iterations=16, baumgarte=0.1, **solver_kwargs)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    targets = model.joint_target_q.numpy().copy()
    targets[0] = leader_target
    control.joint_target_q.assign(targets)
    for _ in range(steps):
        state_0.clear_forces()
        solver.step(state_0, state_1, control, None, DT)
        state_0, state_1 = state_1, state_0
    return solver, state_0.joint_q.numpy()


def _run_chain(device, coef0: float, coef1: float, leader_target: float, steps: int = 600, equality: bool = False):
    builder, _, _ = _build_two_revolute_chain(coef0, coef1, equality=equality)
    return _run_model(builder.finalize(device=device), leader_target, steps)


def check_reject_quaternion_mimics_at_construction(test, device, **solver_kwargs):
    """Reject joint-owned mimics whose position and velocity layouts differ."""
    for joint_type in (newton.JointType.BALL, newton.JointType.FREE, newton.JointType.DISTANCE):
        with test.subTest(joint_type=joint_type):
            builder, _, follower = _build_mimic_layout(joint_type)
            model = builder.finalize(device=device)
            q_start = model.joint_q_start.numpy()
            qd_start = model.joint_qd_start.numpy()
            test.assertNotEqual(q_start[follower + 1] - q_start[follower], qd_start[follower + 1] - qd_start[follower])
            with test.assertRaisesRegex(NotImplementedError, "mimic joint .* position and velocity"):
                SolverSteel(model, **solver_kwargs)


def check_scalar_and_d6_mimic_coordinate_maps(test, device, **solver_kwargs):
    """Preserve componentwise mimic maps after a quaternion-layout free base."""
    for joint_type, dimensions in (
        (newton.JointType.REVOLUTE, 1),
        (newton.JointType.PRISMATIC, 1),
        (newton.JointType.D6, 6),
    ):
        with test.subTest(joint_type=joint_type):
            builder, leader, follower = _build_mimic_layout(joint_type)
            model = builder.finalize(device=device)
            solver = SolverSteel(model, **solver_kwargs)
            test.assertEqual(solver._mimic_count, dimensions)
            for suffix, start, joint in (
                ("q0", model.joint_q_start, follower),
                ("q1", model.joint_q_start, leader),
                ("dof0", model.joint_qd_start, follower),
                ("dof1", model.joint_qd_start, leader),
            ):
                expected = np.arange(int(start.numpy()[joint]), int(start.numpy()[joint]) + dimensions)
                np.testing.assert_array_equal(getattr(solver, f"_mimic_{suffix}").numpy(), expected)
            np.testing.assert_array_equal(solver._mimic_equality.numpy(), np.full(dimensions, -1))


def test_reject_quaternion_mimics_at_construction(test, device):
    """Reject mimics of BALL, FREE and DISTANCE joints at construction."""
    check_reject_quaternion_mimics_at_construction(test, device, solve_mode="serial")


def test_scalar_and_d6_mimic_coordinate_maps(test, device):
    """Map scalar and D6 mimic followers to their coordinate rows."""
    check_scalar_and_d6_mimic_coordinate_maps(test, device, solve_mode="serial")


def test_cross_articulation_mimic_is_rejected(test, device):
    """Reject a joint equality between two articulations instead of ignoring it."""
    template, j_leader, j_follower = _build_two_revolute_chain(0.0, 1.0)
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.add_builder(template)
    builder.add_builder(template)
    # The follower of the second copy follows the leader of the first copy.
    newton.solvers.mujoco.add_equality_joint(builder, j_follower + 2, j_leader)
    with test.assertRaisesRegex(NotImplementedError, "of one articulation"):
        SolverSteel(builder.finalize(device=device))


def test_identity_mimic_tracks_leader(test, device):
    """Track the driven leader with the undriven follower joint under a 1:1 mimic."""
    _, q = _run_chain(device, coef0=0.0, coef1=1.0, leader_target=0.5)
    test.assertAlmostEqual(q[0], 0.5, delta=0.05)
    test.assertAlmostEqual(q[1], q[0], delta=0.02)


def test_joint_equality_tracks_leader(test, device):
    """Couple the follower through a MuJoCo joint equality row."""
    _, q = _run_chain(device, coef0=0.1, coef1=-0.5, leader_target=0.6, equality=True)
    test.assertAlmostEqual(q[1], 0.1 - 0.5 * q[0], delta=0.02)


def _has_mimic_row(solver) -> bool:
    row_types = solver._row_type.numpy()
    counts = solver._constraint_count.numpy()
    return any(PGS_CONSTRAINT_TYPE_MIMIC in row_types[w, : counts[w]] for w in range(row_types.shape[0]))


def _check_runtime_coefficient_change(test, device, equality: bool):
    builder, _, follower = _build_two_revolute_chain(0.0, 1.0, equality=equality)
    model = builder.finalize(device=device)
    solver = SolverSteel(model, iterations=16, baumgarte=0.1)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    targets = model.joint_target_q.numpy().copy()
    targets[0] = 0.6
    control.joint_target_q.assign(targets)

    def simulate():
        for _ in range(2):
            solver.step(state_0, state_1, control, None, DT)
            solver.step(state_1, state_0, control, None, DT)

    simulate()
    with wp.ScopedCapture(device=device) as capture:
        simulate()
    for _ in range(150):
        wp.capture_launch(capture.graph)
    q = state_0.joint_q.numpy()
    test.assertAlmostEqual(q[1], q[0], delta=0.02)

    if equality:
        coeffs = model.mujoco.equality_constraint_polycoef.numpy()
        coeffs[0, :2] = (0.1, -0.5)
        model.mujoco.equality_constraint_polycoef.assign(coeffs)
    else:
        coeffs = model.joint_mimic_coeffs.numpy()
        coeffs[follower] = (0.1, -0.5)
        model.joint_mimic_coeffs.assign(coeffs)
    for _ in range(150):
        wp.capture_launch(capture.graph)
    q = state_0.joint_q.numpy()
    test.assertTrue(np.isfinite(q).all())
    test.assertAlmostEqual(q[1], 0.1 - 0.5 * q[0], delta=0.02)
    if not equality:
        return

    model.mujoco.equality_constraint_enabled.fill_(False)
    wp.capture_launch(capture.graph)
    test.assertFalse(_has_mimic_row(solver))

    # A replaced array takes effect with an eager notification.
    model.mujoco.equality_constraint_enabled = wp.ones(1, dtype=wp.bool, device=device)
    solver.notify_model_changed(newton.ModelFlags.CONSTRAINT_PROPERTIES)
    solver.step(state_0, state_1, control, None, DT)
    test.assertTrue(_has_mimic_row(solver))


def test_runtime_coefficient_change(test, device):
    """Read mimic coefficients and equality enabled flags every step, also from a captured graph."""
    for equality in (False, True):
        with test.subTest(equality=equality):
            _check_runtime_coefficient_change(test, device, equality)


def test_mimic_row_is_assembled(test, device):
    """Assemble a mimic row that carries the coupling."""
    solver, _ = _run_chain(device, coef0=0.0, coef1=1.0, leader_target=0.5, steps=10)
    test.assertTrue(_has_mimic_row(solver))


def test_replicated_mimics_have_articulation_local_ranges(test, device):
    """Use one compact lookup range per articulation for replicated mimic rows."""
    template, _, _ = _build_two_revolute_chain(coef0=0.0, coef1=1.0)
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.replicate(template, copy_count=4)
    solver = SolverSteel(builder.finalize(device=device))
    test.assertEqual(solver._mimic_art_start.numpy().tolist(), [0, 1, 2, 3, 4])
    test.assertEqual(solver._mimic_art_list.numpy().tolist(), [0, 1, 2, 3])


def test_disabled_mimic_is_ignored(test, device):
    """Leave the follower joint uncoupled under a disabled joint equality row."""
    builder, _, _ = _build_two_revolute_chain(0.0, 1.0, equality=True, enabled=False)
    _, q = _run_model(builder.finalize(device=device), leader_target=0.5, steps=600)
    test.assertAlmostEqual(q[0], 0.5, delta=0.05)
    # The undriven follower swings freely; it must not sit at the leader angle.
    test.assertNotAlmostEqual(q[1], q[0], delta=0.02)


def test_mimic_row_overflow_is_reported(test, device):
    """Drop and flag a mimic row beyond articulation_constraint_max rather than keep part of it."""
    builder, _, _ = _build_two_revolute_chain(0.0, 1.0)
    model = builder.finalize(device=device)
    # A zero activation gap keeps the (far) joint-limit rows out of the single row slot.
    options = {"articulation_constraint_max": 1, "joint_limit_activation_gap": 0.0, "warn_constraint_overflow": False}
    solver = SolverSteel(model, **options)
    state_0, state_1 = model.state(), model.state()
    solver.step(state_0, state_1, model.control(), None, DT)
    test.assertEqual(int(solver._mimic_slot.numpy()[0]), 0)
    test.assertFalse(bool(solver.constraint_overflow.numpy()[0]))

    # A second, consistent row on the other joint (identity coupling in both directions).
    newton.solvers.mujoco.add_equality_joint(builder, 0, 1)
    model = builder.finalize(device=device)
    solver = SolverSteel(model, **options)
    state_0, state_1 = model.state(), model.state()
    solver.step(state_0, state_1, model.control(), None, DT)
    test.assertEqual(int(solver._constraint_count.numpy()[0]), 1)
    test.assertTrue(bool(solver.constraint_overflow.numpy()[0]))
    with test.assertRaises(RuntimeError):
        solver.check_constraint_capacity()


class TestSteelMimicLayout(unittest.TestCase):
    pass


class TestSteelMimic(unittest.TestCase):
    pass


for _name in (
    "test_reject_quaternion_mimics_at_construction",
    "test_scalar_and_d6_mimic_coordinate_maps",
    "test_cross_articulation_mimic_is_rejected",
):
    add_function_test(TestSteelMimicLayout, _name, globals()[_name], devices=cuda_devices)


for _name in (
    "test_identity_mimic_tracks_leader",
    "test_joint_equality_tracks_leader",
    "test_runtime_coefficient_change",
    "test_mimic_row_is_assembled",
    "test_replicated_mimics_have_articulation_local_ranges",
    "test_disabled_mimic_is_ignored",
    "test_mimic_row_overflow_is_reported",
):
    add_function_test(TestSteelMimic, _name, globals()[_name], devices=cuda_devices)


SPRING_KEYS = ("mujoco:dof_passive_stiffness", "mujoco:dof_springref", "mujoco:dof_ref")


def _hinge_model(device, *, damping: float, spring_k: float | None = None, spring_ref: float = 0.5, **joint_kwargs):
    """A fixed-base link on a revolute Z joint, so gravity exerts no torque about the axis.

    ``spring_k`` sets the core passive spring stiffness.
    """
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    SolverSteel.register_custom_attributes(builder)
    link = builder.add_link(xform=wp.transform(wp.vec3(0.2, 0.0, 0.5), wp.quat_identity()))
    builder.add_shape_box(link, hx=0.1, hy=0.02, hz=0.02)
    joint = builder.add_joint_revolute(
        parent=-1,
        child=link,
        axis=wp.vec3(0.0, 0.0, 1.0),
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.5), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(-0.2, 0.0, 0.0), wp.quat_identity()),
        damping=damping,
        stiffness=spring_k,
        rest_q=spring_ref,
        **joint_kwargs,
    )
    builder.add_articulation([joint])
    return builder.finalize(device=device)


def _run_springs(model, solver, steps: int, qd0: float = 0.0):
    state_0, state_1 = model.state(), model.state()
    if qd0 != 0.0:
        qd = state_0.joint_qd.numpy()
        qd[0] = qd0
        state_0.joint_qd.assign(qd)
    control = model.control()
    for _ in range(steps):
        solver.step(state_0, state_1, control, None, DT)
        state_0, state_1 = state_1, state_0
    return state_0


def _construct(test, model, *, solve_mode="serial", **solver_kwargs):
    """Construct silently, including when the model has passive spring properties."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        solver = SolverSteel(model, solve_mode=solve_mode, iterations=8, **solver_kwargs)
    test.assertEqual(caught, [], [str(w.message) for w in caught])
    return solver


def test_passive_damping_decays_velocity(test, device, solve_mode="serial"):
    """Decay joint velocity through passive damping; without damping the joint keeps coasting."""
    damped_model = _hinge_model(device, damping=0.02)
    undamped_model = _hinge_model(device, damping=0.0)
    damped = _run_springs(damped_model, _construct(test, damped_model), 480, qd0=5.0)
    undamped = _run_springs(undamped_model, _construct(test, undamped_model), 480, qd0=5.0)
    qd_damped = abs(float(damped.joint_qd.numpy()[0]))
    qd_undamped = abs(float(undamped.joint_qd.numpy()[0]))
    test.assertGreater(qd_undamped, 4.0, "undamped joint should keep coasting")
    test.assertLess(qd_damped, 0.2 * qd_undamped)


SPRING_MASS = 1.0


SPRING_ARMATURE = 0.1


# (stiffness, rest_q, initial q) of the prismatic, revolute, D6 linear and D6 angular spring DOFs.
SPRING_DOFS = ((40.0, 0.2, -0.1), (25.0, -0.4, 0.3), (60.0, 0.05, 0.25), (30.0, 0.6, 0.0))


# The free body ahead of the spring joints holds coordinates 0-6 and DOFs 0-5.
SPRING_COORDS = slice(7, 11)


def _spring_scene(device, *, stiffness: tuple[float, ...] | None = None, rest_q: tuple[float, ...] | None = None):
    """A free body, a prismatic joint, and a welded root branching into a revolute and a two-axis D6 joint.

    Gravity is off and every center of mass lies on its joint axes, so each spring DOF is an independent
    oscillator of mass ``SPRING_MASS + SPRING_ARMATURE``. The free body's quaternion offsets the spring
    joints' coordinate indices from their DOF indices, and the branch gives ``parallel_tree`` a tree plan.
    """
    stiffness = tuple(k for k, _, _ in SPRING_DOFS) if stiffness is None else stiffness
    rest_q = tuple(r for _, r, _ in SPRING_DOFS) if rest_q is None else rest_q
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    inertia = wp.mat33(np.eye(3) * SPRING_MASS)
    builder.add_body(xform=wp.transform(wp.vec3(0.0, 2.0, 0.0), wp.quat_identity()), mass=SPRING_MASS, inertia=inertia)

    def link(x):
        return builder.add_link(
            xform=wp.transform(wp.vec3(x, 0.0, 0.0), wp.quat_identity()), mass=SPRING_MASS, inertia=inertia
        )

    def parent_xform(x):
        return wp.transform(wp.vec3(x, 0.0, 0.0), wp.quat_identity())

    def axis(index, direction):
        return newton.ModelBuilder.JointDofConfig(
            axis=direction, stiffness=stiffness[index], rest_q=rest_q[index], armature=SPRING_ARMATURE
        )

    slider = builder.add_joint_prismatic(
        -1,
        link(0.0),
        axis=newton.Axis.X,
        stiffness=stiffness[0],
        rest_q=rest_q[0],
        armature=SPRING_ARMATURE,
        parent_xform=parent_xform(0.0),
    )
    builder.add_articulation([slider])
    root = link(1.0)
    branch = [
        builder.add_joint_fixed(-1, root, parent_xform=parent_xform(1.0)),
        builder.add_joint_revolute(
            root,
            link(1.0),
            axis=newton.Axis.Z,
            stiffness=stiffness[1],
            rest_q=rest_q[1],
            armature=SPRING_ARMATURE,
        ),
        builder.add_joint_d6(
            root,
            link(2.0),
            linear_axes=[axis(2, newton.Axis.X)],
            angular_axes=[axis(3, newton.Axis.Z)],
            parent_xform=parent_xform(1.0),
        ),
    ]
    builder.add_articulation(branch)
    model = builder.finalize(device=device)
    q = model.joint_q.numpy()
    q[SPRING_COORDS] = [q0 for _, _, q0 in SPRING_DOFS]
    model.joint_q.assign(q)
    return model


def _spring_reference(steps: int, *, damping: float = 0.0):
    """Explicit spring force with Steel's symplectic Euler update, one independent oscillator per DOF."""
    k = np.array([entry[0] for entry in SPRING_DOFS])
    rest = np.array([entry[1] for entry in SPRING_DOFS])
    q = np.array([entry[2] for entry in SPRING_DOFS])
    qd = np.zeros_like(q)
    history = []
    for _ in range(steps):
        qd = qd + DT * (k * (rest - q) - damping * qd) / (SPRING_MASS + SPRING_ARMATURE)
        q = q + DT * qd
        history.append(q.copy())
    return np.asarray(history)


def _spring_trajectory(model, solver, steps: int, *, qd0: float = 0.0):
    state_0, state_1 = model.state(), model.state()
    if qd0 != 0.0:
        qd = state_0.joint_qd.numpy()
        qd[6:10] = qd0
        state_0.joint_qd.assign(qd)
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    control = model.control()
    history = []
    for _ in range(steps):
        solver.step(state_0, state_1, control, None, DT)
        state_0, state_1 = state_1, state_0
        history.append(state_0.joint_q.numpy().copy())
    return np.asarray(history)


SPRING_STEPS = 240


def test_springs_match_explicit_reference(test, device, solve_mode="serial", **solver_kwargs):
    """Oscillate PRISMATIC, REVOLUTE and D6 springs about their rest coordinates as the explicit reference does."""
    model = _spring_scene(device)
    solver = _construct(test, model, solve_mode=solve_mode, **solver_kwargs)
    test.assertEqual(solver._tree_plan is not None, solver_kwargs.get("parallel_tree", False))
    history = _spring_trajectory(model, solver, SPRING_STEPS)
    reference = _spring_reference(SPRING_STEPS)
    np.testing.assert_allclose(history[:, SPRING_COORDS], reference, rtol=0.0, atol=1.0e-5)
    # The discrete oscillator stays within the time-discretization error of the analytic one.
    stiffness, rest, q0 = (np.array(column) for column in zip(*SPRING_DOFS, strict=True))
    omega = np.sqrt(stiffness / (SPRING_MASS + SPRING_ARMATURE))
    time = DT * np.arange(1, SPRING_STEPS + 1)
    analytic = rest + (q0 - rest) * np.cos(np.outer(time, omega))
    np.testing.assert_allclose(history[:, SPRING_COORDS], analytic, rtol=0.0, atol=1.0e-2)
    # The run spans more than half of every period, so each DOF swings through its rest coordinate.
    test.assertTrue(np.all(np.min(history[:, SPRING_COORDS] - rest, axis=0) < -0.05))
    test.assertTrue(np.all(np.max(history[:, SPRING_COORDS] - rest, axis=0) > 0.05))
    # The free body carries no spring and stays put.
    np.testing.assert_array_equal(history[:, :7], np.broadcast_to(model.joint_q.numpy()[:7], (SPRING_STEPS, 7)))


def test_zero_stiffness_ignores_rest_coordinates(test, device, solve_mode="serial", **solver_kwargs):
    """Step bitwise like a scene with default rest coordinates when every spring stiffness is zero."""
    zeros = (0.0,) * len(SPRING_DOFS)
    trajectories = []
    for rest_q in (None, zeros):
        model = _spring_scene(device, stiffness=zeros, rest_q=rest_q)
        solver = _construct(test, model, solve_mode=solve_mode, **solver_kwargs)
        trajectories.append(_spring_trajectory(model, solver, 60, qd0=0.5))
    np.testing.assert_array_equal(trajectories[0], trajectories[1])
    # Without a spring each DOF coasts at its initial velocity.
    q0 = np.array([q for _, _, q in SPRING_DOFS])
    np.testing.assert_allclose(trajectories[0][-1, SPRING_COORDS], q0 + 60 * DT * 0.5, atol=1.0e-5)


def test_damped_spring_settles_at_rest_coordinate(test, device, solve_mode="serial", **solver_kwargs):
    """Settle an undriven, damped hinge at its passive spring's rest coordinate."""
    model = _hinge_model(device, damping=0.05, spring_k=0.5, spring_ref=0.5)
    state = _run_springs(model, _construct(test, model, solve_mode=solve_mode, **solver_kwargs), 1200)
    np.testing.assert_allclose(state.joint_q.numpy(), [0.5], atol=0.02)


def test_rest_coordinate_beyond_the_limit_preloads_the_joint(test, device, solve_mode="serial"):
    """Press a joint against its upper limit with a rest coordinate it cannot reach."""
    model = _hinge_model(device, damping=0.05, spring_k=0.5, spring_ref=2.62, limit_lower=-10.0, limit_upper=0.3)
    solver = _construct(test, model, solve_mode=solve_mode, enable_joint_limits=True)
    state = _run_springs(model, solver, 1200)
    np.testing.assert_allclose(state.joint_q.numpy(), [0.3], atol=0.03)


def _first_step_tau(model, solver):
    state_0, state_1 = model.state(), model.state()
    state_0.joint_qd.fill_(1.0)
    solver.step(state_0, state_1, model.control(), None, DT)
    return solver._joint_tau.numpy().copy()


def test_spring_edits_follow_their_notifications(test, device, solve_mode="serial"):
    """Re-read stiffness on DOF force notifications and rest coordinates on reference-pose notifications."""
    model = _hinge_model(device, damping=0.0, spring_k=0.0, spring_ref=0.5)
    solver = _construct(test, model)
    model.joint_stiffness.assign([4.0])
    model.joint_damping.assign([3.0])
    solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
    # 4 * (0.5 - 0) spring torque against 3 * 1 damping torque.
    np.testing.assert_allclose(_first_step_tau(model, solver), [-1.0], atol=1.0e-6)
    model.joint_rest_q.assign([0.25])
    solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
    np.testing.assert_allclose(_first_step_tau(model, solver), [-1.0], atol=1.0e-6)
    solver.notify_model_changed(newton.ModelFlags.JOINT_REFERENCE_POSE_PROPERTIES)
    np.testing.assert_allclose(_first_step_tau(model, solver), [-2.0], atol=1.0e-6)
    # A replaced array is re-read too.
    model.joint_stiffness = wp.array([12.0], dtype=wp.float32, device=device)
    model.joint_rest_q = wp.array([0.5], dtype=wp.float32, device=device)
    solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
    np.testing.assert_allclose(_first_step_tau(model, solver), [3.0], atol=1.0e-6)


def test_captured_spring_notifications_apply_in_place_edits(test, device):
    """Replay captured DOF force and reference-pose notifications after in-place spring edits."""
    model = _hinge_model(device, damping=3.0, spring_k=4.0, spring_ref=0.5)
    solver = _construct(test, model)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    flags = newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES | newton.ModelFlags.JOINT_REFERENCE_POSE_PROPERTIES
    solver.notify_model_changed(flags)
    solver.step(state_0, state_1, control, None, DT)
    with wp.ScopedCapture(device) as capture:
        solver.notify_model_changed(flags)
        solver.step(state_0, state_1, control, None, DT)
    taus = []
    for stiffness, rest_q in ((4.0, 0.5), (2.0, -0.5)):
        model.joint_stiffness.assign([stiffness])
        model.joint_rest_q.assign([rest_q])
        state_0.joint_q.zero_()
        state_0.joint_qd.fill_(1.0)
        wp.capture_launch(capture.graph)
        taus.append(float(solver._joint_tau.numpy()[0]))
    np.testing.assert_allclose(taus, [4.0 * 0.5 - 3.0, 2.0 * -0.5 - 3.0], atol=1.0e-6)


def test_springs_skip_unsupported_joint_types(test, device, solve_mode="serial"):
    """Keep stiffness only on tree PRISMATIC, REVOLUTE and D6 DOFs and warn about the rest, across construction and notifications."""
    builder, loop_joint = _build_square_loop("revolute")
    inertia = wp.mat33(np.eye(3) * 0.01)
    links = [
        builder.add_link(
            xform=wp.transform(wp.vec3(3.0 + 0.3 * i, 0.0, 1.0), wp.quat_identity()), mass=0.5, inertia=inertia
        )
        for i in range(3)
    ]
    hinge = wp.transform(wp.vec3(0.3, 0.0, 0.0), wp.quat_identity())
    joints = [
        builder.add_joint_free(child=links[0]),
        builder.add_joint_ball(parent=links[0], child=links[1], parent_xform=hinge),
        builder.add_joint_revolute(parent=links[1], child=links[2], parent_xform=hinge, axis=newton.Axis.Z),
    ]
    builder.add_articulation(joints)
    # A REVOLUTE joint in no articulation, whose child is in none either, is not simulated.
    unowned_link = builder.add_link(
        xform=wp.transform(wp.vec3(5.0, 0.0, 1.0), wp.quat_identity()), mass=0.5, inertia=inertia
    )
    builder.add_joint_revolute(parent=-1, child=unowned_link, axis=newton.Axis.Z)
    builder.joint_stiffness = [5.0] * builder.joint_dof_count
    model = builder.finalize(device=device, skip_validation_joints=True)
    # The square's four tree hinges and the finger hinge carry springs; the loop, FREE, BALL and unowned joints do not.
    qd_start = model.joint_qd_start.numpy()
    sprung = np.zeros(model.joint_dof_count, dtype=bool)
    sprung[qd_start[joints[2]]] = True
    sprung[: qd_start[loop_joint]] = True

    def warnings_of(call, *patterns):
        """Run ``call`` and assert it emits exactly one NewtonWarning per pattern, in order."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = call()
        test.assertEqual([w.category for w in caught], [newton.NewtonWarning] * len(patterns), caught)
        for w, pattern in zip(caught, patterns, strict=True):
            test.assertRegex(str(w.message), pattern)
        return result

    # The REVOLUTE loop warns about its own inputs; the FREE, BALL and unowned joints' 10 DOFs warn here.
    expected = ("loop-closing REVOLUTE joint .* spring stiffness", "stiffness on 10 DOF")
    solver = warnings_of(lambda: SolverSteel(model, solve_mode=solve_mode), *expected)
    np.testing.assert_array_equal(solver._passive_spring_stiffness.numpy(), np.where(sprung, 5.0, 0.0))
    model.joint_stiffness.fill_(7.0)
    warnings_of(lambda: solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES), *expected)
    np.testing.assert_array_equal(solver._passive_spring_stiffness.numpy(), np.where(sprung, 7.0, 0.0))

    builder, _ = _build_square_loop("ball")
    builder.joint_stiffness = [5.0] * builder.joint_dof_count
    model = builder.finalize(device=device)
    warnings_of(lambda: SolverSteel(model, solve_mode=solve_mode), "stiffness on 3 DOF")


def test_registration_adds_no_spring_attributes(test, device):
    """Register only Steel's own body attributes, not the MuJoCo spring attributes."""
    builder = newton.ModelBuilder()
    SolverSteel.register_custom_attributes(builder)
    test.assertFalse(any(key in builder.custom_attributes for key in SPRING_KEYS))


def test_unsupported_joint_springs_warn(test, device):
    """Warn about spring stiffness on a BALL joint, which Steel ignores, but not on a REVOLUTE joint."""

    def single_joint(kind):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        link = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        if kind == "ball":
            joint = builder.add_joint_ball(-1, link)
            builder.joint_stiffness[-3:] = [10.0] * 3
        else:
            joint = builder.add_joint_revolute(-1, link, axis=wp.vec3(1.0, 0.0, 0.0), stiffness=10.0)
        builder.add_articulation([joint])
        model = builder.finalize(device=device)
        state_0, state_1 = model.state(), model.state()
        q = state_0.joint_q.numpy()
        if kind == "ball":
            q[:4] = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.4)
        else:
            q[0] = 0.4
        state_0.joint_q.assign(q)
        newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
        return model, state_0, state_1

    model, state_0, state_1 = single_joint("ball")
    with test.assertWarnsRegex(newton.NewtonWarning, "stiffness on 3 DOF"):
        solver = SolverSteel(model)
    solver.step(state_0, state_1, model.control(), None, 1.0e-3)
    np.testing.assert_allclose(state_1.joint_qd.numpy(), 0.0)

    model, state_0, state_1 = single_joint("revolute")
    solver = SolverSteel(model)
    solver.step(state_0, state_1, model.control(), None, 1.0e-3)
    np.testing.assert_allclose(solver._joint_tau.numpy(), [-4.0], atol=1.0e-5)


def test_deprecated_spring_spellings(test, device):
    """Map the deprecated spring spellings onto the passive spring stiffness and rest coordinate."""
    deprecated = newton.NewtonDeprecationWarning
    builder = newton.ModelBuilder()
    link = builder.add_link()
    with test.assertWarnsRegex(deprecated, "spring_stiffness is deprecated"):
        joint = builder.add_joint_revolute(-1, link, spring_stiffness=2.0, spring_ref=0.25)
    builder.add_articulation([joint])
    with test.assertWarnsRegex(deprecated, "spring_ref is deprecated"):
        cfg = newton.ModelBuilder.JointDofConfig(spring_stiffness=3.0, spring_ref=0.5)
    test.assertEqual((cfg.stiffness, cfg.rest_q), (3.0, 0.5))
    with test.assertRaisesRegex(ValueError, "Conflicting stiffness"), warnings.catch_warnings():
        warnings.simplefilter("ignore", deprecated)
        newton.ModelBuilder.JointDofConfig(stiffness=1.0, spring_stiffness=3.0)
    with test.assertWarnsRegex(deprecated, "joint_stiffness instead"):
        test.assertEqual(builder.joint_spring_stiffness, [2.0])
    model = builder.finalize(device=device)
    with test.assertWarnsRegex(deprecated, "Model.joint_stiffness instead"):
        test.assertIs(model.joint_spring_stiffness, model.joint_stiffness)
    np.testing.assert_allclose(model.joint_rest_q.numpy(), [0.25])
    # The DOF-indexed spring references have no coordinate-indexed alias.
    for owner in (builder, model):
        with test.subTest(owner=type(owner).__name__), test.assertRaisesRegex(AttributeError, "joint_rest_q"):
            _ = owner.joint_spring_ref


def test_deprecated_status_members(test, device):
    """Delegate Steel's deprecated status members to check_constraint_capacity()."""
    deprecated = newton.NewtonDeprecationWarning
    builder = newton.ModelBuilder()
    link = builder.add_link()
    builder.add_articulation([builder.add_joint_revolute(-1, link)])
    solver = SolverSteel(builder.finalize(device=device))
    for name in ("check_joint_friction", "validate_contact_compliance"):
        with test.subTest(name=name), test.assertWarnsRegex(deprecated, f"{name}\\(\\) is deprecated"):
            getattr(solver, name)()
    with test.assertWarnsRegex(deprecated, "joint_friction_invalid is deprecated"):
        test.assertIs(solver.joint_friction_invalid, solver._joint_friction_invalid)
    with test.assertWarnsRegex(deprecated, "joint_qd_public_convention is deprecated"):
        test.assertTrue(solver.joint_qd_public_convention)
    solver.constraint_overflow.fill_(True)
    with test.assertRaises(RuntimeError), warnings.catch_warnings():
        warnings.simplefilter("ignore", deprecated)
        solver.check_joint_friction()


class TestSteelSprings(unittest.TestCase):
    pass


add_function_test(
    TestSteelSprings,
    "test_passive_damping_decays_velocity",
    test_passive_damping_decays_velocity,
    devices=get_test_devices(),
)


# Each route launches a different kernel for the inverse-dynamics pass that applies the springs.
SPRING_ROUTES = {
    "_drive_rows": {"drive_mode": "rows"},
    "_parallel_tree": {"parallel_tree": True},
}


add_function_test(
    TestSteelSprings,
    "test_springs_match_explicit_reference",
    test_springs_match_explicit_reference,
    devices=get_test_devices(),
)
for _suffix, _kwargs in SPRING_ROUTES.items():
    add_function_test(
        TestSteelSprings,
        f"test_springs_match_explicit_reference{_suffix}",
        test_springs_match_explicit_reference,
        devices=get_cuda_test_devices(),
        **_kwargs,
    )
for _name, _func in (
    ("test_zero_stiffness_ignores_rest_coordinates", test_zero_stiffness_ignores_rest_coordinates),
    ("test_damped_spring_settles_at_rest_coordinate", test_damped_spring_settles_at_rest_coordinate),
    (
        "test_rest_coordinate_beyond_the_limit_preloads_the_joint",
        test_rest_coordinate_beyond_the_limit_preloads_the_joint,
    ),
    ("test_spring_edits_follow_their_notifications", test_spring_edits_follow_their_notifications),
):
    add_function_test(TestSteelSprings, _name, _func, devices=get_test_devices())
add_function_test(
    TestSteelSprings,
    "test_captured_spring_notifications_apply_in_place_edits",
    test_captured_spring_notifications_apply_in_place_edits,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestSteelSprings,
    "test_springs_skip_unsupported_joint_types",
    test_springs_skip_unsupported_joint_types,
    devices=get_test_devices(),
)
add_function_test(
    TestSteelSprings,
    "test_registration_adds_no_spring_attributes",
    test_registration_adds_no_spring_attributes,
    devices=None,
)
add_function_test(
    TestSteelSprings, "test_deprecated_spring_spellings", test_deprecated_spring_spellings, devices=get_test_devices()
)
add_function_test(
    TestSteelSprings,
    "test_unsupported_joint_springs_warn",
    test_unsupported_joint_springs_warn,
    devices=get_test_devices(),
)
add_function_test(
    TestSteelSprings, "test_deprecated_status_members", test_deprecated_status_members, devices=get_test_devices()
)


DT_free_base_momentum = 1.0 / 200.0


STEPS = 60


# Spin about x, transverse to the stack axis, so the composite COM offset is swept through the
# rotation. A spin parallel to the offset cannot excite the term at all.
OMEGA = (20.0, 0.0, 0.0)


LINK_MASS = 1.0


LINK_HALF = 0.10  # half the stack spacing; the composite COM sits this far above the root COM


def _link_inertia(mass, radius=0.05, height=0.20):
    """Solid-cylinder inertia tensor about the link's own centre of mass."""
    i_xy = mass * (3.0 * radius**2 + height**2) / 12.0
    i_z = 0.5 * mass * radius**2
    return wp.mat33(i_xy, 0.0, 0.0, 0.0, i_xy, 0.0, 0.0, 0.0, i_z)


def _build_welded_pair(device, root_com_z=0.0):
    """Two links welded by a fixed joint: composite COM sits ``LINK_HALF`` above the root COM.

    ``root_com_z`` offsets the root link's own centre of mass from its origin, which is the case
    every real robot link has and no bare primitive does.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    root = builder.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
        mass=LINK_MASS,
        com=wp.vec3(0.0, 0.0, root_com_z),
        inertia=_link_inertia(LINK_MASS),
    )
    upper = builder.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 2.0 * LINK_HALF), wp.quat_identity()),
        mass=LINK_MASS,
        com=wp.vec3(0.0, 0.0, 0.0),
        inertia=_link_inertia(LINK_MASS),
    )
    free = builder.add_joint_free(parent=-1, child=root)
    weld = builder.add_joint_fixed(
        parent=root,
        child=upper,
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 2.0 * LINK_HALF), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
    )
    builder.add_articulation([free, weld])
    return builder.finalize(device=device)


def _build_equivalent_single(device):
    """One link carrying the welded pair's composite mass properties.

    Same total mass, same centre-of-mass offset from the body origin and same inertia about that
    centre of mass as :func:`_build_welded_pair`, so the two models are the same physical object.
    """
    total = 2.0 * LINK_MASS
    single = _link_inertia(LINK_MASS)
    i_xy = 2.0 * (single[0, 0] + LINK_MASS * LINK_HALF**2)
    i_z = 2.0 * single[2, 2]
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = builder.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
        mass=total,
        com=wp.vec3(0.0, 0.0, LINK_HALF),
        inertia=wp.mat33(i_xy, 0.0, 0.0, 0.0, i_xy, 0.0, 0.0, 0.0, i_z),
    )
    joint = builder.add_joint_free(parent=-1, child=body)
    builder.add_articulation([joint])
    return builder.finalize(device=device)


def _build_serial_chain(device, depth=2):
    """Free root followed by ``depth`` revolute links in series, axes transverse to the spin."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    prev = builder.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
        mass=LINK_MASS,
        com=wp.vec3(0.0, 0.0, 0.0),
        inertia=_link_inertia(LINK_MASS),
    )
    joints = [builder.add_joint_free(parent=-1, child=prev)]
    for level in range(depth):
        link = builder.add_link(
            xform=wp.transform(wp.vec3(0.0, 0.0, 2.0 * LINK_HALF * (level + 1)), wp.quat_identity()),
            mass=LINK_MASS,
            com=wp.vec3(0.0, 0.0, 0.0),
            inertia=_link_inertia(LINK_MASS),
        )
        joints.append(
            builder.add_joint_revolute(
                parent=prev,
                child=link,
                axis=wp.vec3(0.0, 1.0, 0.0),
                parent_xform=wp.transform(wp.vec3(0.0, 0.0, 2.0 * LINK_HALF), wp.quat_identity()),
                child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
            )
        )
        prev = link
    builder.add_articulation(joints)
    return builder.finalize(device=device)


def _build_single_offset_com_tumbling(device):
    """One free link with a triaxial inertia and a centre of mass offset from its origin.

    Distinct principal moments let a non-principal spin tumble, so the angular velocity changes
    within every step. The public-to-internal shift's residual is ``(w_out - w_in) x com_offset``
    per step: it needs both the tumble and the offset to be nonzero, which is why bodies spun about
    a principal axis (and every zero-offset primitive) cannot see it. The offset magnitude matches
    a humanoid pelvis.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = builder.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
        mass=2.0 * LINK_MASS,
        com=wp.vec3(0.0, 0.0, -0.076),
        inertia=wp.mat33(0.04, 0.0, 0.0, 0.0, 0.02, 0.0, 0.0, 0.0, 0.06),
    )
    joint = builder.add_joint_free(parent=-1, child=body)
    builder.add_articulation([joint])
    return builder.finalize(device=device)


def _com_velocity(model, state):
    """Centre-of-mass velocity of the whole articulation [m/s]."""
    mass = model.body_mass.numpy().astype(np.float64)
    body_qd = state.body_qd.numpy().astype(np.float64).reshape(-1, 6)
    return (mass[:, None] * body_qd[:, :3]).sum(axis=0) / mass.sum()


def _spin_free_articulation(model, omega=OMEGA, solve_mode="serial"):
    """Spin the articulation with its composite centre of mass at rest, then step.

    Returns the largest centre-of-mass velocity drift [m/s] seen over the run.
    """
    state_0, state_1 = model.state(), model.state()

    # The free joint's linear coordinate is the ROOT body's COM velocity, which for a multi-link
    # articulation is not the composite COM. Give it the orbital velocity that leaves the composite
    # COM at rest, so both models start from the same physical state.
    body_q = state_0.body_q.numpy().astype(np.float64).reshape(-1, 7)
    mass = model.body_mass.numpy().astype(np.float64)
    com_local = model.body_com.numpy().astype(np.float64).reshape(-1, 3)
    com_world = body_q[:, :3] + com_local  # identity orientation at build time
    composite = (mass[:, None] * com_world).sum(axis=0) / mass.sum()
    root_com = com_world[0]

    joint_qd = state_0.joint_qd.numpy()
    joint_qd[0:3] = np.cross(np.array(omega), root_com - composite)
    joint_qd[3:6] = omega
    state_0.joint_qd.assign(joint_qd)
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)

    solver = SolverSteel(model)
    solver._rigid_body_angular_damping.zero_()
    control = model.control()
    reference = _com_velocity(model, state_0)
    worst = 0.0
    for _ in range(STEPS):
        solver.step(state_0, state_1, control, None, DT_free_base_momentum)
        state_0, state_1 = state_1, state_0
        worst = max(worst, float(np.linalg.norm(_com_velocity(model, state_0) - reference)))
    return worst


def test_single_link_conserves_com_velocity(test, device, solve_mode="serial"):
    """Hold the center-of-mass velocity of a lone rotating free body in free fall.

    With no gravity the public-to-internal shift cancels step to step, so this case passes even
    on the defective formulation; it pins the baseline, not the fix. The gravity variant below
    is the discriminating single-body case.
    """
    model = _build_equivalent_single(device)
    test.assertLess(_spin_free_articulation(model), 1e-6)


def test_single_link_offset_com_tumbling(test, device, solve_mode="serial"):
    """Conserve the COM velocity of a lone tumbling free body with an offset center of mass.

    Tumbling changes the angular velocity within each step, so the public-to-internal shift's
    reference-point error stops cancelling step to step: on the defective formulation this body
    drifts at ~0.5 m/s within the run, versus ~1e-7 here, in every ``solve_mode`` and
    ``articulated_contact_response``. This is the single-body case the fix corrects — every
    real robot root link has an offset centre of mass; it fails without the fix.
    """
    model = _build_single_offset_com_tumbling(device)
    test.assertLess(_spin_free_articulation(model, omega=(20.0, 0.5, 0.0)), 1e-3)


def test_welded_pair_conserves_com_velocity(test, device, solve_mode="serial"):
    """Hold the COM velocity of a welded two-link articulation to the integrator's own accuracy.

    The pair is the same physical object as the single link above -- same mass, centre of mass
    and inertia -- but its composite centre of mass sits away from the frame origin, so it
    exercises the reference-point bias. Drift over this run is ~0.20 m/s with the per-link
    frame correction and ~1.64 m/s without it; the bound sits between the two.
    """
    model = _build_welded_pair(device)
    test.assertLess(_spin_free_articulation(model), 0.5)


def test_welded_pair_drift_converges_with_timestep(test, device, solve_mode="serial"):
    """Show the residual drift is first-order in dt, not a fixed formulation error.

    Halving the step must roughly halve the drift. A formulation error would sit flat instead,
    which is what distinguished this defect from ordinary truncation error.
    """
    global DT_free_base_momentum  # noqa: PLW0603 - the step size is the quantity under test
    original = DT_free_base_momentum
    try:
        DT_free_base_momentum = 1.0 / 200.0
        coarse = _spin_free_articulation(_build_welded_pair(device))
        DT_free_base_momentum = 1.0 / 400.0
        fine = _spin_free_articulation(_build_welded_pair(device))
    finally:
        DT_free_base_momentum = original
    test.assertGreater(coarse, 0.0)
    test.assertLess(fine, 0.65 * coarse)


def test_offset_root_com_conserves_com_velocity(test, device, solve_mode="serial"):
    """Conserve momentum for a root link whose own COM is offset from its origin.

    This exercises the public-to-internal free-base shift, which is an identity only when the
    frame origin and the coordinate refer to the same point. It is a no-op for a bare primitive
    and the dominant error term for a real robot link.
    """
    model = _build_welded_pair(device, root_com_z=-0.076)
    test.assertLess(_spin_free_articulation(model), 0.5)


def test_matches_featherstone_reference(test, device, solve_mode="serial"):
    """Track SolverFeatherstone on chains deep enough to expose the free base.

    Featherstone solves the same dynamics without Steel's frame re-centring machinery, so
    it is an independent reference. A depth-2 serial chain is the shallowest case that
    distinguishes a correct free-base bias from one that merely looks right on a welded pair.
    """
    model = _build_serial_chain(device, depth=2)
    trajectories = []
    for solver_cls in (SolverFeatherstone, SolverSteel):
        state_0, state_1 = model.state(), model.state()
        joint_qd = state_0.joint_qd.numpy()
        joint_qd[3:6] = OMEGA
        state_0.joint_qd.assign(joint_qd)
        newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
        if solver_cls is SolverFeatherstone:
            solver = solver_cls(model, angular_damping=0.0)
        else:
            solver = solver_cls(model)
            solver._default_angular_damping.zero_()
        control = model.control()
        for _ in range(20):
            solver.step(state_0, state_1, control, None, DT_free_base_momentum)
            state_0, state_1 = state_1, state_0
        trajectories.append(state_0.body_qd.numpy().astype(np.float64).copy())
    test.assertLess(float(np.abs(trajectories[0] - trajectories[1]).max()), 1e-4)


class TestSteelFreeBaseMomentum(unittest.TestCase):
    pass


devices = get_cuda_test_devices()


for _name in (
    "test_single_link_conserves_com_velocity",
    "test_single_link_offset_com_tumbling",
    "test_welded_pair_conserves_com_velocity",
    "test_welded_pair_drift_converges_with_timestep",
    "test_offset_root_com_conserves_com_velocity",
    "test_matches_featherstone_reference",
):
    add_function_test(TestSteelFreeBaseMomentum, _name, globals()[_name], devices=get_test_devices())


DT_free_root_predictor = 1.0 / 200.0


STEPS_free_root_predictor = 80


RADIUS = 0.1


# Spin transverse to the slide so omega x v points along +/-z, straight into the contact normal.
OMEGA_Y = 20.0


SLIDE_VX = 2.0


@wp.kernel
def _record_slider_step(
    body_q: wp.array[wp.transform],
    rigid_contact_count: wp.array[int],
    step: int,
    # outputs
    heights: wp.array[float],
    peak_contacts: wp.array[int],
):
    """Record one slider sample without a per-step device synchronization."""
    heights[step] = wp.transform_get_translation(body_q[0])[2]
    peak_contacts[0] = wp.max(peak_contacts[0], rigid_contact_count[0])


def _undamped(model):
    """Disable the per-body angular damping, so the free root keeps its spin."""
    model.steel.rigid_body_angular_damping.zero_()
    return model


def _new_builder(**kwargs):
    builder = newton.ModelBuilder(**kwargs)
    SolverSteel.register_custom_attributes(builder)
    return builder


def _build_slider(device):
    """A frictionless sphere resting on a frictionless ground plane."""
    builder = _new_builder(gravity=(0.0, 0.0, -9.81))
    builder.default_shape_cfg.mu = 0.0
    body = builder.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, RADIUS), wp.quat_identity()),
        mass=1.0,
        com=wp.vec3(0.0, 0.0, 0.0),
        inertia=wp.mat33(0.004, 0.0, 0.0, 0.0, 0.004, 0.0, 0.0, 0.0, 0.004),
    )
    builder.add_shape_sphere(body, radius=RADIUS)
    builder.add_articulation([builder.add_joint_free(body)])
    builder.add_ground_plane()
    return _undamped(builder.finalize(device=device))


def _slide_heights(model, omega_y, solve_mode="serial", response="immediate"):
    """Slide the sphere at ``SLIDE_VX`` while spinning at ``omega_y``; return heights and peak contacts."""
    state_0, state_1 = model.state(), model.state()
    joint_qd = state_0.joint_qd.numpy()
    joint_qd[0:3] = (SLIDE_VX, 0.0, 0.0)
    joint_qd[3:6] = (0.0, omega_y, 0.0)
    state_0.joint_qd.assign(joint_qd)
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)

    solver = SolverSteel(model, **steel_mode_options(response))
    pipeline = newton.CollisionPipeline(model, broad_phase="nxn")
    contacts = pipeline.contacts()
    control = model.control()
    heights = wp.empty(STEPS_free_root_predictor, dtype=wp.float32, device=model.device)
    peak_contacts = wp.zeros(1, dtype=wp.int32, device=model.device)
    for step in range(STEPS_free_root_predictor):
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, DT_free_root_predictor)
        state_0, state_1 = state_1, state_0
        wp.launch(
            _record_slider_step,
            dim=1,
            inputs=[state_0.body_q, contacts.rigid_contact_count, step],
            outputs=[heights, peak_contacts],
            device=model.device,
        )
    return heights.numpy(), int(peak_contacts.numpy()[0])


def _world_com(model, state):
    """World position of the root body's center of mass [m]."""
    com_local = model.body_com.numpy().astype(np.float64).reshape(-1, 3)[0]
    q = state.body_q.numpy().astype(np.float64).reshape(-1, 7)[0]
    rot = wp.quat(*(float(c) for c in q[3:7]))
    return np.asarray(q[0:3]) + np.asarray(wp.quat_rotate(rot, wp.vec3(*com_local)))


def test_frictionless_slide_is_spin_invariant(test, device, solve_mode="serial", response="immediate"):
    """Keep a frictionless sliding sphere's height trajectory independent of its spin.

    Without friction the spin exerts no force. A predictor missing the ``omega x v`` term feeds
    the normal rows a phantom vertical velocity of ``dt * omega_y * vx`` (0.2 m/s here) and the
    heights diverge by millimetres within the run.
    """
    still, contacts_still = _slide_heights(_build_slider(device), 0.0, response)
    spinning, contacts_spin = _slide_heights(_build_slider(device), OMEGA_Y, response)
    test.assertGreater(min(contacts_still, contacts_spin), 0, "no contacts were generated")
    for label, heights in (("still", still), ("spinning", spinning)):
        test.assertLess(float(np.abs(heights - RADIUS).max()), 2e-3, f"{label} run left the ground support band")
    divergence = float(np.abs(spinning - still).max())
    test.assertLess(divergence, 1e-4, f"spin changed a frictionless slide by {divergence} m")


def test_anchored_spinner_com_stays_put(test, device, solve_mode="serial"):
    """Keep the center of mass of a force-free spinner with an offset joint anchor in place.

    The free joint's coordinate tracks the child anchor frame, offset from the center of mass by
    ``child_xform``; the anchor must orbit the stationary center of mass.
    """
    configs = (
        ("plain-offset", wp.transform(wp.vec3(0.1, 0.0, 0.0), wp.quat_identity()), wp.vec3(0.0, 0.0, 0.0)),
        (
            "rotated-anchor-offset-com",
            wp.transform(wp.vec3(0.1, 0.02, 0.0), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.7)),
            wp.vec3(0.03, -0.05, 0.02),
        ),
    )
    for label, child_xform, com in configs:
        with test.subTest(config=label):
            builder = _new_builder(gravity=(0.0, 0.0, 0.0))
            body = builder.add_link(
                mass=1.0, com=com, inertia=wp.mat33(0.01, 0.0, 0.0, 0.0, 0.012, 0.0, 0.0, 0.0, 0.014)
            )
            builder.add_articulation([builder.add_joint_free(body, child_xform=child_xform)])
            model = _undamped(builder.finalize(device=device))
            state_0, state_1 = model.state(), model.state()
            joint_qd = state_0.joint_qd.numpy()
            joint_qd[3:6] = (0.0, 0.0, 10.0)
            state_0.joint_qd.assign(joint_qd)
            newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
            start = _world_com(model, state_0)
            solver = SolverSteel(model)
            drift = 0.0
            for _ in range(STEPS_free_root_predictor):
                solver.step(state_0, state_1, model.control(), None, DT_free_root_predictor)
                state_0, state_1 = state_1, state_0
                drift = max(drift, float(np.linalg.norm(_world_com(model, state_0) - start)))
            test.assertLess(drift, 1e-4, f"COM of a force-free spinner drifted {drift} m")


def test_integrator_transport_identities(test, device):
    """Add ``omega x v * dt`` to a root free joint's linear coordinate and pass a descendant's through."""
    builder = _new_builder(gravity=(0.0, 0.0, 0.0))
    inertia = wp.mat33(0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.01)
    parent = builder.add_link(mass=1.0, inertia=inertia)
    child = builder.add_link(xform=wp.transform(wp.vec3(0.5, 0.0, 0.0), wp.quat_identity()), mass=1.0, inertia=inertia)
    root = builder.add_joint_free(parent)
    nested = builder.add_joint_free(child, parent=parent)
    builder.add_articulation([root, nested])
    model = builder.finalize(device=device)

    state = model.state()
    joint_qd = state.joint_qd.numpy()
    joint_qd[0:3] = (0.4, 0.0, 0.0)
    joint_qd[3:6] = (0.0, 0.0, 3.0)
    joint_qd[6:9] = (0.4, 0.0, 0.0)
    joint_qd[9:12] = (0.0, 0.0, 3.0)
    state.joint_qd.assign(joint_qd)
    q_new = wp.zeros_like(state.joint_q)
    qd_new = wp.zeros_like(state.joint_qd)
    wp.launch(
        integrate_generalized_joints,
        dim=model.joint_count,
        inputs=[
            model.joint_type,
            model.joint_parent,
            model.joint_child,
            model.joint_q_start,
            model.joint_qd_start,
            wp.zeros(model.joint_count, dtype=wp.int32, device=device),
            model.joint_dof_dim,
            model.body_com,
            model.joint_X_c,
            state.joint_q,
            state.joint_qd,
            wp.zeros_like(state.joint_qd),
            DT_free_root_predictor,
            wp.zeros(model.body_count, dtype=wp.float32, device=device),
            wp.zeros(model.body_count, dtype=wp.float32, device=device),
            wp.ones(model.joint_count, dtype=wp.int32, device=device),
        ],
        outputs=[q_new, qd_new],
        device=device,
    )
    out = qd_new.numpy()
    transport = np.cross((0.0, 0.0, 3.0), (0.4, 0.0, 0.0)) * DT_free_root_predictor
    np.testing.assert_allclose(out[0:3], np.array((0.4, 0.0, 0.0)) + transport, rtol=1e-6)
    np.testing.assert_allclose(out[3:6], (0.0, 0.0, 3.0), atol=1e-7)
    np.testing.assert_allclose(out[6:9], (0.4, 0.0, 0.0), atol=1e-7, err_msg="descendant gained transport")
    np.testing.assert_allclose(out[9:12], (0.0, 0.0, 3.0), atol=1e-7)


def test_predictor_and_qdd_transport_identities(test, device, solve_mode="serial"):
    """Apply the transport term in the predictor and remove it in the solved-velocity conversion."""
    model = _build_slider(device)
    solver = SolverSteel(model)
    test.assertEqual(solver._free_root_joint_count, 1)
    state_in, state_out = model.state(), model.state()
    state_aug = solver._prepare_augmented_state(state_in)

    qd_np = np.array((2.0, 0.0, 0.0, 0.0, 20.0, 0.0), dtype=np.float32)
    qdd_np = np.array((0.3, -0.4, 0.5, 0.1, -0.2, 0.25), dtype=np.float32)
    state_in.joint_qd.assign(qd_np)
    solver._qd_work.assign(qd_np)
    state_aug._joint_qdd.assign(qdd_np)
    solver._stage3_compute_v_hat(state_in, state_aug, DT_free_root_predictor, solver._qd_work)
    transport = np.cross(qd_np[3:6], qd_np[0:3])
    expected_v_hat = qd_np + qdd_np * DT_free_root_predictor
    expected_v_hat[0:3] += transport * DT_free_root_predictor
    np.testing.assert_allclose(solver._v_hat.numpy(), expected_v_hat, rtol=1e-6, atol=1e-7)

    v_out_np = np.array((1.8, 0.1, -0.15, 0.05, 19.5, 0.25), dtype=np.float32)
    solver._v_out.assign(v_out_np)
    wp.launch(
        update_qdd_from_velocity,
        dim=model.joint_dof_count,
        inputs=[
            state_in.joint_qd,
            solver._kinematic_dof_mask,
            1.0 / DT_free_root_predictor,
            solver._dynamics_dof_active,
        ],
        outputs=[solver._v_out, state_aug._joint_qdd],
        device=device,
    )
    wp.launch(
        remove_free_root_transport_from_qdd,
        dim=solver._free_root_joint_count,
        inputs=[
            solver._free_root_joint_indices,
            model.joint_qd_start,
            solver._kinematic_joint_mask,
            state_in.joint_qd,
            solver._dynamics_joint_active,
        ],
        outputs=[state_aug._joint_qdd],
        device=device,
    )
    expected_qdd = (v_out_np - qd_np) / DT_free_root_predictor
    expected_qdd[0:3] -= transport
    np.testing.assert_allclose(state_aug._joint_qdd.numpy(), expected_qdd, rtol=1e-6, atol=1e-5)
    wp.launch(
        integrate_generalized_joints,
        dim=model.joint_count,
        inputs=[
            model.joint_type,
            model.joint_parent,
            model.joint_child,
            model.joint_q_start,
            model.joint_qd_start,
            solver._kinematic_joint_mask,
            model.joint_dof_dim,
            model.body_com,
            model.joint_X_c,
            state_in.joint_q,
            state_in.joint_qd,
            state_aug._joint_qdd,
            DT_free_root_predictor,
            solver._rigid_body_angular_damping,
            solver._rigid_body_linear_damping,
            solver._dynamics_joint_active,
        ],
        outputs=[state_out.joint_q, state_out.joint_qd],
        device=device,
    )
    np.testing.assert_allclose(state_out.joint_qd.numpy(), v_out_np, rtol=1e-6, atol=1e-6)


def test_compact_root_metadata_includes_standalone_joint(test, device, solve_mode="serial"):
    """Keep every world-rooted free joint, but no descendant, in the compact root launch."""
    builder = _new_builder(gravity=(0.0, 0.0, 0.0))
    inertia = wp.mat33(0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.01)
    root_a = builder.add_link(mass=1.0, inertia=inertia)
    child = builder.add_link(mass=1.0, inertia=inertia)
    root_b = builder.add_link(mass=1.0, inertia=inertia)
    joint_a = builder.add_joint_free(root_a)
    nested = builder.add_joint_free(child, parent=root_a)
    joint_b = builder.add_joint_free(root_b)
    builder.add_articulation([joint_a, nested])
    # joint_b is deliberately outside every articulation.
    solver = SolverSteel(builder.finalize(device=device, skip_validation_joints=True))
    np.testing.assert_array_equal(solver._free_root_joint_indices.numpy(), (joint_a, joint_b))


def test_captured_step_matches_uncaptured(test, device, solve_mode="serial"):
    """Reproduce the eager trajectory by replaying a captured collide-and-step graph."""
    heights_ref, _ = _slide_heights(_build_slider(device), OMEGA_Y)

    model = _build_slider(device)
    state_0, state_1 = model.state(), model.state()
    joint_qd = state_0.joint_qd.numpy()
    joint_qd[0:3] = (SLIDE_VX, 0.0, 0.0)
    joint_qd[3:6] = (0.0, OMEGA_Y, 0.0)
    state_0.joint_qd.assign(joint_qd)
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    solver = SolverSteel(model)
    pipeline = newton.CollisionPipeline(model, broad_phase="nxn")
    contacts = pipeline.contacts()
    control = model.control()

    def one_step():
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, DT_free_root_predictor)
        # Copy back instead of swapping so the captured pointers stay valid.
        wp.copy(state_0.body_q, state_1.body_q)
        wp.copy(state_0.body_qd, state_1.body_qd)
        wp.copy(state_0.joint_q, state_1.joint_q)
        wp.copy(state_0.joint_qd, state_1.joint_qd)

    one_step()  # warm-up, matches the reference run's first step
    with wp.ScopedCapture(device) as capture:
        one_step()  # capture records this step without executing it
    heights = []
    for _ in range(STEPS_free_root_predictor - 1):
        wp.capture_launch(capture.graph)
        heights.append(float(state_0.body_q.numpy().reshape(-1, 7)[0, 2]))
    np.testing.assert_allclose(heights, heights_ref[1:], atol=1e-6)


class TestSteelFreeRootPredictor(unittest.TestCase):
    pass


for _name, _func in (
    ("test_frictionless_slide_is_spin_invariant", test_frictionless_slide_is_spin_invariant),
    ("test_anchored_spinner_com_stays_put", test_anchored_spinner_com_stays_put),
    ("test_integrator_transport_identities", test_integrator_transport_identities),
    ("test_predictor_and_qdd_transport_identities", test_predictor_and_qdd_transport_identities),
    ("test_compact_root_metadata_includes_standalone_joint", test_compact_root_metadata_includes_standalone_joint),
    ("test_captured_step_matches_uncaptured", test_captured_step_matches_uncaptured),
):
    # Graph capture needs CUDA; the other checks also run on CPU.
    _devices = devices if _func is test_captured_step_matches_uncaptured else get_test_devices()
    add_function_test(TestSteelFreeRootPredictor, _name, _func, devices=_devices)


# The propagation response solves the free sphere's contact as a body-space row.
add_function_test(
    TestSteelFreeRootPredictor,
    "test_frictionless_slide_is_spin_invariant_propagation",
    test_frictionless_slide_is_spin_invariant,
    devices=devices,
    response="propagation",
)


def _body_omega(state, body=0):
    q = wp.quat(*state.body_q.numpy()[body, 3:])
    omega = wp.vec3(*state.body_qd.numpy()[body, 3:])
    return np.asarray(wp.quat_rotate_inv(q, omega), dtype=np.float64)


def _undamped_builder():
    """Return a builder whose free bodies have no angular damping."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    newton.solvers.SolverSteel.register_custom_attributes(builder)
    return builder


def _finalize_undamped(builder, device):
    model = builder.finalize(device=device)
    model.steel.rigid_body_angular_damping.zero_()
    return model


def _model(device, inertia, omega, *, armature=0.0, mass=1.0):
    builder = _undamped_builder()
    builder.add_body(mass=mass, inertia=wp.mat33(inertia), com=wp.vec3(0.03, -0.02, 0.01))
    model = _finalize_undamped(builder, device)
    model.joint_armature.fill_(armature)
    state, output = model.state(), model.state()
    state.joint_qd.assign(np.array([0.1, 0.2, 0.3, *omega], dtype=np.float32))
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    return model, state, output


def test_free_spin_energy(test, device):
    """Conserve kinetic energy and angular momentum of a torque-free asymmetric spinning body."""
    inertia = np.diag([0.001, 0.02, 0.0205])
    model, state, output = _model(device, inertia, (100.0, 20.0, 50.0))
    solver = newton.solvers.SolverSteel(model)
    control = model.control()
    omega = _body_omega(state)
    energy = 0.5 * omega @ inertia @ omega
    momentum = np.linalg.norm(inertia @ omega)
    for step in range(1000):
        solver.step(state, output, control, None, 1.0 / 240.0)
        state, output = output, state
        omega = _body_omega(state)
        observed = 0.5 * omega @ inertia @ omega
        test.assertTrue(np.isfinite(observed), f"nonfinite energy at step {step}")
        test.assertAlmostEqual(observed / energy, 1.0, delta=1.0e-3, msg=f"step {step}")
    test.assertAlmostEqual(np.linalg.norm(inertia @ omega) / momentum, 1.0, delta=1.0e-3)
    np.testing.assert_allclose(state.body_qd.numpy()[0, :3], [0.1, 0.2, 0.3], atol=2.0e-4)


def test_principal_axis_torque(test, device):
    """Accelerate a body about a principal axis by torque over inertia plus armature."""
    inertia = np.diag([0.04, 0.02, 0.05])
    for armature in (0.0, 0.03):
        model, state, output = _model(device, inertia, (0.0, 0.0, 2.0), armature=armature)
        solver = newton.solvers.SolverSteel(model)
        control = model.control()
        torque = 0.1
        dt = 1.0 / 240.0
        for _ in range(120):
            state.body_f.assign(np.array([[0.0, 0.0, 0.0, 0.0, 0.0, torque]], dtype=np.float32))
            solver.step(state, output, control, None, dt)
            state, output = output, state
        expected = 2.0 + 120 * dt * torque / (inertia[2, 2] + armature)
        test.assertAlmostEqual(float(state.body_qd.numpy()[0, 5]), expected, delta=1.0e-4)


def test_rotated_inertia_and_armature(test, device):
    """Conserve rotational energy with a rotated inertia and armature across mass scales."""
    rotation = wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, 2.0, 3.0)), 0.7)
    basis = np.asarray(wp.quat_to_matrix(rotation), dtype=np.float64).reshape(3, 3)
    local_basis = np.asarray(wp.quat_to_matrix(wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.4))).reshape(3, 3)
    for scale, armature in ((1.0e-5, 0.0), (1.0, 0.003), (1.0e5, 0.0)):
        inertia = scale * local_basis @ np.diag([0.001, 0.02, 0.0205]) @ local_basis.T
        omega = basis @ local_basis @ np.array([20.0, 4.0, 10.0])
        model, state, output = _model(device, inertia, omega, mass=scale)
        rotor = armature * np.array([1.0, 2.0, 3.0])
        model.joint_armature.assign(np.array([0.0, 0.0, 0.0, *rotor], dtype=np.float32))
        q = state.joint_q.numpy()
        q[3:7] = np.asarray(rotation)
        state.joint_q.assign(q)
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        solver = newton.solvers.SolverSteel(model)
        control = model.control()
        w = _body_omega(state)
        initial = w @ inertia @ w + np.dot(rotor, omega * omega)
        for _ in range(200):
            solver.step(state, output, control, None, 1.0 / 240.0)
            state, output = output, state
        w = _body_omega(state)
        omega = state.body_qd.numpy()[0, 3:].astype(np.float64)
        final = w @ inertia @ w + np.dot(rotor, omega * omega)
        test.assertAlmostEqual(final / initial, 1.0, delta=1.0e-3, msg=f"scale={scale}, armature={armature}")


def test_gyro_precession_converges(test, device):
    """Match a double-precision Euler-equation reference for gyroscopic precession."""
    inertia = np.diag([0.001, 0.02, 0.0205])
    inverse = np.linalg.inv(inertia)
    initial = np.array([20.0, 4.0, 10.0])
    duration = 0.2

    def derivative(omega):
        return inverse @ np.cross(inertia @ omega, omega)

    # Independent double-precision Euler-equation reference in the body frame.
    reference = initial.copy()
    h = duration / 4096
    for _ in range(4096):
        k1 = derivative(reference)
        k2 = derivative(reference + 0.5 * h * k1)
        k3 = derivative(reference + 0.5 * h * k2)
        k4 = derivative(reference + h * k3)
        reference += h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0

    errors = []
    for steps in (48, 96):
        model, state, output = _model(device, inertia, initial)
        solver = newton.solvers.SolverSteel(model)
        control = model.control()
        for _ in range(steps):
            solver.step(state, output, control, None, duration / steps)
            state, output = output, state
        errors.append(np.linalg.norm(_body_omega(state) - reference))
    test.assertLess(errors[0], 0.1)
    test.assertLess(errors[1], 0.35 * errors[0])


def _mixed_scene(device, *, arm, totes):
    """Build two worlds with free bodies on both sides of a 19-DOF articulation."""
    template = _undamped_builder()
    if totes:
        template.add_body(
            xform=wp.transform(wp.vec3(-0.5, 0.0, 0.0), wp.quat_identity()),
            mass=1.0,
            inertia=wp.mat33(np.diag([0.001, 0.02, 0.0205])),
            com=wp.vec3(0.03, -0.02, 0.01),
        )
    if arm:
        joints = []
        parent = -1
        for _ in range(19):
            body = template.add_link(mass=0.5, inertia=wp.mat33(np.eye(3) * 0.02))
            joints.append(
                template.add_joint_revolute(
                    parent,
                    body,
                    parent_xform=wp.transform(wp.vec3(0.1, 0.0, 0.0), wp.quat_identity()),
                    axis=newton.Axis.Z,
                    target_ke=40.0,
                    target_kd=4.0,
                    armature=0.01,
                )
            )
            parent = body
        template.add_articulation(joints)
    if totes:
        template.add_body(
            xform=wp.transform(wp.vec3(0.5, 0.0, 0.0), wp.quat_identity()),
            mass=2.0,
            inertia=wp.mat33(np.diag([0.04, 0.002, 0.041])),
            com=wp.vec3(-0.02, 0.01, 0.04),
        )
    builder = _undamped_builder()
    builder.replicate(template, 2, spacing=(3.0, 0.0, 0.0))
    model = _finalize_undamped(builder, device)
    state, output = model.state(), model.state()
    velocity = state.joint_qd.numpy()
    free_joints = np.flatnonzero(model.joint_type.numpy() == newton.JointType.FREE)
    for i, joint in enumerate(free_joints):
        start = int(model.joint_qd_start.numpy()[joint])
        velocity[start + 3 : start + 6] = (100.0, 20.0, 50.0) if i % 2 == 0 else (20.0, 100.0, 50.0)
    state.joint_qd.assign(velocity)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    control = model.control()
    control.joint_target_q.fill_(0.1)
    # The 19 revolute joints keep two finite position-limit rows each.
    solver = newton.solvers.SolverSteel(model, articulation_constraint_max=64)
    return model, solver, control, [state, output]


def test_mixed_arm_and_spinning_bodies(test, device):
    """Preserve isolated arm and rotor dynamics with mixed response sizes and graph replay."""
    for execution in ("eager", "graph"):
        with test.subTest(execution=execution):
            scenes = [
                _mixed_scene(device, arm=True, totes=True),
                _mixed_scene(device, arm=True, totes=False),
                _mixed_scene(device, arm=False, totes=True),
            ]
            model, solver, _, states = scenes[0]
            free_bodies = (0, 20, 21, 41)
            inertias = model.body_inertia.numpy().astype(np.float64)

            def energies(state, free_bodies=free_bodies, inertias=inertias):
                """Measure each free body's rotational energy in its inertia frame."""
                values = []
                for body in free_bodies:
                    omega = _body_omega(state, body)
                    values.append(omega @ inertias[body] @ omega)
                return np.asarray(values)

            initial_energy = energies(states[0])
            test.assertIn(6, solver._L_by_size)
            test.assertIn(19, solver._L_by_size)

            def step(scenes=scenes):
                """Advance the mixed scene and its independent controls together."""
                for _, scene_solver, control, pair in scenes:
                    scene_solver.step(pair[0], pair[1], control, None, 1.0 / 240.0)
                    pair[0], pair[1] = pair[1], pair[0]

            # Compile and initialize the same layouts before capture.
            step()
            graph = None
            if execution == "graph":
                with wp.ScopedCapture(device=device) as capture:
                    step()
                    step()
                graph = capture.graph
            for _ in range(100):
                if graph is None:
                    step()
                    step()
                else:
                    wp.capture_launch(graph)
                current = scenes[0][3][0]
                np.testing.assert_allclose(energies(current) / initial_energy, 1.0, atol=1.0e-3, rtol=0.0)
                for field in ("body_q", "body_qd"):
                    width = 7 if field == "body_q" else 6
                    mixed = getattr(current, field).numpy().reshape(2, 21, width)
                    arm = getattr(scenes[1][3][0], field).numpy().reshape(2, 19, width)
                    totes = getattr(scenes[2][3][0], field).numpy().reshape(2, 2, width)
                    np.testing.assert_allclose(mixed[:, 1:20], arm, atol=3.0e-5, rtol=1.0e-6)
                    np.testing.assert_allclose(mixed[:, [0, 20]], totes, atol=3.0e-5, rtol=1.0e-6)
            test.assertGreater(float(np.abs(scenes[1][3][0].joint_q.numpy()).max()), 0.01)


def _anchored_spinner(device, inertia, omega_body, *, anchored, rotation):
    """A free body whose FREE joint has rotated parent and child anchors when ``anchored``."""
    builder = _undamped_builder()
    body = builder.add_link(mass=1.0, inertia=wp.mat33(inertia), com=wp.vec3(0.03, -0.02, 0.01))
    if anchored:
        parent_xform = wp.transform(
            wp.vec3(0.2, 0.0, 0.1), wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, 0.0, 1.0)), 0.9)
        )
        child_xform = wp.transform(wp.vec3(0.05, 0.0, 0.0), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.6))
    else:
        parent_xform = child_xform = wp.transform_identity()
    builder.add_articulation([builder.add_joint_free(body, parent_xform=parent_xform, child_xform=child_xform)])
    model = _finalize_undamped(builder, device)
    state, output = model.state(), model.state()
    q = state.joint_q.numpy()
    q[3:7] = np.asarray(rotation)
    state.joint_q.assign(q)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    # Set the body angular velocity through body_qd's world frame, then map it to joint_qd.
    world_rotation = wp.quat(*state.body_q.numpy()[0, 3:])
    omega_world = np.asarray(wp.quat_rotate(world_rotation, wp.vec3(*omega_body)))
    anchor = wp.transform_get_rotation(parent_xform)
    qd = state.joint_qd.numpy()
    qd[3:6] = np.asarray(wp.quat_rotate_inv(anchor, wp.vec3(*omega_world)))
    state.joint_qd.assign(qd)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    return model, state, output


def _world_momentum(state, inertia):
    rotation = np.asarray(wp.quat_to_matrix(wp.quat(*state.body_q.numpy()[0, 3:])), dtype=np.float64).reshape(3, 3)
    omega = state.body_qd.numpy()[0, 3:].astype(np.float64)
    world_inertia = rotation @ inertia @ rotation.T
    return world_inertia @ omega, 0.5 * omega @ world_inertia @ omega


def test_midpoint_rotation_steps_in_place(test, device):
    """The midpoint correction reads the start of the step even when integration overwrites it."""
    inertia = np.diag([0.001, 0.02, 0.0205])
    rotation = wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, 2.0, 3.0)), 0.7)
    for iterations in (0, 2):
        ends = []
        for in_place in (False, True):
            model, state, output = _anchored_spinner(
                device, inertia, (20.0, 4.0, 10.0), anchored=True, rotation=rotation
            )
            solver = newton.solvers.SolverSteel(model, free_rigid_rotation="midpoint", velocity_iterations=iterations)
            control = model.control()
            for _ in range(10):
                solver.step(state, state if in_place else output, control, None, 1.0 / 30.0)
                if not in_place:
                    state, output = output, state
            ends.append(state)
        with test.subTest(velocity_iterations=iterations):
            for name in ("body_q", "body_qd", "joint_q", "joint_qd"):
                np.testing.assert_array_equal(
                    getattr(ends[1], name).numpy(), getattr(ends[0], name).numpy(), err_msg=name
                )


def test_midpoint_rotation_conserves_world_momentum(test, device):
    """Keep a torque-free asymmetric body's world angular momentum fixed at a coarse step.

    The default end-of-step rotation keeps the energy and ``|L|`` but moves ``L`` by 46% of its length in
    these 2 s at 30 Hz; the midpoint rotation must keep it to roundoff, with any FREE anchor frames.
    """
    inertia = np.diag([0.001, 0.02, 0.0205])
    rotation = wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, 2.0, 3.0)), 0.7)
    for anchored in (False, True):
        drift = {}
        for mode in ("end", "midpoint"):
            model, state, output = _anchored_spinner(
                device, inertia, (20.0, 4.0, 10.0), anchored=anchored, rotation=rotation
            )
            solver = newton.solvers.SolverSteel(model, free_rigid_rotation=mode)
            control = model.control()
            momentum, energy = _world_momentum(state, inertia)
            for _ in range(60):
                solver.step(state, output, control, None, 1.0 / 30.0)
                state, output = output, state
            final_momentum, final_energy = _world_momentum(state, inertia)
            drift[mode] = float(np.linalg.norm(final_momentum - momentum) / np.linalg.norm(momentum))
            test.assertAlmostEqual(final_energy / energy, 1.0, delta=1.0e-4, msg=f"{mode}, anchored={anchored}")
        test.assertGreater(drift["end"], 0.1, f"anchored={anchored}")
        test.assertLess(drift["midpoint"], 1.0e-4, f"anchored={anchored}")


def test_midpoint_rotation_follows_applied_torque(test, device):
    """Change a gyroscope's world angular momentum by exactly the applied torque impulse."""
    inertia = np.diag([0.01, 0.01, 0.02])
    model, state, output = _anchored_spinner(
        device, inertia, (0.0, 0.0, 60.0), anchored=False, rotation=wp.quat_identity()
    )
    solver = newton.solvers.SolverSteel(model, free_rigid_rotation="midpoint")
    control = model.control()
    momentum, _ = _world_momentum(state, inertia)
    torque = np.array([0.05, 0.0, 0.0])
    for _ in range(60):
        state.body_f.assign(np.array([[0.0, 0.0, 0.0, *torque]], dtype=np.float32))
        solver.step(state, output, control, None, 1.0 / 30.0)
        state, output = output, state
    final_momentum, _ = _world_momentum(state, inertia)
    error = np.linalg.norm(final_momentum - (momentum + 2.0 * torque)) / np.linalg.norm(momentum)
    test.assertLess(error, 1.0e-4)


def _top_on_smooth_plane(device, mode):
    """A disc top spinning at 120 rad/s on its tip, tilted 0.25 rad, on a frictionless plane."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    newton.solvers.SolverSteel.register_custom_attributes(builder)
    builder.default_shape_cfg.mu = 0.0
    tilt = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.25)
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0051), tilt))
    builder.add_shape_cylinder(
        body, xform=wp.transform(wp.vec3(0.0, 0.0, 0.05), wp.quat_identity()), radius=0.05, half_height=0.004
    )
    builder.add_shape_capsule(
        body, xform=wp.transform(wp.vec3(0.0, 0.0, 0.03), wp.quat_identity()), radius=0.005, half_height=0.025
    )
    builder.add_ground_plane()
    model = _finalize_undamped(builder, device)
    state, output = model.state(), model.state()
    qd = state.joint_qd.numpy()
    qd[3:6] = np.asarray(wp.quat_rotate(tilt, wp.vec3(0.0, 0.0, 120.0)))
    state.joint_qd.assign(qd)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    return model, state, output, newton.solvers.SolverSteel(model, free_rigid_rotation=mode)


def test_midpoint_rotation_keeps_fast_top_up(test, device):
    """Check that a fast top on a frictionless plane keeps its tilt and vertical angular momentum.

    The plane's vertical forces cannot change the angular momentum's vertical component about the
    center of mass. With the end-of-step rotation the contact moment also turns the spin, and the top
    falls from a tilt of 0.25 rad onto its rim (axis z 0.97 -> 0.72) within 2 s at 120 Hz.
    """
    results = {}
    for mode in ("end", "midpoint"):
        model, state, output, solver = _top_on_smooth_plane(device, mode)
        pipeline = newton.CollisionPipeline(model, broad_phase="nxn")
        contacts = pipeline.contacts()
        control = model.control()
        inertia = model.body_inertia.numpy()[0].astype(np.float64)
        momentum, _ = _world_momentum(state, inertia)
        lowest = 1.0
        for _ in range(240):
            pipeline.collide(state, contacts)
            solver.step(state, output, control, contacts, 1.0 / 120.0)
            state, output = output, state
            rotation = np.asarray(wp.quat_to_matrix(wp.quat(*state.body_q.numpy()[0, 3:]))).reshape(3, 3)
            lowest = min(lowest, float(rotation[2, 2]))
        final_momentum, _ = _world_momentum(state, inertia)
        results[mode] = (lowest, final_momentum[2] / momentum[2])
    test.assertLess(results["end"][0], 0.8, results)
    test.assertGreater(results["midpoint"][0], 0.95, results)
    test.assertAlmostEqual(results["midpoint"][1], 1.0, delta=5.0e-3, msg=results)


def test_free_rigid_rotation_option(test, device):
    """Validate ``free_rigid_rotation`` and keep the end-of-step update the default."""
    model, _, _ = _model(device, np.diag([0.001, 0.02, 0.0205]), (1.0, 0.0, 0.0))
    test.assertEqual(newton.solvers.SolverSteel(model).free_rigid_rotation, "end")
    with test.assertRaises(ValueError):
        newton.solvers.SolverSteel(model, free_rigid_rotation="start")
    builder = newton.ModelBuilder()
    builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
    model = builder.finalize(device=device, requires_grad=True)
    with test.assertRaisesRegex(ValueError, 'free_rigid_rotation="end"'):
        newton.solvers.SolverSteel(model, free_rigid_rotation="midpoint", differentiable=True)


class TestSteelGyroscopic(unittest.TestCase):
    pass


for _device in get_cuda_test_devices():
    add_function_test(
        TestSteelGyroscopic,
        "test_mixed_arm_and_spinning_bodies",
        test_mixed_arm_and_spinning_bodies,
        devices=[_device],
    )
    add_function_test(TestSteelGyroscopic, "test_free_spin_energy", test_free_spin_energy, devices=[_device])
    add_function_test(TestSteelGyroscopic, "test_principal_axis_torque", test_principal_axis_torque, devices=[_device])
    add_function_test(
        TestSteelGyroscopic,
        "test_rotated_inertia_and_armature",
        test_rotated_inertia_and_armature,
        devices=[_device],
    )
    add_function_test(
        TestSteelGyroscopic, "test_gyro_precession_converges", test_gyro_precession_converges, devices=[_device]
    )

for _name, _func in (
    ("test_midpoint_rotation_steps_in_place", test_midpoint_rotation_steps_in_place),
    ("test_midpoint_rotation_conserves_world_momentum", test_midpoint_rotation_conserves_world_momentum),
    ("test_midpoint_rotation_follows_applied_torque", test_midpoint_rotation_follows_applied_torque),
    ("test_midpoint_rotation_keeps_fast_top_up", test_midpoint_rotation_keeps_fast_top_up),
    ("test_free_rigid_rotation_option", test_free_rigid_rotation_option),
):
    add_function_test(TestSteelGyroscopic, _name, _func, devices=get_test_devices())


# Off-origin center of mass, so the tests distinguish the body COM from the body origin.
COM_LOCAL = (0.05, -0.03, 0.02)


OMEGA_joint_qd_convention = (0.0, 0.0, 3.0)


V_COM = (0.1, -0.2, 0.05)


ORIGINS = ((0.0, 0.0, 0.6), (5.0, 0.0, 0.6), (20.0, 0.0, 0.6))


def _build_free_body(origin, device):
    """Build a single gravity-free, contact-free free-root body placed at ``origin``."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = builder.add_link(
        xform=wp.transform(wp.vec3(*origin), wp.quat_identity()),
        mass=1.0,
        com=wp.vec3(*COM_LOCAL),
        inertia=wp.mat33(0.02, 0.0, 0.0, 0.0, 0.03, 0.0, 0.0, 0.0, 0.04),
    )
    builder.add_articulation([builder.add_joint_free(parent=-1, child=body)])
    return builder.finalize(device=device)


def _step_once(model, solver):
    """Step ``solver`` once from the seeded public free-joint twist."""
    state_in, state_out = model.state(), model.state()
    joint_qd = state_in.joint_qd.numpy()
    joint_qd[0:3] = V_COM
    joint_qd[3:6] = OMEGA_joint_qd_convention
    state_in.joint_qd.assign(joint_qd)
    solver.step(state_in, state_out, model.control(), None, DT)
    return state_out


def test_public_eval_fk_round_trips_solver_body_qd(test, device, solve_mode="serial"):
    """Reproduce the solver's published body_qd with eval_fk on its joint state, far from the origin."""
    for origin in ORIGINS:
        with test.subTest(origin=origin):
            model = _build_free_body(origin, device)
            state_out = _step_once(model, SolverSteel(model))

            probe = model.state()
            probe.joint_q.assign(state_out.joint_q)
            probe.joint_qd.assign(state_out.joint_qd)
            newton.eval_fk(model, probe.joint_q, probe.joint_qd, probe)
            np.testing.assert_allclose(probe.body_qd.numpy(), state_out.body_qd.numpy(), rtol=1e-6, atol=1e-6)
            # body_qd's linear part is the COM velocity, independent of the distance from the origin.
            np.testing.assert_allclose(state_out.body_qd.numpy()[0][0:3], V_COM, rtol=0.0, atol=1e-3)


def test_joint_qd_matches_featherstone_far_from_origin(test, device, solve_mode="serial"):
    """Match SolverFeatherstone's joint_qd and body_qd from the same public twist, far from the origin."""
    for origin in ORIGINS:
        with test.subTest(origin=origin):
            model = _build_free_body(origin, device)
            reference = _step_once(model, SolverFeatherstone(model))
            state_out = _step_once(model, SolverSteel(model))
            # A convention mismatch would differ by omega x x_com_world, about 60 m/s at 20 m.
            np.testing.assert_allclose(state_out.joint_qd.numpy(), reference.joint_qd.numpy(), rtol=0.0, atol=1e-3)
            np.testing.assert_allclose(state_out.body_qd.numpy(), reference.body_qd.numpy(), rtol=0.0, atol=1e-3)


class TestSteelJointQdConvention(unittest.TestCase):
    pass


for _name, _func in (
    ("test_public_eval_fk_round_trips_solver_body_qd", test_public_eval_fk_round_trips_solver_body_qd),
    ("test_joint_qd_matches_featherstone_far_from_origin", test_joint_qd_matches_featherstone_far_from_origin),
):
    add_function_test(TestSteelJointQdConvention, _name, _func, devices=get_test_devices())


def _build_branched_d6(device):
    """Revolute root with a three-angular and a two-angular D6 child, all with off-origin COMs."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    axis = newton.ModelBuilder.JointDofConfig.create_unlimited
    inertia = wp.mat33(0.02, 0.0, 0.0, 0.0, 0.03, 0.0, 0.0, 0.0, 0.04)
    root = builder.add_link(mass=1.0, com=wp.vec3(*COM_LOCAL), inertia=inertia)
    ball_like = builder.add_link(mass=0.7, com=wp.vec3(0.1, 0.04, -0.05), inertia=inertia)
    universal = builder.add_link(mass=0.5, com=wp.vec3(-0.02, 0.08, 0.03), inertia=inertia)
    joints = [
        builder.add_joint_revolute(
            -1, root, axis=newton.Axis.Z, parent_xform=wp.transform((0.3, 0.1, 0.5), wp.quat_identity())
        ),
        builder.add_joint_d6(
            root,
            ball_like,
            angular_axes=[axis(axis=newton.Axis.X), axis(axis=newton.Axis.Y), axis(axis=newton.Axis.Z)],
            parent_xform=wp.transform((0.2, 0.0, 0.0), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.4)),
        ),
        builder.add_joint_d6(
            root,
            universal,
            angular_axes=[axis(axis=newton.Axis.Y), axis(axis=newton.Axis.Z)],
            parent_xform=wp.transform((-0.2, 0.1, 0.0), wp.quat_identity()),
        ),
    ]
    builder.add_articulation(joints)
    return builder.finalize(device=device)


def _fk_state(model, joint_q, joint_qd):
    state = model.state()
    state.joint_q.assign(np.asarray(joint_q, dtype=np.float32))
    state.joint_qd.assign(np.asarray(joint_qd, dtype=np.float32))
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    return state


def _spatial_velocity_at(model, state, point):
    """Body twists from eval_fk, referenced at the world point ``point``."""
    body_q = state.body_q.numpy().astype(np.float64)
    body_qd = state.body_qd.numpy().astype(np.float64)
    twists = []
    for pose, twist, com in zip(body_q, body_qd, model.body_com.numpy(), strict=True):
        com_world = np.array(wp.transform_point(wp.transform(*pose[:3], *pose[3:]), wp.vec3(*com)))
        twists.append(np.concatenate([twist[:3] + np.cross(twist[3:], point - com_world), twist[3:]]))
    return np.array(twists)


def _stage1_motion(solver, model, state):
    """Run the stage-1 forward pass; return the solve origin and each body's spatial velocity and bias."""
    solver._prepare_augmented_state(state)
    solver._stage1_fk_id(state, solver, model.state())
    origin = solver._articulation_origin.numpy()[0].astype(np.float64)
    return origin, solver._body_v_s.numpy(), solver._body_a_s.numpy(), solver._joint_S_s.numpy()


def test_multi_angular_d6_motion_matches_fk(test, device, **solver_kwargs):
    """Match eval_fk's body velocity and its time derivative through multi-angular D6 joints."""
    q = np.array((0.25, 0.4, -0.5, 0.6, 0.7, -0.35))
    qd = np.array((0.9, 1.1, -0.9, 1.3, 1.4, -1.2))
    _check_motion_matches_fk(test, _build_branched_d6(device), q, qd, **solver_kwargs)


def test_translated_d6_motion_matches_fk(test, device, **solver_kwargs):
    """Rotate D6 angular axes about the joint origin as translated by the D6's own linear DOFs."""
    q = np.array((0.8, -0.3, 0.4, 0.6, 0.5, 0.3, -0.4, 0.7, -0.2, 0.35, 0.5, -0.6))
    qd = np.array((0.7, -0.5, 0.3, 1.2, -0.6, 0.9, 1.1, -0.8, 0.4, -0.7, 1.3, 0.6))
    _check_motion_matches_fk(test, _build_translated_d6(device), q, qd, **solver_kwargs)


def test_translated_d6_spin_holds_position(test, device, solver_cls=SolverSteel, **solver_kwargs):
    """Spin a D6-rooted box in place one meter from its joint anchor without drifting or gaining energy."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    axis = newton.ModelBuilder.JointDofConfig
    body = builder.add_link()
    builder.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05)
    joint = builder.add_joint_d6(
        -1,
        body,
        linear_axes=[axis(axis=a) for a in newton.Axis],
        angular_axes=[axis(axis=newton.Axis.Y)],
        parent_xform=wp.transform((0.0, 0.0, 0.5), wp.quat_identity()),
    )
    builder.add_articulation([joint])
    builder.joint_q[0] = 1.0
    builder.joint_qd[3] = 6.0
    model = builder.finalize(device=device)
    solver = solver_cls(model, **solver_kwargs)
    state_0, state_1, control = model.state(), model.state(), model.control()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    substeps = 20 if solver_cls is SolverFeatherstone else 1
    for _ in range(60 * substeps):
        solver.step(state_0, state_1, control, None, 1.0 / (240.0 * substeps))
        state_0, state_1 = state_1, state_0
    body_q = state_0.body_q.numpy()[body]
    np.testing.assert_allclose(body_q[:3], (1.0, 0.0, 0.5), rtol=0.0, atol=1e-3)
    # 0.25 s at 6 rad/s turns the box 1.5 rad about y.
    np.testing.assert_allclose(body_q[3:], (0.0, np.sin(0.75), 0.0, np.cos(0.75)), rtol=0.0, atol=1e-4)
    np.testing.assert_allclose(state_0.body_qd.numpy()[body], (0.0, 0.0, 0.0, 0.0, 6.0, 0.0), rtol=0.0, atol=1e-2)


def _check_motion_matches_fk(test, model, q, qd, **solver_kwargs):
    solver = SolverSteel(model, **solver_kwargs)
    test.assertEqual(solver._tree_plan is not None, solver_kwargs.get("parallel_tree", False))
    origin, v_s, a_s, _ = _stage1_motion(solver, model, _fk_state(model, q, qd))
    np.testing.assert_allclose(v_s, _spatial_velocity_at(model, _fk_state(model, q, qd), origin), rtol=0.0, atol=1e-5)
    # With zero joint accelerations the bias is the derivative of the twist along q + t qd.
    h = 1e-3
    forward = _spatial_velocity_at(model, _fk_state(model, q + h * qd, qd), origin)
    backward = _spatial_velocity_at(model, _fk_state(model, q - h * qd, qd), origin)
    np.testing.assert_allclose(a_s, (forward - backward) / (2.0 * h), rtol=0.0, atol=2e-3)


def _build_translated_d6(device):
    """Floating D6 root (XYZ + pitch) carrying D6 children that mix linear and one to three angular axes."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    axis = newton.ModelBuilder.JointDofConfig.create_unlimited
    inertia = wp.mat33(0.02, 0.0, 0.0, 0.0, 0.03, 0.0, 0.0, 0.0, 0.04)
    root = builder.add_link(mass=1.0, com=wp.vec3(*COM_LOCAL), inertia=inertia)
    gimbal = builder.add_link(mass=0.7, com=wp.vec3(0.1, 0.04, -0.05), inertia=inertia)
    slider = builder.add_link(mass=0.5, com=wp.vec3(-0.02, 0.08, 0.03), inertia=inertia)
    joints = [
        builder.add_joint_d6(
            -1,
            root,
            linear_axes=[axis(axis=a) for a in newton.Axis],
            angular_axes=[axis(axis=newton.Axis.Y)],
            parent_xform=wp.transform((0.3, 0.1, 0.5), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.3)),
        ),
        builder.add_joint_d6(
            root,
            gimbal,
            linear_axes=[axis(axis=newton.Axis.X)],
            angular_axes=[axis(axis=newton.Axis.X), axis(axis=newton.Axis.Y), axis(axis=newton.Axis.Z)],
            parent_xform=wp.transform((0.2, 0.0, 0.0), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.4)),
        ),
        builder.add_joint_d6(
            root,
            slider,
            linear_axes=[axis(axis=newton.Axis.Y), axis(axis=newton.Axis.Z)],
            angular_axes=[axis(axis=newton.Axis.Y), axis(axis=newton.Axis.Z)],
            parent_xform=wp.transform((-0.2, 0.1, 0.0), wp.quat_identity()),
        ),
    ]
    builder.add_articulation(joints)
    return builder.finalize(device=device)


def test_free_and_distance_roots_use_com_twists(test, device, **solver_kwargs):
    """Reference FREE and DISTANCE root twists at the root COM, with an off-origin COM far from the world origin."""
    for kind in ("free", "distance"):
        with test.subTest(kind=kind):
            builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
            body = builder.add_link(
                xform=wp.transform(wp.vec3(*ORIGINS[-1]), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.7)),
                mass=1.0,
                com=wp.vec3(*COM_LOCAL),
                inertia=wp.mat33(0.02, 0.0, 0.0, 0.0, 0.03, 0.0, 0.0, 0.0, 0.04),
            )
            builder.add_articulation([getattr(builder, f"add_joint_{kind}")(parent=-1, child=body)])
            model = builder.finalize(device=device)
            joint_qd = np.array((*V_COM, 0.4, -0.6, 1.1))
            state = _fk_state(model, model.joint_q.numpy(), joint_qd)
            solver = SolverSteel(model, enable_joint_limits=False, **solver_kwargs)
            origin, v_s, a_s, motion = _stage1_motion(solver, model, state)

            com_world = wp.transform_point(wp.transform(*state.body_q.numpy()[0]), wp.vec3(*COM_LOCAL))
            np.testing.assert_allclose(origin, com_world, rtol=0.0, atol=1e-5)
            np.testing.assert_allclose(motion, np.eye(6), rtol=0.0, atol=0.0)
            np.testing.assert_allclose(v_s[0], joint_qd, rtol=0.0, atol=1e-6)
            np.testing.assert_allclose(a_s[0], 0.0, rtol=0.0, atol=1e-6)


# Torque-free spin about a non-principal axis plus a drift, for the FREE joints that are not their articulation's root.
OMEGA_non_root_free = (3.0, 2.0, 1.0)


V_non_root_free = (0.5, -0.2, 0.1)


INERTIA_non_root_free = np.diag((0.1, 0.2, 0.3))


def _build_non_root_free(device, layout, kind="free"):
    """One articulation whose last joint is a FREE (or ``kind``) joint other than its first; return the model and its body.

    ``layout`` places that joint after a FIXED root (``"after_fixed_root"``), as a second free root after a
    spinning one (``"second_free_root"``), or below a revolute link of a spinning free root (``"below_moving_link"``),
    whose second revolute link branches the tree. Every layout is branched, so ``parallel_tree`` gets a tree plan.
    The other bodies move, the joint's body sits 1.5 m from the articulation origin with an off-origin COM, and its
    world twist is ``(V_non_root_free, OMEGA_non_root_free)``.
    """
    builder = _new_builder(gravity=(0.0, 0.0, 0.0))
    inertia = wp.mat33(*INERTIA_non_root_free.flatten())

    def link(x, y):
        return builder.add_link(
            xform=wp.transform((x, y, 1.0), wp.quat_identity()), mass=1.3, com=wp.vec3(*COM_LOCAL), inertia=inertia
        )

    root = link(1.5, 0.0)
    if layout == "after_fixed_root":
        joints = [builder.add_joint_fixed(-1, root, parent_xform=wp.transform((1.5, 0.0, 1.0), wp.quat_identity()))]
    else:
        joints = [builder.add_joint_free(root)]
    parent, anchor = -1, wp.transform_identity()
    if layout == "below_moving_link":
        parent = link(1.5, 0.5)
        tilt = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.3)
        joints.append(
            builder.add_joint_revolute(
                root, parent, axis=newton.Axis.Z, parent_xform=wp.transform((0.0, 0.5, 0.0), tilt)
            )
        )
        branch = link(1.5, -0.5)
        joints.append(
            builder.add_joint_revolute(
                root, branch, axis=newton.Axis.X, parent_xform=wp.transform((0.0, -0.5, 0.0), wp.quat_identity())
            )
        )
        anchor = wp.transform((-1.5, -0.5, 0.0), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.4))
    body = link(0.0, 0.0)
    joints.append(getattr(builder, f"add_joint_{kind}")(parent=parent, child=body, parent_xform=anchor))
    builder.add_articulation(joints)
    model = builder.finalize(device=device)
    model.steel.rigid_body_angular_damping.zero_()
    model.steel.rigid_body_linear_damping.zero_()

    joint_qd = model.joint_qd.numpy()
    if layout != "after_fixed_root":
        joint_qd[0:6] = (0.3, 0.1, -0.2, -1.0, 2.5, 0.7)
    if layout == "below_moving_link":
        joint_qd[6:8] = (1.5, -0.8)
    model.joint_qd.assign(joint_qd)
    # Set the FREE body's world twist and let eval_ik express it in its joint's (possibly moving) parent frame.
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    body_qd = state.body_qd.numpy()
    body_qd[body] = (*V_non_root_free, *OMEGA_non_root_free)
    state.body_qd.assign(body_qd)
    newton.eval_ik(model, state, model.joint_q, model.joint_qd)
    return model, body


def _rigid_body_invariants(model, state, body):
    """COM position, COM velocity, angular momentum about the COM and kinetic energy of ``body``, in world."""
    pose = wp.transform(*state.body_q.numpy()[body])
    rotation = np.asarray(wp.quat_to_matrix(wp.transform_get_rotation(pose)), dtype=np.float64).reshape(3, 3)
    com = np.asarray(wp.transform_point(pose, wp.vec3(*model.body_com.numpy()[body])), dtype=np.float64)
    twist = state.body_qd.numpy()[body].astype(np.float64)
    inertia = rotation @ model.body_inertia.numpy()[body].astype(np.float64) @ rotation.T
    mass = float(model.body_mass.numpy()[body])
    momentum = inertia @ twist[3:]
    energy = 0.5 * mass * twist[:3] @ twist[:3] + 0.5 * twist[3:] @ momentum
    return com, twist[:3], momentum, energy


def test_non_root_free_joints_use_com_twists(test, device, **solver_kwargs):
    """Reference every FREE and DISTANCE joint's twist at its child COM, not only the articulation root's.

    The forward pass must reproduce eval_fk's body twists at the solve origin, and each such joint's motion
    subspace, moved to its child COM, must be the parent anchor's axes.
    """
    for kind, layout in itertools.product(
        ("free", "distance"), ("after_fixed_root", "second_free_root", "below_moving_link")
    ):
        with test.subTest(kind=kind, layout=layout):
            model, body = _build_non_root_free(device, layout, kind)
            state = _fk_state(model, model.joint_q.numpy(), model.joint_qd.numpy())
            origin, v_s, _, motion = _stage1_motion(SolverSteel(model, **solver_kwargs), model, state)
            np.testing.assert_allclose(v_s, _spatial_velocity_at(model, state, origin), rtol=0.0, atol=1e-5)

            joint = int(np.flatnonzero(model.joint_child.numpy() == body)[0])
            parent = int(model.joint_parent.numpy()[joint])
            anchor = wp.transform(*model.joint_X_p.numpy()[joint])
            if parent >= 0:
                anchor = wp.transform(*state.body_q.numpy()[parent]) * anchor
            rotation = np.asarray(wp.quat_to_matrix(wp.transform_get_rotation(anchor))).reshape(3, 3)
            com = _rigid_body_invariants(model, state, body)[0]
            start = int(model.joint_qd_start.numpy()[joint])
            columns = motion[start : start + 6].astype(np.float64)
            at_com = columns.copy()
            at_com[:, :3] += np.cross(columns[:, 3:], com - origin)
            expected = np.zeros((6, 6))
            expected[:3, :3] = rotation.T
            expected[3:, 3:] = rotation.T
            np.testing.assert_allclose(at_com, expected, rtol=0.0, atol=1e-5)


def _non_root_free_drift(test, device, layout, dt, duration, **solver_kwargs):
    """Step a torque-free non-root FREE body; return its relative drift from the exact rigid-body motion.

    Without gravity or contacts the body's COM moves in a straight line at its initial velocity and its angular
    momentum and kinetic energy stay constant, whatever its articulation's other bodies do. The drifts are the
    COM velocity, COM position, angular momentum and energy errors, each relative to its own initial scale.
    """
    model, body = _build_non_root_free(device, layout)
    solver = SolverSteel(model, **solver_kwargs)
    test.assertEqual(solver._tree_plan is not None, solver_kwargs.get("parallel_tree", False))
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    control = model.control()
    com_0, velocity_0, momentum_0, energy_0 = _rigid_body_invariants(model, state_0, body)
    steps = round(duration / dt)
    for _ in range(steps):
        solver.step(state_0, state_1, control, None, dt)
        state_0, state_1 = state_1, state_0
    com, velocity, momentum, energy = _rigid_body_invariants(model, state_0, body)
    speed = np.linalg.norm(velocity_0)
    return np.array(
        (
            np.linalg.norm(velocity - velocity_0) / speed,
            np.linalg.norm(com - com_0 - velocity_0 * steps * dt) / (speed * steps * dt),
            np.linalg.norm(momentum - momentum_0) / np.linalg.norm(momentum_0),
            abs(energy / energy_0 - 1.0),
        )
    )


def test_non_root_free_joint_conserves_momentum(test, device, **solver_kwargs):
    """Converge a torque-free body on a non-root FREE joint to its exact rigid-body motion as the step shrinks.

    The integrator is first order, so quartering the step must cut every drift about fourfold (or leave it at
    float32 roundoff). A twist read at the articulation origin instead adds a step-independent acceleration,
    ``-(alpha x r + omega x (omega x r))`` for the lever ``r`` from that origin to the body's COM.
    """
    for layout in ("after_fixed_root", "second_free_root", "below_moving_link"):
        with test.subTest(layout=layout):
            coarse = _non_root_free_drift(test, device, layout, 1.0 / 240.0, 0.5, **solver_kwargs)
            fine = _non_root_free_drift(test, device, layout, 1.0 / 960.0, 0.5, **solver_kwargs)
            np.testing.assert_array_less(fine, np.maximum(0.35 * coarse, 1.0e-4), err_msg=f"coarse drift {coarse}")


def _build_jointless_parent_loop(device, world_parent=False, worlds=2):
    """Build a hanging parallelogram whose second pivot is a massless link without a joint; return the model.

    The root link hangs from the world and carries the coupler and a side branch; the follower hangs from the
    jointless link, whose body index lies inside the articulation's bodies, and a BALL closure joins the coupler
    to it. With ``world_parent`` the follower hangs from the world at the link's pose instead, and the link is
    left out. Each world is a copy spaced 2 m along x.
    """
    template = newton.ModelBuilder()
    inertia = wp.mat33(0.01, 0.0, 0.0, 0.0, 0.02, 0.0, 0.0, 0.0, 0.03)
    pivot_xform = wp.transform(wp.vec3(0.4, 0.0, 1.0), wp.quat_identity())
    root = template.add_link(mass=1.0, inertia=inertia, com=wp.vec3(0.0, 0.0, -0.2))
    pivot = -1 if world_parent else template.add_link(mass=0.0, xform=pivot_xform)
    coupler = template.add_link(mass=0.5, inertia=inertia, com=wp.vec3(0.2, 0.0, 0.0))
    branch = template.add_link(mass=0.3, inertia=inertia, com=wp.vec3(0.0, 0.0, -0.1))
    follower = template.add_link(mass=1.0, inertia=inertia, com=wp.vec3(0.0, 0.0, -0.2))

    def revolute(parent, child, parent_xform):
        return template.add_joint_revolute(parent, child, axis=newton.Axis.Y, parent_xform=parent_xform)

    def offset(x, z):
        return wp.transform(wp.vec3(x, 0.0, z), wp.quat_identity())

    template.add_articulation(
        [
            revolute(-1, root, offset(0.0, 1.0)),
            revolute(root, coupler, offset(0.0, -0.4)),
            revolute(root, branch, offset(0.0, -0.1)),
            revolute(pivot, follower, pivot_xform if world_parent else wp.transform_identity()),
        ]
    )
    template.add_joint_ball(coupler, follower, parent_xform=offset(0.4, 0.0), child_xform=offset(0.0, -0.4))
    builder = newton.ModelBuilder()
    builder.replicate(template, worlds, spacing=(2.0, 0.0, 0.0))
    model = builder.finalize(device=device)
    model.joint_q.assign(np.linspace(-0.2, 0.3, model.joint_coord_count, dtype=np.float32))
    return model


@contextlib.contextmanager
def _nan_filled_empty_arrays():
    """Fill every float array that ``wp.empty`` and ``wp.empty_like`` return with NaN, so unwritten entries show."""
    empty, empty_like = wp.empty, wp.empty_like

    def poison(array):
        if getattr(array.dtype, "_wp_scalar_type_", array.dtype) in (wp.float16, wp.float32, wp.float64):
            array.fill_(float("nan"))
        return array

    with (
        mock.patch.object(wp, "empty", lambda *args, **kwargs: poison(empty(*args, **kwargs))),
        mock.patch.object(wp, "empty_like", lambda *args, **kwargs: poison(empty_like(*args, **kwargs))),
    ):
        yield


def test_jointless_parent_is_a_world_fixed_frame(test, device, capture=False, **solver_kwargs):
    """Step a link hanging from a link without a joint like the same link hanging from the world at its pose.

    No articulation joint places the jointless link, so the solver must not read uninitialized memory for its
    velocity or acceleration: the solver allocates its buffers while ``wp.empty`` returns NaN-filled arrays.
    The jointless link is given a nonzero input velocity, which no child may inherit. The trajectories match
    exactly (bodies to roundoff on the parallel tree), and the jointless link keeps its pose and input velocity.
    """
    steps = 50
    results = []
    for world_parent in (False, True):
        model = _build_jointless_parent_loop(device, world_parent=world_parent)
        with _nan_filled_empty_arrays():
            solver = SolverSteel(model, iterations=8, **solver_kwargs)
        test.assertTrue(solver._connect_count)
        state_0, state_1 = model.state(), model.state()
        newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
        if not world_parent:
            link_qd = np.array([1.0, 0.0, 0.5, 0.3, -0.2, 0.4], dtype=np.float32)
            body_qd = state_0.body_qd.numpy().reshape(2, -1, 6)
            body_qd[:, 1] = link_qd
            for state in (state_0, state_1):
                state.body_qd.assign(body_qd.reshape(-1, 6))
        control = model.control()

        def step(solver=solver, state_0=state_0, state_1=state_1, control=control):
            solver.step(state_0, state_1, control, None, 1.0 / 240.0)
            # Copy back instead of swapping so a captured graph's pointers stay valid.
            for name in ("body_q", "body_qd", "joint_q", "joint_qd"):
                wp.copy(getattr(state_0, name), getattr(state_1, name))

        if capture:
            # The capture records the first step without running it; every replay reads the solver's buffers.
            with wp.ScopedCapture(device) as recorded:
                step()
            for _ in range(steps):
                wp.capture_launch(recorded.graph)
        else:
            for _ in range(steps):
                step()
        body_q, body_qd = state_0.body_q.numpy().reshape(2, -1, 7), state_0.body_qd.numpy().reshape(2, -1, 6)
        if not world_parent:
            initial = model.body_q.numpy().reshape(2, -1, 7)
            np.testing.assert_array_equal(body_q[:, 1], initial[:, 1])
            np.testing.assert_array_equal(body_qd[:, 1], np.broadcast_to(link_qd, body_qd[:, 1].shape))
            # Drop the jointless link, so both models list the same moving bodies.
            body_q, body_qd = np.delete(body_q, 1, axis=1), np.delete(body_qd, 1, axis=1)
        results.append((state_0.joint_q.numpy(), state_0.joint_qd.numpy(), body_q, body_qd))
    # The parallel tree may plan only one of the two models, which reorders its body pose and velocity sums.
    body_atol = 1e-6 if solver_kwargs.get("parallel_tree") else 0.0
    for name, jointless, world in zip(("joint_q", "joint_qd", "body_q", "body_qd"), *results, strict=True):
        test.assertTrue(np.all(np.isfinite(jointless)), name)
        atol = body_atol if name.startswith("body") else 0.0
        np.testing.assert_allclose(jointless, world, rtol=0.0, atol=atol, err_msg=name)


class TestSteelJointMotion(unittest.TestCase):
    pass


for _name, _func in (
    ("test_multi_angular_d6_motion_matches_fk", test_multi_angular_d6_motion_matches_fk),
    ("test_translated_d6_motion_matches_fk", test_translated_d6_motion_matches_fk),
    ("test_translated_d6_spin_holds_position", test_translated_d6_spin_holds_position),
    ("test_free_and_distance_roots_use_com_twists", test_free_and_distance_roots_use_com_twists),
    ("test_non_root_free_joints_use_com_twists", test_non_root_free_joints_use_com_twists),
    ("test_non_root_free_joint_conserves_momentum", test_non_root_free_joint_conserves_momentum),
):
    add_function_test(TestSteelJointMotion, _name, _func, devices=get_test_devices(), solve_mode="serial")
for _mode in ("propagation", "colored"):
    add_function_test(
        TestSteelJointMotion,
        f"test_non_root_free_joint_conserves_momentum_{_mode}",
        test_non_root_free_joint_conserves_momentum,
        devices=get_cuda_test_devices(),
        **steel_mode_options(_mode),
    )
add_function_test(
    TestSteelJointMotion,
    "test_non_root_free_joint_conserves_momentum_parallel_tree",
    test_non_root_free_joint_conserves_momentum,
    devices=get_cuda_test_devices(),
    parallel_tree=True,
)
add_function_test(
    TestSteelJointMotion,
    "test_jointless_parent_is_a_world_fixed_frame",
    test_jointless_parent_is_a_world_fixed_frame,
    devices=get_test_devices(),
)
add_function_test(
    TestSteelJointMotion,
    "test_jointless_parent_is_a_world_fixed_frame_parallel_tree",
    test_jointless_parent_is_a_world_fixed_frame,
    devices=get_cuda_test_devices(),
    parallel_tree=True,
)
add_function_test(
    TestSteelJointMotion,
    "test_jointless_parent_is_a_world_fixed_frame_captured",
    test_jointless_parent_is_a_world_fixed_frame,
    devices=get_cuda_test_devices(),
    capture=True,
)
add_function_test(
    TestSteelJointMotion,
    "test_jointless_parent_is_a_world_fixed_frame_reuse_kinematics",
    test_jointless_parent_is_a_world_fixed_frame,
    devices=get_cuda_test_devices(),
    reuse_kinematics=True,
)
add_function_test(
    TestSteelJointMotion,
    "test_translated_d6_spin_holds_position_propagation",
    test_translated_d6_spin_holds_position,
    devices=get_cuda_test_devices(),
    solve_mode="serial",
    articulated_contact_response="propagation",
)
add_function_test(
    TestSteelJointMotion,
    "test_translated_d6_spin_holds_position_featherstone",
    test_translated_d6_spin_holds_position,
    devices=get_test_devices(),
    solver_cls=SolverFeatherstone,
)
add_function_test(
    TestSteelJointMotion,
    "test_multi_angular_d6_motion_matches_fk_parallel_tree",
    test_multi_angular_d6_motion_matches_fk,
    devices=get_cuda_test_devices(),
    solve_mode="serial",
    parallel_tree=True,
)


def _build_two_worlds_with_global_body(device):
    """Two worlds with one driven slider each, plus one global (world -1) free body."""
    template = newton.ModelBuilder(gravity=wp.vec3(0.0))
    body = template.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
    joint = template.add_joint_prismatic(-1, body, axis=newton.Axis.X, target_ke=100.0, target_kd=1.0)
    template.add_articulation([joint])

    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    builder.add_world(template)
    builder.add_world(template)
    builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
    model = builder.finalize(device=device)
    np.testing.assert_array_equal(model.articulation_world.numpy(), [0, 1, -1])
    return model


def _mask(values, device):
    return wp.array(values, dtype=wp.bool, device=device)


def test_reset_validates_mask_length(test, device, solve_mode="serial"):
    """Accept ``(world_count + 1,)`` masks and reject every other length, including the legacy ``(world_count,)``."""
    model = _build_two_worlds_with_global_body(device)
    solver = SolverSteel(model)
    state = model.state()
    solver._impulses.fill_(17.0)
    before = solver._impulses.numpy().copy()

    # Two worlds: the valid mask has three entries, the last one selecting global entities.
    solver.reset(state, _mask([True, False, True], device))
    for length in (1, 2, 4):
        with test.subTest(length=length):
            with test.assertRaisesRegex(ValueError, r"model\.world_count \+ 1 \(3\)"):
                solver.reset(state, wp.ones(length, dtype=wp.bool, device=device))
    with test.assertRaisesRegex(TypeError, "dtype bool"):
        solver.reset(state, wp.ones(3, dtype=wp.int32, device=device))
    # The solver keeps no impulse history, so a reset never touches the impulse scratch.
    np.testing.assert_array_equal(solver._impulses.numpy(), before)


def test_reset_isolates_global_slot(test, device, solve_mode="serial"):
    """Select local worlds and global entities independently through the final mask entry."""
    model = _build_two_worlds_with_global_body(device)
    solver = SolverSteel(model, update_mass_matrix_interval=100)
    state, output = model.state(), model.state()
    control = model.control()
    solver.step(state, output, control, None, 0.01)

    # The status has the mask's layout, so every entry is cleared only by its own mask entry.
    cases = (
        ([False, False, True], [0, 0, 1], [True, True, False]),
        ([True, False, False], [1, 0, 0], [False, True, True]),
        ([False, True, False], [0, 1, 0], [True, False, True]),
        (None, [1, 1, 1], [False, False, False]),
    )
    for mask, expected_refresh, expected_overflow in cases:
        with test.subTest(mask=mask):
            solver.constraint_overflow.fill_(True)
            solver.reset(state, None if mask is None else _mask(mask, device))
            np.testing.assert_array_equal(solver.constraint_overflow.numpy(), expected_overflow)
            solver.step(state, output, control, None, 0.01)
            np.testing.assert_array_equal(solver._mass_update_mask.numpy(), expected_refresh)
            # The request is consumed by the first step after the reset.
            solver.step(state, output, control, None, 0.01)
            np.testing.assert_array_equal(solver._mass_update_mask.numpy(), [0, 0, 0])


class TestSteelReset(unittest.TestCase):
    pass


for _name, _func in (
    ("test_reset_validates_mask_length", test_reset_validates_mask_length),
    ("test_reset_isolates_global_slot", test_reset_isolates_global_slot),
):
    add_function_test(TestSteelReset, _name, _func, devices=get_test_devices())


PLATFORM_TOP = 0.5


BOX_HALF = 0.1


def _stack_on_platform(device, num_worlds=2):
    """Two free boxes stacked on a position-driven platform slider, without a ground plane.

    The lower box couples the platform's dense rows to the box-box free-body rows, so the
    stack only rests if the two row families see each other's impulses.
    """
    world = newton.ModelBuilder()
    world.default_shape_cfg.mu = 0.5
    platform = world.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, PLATFORM_TOP - 0.05), wp.quat_identity()))
    world.add_shape_box(platform, hx=0.4, hy=0.4, hz=0.05)
    slider = world.add_joint_prismatic(
        -1,
        platform,
        axis=newton.Axis.Z,
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, PLATFORM_TOP - 0.05), wp.quat_identity()),
        target_ke=5.0e4,
        target_kd=5.0e2,
    )
    world.add_articulation([slider])
    for level in range(2):
        z = PLATFORM_TOP + BOX_HALF * (2 * level + 1)
        body = world.add_body(xform=wp.transform(wp.vec3(0.02 * level, 0.0, z), wp.quat_identity()))
        world.add_shape_box(body, hx=BOX_HALF, hy=BOX_HALF, hz=BOX_HALF)
    builder = newton.ModelBuilder()
    builder.replicate(world, num_worlds, spacing=(2.0, 0.0, 0.0))
    return builder.finalize(device=device)


def _run_stack(model, solver, steps):
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    for _ in range(steps):
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, DT)
        state_0, state_1 = state_1, state_0
    return state_0


def test_mixed_world_stack_rests(test, device):
    """Rest a box stack on an articulated platform: dense and free-body rows exchange impulses every sweep."""
    model = _stack_on_platform(device)
    solver = SolverSteel(model, iterations=16)
    state = _run_stack(model, solver, 240)
    solver.check_constraint_capacity()
    test.assertGreater(int(solver._constraint_count.numpy()[0]), 0)
    test.assertGreater(int(solver._mf_constraint_count.numpy()[0]), 0)
    # The drive spring sags under the load; the boxes rest on the platform and on each other.
    body_q = state.body_q.numpy().reshape(model.world_count, 3, 7)
    platform_top = body_q[:, 0, 2] + 0.05
    for level in range(2):
        expected = platform_top + BOX_HALF * (2 * level + 1)
        np.testing.assert_allclose(body_q[:, level + 1, 2], expected, atol=2.0e-3, err_msg=f"box {level}")
    test.assertLess(float(np.abs(state.body_qd.numpy()).max()), 2.0e-2)


def test_captured_mixed_step_matches_eager(test, device):
    """Replay a captured collide and step on a mixed scene like eager stepping."""
    trajectories = []
    for capture in (False, True):
        model = _stack_on_platform(device)
        solver = SolverSteel(model)
        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()
        state_0, state_1 = model.state(), model.state()
        control = model.control()

        def substep(
            solver=solver, pipeline=pipeline, contacts=contacts, state_0=state_0, state_1=state_1, control=control
        ):
            pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, DT)
            for name in ("joint_q", "joint_qd", "body_q", "body_qd"):
                wp.copy(getattr(state_0, name), getattr(state_1, name))

        substep()
        if capture:
            with wp.ScopedCapture(device=device) as graph:
                substep()
            for _ in range(59):
                wp.capture_launch(graph.graph)
        else:
            for _ in range(59):
                substep()
        trajectories.append(state_0.body_q.numpy())
    # The right-hand side accumulates the contributions of several articulations with atomics,
    # so two runs agree only to accumulated round-off (about 1e-5 here).
    np.testing.assert_allclose(trajectories[1][:, :3], trajectories[0][:, :3], rtol=0.0, atol=1.0e-4)
    np.testing.assert_allclose(trajectories[1][:, 3:], trajectories[0][:, 3:], rtol=0.0, atol=5.0e-4)


class TestSteelMixedWorld(unittest.TestCase):
    pass


for _name, _func, _devices in (
    ("test_mixed_world_stack_rests", test_mixed_world_stack_rests, get_test_devices()),
    ("test_captured_mixed_step_matches_eager", test_captured_mixed_step_matches_eager, get_cuda_test_devices()),
):
    add_function_test(TestSteelMixedWorld, _name, _func, devices=_devices)


def _rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate ``v`` by the xyzw quaternion ``q``."""
    u, w = q[:3], q[3]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def _closure_frames(model, joint):
    """Return a loop-closing joint's parent, child, anchor transforms and hinge axis, read once from the model."""
    parent, child = int(model.joint_parent.numpy()[joint]), int(model.joint_child.numpy()[joint])
    x_p = model.joint_X_p.numpy()[joint].astype(np.float64)
    x_c = model.joint_X_c.numpy()[joint].astype(np.float64)
    axis = np.array([1.0, 0.0, 0.0])
    if int(model.joint_type.numpy()[joint]) == int(newton.JointType.REVOLUTE):
        axis = model.joint_axis.numpy()[int(model.joint_qd_start.numpy()[joint])].astype(np.float64)
    return parent, child, x_p, x_c, axis


def _closure_metrics(frames, body_q) -> tuple[float, float]:
    """Return a loop-closing joint's anchor gap [m] and hinge-axis misalignment [deg] for host body poses."""
    parent, child, x_p, x_c, axis = frames
    a_p, p_a = _rotate(x_p[3:], axis), x_p[:3]
    if parent >= 0:
        a_p = _rotate(body_q[parent, 3:], a_p)
        p_a = body_q[parent, :3] + _rotate(body_q[parent, 3:], x_p[:3])
    a_c = _rotate(body_q[child, 3:], _rotate(x_c[3:], axis))
    p_b = body_q[child, :3] + _rotate(body_q[child, 3:], x_c[:3])
    misalignment = np.degrees(np.arccos(np.clip(np.dot(a_p, a_c), -1.0, 1.0)))
    return float(np.linalg.norm(p_a - p_b)), float(misalignment)


def _build_world_hinged_swing(test, closure, start_angle=0.6):
    """Hang a body from the world by a hinge about x, with its center of mass offset along the axis.

    ``closure`` is ``"revolute"`` or ``"ball"`` for a loop joint beside a free joint, or ``"tree"``
    for the same hinge as an articulation joint. Gravity twists the body about the hinge's
    perpendicular, which only a REVOLUTE closure's hinge rows resist.
    """
    b = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    start = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), start_angle)
    body = b.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), start),
        mass=1.0,
        com=wp.vec3(0.15, 0.0, -0.3),
        inertia=wp.mat33(0.02, 0.0, 0.0, 0.0, 0.02, 0.0, 0.0, 0.0, 0.01),
    )
    x_p = wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity())
    x_c = wp.transform_identity()
    if closure == "tree":
        joint = b.add_joint_revolute(
            parent=-1, child=body, axis=wp.vec3(1.0, 0.0, 0.0), parent_xform=x_p, child_xform=x_c
        )
        b.joint_q[-1] = start_angle
        b.add_articulation([joint])
        return b, joint
    b.add_articulation([b.add_joint_free(child=body)])
    if closure == "revolute":
        add_loop_joint = functools.partial(
            b.add_joint_revolute, parent=-1, child=body, axis=wp.vec3(1.0, 0.0, 0.0), parent_xform=x_p, child_xform=x_c
        )
    else:
        add_loop_joint = functools.partial(b.add_joint_ball, parent=-1, child=body, parent_xform=x_p, child_xform=x_c)
    joint = _expect_one_warning(
        test, newton.NewtonWarning, "another joint already connects these bodies", add_loop_joint
    )
    return b, joint


def _build_square_loop(closure):
    """Build four revolute links around a horizontal unit square (axes z, x, y, z), closed at the base.

    The loop is spatial, so a BALL cut frees a rotation that gravity excites; a REVOLUTE cut about x
    keeps the square rigid.
    """
    b = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    inertia = wp.mat33(0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.01)
    base = b.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()), mass=0.5, inertia=inertia)
    joints = [
        b.add_joint_fixed(parent=-1, child=base, parent_xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()))
    ]
    corners = np.array([(0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (1.0, 1.0, 1.0), (0.0, 1.0, 1.0)])
    centers = np.array([(0.5, 0.0, 1.0), (1.0, 0.5, 1.0), (0.5, 1.0, 1.0), (0.0, 0.5, 1.0)])
    axes = [(0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
    links, prev, prev_center = [], base, np.array((0.0, 0.0, 1.0))
    for corner, center, axis in zip(corners, centers, axes, strict=True):
        child = b.add_link(xform=wp.transform(wp.vec3(*center), wp.quat_identity()), mass=0.5, inertia=inertia)
        joints.append(
            b.add_joint_revolute(
                parent=prev,
                child=child,
                axis=wp.vec3(*axis),
                parent_xform=wp.transform(wp.vec3(*(corner - prev_center)), wp.quat_identity()),
                child_xform=wp.transform(wp.vec3(*(corner - center)), wp.quat_identity()),
            )
        )
        links.append(child)
        prev, prev_center = child, center
    b.add_articulation(joints)
    x_p = wp.transform_identity()
    x_c = wp.transform(wp.vec3(*(corners[0] - centers[3])), wp.quat_identity())
    if closure == "revolute":
        joint = b.add_joint_revolute(
            parent=base, child=links[3], axis=wp.vec3(1.0, 0.0, 0.0), parent_xform=x_p, child_xform=x_c
        )
    else:
        joint = b.add_joint_ball(parent=base, child=links[3], parent_xform=x_p, child_xform=x_c)
    return b, joint


def _run_closure(builder, joint, device, steps=500, **solver_options):
    """Step a model; return its worst closure gap [m], worst misalignment [deg], body poses per step and the solver."""
    model = builder.finalize(device=device)
    solver = SolverSteel(model, iterations=8, enable_joint_limits=True, **solver_options)
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    control = model.control()
    poses = []
    for _ in range(steps):
        solver.step(state_0, state_1, control, None, 1.0 / 500.0)
        state_0, state_1 = state_1, state_0
        poses.append(state_0.body_q.numpy().astype(np.float64))
    worst_gap, worst_misalignment = 0.0, 0.0
    if joint is not None:
        frames = _closure_frames(model, joint)
        for body_q in poses:
            gap, misalignment = _closure_metrics(frames, body_q)
            worst_gap, worst_misalignment = max(worst_gap, gap), max(worst_misalignment, misalignment)
    return worst_gap, worst_misalignment, np.array(poses), solver


def test_revolute_loop_world_hinge_holds_its_axis(test, device):
    """Swing a body hung from the world by a REVOLUTE loop joint like the same tree hinge; a BALL closure tumbles."""
    gap, misalignment, loop, _ = _run_closure(*_build_world_hinged_swing(test, "revolute"), device)
    test.assertLess(gap, 5.0e-4)
    test.assertLess(misalignment, 0.05)
    builder, _ = _build_world_hinged_swing(test, "tree")
    tree = _run_closure(builder, None, device)[2]
    loop, tree = loop[:, 0], tree[:, 0]
    swing = np.degrees(2.0 * np.arccos(np.clip(np.abs(tree[:, 6]), 0.0, 1.0)))
    test.assertGreater(swing.max() - swing.min(), 20.0, "the tree reference should swing")
    dots = np.clip(np.abs(np.sum(loop[:, 3:] * tree[:, 3:], axis=1)), 0.0, 1.0)
    test.assertLess(np.degrees(2.0 * np.arccos(dots)).max(), 1.0, "the loop hinge must swing like the tree hinge")
    test.assertLess(np.linalg.norm(loop[:, :3] - tree[:, :3], axis=1).max(), 2.0e-3)
    ball_misalignment = _run_closure(*_build_world_hinged_swing(test, "ball"), device)[1]
    test.assertGreater(ball_misalignment, 10.0, "a BALL closure should let the body tumble")


def test_revolute_loop_spatial_loop_stays_rigid(test, device):
    """Keep a spatial four-link loop closed by a REVOLUTE joint rigid under gravity; a BALL closure frees it."""
    gap, misalignment, _, _ = _run_closure(*_build_square_loop("revolute"), device)
    test.assertLess(gap, 5.0e-4)
    test.assertLess(misalignment, 0.05)
    test.assertGreater(_run_closure(*_build_square_loop("ball"), device)[1], 10.0)


def test_revolute_loop_pre_eliminates_five_rows(test, device):
    """Pre-eliminate every live row of a REVOLUTE closure.

    No hinge of the square moves the closure's anchor along y, so that point row is null: the default rows drop it and
    pre-eliminate the other four, both hinge rows included. World-axis rows keep a weak y row once the square sags and
    pre-eliminate all five.
    """
    for basis, live in (("default", 4), ("world", 5)):
        with test.subTest(basis=basis):
            kwargs = {} if basis == "default" else {"closure_row_basis": basis}
            gap, misalignment, _, solver = _run_closure(
                *_build_square_loop("revolute"), device, enable_bilateral_preelimination=True, **kwargs
            )
            test.assertTrue(solver._preelim_active)
            test.assertEqual(int(solver._preelim_nB.numpy()[0]), live)
            test.assertTrue(np.all(solver._connect_row_inv_norm.numpy()[0, 3:5] > 0.0), "both hinge rows are live")
            test.assertLess(gap, 1.0e-4)
            test.assertLess(misalignment, 0.01)


def _check_revolute_loop_axis_edit(test, device, captured):
    """Hold a loop hinge about x against a pull about y, then edit ``Model.joint_axis`` in place to y."""
    builder, joint = _build_world_hinged_swing(test, "revolute", start_angle=0.0)
    model = builder.finalize(device=device)
    solver = SolverSteel(model, iterations=8, enable_joint_limits=True)
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    control = model.control()
    start = state_0.body_q.numpy()[0, 3:].astype(np.float64)

    def step_pair():
        nonlocal state_0, state_1
        for _ in range(2):
            solver.step(state_0, state_1, control, None, 1.0 / 500.0)
            state_0, state_1 = state_1, state_0

    run = step_pair
    if captured:
        # Two steps per graph leave state_0 holding the newest state after every replay.
        step_pair()
        with wp.ScopedCapture(device=device) as capture:
            step_pair()

        def run():
            wp.capture_launch(capture.graph)

    def rotation_since_start():
        """Return the body's rotation vector [deg] relative to its start orientation."""
        x1, y1, z1, w1 = state_0.body_q.numpy()[0, 3:].astype(np.float64)
        x0, y0, z0, w0 = -start[0], -start[1], -start[2], start[3]
        rel = np.array(
            [
                w1 * x0 + x1 * w0 + y1 * z0 - z1 * y0,
                w1 * y0 - x1 * z0 + y1 * w0 + z1 * x0,
                w1 * z0 + x1 * y0 - y1 * x0 + z1 * w0,
                w1 * w0 - x1 * x0 - y1 * y0 - z1 * z0,
            ]
        )
        if rel[3] < 0.0:
            rel = -rel
        sin_half = np.linalg.norm(rel[:3])
        if sin_half == 0.0:
            return np.zeros(3)
        return np.degrees(rel[:3] / sin_half * 2.0 * np.arctan2(sin_half, rel[3]))

    # The center of mass is offset along x below the pivot, so gravity pulls about y.
    for _ in range(100):
        run()
    test.assertLess(np.linalg.norm(rotation_since_start()), 0.05, "a hinge about x must hold against a pull about y")
    axis = model.joint_axis.numpy()
    axis[int(model.joint_qd_start.numpy()[joint])] = (0.0, 1.0, 0.0)
    model.joint_axis.assign(axis)
    if not captured:
        solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
    for _ in range(100):
        run()
    rotation = rotation_since_start()
    test.assertGreater(abs(rotation[1]), 5.0, "after the edit the body must swing about y")
    test.assertLess(np.hypot(rotation[0], rotation[2]), 0.05, "and only about y")
    gap, misalignment = _closure_metrics(_closure_frames(model, joint), state_0.body_q.numpy().astype(np.float64))
    test.assertLess(gap, 5.0e-4)
    test.assertLess(misalignment, 0.05)


def test_revolute_loop_axis_edit_applies_at_runtime(test, device):
    """Re-aim a loop hinge by editing ``Model.joint_axis`` and notifying ``JOINT_PROPERTIES``."""
    _check_revolute_loop_axis_edit(test, device, captured=False)


def test_revolute_loop_axis_edit_applies_between_replays(test, device):
    """Re-aim a loop hinge by editing ``Model.joint_axis`` in place between replays of one captured graph."""
    _check_revolute_loop_axis_edit(test, device, captured=True)


def test_revolute_loop_overflow_drops_all_five_rows(test, device):
    """Keep a REVOLUTE closure whole when its five rows fit, and drop it whole when one row is missing."""
    model = _build_world_hinged_swing(test, "revolute")[0].finalize(device=device)

    def row_count(capacity):
        solver = SolverSteel(
            model, solve_mode="serial", articulation_constraint_max=capacity, warn_constraint_overflow=False
        )
        state_0, state_1 = model.state(), model.state()
        solver.step(state_0, state_1, model.control(), None, 1.0 / 500.0)
        slot = int(solver._connect_slot.numpy()[0])
        return int(solver._constraint_count.numpy()[0]), slot, bool(solver.constraint_overflow.numpy()[0])

    rows, slot, overflow = row_count(32)
    test.assertGreaterEqual(rows, 5)
    test.assertGreaterEqual(slot, 0)
    test.assertFalse(overflow)
    test.assertEqual(row_count(rows), (rows, slot, False))
    test.assertEqual(row_count(rows - 1), (rows - 5, -1, True))


def test_revolute_loop_warns_about_ignored_limits_and_drives(test, device):
    """Warn at construction about limits, drive gains, damping, armature or a zero axis on a loop-closing REVOLUTE joint."""
    for lower, upper in ((-0.5, 0.5), (-2.0 * MAXVAL, MAXVAL)):
        builder, joint = _build_world_hinged_swing(test, "revolute")
        dof = builder.joint_qd_start[joint]
        builder.joint_limit_lower[dof], builder.joint_limit_upper[dof] = lower, upper
        with test.assertWarnsRegex(newton.NewtonWarning, "loop-closing REVOLUTE joint .* limits"):
            SolverSteel(builder.finalize(device=device))
    builder, joint = _build_world_hinged_swing(test, "revolute")
    builder.joint_target_ke[builder.joint_qd_start[joint]] = 10.0
    with test.assertWarnsRegex(newton.NewtonWarning, "loop-closing REVOLUTE joint .* drive gains"):
        SolverSteel(builder.finalize(device=device))
    for name, attribute, value in (
        ("damping", "joint_damping", 100.0),
        ("spring stiffness", "joint_stiffness", 5.0),
        ("armature", "joint_armature", 0.1),
    ):
        builder, joint = _build_world_hinged_swing(test, "revolute")
        getattr(builder, attribute)[builder.joint_qd_start[joint]] = value
        with test.assertWarnsRegex(newton.NewtonWarning, f"loop-closing REVOLUTE joint .* {name}"):
            SolverSteel(builder.finalize(device=device))
    builder, joint = _build_world_hinged_swing(test, "revolute")
    builder.joint_axis[builder.joint_qd_start[joint]] = (0.0, 0.0, 0.0)
    with test.assertWarnsRegex(newton.NewtonWarning, "loop-closing REVOLUTE joint .* zero or non-finite axis"):
        SolverSteel(builder.finalize(device=device))
    with warnings.catch_warnings():
        warnings.simplefilter("error", newton.NewtonWarning)
        SolverSteel(_build_world_hinged_swing(test, "revolute")[0].finalize(device=device))


def test_revolute_loop_warns_about_edits_it_ignores(test, device):
    """Warn on an eager notification after an edit to a zero or NaN axis or to damping of a loop-closing REVOLUTE joint."""
    model = _build_world_hinged_swing(test, "revolute")[0].finalize(device=device)
    with warnings.catch_warnings():
        warnings.simplefilter("error", newton.NewtonWarning)
        solver = SolverSteel(model)
        solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES | newton.ModelFlags.JOINT_DOF_PROPERTIES)
    dof = int(model.joint_qd_start.numpy()[1])
    axis = model.joint_axis.numpy()
    for bad_axis in ((0.0, 0.0, 0.0), (np.nan, 0.0, 0.0)):
        axis[dof] = bad_axis
        model.joint_axis.assign(axis)
        with test.assertWarnsRegex(newton.NewtonWarning, "loop-closing REVOLUTE joint 1 has a zero or non-finite axis"):
            solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
    damping = model.joint_damping.numpy()
    damping[dof] = 100.0
    model.joint_damping.assign(damping)
    with test.assertWarnsRegex(newton.NewtonWarning, "loop-closing REVOLUTE joint 1 has damping"):
        solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)


def test_revolute_loop_dof_gets_no_drive_or_velocity_limit_rows(test, device):
    """Give a loop-closing REVOLUTE joint's DOF no drive or velocity-limit row; the steps match a run without them."""

    def run(gain=False, **solver_options):
        builder, joint = _build_square_loop("revolute")
        loop_dof = builder.joint_qd_start[joint]
        # Moving tree hinges and a loop DOF far over its velocity limit, which a per-articulation
        # velocity prescale would apply to the whole tree.
        for tree_joint in range(1, joint):
            builder.joint_qd[builder.joint_qd_start[tree_joint]] = 0.5
            # below the unset default, so the tree hinges keep their velocity-limit rows
            builder.joint_velocity_limit[builder.joint_qd_start[tree_joint]] = 10.0
        builder.joint_qd[loop_dof] = 2.0
        builder.joint_velocity_limit[loop_dof] = 0.1
        if gain:
            builder.joint_target_ke[loop_dof] = 50.0
            builder.joint_target_kd[loop_dof] = 1.0
            builder.joint_target_q[builder.joint_q_start[joint]] = 0.3
            context = test.assertWarnsRegex(newton.NewtonWarning, "loop-closing REVOLUTE joint .* drive gains")
        else:
            context = warnings.catch_warnings()
        with context:
            if not gain:
                warnings.simplefilter("error", newton.NewtonWarning)
            _, _, poses, solver = _run_closure(builder, joint, device, steps=100, solve_mode="serial", **solver_options)
        return poses, int(solver._constraint_count.numpy()[0])

    reference, reference_rows = run(drive_mode="rows")
    with test.subTest("drive rows"):
        poses, rows = run(gain=True, drive_mode="rows")
        test.assertEqual(rows, reference_rows)
        np.testing.assert_array_equal(poses, reference)
    with test.subTest("velocity-limit rows"):
        poses, rows = run(enable_joint_velocity_limits=True)
        # The four tree hinges take two rows each, the loop hinge none.
        test.assertEqual(rows, reference_rows + 8)
        np.testing.assert_array_equal(poses, reference)


def test_revolute_loop_realigns_to_the_nearer_axis_direction(test, device):
    """Realign a REVOLUTE closure that starts 179 degrees off along the short way to the hinge line."""
    b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = b.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
        mass=1.0,
        inertia=wp.mat33(0.02, 0.0, 0.0, 0.0, 0.02, 0.0, 0.0, 0.0, 0.01),
    )
    b.add_articulation([b.add_joint_free(child=body)])
    flipped = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), float(np.radians(179.0)))
    joint = _expect_one_warning(
        test,
        newton.NewtonWarning,
        "another joint already connects these bodies",
        functools.partial(
            b.add_joint_revolute,
            parent=-1,
            child=body,
            axis=wp.vec3(1.0, 0.0, 0.0),
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(), flipped),
        ),
    )
    _, _, poses, solver = _run_closure(b, joint, device, steps=200)
    frames = _closure_frames(solver.model, joint)
    line_error = [min(m, 180.0 - m) for m in (_closure_metrics(frames, body_q)[1] for body_q in poses)]
    test.assertLess(max(line_error), 1.01)
    test.assertLess(line_error[-1], 0.05)


def test_revolute_loop_from_fixed_root_matches_world_parent(test, device):
    """Step an open REVOLUTE closure to a fixed articulation root like the same closure to the world."""

    def run(parent):
        b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        root_xform = wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity())
        root = b.add_link(xform=root_xform)
        b.add_shape_box(root, hx=0.05, hy=0.05, hz=0.05)
        load = b.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.8), wp.quat_identity()))
        b.add_shape_box(load, hx=0.04, hy=0.04, hz=0.04)
        b.add_articulation(
            [
                b.add_joint_fixed(parent=-1, child=root, parent_xform=root_xform),
                b.add_joint_ball(
                    parent=root, child=load, child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.2), wp.quat_identity())
                ),
            ]
        )
        # The child anchor is the load's center of mass; the parent anchor is 5 cm away and out of the rod's reach.
        anchor = wp.vec3(0.03, 0.04, -0.2) if parent == root else wp.vec3(0.03, 0.04, 0.8)
        add_loop_joint = functools.partial(
            b.add_joint_revolute,
            parent=parent,
            child=load,
            axis=wp.vec3(0.0, 0.0, 1.0),
            parent_xform=wp.transform(anchor, wp.quat_identity()),
        )
        if parent == root:
            joint = _expect_one_warning(
                test, newton.NewtonWarning, "another joint already connects these bodies", add_loop_joint
            )
        else:
            joint = add_loop_joint()
        return _run_closure(b, joint, device, steps=50, solve_mode="serial")[2]

    # Both closures measure their gap from the articulation's reference point (the fixed root's joint_X_p).
    np.testing.assert_allclose(run(parent=0), run(parent=-1), atol=1.0e-6)


def _build_closure_ladder(device, offsets, units=4, world_closure=False, ground=False):
    """A hinged spine whose links each carry two two-link leaf chains, closed tip to tip by loop joints.

    Each unit's tips are closed to each other (REVOLUTE on even units, BALL on odd ones), and the left tips of
    neighbouring units by BALL closures. One fixed-base copy per entry of ``offsets`` [m]. The planar layout leaves
    several closure rows nearly degenerate (``|J|`` around ``1e-4`` before normalization). ``world_closure`` also
    pins the last unit's right tip to the world with a BALL closure, at an anchor that ``offsets`` move exactly. With
    ``ground``, every tip carries a sphere that collides with a ground plane 1 cm below the lowest tips' spheres.
    """
    template = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    tips = _add_closure_ladder(template, units, ground)
    if world_closure:
        # The right tip of the last unit rests at (-0.2, 0, 1.9 - 0.3 * (units - 1)); its anchor 0.2 m along x sits on
        # the spine axis, at a point float32 holds exactly after any of the test offsets.
        tip_z = 1.9 - 0.3 * (units - 1)
        template.add_joint_ball(
            -1,
            tips[-1][1],
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, round(tip_z * 64.0) / 64.0), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(0.2, 0.0, 0.0), wp.quat_identity()),
        )
    builder = newton.ModelBuilder()
    builder.replicate(template, len(offsets), xforms=[wp.transform(wp.vec3(*o), wp.quat_identity()) for o in offsets])
    if ground:
        # The lowest tips sit 0.1 m below the last spine link, 2.0 - 0.3 (units - 1) m up.
        cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, gap=0.01)
        cfg.collision_group = 1
        builder.add_ground_plane(height=2.0 - 0.3 * (units - 1) - 0.1 - 0.05 + 0.01, cfg=cfg)
    return builder.finalize(device=device)


def _add_closure_ladder(template, units, ground=False):
    """Add one closure ladder (see :func:`_build_closure_ladder`) to ``template``; return each unit's two tip bodies."""
    joints, tips, parent = [], [], -1
    for u in range(units):
        spine = template.add_link(mass=1.0 + 0.1 * u, inertia=wp.mat33(np.eye(3) * 0.01))
        offset = wp.vec3(0.0, 0.0, 2.0) if u == 0 else wp.vec3(0.0, 0.0, -0.3)
        joints.append(
            template.add_joint_revolute(
                parent,
                spine,
                axis=wp.vec3(1.0, 0.0, 0.0),
                parent_xform=wp.transform(offset, wp.quat_identity()),
                target_ke=20.0,
                target_kd=1.0,
                armature=0.002,
            )
        )
        pair = []
        for side in (1.0, -1.0):
            prev = spine
            for i in range(2):
                link = template.add_link(mass=0.3 + 0.05 * i, inertia=wp.mat33(np.eye(3) * 0.003))
                joints.append(
                    template.add_joint_revolute(
                        prev,
                        link,
                        axis=wp.vec3(0.0, 1.0, 0.0) if i else wp.vec3(0.0, 0.0, 1.0),
                        parent_xform=wp.transform(wp.vec3(0.1 * side, 0.0, -0.05), wp.quat_identity()),
                        target_ke=5.0,
                        target_kd=0.2,
                        armature=0.001,
                    )
                )
                prev = link
            if ground:
                cfg = newton.ModelBuilder.ShapeConfig(density=0.0, mu=0.5, gap=0.01)
                cfg.collision_group = -1  # the tips collide with the ground only
                # Off the hinge axes: a sphere straight below the hinges could not move vertically (zero normal row).
                template.add_shape_sphere(
                    prev, xform=wp.transform(wp.vec3(0.05, 0.05, 0.0), wp.quat_identity()), radius=0.05, cfg=cfg
                )
            pair.append(prev)
        tips.append(pair)
        parent = spine
    template.add_articulation(joints)
    # Anchors that coincide in the rest pose: the tips sit 0.2 m either side of 0.1 m below their spine link.
    xa = wp.transform(wp.vec3(-0.2, 0.0, 0.0), wp.quat_identity())
    xb = wp.transform(wp.vec3(0.2, 0.0, 0.0), wp.quat_identity())
    xn = wp.transform(wp.vec3(-0.2, 0.0, 0.3), wp.quat_identity())
    for u, (left, right) in enumerate(tips):
        if u % 2:
            template.add_joint_ball(left, right, parent_xform=xa, child_xform=xb)
        else:
            template.add_joint_revolute(left, right, axis=wp.vec3(1.0, 0.0, 0.0), parent_xform=xa, child_xform=xb)
        if u + 1 < units:
            template.add_joint_ball(left, tips[u + 1][0], parent_xform=xa, child_xform=xn)
    return tips


def _float64_closure_gaps(model, joint_q):
    """Every loop joint's anchor gap [m] from float64 forward kinematics of revolute trees."""

    def tf(x):
        m = np.eye(4)
        m[:3, :3] = np.asarray(wp.quat_to_matrix(wp.quat(*x[3:])), dtype=np.float64).reshape(3, 3)
        m[:3, 3] = x[:3]
        return m

    def rot(axis, angle):
        a = axis / np.linalg.norm(axis)
        k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
        m = np.eye(4)
        m[:3, :3] = np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * k @ k
        return m

    X_p = model.joint_X_p.numpy().astype(np.float64)
    X_c = model.joint_X_c.numpy().astype(np.float64)
    parent, child = model.joint_parent.numpy(), model.joint_child.numpy()
    art, jtype = model.joint_articulation.numpy(), model.joint_type.numpy()
    q_start, qd_start, axis = model.joint_q_start.numpy(), model.joint_qd_start.numpy(), model.joint_axis.numpy()
    q = np.asarray(joint_q, dtype=np.float64)
    body = {}
    for j in range(model.joint_count):
        if art[j] < 0:
            continue
        assert jtype[j] == newton.JointType.REVOLUTE
        X_wp = body[parent[j]] if parent[j] >= 0 else np.eye(4)
        jt = rot(axis[qd_start[j]].astype(np.float64), q[q_start[j]])
        body[child[j]] = X_wp @ tf(X_p[j]) @ jt @ np.linalg.inv(tf(X_c[j]))
    gaps = []
    body[-1] = np.eye(4)
    for j in range(model.joint_count):
        if art[j] < 0:
            a = (body[parent[j]] @ tf(X_p[j]))[:3, 3]
            b = (body[child[j]] @ tf(X_c[j]))[:3, 3]
            gaps.append(np.linalg.norm(a - b))
    return np.array(gaps)


def test_closure_rows_are_translation_invariant(test, device, overrides=None, iterations=8):
    """The closure ladder steps alike at the origin and 256 m away: closure gaps, row gaps and velocities.

    World 1 is world 0 translated, and every step both start from world 0's state. The rows take the closure gap and
    lever arms from root-relative body poses. From world poses, world 1's gaps carried about 1e-5 m of float32 rounding,
    which the ladder's nearly degenerate (normalized) rows amplified: normalized gaps then differed by up to 0.14,
    velocities by several times their size and closure gaps by about 0.15 mm. ``overrides`` selects another closure
    solve (the sparse direct solve builds its own rows).
    """
    model = _build_closure_ladder(device, offsets=[(0.0, 0.0, 0.0), (256.0, 256.0, 0.0)])
    with kernel_overrides(overrides or {}):
        solver = SolverSteel(
            model, iterations=iterations, update_mass_matrix_interval=1, deterministic=wp.DeterministicMode.RUN_TO_RUN
        )
    state, out = model.state(), model.state()
    n_coords, n_dofs = model.joint_coord_count // 2, model.joint_dof_count // 2
    qd = np.random.default_rng(3).uniform(-0.5, 0.5, n_dofs).astype(np.float32)
    state.joint_qd.assign(np.concatenate([qd, qd]))
    control = model.control()
    for _ in range(6):
        q, v = state.joint_q.numpy(), state.joint_qd.numpy()
        q[n_coords:], v[n_dofs:] = (
            q[:n_coords],
            v[:n_dofs],
        )  # fixed-base trees: the joint coordinates do not see the translation
        state.joint_q.assign(q)
        state.joint_qd.assign(v)
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        solver.step(state, out, control, None, 1.0 / 120.0)
        rows = int(solver._constraint_count.numpy()[0])
        closure = solver._row_type.numpy()[0, :rows] == PGS_CONSTRAINT_TYPE_CONNECT
        phi = solver._phi.numpy()[:, :rows]
        np.testing.assert_allclose(phi[1][closure], phi[0][closure], rtol=0.0, atol=2.0e-3)
        qd_out = out.joint_qd.numpy()
        np.testing.assert_allclose(
            qd_out[n_dofs:], qd_out[:n_dofs], rtol=0.0, atol=2.0e-2 * np.abs(qd_out[:n_dofs]).max()
        )
        gaps = _float64_closure_gaps(model, out.joint_q.numpy()).reshape(2, -1)
        np.testing.assert_allclose(gaps[1], gaps[0], rtol=0.0, atol=1.0e-6)
        state.assign(out)


def test_world_parent_closure_rows_are_translation_invariant(test, device, overrides=None, iterations=8):
    """A closure to the world steps alike at the origin and far from it.

    The ladder's last tip is pinned to a world anchor that the world offset moves exactly. Its rows measure the gap
    and lever arms from the articulation's reference point, the fixed root's ``joint_X_p``, so the world anchor and
    the tip both lose the offset before any rounding. From world poses, the tip's position 256 m out carried up to
    3e-5 m of float32 rounding (one ulp of 256 m) into the closure gap, several times the gap the closure holds.
    ``overrides`` selects another closure solve (the sparse direct solve builds its own rows).
    """
    offset = (256.0, 256.0, 0.0)
    model = _build_closure_ladder(device, offsets=[(0.0, 0.0, 0.0), offset], world_closure=True)
    with kernel_overrides(overrides or {}):
        solver = SolverSteel(
            model, iterations=iterations, update_mass_matrix_interval=1, deterministic=wp.DeterministicMode.RUN_TO_RUN
        )
    state, out = model.state(), model.state()
    n_coords, n_dofs = model.joint_coord_count // 2, model.joint_dof_count // 2
    qd = np.random.default_rng(5).uniform(-0.5, 0.5, n_dofs).astype(np.float32)
    state.joint_qd.assign(np.concatenate([qd, qd]))
    control = model.control()
    world_closures = np.flatnonzero(solver._connect_body_p_np < 0)
    test.assertEqual(len(world_closures), 2)
    largest_gap = 0.0
    for _ in range(6):
        q, v = state.joint_q.numpy(), state.joint_qd.numpy()
        q[n_coords:], v[n_dofs:] = q[:n_coords], v[:n_dofs]
        state.joint_q.assign(q)
        state.joint_qd.assign(v)
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        solver.step(state, out, control, None, 1.0 / 120.0)
        slots = solver._connect_slot.numpy()[world_closures]
        inv_norm = solver._connect_row_inv_norm.numpy()[world_closures, :3]
        phi = solver._phi.numpy()
        # The rows store the gap divided by |J|; |J| itself carries the world position's rounding, so compare the gap.
        # An inert row stores phi = inv_norm = 0; it must be inert in both copies, and only active rows are compared.
        active = inv_norm[0] > 0.0
        np.testing.assert_array_equal(inv_norm[1] > 0.0, active)
        gap = [phi[w, slots[w] : slots[w] + 3][active] / inv_norm[w][active] for w in range(2)]
        largest_gap = max(largest_gap, float(np.abs(gap[0]).max()))
        np.testing.assert_allclose(gap[1], gap[0], rtol=0.0, atol=1.0e-6)
        qd_out = out.joint_qd.numpy()
        np.testing.assert_allclose(
            qd_out[n_dofs:], qd_out[:n_dofs], rtol=0.0, atol=2.0e-2 * np.abs(qd_out[:n_dofs]).max()
        )
        gaps = _float64_closure_gaps(model, out.joint_q.numpy()).reshape(2, -1)
        np.testing.assert_allclose(gaps[1], gaps[0], rtol=0.0, atol=1.0e-6)
        state.assign(out)
    test.assertGreater(largest_gap, 1.0e-6)  # the closure opened, so the rows compared real gaps


def test_second_free_root_preserves_closure_gap(test, device):
    """Keep coincident anchors together when a secondary root's joint translation cancels its frame offset."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))

    def at(x):
        return wp.transform(wp.vec3(x, 0.0, 0.0), wp.quat_identity())

    a, b = (builder.add_link(xform=at(x), mass=1.0, inertia=wp.mat33(np.eye(3))) for x in (8.03125, 8.0))
    builder.add_articulation([builder.add_joint_free(a), builder.add_joint_free(b, parent_xform=at(2.0**20))])
    builder.add_joint_ball(a, b, parent_xform=at(-0.03125))
    model = builder.finalize(device=device)
    state, out = model.state(), model.state()
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    solver = SolverSteel(model, substeps=1)
    solver.step(state, out, model.control(), None, 1.0 / 120.0)
    np.testing.assert_array_equal(out.joint_qd.numpy(), 0.0)


def test_second_root_closure_rows_are_translation_invariant(test, device, overrides=None, iterations=8):
    """A closure between the subtrees of two world roots of one articulation steps alike far from the origin.

    The articulation has two hinged roots, each carrying one link, and a BALL closure joins the two links. The second
    root's subtree is measured from the articulation's reference point through its exact ``joint_X_p``, as the first
    is, so the far copy's closure rows match the near copy's to rounding of the small offsets. Measured from the first
    root body's FK position instead, which rounds the 256 m offset, the far copy's closure gap was off by up to 8e-6 m
    within the six steps. ``overrides`` selects another closure solve.
    """
    template = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    joints, tips = [], []
    for side, tip_axis in ((-1.0, wp.vec3(0.0, 1.0, 0.0)), (1.0, wp.vec3(0.0, 0.0, 1.0))):
        # Each root link's origin sits 0.3 m below its hinge, so its FK position rounds the world offset. The hinges
        # sit where float32 holds the offset copy exactly, so the far copy is an exact translation.
        root = template.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.01))
        joints.append(
            template.add_joint_revolute(
                -1,
                root,
                axis=wp.vec3(1.0, 0.0, 0.0),
                parent_xform=wp.transform(wp.vec3(0.0, 0.25 * side, 2.0), wp.quat_identity()),
                child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.3), wp.quat_identity()),
                target_ke=20.0,
                target_kd=1.0,
                armature=0.002,
            )
        )
        tip = template.add_link(mass=0.3, inertia=wp.mat33(np.eye(3) * 0.003))
        joints.append(
            template.add_joint_revolute(
                root,
                tip,
                axis=tip_axis,
                parent_xform=wp.transform(wp.vec3(0.0, 0.0, -0.3), wp.quat_identity()),
                target_ke=5.0,
                target_kd=0.2,
                armature=0.001,
            )
        )
        tips.append(tip)
    template.add_articulation(joints)
    # Both anchors sit at (0, 0, 1.3) in the rest pose.
    template.add_joint_ball(
        tips[0],
        tips[1],
        parent_xform=wp.transform(wp.vec3(0.0, 0.25, -0.1), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, -0.25, -0.1), wp.quat_identity()),
    )
    builder = newton.ModelBuilder()
    offsets = [(0.0, 0.0, 0.0), (256.0, 256.0, 0.0)]
    builder.replicate(template, len(offsets), xforms=[wp.transform(wp.vec3(*o), wp.quat_identity()) for o in offsets])
    model = builder.finalize(device=device)
    test.assertEqual(int(model.joint_parent.numpy()[2]), -1)  # the second root joint
    test.assertEqual(int(model.joint_articulation.numpy()[2]), int(model.joint_articulation.numpy()[0]))

    with kernel_overrides(overrides or {}):
        solver = SolverSteel(model, iterations=iterations, update_mass_matrix_interval=1)
    state, out = model.state(), model.state()
    n_coords, n_dofs = model.joint_coord_count // 2, model.joint_dof_count // 2
    qd = np.random.default_rng(7).uniform(-2.0, 2.0, n_dofs).astype(np.float32)
    state.joint_qd.assign(np.concatenate([qd, qd]))
    control = model.control()
    largest_gap = 0.0
    for _ in range(6):
        q, v = state.joint_q.numpy(), state.joint_qd.numpy()
        q[n_coords:], v[n_dofs:] = q[:n_coords], v[:n_dofs]
        state.joint_q.assign(q)
        state.joint_qd.assign(v)
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        solver.step(state, out, control, None, 1.0 / 120.0)
        slots = solver._connect_slot.numpy()
        inv_norm = solver._connect_row_inv_norm.numpy()[:, :3]
        phi = solver._phi.numpy()
        active = inv_norm[0] > 0.0
        np.testing.assert_array_equal(inv_norm[1] > 0.0, active)
        gap = [phi[w, slots[w] : slots[w] + 3][active] / inv_norm[w][active] for w in range(2)]
        largest_gap = max(largest_gap, float(np.abs(gap[0]).max()))
        np.testing.assert_allclose(gap[1], gap[0], rtol=0.0, atol=2.0e-7)
        qd_out = out.joint_qd.numpy()
        np.testing.assert_allclose(
            qd_out[n_dofs:], qd_out[:n_dofs], rtol=0.0, atol=2.0e-2 * np.abs(qd_out[:n_dofs]).max()
        )
        gaps = _float64_closure_gaps(model, out.joint_q.numpy()).reshape(2, -1)
        np.testing.assert_allclose(gaps[1], gaps[0], rtol=0.0, atol=1.0e-6)
        state.assign(out)
    test.assertGreater(largest_gap, 1.0e-6)  # the closure opened, so the rows compared real gaps


def test_closure_rows_do_not_depend_on_the_launch_shape(test, device):
    """Two closure ladders of different sizes step bitwise alike with every serial launch block size.

    The connect rows are built by one thread per row, and the serial kernels (forward kinematics, loop Cholesky and
    triangular solves, row builders) size their blocks from the thread and SM counts. A thread's arithmetic does not
    depend on either, so BALL, REVOLUTE and FIXED closures in two articulation size groups give the same trajectory for
    every block size.
    """
    template = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    _add_closure_ladder(template, units=3)
    tips = _add_closure_ladder(template, units=2)
    # A weld between the small ladder's two unit tips, whose anchors coincide in the rest pose.
    template.add_joint_fixed(
        tips[0][1],
        tips[1][1],
        parent_xform=wp.transform(wp.vec3(0.2, 0.0, 0.3), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.2, 0.0, 0.0), wp.quat_identity()),
    )
    builder = newton.ModelBuilder()
    builder.replicate(template, 3, spacing=(1.0, 0.0, 0.0))
    model = builder.finalize(device=device)

    def run(block_dim):
        with kernel_overrides({} if block_dim is None else {"serial_kernel_block_dim": block_dim}):
            solver = SolverSteel(
                model,
                iterations=8,
                update_mass_matrix_interval=1,
                articulation_constraint_max=64,
                deterministic=wp.DeterministicMode.RUN_TO_RUN,
            )
        test.assertEqual(sorted(solver._connect_rows.numpy().tolist()).count(6), 3)
        test.assertEqual(len(solver._connect_sizes), 2)
        state, out = model.state(), model.state()
        state.joint_qd.assign(np.random.default_rng(5).uniform(-0.5, 0.5, model.joint_dof_count).astype(np.float32))
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        control = model.control()
        for step in range(6):
            solver.step(state, out, control, None, 1.0 / 120.0)
            state, out = out, state
            if step == 0:
                # Every closure of both size groups, the welds' six rows included, wrote its rows. A correctly built
                # row may be inert, so check the row types rather than the Jacobians.
                slots, worlds = solver._connect_slot.numpy(), solver._connect_world.numpy()
                row_type = solver._row_type.numpy()
                for k, rows in enumerate(solver._connect_rows.numpy()):
                    test.assertGreaterEqual(slots[k], 0)
                    np.testing.assert_array_equal(
                        row_type[worlds[k], slots[k] : slots[k] + rows], PGS_CONSTRAINT_TYPE_CONNECT
                    )
        return state.joint_q.numpy(), state.joint_qd.numpy()

    reference = run(None)
    test.assertTrue(np.all(np.isfinite(reference[1])))
    for block_dim in (8, 64, 256):
        with test.subTest(block_dim=block_dim):
            q, qd = run(block_dim)
            np.testing.assert_array_equal(q, reference[0])
            np.testing.assert_array_equal(qd, reference[1])


def _first_step_closure_gaps(model, joint_q=None):
    """Step once; return each closure's three point-row gaps [m] (zero for an inert row) and their ``inv_norm``.

    A closure whose largest normalized error exceeds ``CONNECT_PHI_MAX`` returns its saturated gaps.
    """
    return _first_step_closure_rows(model, joint_q)[:2]


def _first_step_closure_rows(model, joint_q=None, overrides=None):
    """Step once; return :func:`_first_step_closure_gaps` and each closure's three normalized point rows of ``J``.

    ``overrides`` selects another closure solve; the sparse direct solve keeps its rows on their supports, so it
    returns that whole buffer, which has the same layout for the same topology.
    """
    with kernel_overrides(overrides or {}):
        solver = SolverSteel(model, iterations=1)
    state, out = model.state(), model.state()
    if joint_q is not None:
        state.joint_q.assign(np.asarray(joint_q, dtype=np.float32))
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    solver.step(state, out, model.control(), None, 1.0 / 240.0)
    slots, worlds = solver._connect_slot.numpy(), solver._connect_world.numpy()
    inv_norm = solver._connect_row_inv_norm.numpy()[:, :3]
    phi = np.stack([solver._phi.numpy()[worlds[k], slots[k] : slots[k] + 3] for k in range(len(slots))])
    gaps = np.divide(phi, inv_norm, out=np.zeros_like(phi), where=inv_norm > 0.0)
    if solver._closure_ds_active:
        return gaps, inv_norm, solver._closure_direct_sparse.Jw.numpy()
    group_idx = solver._art_group_idx.numpy()
    rows = []
    for k, art in enumerate(solver._connect_art.numpy()):
        size = next(size for size, arts in solver._group_to_art.items() if art in arts.numpy())
        rows.append(solver._J_by_size[size].numpy()[group_idx[art], slots[k] : slots[k] + 3, :size])
    return gaps, inv_norm, np.stack(rows)


def test_closure_rows_keep_sub_ulp_offsets_far_from_the_origin(test, device, overrides=None):
    """Closure rows keep offsets below float32 spacing at the articulation's world position.

    Each mechanism is built at the origin and far out, where its small offset is below the float32 spacing of the
    world position, and its closure anchors coincide, so every row must report zero gap, and a row that cannot move
    the anchors must be inert, in both placements:

    - a PRISMATIC root to the world translated by ``q = 1e-5`` m at x = 256 m: the root's reference point rounds
      ``256 + q``, which the rows must keep;
    - two root hinges under a link without a joint at x = 4096 m, the second 0.2 mm along x: composing that offset
      with the link's world position rounds it away;
    - a hinge 0.2 mm from a fixed root at x = 4096 m with the closure's child anchor on its axis: the hinge's motion
      subspace sits at the rounded world position, so the rows take its pivot from the relative poses;
    - a FREE child 2**-13 m from a fixed root at x = 4096 m, closed at its COM: its rotation columns must turn the
      anchor about the COM from the relative poses, so the rows match the origin placement;
    - a kinematic parent of another articulation, both roots PRISMATIC at x = 4096 m translated by 2**-13 m: the
      parent's anchor takes its own articulation's relative pose.

    Every mechanism's point rows must also match between the two placements. ``overrides`` selects the sparse direct
    solve, which builds its own rows and takes one articulation per world, so it skips the kinematic parent of another
    articulation.
    """
    inertia = wp.mat33(np.eye(3) * 0.01)

    def prismatic_root(x):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        root = builder.add_link(mass=1.0, inertia=inertia)
        link = builder.add_link(mass=1.0, inertia=inertia)
        joints = [
            builder.add_joint_prismatic(
                -1, root, axis=(1.0, 0.0, 0.0), parent_xform=wp.transform((x, 0.0, 0.0), wp.quat_identity())
            ),
            builder.add_joint_fixed(root, link),
        ]
        builder.add_articulation(joints)
        builder.add_joint_ball(
            -1,
            link,
            parent_xform=wp.transform((x, 0.0, 0.0), wp.quat_identity()),
            child_xform=wp.transform((-1.0e-5, 0.0, 0.0), wp.quat_identity()),
        )
        return builder.finalize(device=device), [1.0e-5]

    def roots_under_a_jointless_link(x):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        carrier = builder.add_link(mass=0.0, xform=wp.transform((x, 0.0, 0.0), wp.quat_identity()))
        joints, links = [], []
        for offset in (0.0, 2.0e-4):
            links.append(builder.add_link(mass=1.0, inertia=inertia))
            joints.append(
                builder.add_joint_revolute(
                    carrier,
                    links[-1],
                    axis=(0.0, 1.0, 0.0),
                    parent_xform=wp.transform((offset, 0.0, 0.0), wp.quat_identity()),
                )
            )
        builder.add_articulation(joints)
        builder.add_joint_ball(
            links[0],
            links[1],
            parent_xform=wp.transform((2.0e-4, 0.0, 0.1), wp.quat_identity()),
            child_xform=wp.transform((0.0, 0.0, 0.1), wp.quat_identity()),
        )
        return builder.finalize(device=device), None

    def anchor_on_a_hinge_axis(x):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        root = builder.add_link(mass=1.0, inertia=inertia)
        link = builder.add_link(mass=1.0, inertia=inertia)
        joints = [
            builder.add_joint_fixed(-1, root, parent_xform=wp.transform((x, 0.0, 0.0), wp.quat_identity())),
            builder.add_joint_revolute(
                root, link, axis=(0.0, 0.0, 1.0), parent_xform=wp.transform((2.0e-4, 0.0, 0.0), wp.quat_identity())
            ),
        ]
        builder.add_articulation(joints)
        # The world anchor sits 1 mm off the hinge axis along y, which turning the hinge cannot close.
        builder.add_joint_ball(-1, link, parent_xform=wp.transform((x + 2.0e-4, 1.0e-3, 0.0), wp.quat_identity()))
        return builder.finalize(device=device), None

    def closure_at_a_free_child_com(x):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        root = builder.add_link(mass=1.0, inertia=inertia)
        child = builder.add_link(mass=1.0, inertia=inertia)
        offset = wp.transform((2.0**-13, 0.0, 0.0), wp.quat_identity())
        joints = [
            builder.add_joint_fixed(-1, root, parent_xform=wp.transform((x, 0.0, 0.0), wp.quat_identity())),
            builder.add_joint_free(child, parent=root, parent_xform=offset),
        ]
        builder.add_articulation(joints)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r".*another joint already connects these bodies")
            builder.add_joint_ball(root, child, parent_xform=offset)
        return builder.finalize(device=device), [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]

    def kinematic_parent_of_another_articulation(x):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        bodies = []
        for kinematic in (True, False):
            bodies.append(builder.add_link(mass=1.0, inertia=inertia, is_kinematic=kinematic))
            joint = builder.add_joint_prismatic(
                -1, bodies[-1], axis=(1.0, 0.0, 0.0), parent_xform=wp.transform((x, 0.0, 0.0), wp.quat_identity())
            )
            builder.add_articulation([joint])
        builder.add_joint_ball(bodies[0], bodies[1])
        return builder.finalize(device=device), [2.0**-13, 2.0**-13]

    for name, build, far in (
        ("prismatic root", prismatic_root, 256.0),
        ("roots under a jointless link", roots_under_a_jointless_link, 4096.0),
        ("anchor on a hinge axis", anchor_on_a_hinge_axis, 4096.0),
        ("closure at a FREE child's COM", closure_at_a_free_child_com, 4096.0),
        ("kinematic parent of another articulation", kinematic_parent_of_another_articulation, 4096.0),
    ):
        if overrides is not None and build is kinematic_parent_of_another_articulation:
            continue
        active, rows = [], []
        for x in (0.0, far):
            gaps, inv_norm, J = _first_step_closure_rows(*build(x), overrides=overrides)
            active.append(inv_norm > 0.0)
            rows.append(J)
            with test.subTest(mechanism=name, x=x):
                if name == "anchor on a hinge axis":
                    np.testing.assert_array_equal(inv_norm, 0.0)
                else:
                    # The mechanism moves its anchors along x, so that row stays live.
                    test.assertTrue(np.all(inv_norm[:, 0] > 0.0))
                    np.testing.assert_allclose(gaps, 0.0, rtol=0.0, atol=1.0e-9)
        with test.subTest(mechanism=name):
            np.testing.assert_array_equal(active[1], active[0])
            np.testing.assert_allclose(rows[1], rows[0], rtol=0.0, atol=1.0e-6)


def test_closure_rows_follow_a_joint_listed_before_its_parent(test, device):
    """A joint listed before the joint that places its parent still gets its parent's root-relative pose.

    The leaf's prismatic joint comes before the fixed joint that places its parent 1 m along x, and a world closure
    holds the leaf where forward kinematics puts it, so the first step must see no gap and leave the leaf at rest.
    """
    inertia = wp.mat33(np.eye(3) * 0.01)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    root = builder.add_link(mass=1.0, inertia=inertia)
    parent = builder.add_link(mass=1.0, inertia=inertia)
    leaf = builder.add_link(xform=wp.transform((1.0, 0.0, 0.0), wp.quat_identity()), mass=1.0, inertia=inertia)
    joints = [
        builder.add_joint_fixed(-1, root),
        builder.add_joint_prismatic(parent, leaf, axis=(1.0, 0.0, 0.0)),
        builder.add_joint_fixed(root, parent, parent_xform=wp.transform((1.0, 0.0, 0.0), wp.quat_identity())),
    ]
    builder.add_articulation(joints)
    builder.add_joint_ball(-1, leaf, parent_xform=wp.transform((1.0, 0.0, 0.0), wp.quat_identity()))
    model = builder.finalize(device=device)
    gaps, inv_norm = _first_step_closure_gaps(model)
    test.assertTrue(np.all(inv_norm[:, 0] > 0.0))
    np.testing.assert_allclose(gaps, 0.0, rtol=0.0, atol=1.0e-6)
    solver = SolverSteel(model, iterations=16)
    state, out = model.state(), model.state()
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    solver.step(state, out, model.control(), None, 1.0 / 240.0)
    np.testing.assert_allclose(out.joint_qd.numpy(), 0.0, atol=1.0e-5)


def test_closure_rows_follow_a_root_joint_listed_after_its_child(test, device):
    """An articulation whose first stored joint is not its root still composes its relative poses from the root.

    The stored order is B -> C (x-prismatic), world -> A at x, then A -> B 0.25 m along x; a ball closes B's anchor
    0.25 m along x to C's origin, where forward kinematics puts it. The rows must see no gap at the origin or at
    2**24 m.
    """
    inertia = wp.mat33(np.eye(3) * 0.01)
    offset = wp.transform((0.25, 0.0, 0.0), wp.quat_identity())
    for x in (0.0, 2.0**24):
        with test.subTest(x=x):
            builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
            a = builder.add_link(mass=1.0, inertia=inertia)
            b = builder.add_link(mass=1.0, inertia=inertia)
            c = builder.add_link(mass=1.0, inertia=inertia)
            joints = [
                builder.add_joint_prismatic(b, c, axis=(1.0, 0.0, 0.0), parent_xform=offset),
                builder.add_joint_fixed(-1, a, parent_xform=wp.transform((x, 0.0, 0.0), wp.quat_identity())),
                builder.add_joint_fixed(a, b, parent_xform=offset),
            ]
            builder.add_articulation(joints)
            # The closure intentionally parallels the prismatic joint.
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=r".*another joint already connects these bodies")
                builder.add_joint_ball(b, c, parent_xform=offset)
            model = builder.finalize(device=device)
            gaps, inv_norm = _first_step_closure_gaps(model)
            test.assertTrue(np.all(inv_norm[:, 0] > 0.0))
            np.testing.assert_allclose(gaps, 0.0, rtol=0.0, atol=1.0e-6)


def _two_ladders_with_a_weld(device):
    """Three copies of a 3-unit and a 2-unit closure ladder, the small one welded between its tips (BALL, REVOLUTE and
    FIXED closures in two articulation size groups)."""
    template = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    _add_closure_ladder(template, units=3)
    tips = _add_closure_ladder(template, units=2)
    template.add_joint_fixed(
        tips[0][1],
        tips[1][1],
        parent_xform=wp.transform(wp.vec3(0.2, 0.0, 0.3), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.2, 0.0, 0.0), wp.quat_identity()),
    )
    builder = newton.ModelBuilder()
    builder.replicate(template, 3, spacing=(1.0, 0.0, 0.0))
    return builder.finalize(device=device)


def _step_ladders(model, solver, steps=6):
    """Step ``model`` from a seeded random velocity; return the final ``joint_q`` and ``joint_qd``."""
    state, out = model.state(), model.state()
    state.joint_qd.assign(np.random.default_rng(5).uniform(-0.5, 0.5, model.joint_dof_count).astype(np.float32))
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    control = model.control()
    for _ in range(steps):
        solver.step(state, out, control, None, 1.0 / 120.0)
        state, out = out, state
    return state.joint_q.numpy(), state.joint_qd.numpy()


def test_sparse_direct_closure_rows_do_not_depend_on_their_packing(test, device):
    """Closures packed several per warp in the sparse direct row builder step bitwise like one closure per warp.

    Each closure gets the next power of two of its support size in lanes, and its shuffle reductions stay within those
    lanes. The lanes a closure gives up held zeros, so the reductions add the same terms in the same order.
    """
    from newton._src.solvers.steel import closure_direct_sparse  # noqa: PLC0415

    # The sparse direct solve takes one articulation per world: one ladder, welded between two units' tips.
    template = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    tips = _add_closure_ladder(template, units=3)
    template.add_joint_fixed(
        tips[0][1],
        tips[1][1],
        parent_xform=wp.transform(wp.vec3(0.2, 0.0, 0.3), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.2, 0.0, 0.0), wp.quat_identity()),
    )
    builder = newton.ModelBuilder()
    builder.replicate(template, 5, spacing=(1.0, 0.0, 0.0))
    model = builder.finalize(device=device)

    def run(basis, packed):
        closure_direct_sparse.get_ds_rows_kernel.cache_clear()
        lanes = closure_direct_sparse.rows_lanes if packed else (lambda KJ: 32)
        try:
            with mock.patch.object(closure_direct_sparse, "rows_lanes", lanes):
                with kernel_overrides(_SPARSE_DIRECT):
                    solver = SolverSteel(
                        model,
                        iterations=8,
                        update_mass_matrix_interval=1,
                        articulation_constraint_max=64,
                        deterministic=wp.DeterministicMode.RUN_TO_RUN,
                        closure_row_basis=basis,
                    )
                test.assertTrue(solver._closure_ds_active)
                if packed:
                    test.assertLess(lanes(solver._closure_direct_sparse.KJ), 32, "the closures must share warps")
                return _step_ladders(model, solver)
        finally:
            closure_direct_sparse.get_ds_rows_kernel.cache_clear()

    for basis in ("eig", "world"):
        with test.subTest(closure_row_basis=basis):
            reference = run(basis, packed=False)
            test.assertTrue(np.all(np.isfinite(reference[1])))
            q, qd = run(basis, packed=True)
            np.testing.assert_array_equal(q, reference[0])
            np.testing.assert_array_equal(qd, reference[1])


def test_closure_rebasis_on_the_support_matches_the_full_walk(test, device):
    """The eigenbasis rebasis of the dense closure rows on each closure's support DOFs steps bitwise like a pass over
    every DOF of the articulation.

    Off the support every row entry is zero, and so is a DOF's entry on both ancestor walks when both take the
    anchors' midpoint; skipping them adds the same nonzero terms in the same order.
    """
    model = _two_ladders_with_a_weld(device)

    def make():
        return SolverSteel(
            model,
            iterations=8,
            update_mass_matrix_interval=1,
            articulation_constraint_max=64,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
        )

    support = make()
    test.assertFalse(support._closure_ds_active)
    reference = _step_ladders(model, support)
    test.assertTrue(np.all(np.isfinite(reference[1])))
    sup_len = support._connect_sup_len.numpy()
    shared = support._connect_sup_dof.numpy() & 1
    test.assertTrue(np.all(support._connect_at_midpoint.numpy() == 1))
    test.assertGreater(int(shared.sum()), 0, "the closures must have DOFs on both ancestor walks")

    # Every DOF of the closure's articulation, none marked shared: the full walk.
    full = make()
    n_dofs = np.asarray(full._model_plan.articulation_dof_count)[full._connect_art.numpy()]
    test.assertTrue(np.all(sup_len < n_dofs), "the support must be smaller than the articulation")
    full._connect_sup_off = wp.array(np.cumsum(n_dofs) - n_dofs, dtype=wp.int32, device=device)
    full._connect_sup_len = wp.array(n_dofs, dtype=wp.int32, device=device)
    full._connect_sup_dof = wp.array(np.concatenate([2 * np.arange(n) for n in n_dofs]), dtype=wp.int32, device=device)
    q, qd = _step_ladders(model, full)
    np.testing.assert_array_equal(q, reference[0])
    np.testing.assert_array_equal(qd, reference[1])


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Product of two xyzw quaternions."""
    return np.concatenate([a[3] * b[:3] + b[3] * a[:3] + np.cross(a[:3], b[:3]), [a[3] * b[3] - a[:3] @ b[:3]]])


def _rotation_vector(q: np.ndarray) -> np.ndarray:
    """Rotation vector [rad] of the xyzw quaternion ``q``."""
    q = -q if q[3] < 0.0 else q
    s = np.linalg.norm(q[:3])
    return q[:3] * (2.0 * np.arctan2(s, q[3]) / s) if s > 1.0e-12 else 2.0 * q[:3]


def _build_planar_linkage(closure, orientation, offset=0.0, twist=0.0):
    """A planar linkage in its local xy plane (hinges about local z) on a free base turned by ``orientation``, no gravity.

    A crank and a rocker hang 0.2 m from base pivots 0.4 m apart. ``closure`` ``"ball"`` or ``"revolute"`` (about
    local z) joins a 0.4 m coupler on the crank to the rocker: a four-bar. ``"fixed"`` splits the coupler into two
    hinged links and welds the second to the rocker: a five-bar with one DOF. The closure's child anchor is moved
    ``offset`` [m] along the plane normal and, for a weld, turned ``twist`` [rad] about local x. The linkage can only
    move in its plane, so the tree reaches neither error.
    """
    b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    inertia = wp.mat33(np.eye(3) * 0.01)

    def link(p):
        return b.add_link(
            xform=wp.transform(wp.quat_rotate(orientation, wp.vec3(*p)), orientation), mass=1.0, inertia=inertia
        )

    def hinge(parent, child, p):
        return b.add_joint_revolute(
            parent, child, axis=wp.vec3(0.0, 0.0, 1.0), parent_xform=wp.transform(wp.vec3(*p), wp.quat_identity())
        )

    base = b.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), orientation), mass=2.0, inertia=wp.mat33(np.eye(3) * 0.05)
    )
    joints = [b.add_joint_free(child=base)]
    crank = link((0.0, 0.0, 0.0))
    joints.append(hinge(base, crank, (0.0, 0.0, 0.0)))
    tip_body, tip = link((0.0, -0.2, 0.0)), (0.4, 0.0, 0.0)
    joints.append(hinge(crank, tip_body, (0.0, -0.2, 0.0)))
    if closure == "fixed":
        second = link((0.2, -0.3, 0.0))
        joints.append(hinge(tip_body, second, (0.2, -0.1, 0.0)))
        tip_body, tip = second, (0.2, 0.1, 0.0)
    rocker = link((0.4, 0.0, 0.0))
    joints.append(hinge(base, rocker, (0.4, 0.0, 0.0)))
    b.add_articulation(joints)
    x_p = wp.transform(wp.vec3(*tip), wp.quat_identity())
    x_c = wp.transform(wp.vec3(0.0, -0.2, offset), wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), twist))
    if closure == "ball":
        loop = b.add_joint_ball(tip_body, rocker, parent_xform=x_p, child_xform=x_c)
    elif closure == "revolute":
        loop = b.add_joint_revolute(tip_body, rocker, axis=wp.vec3(0.0, 0.0, 1.0), parent_xform=x_p, child_xform=x_c)
    else:
        loop = b.add_joint_fixed(tip_body, rocker, parent_xform=x_p, child_xform=x_c)
    return b, loop


def _closure_step_misses(model, solver, loop, state_0, state_1, dt):
    """Step once; return the closure's Baumgarte misses ``dt * (v_child - v_parent) + beta * gap`` [m] and
    ``dt * (omega_parent - omega_child) + beta * r`` [rad] (``r`` the weld rotation), with the solved velocities at
    the start pose and both anchors' point velocities taken at their midpoint, as the closure rows take them."""
    beta = solver.baumgarte
    q_0 = wp.clone(state_0.joint_q)
    body_q = state_0.body_q.numpy().astype(np.float64)
    solver.step(state_0, state_1, model.control(), None, dt)
    moved = model.state()
    newton.eval_fk(model, q_0, state_1.joint_qd, moved)
    body_qd = moved.body_qd.numpy().astype(np.float64)
    com = model.body_com.numpy().astype(np.float64)
    parent, child, x_p, x_c, _axis = _closure_frames(model, loop)
    p_a = body_q[parent, :3] + _rotate(body_q[parent, 3:], x_p[:3])
    p_b = body_q[child, :3] + _rotate(body_q[child, 3:], x_c[:3])
    mid = 0.5 * (p_a + p_b)

    def point_velocity(body):
        return body_qd[body, :3] + np.cross(
            body_qd[body, 3:], mid - body_q[body, :3] - _rotate(body_q[body, 3:], com[body])
        )

    point = dt * (point_velocity(child) - point_velocity(parent)) + beta * (p_b - p_a)
    q_a = _quat_mul(body_q[parent, 3:], x_p[3:])
    q_b = _quat_mul(body_q[child, 3:], x_c[3:])
    weld = _rotation_vector(_quat_mul(q_a, np.concatenate([-q_b[:3], q_b[3:]])))
    angular = dt * (body_qd[parent, 3:] - body_qd[child, 3:]) + beta * weld
    return point, angular


def _split(v, normal):
    """Return the component of ``v`` along the unit ``normal`` and the norm of the rest."""
    along = float(v @ normal)
    return along, float(np.linalg.norm(v - along * normal))


_TILTS = (1.0e-3, 1.0e-2, 1.0e-1)
_BETA = 0.2
_DT = 1.0 / 240.0


def _tilted_linkage_misses(device, closure, orientation, overrides, offset=0.0, twist=0.0, **solver_kwargs):
    """One step from rest of :func:`_build_planar_linkage`; return the point and angular misses and the plane normal."""
    builder, loop = _build_planar_linkage(closure, orientation, offset, twist)
    model = builder.finalize(device=device)
    with kernel_overrides(overrides or {}):
        solver = SolverSteel(model, iterations=32, baumgarte=_BETA, **solver_kwargs)
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    point, angular = _closure_step_misses(model, solver, loop, state_0, state_1, _DT)
    return point, angular, np.array(wp.quat_rotate(orientation, wp.vec3(0.0, 0.0, 1.0)), dtype=np.float64)


def check_tilted_closure_point_rows(test, device, closure, overrides=None):
    """A planar linkage tilted by a small angle out of a world-axis plane, with an out-of-plane anchor error ``dn``.

    The tree cannot reach ``dn``, so each step leaves ``beta * dn`` of it (the miss along the plane normal), and the
    in-plane miss is zero. World-axis rows give the plane normal's dominant world axis a row of norm about
    ``tilt * |J|`` that normalization turns into a copy of an in-plane row with the target ``dn / tan(tilt)``: the
    least-squares compromise of the sparse direct solve misses by ``0.5 * beta * dn / tan(tilt)`` in plane, and a serial
    sweep, which ends on that row, by about twice that. The default basis drops the null row at every tilt.
    """
    dn = 1.0e-4
    for tilt in _TILTS:
        orientation = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), tilt)
        for basis in ("default", "world"):
            with test.subTest(tilt=tilt, basis=basis):
                kwargs = {} if basis == "default" else {"closure_row_basis": basis}
                point, _, normal = _tilted_linkage_misses(device, closure, orientation, overrides, offset=dn, **kwargs)
                along, in_plane = _split(point, normal)
                if basis == "world":
                    test.assertGreater(in_plane, 0.4 * _BETA * dn / np.tan(tilt))
                else:
                    test.assertLess(in_plane, 1.0e-2 * _BETA * dn)
                    test.assertAlmostEqual(along, _BETA * dn, delta=1.0e-2 * _BETA * dn)


def test_tilted_ball_closure_keeps_out_of_plane_error_out_of_plane(test, device, overrides=None):
    """A tilted planar four-bar with a BALL closure turns no out-of-plane anchor error into an in-plane miss."""
    check_tilted_closure_point_rows(test, device, "ball", overrides)


def test_tilted_weld_closure_keeps_out_of_plane_error_out_of_plane(test, device, overrides=None):
    """A tilted planar five-bar welded shut turns no out-of-plane anchor or rotation error into an in-plane miss.

    The point rows behave like a BALL closure's (see :func:`check_tilted_closure_point_rows`). For the rotation rows
    the plane normal sits ``tilt`` off world x, so the weak world-axis rotation row (about world z) is the last of its
    group, and its target is a rotation error ``dr`` about an in-plane axis divided by ``tan(tilt)``. The tree can
    only turn the weld about the plane normal: each step leaves ``beta * dr`` about the in-plane axis and should leave
    nothing about the normal.
    """
    check_tilted_closure_point_rows(test, device, "fixed", overrides)
    dr = 1.0e-4
    for tilt in _TILTS:
        # Local z (the plane normal) to (cos(tilt), 0, sin(tilt)); local x to (sin(tilt), 0, -cos(tilt)).
        orientation = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.5 * np.pi - tilt)
        for basis in ("default", "world"):
            with test.subTest(tilt=tilt, basis=basis, rows="rotation"):
                kwargs = {} if basis == "default" else {"closure_row_basis": basis}
                _, angular, normal = _tilted_linkage_misses(device, "fixed", orientation, overrides, twist=dr, **kwargs)
                about_normal, in_plane = _split(angular, normal)
                if basis == "world":
                    test.assertGreater(abs(about_normal), 0.4 * _BETA * dr / np.tan(tilt))
                else:
                    test.assertLess(abs(about_normal), 1.0e-2 * _BETA * dr)
                    test.assertAlmostEqual(in_plane, _BETA * dr, delta=1.0e-2 * _BETA * dr)


def test_tumbling_revolute_closure_keeps_out_of_plane_error_out_of_plane(test, device, overrides=None):
    """A free planar four-bar closed by a REVOLUTE joint tumbles through every tilt; its in-plane rows stay solved.

    The closure's anchors are ``dn`` apart along the hinge axis, which the tree cannot reach. With the default rows the
    in-plane miss of every step is what the same tumble shows without ``dn``, the convergence of the sweep; world-axis
    rows turn ``dn`` into in-plane misses of up to ``0.5 * beta * dn / tan(tilt)`` at the small tilts the tumble passes
    through.
    """
    dn = 1.0e-4

    def worst_in_plane(offset, **kwargs):
        builder, loop = _build_planar_linkage("revolute", wp.quat_identity(), offset)
        model = builder.finalize(device=device)
        with kernel_overrides(overrides or {}):
            solver = SolverSteel(model, iterations=32, baumgarte=_BETA, **kwargs)
        state_0, state_1 = model.state(), model.state()
        qd = model.joint_qd.numpy()
        qd[3:6] = (2.0, 0.6, 0.0)  # the free base's angular velocity [rad/s]: about 1 rad of tumble
        state_0.joint_qd.assign(qd)
        newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
        worst = 0.0
        for _ in range(120):
            normal = _rotate(state_0.body_q.numpy()[0, 3:].astype(np.float64), np.array([0.0, 0.0, 1.0]))
            point, _ = _closure_step_misses(model, solver, loop, state_0, state_1, _DT)
            worst = max(worst, _split(point, normal)[1])
            state_0, state_1 = state_1, state_0
        return worst

    reference = worst_in_plane(0.0)
    # The misses are float32 rounding of anchors about 0.4 m out: the reference alone varies by 1.6e-8 m between
    # runs, so allow two float32 steps at 0.4 m (6e-8 m) on top. A leak of dn is orders of magnitude larger.
    float32_floor = 2.0 * float(np.spacing(np.float32(0.4)))
    test.assertLess(worst_in_plane(dn), reference + 1.0e-3 * _BETA * dn + float32_floor)
    test.assertGreater(worst_in_plane(dn, closure_row_basis="world"), 10.0 * _BETA * dn)


def test_revolute_closure_keeps_an_unreachable_hinge_error_out_of_its_live_hinge_row(test, device, overrides=None):
    """A REVOLUTE closure whose loop turns only one hinge normal leaves an authored misalignment about the other alone.

    A fixed root carries the closure's parent on a hinge about y and, on a second hinge about y, a link that turns
    the child about x; the REVOLUTE closure joins parent and child about y, and every joint axis and both anchors
    pass through the origin. The loop can turn the child about y and about ``x' = Ry(psi) x``, ``psi`` the second
    hinge's angle, but not about ``z' = Ry(psi) z``: a Sarrus linkage's cut hinge sees the same. The child's
    anchor frame is turned ``dr`` about its z axis, a hinge misalignment about ``z'`` that the tree cannot correct.

    The parent frame's two hinge normals (x and z) both read the one live rate about ``x'``, with weights ``cos psi``
    and ``sin psi``; normalized, they are two copies of one row whose targets are ``-dr * tan(psi)`` and
    ``dr / tan(psi)``, and their compromise turns the child about ``x'`` by up to ``beta * dr / tan(psi)`` per step.
    In the hinge rows' eigenbasis the ``z'`` row is null and inert, and the ``x'`` row has no error, so the child does
    not turn about ``x'``.
    """
    dr = 1.0e-4
    for psi in (0.05, 0.3):
        for basis in ("default", "world"):
            with test.subTest(psi=psi, basis=basis):
                b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
                inertia = wp.mat33(np.eye(3) * 0.01)
                y_axis = wp.vec3(0.0, 1.0, 0.0)
                root = b.add_link(mass=1.0, inertia=inertia)
                parent = b.add_link(mass=1.0, inertia=inertia)
                link = b.add_link(mass=1.0, inertia=inertia)
                child = b.add_link(mass=1.0, inertia=inertia)
                joints = [
                    b.add_joint_fixed(-1, root),
                    b.add_joint_revolute(root, parent, axis=y_axis),
                    b.add_joint_revolute(root, link, axis=y_axis),
                    b.add_joint_revolute(link, child, axis=wp.vec3(1.0, 0.0, 0.0)),
                ]
                b.add_articulation(joints)
                b.add_joint_revolute(
                    parent,
                    child,
                    axis=y_axis,
                    child_xform=wp.transform(wp.vec3(0.0), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), dr)),
                )
                b.joint_q[1] = psi
                model = b.finalize(device=device)
                kwargs = {} if basis == "default" else {"closure_row_basis": basis}
                with kernel_overrides(overrides or {}):
                    solver = SolverSteel(model, iterations=32, baumgarte=_BETA, **kwargs)
                state_0, state_1 = model.state(), model.state()
                newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
                solver.step(state_0, state_1, model.control(), None, _DT)
                turn = abs(float(state_1.joint_qd.numpy()[2])) * _DT  # about x' this step [rad]
                if basis == "world":
                    test.assertGreater(turn, 0.4 * _BETA * dr / np.tan(psi))
                else:
                    test.assertLess(turn, 1.0e-2 * _BETA * dr)


def _flat_parallelogram_coupler_rate(device, closure, overrides, **solver_kwargs):
    """One step from rest of a nearly flat unit parallelogram four-bar; return the coupler's angular speed [rad/s].

    A base fixed to the world and turned 0.7 rad about (1, 1, 1) carries a 1 m crank and a 1 m rocker on hinges 1 m
    apart, both at 0.001 rad from the base line, and a 1 m coupler hinged on the crank and closed to the rocker's tip
    by ``closure`` (``"ball"`` or ``"revolute"``), whose child anchor sits 1e-4 m off along the plane normal. The
    closure's point rows then have singular values of about 2.449, 7.07e-4 and 0 (the plane normal). No gravity, and
    the anchors meet in plane, so nothing should move the coupler.
    """
    crank_angle, offset = 1.0e-3, 1.0e-4
    b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    inertia = wp.mat33(np.diag([0.01, 0.09, 0.09]))
    z_axis = wp.vec3(0.0, 0.0, 1.0)
    turn = wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, 1.0, 1.0)), 0.7)
    base = b.add_link(mass=1.0, inertia=inertia)
    crank = b.add_link(mass=1.0, inertia=inertia)
    coupler = b.add_link(mass=1.0, inertia=inertia)
    rocker = b.add_link(mass=1.0, inertia=inertia)
    tip = wp.transform(wp.vec3(1.0, 0.0, 0.0), wp.quat_identity())
    joints = [
        b.add_joint_fixed(-1, base, parent_xform=wp.transform(wp.vec3(0.0), turn)),
        b.add_joint_revolute(base, crank, axis=z_axis),
        b.add_joint_revolute(crank, coupler, axis=z_axis, parent_xform=tip),
        b.add_joint_revolute(base, rocker, axis=z_axis, parent_xform=tip),
    ]
    b.add_articulation(joints)
    x_c = wp.transform(wp.vec3(1.0, 0.0, offset), wp.quat_identity())
    if closure == "ball":
        b.add_joint_ball(coupler, rocker, parent_xform=tip, child_xform=x_c)
    else:
        b.add_joint_revolute(coupler, rocker, axis=z_axis, parent_xform=tip, child_xform=x_c)
    b.joint_q[0:3] = [crank_angle, -crank_angle, crank_angle]
    model = b.finalize(device=device)
    with kernel_overrides(overrides or {}):
        solver = SolverSteel(model, iterations=32, baumgarte=_BETA, **solver_kwargs)
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    solver.step(state_0, state_1, model.control(), None, _DT)
    return float(np.linalg.norm(state_1.body_qd.numpy()[coupler, 3:]))


def test_flat_parallelogram_closure_keeps_its_weak_live_row(test, device, overrides=None):
    """A weak live closure row is kept and the null row next to it dropped, in a rotated, nearly flat four-bar.

    The closure's point rows (see :func:`_flat_parallelogram_coupler_rate`) have a live direction at about 3e-4 of
    the largest and a null one. A float32 Gram matrix rounds at about 1e-7 of its largest eigenvalue, more than the
    weak direction's 5e-7, so its eigenbasis mixes the two: the null row comes out at about 1.2e-5 of the largest,
    above the 1e-5 relative floor, and is normalized into a third live row carrying the out-of-plane offset. That
    turned the coupler at 0.1 to 0.7 rad/s, depending on the closure path and the build's rounding. A Jacobi rotation
    of the two smaller rows, from their sums once turned into the eigenbasis, puts the null row near float32 rounding
    of the largest, where it is inert.
    """
    for closure in ("ball", "revolute"):
        with test.subTest(closure=closure):
            test.assertLess(_flat_parallelogram_coupler_rate(device, closure, overrides), 1.0e-2)


def test_weak_closure_row_next_to_a_kinematic_column_stays_live(test, device, overrides=None):
    """A weak live closure row stays live when a large kinematic column lies along the weak row next to it.

    Four hinges carry a world BALL closure's anchor; in the closure's frame their columns at the anchor are 100 x
    (responding), 0.01 y (responding), 0.003 z (responding) and 100 y (the first hinge, on a kinematic body). All three
    point rows are live: the responding parts are 100, 0.01 and 0.003. Both weak rows sit below float32 rounding of the
    Gram matrix, so its eigenbasis mixes them and the second rotation separates them, which moves the kinematic
    column's large share from both turned rows into the y row. Rotating sums that hold that share, rather than summing
    the final rows, cancelled the z row's 1e-5 squared norm under the absolute 1e-8 floor in some orientations.
    """
    origins = [np.array(v) for v in ((-100.0, 0.0, 0.0), (0.0, 0.0, -100.0), (-0.01, 0.0, 0.0), (0.0, -0.003, 0.0))]
    axes = [(0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)]
    anchor = wp.vec3(0.3, -0.2, 1.0)
    turns = (
        ((0.48, -0.24, 0.96), 1.02),
        ((0.02, 1.55, 0.55), 1.08),
        ((-0.24, 1.0, -0.89), 2.05),
        ((-2.83, 1.02, -0.96), 2.52),
        ((0.23, -2.49, 0.69), 0.7),
        ((-2.03, -0.91, 0.71), 2.9),
        ((1.59, -1.19, 0.35), 0.8),
    )
    for turn_axis, turn_angle in turns:
        with test.subTest(turn_axis=turn_axis, turn_angle=turn_angle):
            b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
            turn = wp.quat_from_axis_angle(wp.normalize(wp.vec3(*turn_axis)), turn_angle)
            links = [b.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.1), is_kinematic=i == 0) for i in range(4)]
            joints = [
                b.add_joint_revolute(
                    -1,
                    links[0],
                    axis=wp.vec3(*axes[0]),
                    parent_xform=wp.transform(wp.quat_rotate(turn, wp.vec3(*origins[0])) + anchor, turn),
                )
            ]
            for i in range(1, 4):
                joints.append(
                    b.add_joint_revolute(
                        links[i - 1],
                        links[i],
                        axis=wp.vec3(*axes[i]),
                        parent_xform=wp.transform(wp.vec3(*(origins[i] - origins[i - 1])), wp.quat_identity()),
                    )
                )
            b.add_articulation(joints)
            b.add_joint_ball(
                -1,
                links[3],
                parent_xform=wp.transform(anchor, wp.quat_identity()),
                child_xform=wp.transform(wp.vec3(*(-origins[3])), wp.quat_identity()),
            )
            model = b.finalize(device=device)
            with kernel_overrides(overrides or {}):
                solver = SolverSteel(model, iterations=8, baumgarte=_BETA)
            state_0, state_1 = model.state(), model.state()
            newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
            solver.step(state_0, state_1, model.control(), None, _DT)
            test.assertEqual(int((solver._connect_row_inv_norm.numpy()[0, :3] > 0.0).sum()), 3)


def test_closure_row_basis_rejects_unknown_values(test, device):
    """Construction rejects a closure row basis other than "eig" and "world"."""
    model = _build_four_bar().finalize(device=device)
    test.assertEqual(SolverSteel(model).closure_row_basis, "eig")
    for value in ("auto", "hinge"):
        with test.assertRaisesRegex(ValueError, "closure_row_basis"):
            SolverSteel(model, closure_row_basis=value)


_SPARSE_DIRECT = {"closure_direct_factor": "sparse", "closure_direct_eps": 1.0e-3}


def _sparse_ladder_run(device, steps, overrides=None, units=4, iterations=2, capture=None, start=None, **solver_kwargs):
    """Step the closure ladder (two worlds) from a random velocity, or from ``start = (joint_q, joint_qd)``;
    ``capture`` records the last solve's system."""
    from newton._src.solvers.steel import closure_direct_sparse  # noqa: PLC0415

    model = _build_closure_ladder(device, offsets=[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)], units=units)
    with kernel_overrides(overrides if overrides is not None else _SPARSE_DIRECT):
        solver = SolverSteel(
            model,
            iterations=iterations,
            update_mass_matrix_interval=1,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            **solver_kwargs,
        )
    state_0, state_1 = model.state(), model.state()
    state_0.joint_qd.assign(np.random.default_rng(3).uniform(-0.5, 0.5, model.joint_dof_count).astype(np.float32))
    if start is not None:
        state_0.joint_q.assign(start[0])
        state_0.joint_qd.assign(start[1])
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    control = model.control()
    original = closure_direct_sparse.launch_solve

    def wrapped(s, rhs, n, dt):
        if capture is not None:
            capture["v_hat"] = s._v_out.numpy().copy()
        original(s, rhs, n, dt)
        if capture is not None:
            buf = s._closure_direct_sparse
            for name in ("Jw", "qrow", "swrow", "Ha"):
                capture[name] = getattr(buf, name).numpy().copy()
            capture["v"] = s._v_out.numpy().copy()
            capture["lam"] = s._impulses.numpy().copy()
            capture["slot"] = s._connect_slot.numpy().copy()
            capture["dofidx"] = s._world_dof_indices.numpy().copy()

    with mock.patch.object(closure_direct_sparse, "launch_solve", wrapped):
        for _ in range(steps):
            solver.step(state_0, state_1, control, None, 1.0 / 120.0)
            state_0, state_1 = state_1, state_0
    return solver, model, state_0


def test_sparse_direct_closure_solve_matches_float64(test, device):
    """One sparse direct solve (factor, refinement, impulses) against a float64 dense solve of the same system.

    The reference assembles ``K = H + J^T W J`` densely from the solve's own rows, row weights and ancestor-layout
    mass matrix and solves it with NumPy; the GPU result must match it to float32 accuracy in every world. Besides
    the third step with the default rows, it checks the world-axis rows' solves at steps 13, 20 and 60, where the
    comparisons of :func:`test_sparse_direct_closure_solve_matches_the_serial_sweep` have parted.
    """
    for steps, kwargs in (
        (3, {}),
        (13, {"closure_row_basis": "world"}),
        (20, {"closure_row_basis": "world"}),
        (60, {"closure_row_basis": "world"}),
    ):
        with test.subTest(steps=steps, **kwargs):
            _check_sparse_solve_against_float64(test, device, steps, **kwargs)


def _check_sparse_solve_against_float64(test, device, steps, **solver_kwargs):
    cap = {}
    solver, _, _ = _sparse_ladder_run(device, steps=steps, capture=cap, **solver_kwargs)
    buf = solver._closure_direct_sparse
    plan = buf.plan
    # Several supernodes on several elimination-tree levels: the factor is not a single dense block.
    test.assertGreater(plan.S, 3)
    test.assertGreater(plan.nlev, 2)
    np.testing.assert_array_equal(buf.status.numpy()[:2], 0)
    D, KL, MAXR, KJ = buf.D, buf.KL, buf.MAXR, buf.KJ
    sup_dof = buf.sup_dof.numpy().reshape(KL, KJ)
    sup_count = buf.sup_count.numpy()
    rows_local = buf.rows_local.numpy()
    starts = buf.world_closure_start.numpy()
    for w in range(buf.W):
        Ha = cap["Ha"][w].astype(np.float64)
        H = np.zeros((D, D))
        for d in range(D):
            for s in range(int(plan.na[d])):
                a = int(plan.ancestors[d, s])
                H[d, a] = H[a, d] = Ha[d, s]
        Jt = cap["Jw"][w].astype(np.float64).reshape(KL, MAXR, KJ)
        q = cap["qrow"][w].astype(np.float64).reshape(KL, MAXR)
        sw = cap["swrow"][w].astype(np.float64).reshape(KL, MAXR)
        K, g0 = H.copy(), np.zeros(D)
        rows = []
        for k in range(KL):
            sup = sup_dof[k, : sup_count[k]]
            for r in range(rows_local[k]):
                j = np.zeros(D)
                j[sup] = Jt[k, r, : sup_count[k]]
                K += np.outer(j, j)
                g0 -= j * q[k, r]
                rows.append((k, r, j))
        # One solve and one primal refinement (iterations=2).
        d1 = np.linalg.solve(K, g0)
        d2 = np.linalg.solve(K, g0 + H @ d1)
        dofs = cap["dofidx"][w]
        v_hat = cap["v_hat"][dofs].astype(np.float64)
        v_gpu = cap["v"][dofs].astype(np.float64)
        scale = max(np.linalg.norm(d2), 1.0e-6)
        test.assertLess(np.linalg.norm(v_gpu - (v_hat + d2)) / scale, 2.0e-3, msg=f"world {w}")
        lam_ref, lam_gpu = [], []
        for k, r, j in rows:
            lam_ref.append(-sw[k, r] * (2.0 * q[k, r] + j @ (d1 + d2)))
            lam_gpu.append(cap["lam"][w, cap["slot"][starts[w] + k] + r])
        lam_ref, lam_gpu = np.asarray(lam_ref), np.asarray(lam_gpu, dtype=np.float64)
        test.assertLess(
            np.linalg.norm(lam_gpu - lam_ref) / max(np.linalg.norm(lam_ref), 1.0e-6), 2.0e-3, msg=f"world {w}"
        )


def test_sparse_direct_closure_solve_matches_the_serial_sweep(test, device):
    """The sparse direct solve tracks a 256-iteration plain serial sweep, holds the closures and repeats bit for bit.

    The direct solve regularizes each closure row by ``closure_direct_eps``; at 1e-3 eight steps agree to about 1e-6
    rad and 1e-5 rad/s on velocities of 0.5 rad/s, and sixty steps keep the closure gaps at float32 rounding. The
    reference uses plain sweeps: Nesterov sweeps (the CUDA default) converge further toward the unregularized
    solution. Both use world-axis closure rows. The ladder keeps live closure rows just above the absolute row floor
    (see :func:`test_sparse_direct_closure_solve_matches_with_the_articulated_body_solve`), and the two runs part
    later (by 5e-2 rad/s at step sixty), so the comparison stops at step eight;
    :func:`test_sparse_direct_closure_solve_steps_like_the_other_routes_from_late_states` checks the later states.
    """
    world = {"closure_row_basis": "world"}
    _, _, serial = _sparse_ladder_run(device, steps=8, overrides={}, iterations=256, nesterov_momentum=False, **world)
    _, _, sparse = _sparse_ladder_run(device, steps=8, **world)
    np.testing.assert_allclose(sparse.joint_q.numpy(), serial.joint_q.numpy(), rtol=0.0, atol=1.0e-5)
    np.testing.assert_allclose(sparse.joint_qd.numpy(), serial.joint_qd.numpy(), rtol=0.0, atol=1.0e-4)
    _, model, sparse = _sparse_ladder_run(device, steps=60, **world)
    gaps = _float64_closure_gaps(model, sparse.joint_q.numpy())
    test.assertLess(gaps.max(), 1.0e-6)
    # Deterministic: no atomics on the data path.
    _, _, again = _sparse_ladder_run(device, steps=60, **world)
    np.testing.assert_array_equal(again.joint_qd.numpy(), sparse.joint_qd.numpy())


def test_sparse_direct_closure_solve_matches_with_the_articulated_body_solve(test, device):
    """The sparse direct solve steps alike on the Cholesky and the articulated-body mass solves.

    Only the unconstrained velocity comes from the mass solve; the closure system is factored by the sparse solve
    either way. Eight steps agree to 1e-5 rad/s. Both runs use world-axis rows. The ladder keeps live closure rows
    of norm 1.0e-4 to 3e-4 before normalization, just above the absolute row floor (``|J|^2 > 1e-8``), and others
    cross that floor from step to step; normalization scales such a row's target by up to 1e4. Within the next ten
    steps the runs part, by about 5e-3 rad/s and on the block solve by up to 6e-2 rad/s by step twenty, so the
    comparison stops at step eight; from the same later states the two mass solves step alike
    (:func:`test_sparse_direct_closure_solve_steps_like_the_other_routes_from_late_states`). The rows near the floor
    are about 7e-4 of their group's largest, and with the floor at 1e-6 (which drops them) the block solve agrees to
    2e-7 rad.
    """
    world = {"closure_row_basis": "world"}
    _, _, cholesky = _sparse_ladder_run(device, steps=8, **world)
    solver, _, ab = _sparse_ladder_run(
        device, steps=8, overrides={**_SPARSE_DIRECT, "mass_solve": "articulated_body"}, **world
    )
    test.assertTrue(solver._articulated_body_sizes)
    np.testing.assert_allclose(ab.joint_q.numpy(), cholesky.joint_q.numpy(), rtol=0.0, atol=1.0e-5)
    np.testing.assert_allclose(ab.joint_qd.numpy(), cholesky.joint_qd.numpy(), rtol=0.0, atol=1.0e-4)


def test_sparse_direct_closure_solve_steps_like_the_other_routes_from_late_states(test, device):
    """From the same late ladder state, one step of each closure route gives the same velocities.

    The ladder comparisons above stop at step eight because the runs part later. Here the states the Cholesky direct
    solve reaches after 10, 13, 20 and 60 steps (world-axis rows) are stepped once more, each by a fresh solver: the
    Cholesky and articulated-body direct solves and the 256-iteration plain serial sweep. They agree as closely as
    on the first step, so the parted trajectories do not come from one route stepping a state differently.
    """
    world = {"closure_row_basis": "world"}
    ab = {**_SPARSE_DIRECT, "mass_solve": "articulated_body"}
    for steps in (10, 13, 20, 60):
        _, _, state = _sparse_ladder_run(device, steps=steps, **world)
        start = (state.joint_q.numpy(), state.joint_qd.numpy())
        _, _, cholesky = _sparse_ladder_run(device, steps=1, start=start, **world)
        for route, kwargs in (
            ("articulated_body", {"overrides": ab}),
            ("serial", {"overrides": {}, "iterations": 256, "nesterov_momentum": False}),
        ):
            with test.subTest(steps=steps, route=route):
                _, _, other = _sparse_ladder_run(device, steps=1, start=start, **kwargs, **world)
                np.testing.assert_allclose(other.joint_q.numpy(), cholesky.joint_q.numpy(), rtol=0.0, atol=1.0e-6)
                np.testing.assert_allclose(other.joint_qd.numpy(), cholesky.joint_qd.numpy(), rtol=0.0, atol=1.0e-4)


def test_sparse_direct_closure_solve_is_independent_of_block_size(test, device):
    """The per-world solve block gives the same steps at 64, 256 and 512 threads.

    The twelve-unit ladder's root separator is factored by the whole block in 32 x 32 diagonal blocks (528
    lower-triangle entries). Blocks under 264 threads once left some of those entries unfactored, which returned NaN.
    """
    results = {}
    for threads in (64, 256, 512):
        solver, _, state = _sparse_ladder_run(
            device,
            steps=10,
            overrides={**_SPARSE_DIRECT, "closure_ds_threads": threads},
            units=12,
            articulation_constraint_max=96,
        )
        buf = solver._closure_direct_sparse
        test.assertEqual(buf.threads, threads)
        test.assertGreater(buf.QW, 1)  # a level runs as one supernode with the whole block
        qd = state.joint_qd.numpy()
        test.assertTrue(np.all(np.isfinite(qd)), msg=f"{threads} threads")
        results[threads] = qd
    for threads in (64, 256):
        np.testing.assert_allclose(results[threads], results[512], rtol=0.0, atol=1.0e-5)


def test_sparse_direct_closure_solve_sizes_shared_memory_from_the_device(test, device):
    """The solve block's shared memory follows the device's per-block limit, not a fixed 97 KiB.

    With the reported limit just above the factor's footprint plus Warp's 2 KiB static reservation, ``L`` stays in
    shared memory; 4 bytes less moves it to global memory with the same steps; a limit too small for even the solve's
    vectors raises at construction instead of failing to launch. The articulated-body mass solve keeps the Cholesky
    triangular solve's own shared-memory check out of the way.
    """
    from newton._src.solvers.steel import closure_direct_sparse  # noqa: PLC0415

    dev = wp.get_device(device)
    run = functools.partial(
        _sparse_ladder_run,
        device,
        units=12,
        articulation_constraint_max=96,
        overrides={**_SPARSE_DIRECT, "mass_solve": "articulated_body"},
    )
    solver, _, reference = run(steps=5)
    buf = solver._closure_direct_sparse
    test.assertEqual(buf.smem_limit, dev.max_shared_memory_per_block - closure_direct_sparse.WARP_STATIC_SMEM)
    test.assertTrue(buf.smem_L)
    fits = buf.smem_bytes + closure_direct_sparse.WARP_STATIC_SMEM
    for limit, in_smem in ((fits, True), (fits - 4, False)):
        with mock.patch.object(dev, "max_shared_memory_per_block", limit):
            solver, _, state = run(steps=5)
        test.assertEqual(solver._closure_direct_sparse.smem_L, in_smem)
        test.assertLessEqual(solver._closure_direct_sparse.smem_bytes, limit - closure_direct_sparse.WARP_STATIC_SMEM)
        np.testing.assert_allclose(state.joint_qd.numpy(), reference.joint_qd.numpy(), rtol=0.0, atol=1.0e-6)
    with mock.patch.object(dev, "max_shared_memory_per_block", 4096):
        with test.assertRaisesRegex(ValueError, "shared memory"):
            run(steps=1)


def _build_scissor_linkage(device, units, angle=0.0, worlds=1):
    """A planar scissor linkage (lazy tongs) of ``units`` crossed bar pairs on a free root, without gravity.

    Bars are 0.1 m long (0.1 kg, thin-rod inertia) at ``angle`` [rad] to the x axis; ``angle = 0`` is the flat, fully
    extended pose. Bar A of unit 0 is the free root; the tree runs along the bars' ends (A_i carries B_(i+1), B_i carries
    A_(i+1)) and the centre pivots of units 1 to ``units - 1`` are the revolute closures: ``6 + 2 * units - 1`` tree
    DOFs and ``units - 1`` closures (29 DOFs and 11 closures for 12 units). ``worlds`` copies sit 3 m apart.
    """
    b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    inertia = wp.mat33(np.diag([1.0e-6, 8.4e-5, 8.4e-5]))
    qa = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), angle)
    qb = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), -angle)
    step = 0.1 * np.cos(angle)
    bars = [
        [
            b.add_link(xform=wp.transform(wp.vec3((i + 0.5) * step, 0.0, 0.0), q), mass=0.1, inertia=inertia)
            for q in (qa, qb)
        ]
        for i in range(units)
    ]

    def hinge(parent, child, x_parent, x_child, q_parent, q_child):
        return b.add_joint_revolute(
            parent,
            child,
            axis=wp.vec3(0.0, 0.0, 1.0),
            parent_xform=wp.transform(wp.vec3(x_parent, 0.0, 0.0), wp.quat_inverse(q_parent)),
            child_xform=wp.transform(wp.vec3(x_child, 0.0, 0.0), wp.quat_inverse(q_child)),
        )

    joints = [b.add_joint_free(bars[0][0]), hinge(bars[0][0], bars[0][1], 0.0, 0.0, qa, qb)]
    for i in range(units - 1):
        joints.append(hinge(bars[i][0], bars[i + 1][1], 0.05, -0.05, qa, qb))
        joints.append(hinge(bars[i][1], bars[i + 1][0], 0.05, -0.05, qb, qa))
    b.add_articulation(joints)
    for i in range(1, units):
        hinge(bars[i][0], bars[i][1], 0.0, 0.0, qa, qb)
    if worlds > 1:
        scene = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        scene.replicate(b, worlds, spacing=(3.0, 3.0, 0.0))
        b = scene
    return b.finalize(device=device)


def _scissor_closure_gaps(model, body_q):
    """Every loop joint's anchor gap [m], from ``body_q`` in float64 (the linkage stays within 2 m of the origin)."""
    q = np.asarray(body_q, dtype=np.float64)
    X_p, X_c = model.joint_X_p.numpy().astype(np.float64), model.joint_X_c.numpy().astype(np.float64)
    parent, child, art = model.joint_parent.numpy(), model.joint_child.numpy(), model.joint_articulation.numpy()

    def point(body, x):
        r = np.asarray(wp.quat_to_matrix(wp.quat(*q[body, 3:])), dtype=np.float64).reshape(3, 3)
        return q[body, :3] + r @ x[:3]

    return np.array(
        [
            np.linalg.norm(point(parent[j], X_p[j]) - point(child[j], X_c[j]))
            for j in range(model.joint_count)
            if art[j] < 0
        ]
    )


def _scissor_run(device, units, steps, eps=1.0e-3, speed=0.0, angle=0.0, overrides=None, capture=None):
    """Step the scissor linkage on the sparse direct solve from joint speeds up to ``speed`` [rad/s or m/s]."""
    from newton._src.solvers.steel import closure_direct_sparse  # noqa: PLC0415

    model = _build_scissor_linkage(device, units, angle)
    with kernel_overrides({"closure_direct_factor": "sparse", "closure_direct_eps": eps, **(overrides or {})}):
        solver = SolverSteel(model, iterations=2, update_mass_matrix_interval=1, articulation_constraint_max=8 * units)
    state_0, state_1 = model.state(), model.state()
    if speed:
        qd = np.random.default_rng(0).uniform(-speed, speed, model.joint_dof_count).astype(np.float32)
        state_0.joint_qd.assign(qd)
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    control = model.control()
    original = closure_direct_sparse.launch_solve

    def wrapped(s, rhs, n, dt):
        if capture is not None and not capture:
            capture["v_hat"] = s._v_out.numpy().copy()
        original(s, rhs, n, dt)
        if capture is not None and "v" not in capture:
            buf = s._closure_direct_sparse
            for name in ("Jw", "qrow", "Ha"):
                capture[name] = getattr(buf, name).numpy().copy()
            capture["v"] = s._v_out.numpy().copy()
            capture["dofidx"] = s._world_dof_indices.numpy().copy()

    gaps = []
    with mock.patch.object(closure_direct_sparse, "launch_solve", wrapped):
        for _ in range(steps):
            solver.step(state_0, state_1, control, None, 1.0 / 120.0)
            state_0, state_1 = state_1, state_0
            body_q = state_0.body_q.numpy()
            gaps.append(_scissor_closure_gaps(model, body_q).max() if np.all(np.isfinite(body_q)) else np.inf)
    return solver, model, state_0, np.asarray(gaps)


def _scissor_float64_step(solver, cap, shift=0.0, world=0):
    """Velocity change of one sparse direct solve (one solve plus one refinement) from a float64 dense solve.

    ``K = H + J^T W J`` is rebuilt from the solve's own rows and mass matrix; ``shift`` adds ``shift * K_jj`` to the
    factored matrix and to the refinement's proximal term, as the solve does after a pivot at the floor.
    """
    buf = solver._closure_direct_sparse
    plan, D, KL, MAXR, KJ = buf.plan, buf.D, buf.KL, buf.MAXR, buf.KJ
    sup_dof, sup_count = buf.sup_dof.numpy().reshape(KL, KJ), buf.sup_count.numpy()
    rows_local = buf.rows_local.numpy()
    Ha = cap["Ha"][world].astype(np.float64)
    H = np.zeros((D, D))
    for d in range(D):
        for k in range(int(plan.na[d])):
            a = int(plan.ancestors[d, k])
            H[d, a] = H[a, d] = Ha[d, k]
    Jt = cap["Jw"][world].astype(np.float64).reshape(KL, MAXR, KJ)
    q = cap["qrow"][world].astype(np.float64).reshape(KL, MAXR)
    K, g0 = H.copy(), np.zeros(D)
    for k in range(KL):
        for r in range(rows_local[k]):
            j = np.zeros(D)
            j[sup_dof[k, : sup_count[k]]] = Jt[k, r, : sup_count[k]]
            K += np.outer(j, j)
            g0 -= j * q[k, r]
    prox = H + shift * np.diag(np.diag(K))
    Ks = K + shift * np.diag(np.diag(K))
    d1 = np.linalg.solve(Ks, g0)
    return np.linalg.solve(Ks, g0 + prox @ d1)


def test_sparse_direct_closure_solve_refactors_a_flat_scissor(test, device):
    """A 12-unit scissor linkage at its flat pose stays finite and holds its closures (jaredmejia's case).

    Flat, the linkage's opening mode moves no centre of mass to first order, so ``K``'s pivot along it is about 8e-7
    of its diagonal at ``eps = 1e-3``, a few float32 ulp. Float32 rounding drove such pivots negative and their 1e-30
    floor gave NaN velocities on the first step (status 19). Such a world is now factored again with
    ``closure_direct_pivot_shift * K_jj`` added to the diagonal: its velocities match a float64 solve of that shifted
    system, its closure gaps stay at float32 rounding, and no pivot fails after the shift.
    """
    solver, model, state, gaps = _scissor_run(device, units=12, steps=30)
    test.assertEqual(model.joint_dof_count - (12 - 1), 29)  # tree DOFs (the closures carry their own DOFs)
    status = solver._closure_direct_sparse.status.numpy()
    test.assertGreater(status[0], 0)  # the shifted refactor ran
    test.assertEqual(status[2], 0)  # and no pivot failed after it
    test.assertTrue(np.all(np.isfinite(state.joint_qd.numpy())))
    test.assertLess(gaps.max(), 1.0e-6)
    # At rest the solve has nothing to correct; from joint speeds of 0.1 rad/s, compare one shifted solve.
    cap = {}
    solver, _, _, _ = _scissor_run(device, units=12, steps=1, speed=0.1, capture=cap)
    test.assertGreater(solver._closure_direct_sparse.status.numpy()[0], 0)
    dofs = cap["dofidx"][0]
    d_ref = _scissor_float64_step(solver, cap, shift=solver._closure_direct_pivot_shift)
    d_gpu = cap["v"][dofs].astype(np.float64) - cap["v_hat"][dofs].astype(np.float64)
    test.assertLess(np.linalg.norm(d_gpu - d_ref) / np.linalg.norm(d_ref), 1.0e-2)


def test_sparse_direct_closure_solve_keeps_moving_scissors_finite(test, device):
    """Scissor linkages of 6 to 16 units leaving the flat pose stay finite and hold their closures.

    At rest the 10-unit linkage at ``eps = 1e-3`` and the 12-unit one at ``1e-2`` factored, but from joint speeds of
    0.1 rad/s they went NaN within 22 steps (the 10-unit one threw its bars kilometres away on its first step). The first step closes the gaps
    the random speeds open (up to about 2e-5 m; a 256-iteration serial sweep leaves 9e-6 m), the last ones are
    below 3e-6 m.
    """
    cases = [(units, 1.0e-3) for units in (6, 8, 10, 12, 14, 16)] + [(10, 1.0e-2), (12, 1.0e-2)]
    for units, eps in cases:
        with test.subTest(units=units, eps=eps):
            solver, _, state, gaps = _scissor_run(device, units=units, steps=30, eps=eps, speed=0.1)
            test.assertTrue(np.all(np.isfinite(state.joint_qd.numpy())))
            test.assertEqual(solver._closure_direct_sparse.status.numpy()[2], 0)
            test.assertLess(gaps.max(), 5.0e-5)
            test.assertLess(gaps[-1], 5.0e-6)


def test_sparse_direct_closure_solve_keeps_folded_scissors_unshifted(test, device):
    """A partly folded scissor linkage (bars at 45 deg) factors without the shift and matches a float64 solve.

    Away from the flat pose the opening mode carries the bars' centres, its pivot is about 2% of ``K_jj``, and the
    solve takes the plain factor, as before the pivot floor. The tolerance is float32's on this ``K`` (condition number
    about 1.5e6).
    """
    cap = {}
    solver, _, _, gaps = _scissor_run(device, units=12, steps=10, speed=0.1, angle=np.pi / 4.0, capture=cap)
    np.testing.assert_array_equal(solver._closure_direct_sparse.status.numpy()[[0, 2]], 0)
    test.assertLess(gaps.max(), 1.0e-5)
    dofs = cap["dofidx"][0]
    d_ref = _scissor_float64_step(solver, cap)
    d_gpu = cap["v"][dofs].astype(np.float64) - cap["v_hat"][dofs].astype(np.float64)
    test.assertLess(np.linalg.norm(d_gpu - d_ref) / np.linalg.norm(d_ref), 2.0e-2)


def test_sparse_direct_closure_solve_rejects_mimic_rows(test, device):
    """A MuJoCo joint equality or a joint-owned mimic on the closure ladder raises without the elim compact rows that
    sweep it (instead of being dropped)."""
    for kind in ("equality", "joint_mimic"):
        with test.subTest(kind=kind):
            template = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
            _add_closure_ladder(template, units=2)
            # Joint 0 is the first spine hinge, joint 5 the second one.
            if kind == "equality":
                newton.solvers.mujoco.add_equality_joint(template, 5, 0, polycoef=(0.1, 0.75))
            else:
                template.set_joint_mimic(5, 0, coeffs=(0.1, 0.75))
            builder = newton.ModelBuilder()
            builder.replicate(
                template, 2, xforms=[wp.transform(wp.vec3(x, 0.0, 0.0), wp.quat_identity()) for x in (0.0, 1.0)]
            )
            model = builder.finalize(device=device)
            with kernel_overrides(_SPARSE_DIRECT), test.assertRaisesRegex(NotImplementedError, "mimic rows"):
                SolverSteel(model, iterations=2, update_mass_matrix_interval=1)


_SPARSE_ELIM = {
    **_SPARSE_DIRECT,
    "closure_direct_eps": 1.0e-4,
    "closure_direct_contacts": "elim",
    "closure_direct_contact_sweeps": 64,
}


def _build_landing_four_bar(device, worlds=2, heights=None, adhesion=0.0, flap_mimic=False):
    """A free-floating four-bar (base, two cranks, coupler, one BALL closure) that lands on four feet.

    The cranks carry stiff, damped drives, so the mechanism comes to rest; it starts tilted with its parallelogram
    sheared, so the feet touch down one after another. ``heights`` [m] raises each world's start (default 0). A
    positive ``adhesion`` [N] is the ground's ``steel:adhesion``. ``flap_mimic`` adds a flap hinged on the base whose
    angle a joint equality (a mimic row that ``model.mujoco.equality_constraint_enabled`` can disable) holds at half
    the first crank's.
    """
    template = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    if adhesion:
        SolverSteel.register_custom_attributes(template)
    base = template.add_link(mass=1.0, inertia=wp.mat33(np.diag([0.002, 0.014, 0.014])))
    joints = [template.add_joint_free(base, parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.3), wp.quat_identity()))]
    cranks = []
    for x in (-0.15, 0.15):
        crank = template.add_link(mass=0.2, inertia=wp.mat33(np.eye(3) * 1.0e-3))
        joints.append(
            template.add_joint_revolute(
                base,
                crank,
                axis=wp.vec3(0.0, 1.0, 0.0),
                parent_xform=wp.transform(wp.vec3(x, 0.0, 0.0), wp.quat_identity()),
                child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()),
                target_ke=20.0,
                target_kd=2.0,
            )
        )
        cranks.append(crank)
    coupler = template.add_link(mass=0.3, inertia=wp.mat33(np.eye(3) * 2.0e-3))
    joints.append(
        template.add_joint_revolute(
            cranks[0],
            coupler,
            axis=wp.vec3(0.0, 1.0, 0.0),
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, -0.1), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(-0.15, 0.0, 0.0), wp.quat_identity()),
        )
    )
    if flap_mimic:
        flap = template.add_link(mass=0.1, inertia=wp.mat33(np.eye(3) * 2.0e-4))
        joints.append(
            template.add_joint_revolute(
                base,
                flap,
                axis=wp.vec3(0.0, 1.0, 0.0),
                parent_xform=wp.transform(wp.vec3(0.0, 0.08, 0.0), wp.quat_identity()),
                child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.05), wp.quat_identity()),
            )
        )
        newton.solvers.mujoco.add_equality_joint(template, joints[-1], joints[1], polycoef=(0.0, 0.5))
    template.add_articulation(joints)
    template.add_joint_ball(
        coupler,
        cranks[1],
        parent_xform=wp.transform(wp.vec3(0.15, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, -0.1), wp.quat_identity()),
    )
    cfg = newton.ModelBuilder.ShapeConfig(density=0.0, mu=0.5, gap=0.01)
    for x in (-0.15, 0.15):
        for y in (-0.05, 0.05):
            template.add_shape_sphere(
                coupler, xform=wp.transform(wp.vec3(x, y, -0.02), wp.quat_identity()), radius=0.03, cfg=cfg
            )
    builder = newton.ModelBuilder()
    if adhesion:
        SolverSteel.register_custom_attributes(builder)
    builder.replicate(template, worlds, spacing=(1.0, 0.0, 0.0))
    ground = builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.5, gap=0.01))
    model = builder.finalize(device=device)
    if adhesion:
        values = model.steel.adhesion.numpy()
        values[ground] = adhesion
        model.steel.adhesion.assign(values)
    # Tilt each base and shear its parallelogram (joint coordinates are relative to the free joint's parent frame).
    q, q_start = model.joint_q.numpy(), model.joint_q_start.numpy()
    tilt = np.array(wp.quat_from_axis_angle(wp.normalize(wp.vec3(0.4, 1.0, 0.0)), 0.35))
    for w, j in enumerate(np.flatnonzero(model.joint_type.numpy() == newton.JointType.FREE)):
        q[q_start[j] : q_start[j] + 3] = 0.0
        q[q_start[j] + 2] = heights[w] if heights is not None else 0.0
        q[q_start[j] + 3 : q_start[j] + 7] = tilt
        q[q_start[j] + 7 : q_start[j] + 9] = 0.4
        if flap_mimic:
            q[q_start[j] + 10] = 0.2  # the flap on its mimic
    model.joint_q.assign(q)
    return model


def _four_bar_drop(
    device,
    overrides,
    iterations,
    steps=240,
    rest=40,
    worlds=2,
    heights=None,
    nesterov_momentum=None,
    contact_warmstart=False,
    model_setup=None,
    compliance=None,
    adhesion=0.0,
    **solver_kwargs,
):
    """Drop the floating four-bar; return the solver, the body origins [m] per step and the resting impulses.

    Per world: ``"contact"`` the last step's normal rows; ``"closure"`` the loop-closure rows and ``"parent_f"`` the
    ``body_parent_f`` [N, N m], each the median over the last ``rest`` steps. The loop is planar, so its out-of-plane
    closure row is nearly redundant with the hinges and a single step can carry an indeterminate self-stress.
    ``model_setup`` edits the model before the solver is built. ``compliance`` (stiffness [N/m], damping [N s/m])
    makes every contact compliant (``contact_compliance``); ``adhesion`` [N] is the ground's ``steel:adhesion``;
    ``solver_kwargs`` go to the solver.
    """
    model = _build_landing_four_bar(device, worlds, heights, adhesion)
    if model_setup is not None:
        model_setup(model)
    if compliance is not None:
        solver_kwargs.update(contact_compliance=True, friction_anchor_beta=0.0)
    with kernel_overrides(overrides):
        solver = SolverSteel(
            model,
            iterations=iterations,
            update_mass_matrix_interval=1,
            articulation_constraint_max=256,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            nesterov_momentum=nesterov_momentum,
            contact_warmstart=contact_warmstart,
            **solver_kwargs,
        )
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    control = model.control()
    pipe = newton.CollisionPipeline(model, contact_matching="latest" if contact_warmstart else "disabled")
    contacts = pipe.contacts()
    if compliance is not None:
        for name in ("rigid_contact_stiffness", "rigid_contact_damping", "rigid_contact_friction"):
            setattr(contacts, name, wp.zeros(contacts.rigid_contact_max, dtype=float, device=model.device))
    observables = solver.observables({SolverSteel.ObservableKind.BODY_PARENT_F}, contacts=contacts)
    trajectory, closure, parent_f = [], [], []
    for step in range(steps):
        state_0.clear_forces()
        pipe.collide(state_0, contacts)
        if compliance is not None:
            contacts.rigid_contact_stiffness.fill_(compliance[0])
            contacts.rigid_contact_damping.fill_(compliance[1])
            contacts.rigid_contact_friction.fill_(1.0)
        solver.step(state_0, state_1, control, contacts, 1.0 / 120.0, observables=observables)
        state_0, state_1 = state_1, state_0
        trajectory.append(state_0.body_q.numpy()[:, :3].copy())
        if step >= steps - rest:
            rows, types, impulses = solver._constraint_count.numpy(), solver._row_type.numpy(), solver._impulses.numpy()
            closure.append(
                [impulses[w, : rows[w]][types[w, : rows[w]] == PGS_CONSTRAINT_TYPE_CONNECT] for w in range(len(rows))]
            )
            parent_f.append(observables.body_parent_f.numpy())
    last = {
        "contact": [
            impulses[w, : rows[w]][types[w, : rows[w]] == PGS_CONSTRAINT_TYPE_CONTACT] for w in range(len(rows))
        ],
        "closure": list(np.median(np.asarray(closure), axis=0)),
        "parent_f": np.median(np.asarray(parent_f), axis=0),
    }
    return solver, np.asarray(trajectory), last


def test_sparse_direct_contact_elim_matches_the_serial_sweep(test, device):
    """elim: a looped mechanism landing on the ground follows the converged serial sweep and rests on every foot.

    The serial sweep at 256 iterations solves closure and contact rows together; elim solves the closures directly and
    sweeps the contact rows with responses through the closure factor, refined once (the default
    ``closure_direct_contact_refinements``) so that the closures hold while the contacts push on them. Through the landing
    the body origins agree to 2 mm (the serial sweep at 64 iterations is 0.5 mm off) and at rest to 0.3 mm (on an RTX
    PRO 6000 with Warp 1.20.0, landing / rest: 0.58 / 0.12 mm on the dense solve, while float32 summation order alone
    moves the rest pose up to 0.18 mm between the dense and block solves; a landing's largest deviation
    depends on when each foot touches down, and the rest pose on how the feet landed, which
    :func:`test_sparse_direct_contact_elim_refined_responses_follow_the_serial_sweep_per_step` avoids). Unrefined
    responses let each closure give like a spring of compliance about ``closure_direct_eps = 1e-4`` and rest 0.11 mm
    off (about 1 mm at ``1e-3``, where one refinement gives 0.002 mm). The four feet share the weight
    indeterminately, so only their total impulse is compared (to 2%), and every foot must carry load: every contact
    row of every world is solved, including the first one past the closure rows. At rest the closure rows' impulses
    (1%) and ``body_parent_f`` (5%), medians over the resting steps, match too: they carry the closure's reaction to
    the contact impulses.
    """
    _, serial, serial_last = _four_bar_drop(device, {}, iterations=256)
    solver, elim, elim_last = _four_bar_drop(device, _SPARSE_ELIM, iterations=2)
    buf = solver._closure_direct_sparse
    np.testing.assert_array_equal(buf.status.numpy(), 0)
    deviation = np.linalg.norm(elim - serial, axis=2).max(axis=1)
    test.assertLess(deviation.max(), 2.0e-3)
    test.assertLess(deviation[-1], 3.0e-4)
    for w, (a, b) in enumerate(zip(elim_last["contact"], serial_last["contact"], strict=True)):
        test.assertEqual(len(a), 4, msg=f"world {w}")
        test.assertTrue(np.all(a > 0.0), msg=f"world {w}: {a}")
        test.assertAlmostEqual(a.sum(), b.sum(), delta=2.0e-2 * b.sum(), msg=f"world {w}")
    # At rest the feet load the closure: the contact impulses' share on the closure rows must reach their impulses
    # and the parent wrenches (without it the closure impulses are ~1e-4 of the serial ones).
    for w, (a, b) in enumerate(zip(elim_last["closure"], serial_last["closure"], strict=True)):
        test.assertLess(np.linalg.norm(a - b), 1.0e-2 * np.linalg.norm(b), msg=f"world {w}: {a} vs {b}")
    f_elim, f_serial = elim_last["parent_f"], serial_last["parent_f"]
    test.assertLess(np.linalg.norm(f_elim - f_serial), 5.0e-2 * np.linalg.norm(f_serial))


_LANDING_STATE_FIELDS = ("joint_q", "joint_qd", "body_q", "body_qd")


def _four_bar_landing_steps(
    device,
    overrides,
    starts=None,
    steps=240,
    nesterov_momentum=None,
    iterations=2,
    loads=None,
    build=None,
    row_impulses=None,
    **kwargs,
):
    """Record the landing of :func:`_build_landing_four_bar`, or take one step from each of its recorded states.

    Without ``starts``, the landing is stepped and the state each step starts from is recorded: joint and body
    coordinates and velocities, and the friction patches' carried history (anchors, tangent impulses, previous body
    poses), the only solver state that crosses steps here (elim has no contact warm start, and the mass matrix is
    refreshed every step). With ``starts``, each recorded state is restored and stepped once; contacts are regenerated
    from it by a run-to-run deterministic pipeline, so a step depends only on the state it starts from. A ``loads``
    list receives each step's loop-closure impulses (both worlds, concatenated) and ``body_parent_f`` [N, N m]; a
    ``row_impulses`` list each step's row types and impulses [N s or N m s], one pair per world.
    Returns the solver, the recorded states and ``joint_qd`` [rad/s or m/s, depending on joint type] after each step.
    ``build`` replaces the scene (two worlds), ``kwargs`` go to the solver.
    """
    model = (build or _build_landing_four_bar)(device)
    with kernel_overrides(overrides):
        solver = SolverSteel(
            model,
            iterations=iterations,
            update_mass_matrix_interval=1,
            articulation_constraint_max=256,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            nesterov_momentum=nesterov_momentum,
            **kwargs,
        )
    patches = solver._friction_patches
    history = [getattr(patches.previous, name) for name in sorted(_CARRIED_HISTORY_FIELDS)] + [patches.previous_q]
    pipe = newton.CollisionPipeline(model, deterministic=wp.DeterministicMode.RUN_TO_RUN)
    contacts = pipe.contacts()
    observables = None
    if loads is not None:
        observables = solver.observables({SolverSteel.ObservableKind.BODY_PARENT_F}, contacts=contacts)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    record = starts is None
    if record:
        newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
        starts = []
    joint_qd = []
    for step in range(steps):
        state = [getattr(state_0, name) for name in _LANDING_STATE_FIELDS] + history
        if record:
            starts.append([a.numpy() for a in state])
        else:
            for a, saved in zip(state, starts[step], strict=True):
                a.assign(saved)
        state_0.clear_forces()
        pipe.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, 1.0 / 120.0, observables=observables)
        joint_qd.append(state_1.joint_qd.numpy())
        if loads is not None:
            rows, types, impulses = solver._constraint_count.numpy(), solver._row_type.numpy(), solver._impulses.numpy()
            closure = [impulses[w, : rows[w]][types[w, : rows[w]] == PGS_CONSTRAINT_TYPE_CONNECT] for w in range(2)]
            loads.append((np.concatenate(closure), observables.body_parent_f.numpy()))
        if row_impulses is not None:
            rows, types, values = solver._constraint_count.numpy(), solver._row_type.numpy(), solver._impulses.numpy()
            row_impulses.append([(types[w, : rows[w]], values[w, : rows[w]]) for w in range(len(rows))])
        if record:
            state_0, state_1 = state_1, state_0
    if solver._closure_direct_sparse is not None:
        np.testing.assert_array_equal(solver._closure_direct_sparse.status.numpy(), 0)
    return solver, starts, np.asarray(joint_qd)


def test_sparse_direct_contact_elim_refined_responses_follow_the_serial_sweep_per_step(test, device):
    """elim with refined contact responses: each step of the four-bar landing follows the serial sweep, loads included.

    The landing of :func:`test_sparse_direct_contact_elim_matches_the_serial_sweep` is recorded with the serial sweep
    at 256 iterations, which solves closure and contact rows together. From every recorded state one step is taken with
    elim (256 contact sweeps, converged) on the dense and on the block solve, and compared with the serial step from the
    same state, so each step measures how the two solves differ, without the trajectories' drift. Over the last 120
    steps, at rest on four feet, the largest ``joint_qd`` error per step must average below 1e-5, the closure impulses
    below 3e-4 of the serial ones and ``body_parent_f`` below 5e-4, relative per step. On an RTX PRO 6000 with Warp
    1.20.0 they are 9.7e-7, 1.3e-4 and 2.2e-4 on the dense solve and 9.7e-7, 1.2e-4 and 2.0e-4 on the block solve,
    float32 rounding of the closure rows' ``W J_c`` (``W ~ 1 / eps``) applied to the contact push. Without refinements
    the contact responses see each closure as a spring of compliance about ``closure_direct_eps``: 2.0e-4, 7.7e-4 and
    4.7e-4. With refined responses but the closure rows' share of the contact push taken from the velocity change, as
    unrefined responses allow, the velocities are right (9.7e-7) but the closure impulses and parent forces are off by
    about their own size (1.0 and 1.2).
    """
    serial_loads = []
    _, starts, serial = _four_bar_landing_steps(device, {}, iterations=256, loads=serial_loads)
    rest = slice(120, None)
    for name, overrides in (("dense", {}), ("block", {"closure_direct_dense_max_dofs": 0})):
        loads = []
        solver, _, joint_qd = _four_bar_landing_steps(
            device, {**_SPARSE_ELIM, "closure_direct_contact_sweeps": 256, **overrides}, starts, loads=loads
        )
        buf = solver._closure_direct_sparse
        test.assertEqual(buf.dense, name == "dense")
        test.assertGreater(buf.refine, 0)
        velocity = np.abs(joint_qd - serial).max(axis=1)[rest].mean()
        closure, parent_f = (
            np.mean(
                [
                    np.linalg.norm(a[k] - b[k]) / np.linalg.norm(b[k])
                    for a, b in zip(loads[rest], serial_loads[rest], strict=True)
                ]
            )
            for k in (0, 1)
        )
        msg = f"{name}: joint_qd {velocity:.3g}, closure {closure:.3g}, body_parent_f {parent_f:.3g}"
        test.assertLess(velocity, 1.0e-5, msg=msg)
        test.assertLess(closure, 3.0e-4, msg=msg)
        test.assertLess(parent_f, 5.0e-4, msg=msg)


def test_sparse_direct_contact_elim_with_nesterov_converges_faster_per_step(test, device):
    """elim with ``nesterov_momentum=True``: the accelerated compact sweep converges faster, step by step.

    The four-bar landing of :func:`test_sparse_direct_contact_elim_matches_the_serial_sweep` is recorded with 256
    contact sweeps. From every recorded state one step is taken with 8 and with 16 sweeps, and its ``joint_qd`` is
    compared with the 256-sweep step from the same state, so each step measures the sweep's convergence alone (whole
    trajectories also measure when the feet touch down, which a tiny early difference shifts). Per step the error is
    the largest over the DOFs; its mean over the landing with momentum must stay below 0.6x the plain sweep's at 8
    sweeps and 0.25x at 16, and at 256 sweeps momentum must reach the plain sweep's fixed point within 1e-3. On an RTX
    PRO 6000 with Warp 1.19.0, 1.20.0 and a 1.20 dev build, on both the dense and the block solve, the ratios are
    0.39-0.40 and 0.10-0.11 and the fixed points agree within 1.7e-4. A momentum step lost from the kernel gives ratios
    of exactly 1; extrapolating the velocity image but not the impulses gives 1.5-1.6 at 16 sweeps and stays 0.14 off
    at 256. Two worlds per warp keep their own momentum history and land where one world per warp does, and every
    foot carries load.
    """
    converged = {**_SPARSE_ELIM, "closure_direct_contact_sweeps": 256}
    _, starts, recorded = _four_bar_landing_steps(device, converged)

    def one_step_each(sweeps, nesterov):
        overrides = {**_SPARSE_ELIM, "closure_direct_contact_sweeps": sweeps}
        solver, _, joint_qd = _four_bar_landing_steps(device, overrides, starts, nesterov_momentum=nesterov)
        test.assertEqual(solver._nesterov_momentum, nesterov)
        return joint_qd

    # Stepped from the restored states in reverse order, the converged steps repeat the recorded ones exactly: nothing
    # but the restored state carries over between steps.
    _, _, reference = _four_bar_landing_steps(device, converged, starts[::-1], nesterov_momentum=False)
    reference = reference[::-1]
    np.testing.assert_array_equal(reference, recorded)

    def mean_error(joint_qd):  # the largest DOF error of each step, averaged over the steps
        return np.abs(joint_qd - reference).max(axis=1).mean()

    for sweeps, ratio in ((8, 0.6), (16, 0.25)):
        plain, accelerated = mean_error(one_step_each(sweeps, False)), mean_error(one_step_each(sweeps, True))
        test.assertLess(accelerated, ratio * plain, msg=f"{sweeps} sweeps: {accelerated:.3g} vs plain {plain:.3g}")
    np.testing.assert_allclose(one_step_each(256, True), reference, rtol=0.0, atol=1.0e-3)

    def landing(g):
        overrides = {**_SPARSE_ELIM, "closure_direct_contact_sweeps": 8, "closure_compact_worlds_per_warp": g}
        solver, bodies, last = _four_bar_drop(device, overrides, iterations=2, nesterov_momentum=True)
        np.testing.assert_array_equal(solver._closure_direct_sparse.status.numpy(), 0)
        return bodies, last

    bodies, last = landing(1)
    for w, a in enumerate(last["contact"]):
        test.assertEqual(len(a), 4, msg=f"world {w}")
        test.assertTrue(np.all(a > 0.0), msg=f"world {w}: {a}")
    packed, _ = landing(2)
    np.testing.assert_allclose(packed, bodies, rtol=0.0, atol=1.0e-6)


_SPARSE_SWEEP = {**_SPARSE_ELIM, "closure_direct_contacts": "sweep"}


def _assert_landing_matches(test, bodies, last, serial, serial_last, landing_tol, rest_tol, impulses=True):
    """The four-bar landing against the serial sweep: body origins, loaded feet, and with ``impulses`` the resting
    closure impulses and parent wrenches."""
    deviation = np.linalg.norm(bodies - serial, axis=2).max(axis=1)
    test.assertLess(deviation.max(), landing_tol)
    test.assertLess(deviation[-1], rest_tol)
    for w, (a, b) in enumerate(zip(last["contact"], serial_last["contact"], strict=True)):
        test.assertEqual(len(a), 4, msg=f"world {w}")
        test.assertTrue(np.all(a > 0.0), msg=f"world {w}: {a}")
        test.assertAlmostEqual(a.sum(), b.sum(), delta=2.0e-2 * b.sum(), msg=f"world {w}")
    if not impulses:
        return
    for w, (a, b) in enumerate(zip(last["closure"], serial_last["closure"], strict=True)):
        test.assertLess(np.linalg.norm(a - b), 1.0e-2 * np.linalg.norm(b), msg=f"world {w}: {a} vs {b}")
    f, f_serial = last["parent_f"], serial_last["parent_f"]
    test.assertLess(np.linalg.norm(f - f_serial), 5.0e-2 * np.linalg.norm(f_serial))


def test_sparse_direct_contact_sweep_matches_the_serial_sweep(test, device):
    """sweep: Steel's regular row sweep with the mechanism's responses through the closure factor lands the four-bar.

    ``closure_direct_contacts="sweep"`` builds the contact rows with the regular builders and sweeps them with the
    regular kernel, skipping the factored closure rows; only the mechanism's block of each response is ``K^-1 J^T``.
    Against 256 serial iterations it meets elim's bounds: plainly at 64 sweeps 2 mm through the landing, 0.2 mm at
    rest (the direct solve's regularization sag under the resting load, as in
    :func:`test_sparse_direct_contact_elim_matches_the_serial_sweep`; RTX PRO 6000 in the closure rows' eigenbasis:
    0.12 mm, elim 0.11 mm), every foot loaded, closure impulses to 1% and ``body_parent_f`` to 5%; with Nesterov
    momentum at 8 sweeps 0.6 mm / 0.2 mm (RTX PRO 6000: 0.36 mm / 0.09 mm dense, 0.33 / 0.07 mm block) and every foot
    loaded (the accelerated sweep's resting closure impulses carry a self-stress, with elim too). With contact warm start, which the compact sweep refuses, it follows the serial sweep with warm start: the
    seeded impulses' mechanism side is applied through the factor responses after the closure solve, which equals
    applying it through ``H^-1`` before.
    """
    _, serial, serial_last = _four_bar_drop(device, {}, iterations=256)
    for nesterov, sweeps, landing_tol, rest_tol in ((False, 64, 2.0e-3, 2.0e-4), (True, 8, 6.0e-4, 2.0e-4)):
        with test.subTest(nesterov=nesterov):
            overrides = {**_SPARSE_SWEEP, "closure_direct_contact_sweeps": sweeps}
            solver, bodies, last = _four_bar_drop(device, overrides, iterations=2, nesterov_momentum=nesterov)
            test.assertEqual(solver._nesterov_momentum, nesterov)
            np.testing.assert_array_equal(solver._closure_direct_sparse.status.numpy(), 0)
            # With momentum (as with elim's) the resting closure impulses carry a self-stress the plain sweep does not.
            _assert_landing_matches(test, bodies, last, serial, serial_last, landing_tol, rest_tol, not nesterov)
    with test.subTest(contact_warmstart=True):
        _, serial_ws, serial_ws_last = _four_bar_drop(device, {}, iterations=256, contact_warmstart=True)
        solver, bodies, last = _four_bar_drop(device, _SPARSE_SWEEP, iterations=2, contact_warmstart=True)
        np.testing.assert_array_equal(solver._closure_direct_sparse.status.numpy(), 0)
        _assert_landing_matches(test, bodies, last, serial_ws, serial_ws_last, 2.0e-3, 2.0e-4)
    if wp.get_device(device).is_cuda:
        with test.subTest(enable_sleeping=True):
            solver, bodies, last = _four_bar_drop(device, _SPARSE_SWEEP, iterations=2, enable_sleeping=True)
            test.assertTrue(solver._ds_sweep_kernel.uses_sleep_chunks)
            np.testing.assert_array_equal(solver._closure_direct_sparse.status.numpy(), 0)
            test.assertTrue(np.all(np.isfinite(bodies)))
            _assert_landing_matches(test, bodies, last, serial, serial_last, 2.0e-3, 2.0e-4)


def test_sparse_direct_contact_sweep_follows_the_serial_sweep_per_step(test, device):
    """sweep: each step beside a second articulation and a free box converges to the serial sweep's step.

    The four-bar lands with its right feet on the paddle of :func:`_build_landing_four_bar_with_paddle` (a second
    articulation with joint limits, outside the closure factor) and a box (a free rigid body) dropped on its plate.
    The landing is recorded with the serial sweep; from every recorded state one step is taken and compared with
    4,096 plain serial iterations from the same state, which solve the closure and the other rows together, so each
    step measures how the two solves differ, without the trajectories' drift or touchdown timing. Per step the error
    is the largest over the DOFs, averaged over the 160 steps. With 1,024 sweeps (converged) and the default
    refinement the step follows the serial one on the dense and the block solve, and so do the closure impulses and
    the mechanism links' ``body_parent_f`` (their share of the swept push comes from the iterates' sum); without
    refinement each closure gives like a spring of compliance about ``closure_direct_eps`` (1e-4 here) during the sweep,
    so even the converged step stays off. The paddle's hinge reaction is left out: the feet on the paddle and on the
    ground can squeeze it along x with any internal friction force, which neither solve determines (the sweep's
    converged split differs from the serial one by about 3.5 N, refined or not, while the velocities agree). The
    sweep converges: 256 sweeps are within 5% of 16 sweeps' distance from the converged step. RTX PRO 6000, Warp
    1.20.0, dense / block: refined 4.8e-5 / 5.0e-5 rad/s, closure impulses 2.2e-4 / 2.2e-4 relative; unrefined
    2.6e-4 / 2.6e-4 rad/s and 1.9e-3 / 1.9e-3; 16 sweeps 9.9e-3 rad/s from the converged step, 256 sweeps 1.0e-4.
    """
    model = _build_landing_four_bar_with_paddle(device)
    # The mechanism's non-root links (the root's FREE joint carries no load) in both worlds.
    links = np.flatnonzero(np.isin(np.arange(model.body_count) % (model.body_count // 2), (1, 2, 3)))
    plain = {
        "nesterov_momentum": False,
        "enable_joint_limits": True,
        "build": _build_landing_four_bar_with_paddle,
        "steps": 160,
    }
    _, starts, _ = _four_bar_landing_steps(device, {}, iterations=256, **plain)
    serial_loads = []
    _, _, serial = _four_bar_landing_steps(device, {}, starts, iterations=4096, loads=serial_loads, **plain)

    def per_step(overrides):
        loads = []
        solver, _, joint_qd = _four_bar_landing_steps(device, overrides, starts, loads=loads, **plain)
        return solver, joint_qd, loads

    def errors(joint_qd, loads, ref, ref_loads):
        velocity = np.abs(joint_qd - ref).max(axis=1).mean()
        closure = np.mean(
            [np.linalg.norm(a[0] - b[0]) / np.linalg.norm(b[0]) for a, b in zip(loads, ref_loads, strict=True)]
        )
        parent_f = np.mean(
            [
                np.linalg.norm(a[1][links] - b[1][links]) / np.linalg.norm(b[1][links])
                for a, b in zip(loads, ref_loads, strict=True)
            ]
        )
        return velocity, closure, parent_f

    converged = {**_SPARSE_SWEEP, "closure_direct_contact_sweeps": 1024}
    for name, solve in (("dense", {}), ("block", {"closure_direct_dense_max_dofs": 0})):
        with test.subTest(solve=name):
            solver, qd, loads = per_step({**converged, **solve})
            buf = solver._closure_direct_sparse
            test.assertEqual((buf.dense, buf.refine), (name == "dense", 1))
            velocity, closure, parent_f = errors(qd, loads, serial, serial_loads)
            _, qd0, loads0 = per_step({**converged, **solve, "closure_direct_contact_refinements": 0})
            velocity0, closure0, _ = errors(qd0, loads0, serial, serial_loads)
            sweeps = {**converged, **solve}
            far = errors(*per_step({**sweeps, "closure_direct_contact_sweeps": 16})[1:], qd, loads)[0]
            near = errors(*per_step({**sweeps, "closure_direct_contact_sweeps": 256})[1:], qd, loads)[0]
            msg = (
                f"{name}: joint_qd {velocity:.3g} (unrefined {velocity0:.3g}), closure {closure:.3g} (unrefined "
                f"{closure0:.3g}), body_parent_f {parent_f:.3g}; 16 / 256 sweeps from converged {far:.3g} / {near:.3g}"
            )
            test.assertLess(velocity, 1.0e-4, msg=msg)
            test.assertLess(velocity, 0.3 * velocity0, msg=msg)
            test.assertLess(closure, 5.0e-4, msg=msg)
            test.assertLess(closure, 0.2 * closure0, msg=msg)
            test.assertLess(parent_f, 2.0e-3, msg=msg)
            test.assertLess(far, 2.0e-2, msg=msg)
            test.assertLess(near, 5.0e-2 * far, msg=msg)


def test_sparse_direct_sweep_drive_rows_match_the_serial_sweep(test, device):
    """sweep: PGS drive rows (``drive_mode="rows"``) on the looped mechanism follow the serial sweep.

    A drive row's update is precomputed from its unit response, the row diagonal; on the mechanism that is
    ``J K^-1 J^T``, which the direct solve adds after the factor, so the descriptors are formed after it (formed from
    the stage-4 diagonal, the mechanism's drive rows saw no response and the four-bar ended 0.4 m off). Without the
    implicit drive terms on ``H``'s diagonal this planar loop's factor at eps 1e-4 meets pivots between 1e-5 and
    1e-4 of ``K_jj``, so the pivot floor is lowered to keep the pivot shift off. Against 256 serial iterations
    (RTX PRO 6000): 0.38 mm through the landing, 0.09 mm at rest. The row offset needs the factored rows first and
    refuses drive rows, which lead every world's rows.
    """
    _, serial, serial_last = _four_bar_drop(device, {}, iterations=256, drive_mode="rows")
    overrides = {**_SPARSE_SWEEP, "closure_direct_contact_sweeps": 64, "closure_direct_pivot_floor": 1.0e-5}
    solver, bodies, last = _four_bar_drop(device, overrides, iterations=2, drive_mode="rows")
    test.assertTrue(solver._has_drive_rows)
    np.testing.assert_array_equal(solver._closure_direct_sparse.status.numpy(), 0)
    _assert_landing_matches(test, bodies, last, serial, serial_last, 1.0e-3, 2.0e-4)
    model = _build_landing_four_bar(device)
    with (
        kernel_overrides({**_SPARSE_SWEEP, "closure_sweep_row_offset": True}),
        test.assertRaisesRegex(NotImplementedError, "closure_sweep_row_offset does not support drive_mode='rows'"),
    ):
        SolverSteel(model, iterations=2, articulation_constraint_max=256, drive_mode="rows")


def test_sparse_direct_sweep_drive_rows_keep_the_implicit_joint_damping(test, device):
    """sweep: with ``drive_mode="rows"`` the direct solve's ``H`` keeps the implicit passive joint damping.

    Whatever the drive mode, Steel adds ``dt * joint_damping`` to the mass matrix's diagonal and keeps
    ``-joint_damping * qd`` in the joint forces (linearly implicit damping); ``drive_mode="rows"`` only moves the
    drive's own ``h kd + h^2 ke`` into the rows. The direct solve added the diagonal only with augmented drives, so its
    mechanism took the damping explicitly and converged away from the serial sweep (the Robotiq P25 grasp 2.4 mm).
    Ten steps from the sheared start (the closure correction spins the hinges, no contact yet) with 0.5 N m s on each
    hinge, sweep 64 against 512 serial iterations (RTX PRO 6000): 1.3e-4 rad/s (block solve 3.6e-5); without the
    diagonal 0.139 rad/s.
    """

    def damp(model):
        damping = model.joint_damping.numpy()
        jt, ds = model.joint_type.numpy(), model.joint_qd_start.numpy()
        for j in np.flatnonzero(jt == newton.JointType.REVOLUTE):
            damping[ds[j]] = 0.5
        model.joint_damping.assign(damping)

    def run(overrides, iterations):
        model = _build_landing_four_bar(device, worlds=1)
        damp(model)
        with kernel_overrides(overrides):
            solver = SolverSteel(
                model,
                iterations=iterations,
                update_mass_matrix_interval=1,
                articulation_constraint_max=256,
                deterministic=wp.DeterministicMode.RUN_TO_RUN,
                drive_mode="rows",
            )
        state_0, state_1 = model.state(), model.state()
        newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
        for _ in range(10):
            state_0.clear_forces()
            solver.step(state_0, state_1, model.control(), None, 1.0 / 120.0)
            state_0, state_1 = state_1, state_0
        return solver, state_0.joint_qd.numpy()

    _, serial = run({}, 512)
    overrides = {**_SPARSE_SWEEP, "closure_direct_contact_sweeps": 64, "closure_direct_pivot_floor": 1.0e-5}
    solver, sweep = run(overrides, 2)
    test.assertTrue(solver._has_drive_rows)
    np.testing.assert_array_equal(solver._closure_direct_sparse.status.numpy(), 0)
    test.assertLess(np.abs(sweep - serial).max(), 1.0e-3 * np.abs(serial).max())


def _four_bar_velocity_limit_run(
    device, overrides, iterations, limit, closed=True, steps=240, velocity_limit_mode="releasable"
):
    """The landing four-bar with joint velocity limits [rad/s] on its hinges; ``closed`` starts the loop closed.

    Returns the solver, the body origins [m] per step, the largest hinge rate [rad/s] per step and the loop-closing
    ball joint's anchor gap [m] per step (largest over worlds).
    """
    model = _build_landing_four_bar(device)
    q, q_start = model.joint_q.numpy(), model.joint_q_start.numpy()
    jt = model.joint_type.numpy()
    if closed:
        # The default start shears the parallelogram (both cranks at 0.4 rad, coupler at 0); close it.
        for j in np.flatnonzero(jt == newton.JointType.FREE):
            q[q_start[j] + 9] = -q[q_start[j] + 7]
        model.joint_q.assign(q)
    qd_start = model.joint_qd_start.numpy()
    hinges = np.asarray([qd_start[j] for j in np.flatnonzero(jt == newton.JointType.REVOLUTE)])
    limits = model.joint_velocity_limit.numpy()
    limits[hinges] = limit
    model.joint_velocity_limit.assign(limits)
    ball = np.flatnonzero(jt == newton.JointType.BALL)
    parent, child = model.joint_parent.numpy()[ball], model.joint_child.numpy()[ball]
    X_p, X_c = model.joint_X_p.numpy()[ball, :3], model.joint_X_c.numpy()[ball, :3]
    with kernel_overrides(overrides):
        solver = SolverSteel(
            model,
            iterations=iterations,
            update_mass_matrix_interval=1,
            articulation_constraint_max=256,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            enable_joint_velocity_limits=True,
            velocity_limit_mode=velocity_limit_mode,
        )
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    control = model.control()
    pipe = newton.CollisionPipeline(model, deterministic=wp.DeterministicMode.RUN_TO_RUN)
    contacts = pipe.contacts()

    def anchor(pose, point):
        return np.array(wp.transform_point(wp.transform(wp.vec3(*pose[:3]), wp.quat(*pose[3:])), wp.vec3(*point)))

    trajectory, rates, gaps = [], [], []
    for _ in range(steps):
        state_0.clear_forces()
        pipe.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, 1.0 / 120.0)
        state_0, state_1 = state_1, state_0
        body_q = state_0.body_q.numpy()
        trajectory.append(body_q[:, :3].copy())
        rates.append(np.abs(state_0.joint_qd.numpy()[hinges]).max())
        gaps.append(
            max(
                np.linalg.norm(anchor(body_q[p], a) - anchor(body_q[c], b))
                for p, c, a, b in zip(parent, child, X_p, X_c, strict=True)
            )
        )
    return solver, np.asarray(trajectory), np.asarray(rates), np.asarray(gaps)


def test_sparse_direct_sweep_velocity_limits_hold_on_the_closed_loop(test, device):
    """sweep: joint velocity limits on the loop's hinges hold with the closures solved, and a conflict is counted.

    The limits are projections in the regular sweep; their mechanism responses ``K^-1 J^T`` move only the loop's free
    motion, so the loop stays closed. Landing with the loop closed and the hinges limited to 1 rad/s (unlimited they
    reach 3.4 rad/s): every step ends within the limit, the anchors within 0.02 mm, and 64 sweeps match 256 to 0.5 mm
    (RTX PRO 6000: 0.27 mm dense, 0.05 mm block). Serial 256 iterations follow the sweep to 0.22 mm (dense) with the
    default releasable limits; with ``velocity_limit_mode="stateless"`` they differ by up to 12 mm on this landing: the
    serial limit pass also fires on the unconverged loop's transient rates, and those stateless impulses are never
    released (from one state, where the limit does not bind at the end of the step the sweep returns the unlimited
    velocity and serial does not). A limit that never binds (10 rad/s, sheared start) follows the serial sweep to
    1 mm, the landing's direct-solve deviation without limits (RTX PRO 6000 in the closure rows' eigenbasis: 0.48 mm
    dense, 0.35 mm block; world-axis rows 0.09 / 0.25 mm). With the parallelogram sheared at start (a 0.1 m closure
    gap) the closures' own correction needs hinge rates beyond 2 rad/s along the loop's one free motion; the
    projections then undo each other, and ``status[7]`` counts those worlds.
    """
    sweep = {**_SPARSE_SWEEP, "closure_direct_contact_sweeps": 64}
    solver, bodies, rates, gaps = _four_bar_velocity_limit_run(device, sweep, 2, 1.0)
    status = solver._closure_direct_sparse.status.numpy()
    np.testing.assert_array_equal(status, 0)
    test.assertLess(rates.max(), 1.0 + 1.0e-3)
    test.assertGreater(rates.max(), 1.0 - 1.0e-3)
    test.assertLess(gaps.max(), 2.0e-5)
    _, bodies_256, _, _ = _four_bar_velocity_limit_run(device, {**sweep, "closure_direct_contact_sweeps": 256}, 2, 1.0)
    test.assertLess(np.abs(bodies - bodies_256).max(), 5.0e-4)
    _, serial, _, _ = _four_bar_velocity_limit_run(device, {}, 256, 10.0, closed=False)
    solver, bodies, rates, _ = _four_bar_velocity_limit_run(device, sweep, 2, 10.0, closed=False)
    test.assertLess(np.linalg.norm(bodies - serial, axis=2).max(), 1.0e-3)
    np.testing.assert_array_equal(solver._closure_direct_sparse.status.numpy(), 0)
    solver, _, _, _ = _four_bar_velocity_limit_run(device, sweep, 2, 2.0, closed=False)
    test.assertGreater(int(solver._closure_direct_sparse.status.numpy()[7]), 0)


def test_sparse_direct_sweep_velocity_limit_impulses_balance_the_step(test, device):
    """sweep: the step's impulses, velocity-limit and closure rows alike, account for its velocity change.

    A releasable limit row (the default ``velocity_limit_mode``) stores its accumulated impulse. A stateless one
    (``velocity_limit_mode="stateless"``) applies only the impulse of the current overshoot at each visit, and must
    still store its net correction rather than its last one (zero once the row holds): the row's own impulse
    reports the limit's reaction, and with refined responses the closures' share of the swept rows' impulses,
    ``-W J_c sum_r Z_r lambda_r``, is formed from the stored impulses, so with the last correction the closure
    impulses lost the limits' share as well, while the velocities were right. The four-bar falls with its loop closed
    and its hinges held at 1 rad/s; after a step, ``H (v_out - v_hat) = J^T lambda`` over the closure and
    velocity-limit rows, with the solve's own mass matrix and closure rows, without refinements and with one (the
    default), in both modes. Storing the last stateless correction missed the balance by 141% (unrefined) and 95%
    (refined) of the momentum change (RTX PRO 6000). The velocities do not depend on what a stateless row stores.
    """
    for mode, refinements in itertools.product(("releasable", "stateless"), (0, 1)):
        with test.subTest(velocity_limit_mode=mode, refinements=refinements):
            sweep = {
                **_SPARSE_SWEEP,
                "closure_direct_contact_sweeps": 64,
                "closure_direct_contact_refinements": refinements,
            }
            solver, _, rates, _ = _four_bar_velocity_limit_run(device, sweep, 2, 1.0, steps=3, velocity_limit_mode=mode)
            test.assertGreater(rates[-1], 1.0 - 1.0e-3)
            buf = solver._closure_direct_sparse
            np.testing.assert_array_equal(buf.status.numpy(), 0)
            test.assertEqual(buf.refine, refinements)
            plan, D, KL, MAXR, KJ = buf.plan, buf.D, buf.KL, buf.MAXR, buf.KJ
            sup_dof, sup_count = buf.sup_dof.numpy().reshape(KL, KJ), buf.sup_count.numpy()
            rows_local = buf.rows_local.numpy()
            slots = solver._connect_slot.numpy()[buf.world_closure_start.numpy()[:, None] + np.arange(KL)]
            dofs = solver._world_dof_indices.numpy()
            count, types = solver._constraint_count.numpy(), solver._row_type.numpy()
            impulses, J_world = solver._impulses.numpy(), solver._J_world.numpy()
            v_hat, v_out = solver._v_hat.numpy(), solver._v_out.numpy()
            Ha, Jw, sw = buf.Ha.numpy(), buf.Jw.numpy(), buf.swrow.numpy()
            for w in range(buf.W):
                H = np.zeros((D, D))
                for d in range(D):
                    for s in range(int(plan.na[d])):
                        a = int(plan.ancestors[d, s])
                        H[d, a] = H[a, d] = Ha[w, d, s]
                generalized_impulse = np.zeros(D)
                Jt = Jw[w].astype(np.float64).reshape(KL, MAXR, KJ)
                sww = sw[w].astype(np.float64).reshape(KL, MAXR)
                for k in range(KL):
                    for r in range(rows_local[k]):
                        if sww[k, r] > 0.0:  # the closure rows are stored scaled by sqrt(W)
                            j = np.zeros(D)
                            j[sup_dof[k, : sup_count[k]]] = Jt[k, r, : sup_count[k]]
                            generalized_impulse += j / sww[k, r] * impulses[w, slots[w, k] + r]
                limit_rows = np.flatnonzero(types[w, : count[w]] == PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT)
                test.assertEqual(limit_rows.size, 6)
                for r in limit_rows:
                    generalized_impulse += J_world[w, r, :D].astype(np.float64) * impulses[w, r]
                momentum = H @ (v_out[dofs[w, :D]] - v_hat[dofs[w, :D]]).astype(np.float64)
                test.assertLess(
                    np.linalg.norm(generalized_impulse - momentum), 1.0e-2 * np.linalg.norm(momentum), msg=f"world {w}"
                )


def _build_sliding_landing_four_bar(device):
    """The four-bar of :func:`_build_landing_four_bar` thrown along x at 1 m/s, so that its feet slide as they land."""
    model = _build_landing_four_bar(device)
    qd, qd_start = model.joint_qd.numpy(), model.joint_qd_start.numpy()
    for j in np.flatnonzero(model.joint_type.numpy() == newton.JointType.FREE):
        qd[qd_start[j]] = 1.0
    model.joint_qd.assign(qd)
    return model


def test_sparse_direct_contact_sweeps_count_late_friction_from_their_last_sweep(test, device):
    """elim and sweep: ``contact_friction_position_iterations`` counts back from the last contact sweep.

    The direct closure solve takes ``iterations`` (2 here); the rows it does not factor then get
    ``closure_direct_contact_sweeps`` (16) sweeps, and the late-friction setting counts in those. The landing of
    :func:`_build_sliding_landing_four_bar` is recorded in sweep mode; from every recorded state one step is taken in
    each mode, on the dense and on the block solve, with warm start, compliance and velocity iterations off:

    - ``0``: every friction row's impulse is exactly zero, while the feet carry the weight. Starting friction at
      ``iterations`` instead let sweeps 2-15 solve it: the friction impulses then matched the default's to 2e-6
      (largest 0.13 N s).
    - ``1`` with one sweep: that sweep is the last, so the step equals the default's bit for bit (starting at
      ``iterations - 1`` skipped it and left friction at zero).
    - ``1`` with 16 sweeps: friction comes from the last sweep only, so its impulses stay more than 5% from the
      default's, which solves friction in every sweep (RTX PRO 6000, Warp 1.20.0: 10%, on every mode and solve; 15
      friction sweeps from a start at ``iterations - 1`` came within 2e-6).
    - ``16`` (every sweep) equals the default ``-1`` bit for bit.

    Velocity-only iterations always solve friction: in sweep mode (elim refuses them) the velocity pass, which sweeps
    ``velocity_iterations`` times, solves the friction rows even with ``0``.
    """
    common = {"build": _build_sliding_landing_four_bar, "steps": 60, "nesterov_momentum": False}
    _, starts, _ = _four_bar_landing_steps(device, _SPARSE_SWEEP, **common)

    def step_each(overrides, friction_iterations, sweeps, **kwargs):
        impulses = []
        _, _, joint_qd = _four_bar_landing_steps(
            device,
            {**overrides, "closure_direct_contact_sweeps": sweeps},
            starts,
            row_impulses=impulses,
            contact_friction_position_iterations=friction_iterations,
            **common,
            **kwargs,
        )
        rows = [pair for step in impulses for pair in step]
        normal, friction = (
            np.concatenate([values[types == kind] for types, values in rows])
            for kind in (PGS_CONSTRAINT_TYPE_CONTACT, PGS_CONSTRAINT_TYPE_FRICTION)
        )
        return joint_qd, normal, friction

    for mode, overrides in (("elim", _SPARSE_ELIM), ("sweep", _SPARSE_SWEEP)):
        for solve, extra in (("dense", {}), ("block", {"closure_direct_dense_max_dofs": 0})):
            with test.subTest(mode=mode, solve=solve):
                base = {**overrides, **extra}
                default = step_each(base, -1, 16)
                test.assertGreater(np.abs(default[2]).max(), 0.0)
                _, normal, friction = step_each(base, 0, 16)
                test.assertGreater(len(friction), 0)
                test.assertGreater(normal.max(), 0.0)
                np.testing.assert_array_equal(friction, 0.0)
                for a, b in zip(step_each(base, 1, 1), step_each(base, -1, 1), strict=True):
                    np.testing.assert_array_equal(a, b)
                last = step_each(base, 1, 16)[2]
                test.assertGreater(np.abs(last).max(), 0.0)
                test.assertGreater(np.linalg.norm(last - default[2]), 5.0e-2 * np.linalg.norm(default[2]))
                for a, b in zip(step_each(base, 16, 16), default, strict=True):
                    np.testing.assert_array_equal(a, b)
    with test.subTest(mode="sweep", velocity_iterations=4):
        friction = step_each(_SPARSE_SWEEP, 0, 16, velocity_iterations=4)[2]
        test.assertGreater(np.abs(friction).max(), 0.0)


def test_sparse_direct_contact_sweep_rejects_unsupported_options_at_construction(test, device):
    """sweep: options that replace the regular response path or split its sweep are rejected by the constructor,
    each with its reason and the setting to use."""
    model = _build_landing_four_bar(device)
    for options, message in (
        ({"row_schedule": "phased"}, "row_schedule='phased' .*use 'interleaved'"),
        ({"row_schedule": "contact_then_internal"}, "row_schedule='contact_then_internal' .*use 'interleaved'"),
        (
            {"articulated_contact_response": "propagation"},
            "articulated_contact_response='propagation' .*use 'immediate'",
        ),
        ({"enable_bilateral_preelimination": True}, "pre-elimination .*closure_direct_mimic='factor'"),
    ):
        # The direct solve's options through the kernel overrides and as constructor options.
        for seam, direct in ((_SPARSE_SWEEP, {}), ({}, _SPARSE_SWEEP)):
            with (
                test.subTest(**options, seam=bool(seam)),
                kernel_overrides(seam),
                test.assertRaisesRegex(NotImplementedError, message),
            ):
                SolverSteel(model, iterations=2, articulation_constraint_max=256, **direct, **options)


def test_sparse_direct_contact_sweep_velocity_iterations_match_the_serial_sweep(test, device):
    """sweep with ``velocity_iterations``: the velocity-only pass re-solves the closures and sweeps the other rows.

    The pass solves the closures once more from the position solve's velocity with the unbiased right-hand side,
    reusing that solve's row scaling (so the same ``K``), and adds the impulses; then the regular sweep with the
    position solve's responses, and the closure reaction. Against a converged serial sweep (256 position and 256
    velocity iterations) the four-bar with 64 velocity sweeps lands within 0.5 mm and rests within 0.1 mm (RTX PRO
    6000: 0.07 / 0.03 mm), closure impulses to 1% and ``body_parent_f`` to 5%. Without the velocity pass it would be
    over 5 mm off (32 mm on that device): the published velocity drops the closures' and contacts' position bias.
    """
    _, serial, serial_last = _four_bar_drop(device, {}, iterations=256, velocity_iterations=256)
    solver, bodies, last = _four_bar_drop(device, _SPARSE_SWEEP, iterations=2, velocity_iterations=64)
    np.testing.assert_array_equal(solver._closure_direct_sparse.status.numpy(), 0)
    _assert_landing_matches(test, bodies, last, serial, serial_last, 5.0e-4, 1.0e-4)
    _, without, _ = _four_bar_drop(device, _SPARSE_SWEEP, iterations=2)
    test.assertGreater(np.linalg.norm(without - serial, axis=2).max(), 5.0e-3)


def test_sparse_direct_contact_sweep_with_compliance_matches_the_serial_sweep(test, device):
    """sweep with ``contact_compliance``: compliant contact rows on the regular rows, the mechanism side through the
    factor.

    Compliance replaces each compliant row's bias and adds ``gamma - cfm`` to its diagonal before the direct solve
    adds ``J K^-1 J^T``; both add, so the order does not matter. Every contact is compliant (2e4 N/m, 100 N s/m);
    against 256 serial iterations with the same law the four-bar lands within 2 mm and rests within 0.5 mm (RTX PRO
    6000: 0.95 / 0.16 mm dense, 0.27 / 0.23 mm block; the serial sweep at 16 iterations is 2.5 mm off, and one step
    from the same state differs by 0.005 mm, as without compliance), every foot loaded.
    """
    material = (2.0e4, 100.0)
    _, serial, serial_last = _four_bar_drop(device, {}, iterations=256, compliance=material)
    solver, bodies, last = _four_bar_drop(device, _SPARSE_SWEEP, iterations=2, compliance=material)
    np.testing.assert_array_equal(solver._closure_direct_sparse.status.numpy(), 0)
    test.assertGreater(solver.compliance_contact_count, 0)
    _assert_landing_matches(test, bodies, last, serial, serial_last, 2.0e-3, 5.0e-4, impulses=False)


def test_sparse_direct_contact_sweep_with_adhesion_matches_the_serial_sweep(test, device):
    """sweep with ``steel:adhesion`` and contact warm start: the mechanism side of the warm start is net of the pull.

    The ground pulls each touching foot with 5 N (more than its share of the weight). Adhesive rows carry
    ``lambda + A dt``; the warm start installs the velocity of the net impulses, on the mechanism side too. Against
    256 serial iterations with warm start the four-bar lands within 2 mm and rests within 0.1 mm (RTX PRO 6000:
    0.10 / 0.02 mm; with the raw impulses on the mechanism side it drifted 36 mm).
    """
    _, serial, serial_last = _four_bar_drop(device, {}, iterations=256, contact_warmstart=True, adhesion=5.0)
    solver, bodies, last = _four_bar_drop(device, _SPARSE_SWEEP, iterations=2, contact_warmstart=True, adhesion=5.0)
    test.assertTrue(solver._adhesion_enabled)
    np.testing.assert_array_equal(solver._closure_direct_sparse.status.numpy(), 0)
    _assert_landing_matches(test, bodies, last, serial, serial_last, 2.0e-3, 1.0e-4)


def test_sparse_direct_contact_sweep_builds_beside_a_paired_free_body(test, device):
    """sweep: a 20-DOF looped mechanism and one free body per world, which select Steel's paired response on the
    serial path, build in sweep mode without it; a free box that never touches the mechanism leaves the mechanism's
    trajectory bit for bit as without the box."""

    def ladder(box):
        template = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        _add_closure_ladder(template, 4, ground=True)
        if box:
            body = template.add_body(xform=wp.transform(wp.vec3(0.8, 0.0, 1.05), wp.quat_identity()))
            cfg = newton.ModelBuilder.ShapeConfig(density=300.0, mu=0.5, gap=0.01)
            template.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05, cfg=cfg)
        builder = newton.ModelBuilder()
        builder.replicate(
            template, 2, xforms=[wp.transform(wp.vec3(2.0 * w, 0.0, 0.0), wp.quat_identity()) for w in range(2)]
        )
        cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, gap=0.01)
        cfg.collision_group = 1
        builder.add_ground_plane(height=0.96, cfg=cfg)
        return builder.finalize(device=device)

    def run(model, overrides, iterations):
        with kernel_overrides(overrides):
            solver = SolverSteel(
                model,
                iterations=iterations,
                update_mass_matrix_interval=1,
                articulation_constraint_max=128,
                deterministic=wp.DeterministicMode.RUN_TO_RUN,
            )
        state_0, state_1 = model.state(), model.state()
        newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
        control = model.control()
        pipe = newton.CollisionPipeline(model, deterministic=wp.DeterministicMode.RUN_TO_RUN)
        contacts = pipe.contacts()
        trajectory = []
        for _ in range(60):
            state_0.clear_forces()
            pipe.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, 1.0 / 120.0)
            state_0, state_1 = state_1, state_0
            trajectory.append(state_0.body_q.numpy().copy())
        return solver, np.asarray(trajectory)

    with_box, bare = ladder(True), ladder(False)
    with kernel_overrides({}):
        test.assertEqual(
            SolverSteel(with_box, iterations=2, articulation_constraint_max=128)._paired_response_primary_size, 20
        )
    sweep = {**_SPARSE_DIRECT, "closure_direct_contacts": "sweep", "closure_direct_contact_sweeps": 16}
    solver, boxed = run(with_box, sweep, 2)
    test.assertIsNone(solver._paired_response_primary_size)
    _, alone = run(bare, sweep, 2)
    per_world = with_box.body_count // 2
    mechanism = [w * per_world + b for w in range(2) for b in range(per_world - 1)]
    test.assertTrue(np.all(np.isfinite(boxed)))
    np.testing.assert_array_equal(boxed[:, mechanism], alone)


def _four_bar_free_bodies_run(device, overrides, iterations, case, steps=240, worlds=2):
    """The floating four-bar with a plate on its base and free rigid bodies (one-body FREE-root articulations).

    ``"stack"``: under gravity, resting on its feet on the ground, two boxes dropped onto the plate (mechanism-box,
    box-box and ground rows). ``"hit"``: zero gravity, no ground, undriven cranks, a box thrown at 2 m/s into the
    plate's side. Returns the solver, the body origins [m] per step and each world's linear momentum [kg m/s] per step.
    """
    hit = case == "hit"
    template = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0 if hit else -9.81))
    base = template.add_link(mass=1.0, inertia=wp.mat33(np.diag([0.002, 0.014, 0.014])))
    joints = [template.add_joint_free(base, parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.3), wp.quat_identity()))]
    cranks = []
    for x in (-0.15, 0.15):
        crank = template.add_link(mass=0.2, inertia=wp.mat33(np.eye(3) * 1.0e-3))
        joints.append(
            template.add_joint_revolute(
                base,
                crank,
                axis=wp.vec3(0.0, 1.0, 0.0),
                parent_xform=wp.transform(wp.vec3(x, 0.0, 0.0), wp.quat_identity()),
                child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()),
                target_ke=0.0 if hit else 20.0,
                target_kd=0.0 if hit else 2.0,
            )
        )
        cranks.append(crank)
    coupler = template.add_link(mass=0.3, inertia=wp.mat33(np.eye(3) * 2.0e-3))
    joints.append(
        template.add_joint_revolute(
            cranks[0],
            coupler,
            axis=wp.vec3(0.0, 1.0, 0.0),
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, -0.1), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(-0.15, 0.0, 0.0), wp.quat_identity()),
        )
    )
    template.add_articulation(joints)
    template.add_joint_ball(
        coupler,
        cranks[1],
        parent_xform=wp.transform(wp.vec3(0.15, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, -0.1), wp.quat_identity()),
    )
    cfg = newton.ModelBuilder.ShapeConfig(density=0.0, mu=0.5, gap=0.01)
    for x in (-0.15, 0.15):
        for y in (-0.05, 0.05):
            template.add_shape_sphere(
                coupler, xform=wp.transform(wp.vec3(x, y, -0.02), wp.quat_identity()), radius=0.03, cfg=cfg
            )
    template.add_shape_box(
        base, xform=wp.transform(wp.vec3(0.0, 0.0, 0.02), wp.quat_identity()), hx=0.2, hy=0.1, hz=0.02, cfg=cfg
    )
    box_cfg = newton.ModelBuilder.ShapeConfig(density=500.0, mu=0.5, gap=0.01)
    if hit:
        box = template.add_body(xform=wp.transform(wp.vec3(0.45, 0.0, 0.32), wp.quat_identity()))
        template.add_shape_box(box, hx=0.04, hy=0.04, hz=0.04, cfg=box_cfg)
    else:
        for k in range(2):
            box = template.add_body(xform=wp.transform(wp.vec3(0.02 * k, 0.0, 0.41 + 0.11 * k), wp.quat_identity()))
            template.add_shape_box(box, hx=0.05, hy=0.05, hz=0.05, cfg=box_cfg)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0 if hit else -9.81))
    builder.replicate(template, worlds, spacing=(2.0, 0.0, 0.0))
    if not hit:
        builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.5, gap=0.01))
    model = builder.finalize(device=device)
    # The mechanism's FREE root sits at its parent frame (its q keeps the world offset); the box gets its throw.
    q, qd = model.joint_q.numpy(), model.joint_qd.numpy()
    q_start, qd_start = model.joint_q_start.numpy(), model.joint_qd_start.numpy()
    child = model.joint_child.numpy()
    is_base = np.isin(child, np.flatnonzero(np.isin(np.arange(model.body_count), model.joint_parent.numpy())))
    for j in np.flatnonzero(model.joint_type.numpy() == newton.JointType.FREE):
        if is_base[j]:
            q[q_start[j] + 2] = 0.0
        elif hit:
            qd[qd_start[j]] = -2.0
    model.joint_q.assign(q)
    model.joint_qd.assign(qd)
    with kernel_overrides(overrides):
        solver = SolverSteel(
            model,
            iterations=iterations,
            update_mass_matrix_interval=1,
            articulation_constraint_max=256,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
        )
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    control = model.control()
    pipe = newton.CollisionPipeline(model)
    contacts = pipe.contacts()
    mass, body_world = model.body_mass.numpy().astype(np.float64), model.body_world.numpy()
    trajectory, momentum = [], []
    for _ in range(steps):
        state_0.clear_forces()
        pipe.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, 1.0 / 120.0)
        state_0, state_1 = state_1, state_0
        trajectory.append(state_0.body_q.numpy()[:, :3].copy())
        v = state_0.body_qd.numpy()[:, :3].astype(np.float64)
        momentum.append([(mass[body_world == w, None] * v[body_world == w]).sum(axis=0) for w in range(worlds)])
    return solver, np.asarray(trajectory), np.asarray(momentum)


def test_sparse_direct_contact_sweep_with_free_bodies_matches_the_serial_sweep(test, device):
    """sweep with free rigid bodies beside the looped mechanism follows the converged serial sweep, with no port.

    The boxes are Steel's free rigid bodies (one-body FREE-root articulations) on its regular rows: mechanism-box rows
    are dense rows whose mechanism block is ``K^-1 J^T`` and whose box block keeps ``H^-1 J^T``; box-box and box-ground
    rows are the regular matrix-free free-body rows. Stacked on the plate: within 0.2 mm of 256 serial iterations
    through the drop and 0.1 mm at rest, boxes resting on the plate. Thrown into the floating, undriven mechanism
    without gravity: within 2 mm and the serial sweep's linear momentum.
    """
    _, serial, _ = _four_bar_free_bodies_run(device, {}, 256, "stack")
    solver, direct, _ = _four_bar_free_bodies_run(device, _SPARSE_SWEEP, 2, "stack")
    test.assertTrue(solver._mf_rows_possible)
    test.assertFalse(solver._jy_world_aliased)
    np.testing.assert_array_equal(solver._closure_direct_sparse.status.numpy(), 0)
    deviation = np.linalg.norm(direct - serial, axis=2).max(axis=1)
    test.assertLess(deviation.max(), 2.0e-4)
    test.assertLess(deviation[-1], 1.0e-4)
    np.testing.assert_allclose(direct[-1, [4, 5], 2], [0.34, 0.44], atol=2.0e-3)
    _, serial, serial_momentum = _four_bar_free_bodies_run(device, {}, 256, "hit")
    _, direct, direct_momentum = _four_bar_free_bodies_run(device, _SPARSE_SWEEP, 2, "hit")
    test.assertGreater(np.linalg.norm(direct[-1, 4] - direct[0, 4] - np.array([-2.0 * 239 / 120.0, 0.0, 0.0])), 0.1)
    test.assertLess(np.linalg.norm(direct - serial, axis=2).max(), 2.0e-3)
    np.testing.assert_allclose(direct_momentum, serial_momentum, rtol=0.0, atol=5.0e-3)


def _four_bar_sweep_feature_run(device, case, overrides, iterations, nesterov_momentum=None, steps=120):
    """The closed four-bar (cranks sheared 0.4 rad, coupler at -0.4: the BALL closure starts closed), two worlds.

    ``"distance"``: its root is a DISTANCE joint capped at 0.15 m (``enable_joint_limits``), thrown at 1 m/s away from
    the anchor 0.13 m off; the tether catches it and it swings down onto the ground and lands on its feet.
    ``"mesh_recovery"``: fixed base, zero gravity, a textured probe mesh (4 mm sphere) on the coupler starts 2 mm deep
    in a textured 1 mm wall (the thin wall of test_sdf_contact's recovery tests) and a 20 N push holds it there: the
    contacts are mesh recovery contacts. Returns the solver, the body origins [m] per step, the DISTANCE roots'
    anchor distances [m] per step and the number of recovery contacts per step.
    """
    distance = case == "distance"
    gravity = -9.81 if distance else 0.0
    template = newton.ModelBuilder(gravity=(0.0, 0.0, gravity))
    base = template.add_link(mass=1.0, inertia=wp.mat33(np.diag([0.002, 0.014, 0.014])))
    anchor = wp.transform(wp.vec3(0.0, 0.0, 0.3), wp.quat_identity())
    if distance:
        joints = [template.add_joint_distance(-1, base, parent_xform=anchor, max_distance=0.15)]
    else:
        joints = [template.add_joint_fixed(-1, base, parent_xform=anchor)]
    cranks = []
    for x in (-0.15, 0.15):
        crank = template.add_link(mass=0.2, inertia=wp.mat33(np.eye(3) * 1.0e-3))
        joints.append(
            template.add_joint_revolute(
                base,
                crank,
                axis=wp.vec3(0.0, 1.0, 0.0),
                parent_xform=wp.transform(wp.vec3(x, 0.0, 0.0), wp.quat_identity()),
                child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()),
                target_ke=20.0,
                target_kd=2.0,
            )
        )
        cranks.append(crank)
    coupler = template.add_link(mass=0.3, inertia=wp.mat33(np.eye(3) * 2.0e-3))
    joints.append(
        template.add_joint_revolute(
            cranks[0],
            coupler,
            axis=wp.vec3(0.0, 1.0, 0.0),
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, -0.1), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(-0.15, 0.0, 0.0), wp.quat_identity()),
        )
    )
    template.add_articulation(joints)
    template.add_joint_ball(
        coupler,
        cranks[1],
        parent_xform=wp.transform(wp.vec3(0.15, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, -0.1), wp.quat_identity()),
    )
    if distance:
        cfg = newton.ModelBuilder.ShapeConfig(density=0.0, mu=0.5, gap=0.01)
        for x in (-0.15, 0.15):
            for y in (-0.05, 0.05):
                template.add_shape_sphere(
                    coupler, xform=wp.transform(wp.vec3(x, y, -0.02), wp.quat_identity()), radius=0.03, cfg=cfg
                )
    else:
        wall = newton.Mesh.create_box(0.0005, 0.015, 0.015, duplicate_vertices=False)
        probe = newton.Mesh.create_capsule(0.004, 0.0, segments=16)
        for mesh in (wall, probe):
            mesh.build_sdf(target_voxel_size=0.000125, narrow_band_range=(-0.002, 0.002), margin=0.002)
        cfg = newton.ModelBuilder.ShapeConfig(gap=0.0002, margin=0.0, density=0.0, ke=1.0e6, kd=150.0)
        template.add_shape_mesh(
            coupler, mesh=probe, xform=wp.transform(wp.vec3(0.0, 0.0, -0.03), wp.quat_identity()), cfg=cfg
        )
        # The probe center at the sheared start: base (0, 0, 0.3), coupler 0.2 cos(0.4) below it, 0.2 sin(0.4) aside.
        center = (-0.2 * np.sin(0.4), 0.0, 0.3 - 0.2 * np.cos(0.4) - 0.03)
        wall_x = center[0] + 0.004 - 0.002 + 0.0005
        template.add_shape_mesh(
            -1, mesh=wall, xform=wp.transform(wp.vec3(wall_x, 0.0, center[2]), wp.quat_identity()), cfg=cfg
        )
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, gravity))
    builder.replicate(template, 2, spacing=(1.0, 0.0, 0.0))
    if distance:
        builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.5, gap=0.01))
    model = builder.finalize(device=device)
    q, qd = model.joint_q.numpy(), model.joint_qd.numpy()
    q_start, qd_start = model.joint_q_start.numpy(), model.joint_qd_start.numpy()
    roots = model.articulation_start.numpy()[:-1]
    for root in roots:
        q[q_start[root + 1]], q[q_start[root + 2]], q[q_start[root + 3]] = 0.4, 0.4, -0.4
        if distance:
            q[q_start[root] : q_start[root] + 3] = (-0.13, 0.0, 0.0)
            qd[qd_start[root]] = -1.0
    model.joint_q.assign(q)
    model.joint_qd.assign(qd)
    with kernel_overrides(overrides):
        solver = SolverSteel(
            model,
            iterations=iterations,
            update_mass_matrix_interval=1,
            articulation_constraint_max=64,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            nesterov_momentum=nesterov_momentum,
            enable_joint_limits=distance,
        )
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    control = model.control()
    pipe = newton.CollisionPipeline(model, deterministic=wp.DeterministicMode.RUN_TO_RUN)
    contacts = pipe.contacts()
    push = np.zeros((model.body_count, 6), dtype=np.float32)
    push[coupler :: model.body_count // 2, 0] = 0.0 if distance else 20.0
    trajectory, reach, recovery = [], [], []
    for _ in range(steps):
        state_0.body_f.assign(push)
        pipe.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, 1.0 / 120.0)
        state_0, state_1 = state_1, state_0
        trajectory.append(state_0.body_q.numpy()[:, :3].copy())
        joint_q = state_0.joint_q.numpy()
        reach.append([np.linalg.norm(joint_q[q_start[root] : q_start[root] + 3]) for root in roots])
        count = int(contacts.rigid_contact_count.numpy()[0])
        recovery.append(int(np.count_nonzero(solver._contact_recovery_phi.numpy()[:count] <= 0.0)) if count else 0)
    return solver, np.asarray(trajectory), np.asarray(reach), np.asarray(recovery)


def test_sparse_direct_contact_sweep_with_distance_limits_and_mesh_recovery_matches_the_serial_sweep(test, device):
    """sweep with the features elim refuses that need no port: DISTANCE root limits and mesh recovery contacts.

    Both enter Steel's regular rows unchanged: the DISTANCE limit is a joint-limit row on the mechanism (its response
    through the closure factor) plus the end-of-step projection of the root, and a mesh recovery contact is a contact
    row whose depth stage 4 bounds from the certified wall exit (geometry only, no response). Against 256 serial
    iterations: the tethered four-bar thrown out to its cap, swung onto the ground, within 0.1 mm (RTX PRO 6000:
    0.011 mm over 240 steps), every step on or inside the cap; the probe held 2 mm deep in the thin wall by a 20 N push,
    a recovery contact in every world and step, with 256 Nesterov sweeps within 0.2 mm (0.07 mm, the serial sweep's
    own distance from 4,096 serial iterations; the sweep is within 0.0003 mm of those). The push loads the closure,
    so the refined responses converge more slowly here than unrefined ones: 64 Nesterov sweeps are 0.42 mm off
    (unrefined: 0.10 mm, at their own fixed point 0.03 mm off the converged serial sweep), and plain sweeps creep, as
    plain serial sweeps do.
    """
    for case, sweeps, nesterov, tolerance in (("distance", 64, False, 1.0e-4), ("mesh_recovery", 256, True, 2.0e-4)):
        with test.subTest(case=case):
            _, serial, _, serial_recovery = _four_bar_sweep_feature_run(device, case, {}, 256)
            overrides = {**_SPARSE_SWEEP, "closure_direct_contact_sweeps": sweeps}
            solver, direct, reach, recovery = _four_bar_sweep_feature_run(
                device, case, overrides, 2, nesterov_momentum=nesterov
            )
            np.testing.assert_array_equal(solver._closure_direct_sparse.status.numpy(), 0)
            test.assertLess(np.linalg.norm(direct - serial, axis=2).max(), tolerance)
            if case == "distance":
                test.assertTrue(np.any(reach > 0.15 - 1.0e-5))
                test.assertLess(reach.max(), 0.15 + 1.0e-6)
            else:
                np.testing.assert_array_equal(recovery, 2)
                np.testing.assert_array_equal(serial_recovery, 2)
            with test.assertRaises(NotImplementedError):
                _four_bar_sweep_feature_run(device, case, _SPARSE_ELIM, 2, steps=0)


def _joint_rows_scene(device, case):
    """A driven four-bar (BALL closure) with joint-limit or mimic rows; ``case`` picks them.

    ``"limit"``: a pendulum branch under gravity driven past its 0.4 rad upper limit (fixed base). ``"mimic"``: one
    branch driven, a sibling branch mimics it with ``q2 = 0.05 - 0.5 q1`` (two-sided compact row). ``"fourbar_limit"``:
    the rocker meets a 0.25 rad limit while the driven crank swings. ``"fourbar_mimic"``: a branch mimics the crank with
    ``q2 = 0.9 q_crank``. ``"star"``: the ``"mimic"`` scene with two more branches mimicking the same leader, a
    mimic star (symmetric Nesterov sweeps). The four-bar cases float without gravity, so the linear momentum is checked
    too.
    Returns the model, the (follower, leader, c0, c1) of the mimic row or None.
    """
    floating = case.startswith("fourbar")
    b = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, 0.0 if floating else -9.81))
    y = wp.vec3(0.0, 1.0, 0.0)
    z0 = 0.6

    def rod(x, z, length=0.2, mass=0.5):
        i = mass * length * length / 12.0
        return b.add_link(
            xform=wp.transform(wp.vec3(x, 0.0, z), wp.quat_identity()),
            mass=mass,
            inertia=wp.mat33(np.diag([i, i, 1e-4])),
        )

    joints = []
    if floating:
        base = b.add_link(
            xform=wp.transform(wp.vec3(0.2, 0.0, z0), wp.quat_identity()),
            mass=2.0,
            inertia=wp.mat33(np.diag([0.01, 0.03, 0.03])),
        )
        joints.append(b.add_joint_free(base))
        parent, off = base, np.array([-0.2, 0.0, 0.0])
    else:
        parent, off = -1, np.array([0.0, 0.0, z0])

    def pivot(x):
        return wp.transform(wp.vec3(*(off + np.array([x, 0.0, 0.0]))), wp.quat_identity())

    half = wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity())
    crank = rod(0.0, z0 - 0.1)
    j_crank = b.add_joint_revolute(
        parent, crank, axis=y, parent_xform=pivot(0.0), child_xform=half, target_ke=200.0, target_kd=5.0
    )
    coupler = rod(0.2, z0 - 0.2, length=0.4, mass=0.4)
    j_coupler = b.add_joint_revolute(
        crank,
        coupler,
        axis=y,
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, -0.1), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(-0.2, 0.0, 0.0), wp.quat_identity()),
    )
    rocker = rod(0.4, z0 - 0.1)
    upper = 0.25 if case == "fourbar_limit" else MAXVAL
    j_rocker = b.add_joint_revolute(
        parent, rocker, axis=y, parent_xform=pivot(0.4), child_xform=half, limit_lower=-MAXVAL, limit_upper=upper
    )
    joints += [j_crank, j_coupler, j_rocker]
    branches = {}
    if case in ("limit", "mimic", "fourbar_mimic", "star"):
        lim = 0.4 if case == "limit" else MAXVAL
        branches["p1"] = b.add_joint_revolute(
            parent,
            rod(-0.3, z0 - 0.1),
            axis=y,
            parent_xform=pivot(-0.3),
            child_xform=half,
            limit_lower=-lim,
            limit_upper=lim,
            target_ke=20.0,
            target_kd=0.5,
        )
        branches["p2"] = b.add_joint_revolute(
            parent, rod(0.7, z0 - 0.1), axis=y, parent_xform=pivot(0.7), child_xform=half
        )
        joints += [branches["p1"], branches["p2"]]
    if case == "star":
        for name, x in (("p3", -0.6), ("p4", 1.0)):
            branches[name] = b.add_joint_revolute(
                parent, rod(x, z0 - 0.1), axis=y, parent_xform=pivot(x), child_xform=half
            )
            joints.append(branches[name])
    b.add_articulation(joints)
    b.add_joint_ball(
        coupler,
        rocker,
        parent_xform=wp.transform(wp.vec3(0.2, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, -0.1), wp.quat_identity()),
    )
    mimic = None
    if case in ("mimic", "star"):
        mimic = (branches["p2"], branches["p1"], 0.05, -0.5)
    elif case == "fourbar_mimic":
        mimic = (branches["p2"], j_crank, 0.0, 0.9)
    if mimic is not None:
        b.set_joint_mimic(mimic[0], mimic[1], coeffs=mimic[2:])
    if case == "star":
        b.set_joint_mimic(branches["p3"], branches["p1"], coeffs=(0.0, 0.5))
        b.set_joint_mimic(branches["p4"], branches["p1"], coeffs=(-0.05, 0.8))
    model = b.finalize(device=device)
    targets, qs = model.joint_target_q.numpy(), model.joint_q_start.numpy()
    targets[qs[j_crank]] = 0.0 if case == "limit" else 0.6
    if branches:
        targets[qs[branches["p1"]]] = 1.0 if case == "limit" else 0.8
    model.joint_target_q.assign(targets)
    return model, mimic


_JOINT_ROWS_SERIAL_REFERENCES = {}


def test_sparse_direct_default_pivot_floor_follows_eps(test, device):
    """The default pivot floor is ``1e-4 * min(1, eps / 1e-3)`` of ``K_jj``: a sound factor's pivots stay above it.

    The rows' weights put about ``H_jj / eps`` on ``K``'s diagonal, so pivots along the mechanism's free motion are
    ``O(eps)`` of ``K_jj``; implicit drive terms on ``H`` lift them, an undriven loop has none. The landing four-bar
    with its drives off, elim at ``eps = 3e-5``: under the former fixed 1e-4 floor every factor was shifted (480 of
    480) and the landing ended 410 mm off 1,024 serial iterations; with the floor at 3e-6 none is, and it stays within
    12 mm on the dense solve and 37 mm on the block solve (the undriven landing tumbles: 7 mm at ``eps = 1e-4``, RTX
    PRO 6000). An explicit floor is kept, and eps at or above 1e-3 keeps the 1e-4 default.
    """

    def land(overrides, iterations, steps=240):
        model = _build_landing_four_bar(device)
        model.joint_target_ke.zero_()
        model.joint_target_kd.zero_()
        with kernel_overrides(overrides):
            solver = SolverSteel(
                model,
                iterations=iterations,
                update_mass_matrix_interval=1,
                articulation_constraint_max=256,
                deterministic=wp.DeterministicMode.RUN_TO_RUN,
            )
        state_0, state_1 = model.state(), model.state()
        newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
        control = model.control()
        pipe = newton.CollisionPipeline(model, deterministic=wp.DeterministicMode.RUN_TO_RUN)
        contacts = pipe.contacts()
        bodies = []
        for _ in range(steps):
            state_0.clear_forces()
            pipe.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, 1.0 / 120.0)
            state_0, state_1 = state_1, state_0
            bodies.append(state_0.body_q.numpy()[:, :3].copy())
        return solver, np.asarray(bodies)

    _, serial = land({}, 1024)
    solver, direct = land({**_SPARSE_ELIM, "closure_direct_eps": 3.0e-5}, 2)
    test.assertAlmostEqual(solver._closure_direct_pivot_floor, 3.0e-6, delta=1.0e-12)
    np.testing.assert_array_equal(solver._closure_direct_sparse.status.numpy(), 0)
    test.assertLess(np.linalg.norm(direct - serial, axis=2).max(), 0.1)
    model = _build_landing_four_bar(device)
    for eps, floor in ((1.0e-3, 1.0e-4), (1.0e-2, 1.0e-4), (1.0e-4, 1.0e-5)):
        with kernel_overrides({**_SPARSE_ELIM, "closure_direct_eps": eps}):
            built = SolverSteel(model, iterations=2, articulation_constraint_max=256)
        test.assertAlmostEqual(built._closure_direct_pivot_floor, floor, delta=1.0e-12)
    with kernel_overrides({**_SPARSE_ELIM, "closure_direct_eps": 1.0e-5, "closure_direct_pivot_floor": 1.0e-4}):
        built = SolverSteel(model, iterations=2, articulation_constraint_max=256)
    test.assertEqual(built._closure_direct_pivot_floor, 1.0e-4)
    # The default floor is derived from eps, so a non-positive or non-finite eps is named as such rather than
    # surfacing as a floor / shift error.
    for eps in (0.0, -1.0e-4, float("nan"), float("inf")):
        with (
            test.subTest(eps=eps),
            kernel_overrides({**_SPARSE_ELIM, "closure_direct_eps": eps}),
            test.assertRaisesRegex(ValueError, "closure_direct_eps must be positive and finite"),
        ):
            SolverSteel(model, iterations=2, articulation_constraint_max=256)


def _joint_rows_serial_reference(device, case):
    """The 256-iteration serial run of a :func:`_joint_rows_scene` case, computed once per device and case.

    The dense and block variants of the joint-row test compare against the same reference, which does not depend on
    the direct solve's kernel choice. Returns joint q per step, limit penetration, mimic error, closure gap and
    linear momentum, as :func:`_joint_rows_run` does without the solver.
    """
    key = (str(device), case)
    if key not in _JOINT_ROWS_SERIAL_REFERENCES:
        _JOINT_ROWS_SERIAL_REFERENCES[key] = _joint_rows_run(device, case, {}, iterations=256)[:5]
    return _JOINT_ROWS_SERIAL_REFERENCES[key]


def _joint_rows_run(device, case, overrides, iterations, steps=360, nesterov_momentum=False):
    """Step a :func:`_joint_rows_scene`; returns joint q per step, limit penetration [rad], mimic error [rad] after
    the first 0.25 s, the closure gap [m] and the linear momentum [kg m/s] per step, and the solver."""
    model, mimic = _joint_rows_scene(device, case)
    with kernel_overrides(overrides):
        solver = SolverSteel(
            model,
            iterations=iterations,
            enable_joint_limits=True,
            update_mass_matrix_interval=1,
            nesterov_momentum=nesterov_momentum,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
        )
    solver._default_angular_damping.fill_(0.0)
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    control = model.control()
    qs, ds = model.joint_q_start.numpy(), model.joint_qd_start.numpy()
    lower, upper = model.joint_limit_lower.numpy(), model.joint_limit_upper.numpy()
    limited = [
        (qs[j], lower[ds[j]], upper[ds[j]])
        for j in range(model.joint_count)
        if model.joint_type.numpy()[j] == newton.JointType.REVOLUTE and model.joint_articulation.numpy()[j] >= 0
    ]
    mass = model.body_mass.numpy().astype(np.float64)
    traj, pen, mim, gap, mom = [], [], [], [], []
    for step in range(steps):
        state_0.clear_forces()
        solver.step(state_0, state_1, control, None, 1.0 / 240.0)
        state_0, state_1 = state_1, state_0
        q = state_0.joint_q.numpy()
        traj.append(q.copy())
        p = 0.0
        for i, lo, hi in limited:
            if abs(hi) < MAXVAL:
                p = max(p, q[i] - hi)
            if abs(lo) < MAXVAL:
                p = max(p, lo - q[i])
        pen.append(p)
        if mimic is not None and step >= 60:
            f, lead, c0, c1 = mimic
            mim.append(abs(q[qs[f]] - c1 * q[qs[lead]] - c0))
        gap.append(_loop_anchor_gap(model, state_0))
        mom.append(np.linalg.norm((mass[:, None] * state_0.body_qd.numpy()[:, :3]).sum(axis=0)))
    return np.asarray(traj), np.asarray(pen), np.asarray(mim), np.asarray(gap), np.asarray(mom), solver


_SPARSE_JOINT_ROWS = {**_SPARSE_ELIM, "closure_direct_contact_sweeps": 64}


def test_sparse_direct_joint_rows_match_the_serial_sweep(test, device):
    """Joint-limit and mimic rows on the sparse direct solve follow a converged serial sweep.

    The direct solve factors the loop closure and sweeps the limit and mimic rows (with contacts, in elim's compact
    rows) using responses through the closure factor; ``closure_direct_mimic="factor"`` factors the mimic rows with the
    closure instead, and ``nesterov_momentum=True`` accelerates the compact sweep. Against 256 plain serial
    iterations: trajectories within 5e-4 rad, limits held to float32 rounding,
    mimic rows as exact as the serial sweep's, the same linear momentum to 0.3% (the floating cases' only leak is the
    implicit drives', which change it by 85% to 114% in both runs along each run's own trajectory). A limit pushing
    through the four-bar loads the closure; with ``closure_direct_eps = 1e-4`` its compliance in the regularized
    factor leaves the loop open by about 2e-5 m (serial: 2e-7 m), while the other cases keep it at float32 rounding.
    """
    for case in ("limit", "mimic", "fourbar_limit", "fourbar_mimic"):
        traj, pen, mim, _gap, mom = _joint_rows_serial_reference(device, case)
        modes = ["sweep", "factor", "sweep_nesterov"] if case.endswith("mimic") else ["sweep", "sweep_nesterov"]
        for mode in modes:
            with test.subTest(case=case, mimic=mode):
                overrides = {**_SPARSE_JOINT_ROWS, "closure_direct_mimic": mode.split("_")[0]}
                d_traj, d_pen, d_mim, d_gap, d_mom, solver = _joint_rows_run(
                    device, case, overrides, iterations=2, nesterov_momentum=mode == "sweep_nesterov"
                )
                buf = solver._closure_direct_sparse
                np.testing.assert_array_equal(buf.status.numpy(), 0)
                test.assertEqual(buf.mimic_factor, mode == "factor" and case.endswith("mimic"))
                np.testing.assert_allclose(d_traj, traj, rtol=0.0, atol=5.0e-4)
                test.assertLess(d_pen.max(), pen.max() + 1.0e-5)
                if case.endswith("mimic"):
                    test.assertLess(d_mim.max(), max(mim.max(), 1.0e-6) * 2.0)
                test.assertLess(d_gap.max(), 5.0e-5 if case == "fourbar_limit" else 1.0e-6)
                if case.startswith("fourbar"):  # floating, no gravity: only those conserve momentum
                    np.testing.assert_allclose(d_mom, mom, rtol=3.0e-3, atol=1.0e-5)
    # The limit is reached and held in the limit cases, and their rows really ran through the compact sweep.
    traj, pen, _, _, _, solver = _joint_rows_run(device, "limit", _SPARSE_JOINT_ROWS, iterations=2, steps=240)
    model, _ = _joint_rows_scene(device, "limit")
    p1 = model.joint_q_start.numpy()[3]  # crank, coupler, rocker, then the limited branch
    test.assertAlmostEqual(float(traj[-1, p1]), 0.4, delta=1.0e-4)
    test.assertTrue(solver._ds_joint_rows)


def test_sparse_direct_sweep_joint_rows_match_the_serial_sweep(test, device):
    """sweep: joint-limit and mimic rows on the regular rows and sweep, responses through the closure factor.

    The cases and bounds of :func:`test_sparse_direct_joint_rows_match_the_serial_sweep` with
    ``closure_direct_contacts="sweep"``: the regular limit and mimic builders, the regular sweep; mimic rows swept or
    factored with the closure, plain or with Nesterov momentum. ``"star"`` (three branches mimic one) runs the regular
    sweep's symmetric momentum sweeps on the mimic star.
    """
    for case in ("limit", "mimic", "fourbar_limit", "fourbar_mimic", "star"):
        traj, pen, mim, _gap, mom, _ = _joint_rows_run(device, case, {}, iterations=256)
        if case == "star":
            modes = ["sweep", "sweep_nesterov"]
        elif case.endswith("mimic"):
            modes = ["sweep", "factor", "sweep_nesterov"]
        else:
            modes = ["sweep", "sweep_nesterov"]
        for mode in modes:
            with test.subTest(case=case, mimic=mode):
                overrides = {
                    **_SPARSE_JOINT_ROWS,
                    "closure_direct_contacts": "sweep",
                    "closure_direct_mimic": mode.split("_")[0],
                }
                d_traj, d_pen, d_mim, d_gap, d_mom, solver = _joint_rows_run(
                    device, case, overrides, iterations=2, nesterov_momentum=mode == "sweep_nesterov"
                )
                np.testing.assert_array_equal(solver._closure_direct_sparse.status.numpy(), 0)
                test.assertEqual(solver._symmetric_momentum, case == "star" and mode == "sweep_nesterov")
                # The star's rows are diagonally dominant, so its world keeps per-sweep momentum after the steps.
                test.assertEqual(solver._world_symmetric_momentum.numpy().tolist(), [0])
                np.testing.assert_allclose(d_traj, traj, rtol=0.0, atol=5.0e-4)
                test.assertLess(d_pen.max(), pen.max() + 1.0e-5)
                if case.endswith("mimic") or case == "star":
                    test.assertLess(d_mim.max(), max(mim.max(), 1.0e-6) * 2.0)
                test.assertLess(d_gap.max(), 5.0e-5 if case == "fourbar_limit" else 1.0e-6)
                if case.startswith("fourbar"):
                    np.testing.assert_allclose(d_mom, mom, rtol=3.0e-3, atol=1.0e-5)


def _build_landing_four_bar_with_paddle(device, worlds=2, ground_box=False):
    """The landing four-bar with a plate on its base, a second articulation per world (a world-hinged paddle with
    joint limits under its right feet, a different size group) and a free box dropped on the plate.

    The mechanism starts 0.3 m up and the paddle's hinge 20 mm up, so its 20 mm thick plate clears the ground by 2.5 mm
    even at its +-0.05 rad limits: a hinge at ground level put the plate half into the ground at every angle, a contact
    problem with no solution whose ground impulses grew with every sweep. ``ground_box`` adds a second free box
    resting on the ground beside them, whose ground contacts are free-body rows."""
    template = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    base = template.add_link(mass=1.0, inertia=wp.mat33(np.diag([0.002, 0.014, 0.014])))
    joints = [template.add_joint_free(base, parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.3), wp.quat_identity()))]
    cranks = []
    for x in (-0.15, 0.15):
        crank = template.add_link(mass=0.2, inertia=wp.mat33(np.eye(3) * 1.0e-3))
        joints.append(
            template.add_joint_revolute(
                base,
                crank,
                axis=wp.vec3(0.0, 1.0, 0.0),
                parent_xform=wp.transform(wp.vec3(x, 0.0, 0.0), wp.quat_identity()),
                child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()),
                target_ke=20.0,
                target_kd=2.0,
            )
        )
        cranks.append(crank)
    coupler = template.add_link(mass=0.3, inertia=wp.mat33(np.eye(3) * 2.0e-3))
    joints.append(
        template.add_joint_revolute(
            cranks[0],
            coupler,
            axis=wp.vec3(0.0, 1.0, 0.0),
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, -0.1), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(-0.15, 0.0, 0.0), wp.quat_identity()),
        )
    )
    template.add_articulation(joints)
    template.add_joint_ball(
        coupler,
        cranks[1],
        parent_xform=wp.transform(wp.vec3(0.15, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, -0.1), wp.quat_identity()),
    )
    cfg = newton.ModelBuilder.ShapeConfig(density=0.0, mu=0.5, gap=0.01)
    for x in (-0.15, 0.15):
        for y in (-0.05, 0.05):
            template.add_shape_sphere(
                coupler, xform=wp.transform(wp.vec3(x, y, -0.02), wp.quat_identity()), radius=0.03, cfg=cfg
            )
    template.add_shape_box(
        base, xform=wp.transform(wp.vec3(0.0, 0.0, 0.02), wp.quat_identity()), hx=0.2, hy=0.1, hz=0.02, cfg=cfg
    )
    paddle = template.add_link(mass=0.5, inertia=wp.mat33(np.diag([1.0e-3, 4.0e-3, 4.0e-3])))
    hinge = template.add_joint_revolute(
        -1,
        paddle,
        axis=wp.vec3(1.0, 0.0, 0.0),
        parent_xform=wp.transform(wp.vec3(0.15, 0.0, 0.02), wp.quat_identity()),
        target_ke=200.0,
        target_kd=5.0,
        limit_lower=-0.05,
        limit_upper=0.05,
    )
    template.add_articulation([hinge])
    template.add_shape_box(paddle, hx=0.1, hy=0.15, hz=0.01, cfg=cfg)
    box = template.add_body(xform=wp.transform(wp.vec3(0.02, 0.0, 0.45), wp.quat_identity()))
    template.add_shape_box(box, hx=0.05, hy=0.05, hz=0.05, cfg=newton.ModelBuilder.ShapeConfig(density=500.0, mu=0.5))
    if ground_box:
        rest = template.add_body(xform=wp.transform(wp.vec3(-0.3, 0.3, 0.05), wp.quat_identity()))
        template.add_shape_box(
            rest, hx=0.04, hy=0.04, hz=0.04, cfg=newton.ModelBuilder.ShapeConfig(density=500.0, mu=0.5)
        )
    builder = newton.ModelBuilder()
    builder.replicate(template, worlds, spacing=(1.0, 0.0, 0.0))
    builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.5, gap=0.01))
    model = builder.finalize(device=device)
    # The mechanism's FREE root sits at its parent frame, 0.3 m up (its q keeps the world offset; the link was added
    # at the origin, which left the base at ground level and the coupler 0.2 m into the ground).
    q, q_start = model.joint_q.numpy(), model.joint_q_start.numpy()
    is_base = np.isin(model.joint_child.numpy(), model.joint_parent.numpy())
    for j in np.flatnonzero((model.joint_type.numpy() == newton.JointType.FREE) & is_base):
        q[q_start[j] + 2] = 0.0
    model.joint_q.assign(q)
    return model


def _row_offset_scene(model):
    """Joint friction on every tree joint, limits on the cranks that the landing reaches, and contact torsion."""
    in_tree = (model.joint_articulation.numpy() >= 0) & (model.joint_type.numpy() != newton.JointType.FREE)
    model.joint_friction.assign(np.where(np.repeat(in_tree, np.diff(model.joint_qd_start.numpy())), 0.05, 0.0))
    q, q_start, qd_start = model.joint_q.numpy(), model.joint_q_start.numpy(), model.joint_qd_start.numpy()
    lower, upper = model.joint_limit_lower.numpy(), model.joint_limit_upper.numpy()
    for j in np.flatnonzero(in_tree & (model.joint_type.numpy() == newton.JointType.REVOLUTE)):
        if abs(upper[qd_start[j]]) < MAXVAL:
            continue
        lower[qd_start[j]], upper[qd_start[j]] = q[q_start[j]] - 0.25, q[q_start[j]] + 0.12
    model.joint_limit_lower.assign(lower)
    model.joint_limit_upper.assign(upper)
    set_torsion_radius(model, 0.01)


def _row_offset_run(device, model, overrides, rows, steps=120, setup=None, **kw):
    with kernel_overrides(overrides):
        solver = SolverSteel(
            model,
            iterations=2,
            update_mass_matrix_interval=1,
            articulation_constraint_max=rows,
            enable_joint_limits=True,
            enable_joint_friction=True,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            **kw,
        )
    # The budgets are tight on purpose: rows past them are dropped the same way in both layouts.
    solver.warn_constraint_overflow = False
    if setup is not None:
        setup(solver)
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    control = model.control()
    # Run-to-run contacts: the box's contact order otherwise varies between runs of either layout.
    pipe = newton.CollisionPipeline(model, deterministic=wp.DeterministicMode.RUN_TO_RUN)
    contacts = pipe.contacts()
    trajectory = []
    for _ in range(steps):
        state_0.clear_forces()
        pipe.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, 1.0 / 120.0)
        state_0, state_1 = state_1, state_0
        trajectory.append(np.concatenate([state_0.body_q.numpy().ravel(), state_0.joint_qd.numpy()]))
    return solver, np.asarray(trajectory), solver._impulses.numpy()


def test_sparse_direct_sweep_row_offset_matches_the_full_layout(test, device):
    """sweep: closure_sweep_row_offset stores no J / Y row of a world's leading factored rows, bit for bit.

    The four-bar's one BALL closure takes each world's first 3 row slots. With a row budget the worlds fill, their
    last live rows share memory with the next world's unstored closure rows, so any write below them would show.
    One articulation per world with joint limits, joint friction and contact torsion (host rows, whose J is read and
    written back on the host); and the four-bar with a second articulation (a paddle with limits, its own size group)
    and a free box (also its own group), torsion on the device: every group's J / Y and the world J / Y take the
    layout, the mechanism's group J is the world J's block, and the trajectories, joint velocities and impulses are
    identical to the full layout's.
    """
    cases = (
        ("one_articulation", lambda: _build_landing_four_bar(device), 16, {}),
        ("paddle_and_box", lambda: _build_landing_four_bar_with_paddle(device), 24, {"contact_torsion_device": True}),
    )
    for name, build, rows, kw in cases:
        with test.subTest(case=name):
            runs = []
            for offset in (False, True):
                model = build()
                _row_offset_scene(model)
                overrides = {**_SPARSE_SWEEP, "closure_sweep_row_offset": offset}
                runs.append(_row_offset_run(device, model, overrides, rows, **kw))
            (full, traj, impulses), (solver, traj_ro, impulses_ro) = runs
            buf = solver._closure_direct_sparse
            test.assertEqual(buf.row_offset, 3)
            np.testing.assert_array_equal(buf.status.numpy(), 0)
            # The live rows reach the slots aliased with the next world's closure rows.
            test.assertGreater(int(solver._constraint_count.numpy().max()), rows - buf.row_offset)
            test.assertTrue(np.isfinite(traj).all())
            np.testing.assert_array_equal(traj_ro, traj)
            np.testing.assert_array_equal(impulses_ro, impulses)
            full_buffers = {a.ptr: a.capacity for a in (full._J_world, full._Y_world, *full._J_by_size.values())}
            full_buffers.update({a.ptr: a.capacity for a in full._Y_by_size.values()})
            test.assertLess(sum(a.capacity for a in solver._ds_row_offset_storage), sum(full_buffers.values()))
            if name == "paddle_and_box":
                test.assertFalse(solver._jy_world_aliased)
                test.assertTrue(solver._ds_mech_j_in_world)
                test.assertGreater(len(solver._size_groups), 2)


def _disable_closures(model, worlds, mimic_worlds=()):
    """Disable the BALL closure of each world in ``worlds`` (``Model.joint_enabled``) and the mimic joint equality of
    each world in ``mimic_worlds``, in place."""
    balls = np.flatnonzero(model.joint_type.numpy() == newton.JointType.BALL)
    _set_joint_enabled(model, balls[list(worlds)], False)
    if mimic_worlds:
        enabled = model.mujoco.equality_constraint_enabled.numpy()
        enabled[list(mimic_worlds)] = False
        model.mujoco.equality_constraint_enabled.assign(enabled)


def test_sparse_direct_sweep_row_offset_keeps_disabled_factored_rows_in_place(test, device):
    """sweep: a disabled closure or factored mimic row keeps its ``R0`` factored slots in both row layouts, so
    closure_sweep_row_offset still matches the full layout bit for bit.

    A disabled factored row reserves no slot; under the row offset the rows after it then moved below ``R0``, into
    the unstored slots aliased with the previous world's last rows, and with refined responses their iterate sums were
    written before their world's ``cZ`` rows (before ``cZ`` itself in world 0). The solve pads each world's free
    factored slots with inert closure rows in both layouts.

    ``two_worlds``: the four-bar of :func:`test_sparse_direct_sweep_row_offset_matches_the_full_layout` (2 worlds,
    16 rows) with the BALL closure disabled in world 0 or in world 1 (unpadded, world 1's run left the full layout's
    trajectory from step 12 and ``status[3]`` counted every step). ``mimic``: four landing four-bars with a flap whose
    mimic row is factored with the closure (``R0`` = 4), a 28-row budget that every world fills, the closure disabled
    in world 1 and the closure and the mimic's joint equality in world 2: same row types, impulses and dropped rows
    in both layouts, and worlds 0 and 3 as with every row enabled.
    """
    cases = [("two_worlds", 2, (w,), (), 16, lambda: _build_landing_four_bar(device), {}) for w in (0, 1)]
    cases.append(
        (
            "mimic",
            4,
            (1, 2),
            (2,),
            28,
            lambda: _build_landing_four_bar(device, worlds=4, flap_mimic=True),
            {"closure_direct_mimic": "factor", "contact_torsion_device": True},
        )
    )
    for name, worlds, closed_off, mimic_off, rows, build, extra in cases:
        with test.subTest(case=name, disabled=closed_off):
            overrides = {**_SPARSE_SWEEP}
            kw = dict(extra)
            if "closure_direct_mimic" in kw:
                overrides["closure_direct_mimic"] = kw.pop("closure_direct_mimic")
            runs = {}
            for offset, disabled in ((False, True), (True, True), (True, False)):
                model = build()
                _row_offset_scene(model)

                def setup(solver, disabled=disabled, closed_off=closed_off, mimic_off=mimic_off):
                    if disabled:
                        _disable_closures(solver.model, closed_off, mimic_off)

                runs[offset, disabled] = _row_offset_run(
                    device, model, {**overrides, "closure_sweep_row_offset": offset}, rows, setup=setup, **kw
                )
            (full, traj, impulses), (solver, traj_ro, impulses_ro) = runs[False, True], runs[True, True]
            _, traj_enabled, impulses_enabled = runs[True, False]
            buf = solver._closure_direct_sparse
            R0 = 4 if name == "mimic" else 3
            test.assertEqual(buf.row_offset, R0)
            test.assertTrue(np.isfinite(traj).all())
            np.testing.assert_array_equal(traj_ro, traj)
            np.testing.assert_array_equal(impulses_ro, impulses)
            counts = solver._constraint_count.numpy()
            np.testing.assert_array_equal(counts, full._constraint_count.numpy())
            np.testing.assert_array_equal(solver._row_type.numpy(), full._row_type.numpy())
            np.testing.assert_array_equal(solver._row_dropped_all.numpy(), full._row_dropped_all.numpy())
            np.testing.assert_array_equal(buf.status.numpy(), 0)
            # The disabled worlds' free factored slots are inert closure rows; their other rows start at R0.
            for w in closed_off:
                types = solver._row_type.numpy()[w, :R0]
                test.assertTrue(np.all((types == PGS_CONSTRAINT_TYPE_CONNECT) | (types == PGS_CONSTRAINT_TYPE_MIMIC)))
                test.assertGreater(int(counts[w]), R0)
            if name == "mimic":
                # Every world fills its budget, the disabled ones too.
                np.testing.assert_array_equal(counts, rows)
            # The worlds with every row enabled step as with every row of every world enabled.
            body_cols = model.body_count * 7
            bodies, dofs = body_cols // worlds, (traj_ro.shape[1] - body_cols) // worlds
            for w in sorted(set(range(worlds)) - set(closed_off)):
                cols = np.r_[w * bodies : (w + 1) * bodies, body_cols + w * dofs : body_cols + (w + 1) * dofs]
                np.testing.assert_array_equal(traj_ro[:, cols], traj_enabled[:, cols], err_msg=f"world {w}")
                np.testing.assert_array_equal(impulses_ro[w], impulses_enabled[w], err_msg=f"world {w}")


def _contact_ladder(device, offsets, constraint_max=128, overrides=None):
    """The closure ladder on the ground (its lowest tips start 1 cm into it) with the elim contact solve."""
    model = _build_closure_ladder(device, offsets=offsets, ground=True)
    elim = {**_SPARSE_DIRECT, "closure_direct_contacts": "elim", "closure_direct_contact_sweeps": 8}
    with kernel_overrides({**elim, **(overrides or {})}):
        solver = SolverSteel(
            model,
            iterations=2,
            update_mass_matrix_interval=1,
            articulation_constraint_max=constraint_max,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
        )
    return model, solver


def _compact_rows_JY(buf, count, w):
    """World ``w``'s contact rows as {slot: (J, Y)} over its DOFs, unpacked from the compact layout."""
    apath, na = buf.ancestors.numpy(), buf.na.numpy()
    cJ, cY, chead, base = (getattr(buf, n).numpy() for n in ("cJ", "cY", "chead", "cbase"))
    rows = {}
    for rc in range(min(int(count[w]) - int(base[w]), buf.C)):
        packed = int(chead[w, rc])
        j = np.zeros(buf.D)
        for side in range(buf.sides):
            head = ((packed >> (16 * side)) & 0xFFFF) - 1
            if head >= 0:
                for s in range(int(na[head])):
                    j[apath[head, s]] += cJ[w, rc, side * buf.KZ + s]
        rows[int(base[w]) + rc] = (j, cY[w, rc].astype(np.float64))
    return rows


def test_sparse_direct_contact_responses_match_float64(test, device):
    """elim: each contact row's response, its diagonal and its closure share through the closure factor, in float64.

    ``K = H + J_c^T W J_c`` is assembled densely in float64 from the solve's own closure rows, weights and mass
    matrix; the contact rows are unpacked from the compact layout (J by depth along the contact body's root path).
    A row's response is ``y_0 = K^-1 J^T`` refined ``closure_direct_contact_refinements`` times,
    ``K y_k = H y_(k-1)``, and with refinements the solve also stores the sum of the iterates ``sum_k y_k``, from which
    the sweep takes the closure rows' share ``-W J_c sum_k y_k`` of a unit push on the row. The step's impulses on all rows, closures included, must account for its
    velocity change, ``H (v_out - v_hat) = J^T lambda``: a closure share taken from the velocity change alone, as
    without refinements, breaks that balance by about the closure force once the responses are refined. Checked
    without refinements, with the default and with two, on the dense solve and on the block solve's three response kernels (several rows
    per warp, one row per warp, the whole block per row).
    """
    block = {"closure_direct_contact_refinements": 2, "closure_direct_dense_max_dofs": 0, "closure_ds_threads": 128}
    for case in (
        {"closure_direct_contact_refinements": 0},
        {},
        {"closure_direct_contact_refinements": 2},
        {**block, "closure_ds_contact_rows_per_warp": 2},
        {**block, "closure_ds_contact_rows_per_warp": 1},
        {**block, "closure_ds_contact_warps": 1},
    ):
        with test.subTest(**case):
            _check_contact_responses_against_float64(test, device, case)


def _check_contact_responses_against_float64(test, device, overrides):
    """One case of :func:`test_sparse_direct_contact_responses_match_float64`."""
    from newton._src.solvers.steel import closure_direct_compact, closure_direct_sparse  # noqa: PLC0415

    model, solver = _contact_ladder(device, offsets=[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)], overrides=overrides)
    buf = solver._closure_direct_sparse
    test.assertEqual(buf.sides, 1)  # the tips collide with the ground only
    if "closure_direct_dense_max_dofs" in overrides:
        test.assertFalse(buf.dense)
    refinements = buf.refine
    if "closure_direct_contact_refinements" in overrides:
        test.assertEqual(refinements, overrides["closure_direct_contact_refinements"])
    if "closure_ds_contact_rows_per_warp" in overrides:
        test.assertEqual((buf.yr, buf.yw > 0), (overrides["closure_ds_contact_rows_per_warp"], True))
    if "closure_ds_contact_warps" in overrides:
        test.assertEqual(buf.yw, 0)
    state, out = model.state(), model.state()
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    control = model.control()
    pipe = newton.CollisionPipeline(model)
    contacts = pipe.contacts()
    cap = {}
    original, original_sweeps = closure_direct_sparse.launch_solve, closure_direct_compact.launch_sweeps

    def wrapped(s, rhs, n, dt):
        cap["v_hat"] = s._v_out.numpy().copy()
        original(s, rhs, n, dt)
        for name in ("Jw", "swrow", "Ha", "cZ"):
            cap[name] = getattr(buf, name).numpy().copy()
        cap["diag"] = s._diag.numpy().copy()
        cap["count"] = s._constraint_count.numpy().copy()

    def wrapped_sweeps(s, *args):
        original_sweeps(s, *args)
        cap["v_out"] = s._v_out.numpy().copy()
        cap["impulses"] = s._impulses.numpy().copy()

    with (
        mock.patch.object(closure_direct_sparse, "launch_solve", wrapped),
        mock.patch.object(closure_direct_compact, "launch_sweeps", wrapped_sweeps),
    ):
        for _ in range(3):
            state.clear_forces()
            pipe.collide(state, contacts)
            solver.step(state, out, control, contacts, 1.0 / 120.0)
            state, out = out, state
    np.testing.assert_array_equal(buf.status.numpy(), 0)
    plan, D, KL, MAXR, KJ = buf.plan, buf.D, buf.KL, buf.MAXR, buf.KJ
    sup_dof, sup_count = buf.sup_dof.numpy().reshape(KL, KJ), buf.sup_count.numpy()
    rows_local = buf.rows_local.numpy()
    slots = solver._connect_slot.numpy()[buf.world_closure_start.numpy()[:, None] + np.arange(KL)]
    dofs = solver._world_dof_indices.numpy()
    checked = 0
    for w in range(buf.W):
        Ha = cap["Ha"][w].astype(np.float64)
        H = np.zeros((D, D))
        for d in range(D):
            for s in range(int(plan.na[d])):
                a = int(plan.ancestors[d, s])
                H[d, a] = H[a, d] = Ha[d, s]
        K = H.copy()
        # J^T lambda over every row; the closure rows are stored scaled by sqrt(W).
        generalized_impulse = np.zeros(D)
        Jt = cap["Jw"][w].astype(np.float64).reshape(KL, MAXR, KJ)
        sw = cap["swrow"][w].astype(np.float64).reshape(KL, MAXR)
        for k in range(KL):
            for r in range(rows_local[k]):
                j = np.zeros(D)
                j[sup_dof[k, : sup_count[k]]] = Jt[k, r, : sup_count[k]]
                K += np.outer(j, j)
                if sw[k, r] > 0.0:  # a row with zero weight (no Jacobian) carries no impulse
                    generalized_impulse += j / sw[k, r] * cap["impulses"][w, slots[w, k] + r]
        for r, (j, y_gpu) in _compact_rows_JY(buf, cap["count"], w).items():
            generalized_impulse += j * cap["impulses"][w, r]
            if not j.any():
                continue
            y = np.linalg.solve(K, j)
            total = y.copy()
            for _ in range(refinements):
                y = np.linalg.solve(K, H @ y)
                total += y
            test.assertLess(np.linalg.norm(y_gpu - y) / np.linalg.norm(y), 2.0e-3, msg=f"world {w} row {r}")
            test.assertAlmostEqual(cap["diag"][w, r] - solver._cfm, j @ y, delta=2.0e-3 * (j @ y))
            if refinements:
                z_gpu = cap["cZ"][w, r - int(buf.cbase.numpy()[w])].astype(np.float64)
                test.assertLess(np.linalg.norm(z_gpu - total) / np.linalg.norm(total), 2.0e-3, msg=f"world {w} row {r}")
            checked += 1
        momentum = H @ (cap["v_out"][dofs[w]] - cap["v_hat"][dofs[w]]).astype(np.float64)
        test.assertLess(np.linalg.norm(generalized_impulse - momentum), 1.0e-2 * np.linalg.norm(momentum))
    test.assertGreater(checked, 4)


def test_sparse_direct_contact_elim_is_translation_invariant(test, device):
    """elim: the ladder on the ground steps alike at the origin and 256 m away (gaps, impulses, velocities).

    World 1 is world 0 translated, and every step both start from world 0's state. World poses 256 m out carry about
    1.5e-5 m of float32 rounding; closure gaps taken from them would carry it too, and the closure bias would turn it
    into impulses world 0 does not see. The remaining differences come from the lever arms of the motion subspaces,
    which still round at the world position: O(1e-5) relative per row. The ladder's base is fixed and its tips start
    1 cm into the ground; with the closures held rigid by the refined contact responses, the tips can leave the ground
    only by bending the loops, so the normal impulses grow with the sweep count as the serial sweep's do with its
    iterations (about 2.8e3 at 8 sweeps and 2e4 at 64, against 3e2 unrefined), and a few friction rows of that
    near-locked contact problem differ by up to 3.3% of the largest impulse (on an RTX PRO 6000; at most 1.1% with
    unrefined responses, which let the loops give).
    """
    shift = 256.0
    model, solver = _contact_ladder(device, offsets=[(0.0, 0.0, 0.0), (shift, shift, 0.0)])
    state, out = model.state(), model.state()
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    control = model.control()
    pipe = newton.CollisionPipeline(model)
    contacts = pipe.contacts()
    n_coords, n_dofs = model.joint_coord_count // 2, model.joint_dof_count // 2
    loaded = 0
    for _ in range(8):
        q, qd = state.joint_q.numpy(), state.joint_qd.numpy()
        q[n_coords:], qd[n_dofs:] = (
            q[:n_coords],
            qd[:n_dofs],
        )  # fixed-base trees: the joint coordinates do not see the translation
        state.joint_q.assign(q)
        state.joint_qd.assign(qd)
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        state.clear_forces()
        pipe.collide(state, contacts)
        solver.step(state, out, control, contacts, 1.0 / 120.0)
        count = solver._constraint_count.numpy()
        test.assertEqual(count[1], count[0])
        rows = int(count[0])
        types, imp = solver._row_type.numpy(), solver._impulses.numpy()
        np.testing.assert_array_equal(types[1, :rows], types[0, :rows])
        # The closures' raw gaps [m] before row normalization: world 1's closures follow world 0's.
        raw = solver._closure_direct_sparse.geom_row.numpy()[:, 3].reshape(2, -1)
        np.testing.assert_allclose(raw[1], raw[0], rtol=0.0, atol=1.0e-7)
        scale = np.abs(imp[0, :rows]).max()
        np.testing.assert_allclose(imp[1, :rows], imp[0, :rows], rtol=0.0, atol=5.0e-2 * scale)
        loaded += int((imp[0, :rows][types[0, :rows] == PGS_CONSTRAINT_TYPE_CONTACT] > 0).any())
        qd_out = out.joint_qd.numpy()
        np.testing.assert_allclose(
            qd_out[n_dofs:], qd_out[:n_dofs], rtol=0.0, atol=2.0e-2 * np.abs(qd_out[:n_dofs]).max()
        )
        # Closure gaps after the step [m], from float64 forward kinematics of each world's joint coordinates.
        gaps = _float64_closure_gaps(model, out.joint_q.numpy()).reshape(2, -1)
        np.testing.assert_allclose(gaps[1], gaps[0], rtol=0.0, atol=5.0e-5)
        state.assign(out)
    test.assertGreater(loaded, 0)


def test_sparse_direct_contact_elim_rejects_unsupported_options_at_construction(test, device):
    """elim: options the compact contact rows do not implement are rejected by the constructor.

    Checked at the first contact step instead, the error would come from inside the step, which may be the one being
    captured into a CUDA graph.
    """
    model = _build_landing_four_bar(device)
    for options in (
        {"friction_mode": "bisection", "friction_anchor_beta": 0.0},
        {"enable_joint_velocity_limits": True},
    ):
        for seam, direct in ((_SPARSE_ELIM, {}), ({}, _SPARSE_ELIM)):
            with (
                test.subTest(**options, seam=bool(seam)),
                kernel_overrides(seam),
                test.assertRaisesRegex(NotImplementedError, "elim"),
            ):
                SolverSteel(model, iterations=2, articulation_constraint_max=256, **direct, **options)


def test_sparse_direct_solve_rejects_world_layouts_it_cannot_factor(test, device):
    """The direct solve factors every world with world 0's static plan, so a world whose mechanism has another joint
    tree, other closures or other mimic rows is rejected at construction, also when it lies outside the 64
    articulations and the worlds 1, W / 2 and W - 1 the checks used to sample (world 2 of 200 ran on world 0's plan
    and landed 0.4 m off the serial sweep). Here world 2 of 100 differs. A world that only declares fixed siblings in
    another order has the same plan and is accepted. The sweep mode also names its layout limits: one loop-closed
    articulation per world, alone in its size group (a free rigid body is a 6-DOF articulation)."""

    def four_bar(builder, tree="std", closure="std", mimic="std", pads=None, root="free", y=0.0):
        # The landing four-bar's links; tree "alt" hangs crank 1 from the coupler and closes it to the base (same
        # 9 DOFs), closure "alt" closes the coupler to the base (same 3 rows), mimic "alt" swaps the mimic row's
        # follower and leader (same row count); mimic None adds no mimic row. pads "std" or "swapped" welds two pads
        # to crank 1, declared in that order, and closes the coupler to the first pad, at crank 1's tip. root "ball"
        # hangs the base from the world (a fixed-base 6-DOF mechanism); y [m] shifts the mechanism sideways.
        def at(x, z):
            return wp.transform(wp.vec3(x, 0.0, z), wp.quat_identity())

        base = builder.add_link(mass=1.0, inertia=wp.mat33(np.diag([0.002, 0.014, 0.014])))
        crank0 = builder.add_link(mass=0.2, inertia=wp.mat33(np.eye(3) * 1.0e-3))
        crank1 = builder.add_link(mass=0.2, inertia=wp.mat33(np.eye(3) * 1.0e-3))
        coupler = builder.add_link(mass=0.3, inertia=wp.mat33(np.eye(3) * 2.0e-3))
        hinge = {"axis": wp.vec3(0.0, 1.0, 0.0)}
        anchor = wp.transform(wp.vec3(0.0, y, 0.3), wp.quat_identity())
        joints = [
            builder.add_joint_free(base, parent_xform=anchor)
            if root == "free"
            else builder.add_joint_ball(-1, base, parent_xform=anchor),
            builder.add_joint_revolute(base, crank0, parent_xform=at(-0.15, 0.0), child_xform=at(0.0, 0.1), **hinge),
            builder.add_joint_revolute(
                crank0, coupler, parent_xform=at(0.0, -0.1), child_xform=at(-0.15, 0.0), **hinge
            ),
        ]
        if tree == "std":
            joints.append(
                builder.add_joint_revolute(base, crank1, parent_xform=at(0.15, 0.0), child_xform=at(0.0, 0.1), **hinge)
            )
            loop = (coupler, crank1, at(0.15, 0.0), at(0.0, -0.1))
        else:
            joints.append(
                builder.add_joint_revolute(
                    coupler, crank1, parent_xform=at(0.15, 0.0), child_xform=at(0.0, -0.1), **hinge
                )
            )
            loop = (base, crank1, at(0.15, 0.0), at(0.0, 0.1))
        if closure == "alt":
            loop = (base, coupler, at(0.15, -0.2), at(0.15, 0.0))
        if pads is not None:
            tip = builder.add_link(mass=0.02, inertia=wp.mat33(np.eye(3) * 1.0e-5))
            side = builder.add_link(mass=0.02, inertia=wp.mat33(np.eye(3) * 1.0e-5))
            welds = ((tip, at(0.0, -0.1)), (side, at(0.0, 0.0)))
            for pad, xform in welds if pads == "std" else welds[::-1]:
                joints.append(builder.add_joint_fixed(crank1, pad, parent_xform=xform))
            loop = (coupler, tip, at(0.15, 0.0), wp.transform_identity())
        builder.add_articulation(joints)
        builder.add_joint_ball(loop[0], loop[1], parent_xform=loop[2], child_xform=loop[3])
        if mimic is not None:
            # The parallelogram keeps both cranks at the same angle, so either one can follow the other.
            follower, leader = (joints[3], joints[1]) if mimic == "std" else (joints[1], joints[3])
            builder.set_joint_mimic(follower, leader)

    def free_box(builder):
        box = builder.add_body(xform=wp.transform(wp.vec3(0.6, 0.0, 0.1), wp.quat_identity()), mass=0.2)
        builder.add_shape_box(box, hx=0.03, hy=0.03, hz=0.03)

    def build(worlds, fill):
        builder = newton.ModelBuilder()
        for w in range(worlds):
            world = newton.ModelBuilder()
            fill(world, w)
            builder.add_world(world, xform=wp.transform(wp.vec3(2.0 * w, 0.0, 0.0), wp.quat_identity()))
        return builder.finalize(device=device)

    plain, elim, sweep = _SPARSE_DIRECT, _SPARSE_ELIM, _SPARSE_SWEEP
    factored = {"closure_direct_mimic": "factor"}
    no_mimic = ((plain, "off"), (elim, "elim"), (sweep, "sweep"))
    with_mimic = (
        (elim, "elim"),
        ({**elim, **factored}, "elim, mimic factor"),
        ({**plain, **factored}, "mimic factor"),
        (sweep, "sweep"),
        ({**sweep, **factored}, "sweep, mimic factor"),
    )
    sweep_only = ((sweep, "sweep"),)
    cases = (
        ("tree", lambda b, w: four_bar(b, tree="alt" if w == 2 else "std", mimic=None), no_mimic, "identical"),
        ("closures", lambda b, w: four_bar(b, closure="alt" if w == 2 else "std", mimic=None), no_mimic, "closures"),
        ("mimic rows", lambda b, w: four_bar(b, mimic="alt" if w == 2 else "std"), with_mimic, "mimic rows differ"),
        ("sizes", lambda b, w: four_bar(b, root="ball" if w == 2 else "free", mimic=None), sweep_only, "DOF count"),
        ("two mechanisms", lambda b, w: (four_bar(b, mimic=None), four_bar(b, y=0.5, mimic=None)), sweep_only, "one"),
        ("free body", lambda b, w: (four_bar(b, root="ball", mimic=None), free_box(b)), sweep_only, "free rigid body"),
    )
    for name, fill, modes, message in cases:
        model = build(100, fill)
        for overrides, mode in modes:
            with (
                test.subTest(case=name, mode=mode),
                kernel_overrides(overrides),
                test.assertRaisesRegex(NotImplementedError, message),
            ):
                SolverSteel(model, iterations=2, articulation_constraint_max=64)
    # The 100 identical worlds the failing ones are built from are accepted, and so is world 2 declaring the welded
    # pads in the other order: the closed pad's local joint moves, its DOFs do not.
    accepted = (
        ("identical", lambda b, w: four_bar(b)),
        ("fixed siblings reordered", lambda b, w: four_bar(b, pads="swapped" if w == 2 else "std")),
    )
    for name, fill in accepted:
        model = build(100, fill)
        for overrides, mode in with_mimic:
            with test.subTest(case=name, mode=mode), kernel_overrides(overrides):
                SolverSteel(model, iterations=2, articulation_constraint_max=64)


def test_dense_direct_closure_solve_matches_the_block_solve(test, device):
    """The dense per-thread closure solve writes what the sparse block solve writes, to float32 rounding.

    The landing four-bar (9 DOFs) takes the dense kernel by default. At every solve of its 240-step landing, both
    kernels run from the same inputs: the scaled rows, weights and ``diag(K)`` agree to float32 rounding, the contact
    responses and diagonals to 2e-4, the velocity change to 2e-3 and the closure impulses (a difference of two terms
    of order ``1 / eps``) to 1e-2, all relative to their largest entry. The two trajectories agree to 0.1 mm.
    """
    from newton._src.solvers.steel import closure_direct_sparse  # noqa: PLC0415

    buffers = ("Jw", "qrow", "swrow", "kdiag", "cY", "status")
    arrays = ("_v_out", "_impulses", "_diag")
    tolerances = {"Jw": 1e-5, "qrow": 5e-5, "swrow": 1e-5, "kdiag": 1e-5, "cY": 2e-4, "_diag": 2e-4}
    tolerances.update({"_v_out": 2e-3, "_impulses": 1e-2})
    worst = dict.fromkeys(tolerances, 0.0)
    original = closure_direct_sparse.launch_solve

    def both(s, rhs, n, dt):
        buf = s._closure_direct_sparse
        test.assertTrue(buf.dense)
        before = {k: getattr(buf, k).numpy().copy() for k in buffers}
        before.update({k: getattr(s, k).numpy().copy() for k in arrays})
        out = {}
        for dense in (False, True):
            for k in buffers:
                getattr(buf, k).assign(before[k])
            for k in arrays:
                getattr(s, k).assign(before[k])
            buf.dense = dense
            original(s, rhs, n, dt)
            out[dense] = {k: getattr(buf, k).numpy().astype(np.float64) for k in buffers}
            out[dense].update({k: getattr(s, k).numpy().astype(np.float64) for k in arrays})
        np.testing.assert_array_equal(out[True]["status"], out[False]["status"])
        for k in tolerances:
            a, b = out[False][k], out[True][k]
            if k == "_v_out":
                a, b = a - before[k], b - before[k]
            worst[k] = max(worst[k], float(np.abs(a - b).max() / max(np.abs(a).max(), 1.0e-12)))

    overrides = {**_SPARSE_ELIM, "closure_direct_eps": 1.0e-3, "closure_direct_contact_sweeps": 4}
    with mock.patch.object(closure_direct_sparse, "launch_solve", both):
        solver, dense, _ = _four_bar_drop(device, overrides, iterations=2)
    for k, tol in tolerances.items():
        test.assertLess(worst[k], tol, msg=k)
    np.testing.assert_array_equal(solver._closure_direct_sparse.status.numpy(), 0)
    solver, block, _ = _four_bar_drop(device, {**overrides, "closure_direct_dense_max_dofs": 0}, iterations=2)
    test.assertFalse(solver._closure_direct_sparse.dense)
    test.assertLess(np.linalg.norm(dense - block, axis=2).max(), 1.0e-4)


def test_dense_direct_closure_solve_is_as_accurate_as_the_block_solve(test, device):
    """On an ill-conditioned closure system the dense solve is about as close to float64 as the block solve.

    Sixty-four 9-unit scissor linkages (23 DOFs, the dense kernel by default) folded to 35 deg, every joint at up to
    0.5 rad/s, follow the block solve for 30 steps. At every solve both kernels run from the same inputs and each
    world's velocity change is compared with a float64 solve of that kernel's own rows. ``K``'s scaled condition
    number is about 1e6, so both are off by about 1% on average. The dense kernel once added each closure row into
    ``K`` separately and was 1.4x to 1.5x further off; summing each closure's rows first, as the block solve does,
    brings it to 1.1x.
    """
    from newton._src.solvers.steel import closure_direct_sparse  # noqa: PLC0415

    model = _build_scissor_linkage(device, 9, angle=float(np.radians(35.0)), worlds=64)
    with kernel_overrides({"closure_direct_factor": "sparse", "closure_direct_eps": 1.0e-3}):
        solver = SolverSteel(model, iterations=2, update_mass_matrix_interval=1, articulation_constraint_max=72)
    buf = solver._closure_direct_sparse
    test.assertTrue(buf.dense)
    test.assertEqual(buf.D, 23)
    buffers = ("Jw", "qrow", "swrow", "kdiag", "status")
    arrays = ("_v_out", "_impulses")
    errors = {True: [], False: []}
    original = closure_direct_sparse.launch_solve

    def both(s, rhs, n, dt):
        before = {k: getattr(buf, k).numpy().copy() for k in buffers}
        before.update({k: getattr(s, k).numpy().copy() for k in arrays})
        cap = {"Ha": buf.Ha.numpy()}
        dofs = s._world_dof_indices.numpy()
        for dense in (True, False):  # the block solve last: the trajectory follows it
            for k in buffers:
                getattr(buf, k).assign(before[k])
            for k in arrays:
                getattr(s, k).assign(before[k])
            buf.dense = dense
            original(s, rhs, n, dt)
            cap.update(Jw=buf.Jw.numpy(), qrow=buf.qrow.numpy())
            dv = s._v_out.numpy().astype(np.float64) - before["_v_out"].astype(np.float64)
            for w in range(buf.W):
                ref = _scissor_float64_step(solver, cap, world=w)
                errors[dense].append(np.abs(dv[dofs[w]] - ref).max() / np.abs(ref).max())
        buf.dense = True

    state_0, state_1 = model.state(), model.state()
    qd = np.random.default_rng(0).uniform(-0.5, 0.5, model.joint_dof_count).astype(np.float32)
    state_0.joint_qd.assign(qd)
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    control = model.control()
    with mock.patch.object(closure_direct_sparse, "launch_solve", both):
        for _ in range(30):
            solver.step(state_0, state_1, control, None, 1.0 / 400.0)
            state_0, state_1 = state_1, state_0
    dense, block = np.asarray(errors[True]), np.asarray(errors[False])
    test.assertEqual(len(dense), 30 * 64)
    test.assertTrue(np.all(np.isfinite(dense)) and np.all(np.isfinite(block)))
    test.assertLess(dense.mean() / block.mean(), 1.25)


def _pattern_and_full_triangle(test, counts):
    """A ``closure_direct_sparse.launch_solve`` that runs the dense kernel on the whole triangle, then on the pattern.

    Both launches start from the same inputs and must write the same bits; the pattern launch runs last, so the step
    continues from it. ``counts`` tallies the compared solves and contact-response rows.
    """
    from newton._src.solvers.steel import closure_direct_sparse  # noqa: PLC0415

    buffers = ("Jw", "qrow", "swrow", "kdiag", "cY", "status")
    arrays = ("_v_out", "_impulses", "_diag")
    original = closure_direct_sparse.launch_solve

    def run(s, rhs, n, dt):
        buf = s._closure_direct_sparse
        test.assertTrue(buf.dense)
        before = {k: getattr(buf, k).numpy().copy() for k in buffers}
        before.update({k: getattr(s, k).numpy().copy() for k in arrays})
        out = {}
        for pattern in (False, True):
            for k in buffers:
                getattr(buf, k).assign(before[k])
            for k in arrays:
                getattr(s, k).assign(before[k])
            buf.dense_pattern = pattern
            original(s, rhs, n, dt)
            out[pattern] = {k: getattr(buf, k).numpy() for k in buffers}
            out[pattern].update({k: getattr(s, k).numpy() for k in arrays})
        for k in (*buffers, *arrays):
            np.testing.assert_array_equal(out[True][k].view(np.uint32), out[False][k].view(np.uint32), err_msg=k)
        counts["solves"] += 1
        counts["contact_rows"] += int(np.abs(out[True]["cY"]).sum(axis=-1).astype(bool).sum())

    return run


def test_dense_direct_closure_solve_stores_only_the_fill_pattern(test, device):
    """The dense kernel keeps only the factor's fill pattern and writes what the whole triangle writes, bit for bit.

    Entries of the factor of ``P K P^T`` outside the fill pattern of its symbolic elimination are exact zeros, so the
    kernel skips them without changing an output bit. Both kernels run from the same inputs at every solve, with elim
    contacts (closure rows, impulses, velocity, contact responses and diagonals): the landing four-bar's 240-step
    landing, whose 9-DOF factor is full, and 60 steps of the closure ladder on the ground (20 DOFs). The ladder's
    factor keeps 108 of the triangle's 210 entries in the plan's elimination order, which fills in nothing; the
    ladder runs in the reverse order, which does fill in, so the skipped entries include fill-free ones and the kept
    ones include fill.
    """
    from newton._src.solvers.steel import closure_direct_dense, closure_direct_sparse  # noqa: PLC0415

    counts = {"solves": 0, "contact_rows": 0}
    overrides = {**_SPARSE_ELIM, "closure_direct_eps": 1.0e-3, "closure_direct_contact_sweeps": 4}
    with mock.patch.object(closure_direct_sparse, "launch_solve", _pattern_and_full_triangle(test, counts)):
        _four_bar_drop(device, overrides, iterations=2)
    test.assertEqual(counts["solves"], 240)
    test.assertGreater(counts["contact_rows"], 0)

    model, solver = _contact_ladder(device, offsets=[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)])
    buf = solver._closure_direct_sparse
    test.assertTrue(buf.dense)
    test.assertEqual(buf.D, 20)
    test.assertEqual(sum(len(col) for col in closure_direct_dense.factor_pattern(buf.dense_key)), 108)
    key = list(buf.dense_key)
    key[9] = tuple(reversed(key[9]))  # the elimination order
    buf.dense_key = tuple(key)
    entries = sum(len(col) for col in closure_direct_dense.factor_pattern(buf.dense_key))
    test.assertGreater(entries, 108)
    test.assertLess(entries, 210)
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    control = model.control()
    pipe = newton.CollisionPipeline(model)
    contacts = pipe.contacts()
    counts.update(solves=0, contact_rows=0)
    with mock.patch.object(closure_direct_sparse, "launch_solve", _pattern_and_full_triangle(test, counts)):
        for _ in range(60):
            state_0.clear_forces()
            pipe.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, 1.0 / 120.0)
            state_0, state_1 = state_1, state_0
    test.assertEqual(counts["solves"], 60)
    test.assertGreater(counts["contact_rows"], 0)


def test_dense_direct_closure_solve_is_chosen_by_factor_size_and_world_count(test, device):
    """By default the dense kernel takes small factors at any world count and larger ones only at large counts.

    The closure ladder of 6 units (30 DOFs) has a sparse factor of 195 entries and takes the dense kernel at 2 worlds;
    the 12-unit scissor (29 DOFs) has a full factor of 435 entries and keeps the block solve at 2 worlds, as it would
    up to 4,095. ``closure_direct_dense_max_dofs`` overrides the choice either way.
    """
    from newton._src.solvers.steel import closure_direct_dense  # noqa: PLC0415

    def dense(model, overrides=None, constraint_max=128):
        with kernel_overrides({**_SPARSE_DIRECT, **(overrides or {})}):
            buf = SolverSteel(model, iterations=2, articulation_constraint_max=constraint_max)._closure_direct_sparse
        return buf.dense, buf.D, buf.dense_entries, buf.dense_lanes

    ladder = _build_closure_ladder(device, offsets=[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)], units=6)
    test.assertEqual(dense(ladder), (True, 30, 195, 4))
    test.assertFalse(dense(ladder, {"closure_direct_dense_max_dofs": 24})[0])
    scissor = _build_scissor_linkage(device, 12, angle=float(np.radians(35.0)), worlds=2)
    test.assertEqual(dense(scissor), (False, 29, 435, 4))
    test.assertTrue(dense(scissor, {"closure_direct_dense_max_dofs": 32})[0])
    test.assertFalse(closure_direct_dense.dense_chosen(29, 435, 4095))
    test.assertTrue(closure_direct_dense.dense_chosen(29, 435, 4096))
    test.assertEqual(closure_direct_dense.dense_lanes(435, 16384), 2)


def _checked_sweep(test, original, solver, G, *args):
    """Run ``original`` (``closure_direct_compact.launch_sweeps``) and require one tiled launch of ``ceil(W / G)`` warps.

    The launch's ``dim`` is recorded from ``wp.launch_tiled`` itself, so a sweep that ignores the packing (one warp per
    world, or another number of worlds per warp) fails here even when its results match.
    """
    dims = []
    launch_tiled = wp.launch_tiled

    def recorded(*a, **kw):
        dims.append(list(kw["dim"] if "dim" in kw else a[1]))
        return launch_tiled(*a, **kw)

    with mock.patch.object(wp, "launch_tiled", recorded):
        original(solver, *args)
    W = solver._closure_direct_sparse.W
    test.assertEqual(dims, [[-(-W // G)]], msg=f"G={G} sweep launch over {W} worlds")


def _packed_sweeps(test, G, record=None):
    """A ``closure_direct_compact.launch_sweeps`` that runs every sweep unpacked and with ``G`` worlds per warp.

    Both launches start from the same velocities and impulses; the packed one runs last, so the step continues from
    it. ``record`` collects the per-world velocity changes and impulses of both launches and the status counters.
    Each sweep must be one tiled launch of ``ceil(W / g)`` warps for ``W`` worlds at ``g`` worlds per warp, so a
    sweep that ignores the packing fails here rather than solving the same rows one world per warp.
    """
    from newton._src.solvers.steel import closure_direct_compact  # noqa: PLC0415

    original = closure_direct_compact.launch_sweeps

    def run(s, rhs, iterations, friction_start_iteration):
        buf = s._closure_direct_sparse
        before = {k: getattr(s, k).numpy().copy() for k in ("_v_out", "_impulses")}
        status = buf.status.numpy().copy()
        out = {}
        for g in (1, G):
            for k, v in before.items():
                getattr(s, k).assign(v)
            buf.status.assign(status)
            buf.compact_g = g
            _checked_sweep(test, original, s, g, rhs, iterations, friction_start_iteration)
            out[g] = {k: getattr(s, k).numpy().astype(np.float64) for k in before}
            out[g]["_v_out"] -= before["_v_out"]
            out[g]["status"] = buf.status.numpy()
        test.assertEqual(buf.compact_g, G)
        if record is not None:
            record.append(out)

    return run


def test_packed_contact_sweep_matches_the_unpacked_sweep(test, device):
    """elim: the compact contact sweep with several worlds per warp solves what one world per warp solves.

    At every sweep of the landing four-bar's 240-step landing, both launches run from the same inputs, with 4 worlds
    per warp (8 lanes each) and with 16 (2 lanes each). A contact row's support is at most 8 DOFs, one per lane at 8
    lanes, so the sub-warp sums add the same nonzero terms in the same order: velocities, impulses and status are
    bitwise equal. At 2 lanes the sums group the terms differently and agree to float32 rounding: velocity changes
    to 1e-5 and impulses to 1e-4, relative to their largest entry, with equal status. Every packed sweep launches
    ``ceil(W / G)`` warps.
    """
    from newton._src.solvers.steel import closure_direct_compact  # noqa: PLC0415

    overrides = {**_SPARSE_ELIM, "closure_direct_eps": 1.0e-3, "closure_direct_contact_sweeps": 4}
    for G, tolerance in ((4, 0.0), (16, {"_v_out": 1.0e-5, "_impulses": 1.0e-4})):
        record = []
        with mock.patch.object(closure_direct_compact, "launch_sweeps", _packed_sweeps(test, G, record)):
            solver, _, _ = _four_bar_drop(device, overrides, iterations=2)
        test.assertEqual(len(record), 240)
        np.testing.assert_array_equal(solver._closure_direct_sparse.status.numpy(), 0)
        for step, out in enumerate(record):
            np.testing.assert_array_equal(out[G]["status"], out[1]["status"])
            for k in ("_v_out", "_impulses"):
                a, b = out[1][k], out[G][k]
                if tolerance == 0.0:
                    np.testing.assert_array_equal(b, a, err_msg=f"G={G} step {step} {k}")
                else:
                    error = np.abs(a - b).max() / max(np.abs(a).max(), 1.0e-12)
                    test.assertLessEqual(error, tolerance[k], msg=f"G={G} step {step} {k}")


def test_packed_contact_sweep_handles_partial_warps_and_uneven_contacts(test, device):
    """elim: worlds that share a warp sweep independently, and a last warp with fewer worlds than G is safe.

    Six landing four-bars start at different heights, so at most steps the worlds of a warp have different contact
    counts, and some have none (and leave the sweep at once) while their warp mates sweep. At 4 worlds per warp the
    last warp holds two worlds. Each world's trajectory and last impulses equal the unpacked run's bitwise (each
    world's support fits its 8 lanes), and a packed run repeats bitwise (``RUN_TO_RUN``), also at 16 worlds per warp
    (2 lanes each), where the sums differ from the unpacked run's in rounding: the landing amplifies that to 0.11 mm
    at its peak (step 109), and the four-bars come to rest within 3.3e-6 m of the unpacked run. Every sweep is one
    launch of ``ceil(6 / G)`` warps: 6 unpacked, 2 at G = 4 and 1 at G = 16.
    """
    from newton._src.solvers.steel import closure_direct_compact  # noqa: PLC0415

    heights = [0.0, 0.15, 0.03, 0.3, 0.08, 0.2]
    overrides = {**_SPARSE_ELIM, "closure_direct_eps": 1.0e-3, "closure_direct_contact_sweeps": 4}
    counts = []
    swept = []
    original = closure_direct_compact.launch_sweeps

    def sweeps(G, rows=None):
        def run(s, *args):
            if rows is not None:
                rows.append(s._constraint_count.numpy() - s._closure_direct_sparse.cbase.numpy())
            _checked_sweep(test, original, s, G, *args)
            swept.append(G)

        return run

    with mock.patch.object(closure_direct_compact, "launch_sweeps", sweeps(1, counts)):
        _, unpacked, unpacked_last = _four_bar_drop(device, overrides, 2, worlds=6, heights=heights)
    rows = np.maximum(np.asarray(counts), 0)
    # The test's premise: warp mates (worlds 0-3, 4-5 at G = 4) differ in contact count, and some have none.
    mates = (rows[:, :4], rows[:, 4:])
    test.assertTrue(any(((m == 0).any(axis=1) & (m > 0).any(axis=1)).any() for m in mates))
    test.assertTrue(any(((m.min(axis=1) > 0) & (m.min(axis=1) != m.max(axis=1))).any() for m in mates))
    for G in (4, 16):
        with mock.patch.object(closure_direct_compact, "launch_sweeps", sweeps(G)):
            packed = [
                _four_bar_drop(
                    device, {**overrides, "closure_compact_worlds_per_warp": G}, 2, worlds=6, heights=heights
                )
                for _ in range(2)
            ]
        test.assertEqual(packed[0][0]._closure_direct_sparse.compact_g, G)
        others = {"repeat": packed[1][1:]}
        if G == 4:
            others["unpacked"] = (unpacked, unpacked_last)
        for what, (traj, last) in others.items():
            np.testing.assert_array_equal(packed[0][1], traj, err_msg=f"G={G} {what}")
            for kind in ("contact", "closure"):
                for a, b in zip(packed[0][2][kind], last[kind], strict=True):
                    np.testing.assert_array_equal(a, b, err_msg=f"G={G} {what} {kind}")
        apart = np.linalg.norm(packed[0][1] - unpacked, axis=2)
        test.assertLess(apart.max(), 5.0e-4)
        test.assertLess(apart[-1].max(), 2.0e-5)
    test.assertEqual(sorted(set(swept)), [1, 4, 16])


def test_packed_contact_sweep_sizes_shared_memory_from_the_device(test, device):
    """The packed sweep's shared memory, G worlds' velocities, impulses and row metadata, fits the device's limit.

    An explicit ``closure_compact_worlds_per_warp`` that does not fit raises at construction, as does one that is not
    a power of two dividing 32; the automatic choice halves G until it fits.
    """
    from newton._src.solvers.steel import closure_direct_compact, closure_direct_sparse  # noqa: PLC0415

    dev = wp.get_device(device)
    model = _build_landing_four_bar(device)

    def build(G):
        with kernel_overrides({**_SPARSE_ELIM, "closure_compact_worlds_per_warp": G}):
            return SolverSteel(model, iterations=2, articulation_constraint_max=256)

    buf = build(4)._closure_direct_sparse
    test.assertEqual(buf.compact_g, 4)
    per_world = closure_direct_compact.sweep_smem_bytes(buf.D, buf.C, 1)
    test.assertEqual(closure_direct_compact.sweep_smem_bytes(buf.D, buf.C, 4), 4 * per_world)
    with test.assertRaisesRegex(ValueError, "closure_compact_worlds_per_warp"):
        build(3)
    limit = 4 * per_world + closure_direct_sparse.WARP_STATIC_SMEM
    with mock.patch.object(dev, "max_shared_memory_per_block", limit):
        test.assertEqual(build(4)._closure_direct_sparse.compact_g, 4)
        with test.assertRaisesRegex(ValueError, "shared memory"):
            build(8)
        with mock.patch.object(closure_direct_compact, "auto_worlds_per_warp", lambda *args: 16):
            test.assertEqual(closure_direct_compact.worlds_per_warp(buf.D, buf.C, 65536, dev), 4)


def _closure_option_run(device, overrides, steps=40, **solver_kwargs):
    """Drop the landing four-bar with its flap mimic for ``steps`` steps; return the solver and, per step, the body
    poses and twists and the joint coordinates and velocities. ``steps=0`` only builds the solver."""
    model = _build_landing_four_bar(device, worlds=2, flap_mimic=True)
    with kernel_overrides(overrides):
        solver = SolverSteel(
            model,
            iterations=2,
            update_mass_matrix_interval=1,
            articulation_constraint_max=256,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            **solver_kwargs,
        )
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    control = model.control()
    pipe = newton.CollisionPipeline(model)
    contacts = pipe.contacts()
    frames = []
    for _ in range(steps):
        state_0.clear_forces()
        pipe.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, 1.0 / 120.0)
        state_0, state_1 = state_1, state_0
        frames.append(
            np.concatenate(
                [
                    state_0.body_q.numpy().ravel(),
                    state_0.body_qd.numpy().ravel(),
                    state_0.joint_q.numpy(),
                    state_0.joint_qd.numpy(),
                ]
            )
        )
    return solver, np.asarray(frames)


def _closure_option_effects(solver):
    """What the articulated-body and loop-closure options select inside a solver."""
    effects = {
        "articulated_body_sizes": sorted(solver._articulated_body_sizes),
        "ab_cap": solver._parallel_tree_ab_factor_max_articulations,
        "direct": solver._closure_ds_active,
        "eps": solver._closure_direct_eps,
        "pivot": (solver._closure_direct_pivot_floor, solver._closure_direct_pivot_shift),
        "bias": (solver._closure_direct_bias, solver._closure_direct_timeconst, solver._closure_direct_dampratio),
        "contacts": (
            solver._closure_ds_contacts,
            solver._closure_ds_contact_sweeps,
            solver._closure_ds_contact_refinements,
        ),
        "row_offset": solver._ds_row_offset,
    }
    buf = solver._closure_direct_sparse
    if buf is not None:
        effects["kernels"] = (
            buf.mimic_mode,
            buf.dense,
            buf.dense_lanes,
            buf.dense_threads,
            buf.threads,
            buf.BC,
            buf.yw,
            buf.yr,
            buf.compact_g,
        )
    return effects


_CLOSURE_ELIM = {"closure_direct_factor": "sparse", "closure_direct_contacts": "elim"}
_CLOSURE_BLOCK = {**_CLOSURE_ELIM, "closure_direct_dense_max_dofs": 0}
_CLOSURE_BLOCK_WIDE = {**_CLOSURE_BLOCK, "closure_ds_threads": 128}
_CLOSURE_IMPLICIT = {**_CLOSURE_ELIM, "closure_direct_bias": "implicit"}
_CLOSURE_SWEEP = {"closure_direct_factor": "sparse", "closure_direct_contacts": "sweep"}
# (option, value, base configuration through kernel_overrides, other constructor options): one option set on a base
# that it acts with.
_CLOSURE_OPTION_CASES = (
    ("mass_solve", "articulated_body", _CLOSURE_ELIM, {}),
    (
        "parallel_tree_ab_factor_max_articulations",
        0,
        {**_CLOSURE_ELIM, "mass_solve": "articulated_body"},
        {"parallel_tree": True},
    ),
    ("closure_direct_factor", "sparse", {"closure_direct_contacts": "elim"}, {}),
    ("closure_direct_eps", 1.0e-4, _CLOSURE_ELIM, {}),
    ("closure_direct_pivot_floor", 0.0, _CLOSURE_ELIM, {}),
    ("closure_direct_pivot_shift", 2.0e-3, _CLOSURE_ELIM, {}),
    ("closure_direct_bias", "implicit", _CLOSURE_ELIM, {}),
    ("closure_direct_timeconst", 0.01, _CLOSURE_IMPLICIT, {}),
    ("closure_direct_dampratio", 0.7, _CLOSURE_IMPLICIT, {}),
    # The factored mimic row lets the base build without a contact mode.
    ("closure_direct_contacts", "elim", {"closure_direct_factor": "sparse", "closure_direct_mimic": "factor"}, {}),
    ("closure_direct_contacts", "sweep", {"closure_direct_factor": "sparse", "closure_direct_mimic": "factor"}, {}),
    ("closure_direct_contact_sweeps", 8, _CLOSURE_ELIM, {}),
    ("closure_direct_contact_refinements", 0, _CLOSURE_ELIM, {}),
    ("closure_direct_mimic", "factor", _CLOSURE_ELIM, {}),
    ("closure_sweep_row_offset", True, _CLOSURE_SWEEP, {}),
    ("closure_direct_dense_max_dofs", 0, _CLOSURE_ELIM, {}),
    ("closure_dd_lanes", 2, _CLOSURE_ELIM, {}),
    ("closure_dd_threads", 128, _CLOSURE_ELIM, {}),
    ("closure_ds_threads", 64, _CLOSURE_BLOCK, {}),
    ("closure_ds_bc", 2, _CLOSURE_BLOCK, {}),
    ("closure_ds_contact_warps", 2, _CLOSURE_BLOCK_WIDE, {}),
    ("closure_ds_contact_rows_per_warp", 3, _CLOSURE_BLOCK_WIDE, {}),
    ("closure_compact_worlds_per_warp", 2, _CLOSURE_ELIM, {}),
)


def test_closure_option_matches_its_kernel_override(test, device, case):
    """An articulated-body or loop-closure constructor option steps bit for bit as the kernel override of the same
    name, and changes what the solver selects.

    The four-bar lands on its feet with a mimic-held flap, so the cases cover closure, contact and mimic rows. Each
    case sets one option on a base configuration given through ``kernel_overrides``.
    """
    name, value, base, kw = case
    seam, frames_seam = _closure_option_run(device, {**base, name: value}, **kw)
    solver, frames = _closure_option_run(device, base, **{name: value}, **kw)
    test.assertEqual(getattr(solver, name), value)
    test.assertEqual(getattr(seam, name), value)
    effects = _closure_option_effects(solver)
    test.assertEqual(effects, _closure_option_effects(seam))
    test.assertTrue(np.isfinite(frames).all())
    np.testing.assert_array_equal(frames, frames_seam)
    # The option reaches the solver (a base that needs the option to construct is skipped).
    if name != "closure_direct_factor":
        reference, _ = _closure_option_run(device, base, steps=0, **kw)
        test.assertNotEqual(effects, _closure_option_effects(reference))


def test_closure_option_defaults_keep_the_solver_choices(test, device):
    """Passing every articulated-body and loop-closure option at its default steps bit for bit as passing none, on
    the iterative closure sweep and on the direct solve, and leaves the kernel overrides as given."""
    from newton._src.solvers.steel.solver_steel import _KERNEL_OPTION_DEFAULTS  # noqa: PLC0415

    for base in ({}, {"closure_direct_factor": "sparse", "closure_direct_contacts": "elim"}):
        with test.subTest(base=base):
            reference, frames_reference = _closure_option_run(device, base)
            solver, frames = _closure_option_run(device, base, **_KERNEL_OPTION_DEFAULTS)
            test.assertEqual(solver._kernel_overrides, base)
            test.assertEqual(_closure_option_effects(solver), _closure_option_effects(reference))
            np.testing.assert_array_equal(frames, frames_reference)


def _general_sweep_run(device, model, overrides, G, iterations=2, steps=180, rows=64, matching=False, **kw):
    """Step ``model`` with ``general_sweep_worlds_per_warp=G``; return the solver, the per-step body poses and joint
    velocities, the last dense and free-body impulses, and the grid of every general-sweep launch.

    A general-sweep kernel carries ``worlds_per_warp``; its launches are recorded from ``wp.launch_tiled`` itself, so a
    sweep that ignores the packing fails the caller's launch check even when its results match.
    """
    launches = []
    launch_tiled = wp.launch_tiled

    def recorded(kernel, *a, **k):
        if hasattr(kernel, "worlds_per_warp"):
            launches.append((kernel.worlds_per_warp, list(k["dim"] if "dim" in k else a[0])))
        return launch_tiled(kernel, *a, **k)

    with kernel_overrides({**overrides, "general_sweep_worlds_per_warp": G}):
        solver = SolverSteel(
            model,
            iterations=iterations,
            update_mass_matrix_interval=1,
            articulation_constraint_max=rows,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            **kw,
        )
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    control = model.control()
    pipe = newton.CollisionPipeline(
        model, contact_matching="latest" if matching else "disabled", deterministic=wp.DeterministicMode.RUN_TO_RUN
    )
    contacts = pipe.contacts()
    trajectory = []
    with mock.patch.object(wp, "launch_tiled", recorded):
        for _ in range(steps):
            state_0.clear_forces()
            pipe.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, 1.0 / 120.0)
            state_0, state_1 = state_1, state_0
            trajectory.append(np.concatenate([state_0.body_q.numpy().ravel(), state_0.joint_qd.numpy()]))
    impulses = (solver._impulses.numpy(), solver._mf_impulses.numpy())
    return solver, np.asarray(trajectory), impulses, launches


def _limited_four_bar(device, worlds, heights):
    """The landing four-bar with crank limits that the landing reaches and joint friction on its tree joints."""
    model = _build_landing_four_bar(device, worlds, heights)
    in_tree = (model.joint_articulation.numpy() >= 0) & (model.joint_type.numpy() != newton.JointType.FREE)
    model.joint_friction.assign(np.where(np.repeat(in_tree, np.diff(model.joint_qd_start.numpy())), 0.05, 0.0))
    q, q_start, qd_start = model.joint_q.numpy(), model.joint_q_start.numpy(), model.joint_qd_start.numpy()
    lower, upper = model.joint_limit_lower.numpy(), model.joint_limit_upper.numpy()
    for j in np.flatnonzero(in_tree & (model.joint_type.numpy() == newton.JointType.REVOLUTE)):
        lower[qd_start[j]], upper[qd_start[j]] = q[q_start[j]] - 0.25, q[q_start[j]] + 0.12
    model.joint_limit_lower.assign(lower)
    model.joint_limit_upper.assign(upper)
    return model


def _star_four_bar(device, worlds, heights, alternate=True):
    """The landing four-bar with four flaps hinged on its base; flaps 1-3 mimic flap 0, which has a tenth of their
    mass and inertia (a strongly coupled mimic star, symmetric Nesterov sweeps). ``alternate``: odd worlds mimic only
    flaps 1-2 (no star), so a packed warp holds both kinds (the sparse direct solve needs the same mimic rows in every
    world)."""
    builder = newton.ModelBuilder()
    for w in range(worlds):
        builder.begin_world()
        base = builder.add_link(mass=1.0, inertia=wp.mat33(np.diag([0.002, 0.014, 0.014])))
        joints = [
            builder.add_joint_free(base, parent_xform=wp.transform(wp.vec3(float(w), 0.0, 0.3), wp.quat_identity()))
        ]
        cranks = []
        for x in (-0.15, 0.15):
            crank = builder.add_link(mass=0.2, inertia=wp.mat33(np.eye(3) * 1.0e-3))
            joints.append(
                builder.add_joint_revolute(
                    base,
                    crank,
                    axis=wp.vec3(0.0, 1.0, 0.0),
                    parent_xform=wp.transform(wp.vec3(x, 0.0, 0.0), wp.quat_identity()),
                    child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()),
                    target_ke=20.0,
                    target_kd=2.0,
                )
            )
            cranks.append(crank)
        coupler = builder.add_link(mass=0.3, inertia=wp.mat33(np.eye(3) * 2.0e-3))
        joints.append(
            builder.add_joint_revolute(
                cranks[0],
                coupler,
                axis=wp.vec3(0.0, 1.0, 0.0),
                parent_xform=wp.transform(wp.vec3(0.0, 0.0, -0.1), wp.quat_identity()),
                child_xform=wp.transform(wp.vec3(-0.15, 0.0, 0.0), wp.quat_identity()),
            )
        )
        flaps = []
        for k in range(4):
            scale = 0.1 if k == 0 else 1.0
            flap = builder.add_link(mass=0.05 * scale, inertia=wp.mat33(np.eye(3) * 1.0e-4 * scale))
            flaps.append(
                builder.add_joint_revolute(
                    base,
                    flap,
                    axis=wp.vec3(1.0, 0.0, 0.0),
                    parent_xform=wp.transform(wp.vec3(-0.1 + 0.07 * k, 0.03, 0.02), wp.quat_identity()),
                    child_xform=wp.transform(wp.vec3(0.0, -0.04, 0.0), wp.quat_identity()),
                )
            )
        builder.add_articulation(joints + flaps)
        builder.add_joint_ball(
            coupler,
            cranks[1],
            parent_xform=wp.transform(wp.vec3(0.15, 0.0, 0.0), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(0.0, 0.0, -0.1), wp.quat_identity()),
        )
        for k in (1, 2, 3) if w % 2 == 0 or not alternate else (1, 2):
            builder.set_joint_mimic(flaps[k], flaps[0], coeffs=(0.0, 1.0 - 0.2 * k))
        cfg = newton.ModelBuilder.ShapeConfig(density=0.0, mu=0.5, gap=0.01)
        for x in (-0.15, 0.15):
            for y in (-0.05, 0.05):
                builder.add_shape_sphere(
                    coupler, xform=wp.transform(wp.vec3(x, y, -0.02), wp.quat_identity()), radius=0.03, cfg=cfg
                )
        builder.end_world()
    builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.5, gap=0.01))
    model = builder.finalize(device=device)
    # The landing four-bar's tilt and shear (joint coordinates are relative to the free joint's parent frame).
    q, q_start = model.joint_q.numpy(), model.joint_q_start.numpy()
    tilt = np.array(wp.quat_from_axis_angle(wp.normalize(wp.vec3(0.4, 1.0, 0.0)), 0.35))
    for w, j in enumerate(np.flatnonzero(model.joint_type.numpy() == newton.JointType.FREE)):
        q[q_start[j] : q_start[j] + 3] = (0.0, 0.0, heights[w])
        q[q_start[j] + 3 : q_start[j] + 7] = tilt
        q[q_start[j] + 7 : q_start[j] + 9] = 0.4
    model.joint_q.assign(q)
    return model


def _box_stack(device, worlds, pendulum=False):
    """Four free boxes stacked on the ground per world, each world's stack offset and dropped from its own height;
    ``pendulum`` adds a world-hinged two-link pendulum beside each stack, clear of it and of the ground."""
    builder = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(density=500.0, mu=0.6, gap=0.01)
    for w in range(worlds):
        builder.begin_world()
        if pendulum:
            links = [builder.add_link(mass=0.2, inertia=wp.mat33(np.eye(3) * 1.0e-3)) for _ in range(2)]
            joints = [
                builder.add_joint_revolute(
                    -1,
                    links[0],
                    axis=wp.vec3(0.0, 1.0, 0.0),
                    parent_xform=wp.transform(wp.vec3(1.0, 0.0, 1.5), wp.quat_identity()),
                    child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.2), wp.quat_identity()),
                ),
                builder.add_joint_revolute(
                    links[0],
                    links[1],
                    axis=wp.vec3(0.0, 1.0, 0.0),
                    parent_xform=wp.transform(wp.vec3(0.0, 0.0, -0.2), wp.quat_identity()),
                    child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.2), wp.quat_identity()),
                ),
            ]
            builder.add_articulation(joints)
        for level in range(4):
            box = builder.add_body(
                xform=wp.transform(
                    wp.vec3(0.01 * level - 0.015 * w, 0.0, 0.055 + 0.105 * level + 0.02 * w),
                    wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.1 * level),
                )
            )
            builder.add_shape_box(box, hx=0.05, hy=0.05, hz=0.05, cfg=cfg)
        builder.end_world()
    builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.6, gap=0.01))
    return builder.finalize(device=device)


def _torsion_four_bar(device, worlds, heights):
    """The landing four-bar with contact torsion (a 2 cm torsion radius) on its feet and the ground."""
    model = _build_landing_four_bar(device, worlds, heights)
    set_torsion_radius(model, 0.02)
    return model


def test_packed_general_sweep_matches_one_world_per_warp(test, device):
    """The general sweep with several worlds per warp computes, bit for bit, what one world per warp computes.

    Six landing four-bars start at different heights, so warp mates differ in contact count and some have none while
    others sweep; at 4 worlds per warp the second warp holds two worlds. A packed world's lane keeps the partial sums
    of the one-world lanes it stands for and folds them in the one-world butterfly's order, so the sums, and with them
    the trajectories, joint velocities and impulses, are identical at 2, 4 and 8 worlds per warp (16, 8 and 4 lanes
    for 9 DOFs): with the direct solve's "sweep" mode (plain; Nesterov with contact warm start and the row offset)
    and on Steel's default serial path (plain; Nesterov with joint limits and joint friction); with contact torsion on
    the feet, whose spin rows' ``J v`` a packed lane sums the same way (serial with the host-prepared rows; "sweep" with
    Nesterov and the device-prepared rows) at 2 and 4 worlds per warp, torsion refusing 8 (4 lanes); and with mimic
    stars, whose symmetric Nesterov sweeps reverse the non-contact rows on odd sweeps (serial path, a star in every
    other world; "sweep" mode, a star in every world). Every general-sweep launch covers ``ceil(6 / G)`` warps.
    """
    heights = [0.0, 0.15, 0.03, 0.3, 0.08, 0.2]
    sweep = {**_SPARSE_SWEEP, "closure_direct_eps": 1.0e-3, "closure_direct_contact_sweeps": 4}
    cases = (
        ("sweep", _build_landing_four_bar, sweep, {}),
        (
            "sweep_nesterov_warmstart_row_offset",
            _build_landing_four_bar,
            {**sweep, "closure_direct_contact_sweeps": 8, "closure_sweep_row_offset": True},
            {"nesterov_momentum": True, "contact_warmstart": True, "matching": True},
        ),
        ("serial", _build_landing_four_bar, {}, {"iterations": 8}),
        (
            "serial_nesterov_limits_friction",
            _limited_four_bar,
            {},
            {"iterations": 8, "nesterov_momentum": True, "enable_joint_limits": True, "enable_joint_friction": True},
        ),
        ("serial_torsion", _torsion_four_bar, {}, {"iterations": 8}),
        (
            "sweep_torsion_device_nesterov",
            _torsion_four_bar,
            {**sweep, "closure_direct_contact_sweeps": 8},
            {"nesterov_momentum": True, "contact_torsion_device": True},
        ),
        ("serial_nesterov_mimic_star", _star_four_bar, {}, {"iterations": 8, "nesterov_momentum": True}),
        (
            "sweep_nesterov_mimic_star",
            functools.partial(_star_four_bar, alternate=False),
            {**sweep, "closure_direct_contact_sweeps": 8, "closure_direct_mimic": "sweep"},
            {"nesterov_momentum": True},
        ),
    )
    for name, build, overrides, kw in cases:
        with test.subTest(case=name):
            reference_solver, reference, reference_impulses, launches = _general_sweep_run(
                device, build(device, 6, heights), overrides, 1, **kw
            )
            if name.endswith("mimic_star"):
                test.assertTrue(reference_solver._symmetric_momentum)
                flags = [1, 1] * 3 if name.startswith("sweep") else [1, 0] * 3
                test.assertEqual(reference_solver._world_symmetric_momentum.numpy().tolist(), flags)
            test.assertTrue(launches)
            test.assertTrue(all(dim == [6] for _, dim in launches))
            test.assertTrue(np.isfinite(reference).all())
            # Contact torsion packs at most 4 worlds per warp (8 lanes).
            for G in (2, 4) if "torsion" in name else (2, 4, 8):
                solver, traj, impulses, launches = _general_sweep_run(
                    device, build(device, 6, heights), overrides, G, **kw
                )
                test.assertEqual(solver._mfgs_worlds_per_warp, G)
                test.assertTrue(launches)
                test.assertEqual({(g, d[0]) for g, d in launches}, {(G, -(-6 // G))}, msg=f"{name} G={G}")
                np.testing.assert_array_equal(traj, reference, err_msg=f"{name} G={G}")
                for a, b in zip(impulses, reference_impulses, strict=True):
                    np.testing.assert_array_equal(a, b, err_msg=f"{name} G={G}")
            if "torsion" in name:
                with (
                    test.assertRaisesRegex(ValueError, "contact torsion need 8 lanes"),
                    kernel_overrides({**overrides, "general_sweep_worlds_per_warp": 8}),
                ):
                    SolverSteel(build(device, 6, heights), articulation_constraint_max=64, **kw)


def test_packed_general_sweep_matches_with_free_bodies(test, device):
    """Free-body rows span 12 one-world lanes; a packed world needs at least 8 lanes for them (G <= 4).

    At 8 lanes body B's last four components run on lanes 0-3 a second time. The four-bar with a second articulation,
    a free box on its plate and one on the ground (free-body rows) in the direct solve's "sweep" mode (3 worlds: partial last warps), and a stack of free boxes on
    Steel's default serial path (5 worlds), are identical at 2 and 4 worlds per warp, also with the free-rigid rolling
    and spin rows and with the ``"coulomb_newton"`` contact update (lane 0 solves each free-body contact's three rows);
    8 raises at construction, and so does any packing beside the articulation-local solve fast path (the box
    stack with a contact-free pendulum per world), whose general sweep keeps one world per warp.
    """
    sweep = {**_SPARSE_SWEEP, "closure_direct_eps": 1.0e-3, "closure_direct_contact_sweeps": 4}
    angular = {"free_rigid_torsional_friction": 0.01, "free_rigid_rolling_friction": 0.004}
    limits = {"enable_joint_limits": True}  # the paddle's
    cases = (
        ("sweep_paddle_and_box", lambda: _build_landing_four_bar_with_paddle(device, 3, True), sweep, 3, 64, limits),
        ("serial_box_stack", lambda: _box_stack(device, 5), {}, 5, 64, {}),
        (
            "sweep_paddle_and_box_angular",
            lambda: _build_landing_four_bar_with_paddle(device, 3, True),
            sweep,
            3,
            64,
            {**angular, **limits},
        ),
        ("serial_box_stack_angular", lambda: _box_stack(device, 5), {}, 5, 64, angular),
        (
            "serial_box_stack_coulomb_newton",
            lambda: _box_stack(device, 5),
            {},
            5,
            64,
            # Point friction, which coulomb_newton uses, without its construction warning.
            {"friction_mode": "coulomb_newton", "friction_anchor_beta": 0.0},
        ),
    )
    for name, build, overrides, worlds, rows, kw in cases:
        with test.subTest(case=name):
            _, reference, reference_impulses, _ = _general_sweep_run(device, build(), overrides, 1, rows=rows, **kw)
            test.assertGreater(np.abs(reference_impulses[1]).max(), 0.0)
            for G in (2, 4):
                solver, traj, impulses, launches = _general_sweep_run(device, build(), overrides, G, rows=rows, **kw)
                test.assertTrue(solver._mf_rows_possible)
                test.assertEqual(solver._free_rigid_angular_rows, bool(kw.get("free_rigid_torsional_friction")))
                test.assertEqual({(g, d[0]) for g, d in launches}, {(G, -(-worlds // G))})
                np.testing.assert_array_equal(traj, reference, err_msg=f"{name} G={G}")
                for a, b in zip(impulses, reference_impulses, strict=True):
                    np.testing.assert_array_equal(a, b, err_msg=f"{name} G={G}")
            with (
                test.assertRaisesRegex(ValueError, "free-body rows need 8 lanes"),
                kernel_overrides({**overrides, "general_sweep_worlds_per_warp": 8}),
            ):
                SolverSteel(build(), articulation_constraint_max=rows, **kw)
    with kernel_overrides({"general_sweep_worlds_per_warp": "auto"}):
        local = SolverSteel(_box_stack(device, 5, pendulum=True), articulation_constraint_max=64)
    test.assertTrue(local._local_internal_fast_path)
    test.assertEqual(local._mfgs_worlds_per_warp, 1)
    with (
        test.assertRaisesRegex(ValueError, "articulation-local solve"),
        kernel_overrides({"general_sweep_worlds_per_warp": 2}),
    ):
        SolverSteel(_box_stack(device, 5, pendulum=True), articulation_constraint_max=64)


def test_packed_general_sweep_sizes_shared_memory_and_refuses_unpacked_variants(test, device):
    """An explicit ``general_sweep_worlds_per_warp`` must fit the block's shared memory and a packed variant.

    G worlds take G slices of the sweep's shared arrays: at 256 rows, with resident row metadata and the friction-pair
    cache, a world needs about 7 KiB, so 8 worlds do not fit the 48 KiB static limit. The bisection friction modes
    and the row-phase schedules keep one world per warp ("auto" picks 1 there) and raise on an explicit G, as does a G
    that is not a power of two dividing 16.
    "auto" keeps one world per warp at small world counts and packs only once the warps no longer fit on the device.
    """
    from newton._src.solvers.steel import solver_steel  # noqa: PLC0415

    model = _build_landing_four_bar(device)

    def build(G, **kw):
        with kernel_overrides({"general_sweep_worlds_per_warp": G}), warnings.catch_warnings():
            if "friction_mode" in kw:
                # The bisection modes warn about this scene's friction at construction; only G is checked here.
                warnings.simplefilter("ignore", newton.NewtonWarning)
            return SolverSteel(model, iterations=2, articulation_constraint_max=256, **kw)

    test.assertEqual(build(4)._mfgs_worlds_per_warp, 4)
    test.assertEqual(build("auto")._mfgs_worlds_per_warp, 1)
    for G in (3, 32):
        with test.assertRaisesRegex(ValueError, "general_sweep_worlds_per_warp must be"):
            build(G)
    with test.assertRaisesRegex(ValueError, "shared memory"):
        build(8)
    for kw, reason in (
        ({"friction_mode": "bisection"}, "friction_mode"),
        ({"friction_mode": "bisection_desaxce"}, "friction_mode"),
        ({"row_schedule": "phased"}, "row phases"),
    ):
        test.assertEqual(build("auto", **kw)._mfgs_worlds_per_warp, 1)
        with test.assertRaisesRegex(ValueError, reason):
            build(2, **kw)

    # 9 DOFs, 1 KiB per world, 16 blocks per SM (registers): one world per warp while every world is resident
    # (16 x 188), then doubled while the resident worlds grow by a quarter (32, 64, 88 with 11 blocks of 9 KiB; 16
    # worlds of 17 KiB: 5 x 16 = 80 < 110).
    def auto(worlds, sm_count=188, max_worlds=16):
        return solver_steel._auto_mfgs_worlds_per_warp(
            9, 1024, worlds, sm_count, max_worlds=max_worlds, max_block_bytes=48 * 1024
        )

    test.assertEqual(auto(16 * 188), 1)
    test.assertEqual(auto(16 * 188 + 1), 2)
    test.assertEqual(auto(65536), 8)
    test.assertEqual(auto(65536, max_worlds=2), 2)
    test.assertEqual(auto(65536, sm_count=0), 1)
    # At most 3 DOFs per lane: a 55-DOF world stays at one world per warp, a 20-DOF one packs 4 (8 lanes).
    big = {"max_worlds": 16, "max_block_bytes": 48 * 1024}
    test.assertEqual(solver_steel._auto_mfgs_worlds_per_warp(55, 3904, 65536, 188, **big), 1)
    test.assertEqual(solver_steel._auto_mfgs_worlds_per_warp(20, 1364, 65536, 188, **big), 4)

    # Drive rows lead every world's rows, one per driven DOF, so their four per-row parameters take 16 B per DOF, not
    # per row: a 20-DOF world of 64 rows (the Robotiq gripper) packs 4 worlds per warp at 65,536 worlds with drive rows
    # as without (16 B per row capacity would leave 32 / 28 = 1.14x resident worlds at G 4: G 2).
    def block_bytes(drive_rows):
        return solver_steel._mfgs_block_shared_bytes(
            64, 0, 20, shared_metadata=True, has_drive_rows=drive_rows, fuse_vel_limits=False, pair_cache=True
        )

    test.assertEqual(block_bytes(True) - block_bytes(False), 16 * 20)
    test.assertEqual(
        solver_steel._auto_mfgs_worlds_per_warp(
            20, block_bytes(True), 65536, 188, max_worlds=16, max_block_bytes=48 * 1024
        ),
        4,
    )
    test.assertEqual(build(4, drive_mode="rows")._mfgs_worlds_per_warp, 4)


class TestSteelRevoluteLoop(unittest.TestCase):
    pass


for _name in (
    "test_nesterov_closure_velocity_matches_impulses",
    "test_revolute_loop_world_hinge_holds_its_axis",
    "test_revolute_loop_spatial_loop_stays_rigid",
    "test_revolute_loop_pre_eliminates_five_rows",
    "test_revolute_loop_axis_edit_applies_at_runtime",
    "test_revolute_loop_axis_edit_applies_between_replays",
    "test_revolute_loop_overflow_drops_all_five_rows",
    "test_revolute_loop_warns_about_ignored_limits_and_drives",
    "test_revolute_loop_warns_about_edits_it_ignores",
    "test_revolute_loop_dof_gets_no_drive_or_velocity_limit_rows",
    "test_revolute_loop_realigns_to_the_nearer_axis_direction",
    "test_revolute_loop_from_fixed_root_matches_world_parent",
    "test_closure_rows_are_translation_invariant",
    "test_world_parent_closure_rows_are_translation_invariant",
    "test_second_free_root_preserves_closure_gap",
    "test_second_root_closure_rows_are_translation_invariant",
    "test_closure_rows_do_not_depend_on_the_launch_shape",
    "test_closure_rows_follow_a_root_joint_listed_after_its_child",
    "test_sparse_direct_closure_rows_do_not_depend_on_their_packing",
    "test_closure_rebasis_on_the_support_matches_the_full_walk",
):
    add_function_test(TestSteelRevoluteLoop, _name, globals()[_name], devices=get_cuda_test_devices())
for _name in (
    "test_closure_rows_follow_a_joint_listed_before_its_parent",
    "test_closure_rows_keep_sub_ulp_offsets_far_from_the_origin",
):
    add_function_test(TestSteelRevoluteLoop, _name, globals()[_name], devices=get_test_devices())


class TestSteelSparseDirectClosureSolve(unittest.TestCase):
    pass


def _on_the_block_solve(func):
    """``func`` with the sparse block solve for every articulation size (no dense per-thread solve by default)."""

    @functools.wraps(func)
    def run(*args, **kwargs):
        from newton._src.solvers.steel import closure_direct_dense  # noqa: PLC0415

        with mock.patch.object(closure_direct_dense, "DENSE_MAX_DOFS", 0):
            return func(*args, **kwargs)

    return run


def _on_the_dense_solve(func):
    """``func`` with the dense per-thread solve for articulations of up to 32 DOFs, whatever their size or world count."""

    @functools.wraps(func)
    def run(*args, **kwargs):
        from newton._src.solvers.steel import closure_direct_dense  # noqa: PLC0415

        with (
            mock.patch.object(closure_direct_dense, "DENSE_MAX_DOFS", 32),
            mock.patch.object(closure_direct_dense, "DENSE_WORLDS_BY_ENTRIES", ((528, 1),)),
        ):
            return func(*args, **kwargs)

    return run


for _name in (
    "test_sparse_direct_closure_solve_matches_float64",
    "test_sparse_direct_closure_solve_matches_the_serial_sweep",
    "test_sparse_direct_closure_solve_matches_with_the_articulated_body_solve",
    "test_sparse_direct_closure_solve_steps_like_the_other_routes_from_late_states",
    "test_sparse_direct_closure_solve_is_independent_of_block_size",
    "test_sparse_direct_closure_solve_refactors_a_flat_scissor",
    "test_sparse_direct_closure_solve_keeps_moving_scissors_finite",
    "test_sparse_direct_closure_solve_keeps_folded_scissors_unshifted",
    "test_sparse_direct_closure_solve_sizes_shared_memory_from_the_device",
    "test_sparse_direct_closure_solve_rejects_mimic_rows",
    "test_sparse_direct_contact_elim_matches_the_serial_sweep",
    "test_sparse_direct_contact_elim_with_nesterov_converges_faster_per_step",
    "test_sparse_direct_joint_rows_match_the_serial_sweep",
    "test_sparse_direct_contact_responses_match_float64",
    "test_sparse_direct_contact_elim_refined_responses_follow_the_serial_sweep_per_step",
    "test_sparse_direct_contact_elim_is_translation_invariant",
    "test_sparse_direct_contact_elim_rejects_unsupported_options_at_construction",
    "test_sparse_direct_default_pivot_floor_follows_eps",
    "test_sparse_direct_solve_rejects_world_layouts_it_cannot_factor",
    "test_sparse_direct_contact_sweep_matches_the_serial_sweep",
    "test_sparse_direct_contact_sweep_follows_the_serial_sweep_per_step",
    "test_sparse_direct_sweep_drive_rows_match_the_serial_sweep",
    "test_sparse_direct_sweep_drive_rows_keep_the_implicit_joint_damping",
    "test_sparse_direct_sweep_velocity_limits_hold_on_the_closed_loop",
    "test_sparse_direct_sweep_velocity_limit_impulses_balance_the_step",
    "test_sparse_direct_contact_sweeps_count_late_friction_from_their_last_sweep",
    "test_sparse_direct_contact_sweep_rejects_unsupported_options_at_construction",
    "test_sparse_direct_contact_sweep_with_free_bodies_matches_the_serial_sweep",
    "test_sparse_direct_contact_sweep_with_distance_limits_and_mesh_recovery_matches_the_serial_sweep",
    "test_sparse_direct_contact_sweep_velocity_iterations_match_the_serial_sweep",
    "test_sparse_direct_contact_sweep_with_compliance_matches_the_serial_sweep",
    "test_sparse_direct_contact_sweep_with_adhesion_matches_the_serial_sweep",
    "test_sparse_direct_contact_sweep_builds_beside_a_paired_free_body",
    "test_sparse_direct_sweep_joint_rows_match_the_serial_sweep",
    "test_sparse_direct_sweep_row_offset_matches_the_full_layout",
    "test_sparse_direct_sweep_row_offset_keeps_disabled_factored_rows_in_place",
    "test_dense_direct_closure_solve_matches_the_block_solve",
    "test_dense_direct_closure_solve_is_as_accurate_as_the_block_solve",
    "test_dense_direct_closure_solve_stores_only_the_fill_pattern",
    "test_dense_direct_closure_solve_is_chosen_by_factor_size_and_world_count",
    "test_packed_contact_sweep_matches_the_unpacked_sweep",
    "test_packed_general_sweep_matches_one_world_per_warp",
    "test_packed_general_sweep_matches_with_free_bodies",
    "test_packed_general_sweep_sizes_shared_memory_and_refuses_unpacked_variants",
    "test_packed_contact_sweep_handles_partial_warps_and_uneven_contacts",
    "test_packed_contact_sweep_sizes_shared_memory_from_the_device",
    "test_closure_option_defaults_keep_the_solver_choices",
):
    add_function_test(TestSteelSparseDirectClosureSolve, _name, globals()[_name], devices=get_cuda_test_devices())


for _case in _CLOSURE_OPTION_CASES:
    add_function_test(
        TestSteelSparseDirectClosureSolve,
        f"test_closure_option_{_case[0]}_{_case[1]}_matches_its_kernel_override".replace(".", "_"),
        test_closure_option_matches_its_kernel_override,
        devices=get_cuda_test_devices(),
        case=_case,
    )
# The small mechanisms above take the dense per-thread solve by default; run the block solve's tests on it as well.
for _name in (
    "test_sparse_direct_closure_solve_matches_float64",
    "test_sparse_direct_closure_solve_matches_the_serial_sweep",
    "test_sparse_direct_closure_solve_matches_with_the_articulated_body_solve",
    "test_sparse_direct_closure_solve_steps_like_the_other_routes_from_late_states",
    "test_sparse_direct_closure_solve_keeps_moving_scissors_finite",
    "test_sparse_direct_contact_elim_matches_the_serial_sweep",
    "test_sparse_direct_contact_elim_with_nesterov_converges_faster_per_step",
    "test_sparse_direct_joint_rows_match_the_serial_sweep",
    "test_sparse_direct_contact_elim_is_translation_invariant",
    "test_sparse_direct_contact_sweep_matches_the_serial_sweep",
    "test_sparse_direct_sweep_drive_rows_match_the_serial_sweep",
    "test_sparse_direct_sweep_drive_rows_keep_the_implicit_joint_damping",
    "test_sparse_direct_sweep_velocity_limits_hold_on_the_closed_loop",
    "test_sparse_direct_sweep_velocity_limit_impulses_balance_the_step",
    "test_sparse_direct_contact_sweep_with_free_bodies_matches_the_serial_sweep",
    "test_sparse_direct_contact_sweep_velocity_iterations_match_the_serial_sweep",
    "test_sparse_direct_contact_sweep_with_compliance_matches_the_serial_sweep",
    "test_sparse_direct_contact_sweep_with_adhesion_matches_the_serial_sweep",
    "test_sparse_direct_sweep_joint_rows_match_the_serial_sweep",
    "test_sparse_direct_sweep_row_offset_matches_the_full_layout",
    "test_sparse_direct_sweep_row_offset_keeps_disabled_factored_rows_in_place",
    "test_sparse_direct_default_pivot_floor_follows_eps",
):
    add_function_test(
        TestSteelSparseDirectClosureSolve,
        _name + "_on_the_block_solve",
        _on_the_block_solve(globals()[_name]),
        devices=get_cuda_test_devices(),
    )
# The 12-unit scissors (29 DOFs, a full factor of 435 entries) take the block solve by default at these world counts;
# run them on the dense solve too.
for _name in (
    "test_sparse_direct_closure_solve_refactors_a_flat_scissor",
    "test_sparse_direct_closure_solve_keeps_folded_scissors_unshifted",
):
    add_function_test(
        TestSteelSparseDirectClosureSolve,
        _name + "_on_the_dense_solve",
        _on_the_dense_solve(globals()[_name]),
        devices=get_cuda_test_devices(),
    )
# The sparse direct solve builds its closure rows in its own kernel; pin both of its routes.
for _route, _dense, _max_dofs in (("block", False, 0), ("dense", True, 7)):
    for _name in (
        "test_open_closure_at_a_singular_pose_closes",
        "test_open_closure_errors_saturate_together",
        "test_nan_world_anchor_reaches_the_state",
        "test_nan_closure_jacobian_leaves_the_row_inert",
        "test_nan_error_along_an_inert_row_stays_out_of_the_live_rows",
    ):
        add_function_test(
            TestSteelSparseDirectClosureSolve,
            f"{_name}_on_the_{_route}_solve",
            globals()[_name],
            devices=get_cuda_test_devices(),
            overrides={"closure_direct_factor": "sparse", "closure_direct_dense_max_dofs": _max_dofs},
            dense=_dense,
        )
for _name, _func in (
    ("test_sparse_direct_closure_rows_are_translation_invariant", test_closure_rows_are_translation_invariant),
    (
        "test_sparse_direct_world_parent_closure_rows_are_translation_invariant",
        test_world_parent_closure_rows_are_translation_invariant,
    ),
    (
        "test_sparse_direct_second_root_closure_rows_are_translation_invariant",
        test_second_root_closure_rows_are_translation_invariant,
    ),
):
    add_function_test(
        TestSteelSparseDirectClosureSolve,
        _name,
        _func,
        devices=get_cuda_test_devices(),
        overrides=_SPARSE_DIRECT,
        iterations=2,
    )
add_function_test(
    TestSteelSparseDirectClosureSolve,
    "test_sparse_direct_closure_rows_keep_sub_ulp_offsets_far_from_the_origin",
    test_closure_rows_keep_sub_ulp_offsets_far_from_the_origin,
    devices=get_cuda_test_devices(),
    overrides=_SPARSE_DIRECT,
)

# Planar double pendulum for velocity_terms_theta: hinges about -y (angles grow from +x toward +z), gravity -z.
_DP_L1, _DP_LC1, _DP_LC2 = 0.3, 0.15, 0.12  # [m]
_DP_M1, _DP_M2, _DP_I1, _DP_I2 = 0.6, 0.4, 0.006, 0.002  # [kg], [kg m^2] about the hinge-parallel COM axis
_DP_G = 9.81


def _build_double_pendulum(device):
    b = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -_DP_G))

    def tf(x):
        return wp.transform(wp.vec3(x, 0.0, 0.0), wp.quat_identity())

    links = []
    for x, mass, inertia in ((_DP_LC1, _DP_M1, _DP_I1), (_DP_L1 + _DP_LC2, _DP_M2, _DP_I2)):
        # Principal about y; the other two axes differ so the bodies are not isotropic.
        links.append(
            b.add_link(
                xform=tf(x),
                mass=mass,
                inertia=wp.mat33(np.diag([0.5 * inertia, inertia, 0.8 * inertia])),
                lock_inertia=True,
            )
        )
    axis = wp.vec3(0.0, -1.0, 0.0)
    j0 = b.add_joint_revolute(-1, links[0], parent_xform=tf(0.0), child_xform=tf(-_DP_LC1), axis=axis)
    j1 = b.add_joint_revolute(
        links[0], links[1], parent_xform=tf(_DP_L1 - _DP_LC1), child_xform=tf(-_DP_LC2), axis=axis
    )
    b.add_articulation([j0, j1], label="double_pendulum")
    return b.finalize(device=device)


def _double_pendulum_terms(q, v):
    """Mass matrix, velocity-product bias ``c`` and gravity force in the joint coordinates, float64."""
    T = np.array([[1.0, 0.0], [1.0, 1.0]])
    th, w = T @ q, T @ v
    c1, s1, c2, s2 = np.cos(th[0]), np.sin(th[0]), np.cos(th[1]), np.sin(th[1])
    jac = (
        np.array([[-_DP_LC1 * s1, 0.0], [_DP_LC1 * c1, 0.0]]),
        np.array([[-_DP_L1 * s1, -_DP_LC2 * s2], [_DP_L1 * c1, _DP_LC2 * c2]]),
    )
    jdot_v = (
        -_DP_LC1 * w[0] ** 2 * np.array([c1, s1]),
        -_DP_L1 * w[0] ** 2 * np.array([c1, s1]) - _DP_LC2 * w[1] ** 2 * np.array([c2, s2]),
    )
    M, c, g = np.diag([_DP_I1, _DP_I2]), np.zeros(2), np.zeros(2)
    for m, J, Jdv in zip((_DP_M1, _DP_M2), jac, jdot_v, strict=True):
        M = M + m * J.T @ J
        c = c + m * J.T @ Jdv
        g = g + m * J.T @ np.array([0.0, -_DP_G])
    return T.T @ M @ T, T.T @ c, T.T @ g


def _double_pendulum_reference(steps, dt, theta):
    """Steel's step in float64: explicit bias plus the previous step's ``theta``-weighted velocity-derivative
    correction ``-theta dt H^-1 (dc/dv) x``, measured with that step's ``H`` on its velocity change ``x``."""
    q, v = np.zeros(2), np.zeros(2)
    lagged = np.zeros(2)
    out = []
    for _ in range(steps):
        M, c, g = _double_pendulum_terms(q, v)
        v_next = v + dt * np.linalg.solve(M, g - c) + lagged
        if theta > 0.0:
            # D x = (dc/dv) x; c is quadratic in v, so the central difference is exact.
            x = v_next - v
            Dx = 0.5 * (_double_pendulum_terms(q, v + x)[1] - _double_pendulum_terms(q, v - x)[1])
            lagged = -theta * dt * np.linalg.solve(M, Dx)
        v = v_next
        q = q + dt * v
        out.append(np.concatenate([q, v]))
    return np.asarray(out)


def test_velocity_terms_theta_matches_float64_reference(test, device):
    """Weight the end-of-step velocity in the Coriolis and centrifugal bias as a float64 replica of the step does.

    A double pendulum released horizontally reaches 12 rad/s in 0.3 s. For each ``theta`` the joint trajectory
    follows the float64 step that adds each step's ``-theta dt H^-1 (dc/dv) (v+ - v)`` to the next step's
    prediction. The float64 trajectories of theta 0 and 0.5 part by more than 5 mrad, far above the float32
    tolerance, and theta 0.25 lies between them. Weights above 0.5 are rejected.
    """
    steps, dt = 150, 0.002
    thetas = (0.0, 0.25, 0.5)
    refs = {theta: _double_pendulum_reference(steps, dt, theta) for theta in thetas}
    test.assertGreater(float(np.abs(refs[0.5][:, :2] - refs[0.0][:, :2]).max()), 5.0e-3)
    test.assertGreater(float(np.abs(refs[0.25][:, :2] - refs[0.0][:, :2]).max()), 2.0e-3)
    for theta in thetas:
        with test.subTest(velocity_terms_theta=theta):
            model = _build_double_pendulum(device)
            solver = SolverSteel(model, iterations=1, update_mass_matrix_interval=1, velocity_terms_theta=theta)
            test.assertEqual(solver.velocity_terms_theta, theta)
            state_0, state_1 = model.state(), model.state()
            history = []
            for _ in range(steps):
                state_0.clear_forces()
                solver.step(state_0, state_1, None, None, dt)
                state_0, state_1 = state_1, state_0
                history.append(np.concatenate([state_0.joint_q.numpy(), state_0.joint_qd.numpy()]))
            history = np.asarray(history)
            np.testing.assert_allclose(history[:, :2], refs[theta][:, :2], atol=1.0e-4)
            np.testing.assert_allclose(history[:, 2:], refs[theta][:, 2:], atol=2.0e-3)
    for theta in (-0.1, 0.75, 1.0):
        with test.assertRaisesRegex(ValueError, "velocity_terms_theta"):
            SolverSteel(_build_double_pendulum(device), velocity_terms_theta=theta)


_FC_QD = (0.5, -0.2, 0.3, 2.0, 5.0, -3.0, 8.0)  # free-floating chain velocity: free root then hinge


def _floating_chain_builder():
    """Free-floating two-link chain (a free base and a skewed hinge) in zero gravity."""
    b = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, 0.0))
    base = b.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
        mass=2.0,
        inertia=wp.mat33(np.diag([0.02, 0.05, 0.04])),
    )
    tip = b.add_link(
        xform=wp.transform(wp.vec3(0.4, 0.0, 1.0), wp.quat_identity()),
        mass=1.0,
        inertia=wp.mat33(np.diag([0.01, 0.03, 0.02])),
    )
    j_free = b.add_joint_free(base)
    j_hinge = b.add_joint_revolute(
        base,
        tip,
        parent_xform=wp.transform(wp.vec3(0.2, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(-0.2, 0.0, 0.0), wp.quat_identity()),
        axis=(0.3, 1.0, 0.2),
    )
    b.add_articulation([j_free, j_hinge])
    return b


def _floating_chain_momentum_drift(device, theta, steps=500, dt=0.002):
    """Change of total linear momentum [kg m/s] of a spinning free-floating two-link chain in zero gravity."""
    model = _floating_chain_builder().finalize(device=device)
    model.joint_qd.assign(np.array(_FC_QD, dtype=np.float32))
    solver = SolverSteel(model, iterations=1, update_mass_matrix_interval=1, velocity_terms_theta=theta)
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    mass = model.body_mass.numpy()

    def momentum(state):
        return (mass[:, None] * state.body_qd.numpy()[:, :3]).sum(axis=0)

    p0 = momentum(state_0)
    for _ in range(steps):
        state_0.clear_forces()
        solver.step(state_0, state_1, None, None, dt)
        state_0, state_1 = state_1, state_0
    return float(np.linalg.norm(momentum(state_0) - p0))


def test_velocity_terms_theta_keeps_floating_base_momentum(test, device):
    """Differentiate the free root's transport ``w x v`` along with the bias, so the weight adds no momentum drift.

    The free root's bias, taken at its COM, holds ``m w x v``, which the predictor's transport cancels; correcting
    the bias alone pushed the chain's COM (drift 1.6x the explicit step's at theta 0.5).
    """
    explicit = _floating_chain_momentum_drift(device, 0.0)
    for theta in (0.25, 0.5):
        with test.subTest(velocity_terms_theta=theta):
            test.assertLess(_floating_chain_momentum_drift(device, theta), 1.1 * explicit)


def _two_floating_chains(device):
    """Two worlds of the spinning floating chain; returns the model, a stepped-from state and its ping-pong peer."""
    main = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, 0.0))
    chain = _floating_chain_builder()
    for _ in range(2):
        main.add_world(chain)
    model = main.finalize(device=device)
    model.joint_qd.assign(np.tile(np.array(_FC_QD, dtype=np.float32), 2))
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    return model, state_0, state_1


def _chain_solver(model):
    return SolverSteel(model, iterations=1, update_mass_matrix_interval=1, velocity_terms_theta=0.5)


def _chain_rollout(solver, state_0, state_1, steps, dt):
    """World 0's joint state [8 coordinates, 7 velocities] after each of ``steps`` eager steps."""
    out = []
    for _ in range(steps):
        solver.step(state_0, state_1, None, None, dt)
        state_0, state_1 = state_1, state_0
        out.append(np.concatenate([state_0.joint_q.numpy()[:8], state_0.joint_qd.numpy()[:7]]))
    return np.asarray(out)


def _copy_state(model, state):
    copy = model.state()
    for name in ("joint_q", "joint_qd", "body_q", "body_qd"):
        getattr(copy, name).assign(getattr(state, name))
    return copy


def test_velocity_terms_theta_reset_drops_the_delayed_correction(test, device):
    """Drop the delayed correction of the worlds a reset selects, so a pose-only teleport steps like a fresh solver.

    World 0 of two spinning floating chains is moved to a new pose with its velocity kept and reset, with a full and
    with a one-world mask. The velocity guard cannot see the change, so a correction measured at the old pose would
    reach the next step; after the reset world 0 matches a fresh solver started from the same state, bit for bit.
    """
    dt = 0.002
    for mask in (None, [True, False, False]):
        with test.subTest(world_mask=mask):
            model, state_0, state_1 = _two_floating_chains(device)
            solver = _chain_solver(model)
            for _ in range(15):
                solver.step(state_0, state_1, None, None, dt)
                solver.step(state_1, state_0, None, None, dt)
            # Teleport world 0: turn the base and bend the hinge; joint_qd stays the published one.
            q = state_0.joint_q.numpy()
            q[3:7] = [*wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 1.0)]
            q[7] += 0.8
            state_0.joint_q.assign(q)
            newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
            solver.reset(state_0, None if mask is None else _mask(mask, device))
            fresh_0 = _copy_state(model, state_0)
            fresh = _chain_rollout(_chain_solver(model), fresh_0, model.state(), 20, dt)
            np.testing.assert_array_equal(_chain_rollout(solver, state_0, state_1, 20, dt), fresh)


def test_velocity_terms_theta_drops_the_correction_after_a_velocity_write(test, device):
    """Drop a world's delayed correction once its joint state is written in place between captured steps.

    Two spinning floating chains step in a captured CUDA graph; world 0's coordinates and velocities are then
    overwritten in place, without a reset. Its input velocity no longer is the published one, so the next step uses
    the explicit bias and world 0 matches a fresh solver started from the written state, bit for bit.
    """
    dt = 0.002
    model, state_0, state_1 = _two_floating_chains(device)
    solver = _chain_solver(model)

    def step_pair():
        solver.step(state_0, state_1, None, None, dt)
        solver.step(state_1, state_0, None, None, dt)

    step_pair()
    with wp.ScopedCapture(device=device) as capture:
        step_pair()
    for _ in range(25):
        wp.capture_launch(capture.graph)
    q, qd = state_0.joint_q.numpy(), state_0.joint_qd.numpy()
    q[3:7] = [*wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 1.0)]
    q[7] += 0.8
    qd[:7] = (-0.3, 0.4, 0.1, -4.0, 2.0, 3.0, -6.0)
    state_0.joint_q.assign(q)
    state_0.joint_qd.assign(qd)
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    fresh = _chain_rollout(_chain_solver(model), _copy_state(model, state_0), model.state(), 50, dt)
    captured = []
    for _ in range(25):
        wp.capture_launch(capture.graph)
        captured.append(np.concatenate([state_0.joint_q.numpy()[:8], state_0.joint_qd.numpy()[:7]]))
    np.testing.assert_array_equal(np.asarray(captured), fresh[1::2])


_RH_L, _RH_R = 0.2, 0.02  # rhombus bar half length and capsule radius [m]
_RH_DIRECT = {
    "mass_solve": "articulated_body",
    "closure_sweep": "direct",
    "closure_direct_factor": "sparse",
    "closure_direct_scale": "approx",
    "closure_direct_response": "skip",
    "closure_direct_contacts": "elim",
    "closure_direct_eps": 1.0e-3,
}


def _dropped_rhombus(device, theta, dt, steps, overrides, record=1):
    """Drop a free-floating planar rhombus (four capsule bars, hinges about y, one BALL closure) corner first,
    spinning and opening. Returns the rhombus angle [rad], the loop gap [m] and the deepest bar-end penetration [m]
    after every ``record``-th step; ``theta=None`` constructs the solver without ``velocity_terms_theta``."""
    b = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -9.81))
    y = wp.vec3(0.0, 1.0, 0.0)
    to_x = wp.quat_from_axis_angle(y, 0.5 * np.pi)  # capsule axis z -> x
    bars = []
    for _ in range(4):
        bars.append(b.add_link())
        b.add_shape_capsule(bars[-1], xform=wp.transform(wp.vec3(), to_x), radius=_RH_R, half_height=_RH_L)

    def tf(x, q=None):
        return wp.transform(wp.vec3(x, 0.0, 0.0), wp.quat_identity() if q is None else q)

    up = wp.quat_from_axis_angle(y, -0.5 * np.pi)  # local x -> +z: each bar turns 90 deg from its parent
    joints = [b.add_joint_free(bars[0])]
    joints.append(b.add_joint_revolute(bars[0], bars[1], parent_xform=tf(_RH_L, up), child_xform=tf(-_RH_L), axis=y))
    joints.append(b.add_joint_revolute(bars[1], bars[2], parent_xform=tf(_RH_L, up), child_xform=tf(-_RH_L), axis=y))
    joints.append(b.add_joint_revolute(bars[0], bars[3], parent_xform=tf(-_RH_L, up), child_xform=tf(-_RH_L), axis=y))
    b.add_articulation(joints)
    b.add_joint_ball(bars[2], bars[3], parent_xform=tf(_RH_L), child_xform=tf(_RH_L))
    b.add_ground_plane()
    model = b.finalize(device=device)
    q = model.joint_q.numpy()
    q[:7] = [0.0, 0.0, 0.45, *wp.quat_from_axis_angle(y, 0.5)]
    model.joint_q.assign(q)
    # Falling, spinning about y and opening the rhombus (rates consistent with the closure).
    model.joint_qd.assign(np.array([0.3, 0.0, -1.5, 0.0, 6.0, 0.0, 8.0, -8.0, 8.0], dtype=np.float32))
    options = {} if theta is None else {"velocity_terms_theta": theta}
    with kernel_overrides(overrides):
        solver = SolverSteel(
            model,
            iterations=16,
            baumgarte=0.2,
            update_mass_matrix_interval=1,
            articulation_constraint_max=64,
            **options,
        )
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64)
    contacts = pipeline.contacts()
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    angle, gap, pen = [], [], []
    for n in range(steps):
        state_0.clear_forces()
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, None, contacts, dt)
        state_0, state_1 = state_1, state_0
        if (n + 1) % record:
            continue
        body_q = state_0.body_q.numpy().astype(np.float64)

        def end(body, x, body_q=body_q):
            rot = wp.quat(*body_q[body, 3:])
            return body_q[body, :3] + np.array(wp.quat_rotate(rot, wp.vec3(x, 0.0, 0.0)))

        angle.append(float(state_0.joint_q.numpy()[7]))
        gap.append(float(np.linalg.norm(end(2, _RH_L) - end(3, _RH_L))))
        pen.append(max(_RH_R - end(body, x)[2] for body in range(4) for x in (-_RH_L, _RH_L)))
    return np.asarray(angle), np.asarray(gap), np.asarray(pen)


def test_velocity_terms_theta_keeps_loop_and_contact_targets(test, device):
    """Keep the loop closure and the contacts on target with the velocity-terms weight through impacts.

    A rhombus with a loop closure falls corner first onto the ground at a 2.5 ms step, with the default constraint
    path and with the sparse direct closure solve and elim contacts. Applied after the constraint solve, the
    correction ``theta dt H^-1 D (v - v0)`` moved the closure off its velocity target at every impact: the loop gap
    reached 0.45 mm (default) and 0.40 mm (direct) at theta 0.5, against 0.07 and 0.04 mm at theta 0. Added to the
    next step's predictor instead, it is projected by that step's constraint solve, so the gap and the penetration
    stay at theta 0's, and the rhombus angle stays as close to a small-step reference (theta 0 at dt / 16).
    """
    dt, steps, div = 0.0025, 240, 16
    for name, overrides in (("default", {}), ("direct", _RH_DIRECT)):
        with test.subTest(path=name):
            ref, _, _ = _dropped_rhombus(device, 0.0, dt / div, steps * div, overrides, record=div)
            angle_0, gap_0, pen_0 = _dropped_rhombus(device, 0.0, dt, steps, overrides)
            angle_h, gap_h, pen_h = _dropped_rhombus(device, 0.5, dt, steps, overrides)
            test.assertTrue(np.isfinite(angle_h).all())
            test.assertLess(gap_0.max(), 1.0e-4)
            test.assertLess(gap_h.max(), 1.5 * gap_0.max() + 1.0e-5)
            test.assertLess(pen_h.max(), max(1.5 * pen_0.max(), 0.0) + 1.0e-4)
            test.assertLess(np.abs(angle_h - ref).max(), 1.1 * np.abs(angle_0 - ref).max())


def test_velocity_terms_theta_default_keeps_the_explicit_step(test, device):
    """Leave the step untouched by default: no delayed correction, bitwise the same as ``velocity_terms_theta=0``.

    The dropped rhombus exercises the loop closure, the contacts and the free root on the default and the sparse
    direct paths; a nonzero weight moves it, so the bitwise match is not vacuous.
    """
    dt, steps = 0.0025, 120
    for name, overrides in (("default", {}), ("direct", _RH_DIRECT)):
        with test.subTest(path=name):
            default = _dropped_rhombus(device, None, dt, steps, overrides)
            zero = _dropped_rhombus(device, 0.0, dt, steps, overrides)
            half = _dropped_rhombus(device, 0.5, dt, steps, overrides)
            for a, b in zip(default, zero, strict=True):
                np.testing.assert_array_equal(a, b)
            test.assertGreater(float(np.abs(half[0] - zero[0]).max()), 1.0e-6)


def _branched_tree_rollout(device, kernel, theta, steps=200, dt=0.002, worlds=3):
    """Joint state of a spinning free-floating branched tree (a base with two hinge chains, one forked) in zero
    gravity after ``steps`` steps, with the given ``velocity_terms_kernel``."""
    main = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, 0.0))
    b = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, 0.0))

    def link(mass, diag):
        return b.add_link(mass=mass, inertia=wp.mat33(np.diag(diag)))

    def hinge(parent, child, offset, axis):
        return b.add_joint_revolute(
            parent, child, parent_xform=wp.transform(wp.vec3(*offset), wp.quat_identity()), axis=axis
        )

    base = link(2.0, [0.02, 0.05, 0.04])
    a1, a2, b1, b2, b3 = (link(1.0 + 0.1 * k, [0.01, 0.03, 0.02]) for k in range(5))
    joints = [b.add_joint_free(base)]
    joints.append(hinge(base, a1, (0.2, 0.0, 0.0), (0.3, 1.0, 0.2)))
    joints.append(hinge(a1, a2, (0.2, 0.0, 0.0), (0.0, 1.0, 0.0)))
    joints.append(hinge(base, b1, (-0.2, 0.0, 0.0), (1.0, 0.1, 0.0)))
    joints.append(hinge(b1, b2, (-0.2, 0.1, 0.0), (0.0, 0.0, 1.0)))
    joints.append(hinge(b1, b3, (-0.2, -0.1, 0.0), (0.2, 1.0, 0.0)))
    b.add_articulation(joints)
    for _ in range(worlds):
        main.add_world(b)
    model = main.finalize(device=device)
    qd = np.array([0.5, -0.2, 0.3, 2.0, 5.0, -3.0, 8.0, -6.0, 4.0, 7.0, -5.0], dtype=np.float32)
    model.joint_qd.assign(np.tile(qd, worlds))
    with kernel_overrides({"velocity_terms_kernel": kernel}):
        solver = SolverSteel(model, iterations=1, update_mass_matrix_interval=1, velocity_terms_theta=theta)
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    for _ in range(steps):
        solver.step(state_0, state_1, None, None, dt)
        state_0, state_1 = state_1, state_0
    return np.concatenate([state_0.joint_q.numpy(), state_0.joint_qd.numpy()])


def test_velocity_terms_theta_level_kernel_matches_serial(test, device):
    """Form the velocity-derivative product level by level, one block per articulation, as the serial kernel does.

    On a spinning floating tree with a forked branch the weight moves the joints by more than 0.01 rad over 200
    steps; the level kernel gathers each joint's child wrenches in the serial pass's order, so the rollouts agree
    exactly.
    """
    explicit = _branched_tree_rollout(device, "serial", 0.0)
    serial = _branched_tree_rollout(device, "serial", 0.5)
    levels = _branched_tree_rollout(device, "levels", 0.5)
    test.assertGreater(float(np.abs(serial - explicit).max()), 1.0e-2)
    np.testing.assert_allclose(levels, serial, rtol=0.0, atol=1.0e-6)


class TestSteelVelocityTermsTheta(unittest.TestCase):
    pass


add_function_test(
    TestSteelVelocityTermsTheta,
    "test_velocity_terms_theta_matches_float64_reference",
    test_velocity_terms_theta_matches_float64_reference,
    devices=get_test_devices(),
)
add_function_test(
    TestSteelVelocityTermsTheta,
    "test_velocity_terms_theta_keeps_floating_base_momentum",
    test_velocity_terms_theta_keeps_floating_base_momentum,
    devices=get_test_devices(),
)
add_function_test(
    TestSteelVelocityTermsTheta,
    "test_velocity_terms_theta_reset_drops_the_delayed_correction",
    test_velocity_terms_theta_reset_drops_the_delayed_correction,
    devices=get_test_devices(),
)
add_function_test(
    TestSteelVelocityTermsTheta,
    "test_velocity_terms_theta_drops_the_correction_after_a_velocity_write",
    test_velocity_terms_theta_drops_the_correction_after_a_velocity_write,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestSteelVelocityTermsTheta,
    "test_velocity_terms_theta_level_kernel_matches_serial",
    test_velocity_terms_theta_level_kernel_matches_serial,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestSteelVelocityTermsTheta,
    "test_velocity_terms_theta_default_keeps_the_explicit_step",
    test_velocity_terms_theta_default_keeps_the_explicit_step,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestSteelVelocityTermsTheta,
    "test_velocity_terms_theta_keeps_loop_and_contact_targets",
    test_velocity_terms_theta_keeps_loop_and_contact_targets,
    devices=get_cuda_test_devices(),
)


class TestSteelClosureRowBasis(unittest.TestCase):
    pass


for _name in (
    "test_tilted_ball_closure_keeps_out_of_plane_error_out_of_plane",
    "test_tilted_weld_closure_keeps_out_of_plane_error_out_of_plane",
    "test_tumbling_revolute_closure_keeps_out_of_plane_error_out_of_plane",
    "test_revolute_closure_keeps_an_unreachable_hinge_error_out_of_its_live_hinge_row",
    "test_flat_parallelogram_closure_keeps_its_weak_live_row",
    "test_weak_closure_row_next_to_a_kinematic_column_stays_live",
    "test_closure_row_basis_rejects_unknown_values",
):
    add_function_test(TestSteelClosureRowBasis, _name, globals()[_name], devices=get_test_devices())
for _name in (
    "test_tilted_ball_closure_keeps_out_of_plane_error_out_of_plane",
    "test_tilted_weld_closure_keeps_out_of_plane_error_out_of_plane",
    "test_tumbling_revolute_closure_keeps_out_of_plane_error_out_of_plane",
    "test_revolute_closure_keeps_an_unreachable_hinge_error_out_of_its_live_hinge_row",
    "test_flat_parallelogram_closure_keeps_its_weak_live_row",
    "test_weak_closure_row_next_to_a_kinematic_column_stays_live",
):
    add_function_test(
        TestSteelClosureRowBasis,
        _name.replace("test_", "test_sparse_direct_", 1),
        globals()[_name],
        devices=get_cuda_test_devices(),
        overrides=_SPARSE_DIRECT,
    )


if __name__ == "__main__":
    unittest.main()
