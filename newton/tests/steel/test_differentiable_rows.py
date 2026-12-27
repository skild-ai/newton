# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Velocity-limit and mimic rows of the differentiable Steel step under every PGS adjoint."""

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.steel import differentiable
from newton._src.solvers.steel.kernels import PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT, PGS_CONSTRAINT_TYPE_MIMIC
from newton.solvers import steel
from newton.tests.steel.test_differentiable import (
    _DT,
    SolverSteel,
    _build_limited_chain,
)
from newton.tests.unittest_utils import add_function_test, get_test_devices

_ADJOINTS = ("unrolled", "implicit", "barrier")
_VELOCITY_LIMIT_FORCE = np.array([5.0, -3.0, 2.0], np.float32)
_VELOCITY_LIMIT_QD = np.array([1.2, -1.3, 1.1], np.float32)
_MIMIC_FORCE = np.array([1.5, -2.0, 0.7], np.float32)
_MIMIC_QD = np.array([0.4, -0.6, 0.3], np.float32)


def _build_chain(device, *, requires_grad=True, limits=False, velocity_limits=(1.0e6,) * 3, mimic=False):
    """Three hinges, optionally limited to [-0.3, 0.4] rad; with ``mimic`` the third follows ``q2 = 0.05 - 0.8 q1``."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    parent = -1
    joints = []
    for i in range(3):
        body = builder.add_link(
            mass=1.0 + 0.3 * i, inertia=wp.mat33(np.diag([0.02, 0.03, 0.015])), com=wp.vec3(0.25, 0.0, 0.0)
        )
        joints.append(
            builder.add_joint_revolute(
                parent,
                body,
                parent_xform=wp.transform(wp.vec3(0.5 if parent >= 0 else 0.0, 0.0, 0.0), wp.quat_identity()),
                axis=(0.0, 1.0, 0.0),
                armature=0.01,
                limit_lower=-0.3 if limits else -1.0e10,
                limit_upper=0.4 if limits else 1.0e10,
                velocity_limit=velocity_limits[i],
            )
        )
        parent = body
    builder.add_articulation(joints)
    if mimic:
        builder.set_joint_mimic(joints[2], joints[1], coeffs=(0.05, -0.8))
    return builder.finalize(device=device, requires_grad=requires_grad)


def _chain_rollout(model, solver, joint_f, joint_qd, steps, tape=None):
    states = [model.state(requires_grad=model.requires_grad) for _ in range(steps + 1)]
    states[0].joint_qd.assign(joint_qd)
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    control = model.control()
    control.joint_f.assign(joint_f)
    if tape is not None:
        tape.__enter__()
    try:
        for k in range(steps):
            solver.step(states[k], states[k + 1], control, None, _DT)
    finally:
        if tape is not None:
            tape.__exit__(None, None, None)
    return states, control


def _adjoint_options(adjoint):
    # A small backward damping: mimic rows are always held, so the default damping biases their adjoint.
    # The tests read state and control gradients only (no model-array checks); the barrier adjoint gives no
    # friction-coefficient gradient, so it says so instead of warning.
    return steel.DifferentiableOptions(
        forward="mirrored",
        pgs_adjoint=adjoint,
        truncated_sweeps=1,
        implicit_regularization=1.0e-6,
        checked_parameters=(),
        friction_gradients=False if adjoint == "barrier" else None,
    )


def _check_forward_and_gradient(test, device, build, options, joint_f, joint_qd, steps, row_kind, *, adjoints, eps):
    """Forward equals the default step; the input gradient matches central differences of the forward."""
    reference_model = build(device, requires_grad=False)
    reference, _ = _chain_rollout(reference_model, SolverSteel(reference_model, **options), joint_f, joint_qd, steps)
    rng = np.random.default_rng(13)
    weights_q = rng.normal(size=reference_model.joint_coord_count)
    weights_qd = rng.normal(size=reference_model.joint_dof_count)
    for adjoint in adjoints:
        model = build(device)
        solver = SolverSteel(model, differentiable=True, differentiable_options=_adjoint_options(adjoint), **options)

        def loss_of(f, qd, tape=None, model=model, solver=solver):
            states, control = _chain_rollout(model, solver, f, qd, steps, tape)
            final = states[-1]
            return float(weights_q @ final.joint_q.numpy() + weights_qd @ final.joint_qd.numpy()), states, control

        tape = wp.Tape()
        _, states, control = loss_of(joint_f, joint_qd, tape)
        tape.backward(
            grads={
                states[-1].joint_q: wp.array(weights_q.astype(np.float32), dtype=float, device=device),
                states[-1].joint_qd: wp.array(weights_qd.astype(np.float32), dtype=float, device=device),
            }
        )
        with test.subTest(adjoint=adjoint, check="forward"):
            for attribute in ("joint_q", "joint_qd"):
                np.testing.assert_allclose(
                    getattr(states[-1], attribute).numpy(),
                    getattr(reference[-1], attribute).numpy(),
                    rtol=0.0,
                    atol=1.0e-5,
                )
        held = []
        for state in states[1:]:
            c = state._steel_differentiable_buffers.contacts
            count = int(c.row_count.numpy()[0])
            kinds = c.row_type.numpy()[0, :count]
            impulses = c.impulses[-1].numpy()[0, :count]
            held.append(int(np.sum((kinds == row_kind) & (impulses != 0.0))))
        with test.subTest(adjoint=adjoint, check="rows held"):
            test.assertGreater(max(held), 0)
        if adjoint != "unrolled":
            status = solver._differentiable_step.implicit_status.numpy().tolist()
            with test.subTest(adjoint=adjoint, check="implicit status"):
                test.assertEqual(status, [0, 0])
        gradients = {"joint_f": control.joint_f.grad.numpy(), "joint_qd": states[0].joint_qd.grad.numpy()}
        for name, gradient in gradients.items():
            for trial in range(2):
                direction = rng.normal(size=gradient.shape[0])
                direction /= np.linalg.norm(direction)
                values = []
                for sign in (1.0, -1.0):
                    f, qd = joint_f, joint_qd
                    if name == "joint_f":
                        f = (joint_f + sign * eps * direction).astype(np.float32)
                    else:
                        qd = (joint_qd + sign * eps * direction).astype(np.float32)
                    values.append(loss_of(f, qd)[0])
                fd = (values[0] - values[1]) / (2.0 * eps)
                with test.subTest(adjoint=adjoint, input=name, trial=trial):
                    test.assertTrue(np.all(np.isfinite(gradient)))
                    test.assertAlmostEqual(float(gradient @ direction), fd, delta=3.0e-3 * max(1.0, abs(fd)))


def test_velocity_limits_under_every_adjoint(test, device):
    """Velocity-limit rows: forward as the default step, implicit and barrier gradients as central differences."""
    for limits in (False, True):
        options = {
            "iterations": 48,
            "friction_anchor_beta": 0.0,
            "enable_joint_velocity_limits": True,
            "velocity_limit_activation_fraction": 0.7,
            "velocity_limit_mode": "stateless",
            "enable_joint_limits": limits,
            "joint_limit_activation_gap": 0.2,
        }

        def build(device, requires_grad=True, limits=limits):
            return _build_chain(device, requires_grad=requires_grad, limits=limits, velocity_limits=(1.0e6, 1.5, 1.0e6))

        with test.subTest(limits=limits):
            _check_forward_and_gradient(
                test,
                device,
                build,
                options,
                _VELOCITY_LIMIT_FORCE,
                _VELOCITY_LIMIT_QD,
                10,
                PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT,
                adjoints=("implicit", "barrier"),
                eps=1.0e-3,
            )


def test_velocity_limit_parameter_gradient(test, device):
    """The joint_velocity_limit gradient has the row bound's part, not only the prescale part, per DOF.

    The middle hinge stays inside its limit (gradient zero); the first and third hold their rows.
    """
    steps = 10
    eps = 1.0e-2  # the central difference changes by less than 3e-4 from 1e-3 to 3e-2
    options = {
        "iterations": 24,
        "friction_anchor_beta": 0.0,
        "enable_joint_velocity_limits": True,
        "velocity_limit_activation_fraction": 0.7,
    }
    rng = np.random.default_rng(7)
    weights_q = rng.normal(size=3)
    weights_qd = rng.normal(size=3)
    # The stateless rows here stay held inside their limits, which the implicit and barrier adjoints refuse
    # (test_stuck_velocity_limit_rows_are_unsupported); the mirrored forward uses the unrolled adjoint.
    cases = [("mirrored-unrolled", {**options, "velocity_limit_mode": "stateless"}, _adjoint_options("unrolled"))]
    cases.extend(
        (
            f"production-releasable-{adjoint}",
            {**options, "velocity_limit_mode": "releasable"},
            steel.DifferentiableOptions(pgs_adjoint=adjoint, implicit_regularization=1.0e-6),
        )
        for adjoint in ("implicit", "barrier")
    )
    for name, solver_options, differentiable_options in cases:

        def loss_of(
            delta=None, tape=None, solver_options=solver_options, differentiable_options=differentiable_options
        ):
            model = _build_chain(device, velocity_limits=(1.0, 1.5, 1.0))
            if delta is not None:
                model.joint_velocity_limit.assign((model.joint_velocity_limit.numpy() + delta).astype(np.float32))
            solver = SolverSteel(
                model, differentiable=True, differentiable_options=differentiable_options, **solver_options
            )
            states, _ = _chain_rollout(model, solver, _VELOCITY_LIMIT_FORCE, _VELOCITY_LIMIT_QD, steps, tape)
            final = states[-1]
            return float(weights_q @ final.joint_q.numpy() + weights_qd @ final.joint_qd.numpy()), model, states

        tape = wp.Tape()
        _, model, states = loss_of(tape=tape)
        tape.backward(
            grads={
                states[-1].joint_q: wp.array(weights_q.astype(np.float32), dtype=float, device=device),
                states[-1].joint_qd: wp.array(weights_qd.astype(np.float32), dtype=float, device=device),
            }
        )
        gradient = model.joint_velocity_limit.grad.numpy()
        for dof in range(3):
            delta = np.zeros(3)
            delta[dof] = eps
            fd = (loss_of(delta)[0] - loss_of(-delta)[0]) / (2.0 * eps)
            with test.subTest(case=name, dof=dof):
                test.assertAlmostEqual(float(gradient[dof]), fd, delta=2.0e-3 * max(1.0, abs(fd)))


def _build_switching_chain(device, *, requires_grad=True):
    """Revolute, prismatic, z-revolute and revolute links whose velocity-limit rows switch off during a rollout."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    parent = -1
    joints = []
    for i, limit in enumerate((0.9, 0.6, 1.4, 1.1)):
        body = builder.add_link(
            mass=0.8 + 0.4 * i, inertia=wp.mat33(np.diag([0.02, 0.025, 0.018])), com=wp.vec3(0.2, 0.0, 0.0)
        )
        xform = wp.transform(wp.vec3(0.4 if parent >= 0 else 0.0, 0.0, 0.0), wp.quat_identity())
        if i == 1:
            joint = builder.add_joint_prismatic(
                parent,
                body,
                parent_xform=xform,
                axis=(1.0, 0.0, 0.0),
                armature=0.02,
                limit_lower=-1.0e10,
                limit_upper=1.0e10,
                velocity_limit=limit,
            )
        else:
            joint = builder.add_joint_revolute(
                parent,
                body,
                parent_xform=xform,
                axis=(0.0, 0.0, 1.0) if i == 2 else (0.0, 1.0, 0.0),
                armature=0.01,
                limit_lower=-1.0e10,
                limit_upper=1.0e10,
                velocity_limit=limit,
            )
        joints.append(joint)
        parent = body
    builder.add_articulation(joints)
    return builder.finalize(device=device, requires_grad=requires_grad)


def test_velocity_limit_parameter_gradient_with_changing_rows(test, device):
    """The joint_velocity_limit gradient per DOF when the velocity-limit rows switch off during the rollout.

    Each step's taped bound must read that step's slot map: rows move to other slots when earlier rows switch off.
    """
    steps = 12
    # The central difference agrees with the tape to 4e-5 per Jacobian entry at 3e-3; at 1e-2 a row switch inside
    # the step biases it by 2e-3.
    eps = 3.0e-3
    joint_f = np.array([-5.0, -4.0, 3.5, -2.0], np.float32)
    joint_qd = np.array([-0.85, -0.55, 1.3, -1.05], np.float32)
    options = {
        "iterations": 24,
        "friction_anchor_beta": 0.0,
        "enable_joint_velocity_limits": True,
        "velocity_limit_activation_fraction": 0.7,
    }
    # The final positions integrate every step's bound, so a bound adjoint read from a wrong slot shows in them.
    # The weights keep the last two links' terms from cancelling (with the last step's slot map, 0.008 and 0.03 off).
    weights_q = np.array([0.5, -0.7, 1.0, 1.0])
    cases = [("mirrored-unrolled", {**options, "velocity_limit_mode": "stateless"}, _adjoint_options("unrolled"))]
    cases.extend(
        (
            f"production-releasable-{adjoint}",
            {**options, "velocity_limit_mode": "releasable"},
            steel.DifferentiableOptions(pgs_adjoint=adjoint, implicit_regularization=1.0e-6),
        )
        for adjoint in ("implicit", "barrier")
    )
    for name, solver_options, differentiable_options in cases:

        def loss_of(
            delta=None, tape=None, solver_options=solver_options, differentiable_options=differentiable_options
        ):
            model = _build_switching_chain(device)
            if delta is not None:
                model.joint_velocity_limit.assign((model.joint_velocity_limit.numpy() + delta).astype(np.float32))
            solver = SolverSteel(
                model, differentiable=True, differentiable_options=differentiable_options, **solver_options
            )
            states, _ = _chain_rollout(model, solver, joint_f, joint_qd, steps, tape)
            return float(weights_q @ states[-1].joint_q.numpy()), model, states

        tape = wp.Tape()
        _, model, states = loss_of(tape=tape)
        # The scene is only a test of the per-step slot map if the velocity-limit row layout changes.
        layouts = set()
        for state in states[1:]:
            c = state._steel_differentiable_buffers.contacts
            count = int(c.row_count.numpy()[0])
            kinds = c.row_type.numpy()[0, :count]
            layouts.add(tuple(np.flatnonzero(kinds == PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT).tolist()))
        with test.subTest(case=name, check="layout changes"):
            test.assertGreater(len(layouts), 1)
        tape.backward(grads={states[-1].joint_q: wp.array(weights_q.astype(np.float32), dtype=float, device=device)})
        gradient = model.joint_velocity_limit.grad.numpy()
        for dof in range(4):
            delta = np.zeros(4)
            delta[dof] = eps
            fd = (loss_of(delta)[0] - loss_of(-delta)[0]) / (2.0 * eps)
            with test.subTest(case=name, dof=dof):
                test.assertAlmostEqual(float(gradient[dof]), fd, delta=2.0e-3 * max(1.0, abs(fd)))


def _build_speed_limited_box(device, *, requires_grad=True):
    """A free cube in the air with a 1 m/s and 2 rad/s speed limit."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    newton.solvers.SolverSteel.register_custom_attributes(builder)
    body = builder.add_body(
        xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
        custom_attributes={
            "steel:rigid_body_max_linear_velocity": 1.0,
            "steel:rigid_body_max_angular_velocity": 2.0,
        },
    )
    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    return builder.finalize(device=device, requires_grad=requires_grad)


def test_rigid_velocity_limits_under_implicit_adjoints(test, device):
    """Free-body speed-limit rows, the same row kind, under the implicit and barrier adjoints."""
    options = {
        "iterations": 16,
        "friction_anchor_beta": 0.0,
        "articulation_constraint_max": 32,
        "velocity_limit_mode": "stateless",
    }
    _check_forward_and_gradient(
        test,
        device,
        _build_speed_limited_box,
        options,
        np.array([2.0, 0.0, 1.0, 0.0, 0.3, 0.0], np.float32),
        np.array([3.0, -0.4, 0.0, 0.5, -1.0, 4.0], np.float32),
        6,
        PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT,
        adjoints=("implicit", "barrier"),
        eps=1.0e-3,
    )


def test_stuck_velocity_limit_rows_are_unsupported(test, device):
    """Coupled velocity limits leave impulses stuck at w > 0; the implicit and barrier adjoints poison those worlds."""
    options = {
        "iterations": 48,
        "friction_anchor_beta": 0.0,
        "enable_joint_limits": False,
        "enable_joint_velocity_limits": True,
        "velocity_limit_activation_fraction": 0.7,
        "velocity_limit_mode": "stateless",
    }
    for adjoint in ("implicit", "barrier"):
        model = _build_limited_chain(device, velocity_limit=1.5)
        solver = SolverSteel(model, differentiable=True, differentiable_options=_adjoint_options(adjoint), **options)
        tape = wp.Tape()
        states, control = _chain_rollout(model, solver, _VELOCITY_LIMIT_FORCE, _VELOCITY_LIMIT_QD, 3, tape)
        seed = wp.ones(3, dtype=float, device=device)
        tape.backward(grads={states[-1].joint_q: seed, states[-1].joint_qd: seed})
        with test.subTest(adjoint=adjoint):
            test.assertGreater(int(solver._differentiable_step.implicit_status.numpy()[0]), 0)
            test.assertFalse(np.all(np.isfinite(control.joint_f.grad.numpy())))


def _one_step_joint_qd_gradient(test, device, build, options, differentiable_options, joint_qd, eps):
    """Gradient of a weighted output velocity w.r.t. each input velocity, against central differences of the step."""
    weights = np.linspace(0.5, -0.8, len(joint_qd)).astype(np.float32)
    model = build(device)
    solver = SolverSteel(model, differentiable=True, differentiable_options=differentiable_options, **options)
    zero_f = np.zeros(len(joint_qd), np.float32)
    tape = wp.Tape()
    states, _ = _chain_rollout(model, solver, zero_f, joint_qd, 1, tape)
    tape.backward(grads={states[1].joint_qd: wp.array(weights, dtype=float, device=device)})
    gradient = states[0].joint_qd.grad.numpy()
    for dof in range(len(joint_qd)):
        values = []
        for sign in (1.0, -1.0):
            qd = joint_qd.copy()
            qd[dof] += sign * eps
            values.append(float(weights @ _chain_rollout(model, solver, zero_f, qd, 1)[0][1].joint_qd.numpy()))
        fd = (values[0] - values[1]) / (2.0 * eps)
        with test.subTest(dof=dof):
            test.assertAlmostEqual(float(gradient[dof]), fd, delta=1.0e-2 * max(1.0, abs(fd)))


def test_velocity_prescale_gradient_follows_the_limiting_dof(test, device):
    """The prescale ratio's derivative goes to the DOF that sets it, here the first of three limited hinges."""
    joint_qd = np.array([1.9, -1.75, 1.65], np.float32)
    options = {"iterations": 48, "friction_anchor_beta": 0.0, "enable_joint_velocity_limits": True}

    def build(device, requires_grad=True):
        return _build_chain(device, requires_grad=requires_grad, velocity_limits=(1.5, 1.5, 1.5))

    for name, solver_options, differentiable_options in (
        ("mirrored", {**options, "velocity_limit_mode": "stateless"}, _adjoint_options("unrolled")),
        ("production", options, steel.DifferentiableOptions(implicit_regularization=1.0e-6)),
    ):
        with test.subTest(forward=name):
            _one_step_joint_qd_gradient(test, device, build, solver_options, differentiable_options, joint_qd, 1.0e-3)


def test_production_angular_speed_limit_with_damping(test, device):
    """A free body over its angular speed limit, with the default angular damping the integrator applies."""
    joint_qd = np.array([0.3, -0.1, 0.2, 1.0, -1.5, 4.0], np.float32)
    options = {"iterations": 16, "friction_anchor_beta": 0.0, "articulation_constraint_max": 32}
    differentiable_options = steel.DifferentiableOptions(implicit_regularization=1.0e-6)
    _one_step_joint_qd_gradient(
        test, device, _build_speed_limited_box, options, differentiable_options, joint_qd, 1.0e-3
    )


def test_velocity_limit_pairs_keep_net_impulse(test, device):
    """Only the two sides of one limit (exactly opposite Jacobians) share their common impulse away.

    Rows 0-3 limit DOF 0 and DOF 1 of one articulation; rows 4-5 limit DOF 0 of another articulation in the world.
    """
    kind = PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT
    J = np.zeros((2, 6, 2), np.float32)
    J[0, 0, 0], J[0, 1, 0], J[0, 2, 1], J[0, 3, 1] = 1.0, -1.0, 1.0, -1.0
    J[1, 4, 0], J[1, 5, 0] = -1.0, 1.0
    impulses = np.array([[0.5, 0.2, 0.3, 0.0, 0.4, 0.1]], np.float32)
    row_count = wp.array([6], dtype=int, device=device)
    row_type = wp.array(np.full((1, 6), kind, np.int32), dtype=int, device=device)
    partner = wp.zeros((1, 6), dtype=int, device=device)
    lam = wp.array(impulses, dtype=float, device=device)
    group_to_art = wp.array([0, 1], dtype=int, device=device)
    art_to_world = wp.array([0, 0], dtype=int, device=device)
    wp.launch(
        differentiable._pair_opposed_velocity_limit_rows,
        dim=(2, 6),
        inputs=[group_to_art, art_to_world, 2, row_count, row_type, wp.array(J, dtype=float, device=device)],
        outputs=[partner],
        device=device,
    )
    wp.launch(
        differentiable._keep_net_velocity_limit_impulses,
        dim=(1, 6),
        inputs=[row_count, partner],
        outputs=[lam],
        device=device,
    )
    test.assertEqual(partner.numpy()[0].tolist(), [2, 1, 4, 3, 6, 5])
    np.testing.assert_allclose(lam.numpy()[0], [0.3, 0.0, 0.3, 0.0, 0.3, 0.0], atol=1.0e-7)


def test_residual_guard_flags_velocity_limit_history(test, device):
    """Stateless coupled velocity limits leave impulses inside their limits: flagged as history, releasable not."""
    history = steel.DifferentiableDiagnostics.VELOCITY_LIMIT_HISTORY
    options = {
        "iterations": 128,
        "friction_anchor_beta": 0.0,
        "enable_joint_limits": False,
        "enable_joint_velocity_limits": True,
        "velocity_limit_activation_fraction": 0.7,
    }
    for mode, expected in (("stateless", True), ("releasable", False)):
        model = _build_limited_chain(device, velocity_limit=1.5)
        solver = SolverSteel(
            model,
            differentiable=True,
            differentiable_options=steel.DifferentiableOptions(world_diagnostics=True),
            velocity_limit_mode=mode,
            **options,
        )
        states, _ = _chain_rollout(model, solver, _VELOCITY_LIMIT_FORCE, _VELOCITY_LIMIT_QD, 3, wp.Tape())
        flagged = [bool(solver.differentiable_diagnostics(state).flags.numpy()[0] & history) for state in states[1:]]
        with test.subTest(mode=mode):
            test.assertEqual(any(flagged), expected)


def test_mimic_joints_under_every_adjoint(test, device):
    """Mimic rows: forward as the default step, gradients as central differences, for every adjoint."""
    for limits in (False, True):
        options = {
            "iterations": 48,
            "friction_anchor_beta": 0.0,
            "enable_joint_limits": limits,
            "joint_limit_activation_gap": 0.2,
        }

        def build(device, requires_grad=True, limits=limits):
            return _build_chain(device, requires_grad=requires_grad, limits=limits, mimic=True)

        with test.subTest(limits=limits):
            _check_forward_and_gradient(
                test,
                device,
                build,
                options,
                _MIMIC_FORCE,
                _MIMIC_QD,
                10,
                PGS_CONSTRAINT_TYPE_MIMIC,
                adjoints=_ADJOINTS,
                # float32 rounding of the coupled rows needs the wider step.
                eps=1.0e-2,
            )


def test_mimic_rows_hold_the_relation(test, device):
    """The follower tracks ``0.05 - 0.8 q_leader`` through the differentiable step as through the default."""
    model = _build_chain(device, mimic=True)
    solver = SolverSteel(
        model,
        differentiable_options=steel.DifferentiableOptions(pgs_adjoint="unrolled", forward="mirrored"),
        differentiable=True,
        iterations=32,
    )
    states, _ = _chain_rollout(model, solver, _MIMIC_FORCE, _MIMIC_QD, 40)
    q = states[-1].joint_q.numpy()
    test.assertGreater(abs(float(q[1])), 0.05)
    test.assertLess(abs(float(q[2] - (0.05 - 0.8 * q[1]))), 2.0e-3)


def test_mimic_rejects_preelimination(test, device):
    model = _build_chain(device, mimic=True)
    with test.assertRaisesRegex(ValueError, "enable_bilateral_preelimination=False"):
        SolverSteel(
            model,
            differentiable_options=steel.DifferentiableOptions(pgs_adjoint="unrolled", forward="mirrored"),
            differentiable=True,
            enable_bilateral_preelimination=True,
        )


class TestSteelDifferentiableRows(unittest.TestCase):
    pass


for _device in get_test_devices():
    for _test in (
        test_velocity_limits_under_every_adjoint,
        test_velocity_limit_parameter_gradient,
        test_velocity_limit_parameter_gradient_with_changing_rows,
        test_stuck_velocity_limit_rows_are_unsupported,
        test_rigid_velocity_limits_under_implicit_adjoints,
        test_velocity_prescale_gradient_follows_the_limiting_dof,
        test_production_angular_speed_limit_with_damping,
        test_velocity_limit_pairs_keep_net_impulse,
        test_residual_guard_flags_velocity_limit_history,
        test_mimic_joints_under_every_adjoint,
        test_mimic_rows_hold_the_relation,
        test_mimic_rejects_preelimination,
    ):
        add_function_test(TestSteelDifferentiableRows, _test.__name__, _test, devices=[_device])


if __name__ == "__main__":
    unittest.main()
