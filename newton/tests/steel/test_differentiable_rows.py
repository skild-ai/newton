# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Velocity-limit and mimic rows of the differentiable Steel step under every PGS adjoint."""

import unittest

import numpy as np
import warp as wp

import newton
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
    return steel.DifferentiableOptions(
        forward="mirrored", pgs_adjoint=adjoint, truncated_sweeps=1, implicit_regularization=1.0e-6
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
        test_stuck_velocity_limit_rows_are_unsupported,
        test_rigid_velocity_limits_under_implicit_adjoints,
        test_mimic_joints_under_every_adjoint,
        test_mimic_rows_hold_the_relation,
        test_mimic_rejects_preelimination,
    ):
        add_function_test(TestSteelDifferentiableRows, _test.__name__, _test, devices=[_device])


if __name__ == "__main__":
    unittest.main()
