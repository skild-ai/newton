# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Joint-friction rows of the differentiable Steel step under the mirrored forward."""

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.steel.kernels import PGS_CONSTRAINT_TYPE_JOINT_FRICTION
from newton.solvers import steel
from newton.tests.steel.test_differentiable import _DT, SolverSteel
from newton.tests.unittest_utils import add_function_test, get_test_devices

# Hinge 0 and hinge 2 slide against their friction; hinge 1 sticks, so its row stays inside its box.
_FRICTION = (4.0, 6.0, 0.3)
_FORCE = np.array([4.0, -0.2, 1.5], np.float32)
_QD = np.array([0.6, -0.01, 0.4], np.float32)
_STEPS = 5
_OPTIONS = {"enable_joint_friction": True, "nesterov_momentum": False}
# Central differences of a float32 rollout: with eps = 1e-2 and a loss of order one, the round-off of the difference
# quotient is near 1e-5 and the truncation error is near eps^2 times the third derivative. The tape and the
# differences agree to 3e-4 (relative) on this scene; the bounds keep a margin of about five above that.
_EPS = 1.0e-2
_RTOL = 2.0e-3
_ATOL = 2.0e-4


def _build_chain(device, *, requires_grad=True, friction=_FRICTION):
    """Three hinges about y with dry friction, under gravity."""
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
                friction=friction[i],
            )
        )
        parent = body
    builder.add_articulation(joints)
    return builder.finalize(device=device, requires_grad=requires_grad)


def _rollout(model, solver, joint_f, joint_qd, steps, tape=None):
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


def _mirrored(adjoint="unrolled"):
    return steel.DifferentiableOptions(forward="mirrored", pgs_adjoint=adjoint, truncated_sweeps=1)


def test_joint_friction_gradient_matches_central_differences(test, device):
    """The unrolled adjoint through sliding and sticking joint-friction rows equals central differences."""
    rng = np.random.default_rng(13)
    probe = _build_chain(device, requires_grad=False)
    weights_q = rng.normal(size=probe.joint_coord_count)
    weights_qd = rng.normal(size=probe.joint_dof_count)

    def loss_of(joint_f, joint_qd, tape=None):
        model = _build_chain(device)
        solver = SolverSteel(model, differentiable=True, differentiable_options=_mirrored(), **_OPTIONS)
        states, control = _rollout(model, solver, joint_f, joint_qd, _STEPS, tape)
        final = states[-1]
        loss = weights_q @ final.joint_q.numpy().astype(np.float64)
        loss += weights_qd @ final.joint_qd.numpy().astype(np.float64)
        return float(loss), states, control

    tape = wp.Tape()
    _, states, control = loss_of(_FORCE, _QD, tape)
    tape.backward(
        grads={
            states[-1].joint_q: wp.array(weights_q.astype(np.float32), dtype=float, device=device),
            states[-1].joint_qd: wp.array(weights_qd.astype(np.float32), dtype=float, device=device),
        }
    )

    # Every step builds the three rows; hinge 1 sticks inside its box, the others slide at its edge.
    interior = saturated = 0
    for state in states[1:]:
        c = state._steel_differentiable_buffers.contacts
        count = int(c.row_count.numpy()[0])
        kinds = c.row_type.numpy()[0, :count]
        test.assertEqual(int(np.sum(kinds == PGS_CONSTRAINT_TYPE_JOINT_FRICTION)), 3)
        impulses = np.abs(c.impulses[-1].numpy()[0, :count])
        bounds = c.row_mu.numpy()[0, :count]
        np.testing.assert_allclose(bounds, np.asarray(_FRICTION, np.float32) * _DT, rtol=1.0e-6)
        test.assertTrue(np.all(impulses <= bounds * (1.0 + 1.0e-6)))
        saturated += int(np.sum(impulses >= bounds * (1.0 - 1.0e-6)))
        interior += int(np.sum(impulses < 0.9 * bounds))
    test.assertEqual(saturated, 2 * _STEPS)
    test.assertEqual(interior, _STEPS)
    # The sticking hinge holds still.
    test.assertLess(abs(float(states[-1].joint_qd.numpy()[1])), 1.0e-4)

    analytic = {"joint_f": control.joint_f.grad.numpy(), "joint_qd": states[0].joint_qd.grad.numpy()}
    for name, base in (("joint_f", _FORCE), ("joint_qd", _QD)):
        for i in range(3):
            plus, minus = base.copy(), base.copy()
            plus[i] += _EPS
            minus[i] -= _EPS
            if name == "joint_f":
                fd = (loss_of(plus, _QD)[0] - loss_of(minus, _QD)[0]) / (2.0 * _EPS)
            else:
                fd = (loss_of(_FORCE, plus)[0] - loss_of(_FORCE, minus)[0]) / (2.0 * _EPS)
            with test.subTest(input=name, dof=i):
                test.assertTrue(np.isfinite(analytic[name][i]))
                np.testing.assert_allclose(analytic[name][i], fd, rtol=_RTOL, atol=_ATOL)


def test_joint_friction_forward_matches_default_step(test, device):
    """The mirrored forward reproduces the default step's joint friction (the default step requires CUDA)."""
    if not wp.get_device(device).is_cuda:
        test.skipTest("the default step builds joint-friction rows only on CUDA")
    reference_model = _build_chain(device, requires_grad=False)
    reference, _ = _rollout(reference_model, SolverSteel(reference_model, **_OPTIONS), _FORCE, _QD, _STEPS)
    model = _build_chain(device)
    solver = SolverSteel(model, differentiable=True, differentiable_options=_mirrored(), **_OPTIONS)
    states, _ = _rollout(model, solver, _FORCE, _QD, _STEPS)
    for attribute in ("joint_q", "joint_qd"):
        np.testing.assert_allclose(
            getattr(states[-1], attribute).numpy(), getattr(reference[-1], attribute).numpy(), rtol=0.0, atol=1.0e-5
        )


def test_joint_friction_truncated_adjoint_runs(test, device):
    """The truncated adjoint differentiates the last sweep of the joint-friction pass to a finite gradient."""
    model = _build_chain(device)
    solver = SolverSteel(model, differentiable=True, differentiable_options=_mirrored("truncated"), **_OPTIONS)
    tape = wp.Tape()
    states, control = _rollout(model, solver, _FORCE, _QD, _STEPS, tape)
    tape.backward(grads={states[-1].joint_qd: wp.ones(model.joint_dof_count, dtype=float, device=device)})
    test.assertTrue(np.all(np.isfinite(control.joint_f.grad.numpy())))
    test.assertTrue(np.any(control.joint_f.grad.numpy() != 0.0))


def test_joint_friction_unsupported_configs(test, device):
    """The production forward and the implicit and barrier adjoints still refuse joint friction."""
    model = _build_chain(device)
    with test.assertRaisesRegex(ValueError, 'enable_joint_friction=False under forward="production"'):
        SolverSteel(model, differentiable=True, differentiable_options=steel.DifferentiableOptions(), **_OPTIONS)
    for adjoint in ("implicit", "barrier"):
        with (
            test.subTest(adjoint=adjoint),
            test.assertRaisesRegex(ValueError, 'pgs_adjoint="unrolled" or "truncated" with joint friction rows'),
        ):
            SolverSteel(model, differentiable=True, differentiable_options=_mirrored(adjoint), **_OPTIONS)
    if not wp.get_device(device).is_cuda:
        with test.assertRaisesRegex(NotImplementedError, "enable_joint_friction=True"):
            SolverSteel(_build_chain(device, requires_grad=False), **_OPTIONS)


def test_joint_friction_coefficient_gradient_matches_central_differences(test, device):
    """``Model.joint_friction`` gets the adjoint of its boxes: sliding rows move with it, the sticking row does not."""
    rng = np.random.default_rng(29)
    probe = _build_chain(device, requires_grad=False)
    weights_q = rng.normal(size=probe.joint_coord_count)
    weights_qd = rng.normal(size=probe.joint_dof_count)

    def loss_of(friction, tape=None):
        model = _build_chain(device, friction=friction)
        solver = SolverSteel(model, differentiable=True, differentiable_options=_mirrored(), **_OPTIONS)
        states, _ = _rollout(model, solver, _FORCE, _QD, _STEPS, tape)
        final = states[-1]
        loss = weights_q @ final.joint_q.numpy().astype(np.float64)
        loss += weights_qd @ final.joint_qd.numpy().astype(np.float64)
        return float(loss), states, model

    tape = wp.Tape()
    _, states, model = loss_of(_FRICTION, tape)
    test.assertIsNotNone(model.joint_friction.grad)
    tape.backward(
        grads={
            states[-1].joint_q: wp.array(weights_q.astype(np.float32), dtype=float, device=device),
            states[-1].joint_qd: wp.array(weights_qd.astype(np.float32), dtype=float, device=device),
        }
    )
    analytic = model.joint_friction.grad.numpy()
    base = np.asarray(_FRICTION, np.float64)
    for i in range(3):
        plus, minus = base.copy(), base.copy()
        plus[i] += _EPS
        minus[i] -= _EPS
        fd = (loss_of(tuple(plus))[0] - loss_of(tuple(minus))[0]) / (2.0 * _EPS)
        with test.subTest(dof=i):
            test.assertTrue(np.isfinite(analytic[i]))
            np.testing.assert_allclose(analytic[i], fd, rtol=_RTOL, atol=_ATOL)
    # The sliding hinges carry a gradient of order one; the scene is not a trivial zero.
    test.assertGreater(abs(float(analytic[0])), 1.0e-2)
    test.assertGreater(abs(float(analytic[2])), 1.0e-2)


def test_joint_friction_coefficient_gradient_skips_rejected_worlds(test, device):
    """A world whose step is rejected adds no ``Model.joint_friction`` gradient, as for its other inputs."""
    model = _build_chain(device)
    options = steel.DifferentiableOptions(
        forward="mirrored", pgs_adjoint="unrolled", world_diagnostics=True, zero_nonfinite_adjoints=True
    )
    solver = SolverSteel(model, differentiable=True, differentiable_options=options, **_OPTIONS)
    tape = wp.Tape()
    states, _ = _rollout(model, solver, _FORCE, _QD, _STEPS, tape)
    tape.backward(grads={states[-1].joint_qd: wp.ones(model.joint_dof_count, dtype=float, device=device)})
    accepted = model.joint_friction.grad.numpy().copy()
    test.assertTrue(np.all(np.isfinite(accepted)))
    test.assertTrue(np.any(accepted != 0.0))
    tape.zero()
    seed = np.ones(model.joint_dof_count, np.float32)
    seed[0] = np.nan
    tape.backward(grads={states[-1].joint_qd: wp.array(seed, dtype=float, device=device)})
    np.testing.assert_array_equal(model.joint_friction.grad.numpy(), np.zeros(3, np.float32))


def test_joint_friction_invalid_value_flagged_by_step(test, device):
    """The differentiable step flags invalid friction written without a notification, as the default step does."""
    for value in (float("nan"), -1.0):
        with test.subTest(value=value):
            model = _build_chain(device)
            solver = SolverSteel(model, differentiable=True, differentiable_options=_mirrored(), **_OPTIONS)
            solver.check_constraint_capacity()
            friction = model.joint_friction.numpy()
            friction[1] = value
            model.joint_friction.assign(friction)
            _rollout(model, solver, _FORCE, _QD, 1)
            # The chain is built outside any world, so the flag lands in the global entry, reported as world -1.
            with test.assertRaisesRegex(RuntimeError, r"Model.joint_friction was invalid at a step in worlds \[-1\]"):
                solver.check_constraint_capacity()


def test_joint_friction_coefficient_zero_warns(test, device):
    """A DOF with zero friction builds no row, so its coefficient gradient is zero; the step warns once."""
    model = _build_chain(device, friction=(4.0, 0.0, 0.3))
    solver = SolverSteel(model, differentiable=True, differentiable_options=_mirrored(), **_OPTIONS)
    with test.assertWarnsRegex(newton.NewtonWarning, "zero joint friction"):
        _rollout(model, solver, _FORCE, _QD, 2, wp.Tape())


class TestSteelDifferentiableJointFriction(unittest.TestCase):
    pass


_devices = get_test_devices()
for _test in (
    test_joint_friction_gradient_matches_central_differences,
    test_joint_friction_forward_matches_default_step,
    test_joint_friction_truncated_adjoint_runs,
    test_joint_friction_unsupported_configs,
    test_joint_friction_coefficient_gradient_matches_central_differences,
    test_joint_friction_coefficient_gradient_skips_rejected_worlds,
    test_joint_friction_invalid_value_flagged_by_step,
    test_joint_friction_coefficient_zero_warns,
):
    add_function_test(TestSteelDifferentiableJointFriction, _test.__name__, _test, devices=_devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
