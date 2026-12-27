# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Model arrays the differentiable Steel step differentiates, the check for the ones it does not, and gradients of
parameters at zero."""

import unittest
import warnings

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverSteel, steel
from newton.tests.unittest_utils import add_function_test, get_test_devices

_DT = 1.0 / 120.0
_STEPS = 4
_MESSAGE = "writes no complete gradient"


def _build_chain(device, *, zero=False, shapes=False, requires_grad=True):
    """Three hinges with drives, armature, passive springs and damping, all at zero with ``zero``."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    parent = -1
    joints = []
    for i in range(3):
        body = builder.add_link(
            mass=1.0 + 0.3 * i,
            inertia=wp.mat33(np.diag([0.02 + 0.01 * i, 0.03, 0.015 + 0.005 * i])),
            com=wp.vec3(0.25, 0.0, 0.0),
        )
        if shapes:
            builder.add_shape_sphere(body, radius=0.05)
        joints.append(
            builder.add_joint_revolute(
                parent,
                body,
                parent_xform=wp.transform(wp.vec3(0.5 if parent >= 0 else 0.0, 0.0, 0.0), wp.quat_identity()),
                axis=(0.0, 1.0, 0.0) if i % 2 == 0 else (0.0, 0.3, 0.95),
                target_ke=0.0 if zero else 20.0,
                target_kd=0.0 if zero else 1.0,
                armature=0.0 if zero else 0.05 + 0.02 * i,
                damping=0.0 if zero else 0.3 + 0.1 * i,
            )
        )
        parent = body
    builder.add_articulation(joints)
    model = builder.finalize(device=device, requires_grad=requires_grad)
    model.joint_stiffness.assign(np.zeros(3, np.float32) if zero else np.array([40.0, 30.0, 50.0], np.float32))
    model.joint_rest_q.assign(np.array([0.6, -0.5, 0.7], np.float32))
    return model


def _rollout(model, solver, tape=None):
    states = [model.state(requires_grad=model.requires_grad) for _ in range(_STEPS + 1)]
    states[0].joint_q.assign(np.array([0.3, -0.2, 0.4], np.float32))
    states[0].joint_qd.assign(np.array([0.8, -1.1, 0.5], np.float32))
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    control = model.control()
    control.joint_target_q.assign(np.array([0.1, 0.2, -0.3], np.float32))
    control.joint_f.assign(np.array([0.4, -0.2, 0.1], np.float32))
    for k in range(_STEPS):
        if tape is not None:
            with tape:
                solver.step(states[k], states[k + 1], control, None, _DT)
        else:
            solver.step(states[k], states[k + 1], control, None, _DT)
    return states[-1]


def _solver(model, options=None, **kwargs):
    return SolverSteel(
        model,
        differentiable=True,
        differentiable_options=options or steel.DifferentiableOptions(),
        nesterov_momentum=False,
        velocity_limit_mode="stateless",
        **kwargs,
    )


def _check_messages(model, solver, *, taped_rollouts=1):
    """Run an untaped rollout, then taped ones; return the check's messages and whether the untaped one warned."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _rollout(model, solver)
        untaped = [str(w.message) for w in caught if _MESSAGE in str(w.message)]
        for _ in range(taped_rollouts):
            _rollout(model, solver, tape=wp.Tape())
    return [str(w.message) for w in caught if _MESSAGE in str(w.message)], untaped


def test_differentiable_parameters_list(test, device):
    """The list names the differentiated arrays, the option-dependent ones only with their option."""
    model = _build_chain(device, shapes=True)
    names = _solver(model).differentiable_parameters()
    for name in (
        "body_mass",
        "body_inertia",
        "gravity",
        "joint_X_p",
        "joint_axis",
        "joint_armature",
        "joint_damping",
        "joint_stiffness",
        "joint_rest_q",
        "joint_target_ke",
        "joint_target_kd",
        "joint_limit_lower",
        "body_com",
        # friction_gradients=None resolves on: shape_material_mu requires grad.
        "shape_material_mu",
    ):
        test.assertIn(name, names)
        test.assertIsNotNone(getattr(model, name))
    for name in ("joint_velocity_limit", "joint_friction", "shape_material_restitution", "shape_scale"):
        test.assertNotIn(name, names)
    names = _solver(model, steel.DifferentiableOptions(friction_gradients=False)).differentiable_parameters()
    test.assertNotIn("shape_material_mu", names)
    options = steel.DifferentiableOptions(friction_gradients=True, restitution_gradients=True)
    names = _solver(model, options).differentiable_parameters()
    test.assertIn("shape_material_mu", names)
    test.assertIn("shape_material_restitution", names)
    names = _solver(model, enable_joint_velocity_limits=True).differentiable_parameters()
    test.assertIn("joint_velocity_limit", names)
    with test.assertRaisesRegex(ValueError, "differentiable=True"):
        SolverSteel(_build_chain(device, requires_grad=False)).differentiable_parameters()


def test_parameter_check_follows_paths_not_values(test, device):
    """The check names the read arrays without a gradient path, once, at any value, and never a differentiated one."""
    no_mu = steel.DifferentiableOptions(friction_gradients=False)
    for zero in (False, True):
        model = _build_chain(device, zero=zero, shapes=True)
        found, untaped = _check_messages(model, _solver(model, no_mu), taped_rollouts=2)
        with test.subTest(zero=zero):
            test.assertEqual(untaped, [])
            test.assertEqual(len(found), 1, found)
            test.assertIn("shape_material_mu (friction_gradients=False)", found[0])
            for name in _solver(model, no_mu).differentiable_parameters():
                test.assertNotIn(f"{name} (", found[0])
            test.assertNotIn("body_com", found[0])
            test.assertNotIn("joint_velocity_limit", found[0])
        # Every array this chain reads has a gradient path.
        model = _build_chain(device, zero=zero)
        found, _ = _check_messages(model, _solver(model), taped_rollouts=2)
        test.assertEqual(found, [])

    model = _build_chain(device, zero=True, shapes=True)
    # The restitution gap is reported only while a coefficient can make a contact rebound
    # (test_differentiable_restitution covers the coefficients at zero).
    model.shape_material_restitution.assign(np.full(3, 0.2, np.float32))
    found, _ = _check_messages(model, _solver(model, no_mu))
    test.assertEqual(len(found), 1, found)
    test.assertIn("shape_material_mu (friction_gradients=False)", found[0])
    test.assertIn("shape_material_restitution (restitution_gradients=False)", found[0])
    # Geometry is checked only when named.
    test.assertNotIn("shape_scale", found[0])
    test.assertNotIn("shape_transform", found[0])
    options = steel.DifferentiableOptions(checked_parameters=("shape_scale", "body_mass"))
    found, _ = _check_messages(model, _solver(model, options))
    test.assertEqual(len(found), 1, found)
    test.assertIn("shape_scale", found[0])
    test.assertNotIn("body_mass", found[0])
    test.assertNotIn("shape_material_mu", found[0])

    # Naming only differentiated arrays, or turning the check off, is quiet.
    for options in (
        steel.DifferentiableOptions(checked_parameters=("body_mass", "joint_target_ke", "joint_damping")),
        steel.DifferentiableOptions(checked_parameters=()),
        steel.DifferentiableOptions(parameter_check="off"),
    ):
        found, _ = _check_messages(model, _solver(model, options))
        test.assertEqual(found, [], options)

    # Paths that depend on solver features: velocity limits (differentiated) and PhysX drive rows.
    model = _build_chain(device)
    found, _ = _check_messages(model, _solver(model, enable_joint_velocity_limits=True))
    test.assertEqual(found, [])
    mirrored = steel.DifferentiableOptions(pgs_adjoint="unrolled", forward="mirrored")
    found, _ = _check_messages(model, _solver(model, mirrored, drive_mode="rows"))
    test.assertIn("joint_target_ke (drive_mode=", found[0])
    test.assertIn("joint_target_kd (drive_mode=", found[0])

    _solver(model, steel.DifferentiableOptions(parameter_check="raise"))
    model = _build_chain(device, shapes=True)
    with test.assertRaisesRegex(ValueError, "shape_material_mu"):
        _solver(model, steel.DifferentiableOptions(parameter_check="raise", friction_gradients=False))
    _solver(
        model,
        steel.DifferentiableOptions(
            parameter_check="raise", friction_gradients=False, checked_parameters=("body_mass",)
        ),
    )
    model = _build_chain(device)
    with test.assertRaisesRegex(ValueError, "unknown model attributes: joint_gain"):
        _solver(model, steel.DifferentiableOptions(checked_parameters=("joint_gain",)))
    with test.assertRaisesRegex(ValueError, "parameter_check"):
        steel.DifferentiableOptions(parameter_check="loud")
    with test.assertRaisesRegex(ValueError, "checked_parameters"):
        steel.DifferentiableOptions(checked_parameters="body_mass")


def _loss_weights():
    rng = np.random.default_rng(11)
    return rng.normal(size=3), rng.normal(size=3), rng


def _tape_gradients(device, options, name=None, value=None):
    wq, wqd, _ = _loss_weights()
    model = _build_chain(device, zero=True)
    if name is not None:
        getattr(model, name).assign(value.astype(np.float32))
    tape = wp.Tape()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", newton.NewtonWarning)
        final = _rollout(model, _solver(model, options), tape=tape)
    tape.backward(
        grads={
            final.joint_q: wp.array(wq.astype(np.float32), dtype=float, device=device),
            final.joint_qd: wp.array(wqd.astype(np.float32), dtype=float, device=device),
        }
    )
    return model


def _forward_loss(device, name, value):
    wq, wqd, _ = _loss_weights()
    model = _build_chain(device, zero=True, requires_grad=False)
    getattr(model, name).assign(value.astype(np.float32))
    final = _rollout(model, SolverSteel(model, nesterov_momentum=False, velocity_limit_mode="stateless"))
    return float(wq @ final.joint_q.numpy().astype(np.float64) + wqd @ final.joint_qd.numpy().astype(np.float64))


def _check_zero_parameters(test, device, options):
    """Drive gains and passive damping at zero: the tape gradient is the derivative toward positive values.

    The forward drops a drive with both gains zero and clamps negative damping, so the loss has a kink at zero
    and central differences there average the two sides. The second-order one-sided difference
    ``(-3 f(0) + 4 f(h) - f(2 h)) / (2 h)`` measures the derivative toward positive values: with h = 1e-2 on unit
    directions, the float32 loss rounding (about 1e-7 per rollout) contributes about 8e-7 / 2e-2 = 4e-5, 1.2e-3
    relative to the smallest slope here (damping, 3.4e-2), and the truncation error is O(h^2). On CPU the largest
    error is 1.2e-3 (kd). The bound 5e-3 is far below the error of 1.0 that a missing gradient gives.
    """
    _, _, rng = _loss_weights()
    model = _tape_gradients(device, options)
    for name in ("joint_target_ke", "joint_target_kd", "joint_damping"):
        base = getattr(model, name).numpy().astype(np.float64)
        test.assertEqual(float(np.abs(base).max()), 0.0)
        direction = np.abs(rng.normal(size=3))
        analytic = float(getattr(model, name).grad.numpy().astype(np.float64) @ direction)
        h = 1.0e-2
        f0 = _forward_loss(device, name, base)
        f1 = _forward_loss(device, name, base + h * direction)
        f2 = _forward_loss(device, name, base + 2.0 * h * direction)
        fd = (-3.0 * f0 + 4.0 * f1 - f2) / (2.0 * h)
        test.assertGreater(abs(fd), 1.0e-2, name)
        test.assertLess(abs(analytic - fd), 5.0e-3 * abs(fd), f"{name}: tape {analytic:.6e} fd {fd:.6e}")
        # The tape gradient is continuous from the positive side: at 1e-4 it changes by about 1e-5 relative.
        nearby = _tape_gradients(device, options, name, base + 1.0e-4 * direction)
        positive = float(getattr(nearby, name).grad.numpy().astype(np.float64) @ direction)
        test.assertLess(abs(analytic - positive), 1.0e-3 * abs(positive), f"{name}: {analytic:.6e} {positive:.6e}")


def test_zero_parameters_production(test, device):
    _check_zero_parameters(test, device, steel.DifferentiableOptions())


def test_zero_parameters_mirrored_unrolled(test, device):
    _check_zero_parameters(test, device, steel.DifferentiableOptions(pgs_adjoint="unrolled", forward="mirrored"))


class TestSteelDifferentiableParameters(unittest.TestCase):
    pass


for _test in (
    test_differentiable_parameters_list,
    test_parameter_check_follows_paths_not_values,
    test_zero_parameters_production,
    test_zero_parameters_mirrored_unrolled,
):
    add_function_test(TestSteelDifferentiableParameters, _test.__name__, _test, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main()
