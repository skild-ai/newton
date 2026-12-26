# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tape gradients of the joint armature, passive damping, passive stiffness and spring rest coordinates against
central differences."""

import unittest

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverSteel, steel
from newton.tests.unittest_utils import add_function_test, get_test_devices

_DT = 1.0 / 120.0
_STEPS = 4
# Relative step of the central differences. The float32 rollout rounds the loss at about 1e-7 per step, so
# the difference quotient carries a noise of order 1e-6 / (2 * 1e-2 * |dL/dp|), about 1e-3 for the smallest
# gradient here (damping, 6e-3); the truncation error is O(1e-4). On CPU the largest error is 2.3e-4 at
# this step, and steps of 3e-2 and 1e-1 agree with it to the same order. 2e-3 is far below the error of
# 1.0 that a missing gradient gives.
_EPS = 1.0e-2
_RTOL = 2.0e-3
_PARAMS = ("joint_armature", "joint_damping", "joint_stiffness", "joint_rest_q")


def _build(device):
    """A three-link chain with drives, armature, passive damping and passive springs, without limits or contacts."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    parent = -1
    joints = []
    for i in range(3):
        body = builder.add_link(
            mass=1.0 + 0.3 * i,
            inertia=wp.mat33(np.diag([0.02 + 0.01 * i, 0.03, 0.015 + 0.005 * i])),
            com=wp.vec3(0.25, 0.0, 0.0),
        )
        joints.append(
            builder.add_joint_revolute(
                parent,
                body,
                parent_xform=wp.transform(wp.vec3(0.5 if parent >= 0 else 0.0, 0.0, 0.0), wp.quat_identity()),
                axis=(0.0, 1.0, 0.0) if i % 2 == 0 else (0.0, 0.3, 0.95),
                target_ke=20.0,
                target_kd=1.0,
                armature=0.05 + 0.02 * i,
                damping=0.3 + 0.1 * i,
            )
        )
        parent = body
    builder.add_articulation(joints)
    model = builder.finalize(device=device, requires_grad=True)
    model.joint_stiffness.assign(np.array([40.0, 30.0, 50.0], dtype=np.float32))
    model.joint_rest_q.assign(np.array([0.6, -0.5, 0.7], dtype=np.float32))
    return model


def _rollout(device, options, *, param=None, value=None, tape=None, serial_cholesky=False):
    model = _build(device)
    if param is not None:
        getattr(model, param).assign(value.astype(np.float32))
    solver = SolverSteel(
        model,
        differentiable=True,
        differentiable_options=options,
        nesterov_momentum=False,
        velocity_limit_mode="stateless",
    )
    if serial_cholesky:
        solver._differentiable_step._parallel_cholesky_adjoint = False
    states = [model.state(requires_grad=True) for _ in range(_STEPS + 1)]
    states[0].joint_q.assign(np.array([0.3, -0.2, 0.4], dtype=np.float32))
    states[0].joint_qd.assign(np.array([0.8, -1.1, 0.5], dtype=np.float32))
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    control = model.control()
    control.joint_target_q.assign(np.array([0.1, 0.2, -0.3], dtype=np.float32))
    control.joint_f.assign(np.array([0.4, -0.2, 0.1], dtype=np.float32))
    for k in range(_STEPS):
        if tape is not None:
            with tape:
                solver.step(states[k], states[k + 1], control, None, _DT)
        else:
            solver.step(states[k], states[k + 1], control, None, _DT)
    return model, states[-1]


def _loss(state, wq, wqd):
    return float(wq @ state.joint_q.numpy().astype(np.float64) + wqd @ state.joint_qd.numpy().astype(np.float64))


def _check_params_match_central_differences(test, device, options, serial_cholesky=False):
    rng = np.random.default_rng(7)
    wq = rng.normal(size=3)
    wqd = rng.normal(size=3)
    tape = wp.Tape()
    model, final = _rollout(device, options, tape=tape, serial_cholesky=serial_cholesky)
    tape.backward(
        grads={
            final.joint_q: wp.array(wq.astype(np.float32), dtype=float, device=device),
            final.joint_qd: wp.array(wqd.astype(np.float32), dtype=float, device=device),
        }
    )
    for name in _PARAMS:
        base = getattr(model, name).numpy().astype(np.float64)
        direction = rng.normal(size=base.shape) * base
        analytic = float(getattr(model, name).grad.numpy().astype(np.float64) @ direction)
        plus = _loss(_rollout(device, options, param=name, value=base + _EPS * direction)[1], wq, wqd)
        minus = _loss(_rollout(device, options, param=name, value=base - _EPS * direction)[1], wq, wqd)
        fd = (plus - minus) / (2.0 * _EPS)
        test.assertGreater(abs(fd), 1.0e-3, name)

        test.assertLess(abs(analytic - fd), _RTOL * abs(fd), f"{name}: tape {analytic:.6e} fd {fd:.6e}")


def test_joint_params_production(test, device):
    _check_params_match_central_differences(test, device, steel.DifferentiableOptions())


def test_joint_params_mirrored_unrolled(test, device):
    _check_params_match_central_differences(
        test, device, steel.DifferentiableOptions(pgs_adjoint="unrolled", forward="mirrored")
    )


def test_joint_params_serial_cholesky_adjoint(test, device):
    _check_params_match_central_differences(test, device, steel.DifferentiableOptions(), serial_cholesky=True)


class TestSteelDifferentiableJointParams(unittest.TestCase):
    pass


for _test in (
    test_joint_params_production,
    test_joint_params_mirrored_unrolled,
    test_joint_params_serial_cholesky_adjoint,
):
    add_function_test(TestSteelDifferentiableJointParams, _test.__name__, _test, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main()
