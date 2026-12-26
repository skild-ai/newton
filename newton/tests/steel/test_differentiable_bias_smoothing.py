# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Gradients of a box resting on the ground with its corners on both sides of zero gap.

The default step's contact gap bias has a kink at zero gap (slope ``beta / dt`` in overlap, ``speculative / dt``
apart). A resting box settles on it, and its corners end up nanometres on either side. The hard derivative then
gives each corner another slope, and the gradient turns a height change into a spin that the forward does not have.
``DifferentiableOptions.contact_bias_smoothing`` blends the slopes in the backward; the forward is unchanged.
"""

import unittest
import warnings

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverSteel
from newton.tests.unittest_utils import add_function_test, get_test_devices

_DT = 1.0 / 60.0
_H = 0.04
_TILT = 2.0e-6  # rad about x: corners at y = +-H are +-8e-8 m off zero gap


def _model(device, worlds, requires_grad):
    top = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    b = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    body = b.add_body(xform=wp.transform((0.0, 0.0, _H), wp.quat_identity()))
    b.add_shape_box(body, hx=_H, hy=_H, hz=_H, cfg=newton.ModelBuilder.ShapeConfig(mu=0.5, density=300.0))
    top.replicate(b, worlds)
    top.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.5))
    m = top.finalize(device=device, requires_grad=requires_grad)
    m.rigid_contact_max = 16 * worlds
    return m


def _start_q():
    s = np.sin(0.5 * _TILT)
    return np.array([0.0, 0.0, _H, s, 0.0, 0.0, np.cos(0.5 * _TILT)], np.float64)


def _solver_options():
    # RUN_TO_RUN in the solver and the collision pipelines: on CUDA the default mode's settled stack, and with it
    # the central differences, change from run to run.
    return {
        "iterations": 32,
        "friction_anchor_beta": 0.0,
        "contact_warmstart": False,
        "nesterov_momentum": False,
        "deterministic": wp.DeterministicMode.RUN_TO_RUN,
    }


def _pipeline(model):
    return newton.CollisionPipeline(
        model, rigid_contact_max=model.rigid_contact_max, deterministic=wp.DeterministicMode.RUN_TO_RUN
    )


def _jacobian_z(device, smoothing):
    """d(joint_q, joint_qd after one step) / d(z) by the taped production step."""
    from newton._src.solvers.steel.differentiable import DifferentiableOptions  # noqa: PLC0415

    model = _model(device, 1, True)
    opts = DifferentiableOptions(
        pgs_adjoint="implicit",
        forward="production",
        contact_bias_smoothing=smoothing,
        parameter_check="off",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        solver = SolverSteel(model, differentiable=True, differentiable_options=opts, **_solver_options())
    pipe = _pipeline(model)
    s0, s1 = model.state(requires_grad=True), model.state(requires_grad=True)
    s0.joint_q.assign(_start_q().astype(np.float32))
    newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
    contacts = pipe.contacts()
    pipe.collide(s0, contacts)
    tape = wp.Tape()
    with tape:
        solver.step(s0, s1, model.control(), contacts, _DT)
    rows = []
    for j in range(13):
        gq, gqd = np.zeros(7, np.float32), np.zeros(6, np.float32)
        (gq if j < 7 else gqd)[j if j < 7 else j - 7] = 1.0
        tape.backward(grads={s1.joint_q: wp.array(gq, device=device), s1.joint_qd: wp.array(gqd, device=device)})
        rows.append(s0.joint_q.grad.numpy()[2])
        tape.zero()
    return np.array(rows), int(contacts.rigid_contact_count.numpy()[0])


def _fd_z(device, eps):
    model = _model(device, 2, False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        solver = SolverSteel(model, **_solver_options())
    pipe = _pipeline(model)
    s0, s1 = model.state(), model.state()
    q = np.tile(_start_q(), (2, 1))
    q[0, 2] += eps
    q[1, 2] -= eps
    s0.joint_q.assign(q.reshape(-1).astype(np.float32))
    newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
    contacts = pipe.contacts()
    pipe.collide(s0, contacts)
    solver.step(s0, s1, model.control(), contacts, _DT)
    out = np.concatenate([s1.joint_q.numpy().reshape(2, 7), s1.joint_qd.numpy().reshape(2, 6)], 1)
    return (out[0] - out[1]) / (2.0 * eps)


def test_straddling_corners_spin_without_smoothing(test, device):
    """The hard one-sided slopes give a spin about a horizontal axis that central differences do not show."""
    jac, count = _jacobian_z(device, 0.0)
    test.assertEqual(count, 4)
    fd = _fd_z(device, 1.0e-4)
    test.assertLess(abs(fd[7 + 3]), 1.0)  # d omega_x / d z of the forward
    test.assertGreater(abs(jac[7 + 3]), 50.0)


def test_smoothing_matches_central_differences(test, device):
    """With the blended slope, the height column of the step Jacobian matches central differences."""
    jac, _ = _jacobian_z(device, 1.0e-4)
    fd = _fd_z(device, 1.0e-4)
    test.assertLess(abs(jac[7 + 3]), 1.0)
    test.assertLess(abs(jac[7 + 4]), 1.0)
    test.assertAlmostEqual(jac[7 + 2] / fd[7 + 2], 1.0, delta=0.05)  # d vz / d z, mean slope 0.6 / dt
    test.assertAlmostEqual(jac[2] / fd[2], 1.0, delta=0.05)  # d z / d z
    # The forward is the default step's: the backward option changes no forward value.
    test.assertAlmostEqual(-fd[7 + 2] * _DT, 0.6, delta=0.03)


def _stack_model(device, worlds, requires_grad):
    top = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    b = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, density=300.0)
    lower = b.add_body(xform=wp.transform((0.0, 0.0, _H), wp.quat_identity()))
    b.add_shape_box(lower, hx=_H, hy=_H, hz=_H, cfg=cfg)
    upper = b.add_body(xform=wp.transform((0.01, 0.005, 3.0 * _H), wp.quat_from_axis_angle(wp.vec3(0, 0, 1), 0.2)))
    b.add_shape_box(upper, hx=_H, hy=_H, hz=_H, cfg=cfg)
    top.replicate(b, worlds)
    top.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.5))
    m = top.finalize(device=device, requires_grad=requires_grad)
    m.rigid_contact_max = 32 * worlds
    return m


def _stack_jacobians(device, smoothing, eps=1.0e-4, settle=90):
    """Settled two-box stack: d(state after one step) / d(heights of both boxes), AD and central differences."""
    from newton._src.solvers.steel.differentiable import DifferentiableOptions  # noqa: PLC0415

    plain = _stack_model(device, 5, False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        solver = SolverSteel(plain, **_solver_options())
    pipe = _pipeline(plain)
    a, b, contacts = plain.state(), plain.state(), pipe.contacts()
    for _ in range(settle):
        pipe.collide(a, contacts)
        solver.step(a, b, plain.control(), contacts, _DT)
        a, b = b, a
    q0 = a.joint_q.numpy().reshape(5, 14)[0].copy()
    qd0 = a.joint_qd.numpy().reshape(5, 12)[0].copy()
    # central differences in the heights of both boxes (worlds 1-4), world 0 nominal
    q = np.tile(q0, (5, 1))
    q[1, 2] += eps
    q[2, 2] -= eps
    q[3, 9] += eps
    q[4, 9] -= eps
    a.joint_q.assign(q.reshape(-1))
    a.joint_qd.assign(np.tile(qd0, 5))
    newton.eval_fk(plain, a.joint_q, a.joint_qd, a)
    pipe.collide(a, contacts)
    solver.step(a, b, plain.control(), contacts, _DT)
    out = np.concatenate([b.joint_q.numpy().reshape(5, 14), b.joint_qd.numpy().reshape(5, 12)], 1)
    fd = np.stack([(out[1] - out[2]) / (2 * eps), (out[3] - out[4]) / (2 * eps)], 1)

    model = _stack_model(device, 1, True)
    opts = DifferentiableOptions(
        pgs_adjoint="implicit", forward="production", contact_bias_smoothing=smoothing, parameter_check="off"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dsolver = SolverSteel(model, differentiable=True, differentiable_options=opts, **_solver_options())
    dpipe = _pipeline(model)
    s0, s1 = model.state(requires_grad=True), model.state(requires_grad=True)
    s0.joint_q.assign(q0)
    s0.joint_qd.assign(qd0)
    newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
    dcontacts = dpipe.contacts()
    dpipe.collide(s0, dcontacts)
    tape = wp.Tape()
    with tape:
        dsolver.step(s0, s1, model.control(), dcontacts, _DT)
    ad = np.zeros_like(fd)
    for j in range(26):
        gq, gqd = np.zeros(14, np.float32), np.zeros(12, np.float32)
        (gq if j < 14 else gqd)[j if j < 14 else j - 14] = 1.0
        tape.backward(grads={s1.joint_q: wp.array(gq, device=device), s1.joint_qd: wp.array(gqd, device=device)})
        ad[j] = s0.joint_q.grad.numpy()[[2, 9]]
        tape.zero()
    return ad, fd


def test_smoothing_on_a_box_stack(test, device):
    """On a settled two-box stack the blended slopes bring the height columns of the step Jacobian closer to
    central differences (CPU: relative error 1.44 hard, 0.53 blended)."""
    ad0, fd = _stack_jacobians(device, 0.0)
    ad1, _ = _stack_jacobians(device, 1.0e-4)
    err0 = np.linalg.norm(ad0 - fd) / np.linalg.norm(fd)
    err1 = np.linalg.norm(ad1 - fd) / np.linalg.norm(fd)
    test.assertLess(err1, 0.6 * err0)


class TestDifferentiableBiasSmoothing(unittest.TestCase):
    pass


devices = get_test_devices()
add_function_test(
    TestDifferentiableBiasSmoothing,
    "test_straddling_corners_spin_without_smoothing",
    test_straddling_corners_spin_without_smoothing,
    devices=devices,
)
add_function_test(
    TestDifferentiableBiasSmoothing,
    "test_smoothing_matches_central_differences",
    test_smoothing_matches_central_differences,
    devices=devices,
)
add_function_test(
    TestDifferentiableBiasSmoothing,
    "test_smoothing_on_a_box_stack",
    test_smoothing_on_a_box_stack,
    devices=devices,
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
