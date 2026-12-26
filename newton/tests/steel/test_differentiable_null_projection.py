# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Damped implicit adjoint on redundant rows (``DifferentiableOptions.implicit_null_projection``).

A box with a heavy sphere off center rests on two friction patches with soft contacts. Their tangent rows are nearly
redundant: the undamped implicit system has an eigenvalue below its rank tolerance, and the impulse adjoint has a small
part along it. The damped solve puts about ``part / eps`` on that direction; at ``implicit_regularization=1e-6`` the
gradient is about 19 % off central differences. Removing that part before the damped solve keeps it bounded.
"""

import contextlib
import unittest
import warnings

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverSteel, steel
from newton.tests.unittest_utils import add_function_test, get_test_devices

_DT = 1.0 / 120.0


def _lopsided_box():
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = newton.ModelBuilder.ShapeConfig(mu=1.0, restitution=0.0, density=1000.0)
    heavy = newton.ModelBuilder.ShapeConfig(mu=1.0, restitution=0.0, density=9000.0)
    body = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0396), wp.quat_identity()))
    builder.add_shape_box(body, hx=0.08, hy=0.05, hz=0.04, cfg=cfg)
    builder.add_shape_sphere(
        body, xform=wp.transform(wp.vec3(0.05, 0.02, 0.01), wp.quat_identity()), radius=0.015, cfg=heavy
    )
    builder.add_articulation([builder.add_joint_free(parent=-1, child=body)])
    builder.add_ground_plane(cfg=cfg)
    qd = [0.3, -0.2, 0.0, 0.0, 0.0, -1.5]
    force = [2.0, 2.0, 0.0, 0.0, 0.0, -0.04]
    return builder, {"contact_regularization": 0.3}, qd, force, 6


def _sliding_sphere():
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, restitution=0.0, density=1000.0)
    body = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0995), wp.quat_identity()))
    builder.add_shape_sphere(body, radius=0.1, cfg=cfg)
    builder.add_articulation([builder.add_joint_free(parent=-1, child=body)])
    builder.add_ground_plane(cfg=cfg)
    return builder, {}, [0.8, -0.3, 0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0], 4


def _sliding_box():
    """A yawed box that slides and spins on four point-friction corners: a null direction that moves the box."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, restitution=0.0, density=1000.0)
    yaw = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.6)
    body = builder.add_link(xform=wp.transform(wp.vec3(0.1, -0.05, 0.0495), yaw))
    builder.add_shape_box(body, hx=0.08, hy=0.05, hz=0.05, cfg=cfg)
    builder.add_articulation([builder.add_joint_free(parent=-1, child=body)])
    builder.add_ground_plane(cfg=cfg)
    return builder, {"friction_anchor_beta": 0.0}, [0.6, -0.3, 0.0, 0.0, 0.0, 2.0], [0.0] * 6, 6


def _rollout(device, scene, options, q0=None, qd0=None, gradient=False):
    """Weighted final state, or the gradients of it in the initial positions (first 3) and velocities."""
    builder, solver_kwargs, qd_init, force, steps = scene()
    model = builder.finalize(device=device, requires_grad=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        solver = SolverSteel(
            model,
            differentiable=True,
            differentiable_options=options,
            iterations=64,
            nesterov_momentum=False,
            velocity_limit_mode="stateless",
            enable_restitution=False,
            **solver_kwargs,
        )
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64)
    states = [model.state(requires_grad=True) for _ in range(steps + 1)]
    states[0].joint_q.assign(model.joint_q.numpy() if q0 is None else q0)
    states[0].joint_qd.assign(np.array(qd_init, np.float32) if qd0 is None else qd0)
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    control = model.control()
    control.joint_f.assign(np.array(force, np.float32))
    tape = wp.Tape() if gradient else None
    for k in range(steps):
        contacts = pipeline.contacts()
        pipeline.collide(states[k], contacts)
        with tape if tape is not None else contextlib.nullcontext():
            solver.step(states[k], states[k + 1], control, contacts, _DT)
    rng = np.random.default_rng(7)
    wq = rng.normal(size=7).astype(np.float32)
    wqd = (0.3 * rng.normal(size=6)).astype(np.float32)
    final = states[-1]
    if not gradient:
        return float(final.joint_q.numpy().astype(np.float64) @ wq + final.joint_qd.numpy().astype(np.float64) @ wqd)
    tape.backward(grads={final.joint_q: wp.array(wq, device=device), final.joint_qd: wp.array(wqd, device=device)})
    return np.concatenate((states[0].joint_q.grad.numpy()[:3], states[0].joint_qd.grad.numpy())).astype(np.float64)


def _finite_difference(device, scene):
    builder, _, qd_init, _, _ = scene()
    q_base = builder.finalize(device=device).joint_q.numpy()
    qd_base = np.array(qd_init, np.float32)
    options = steel.DifferentiableOptions(pgs_adjoint="unrolled")
    out = np.zeros(9)
    for i in range(9):
        values = []
        for sign in (1.0, -1.0):
            q, qd = q_base.copy(), qd_base.copy()
            if i < 3:
                eps = 1.0e-4
                q[i] += sign * eps
            else:
                eps = 1.0e-3
                qd[i - 3] += sign * eps
            values.append(_rollout(device, scene, options, q0=q, qd0=qd))
        out[i] = (values[0] - values[1]) / (2.0 * eps)
    return out


def _relative(gradient, reference):
    return np.linalg.norm(gradient - reference) / np.linalg.norm(reference)


def test_null_projection_matches_finite_difference(test, device):
    fd = _finite_difference(device, _lopsided_box)

    def error(**kwargs):
        options = steel.DifferentiableOptions(pgs_adjoint="implicit", **kwargs)
        return _relative(_rollout(device, _lopsided_box, options, gradient=True), fd)

    # The unprojected damped solve on this scene (the defect the option removes). Where it shows depends on the
    # device's float32 rank decision: on CPU 6 % at 1e-5 and 19 % at 1e-6; on CUDA (the test GPU) 5.9 % at 1e-5 and
    # 6.6e-4 at 1e-6, where the rank decision already drops the direction.
    test.assertGreater(max(error(implicit_regularization=r) for r in (1.0e-5, 1.0e-6)), 0.03)
    for regularization in (1.0e-5, 1.0e-6):
        test.assertLess(error(implicit_regularization=regularization, implicit_null_projection=True), 5.0e-3)
    # Corrections now converge toward the undamped solve, also from the default damping.
    test.assertLess(error(implicit_regularization=1.0e-2, implicit_refinement=2, implicit_null_projection=True), 2.0e-3)
    test.assertLess(error(implicit_regularization=1.0e-6, implicit_refinement=2, implicit_null_projection=True), 5.0e-3)


def test_null_projection_keeps_full_rank_worlds(test, device):
    """A single sliding contact has a full-rank system: the projection changes nothing."""
    plain = steel.DifferentiableOptions(pgs_adjoint="implicit", implicit_regularization=1.0e-6)
    projected = steel.DifferentiableOptions(
        pgs_adjoint="implicit", implicit_regularization=1.0e-6, implicit_null_projection=True
    )
    a = _rollout(device, _sliding_sphere, plain, gradient=True)
    b = _rollout(device, _sliding_sphere, projected, gradient=True)
    test.assertTrue(np.all(np.isfinite(a)))
    np.testing.assert_array_equal(a, b)


def test_null_projection_keeps_sliding_split(test, device):
    """The redundant corners of a sliding box move it along their null direction: the damped split stays."""
    for regularization in (1.0e-2, 1.0e-4):
        plain = steel.DifferentiableOptions(pgs_adjoint="implicit", implicit_regularization=regularization)
        projected = steel.DifferentiableOptions(
            pgs_adjoint="implicit", implicit_regularization=regularization, implicit_null_projection=True
        )
        a = _rollout(device, _sliding_box, plain, gradient=True)
        b = _rollout(device, _sliding_box, projected, gradient=True)
        test.assertTrue(np.all(np.isfinite(a)))
        np.testing.assert_array_equal(a, b)


def test_null_projection_requires_implicit(test, device):
    for adjoint in ("unrolled", "truncated", "barrier"):
        with test.assertRaises(ValueError):
            steel.DifferentiableOptions(pgs_adjoint=adjoint, implicit_null_projection=True)


class TestSteelDifferentiableNullProjection(unittest.TestCase):
    pass


for _device in get_test_devices():
    for _test in (
        test_null_projection_matches_finite_difference,
        test_null_projection_keeps_full_rank_worlds,
        test_null_projection_keeps_sliding_split,
        test_null_projection_requires_implicit,
    ):
        add_function_test(TestSteelDifferentiableNullProjection, _test.__name__, _test, devices=[_device])


if __name__ == "__main__":
    unittest.main()
