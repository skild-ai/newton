# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""``body_com`` gradients of the differentiable Steel step against central finite differences."""

import unittest

import numpy as np
import warp as wp

import newton
from newton.solvers import steel
from newton.tests.unittest_utils import add_function_test, get_test_devices

_DT = 1.0 / 120.0
_UNROLLED = steel.DifferentiableOptions(pgs_adjoint="unrolled", forward="mirrored")
_IMPLICIT = steel.DifferentiableOptions()
# Plain contact rows: no anchors, no gap rows, no restitution.
_CONTACT_OPTIONS = {"friction_anchor_beta": 0.0, "contact_friction_gap_max": None, "enable_restitution": False}


def _build_chain(device):
    """Three revolute links, each with its COM off the joint axis."""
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
                armature=0.05,
                damping=0.3,
            )
        )
        parent = body
    builder.add_articulation(joints)
    return builder.finalize(device=device, requires_grad=True)


def _build_free_body(device):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    body = builder.add_link(mass=2.0, inertia=wp.mat33(np.diag([0.08, 0.12, 0.16])), com=wp.vec3(0.05, -0.02, 0.03))
    builder.add_articulation([builder.add_joint_free(parent=-1, child=body)])
    return builder.finalize(device=device, requires_grad=True)


def _build_sphere(device):
    """Free sphere with its COM off the center, on a plane: one contact with one friction pair."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, restitution=0.0)
    body = builder.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.099), wp.quat_identity()),
        mass=1.0,
        inertia=wp.mat33(np.diag([0.004, 0.005, 0.006])),
        com=wp.vec3(0.02, -0.01, 0.015),
    )
    builder.add_shape_sphere(body, radius=0.1, cfg=cfg)
    builder.add_articulation([builder.add_joint_free(parent=-1, child=body)])
    builder.add_ground_plane(cfg=cfg)
    return builder.finalize(device=device, requires_grad=True)


def _rollout(device, build, solver_options, inputs, steps, weights, *, com=None, tape=None, contacts=False):
    """Run ``steps`` differentiable steps; return the model and the loss ``wq . q + wqd . qd`` of the final state."""
    model = build(device)
    if com is not None:
        model.body_com.assign(com.astype(np.float32))
    solver = newton.solvers.SolverSteel(
        model, differentiable=True, nesterov_momentum=False, velocity_limit_mode="stateless", **solver_options
    )
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=16) if contacts else None
    rigid_contacts = pipeline.contacts() if contacts else None
    states = [model.state(requires_grad=True) for _ in range(steps + 1)]
    states[0].joint_q.assign(inputs["joint_q"])
    states[0].joint_qd.assign(inputs["joint_qd"])
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    control = model.control()
    for key in ("joint_f", "joint_target_q", "joint_target_qd"):
        if key in inputs:
            getattr(control, key).assign(inputs[key])
    for k in range(steps):
        if contacts:
            pipeline.collide(states[k], rigid_contacts)
        if tape is not None:
            with tape:
                solver.step(states[k], states[k + 1], control, rigid_contacts, _DT)
        else:
            solver.step(states[k], states[k + 1], control, rigid_contacts, _DT)
    wq, wqd = weights
    final = states[-1]
    loss = float(wq @ final.joint_q.numpy().astype(np.float64) + wqd @ final.joint_qd.numpy().astype(np.float64))
    return model, final, loss


def _check_body_com_gradient(test, device, build, solver_options, inputs, steps, weights, eps, rtol, contacts=False):
    """Compare the taped directional derivative of the loss in ``body_com`` with a central difference."""
    tape = wp.Tape()
    model, final, _ = _rollout(device, build, solver_options, inputs, steps, weights, tape=tape, contacts=contacts)
    wq, wqd = weights
    tape.backward(
        grads={
            final.joint_q: wp.array(wq.astype(np.float32), dtype=float, device=device),
            final.joint_qd: wp.array(wqd.astype(np.float32), dtype=float, device=device),
        }
    )
    grad = model.body_com.grad.numpy().astype(np.float64)
    base = model.body_com.numpy().astype(np.float64)
    direction = np.random.default_rng(0).normal(size=base.shape)
    direction /= np.linalg.norm(direction)
    analytic = float(np.sum(grad * direction))
    plus = _rollout(
        device, build, solver_options, inputs, steps, weights, com=base + eps * direction, contacts=contacts
    )
    minus = _rollout(
        device, build, solver_options, inputs, steps, weights, com=base - eps * direction, contacts=contacts
    )
    fd = (plus[2] - minus[2]) / (2.0 * eps)
    test.assertGreater(abs(fd), 1.0e-2)
    test.assertLess(abs(analytic - fd), rtol * abs(fd), f"tape {analytic:.6e} vs central difference {fd:.6e}")


def _chain_inputs():
    rng = np.random.default_rng(3)
    return {
        "joint_q": (0.3 * rng.normal(size=3)).astype(np.float32),
        "joint_qd": rng.normal(size=3).astype(np.float32),
        "joint_f": rng.normal(size=3).astype(np.float32),
        "joint_target_q": (0.3 * rng.normal(size=3)).astype(np.float32),
        "joint_target_qd": rng.normal(size=3).astype(np.float32),
    }


def _free_body_inputs():
    q = np.zeros(7)
    q[3:7] = np.array([0.1, 0.2, -0.1, 0.97]) / np.linalg.norm([0.1, 0.2, -0.1, 0.97])
    return {
        "joint_q": q.astype(np.float32),
        "joint_qd": np.array([0.3, -0.2, 0.1, 1.0, -2.0, 0.5], np.float32),
        "joint_f": np.array([1.0, 0.5, -0.3, 0.2, 0.1, -0.1], np.float32),
    }


def _sphere_inputs():
    q = np.array([0.0, 0.0, 0.099, 0.0, 0.0, 0.0, 1.0])
    return {
        "joint_q": q.astype(np.float32),
        "joint_qd": np.array([1.0, 0.3, 0.0, 0.5, -0.2, 0.4], np.float32),
        "joint_f": np.zeros(6, np.float32),
    }


# Measured relative errors: chain 7e-5, chain with 2 substeps 5e-5, free body 4e-6, sphere 1.3e-4 (unrolled) and
# 5e-4 (implicit, the regularization bias). The bounds sit 20 to 60 times above them, far below the errors before the
# COM frames were taped: zero on the chain and the wrong sign on the free body and the sphere.


def test_chain_body_com_gradient_matches_finite_difference(test, device):
    rng = np.random.default_rng(0)
    weights = (rng.normal(size=3), rng.normal(size=3))
    for name, options in (("unrolled", _UNROLLED), ("implicit", _IMPLICIT)):
        with test.subTest(adjoint=name):
            _check_body_com_gradient(
                test,
                device,
                _build_chain,
                {"differentiable_options": options},
                _chain_inputs(),
                4,
                weights,
                1.0e-2,
                3.0e-3,
            )


def test_substep_chain_body_com_gradient_matches_finite_difference(test, device):
    """Two substeps per step: each substep rebuilds the COM frames on the tape."""
    rng = np.random.default_rng(0)
    weights = (rng.normal(size=3), rng.normal(size=3))
    for name, options in (("unrolled", _UNROLLED), ("implicit", _IMPLICIT)):
        with test.subTest(adjoint=name):
            _check_body_com_gradient(
                test,
                device,
                _build_chain,
                {"substeps": 2, "differentiable_options": options},
                _chain_inputs(),
                4,
                weights,
                1.0e-2,
                3.0e-3,
            )


def test_free_body_body_com_gradient_matches_finite_difference(test, device):
    rng = np.random.default_rng(1)
    weights = (rng.normal(size=7), rng.normal(size=6))
    for name, options in (("unrolled", _UNROLLED), ("implicit", _IMPLICIT)):
        with test.subTest(adjoint=name):
            _check_body_com_gradient(
                test,
                device,
                _build_free_body,
                {"differentiable_options": options},
                _free_body_inputs(),
                8,
                weights,
                1.0e-2,
                1.0e-4,
            )


def test_contact_body_com_gradient_matches_finite_difference(test, device):
    """A free sphere slides and spins on a plane; its offset COM moves the contact lever arm."""
    wq = np.zeros(7)
    wq[:2] = [1.0, 0.6]
    wqd = np.array([0.5, -0.3, 0.0, 0.2, -0.1, 0.2])
    for name, options, rtol in (("unrolled", _UNROLLED, 3.0e-3), ("implicit", _IMPLICIT, 1.0e-2)):
        with test.subTest(adjoint=name):
            _check_body_com_gradient(
                test,
                device,
                _build_sphere,
                {"iterations": 50, "differentiable_options": options, **_CONTACT_OPTIONS},
                _sphere_inputs(),
                12,
                (wq, wqd),
                3.0e-3,
                rtol,
                contacts=True,
            )


class TestSteelDifferentiableBodyCom(unittest.TestCase):
    pass


for _test in (
    test_chain_body_com_gradient_matches_finite_difference,
    test_substep_chain_body_com_gradient_matches_finite_difference,
    test_free_body_body_com_gradient_matches_finite_difference,
    test_contact_body_com_gradient_matches_finite_difference,
):
    add_function_test(TestSteelDifferentiableBodyCom, _test.__name__, _test, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main()
