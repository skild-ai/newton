# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Contact-coefficient adjoints of many worlds that share a shape repeat bitwise under ``deterministic=RUN_TO_RUN``.

The backward scatters each contact's friction and restitution row adjoints into its shapes' ``shape_material_mu``
and ``shape_material_restitution`` gradients. Every world's contacts with a shared ground plane add into the same
element, so plain atomics sum them in a different order from run to run on CUDA. With friction patches (the
solver's default ``friction_anchor_beta``), each anchor also reads its body's pose, so the adjoints of the carried
patch displacement and of the anchors' shares add into the pose adjoint of one body from several anchors.
"""

from __future__ import annotations

import unittest
import warnings

import numpy as np
import warp as wp

import newton
from newton._src.solvers.steel import differentiable as steel_differentiable
from newton.solvers import SolverSteel, steel
from newton.tests.unittest_utils import add_function_test, get_test_devices

_R2R = wp.DeterministicMode.RUN_TO_RUN
_WORLDS = 32
_STEPS = 3
_DT = 1.0 / 60.0


def _world() -> newton.ModelBuilder:
    """A planar pusher (two prismatic joints) against a free box with a second box on top (live-rows scene)."""
    b = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, restitution=0.4)
    inertia = wp.mat33(np.eye(3) * 0.01)
    start = wp.transform(wp.vec3(-0.12, 0.0, 0.06), wp.quat_identity())
    lx = b.add_link(mass=1.0, inertia=inertia)
    ly = b.add_link(mass=1.0, inertia=inertia, xform=start)
    b.add_shape_sphere(ly, radius=0.05, cfg=cfg)
    b.add_articulation(
        [
            b.add_joint_prismatic(-1, lx, axis=(1.0, 0.0, 0.0), parent_xform=start),
            b.add_joint_prismatic(lx, ly, axis=(0.0, 1.0, 0.0)),
        ]
    )
    for k in range(2):
        box = b.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0499 + 0.1 * k), wp.quat_identity()), mass=0.5)
        b.add_shape_box(box, hx=0.05, hy=0.05, hz=0.05, cfg=cfg)
    return b


def _build(device):
    top = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    top.replicate(_world(), _WORLDS)
    top.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.5, restitution=0.4))
    model = top.finalize(device=device, requires_grad=True)
    q = model.joint_q.numpy().reshape(_WORLDS, -1)
    q[::3, 11] += 0.6
    model.joint_q.assign(q.reshape(-1))
    # The boxes start falling, so their ground contacts take rebound targets in the first steps.
    qd = model.joint_qd.numpy().reshape(_WORLDS, -1)
    qd[:, 4] = -1.0
    model.joint_qd.assign(qd.reshape(-1))
    return model


def _solver(model, adjoint, *, deterministic=_R2R, deterministic_adjoint=True, anchor_beta=0.0):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SolverSteel(
            model,
            iterations=24,
            friction_anchor_beta=anchor_beta,
            enable_restitution=True,
            deterministic=deterministic,
            differentiable=True,
            differentiable_options=steel.DifferentiableOptions(
                pgs_adjoint=adjoint,
                restitution_gradients=True,
                deterministic_adjoint=deterministic_adjoint,
                checked_parameters=(),
            ),
        )


def _coefficient_gradients(model, adjoint, anchor_beta=0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One taped window; returns the mu, restitution and initial-velocity gradients."""
    device = model.device
    # The model's gradients accumulate over backward passes.
    model.shape_material_mu.grad.zero_()
    model.shape_material_restitution.grad.zero_()
    solver = _solver(model, adjoint, anchor_beta=anchor_beta)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=16 * _WORLDS, deterministic=_R2R)
    contacts = pipeline.contacts()
    states = [model.state(requires_grad=True) for _ in range(_STEPS + 1)]
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    control = model.control()
    rng = np.random.default_rng(3)
    dofs = model.joint_dof_count // _WORLDS
    f = np.zeros((_WORLDS, dofs), np.float32)
    f[:, 0] = 6.0 + rng.normal(scale=0.5, size=_WORLDS)
    f[:, 1] = rng.normal(scale=0.5, size=_WORLDS)
    control.joint_f.assign(f.reshape(-1))
    tape = wp.Tape()
    for k in range(_STEPS):
        pipeline.collide(states[k], contacts)
        with tape:
            solver.step(states[k], states[k + 1], control, contacts, _DT)
    tape.backward(
        grads={
            states[-1].joint_q: wp.array(
                rng.normal(size=model.joint_coord_count).astype(np.float32), dtype=float, device=device
            ),
            states[-1].joint_qd: wp.array(
                rng.normal(size=model.joint_dof_count).astype(np.float32), dtype=float, device=device
            ),
        }
    )
    return (
        model.shape_material_mu.grad.numpy().copy(),
        model.shape_material_restitution.grad.numpy().copy(),
        states[0].joint_qd.grad.numpy().copy(),
    )


def test_coefficient_scatters_take_the_ordered_kernels(test, device):
    """Under RUN_TO_RUN the backward's coefficient scatters launch deterministic copies; otherwise the plain kernels."""
    model = _build(device)
    scatters = (
        steel_differentiable._scatter_contact_row_mu_grad,
        steel_differentiable._scatter_contact_restitution_grad,
        steel_differentiable._patch_history_delta,
        steel_differentiable._patch_share_adjoint,
    )
    step = _solver(model, "unrolled")._differentiable_step
    for kernel in scatters:
        with test.subTest(kernel=kernel.key):
            ordered = step._ordered(kernel)
            test.assertIsNot(ordered, kernel)
            test.assertEqual(ordered.module.options.get("deterministic"), _R2R)
    for kwargs in ({"deterministic": wp.DeterministicMode.NOT_GUARANTEED}, {"deterministic_adjoint": False}):
        step = _solver(model, "unrolled", **kwargs)._differentiable_step
        for kernel in scatters:
            with test.subTest(kernel=kernel.key, **{k: str(v) for k, v in kwargs.items()}):
                test.assertIs(step._ordered(kernel), kernel)


def test_shared_shape_coefficient_gradients_repeat(test, device):
    """Five taped windows of 32 worlds on one ground plane give bitwise the same coefficient gradients.

    On CUDA the plain scatter's atomics into the plane's coefficient changed the mu gradient's last bits between
    runs (unrolled adjoint, 32 and 48 worlds); every other gradient already repeated.
    """
    model = _build(device)
    plane = model.shape_count - 1
    for adjoint in ("unrolled", "implicit"):
        runs = [_coefficient_gradients(model, adjoint) for _ in range(5)]
        mu, restitution, qd = runs[0]
        with test.subTest(adjoint=adjoint):
            for name, value in (("mu", mu), ("restitution", restitution), ("qd", qd)):
                test.assertTrue(np.all(np.isfinite(value)), name)
            # The implicit adjoint's plane mu gradient is zero here (its ground contacts stick); the unrolled one
            # differentiates the executed sweeps.
            test.assertGreater(float(np.abs(mu[plane] if adjoint == "unrolled" else mu).max()), 0.0)
            test.assertGreater(abs(float(restitution[plane])), 0.0)
            for k, (mu_k, restitution_k, qd_k) in enumerate(runs[1:], start=1):
                np.testing.assert_array_equal(mu_k, mu, err_msg=f"mu run {k}")
                np.testing.assert_array_equal(restitution_k, restitution, err_msg=f"restitution run {k}")
                np.testing.assert_array_equal(qd_k, qd, err_msg=f"qd run {k}")


def test_patch_gradients_repeat(test, device):
    """With the default friction patches, five taped windows give bitwise the same state and coefficient gradients.

    On CUDA the plain patch-history kernel's adjoint added into a body's pose adjoint from several anchors in a
    varying order, so every gradient of the 32-world window changed between runs (up to 1e-5 relative).
    """
    model = _build(device)
    for adjoint in ("unrolled", "implicit"):
        runs = [_coefficient_gradients(model, adjoint, anchor_beta=0.2) for _ in range(5)]
        mu, restitution, qd = runs[0]
        with test.subTest(adjoint=adjoint):
            for name, value in (("mu", mu), ("restitution", restitution), ("qd", qd)):
                test.assertTrue(np.all(np.isfinite(value)), name)
            test.assertGreater(float(np.abs(qd).max()), 0.0)
            for k, (mu_k, restitution_k, qd_k) in enumerate(runs[1:], start=1):
                np.testing.assert_array_equal(mu_k, mu, err_msg=f"mu run {k}")
                np.testing.assert_array_equal(restitution_k, restitution, err_msg=f"restitution run {k}")
                np.testing.assert_array_equal(qd_k, qd, err_msg=f"qd run {k}")


class TestSteelDifferentiableCoefficientOrder(unittest.TestCase):
    pass


devices = get_test_devices()
add_function_test(
    TestSteelDifferentiableCoefficientOrder,
    "test_coefficient_scatters_take_the_ordered_kernels",
    test_coefficient_scatters_take_the_ordered_kernels,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableCoefficientOrder,
    "test_shared_shape_coefficient_gradients_repeat",
    test_shared_shape_coefficient_gradients_repeat,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableCoefficientOrder,
    "test_patch_gradients_repeat",
    test_patch_gradients_repeat,
    devices=devices,
)

if __name__ == "__main__":
    unittest.main(verbosity=2)
