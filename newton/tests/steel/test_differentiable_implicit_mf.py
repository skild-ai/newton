# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the matrix-free, active-set-compacted Steel implicit adjoint (compact LU + GMRES)."""

from __future__ import annotations

import unittest

import newton
import numpy as np
import warp as wp
from newton._src.solvers.steel.differentiable import DifferentiableOptions
from newton.solvers import SolverSteel
from newton.tests.unittest_utils import add_function_test, get_test_devices


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    na, nb = np.linalg.norm(af), np.linalg.norm(bf)
    if na == 0.0 and nb == 0.0:
        return 1.0
    return float(np.dot(af, bf) / max(na * nb, 1e-30))


def test_matrix_free_implicit_gmres_large_active_set(test, device):
    """m_act > 64 (240 active rows) exercises matrix-free preconditioned GMRES and converges to < 1e-5 residual."""
    world = newton.ModelBuilder(up_axis=newton.Axis.Z)
    world.add_ground_plane()
    for k in range(30):
        ox, oy = (k % 6) * 0.5, (k // 6) * 0.5
        b0 = world.add_body(xform=wp.transform((ox, oy, 0.062), wp.quat_identity()), mass=1.0)
        world.add_shape_box(b0, hx=0.06, hy=0.06, hz=0.06, cfg=newton.ModelBuilder.ShapeConfig(mu=0.6))
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.replicate(world, 2)
    model = builder.finalize(device=device, requires_grad=True)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=8192)
    solver = SolverSteel(
        model,
        iterations=40,
        articulation_constraint_max=512,
        deterministic=wp.DeterministicMode.RUN_TO_RUN,
        differentiable=True,
        differentiable_options=DifferentiableOptions(
            pgs_adjoint="implicit",
            forward="production",
            world_diagnostics=True,
            implicit_regularization=1e-4,
        ),
    )
    s0 = model.state(requires_grad=True)
    s1 = model.state(requires_grad=True)
    ctrl = model.control(requires_grad=True)
    rng = np.random.default_rng(7)
    qd = np.zeros(model.joint_dof_count, np.float32)
    for k in range(2 * 30):
        qd[k * 6 + 0] = rng.uniform(-1.0, 1.0)
        qd[k * 6 + 1] = rng.uniform(-0.5, 0.5)
        qd[k * 6 + 2] = -0.3
    s0.joint_qd.assign(qd)
    newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
    contacts = pipeline.contacts()
    for _ in range(3):
        pipeline.collide(s0, contacts)
        solver.step(s0, s1, ctrl, contacts, 1.0 / 120.0)
        s0, s1 = s1, s0

    s2 = model.state(requires_grad=True)
    tape = wp.Tape()
    with tape:
        pipeline.collide(s0, contacts)
        solver.step(s0, s2, ctrl, contacts, 1.0 / 120.0)
    seed = np.arange(1, model.joint_dof_count + 1, dtype=np.float32) / model.joint_dof_count
    s2.joint_qd.grad.assign(seed)
    tape.backward()
    wp.synchronize_device(device)

    sc = solver._differentiable_step._mf_implicit_scratch
    m_act = sc["active_count"].numpy()
    test.assertTrue(np.all(m_act > 64), f"Expected m_act > 64 to exercise GMRES, got {m_act}")
    res_ratio = sc["beta_buf"].numpy() / np.maximum(sc["b_norm_buf"].numpy(), 1e-30)
    test.assertTrue(np.all(res_ratio < 1e-5), f"GMRES residual ratio too high: {res_ratio}")
    grad_qd = s0.joint_qd.grad.numpy()
    test.assertTrue(np.all(np.isfinite(grad_qd)))
    test.assertGreater(float(np.linalg.norm(grad_qd)), 0.1)
    # Confirm zero dense C allocation on the step buffer.
    cb = solver._differentiable_step.buffers(s2).contacts
    test.assertEqual(cb.C.shape, (1, 1, 1))
    test.assertEqual(len(cb.C_chain), 0)


def test_matrix_free_implicit_cuda_graph_capture(test, device):
    """Matrix-free implicit adjoint (both compact LU and GMRES paths) captures cleanly into CUDA graphs."""
    if not wp.get_device(device).is_cuda:
        test.skipTest("CUDA graph capture requires CUDA")
    world = newton.ModelBuilder(up_axis=newton.Axis.Z)
    world.add_ground_plane()
    b0 = world.add_body(xform=wp.transform((0.0, 0.0, 0.062), wp.quat_identity()), mass=1.0)
    world.add_shape_box(b0, hx=0.06, hy=0.06, hz=0.06, cfg=newton.ModelBuilder.ShapeConfig(mu=0.6))
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.replicate(world, 4)
    model = builder.finalize(device=device, requires_grad=True)
    pipeline = newton.CollisionPipeline(model)
    solver = SolverSteel(
        model,
        iterations=16,
        articulation_constraint_max=128,
        differentiable=True,
        differentiable_options=DifferentiableOptions(
            pgs_adjoint="implicit",
            forward="production",
            world_diagnostics=True,
            implicit_regularization=1e-4,
        ),
    )
    s0 = model.state(requires_grad=True)
    s1 = model.state(requires_grad=True)
    ctrl = model.control(requires_grad=True)
    contacts = pipeline.contacts()
    seed = np.ones(model.joint_dof_count, dtype=np.float32)

    tape = wp.Tape()
    with tape:
        pipeline.collide(s0, contacts)
        solver.step(s0, s1, ctrl, contacts, 1.0 / 60.0)
    s1.joint_qd.grad.assign(seed)
    tape.backward()
    eager_grad = s0.joint_qd.grad.numpy().copy()

    tape.zero()
    with wp.ScopedCapture(device=device) as cap_f:
        pipeline.collide(s0, contacts)
        solver.step(s0, s1, ctrl, contacts, 1.0 / 60.0)
    with wp.ScopedCapture(device=device) as cap_b:
        tape.backward()

    tape.zero()
    wp.capture_launch(cap_f.graph)
    s1.joint_qd.grad.assign(seed)
    wp.capture_launch(cap_b.graph)
    wp.synchronize_device(device)
    graph_grad = s0.joint_qd.grad.numpy().copy()
    test.assertGreater(_cosine(eager_grad, graph_grad), 0.999999)


class TestSteelDifferentiableImplicitMF(unittest.TestCase):
    pass


devices = get_test_devices()
add_function_test(
    TestSteelDifferentiableImplicitMF,
    "test_matrix_free_implicit_gmres_large_active_set",
    test_matrix_free_implicit_gmres_large_active_set,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableImplicitMF,
    "test_matrix_free_implicit_cuda_graph_capture",
    test_matrix_free_implicit_cuda_graph_capture,
    devices=devices,
)

if __name__ == "__main__":
    unittest.main(verbosity=2)
