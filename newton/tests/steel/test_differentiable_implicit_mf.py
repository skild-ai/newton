# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the matrix-free, active-set-compacted Steel implicit adjoint (compact LU + GMRES)."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np
import warp as wp

import newton
from newton._src.solvers.steel import differentiable_implicit_mf as imf
from newton._src.solvers.steel.differentiable import (
    DifferentiableDiagnostics,
    DifferentiableOptions,
    DifferentiableStep,
)
from newton._src.solvers.steel.kernels import PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT, PGS_CONSTRAINT_TYPE_MIMIC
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
    """Matrix-free implicit adjoint (including GMRES >64 active rows) captures forward+backward under an active tape."""
    if not wp.get_device(device).is_cuda:
        test.skipTest("CUDA graph capture requires CUDA")
    world = newton.ModelBuilder(up_axis=newton.Axis.Z)
    world.add_ground_plane()
    for k in range(30):
        ox, oy = (k % 6) * 0.5, (k // 6) * 0.5
        b0 = world.add_body(xform=wp.transform((ox, oy, 0.062), wp.quat_identity()), mass=1.0)
        world.add_shape_box(b0, hx=0.06, hy=0.06, hz=0.06, cfg=newton.ModelBuilder.ShapeConfig(mu=0.6))
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.replicate(world, 1)
    model = builder.finalize(device=device, requires_grad=True)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=4096, deterministic=wp.DeterministicMode.RUN_TO_RUN)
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
            implicit_regularization=1e-2,
        ),
    )
    s0 = model.state(requires_grad=True)
    s1 = model.state(requires_grad=True)
    ctrl = model.control(requires_grad=True)
    rng = np.random.default_rng(11)
    qd_warm = np.zeros(model.joint_dof_count, dtype=np.float32)
    for k in range(30):
        qd_warm[k * 6 + 0] = rng.uniform(-1.0, 1.0)
        qd_warm[k * 6 + 1] = rng.uniform(-0.5, 0.5)
        qd_warm[k * 6 + 2] = -0.3
    s0.joint_qd.assign(qd_warm)
    newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
    contacts = pipeline.contacts()
    for _ in range(3):
        pipeline.collide(s0, contacts)
        solver.step(s0, s1, ctrl, contacts, 1.0 / 120.0)
        s0, s1 = s1, s0

    q_base = s0.joint_q.numpy().copy()
    qd_a = s0.joint_qd.numpy().copy()
    qd_b = qd_a.copy()
    qd_b[0::6] = -qd_a[0::6] * 0.7 + 0.35
    qd_b[1::6] = qd_a[1::6] * 0.5 - 0.25
    seed = np.arange(1, model.joint_dof_count + 1, dtype=np.float32) / model.joint_dof_count

    s2 = model.state(requires_grad=True)
    # Warmup allocations and capture forward under an active tape.
    tape = wp.Tape()
    with tape:
        pipeline.collide(s0, contacts)
        solver.step(s0, s2, ctrl, contacts, 1.0 / 120.0)
    s2.joint_qd.grad.assign(seed)
    tape.backward()
    wp.synchronize_device(device)
    warm_grad = s0.joint_qd.grad.numpy().copy()

    diff = solver._differentiable_step
    test.assertTrue(diff._matrix_free_implicit)
    test.assertIsNotNone(diff._mf_implicit_scratch)
    test.assertGreater(int(diff._mf_implicit_scratch["active_count"].numpy()[0]), 64)
    cb = diff.buffers(s2).contacts
    test.assertEqual(cb.C.shape, (1, 1, 1))
    test.assertEqual(len(cb.C_chain), 0)

    tape.reset()
    s0.joint_qd.grad.zero_()
    with wp.ScopedCapture(device=device) as cap_f:
        with tape:
            pipeline.collide(s0, contacts)
            solver.step(s0, s2, ctrl, contacts, 1.0 / 120.0)
    with wp.ScopedCapture(device=device) as cap_b:
        tape.backward()

    # Replay captured forward + backward on changed inputs and compare against eager.
    s0.joint_q.assign(q_base)
    s0.joint_qd.assign(qd_b)
    newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
    tape.zero()
    wp.capture_launch(cap_f.graph)
    s2.joint_qd.grad.assign(seed)
    wp.capture_launch(cap_b.graph)
    wp.synchronize_device(device)
    graph_grad = s0.joint_qd.grad.numpy().copy()

    s0.joint_q.assign(q_base)
    s0.joint_qd.assign(qd_b)
    newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
    s0.joint_qd.grad.zero_()
    eager_tape = wp.Tape()
    with eager_tape:
        pipeline.collide(s0, contacts)
        solver.step(s0, s2, ctrl, contacts, 1.0 / 120.0)
    s2.joint_qd.grad.assign(seed)
    eager_tape.backward()
    wp.synchronize_device(device)
    eager_grad = s0.joint_qd.grad.numpy().copy()

    test.assertGreater(_cosine(eager_grad, graph_grad), 0.999999)
    np.testing.assert_allclose(graph_grad, eager_grad, rtol=1e-3, atol=1e-4)
    test.assertGreater(float(np.linalg.norm(graph_grad - warm_grad)), 1e-2)


def test_matrix_free_gmres_unconverged_poisons_gradients(test, device):
    """Coupled ill-conditioned >COMPACT_MAX-row system that fails GMRES convergence must poison rhs.grad, error, and status."""

    rows = int(imf.COMPACT_MAX) + 16
    rng = np.random.default_rng(0)
    Q, _ = np.linalg.qr(rng.standard_normal((rows, rows)))
    eigs = np.geomspace(1.0, 1.0e8, rows)
    L = (Q * np.sqrt(eigs)).astype(np.float32)

    J = wp.array(L[None, :, :], dtype=wp.float32, device=device, requires_grad=True)
    Y = wp.array(L[None, :, :], dtype=wp.float32, device=device, requires_grad=True)
    rhs = wp.zeros((1, rows), dtype=wp.float32, device=device, requires_grad=True)
    lam = wp.zeros((1, rows), dtype=wp.float32, device=device, requires_grad=True)
    diag = wp.array(np.sum(L * L, axis=1, keepdims=False)[None, :], dtype=wp.float32, device=device, requires_grad=True)
    diag_raw = wp.array(np.sum(L * L, axis=1, keepdims=False)[None, :], dtype=wp.float32, device=device)
    row_w = wp.ones((1, rows), dtype=wp.float32, device=device)
    all_rows = wp.array([rows], dtype=wp.int32, device=device)
    row_type = wp.full((1, rows), int(PGS_CONSTRAINT_TYPE_MIMIC), dtype=wp.int32, device=device)
    zeros_i = wp.zeros((1, rows), dtype=wp.int32, device=device)
    zeros_f = wp.zeros((1, rows), dtype=wp.float32, device=device)
    error = wp.zeros(1, dtype=wp.float32, device=device)
    gmres_residual = wp.zeros(1, dtype=wp.float32, device=device)

    solver_stub = SimpleNamespace(
        model=SimpleNamespace(device=device),
        _world_count=1,
        _size_groups=[rows],
        _n_arts_by_size={rows: 1},
        _group_to_art={rows: wp.array([0], dtype=wp.int32, device=device)},
        _art_to_world=wp.array([0], dtype=wp.int32, device=device),
        _iterations=0,
        _regularization_enabled=False,
        _contact_torsion_enabled=False,
        _friction_patch_ellipsoid=False,
        _friction_anchors_enabled=False,
    )
    diff = object.__new__(DifferentiableStep)
    diff.solver = solver_stub
    diff._mf_implicit_scratch = None
    diff._tiled_sweeps = wp.get_device(device).is_cuda
    diff.implicit_regularization = 0.0
    diff.implicit_slide_tolerance = 1.0e-3
    diff.implicit_refinement = 0
    diff.production_forward = True
    diff.world_diagnostics = True
    diff.implicit_status = wp.zeros(2, dtype=wp.int32, device=device)
    diff.implicit_rank_deficient = wp.zeros(2, dtype=wp.int32, device=device)
    diff.world_groups_by_size = {
        rows: (wp.array([0, 1], dtype=wp.int32, device=device), wp.array([0], dtype=wp.int32, device=device))
    }

    c_stub = SimpleNamespace(
        rows=rows,
        J={rows: J},
        Y={rows: Y},
        impulses=[lam],
        row_type=row_type,
        row_parent=zeros_i,
        row_mu=zeros_f,
        diag=diag,
        diag_raw=diag_raw,
        torsion_group=zeros_i,
        torsion_radius=zeros_f,
        ring=zeros_i,
    )
    b_stub = SimpleNamespace(
        diagnostics=lambda: SimpleNamespace(
            implicit_error=error,
            implicit_gmres_residual=gmres_residual,
            flags=wp.zeros(1, dtype=wp.int32, device=device),
        )
    )

    tape = wp.Tape()
    with tape:
        diff._record_implicit_adjoint(b_stub, c_stub, all_rows, rhs, row_w)
    lam.grad.assign(rng.standard_normal((1, rows)).astype(np.float32))
    tape.backward()
    wp.synchronize_device(device)

    status = diff.implicit_status.numpy()
    test.assertGreater(int(status[1]), 0, f"Expected singular/non-converged status > 0, got {status}")
    test.assertTrue(np.all(np.isnan(rhs.grad.numpy())), "Expected NaN rhs.grad on unconverged GMRES solve")
    test.assertTrue(np.isnan(float(error.numpy()[0])), "Expected NaN implicit_error on unconverged GMRES solve")
    residual = float(gmres_residual.numpy()[0])
    test.assertTrue(
        np.isnan(residual) or residual > float(imf.GMRES_FAIL_TOL),
        f"Expected implicit_gmres_residual above the failure tolerance, got {residual}",
    )


def _gmres_stub_solve(device, condition):
    """Run the matrix-free implicit adjoint of one world with a coupled ``COMPACT_MAX + 16``-row held system.

    Returns the world's ``implicit_gmres_residual``, the implicit status, the solved adjoint ``u`` and the float64
    relative residual of ``C^T u = seed``.
    """
    rows = int(imf.COMPACT_MAX) + 16
    rng = np.random.default_rng(0)
    Q, _ = np.linalg.qr(rng.standard_normal((rows, rows)))
    L = (Q * np.sqrt(np.geomspace(1.0, condition, rows))).astype(np.float32)
    C = L.astype(np.float64) @ L.T.astype(np.float64)
    diag = np.sum(L * L, axis=1)[None]
    lam = wp.zeros((1, rows), dtype=wp.float32, device=device, requires_grad=True)
    rhs = wp.zeros((1, rows), dtype=wp.float32, device=device, requires_grad=True)
    residual = wp.zeros(1, dtype=wp.float32, device=device)
    zeros_i = wp.zeros((1, rows), dtype=wp.int32, device=device)
    zeros_f = wp.zeros((1, rows), dtype=wp.float32, device=device)

    diff = object.__new__(DifferentiableStep)
    diff.solver = SimpleNamespace(
        model=SimpleNamespace(device=device),
        _world_count=1,
        _size_groups=[rows],
        _n_arts_by_size={rows: 1},
        _group_to_art={rows: wp.array([0], dtype=wp.int32, device=device)},
        _art_to_world=wp.array([0], dtype=wp.int32, device=device),
        _iterations=0,
        _regularization_enabled=False,
        _contact_torsion_enabled=False,
        _friction_patch_ellipsoid=False,
        _friction_anchors_enabled=False,
    )
    diff._mf_implicit_scratch = None
    diff._tiled_sweeps = wp.get_device(device).is_cuda
    diff.implicit_regularization = 0.0
    diff.implicit_slide_tolerance = 1.0e-3
    diff.implicit_refinement = 0
    diff.production_forward = True
    diff.world_diagnostics = True
    diff.implicit_status = wp.zeros(2, dtype=wp.int32, device=device)
    diff.implicit_rank_deficient = wp.zeros(2, dtype=wp.int32, device=device)
    diff.world_groups_by_size = {
        rows: (wp.array([0, 1], dtype=wp.int32, device=device), wp.array([0], dtype=wp.int32, device=device))
    }
    c_stub = SimpleNamespace(
        rows=rows,
        J={rows: wp.array(L[None], dtype=wp.float32, device=device, requires_grad=True)},
        Y={rows: wp.array(L[None], dtype=wp.float32, device=device, requires_grad=True)},
        impulses=[lam],
        row_type=wp.full((1, rows), int(PGS_CONSTRAINT_TYPE_MIMIC), dtype=wp.int32, device=device),
        row_parent=zeros_i,
        row_mu=zeros_f,
        diag=wp.array(diag, dtype=wp.float32, device=device, requires_grad=True),
        diag_raw=wp.array(diag, dtype=wp.float32, device=device),
        torsion_group=zeros_i,
        torsion_radius=zeros_f,
        ring=zeros_i,
    )
    b_stub = SimpleNamespace(
        diagnostics=lambda: SimpleNamespace(
            implicit_error=wp.zeros(1, dtype=wp.float32, device=device),
            implicit_gmres_residual=residual,
            flags=wp.zeros(1, dtype=wp.int32, device=device),
        )
    )
    tape = wp.Tape()
    with tape:
        diff._record_implicit_adjoint(
            b_stub,
            c_stub,
            wp.array([rows], dtype=wp.int32, device=device),
            rhs,
            wp.ones((1, rows), dtype=wp.float32, device=device),
        )
    seed = rng.standard_normal((1, rows)).astype(np.float32)
    lam.grad.assign(seed)
    tape.backward()
    u = -rhs.grad.numpy()[0].astype(np.float64)
    true_residual = np.linalg.norm(C.T @ u - seed[0]) / np.linalg.norm(seed[0])
    return float(residual.numpy()[0]), diff.implicit_status.numpy().tolist(), u, float(true_residual)


def test_matrix_free_gmres_residual_diagnostic(test, device):
    """``implicit_gmres_residual`` reports the GMRES residual the adjoint accepts, which no output showed before.

    GMRES stops at a relative residual of 1e-6 and fails a world only above 1e-3. On a held system of condition
    number 1e3 it ends at 4e-4 with no flag; the adjoint's relative error was 8e-4.
    """
    residual, status, u, true_residual = _gmres_stub_solve(device, 10.0)
    test.assertEqual(status, [0, 0])
    test.assertGreater(residual, 0.0)
    test.assertLess(residual, 1.0e-5)
    residual, status, u, true_residual = _gmres_stub_solve(device, 1.0e3)
    test.assertEqual(status, [0, 0])
    test.assertTrue(np.all(np.isfinite(u)))
    test.assertGreater(residual, float(imf.GMRES_TOL))
    test.assertLess(residual, float(imf.GMRES_FAIL_TOL))
    # The reported residual is that of the returned adjoint.
    test.assertAlmostEqual(residual, true_residual, delta=0.05 * true_residual)
    residual, status, u, _ = _gmres_stub_solve(device, 1.0e6)
    test.assertEqual(status, [0, 1])
    test.assertTrue(np.all(np.isnan(u)))
    test.assertGreater(residual, float(imf.GMRES_FAIL_TOL))

    # A world solved directly reports zero.
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.add_ground_plane()
    body = builder.add_body(xform=wp.transform((0.0, 0.0, 0.0495), wp.quat_identity()), mass=1.0)
    builder.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05, cfg=newton.ModelBuilder.ShapeConfig(mu=0.6))
    model = builder.finalize(device=device, requires_grad=True)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64)
    solver = SolverSteel(
        model, differentiable=True, differentiable_options=DifferentiableOptions(world_diagnostics=True)
    )
    s0, s1 = model.state(requires_grad=True), model.state(requires_grad=True)
    s0.joint_qd.assign(np.array([0.3, 0.0, -0.2, 0.0, 0.0, 1.0], dtype=np.float32))
    newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
    contacts = pipeline.contacts()
    pipeline.collide(s0, contacts)
    tape = wp.Tape()
    with tape:
        solver.step(s0, s1, model.control(), contacts, 1.0 / 120.0)
    tape.backward(grads={s1.joint_qd: wp.ones_like(s1.joint_qd)})
    test.assertEqual(float(solver.differentiable_diagnostics(s1).implicit_gmres_residual.numpy()[0]), 0.0)


def _gmres_tower_backward(device, restarts: int):
    """One taped step of a 14-box tower (one 162-row island per world) with ``restarts`` GMRES restarts."""
    world = newton.ModelBuilder(up_axis=newton.Axis.Z)
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.6)
    world.add_ground_plane(cfg=cfg)
    for i in range(14):
        body = world.add_body(xform=wp.transform((0.0, 0.0, 0.0495 + i * 0.0995), wp.quat_identity()), mass=1.0)
        world.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05, cfg=cfg)
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.replicate(world, 2)
    model = builder.finalize(device=device, requires_grad=True)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=2048)
    solver = SolverSteel(
        model,
        iterations=64,
        articulation_constraint_max=512,
        nesterov_momentum=False,
        contact_warmstart=False,
        friction_anchor_beta=0.0,
        differentiable=True,
        differentiable_options=DifferentiableOptions(
            pgs_adjoint="implicit", forward="production", world_diagnostics=True, checked_parameters=()
        ),
    )
    s_init, s_tmp = model.state(), model.state()
    qd = np.zeros(model.joint_dof_count, np.float32)
    qd[0::6] = 0.3
    s_init.joint_qd.assign(qd)
    newton.eval_fk(model, s_init.joint_q, s_init.joint_qd, s_init)
    contacts = pipeline.contacts()
    control = model.control(requires_grad=True)
    for _ in range(3):
        pipeline.collide(s_init, contacts)
        solver.step(s_init, s_tmp, control, contacts, 1.0 / 120.0)
        for name in ("joint_q", "joint_qd", "body_q", "body_qd"):
            wp.copy(getattr(s_init, name), getattr(s_tmp, name))
    s0, s1 = model.state(requires_grad=True), model.state(requires_grad=True)
    for name in ("joint_q", "joint_qd", "body_q", "body_qd"):
        wp.copy(getattr(s0, name), getattr(s_init, name))
    pipeline.collide(s0, contacts)
    tape = wp.Tape()
    with tape:
        solver.step(s0, s1, control, contacts, 1.0 / 120.0)
    seed = np.random.default_rng(5).normal(size=model.joint_dof_count).astype(np.float32)
    saved = imf.GMRES_RESTARTS
    imf.GMRES_RESTARTS = restarts
    try:
        tape.backward(grads={s1.joint_qd: wp.array(seed, device=device)})
    finally:
        imf.GMRES_RESTARTS = saved
    scratch = solver._differentiable_step._mf_implicit_scratch
    d = solver.differentiable_diagnostics(s1)
    return (
        s0.joint_qd.grad.numpy().copy(),
        d.implicit_gmres_residual.numpy().copy(),
        scratch["active_count"].numpy().copy(),
        solver._differentiable_step.implicit_status.numpy().copy(),
    )


def test_gmres_tower_residual_floor_is_the_error_estimate(test, device):
    """On a 162-row island the reported GMRES residual stays above 1e-6, but the gradient's own solve converged.

    ``implicit_gmres_residual`` is the largest residual of the step's solves. The gradient's solve reaches 3e-7 and
    7e-7 (eager, CPU): with twice the restarts its result is bitwise the same. The error estimate's correction
    solve, run only with ``world_diagnostics``, ends at 1.2e-5 and 5.9e-6 and does not go lower with 2x or 4x the
    restarts, nor with a Krylov space larger than the island: a float32 limit of that solve, not an early stop.
    """
    if wp.get_device(device).is_cuda:
        test.skipTest("the measured residuals are the CPU's; CUDA sums in another order")
    g4, r4, active, status = _gmres_tower_backward(device, int(imf.GMRES_RESTARTS))
    test.assertTrue(np.all(active > int(imf.COMPACT_MAX)), f"active rows {active}")
    test.assertEqual(status.tolist()[:2], [0, 0])
    test.assertTrue(np.all(np.isfinite(g4)))
    test.assertGreater(float(r4.max()), float(imf.GMRES_TOL))
    test.assertLess(float(r4.max()), 1.0e-4)
    g8, r8, _, _ = _gmres_tower_backward(device, 2 * int(imf.GMRES_RESTARTS))
    np.testing.assert_array_equal(g8, g4)
    # More restarts leave the error estimate's residual in the same band: it does not converge further.
    test.assertGreater(float(r8.max()), float(imf.GMRES_TOL))


def test_matrix_free_three_size_groups_production(test, device):
    """Three distinct articulation size groups with world_diagnostics=True must not read a dummy C."""
    world = newton.ModelBuilder(up_axis=newton.Axis.Z)
    world.add_ground_plane()
    # Group 1: 6-DOF free rigid box
    b0 = world.add_body(xform=wp.transform((0.0, 0.0, 0.062), wp.quat_identity()), mass=1.0)
    world.add_shape_box(b0, hx=0.05, hy=0.05, hz=0.05, cfg=newton.ModelBuilder.ShapeConfig(mu=0.6))
    # Group 2: 7-DOF 2-link articulation
    l1a = world.add_link(mass=1.0)
    world.add_shape_box(l1a, hx=0.05, hy=0.05, hz=0.05)
    l1b = world.add_link(mass=0.8)
    world.add_shape_box(l1b, hx=0.04, hy=0.04, hz=0.04)
    j1a = world.add_joint_free(l1a, parent_xform=wp.transform((0.4, 0.0, 0.12), wp.quat_identity()))
    j1b = world.add_joint_revolute(
        parent=l1a,
        child=l1b,
        axis=(0.0, 1.0, 0.0),
        parent_xform=wp.transform((0.0, 0.0, -0.05), wp.quat_identity()),
        child_xform=wp.transform((0.0, 0.0, 0.05), wp.quat_identity()),
    )
    world.add_articulation([j1a, j1b])
    # Group 3: 8-DOF 3-link articulation
    l2a = world.add_link(mass=1.0)
    world.add_shape_box(l2a, hx=0.05, hy=0.05, hz=0.05)
    l2b = world.add_link(mass=0.8)
    world.add_shape_box(l2b, hx=0.04, hy=0.04, hz=0.04)
    l2c = world.add_link(mass=0.6)
    world.add_shape_box(l2c, hx=0.04, hy=0.04, hz=0.04)
    j2a = world.add_joint_free(l2a, parent_xform=wp.transform((0.8, 0.0, 0.18), wp.quat_identity()))
    j2b = world.add_joint_revolute(
        parent=l2a,
        child=l2b,
        axis=(0.0, 1.0, 0.0),
        parent_xform=wp.transform((0.0, 0.0, -0.05), wp.quat_identity()),
        child_xform=wp.transform((0.0, 0.0, 0.05), wp.quat_identity()),
    )
    j2c = world.add_joint_revolute(
        parent=l2b,
        child=l2c,
        axis=(0.0, 1.0, 0.0),
        parent_xform=wp.transform((0.0, 0.0, -0.05), wp.quat_identity()),
        child_xform=wp.transform((0.0, 0.0, 0.05), wp.quat_identity()),
    )
    world.add_articulation([j2a, j2b, j2c])

    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.replicate(world, 2)
    model = builder.finalize(device=device, requires_grad=True)
    pipeline = newton.CollisionPipeline(model)
    solver = SolverSteel(
        model,
        iterations=16,
        differentiable=True,
        differentiable_options=DifferentiableOptions(
            pgs_adjoint="implicit",
            forward="production",
            world_diagnostics=True,
            implicit_regularization=1e-4,
        ),
    )
    test.assertGreaterEqual(len(solver._size_groups), 3)
    test.assertFalse(solver._differentiable_step._skip_dense_C)

    s0 = model.state(requires_grad=True)
    s1 = model.state(requires_grad=True)
    ctrl = model.control(requires_grad=True)
    newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
    contacts = pipeline.contacts()
    tape = wp.Tape()
    with tape:
        pipeline.collide(s0, contacts)
        solver.step(s0, s1, ctrl, contacts, 1.0 / 60.0)
    s1.joint_qd.grad.fill_(1.0)
    tape.backward()
    wp.synchronize_device(device)
    test.assertTrue(np.all(np.isfinite(s0.joint_qd.grad.numpy())))


def test_matrix_free_vlim_65_rows_no_truncation(test, device):
    """Mobile velocity-limit rows above COMPACT_MAX must all be collected and reconstructed without truncation."""

    n = int(imf.COMPACT_MAX) + 1
    row_count = wp.array([n], dtype=wp.int32, device=device)
    row_type = wp.full((1, n), int(PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT), dtype=wp.int32, device=device)
    diag_raw = wp.full((1, n), 2.0, dtype=wp.float32, device=device)
    active_rows = wp.zeros((1, n), dtype=wp.int32, device=device)
    active_count = wp.zeros(1, dtype=wp.int32, device=device)
    unsupported = wp.zeros(1, dtype=wp.int32, device=device)

    wp.launch(
        imf.mf_collect_vlim_rows,
        dim=1,
        inputs=[row_count, row_type, diag_raw],
        outputs=[active_rows, active_count, unsupported],
        device=device,
    )
    test.assertEqual(int(active_count.numpy()[0]), n)

    # Diagonal system C_ll = 2 I, change = 4.0 -> exact impulses = 2.0 on all 65 rows.
    J = wp.zeros((n, n, 1), dtype=wp.float32, device=device)
    Y = wp.zeros((n, n, 1), dtype=wp.float32, device=device)
    j_np = np.zeros((n, n, 1), dtype=np.float32)
    y_np = np.zeros((n, n, 1), dtype=np.float32)
    for i in range(n):
        j_np[i, i, 0] = 1.0
        y_np[i, i, 0] = 2.0
    J.assign(j_np)
    Y.assign(y_np)
    wg_start = wp.array([0, n], dtype=wp.int32, device=device)
    wg_groups = wp.array(np.arange(n, dtype=np.int32), dtype=wp.int32, device=device)
    dv = wp.zeros((n, 1), dtype=wp.float32, device=device)
    change = wp.full((1, n), 4.0, dtype=wp.float32, device=device)
    impulses = wp.zeros((1, n), dtype=wp.float32, device=device)

    wp.launch(
        imf.mf_solve_vlim_large,
        dim=1,
        inputs=[
            active_count,
            active_rows,
            diag_raw,
            change,
            J,
            Y,
            wg_start,
            wg_groups,
            1,
            dv,
            J,
            Y,
            wg_start,
            wg_groups,
            0,
            dv,
        ],
        outputs=[impulses],
        device=device,
    )
    np.testing.assert_allclose(impulses.numpy()[0], np.full(n, 2.0, dtype=np.float32), atol=1e-5)


def test_matrix_free_gmres_refinement_and_error(test, device):
    """m_act > 64 with implicit_refinement=1 and world_diagnostics=True computes finite positive implicit_error."""
    world = newton.ModelBuilder(up_axis=newton.Axis.Z)
    world.add_ground_plane()
    for k in range(30):
        ox, oy = (k % 6) * 0.5, (k // 6) * 0.5
        b0 = world.add_body(xform=wp.transform((ox, oy, 0.062), wp.quat_identity()), mass=1.0)
        world.add_shape_box(b0, hx=0.06, hy=0.06, hz=0.06, cfg=newton.ModelBuilder.ShapeConfig(mu=0.6))
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.replicate(world, 1)
    model = builder.finalize(device=device, requires_grad=True)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=4096, deterministic=wp.DeterministicMode.RUN_TO_RUN)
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
            implicit_regularization=1e-2,
            implicit_refinement=1,
        ),
    )
    s0 = model.state(requires_grad=True)
    s1 = model.state(requires_grad=True)
    ctrl = model.control(requires_grad=True)
    rng = np.random.default_rng(7)
    qd = np.zeros(model.joint_dof_count, np.float32)
    for k in range(30):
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
    s2.joint_qd.grad.assign(np.arange(1, model.joint_dof_count + 1, dtype=np.float32) / model.joint_dof_count)
    tape.backward()
    wp.synchronize_device(device)

    err = float(solver.differentiable_diagnostics(s2).implicit_error.numpy()[0])
    diff = solver._differentiable_step
    test.assertTrue(diff._matrix_free_implicit)
    test.assertIsNotNone(diff._mf_implicit_scratch)
    test.assertGreater(int(diff._mf_implicit_scratch["active_count"].numpy()[0]), 64)
    test.assertEqual(diff.buffers(s2).contacts.C.shape, (1, 1, 1))
    test.assertTrue(np.isfinite(err) and err > 0.0, f"Expected finite positive implicit_error, got {err}")
    test.assertTrue(np.all(np.isfinite(s0.joint_qd.grad.numpy())))


def test_matrix_free_gmres_unconverged_correction_poisons_gradients(test, device):
    """Non-converged GMRES correction solve flags the world unconverged and poisons gradients and error."""

    n = int(imf.COMPACT_MAX) + 16
    eps = 1e-6
    rng = np.random.default_rng(7)
    q_mat, _ = np.linalg.qr(rng.normal(size=(n, n)))
    L = (q_mat @ np.diag(np.sqrt(np.geomspace(1e-6, 1.0, n)))).astype(np.float32)
    C = L @ L.T

    def _arr(x, dtype=wp.float32, grad=False):
        return wp.array(np.asarray(x), dtype=dtype, device=device, requires_grad=grad)

    def _zeros(shape, dtype=wp.float32, grad=False):
        return wp.zeros(shape, dtype=dtype, device=device, requires_grad=grad)

    step = DifferentiableStep.__new__(DifferentiableStep)
    step.solver = SimpleNamespace(
        model=SimpleNamespace(device=device, joint_dof_count=n),
        _world_count=1,
        _size_groups=[n],
        _n_arts_by_size={n: 1},
        _group_to_art={n: _arr([0], wp.int32)},
        _art_to_world=_arr([0], wp.int32),
        _articulation_dof_start=_arr([0], wp.int32),
        _iterations=1,
        _regularization_enabled=False,
        _contact_torsion_enabled=False,
        _friction_patch_ellipsoid=False,
        _friction_anchors_enabled=False,
    )
    step.world_groups_by_size = {n: (_arr([0, 1], wp.int32), _arr([0], wp.int32))}
    step._mf_implicit_scratch = None
    step.implicit_regularization = eps
    step.implicit_slide_tolerance = 1e-3
    step.implicit_refinement = 0
    step.world_diagnostics = True
    step.production_forward = True
    step._tiled_sweeps = False
    step.implicit_status = _zeros(2, wp.int32)
    step.implicit_rank_deficient = _zeros(2, wp.int32)

    lam = _arr(np.ones((1, n), dtype=np.float32), grad=True)
    c = SimpleNamespace(
        rows=n,
        J={n: _arr(L[None], grad=True)},
        Y={n: _arr(L[None], grad=True)},
        diag=_arr(np.diag(C)[None], grad=True),
        diag_raw=_arr(np.diag(C)[None]),
        impulses=[None, lam],
        row_type=_arr(np.full((1, n), PGS_CONSTRAINT_TYPE_MIMIC, dtype=np.int32), wp.int32),
        row_parent=_zeros((1, n), wp.int32),
        row_mu=_zeros((1, n)),
        torsion_group=_zeros((1, n), wp.int32),
        torsion_radius=_zeros((1, n)),
        ring=_zeros((1, n), wp.int32),
        v_out=_zeros(n, grad=True),
    )
    rhs = _arr(-(C @ np.ones(n, dtype=np.float32))[None], grad=True)
    count = _arr([n], wp.int32)
    row_w = _zeros((1, n))
    error = _zeros(1)
    buf = SimpleNamespace(
        diagnostics=lambda: SimpleNamespace(
            implicit_error=error,
            implicit_force_error=_zeros(1),
            implicit_gmres_residual=_zeros(1),
            flags=wp.zeros(1, dtype=wp.int32, device=device),
        ),
        L={n: _arr(np.eye(n, dtype=np.float32)[None])},
    )

    tape = wp.Tape()
    with tape:
        step._record_implicit_adjoint(buf, c, count, rhs, row_w)
    seed = ((C + eps * np.diag(np.diag(C))) @ rng.normal(size=n)).astype(np.float32)
    lam.grad.assign(seed[None])
    tape.backward()
    wp.synchronize_device(device)

    status = step.implicit_status.numpy()
    test.assertIsNotNone(step._mf_implicit_scratch)
    test.assertGreater(int(step._mf_implicit_scratch["active_count"].numpy()[0]), 64)
    test.assertEqual(int(status[0]), 0)
    test.assertGreater(int(status[1]), 0, f"Expected unconverged correction status > 0, got {status}")
    test.assertTrue(np.isnan(error.numpy()[0]), f"Expected NaN implicit_error, got {error.numpy()[0]}")
    test.assertTrue(np.all(np.isnan(rhs.grad.numpy())), "Expected NaN-poisoned rhs.grad on unconverged correction")


def test_matrix_free_non_contact_rows_sized_and_skipped(test, device):
    """Free-space steps skip _solve_dense_rows when no non-contact rows exist, and size by non-contact bound when limits are on."""
    world = newton.ModelBuilder(up_axis=newton.Axis.Z)
    l0 = world.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.01))
    l1 = world.add_link(mass=0.8, inertia=wp.mat33(np.eye(3) * 0.008))
    j0 = world.add_joint_free(l0, parent_xform=wp.transform((0.0, 0.0, 1.0), wp.quat_identity()))
    j1 = world.add_joint_revolute(
        parent=l0,
        child=l1,
        axis=(0.0, 1.0, 0.0),
        parent_xform=wp.transform((0.0, 0.0, -0.1), wp.quat_identity()),
        child_xform=wp.transform((0.0, 0.0, 0.1), wp.quat_identity()),
        limit_lower=-0.5,
        limit_upper=0.5,
    )
    world.add_articulation([j0, j1])
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.replicate(world, 2)
    model = builder.finalize(device=device, requires_grad=True)

    # limits=False, contacts=None: no non-contact rows possible -> _solve_dense_rows skipped.
    solver_free = SolverSteel(
        model,
        iterations=8,
        articulation_constraint_max=384,
        enable_joint_limits=False,
        differentiable=True,
        differentiable_options=DifferentiableOptions(pgs_adjoint="implicit", forward="production"),
    )
    s0, s1 = model.state(requires_grad=True), model.state(requires_grad=True)
    ctrl = model.control(requires_grad=True)
    newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
    tape = wp.Tape()
    with tape:
        solver_free.step(s0, s1, ctrl, None, 1.0 / 60.0)
    test.assertIsNone(s1._steel_differentiable_buffers.contacts)
    s1.joint_qd.grad.fill_(1.0)
    tape.backward()
    wp.synchronize_device(device)
    test.assertTrue(np.all(np.isfinite(s0.joint_qd.grad.numpy())))

    # limits=True, contacts=None: row buffers sized to finite limit rows (2), not 384.
    solver_lim = SolverSteel(
        model,
        iterations=8,
        articulation_constraint_max=384,
        enable_joint_limits=True,
        differentiable=True,
        differentiable_options=DifferentiableOptions(pgs_adjoint="implicit", forward="production"),
    )
    s0, s1 = model.state(requires_grad=True), model.state(requires_grad=True)
    ctrl = model.control(requires_grad=True)
    newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
    tape = wp.Tape()
    with tape:
        solver_lim.step(s0, s1, ctrl, None, 1.0 / 60.0)
    c = s1._steel_differentiable_buffers.contacts
    test.assertIsNotNone(c)
    test.assertEqual(c.rows, 2)
    s1.joint_qd.grad.fill_(1.0)
    tape.backward()
    wp.synchronize_device(device)
    test.assertTrue(np.all(np.isfinite(s0.joint_qd.grad.numpy())))


def test_matrix_free_shared_row_grad_pool_multistep_replay(test, device):
    """Multi-step contact rollout shares row-grad pool and Y across steps and replays identically."""
    world = newton.ModelBuilder(up_axis=newton.Axis.Z)
    world.add_ground_plane()
    b0 = world.add_body(xform=wp.transform((0.0, 0.0, 0.08), wp.quat_identity()), mass=1.0)
    world.add_shape_box(b0, hx=0.05, hy=0.05, hz=0.05, cfg=newton.ModelBuilder.ShapeConfig(mu=0.6))
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.replicate(world, 2)
    model = builder.finalize(device=device, requires_grad=True)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=256, deterministic=wp.DeterministicMode.RUN_TO_RUN)

    solver_prod = SolverSteel(
        model,
        iterations=24,
        articulation_constraint_max=64,
        nesterov_momentum=False,
        contact_warmstart=False,
        friction_anchor_beta=0.0,
        deterministic=wp.DeterministicMode.RUN_TO_RUN,
        differentiable=True,
        differentiable_options=DifferentiableOptions(
            pgs_adjoint="implicit", forward="production", implicit_regularization=1e-2
        ),
    )
    solver_ref = SolverSteel(
        model,
        iterations=24,
        articulation_constraint_max=64,
        nesterov_momentum=False,
        contact_warmstart=False,
        friction_anchor_beta=0.0,
        deterministic=wp.DeterministicMode.RUN_TO_RUN,
        differentiable=True,
        differentiable_options=DifferentiableOptions(
            pgs_adjoint="implicit", forward="mirrored", implicit_regularization=1e-2
        ),
    )

    def _run_rollout(solver):
        states = [model.state(requires_grad=True) for _ in range(4)]
        ctrl = model.control(requires_grad=True)
        qd0 = np.array([0.4, -0.2, -1.5, 0.1, 0.0, 0.0, -0.3, 0.5, -1.2, 0.0, 0.2, 0.0], dtype=np.float32)
        grads = []
        for _replay in range(2):
            for st in states:
                st.joint_q.grad.zero_()
                st.joint_qd.grad.zero_()
            states[0].joint_q.assign(model.joint_q)
            states[0].joint_qd.assign(qd0)
            newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
            contacts = pipeline.contacts()
            tape = wp.Tape()
            with tape:
                for k in range(3):
                    pipeline.collide(states[k], contacts)
                    solver.step(states[k], states[k + 1], ctrl, contacts, 1.0 / 60.0)
            states[-1].joint_qd.grad.assign(np.arange(1, 13, dtype=np.float32) / 12.0)
            tape.backward()
            wp.synchronize_device(device)
            grads.append(states[0].joint_qd.grad.numpy().copy())
        return states, grads

    states_prod, grads_prod = _run_rollout(solver_prod)
    _, grads_ref = _run_rollout(solver_ref)

    # All 3 steps share the same row-grad pool and Y dict.
    c1 = states_prod[1]._steel_differentiable_buffers.contacts
    c2 = states_prod[2]._steel_differentiable_buffers.contacts
    c3 = states_prod[3]._steel_differentiable_buffers.contacts
    test.assertIsNotNone(c1.shared_row_grad_pool)
    test.assertIs(c1.shared_row_grad_pool, c2.shared_row_grad_pool)
    test.assertIs(c2.shared_row_grad_pool, c3.shared_row_grad_pool)
    test.assertIs(c1.Y[6], c2.Y[6])
    test.assertIs(c2.Y[6], c3.Y[6])

    # Replay 1 and replay 2 are identical, and match mirrored implicit reference in both direction and norm.
    np.testing.assert_allclose(grads_prod[0], grads_prod[1], rtol=0.0, atol=1.0e-6)
    cos = float(np.dot(grads_prod[0], grads_ref[0]) / (np.linalg.norm(grads_prod[0]) * np.linalg.norm(grads_ref[0])))
    test.assertGreater(cos, 0.9999)
    np.testing.assert_allclose(grads_prod[0], grads_ref[0], rtol=1.0e-3, atol=1.0e-4)


def test_matrix_free_runtime_joint_limit_edits(test, device):
    """In-place joint-limit edits (unlimited->finite, added sides, and CUDA graph replay) match fresh solver grads."""
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    l0 = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.01))
    l1 = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.01))
    j0 = builder.add_joint_prismatic(parent=-1, child=l0, axis=(1.0, 0.0, 0.0), limit_lower=-1.0e20, limit_upper=1.0e20)
    j1 = builder.add_joint_prismatic(parent=l0, child=l1, axis=(0.0, 1.0, 0.0), limit_lower=-0.1, limit_upper=1.0e20)
    builder.add_articulation([j0, j1])
    model = builder.finalize(device=device, requires_grad=True)

    opts = DifferentiableOptions(pgs_adjoint="implicit", forward="production", world_diagnostics=True)
    solver_before = SolverSteel(
        model, iterations=16, enable_joint_limits=True, differentiable=True, differentiable_options=opts
    )

    # 1. Unlimited -> finite and 1-sided -> 2-sided without recreating solver (with and without notify).
    model.joint_limit_lower.assign(np.array([-0.1, -0.1], dtype=np.float32))
    model.joint_limit_upper.assign(np.array([0.1, 0.1], dtype=np.float32))

    solver_after = SolverSteel(
        model, iterations=16, enable_joint_limits=True, differentiable=True, differentiable_options=opts
    )

    def _run_step(solver):
        s0, s1 = model.state(requires_grad=True), model.state(requires_grad=True)
        ctrl = model.control(requires_grad=True)
        s0.joint_q.assign(np.array([0.2, 0.2], dtype=np.float32))
        s0.joint_qd.assign(np.array([1.0, 1.0], dtype=np.float32))
        newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
        tape = wp.Tape()
        with tape:
            solver.step(s0, s1, ctrl, None, 0.01)
        s1.joint_qd.grad.fill_(1.0)
        tape.backward()
        wp.synchronize_device(device)
        return (
            s1.joint_qd.numpy().copy(),
            s0.joint_qd.grad.numpy().copy(),
            solver.differentiable_diagnostics(s1).flags.numpy().copy(),
        )

    qd_b, g_b, f_b = _run_step(solver_before)
    qd_a, g_a, f_a = _run_step(solver_after)
    test.assertTrue(solver_before._differentiable_step._matrix_free_implicit)
    test.assertIsNotNone(solver_before._differentiable_step._mf_implicit_scratch)
    test.assertLess(
        solver_before._differentiable_step._mf_implicit_scratch["rows"], solver_before.articulation_constraint_max
    )
    np.testing.assert_allclose(qd_b, qd_a, rtol=0.0, atol=1.0e-6)
    np.testing.assert_allclose(g_b, g_a, rtol=1.0e-5, atol=1.0e-5)
    np.testing.assert_array_equal(f_b, f_a)
    test.assertLess(float(g_b[0]), 0.1)

    # 2. CUDA graph replay after in-place limit edit (unlimited -> finite inside replayed graph).
    if wp.get_device(device).is_cuda:
        model.joint_limit_lower.assign(np.array([-1.0e20, -1.0e20], dtype=np.float32))
        model.joint_limit_upper.assign(np.array([1.0e20, 1.0e20], dtype=np.float32))
        solver_g = SolverSteel(
            model, iterations=16, enable_joint_limits=True, differentiable=True, differentiable_options=opts
        )
        s0, s1 = model.state(requires_grad=True), model.state(requires_grad=True)
        ctrl = model.control(requires_grad=True)
        s0.joint_q.assign(np.array([0.2, 0.2], dtype=np.float32))
        s0.joint_qd.assign(np.array([1.0, 1.0], dtype=np.float32))
        newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
        tape = wp.Tape()
        # Warmup + capture while limits are unlimited.
        with tape:
            solver_g.step(s0, s1, ctrl, None, 0.01)
        s1.joint_qd.grad.fill_(1.0)
        tape.backward()
        tape.reset()
        s0.joint_qd.grad.zero_()
        with wp.ScopedCapture(device=device) as cap_fwd:
            with tape:
                solver_g.step(s0, s1, ctrl, None, 0.01)
        with wp.ScopedCapture(device=device) as cap_bwd:
            s0.joint_qd.grad.zero_()
            s1.joint_qd.grad.fill_(1.0)
            tape.backward()
        # Edit limits in place and replay captured graphs.
        model.joint_limit_lower.assign(np.array([-0.1, -0.1], dtype=np.float32))
        model.joint_limit_upper.assign(np.array([0.1, 0.1], dtype=np.float32))
        wp.capture_launch(cap_fwd.graph)
        wp.capture_launch(cap_bwd.graph)
        wp.synchronize_device(device)
        test.assertTrue(solver_g._differentiable_step._matrix_free_implicit)
        test.assertIsNotNone(solver_g._differentiable_step._mf_implicit_scratch)
        np.testing.assert_allclose(s0.joint_qd.grad.numpy(), g_a, rtol=1.0e-5, atol=1.0e-5)


def test_matrix_free_qr_redundant_rows_min_norm_no_damping(test, device):
    """Rank-deficient m_act <= 64 system at implicit_regularization=0.0 returns exact min-norm solution and reports rank deficiency."""

    n, rank_true = 16, 6
    rng = np.random.default_rng(11)
    # Construct rank-6 matrix L (16 x 6) -> pad to 16 x 16 so C = L L^T has exact rank 6.
    base = rng.normal(size=(n, rank_true)).astype(np.float32)
    # Include exact duplicate rows as well as linear combinations.
    base[rank_true] = base[0]
    base[rank_true + 1] = 0.5 * base[1] - 0.3 * base[2]
    L = np.zeros((n, n), dtype=np.float32)
    L[:, :rank_true] = base
    C = L @ L.T

    def _arr(x, dtype=wp.float32, grad=False):
        return wp.array(np.asarray(x), dtype=dtype, device=device, requires_grad=grad)

    def _zeros(shape, dtype=wp.float32, grad=False):
        return wp.zeros(shape, dtype=dtype, device=device, requires_grad=grad)

    step = DifferentiableStep.__new__(DifferentiableStep)
    step.solver = SimpleNamespace(
        model=SimpleNamespace(device=device),
        _world_count=1,
        _size_groups=[n],
        _n_arts_by_size={n: 1},
        _group_to_art={n: _arr([0], wp.int32)},
        _art_to_world=_arr([0], wp.int32),
        _iterations=1,
        _regularization_enabled=False,
        _contact_torsion_enabled=False,
        _friction_patch_ellipsoid=False,
        _friction_anchors_enabled=False,
    )
    step.world_groups_by_size = {n: (_arr([0, 1], wp.int32), _arr([0], wp.int32))}
    step._mf_implicit_scratch = None
    step.implicit_regularization = 0.0
    step.implicit_slide_tolerance = 1e-3
    step.implicit_refinement = 0
    step.world_diagnostics = True
    step.production_forward = True
    step._tiled_sweeps = wp.get_device(device).is_cuda
    step.implicit_status = _zeros(2, wp.int32)
    step.implicit_rank_deficient = _zeros(2, wp.int32)
    step.implicit_rank_deficient = _zeros(2, wp.int32)

    lam = _arr(np.ones((1, n), dtype=np.float32), grad=True)
    c = SimpleNamespace(
        rows=n,
        J={n: _arr(L[None], grad=True)},
        Y={n: _arr(L[None], grad=True)},
        diag=_arr(np.diag(C)[None], grad=True),
        diag_raw=_arr(np.diag(C)[None]),
        impulses=[None, lam],
        row_type=_arr(np.full((1, n), PGS_CONSTRAINT_TYPE_MIMIC, dtype=np.int32), wp.int32),
        row_parent=_zeros((1, n), wp.int32),
        row_mu=_zeros((1, n)),
        torsion_group=_zeros((1, n), wp.int32),
        torsion_radius=_zeros((1, n)),
        ring=_zeros((1, n), wp.int32),
    )
    rhs = _arr(-(C @ np.ones(n, dtype=np.float32))[None], grad=True)
    count = _arr([n], wp.int32)
    row_w = _zeros((1, n))
    error = _zeros(1)
    buf = SimpleNamespace(
        diagnostics=lambda: SimpleNamespace(
            implicit_error=error, implicit_gmres_residual=_zeros(1), flags=wp.zeros(1, dtype=wp.int32, device=device)
        )
    )

    tape = wp.Tape()
    with tape:
        step._record_implicit_adjoint(buf, c, count, rhs, row_w)
    seed = (C @ rng.normal(size=n)).astype(np.float32)
    lam.grad.assign(seed[None])
    tape.backward()
    wp.synchronize_device(device)

    u_got = step._mf_implicit_scratch["u_full"].numpy()[0]
    u_ref = (np.linalg.pinv(C.T.astype(np.float64), rcond=1e-5) @ seed.astype(np.float64)).astype(np.float32)
    test.assertEqual(step.implicit_status.numpy().tolist(), [0, 0])
    test.assertEqual(int(step.implicit_rank_deficient.numpy()[0]), n - rank_true)
    test.assertTrue(np.all(np.isfinite(u_got)))
    np.testing.assert_allclose(u_got, u_ref, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(rhs.grad.numpy()[0], -u_got, rtol=1e-5, atol=1e-5)


def test_matrix_free_qr_redundant_box_contacts_no_damping(test, device):
    """Flat box on plane (4 corners = 12 redundant rows for 6 DOFs) stays finite and matches FD at regularization=0.0."""
    world = newton.ModelBuilder(up_axis=newton.Axis.Z)
    world.add_ground_plane()
    b0 = world.add_body(xform=wp.transform((0.0, 0.0, 0.05), wp.quat_identity()), mass=1.0)
    world.add_shape_box(b0, hx=0.05, hy=0.05, hz=0.05, cfg=newton.ModelBuilder.ShapeConfig(mu=0.6))
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.replicate(world, 1)
    model = builder.finalize(device=device, requires_grad=True)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64, deterministic=wp.DeterministicMode.RUN_TO_RUN)
    solver = SolverSteel(
        model,
        iterations=40,
        articulation_constraint_max=64,
        nesterov_momentum=False,
        contact_warmstart=False,
        friction_anchor_beta=0.0,
        deterministic=wp.DeterministicMode.RUN_TO_RUN,
        differentiable=True,
        differentiable_options=DifferentiableOptions(
            pgs_adjoint="implicit",
            forward="production",
            implicit_regularization=0.0,
            world_diagnostics=True,
        ),
    )

    def _run_qd(qd_in, tape=None):
        s0 = model.state(requires_grad=tape is not None)
        s1 = model.state(requires_grad=tape is not None)
        ctrl = model.control(requires_grad=tape is not None)
        s0.joint_qd.assign(qd_in)
        newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
        contacts = pipeline.contacts()
        pipeline.collide(s0, contacts)
        if tape is not None:
            with tape:
                solver.step(s0, s1, ctrl, contacts, 1.0 / 120.0)
        else:
            solver.step(s0, s1, ctrl, contacts, 1.0 / 120.0)
        return s0, s1

    qd0 = np.array([0.8, 0.0, -0.5, 0.0, 0.0, 0.0], dtype=np.float32)
    tape = wp.Tape()
    s0, s1 = _run_qd(qd0, tape=tape)
    seed = np.array([1.0, 0.3, 0.5, 0.1, -0.2, 0.4], dtype=np.float32)
    s1.joint_qd.grad.assign(seed)
    tape.backward()
    wp.synchronize_device(device)

    grad = s0.joint_qd.grad.numpy().copy()
    test.assertTrue(np.all(np.isfinite(grad)))
    test.assertEqual(solver._differentiable_step.implicit_status.numpy().tolist(), [0, 0])
    test.assertGreater(int(solver._differentiable_step.implicit_rank_deficient.numpy()[0]), 0)

    eps = 1.0e-3
    fd = np.zeros(6, dtype=np.float32)
    for k in range(6):
        dp = np.zeros(6, dtype=np.float32)
        dp[k] = eps
        _, sp = _run_qd(qd0 + dp)
        _, sm = _run_qd(qd0 - dp)
        fd[k] = float(np.dot(seed, sp.joint_qd.numpy() - sm.joint_qd.numpy()) / (2.0 * eps))
    np.testing.assert_allclose(grad, fd, rtol=1e-2, atol=1e-2)


def test_contact_geometry_turning_sphere_pair_fd(test, device):
    """Turning sphere-sphere contact normal differentiates through body_q and matches central FD with re-collision."""
    world = newton.ModelBuilder(up_axis=newton.Axis.Z)
    b0 = world.add_body(xform=wp.transform((0.0, 0.0, 0.5), wp.quat_identity()), mass=1.0)
    world.add_shape_sphere(b0, radius=0.1, cfg=newton.ModelBuilder.ShapeConfig(mu=0.0))
    b1 = world.add_body(xform=wp.transform((0.05, 0.0, 0.69), wp.quat_identity()), mass=1.0)
    world.add_shape_sphere(b1, radius=0.1, cfg=newton.ModelBuilder.ShapeConfig(mu=0.0))
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.replicate(world, 1)
    model = builder.finalize(device=device, requires_grad=True)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64, deterministic=wp.DeterministicMode.RUN_TO_RUN)

    def _make_solver(geom_deriv):
        return SolverSteel(
            model,
            iterations=32,
            articulation_constraint_max=32,
            nesterov_momentum=False,
            contact_warmstart=False,
            friction_anchor_beta=0.0,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            differentiable=True,
            differentiable_options=DifferentiableOptions(
                pgs_adjoint="implicit",
                forward="production",
                implicit_regularization=0.0,
                contact_geometry_derivatives=geom_deriv,
            ),
        )

    q0 = model.joint_q.numpy().copy()
    qd0 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -3.0, 0.0, 0.0, 0.0], dtype=np.float32)
    seed = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    def _step(solver, q_in, tape=None):
        s0 = model.state(requires_grad=tape is not None)
        s1 = model.state(requires_grad=tape is not None)
        ctrl = model.control(requires_grad=tape is not None)
        s0.joint_q.assign(q_in)
        s0.joint_qd.assign(qd0)
        newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
        contacts = pipeline.contacts()
        pipeline.collide(s0, contacts)
        if tape is not None:
            with tape:
                solver.step(s0, s1, ctrl, contacts, 1.0 / 120.0)
        else:
            solver.step(s0, s1, ctrl, contacts, 1.0 / 120.0)
        return s0, s1

    solver_on = _make_solver(True)
    solver_off = _make_solver(False)

    tape_on = wp.Tape()
    s0_on, s1_on = _step(solver_on, q0, tape=tape_on)
    s1_on.joint_qd.grad.assign(seed)
    tape_on.backward()
    wp.synchronize_device(device)
    g_on = float(s0_on.joint_q.grad.numpy()[7])  # d(vx_1)/d(x_1)

    tape_off = wp.Tape()
    s0_off, s1_off = _step(solver_off, q0, tape=tape_off)
    s1_off.joint_qd.grad.assign(seed)
    tape_off.backward()
    wp.synchronize_device(device)
    g_off = float(s0_off.joint_q.grad.numpy()[7])

    eps = 1.0e-3
    qp, qm = q0.copy(), q0.copy()
    qp[7] += eps
    qm[7] -= eps
    _, sp = _step(solver_on, qp)
    _, sm = _step(solver_on, qm)
    fd = float(np.dot(seed, sp.joint_qd.numpy() - sm.joint_qd.numpy()) / (2.0 * eps))

    test.assertGreater(abs(fd), 1.0, f"Expected strong turning-normal sensitivity, got fd={fd}")
    test.assertLess(abs(g_on - fd) / abs(fd), 0.05, f"geom=True grad {g_on} vs fd {fd} (geom=False was {g_off})")
    test.assertLess(
        abs(g_on - fd),
        0.2 * abs(g_off - fd),
        f"Expected geom=True ({g_on}) >> closer to fd ({fd}) than geom=False ({g_off})",
    )


def test_contact_geometry_rolling_capsule_plane_fd(test, device):
    """Rolling capsule on a dynamic tilted plane differentiates through body_q and beats geom=False against FD."""
    world = newton.ModelBuilder(up_axis=newton.Axis.Z)
    p_angle = 0.2
    b_plane = world.add_body(
        xform=wp.transform((0.0, 0.0, 0.0), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), p_angle)),
        mass=10.0,
        inertia=wp.mat33(np.eye(3, dtype=np.float32)),
    )
    world.add_shape_plane(body=b_plane, width=0.0, length=0.0, cfg=newton.ModelBuilder.ShapeConfig(mu=0.5))
    c_angle = 0.4
    b_cap = world.add_body(
        xform=wp.transform((0.0, 0.0, 0.145), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), c_angle)),
        mass=1.0,
    )
    world.add_shape_capsule(b_cap, radius=0.05, half_height=0.10, cfg=newton.ModelBuilder.ShapeConfig(mu=0.5))
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.replicate(world, 1)
    model = builder.finalize(device=device, requires_grad=True)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64, deterministic=wp.DeterministicMode.RUN_TO_RUN)

    def _make_solver(geom_deriv):
        return SolverSteel(
            model,
            iterations=32,
            articulation_constraint_max=32,
            nesterov_momentum=False,
            contact_warmstart=False,
            friction_anchor_beta=0.0,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            differentiable=True,
            differentiable_options=DifferentiableOptions(
                pgs_adjoint="implicit",
                forward="production",
                implicit_regularization=0.0,
                contact_geometry_derivatives=geom_deriv,
            ),
        )

    solver_on = _make_solver(True)
    solver_off = _make_solver(False)

    q0 = model.joint_q.numpy().copy()
    qd0 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.4, 0.0, -3.0, 0.0, 1.5, 0.0], dtype=np.float32)
    seed = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5, 0.0, 0.8, 0.0], dtype=np.float32)

    def _step(solver, q_in, tape=None):
        s0 = model.state(requires_grad=tape is not None)
        s1 = model.state(requires_grad=tape is not None)
        ctrl = model.control(requires_grad=tape is not None)
        s0.joint_q.assign(q_in)
        s0.joint_qd.assign(qd0)
        newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
        contacts = pipeline.contacts()
        pipeline.collide(s0, contacts)
        if tape is not None:
            with tape:
                solver.step(s0, s1, ctrl, contacts, 1.0 / 120.0)
        else:
            solver.step(s0, s1, ctrl, contacts, 1.0 / 120.0)
        return s0, s1

    eps = 1.0e-3
    qp, qm = q0.copy(), q0.copy()
    dq_rot_p = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), p_angle + eps)
    dq_rot_m = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), p_angle - eps)
    qp[3:7] = np.array([dq_rot_p[0], dq_rot_p[1], dq_rot_p[2], dq_rot_p[3]], dtype=np.float32)
    qm[3:7] = np.array([dq_rot_m[0], dq_rot_m[1], dq_rot_m[2], dq_rot_m[3]], dtype=np.float32)
    dq_vec = (qp - qm) / (2.0 * eps)

    tape_on = wp.Tape()
    s0_on, s1_on = _step(solver_on, q0, tape=tape_on)
    s1_on.joint_qd.grad.assign(seed)
    tape_on.backward()
    wp.synchronize_device(device)
    ad_on = float(np.dot(s0_on.joint_q.grad.numpy(), dq_vec))

    tape_off = wp.Tape()
    s0_off, s1_off = _step(solver_off, q0, tape=tape_off)
    s1_off.joint_qd.grad.assign(seed)
    tape_off.backward()
    wp.synchronize_device(device)
    ad_off = float(np.dot(s0_off.joint_q.grad.numpy(), dq_vec))

    _, sp = _step(solver_on, qp)
    _, sm = _step(solver_on, qm)
    fd_pitch = float(np.dot(seed, sp.joint_qd.numpy() - sm.joint_qd.numpy()) / (2.0 * eps))

    test.assertGreater(abs(fd_pitch), 0.1, f"Expected nonzero pitch sensitivity, got {fd_pitch}")
    test.assertLess(abs(ad_on - fd_pitch) / abs(fd_pitch), 0.05, f"Capsule-plane pitch AD {ad_on} vs FD {fd_pitch}")
    test.assertLess(
        abs(ad_on - fd_pitch),
        0.2 * abs(ad_off - fd_pitch),
        f"Expected geom=True ({ad_on}) >> closer to FD ({fd_pitch}) than geom=False ({ad_off})",
    )


def _run_box_turning_face_fd(test, device, upper_kind: str):
    """Dynamic tilted box (body 0) struck on its top face by a corner of body 1 (box or convex_mesh)."""
    world = newton.ModelBuilder(up_axis=newton.Axis.Z)
    angle = 0.25
    q_box = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), angle)
    # Large dynamic box tilted around Y; top face normal is (sin(angle), 0, cos(angle)).
    b0 = world.add_body(xform=wp.transform((0.0, 0.0, 0.5), q_box), mass=5.0)
    world.add_shape_box(b0, hx=0.30, hy=0.30, hz=0.05, cfg=newton.ModelBuilder.ShapeConfig(mu=0.0))

    # Place body 1 so its lowest vertex penetrates body 0's top face by ~2 mm near (0, 0, 0.5 + 0.05/cos(angle)).
    top_z = 0.5 + 0.05 / float(np.cos(angle))
    if upper_kind == "box":
        # Rotate small cube 45 deg around X and Y so one corner points down.
        q_up = wp.mul(
            wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), float(np.pi / 4.0)),
            wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), float(np.arctan(1.0 / np.sqrt(2.0)))),
        )
        # Corner radius of cube with half-extent 0.05 is 0.05 * sqrt(3) ~ 0.08660.
        b1 = world.add_body(xform=wp.transform((0.0, 0.0, top_z + 0.084), q_up), mass=1.0)
        world.add_shape_box(b1, hx=0.05, hy=0.05, hz=0.05, cfg=newton.ModelBuilder.ShapeConfig(mu=0.0))
    else:
        verts = np.array(
            [
                [0.0, 0.0, -0.08],
                [0.0, 0.0, 0.08],
                [0.06, 0.0, 0.0],
                [-0.06, 0.0, 0.0],
                [0.0, 0.06, 0.0],
                [0.0, -0.06, 0.0],
            ],
            dtype=np.float32,
        )
        indices = np.array(
            [
                0,
                4,
                2,
                0,
                3,
                4,
                0,
                5,
                3,
                0,
                2,
                5,
                1,
                2,
                4,
                1,
                4,
                3,
                1,
                3,
                5,
                1,
                5,
                2,
            ],
            dtype=np.int32,
        )
        mesh = newton.Mesh(verts, indices)
        b1 = world.add_body(xform=wp.transform((0.0, 0.0, top_z + 0.078), wp.quat_identity()), mass=1.0)
        world.add_shape_convex_hull(b1, mesh=mesh, cfg=newton.ModelBuilder.ShapeConfig(mu=0.0))

    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.replicate(world, 1)
    model = builder.finalize(device=device, requires_grad=True)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64, deterministic=wp.DeterministicMode.RUN_TO_RUN)

    def _make_solver(geom_deriv):
        return SolverSteel(
            model,
            iterations=32,
            articulation_constraint_max=32,
            nesterov_momentum=False,
            contact_warmstart=False,
            friction_anchor_beta=0.0,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            differentiable=True,
            differentiable_options=DifferentiableOptions(
                pgs_adjoint="implicit",
                forward="production",
                implicit_regularization=0.0,
                contact_geometry_derivatives=geom_deriv,
            ),
        )

    q0 = model.joint_q.numpy().copy()
    qd0 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -3.0, 0.0, 0.0, 0.0], dtype=np.float32)
    seed = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    def _step(solver, q_in, tape=None):
        s0 = model.state(requires_grad=tape is not None)
        s1 = model.state(requires_grad=tape is not None)
        ctrl = model.control(requires_grad=tape is not None)
        s0.joint_q.assign(q_in)
        s0.joint_qd.assign(qd0)
        newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
        contacts = pipeline.contacts()
        pipeline.collide(s0, contacts)
        if tape is not None:
            with tape:
                solver.step(s0, s1, ctrl, contacts, 1.0 / 120.0)
        else:
            solver.step(s0, s1, ctrl, contacts, 1.0 / 120.0)
        return s0, s1

    solver_on = _make_solver(True)
    solver_off = _make_solver(False)

    eps = 1.0e-3
    qp, qm = q0.copy(), q0.copy()
    q_p = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), angle + eps)
    q_m = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), angle - eps)
    qp[3:7] = np.array([q_p[0], q_p[1], q_p[2], q_p[3]], dtype=np.float32)
    qm[3:7] = np.array([q_m[0], q_m[1], q_m[2], q_m[3]], dtype=np.float32)
    dq_vec = (qp - qm) / (2.0 * eps)

    tape_on = wp.Tape()
    s0_on, s1_on = _step(solver_on, q0, tape=tape_on)
    s1_on.joint_qd.grad.assign(seed)
    tape_on.backward()
    wp.synchronize_device(device)
    ad_on = float(np.dot(s0_on.joint_q.grad.numpy(), dq_vec))

    tape_off = wp.Tape()
    s0_off, s1_off = _step(solver_off, q0, tape=tape_off)
    s1_off.joint_qd.grad.assign(seed)
    tape_off.backward()
    wp.synchronize_device(device)
    ad_off = float(np.dot(s0_off.joint_q.grad.numpy(), dq_vec))

    _, sp = _step(solver_on, qp)
    _, sm = _step(solver_on, qm)
    fd = float(np.dot(seed, sp.joint_qd.numpy() - sm.joint_qd.numpy()) / (2.0 * eps))

    test.assertGreater(abs(fd), 0.1, f"{upper_kind}: expected strong turning-face sensitivity, got fd={fd}")
    test.assertLess(
        abs(ad_on - fd) / abs(fd), 0.05, f"{upper_kind}: geom=True {ad_on} vs fd {fd} (geom=False {ad_off})"
    )
    test.assertLess(
        abs(ad_on - fd),
        0.2 * abs(ad_off - fd),
        f"{upper_kind}: geom=True ({ad_on}) should beat geom=False ({ad_off}) vs fd ({fd})",
    )


def test_contact_geometry_box_box_turning_face_fd(test, device):
    """BOX-BOX turning face normal differentiates through body_q and matches central FD with re-collision."""
    _run_box_turning_face_fd(test, device, "box")


def test_contact_geometry_box_convex_mesh_turning_face_fd(test, device):
    """BOX-CONVEX_MESH turning face normal differentiates through body_q and matches central FD with re-collision."""
    _run_box_turning_face_fd(test, device, "convex_mesh")


def test_contact_geometry_box_box_face_to_edge_switch_fd(test, device):
    """BOX-BOX contact transitioning from tilted face interior to past the box edge matches FD on the face and stays finite."""
    world = newton.ModelBuilder(up_axis=newton.Axis.Z)
    angle = 0.25
    q_box = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), angle)
    b0 = world.add_body(xform=wp.transform((0.0, 0.0, 0.5), q_box), mass=5.0)
    world.add_shape_box(b0, hx=0.20, hy=0.20, hz=0.05, cfg=newton.ModelBuilder.ShapeConfig(mu=0.0))
    q_up = wp.mul(
        wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), float(np.pi / 4.0)),
        wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), float(np.arctan(1.0 / np.sqrt(2.0)))),
    )
    top_z = 0.5 + 0.05 / float(np.cos(angle))
    b1 = world.add_body(xform=wp.transform((0.0, 0.0, top_z + 0.084), q_up), mass=1.0)
    world.add_shape_box(b1, hx=0.05, hy=0.05, hz=0.05, cfg=newton.ModelBuilder.ShapeConfig(mu=0.0))

    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.replicate(world, 1)
    model = builder.finalize(device=device, requires_grad=True)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64, deterministic=wp.DeterministicMode.RUN_TO_RUN)

    def _make_solver(geom_deriv):
        return SolverSteel(
            model,
            iterations=32,
            articulation_constraint_max=32,
            nesterov_momentum=False,
            contact_warmstart=False,
            friction_anchor_beta=0.0,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            differentiable=True,
            differentiable_options=DifferentiableOptions(
                pgs_adjoint="implicit",
                forward="production",
                implicit_regularization=0.0,
                contact_geometry_derivatives=geom_deriv,
            ),
        )

    solver = _make_solver(True)
    solver_off = _make_solver(False)

    q_base = model.joint_q.numpy().copy()
    qd0 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -3.0, 0.0, 0.0, 0.0], dtype=np.float32)
    seed = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    def _step(slv, q_in, tape=None):
        s0 = model.state(requires_grad=tape is not None)
        s1 = model.state(requires_grad=tape is not None)
        ctrl = model.control(requires_grad=tape is not None)
        s0.joint_q.assign(q_in)
        s0.joint_qd.assign(qd0)
        newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
        contacts = pipeline.contacts()
        pipeline.collide(s0, contacts)
        if tape is not None:
            with tape:
                slv.step(s0, s1, ctrl, contacts, 1.0 / 120.0)
        else:
            slv.step(s0, s1, ctrl, contacts, 1.0 / 120.0)
        return s0, s1

    # On the tilted face interior (x=0.05), turning-face AD must match FD and beat geom=False.
    q_face = q_base.copy()
    q_face[7] = 0.05
    q_face[9] = float(top_z + 0.084 - 0.05 * np.tan(angle))
    eps = 1.0e-3
    qp, qm = q_face.copy(), q_face.copy()
    q_p = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), angle + eps)
    q_m = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), angle - eps)
    qp[3:7] = np.array([q_p[0], q_p[1], q_p[2], q_p[3]], dtype=np.float32)
    qm[3:7] = np.array([q_m[0], q_m[1], q_m[2], q_m[3]], dtype=np.float32)
    dq_vec = (qp - qm) / (2.0 * eps)

    t_on = wp.Tape()
    s0_on, s1_on = _step(solver, q_face, tape=t_on)
    s1_on.joint_qd.grad.assign(seed)
    t_on.backward()
    wp.synchronize_device(device)
    ad_on = float(np.dot(s0_on.joint_q.grad.numpy(), dq_vec))

    t_off = wp.Tape()
    s0_off, s1_off = _step(solver_off, q_face, tape=t_off)
    s1_off.joint_qd.grad.assign(seed)
    t_off.backward()
    wp.synchronize_device(device)
    ad_off = float(np.dot(s0_off.joint_q.grad.numpy(), dq_vec))

    _, sp = _step(solver, qp)
    _, sm = _step(solver, qm)
    fd = float(np.dot(seed, sp.joint_qd.numpy() - sm.joint_qd.numpy()) / (2.0 * eps))
    test.assertGreater(abs(fd), 0.1, f"Expected turning-face sensitivity on interior face, got fd={fd}")
    test.assertLess(abs(ad_on - fd) / abs(fd), 0.05, f"face interior AD {ad_on} vs FD {fd} (geom=False {ad_off})")
    test.assertLess(
        abs(ad_on - fd),
        0.2 * abs(ad_off - fd),
        f"Expected geom=True ({ad_on}) to beat geom=False ({ad_off}) vs FD ({fd})",
    )

    # Sweep x across the box edge: interior face (0.05), near edge (0.195), past edge (0.215).
    for x_pos in (0.05, 0.195, 0.215):
        q_in = q_base.copy()
        q_in[7] = x_pos
        q_in[9] = float(top_z + 0.084 - x_pos * np.tan(angle))
        tape = wp.Tape()
        s0, s1 = _step(solver, q_in, tape=tape)
        s1.joint_qd.grad.assign(seed)
        tape.backward()
        wp.synchronize_device(device)
        test.assertTrue(np.all(np.isfinite(s0.joint_q.grad.numpy())), f"Non-finite q.grad at x={x_pos}")
        test.assertTrue(np.all(np.isfinite(s0.joint_qd.grad.numpy())), f"Non-finite qd.grad at x={x_pos}")
        test.assertEqual(solver._differentiable_step.implicit_status.numpy().tolist(), [0, 0])


def test_contact_geometry_capsule_capsule_endcap_fd(test, device):
    """CAPSULE-CAPSULE endcap contact certifies from the reconstructed surface witness and matches central FD."""
    world = newton.ModelBuilder(up_axis=newton.Axis.Z)
    b0 = world.add_body(xform=wp.transform((0.0, 0.0, 0.3), wp.quat_identity()), mass=5.0)
    world.add_shape_capsule(b0, radius=0.1, half_height=0.2, cfg=newton.ModelBuilder.ShapeConfig(mu=0.0))
    b1 = world.add_body(xform=wp.transform((0.06, 0.0, 0.88), wp.quat_identity()), mass=1.0)
    world.add_shape_capsule(b1, radius=0.1, half_height=0.2, cfg=newton.ModelBuilder.ShapeConfig(mu=0.0))

    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.replicate(world, 1)
    model = builder.finalize(device=device, requires_grad=True)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64, deterministic=wp.DeterministicMode.RUN_TO_RUN)

    def _make_solver(geom_deriv):
        return SolverSteel(
            model,
            iterations=32,
            articulation_constraint_max=32,
            nesterov_momentum=False,
            contact_warmstart=False,
            friction_anchor_beta=0.0,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            differentiable=True,
            differentiable_options=DifferentiableOptions(
                pgs_adjoint="implicit",
                forward="production",
                implicit_regularization=0.0,
                contact_geometry_derivatives=geom_deriv,
            ),
        )

    solver_on = _make_solver(True)
    solver_off = _make_solver(False)
    q0 = model.joint_q.numpy().copy()
    qd0 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -3.0, 0.0, 0.0, 0.0], dtype=np.float32)
    seed = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    def _step(slv, q_in, tape=None):
        s0 = model.state(requires_grad=tape is not None)
        s1 = model.state(requires_grad=tape is not None)
        ctrl = model.control(requires_grad=tape is not None)
        s0.joint_q.assign(q_in)
        s0.joint_qd.assign(qd0)
        newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
        contacts = pipeline.contacts()
        pipeline.collide(s0, contacts)
        if tape is not None:
            with tape:
                slv.step(s0, s1, ctrl, contacts, 1.0 / 120.0)
        else:
            slv.step(s0, s1, ctrl, contacts, 1.0 / 120.0)
        return s0, s1

    t_on = wp.Tape()
    s0_on, s1_on = _step(solver_on, q0, tape=t_on)
    s1_on.joint_qd.grad.assign(seed)
    t_on.backward()
    wp.synchronize_device(device)
    ad_on = float(s0_on.joint_q.grad.numpy()[7])

    t_off = wp.Tape()
    s0_off, s1_off = _step(solver_off, q0, tape=t_off)
    s1_off.joint_qd.grad.assign(seed)
    t_off.backward()
    wp.synchronize_device(device)
    ad_off = float(s0_off.joint_q.grad.numpy()[7])

    eps = 1.0e-3
    qp, qm = q0.copy(), q0.copy()
    qp[7] += eps
    qm[7] -= eps
    _, sp = _step(solver_on, qp)
    _, sm = _step(solver_on, qm)
    fd = float(np.dot(seed, sp.joint_qd.numpy() - sm.joint_qd.numpy()) / (2.0 * eps))

    test.assertGreater(abs(fd), 1.0, f"Expected strong endcap sensitivity, got fd={fd}")
    test.assertLess(
        abs(ad_on - fd) / abs(fd), 0.05, f"CAPSULE-CAPSULE endcap AD {ad_on} vs FD {fd} (geom=False {ad_off})"
    )
    test.assertLess(
        abs(ad_on - fd),
        0.2 * abs(ad_off - fd),
        f"Expected certified endcap AD ({ad_on}) >> closer to FD ({fd}) than geom=False ({ad_off})",
    )


def test_contact_geometry_box_ellipsoid_excluded_from_box_face(test, device):
    """BOX-ELLIPSOID is excluded from the BOX-BOX/BOX-CONVEX_MESH turning-face branch and falls back cleanly."""
    world = newton.ModelBuilder(up_axis=newton.Axis.Z)
    angle = 0.25
    b0 = world.add_body(
        xform=wp.transform((0.0, 0.0, 0.5), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), angle)),
        mass=5.0,
    )
    world.add_shape_box(b0, hx=0.30, hy=0.30, hz=0.05, cfg=newton.ModelBuilder.ShapeConfig(mu=0.0))
    top_z = 0.5 + 0.05 / float(np.cos(angle))
    b1 = world.add_body(xform=wp.transform((0.0, 0.0, top_z + 0.075), wp.quat_identity()), mass=1.0)
    world.add_shape_ellipsoid(b1, rx=0.10, ry=0.08, rz=0.08, cfg=newton.ModelBuilder.ShapeConfig(mu=0.0))

    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.replicate(world, 1)
    model = builder.finalize(device=device, requires_grad=True)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64, deterministic=wp.DeterministicMode.RUN_TO_RUN)

    def _make_solver(geom_deriv):
        return SolverSteel(
            model,
            iterations=32,
            articulation_constraint_max=32,
            nesterov_momentum=False,
            contact_warmstart=False,
            friction_anchor_beta=0.0,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            differentiable=True,
            differentiable_options=DifferentiableOptions(
                pgs_adjoint="implicit",
                forward="production",
                implicit_regularization=0.0,
                contact_geometry_derivatives=geom_deriv,
            ),
        )

    solver_on = _make_solver(True)
    solver_off = _make_solver(False)
    q0 = model.joint_q.numpy().copy()
    qd0 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -3.0, 0.0, 0.0, 0.0], dtype=np.float32)
    seed = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    eps = 1.0e-3
    qp, qm = q0.copy(), q0.copy()
    qp[3:7] = np.array(list(wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), angle + eps)), dtype=np.float32)
    qm[3:7] = np.array(list(wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), angle - eps)), dtype=np.float32)
    dq_vec = (qp - qm) / (2.0 * eps)

    def _run_grad(slv):
        s0 = model.state(requires_grad=True)
        s1 = model.state(requires_grad=True)
        ctrl = model.control(requires_grad=True)
        s0.joint_q.assign(q0)
        s0.joint_qd.assign(qd0)
        newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
        contacts = pipeline.contacts()
        pipeline.collide(s0, contacts)
        test.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)
        tape = wp.Tape()
        with tape:
            slv.step(s0, s1, ctrl, contacts, 1.0 / 120.0)
        s1.joint_qd.grad.assign(seed)
        tape.backward()
        wp.synchronize_device(device)
        return float(np.dot(s0.joint_q.grad.numpy(), dq_vec))

    ad_on = _run_grad(solver_on)
    ad_off = _run_grad(solver_off)
    test.assertAlmostEqual(
        ad_on, ad_off, delta=1.0e-5, msg=f"BOX-ELLIPSOID should fall back to geom=False: on={ad_on} off={ad_off}"
    )


def test_matrix_free_scratch_grows_after_contact_free_step(test, device):
    """Residual, implicit, and barrier scratch resize when a contact step follows a contact-free step."""
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.add_ground_plane()
    l0 = builder.add_link(mass=1.0)
    builder.add_shape_box(l0, hx=0.05, hy=0.05, hz=0.05, cfg=newton.ModelBuilder.ShapeConfig(mu=0.5))
    j0 = builder.add_joint_prismatic(parent=-1, child=l0, axis=(0.0, 0.0, 1.0), limit_lower=-1.0, limit_upper=1.0)
    builder.add_articulation([j0])
    model = builder.finalize(device=device, requires_grad=True)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64, deterministic=wp.DeterministicMode.RUN_TO_RUN)

    for opts in (
        DifferentiableOptions(
            pgs_adjoint="implicit",
            forward="production",
            forward_residual_policy="refine",
            world_diagnostics=True,
            checked_parameters=(),
        ),
        # The scratch test reads no model-array gradients, and the barrier adjoint gives no friction-coefficient
        # gradient: both say so instead of warning.
        DifferentiableOptions(
            pgs_adjoint="barrier",
            forward="production",
            world_diagnostics=True,
            friction_gradients=False,
            checked_parameters=(),
        ),
    ):
        solver = SolverSteel(
            model,
            iterations=8,
            articulation_constraint_max=64,
            enable_joint_limits=True,
            differentiable=True,
            differentiable_options=opts,
        )
        s0 = model.state(requires_grad=True)
        s1 = model.state(requires_grad=True)
        s2 = model.state(requires_grad=True)
        ctrl = model.control(requires_grad=True)
        s0.joint_q.assign(np.array([0.04], dtype=np.float32))
        s0.joint_qd.assign(np.array([-0.5], dtype=np.float32))
        newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
        contacts = pipeline.contacts()

        # First taped step + backward has contacts=None (2 limit rows), second has contacts (64 rows).
        tape1 = wp.Tape()
        with tape1:
            solver.step(s0, s1, ctrl, None, 1.0 / 60.0)
        s1.joint_qd.grad.fill_(1.0)
        tape1.backward()
        wp.synchronize_device(device)

        tape2 = wp.Tape()
        with tape2:
            pipeline.collide(s1, contacts)
            solver.step(s1, s2, ctrl, contacts, 1.0 / 60.0)
        s2.joint_qd.grad.fill_(1.0)
        tape2.backward()
        wp.synchronize_device(device)
        test.assertTrue(np.all(np.isfinite(s1.joint_qd.grad.numpy())))
        diff = solver._differentiable_step
        c1 = diff.buffers(s1).contacts
        c2 = diff.buffers(s2).contacts
        test.assertEqual(c1.rows, 2)
        test.assertGreater(c2.rows, c1.rows)
        if opts.forward_residual_policy == "refine":
            test.assertEqual(diff._guard_scratch[0].shape, (1, c2.rows))
        else:
            test.assertEqual(diff._implicit_scratch[1].shape, (1, c2.rows))
            test.assertEqual(diff._barrier_scratch[3].shape, (1, c2.rows))


def test_matrix_free_friction_pair_first_zero_diag_residual(test, device):
    """Matrix-free residual sweep must not skip the second friction tangent when only the first has zero diagonal."""
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.add_ground_plane()
    l0 = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.01))
    l1 = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.01))
    builder.add_shape_sphere(l1, radius=0.05, cfg=newton.ModelBuilder.ShapeConfig(mu=0.6))
    j0 = builder.add_joint_prismatic(parent=-1, child=l0, axis=(1.0, 0.0, 0.0))
    j1 = builder.add_joint_prismatic(parent=l0, child=l1, axis=(0.0, 0.0, 1.0))
    builder.add_articulation([j0, j1])
    model = builder.finalize(device=device, requires_grad=True)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64, deterministic=wp.DeterministicMode.RUN_TO_RUN)

    def _run(skip_dense_c: bool):
        opts = DifferentiableOptions(
            pgs_adjoint="implicit",
            forward="production",
            forward_residual_policy="zero",
            forward_residual_tolerance=1e-3,
            world_diagnostics=True,
        )
        solver = SolverSteel(
            model,
            iterations=1,
            contact_friction_position_iterations=0,
            cfm=0.0,
            articulation_constraint_max=64,
            differentiable=True,
            differentiable_options=opts,
        )
        if not skip_dense_c:
            solver._differentiable_step._skip_dense_C = False
        s0 = model.state(requires_grad=True)
        s1 = model.state(requires_grad=True)
        ctrl = model.control(requires_grad=True)
        s0.joint_q.assign(np.array([0.0, 0.04], dtype=np.float32))
        s0.joint_qd.assign(np.array([2.0, -1.0], dtype=np.float32))
        newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
        contacts = pipeline.contacts()
        tape = wp.Tape()
        with tape:
            pipeline.collide(s0, contacts)
            solver.step(s0, s1, ctrl, contacts, 1.0 / 60.0)
        s1.joint_qd.grad.fill_(1.0)
        tape.backward()
        wp.synchronize_device(device)
        res = float(solver.differentiable_diagnostics(s1).forward_residual.numpy()[0])
        return res, s0.joint_qd.grad.numpy().copy()

    res_mf, grad_mf = _run(skip_dense_c=True)
    res_dense, grad_dense = _run(skip_dense_c=False)
    test.assertGreater(res_dense, 0.05)
    np.testing.assert_allclose(res_mf, res_dense, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(grad_mf, grad_dense, rtol=0.0, atol=1e-6)


def test_matrix_free_contact_spin_residual_matches_dense(test, device):
    """Matrix-free residual sweep handles CONTACT_SPIN rows identically to the dense sweep."""
    if not wp.get_device(device).is_cuda:
        test.skipTest("Free-body angular friction (CONTACT_SPIN) is CUDA-only in Steel")
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.add_ground_plane()
    b0 = builder.add_body(xform=wp.transform((0.0, 0.0, 0.048), wp.quat_identity()), mass=1.0)
    builder.add_shape_sphere(
        b0,
        radius=0.05,
        cfg=newton.ModelBuilder.ShapeConfig(mu=0.5, mu_torsional=0.2, mu_rolling=0.1, friction_mode=7),
    )
    b1 = builder.add_body(xform=wp.transform((0.0, 0.0, 0.144), wp.quat_identity()), mass=1.0)
    builder.add_shape_sphere(
        b1,
        radius=0.05,
        cfg=newton.ModelBuilder.ShapeConfig(mu=0.5, mu_torsional=0.2, mu_rolling=0.1, friction_mode=7),
    )
    model = builder.finalize(device=device, requires_grad=True)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64, deterministic=wp.DeterministicMode.RUN_TO_RUN)

    def _run(skip_dense_c: bool):
        opts = DifferentiableOptions(
            pgs_adjoint="implicit",
            forward="production",
            forward_residual_policy="zero",
            forward_residual_tolerance=1e-6,
            world_diagnostics=True,
            # The residual check reads no model-array gradients (the torsional and rolling coefficients get none).
            checked_parameters=(),
        )
        solver = SolverSteel(
            model,
            iterations=2,
            articulation_constraint_max=64,
            differentiable=True,
            differentiable_options=opts,
        )
        if not skip_dense_c:
            solver._differentiable_step._skip_dense_C = False
        s0 = model.state(requires_grad=True)
        s1 = model.state(requires_grad=True)
        ctrl = model.control(requires_grad=True)
        s0.joint_qd.assign(
            np.array([0.0, 0.0, -0.5, 0.0, 0.0, 20.0, 0.0, 0.0, -0.5, 0.0, 0.0, -20.0], dtype=np.float32)
        )
        newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
        contacts = pipeline.contacts()
        tape = wp.Tape()
        with tape:
            pipeline.collide(s0, contacts)
            solver.step(s0, s1, ctrl, contacts, 1.0 / 60.0)
        s1.joint_qd.grad.fill_(1.0)
        tape.backward()
        wp.synchronize_device(device)
        return float(solver.differentiable_diagnostics(s1).forward_residual.numpy()[0])

    res_mf = _run(skip_dense_c=True)
    res_dense = _run(skip_dense_c=False)
    test.assertGreater(res_dense, 0.0)
    np.testing.assert_allclose(res_mf, res_dense, rtol=1e-4, atol=1e-5)


def test_contact_geometry_capsule_side_axial_fd(test, device):
    """Sphere against capsule interior side has zero axial normal derivative under re-collision FD."""
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.add_shape_capsule(
        -1,
        xform=wp.transform((0.0, 0.0, 0.0), wp.quat_identity()),
        radius=0.1,
        half_height=0.5,
        cfg=newton.ModelBuilder.ShapeConfig(mu=0.0),
    )
    b0 = builder.add_body(xform=wp.transform((0.19, 0.0, 0.0), wp.quat_identity()), mass=1.0)
    builder.add_shape_sphere(b0, radius=0.1, cfg=newton.ModelBuilder.ShapeConfig(mu=0.0))
    model = builder.finalize(device=device, requires_grad=True)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64, deterministic=wp.DeterministicMode.RUN_TO_RUN)
    solver = SolverSteel(
        model,
        iterations=32,
        articulation_constraint_max=64,
        nesterov_momentum=False,
        contact_warmstart=False,
        friction_anchor_beta=0.0,
        deterministic=wp.DeterministicMode.RUN_TO_RUN,
        differentiable=True,
        differentiable_options=DifferentiableOptions(
            pgs_adjoint="implicit",
            forward="production",
            implicit_regularization=0.0,
            contact_geometry_derivatives=True,
            world_diagnostics=True,
        ),
    )

    q_base = np.array([0.19, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    qd_base = np.array([-1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    seed_qd = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    def _loss_at(z_val: float) -> float:
        s0, s1 = model.state(requires_grad=False), model.state(requires_grad=False)
        ctrl = model.control(requires_grad=False)
        q = q_base.copy()
        q[2] = z_val
        s0.joint_q.assign(q)
        s0.joint_qd.assign(qd_base)
        newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
        contacts = pipeline.contacts()
        pipeline.collide(s0, contacts)
        solver.step(s0, s1, ctrl, contacts, 1.0 / 60.0)
        return float(np.dot(s1.joint_qd.numpy(), seed_qd))

    eps = 1.0e-3
    fd_dz = (_loss_at(eps) - _loss_at(-eps)) / (2.0 * eps)

    s0, s1 = model.state(requires_grad=True), model.state(requires_grad=True)
    ctrl = model.control(requires_grad=True)
    s0.joint_q.assign(q_base)
    s0.joint_qd.assign(qd_base)
    newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
    contacts = pipeline.contacts()
    tape = wp.Tape()
    with tape:
        pipeline.collide(s0, contacts)
        solver.step(s0, s1, ctrl, contacts, 1.0 / 60.0)
    s1.joint_qd.grad.assign(seed_qd)
    tape.backward()
    wp.synchronize_device(device)
    analytic_dz = float(s0.joint_q.grad.numpy()[2])
    test.assertAlmostEqual(fd_dz, 0.0, delta=1.0e-3)
    test.assertAlmostEqual(analytic_dz, fd_dz, delta=1.0e-3)


def test_matrix_free_qr_incompatible_rhs_and_near_threshold(test, device):
    """Compact QR returns documented row-equilibrated min-norm projection and flags incompatible RHS on both paths."""

    def _arr(x, dtype=wp.float32, grad=False):
        return wp.array(np.asarray(x), dtype=dtype, device=device, requires_grad=grad)

    def _zeros(shape, dtype=wp.float32, grad=False):
        return wp.zeros(shape, dtype=dtype, device=device, requires_grad=grad)

    def _solve_case(L_mat, seed_vec, tiled: bool):
        n = L_mat.shape[0]
        C_mat = L_mat @ L_mat.T
        step = DifferentiableStep.__new__(DifferentiableStep)
        step.solver = SimpleNamespace(
            model=SimpleNamespace(device=device),
            _world_count=1,
            _size_groups=[n],
            _n_arts_by_size={n: 1},
            _group_to_art={n: _arr([0], wp.int32)},
            _art_to_world=_arr([0], wp.int32),
            _iterations=1,
            _regularization_enabled=False,
            _contact_torsion_enabled=False,
            _friction_patch_ellipsoid=False,
            _friction_anchors_enabled=False,
        )
        step.world_groups_by_size = {n: (_arr([0, 1], wp.int32), _arr([0], wp.int32))}
        step._mf_implicit_scratch = None
        step.implicit_regularization = 0.0
        step.implicit_slide_tolerance = 1.0e-3
        step.implicit_refinement = 0
        step.world_diagnostics = False
        step.production_forward = True
        step._tiled_sweeps = tiled
        step.implicit_status = _zeros(2, wp.int32)
        step.implicit_rank_deficient = _zeros(2, wp.int32)

        lam = _arr(np.ones((1, n), dtype=np.float32), grad=True)
        c = SimpleNamespace(
            rows=n,
            J={n: _arr(L_mat[None], grad=True)},
            Y={n: _arr(L_mat[None], grad=True)},
            diag=_arr(np.diag(C_mat)[None], grad=True),
            diag_raw=_arr(np.diag(C_mat)[None]),
            impulses=[None, lam],
            row_type=_arr(np.full((1, n), PGS_CONSTRAINT_TYPE_MIMIC, dtype=np.int32), wp.int32),
            row_parent=_zeros((1, n), wp.int32),
            row_mu=_zeros((1, n)),
            torsion_group=_zeros((1, n), wp.int32),
            torsion_radius=_zeros((1, n)),
            ring=_zeros((1, n), wp.int32),
        )
        rhs = _arr(np.zeros((1, n), dtype=np.float32), grad=True)
        count = _arr([n], wp.int32)
        row_w = _zeros((1, n))
        buf = SimpleNamespace(diagnostics=lambda: None)

        tape = wp.Tape()
        with tape:
            step._record_implicit_adjoint(buf, c, count, rhs, row_w)
        lam.grad.assign(np.asarray(seed_vec, dtype=np.float32)[None])
        tape.backward()
        wp.synchronize_device(device)
        test.assertEqual(step._tiled_sweeps, tiled)
        return (
            -rhs.grad.numpy()[0].copy(),
            step.implicit_status.numpy().tolist(),
            step.implicit_rank_deficient.numpy().tolist(),
        )

    tiled_modes = (False, True) if wp.get_device(device).is_cuda else (False,)
    for tiled in tiled_modes:
        # 1. Rank-1 matrix C = [[1, 2], [2, 4]]: compatible b=[1, 2] vs incompatible b=[1, 0].
        L_rank1 = np.array([[1.0, 0.0], [2.0, 0.0]], dtype=np.float32)
        u_compat, st_c, rd_c = _solve_case(L_rank1, [1.0, 2.0], tiled)
        test.assertEqual(st_c, [0, 0])
        test.assertEqual(rd_c, [1, 0])
        np.testing.assert_allclose(u_compat, [0.2, 0.4], atol=1.0e-5)

        u_incompat, st_i, rd_i = _solve_case(L_rank1, [1.0, 0.0], tiled)
        test.assertEqual(st_i, [0, 0])
        test.assertEqual(rd_i, [1, 1])
        # Row-equilibrated weighted min-norm projection: D = diag(sqrt(5), 2*sqrt(5)).
        np.testing.assert_allclose(u_incompat, [0.1, 0.2], atol=1.0e-5)

        # 2. Near-rank-threshold (rank_tol = m_act * eps_fp32 * ||A_eq||_F) after row equilibration.
        L_above = np.array([[1.0, 0.0], [1.0, 1.0e-2]], dtype=np.float32)
        u_above, st_a, rd_a = _solve_case(L_above, [1.0, 1.0], tiled)
        test.assertEqual(st_a, [0, 0])
        test.assertEqual(rd_a, [0, 0])
        np.testing.assert_allclose(L_above @ (L_above.T @ u_above), [1.0, 1.0], rtol=1.0e-3, atol=1.0e-4)

        L_below = np.array([[1.0, 0.0], [1.0, 2.0e-4]], dtype=np.float32)
        u_below, st_b, rd_b = _solve_case(L_below, [1.0, 0.0], tiled)
        test.assertEqual(st_b, [0, 0])
        test.assertEqual(rd_b, [1, 1])
        np.testing.assert_allclose(u_below, [0.25, 0.25], atol=1.0e-3)


def test_contact_geometry_short_capsule_side_fd(test, device):
    """Short perpendicular capsules (hh=0.0005 < 1mm) touching on their sides must fall back and match FD=0."""
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.add_shape_capsule(
        -1,
        xform=wp.transform((0.0, 0.0, 0.0), wp.quat_identity()),
        radius=0.1,
        half_height=0.0005,
        cfg=newton.ModelBuilder.ShapeConfig(mu=0.0),
    )
    q_y = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), float(np.pi * 0.5))
    b0 = builder.add_body(xform=wp.transform((0.19, 0.0, 0.0), q_y), mass=1.0)
    builder.add_shape_capsule(b0, radius=0.1, half_height=0.0005, cfg=newton.ModelBuilder.ShapeConfig(mu=0.0))
    model = builder.finalize(device=device, requires_grad=True)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64, deterministic=wp.DeterministicMode.RUN_TO_RUN)
    solver = SolverSteel(
        model,
        iterations=32,
        articulation_constraint_max=64,
        nesterov_momentum=False,
        contact_warmstart=False,
        friction_anchor_beta=0.0,
        deterministic=wp.DeterministicMode.RUN_TO_RUN,
        differentiable=True,
        differentiable_options=DifferentiableOptions(
            pgs_adjoint="implicit",
            forward="production",
            implicit_regularization=0.0,
            contact_geometry_derivatives=True,
            world_diagnostics=True,
        ),
    )

    q_base = np.array([0.19, 0.0, 0.0, float(q_y[0]), float(q_y[1]), float(q_y[2]), float(q_y[3])], dtype=np.float32)
    qd_base = np.array([-1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    seed_qd = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    def _loss_at(z_val: float) -> float:
        s0, s1 = model.state(requires_grad=False), model.state(requires_grad=False)
        ctrl = model.control(requires_grad=False)
        q = q_base.copy()
        q[2] = z_val
        s0.joint_q.assign(q)
        s0.joint_qd.assign(qd_base)
        newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
        contacts = pipeline.contacts()
        pipeline.collide(s0, contacts)
        solver.step(s0, s1, ctrl, contacts, 1.0 / 60.0)
        return float(np.dot(s1.joint_qd.numpy(), seed_qd))

    eps = 2.0e-4
    fd_dz = (_loss_at(eps) - _loss_at(-eps)) / (2.0 * eps)

    s0, s1 = model.state(requires_grad=True), model.state(requires_grad=True)
    ctrl = model.control(requires_grad=True)
    s0.joint_q.assign(q_base)
    s0.joint_qd.assign(qd_base)
    newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
    contacts = pipeline.contacts()
    tape = wp.Tape()
    with tape:
        pipeline.collide(s0, contacts)
        solver.step(s0, s1, ctrl, contacts, 1.0 / 60.0)
    s1.joint_qd.grad.assign(seed_qd)
    tape.backward()
    wp.synchronize_device(device)
    analytic_dz = float(s0.joint_q.grad.numpy()[2])
    test.assertAlmostEqual(fd_dz, 0.0, delta=1.0e-3)
    test.assertAlmostEqual(analytic_dz, fd_dz, delta=1.0e-3)


def test_contact_geometry_capsule_plane_both_endpoints_fd(test, device):
    """Pitched capsule with both endpoints on a dynamic plane matches pitch FD in both shape orders."""
    for plane_first in (True, False):
        world = newton.ModelBuilder(up_axis=newton.Axis.Z)
        r = 0.1
        hh = 0.2
        pitch = 1.4
        # Place capsule so both endpoints carry active impulse (positive endpoint driven down by omega_y).
        cap_z = 0.065
        if plane_first:
            b_plane = world.add_body(
                xform=wp.transform((0.0, 0.0, 0.0), wp.quat_identity()),
                mass=10.0,
                inertia=wp.mat33(np.eye(3, dtype=np.float32)),
            )
            world.add_shape_plane(body=b_plane, width=0.0, length=0.0, cfg=newton.ModelBuilder.ShapeConfig(mu=0.3))
            b_cap = world.add_body(
                xform=wp.transform((0.0, 0.0, cap_z), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), pitch)),
                mass=1.0,
            )
            world.add_shape_capsule(b_cap, radius=r, half_height=hh, cfg=newton.ModelBuilder.ShapeConfig(mu=0.3))
            cap_q_off, cap_qd_off = 7, 6
        else:
            b_cap = world.add_body(
                xform=wp.transform((0.0, 0.0, cap_z), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), pitch)),
                mass=1.0,
            )
            world.add_shape_capsule(b_cap, radius=r, half_height=hh, cfg=newton.ModelBuilder.ShapeConfig(mu=0.3))
            b_plane = world.add_body(
                xform=wp.transform((0.0, 0.0, 0.0), wp.quat_identity()),
                mass=10.0,
                inertia=wp.mat33(np.eye(3, dtype=np.float32)),
            )
            world.add_shape_plane(body=b_plane, width=0.0, length=0.0, cfg=newton.ModelBuilder.ShapeConfig(mu=0.3))
            cap_q_off, cap_qd_off = 0, 0

        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        builder.replicate(world, 1)
        model = builder.finalize(device=device, requires_grad=True)
        pipeline = newton.CollisionPipeline(model, rigid_contact_max=64, deterministic=wp.DeterministicMode.RUN_TO_RUN)
        solver = SolverSteel(
            model,
            iterations=32,
            articulation_constraint_max=32,
            nesterov_momentum=False,
            contact_warmstart=False,
            friction_anchor_beta=0.0,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            differentiable=True,
            differentiable_options=DifferentiableOptions(
                pgs_adjoint="implicit",
                forward="production",
                implicit_regularization=0.0,
                contact_geometry_derivatives=True,
            ),
        )

        q0 = model.joint_q.numpy().copy()
        qd0 = np.zeros(12, dtype=np.float32)
        qd0[cap_qd_off + 2] = -4.0
        qd0[cap_qd_off + 4] = 5.0
        seed = np.zeros(12, dtype=np.float32)
        seed[cap_qd_off + 4] = 1.0  # omega_y of capsule

        def _step(q_in, tape=None, model=model, solver=solver, pipeline=pipeline, qd0=qd0):
            s0 = model.state(requires_grad=tape is not None)
            s1 = model.state(requires_grad=tape is not None)
            ctrl = model.control(requires_grad=tape is not None)
            s0.joint_q.assign(q_in)
            s0.joint_qd.assign(qd0)
            newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
            contacts = pipeline.contacts()
            pipeline.collide(s0, contacts)
            if tape is not None:
                with tape:
                    solver.step(s0, s1, ctrl, contacts, 1.0 / 60.0)
            else:
                solver.step(s0, s1, ctrl, contacts, 1.0 / 60.0)
            return s0, s1, int(contacts.rigid_contact_count.numpy()[0])

        eps = 1.0e-3
        qp, qm = q0.copy(), q0.copy()
        rot_p = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), pitch + eps)
        rot_m = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), pitch - eps)
        qp[cap_q_off + 3 : cap_q_off + 7] = [rot_p[0], rot_p[1], rot_p[2], rot_p[3]]
        qm[cap_q_off + 3 : cap_q_off + 7] = [rot_m[0], rot_m[1], rot_m[2], rot_m[3]]
        dq_vec = (qp - qm) / (2.0 * eps)

        tape = wp.Tape()
        s0, s1, n_contacts = _step(q0, tape=tape)
        test.assertGreaterEqual(
            n_contacts, 2, f"Expected both capsule endpoints contacting (plane_first={plane_first})"
        )
        s1.joint_qd.grad.assign(seed)
        tape.backward()
        wp.synchronize_device(device)
        ad_pitch = float(np.dot(s0.joint_q.grad.numpy(), dq_vec))

        _, sp, _ = _step(qp)
        _, sm, _ = _step(qm)
        fd_pitch = float(np.dot(seed, sp.joint_qd.numpy() - sm.joint_qd.numpy()) / (2.0 * eps))
        test.assertGreater(abs(fd_pitch), 0.1, f"Expected nonzero pitch sensitivity, got {fd_pitch}")
        test.assertLess(
            abs(ad_pitch - fd_pitch) / abs(fd_pitch),
            1.0e-3,
            f"Capsule-plane both-endpoints pitch AD {ad_pitch:.5f} vs FD {fd_pitch:.5f} (plane_first={plane_first})",
        )


def test_implicit_least_squares_diagnostic_flag(test, device):
    """4-corner redundant contact system sets IMPLICIT_LEAST_SQUARES only for an incompatible seed."""

    # 4 coplanar corners at (+-1, +-1): J has rank 3 with nullspace [1, -1, -1, 1].
    L_4corner = np.array(
        [
            [1.0, -1.0, -1.0, 0.0],
            [1.0, 1.0, -1.0, 0.0],
            [1.0, -1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    C_4corner = L_4corner @ L_4corner.T

    def _arr(data, dtype=wp.float32, grad=False):
        return wp.array(
            np.asarray(data, dtype=np.float32 if dtype == wp.float32 else np.int32),
            dtype=dtype,
            device=device,
            requires_grad=grad,
        )

    def _zeros(shape, dtype=wp.float32, grad=False):
        return wp.zeros(shape, dtype=dtype, device=device, requires_grad=grad)

    def _run(seed_vec, tiled):
        n = 4
        step = object.__new__(DifferentiableStep)
        step.solver = SimpleNamespace(
            model=SimpleNamespace(device=device),
            _world_count=1,
            _size_groups=[n],
            _n_arts_by_size={n: 1},
            _group_to_art={n: _arr([0], wp.int32)},
            _art_to_world=_arr([0], wp.int32),
            _iterations=1,
            _regularization_enabled=False,
            _contact_torsion_enabled=False,
            _friction_patch_ellipsoid=False,
            _friction_anchors_enabled=False,
        )
        step.world_groups_by_size = {n: (_arr([0, 1], wp.int32), _arr([0], wp.int32))}
        step._mf_implicit_scratch = None
        step.implicit_regularization = 0.0
        step.implicit_slide_tolerance = 1.0e-3
        step.implicit_refinement = 0
        step.world_diagnostics = True
        step.production_forward = True
        step._tiled_sweeps = tiled
        step.implicit_status = _zeros(2, wp.int32)
        step.implicit_rank_deficient = _zeros(2, wp.int32)

        diag_flags = _zeros(1, wp.int32)
        diag_err = _zeros(1, wp.float32)
        diag = SimpleNamespace(flags=diag_flags, implicit_error=diag_err, implicit_gmres_residual=_zeros(1))

        lam = _arr(np.ones((1, n), dtype=np.float32), grad=True)
        c = SimpleNamespace(
            rows=n,
            J={n: _arr(L_4corner[None], grad=True)},
            Y={n: _arr(L_4corner[None], grad=True)},
            diag=_arr(np.diag(C_4corner)[None], grad=True),
            diag_raw=_arr(np.diag(C_4corner)[None]),
            impulses=[None, lam],
            row_type=_arr(np.full((1, n), PGS_CONSTRAINT_TYPE_MIMIC, dtype=np.int32), wp.int32),
            row_parent=_zeros((1, n), wp.int32),
            row_mu=_zeros((1, n)),
            torsion_group=_zeros((1, n), wp.int32),
            torsion_radius=_zeros((1, n)),
            ring=_zeros((1, n), wp.int32),
        )
        rhs = _arr(np.zeros((1, n), dtype=np.float32), grad=True)
        count = _arr([n], wp.int32)
        row_w = _zeros((1, n))
        buf = SimpleNamespace(diagnostics=lambda: diag)

        tape = wp.Tape()
        with tape:
            step._record_implicit_adjoint(buf, c, count, rhs, row_w)
        lam.grad.assign(np.asarray(seed_vec, dtype=np.float32)[None])
        tape.backward()
        wp.synchronize_device(device)
        return (
            int(diag_flags.numpy()[0]),
            step.implicit_status.numpy().tolist(),
            step.implicit_rank_deficient.numpy().tolist(),
            -rhs.grad.numpy()[0].copy(),
        )

    tiled_modes = (False, True) if wp.get_device(device).is_cuda else (False,)
    for tiled in tiled_modes:
        # Consistent seeds (orthogonal to nullspace [1, -1, -1, 1]) must NOT set IMPLICIT_LEAST_SQUARES.
        for consistent_seed in ([1.0, 1.0, 1.0, 1.0], [1.0, -1.0, 1.0, -1.0]):
            flags, status, rd, u = _run(consistent_seed, tiled)
            test.assertEqual(status, [0, 0])
            test.assertEqual(rd, [1, 0])
            test.assertEqual(flags & DifferentiableDiagnostics.IMPLICIT_LEAST_SQUARES, 0)
            test.assertTrue(np.all(np.isfinite(u)))

        # Incompatible seed in the nullspace [1, -1, -1, 1] MUST set IMPLICIT_LEAST_SQUARES.
        flags, status, rd, u = _run([1.0, -1.0, -1.0, 1.0], tiled)
        test.assertEqual(status, [0, 0])
        test.assertEqual(rd, [1, 1])
        test.assertEqual(
            flags & DifferentiableDiagnostics.IMPLICIT_LEAST_SQUARES,
            DifferentiableDiagnostics.IMPLICIT_LEAST_SQUARES,
        )
        test.assertTrue(np.all(np.isfinite(u)))


def test_contact_geometry_box_plane_model_enabled(test, device):
    """contact_geometry_derivatives defaults to False; box-plane models use it (box corner witnesses follow the box's
    shape_transform and shape_scale), and a model of single boxes without a plane skips it."""
    test.assertFalse(DifferentiableOptions().contact_geometry_derivatives)

    # 1. BOX-PLANE only (1 box per world + ground plane): enabled.
    w_bp = newton.ModelBuilder(up_axis=newton.Axis.Z)
    b = w_bp.add_body(xform=wp.transform((0.0, 0.0, 0.1), wp.quat_identity()), mass=1.0)
    w_bp.add_shape_box(b, hx=0.05, hy=0.05, hz=0.05)
    b_bp = newton.ModelBuilder(up_axis=newton.Axis.Z)
    b_bp.add_ground_plane()
    b_bp.replicate(w_bp, 4)
    m_bp = b_bp.finalize(device=device, requires_grad=True)
    s_bp = SolverSteel(
        m_bp,
        differentiable=True,
        differentiable_options=DifferentiableOptions(
            pgs_adjoint="implicit", forward="production", contact_geometry_derivatives=True
        ),
    )
    test.assertTrue(s_bp._differentiable_step.contact_geometry_derivatives)

    # 1b. One box per world and no plane: no supported pair, skipped.
    w_b = newton.ModelBuilder(up_axis=newton.Axis.Z)
    b = w_b.add_body(xform=wp.transform((0.0, 0.0, 0.1), wp.quat_identity()), mass=1.0)
    w_b.add_shape_box(b, hx=0.05, hy=0.05, hz=0.05)
    b_b = newton.ModelBuilder(up_axis=newton.Axis.Z)
    b_b.replicate(w_b, 4)
    m_b = b_b.finalize(device=device, requires_grad=True)
    s_b = SolverSteel(
        m_b,
        differentiable=True,
        differentiable_options=DifferentiableOptions(
            pgs_adjoint="implicit", forward="production", contact_geometry_derivatives=True
        ),
    )
    test.assertFalse(s_b._differentiable_step.contact_geometry_derivatives)

    # 2. Two boxes in the same world: stays enabled when requested.
    w_bb = newton.ModelBuilder(up_axis=newton.Axis.Z)
    b0 = w_bb.add_body(xform=wp.transform((0.0, 0.0, 0.1), wp.quat_identity()), mass=1.0)
    w_bb.add_shape_box(b0, hx=0.05, hy=0.05, hz=0.05)
    b1 = w_bb.add_body(xform=wp.transform((0.0, 0.0, 0.25), wp.quat_identity()), mass=1.0)
    w_bb.add_shape_box(b1, hx=0.05, hy=0.05, hz=0.05)
    b_bb = newton.ModelBuilder(up_axis=newton.Axis.Z)
    b_bb.add_ground_plane()
    b_bb.replicate(w_bb, 2)
    m_bb = b_bb.finalize(device=device, requires_grad=True)
    s_bb = SolverSteel(
        m_bb,
        differentiable=True,
        differentiable_options=DifferentiableOptions(
            pgs_adjoint="implicit", forward="production", contact_geometry_derivatives=True
        ),
    )
    test.assertTrue(s_bb._differentiable_step.contact_geometry_derivatives)


def _box_pair_solver(model, geom_deriv):
    return SolverSteel(
        model,
        iterations=32,
        articulation_constraint_max=32,
        nesterov_momentum=False,
        contact_warmstart=False,
        friction_anchor_beta=0.0,
        deterministic=wp.DeterministicMode.RUN_TO_RUN,
        differentiable=True,
        differentiable_options=DifferentiableOptions(
            pgs_adjoint="implicit",
            forward="production",
            implicit_regularization=0.0,
            contact_geometry_derivatives=geom_deriv,
        ),
    )


def _run_box_on_box_tilt_derivatives(test, device, bottom_tilt, top_tilt, bottom_half, top_half):
    """One step of a dynamic box dropped on a dynamic box; return AD (geometry on/off) and FD of both tilts.

    Both boxes turn about Y. The seed loss is a fixed random weighting of every output velocity. Gravity is off,
    so only the contact acts on the bodies.
    """
    eps = 1.0e-3
    axis = wp.vec3(0.0, 1.0, 0.0)

    def quat(angle):
        q = wp.quat_from_axis_angle(axis, float(angle))
        return np.array([q[0], q[1], q[2], q[3]], dtype=np.float32)

    world = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, 0.0))
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5)
    q_bottom = wp.quat_from_axis_angle(axis, float(bottom_tilt))
    n_bottom = np.array(wp.quat_rotate(q_bottom, wp.vec3(0.0, 0.0, 1.0)))
    center_bottom = np.array([0.0, 0.0, 0.5])
    # Top box resting on the bottom box's top face with 1 mm of overlap at its centre.
    center_top = center_bottom + (0.05 + 0.05 - 1.0e-3) * n_bottom
    b0 = world.add_body(xform=wp.transform(wp.vec3(*center_bottom), q_bottom), mass=5.0)
    world.add_shape_box(b0, hx=bottom_half[0], hy=bottom_half[1], hz=0.05, cfg=cfg)
    b1 = world.add_body(
        xform=wp.transform(wp.vec3(*center_top), wp.quat_from_axis_angle(axis, float(top_tilt))), mass=1.0
    )
    world.add_shape_box(b1, hx=top_half[0], hy=top_half[1], hz=0.05, cfg=cfg)
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, 0.0))
    builder.replicate(world, 1)
    model = builder.finalize(device=device, requires_grad=True)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64, deterministic=wp.DeterministicMode.RUN_TO_RUN)

    q0 = model.joint_q.numpy().copy()
    qd0 = np.zeros(12, dtype=np.float32)
    qd0[8] = -1.0
    seed = np.random.default_rng(3).normal(size=12).astype(np.float32)

    def _step(solver, q_in, tape=None):
        s0 = model.state(requires_grad=tape is not None)
        s1 = model.state(requires_grad=tape is not None)
        ctrl = model.control(requires_grad=tape is not None)
        s0.joint_q.assign(q_in)
        s0.joint_qd.assign(qd0)
        newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
        contacts = pipeline.contacts()
        pipeline.collide(s0, contacts)
        if tape is not None:
            with tape:
                solver.step(s0, s1, ctrl, contacts, 1.0 / 120.0)
        else:
            solver.step(s0, s1, ctrl, contacts, 1.0 / 120.0)
        return s0, s1

    tilts = {"bottom": (0, bottom_tilt), "top": (7, top_tilt)}
    ad = {}
    for geom_deriv in (True, False):
        solver = _box_pair_solver(model, geom_deriv)
        tape = wp.Tape()
        s0, s1 = _step(solver, q0, tape=tape)
        s1.joint_qd.grad.assign(seed)
        tape.backward()
        wp.synchronize_device(device)
        grad_q = s0.joint_q.grad.numpy()
        test.assertTrue(np.all(np.isfinite(grad_q)))
        for name, (offset, angle) in tilts.items():
            dq = np.zeros_like(q0)
            dq[offset + 3 : offset + 7] = (quat(angle + eps) - quat(angle - eps)) / (2.0 * eps)
            ad[name, geom_deriv] = float(np.dot(grad_q, dq))
    solver = _box_pair_solver(model, True)
    fd = {}
    for name, (offset, angle) in tilts.items():
        qp, qm = q0.copy(), q0.copy()
        qp[offset + 3 : offset + 7] = quat(angle + eps)
        qm[offset + 3 : offset + 7] = quat(angle - eps)
        _, sp = _step(solver, qp)
        _, sm = _step(solver, qm)
        fd[name] = float(np.dot(seed, sp.joint_qd.numpy() - sm.joint_qd.numpy()) / (2.0 * eps))
    return ad, fd


def test_contact_geometry_box_on_box_reference_face_fd(test, device):
    """A dynamic box on a dynamic box turns the normal with the face the collider used as the reference face.

    The bottom box is tilted -1.5 deg and the top box +0.7 deg. Both faces pass the alignment gate, and the collider
    clips against the bottom box's face, so the contact normal is exactly that face normal. The contact points sit
    nearer the top box's corners than the bottom box's, which is where a corner-closeness choice picks the wrong
    face.
    """
    ad, fd = _run_box_on_box_tilt_derivatives(
        test, device, np.radians(-1.5), np.radians(0.7), bottom_half=(0.06, 0.06), top_half=(0.05, 0.08)
    )
    for name in ("bottom", "top"):
        test.assertGreater(abs(fd[name]), 1.0, f"{name}: expected a strong tilt sensitivity, got fd={fd[name]}")
        err_on = abs(ad[name, True] - fd[name])
        err_off = abs(ad[name, False] - fd[name])
        test.assertLess(
            err_on / abs(fd[name]),
            0.02,
            f"{name} tilt: geometry AD {ad[name, True]} vs FD {fd[name]} (off {ad[name, False]})",
        )
        test.assertLess(err_on, 0.2 * err_off, f"{name} tilt: geometry AD should beat AD without it vs FD {fd[name]}")


def test_contact_geometry_box_face_tie_freezes_normal(test, device):
    """Two parallel box faces tie as reference face: the normal is not differentiated, as with the option off.

    Where the faces of both dynamic boxes line up equally with the contact normal, the collider's choice flips under
    any small tilt, so the normal is a max over two faces. Turning it with either box (per contact) is not a
    derivative of the forward map.
    """
    ad, _ = _run_box_on_box_tilt_derivatives(test, device, 0.0, 0.0, bottom_half=(0.2, 0.2), top_half=(0.05, 0.05))
    for name in ("bottom", "top"):
        test.assertAlmostEqual(
            ad[name, True], ad[name, False], delta=1.0e-5 * max(1.0, abs(ad[name, False])), msg=f"{name} tilt"
        )


def _pinch_lift_world():
    """Two prismatic fingers on a lift close on a box on the ground, then lift it (one world, no ground plane)."""
    b = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    fcfg = newton.ModelBuilder.ShapeConfig(mu=0.8, restitution=0.0)
    lift = b.add_link(mass=0.5, inertia=wp.mat33(np.eye(3) * 1e-3))
    left = b.add_link(mass=0.1, inertia=wp.mat33(np.eye(3) * 1e-4))
    right = b.add_link(mass=0.1, inertia=wp.mat33(np.eye(3) * 1e-4))
    b.add_shape_box(
        left, xform=wp.transform(wp.vec3(-0.06, 0.0, 0.035), wp.quat_identity()), hx=0.01, hy=0.02, hz=0.025, cfg=fcfg
    )
    b.add_shape_box(
        right, xform=wp.transform(wp.vec3(0.06, 0.0, 0.035), wp.quat_identity()), hx=0.01, hy=0.02, hz=0.025, cfg=fcfg
    )
    joints = [
        b.add_joint_prismatic(-1, lift, axis=(0.0, 0.0, 1.0), target_ke=2000.0, target_kd=100.0, armature=0.01),
        b.add_joint_prismatic(lift, left, axis=(1.0, 0.0, 0.0), target_ke=500.0, target_kd=10.0, armature=0.01),
        b.add_joint_prismatic(lift, right, axis=(1.0, 0.0, 0.0), target_ke=500.0, target_kd=10.0, armature=0.01),
    ]
    b.add_articulation(joints)
    box = b.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.03), wp.quat_identity()), mass=0.2)
    b.add_shape_box(box, hx=0.03, hy=0.03, hz=0.03, cfg=fcfg)
    return b


def _check_lifted_pinch(test, device, rows, options):
    """Run the lifted pinch on the given seed-11 noise rows; check gradient norms and central FD of the lift."""
    steps, lift_step, eps = 110, 60, 1.0e-3
    directions = {"lift_target": {0: 1.0}, "squeeze": {1: 1.0, 2: -1.0}}
    # World layout: the noised bases first, then (+eps, -eps) of every direction for every base.
    slots = [(r, None, 0.0) for r in rows]
    slots += [(r, d, s) for r in rows for d in directions for s in (1.0, -1.0)]
    worlds = len(slots)

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    builder.replicate(_pinch_lift_world(), worlds)
    builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.8, restitution=0.0))
    model = builder.finalize(device=device, requires_grad=True)
    model.rigid_contact_max = 48 * worlds
    solver = SolverSteel(
        model,
        iterations=64,
        articulation_constraint_max=96,
        deterministic=wp.DeterministicMode.RUN_TO_RUN,
        differentiable=True,
        differentiable_options=options,
    )
    pipeline = newton.CollisionPipeline(
        model, rigid_contact_max=48 * worlds, deterministic=wp.DeterministicMode.RUN_TO_RUN
    )
    contacts = pipeline.contacts()
    nq = model.joint_coord_count // worlds
    nqd = model.joint_dof_count // worlds

    # Position noise on the prismatic joints and the box position (not its quaternion), velocity noise everywhere.
    rng = np.random.default_rng(11)
    mask = np.ones(nq)
    mask[6:10] = 0.0
    q_noise = rng.normal(size=(64, nq)) * 2.0e-3 * mask
    qd_noise = rng.normal(size=(64, nqd)) * 1.0e-2
    q_base = model.joint_q.numpy().reshape(worlds, nq)[0].astype(np.float64)
    q_init = np.stack([q_base + q_noise[r] for r, _, _ in slots]).astype(np.float32)
    qd_init = np.stack([qd_noise[r] for r, _, _ in slots]).astype(np.float32)

    ctrl_close = model.control()
    ctrl_lift = model.control(requires_grad=True)
    close_target = ctrl_close.joint_target_q.numpy().reshape(worlds, -1).astype(np.float64)
    close_target[:, 1], close_target[:, 2] = 0.03, -0.03
    lift_target = close_target.copy()
    lift_target[:, 0] = 0.1
    for w, (_, d, s) in enumerate(slots):
        for i, v in (directions[d] if d else {}).items():
            lift_target[w, i] += s * eps * v
    ctrl_close.joint_target_q.assign(close_target.reshape(-1).astype(np.float32))
    ctrl_lift.joint_target_q.assign(lift_target.reshape(-1).astype(np.float32))

    loss_q = np.zeros((worlds, nq), np.float32)
    loss_q[:, 5], loss_q[:, 3] = 1.0, 0.5  # box z + 0.5 box x

    states = [model.state(requires_grad=True) for _ in range(steps + 1)]
    solver.reset(states[0])
    states[0].joint_q.assign(q_init.reshape(-1))
    states[0].joint_qd.assign(qd_init.reshape(-1))
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    tape = wp.Tape()
    for k in range(steps):
        pipeline.collide(states[k], contacts)
        with tape:
            solver.step(states[k], states[k + 1], ctrl_lift if k >= lift_step else ctrl_close, contacts, 1.0 / 120.0)
    final_q = states[steps].joint_q.numpy().reshape(worlds, nq).astype(np.float64)
    losses = (final_q * loss_q).sum(1)
    tape.backward(
        grads={
            states[steps].joint_q: wp.array(loss_q.reshape(-1), device=device),
            states[steps].joint_qd: wp.zeros(worlds * nqd, dtype=wp.float32, device=device),
        }
    )
    wp.synchronize_device(device)
    grad_init = np.concatenate(
        [states[0].joint_q.grad.numpy().reshape(worlds, nq), states[0].joint_qd.grad.numpy().reshape(worlds, nqd)], 1
    )
    grad_target = ctrl_lift.joint_target_q.grad.numpy().reshape(worlds, -1)

    for w, r in enumerate(rows):
        norm = float(np.linalg.norm(grad_init[w]))
        test.assertTrue(np.isfinite(norm) and norm < 1.0e3, f"world {r}: initial-state gradient norm {norm}")
        for d, comp in directions.items():
            ad = sum(grad_target[w, i] * v for i, v in comp.items())
            plus = slots.index((r, d, 1.0))
            minus = slots.index((r, d, -1.0))
            fd = (losses[plus] - losses[minus]) / (2.0 * eps)
            test.assertLess(abs(ad - fd), 0.25 * abs(fd), f"world {r} {d}: AD {ad} vs FD {fd}")


def test_contact_geometry_lifted_pinch_face_owner(test, device):
    """Geometry derivatives through a lifted box-box pinch stay finite and match central FD.

    The box tilts about 1 deg in the fingers. For one finger the collider keeps the finger face as reference face
    (normal exactly along world x) while the box face is 0.06-0.13 deg off; both pass the alignment gate. Turning the
    normal with the box face then disagrees with the forward and the adjoint grows about 10x per held step (rows 22
    and 38 of a seed-11 noise draw, undamped backward). Faces this close to parallel must also not turn the normal
    with the default backward damping: turning it with the closer face there still grows the adjoint (rows 9 and 14).
    """
    _check_lifted_pinch(
        test, device, (22, 38), DifferentiableOptions(contact_geometry_derivatives=True, implicit_regularization=0.0)
    )
    _check_lifted_pinch(test, device, (9, 14), DifferentiableOptions(contact_geometry_derivatives=True))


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
add_function_test(
    TestSteelDifferentiableImplicitMF,
    "test_matrix_free_gmres_unconverged_poisons_gradients",
    test_matrix_free_gmres_unconverged_poisons_gradients,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableImplicitMF,
    "test_matrix_free_gmres_residual_diagnostic",
    test_matrix_free_gmres_residual_diagnostic,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableImplicitMF,
    "test_gmres_tower_residual_floor_is_the_error_estimate",
    test_gmres_tower_residual_floor_is_the_error_estimate,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableImplicitMF,
    "test_matrix_free_three_size_groups_production",
    test_matrix_free_three_size_groups_production,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableImplicitMF,
    "test_matrix_free_vlim_65_rows_no_truncation",
    test_matrix_free_vlim_65_rows_no_truncation,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableImplicitMF,
    "test_matrix_free_gmres_refinement_and_error",
    test_matrix_free_gmres_refinement_and_error,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableImplicitMF,
    "test_matrix_free_gmres_unconverged_correction_poisons_gradients",
    test_matrix_free_gmres_unconverged_correction_poisons_gradients,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableImplicitMF,
    "test_matrix_free_non_contact_rows_sized_and_skipped",
    test_matrix_free_non_contact_rows_sized_and_skipped,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableImplicitMF,
    "test_matrix_free_shared_row_grad_pool_multistep_replay",
    test_matrix_free_shared_row_grad_pool_multistep_replay,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableImplicitMF,
    "test_matrix_free_qr_redundant_rows_min_norm_no_damping",
    test_matrix_free_qr_redundant_rows_min_norm_no_damping,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableImplicitMF,
    "test_matrix_free_qr_redundant_box_contacts_no_damping",
    test_matrix_free_qr_redundant_box_contacts_no_damping,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableImplicitMF,
    "test_matrix_free_runtime_joint_limit_edits",
    test_matrix_free_runtime_joint_limit_edits,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableImplicitMF,
    "test_matrix_free_scratch_grows_after_contact_free_step",
    test_matrix_free_scratch_grows_after_contact_free_step,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableImplicitMF,
    "test_matrix_free_friction_pair_first_zero_diag_residual",
    test_matrix_free_friction_pair_first_zero_diag_residual,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableImplicitMF,
    "test_matrix_free_contact_spin_residual_matches_dense",
    test_matrix_free_contact_spin_residual_matches_dense,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableImplicitMF,
    "test_contact_geometry_turning_sphere_pair_fd",
    test_contact_geometry_turning_sphere_pair_fd,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableImplicitMF,
    "test_contact_geometry_rolling_capsule_plane_fd",
    test_contact_geometry_rolling_capsule_plane_fd,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableImplicitMF,
    "test_contact_geometry_box_box_turning_face_fd",
    test_contact_geometry_box_box_turning_face_fd,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableImplicitMF,
    "test_contact_geometry_box_convex_mesh_turning_face_fd",
    test_contact_geometry_box_convex_mesh_turning_face_fd,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableImplicitMF,
    "test_contact_geometry_box_box_face_to_edge_switch_fd",
    test_contact_geometry_box_box_face_to_edge_switch_fd,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableImplicitMF,
    "test_contact_geometry_capsule_side_axial_fd",
    test_contact_geometry_capsule_side_axial_fd,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableImplicitMF,
    "test_matrix_free_qr_incompatible_rhs_and_near_threshold",
    test_matrix_free_qr_incompatible_rhs_and_near_threshold,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableImplicitMF,
    "test_contact_geometry_short_capsule_side_fd",
    test_contact_geometry_short_capsule_side_fd,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableImplicitMF,
    "test_contact_geometry_capsule_capsule_endcap_fd",
    test_contact_geometry_capsule_capsule_endcap_fd,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableImplicitMF,
    "test_contact_geometry_box_ellipsoid_excluded_from_box_face",
    test_contact_geometry_box_ellipsoid_excluded_from_box_face,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableImplicitMF,
    "test_contact_geometry_capsule_plane_both_endpoints_fd",
    test_contact_geometry_capsule_plane_both_endpoints_fd,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableImplicitMF,
    "test_implicit_least_squares_diagnostic_flag",
    test_implicit_least_squares_diagnostic_flag,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableImplicitMF,
    "test_contact_geometry_box_plane_model_enabled",
    test_contact_geometry_box_plane_model_enabled,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableImplicitMF,
    "test_contact_geometry_box_on_box_reference_face_fd",
    test_contact_geometry_box_on_box_reference_face_fd,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableImplicitMF,
    "test_contact_geometry_box_face_tie_freezes_normal",
    test_contact_geometry_box_face_tie_freezes_normal,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableImplicitMF,
    "test_contact_geometry_lifted_pinch_face_owner",
    test_contact_geometry_lifted_pinch_face_owner,
    devices=devices,
)

if __name__ == "__main__":
    unittest.main(verbosity=2)
