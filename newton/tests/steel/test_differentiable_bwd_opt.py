# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Regression, parity, and finite-difference tests for Steel differentiable backward optimizations."""

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.steel import differentiable as steel_diff
from newton._src.solvers.steel import (
    differentiable_implicit_mf as implicit_mf,
)
from newton._src.solvers.steel import (
    differentiable_rows_adjoint as rows_adj,
)
from newton._src.solvers.steel.differentiable import DifferentiableOptions
from newton._src.solvers.steel.differentiable_implicit import ROW_ACTIVE, ROW_SPIN_SLIDE
from newton._src.solvers.steel.kernels import (
    PGS_CONSTRAINT_TYPE_CONTACT,
    PGS_CONSTRAINT_TYPE_FRICTION,
    PGS_CONSTRAINT_TYPE_TORSION,
)
from newton.solvers import SolverSteel
from newton.tests.unittest_utils import add_function_test, get_test_devices


def _build_multiworld_arm_box_model(device, worlds: int = 2, friction_mu: float = 0.6):
    """Build a multi-world scene with an articulated 2-link arm and a free box on a ground plane."""
    world = newton.ModelBuilder(up_axis=newton.Axis.Z)
    world.add_ground_plane()

    # Articulated 2-link arm (size group dof=2) pushing near a free box (size group dof=6).
    b_base = world.add_link(
        mass=1.0,
        inertia=wp.mat33(0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.01),
        xform=wp.transform((0.0, 0.0, 0.20), wp.quat_identity()),
    )
    j0 = world.add_joint_fixed(parent=-1, child=b_base)
    b_l1 = world.add_link(mass=1.0, xform=wp.transform((0.12, 0.0, 0.20), wp.quat_identity()))
    world.add_shape_capsule(b_l1, radius=0.03, half_height=0.08, cfg=newton.ModelBuilder.ShapeConfig(mu=friction_mu))
    j1 = world.add_joint_revolute(
        parent=b_base,
        child=b_l1,
        axis=(0.0, 1.0, 0.0),
        parent_xform=wp.transform((0.0, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform((-0.10, 0.0, 0.0), wp.quat_identity()),
        target_ke=80.0,
        target_kd=8.0,
    )
    b_l2 = world.add_link(mass=1.0, xform=wp.transform((0.24, 0.0, 0.08), wp.quat_identity()))
    world.add_shape_sphere(b_l2, radius=0.045, cfg=newton.ModelBuilder.ShapeConfig(mu=friction_mu))
    j2 = world.add_joint_revolute(
        parent=b_l1,
        child=b_l2,
        axis=(0.0, 1.0, 0.0),
        parent_xform=wp.transform((0.10, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform((-0.08, 0.0, 0.0), wp.quat_identity()),
        target_ke=80.0,
        target_kd=8.0,
    )
    world.add_articulation([j0, j1, j2])

    # Free box resting on the ground plane in contact with the arm tip.
    b_box = world.add_body(xform=wp.transform((0.28, 0.0, 0.055), wp.quat_identity()), mass=1.0)
    world.add_shape_box(b_box, hx=0.05, hy=0.05, hz=0.05, cfg=newton.ModelBuilder.ShapeConfig(mu=friction_mu))

    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.replicate(world, worlds)
    return builder.finalize(device=device, requires_grad=True)


def _run_implicit_grad(
    model,
    device,
    *,
    forward: str,
    friction_patches: bool = False,
    deterministic: wp.DeterministicMode = wp.DeterministicMode.NOT_GUARANTEED,
    compute_fd: bool = True,
    steps: int = 2,
):
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=512, deterministic=wp.DeterministicMode.RUN_TO_RUN)
    solver = SolverSteel(
        model,
        iterations=32,
        articulation_constraint_max=96,
        nesterov_momentum=False,
        contact_warmstart=False,
        friction_anchor_beta=0.1 if friction_patches else 0.0,
        deterministic=deterministic,
        differentiable=True,
        differentiable_options=DifferentiableOptions(
            pgs_adjoint="implicit",
            forward=forward,
            implicit_regularization=1e-2,
            contact_geometry_derivatives=False,
        ),
    )
    states = [model.state(requires_grad=True) for _ in range(steps + 1)]
    ctrl = model.control(requires_grad=True)
    rng = np.random.default_rng(11)
    qd0 = (rng.normal(scale=0.35, size=model.joint_dof_count)).astype(np.float32)
    target_q = model.joint_q.numpy().copy()
    states[0].joint_q.assign(model.joint_q)
    states[0].joint_qd.assign(qd0)
    ctrl.joint_target_q.assign(target_q)
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])

    # Run 4 settle steps into active contact so the taped window has active impulses.
    contacts = pipeline.contacts()
    for _ in range(4):
        pipeline.collide(states[0], contacts)
        solver.step(states[0], states[1], ctrl, contacts, 1.0 / 60.0)
        for name in ("joint_q", "joint_qd", "body_q", "body_qd"):
            wp.copy(getattr(states[0], name), getattr(states[1], name))

    q_init = states[0].joint_q.numpy().copy()
    qd_init = states[0].joint_qd.numpy().copy()
    w_qd = rng.normal(size=model.joint_dof_count).astype(np.float32)

    step_contacts = [pipeline.contacts() for _ in range(steps)]
    tape = wp.Tape()
    with tape:
        for k in range(steps):
            pipeline.collide(states[k], step_contacts[k])
            solver.step(states[k], states[k + 1], ctrl, step_contacts[k], 1.0 / 60.0)
    states[-1].joint_qd.grad.assign(w_qd)
    tape.backward()
    wp.synchronize_device(device)
    g_qd = states[0].joint_qd.grad.numpy().copy()
    g_tq = ctrl.joint_target_q.grad.numpy().copy()

    if not compute_fd:
        return solver, g_qd, g_tq, None, None

    # Finite-difference spot check on 3 representative DOFs (arm joint + box linear/angular).
    eps = 1e-4
    fd_indices = [0, 2, 4]
    fd_vals = []
    for idx in fd_indices:
        vals = []
        for sign in (+1.0, -1.0):
            s_cur = model.state()
            s_nxt = model.state()
            qd_p = qd_init.copy()
            qd_p[idx] += sign * eps
            s_cur.joint_q.assign(q_init)
            s_cur.joint_qd.assign(qd_p)
            newton.eval_fk(model, s_cur.joint_q, s_cur.joint_qd, s_cur)
            solver.reset(s_cur)
            c_fd = pipeline.contacts()
            for _ in range(steps):
                pipeline.collide(s_cur, c_fd)
                solver.step(s_cur, s_nxt, ctrl, c_fd, 1.0 / 60.0)
                s_cur, s_nxt = s_nxt, s_cur
            wp.synchronize_device(device)
            vals.append(float(np.dot(s_cur.joint_qd.numpy(), w_qd)))
        fd_vals.append((vals[0] - vals[1]) / (2.0 * eps))
    return (
        solver,
        g_qd,
        g_tq,
        np.array(fd_vals, dtype=np.float32),
        np.array([g_qd[i] for i in fd_indices], dtype=np.float32),
    )


def test_dense_contact_jacobian_custom_adjoint_matches_native_raw_grads(test, device):
    """Custom _dense_contact_jacobian_adj matches native recorded kernel on raw body_q/origin/S/patch grads."""
    model = _build_multiworld_arm_box_model(device, worlds=2)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=512, deterministic=wp.DeterministicMode.RUN_TO_RUN)
    rng = np.random.default_rng(17)

    for use_patches in (False, True):
        solver = SolverSteel(
            model,
            iterations=24,
            articulation_constraint_max=96,
            nesterov_momentum=False,
            contact_warmstart=False,
            friction_anchor_beta=0.1 if use_patches else 0.0,
            deterministic=wp.DeterministicMode.NOT_GUARANTEED,
            differentiable=True,
            differentiable_options=DifferentiableOptions(
                pgs_adjoint="implicit",
                forward="production",
                implicit_regularization=1e-2,
                contact_geometry_derivatives=False,
            ),
        )
        test.assertFalse(solver._ordered_rows)
        step_helper = solver._differentiable_step
        test.assertFalse(step_helper.contact_geometry_derivatives)

        s0 = model.state(requires_grad=True)
        s1 = model.state(requires_grad=True)
        ctrl = model.control(requires_grad=True)
        s0.joint_q.assign(model.joint_q)
        s0.joint_qd.assign(rng.normal(scale=0.35, size=model.joint_dof_count).astype(np.float32))
        ctrl.joint_target_q.assign(model.joint_q)
        newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
        contacts = pipeline.contacts()
        for _ in range(4):
            pipeline.collide(s0, contacts)
            solver.step(s0, s1, ctrl, contacts, 1.0 / 60.0)
            for name in ("joint_q", "joint_qd", "body_q", "body_qd"):
                wp.copy(getattr(s0, name), getattr(s1, name))

        # Populate live contact/patch buffers on s1 via one taped step.
        pipeline.collide(s0, contacts)
        tape_prep = wp.Tape()
        with tape_prep:
            solver.step(s0, s1, ctrl, contacts, 1.0 / 60.0)
        tape_prep.zero()

        b = s1._steel_differentiable_buffers
        c = b.contacts
        route = c.forward_route
        n_contacts = int(c.count.numpy()[0])
        test.assertGreater(n_contacts, 0)
        patches = bool(solver._friction_anchors_enabled and solver._friction_patches.view.enabled)
        test.assertEqual(patches, use_patches)

        pt0, pt1, nrm = c.point0, c.point1, c.normal
        # Compare native recorded _dense_contact_jacobian vs custom _dense_contact_jacobian_adj on raw grads.
        j_bars = {size: rng.normal(size=c.J[size].shape).astype(np.float32) for size in solver._size_groups}

        has_patch_grads = bool(
            patches and c.patch_view.point_a.grad is not None and c.patch_view.point_b.grad is not None
        )

        def _zero_raw_grads(buf, cb, zero_patch_grads):
            buf.body_q.grad.zero_()
            buf.articulation_origin.grad.zero_()
            buf.joint_S_s.grad.zero_()
            if zero_patch_grads:
                cb.patch_view.point_a.grad.zero_()
                cb.patch_view.point_b.grad.zero_()

        # 1) Native Warp tape backward of _dense_contact_jacobian.
        _zero_raw_grads(b, c, has_patch_grads)
        tape_nat = wp.Tape()
        for size in solver._size_groups:
            with tape_nat:
                wp.launch(
                    steel_diff._dense_contact_jacobian,
                    dim=(c.capacity, size),
                    inputs=[
                        c.count,
                        pt0,
                        pt1,
                        nrm,
                        c.shape0,
                        c.shape1,
                        c.margin0,
                        c.margin1,
                        route.slot,
                        route.art_a,
                        route.art_b,
                        route.path,
                        route.slots_needed,
                        size,
                        solver._articulation_response_dof_count,
                        solver._art_group_idx,
                        solver._articulation_dof_start,
                        b.articulation_origin,
                        step_helper.body_dof_chain,
                        b.joint_S_s,
                        model.shape_body,
                        b.body_q,
                        int(solver._contact_shared_anchor),
                        steel_diff.free_rigid_friction_modes(solver),
                        solver._free_rigid_mu_torsional,
                        solver._free_rigid_mu_rolling,
                        int(solver._contact_friction_shared_anchor),
                        int(patches),
                        c.patch_view.point_a if patches else c.patch_local_a,
                        c.patch_view.point_b if patches else c.patch_local_b,
                        c.patch_local_a,
                        c.patch_local_b,
                        c.patch_weight_a,
                        c.patch_location_map,
                        c.patch_q0,
                        c.patch_pressure,
                    ],
                    outputs=[c.J[size]],
                    device=device,
                    record_tape=True,
                )
        for size, jb in j_bars.items():
            c.J[size].grad.assign(jb)
        tape_nat.backward()
        wp.synchronize_device(device)
        bq_nat = b.body_q.grad.numpy().copy()
        orig_nat = b.articulation_origin.grad.numpy().copy()
        s_nat = b.joint_S_s.grad.numpy().copy()
        pa_nat = c.patch_view.point_a.grad.numpy().copy() if has_patch_grads else None
        pb_nat = c.patch_view.point_b.grad.numpy().copy() if has_patch_grads else None
        tape_nat.zero()

        # 2) Custom _dense_contact_jacobian_adj via _record_dense_contact_jacobian_adjoint.
        _zero_raw_grads(b, c, has_patch_grads)
        tape_cus = wp.Tape()
        with tape_cus:
            for size in solver._size_groups:
                step_helper._record_dense_contact_jacobian_adjoint(b, c, route, pt0, pt1, nrm, size, patches)
        for size, jb in j_bars.items():
            c.J[size].grad.assign(jb)
        tape_cus.backward()
        wp.synchronize_device(device)
        bq_cus = b.body_q.grad.numpy().copy()
        orig_cus = b.articulation_origin.grad.numpy().copy()
        s_cus = b.joint_S_s.grad.numpy().copy()
        pa_cus = c.patch_view.point_a.grad.numpy().copy() if has_patch_grads else None
        pb_cus = c.patch_view.point_b.grad.numpy().copy() if has_patch_grads else None
        tape_cus.zero()

        # Non-vacuous check: raw gradients are genuinely nonzero and match native to <1e-4.
        test.assertGreater(float(np.max(np.abs(bq_nat))), 1e-2)
        test.assertGreater(float(np.max(np.abs(orig_nat))), 1e-2)
        test.assertGreater(float(np.max(np.abs(s_nat))), 1e-2)
        test.assertLess(float(np.max(np.abs(bq_cus - bq_nat))), 1e-4)
        test.assertLess(float(np.max(np.abs(orig_cus - orig_nat))), 1e-4)
        test.assertLess(float(np.max(np.abs(s_cus - s_nat))), 1e-4)
        if has_patch_grads:
            test.assertGreater(float(np.max(np.abs(pa_nat))) + float(np.max(np.abs(pb_nat))), 1e-2)
            test.assertLess(float(np.max(np.abs(pa_cus - pa_nat))), 1e-4)
            test.assertLess(float(np.max(np.abs(pb_cus - pb_nat))), 1e-4)


def test_unordered_and_ordered_implicit_grad_fd(test, device):
    """Unordered (NOT_GUARANTEED, custom RHS/apply/J) routes match FD; the ordered (RUN_TO_RUN) route matches them."""
    model = _build_multiworld_arm_box_model(device, worlds=2)
    # Unordered path exercises custom RHS/apply/J adjoints with patches off and on.
    for use_patches in (False, True):
        solver_u, g_qd_u, g_tq_u, fd_vals, ana_vals = _run_implicit_grad(
            model,
            device,
            forward="production",
            friction_patches=use_patches,
            deterministic=wp.DeterministicMode.NOT_GUARANTEED,
            compute_fd=True,
        )
        test.assertFalse(solver_u._ordered_rows)
        test.assertTrue(np.all(np.isfinite(g_qd_u)))
        test.assertTrue(np.all(np.isfinite(g_tq_u)))
        rel_fd = float(np.linalg.norm(ana_vals - fd_vals) / (np.linalg.norm(fd_vals) + 1e-6))
        test.assertLess(rel_fd, 5e-2)

    # Ordered route parity check (no redundant FD). The reference is the unordered route on the same production
    # forward, not the mirrored forward: on CUDA the default step can solve the arm's rows with its articulation-local
    # kernels, whose impulses move the damped adjoint's bias (about 0.05 here; both match FD without damping).
    solver_o, g_qd_o, g_tq_o, _, _ = _run_implicit_grad(
        model,
        device,
        forward="production",
        friction_patches=False,
        deterministic=wp.DeterministicMode.RUN_TO_RUN,
        compute_fd=False,
    )
    _, g_qd_ref, g_tq_ref, _, _ = _run_implicit_grad(
        model,
        device,
        forward="production",
        friction_patches=False,
        deterministic=wp.DeterministicMode.NOT_GUARANTEED,
        compute_fd=False,
    )
    test.assertTrue(solver_o._ordered_rows)
    test.assertLess(float(np.max(np.abs(g_qd_o - g_qd_ref))), 5e-3)
    test.assertLess(float(np.max(np.abs(g_tq_o - g_tq_ref))), 5e-3)


def test_mf_classify_and_compact_tiled_parity(test, device):
    """Tiled prefix-sum compaction preserves ascending active-row order, counts, and inverse map across tiles."""
    if not wp.get_device(device).is_cuda:
        test.skipTest("tiled block compaction is CUDA-only")

    worlds, max_rows = 4, 192
    rng = np.random.default_rng(7)
    row_count_np = np.array([0, 64, 137, 192], dtype=np.int32)
    row_class_np = np.zeros((worlds, max_rows), dtype=np.int32)
    # World 0: 0 rows; World 1: sparse; World 2: random across 3 tiles; World 3: all active.
    row_class_np[1, [0, 31, 63]] = 1
    row_class_np[2, :137] = (rng.random(137) > 0.6).astype(np.int32)
    row_class_np[3, :192] = 1

    row_count = wp.array(row_count_np, dtype=wp.int32, device=device)
    row_class = wp.array(row_class_np, dtype=wp.int32, device=device)
    active_rows = wp.full((worlds, max_rows), -1, dtype=wp.int32, device=device)
    row_to_active = wp.full((worlds, max_rows), -1, dtype=wp.int32, device=device)
    active_count = wp.zeros(worlds, dtype=wp.int32, device=device)

    wp.launch(
        implicit_mf.mf_compact_active_rows_tiled,
        dim=(worlds, 64),
        block_dim=64,
        inputs=[row_count, row_class],
        outputs=[active_rows, row_to_active, active_count],
        device=device,
    )
    wp.synchronize_device(device)

    ac_out = active_count.numpy()
    ar_out = active_rows.numpy()
    r2a_out = row_to_active.numpy()
    for w in range(worlds):
        expected = np.flatnonzero(row_class_np[w, : row_count_np[w]] > 0).astype(np.int32)
        test.assertEqual(int(ac_out[w]), int(len(expected)))
        np.testing.assert_array_equal(ar_out[w, : len(expected)], expected)
        for pos, row_idx in enumerate(expected):
            test.assertEqual(int(r2a_out[w, row_idx]), pos)
        inactive = np.flatnonzero(row_class_np[w, : row_count_np[w]] == 0)
        for row_idx in inactive:
            test.assertEqual(int(r2a_out[w, row_idx]), -1)


def test_small_dense_solve_parity(test, device):
    """Check both substitutions, permuted DOF offsets, zero diagonals and additive adjoints."""
    rng = np.random.default_rng(77)
    for n in (16, 35, 48):
        groups = 3
        matrix = rng.normal(size=(groups, n, n)).astype(np.float32)
        lower = np.linalg.cholesky(matrix @ matrix.transpose(0, 2, 1) + np.eye(n) * 2).astype(np.float32)
        lower[1, n // 2, n // 2] = 0
        order = wp.array(np.array([1, 2, 0], dtype=np.int32), device=device)
        starts = wp.array(np.arange(groups, dtype=np.int32) * (n + 2), device=device)
        factor = wp.array(lower, device=device)
        shape = groups * (n + 2)
        rhs, grad = [wp.array(rng.normal(size=shape).astype(np.float32), device=device) for _ in range(2)]
        base = wp.full(shape, 3.0, dtype=float, device=device)
        actual = wp.clone(base)
        wp.launch(
            steel_diff._solve_dense,
            dim=groups,
            inputs=[factor, order, starts, n, rhs, wp.empty_like(rhs)],
            outputs=[base],
            device=device,
        )
        wp.launch(
            rows_adj.solve_small,
            dim=groups * 32,
            block_dim=32,
            inputs=[factor, rhs, None, order, starts, n],
            outputs=[None, None, None, None, actual],
            device=device,
        )
        np.testing.assert_array_equal(actual.numpy(), base.numpy())
        inputs = [factor, rhs, grad, order, starts, n]
        reference = [wp.zeros((groups, n), dtype=float, device=device) for _ in range(4)] + [wp.clone(base)]
        result = [wp.clone(v) for v in reference]
        wp.launch(rows_adj.dense_solve_adjoint_rows, dim=groups, inputs=inputs, outputs=reference, device=device)
        wp.launch(rows_adj.solve_small, dim=groups * 32, block_dim=32, inputs=inputs, outputs=result, device=device)
        for expected, got in zip(reference, result, strict=True):
            np.testing.assert_array_equal(got.numpy(), expected.numpy())


def test_hinv_jt_adjoint_sparse_y_bar_parity(test, device):
    """Early-skip of zero Y_bar rows zeroes U/Wt properly and matches exact analytical J_bar and L_bar."""
    n_arts, rows, n = 2, 16, 6
    rng = np.random.default_rng(19)
    L_np = np.zeros((n_arts, n, n), dtype=np.float32)
    for g in range(n_arts):
        A = rng.normal(size=(n, n)).astype(np.float32)
        H = A @ A.T + 2.0 * np.eye(n, dtype=np.float32)
        L_np[g] = np.linalg.cholesky(H).astype(np.float32)
    Y_np = rng.normal(size=(n_arts, rows, n)).astype(np.float32)
    Y_bar_np = np.zeros((n_arts, rows, n), dtype=np.float32)
    # Only 4 of 16 rows are nonzero; the rest must be skipped and zeroed in U/Wt.
    nz_rows = [1, 5, 9, 14]
    Y_bar_np[:, nz_rows, :] = rng.normal(size=(n_arts, len(nz_rows), n)).astype(np.float32)

    L_wp = wp.array(L_np, dtype=wp.float32, device=device)
    Y_wp = wp.array(Y_np, dtype=wp.float32, device=device)
    Y_bar_wp = wp.array(Y_bar_np, dtype=wp.float32, device=device)
    group_to_art = wp.array(np.arange(n_arts, dtype=np.int32), dtype=wp.int32, device=device)
    art_to_world = wp.array(np.arange(n_arts, dtype=np.int32), dtype=wp.int32, device=device)
    row_count = wp.array(np.full(n_arts, rows, dtype=np.int32), dtype=wp.int32, device=device)
    # Pre-fill U/Wt with non-zero sentinels to verify zero Y_bar rows still clear U/Wt.
    U_wp = wp.full((n_arts, rows, n), 99.0, dtype=wp.float32, device=device)
    Wt_wp = wp.full((n_arts, rows, n), -99.0, dtype=wp.float32, device=device)
    Z_wp = wp.zeros((n_arts, rows, n), dtype=wp.float32, device=device)
    J_bar_wp = wp.zeros((n_arts, rows, n), dtype=wp.float32, device=device)
    L_bar_wp = wp.zeros((n_arts, n, n), dtype=wp.float32, device=device)

    wp.launch(
        rows_adj.hinv_jt_adjoint_rows,
        dim=(n_arts, rows),
        inputs=[L_wp, Y_wp, Y_bar_wp, group_to_art, art_to_world, row_count, n],
        outputs=[U_wp, Wt_wp, Z_wp, J_bar_wp],
        device=device,
    )
    wp.launch(
        rows_adj.hinv_jt_adjoint_factor,
        dim=(n_arts, n, n),
        inputs=[Y_wp, U_wp, Wt_wp, Z_wp, group_to_art, art_to_world, row_count],
        outputs=[L_bar_wp],
        device=device,
    )
    wp.synchronize_device(device)

    J_bar_out = J_bar_wp.numpy()
    L_bar_out = L_bar_wp.numpy()
    for g in range(n_arts):
        Lg = L_np[g].astype(np.float64)
        L_bar_ref = np.zeros((n, n), dtype=np.float64)
        for r in range(rows):
            yb = Y_bar_np[g, r].astype(np.float64)
            y = Y_np[g, r].astype(np.float64)
            w = np.linalg.solve(Lg, yb)
            u = np.linalg.solve(Lg.T, w)
            z = Lg.T @ y
            test.assertLess(float(np.max(np.abs(J_bar_out[g, r] - u))), 1e-5)
            L_bar_ref -= np.outer(u, z) + np.outer(y, w)
        tril = np.tril(np.ones((n, n), dtype=bool))
        test.assertLess(float(np.max(np.abs(L_bar_out[g][tril] - L_bar_ref[tril]))), 1e-4)


def test_mf_compact_accum_c_symmetry_and_parity(test, device):
    """mf_compact_accum_C produces exact symmetric C_small matching sum_g J[g, act] @ Y[g, act]^T."""
    worlds, max_rows, compact_m = 3, 24, implicit_mf.COMPACT_MAX
    rng = np.random.default_rng(29)
    active_count_np = np.array([0, 7, 14], dtype=np.int32)
    unsupported_np = np.zeros(worlds, dtype=np.int32)
    active_rows_np = np.zeros((worlds, max_rows), dtype=np.int32)
    for w in range(worlds):
        if active_count_np[w] > 0:
            active_rows_np[w, : active_count_np[w]] = np.sort(
                rng.choice(max_rows, size=active_count_np[w], replace=False)
            )

    active_count = wp.array(active_count_np, dtype=wp.int32, device=device)
    unsupported = wp.array(unsupported_np, dtype=wp.int32, device=device)
    active_rows = wp.array(active_rows_np, dtype=wp.int32, device=device)
    C_small = wp.full((worlds, compact_m, compact_m), 7.0, dtype=wp.float32, device=device)

    # Accumulate across two size groups (dof=6 and dof=9) with SPD H_inv so J @ Y^T is symmetric.
    C_ref = np.zeros((worlds, compact_m, compact_m), dtype=np.float64)
    for g_idx, n_dofs in enumerate((6, 9)):
        J_np = rng.normal(size=(worlds, max_rows, n_dofs)).astype(np.float32)
        Y_np = np.zeros_like(J_np)
        for w in range(worlds):
            A = rng.normal(size=(n_dofs, n_dofs)).astype(np.float32)
            H_inv = (A @ A.T + np.eye(n_dofs, dtype=np.float32)).astype(np.float32)
            Y_np[w] = J_np[w] @ H_inv
            m = active_count_np[w]
            if m > 0:
                idx = active_rows_np[w, :m]
                C_ref[w, :m, :m] += J_np[w, idx].astype(np.float64) @ Y_np[w, idx].astype(np.float64).T

        wgs = wp.array(np.arange(worlds + 1, dtype=np.int32), dtype=wp.int32, device=device)
        wg = wp.array(np.arange(worlds, dtype=np.int32), dtype=wp.int32, device=device)
        wp.launch(
            implicit_mf.mf_compact_accum_C,
            dim=(worlds, compact_m),
            inputs=[
                wp.array(J_np, dtype=wp.float32, device=device),
                wp.array(Y_np, dtype=wp.float32, device=device),
                wgs,
                wg,
                active_count,
                unsupported,
                active_rows,
                n_dofs,
                1 if g_idx == 0 else 0,
            ],
            outputs=[C_small],
            device=device,
        )
    wp.synchronize_device(device)
    C_out = C_small.numpy()
    for w in range(worlds):
        m = active_count_np[w]
        if m == 0:
            continue
        sub = C_out[w, :m, :m]
        np.testing.assert_array_equal(sub, sub.T)
        test.assertLess(float(np.max(np.abs(sub - C_ref[w, :m, :m]))), 1e-4)


def test_mf_gmres_fused_large_active_graph_capture(test, device):
    """Fused large-active (>64 rows) GMRES backward inside CUDA graph matches eager implicit MF."""
    if not wp.get_device(device).is_cuda:
        test.skipTest("CUDA graph capture requires CUDA device")

    # 7 boxes + 2-link articulated arm -> >64 active contact rows across 2 size groups (dof=2 and dof=6).
    world = newton.ModelBuilder(up_axis=newton.Axis.Z)
    world.add_ground_plane()
    b_base = world.add_link(
        mass=1.0,
        inertia=wp.mat33(0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.01),
        xform=wp.transform((0.0, 0.30, 0.18), wp.quat_identity()),
    )
    j0 = world.add_joint_fixed(parent=-1, child=b_base)
    b_l1 = world.add_link(mass=1.0, xform=wp.transform((0.0, 0.30, 0.08), wp.quat_identity()))
    world.add_shape_sphere(b_l1, radius=0.04, cfg=newton.ModelBuilder.ShapeConfig(mu=0.6))
    j1 = world.add_joint_revolute(
        parent=b_base,
        child=b_l1,
        axis=(0.0, 1.0, 0.0),
        parent_xform=wp.transform((0.0, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform((0.0, 0.0, 0.10), wp.quat_identity()),
        target_ke=60.0,
        target_kd=6.0,
    )
    b_l2 = world.add_link(mass=1.0, xform=wp.transform((0.08, 0.30, 0.05), wp.quat_identity()))
    world.add_shape_sphere(b_l2, radius=0.045, cfg=newton.ModelBuilder.ShapeConfig(mu=0.6))
    j2 = world.add_joint_revolute(
        parent=b_l1,
        child=b_l2,
        axis=(0.0, 1.0, 0.0),
        parent_xform=wp.transform((0.08, 0.0, -0.03), wp.quat_identity()),
        child_xform=wp.transform((0.0, 0.0, 0.0), wp.quat_identity()),
        target_ke=60.0,
        target_kd=6.0,
    )
    world.add_articulation([j0, j1, j2])
    for i in range(14):
        x = (i - 6.5) * 0.16
        b = world.add_body(xform=wp.transform((x, 0.0, 0.05), wp.quat_identity()), mass=1.0)
        world.add_shape_box(b, hx=0.05, hy=0.05, hz=0.05, cfg=newton.ModelBuilder.ShapeConfig(mu=0.6))
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.replicate(world, 2)
    model = builder.finalize(device=device, requires_grad=True)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=1024, deterministic=wp.DeterministicMode.RUN_TO_RUN)

    solver = SolverSteel(
        model,
        iterations=32,
        articulation_constraint_max=256,
        nesterov_momentum=False,
        contact_warmstart=False,
        friction_anchor_beta=0.0,
        deterministic=wp.DeterministicMode.RUN_TO_RUN,
        differentiable=True,
        differentiable_options=DifferentiableOptions(
            pgs_adjoint="implicit",
            forward="production",
            implicit_regularization=1e-2,
        ),
    )
    test.assertEqual(len(solver._size_groups), 2)

    s_init = model.state()
    s_tmp = model.state()
    ctrl = model.control(requires_grad=True)
    rng = np.random.default_rng(31)
    qd0 = rng.normal(scale=0.15, size=model.joint_dof_count).astype(np.float32)
    s_init.joint_q.assign(model.joint_q)
    s_init.joint_qd.assign(qd0)
    newton.eval_fk(model, s_init.joint_q, s_init.joint_qd, s_init)
    c_settle = pipeline.contacts()
    for _ in range(6):
        pipeline.collide(s_init, c_settle)
        solver.step(s_init, s_tmp, ctrl, c_settle, 1.0 / 60.0)
        for name in ("joint_q", "joint_qd", "body_q", "body_qd"):
            wp.copy(getattr(s_init, name), getattr(s_tmp, name))

    w_qd = wp.array(rng.normal(size=model.joint_dof_count).astype(np.float32), device=device)

    # 1) Eager (uncaptured) forward + backward.
    s0_e = model.state(requires_grad=True)
    s1_e = model.state(requires_grad=True)
    for name in ("joint_q", "joint_qd", "body_q", "body_qd"):
        wp.copy(getattr(s0_e, name), getattr(s_init, name))
    c_e = pipeline.contacts()
    tape_e = wp.Tape()
    pipeline.collide(s0_e, c_e)
    with tape_e:
        solver.step(s0_e, s1_e, ctrl, c_e, 1.0 / 60.0)
    wp.copy(s1_e.joint_qd.grad, w_qd)
    tape_e.backward()
    wp.synchronize_device(device)
    g_qd_eager = s0_e.joint_qd.grad.numpy().copy()
    act_counts = solver._differentiable_step._mf_implicit_scratch["active_count"].numpy()
    test.assertTrue(
        np.all(act_counts > implicit_mf.COMPACT_MAX),
        f"Expected >{implicit_mf.COMPACT_MAX} active rows, got {act_counts}",
    )
    tape_e.zero()

    # 2) CUDA-graph-captured forward + backward (uses fused single-kernel GMRES).
    s0_g = model.state(requires_grad=True)
    s1_g = model.state(requires_grad=True)
    for name in ("joint_q", "joint_qd", "body_q", "body_qd"):
        wp.copy(getattr(s0_g, name), getattr(s_init, name))
    c_g = pipeline.contacts()
    # Warmup once before capture.
    tape_w = wp.Tape()
    pipeline.collide(s0_g, c_g)
    with tape_w:
        solver.step(s0_g, s1_g, ctrl, c_g, 1.0 / 60.0)
    wp.copy(s1_g.joint_qd.grad, w_qd)
    tape_w.backward()
    tape_w.zero()

    for name in ("joint_q", "joint_qd", "body_q", "body_qd"):
        wp.copy(getattr(s0_g, name), getattr(s_init, name))
    tape_g = wp.Tape()
    with wp.ScopedCapture(device=device) as cap_f:
        pipeline.collide(s0_g, c_g)
        with tape_g:
            solver.step(s0_g, s1_g, ctrl, c_g, 1.0 / 60.0)
    g_out = wp.zeros_like(s0_g.joint_qd)
    with wp.ScopedCapture(device=device) as cap_b:
        tape_g.backward()
        wp.copy(g_out, s0_g.joint_qd.grad)
        tape_g.zero()

    for name in ("joint_q", "joint_qd", "body_q", "body_qd"):
        wp.copy(getattr(s0_g, name), getattr(s_init, name))
    wp.capture_launch(cap_f.graph)
    wp.copy(s1_g.joint_qd.grad, w_qd)
    wp.capture_launch(cap_b.graph)
    wp.synchronize_device(device)
    g_qd_graph = g_out.numpy().copy()

    test.assertTrue(np.all(np.isfinite(g_qd_graph)))
    test.assertLess(float(np.max(np.abs(g_qd_graph - g_qd_eager))), 5e-4)


def test_shared_y_default_and_retain_y_per_step_opt_in(test, device):
    """Shared Y (default) and retain_y_per_step=True (opt-in) produce matching gradients with expected buffer sharing."""
    model = _build_multiworld_arm_box_model(device, worlds=2)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=512, deterministic=wp.DeterministicMode.RUN_TO_RUN)
    rng = np.random.default_rng(43)
    qd0 = rng.normal(scale=0.35, size=model.joint_dof_count).astype(np.float32)
    w_qd = rng.normal(size=model.joint_dof_count).astype(np.float32)

    def _run(retain_y: bool):
        solver = SolverSteel(
            model,
            iterations=24,
            articulation_constraint_max=96,
            nesterov_momentum=False,
            contact_warmstart=False,
            friction_anchor_beta=0.0,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            differentiable=True,
            differentiable_options=DifferentiableOptions(
                pgs_adjoint="implicit",
                forward="production",
                implicit_regularization=1e-2,
                retain_y_per_step=retain_y,
            ),
        )
        states = [model.state(requires_grad=True) for _ in range(4)]
        ctrl = model.control(requires_grad=True)
        states[0].joint_q.assign(model.joint_q)
        states[0].joint_qd.assign(qd0)
        newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
        step_contacts = [pipeline.contacts() for _ in range(3)]
        tape = wp.Tape()
        with tape:
            for k in range(3):
                pipeline.collide(states[k], step_contacts[k])
                solver.step(states[k], states[k + 1], ctrl, step_contacts[k], 1.0 / 60.0)
        states[-1].joint_qd.grad.assign(w_qd)
        tape.backward()
        wp.synchronize_device(device)
        bufs = [states[k]._steel_differentiable_buffers.contacts for k in (1, 2, 3)]
        return states[0].joint_qd.grad.numpy().copy(), bufs

    g_shared, bufs_shared = _run(retain_y=False)
    g_per_step, bufs_per_step = _run(retain_y=True)

    # Default (retain_y_per_step=False): single shared Y buffer across all steps.
    for b in bufs_shared:
        test.assertTrue(b.y_is_shared)
    for size in bufs_shared[0].Y:
        ptrs = {b.Y[size].ptr for b in bufs_shared}
        test.assertEqual(len(ptrs), 1)

    # Opt-in (retain_y_per_step=True): distinct per-step Y buffers.
    for b in bufs_per_step:
        test.assertFalse(b.y_is_shared)
    for size in bufs_per_step[0].Y:
        ptrs = {b.Y[size].ptr for b in bufs_per_step}
        test.assertEqual(len(ptrs), 3)

    test.assertTrue(np.all(np.isfinite(g_per_step)))
    test.assertLess(float(np.max(np.abs(g_per_step - g_shared))), 1e-5)


@wp.kernel
def _test_transform_point_fwd(
    xforms: wp.array[wp.transform],
    pts: wp.array[wp.vec3],
    out: wp.array[wp.vec3],
):
    i = wp.tid()
    out[i] = wp.transform_point(xforms[i], pts[i])


@wp.kernel
def _test_transform_point_custom_adj(
    xforms: wp.array[wp.transform],
    pts: wp.array[wp.vec3],
    d_out: wp.array[wp.vec3],
    out: wp.array[wp.transform],
):
    i = wp.tid()
    out[i] = steel_diff._transform_point_adj(xforms[i], pts[i], d_out[i])


def test_transform_point_adj_matches_warp_native(test, device):
    """_transform_point_adj matches Warp native transform_point backward on identity, unit, and non-unit quats."""
    q_unit = wp.quat_from_axis_angle(wp.normalize(wp.vec3(0.3, -0.7, 0.5)), 1.1)
    q_nonunit = wp.quat(q_unit[0] * 1.7, q_unit[1] * 1.7, q_unit[2] * 1.7, q_unit[3] * 1.7)
    xforms = [
        wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
        wp.transform(wp.vec3(0.2, -0.4, 0.7), q_unit),
        wp.transform(wp.vec3(-0.1, 0.5, 0.3), q_nonunit),
    ]
    pts = [wp.vec3(1.0, 0.0, 0.0), wp.vec3(0.4, -0.8, 0.2), wp.vec3(-0.5, 0.3, 0.9)]
    d_outs = [wp.vec3(1.0, 0.0, 0.0), wp.vec3(-0.2, 0.6, 0.5), wp.vec3(0.7, -0.1, 0.4)]

    q_wp = wp.array(xforms, dtype=wp.transform, device=device, requires_grad=True)
    v_wp = wp.array(pts, dtype=wp.vec3, device=device)
    d_wp = wp.array(d_outs, dtype=wp.vec3, device=device)
    y_wp = wp.zeros(3, dtype=wp.vec3, device=device, requires_grad=True)
    z_wp = wp.zeros(3, dtype=wp.transform, device=device)

    tape = wp.Tape()
    with tape:
        wp.launch(_test_transform_point_fwd, dim=3, inputs=[q_wp, v_wp], outputs=[y_wp], device=device)
    tape.backward(grads={y_wp: d_wp})
    wp.launch(_test_transform_point_custom_adj, dim=3, inputs=[q_wp, v_wp, d_wp], outputs=[z_wp], device=device)
    wp.synchronize_device(device)

    native = q_wp.grad.numpy()
    custom = z_wp.numpy()
    test.assertAlmostEqual(float(custom[0, 6]), 4.0, places=5)
    test.assertLess(float(np.max(np.abs(native - custom))), 1e-5)


def test_compact128_tier_handles_65_to_128_active_rows(test, device):
    """65..128-row worlds use the compact QR tier and match central FD."""
    test.assertGreaterEqual(int(implicit_mf.COMPACT_MAX), 128)
    b = newton.ModelBuilder()
    b.add_ground_plane()
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.3)
    for k in range(8):
        bd = b.add_body(xform=wp.transform(wp.vec3((k % 4) * 0.35, (k // 4) * 0.35, 0.049), wp.quat_identity()))
        b.add_shape_box(bd, hx=0.05, hy=0.05, hz=0.05, cfg=cfg)
    m = newton.ModelBuilder()
    m.replicate(b, 2)
    model = m.finalize(device=device, requires_grad=True)
    solver = SolverSteel(
        model,
        iterations=100,
        nesterov_momentum=False,
        contact_warmstart=False,
        friction_anchor_beta=0.0,
        deterministic=wp.DeterministicMode.RUN_TO_RUN,
        differentiable=True,
        differentiable_options=DifferentiableOptions(
            pgs_adjoint="implicit",
            forward="production",
            implicit_regularization=1e-4,
        ),
    )
    s0, s1 = model.state(), model.state()
    rng = np.random.default_rng(11)
    qd0 = rng.uniform(-0.2, 0.2, size=s0.joint_qd.numpy().shape).astype(np.float32)
    qd0[0::6] = 2.0
    qd0[2::6] = -0.5
    q0 = s0.joint_q.numpy().copy()
    s0.joint_q.assign(q0)
    s0.joint_qd.assign(qd0)
    newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
    ctl = model.control()
    pipeline = newton.CollisionPipeline(model, deterministic=wp.DeterministicMode.RUN_TO_RUN)
    contacts = pipeline.contacts()
    pipeline.collide(s0, contacts)
    w_np = rng.normal(size=s0.joint_qd.numpy().shape).astype(np.float32)
    w_wp = wp.array(w_np, dtype=wp.float32, device=device)

    tape = wp.Tape()
    with tape:
        solver.step(s0, s1, ctl, contacts, 0.01)
    wp.copy(s1.joint_qd.grad, w_wp)
    tape.backward()
    wp.synchronize_device(device)
    g_adj = s0.joint_qd.grad.numpy().copy()

    sc = solver._differentiable_step._mf_implicit_scratch
    ac = sc["active_count"].numpy()
    test.assertTrue(np.all((ac > 64) & (ac <= int(implicit_mf.COMPACT_MAX))), f"Expected 65..128 active rows, got {ac}")
    test.assertTrue(np.all(np.isfinite(g_adj)))

    eps = 1e-4
    fd_vals, adj_vals = [], []
    for dof in range(0, 48, 4):
        vals = []
        for sign in (+1.0, -1.0):
            sp, op = model.state(), model.state()
            qd_p = qd0.copy()
            qd_p[dof] += sign * eps
            sp.joint_q.assign(q0)
            sp.joint_qd.assign(qd_p)
            newton.eval_fk(model, sp.joint_q, sp.joint_qd, sp)
            solver.reset(sp)
            solver.step(sp, op, ctl, contacts, 0.01)
            wp.synchronize_device(device)
            vals.append(float(np.dot(op.joint_qd.numpy(), w_np)))
        fd_vals.append((vals[0] - vals[1]) / (2.0 * eps))
        adj_vals.append(float(g_adj[dof]))
    adj_v, fd_v = np.array(adj_vals), np.array(fd_vals)
    cos = float(np.dot(adj_v, fd_v) / (np.linalg.norm(adj_v) * np.linalg.norm(fd_v) + 1e-30))
    test.assertGreater(cos, 0.99, f"Compact-128 FD cosine too low: {cos}")


def test_contact_island_decoupling_fd_and_graph_capture(test, device):
    """Worlds with >128 active rows decouple into independent islands on compact QR, match FD, and capture cleanly."""
    b = newton.ModelBuilder()
    b.add_ground_plane()
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.3)
    for k in range(20):
        bd = b.add_body(xform=wp.transform(wp.vec3((k % 5) * 0.35, (k // 5) * 0.35, 0.049), wp.quat_identity()))
        b.add_shape_box(bd, hx=0.05, hy=0.05, hz=0.05, cfg=cfg)
    m = newton.ModelBuilder()
    m.replicate(b, 2)
    model = m.finalize(device=device, requires_grad=True)
    solver = SolverSteel(
        model,
        iterations=100,
        nesterov_momentum=False,
        contact_warmstart=False,
        friction_anchor_beta=0.0,
        deterministic=wp.DeterministicMode.RUN_TO_RUN,
        differentiable=True,
        differentiable_options=DifferentiableOptions(
            pgs_adjoint="implicit",
            forward="production",
            implicit_regularization=1e-4,
        ),
    )
    s0, s1 = model.state(), model.state()
    rng = np.random.default_rng(7)
    qd0 = rng.uniform(-0.2, 0.2, size=s0.joint_qd.numpy().shape).astype(np.float32)
    qd0[0::6] = 2.0
    qd0[2::6] = -0.5
    q0 = s0.joint_q.numpy().copy()
    s0.joint_q.assign(q0)
    s0.joint_qd.assign(qd0)
    newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
    ctl = model.control()
    pipeline = newton.CollisionPipeline(model, deterministic=wp.DeterministicMode.RUN_TO_RUN)
    contacts = pipeline.contacts()
    pipeline.collide(s0, contacts)
    w_np = rng.normal(size=s0.joint_qd.numpy().shape).astype(np.float32)
    w_wp = wp.array(w_np, dtype=wp.float32, device=device)

    tape = wp.Tape()
    with tape:
        solver.step(s0, s1, ctl, contacts, 0.01)
    wp.copy(s1.joint_qd.grad, w_wp)
    tape.backward()
    wp.synchronize_device(device)
    g_eager = s0.joint_qd.grad.numpy().copy()

    sc = solver._differentiable_step._mf_implicit_scratch
    test.assertIn("island_count", sc)
    ac = sc["active_count"].numpy()
    ic = sc["island_count"].numpy()
    gac = sc["gmres_active_count"].numpy()
    test.assertTrue(np.all(ac > int(implicit_mf.COMPACT_MAX)), f"Expected >128 active rows, got {ac}")
    test.assertTrue(np.all(ic == 20), f"Expected 20 islands, got {ic}")
    test.assertTrue(np.all(gac == 0), f"Expected 0 GMRES fallback, got {gac}")
    test.assertTrue(np.all(np.isfinite(g_eager)))

    eps = 1e-4
    fd_vals, adj_vals = [], []
    for dof in range(0, 120, 10):
        vals = []
        for sign in (+1.0, -1.0):
            sp, op = model.state(), model.state()
            qd_p = qd0.copy()
            qd_p[dof] += sign * eps
            sp.joint_q.assign(q0)
            sp.joint_qd.assign(qd_p)
            newton.eval_fk(model, sp.joint_q, sp.joint_qd, sp)
            solver.reset(sp)
            solver.step(sp, op, ctl, contacts, 0.01)
            wp.synchronize_device(device)
            vals.append(float(np.dot(op.joint_qd.numpy(), w_np)))
        fd_vals.append((vals[0] - vals[1]) / (2.0 * eps))
        adj_vals.append(float(g_eager[dof]))
    adj_v, fd_v = np.array(adj_vals), np.array(fd_vals)
    cos = float(np.dot(adj_v, fd_v) / (np.linalg.norm(adj_v) * np.linalg.norm(fd_v) + 1e-30))
    test.assertGreater(cos, 0.99, f"Split-world FD cosine too low: {cos}")

    if wp.get_device(device).is_cuda:
        s0_g, s1_g = model.state(requires_grad=True), model.state(requires_grad=True)
        s0_g.joint_q.assign(q0)
        s0_g.joint_qd.assign(qd0)
        newton.eval_fk(model, s0_g.joint_q, s0_g.joint_qd, s0_g)
        c_g = pipeline.contacts()
        tape_w = wp.Tape()
        pipeline.collide(s0_g, c_g)
        with tape_w:
            solver.step(s0_g, s1_g, ctl, c_g, 0.01)
        wp.copy(s1_g.joint_qd.grad, w_wp)
        tape_w.backward()
        tape_w.zero()

        s0_g.joint_q.assign(q0)
        s0_g.joint_qd.assign(qd0)
        newton.eval_fk(model, s0_g.joint_q, s0_g.joint_qd, s0_g)
        tape_g = wp.Tape()
        with wp.ScopedCapture(device=device) as cap_f:
            pipeline.collide(s0_g, c_g)
            with tape_g:
                solver.step(s0_g, s1_g, ctl, c_g, 0.01)
        g_out = wp.zeros_like(s0_g.joint_qd)
        with wp.ScopedCapture(device=device) as cap_b:
            tape_g.backward()
            wp.copy(g_out, s0_g.joint_qd.grad)
            tape_g.zero()

        s0_g.joint_q.assign(q0)
        s0_g.joint_qd.assign(qd0)
        newton.eval_fk(model, s0_g.joint_q, s0_g.joint_qd, s0_g)
        wp.capture_launch(cap_f.graph)
        wp.copy(s1_g.joint_qd.grad, w_wp)
        wp.capture_launch(cap_b.graph)
        wp.synchronize_device(device)
        g_graph = g_out.numpy().copy()
        test.assertTrue(np.all(np.isfinite(g_graph)))
        test.assertTrue(np.all(sc["gmres_active_count"].numpy() == 0))
        test.assertLess(float(np.max(np.abs(g_graph - g_eager))), 5e-4)


def test_contact_island_finalize_torsion_preserves_independent_islands(test, device):
    """Torsion spin rows must only union with contacts/friction referencing that spin row, never with -1 singletons."""
    m_act = int(implicit_mf.COMPACT_MAX) + 2  # 130 > COMPACT_MAX
    row_type_np = np.full((1, m_act), int(PGS_CONSTRAINT_TYPE_CONTACT), dtype=np.int32)
    row_parent_np = np.full((1, m_act), -1, dtype=np.int32)
    torsion_group_np = np.full((1, m_act), -1, dtype=np.int32)
    row_class_np = np.full((1, m_act), int(ROW_ACTIVE), dtype=np.int32)

    # Island 0 (size 2): torsion spin row 0 + contact normal row 1 with torsion_group[1] == 0.
    row_type_np[0, 0] = int(PGS_CONSTRAINT_TYPE_TORSION)
    row_class_np[0, 0] = int(ROW_SPIN_SLIDE)
    torsion_group_np[0, 1] = 0

    # Island 1 (size 3): torsion spin row 2 + contact normal row 3 + friction row 4 (parent=3).
    row_type_np[0, 2] = int(PGS_CONSTRAINT_TYPE_TORSION)
    row_class_np[0, 2] = int(ROW_SPIN_SLIDE)
    torsion_group_np[0, 3] = 2
    row_type_np[0, 4] = int(PGS_CONSTRAINT_TYPE_FRICTION)
    row_parent_np[0, 4] = 3

    # Remaining m_act - 5 = 125 rows are unrelated active singletons with torsion_group == -1.
    row_type = wp.array(row_type_np, dtype=wp.int32, device=device)
    row_parent = wp.array(row_parent_np, dtype=wp.int32, device=device)
    torsion_group = wp.array(torsion_group_np, dtype=wp.int32, device=device)
    ring = wp.zeros((1, m_act), dtype=wp.int32, device=device)
    row_class = wp.array(row_class_np, dtype=wp.int32, device=device)
    active_rows = wp.array(np.arange(m_act, dtype=np.int32)[None, :], dtype=wp.int32, device=device)
    row_to_active = wp.array(np.arange(m_act, dtype=np.int32)[None, :], dtype=wp.int32, device=device)
    active_count = wp.array([m_act], dtype=wp.int32, device=device)
    unsupported = wp.zeros(1, dtype=wp.int32, device=device)
    island_parent = wp.array(np.arange(m_act, dtype=np.int32)[None, :], dtype=wp.int32, device=device)
    island_id = wp.zeros((1, m_act), dtype=wp.int32, device=device)
    island_rows = wp.zeros((1, m_act), dtype=wp.int32, device=device)
    island_offsets = wp.zeros((1, m_act), dtype=wp.int32, device=device)
    island_sizes = wp.zeros((1, m_act), dtype=wp.int32, device=device)
    island_count = wp.zeros(1, dtype=wp.int32, device=device)
    gmres_active_count = wp.zeros(1, dtype=wp.int32, device=device)

    wp.launch(
        implicit_mf.mf_islands_finalize,
        dim=1,
        inputs=[
            row_type,
            row_parent,
            torsion_group,
            0,
            ring,
            row_class,
            active_rows,
            row_to_active,
            active_count,
            unsupported,
            1,
            island_parent,
            island_id,
        ],
        outputs=[island_rows, island_offsets, island_sizes, island_count, gmres_active_count],
        device=device,
    )
    wp.synchronize_device(device)

    n_isl = int(island_count.numpy()[0])
    gac = int(gmres_active_count.numpy()[0])
    sizes = sorted(island_sizes.numpy()[0, :n_isl].tolist())
    test.assertEqual(gac, 0, f"Unexpected GMRES fallback: gmres_active_count={gac}")
    test.assertEqual(
        n_isl, m_act - 3, f"Expected {m_act - 3} islands (size 2, size 3, and {m_act - 5} singletons), got {n_isl}"
    )
    test.assertEqual(sizes, [1] * (m_act - 5) + [2, 3])


devices = get_test_devices()


class TestSteelDifferentiableBwdOpt(unittest.TestCase):
    pass


add_function_test(
    TestSteelDifferentiableBwdOpt,
    "test_dense_contact_jacobian_custom_adjoint_matches_native_raw_grads",
    test_dense_contact_jacobian_custom_adjoint_matches_native_raw_grads,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableBwdOpt,
    "test_unordered_and_ordered_implicit_grad_fd",
    test_unordered_and_ordered_implicit_grad_fd,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableBwdOpt,
    "test_mf_classify_and_compact_tiled_parity",
    test_mf_classify_and_compact_tiled_parity,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableBwdOpt,
    "test_hinv_jt_adjoint_sparse_y_bar_parity",
    test_hinv_jt_adjoint_sparse_y_bar_parity,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableBwdOpt,
    "test_mf_compact_accum_c_symmetry_and_parity",
    test_mf_compact_accum_c_symmetry_and_parity,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableBwdOpt,
    "test_mf_gmres_fused_large_active_graph_capture",
    test_mf_gmres_fused_large_active_graph_capture,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableBwdOpt,
    "test_shared_y_default_and_retain_y_per_step_opt_in",
    test_shared_y_default_and_retain_y_per_step_opt_in,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableBwdOpt,
    "test_transform_point_adj_matches_warp_native",
    test_transform_point_adj_matches_warp_native,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableBwdOpt,
    "test_compact128_tier_handles_65_to_128_active_rows",
    test_compact128_tier_handles_65_to_128_active_rows,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableBwdOpt,
    "test_contact_island_decoupling_fd_and_graph_capture",
    test_contact_island_decoupling_fd_and_graph_capture,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableBwdOpt,
    "test_contact_island_finalize_torsion_preserves_independent_islands",
    test_contact_island_finalize_torsion_preserves_independent_islands,
    devices=devices,
)

add_function_test(
    TestSteelDifferentiableBwdOpt,
    "test_small_dense_solve_parity",
    test_small_dense_solve_parity,
    devices=[d for d in devices if d.is_cuda],
)

if __name__ == "__main__":
    unittest.main(verbosity=2)
