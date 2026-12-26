# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for SolverSteel CUDA virtual-memory (VMM) buffers."""

from __future__ import annotations

import contextlib
import ctypes
import unittest
import warnings
from unittest import mock

import numpy as np
import warp as wp

import newton
from newton import NewtonWarning
from newton._src.sim.model import ModelFlags
from newton._src.solvers.steel import kernels as steel_kernels
from newton._src.solvers.steel import vmm as _vmm
from newton._src.solvers.steel._testing import current_kernel_overrides
from newton._src.solvers.steel.kernels import (
    PGS_CONSTRAINT_TYPE_CONTACT,
    PGS_CONSTRAINT_TYPE_CONTACT_ROLLING,
    PGS_CONSTRAINT_TYPE_CONTACT_SPIN,
    PGS_CONSTRAINT_TYPE_FRICTION,
    PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT,
    PGS_LOCAL_SOLVE_OWNER_PAIR_RESIDUAL,
    PROPAGATION_COLOR_TAIL,
)
from newton._src.solvers.steel.solver_steel import (
    _OVERFLOW_CAUSE_COUNT,
    _OVERFLOW_CAUSE_DENSE,
    _OVERFLOW_CAUSE_PROPAGATION,
    _OVERFLOW_CAUSE_VMM_DENSE,
    _OVERFLOW_CAUSE_VMM_PATCH,
    _OVERFLOW_CAUSE_VMM_PROP,
    _finalize_constraint_status,
    _warn_constraint_row_overflow,
)
from newton.solvers import SolverBase, SolverSteel
from newton.tests.steel._fixtures import _build_mixed_response_model, kernel_overrides

_VMM_INTERNAL_KEYS = frozenset(
    {
        "virtual_memory_initial_rows",
        "virtual_memory_row_block",
        "virtual_memory_min_worlds",
        "virtual_memory_patch_min_worlds",
    }
)


def _make_vmm_solver(model, **kwargs):
    overrides = current_kernel_overrides()
    for key in list(kwargs):
        if key in _VMM_INTERNAL_KEYS:
            overrides[key] = kwargs.pop(key)
    if overrides:
        with kernel_overrides(overrides):
            return SolverSteel(model, **kwargs)
    return SolverSteel(model, **kwargs)


@contextlib.contextmanager
def _assert_no_mf_fallback_warning(test: unittest.TestCase):
    """Assert the block emits no matrix-free VMM fallback warning."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield
    messages = [str(w.message) for w in caught if "matrix-free VMM buffers falling back" in str(w.message)]
    test.assertEqual(messages, [])


def _build_prop_only_scene(worlds: int, device):
    """Build one prismatic link and six free boxes per world on a ground plane."""
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5)
    tmpl = newton.ModelBuilder()
    SolverSteel.register_custom_attributes(tmpl)
    l0 = tmpl.add_link(xform=wp.transform((0.0, 0.0, 0.05), wp.quat_identity()))
    tmpl.add_shape_box(l0, hx=0.05, hy=0.05, hz=0.05, cfg=cfg)
    j0 = tmpl.add_joint_prismatic(-1, l0, axis=(0.0, 0.0, 1.0))
    tmpl.add_articulation([j0])
    for i in range(6):
        fb = tmpl.add_body(xform=wp.transform((0.25 * (i + 1), 0.0, 0.049), wp.quat_identity()))
        tmpl.add_shape_box(fb, hx=0.05, hy=0.05, hz=0.05, cfg=cfg)
    tmpl.add_ground_plane(cfg=cfg)
    b = newton.ModelBuilder()
    SolverSteel.register_custom_attributes(b)
    b.replicate(tmpl, copy_count=worlds, spacing=(3.0, 3.0, 0.0))
    return b.finalize(device=device)


@wp.kernel(enable_backward=False)
def _count_nonzero_rows_past_count(
    count: wp.array[int],
    impulses: wp.array2d[float],
    J_a: wp.array3d[float],
    J_b: wp.array3d[float],
    MiJt_a: wp.array3d[float],
    MiJt_b: wp.array3d[float],
    nonzero_rows: wp.array[int],
):
    world, row = wp.tid()
    if row < count[world]:
        return
    total = wp.abs(impulses[world, row])
    for k in range(6):
        total += wp.abs(J_a[world, row, k]) + wp.abs(J_b[world, row, k])
        total += wp.abs(MiJt_a[world, row, k]) + wp.abs(MiJt_b[world, row, k])
    if total != 0.0:
        wp.atomic_add(nonzero_rows, 0, 1)


def _build_box_stack_scene(
    worlds: int,
    *,
    boxes_per_world: int = 2,
    device: str = "cuda:0",
    velocity_limit: float | None = None,
    sleeping: bool = False,
):
    builder = newton.ModelBuilder()
    if velocity_limit is not None or sleeping:
        SolverSteel.register_custom_attributes(builder)
    tpl = newton.ModelBuilder()
    if velocity_limit is not None or sleeping:
        SolverSteel.register_custom_attributes(tpl)
    for i in range(boxes_per_world):
        b = tpl.add_body(
            xform=wp.transform(wp.vec3(0.0, 0.0, 0.1 + i * 0.195), wp.quat_identity()),
            custom_attributes=(
                {"steel:rigid_body_max_linear_velocity": velocity_limit} if velocity_limit is not None else None
            ),
        )
        tpl.add_shape_box(b, hx=0.1, hy=0.1, hz=0.1)
    builder.replicate(tpl, worlds, spacing=(0.6, 0.6, 0.0))
    builder.add_ground_plane()
    return builder.finalize(device=device)


@unittest.skipUnless(wp.is_cuda_available(), "CUDA VMM tests require a CUDA GPU")
class TestSolverSteelVmm(unittest.TestCase):
    def setUp(self) -> None:
        self.device = wp.get_device("cuda:0")
        if not _vmm.is_vmm_supported(self.device):
            self.skipTest("CUDA virtual memory management not supported on this device")

    def test_vmm_buffer_group_rollback_and_close(self) -> None:
        """All-or-nothing group growth rolls back prior buffers if the 4th buffer fails across 2 MiB pages."""
        bufs = [_vmm.CudaVmmBuffer(8 * 1024 * 1024, self.device, init_byte=0) for _ in range(4)]
        group = _vmm.CudaVmmBufferGroup(self.device, [(b, 24) for b in bufs])
        try:
            group.ensure_mapped_elements(1024)
            initial_resident = group.resident_bytes
            self.assertGreater(initial_resident, 0)

            orig_stage = bufs[3].stage_map

            def _fail_stage(*args, **kwargs):
                raise RuntimeError("injected cuMemCreate failure")

            bufs[3].stage_map = _fail_stage  # type: ignore[method-assign]
            with self.assertRaisesRegex(RuntimeError, "injected cuMemCreate failure"):
                # Request > 2 MiB per buffer so staged growth crosses a physical page boundary.
                group.ensure_mapped_elements(200_000)
            bufs[3].stage_map = orig_stage  # type: ignore[method-assign]

            self.assertEqual(group.resident_bytes, initial_resident)
            self.assertTrue(all(b.resident_bytes == bufs[0].resident_bytes for b in bufs))
        finally:
            group.close()
        self.assertTrue(all(b.closed for b in bufs))

    def test_vmm_cleanup_retry_and_partial_failure_drain(self) -> None:
        """Partial cleanup failures do not repeat succeeded ops, drain remaining buffers, and succeed on retry."""
        # Test both failure orders: (a) unmap succeeds, release fails once; (b) unmap fails once, release succeeds.
        for fail_op in ("release", "unmap"):
            log: list[tuple[int, str]] = []
            failed_once = {"hit": False}

            class _StubLib:
                def __init__(self, op_log, target_op, hit_state):
                    self._log = op_log
                    self._fail_op = target_op
                    self._failed_once = hit_state

                def cuMemUnmap(self, ptr, size):
                    bid = int(ptr.value) // 0x1000000
                    self._log.append((bid, "unmap"))
                    if self._fail_op == "unmap" and bid == 1 and not self._failed_once["hit"]:
                        self._failed_once["hit"] = True
                        return 700
                    return 0

                def cuMemRelease(self, handle):
                    bid = int(handle.value)
                    self._log.append((bid, "release"))
                    if self._fail_op == "release" and bid == 1 and not self._failed_once["hit"]:
                        self._failed_once["hit"] = True
                        return 701
                    return 0

                def cuMemAddressFree(self, ptr, size):
                    bid = int(ptr.value) // 0x1000000
                    self._log.append((bid, "free"))
                    return 0

            stub = _StubLib(log, fail_op, failed_once)
            bufs = []
            for idx in range(1, 5):
                b = object.__new__(_vmm.CudaVmmBuffer)
                b._lib = stub
                b.device = self.device
                b.granularity = 2 * 1024 * 1024
                b.virtual_bytes = 2 * 1024 * 1024
                b.base_ptr = idx * 0x1000000
                b._mapped_bytes = 2 * 1024 * 1024
                b._chunks = [[b.base_ptr, 2 * 1024 * 1024, ctypes.c_uint64(idx), True, True]]
                b._closed = False
                b._tearing_down = False
                bufs.append(b)

            group = _vmm.CudaVmmBufferGroup(self.device, [(b, 24) for b in bufs])
            # Attach to a minimal SolverSteel-like object using the real SolverSteel.close method.
            fake_solver = object.__new__(SolverSteel)
            fake_solver._vmm_closed = False
            fake_solver._vmm_mf_group = group
            fake_solver._vmm_consumer_streams = lambda: ()  # type: ignore[method-assign]

            with self.assertRaises(RuntimeError):
                SolverSteel.close(fake_solver)
            # Solver is disabled for reuse, buffers 2..4 already drained, buffer 1 still open.
            self.assertTrue(fake_solver._vmm_closed)
            self.assertFalse(bufs[0].closed)
            self.assertTrue(all(b.closed for b in bufs[1:]))
            with self.assertRaises(RuntimeError):
                bufs[0].stage_map(4 * 1024 * 1024, stream=wp.get_stream(self.device))

            # Retry drains only the unfinished operation on buffer 1 + address free, never repeating succeeded ops.
            SolverSteel.close(fake_solver)
            self.assertTrue(all(b.closed for b in bufs))
            self.assertIsNone(fake_solver._vmm_mf_group)
            # Repeat close is a harmless no-op.
            SolverSteel.close(fake_solver)

            # Verify no successful op was ever repeated for any buffer.
            for bid in range(1, 5):
                unmaps = [e for e in log if e == (bid, "unmap")]
                rels = [e for e in log if e == (bid, "release")]
                frees = [e for e in log if e == (bid, "free")]
                self.assertEqual(len(frees), 1)
                if bid == 1 and fail_op == "unmap":
                    self.assertEqual(len(unmaps), 2)
                    self.assertEqual(len(rels), 1)
                elif bid == 1 and fail_op == "release":
                    self.assertEqual(len(unmaps), 1)
                    self.assertEqual(len(rels), 2)
                else:
                    self.assertEqual(len(unmaps), 1)
                    self.assertEqual(len(rels), 1)

    def test_vmm_compound_rollback_failure_and_drain(self) -> None:
        """A rollback failure on one buffer still rolls back earlier staged buffers and drains cleanly on close."""
        mapped_ptrs: set[int] = set()
        live_handles: set[int] = set()
        op_counts: dict[tuple[int, str], int] = {}
        failed_unmap = {"hit": False}
        next_handle = {"val": 10}

        class _CompoundStubLib:
            def _rec(self, bid: int, op: str) -> None:
                op_counts[(bid, op)] = op_counts.get((bid, op), 0) + 1

            def cuMemCreate(self, handle_ptr, size, prop_ptr, flags):
                h = next_handle["val"]
                next_handle["val"] += 1
                handle_ptr._obj.value = h
                live_handles.add(h)
                return 0

            def cuMemMap(self, ptr, size, offset, handle, flags):
                p = int(ptr.value)
                mapped_ptrs.add(p)
                return 0

            def cuMemSetAccess(self, ptr, size, desc_ptr, count):
                return 0

            def cuMemsetD8Async(self, ptr, val, size, stream):
                return 0

            def cuMemUnmap(self, ptr, size):
                p = int(ptr.value)
                bid = p // 0x1000000
                self._rec(bid, "unmap")
                if bid == 3 and not failed_unmap["hit"]:
                    failed_unmap["hit"] = True
                    return 700
                if p not in mapped_ptrs:
                    return 799
                mapped_ptrs.remove(p)
                return 0

            def cuMemRelease(self, handle):
                h = int(handle.value)
                if h not in live_handles:
                    return 798
                live_handles.remove(h)
                return 0

            def cuMemAddressFree(self, ptr, size):
                p = int(ptr.value)
                bid = p // 0x1000000
                self._rec(bid, "free")
                # Reject freeing an address range that still has a live mapping.
                if p in mapped_ptrs:
                    return 797
                return 0

        stub = _CompoundStubLib()
        bufs = []
        for idx in range(1, 5):
            b = object.__new__(_vmm.CudaVmmBuffer)
            b._lib = stub
            b.device = self.device
            b._init_byte = 0
            b._prop = _vmm._make_alloc_prop(self.device.ordinal)
            b._access = _vmm._CUmemAccessDesc(
                location=_vmm._CUmemLocation(type=_vmm._CU_MEM_LOCATION_TYPE_DEVICE, id=self.device.ordinal),
                flags=_vmm._CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
            )
            b.granularity = 2 * 1024 * 1024
            b.virtual_bytes = 4 * 1024 * 1024
            b.base_ptr = idx * 0x1000000
            b._mapped_bytes = 0
            b._chunks = []
            b._closed = False
            b._tearing_down = False
            bufs.append(b)

        group = _vmm.CudaVmmBufferGroup(self.device, [(b, 24) for b in bufs])
        # Stage buffers 0..2 (bids 1..3), fail index 3 (bid 4), and fail first unmap on buffer 2 (bid 3).
        with self.assertRaises(RuntimeError) as ctx:
            group.ensure_mapped_elements(1024, _fail_on_index=3)
        self.assertIsNotNone(ctx.exception.__cause__)
        # Buffers 0 and 1 were rolled back cleanly (0 pending chunks); buffer 2 retained its pending unmap.
        self.assertEqual([len(b._chunks) for b in bufs], [0, 0, 1, 0])
        self.assertEqual(op_counts.get((1, "unmap"), 0), 1)
        self.assertEqual(op_counts.get((2, "unmap"), 0), 1)
        self.assertEqual(op_counts.get((3, "unmap"), 0), 1)

        # Explicit close drains buffer 2's pending unmap and frees all 4 virtual ranges without leaking handles.
        group.close()
        self.assertTrue(group.is_closed)
        self.assertEqual(len(mapped_ptrs), 0)
        self.assertEqual(len(live_handles), 0)
        for bid in range(1, 5):
            self.assertEqual(op_counts.get((bid, "free"), 0), 1)
        self.assertEqual(op_counts.get((1, "unmap"), 0), 1)
        self.assertEqual(op_counts.get((2, "unmap"), 0), 1)
        self.assertEqual(op_counts.get((3, "unmap"), 0), 2)

    def test_vmm_sync_physical_page_growth_and_bitwise_parity(self) -> None:
        """Ordered Policy A grows physical resident_bytes across 2 MiB pages and matches dense bitwise; atomic grows cleanly."""
        # W=4096 * 24 bytes/row = 96 KiB/row -> 16 rows = 1.5 MiB (1x2 MiB page/buf = 8 MiB total);
        # 2-box stack produces >= 24 MF rows -> grows to 64 rows = 6 MiB (3x2 MiB pages/buf = 24 MiB total).
        model = _build_box_stack_scene(4096, boxes_per_world=2, device="cuda:0")
        pipe = newton.CollisionPipeline(model, include_static_kinematic_pairs=False)
        contacts = pipe.contacts()

        dense = SolverSteel(
            model,
            free_body_constraint_max=512,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            update_mass_matrix_interval=2,
            friction_anchor_beta=0.2,
            warn_constraint_overflow=False,
        )
        vmm_sync = _make_vmm_solver(
            model,
            free_body_constraint_max=512,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            update_mass_matrix_interval=2,
            friction_anchor_beta=0.2,
            warn_constraint_overflow=False,
            virtual_memory_buffers=True,
            virtual_memory_min_worlds=0,
            virtual_memory_growth="sync",
            virtual_memory_initial_rows=16,
            virtual_memory_row_block=32,
        )
        vmm_atomic = _make_vmm_solver(
            model,
            free_body_constraint_max=512,
            deterministic=wp.DeterministicMode.NOT_GUARANTEED,
            warn_constraint_overflow=False,
            virtual_memory_buffers=True,
            virtual_memory_min_worlds=0,
            virtual_memory_growth="sync",
            virtual_memory_initial_rows=16,
            virtual_memory_row_block=32,
        )
        try:
            init_stats = vmm_sync.virtual_memory_stats()
            self.assertTrue(init_stats["enabled"])
            self.assertEqual(init_stats["mapped_mf_rows"], 16)
            init_resident = init_stats["resident_bytes"]
            init_resident_atomic = vmm_atomic.virtual_memory_stats()["resident_bytes"]

            s_d = model.state()
            s_v = model.state()
            s_a = model.state()
            ctrl = model.control()
            newton.eval_fk(model, s_d.joint_q, s_d.joint_qd, s_d)
            newton.eval_fk(model, s_v.joint_q, s_v.joint_qd, s_v)
            newton.eval_fk(model, s_a.joint_q, s_a.joint_qd, s_a)

            for _ in range(5):
                s_d.clear_forces()
                s_v.clear_forces()
                s_a.clear_forces()
                pipe.collide(s_d, contacts)
                # In-place step(s, s) with identical contacts.
                dense.step(s_d, s_d, ctrl, contacts, 1.0 / 240.0)
                vmm_sync.step(s_v, s_v, ctrl, contacts, 1.0 / 240.0)
                vmm_atomic.step(s_a, s_a, ctrl, contacts, 1.0 / 240.0)
            wp.synchronize()

            after_sync = vmm_sync.virtual_memory_stats()
            after_atomic = vmm_atomic.virtual_memory_stats()
            self.assertGreater(after_sync["mapped_mf_rows"], 22)
            self.assertGreater(after_sync["resident_bytes"], init_resident)
            self.assertGreater(after_atomic["resident_bytes"], init_resident_atomic)
            self.assertFalse(after_sync["sticky_overflow_mf"])

            np.testing.assert_array_equal(s_v.body_q.numpy(), s_d.body_q.numpy())
            np.testing.assert_array_equal(s_v.body_qd.numpy(), s_d.body_qd.numpy())
            self.assertTrue(np.all(np.isfinite(s_a.body_q.numpy())))
            np.testing.assert_allclose(s_a.body_q.numpy(), s_d.body_q.numpy(), rtol=0.0, atol=5e-4)
        finally:
            vmm_sync.close()
            vmm_atomic.close()

    def test_vmm_pair_residual_owner_suppressed_and_matches_general(self) -> None:
        """VMM suppresses PAIR_RESIDUAL classification instead of silently skipping worlds."""
        sm_count = int(self.device.sm_count)
        worlds = min(128, sm_count)
        if worlds < 1:
            self.skipTest("Device reports zero SMs")
        # Ensure virtual size per MF 6-vector buffer >= 4 MiB while keeping worlds <= sm_count for local-pair eligibility.
        mf_max = max(2048, (((4 * 1024 * 1024 + worlds * 24 - 1) // (worlds * 24)) + 31) // 32 * 32)
        model = _build_mixed_response_model(
            "cuda:0",
            world_count=worlds,
            static_support=True,
            friction=0.7,
        )
        pipe = newton.CollisionPipeline(model, include_static_kinematic_pairs=False)
        contacts = pipe.contacts()

        with kernel_overrides({"hinv_jt_kernel": "tiled"}):
            general = SolverSteel(
                model,
                contact_warmstart=False,
                enable_bilateral_preelimination=False,
                enable_joint_limits=True,
                joint_limit_activation_gap=0.0,
                iterations=8,
                contact_regularization=1.0,
                articulation_constraint_max=32,
                free_body_constraint_max=mf_max,
                pinch_blocks=False,
                deterministic=wp.DeterministicMode.RUN_TO_RUN,
                warn_constraint_overflow=False,
            )
        with kernel_overrides({"hinv_jt_kernel": "par_row"}):
            dense_par = SolverSteel(
                model,
                contact_warmstart=False,
                enable_bilateral_preelimination=False,
                enable_joint_limits=True,
                joint_limit_activation_gap=0.0,
                iterations=8,
                contact_regularization=1.0,
                articulation_constraint_max=32,
                free_body_constraint_max=mf_max,
                pinch_blocks=False,
                deterministic=wp.DeterministicMode.RUN_TO_RUN,
                warn_constraint_overflow=False,
            )
            vmm_solver = _make_vmm_solver(
                model,
                contact_warmstart=False,
                enable_bilateral_preelimination=False,
                enable_joint_limits=True,
                joint_limit_activation_gap=0.0,
                iterations=8,
                contact_regularization=1.0,
                articulation_constraint_max=32,
                free_body_constraint_max=mf_max,
                pinch_blocks=False,
                deterministic=wp.DeterministicMode.RUN_TO_RUN,
                warn_constraint_overflow=False,
                virtual_memory_buffers=True,
                virtual_memory_min_worlds=0,
                virtual_memory_growth="sync",
                virtual_memory_initial_rows=16,
                virtual_memory_row_block=32,
            )
        try:
            self.assertTrue(vmm_solver.virtual_memory_stats()["enabled"])
            self.assertTrue(dense_par._local_internal_fast_path)
            s_g, s_p, s_v, ctrl = model.state(), model.state(), model.state(), model.control()
            jqd = s_g.joint_qd.numpy()
            free_arts = np.flatnonzero(general._model_plan.is_free_rigid)
            for fa in free_arts:
                start = int(general._model_plan.articulation_dof_start[fa])
                jqd[start] = 2.0
                jqd[start + 2] = -3.0
            s_g.joint_qd.assign(jqd)
            s_p.joint_qd.assign(jqd)
            s_v.joint_qd.assign(jqd)
            newton.eval_fk(model, s_g.joint_q, s_g.joint_qd, s_g)
            newton.eval_fk(model, s_p.joint_q, s_p.joint_qd, s_p)
            newton.eval_fk(model, s_v.joint_q, s_v.joint_qd, s_v)

            saw_mixed = False
            saw_dense_residual = False
            for _ in range(6):
                s_g.clear_forces()
                s_p.clear_forces()
                s_v.clear_forces()
                pipe.collide(s_g, contacts)
                general.step(s_g, s_g, ctrl, contacts, 1.0 / 240.0)
                dense_par.step(s_p, s_p, ctrl, contacts, 1.0 / 240.0)
                vmm_solver.step(s_v, s_v, ctrl, contacts, 1.0 / 240.0)
                wp.synchronize()
                if np.any(dense_par._local_solve_owner.numpy() == PGS_LOCAL_SOLVE_OWNER_PAIR_RESIDUAL):
                    saw_dense_residual = True
                if vmm_solver._local_internal_fast_path:
                    owners = vmm_solver._local_solve_owner.numpy()
                    self.assertFalse(np.any(owners == PGS_LOCAL_SOLVE_OWNER_PAIR_RESIDUAL))
                dc = vmm_solver._constraint_count.numpy()
                mc = vmm_solver._mf_constraint_count.numpy()
                if np.any((dc > 0) & (mc > 0)):
                    saw_mixed = True
            self.assertTrue(saw_mixed, "Expected mixed dense and MF rows in test_vmm_pair_residual")
            self.assertTrue(saw_dense_residual, "Expected dense par_row control to select PAIR_RESIDUAL")
            np.testing.assert_allclose(s_v.body_q.numpy(), s_g.body_q.numpy(), rtol=0.0, atol=2e-5)
            np.testing.assert_allclose(s_v.body_qd.numpy(), s_g.body_qd.numpy(), rtol=0.0, atol=2e-4)
        finally:
            vmm_solver.close()

    def test_vmm_next_step_truncation_sticky_persistence_and_velocity_only(self) -> None:
        """Policy B rejects whole contact groups, preserves sticky overflow across notify/masked-reset/grow, and detects velocity-only loss."""
        model = _build_box_stack_scene(512, boxes_per_world=2, device="cuda:0")
        pipe = newton.CollisionPipeline(model, include_static_kinematic_pairs=False)
        contacts = pipe.contacts()
        # initial_rows=5 cannot fit 2 full 3-row contact groups (6 rows), so only 1 complete 3-row group is admitted.
        solver = _make_vmm_solver(
            model,
            free_body_constraint_max=512,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            warn_constraint_overflow=False,
            virtual_memory_buffers=True,
            virtual_memory_min_worlds=0,
            virtual_memory_growth="next_step",
            virtual_memory_initial_rows=5,
            virtual_memory_row_block=32,
        )
        try:
            s0, s1, ctrl = model.state(), model.state(), model.control()
            newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
            pipe.collide(s0, contacts)
            solver.step(s0, s1, ctrl, contacts, 1.0 / 240.0)
            wp.synchronize()

            mf_counts = solver._mf_constraint_count.numpy()
            mf_types = solver._mf_row_type.numpy()
            # Every world admitted <= 5 rows, nonempty admission occurred, and every admitted friction parent has both siblings.
            mf_parents = solver._mf_row_parent.numpy()
            self.assertTrue(np.all(mf_counts <= 5))
            self.assertTrue(np.any(mf_counts > 0))
            for w in range(min(32, len(mf_counts))):
                cnt = int(mf_counts[w])
                row_t = mf_types[w, :cnt]
                fric_idx = np.flatnonzero(row_t == PGS_CONSTRAINT_TYPE_FRICTION)
                parent_counts: dict[int, int] = {}
                for fi in fric_idx:
                    parent = int(mf_parents[w, fi])
                    self.assertGreaterEqual(parent, 0)
                    self.assertLess(parent, cnt)
                    self.assertEqual(int(row_t[parent]), PGS_CONSTRAINT_TYPE_CONTACT)
                    parent_counts[parent] = parent_counts.get(parent, 0) + 1
                for p_cnt in parent_counts.values():
                    self.assertEqual(p_cnt, 2)

            self.assertTrue(solver.virtual_memory_stats()["sticky_overflow_mf"])
            # Shape-property notification must NOT clear sticky overflow.
            solver.notify_model_changed(ModelFlags.SHAPE_PROPERTIES)
            self.assertTrue(solver.virtual_memory_stats()["sticky_overflow_mf"])
            # Disjoint-world masked reset must NOT clear sticky overflow.
            mask = np.zeros(513, dtype=bool)
            mask[0] = True
            solver.reset(s1, world_mask=wp.array(mask, dtype=wp.bool, device="cuda:0"))
            self.assertTrue(solver.virtual_memory_stats()["sticky_overflow_mf"])
            # Explicit growth must NOT clear sticky overflow.
            self.assertTrue(solver.grow_virtual_memory())
            self.assertGreater(solver.virtual_memory_stats()["mapped_mf_rows"], 5)
            self.assertTrue(solver.virtual_memory_stats()["sticky_overflow_mf"])
            # Explicit acknowledgement clears it.
            self.assertTrue(solver.acknowledge_virtual_memory_overflow())
            self.assertFalse(solver.virtual_memory_stats()["sticky_overflow_mf"])
        finally:
            solver.close()

        # Velocity-only truncation: compare against an uncapped dense reference on identical contacts,
        # proving ALL contact+friction rows fit and are preserved, while velocity-limit rows have a positive deficit.
        model_vl = _build_box_stack_scene(512, boxes_per_world=1, device="cuda:0", velocity_limit=0.1)
        pipe_vl = newton.CollisionPipeline(model_vl, include_static_kinematic_pairs=False)
        contacts_vl = pipe_vl.contacts()
        ref_vl = SolverSteel(
            model_vl,
            free_body_constraint_max=512,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            warn_constraint_overflow=False,
        )
        solver_vl = _make_vmm_solver(
            model_vl,
            free_body_constraint_max=512,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            warn_constraint_overflow=False,
            virtual_memory_buffers=True,
            virtual_memory_min_worlds=0,
            virtual_memory_growth="next_step",
            virtual_memory_initial_rows=10,
            virtual_memory_row_block=32,
        )
        try:
            s0, s1, s_ref0, s_ref1, ctrl = (
                model_vl.state(),
                model_vl.state(),
                model_vl.state(),
                model_vl.state(),
                model_vl.control(),
            )
            qd = s0.body_qd.numpy()
            qd[:, :3] = 5.0
            s0.body_qd.assign(qd)
            s_ref0.body_qd.assign(qd)
            jqd = s0.joint_qd.numpy()
            jqd[:] = 5.0
            s0.joint_qd.assign(jqd)
            s_ref0.joint_qd.assign(jqd)
            pipe_vl.collide(s0, contacts_vl)
            ref_vl.step(s_ref0, s_ref1, ctrl, contacts_vl, 1.0 / 240.0)
            solver_vl.step(s0, s1, ctrl, contacts_vl, 1.0 / 240.0)
            wp.synchronize()

            ref_types = ref_vl._mf_row_type.numpy()
            ref_cnt = ref_vl._mf_constraint_count.numpy()
            cap_types = solver_vl._mf_row_type.numpy()
            cap_cnt = solver_vl._mf_constraint_count.numpy()

            ref_cf = np.array(
                [
                    int(
                        np.sum(
                            (ref_types[w, : int(ref_cnt[w])] == PGS_CONSTRAINT_TYPE_CONTACT)
                            | (ref_types[w, : int(ref_cnt[w])] == PGS_CONSTRAINT_TYPE_FRICTION)
                        )
                    )
                    for w in range(512)
                ]
            )
            cap_cf = np.array(
                [
                    int(
                        np.sum(
                            (cap_types[w, : int(cap_cnt[w])] == PGS_CONSTRAINT_TYPE_CONTACT)
                            | (cap_types[w, : int(cap_cnt[w])] == PGS_CONSTRAINT_TYPE_FRICTION)
                        )
                    )
                    for w in range(512)
                ]
            )
            ref_vlim = np.array(
                [
                    int(np.sum(ref_types[w, : int(ref_cnt[w])] == PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT))
                    for w in range(512)
                ]
            )
            cap_vlim = np.array(
                [
                    int(np.sum(cap_types[w, : int(cap_cnt[w])] == PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT))
                    for w in range(512)
                ]
            )

            self.assertTrue(np.all(ref_cf > 0))
            self.assertTrue(np.all(ref_cf <= 10))
            np.testing.assert_array_equal(cap_cf, ref_cf)
            self.assertTrue(np.all(ref_vlim > 0))
            self.assertTrue(np.all(cap_vlim < ref_vlim))
            self.assertTrue(np.all(cap_cnt <= 10))
            self.assertTrue(solver_vl.virtual_memory_stats()["sticky_overflow_mf"])
            # Full unmasked reset preserves pending unmet VMM demand and sticky overflow until grow/acknowledge.
            solver_vl.reset(s1)
            self.assertTrue(solver_vl.virtual_memory_stats()["sticky_overflow_mf"])
            self.assertTrue(solver_vl.grow_virtual_memory())
            self.assertGreater(solver_vl.virtual_memory_stats()["mapped_mf_rows"], 10)
            self.assertTrue(solver_vl.acknowledge_virtual_memory_overflow())
            self.assertFalse(solver_vl.virtual_memory_stats()["sticky_overflow_mf"])
        finally:
            solver_vl.close()

    def test_vmm_graph_capture_and_nondefault_stream(self) -> None:
        """Partial VMM rejects both Warp and external CUDA stream capture; full-backed replays bitwise on a non-default stream."""
        model = _build_box_stack_scene(512, boxes_per_world=1, device="cuda:0")
        pipe = newton.CollisionPipeline(model, include_static_kinematic_pairs=False)
        contacts = pipe.contacts()
        solver = _make_vmm_solver(
            model,
            free_body_constraint_max=512,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            warn_constraint_overflow=False,
            virtual_memory_buffers=True,
            virtual_memory_min_worlds=0,
            virtual_memory_growth="sync",
            virtual_memory_initial_rows=16,
            virtual_memory_row_block=32,
        )
        stream = wp.Stream(self.device)
        try:
            s0, s1, ctrl = model.state(), model.state(), model.control()
            newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
            pipe.collide(s0, contacts)
            # 1. Partial mapping rejected under Warp ScopedCapture on non-default stream.
            with wp.ScopedStream(stream):
                with self.assertRaisesRegex(RuntimeError, "ensure_virtual_memory_rows"):
                    with wp.ScopedCapture(stream=stream):
                        solver.step(s0, s1, ctrl, contacts, 1.0 / 240.0)

            # 2. Partial mapping rejected under external CUDA driver capture (cuStreamBeginCapture).
            lib = ctypes.CDLL("libcuda.so.1")
            with wp.ScopedStream(stream):
                rc = lib.cuStreamBeginCapture_v2(ctypes.c_void_p(stream.cuda_stream), ctypes.c_int(0))
                self.assertEqual(rc, 0)
                try:
                    with self.assertRaisesRegex(RuntimeError, "ensure_virtual_memory_rows"):
                        solver.step(s0, s1, ctrl, contacts, 1.0 / 240.0)
                finally:
                    graph_handle = ctypes.c_void_p(0)
                    lib.cuStreamEndCapture(ctypes.c_void_p(stream.cuda_stream), ctypes.byref(graph_handle))
                    if graph_handle.value:
                        lib.cuGraphDestroy(graph_handle)

            # 3. Full-backed capture succeeds on non-default stream and matches eager bitwise.
            solver.ensure_virtual_memory_rows(full=True)
            s_ref0, s_ref1 = model.state(), model.state()
            newton.eval_fk(model, s_ref0.joint_q, s_ref0.joint_qd, s_ref0)
            with wp.ScopedStream(stream):
                solver.step(s_ref0, s_ref1, ctrl, contacts, 1.0 / 240.0)
            wp.synchronize_stream(stream)

            with wp.ScopedStream(stream):
                with wp.ScopedCapture(stream=stream) as cap:
                    solver.step(s0, s1, ctrl, contacts, 1.0 / 240.0)
            wp.capture_launch(cap.graph, stream=stream)
            wp.synchronize_stream(stream)
            np.testing.assert_array_equal(s1.body_q.numpy(), s_ref1.body_q.numpy())
        finally:
            solver.close()

    def test_vmm_dual_solver_alternating_steps_and_small_fallback(self) -> None:
        """Dense and VMM solvers of different W coexist with alternating steps; small scenes fall back to dense."""
        m_a = _build_box_stack_scene(512, boxes_per_world=1, device="cuda:0")
        m_b = _build_box_stack_scene(768, boxes_per_world=1, device="cuda:0")
        p_a = newton.CollisionPipeline(m_a, include_static_kinematic_pairs=False)
        p_b = newton.CollisionPipeline(m_b, include_static_kinematic_pairs=False)
        c_a, c_b = p_a.contacts(), p_b.contacts()

        s_dense = SolverSteel(
            m_a,
            free_body_constraint_max=512,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            virtual_memory_buffers=False,
        )
        s_vmm = _make_vmm_solver(
            m_b,
            free_body_constraint_max=512,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            virtual_memory_buffers=True,
            virtual_memory_min_worlds=0,
            virtual_memory_initial_rows=16,
        )
        s_b_ref = SolverSteel(
            m_b,
            free_body_constraint_max=512,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            virtual_memory_buffers=False,
        )
        try:
            self.assertNotEqual(s_dense._pgs_solve_mf_gs_kernel.key, s_vmm._pgs_solve_mf_gs_kernel.key)
            st_a, st_b, st_b_ref = m_a.state(), m_b.state(), m_b.state()
            ctrl_a, ctrl_b = m_a.control(), m_b.control()
            newton.eval_fk(m_a, st_a.joint_q, st_a.joint_qd, st_a)
            newton.eval_fk(m_b, st_b.joint_q, st_b.joint_qd, st_b)
            newton.eval_fk(m_b, st_b_ref.joint_q, st_b_ref.joint_qd, st_b_ref)
            for _ in range(4):
                p_a.collide(st_a, c_a)
                p_b.collide(st_b_ref, c_b)
                s_dense.step(st_a, st_a, ctrl_a, c_a, 1.0 / 240.0)
                s_vmm.step(st_b, st_b, ctrl_b, c_b, 1.0 / 240.0)
                s_b_ref.step(st_b_ref, st_b_ref, ctrl_b, c_b, 1.0 / 240.0)
            wp.synchronize()
            self.assertTrue(np.all(np.isfinite(st_a.body_q.numpy())))
            np.testing.assert_array_equal(st_b.body_q.numpy(), st_b_ref.body_q.numpy())
        finally:
            s_vmm.close()

        m_small = _build_box_stack_scene(2, boxes_per_world=1, device="cuda:0")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            s_small = SolverSteel(m_small, free_body_constraint_max=64, virtual_memory_buffers=True)
        self.assertFalse(s_small.virtual_memory_stats()["enabled"])
        self.assertTrue(any(issubclass(w.category, NewtonWarning) for w in caught))

    def test_vmm_sync_with_sleeping_actually_sleeps(self) -> None:
        """VMM Policy A matches dense bitwise when passive-island sleeping actually puts bodies to sleep."""
        model = _build_box_stack_scene(512, boxes_per_world=1, device="cuda:0")
        pipe = newton.CollisionPipeline(model, include_static_kinematic_pairs=False)
        contacts = pipe.contacts()
        common = {
            "free_body_constraint_max": 512,
            "deterministic": wp.DeterministicMode.RUN_TO_RUN,
            "enable_sleeping": True,
            "sleep_quiet_time": 0.02,
            "velocity_iterations": 0,
            "warn_constraint_overflow": False,
        }
        dense = SolverSteel(model, **common)
        vmm = _make_vmm_solver(
            model,
            **common,
            virtual_memory_buffers=True,
            virtual_memory_min_worlds=0,
            virtual_memory_growth="sync",
            virtual_memory_initial_rows=16,
            virtual_memory_row_block=32,
        )
        try:
            s_d0, s_d1 = model.state(), model.state()
            s_v0, s_v1 = model.state(), model.state()
            ctrl = model.control()
            newton.eval_fk(model, s_d0.joint_q, s_d0.joint_qd, s_d0)
            newton.eval_fk(model, s_v0.joint_q, s_v0.joint_qd, s_v0)
            for _ in range(15):
                pipe.collide(s_d0, contacts)
                dense.step(s_d0, s_d1, ctrl, contacts, 1.0 / 240.0)
                vmm.step(s_v0, s_v1, ctrl, contacts, 1.0 / 240.0)
                s_d0, s_d1 = s_d1, s_d0
                s_v0, s_v1 = s_v1, s_v0
            wp.synchronize()
            self.assertIsNotNone(vmm._sleeping)
            awake = vmm._sleeping.body_awake.numpy()
            self.assertTrue(np.any(awake == 0), "Expected sleeping bodies under VMM")
            np.testing.assert_array_equal(awake, dense._sleeping.body_awake.numpy())
            np.testing.assert_array_equal(s_v0.body_q.numpy(), s_d0.body_q.numpy())
            np.testing.assert_array_equal(s_v0.body_qd.numpy(), s_d0.body_qd.numpy())
        finally:
            vmm.close()

    def test_vmm_dense_world_and_friction_patches_growth_and_bitwise_parity(self) -> None:
        """Stage 2 dense _J_world/_Y_world VMM and _FrictionPatchState VMM grow cleanly and match dense bitwise."""
        model = _build_mixed_response_model("cuda:0", world_count=512, static_support=True, friction=0.7)
        pipe = newton.CollisionPipeline(
            model, include_static_kinematic_pairs=False, rigid_contact_max=524288, contact_matching="latest"
        )
        contacts = pipe.contacts()
        common = {
            "articulation_constraint_max": 256,
            "free_body_constraint_max": 512,
            "friction_anchor_beta": 0.2,
            "pinch_blocks": False,
            "deterministic": wp.DeterministicMode.RUN_TO_RUN,
            "warn_constraint_overflow": False,
        }
        dense = SolverSteel(model, **common)
        vmm = _make_vmm_solver(
            model,
            **common,
            virtual_memory_buffers=True,
            virtual_memory_min_worlds=0,
            virtual_memory_growth="sync",
            virtual_memory_initial_rows=16,
            virtual_memory_row_block=32,
        )
        try:
            st0 = vmm.virtual_memory_stats()
            self.assertTrue(st0["dense_vmm_enabled"])
            self.assertTrue(st0["patch_vmm_enabled"])
            self.assertLess(st0["resident_bytes"], st0["virtual_bytes"])

            s_d, s_v, ctrl = model.state(), model.state(), model.control()
            jqd = s_d.joint_qd.numpy()
            for fa in np.flatnonzero(dense._model_plan.is_free_rigid):
                start = int(dense._model_plan.articulation_dof_start[fa])
                jqd[start] = 1.5
                jqd[start + 2] = -2.5
            s_d.joint_qd.assign(jqd)
            s_v.joint_qd.assign(jqd)
            newton.eval_fk(model, s_d.joint_q, s_d.joint_qd, s_d)
            newton.eval_fk(model, s_v.joint_q, s_v.joint_qd, s_v)

            for _ in range(6):
                s_d.clear_forces()
                s_v.clear_forces()
                pipe.collide(s_d, contacts)
                dense.step(s_d, s_d, ctrl, contacts, 1.0 / 240.0)
                vmm.step(s_v, s_v, ctrl, contacts, 1.0 / 240.0)
                wp.synchronize()
                np.testing.assert_array_equal(s_v.body_q.numpy().view(np.uint32), s_d.body_q.numpy().view(np.uint32))
                np.testing.assert_array_equal(s_v.body_qd.numpy().view(np.uint32), s_d.body_qd.numpy().view(np.uint32))
            # Force a second friction-patch VMM growth after radix-sort scratch has been populated,
            # verifying [old_cap, 2*target) sentinel reset preserves exact bitwise parity.
            prev_patch_cap = vmm.virtual_memory_stats()["patch_active_capacity"]
            vmm._friction_patches.ensure_capacity(prev_patch_cap + 65536)
            self.assertGreater(vmm.virtual_memory_stats()["patch_active_capacity"], prev_patch_cap)
            for _ in range(3):
                s_d.clear_forces()
                s_v.clear_forces()
                pipe.collide(s_d, contacts)
                dense.step(s_d, s_d, ctrl, contacts, 1.0 / 240.0)
                vmm.step(s_v, s_v, ctrl, contacts, 1.0 / 240.0)
                wp.synchronize()
                np.testing.assert_array_equal(s_v.body_q.numpy().view(np.uint32), s_d.body_q.numpy().view(np.uint32))
                np.testing.assert_array_equal(s_v.body_qd.numpy().view(np.uint32), s_d.body_qd.numpy().view(np.uint32))
        finally:
            vmm.close()

    def test_vmm_dense_tiled_store_alignment_and_physical_growth(self) -> None:
        """Tiled H-inverse world stores stay inside the 32-row-aligned dense VMM mapping across physical growth."""
        tmpl = newton.ModelBuilder()
        # Two articulated chains per world (non-aliased) with enough touching links to exceed 32 dense rows.
        for arm_x in (-0.35, 0.35):
            parent = -1
            arm_joints = []
            for k in range(8):
                b = tmpl.add_link(xform=wp.transform((arm_x, 0.0, 0.09 + 0.08 * k), wp.quat_identity()))
                tmpl.add_shape_box(b, hx=0.06, hy=0.06, hz=0.04)
                j = tmpl.add_joint_revolute(
                    parent=parent,
                    child=b,
                    parent_xform=wp.transform(
                        (arm_x if k == 0 else 0.0, 0.0, 0.05 if k == 0 else 0.04), wp.quat_identity()
                    ),
                    child_xform=wp.transform((0.0, 0.0, -0.04), wp.quat_identity()),
                    axis=(0.0, 1.0, 0.0),
                    limit_lower=-0.5,
                    limit_upper=0.5,
                )
                arm_joints.append(j)
                parent = b
            tmpl.add_articulation(arm_joints)
        tmpl.add_ground_plane()
        builder = newton.ModelBuilder()
        builder.replicate(tmpl, copy_count=1024, spacing=(2.0, 2.0, 0.0))
        model = builder.finalize(device="cuda:0")
        pipe = newton.CollisionPipeline(model, include_static_kinematic_pairs=False)
        contacts = pipe.contacts()
        common = {
            "articulation_constraint_max": 256,
            "free_body_constraint_max": 64,
            "enable_joint_limits": True,
            "pinch_blocks": False,
            "deterministic": wp.DeterministicMode.RUN_TO_RUN,
            "warn_constraint_overflow": False,
        }
        with kernel_overrides({"hinv_jt_kernel": "tiled"}):
            dense = SolverSteel(model, **common)
            with self.assertWarnsRegex(NewtonWarning, "matrix-free VMM buffers falling back"):
                vmm = _make_vmm_solver(
                    model,
                    **common,
                    virtual_memory_buffers=True,
                    virtual_memory_min_worlds=0,
                    virtual_memory_growth="sync",
                    virtual_memory_initial_rows=1,
                    virtual_memory_row_block=3,
                )
        try:
            self.assertTrue(vmm._vmm_dense_enabled)
            self.assertTrue(any(vmm._execution_plan.use_tiled_hinv_jt(s) for s in vmm._size_groups))
            st0 = vmm.virtual_memory_stats()
            self.assertEqual(st0["mapped_dense_rows"], 32)
            init_res = st0["dense_resident_bytes"]
            self.assertLess(init_res, st0["dense_virtual_bytes"])

            s_d, s_v, ctrl = model.state(), model.state(), model.control()
            newton.eval_fk(model, s_d.joint_q, s_d.joint_qd, s_d)
            newton.eval_fk(model, s_v.joint_q, s_v.joint_qd, s_v)
            for _ in range(4):
                s_d.clear_forces()
                s_v.clear_forces()
                pipe.collide(s_d, contacts)
                dense.step(s_d, s_d, ctrl, contacts, 1.0 / 240.0)
                vmm.step(s_v, s_v, ctrl, contacts, 1.0 / 240.0)
                wp.synchronize()
                np.testing.assert_array_equal(s_v.body_q.numpy().view(np.uint32), s_d.body_q.numpy().view(np.uint32))
                np.testing.assert_array_equal(s_v.body_qd.numpy().view(np.uint32), s_d.body_qd.numpy().view(np.uint32))
            # Force growth across a physical 2 MiB boundary with a non-multiple row block.
            vmm.ensure_virtual_memory_rows(dense_rows=65)
            st1 = vmm.virtual_memory_stats()
            self.assertEqual(st1["mapped_dense_rows"] % 32, 0)
            self.assertGreater(st1["dense_resident_bytes"], init_res)
        finally:
            vmm.close()

    def test_vmm_dense_excludes_torsion_and_large_articulation(self) -> None:
        """Host contact torsion and >128-DOF dense_trisolve disable dense VMM; device torsion enables dense VMM safely."""
        for device_torsion in (False, True):
            tmpl = newton.ModelBuilder()
            tmpl.add_custom_attribute(
                newton.ModelBuilder.CustomAttribute(
                    name="min_torsional_patch_radius",
                    frequency=newton.Model.AttributeFrequency.SHAPE,
                    assignment=newton.Model.AttributeAssignment.MODEL,
                    dtype=float,
                    default=0.0,
                    namespace="steel",
                )
            )
            cfg = newton.ModelBuilder.ShapeConfig(
                mu=0.6,
                mu_torsional=0.1,
                friction_mode=int(newton.ShapeFrictionMode.SLIDING_TORSIONAL),
            )
            for bx in (-0.25, 0.25):
                parent = -1
                arm_joints = []
                for k in range(8):
                    b = tmpl.add_link(xform=wp.transform((bx, 0.0, 0.1 + 0.12 * k), wp.quat_identity()))
                    if k == 0:
                        tmpl.add_shape_box(
                            b,
                            hx=0.08,
                            hy=0.08,
                            hz=0.08,
                            cfg=cfg,
                            custom_attributes={"steel:min_torsional_patch_radius": 0.05},
                        )
                    j = tmpl.add_joint_revolute(
                        parent=parent,
                        child=b,
                        parent_xform=wp.transform(
                            (bx if k == 0 else 0.0, 0.0, 0.25 if k == 0 else 0.06), wp.quat_identity()
                        ),
                        child_xform=wp.transform((0.0, 0.0, 0.15 if k == 0 else -0.06), wp.quat_identity()),
                        axis=(0.0, 0.0, 1.0),
                    )
                    arm_joints.append(j)
                    parent = b
                tmpl.add_articulation(arm_joints)
            tmpl.add_ground_plane()
            builder = newton.ModelBuilder()
            builder.replicate(tmpl, copy_count=128, spacing=(1.5, 1.5, 0.0))
            model = builder.finalize(device="cuda:0")
            pipe = newton.CollisionPipeline(model, include_static_kinematic_pairs=False)
            contacts = pipe.contacts()
            common = {
                "articulation_constraint_max": 512,
                "free_body_constraint_max": 64,
                "contact_torsion_device": device_torsion,
                "pinch_blocks": False,
                "deterministic": wp.DeterministicMode.RUN_TO_RUN,
                "warn_constraint_overflow": False,
            }
            dense = SolverSteel(model, **common)
            with self.assertWarnsRegex(NewtonWarning, "matrix-free VMM buffers falling back"):
                vmm = _make_vmm_solver(
                    model,
                    **common,
                    virtual_memory_buffers=True,
                    virtual_memory_min_worlds=0,
                    virtual_memory_growth="sync",
                    virtual_memory_initial_rows=32,
                )
            try:
                self.assertTrue(vmm._contact_torsion_enabled)
                self.assertEqual(vmm._vmm_dense_enabled, device_torsion)
                s_d, s_v, ctrl = model.state(), model.state(), model.control()
                newton.eval_fk(model, s_d.joint_q, s_d.joint_qd, s_d)
                newton.eval_fk(model, s_v.joint_q, s_v.joint_qd, s_v)
                pipe.collide(s_d, contacts)
                dense.step(s_d, s_d, ctrl, contacts, 1.0 / 240.0)
                vmm.step(s_v, s_v, ctrl, contacts, 1.0 / 240.0)
                wp.synchronize()
                np.testing.assert_array_equal(s_v.body_q.numpy().view(np.uint32), s_d.body_q.numpy().view(np.uint32))
            finally:
                vmm.close()

        # >128-DOF articulation + second articulation per world (non-aliased dense_trisolve route).
        tmpl_big = newton.ModelBuilder()
        parent = -1
        big_joints = []
        for k in range(130):
            b = tmpl_big.add_link(xform=wp.transform((0.0, 0.0, 0.1 + 0.02 * k), wp.quat_identity()))
            tmpl_big.add_shape_box(b, hx=0.01, hy=0.01, hz=0.008)
            j = tmpl_big.add_joint_revolute(
                parent=parent,
                child=b,
                parent_xform=wp.transform((0.0, 0.0, 0.01 if k > 0 else 0.09), wp.quat_identity()),
                child_xform=wp.transform((0.0, 0.0, -0.01), wp.quat_identity()),
                axis=(0.0, 1.0, 0.0),
            )
            big_joints.append(j)
            parent = b
        tmpl_big.add_articulation(big_joints)
        b2 = tmpl_big.add_link(xform=wp.transform((0.5, 0.0, 0.1), wp.quat_identity()))
        tmpl_big.add_shape_box(b2, hx=0.05, hy=0.05, hz=0.05)
        j2 = tmpl_big.add_joint_revolute(
            parent=-1,
            child=b2,
            parent_xform=wp.transform((0.5, 0.0, 0.2), wp.quat_identity()),
            child_xform=wp.transform((0.0, 0.0, 0.1), wp.quat_identity()),
            axis=(0.0, 1.0, 0.0),
        )
        tmpl_big.add_articulation([j2])
        tmpl_big.add_ground_plane()
        b_big = newton.ModelBuilder()
        b_big.replicate(tmpl_big, copy_count=16, spacing=(2.0, 2.0, 0.0))
        m_big = b_big.finalize(device="cuda:0")
        with self.assertWarnsRegex(NewtonWarning, "matrix-free VMM buffers falling back"):
            s_big = _make_vmm_solver(
                m_big,
                articulation_constraint_max=256,
                free_body_constraint_max=64,
                pinch_blocks=False,
                virtual_memory_buffers=True,
                virtual_memory_min_worlds=0,
                virtual_memory_growth="sync",
            )
        try:
            self.assertFalse(s_big._vmm_dense_enabled)
        finally:
            s_big.close()

    def test_vmm_cpu_noop_and_closed_cuda_guards(self) -> None:
        """CPU solvers treat ensure/close as no-ops; closed CUDA solvers reject step, reset, and notify."""
        m_cpu = _build_box_stack_scene(4, boxes_per_world=1, device="cpu")
        with self.assertWarnsRegex(NewtonWarning, "matrix-free VMM buffers falling back"):
            s_cpu = SolverSteel(m_cpu, virtual_memory_buffers=True)
        self.assertEqual(s_cpu.ensure_virtual_memory_rows(full=True), 0)
        s_cpu.close()

        m_gpu = _build_box_stack_scene(512, boxes_per_world=1, device="cuda:0")
        pipe = newton.CollisionPipeline(m_gpu, include_static_kinematic_pairs=False, rigid_contact_max=524288)
        contacts = pipe.contacts()
        s_gpu = _make_vmm_solver(
            m_gpu,
            free_body_constraint_max=512,
            friction_anchor_beta=0.2,
            virtual_memory_buffers=True,
            virtual_memory_min_worlds=0,
            virtual_memory_growth="sync",
        )
        state = m_gpu.state()
        ctrl = m_gpu.control()
        s_gpu.close()
        with self.assertRaises(RuntimeError):
            s_gpu.step(state, state, ctrl, contacts, 1.0 / 240.0)
        with self.assertRaises(RuntimeError):
            s_gpu.reset(state)
        with self.assertRaises(RuntimeError):
            s_gpu.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)

    def test_vmm_pinned_int32_close_retry(self) -> None:
        """CudaPinnedInt32.close retains failed handles for retry without double-freeing released ones."""
        pinned = _vmm.CudaPinnedInt32(2, wp.get_device("cuda:0"))
        real_lib = pinned._lib
        calls = {"ev": 0, "mem": 0}

        class _ProxyLib:
            def __getattr__(self, name):
                return getattr(real_lib, name)

            def cuEventDestroy_v2(self, ev):
                calls["ev"] += 1
                if calls["ev"] == 1:
                    return 999
                return real_lib.cuEventDestroy_v2(ev)

            def cuMemFreeHost(self, ptr):
                calls["mem"] += 1
                if calls["mem"] == 1:
                    return 999
                return real_lib.cuMemFreeHost(ptr)

        pinned._lib = _ProxyLib()
        with self.assertRaises(RuntimeError):
            pinned.close()
        self.assertFalse(pinned._closed)
        self.assertEqual(calls, {"ev": 1, "mem": 1})
        # Second close retries both and succeeds; third close is a no-op.
        pinned.close()
        self.assertTrue(pinned._closed)
        self.assertEqual(calls, {"ev": 2, "mem": 2})
        pinned.close()
        self.assertEqual(calls, {"ev": 2, "mem": 2})

    def test_vmm_friction_patches_capture_guard_snapshot_and_count_driven_growth(self) -> None:
        """Partial patches fail upfront in capture, fully mapped capture/snapshot work, and contact counts drive growth."""
        # 2048 worlds x 4 box-ground contacts = ~8192 contacts per box; use 10 boxes/world (~81920 > 65536) for count-driven growth.
        tmpl = newton.ModelBuilder()
        for k in range(10):
            b = tmpl.add_body(xform=wp.transform((0.35 * k, 0.0, 0.05), wp.quat_identity()))
            tmpl.add_shape_box(b, hx=0.05, hy=0.05, hz=0.05)
        tmpl.add_ground_plane()
        builder = newton.ModelBuilder()
        builder.replicate(tmpl, copy_count=2048, spacing=(4.0, 0.5, 0.0))
        model = builder.finalize(device="cuda:0")
        pipe = newton.CollisionPipeline(
            model, include_static_kinematic_pairs=False, rigid_contact_max=524288, contact_matching="latest"
        )
        contacts = pipe.contacts()
        common = {
            "free_body_constraint_max": 128,
            "friction_anchor_beta": 0.2,
            "deterministic": wp.DeterministicMode.RUN_TO_RUN,
            "warn_constraint_overflow": False,
        }
        dense = SolverSteel(model, **common)
        vmm = _make_vmm_solver(
            model,
            **common,
            virtual_memory_buffers=True,
            virtual_memory_min_worlds=0,
            virtual_memory_growth="sync",
            virtual_memory_initial_rows=32,
            virtual_memory_row_block=32,
        )
        try:
            self.assertTrue(vmm.virtual_memory_stats()["patch_vmm_enabled"])
            self.assertEqual(vmm.virtual_memory_stats()["patch_active_capacity"], 65536)

            s_d, s_v, ctrl = model.state(), model.state(), model.control()
            newton.eval_fk(model, s_d.joint_q, s_d.joint_qd, s_d)
            newton.eval_fk(model, s_v.joint_q, s_v.joint_qd, s_v)
            pipe.collide(s_d, contacts)
            n_contacts = int(contacts.rigid_contact_count.numpy()[0])
            self.assertGreater(n_contacts, 65536)

            # Upfront capture guard must reject partial patches before step work.
            with self.assertRaises(RuntimeError):
                with wp.ScopedCapture(device="cuda:0"):
                    vmm.step(s_v, s_v, ctrl, contacts, 1.0 / 240.0)

            # Eager step triggers count-driven growth past 65536 and matches dense bitwise.
            dense.step(s_d, s_d, ctrl, contacts, 1.0 / 240.0)
            vmm.step(s_v, s_v, ctrl, contacts, 1.0 / 240.0)
            wp.synchronize()
            self.assertGreater(vmm.virtual_memory_stats()["patch_active_capacity"], 65536)
            np.testing.assert_array_equal(s_v.body_q.numpy().view(np.uint32), s_d.body_q.numpy().view(np.uint32))

            # Fully mapped capture/replay and history snapshot/restore succeed.
            vmm.ensure_virtual_memory_rows(full=True)
            vmm._friction_patches.reserve_history_snapshot()
            vmm._friction_patches.snapshot_history()
            with wp.ScopedCapture(device="cuda:0") as cap:
                vmm.step(s_v, s_v, ctrl, contacts, 1.0 / 240.0)
            wp.capture_launch(cap.graph)
            vmm._friction_patches.restore_history()
            wp.synchronize()
        finally:
            vmm.close()

    def test_vmm_captured_policy_b_overflow_cascade_recapture_and_parity(self) -> None:
        """Captured Policy B VMM clamps patches + MF safely under memcheck, latches overflow, regrows, recaptures, and matches dense."""
        # 2048 worlds x 10 boxes/world (~81,920 contacts > 65,536 initial patch cap; >32 MF rows/world).
        tmpl = newton.ModelBuilder()
        for k in range(10):
            b = tmpl.add_body(xform=wp.transform((0.35 * k, 0.0, 0.05), wp.quat_identity()))
            tmpl.add_shape_box(b, hx=0.05, hy=0.05, hz=0.05)
        tmpl.add_ground_plane()
        builder = newton.ModelBuilder()
        builder.replicate(tmpl, copy_count=2048, spacing=(4.0, 0.5, 0.0))
        model = builder.finalize(device="cuda:0")
        pipe = newton.CollisionPipeline(
            model, include_static_kinematic_pairs=False, rigid_contact_max=524288, contact_matching="latest"
        )
        contacts = pipe.contacts()
        common = {
            "free_body_constraint_max": 128,
            "friction_anchor_beta": 0.2,
            "contact_warmstart": True,
            "deterministic": wp.DeterministicMode.RUN_TO_RUN,
            "warn_constraint_overflow": False,
        }
        dense = SolverSteel(model, **common)
        vmm = _make_vmm_solver(
            model,
            **common,
            virtual_memory_buffers=True,
            virtual_memory_min_worlds=0,
            virtual_memory_growth="next_step",
            virtual_memory_initial_rows=32,
            virtual_memory_row_block=32,
        )
        try:
            st0 = vmm.virtual_memory_stats()
            self.assertTrue(st0["patch_vmm_enabled"])
            self.assertEqual(st0["patch_active_capacity"], 65536)
            self.assertEqual(st0["mapped_mf_rows"], 32)
            gen0 = vmm.vmm_mapping_generation

            s_d0, s_d1 = model.state(), model.state()
            s_v0, s_v1 = model.state(), model.state()
            ctrl = model.control()
            newton.eval_fk(model, s_d0.joint_q, s_d0.joint_qd, s_d0)
            newton.eval_fk(model, s_v0.joint_q, s_v0.joint_qd, s_v0)
            pipe.collide(s_d0, contacts)
            raw_before = int(contacts.rigid_contact_count.numpy()[0])
            self.assertGreater(raw_before, 65536)

            # Capture partially mapped Policy B graph (must succeed without pre-mapping to full).
            with wp.ScopedCapture(device="cuda:0") as cap1:
                vmm.step(s_v0, s_v1, ctrl, contacts, 1.0 / 240.0)
            wp.capture_launch(cap1.graph)
            wp.synchronize()

            # Raw caller contact count must remain unmutated.
            self.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), raw_before)
            # Overflow flags + distinct VMM_PATCH cause column must latch across worlds.
            self.assertTrue(bool(np.all(vmm.constraint_overflow.numpy()[: model.world_count])))
            causes = vmm._overflow_causes.numpy()[: model.world_count]
            self.assertTrue(bool(np.all(causes[:, int(_OVERFLOW_CAUSE_VMM_PATCH)] != 0)))
            st1 = vmm.virtual_memory_stats()
            self.assertTrue(st1["sticky_overflow_patch"])
            self.assertGreater(st1["sticky_demand_patch"], 65536)
            # Warm-start previous slots in dropped tail [65536, raw_before) must all be -1.
            self.assertTrue(bool(np.all(vmm._ws_prev_dense_slot.numpy()[65536:raw_before] == -1)))
            self.assertTrue(bool(np.all(vmm._ws_prev_mf_slot.numpy()[65536:raw_before] == -1)))
            self.assertTrue(bool(np.all(vmm._ws_prev_propagation_slot.numpy()[65536:raw_before] == -1)))

            # Regrow on host from the patch overflow; patch capacity grows and generation increments.
            grew = vmm.grow_virtual_memory(margin_factor=1.25)
            self.assertTrue(grew)
            gen1 = vmm.vmm_mapping_generation
            self.assertGreater(gen1, gen0)
            self.assertGreater(vmm.virtual_memory_stats()["patch_active_capacity"], 65536)
            # Explicit overflow acknowledgment remains True independently of growth.
            self.assertTrue(vmm.acknowledge_virtual_memory_overflow())
            self.assertFalse(vmm.acknowledge_virtual_memory_overflow())

            # Exercise a second MF overflow exposed once patch capacity admits all contacts,
            # then recover purely via grow_virtual_memory() (no manual ensure_virtual_memory_rows).
            newton.eval_fk(model, s_v0.joint_q, s_v0.joint_qd, s_v0)
            vmm.reset(s_v0)
            pipe.collide(s_v0, contacts)
            if vmm.virtual_memory_stats()["mapped_mf_rows"] < 128:
                with wp.ScopedCapture(device="cuda:0") as cap_mf:
                    vmm.step(s_v0, s_v1, ctrl, contacts, 1.0 / 240.0)
                wp.capture_launch(cap_mf.graph)
                wp.synchronize()
                if vmm.virtual_memory_stats()["sticky_overflow_mf"]:
                    self.assertTrue(vmm.grow_virtual_memory(margin_factor=1.25))
                    self.assertGreater(vmm.vmm_mapping_generation, gen1)
                    self.assertTrue(vmm.acknowledge_virtual_memory_overflow())

            # Clean reset of both arms and recapture at grown capacity -> exact uint32 parity.
            newton.eval_fk(model, s_d0.joint_q, s_d0.joint_qd, s_d0)
            newton.eval_fk(model, s_v0.joint_q, s_v0.joint_qd, s_v0)
            dense.reset(s_d0)
            vmm.reset(s_v0)
            pipe.collide(s_d0, contacts)
            with wp.ScopedCapture(device="cuda:0") as cap2:
                vmm.step(s_v0, s_v1, ctrl, contacts, 1.0 / 240.0)
            dense.step(s_d0, s_d1, ctrl, contacts, 1.0 / 240.0)
            wp.capture_launch(cap2.graph)
            wp.synchronize()
            self.assertFalse(bool(np.any(vmm.constraint_overflow.numpy())))
            np.testing.assert_array_equal(s_v1.body_q.numpy().view(np.uint32), s_d1.body_q.numpy().view(np.uint32))
            np.testing.assert_array_equal(s_v1.body_qd.numpy().view(np.uint32), s_d1.body_qd.numpy().view(np.uint32))
        finally:
            vmm.close()

    def test_vmm_captured_policy_b_sleeping_contact_f_tail_zeroed(self) -> None:
        """Captured Policy B with sleeping zeroes both published CONTACT_F and persistent force history in dropped tail."""
        tmpl = newton.ModelBuilder()
        SolverSteel.register_custom_attributes(tmpl)
        for k in range(10):
            b = tmpl.add_body(xform=wp.transform((0.35 * k, 0.0, 0.05), wp.quat_identity()))
            tmpl.add_shape_box(b, hx=0.05, hy=0.05, hz=0.05)
        tmpl.add_ground_plane()
        builder = newton.ModelBuilder()
        SolverSteel.register_custom_attributes(builder)
        builder.replicate(tmpl, copy_count=2048, spacing=(4.0, 0.5, 0.0))
        model = builder.finalize(device="cuda:0")
        pipe = newton.CollisionPipeline(
            model, include_static_kinematic_pairs=False, rigid_contact_max=524288, contact_matching="latest"
        )
        contacts = pipe.contacts()
        vmm = _make_vmm_solver(
            model,
            free_body_constraint_max=128,
            friction_anchor_beta=0.2,
            enable_sleeping=True,
            sleep_skip_constraints=True,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            warn_constraint_overflow=False,
            virtual_memory_buffers=True,
            virtual_memory_min_worlds=0,
            virtual_memory_growth="next_step",
            virtual_memory_initial_rows=32,
            virtual_memory_row_block=32,
        )
        try:
            s0, s1, ctrl = model.state(), model.state(), model.control()
            newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
            pipe.collide(s0, contacts)
            raw_n = int(contacts.rigid_contact_count.numpy()[0])
            self.assertGreater(raw_n, 65536)
            obs = vmm.observables({vmm.ObservableKind.CONTACT_F}, contacts=contacts)
            # Poison tail of contact_f and persistent sleeping force history before replay.
            obs.contact_f.fill_(wp.spatial_vector(99.0, 99.0, 99.0, 0.0, 0.0, 0.0))
            vmm._sleeping.contact_force_history.fill_(wp.vec3(77.0, 77.0, 77.0))
            with wp.ScopedCapture(device="cuda:0") as cap:
                vmm.step(s0, s1, ctrl, contacts, 1.0 / 240.0, observables=obs)
            wp.capture_launch(cap.graph)
            wp.synchronize()
            cf = obs.contact_f.numpy()[65536:raw_n]
            hist = vmm._sleeping.contact_force_history.numpy()[65536:raw_n]
            np.testing.assert_array_equal(cf, np.zeros_like(cf))
            np.testing.assert_array_equal(hist, np.zeros_like(hist))

            # Shrinking-count replay on the same captured graph must zero the newly dropped [100, raw_n) tail.
            contacts.rigid_contact_count.fill_(100)
            wp.capture_launch(cap.graph)
            wp.synchronize()
            cf_shrink = obs.contact_f.numpy()[100:raw_n]
            hist_shrink = vmm._sleeping.contact_force_history.numpy()[100:raw_n]
            np.testing.assert_array_equal(cf_shrink, np.zeros_like(cf_shrink))
            np.testing.assert_array_equal(hist_shrink, np.zeros_like(hist_shrink))

            # Grow, restore full contact count, and verify the next live step populates non-zero history.
            self.assertTrue(vmm.grow_virtual_memory(margin_factor=1.25))
            newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
            vmm.reset(s0)
            pipe.collide(s0, contacts)
            vmm.step(s0, s1, ctrl, contacts, 1.0 / 240.0, observables=obs)
            wp.synchronize()
            live_hist = vmm._sleeping.contact_force_history.numpy()[:raw_n]
            self.assertGreater(float(np.abs(live_hist).max()), 0.0)
        finally:
            vmm.close()

    def test_vmm_compact_friction_history_keeps_mf_virtual(self) -> None:
        """Compact friction history disables patch VMM while keeping MF VMM active and matching dense."""
        tmpl = newton.ModelBuilder()
        b = tmpl.add_body(xform=wp.transform((0.0, 0.0, 0.05), wp.quat_identity()))
        tmpl.add_shape_box(b, hx=0.05, hy=0.05, hz=0.05)
        tmpl.add_ground_plane()
        builder = newton.ModelBuilder()
        builder.replicate(tmpl, copy_count=2048, spacing=(1.0, 1.0, 0.0))
        model = builder.finalize(device="cuda:0")
        pipe = newton.CollisionPipeline(model, include_static_kinematic_pairs=False, rigid_contact_max=524288)
        contacts = pipe.contacts()
        common = {
            "free_body_constraint_max": 512,
            "friction_anchor_beta": 0.2,
            "friction_history_compact": True,
            "friction_locations_max": 1024,
            "deterministic": wp.DeterministicMode.RUN_TO_RUN,
            "warn_constraint_overflow": False,
        }
        dense = SolverSteel(model, **common)
        vmm = _make_vmm_solver(
            model,
            **common,
            virtual_memory_buffers=True,
            virtual_memory_min_worlds=0,
            virtual_memory_initial_rows=32,
            virtual_memory_row_block=32,
        )
        try:
            st = vmm.virtual_memory_stats()
            self.assertTrue(st["enabled"])
            self.assertFalse(st["patch_vmm_enabled"])
            self.assertGreater(st["mf_virtual_bytes"], 0)
            s_d0, s_d1 = model.state(), model.state()
            s_v0, s_v1 = model.state(), model.state()
            ctrl = model.control()
            newton.eval_fk(model, s_d0.joint_q, s_d0.joint_qd, s_d0)
            newton.eval_fk(model, s_v0.joint_q, s_v0.joint_qd, s_v0)
            for _ in range(3):
                pipe.collide(s_d0, contacts)
                dense.step(s_d0, s_d1, ctrl, contacts, 1.0 / 240.0)
                vmm.step(s_v0, s_v1, ctrl, contacts, 1.0 / 240.0)
                s_d0, s_d1 = s_d1, s_d0
                s_v0, s_v1 = s_v1, s_v0
            wp.synchronize()
            np.testing.assert_array_equal(s_v0.body_q.numpy().view(np.uint32), s_d0.body_q.numpy().view(np.uint32))
            np.testing.assert_array_equal(s_v0.body_qd.numpy().view(np.uint32), s_d0.body_qd.numpy().view(np.uint32))
        finally:
            vmm.close()

    def test_vmm_pinned_int32_compound_init_failure_retains_retry_owner(self) -> None:
        """Compound cuEventCreate + cuMemFreeHost failure retains a reachable retry owner and frees exactly once."""
        free_calls: list[int] = []
        fail_free = {"count": 1}

        class _StubLib:
            def cuMemHostAlloc(self, ptr_ref, nbytes, flags):
                ptr_ref._obj.value = 0x12340000
                return 0

            def cuEventCreate(self, ev_ref, flags):
                return 2  # CUDA_ERROR_OUT_OF_MEMORY

            def cuMemFreeHost(self, ptr):
                free_calls.append(int(ptr.value))
                if fail_free["count"] > 0:
                    fail_free["count"] -= 1
                    return 700
                return 0

        _vmm._PENDING_PINNED_FREES.clear()
        with mock.patch.object(_vmm, "_load_libcuda", return_value=_StubLib()):
            with self.assertRaises(RuntimeError):
                _vmm.CudaPinnedInt32(1, self.device)
        # First free failed during __init__; owner must remain pending.
        self.assertEqual(len(_vmm._PENDING_PINNED_FREES), 1)
        self.assertEqual(free_calls, [0x12340000])
        # Retry drains pending owner and frees exactly once; second drain is a no-op.
        self.assertEqual(_vmm.drain_pending_pinned_frees(), 0)
        self.assertEqual(free_calls, [0x12340000, 0x12340000])
        self.assertEqual(_vmm.drain_pending_pinned_frees(), 0)
        self.assertEqual(len(free_calls), 2)

    def test_vmm_grow_failure_preserves_sticky_demand_for_retry(self) -> None:
        """Failed grow_virtual_memory preserves sticky demand (including partial cross-pool success) so retry succeeds."""
        tmpl = newton.ModelBuilder()
        for k in range(10):
            b = tmpl.add_body(xform=wp.transform((0.35 * k, 0.0, 0.05), wp.quat_identity()))
            tmpl.add_shape_box(b, hx=0.05, hy=0.05, hz=0.05)
        tmpl.add_ground_plane()
        builder = newton.ModelBuilder()
        builder.replicate(tmpl, copy_count=2048, spacing=(4.0, 0.5, 0.0))
        model = builder.finalize(device="cuda:0")
        newton.CollisionPipeline(model, include_static_kinematic_pairs=False, rigid_contact_max=524288)
        vmm = _make_vmm_solver(
            model,
            free_body_constraint_max=128,
            friction_anchor_beta=0.2,
            warn_constraint_overflow=False,
            virtual_memory_buffers=True,
            virtual_memory_min_worlds=0,
            virtual_memory_growth="next_step",
            virtual_memory_initial_rows=32,
            virtual_memory_row_block=32,
        )
        try:
            # Seed sticky demand on both MF and patch pools above initial capacities.
            vmm._vmm_mf_sticky_demand.fill_(96)
            vmm._vmm_patch_sticky_demand.fill_(100000)
            gen0 = vmm.vmm_mapping_generation
            orig_ensure = vmm.ensure_virtual_memory_rows
            patch_fail = {"once": True}

            def _flaky_ensure(*, mf_rows=None, dense_rows=None, patch_capacity=None, full=False):
                if patch_capacity is not None and patch_fail["once"]:
                    patch_fail["once"] = False
                    raise RuntimeError("simulated patch OOM")
                return orig_ensure(mf_rows=mf_rows, dense_rows=dense_rows, patch_capacity=patch_capacity, full=full)

            with mock.patch.object(vmm, "ensure_virtual_memory_rows", side_effect=_flaky_ensure):
                with self.assertRaises(RuntimeError):
                    vmm.grow_virtual_memory(margin_factor=1.0)
            # MF succeeded (generation bumped, MF sticky cleared), patch failed (patch sticky preserved!).
            self.assertGreater(vmm.vmm_mapping_generation, gen0)
            self.assertGreaterEqual(vmm.virtual_memory_stats()["mapped_mf_rows"], 96)
            self.assertEqual(int(vmm._vmm_mf_sticky_demand.numpy()[0]), 0)
            self.assertEqual(int(vmm._vmm_patch_sticky_demand.numpy()[0]), 100000)

            # Retry now succeeds for the patch pool without needing another truncated step.
            gen1 = vmm.vmm_mapping_generation
            self.assertTrue(vmm.grow_virtual_memory(margin_factor=1.0))
            self.assertGreater(vmm.vmm_mapping_generation, gen1)
            self.assertGreaterEqual(vmm.virtual_memory_stats()["patch_active_capacity"], 100000)
            self.assertEqual(int(vmm._vmm_patch_sticky_demand.numpy()[0]), 0)
        finally:
            vmm.close()

    def test_vmm_is_stream_capturing_rejects_driver_error_and_invalidated(self) -> None:
        """is_stream_capturing raises RuntimeError on driver query failure or invalidated capture state."""
        stream = wp.get_stream(self.device)

        class _ErrLib:
            def cuStreamIsCapturing(self, st_ptr, status_ref):
                return 700

        with mock.patch.object(_vmm, "_load_libcuda", return_value=_ErrLib()):
            with self.assertRaises(RuntimeError):
                _vmm.is_stream_capturing(stream)

        class _InvLib:
            def cuStreamIsCapturing(self, st_ptr, status_ref):
                status_ref._obj.value = 2  # CU_STREAM_CAPTURE_STATUS_INVALIDATED
                return 0

        with mock.patch.object(_vmm, "_load_libcuda", return_value=_InvLib()):
            with self.assertRaises(RuntimeError):
                _vmm.is_stream_capturing(stream)

    def test_vmm_auto_eager_warmup_prepare_for_capture_zero_truncation_and_parity(self) -> None:
        """Default auto growth runs eager warmup with zero truncation, prepares 1.5x headroom, and matches dense under capture."""
        tmpl = newton.ModelBuilder()
        # 2-link arm + 4 free boxes per world -> exercises MF + Dense + Friction-Patch VMM together.
        base = tmpl.add_link(xform=wp.transform((0.0, 0.0, 0.3), wp.quat_identity()))
        tmpl.add_shape_box(base, hx=0.05, hy=0.05, hz=0.05)
        j0 = tmpl.add_joint_fixed(-1, base)
        l1 = tmpl.add_link(xform=wp.transform((0.15, 0.0, 0.3), wp.quat_identity()))
        tmpl.add_shape_box(l1, hx=0.04, hy=0.04, hz=0.04)
        j1 = tmpl.add_joint_revolute(base, l1, axis=(0.0, 1.0, 0.0))
        tmpl.add_articulation([j0, j1])
        for k in range(4):
            b = tmpl.add_body(xform=wp.transform((0.35 + 0.15 * k, 0.0, 0.05), wp.quat_identity()))
            tmpl.add_shape_box(b, hx=0.05, hy=0.05, hz=0.05)
        tmpl.add_ground_plane()
        builder = newton.ModelBuilder()
        builder.replicate(tmpl, copy_count=1024, spacing=(2.0, 1.0, 0.0))
        model = builder.finalize(device="cuda:0")
        pipe = newton.CollisionPipeline(model, include_static_kinematic_pairs=False, rigid_contact_max=524288)
        contacts = pipe.contacts()
        common = {
            "articulation_constraint_max": 256,
            "free_body_constraint_max": 512,
            "friction_anchor_beta": 0.2,
            "deterministic": wp.DeterministicMode.RUN_TO_RUN,
            "warn_constraint_overflow": False,
        }
        dense = SolverSteel(model, **common)
        vmm = _make_vmm_solver(model, **common, virtual_memory_buffers=True, virtual_memory_min_worlds=0)
        try:
            self.assertEqual(vmm.virtual_memory_stats()["growth_policy"], "auto")
            s_d0, s_d1 = model.state(), model.state()
            s_v0, s_v1 = model.state(), model.state()
            ctrl = model.control()
            newton.eval_fk(model, s_d0.joint_q, s_d0.joint_qd, s_d0)
            newton.eval_fk(model, s_v0.joint_q, s_v0.joint_qd, s_v0)

            # Eager warmup: zero truncation, zero overflow, tracks peak demand.
            for _ in range(3):
                pipe.collide(s_d0, contacts)
                dense.step(s_d0, s_d1, ctrl, contacts, 1.0 / 240.0)
                vmm.step(s_v0, s_v1, ctrl, contacts, 1.0 / 240.0)
                s_d0, s_d1 = s_d1, s_d0
                s_v0, s_v1 = s_v1, s_v0
            wp.synchronize()
            self.assertFalse(bool(np.any(vmm.constraint_overflow.numpy())))
            st = vmm.virtual_memory_stats()
            self.assertFalse(st["sticky_overflow_mf"])
            self.assertFalse(st["sticky_overflow_dense"])
            self.assertFalse(st["sticky_overflow_patch"])
            self.assertGreater(st["peak_demand_mf"], 0)
            self.assertGreater(st["peak_demand_patch"], 0)

            # Prepare 1.5x headroom before capture.
            prep = vmm.prepare_for_capture(margin_factor=1.5)
            for key in ("mf", "patch"):
                if prep[key]["peak"] > 0:
                    expected_min = min(prep[key]["hard_cap"], int(np.ceil(prep[key]["peak"] * 1.5)))
                    self.assertGreaterEqual(prep[key]["mapped"], expected_min)

            # Captured step matches dense bitwise with zero overflows.
            pipe.collide(s_d0, contacts)
            with wp.ScopedCapture(device="cuda:0") as cap:
                vmm.step(s_v0, s_v1, ctrl, contacts, 1.0 / 240.0)
            dense.step(s_d0, s_d1, ctrl, contacts, 1.0 / 240.0)
            wp.capture_launch(cap.graph)
            wp.synchronize()
            self.assertFalse(bool(np.any(vmm.constraint_overflow.numpy())))
            np.testing.assert_array_equal(s_v1.body_q.numpy().view(np.uint32), s_d1.body_q.numpy().view(np.uint32))
            np.testing.assert_array_equal(s_v1.body_qd.numpy().view(np.uint32), s_d1.body_qd.numpy().view(np.uint32))
        finally:
            vmm.close()

    def test_vmm_captured_dense_overflow_isolated_cause_and_checkpoint_replay_parity(self) -> None:
        """Captured dense VMM spike sets isolated _OVERFLOW_CAUSE_VMM_DENSE, grows before reset, and replays bitwise."""
        # 2-link articulated chain resting on ground with joint limits -> >32 dense rows per world, zero free bodies.
        tmpl = newton.ModelBuilder()
        links = []
        joints = []
        for i in range(6):
            parent = -1 if i == 0 else links[-1]
            lk = tmpl.add_link(xform=wp.transform((0.12 * i, 0.0, 0.05), wp.quat_identity()))
            tmpl.add_shape_box(lk, hx=0.05, hy=0.05, hz=0.05)
            j = (
                tmpl.add_joint_free(lk)
                if i == 0
                else tmpl.add_joint_revolute(parent, lk, axis=(0.0, 1.0, 0.0), limit_lower=-0.1, limit_upper=0.1)
            )
            links.append(lk)
            joints.append(j)
        tmpl.add_articulation(joints)
        # Add a second small articulation per world so _jy_world_aliased is False and dense _J_world VMM activates.
        lk2 = tmpl.add_link(xform=wp.transform((0.0, 0.4, 0.05), wp.quat_identity()))
        tmpl.add_shape_box(lk2, hx=0.05, hy=0.05, hz=0.05)
        j2 = tmpl.add_joint_free(lk2)
        tmpl.add_articulation([j2])
        tmpl.add_ground_plane()
        builder = newton.ModelBuilder()
        builder.replicate(tmpl, copy_count=1024, spacing=(2.0, 2.0, 0.0))
        model = builder.finalize(device="cuda:0")
        pipe = newton.CollisionPipeline(model, include_static_kinematic_pairs=False, rigid_contact_max=262144)
        contacts = pipe.contacts()
        common = {
            "articulation_constraint_max": 256,
            "free_body_constraint_max": 64,
            "enable_joint_limits": True,
            "friction_anchor_beta": 0.0,
            "deterministic": wp.DeterministicMode.RUN_TO_RUN,
            "warn_constraint_overflow": False,
        }
        dense = SolverSteel(model, **common)
        with self.assertWarnsRegex(NewtonWarning, "matrix-free VMM buffers falling back"):
            vmm = _make_vmm_solver(
                model,
                **common,
                virtual_memory_buffers=True,
                virtual_memory_min_worlds=0,
                virtual_memory_growth="auto",
                virtual_memory_initial_rows=32,
            )
        try:
            self.assertTrue(vmm.virtual_memory_stats()["dense_vmm_enabled"])
            self.assertEqual(vmm.virtual_memory_stats()["mapped_dense_rows"], 32)
            s_d0, s_d1 = model.state(), model.state()
            s_v0, s_v1 = model.state(), model.state()
            ctrl = model.control()
            newton.eval_fk(model, s_d0.joint_q, s_d0.joint_qd, s_d0)
            newton.eval_fk(model, s_v0.joint_q, s_v0.joint_qd, s_v0)
            pipe.collide(s_v0, contacts)

            # Cold captured step without warmup triggers dense VMM spike while hard cap (256) is sufficient.
            gen0 = vmm.vmm_mapping_generation
            with wp.ScopedCapture(device="cuda:0") as cap1:
                vmm.step(s_v0, s_v1, ctrl, contacts, 1.0 / 240.0)
            wp.capture_launch(cap1.graph)
            wp.synchronize()
            self.assertTrue(bool(np.any(vmm.constraint_overflow.numpy()[: model.world_count])))
            causes = vmm._overflow_causes.numpy()[: model.world_count]
            self.assertTrue(bool(np.any(causes[:, int(_OVERFLOW_CAUSE_VMM_DENSE)] != 0)))
            self.assertFalse(bool(np.any(causes[:, int(_OVERFLOW_CAUSE_DENSE)] != 0)))
            st1 = vmm.virtual_memory_stats()
            self.assertTrue(st1["sticky_overflow_dense"])
            self.assertGreater(st1["sticky_demand_dense"], 32)

            # Grow BEFORE full reset clears demand, acknowledge sticky overflow, then replay from clean checkpoint.
            self.assertTrue(vmm.grow_virtual_memory(margin_factor=1.5))
            self.assertGreater(vmm.vmm_mapping_generation, gen0)
            self.assertGreater(vmm.virtual_memory_stats()["mapped_dense_rows"], 32)
            self.assertTrue(vmm.acknowledge_virtual_memory_overflow())

            newton.eval_fk(model, s_d0.joint_q, s_d0.joint_qd, s_d0)
            newton.eval_fk(model, s_v0.joint_q, s_v0.joint_qd, s_v0)
            dense.reset(s_d0)
            vmm.reset(s_v0)
            pipe.collide(s_d0, contacts)
            with wp.ScopedCapture(device="cuda:0") as cap2:
                vmm.step(s_v0, s_v1, ctrl, contacts, 1.0 / 240.0)
            dense.step(s_d0, s_d1, ctrl, contacts, 1.0 / 240.0)
            wp.capture_launch(cap2.graph)
            wp.synchronize()
            self.assertFalse(bool(np.any(vmm.constraint_overflow.numpy())))
            np.testing.assert_array_equal(s_v1.body_q.numpy().view(np.uint32), s_d1.body_q.numpy().view(np.uint32))
            np.testing.assert_array_equal(s_v1.body_qd.numpy().view(np.uint32), s_d1.body_qd.numpy().view(np.uint32))
        finally:
            vmm.close()

    def test_vmm_ordered_dense_boundary_whole_contact_rejection_and_replay(self) -> None:
        """Ordered Dense rejects whole 3-row contacts at the 30+3 vs mapped=32 boundary, rejects later contacts, and replays bitwise."""
        # 6 articulated box links resting on ground -> 24 contacts (72 rows) with enable_joint_limits=False,
        # so the 10th contact fills slots 27..29 (30 rows) and the 11th sits on the exact 30+3 vs 32 boundary.
        tmpl = newton.ModelBuilder()
        links = []
        joints = []
        for i in range(6):
            parent = -1 if i == 0 else links[-1]
            lk = tmpl.add_link(xform=wp.transform((0.12 * i, 0.0, 0.05), wp.quat_identity()))
            tmpl.add_shape_box(lk, hx=0.05, hy=0.05, hz=0.05)
            j = tmpl.add_joint_free(lk) if i == 0 else tmpl.add_joint_revolute(parent, lk, axis=(0.0, 1.0, 0.0))
            links.append(lk)
            joints.append(j)
        tmpl.add_articulation(joints)
        # Second articulation per world so _jy_world_aliased is False and Dense _J_world VMM activates.
        lk2 = tmpl.add_link(xform=wp.transform((0.0, 0.4, 0.05), wp.quat_identity()))
        tmpl.add_shape_box(lk2, hx=0.05, hy=0.05, hz=0.05)
        j2 = tmpl.add_joint_free(lk2)
        tmpl.add_articulation([j2])
        tmpl.add_ground_plane()
        builder = newton.ModelBuilder()
        builder.replicate(tmpl, copy_count=1024, spacing=(2.0, 2.0, 0.0))
        model = builder.finalize(device="cuda:0")
        pipe = newton.CollisionPipeline(model, include_static_kinematic_pairs=False, rigid_contact_max=262144)
        contacts = pipe.contacts()
        common = {
            "articulation_constraint_max": 256,
            "free_body_constraint_max": 64,
            "enable_joint_limits": False,
            "friction_anchor_beta": 0.0,
            "deterministic": wp.DeterministicMode.RUN_TO_RUN,
            "warn_constraint_overflow": False,
        }
        dense = SolverSteel(model, **common)
        with self.assertWarnsRegex(NewtonWarning, "matrix-free VMM buffers falling back"):
            vmm = _make_vmm_solver(
                model,
                **common,
                virtual_memory_buffers=True,
                virtual_memory_min_worlds=0,
                virtual_memory_growth="auto",
                virtual_memory_initial_rows=32,
            )
        try:
            self.assertTrue(vmm._ordered_rows)
            self.assertTrue(vmm.virtual_memory_stats()["dense_vmm_enabled"])
            self.assertEqual(vmm.virtual_memory_stats()["mapped_dense_rows"], 32)
            s_d0, s_d1 = model.state(), model.state()
            s_v0, s_v1 = model.state(), model.state()
            ctrl = model.control()
            newton.eval_fk(model, s_d0.joint_q, s_d0.joint_qd, s_d0)
            newton.eval_fk(model, s_v0.joint_q, s_v0.joint_qd, s_v0)
            pipe.collide(s_v0, contacts)

            # Captured step at mapped_dense_rows=32: 10 contacts fit (30 rows), 11th (30+3>32) and all later contacts
            # must be rejected wholesale (slot=-1, path=-1), leaving constraint_count==30 (never 31 or 32).
            with wp.ScopedCapture(device="cuda:0") as cap1:
                vmm.step(s_v0, s_v1, ctrl, contacts, 1.0 / 240.0)
            wp.capture_launch(cap1.graph)
            wp.synchronize()

            counts = vmm._constraint_count.numpy()[: model.world_count]
            self.assertTrue(
                np.all(counts == 30), f"Expected exact whole-contact count 30, got unique={np.unique(counts)}"
            )
            n_contacts = int(contacts.rigid_contact_count.numpy()[0])
            c_world = vmm._contact_world.numpy()[:n_contacts]
            c_slot = vmm._contact_slot.numpy()[:n_contacts]
            c_path = vmm._contact_path.numpy()[:n_contacts]
            w0_mask = c_world == 0
            w0_slots = c_slot[w0_mask]
            w0_paths = c_path[w0_mask]
            # Second articulation (lk2) is a single free box routed to MF (path == 1); isolate Dense + rejected contacts.
            dense_admitted = (w0_slots >= 0) & (w0_paths == 0)
            rejected = w0_slots == -1
            self.assertEqual(int(np.sum(dense_admitted)), 10)
            self.assertGreaterEqual(int(np.sum(rejected)), 2)
            self.assertTrue(np.all(w0_paths[rejected] == -1))
            np.testing.assert_array_equal(np.sort(w0_slots[dense_admitted]), np.arange(0, 30, 3))

            causes = vmm._overflow_causes.numpy()[: model.world_count]
            self.assertTrue(bool(np.all(causes[:, int(_OVERFLOW_CAUSE_VMM_DENSE)] != 0)))
            self.assertFalse(bool(np.any(causes[:, int(_OVERFLOW_CAUSE_DENSE)] != 0)))
            st1 = vmm.virtual_memory_stats()
            self.assertTrue(st1["sticky_overflow_dense"])
            expected_demand = int(np.sum(dense_admitted) + np.sum(rejected)) * 3
            self.assertEqual(st1["sticky_demand_dense"], expected_demand)

            # Grow, acknowledge, reset, and replay captured step -> bitwise match with dense.
            self.assertTrue(vmm.grow_virtual_memory(margin_factor=1.5))
            self.assertTrue(vmm.acknowledge_virtual_memory_overflow())
            newton.eval_fk(model, s_d0.joint_q, s_d0.joint_qd, s_d0)
            newton.eval_fk(model, s_v0.joint_q, s_v0.joint_qd, s_v0)
            dense.reset(s_d0)
            vmm.reset(s_v0)
            pipe.collide(s_d0, contacts)
            with wp.ScopedCapture(device="cuda:0") as cap2:
                vmm.step(s_v0, s_v1, ctrl, contacts, 1.0 / 240.0)
            dense.step(s_d0, s_d1, ctrl, contacts, 1.0 / 240.0)
            wp.capture_launch(cap2.graph)
            wp.synchronize()
            self.assertFalse(bool(np.any(vmm.constraint_overflow.numpy())))
            self.assertTrue(np.all(vmm._constraint_count.numpy()[: model.world_count] == expected_demand))
            np.testing.assert_array_equal(s_v1.body_q.numpy().view(np.uint32), s_d1.body_q.numpy().view(np.uint32))
            np.testing.assert_array_equal(s_v1.body_qd.numpy().view(np.uint32), s_d1.body_qd.numpy().view(np.uint32))
        finally:
            vmm.close()

    def test_vmm_margin_validation_and_patch_warmup_failure_atomic_commit(self) -> None:
        """Invalid margin_factor raises ValueError without clearing demand; patch warmup failure leaves capacity/gen uncommitted."""
        tmpl = newton.ModelBuilder()
        for k in range(6):
            b = tmpl.add_body(xform=wp.transform((0.3 * k, 0.0, 0.05), wp.quat_identity()))
            tmpl.add_shape_box(b, hx=0.05, hy=0.05, hz=0.05)
        tmpl.add_ground_plane()
        builder = newton.ModelBuilder()
        builder.replicate(tmpl, copy_count=1024, spacing=(3.0, 0.5, 0.0))
        model = builder.finalize(device="cuda:0")
        newton.CollisionPipeline(model, include_static_kinematic_pairs=False, rigid_contact_max=524288)
        vmm = _make_vmm_solver(
            model,
            free_body_constraint_max=256,
            friction_anchor_beta=0.2,
            warn_constraint_overflow=False,
            virtual_memory_buffers=True,
            virtual_memory_min_worlds=0,
            virtual_memory_growth="auto",
            virtual_memory_initial_rows=64,
        )
        try:
            vmm._vmm_mf_sticky_demand.fill_(80)
            for bad in (0.5, 0.0, -1.0, float("nan"), float("inf")):
                with self.assertRaises(ValueError):
                    vmm.grow_virtual_memory(margin_factor=bad)
                with self.assertRaises(ValueError):
                    vmm.prepare_for_capture(margin_factor=bad)
            # Demand must remain intact after rejected margin_factor calls.
            self.assertEqual(int(vmm._vmm_mf_sticky_demand.numpy()[0]), 80)

            fp = vmm._friction_patches
            self.assertIsNotNone(fp)
            self.assertTrue(fp._vmm_enabled)
            cap0 = fp._active_capacity
            gen0 = getattr(fp, "_vmm_generation", 0)
            target = cap0 + 65536
            orig_sort = wp.utils.radix_sort_pairs
            sort_calls = {"count": 0}

            def _flaky_sort(*args, **kwargs):
                sort_calls["count"] += 1
                if sort_calls["count"] == 1:
                    raise RuntimeError("simulated radix_sort_pairs failure")
                return orig_sort(*args, **kwargs)

            with mock.patch.object(wp.utils, "radix_sort_pairs", side_effect=_flaky_sort):
                with self.assertRaisesRegex(RuntimeError, "simulated radix_sort_pairs failure"):
                    fp.ensure_capacity(target)
                # Capacity and generation must NOT be committed on failure.
                self.assertEqual(fp._active_capacity, cap0)
                self.assertEqual(getattr(fp, "_vmm_generation", 0), gen0)
                # Retry must re-run radix_sort_pairs and commit capacity + generation.
                new_cap = fp.ensure_capacity(target)
                self.assertGreaterEqual(new_cap, target)
                self.assertEqual(fp._active_capacity, new_cap)
                self.assertEqual(getattr(fp, "_vmm_generation", 0), gen0 + 1)
                self.assertEqual(sort_calls["count"], 2)
        finally:
            vmm.close()

    def test_vmm_drain_pending_pinned_frees_mixed_success_exception_and_retry(self) -> None:
        """drain_pending_pinned_frees retires succeeded entries immediately so exceptions never double-free them."""
        calls: list[int] = []
        state = {"p2_raised": False, "p3_failed": False}

        class _MixedLib:
            def cuMemFreeHost(self, ptr):
                addr = int(ptr.value)
                calls.append(addr)
                if addr == 0x2000 and not state["p2_raised"]:
                    state["p2_raised"] = True
                    raise RuntimeError("simulated driver exception on ptr2")
                if addr == 0x3000 and not state["p3_failed"]:
                    state["p3_failed"] = True
                    return 700
                return 0

        lib = _MixedLib()
        _vmm._PENDING_PINNED_FREES.clear()
        _vmm._PENDING_PINNED_FREES.extend(
            [
                (lib, self.device, ctypes.c_void_p(0x1000)),
                (lib, self.device, ctypes.c_void_p(0x2000)),
                (lib, self.device, ctypes.c_void_p(0x3000)),
            ]
        )
        try:
            with self.assertRaisesRegex(RuntimeError, "simulated driver exception on ptr2"):
                _vmm.drain_pending_pinned_frees()
            # ptr1 retired immediately; ptr2 and ptr3 retained.
            self.assertEqual(calls, [0x1000, 0x2000])
            self.assertEqual([int(p.value) for _, _, p in _vmm._PENDING_PINNED_FREES], [0x2000, 0x3000])

            # Second drain: ptr2 succeeds, ptr3 returns nonzero -> only ptr3 remains, ptr1 never retried.
            self.assertEqual(_vmm.drain_pending_pinned_frees(), 1)
            self.assertEqual(calls, [0x1000, 0x2000, 0x2000, 0x3000])
            self.assertEqual([int(p.value) for _, _, p in _vmm._PENDING_PINNED_FREES], [0x3000])

            # Third drain: ptr3 succeeds -> empty.
            self.assertEqual(_vmm.drain_pending_pinned_frees(), 0)
            self.assertEqual(calls, [0x1000, 0x2000, 0x2000, 0x3000, 0x3000])
        finally:
            _vmm._PENDING_PINNED_FREES.clear()

    def test_vmm_reset_peaks_and_fully_mapped_sticky_agreement(self) -> None:
        """reset_virtual_memory_peaks clears fulfilled in-cap demand, preserves unmet demand, and stats agree when fully mapped."""
        model = _build_box_stack_scene(512, boxes_per_world=1, device="cuda:0")
        vmm = _make_vmm_solver(
            model,
            free_body_constraint_max=512,
            warn_constraint_overflow=False,
            virtual_memory_buffers=True,
            virtual_memory_min_worlds=0,
            virtual_memory_growth="auto",
            virtual_memory_initial_rows=64,
            virtual_memory_row_block=32,
        )
        try:
            self.assertTrue(vmm.virtual_memory_stats()["enabled"])
            self.assertEqual(vmm.virtual_memory_stats()["mapped_mf_rows"], 64)
            # Case A: fulfilled in-cap sticky demand (50 <= 64) is cleared on reset so it cannot resurface.
            vmm._vmm_mf_peak_demand = 50
            vmm._vmm_mf_sticky_demand.fill_(50)
            vmm._vmm_mf_sticky_overflow.zero_()
            vmm.reset_virtual_memory_peaks()
            st_a = vmm.virtual_memory_stats()
            self.assertEqual(st_a["peak_demand_mf"], 0)
            self.assertEqual(st_a["sticky_demand_mf"], 0)
            prep_a = vmm.prepare_for_capture(margin_factor=1.5)
            self.assertEqual(prep_a["mf"]["peak"], 0)
            self.assertEqual(prep_a["mf"]["mapped"], 64)

            # Case B: unmet sticky demand (96 > 64) is preserved across reset_virtual_memory_peaks.
            vmm._vmm_mf_sticky_demand.fill_(96)
            vmm._vmm_mf_sticky_overflow.fill_(1)
            vmm.reset_virtual_memory_peaks()
            st_b = vmm.virtual_memory_stats()
            self.assertEqual(st_b["sticky_demand_mf"], 96)
            self.assertTrue(st_b["sticky_overflow_mf"])
            self.assertTrue(vmm.grow_virtual_memory(margin_factor=1.0))
            self.assertGreaterEqual(vmm.virtual_memory_stats()["mapped_mf_rows"], 96)
            vmm.acknowledge_virtual_memory_overflow()

            # Case C: fully mapped pool still reads sticky demand so prepare_for_capture and stats agree.
            vmm.ensure_virtual_memory_rows(full=True)
            self.assertEqual(vmm.virtual_memory_stats()["mapped_mf_rows"], 512)
            vmm._vmm_mf_peak_demand = 0
            vmm._vmm_mf_sticky_demand.fill_(300)
            prep_c = vmm.prepare_for_capture(margin_factor=1.5)
            st_c = vmm.virtual_memory_stats()
            self.assertEqual(prep_c["mf"]["peak"], 300)
            self.assertEqual(st_c["peak_demand_mf"], 300)
        finally:
            vmm.close()

    def test_vmm_min_worlds_threshold_fallback_and_override(self) -> None:
        """Default virtual_memory_min_worlds=2048 falls back at W<threshold with NewtonWarning; inclusive boundary enables."""
        model = _build_box_stack_scene(512, boxes_per_world=1, device="cuda:0")
        with self.assertRaises(ValueError):
            _make_vmm_solver(
                model, free_body_constraint_max=512, virtual_memory_buffers=True, virtual_memory_min_worlds=-1
            )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            s_default = SolverSteel(model, free_body_constraint_max=512, virtual_memory_buffers=True)
        self.assertFalse(s_default.virtual_memory_stats()["enabled"])
        self.assertTrue(
            any(issubclass(w.category, NewtonWarning) and "virtual_memory_min_worlds" in str(w.message) for w in caught)
        )
        # Inclusive boundary: threshold == world_count (512) enables VMM; threshold == 513 falls back.
        with warnings.catch_warnings(record=True) as caught_hi:
            warnings.simplefilter("always")
            s_above = _make_vmm_solver(
                model, free_body_constraint_max=512, virtual_memory_buffers=True, virtual_memory_min_worlds=513
            )
        self.assertFalse(s_above.virtual_memory_stats()["enabled"])
        self.assertTrue(
            any(
                issubclass(w.category, NewtonWarning) and "virtual_memory_min_worlds=513" in str(w.message)
                for w in caught_hi
            )
        )
        s_at = _make_vmm_solver(
            model, free_body_constraint_max=512, virtual_memory_buffers=True, virtual_memory_min_worlds=512
        )
        try:
            self.assertTrue(s_at.virtual_memory_stats()["enabled"])
        finally:
            s_at.close()

    def test_vmm_pinned_read_restores_cleared_cuda_context(self) -> None:
        """CudaPinnedInt32.read_from_device succeeds and restores a cleared current CUDA context when Warp default is unchanged."""
        lib = _vmm._load_libcuda()
        self.assertIsNotNone(lib)
        dev_arr = wp.array([17, 42], dtype=wp.int32, device=self.device)
        pinned = _vmm.CudaPinnedInt32(2, self.device)
        saved_ctx = ctypes.c_void_p(0)
        self.assertEqual(lib.cuCtxGetCurrent(ctypes.byref(saved_ctx)), 0)
        self.assertTrue(bool(saved_ctx.value))
        try:
            # Clear the thread's current CUDA context explicitly while wp.get_device() stays at self.device.
            self.assertEqual(wp.get_device(), self.device)
            self.assertEqual(lib.cuCtxSetCurrent(ctypes.c_void_p(0)), 0)
            cur_before = ctypes.c_void_p(0)
            self.assertEqual(lib.cuCtxGetCurrent(ctypes.byref(cur_before)), 0)
            self.assertFalse(bool(cur_before.value))
            self.assertEqual(wp.get_device(), self.device)
            vals = pinned.read_from_device(dev_arr)
            self.assertEqual(vals, (17, 42))
            # ScopedDevice must have restored the prior NULL current context.
            cur_after = ctypes.c_void_p(0)
            self.assertEqual(lib.cuCtxGetCurrent(ctypes.byref(cur_after)), 0)
            self.assertFalse(bool(cur_after.value))
        finally:
            lib.cuCtxSetCurrent(saved_ctx)
            pinned.close()

    def test_vmm_full_and_asymmetric_eager_peak_tracking_after_reset(self) -> None:
        """Eager auto mode tracks real peaks on fully mapped MF/Dense pools (symmetric and asymmetric) after peak reset."""
        tmpl = newton.ModelBuilder()
        links = []
        joints = []
        for i in range(4):
            parent = -1 if i == 0 else links[-1]
            lk = tmpl.add_link(xform=wp.transform((0.12 * i, 0.0, 0.05), wp.quat_identity()))
            tmpl.add_shape_box(lk, hx=0.05, hy=0.05, hz=0.05)
            j = tmpl.add_joint_free(lk) if i == 0 else tmpl.add_joint_revolute(parent, lk, axis=(0.0, 1.0, 0.0))
            links.append(lk)
            joints.append(j)
        tmpl.add_articulation(joints)
        # Free box per world exercises MF alongside Dense.
        fb = tmpl.add_body(xform=wp.transform((0.0, 0.4, 0.05), wp.quat_identity()))
        tmpl.add_shape_box(fb, hx=0.05, hy=0.05, hz=0.05)
        tmpl.add_ground_plane()
        builder = newton.ModelBuilder()
        builder.replicate(tmpl, copy_count=1024, spacing=(2.0, 2.0, 0.0))
        model = builder.finalize(device="cuda:0")
        pipe = newton.CollisionPipeline(model, include_static_kinematic_pairs=False, rigid_contact_max=524288)
        contacts = pipe.contacts()
        vmm = _make_vmm_solver(
            model,
            articulation_constraint_max=256,
            free_body_constraint_max=256,
            friction_anchor_beta=0.2,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            warn_constraint_overflow=False,
            virtual_memory_buffers=True,
            virtual_memory_growth="auto",
            virtual_memory_initial_rows=32,
            virtual_memory_min_worlds=0,
        )
        try:
            self.assertTrue(vmm._vmm_mf_enabled)
            self.assertTrue(vmm._vmm_dense_enabled)
            self.assertTrue(vmm.virtual_memory_stats()["patch_vmm_enabled"])
            s0, s1, ctrl = model.state(), model.state(), model.control()
            newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
            pipe.collide(s0, contacts)
            observed_contacts = int(contacts.rigid_contact_count.numpy()[0])
            self.assertGreater(observed_contacts, 0)

            # Case 1 (asymmetric): MF fully mapped, Dense partial -> reset peaks -> eager step observes both peaks.
            vmm.ensure_virtual_memory_rows(mf_rows=256)
            self.assertEqual(vmm.virtual_memory_stats()["mapped_mf_rows"], 256)
            self.assertLess(vmm.virtual_memory_stats()["mapped_dense_rows"], 256)
            vmm.reset_virtual_memory_peaks()
            vmm.step(s0, s1, ctrl, contacts, 1.0 / 240.0)
            wp.synchronize()
            st_asym = vmm.virtual_memory_stats()
            prep_asym = vmm.prepare_for_capture(margin_factor=1.5)
            self.assertGreater(st_asym["peak_demand_mf"], 0)
            self.assertGreater(st_asym["peak_demand_dense"], 0)
            self.assertEqual(prep_asym["mf"]["peak"], st_asym["peak_demand_mf"])
            self.assertEqual(prep_asym["dense"]["peak"], st_asym["peak_demand_dense"])

            # Case 2 (symmetric full): MF, Dense, and friction patches all fully mapped -> reset peaks -> eager step
            # observes exact nonzero peaks on all three pools with zero VMM overflow.
            vmm.ensure_virtual_memory_rows(full=True)
            vmm.reset_virtual_memory_peaks()
            self.assertEqual(vmm.virtual_memory_stats()["peak_demand_mf"], 0)
            self.assertEqual(vmm.virtual_memory_stats()["peak_demand_dense"], 0)
            self.assertEqual(vmm.virtual_memory_stats()["peak_demand_patch"], 0)
            vmm.step(s1, s0, ctrl, contacts, 1.0 / 240.0)
            wp.synchronize()
            st_full = vmm.virtual_memory_stats()
            prep_full = vmm.prepare_for_capture(margin_factor=1.5)
            self.assertGreater(st_full["peak_demand_mf"], 0)
            self.assertGreater(st_full["peak_demand_dense"], 0)
            self.assertEqual(st_full["peak_demand_patch"], observed_contacts)
            self.assertEqual(prep_full["mf"]["peak"], st_full["peak_demand_mf"])
            self.assertEqual(prep_full["dense"]["peak"], st_full["peak_demand_dense"])
            self.assertEqual(prep_full["patch"]["peak"], observed_contacts)
            self.assertFalse(st_full["sticky_overflow_mf"])
            self.assertFalse(st_full["sticky_overflow_dense"])
            self.assertFalse(st_full["sticky_overflow_patch"])
        finally:
            vmm.close()

    def test_vmm_patch_overflow_torsion_contact_f_clamped(self) -> None:
        """Device-torsion CONTACT_F reporting uses effective VMM contact count so rejected tail contacts stay zero."""
        tmpl = newton.ModelBuilder()
        SolverSteel.register_custom_attributes(tmpl)
        torsion_cfg = newton.ModelBuilder.ShapeConfig(
            mu=0.8,
            friction_mode=newton.ShapeFrictionMode.SLIDING_TORSIONAL,
        )
        lk0 = tmpl.add_link(
            xform=wp.transform((0.0, 0.0, 0.049), wp.quat_identity()),
            mass=1.0,
            inertia=wp.mat33(0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.01),
        )
        lk = tmpl.add_link(xform=wp.transform((0.0, 0.0, 0.049), wp.quat_identity()))
        tmpl.add_shape_sphere(
            lk,
            radius=0.05,
            cfg=torsion_cfg,
            custom_attributes={"steel:min_torsional_patch_radius": 0.04},
        )
        j0 = tmpl.add_joint_prismatic(
            -1, lk0, axis=(0.0, 0.0, 1.0), parent_xform=wp.transform((0.0, 0.0, 0.049), wp.quat_identity())
        )
        j = tmpl.add_joint_revolute(lk0, lk, axis=(0.0, 0.0, 1.0))
        tmpl.add_articulation([j0, j])
        tmpl.add_ground_plane(cfg=torsion_cfg)
        builder = newton.ModelBuilder()
        SolverSteel.register_custom_attributes(builder)
        builder.replicate(tmpl, copy_count=2, spacing=(2.0, 2.0, 0.0))
        model = builder.finalize(device=self.device)
        pipe = newton.CollisionPipeline(model, include_static_kinematic_pairs=False, rigid_contact_max=393216)
        contacts = pipe.contacts()
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            vmm = _make_vmm_solver(
                model,
                articulation_constraint_max=64,
                friction_anchor_beta=0.2,
                contact_torsion_device=True,
                warn_constraint_overflow=False,
                virtual_memory_buffers=True,
                virtual_memory_growth="next_step",
                virtual_memory_initial_rows=32,
                virtual_memory_min_worlds=0,
            )
        try:
            self.assertTrue(vmm._contact_torsion_enabled)
            self.assertTrue(vmm.virtual_memory_stats()["patch_vmm_enabled"])
            s0, s1, ctrl = model.state(), model.state(), model.control()
            # Give world 0 a spin velocity about z while gravity presses the prismatic Z joint into the ground.
            qd = s0.joint_qd.numpy()
            qd[1] = 2.0
            s0.joint_qd.assign(qd)
            newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
            pipe.collide(s0, contacts)
            raw_count = int(contacts.rigid_contact_count.numpy()[0])
            self.assertGreater(raw_count, 0)
            obs = vmm.observables({SolverBase.ObservableKind.CONTACT_F}, contacts=contacts)
            # Simulate a patch-VMM clamped step where raw_count > active patch capacity:
            # rejected tail entries [raw_count, raw_count + tail_count) keep zero metadata (world=0, slot=0, path=0).
            tail_count = min(64, int(contacts.rigid_contact_shape0.shape[0]) - raw_count)
            self.assertGreater(tail_count, 0)
            vmm._friction_patches._active_capacity = raw_count
            contacts.rigid_contact_count.assign(np.array([raw_count + tail_count], dtype=np.int32))
            vmm.step(s0, s1, ctrl, contacts, 1.0 / 240.0, observables=obs)
            wp.synchronize()
            self.assertEqual(int(vmm._vmm_step_contact_count(contacts).numpy()[0]), raw_count)
            cf = obs.contact_f.numpy()
            # Retained contacts [0, raw_count) carry nonzero torsion torque; rejected tail entries must stay 0.
            retained_torque_norm = float(np.max(np.linalg.norm(cf[:raw_count, 3:6], axis=1)))
            tail_wrench_norm = float(np.max(np.abs(cf[raw_count : raw_count + tail_count])))
            self.assertGreater(retained_torque_norm, 0.0)
            self.assertEqual(tail_wrench_norm, 0.0)
        finally:
            vmm.close()

    def test_vmm_clamped_joint_limit_and_friction_row_stride(self) -> None:
        """Clamped dense VMM steps index world_row_* metadata by allocation stride, not mapped_dense_rows."""
        tmpl = newton.ModelBuilder()
        links, joints = [], []
        for i in range(6):
            parent = -1 if i == 0 else links[-1]
            lk = tmpl.add_link(xform=wp.transform((0.08 * i, 0.0, 0.5), wp.quat_identity()))
            tmpl.add_shape_box(lk, hx=0.03, hy=0.03, hz=0.03)
            j = tmpl.add_joint_revolute(
                parent,
                lk,
                parent_xform=wp.transform((0.0 if i == 0 else 0.08, 0.0, 0.5 if i == 0 else 0.0), wp.quat_identity()),
                axis=(0.0, 1.0, 0.0),
                limit_lower=-0.5,
                limit_upper=0.5,
                friction=0.1,
            )
            links.append(lk)
            joints.append(j)
        tmpl.add_articulation(joints)
        fb = tmpl.add_body(xform=wp.transform((0.0, 0.4, 0.05), wp.quat_identity()))
        tmpl.add_shape_box(fb, hx=0.04, hy=0.04, hz=0.04)
        tmpl.add_ground_plane()
        b = newton.ModelBuilder()
        b.replicate(tmpl, copy_count=256, spacing=(2.0, 2.0, 0.0))
        model = b.finalize(device=self.device)
        pipe = newton.CollisionPipeline(model, include_static_kinematic_pairs=False)
        contacts = pipe.contacts()
        common = {
            "articulation_constraint_max": 1024,
            "free_body_constraint_max": 1024,
            "enable_joint_limits": True,
            "enable_joint_friction": True,
            "deterministic": wp.DeterministicMode.RUN_TO_RUN,
            "warn_constraint_overflow": False,
        }
        ref = SolverSteel(model, **common, virtual_memory_buffers=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            vmm = _make_vmm_solver(
                model,
                **common,
                virtual_memory_buffers=True,
                virtual_memory_growth="auto",
                virtual_memory_initial_rows=32,
                virtual_memory_min_worlds=0,
            )
        try:
            s0_r, s1_r, ctrl_r = model.state(), model.state(), model.control()
            s0_v, s1_v, ctrl_v = model.state(), model.state(), model.control()
            newton.eval_fk(model, s0_r.joint_q, s0_r.joint_qd, s0_r)
            newton.eval_fk(model, s0_v.joint_q, s0_v.joint_qd, s0_v)
            pipe.collide(s0_r, contacts)
            ref.step(s0_r, s1_r, ctrl_r, contacts, 1.0 / 240.0)
            vmm.step(s0_v, s1_v, ctrl_v, contacts, 1.0 / 240.0)
            wp.synchronize()
            self.assertLess(vmm._vmm_mapped_dense_rows, 1024)
            vmm.prepare_for_capture(margin_factor=1.5)
            self.assertLess(vmm._vmm_mapped_dense_rows, 1024)
            pipe.collide(s1_r, contacts)
            with wp.ScopedCapture(device=self.device) as cap_r:
                ref.step(s1_r, s0_r, ctrl_r, contacts, 1.0 / 240.0)
            wp.capture_launch(cap_r.graph)
            wp.synchronize()
            del cap_r
            with wp.ScopedCapture(device=self.device) as cap_v:
                vmm.step(s1_v, s0_v, ctrl_v, contacts, 1.0 / 240.0)
            wp.capture_launch(cap_v.graph)
            wp.synchronize()
            del cap_v
            np.testing.assert_array_equal(s0_v.body_q.numpy(), s0_r.body_q.numpy())
            np.testing.assert_array_equal(s0_v.body_qd.numpy(), s0_r.body_qd.numpy())
        finally:
            vmm.close()

    def test_vmm_patch_min_worlds_gating_and_boundaries(self) -> None:
        """Per-pool patch gating activates below 2048 when omitted, preserves explicit min_worlds opt-out, and checks boundaries."""
        model = _build_box_stack_scene(512, boxes_per_world=1, device="cuda:0")
        with self.assertRaises(ValueError):
            _make_vmm_solver(
                model,
                free_body_constraint_max=512,
                virtual_memory_buffers=True,
                virtual_memory_patch_min_worlds=-1,
            )

        # Below 393,216 contacts: patch VMM stays off even when both thresholds are omitted.
        model.rigid_contact_max = 393215
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            s_below_c = SolverSteel(
                model,
                free_body_constraint_max=512,
                friction_anchor_beta=0.2,
                virtual_memory_buffers=True,
            )
        try:
            st = s_below_c.virtual_memory_stats()
            self.assertFalse(st["patch_vmm_enabled"])
            self.assertFalse(st["enabled"])
            self.assertIsNone(s_below_c._virtual_memory_min_worlds)
            self.assertIsNone(s_below_c._virtual_memory_patch_min_worlds)
        finally:
            s_below_c.close()

        # At 393,216 contacts with omitted thresholds: patch VMM activates at W=512 while MF/Dense stay dense.
        model.rigid_contact_max = 393216
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            s_omitted = SolverSteel(
                model,
                free_body_constraint_max=512,
                friction_anchor_beta=0.2,
                virtual_memory_buffers=True,
            )
        try:
            st = s_omitted.virtual_memory_stats()
            self.assertTrue(st["patch_vmm_enabled"])
            self.assertTrue(st["enabled"])
            self.assertFalse(s_omitted._vmm_mf_enabled)
            self.assertFalse(s_omitted._vmm_dense_enabled)
        finally:
            s_omitted.close()

        # Explicit virtual_memory_min_worlds=2048 (patch omitted) preserves caller opt-out for patch too.
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            s_explicit_2048 = _make_vmm_solver(
                model,
                free_body_constraint_max=512,
                friction_anchor_beta=0.2,
                virtual_memory_buffers=True,
                virtual_memory_min_worlds=2048,
            )
        try:
            st = s_explicit_2048.virtual_memory_stats()
            self.assertFalse(st["patch_vmm_enabled"])
            self.assertFalse(st["enabled"])
            self.assertEqual(s_explicit_2048._virtual_memory_min_worlds, 2048)
            self.assertIsNone(s_explicit_2048._virtual_memory_patch_min_worlds)
        finally:
            s_explicit_2048.close()

        # High opt-out disables all pools; explicit patch override re-enables patch at inclusive boundary 512 vs 513.
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            s_patch_513 = _make_vmm_solver(
                model,
                free_body_constraint_max=512,
                friction_anchor_beta=0.2,
                virtual_memory_buffers=True,
                virtual_memory_min_worlds=10000,
                virtual_memory_patch_min_worlds=513,
            )
        try:
            self.assertFalse(s_patch_513.virtual_memory_stats()["patch_vmm_enabled"])
            self.assertEqual(s_patch_513._virtual_memory_patch_min_worlds, 513)
        finally:
            s_patch_513.close()

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            s_patch_512 = _make_vmm_solver(
                model,
                free_body_constraint_max=512,
                friction_anchor_beta=0.2,
                virtual_memory_buffers=True,
                virtual_memory_min_worlds=10000,
                virtual_memory_patch_min_worlds=512,
            )
        try:
            st = s_patch_512.virtual_memory_stats()
            self.assertTrue(st["patch_vmm_enabled"])
            self.assertFalse(s_patch_512._vmm_mf_enabled)
            self.assertEqual(s_patch_512._virtual_memory_min_worlds, 10000)
            self.assertEqual(s_patch_512._virtual_memory_patch_min_worlds, 512)
        finally:
            s_patch_512.close()

        # Default 2047 vs 2048 boundary (both thresholds omitted): W=2047 enables patch only; W=2048 enables MF + patch.
        for w_cnt, expect_mf in ((2047, False), (2048, True)):
            m_b = _build_box_stack_scene(w_cnt, boxes_per_world=1, device="cuda:0")
            m_b.rigid_contact_max = 393216
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                s_b = SolverSteel(
                    m_b,
                    free_body_constraint_max=256,
                    friction_anchor_beta=0.2,
                    virtual_memory_buffers=True,
                )
            try:
                st_b = s_b.virtual_memory_stats()
                self.assertEqual(s_b._vmm_mf_enabled, expect_mf)
                self.assertTrue(st_b["patch_vmm_enabled"])
            finally:
                s_b.close()

    def test_elide_group_y_par_row_diagonal_and_mixed_tiled_fallback(self) -> None:
        """2B: elide _Y_by_size on par_row/diagonal when _hinv_jt_writes_world; bitwise parity; mixed tiled keeps grouped Y."""
        # Direct kernel parity with row0 > 0 and singular diagonal L_ii == 0.0.
        rng = np.random.default_rng(7)
        arts, rows, n, world_dofs = 4, 8, 6, 12
        L = np.tril(rng.standard_normal((arts, n, n)).astype(np.float32))
        for a in range(arts):
            for i in range(n):
                L[a, i, i] = 0.0 if (a == 1 and i == 2) else abs(L[a, i, i]) + 1.0
        J = rng.standard_normal((arts, rows, n)).astype(np.float32)
        offsets = np.array([0, 6, 0, 6], dtype=np.int32)
        art_w = np.array([0, 0, 1, 1], dtype=np.int32)
        counts = np.array([7, 5], dtype=np.int32)
        row0 = 2
        for kernel in (steel_kernels.hinv_jt_par_row, steel_kernels.hinv_jt_diagonal):
            out = {}
            for wg in (1, 0):
                Y_g = wp.zeros((arts, rows, n) if wg else (1, 1, 1), dtype=wp.float32, device=self.device)
                J_w = wp.zeros((2, rows, world_dofs), dtype=wp.float32, device=self.device)
                Y_w = wp.zeros((2, rows, world_dofs), dtype=wp.float32, device=self.device)
                wp.launch(
                    kernel,
                    dim=arts * rows,
                    inputs=[
                        wp.array(L, dtype=wp.float32, device=self.device),
                        wp.array(J, dtype=wp.float32, device=self.device),
                        wp.array(np.arange(arts, dtype=np.int32), dtype=wp.int32, device=self.device),
                        wp.array(art_w, dtype=wp.int32, device=self.device),
                        wp.array(offsets, dtype=wp.int32, device=self.device),
                        wp.array(counts, dtype=wp.int32, device=self.device),
                        n,
                        rows,
                        arts,
                        1,
                        row0,
                        wg,
                    ],
                    outputs=[Y_g, J_w, Y_w],
                    device=self.device,
                )
                out[wg] = (J_w.numpy(), Y_w.numpy())
            np.testing.assert_array_equal(out[0][0], out[1][0])
            np.testing.assert_array_equal(out[0][1], out[1][1])

        # Mixed tiled (size=20) + non-tiled (size=6): _hinv_jt_diag_sizes non-empty must keep grouped Y for size=6.
        tmpl = newton.ModelBuilder()
        links, joints = [], []
        for i in range(20):
            parent = -1 if i == 0 else links[-1]
            lk = tmpl.add_link(xform=wp.transform((0.08 * i, 0.0, 0.5), wp.quat_identity()))
            tmpl.add_shape_box(lk, hx=0.03, hy=0.03, hz=0.03)
            j = tmpl.add_joint_revolute(parent, lk, axis=(0.0, 1.0, 0.0))
            links.append(lk)
            joints.append(j)
        tmpl.add_articulation(joints)
        fb = tmpl.add_body(xform=wp.transform((0.0, 0.3, 0.05), wp.quat_identity()))
        tmpl.add_shape_box(fb, hx=0.05, hy=0.05, hz=0.05)
        tmpl.add_ground_plane()
        b = newton.ModelBuilder()
        b.replicate(tmpl, copy_count=4, spacing=(3.0, 3.0, 0.0))
        m_mix = b.finalize(device=self.device)
        s_mix = SolverSteel(
            m_mix, articulation_constraint_max=64, enable_joint_limits=False, warn_constraint_overflow=False
        )
        self.assertTrue(len(s_mix._hinv_jt_diag_sizes) > 0)
        self.assertNotIn(6, s_mix._elide_group_Y_sizes)
        self.assertEqual(s_mix._Y_by_size[6].shape[1], 64)

    def test_vmm_j_group_uneven_bindings_art_free_and_rollback(self) -> None:
        """2C: row-unit grouped J VMM handles uneven n_arts (n_arts % W != 0 and n_arts < W), active art-free contact, and atomic rollback."""
        # Build 256 heterogeneous worlds: n_arts[8] = 193 < W = 256 (>= 4 MiB), n_arts[6] = 564 (564 % 256 != 0, >= 4 MiB), active art-free contact.
        b_big = newton.ModelBuilder()
        for w in range(256):
            ox = (w % 16) * 2.5
            oy = (w // 16) * 2.5
            b_big.begin_world()
            if w < 193:  # n_arts[8] = 193 < W = 256!
                links, joints = [], []
                for i in range(8):
                    parent = -1 if i == 0 else links[-1]
                    lk = b_big.add_link(xform=wp.transform((ox + 0.08 * i, oy, 0.05), wp.quat_identity()))
                    b_big.add_shape_box(lk, hx=0.04, hy=0.04, hz=0.04)
                    # Joint frames match the link layout, so eval_fk keeps the chain flat and box 0 on link 1.
                    anchor = (ox, oy, 0.05) if i == 0 else (0.08, 0.0, 0.0)
                    j = b_big.add_joint_revolute(
                        parent, lk, parent_xform=wp.transform(anchor, wp.quat_identity()), axis=(0.0, 1.0, 0.0)
                    )
                    links.append(lk)
                    joints.append(j)
                b_big.add_articulation(joints)
            n_boxes = 3 if (w % 5 == 0) else 2  # total size-6 arts = 564 (564 % 256 != 0!)
            for k in range(n_boxes):
                pos = (ox + 0.08, oy, 0.13) if (k == 0 and w < 193) else (ox + 0.6 + 0.15 * k, oy + 0.3, 0.05)
                fb = b_big.add_body(xform=wp.transform(pos, wp.quat_identity()))
                b_big.add_shape_box(fb, hx=0.04, hy=0.04, hz=0.04)
            b_big.add_ground_plane()
            b_big.end_world()
        model = b_big.finalize(device=self.device)
        pipe = newton.CollisionPipeline(model, include_static_kinematic_pairs=False)
        contacts = pipe.contacts()
        common = {
            "articulation_constraint_max": 1024,
            "free_body_constraint_max": 1024,
            "drive_mode": "rows",
            "enable_joint_limits": False,
            "deterministic": wp.DeterministicMode.RUN_TO_RUN,
            "warn_constraint_overflow": False,
        }
        ref = SolverSteel(model, **common, virtual_memory_buffers=False)
        vmm = _make_vmm_solver(
            model,
            **common,
            virtual_memory_buffers=True,
            virtual_memory_growth="auto",
            virtual_memory_initial_rows=32,
            virtual_memory_min_worlds=0,
        )
        try:
            st = vmm.virtual_memory_stats()
            self.assertTrue(st["dense_vmm_enabled"])
            self.assertEqual(st["dense_j_group_sizes"], [6, 8])
            self.assertEqual(vmm._Y_by_size[6].shape, (1, 1, 1))
            self.assertEqual(vmm._Y_by_size[8].shape, (1, 1, 1))
            for sz in (6, 8):
                buf = vmm._vmm_j_group_bufs[sz]
                view = vmm._J_by_size[sz]
                n_arts = vmm._n_arts_by_size[sz]
                self.assertEqual(int(view.ptr), int(buf.base_ptr))
                self.assertEqual(tuple(view.strides), (sz * 4, n_arts * sz * 4, 4))
                self.assertGreater(buf.resident_bytes, 0)
                self.assertLess(buf.resident_bytes, buf.virtual_bytes)

            # Bitwise parity across 10 steps with active art-free contacts & eager growth.
            s0_r, s1_r, ctrl_r = model.state(), model.state(), model.control()
            s0_v, s1_v, ctrl_v = model.state(), model.state(), model.control()
            newton.eval_fk(model, s0_r.joint_q, s0_r.joint_qd, s0_r)
            newton.eval_fk(model, s0_v.joint_q, s0_v.joint_qd, s0_v)
            for _ in range(10):
                pipe.collide(s0_r, contacts)
                ref.step(s0_r, s1_r, ctrl_r, contacts, 1.0 / 240.0)
                vmm.step(s0_v, s1_v, ctrl_v, contacts, 1.0 / 240.0)
                s0_r, s1_r = s1_r, s0_r
                s0_v, s1_v = s1_v, s0_v
            wp.synchronize()
            np.testing.assert_array_equal(s0_v.body_q.numpy(), s0_r.body_q.numpy())
            np.testing.assert_array_equal(s0_v.body_qd.numpy(), s0_r.body_qd.numpy())
            self.assertGreater(
                float(np.max(np.abs(vmm._J_by_size[6][:10, : vmm._vmm_mapped_dense_rows, :].numpy()))), 0.0
            )

            # Inject failure in a grouped-J entry (index 2) and verify atomic rollback leaves mapped bytes & rows unchanged.
            res_before = vmm._vmm_dense_group.resident_bytes
            rows_before = vmm._vmm_mapped_dense_rows
            with self.assertRaises(RuntimeError):
                vmm._vmm_dense_group.ensure_mapped_elements(1024, _fail_on_index=2)
            self.assertEqual(vmm._vmm_dense_group.resident_bytes, res_before)
            self.assertEqual(vmm._vmm_mapped_dense_rows, rows_before)

            # External capture + recapture after verified growth, compared bitwise against dense captured ref.
            pipe.collide(s0_r, contacts)
            with wp.ScopedCapture(device=self.device) as cap_r:
                ref.step(s0_r, s1_r, ctrl_r, contacts, 1.0 / 240.0)
            wp.capture_launch(cap_r.graph)
            wp.synchronize()
            del cap_r
            vmm.prepare_for_capture(margin_factor=1.5)
            with wp.ScopedCapture(device=self.device) as cap:
                vmm.step(s0_v, s1_v, ctrl_v, contacts, 1.0 / 240.0)
            wp.capture_launch(cap.graph)
            wp.synchronize()
            del cap
            np.testing.assert_array_equal(s1_v.body_q.numpy(), s1_r.body_q.numpy())
            np.testing.assert_array_equal(s1_v.body_qd.numpy(), s1_r.body_qd.numpy())
            rows_before_grow = vmm._vmm_mapped_dense_rows
            vmm.ensure_virtual_memory_rows(dense_rows=min(1024, rows_before_grow + 64))
            self.assertGreater(vmm._vmm_mapped_dense_rows, rows_before_grow)
            pipe.collide(s1_r, contacts)
            with wp.ScopedCapture(device=self.device) as cap_r2:
                ref.step(s1_r, s0_r, ctrl_r, contacts, 1.0 / 240.0)
            wp.capture_launch(cap_r2.graph)
            wp.synchronize()
            del cap_r2
            with wp.ScopedCapture(device=self.device) as cap2:
                vmm.step(s1_v, s0_v, ctrl_v, contacts, 1.0 / 240.0)
            wp.capture_launch(cap2.graph)
            wp.synchronize()
            del cap2
            np.testing.assert_array_equal(s0_v.body_q.numpy(), s0_r.body_q.numpy())
            np.testing.assert_array_equal(s0_v.body_qd.numpy(), s0_r.body_qd.numpy())
        finally:
            vmm.close()

        # Grouped J VMM under next_step growth policy: clamped step -> grow_virtual_memory() -> mapped rows grow.
        vmm_ns = _make_vmm_solver(
            model,
            **common,
            virtual_memory_buffers=True,
            virtual_memory_growth="next_step",
            virtual_memory_initial_rows=32,
            virtual_memory_min_worlds=0,
        )
        try:
            self.assertEqual(vmm_ns.virtual_memory_stats()["dense_j_group_sizes"], [6, 8])
            rows0 = vmm_ns._vmm_mapped_dense_rows
            s0_n, s1_n, ctrl_n = model.state(), model.state(), model.control()
            newton.eval_fk(model, s0_n.joint_q, s0_n.joint_qd, s0_n)
            pipe.collide(s0_n, contacts)
            vmm_ns.step(s0_n, s1_n, ctrl_n, contacts, 1.0 / 240.0)
            wp.synchronize()
            grew = vmm_ns.grow_virtual_memory()
            self.assertTrue(grew)
            self.assertGreater(vmm_ns._vmm_mapped_dense_rows, rows0)
            vmm_ns.step(s0_n, s1_n, ctrl_n, contacts, 1.0 / 240.0)
            wp.synchronize()
            self.assertTrue(np.all(np.isfinite(s1_n.body_q.numpy())))
        finally:
            vmm_ns.close()

    def test_vmm_j_group_static_bound_and_exclusions(self) -> None:
        """2C: non-aliased static dense bound (exact DISTANCE+limits+vel+friction+drives+mimic) + stepped local & paired exclusions."""
        # Case 1: Non-aliased scene (size=11 arm + size=6 free box per world) with root DISTANCE (6 rows) + limits + vel limits + friction + drives + mimic.
        tmpl = newton.ModelBuilder()
        links, joints = [], []
        lk0 = tmpl.add_link(xform=wp.transform((0.0, 0.0, 0.5), wp.quat_identity()))
        tmpl.add_shape_box(lk0, hx=0.04, hy=0.04, hz=0.04)
        j0 = tmpl.add_joint_distance(-1, lk0, min_distance=0.0, max_distance=0.0)
        links.append(lk0)
        joints.append(j0)
        for i in range(1, 6):
            lk = tmpl.add_link(xform=wp.transform((0.08 * i, 0.0, 0.5), wp.quat_identity()))
            tmpl.add_shape_box(lk, hx=0.03, hy=0.03, hz=0.03)
            j = tmpl.add_joint_revolute(
                links[-1],
                lk,
                axis=(0.0, 1.0, 0.0),
                limit_lower=-0.5,
                limit_upper=0.5,
                velocity_limit=5.0,
                friction=0.1,
                target_ke=10.0,
                target_kd=1.0,
            )
            links.append(lk)
            joints.append(j)
        tmpl.add_articulation(joints)
        tmpl.set_joint_mimic(joints[-1], joints[-2])
        # Multirow loop-closure connect (3 rows per world) exercised in _max_static_dense_rows_per_world.
        tmpl.add_joint_ball(
            parent=links[-1],
            child=links[0],
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(0.4, 0.0, 0.0), wp.quat_identity()),
        )
        fb = tmpl.add_body(xform=wp.transform((0.0, 0.4, 0.05), wp.quat_identity()))
        tmpl.add_shape_box(fb, hx=0.04, hy=0.04, hz=0.04)
        tmpl.add_ground_plane()
        b = newton.ModelBuilder()
        b.replicate(tmpl, copy_count=256, spacing=(2.0, 2.0, 0.0))
        model = b.finalize(device=self.device)
        pipe = newton.CollisionPipeline(model, include_static_kinematic_pairs=False)
        contacts = pipe.contacts()
        common_st = {
            "articulation_constraint_max": 1024,
            "free_body_constraint_max": 1024,
            "enable_joint_limits": True,
            "enable_joint_velocity_limits": True,
            "enable_joint_friction": True,
            "drive_mode": "rows",
            "deterministic": wp.DeterministicMode.RUN_TO_RUN,
            "warn_constraint_overflow": False,
        }
        ref_st = SolverSteel(model, **common_st, virtual_memory_buffers=False)
        vmm = _make_vmm_solver(
            model,
            **common_st,
            virtual_memory_buffers=True,
            virtual_memory_growth="auto",
            virtual_memory_initial_rows=32,
            virtual_memory_min_worlds=0,
        )
        try:
            self.assertFalse(vmm._jy_world_aliased)
            self.assertEqual(vmm.virtual_memory_stats()["dense_j_group_sizes"], [6, 11])
            self.assertEqual(vmm._connect_count, 256)
            self.assertEqual(int(vmm._connect_rows_np[0]), 3)
            # Exact static bound: 11 non-free DOFs * (2 lim + 2 vlim + 1 fric + 1 drive) + 6 (root DISTANCE) + 1 (mimic) + 3 (connect) = 76 -> aligned to 96 > 32.
            static_bound = vmm._max_static_dense_rows_per_world(model)
            self.assertEqual(static_bound, 11 * 6 + 6 + 1 + 3)
            self.assertEqual(vmm._vmm_mapped_dense_rows, 96)
            s0_r, s1_r, ctrl_r = model.state(), model.state(), model.control()
            s0_v, s1_v, ctrl_v = model.state(), model.state(), model.control()
            newton.eval_fk(model, s0_r.joint_q, s0_r.joint_qd, s0_r)
            newton.eval_fk(model, s0_v.joint_q, s0_v.joint_qd, s0_v)
            pipe.collide(s0_r, contacts)
            ref_st.step(s0_r, s1_r, ctrl_r, contacts, 1.0 / 240.0)
            vmm.step(s0_v, s1_v, ctrl_v, contacts, 1.0 / 240.0)
            wp.synchronize()
            np.testing.assert_array_equal(s1_v.body_q.numpy(), s1_r.body_q.numpy())
            np.testing.assert_array_equal(s1_v.body_qd.numpy(), s1_r.body_qd.numpy())
            # Second step: refresh collisions from matched s1_r and compare dense captured vs VMM captured bitwise.
            pipe.collide(s1_r, contacts)
            with wp.ScopedCapture(device=self.device) as cap_r:
                ref_st.step(s1_r, s0_r, ctrl_r, contacts, 1.0 / 240.0)
            wp.capture_launch(cap_r.graph)
            wp.synchronize()
            del cap_r
            vmm.prepare_for_capture(margin_factor=1.5)
            with wp.ScopedCapture(device=self.device) as cap:
                vmm.step(s1_v, s0_v, ctrl_v, contacts, 1.0 / 240.0)
            wp.capture_launch(cap.graph)
            wp.synchronize()
            del cap
            np.testing.assert_array_equal(s0_v.body_q.numpy(), s0_r.body_q.numpy())
            np.testing.assert_array_equal(s0_v.body_qd.numpy(), s0_r.body_qd.numpy())
        finally:
            vmm.close()

        # Case 2: local_internal_fast_path excludes grouped J VMM while preserving world VMM; step and check parity.
        tmpl_loc = newton.ModelBuilder()
        l_loc, j_loc = [], []
        for i in range(8):
            parent = -1 if i == 0 else l_loc[-1]
            lk = tmpl_loc.add_link(xform=wp.transform((0.08 * i, 0.0, 0.05), wp.quat_identity()))
            tmpl_loc.add_shape_box(lk, hx=0.04, hy=0.04, hz=0.04)
            j = tmpl_loc.add_joint_revolute(parent, lk, axis=(0.0, 1.0, 0.0), limit_lower=-0.5, limit_upper=0.5)
            l_loc.append(lk)
            j_loc.append(j)
        tmpl_loc.add_articulation(j_loc)
        for k in range(4):
            fb = tmpl_loc.add_body(xform=wp.transform((0.3 + 0.15 * k, 0.3, 0.05), wp.quat_identity()))
            tmpl_loc.add_shape_box(fb, hx=0.04, hy=0.04, hz=0.04)
        tmpl_loc.add_ground_plane()
        b_loc = newton.ModelBuilder()
        b_loc.replicate(tmpl_loc, copy_count=256, spacing=(2.0, 2.0, 0.0))
        m_loc = b_loc.finalize(device=self.device)
        p_loc = newton.CollisionPipeline(m_loc, include_static_kinematic_pairs=False)
        c_loc = p_loc.contacts()
        common_loc = {
            "articulation_constraint_max": 1024,
            "free_body_constraint_max": 1024,
            "enable_joint_limits": True,
            "deterministic": wp.DeterministicMode.RUN_TO_RUN,
            "warn_constraint_overflow": False,
        }
        ref_loc = SolverSteel(m_loc, **common_loc, virtual_memory_buffers=False)
        s_loc = _make_vmm_solver(
            m_loc,
            **common_loc,
            virtual_memory_buffers=True,
            virtual_memory_initial_rows=32,
            virtual_memory_min_worlds=0,
        )
        try:
            self.assertTrue(s_loc._local_internal_fast_path)
            # Both size=8 (8 MiB) and size=6 (24 MiB) exceed the 4 MiB threshold independently.
            self.assertGreaterEqual(s_loc._n_arts_by_size[8] * 1024 * 8 * 4, 4 * 1024 * 1024)
            self.assertGreaterEqual(s_loc._n_arts_by_size[6] * 1024 * 6 * 4, 4 * 1024 * 1024)
            st_loc = s_loc.virtual_memory_stats()
            self.assertTrue(st_loc["dense_vmm_enabled"])
            self.assertEqual(st_loc["dense_j_group_sizes"], [])
            self.assertLess(st_loc["mapped_dense_rows"], 1024)
            s0_r, s1_r, ctrl_r = m_loc.state(), m_loc.state(), m_loc.control()
            s0_v, s1_v, ctrl_v = m_loc.state(), m_loc.state(), m_loc.control()
            newton.eval_fk(m_loc, s0_r.joint_q, s0_r.joint_qd, s0_r)
            newton.eval_fk(m_loc, s0_v.joint_q, s0_v.joint_qd, s0_v)
            for _ in range(3):
                p_loc.collide(s0_r, c_loc)
                ref_loc.step(s0_r, s1_r, ctrl_r, c_loc, 1.0 / 240.0)
                s_loc.step(s0_v, s1_v, ctrl_v, c_loc, 1.0 / 240.0)
                s0_r, s1_r = s1_r, s0_r
                s0_v, s1_v = s1_v, s0_v
            wp.synchronize()
            self.assertLess(s_loc._vmm_mapped_dense_rows, 1024)
            np.testing.assert_array_equal(s0_v.body_q.numpy(), s0_r.body_q.numpy())
            np.testing.assert_array_equal(s0_v.body_qd.numpy(), s0_r.body_qd.numpy())
        finally:
            s_loc.close()

        # Case 3: Non-factor paired response (_paired_response_primary_size=18, _paired_factor_coordinates=False) keeps grouped J dense.
        tmpl_p = newton.ModelBuilder()
        lp, jp = [], []
        for i in range(18):
            parent = -1 if i == 0 else lp[-1]
            lk = tmpl_p.add_link(xform=wp.transform((0.08 * i, 0.0, 0.50), wp.quat_identity()))
            tmpl_p.add_shape_box(lk, hx=0.03, hy=0.03, hz=0.03)
            j = tmpl_p.add_joint_revolute(
                parent,
                lk,
                parent_xform=wp.transform((0.0 if i == 0 else 0.08, 0.0, 0.50 if i == 0 else 0.0), wp.quat_identity()),
                axis=(0.0, 1.0, 0.0),
            )
            lp.append(lk)
            jp.append(j)
        tmpl_p.add_articulation(jp)
        fb_p = tmpl_p.add_body(xform=wp.transform((0.08, 0.0, 0.55), wp.quat_identity()))
        tmpl_p.add_shape_box(fb_p, hx=0.04, hy=0.04, hz=0.04)
        tmpl_p.add_ground_plane()
        b_p = newton.ModelBuilder()
        b_p.replicate(tmpl_p, copy_count=256, spacing=(3.0, 3.0, 0.0))
        m_p = b_p.finalize(device=self.device)
        p_p = newton.CollisionPipeline(m_p, include_static_kinematic_pairs=False)
        c_p = p_p.contacts()
        common_p = {
            "articulation_constraint_max": 1024,
            "free_body_constraint_max": 1024,
            "drive_mode": "rows",
            "enable_joint_limits": False,
            "deterministic": wp.DeterministicMode.RUN_TO_RUN,
            "warn_constraint_overflow": False,
        }
        ref_p = SolverSteel(m_p, **common_p, virtual_memory_buffers=False)
        s_p = _make_vmm_solver(
            m_p,
            **common_p,
            virtual_memory_buffers=True,
            virtual_memory_initial_rows=32,
            virtual_memory_min_worlds=0,
        )
        try:
            self.assertEqual(s_p._paired_response_primary_size, 18)
            self.assertEqual(s_p._paired_response_secondary_size, 6)
            self.assertFalse(s_p._paired_factor_coordinates)
            # Secondary size=6 (6 MiB) independently exceeds the 4 MiB threshold.
            self.assertGreaterEqual(s_p._n_arts_by_size[6] * 1024 * 6 * 4, 4 * 1024 * 1024)
            st_p = s_p.virtual_memory_stats()
            self.assertTrue(st_p["dense_vmm_enabled"])
            self.assertEqual(st_p["dense_j_group_sizes"], [])
            self.assertLess(st_p["mapped_dense_rows"], 1024)
            s0_r, s1_r, ctrl_r = m_p.state(), m_p.state(), m_p.control()
            s0_v, s1_v, ctrl_v = m_p.state(), m_p.state(), m_p.control()
            newton.eval_fk(m_p, s0_r.joint_q, s0_r.joint_qd, s0_r)
            newton.eval_fk(m_p, s0_v.joint_q, s0_v.joint_qd, s0_v)
            for _ in range(3):
                p_p.collide(s0_r, c_p)
                ref_p.step(s0_r, s1_r, ctrl_r, c_p, 1.0 / 240.0)
                s_p.step(s0_v, s1_v, ctrl_v, c_p, 1.0 / 240.0)
                s0_r, s1_r = s1_r, s0_r
                s0_v, s1_v = s1_v, s0_v
            wp.synchronize()
            self.assertLess(s_p._vmm_mapped_dense_rows, 1024)
            np.testing.assert_array_equal(s0_v.body_q.numpy(), s0_r.body_q.numpy())
            np.testing.assert_array_equal(s0_v.body_qd.numpy(), s0_r.body_qd.numpy())
        finally:
            s_p.close()

    def test_dead_dense_sizes_mimic_propagation_and_mixed_nonfree(self) -> None:
        """2D: colored propagation with size-8 mimic arm + size-6 free boxes elides size-6 J/Y; mixed non-free size-6 stays allocated."""
        # Case 1: size-8 arm with mimic joint + size-6 free box under colored propagation.
        tmpl = newton.ModelBuilder()
        links, joints = [], []
        for i in range(8):
            parent = -1 if i == 0 else links[-1]
            lk = tmpl.add_link(xform=wp.transform((0.08 * i, 0.0, 0.5), wp.quat_identity()))
            tmpl.add_shape_box(lk, hx=0.03, hy=0.03, hz=0.03)
            j = tmpl.add_joint_revolute(parent, lk, axis=(0.0, 1.0, 0.0))
            links.append(lk)
            joints.append(j)
        tmpl.add_articulation(joints)
        tmpl.set_joint_mimic(joints[-1], joints[-2])
        newton.solvers.mujoco.add_equality_joint(tmpl, joints[-1], joints[-3])
        fb = tmpl.add_body(xform=wp.transform((0.0, 0.4, 0.05), wp.quat_identity()))
        tmpl.add_shape_box(fb, hx=0.05, hy=0.05, hz=0.05)
        tmpl.add_ground_plane()
        b = newton.ModelBuilder()
        b.replicate(tmpl, copy_count=4, spacing=(2.0, 2.0, 0.0))
        m_prop = b.finalize(device=self.device)
        s_prop = SolverSteel(
            m_prop,
            solve_mode="colored",
            articulated_contact_response="propagation",
            enable_joint_limits=False,
            warn_constraint_overflow=False,
        )
        self.assertGreater(s_prop._mimic_count, 0)
        self.assertEqual(s_prop._mimic_sizes, frozenset({8}))
        self.assertIn(6, s_prop._dead_dense_sizes)
        self.assertEqual(s_prop._J_by_size[6].shape, (1, 1, 1))
        self.assertEqual(s_prop._Y_by_size[6].shape, (1, 1, 1))
        pipe = newton.CollisionPipeline(m_prop, include_static_kinematic_pairs=False)
        contacts = pipe.contacts()
        s0, s1, ctrl = m_prop.state(), m_prop.state(), m_prop.control()
        newton.eval_fk(m_prop, s0.joint_q, s0.joint_qd, s0)
        for _ in range(5):
            pipe.collide(s0, contacts)
            s_prop.step(s0, s1, ctrl, contacts, 1.0 / 240.0)
            s0, s1 = s1, s0
        wp.synchronize()
        self.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)
        self.assertTrue(np.all(np.isfinite(s0.body_q.numpy())))

        # Case 2: mixed size-6 group containing a non-free 6-DOF articulated chain + free box must NOT enter _dead_dense_sizes.
        tmpl2 = newton.ModelBuilder()
        links2, joints2 = [], []
        for i in range(6):
            parent = -1 if i == 0 else links2[-1]
            lk = tmpl2.add_link(xform=wp.transform((0.08 * i, 0.0, 0.5), wp.quat_identity()))
            tmpl2.add_shape_box(lk, hx=0.03, hy=0.03, hz=0.03)
            j = tmpl2.add_joint_revolute(parent, lk, axis=(0.0, 1.0, 0.0))
            links2.append(lk)
            joints2.append(j)
        tmpl2.add_articulation(joints2)
        fb2 = tmpl2.add_body(xform=wp.transform((0.0, 0.4, 0.05), wp.quat_identity()))
        tmpl2.add_shape_box(fb2, hx=0.05, hy=0.05, hz=0.05)
        tmpl2.add_ground_plane()
        b2 = newton.ModelBuilder()
        b2.replicate(tmpl2, copy_count=4, spacing=(2.0, 2.0, 0.0))
        m_mix6 = b2.finalize(device=self.device)
        s_mix6 = SolverSteel(
            m_mix6,
            solve_mode="colored",
            articulated_contact_response="propagation",
            enable_joint_limits=False,
            warn_constraint_overflow=False,
        )
        self.assertNotIn(6, s_mix6._dead_dense_sizes)

    def test_vmm_full_reset_preserves_unmet_demand_for_grow(self) -> None:
        """Full reset preserves pending VMM demand/overflow so reset-then-grow still grows."""
        model = _build_box_stack_scene(512, boxes_per_world=2, device=self.device)
        pipe = newton.CollisionPipeline(model, include_static_kinematic_pairs=False)
        contacts = pipe.contacts()
        solver = _make_vmm_solver(
            model,
            free_body_constraint_max=512,
            friction_anchor_beta=0.2,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            warn_constraint_overflow=False,
            virtual_memory_buffers=True,
            virtual_memory_growth="next_step",
            virtual_memory_min_worlds=0,
            virtual_memory_patch_min_worlds=0,
            virtual_memory_initial_rows=4,
            virtual_memory_row_block=32,
        )
        try:
            s0, s1, ctrl = model.state(), model.state(), model.control()
            newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
            pipe.collide(s0, contacts)
            solver.step(s0, s1, ctrl, contacts, 1.0 / 240.0)
            wp.synchronize()
            before = solver.virtual_memory_stats()
            self.assertTrue(
                before["sticky_overflow_dense"] or before["sticky_overflow_mf"] or before["sticky_overflow_patch"]
            )
            # Full reset must NOT wipe pending unmet demand or sticky overflow.
            solver.reset(s1)
            after_reset = solver.virtual_memory_stats()
            self.assertEqual(after_reset["sticky_overflow_mf"], before["sticky_overflow_mf"])
            self.assertEqual(after_reset["sticky_overflow_dense"], before["sticky_overflow_dense"])
            self.assertEqual(after_reset["sticky_overflow_patch"], before["sticky_overflow_patch"])
            self.assertGreaterEqual(after_reset["peak_demand_dense"], before["peak_demand_dense"])
            self.assertGreaterEqual(after_reset["peak_demand_mf"], before["peak_demand_mf"])
            self.assertGreaterEqual(after_reset["peak_demand_patch"], before["peak_demand_patch"])
            # Growing after reset must still grow the overflowing pools.
            self.assertTrue(solver.grow_virtual_memory())
            after_grow = solver.virtual_memory_stats()
            grew_any = (
                after_grow["mapped_dense_rows"] > before["mapped_dense_rows"]
                or after_grow["mapped_mf_rows"] > before["mapped_mf_rows"]
                or after_grow["mapped_patch_capacity"] > before["mapped_patch_capacity"]
            )
            self.assertTrue(grew_any)
            self.assertTrue(solver.acknowledge_virtual_memory_overflow())
            after_ack = solver.virtual_memory_stats()
            self.assertFalse(after_ack["sticky_overflow_mf"])
            self.assertFalse(after_ack["sticky_overflow_dense"])
            self.assertFalse(after_ack["sticky_overflow_patch"])
        finally:
            solver.close()

    def test_vmm_ellipsoid_patch_limit_surface_bitwise_parity(self) -> None:
        """Ellipsoid friction-patch limit surface matches dense bitwise under MF + patch VMM."""
        model = _build_box_stack_scene(512, boxes_per_world=2, device=self.device)
        model.rigid_contact_max = 393216
        pipe = newton.CollisionPipeline(
            model, include_static_kinematic_pairs=False, deterministic=wp.DeterministicMode.RUN_TO_RUN
        )
        contacts = pipe.contacts()
        dense = SolverSteel(
            model,
            free_body_constraint_max=512,
            friction_anchor_beta=0.2,
            friction_patch_limit_surface="ellipsoid",
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            warn_constraint_overflow=False,
        )
        vmm = _make_vmm_solver(
            model,
            free_body_constraint_max=512,
            friction_anchor_beta=0.2,
            friction_patch_limit_surface="ellipsoid",
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            warn_constraint_overflow=False,
            virtual_memory_buffers=True,
            virtual_memory_growth="auto",
            virtual_memory_min_worlds=0,
            virtual_memory_patch_min_worlds=0,
            virtual_memory_initial_rows=16,
            virtual_memory_row_block=32,
        )
        try:
            st = vmm.virtual_memory_stats()
            self.assertTrue(st["enabled"])
            self.assertTrue(st["patch_vmm_enabled"])
            sd0, sd1, cd = model.state(), model.state(), model.control()
            sv0, sv1, cv = model.state(), model.state(), model.control()
            newton.eval_fk(model, sd0.joint_q, sd0.joint_qd, sd0)
            newton.eval_fk(model, sv0.joint_q, sv0.joint_qd, sv0)
            for _ in range(5):
                pipe.collide(sd0, contacts)
                dense.step(sd0, sd1, cd, contacts, 1.0 / 240.0)
                pipe.collide(sv0, contacts)
                vmm.step(sv0, sv1, cv, contacts, 1.0 / 240.0)
                sd0, sd1 = sd1, sd0
                sv0, sv1 = sv1, sv0
            wp.synchronize()
            np.testing.assert_array_equal(sv0.body_q.numpy(), sd0.body_q.numpy())
            np.testing.assert_array_equal(sv0.body_qd.numpy(), sd0.body_qd.numpy())
        finally:
            vmm.close()

    def test_vmm_dense_init_partial_failure_closes_allocated_buffers(self) -> None:
        """Partial allocation/mapping failure in _plan_and_alloc_dense_vmm closes already-created buffers and leaves dense VMM disabled."""
        model = _build_mixed_response_model(self.device, world_count=512, static_support=True, friction=0.7)

        created: list[_vmm.CudaVmmBuffer] = []
        orig_cls = _vmm.CudaVmmBuffer

        def _failing_buf(*args, **kwargs):
            if len(created) == 1:
                raise RuntimeError("injected dense VMM buffer alloc failure")
            buf = orig_cls(*args, **kwargs)
            created.append(buf)
            return buf

        with (
            mock.patch.object(_vmm, "CudaVmmBuffer", side_effect=_failing_buf),
            self.assertRaisesRegex(RuntimeError, "injected dense VMM buffer alloc failure"),
        ):
            _make_vmm_solver(
                model,
                articulation_constraint_max=256,
                free_body_constraint_max=512,
                pinch_blocks=False,
                warn_constraint_overflow=False,
                virtual_memory_buffers=True,
                virtual_memory_min_worlds=0,
            )
        self.assertEqual(len(created), 1)
        self.assertTrue(created[0]._closed)
        with self.assertRaises(RuntimeError):
            created[0].fill_resident_byte(0)

    def _make_colored_patch_solver(self, model, **kwargs):
        with self.assertWarnsRegex(NewtonWarning, "matrix-free VMM buffers falling back.*requires serial MF-GS route"):
            solver = _make_vmm_solver(model, **kwargs)
        self.assertFalse(solver._vmm_mf_enabled)
        self.assertTrue(solver.virtual_memory_stats()["patch_vmm_enabled"])
        return solver

    def test_vmm_colored_immediate_and_rod_patch_vmm_lifecycle_and_parity(self) -> None:
        """Immediate-coloring and colored-rod routes activate patch VMM and match dense bitwise across empty, growth, and capture."""
        # Case 1: Colored immediate (free boxes, _immediate_colors active, _immediate_block inactive).
        tmpl_box = newton.ModelBuilder()
        for k in range(10):
            b = tmpl_box.add_body(xform=wp.transform((0.35 * k, 0.0, 0.05), wp.quat_identity()))
            tmpl_box.add_shape_box(b, hx=0.05, hy=0.05, hz=0.05)
        tmpl_box.add_ground_plane()
        b_box = newton.ModelBuilder()
        b_box.replicate(tmpl_box, copy_count=2048, spacing=(4.0, 1.0, 0.0))
        m_box = b_box.finalize(device=self.device)
        m_box.rigid_contact_max = 393216

        # Case 2: Colored rod (2 Cosserat rods/world, _immediate_colors AND _immediate_block active).
        tmpl_rod = newton.ModelBuilder()
        for y in (-0.25, 0.25):
            rod = newton.Rod.create_straight(
                start=(-0.3, y, 0.025), direction=(1.0, 0.0, 0.0), length=0.6, segment_count=8, radius=0.015
            )
            tmpl_rod.add_rod(rod=rod, bend_stiffness=2.0, twist_stiffness=1.0)
        tmpl_rod.add_ground_plane()
        b_rod = newton.ModelBuilder()
        b_rod.replicate(tmpl_rod, copy_count=1280, spacing=(1.2, 1.2, 0.0))
        m_rod = b_rod.finalize(device=self.device)
        m_rod.rigid_contact_max = 393216

        for label, model, expect_block in (
            ("colored_imm", m_box, False),
            ("colored_rod", m_rod, True),
        ):
            with self.subTest(scene=label):
                pipe = newton.CollisionPipeline(
                    model,
                    include_static_kinematic_pairs=False,
                    rigid_contact_max=393216,
                    deterministic=wp.DeterministicMode.RUN_TO_RUN,
                )
                contacts = pipe.contacts()
                common = {
                    "solve_mode": "colored",
                    "articulation_constraint_max": 256,
                    "free_body_constraint_max": 128,
                    "friction_anchor_beta": 0.2,
                    "deterministic": wp.DeterministicMode.RUN_TO_RUN,
                    "warn_constraint_overflow": False,
                }
                dense = SolverSteel(model, **common)
                vmm = self._make_colored_patch_solver(
                    model,
                    **common,
                    virtual_memory_buffers=True,
                    virtual_memory_growth="auto",
                    virtual_memory_min_worlds=0,
                    virtual_memory_patch_min_worlds=0,
                    virtual_memory_initial_rows=16,
                    virtual_memory_row_block=32,
                )
                try:
                    self.assertIsNotNone(vmm._immediate_colors)
                    if expect_block:
                        self.assertIsNotNone(vmm._immediate_block)
                    else:
                        self.assertIsNone(vmm._immediate_block)
                    st0 = vmm.virtual_memory_stats()
                    self.assertTrue(st0["patch_vmm_enabled"])
                    self.assertEqual(st0["patch_active_capacity"], 65536)

                    # 1. Empty contacts step matches dense bitwise (raw bytes + finite).
                    sd0, sd1, cd = model.state(), model.state(), model.control()
                    sv0, sv1, cv = model.state(), model.state(), model.control()
                    newton.eval_fk(model, sd0.joint_q, sd0.joint_qd, sd0)
                    newton.eval_fk(model, sv0.joint_q, sv0.joint_qd, sv0)
                    contacts.clear()
                    dense.step(sd0, sd1, cd, contacts, 1.0 / 240.0)
                    vmm.step(sv0, sv1, cv, contacts, 1.0 / 240.0)
                    wp.synchronize()
                    self.assertTrue(np.all(np.isfinite(sv1.body_q.numpy())))
                    self.assertTrue(np.all(np.isfinite(sv1.body_qd.numpy())))
                    np.testing.assert_array_equal(
                        sv1.body_q.numpy().view(np.uint32), sd1.body_q.numpy().view(np.uint32)
                    )
                    np.testing.assert_array_equal(
                        sv1.body_qd.numpy().view(np.uint32), sd1.body_qd.numpy().view(np.uint32)
                    )

                    # 2. Eager growth past 65,536 contacts matches dense bitwise.
                    sd0, sd1 = sd1, sd0
                    sv0, sv1 = sv1, sv0
                    for _ in range(3):
                        pipe.collide(sd0, contacts)
                        dense.step(sd0, sd1, cd, contacts, 1.0 / 240.0)
                        pipe.collide(sv0, contacts)
                        vmm.step(sv0, sv1, cv, contacts, 1.0 / 240.0)
                        sd0, sd1 = sd1, sd0
                        sv0, sv1 = sv1, sv0
                    wp.synchronize()
                    self.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 65536)
                    self.assertGreater(vmm.virtual_memory_stats()["patch_active_capacity"], 65536)
                    self.assertFalse(vmm.virtual_memory_stats()["sticky_overflow_patch"])
                    self.assertTrue(np.all(np.isfinite(sv0.body_q.numpy())))
                    self.assertTrue(np.all(np.isfinite(sv0.body_qd.numpy())))
                    np.testing.assert_array_equal(
                        sv0.body_q.numpy().view(np.uint32), sd0.body_q.numpy().view(np.uint32)
                    )
                    np.testing.assert_array_equal(
                        sv0.body_qd.numpy().view(np.uint32), sd0.body_qd.numpy().view(np.uint32)
                    )

                    # 3. Captured replay after prepare_for_capture matches dense bitwise.
                    vmm.prepare_for_capture(margin_factor=1.5)
                    with wp.ScopedCapture(device=self.device) as cap_d:
                        pipe.collide(sd0, contacts)
                        dense.step(sd0, sd1, cd, contacts, 1.0 / 240.0)
                    with wp.ScopedCapture(device=self.device) as cap_v:
                        pipe.collide(sv0, contacts)
                        vmm.step(sv0, sv1, cv, contacts, 1.0 / 240.0)
                    wp.capture_launch(cap_d.graph)
                    wp.capture_launch(cap_v.graph)
                    wp.synchronize()
                    del cap_d, cap_v
                    self.assertFalse(vmm.virtual_memory_stats()["sticky_overflow_patch"])
                    self.assertTrue(np.all(np.isfinite(sv1.body_q.numpy())))
                    self.assertTrue(np.all(np.isfinite(sv1.body_qd.numpy())))
                    np.testing.assert_array_equal(
                        sv1.body_q.numpy().view(np.uint32), sd1.body_q.numpy().view(np.uint32)
                    )
                    np.testing.assert_array_equal(
                        sv1.body_qd.numpy().view(np.uint32), sd1.body_qd.numpy().view(np.uint32)
                    )
                finally:
                    vmm.close()

        # 4. Partial VMM Contacts (active_cap < rigid_contact_max, active_cap > patch prefix) + fixed-mapping capture.
        pipe_vc = newton.CollisionPipeline(
            m_rod,
            include_static_kinematic_pairs=False,
            rigid_contact_max=393216,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            virtual_memory_contacts=True,
        )
        c_vc = pipe_vc.contacts()
        vmm_vc = self._make_colored_patch_solver(
            m_rod,
            solve_mode="colored",
            articulation_constraint_max=256,
            free_body_constraint_max=128,
            friction_anchor_beta=0.2,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            warn_constraint_overflow=False,
            virtual_memory_buffers=True,
            virtual_memory_growth="auto",
            virtual_memory_min_worlds=0,
            virtual_memory_patch_min_worlds=0,
            virtual_memory_initial_rows=16,
            virtual_memory_row_block=32,
        )
        try:
            self.assertTrue(c_vc.vmm_enabled)
            pipe_vc.ensure_virtual_memory_contacts(c_vc, 131072)
            self.assertEqual(c_vc.rigid_contact_active_capacity, 131072)
            self.assertLess(c_vc.rigid_contact_active_capacity, c_vc.rigid_contact_max)
            self.assertGreater(
                c_vc.rigid_contact_active_capacity, vmm_vc.virtual_memory_stats()["patch_active_capacity"]
            )
            s0, s1, ctrl = m_rod.state(), m_rod.state(), m_rod.control()
            newton.eval_fk(m_rod, s0.joint_q, s0.joint_qd, s0)
            pipe_vc.collide(s0, c_vc)
            self.assertGreater(int(c_vc.rigid_contact_count.numpy()[0]), 65536)
            vmm_vc.step(s0, s1, ctrl, c_vc, 1.0 / 240.0)
            wp.synchronize()
            self.assertGreater(vmm_vc.virtual_memory_stats()["patch_active_capacity"], 65536)
            vmm_vc.prepare_for_capture(margin_factor=1.5)
            with wp.ScopedCapture(device=self.device) as cap_vc:
                pipe_vc.collide(s1, c_vc)
                vmm_vc.step(s1, s0, ctrl, c_vc, 1.0 / 240.0)
            wp.capture_launch(cap_vc.graph)
            wp.synchronize()
            del cap_vc
            self.assertFalse(c_vc.virtual_memory_saturated())
            self.assertFalse(vmm_vc.virtual_memory_stats()["sticky_overflow_patch"])
            self.assertTrue(np.all(np.isfinite(s0.body_q.numpy())))
        finally:
            vmm_vc.close()
            c_vc.close()
            pipe_vc.close()

    def test_vmm_colored_immediate_and_rod_clamped_stale_tail_and_recovery(self) -> None:
        """Clamped colored-immediate and colored-rod steps dispatch effective count, ignore stale tail metadata, and recover."""
        tmpl_box = newton.ModelBuilder()
        for k in range(10):
            b = tmpl_box.add_body(xform=wp.transform((0.35 * k, 0.0, 0.05), wp.quat_identity()))
            tmpl_box.add_shape_box(b, hx=0.05, hy=0.05, hz=0.05)
        tmpl_box.add_ground_plane()
        b_box = newton.ModelBuilder()
        b_box.replicate(tmpl_box, copy_count=2048, spacing=(4.0, 1.0, 0.0))
        m_box = b_box.finalize(device=self.device)
        m_box.rigid_contact_max = 393216

        tmpl_rod = newton.ModelBuilder()
        for y in (-0.25, 0.25):
            rod = newton.Rod.create_straight(
                start=(-0.3, y, 0.025), direction=(1.0, 0.0, 0.0), length=0.6, segment_count=8, radius=0.015
            )
            tmpl_rod.add_rod(rod=rod, bend_stiffness=2.0, twist_stiffness=1.0)
        tmpl_rod.add_ground_plane()
        b_rod = newton.ModelBuilder()
        b_rod.replicate(tmpl_rod, copy_count=1280, spacing=(1.2, 1.2, 0.0))
        m_rod = b_rod.finalize(device=self.device)
        m_rod.rigid_contact_max = 393216

        for label, model, expect_block in (
            ("colored_imm", m_box, False),
            ("colored_rod", m_rod, True),
        ):
            for det_mode in (wp.DeterministicMode.RUN_TO_RUN, wp.DeterministicMode.NOT_GUARANTEED):
                with self.subTest(scene=label, deterministic=det_mode):
                    pipe = newton.CollisionPipeline(
                        model,
                        include_static_kinematic_pairs=False,
                        rigid_contact_max=393216,
                        deterministic=wp.DeterministicMode.RUN_TO_RUN,
                    )
                    contacts = pipe.contacts()
                    common = {
                        "solve_mode": "colored",
                        "articulation_constraint_max": 256,
                        "free_body_constraint_max": 128,
                        "friction_anchor_beta": 0.2,
                        "deterministic": det_mode,
                        "warn_constraint_overflow": False,
                    }
                    vmm_clean = self._make_colored_patch_solver(
                        model,
                        **common,
                        virtual_memory_buffers=True,
                        virtual_memory_growth="next_step",
                        virtual_memory_min_worlds=0,
                        virtual_memory_patch_min_worlds=0,
                        virtual_memory_initial_rows=16,
                        virtual_memory_row_block=32,
                    )
                    vmm_dirty = self._make_colored_patch_solver(
                        model,
                        **common,
                        virtual_memory_buffers=True,
                        virtual_memory_growth="next_step",
                        virtual_memory_min_worlds=0,
                        virtual_memory_patch_min_worlds=0,
                        virtual_memory_initial_rows=16,
                        virtual_memory_row_block=32,
                    )
                    try:
                        if expect_block:
                            self.assertIsNotNone(vmm_dirty._immediate_block)
                        s_init = model.state()
                        newton.eval_fk(model, s_init.joint_q, s_init.joint_qd, s_init)
                        pipe.collide(s_init, contacts)
                        n_contacts = int(contacts.rigid_contact_count.numpy()[0])
                        self.assertGreater(n_contacts, 65536)

                        # Seed explicit clean -1 sentinels on vmm_clean and distinct plausible dirty entries
                        # (free row for boxes, dense row for rods) above the 65,536 prefix on vmm_dirty.
                        for s_obj, is_dirty in ((vmm_clean, False), (vmm_dirty, True)):
                            slot_arr = s_obj._contact_slot.numpy()
                            path_arr = s_obj._contact_path.numpy()
                            world_arr = s_obj._contact_world.numpy()
                            needed_arr = s_obj._contact_slots_needed.numpy()
                            art_a_arr = s_obj._contact_art_a.numpy()
                            art_b_arr = s_obj._contact_art_b.numpy()
                            if is_dirty:
                                slot_arr[65536:n_contacts] = 0
                                path_arr[65536:n_contacts] = 0 if expect_block else 1
                                world_arr[65536:n_contacts] = 0
                                needed_arr[65536:n_contacts] = 3
                                art_a_arr[65536:n_contacts] = 0
                                art_b_arr[65536:n_contacts] = -1
                            else:
                                slot_arr[65536:n_contacts] = -1
                                path_arr[65536:n_contacts] = -1
                                world_arr[65536:n_contacts] = -1
                                needed_arr[65536:n_contacts] = 0
                            s_obj._contact_slot.assign(slot_arr)
                            s_obj._contact_path.assign(path_arr)
                            s_obj._contact_world.assign(world_arr)
                            s_obj._contact_slots_needed.assign(needed_arr)
                            s_obj._contact_art_a.assign(art_a_arr)
                            s_obj._contact_art_b.assign(art_b_arr)

                        # Spy on wp.launch during vmm_dirty.step to assert _collect and _mark receive
                        # solver._vmm_step_contact_count(contacts) (effective 65,536) and dim == active_capacity.
                        orig_launch = wp.launch
                        seen_collect: list[tuple[int, object]] = []
                        seen_mark: list[tuple[int, object, int]] = []

                        def _spy_launch(kernel, *args, _sc=seen_collect, _sm=seen_mark, _ol=orig_launch, **kwargs):
                            kname = getattr(kernel, "key", getattr(kernel, "__name__", ""))
                            inputs = kwargs.get("inputs", args[1] if len(args) > 1 else ())
                            dim = kwargs.get("dim", args[0] if args else None)
                            if kname.endswith("._collect") or kname == "_collect":
                                _sc.append((int(dim), inputs[0]))
                            elif kname.endswith("._mark") or kname == "_mark":
                                _sm.append((int(dim), inputs[0], int(inputs[-1])))
                            return _ol(kernel, *args, **kwargs)

                        sc0, sc1 = model.state(), model.state()
                        sd0, sd1 = model.state(), model.state()
                        ctrl = model.control()
                        newton.eval_fk(model, sc0.joint_q, sc0.joint_qd, sc0)
                        newton.eval_fk(model, sd0.joint_q, sd0.joint_qd, sd0)
                        vmm_clean.step(sc0, sc1, ctrl, contacts, 1.0 / 240.0)
                        with mock.patch.object(wp, "launch", side_effect=_spy_launch):
                            vmm_dirty.step(sd0, sd1, ctrl, contacts, 1.0 / 240.0)
                        wp.synchronize()

                        # Verify effective count == 65,536 and exact dispatch to _collect and _mark.
                        self.assertEqual(int(vmm_dirty._vmm_effective_contact_count.numpy()[0]), 65536)
                        self.assertGreaterEqual(len(seen_collect), 1)
                        for dim_c, cnt_c in seen_collect:
                            self.assertEqual(dim_c, contacts.rigid_contact_active_capacity)
                            self.assertIs(cnt_c, vmm_dirty._vmm_effective_contact_count)
                        if expect_block:
                            self.assertGreaterEqual(len(seen_mark), 1)
                            for dim_m, cnt_m, _geom in seen_mark:
                                self.assertEqual(dim_m, contacts.rigid_contact_active_capacity)
                                self.assertIs(cnt_m, vmm_dirty._vmm_effective_contact_count)
                            # Exercise claim path (geometric=1) explicitly under clamped effective count.
                            seen_mark.clear()
                            vmm_dirty._vmm_patch_clamped_step = True
                            with mock.patch.object(wp, "launch", side_effect=_spy_launch):
                                vmm_dirty._immediate_block.claim(vmm_dirty, contacts)
                            wp.synchronize()
                            self.assertEqual(len(seen_mark), 1)
                            self.assertEqual(seen_mark[0][2], 1)
                            self.assertIs(seen_mark[0][1], vmm_dirty._vmm_effective_contact_count)

                        st_dirty = vmm_dirty.virtual_memory_stats()
                        self.assertTrue(st_dirty["sticky_overflow_patch"])
                        self.assertGreaterEqual(st_dirty["peak_demand_patch"], n_contacts)
                        if det_mode == wp.DeterministicMode.RUN_TO_RUN:
                            np.testing.assert_array_equal(
                                vmm_dirty._immediate_colors.units.numpy(), vmm_clean._immediate_colors.units.numpy()
                            )
                            self.assertTrue(np.all(np.isfinite(sd1.body_q.numpy())))
                            self.assertTrue(np.all(np.isfinite(sd1.body_qd.numpy())))
                            np.testing.assert_array_equal(
                                sd1.body_q.numpy().view(np.uint32), sc1.body_q.numpy().view(np.uint32)
                            )
                            np.testing.assert_array_equal(
                                sd1.body_qd.numpy().view(np.uint32), sc1.body_qd.numpy().view(np.uint32)
                            )
                        else:
                            self.assertTrue(np.all(np.isfinite(sd1.body_q.numpy())))
                            self.assertTrue(np.all(np.isfinite(sd1.body_qd.numpy())))

                        # sticky_overflow_patch must persist across grow_virtual_memory AND a non-overflowing step
                        # until explicitly cleared by acknowledge_virtual_memory_overflow().
                        self.assertTrue(vmm_dirty.grow_virtual_memory())
                        self.assertGreaterEqual(vmm_dirty.virtual_memory_stats()["patch_active_capacity"], n_contacts)
                        self.assertTrue(vmm_dirty.virtual_memory_stats()["sticky_overflow_patch"])
                        vmm_dirty.step(sd1, sd0, ctrl, contacts, 1.0 / 240.0)
                        wp.synchronize()
                        self.assertTrue(vmm_dirty.virtual_memory_stats()["sticky_overflow_patch"])
                        self.assertTrue(vmm_dirty.acknowledge_virtual_memory_overflow())
                        self.assertFalse(vmm_dirty.virtual_memory_stats()["sticky_overflow_patch"])

                        # Ordered recovery after full reset from initial state matches dense bitwise.
                        if det_mode == wp.DeterministicMode.RUN_TO_RUN:
                            dense = SolverSteel(model, **common)
                            s_r0, s_r1 = model.state(), model.state()
                            s_v0, s_v1 = model.state(), model.state()
                            newton.eval_fk(model, s_r0.joint_q, s_r0.joint_qd, s_r0)
                            newton.eval_fk(model, s_v0.joint_q, s_v0.joint_qd, s_v0)
                            vmm_dirty.reset(s_v0)
                            pipe.collide(s_r0, contacts)
                            dense.step(s_r0, s_r1, ctrl, contacts, 1.0 / 240.0)
                            vmm_dirty.step(s_v0, s_v1, ctrl, contacts, 1.0 / 240.0)
                            wp.synchronize()
                            np.testing.assert_array_equal(
                                s_v1.body_q.numpy().view(np.uint32), s_r1.body_q.numpy().view(np.uint32)
                            )
                            np.testing.assert_array_equal(
                                s_v1.body_qd.numpy().view(np.uint32), s_r1.body_qd.numpy().view(np.uint32)
                            )
                    finally:
                        vmm_clean.close()
                        vmm_dirty.close()

    def test_vmm_device_torsion_dense_and_grouped_jy(self):
        """Device contact torsion enables dense+grouped J/Y VMM on serial routes (shared & global links, spin & sliding rescale)."""
        from newton._src.solvers.steel.kernels import PGS_CONSTRAINT_TYPE_TORSION  # noqa: PLC0415

        def _add_articulated_foot(builder, x0: float, y0: float, cfg, *, radius: float = 0.05):
            # 4-DOF articulated foot (px, py, pz, rz) routes contacts to the dense family (not MF) with active spin + sliding.
            l0 = builder.add_link(xform=wp.transform((x0, y0, 0.049), wp.quat_identity()))
            l1 = builder.add_link(xform=wp.transform((x0, y0, 0.049), wp.quat_identity()))
            l2 = builder.add_link(xform=wp.transform((x0, y0, 0.049), wp.quat_identity()))
            l3 = builder.add_link(xform=wp.transform((x0, y0, 0.049), wp.quat_identity()))
            builder.add_shape_box(
                l3,
                hx=0.06,
                hy=0.06,
                hz=0.05,
                cfg=cfg,
                custom_attributes={"steel:min_torsional_patch_radius": radius},
            )
            j0 = builder.add_joint_prismatic(
                -1, l0, parent_xform=wp.transform((x0, y0, 0.049), wp.quat_identity()), axis=(1.0, 0.0, 0.0)
            )
            j1 = builder.add_joint_prismatic(l0, l1, axis=(0.0, 1.0, 0.0))
            j2 = builder.add_joint_prismatic(l1, l2, axis=(0.0, 0.0, 1.0))
            j3 = builder.add_joint_revolute(l2, l3, axis=(0.0, 0.0, 1.0))
            builder.add_articulation([j0, j1, j2, j3])

        def _build_torsion_model(worlds: int, *, radius: float = 0.05):
            tmpl = newton.ModelBuilder()
            SolverSteel.register_custom_attributes(tmpl)
            cfg = newton.ModelBuilder.ShapeConfig(mu=0.6)
            for dx in (0.0, 0.35, 0.70):
                _add_articulated_foot(tmpl, dx, 0.0, cfg, radius=radius)
            tmpl.add_ground_plane(cfg=cfg)
            b = newton.ModelBuilder()
            SolverSteel.register_custom_attributes(b)
            b.replicate(tmpl, copy_count=worlds, spacing=(2.0, 2.0, 0.0))
            m = b.finalize(device=self.device)
            m.shape_material_friction_mode.fill_(int(newton.ShapeFrictionMode.SLIDING_TORSIONAL))
            return m

        def _set_distinguishable_qd(state, worlds: int) -> None:
            # 3 articulated feet * 4 DOFs = 12 DOFs/world; vary signs & magnitudes across worlds.
            qd = state.joint_qd.numpy().reshape(worlds, 3, 4)
            w_idx = np.arange(worlds, dtype=np.float32)[:, None]
            sign_x = np.where((np.arange(worlds) % 2) == 0, 1.0, -1.0).astype(np.float32)[:, None]
            sign_y = np.where((np.arange(worlds) % 3) == 0, 1.0, -1.0).astype(np.float32)[:, None]
            scale = 1.0 + 0.05 * (w_idx % 5)
            qd[:, :, 0] = 3.0 * sign_x * scale
            qd[:, :, 1] = 2.0 * sign_y * scale
            qd[:, :, 2] = -0.5
            qd[:, :, 3] = 8.0 * sign_x * scale
            state.joint_qd.assign(qd.reshape(-1))

        # Exercise BOTH shared torsion links (max_rows=512) and global torsion links (max_rows=6144).
        seen_link_modes: set[bool] = set()
        for max_rows, worlds, anchor_beta in ((512, 256, 0.2), (6144, 64, 0.2)):
            model = _build_torsion_model(worlds)
            pipe = newton.CollisionPipeline(model, include_static_kinematic_pairs=False)
            contacts = pipe.contacts()
            common = {
                "articulation_constraint_max": max_rows,
                "free_body_constraint_max": 128,
                "contact_torsion_device": True,
                "friction_anchor_beta": anchor_beta,
                "iterations": 8,
                "velocity_iterations": 0,
                "deterministic": wp.DeterministicMode.RUN_TO_RUN,
                "warn_constraint_overflow": False,
            }
            ref = SolverSteel(model, **common, virtual_memory_buffers=False)
            with self.assertWarnsRegex(NewtonWarning, "matrix-free VMM buffers falling back"):
                vmm = _make_vmm_solver(
                    model,
                    **common,
                    virtual_memory_buffers=True,
                    virtual_memory_initial_rows=32,
                    virtual_memory_min_worlds=0,
                )
            try:
                seen_link_modes.add(bool(vmm._mfgs_torsion_links))
                self.assertEqual(vmm._mfgs_torsion_link_rows is None, bool(vmm._mfgs_torsion_links))
                st = vmm.virtual_memory_stats()
                self.assertTrue(st["dense_vmm_enabled"])
                self.assertLess(st["mapped_dense_rows"], max_rows)
                self.assertGreater(len(st["dense_j_group_sizes"]), 0)
                self.assertEqual(st["dense_y_group_sizes"], st["dense_j_group_sizes"])

                s_r0, s_r1, ctrl = model.state(), model.state(), model.control()
                s_v0, s_v1 = model.state(), model.state()
                _set_distinguishable_qd(s_r0, worlds)
                _set_distinguishable_qd(s_v0, worlds)
                newton.eval_fk(model, s_r0.joint_q, s_r0.joint_qd, s_r0)
                newton.eval_fk(model, s_v0.joint_q, s_v0.joint_qd, s_v0)

                for _ in range(3):
                    pipe.collide(s_r0, contacts)
                    ref.step(s_r0, s_r1, ctrl, contacts, 1.0 / 240.0)
                    vmm.step(s_v0, s_v1, ctrl, contacts, 1.0 / 240.0)
                    s_r0, s_r1 = s_r1, s_r0
                    s_v0, s_v1 = s_v1, s_v0
                wp.synchronize()
                self.assertLess(vmm._vmm_mapped_dense_rows, max_rows)

                # Mask spin checks by live per-world counts and confirm finite state + bit-for-bit parity.
                cnt = vmm._constraint_count.numpy()
                rt = vmm._row_type.numpy()
                imp = vmm._impulses.numpy()
                live_spin_max = 0.0
                live_spin_count = 0
                for w in range(worlds):
                    n_w = int(cnt[w])
                    sm = rt[w, :n_w] == int(PGS_CONSTRAINT_TYPE_TORSION)
                    if np.any(sm):
                        live_spin_count += int(np.sum(sm))
                        live_spin_max = max(live_spin_max, float(np.max(np.abs(imp[w, :n_w][sm]))))
                self.assertGreater(live_spin_count, 0, "Expected live active torsion spin rows")
                self.assertGreater(live_spin_max, 0.0, "Expected nonzero live torsion spin impulses")
                self.assertTrue(np.all(np.isfinite(s_v0.body_q.numpy())))
                self.assertTrue(np.all(np.isfinite(s_v0.body_qd.numpy())))
                np.testing.assert_array_equal(cnt, ref._constraint_count.numpy())
                np.testing.assert_array_equal(imp, ref._impulses.numpy())
                np.testing.assert_array_equal(s_v0.body_q.numpy(), s_r0.body_q.numpy())
                np.testing.assert_array_equal(s_v0.body_qd.numpy(), s_r0.body_qd.numpy())

                # Controlled tangent-rescale sweep: lower spin-row mu to 0.05 right after DeviceTorsion.prepare
                # so sliding_used (~0.6 * normal_load) strictly exceeds normal_budget (0.05 * normal_load),
                # forcing nonzero delta1/delta2 and Y_world[(n+1)/(n+2) * jy_row_stride] velocity updates.
                s_init = model.state()
                _set_distinguishable_qd(s_init, worlds)
                newton.eval_fk(model, s_init.joint_q, s_init.joint_qd, s_init)
                pipe.collide(s_init, contacts)

                s_unclamped = model.state()
                vmm.reset(s_init)
                vmm.step(s_init, s_unclamped, ctrl, contacts, 1.0 / 240.0)
                wp.synchronize()
                unclamped_qd = s_unclamped.body_qd.numpy().copy()

                def _run_clamped_spin_mu(
                    solver_obj, out_state, *, n_w=worlds, st0=s_init, c_ctrl=ctrl, c_contacts=contacts
                ):
                    orig_prepare = solver_obj._device_torsion.prepare

                    def _wrapped_prepare(st_in, aug_in, c_in):
                        orig_prepare(st_in, aug_in, c_in)
                        wp.synchronize()
                        c_np = solver_obj._constraint_count.numpy()
                        rt_np = solver_obj._row_type.numpy()
                        mu_np = solver_obj._row_mu.numpy()
                        for w_i in range(n_w):
                            n_i = int(c_np[w_i])
                            sm_i = rt_np[w_i, :n_i] == int(PGS_CONSTRAINT_TYPE_TORSION)
                            mu_np[w_i, :n_i][sm_i] = 0.05
                        solver_obj._row_mu.assign(mu_np)

                    solver_obj._device_torsion.prepare = _wrapped_prepare
                    try:
                        solver_obj.reset(st0)
                        solver_obj.step(st0, out_state, c_ctrl, c_contacts, 1.0 / 240.0)
                        wp.synchronize()
                    finally:
                        solver_obj._device_torsion.prepare = orig_prepare

                s_r_clamped, s_v_clamped = model.state(), model.state()
                _run_clamped_spin_mu(ref, s_r_clamped)
                _run_clamped_spin_mu(vmm, s_v_clamped)

                # Confirm tangent impulses were actually rescaled down to <= 0.05 * normal_load and changed body_qd.
                c_cl = vmm._constraint_count.numpy()
                rt_cl = vmm._row_type.numpy()
                par_cl = vmm._row_parent.numpy()
                imp_cl = vmm._impulses.numpy()
                n0 = int(c_cl[0])
                normal_sum = 0.0
                sliding_sum = 0.0
                for r_i in range(n0):
                    if rt_cl[0, r_i] == PGS_CONSTRAINT_TYPE_CONTACT:
                        normal_sum += max(float(imp_cl[0, r_i]), 0.0)
                        if (
                            r_i + 2 < n0
                            and rt_cl[0, r_i + 1] == PGS_CONSTRAINT_TYPE_FRICTION
                            and par_cl[0, r_i + 1] == r_i
                            and rt_cl[0, r_i + 2] == PGS_CONSTRAINT_TYPE_FRICTION
                            and par_cl[0, r_i + 2] == r_i
                        ):
                            sliding_sum += float(np.hypot(imp_cl[0, r_i + 1], imp_cl[0, r_i + 2]))
                self.assertGreater(normal_sum, 0.0)
                self.assertGreater(sliding_sum, 0.0)
                self.assertLessEqual(sliding_sum, 0.05 * normal_sum + 1e-4)
                qd_diff = float(np.max(np.abs(s_v_clamped.body_qd.numpy() - unclamped_qd)))
                self.assertGreater(qd_diff, 1e-3, "Expected nonzero velocity response from tangent rescale")
                np.testing.assert_array_equal(imp_cl, ref._impulses.numpy())
                np.testing.assert_array_equal(s_v_clamped.body_q.numpy(), s_r_clamped.body_q.numpy())
                np.testing.assert_array_equal(s_v_clamped.body_qd.numpy(), s_r_clamped.body_qd.numpy())

                # contacts=None early return stays clean without stale workspace reads.
                vmm.step(s_v0, s_v1, ctrl, None, 1.0 / 240.0)
                ref.step(s_r0, s_r1, ctrl, None, 1.0 / 240.0)
                wp.synchronize()
                np.testing.assert_array_equal(s_v1.body_q.numpy(), s_r1.body_q.numpy())
            finally:
                vmm.close()

        self.assertEqual(
            seen_link_modes, {True, False}, f"Expected both shared & global torsion links, got {seen_link_modes}"
        )

        # Host torsion (contact_torsion_device=False) stays excluded from dense VMM.
        m_host = _build_torsion_model(256)
        with self.assertWarnsRegex(NewtonWarning, "matrix-free VMM buffers falling back"):
            s_host = _make_vmm_solver(
                m_host,
                articulation_constraint_max=512,
                free_body_constraint_max=128,
                contact_torsion_device=False,
                virtual_memory_buffers=True,
                virtual_memory_initial_rows=32,
                virtual_memory_min_worlds=0,
            )
        try:
            self.assertFalse(s_host.virtual_memory_stats()["dense_vmm_enabled"])
        finally:
            s_host.close()

    def test_vmm_device_torsion_eager_retry_acyclic_and_global_overflow(self):
        """Torsion-only eager retry runs 1 group + 2 emit passes with acyclic chains, and responding-global hard overflow sets slots 0 & world_count only."""
        from newton._src.solvers.steel import contact_torsion_device as ctd  # noqa: PLC0415

        def _add_foot(builder, x0: float, y0: float, cfg, *, sphere: bool = False, z0: float = 0.049):
            l0 = builder.add_link(xform=wp.transform((x0, y0, z0), wp.quat_identity()))
            l1 = builder.add_link(xform=wp.transform((x0, y0, z0), wp.quat_identity()))
            l2 = builder.add_link(xform=wp.transform((x0, y0, z0), wp.quat_identity()))
            l3 = builder.add_link(xform=wp.transform((x0, y0, z0), wp.quat_identity()))
            if sphere:
                builder.add_shape_sphere(
                    l3,
                    radius=0.05,
                    cfg=cfg,
                    custom_attributes={"steel:min_torsional_patch_radius": 0.04},
                )
            else:
                builder.add_shape_box(
                    l3,
                    hx=0.05,
                    hy=0.05,
                    hz=0.05,
                    cfg=cfg,
                    custom_attributes={"steel:min_torsional_patch_radius": 0.04},
                )
            j0 = builder.add_joint_prismatic(
                -1, l0, parent_xform=wp.transform((x0, y0, z0), wp.quat_identity()), axis=(1.0, 0.0, 0.0)
            )
            j1 = builder.add_joint_prismatic(l0, l1, axis=(0.0, 1.0, 0.0))
            j2 = builder.add_joint_prismatic(l1, l2, axis=(0.0, 0.0, 1.0))
            j3 = builder.add_joint_revolute(l2, l3, axis=(0.0, 0.0, 1.0))
            builder.add_articulation([j0, j1, j2, j3])

        # Part A: Torsion-only eager retry (base <= 32 < base + spin) for both non-patch (0.0) and segmented patch (0.2).
        for anchor_beta in (0.0, 0.2):
            b = newton.ModelBuilder()
            SolverSteel.register_custom_attributes(b)
            cfg = newton.ModelBuilder.ShapeConfig(mu=0.5)
            # 256 worlds (>= 4 MiB dense VMM threshold).
            # World 0: anchor_beta=0.0 -> 1 box + 3 spheres (30 base <= 32, + 4 spin = 34 > 32);
            #          anchor_beta=0.2 -> 1 box + 4 spheres (32 base <= 32, + 5 spin = 37 > 32).
            # Worlds 1..255: 1 box foot -> multi-member chain that must match ref exactly after retry.
            for w_idx in range(256):
                b.begin_world()
                if w_idx == 0:
                    _add_foot(b, 0.0, 0.0, cfg, sphere=False)
                    n_spheres = 4 if anchor_beta > 0.0 else 3
                    for k in range(n_spheres):
                        _add_foot(b, 0.25 * (k + 1), 0.0, cfg, sphere=True)
                else:
                    _add_foot(b, 0.0, 0.0, cfg, sphere=False)
                b.add_ground_plane(cfg=cfg)
                b.end_world()
            model = b.finalize(device=self.device)
            model.shape_material_friction_mode.fill_(int(newton.ShapeFrictionMode.SLIDING_TORSIONAL))
            pipe = newton.CollisionPipeline(model, include_static_kinematic_pairs=False)
            contacts = pipe.contacts()
            common = {
                "articulation_constraint_max": 512,
                "free_body_constraint_max": 64,
                "contact_torsion_device": True,
                "friction_anchor_beta": anchor_beta,
                "iterations": 4,
                "velocity_iterations": 0,
                "deterministic": wp.DeterministicMode.RUN_TO_RUN,
                "warn_constraint_overflow": True,
            }
            ref = SolverSteel(model, **common, virtual_memory_buffers=False)
            with self.assertWarnsRegex(NewtonWarning, "matrix-free VMM buffers falling back"):
                vmm = _make_vmm_solver(
                    model,
                    **common,
                    virtual_memory_buffers=True,
                    virtual_memory_initial_rows=32,
                    virtual_memory_min_worlds=0,
                )
            try:
                self.assertTrue(vmm.virtual_memory_stats()["dense_vmm_enabled"])
                self.assertEqual(vmm._vmm_mapped_dense_rows, 32)
                s_r0, s_r1, ctrl = model.state(), model.state(), model.control()
                s_v0, s_v1 = model.state(), model.state()
                newton.eval_fk(model, s_r0.joint_q, s_r0.joint_qd, s_r0)
                newton.eval_fk(model, s_v0.joint_q, s_v0.joint_qd, s_v0)
                pipe.collide(s_r0, contacts)
                ref.step(s_r0, s_r1, ctrl, contacts, 1.0 / 240.0)

                # Observe exact entry state & launch counts inside DeviceTorsion.prepare().
                obs: dict[str, int] = {"group_launches": 0, "emit_grouped": 0, "emit_patches": 0}
                orig_prepare = vmm._device_torsion.prepare
                orig_launch = ctd.wp.launch

                def _counting_launch(kernel, *args, _obs=obs, _orig=orig_launch, **kwargs):
                    if kernel is ctd._group_world:
                        _obs["group_launches"] += 1
                    elif kernel is ctd._emit_grouped_world:
                        _obs["emit_grouped"] += 1
                    elif kernel is ctd._emit_patches:
                        _obs["emit_patches"] += 1
                    return _orig(kernel, *args, **kwargs)

                def _wrapped_prepare(
                    st_in, aug_in, c_in, _obs=obs, _vmm=vmm, _orig_p=orig_prepare, _orig_l=orig_launch
                ):
                    wp.synchronize()
                    _obs["mapped_at_entry"] = int(_vmm._vmm_mapped_dense_rows)
                    _obs["base_w0"] = int(_vmm._constraint_count.numpy()[0])
                    ctd.wp.launch = _counting_launch
                    try:
                        return _orig_p(st_in, aug_in, c_in)
                    finally:
                        ctd.wp.launch = _orig_l

                vmm._device_torsion.prepare = _wrapped_prepare
                try:
                    vmm.step(s_v0, s_v1, ctrl, contacts, 1.0 / 240.0)
                finally:
                    vmm._device_torsion.prepare = orig_prepare
                wp.synchronize()

                ref_w0 = int(ref._constraint_count.numpy()[0])
                self.assertEqual(obs["mapped_at_entry"], 32, "Base rows must not trigger growth before torsion")
                self.assertLessEqual(obs["base_w0"], 32, "Base row count must fit within initial mapped rows")
                self.assertGreater(ref_w0, 32, "Requested torsion spin rows must cross initial mapped rows")
                if anchor_beta > 0.0:
                    self.assertEqual(obs["emit_patches"], 2, "Expected two _emit_patches launches (initial + retry)")
                    self.assertEqual(obs["emit_grouped"], 0)
                else:
                    self.assertEqual(obs["emit_grouped"], 2, "Expected two _emit_grouped_world launches")
                    self.assertEqual(obs["emit_patches"], 0)
                    self.assertEqual(obs["group_launches"], 1, "Expected exactly one _group_world pass across retry")
                self.assertGreater(vmm._vmm_mapped_dense_rows, 32)
                self.assertFalse(bool(np.any(vmm.constraint_overflow.numpy())))
                # The emission before growth records its causes apart, so a retry that fits leaves none.
                self.assertFalse(bool(np.any(vmm._overflow_causes.numpy())))
                self.assertFalse(vmm.virtual_memory_stats()["sticky_overflow_dense"])
                self.assertFalse(bool(np.any(vmm._row_overflow_warning_emitted.numpy())))

                # Verify real multi-member chain (length >= 2) in World 1 matches ref exactly (lead, group, next_member, normal).
                w_vmm = vmm._device_torsion.work
                w_ref = ref._device_torsion.work
                n_c = int(contacts.rigid_contact_count.numpy()[0])
                w1_idx = np.flatnonzero(w_ref.world.numpy()[:n_c] == 1)
                self.assertGreaterEqual(len(w1_idx), 4, "Expected multi-member 4-corner chain in World 1")
                np.testing.assert_array_equal(w_vmm.lead.numpy()[w1_idx], w_ref.lead.numpy()[w1_idx])
                np.testing.assert_array_equal(w_vmm.group.numpy()[w1_idx], w_ref.group.numpy()[w1_idx])
                np.testing.assert_array_equal(w_vmm.next_member.numpy()[w1_idx], w_ref.next_member.numpy()[w1_idx])
                np.testing.assert_array_equal(w_vmm.normal.numpy()[w1_idx], w_ref.normal.numpy()[w1_idx])
                nm = w_vmm.next_member.numpy()
                grp = w_vmm.group.numpy()
                max_chain_len = 0
                for c_idx in w1_idx:
                    rep = int(c_idx)
                    if grp[rep] == rep:
                        cur = rep
                        visited = set()
                        while cur >= 0:
                            self.assertNotIn(cur, visited, f"Cyclic next_member chain at contact {rep}")
                            self.assertEqual(int(grp[cur]), rep, "Chain member must point to group representative")
                            visited.add(cur)
                            cur = int(nm[cur])
                        max_chain_len = max(max_chain_len, len(visited))
                self.assertGreaterEqual(max_chain_len, 2, "Expected at least one multi-member chain in World 1")

                np.testing.assert_array_equal(vmm._constraint_count.numpy(), ref._constraint_count.numpy())
                np.testing.assert_array_equal(vmm._impulses.numpy(), ref._impulses.numpy())
                np.testing.assert_array_equal(s_v1.body_q.numpy(), s_r1.body_q.numpy())
                np.testing.assert_array_equal(s_v1.body_qd.numpy(), s_r1.body_qd.numpy())
            finally:
                vmm.close()

        # Part B: Real DeviceTorsion.prepare() with responding global body (shares_global=True) and
        # base (32) <= mapped (32) < hard_max (33) < requested (37), exercising scratch emission + full-length
        # _or_overflow (dim = world_count + 1) with and without an independent World 1 base flag.
        b_glob = newton.ModelBuilder()
        SolverSteel.register_custom_attributes(b_glob)
        cfg = newton.ModelBuilder.ShapeConfig(mu=0.5)
        _add_foot(b_glob, 0.0, 0.0, cfg, sphere=False)
        b_glob.add_ground_plane(cfg=cfg)
        for w_idx in range(2048):
            b_glob.begin_world()
            if w_idx == 0:
                for k in range(4):
                    _add_foot(b_glob, 0.25 * (k + 1), 0.0, cfg, sphere=True)
            b_glob.end_world()
        m_glob = b_glob.finalize(device=self.device)
        m_glob.shape_material_friction_mode.fill_(int(newton.ShapeFrictionMode.SLIDING_TORSIONAL))
        pipe_g = newton.CollisionPipeline(m_glob, include_static_kinematic_pairs=False)
        contacts_g = pipe_g.contacts()
        s_g0 = m_glob.state()
        newton.eval_fk(m_glob, s_g0.joint_q, s_g0.joint_qd, s_g0)
        pipe_g.collide(s_g0, contacts_g)
        ctrl_g = m_glob.control()

        for inject_w1 in (False, True):
            with self.assertWarnsRegex(NewtonWarning, "matrix-free VMM buffers falling back"):
                s_glob = _make_vmm_solver(
                    m_glob,
                    articulation_constraint_max=33,
                    free_body_constraint_max=64,
                    contact_torsion_device=True,
                    friction_anchor_beta=0.2,
                    iterations=2,
                    velocity_iterations=0,
                    virtual_memory_buffers=True,
                    virtual_memory_initial_rows=32,
                    virtual_memory_min_worlds=0,
                    warn_constraint_overflow=False,
                )
            try:
                self.assertTrue(s_glob.virtual_memory_stats()["dense_vmm_enabled"])
                self.assertTrue(s_glob._has_responding_global, "Model must have a responding global body")
                self.assertEqual(s_glob._vmm_mapped_dense_rows, 32)
                self.assertEqual(s_glob.constraint_overflow.shape[0], m_glob.world_count + 1)
                self.assertEqual(s_glob._device_torsion._vmm_torsion_overflow.shape[0], m_glob.world_count + 1)

                obs_g: dict[str, object] = {
                    "emit_launches": 0,
                    "or_launches": 0,
                    "or_dim": 0,
                    "scratch_before_or": None,
                }
                orig_prep = s_glob._device_torsion.prepare
                orig_l = ctd.wp.launch

                def _g_launch(kernel, *args, _o=obs_g, _ol=orig_l, _sg=s_glob, **kwargs):
                    if kernel in (ctd._emit_patches, ctd._emit_grouped_world):
                        _o["emit_launches"] = int(_o["emit_launches"]) + 1
                    elif kernel is ctd._or_overflow:
                        wp.synchronize()
                        _o["or_launches"] = int(_o["or_launches"]) + 1
                        _o["or_dim"] = int(kwargs.get("dim", args[0] if args else 0))
                        _o["scratch_before_or"] = _sg._device_torsion._vmm_torsion_overflow.numpy().copy()
                    return _ol(kernel, *args, **kwargs)

                def _g_prep(st_in, aug_in, c_in, _o=obs_g, _sg=s_glob, _op=orig_prep, _ol=orig_l, _inj=inject_w1):
                    wp.synchronize()
                    _o["mapped_at_entry"] = int(_sg._vmm_mapped_dense_rows)
                    _o["base_w0"] = int(_sg._constraint_count.numpy()[0])
                    _o["base_ovf_clean"] = not bool(np.any(_sg.constraint_overflow.numpy()))
                    if _inj:
                        ov = _sg.constraint_overflow.numpy()
                        ov[1] = True
                        _sg.constraint_overflow.assign(ov)
                    ctd.wp.launch = _g_launch
                    try:
                        return _op(st_in, aug_in, c_in)
                    finally:
                        ctd.wp.launch = _ol

                s_g1 = m_glob.state()
                s_glob._device_torsion.prepare = _g_prep
                try:
                    s_glob.step(s_g0, s_g1, ctrl_g, contacts_g, 1.0 / 240.0)
                finally:
                    s_glob._device_torsion.prepare = orig_prep
                wp.synchronize()

                self.assertEqual(obs_g["mapped_at_entry"], 32)
                self.assertLessEqual(int(obs_g["base_w0"]), 32)
                self.assertTrue(bool(obs_g["base_ovf_clean"]))
                self.assertEqual(obs_g["emit_launches"], 2)
                self.assertEqual(obs_g["or_launches"], 1)
                self.assertEqual(obs_g["or_dim"], m_glob.world_count + 1)
                self.assertEqual(s_glob._vmm_mapped_dense_rows, 33)
                self.assertFalse(s_glob.virtual_memory_stats()["sticky_overflow_dense"])

                scratch_nz = np.flatnonzero(obs_g["scratch_before_or"]).tolist()
                self.assertEqual(scratch_nz, [0, m_glob.world_count])

                ovf = s_glob.constraint_overflow.numpy()
                expected_nz = [0, 1, m_glob.world_count] if inject_w1 else [0, m_glob.world_count]
                self.assertEqual(np.flatnonzero(ovf).tolist(), expected_nz)
                self.assertFalse(bool(ovf[m_glob.world_count - 1]))
                # Fully mapped after growth, the loss is past articulation_constraint_max only.
                causes = s_glob._overflow_causes.numpy()
                self.assertEqual(
                    np.flatnonzero(causes[:, int(_OVERFLOW_CAUSE_DENSE)]).tolist(), [0, m_glob.world_count]
                )
                self.assertFalse(bool(np.any(causes[:, int(_OVERFLOW_CAUSE_VMM_DENSE)])))
            finally:
                s_glob.close()

    def test_vmm_device_torsion_captured_overflow_latch_and_recovery(self):
        """Captured auto partial-mapping torsion overflow latches, unlinks rejected groups, recovers via grow+ack+recapture to dense parity, and interacts cleanly with VMM Contacts."""
        from newton._src.solvers.steel.contact_torsion_device import _record_vmm_torsion_demand  # noqa: PLC0415
        from newton._src.solvers.steel.kernels import PGS_CONSTRAINT_TYPE_TORSION  # noqa: PLC0415

        def _add_foot(builder, x0: float, y0: float, cfg, *, sphere: bool = False):
            l0 = builder.add_link(xform=wp.transform((x0, y0, 0.049), wp.quat_identity()))
            l1 = builder.add_link(xform=wp.transform((x0, y0, 0.049), wp.quat_identity()))
            l2 = builder.add_link(xform=wp.transform((x0, y0, 0.049), wp.quat_identity()))
            l3 = builder.add_link(xform=wp.transform((x0, y0, 0.049), wp.quat_identity()))
            if sphere:
                builder.add_shape_sphere(
                    l3,
                    radius=0.05,
                    cfg=cfg,
                    custom_attributes={"steel:min_torsional_patch_radius": 0.04},
                )
            else:
                builder.add_shape_box(
                    l3,
                    hx=0.05,
                    hy=0.05,
                    hz=0.05,
                    cfg=cfg,
                    custom_attributes={"steel:min_torsional_patch_radius": 0.04},
                )
            j0 = builder.add_joint_prismatic(
                -1, l0, parent_xform=wp.transform((x0, y0, 0.049), wp.quat_identity()), axis=(1.0, 0.0, 0.0)
            )
            j1 = builder.add_joint_prismatic(l0, l1, axis=(0.0, 1.0, 0.0))
            j2 = builder.add_joint_prismatic(l1, l2, axis=(0.0, 0.0, 1.0))
            j3 = builder.add_joint_revolute(l2, l3, axis=(0.0, 0.0, 1.0))
            builder.add_articulation([j0, j1, j2, j3])

        # 2048 worlds: World 0 has 2 boxes (28 base) + 1 sphere (3 base) = 31 base <= 32 mapped, + 3 spin = 34 > 32 (< 128 hard cap).
        # Worlds 1..2047 have 1 box foot (14 base + 1 spin = 15 <= 32).
        b = newton.ModelBuilder()
        SolverSteel.register_custom_attributes(b)
        cfg = newton.ModelBuilder.ShapeConfig(mu=0.5)
        for w_idx in range(2048):
            b.begin_world()
            if w_idx == 0:
                _add_foot(b, 0.0, 0.0, cfg, sphere=False)
                _add_foot(b, 0.25, 0.0, cfg, sphere=False)
                _add_foot(b, 0.50, 0.0, cfg, sphere=True)
            else:
                _add_foot(b, 0.0, 0.0, cfg, sphere=False)
            b.add_ground_plane(cfg=cfg)
            b.end_world()
        model = b.finalize(device=self.device)
        model.shape_material_friction_mode.fill_(int(newton.ShapeFrictionMode.SLIDING_TORSIONAL))

        pipe = newton.CollisionPipeline(model, include_static_kinematic_pairs=False)
        contacts = pipe.contacts()
        s_init = model.state()
        newton.eval_fk(model, s_init.joint_q, s_init.joint_qd, s_init)
        pipe.collide(s_init, contacts)
        ctrl = model.control()

        # Part 1: Real partially-mapped auto capture -> replay overflow -> grow -> acknowledge -> recapture -> dense parity.
        common = {
            "articulation_constraint_max": 128,
            "free_body_constraint_max": 64,
            "contact_torsion_device": True,
            "friction_anchor_beta": 0.2,
            "iterations": 4,
            "velocity_iterations": 0,
            "deterministic": wp.DeterministicMode.RUN_TO_RUN,
            "warn_constraint_overflow": False,
        }
        ref = SolverSteel(model, **common, virtual_memory_buffers=False)
        s_ref_out = model.state()
        ref.step(s_init, s_ref_out, ctrl, contacts, 1.0 / 240.0)
        wp.synchronize()
        ref_cnt0 = int(ref._constraint_count.numpy()[0])
        self.assertGreater(ref_cnt0, 32, "World 0 must exceed initial mapped 32 rows due to spin rows")

        with self.assertWarnsRegex(NewtonWarning, "matrix-free VMM buffers falling back"):
            vmm = _make_vmm_solver(
                model,
                **common,
                virtual_memory_buffers=True,
                virtual_memory_growth="auto",
                virtual_memory_initial_rows=32,
                virtual_memory_min_worlds=0,
            )
        try:
            self.assertTrue(vmm.virtual_memory_stats()["dense_vmm_enabled"])
            self.assertEqual(vmm._vmm_mapped_dense_rows, 32)
            gen0 = vmm.vmm_mapping_generation

            s_v_in, s_v_out = model.state(), model.state()
            s_v_in.assign(s_init)
            with wp.ScopedCapture(device=self.device) as cap1:
                vmm.step(s_v_in, s_v_out, ctrl, contacts, 1.0 / 240.0)
            wp.capture_launch(cap1.graph)
            wp.synchronize()

            # Partially-mapped captured replay latches sticky demand + overflow, sets World 0 overflow only, and unlinks rejected spin rows.
            st_ovf = vmm.virtual_memory_stats()
            self.assertTrue(st_ovf["sticky_overflow_dense"])
            self.assertGreaterEqual(st_ovf["sticky_demand_dense"], ref_cnt0)
            ovf_arr = vmm.constraint_overflow.numpy()
            self.assertTrue(bool(ovf_arr[0]))
            self.assertFalse(bool(ovf_arr[1]))
            # Rows dropped below articulation_constraint_max name the mapped limit.
            causes = vmm._overflow_causes.numpy()
            self.assertEqual(np.flatnonzero(causes[:, int(_OVERFLOW_CAUSE_VMM_DENSE)]).tolist(), [0])
            self.assertFalse(bool(np.any(causes[:, int(_OVERFLOW_CAUSE_DENSE)])))
            with self.assertRaisesRegex(RuntimeError, r"For the flagged worlds: outside capture .* grow dense virtual"):
                vmm.check_constraint_capacity()
            cnt_ovf0 = int(vmm._constraint_count.numpy()[0])
            self.assertLessEqual(cnt_ovf0, 32)
            rt_ovf0 = vmm._row_type.numpy()[0, :cnt_ovf0]
            ref_rt0 = ref._row_type.numpy()[0, :ref_cnt0]
            ovf_spin = int(np.sum(rt_ovf0 == int(PGS_CONSTRAINT_TYPE_TORSION)))
            ref_spin = int(np.sum(ref_rt0 == int(PGS_CONSTRAINT_TYPE_TORSION)))
            self.assertLess(ovf_spin, ref_spin, "Overflowing spin group must be rejected and unlinked")
            # Confirm rejected World-0 representative has spin_row == -1 and no published link points to a rejected row.
            w_ovf = vmm._device_torsion.work
            n_c_ovf = int(contacts.rigid_contact_count.numpy()[0])
            w0_c = np.flatnonzero(w_ovf.world.numpy()[:n_c_ovf] == 0)
            grp_ovf = w_ovf.group.numpy()
            spin_ovf = w_ovf.spin_row.numpy()
            w0_reps = [int(i) for i in w0_c if int(grp_ovf[i]) == int(i)]
            rejected_reps = [r for r in w0_reps if int(spin_ovf[r]) == -1]
            self.assertGreater(
                len(rejected_reps), 0, "Expected at least one rejected World-0 representative with spin_row=-1"
            )
            tg_ovf = vmm._contact_torsion_group.numpy()[0, :cnt_ovf0]
            self.assertTrue(np.all(tg_ovf < cnt_ovf0), "No live row may link to a rejected spin row")
            slot_ovf = w_ovf.slot.numpy()
            nm_ovf = w_ovf.next_member.numpy()
            for r_rep in rejected_reps:
                cur_m = int(r_rep)
                while cur_m >= 0:
                    m_slot = int(slot_ovf[cur_m])
                    if 0 <= m_slot < cnt_ovf0:
                        self.assertEqual(int(tg_ovf[m_slot]), -1, "Rejected member must carry unlinked sentinel -1")
                    cur_m = int(nm_ovf[cur_m])

            # Survives reset() and reset_virtual_memory_peaks().
            vmm.reset(s_init)
            vmm.reset_virtual_memory_peaks()
            self.assertTrue(vmm.virtual_memory_stats()["sticky_overflow_dense"])
            self.assertGreaterEqual(vmm.virtual_memory_stats()["sticky_demand_dense"], ref_cnt0)

            # Grow maps >= ref_cnt0 (still < 128, keeping unmapped tail pages), bumps generation, retains sticky_overflow until ack.
            self.assertTrue(vmm.grow_virtual_memory())
            self.assertGreaterEqual(vmm._vmm_mapped_dense_rows, ref_cnt0)
            self.assertLess(vmm._vmm_mapped_dense_rows, 128)
            self.assertGreater(vmm.vmm_mapping_generation, gen0)
            self.assertTrue(vmm.virtual_memory_stats()["sticky_overflow_dense"])
            self.assertTrue(vmm.acknowledge_virtual_memory_overflow())
            self.assertFalse(vmm.virtual_memory_stats()["sticky_overflow_dense"])

            # Recapture and replay from fresh state -> in-cap peak recorded without overflow, bit-for-bit parity with dense.
            vmm.reset(s_init)
            vmm.reset_virtual_memory_peaks()
            s_v_in.assign(s_init)
            with wp.ScopedCapture(device=self.device) as cap2:
                vmm.step(s_v_in, s_v_out, ctrl, contacts, 1.0 / 240.0)
            wp.capture_launch(cap2.graph)
            wp.synchronize()

            st_ok = vmm.virtual_memory_stats()
            self.assertFalse(st_ok["sticky_overflow_dense"])
            self.assertGreaterEqual(st_ok["sticky_demand_dense"], ref_cnt0)
            self.assertFalse(bool(np.any(vmm.constraint_overflow.numpy())))
            np.testing.assert_array_equal(vmm._constraint_count.numpy(), ref._constraint_count.numpy())
            np.testing.assert_array_equal(vmm._impulses.numpy(), ref._impulses.numpy())
            np.testing.assert_array_equal(s_v_out.body_q.numpy(), s_ref_out.body_q.numpy())
            np.testing.assert_array_equal(s_v_out.body_qd.numpy(), s_ref_out.body_qd.numpy())

            # Part 2: Arithmetic unit test for _record_vmm_torsion_demand (capped demand at hard_max, no sticky overflow at full mapping).
            req = wp.zeros(model.world_count, dtype=wp.int32, device=self.device)
            req_np = np.zeros(model.world_count, dtype=np.int32)
            req_np[0] = 200
            req.assign(req_np)
            vmm._device_torsion._vmm_step_max.zero_()
            wp.launch(
                _record_vmm_torsion_demand,
                dim=model.world_count,
                inputs=[
                    req,
                    32,
                    128,
                    1,
                    vmm._device_torsion._vmm_step_max,
                    vmm._vmm_dense_sticky_demand,
                    vmm._vmm_dense_sticky_overflow,
                ],
                device=self.device,
            )
            wp.synchronize()
            self.assertEqual(vmm.virtual_memory_stats()["sticky_demand_dense"], 128)
            self.assertTrue(vmm.virtual_memory_stats()["sticky_overflow_dense"])
            self.assertTrue(vmm.acknowledge_virtual_memory_overflow())
            vmm._device_torsion._vmm_step_max.zero_()
            wp.launch(
                _record_vmm_torsion_demand,
                dim=model.world_count,
                inputs=[
                    req,
                    128,
                    128,
                    0,
                    vmm._device_torsion._vmm_step_max,
                    vmm._vmm_dense_sticky_demand,
                    vmm._vmm_dense_sticky_overflow,
                ],
                device=self.device,
            )
            wp.synchronize()
            self.assertFalse(vmm.virtual_memory_stats()["sticky_overflow_dense"])
        finally:
            vmm.close()

        # Part 3: sync mode refuses capture while partially mapped with specific error message.
        with self.assertWarnsRegex(NewtonWarning, "matrix-free VMM buffers falling back"):
            s_sync = _make_vmm_solver(
                model,
                articulation_constraint_max=128,
                free_body_constraint_max=64,
                contact_torsion_device=True,
                virtual_memory_buffers=True,
                virtual_memory_growth="sync",
                virtual_memory_initial_rows=32,
                virtual_memory_min_worlds=0,
                warn_constraint_overflow=False,
            )
        try:
            s0, s1 = model.state(), model.state()
            s0.assign(s_init)
            with self.assertRaisesRegex(RuntimeError, r"ensure_virtual_memory_rows\(full=True\)"):
                with wp.ScopedCapture(device=self.device):
                    s_sync.step(s0, s1, ctrl, contacts, 1.0 / 240.0)
        finally:
            s_sync.close()

        # Part 4: Effective-count truncation interaction with VMM Contacts + patches + device torsion under capture.
        from newton._src.core import vmm as core_vmm  # noqa: PLC0415

        with core_vmm._override_vmm_initial_contacts(64):
            pipe_vmm = newton.CollisionPipeline(
                model,
                include_static_kinematic_pairs=False,
                virtual_memory_contacts=True,
            )
            contacts_vmm = pipe_vmm.contacts()
        with self.assertWarnsRegex(NewtonWarning, "matrix-free VMM buffers falling back"):
            s_cv = _make_vmm_solver(
                model,
                **common,
                virtual_memory_buffers=True,
                virtual_memory_growth="auto",
                virtual_memory_initial_rows=32,
                virtual_memory_min_worlds=0,
            )
        try:
            s_c0, s_c1 = model.state(), model.state()
            s_c0.assign(s_init)
            with wp.ScopedCapture(device=self.device) as cap_c:
                pipe_vmm.collide(s_c0, contacts_vmm)
                s_cv.step(s_c0, s_c1, ctrl, contacts_vmm, 1.0 / 240.0)
            wp.capture_launch(cap_c.graph)
            wp.synchronize()
            self.assertTrue(contacts_vmm.virtual_memory_saturated())
            self.assertTrue(np.all(np.isfinite(s_c1.body_q.numpy())))
            self.assertTrue(np.all(np.isfinite(s_c1.body_qd.numpy())))
        finally:
            s_cv.close()
            contacts_vmm.close()
            pipe_vmm.close()

    def test_vmm_propagation_dense_jy_mixed_self_contact_and_exclusions(self):
        """4B-P1: dense+grouped J/Y VMM on serial & colored propagation routes with mixed self-contact, torsion retry, and exclusions."""
        from newton._src.solvers.steel.kernels import PGS_CONSTRAINT_TYPE_TORSION  # noqa: PLC0415

        def _add_mixed_world(builder, cfg, *, extra_self_pairs: int = 1, torsion: bool = True):
            shape_attrs = {"steel:min_torsional_patch_radius": 0.04} if torsion else None
            # Articulation A (4 DOFs, non-adjacent l0 & l3 boxes overlapping at z=0.25 -> same-articulation self-contact).
            for pair_i in range(extra_self_pairs):
                x0 = 0.45 * pair_i
                l0 = builder.add_link(xform=wp.transform((x0, 0.0, 0.20), wp.quat_identity()))
                l1 = builder.add_link(xform=wp.transform((x0, 0.0, 0.25), wp.quat_identity()))
                l2 = builder.add_link(xform=wp.transform((x0, 0.0, 0.28), wp.quat_identity()))
                l3 = builder.add_link(xform=wp.transform((x0, 0.0, 0.31), wp.quat_identity()))
                builder.add_shape_box(
                    l0,
                    hx=0.06,
                    hy=0.06,
                    hz=0.06,
                    cfg=cfg,
                    custom_attributes=shape_attrs,
                )
                builder.add_shape_box(
                    l3,
                    hx=0.06,
                    hy=0.06,
                    hz=0.06,
                    cfg=cfg,
                    custom_attributes=shape_attrs,
                )
                j0 = builder.add_joint_prismatic(
                    -1,
                    l0,
                    parent_xform=wp.transform((x0, 0.0, 0.20), wp.quat_identity()),
                    axis=(1.0, 0.0, 0.0),
                    limit_lower=-0.05,
                    limit_upper=0.05,
                    target_ke=50.0,
                    target_kd=5.0,
                )
                j1 = builder.add_joint_revolute(l0, l1, axis=(0.0, 1.0, 0.0))
                j2 = builder.add_joint_revolute(l1, l2, axis=(0.0, 0.0, 1.0))
                j3 = builder.add_joint_prismatic(
                    l2,
                    l3,
                    parent_xform=wp.transform((0.0, 0.0, 0.11), wp.quat_identity()),
                    axis=(0.0, 0.0, 1.0),
                )
                builder.add_articulation([j0, j1, j2, j3])
            # Articulation B (4-DOF foot on ground plane -> inter-body propagation contact).
            fx = -0.45
            b0 = builder.add_link(xform=wp.transform((fx, 0.0, 0.049), wp.quat_identity()))
            b1 = builder.add_link(xform=wp.transform((fx, 0.0, 0.049), wp.quat_identity()))
            b2 = builder.add_link(xform=wp.transform((fx, 0.0, 0.049), wp.quat_identity()))
            b3 = builder.add_link(xform=wp.transform((fx, 0.0, 0.049), wp.quat_identity()))
            builder.add_shape_box(
                b3,
                hx=0.05,
                hy=0.05,
                hz=0.05,
                cfg=cfg,
                custom_attributes=shape_attrs,
            )
            k0 = builder.add_joint_prismatic(
                -1, b0, parent_xform=wp.transform((fx, 0.0, 0.049), wp.quat_identity()), axis=(1.0, 0.0, 0.0)
            )
            k1 = builder.add_joint_prismatic(b0, b1, axis=(0.0, 1.0, 0.0))
            k2 = builder.add_joint_prismatic(b1, b2, axis=(0.0, 0.0, 1.0))
            k3 = builder.add_joint_revolute(b2, b3, axis=(0.0, 0.0, 1.0))
            builder.add_articulation([k0, k1, k2, k3])
            # Free rigid box on ground plane -> free-body propagation contact.
            fb = builder.add_body(xform=wp.transform((0.0, 0.45, 0.049), wp.quat_identity()))
            builder.add_shape_box(
                fb,
                hx=0.05,
                hy=0.05,
                hz=0.05,
                cfg=cfg,
                custom_attributes=shape_attrs,
            )
            builder.add_ground_plane(cfg=cfg)

        def _assert_finite_bitwise_equal(a: np.ndarray, b: np.ndarray, label: str = "") -> None:
            self.assertEqual(a.dtype, b.dtype, label)
            self.assertEqual(a.shape, b.shape, label)
            self.assertTrue(np.all(np.isfinite(a)), f"non-finite a ({label})")
            self.assertTrue(np.all(np.isfinite(b)), f"non-finite b ({label})")
            np.testing.assert_array_equal(a.view(np.uint8), b.view(np.uint8), err_msg=label)

        def _verify_torsion_links(solver_vmm, solver_ref, check_worlds: tuple[int, ...]) -> None:
            d_cnt_v = solver_vmm._constraint_count.numpy()
            p_cnt_v = solver_vmm._propagation_constraint_count.numpy()
            d_rt_v = solver_vmm._row_type.numpy()
            d_rt_r = solver_ref._row_type.numpy()
            d_par_v = solver_vmm._row_parent.numpy()
            d_par_r = solver_ref._row_parent.numpy()
            d_imp_v = solver_vmm._impulses.numpy()
            p_rt_v = solver_vmm._propagation_row_type.numpy()
            p_imp_v = solver_vmm._propagation_impulses.numpy()
            p_head_v = solver_vmm._propagation_torsion_head.numpy()
            p_head_r = solver_ref._propagation_torsion_head.numpy()
            p_first_v = solver_vmm._propagation_torsion_first.numpy()
            p_first_r = solver_ref._propagation_torsion_first.numpy()
            p_next_v = solver_vmm._propagation_torsion_next.numpy()
            p_next_r = solver_ref._propagation_torsion_next.numpy()
            _assert_finite_bitwise_equal(p_head_v, p_head_r, "prop torsion head")
            _assert_finite_bitwise_equal(p_first_v, p_first_r, "prop torsion first")
            _assert_finite_bitwise_equal(p_next_v, p_next_r, "prop torsion next")
            for w_i in check_worlds:
                n_dense = int(d_cnt_v[w_i])
                np_w = int(p_cnt_v[w_i])
                _assert_finite_bitwise_equal(d_rt_v[w_i, :n_dense], d_rt_r[w_i, :n_dense], f"dense row_type w={w_i}")
                _assert_finite_bitwise_equal(
                    d_par_v[w_i, :n_dense], d_par_r[w_i, :n_dense], f"dense row_parent w={w_i}"
                )
                dense_spins = [r for r in range(n_dense) if int(d_rt_v[w_i, r]) == int(PGS_CONSTRAINT_TYPE_TORSION)]
                self.assertGreater(len(dense_spins), 0, f"Expected active dense spin rows in w={w_i}")
                max_d_spin_imp = 0.0
                for sp in dense_spins:
                    host = int(d_par_v[w_i, sp])
                    self.assertGreaterEqual(host, 0)
                    self.assertLess(host, n_dense)
                    self.assertEqual(int(d_rt_v[w_i, host]), int(PGS_CONSTRAINT_TYPE_CONTACT))
                    self.assertLess(host + 2, n_dense)
                    self.assertEqual(int(d_rt_v[w_i, host + 1]), int(PGS_CONSTRAINT_TYPE_FRICTION))
                    self.assertEqual(int(d_par_v[w_i, host + 1]), host)
                    self.assertEqual(int(d_rt_v[w_i, host + 2]), int(PGS_CONSTRAINT_TYPE_FRICTION))
                    self.assertEqual(int(d_par_v[w_i, host + 2]), host)
                    max_d_spin_imp = max(max_d_spin_imp, abs(float(d_imp_v[w_i, sp])))
                self.assertGreater(max_d_spin_imp, 0.0, f"Expected nonzero dense torsion response in w={w_i}")

                # Walk propagation torsion head -> spin -> first -> member contact chains.
                sp = int(p_head_v[w_i])
                self.assertGreaterEqual(sp, 0, f"Expected nonempty prop torsion head in w={w_i}")
                seen_spins: set[int] = set()
                max_p_spin_imp = 0.0
                while sp >= 0:
                    self.assertNotIn(sp, seen_spins, f"Cycle in prop torsion spin list w={w_i}")
                    seen_spins.add(sp)
                    self.assertLess(sp, np_w)
                    self.assertEqual(int(p_rt_v[w_i, sp]), int(PGS_CONSTRAINT_TYPE_TORSION))
                    max_p_spin_imp = max(max_p_spin_imp, abs(float(p_imp_v[w_i, sp])))
                    slot = int(p_first_v[w_i, sp])
                    self.assertGreaterEqual(slot, 0, f"Empty member list for prop spin {sp} in w={w_i}")
                    seen_slots: set[int] = set()
                    while slot >= 0:
                        self.assertNotIn(slot, seen_slots, f"Cycle in prop torsion member list w={w_i}")
                        seen_slots.add(slot)
                        self.assertLess(slot, np_w)
                        self.assertEqual(int(p_rt_v[w_i, slot]), int(PGS_CONSTRAINT_TYPE_CONTACT))
                        slot = int(p_next_v[w_i, slot])
                    sp = int(p_next_v[w_i, sp])
                self.assertGreater(max_p_spin_imp, 0.0, f"Expected nonzero prop torsion response in w={w_i}")

        worlds = 256
        cfg = newton.ModelBuilder.ShapeConfig(mu=0.5)
        tmpl = newton.ModelBuilder()
        SolverSteel.register_custom_attributes(tmpl)
        _add_mixed_world(tmpl, cfg, extra_self_pairs=1, torsion=True)
        b = newton.ModelBuilder()
        SolverSteel.register_custom_attributes(b)
        b.replicate(tmpl, copy_count=worlds, spacing=(2.5, 2.5, 0.0))
        model = b.finalize(device=self.device)
        model.shape_material_friction_mode.fill_(int(newton.ShapeFrictionMode.SLIDING_TORSIONAL))

        tmpl_nt = newton.ModelBuilder()
        SolverSteel.register_custom_attributes(tmpl_nt)
        _add_mixed_world(tmpl_nt, cfg, extra_self_pairs=1, torsion=False)
        b_nt = newton.ModelBuilder()
        SolverSteel.register_custom_attributes(b_nt)
        b_nt.replicate(tmpl_nt, copy_count=worlds, spacing=(2.5, 2.5, 0.0))
        model_nt = b_nt.finalize(device=self.device)
        model_nt.shape_material_friction_mode.fill_(int(newton.ShapeFrictionMode.SLIDING))

        recorded_counts: dict[bool, tuple[int, int]] = {}
        for solve_mode, same_art_prop, dev_torsion in (
            ("colored", False, True),
            ("colored", True, True),
            ("serial", False, False),
            ("colored", False, False),
        ):
            m_run = model if dev_torsion else model_nt
            p_run = newton.CollisionPipeline(m_run, include_static_kinematic_pairs=False)
            c_run = p_run.contacts()
            common = {
                "articulated_contact_response": "propagation",
                "solve_mode": solve_mode,
                "propagation_same_articulation_rows": same_art_prop,
                "enable_joint_limits": True,
                "articulation_constraint_max": 512,
                "free_body_constraint_max": 128,
                "contact_torsion_device": dev_torsion,
                "friction_anchor_beta": 0.2,
                "iterations": 6,
                "velocity_iterations": 0,
                "deterministic": wp.DeterministicMode.RUN_TO_RUN,
                "warn_constraint_overflow": False,
            }
            ref = SolverSteel(m_run, **common, virtual_memory_buffers=False)
            with _assert_no_mf_fallback_warning(self):
                vmm = _make_vmm_solver(
                    m_run,
                    **common,
                    virtual_memory_buffers=True,
                    virtual_memory_initial_rows=32,
                    virtual_memory_min_worlds=0,
                )
            try:
                st = vmm.virtual_memory_stats()
                self.assertTrue(st["dense_vmm_enabled"], f"Expected dense VMM on {solve_mode}/same={same_art_prop}")
                self.assertLess(st["mapped_dense_rows"], 512)
                self.assertGreater(len(st["dense_j_group_sizes"]), 0)
                if dev_torsion:
                    self.assertEqual(st["dense_y_group_sizes"], st["dense_j_group_sizes"])
                static_rows = vmm._max_static_dense_rows_per_world(m_run)
                static_aligned = ((static_rows + 31) // 32) * 32
                self.assertGreaterEqual(st["mapped_dense_rows"], static_aligned)

                s_r0, s_r1, ctrl = m_run.state(), m_run.state(), m_run.control()
                s_v0, s_v1 = m_run.state(), m_run.state()
                newton.eval_fk(m_run, s_r0.joint_q, s_r0.joint_qd, s_r0)
                newton.eval_fk(m_run, s_v0.joint_q, s_v0.joint_qd, s_v0)
                for _ in range(2):
                    p_run.collide(s_r0, c_run)
                    ref.step(s_r0, s_r1, ctrl, c_run, 1.0 / 240.0)
                    vmm.step(s_v0, s_v1, ctrl, c_run, 1.0 / 240.0)
                    s_r0, s_r1 = s_r1, s_r0
                    s_v0, s_v1 = s_v1, s_v0
                wp.synchronize()

                d_cnt = int(vmm._constraint_count.numpy()[0])
                p_cnt = int(vmm._propagation_constraint_count.numpy()[0])
                self.assertGreater(p_cnt, 0, "Expected active propagation contact rows")
                if solve_mode == "colored" and dev_torsion:
                    recorded_counts[same_art_prop] = (d_cnt, p_cnt)
                    d_rt = vmm._row_type.numpy()[0, :d_cnt]
                    p_rt = vmm._propagation_row_type.numpy()[0, :p_cnt]
                    if not same_art_prop:
                        # Self-contact routes to dense alongside joint rows; both dense & prop spin rows active.
                        self.assertTrue(
                            np.any(d_rt == int(PGS_CONSTRAINT_TYPE_CONTACT)),
                            "Expected same-articulation self-contact in dense rows",
                        )
                        self.assertTrue(np.any(d_rt == int(PGS_CONSTRAINT_TYPE_TORSION)))
                        self.assertTrue(np.any(p_rt == int(PGS_CONSTRAINT_TYPE_TORSION)))
                    else:
                        # True routing moves same-articulation contacts & their spin rows out of dense into propagation.
                        self.assertFalse(
                            np.any(d_rt == int(PGS_CONSTRAINT_TYPE_CONTACT)),
                            "Expected zero dense contact rows when propagation_same_articulation_rows=True",
                        )
                        self.assertFalse(
                            np.any(d_rt == int(PGS_CONSTRAINT_TYPE_TORSION)),
                            "Expected zero dense torsion rows when propagation_same_articulation_rows=True",
                        )
                        self.assertTrue(np.any(p_rt == int(PGS_CONSTRAINT_TYPE_TORSION)))

                _assert_finite_bitwise_equal(vmm._constraint_count.numpy(), ref._constraint_count.numpy(), "d_cnt")
                _assert_finite_bitwise_equal(
                    vmm._propagation_constraint_count.numpy(), ref._propagation_constraint_count.numpy(), "p_cnt"
                )
                _assert_finite_bitwise_equal(vmm._impulses.numpy(), ref._impulses.numpy(), "d_imp")
                _assert_finite_bitwise_equal(
                    vmm._propagation_impulses.numpy(), ref._propagation_impulses.numpy(), "p_imp"
                )
                _assert_finite_bitwise_equal(s_v0.body_q.numpy(), s_r0.body_q.numpy(), "body_q")
                _assert_finite_bitwise_equal(s_v0.body_qd.numpy(), s_r0.body_qd.numpy(), "body_qd")
            finally:
                vmm.close()

        # Verify propagation_same_articulation_rows=True moves self-contacts from dense to propagation.
        d_false, p_false = recorded_counts[False]
        d_true, p_true = recorded_counts[True]
        self.assertGreater(d_false, d_true, "False must keep same-articulation contacts in dense")
        self.assertGreater(p_true, p_false, "True must move same-articulation contacts to propagation")

        # Verify colored+immediate (_color_immediate) remains excluded from dense VMM.
        with self.assertWarnsRegex(NewtonWarning, "matrix-free VMM buffers falling back"):
            s_cimm = _make_vmm_solver(
                model_nt,
                articulated_contact_response="immediate",
                solve_mode="colored",
                enable_joint_limits=True,
                articulation_constraint_max=512,
                free_body_constraint_max=128,
                virtual_memory_buffers=True,
                virtual_memory_initial_rows=32,
                virtual_memory_min_worlds=0,
            )
        try:
            self.assertFalse(s_cimm.virtual_memory_stats()["dense_vmm_enabled"])
        finally:
            s_cimm.close()

        # Verify host contact torsion on propagation raises at construction (refusal, not VMM fallback).
        with self.assertRaises((ValueError, NotImplementedError)):
            SolverSteel(
                model,
                articulated_contact_response="propagation",
                solve_mode="colored",
                enable_joint_limits=True,
                contact_torsion_device=False,
                virtual_memory_buffers=True,
            )

        # Asymmetric mixed-world dense torsion retry under colored propagation: World 0 has 3 overlapping self-contact
        # pairs (> 32 initial dense rows) while Worlds 1..255 have 1 pair; verify clean dense growth + bit-for-bit parity
        # across both dense and propagation torsion rows.
        b_asym = newton.ModelBuilder()
        SolverSteel.register_custom_attributes(b_asym)
        for w_idx in range(256):
            b_asym.begin_world()
            _add_mixed_world(b_asym, cfg, extra_self_pairs=3 if w_idx == 0 else 1)
            b_asym.end_world()
        m_asym = b_asym.finalize(device=self.device)
        m_asym.shape_material_friction_mode.fill_(int(newton.ShapeFrictionMode.SLIDING_TORSIONAL))
        p_asym = newton.CollisionPipeline(m_asym, include_static_kinematic_pairs=False)
        c_asym = p_asym.contacts()
        common_a = {
            "articulated_contact_response": "propagation",
            "solve_mode": "colored",
            "propagation_same_articulation_rows": False,
            "enable_joint_limits": True,
            "articulation_constraint_max": 512,
            "free_body_constraint_max": 128,
            "contact_torsion_device": True,
            "friction_anchor_beta": 0.2,
            "iterations": 4,
            "velocity_iterations": 0,
            "deterministic": wp.DeterministicMode.RUN_TO_RUN,
            "warn_constraint_overflow": False,
        }
        ref_a = SolverSteel(m_asym, **common_a, virtual_memory_buffers=False)
        with _assert_no_mf_fallback_warning(self):
            vmm_a = _make_vmm_solver(
                m_asym,
                **common_a,
                virtual_memory_buffers=True,
                virtual_memory_initial_rows=32,
                virtual_memory_min_worlds=0,
            )
        try:
            self.assertTrue(vmm_a.virtual_memory_stats()["dense_vmm_enabled"])
            self.assertEqual(vmm_a._vmm_mapped_dense_rows, 32)
            sa_r0, sa_r1, ctrl_a = m_asym.state(), m_asym.state(), m_asym.control()
            sa_v0, sa_v1 = m_asym.state(), m_asym.state()
            # Press overlapping boxes together while spinning around z so both dense & prop torsion impulses are nonzero.
            qd_np = np.zeros_like(sa_r0.joint_qd.numpy())
            # Every articulation has 4 DOFs: self-pairs are (x, ry, rz, z); foot is (x, y, z, rz).
            # Press along z (-0.5) and spin around rz (+5.0) on all articulations.
            offset = 0
            for w_idx in range(256):
                n_pairs = 3 if w_idx == 0 else 1
                for _ in range(n_pairs):
                    qd_np[offset + 0] = 0.5
                    qd_np[offset + 1] = 2.0
                    qd_np[offset + 2] = 5.0
                    qd_np[offset + 3] = -0.5
                    offset += 4
                qd_np[offset + 0] = 0.5
                qd_np[offset + 2] = -0.5
                qd_np[offset + 3] = 5.0
                offset += 4
                # Free rigid box adds 6 joint_qd DOFs per world (linear + angular).
                qd_np[offset + 5] = 5.0
                offset += 6
            sa_r0.joint_qd = wp.array(qd_np, dtype=wp.float32, device=self.device)
            sa_v0.joint_qd = wp.array(qd_np, dtype=wp.float32, device=self.device)
            newton.eval_fk(m_asym, sa_r0.joint_q, sa_r0.joint_qd, sa_r0)
            newton.eval_fk(m_asym, sa_v0.joint_q, sa_v0.joint_qd, sa_v0)
            p_asym.collide(sa_r0, c_asym)
            ref_a.step(sa_r0, sa_r1, ctrl_a, c_asym, 1.0 / 240.0)
            vmm_a.step(sa_v0, sa_v1, ctrl_a, c_asym, 1.0 / 240.0)
            wp.synchronize()
            self.assertGreater(int(ref_a._constraint_count.numpy()[0]), 32)
            self.assertGreater(vmm_a._vmm_mapped_dense_rows, 32)
            self.assertFalse(bool(np.any(vmm_a.constraint_overflow.numpy())))
            _verify_torsion_links(vmm_a, ref_a, (0, 1))
            _assert_finite_bitwise_equal(vmm_a._constraint_count.numpy(), ref_a._constraint_count.numpy(), "asym d_cnt")
            _assert_finite_bitwise_equal(
                vmm_a._propagation_constraint_count.numpy(), ref_a._propagation_constraint_count.numpy(), "asym p_cnt"
            )
            _assert_finite_bitwise_equal(vmm_a._impulses.numpy(), ref_a._impulses.numpy(), "asym d_imp")
            _assert_finite_bitwise_equal(
                vmm_a._propagation_impulses.numpy(), ref_a._propagation_impulses.numpy(), "asym p_imp"
            )
            _assert_finite_bitwise_equal(sa_v1.body_q.numpy(), sa_r1.body_q.numpy(), "asym body_q")
            _assert_finite_bitwise_equal(sa_v1.body_qd.numpy(), sa_r1.body_qd.numpy(), "asym body_qd")
        finally:
            vmm_a.close()

    def test_vmm_propagation_dense_jy_latency_fused_and_static_floor(self):
        """4B-P1: eligible low-world latency_fused colored path + forced ordinary control + discriminating >32 static floor."""

        def _assert_finite_bitwise_equal(a: np.ndarray, b: np.ndarray, label: str = "") -> None:
            self.assertEqual(a.dtype, b.dtype, label)
            self.assertEqual(a.shape, b.shape, label)
            self.assertTrue(np.all(np.isfinite(a)), f"non-finite a ({label})")
            self.assertTrue(np.all(np.isfinite(b)), f"non-finite b ({label})")
            np.testing.assert_array_equal(a.view(np.uint8), b.view(np.uint8), err_msg=label)

        w_fused = min(64, int(wp.get_device(self.device).sm_count))
        # Ensure 4 MiB threshold clears for both world and grouped size-4 J/Y: w_fused * hard_rows * 4 * 4 >= 4 MiB.
        hard_rows = max(4096, ((4 * 1024 * 1024 + (w_fused * 16 - 1)) // (w_fused * 16) + 31) // 32 * 32)
        cfg = newton.ModelBuilder.ShapeConfig(mu=0.5)
        tmpl = newton.ModelBuilder()
        SolverSteel.register_custom_attributes(tmpl)
        # Articulation with self-contact (routes to dense) + articulation foot on ground (routes to propagation).
        l0 = tmpl.add_link(xform=wp.transform((0.0, 0.0, 0.20), wp.quat_identity()))
        l1 = tmpl.add_link(xform=wp.transform((0.0, 0.0, 0.25), wp.quat_identity()))
        l2 = tmpl.add_link(xform=wp.transform((0.0, 0.0, 0.28), wp.quat_identity()))
        l3 = tmpl.add_link(xform=wp.transform((0.0, 0.0, 0.31), wp.quat_identity()))
        tmpl.add_shape_box(l0, hx=0.06, hy=0.06, hz=0.06, cfg=cfg)
        tmpl.add_shape_box(l3, hx=0.06, hy=0.06, hz=0.06, cfg=cfg)
        j0 = tmpl.add_joint_prismatic(
            -1,
            l0,
            parent_xform=wp.transform((0.0, 0.0, 0.20), wp.quat_identity()),
            axis=(1.0, 0.0, 0.0),
            limit_lower=-0.05,
            limit_upper=0.05,
            target_ke=50.0,
            target_kd=5.0,
        )
        j1 = tmpl.add_joint_revolute(l0, l1, axis=(0.0, 1.0, 0.0))
        j2 = tmpl.add_joint_revolute(l1, l2, axis=(0.0, 0.0, 1.0))
        j3 = tmpl.add_joint_prismatic(l2, l3, axis=(0.0, 0.0, 1.0))
        tmpl.add_articulation([j0, j1, j2, j3])
        b0 = tmpl.add_link(xform=wp.transform((-0.45, 0.0, 0.049), wp.quat_identity()))
        b1 = tmpl.add_link(xform=wp.transform((-0.45, 0.0, 0.049), wp.quat_identity()))
        b2 = tmpl.add_link(xform=wp.transform((-0.45, 0.0, 0.049), wp.quat_identity()))
        b3 = tmpl.add_link(xform=wp.transform((-0.45, 0.0, 0.049), wp.quat_identity()))
        tmpl.add_shape_box(b3, hx=0.05, hy=0.05, hz=0.05, cfg=cfg)
        k0 = tmpl.add_joint_prismatic(
            -1, b0, parent_xform=wp.transform((-0.45, 0.0, 0.049), wp.quat_identity()), axis=(1.0, 0.0, 0.0)
        )
        k1 = tmpl.add_joint_prismatic(b0, b1, axis=(0.0, 1.0, 0.0))
        k2 = tmpl.add_joint_prismatic(b1, b2, axis=(0.0, 0.0, 1.0))
        k3 = tmpl.add_joint_revolute(b2, b3, axis=(0.0, 0.0, 1.0))
        tmpl.add_articulation([k0, k1, k2, k3])
        tmpl.add_ground_plane(cfg=cfg)

        b = newton.ModelBuilder()
        SolverSteel.register_custom_attributes(b)
        b.replicate(tmpl, copy_count=w_fused, spacing=(2.5, 2.5, 0.0))
        model = b.finalize(device=self.device)
        pipe = newton.CollisionPipeline(model, include_static_kinematic_pairs=False)
        contacts = pipe.contacts()

        for want_fused in (True, False):
            common = {
                "articulated_contact_response": "propagation",
                "solve_mode": "colored",
                "propagation_same_articulation_rows": False,
                "enable_joint_limits": True,
                "articulation_constraint_max": hard_rows,
                "free_body_constraint_max": 128,
                "nesterov_momentum": False,
                "contact_torsion_device": False,
                "iterations": 6,
                "velocity_iterations": 0,
                "deterministic": wp.DeterministicMode.RUN_TO_RUN,
                "warn_constraint_overflow": False,
            }
            ov = {"propagation_latency_fused": want_fused}
            with kernel_overrides(ov):
                ref = SolverSteel(model, **common, virtual_memory_buffers=False)
            with _assert_no_mf_fallback_warning(self):
                with kernel_overrides(ov):
                    vmm = _make_vmm_solver(
                        model,
                        **common,
                        virtual_memory_buffers=True,
                        virtual_memory_initial_rows=32,
                        virtual_memory_min_worlds=0,
                    )
            try:
                self.assertEqual(bool(vmm._latency_fused), want_fused, f"Expected _latency_fused={want_fused}")
                self.assertEqual(bool(ref._latency_fused), want_fused)
                if want_fused:
                    self.assertIsNone(vmm._propagation_block_branch, "Expected pblock is None for latency_fused")
                st = vmm.virtual_memory_stats()
                self.assertTrue(st["dense_vmm_enabled"])
                self.assertLess(st["mapped_dense_rows"], hard_rows)
                self.assertGreater(len(st["dense_j_group_sizes"]), 0)

                s_r0, s_r1, ctrl = model.state(), model.state(), model.control()
                s_v0, s_v1 = model.state(), model.state()
                newton.eval_fk(model, s_r0.joint_q, s_r0.joint_qd, s_r0)
                newton.eval_fk(model, s_v0.joint_q, s_v0.joint_qd, s_v0)
                for _ in range(2):
                    pipe.collide(s_r0, contacts)
                    ref.step(s_r0, s_r1, ctrl, contacts, 1.0 / 240.0)
                    vmm.step(s_v0, s_v1, ctrl, contacts, 1.0 / 240.0)
                    s_r0, s_r1 = s_r1, s_r0
                    s_v0, s_v1 = s_v1, s_v0
                wp.synchronize()

                d_cnt = int(vmm._constraint_count.numpy()[0])
                p_cnt = int(vmm._propagation_constraint_count.numpy()[0])
                self.assertGreater(d_cnt, 0)
                self.assertGreater(p_cnt, 0)
                self.assertTrue(np.any(vmm._row_type.numpy()[0, :d_cnt] == int(PGS_CONSTRAINT_TYPE_CONTACT)))
                _assert_finite_bitwise_equal(vmm._constraint_count.numpy(), ref._constraint_count.numpy(), "lf d_cnt")
                _assert_finite_bitwise_equal(
                    vmm._propagation_constraint_count.numpy(), ref._propagation_constraint_count.numpy(), "lf p_cnt"
                )
                _assert_finite_bitwise_equal(vmm._impulses.numpy(), ref._impulses.numpy(), "lf d_imp")
                _assert_finite_bitwise_equal(
                    vmm._propagation_impulses.numpy(), ref._propagation_impulses.numpy(), "lf p_imp"
                )
                _assert_finite_bitwise_equal(s_v0.body_q.numpy(), s_r0.body_q.numpy(), "lf body_q")
                _assert_finite_bitwise_equal(s_v0.body_qd.numpy(), s_r0.body_qd.numpy(), "lf body_qd")
            finally:
                vmm.close()

        # Discriminating pre-contact static floor: > 32 static dense rows per world (two 10-joint articulations so
        # _J_world is not aliased) must raise initial mapping above 32 before any step runs.
        tmpl_fl = newton.ModelBuilder()
        SolverSteel.register_custom_attributes(tmpl_fl)
        for art_i in range(2):
            prev = -1
            joints = []
            for idx in range(10):
                lk = tmpl_fl.add_link(xform=wp.transform((0.8 * art_i, 0.0, 0.1 + 0.05 * idx), wp.quat_identity()))
                j = tmpl_fl.add_joint_revolute(
                    prev,
                    lk,
                    parent_xform=wp.transform((0.8 * art_i if idx == 0 else 0.0, 0.0, 0.05), wp.quat_identity()),
                    axis=(0.0, 1.0, 0.0),
                    limit_lower=-0.5,
                    limit_upper=0.5,
                    target_ke=40.0,
                    target_kd=4.0,
                )
                joints.append(j)
                prev = lk
            tmpl_fl.add_articulation(joints)
        b_fl = newton.ModelBuilder()
        SolverSteel.register_custom_attributes(b_fl)
        b_fl.replicate(tmpl_fl, copy_count=64, spacing=(2.5, 2.5, 0.0))
        m_fl = b_fl.finalize(device=self.device)
        with _assert_no_mf_fallback_warning(self):
            vmm_fl = _make_vmm_solver(
                m_fl,
                articulated_contact_response="propagation",
                solve_mode="colored",
                enable_joint_limits=True,
                articulation_constraint_max=2048,
                free_body_constraint_max=128,
                virtual_memory_buffers=True,
                virtual_memory_initial_rows=32,
                virtual_memory_min_worlds=0,
            )
        try:
            static_rows = vmm_fl._max_static_dense_rows_per_world(m_fl)
            static_aligned = ((static_rows + 31) // 32) * 32
            self.assertGreater(static_rows, 32, f"Expected >32 static rows, got {static_rows}")
            self.assertGreater(static_aligned, 32)
            self.assertTrue(vmm_fl.virtual_memory_stats()["dense_vmm_enabled"])
            self.assertEqual(vmm_fl._vmm_mapped_dense_rows, static_aligned)
        finally:
            vmm_fl.close()

    def test_vmm_prop_only_lifecycle_capture_and_rollback(self):
        """4B-P2: prop-only VMM (dense aliased/off, MF/patches off) eager, next_step, capture, sync refusal, rollback, and dual dense+prop growth."""

        def _assert_finite_bitwise_equal(a: np.ndarray, b: np.ndarray, label: str = "") -> None:
            self.assertEqual(a.dtype, b.dtype, label)
            self.assertEqual(a.shape, b.shape, label)
            self.assertTrue(np.all(np.isfinite(a)), f"non-finite a ({label})")
            self.assertTrue(np.all(np.isfinite(b)), f"non-finite b ({label})")
            np.testing.assert_array_equal(a.view(np.uint8), b.view(np.uint8), err_msg=label)

        # Single articulation + 16 free boxes on ground -> _J_world is aliased (dense VMM off), patches off,
        # MF off (propagation active), leaving propagation as the SOLE active VMM pool.
        model = _build_prop_only_scene(128, self.device)
        pipe = newton.CollisionPipeline(model, include_static_kinematic_pairs=False)
        contacts = pipe.contacts()

        # 128 worlds * 1536 prop rows * 6 * 4 = 4.5 MiB >= 4 MiB per buffer;
        # articulation_constraint_max=32 keeps dense < 4 MiB so propagation is the SOLE active VMM pool.
        common = {
            "articulated_contact_response": "propagation",
            "solve_mode": "colored",
            "articulation_constraint_max": 32,
            "free_body_constraint_max": 1504,
            "friction_anchor_beta": 0.0,
            "iterations": 4,
            "velocity_iterations": 0,
            "deterministic": wp.DeterministicMode.RUN_TO_RUN,
            "warn_constraint_overflow": False,
        }
        ref = SolverSteel(model, **common, virtual_memory_buffers=False)
        s_r0, s_r1, ctrl = model.state(), model.state(), model.control()
        newton.eval_fk(model, s_r0.joint_q, s_r0.joint_qd, s_r0)
        pipe.collide(s_r0, contacts)
        ref.step(s_r0, s_r1, ctrl, contacts, 1.0 / 240.0)
        wp.synchronize()
        ref_p_cnt = int(np.max(ref._propagation_constraint_count.numpy()))
        self.assertGreater(ref_p_cnt, 32, f"Expected >32 prop rows to force growth, got {ref_p_cnt}")

        # 1. Prop-only eager auto growth.
        with _assert_no_mf_fallback_warning(self):
            vmm_auto = _make_vmm_solver(
                model,
                **common,
                virtual_memory_buffers=True,
                virtual_memory_growth="auto",
                virtual_memory_initial_rows=32,
                virtual_memory_min_worlds=0,
            )
        try:
            st = vmm_auto.virtual_memory_stats()
            self.assertFalse(st["dense_vmm_enabled"])
            self.assertFalse(st["patch_vmm_enabled"])
            self.assertTrue(st["prop_vmm_enabled"])
            self.assertEqual(st["mapped_prop_rows"], 32)
            self.assertGreater(st["prop_vmm_resident_bytes"], 0)
            self.assertEqual(st["resident_bytes"], st["prop_vmm_resident_bytes"])
            s_v0, s_v1 = model.state(), model.state()
            newton.eval_fk(model, s_v0.joint_q, s_v0.joint_qd, s_v0)
            vmm_auto.step(s_v0, s_v1, ctrl, contacts, 1.0 / 240.0)
            wp.synchronize()
            self.assertGreater(vmm_auto._vmm_mapped_prop_rows, 32)
            self.assertFalse(bool(np.any(vmm_auto.constraint_overflow.numpy())))
            _assert_finite_bitwise_equal(
                vmm_auto._propagation_impulses.numpy(), ref._propagation_impulses.numpy(), "prop-only eager pimp"
            )
            _assert_finite_bitwise_equal(s_v1.body_q.numpy(), s_r1.body_q.numpy(), "prop-only eager body_q")
            _assert_finite_bitwise_equal(s_v1.body_qd.numpy(), s_r1.body_qd.numpy(), "prop-only eager body_qd")
        finally:
            vmm_auto.close()

        # 2. Prop-only next_step: clamped step -> overflow/VMM_PROP cause -> reset preserves demand -> grow -> ack -> parity.
        with _assert_no_mf_fallback_warning(self):
            vmm_ns = _make_vmm_solver(
                model,
                **common,
                virtual_memory_buffers=True,
                virtual_memory_growth="next_step",
                virtual_memory_initial_rows=32,
                virtual_memory_min_worlds=0,
            )
        try:
            self.assertTrue(vmm_ns.virtual_memory_stats()["prop_vmm_enabled"])
            s_v0, s_v1 = model.state(), model.state()
            newton.eval_fk(model, s_v0.joint_q, s_v0.joint_qd, s_v0)
            vmm_ns.step(s_v0, s_v1, ctrl, contacts, 1.0 / 240.0)
            wp.synchronize()
            self.assertEqual(vmm_ns._vmm_mapped_prop_rows, 32)
            self.assertTrue(bool(np.any(vmm_ns.constraint_overflow.numpy())))
            causes = vmm_ns._overflow_causes.numpy()
            self.assertTrue(bool(np.any(causes[:, int(_OVERFLOW_CAUSE_VMM_PROP)])))
            self.assertFalse(bool(np.any(causes[:, int(_OVERFLOW_CAUSE_PROPAGATION)])))
            with self.assertRaisesRegex(RuntimeError, "grow propagation virtual memory"):
                vmm_ns.check_constraint_capacity()
            st_ns = vmm_ns.virtual_memory_stats()
            self.assertGreaterEqual(st_ns["sticky_demand_prop"], ref_p_cnt)
            self.assertTrue(st_ns["sticky_overflow_prop"])
            # reset() must preserve unacknowledged prop demand & overflow.
            vmm_ns.reset(s_v0)
            st_after_reset = vmm_ns.virtual_memory_stats()
            self.assertGreaterEqual(st_after_reset["sticky_demand_prop"], ref_p_cnt)
            self.assertTrue(st_after_reset["sticky_overflow_prop"])
            gen_before = vmm_ns.vmm_mapping_generation
            self.assertTrue(vmm_ns.grow_virtual_memory())
            self.assertGreater(vmm_ns.vmm_mapping_generation, gen_before)
            self.assertGreaterEqual(vmm_ns._vmm_mapped_prop_rows, ref_p_cnt)
            self.assertTrue(vmm_ns.acknowledge_virtual_memory_overflow())
            self.assertFalse(vmm_ns.virtual_memory_stats()["sticky_overflow_prop"])
            newton.eval_fk(model, s_v0.joint_q, s_v0.joint_qd, s_v0)
            vmm_ns.step(s_v0, s_v1, ctrl, contacts, 1.0 / 240.0)
            wp.synchronize()
            self.assertFalse(bool(np.any(vmm_ns.constraint_overflow.numpy())))
            _assert_finite_bitwise_equal(s_v1.body_q.numpy(), s_r1.body_q.numpy(), "next_step post-grow body_q")
        finally:
            vmm_ns.close()

        # 3. Prop-only partial auto capture -> replay overflow -> grow -> ack -> recapture -> parity.
        with _assert_no_mf_fallback_warning(self):
            vmm_cap = _make_vmm_solver(
                model,
                **common,
                virtual_memory_buffers=True,
                virtual_memory_growth="auto",
                virtual_memory_initial_rows=32,
                virtual_memory_min_worlds=0,
            )
        try:
            s_v0, s_v1 = model.state(), model.state()
            newton.eval_fk(model, s_v0.joint_q, s_v0.joint_qd, s_v0)
            with wp.ScopedCapture() as cap:
                vmm_cap.step(s_v0, s_v1, ctrl, contacts, 1.0 / 240.0)
            wp.capture_launch(cap.graph)
            wp.synchronize()
            self.assertTrue(vmm_cap.virtual_memory_stats()["sticky_overflow_prop"])
            del cap
            prep = vmm_cap.prepare_for_capture(margin_factor=1.5)
            self.assertGreaterEqual(prep["prop"]["mapped"], ref_p_cnt)
            self.assertTrue(vmm_cap.acknowledge_virtual_memory_overflow())
            vmm_cap.reset(s_v0)
            newton.eval_fk(model, s_v0.joint_q, s_v0.joint_qd, s_v0)
            with wp.ScopedCapture() as cap2:
                vmm_cap.step(s_v0, s_v1, ctrl, contacts, 1.0 / 240.0)
            wp.capture_launch(cap2.graph)
            wp.synchronize()
            del cap2
            self.assertFalse(bool(np.any(vmm_cap.constraint_overflow.numpy())))
            _assert_finite_bitwise_equal(s_v1.body_q.numpy(), s_r1.body_q.numpy(), "recaptured prop-only body_q")
        finally:
            vmm_cap.close()

        # 4. Prop-only sync capture refusal while partial, then full-mapping capture succeeds.
        with _assert_no_mf_fallback_warning(self):
            vmm_sync = _make_vmm_solver(
                model,
                **common,
                virtual_memory_buffers=True,
                virtual_memory_growth="sync",
                virtual_memory_initial_rows=32,
                virtual_memory_min_worlds=0,
            )
        try:
            s_v0, s_v1 = model.state(), model.state()
            newton.eval_fk(model, s_v0.joint_q, s_v0.joint_qd, s_v0)
            with self.assertRaisesRegex(RuntimeError, "ensure_virtual_memory_rows"):
                with wp.ScopedCapture():
                    vmm_sync.step(s_v0, s_v1, ctrl, contacts, 1.0 / 240.0)
            vmm_sync.ensure_virtual_memory_rows(full=True)
            self.assertEqual(vmm_sync._vmm_mapped_prop_rows, vmm_sync._propagation_max_constraints)
            with wp.ScopedCapture() as cap3:
                vmm_sync.step(s_v0, s_v1, ctrl, contacts, 1.0 / 240.0)
            wp.capture_launch(cap3.graph)
            wp.synchronize()
            del cap3
            _assert_finite_bitwise_equal(s_v1.body_q.numpy(), s_r1.body_q.numpy(), "sync full-mapped body_q")
        finally:
            vmm_sync.close()

        # 5. Fault-injected partial init rollback: 3rd CudaVmmBuffer fails -> first 2 closed cleanly.
        orig_vmm_buf = _vmm.CudaVmmBuffer
        created: list[_vmm.CudaVmmBuffer] = []

        def _failing_buf(*args, **kwargs):
            if len(created) == 2:
                raise RuntimeError("injected prop init failure")
            buf = orig_vmm_buf(*args, **kwargs)
            created.append(buf)
            return buf

        with mock.patch.object(_vmm, "CudaVmmBuffer", side_effect=_failing_buf):
            with _assert_no_mf_fallback_warning(self):
                with self.assertRaisesRegex(RuntimeError, "injected prop init failure"):
                    _make_vmm_solver(
                        model,
                        **common,
                        virtual_memory_buffers=True,
                        virtual_memory_initial_rows=32,
                        virtual_memory_min_worlds=0,
                    )
        self.assertEqual(len(created), 2)
        self.assertTrue(all(buf._closed for buf in created))

    def test_vmm_prop_replay_after_growth_clears_grown_rows(self):
        """4B-P2: a graph captured before propagation VMM growth clears every row a grown eager step filled."""
        model = _build_prop_only_scene(128, self.device)
        pipe = newton.CollisionPipeline(model, include_static_kinematic_pairs=False)
        ctrl = model.control()
        dt = 1.0 / 240.0
        common = {
            "articulated_contact_response": "propagation",
            "solve_mode": "colored",
            "articulation_constraint_max": 32,
            "free_body_constraint_max": 1504,
            "friction_anchor_beta": 0.0,
            "iterations": 4,
            "velocity_iterations": 0,
            "deterministic": wp.DeterministicMode.RUN_TO_RUN,
            "warn_constraint_overflow": False,
            "virtual_memory_buffers": True,
            "virtual_memory_growth": "auto",
            "virtual_memory_initial_rows": 32,
            "virtual_memory_min_worlds": 0,
        }

        def _clear_rows(solver):
            wp.launch(
                steel_kernels.clear_propagation_rows,
                dim=(solver._world_count, solver._propagation_max_constraints),
                inputs=[solver._propagation_constraint_count, solver._propagation_max_constraints],
                outputs=[
                    solver._propagation_impulses,
                    solver._propagation_J_a,
                    solver._propagation_J_b,
                    solver._propagation_MiJt_a,
                    solver._propagation_MiJt_b,
                    solver._propagation_row_contact,
                ],
                device=self.device,
            )

        def _nonzero_rows_past_count(solver) -> int:
            nonzero_rows = wp.zeros(1, dtype=wp.int32, device=self.device)
            wp.launch(
                _count_nonzero_rows_past_count,
                dim=(solver._world_count, solver._vmm_mapped_prop_rows),
                inputs=[
                    solver._propagation_constraint_count,
                    solver._propagation_impulses,
                    solver._propagation_J_a,
                    solver._propagation_J_b,
                    solver._propagation_MiJt_a,
                    solver._propagation_MiJt_b,
                ],
                outputs=[nonzero_rows],
                device=self.device,
            )
            return int(nonzero_rows.numpy()[0])

        # Load every kernel of this configuration before capturing on fresh solvers.
        with _assert_no_mf_fallback_warning(self):
            warm = _make_vmm_solver(model, **common)
        try:
            s0, s1 = model.state(), model.state()
            newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
            c_warm = pipe.contacts()
            pipe.collide(s0, c_warm)
            warm.step(s0, s1, ctrl, c_warm, dt)
            wp.synchronize()
        finally:
            warm.close()

        # The tested solver keeps whatever the replay leaves; the control solver clears the grown rows first.
        runs = []
        try:
            for _ in range(2):
                with _assert_no_mf_fallback_warning(self):
                    solver = _make_vmm_solver(model, **common)
                s0, s1 = model.state(), model.state()
                newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
                contacts = pipe.contacts()
                pipe.collide(s0, contacts)
                runs.append((solver, s0, s1, contacts))
            graphs = []
            for solver, s0, s1, contacts in runs:
                self.assertTrue(solver.virtual_memory_stats()["prop_vmm_enabled"])
                with wp.ScopedCapture() as cap:
                    solver.step(s0, s1, ctrl, contacts, dt)
                graphs.append(cap.graph)
                wp.capture_launch(cap.graph)
                wp.synchronize()
                self.assertEqual(solver._vmm_mapped_prop_rows, 32)
                solver.step(s0, s1, ctrl, contacts, dt)
                wp.synchronize()
                self.assertGreater(solver._vmm_mapped_prop_rows, 32)
                self.assertGreater(int(np.max(solver._propagation_constraint_count.numpy())), 32)
            (tested, t0, t1, c_tested), (control, k0, k1, c_control) = runs
            _clear_rows(control)
            for graph in graphs:
                wp.capture_launch(graph)
            wp.synchronize()
            for solver, *_ in runs:
                self.assertLessEqual(int(np.max(solver._propagation_constraint_count.numpy())), 32)
            self.assertEqual(_nonzero_rows_past_count(control), 0)
            stale_rows = _nonzero_rows_past_count(tested)

            tested.step(t0, t1, ctrl, c_tested, dt)
            control.step(k0, k1, ctrl, c_control, dt)
            wp.synchronize()
            next_step_matches = all(
                np.array_equal(getattr(t1, name).numpy().view(np.uint8), getattr(k1, name).numpy().view(np.uint8))
                for name in ("body_q", "body_qd")
            )
            self.assertEqual(
                stale_rows, 0, f"replay left nonzero rows past the count; next step matches: {next_step_matches}"
            )
            for name in ("body_q", "body_qd"):
                a, b = getattr(t1, name).numpy(), getattr(k1, name).numpy()
                self.assertTrue(np.all(np.isfinite(a)), name)
                np.testing.assert_array_equal(a.view(np.uint8), b.view(np.uint8), err_msg=name)
        finally:
            for solver, *_ in runs:
                solver.close()

    def test_vmm_prop_whole_group_rejection_connects_and_status(self):
        """4B-P2: 0-row/3-row/overflowing worlds, connect-only eager & overflow, unit_max<rows exclusion, and hard vs mapping status."""
        worlds = 128
        cfg = newton.ModelBuilder.ShapeConfig(mu=0.5)
        b = newton.ModelBuilder()
        SolverSteel.register_custom_attributes(b)
        for w_idx in range(worlds):
            b.begin_world()
            # 1-link articulation in the air (no contacts).
            l0 = b.add_link(xform=wp.transform((0.0, 0.0, 2.0), wp.quat_identity()))
            j0 = b.add_joint_prismatic(-1, l0, axis=(0.0, 0.0, 1.0))
            b.add_articulation([j0])
            if w_idx == 0:
                pass  # 0-row empty world
            elif w_idx == 1:
                # 1 sphere on ground -> exactly 3 propagation rows (normal + 2 friction).
                fb = b.add_body(xform=wp.transform((0.3, 0.0, 0.049), wp.quat_identity()))
                b.add_shape_sphere(fb, radius=0.05, cfg=cfg)
            elif w_idx == 2:
                # 6 boxes on ground -> > 32 rows (overflows 32-row mapping).
                for k in range(6):
                    fb = b.add_body(xform=wp.transform((0.25 * (k + 1), 0.0, 0.049), wp.quat_identity()))
                    b.add_shape_box(fb, hx=0.05, hy=0.05, hz=0.05, cfg=cfg)
            b.add_ground_plane(cfg=cfg)
            b.end_world()
        model = b.finalize(device=self.device)
        pipe = newton.CollisionPipeline(model, include_static_kinematic_pairs=False)
        contacts = pipe.contacts()
        s0, s1, ctrl = model.state(), model.state(), model.control()
        newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
        pipe.collide(s0, contacts)

        # 1. Exact finalization min(raw, first_rejected, cap) across 0-row, 3-row, and overflowing worlds (unordered & ordered).
        for det in (None, wp.DeterministicMode.RUN_TO_RUN):
            with _assert_no_mf_fallback_warning(self):
                vmm = _make_vmm_solver(
                    model,
                    articulated_contact_response="propagation",
                    solve_mode="colored",
                    articulation_constraint_max=256,
                    free_body_constraint_max=1280,
                    friction_anchor_beta=0.0,
                    iterations=2,
                    velocity_iterations=0,
                    deterministic=det,
                    warn_constraint_overflow=False,
                    virtual_memory_buffers=True,
                    virtual_memory_growth="next_step",
                    virtual_memory_initial_rows=32,
                    virtual_memory_min_worlds=0,
                )
            try:
                self.assertTrue(vmm.virtual_memory_stats()["prop_vmm_enabled"])
                vmm.step(s0, s1, ctrl, contacts, 1.0 / 240.0)
                wp.synchronize()
                cnt = vmm._propagation_constraint_count.numpy()
                self.assertEqual(int(cnt[0]), 0, f"Empty world must finalize to 0 ({det})")
                self.assertEqual(int(cnt[1]), 3, f"3-row world must finalize to 3 ({det})")
                self.assertGreater(int(cnt[2]), 0)
                self.assertLessEqual(int(cnt[2]), 32)
                # Verify sum(accepted unit widths) == finalized _propagation_constraint_count[w] after recoloring.
                entries = PROPAGATION_COLOR_TAIL + 2
                offs = vmm._color_world_offsets.numpy().reshape(worlds, entries)
                u_len = vmm._color_unit_len.numpy().reshape(worlds, vmm._propagation_unit_max)
                for w_chk in (0, 1, 2):
                    n_units = int(offs[w_chk, -1])
                    self.assertEqual(int(np.sum(u_len[w_chk, :n_units])), int(cnt[w_chk]))
                # Verify mapping-only loss sets _OVERFLOW_CAUSE_VMM_PROP and NOT _OVERFLOW_CAUSE_PROPAGATION.
                ovf = vmm.constraint_overflow.numpy()
                self.assertFalse(bool(ovf[0]))
                self.assertFalse(bool(ovf[1]))
                self.assertTrue(bool(ovf[2]))
                causes = vmm._overflow_causes.numpy()
                self.assertEqual(int(causes[2, int(_OVERFLOW_CAUSE_VMM_PROP)]), 1)
                self.assertEqual(int(causes[2, int(_OVERFLOW_CAUSE_PROPAGATION)]), 0)
            finally:
                vmm.close()

        # 2. Colored tight unit_max < rows exclusion (propagation_contact_max=16 < 1536).
        with _assert_no_mf_fallback_warning(self):
            vmm_tight = _make_vmm_solver(
                model,
                articulated_contact_response="propagation",
                solve_mode="colored",
                articulation_constraint_max=256,
                free_body_constraint_max=1280,
                propagation_contact_max=16,
                friction_anchor_beta=0.0,
                virtual_memory_buffers=True,
                virtual_memory_initial_rows=32,
                virtual_memory_min_worlds=0,
            )
        try:
            self.assertFalse(vmm_tight.virtual_memory_stats()["prop_vmm_enabled"])
        finally:
            vmm_tight.close()

        # 3. Connect-only no-contact eager growth + connect overflow with atomic full-width dropped rows.
        b_c = newton.ModelBuilder()
        SolverSteel.register_custom_attributes(b_c)
        for w_idx in range(worlds):
            b_c.begin_world()
            n_conn = (
                9 if w_idx == 0 else 1
            )  # mix of BALL (3 rows) & FIXED (6 rows): 5*3 + 4*6 = 39 > 32 rows in world 0
            for k in range(n_conn):
                x_k = 0.25 * k
                la = b_c.add_link(xform=wp.transform((x_k, 0.0, 1.0), wp.quat_identity()))
                lb = b_c.add_link(xform=wp.transform((x_k, 0.1, 1.0), wp.quat_identity()))
                b_c.add_shape_box(la, hx=0.05, hy=0.05, hz=0.05, cfg=cfg)
                b_c.add_shape_box(lb, hx=0.05, hy=0.05, hz=0.05, cfg=cfg)
                ja = b_c.add_joint_prismatic(-1, la, axis=(1.0, 0.0, 0.0))
                jb = b_c.add_joint_revolute(la, lb, axis=(0.0, 0.0, 1.0))
                b_c.add_articulation([ja, jb])
                if k % 2 == 0:
                    b_c.add_joint_ball(-1, lb)
                else:
                    b_c.add_joint_fixed(-1, lb)
            b_c.end_world()
        m_c = b_c.finalize(device=self.device)
        sc0, sc1, ctrl_c = m_c.state(), m_c.state(), m_c.control()
        newton.eval_fk(m_c, sc0.joint_q, sc0.joint_qd, sc0)
        # Eager auto with contacts=None must grow before connect rows are written.
        with _assert_no_mf_fallback_warning(self):
            vmm_ce = _make_vmm_solver(
                m_c,
                articulated_contact_response="propagation",
                solve_mode="colored",
                articulation_constraint_max=256,
                free_body_constraint_max=1280,
                friction_anchor_beta=0.0,
                iterations=2,
                velocity_iterations=0,
                warn_constraint_overflow=False,
                virtual_memory_buffers=True,
                virtual_memory_growth="auto",
                virtual_memory_initial_rows=32,
                virtual_memory_min_worlds=0,
            )
        try:
            self.assertTrue(vmm_ce.virtual_memory_stats()["prop_vmm_enabled"])
            self.assertEqual(vmm_ce._vmm_mapped_prop_rows, 32)
            vmm_ce.step(sc0, sc1, ctrl_c, None, 1.0 / 240.0)
            wp.synchronize()
            self.assertGreater(vmm_ce._vmm_mapped_prop_rows, 32)
            self.assertFalse(bool(np.any(vmm_ce.constraint_overflow.numpy())))
        finally:
            vmm_ce.close()
        # next_step with contacts=None must clamp at 32 and record full dropped connect width (> 1).
        with _assert_no_mf_fallback_warning(self):
            vmm_cn = _make_vmm_solver(
                m_c,
                articulated_contact_response="propagation",
                solve_mode="colored",
                articulation_constraint_max=256,
                free_body_constraint_max=1280,
                friction_anchor_beta=0.0,
                iterations=2,
                velocity_iterations=0,
                warn_constraint_overflow=False,
                virtual_memory_buffers=True,
                virtual_memory_growth="next_step",
                virtual_memory_initial_rows=32,
                virtual_memory_min_worlds=0,
            )
        try:
            vmm_cn.step(sc0, sc1, ctrl_c, None, 1.0 / 240.0)
            wp.synchronize()
            raw0 = int(vmm_cn._propagation_slot_counter.numpy()[0])
            cnt0 = int(vmm_cn._propagation_constraint_count.numpy()[0])
            first_rej0 = int(vmm_cn._propagation_first_rejected_slot.numpy()[0])
            dropped0 = int(vmm_cn._row_dropped_propagation.numpy()[0])
            self.assertEqual(raw0, 39)
            self.assertIn(cnt0, (27, 30), f"Expected whole-closure prefix 27 or 30, got {cnt0}")
            self.assertEqual(cnt0, first_rej0)
            self.assertEqual(dropped0, 39 - cnt0)
            # Verify accepted vs rejected closure virtual slots and disjoint prefix after recoloring.
            c_worlds = vmm_cn._connect_world.numpy()
            c_rows = vmm_cn._connect_rows.numpy()
            c_slots = vmm_cn._contact_slot.numpy()[
                vmm_cn._max_contacts_alloc : vmm_cn._max_contacts_alloc + vmm_cn._connect_count
            ]
            w0_mask = c_worlds == 0
            w0_slots = c_slots[w0_mask]
            w0_rows = c_rows[w0_mask]
            neg_slots = w0_slots[w0_slots < 0]
            self.assertGreater(len(neg_slots), 0, "Expected rejected closures to carry negative virtual slots")
            self.assertTrue(
                np.all(neg_slots == -1), f"Expected all negative virtual slots to equal -1, got {neg_slots}"
            )
            acc_intervals = sorted((int(s), int(s + r)) for s, r in zip(w0_slots, w0_rows, strict=True) if s >= 0)
            self.assertEqual(sum(hi - lo for lo, hi in acc_intervals), cnt0)
            for idx_i, (lo, hi) in enumerate(acc_intervals):
                self.assertLessEqual(hi, cnt0)
                if idx_i > 0:
                    self.assertGreaterEqual(lo, acc_intervals[idx_i - 1][1])
            entries = PROPAGATION_COLOR_TAIL + 2
            offs_c = vmm_cn._color_world_offsets.numpy().reshape(worlds, entries)
            ulen_c = vmm_cn._color_unit_len.numpy().reshape(worlds, vmm_cn._propagation_unit_max)
            self.assertEqual(int(np.sum(ulen_c[0, : int(offs_c[0, -1])])), cnt0)
            self.assertTrue(bool(vmm_cn.constraint_overflow.numpy()[0]))
            self.assertEqual(int(vmm_cn._overflow_causes.numpy()[0, int(_OVERFLOW_CAUSE_VMM_PROP)]), 1)
            self.assertEqual(int(vmm_cn._overflow_causes.numpy()[0, int(_OVERFLOW_CAUSE_PROPAGATION)]), 0)
        finally:
            vmm_cn.close()

        # 4. Mixed contacts + connects in both unordered (None) and ordered (RUN_TO_RUN) modes, plus default-off hard
        # connect overflow (contacts + connects > _propagation_max_constraints) verifying atomic whole-closure truncation
        # and warning slot 3.
        b_mc = newton.ModelBuilder()
        SolverSteel.register_custom_attributes(b_mc)
        for w_idx in range(worlds):
            b_mc.begin_world()
            n_conn = 5 if w_idx == 0 else 1
            for k in range(n_conn):
                x_k = 0.35 * k
                la = b_mc.add_link(xform=wp.transform((x_k, 0.0, 0.049), wp.quat_identity()))
                lb = b_mc.add_link(xform=wp.transform((x_k, 0.12, 0.25), wp.quat_identity()))
                b_mc.add_shape_box(la, hx=0.05, hy=0.05, hz=0.05, cfg=cfg)
                b_mc.add_shape_box(lb, hx=0.05, hy=0.05, hz=0.05, cfg=cfg)
                ja = b_mc.add_joint_prismatic(-1, la, axis=(1.0, 0.0, 0.0))
                jb = b_mc.add_joint_revolute(la, lb, axis=(0.0, 0.0, 1.0))
                b_mc.add_articulation([ja, jb])
                if k % 2 == 0:
                    b_mc.add_joint_ball(-1, lb)
                else:
                    b_mc.add_joint_fixed(-1, lb)
            if w_idx == 0:
                for k in range(3):
                    fb = b_mc.add_body(xform=wp.transform((0.3 * k, -0.4, 0.049), wp.quat_identity()))
                    b_mc.add_shape_box(fb, hx=0.05, hy=0.05, hz=0.05, cfg=cfg)
            b_mc.add_ground_plane(cfg=cfg)
            b_mc.end_world()
        m_mc = b_mc.finalize(device=self.device)
        p_mc = newton.CollisionPipeline(m_mc, include_static_kinematic_pairs=False)
        c_mc = p_mc.contacts()
        smc0, smc1, ctrl_mc = m_mc.state(), m_mc.state(), m_mc.control()
        newton.eval_fk(m_mc, smc0.joint_q, smc0.joint_qd, smc0)
        p_mc.collide(smc0, c_mc)
        for det in (None, wp.DeterministicMode.RUN_TO_RUN):
            with _assert_no_mf_fallback_warning(self):
                vmm_mc = _make_vmm_solver(
                    m_mc,
                    articulated_contact_response="propagation",
                    solve_mode="colored",
                    articulation_constraint_max=256,
                    free_body_constraint_max=1280,
                    friction_anchor_beta=0.0,
                    iterations=2,
                    velocity_iterations=0,
                    deterministic=det,
                    warn_constraint_overflow=False,
                    virtual_memory_buffers=True,
                    virtual_memory_growth="next_step",
                    virtual_memory_initial_rows=32,
                    virtual_memory_min_worlds=0,
                )
            try:
                vmm_mc.step(smc0, smc1, ctrl_mc, c_mc, 1.0 / 240.0)
                wp.synchronize()
                raw_mc = int(vmm_mc._propagation_slot_counter.numpy()[0])
                cnt_mc = int(vmm_mc._propagation_constraint_count.numpy()[0])
                frej_mc = int(vmm_mc._propagation_first_rejected_slot.numpy()[0])
                self.assertGreater(raw_mc, 32)
                self.assertEqual(cnt_mc, min(raw_mc, frej_mc, 32))
                entries = PROPAGATION_COLOR_TAIL + 2
                offs_mc = vmm_mc._color_world_offsets.numpy().reshape(worlds, entries)
                ulen_mc = vmm_mc._color_unit_len.numpy().reshape(worlds, vmm_mc._propagation_unit_max)
                self.assertEqual(int(np.sum(ulen_mc[0, : int(offs_mc[0, -1])])), cnt_mc)
            finally:
                vmm_mc.close()

        # Default-off hard overflow when contacts + connects exceed _propagation_max_constraints.
        hard_mc = SolverSteel(
            m_mc,
            articulated_contact_response="propagation",
            solve_mode="colored",
            articulation_constraint_max=16,
            free_body_constraint_max=16,
            propagation_constraint_max=16,
            friction_anchor_beta=0.0,
            iterations=2,
            velocity_iterations=0,
            warn_constraint_overflow=True,
            virtual_memory_buffers=False,
        )
        hard_mc.step(smc0, smc1, ctrl_mc, c_mc, 1.0 / 240.0)
        wp.synchronize()
        hcap = hard_mc._propagation_max_constraints
        hraw0 = int(hard_mc._propagation_slot_counter.numpy()[0])
        hcnt0 = int(hard_mc._propagation_constraint_count.numpy()[0])
        hfrej0 = int(hard_mc._propagation_first_rejected_slot.numpy()[0])
        self.assertGreater(hraw0, hcap)
        self.assertEqual(hcnt0, min(hraw0, hfrej0, hcap))
        self.assertEqual(int(hard_mc._row_dropped_propagation.numpy()[0]), hraw0 - hcnt0)
        self.assertEqual(int(hard_mc._row_overflow_warning_emitted.numpy()[3]), 1)
        self.assertEqual(int(hard_mc._overflow_causes.numpy()[0, int(_OVERFLOW_CAUSE_PROPAGATION)]), 1)
        self.assertEqual(int(hard_mc._overflow_causes.numpy()[0, int(_OVERFLOW_CAUSE_VMM_PROP)]), 0)
        with self.assertRaisesRegex(RuntimeError, "raise propagation_constraint_max"):
            hard_mc.check_constraint_capacity()

        # 6. Direct status & sticky matrix: hard-only, mapping-only, and simultaneous hard+mapping across world 0
        # (with/without responding global mirroring) and nonzero world 1, including warning slot 3 and vmm_record_mf_overflow.
        zero2 = wp.zeros((2,), dtype=wp.int32, device=self.device)
        zero3 = wp.zeros((3,), dtype=wp.int32, device=self.device)
        zero1 = wp.zeros((1,), dtype=wp.int32, device=self.device)
        for (
            case_name,
            raw_p,
            drop_p,
            hard_cap,
            mapped_cap,
            resp_global,
            exp_hard,
            exp_vmm,
            exp_warn3,
            exp_sdem,
            exp_sovf,
        ) in (
            ("hard_only_w0_glob", [40, 4], [8, 0], 32, 32, 1, True, False, 1, 32, 0),
            ("hard_only_w0_noglob", [40, 4], [8, 0], 32, 32, 0, True, False, 1, 32, 0),
            ("map_only_w0_glob", [24, 4], [8, 0], 32, 16, 1, False, True, 0, 24, 1),
            ("simul_hard_map_w1", [4, 40], [0, 24], 32, 16, 1, True, True, 1, 32, 1),
        ):
            p_raw = wp.array(raw_p, dtype=wp.int32, device=self.device)
            p_drop = wp.array(drop_p, dtype=wp.int32, device=self.device)
            drop_all = wp.array([[0, 0], [0, 0], drop_p], dtype=wp.int32, device=self.device)
            ovf = wp.zeros((3,), dtype=wp.bool, device=self.device)
            causes = wp.zeros((3, _OVERFLOW_CAUSE_COUNT), dtype=wp.int32, device=self.device)
            warn_emit = wp.zeros((5,), dtype=wp.int32, device=self.device)
            s_demand = wp.zeros((1,), dtype=wp.int32, device=self.device)
            s_ovf = wp.zeros((1,), dtype=wp.int32, device=self.device)
            wp.launch(
                _finalize_constraint_status,
                dim=3,
                inputs=[
                    zero2,
                    zero2,
                    p_raw,
                    drop_all,
                    zero3,
                    zero1,
                    zero1,
                    32,
                    32,
                    32,
                    32,
                    hard_cap,
                    mapped_cap,
                    64,
                    64,
                    64,
                    resp_global,
                    ovf,
                    causes,
                ],
                device=self.device,
            )
            wp.launch(
                _warn_constraint_row_overflow,
                dim=3,
                inputs=[
                    zero2,
                    zero2,
                    32,
                    zero2,
                    zero2,
                    32,
                    0,
                    p_raw,
                    p_drop,
                    hard_cap,
                    1,
                    zero3,
                    0,
                    warn_emit,
                ],
                device=self.device,
            )
            wp.launch(
                steel_kernels.vmm_record_mf_overflow,
                dim=2,
                inputs=[p_raw, p_drop, mapped_cap, hard_cap, s_demand, s_ovf],
                device=self.device,
            )
            wp.synchronize()
            ovf_np = ovf.numpy()
            causes_np = causes.numpy()
            w_idx = 1 if case_name.endswith("w1") else 0
            self.assertTrue(bool(ovf_np[w_idx]), case_name)
            self.assertEqual(bool(ovf_np[2]), bool(resp_global and w_idx == 0), case_name)
            self.assertEqual(bool(causes_np[w_idx, int(_OVERFLOW_CAUSE_PROPAGATION)]), exp_hard, case_name)
            self.assertEqual(bool(causes_np[w_idx, int(_OVERFLOW_CAUSE_VMM_PROP)]), exp_vmm, case_name)
            self.assertEqual(int(warn_emit.numpy()[3]), exp_warn3, case_name)
            self.assertEqual(int(s_demand.numpy()[0]), exp_sdem, case_name)
            self.assertEqual(int(s_ovf.numpy()[0]), exp_sovf, case_name)

    def test_vmm_prop_all_native_kernel_variants(self):
        """4B-P2: all 7 native propagation kernel families (reference, packed, staged, prefetched+torsion, block float2, serial+torsion, serial_units) with both layouts in one process."""

        def _assert_finite_bitwise_equal(a: np.ndarray, b: np.ndarray, label: str = "") -> None:
            self.assertEqual(a.dtype, b.dtype, label)
            self.assertEqual(a.shape, b.shape, label)
            self.assertTrue(np.all(np.isfinite(a)), f"non-finite a ({label})")
            self.assertTrue(np.all(np.isfinite(b)), f"non-finite b ({label})")
            np.testing.assert_array_equal(a.view(np.uint8), b.view(np.uint8), err_msg=label)

        # Distinguishable worlds (different box counts & initial heights) with 128 worlds * 1536 rows -> >= 4 MiB.
        worlds = 128
        cfg = newton.ModelBuilder.ShapeConfig(mu=0.5)
        attrs = {"steel:min_torsional_patch_radius": 0.04}
        for use_torsion, variants in (
            (
                False,
                [
                    ("colored_ref", "colored", {"colored_prefetch": False, "colored_straight_line": False}),
                    ("colored_packed", "colored", {"colored_packed": True, "colored_prefetch": True}),
                    ("colored_default", "colored", {}),
                    ("serial_units", "serial", {"propagation_serial_units": True}),
                ],
            ),
            (
                True,
                [
                    ("colored_torsion", "colored", {}),
                    ("serial_torsion", "serial", {}),
                ],
            ),
        ):
            b = newton.ModelBuilder()
            SolverSteel.register_custom_attributes(b)
            for w_idx in range(worlds):
                b.begin_world()
                l0 = b.add_link(xform=wp.transform((0.0, 0.0, 0.049), wp.quat_identity()))
                b.add_shape_box(
                    l0, hx=0.05, hy=0.05, hz=0.05, cfg=cfg, custom_attributes=attrs if use_torsion else None
                )
                j0 = b.add_joint_prismatic(-1, l0, axis=(0.0, 0.0, 1.0))
                b.add_articulation([j0])
                n_boxes = 2 + (w_idx % 3)
                for k in range(n_boxes):
                    fb = b.add_body(xform=wp.transform((0.25 * (k + 1), 0.0, 0.049), wp.quat_identity()))
                    b.add_shape_box(
                        fb, hx=0.05, hy=0.05, hz=0.05, cfg=cfg, custom_attributes=attrs if use_torsion else None
                    )
                b.add_ground_plane(cfg=cfg)
                b.end_world()
            model = b.finalize(device=self.device)
            model.shape_material_friction_mode.fill_(
                int(newton.ShapeFrictionMode.SLIDING_TORSIONAL if use_torsion else newton.ShapeFrictionMode.SLIDING)
            )
            pipe = newton.CollisionPipeline(model, include_static_kinematic_pairs=False)
            contacts = pipe.contacts()
            for name, solve_mode, ov in variants:
                common = {
                    "articulated_contact_response": "propagation",
                    "solve_mode": solve_mode,
                    "articulation_constraint_max": 256,
                    "free_body_constraint_max": 1280,
                    "contact_torsion_device": use_torsion,
                    "friction_anchor_beta": 0.0,
                    "iterations": 4,
                    "velocity_iterations": 0,
                    "deterministic": wp.DeterministicMode.RUN_TO_RUN,
                    "warn_constraint_overflow": False,
                }
                with kernel_overrides(ov):
                    ref = SolverSteel(model, **common, virtual_memory_buffers=False)
                with kernel_overrides(ov):
                    with _assert_no_mf_fallback_warning(self):
                        vmm = _make_vmm_solver(
                            model,
                            **common,
                            virtual_memory_buffers=True,
                            virtual_memory_initial_rows=32,
                            virtual_memory_min_worlds=0,
                        )
                try:
                    self.assertTrue(vmm.virtual_memory_stats()["prop_vmm_enabled"], f"{name}: prop VMM not enabled")
                    if name == "serial_units":
                        self.assertIsNotNone(vmm._pgs_solve_propagation_units_kernel, "serial_units kernel not built")
                    if name in ("colored_packed", "colored_staged"):
                        self.assertIsNotNone(vmm._color_unit_payload, f"{name}: payload pack not active")
                    s_r0, s_r1, ctrl = model.state(), model.state(), model.control()
                    s_v0, s_v1 = model.state(), model.state()
                    newton.eval_fk(model, s_r0.joint_q, s_r0.joint_qd, s_r0)
                    newton.eval_fk(model, s_v0.joint_q, s_v0.joint_qd, s_v0)
                    pipe.collide(s_r0, contacts)
                    ref.step(s_r0, s_r1, ctrl, contacts, 1.0 / 240.0)
                    vmm.step(s_v0, s_v1, ctrl, contacts, 1.0 / 240.0)
                    wp.synchronize()
                    _assert_finite_bitwise_equal(
                        vmm._propagation_impulses.numpy(), ref._propagation_impulses.numpy(), f"{name} pimp"
                    )
                    _assert_finite_bitwise_equal(s_v1.body_q.numpy(), s_r1.body_q.numpy(), f"{name} body_q")
                    _assert_finite_bitwise_equal(s_v1.body_qd.numpy(), s_r1.body_qd.numpy(), f"{name} body_qd")
                finally:
                    vmm.close()

        # Colored staged (world_count <= 16, cp.async shared-memory payload staging): 16 worlds * 12544 rows * 24B >= 4 MiB.
        b_stg = newton.ModelBuilder()
        SolverSteel.register_custom_attributes(b_stg)
        for w_idx in range(16):
            b_stg.begin_world()
            l0 = b_stg.add_link(xform=wp.transform((0.0, 0.0, 0.049), wp.quat_identity()))
            b_stg.add_shape_box(l0, hx=0.05, hy=0.05, hz=0.05, cfg=cfg)
            j0 = b_stg.add_joint_prismatic(-1, l0, axis=(0.0, 0.0, 1.0))
            b_stg.add_articulation([j0])
            for k in range(2 + (w_idx % 2)):
                fb = b_stg.add_body(xform=wp.transform((0.25 * (k + 1), 0.0, 0.049), wp.quat_identity()))
                b_stg.add_shape_box(fb, hx=0.05, hy=0.05, hz=0.05, cfg=cfg)
            b_stg.add_ground_plane(cfg=cfg)
            b_stg.end_world()
        m_stg = b_stg.finalize(device=self.device)
        p_stg = newton.CollisionPipeline(m_stg, include_static_kinematic_pairs=False)
        c_stg = p_stg.contacts()
        common_stg = {
            "articulated_contact_response": "propagation",
            "solve_mode": "colored",
            "articulation_constraint_max": 256,
            "free_body_constraint_max": 12288,
            "friction_anchor_beta": 0.0,
            "iterations": 3,
            "velocity_iterations": 0,
            "deterministic": wp.DeterministicMode.RUN_TO_RUN,
            "warn_constraint_overflow": False,
        }
        ov_stg = {"colored_staged": True, "colored_prefetch": True}
        with kernel_overrides(ov_stg):
            ref_stg = SolverSteel(m_stg, **common_stg, virtual_memory_buffers=False)
        with kernel_overrides(ov_stg):
            with _assert_no_mf_fallback_warning(self):
                vmm_stg = _make_vmm_solver(
                    m_stg,
                    **common_stg,
                    virtual_memory_buffers=True,
                    virtual_memory_initial_rows=32,
                    virtual_memory_min_worlds=0,
                )
        try:
            self.assertTrue(vmm_stg.virtual_memory_stats()["prop_vmm_enabled"])
            if int(wp.get_device(self.device).arch) >= 80:
                self.assertTrue(vmm_stg._colored_staged, "Expected colored_staged=True at world_count=16 on arch>=80")
                self.assertIsNotNone(vmm_stg._color_unit_payload)
            else:
                self.assertFalse(vmm_stg._colored_staged, "Expected fallback on arch<80 without cp.async")
            ss_r0, ss_r1, ctrl_s = m_stg.state(), m_stg.state(), m_stg.control()
            ss_v0, ss_v1 = m_stg.state(), m_stg.state()
            newton.eval_fk(m_stg, ss_r0.joint_q, ss_r0.joint_qd, ss_r0)
            newton.eval_fk(m_stg, ss_v0.joint_q, ss_v0.joint_qd, ss_v0)
            p_stg.collide(ss_r0, c_stg)
            ref_stg.step(ss_r0, ss_r1, ctrl_s, c_stg, 1.0 / 240.0)
            vmm_stg.step(ss_v0, ss_v1, ctrl_s, c_stg, 1.0 / 240.0)
            wp.synchronize()
            _assert_finite_bitwise_equal(
                vmm_stg._propagation_impulses.numpy(), ref_stg._propagation_impulses.numpy(), "colored_staged pimp"
            )
            _assert_finite_bitwise_equal(ss_v1.body_q.numpy(), ss_r1.body_q.numpy(), "colored_staged body_q")
            _assert_finite_bitwise_equal(ss_v1.body_qd.numpy(), ss_r1.body_qd.numpy(), "colored_staged body_qd")
        finally:
            vmm_stg.close()

        # Colored block (float2*) kernel: exceed warp staging shared-memory budget with many bodies per world.
        b_blk = newton.ModelBuilder()
        SolverSteel.register_custom_attributes(b_blk)
        tmpl_blk = newton.ModelBuilder()
        SolverSteel.register_custom_attributes(tmpl_blk)
        l0_blk = tmpl_blk.add_link(xform=wp.transform((0.0, 0.0, 0.049), wp.quat_identity()))
        tmpl_blk.add_shape_box(l0_blk, hx=0.05, hy=0.05, hz=0.05, cfg=cfg)
        j0_blk = tmpl_blk.add_joint_prismatic(-1, l0_blk, axis=(0.0, 0.0, 1.0))
        tmpl_blk.add_articulation([j0_blk])
        # 480 free bodies per world + colored_block_wide=False -> 484 * 2 * 48 = 46,464 > 45,056 -> selects block float2* kernel!
        for k in range(480):
            z = 0.049 if k < 4 else 1.5 + 0.2 * (k % 20)
            fb = tmpl_blk.add_body(xform=wp.transform((0.25 * (k % 24), 0.25 * (k // 24), z), wp.quat_identity()))
            tmpl_blk.add_shape_box(fb, hx=0.05, hy=0.05, hz=0.05, cfg=cfg)
        tmpl_blk.add_ground_plane(cfg=cfg)
        b_blk.replicate(tmpl_blk, copy_count=64, spacing=(12.0, 12.0, 0.0))
        m_blk = b_blk.finalize(device=self.device)
        p_blk = newton.CollisionPipeline(m_blk, include_static_kinematic_pairs=False)
        c_blk = p_blk.contacts()
        common_blk = {
            "articulated_contact_response": "propagation",
            "solve_mode": "colored",
            "articulation_constraint_max": 256,
            "free_body_constraint_max": 3072,
            "friction_anchor_beta": 0.0,
            "iterations": 3,
            "velocity_iterations": 0,
            "deterministic": wp.DeterministicMode.RUN_TO_RUN,
            "warn_constraint_overflow": False,
        }
        ov_blk = {"colored_block_wide": False}
        with kernel_overrides(ov_blk):
            ref_blk = SolverSteel(m_blk, **common_blk, virtual_memory_buffers=False)
        with kernel_overrides(ov_blk):
            with _assert_no_mf_fallback_warning(self):
                vmm_blk = _make_vmm_solver(
                    m_blk,
                    **common_blk,
                    virtual_memory_buffers=True,
                    virtual_memory_initial_rows=32,
                    virtual_memory_min_worlds=0,
                )
        try:
            self.assertTrue(vmm_blk.virtual_memory_stats()["prop_vmm_enabled"])
            self.assertIsNotNone(vmm_blk._pgs_solve_propagation_colored_block_kernel, "Expected block float2* kernel")
            # Direct stride verification: row-major (24, worlds*24, 4) vs dense (rows*24, 24, 4).
            self.assertEqual(vmm_blk._propagation_J_a.strides, (24, 64 * 24, 4))
            self.assertEqual(ref_blk._propagation_J_a.strides, (vmm_blk._propagation_max_constraints * 24, 24, 4))
            sb_r0, sb_r1, ctrl_b = m_blk.state(), m_blk.state(), m_blk.control()
            sb_v0, sb_v1 = m_blk.state(), m_blk.state()
            newton.eval_fk(m_blk, sb_r0.joint_q, sb_r0.joint_qd, sb_r0)
            newton.eval_fk(m_blk, sb_v0.joint_q, sb_v0.joint_qd, sb_v0)
            p_blk.collide(sb_r0, c_blk)
            ref_blk.step(sb_r0, sb_r1, ctrl_b, c_blk, 1.0 / 240.0)
            vmm_blk.step(sb_v0, sb_v1, ctrl_b, c_blk, 1.0 / 240.0)
            wp.synchronize()
            _assert_finite_bitwise_equal(
                vmm_blk._propagation_impulses.numpy(), ref_blk._propagation_impulses.numpy(), "colored_block pimp"
            )
            _assert_finite_bitwise_equal(sb_v1.body_q.numpy(), sb_r1.body_q.numpy(), "colored_block body_q")
            _assert_finite_bitwise_equal(sb_v1.body_qd.numpy(), sb_r1.body_qd.numpy(), "colored_block body_qd")
            # Fully back the propagation allocation before the wrong-layout negative control so old world-major
            # indexing cannot touch unmapped pages on any device granularity; verify correct replay parity first.
            vmm_blk.ensure_virtual_memory_rows(prop_rows=vmm_blk._propagation_max_constraints)
            self.assertEqual(vmm_blk._vmm_mapped_prop_rows, vmm_blk._propagation_max_constraints)
            sb_ok0, sb_ok1 = m_blk.state(), m_blk.state()
            newton.eval_fk(m_blk, sb_ok0.joint_q, sb_ok0.joint_qd, sb_ok0)
            vmm_blk.reset(sb_ok0)
            vmm_blk.step(sb_ok0, sb_ok1, ctrl_b, c_blk, 1.0 / 240.0)
            wp.synchronize()
            _assert_finite_bitwise_equal(
                vmm_blk._propagation_impulses.numpy(), ref_blk._propagation_impulses.numpy(), "colored_block full pimp"
            )
            orig_blk_k = vmm_blk._pgs_solve_propagation_colored_block_kernel
            vmm_blk._pgs_solve_propagation_colored_block_kernel = ref_blk._pgs_solve_propagation_colored_block_kernel
            try:
                sb_bad0, sb_bad1 = m_blk.state(), m_blk.state()
                newton.eval_fk(m_blk, sb_bad0.joint_q, sb_bad0.joint_qd, sb_bad0)
                vmm_blk.reset(sb_bad0)
                vmm_blk.step(sb_bad0, sb_bad1, ctrl_b, c_blk, 1.0 / 240.0)
                wp.synchronize()
                bad_imp = vmm_blk._propagation_impulses.numpy()
                self.assertTrue(np.all(np.isfinite(bad_imp)), "Negative control impulses must be finite")
                self.assertFalse(
                    np.array_equal(bad_imp, ref_blk._propagation_impulses.numpy()),
                    "Negative control: old world-major block kernel must not match dense on row-major VMM buffer",
                )
            finally:
                vmm_blk._pgs_solve_propagation_colored_block_kernel = orig_blk_k
        finally:
            vmm_blk.close()

    def test_vmm_prop_free_rigid_angular_boundary_fused_and_resilience(self):
        """4B-P2: live free-rigid rolling+spin discriminator, row==mapped-1 boundary + remap, latency_fused rebuild, and partial multi-pool growth failure."""

        def _assert_finite_bitwise_equal(a: np.ndarray, b: np.ndarray, label: str = "") -> None:
            self.assertEqual(a.dtype, b.dtype, label)
            self.assertEqual(a.shape, b.shape, label)
            self.assertTrue(np.all(np.isfinite(a)), f"non-finite a ({label})")
            self.assertTrue(np.all(np.isfinite(b)), f"non-finite b ({label})")
            np.testing.assert_array_equal(a.view(np.uint8), b.view(np.uint8), err_msg=label)

        # 1. Live _free_rigid_angular_rows (rolling + spin) discriminator on both serial and colored paths.
        worlds = 128
        cfg_ang = newton.ModelBuilder.ShapeConfig(mu=0.5, mu_torsional=0.2, mu_rolling=0.2)
        b_ang = newton.ModelBuilder()
        SolverSteel.register_custom_attributes(b_ang)
        for w_idx in range(worlds):
            b_ang.begin_world()
            l0 = b_ang.add_link(xform=wp.transform((0.0, 0.0, 2.0), wp.quat_identity()))
            b_ang.add_shape_box(
                l0,
                hx=0.05,
                hy=0.05,
                hz=0.05,
                cfg=cfg_ang,
                custom_attributes={"steel:min_torsional_patch_radius": 0.04},
            )
            j0 = b_ang.add_joint_prismatic(-1, l0, axis=(0.0, 0.0, 1.0))
            b_ang.add_articulation([j0])
            # 3 spheres on ground -> 3 * 6 = 18 rows, or 6 spheres -> 36 > 32 rows (forces growth from 32).
            n_sp = 6 if w_idx % 2 == 0 else 4
            for k in range(n_sp):
                fb = b_ang.add_body(xform=wp.transform((0.25 * (k + 1), 0.0, 0.049), wp.quat_identity()))
                b_ang.add_shape_sphere(fb, radius=0.05, cfg=cfg_ang)
            b_ang.add_ground_plane(cfg=cfg_ang)
            b_ang.end_world()
        m_ang = b_ang.finalize(device=self.device)
        # Set SLIDING_TORSIONAL_ROLLING on spheres and articulated box (with min_torsional_patch_radius & articulated_rolling_friction=True).
        stypes_ang = m_ang.shape_type.numpy()
        fmodes_ang = np.where(
            np.isin(stypes_ang, [int(newton.GeoType.SPHERE), int(newton.GeoType.BOX)]),
            int(newton.ShapeFrictionMode.SLIDING_TORSIONAL_ROLLING),
            int(newton.ShapeFrictionMode.SLIDING),
        ).astype(np.int32)
        wp.copy(m_ang.shape_material_friction_mode, wp.array(fmodes_ang, dtype=wp.int32, device=self.device))
        p_ang = newton.CollisionPipeline(m_ang, include_static_kinematic_pairs=False)
        c_ang = p_ang.contacts()
        for solve_mode in ("serial", "colored"):
            common_ang = {
                "articulated_contact_response": "propagation",
                "solve_mode": solve_mode,
                "articulated_rolling_friction": True,
                "contact_torsion_device": True,
                "articulation_constraint_max": 32,
                "free_body_constraint_max": 1504,
                "friction_anchor_beta": 0.0,
                "iterations": 6,
                "velocity_iterations": 0,
                "deterministic": wp.DeterministicMode.RUN_TO_RUN,
                "warn_constraint_overflow": False,
            }
            ref_a = SolverSteel(m_ang, **common_ang, virtual_memory_buffers=False)
            with _assert_no_mf_fallback_warning(self):
                vmm_a = _make_vmm_solver(
                    m_ang,
                    **common_ang,
                    virtual_memory_buffers=True,
                    virtual_memory_initial_rows=32,
                    virtual_memory_min_worlds=0,
                )
            try:
                self.assertTrue(vmm_a._free_rigid_angular_rows)
                self.assertTrue(vmm_a.virtual_memory_stats()["prop_vmm_enabled"])
                s_r0, s_r1, ctrl_a = m_ang.state(), m_ang.state(), m_ang.control()
                s_v0, s_v1 = m_ang.state(), m_ang.state()
                # Distinguishable per-world rolling (wx/wy) and spin (wz) angular velocities + downward press.
                qd_np = np.zeros_like(s_r0.joint_qd.numpy())
                qd_np[1:] = 3.0  # angular & linear DOFs nonzero across worlds
                for idx_q in range(len(qd_np)):
                    if idx_q % 7 == 0:
                        qd_np[idx_q] = 0.0
                    elif idx_q % 7 == 3:
                        qd_np[idx_q] = -0.5
                    else:
                        qd_np[idx_q] = 2.0 + 0.1 * (idx_q % 13)
                s_r0.joint_qd = wp.array(qd_np, dtype=wp.float32, device=self.device)
                s_v0.joint_qd = wp.array(qd_np, dtype=wp.float32, device=self.device)
                newton.eval_fk(m_ang, s_r0.joint_q, s_r0.joint_qd, s_r0)
                newton.eval_fk(m_ang, s_v0.joint_q, s_v0.joint_qd, s_v0)
                p_ang.collide(s_r0, c_ang)
                ref_a.step(s_r0, s_r1, ctrl_a, c_ang, 1.0 / 240.0)
                vmm_a.step(s_v0, s_v1, ctrl_a, c_ang, 1.0 / 240.0)
                wp.synchronize()
                self.assertGreater(vmm_a._vmm_mapped_prop_rows, 32)
                cnt0 = int(vmm_a._propagation_constraint_count.numpy()[0])
                rt0 = vmm_a._propagation_row_type.numpy()[0, :cnt0]
                imp0 = vmm_a._propagation_impulses.numpy()[0, :cnt0]
                roll_mask = rt0 == int(PGS_CONSTRAINT_TYPE_CONTACT_ROLLING)
                spin_mask = rt0 == int(PGS_CONSTRAINT_TYPE_CONTACT_SPIN)
                self.assertTrue(np.any(roll_mask), f"{solve_mode}: missing live ROLLING rows")
                self.assertTrue(np.any(spin_mask), f"{solve_mode}: missing live SPIN rows")
                self.assertGreater(float(np.max(np.abs(imp0[roll_mask]))), 0.0, f"{solve_mode}: zero rolling response")
                self.assertGreater(float(np.max(np.abs(imp0[spin_mask]))), 0.0, f"{solve_mode}: zero spin response")
                _assert_finite_bitwise_equal(
                    vmm_a._propagation_impulses.numpy(), ref_a._propagation_impulses.numpy(), f"fra {solve_mode} pimp"
                )
                _assert_finite_bitwise_equal(s_v1.body_q.numpy(), s_r1.body_q.numpy(), f"fra {solve_mode} body_q")
                _assert_finite_bitwise_equal(s_v1.body_qd.numpy(), s_r1.body_qd.numpy(), f"fra {solve_mode} body_qd")
            finally:
                vmm_a.close()

        # 2. Exact boundary row == mapped - 1 (32 rows with mapped == 32 < hard_max) + eager growth + latency_fused.
        w_f = min(64, int(wp.get_device(self.device).sm_count))
        # Clear 4 MiB per prop buffer: w_f * prop_rows * 24 >= 4 MiB.
        prop_hard = max(3072, ((4 * 1024 * 1024 + (w_f * 24 - 1)) // (w_f * 24) + 31) // 32 * 32)
        cfg_b = newton.ModelBuilder.ShapeConfig(mu=0.5)
        b_bnd = newton.ModelBuilder()
        SolverSteel.register_custom_attributes(b_bnd)
        tmpl_bnd = newton.ModelBuilder()
        SolverSteel.register_custom_attributes(tmpl_bnd)
        # Keep articulated link above ground so only the 12 spheres contribute contacts:
        # 10 spheres at z=0.045 (penetrating -> 3 rows each = 30) + 2 at z=0.080 (positive gap within rigid_gap -> 1 row each = 2).
        l0 = tmpl_bnd.add_link(xform=wp.transform((0.0, 0.0, 2.0), wp.quat_identity()))
        tmpl_bnd.add_shape_box(l0, hx=0.05, hy=0.05, hz=0.05, cfg=cfg_b)
        j0 = tmpl_bnd.add_joint_prismatic(
            -1, l0, parent_xform=wp.transform((0.0, 0.0, 2.0), wp.quat_identity()), axis=(0.0, 0.0, 1.0)
        )
        tmpl_bnd.add_articulation([j0])
        for k in range(10):
            fb = tmpl_bnd.add_body(xform=wp.transform((0.5 * (k + 1), 0.0, 0.045), wp.quat_identity()))
            tmpl_bnd.add_shape_sphere(fb, radius=0.05, cfg=cfg_b)
        for k in range(2):
            fb = tmpl_bnd.add_body(xform=wp.transform((0.5 * (k + 1), 0.6, 0.080), wp.quat_identity()))
            tmpl_bnd.add_shape_sphere(fb, radius=0.05, cfg=cfg_b)
        tmpl_bnd.add_ground_plane(cfg=cfg_b)
        b_bnd.replicate(tmpl_bnd, copy_count=w_f, spacing=(8.0, 8.0, 0.0))
        m_bnd = b_bnd.finalize(device=self.device)
        p_bnd = newton.CollisionPipeline(m_bnd, include_static_kinematic_pairs=False)
        c_bnd = p_bnd.contacts()
        common_lf = {
            "articulated_contact_response": "propagation",
            "solve_mode": "colored",
            "articulation_constraint_max": 32,
            "free_body_constraint_max": prop_hard - 32,
            "contact_friction_gap_max": 0.0,
            "nesterov_momentum": False,
            "friction_anchor_beta": 0.0,
            "iterations": 4,
            "velocity_iterations": 0,
            "deterministic": wp.DeterministicMode.RUN_TO_RUN,
            "warn_constraint_overflow": False,
        }
        ref_lf = SolverSteel(m_bnd, **common_lf, virtual_memory_buffers=False)
        with _assert_no_mf_fallback_warning(self):
            vmm_lf = _make_vmm_solver(
                m_bnd,
                **common_lf,
                virtual_memory_buffers=True,
                virtual_memory_growth="next_step",
                virtual_memory_initial_rows=32,
                virtual_memory_min_worlds=0,
                virtual_memory_patch_min_worlds=10**6,
            )
        try:
            self.assertTrue(vmm_lf.virtual_memory_stats()["prop_vmm_enabled"])
            self.assertTrue(vmm_lf._latency_fused, "Expected latency_fused rebuild with prop_row_major=True")
            self.assertIsNone(vmm_lf._propagation_block_branch)
            self.assertEqual(vmm_lf._vmm_mapped_prop_rows, 32)
            self.assertLess(vmm_lf._vmm_mapped_prop_rows, prop_hard)
            sl_r0, sl_r1, ctrl_l = m_bnd.state(), m_bnd.state(), m_bnd.control()
            sl_v0, sl_v1 = m_bnd.state(), m_bnd.state()
            newton.eval_fk(m_bnd, sl_r0.joint_q, sl_r0.joint_qd, sl_r0)
            newton.eval_fk(m_bnd, sl_v0.joint_q, sl_v0.joint_qd, sl_v0)
            p_bnd.collide(sl_r0, c_bnd)
            # Step 1: exact 32-row fit at logical mapped limit 32 (last accepted group ends at 32, no overflow).
            ref_lf.step(sl_r0, sl_r1, ctrl_l, c_bnd, 1.0 / 240.0)
            vmm_lf.step(sl_v0, sl_v1, ctrl_l, c_bnd, 1.0 / 240.0)
            wp.synchronize()
            self.assertEqual(vmm_lf._vmm_mapped_prop_rows, 32)
            self.assertEqual(int(vmm_lf._propagation_constraint_count.numpy()[0]), 32)
            self.assertFalse(bool(np.any(vmm_lf.constraint_overflow.numpy())))
            entries_b = PROPAGATION_COLOR_TAIL + 2
            offs_b = vmm_lf._color_world_offsets.numpy().reshape(w_f, entries_b)
            ucontact_b = vmm_lf._color_unit_contact.numpy().reshape(w_f, vmm_lf._propagation_unit_max)
            ulen_b = vmm_lf._color_unit_len.numpy().reshape(w_f, vmm_lf._propagation_unit_max)
            n_u0 = int(offs_b[0, -1])
            w0_starts = vmm_lf._contact_slot.numpy()[ucontact_b[0, :n_u0]]
            w0_lens = ulen_b[0, :n_u0]
            self.assertEqual(set(w0_lens.tolist()), {1, 3})
            self.assertEqual(int(np.max(w0_starts + w0_lens)), 32)
            _assert_finite_bitwise_equal(
                vmm_lf._propagation_impulses.numpy(), ref_lf._propagation_impulses.numpy(), "exact32 prop pimp"
            )
            _assert_finite_bitwise_equal(sl_v1.body_q.numpy(), sl_r1.body_q.numpy(), "exact32 prop body_q")
            _assert_finite_bitwise_equal(sl_v1.body_qd.numpy(), sl_r1.body_qd.numpy(), "exact32 prop body_qd")
            # Step 2: grow mapping past 32 and lower the 2 normal-only spheres to z=0.045 -> 12 * 3 = 36 rows.
            vmm_lf.ensure_virtual_memory_rows(prop_rows=64)
            self.assertEqual(vmm_lf._vmm_mapped_prop_rows, 64)
            self.assertLess(vmm_lf._vmm_mapped_prop_rows, prop_hard)
            sl_g0 = m_bnd.state()
            q_np = sl_r0.joint_q.numpy().copy()
            # Per world: 1 prismatic DOF + 12 free-body 7-DOF poses; lower the last 2 spheres' z from 0.080 to 0.045.
            q_per_w = len(q_np) // w_f
            for w_i in range(w_f):
                base_q = w_i * q_per_w
                q_np[base_q + 1 + 10 * 7 + 2] = 0.045
                q_np[base_q + 1 + 11 * 7 + 2] = 0.045
            sl_g0.joint_q = wp.array(q_np, dtype=wp.float32, device=self.device)
            sl_gv0 = m_bnd.state()
            sl_gv0.joint_q = wp.array(q_np, dtype=wp.float32, device=self.device)
            newton.eval_fk(m_bnd, sl_g0.joint_q, sl_g0.joint_qd, sl_g0)
            newton.eval_fk(m_bnd, sl_gv0.joint_q, sl_gv0.joint_qd, sl_gv0)
            p_bnd.collide(sl_g0, c_bnd)
            ref_lf.step(sl_g0, sl_r0, ctrl_l, c_bnd, 1.0 / 240.0)
            vmm_lf.step(sl_gv0, sl_v0, ctrl_l, c_bnd, 1.0 / 240.0)
            wp.synchronize()
            self.assertGreater(vmm_lf._vmm_mapped_prop_rows, 32)
            self.assertEqual(int(vmm_lf._propagation_constraint_count.numpy()[0]), 36)
            self.assertFalse(bool(np.any(vmm_lf.constraint_overflow.numpy())))
            _assert_finite_bitwise_equal(
                vmm_lf._propagation_impulses.numpy(), ref_lf._propagation_impulses.numpy(), "post-growth prop pimp"
            )
            _assert_finite_bitwise_equal(sl_v0.body_q.numpy(), sl_r0.body_q.numpy(), "post-growth prop body_q")
            _assert_finite_bitwise_equal(sl_v0.body_qd.numpy(), sl_r0.body_qd.numpy(), "post-growth prop body_qd")
        finally:
            vmm_lf.close()

        # 3. Solver-level growth failure injection: simultaneous dense + prop where dense succeeds and prop fails,
        # verifying generation reflects committed dense change, failed prop demand survives, and retry succeeds.
        b_res = newton.ModelBuilder()
        SolverSteel.register_custom_attributes(b_res)
        tmpl_res = newton.ModelBuilder()
        SolverSteel.register_custom_attributes(tmpl_res)
        for art_i in range(2):
            l0 = tmpl_res.add_link(xform=wp.transform((0.4 * art_i, 0.0, 0.20), wp.quat_identity()))
            l1 = tmpl_res.add_link(xform=wp.transform((0.4 * art_i, 0.0, 0.25), wp.quat_identity()))
            l2 = tmpl_res.add_link(xform=wp.transform((0.4 * art_i, 0.0, 0.28), wp.quat_identity()))
            l3 = tmpl_res.add_link(xform=wp.transform((0.4 * art_i, 0.0, 0.31), wp.quat_identity()))
            tmpl_res.add_shape_box(l0, hx=0.06, hy=0.06, hz=0.06, cfg=cfg_b)
            tmpl_res.add_shape_box(l3, hx=0.06, hy=0.06, hz=0.06, cfg=cfg_b)
            j0 = tmpl_res.add_joint_prismatic(
                -1, l0, parent_xform=wp.transform((0.4 * art_i, 0.0, 0.20), wp.quat_identity()), axis=(1.0, 0.0, 0.0)
            )
            j1 = tmpl_res.add_joint_revolute(l0, l1, axis=(0.0, 1.0, 0.0))
            j2 = tmpl_res.add_joint_revolute(l1, l2, axis=(0.0, 0.0, 1.0))
            j3 = tmpl_res.add_joint_prismatic(
                l2, l3, parent_xform=wp.transform((0.0, 0.0, 0.11), wp.quat_identity()), axis=(0.0, 0.0, 1.0)
            )
            tmpl_res.add_articulation([j0, j1, j2, j3])
        for k in range(4):
            fb = tmpl_res.add_body(xform=wp.transform((0.25 * (k + 1), 0.5, 0.049), wp.quat_identity()))
            tmpl_res.add_shape_box(fb, hx=0.05, hy=0.05, hz=0.05, cfg=cfg_b)
        tmpl_res.add_ground_plane(cfg=cfg_b)
        b_res.replicate(tmpl_res, copy_count=256, spacing=(3.0, 3.0, 0.0))
        m_res = b_res.finalize(device=self.device)
        p_res = newton.CollisionPipeline(m_res, include_static_kinematic_pairs=False)
        c_res = p_res.contacts()
        common_res = {
            "articulated_contact_response": "propagation",
            "solve_mode": "colored",
            "propagation_same_articulation_rows": False,
            "articulation_constraint_max": 512,
            "free_body_constraint_max": 512,
            "friction_anchor_beta": 0.0,
            "iterations": 3,
            "velocity_iterations": 0,
            "deterministic": wp.DeterministicMode.RUN_TO_RUN,
            "warn_constraint_overflow": False,
        }
        with _assert_no_mf_fallback_warning(self):
            vmm_res = _make_vmm_solver(
                m_res,
                **common_res,
                virtual_memory_buffers=True,
                virtual_memory_growth="next_step",
                virtual_memory_initial_rows=32,
                virtual_memory_min_worlds=0,
            )
        try:
            self.assertTrue(vmm_res.virtual_memory_stats()["dense_vmm_enabled"])
            self.assertTrue(vmm_res.virtual_memory_stats()["prop_vmm_enabled"])
            # Seed sticky demand > 32 for BOTH dense and prop, then fail prop growth once while dense commits.
            sr0, sr1, ctrl_r = m_res.state(), m_res.state(), m_res.control()
            newton.eval_fk(m_res, sr0.joint_q, sr0.joint_qd, sr0)
            p_res.collide(sr0, c_res)
            vmm_res.step(sr0, sr1, ctrl_r, c_res, 1.0 / 240.0)
            wp.synchronize()
            # Ensure both sticky demands > 32 (dense may be 24; inject sticky_demand_dense=64 to guarantee dual growth).
            vmm_res._vmm_dense_sticky_demand.fill_(64)
            vmm_res._vmm_prop_sticky_demand.fill_(96)
            gen0 = vmm_res.vmm_mapping_generation
            with mock.patch.object(
                vmm_res._vmm_prop_group,
                "ensure_mapped_elements",
                side_effect=RuntimeError("injected prop growth failure"),
            ):
                with self.assertRaisesRegex(RuntimeError, "injected prop growth failure"):
                    vmm_res.grow_virtual_memory()
            # Dense committed & bumped generation; prop stayed at 32 and its sticky demand survived!
            self.assertGreaterEqual(vmm_res._vmm_mapped_dense_rows, 64)
            self.assertEqual(vmm_res._vmm_mapped_prop_rows, 32)
            self.assertGreater(vmm_res.vmm_mapping_generation, gen0)
            self.assertEqual(int(vmm_res._vmm_prop_sticky_demand.numpy()[0]), 96)
            # Retry with dense already grown: prop now grows cleanly and clears sticky demand.
            gen1 = vmm_res.vmm_mapping_generation
            self.assertTrue(vmm_res.grow_virtual_memory())
            self.assertGreaterEqual(vmm_res._vmm_mapped_prop_rows, 96)
            self.assertGreater(vmm_res.vmm_mapping_generation, gen1)
            self.assertEqual(int(vmm_res._vmm_prop_sticky_demand.numpy()[0]), 0)
        finally:
            vmm_res.close()


class TestSolverSteelVmmFallbackWarning(unittest.TestCase):
    def test_propagation_warns_only_with_matrix_free_rows(self) -> None:
        """A propagation solver warns about the matrix-free VMM fallback only when it has matrix-free rows."""
        model = _build_box_stack_scene(4, boxes_per_world=1, device="cpu")
        with _assert_no_mf_fallback_warning(self):
            SolverSteel(model, articulated_contact_response="propagation", virtual_memory_buffers=True)
        model_vl = _build_box_stack_scene(4, boxes_per_world=1, device="cpu", velocity_limit=5.0)
        with self.assertWarnsRegex(NewtonWarning, "matrix-free VMM buffers falling back .*propagation response"):
            SolverSteel(model_vl, articulated_contact_response="propagation", virtual_memory_buffers=True)


if __name__ == "__main__":
    unittest.main()
