# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Unit and memcheck tests for Stage 3A shared core/vmm.py and whitelisted VMM Contacts."""

from __future__ import annotations

import unittest
import warnings
from unittest import mock

import numpy as np
import warp as wp

import newton
from newton import NewtonWarning
from newton._src.core import vmm as core_vmm
from newton._src.geometry.contact_sort import ContactSorter
from newton._src.sim.contacts import Contacts
from newton._src.solvers.steel import vmm as steel_vmm
from newton._src.solvers.steel._testing import current_kernel_overrides, kernel_overrides
from newton._src.solvers.steel.solver_steel import _OVERFLOW_CAUSE_CONTACT_VIEW, _OVERFLOW_CAUSE_CONTACTS
from newton.solvers import SolverBase, SolverFeatherstone, SolverSemiImplicit, SolverSteel, SolverXPBD
from newton.tests.steel._fixtures import printf_capture_is_reliable
from newton.tests.unittest_utils import StdOutCapture


def _make_vmm_contacts(*args, virtual_memory_initial_contacts=None, **kwargs):
    if virtual_memory_initial_contacts is not None:
        with core_vmm._override_vmm_initial_contacts(virtual_memory_initial_contacts):
            return Contacts(*args, **kwargs)
    return Contacts(*args, **kwargs)


def _make_vmm_pipeline(*args, virtual_memory_initial_contacts=None, **kwargs):
    if virtual_memory_initial_contacts is not None:
        with core_vmm._override_vmm_initial_contacts(virtual_memory_initial_contacts):
            return newton.CollisionPipeline(*args, **kwargs)
    return newton.CollisionPipeline(*args, **kwargs)


def _build_boxes_scene(num_worlds: int, boxes_per_world: int, *, z0: float = 0.04, device: str = "cuda:0"):
    tmpl = newton.ModelBuilder()
    for i in range(boxes_per_world):
        b = tmpl.add_body(xform=wp.transform((0.40 * i, 0.0, z0), wp.quat_identity()))
        tmpl.add_shape_box(b, hx=0.04, hy=0.04, hz=0.04)
    tmpl.add_ground_plane()
    builder = newton.ModelBuilder()
    builder.replicate(tmpl, copy_count=num_worlds, spacing=(2.0, 2.0, 0.0))
    return builder.finalize(device=device)


class TestCoreVmmAndContacts(unittest.TestCase):
    def setUp(self) -> None:
        wp.init()
        self.device = "cuda:0"
        if not wp.is_cuda_available() or not core_vmm.is_vmm_supported(wp.get_device(self.device)):
            self.skipTest("CUDA VMM not supported on this device")

    def test_core_vmm_import_and_steel_reexport(self) -> None:
        """newton._src.core.vmm is the canonical implementation and solvers/steel/vmm re-exports it."""
        self.assertIs(steel_vmm.CudaVmmBuffer, core_vmm.CudaVmmBuffer)
        self.assertIs(steel_vmm.CudaVmmBufferGroup, core_vmm.CudaVmmBufferGroup)
        self.assertIs(steel_vmm.is_vmm_supported, core_vmm.is_vmm_supported)
        self.assertIs(steel_vmm.is_stream_capturing, core_vmm.is_stream_capturing)
        self.assertFalse(core_vmm.is_vmm_supported(wp.get_device("cpu")))
        # Verify fill_resident_byte initializes resident pages cleanly.
        dev = wp.get_device(self.device)
        buf = core_vmm.CudaVmmBuffer(4 * 1024 * 1024, dev, init_byte=0x00)
        try:
            grp = core_vmm.CudaVmmBufferGroup(dev, [(buf, 4)])
            grp.ensure_mapped_elements(16)
            buf.fill_resident_byte(0xFF)
            wp.synchronize()
            arr = buf.view((16,), wp.int32).numpy()
            self.assertTrue(np.all(arr == -1))
        finally:
            buf.close()

    def test_vmm_contacts_exact_fill_batch_overflow_and_sticky_latch(self) -> None:
        """Exact fill and 9+4 batch overflow publish 0 contacts and latch saturation across clear()."""
        model = _build_boxes_scene(num_worlds=4, boxes_per_world=1, z0=0.04, device=self.device)
        # First measure exact dense contact count for this 4-box scene (4 boxes * 4 corners = 16 contacts).
        pipe_ref = newton.CollisionPipeline(model, include_static_kinematic_pairs=False, rigid_contact_max=256)
        c_ref = pipe_ref.contacts()
        state = model.state()
        pipe_ref.collide(state, c_ref)
        wp.synchronize()
        exact_n = int(c_ref.rigid_contact_count.numpy()[0])
        self.assertGreaterEqual(exact_n, 12)

        # Case A0: near-cap valid (active_capacity == exact_n + 1) -> accepts all exact_n contacts with saturated=False.
        pipe_near = _make_vmm_pipeline(
            model,
            include_static_kinematic_pairs=False,
            rigid_contact_max=256,
            virtual_memory_contacts=True,
            virtual_memory_initial_contacts=exact_n + 1,
        )
        c_near = pipe_near.contacts()
        try:
            pipe_near.collide(state, c_near)
            wp.synchronize()
            self.assertEqual(int(c_near.rigid_contact_count.numpy()[0]), exact_n)
            self.assertFalse(c_near.virtual_memory_saturated())
        finally:
            c_near.close()
            pipe_near.close()

        # Case A: exact fill (active_capacity == exact_n) -> fails closed with 0 published rows.
        pipe_exact = _make_vmm_pipeline(
            model,
            include_static_kinematic_pairs=False,
            rigid_contact_max=256,
            virtual_memory_contacts=True,
            virtual_memory_initial_contacts=exact_n,
        )
        c_exact = pipe_exact.contacts()
        try:
            self.assertTrue(c_exact.vmm_enabled)
            self.assertEqual(c_exact.rigid_contact_active_capacity, exact_n)
            self.assertEqual(c_exact.rigid_contact_shape0.shape[0], exact_n)
            self.assertEqual(c_exact.rigid_contact_force.shape[0], exact_n)
            pipe_exact.collide(state, c_exact)
            wp.synchronize()
            self.assertEqual(int(c_exact.rigid_contact_count.numpy()[0]), 0)
            self.assertTrue(c_exact.virtual_memory_saturated())
            self.assertGreaterEqual(c_exact.virtual_memory_peak_demand(), exact_n + 1)
        finally:
            c_exact.close()
            pipe_exact.close()

        # Case B: multi-box batch overflow (active_capacity = 10 < exact_n=16) -> 0 published rows, sticky across clear() and empty pass.
        pipe_ovf = _make_vmm_pipeline(
            model,
            include_static_kinematic_pairs=False,
            rigid_contact_max=256,
            virtual_memory_contacts=True,
            virtual_memory_initial_contacts=10,
        )
        c_ovf = pipe_ovf.contacts()
        try:
            pipe_ovf.collide(state, c_ovf)
            wp.synchronize()
            self.assertEqual(int(c_ovf.rigid_contact_count.numpy()[0]), 0)
            self.assertTrue(c_ovf.virtual_memory_saturated())
            self.assertGreaterEqual(c_ovf.virtual_memory_peak_demand(), 11)
            # Ordinary clear() must NOT clear the sticky saturation latch.
            c_ovf.clear()
            wp.synchronize()
            self.assertTrue(c_ovf.virtual_memory_saturated())
            # A subsequent empty pass (elevated boxes) must still preserve the latch until explicit reset.
            state_high = model.state()
            bq = state_high.body_q.numpy()
            bq[:, 2] = 5.0
            state_high.body_q.assign(bq)
            pipe_ovf.collide(state_high, c_ovf)
            wp.synchronize()
            self.assertTrue(c_ovf.virtual_memory_saturated())
            # Failed growth must preserve the saturation latch, active capacity, resident bytes, and generation.
            gen0 = c_ovf.vmm_mapping_generation
            cap0 = c_ovf.rigid_contact_active_capacity
            res0 = c_ovf.vmm_resident_bytes
            with self.assertRaises(RuntimeError):
                pipe_ovf.ensure_virtual_memory_contacts(c_ovf, 64, _fail_on_index=3)
            self.assertTrue(c_ovf.virtual_memory_saturated())
            self.assertEqual(c_ovf.rigid_contact_active_capacity, cap0)
            self.assertEqual(c_ovf.vmm_resident_bytes, res0)
            self.assertEqual(c_ovf.vmm_mapping_generation, gen0)
            # Real growth succeeds, updates views/generation, and keeps latch set until explicit acknowledgment.
            pipe_ovf.ensure_virtual_memory_contacts(c_ovf, exact_n + 16)
            self.assertEqual(c_ovf.rigid_contact_active_capacity, exact_n + 16)
            self.assertEqual(c_ovf.rigid_contact_shape0.shape[0], exact_n + 16)
            self.assertEqual(c_ovf.vmm_mapping_generation, gen0 + 1)
            self.assertTrue(c_ovf.virtual_memory_saturated())
            c_ovf.reset_virtual_memory_saturation()
            self.assertFalse(c_ovf.virtual_memory_saturated())
            pipe_ovf.collide(state, c_ovf)
            wp.synchronize()
            self.assertEqual(int(c_ovf.rigid_contact_count.numpy()[0]), exact_n)
            self.assertFalse(c_ovf.virtual_memory_saturated())
        finally:
            c_ovf.close()
            pipe_ovf.close()

    def test_vmm_contacts_hard_logical_cap_retains_contacts_matching_dense(self) -> None:
        """At the hard logical rigid_contact_max, saturation latches while retaining written contacts like dense."""
        model = _build_boxes_scene(num_worlds=4, boxes_per_world=1, z0=0.04, device=self.device)
        pipe_d = newton.CollisionPipeline(
            model,
            include_static_kinematic_pairs=False,
            rigid_contact_max=10,
        )
        pipe_v = _make_vmm_pipeline(
            model,
            include_static_kinematic_pairs=False,
            rigid_contact_max=10,
            virtual_memory_contacts=True,
            virtual_memory_initial_contacts=10,
        )
        c_d = pipe_d.contacts()
        c_v = pipe_v.contacts()
        try:
            self.assertTrue(c_v.vmm_enabled)
            self.assertEqual(c_v.rigid_contact_active_capacity, 10)
            state = model.state()
            pipe_d.collide(state, c_d)
            pipe_v.collide(state, c_v)
            wp.synchronize()
            dense_count = int(c_d.rigid_contact_count.numpy()[0])
            vmm_count = int(c_v.rigid_contact_count.numpy()[0])
            self.assertGreater(dense_count, 0)
            self.assertEqual(vmm_count, dense_count)
            self.assertTrue(c_v.virtual_memory_saturated())
            # Cannot grow past hard logical cap.
            self.assertEqual(pipe_v.ensure_virtual_memory_contacts(c_v, 128), 0)
            self.assertEqual(c_v.rigid_contact_active_capacity, 10)
        finally:
            c_v.close()
            pipe_v.close()

    def test_vmm_contacts_dense_equivalence_sequences_and_both_radix_paths(self) -> None:
        """VMM Contacts matches dense exactly across empty, near-cap, shrinking, post-growth, captured, and both radix paths."""
        model = _build_boxes_scene(num_worlds=8, boxes_per_world=2, z0=0.04, device=self.device)
        for split_pair_key in (False, True):
            with self.subTest(split_pair_key=split_pair_key):
                pipe_d = newton.CollisionPipeline(
                    model,
                    include_static_kinematic_pairs=False,
                    rigid_contact_max=4096,
                    deterministic=wp.DeterministicMode.RUN_TO_RUN,
                )
                pipe_v = _make_vmm_pipeline(
                    model,
                    include_static_kinematic_pairs=False,
                    rigid_contact_max=4096,
                    deterministic=wp.DeterministicMode.RUN_TO_RUN,
                    virtual_memory_contacts=True,
                    virtual_memory_initial_contacts=128,
                )
                if split_pair_key:
                    # Force the two-pass pair-key radix path cleanly on both pipelines.
                    bits = max(int(pipe_d._contact_sort_shape_index_bits), 8)
                    pipe_d._contact_sorter = ContactSorter(
                        4096,
                        key_bit_count=pipe_d._contact_sort_sub_key_bits + 2 * pipe_d._contact_sort_key_shape_index_bits,
                        pair_shape_index_bits=bits,
                        allocate_simple_scratch=False,
                        device=self.device,
                    )
                    pipe_v._contact_sorter.close()
                    pipe_v._contact_sorter = ContactSorter(
                        4096,
                        key_bit_count=pipe_v._contact_sort_sub_key_bits + 2 * pipe_v._contact_sort_key_shape_index_bits,
                        pair_shape_index_bits=bits,
                        allocate_simple_scratch=False,
                        device=self.device,
                        virtual_memory_buffers=True,
                        virtual_memory_initial_capacity=128,
                    )
                c_d = pipe_d.contacts()
                c_v = pipe_v.contacts()
                solver_d = SolverSteel(
                    model, deterministic=wp.DeterministicMode.RUN_TO_RUN, warn_constraint_overflow=False
                )
                solver_v = SolverSteel(
                    model, deterministic=wp.DeterministicMode.RUN_TO_RUN, warn_constraint_overflow=False
                )
                try:
                    self.assertTrue(c_v.vmm_enabled)
                    self.assertTrue(pipe_v._contact_sorter.vmm_enabled)
                    if split_pair_key:
                        self.assertGreater(pipe_v._contact_sorter.pair_shape_index_bits, 0)

                    # 1. Empty sequence (elevated boxes -> 0 contacts).
                    s_empty = model.state()
                    bq = s_empty.body_q.numpy()
                    bq[:, 2] = 5.0
                    s_empty.body_q.assign(bq)
                    pipe_d.collide(s_empty, c_d)
                    pipe_v.collide(s_empty, c_v)
                    wp.synchronize()
                    self.assertEqual(int(c_d.rigid_contact_count.numpy()[0]), 0)
                    self.assertEqual(int(c_v.rigid_contact_count.numpy()[0]), 0)
                    self.assertFalse(c_v.virtual_memory_saturated())

                    # 2. Near-capacity multi-step eager sequence (16 boxes * 4 corners = 64 contacts < 128).
                    s0_d, s1_d, ctrl_d = model.state(), model.state(), model.control()
                    s0_v, s1_v, ctrl_v = model.state(), model.state(), model.control()
                    for _ in range(3):
                        pipe_d.collide(s0_d, c_d)
                        pipe_v.collide(s0_v, c_v)
                        wp.synchronize()
                        n_dense = int(c_d.rigid_contact_count.numpy()[0])
                        nv = int(c_v.rigid_contact_count.numpy()[0])
                        self.assertGreater(n_dense, 0)
                        self.assertEqual(nv, n_dense)
                        self.assertFalse(c_v.virtual_memory_saturated())
                        np.testing.assert_array_equal(
                            c_v.rigid_contact_shape0.numpy()[:nv], c_d.rigid_contact_shape0.numpy()[:n_dense]
                        )
                        np.testing.assert_array_equal(
                            c_v.rigid_contact_shape1.numpy()[:nv], c_d.rigid_contact_shape1.numpy()[:n_dense]
                        )
                        np.testing.assert_array_equal(
                            c_v.rigid_contact_point0.numpy()[:nv], c_d.rigid_contact_point0.numpy()[:n_dense]
                        )
                        np.testing.assert_array_equal(
                            c_v.rigid_contact_normal.numpy()[:nv], c_d.rigid_contact_normal.numpy()[:n_dense]
                        )
                        solver_d.step(s0_d, s1_d, ctrl_d, c_d, 1.0 / 240.0)
                        solver_v.step(s0_v, s1_v, ctrl_v, c_v, 1.0 / 240.0)
                        s0_d, s1_d = s1_d, s0_d
                        s0_v, s1_v = s1_v, s0_v
                    wp.synchronize()
                    np.testing.assert_array_equal(s0_v.body_q.numpy(), s0_d.body_q.numpy())
                    np.testing.assert_array_equal(s0_v.body_qd.numpy(), s0_d.body_qd.numpy())

                    # 3. Shrinking sequence (lift half the boxes -> strictly fewer contacts).
                    prev_nv = nv
                    bq = s0_d.body_q.numpy()
                    bq[:8, 2] = 5.0
                    s0_d.body_q.assign(bq)
                    s0_v.body_q.assign(bq)
                    pipe_d.collide(s0_d, c_d)
                    pipe_v.collide(s0_v, c_v)
                    wp.synchronize()
                    n_dense = int(c_d.rigid_contact_count.numpy()[0])
                    nv = int(c_v.rigid_contact_count.numpy()[0])
                    self.assertEqual(nv, n_dense)
                    self.assertGreater(n_dense, 0)
                    self.assertLess(nv, prev_nv)
                    np.testing.assert_array_equal(
                        c_v.rigid_contact_shape0.numpy()[:nv], c_d.rigid_contact_shape0.numpy()[:n_dense]
                    )

                    # 4. Post-growth + advancing captured ping-pong (s0 -> s1 -> s0), checking live contacts and body states.
                    pipe_v.ensure_virtual_memory_contacts(c_v, 512)
                    self.assertEqual(c_v.rigid_contact_active_capacity, 512)
                    self.assertEqual(pipe_v._contact_sorter.active_capacity, 512)
                    with wp.ScopedCapture(device=self.device) as cap_d:
                        pipe_d.collide(s0_d, c_d)
                        solver_d.step(s0_d, s1_d, ctrl_d, c_d, 1.0 / 240.0)
                        pipe_d.collide(s1_d, c_d)
                        solver_d.step(s1_d, s0_d, ctrl_d, c_d, 1.0 / 240.0)
                    with wp.ScopedCapture(device=self.device) as cap_v:
                        pipe_v.collide(s0_v, c_v)
                        solver_v.step(s0_v, s1_v, ctrl_v, c_v, 1.0 / 240.0)
                        pipe_v.collide(s1_v, c_v)
                        solver_v.step(s1_v, s0_v, ctrl_v, c_v, 1.0 / 240.0)
                    for _ in range(2):
                        wp.capture_launch(cap_d.graph)
                        wp.capture_launch(cap_v.graph)
                    wp.synchronize()
                    del cap_d, cap_v
                    self.assertFalse(c_v.virtual_memory_saturated())
                    n_dense_cap = int(c_d.rigid_contact_count.numpy()[0])
                    nv_cap = int(c_v.rigid_contact_count.numpy()[0])
                    self.assertEqual(nv_cap, n_dense_cap)
                    self.assertGreater(nv_cap, 0)
                    np.testing.assert_array_equal(
                        c_v.rigid_contact_shape0.numpy()[:nv_cap], c_d.rigid_contact_shape0.numpy()[:n_dense_cap]
                    )
                    np.testing.assert_array_equal(
                        c_v.rigid_contact_shape1.numpy()[:nv_cap], c_d.rigid_contact_shape1.numpy()[:n_dense_cap]
                    )
                    np.testing.assert_array_equal(
                        c_v.rigid_contact_point0.numpy()[:nv_cap], c_d.rigid_contact_point0.numpy()[:n_dense_cap]
                    )
                    np.testing.assert_array_equal(
                        c_v.rigid_contact_normal.numpy()[:nv_cap], c_d.rigid_contact_normal.numpy()[:n_dense_cap]
                    )
                    np.testing.assert_array_equal(s0_v.body_q.numpy(), s0_d.body_q.numpy())
                    np.testing.assert_array_equal(s0_v.body_qd.numpy(), s0_d.body_qd.numpy())

                    # 5. Direct growth on pipeline-owned Contacts is rejected before mutation;
                    #    mismatched external VMM Contacts capacity is also rejected before collide launch.
                    with self.assertRaises(RuntimeError):
                        c_v.ensure_virtual_memory_contacts(1024)
                    c_ext = _make_vmm_contacts(
                        pipe_v.rigid_contact_max,
                        0,
                        device=self.device,
                        virtual_memory_buffers=True,
                        virtual_memory_initial_contacts=1024,
                    )
                    try:
                        with self.assertRaises(ValueError):
                            pipe_v.collide(s0_v, c_ext)
                    finally:
                        c_ext.close()
                finally:
                    c_v.close()
                    pipe_v.close()

    def test_vmm_contacts_whitelist_clear_buffers_and_solver_rejections(self) -> None:
        """Unsupported options stay dense; unwhitelisted solvers & wrong pipelines are rejected before launch."""
        # Unsupported options fall back to dense from construction and preserve rigid_contact_force.
        for kw in (
            {"requires_grad": True},
            {"contact_matching": True},
            {"per_contact_shape_properties": True},
            {"soft_contact_max": 16},
            {"device": "cpu"},
        ):
            c = _make_vmm_contacts(
                256,
                kw.pop("soft_contact_max", 0),
                device=kw.pop("device", self.device),
                virtual_memory_buffers=True,
                virtual_memory_initial_contacts=32,
                **kw,
            )
            self.assertFalse(c.vmm_enabled)
            self.assertEqual(c.rigid_contact_active_capacity, 256)
            self.assertIsNotNone(c.rigid_contact_force)

        # clear_buffers=True on VMM Contacts clears resident pages cleanly without touching unmapped tail.
        c_clr = _make_vmm_contacts(
            4096,
            0,
            device=self.device,
            clear_buffers=True,
            virtual_memory_buffers=True,
            virtual_memory_initial_contacts=32,
        )
        try:
            self.assertTrue(c_clr.vmm_enabled)
            c_clr.clear()
            wp.synchronize()
            self.assertTrue(np.all(c_clr.rigid_contact_shape0.numpy() == -1))
            self.assertTrue(np.all(c_clr.rigid_contact_force.numpy() == 0.0))
        finally:
            c_clr.close()

        # Unwhitelisted solvers and mismatched pipelines reject VMM Contacts before launching kernels.
        model = _build_boxes_scene(num_worlds=2, boxes_per_world=1, z0=0.04, device=self.device)
        pipe_v = _make_vmm_pipeline(
            model,
            include_static_kinematic_pairs=False,
            rigid_contact_max=256,
            virtual_memory_contacts=True,
            virtual_memory_initial_contacts=64,
        )
        pipe_other = _make_vmm_pipeline(
            model,
            include_static_kinematic_pairs=False,
            rigid_contact_max=256,
            virtual_memory_contacts=True,
            virtual_memory_initial_contacts=64,
        )
        pipe_dense = newton.CollisionPipeline(model, include_static_kinematic_pairs=False, rigid_contact_max=256)
        c_v = pipe_v.contacts()
        s0, s1, ctrl = model.state(), model.state(), model.control()
        try:
            # Populate valid contacts first, then verify rejected collide() calls do not mutate count, generation, or data.
            pipe_v.collide(s0, c_v)
            wp.synchronize()
            n0 = int(c_v.rigid_contact_count.numpy()[0])
            gen0 = int(c_v.contact_generation.numpy()[0])
            s0_shapes = c_v.rigid_contact_shape0.numpy()[:n0].copy()
            self.assertGreater(n0, 0)
            with self.assertRaises(ValueError):
                pipe_other.collide(s0, c_v)
            with self.assertRaises(ValueError):
                pipe_dense.collide(s0, c_v)
            wp.synchronize()
            self.assertEqual(int(c_v.rigid_contact_count.numpy()[0]), n0)
            self.assertEqual(int(c_v.contact_generation.numpy()[0]), gen0)
            np.testing.assert_array_equal(c_v.rigid_contact_shape0.numpy()[:n0], s0_shapes)
            for solver_cls in (SolverSemiImplicit, SolverXPBD, SolverFeatherstone):
                sol = solver_cls(model)
                with self.assertRaises(NotImplementedError):
                    sol.step(s0, s1, ctrl, c_v, 1.0 / 240.0)
        finally:
            c_v.close()
            pipe_v.close()
            pipe_other.close()

    def test_vmm_contacts_multipage_atomic_cross_group_rollback_and_sibling_monotonicity(self) -> None:
        """Multi-page deterministic growth rolls back all 3 groups atomically on sort-key/sorter faults; siblings stay monotonic."""
        model = _build_boxes_scene(num_worlds=4, boxes_per_world=1, z0=0.04, device=self.device)
        logical_max = 1_048_576
        init_cap = 65_536
        target_cap = 300_000  # Crosses multiple 2 MiB chunks across Contacts, sort_key, and ContactSorter.
        pipe = _make_vmm_pipeline(
            model,
            include_static_kinematic_pairs=False,
            rigid_contact_max=logical_max,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            virtual_memory_contacts=True,
            virtual_memory_initial_contacts=init_cap,
        )
        c1 = pipe.contacts()
        c2 = pipe.contacts()
        state = model.state()
        try:
            pipe.collide(state, c1)
            wp.synchronize()
            n0 = int(c1.rigid_contact_count.numpy()[0])
            self.assertGreater(n0, 0)
            c_res0 = c1.vmm_resident_bytes
            p_res0 = pipe.vmm_resident_bytes
            gen0 = c1.vmm_mapping_generation
            ptr0 = c1.rigid_contact_shape0.ptr

            # Fault at index 12 (sort_key, after vec3 Contacts fields staged new 2 MiB pages) and index 20 (late ContactSorter).
            for fail_idx in (12, 20):
                with self.assertRaises(RuntimeError):
                    pipe.ensure_virtual_memory_contacts(c1, target_cap, _fail_on_index=fail_idx)
                self.assertEqual(c1.vmm_resident_bytes, c_res0)
                self.assertEqual(pipe.vmm_resident_bytes, p_res0)
                self.assertEqual(c1.rigid_contact_active_capacity, init_cap)
                self.assertEqual(c1.vmm_mapping_generation, gen0)
                self.assertEqual(c1.rigid_contact_shape0.ptr, ptr0)
                self.assertEqual(pipe._sort_key_array.shape[0], init_cap)
                self.assertEqual(pipe._contact_sorter.active_capacity, init_cap)
                # Buffer remains fully usable after rolled-back growth.
                pipe.collide(state, c1)
                wp.synchronize()
                self.assertEqual(int(c1.rigid_contact_count.numpy()[0]), n0)

            # Real multi-page growth succeeds and strictly increases physical resident bytes in both Contacts and pipeline sorter.
            delta = pipe.ensure_virtual_memory_contacts(c1, target_cap)
            self.assertGreater(delta, 0)
            self.assertGreater(c1.vmm_resident_bytes, c_res0)
            self.assertGreater(pipe.vmm_resident_bytes, p_res0)
            self.assertEqual(c1.rigid_contact_active_capacity, target_cap)
            self.assertEqual(c1.vmm_mapping_generation, gen0 + 1)
            self.assertEqual(pipe._sort_key_array.shape[0], target_cap)
            self.assertEqual(pipe._contact_sorter.active_capacity, target_cap)

            # Sibling c2 requesting smaller capacity (131_072 < 300_000) aligns monotonically to 300_000 without shrinking sort_key.
            pipe.ensure_virtual_memory_contacts(c2, 131_072)
            self.assertEqual(c2.rigid_contact_active_capacity, target_cap)
            self.assertEqual(pipe._sort_key_array.shape[0], target_cap)
            self.assertEqual(pipe._contact_sorter.active_capacity, target_cap)
            pipe.collide(state, c2)
            wp.synchronize()
            self.assertEqual(int(c2.rigid_contact_count.numpy()[0]), n0)
            # Closed deterministic VMM pipeline must reject even matching-capacity dense Contacts before any mutation.
            c_dense = Contacts(target_cap, 0, device=self.device)
            pipe_ref = newton.CollisionPipeline(
                model, include_static_kinematic_pairs=False, rigid_contact_max=target_cap
            )
            pipe_ref.collide(state, c_dense)
            wp.synchronize()
            dn0 = int(c_dense.rigid_contact_count.numpy()[0])
            dgen0 = int(c_dense.contact_generation.numpy()[0])
            dshapes0 = c_dense.rigid_contact_shape0.numpy()[:dn0].copy()
            self.assertGreater(dn0, 0)
            pipe.close()
            with self.assertRaises(RuntimeError):
                pipe.collide(state, c_dense)
            wp.synchronize()
            self.assertEqual(int(c_dense.rigid_contact_count.numpy()[0]), dn0)
            self.assertEqual(int(c_dense.contact_generation.numpy()[0]), dgen0)
            np.testing.assert_array_equal(c_dense.rigid_contact_shape0.numpy()[:dn0], dshapes0)
        finally:
            c1.close()
            c2.close()
            pipe.close()

    def test_vmm_partial_teardown_rejects_reuse_and_retries_cleanup(self) -> None:
        """Partial close on Contacts and CollisionPipeline (raising & best_effort) blocks reuse and retries cleanly."""
        model = _build_boxes_scene(num_worlds=2, boxes_per_world=1, z0=0.04, device=self.device)
        state = model.state()
        s1, ctrl = model.state(), model.control()
        solver = SolverSteel(model, warn_constraint_overflow=False)

        # Case 1 (R12898-1): Partial Contacts close + tearing-down fill_resident_byte rejection + retry.
        pipe1 = _make_vmm_pipeline(
            model,
            include_static_kinematic_pairs=False,
            rigid_contact_max=256,
            virtual_memory_contacts=True,
            virtual_memory_initial_contacts=64,
        )
        c1 = pipe1.contacts()
        try:
            # Force one Contacts buffer's cuMemUnmap to fail once so teardown is partial.
            target_buf = c1._vmm_fields[1][1]
            orig_lib = target_buf._lib

            class _FailUnmapOnce:
                def __init__(self, inner):
                    self._inner = inner
                    self.failed = False

                def cuMemUnmap(self, ptr, size):
                    if not self.failed:
                        self.failed = True
                        return 1
                    return self._inner.cuMemUnmap(ptr, size)

                def __getattr__(self, name):
                    return getattr(self._inner, name)

            target_buf._lib = _FailUnmapOnce(orig_lib)
            with self.assertRaises(RuntimeError):
                c1.close()
            self.assertTrue(c1._vmm_tearing_down)
            self.assertFalse(c1._vmm_closed)
            with self.assertRaises(RuntimeError):
                target_buf.fill_resident_byte(0)
            with self.assertRaises(RuntimeError):
                c1.clear()
            with self.assertRaises(RuntimeError):
                pipe1.collide(state, c1)
            with self.assertRaises(RuntimeError):
                solver.step(state, s1, ctrl, c1, 1.0 / 240.0)
            # Retry close succeeds once driver stops failing.
            target_buf._lib = orig_lib
            c1.close()
            self.assertTrue(c1._vmm_closed)
            self.assertTrue(c1._vmm_group.is_closed)
        finally:
            c1.close(best_effort=True)
            pipe1.close(best_effort=True)

        # Case 2 (R12898-2): Partial CollisionPipeline close (both raising and best_effort=True) blocks reuse and retries.
        for best_effort in (False, True):
            with self.subTest(best_effort=best_effort):
                pipe2 = _make_vmm_pipeline(
                    model,
                    include_static_kinematic_pairs=False,
                    rigid_contact_max=256,
                    deterministic=wp.DeterministicMode.RUN_TO_RUN,
                    virtual_memory_contacts=True,
                    virtual_memory_initial_contacts=64,
                )
                c2 = pipe2.contacts()
                try:
                    sk_buf = pipe2._vmm_sort_key_buf
                    orig_lib = sk_buf._lib

                    class _FailUnmapAlways:
                        def __init__(self, inner):
                            self._inner = inner

                        def cuMemUnmap(self, ptr, size):
                            return 1

                        def __getattr__(self, name):
                            return getattr(self._inner, name)

                    sk_buf._lib = _FailUnmapAlways(orig_lib)
                    if best_effort:
                        pipe2.close(best_effort=True)
                    else:
                        with self.assertRaises(RuntimeError):
                            pipe2.close()
                    self.assertTrue(pipe2._vmm_tearing_down)
                    self.assertFalse(pipe2._vmm_closed)
                    self.assertFalse(pipe2._vmm_sort_key_group.is_closed)
                    with self.assertRaises(RuntimeError):
                        pipe2.collide(state, c2)
                    with self.assertRaises(RuntimeError):
                        pipe2.ensure_virtual_memory_contacts(c2, 128)
                    # Retry close succeeds after restoring driver lib.
                    sk_buf._lib = orig_lib
                    pipe2.close()
                    self.assertTrue(pipe2._vmm_closed)
                    self.assertTrue(pipe2._vmm_sort_key_group.is_closed)
                    self.assertTrue(pipe2._contact_sorter._vmm_closed)
                finally:
                    c2.close(best_effort=True)
                    pipe2.close(best_effort=True)


_STALE_VIEW = 32
_GROWN_VIEW = 256
_DT = 1.0 / 240.0


def _contact_view_solver(model, **options):
    """A RUN_TO_RUN SolverSteel; VMM threshold options go through the kernel overrides."""
    options = {"deterministic": wp.DeterministicMode.RUN_TO_RUN, "warn_constraint_overflow": False, **options}
    overrides = current_kernel_overrides()
    for key in ("virtual_memory_min_worlds", "virtual_memory_patch_min_worlds"):
        if key in options:
            overrides[key] = options.pop(key)
    with warnings.catch_warnings():
        # Small scenes fall back from matrix-free VMM buffers with a warning.
        warnings.simplefilter("ignore", NewtonWarning)
        with kernel_overrides(overrides):
            return SolverSteel(model, **options)


def _contact_view_scene(kind: str, device: str):
    """Eight worlds of two resting boxes (64 ground contacts): free boxes, adhesive boxes or articulated torsion feet."""
    tmpl = newton.ModelBuilder()
    SolverSteel.register_custom_attributes(tmpl)
    for i in range(2):
        if kind == "torsion":
            # Four-DOF feet route their contacts to the dense rows that device torsion groups.
            cfg = newton.ModelBuilder.ShapeConfig(mu=0.6, friction_mode=newton.ShapeFrictionMode.SLIDING_TORSIONAL)
            links = [tmpl.add_link(xform=wp.transform((0.40 * i, 0.0, 0.049), wp.quat_identity())) for _ in range(4)]
            tmpl.add_shape_box(
                links[3],
                hx=0.04,
                hy=0.04,
                hz=0.05,
                cfg=cfg,
                custom_attributes={"steel:min_torsional_patch_radius": 0.03},
            )
            joints = [
                tmpl.add_joint_prismatic(
                    -1,
                    links[0],
                    parent_xform=wp.transform((0.40 * i, 0.0, 0.049), wp.quat_identity()),
                    axis=(1.0, 0.0, 0.0),
                ),
                tmpl.add_joint_prismatic(links[0], links[1], axis=(0.0, 1.0, 0.0)),
                tmpl.add_joint_prismatic(links[1], links[2], axis=(0.0, 0.0, 1.0)),
                tmpl.add_joint_revolute(links[2], links[3], axis=(0.0, 0.0, 1.0)),
            ]
            tmpl.add_articulation(joints)
        else:
            body = tmpl.add_body(xform=wp.transform((0.40 * i, 0.0, 0.04), wp.quat_identity()))
            attributes = {"steel:adhesion": 0.5} if kind == "adhesion" else None
            tmpl.add_shape_box(body, hx=0.04, hy=0.04, hz=0.04, custom_attributes=attributes)
    tmpl.add_ground_plane()
    builder = newton.ModelBuilder()
    SolverSteel.register_custom_attributes(builder)
    builder.replicate(tmpl, copy_count=8, spacing=(2.0, 2.0, 0.0))
    return builder.finalize(device=device)


def _lifted(model):
    """A state whose bodies are clear of the ground, so a collision pass finds no contacts."""
    state = model.state()
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    body_q = state.body_q.numpy()
    body_q[:, 2] += 5.0
    state.body_q.assign(body_q)
    return state


def _resting(model):
    state = model.state()
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    return state


class TestSolverSteelContactViews(unittest.TestCase):
    """Steps that read a VMM Contacts buffer through views older than the buffer."""

    def setUp(self) -> None:
        wp.init()
        self.device = "cuda:0"
        if not wp.is_cuda_available() or not core_vmm.is_vmm_supported(wp.get_device(self.device)):
            self.skipTest("CUDA VMM not supported on this device")

    def test_stale_step_graph_flags_contact_view_and_solves_no_contacts(self) -> None:
        """A step graph captured before Contacts grew, replayed past its views, flags every world and routes no contact."""
        configs = (
            ("default", "boxes", 4096, {"warn_constraint_overflow": True}),
            ("device_torsion", "torsion", 4096, {"contact_torsion_device": True}),
            ("sleeping", "boxes", 4096, {"enable_sleeping": True}),
            ("adhesion", "adhesion", 4096, {}),
            # Patch VMM needs a 393,216-contact capacity; next_step growth clamps every step's patch count.
            (
                "patch_clamped",
                "boxes",
                393216,
                {
                    "friction_anchor_beta": 0.2,
                    "virtual_memory_buffers": True,
                    "virtual_memory_growth": "next_step",
                    "virtual_memory_min_worlds": 0,
                    "virtual_memory_patch_min_worlds": 0,
                },
            ),
        )
        for label, kind, rigid_contact_max, options in configs:
            with self.subTest(config=label):
                model = _contact_view_scene(kind, self.device)
                model.rigid_contact_max = rigid_contact_max
                pipe = _make_vmm_pipeline(
                    model,
                    include_static_kinematic_pairs=False,
                    rigid_contact_max=rigid_contact_max,
                    deterministic=wp.DeterministicMode.RUN_TO_RUN,
                    virtual_memory_contacts=True,
                    virtual_memory_initial_contacts=_STALE_VIEW,
                )
                contacts = pipe.contacts()
                stale = _contact_view_solver(model, **options)
                twin = _contact_view_solver(model, **options)
                try:
                    self.assertTrue(contacts.vmm_enabled)
                    for solver in (stale, twin):
                        if label == "device_torsion":
                            self.assertTrue(solver._contact_torsion_enabled)
                            self.assertIsNotNone(solver._device_torsion)
                        if label == "adhesion":
                            self.assertTrue(solver._adhesion_enabled)
                        if label == "patch_clamped":
                            self.assertTrue(solver._friction_patches._vmm_enabled)
                    ctrl = model.control()
                    lifted, resting = _lifted(model), _resting(model)
                    s_out, twin_out = model.state(), model.state()
                    kinds = {SolverBase.ObservableKind.CONTACT_F}
                    stale_obs = stale.observables(kinds, contacts=contacts)
                    twin_obs = twin.observables(kinds, contacts=contacts)

                    # Both solvers step one empty frame, which also loads every module the graph needs.
                    pipe.collide(lifted, contacts)
                    self.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), 0)
                    stale.step(lifted, model.state(), ctrl, contacts, _DT, observables=stale_obs)
                    twin.step(lifted, model.state(), ctrl, contacts, _DT, observables=twin_obs)
                    launched: list[tuple[str, list]] = []
                    original_launch = wp.launch

                    def _record_launch(kernel, *args, _launched=launched, _launch=original_launch, **kwargs):
                        _launched.append((getattr(kernel, "key", ""), list(kwargs.get("inputs", ()))))
                        return _launch(kernel, *args, **kwargs)

                    with wp.ScopedCapture(device=self.device) as capture:
                        with mock.patch.object(wp, "launch", side_effect=_record_launch):
                            stale.step(resting, s_out, ctrl, contacts, _DT, observables=stale_obs)
                    if label == "device_torsion":
                        gathers = [inputs for key, inputs in launched if key == "_gather" or key.endswith("._gather")]
                        self.assertEqual(len(gathers), 1)
                        self.assertIs(gathers[0][0], contacts.rigid_contact_count)
                        self.assertIs(gathers[0][-2], stale._contact_view_step_count)
                    if label == "adhesion":
                        pulls = [inputs for key, inputs in launched if key.endswith("compute_contact_adhesion_impulse")]
                        self.assertGreaterEqual(len(pulls), 1)
                        for inputs in pulls:
                            self.assertIs(inputs[0], stale._contact_view_count)

                    # Grow the buffer, then fill it past the captured views with an eager pass.
                    pipe.ensure_virtual_memory_contacts(contacts, _GROWN_VIEW)
                    self.assertEqual(contacts.rigid_contact_shape0.shape[0], _GROWN_VIEW)
                    pipe.collide(resting, contacts)
                    raw = int(contacts.rigid_contact_count.numpy()[0])
                    self.assertGreater(raw, _STALE_VIEW)
                    self.assertLess(raw, _GROWN_VIEW)
                    self.assertFalse(contacts.virtual_memory_saturated())

                    # Leave plausible routing in the solver's scratch for every contact of the fill.
                    for name, value in (
                        ("_contact_slot", 0),
                        ("_contact_path", 0 if kind == "torsion" else 1),
                        ("_contact_world", 0),
                        ("_contact_slots_needed", 3),
                    ):
                        scratch = getattr(stale, name)
                        values = scratch.numpy()
                        values[:raw] = value
                        scratch.assign(values)

                    check_output = label == "default" and printf_capture_is_reliable()
                    output = StdOutCapture()
                    if check_output:
                        output.begin()
                    try:
                        wp.capture_launch(capture.graph)
                    finally:
                        wp.synchronize()
                        printed = output.end() if check_output else ""
                    del capture

                    causes = stale._overflow_causes.numpy()
                    np.testing.assert_array_equal(causes[:, _OVERFLOW_CAUSE_CONTACT_VIEW], 1)
                    np.testing.assert_array_equal(np.delete(causes, _OVERFLOW_CAUSE_CONTACT_VIEW, axis=1), 0)
                    np.testing.assert_array_equal(stale.constraint_overflow.numpy(), True)
                    self.assertEqual(int(stale._contact_view_count.numpy()[0]), 0)
                    self.assertEqual(int(stale._contact_view_step_count.numpy()[0]), 0)
                    self.assertEqual(int(stale._contact_view_veto.numpy()[0]), 1)
                    np.testing.assert_array_equal(stale_obs.contact_f.numpy(), 0.0)
                    if label == "device_torsion":
                        # No contact entered torsion grouping.
                        np.testing.assert_array_equal(stale._device_torsion.work.eligible.numpy(), 0)
                    if label == "adhesion":
                        np.testing.assert_array_equal(stale._contact_adhesion_impulse.numpy(), 0.0)
                    with self.assertRaisesRegex(RuntimeError, "recapture CUDA graphs after the Contacts buffer grows"):
                        stale.check_constraint_capacity()
                    if label == "default":
                        self.assertEqual(int(stale._contact_view_warning_emitted.numpy()[0]), 1)
                        if check_output:
                            lines = [line for line in printed.splitlines() if line.startswith("Warning: Steel")]
                            self.assertEqual(len(lines), 1, printed)
                            self.assertIn(f"holding {raw} contacts through views of {_STALE_VIEW}", lines[0])

                    # The flagged frame routes like the same frame stepped with no contacts.
                    contacts.rigid_contact_count.zero_()
                    twin.step(resting, twin_out, ctrl, contacts, _DT, observables=twin_obs)
                    wp.synchronize()
                    for name in ("_constraint_count", "_mf_constraint_count", "_propagation_constraint_count"):
                        np.testing.assert_array_equal(getattr(stale, name).numpy(), getattr(twin, name).numpy())
                    np.testing.assert_array_equal(
                        s_out.body_q.numpy().view(np.uint32), twin_out.body_q.numpy().view(np.uint32)
                    )
                    np.testing.assert_array_equal(
                        s_out.body_qd.numpy().view(np.uint32), twin_out.body_qd.numpy().view(np.uint32)
                    )

                    # Recovery: reset, recapture against the grown views, and the fill is solved.
                    pipe.collide(resting, contacts)
                    stale.reset(resting)
                    with wp.ScopedCapture(device=self.device) as capture:
                        stale.step(resting, s_out, ctrl, contacts, _DT, observables=stale_obs)
                    wp.capture_launch(capture.graph)
                    wp.synchronize()
                    del capture
                    self.assertFalse(np.any(stale._overflow_causes.numpy()))
                    stale.check_constraint_capacity()
                    self.assertEqual(int(stale._contact_view_step_count.numpy()[0]), raw)
                    self.assertEqual(int(stale._contact_view_veto.numpy()[0]), 0)
                    self.assertTrue(np.any(stale_obs.contact_f.numpy()[:raw] != 0.0))
                finally:
                    stale.close()
                    twin.close()
                    contacts.close()
                    pipe.close()

    def test_stale_view_flags_a_model_without_articulations(self) -> None:
        """A step that returns before the status pass still flags every entry, sticky until reset."""
        tmpl = newton.ModelBuilder()
        root = tmpl.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.5)))
        tmpl.add_shape_box(root, hx=0.1, hy=0.1, hz=0.1)
        tmpl.add_joint_fixed(parent=-1, child=root)
        body = tmpl.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.69)), is_kinematic=True)
        tmpl.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        builder = newton.ModelBuilder()
        builder.replicate(tmpl, copy_count=4, spacing=(2.0, 2.0, 0.0))
        model = builder.finalize(device=self.device, skip_validation_joints=True)
        self.assertEqual(model.articulation_count, 0)
        model.rigid_contact_max = 256
        pipe = _make_vmm_pipeline(
            model,
            include_static_kinematic_pairs=False,
            rigid_contact_max=256,
            virtual_memory_contacts=True,
            virtual_memory_initial_contacts=8,
        )
        contacts = pipe.contacts()
        solver = _contact_view_solver(model)
        try:
            self.assertTrue(contacts.vmm_enabled)
            state_in, state_out = model.state(), model.state()
            solver.step(state_in, state_out, None, contacts, _DT)
            with wp.ScopedCapture(device=self.device) as capture:
                solver.step(state_in, state_out, None, contacts, _DT)
            pipe.ensure_virtual_memory_contacts(contacts, 64)
            # A count past the captured views stands in for an eager fill of the grown buffer.
            contacts.rigid_contact_count.fill_(20)
            wp.capture_launch(capture.graph)
            wp.synchronize()
            del capture
            causes = solver._overflow_causes.numpy()
            np.testing.assert_array_equal(causes[:, _OVERFLOW_CAUSE_CONTACT_VIEW], 1)
            np.testing.assert_array_equal(np.delete(causes, _OVERFLOW_CAUSE_CONTACT_VIEW, axis=1), 0)
            np.testing.assert_array_equal(solver.constraint_overflow.numpy(), True)
            self.assertEqual(int(solver._contact_view_warning_emitted.numpy()[0]), 0)
            with self.assertRaisesRegex(RuntimeError, "recapture CUDA graphs after the Contacts buffer grows"):
                solver.check_constraint_capacity()
            # The flag survives a clean step and clears on reset.
            contacts.rigid_contact_count.fill_(2)
            solver.step(state_in, state_out, None, contacts, _DT)
            wp.synchronize()
            np.testing.assert_array_equal(solver.constraint_overflow.numpy(), True)
            with self.assertRaisesRegex(RuntimeError, "recapture CUDA graphs after the Contacts buffer grows"):
                solver.check_constraint_capacity()
            solver.reset(state_in)
            solver.step(state_in, state_out, None, contacts, _DT)
            wp.synchronize()
            self.assertFalse(np.any(solver._overflow_causes.numpy()))
            solver.check_constraint_capacity()
        finally:
            solver.close()
            contacts.close()
            pipe.close()

    def test_dense_contacts_never_flag_contact_view(self) -> None:
        """Dense Contacts skip the view check, replayed past a capture or overflowing their capacity."""
        for rigid_contact_max in (4096, 40):
            with self.subTest(rigid_contact_max=rigid_contact_max):
                model = _build_boxes_scene(num_worlds=8, boxes_per_world=2, z0=0.04, device=self.device)
                model.rigid_contact_max = rigid_contact_max
                pipe = newton.CollisionPipeline(
                    model,
                    include_static_kinematic_pairs=False,
                    rigid_contact_max=rigid_contact_max,
                    deterministic=wp.DeterministicMode.RUN_TO_RUN,
                )
                contacts = pipe.contacts()
                solver = _contact_view_solver(model)
                self.assertFalse(contacts.vmm_enabled)
                self.assertIs(solver._vmm_step_contact_count(contacts), contacts.rigid_contact_count)
                self.assertIs(solver._view_checked_contact_count(contacts), contacts.rigid_contact_count)
                ctrl = model.control()
                lifted, resting, s_out = _lifted(model), model.state(), model.state()
                pipe.collide(lifted, contacts)
                solver.step(lifted, model.state(), ctrl, contacts, _DT)
                with wp.ScopedCapture(device=self.device) as capture:
                    solver.step(resting, s_out, ctrl, contacts, _DT)
                pipe.collide(resting, contacts)
                raw = int(contacts.rigid_contact_count.numpy()[0])
                self.assertGreater(raw, _STALE_VIEW)
                wp.capture_launch(capture.graph)
                wp.synchronize()
                del capture
                causes = solver._overflow_causes.numpy()
                np.testing.assert_array_equal(causes[:, _OVERFLOW_CAUSE_CONTACT_VIEW], 0)
                # Past the dense capacity the loss is reported as the contact buffer's.
                np.testing.assert_array_equal(causes[:, _OVERFLOW_CAUSE_CONTACTS], int(raw > rigid_contact_max))
                self.assertEqual(int(solver._contact_view_step_count.numpy()[0]), 0)

    def test_fresh_vmm_passes_never_flag_contact_view(self) -> None:
        """Growable saturation, a pre-growth collide-and-step graph and a pass at the logical cap leave the cause clear."""
        model = _build_boxes_scene(num_worlds=8, boxes_per_world=2, z0=0.04, device=self.device)
        model.rigid_contact_max = 4096
        pipe = _make_vmm_pipeline(
            model,
            include_static_kinematic_pairs=False,
            rigid_contact_max=4096,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            virtual_memory_contacts=True,
            virtual_memory_initial_contacts=_STALE_VIEW,
        )
        contacts = pipe.contacts()
        solver = _contact_view_solver(model)
        try:
            ctrl = model.control()
            resting, s_out = model.state(), model.state()
            # A fresh pass that saturates a growable buffer publishes no contacts.
            pipe.collide(resting, contacts)
            self.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), 0)
            self.assertTrue(contacts.virtual_memory_saturated())
            solver.step(resting, s_out, ctrl, contacts, _DT)
            # A graph holding the collision pass keeps its capacity, so its replay after growth saturates too.
            with wp.ScopedCapture(device=self.device) as capture:
                pipe.collide(resting, contacts)
                solver.step(resting, s_out, ctrl, contacts, _DT)
            pipe.ensure_virtual_memory_contacts(contacts, _GROWN_VIEW)
            pipe.collide(resting, contacts)
            self.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), _STALE_VIEW)
            wp.capture_launch(capture.graph)
            wp.synchronize()
            del capture
            self.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), 0)
            self.assertFalse(np.any(solver._overflow_causes.numpy()))
            # An eager pass within the grown views is solved whole.
            pipe.collide(resting, contacts)
            raw = int(contacts.rigid_contact_count.numpy()[0])
            solver.step(resting, s_out, ctrl, contacts, _DT)
            wp.synchronize()
            self.assertFalse(np.any(solver._overflow_causes.numpy()))
            self.assertEqual(int(solver._contact_view_step_count.numpy()[0]), raw)
            solver.check_constraint_capacity()
        finally:
            solver.close()
            contacts.close()
            pipe.close()

        # At the logical cap the views span the whole buffer, so a pass past it is a contact-buffer loss only.
        model = _build_boxes_scene(num_worlds=8, boxes_per_world=2, z0=0.04, device=self.device)
        model.rigid_contact_max = 40
        pipe = _make_vmm_pipeline(
            model,
            include_static_kinematic_pairs=False,
            rigid_contact_max=40,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            virtual_memory_contacts=True,
            virtual_memory_initial_contacts=40,
        )
        contacts = pipe.contacts()
        solver = _contact_view_solver(model)
        try:
            self.assertEqual(contacts.rigid_contact_active_capacity, 40)
            ctrl = model.control()
            resting, s_out = model.state(), model.state()
            pipe.collide(resting, contacts)
            solver.step(resting, s_out, ctrl, contacts, _DT)
            with wp.ScopedCapture(device=self.device) as capture:
                pipe.collide(resting, contacts)
                solver.step(resting, s_out, ctrl, contacts, _DT)
            wp.capture_launch(capture.graph)
            wp.synchronize()
            del capture
            raw = int(contacts.rigid_contact_count.numpy()[0])
            self.assertGreater(raw, 40)
            causes = solver._overflow_causes.numpy()
            np.testing.assert_array_equal(causes[:, _OVERFLOW_CAUSE_CONTACT_VIEW], 0)
            np.testing.assert_array_equal(causes[:, _OVERFLOW_CAUSE_CONTACTS], 1)
            self.assertEqual(int(solver._contact_view_step_count.numpy()[0]), raw)
        finally:
            solver.close()
            contacts.close()
            pipe.close()


if __name__ == "__main__":
    unittest.main()
