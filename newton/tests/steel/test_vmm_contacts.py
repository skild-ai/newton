# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Unit and memcheck tests for Stage 3A shared core/vmm.py and whitelisted VMM Contacts."""

from __future__ import annotations

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.core import vmm as core_vmm
from newton._src.geometry.contact_sort import ContactSorter
from newton._src.sim.contacts import Contacts
from newton._src.solvers.steel import vmm as steel_vmm
from newton.solvers import SolverFeatherstone, SolverSemiImplicit, SolverSteel, SolverXPBD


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


if __name__ == "__main__":
    unittest.main()
