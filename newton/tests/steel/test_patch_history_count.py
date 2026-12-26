# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Friction patches touch only rows a contact count reached, with results identical to resetting and copying every row."""

import unittest

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverSteel
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices

_SENTINEL = 0x7FFFFFFFFFFFFFFF


def _pile(world_count):
    world = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5)
    for s in (-1, 1):
        world.add_shape_box(-1, xform=wp.transform((0.22 * s, 0.0, 0.1), wp.quat_identity()), hx=0.01, hy=0.22, hz=0.1)
        world.add_shape_box(-1, xform=wp.transform((0.0, 0.22 * s, 0.1), wp.quat_identity()), hx=0.22, hy=0.01, hz=0.1)
    rng = np.random.default_rng(3)
    for i in range(16):
        axis = wp.normalize(wp.vec3(*rng.normal(size=3)))
        q = wp.quat_from_axis_angle(axis, float(rng.uniform(0.0, np.pi)))
        body = world.add_body(
            xform=wp.transform((rng.uniform(-0.12, 0.12), rng.uniform(-0.12, 0.12), 0.15 + 0.06 * i), q)
        )
        if i % 2:
            world.add_shape_box(body, hx=0.03, hy=0.025, hz=0.02, cfg=cfg)
        else:
            world.add_shape_sphere(body, radius=0.025, cfg=cfg)
    builder = newton.ModelBuilder()
    builder.add_ground_plane(cfg=cfg)
    builder.replicate(world, world_count, spacing=(0.6, 0.6, 0.0))
    return builder.finalize()


def _run(device, full_copy, enable_sleeping, frames=90):
    with wp.ScopedDevice(device):
        model = _pile(4)
        solver = SolverSteel(
            model,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            free_body_constraint_max=8192,
            enable_sleeping=enable_sleeping,
        )
        patches = solver._friction_patches
        if full_copy:
            store = patches.store
            # drop the count so every capacity row is copied
            patches.store = lambda state, contacts=None, *, contact_count=None: store(state)
            patches._key_shift, patches._sort_end_bit = 32, None
            build = patches.build

            def full_build(*args, **kwargs):
                patches._current_extent.fill_(patches.capacity)
                build(*args, **kwargs)

            patches.build = full_build
        pipeline = newton.CollisionPipeline(model, deterministic=wp.DeterministicMode.RUN_TO_RUN)
        contacts = pipeline.contacts()
        state_0, state_1, control = model.state(), model.state(), model.control()
        poses, counts = [], []
        for _ in range(frames):
            for _ in range(4):
                pipeline.collide(state_0, contacts)
                solver.step(state_0, state_1, control, contacts, 1.0 / 240.0)
                state_0, state_1 = state_1, state_0
            poses.append(state_0.body_q.numpy().copy())
            counts.append(int(contacts.rigid_contact_count.numpy()[0]))
        solver.check_constraint_capacity()
        return np.stack(poses), counts, patches, contacts


def test_rows_bounded_by_count_match_full_reset(test, device):
    for sleeping in (False, True):
        bounded, counts, patches, contacts = _run(device, full_copy=False, enable_sleeping=sleeping)
        full, _, _, _ = _run(device, full_copy=True, enable_sleeping=sleeping)
        test.assertTrue(np.array_equal(bounded, full), f"poses differ (enable_sleeping={sleeping})")
        # the pile pours, so the count changes and stale rows past it are exercised
        test.assertGreater(len(set(counts)), 1)
        test.assertLess(max(counts), patches.capacity)
        n = int(contacts.rigid_contact_count.numpy()[0])
        test.assertEqual(int(patches._current_extent.numpy()[0]), n)
        test.assertEqual(int(patches._previous_extent.numpy()[0]), n)
        keys = patches.previous.keys.numpy()
        test.assertTrue(np.all(keys[n : patches.capacity] == _SENTINEL))
        test.assertTrue(np.all(patches.previous.valid.numpy()[n:] == 0))
        # rows of this step's frame past the count hold the values a full reset writes
        frame = patches.current
        test.assertTrue(np.all(frame.keys.numpy()[n : patches.capacity] == _SENTINEL))
        test.assertTrue(np.array_equal(frame.indices.numpy()[n : patches.capacity], np.arange(n, patches.capacity)))
        test.assertTrue(np.all(frame.owner.numpy()[n:] == -1))
        test.assertTrue(np.all(frame.valid.numpy()[n:] == 0))
        test.assertTrue(np.all(frame.source.numpy()[n:] == -1))
        test.assertTrue(np.all(patches.view.next_contact.numpy()[n:] == -1))
        test.assertTrue(np.all(patches.view.weight.numpy()[n:] == 0.0))


class TestSteelPatchHistoryCount(unittest.TestCase):
    pass


add_function_test(
    TestSteelPatchHistoryCount,
    "test_rows_bounded_by_count_match_full_reset",
    test_rows_bounded_by_count_match_full_reset,
    devices=get_cuda_test_devices(),
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
