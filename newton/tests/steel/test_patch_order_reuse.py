# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Later substeps keep the sorted friction-patch keys of the step's contact set, with bitwise equal results."""

import unittest
import unittest.mock

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverSteel
from newton.tests.unittest_utils import add_function_test, get_test_devices


def _pile(world_count):
    world = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5)
    for s in (-1, 1):
        world.add_shape_box(-1, xform=wp.transform((0.22 * s, 0.0, 0.1), wp.quat_identity()), hx=0.01, hy=0.22, hz=0.1)
        world.add_shape_box(-1, xform=wp.transform((0.0, 0.22 * s, 0.1), wp.quat_identity()), hx=0.22, hy=0.01, hz=0.1)
    rng = np.random.default_rng(5)
    for i in range(10):
        axis = wp.normalize(wp.vec3(*rng.normal(size=3)))
        q = wp.quat_from_axis_angle(axis, float(rng.uniform(0.0, np.pi)))
        body = world.add_body(
            xform=wp.transform((rng.uniform(-0.12, 0.12), rng.uniform(-0.12, 0.12), 0.05 + 0.05 * i), q)
        )
        if i % 2:
            world.add_shape_box(body, hx=0.03, hy=0.025, hz=0.02, cfg=cfg)
        else:
            world.add_shape_sphere(body, radius=0.025, cfg=cfg)
    builder = newton.ModelBuilder()
    builder.add_ground_plane(cfg=cfg)
    builder.replicate(world, world_count, spacing=(0.6, 0.6, 0.0))
    return builder.finalize()


_SENTINEL = np.int64(0x7FFFFFFFFFFFFFFF)


def _contact_snapshot(contacts):
    """Host copy of the contact data the pair keys come from."""
    n = int(contacts.rigid_contact_count.numpy()[0])
    return (
        n,
        contacts.rigid_contact_shape0.numpy()[:n].copy(),
        contacts.rigid_contact_shape1.numpy()[:n].copy(),
        contacts.rigid_contact_normal.numpy()[:n].copy(),
    )


def _check_order(test, orders, snapshots, kept):
    """Device-independent checks on one run: each order is a stable sort, and a kept order sees unchanged contacts.

    A fresh build sorts the identity indices by key with a stable radix sort, so the indices of one key rise. A kept
    build must see the contact data of the build before it, and it must hold that build's keys and indices.
    """
    for i, (all_keys, all_indices) in enumerate(orders):
        live = all_keys != _SENTINEL
        test.assertTrue(np.all(live[: np.count_nonzero(live)]), "sentinel keys are not at the end")
        keys, indices = all_keys[live], all_indices[live]
        test.assertTrue(np.all(keys[1:] >= keys[:-1]), f"build {i}: keys are not sorted")
        same_key = keys[1:] == keys[:-1]
        test.assertTrue(np.all(indices[1:][same_key] > indices[:-1][same_key]), f"build {i}: sort is not stable")
        test.assertEqual(len(np.unique(indices)), len(indices), f"build {i}: indices repeat")
        if kept[i]:
            test.assertGreater(i, 0)
            previous, current = snapshots[i - 1], snapshots[i]
            test.assertEqual(current[0], previous[0], f"build {i}: kept order but the contact count changed")
            for a, b in zip(current[1:], previous[1:], strict=True):
                np.testing.assert_array_equal(a, b, err_msg=f"build {i}: kept order but the contacts changed")
            np.testing.assert_array_equal(orders[i][0], orders[i - 1][0])
            np.testing.assert_array_equal(orders[i][1], orders[i - 1][1])


def _run(device, *, reuse, substeps=4, frames=40, collide_between_substeps=False, edit_between_steps=False):
    """Step a pile; return per-frame poses and velocities, per-build sorted keys and indices, kept builds and contacts.

    The pipeline and the solver run ``RUN_TO_RUN``: with ``NOT_GUARANTEED`` the CUDA narrow phase writes contacts in
    an order set by atomics, so two runs differ in which contact index each slot holds, and the sorted indices of a
    reference run cannot be compared with those of a second run.
    """
    with wp.ScopedDevice(device):
        model = _pile(3)
        solver = SolverSteel(model, substeps=substeps, deterministic=wp.DeterministicMode.RUN_TO_RUN)
        patches = solver._friction_patches
        pipeline = newton.CollisionPipeline(model, deterministic=wp.DeterministicMode.RUN_TO_RUN)
        contacts = pipeline.contacts()
        state_0, state_1, control = model.state(), model.state(), model.control()
        orders, kept, snapshots = [], [], []
        build = patches.build

        def recording_build(*args, **kwargs):
            if not reuse:
                kwargs["same_contacts"] = False
            before = patches._order_token
            snapshots.append(_contact_snapshot(contacts))
            build(*args, **kwargs)
            cap = patches._active_capacity
            orders.append((patches.current.keys.numpy()[:cap].copy(), patches.current.indices.numpy()[:cap].copy()))
            kept.append(bool(kwargs.get("same_contacts")) and before is not None and before == patches._order_token)

        patches.build = recording_build
        if collide_between_substeps:
            advance = solver._advance
            # A pose away from the pile changes the contact set the later substeps solve.
            moved = model.state()

            def colliding_advance(state_in, *args, **kwargs):
                if solver._substep_same_contacts:
                    q = state_in.body_q.numpy()
                    q[: len(q) // 3, 2] += 0.02
                    moved.body_q.assign(q)
                    pipeline.collide(moved, contacts)
                return advance(state_in, *args, **kwargs)

            solver._advance = colliding_advance
        poses = []
        for frame in range(frames):
            if edit_between_steps and frame in (6, 12):
                # Between two steps: teleport world 0's bodies, reset its solver state and change shape friction.
                # The contact set, its count and the shape data change, so the next step must sort again.
                q = state_0.body_q.numpy()
                q[: len(q) // 3, 2] += 0.15 if frame == 6 else -0.1
                state_0.body_q.assign(q)
                state_0.body_qd.zero_()
                solver.reset(state_0, world_mask=wp.array([True, False, False, False], dtype=wp.bool))
                mu = model.shape_material_mu.numpy()
                mu[::2] = 0.2 if frame == 6 else 0.9
                model.shape_material_mu.assign(mu)
                solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
            pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, 1.0 / 60.0)
            state_0, state_1 = state_1, state_0
            poses.append(np.concatenate([state_0.body_q.numpy().ravel(), state_0.body_qd.numpy().ravel()]))
        return np.stack(poses), orders, kept, snapshots


def test_substeps_keep_sorted_keys_bitwise(test, device):
    reference, reference_orders, reference_kept, reference_snapshots = _run(device, reuse=False)
    result, orders, kept, snapshots = _run(device, reuse=True)
    test.assertFalse(any(reference_kept))
    # Every later substep keeps the order; every first substep follows a collision pass and sorts.
    test.assertEqual(kept, [i % 4 != 0 for i in range(len(kept))])
    _check_order(test, orders, snapshots, kept)
    _check_order(test, reference_orders, reference_snapshots, reference_kept)
    # The two runs must see the same contacts before their orders can be compared slot by slot.
    for (n, *arrays), (ref_n, *ref_arrays) in zip(snapshots, reference_snapshots, strict=True):
        test.assertEqual(n, ref_n)
        for a, b in zip(arrays, ref_arrays, strict=True):
            np.testing.assert_array_equal(a, b)
    test.assertEqual(len(orders), len(reference_orders))
    for (keys, indices), (ref_keys, ref_indices) in zip(orders, reference_orders, strict=True):
        np.testing.assert_array_equal(keys, ref_keys)
        np.testing.assert_array_equal(indices, ref_indices)
    np.testing.assert_array_equal(result, reference)


def test_single_substep_always_sorts(test, device):
    _poses, _orders, kept, _snapshots = _run(device, reuse=True, substeps=1, frames=10)
    test.assertEqual(len(kept), 10)
    test.assertFalse(any(kept))


def test_collision_between_substeps_sorts_again(test, device):
    reference, reference_orders, _, _ = _run(device, reuse=False, frames=20, collide_between_substeps=True)
    result, orders, kept, snapshots = _run(device, reuse=True, frames=20, collide_between_substeps=True)
    # Each substep after the first sees a new collision generation, so no build keeps the order.
    test.assertFalse(any(kept))
    _check_order(test, orders, snapshots, kept)
    # The extra passes change the sorted keys, so a kept order would be wrong.
    changed = [not np.array_equal(orders[i][0], orders[i + 1][0]) for i in range(0, len(orders), 4)]
    test.assertTrue(any(changed))
    for (keys, indices), (ref_keys, ref_indices) in zip(orders, reference_orders, strict=True):
        np.testing.assert_array_equal(keys, ref_keys)
        np.testing.assert_array_equal(indices, ref_indices)
    np.testing.assert_array_equal(result, reference)


def test_model_edits_and_reset_between_steps(test, device):
    reference, reference_orders, reference_kept, _ = _run(device, reuse=False, frames=18, edit_between_steps=True)
    result, orders, kept, snapshots = _run(device, reuse=True, frames=18, edit_between_steps=True)
    test.assertFalse(any(reference_kept))
    # A reset, a teleport and a notified shape change between steps never let a first substep keep the order.
    test.assertEqual(kept, [i % 4 != 0 for i in range(len(kept))])
    _check_order(test, orders, snapshots, kept)
    counts = [snapshots[i][0] for i in range(0, len(snapshots), 4)]
    test.assertGreater(len(set(counts)), 1, "the edits did not change the contact count")
    for (keys, indices), (ref_keys, ref_indices) in zip(orders, reference_orders, strict=True):
        np.testing.assert_array_equal(keys, ref_keys)
        np.testing.assert_array_equal(indices, ref_indices)
    np.testing.assert_array_equal(result, reference)


class TestSteelPatchOrderReuse(unittest.TestCase):
    pass


for _fn in (
    test_substeps_keep_sorted_keys_bitwise,
    test_single_substep_always_sorts,
    test_model_edits_and_reset_between_steps,
):
    add_function_test(TestSteelPatchOrderReuse, _fn.__name__, _fn, devices=get_test_devices())
# The CPU build reads the collision generation from host memory; a CUDA build relies on ``step`` running no
# collision pass between its substeps.
add_function_test(
    TestSteelPatchOrderReuse,
    "test_collision_between_substeps_sorts_again",
    test_collision_between_substeps_sorts_again,
    devices=["cpu"],
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
