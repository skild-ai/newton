# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Row launches of the differentiable step stop at the live rows on the CPU, with bitwise the same results."""

from __future__ import annotations

import unittest
import warnings

import numpy as np
import warp as wp

import newton
from newton._src.solvers.steel import differentiable as steel_differentiable
from newton._src.solvers.steel.differentiable import DifferentiableOptions
from newton.solvers import SolverSteel
from newton.tests.unittest_utils import add_function_test, get_test_devices

_WORLDS = 32
_STEPS = 3
_DT = 1.0 / 60.0
# Backward launches with a row axis: (articulations, rows, DOFs) or (articulations, rows).
_ROW_KERNELS = {
    "mf_rank1_scatter": 1,
    "rhs_adjoint_j": 1,
    "delassus_diag_adjoint_jy": 1,
    "hinv_jt_adjoint_rows": 1,
    "mf_classify_rows": 1,
}


def _world() -> newton.ModelBuilder:
    """A planar pusher (two prismatic joints) against a free box with a second box on top."""
    b = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, restitution=0.0)
    inertia = wp.mat33(np.eye(3) * 0.01)
    start = wp.transform(wp.vec3(-0.12, 0.0, 0.06), wp.quat_identity())
    lx = b.add_link(mass=1.0, inertia=inertia)
    ly = b.add_link(mass=1.0, inertia=inertia, xform=start)
    b.add_shape_sphere(ly, radius=0.05, cfg=cfg)
    joints = [
        b.add_joint_prismatic(-1, lx, axis=(1.0, 0.0, 0.0), parent_xform=start),
        b.add_joint_prismatic(lx, ly, axis=(0.0, 1.0, 0.0)),
    ]
    b.add_articulation(joints)
    for k in range(2):
        box = b.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0499 + 0.1 * k), wp.quat_identity()), mass=0.5)
        b.add_shape_box(box, hx=0.05, hy=0.05, hz=0.05, cfg=cfg)
    return b


def _gradients(device) -> dict[str, np.ndarray]:
    """Gradients of a taped window, the forward output and the backward's row-launch extents."""
    top = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    top.replicate(_world(), _WORLDS)
    top.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.5, restitution=0.0))
    model = top.finalize(device=device, requires_grad=True)
    model.rigid_contact_max = 16 * _WORLDS
    # Worlds differ in their row counts: every third world lifts its top box clear of the bottom one.
    q = model.joint_q.numpy().reshape(_WORLDS, -1)
    q[::3, 11] += 0.6
    model.joint_q.assign(q.reshape(-1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        solver = SolverSteel(
            model,
            iterations=24,
            friction_anchor_beta=0.0,
            enable_restitution=False,
            # Two runs are compared bitwise; on CUDA the default solver and pipeline are not run-to-run deterministic.
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            differentiable=True,
            differentiable_options=DifferentiableOptions(
                pgs_adjoint="implicit", world_diagnostics=True, checked_parameters=()
            ),
        )
    pipeline = newton.CollisionPipeline(
        model, rigid_contact_max=16 * _WORLDS, deterministic=wp.DeterministicMode.RUN_TO_RUN
    )
    contacts = pipeline.contacts()
    states = [model.state(requires_grad=True) for _ in range(_STEPS + 1)]
    newton.eval_fk(model, model.joint_q, model.joint_qd, states[0])
    rng = np.random.default_rng(3)
    dofs = model.joint_dof_count // _WORLDS
    controls = []
    tape = wp.Tape()
    for k in range(_STEPS):
        control = model.control()
        f = np.zeros((_WORLDS, dofs), np.float32)
        f[:, 0] = 6.0 + rng.normal(scale=0.5, size=_WORLDS)
        f[:, 1] = rng.normal(scale=0.5, size=_WORLDS)
        control.joint_f.assign(f.reshape(-1))
        controls.append(control)
        pipeline.collide(states[k], contacts)
        with tape:
            solver.step(states[k], states[k + 1], control, contacts, _DT)
    seed = rng.normal(size=model.joint_coord_count).astype(np.float32)
    extents = {name: set() for name in _ROW_KERNELS}
    launch = wp.launch

    def recording_launch(kernel, *args, **kwargs):
        axis = _ROW_KERNELS.get(getattr(kernel, "key", None))
        if axis is not None:
            dim = kwargs.get("dim", args[0] if args else None)
            extents[kernel.key].add(int(dim[axis]))
        return launch(kernel, *args, **kwargs)

    wp.launch = recording_launch
    try:
        tape.backward(grads={states[-1].joint_q: wp.array(seed, dtype=float, device=device)})
    finally:
        wp.launch = launch
    buffers = states[-1]._steel_differentiable_buffers.contacts
    flags = solver.differentiable_diagnostics(states[-1]).flags.numpy()
    return {
        "joint_f": np.stack([c.joint_f.grad.numpy() for c in controls]),
        "joint_q": states[0].joint_q.grad.numpy(),
        "joint_qd": states[0].joint_qd.grad.numpy(),
        "q_out": states[-1].joint_q.numpy(),
        "flags": flags,
        "extents": extents,
        "capacity": buffers.rows,
        "row_count": buffers.row_count.numpy(),
    }


def test_row_launches_stop_at_live_rows(test, device):
    """The CPU backward launches its row kernels over the busiest world's rows, CUDA over the capacity."""
    out = _gradients(device)
    rows = out["row_count"]
    test.assertGreater(rows.min(), 0)
    test.assertLess(rows.min(), rows.max(), "the worlds must differ in their row counts")
    test.assertLess(rows.max(), out["capacity"], "the capacity must exceed the live rows")
    expected = int(rows.max()) if wp.get_device(device).is_cpu else out["capacity"]
    for name, seen in out["extents"].items():
        test.assertTrue(seen, f"{name} was not launched")
        test.assertEqual(seen, {expected}, f"{name} row extents {seen}, expected {expected}")


def test_live_row_launches_are_bitwise_capacity_launches(test, device):
    """Launching over the capacity, as before, gives bitwise the same gradients and forward output."""
    trimmed = _gradients(device)
    live_rows = steel_differentiable._live_rows
    steel_differentiable._live_rows = lambda row_count, rows: rows
    try:
        full = _gradients(device)
    finally:
        steel_differentiable._live_rows = live_rows
    test.assertTrue(all(seen == {full["capacity"]} for seen in full["extents"].values()))
    for key in ("joint_f", "joint_q", "joint_qd", "q_out"):
        test.assertTrue(np.all(np.isfinite(trimmed[key])), key)
        test.assertGreater(float(np.abs(trimmed[key]).max()), 0.0, key)
        np.testing.assert_array_equal(trimmed[key], full[key], err_msg=key)
    np.testing.assert_array_equal(trimmed["flags"], full["flags"])


class TestSteelDifferentiableLiveRows(unittest.TestCase):
    pass


devices = get_test_devices()
add_function_test(
    TestSteelDifferentiableLiveRows,
    "test_row_launches_stop_at_live_rows",
    test_row_launches_stop_at_live_rows,
    devices=devices,
)
add_function_test(
    TestSteelDifferentiableLiveRows,
    "test_live_row_launches_are_bitwise_capacity_launches",
    test_live_row_launches_are_bitwise_capacity_launches,
    devices=devices,
)

if __name__ == "__main__":
    unittest.main(verbosity=2)
