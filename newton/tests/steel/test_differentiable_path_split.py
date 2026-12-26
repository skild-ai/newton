# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The impulse split taken from the forward's path (``DifferentiableOptions(redundant_split="path")``).

A sphere pusher on a prismatic joint pushes a free box across the ground (the steel_diff_push scene). The pusher's
vertical friction and the ground normals under the back of the box act on one body point, so the held rows leave a
load split undetermined, and the box's sliding friction follows that load. Serial sweeps keep
``z^T (D + L) lambda`` constant once the pusher's friction pair sticks, but in the first sweep from zero it slides,
so the kept value is not zero. ``"path"`` anchors the condition at the first sweep's impulses and differentiates
that sweep on the tape.
"""

import unittest

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverSteel, steel
from newton.tests.unittest_utils import add_function_test, get_test_devices

_DT = 1.0 / 60.0
_FORCE = 3.0
# A step well after first touch, with the box sliding.
_STEP = 15


def _build_push(device, requires_grad=True):
    """The steel_diff_push scene: friction 0.5 on every shape, default friction anchors."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, restitution=0.0)
    pusher_pose = wp.transform(wp.vec3(-(0.05 + 0.03 + 0.001), 0.0, 0.05), wp.quat_identity())
    pusher = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 1.0e-3), xform=pusher_pose)
    builder.add_shape_sphere(pusher, radius=0.03, cfg=cfg)
    joint = builder.add_joint_prismatic(-1, pusher, axis=(1.0, 0.0, 0.0), parent_xform=pusher_pose)
    builder.add_articulation([joint])
    box = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.05), wp.quat_identity()))
    box_cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, restitution=0.0, density=500.0)
    builder.add_shape_box(box, hx=0.05, hy=0.05, hz=0.05, cfg=box_cfg)
    builder.add_ground_plane(cfg=cfg)
    return builder.finalize(device=device, requires_grad=requires_grad)


def _push_step(device, options, finite_difference=False):
    """Run ``_STEP`` untaped steps, tape one; return d(box vx)/dF, the step's flags, its output state and, with
    ``finite_difference``, the central difference of the untaped step."""
    with wp.ScopedDevice(device):
        model = _build_push(device)
        solver = SolverSteel(
            model,
            iterations=32,
            differentiable=True,
            differentiable_options=steel.DifferentiableOptions(
                world_diagnostics=True, checked_parameters=(), friction_gradients=False, **options
            ),
        )
        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()
        states = [model.state(requires_grad=True) for _ in range(_STEP + 2)]
        control = model.control(requires_grad=True)
        newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
        force = np.zeros(model.joint_dof_count, dtype=np.float32)
        force[0] = _FORCE
        control.joint_f.assign(force)
        for k in range(_STEP):
            pipeline.collide(states[k], contacts)
            solver.step(states[k], states[k + 1], control, contacts, _DT)
        state_in, state_out = states[_STEP], states[_STEP + 1]
        pipeline.collide(state_in, contacts)
        tape = wp.Tape()
        with tape:
            solver.step(state_in, state_out, control, contacts, _DT)
        seed = np.zeros(state_out.joint_qd.shape[0], dtype=np.float32)
        seed[1] = 1.0
        tape.backward(grads={state_out.joint_qd: wp.array(seed, device=device)})
        result = {
            "ad": float(control.joint_f.grad.numpy()[0]),
            "flags": int(solver.differentiable_diagnostics(state_out).flags.numpy()[0]),
            "q": state_out.joint_q.numpy().copy(),
            "qd": state_out.joint_qd.numpy().copy(),
            "qd_grad": state_in.joint_qd.grad.numpy().copy(),
        }
        tape.reset()
        if finite_difference:
            values = []
            for sign in (1.0, -1.0):
                shifted = force.copy()
                shifted[0] += sign * 1.0e-2
                control.joint_f.assign(shifted)
                solver.step(state_in, state_out, control, contacts, _DT)
                values.append(float(state_out.joint_qd.numpy()[1]))
            result["fd"] = (values[0] - values[1]) / 2.0e-2
        return result


def _rel(a, b):
    return abs(a - b) / abs(b)


_PATH = {"redundant_split": "path"}


def test_path_split_matches_executed_derivative(test, device):
    """Undamped, the path split gives the executed derivative (unrolled adjoint and central differences, 0.011368);
    the minimum-norm and the damped split do not (0.01023, 10 % low)."""
    diagnostics = steel.DifferentiableDiagnostics
    path = _push_step(device, {**_PATH, "implicit_regularization": 0.0}, finite_difference=True)
    min_norm = _push_step(device, {})
    # Each adjoint is checked against differences of its own solver's step: on CUDA the unrolled adjoint's forward
    # differs from the implicit one's (box speed 0.5 % apart after 16 steps; their step derivatives 1.3e-3 apart).
    unrolled = _push_step(device, {"pgs_adjoint": "unrolled", "forward": "production"}, finite_difference=True)
    fd = path["fd"]
    test.assertLess(_rel(unrolled["ad"], unrolled["fd"]), 1.0e-3)
    # Measured 1.1e-3 on CPU: the forward's 32 sweeps still drift along the split.
    test.assertLess(_rel(path["ad"], fd), 3.0e-3)
    test.assertGreater(_rel(min_norm["ad"], fd), 5.0e-2)
    test.assertTrue(path["flags"] & diagnostics.SWEEP_SPLIT, path["flags"])
    test.assertFalse(path["flags"] & (diagnostics.REDUNDANT_SPLIT | diagnostics.IMPLICIT_UNDETERMINED), path["flags"])
    test.assertTrue(min_norm["flags"] & diagnostics.IMPLICIT_UNDETERMINED, min_norm["flags"])


def test_path_split_with_default_damping(test, device):
    """With the default damping the path split is within the damping's bias (about 1 %), not 10 % low; two
    refinement corrections remove the bias."""
    min_norm = _push_step(device, {}, finite_difference=True)
    fd = min_norm["fd"]
    damped = _push_step(device, _PATH)
    refined = _push_step(device, {**_PATH, "implicit_refinement": 2})
    test.assertLess(_rel(damped["ad"], fd), 2.0e-2)
    test.assertLess(_rel(damped["ad"], fd), 0.2 * _rel(min_norm["ad"], fd))
    test.assertLess(_rel(refined["ad"], fd), 3.0e-3)


def test_path_split_mirrored_forward(test, device):
    """On the mirrored forward the anchor is the stored first iterate: the same derivative."""
    production = _push_step(device, {**_PATH, "implicit_regularization": 0.0}, finite_difference=True)
    mirrored = _push_step(device, {**_PATH, "implicit_regularization": 0.0, "forward": "mirrored"}, True)
    test.assertLess(_rel(mirrored["ad"], mirrored["fd"]), 3.0e-3)
    test.assertLess(_rel(mirrored["ad"], production["ad"]), 3.0e-3)


def test_path_split_without_sweeps_falls_back(test, device):
    """Anchored at the zero start (``path_sweeps=0``) the condition fails on this scene (the pusher's pair slides in
    the first sweep): the world keeps the minimum-norm derivative bit for bit and is flagged."""
    diagnostics = steel.DifferentiableDiagnostics
    anchored = _push_step(device, {**_PATH, "path_sweeps": 0})
    min_norm = _push_step(device, {})
    test.assertEqual(anchored["ad"], min_norm["ad"])
    np.testing.assert_array_equal(anchored["qd_grad"], min_norm["qd_grad"])
    test.assertTrue(anchored["flags"] & diagnostics.REDUNDANT_SPLIT, anchored["flags"])
    test.assertFalse(anchored["flags"] & diagnostics.SWEEP_SPLIT, anchored["flags"])


def test_path_split_keeps_the_forward(test, device):
    """The replayed sweeps only feed the backward: the step's output is bitwise the default step's."""
    path = _push_step(device, _PATH)
    min_norm = _push_step(device, {})
    np.testing.assert_array_equal(path["q"], min_norm["q"])
    np.testing.assert_array_equal(path["qd"], min_norm["qd"])


def test_path_split_options(test, device):
    # The option takes min_norm, sweep and path; sweep also with the barrier adjoint, path only with implicit.
    for split in ("min_norm", "sweep", "path"):
        test.assertEqual(steel.DifferentiableOptions(redundant_split=split).redundant_split, split)
    steel.DifferentiableOptions(pgs_adjoint="barrier", redundant_split="sweep")
    with test.assertRaises(ValueError):
        steel.DifferentiableOptions(pgs_adjoint="unrolled", redundant_split="path")
    with test.assertRaises(ValueError):
        steel.DifferentiableOptions(pgs_adjoint="barrier", redundant_split="path")
    with test.assertRaises(ValueError):
        steel.DifferentiableOptions(redundant_split="path", path_sweeps=-1)


class TestSteelDifferentiablePathSplit(unittest.TestCase):
    pass


for _device in get_test_devices():
    for _test in (
        test_path_split_matches_executed_derivative,
        test_path_split_with_default_damping,
        test_path_split_mirrored_forward,
        test_path_split_without_sweeps_falls_back,
        test_path_split_keeps_the_forward,
        test_path_split_options,
    ):
        add_function_test(TestSteelDifferentiablePathSplit, _test.__name__, _test, devices=[_device])


if __name__ == "__main__":
    unittest.main()
