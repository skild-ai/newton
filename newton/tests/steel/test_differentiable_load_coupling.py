# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Friction that changes a normal load, and friction patches between two moving bodies.

A pusher's friction and the ground's normal rows under a pushed box share a load that the box's sliding friction
depends on; the implicit adjoint cannot set that split and flags it. A small box sliding on a larger box carries its
friction locations along; ``patch_location_derivative="face_edge"`` moves them with it in the derivative.
"""

import unittest

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverSteel, steel
from newton.tests.unittest_utils import add_function_test, get_test_devices

_PUSH_DT = 1.0 / 60.0
_STACK_DT = 1.0 / 60.0


def _build_push(device, pusher_mu):
    """A prismatic sphere pusher touching a free box that rests on the ground (the steel_diff_push scene)."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    pusher_pose = wp.transform(wp.vec3(-(0.05 + 0.03 + 0.001), 0.0, 0.05), wp.quat_identity())
    pusher = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 1.0e-3), xform=pusher_pose)
    builder.add_shape_sphere(pusher, radius=0.03, cfg=newton.ModelBuilder.ShapeConfig(mu=pusher_mu, restitution=0.0))
    joint = builder.add_joint_prismatic(-1, pusher, axis=(1.0, 0.0, 0.0), parent_xform=pusher_pose)
    builder.add_articulation([joint])
    box = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.05), wp.quat_identity()))
    box_cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, restitution=0.0, density=500.0)
    builder.add_shape_box(box, hx=0.05, hy=0.05, hz=0.05, cfg=box_cfg)
    builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.5, restitution=0.0))
    return builder.finalize(device=device, requires_grad=True)


def _push_flags(device, pusher_mu, steps=12):
    """Flags of each taped step of the push with world diagnostics, after a backward of the final velocities."""
    with wp.ScopedDevice(device):
        model = _build_push(device, pusher_mu)
        # "min" makes a zero pusher coefficient remove the pusher-box friction.
        solver = SolverSteel(
            model,
            iterations=32,
            friction_combine="min",
            differentiable=True,
            differentiable_options=steel.DifferentiableOptions(world_diagnostics=True, checked_parameters=()),
        )
        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()
        states = [model.state(requires_grad=True) for _ in range(steps + 1)]
        controls = [model.control(requires_grad=True) for _ in range(steps)]
        newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
        force = np.zeros(model.joint_dof_count, dtype=np.float32)
        force[0] = 3.0
        tape = wp.Tape()
        for k in range(steps):
            controls[k].joint_f.assign(force)
            pipeline.collide(states[k], contacts)
            with tape:
                solver.step(states[k], states[k + 1], controls[k], contacts, _PUSH_DT)
        seed = np.ones(states[-1].joint_qd.shape[0], dtype=np.float32)
        tape.backward(grads={states[-1].joint_qd: wp.array(seed, device=device)})
        return [int(solver.differentiable_diagnostics(states[k]).flags.numpy()[0]) for k in range(1, steps + 1)]


def test_implicit_flags_undetermined_load_split(test, device):
    """The pusher's friction and the ground under the sliding box set IMPLICIT_UNDETERMINED once they touch.

    On one step of this scene the implicit gradient of the box velocity in the pusher force is 10 % below central
    differences (0.01023 against 0.01137); no damping or refinement setting reaches the executed value.
    """
    bit = steel.DifferentiableDiagnostics.IMPLICIT_UNDETERMINED
    flags = _push_flags(device, 0.5)
    flagged = [f & bit != 0 for f in flags]
    # The pusher starts 1 mm from the box: the first step has no pusher contact.
    test.assertFalse(flagged[0], flags)
    test.assertTrue(all(flagged[2:]), flags)


def test_implicit_no_undetermined_flag_without_pusher_friction(test, device):
    """Without pusher-box friction the ground's normal rows alone carry the load: no flag."""
    bit = steel.DifferentiableDiagnostics.IMPLICIT_UNDETERMINED
    flags = _push_flags(device, 0.0)
    test.assertTrue(all(f & bit == 0 for f in flags), flags)


def _build_stack(device):
    """A small box on a larger box that slides on the ground; the small box slides faster and sideways."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, restitution=0.0)
    bottom = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0495), wp.quat_identity()))
    builder.add_shape_box(bottom, hx=0.1, hy=0.08, hz=0.05, cfg=cfg)
    top = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.149), wp.quat_identity()))
    builder.add_shape_box(top, hx=0.05, hy=0.04, hz=0.05, cfg=cfg)
    builder.add_ground_plane(cfg=cfg)
    model = builder.finalize(device=device, requires_grad=True)
    # Distinct coefficients per shape, so each entry of the gradient is its own.
    model.shape_material_mu.assign(np.array([0.35, 0.4, 0.45], dtype=np.float32))
    qd = np.zeros(12, dtype=np.float32)
    qd[0] = 0.6
    qd[6] = 0.9
    qd[7] = 0.2
    return model, qd


def _stack_rollout(device, options, steps, q_shift=None, mu_shift=None, tape=None, seed=None):
    model, qd = _build_stack(device)
    if mu_shift is not None:
        model.shape_material_mu.assign((model.shape_material_mu.numpy() + mu_shift).astype(np.float32))
    solver = SolverSteel(
        model,
        differentiable=True,
        differentiable_options=steel.DifferentiableOptions(checked_parameters=(), **options),
    )
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    states = [model.state(requires_grad=True) for _ in range(steps + 1)]
    states[0].joint_qd.assign(qd)
    if q_shift is not None:
        states[0].joint_q.assign((states[0].joint_q.numpy() + q_shift).astype(np.float32))
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    control = model.control()
    for k in range(steps):
        pipeline.collide(states[k], contacts)
        if tape is not None:
            with tape:
                solver.step(states[k], states[k + 1], control, contacts, _STACK_DT)
        else:
            solver.step(states[k], states[k + 1], control, contacts, _STACK_DT)
    loss = float(np.dot(states[-1].joint_qd.numpy().astype(np.float64), seed))
    if tape is not None:
        tape.backward(grads={states[-1].joint_qd: wp.array(seed.astype(np.float32), device=device)})
    return loss, model, states


_FACE_EDGE = {"patch_location_derivative": "face_edge"}
_UNROLLED_FACE_EDGE = {"pgs_adjoint": "unrolled", "forward": "production", **_FACE_EDGE}


def test_face_edge_patch_location_position_gradient(test, device):
    """One step: the small box's yaw rate in the bodies' x, y positions agrees with central differences.

    The midpoint model gives a derivative about 40 times too large here (-8.9 against -0.23).
    """
    seed = np.zeros(12)
    seed[11] = 1.0  # yaw rate of the small box
    coordinates = [0, 1, 7, 8]  # x, y of the larger and the small box
    with wp.ScopedDevice(device):
        for options in (_FACE_EDGE, _UNROLLED_FACE_EDGE):
            _, _, states = _stack_rollout(device, options, 1, tape=wp.Tape(), seed=seed)
            tape_grad = states[0].joint_q.grad.numpy()[coordinates].astype(np.float64)
            eps = 1.0e-4
            fd = []
            for i in coordinates:
                shift = np.zeros(14)
                shift[i] = eps
                plus, _, _ = _stack_rollout(device, options, 1, q_shift=shift, seed=seed)
                minus, _, _ = _stack_rollout(device, options, 1, q_shift=-shift, seed=seed)
                fd.append((plus - minus) / (2.0 * eps))
            fd = np.array(fd)
            test.assertGreater(np.abs(fd).max(), 0.1)
            error = np.abs(tape_grad - fd).max() / np.abs(fd).max()
            test.assertLess(error, 1.0e-2, f"{options}: tape {tape_grad} central difference {fd}")


def test_face_edge_patch_location_mu_gradient(test, device):
    """Eight steps: the friction coefficient gradient agrees with central differences (midpoint: about 10 % low)."""
    seed = 1.0 + 0.3 * np.cos(np.arange(12))
    with wp.ScopedDevice(device):
        for options in (_FACE_EDGE, _UNROLLED_FACE_EDGE):
            _, model, _ = _stack_rollout(device, options, 8, tape=wp.Tape(), seed=seed)
            tape_grad = model.shape_material_mu.grad.numpy().astype(np.float64)
            eps = 1.0e-3
            fd = []
            for s in range(tape_grad.shape[0]):
                shift = np.zeros(tape_grad.shape[0])
                shift[s] = eps
                plus, _, _ = _stack_rollout(device, options, 8, mu_shift=shift, seed=seed)
                minus, _, _ = _stack_rollout(device, options, 8, mu_shift=-shift, seed=seed)
                fd.append((plus - minus) / (2.0 * eps))
            fd = np.array(fd)
            error = np.abs(tape_grad - fd).max() / np.abs(fd).max()
            test.assertLess(error, 1.0e-2, f"{options}: tape {tape_grad} central difference {fd}")


def test_face_edge_keeps_forward_bitwise(test, device):
    """The option changes only the derivative: the taped forward is bitwise equal to the midpoint model's."""
    seed = np.ones(12)
    with wp.ScopedDevice(device):
        _, _, midpoint = _stack_rollout(device, {}, 4, tape=wp.Tape(), seed=seed)
        _, _, face_edge = _stack_rollout(device, _FACE_EDGE, 4, tape=wp.Tape(), seed=seed)
        np.testing.assert_array_equal(midpoint[-1].joint_q.numpy(), face_edge[-1].joint_q.numpy())
        np.testing.assert_array_equal(midpoint[-1].joint_qd.numpy(), face_edge[-1].joint_qd.numpy())


def test_patch_location_derivative_rejects_unknown(test, device):
    with test.assertRaises(ValueError):
        steel.DifferentiableOptions(patch_location_derivative="corner")


class TestSteelDifferentiableLoadCoupling(unittest.TestCase):
    pass


for _test in (
    test_implicit_flags_undetermined_load_split,
    test_implicit_no_undetermined_flag_without_pusher_friction,
    test_face_edge_patch_location_position_gradient,
    test_face_edge_patch_location_mu_gradient,
    test_face_edge_keeps_forward_bitwise,
):
    add_function_test(TestSteelDifferentiableLoadCoupling, _test.__name__, _test, devices=get_test_devices())
add_function_test(
    TestSteelDifferentiableLoadCoupling,
    test_patch_location_derivative_rejects_unknown.__name__,
    test_patch_location_derivative_rejects_unknown,
    devices=["cpu"],
)


if __name__ == "__main__":
    unittest.main()
