# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Row capacity, large row blocks and CUDA graph capture of the differentiable Steel step."""

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.steel.solver_steel import (
    _OVERFLOW_CAUSE_DENSE,
    _OVERFLOW_CAUSE_VMM_DENSE,
    _OVERFLOW_CAUSE_VMM_MF,
    _OVERFLOW_CAUSE_VMM_PATCH,
    _OVERFLOW_CAUSE_VMM_PROP,
)
from newton.solvers import steel
from newton.tests.steel.test_differentiable import _DT, SolverSteel
from newton.tests.unittest_utils import add_function_test, get_test_devices


def _build_free_boxes(device, count, *, requires_grad=True):
    """``count`` free boxes resting on the ground, apart from each other, in one world."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, restitution=0.0)
    builder.add_ground_plane(cfg=cfg)
    for i in range(count):
        body = builder.add_body(xform=wp.transform(wp.vec3(0.5 * i, 0.0, 0.0995), wp.quat_identity()))
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, cfg=cfg)
    return builder.finalize(device=device, requires_grad=requires_grad)


def _contact_rollout(model, solver, steps):
    pipeline = newton.CollisionPipeline(model)
    states = [model.state(requires_grad=model.requires_grad) for _ in range(steps + 1)]
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    for k in range(steps):
        contacts = pipeline.contacts()
        pipeline.collide(states[k], contacts)
        solver.step(states[k], states[k + 1], None, contacts, _DT)
    return states[-1]


def test_auto_capacity_counts_free_body_rows(test, device):
    """The automatic articulation_constraint_max covers the free-body rows the differentiable step adds to it."""
    reference_model = _build_free_boxes(device, 12, requires_grad=False)
    reference = _contact_rollout(reference_model, SolverSteel(reference_model, friction_anchor_beta=0.0), 3)
    model = _build_free_boxes(device, 12)
    solver = SolverSteel(
        model,
        differentiable_options=steel.DifferentiableOptions(pgs_adjoint="unrolled", forward="mirrored"),
        differentiable=True,
        friction_anchor_beta=0.0,
    )
    result = _contact_rollout(model, solver, 3)
    solver.check_constraint_capacity()
    for attribute in ("joint_q", "joint_qd"):
        np.testing.assert_allclose(
            getattr(result, attribute).numpy(), getattr(reference, attribute).numpy(), rtol=0.0, atol=1.0e-5
        )
    test.assertGreaterEqual(solver.articulation_constraint_max, 12 * 4 * 3)


def test_mirrored_forward_latches_row_status(test, device):
    """The mirrored forward latches dense row loss with no mapping-only cause, and enough capacity latches none."""
    vmm_causes = [
        _OVERFLOW_CAUSE_VMM_PATCH,
        _OVERFLOW_CAUSE_VMM_MF,
        _OVERFLOW_CAUSE_VMM_DENSE,
        _OVERFLOW_CAUSE_VMM_PROP,
    ]
    for capacity, overflows in ((8, True), (256, False)):
        model = _build_free_boxes(device, 4)
        solver = SolverSteel(
            model,
            differentiable_options=steel.DifferentiableOptions(pgs_adjoint="unrolled", forward="mirrored"),
            differentiable=True,
            friction_anchor_beta=0.0,
            articulation_constraint_max=capacity,
        )
        _contact_rollout(model, solver, 1)
        causes = solver._overflow_causes.numpy()
        with test.subTest(capacity=capacity):
            test.assertEqual(bool(solver.constraint_overflow.numpy().any()), overflows)
            test.assertEqual(bool(causes[:, _OVERFLOW_CAUSE_DENSE].any()), overflows)
            test.assertFalse(causes[:, vmm_causes].any())


def _build_pendulums(device, count, limited, *, requires_grad=True):
    """``count`` one-hinge articulations in one world; the last ``limited`` start past their upper limit."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    inertia = wp.mat33(np.diag([0.02, 0.03, 0.015]))
    for i in range(count):
        body = builder.add_link(mass=1.0, inertia=inertia, com=wp.vec3(0.25, 0.0, 0.0))
        joint = builder.add_joint_revolute(
            -1,
            body,
            parent_xform=wp.transform(wp.vec3(0.0, float(i), 0.0), wp.quat_identity()),
            axis=(0.0, 1.0, 0.0),
            limit_lower=-1.0,
            limit_upper=0.4 if i >= count - limited else 1.0,
        )
        builder.add_articulation([joint])
    model = builder.finalize(device=device, requires_grad=requires_grad)
    q = model.joint_q.numpy()
    q[count - limited :] = 0.45
    model.joint_q.assign(q)
    return model


def test_row_blocks_past_int32_launch_range(test, device):
    """articulations x rows^2 > 2**31: the Delassus build indexes every articulation, as the default step does."""
    count, limited, rows = 2100, 40, 1024
    test.assertGreater(count * rows * rows, 2**31)
    options = {"enable_joint_limits": True, "joint_limit_activation_gap": 0.05, "articulation_constraint_max": rows}
    results = {}
    for differentiable in (False, True):
        model = _build_pendulums(device, count, limited, requires_grad=differentiable)
        solver = SolverSteel(model, differentiable=differentiable, iterations=8, **options)
        states = [model.state(requires_grad=differentiable) for _ in range(2)]
        newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
        solver.step(states[0], states[1], None, None, _DT)
        results[differentiable] = states[1].joint_qd.numpy()
        if differentiable:
            row_count = int(states[1]._steel_differentiable_buffers.contacts.row_count.numpy()[0])
            test.assertEqual(row_count, limited)
    test.assertGreater(float(np.abs(results[False][-limited:]).min()), 0.1)
    np.testing.assert_allclose(results[True], results[False], rtol=0.0, atol=1.0e-5)


def _build_arm_on_boxes(device, worlds):
    """A two-link arm pressing a free box on the ground, replicated over ``worlds``."""
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, restitution=0.0)
    world = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    box = world.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0995), wp.quat_identity()))
    world.add_shape_box(box, hx=0.1, hy=0.1, hz=0.1, cfg=cfg)
    inertia = wp.mat33(np.eye(3) * 0.01)
    link0 = world.add_link(mass=1.0, inertia=inertia, xform=wp.transform(wp.vec3(-0.3, 0.0, 0.4), wp.quat_identity()))
    link1 = world.add_link(mass=0.5, inertia=inertia, xform=wp.transform(wp.vec3(0.0, 0.0, 0.4), wp.quat_identity()))
    world.add_shape_capsule(link1, radius=0.03, half_height=0.12, cfg=cfg)
    joints = [
        world.add_joint_revolute(
            -1, link0, parent_xform=wp.transform(wp.vec3(-0.3, 0.0, 0.4), wp.quat_identity()), axis=(0.0, 1.0, 0.0)
        ),
        world.add_joint_revolute(
            link0, link1, parent_xform=wp.transform(wp.vec3(0.3, 0.0, 0.0), wp.quat_identity()), axis=(0.0, 1.0, 0.0)
        ),
    ]
    world.add_articulation(joints)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    builder.replicate(world, worlds)
    builder.add_ground_plane(cfg=cfg)
    return builder.finalize(device=device, requires_grad=True)


class _TapedContactStep:
    """One taped contact step and its backward, launched eagerly or through a captured graph."""

    def __init__(self, device, adjoint, worlds=8):
        self.device = device
        self.model = model = _build_arm_on_boxes(device, worlds)
        self.solver = SolverSteel(
            model,
            differentiable=True,
            # State and force gradients only: check no model-array gradients; the barrier gives no
            # friction-coefficient gradient, so it says so instead of warning.
            differentiable_options=steel.DifferentiableOptions(
                forward="mirrored",
                pgs_adjoint=adjoint,
                checked_parameters=(),
                friction_gradients=False if adjoint == "barrier" else None,
            ),
            friction_anchor_beta=0.0,
            iterations=16,
            articulation_constraint_max=64,
        )
        self.pipeline = newton.CollisionPipeline(model, rigid_contact_max=32 * worlds)
        self.contacts = self.pipeline.contacts()
        self.states = [model.state(requires_grad=True) for _ in range(2)]
        self.control = model.control(requires_grad=True)
        coords, dofs = model.joint_coord_count, model.joint_dof_count
        self.joint_q, self.joint_qd, self.joint_f = (
            wp.zeros(n, dtype=float, device=device) for n in (coords, dofs, dofs)
        )
        self.seed_q, self.seed_qd = (
            wp.zeros(coords, dtype=float, device=device),
            wp.zeros(dofs, dtype=float, device=device),
        )
        self.grad_qd, self.grad_f = (
            wp.zeros(dofs, dtype=float, device=device),
            wp.zeros(dofs, dtype=float, device=device),
        )
        self.tape = wp.Tape()

    def load(self, rng):
        model = self.model
        q = model.joint_q.numpy().copy()
        joint_f = np.zeros(model.joint_dof_count, np.float32)
        joint_f.reshape(model.world_count, -1)[:, -2:] = rng.normal(scale=4.0, size=(model.world_count, 2))
        self.joint_q.assign(q)
        self.joint_qd.assign((0.2 * rng.normal(size=model.joint_dof_count)).astype(np.float32))
        self.joint_f.assign(joint_f)
        self.seed_q.assign(rng.normal(size=model.joint_coord_count).astype(np.float32))
        self.seed_qd.assign(rng.normal(size=model.joint_dof_count).astype(np.float32))

    def run(self):
        state_in, state_out = self.states
        for array in (*(getattr(state, name) for state in self.states for name in ("joint_q", "joint_qd")),):
            array.grad.zero_()
        self.control.joint_f.grad.zero_()
        wp.copy(state_in.joint_q, self.joint_q)
        wp.copy(state_in.joint_qd, self.joint_qd)
        wp.copy(self.control.joint_f, self.joint_f)
        newton.eval_fk(self.model, state_in.joint_q, state_in.joint_qd, state_in)
        self.pipeline.collide(state_in, self.contacts)
        with self.tape:
            self.solver.step(state_in, state_out, self.control, self.contacts, _DT)
        self.tape.backward(grads={state_out.joint_q: self.seed_q, state_out.joint_qd: self.seed_qd})
        wp.copy(self.grad_qd, state_in.joint_qd.grad)
        wp.copy(self.grad_f, self.control.joint_f.grad)
        self.tape.zero()

    def gradients(self):
        return np.concatenate([self.grad_qd.numpy(), self.grad_f.numpy()])


def test_captured_backward_matches_eager(test, device):
    """A captured taped step and backward, replayed on new data, gives the eager gradients."""
    for adjoint in ("unrolled", "implicit", "barrier"):
        step = _TapedContactStep(device, adjoint)
        rng = np.random.default_rng(0)
        step.load(rng)
        step.run()
        step.tape.reset()
        with wp.ScopedCapture(device=device) as capture:
            step.run()
        step.tape.reset()
        for trial in range(3):
            step.load(np.random.default_rng(trial + 1))
            wp.capture_launch(capture.graph)
            captured = step.gradients()
            step.run()
            step.tape.reset()
            eager = step.gradients()
            with test.subTest(adjoint=adjoint, trial=trial):
                test.assertGreater(int(step.contacts.rigid_contact_count.numpy()[0]), 0)
                test.assertTrue(np.all(np.isfinite(captured)))
                np.testing.assert_allclose(captured, eager, rtol=1.0e-4, atol=1.0e-5 * float(np.abs(eager).max()))


class TestSteelDifferentiableCapacity(unittest.TestCase):
    pass


for _device in get_test_devices():
    for _test in (test_auto_capacity_counts_free_body_rows, test_mirrored_forward_latches_row_status):
        add_function_test(TestSteelDifferentiableCapacity, _test.__name__, _test, devices=[_device])
    if _device.is_cuda:
        # A CPU launch of 2**31 Delassus threads takes minutes; graph capture is CUDA only.
        for _test in (test_row_blocks_past_int32_launch_range, test_captured_backward_matches_eager):
            add_function_test(TestSteelDifferentiableCapacity, _test.__name__, _test, devices=[_device])


if __name__ == "__main__":
    unittest.main()
