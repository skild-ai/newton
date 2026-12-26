# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""``drive_mode="rows"`` drive rows under the implicit and barrier adjoints of the differentiable Steel step.

A drive row inside its effort bound is held at the fixed point of its force-drive update, a compliant row; a row at
the bound keeps its impulse at the bound. The barrier adjoint leaves worlds with drive rows to the implicit adjoint.
"""

import unittest

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverSteel, steel
from newton.tests.steel.test_differentiable_bwd_opt import _build_multiworld_arm_box_model
from newton.tests.unittest_utils import add_function_test, get_test_devices

_DT = 1.0 / 60.0
_ADJOINTS = {
    "implicit_production": {"pgs_adjoint": "implicit", "forward": "production"},
    "implicit_mirrored": {"pgs_adjoint": "implicit", "forward": "mirrored"},
    "barrier_mirrored": {"pgs_adjoint": "barrier", "forward": "mirrored"},
    "unrolled_mirrored": {"pgs_adjoint": "unrolled", "forward": "mirrored"},
}


def _arm_solver(model, adjoint, **options):
    options = {**_ADJOINTS[adjoint], "parameter_check": "off", "friction_gradients": False, **options}
    return SolverSteel(
        model,
        iterations=200,
        articulation_constraint_max=96,
        nesterov_momentum=False,
        contact_warmstart=False,
        friction_anchor_beta=0.0,
        drive_mode="rows",
        differentiable=True,
        differentiable_options=steel.DifferentiableOptions(**options),
    )


class _ArmProblem:
    """A driven two-link arm whose tip pushes a free box on the ground: a 3-step window after 4 settling steps."""

    def __init__(self, device, effort_limit=None, steps=3, seed=11):
        self.device, self.steps = device, steps
        self.model = model = _build_multiworld_arm_box_model(device, worlds=1)
        if effort_limit is not None:
            effort = model.joint_effort_limit.numpy()
            effort[0] = effort_limit
            model.joint_effort_limit.assign(effort)
        self.pipeline = newton.CollisionPipeline(
            model, rigid_contact_max=512, deterministic=wp.DeterministicMode.RUN_TO_RUN
        )
        rng = np.random.default_rng(seed)
        dofs = model.joint_dof_count
        control = model.control()
        target = control.joint_target_q.numpy()
        target[:2] += np.array([0.6, -0.5], np.float32)
        state, scratch = model.state(), model.state()
        state.joint_q.assign(model.joint_q)
        state.joint_qd.assign(rng.normal(scale=0.35, size=dofs).astype(np.float32))
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        control.joint_target_q.assign(target)
        settle = _arm_solver(model, "unrolled_mirrored")
        contacts = self.pipeline.contacts()
        for _ in range(4):
            self.pipeline.collide(state, contacts)
            settle.step(state, scratch, control, contacts, _DT)
            state, scratch = scratch, state
        self.joint_q, self.joint_qd, self.target = state.joint_q.numpy(), state.joint_qd.numpy(), target
        self.wq = rng.normal(size=model.joint_coord_count)
        self.wqd = rng.normal(size=dofs)
        self.base = {name: getattr(model, name).numpy().copy() for name in ("joint_target_ke", "joint_target_kd")}
        self.base["joint_effort_limit"] = model.joint_effort_limit.numpy().copy()
        self.directions = {
            "joint_qd": rng.normal(size=dofs),
            "joint_target_q": np.concatenate([rng.normal(size=2), np.zeros(len(target) - 2)]),
            "joint_target_ke": rng.normal(size=dofs) * self.base["joint_target_ke"],
            "joint_target_kd": rng.normal(size=dofs) * self.base["joint_target_kd"],
        }
        if effort_limit is not None:
            direction = np.zeros(dofs)
            direction[0] = effort_limit
            self.directions["joint_effort_limit"] = direction

    def rollout(self, adjoint, name=None, step=0.0, tape=None, **options):
        model = self.model
        for key, value in self.base.items():
            offset = step * self.directions[key] if key == name else 0.0
            getattr(model, key).assign((value + offset).astype(np.float32))
        solver = _arm_solver(model, adjoint, **options)
        states = [model.state(requires_grad=True) for _ in range(self.steps + 1)]
        control = model.control(requires_grad=True)
        offset = step * self.directions["joint_target_q"] if name == "joint_target_q" else 0.0
        control.joint_target_q.assign((self.target + offset).astype(np.float32))
        offset = step * self.directions["joint_qd"] if name == "joint_qd" else 0.0
        states[0].joint_q.assign(self.joint_q)
        states[0].joint_qd.assign((self.joint_qd + offset).astype(np.float32))
        newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
        contacts = [self.pipeline.contacts() for _ in range(self.steps)]
        if tape is not None:
            tape.__enter__()
        try:
            for k in range(self.steps):
                self.pipeline.collide(states[k], contacts[k])
                solver.step(states[k], states[k + 1], control, contacts[k], _DT)
        finally:
            if tape is not None:
                tape.__exit__(None, None, None)
        final = states[-1]
        loss = float(self.wq @ final.joint_q.numpy() + self.wqd @ final.joint_qd.numpy())
        return loss, states, control, solver

    def gradients(self, adjoint, **options):
        model = self.model
        for key in self.base:
            getattr(model, key).grad.zero_()
        tape = wp.Tape()
        _, states, control, solver = self.rollout(adjoint, tape=tape, **options)
        final = states[-1]
        tape.backward(
            grads={
                final.joint_q: wp.array(self.wq.astype(np.float32), dtype=float, device=self.device),
                final.joint_qd: wp.array(self.wqd.astype(np.float32), dtype=float, device=self.device),
            }
        )
        grads = {
            "joint_qd": states[0].joint_qd.grad.numpy(),
            "joint_target_q": control.joint_target_q.grad.numpy(),
        }
        for key in self.base:
            grads[key] = getattr(model, key).grad.numpy().copy()
        result = {name: float(grads[name] @ direction) for name, direction in self.directions.items()}
        tape.zero()
        return result, solver

    def finite_differences(self, eps=1.0e-3):
        return {
            name: (
                self.rollout("implicit_production", name, eps)[0] - self.rollout("implicit_production", name, -eps)[0]
            )
            / (2.0 * eps)
            for name in self.directions
        }


def test_drive_rows_match_finite_differences(test, device):
    """Implicit (production and mirrored forward) and barrier gradients through drive rows and contacts.

    Without backward damping the linearization is exact: free drive rows, and one drive row held at its effort
    bound while the other stays free, both agree with central differences of the forward.
    """
    for effort_limit in (None, 1.0):
        problem = _ArmProblem(device, effort_limit=effort_limit)
        fd = problem.finite_differences()
        for adjoint in ("implicit_production", "implicit_mirrored", "barrier_mirrored"):
            ad, solver = problem.gradients(adjoint, implicit_regularization=0.0)
            np.testing.assert_array_equal(solver._differentiable_step.implicit_status.numpy(), [0, 0])
            for name, value in fd.items():
                with test.subTest(effort_limit=effort_limit, adjoint=adjoint, parameter=name):
                    test.assertTrue(np.isfinite(ad[name]))
                    test.assertAlmostEqual(ad[name], value, delta=5.0e-3 * max(abs(value), 0.1))
            if adjoint == "barrier_mirrored":
                # The barrier adjoint leaves the drive-row world to the implicit adjoint, and counts it.
                test.assertGreater(int(solver._differentiable_step.barrier_status.numpy()[2]), 0)
        if effort_limit is not None:
            # The bound's own gradient: dlambda = sign(lambda) dlambda_max at the held row.
            test.assertGreater(abs(fd["joint_effort_limit"]), 1.0e-2)


def test_drive_rows_default_damping_refines(test, device):
    """The default backward damping biases the contact rows of a drive-row world; refinement removes the bias."""
    problem = _ArmProblem(device)
    fd = problem.finite_differences()
    damped, _ = problem.gradients("implicit_production")
    refined, _ = problem.gradients("implicit_production", implicit_refinement=6)
    exact, _ = problem.gradients("implicit_production", implicit_regularization=0.0)
    for name, value in fd.items():
        with test.subTest(parameter=name):
            test.assertAlmostEqual(refined[name], exact[name], delta=1.0e-3 * max(abs(exact[name]), 0.1))
            test.assertLessEqual(abs(refined[name] - value), abs(damped[name] - value) + 1.0e-3 * abs(value))


def _build_driven_chains(device, chains, links):
    """``chains`` hanging chains of capsules on driven 3-axis angular D6 joints, each root held by a driven linear D6."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = newton.ModelBuilder.ShapeConfig(density=1500.0)
    segment, radius = 0.05, 0.01
    z_to_x = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.5 * np.pi)
    axis = newton.ModelBuilder.JointDofConfig
    for chain in range(chains):
        y = 0.2 * chain
        bodies, joints = [], []
        for i in range(links):
            body = builder.add_link(xform=wp.transform(wp.vec3(i * segment, y, 1.0), wp.quat_identity()))
            builder.add_shape_capsule(
                body, xform=wp.transform(wp.vec3(), z_to_x), radius=radius, half_height=0.5 * segment - radius, cfg=cfg
            )
            if i == 0:
                hold = [axis(axis=a, target_ke=2000.0, target_kd=80.0, armature=0.01) for a in (0, 1, 2)]
                parent_xform = wp.transform(wp.vec3(0.0, y, 1.0), wp.quat_identity())
                joints.append(builder.add_joint_d6(-1, body, linear_axes=hold, parent_xform=parent_xform))
            else:
                bend = [axis(axis=a, target_ke=2.0, target_kd=0.02, armature=1.0e-4) for a in (0, 1, 2)]
                joints.append(
                    builder.add_joint_d6(
                        bodies[-1],
                        body,
                        angular_axes=bend,
                        parent_xform=wp.transform(wp.vec3(0.5 * segment, 0.0, 0.0), wp.quat_identity()),
                        child_xform=wp.transform(wp.vec3(-0.5 * segment, 0.0, 0.0), wp.quat_identity()),
                    )
                )
            bodies.append(body)
        builder.add_articulation(joints)
    return builder.finalize(device=device, requires_grad=True)


def test_drive_rows_large_worlds_match_unrolled(test, device):
    """More than 128 held drive rows per world: decoupled chains take the island QR, one long chain GMRES.

    Both agree with the unrolled adjoint of the same mirrored forward, the exact derivative of its sweeps.
    """
    dt, steps = 1.0 / 240.0, 2
    for chains, links, iterations in ((4, 12, 300), (1, 46, 400)):
        model = _build_driven_chains(device, chains, links)
        rng = np.random.default_rng(5)
        qd = (0.2 * rng.normal(size=model.joint_dof_count)).astype(np.float32)
        wq, wqd = rng.normal(size=model.joint_coord_count), rng.normal(size=model.joint_dof_count)
        direction = rng.normal(size=model.joint_dof_count)
        results = {}
        for adjoint in ("unrolled", "implicit"):
            options = {"pgs_adjoint": adjoint, "forward": "mirrored", "parameter_check": "off"}
            if adjoint == "implicit":
                options.update(implicit_regularization=0.0, world_diagnostics=True)
            solver = SolverSteel(
                model,
                iterations=iterations,
                drive_mode="rows",
                nesterov_momentum=False,
                articulation_constraint_max=16 * chains * links,
                differentiable=True,
                differentiable_options=steel.DifferentiableOptions(**options),
            )
            model.joint_target_ke.grad.zero_()
            states = [model.state(requires_grad=True) for _ in range(steps + 1)]
            states[0].joint_qd.assign(qd)
            newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
            control = model.control()
            tape = wp.Tape()
            with tape:
                for k in range(steps):
                    solver.step(states[k], states[k + 1], control, None, dt)
            tape.backward(
                grads={
                    states[-1].joint_q: wp.array(wq.astype(np.float32), dtype=float, device=device),
                    states[-1].joint_qd: wp.array(wqd.astype(np.float32), dtype=float, device=device),
                }
            )
            results[adjoint] = (
                float(states[0].joint_qd.grad.numpy() @ direction),
                float(model.joint_target_ke.grad.numpy() @ (direction * model.joint_target_ke.numpy())),
            )
            if adjoint == "implicit":
                step = solver._differentiable_step
                test.assertGreater(int(step._mf_implicit_scratch["active_count"].numpy().max()), 128)
                np.testing.assert_array_equal(step.implicit_status.numpy(), [0, 0])
                if chains == 1:
                    # A single coupled island of more than 128 rows goes to GMRES.
                    residual = solver.differentiable_diagnostics(states[-1]).implicit_gmres_residual.numpy()
                    test.assertGreater(float(residual[0]), 0.0)
                    test.assertLess(float(residual[0]), 1.0e-5)
            tape.zero()
        for unrolled, implicit in zip(results["unrolled"], results["implicit"], strict=True):
            with test.subTest(chains=chains, links=links):
                test.assertAlmostEqual(implicit, unrolled, delta=1.0e-4 * max(abs(unrolled), 0.1))


class TestDifferentiableDriveRows(unittest.TestCase):
    pass


for _test in (
    test_drive_rows_match_finite_differences,
    test_drive_rows_default_damping_refines,
    test_drive_rows_large_worlds_match_unrolled,
):
    add_function_test(TestDifferentiableDriveRows, _test.__name__, _test, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main(verbosity=2)
