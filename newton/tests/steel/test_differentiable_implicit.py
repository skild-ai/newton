# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import contextlib
import unittest
import warnings

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverSteel, steel
from newton.tests.steel._fixtures import set_torsion_radius
from newton.tests.steel.test_differentiable import (
    _CONTACT_OPTIONS,
    _DT,
    _PRODUCTION_PROFILE,
    _build_box_chain_on_plane,
    _build_chain,
    _build_slider_on_plane,
    _random_inputs,
    _rollout,
    _weighted_loss,
)
from newton.tests.unittest_utils import add_function_test, get_test_devices

_FRICTION_OPTIONS = {**_CONTACT_OPTIONS, "contact_friction_gap_max": None}


def _contact_gradients(
    model, inputs, steps, *, iterations, adjoint, options, perturb=None, tiled_sweeps=True, regularization=1.0e-6
):
    """Loss and input gradients of a contact rollout with the PGS solve differentiated by ``adjoint``."""
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64)
    solver = SolverSteel(
        model,
        differentiable=True,
        iterations=iterations,
        # Input gradients only: check no model-array gradients; the barrier gives no friction-coefficient gradient.
        differentiable_options=steel.DifferentiableOptions(
            forward="mirrored",
            pgs_adjoint=adjoint,
            truncated_sweeps=iterations,
            implicit_regularization=regularization,
            checked_parameters=(),
            friction_gradients=False if adjoint == "barrier" else None,
        ),
        **options,
    )
    plan = solver._differentiable_step
    plan._tiled_sweeps = tiled_sweeps
    values = dict(inputs)
    if perturb is not None:
        key, delta = perturb
        values[key] = values[key] + delta
    states = [model.state(requires_grad=True) for _ in range(steps + 1)]
    states[0].joint_q.assign(values["joint_q"])
    states[0].joint_qd.assign(values["joint_qd"])
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    control = model.control()
    control.joint_f.assign(values["joint_f"])
    contacts = pipeline.contacts()
    rng = np.random.default_rng(3)
    device = model.device
    wq = wp.array(rng.normal(size=model.joint_coord_count).astype(np.float32), device=device)
    wqd = wp.array(rng.normal(size=model.joint_dof_count).astype(np.float32), device=device)
    tape = wp.Tape()
    for k in range(steps):
        pipeline.collide(states[k], contacts)
        with tape:
            solver.step(states[k], states[k + 1], control, contacts, _DT)
    loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)
    with tape:
        wp.launch(
            _weighted_loss,
            dim=max(model.joint_coord_count, model.joint_dof_count),
            inputs=[states[-1].joint_q, wq, states[-1].joint_qd, wqd],
            outputs=[loss],
            device=device,
        )
    tape.backward(loss)
    gradients = {
        "joint_q": states[0].joint_q.grad.numpy().copy(),
        "joint_qd": states[0].joint_qd.grad.numpy().copy(),
        "joint_f": control.joint_f.grad.numpy().copy(),
    }
    return float(loss.numpy()[0]), gradients, plan


def _slider_inputs(push):
    return {
        "joint_q": np.zeros(3, np.float32),
        "joint_qd": np.array([0.02, -0.01, 0.0], np.float32),
        "joint_f": np.array([push, 0.4 * push, 0.0], np.float32),
    }


def _assert_gradients_close(test, actual, expected, rtol):
    # One scale for all inputs: sticking friction leaves some input gradients at rounding level.
    scale = max(*(float(np.linalg.norm(value)) for value in expected.values()), 1.0e-6)
    for key, value in expected.items():
        with test.subTest(input=key):
            test.assertLess(float(np.linalg.norm(actual[key] - value)) / scale, rtol)


def test_implicit_matches_converged_unrolled(test, device):
    cases = [
        ("box chain", _build_box_chain_on_plane, None, _CONTACT_OPTIONS),
        ("stick", _build_slider_on_plane, _slider_inputs(2.0), _FRICTION_OPTIONS),
        ("slide", _build_slider_on_plane, _slider_inputs(60.0), _FRICTION_OPTIONS),
    ]
    for name, build, case_inputs, options in cases:
        model = build(device)
        inputs = case_inputs
        if inputs is None:
            rng = np.random.default_rng(0)
            inputs = {
                "joint_q": model.joint_q.numpy().copy(),
                "joint_qd": (0.05 * rng.normal(size=model.joint_dof_count)).astype(np.float32),
                "joint_f": (0.5 * rng.normal(size=model.joint_dof_count)).astype(np.float32),
            }
        _, unrolled, _ = _contact_gradients(model, inputs, 4, iterations=96, adjoint="unrolled", options=options)
        _, implicit, plan = _contact_gradients(model, inputs, 4, iterations=96, adjoint="implicit", options=options)
        with test.subTest(case=name):
            test.assertEqual(plan.implicit_status.numpy().tolist(), [0, 0])
            _assert_gradients_close(test, implicit, unrolled, 2.0e-2)


def test_implicit_sliding_gradient_matches_finite_difference(test, device):
    model = _build_slider_on_plane(device)
    inputs = _slider_inputs(60.0)
    eps = 1.0e-3
    rng = np.random.default_rng(11)
    _, gradients, _ = _contact_gradients(model, inputs, 4, iterations=48, adjoint="implicit", options=_FRICTION_OPTIONS)
    for key, gradient in gradients.items():
        direction = rng.normal(size=gradient.shape[0]).astype(np.float32)
        direction /= np.linalg.norm(direction)
        plus, _, _ = _contact_gradients(
            model,
            inputs,
            4,
            iterations=48,
            adjoint="implicit",
            options=_FRICTION_OPTIONS,
            perturb=(key, eps * direction),
        )
        minus, _, _ = _contact_gradients(
            model,
            inputs,
            4,
            iterations=48,
            adjoint="implicit",
            options=_FRICTION_OPTIONS,
            perturb=(key, -eps * direction),
        )
        fd = (plus - minus) / (2.0 * eps)
        with test.subTest(input=key):
            test.assertAlmostEqual(float(gradient @ direction), fd, delta=3.0e-3 * max(1.0, abs(fd)))


def test_implicit_accepts_drive_rows(test, device):
    """Drive rows are linearized by the implicit adjoint (test_differentiable_drive_rows checks the gradients)."""
    model = _build_slider_on_plane(device)
    SolverSteel(
        model,
        differentiable=True,
        differentiable_options=steel.DifferentiableOptions(forward="mirrored", pgs_adjoint="implicit"),
        drive_mode="rows",
        **_FRICTION_OPTIONS,
    )


def test_tiled_implicit_matches_serial(test, device):
    model = _build_box_chain_on_plane(device)
    rng = np.random.default_rng(1)
    inputs = {
        "joint_q": model.joint_q.numpy().copy(),
        "joint_qd": (0.05 * rng.normal(size=model.joint_dof_count)).astype(np.float32),
        "joint_f": (0.5 * rng.normal(size=model.joint_dof_count)).astype(np.float32),
    }
    _, serial, _ = _contact_gradients(
        model, inputs, 4, iterations=48, adjoint="implicit", options=_CONTACT_OPTIONS, tiled_sweeps=False
    )
    _, tiled, _ = _contact_gradients(
        model, inputs, 4, iterations=48, adjoint="implicit", options=_CONTACT_OPTIONS, tiled_sweeps=True
    )
    _assert_gradients_close(test, tiled, serial, 1.0e-3)


def test_truncated_over_every_sweep_matches_unrolled(test, device):
    """Truncating at the iteration count differentiates every sweep, exactly as the unrolled adjoint."""
    model = _build_box_chain_on_plane(device)
    rng = np.random.default_rng(2)
    inputs = {
        "joint_q": model.joint_q.numpy().copy(),
        "joint_qd": (0.05 * rng.normal(size=model.joint_dof_count)).astype(np.float32),
        "joint_f": (0.5 * rng.normal(size=model.joint_dof_count)).astype(np.float32),
    }
    _, unrolled, _ = _contact_gradients(model, inputs, 3, iterations=16, adjoint="unrolled", options=_CONTACT_OPTIONS)
    _, truncated, _ = _contact_gradients(model, inputs, 3, iterations=16, adjoint="truncated", options=_CONTACT_OPTIONS)
    # Equal up to the run-to-run rounding of the backward's atomic adds.
    _assert_gradients_close(test, truncated, unrolled, 1.0e-5)


def test_parallel_cholesky_adjoint_matches_serial(test, device):
    model = _build_chain(device, drives=True)
    inputs = _random_inputs(model, 5)
    gradients = {}
    for parallel in (False, True):
        solver = SolverSteel(
            model,
            differentiable_options=steel.DifferentiableOptions(pgs_adjoint="unrolled", forward="mirrored"),
            differentiable=True,
        )
        solver._differentiable_step._parallel_cholesky_adjoint = parallel
        tape = wp.Tape()
        final, initial, control = _rollout(model, solver, inputs, 6, tape=tape)
        loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)
        weights = wp.array(np.linspace(-1.0, 1.0, model.joint_dof_count).astype(np.float32), device=device)
        with tape:
            wp.launch(
                _weighted_loss,
                dim=model.joint_dof_count,
                inputs=[final.joint_q, weights, final.joint_qd, weights],
                outputs=[loss],
                device=device,
            )
        tape.backward(loss)
        gradients[parallel] = {
            "joint_q": initial.joint_q.grad.numpy().copy(),
            "joint_qd": initial.joint_qd.grad.numpy().copy(),
            "joint_target_q": control.joint_target_q.grad.numpy().copy(),
        }
    _assert_gradients_close(test, gradients[True], gradients[False], 1.0e-4)


# Patch friction at the production correction strength.
_PATCH_OPTIONS = {
    "friction_anchor_beta": 0.2,
    "enable_restitution": False,
    "articulation_constraint_max": 64,
}
_PATCH_DT = 1.0 / 120.0


def _build_patch_boxes(device, worlds, *, height=0.0495, requires_grad=True):
    """One free box per world on a shared plane: four corner contacts, one patch region with two anchors."""
    world = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, restitution=0.0)
    box = world.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, height), wp.quat_identity()))
    world.add_shape_box(box, hx=0.08, hy=0.05, hz=0.05, cfg=cfg)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    builder.replicate(world, worlds)
    builder.add_ground_plane(cfg=cfg)
    return builder.finalize(device=device, requires_grad=requires_grad)


def _build_patch_gripper(device, worlds, requires_grad=True):
    """A lift and two flat pads holding a box above the ground by friction, one per world."""
    world = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.8, restitution=0.0)
    box = world.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0495), wp.quat_identity()))
    world.add_shape_box(box, hx=0.05, hy=0.05, hz=0.05, cfg=newton.ModelBuilder.ShapeConfig(mu=0.8, density=200.0))
    lift = world.add_link(
        mass=1.0, inertia=wp.mat33(np.eye(3) * 0.002), xform=wp.transform(wp.vec3(0.0, 0.0, 0.05), wp.quat_identity())
    )
    joints = [
        world.add_joint_prismatic(
            -1,
            lift,
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.05), wp.quat_identity()),
            axis=(0.0, 0.0, 1.0),
            target_ke=400.0,
            target_kd=40.0,
            limit_lower=-0.02,
            limit_upper=0.3,
            armature=0.01,
        )
    ]
    for side in (-1.0, 1.0):
        # Pads start 1 mm off the box.
        pad = world.add_link(
            mass=0.2,
            inertia=wp.mat33(np.eye(3) * 2.0e-4),
            xform=wp.transform(wp.vec3(0.066 * side, 0.0, 0.05), wp.quat_identity()),
        )
        world.add_shape_box(pad, hx=0.015, hy=0.03, hz=0.03, cfg=cfg)
        joints.append(
            world.add_joint_prismatic(
                lift,
                pad,
                parent_xform=wp.transform(wp.vec3(0.066 * side, 0.0, 0.0), wp.quat_identity()),
                axis=(-side, 0.0, 0.0),
                target_ke=300.0,
                target_kd=20.0,
                limit_lower=-0.02,
                limit_upper=0.03,
                armature=0.01,
            )
        )
    world.add_articulation(joints)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    builder.replicate(world, worlds)
    builder.add_ground_plane(cfg=cfg)
    return builder.finalize(device=device, requires_grad=requires_grad)


class _PatchScene:
    """A multi-world patch-friction rollout: ``settle`` untaped steps, then ``steps`` taped ones.

    Inputs are offsets added at the start of the taped steps (``q``, ``qd``), the taped steps' ``joint_f`` and
    ``joint_target_q``; each world's loss is a fixed weighting of its final coordinates and velocities.
    """

    def __init__(self, build, worlds, settle, steps, joint_f, targets, keys, velocity=None):
        self.build, self.worlds, self.settle, self.steps = build, worlds, settle, steps
        self.joint_f, self.targets, self.keys = joint_f, targets, keys
        self.velocity = 0.0 if velocity is None else velocity

    def losses(
        self,
        device,
        adjoint,
        offsets,
        *,
        tape=False,
        chain=True,
        iterations=64,
        solver_options=None,
        forward="mirrored",
        deterministic=False,
    ):
        model = self.build(device, self.worlds)
        options = _PATCH_OPTIONS if solver_options is None else solver_options
        if deterministic:
            options = {**options, "deterministic": wp.DeterministicMode.RUN_TO_RUN}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            solver = SolverSteel(
                model,
                differentiable=True,
                iterations=iterations,
                # The scene reads state and control gradients only; it checks no model-array gradients.
                differentiable_options=steel.DifferentiableOptions(
                    pgs_adjoint=adjoint, implicit_regularization=1.0e-6, forward=forward, checked_parameters=()
                ),
                **options,
            )
        solver._differentiable_step._patch_history_chain = chain
        mode = wp.DeterministicMode.RUN_TO_RUN if deterministic else wp.DeterministicMode.NOT_GUARANTEED
        pipeline = newton.CollisionPipeline(model, rigid_contact_max=64 * self.worlds, deterministic=mode)
        states = [model.state(requires_grad=True) for _ in range(self.settle + self.steps + 1)]
        newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
        settling, control = model.control(), model.control()
        settling.joint_target_q.assign(self.targets.reshape(-1))
        control.joint_f.assign((self.joint_f + offsets["f"]).reshape(-1))
        control.joint_target_q.assign((self.targets + offsets["targets"]).reshape(-1))
        recording = wp.Tape()
        for k in range(self.settle + self.steps):
            if k == self.settle:
                start = states[k]
                start.joint_q.assign(start.joint_q.numpy() + offsets["q"].reshape(-1))
                start.joint_qd.assign(start.joint_qd.numpy() + (self.velocity + offsets["qd"]).reshape(-1))
                newton.eval_fk(model, start.joint_q, start.joint_qd, start)
            contacts = pipeline.contacts()
            pipeline.collide(states[k], contacts)
            live = k >= self.settle
            with recording if (tape and live) else contextlib.nullcontext():
                solver.step(states[k], states[k + 1], control if live else settling, contacts, _PATCH_DT)
        final = states[-1]
        rng = np.random.default_rng(42)
        coords, dofs = model.joint_coord_count // self.worlds, model.joint_dof_count // self.worlds
        weights_q = np.tile(rng.normal(size=coords), self.worlds)
        weights_qd = 0.1 * np.tile(rng.normal(size=dofs), self.worlds)
        losses = (final.joint_q.numpy() * weights_q).reshape(self.worlds, -1).sum(1)
        losses += (final.joint_qd.numpy() * weights_qd).reshape(self.worlds, -1).sum(1)
        if not tape:
            return losses
        recording.backward(
            grads={
                final.joint_q: wp.array(weights_q.astype(np.float32), device=device),
                final.joint_qd: wp.array(weights_qd.astype(np.float32), device=device),
            }
        )
        start = states[self.settle]
        gradients = {
            "q": start.joint_q.grad.numpy().reshape(self.worlds, -1),
            "qd": start.joint_qd.grad.numpy().reshape(self.worlds, -1),
            "f": control.joint_f.grad.numpy().reshape(self.worlds, -1),
            "targets": control.joint_target_q.grad.numpy().reshape(self.worlds, -1),
        }
        return gradients, solver._differentiable_step

    def zero_offsets(self, device):
        model = self.build(device, self.worlds, requires_grad=False)
        coords, dofs = model.joint_coord_count // self.worlds, model.joint_dof_count // self.worlds
        return {
            "q": np.zeros((self.worlds, coords)),
            "qd": np.zeros((self.worlds, dofs)),
            "f": np.zeros((self.worlds, dofs)),
            "targets": np.zeros((self.worlds, coords)),
        }

    def cosines(self, device, adjoint, **kwargs):
        """Per world: cosine between the tape's input gradient and central differences over ``keys``."""
        zero = self.zero_offsets(device)
        gradients, plan = self.losses(device, adjoint, zero, tape=True, **kwargs)
        tape_vector = np.array([gradients[name][:, index] for name, index, _ in self.keys]).T
        fd_vector = np.zeros_like(tape_vector)
        for j, (name, index, eps) in enumerate(self.keys):
            values = []
            for sign in (1.0, -1.0):
                offsets = {key: value.copy() for key, value in zero.items()}
                offsets[name][:, index] += sign * eps
                values.append(self.losses(device, adjoint, offsets, **kwargs))
            fd_vector[:, j] = (values[0] - values[1]) / (2.0 * eps)
        norms = np.linalg.norm(tape_vector, axis=1) * np.linalg.norm(fd_vector, axis=1)
        return (tape_vector * fd_vector).sum(1) / norms, plan


def _sliding_boxes():
    """Pushes below, near and above the Coulomb limit on kicked boxes: a patch that holds, and three that slide."""
    worlds = 4
    joint_f = np.zeros((worlds, 6))
    velocity = np.zeros((worlds, 6))
    for world, base in enumerate((6.0, 14.0, 19.0, 30.0)):
        push = base * (1.0 + 0.05 * world)
        joint_f[world] = (push, 0.3 * push, 0.0, 0.0, 0.0, 0.05 * push)
        velocity[world, :2] = (0.01 * (world + 1), -0.005)
    # The height is left out: a resting box's normal difference includes the collision's contact set.
    keys = [("q", 0, 1.0e-4), ("q", 1, 1.0e-4), *[("qd", i, 1.0e-3) for i in range(6)]]
    keys += [("f", i, 1.0e-2) for i in range(6)]
    return _PatchScene(_build_patch_boxes, worlds, 20, 6, joint_f, np.zeros((worlds, 7)), keys, velocity)


def _landing_boxes():
    """Boxes dropped 6.5 mm onto the plane and pushed: every anchor is born inside the taped steps."""
    worlds = 4
    joint_f = np.zeros((worlds, 6))
    for world, push in enumerate((5.0, 12.0, 18.0, 25.0)):
        joint_f[world, :2] = (push, -0.2 * push)

    def build(device, worlds, requires_grad=True):
        return _build_patch_boxes(device, worlds, height=0.056, requires_grad=requires_grad)

    keys = [("q", 0, 1.0e-4), ("q", 1, 1.0e-4), ("q", 2, 1.0e-4), *[("qd", i, 1.0e-3) for i in range(6)]]
    keys += [("f", i, 1.0e-2) for i in range(6)]
    return _PatchScene(build, worlds, 0, 12, joint_f, np.zeros((worlds, 7)), keys)


def _held_grasps():
    """Pads squeezing a lifted box, at four lift heights and squeezes."""
    worlds = 4
    targets = np.zeros((worlds, 10))
    for world in range(worlds):
        squeeze = 0.008 + 0.002 * world
        targets[world, 7:] = (0.1 + 0.01 * world, squeeze, squeeze + 0.001)
    keys = [*[("qd", i, 1.0e-3) for i in range(6)], *[("targets", i, 1.0e-4) for i in (7, 8, 9)]]
    return _PatchScene(_build_patch_gripper, worlds, 100, 8, np.zeros((worlds, 9)), targets, keys)


def test_patch_friction_forward_matches_default(test, device):
    """With friction patches the implicit and barrier steps run the default step's forward."""
    scene = _sliding_boxes()
    inputs = scene.zero_offsets(device)
    reference_model = _build_patch_boxes(device, scene.worlds, requires_grad=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        reference = SolverSteel(reference_model, iterations=64, nesterov_momentum=False, **_PATCH_OPTIONS)
    pipeline = newton.CollisionPipeline(reference_model, rigid_contact_max=64 * scene.worlds)
    states = [reference_model.state() for _ in range(scene.settle + scene.steps + 1)]
    newton.eval_fk(reference_model, states[0].joint_q, states[0].joint_qd, states[0])
    control = reference_model.control()
    for k in range(scene.settle + scene.steps):
        control.joint_f.assign((scene.joint_f if k >= scene.settle else 0.0 * scene.joint_f).reshape(-1))
        if k == scene.settle:
            states[k].joint_qd.assign(states[k].joint_qd.numpy() + scene.velocity.reshape(-1))
            newton.eval_fk(reference_model, states[k].joint_q, states[k].joint_qd, states[k])
        contacts = pipeline.contacts()
        pipeline.collide(states[k], contacts)
        reference.step(states[k], states[k + 1], control, contacts, _PATCH_DT)
    expected = scene.losses(device, "unrolled", inputs)
    np.testing.assert_allclose(expected, _weighted(scene, states[-1]), rtol=0.0, atol=1.0e-5)
    for adjoint in ("implicit", "barrier"):
        with test.subTest(adjoint=adjoint):
            # The untaped sweeps take the same rows; CUDA runs them in the tiled kernel, which rounds differently.
            np.testing.assert_allclose(scene.losses(device, adjoint, inputs), expected, rtol=0.0, atol=1.0e-6)


def _weighted(scene, state):
    rng = np.random.default_rng(42)
    coords = state.joint_q.shape[0] // scene.worlds
    dofs = state.joint_qd.shape[0] // scene.worlds
    weights_q = np.tile(rng.normal(size=coords), scene.worlds)
    weights_qd = 0.1 * np.tile(rng.normal(size=dofs), scene.worlds)
    losses = (state.joint_q.numpy() * weights_q).reshape(scene.worlds, -1).sum(1)
    return losses + (state.joint_qd.numpy() * weights_qd).reshape(scene.worlds, -1).sum(1)


def test_patch_friction_gradient_matches_finite_difference(test, device):
    """Sliding and held boxes: implicit and barrier gradients against central differences, per world.

    The held box's gradient needs the anchor history: without it the cosine drops below 0.6.
    """
    scene = _sliding_boxes()
    for adjoint, floor in (("implicit", 0.999), ("barrier", 0.97)):
        cosines, plan = scene.cosines(device, adjoint)
        with test.subTest(adjoint=adjoint):
            test.assertEqual(plan.implicit_status.numpy().tolist(), [0, 0])
            test.assertTrue(np.all(cosines > floor), cosines)
    cosines, _ = scene.cosines(device, "implicit", chain=False)
    test.assertLess(cosines[0], 0.9)


def test_patch_anchor_birth_gradient_matches_finite_difference(test, device):
    """Anchors born inside the tape: the history chain reaches the poses at birth in every adjoint."""
    scene = _landing_boxes()
    for adjoint in ("unrolled", "implicit", "barrier"):
        cosines, _ = scene.cosines(device, adjoint)
        with test.subTest(adjoint=adjoint):
            test.assertTrue(np.all(cosines > 0.9999), cosines)
    cosines, _ = scene.cosines(device, "implicit", chain=False)
    test.assertLess(cosines[0], 0.9)


def test_patch_grasp_gradient_matches_finite_difference(test, device):
    """Flat pads holding a lifted box: two pooled patches per grasp, against central differences per world."""
    scene = _held_grasps()
    # The barrier differentiates its smoothed problem, not the hard forward the differences see. A run-to-run
    # deterministic forward keeps CUDA atomics from moving the first world's cosine between runs.
    for adjoint, floor in (("implicit", 0.995), ("barrier", 0.99)):
        cosines, plan = scene.cosines(device, adjoint, deterministic=True)
        with test.subTest(adjoint=adjoint):
            test.assertEqual(plan.implicit_status.numpy().tolist(), [0, 0])
            test.assertTrue(np.all(cosines > floor), cosines)


def _build_cable_on_ground(device, links):
    """Capsule links on driven 3-axis angular D6 joints lying on the ground, the first held by a driven linear D6."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    SolverSteel.register_custom_attributes(builder)
    builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.6, restitution=0.0))
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.6, restitution=0.0, density=1500.0)
    segment, radius = 0.05, 0.01
    z = radius + 0.0003
    z_to_x = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.5 * np.pi)
    axis = newton.ModelBuilder.JointDofConfig
    bodies, joints = [], []
    for i in range(links):
        body = builder.add_link(xform=wp.transform(wp.vec3(i * segment, 0.0, z), wp.quat_identity()))
        builder.add_shape_capsule(
            body, xform=wp.transform(wp.vec3(), z_to_x), radius=radius, half_height=0.5 * segment - radius, cfg=cfg
        )
        if i == 0:
            hold = [axis(axis=a, target_ke=2000.0, target_kd=80.0, armature=0.01) for a in (0, 1, 2)]
            parent_xform = wp.transform(wp.vec3(0.0, 0.0, z), wp.quat_identity())
            joints.append(builder.add_joint_d6(-1, body, linear_axes=hold, parent_xform=parent_xform))
        else:
            bend = [axis(axis=a, target_ke=0.4, target_kd=0.004, armature=1.0e-4) for a in (0, 1, 2)]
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


def test_patch_cable_slip_gradient_matches_finite_difference(test, device):
    """A cable dragged over the ground, its pooled patch loads still moving between rows after 128 sweeps.

    A pair projected before its region's later normal row ends the sweep inside its disk while it slips.
    """
    _check_cable_slip_gradient(test, device, {})


def test_torsion_cable_slip_gradient_matches_finite_difference(test, device):
    """A cable dragged over the ground with contact torsion: every member pair slides, so no spin budget remains."""
    _check_cable_slip_gradient(test, device, {"friction_anchor_beta": 0.0}, torsion_radius=0.005)


def _check_cable_slip_gradient(test, device, overrides, torsion_radius=0.0):
    """Compare a cable step's taped joint_qd gradient with central differences of the default step."""
    links, settle, dt = 4, 24, 1.0 / 240.0
    options = {
        k: v
        for k, v in _PRODUCTION_PROFILE.items()
        if k not in ("free_rigid_rolling_friction", "free_rigid_torsional_friction")
    }
    options.update(overrides, iterations=128)

    def build():
        model = _build_cable_on_ground(device, links)
        if torsion_radius > 0.0:
            set_torsion_radius(model, torsion_radius)
        return model

    def rollout(model, solver, qd_offset=None, tape=None):
        pipeline = newton.CollisionPipeline(
            model,
            rigid_contact_max=256,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            contact_matching="sticky",
            reduce_contacts=False,
        )
        states = [model.state(requires_grad=model.requires_grad) for _ in range(settle + 2)]
        newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
        settling, control = model.control(), model.control()
        target = control.joint_target_q.numpy()
        target[0] += 0.01
        control.joint_target_q.assign(target)
        for k in range(settle + 1):
            if k == settle and qd_offset is not None:
                states[k].joint_qd.assign(states[k].joint_qd.numpy() + qd_offset)
                newton.eval_fk(model, states[k].joint_q, states[k].joint_qd, states[k])
            contacts = pipeline.contacts()
            pipeline.collide(states[k], contacts)
            with tape if (tape is not None and k == settle) else contextlib.nullcontext():
                solver.step(states[k], states[k + 1], control if k == settle else settling, contacts, dt)
        return states

    def make(model):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            # Refined: the damping alone moves this cable's normal-load gradient by more than the tolerance.
            dopts = steel.DifferentiableOptions(implicit_refinement=2)
            return SolverSteel(model, differentiable=True, differentiable_options=dopts, **options)

    model = build()
    rng = np.random.default_rng(7)
    wq = rng.normal(size=model.joint_coord_count)
    wqd = rng.normal(size=model.joint_dof_count)
    tape = wp.Tape()
    states = rollout(model, make(model), tape=tape)
    tape.backward(
        grads={
            states[-1].joint_q: wp.array(wq.astype(np.float32), dtype=float, device=device),
            states[-1].joint_qd: wp.array(wqd.astype(np.float32), dtype=float, device=device),
        }
    )
    gradient = states[settle].joint_qd.grad.numpy().astype(np.float64)

    def loss(offset):
        # Untaped, the differentiable solver runs the default step.
        reference = build()
        final = rollout(reference, make(reference), qd_offset=offset.astype(np.float32))[-1]
        return float(wq @ final.joint_q.numpy() + wqd @ final.joint_qd.numpy())

    eps = 1.0e-4
    for _ in range(2):
        direction = rng.normal(size=gradient.shape[0])
        direction /= np.linalg.norm(direction)
        fd = (loss(eps * direction) - loss(-eps * direction)) / (2.0 * eps)
        test.assertLess(abs(gradient @ direction - fd), 0.02 * max(abs(fd), 1.0), (gradient @ direction, fd))


def test_point_friction_rolling_capsule_gradient_matches_finite_difference(test, device):
    """A capsule rolling on its two end contacts: point friction leaves their axial friction a free squeezing force."""
    settle, dt, radius = 3, 1.0 / 240.0, 0.02
    options = {
        k: v
        for k, v in _PRODUCTION_PROFILE.items()
        # The differentiable step keeps every island awake, so the profile's sleep options do not apply.
        if k
        not in ("free_rigid_rolling_friction", "free_rigid_torsional_friction", "enable_sleeping", "sleep_quiet_time")
    }
    options.update(friction_anchor_beta=0.0, iterations=128)

    def rollout(offset=None, tape=None):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        cfg = newton.ModelBuilder.ShapeConfig(mu=0.5)
        builder.add_ground_plane(cfg=cfg)
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, radius), wp.quat_identity()))
        along_x = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.5 * np.pi)
        builder.add_shape_capsule(
            body, xform=wp.transform(wp.vec3(), along_x), radius=radius, half_height=0.05, cfg=cfg
        )
        model = builder.finalize(device=device, requires_grad=True)
        qd = model.joint_qd.numpy()
        qd[1], qd[3] = 0.5, -0.5 / radius
        model.joint_qd.assign(qd)
        solver = SolverSteel(model, differentiable=True, **options)
        pipeline = newton.CollisionPipeline(model, contact_matching="sticky", reduce_contacts=False)
        states = [model.state(requires_grad=True) for _ in range(settle + 2)]
        newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
        for k in range(settle + 1):
            if k == settle and offset is not None:
                states[k].joint_qd.assign(states[k].joint_qd.numpy() + offset.astype(np.float32))
                newton.eval_fk(model, states[k].joint_q, states[k].joint_qd, states[k])
            contacts = pipeline.contacts()
            pipeline.collide(states[k], contacts)
            with tape if (tape is not None and k == settle) else contextlib.nullcontext():
                solver.step(states[k], states[k + 1], None, contacts, dt)
        return states

    rng = np.random.default_rng(7)
    wq, wqd = rng.normal(size=7), rng.normal(size=6)
    tape = wp.Tape()
    states = rollout(tape=tape)
    tape.backward(
        grads={
            states[-1].joint_q: wp.array(wq.astype(np.float32), dtype=float, device=device),
            states[-1].joint_qd: wp.array(wqd.astype(np.float32), dtype=float, device=device),
        }
    )
    gradient = states[settle].joint_qd.grad.numpy().astype(np.float64)

    def loss(offset):
        final = rollout(offset)[-1]
        return float(wq @ final.joint_q.numpy() + wqd @ final.joint_qd.numpy())

    eps = 3.0e-4
    for i in range(6):
        e = np.zeros(6)
        e[i] = eps
        fd = (loss(e) - loss(-e)) / (2.0 * eps)
        test.assertLess(abs(gradient[i] - fd), 0.1 * max(abs(fd), 1.0), (i, gradient[i], fd))


def test_patch_spin_gradient_matches_finite_difference(test, device):
    """A box spinning on four corners: its free-body spin row slides at the bound of the patch's pooled load."""
    settle, dt = 2, 1.0 / 240.0

    def build():
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.05))
        box = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.05), wp.quat_identity()))
        builder.add_shape_box(box, hx=0.08, hy=0.05, hz=0.05, cfg=newton.ModelBuilder.ShapeConfig(mu=0.05))
        model = builder.finalize(device=device, requires_grad=True)
        qd = model.joint_qd.numpy()
        qd[0], qd[5] = 0.05, 30.0
        model.joint_qd.assign(qd)
        return model

    def rollout(model, solver, qd_offset=None, tape=None):
        pipeline = newton.CollisionPipeline(model, rigid_contact_max=64, contact_matching="sticky")
        states = [model.state(requires_grad=model.requires_grad) for _ in range(settle + 2)]
        newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
        control = model.control()
        for k in range(settle + 1):
            if k == settle and qd_offset is not None:
                states[k].joint_qd.assign(states[k].joint_qd.numpy() + qd_offset)
                newton.eval_fk(model, states[k].joint_q, states[k].joint_qd, states[k])
            contacts = pipeline.contacts()
            pipeline.collide(states[k], contacts)
            with tape if (tape is not None and k == settle) else contextlib.nullcontext():
                solver.step(states[k], states[k + 1], control, contacts, dt)
        return states

    # The test reads velocity gradients only: check no model-array gradients; the barrier gives no friction-coefficient
    # gradient, so it says so instead of warning.
    for options in (
        steel.DifferentiableOptions(checked_parameters=()),
        steel.DifferentiableOptions(
            pgs_adjoint="barrier", barrier_energy=1.0e-9, checked_parameters=(), friction_gradients=False
        ),
    ):

        def make(model, options=options):
            return SolverSteel(
                model,
                differentiable=True,
                differentiable_options=options,
                iterations=128,
                free_rigid_torsional_friction=0.01,
            )

        model = build()
        rng = np.random.default_rng(7)
        wq = rng.normal(size=model.joint_coord_count)
        wqd = rng.normal(size=model.joint_dof_count)
        tape = wp.Tape()
        states = rollout(model, make(model), tape=tape)
        tape.backward(
            grads={
                states[-1].joint_q: wp.array(wq.astype(np.float32), dtype=float, device=device),
                states[-1].joint_qd: wp.array(wqd.astype(np.float32), dtype=float, device=device),
            }
        )
        gradient = states[settle].joint_qd.grad.numpy().astype(np.float64)

        def loss(offset, make=make, wq=wq, wqd=wqd):
            # Untaped, the differentiable solver runs the default step.
            reference = build()
            final = rollout(reference, make(reference), qd_offset=offset.astype(np.float32))[-1]
            return float(wq @ final.joint_q.numpy() + wqd @ final.joint_qd.numpy())

        eps = 1.0e-4
        for _ in range(2):
            direction = rng.normal(size=gradient.shape[0])
            direction /= np.linalg.norm(direction)
            fd = (loss(eps * direction) - loss(-eps * direction)) / (2.0 * eps)
            test.assertLess(abs(gradient @ direction - fd), 0.02 * max(abs(fd), 1.0), (options.pgs_adjoint, fd))


class TestSteelDifferentiableImplicit(unittest.TestCase):
    pass


for _device in get_test_devices():
    for _test in (
        test_implicit_matches_converged_unrolled,
        test_implicit_sliding_gradient_matches_finite_difference,
        test_implicit_accepts_drive_rows,
        test_tiled_implicit_matches_serial,
        test_truncated_over_every_sweep_matches_unrolled,
        test_parallel_cholesky_adjoint_matches_serial,
        test_patch_friction_forward_matches_default,
        test_patch_friction_gradient_matches_finite_difference,
        test_patch_anchor_birth_gradient_matches_finite_difference,
        test_patch_grasp_gradient_matches_finite_difference,
        test_patch_cable_slip_gradient_matches_finite_difference,
        test_point_friction_rolling_capsule_gradient_matches_finite_difference,
    ):
        add_function_test(TestSteelDifferentiableImplicit, _test.__name__, _test, devices=[_device])
    # Contact torsion and free-body angular friction run on CUDA only.
    if _device.is_cuda:
        for _test in (
            test_torsion_cable_slip_gradient_matches_finite_difference,
            test_patch_spin_gradient_matches_finite_difference,
        ):
            add_function_test(TestSteelDifferentiableImplicit, _test.__name__, _test, devices=[_device])


if __name__ == "__main__":
    unittest.main()
