# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import contextlib
import unittest
import warnings

import numpy as np
import warp as wp

import newton
from newton._src.solvers.steel.kernels import PGS_CONSTRAINT_TYPE_TORSION
from newton.solvers import SolverSteel, steel
from newton.tests.steel._fixtures import set_torsion_radius
from newton.tests.steel.test_differentiable import (
    _CONTACT_OPTIONS,
    _DT,
    _LIMIT_FORCE,
    _arm_on_box_inputs,
    _build_arm_on_box_stack,
    _build_box_chain_on_plane,
    _build_gripper,
    _build_limited_chain,
    _build_slider_on_plane,
    _contact_inputs,
    _limited_rollout,
)
from newton.tests.steel.test_differentiable_implicit import (
    _PATCH_DT,
    _PATCH_OPTIONS,
    _build_patch_boxes,
    _held_grasps,
    _sliding_boxes,
)
from newton.tests.steel.test_differentiable_rows import _build_speed_limited_box
from newton.tests.unittest_utils import add_function_test, get_test_devices

_FRICTION_OPTIONS = {**_CONTACT_OPTIONS, "contact_friction_gap_max": None}
_ARM_OPTIONS = {"friction_anchor_beta": 0.0, "enable_restitution": False, "articulation_constraint_max": 64}


def _options(adjoint="implicit", **kwargs):
    kwargs.setdefault("world_diagnostics", True)
    return steel.DifferentiableOptions(pgs_adjoint=adjoint, forward="production", **kwargs)


def _option_sets(device):
    """Default-step options the production forward newly accepts, per device."""
    sets = {
        "plain": {"nesterov_momentum": False},
        "warmstart": {"nesterov_momentum": False, "contact_warmstart": True},
        "parallel_tree": {"nesterov_momentum": False, "parallel_tree": True},
        "mass_interval": {"nesterov_momentum": False, "update_mass_matrix_interval": 2},
        "colored": {"nesterov_momentum": False, "solve_mode": "colored", "articulated_contact_response": "propagation"},
    }
    if wp.get_device(device).is_cuda:
        # Momentum is CUDA-only in Steel.
        sets["nesterov"] = {"nesterov_momentum": True}
        sets["nesterov_default"] = {}
        sets["nesterov_warmstart"] = {"nesterov_momentum": True, "contact_warmstart": True}
    return sets


def _solver(model, options, differentiable_options=None):
    with warnings.catch_warnings():
        # The colored solve warns that CPU runs its serial sweep.
        warnings.simplefilter("ignore", UserWarning)
        if differentiable_options is None:
            return SolverSteel(model, **options)
        return SolverSteel(model, differentiable=True, differentiable_options=differentiable_options, **options)


def _rollout(model, solver, inputs, steps, *, tape=None, loss_weights=None):
    """Contact rollout, colliding every step outside the tape; returns states, control and contact counts."""
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64, contact_matching="latest")
    contacts = pipeline.contacts()
    states = [model.state(requires_grad=model.requires_grad) for _ in range(steps + 1)]
    states[0].joint_q.assign(inputs["joint_q"])
    states[0].joint_qd.assign(inputs["joint_qd"])
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    control = model.control()
    control.joint_f.assign(inputs["joint_f"])
    counts = []
    for k in range(steps):
        pipeline.collide(states[k], contacts)
        counts.append(int(contacts.rigid_contact_count.numpy()[0]))
        if tape is not None:
            tape.__enter__()
        solver.step(states[k], states[k + 1], control, contacts, _DT)
        if tape is not None:
            tape.__exit__(None, None, None)
    return states, control, counts


_SCENES = {
    "box_chain": (_build_box_chain_on_plane, _contact_inputs, {**_CONTACT_OPTIONS, "iterations": 16}),
    "arm_on_box": (_build_arm_on_box_stack, _arm_on_box_inputs, {**_ARM_OPTIONS, "iterations": 16}),
}


def test_production_forward_matches_default_bitwise(test, device):
    """The production forward is the default step: equal bitwise under every option it newly accepts."""
    for scene, (build, make_inputs, base) in _SCENES.items():
        for name, extra in _option_sets(device).items():
            options = {**base, **extra}
            inputs = make_inputs(build(device))
            reference_model = build(device, requires_grad=False)
            reference, _, reference_counts = _rollout(reference_model, _solver(reference_model, options), inputs, 12)
            model = build(device)
            solver = _solver(model, options, _options())
            tape = wp.Tape()
            result, _, counts = _rollout(model, solver, inputs, 12, tape=tape)
            with test.subTest(scene=scene, options=name):
                test.assertEqual(counts, reference_counts)
                test.assertGreater(min(counts), 0)
                for attribute in ("joint_q", "joint_qd", "body_q", "body_qd"):
                    np.testing.assert_array_equal(
                        getattr(result[-1], attribute).numpy(), getattr(reference[-1], attribute).numpy()
                    )
                diagnostics = solver.differentiable_diagnostics(result[-1])
                test.assertEqual(int(diagnostics.flags.numpy()[0]) & steel.DifferentiableDiagnostics.FORWARD_LAYOUT, 0)
                if name != "mass_interval":
                    # The linearization reproduces the default step's velocity from the gathered impulses.
                    test.assertLess(float(diagnostics.forward_mismatch.numpy().max()), 1.0e-4)


def _loss_gradient(model, solver, inputs, steps, weights):
    tape = wp.Tape()
    states, control, counts = _rollout(model, solver, inputs, steps, tape=tape)
    tape.backward(
        grads={
            states[-1].joint_q: wp.array(weights[0], dtype=float, device=model.device),
            states[-1].joint_qd: wp.array(weights[1], dtype=float, device=model.device),
        }
    )
    gradients = {
        "joint_q": states[0].joint_q.grad.numpy().astype(np.float64),
        "joint_qd": states[0].joint_qd.grad.numpy().astype(np.float64),
        "joint_f": control.joint_f.grad.numpy().astype(np.float64),
    }
    return gradients, counts, solver.differentiable_diagnostics(states[-1])


def _loss(model, options, inputs, steps, weights):
    states, _, counts = _rollout(model, _solver(model, options), inputs, steps)
    final = states[-1]
    return float(weights[0] @ final.joint_q.numpy() + weights[1] @ final.joint_qd.numpy()), counts


def test_production_gradient_matches_finite_difference(test, device):
    """Implicit adjoint at the default step's impulses against central differences of the default step,
    with warm start (and momentum on CUDA) on."""
    extra = {"contact_warmstart": True, "nesterov_momentum": wp.get_device(device).is_cuda}
    cases = {
        "box_chain": (_build_box_chain_on_plane, _contact_inputs(_build_box_chain_on_plane(device)), _CONTACT_OPTIONS),
        "stick": (
            _build_slider_on_plane,
            {
                "joint_q": np.zeros(3, np.float32),
                "joint_qd": np.array([0.02, -0.01, 0.0], np.float32),
                "joint_f": np.array([2.0, 0.8, 0.0], np.float32),
            },
            _FRICTION_OPTIONS,
        ),
        "slide": (
            _build_slider_on_plane,
            {
                "joint_q": np.zeros(3, np.float32),
                "joint_qd": np.array([0.02, -0.01, 0.0], np.float32),
                "joint_f": np.array([60.0, 24.0, 0.0], np.float32),
            },
            _FRICTION_OPTIONS,
        ),
    }
    steps, eps = 4, 1.0e-3
    rng = np.random.default_rng(4)
    for name, (build, inputs, base) in cases.items():
        options = {**base, **extra, "iterations": 64}
        model = build(device)
        weights = (
            rng.normal(size=model.joint_coord_count).astype(np.float32),
            rng.normal(size=model.joint_dof_count).astype(np.float32),
        )
        solver = _solver(model, options, _options(implicit_regularization=1.0e-6))
        gradients, counts, diagnostics = _loss_gradient(model, solver, inputs, steps, weights)
        reference = build(device, requires_grad=False)
        for key, gradient in gradients.items():
            direction = rng.normal(size=gradient.shape[0])
            if key == "joint_q" and name == "box_chain":
                direction[3:7] = 0.0
            direction /= np.linalg.norm(direction)
            plus, plus_counts = _loss(
                reference, options, dict(inputs, **{key: inputs[key] + eps * direction}), steps, weights
            )
            minus, minus_counts = _loss(
                reference, options, dict(inputs, **{key: inputs[key] - eps * direction}), steps, weights
            )
            fd = (plus - minus) / (2.0 * eps)
            with test.subTest(case=name, input=key):
                test.assertEqual(int(diagnostics.flags.numpy()[0]), 0)
                test.assertEqual(plus_counts, counts)
                test.assertEqual(minus_counts, counts)
                test.assertAlmostEqual(float(gradient @ direction), fd, delta=3.0e-3 * max(1.0, abs(fd)))


def test_production_gradient_matches_mirrored(test, device):
    """At plain sweeps the production forward gathers the mirrored step's impulses: the adjoints agree."""
    for adjoint in ("implicit", "barrier"):
        for scene, (build, make_inputs, base) in _SCENES.items():
            options = {**base, "nesterov_momentum": False, "iterations": 32}
            model = build(device)
            inputs = make_inputs(model)
            rng = np.random.default_rng(9)
            weights = (
                rng.normal(size=model.joint_coord_count).astype(np.float32),
                rng.normal(size=model.joint_dof_count).astype(np.float32),
            )
            mirrored_options = steel.DifferentiableOptions(
                forward="mirrored", pgs_adjoint=adjoint, world_diagnostics=True
            )
            mirrored, _, _ = _loss_gradient(model, _solver(model, options, mirrored_options), inputs, 4, weights)
            production, _, _ = _loss_gradient(model, _solver(model, options, _options(adjoint)), inputs, 4, weights)
            scale = max(float(np.linalg.norm(np.concatenate(list(mirrored.values())))), 1.0e-6)
            with test.subTest(adjoint=adjoint, scene=scene):
                for key, value in mirrored.items():
                    test.assertLess(float(np.linalg.norm(production[key] - value)) / scale, 1.0e-4)


def _two_world_box_chain(device):
    """World 0 rests on the plane; world 1 starts a meter up, so it has no rows in the first step."""
    world = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.0, restitution=0.0)
    base = world.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.098), wp.quat_identity()))
    world.add_shape_box(base, hx=0.2, hy=0.1, hz=0.1, cfg=cfg)
    link = world.add_link(xform=wp.transform(wp.vec3(0.4, 0.0, 0.098), wp.quat_identity()))
    world.add_shape_box(link, hx=0.2, hy=0.1, hz=0.1, cfg=cfg)
    joints = [
        world.add_joint_free(parent=-1, child=base),
        world.add_joint_revolute(
            base,
            link,
            parent_xform=wp.transform(wp.vec3(0.2, 0.0, 0.0), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(-0.2, 0.0, 0.0), wp.quat_identity()),
            axis=(0.0, 1.0, 0.0),
            armature=0.01,
        ),
    ]
    world.add_articulation(joints)
    world.add_ground_plane(cfg=cfg)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    builder.replicate(world, 2)
    model = builder.finalize(device=device, requires_grad=True)
    q = model.joint_q.numpy()
    q[model.joint_coord_count // 2 + 2] += 1.0
    rng = np.random.default_rng(0)
    inputs = {
        "joint_q": q,
        "joint_qd": (0.05 * rng.normal(size=model.joint_dof_count)).astype(np.float32),
        "joint_f": (0.5 * rng.normal(size=model.joint_dof_count)).astype(np.float32),
    }
    return model, inputs


def _guarded_step(device, policy, iterations, tolerance):
    model, inputs = _two_world_box_chain(device)
    options = {**_CONTACT_OPTIONS, "iterations": iterations, "nesterov_momentum": False}
    solver = _solver(
        model,
        options,
        _options(forward_residual_policy=policy, forward_residual_tolerance=tolerance, forward_refine_sweeps=64),
    )
    weights = (np.ones(model.joint_coord_count, np.float32), np.ones(model.joint_dof_count, np.float32))
    gradients, _, diagnostics = _loss_gradient(model, solver, inputs, 1, weights)
    return model, gradients, diagnostics


def test_residual_guard_flags_zeroes_and_refines(test, device):
    unconverged = steel.DifferentiableDiagnostics.FORWARD_UNCONVERGED
    model, flagged, diagnostics = _guarded_step(device, "flag", 1, 1.0e-6)
    flags, residual = diagnostics.flags.numpy(), diagnostics.forward_residual.numpy()
    test.assertTrue(flags[0] & unconverged)
    test.assertGreater(float(residual[0]), 1.0e-6)
    test.assertFalse(flags[1] & unconverged)
    test.assertEqual(float(residual[1]), 0.0)

    _, zeroed, diagnostics = _guarded_step(device, "zero", 1, 1.0e-6)
    half_q, half_qd = model.joint_coord_count // 2, model.joint_dof_count // 2
    for key, half in (("joint_q", half_q), ("joint_qd", half_qd), ("joint_f", half_qd)):
        with test.subTest(policy="zero", input=key):
            test.assertTrue(np.all(zeroed[key][:half] == 0.0))
            np.testing.assert_array_equal(zeroed[key][half:], flagged[key][half:])
            test.assertGreater(float(np.abs(flagged[key][:half]).max()), 0.0)

    _, refined, diagnostics = _guarded_step(device, "refine", 1, 1.0e-5)
    test.assertFalse(diagnostics.flags.numpy()[0] & unconverged)
    test.assertLess(float(diagnostics.forward_residual.numpy()[0]), 1.0e-5)
    _, converged, _ = _guarded_step(device, "flag", 65, 1.0)
    for key, value in converged.items():
        with test.subTest(policy="refine", input=key):
            np.testing.assert_allclose(refined[key], value, rtol=1.0e-3, atol=1.0e-4)


def test_residual_guard_keeps_independent_input_adjoints(test, device):
    """A rejected world drops only the step's contribution: a loss term on the input state keeps its gradient.

    The loss is ``sum(final_qd) + k * sum(initial_qd)``, so raising ``k`` by one adds one to every initial-velocity
    derivative whatever the step contributes.
    """
    unconverged = steel.DifferentiableDiagnostics.FORWARD_UNCONVERGED
    model, inputs = _two_world_box_chain(device)
    half = model.joint_dof_count // 2
    options = {**_CONTACT_OPTIONS, "iterations": 1, "nesterov_momentum": False}
    cases = {
        "flag": {"forward_residual_policy": "flag"},
        "zero": {"forward_residual_policy": "zero"},
        "refine": {"forward_residual_policy": "refine", "forward_refine_sweeps": 1},
        "nonfinite": {"zero_nonfinite_adjoints": True},
    }
    for adjoint in ("implicit", "barrier"):
        for name, kwargs in cases.items():
            solver = _solver(model, options, _options(adjoint, forward_residual_tolerance=1.0e-6, **kwargs))
            gradients = []
            for k in (0.0, 1.0):
                tape = wp.Tape()
                states, _, _ = _rollout(model, solver, inputs, 1, tape=tape)
                final = np.ones(model.joint_dof_count, np.float32)
                if name == "nonfinite":
                    final[:half] = np.nan
                tape.backward(
                    grads={
                        states[-1].joint_qd: wp.array(final, dtype=float, device=device),
                        states[0].joint_qd: wp.full(model.joint_dof_count, k, dtype=float, device=device),
                    }
                )
                gradients.append(states[0].joint_qd.grad.numpy().astype(np.float64))
            flags = solver.differentiable_diagnostics(states[-1]).flags.numpy()
            with test.subTest(adjoint=adjoint, case=name):
                test.assertTrue(flags[0] & unconverged)
                test.assertFalse(flags[1] & unconverged)
                np.testing.assert_allclose(gradients[1] - gradients[0], 1.0, atol=1.0e-5)
                if name != "flag":
                    np.testing.assert_array_equal(gradients[0][:half], 0.0)


def test_residual_guard_reuses_output_with_new_gradients(test, device):
    """Preserve independent state and control gradients when reusing a previously recorded output."""
    model, inputs = _two_world_box_chain(device)
    options = {**_CONTACT_OPTIONS, "iterations": 1, "nesterov_momentum": False}
    solver = _solver(model, options, _options(forward_residual_policy="zero", forward_residual_tolerance=1.0e-6))
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64)
    contacts = pipeline.contacts()
    output = model.state(requires_grad=True)

    def record(out, requires_grad):
        state = model.state(requires_grad=requires_grad)
        control = model.control(requires_grad=requires_grad)
        state.joint_q.assign(inputs["joint_q"])
        state.joint_qd.assign(inputs["joint_qd"])
        control.joint_f.assign(inputs["joint_f"])
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        pipeline.collide(state, contacts)
        solver.reset(state)
        with wp.Tape() as tape:
            solver.step(state, out, control, contacts, _DT)
        return tape, state, control

    # A first recording reserves the per-output scratch without gradient buffers.
    record(output, False)
    results = []
    for out in (output, model.state(requires_grad=True)):
        tape, state, control = record(out, True)
        seeds = {out.joint_qd: 1.0, state.joint_qd: 2.0, control.joint_f: 3.0}
        tape.backward(grads={x: wp.full_like(x, value) for x, value in seeds.items()})
        flags = solver.differentiable_diagnostics(out).flags.numpy()
        rejected = steel.DifferentiableDiagnostics.FORWARD_UNCONVERGED
        test.assertTrue(flags[0] & rejected)
        test.assertFalse(flags[1] & rejected)
        results.append(np.stack([state.joint_qd.grad.numpy(), control.joint_f.grad.numpy()]))

    half = model.joint_dof_count // 2
    np.testing.assert_array_equal(results[1][0, :half], 2.0)
    np.testing.assert_array_equal(results[1][1, :half], 3.0)
    np.testing.assert_allclose(results[0], results[1], atol=1.0e-6)


def test_production_forward_without_tape_runs_default_step_only(test, device):
    model = _build_box_chain_on_plane(device)
    solver = _solver(model, {**_CONTACT_OPTIONS, "nesterov_momentum": False}, _options())
    states, _, _ = _rollout(model, solver, _contact_inputs(model), 3)
    test.assertFalse(any(hasattr(state, "_steel_differentiable_buffers") for state in states))


def test_production_temporal_and_membership_guards(test, device):
    """Reject temporal derivatives and changing topology before writing to the tape."""
    model = _build_box_chain_on_plane(device)
    with test.assertRaisesRegex(ValueError, "temporal_iterations"):
        SolverSteel(
            model,
            differentiable=True,
            temporal_iterations=True,
            articulated_contact_response="propagation",
            contact_hertz=30.0,
        )
    solver = SolverSteel(model, differentiable=True, differentiable_options=_options())
    state, out = model.state(), model.state()
    active = wp.zeros(model.articulation_count, dtype=bool, device=device)
    mirrored = SolverSteel(
        model,
        differentiable=True,
        differentiable_options=steel.DifferentiableOptions(forward="mirrored", pgs_adjoint="unrolled"),
        nesterov_momentum=False,
    )
    with test.assertRaisesRegex(ValueError, "untaped production"):
        mirrored.set_articulation_activity(state, active)
    with wp.Tape(), test.assertRaisesRegex(ValueError, "untaped production"):
        solver.set_articulation_activity(state, active)
    np.testing.assert_array_equal(solver._slot_arts.numpy(), 1)
    solver.set_articulation_activity(state, active)
    solver.step(state, out, None, None, _DT)
    with wp.Tape(), test.assertRaisesRegex(ValueError, "fixed articulation membership"):
        solver.step(state, out, None, None, _DT)


def test_production_forward_rejects_unsupported_configs(test, device):
    """Reject requests for unsupported solver or contact derivative settings."""
    for adjoint in ("barrier", "unrolled", "truncated"):
        with test.subTest(adjoint=adjoint), test.assertRaisesRegex(ValueError, "contact_geometry_derivatives"):
            steel.DifferentiableOptions(pgs_adjoint=adjoint, contact_geometry_derivatives=True)
    with test.assertRaisesRegex(ValueError, "pgs_adjoint"):
        steel.DifferentiableOptions(pgs_adjoint="unrolled", forward="production")
    with test.assertRaisesRegex(ValueError, "world_diagnostics"):
        steel.DifferentiableOptions(pgs_adjoint="implicit", forward="production", forward_residual_policy="zero")
    model = _build_box_chain_on_plane(device)
    for kwargs in (
        {"velocity_iterations": 2},
        {"contact_compliance": True},
        {"enable_joint_friction": True},
        {"row_schedule": "phased"},
        {"reuse_kinematics": True},
        {"velocity_terms_theta": 0.5},
    ):
        with test.subTest(**kwargs), test.assertRaisesRegex(ValueError, "differentiable=True requires"):
            _solver(model, {**_CONTACT_OPTIONS, "nesterov_momentum": False, **kwargs}, _options())


def _patch_rollout(device, options, *, differentiable, recompute_at=None, steps=24):
    """Pushed boxes on patch friction; with ``recompute_at``, that step is solved twice around a history restore."""
    worlds = 3
    model = _build_patch_boxes(device, worlds, requires_grad=differentiable)
    solver = _solver(model, options, _options() if differentiable else None)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64 * worlds, contact_matching="latest")
    contacts = pipeline.contacts()
    states = [model.state(requires_grad=differentiable) for _ in range(steps + 1)]
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    control = model.control()
    joint_f = np.zeros((worlds, 6), np.float32)
    joint_f[:, 0] = (6.0, 15.0, 30.0)
    joint_f[:, 5] = 0.3
    history = None
    for k in range(steps):
        control.joint_f.assign((joint_f if k >= 8 else 0.0 * joint_f).reshape(-1))
        pipeline.collide(states[k], contacts)
        if k == recompute_at:
            history = solver.step_history()
            solver.save_step_history(history)
            solver.step(states[k], states[k + 1], control, contacts, _PATCH_DT)
            first = states[k + 1].joint_qd.numpy().copy()
            solver.restore_step_history(history)
        tape = wp.Tape() if differentiable else None
        if tape is not None:
            tape.__enter__()
        solver.step(states[k], states[k + 1], control, contacts, _PATCH_DT)
        if tape is not None:
            tape.__exit__(None, None, None)
        if k == recompute_at:
            np.testing.assert_array_equal(states[k + 1].joint_qd.numpy(), first)
    return states, solver


def _patch_option_sets(device):
    sets = {"patches": {**_PATCH_OPTIONS, "iterations": 16, "nesterov_momentum": False}}
    sets["patches_warmstart"] = {**sets["patches"], "contact_warmstart": True}
    if wp.get_device(device).is_cuda:
        sets["patches_nesterov"] = {**_PATCH_OPTIONS, "iterations": 16}
        sets["patches_nesterov_warmstart"] = {**sets["patches_nesterov"], "contact_warmstart": True}
    return sets


def test_production_patch_forward_matches_default_bitwise(test, device):
    """friction_anchor_beta=0.2: the production forward is the default step, and the gather reproduces it."""
    for name, options in _patch_option_sets(device).items():
        reference, _ = _patch_rollout(device, options, differentiable=False)
        result, solver = _patch_rollout(device, options, differentiable=True)
        with test.subTest(options=name):
            for k in range(1, len(result)):
                for attribute in ("joint_q", "joint_qd", "body_q", "body_qd"):
                    np.testing.assert_array_equal(
                        getattr(result[k], attribute).numpy(), getattr(reference[k], attribute).numpy()
                    )
                diagnostics = solver.differentiable_diagnostics(result[k])
                test.assertLess(float(diagnostics.forward_mismatch.numpy().max()), 1.0e-4)
                test.assertFalse(np.any(diagnostics.flags.numpy() & steel.DifferentiableDiagnostics.FORWARD_LAYOUT))
                # The guard sweeps patch rows against their region's pooled load, as the solve does.
                test.assertLess(float(diagnostics.forward_residual.numpy().max()), 1.0e-3)


def test_step_history_restore_repeats_a_step(test, device):
    """save/restore_step_history around a repeated step: the repeat and the rest of the rollout are unchanged."""
    for name, options in _patch_option_sets(device).items():
        with test.subTest(options=name):
            reference, _ = _patch_rollout(device, options, differentiable=False)
            repeated, _ = _patch_rollout(device, options, differentiable=False, recompute_at=14)
            np.testing.assert_array_equal(repeated[-1].joint_qd.numpy(), reference[-1].joint_qd.numpy())
            # The production forward recomputed inside a tape, as a checkpointing trainer does.
            taped, _ = _patch_rollout(device, options, differentiable=True, recompute_at=14)
            np.testing.assert_array_equal(taped[-1].joint_qd.numpy(), reference[-1].joint_qd.numpy())


def test_step_history_rejects_another_solver(test, device):
    """Saving into or restoring from another solver's history raises and leaves the history unchanged."""
    model = _build_box_chain_on_plane(device, requires_grad=False)
    options = {**_CONTACT_OPTIONS, "nesterov_momentum": False, "contact_warmstart": True}
    a, b = _solver(model, options), _solver(model, options)
    inputs = _contact_inputs(model)
    _rollout(model, a, inputs, 3)
    _rollout(model, b, {**inputs, "joint_qd": 0.0 * inputs["joint_qd"]}, 1)
    history, other = a.step_history(), b.step_history()
    a.save_step_history(history)
    b.save_step_history(other)
    saved = {name: array.numpy().copy() for name, array in history.buffers.items()}
    test.assertTrue(any(not np.array_equal(value, other.buffers[name].numpy()) for name, value in saved.items()))
    with test.assertRaisesRegex(ValueError, "another SolverSteel"):
        b.save_step_history(history)
    with test.assertRaisesRegex(ValueError, "another SolverSteel"):
        b.restore_step_history(history)
    for name, value in saved.items():
        with test.subTest(buffer=name):
            np.testing.assert_array_equal(history.buffers[name].numpy(), value)
    a.restore_step_history(history)


def test_production_patch_gradient_matches_finite_difference(test, device):
    """Patch friction with the production forward: implicit and barrier against central differences of it."""
    for scene, floors in ((_sliding_boxes(), (0.999, 0.97)), (_held_grasps(), (0.999, 0.99))):
        for adjoint, floor in zip(("implicit", "barrier"), floors, strict=True):
            cosines, plan = scene.cosines(device, adjoint, forward="production")
            with test.subTest(scene=scene.build.__name__, adjoint=adjoint):
                test.assertEqual(plan.implicit_status.numpy().tolist(), [0, 0])
                test.assertTrue(np.all(cosines > floor), cosines)


def _build_closed_jaws(device):
    """Two prismatic pads of one articulation pressed together: their contact's spin row has no mobility."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    newton.solvers.SolverSteel.register_custom_attributes(builder)
    cfg = newton.ModelBuilder.ShapeConfig(mu=1.0, restitution=0.0)
    base = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.01))
    joints = [builder.add_joint_revolute(-1, base, axis=(0.0, 0.0, 1.0), armature=0.01)]
    for side in (-1.0, 1.0):
        pad = builder.add_link(
            mass=0.2,
            inertia=wp.mat33(np.eye(3) * 2.0e-4),
            xform=wp.transform(wp.vec3(0.0149 * side, 0.0, 0.0), wp.quat_identity()),
        )
        builder.add_shape_box(pad, hx=0.015, hy=0.03, hz=0.03, cfg=cfg)
        joints.append(
            builder.add_joint_prismatic(
                base,
                pad,
                parent_xform=wp.transform(wp.vec3(0.0149 * side, 0.0, 0.0), wp.quat_identity()),
                axis=(-side, 0.0, 0.0),
                target_ke=300.0,
                target_kd=20.0,
                armature=0.01,
            )
        )
    builder.add_articulation(joints)
    model = builder.finalize(device=device, requires_grad=True)
    set_torsion_radius(model, 0.01)
    return model


def test_immobile_spin_row_keeps_gradients_finite(test, device):
    """A torsion group whose spin row no DOF moves is held at zero, instead of a singular adjoint system."""
    for adjoint in ("implicit", "barrier"):
        model = _build_closed_jaws(device)
        solver = _solver(model, {"friction_anchor_beta": 0.0, "nesterov_momentum": False}, _options(adjoint))
        pipeline = newton.CollisionPipeline(model, rigid_contact_max=64)
        contacts = pipeline.contacts()
        states = [model.state(requires_grad=True) for _ in range(2)]
        newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
        control = model.control(requires_grad=True)
        control.joint_target_q.assign(np.array([0.0, 0.01, 0.01], np.float32))
        pipeline.collide(states[0], contacts)
        test.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)
        tape = wp.Tape()
        with tape:
            solver.step(states[0], states[1], control, contacts, _DT)
        rows = states[1]._steel_differentiable_buffers.contacts
        spin = rows.row_type.numpy()[0, : rows.row_count.numpy()[0]] == PGS_CONSTRAINT_TYPE_TORSION
        test.assertTrue(np.any(spin))
        tape.backward(grads={states[1].joint_qd: wp.ones_like(states[1].joint_qd)})
        with test.subTest(adjoint=adjoint):
            test.assertTrue(np.all(np.isfinite(states[0].joint_qd.grad.numpy())))
            test.assertTrue(np.all(np.isfinite(control.joint_target_q.grad.numpy())))
            test.assertEqual(solver._differentiable_step.implicit_status.numpy().tolist(), [0, 0])


def test_production_velocity_limit_impulses_reproduce_forward(test, device):
    """Joint velocity-limit rows at their bound: the linearization reproduces the default step's velocities."""
    options = {
        "enable_joint_limits": True,
        "enable_joint_velocity_limits": True,
        "velocity_limit_activation_fraction": 0.7,
        "nesterov_momentum": wp.get_device(device).is_cuda,
    }
    model = _build_limited_chain(device, velocity_limit=1.5)
    solver = _solver(model, options, _options())
    tape = wp.Tape()
    states, _ = _limited_rollout(model, solver, 4.0 * _LIMIT_FORCE, 30, tape=tape)
    held = 0
    for state in states[1:]:
        diagnostics = solver.differentiable_diagnostics(state)
        test.assertLess(float(diagnostics.forward_mismatch.numpy().max()), 1.0e-4)
        rows = state._steel_differentiable_buffers.contacts
        count = int(rows.row_count.numpy()[0])
        kinds = rows.row_type.numpy()[0, :count]
        impulses = rows.impulses[-1].numpy()[0, :count]
        held += int(np.sum((kinds == 4) & (impulses > 0.0)))
    test.assertGreater(held, 0)
    # Impulses the stateless projection left inside the limit are history: held constant, not a NaN world.
    tape.backward(grads={states[-1].joint_qd: wp.ones_like(states[-1].joint_qd)})
    test.assertTrue(np.all(np.isfinite(states[0].joint_qd.grad.numpy())))
    test.assertEqual(solver._differentiable_step.implicit_status.numpy().tolist(), [0, 0])


def test_production_rigid_velocity_limits_are_gathered(test, device):
    """Free-body speed-limit rows get the default step's impulses: no FORWARD_LAYOUT, and the clamp is in the adjoint.

    The cube enters at 2 m/s along x against a 1 m/s limit, so the default step clamps x and leaves y and z free.
    """
    options = {"iterations": 16, "friction_anchor_beta": 0.0, "articulation_constraint_max": 32}
    options["nesterov_momentum"] = False
    qd = np.array([2.0, 0.0, 1.0, 0.0, 0.3, 0.0], np.float32)

    def step(model, solver, joint_qd, tape=None):
        states = [model.state(requires_grad=model.requires_grad) for _ in range(2)]
        states[0].joint_qd.assign(joint_qd)
        newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
        with tape or contextlib.nullcontext():
            solver.step(states[0], states[1], model.control(), None, _DT)
        return states

    model = _build_speed_limited_box(device)
    solver = _solver(model, options, _options())
    tape = wp.Tape()
    states = step(model, solver, qd, tape)
    diagnostics = solver.differentiable_diagnostics(states[1])
    test.assertEqual(int(diagnostics.flags.numpy()[0]) & steel.DifferentiableDiagnostics.FORWARD_LAYOUT, 0)
    test.assertLess(float(diagnostics.forward_mismatch.numpy()[0]), 1.0e-3)
    seed = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], np.float32)
    tape.backward(grads={states[1].joint_qd: wp.array(seed, dtype=float, device=device)})
    gradient = states[0].joint_qd.grad.numpy()[:3]

    reference = _build_speed_limited_box(device, requires_grad=False)
    default = _solver(reference, options)
    eps = 1.0e-2
    for axis in range(3):
        offset = np.zeros(6, np.float32)
        offset[axis] = eps
        plus, minus = (step(reference, default, qd + sign * offset)[1].joint_qd.numpy()[:3] for sign in (1.0, -1.0))
        with test.subTest(axis=axis):
            test.assertAlmostEqual(float(gradient[axis]), float(np.sum(plus - minus) / (2.0 * eps)), delta=0.02)


def test_default_options_run_the_production_forward(test, device):
    """Without options the step is the implicit adjoint of the default step, which it equals bitwise."""
    test.assertEqual(steel.DifferentiableOptions().forward, "production")
    test.assertEqual(steel.DifferentiableOptions().pgs_adjoint, "implicit")
    test.assertEqual(steel.DifferentiableOptions(pgs_adjoint="barrier").forward, "production")
    test.assertEqual(steel.DifferentiableOptions(pgs_adjoint="unrolled").forward, "mirrored")
    with test.assertRaisesRegex(ValueError, "requires pgs_adjoint"):
        steel.DifferentiableOptions(pgs_adjoint="truncated", forward="production")
    options = {**_CONTACT_OPTIONS, "iterations": 16}
    inputs = _contact_inputs(_build_box_chain_on_plane(device))
    reference_model = _build_box_chain_on_plane(device, requires_grad=False)
    reference, _, _ = _rollout(reference_model, _solver(reference_model, options), inputs, 6)
    model = _build_box_chain_on_plane(device)
    solver = _solver(model, {**options, "differentiable": True})
    tape = wp.Tape()
    result, _, _ = _rollout(model, solver, inputs, 6, tape=tape)
    for attribute in ("joint_q", "joint_qd", "body_q", "body_qd"):
        np.testing.assert_array_equal(getattr(result[-1], attribute).numpy(), getattr(reference[-1], attribute).numpy())
    tape.backward(grads={result[-1].joint_qd: wp.ones_like(result[-1].joint_qd)})
    test.assertTrue(np.all(np.isfinite(result[0].joint_qd.grad.numpy())))
    test.assertGreater(float(np.abs(result[0].joint_qd.grad.numpy()).max()), 0.0)


def test_branch_level_adjoint(test, device):
    """Branched contact chains give the same joint gradients with ordered and plain backward atomics."""
    model = _build_gripper(device, worlds=2)
    rng = np.random.default_rng(74)
    inputs = {
        "joint_q": model.joint_q.numpy(),
        "joint_qd": rng.normal(0, 0.015, model.joint_dof_count).astype(np.float32),
        "joint_f": rng.normal(0, 0.1, model.joint_dof_count).astype(np.float32),
    }
    weights = (rng.normal(size=model.joint_coord_count), rng.normal(size=model.joint_dof_count))
    results = []
    for ordered in (True, False):
        solver = _solver(
            model,
            {"parallel_tree": True, "iterations": 8},
            _options(deterministic_adjoint=ordered),
        )
        results.append(_loss_gradient(model, solver, inputs, 2, weights))
    (expected, contacts, _), (actual, other_contacts, _) = results
    test.assertEqual(contacts, other_contacts)
    test.assertGreater(min(contacts), 0)
    for name in expected:
        test.assertTrue(np.isfinite(actual[name]).all())
        np.testing.assert_allclose(actual[name], expected[name], rtol=1e-4, atol=1e-5)


def test_detached_body_outputs(test, device):
    """Preserve body values and joint gradients without recording unused output kinematics."""
    model = _build_box_chain_on_plane(device)
    options = {**_CONTACT_OPTIONS, "iterations": 16}
    inputs = _contact_inputs(model)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64)
    contacts = pipeline.contacts()
    results = []
    for detach in (False, True):
        solver = _solver(model, options, _options())
        s0, s1 = model.state(), model.state()
        s0.joint_q.assign(inputs["joint_q"])
        s0.joint_qd.assign(inputs["joint_qd"])
        newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
        pipeline.collide(s0, contacts)
        if detach:
            s1.body_q.requires_grad = False
            s1.body_qd.requires_grad = False
        control = model.control()
        control.joint_f.assign(inputs["joint_f"])
        with wp.Tape() as tape:
            solver.step(s0, s1, control, contacts, _DT)
        tape.backward(grads={s1.joint_qd: wp.ones_like(s1.joint_qd)})
        results.append((len(tape.launches), s1, s0.joint_qd.grad.numpy(), control.joint_f.grad.numpy()))
    ref, fast = results
    for name in ("joint_q", "joint_qd", "body_q", "body_qd"):
        np.testing.assert_array_equal(getattr(ref[1], name).numpy(), getattr(fast[1], name).numpy())
    for a, b in zip(ref[2:], fast[2:], strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)
    test.assertLess(fast[0], ref[0])


def test_reused_state_clears_implicit_error(test, device):
    """A state stepped into again without rows reports no implicit error, as a fresh one does, after the backward."""
    model = _build_box_chain_on_plane(device)
    options = {**_CONTACT_OPTIONS, "iterations": 8, "nesterov_momentum": False}
    solver = _solver(model, options, _options(implicit_regularization=1.0e-2))
    tape = wp.Tape()
    states, control, _ = _rollout(model, solver, _contact_inputs(model), 1, tape=tape)
    tape.backward(grads={states[-1].joint_qd: wp.ones_like(states[-1].joint_qd)})
    diagnostics = solver.differentiable_diagnostics(states[-1])
    test.assertGreater(float(diagnostics.implicit_error.numpy()[0]), 0.0)
    tape = wp.Tape()
    with tape:
        solver.step(states[0], states[1], control, None, _DT)
    test.assertEqual(float(diagnostics.implicit_error.numpy()[0]), 0.0)
    tape.backward(grads={states[-1].joint_qd: wp.ones_like(states[-1].joint_qd)})
    test.assertEqual(float(diagnostics.implicit_error.numpy()[0]), 0.0)


def test_backward_keeps_barrier_flags(test, device):
    """The leaving pass rewrites only the adjoint bit; the barrier's fallback bit survives the backward."""
    model = _build_box_chain_on_plane(device)
    solver = _solver(
        model,
        {**_CONTACT_OPTIONS, "nesterov_momentum": False},
        steel.DifferentiableOptions(
            forward="mirrored", pgs_adjoint="barrier", barrier_max_rows=0, world_diagnostics=True
        ),
    )
    weights = (np.ones(model.joint_coord_count, np.float32), np.ones(model.joint_dof_count, np.float32))
    _, _, diagnostics = _loss_gradient(model, solver, _contact_inputs(model), 2, weights)
    test.assertTrue(diagnostics.flags.numpy()[0] & steel.DifferentiableDiagnostics.BARRIER_HARD_ROWS)


def test_implicit_refinement_removes_damping_bias(test, device):
    """Each correction shrinks the bias the backward damping leaves, and ``implicit_error`` tracks it.

    One step of the articulated box chain resting on the plane, whose redundant contacts need the damping (the
    undamped system is singular). The step is piecewise linear in the incoming velocity, so a wide stencil is exact.
    """
    options = {**_CONTACT_OPTIONS, "iterations": 8, "nesterov_momentum": False}
    inputs = _contact_inputs(_build_box_chain_on_plane(device))
    reference = _build_box_chain_on_plane(device, requires_grad=False)
    default = _solver(reference, options)
    rng = np.random.default_rng(1)
    weights = (
        rng.normal(size=reference.joint_coord_count).astype(np.float32),
        rng.normal(size=reference.joint_dof_count).astype(np.float32),
    )
    directions = rng.normal(size=(4, reference.joint_dof_count))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)

    def loss(joint_qd):
        states, _, _ = _rollout(reference, default, {**inputs, "joint_qd": joint_qd.astype(np.float32)}, 1)
        return float(weights[0] @ states[-1].joint_q.numpy() + weights[1] @ states[-1].joint_qd.numpy())

    eps = 1.0e-2
    fd = np.array(
        [(loss(inputs["joint_qd"] + eps * d) - loss(inputs["joint_qd"] - eps * d)) / (2.0 * eps) for d in directions]
    )
    errors, estimates = [], []
    for refinement in (0, 1, 2):
        model = _build_box_chain_on_plane(device)
        solver = _solver(model, options, _options(implicit_regularization=1.0e-2, implicit_refinement=refinement))
        gradients, _, diagnostics = _loss_gradient(model, solver, inputs, 1, weights)
        errors.append(np.linalg.norm(directions @ gradients["joint_qd"] - fd) / np.linalg.norm(fd))
        estimates.append(float(diagnostics.implicit_error.numpy()[0]))
    test.assertGreater(errors[0], 3.0e-3)
    test.assertLess(errors[1], 0.05 * errors[0])
    test.assertLess(errors[2], 2.0e-4)
    # The estimate has the damping error's order of magnitude and falls with it.
    test.assertGreater(estimates[0], 0.1 * errors[0])
    test.assertLess(estimates[0], errors[0])
    test.assertLess(estimates[1], 0.05 * estimates[0])


def _speed_limited_hinges_step(device, policy, iterations=1):
    """Plain sweeps of three hinges entering at 3 rad/s against 1.5 rad/s limits; the loss weighs final speeds."""
    options = {"iterations": iterations, "nesterov_momentum": False, "enable_joint_limits": True}
    options["enable_joint_velocity_limits"] = True
    model = _build_limited_chain(device, velocity_limit=1.5)
    solver = _solver(model, options, _options(forward_residual_policy=policy))
    tape = wp.Tape()
    states, control = _limited_rollout(model, solver, np.zeros(3, np.float32), 1, np.full(3, 3.0, np.float32), tape)
    weights = wp.array([0.36, -0.81, 0.29], dtype=float, device=device)
    tape.backward(grads={states[1].joint_qd: weights})
    return control.joint_f.grad.numpy(), solver.differentiable_diagnostics(states[1])


def test_residual_guard_sweeps_velocity_limit_rows(test, device):
    """The guard's sweep includes the velocity-limit phase, which moves this one-sweep solve's joint speeds."""
    unconverged = steel.DifferentiableDiagnostics.FORWARD_UNCONVERGED
    tolerance = steel.DifferentiableOptions().forward_residual_tolerance
    _, diagnostics = _speed_limited_hinges_step(device, "flag")
    test.assertTrue(diagnostics.flags.numpy()[0] & unconverged)
    test.assertGreater(float(diagnostics.forward_residual.numpy()[0]), tolerance)
    refined, diagnostics = _speed_limited_hinges_step(device, "refine")
    test.assertFalse(diagnostics.flags.numpy()[0] & unconverged)
    test.assertLess(float(diagnostics.forward_residual.numpy()[0]), tolerance)
    # Refinement converges the velocity-limit rows too: it linearizes where a long solve does.
    converged, _ = _speed_limited_hinges_step(device, "flag", iterations=64)
    np.testing.assert_allclose(refined, converged, rtol=1.0e-3, atol=1.0e-5)


def test_untaped_step_invalidates_diagnostics(test, device):
    """An untaped production step into a taped step's output leaves no diagnostics behind, as for a fresh output."""
    model = _build_box_chain_on_plane(device)
    solver = _solver(model, {**_CONTACT_OPTIONS, "iterations": 1, "nesterov_momentum": False}, _options())
    tape = wp.Tape()
    states, control, counts = _rollout(model, solver, _contact_inputs(model), 1, tape=tape)
    test.assertGreater(counts[0], 0)
    test.assertGreater(float(solver.differentiable_diagnostics(states[1]).forward_residual.numpy()[0]), 0.0)
    solver.step(states[0], states[1], control, None, _DT)
    with test.assertRaisesRegex(ValueError, "not written"):
        solver.differentiable_diagnostics(states[1])
    with wp.Tape():
        solver.step(states[0], states[1], control, None, _DT)
    test.assertEqual(float(solver.differentiable_diagnostics(states[1]).forward_residual.numpy()[0]), 0.0)


def test_production_buffers_skip_sweep_iterates(test, device):
    """The production forward differentiates no sweep, so its buffers keep no per-sweep iterates."""
    sizes = []
    for iterations in (1, 8):
        model = _build_box_chain_on_plane(device)
        solver = _solver(model, {**_CONTACT_OPTIONS, "iterations": iterations, "nesterov_momentum": False}, _options())
        states, _, _ = _rollout(model, solver, _contact_inputs(model), 1, tape=wp.Tape())
        rows = states[1]._steel_differentiable_buffers.contacts
        test.assertEqual(len(rows.impulses), 1)
        test.assertEqual(len(rows.residuals), 0)
        sizes.append(rows.gradients.buffer.capacity)
    test.assertEqual(sizes[0], sizes[1])


class TestSteelDifferentiableProduction(unittest.TestCase):
    pass


for _device in get_test_devices():
    for _test in (
        test_production_forward_matches_default_bitwise,
        test_production_gradient_matches_finite_difference,
        test_production_gradient_matches_mirrored,
        test_residual_guard_flags_zeroes_and_refines,
        test_residual_guard_keeps_independent_input_adjoints,
        test_residual_guard_reuses_output_with_new_gradients,
        test_production_forward_without_tape_runs_default_step_only,
        test_production_temporal_and_membership_guards,
        test_production_forward_rejects_unsupported_configs,
        test_backward_keeps_barrier_flags,
        test_production_patch_forward_matches_default_bitwise,
        test_step_history_restore_repeats_a_step,
        test_step_history_rejects_another_solver,
        test_production_patch_gradient_matches_finite_difference,
        test_production_velocity_limit_impulses_reproduce_forward,
        test_implicit_refinement_removes_damping_bias,
        test_production_rigid_velocity_limits_are_gathered,
        test_default_options_run_the_production_forward,
        test_detached_body_outputs,
        test_reused_state_clears_implicit_error,
        test_residual_guard_sweeps_velocity_limit_rows,
        test_untaped_step_invalidates_diagnostics,
        test_production_buffers_skip_sweep_iterates,
    ):
        add_function_test(TestSteelDifferentiableProduction, _test.__name__, _test, devices=[_device])
    if _device.is_cuda:
        add_function_test(
            TestSteelDifferentiableProduction,
            test_branch_level_adjoint.__name__,
            test_branch_level_adjoint,
            devices=[_device],
        )
        # Contact torsion is CUDA-only.
        add_function_test(
            TestSteelDifferentiableProduction,
            test_immobile_spin_row_keeps_gradients_finite.__name__,
            test_immobile_spin_row_keeps_gradients_finite,
            devices=[_device],
        )


if __name__ == "__main__":
    unittest.main()
