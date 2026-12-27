# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Production contact laws in the implicit and barrier adjoints: regularization, torsion, backward-only band."""

import contextlib
import os
import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.steel.kernels import (
    PGS_CONSTRAINT_TYPE_CONTACT,
    PGS_CONSTRAINT_TYPE_CONTACT_ROLLING,
    PGS_CONSTRAINT_TYPE_CONTACT_SPIN,
    PGS_CONSTRAINT_TYPE_FRICTION,
    PGS_CONSTRAINT_TYPE_TORSION,
)
from newton.solvers import SolverSteel, steel
from newton.tests.steel._fixtures import set_torsion_radius
from newton.tests.steel.test_differentiable import (
    _CONTACT_OPTIONS,
    _PRODUCTION_PROFILE,
    _build_box_chain_on_plane,
    _build_free_shape,
    _build_gripper,
    _build_slider_on_plane,
    _build_torsion_scene,
    _production_pipeline,
    _rolling_inputs,
)
from newton.tests.steel.test_differentiable_barrier import _ROWS, _delassus, _Problem
from newton.tests.steel.test_differentiable_implicit import (
    _FRICTION_OPTIONS,
    _assert_gradients_close,
    _contact_gradients,
    _slider_inputs,
)
from newton.tests.unittest_utils import add_function_test, get_test_devices

# The production preset minus what the implicit and barrier adjoints still reject (patches, velocity limits,
# free-body rolling rows); the reference default step runs without momentum, as the differentiable forward does.
_PARITY_PROFILE = {
    **_PRODUCTION_PROFILE,
    "friction_anchor_beta": 0.0,
    "enable_joint_velocity_limits": False,
    # The gripper's free bodies carry speed limits, which the mirrored forward clamps statelessly.
    "velocity_limit_mode": "stateless",
    "free_rigid_rolling_friction": 0.0,
    "enable_sleeping": False,
    "nesterov_momentum": False,
}
_PRODUCTION_GAP = 0.005
_BAND_GAP = 0.02
_GATE = 2.0 * _PRODUCTION_GAP
_BAND = 2.0 * _BAND_GAP
# These tests read state and control gradients only. The barrier adjoint gives no friction-coefficient gradient, so they
# say so (friction_gradients=False) instead of triggering the warning for models whose shape_material_mu requires grad,
# and check no model-array gradients (checked_parameters=()).
_STATE_GRADIENTS_ONLY = {
    "implicit": {"checked_parameters": ()},
    "barrier": {"checked_parameters": (), "friction_gradients": False},
}


def _report(line):
    """Append a measurement to the file named by NEWTON_PARITY_REPORT, if set."""
    path = os.environ.get("NEWTON_PARITY_REPORT")
    if path:
        with open(path, "a") as report:
            report.write(line + "\n")


def _cosine(a, b):
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return float("nan")
    return float(np.dot(a, b) / (na * nb))


def test_adjoints_accept_regularization_and_torsion(test, device):
    """Construction with production regularization and torsion no longer raises for implicit or barrier."""
    model = _build_torsion_scene(device, "box")
    if not wp.get_device(device).is_cuda:
        # Contact torsion runs on CUDA only.
        set_torsion_radius(model, 0.0)
    for adjoint in ("implicit", "barrier"):
        with test.subTest(adjoint=adjoint):
            SolverSteel(
                model,
                differentiable=True,
                contact_regularization=0.01,
                differentiable_options=steel.DifferentiableOptions(
                    forward="mirrored", pgs_adjoint=adjoint, **_STATE_GRADIENTS_ONLY[adjoint]
                ),
                friction_anchor_beta=0.0,
            )


def test_implicit_regularized_matches_converged_unrolled(test, device):
    """Penetrating rows solve (C + D) lambda + rhs = 0; the implicit adjoint differentiates D in diag.

    The regularization is well above production's 0.01, so a missing D would show past the tolerance.
    """
    options = {**_CONTACT_OPTIONS, "contact_regularization": 0.3}
    friction = {**_FRICTION_OPTIONS, "contact_regularization": 0.3}
    rng = np.random.default_rng(0)
    model = _build_box_chain_on_plane(device)
    box_inputs = {
        "joint_q": model.joint_q.numpy().copy(),
        "joint_qd": (0.05 * rng.normal(size=model.joint_dof_count)).astype(np.float32),
        "joint_f": (0.5 * rng.normal(size=model.joint_dof_count)).astype(np.float32),
    }
    slider_q = np.array([0.0, 0.0, -0.003], np.float32)
    for name, build, inputs, case_options in (
        ("box chain", _build_box_chain_on_plane, box_inputs, options),
        ("stick", _build_slider_on_plane, {**_slider_inputs(2.0), "joint_q": slider_q}, friction),
        ("slide", _build_slider_on_plane, {**_slider_inputs(60.0), "joint_q": slider_q}, friction),
    ):
        model = build(device)
        _, unrolled, _ = _contact_gradients(model, inputs, 4, iterations=128, adjoint="unrolled", options=case_options)
        _, implicit, plan = _contact_gradients(
            model, inputs, 4, iterations=128, adjoint="implicit", options=case_options
        )
        with test.subTest(case=name):
            test.assertEqual(plan.implicit_status.numpy().tolist(), [0, 0])
            _assert_gradients_close(test, implicit, unrolled, 2.0e-2)


def test_implicit_torsion_matches_converged_unrolled(test, device):
    """Sticking and sliding spin rows: the implicit adjoint against the converged unrolled sweeps."""
    for shape, spin in (("sphere", 20.0), ("sphere", 0.3), ("box", 0.3), ("box", 20.0)):
        model = _build_torsion_scene(device, shape)
        qd = np.array([0.2, 0.1, 0.0, 0.0, 0.0, spin, 0.5], np.float32)
        inputs = {"joint_q": model.joint_q.numpy().copy(), "joint_qd": qd, "joint_f": np.zeros(7, np.float32)}
        options = {"friction_anchor_beta": 0.0, "contact_regularization": 0.01}
        _, unrolled, _ = _contact_gradients(model, inputs, 3, iterations=128, adjoint="unrolled", options=options)
        _, implicit, plan = _contact_gradients(model, inputs, 3, iterations=128, adjoint="implicit", options=options)
        with test.subTest(shape=shape, spin=spin):
            test.assertEqual(plan.implicit_status.numpy().tolist(), [0, 0])
            _assert_gradients_close(test, implicit, unrolled, 2.0e-2)


def _law_problem(device, rng):
    """Two cones in one torsion group plus a sticking spin row, and a lone regularized cone with a sliding spin."""
    contact, friction, spin = PGS_CONSTRAINT_TYPE_CONTACT, PGS_CONSTRAINT_TYPE_FRICTION, PGS_CONSTRAINT_TYPE_TORSION
    worlds = []
    for regime in ("stick", "slide"):
        types = [contact, friction, friction, contact, friction, friction, spin]
        m = len(types)
        C = _delassus(rng, m, m + 3)
        rhs = np.zeros(m)
        rhs[[0, 3]] = -0.5, -0.4
        rhs[[1, 2, 4, 5]] = 0.05 * rng.normal(size=4)
        rhs[6] = 0.02 if regime == "stick" else 3.0
        worlds.append(
            {
                "type": types,
                "parent": [-1, 0, 0, -1, 3, 3, 0],
                "mu": [0.0, 0.6, 0.6, 0.0, 0.6, 0.6, 0.6],
                "C": C,
                "rhs": rhs,
                "phi": np.where(np.array(types) == contact, -0.001, 0.0),
                "lam": np.zeros(m),
                "pair": [0, 0, 0, 0, 0, 0, -1],
            }
        )
    problem = _Problem(device, worlds)
    torsion_group = np.full(problem.rhs.shape, -1, np.int32)
    torsion_group[:, [0, 3]] = 6
    radius = np.zeros(problem.rhs.shape, np.float32)
    radius[:, 6] = 0.05
    diag = np.einsum("wii->wi", problem.C).astype(np.float32) + 1.0e-6
    row_w = np.ones(problem.rhs.shape, np.float32)
    row_w[:, [0, 3]] = 1.0 / 1.01
    # Hard impulses decide the spin row classes: a free spin in the first world, a saturated one in the second.
    lam = np.zeros(problem.rhs.shape, np.float32)
    lam[:, [0, 3]] = 1.0, 0.8
    lam[:, [1, 2, 4, 5]] = 0.1, -0.05, 0.02, 0.1
    bound = 0.05 * (0.6 * 1.8 - np.hypot(0.1, -0.05) - np.hypot(0.02, 0.1))
    lam[0, 6] = 0.2 * bound
    lam[1, 6] = -bound
    return problem, {"diag": diag, "row_w": row_w, "torsion_group": torsion_group, "torsion_radius": radius, "lam": lam}


def test_barrier_laws_match_finite_differences(test, device):
    """Barrier VJP with regularized cones and sticking/sliding spin rows against central differences of the barrier."""
    rng = np.random.default_rng(4)
    problem, laws = _law_problem(device, rng)
    lam_bar = rng.normal(size=problem.rhs.shape).astype(np.float32)
    energy = 1.0e-3
    base = problem.solve(problem.rhs, problem.C, problem.phi, lam_bar, energy=energy, **laws)
    np.testing.assert_array_equal(base["handled"], 1)
    test.assertTrue(np.all(base["residual"] < 1.0e-6), base["residual"])
    wide = problem.solve(problem.rhs, problem.C, problem.phi, lam_bar, energy=energy, lanes=128, **laws)
    for key in ("impulse", "rhs_bar", "C_bar", "diag_bar"):
        np.testing.assert_allclose(wide[key], base[key], rtol=1.0e-5, atol=1.0e-7)
    # The sliding spin row sits on its group's remaining budget.
    p = base["impulse"].astype(np.float64)
    remaining = 0.05 * (0.6 * (p[1, 0] + p[1, 3]) - np.hypot(p[1, 1], p[1, 2]) - np.hypot(p[1, 4], p[1, 5]))
    test.assertAlmostEqual(float(p[1, 6]), -float(remaining), delta=1.0e-5)
    test.assertTrue(np.any(base["diag_bar"][:, [0, 3]] != 0.0))
    for trial in range(3):
        drhs = rng.normal(size=problem.rhs.shape) * 1.0e-3
        dC = rng.normal(size=problem.C.shape) * 1.0e-3
        ddiag = rng.normal(size=problem.rhs.shape) * 1.0e-3
        zero_rhs, zero_C = np.zeros_like(drhs), np.zeros_like(dC)
        for name, (delta_rhs, delta_C, delta_diag), predicted in (
            ("rhs", (drhs, zero_C, 0.0 * ddiag), (base["rhs_bar"] * drhs).sum(1)),
            ("C", (zero_rhs, dC, 0.0 * ddiag), (base["C_bar"] * dC).sum((1, 2))),
            ("diag", (zero_rhs, zero_C, ddiag), (base["diag_bar"] * ddiag).sum(1)),
        ):
            plus, minus = (
                problem.solve(
                    problem.rhs + sign * delta_rhs,
                    problem.C + sign * delta_C,
                    problem.phi,
                    lam_bar,
                    energy=energy,
                    **{**laws, "diag": laws["diag"] + sign * delta_diag},
                )["impulse"]
                for sign in (1.0, -1.0)
            )
            fd = ((plus - minus) * lam_bar).sum(1) / 2.0
            with test.subTest(trial=trial, input=name):
                np.testing.assert_allclose(predicted, fd, rtol=5.0e-3, atol=1.0e-3 * np.abs(fd).max())


def _slider_worlds(device, heights, gap, requires_grad=True):
    """One prismatic x/y/z sphere (radius 0.1) per world over a shared plane; ``heights`` are the sphere gaps."""
    robot = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, restitution=0.0, gap=gap, density=0.0)
    inertia = wp.mat33(np.eye(3) * 0.01)
    link_x = robot.add_link(mass=1.0, inertia=inertia)
    link_y = robot.add_link(mass=0.5, inertia=inertia)
    link_z = robot.add_link(mass=0.3, inertia=inertia, xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()))
    robot.add_shape_sphere(link_z, radius=0.1, cfg=cfg)
    joints = [
        robot.add_joint_prismatic(-1, link_x, axis=(1.0, 0.0, 0.0)),
        robot.add_joint_prismatic(link_x, link_y, axis=(0.0, 1.0, 0.0)),
        robot.add_joint_prismatic(
            link_y, link_z, axis=(0.0, 0.0, 1.0), parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity())
        ),
    ]
    robot.add_articulation(joints)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    builder.replicate(robot, len(heights), spacing=(1.0, 0.0, 0.0))
    builder.add_ground_plane(cfg=cfg)
    model = builder.finalize(device=device, requires_grad=requires_grad)
    q = np.zeros((len(heights), 3), np.float32)
    q[:, 2] = heights
    return model, q.reshape(-1)


def _band_step(model, q, qd, *, adjoint, gate=None, band=None, seed=None, energy=1.0e-3, band_rows=192):
    """One step; with ``seed`` also the input gradients of ``seed . qd_1`` and the barrier surrogate ``qd_1``.

    The surrogate replaces the forward impulses by the barrier's: ``qd_1 + Y (p - lambda)``.
    """
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=8 * model.world_count)
    solver = SolverSteel(
        model,
        differentiable=True,
        iterations=64,
        contact_gap_gate=gate,
        differentiable_options=steel.DifferentiableOptions(
            forward="mirrored",
            pgs_adjoint=adjoint,
            barrier_energy=energy,
            backward_contact_band=band,
            barrier_band_rows=band_rows,
            world_diagnostics=True,
            **_STATE_GRADIENTS_ONLY[adjoint],
        ),
        **_FRICTION_OPTIONS,
    )
    states = [model.state(requires_grad=True) for _ in range(2)]
    states[0].joint_q.assign(q)
    states[0].joint_qd.assign(qd)
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    contacts = pipeline.contacts()
    pipeline.collide(states[0], contacts)
    tape = wp.Tape()
    with tape:
        solver.step(states[0], states[1], None, contacts, 0.01)
    result = {"qd": states[1].joint_qd.numpy().copy(), "solver": solver, "state": states[1]}
    if seed is None:
        return result
    tape.backward(grads={states[1].joint_qd: wp.array(seed, dtype=float, device=model.device)})
    result["joint_q"] = states[0].joint_q.grad.numpy().copy()
    result["joint_qd"] = states[0].joint_qd.grad.numpy().copy()
    plan = solver._differentiable_step
    rows = plan.buffers(states[1]).contacts
    lam = rows.impulses[-1].numpy()
    total = (rows.total_row_count if band is not None else rows.row_count).numpy()
    if adjoint == "barrier":
        delta = plan.barrier_impulse.numpy() - lam
        Y = rows.Y[3].numpy()
        surrogate = result["qd"].reshape(-1, 3).copy()
        for world in range(model.world_count):
            surrogate[world] += delta[world, : total[world]] @ Y[world, : total[world]]
        result["surrogate"] = surrogate.reshape(-1)
    result["rows"] = total
    result["forward_rows"] = rows.row_count.numpy().copy()
    return result


def test_band_near_miss_gradient_matches_finite_differences(test, device):
    """Spheres touching, inside the forward gap, inside the band and beyond it, one per world.

    The forward keeps the production gap (bitwise the step collided at it); the band's near misses get barrier rows
    with zero forward impulse. Per world, the gradient matches central differences of the barrier surrogate, the
    near misses match the barrier with a 4 cm forward gap, and the hard implicit adjoint sees none of them.
    """
    heights = [-0.002, 0.004, 0.015, 0.025, 0.035, 0.06]
    band_model, q = _slider_worlds(device, heights, _BAND_GAP)
    production_model, _ = _slider_worlds(device, heights, _PRODUCTION_GAP)
    worlds = len(heights)
    qd = np.tile(np.array([0.1, -0.05, -0.5], np.float32), worlds)
    rng = np.random.default_rng(7)
    seed = rng.normal(size=3 * worlds).astype(np.float32)
    band = _band_step(band_model, q, qd, adjoint="barrier", gate=_GATE, band=_BAND, seed=seed)
    production = _band_step(production_model, q, qd, adjoint="barrier", seed=seed)
    wide = _band_step(band_model, q, qd, adjoint="barrier", seed=seed)
    hard = _band_step(production_model, q, qd, adjoint="implicit", seed=seed)
    np.testing.assert_array_equal(band["qd"], production["qd"])
    np.testing.assert_array_equal(band["forward_rows"], production["forward_rows"])
    # Contact in the first two worlds; band rows in the next three; nothing beyond the band.
    np.testing.assert_array_equal(band["rows"] - band["forward_rows"], [0, 0, 3, 3, 3, 0])
    gradient = np.concatenate([band["joint_q"].reshape(-1, 3), band["joint_qd"].reshape(-1, 3)], axis=1)
    eps = 1.0e-4
    fd = np.zeros_like(gradient)
    for k in range(6):
        delta = np.zeros((worlds, 3), np.float32)
        delta[:, k % 3] = eps
        dq, dqd = (
            (delta.reshape(-1), 0.0 * delta.reshape(-1)) if k < 3 else (0.0 * delta.reshape(-1), delta.reshape(-1))
        )
        plus = _band_step(band_model, q + dq, qd + dqd, adjoint="barrier", gate=_GATE, band=_BAND, seed=seed)
        minus = _band_step(band_model, q - dq, qd - dqd, adjoint="barrier", gate=_GATE, band=_BAND, seed=seed)
        fd[:, k] = ((plus["surrogate"] - minus["surrogate"]) * seed).reshape(worlds, 3).sum(1) / (2.0 * eps)
    for world, height in enumerate(heights):
        cosine = _cosine(gradient[world], fd[world])
        _report(f"{device} band world {world} (gap {height:+.3f} m): cosine vs FD {cosine:.6f}")
        with test.subTest(world=world, height=height):
            test.assertGreater(cosine, 0.999)
            np.testing.assert_allclose(gradient[world], fd[world], rtol=2.0e-2, atol=2.0e-3 * np.abs(fd[world]).max())
    near_miss = [2, 3, 4]
    for name in ("joint_q", "joint_qd"):
        ours, reference, free = (r[name].reshape(-1, 3) for r in (band, wide, hard))
        np.testing.assert_allclose(ours[near_miss], reference[near_miss], rtol=1.0e-4, atol=1.0e-6)
        # The barrier slope of a near miss is absent from the hard adjoint.
        test.assertTrue(np.all(np.abs(ours[near_miss, 2] - free[near_miss, 2]) > 1.0e-5))
        np.testing.assert_array_equal(ours[5], free[5])
    test.assertEqual(int(band["solver"]._differentiable_step.barrier_status.numpy()[2]), 0)


def test_band_rows_respect_their_budget(test, device):
    """Band contacts past barrier_band_rows are dropped, counted and flagged per world."""
    heights = [0.015, 0.025]
    model, q = _slider_worlds(device, heights, _BAND_GAP)
    qd = np.tile(np.array([0.0, 0.0, -0.5], np.float32), 2)
    seed = np.ones(6, np.float32)
    result = _band_step(model, q, qd, adjoint="barrier", gate=_GATE, band=_BAND, seed=seed, band_rows=2)
    diagnostics = result["solver"].differentiable_diagnostics(result["state"])
    np.testing.assert_array_equal(diagnostics.band_dropped.numpy(), [1, 1])
    np.testing.assert_array_equal(diagnostics.band_rows.numpy(), [0, 0])
    status = result["solver"]._differentiable_step.barrier_status.numpy()
    test.assertEqual(int(status[3]), 2)


def test_recorded_step_clears_band_counts(test, device):
    """A recorded step without contacts into a band step's output reports no band rows or drops."""
    for band_rows, rows, dropped in ((192, 3, 0), (0, 0, 1)):
        model, q = _slider_worlds(device, [0.025], _BAND_GAP)
        qd = np.array([0.0, 0.0, -0.5], np.float32)
        result = _band_step(model, q, qd, adjoint="barrier", gate=_GATE, band=_BAND, band_rows=band_rows)
        solver, state = result["solver"], result["state"]
        diagnostics = solver.differentiable_diagnostics(state)
        with test.subTest(band_rows=band_rows, step="band"):
            test.assertEqual(int(diagnostics.band_rows.numpy()[0]), rows)
            test.assertEqual(int(diagnostics.band_dropped.numpy()[0]), dropped)
        start = model.state(requires_grad=True)
        start.joint_q.assign(q)
        newton.eval_fk(model, start.joint_q, start.joint_qd, start)
        with wp.Tape():
            solver.step(start, state, None, None, 0.01)
        diagnostics = solver.differentiable_diagnostics(state)
        with test.subTest(band_rows=band_rows, step="no contacts"):
            test.assertEqual(int(diagnostics.band_rows.numpy()[0]), 0)
            test.assertEqual(int(diagnostics.band_dropped.numpy()[0]), 0)
            test.assertFalse(diagnostics.flags.numpy()[0] & steel.DifferentiableDiagnostics.BARRIER_BAND_DROPPED)


def test_band_options(test, device):
    with test.assertRaisesRegex(ValueError, "pgs_adjoint='barrier'"):
        steel.DifferentiableOptions(forward="mirrored", pgs_adjoint="implicit", backward_contact_band=0.04)
    for band in (0.0, -1.0, float("nan"), float("inf")):
        with test.subTest(band=band), test.assertRaisesRegex(ValueError, "backward_contact_band"):
            steel.DifferentiableOptions(forward="mirrored", pgs_adjoint="barrier", backward_contact_band=band)
    with test.assertRaisesRegex(ValueError, "barrier_band_rows"):
        steel.DifferentiableOptions(forward="mirrored", pgs_adjoint="barrier", barrier_band_rows=-1)
    model, _ = _slider_worlds(device, [0.02], _BAND_GAP)
    with test.assertRaisesRegex(ValueError, "contact_gap_gate"):
        SolverSteel(
            model,
            differentiable=True,
            differentiable_options=steel.DifferentiableOptions(
                forward="mirrored", pgs_adjoint="barrier", backward_contact_band=0.04
            ),
            **_FRICTION_OPTIONS,
        )


def _parity_solver(model, *, differentiable, band=None, gate=None, adjoint="barrier"):
    options = {}
    if differentiable:
        options["differentiable_options"] = steel.DifferentiableOptions(
            forward="mirrored",
            pgs_adjoint=adjoint,
            backward_contact_band=band,
            world_diagnostics=True,
            **_STATE_GRADIENTS_ONLY[adjoint],
        )
    profile = dict(_PARITY_PROFILE)
    if not model.device.is_cuda:
        # Free-body angular overrides and device torsion grouping run on CUDA only.
        for key in ("free_rigid_rolling_friction", "free_rigid_torsional_friction", "contact_torsion_device"):
            profile.pop(key)
    return SolverSteel(model, differentiable=differentiable, contact_gap_gate=gate, **profile, **options)


def _parity_gripper(device, gap, *, worlds=1, requires_grad=True):
    model = _build_gripper(device, requires_grad=requires_grad, round_fingers=True, worlds=worlds)
    if not wp.get_device(device).is_cuda:
        # Contact torsion runs on CUDA only.
        set_torsion_radius(model, 0.0)
    model.shape_gap.fill_(gap)
    return model


def _set_targets(control, worlds, lift, close):
    targets = control.joint_target_q.numpy().reshape(worlds, -1)
    targets[:, -3:] = np.stack([lift, close, close], axis=1)
    control.joint_target_q.assign(targets.reshape(-1))


def test_band_forward_matches_production_gap(test, device):
    """With the band, the forward equals the differentiable step collided at the production gap, bitwise, and the
    default step to its usual tolerance, along the default's squeeze-and-lift trajectory with production
    regularization and (CUDA) torsion."""
    worlds = 2
    lift = np.array([0.0, 0.0], np.float32)
    close = np.array([0.03, 0.025], np.float32)
    reference_model = _parity_gripper(device, _PRODUCTION_GAP, worlds=worlds, requires_grad=False)
    production_model = _parity_gripper(device, _PRODUCTION_GAP, worlds=worlds)
    band_model = _parity_gripper(device, _BAND_GAP, worlds=worlds)
    reference = _parity_solver(reference_model, differentiable=False)
    production = _parity_solver(production_model, differentiable=True)
    banded = _parity_solver(band_model, differentiable=True, band=_BAND, gate=_GATE)
    pipelines = [_production_pipeline(m) for m in (reference_model, production_model, band_model)]
    states = [reference_model.state() for _ in range(121)]
    newton.eval_fk(reference_model, states[0].joint_q, states[0].joint_qd, states[0])
    controls = [m.control() for m in (reference_model, production_model, band_model)]
    errors, band_rows = [], 0
    for k in range(120):
        for control in controls:
            _set_targets(control, worlds, lift if k < 40 else lift + 0.1, close)
        contacts = []
        for pipeline, m in zip(pipelines, (reference_model, production_model, band_model), strict=True):
            state = m.state(requires_grad=m is not reference_model)
            state.joint_q.assign(states[k].joint_q)
            state.joint_qd.assign(states[k].joint_qd)
            newton.eval_fk(m, state.joint_q, state.joint_qd, state)
            contact = pipeline.contacts()
            pipeline.collide(state, contact)
            contacts.append((state, contact))
        reference.step(contacts[0][0], states[k + 1], controls[0], contacts[0][1], 1.0 / 240.0)
        outputs = []
        for solver, (state, contact), control, m in zip(
            (production, banded), contacts[1:], controls[1:], (production_model, band_model), strict=True
        ):
            output = m.state(requires_grad=True)
            tape = wp.Tape()
            with tape:
                solver.step(state, output, control, contact, 1.0 / 240.0)
            tape.backward(grads={output.joint_qd: wp.ones(m.joint_dof_count, dtype=float, device=device)})
            outputs.append(output)
            test.assertTrue(np.all(np.isfinite(state.joint_qd.grad.numpy())))
        band_rows += int(outputs[1]._steel_differentiable_buffers.contacts.band_count.numpy().sum())
        with test.subTest(step=k):
            for attribute in ("joint_q", "joint_qd"):
                np.testing.assert_array_equal(
                    getattr(outputs[1], attribute).numpy(), getattr(outputs[0], attribute).numpy()
                )
        errors.append(float(np.abs(outputs[0].joint_qd.numpy() - states[k + 1].joint_qd.numpy()).max()))
    test.assertGreater(band_rows, 0)
    test.assertGreater(float(states[-1].body_q.numpy()[0][2]), 0.09)
    test.assertLess(max(errors), 2.0e-5)


def test_parity_gripper_gradients_match_finite_differences(test, device):
    """Implicit and barrier (with band) gradients of the lift and finger targets after a grasp, per world, with
    production regularization and (CUDA) torsion, against central differences of the forward."""
    worlds = 3
    lift = np.array([0.1, 0.08, 0.12], np.float32)
    close = np.array([0.03, 0.028, 0.03], np.float32)
    rng = np.random.default_rng(2)
    settle = 30

    for adjoint, gap, band, gate in (
        ("implicit", _PRODUCTION_GAP, None, None),
        ("barrier", _BAND_GAP, _BAND, _GATE),
    ):
        model = _parity_gripper(device, gap, worlds=worlds)
        weights_q = rng.normal(size=model.joint_coord_count)
        weights_qd = rng.normal(size=model.joint_dof_count)

        def loss_of(
            targets, tape=None, model=model, adjoint=adjoint, band=band, gate=gate, wq=weights_q, wqd=weights_qd
        ):
            solver = _parity_solver(model, differentiable=True, band=band, gate=gate, adjoint=adjoint)
            pipeline = _production_pipeline(model)
            states = [model.state(requires_grad=True) for _ in range(settle + 2)]
            newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
            settling, control = model.control(), model.control()
            _set_targets(settling, worlds, np.zeros(worlds, np.float32), close)
            values = control.joint_target_q.numpy().reshape(worlds, -1)
            values[:, -3:] = targets
            control.joint_target_q.assign(values.reshape(-1))
            for k in range(settle + 1):
                contacts = pipeline.contacts()
                pipeline.collide(states[k], contacts)
                live = k == settle
                with tape if (tape is not None and live) else contextlib.nullcontext():
                    solver.step(states[k], states[k + 1], control if live else settling, contacts, 1.0 / 240.0)
            final = states[-1]
            per_world = (wq * final.joint_q.numpy()).reshape(worlds, -1).sum(1) + (
                wqd * final.joint_qd.numpy()
            ).reshape(worlds, -1).sum(1)
            return per_world, final, control, solver

        base = np.stack([lift, close, close], axis=1).astype(np.float32)
        tape = wp.Tape()
        _, final, control, solver = loss_of(base, tape)
        tape.backward(
            grads={
                final.joint_q: wp.array(weights_q.astype(np.float32), dtype=float, device=device),
                final.joint_qd: wp.array(weights_qd.astype(np.float32), dtype=float, device=device),
            }
        )
        gradient = control.joint_target_q.grad.numpy().reshape(worlds, -1)[:, -3:].astype(np.float64)
        fd = np.zeros((worlds, 3))
        for axis in range(3):
            differences = []
            for eps in (3.0e-4, 1.0e-3, 3.0e-3):
                delta = np.zeros((worlds, 3), np.float32)
                delta[:, axis] = eps
                plus = loss_of(base + delta)[0]
                minus = loss_of(base - delta)[0]
                differences.append((plus - minus) / (2.0 * eps))
            fd[:, axis] = np.median(np.stack(differences), axis=0)
        plan = solver._differentiable_step
        for world in range(worlds):
            cosine = _cosine(gradient[world], fd[world])
            _report(f"{device} gripper {adjoint} world {world}: cosine vs FD {cosine:.6f}")
            with test.subTest(adjoint=adjoint, world=world):
                # The barrier differentiates a smoothed surrogate of the hard forward.
                test.assertGreater(cosine, 0.99 if adjoint == "implicit" else 0.95)
        test.assertEqual(int(plan.implicit_status.numpy()[0]), 0)


def _angular_problem(device, rng):
    """A free-body contact with a sliding pair, a rolling pair and a spin row, sticking in one world, at the
    bounds in the other."""
    contact, friction, rolling, spin = (
        PGS_CONSTRAINT_TYPE_CONTACT,
        PGS_CONSTRAINT_TYPE_FRICTION,
        PGS_CONSTRAINT_TYPE_CONTACT_ROLLING,
        PGS_CONSTRAINT_TYPE_CONTACT_SPIN,
    )
    types = [contact, friction, friction, rolling, rolling, spin]
    worlds = []
    lam = np.zeros((2, _ROWS), np.float32)
    for world, regime in enumerate(("stick", "slide")):
        C = _delassus(rng, 6, 9)
        rhs = np.zeros(6)
        rhs[0] = -0.5
        rhs[1:3] = 0.05 * rng.normal(size=2)
        drive = np.array([0.6, -0.8]) * (0.01 if regime == "stick" else 2.0)
        rhs[3:5] = drive
        rhs[5] = 0.01 if regime == "stick" else -1.5
        worlds.append(
            {
                "type": types,
                "parent": [-1, 0, 0, 0, 0, 0],
                "mu": [0.0, 0.6, 0.6, 0.02, 0.02, 0.01],
                "C": C,
                "rhs": rhs,
                "phi": np.array([-0.001, 0, 0, 0, 0, 0]),
                "lam": np.zeros(6),
                "pair": [0, 0, 0, 0, 0, 0],
            }
        )
        lam[world, 0] = 1.2
        lam[world, 1:3] = 0.05, -0.02
        if regime == "stick":
            lam[world, 3:5] = 0.002, -0.001
            lam[world, 5] = 0.001
        else:
            # Opposing the free rolling and spin velocities, at the bounds 0.02 * 1.2 and 0.01 * 1.2.
            lam[world, 3:5] = -0.024 * np.array([0.6, -0.8])
            lam[world, 5] = 0.012
    return _Problem(device, worlds), lam


def test_barrier_free_rigid_angular_rows_match_finite_differences(test, device):
    """Barrier VJP with free-body rolling pairs and spin rows, sticking and at their bounds."""
    rng = np.random.default_rng(9)
    problem, lam = _angular_problem(device, rng)
    lam_bar = rng.normal(size=problem.rhs.shape).astype(np.float32)
    energy = 1.0e-3
    base = problem.solve(problem.rhs, problem.C, problem.phi, lam_bar, energy=energy, lam=lam)
    np.testing.assert_array_equal(base["handled"], 1)
    test.assertTrue(np.all(base["residual"] < 1.0e-6), base["residual"])
    wide = problem.solve(problem.rhs, problem.C, problem.phi, lam_bar, energy=energy, lam=lam, lanes=128)
    for key in ("impulse", "rhs_bar", "C_bar"):
        np.testing.assert_allclose(wide[key], base[key], rtol=1.0e-5, atol=1.0e-7)
    p = base["impulse"].astype(np.float64)
    # At the bounds: the rolling pair on its disk, the spin row on its box, both loaded by the barrier normal.
    test.assertAlmostEqual(float(np.hypot(p[1, 3], p[1, 4])), 0.02 * float(p[1, 0]), delta=1.0e-6)
    test.assertAlmostEqual(float(p[1, 5]), 0.01 * float(p[1, 0]), delta=1.0e-6)
    for trial in range(3):
        drhs = rng.normal(size=problem.rhs.shape) * 1.0e-3
        dC = rng.normal(size=problem.C.shape) * 1.0e-3
        for name, delta_rhs, delta_C, predicted in (
            ("rhs", drhs, 0.0 * dC, (base["rhs_bar"] * drhs).sum(1)),
            ("C", 0.0 * drhs, dC, (base["C_bar"] * dC).sum((1, 2))),
        ):
            plus, minus = (
                problem.solve(
                    problem.rhs + sign * delta_rhs,
                    problem.C + sign * delta_C,
                    problem.phi,
                    lam_bar,
                    energy=energy,
                    lam=lam,
                )["impulse"]
                for sign in (1.0, -1.0)
            )
            fd = ((plus - minus) * lam_bar).sum(1) / 2.0
            with test.subTest(trial=trial, input=name):
                np.testing.assert_allclose(predicted, fd, rtol=5.0e-3, atol=1.0e-3 * np.abs(fd).max())


_ANGULAR_CASES = (("sphere", 0.001, 0.0), ("sphere", 0.001, 0.01), ("sphere", 0.02, 0.01), ("box", 0.001, 0.01))


def test_implicit_free_rigid_angular_matches_converged_unrolled(test, device):
    """Free-body rolling pairs and spin rows (production rolling 0.001): implicit against converged unrolled sweeps."""
    for shape, rolling, torsional in _ANGULAR_CASES:
        model = _build_free_shape(device, shape)
        options = {
            "friction_anchor_beta": 0.0,
            "free_rigid_rolling_friction": rolling,
            "free_rigid_torsional_friction": torsional,
        }
        inputs = _rolling_inputs(shape)
        _, unrolled, _ = _contact_gradients(model, inputs, 3, iterations=128, adjoint="unrolled", options=options)
        _, implicit, plan = _contact_gradients(model, inputs, 3, iterations=128, adjoint="implicit", options=options)
        with test.subTest(shape=shape, rolling=rolling, torsional=torsional):
            test.assertEqual(plan.implicit_status.numpy().tolist(), [0, 0])
            test.assertTrue(all(np.all(np.isfinite(v)) for v in implicit.values()))
            _assert_gradients_close(test, implicit, unrolled, 2.0e-2)


def test_free_rigid_angular_gradients_match_finite_differences(test, device):
    """Implicit and barrier gradients with rolling and spin rows against central differences of the forward."""
    rng = np.random.default_rng(5)
    for shape, rolling, torsional in _ANGULAR_CASES:
        model = _build_free_shape(device, shape)
        options = {
            "friction_anchor_beta": 0.0,
            "free_rigid_rolling_friction": rolling,
            "free_rigid_torsional_friction": torsional,
        }
        inputs = _rolling_inputs(shape)
        direction = rng.normal(size=6).astype(np.float32)
        direction /= np.linalg.norm(direction)
        for adjoint in ("implicit", "barrier"):
            _, gradients, plan = _contact_gradients(model, inputs, 3, iterations=128, adjoint=adjoint, options=options)
            fd = {}
            for eps in (1.0e-3,):
                plus, _, _ = _contact_gradients(
                    model,
                    inputs,
                    3,
                    iterations=128,
                    adjoint=adjoint,
                    options=options,
                    perturb=("joint_qd", eps * direction),
                )
                minus, _, _ = _contact_gradients(
                    model,
                    inputs,
                    3,
                    iterations=128,
                    adjoint=adjoint,
                    options=options,
                    perturb=("joint_qd", -eps * direction),
                )
                fd = (plus - minus) / (2.0 * eps)
            predicted = float(gradients["joint_qd"] @ direction)
            _report(
                f"{device} free {shape} rolling {rolling} torsional {torsional} {adjoint}: "
                f"directional {predicted:.6g} vs FD {fd:.6g}"
            )
            with test.subTest(shape=shape, rolling=rolling, torsional=torsional, adjoint=adjoint):
                test.assertTrue(np.all(np.isfinite(gradients["joint_qd"])))
                test.assertEqual(int(plan.implicit_status.numpy()[0]), 0)
                if adjoint == "implicit":
                    test.assertAlmostEqual(predicted, fd, delta=3.0e-3 * max(1.0, abs(fd)))
                else:
                    test.assertEqual(int(plan.barrier_status.numpy()[2]), 0)
                    test.assertAlmostEqual(predicted, fd, delta=5.0e-2 * max(1.0, abs(fd)))


class TestDifferentiableParity(unittest.TestCase):
    pass


for _device in get_test_devices():
    for _test in (
        test_adjoints_accept_regularization_and_torsion,
        test_implicit_regularized_matches_converged_unrolled,
        test_barrier_laws_match_finite_differences,
        test_barrier_free_rigid_angular_rows_match_finite_differences,
        test_band_near_miss_gradient_matches_finite_differences,
        test_band_rows_respect_their_budget,
        test_recorded_step_clears_band_counts,
        test_band_options,
        test_band_forward_matches_production_gap,
        test_parity_gripper_gradients_match_finite_differences,
    ):
        add_function_test(TestDifferentiableParity, _test.__name__, _test, devices=[_device])
    if _device.is_cuda:
        # Contact torsion and free-body rolling and spin rows run on CUDA only.
        for _test in (
            test_implicit_torsion_matches_converged_unrolled,
            test_implicit_free_rigid_angular_matches_converged_unrolled,
            test_free_rigid_angular_gradients_match_finite_differences,
        ):
            add_function_test(TestDifferentiableParity, _test.__name__, _test, devices=[_device])


if __name__ == "__main__":
    unittest.main()
