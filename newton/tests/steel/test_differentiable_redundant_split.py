# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Impulse split of redundant contacts with point friction (``DifferentiableOptions.redundant_split``).

A box that slides and spins on a plane with point friction has four coplanar corner contacts. Their normal loads are
redundant, and each corner's friction bound follows its load, so the split the solve picks moves the box. The
implicit adjoint's minimum-norm split derivative is not the forward's; ``redundant_split="sweep"`` adds the
condition the serial sweeps keep and gives the derivative of the forward's split, for the implicit and the barrier
adjoints.
"""

import unittest
import warnings

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverSteel, steel
from newton.tests.unittest_utils import add_function_test, get_test_devices

_DT = 1.0 / 120.0
_STEPS = 6


def _build_boxes(device, yaws, mu=0.5, requires_grad=True):
    """One free box per world, yawed by ``yaws[w]``, resting on a shared plane: four corner contacts each."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = newton.ModelBuilder.ShapeConfig(mu=mu, restitution=0.0, density=1000.0)
    for yaw in yaws:
        world = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        rotation = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(yaw))
        body = world.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0495), rotation))
        world.add_shape_box(body, hx=0.08, hy=0.05, hz=0.05, cfg=cfg)
        joint = world.add_joint_free(parent=-1, child=body)
        world.add_articulation([joint])
        builder.add_world(world)
    builder.add_ground_plane(cfg=cfg)
    return builder.finalize(device=device, requires_grad=requires_grad)


# Per world: a slide with spin, and a second one at another yaw.
_YAWS = (0.0, 0.6)
_QD0 = np.array([0.4, 0.15, 0.0, 0.0, 0.0, 2.0, 0.3, -0.4, 0.0, 0.0, 0.0, -1.5], np.float32)
_FORCE = np.array([3.0, 1.0, 0.0, 0.0, 0.0, 0.05, 1.0, -2.0, 0.0, 0.0, 0.0, 0.02], np.float32)
_STILL = np.zeros(12, np.float32)
_RNG = np.random.default_rng(1)
_WQ = _RNG.normal(size=14).astype(np.float32)
_WQD = (0.3 * _RNG.normal(size=12)).astype(np.float32)


def _rollout(device, options, qd0, force, *, tape=False, solver_options=None, mu=None):
    """Run ``_STEPS`` steps; return the linear loss and, with ``tape``, the adjoints and the step flags."""
    model = _build_boxes(device, _YAWS)
    if mu is not None:
        model.shape_material_mu.assign(np.asarray(mu, np.float32))
    kwargs = {
        "iterations": 64,
        "nesterov_momentum": False,
        "velocity_limit_mode": "stateless",
        "friction_anchor_beta": 0.0,
        "enable_restitution": False,
    }
    kwargs.update(solver_options or {})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        solver = SolverSteel(
            model, differentiable=True, differentiable_options=steel.DifferentiableOptions(**options), **kwargs
        )
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=32)
    states = [model.state(requires_grad=True) for _ in range(_STEPS + 1)]
    states[0].joint_qd.assign(qd0)
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    control = model.control()
    control.joint_f.assign(force)
    recorder = wp.Tape()
    for k in range(_STEPS):
        contacts = pipeline.contacts()
        pipeline.collide(states[k], contacts)
        if tape:
            with recorder:
                solver.step(states[k], states[k + 1], control, contacts, _DT)
        else:
            solver.step(states[k], states[k + 1], control, contacts, _DT)
    final = states[-1]
    loss = float(final.joint_q.numpy() @ _WQ + final.joint_qd.numpy() @ _WQD)
    if not tape:
        return loss
    recorder.backward(
        grads={final.joint_q: wp.array(_WQ, device=device), final.joint_qd: wp.array(_WQD, device=device)}
    )
    out = {
        "loss": loss,
        "qd": states[0].joint_qd.grad.numpy().copy(),
        "f": control.joint_f.grad.numpy().copy(),
        "mu": model.shape_material_mu.grad.numpy().copy(),
    }
    if options.get("world_diagnostics"):
        out["flags"] = np.stack([solver.differentiable_diagnostics(states[k + 1]).flags.numpy() for k in range(_STEPS)])
    return out


def _fd(device, options, qd0, force, which, eps):
    base = qd0 if which == "qd" else force
    gradient = np.zeros(base.size)
    for i in range(base.size):
        values = []
        for sign in (1.0, -1.0):
            shifted = base.copy()
            shifted[i] += sign * eps
            args = (shifted, force) if which == "qd" else (qd0, shifted)
            values.append(_rollout(device, options, *args))
        gradient[i] = (values[0] - values[1]) / (2.0 * eps)
    return gradient


def _rel(a, b):
    return float(np.linalg.norm(np.asarray(a, np.float64) - b) / np.linalg.norm(b))


_IMPLICIT = {"pgs_adjoint": "implicit", "implicit_regularization": 1.0e-6}
_SWEEP = {**_IMPLICIT, "redundant_split": "sweep"}


def test_sweep_split_matches_finite_difference(test, device):
    """Sliding, spinning boxes with point friction: the sweep split's gradients match central differences of the
    forward and the unrolled adjoint; the minimum-norm split's do not."""
    sweep = _rollout(device, _SWEEP, _QD0, _FORCE, tape=True)
    min_norm = _rollout(device, _IMPLICIT, _QD0, _FORCE, tape=True)
    unrolled = _rollout(device, {"pgs_adjoint": "unrolled"}, _QD0, _FORCE, tape=True)
    test.assertEqual(sweep["loss"], min_norm["loss"])
    for which, eps in (("qd", 1.0e-3), ("f", 1.0e-2)):
        fd = _fd(device, _IMPLICIT, _QD0, _FORCE, which, eps)
        with test.subTest(which=which):
            test.assertLess(_rel(sweep[which], fd), 3.0e-3)
            test.assertLess(_rel(sweep[which], unrolled[which]), 1.0e-4)
            # The minimum-norm split is off by percents (the defect this option fixes).
            test.assertGreater(_rel(min_norm[which], fd), 1.0e-2)


def test_sweep_split_friction_coefficient_gradient(test, device):
    """The sweep split's friction-coefficient gradient matches central differences (shared plane material)."""
    options = {**_SWEEP, "friction_gradients": True}
    mu0 = _build_boxes(device, _YAWS).shape_material_mu.numpy().astype(np.float64)
    result = _rollout(device, options, _QD0, _FORCE, tape=True)
    eps = 1.0e-3
    fd = np.zeros(mu0.size)
    for shape in range(mu0.size):
        values = []
        for sign in (1.0, -1.0):
            mu = mu0.copy()
            mu[shape] += sign * eps
            values.append(_rollout(device, options, _QD0, _FORCE, mu=mu))
        fd[shape] = (values[0] - values[1]) / (2.0 * eps)
    test.assertLess(_rel(result["mu"], fd), 3.0e-3)


def test_sweep_split_flags(test, device):
    """With world diagnostics, worlds that take the sweep split are flagged SWEEP_SPLIT; under the minimum-norm
    split the same worlds are flagged REDUNDANT_SPLIT; resting boxes (no sliding pair) are flagged neither."""
    diagnostics = steel.DifferentiableDiagnostics
    sweep = _rollout(device, {**_SWEEP, "world_diagnostics": True}, _QD0, _FORCE, tape=True)["flags"]
    min_norm = _rollout(device, {**_IMPLICIT, "world_diagnostics": True}, _QD0, _FORCE, tape=True)["flags"]
    test.assertTrue(np.all(sweep & diagnostics.SWEEP_SPLIT))
    test.assertFalse(np.any(sweep & diagnostics.REDUNDANT_SPLIT))
    test.assertTrue(np.all(min_norm & diagnostics.REDUNDANT_SPLIT))
    test.assertFalse(np.any(min_norm & diagnostics.SWEEP_SPLIT))
    still = _rollout(device, {**_SWEEP, "world_diagnostics": True}, _STILL, 0.0 * _FORCE, tape=True)["flags"]
    test.assertFalse(np.any(still & (diagnostics.SWEEP_SPLIT | diagnostics.REDUNDANT_SPLIT)))


def test_sweep_split_leaves_other_worlds_unchanged(test, device):
    """Without a sliding pair the split does not move the bodies, and the sweep option changes no bit."""
    push = np.array([0.5, 0.2, 0.0, 0.0, 0.0, 0.0, -0.3, 0.1, 0.0, 0.0, 0.0, 0.0], np.float32)
    for options in (_IMPLICIT, {"pgs_adjoint": "implicit"}):
        sweep = _rollout(device, {**options, "redundant_split": "sweep"}, _STILL, push, tape=True)
        min_norm = _rollout(device, options, _STILL, push, tape=True)
        for key in ("qd", "f"):
            np.testing.assert_array_equal(sweep[key], min_norm[key])


_BARRIER = {"pgs_adjoint": "barrier", "barrier_energy": 1.0e-9, "parameter_check": "off"}
_BARRIER_SWEEP = {**_BARRIER, "redundant_split": "sweep"}


def test_barrier_sweep_split_matches_unrolled(test, device):
    """The barrier adjoint at a small energy: with the sweep split its gradients match the unrolled adjoint and
    central differences of the forward; with its own split they are off by percents."""
    sweep = _rollout(device, _BARRIER_SWEEP, _QD0, _FORCE, tape=True)
    barrier = _rollout(device, _BARRIER, _QD0, _FORCE, tape=True)
    unrolled = _rollout(device, {"pgs_adjoint": "unrolled"}, _QD0, _FORCE, tape=True)
    test.assertEqual(sweep["loss"], barrier["loss"])
    for which, eps in (("qd", 1.0e-3), ("f", 1.0e-2)):
        fd = _fd(device, _IMPLICIT, _QD0, _FORCE, which, eps)
        with test.subTest(which=which):
            test.assertLess(_rel(sweep[which], fd), 3.0e-3)
            test.assertLess(_rel(sweep[which], unrolled[which]), 1.0e-3)
            # The barrier's own split (the defect this fixes) is off by percents.
            test.assertGreater(_rel(barrier[which], fd), 1.0e-2)


def test_barrier_sweep_split_flags_and_unchanged_worlds(test, device):
    """Barrier worlds that take the sweep split are flagged SWEEP_SPLIT; without a sliding pair the option changes
    no bit of the barrier gradient."""
    diagnostics = steel.DifferentiableDiagnostics
    flags = _rollout(device, {**_BARRIER_SWEEP, "world_diagnostics": True}, _QD0, _FORCE, tape=True)["flags"]
    test.assertTrue(np.all(flags & diagnostics.SWEEP_SPLIT))
    test.assertFalse(np.any(flags & diagnostics.REDUNDANT_SPLIT))
    push = np.array([0.5, 0.2, 0.0, 0.0, 0.0, 0.0, -0.3, 0.1, 0.0, 0.0, 0.0, 0.0], np.float32)
    # Bitwise: the default (not RUN_TO_RUN) solver's CUDA atomics change the last bits from run to run.
    deterministic = {"deterministic": wp.DeterministicMode.RUN_TO_RUN}
    for options in (_BARRIER, {"pgs_adjoint": "barrier", "parameter_check": "off"}):
        sweep = _rollout(
            device, {**options, "redundant_split": "sweep"}, _STILL, push, tape=True, solver_options=deterministic
        )
        own = _rollout(device, options, _STILL, push, tape=True, solver_options=deterministic)
        for key in ("qd", "f"):
            np.testing.assert_array_equal(sweep[key], own[key])


def test_redundant_split_rejects_other_adjoints(test, device):
    steel.DifferentiableOptions(pgs_adjoint="barrier", redundant_split="sweep")
    with test.assertRaises(ValueError):
        steel.DifferentiableOptions(pgs_adjoint="truncated", redundant_split="sweep")
    with test.assertRaises(ValueError):
        steel.DifferentiableOptions(pgs_adjoint="unrolled", redundant_split="sweep")
    with test.assertRaises(ValueError):
        steel.DifferentiableOptions(redundant_split="pseudo_inverse")


class TestSteelDifferentiableRedundantSplit(unittest.TestCase):
    pass


for _device in get_test_devices():
    for _test in (
        test_sweep_split_matches_finite_difference,
        test_sweep_split_friction_coefficient_gradient,
        test_sweep_split_flags,
        test_sweep_split_leaves_other_worlds_unchanged,
        test_barrier_sweep_split_matches_unrolled,
        test_barrier_sweep_split_flags_and_unchanged_worlds,
        test_redundant_split_rejects_other_adjoints,
    ):
        add_function_test(TestSteelDifferentiableRedundantSplit, _test.__name__, _test, devices=[_device])


if __name__ == "__main__":
    unittest.main()
