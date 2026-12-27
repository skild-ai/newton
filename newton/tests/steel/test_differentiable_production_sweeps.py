# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""``pgs_adjoint="unrolled"`` on the production forward: the adjoint of the sweeps the default step executed.

At low iteration counts the solve stops short of its fixed point, so the implicit adjoint (the derivative at the
fixed point) differs from differences of the executed forward, by sign with the contact warm start. The unrolled
adjoint replays the default step's sweeps from its starting impulses and, with the warm start, carries the
derivative of each step's seed back to the previous step's final impulses.
"""

import unittest
import warnings

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverSteel, steel
from newton.tests.steel.test_differentiable import (
    _CONTACT_OPTIONS,
    _DT,
    _arm_on_box_inputs,
    _build_arm_on_box_stack,
    _build_box_chain_on_plane,
    _build_slider_on_plane,
    _contact_inputs,
)
from newton.tests.unittest_utils import add_function_test, get_test_devices

_ARM_OPTIONS = {"friction_anchor_beta": 0.0, "enable_restitution": False, "articulation_constraint_max": 64}
_FRICTION_OPTIONS = {**_CONTACT_OPTIONS, "contact_friction_gap_max": None}
_STEPS = 3
_EPS = 1.0e-3
# Central differences of these float32 rollouts move by up to 0.8% of the gradient norm between eps=1e-3 and
# eps=3e-4; the bound is about three times that.
_TOLERANCE = 0.02


def _slider_inputs(model):
    return {
        "joint_q": np.zeros(3, np.float32),
        "joint_qd": np.array([0.02, -0.01, 0.0], np.float32),
        "joint_f": np.array([60.0, 24.0, 0.0], np.float32),
    }


def _make_solver(model, options, dopts=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        if dopts is None:
            return SolverSteel(model, **options)
        return SolverSteel(model, differentiable=True, differentiable_options=dopts, **options)


def _rollout(model, solver, inputs, steps, tape=None):
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64, contact_matching="latest")
    contacts = pipeline.contacts()
    states = [model.state(requires_grad=model.requires_grad) for _ in range(steps + 1)]
    states[0].joint_q.assign(inputs["joint_q"])
    states[0].joint_qd.assign(inputs["joint_qd"])
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    control = model.control()
    control.joint_f.assign(inputs["joint_f"])
    for k in range(steps):
        pipeline.collide(states[k], contacts)
        if tape is not None:
            with tape:
                solver.step(states[k], states[k + 1], control, contacts, _DT)
        else:
            solver.step(states[k], states[k + 1], control, contacts, _DT)
    return states, control


def _fd_errors(device, build, make_inputs, options, dopts):
    """Return, per input, ``||adjoint . d - FD||`` over two random unit directions divided by ``||FD||``, and the
    taped rollout's final joint coordinates."""
    model = build(device)
    inputs = make_inputs(model)
    rng = np.random.default_rng(4)
    weights = (
        rng.normal(size=model.joint_coord_count).astype(np.float32),
        rng.normal(size=model.joint_dof_count).astype(np.float32),
    )
    tape = wp.Tape()
    states, control = _rollout(model, _make_solver(model, options, dopts), inputs, _STEPS, tape=tape)
    tape.backward(
        grads={
            states[-1].joint_q: wp.array(weights[0], dtype=float, device=device),
            states[-1].joint_qd: wp.array(weights[1], dtype=float, device=device),
        }
    )
    grads = {
        "joint_qd": states[0].joint_qd.grad.numpy().astype(np.float64),
        "joint_f": control.joint_f.grad.numpy().astype(np.float64),
    }
    final = (states[-1].joint_q.numpy().copy(), states[-1].joint_qd.numpy().copy())
    reference = build(device, requires_grad=False)

    def loss(perturbed):
        out = _rollout(reference, _make_solver(reference, options), perturbed, _STEPS)[0][-1]
        return float(weights[0] @ out.joint_q.numpy() + weights[1] @ out.joint_qd.numpy())

    errors = {}
    for key, grad in grads.items():
        ad, fd = [], []
        for _ in range(2):
            d = rng.normal(size=grad.shape[0])
            d /= np.linalg.norm(d)
            plus = loss(dict(inputs, **{key: (inputs[key] + _EPS * d).astype(np.float32)}))
            minus = loss(dict(inputs, **{key: (inputs[key] - _EPS * d).astype(np.float32)}))
            fd.append((plus - minus) / (2.0 * _EPS))
            ad.append(float(grad @ d))
        errors[key] = (float(np.linalg.norm(np.subtract(ad, fd)) / np.linalg.norm(fd)), ad, fd)
    return errors, final


def _default_final(device, build, make_inputs, options):
    model = build(device, requires_grad=False)
    states, _ = _rollout(model, _make_solver(model, options), make_inputs(model), _STEPS)
    return states[-1].joint_q.numpy(), states[-1].joint_qd.numpy()


def _check(test, device, build, make_inputs, base, iterations, warmstart):
    options = {**base, "nesterov_momentum": False, "iterations": iterations, "contact_warmstart": warmstart}
    dopts = steel.DifferentiableOptions(pgs_adjoint="unrolled", forward="production", world_diagnostics=True)
    errors, final = _fd_errors(device, build, make_inputs, options, dopts)
    for key, (error, ad, fd) in errors.items():
        with test.subTest(iterations=iterations, warmstart=warmstart, input=key):
            test.assertLess(error, _TOLERANCE, f"adjoint {ad} vs FD {fd}")
    # The forward is the default step's, bitwise.
    expected = _default_final(device, build, make_inputs, options)
    np.testing.assert_array_equal(final[0], expected[0])
    np.testing.assert_array_equal(final[1], expected[1])


def test_unrolled_production_arm_on_box_matches_finite_difference(test, device):
    """A two-link arm pressing two free boxes at 4, 8 and 16 iterations, with and without the warm start. At four
    iterations with the warm start, the implicit adjoint has the wrong sign on ``joint_qd``."""
    for iterations in (4, 8, 16):
        for warmstart in (False, True):
            _check(test, device, _build_arm_on_box_stack, _arm_on_box_inputs, _ARM_OPTIONS, iterations, warmstart)


def test_unrolled_production_slider_matches_finite_difference(test, device):
    """A sliding sphere on a prismatic chain, with one contact and its friction pair."""
    for iterations in (4, 8, 16):
        for warmstart in (False, True):
            _check(test, device, _build_slider_on_plane, _slider_inputs, _FRICTION_OPTIONS, iterations, warmstart)


def test_unrolled_production_support_sweeps_keep_articulated_carry(test, device):
    """With support sweeps the default step carries an articulated contact's impulses without the warm-start decay;
    so does the replayed carry. Every decay gives the same forward and so the same gradient. Decaying the replayed
    carry raised the ``joint_f`` error on this box chain from 1.1% at decay 1 to 26% at decay 0."""
    results = {}
    for decay in (1.0, 0.0):
        options = {
            **_CONTACT_OPTIONS,
            "nesterov_momentum": False,
            "iterations": 1,
            "contact_warmstart": True,
            "contact_warmstart_support_sweeps": 4,
            "contact_warmstart_decay": decay,
        }
        dopts = steel.DifferentiableOptions(pgs_adjoint="unrolled", forward="production", world_diagnostics=True)
        results[decay] = _fd_errors(device, _build_box_chain_on_plane, _contact_inputs, options, dopts)
    for decay, (errors, _final) in results.items():
        for key, (error, ad, fd) in errors.items():
            with test.subTest(decay=decay, input=key):
                test.assertLess(error, _TOLERANCE, f"adjoint {ad} vs FD {fd}")
    np.testing.assert_array_equal(results[0.0][1][0], results[1.0][1][0])
    np.testing.assert_array_equal(results[0.0][1][1], results[1.0][1][1])


def test_unrolled_production_refuses_other_iterates(test, device):
    """The replay is the step's plain serial sweep, so options that change the default step's iterates are refused."""
    model = _build_arm_on_box_stack(device)
    dopts = steel.DifferentiableOptions(pgs_adjoint="unrolled", forward="production")
    with test.assertRaisesRegex(ValueError, "update_mass_matrix_interval=1"):
        _make_solver(model, {**_ARM_OPTIONS, "update_mass_matrix_interval": 2}, dopts)
    with test.assertRaisesRegex(ValueError, "forward_residual_policy"):
        steel.DifferentiableOptions(
            pgs_adjoint="unrolled", forward="production", world_diagnostics=True, forward_residual_policy="zero"
        )


class TestSteelDifferentiableProductionSweeps(unittest.TestCase):
    pass


for _test in (
    test_unrolled_production_arm_on_box_matches_finite_difference,
    test_unrolled_production_slider_matches_finite_difference,
    test_unrolled_production_support_sweeps_keep_articulated_carry,
    test_unrolled_production_refuses_other_iterates,
):
    add_function_test(TestSteelDifferentiableProductionSweeps, _test.__name__, _test, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main()
