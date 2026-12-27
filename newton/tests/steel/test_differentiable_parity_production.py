# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Steps 2/4 with the production forward: bitwise default-step forward with rolling, torsion and the band."""

import unittest

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverSteel, steel
from newton.tests.steel.test_differentiable import _build_free_shape, _production_pipeline, _rolling_inputs
from newton.tests.steel.test_differentiable_parity import (
    _BAND,
    _BAND_GAP,
    _GATE,
    _PARITY_PROFILE,
    _PRODUCTION_GAP,
    _parity_gripper,
    _set_targets,
)
from newton.tests.unittest_utils import add_function_test, get_test_devices

# The production forward runs the default step, momentum included.
_PROFILE = {key: value for key, value in _PARITY_PROFILE.items() if key != "nesterov_momentum"}
_PROFILE["free_rigid_rolling_friction"] = 0.001


def test_production_free_rigid_angular_forward_is_default(test, device):
    """Rolling 0.001 and spin rows: implicit and barrier with forward="production" match the default bitwise."""
    for shape, torsional in (("sphere", 0.0), ("sphere", 0.01), ("box", 0.01)):
        options = {"friction_anchor_beta": 0.0, "free_rigid_rolling_friction": 0.001}
        options["free_rigid_torsional_friction"] = torsional
        inputs = _rolling_inputs(shape)
        trajectories = {}
        for adjoint in (None, "implicit", "barrier"):
            model = _build_free_shape(device, shape, requires_grad=adjoint is not None)
            kwargs = {}
            if adjoint is not None:
                # Velocity gradients only: check no model-array gradients; the barrier gives no friction-coefficient
                # gradient, so it says so instead of warning.
                kwargs["differentiable_options"] = steel.DifferentiableOptions(
                    pgs_adjoint=adjoint,
                    forward="production",
                    world_diagnostics=True,
                    checked_parameters=(),
                    friction_gradients=False if adjoint == "barrier" else None,
                )
            solver = SolverSteel(model, differentiable=adjoint is not None, **options, **kwargs)
            pipeline = newton.CollisionPipeline(model, rigid_contact_max=64)
            states = [model.state(requires_grad=adjoint is not None) for _ in range(21)]
            states[0].joint_q.assign(inputs["joint_q"])
            states[0].joint_qd.assign(inputs["joint_qd"])
            newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
            tape = wp.Tape()
            for k in range(20):
                contacts = pipeline.contacts()
                pipeline.collide(states[k], contacts)
                with tape:
                    solver.step(states[k], states[k + 1], None, contacts, 1.0 / 240.0)
            if adjoint is not None:
                tape.backward(grads={states[-1].joint_qd: wp.ones(6, dtype=float, device=device)})
                test.assertTrue(np.all(np.isfinite(states[0].joint_qd.grad.numpy())))
                flags = solver.differentiable_diagnostics(states[-1]).flags.numpy()
                test.assertEqual(int(flags[0]) & steel.DifferentiableDiagnostics.FORWARD_UNCONVERGED, 0)
            trajectories[adjoint] = [np.concatenate((s.joint_q.numpy(), s.joint_qd.numpy())) for s in states]
        for adjoint in ("implicit", "barrier"):
            for k, (a, b) in enumerate(zip(trajectories[None], trajectories[adjoint], strict=True)):
                with test.subTest(shape=shape, torsional=torsional, adjoint=adjoint, step=k):
                    np.testing.assert_array_equal(a, b)


def test_production_band_forward_is_default(test, device):
    """Gripper with production rolling, regularization, torsion and the band: the forward is the default step at the
    production gap, bitwise, along its squeeze-and-lift trajectory, with finite gradients."""
    worlds = 2
    lift = np.zeros(worlds, np.float32)
    close = np.array([0.03, 0.025], np.float32)
    reference_model = _parity_gripper(device, _PRODUCTION_GAP, worlds=worlds, requires_grad=False)
    band_model = _parity_gripper(device, _BAND_GAP, worlds=worlds)
    reference = SolverSteel(reference_model, **_PROFILE)
    banded = SolverSteel(
        band_model,
        differentiable=True,
        contact_gap_gate=_GATE,
        # Velocity gradients only, and the barrier gives no friction-coefficient gradient: say so instead of warning.
        differentiable_options=steel.DifferentiableOptions(
            pgs_adjoint="barrier",
            forward="production",
            backward_contact_band=_BAND,
            world_diagnostics=True,
            checked_parameters=(),
            friction_gradients=False,
        ),
        **_PROFILE,
    )
    pipelines = [_production_pipeline(m) for m in (reference_model, band_model)]
    controls = [m.control() for m in (reference_model, band_model)]
    states = [reference_model.state() for _ in range(121)]
    newton.eval_fk(reference_model, states[0].joint_q, states[0].joint_qd, states[0])
    band_rows = 0
    for k in range(120):
        for control in controls:
            _set_targets(control, worlds, lift if k < 40 else lift + 0.1, close)
        contacts = pipelines[0].contacts()
        pipelines[0].collide(states[k], contacts)
        reference.step(states[k], states[k + 1], controls[0], contacts, 1.0 / 240.0)
        state = band_model.state(requires_grad=True)
        state.joint_q.assign(states[k].joint_q)
        state.joint_qd.assign(states[k].joint_qd)
        newton.eval_fk(band_model, state.joint_q, state.joint_qd, state)
        band_contacts = pipelines[1].contacts()
        pipelines[1].collide(state, band_contacts)
        output = band_model.state(requires_grad=True)
        tape = wp.Tape()
        with tape:
            banded.step(state, output, controls[1], band_contacts, 1.0 / 240.0)
        tape.backward(grads={output.joint_qd: wp.ones(band_model.joint_dof_count, dtype=float, device=device)})
        test.assertTrue(np.all(np.isfinite(state.joint_qd.grad.numpy())))
        diagnostics = banded.differentiable_diagnostics(output)
        band_rows += int(diagnostics.band_rows.numpy().sum())
        with test.subTest(step=k):
            # The linearization reproduces the default step from the gathered impulses, torsion spin rows included.
            test.assertLess(float(diagnostics.forward_mismatch.numpy().max()), 1.0e-3)
            layout = diagnostics.flags.numpy() & steel.DifferentiableDiagnostics.FORWARD_LAYOUT
            test.assertFalse(np.any(layout))
            np.testing.assert_array_equal(output.joint_qd.numpy(), states[k + 1].joint_qd.numpy())
            np.testing.assert_array_equal(output.joint_q.numpy(), states[k + 1].joint_q.numpy())
    test.assertGreater(band_rows, 0)
    test.assertGreater(float(states[-1].body_q.numpy()[0][2]), 0.09)


class TestDifferentiableParityProduction(unittest.TestCase):
    pass


for _device in get_test_devices():
    if _device.is_cuda:
        for _test in (test_production_free_rigid_angular_forward_is_default, test_production_band_forward_is_default):
            add_function_test(TestDifferentiableParityProduction, _test.__name__, _test, devices=[_device])


if __name__ == "__main__":
    unittest.main()
