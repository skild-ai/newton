# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""CUDA graph capture of the production-forward differentiable step: a taped window and its backward."""

import unittest
import warnings

import numpy as np
import warp as wp

import newton
from newton._src.solvers.steel.kernels import PGS_CONSTRAINT_TYPE_TORSION
from newton.solvers import SolverSteel, steel
from newton.tests.steel.test_differentiable import _production_pipeline
from newton.tests.steel.test_differentiable_parity import (
    _PARITY_PROFILE,
    _PRODUCTION_GAP,
    _parity_gripper,
    _set_targets,
)
from newton.tests.unittest_utils import add_function_test, get_test_devices

_PROFILE = {key: value for key, value in _PARITY_PROFILE.items() if key != "nesterov_momentum"}
_WORLDS = 2
_STEPS = 6
_DT = 1.0 / 240.0


class _Window:
    """A squeezing gripper's taped window from a stored state, its backward, and the carried history."""

    def __init__(self, device, adjoint, anchor_beta=0.0):
        self.device = device
        self.model = model = _parity_gripper(device, _PRODUCTION_GAP, worlds=_WORLDS)
        with warnings.catch_warnings():
            # Patch friction under the profile's shared anchors warns about the combination.
            warnings.filterwarnings("ignore", message="Patch friction selects its own friction locations")
            self.solver = SolverSteel(
                model,
                differentiable=True,
                # State and target gradients only: check no model-array gradients; the barrier gives no
                # friction-coefficient gradient, so it says so instead of warning.
                differentiable_options=steel.DifferentiableOptions(
                    pgs_adjoint=adjoint,
                    forward="production",
                    world_diagnostics=True,
                    checked_parameters=(),
                    friction_gradients=False if adjoint == "barrier" else None,
                ),
                **{**_PROFILE, "friction_anchor_beta": anchor_beta},
            )
        self.pipeline = _production_pipeline(model)
        self.contacts = self.pipeline.contacts()
        self.states = [model.state(requires_grad=True) for _ in range(_STEPS + 1)]
        self.control = model.control(requires_grad=True)
        self.start = model.state()
        newton.eval_fk(model, self.start.joint_q, self.start.joint_qd, self.start)
        _set_targets(self.control, _WORLDS, np.zeros(_WORLDS, np.float32), np.array([0.03, 0.025], np.float32))
        # Squeeze into contact with the default step; the reached state starts every window.
        for _ in range(40):
            self.pipeline.collide(self.start, self.contacts)
            self.solver.step(self.start, self.states[1], self.control, self.contacts, _DT)
            for name in ("joint_q", "joint_qd", "body_q", "body_qd"):
                wp.copy(getattr(self.start, name), getattr(self.states[1], name))
        rng = np.random.default_rng(0)
        self.weights_q = wp.array(rng.normal(size=model.joint_coord_count).astype(np.float32), device=device)
        self.weights_qd = wp.array(rng.normal(size=model.joint_dof_count).astype(np.float32), device=device)
        self.contacts_start = {key: wp.clone(array) for key, array in self._contact_arrays()}
        self.steel_history = self.solver.step_history(self.pipeline)
        self.solver.save_step_history(self.steel_history)

    def _contact_arrays(self):
        return [
            (key, value)
            for key, value in sorted(vars(self.contacts).items())
            if isinstance(value, wp.array) and value.device == wp.get_device(self.device) and value.size
        ]

    def restore_history(self):
        """The window-start history: the contact buffer, and the step history of the solver and contact matching."""
        for key, array in self._contact_arrays():
            wp.copy(array, self.contacts_start[key])
        self.solver.restore_step_history(self.steel_history, contacts=self.contacts)

    def forward(self, tape):
        for name in ("joint_q", "joint_qd", "body_q", "body_qd"):
            wp.copy(getattr(self.states[0], name), getattr(self.start, name))
        for k in range(_STEPS):
            self.pipeline.collide(self.states[k], self.contacts)
            with tape:
                self.solver.step(self.states[k], self.states[k + 1], self.control, self.contacts, _DT)

    def backward(self, tape):
        tape.backward(grads={self.states[-1].joint_q: self.weights_q, self.states[-1].joint_qd: self.weights_qd})

    def results(self):
        out = {
            "joint_q": self.states[-1].joint_q.numpy().copy(),
            "joint_qd": self.states[-1].joint_qd.numpy().copy(),
            "grad_qd": self.states[0].joint_qd.grad.numpy().copy(),
            "grad_target": self.control.joint_target_q.grad.numpy().copy(),
        }
        return out

    def eager(self):
        self.restore_history()
        tape = wp.Tape()
        self.forward(tape)
        self.backward(tape)
        out = self.results()
        tape.zero()
        tape.reset()
        return out

    def spin_rows(self):
        total = 0
        for state in self.states[1:]:
            c = state._steel_differentiable_buffers.contacts
            counts = c.row_count.numpy()
            kinds = c.row_type.numpy()
            total += sum(int(np.sum(kinds[w, : counts[w]] == PGS_CONSTRAINT_TYPE_TORSION)) for w in range(_WORLDS))
        return total


def test_production_torsion_gather_matches_host_grouping(test, device):
    """The device gather of the default step's spin rows linearizes as the host grouping of the same contacts."""
    for adjoint in ("implicit", "barrier"):
        window = _Window(device, adjoint)
        device_result = window.eager()
        test.assertGreater(window.spin_rows(), 0)
        plan = window.solver._differentiable_step
        contacts = window.contacts
        plan._gather_torsion_rows = lambda b, c, plan=plan, contacts=contacts: plan._append_torsion_rows(b, c, contacts)
        host_result = window.eager()
        with test.subTest(adjoint=adjoint):
            for key in ("joint_q", "joint_qd"):
                np.testing.assert_array_equal(device_result[key], host_result[key])
            for key in ("grad_qd", "grad_target"):
                scale = max(float(np.abs(host_result[key]).max()), 1.0e-6)
                np.testing.assert_allclose(device_result[key], host_result[key], rtol=0.0, atol=1.0e-4 * scale)


def test_captured_window_matches_eager(test, device):
    """A captured taped window with torsion, with and without friction patches, and its backward replay bitwise as
    the eager window, repeatedly, from the same window-start history."""
    for adjoint, anchor_beta in (("implicit", 0.0), ("barrier", 0.0), ("implicit", 0.2), ("barrier", 0.2)):
        window = _Window(device, adjoint, anchor_beta)
        reference = window.eager()
        window.eager()
        tape = wp.Tape()
        window.restore_history()
        with wp.ScopedCapture(device=device) as forward_capture:
            window.forward(tape)
        with wp.ScopedCapture(device=device) as backward_capture:
            window.backward(tape)
        for trial in range(3):
            window.restore_history()
            wp.capture_launch(forward_capture.graph)
            wp.capture_launch(backward_capture.graph)
            got = window.results()
            tape.zero()
            with test.subTest(adjoint=adjoint, anchor_beta=anchor_beta, trial=trial):
                for key, value in reference.items():
                    np.testing.assert_array_equal(got[key], value)
        test.assertGreater(window.spin_rows(), 0)


def test_captured_restore_rejects_patch_chain(test, device):
    """Refuse to capture a restore that breaks the host's patch history chain, which a graph replay cannot repeat."""
    window = _Window(device, "implicit", anchor_beta=0.2)
    with test.assertRaisesRegex(RuntimeError, "differentiable"), wp.ScopedCapture(device=device):
        window.solver.restore_step_history(window.steel_history)
    window.eager()


class TestSteelDifferentiableGraph(unittest.TestCase):
    pass


for _device in get_test_devices():
    if _device.is_cuda:
        # Device torsion grouping and graph capture run on CUDA only.
        for _test in (
            test_production_torsion_gather_matches_host_grouping,
            test_captured_window_matches_eager,
            test_captured_restore_rejects_patch_chain,
        ):
            add_function_test(TestSteelDifferentiableGraph, _test.__name__, _test, devices=[_device])


if __name__ == "__main__":
    unittest.main()
