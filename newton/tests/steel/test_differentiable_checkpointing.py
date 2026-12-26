# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""A checkpointed rollout recomputes segments in its backward and gives the full tape's gradients."""

import gc
import unittest
import warnings

import numpy as np
import warp as wp

import newton
from newton._src.solvers.steel.differentiable import _StepBuffers
from newton.solvers import SolverSteel, steel
from newton.tests.steel.test_differentiable import _CONTACT_OPTIONS, _build_box_chain_on_plane
from newton.tests.steel.test_differentiable_implicit import _PATCH_DT, _PATCH_OPTIONS, _build_patch_boxes
from newton.tests.unittest_utils import add_function_test, get_test_devices

_STEPS = 17
_WORLDS = 3


def _production(adjoint="implicit"):
    return steel.DifferentiableOptions(pgs_adjoint=adjoint, forward="production", world_diagnostics=False)


# name: (builder, solver options, differentiable options). Each case carries a different cross-step chain:
# none, the friction-anchor history (production and mirrored forward), and the warm-start seed of the unrolled
# adjoint.
_CASES = {
    "plain": (
        _build_box_chain_on_plane,
        {**_CONTACT_OPTIONS, "iterations": 16, "nesterov_momentum": False},
        _production,
    ),
    "anchors": (
        lambda device: _build_patch_boxes(device, _WORLDS),
        {**_PATCH_OPTIONS, "iterations": 16, "nesterov_momentum": False},
        _production,
    ),
    "anchors_warmstart": (
        lambda device: _build_patch_boxes(device, _WORLDS),
        {**_PATCH_OPTIONS, "iterations": 16, "nesterov_momentum": False, "contact_warmstart": True},
        _production,
    ),
    "warmstart_unrolled": (
        lambda device: _build_patch_boxes(device, _WORLDS),
        {
            **_PATCH_OPTIONS,
            "friction_anchor_beta": 0.0,
            "iterations": 8,
            "nesterov_momentum": False,
            "contact_warmstart": True,
        },
        lambda: _production("unrolled"),
    ),
    "anchors_mirrored": (
        lambda device: _build_patch_boxes(device, _WORLDS),
        {**_PATCH_OPTIONS, "iterations": 8, "nesterov_momentum": False, "velocity_limit_mode": "stateless"},
        lambda: steel.DifferentiableOptions(pgs_adjoint="unrolled", forward="mirrored"),
    ),
    # The mirrored warm start seeds each step's sweeps from the previous step's final iterate, on the tape.
    "warmstart_mirrored": (
        lambda device: _build_patch_boxes(device, _WORLDS),
        {
            **_PATCH_OPTIONS,
            "friction_anchor_beta": 0.0,
            "iterations": 8,
            "nesterov_momentum": False,
            "velocity_limit_mode": "stateless",
            "contact_warmstart": True,
        },
        lambda: steel.DifferentiableOptions(pgs_adjoint="unrolled", forward="mirrored"),
    ),
}


@wp.kernel
def _weighted_body_positions(
    body_q: wp.array[wp.transform], weights: wp.array[wp.vec3], step: int, terms: wp.array[float]
):
    i = wp.tid()
    wp.atomic_add(terms, step, wp.dot(weights[i], wp.transform_get_translation(body_q[i])))


class _Problem:
    """One scene: per-step controls, a per-step loss term on the body positions and weights on the final state."""

    def __init__(self, device, case):
        build, options, differentiable_options = _CASES[case]
        self.model = build(device)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            # Bitwise equality needs a run-to-run deterministic backward: on CUDA the unrolled adjoint's atomic sums
            # otherwise differ by about 1e-7 relative from run to run, even between two full tapes.
            self.solver = SolverSteel(
                self.model,
                differentiable=True,
                differentiable_options=differentiable_options(),
                deterministic=wp.DeterministicMode.RUN_TO_RUN,
                **options,
            )
        model = self.model
        worlds = max(model.world_count, 1)
        self.pipeline = newton.CollisionPipeline(
            model,
            rigid_contact_max=64 * worlds,
            contact_matching="latest",
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
        )
        self.contacts = self.pipeline.contacts()
        rng = np.random.default_rng(0)
        self.state_0 = model.state(requires_grad=True)
        self.state_0.joint_qd.assign((0.05 * rng.normal(size=model.joint_dof_count)).astype(np.float32))
        newton.eval_fk(model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)
        self.controls = []
        for k in range(_STEPS):
            control = model.control(requires_grad=True)
            joint_f = (0.5 * rng.normal(size=model.joint_dof_count)).astype(np.float32)
            if case != "plain":
                # Pushed boxes: the patches slide in two worlds and stick in one.
                joint_f = np.zeros((worlds, 6), np.float32)
                joint_f[:, 0] = (6.0, 15.0, 30.0) if k >= 3 else 0.0
                joint_f[:, 5] = 0.3
                joint_f = joint_f.reshape(-1)
            control.joint_f.assign(joint_f)
            self.controls.append(control)
        self.weights_q = wp.array(rng.normal(size=model.joint_coord_count).astype(np.float32), device=device)
        self.weights_qd = wp.array(rng.normal(size=model.joint_dof_count).astype(np.float32), device=device)
        self.body_weights = wp.array(
            rng.normal(size=(model.body_count, 3)).astype(np.float32), dtype=wp.vec3, device=device
        )
        self.terms = wp.zeros(_STEPS, dtype=float, device=device, requires_grad=True)
        self.dt = _PATCH_DT

    def collide(self, k, state):
        self.pipeline.collide(state, self.contacts)
        return self.contacts

    def observe(self, k, state):
        wp.launch(
            _weighted_body_positions,
            dim=self.model.body_count,
            inputs=[state.body_q, self.body_weights, k],
            outputs=[self.terms],
            device=self.model.device,
        )

    def seed_terms(self):
        self.terms.grad.fill_(1.0)

    def gradients(self):
        result = {
            "joint_q": self.state_0.joint_q.grad.numpy().copy(),
            "joint_qd": self.state_0.joint_qd.grad.numpy().copy(),
        }
        for k, control in enumerate(self.controls):
            result[f"joint_f[{k}]"] = control.joint_f.grad.numpy().copy()
        return result

    def zero_gradients(self):
        for array in (self.state_0.joint_q, self.state_0.joint_qd, self.state_0.body_q, self.state_0.body_qd):
            array.grad.zero_()
        for control in self.controls:
            control.joint_f.grad.zero_()
        self.terms.grad.zero_()


def _full_tape(device, case):
    p = _Problem(device, case)
    states = [p.state_0] + [p.model.state(requires_grad=True) for _ in range(_STEPS)]
    tape = wp.Tape()
    for k in range(_STEPS):
        p.collide(k, states[k])
        with tape:
            p.solver.step(states[k], states[k + 1], p.controls[k], p.contacts, p.dt)
            p.observe(k, states[k + 1])
    p.seed_terms()
    tape.backward(grads={states[-1].joint_q: p.weights_q, states[-1].joint_qd: p.weights_qd})
    final = {name: getattr(states[-1], name).numpy().copy() for name in ("joint_q", "joint_qd", "body_q")}
    return final, p.terms.numpy().copy(), p.gradients()


def _checkpointed(device, case, segment_steps, repeats=1, peak=None):
    p = _Problem(device, case)
    rollout = steel.CheckpointedRollout(p.solver, segment_steps, collision_pipeline=p.pipeline)
    observe = p.observe
    if peak is not None:

        def observe(k, state):
            p.observe(k, state)
            peak[0] = max(peak[0], sum(1 for obj in gc.get_objects() if type(obj) is _StepBuffers))

    for _ in range(repeats):
        p.zero_gradients()
        p.terms.zero_()
        final_state = rollout.run(
            p.state_0, _STEPS, p.dt, control=p.controls.__getitem__, collide=p.collide, observe=observe
        )
        final = {name: getattr(final_state, name).numpy().copy() for name in ("joint_q", "joint_qd", "body_q")}
        terms = p.terms.numpy().copy()
        final_state.joint_q.grad.assign(p.weights_q)
        final_state.joint_qd.grad.assign(p.weights_qd)
        p.seed_terms()
        rollout.backward()
    return final, terms, p.gradients()


def test_checkpointed_gradient_equals_full_tape(test, device):
    """Segments of 1, 5 and 17 steps (one segment) over 17 steps: forward, loss terms and gradients equal bitwise."""
    for case in _CASES:
        reference_final, reference_terms, reference = _full_tape(device, case)
        test.assertTrue(any(np.any(value != 0.0) for value in reference.values()))
        for segment_steps in (1, 5, _STEPS):
            final, terms, gradients = _checkpointed(device, case, segment_steps)
            with test.subTest(case=case, segment_steps=segment_steps):
                for name, value in reference_final.items():
                    np.testing.assert_array_equal(final[name], value)
                np.testing.assert_array_equal(terms, reference_terms)
                for name, value in reference.items():
                    np.testing.assert_array_equal(gradients[name], value, err_msg=name)


def test_checkpointed_rollout_repeats(test, device):
    """A second run and backward on the same helper, after zeroing the gradients, gives the same gradients."""
    _, _, once = _checkpointed(device, "anchors", 4)
    _, _, twice = _checkpointed(device, "anchors", 4, repeats=2)
    for name, value in once.items():
        np.testing.assert_array_equal(twice[name], value, err_msg=name)


def test_checkpointed_rollout_bounds_step_buffers(test, device):
    """The full tape keeps one buffer set per step; the checkpointed backward keeps about one segment's worth."""
    gc.collect()
    peak = [0]
    _checkpointed(device, "anchors", 4, peak=peak)
    segments = -(-_STEPS // 4)
    # Recomputed segment (4) + the boundary sets that run() keeps for the anchor chain (segments - 1).
    test.assertLessEqual(peak[0], 4 + segments - 1)
    test.assertLess(peak[0], _STEPS)


def test_checkpointed_rollout_rejects_misuse(test, device):
    model = _build_box_chain_on_plane(device, requires_grad=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        plain = SolverSteel(model, **_CONTACT_OPTIONS)
    with test.assertRaisesRegex(ValueError, "differentiable=True"):
        steel.CheckpointedRollout(plain, 4)
    p = _Problem(device, "plain")
    with test.assertRaisesRegex(ValueError, "segment_steps"):
        steel.CheckpointedRollout(p.solver, 0)
    rollout = steel.CheckpointedRollout(p.solver, 4, collision_pipeline=p.pipeline)
    with test.assertRaisesRegex(RuntimeError, "needs a rollout"):
        rollout.backward()
    with wp.Tape(), test.assertRaisesRegex(RuntimeError, "outside a wp.Tape"):
        rollout.run(p.state_0, 2, p.dt, control=p.controls[0], collide=p.collide)


class TestSteelDifferentiableCheckpointing(unittest.TestCase):
    pass


for _device in get_test_devices():
    for _test in (
        test_checkpointed_gradient_equals_full_tape,
        test_checkpointed_rollout_repeats,
        test_checkpointed_rollout_bounds_step_buffers,
        test_checkpointed_rollout_rejects_misuse,
    ):
        add_function_test(TestSteelDifferentiableCheckpointing, _test.__name__, _test, devices=[_device])


if __name__ == "__main__":
    unittest.main()
