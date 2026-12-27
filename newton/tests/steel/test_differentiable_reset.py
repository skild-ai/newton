# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""A world reset inside a taped rollout stops the gradient at the reset."""

import unittest

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverSteel, steel
from newton.tests.steel.test_differentiable_backward import _DT, _OPTIONS, _build_worlds, _world_slices
from newton.tests.steel.test_differentiable_checkpointing import _Problem
from newton.tests.unittest_utils import add_function_test, get_test_devices

_STEPS = 8
_RESET_STEP = 4
_RESET_WORLD = 1


def _actions(model):
    """Per-step joint targets: the free joints keep their model targets, the hinges follow a ramp."""
    rng = np.random.default_rng(3)
    targets = np.tile(model.joint_target_q.numpy(), (_STEPS, 1)).astype(np.float32)
    hinge = np.flatnonzero(model.joint_type.numpy() == newton.JointType.REVOLUTE)
    q_start = model.joint_q_start.numpy()[hinge]
    targets[:, q_start] = rng.uniform(0.1, 0.5, size=(_STEPS, len(hinge))).astype(np.float32)
    return targets


def _initial(model):
    """Start state and reset values: the model pose with seeded joint speeds."""
    rng = np.random.default_rng(0)
    q = model.joint_q.numpy().copy()
    qd = (0.3 * rng.normal(size=model.joint_dof_count)).astype(np.float32)
    reset_qd = (0.2 * rng.normal(size=model.joint_dof_count)).astype(np.float32)
    return q, qd, reset_qd


def _rollout(model, actions, qd0, reset_qd, *, mode, tape=None):
    """Run the rollout; ``mode`` is ``"taped"`` (reset_state), ``"host"`` (host write + reset) or ``None``.

    Returns the final state, the first state, the per-step controls and the reset speed array.
    """
    device = model.device
    options = steel.DifferentiableOptions(pgs_adjoint="unrolled", forward="mirrored")
    solver = SolverSteel(model, differentiable=True, differentiable_options=options, **_OPTIONS)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=128, deterministic=wp.DeterministicMode.RUN_TO_RUN)
    contacts = pipeline.contacts()
    states = [model.state(requires_grad=True) for _ in range(_STEPS + 2)]
    controls = [model.control(requires_grad=True) for _ in range(_STEPS)]
    for k, control in enumerate(controls):
        control.joint_target_q.assign(actions[k])
    states[0].joint_qd.assign(qd0)
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    reset_q = wp.array(model.joint_q.numpy(), dtype=float, device=device, requires_grad=True)
    reset_qd_array = wp.array(reset_qd, dtype=float, device=device, requires_grad=True)
    world_mask = np.zeros(model.world_count + 1, dtype=bool)
    world_mask[_RESET_WORLD] = True
    world_mask = wp.array(world_mask, dtype=wp.bool, device=device)
    coords, dofs = _world_slices(model)
    tape = tape if tape is not None else wp.Tape()
    current, free = states[0], 1
    for k in range(_STEPS):
        if k == _RESET_STEP and mode == "taped":
            target = states[free]
            free += 1
            with tape:
                solver.reset_state(current, target, reset_q, reset_qd_array, world_mask)
            current = target
        elif k == _RESET_STEP and mode == "host":
            q, qd = current.joint_q.numpy(), current.joint_qd.numpy()
            q[coords[_RESET_WORLD]] = model.joint_q.numpy()[coords[_RESET_WORLD]]
            qd[dofs[_RESET_WORLD]] = reset_qd[dofs[_RESET_WORLD]]
            current.joint_q.assign(q)
            current.joint_qd.assign(qd)
            newton.eval_fk(model, current.joint_q, current.joint_qd, current)
            solver.reset(current, world_mask)
        pipeline.collide(current, contacts)
        target = states[free]
        free += 1
        with tape:
            solver.step(current, target, controls[k], contacts, _DT)
        current = target
    return current, states[0], controls, reset_qd_array


def _loss_seed(model, world):
    """Random weights on the final joint coordinates of one world."""
    coords, _ = _world_slices(model)
    seed = np.zeros(model.joint_coord_count, dtype=np.float32)
    seed[coords[world]] = np.random.default_rng(5 + world).normal(size=len(coords[world])).astype(np.float32)
    return seed


def test_reset_state_cuts_gradient(test, device):
    """The selected world gets no gradient from before the reset; the other world keeps its gradient."""
    model = _build_worlds(device, worlds=2)
    actions = _actions(model)
    _q0, qd0, reset_qd = _initial(model)
    coords, dofs = _world_slices(model)
    for mode in ("host", "taped"):
        tape = wp.Tape()
        final, initial, controls, _ = _rollout(model, actions, qd0, reset_qd, mode=mode, tape=tape)
        seed = _loss_seed(model, _RESET_WORLD)
        tape.backward(grads={final.joint_q: wp.array(seed, dtype=float, device=device)})
        before = np.array([c.joint_target_q.grad.numpy()[coords[_RESET_WORLD]] for c in controls[:_RESET_STEP]])
        leak = max(float(np.abs(before).max()), float(np.abs(initial.joint_qd.grad.numpy()[dofs[_RESET_WORLD]]).max()))
        with test.subTest(mode=mode):
            if mode == "host":
                # The host write does not cut the tape: this is the leak that reset_state removes.
                test.assertGreater(leak, 1.0e-4)
            else:
                test.assertEqual(leak, 0.0)


def test_reset_state_gradient_matches_finite_difference(test, device):
    """Gradients through a taped reset match central differences for the inputs on both sides of it."""
    model = _build_worlds(device, worlds=2)
    actions = _actions(model)
    _q0, qd0, reset_qd = _initial(model)
    _coords, dofs = _world_slices(model)
    seed = _loss_seed(model, 0) + _loss_seed(model, _RESET_WORLD)

    def loss_of(actions, qd0, reset_qd):
        final, _, _, _ = _rollout(model, actions, qd0, reset_qd, mode="taped")
        return float(np.dot(seed.astype(np.float64), final.joint_q.numpy().astype(np.float64)))

    tape = wp.Tape()
    final, initial, controls, reset_qd_array = _rollout(model, actions, qd0, reset_qd, mode="taped", tape=tape)
    tape.backward(grads={final.joint_q: wp.array(seed, dtype=float, device=device)})
    grad_actions = np.array([c.joint_target_q.grad.numpy() for c in controls])
    grad_qd0 = initial.joint_qd.grad.numpy()
    grad_reset_qd = reset_qd_array.grad.numpy()
    hinge = model.joint_q_start.numpy()[np.flatnonzero(model.joint_type.numpy() == newton.JointType.REVOLUTE)]
    rng = np.random.default_rng(7)

    def direction(shape, mask):
        d = np.zeros(shape, dtype=np.float32)
        d[mask] = rng.normal(size=d[mask].shape).astype(np.float32)
        return d / np.linalg.norm(d)

    before = np.zeros(actions.shape, dtype=bool)
    before[:_RESET_STEP, hinge] = True
    after = np.zeros(actions.shape, dtype=bool)
    after[_RESET_STEP:, hinge] = True
    world_dofs = np.zeros(model.joint_dof_count, dtype=bool)
    cases = {
        # Both worlds' hinge targets before the reset: only world 0 contributes.
        "actions_before_reset": ("actions", direction(actions.shape, before), grad_actions),
        "actions_after_reset": ("actions", direction(actions.shape, after), grad_actions),
        "joint_qd0": ("qd0", direction(qd0.shape, np.ones_like(world_dofs)), grad_qd0),
    }
    world_dofs[dofs[_RESET_WORLD]] = True
    cases["reset_qd"] = ("reset_qd", direction(reset_qd.shape, world_dofs), grad_reset_qd)
    eps = 1.0e-2
    for name, (key, d, gradient) in cases.items():
        inputs = {"actions": actions, "qd0": qd0, "reset_qd": reset_qd}
        plus = dict(inputs, **{key: inputs[key] + eps * d})
        minus = dict(inputs, **{key: inputs[key] - eps * d})
        fd = (loss_of(**plus) - loss_of(**minus)) / (2.0 * eps)
        analytic = float(np.sum(gradient.astype(np.float64) * d))
        with test.subTest(input=name):
            test.assertNotEqual(analytic, 0.0)
            # 1e-5 is the float32 rounding of the final coordinates (about 2e-7) over 2 * eps; 2 % covers the
            # O(eps^2) term. The leak that the reset removes gives an error of about 3e-2 on joint_qd0.
            test.assertAlmostEqual(analytic, fd, delta=2.0e-2 * abs(fd) + 1.0e-5)


def test_reset_state_forward_matches_host_reset(test, device):
    """The taped reset gives the same forward as a host reset for the reset world and no reset for the others."""
    model = _build_worlds(device, worlds=2)
    actions = _actions(model)
    _q0, qd0, reset_qd = _initial(model)
    coords, dofs = _world_slices(model)
    taped, _, _, _ = _rollout(model, actions, qd0, reset_qd, mode="taped")
    host, _, _, _ = _rollout(model, actions, qd0, reset_qd, mode="host")
    for name, index in (("joint_q", coords), ("joint_qd", dofs)):
        with test.subTest(array=name):
            np.testing.assert_array_equal(
                getattr(taped, name).numpy()[index[_RESET_WORLD]], getattr(host, name).numpy()[index[_RESET_WORLD]]
            )
            np.testing.assert_array_equal(getattr(taped, name).numpy()[index[0]], getattr(host, name).numpy()[index[0]])


def test_reset_state_rejects_aliased_states(test, device):
    """The output state must not share arrays with the input state."""
    model = _build_worlds(device, worlds=2)
    solver = SolverSteel(model, differentiable=True, **_OPTIONS)
    state = model.state(requires_grad=True)
    with test.assertRaisesRegex(ValueError, "must not share arrays"):
        solver.reset_state(state, state, model.joint_q, model.joint_qd)


def _history_rollout(device, case, mask, loss_world=0):
    """Eight taped production steps of a checkpointing scene, with a ``reset_state`` before step 4 unless ``mask`` is
    ``None``; returns the gradient of the final first joint coordinate of ``loss_world`` on the initial joint
    coordinates and speeds, and the per-world index arrays."""
    problem = _Problem(device, case)
    model = problem.model
    reset_q = wp.array(problem.state_0.joint_q.numpy(), dtype=float, device=device)
    reset_qd = wp.zeros(model.joint_dof_count, dtype=float, device=device)
    tape = wp.Tape()
    current = problem.state_0
    for k in range(_STEPS):
        if k == _RESET_STEP and mask is not None:
            target = model.state(requires_grad=True)
            with tape:
                problem.solver.reset_state(
                    current, target, reset_q, reset_qd, wp.array(mask, dtype=wp.bool, device=device)
                )
            current = target
        contacts = problem.collide(k, current)
        target = model.state(requires_grad=True)
        with tape:
            problem.solver.step(current, target, problem.controls[k], contacts, problem.dt)
        current = target
    coords, dofs = _world_slices(model)
    seed = np.zeros(model.joint_coord_count, dtype=np.float32)
    seed[coords[loss_world][0]] = 1.0
    tape.backward(grads={current.joint_q: wp.array(seed, dtype=float, device=device)})
    return problem.state_0.joint_q.grad.numpy(), problem.state_0.joint_qd.grad.numpy(), (coords, dofs)


def test_reset_state_keeps_history_of_other_worlds(test, device):
    """A reset keeps the anchor and warm-start history of the worlds it does not select.

    The step after ``reset_state`` links its cross-step history to the step before the reset, as it would without
    the reset; the selected world's history was cleared and carries nothing. On the anchor case the history-less
    chain gave d x_final / d x_initial = 0.41 instead of 1 on the uniform plane, for any mask.
    """
    for case in ("anchors", "warmstart_unrolled"):
        reference_q, reference_qd, (coords, dofs) = _history_rollout(device, case, None)
        worlds = len(coords)
        if case == "anchors":
            # Translation along the uniform plane carries over one to one.
            test.assertAlmostEqual(float(reference_q[0]), 1.0, delta=1.0e-4)
        for name in ("all_false", "reset_world"):
            mask = np.zeros(worlds + 1, dtype=bool)
            if name == "reset_world":
                mask[_RESET_WORLD] = True
            grad_q, grad_qd, _ = _history_rollout(device, case, mask)
            with test.subTest(case=case, mask=name):
                # The loss reads world 0 only, which no mask here selects: its gradient is the one without a reset.
                np.testing.assert_allclose(grad_q[coords[0]], reference_q[coords[0]], rtol=1.0e-4, atol=1.0e-6)
                np.testing.assert_allclose(grad_qd[dofs[0]], reference_qd[dofs[0]], rtol=1.0e-4, atol=1.0e-6)
        # The reset world's discarded warm starts and anchors carry no gradient back across the reset.
        mask = np.zeros(worlds + 1, dtype=bool)
        mask[_RESET_WORLD] = True
        grad_q, grad_qd, _ = _history_rollout(device, case, mask, loss_world=_RESET_WORLD)
        with test.subTest(case=case, mask="reset_world_loss"):
            test.assertEqual(float(np.abs(grad_q[coords[_RESET_WORLD]]).max()), 0.0)
            test.assertEqual(float(np.abs(grad_qd[dofs[_RESET_WORLD]]).max()), 0.0)


class TestSteelDifferentiableReset(unittest.TestCase):
    pass


for _device in get_test_devices():
    for _test in (
        test_reset_state_cuts_gradient,
        test_reset_state_gradient_matches_finite_difference,
        test_reset_state_forward_matches_host_reset,
        test_reset_state_rejects_aliased_states,
        test_reset_state_keeps_history_of_other_worlds,
    ):
        add_function_test(TestSteelDifferentiableReset, _test.__name__, _test, devices=[_device])


if __name__ == "__main__":
    unittest.main()
