# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Contact warm start under the mirrored differentiable forward and its unrolled adjoint."""

import contextlib
import unittest

import numpy as np
import warp as wp

import newton
from newton.tests.steel.test_differentiable import _CONTACT_OPTIONS, _DT, SolverSteel, _weighted_loss
from newton.tests.unittest_utils import add_function_test, get_test_devices

# Few sweeps, so the solve stops short of its fixed point and the carried impulses change every step's result.
_ITERATIONS = 4
_STEPS = 6
_OPTIONS = {
    **_CONTACT_OPTIONS,
    "contact_friction_gap_max": None,
    "contact_warmstart": True,
    "contact_warmstart_decay": 0.9,
}


def _build_sliding_box(device, requires_grad):
    """A free box that slides and spins to a stop on the ground: normal and point-friction rows on four contacts."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, restitution=0.0)
    body = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.098), wp.quat_identity()))
    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, cfg=cfg)
    builder.add_articulation([builder.add_joint_free(parent=-1, child=body)])
    builder.add_ground_plane(cfg=cfg)
    return builder.finalize(device=device, requires_grad=requires_grad)


def _build_spinning_stack(device, requires_grad):
    """A small box on a large box on the ground, both sliding and spinning: twelve contacts whose collision order
    changes from step to step, so each step's warm start matches different previous rows."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.4, restitution=0.0)
    lower = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()))
    builder.add_shape_box(lower, hx=0.15, hy=0.15, hz=0.1, cfg=cfg)
    builder.add_articulation([builder.add_joint_free(parent=-1, child=lower)])
    upper = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.2995), wp.quat_identity()))
    builder.add_shape_box(upper, hx=0.08, hy=0.08, hz=0.1, cfg=cfg)
    builder.add_articulation([builder.add_joint_free(parent=-1, child=upper)])
    builder.add_ground_plane(cfg=cfg)
    return builder.finalize(device=device, requires_grad=requires_grad)


def _pipeline(model, rigid_contact_max=16):
    # The box moves about 4 mm per step; the threshold keeps its contacts matched from step to step.
    return newton.CollisionPipeline(
        model, rigid_contact_max=rigid_contact_max, contact_matching="latest", contact_matching_pos_threshold=0.05
    )


class _Rollout:
    def __init__(
        self,
        device,
        build=_build_sliding_box,
        joint_qd=(0.5, 0.2, 0.0, 0.0, 0.0, 0.3),
        *,
        steps=_STEPS,
        iterations=_ITERATIONS,
        rigid_contact_max=16,
        seed=8,
    ):
        self.device = device
        self.steps = steps
        self.iterations = iterations
        self.model = build(device, True)
        self.reference_model = build(device, False)
        self.pipeline = _pipeline(self.model, rigid_contact_max)
        self.seed = seed
        rng = np.random.default_rng(seed)
        self.wq = wp.array(rng.normal(size=self.model.joint_coord_count).astype(np.float32), device=device)
        self.wqd = wp.array(rng.normal(size=self.model.joint_dof_count).astype(np.float32), device=device)
        self.inputs = {
            "joint_q": self.model.joint_q.numpy().copy(),
            "joint_qd": np.array(joint_qd, np.float32),
            "joint_f": np.zeros(self.model.joint_dof_count, np.float32),
        }
        # Whether some step matched a contact to a previous contact of another index.
        self.reordered = False

    def __call__(self, values, *, differentiable, tape=None, **overrides):
        model = self.model if differentiable else self.reference_model
        solver = SolverSteel(
            model, differentiable=differentiable, iterations=self.iterations, **{**_OPTIONS, **overrides}
        )
        states = [model.state(requires_grad=True) for _ in range(self.steps + 1)]
        states[0].joint_q.assign(values["joint_q"])
        states[0].joint_qd.assign(values["joint_qd"])
        newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
        control = model.control()
        control.joint_f.assign(values["joint_f"])
        contacts = self.pipeline.contacts()
        counts, seeded = [], []
        for k in range(self.steps):
            self.pipeline.collide(states[k], contacts)
            counts.append(int(contacts.rigid_contact_count.numpy()[0]))
            if k > 0:
                matches = contacts.rigid_contact_match_index.numpy()[: counts[-1]]
                self.reordered |= bool(np.any((matches >= 0) & (matches != np.arange(counts[-1]))))
            with tape if tape is not None else contextlib.nullcontext():
                solver.step(states[k], states[k + 1], control, contacts, _DT)
            buffers = getattr(states[k + 1], "_steel_differentiable_buffers", None)
            if buffers is not None:
                seeded.append(float(np.abs(buffers.contacts.impulses[0].numpy()).max()))
        loss = wp.zeros(1, dtype=float, device=self.device, requires_grad=True)
        with tape if tape is not None else contextlib.nullcontext():
            wp.launch(
                _weighted_loss,
                dim=max(self.model.joint_coord_count, self.model.joint_dof_count),
                inputs=[states[-1].joint_q, self.wq, states[-1].joint_qd, self.wqd],
                outputs=[loss],
                device=self.device,
            )
        return loss, states, control, counts, seeded


def test_mirrored_warmstart_matches_default(test, device):
    """The mirrored forward seeds its sweeps as the default step does, and the seed changes the result."""
    rollout = _Rollout(device)
    _, reference, _, reference_counts, _ = rollout(rollout.inputs, differentiable=False)
    _, states, _, counts, seeded = rollout(rollout.inputs, differentiable=True)
    _, cold, _, _, cold_seeded = rollout(rollout.inputs, differentiable=True, contact_warmstart=False)
    test.assertEqual(counts, reference_counts)
    test.assertEqual(min(counts), 4)
    # The first step has no history; every later one starts from the carried impulses.
    test.assertEqual(seeded[0], 0.0)
    test.assertGreater(min(seeded[1:]), 1.0e-2)
    test.assertEqual(max(cold_seeded), 0.0)
    for attribute in ("joint_q", "joint_qd"):
        expected = getattr(reference[-1], attribute).numpy()
        actual = getattr(states[-1], attribute).numpy()
        with test.subTest(attribute=attribute):
            # The tolerance of the cold mirrored forward against the default (test_contact_forward_matches_default).
            np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1.0e-5)
    # With four sweeps the warm start moves the final velocity by far more than that tolerance.
    test.assertGreater(np.abs(states[-1].joint_qd.numpy() - cold[-1].joint_qd.numpy()).max(), 1.0e-3)


def _check_finite_differences(test, rollout, keys, eps, **overrides):
    """Compare the tape's directional derivatives with central differences of the same mirrored rollout.

    The bound is the float32 central-difference noise bound of
    test_sphere_friction_matches_default_and_finite_difference.
    """
    tape = wp.Tape()
    loss, states, control, counts, _ = rollout(rollout.inputs, differentiable=True, tape=tape, **overrides)
    tape.backward(loss)
    gradients = {
        "joint_q": states[0].joint_q.grad.numpy(),
        "joint_qd": states[0].joint_qd.grad.numpy(),
        "joint_f": control.joint_f.grad.numpy(),
    }
    test.assertTrue(all(np.all(np.isfinite(gradient)) for gradient in gradients.values()))
    # The directions continue the stream that drew the loss weights.
    rng = np.random.default_rng(rollout.seed)
    rng.normal(size=rollout.model.joint_coord_count + rollout.model.joint_dof_count)
    for key, gradient in gradients.items():
        direction = rng.normal(size=gradient.shape[0]).astype(np.float32)
        if key not in keys:
            continue
        if key == "joint_q":
            # Leave the free joints' quaternions on the unit sphere.
            for start in range(3, gradient.shape[0], 7):
                direction[start : start + 4] = 0.0
        direction /= np.linalg.norm(direction)
        plus = rollout(
            dict(rollout.inputs, **{key: rollout.inputs[key] + eps * direction}), differentiable=True, **overrides
        )
        minus = rollout(
            dict(rollout.inputs, **{key: rollout.inputs[key] - eps * direction}), differentiable=True, **overrides
        )
        fd = (plus[0].numpy()[0] - minus[0].numpy()[0]) / (2.0 * eps)
        with test.subTest(input=key):
            test.assertEqual(plus[3], counts)
            test.assertEqual(minus[3], counts)
            test.assertAlmostEqual(float(gradient @ direction), fd, delta=3.0e-3 * max(1.0, abs(fd)))


def test_mirrored_warmstart_gradients_match_finite_differences(test, device):
    """The unrolled adjoint carries each step's warm start back into the previous step's sweeps.

    Treating the carried impulses as constant gives errors of 137% (``joint_q``) and 23% (``joint_qd``) here. The
    measured errors are at most 0.1% of the directional derivative.
    """
    rollout = _Rollout(device)
    _check_finite_differences(test, rollout, ("joint_q", "joint_qd", "joint_f"), 1.0e-3)


def test_mirrored_warmstart_reordered_contacts_match_finite_differences(test, device):
    """Each step's warm start is differentiated with that step's contact matching.

    The collision order of the spinning stack changes from step to step. When the backward replayed every step's
    warm-start gather with the matching and history that the last step left in the collision pipeline and the
    solver, ``joint_qd`` was 2.5% off here (absolute error 1.1e-2 against the bound of 3e-3; 6.6% along another
    direction). With each step's own copy the error is 8e-4 for ``joint_qd`` and 5e-4 for ``joint_f``. The step is
    8e-3 because this stack's float32 central differences scatter by about 3e-3 at steps of 4e-3 and below (the
    noise, not the bound, sets the step). ``joint_q`` is left out: its perturbations change the contact count.
    """
    rollout = _Rollout(
        device,
        _build_spinning_stack,
        (0.3, -0.1, 0.0, 0.0, 0.0, 0.2, 0.6, 0.2, 0.0, 0.0, 0.0, -0.4),
        steps=8,
        iterations=5,
        rigid_contact_max=64,
        seed=1234,
    )
    _check_finite_differences(test, rollout, ("joint_qd", "joint_f"), 8.0e-3, contact_warmstart_decay=0.8)
    # The scene must keep exercising the reordered matching the test is for.
    test.assertTrue(rollout.reordered)


def test_mirrored_warmstart_rejects_friction_anchors(test, device):
    """Carried friction anchors replace the seeded tangent impulses in the default step; the mirrored one refuses."""
    model = _build_sliding_box(device, True)
    with test.assertRaisesRegex(ValueError, "friction_anchor_beta=0 with contact_warmstart=True"):
        SolverSteel(model, differentiable=True, **{**_OPTIONS, "friction_anchor_beta": 0.5})
    # Momentum stays refused under the mirrored forward.
    with test.assertRaisesRegex(ValueError, "nesterov_momentum=False"):
        SolverSteel(model, differentiable=True, nesterov_momentum=True, **_OPTIONS)
    # So does the support seed of the warm start: the mirrored gather decays every carried impulse toward zero.
    with test.assertRaisesRegex(ValueError, "contact_warmstart_support_sweeps=0"):
        SolverSteel(model, differentiable=True, contact_warmstart_support_sweeps=2, **_OPTIONS)


def test_mirrored_warmstart_requires_contact_matching(test, device):
    """Contacts without matching raise as in the default step, instead of passing null match arrays to the gather.

    Before the check the mirrored forward stopped the process with a segmentation fault on its second step.
    """
    for differentiable in (False, True):
        model = _build_sliding_box(device, differentiable)
        pipeline = newton.CollisionPipeline(model, rigid_contact_max=16)
        solver = SolverSteel(model, differentiable=differentiable, iterations=_ITERATIONS, **_OPTIONS)
        states = [model.state(requires_grad=differentiable) for _ in range(3)]
        states[0].joint_qd.assign(np.array([0.5, 0.2, 0.0, 0.0, 0.0, 0.3], np.float32))
        newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
        control = model.control()
        contacts = pipeline.contacts()
        test.assertIsNone(contacts.rigid_contact_match_index)
        for k in range(2):
            pipeline.collide(states[k], contacts)
            with test.subTest(differentiable=differentiable, step=k):
                with test.assertRaisesRegex(ValueError, "requires a Contacts buffer created with contact matching"):
                    solver.step(states[k], states[k + 1], control, contacts, _DT)


def test_unrolled_production_keeps_friction_anchors_with_warmstart(test, device):
    """The anchor refusal is for the mirrored gather only: the unrolled production replay takes its starting impulses,
    anchors included, from the default step, so it accepts friction anchors with the warm start."""
    model = _build_sliding_box(device, True)
    options = newton.solvers.steel.DifferentiableOptions(pgs_adjoint="unrolled", forward="production")
    SolverSteel(model, differentiable=True, differentiable_options=options, **{**_OPTIONS, "friction_anchor_beta": 0.5})


def test_mirrored_warmstart_repeats_after_restore(test, device):
    """A window replayed from a restored step history repeats bit for bit, forward and gradient.

    The gather read the final iterate of the last step run before the restore instead of the restored warm-start
    history, so a second replay of the same window started from other impulses.
    """
    model = _build_spinning_stack(device, True)
    pipeline = newton.CollisionPipeline(
        model,
        rigid_contact_max=32,
        contact_matching="latest",
        contact_matching_pos_threshold=0.05,
        deterministic=wp.DeterministicMode.RUN_TO_RUN,
    )
    solver = SolverSteel(
        model, differentiable=True, iterations=_ITERATIONS, deterministic=wp.DeterministicMode.RUN_TO_RUN, **_OPTIONS
    )
    control = model.control()
    contacts = pipeline.contacts()
    start, scratch = model.state(), model.state()
    start.joint_qd.assign(np.array([0.4, 0.1, 0.0, 0.0, 0.0, 1.2, -0.3, 0.2, 0.0, 0.0, 0.0, -1.5], np.float32))
    newton.eval_fk(model, start.joint_q, start.joint_qd, start)
    # Two steps carry impulses into the warm-start history before the save.
    for _ in range(2):
        pipeline.collide(start, contacts)
        solver.step(start, scratch, control, contacts, _DT)
        for name in ("joint_q", "joint_qd", "body_q", "body_qd"):
            wp.copy(getattr(start, name), getattr(scratch, name))
    saved = {key: wp.clone(value) for key, value in vars(contacts).items() if isinstance(value, wp.array)}
    history = solver.step_history(pipeline)
    solver.save_step_history(history)
    weights = wp.array(np.random.default_rng(0).normal(size=model.joint_coord_count).astype(np.float32), device=device)
    results = []
    for _ in range(2):
        for key, value in saved.items():
            wp.copy(getattr(contacts, key), value)
        solver.restore_step_history(history, contacts=contacts)
        states = [model.state(requires_grad=True) for _ in range(5)]
        for name in ("joint_q", "joint_qd", "body_q", "body_qd"):
            wp.copy(getattr(states[0], name), getattr(start, name))
        tape = wp.Tape()
        for k in range(4):
            pipeline.collide(states[k], contacts)
            with tape:
                solver.step(states[k], states[k + 1], control, contacts, _DT)
        tape.backward(grads={states[-1].joint_q: weights})
        results.append((states[-1].joint_q.numpy().copy(), states[0].joint_qd.grad.numpy().copy()))
    np.testing.assert_array_equal(results[1][0], results[0][0])
    np.testing.assert_array_equal(results[1][1], results[0][1])


class TestSteelDifferentiableWarmstart(unittest.TestCase):
    pass


for _test in (
    test_mirrored_warmstart_matches_default,
    test_mirrored_warmstart_gradients_match_finite_differences,
    test_mirrored_warmstart_reordered_contacts_match_finite_differences,
    test_mirrored_warmstart_rejects_friction_anchors,
    test_mirrored_warmstart_requires_contact_matching,
    test_unrolled_production_keeps_friction_anchors_with_warmstart,
    test_mirrored_warmstart_repeats_after_restore,
):
    add_function_test(TestSteelDifferentiableWarmstart, _test.__name__, _test, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main()
