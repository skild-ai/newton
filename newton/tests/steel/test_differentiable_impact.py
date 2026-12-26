# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Contact events in differentiable Steel rollouts: the CONTACT_EVENT diagnostic and smoothed gradients."""

import math
import unittest

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverSteel, steel
from newton.tests.unittest_utils import add_function_test, get_test_devices

_SOLVER_OPTIONS = {"friction_anchor_beta": 0.0, "enable_restitution": False}
_NO_MODEL_GRADIENTS = {"checked_parameters": (), "friction_gradients": False}


def _slider(device):
    """A sphere (radius 0.1) on prismatic x/y/z joints over a frictional plane."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, restitution=0.0, gap=0.05, density=0.0)
    inertia = wp.mat33(np.eye(3) * 0.01)
    link_x = builder.add_link(mass=1.0, inertia=inertia)
    link_y = builder.add_link(mass=0.5, inertia=inertia)
    link_z = builder.add_link(mass=0.3, inertia=inertia, xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()))
    builder.add_shape_sphere(link_z, radius=0.1, cfg=cfg)
    joints = [
        builder.add_joint_prismatic(-1, link_x, axis=(1.0, 0.0, 0.0)),
        builder.add_joint_prismatic(link_x, link_y, axis=(0.0, 1.0, 0.0)),
        builder.add_joint_prismatic(
            link_y, link_z, axis=(0.0, 0.0, 1.0), parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity())
        ),
    ]
    builder.add_articulation(joints)
    builder.add_ground_plane(cfg=cfg)
    return builder.finalize(device=device, requires_grad=True)


_PUSHER_RADIUS = 0.03
_BOX_HALF = 0.05


def _pusher_and_box(device, start_gap):
    """A sphere on a prismatic x joint, ``start_gap`` from a free box (0.5 kg) resting on the ground; mu 0.5."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, restitution=0.0, gap=0.01)
    pose = wp.transform(wp.vec3(-(_BOX_HALF + _PUSHER_RADIUS + start_gap), 0.0, _BOX_HALF), wp.quat_identity())
    pusher = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 1.0e-3), xform=pose)
    builder.add_shape_sphere(pusher, radius=_PUSHER_RADIUS, cfg=cfg)
    builder.add_articulation([builder.add_joint_prismatic(-1, pusher, axis=(1.0, 0.0, 0.0), parent_xform=pose)])
    box_cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, restitution=0.0, gap=0.01, density=0.5 / (2.0 * _BOX_HALF) ** 3)
    box = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, _BOX_HALF), wp.quat_identity()))
    builder.add_shape_box(box, hx=_BOX_HALF, hy=_BOX_HALF, hz=_BOX_HALF, cfg=box_cfg)
    builder.add_ground_plane(cfg=cfg)
    return builder.finalize(device=device, requires_grad=True)


def _event_steps(model, options, steps, dt, *, joint_q=None, joint_qd=None, joint_f=None, enabled=True):
    """Steps (0-based) whose diagnostics carry CONTACT_EVENT, with their contact_events counts."""
    solver = SolverSteel(
        model,
        differentiable=True,
        iterations=64,
        differentiable_options=steel.DifferentiableOptions(
            world_diagnostics=True, contact_event_diagnostics=enabled, **_NO_MODEL_GRADIENTS, **options
        ),
        **_SOLVER_OPTIONS,
    )
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=32)
    contacts = pipeline.contacts()
    states = [model.state(requires_grad=True) for _ in range(steps + 1)]
    if joint_q is not None:
        states[0].joint_q.assign(np.asarray(joint_q, np.float32))
        states[0].joint_qd.assign(np.asarray(joint_qd, np.float32))
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    control = model.control()
    tape = wp.Tape()
    events = []
    for k in range(steps):
        if joint_f is not None:
            control.joint_f.assign(np.asarray(joint_f(k), np.float32))
        pipeline.collide(states[k], contacts)
        with tape:
            solver.step(states[k], states[k + 1], control, contacts, dt)
        diagnostics = solver.differentiable_diagnostics(states[k + 1])
        flags = int(diagnostics.flags.numpy()[0])
        count = int(diagnostics.contact_events.numpy()[0])
        if flags & steel.DifferentiableDiagnostics.CONTACT_EVENT:
            events.append((k, count))
        else:
            assert count == 0, (k, count)
    return events


def test_contact_event_marks_landing_and_liftoff(test, device):
    """A falling sphere lands in step 3, rests, and a joint force lifts it off in step 30: only those steps are flagged.

    Covered for the matrix-free production forward (implicit adjoint), the dense production forward (barrier adjoint)
    and the mirrored forward (unrolled adjoint). A resting box with four corner contacts on the ground, which a
    pusher hits in step 8, is flagged in that step only.
    """
    model = _slider(device)
    for options in (
        {},
        {"pgs_adjoint": "barrier"},
        {"pgs_adjoint": "unrolled", "forward": "mirrored"},
    ):
        with test.subTest(**options):
            events = _event_steps(
                model,
                options,
                45,
                0.01,
                joint_q=[0.0, 0.0, 0.049],
                joint_qd=[0.3, 0.0, -1.0],
                joint_f=lambda k: [0.0, 0.0, 10.0 if k >= 30 else 0.0],
            )
            test.assertEqual(events, [(3, 1), (30, 1)])
    box = _pusher_and_box(device, 0.03)
    events = _event_steps(box, {}, 30, 1.0 / 60.0, joint_f=lambda k: [3.0] + [0.0] * 6)
    test.assertEqual(events, [(8, 1)])
    # Opt-in: without contact_event_diagnostics the flags and counts stay as before.
    events = _event_steps(box, {}, 30, 1.0 / 60.0, joint_f=lambda k: [3.0] + [0.0] * 6, enabled=False)
    test.assertEqual(events, [])
    with test.assertRaisesRegex(ValueError, "contact_event_diagnostics requires world_diagnostics"):
        steel.DifferentiableOptions(contact_event_diagnostics=True)


@wp.kernel
def _write_force(theta: wp.array[float], joint_f: wp.array[float]):
    joint_f[0] = theta[0]


@wp.kernel
def _box_target_loss(joint_q: wp.array[float], target: float, loss: wp.array[float]):
    d = joint_q[1] - target
    loss[0] = d * d


class _PushRollout:
    """A constant pusher force ``theta`` for 40 steps of 1/60 s; loss ``(box_x - 0.1)^2``.

    The pusher starts 3 cm from the box. Below about 1 N it reaches the box late in the horizon, and the step in which
    it arrives moves with ``theta``: the loss is a sawtooth in ``theta``.
    """

    steps = 40
    dt = 1.0 / 60.0

    def __init__(self, model, options):
        self.model = model
        self.solver = SolverSteel(
            model,
            differentiable=True,
            iterations=64,
            differentiable_options=steel.DifferentiableOptions(**_NO_MODEL_GRADIENTS, **options),
            **_SOLVER_OPTIONS,
        )
        self.pipeline = newton.CollisionPipeline(model, rigid_contact_max=32)
        self.contacts = self.pipeline.contacts()
        self.states = [model.state(requires_grad=True) for _ in range(self.steps + 1)]
        self.controls = [model.control(requires_grad=True) for _ in range(self.steps)]
        self.theta = wp.zeros(1, dtype=float, requires_grad=True, device=model.device)
        self.loss = wp.zeros(1, dtype=float, requires_grad=True, device=model.device)
        newton.eval_fk(model, model.joint_q, model.joint_qd, self.states[0])

    def __call__(self, theta, gradient=True):
        theta = float(np.asarray(theta).reshape(-1)[0])
        self.theta.assign(np.array([theta], np.float32))
        tape = wp.Tape()
        for k in range(self.steps):
            self.pipeline.collide(self.states[k], self.contacts)
            if gradient:
                with tape:
                    wp.launch(_write_force, dim=1, inputs=[self.theta], outputs=[self.controls[k].joint_f])
                    self.solver.step(self.states[k], self.states[k + 1], self.controls[k], self.contacts, self.dt)
            else:
                wp.launch(_write_force, dim=1, inputs=[self.theta], outputs=[self.controls[k].joint_f])
                self.solver.step(self.states[k], self.states[k + 1], self.controls[k], self.contacts, self.dt)
        if not gradient:
            wp.launch(_box_target_loss, dim=1, inputs=[self.states[-1].joint_q, 0.1], outputs=[self.loss])
            return float(self.loss.numpy()[0])
        with tape:
            wp.launch(_box_target_loss, dim=1, inputs=[self.states[-1].joint_q, 0.1], outputs=[self.loss])
        tape.backward(self.loss)
        loss, grad = float(self.loss.numpy()[0]), float(self.theta.grad.numpy()[0])
        tape.zero()
        return loss, np.array([grad])


def _adam(rollout, theta, iterations, loss_of):
    """Adam on a scalar ``theta`` (learning rate 0.1) with ``rollout``'s gradient; the loss after each update."""
    m = v = 0.0
    losses = []
    for it in range(1, iterations + 1):
        g = float(rollout(theta)[1][0])
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        theta = max(theta - 0.1 * (m / (1.0 - 0.9**it)) / (math.sqrt(v / (1.0 - 0.999**it)) + 1.0e-8), 0.0)
        losses.append(loss_of(theta))
    return theta, losses


def test_barrier_adjoint_smooths_impact_timing(test, device):
    """The barrier adjoint as a smoothed contact gradient on the pusher sawtooth, and a small optimization.

    Between 0.16 N and 1 N the hard gradients (implicit, implicit with refinement) change sign from one force to
    the next, while the loss falls on average: their sign disagrees with the slope of the smoothed loss. The barrier
    adjoint with ``barrier_energy=1e-3`` keeps the sign of that slope at every force. From 0.3 N, Adam with the
    implicit gradient stays near the start loss; with the barrier gradient it reaches the target.
    """
    model = _pusher_and_box(device, 0.03)
    hard = _PushRollout(model, {})
    refined = _PushRollout(model, {"implicit_refinement": 2})
    barrier = _PushRollout(model, {"pgs_adjoint": "barrier", "barrier_energy": 1.0e-3})
    # The slope of the smoothed loss over this range: a secant of the loss (the forward is the default step).
    lo, hi = 0.16, 1.0
    slope = (hard(hi, gradient=False) - hard(lo, gradient=False)) / (hi - lo)
    test.assertLess(slope, 0.0)
    forces = np.linspace(lo, hi, 8)
    gradients = {name: np.array([r(f)[1][0] for f in forces]) for name, r in (("hard", hard), ("refined", refined))}
    gradients["barrier"] = np.array([barrier(f)[1][0] for f in forces])
    for name in ("hard", "refined"):
        with test.subTest(adjoint=name):
            test.assertGreaterEqual(int(np.sum(gradients[name] > 0.0)), 2, gradients[name])
    test.assertTrue(np.all(gradients["barrier"] < 0.0), gradients["barrier"])
    # On this scene the barrier gradient is smaller and biased: its peak is below half the hard gradients' peak, and its
    # typical size is one to four times the secant's (the barrier smooths each step's contact, not the loss). Scenes
    # whose loss jumps can give a larger barrier peak than the hard one.
    test.assertLess(np.abs(gradients["barrier"]).max(), 0.5 * np.abs(gradients["hard"]).max())
    ratio = np.median(np.abs(gradients["barrier"])) / abs(slope)
    test.assertGreater(ratio, 1.0)
    test.assertLess(ratio, 4.0)

    def loss_of(theta):
        return hard(theta, gradient=False)

    start = loss_of(0.3)
    _, hard_losses = _adam(hard, 0.3, 20, loss_of)
    _, barrier_losses = _adam(barrier, 0.3, 24, loss_of)
    test.assertGreater(min(hard_losses), 0.5 * start)
    test.assertLess(min(barrier_losses), 1.0e-3)


class TestSmoothedGradient(unittest.TestCase):
    """:func:`steel.smoothed_gradient` on losses with known smoothed gradients (host only)."""

    def test_kink_both_estimators_match(self):
        """``|theta|`` is continuous: both estimators give ``erf(theta / (sigma sqrt 2))``, no bias."""
        sigma = 0.3
        for theta in (-0.2, 0.05, 0.4):
            result = steel.smoothed_gradient(
                lambda x: (float(abs(x[0])), np.sign(x)), np.array([theta]), sigma, 400, estimator="both", rng=1
            )
            expected = math.erf(theta / (sigma * math.sqrt(2.0)))
            with self.subTest(theta=theta):
                self.assertEqual(result.samples, 800)
                self.assertLess(abs(result.first_order[0] - expected), 4.0 * result.standard_error[0] + 1.0e-12)
                self.assertLess(abs(result.zeroth_order[0] - expected), 4.0 * result.zeroth_order_error[0])
                # One component: |N(0, 1)| exceeds 4 with probability 6e-5.
                self.assertLess(result.bias_score, 4.0)
                np.testing.assert_array_equal(result.gradient, result.first_order)

    def test_jump_biases_first_order(self):
        """A unit step has zero tape gradient; the smoothed gradient is the normal density ``phi(theta/sigma)/sigma``."""
        sigma = 0.5
        theta = np.array([0.1, -0.3])
        expected = np.exp(-0.5 * (theta / sigma) ** 2) / (sigma * math.sqrt(2.0 * math.pi))

        def step(x):
            return float(np.sum(x > 0.0)), np.zeros_like(x)

        result = steel.smoothed_gradient(step, theta, sigma, 2000, estimator="both", rng=3)
        np.testing.assert_array_equal(result.first_order, 0.0)
        np.testing.assert_array_less(np.abs(result.zeroth_order - expected), 4.0 * result.zeroth_order_error)
        self.assertGreater(result.bias_score, 10.0)
        zeroth = steel.smoothed_gradient(lambda x: step(x)[0], theta, sigma, 2000, estimator="zeroth_order", rng=3)
        np.testing.assert_array_equal(zeroth.gradient, result.zeroth_order)
        self.assertIsNone(zeroth.first_order)
        self.assertIsNone(zeroth.bias_score)

    def test_arguments(self):
        def fn(x):
            return float(x[0] ** 2)

        for kwargs, message in (
            ({"pairs": 1}, "pairs"),
            ({"pairs": 2.5}, "pairs"),
            ({"pairs": 4, "estimator": "second_order"}, "estimator"),
            ({"pairs": 4, "sigma": 0.0}, "sigma"),
            ({"pairs": 4, "sigma": math.nan}, "sigma"),
            ({"pairs": 4}, "gradient"),
        ):
            args = {"sigma": 0.1, **kwargs}
            with self.subTest(**kwargs), self.assertRaisesRegex(ValueError, message):
                steel.smoothed_gradient(fn, np.array([0.0]), args.pop("sigma"), args.pop("pairs"), **args)
        # Same seed, same samples: common random numbers across calls.
        a = steel.smoothed_gradient(fn, np.array([0.3]), 0.1, 4, estimator="zeroth_order", rng=7)
        b = steel.smoothed_gradient(fn, np.array([0.3]), 0.1, 4, estimator="zeroth_order", rng=7)
        np.testing.assert_array_equal(a.gradient, b.gradient)


class TestDifferentiableImpact(unittest.TestCase):
    pass


devices = get_test_devices()
add_function_test(
    TestDifferentiableImpact,
    "test_contact_event_marks_landing_and_liftoff",
    test_contact_event_marks_landing_and_liftoff,
    devices=devices,
)
add_function_test(
    TestDifferentiableImpact,
    "test_barrier_adjoint_smooths_impact_timing",
    test_barrier_adjoint_smooths_impact_timing,
    devices=devices,
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
