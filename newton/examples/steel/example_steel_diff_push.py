# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Example Steel Diff Push

Optimizes a sequence of pusher forces through contact with the experimental
``SolverSteel(differentiable=True)`` step. A sphere on a prismatic joint
pushes a free box across the ground. The loss is the squared distance between
the final box position and a target, plus a small force penalty. Each
training iteration records the rollout on a :class:`warp.Tape`, runs the
backward pass and takes one Adam step on the 30 per-step pusher forces. The
gradient reaches the forces only through the pusher-box contact.

``--adjoint unrolled`` (the default) differentiates the sweeps of the default
Steel step as executed (``pgs_adjoint="unrolled"`` with
``forward="production"``). ``--adjoint implicit`` uses the implicit adjoint.
Both run 32 iterations. In this scene the implicit gradient is about 10 % too
small, because the friction between the pusher and the box changes the
normal load of the sliding box. The unrolled gradient agrees with finite
differences to about 1e-3. The opt-in implicit option
``DifferentiableOptions(redundant_split="path")`` takes that load split from
the forward's sweeps and brings the implicit gradient to about 1.6 %.

Runs on CPU and CUDA. See ``docs/solvers/steel_differentiable.rst`` for the
supported inputs, the known limits and the recommended settings.

Success criteria:
- The sphere pushes the box toward the red target marker. After more
  iterations, the box stops nearer to the marker.
- The printed loss decreases over the training iterations.
- In test mode, the tape gradient agrees with a central difference of the
  forward rollout along the gradient direction to within 1 %.

Runs:
- `python -m newton.examples steel_diff_push`
- `python -m newton.examples steel_diff_push --adjoint implicit`
"""

import contextlib
import logging

import numpy as np
import warp as wp

import newton
import newton.examples
from newton.solvers import SolverSteel, steel

logger = logging.getLogger(__name__)

PUSHER_RADIUS = 0.03
# Initial gap [m] between the pusher and the box.
PUSHER_GAP = 0.001
BOX_HALF_EXTENT = 0.05
BOX_MASS = 0.5
FRICTION = 0.5
# Joint coordinate of the box's x position: the prismatic pusher has one coordinate, then the box's free joint.
BOX_X_COORD = 1
# Constraint solver iterations per step. Fewer iterations leave the forward unconverged, and its finite
# differences become noisy.
ITERATIONS = 32


@wp.kernel
def set_pusher_force(forces: wp.array[float], step: int, joint_f: wp.array[float]):
    """Write the pusher force of ``step`` into the control's joint forces."""
    joint_f[0] = forces[step]


@wp.kernel
def push_loss(
    joint_q: wp.array[float],
    forces: wp.array[float],
    target_x: float,
    force_weight: float,
    loss: wp.array[float],
):
    """Squared distance from the box to the target plus a force penalty."""
    k = wp.tid()
    if k == 0:
        d = joint_q[BOX_X_COORD] - target_x
        wp.atomic_add(loss, 0, d * d)
    wp.atomic_add(loss, 0, force_weight * forces[k] * forces[k])


class Example:
    def __init__(self, viewer, args):
        self.viewer = viewer
        self.sim_dt = 1.0 / 60.0
        self.sim_steps = 30
        self.target_x = 0.15
        self.force_weight = 1.0e-6
        self.learning_rate = 0.2
        self.train_iter = 0
        self.loss_history = []

        self.adjoint = getattr(args, "adjoint", "unrolled") if args is not None else "unrolled"

        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        cfg = newton.ModelBuilder.ShapeConfig(mu=FRICTION, restitution=0.0)
        # The pusher: a sphere on a prismatic joint along x at the box's mid-height, clear of the ground,
        # PUSHER_GAP from the box's face.
        pusher_x = -(BOX_HALF_EXTENT + PUSHER_RADIUS + PUSHER_GAP)
        pusher_pose = wp.transform(wp.vec3(pusher_x, 0.0, BOX_HALF_EXTENT), wp.quat_identity())
        pusher = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 1.0e-3), xform=pusher_pose)
        builder.add_shape_sphere(pusher, radius=PUSHER_RADIUS, cfg=cfg)
        joint = builder.add_joint_prismatic(-1, pusher, axis=(1.0, 0.0, 0.0), parent_xform=pusher_pose)
        builder.add_articulation([joint])
        # The free box, resting on the ground. Its shape density sets its mass.
        box_cfg = newton.ModelBuilder.ShapeConfig(
            mu=FRICTION, restitution=0.0, density=BOX_MASS / (2.0 * BOX_HALF_EXTENT) ** 3
        )
        box = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, BOX_HALF_EXTENT), wp.quat_identity()))
        builder.add_shape_box(box, hx=BOX_HALF_EXTENT, hy=BOX_HALF_EXTENT, hz=BOX_HALF_EXTENT, cfg=box_cfg)
        builder.add_ground_plane(cfg=cfg)
        # Gradients need a model finalized with requires_grad=True.
        self.model = builder.finalize(requires_grad=True)

        # Only the gradient of the pusher forces is read: no model-array gradients are checked or computed.
        model_gradients = {"checked_parameters": (), "friction_gradients": False}
        if self.adjoint == "unrolled":
            # Differentiate the default step's sweeps as executed. The forward is still the default step.
            options = steel.DifferentiableOptions(pgs_adjoint="unrolled", forward="production", **model_gradients)
        else:
            # The implicit adjoint (the default) differentiates the converged solve.
            options = steel.DifferentiableOptions(**model_gradients)
        self.solver = SolverSteel(
            self.model,
            iterations=ITERATIONS,
            differentiable=True,
            differentiable_options=options,
        )

        self.collision_pipeline = newton.CollisionPipeline(self.model)
        self.contacts = self.collision_pipeline.contacts()
        # One output state per step: the differentiable step keeps its intermediates in the output state.
        self.states = [self.model.state(requires_grad=True) for _ in range(self.sim_steps + 1)]
        self.controls = [self.model.control(requires_grad=True) for _ in range(self.sim_steps)]
        newton.eval_fk(self.model, self.states[0].joint_q, self.states[0].joint_qd, self.states[0])

        # The optimized control sequence: one pusher force [N] per step.
        self.forces = wp.full(self.sim_steps, 3.0, dtype=float, requires_grad=True)
        self.loss = wp.zeros(1, dtype=float, requires_grad=True)
        self._adam_m = np.zeros(self.sim_steps)
        self._adam_v = np.zeros(self.sim_steps)

        # A thin red marker where the box's front face should stop.
        marker = wp.transform(wp.vec3(self.target_x + BOX_HALF_EXTENT, 0.0, 0.1), wp.quat_identity())
        self._target_xform = wp.array([marker], dtype=wp.transform)
        self._target_color = wp.array([wp.vec3(0.9, 0.1, 0.1)], dtype=wp.vec3)

        self.viewer.set_model(self.model)

    def forward(self, tape=None):
        """Roll out the force sequence and return the loss array.

        With a tape, record only the force write, the solver step and the loss: collision detection runs
        outside the tape, so the contact set is held fixed for the derivative.
        """
        self.loss.zero_()
        for k in range(self.sim_steps):
            self.collision_pipeline.collide(self.states[k], self.contacts)
            with tape if tape is not None else contextlib.nullcontext():
                wp.launch(set_pusher_force, dim=1, inputs=[self.forces, k, self.controls[k].joint_f])
                self.solver.step(self.states[k], self.states[k + 1], self.controls[k], self.contacts, self.sim_dt)
        with tape if tape is not None else contextlib.nullcontext():
            wp.launch(
                push_loss,
                dim=self.sim_steps,
                inputs=[self.states[-1].joint_q, self.forces, self.target_x, self.force_weight],
                outputs=[self.loss],
            )
        return self.loss

    def gradient(self):
        """Return the loss and the tape gradient of the loss with respect to the forces."""
        tape = wp.Tape()
        self.forward(tape)
        tape.backward(self.loss)
        loss = float(self.loss.numpy()[0])
        grad = self.forces.grad.numpy().astype(np.float64)
        tape.zero()
        return loss, grad

    def step(self):
        loss, grad = self.gradient()
        # Adam step on the host.
        beta1, beta2 = 0.9, 0.999
        t = self.train_iter + 1
        self._adam_m = beta1 * self._adam_m + (1.0 - beta1) * grad
        self._adam_v = beta2 * self._adam_v + (1.0 - beta2) * grad * grad
        m_hat = self._adam_m / (1.0 - beta1**t)
        v_hat = self._adam_v / (1.0 - beta2**t)
        forces = self.forces.numpy() - self.learning_rate * m_hat / (np.sqrt(v_hat) + 1.0e-8)
        self.forces.assign(forces.astype(np.float32))
        self.loss_history.append(loss)
        self.train_iter += 1
        box_x = float(self.states[-1].joint_q.numpy()[BOX_X_COORD])
        logger.info("iter %3d  loss %.6f  box x %.4f m", self.train_iter, loss, box_x)

    def render(self):
        # Play back the rollout of the latest training iteration.
        for k, state in enumerate(self.states):
            self.viewer.begin_frame((self.train_iter * (self.sim_steps + 1) + k) * self.sim_dt)
            self.viewer.log_state(state)
            self.viewer.log_shapes(
                "/target", newton.GeoType.BOX, (0.002, 0.1, 0.1), self._target_xform, self._target_color
            )
            self.viewer.log_scalar("/loss", self.loss_history[-1] if self.loss_history else 0.0)
            self.viewer.end_frame()

    def check_grad(self, eps=1.0e-2):
        """Compare the tape gradient with a central difference of the forward along the gradient direction.

        Without an active tape, the differentiable solver runs only the default step, so the difference
        measures the default forward.
        """
        loss, grad = self.gradient()
        direction = grad / np.linalg.norm(grad)
        base = self.forces.numpy().copy()
        losses = []
        for sign in (1.0, -1.0):
            self.forces.assign((base + sign * eps * direction).astype(np.float32))
            losses.append(float(self.forward().numpy()[0]))
        self.forces.assign(base)
        fd = (losses[0] - losses[1]) / (2.0 * eps)
        ad = float(np.dot(grad, direction))
        logger.info("gradient check: tape %.6e  central difference %.6e  loss %.6e", ad, fd, loss)
        return ad, fd

    def test_final(self):
        ad, fd = self.check_grad()
        assert np.isfinite(ad) and np.isfinite(fd)
        assert abs(ad - fd) <= 1.0e-2 * abs(fd), f"tape gradient {ad} disagrees with central difference {fd}"
        assert len(self.loss_history) >= 2
        assert self.loss_history[-1] < self.loss_history[0], self.loss_history

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        parser.add_argument(
            "--adjoint",
            choices=("unrolled", "implicit"),
            default="unrolled",
            help="PGS adjoint of the differentiable step.",
        )
        return parser


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    newton.examples.run(Example(viewer, args), args)
