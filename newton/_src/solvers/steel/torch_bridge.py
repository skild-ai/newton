# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Optional PyTorch bridge for a taped window of Steel steps.

PyTorch is imported only when a :class:`TorchRollout` is constructed, so this module imports
without it.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import warp as wp

from ...sim import Contacts, Control, Model, State
from ...sim.articulation import eval_fk

if TYPE_CHECKING:
    import torch


def _import_torch():
    try:
        import torch
    except ImportError as error:
        raise ImportError("TorchRollout requires PyTorch; install torch to use the Steel torch bridge") from error
    return torch


@functools.cache
def _rollout_function():
    """Build the ``torch.autograd.Function`` once, on first use."""
    torch = _import_torch()

    class _SteelRolloutFunction(torch.autograd.Function):
        @staticmethod
        def forward(ctx, rollout, joint_q, joint_qd, controls):
            ctx.set_materialize_grads(False)
            need_tape = any(ctx.needs_input_grad[1:])
            generation = rollout._forward(joint_q, joint_qd, controls, need_tape)
            ctx.rollout = rollout
            ctx.generation = generation
            return rollout._outputs()

        @staticmethod
        def backward(ctx, grad_q, grad_qd, grad_body_q):
            grad_joint_q, grad_joint_qd, grad_controls = ctx.rollout._backward(
                ctx.generation, grad_q, grad_qd, grad_body_q
            )
            return (
                None,
                grad_joint_q if ctx.needs_input_grad[1] else None,
                grad_joint_qd if ctx.needs_input_grad[2] else None,
                grad_controls if ctx.needs_input_grad[3] else None,
            )

    return _SteelRolloutFunction


class TorchRollout:
    """A fixed window of Steel steps exposed to PyTorch autograd.

    Calling the rollout with the start ``joint_q`` and ``joint_qd`` and one control row per step runs
    ``steps`` solver steps and returns the trajectories of ``joint_q``, ``joint_qd`` and ``body_q``
    after each step. When an input requires a gradient, the steps run under a :class:`warp.Tape`, and
    the PyTorch backward seeds the output state gradients and runs the tape backward. A
    ``SolverSteel`` built with ``differentiable=True`` gives the gradients; any solver runs the
    forward when no input requires a gradient, which also gives a finite-difference reference.

    Inputs are float32 tensors on the model device. Each input row is read through a zero-copy
    :func:`warp.from_torch` view and copied on the device into the window's own states and controls;
    the outputs and input gradients are device copies of the window buffers made through
    :func:`warp.to_torch` views. Nothing passes through the host. The inputs set the articulated
    bodies only; bodies outside every articulation start from the model's ``body_q`` and ``body_qd``.

    Collision runs outside the tape before each step (contact activation is not differentiated), as
    the Steel differentiable step requires. The window owns its states, controls and tape, so one
    window holds at most one forward that is still waiting for its backward: a second call
    invalidates the first, whose backward then raises. Chain several windows that share one solver for
    a longer horizon, or a closed loop with a PyTorch policy between one-step windows; their forward
    and backward run in the same order as one tape over the whole horizon.

    After each backward, the window zeros the gradients of every array its tape recorded, including
    model parameter arrays. Read model parameter gradients in ``on_backward``, which runs after the tape
    backward and before that zeroing.

    Args:
        model: The model; build it with ``requires_grad=True`` for gradients.
        solver: The solver; ``SolverSteel(model, differentiable=True, ...)`` for gradients.
        steps: Number of steps in the window.
        dt: Step size [s].
        pipeline: Collision pipeline run before each step, or ``None`` for no contacts.
        contacts: Contact buffer for ``pipeline``; ``None`` allocates one with ``pipeline.contacts()``.
        control_field: Name of the :class:`~newton.Control` array that the ``controls`` input fills,
            such as ``"joint_target_q"`` or ``"joint_f"``.
        base_control: Control whose other arrays every step uses; ``None`` uses the model defaults.
        on_backward: Optional callable that receives the :class:`warp.Tape` after its backward pass.

    Example:

    .. code-block:: python

        rollout = steel.TorchRollout(model, solver, steps=16, dt=1.0 / 120.0, pipeline=pipeline)
        q_traj, qd_traj, body_q_traj = rollout(q0, qd0, targets)  # targets: [16, joint_coord_count]
        loss = body_q_traj[:, 0, 0].sum()
        loss.backward()  # gradients in q0.grad, qd0.grad, targets.grad

    .. experimental::

        The torch bridge may change without prior notice.
    """

    def __init__(
        self,
        model: Model,
        solver: Any,
        steps: int,
        dt: float,
        *,
        pipeline: Any | None = None,
        contacts: Contacts | None = None,
        control_field: str = "joint_target_q",
        base_control: Control | None = None,
        on_backward: Callable[[wp.Tape], None] | None = None,
    ):
        self._torch = _import_torch()
        self._function = _rollout_function()
        if steps < 1:
            raise ValueError("TorchRollout requires steps >= 1")
        self.model = model
        self.solver = solver
        self.steps = int(steps)
        self.dt = float(dt)
        self.pipeline = pipeline
        if contacts is None and pipeline is not None:
            contacts = pipeline.contacts()
        self.contacts = contacts
        self.control_field = control_field
        self.on_backward = on_backward
        requires_grad = model.requires_grad
        self.states: list[State] = [model.state(requires_grad=requires_grad) for _ in range(self.steps + 1)]
        self.controls: list[Control] = [model.control(requires_grad=requires_grad) for _ in range(self.steps)]
        if base_control is not None:
            for control in self.controls:
                _copy_control(control, base_control)
        field = getattr(self.controls[0], control_field, None)
        if not isinstance(field, wp.array):
            raise ValueError(f"Control has no array named {control_field!r}")
        self._tape: wp.Tape | None = None
        self._generation = 0
        self._pending = False

    def __call__(
        self, joint_q: torch.Tensor, joint_qd: torch.Tensor, controls: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the window and return the ``joint_q``, ``joint_qd`` and ``body_q`` trajectories.

        Args:
            joint_q: Start joint coordinates, shape ``(joint_coord_count,)``.
            joint_qd: Start joint velocities, shape ``(joint_dof_count,)``.
            controls: One row of ``control_field`` per step, shape ``(steps, *field_shape)``, where
                ``field_shape`` is the shape :func:`warp.to_torch` gives that control array.

        Returns:
            ``(joint_q, joint_qd, body_q)`` after each step, with shapes ``(steps, joint_coord_count)``,
            ``(steps, joint_dof_count)`` and ``(steps, body_count, 7)``.
        """
        return self._function.apply(self, joint_q, joint_qd, controls)

    # ------------------------------------------------------------------ internals

    def _check(self, name: str, tensor: torch.Tensor, shape: Sequence[int]):
        torch = self._torch
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if tensor.dtype != torch.float32:
            raise TypeError(f"{name} must be float32, got {tensor.dtype}")
        if wp.get_device(wp.device_from_torch(tensor.device)) != wp.get_device(self.model.device):
            raise ValueError(f"{name} is on {tensor.device}, but the model is on {self.model.device}")
        if tuple(tensor.shape) != tuple(shape):
            raise ValueError(f"{name} must have shape {tuple(shape)}, got {tuple(tensor.shape)}")

    def _field_shape(self) -> tuple[int, ...]:
        return tuple(wp.to_torch(getattr(self.controls[0], self.control_field), requires_grad=False).shape)

    def _stream(self):
        device = wp.get_device(self.model.device)
        if device.is_cuda:
            return wp.ScopedStream(wp.stream_from_torch(self._torch.cuda.current_stream(device.ordinal)))
        return _NullContext()

    def _forward(self, joint_q, joint_qd, controls, need_tape: bool) -> int:
        model = self.model
        self._check("joint_q", joint_q, (model.joint_coord_count,))
        self._check("joint_qd", joint_qd, (model.joint_dof_count,))
        self._check("controls", controls, (self.steps, *self._field_shape()))
        self._generation += 1
        self._pending = need_tape
        self._tape = wp.Tape() if need_tape else None
        with self._stream():
            start = self.states[0]
            wp.copy(start.joint_q, wp.from_torch(joint_q.detach().contiguous(), requires_grad=False))
            wp.copy(start.joint_qd, wp.from_torch(joint_qd.detach().contiguous(), requires_grad=False))
            eval_fk(model, start.joint_q, start.joint_qd, start)
            notify = getattr(self.solver, "notify_state_changed", None)
            if notify is not None:
                notify(start)
            rows = controls.detach().contiguous()
            for k, control in enumerate(self.controls):
                field = getattr(control, self.control_field)
                wp.copy(field, wp.from_torch(rows[k], dtype=field.dtype, requires_grad=False))
            for k in range(self.steps):
                if self.pipeline is not None:
                    self.pipeline.collide(self.states[k], self.contacts)
                if self._tape is not None:
                    with self._tape:
                        self.solver.step(self.states[k], self.states[k + 1], self.controls[k], self.contacts, self.dt)
                else:
                    self.solver.step(self.states[k], self.states[k + 1], self.controls[k], self.contacts, self.dt)
        return self._generation

    def _outputs(self):
        torch = self._torch
        with self._stream():
            outputs = tuple(
                torch.stack([wp.to_torch(getattr(state, name), requires_grad=False) for state in self.states[1:]])
                for name in ("joint_q", "joint_qd", "body_q")
            )
        return outputs

    def _backward(self, generation: int, grad_q, grad_qd, grad_body_q):
        torch = self._torch
        if generation != self._generation or not self._pending or self._tape is None:
            raise RuntimeError(
                "TorchRollout backward needs the window's latest forward with a tape; a later call to the same "
                "window overwrote its buffers, or its backward already ran (retain_graph is not supported)"
            )
        tape = self._tape
        with self._stream():
            for k, state in enumerate(self.states[1:]):
                for name, grad in (("joint_q", grad_q), ("joint_qd", grad_qd), ("body_q", grad_body_q)):
                    if grad is None:
                        continue
                    array = getattr(state, name)
                    if array.grad is None:
                        raise RuntimeError(f"state.{name} has no gradient; build the model with requires_grad=True")
                    seed = wp.from_torch(grad[k].detach().to(torch.float32).contiguous(), dtype=array.dtype)
                    wp.copy(array.grad, seed)
            tape.backward()
            if self.on_backward is not None:
                self.on_backward(tape)
            start = self.states[0]
            grad_joint_q = _grad_copy(start.joint_q, torch)
            grad_joint_qd = _grad_copy(start.joint_qd, torch)
            grad_controls = torch.stack(
                [_grad_copy(getattr(control, self.control_field), torch) for control in self.controls]
            )
            tape.zero()
            # tape.zero() clears the arrays the step launches recorded; also clear the window inputs read
            # out above, so the next backward starts from zero whichever solver filled them.
            for array in (start.joint_q, start.joint_qd, start.body_q, start.body_qd):
                if array is not None and array.grad is not None:
                    array.grad.zero_()
            for control in self.controls:
                field = getattr(control, self.control_field)
                if field.grad is not None:
                    field.grad.zero_()
        self._pending = False
        self._tape = None
        return grad_joint_q, grad_joint_qd, grad_controls


class _NullContext:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _grad_copy(array: wp.array, torch):
    if array.grad is None:
        return torch.zeros_like(wp.to_torch(array, requires_grad=False))
    return wp.to_torch(array.grad, requires_grad=False).clone()


def _copy_control(dst: Control, src: Control):
    for name, value in vars(src).items():
        target = getattr(dst, name, None)
        if isinstance(value, wp.array) and isinstance(target, wp.array) and target.shape == value.shape:
            wp.copy(target, value)


__all__ = ["TorchRollout"]
