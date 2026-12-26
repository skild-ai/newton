# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Checkpointed (recomputed) backward for taped :class:`~newton.solvers.SolverSteel` rollouts."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import warp as wp

if TYPE_CHECKING:
    from ...sim.collide import CollisionPipeline
    from ...sim.contacts import Contacts
    from ...sim.control import Control
    from ...sim.state import State
    from .solver_steel import SolverSteel

_BUFFERS = "_steel_differentiable_buffers"


def _active_tape():
    return wp._src.context.runtime.tape


def _state_grads(state: State) -> list[wp.array]:
    grads = []
    for value in state.__dict__.values():
        if isinstance(value, wp.array) and value.requires_grad and value.grad is not None:
            grads.append(value.grad)
    return grads


def _zero_grads(state: State) -> None:
    for grad in _state_grads(state):
        grad.zero_()


def _buffer_grads(buffers) -> list[wp.array]:
    """The gradients of one differentiable step's pooled buffers and of its contact set's pooled buffers."""
    pools = [buffers.gradients]
    contacts = getattr(buffers, "contacts", None)
    if contacts is not None:
        pools.append(contacts.gradients)
    return [array.grad for pool in pools for array in pool.arrays if array.grad is not None]


@wp.kernel
def _add_float32(source: wp.array[wp.float32], target: wp.array[wp.float32]):
    i = wp.tid()
    target[i] = target[i] + source[i]


def _flat_float32(array: wp.array) -> wp.array:
    if wp._src.types.type_scalar_type(array.dtype) is not wp.float32:
        raise TypeError(f"CheckpointedRollout carries float32 step gradients, not {array.dtype}")
    count = array.size * wp._src.types.type_length(array.dtype)
    return wp.array(ptr=array.ptr, dtype=wp.float32, shape=count, device=array.device)


def _add_into(target: wp.array, source: wp.array) -> None:
    flat_target, flat_source = _flat_float32(target), _flat_float32(source)
    if flat_target.shape[0]:
        wp.launch(
            _add_float32,
            dim=flat_target.shape[0],
            inputs=[flat_source],
            outputs=[flat_target],
            device=target.device,
            record_tape=False,
        )


class CheckpointedRollout:
    """A taped rollout whose backward recomputes segments from saved checkpoints.

    A full :class:`warp.Tape` over ``N`` differentiable steps keeps ``N`` sets of step buffers, so its memory grows
    linearly with the horizon. This helper keeps only the ``State`` at each segment start and a
    :class:`~newton.solvers.SolverSteel.StepHistory` of the solver's cross-step state there. :meth:`run` steps the
    rollout off the tape. :meth:`backward` goes over the segments in reverse order: it restores the segment's
    history and start ``State``, records the segment on a new tape, seeds the segment's end ``State`` with the
    adjoint of the segment that follows, and runs the tape backward. Each recomputed step repeats the forward bit
    for bit (see :meth:`~newton.solvers.SolverSteel.restore_step_history`), so the gradient is the full tape's.

    With segments of ``L`` steps, the taped buffers of at most ``L`` steps are alive at a time, plus one ``State``
    and one ``StepHistory`` per segment. The solver's anchor-history and warm-start chains (the production carry and
    the mirrored forward's seed from the previous step's final iterate), which link a taped step to the buffers of
    the taped step before it, are kept across segment boundaries: :meth:`run` keeps the buffers of the last step of
    each segment with the boundary ``State`` (on a scratch tape for the production forward), and :meth:`backward`
    carries their adjoint to the recomputed step. With such a chain, one more step's buffers are kept per segment.
    ``L`` near ``sqrt(N)`` keeps the sum small. The cost is one more forward per step; the production forward runs it
    as the default step.

    The loop runs on the host: it cannot be captured in a CUDA graph.

    Gradients reach the arrays the steps read: ``state_0``, the controls and the model parameters. As with a full
    tape, they accumulate into existing ``.grad`` arrays, so zero them before :meth:`backward` when needed.

    Nothing here runs unless the caller builds this helper; :meth:`~newton.solvers.SolverSteel.step` is unchanged.

    Args:
        solver: A solver constructed with ``differentiable=True``.
        segment_steps: Steps per recomputed segment.
        collision_pipeline: The pipeline ``collide`` uses, so its contact matching history is saved with each
            checkpoint. Defaults to the solver-owned pipeline.

    .. experimental::
    """

    def __init__(
        self,
        solver: SolverSteel,
        segment_steps: int,
        collision_pipeline: CollisionPipeline | None = None,
    ):
        if solver._differentiable_step is None:
            raise ValueError("CheckpointedRollout requires a SolverSteel constructed with differentiable=True")
        if int(segment_steps) < 1:
            raise ValueError("segment_steps must be at least 1")
        self.solver = solver
        self.segment_steps = int(segment_steps)
        self.collision_pipeline = collision_pipeline
        self._model = solver.model
        self._histories: list = []
        self._starts: list[State] = []
        self._links: list[tuple[bool, bool, bool]] = []
        self._pool: list[State] = []
        self._final: State | None = None
        self._run = None

    @property
    def final_state(self) -> State:
        """The ``State`` after the last step of :meth:`run`. Seed its ``.grad`` arrays before :meth:`backward`."""
        if self._final is None:
            raise RuntimeError("CheckpointedRollout.final_state needs a rollout from run()")
        return self._final

    @property
    def nbytes(self) -> int:
        """Bytes held by the checkpoints: the saved histories (device) and the segment start states."""
        total = sum(history.nbytes for history in self._histories)
        for state in self._starts[1:]:
            for value in state.__dict__.values():
                if isinstance(value, wp.array):
                    total += value.capacity * (2 if value.grad is not None else 1)
        return total

    def _state(self) -> State:
        return self._model.state(requires_grad=True)

    def _chain_links(self, state: State) -> tuple[bool, bool, bool]:
        """Which chains link the step after ``state`` to the buffers of the step that wrote ``state``: the anchor
        history, the production warm-start carry and the mirrored warm-start iterate."""
        plan = self.solver._differentiable_step
        buffers = getattr(state, _BUFFERS, None)
        contacts = getattr(buffers, "contacts", None) if buffers is not None and buffers.owner is plan else None
        mirrored = contacts is not None and plan._ws_prev_impulses is contacts.impulses[-1]
        return plan._patch_history_buffers is not None, plan._carry_buffers is not None, mirrored

    def _keeps_chain(self) -> bool:
        """Whether an untaped boundary step must run on a scratch tape to keep the buffers a chain links to."""
        plan = self.solver._differentiable_step
        if not plan.production_forward:
            # The mirrored forward keeps its buffers on the output State on every step, taped or not.
            return False
        anchors = self.solver._friction_anchors_enabled and plan._patch_history_chain
        carry = plan.production_sweeps and self.solver._contact_warmstart
        return anchors or carry

    def run(
        self,
        state_0: State,
        steps: int,
        dt: float,
        control: Control | Callable[[int], Control | None] | None = None,
        collide: Callable[[int, State], Contacts | None] | None = None,
        observe: Callable[[int, State], None] | None = None,
    ) -> State:
        """Step the rollout off the tape and save a checkpoint at each segment start.

        Args:
            state_0: The initial ``State``; it is read, not written. Its gradient is written by :meth:`backward`.
            steps: Number of solver steps.
            dt: Step size passed to :meth:`~newton.solvers.SolverSteel.step`.
            control: One ``Control`` for every step, or ``control(k)`` returning the control of step ``k``.
            collide: ``collide(k, state)`` returns the contacts of step ``k`` for the ``State`` it reads. It is
                called off the tape, here and again in :meth:`backward`, and must give the same contacts both times
                (collide into the same ``Contacts`` buffer with the pipeline passed to the constructor).
            observe: ``observe(k, state)`` is called after step ``k`` with the ``State`` it wrote, here off the tape
                and in :meth:`backward` on the tape. Use it to write per-step loss terms, for example into an array
                indexed by ``k``, and seed their ``.grad`` before :meth:`backward`. It runs twice for each step, so
                read the terms after :meth:`run`: an accumulated term doubles in :meth:`backward` (its gradient
                does not change).

        Returns:
            :attr:`final_state`.
        """
        if _active_tape() is not None:
            raise RuntimeError("CheckpointedRollout.run must be called outside a wp.Tape; it records its own tapes")
        steps = int(steps)
        if steps < 1:
            raise ValueError("steps must be at least 1")
        solver = self.solver
        length = self.segment_steps
        segments = -(-steps // length)
        while len(self._pool) < min(length, steps) - 1:
            self._pool.append(self._state())
        while len(self._histories) < segments:
            self._histories.append(solver.step_history(self.collision_pipeline))
        if self._final is None:
            self._final = self._state()
        # Segment s starts at step s * length; its start State is state_0 for s = 0 and a kept State otherwise.
        while len(self._starts) < segments:
            self._starts.append(self._state())
        self._starts = self._starts[:segments]
        self._starts[0] = state_0
        self._links = [(False, False, False)] * segments
        keep_chain = self._keeps_chain()
        self._run = (steps, dt, control, collide, observe)

        for s in range(segments):
            start = s * length
            stop = min(start + length, steps)
            solver.save_step_history(self._histories[s], self._starts[s])
            state_in = self._starts[s]
            for k in range(start, stop):
                last = k == stop - 1
                state_out = (
                    (self._starts[s + 1] if s + 1 < segments else self._final) if last else self._pool[k - start]
                )
                boundary = last and s + 1 < segments
                # On a scratch tape, the production forward keeps this step's buffers with the boundary State, so the
                # next segment's first recomputed step links to them as the full tape's would.
                self._step(k, state_in, state_out, wp.Tape() if boundary and keep_chain else None)
                if boundary:
                    self._links[s + 1] = self._chain_links(state_out)
                state_in = state_out
        return self._final

    def _step(self, k: int, state_in: State, state_out: State, tape: wp.Tape | None) -> None:
        _, dt, control, collide, observe = self._run
        contacts = collide(k, state_in) if collide is not None else None
        step_control = control(k) if callable(control) else control
        if tape is None:
            self.solver.step(state_in, state_out, step_control, contacts, dt)
            if observe is not None:
                observe(k, state_out)
            return
        with tape:
            self.solver.step(state_in, state_out, step_control, contacts, dt)
            if observe is not None:
                observe(k, state_out)

    def backward(self) -> None:
        """Propagate the ``.grad`` of :attr:`final_state` (and of any ``observe`` outputs) back to ``state_0``.

        Restores each segment's checkpoint, so the solver's cross-step state afterwards is the one at the start of
        the rollout, not the one after it. Call :meth:`run` again before the next :meth:`backward`.
        """
        if self._run is None:
            raise RuntimeError("CheckpointedRollout.backward needs a rollout from run()")
        if _active_tape() is not None:
            raise RuntimeError("CheckpointedRollout.backward must be called outside a wp.Tape")
        solver = self.solver
        plan = solver._differentiable_step
        steps = self._run[0]
        length = self.segment_steps
        segments = len(self._starts)
        for s in reversed(range(segments)):
            start = s * length
            stop = min(start + length, steps)
            end_state = self._starts[s + 1] if s + 1 < segments else self._final
            solver.restore_step_history(self._histories[s], state=self._starts[s])
            links = self._links[s]
            kept = getattr(self._starts[s], _BUFFERS, None) if s > 0 else None
            if kept is not None and kept.owner is plan:
                # Link the first recomputed step to the last step of the segment before, as run() left it.
                plan._patch_history_buffers = kept if links[0] else None
                plan._carry_buffers = kept if links[1] else None
                if links[2]:
                    # The mirrored warm start reads the previous step's final iterate on the tape, not the restored
                    # copy as a constant (restore_step_history drops the reference), so its adjoint crosses the
                    # boundary as the full tape's does.
                    plan._ws_prev_impulses = kept.contacts.impulses[-1]
            else:
                plan._patch_history_buffers = None
                plan._carry_buffers = None
            # The adjoint the next segment left on the end State's step buffers, which the recompute zeroes.
            end_buffers = getattr(end_state, _BUFFERS, None)
            carried = (
                [wp.clone(grad) for grad in _buffer_grads(end_buffers)]
                if end_buffers is not None and end_buffers.owner is plan and s + 1 < segments
                else None
            )
            for state in self._pool:
                _zero_grads(state)
            if s > 0:
                _zero_grads(self._starts[s])
            tape = wp.Tape()
            state_in = self._starts[s]
            for k in range(start, stop):
                state_out = end_state if k == stop - 1 else self._pool[k - start]
                self._step(k, state_in, state_out, tape)
                state_in = state_out
            if carried is not None:
                end_buffers = getattr(end_state, _BUFFERS)
                for grad, value in zip(_buffer_grads(end_buffers), carried, strict=True):
                    _add_into(grad, value)
            tape.backward()
            del tape
            if s + 1 < segments:
                # The boundary buffers have passed their adjoint on; the next segment is done.
                end_state.__dict__.pop(_BUFFERS, None)
        # The recompute of the first segment left the solver after it; return to the rollout's start.
        solver.restore_step_history(self._histories[0], state=self._starts[0])
        plan._patch_history_buffers = None
        plan._carry_buffers = None
