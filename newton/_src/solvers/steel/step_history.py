# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Saved cross-step state of a :class:`~newton.solvers.SolverSteel` and its contact matcher."""

from __future__ import annotations

import weakref
from collections.abc import Callable
from operator import attrgetter
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import warp as wp

from ...core.reset import reset_world_selected
from .friction_patches import _CARRIED_HISTORY_FIELDS, WARP_DETERMINISM_OFF
from .kernels import publish_fk_id_source
from .step_history_worlds import (
    MERGE_KEPT_PATCHES,
    MERGE_OTHER_COLOR_STEP,
    MERGE_OTHER_CONTACTS,
    MERGE_OVERFLOW,
    WorldLayout,
    WorldMerge,
)

if TYPE_CHECKING:
    from ...sim.collide import CollisionPipeline
    from ...sim.contacts import Contacts
    from ...sim.state import State
    from .solver_steel import SolverSteel

wp.set_module_options(WARP_DETERMINISM_OFF)

# Element kinds of a history buffer's leading axis; a masked restore splits the first group by world.
_ROWS_WORLD = "world"
_ROWS_ARTICULATION = "articulation"
_ROWS_BODY = "body"
_ROWS_JOINT = "joint"
_ROWS_LOCAL = "local"
_ROWS_DOF = "dof"
_ROWS_COORD = "coord"
_ROWS_CONNECT = "connect"
_ROWS_SHARED = "shared"
# A solver-wide tag that names the caller's State object rather than a world's data.
_ROWS_TAG = "tag"
_ROWS_CONTACT = "contact"
_WORLD_ROWS = (
    _ROWS_WORLD,
    _ROWS_ARTICULATION,
    _ROWS_BODY,
    _ROWS_JOINT,
    _ROWS_LOCAL,
    _ROWS_DOF,
    _ROWS_COORD,
    _ROWS_CONNECT,
)

# Buffers that name a contact frame, contact buffer, step or State and are compared only with each other.
_TAG_BUFFERS = frozenset(
    {
        "warm_start.history_generation",
        "warm_start.history_stream",
        "sleeping.step_stamp",
        "sleeping.contact_force_history_step",
        "sleeping.contact_force_history_generation",
        "sleeping.contact_force_history_stream",
        "kinematics.published_token",
        "contact_matcher.prev_frame",
    }
)

# Restored by _restore_kinematics for the State the restore targets, in a full and a masked restore alike.
_KINEMATICS_SOURCE = ("kinematics.valid", "kinematics.published_token")

_KEY_SENTINEL = wp.constant(wp.int64(0x7FFFFFFFFFFFFFFF))


class _Field:
    """One history buffer: how to find the live array, where it is saved and how a masked restore splits it."""

    def __init__(
        self, name: str, live: Callable[[SolverSteel], wp.array], rows: str, capacity: int | None, array: wp.array
    ):
        self.name = name
        self.live = live
        self.rows = rows
        shape = tuple(array.shape)
        if capacity is not None:
            # A growable virtual-memory buffer is saved at the capacity it can grow to.
            shape = (capacity, *shape[1:])
        self.storage = wp.empty(shape, dtype=array.dtype, device=array.device)
        self.saved_rows = 0


class StepHistory:
    """The cross-step state of a :class:`~newton.solvers.SolverSteel`, saved and restored on the device.

    Allocate it with :meth:`~newton.solvers.SolverSteel.step_history` and fill it with
    :meth:`~newton.solvers.SolverSteel.save_step_history`; :meth:`~newton.solvers.SolverSteel.restore_step_history`
    writes it back. The buffers are those of the features the solver was constructed with, so the set is fixed
    for the solver's lifetime; :attr:`buffer_names` lists it.

    .. experimental::
    """

    class Mismatch(NamedTuple):
        """How a live buffer differs from its saved contents."""

        count: int
        """Number of scalar components whose bits differ; a changed row count counts every component."""
        max_abs: float
        """Largest absolute difference of those components (``inf`` when one side is NaN or rows differ)."""

    def __init__(self, solver: SolverSteel, collision_pipeline: CollisionPipeline | None = None):
        # Getters take the solver, so a history does not keep the solver alive.
        self._solver = weakref.ref(solver)
        buffers = list(_history_buffers(solver))
        matcher = collision_pipeline._contact_matcher if collision_pipeline is not None else None
        if matcher is not None:
            buffers += [(name, live, _ROWS_CONTACT, None) for name, live in _matcher_buffers(matcher)]
        self._fields = []
        seen = set()
        for name, live, rows, capacity in buffers:
            array = live(solver)
            if not isinstance(array, wp.array):
                raise TypeError(f"Step history buffer {name} is {type(array).__name__}, not a wp.array.")
            if array.size and array.ptr not in seen:
                seen.add(array.ptr)
                self._fields.append(_Field(name, live, rows, capacity, array))
        self._matcher = matcher
        self._row_world = _row_worlds(solver, self._fields)
        self._host_parity = any(field.name.startswith("mass_factor.H_set") for field in self._fields)
        # With reuse_kinematics: the token of the State the last save was given, on the device so a captured restore
        # reads the latest save's, and the mask a full restore uses.
        self._kinematics_source = None
        self._all_worlds = None
        if solver._reuse_kinematics_enabled:
            device = solver.model.device
            self._kinematics_source = wp.zeros(1, dtype=wp.int32, device=device)
            self._all_worlds = wp.ones(int(solver.model.world_count) + 1, dtype=wp.bool, device=device)
        self._buffer_index = 0
        self._saved = False
        # World layout and scratch copies of the live contact buffers, allocated by the first world_source restore.
        self._layout = None
        self._scratch: dict[str, wp.array] = {}
        self._merge_buffers: dict[str, wp.array] = {}

    @property
    def buffer_names(self) -> tuple[str, ...]:
        """Names of the saved buffers, in save order."""
        return tuple(field.name for field in self._fields)

    @property
    def tag_names(self) -> frozenset[str]:
        """Buffers that name a contact frame, contact buffer, step or ``State`` rather than holding physical state.

        They are restored as saved and only compared with each other, so two runs that reach the same physical
        state can hold different tags.
        """
        return frozenset(name for name in self.buffer_names if name in _TAG_BUFFERS)

    @property
    def buffers(self) -> dict[str, wp.array]:
        """The saved contents of each buffer, by name.

        The arrays are views of this history's device storage, cut to the rows of the last save; the next save
        overwrites them. Read them; writing them changes what a restore writes back.
        """
        if not self._saved:
            raise RuntimeError("StepHistory.buffers needs a history filled by save_step_history.")
        return {field.name: field.storage[: field.saved_rows] for field in self._fields}

    @property
    def nbytes(self) -> int:
        """Device bytes this history holds."""
        return sum(field.storage.size * wp.types.type_size_in_bytes(field.storage.dtype) for field in self._fields)

    @property
    def world_maskable(self) -> bool:
        """Whether every buffer splits by world, so a restore accepts a ``world_mask`` or a ``world_source``.

        Contact history splits by world when the history holds the contact matcher of a pipeline that sorts its
        contacts and the friction-patch history is the full one; sleep state, mass factors kept between refreshes
        and rod material history do not.
        """
        for field in self._fields:
            if field.rows == _ROWS_SHARED and field.name not in _SOLVER_WIDE_BUFFERS:
                return False
        if any(field.rows == _ROWS_CONTACT for field in self._fields):
            solver = self._solver()
            if self._matcher is None or self._matcher.orders_by_keys or solver is None:
                return False
            patches = solver._friction_patches if solver._friction_anchors_enabled else None
            if patches is not None and (patches._vmm_enabled or patches.compact):
                return False
        return True

    def _owner(self, solver: SolverSteel) -> None:
        if self._solver() is not solver:
            raise ValueError("This StepHistory belongs to another SolverSteel.")

    def _save(self, solver: SolverSteel, state: State | None) -> None:
        self._owner(solver)
        self._check_capture(solver, "save_step_history")
        if self._kinematics_source is not None:
            source = solver._fk_id_state_token(_require_state(state, "save_step_history"))
            wp.launch(
                publish_fk_id_source,
                dim=1,
                inputs=[source],
                outputs=[self._kinematics_source],
                device=solver.model.device,
            )
        for field in self._fields:
            live = field.live(solver)
            count = live.shape[0]
            wp.copy(field.storage, live, count=live.size)
            field.saved_rows = count
        self._buffer_index = solver._buffer_index
        self._saved = True

    def _restore(self, solver: SolverSteel, world_mask: wp.array[wp.bool] | None, state: State | None) -> None:
        self._owner(solver)
        if not self._saved:
            raise RuntimeError("restore_step_history needs a history filled by save_step_history.")
        self._check_capture(solver, "restore_step_history")
        target = 0
        if self._kinematics_source is not None:
            target = solver._fk_id_state_token(_require_state(state, "restore_step_history"))
        patch_chain = solver._differentiable_step is not None and solver._friction_anchors_enabled
        if patch_chain and solver.model.device.is_capturing:
            # The host breaks the differentiable patch history chain below, which a graph replay cannot repeat.
            raise RuntimeError("restore_step_history cannot be captured with differentiable friction anchors.")
        if world_mask is not None:
            shared = [field.name for field in self._fields if field.rows not in (*_WORLD_ROWS, _ROWS_TAG)]
            if shared and all(
                field.rows != _ROWS_SHARED or field.name in _SOLVER_WIDE_BUFFERS for field in self._fields
            ):
                # Contact history merges per world: the selected worlds take their own saved history.
                if solver.model.device.is_capturing:
                    raise RuntimeError(
                        "A masked restore of contact history checks the worlds on the host; do not capture it."
                    )
                selected = world_mask.numpy()
                if selected[-1]:
                    raise ValueError("A masked restore of contact history cannot select the global entry.")
                source = np.where(selected[:-1], np.arange(selected.shape[0] - 1), -1)
                self._restore_worlds(solver, source, state)
                return
            if shared:
                raise ValueError(f"A masked restore needs world-local history; these buffers are shared: {shared}")
            for field, row_world in zip(self._fields, self._row_world, strict=True):
                if row_world is None or field.name in _KINEMATICS_SOURCE:
                    continue
                live = field.live(solver)
                rows = live.shape[0]
                row_bytes = live.size * wp.types.type_size_in_bytes(live.dtype) // rows
                device = live.device
                src = wp.array(ptr=field.storage.ptr, dtype=wp.uint8, shape=(rows, row_bytes), device=device)
                dst = wp.array(ptr=live.ptr, dtype=wp.uint8, shape=(rows, row_bytes), device=device)
                wp.launch(
                    _restore_selected_rows,
                    dim=(rows, row_bytes),
                    inputs=[src, row_world, world_mask, int(solver.model.world_count)],
                    outputs=[dst],
                    device=device,
                )
        else:
            self._restore_all(solver)
        if self._kinematics_source is not None:
            self._restore_kinematics(solver, self._all_worlds if world_mask is None else world_mask, target)
        if solver._local_joints is not None:
            solver._local_joints._build_split(solver)
            solver._local_joints._build_runs()
        solver._buffer_index = self._buffer_index
        solver._coupling_history_snapshot_pending = False
        solver._coupling_history_restore_pending = False
        if patch_chain:
            # The restored patch history is constant to the tape, as after an untaped step.
            solver._differentiable_step._patch_history_buffers = None

    def _restore_worlds(self, solver: SolverSteel, world_source: np.ndarray | wp.array, state: State | None) -> None:
        """Give each world ``w`` with ``world_source[w] >= 0`` the saved history of world ``world_source[w]``.

        Worlds with a negative entry and global entities keep their live history. See
        :mod:`~newton._src.solvers.steel.step_history_worlds` for how the contact history is merged.
        """
        self._owner(solver)
        if not self._saved:
            raise RuntimeError("restore_step_history needs a history filled by save_step_history.")
        if solver._differentiable_step is not None and solver._friction_anchors_enabled:
            raise ValueError("restore_step_history with world_source does not support differentiable friction anchors.")
        model = solver.model
        world_count = int(model.world_count)
        capturing = model.device.is_capturing
        target = 0
        if self._kinematics_source is not None:
            target = solver._fk_id_state_token(_require_state(state, "restore_step_history"))
        shared = [
            field.name
            for field in self._fields
            if field.rows == _ROWS_SHARED and field.name not in _SOLVER_WIDE_BUFFERS
        ]
        if shared:
            raise ValueError(f"A per-world restore cannot split these solver-wide buffers by world: {shared}")
        kinds = {field.rows for field in self._fields if field.rows in _WORLD_ROWS}
        # Buffers whose values name entities by global index move them to the target world's entities.
        kinds |= {_ENTITY_VALUES[field.name] for field in self._fields if field.name in _ENTITY_VALUES}
        kinds = sorted(kinds)
        if self._layout is None:
            if capturing:
                raise RuntimeError(
                    "Run restore_step_history with world_source once outside graph capture before capturing it; "
                    "the first restore allocates its work buffers."
                )
            self._layout = WorldLayout(solver, kinds)
        layout = self._layout
        if isinstance(world_source, wp.array) and (capturing or layout.uniform):
            # Every world pairs with every other, or the caller captures: the device array is used as is.
            if world_source.shape != (world_count,) or world_source.dtype != wp.int32:
                raise ValueError(f"world_source needs one int32 entry per world ({world_count}).")
            if not layout.uniform:
                raise RuntimeError(
                    "A captured restore with world_source needs worlds of one layout; this model's worlds differ."
                )
            device_source = world_source
        else:
            if capturing:
                raise RuntimeError("A captured restore with world_source needs world_source as a device array.")
            host = (world_source.numpy() if isinstance(world_source, wp.array) else np.asarray(world_source)).astype(
                np.int64
            )
            host = host.reshape(-1)
            if host.shape[0] != world_count:
                raise ValueError(f"world_source needs one entry per world ({world_count}), got {host.shape[0]}.")
            if np.any(host >= world_count):
                raise ValueError("world_source names a world past world_count.")
            layout.check(host, kinds)
            if not np.any(host >= 0):
                return
            device_source = wp.array(host.astype(np.int32), dtype=wp.int32, device=model.device)
        merge = WorldMerge(self, solver, layout, device_source)
        color_step = None
        if solver._propagation_color_order == "rotating" and "propagation.color_step" in self.buffer_names:
            # The color step sets every world's color walk, so a world sent back in time replays only while the
            # saved and live steps agree; the other worlds keep the live one.
            color_step = self._field("propagation.color_step")
            merge.check_color_step(color_step.storage, color_step.live(solver))
        contact = [field for field in self._fields if field.rows == _ROWS_CONTACT]
        if contact:
            merge.build_contacts(contact)
            merge.apply_contacts()
        for field in self._fields:
            if field.rows in _WORLD_ROWS and field.name not in _KINEMATICS_SOURCE:
                values = _ENTITY_VALUES.get(field.name)
                merge.copy_world_rows(
                    field.storage,
                    field.live(solver),
                    layout.kind(field.rows),
                    None if values is None else layout.kind(values),
                )
        merge.flush_world_rows()
        if contact:
            merge.adopt_saved_tags()
        if self._kinematics_source is not None:
            merge.copy_kinematics(
                self._field("kinematics.valid"),
                self._field("kinematics.published_token"),
                self._kinematics_source,
                target,
            )
        if not capturing:
            status = merge.status.numpy()
            if status[1] == MERGE_OVERFLOW:
                raise ValueError(
                    f"The merged contact frame holds {int(status[0])} contacts, past the capacity {merge.cap}; "
                    "nothing was restored."
                )
            if status[1] == MERGE_OTHER_CONTACTS:
                raise ValueError(
                    "restore_step_history with world_source needs the saved and live contact history of the same "
                    "Contacts buffer; nothing was restored."
                )
            if status[1] == MERGE_KEPT_PATCHES:
                raise ValueError(
                    "After a full reset of the contact matcher alone, a per-world restore that keeps a world would "
                    "drop that world's friction-patch history; reset the solver too or restore every world. "
                    "Nothing was restored."
                )
            if status[1] == MERGE_OTHER_COLOR_STEP:
                raise ValueError(
                    "With propagation_color_order='rotating', a per-world restore needs the saved color step "
                    f"({int(color_step.storage.numpy()[0])}) to equal the live one "
                    f"({int(color_step.live(solver).numpy()[0])}), as right after the save: it sets every world's "
                    "color walk. Restore every world instead; nothing was restored."
                )
        if solver._local_joints is not None:
            # As after a full restore: the split batches and runs follow the restored endpoints.
            solver._local_joints._build_split(solver)
            solver._local_joints._build_runs()
        solver._coupling_history_snapshot_pending = False
        solver._coupling_history_restore_pending = False

    def _restore_all(self, solver: SolverSteel) -> None:
        for field in self._fields:
            if field.name in _KINEMATICS_SOURCE:
                continue
            live = field.live(solver)
            count = min(field.saved_rows, live.shape[0])
            elements = count * (live.size // max(live.shape[0], 1))
            if elements:
                wp.copy(live, field.storage, count=elements)
        if solver._friction_anchors_enabled:
            patches = solver._friction_patches
            if patches._vmm_enabled:
                _clear_grown_patch_rows(patches, self._field("friction_patches.previous.valid").saved_rows)
            # Rows mapped after the save hold the discarded steps' bytes; the next build resets their keys and flags.
            patches._current_extent.fill_(patches._active_capacity)
            patches._previous_extent.fill_(patches._active_capacity)

    def _restore_kinematics(self, solver: SolverSteel, world_mask: wp.array[wp.bool], target: int) -> None:
        """Carry the selected worlds' saved kinematics and the others' live ones into the ``target`` State token."""
        valid, token = self._field("kinematics.valid"), self._field("kinematics.published_token")
        wp.launch(
            _restore_kinematics_source,
            dim=valid.saved_rows,
            inputs=[
                valid.storage,
                token.storage,
                self._kinematics_source,
                token.live(solver),
                target,
                self._row_world[self._fields.index(valid)],
                world_mask,
                int(solver.model.world_count),
            ],
            outputs=[valid.live(solver)],
            device=solver.model.device,
        )
        wp.launch(
            publish_fk_id_source,
            dim=1,
            inputs=[target],
            outputs=[token.live(solver)],
            device=solver.model.device,
        )

    def _check_contacts(self, solver: SolverSteel, contacts: Contacts) -> None:
        if not self._saved:
            raise RuntimeError("restore_step_history needs a history filled by save_step_history.")
        # Each owner numbers the Contacts buffers it has seen from 1; 0 means the history names none.
        owners = [
            ("warm_start.history_stream", solver._ws_contact_streams),
            ("sleeping.contact_force_history_stream", solver._ws_contact_streams),
        ]
        if "contact_matcher.prev_frame" in self.buffer_names:
            owners.append(("contact_matcher.prev_frame", self._matcher._buffer_ids))
        for name, ids in owners:
            fields = [field for field in self._fields if field.name == name]
            saved = int(fields[0].storage.numpy()[0]) if fields else 0
            if saved and saved != ids.get(contacts, 0):
                raise ValueError(f"restore_step_history got another Contacts than the one {name} refers to.")

    def _check_capture(self, solver: SolverSteel, method: str) -> None:
        # The host picks which mass-matrix set a step uses, and a graph cannot replay that choice.
        if self._host_parity and solver.model.device.is_capturing:
            raise RuntimeError(f"{method} cannot be captured with double_buffer and update_mass_matrix_interval > 1.")

    def _mismatches(self, solver: SolverSteel) -> dict[str, StepHistory.Mismatch]:
        self._owner(solver)
        if not self._saved:
            raise RuntimeError("step_history_mismatches needs a history filled by save_step_history.")
        mismatches = {}
        for field in self._fields:
            live = field.live(solver)
            rows = live.shape[0]
            if field.rows == _ROWS_CONTACT:
                # Contact rows grown or released by virtual memory past the saved count are not compared.
                rows = min(field.saved_rows, rows)
            elif field.saved_rows != rows:
                current = live.numpy()
                components = current.size // max(rows, 1)
                mismatches[field.name] = StepHistory.Mismatch(max(field.saved_rows, rows) * components, np.inf)
                continue
            mismatch = _compare(field.storage.numpy()[:rows], live.numpy()[:rows])
            if mismatch.count:
                mismatches[field.name] = mismatch
        return mismatches

    def _field(self, name: str) -> _Field:
        return next(field for field in self._fields if field.name == name)


def _compare(saved: np.ndarray, current: np.ndarray) -> StepHistory.Mismatch:
    """Compare two host copies bit for bit per scalar component (per element for structured types)."""
    saved, current = np.ascontiguousarray(saved), np.ascontiguousarray(current)
    if saved.dtype.kind not in "biuf":
        raw = np.dtype((np.void, saved.dtype.itemsize))
        count = int(np.count_nonzero(saved.view(raw) != current.view(raw)))
        return StepHistory.Mismatch(count, np.inf if count else 0.0)
    unsigned = np.dtype(f"u{saved.dtype.itemsize}")
    differ = saved.view(unsigned) != current.view(unsigned)
    count = int(np.count_nonzero(differ))
    if not count:
        return StepHistory.Mismatch(0, 0.0)
    # Exact integer differences: 64-bit integers do not fit a float64 mantissa.
    wide = np.float64 if saved.dtype.kind == "f" else (np.int64 if saved.dtype.itemsize < 8 else object)
    delta = np.abs(saved[differ].astype(wide) - current[differ].astype(wide)).astype(np.float64)
    return StepHistory.Mismatch(count, float(np.nan_to_num(delta, nan=np.inf).max()))


def _history_buffers(solver: SolverSteel):
    """Yield ``(name, live array getter, rows kind, saved capacity)`` for every cross-step buffer of ``solver``.

    Each buffer is looked up by its exact attribute path under the options that allocate it, so a renamed or
    missing buffer raises when the history is allocated.
    """
    model = solver.model
    if model.articulation_count:
        yield "mass_update_phase", attrgetter("_mass_update_phase"), _ROWS_ARTICULATION, None
        yield "mass_update_requested", attrgetter("_mass_update_requested"), _ROWS_ARTICULATION, None
    for name, kind in (
        ("slot_arts", _ROWS_ARTICULATION),
        ("slot_bodies", _ROWS_BODY),
        ("constraint_art_active", _ROWS_ARTICULATION),
        ("dynamics_joint_active", _ROWS_JOINT),
        ("dynamics_dof_active", _ROWS_DOF),
    ):
        yield f"membership.{name}", attrgetter(f"_{name}"), kind, None
    if solver._slot_limit_q_index is not None:
        yield "membership.limit_q_index", attrgetter("_slot_limit_q_index"), _ROWS_DOF, None
    if solver._sleeping is not None:
        yield "membership.active_art", attrgetter("_dynamics_art_active"), _ROWS_ARTICULATION, None
        yield "membership.active_body", attrgetter("_dynamics_body_active"), _ROWS_BODY, None
        yield "membership.art_mask", attrgetter("_dynamics_art_mask"), _ROWS_ARTICULATION, None
    if solver._local_joints is not None:
        for name in ("parents", "children", "attached"):
            yield f"local_d6.{name}", attrgetter(f"_local_joints.{name}"), _ROWS_JOINT, None
        yield "local_d6.accumulated", attrgetter("_local_joints.accumulated"), _ROWS_LOCAL, None
    if solver._contact_warmstart and solver._world_count:
        if solver._support_warmstart_active:
            yield "warm_start.prev_support_impulses", attrgetter("_ws_prev_support_impulses"), _ROWS_CONTACT, None
        # Membership edits use the last contact owners to invalidate stale warm starts.
        for name in ("contact_art_a", "contact_art_b"):
            yield f"warm_start.{name}", attrgetter(f"_{name}"), _ROWS_CONTACT, None
        families = [""]
        if solver._mf_rows_possible:
            families.append("mf_")
        if solver._propagation_active:
            families.append("propagation_")
        for prefix in families:
            for kind in ("impulses", "row_type", "row_parent"):
                yield f"warm_start.prev_{prefix}{kind}", attrgetter(f"_ws_prev_{prefix}{kind}"), _ROWS_CONTACT, None
        for name in ("dense_slot", "mf_slot", "propagation_slot", "contact_normal"):
            yield f"warm_start.prev_{name}", attrgetter(f"_ws_prev_{name}"), _ROWS_CONTACT, None
        for name in ("dt", "generation", "stream"):
            yield f"warm_start.history_{name}", attrgetter(f"_ws_history_{name}"), _ROWS_CONTACT, None
    if solver._friction_anchors_enabled:
        patches = solver._friction_patches
        if patches.pressure:
            yield "friction_patches.body_regions", attrgetter("_friction_patches.body_regions"), _ROWS_BODY, None
        # The next step stores its current frame into the previous one, including rows it does not rebuild,
        # such as patch members and frozen pairs, so both frames are history.
        for frame in ("previous", "current"):
            for name in sorted(_CARRIED_HISTORY_FIELDS):
                capacity = None
                if patches._vmm_enabled:
                    capacity = patches.capacity * (2 if name in ("keys", "indices") else 1)
                live = attrgetter(f"_friction_patches.{frame}.{name}")
                yield f"friction_patches.{frame}.{name}", live, _ROWS_CONTACT, capacity
        yield "friction_patches.previous_q", attrgetter("_friction_patches.previous_q"), _ROWS_CONTACT, None
    if solver._sleeping is not None:
        names = _SLEEP_FIELDS
        if solver._sleeping.contact_force_history is not None:
            names += _SLEEP_CONTACT_FORCE_FIELDS
        for name in names:
            yield f"sleeping.{name}", attrgetter(f"_sleeping.{name}"), _ROWS_SHARED, None
    if solver._update_mass_matrix_interval > 1:
        for name, live in _mass_factor_buffers(solver):
            yield f"mass_factor.{name}", live, _ROWS_SHARED, None
    if solver._reuse_kinematics_enabled:
        yield "kinematics.valid", attrgetter("_fk_id_valid"), _ROWS_ARTICULATION, None
        yield "kinematics.published_token", attrgetter("_fk_id_published_token"), _ROWS_TAG, None
        for name, rows in _CARRIED_KINEMATICS:
            yield f"kinematics.{name.lstrip('_')}", attrgetter(name), rows, None
    rod = solver._rod_material
    if rod is not None and rod.has_history:
        for name in ("strain", "stress", "initialized"):
            yield f"rod.dahl_{name}", attrgetter(f"_rod_material.history.{name}"), _ROWS_SHARED, None
    if rod is not None and rod.carried:
        yield "rod.carried_q", attrgetter("_rod_material.carried_q"), _ROWS_COORD, None
        yield "rod.carried_qd", attrgetter("_rod_material.carried_qd"), _ROWS_DOF, None
        yield "rod.carried_twist", attrgetter("_rod_material.carried_twist"), _ROWS_BODY, None
    if solver._ivt_buffers is not None:
        for name in ("lag_acc", "qd_published"):
            yield f"velocity_terms.{name}", (lambda s, n=name: s._ivt_buffers[n]), _ROWS_DOF, None
    if solver._drive_saturation_active:
        # The next step's saturation test reads the constraint force of the last step, the velocity and coordinate
        # it belongs to and the velocity that step started from (the held end continues the last step's velocity
        # change).
        for name in ("held_force", "held_qd", "held_q", "start_qd"):
            yield f"drive_saturation.{name}", attrgetter(f"_drive_{name}"), _ROWS_DOF, None
    if solver._connect_count and solver._articulated_contact_response != "immediate":
        yield "propagation.connect_anchor", attrgetter("_propagation_connect_anchor"), _ROWS_CONNECT, None
        # Seeds the next step's closure rows under contact_warmstart.
        yield "propagation.connect_impulse", attrgetter("_propagation_connect_impulse"), _ROWS_CONNECT, None
    if solver._propagation_colored:
        yield "propagation.color_step", attrgetter("_color_step"), _ROWS_SHARED, None


_SLEEP_FIELDS = (
    "step_stamp",
    "valid",
    "art_awake",
    "quiet_age",
    "asleep_steps",
    "previous_root",
    "body_awake",
    "body_island",
    "step_asleep",
    "last_q",
    "last_qd",
    "last_body_q",
    "last_body_qd",
    "last_gravity",
    "changed",
    # Sleeping bodies keep their working wrench too: the step republishes it as the latched one.
    "parent_wrenches",
    "last_parent_wrenches",
    "last_parent_wrench_history_active",
)

# Latched contact forces of sleeping islands, allocated when sleep skips their constraints.
_SLEEP_CONTACT_FORCE_FIELDS = (
    "contact_force_history",
    "contact_force_history_step",
    "contact_force_history_generation",
    "contact_force_history_stream",
)

# Kinematic and inverse-dynamics terms a step publishes for the next one with ``reuse_kinematics``.
_CARRIED_KINEMATICS = (
    ("_articulation_origin", _ROWS_ARTICULATION),
    ("_body_q_com", _ROWS_BODY),
    ("_body_I_s", _ROWS_BODY),
    ("_body_v_s", _ROWS_BODY),
    ("_body_a_s", _ROWS_BODY),
    ("_body_f_s", _ROWS_BODY),
    ("_body_ft_s", _ROWS_BODY),
    ("_joint_S_s", _ROWS_DOF),
)

# Mass-factor buffers by size, and single buffers, that the solver allocates in every configuration (``None`` or
# an empty dict when unused).
_MASS_FACTOR_GROUPS = ("L", "R", "Hinv", "Linv", "ab_U", "ab_S", "ab_Dinv", "ab_diag")
_MASS_FACTOR_ARRAYS = (
    "_body_I_c",
    "_body_inertia_terms",
    "_body_I_s",
    "_diagonal_inverse_mass",
    "_fused_drive_dof_K",
    "_ab_body_I_A",
)
# The sparse factors of every topology, allocated when the sparse mass matrix is active.
_SPARSE_MASS_FACTOR_ARRAYS = ("_sparse_Linv_flat", "_sparse_mass_matrix_status", "_sparse_drive_dof_K")


def _mass_factor_buffers(solver: SolverSteel):
    """Yield the joint-space mass matrices and factors a masked refresh keeps between steps."""
    yield "factor_dt", attrgetter("_mass_factor_dt")
    groups = list(_MASS_FACTOR_GROUPS)
    if solver._H_bufs is None:
        groups.insert(0, "H")
    else:
        # Both sets of a double-buffered H, whichever one the next step selects.
        for index, buffers in enumerate(solver._H_bufs):
            for size in sorted(buffers):
                yield f"H_set{index}[{size}]", (lambda s, i=index, n=size: s._H_bufs[i][n])
    for group in groups:
        by_size = getattr(solver, f"_{group}_by_size")
        for size in sorted(by_size):
            if by_size[size] is not None and by_size[size].size:
                yield f"{group}[{size}]", (lambda s, g=group, n=size: getattr(s, f"_{g}_by_size")[n])
    for name in _MASS_FACTOR_ARRAYS:
        array = getattr(solver, name)
        if isinstance(array, wp.array) and array.size:
            yield name.lstrip("_"), attrgetter(name)
    if solver._sparse_mass_matrix_active:
        for name in _SPARSE_MASS_FACTOR_ARRAYS:
            yield name.lstrip("_"), attrgetter(name)
    if solver._closure_direct_sparse is not None:
        # The sparse closure solve's mass matrix, rebuilt only for articulations due a refresh.
        yield "closure_direct_sparse.Ha", attrgetter("_closure_direct_sparse.Ha")


# Previous-frame buffers of a contact matcher; the options that leave one unused set it to ``None``.
_MATCHER_FIELDS = (
    "_prev_sorted_keys",
    "_prev_count",
    "_prev_frame",
    "_reset_world_mask",
    "_prev_pos_world",
    "_prev_normal",
    "_prev_claim",
    "_prev_was_matched",
    "_prev_row",
    "_prev_point0",
    "_prev_point1",
    "_prev_offset_world0",
    "_prev_offset_world1",
    "_prev_separation",
    "_prev_offset0",
    "_prev_offset1",
    "_prev_recovered",
    "_prev_normal0",
    "_prev_normal1",
)


def _matcher_buffers(matcher):
    """Yield ``(name, live array getter)`` for the contact matcher's previous-frame buffers."""
    for name in _MATCHER_FIELDS:
        if getattr(matcher, name) is not None:
            yield f"contact_matcher.{name.lstrip('_')}", (lambda _solver, n=name: getattr(matcher, n))


def _row_worlds(solver: SolverSteel, fields: list[_Field]) -> list[wp.array | None]:
    """World index of each leading-axis row, ``world_count`` for global entities, per world-local field."""
    model = solver.model
    world_count = int(model.world_count)
    cache: dict[str, np.ndarray] = {}
    out = []
    for field in fields:
        if field.rows not in _WORLD_ROWS:
            out.append(None)
            continue
        if field.rows not in cache:
            cache[field.rows] = _kind_worlds(solver, field.rows)
        values = cache[field.rows]
        rows = field.live(solver).shape[0]
        padded = np.full(rows, world_count, dtype=np.int32)
        padded[: min(rows, len(values))] = values[:rows]
        out.append(wp.array(padded, dtype=wp.int32, device=model.device))
    return out


# Buffers whose values are global entity indices (or -1), by the kind of entity they name. A per-world restore
# moves a source world's entity to the target world's entity of the same rank; global entities and -1 stay.
_ENTITY_VALUES = {
    "membership.limit_q_index": _ROWS_COORD,
    "local_d6.parents": _ROWS_BODY,
    "local_d6.children": _ROWS_BODY,
    "warm_start.contact_art_a": _ROWS_ARTICULATION,
    "warm_start.contact_art_b": _ROWS_ARTICULATION,
}

# Shared buffers that hold one solver-wide value rather than per-world data; a per-world restore keeps them live.
# Under propagation_color_order="rotating" the color step sets every world's color walk, so a per-world restore
# requires the saved and live values to agree.
_SOLVER_WIDE_BUFFERS = frozenset({"propagation.color_step"})


def _kind_worlds(solver: SolverSteel, kind: str) -> np.ndarray:
    """World of each row of a world-local kind, ``world_count`` for global entities."""
    model = solver.model
    world_count = int(model.world_count)

    def canonical(world):
        world = np.asarray(world, dtype=np.int64)
        return np.where((world >= 0) & (world < world_count), world, world_count)

    if kind == _ROWS_WORLD:
        return np.arange(world_count + 1, dtype=np.int64)
    if kind == _ROWS_ARTICULATION:
        return canonical(model.articulation_world.numpy())
    if kind == _ROWS_BODY:
        return canonical(model.body_world.numpy())
    if kind in (_ROWS_JOINT, _ROWS_LOCAL, _ROWS_DOF, _ROWS_COORD):
        joint_articulation = model.joint_articulation.numpy()
        articulation_world = model.articulation_world.numpy()
        joint_world = canonical(
            np.where(
                joint_articulation >= 0,
                articulation_world[np.maximum(joint_articulation, 0)],
                model.joint_world.numpy(),
            )
        )
        if kind == _ROWS_JOINT:
            return joint_world
        if kind == _ROWS_LOCAL:
            return joint_world[solver._local_joints.joints.numpy()]
        starts = (model.joint_qd_start if kind == _ROWS_DOF else model.joint_q_start).numpy()
        return np.repeat(joint_world, np.diff(starts))
    if kind == _ROWS_CONNECT:
        return canonical(model.articulation_world.numpy()[solver._connect_art_np])
    raise AssertionError(kind)


def _kind_rank_keys(solver: SolverSteel, kind: str) -> np.ndarray | None:
    """Order of a kind's rows within their world, where it is not the row order; ``None`` otherwise.

    The ``local`` rows follow the color order of the standalone joints, which need not agree between worlds, so a
    per-world restore pairs them by the rank of their joint in its world instead.
    """
    if kind == _ROWS_LOCAL:
        return solver._local_joints.joints.numpy()
    return None


def _require_state(state: State | None, method: str) -> State:
    if state is None:
        raise ValueError(f"{method} needs state=, the State the next step reads, with reuse_kinematics.")
    return state


def _clear_grown_patch_rows(patches, saved_rows: int) -> None:
    """Invalidate patch rows a virtual-memory growth mapped after the history was saved."""
    rows = patches._active_capacity
    if rows <= saved_rows:
        return
    previous = patches.previous
    wp.launch(
        _invalidate_patch_rows,
        dim=2 * rows - 2 * saved_rows,
        inputs=[saved_rows, rows, previous.keys, previous.valid],
        device=previous.valid.device,
    )


@wp.kernel(enable_backward=False)
def _invalidate_patch_rows(saved_rows: int, rows: int, keys: wp.array[wp.int64], valid: wp.array[wp.int32]):
    i = wp.tid()
    keys[2 * saved_rows + i] = wp.int64(_KEY_SENTINEL)
    if saved_rows + i < rows:
        valid[saved_rows + i] = 0


@wp.kernel(enable_backward=False)
def _restore_selected_rows(
    saved: wp.array2d[wp.uint8],
    row_world: wp.array[wp.int32],
    world_mask: wp.array[wp.bool],
    world_count: int,
    live: wp.array2d[wp.uint8],
):
    row, byte = wp.tid()
    world = row_world[row]
    if world == world_count:
        world = -1
    if reset_world_selected(world, world_mask, world_count):
        live[row, byte] = saved[row, byte]


@wp.kernel(enable_backward=False)
def _restore_kinematics_source(
    saved_valid: wp.array[wp.int32],
    saved_token: wp.array[wp.int32],
    saved_source: wp.array[wp.int32],
    live_token: wp.array[wp.int32],
    target: int,
    row_world: wp.array[wp.int32],
    world_mask: wp.array[wp.bool],
    world_count: int,
    valid: wp.array[wp.int32],
):
    """Keep the selected worlds' saved kinematics if saved for the saved State, the others' if live for ``target``."""
    row = wp.tid()
    world = row_world[row]
    if world == world_count:
        world = -1
    if reset_world_selected(world, world_mask, world_count):
        if saved_token[0] == saved_source[0]:
            valid[row] = saved_valid[row]
        else:
            valid[row] = 0
    elif live_token[0] != target:
        valid[row] = 0
