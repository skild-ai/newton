# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Per-world restore of a :class:`~newton.solvers.SolverSteel` step history, including its contact history.

A ``world_source`` restore gives each target world ``d`` the saved history of a source world ``s``. World-local
buffers (articulation, body, DOF, coordinate, closure and world rows) copy the ``k``-th row of world ``s`` into the
``k``-th row of world ``d``; the rows of standalone (``local_d6``) joints are ranked by their joint. Two worlds pair
only if their joints of each rank match in type, axis counts, articulation, authored bodies and child candidate
trees, so a moved row means the same in the target and fits the coloring built for it. Contact history is indexed
by the rows of the previous contact frame, which the contact matcher keeps sorted by shape-pair key and which mixes
every world. The merge builds a new frame on the device: the live rows of the kept worlds and, for each target, the
saved rows of its source with their shapes and bodies moved to the target's, sorted by key. A source world's rows
keep their relative order in the target, so the target's next step sees the same rows in the same order as the
source's next step would.

Every step runs on the device from the ``world_source`` array, so the restore can be captured once its work
buffers exist. A merge that does not fit (past the contact capacity, saved and live frames of different contact
buffers, or under ``propagation_color_order="rotating"`` saved and live color steps that differ) writes nothing and
flags ``status``.

The tags of the previous frame (warm-start dt, generation and stream, and the matcher's frame) are solver-wide. The
merged frame keeps the live tags while both name a solved frame, so the kept worlds' rows stay valid. A full
``reset`` of the solver or of the matcher leaves a live tag that names no frame, under which the next step would
ignore every row; the merge then takes the saved tags, so the restored worlds replay, and discards the kept worlds'
rows that the empty tag had voided (the warm-start impulses after a solver reset; a matcher reset leaves no kept
rows), so those worlds stay cold. A matcher reset alone leaves the friction-patch history of every world in place
but no matcher rows to lay the kept worlds' patch rows out by, so a merge that keeps a world then writes nothing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import warp as wp

from .friction_patches import WARP_DETERMINISM_OFF
from .kernels import CONTACT_GENERATION_NONE

if TYPE_CHECKING:
    from .solver_steel import SolverSteel
    from .step_history import StepHistory

wp.set_module_options(WARP_DETERMINISM_OFF)

_SENTINEL = wp.constant(wp.int64(0x7FFFFFFFFFFFFFFF))
_SENTINEL_HOST = 0x7FFFFFFFFFFFFFFF

# Merge status, ``status[1]``: why the merge wrote nothing.
MERGE_OK = 0
MERGE_OVERFLOW = 1
MERGE_OTHER_CONTACTS = 2
MERGE_OTHER_COLOR_STEP = 3
MERGE_KEPT_PATCHES = 4

# Live tags that name no solved frame, ``status[3]``: the merge takes the saved tags.
_EMPTY_WARM_START = wp.constant(1)
_EMPTY_MATCHER_FRAME = wp.constant(2)

# Solver-wide tags of the previous frame. The merged frame keeps the live ones unless one is empty (see above).
_LIVE_TAGS = (
    "warm_start.history_dt",
    "warm_start.history_generation",
    "warm_start.history_stream",
    "contact_matcher.prev_frame",
)

# The gather stages every contact-row buffer in a workspace of chunks, each an array of 8-byte words that the kernels
# address with 64-bit pointers. Buffers fill a chunk in order until the next would pass this many bytes; a buffer
# larger than that takes a chunk of its own, so no restore is refused for its size.
_GATHER_CHUNK_BYTES = 2**30
# Words in one chunk: Warp arrays hold at most 2**31 - 1 elements (one buffer past 16 GiB raises before any write).
_CHUNK_WORDS_MAX = 2**31 - 1
_PATCH_FRAMES = ("friction_patches.previous.", "friction_patches.current.")


class _Ranks:
    """Entities of one kind grouped by world: ``order[start[w] + k]`` is the ``k``-th entity of world ``w``.

    Entities of a world are ranked in index order, or by ``key`` where given.
    """

    def __init__(self, world: np.ndarray, world_count: int, device, key: np.ndarray | None = None):
        world = np.asarray(world, dtype=np.int64)
        self.world = np.where((world >= 0) & (world < world_count), world, world_count)
        self.counts = np.bincount(self.world, minlength=world_count + 1)
        self.start = np.concatenate(([0], np.cumsum(self.counts)[:-1]))
        if key is None:
            self.order = np.argsort(self.world, kind="stable")
        else:
            self.order = np.lexsort((np.arange(self.world.shape[0]), np.asarray(key, dtype=np.int64), self.world))
        self.rank = np.empty_like(self.order)
        self.rank[self.order] = np.arange(self.order.shape[0]) - self.start[self.world[self.order]]
        # (world, rank, order, start) on the device; a global entity's world is ``world_count``.
        self.arrays = tuple(
            wp.array(a.astype(np.int32), dtype=wp.int32, device=device)
            for a in (self.world, self.rank, self.order, self.start)
        )


class WorldLayout:
    """The static per-world layout of a model, kept by a history for ``world_source`` restores."""

    def __init__(self, solver: SolverSteel, kinds):
        from .step_history import _kind_rank_keys, _kind_worlds  # noqa: PLC0415

        model = solver.model
        self.world_count = int(model.world_count)
        device = model.device
        self.device = device
        self.shape = _Ranks(model.shape_world.numpy(), self.world_count, device)
        self.body = _Ranks(model.body_world.numpy(), self.world_count, device)
        self.shape_body = model.shape_body.numpy()
        # Articulations by world, for the contact rows' articulation ids (warm_start.contact_art_a/b).
        self.articulation = _Ranks(model.articulation_world.numpy(), self.world_count, device)
        # Row kinds of the history's world-local buffers, plus world and joint rows; no reference to the solver is
        # kept. Local-joint rows pair by the rank of their joint, not by their color order.
        self._kinds = {
            kind: _Ranks(_kind_worlds(solver, kind), self.world_count, device, _kind_rank_keys(solver, kind))
            for kind in sorted({*kinds, "world", "joint"})
        }
        self.signature = self._signatures()
        self.joint_signature = self._joint_signatures(solver)
        counts = [ranks.counts[: self.world_count] for ranks in (self.shape, self.body, *self._kinds.values())]
        # Every pair of worlds can exchange history, so a restore from a device array needs no host check.
        self.uniform = (
            bool(
                np.all(self.signature == self.signature[0])
                and np.all(self.joint_signature == self.joint_signature[0])
                and all(np.all(c == c[0]) for c in counts)
            )
            if self.world_count
            else True
        )

        # Every kind's (world, rank, order) by entity and start by world, concatenated for the fused row copy.
        tables = [self.body, *self._kinds.values()]
        entity_offset = np.concatenate(([0], np.cumsum([t.world.shape[0] for t in tables])))
        self._table_offsets = {id(t): (int(entity_offset[i]), i * (self.world_count + 1)) for i, t in enumerate(tables)}
        self.tables = tuple(
            wp.array(np.concatenate([getattr(t, n) for t in tables]).astype(np.int32), dtype=wp.int32, device=device)
            for n in ("world", "rank", "order", "start")
        )

    def kind(self, name: str) -> _Ranks:
        return self._kinds[name]

    def offsets(self, ranks: _Ranks) -> tuple[int, int]:
        """Offsets of ``ranks`` in :attr:`tables`: of its entities, and of its world starts."""
        return self._table_offsets[id(ranks)]

    def check(self, source: np.ndarray, kinds) -> None:
        """Raise unless every target world holds the same entities as its source, in an order the merge keeps."""
        targets = np.flatnonzero(source >= 0)
        sources = source[targets]
        for name, ranks in (("shapes", self.shape), ("bodies", self.body), *((k, self.kind(k)) for k in kinds)):
            differ = ranks.counts[targets] != ranks.counts[sources]
            if np.any(differ):
                t = int(targets[np.argmax(differ)])
                raise ValueError(
                    f"world_source maps world {int(source[t])} to world {t}, which hold different numbers of {name}."
                )
        differ = self.signature[targets] != self.signature[sources]
        if np.any(differ):
            t = int(targets[np.argmax(differ)])
            raise ValueError(
                f"world_source maps world {int(source[t])} to world {t}, whose shapes sit on bodies of other ranks "
                "or are ordered differently against the global shapes and bodies."
            )
        differ = self.joint_signature[targets] != self.joint_signature[sources]
        if np.any(differ):
            t = int(targets[np.argmax(differ)])
            raise ValueError(
                f"world_source maps world {int(source[t])} to world {t}, whose joints of the same rank differ in "
                "type, axis counts, articulation, authored parent or child body, or local_d6 child candidate trees, "
                "or whose bodies differ in which ones are dynamic free bodies or share a tree."
            )

    def _signatures(self) -> np.ndarray:
        """Per world, an id of the body rank of each shape and of where the global shapes and bodies fall.

        Two worlds with the same id pair: a target shape sits on the body of its source shape's rank, and moving a
        contact key or a friction-patch pair key from the source to the target keeps its order among the keys.
        """
        ids: dict[bytes, int] = {}
        signature = np.zeros(self.world_count, dtype=np.int64)
        global_shapes = np.flatnonzero(self.shape.world == self.world_count)
        global_bodies = np.flatnonzero(self.body.world == self.world_count)
        for world in range(self.world_count):
            shapes = self.shape.order[self.shape.start[world] : self.shape.start[world] + self.shape.counts[world]]
            bodies = self.body.order[self.body.start[world] : self.body.start[world] + self.body.counts[world]]
            body = self.shape_body[shapes]
            local = (body >= 0) & (self.body.world[np.maximum(body, 0)] == world)
            # A world body by rank, a global body by index (as -2 - index), no body as -1.
            rank = np.where(body < 0, -1, np.where(local, self.body.rank[np.maximum(body, 0)], -2 - body))
            key = b"|".join(
                a.astype(np.int64).tobytes()
                for a in (rank, np.searchsorted(shapes, global_shapes), np.searchsorted(bodies, global_bodies))
            )
            signature[world] = ids.setdefault(key, len(ids))
        return signature

    def _joint_signatures(self, solver: SolverSteel) -> np.ndarray:
        """Per world, an id of the topology of its joints, keyed by joint rank.

        Two worlds with the same id pair joint by joint: the joints of each rank have the same type, linear and
        angular axis counts, coordinate and DOF counts and articulation rank, link the bodies of the same ranks, and
        are standalone (``local_d6``) joints with the same child candidate trees or not. Their history rows then mean
        the same in either world, and the coloring built for the target's authored joints holds for the moved rows.
        """
        model = solver.model
        joints = self.kind("joint")
        world = joints.world

        def code(index: np.ndarray, ranks: _Ranks, at: np.ndarray) -> np.ndarray:
            # An entity of the joint's world by rank, a global or other world's one by index (as -2 - index), none -1.
            index = np.asarray(index, dtype=np.int64)
            safe = np.clip(index, 0, max(ranks.world.shape[0] - 1, 0))
            local = (index >= 0) & (ranks.world[safe] == at) if ranks.world.shape[0] else np.zeros(index.shape, bool)
            rank = ranks.rank[safe] if ranks.world.shape[0] else np.zeros(index.shape, np.int64)
            return np.where(index < 0, -1, np.where(local, rank, -2 - index))

        count = world.shape[0]
        local = np.zeros(count, dtype=np.int64)
        candidates: dict[int, np.ndarray] = {}
        endpoints = None
        if solver._local_joints is not None:
            local[solver._local_joints.joints.numpy()] = 1
            owner = solver._body_to_articulation.numpy()
            # Per body: whether a retarget may move an endpoint onto it (a dynamic free body), and the first body of
            # its tree, so a moved endpoint lands on a body the target world's set_local_joint_endpoints accepts.
            free = solver._local_joints.free.numpy()
            body_owner = owner[: self.body.world.shape[0]].astype(np.int64)
            endpoints = (np.where(body_owner < 0, -1, free[np.maximum(body_owner, 0)]), body_owner)
            child = model.joint_child.numpy()
            for joint, trees in (solver._local_d6_child_trees or {}).items():
                choices = np.array(list(dict.fromkeys((int(owner[child[joint]]), *trees))), dtype=np.int64)
                candidates[int(joint)] = code(choices, self.articulation, np.full(choices.shape, world[joint]))
        rows = np.zeros((count, 0), dtype=np.int64)
        if count:
            columns = (
                model.joint_type.numpy(),
                *model.joint_dof_dim.numpy().reshape(count, -1).T,
                np.diff(model.joint_q_start.numpy()),
                np.diff(model.joint_qd_start.numpy()),
                code(model.joint_articulation.numpy(), self.articulation, world),
                code(model.joint_parent.numpy(), self.body, world),
                code(model.joint_child.numpy(), self.body, world),
                local,
            )
            rows = np.stack([np.asarray(c, dtype=np.int64) for c in columns], axis=1)
        ids: dict[bytes, int] = {}
        signature = np.zeros(self.world_count, dtype=np.int64)
        for w in range(self.world_count):
            members = joints.order[joints.start[w] : joints.start[w] + joints.counts[w]]
            parts = [[members.shape[0]], rows[members].reshape(-1)]
            if endpoints is not None:
                bodies = self.body.order[self.body.start[w] : self.body.start[w] + self.body.counts[w]]
                owners = endpoints[1][bodies]
                # The rank of the first world body in each body's tree, -1 without a tree.
                _, first, tree = np.unique(owners, return_index=True, return_inverse=True)
                leader = np.where(owners < 0, -1, first[tree.reshape(-1)])
                parts.append([bodies.shape[0], *endpoints[0][bodies], *leader])
            for k, joint in enumerate(members.tolist()):
                if joint in candidates:
                    parts.append([k, candidates[joint].shape[0], *candidates[joint]])
            signature[w] = ids.setdefault(np.concatenate(parts).astype(np.int64).tobytes(), len(ids))
        return signature


def _units(array: wp.array) -> tuple[int, int]:
    """(unit size in bytes, units per row) of a buffer's rows: 4-byte words where they fit, bytes otherwise."""
    row_bytes = array.size * wp.types.type_size_in_bytes(array.dtype) // max(array.shape[0], 1)
    if row_bytes % 4 == 0 and array.ptr % 4 == 0:
        return 4, row_bytes // 4
    return 1, row_bytes


def _words(array: wp.array, words: int) -> wp.array:
    """A tag buffer as 4-byte words."""
    return wp.array(ptr=array.ptr, shape=(words,), dtype=wp.int32, device=array.device)


# What the gather does to a contact row after moving it (see _gather_rows).
_OP_COPY, _OP_KEYS, _OP_BODY, _OP_SHAPE, _OP_OWNER, _OP_VALID, _OP_ARTICULATION = range(7)


def _gather_op(name: str) -> int:
    if name == "contact_matcher.prev_sorted_keys":
        return _OP_KEYS
    if name in ("warm_start.contact_art_a", "warm_start.contact_art_b"):
        return _OP_ARTICULATION
    if name.startswith(_PATCH_FRAMES):
        suffix = name.rsplit(".", 1)[1]
        if suffix in ("body_a", "body_b"):
            return _OP_BODY
        if suffix in ("shape_a", "shape_b"):
            return _OP_SHAPE
        if suffix == "owner":
            return _OP_OWNER
        if suffix == "valid":
            return _OP_VALID
    return _OP_COPY


class WorldMerge:
    """Write a history's saved rows into the live buffers of the worlds a ``world_source`` array selects."""

    def __init__(self, history: StepHistory, solver: SolverSteel, layout: WorldLayout, source: wp.array):
        self.history, self.solver, self.layout, self.source = history, solver, layout, source
        self.device = layout.device
        # [merged contact count, merge status, kept count, empty live tags]
        self.status = self._buffer("status", 4, fill=0)
        self._world_copies = []
        self._world_moves = []
        # (pointer table, rows) of the queued world-row copies; None until built, () if none are queued.
        self._world_table = None
        # Entries naming no world (or past world_count) keep the live history.
        self.source = self._buffer("source", layout.world_count)
        wp.launch(
            _sanitize_source,
            dim=layout.world_count,
            inputs=[source, layout.world_count],
            outputs=[self.source],
            device=self.device,
        )

    def check_color_step(self, saved: wp.array, live: wp.array) -> None:
        """Write nothing if a world takes saved history while the saved and live color steps differ.

        The color step sets every world's color walk, so a restored world could not replay its saved steps.
        """
        wp.launch(
            _check_same_color_step,
            dim=self.layout.world_count,
            inputs=[saved, live, self.source],
            outputs=[self.status],
            device=self.device,
        )

    def copy_kinematics(self, valid, token, kinematics_source, target: int) -> None:
        """Carry each target's source kinematics if saved for the saved State, a kept row's if live for ``target``."""
        live_valid, live_token = valid.live(self.solver), token.live(self.solver)
        ranks = self.layout.kind(valid.rows)
        rows = min(live_valid.shape[0], ranks.world.shape[0])
        wp.launch(
            _restore_kinematics_by_source,
            dim=rows,
            inputs=[
                valid.storage,
                token.storage,
                kinematics_source,
                live_token,
                target,
                *ranks.arrays,
                self.source,
                self.layout.world_count,
                self.status,
            ],
            outputs=[live_valid],
            device=self.device,
        )
        wp.launch(_publish_token, dim=1, inputs=[target, self.status], outputs=[live_token], device=self.device)

    def _buffer(self, name: str, size: int, dtype=wp.int32, fill=None) -> wp.array:
        """A device work array the history keeps between restores (contents undefined unless ``fill``)."""
        cache = self.history._merge_buffers
        array = cache.get(name)
        if array is None or array.shape[0] != size or array.dtype != dtype:
            if self.device.is_capturing:
                raise RuntimeError(
                    "Run restore_step_history with world_source once outside graph capture before capturing it; "
                    "the first restore allocates its work buffers."
                )
            array = wp.empty(size, dtype=dtype, device=self.device)
            cache[name] = array
        if fill is not None:
            array.fill_(fill)
        return array

    def copy_world_rows(self, saved: wp.array, live: wp.array, ranks: _Ranks, values: _Ranks | None = None) -> None:
        """Queue ``live[i] = saved[j]`` for each live row ``i`` of a target world, ``j`` its source world's row.

        With ``values``, the buffer holds global indices of those entities: each copied one moves to the target's.
        """
        rows = min(live.shape[0], ranks.world.shape[0])
        if rows:
            self._world_copies.append((saved, live, rows, ranks))
            self._world_table = None
            if values is not None:
                if live.dtype != wp.int32 or live.ndim != 1:
                    raise AssertionError("entity values must be one int32 per row")
                self._world_moves.append((live, rows, ranks, values))

    def prepare_world_rows(self) -> None:
        """Build the pointer table of the queued world-row copies; call before the first write to a live buffer.

        The table is a device allocation, so a restore that queues every copy and then calls this before it writes
        anything restores nothing when that allocation fails.
        """
        copies = self._world_copies
        if not copies:
            self._world_table = ()
            return
        entries = []
        for saved, live, rows, ranks in copies:
            unit, units = _units(live)
            entity_offset, start_offset = self.layout.offsets(ranks)
            entries.append((live.ptr, saved.ptr, units, unit, rows, entity_offset, start_offset))
        self._world_table = (self._table("world_row_table", entries), max(e[4] for e in entries))

    def flush_world_rows(self) -> None:
        """Copy every queued world-row buffer in one launch, then move the copied entity indices."""
        if self._world_table is None:
            self.prepare_world_rows()
        prepared, self._world_table = self._world_table, None
        self._world_copies = []
        moves, self._world_moves = self._world_moves, []
        if prepared:
            table, rows = prepared
            wp.launch(
                _copy_world_rows,
                dim=(rows, table[0].shape[0]),
                inputs=[*table, *self.layout.tables, self.source, self.layout.world_count, self.status],
                device=self.device,
            )
        for live, rows, ranks, values in moves:
            wp.launch(
                _move_row_values,
                dim=rows,
                inputs=[ranks.arrays[0], self.source, self.layout.world_count, self.status, *values.arrays],
                outputs=[live],
                device=self.device,
            )

    def _table(self, name: str, entries, pointers: int = 2) -> tuple[wp.array, ...]:
        """Device columns of a pointer table, rebuilt only when a buffer moved (never under capture).

        The first ``pointers`` columns are ``uint64`` addresses, the others ``int32``.
        """
        cache = self.history._merge_buffers
        key = tuple(entries)
        if cache.get(name + ".key") != key:
            if self.device.is_capturing:
                raise RuntimeError(
                    "Run restore_step_history with world_source once outside graph capture before capturing it; "
                    "the first restore allocates its work buffers."
                )
            columns = list(zip(*entries, strict=True))
            cache[name] = tuple(
                wp.array(np.asarray(c, dtype=np.uint64 if i < pointers else np.int32), device=self.device)
                for i, c in enumerate(columns)
            )
            cache[name + ".key"] = key
        return cache[name]

    def build_contacts(self, fields) -> None:
        """Lay out the merged previous contact frame: kept live rows and each target's moved source rows.

        Every host check and every work allocation of the restore runs before the first write to a live buffer: the
        gather workspace, the friction-patch sort buffers and the world-row pointer table, so the caller queues every
        world-row copy before this call. A failed allocation then restores nothing.
        """
        history, solver, layout = self.history, self.solver, self.layout
        matcher = history._matcher
        if matcher is None:
            raise ValueError(
                "restore_step_history with world_source needs a history allocated with the collision pipeline."
            )
        if matcher.orders_by_keys:
            raise ValueError("restore_step_history with world_source does not support contact_matching_sort='keys'.")
        patches = solver._friction_patches if solver._friction_anchors_enabled else None
        if patches is not None and (patches._vmm_enabled or patches.compact):
            raise ValueError(
                "restore_step_history with world_source supports the full friction-patch history only "
                "(no friction_history_compact or virtual memory)."
            )
        self.matcher, self.patches = matcher, patches
        device, buf = self.device, self._buffer
        cap = matcher._prev_sorted_keys.shape[0]
        self.cap = cap
        self._plan_contacts(fields)
        for saved, live, ranks in self._row_copies:
            self.copy_world_rows(saved, live, ranks)
        if patches is not None:
            # The buffers of _rebuild_patch_order, which apply_contacts runs after its first writes.
            for name in ("live_row_keys", "saved_row_keys"):
                buf(name, cap, wp.int64)
            buf("patch_keys", 2 * cap, wp.int64)
            buf("patch_rows", 2 * cap)
        self.prepare_world_rows()
        world_count = layout.world_count
        shape_arrays = layout.shape.arrays
        live_keys, live_count = matcher._prev_sorted_keys, matcher._prev_count
        saved_keys = history._field("contact_matcher.prev_sorted_keys").storage
        saved_count = history._field("contact_matcher.prev_count").storage
        bits = (matcher._shape_index_bits, matcher._sub_key_bits)

        # The saved and live frames must come from the same Contacts buffer, whose tags the merged frame keeps.
        tags = []
        for name in ("warm_start.history_stream", "contact_matcher.prev_frame"):
            if name in history.buffer_names:
                field = history._field(name)
                tags += [field.storage, field.live(solver)]
        if tags:
            for saved_tag, live_tag in zip(tags[::2], tags[1::2], strict=True):
                wp.launch(_check_same_stream, dim=1, inputs=[saved_tag, live_tag], outputs=[self.status], device=device)
        # Which live tags name no solved frame, read before anything is written.
        ws_tags = None
        if "warm_start.history_stream" in history.buffer_names:
            ws_tags = [history._field(f"warm_start.history_{n}").live(solver) for n in ("stream", "generation")]
        frame = None
        if "contact_matcher.prev_frame" in history.buffer_names:
            frame = history._field("contact_matcher.prev_frame").live(solver)
        wp.launch(
            _find_empty_tags,
            dim=1,
            inputs=[
                *(ws_tags or (self.status, self.status)),
                int(ws_tags is not None),
                self.status if frame is None else frame,
                int(frame is not None),
            ],
            outputs=[self.status],
            device=device,
        )
        if patches is not None:
            wp.launch(_check_kept_patches, dim=world_count, inputs=[self.source], outputs=[self.status], device=device)

        # Kept live rows, in row order.
        live_world, keep, self.keep_offset = buf("live_world", cap), buf("keep", cap), buf("keep_offset", cap)
        wp.launch(
            _row_worlds,
            dim=cap,
            inputs=[live_keys, live_count, shape_arrays[0], *bits, world_count, self.source],
            outputs=[live_world, keep],
            device=device,
        )
        wp.utils.array_scan(keep, self.keep_offset, inclusive=False)
        # Saved rows grouped by world in row order, and each saved row's rank within its world.
        saved_world, unused = buf("saved_world", cap), buf("saved_keep", cap)
        wp.launch(
            _row_worlds,
            dim=cap,
            inputs=[saved_keys, saved_count, shape_arrays[0], *bits, world_count, self.source],
            outputs=[saved_world, unused],
            device=device,
        )
        world_rows = buf("world_rows", world_count + 1, fill=0)
        sort_keys, sort_rows = buf("sort_keys", 2 * cap, wp.int64), buf("sort_rows", 2 * cap)
        wp.launch(
            _world_sort_keys,
            dim=cap,
            inputs=[saved_world, saved_count, cap],
            outputs=[sort_keys, sort_rows, world_rows],
            device=device,
        )
        wp.utils.radix_sort_pairs(sort_keys, sort_rows, cap)
        world_start = buf("world_start", world_count + 1)
        wp.utils.array_scan(world_rows, world_start, inclusive=False)
        self.saved_rank = buf("saved_rank", cap)
        wp.launch(
            _saved_ranks,
            dim=cap,
            inputs=[sort_rows, saved_world, world_start, saved_count],
            outputs=[self.saved_rank],
            device=device,
        )
        # One block of moved rows per target world, in world order.
        target_rows, self.target_offset = buf("target_rows", world_count), buf("target_offset", world_count)
        wp.launch(_target_rows, dim=world_count, inputs=[self.source, world_rows], outputs=[target_rows], device=device)
        wp.utils.array_scan(target_rows, self.target_offset, inclusive=False)
        # Entries: kept rows first, then the target blocks; sorted by key into the merged frame.
        self.entry_keys = buf("entry_keys", 2 * cap, wp.int64, fill=_SENTINEL_HOST)
        self.perm = buf("perm", 2 * cap)
        self.entry_origin, self.entry_row, self.entry_target = (
            buf("entry_origin", cap),
            buf("entry_row", cap),
            buf("entry_target", cap),
        )
        wp.launch(
            _emit_entries,
            dim=cap,
            inputs=[
                keep,
                self.keep_offset,
                live_keys,
                saved_keys,
                sort_rows,
                world_start,
                self.source,
                target_rows,
                self.target_offset,
                *shape_arrays,
                *bits,
                world_count,
                cap,
            ],
            outputs=[self.entry_keys, self.perm, self.entry_origin, self.entry_row, self.entry_target, self.status],
            device=device,
        )
        wp.utils.radix_sort_pairs(self.entry_keys, self.perm, cap)
        self.inverse = buf("inverse", cap)
        wp.launch(_invert, dim=cap, inputs=[self.perm], outputs=[self.inverse], device=device)
        if ws_tags is not None:
            # An empty live warm-start tag voided every world's carried impulses; once the merge takes the saved
            # tags, the kept worlds (and global rows) must stay voided. Restored worlds take their rows afterwards.
            kept = buf("kept_cold", world_count + 1, wp.bool)
            wp.launch(
                _kept_cold_mask, dim=world_count + 1, inputs=[self.source, self.status], outputs=[kept], device=device
            )
            solver._clear_warmstart_history(kept)

    def _plan_contacts(self, fields) -> None:
        """Sort the contact fields into tags, world-row copies and gathered rows; size and check the workspace."""
        layout = self.layout
        self._tags, self._counts, self._row_copies, gathers = [], [], [], []
        for field in fields:
            name = field.name
            live = field.live(self.solver)
            if name in _LIVE_TAGS:
                self._tags.append((field, live))
                continue
            if name == "contact_matcher.prev_count":
                self._counts.append(live)
                continue
            if name == "contact_matcher.reset_world_mask":
                self._row_copies.append((field.storage, live, layout.kind("world")))
                continue
            if name == "friction_patches.previous_q":
                self._row_copies.append((field.storage, live, layout.body))
                continue
            if live.ndim == 2 and name.startswith("warm_start.prev_"):
                if live.shape[0] != layout.world_count:
                    if live.size <= 1:
                        continue
                    raise ValueError(f"{name} is not laid out by world.")
                self._row_copies.append((field.storage, live, layout.kind("world")))
                continue
            if name.startswith(_PATCH_FRAMES) and name.rsplit(".", 1)[1] in ("keys", "indices"):
                # Sorted by pair key, rebuilt below.
                continue
            if live.shape[0] == 1 and self.cap > 1:
                # A placeholder of an option the pipeline does not use.
                continue
            if live.shape[0] != self.cap:
                raise ValueError(f"{name} has {live.shape[0]} rows, not one per contact slot ({self.cap}).")
            gathers.append((field, live))
        # Place each buffer's rows in a chunk: (chunk, byte offset in it, unit, units).
        chunk_bytes, places = [], []
        for _field, live in gathers:
            unit, units = _units(live)
            size = (units * unit * self.cap + 7) // 8 * 8
            if not chunk_bytes or (chunk_bytes[-1] and chunk_bytes[-1] + size > _GATHER_CHUNK_BYTES):
                chunk_bytes.append(0)
            places.append((len(chunk_bytes) - 1, chunk_bytes[-1], unit, units))
            chunk_bytes[-1] += size
        self._gather_table = None
        if not gathers:
            return
        for nbytes in chunk_bytes:
            if nbytes // 8 > _CHUNK_WORDS_MAX:
                raise ValueError(
                    f"restore_step_history with world_source needs a {nbytes}-byte merge workspace chunk for one "
                    f"contact-row buffer ({self.cap} contact slots), past the {_CHUNK_WORDS_MAX * 8} bytes of one "
                    "array; lower rigid_contact_max or restore every world. Nothing was restored."
                )
        chunks = self._workspace(chunk_bytes)
        entries = [
            (live.ptr, field.storage.ptr, chunks[c].ptr + offset, units, unit, _gather_op(field.name))
            for (field, live), (c, offset, unit, units) in zip(gathers, places, strict=True)
        ]
        self._gather_table = self._table("contact_row_table", entries, pointers=3)

    def _workspace(self, chunk_bytes: list[int]) -> list[wp.array]:
        """The gather's chunks of at least ``chunk_bytes`` bytes each, kept by the history between restores.

        Allocated here, before the first write to a live buffer, so a failed allocation restores nothing.
        """
        scratch, chunks = self.history._scratch, []
        for index, nbytes in enumerate(chunk_bytes):
            name, words = f"rows.{index}", max(nbytes // 8, 1)
            chunk = scratch.get(name)
            if chunk is None or chunk.shape[0] < words:
                if self.device.is_capturing:
                    raise RuntimeError(
                        "Run restore_step_history with world_source once outside graph capture before capturing "
                        "it; the first restore allocates its work buffers."
                    )
                # Free a smaller chunk before allocating its replacement.
                scratch.pop(name, None)
                chunk = wp.empty(words, dtype=wp.uint64, device=self.device)
                scratch[name] = chunk
            chunks.append(chunk)
        return chunks

    def apply_contacts(self) -> None:
        for live in self._counts:
            wp.launch(_write_count, dim=1, inputs=[self.status], outputs=[live], device=self.device)
        # build_contacts queued the world-row copies of the contact history; flush_world_rows runs them.
        self._gather()
        if self.patches is not None:
            for prefix in _PATCH_FRAMES:
                self._rebuild_patch_order(prefix)
            # Rows past the merged count hold bytes of other frames; the next build resets them.
            self.patches._current_extent.fill_(self.patches._active_capacity)
            self.patches._previous_extent.fill_(self.patches._active_capacity)

    def adopt_saved_tags(self) -> None:
        """Take the saved frame tags if a live one names no frame (see the module docstring); after every write."""
        for field, live in self._tags:
            words = live.size * wp.types.type_size_in_bytes(live.dtype) // 4
            wp.launch(
                _adopt_saved_tags,
                dim=words,
                inputs=[_words(field.storage, words), self.status],
                outputs=[_words(live, words)],
                device=self.device,
            )

    def _gather(self) -> None:
        """Lay every contact-row buffer out in the merged order: two launches over all buffers."""
        table = self._gather_table
        if table is None:
            return
        layout = self.layout
        fields = table[0].shape[0]
        wp.launch(
            _gather_rows,
            dim=(self.cap, fields),
            inputs=[
                *table,
                self.perm,
                self.entry_origin,
                self.entry_row,
                self.entry_target,
                self.entry_keys,
                self.keep_offset,
                self.target_offset,
                self.saved_rank,
                self.inverse,
                self.status,
                *layout.body.arrays,
                *layout.shape.arrays,
                *layout.articulation.arrays,
            ],
            device=self.device,
        )
        wp.launch(_scatter_rows, dim=(self.cap, fields), inputs=[*table, self.status], device=self.device)

    def _rebuild_patch_order(self, prefix):
        """Rebuild a patch frame's sorted pair keys and their contact rows for the merged row layout."""
        history, solver, device, cap = self.history, self.solver, self.device, self.cap
        keys_field, indices_field = history._field(prefix + "keys"), history._field(prefix + "indices")
        keys_live, indices_live = keys_field.live(solver), indices_field.live(solver)
        row_keys = []
        for name, keys, indices in (
            ("live_row_keys", keys_live, indices_live),
            ("saved_row_keys", keys_field.storage, indices_field.storage),
        ):
            table = self._buffer(name, cap, wp.int64, fill=_SENTINEL_HOST)
            wp.launch(_scatter_row_keys, dim=cap, inputs=[keys, indices, cap], outputs=[table], device=device)
            row_keys.append(table)
        merged_keys = self._buffer("patch_keys", 2 * cap, wp.int64)
        merged_rows = self._buffer("patch_rows", 2 * cap)
        wp.launch(
            _patch_merged_keys,
            dim=cap,
            inputs=[
                row_keys[0],
                row_keys[1],
                self.perm,
                self.entry_origin,
                self.entry_row,
                self.entry_target,
                self.status,
                self.patches._key_shift,
                *self.layout.body.arrays,
                *self.layout.shape.arrays,
                self.layout.world_count,
            ],
            outputs=[merged_keys, merged_rows],
            device=device,
        )
        wp.utils.radix_sort_pairs(merged_keys, merged_rows, cap)
        wp.launch(
            _write_patch_order,
            dim=cap,
            inputs=[merged_keys, merged_rows, self.status],
            outputs=[keys_live, indices_live],
            device=device,
        )


@wp.func
def _merge_failed(status: wp.array[wp.int32]):
    return status[1] != 0


@wp.func
def _move_entity(
    entity: int,
    target: int,
    world: wp.array[wp.int32],
    rank: wp.array[wp.int32],
    order: wp.array[wp.int32],
    start: wp.array[wp.int32],
):
    """The target world's entity of the same rank as ``entity``; global entities and -1 stay."""
    if entity < 0 or entity >= world.shape[0]:
        return entity
    if world[entity] >= start.shape[0] - 1:
        return entity
    return order[start[target] + rank[entity]]


@wp.kernel(enable_backward=False)
def _move_row_values(
    row_world: wp.array[wp.int32],
    source: wp.array[wp.int32],
    world_count: int,
    status: wp.array[wp.int32],
    world: wp.array[wp.int32],
    rank: wp.array[wp.int32],
    order: wp.array[wp.int32],
    start: wp.array[wp.int32],
    values: wp.array[wp.int32],
):
    """A target world's copied row names its source's entity by global index; name the target's of that rank."""
    i = wp.tid()
    if _merge_failed(status):
        return
    w = row_world[i]
    if w >= world_count or source[w] < 0:
        return
    values[i] = _move_entity(values[i], w, world, rank, order, start)


@wp.kernel(enable_backward=False)
def _sanitize_source(source: wp.array[wp.int32], world_count: int, out: wp.array[wp.int32]):
    w = wp.tid()
    s = source[w]
    if s < 0 or s >= world_count:
        s = -1
    out[w] = s


@wp.kernel(enable_backward=False)
def _restore_kinematics_by_source(
    saved_valid: wp.array[wp.int32],
    saved_token: wp.array[wp.int32],
    saved_source: wp.array[wp.int32],
    live_token: wp.array[wp.int32],
    target: int,
    world: wp.array[wp.int32],
    rank: wp.array[wp.int32],
    order: wp.array[wp.int32],
    start: wp.array[wp.int32],
    source: wp.array[wp.int32],
    world_count: int,
    status: wp.array[wp.int32],
    valid: wp.array[wp.int32],
):
    """Carry a target row's source kinematics if saved for the saved State; keep a kept row's if live for target."""
    row = wp.tid()
    if _merge_failed(status):
        return
    w = world[row]
    s = int(-1)
    if w < world_count:
        s = source[w]
    if s >= 0:
        if saved_token[0] == saved_source[0]:
            valid[row] = saved_valid[order[start[s] + rank[row]]]
        else:
            valid[row] = 0
    elif live_token[0] != target:
        valid[row] = 0


@wp.kernel(enable_backward=False)
def _publish_token(target: int, status: wp.array[wp.int32], token: wp.array[wp.int32]):
    if not _merge_failed(status):
        token[0] = target


@wp.kernel(enable_backward=False)
def _check_same_stream(saved: wp.array[wp.int32], live: wp.array[wp.int32], status: wp.array[wp.int32]):
    if saved[0] != 0 and live[0] != 0 and saved[0] != live[0]:
        status[1] = MERGE_OTHER_CONTACTS


@wp.kernel(enable_backward=False)
def _find_empty_tags(
    ws_stream: wp.array[wp.int32],
    ws_generation: wp.array[wp.int32],
    has_ws: int,
    frame: wp.array[wp.int32],
    has_frame: int,
    status: wp.array[wp.int32],
):
    """Flag the live tags that name no solved frame: after a full reset, or before the first step or collision."""
    empty = int(0)
    if has_ws != 0 and (ws_stream[0] == 0 or ws_generation[0] == CONTACT_GENERATION_NONE):
        empty = empty | _EMPTY_WARM_START
    if has_frame != 0 and frame[0] == 0:
        empty = empty | _EMPTY_MATCHER_FRAME
    status[3] = empty


@wp.kernel(enable_backward=False)
def _check_kept_patches(source: wp.array[wp.int32], status: wp.array[wp.int32]):
    """Flag a merge that keeps a world after a matcher reset that left the solver's patch history in place."""
    empty = status[3]
    if source[wp.tid()] < 0 and (empty & _EMPTY_MATCHER_FRAME) != 0 and (empty & _EMPTY_WARM_START) == 0:
        wp.atomic_max(status, 1, MERGE_KEPT_PATCHES)


@wp.kernel(enable_backward=False)
def _kept_cold_mask(source: wp.array[wp.int32], status: wp.array[wp.int32], mask: wp.array[wp.bool]):
    """Select the kept worlds and the global entry when the merge goes on under an empty live warm-start tag."""
    w = wp.tid()
    selected = False
    if not _merge_failed(status) and (status[3] & _EMPTY_WARM_START) != 0:
        selected = w >= source.shape[0] or source[w] < 0
    mask[w] = selected


@wp.kernel(enable_backward=False)
def _adopt_saved_tags(saved: wp.array[wp.int32], status: wp.array[wp.int32], live: wp.array[wp.int32]):
    i = wp.tid()
    if not _merge_failed(status) and status[3] != 0:
        live[i] = saved[i]


@wp.kernel(enable_backward=False)
def _check_same_color_step(
    saved: wp.array[wp.int32], live: wp.array[wp.int32], source: wp.array[wp.int32], status: wp.array[wp.int32]
):
    """Flag a restore that sends a world back to a saved color step other than the live one."""
    if source[wp.tid()] >= 0 and saved[0] != live[0]:
        # Every selected world may flag at once; the atomic store keeps the write race-free.
        wp.atomic_max(status, 1, MERGE_OTHER_COLOR_STEP)


@wp.kernel(enable_backward=False)
def _row_worlds(
    keys: wp.array[wp.int64],
    count: wp.array[wp.int32],
    shape_world: wp.array[wp.int32],
    shape_bits: int,
    sub_bits: int,
    world_count: int,
    source: wp.array[wp.int32],
    row_world: wp.array[wp.int32],
    keep: wp.array[wp.int32],
):
    """World of each row of a sorted contact frame (``world_count`` for a global pair), and whether it stays."""
    r = wp.tid()
    keep[r] = 0
    row_world[r] = world_count
    if r >= count[0]:
        return
    key = keys[r]
    mask = (wp.int64(1) << wp.int64(shape_bits)) - wp.int64(1)
    a = int((key >> wp.int64(sub_bits + shape_bits)) & mask)
    b = int((key >> wp.int64(sub_bits)) & mask)
    world = world_count
    if a < shape_world.shape[0] and shape_world[a] < world_count:
        world = shape_world[a]
    if b < shape_world.shape[0] and shape_world[b] < world_count:
        world = shape_world[b]
    row_world[r] = world
    if world == world_count:
        keep[r] = 1
    elif source[world] < 0:
        keep[r] = 1


@wp.kernel(enable_backward=False)
def _world_sort_keys(
    row_world: wp.array[wp.int32],
    count: wp.array[wp.int32],
    cap: int,
    keys: wp.array[wp.int64],
    rows: wp.array[wp.int32],
    world_rows: wp.array[wp.int32],
):
    r = wp.tid()
    rows[r] = r
    keys[r] = _SENTINEL
    if r < count[0]:
        world = row_world[r]
        keys[r] = wp.int64(world) * wp.int64(cap) + wp.int64(r)
        wp.atomic_add(world_rows, world, 1)


@wp.kernel(enable_backward=False)
def _saved_ranks(
    sorted_rows: wp.array[wp.int32],
    row_world: wp.array[wp.int32],
    world_start: wp.array[wp.int32],
    count: wp.array[wp.int32],
    rank: wp.array[wp.int32],
):
    p = wp.tid()
    if p >= count[0]:
        return
    row = sorted_rows[p]
    rank[row] = p - world_start[row_world[row]]


@wp.kernel(enable_backward=False)
def _target_rows(source: wp.array[wp.int32], world_rows: wp.array[wp.int32], rows: wp.array[wp.int32]):
    w = wp.tid()
    rows[w] = 0
    s = source[w]
    if s >= 0 and s < source.shape[0]:
        rows[w] = world_rows[s]


@wp.kernel(enable_backward=False)
def _emit_entries(
    keep: wp.array[wp.int32],
    keep_offset: wp.array[wp.int32],
    live_keys: wp.array[wp.int64],
    saved_keys: wp.array[wp.int64],
    sorted_rows: wp.array[wp.int32],
    world_start: wp.array[wp.int32],
    source: wp.array[wp.int32],
    target_rows: wp.array[wp.int32],
    target_offset: wp.array[wp.int32],
    shape_world: wp.array[wp.int32],
    shape_rank: wp.array[wp.int32],
    shape_order: wp.array[wp.int32],
    shape_start: wp.array[wp.int32],
    shape_bits: int,
    sub_bits: int,
    world_count: int,
    cap: int,
    entry_keys: wp.array[wp.int64],
    entry_index: wp.array[wp.int32],
    entry_origin: wp.array[wp.int32],
    entry_row: wp.array[wp.int32],
    entry_target: wp.array[wp.int32],
    status: wp.array[wp.int32],
):
    """Entry ``e``: the kept live row ``e`` at its keep offset, and the ``e``-th moved row after the kept rows."""
    e = wp.tid()
    entry_index[e] = e
    kept = keep_offset[cap - 1] + keep[cap - 1]
    moved = target_offset[world_count - 1] + target_rows[world_count - 1]
    if e == 0:
        status[0] = kept + moved
        status[2] = kept
        if kept + moved > cap:
            status[1] = MERGE_OVERFLOW
    if keep[e] != 0:
        p = keep_offset[e]
        entry_keys[p] = live_keys[e]
        entry_origin[p] = 0
        entry_row[p] = e
        entry_target[p] = -1
    if e >= moved or kept + e >= cap:
        return
    # The target world whose block holds moved entry e: the last world whose block starts at or before e.
    lo = int(0)
    hi = world_count - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if target_offset[mid] <= e:
            lo = mid
        else:
            hi = mid - 1
    target = lo
    row = sorted_rows[world_start[source[target]] + e - target_offset[target]]
    key = saved_keys[row]
    mask = (wp.int64(1) << wp.int64(shape_bits)) - wp.int64(1)
    a = _move_entity(
        int((key >> wp.int64(sub_bits + shape_bits)) & mask), target, shape_world, shape_rank, shape_order, shape_start
    )
    b = _move_entity(int((key >> wp.int64(sub_bits)) & mask), target, shape_world, shape_rank, shape_order, shape_start)
    sub = key & ((wp.int64(1) << wp.int64(sub_bits)) - wp.int64(1))
    p = kept + e
    entry_keys[p] = (wp.int64(a) << wp.int64(sub_bits + shape_bits)) | (wp.int64(b) << wp.int64(sub_bits)) | sub
    entry_origin[p] = 1
    entry_row[p] = row
    entry_target[p] = target


@wp.kernel(enable_backward=False)
def _invert(perm: wp.array[wp.int32], inverse: wp.array[wp.int32]):
    j = wp.tid()
    inverse[perm[j]] = j


@wp.kernel(enable_backward=False)
def _write_count(status: wp.array[wp.int32], count: wp.array[wp.int32]):
    if not _merge_failed(status):
        count[0] = status[0]


@wp.kernel(enable_backward=False)
def _scatter_row_keys(keys: wp.array[wp.int64], indices: wp.array[wp.int32], cap: int, row_key: wp.array[wp.int64]):
    i = wp.tid()
    key = keys[i]
    row = indices[i]
    if key != _SENTINEL and row >= 0 and row < cap:
        row_key[row] = key


@wp.func
def _move_patch_side(
    k: wp.int64,
    target: int,
    body_world: wp.array[wp.int32],
    body_rank: wp.array[wp.int32],
    body_order: wp.array[wp.int32],
    body_start: wp.array[wp.int32],
    shape_world: wp.array[wp.int32],
    shape_rank: wp.array[wp.int32],
    shape_order: wp.array[wp.int32],
    shape_start: wp.array[wp.int32],
):
    """Move one side of a patch pair key: ``body + 1``, or ``body count + static shape + 1``."""
    body_count = body_world.shape[0]
    shape_count = shape_world.shape[0]
    v = int(k)
    if v >= 1 and v <= body_count:
        return wp.int64(_move_entity(v - 1, target, body_world, body_rank, body_order, body_start) + 1)
    if v > body_count and v <= body_count + shape_count:
        s = _move_entity(v - body_count - 1, target, shape_world, shape_rank, shape_order, shape_start)
        return wp.int64(body_count + s + 1)
    return k


@wp.kernel(enable_backward=False)
def _patch_merged_keys(
    live_row_key: wp.array[wp.int64],
    saved_row_key: wp.array[wp.int64],
    perm: wp.array[wp.int32],
    entry_origin: wp.array[wp.int32],
    entry_row: wp.array[wp.int32],
    entry_target: wp.array[wp.int32],
    status: wp.array[wp.int32],
    shift: int,
    body_world: wp.array[wp.int32],
    body_rank: wp.array[wp.int32],
    body_order: wp.array[wp.int32],
    body_start: wp.array[wp.int32],
    shape_world: wp.array[wp.int32],
    shape_rank: wp.array[wp.int32],
    shape_order: wp.array[wp.int32],
    shape_start: wp.array[wp.int32],
    world_count: int,
    keys: wp.array[wp.int64],
    rows: wp.array[wp.int32],
):
    """Pair key of each merged row, for the radix sort that orders the patch frame (ties by row)."""
    j = wp.tid()
    rows[j] = j
    keys[j] = _SENTINEL
    if j >= status[0]:
        return
    e = perm[j]
    row = entry_row[e]
    if entry_origin[e] == 0:
        keys[j] = live_row_key[row]
        return
    key = saved_row_key[row]
    if key == _SENTINEL:
        return
    low = (wp.int64(1) << wp.int64(shift)) - wp.int64(1)
    t = entry_target[e]
    a = _move_patch_side(
        key >> wp.int64(shift),
        t,
        body_world,
        body_rank,
        body_order,
        body_start,
        shape_world,
        shape_rank,
        shape_order,
        shape_start,
    )
    b = _move_patch_side(
        key & low, t, body_world, body_rank, body_order, body_start, shape_world, shape_rank, shape_order, shape_start
    )
    keys[j] = (a << wp.int64(shift)) | b


@wp.kernel(enable_backward=False)
def _write_patch_order(
    keys: wp.array[wp.int64],
    rows: wp.array[wp.int32],
    status: wp.array[wp.int32],
    live_keys: wp.array[wp.int64],
    live_indices: wp.array[wp.int32],
):
    i = wp.tid()
    if not _merge_failed(status):
        live_keys[i] = keys[i]
        live_indices[i] = rows[i]


@wp.func
def _copy_units(dst: wp.uint64, src: wp.uint64, units: int, unit: int):
    if unit == 4:
        d = wp.array(ptr=dst, shape=(units,), dtype=wp.uint32)
        r = wp.array(ptr=src, shape=(units,), dtype=wp.uint32)
        for k in range(units):
            d[k] = r[k]
    else:
        d8 = wp.array(ptr=dst, shape=(units,), dtype=wp.uint8)
        r8 = wp.array(ptr=src, shape=(units,), dtype=wp.uint8)
        for k in range(units):
            d8[k] = r8[k]


@wp.kernel(enable_backward=False)
def _copy_world_rows(
    live: wp.array[wp.uint64],
    saved: wp.array[wp.uint64],
    units: wp.array[wp.int32],
    unit: wp.array[wp.int32],
    rows: wp.array[wp.int32],
    entity_offset: wp.array[wp.int32],
    start_offset: wp.array[wp.int32],
    world: wp.array[wp.int32],
    rank: wp.array[wp.int32],
    order: wp.array[wp.int32],
    start: wp.array[wp.int32],
    source: wp.array[wp.int32],
    world_count: int,
    status: wp.array[wp.int32],
):
    """Row ``i`` of buffer ``f`` of a target world takes its source world's row of the same rank."""
    i, f = wp.tid()
    if _merge_failed(status) or i >= rows[f]:
        return
    eo = entity_offset[f]
    w = world[eo + i]
    if w >= world_count:
        return
    s = source[w]
    if s < 0:
        return
    j = order[eo + start[start_offset[f] + s] + rank[eo + i]]
    row_bytes = wp.uint64(units[f] * unit[f])
    _copy_units(live[f] + wp.uint64(i) * row_bytes, saved[f] + wp.uint64(j) * row_bytes, units[f], unit[f])


@wp.kernel(enable_backward=False)
def _gather_rows(
    live: wp.array[wp.uint64],
    saved: wp.array[wp.uint64],
    scratch: wp.array[wp.uint64],
    units: wp.array[wp.int32],
    unit: wp.array[wp.int32],
    op: wp.array[wp.int32],
    perm: wp.array[wp.int32],
    entry_origin: wp.array[wp.int32],
    entry_row: wp.array[wp.int32],
    entry_target: wp.array[wp.int32],
    entry_keys: wp.array[wp.int64],
    keep_offset: wp.array[wp.int32],
    target_offset: wp.array[wp.int32],
    saved_rank: wp.array[wp.int32],
    inverse: wp.array[wp.int32],
    status: wp.array[wp.int32],
    body_world: wp.array[wp.int32],
    body_rank: wp.array[wp.int32],
    body_order: wp.array[wp.int32],
    body_start: wp.array[wp.int32],
    shape_world: wp.array[wp.int32],
    shape_rank: wp.array[wp.int32],
    shape_order: wp.array[wp.int32],
    shape_start: wp.array[wp.int32],
    art_world: wp.array[wp.int32],
    art_rank: wp.array[wp.int32],
    art_order: wp.array[wp.int32],
    art_start: wp.array[wp.int32],
):
    """Merged row ``j`` of buffer ``f`` into scratch: its entry's live or saved row, ids and owners moved.

    Rows past the merged count are left to :func:`_scatter_rows`.
    """
    j, f = wp.tid()
    if _merge_failed(status):
        return
    row_bytes = wp.uint64(units[f] * unit[f])
    dst = scratch[f] + wp.uint64(j) * row_bytes
    merged = status[0]
    o = op[f]
    if o == 1:
        key = wp.array(ptr=dst, shape=(1,), dtype=wp.int64)
        key[0] = entry_keys[j]
        return
    if j >= merged:
        return
    e = perm[j]
    src = live[f] + wp.uint64(entry_row[e]) * row_bytes
    if entry_origin[e] != 0:
        src = saved[f] + wp.uint64(entry_row[e]) * row_bytes
    _copy_units(dst, src, units[f], unit[f])
    if o == 0 or o == 5:
        return
    value = wp.array(ptr=dst, shape=(1,), dtype=wp.int32)
    moved = entry_origin[e] != 0
    if o == 2 and moved:
        value[0] = _move_entity(value[0], entry_target[e], body_world, body_rank, body_order, body_start)
    elif o == 3 and moved:
        value[0] = _move_entity(value[0], entry_target[e], shape_world, shape_rank, shape_order, shape_start)
    elif o == 6 and moved:
        value[0] = _move_entity(value[0], entry_target[e], art_world, art_rank, art_order, art_start)
    elif o == 4:
        # A patch row's owner names a row of its own frame and world; move it to that row's merged place.
        owner = value[0]
        if owner >= 0:
            if moved:
                # Kept entries come first, then each target's block in source row order.
                value[0] = inverse[status[2] + target_offset[entry_target[e]] + saved_rank[owner]]
            else:
                value[0] = inverse[keep_offset[owner]]


@wp.kernel(enable_backward=False)
def _scatter_rows(
    live: wp.array[wp.uint64],
    saved: wp.array[wp.uint64],
    scratch: wp.array[wp.uint64],
    units: wp.array[wp.int32],
    unit: wp.array[wp.int32],
    op: wp.array[wp.int32],
    status: wp.array[wp.int32],
):
    j, f = wp.tid()
    if _merge_failed(status):
        return
    row = wp.uint64(j) * wp.uint64(units[f] * unit[f])
    if j >= status[0] and op[f] != 1:
        # Past the merged count rows keep their bytes, except that no patch row there is valid.
        if op[f] == 5:
            value = wp.array(ptr=live[f] + row, shape=(1,), dtype=wp.int32)
            value[0] = 0
        return
    _copy_units(live[f] + row, scratch[f] + row, units[f], unit[f])
