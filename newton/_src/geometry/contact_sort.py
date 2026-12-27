# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Deterministic contact sorting via radix sort on per-contact keys.

Provides the machinery to reorder contact arrays into a canonical,
deterministic order after the narrow-phase collision pipeline has
written contacts in GPU-scheduling-dependent order.

The sort always operates over the full pre-allocated buffer (for CUDA
graph capture compatibility).  Unused slots beyond ``contact_count``
are filled with ``0x7FFFFFFFFFFFFFFF`` so they sort to the end.
"""

from __future__ import annotations

from collections.abc import Sequence

import warp as wp

from ..core import vmm as _vmm
from ..core.types import Devicelike
from .utils import WARP_DETERMINISM_OFF

# Collision kernels follow the ``deterministic`` argument of the collision pipeline, not Warp's deterministic
# option, which rejects some of them.
wp.set_module_options(WARP_DETERMINISM_OFF)

# Sentinel key for unused contact slots.  ``radix_sort_pairs`` treats
# keys as signed int64, so ``0x7FFF…`` (max positive int64) sorts last.
SORT_KEY_SENTINEL = wp.constant(wp.int64(0x7FFFFFFFFFFFFFFF))

# -----------------------------------------------------------------------
# Structs + fused backup/gather kernels for the two contact layouts.
#
# Each layout has ONE struct holding both the live arrays and their
# scratch-buffer counterparts, plus two kernels:
#   _backup_*  — copies only active contacts into the scratch buffers
#   _gather_*  — permuted write-back from scratch into the live arrays
# This replaces the previous N x wp.copy + N x kernel-launch pattern
# with 2 kernel launches total (backup + gather) regardless of how
# many arrays are being sorted.
# -----------------------------------------------------------------------


@wp.struct
class _SimpleContactArrays:
    """Live + scratch arrays for the simplified narrow-phase contact layout."""

    pair: wp.array[wp.vec2i]
    position: wp.array[wp.vec3]
    normal: wp.array[wp.vec3]
    penetration: wp.array[float]
    tangent: wp.array[wp.vec3]
    match_index: wp.array[wp.int32]
    pair_buf: wp.array[wp.vec2i]
    position_buf: wp.array[wp.vec3]
    normal_buf: wp.array[wp.vec3]
    penetration_buf: wp.array[float]
    tangent_buf: wp.array[wp.vec3]
    match_index_buf: wp.array[wp.int32]
    has_tangent: int
    has_match_index: int


@wp.kernel(enable_backward=False)
def _backup_simple_kernel(
    data: _SimpleContactArrays,
    count: wp.array[int],
    sort_keys_src: wp.array[wp.int64],
    sort_keys_dst: wp.array[wp.int64],
    sort_indices: wp.array[wp.int32],
):
    """Prepare sort keys and copy active contacts into scratch buffers."""
    i = wp.tid()
    sort_indices[i] = wp.int32(i)
    if i >= count[0]:
        sort_keys_dst[i] = SORT_KEY_SENTINEL
        return
    sort_keys_dst[i] = sort_keys_src[i]
    data.pair_buf[i] = data.pair[i]
    data.position_buf[i] = data.position[i]
    data.normal_buf[i] = data.normal[i]
    data.penetration_buf[i] = data.penetration[i]
    if data.has_tangent != 0:
        data.tangent_buf[i] = data.tangent[i]
    if data.has_match_index != 0:
        data.match_index_buf[i] = data.match_index[i]


@wp.kernel(enable_backward=False)
def _gather_simple_kernel(data: _SimpleContactArrays, perm: wp.array[wp.int32], count: wp.array[int]):
    """Permuted write-back from scratch into live arrays."""
    i = wp.tid()
    if i >= count[0]:
        return
    p = perm[i]
    data.pair[i] = data.pair_buf[p]
    data.position[i] = data.position_buf[p]
    data.normal[i] = data.normal_buf[p]
    data.penetration[i] = data.penetration_buf[p]
    if data.has_tangent != 0:
        data.tangent[i] = data.tangent_buf[p]
    if data.has_match_index != 0:
        data.match_index[i] = data.match_index_buf[p]


@wp.struct
class _FullContactArrays:
    """Live + scratch arrays for the full CollisionPipeline contact layout."""

    shape0: wp.array[wp.int32]
    shape1: wp.array[wp.int32]
    point0: wp.array[wp.vec3]
    point1: wp.array[wp.vec3]
    offset0: wp.array[wp.vec3]
    offset1: wp.array[wp.vec3]
    normal: wp.array[wp.vec3]
    margin0: wp.array[float]
    margin1: wp.array[float]
    tids: wp.array[wp.int32]
    stiffness: wp.array[float]
    damping: wp.array[float]
    friction: wp.array[float]
    match_index: wp.array[wp.int32]
    shape0_buf: wp.array[wp.int32]
    shape1_buf: wp.array[wp.int32]
    point0_buf: wp.array[wp.vec3]
    point1_buf: wp.array[wp.vec3]
    offset0_buf: wp.array[wp.vec3]
    offset1_buf: wp.array[wp.vec3]
    normal_buf: wp.array[wp.vec3]
    margin0_buf: wp.array[float]
    margin1_buf: wp.array[float]
    tids_buf: wp.array[wp.int32]
    stiffness_buf: wp.array[float]
    damping_buf: wp.array[float]
    friction_buf: wp.array[float]
    match_index_buf: wp.array[wp.int32]
    has_shape_props: int
    has_match_index: int


@wp.kernel(enable_backward=False)
def _backup_full_kernel(
    data: _FullContactArrays,
    count: wp.array[int],
    sort_keys_src: wp.array[wp.int64],
    sort_keys_dst: wp.array[wp.int64],
    sort_indices: wp.array[wp.int32],
):
    """Prepare sort keys and copy active contacts into scratch buffers."""
    i = wp.tid()
    sort_indices[i] = wp.int32(i)
    if i >= count[0]:
        sort_keys_dst[i] = SORT_KEY_SENTINEL
        return
    sort_keys_dst[i] = sort_keys_src[i]
    data.shape0_buf[i] = data.shape0[i]
    data.shape1_buf[i] = data.shape1[i]
    data.point0_buf[i] = data.point0[i]
    data.point1_buf[i] = data.point1[i]
    data.offset0_buf[i] = data.offset0[i]
    data.offset1_buf[i] = data.offset1[i]
    data.normal_buf[i] = data.normal[i]
    data.margin0_buf[i] = data.margin0[i]
    data.margin1_buf[i] = data.margin1[i]
    data.tids_buf[i] = data.tids[i]
    if data.has_shape_props != 0:
        data.stiffness_buf[i] = data.stiffness[i]
        data.damping_buf[i] = data.damping[i]
        data.friction_buf[i] = data.friction[i]
    if data.has_match_index != 0:
        data.match_index_buf[i] = data.match_index[i]


@wp.kernel(enable_backward=False)
def _gather_full_kernel(data: _FullContactArrays, perm: wp.array[wp.int32], count: wp.array[int]):
    """Permuted write-back from scratch into live arrays."""
    i = wp.tid()
    if i >= count[0]:
        return
    p = perm[i]
    data.shape0[i] = data.shape0_buf[p]
    data.shape1[i] = data.shape1_buf[p]
    data.point0[i] = data.point0_buf[p]
    data.point1[i] = data.point1_buf[p]
    data.offset0[i] = data.offset0_buf[p]
    data.offset1[i] = data.offset1_buf[p]
    data.normal[i] = data.normal_buf[p]
    data.margin0[i] = data.margin0_buf[p]
    data.margin1[i] = data.margin1_buf[p]
    data.tids[i] = data.tids_buf[p]
    if data.has_shape_props != 0:
        data.stiffness[i] = data.stiffness_buf[p]
        data.damping[i] = data.damping_buf[p]
        data.friction[i] = data.friction_buf[p]
    if data.has_match_index != 0:
        data.match_index[i] = data.match_index_buf[p]


# -----------------------------------------------------------------------
# Second sort pass for models whose shape indices don't fit in the packed key.
#
# The writers then store only the per-pair sub-key.  The first radix pass
# orders contacts by sub-key; a second stable pass on a ``(shape_a, shape_b)``
# pair key built from the backed-up shape columns gives the same order as one
# sort on the packed ``(shape_a, shape_b, sub_key)`` key would.
# -----------------------------------------------------------------------


@wp.func
def _make_pair_key(shape_a: wp.int32, shape_b: wp.int32, shape_index_bits: int) -> wp.int64:
    return (wp.int64(shape_a) << wp.int64(shape_index_bits)) | wp.int64(shape_b)


@wp.kernel(enable_backward=False)
def _pair_keys_from_pairs_kernel(
    pair_buf: wp.array[wp.vec2i],
    count: wp.array[int],
    first_pass_perm: wp.array[wp.int32],
    shape_index_bits: int,
    pair_keys: wp.array[wp.int64],
):
    """Build pair keys in first-pass order from the simple layout's backed-up pairs."""
    i = wp.tid()
    p = first_pass_perm[i]
    if p >= count[0]:
        pair_keys[i] = SORT_KEY_SENTINEL
        return
    pair = pair_buf[p]
    pair_keys[i] = _make_pair_key(pair[0], pair[1], shape_index_bits)


@wp.kernel(enable_backward=False)
def _pair_keys_from_shapes_kernel(
    shape0_buf: wp.array[wp.int32],
    shape1_buf: wp.array[wp.int32],
    count: wp.array[int],
    first_pass_perm: wp.array[wp.int32],
    shape_index_bits: int,
    pair_keys: wp.array[wp.int64],
):
    """Build pair keys in first-pass order from the full layout's backed-up shapes."""
    i = wp.tid()
    p = first_pass_perm[i]
    if p >= count[0]:
        pair_keys[i] = SORT_KEY_SENTINEL
        return
    pair_keys[i] = _make_pair_key(shape0_buf[p], shape1_buf[p], shape_index_bits)


class ContactSorter:
    """Sort contact arrays into a deterministic canonical order.

    Pre-allocates double-buffer arrays and permutation indices at construction
    time so that the per-frame :meth:`sort_simple` / :meth:`sort_full` calls
    are allocation-free and fully CUDA-graph-capturable (no host synchronization).

    The radix sort always runs over the full *capacity* buffer.  Slots beyond
    the active ``contact_count`` are filled with a sentinel key
    (``0x7FFFFFFFFFFFFFFF``) so they sort to the end and the gather kernels
    skip them via the ``contact_count`` guard.

    ``key_bit_count`` limits sorting to the populated low key bits, reducing
    radix passes without changing the full-capacity graph-capture behavior.

    Set ``pair_shape_index_bits`` when two shape indices and the sub-key don't
    fit in one 63-bit key.  The sort keys then hold only the sub-key, and a
    second stable radix pass orders contacts by a ``(shape_a, shape_b)`` pair
    key with ``pair_shape_index_bits`` per shape, read from the contact shape
    columns.  :attr:`sorted_keys_view` then holds the sorted pair keys.

    Set ``allocate_simple_scratch=False`` for a sorter used only by
    :meth:`sort_full` to avoid allocating the unused simple-layout scratch.
    Scratch allocation is fixed at construction time.
    """

    def __init__(
        self,
        capacity: int,
        *,
        key_bit_count: int = 64,
        pair_shape_index_bits: int = 0,
        per_contact_shape_properties: bool = False,
        allocate_simple_scratch: bool = True,
        device: Devicelike = None,
        virtual_memory_buffers: bool = False,
        virtual_memory_initial_capacity: int = 65536,
    ):
        if not 1 <= key_bit_count <= 64:
            raise ValueError(f"key_bit_count must be in [1, 64], got {key_bit_count}")
        if not 0 <= pair_shape_index_bits <= 31:
            raise ValueError(f"pair_shape_index_bits must be in [0, 31], got {pair_shape_index_bits}")
        with wp.ScopedDevice(device):
            wp_device = wp.get_device(device)
            self._device = wp_device
            self._capacity = capacity
            self._active_capacity = capacity
            self._key_bit_count = key_bit_count
            self._pair_shape_index_bits = pair_shape_index_bits
            self._has_shape_props = per_contact_shape_properties
            self._has_simple_scratch = allocate_simple_scratch
            self._vmm_enabled = False
            self._vmm_group: _vmm.CudaVmmBufferGroup | None = None
            self._vmm_fields: list[tuple[str, _vmm.CudaVmmBuffer, object, int]] = []
            self._vmm_tearing_down = False
            self._vmm_closed = False

            vmm_eligible = (
                bool(virtual_memory_buffers)
                and capacity > 0
                and not allocate_simple_scratch
                and not per_contact_shape_properties
                and wp_device.is_cuda
                and _vmm.is_vmm_supported(wp_device)
            )
            if vmm_eligible:
                init_cap = min(int(capacity), max(int(virtual_memory_initial_capacity), 1))
                # 2x radix buffers store (2 * active_capacity) elements; scale bytes_per_elem by 2 in the group.
                specs: list[tuple[str, object, int, int]] = [
                    ("_sort_indices", wp.int32, 4, 2),
                    ("_sort_keys_copy", wp.int64, 8, 2),
                    ("_full_shape0_buf", wp.int32, 4, 1),
                    ("_full_shape1_buf", wp.int32, 4, 1),
                    ("_full_point0_buf", wp.vec3, 12, 1),
                    ("_full_point1_buf", wp.vec3, 12, 1),
                    ("_full_offset0_buf", wp.vec3, 12, 1),
                    ("_full_offset1_buf", wp.vec3, 12, 1),
                    ("_full_normal_buf", wp.vec3, 12, 1),
                    ("_full_margin0_buf", wp.float32, 4, 1),
                    ("_full_margin1_buf", wp.float32, 4, 1),
                    ("_full_tids_buf", wp.int32, 4, 1),
                    ("_full_match_index_buf", wp.int32, 4, 1),
                ]
                if pair_shape_index_bits > 0:
                    specs.append(("_pair_keys", wp.int64, 8, 2))
                entries: list[tuple[_vmm.CudaVmmBuffer, int]] = []
                created: list[tuple[str, _vmm.CudaVmmBuffer, object, int]] = []
                try:
                    for attr, dtype, elem_bytes, mult in specs:
                        buf = _vmm.CudaVmmBuffer(int(capacity) * elem_bytes * mult, wp_device, init_byte=0x00)
                        created.append((attr, buf, dtype, mult))
                        entries.append((buf, elem_bytes * mult))
                    group = _vmm.CudaVmmBufferGroup(wp_device, entries)
                    group.ensure_mapped_elements(init_cap)
                except Exception:
                    for _, buf, _, _ in created:
                        buf.close(best_effort=True)
                    raise
                self._vmm_enabled = True
                self._vmm_group = group
                self._vmm_fields = created
                self._active_capacity = init_cap
                if pair_shape_index_bits == 0:
                    self._pair_keys = wp.zeros(0, dtype=wp.int64)
                self._simple_pair_buf = wp.zeros(0, dtype=wp.vec2i)
                self._simple_position_buf = wp.zeros(0, dtype=wp.vec3)
                self._simple_normal_buf = wp.zeros(0, dtype=wp.vec3)
                self._simple_penetration_buf = wp.zeros(0, dtype=float)
                self._simple_tangent_buf = wp.zeros(0, dtype=wp.vec3)
                self._simple_match_index_buf = wp.zeros(1, dtype=wp.int32)
                self._full_stiffness_buf = wp.zeros(0, dtype=float)
                self._full_damping_buf = wp.zeros(0, dtype=float)
                self._full_friction_buf = wp.zeros(0, dtype=float)
                self._rebind_vmm_views()
                return

            # radix_sort_pairs uses the second half as scratch, so allocate 2x.
            self._sort_indices = wp.zeros(2 * capacity, dtype=wp.int32)
            self._sort_keys_copy = wp.zeros(2 * capacity, dtype=wp.int64)

            # Second pass on the shape pair, only for models past the packed key's shape limit.
            pair_capacity = capacity if pair_shape_index_bits > 0 else 0
            self._pair_keys = wp.zeros(2 * pair_capacity, dtype=wp.int64)

            # Scratch buffers for the simple gather (NarrowPhase.launch path).
            simple_capacity = capacity if allocate_simple_scratch else 0
            self._simple_pair_buf = wp.zeros(simple_capacity, dtype=wp.vec2i)
            self._simple_position_buf = wp.zeros(simple_capacity, dtype=wp.vec3)
            self._simple_normal_buf = wp.zeros(simple_capacity, dtype=wp.vec3)
            self._simple_penetration_buf = wp.zeros(simple_capacity, dtype=float)
            self._simple_tangent_buf = wp.zeros(simple_capacity, dtype=wp.vec3)
            self._simple_match_index_buf = wp.zeros(1, dtype=wp.int32)

            # Scratch buffers for the full gather (CollisionPipeline.collide path).
            self._full_shape0_buf = wp.zeros(capacity, dtype=wp.int32)
            self._full_shape1_buf = wp.zeros(capacity, dtype=wp.int32)
            self._full_point0_buf = wp.zeros(capacity, dtype=wp.vec3)
            self._full_point1_buf = wp.zeros(capacity, dtype=wp.vec3)
            self._full_offset0_buf = wp.zeros(capacity, dtype=wp.vec3)
            self._full_offset1_buf = wp.zeros(capacity, dtype=wp.vec3)
            self._full_normal_buf = wp.zeros(capacity, dtype=wp.vec3)
            self._full_margin0_buf = wp.zeros(capacity, dtype=float)
            self._full_margin1_buf = wp.zeros(capacity, dtype=float)
            self._full_tids_buf = wp.zeros(capacity, dtype=wp.int32)
            if per_contact_shape_properties:
                self._full_stiffness_buf = wp.zeros(capacity, dtype=float)
                self._full_damping_buf = wp.zeros(capacity, dtype=float)
                self._full_friction_buf = wp.zeros(capacity, dtype=float)
            else:
                self._full_stiffness_buf = wp.zeros(0, dtype=float)
                self._full_damping_buf = wp.zeros(0, dtype=float)
                self._full_friction_buf = wp.zeros(0, dtype=float)
            self._full_match_index_buf = wp.zeros(capacity, dtype=wp.int32)

    def _rebind_vmm_views(self) -> None:
        cap = self._active_capacity
        for attr, buf, dtype, mult in self._vmm_fields:
            setattr(self, attr, buf.view((cap * mult,), dtype))

    @property
    def vmm_enabled(self) -> bool:
        return self._vmm_enabled

    @property
    def active_capacity(self) -> int:
        return self._active_capacity

    @property
    def vmm_resident_bytes(self) -> int:
        return self._vmm_group.resident_bytes if self._vmm_group is not None else 0

    def ensure_virtual_memory_capacity(
        self,
        new_capacity: int,
        *,
        consumer_streams: Sequence[wp.Stream] = (),
        _fail_on_index: int | None = None,
    ) -> int:
        if not self._vmm_enabled or self._vmm_group is None:
            return 0
        if self._vmm_closed or self._vmm_tearing_down:
            raise RuntimeError("Cannot grow a closed or tearing-down VMM ContactSorter.")
        if _vmm.is_stream_capturing(wp.get_stream(self._device)):
            raise RuntimeError("ensure_virtual_memory_capacity() must be called outside CUDA stream capture.")
        target = min(max(int(new_capacity), self._active_capacity), int(self._capacity))
        if target <= self._active_capacity:
            return 0
        delta = self._vmm_group.ensure_mapped_elements(
            target, consumer_streams=consumer_streams, _fail_on_index=_fail_on_index
        )
        self._active_capacity = target
        self._rebind_vmm_views()
        return delta

    def close(self, *, streams: Sequence[wp.Stream] = (), best_effort: bool = False) -> None:
        if self._vmm_closed or self._vmm_group is None:
            return
        self._vmm_tearing_down = True
        try:
            self._vmm_group.close(streams=streams, best_effort=best_effort)
        finally:
            if self._vmm_group.is_closed:
                self._vmm_closed = True

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def sort_simple(
        self,
        sort_keys: wp.array,
        contact_count: wp.array,
        *,
        contact_pair: wp.array,
        contact_position: wp.array,
        contact_normal: wp.array,
        contact_penetration: wp.array,
        contact_tangent: wp.array | None = None,
        match_index: wp.array | None = None,
        device: Devicelike = None,
    ) -> None:
        """Sort contacts written through the simplified narrow-phase writer.

        Fully graph-capturable — no host synchronization.

        Args:
            sort_keys: Per-contact int64 sort keys (filled by the writer).
            contact_count: Single-element int array with the active contact count.
            contact_pair: vec2i shape pair array.
            contact_position: vec3 contact positions.
            contact_normal: vec3 contact normals.
            contact_penetration: float penetration depths.
            contact_tangent: Optional vec3 tangent array.
            match_index: Optional int32 array of per-contact match indices
                from :class:`ContactMatcher`.  When provided, the array is
                permuted alongside the other contact fields during sorting.
            device: Device to launch on.
        """
        if not self._has_simple_scratch:
            raise ValueError("sort_simple requires allocate_simple_scratch=True")
        n = self._capacity

        has_tangent = contact_tangent is not None and contact_tangent.shape[0] > 0
        has_match = match_index is not None and match_index.shape[0] > 0

        data = _SimpleContactArrays()
        data.pair = contact_pair
        data.position = contact_position
        data.normal = contact_normal
        data.penetration = contact_penetration
        data.tangent = contact_tangent if has_tangent else self._simple_tangent_buf
        data.match_index = match_index if has_match else self._simple_match_index_buf
        data.pair_buf = self._simple_pair_buf
        data.position_buf = self._simple_position_buf
        data.normal_buf = self._simple_normal_buf
        data.penetration_buf = self._simple_penetration_buf
        data.tangent_buf = self._simple_tangent_buf
        data.match_index_buf = self._simple_match_index_buf
        data.has_tangent = 1 if has_tangent else 0
        data.has_match_index = 1 if has_match else 0

        wp.launch(
            _backup_simple_kernel,
            dim=n,
            inputs=[data, contact_count, sort_keys, self._sort_keys_copy, self._sort_indices],
            device=device,
            record_tape=False,
        )
        perm = self._sort_permutation(_pair_keys_from_pairs_kernel, [data.pair_buf], contact_count, device)
        wp.launch(_gather_simple_kernel, dim=n, inputs=[data, perm, contact_count], device=device, record_tape=False)

    def sort_full(
        self,
        sort_keys: wp.array,
        contact_count: wp.array,
        *,
        shape0: wp.array,
        shape1: wp.array,
        point0: wp.array,
        point1: wp.array,
        offset0: wp.array,
        offset1: wp.array,
        normal: wp.array,
        margin0: wp.array,
        margin1: wp.array,
        tids: wp.array,
        stiffness: wp.array | None = None,
        damping: wp.array | None = None,
        friction: wp.array | None = None,
        match_index: wp.array | None = None,
        device: Devicelike = None,
    ) -> None:
        """Sort contacts written through the full collide.py writer.

        Fully graph-capturable — no host synchronization.

        Args:
            sort_keys: Per-contact int64 sort keys (filled by the writer).
            contact_count: Single-element int array with the active contact count.
            shape0: int array of first shape indices.
            shape1: int array of second shape indices.
            point0: vec3 body-frame contact points on shape 0.
            point1: vec3 body-frame contact points on shape 1.
            offset0: vec3 body-frame friction anchor offsets for shape 0.
            offset1: vec3 body-frame friction anchor offsets for shape 1.
            normal: vec3 contact normals.
            margin0: float surface thickness for shape 0.
            margin1: float surface thickness for shape 1.
            tids: int tid array.
            stiffness: Optional float per-contact stiffness.
            damping: Optional float per-contact damping.
            friction: Optional float per-contact friction.
            match_index: Optional int32 array of per-contact match indices
                from :class:`ContactMatcher`.  When provided, the array is
                permuted alongside the other contact fields during sorting.
            device: Device to launch on.
        """
        if self._vmm_closed or self._vmm_tearing_down:
            raise RuntimeError("Cannot sort with a closed or tearing-down VMM ContactSorter.")
        n = self._active_capacity
        if self._vmm_enabled and (sort_keys.shape[0] != n or shape0.shape[0] != n):
            raise ValueError(
                f"VMM ContactSorter active_capacity ({n}) must match sort_keys ({sort_keys.shape[0]}) "
                f"and shape0 ({shape0.shape[0]})."
            )

        has_props = self._has_shape_props
        has_match = match_index is not None and match_index.shape[0] > 0

        data = _FullContactArrays()
        data.shape0 = shape0
        data.shape1 = shape1
        data.point0 = point0
        data.point1 = point1
        data.offset0 = offset0
        data.offset1 = offset1
        data.normal = normal
        data.margin0 = margin0
        data.margin1 = margin1
        data.tids = tids
        data.stiffness = (
            stiffness if has_props and stiffness is not None and stiffness.shape[0] > 0 else self._full_stiffness_buf
        )
        data.damping = damping if has_props and damping is not None and damping.shape[0] > 0 else self._full_damping_buf
        data.friction = (
            friction if has_props and friction is not None and friction.shape[0] > 0 else self._full_friction_buf
        )
        data.match_index = match_index if has_match else self._full_match_index_buf
        data.shape0_buf = self._full_shape0_buf
        data.shape1_buf = self._full_shape1_buf
        data.point0_buf = self._full_point0_buf
        data.point1_buf = self._full_point1_buf
        data.offset0_buf = self._full_offset0_buf
        data.offset1_buf = self._full_offset1_buf
        data.normal_buf = self._full_normal_buf
        data.margin0_buf = self._full_margin0_buf
        data.margin1_buf = self._full_margin1_buf
        data.tids_buf = self._full_tids_buf
        data.stiffness_buf = self._full_stiffness_buf
        data.damping_buf = self._full_damping_buf
        data.friction_buf = self._full_friction_buf
        data.match_index_buf = self._full_match_index_buf
        data.has_shape_props = 1 if has_props else 0
        data.has_match_index = 1 if has_match else 0

        wp.launch(
            _backup_full_kernel,
            dim=n,
            inputs=[data, contact_count, sort_keys, self._sort_keys_copy, self._sort_indices],
            device=device,
            record_tape=False,
        )
        perm = self._sort_permutation(
            _pair_keys_from_shapes_kernel, [data.shape0_buf, data.shape1_buf], contact_count, device
        )
        wp.launch(_gather_full_kernel, dim=n, inputs=[data, perm, contact_count], device=device, record_tape=False)

    def _sort_permutation(
        self, pair_keys_kernel, shape_inputs: list, contact_count: wp.array[wp.int32], device: Devicelike
    ) -> wp.array[wp.int32]:
        """Radix-sort the backed-up keys and return the gather permutation."""
        n = self._active_capacity
        wp.utils.radix_sort_pairs(self._sort_keys_copy, self._sort_indices, n, end_bit=self._key_bit_count)
        if self._pair_shape_index_bits == 0:
            return self._sort_indices

        # Stable second pass: the pair key is the major key, the first pass's sub-key order breaks ties.
        bits = self._pair_shape_index_bits
        wp.launch(
            pair_keys_kernel,
            dim=n,
            inputs=[*shape_inputs, contact_count, self._sort_indices, bits],
            outputs=[self._pair_keys],
            device=device,
            record_tape=False,
        )
        # One bit above the pair key keeps the sentinel past every real pair.
        wp.utils.radix_sort_pairs(self._pair_keys, self._sort_indices, n, end_bit=2 * bits + 1)
        return self._sort_indices

    @property
    def pair_shape_index_bits(self) -> int:
        """Bits per shape index in the second-pass pair key, or 0 for a single packed-key pass."""
        return self._pair_shape_index_bits

    @property
    def sorted_keys_view(self) -> wp.array[wp.int64]:
        """View of sorted keys (first half of internal buffer).

        Valid only after :meth:`sort_simple` or :meth:`sort_full` returns.
        The array has ``active_capacity`` elements; active entries are
        ``sorted_keys_view[:contact_count]``.  With a second pair pass these
        are the sorted ``(shape_a, shape_b)`` pair keys.
        """
        if self._pair_shape_index_bits > 0:
            return self._pair_keys[: self._active_capacity]
        return self._sort_keys_copy[: self._active_capacity]

    @property
    def scratch_pos_world(self) -> wp.array:
        """Transient position scratch available to sequential pipeline stages.

        Sized ``capacity`` :class:`wp.vec3`.  :meth:`sort_full` overwrites this
        storage on every call, so it cannot hold state across frames;
        :class:`~newton._src.geometry.contact_match.ContactMatcher` keeps its
        previous-frame history in buffers it owns.

        .. note::
            Contents are only meaningful to the stage that wrote them, until
            the next :meth:`sort_full` call.  Coordinate any reuse with the
            pipeline's per-frame call order.
        """
        return self._full_point0_buf

    @property
    def scratch_normal(self) -> wp.array:
        """Transient normal scratch available to sequential pipeline stages.

        Sized ``capacity`` :class:`wp.vec3`.  Companion to
        :attr:`scratch_pos_world`; see that property for usage constraints.
        """
        return self._full_normal_buf
