# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""CUDA Virtual Memory Management (VMM) growable GPU buffers for Newton."""

from __future__ import annotations

import contextlib
import contextvars
import ctypes
import functools
import threading
from collections.abc import Iterator, Sequence
from typing import ClassVar

import warp as wp

DEFAULT_VMM_INITIAL_CONTACTS = 65536
_VMM_INITIAL_CONTACTS_OVERRIDE: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "newton_vmm_initial_contacts", default=None
)


def _current_vmm_initial_contacts() -> int:
    val = _VMM_INITIAL_CONTACTS_OVERRIDE.get()
    return DEFAULT_VMM_INITIAL_CONTACTS if val is None else int(val)


@contextlib.contextmanager
def _override_vmm_initial_contacts(value: int) -> Iterator[None]:
    """Internal context manager to override initial VMM contact capacity in tests."""
    token = _VMM_INITIAL_CONTACTS_OVERRIDE.set(int(value))
    try:
        yield
    finally:
        _VMM_INITIAL_CONTACTS_OVERRIDE.reset(token)


_CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED = 102
_CU_MEM_ALLOCATION_TYPE_PINNED = 1
_CU_MEM_LOCATION_TYPE_DEVICE = 1
_CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3
_CU_MEM_ALLOC_GRANULARITY_MINIMUM = 0


class _CUmemLocation(ctypes.Structure):
    _fields_: ClassVar[list[tuple[str, object]]] = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _CUmemAllocFlags(ctypes.Structure):
    _fields_: ClassVar[list[tuple[str, object]]] = [
        ("compressionType", ctypes.c_ubyte),
        ("gpuDirectRDMACapable", ctypes.c_ubyte),
        ("usage", ctypes.c_ushort),
        ("reserved", ctypes.c_ubyte * 4),
    ]


class _CUmemAllocationProp(ctypes.Structure):
    _fields_: ClassVar[list[tuple[str, object]]] = [
        ("type", ctypes.c_int),
        ("requestedHandleTypes", ctypes.c_int),
        ("location", _CUmemLocation),
        ("win32HandleMetaData", ctypes.c_void_p),
        ("allocFlags", _CUmemAllocFlags),
    ]


class _CUmemAccessDesc(ctypes.Structure):
    _fields_: ClassVar[list[tuple[str, object]]] = [("location", _CUmemLocation), ("flags", ctypes.c_int)]


@functools.lru_cache(maxsize=1)
def _load_libcuda():
    for name in ("libcuda.so.1", "libcuda.so", "nvcuda.dll"):
        try:
            lib = ctypes.CDLL(name)
            # Verify VMM symbols are present on this driver.
            for sym in (
                "cuDeviceGetAttribute",
                "cuMemGetAllocationGranularity",
                "cuMemAddressReserve",
                "cuMemAddressFree",
                "cuMemCreate",
                "cuMemMap",
                "cuMemSetAccess",
                "cuMemUnmap",
                "cuMemRelease",
                "cuMemsetD8Async",
                "cuMemHostAlloc",
                "cuMemFreeHost",
                "cuMemcpyDtoHAsync_v2",
                "cuEventCreate",
                "cuEventDestroy_v2",
                "cuEventRecord",
                "cuEventSynchronize",
                "cuStreamSynchronize",
            ):
                getattr(lib, sym)
            return lib
        except (OSError, AttributeError):
            continue
    return None


def _cu_check(status: int, op: str) -> None:
    if status != 0:
        raise RuntimeError(f"CUDA VMM call {op} failed with error code {status}.")


def is_stream_capturing(stream: wp.Stream) -> bool:
    """Return True if ``stream`` is under Warp or external CUDA stream capture; reject indeterminate/invalidated capture."""
    if not stream.device.is_cuda:
        return False
    lib = _load_libcuda()
    if lib is None:
        raise RuntimeError("CUDA driver library unavailable to query stream capture status.")
    status = ctypes.c_int(0)
    rc = lib.cuStreamIsCapturing(ctypes.c_void_p(stream.cuda_stream), ctypes.byref(status))
    if rc != 0:
        raise RuntimeError(f"cuStreamIsCapturing failed with error code {rc}.")
    # CU_STREAM_CAPTURE_STATUS_NONE=0, ACTIVE=1, INVALIDATED=2
    if status.value == 2:
        raise RuntimeError("CUDA stream is in an invalidated capture state.")
    if status.value == 1 or stream.is_capturing:
        return True
    if stream.device.is_capturing:
        raise RuntimeError("Concurrent CUDA stream capture on another stream on this device is unsupported with VMM.")
    return False


def is_vmm_supported(device: wp.Device) -> bool:
    """Return True when ``device`` is a CUDA device supporting driver VMM."""
    if not device.is_cuda:
        return False
    lib = _load_libcuda()
    if lib is None:
        return False
    with wp.ScopedDevice(device):
        _ = wp.empty(1, dtype=wp.int32, device=device)
        supported = ctypes.c_int(0)
        res = lib.cuDeviceGetAttribute(
            ctypes.byref(supported),
            ctypes.c_int(_CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED),
            ctypes.c_int(device.ordinal),
        )
        return res == 0 and supported.value != 0


def vmm_allocation_granularity(device: wp.Device) -> int:
    """Return the minimum CUDA VMM allocation granularity in bytes for ``device``."""
    lib = _load_libcuda()
    if lib is None:
        raise RuntimeError("CUDA driver VMM library is unavailable.")
    prop = _make_alloc_prop(device.ordinal)
    gran = ctypes.c_size_t(0)
    with wp.ScopedDevice(device):
        _cu_check(
            lib.cuMemGetAllocationGranularity(
                ctypes.byref(gran),
                ctypes.byref(prop),
                ctypes.c_int(_CU_MEM_ALLOC_GRANULARITY_MINIMUM),
            ),
            "cuMemGetAllocationGranularity",
        )
    return int(gran.value)


class CudaVmmBuffer:
    """Virtual-memory-backed GPU buffer that reserves address space and commits 2 MiB pages on demand."""

    def __init__(self, virtual_bytes: int, device: wp.Device, *, init_byte: int = 0):
        if virtual_bytes <= 0:
            raise ValueError(f"virtual_bytes must be positive, got {virtual_bytes}.")
        if not is_vmm_supported(device):
            raise RuntimeError(f"CUDA VMM is not supported on device {device}.")
        self._lib = _load_libcuda()
        self.device = device
        self._init_byte = int(init_byte) & 0xFF
        self._prop = _make_alloc_prop(device.ordinal)
        self._access = _CUmemAccessDesc(
            location=_CUmemLocation(type=_CU_MEM_LOCATION_TYPE_DEVICE, id=device.ordinal),
            flags=_CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        )
        self.granularity = vmm_allocation_granularity(device)
        self.virtual_bytes = _align_up(int(virtual_bytes), self.granularity)
        self._mapped_bytes = 0
        # Each chunk entry: [offset_ptr, delta, handle, needs_unmap, needs_release].
        self._chunks: list[list] = []
        self._closed = False
        self._tearing_down = False

        base = ctypes.c_uint64(0)
        with wp.ScopedDevice(device):
            _cu_check(
                self._lib.cuMemAddressReserve(
                    ctypes.byref(base),
                    ctypes.c_size_t(self.virtual_bytes),
                    ctypes.c_size_t(self.granularity),
                    ctypes.c_uint64(0),
                    ctypes.c_uint64(0),
                ),
                "cuMemAddressReserve",
            )
        self.base_ptr = int(base.value)

    @property
    def resident_bytes(self) -> int:
        return self._mapped_bytes

    @property
    def closed(self) -> bool:
        return self._closed

    def stage_map(self, byte_count: int, *, stream: wp.Stream) -> tuple[int, int, ctypes.c_uint64] | None:
        """Map and zero-initialize new tail pages up to ``byte_count``; returns a staged chunk for commit/rollback."""
        if self._closed or self._tearing_down:
            raise RuntimeError("Cannot map a closed or tearing-down CudaVmmBuffer.")
        if byte_count > self.virtual_bytes:
            raise ValueError(f"Requested {byte_count} bytes exceeds virtual reservation {self.virtual_bytes}.")
        if byte_count <= self._mapped_bytes:
            return None
        new_mapped = _align_up(int(byte_count), self.granularity)
        delta = new_mapped - self._mapped_bytes
        offset_ptr = self.base_ptr + self._mapped_bytes
        handle = ctypes.c_uint64(0)
        created = False
        mapped = False
        memset_queued = False
        try:
            with wp.ScopedDevice(self.device):
                _cu_check(
                    self._lib.cuMemCreate(
                        ctypes.byref(handle),
                        ctypes.c_size_t(delta),
                        ctypes.byref(self._prop),
                        ctypes.c_uint64(0),
                    ),
                    "cuMemCreate",
                )
                created = True
                _cu_check(
                    self._lib.cuMemMap(
                        ctypes.c_uint64(offset_ptr),
                        ctypes.c_size_t(delta),
                        ctypes.c_size_t(0),
                        handle,
                        ctypes.c_uint64(0),
                    ),
                    "cuMemMap",
                )
                mapped = True
                _cu_check(
                    self._lib.cuMemSetAccess(
                        ctypes.c_uint64(offset_ptr),
                        ctypes.c_size_t(delta),
                        ctypes.byref(self._access),
                        ctypes.c_size_t(1),
                    ),
                    "cuMemSetAccess",
                )
                _cu_check(
                    self._lib.cuMemsetD8Async(
                        ctypes.c_uint64(offset_ptr),
                        ctypes.c_ubyte(self._init_byte),
                        ctypes.c_size_t(delta),
                        ctypes.c_void_p(int(stream.cuda_stream)),
                    ),
                    "cuMemsetD8Async",
                )
                memset_queued = True
        except Exception as orig_exc:
            if mapped or created:
                pending = [offset_ptr, delta, handle, mapped, created]
                self._chunks.append(pending)
                cleanup_err: Exception | None = None
                try:
                    if memset_queued:
                        wp.synchronize_stream(stream)
                    if pending[3]:
                        rc_u = self._lib.cuMemUnmap(ctypes.c_uint64(offset_ptr), ctypes.c_size_t(delta))
                        if rc_u == 0:
                            pending[3] = False
                        else:
                            cleanup_err = RuntimeError(f"stage_map cleanup cuMemUnmap failed with CUDA error {rc_u}")
                    if pending[4]:
                        rc_r = self._lib.cuMemRelease(handle)
                        if rc_r == 0:
                            pending[4] = False
                        elif cleanup_err is None:
                            cleanup_err = RuntimeError(f"stage_map cleanup cuMemRelease failed with CUDA error {rc_r}")
                except Exception as exc:
                    if cleanup_err is None:
                        cleanup_err = exc
                if not pending[3] and not pending[4]:
                    self._chunks.remove(pending)
                else:
                    self._tearing_down = True
                    raise RuntimeError(f"VMM stage_map cleanup pending after error: {cleanup_err}") from orig_exc
            raise
        return (offset_ptr, delta, handle)

    def commit_staged(self, chunk: tuple[int, int, ctypes.c_uint64]) -> None:
        offset_ptr, delta, handle = chunk
        self._chunks.append([offset_ptr, delta, handle, True, True])
        self._mapped_bytes += delta

    def fill_resident_byte(self, byte_value: int, stream: wp.Stream | None = None) -> None:
        """Asynchronously fill all currently resident bytes with ``byte_value`` on ``stream``."""
        if self._closed:
            raise RuntimeError("Cannot fill a closed CudaVmmBuffer.")
        if self._tearing_down:
            raise RuntimeError("Cannot fill a tearing-down CudaVmmBuffer.")
        if self._mapped_bytes <= 0:
            return
        s = stream if stream is not None else wp.get_stream(self.device)
        with wp.ScopedDevice(self.device):
            _cu_check(
                self._lib.cuMemsetD8Async(
                    ctypes.c_uint64(self.base_ptr),
                    ctypes.c_ubyte(byte_value & 0xFF),
                    ctypes.c_size_t(self._mapped_bytes),
                    ctypes.c_void_p(int(s.cuda_stream)),
                ),
                "cuMemsetD8Async",
            )

    def zero_resident(self, stream: wp.Stream | None = None) -> None:
        """Asynchronously zero all currently resident bytes on ``stream``."""
        self.fill_resident_byte(0, stream)

    def rollback_staged(self, chunk: tuple[int, int, ctypes.c_uint64], *, stream: wp.Stream) -> None:
        """Quiesce any queued memset on ``stream``, then unmap and release a staged chunk."""
        offset_ptr, delta, handle = chunk
        pending = [offset_ptr, delta, handle, True, True]
        self._chunks.append(pending)
        first_err: Exception | None = None
        try:
            with wp.ScopedDevice(self.device):
                wp.synchronize_stream(stream)
                rc_u = self._lib.cuMemUnmap(ctypes.c_uint64(offset_ptr), ctypes.c_size_t(delta))
                if rc_u == 0:
                    pending[3] = False
                else:
                    first_err = RuntimeError(f"rollback cuMemUnmap failed with CUDA error {rc_u}")
                rc_r = self._lib.cuMemRelease(handle)
                if rc_r == 0:
                    pending[4] = False
                elif first_err is None:
                    first_err = RuntimeError(f"rollback cuMemRelease failed with CUDA error {rc_r}")
        except Exception as exc:
            if first_err is None:
                first_err = exc
        if not pending[3] and not pending[4]:
            self._chunks.remove(pending)
        else:
            self._tearing_down = True
            raise first_err if first_err is not None else RuntimeError("rollback left pending VMM cleanup")

    def view(
        self,
        shape: tuple[int, ...],
        dtype,
        *,
        strides: tuple[int, ...] | None = None,
    ) -> wp.array:
        if self._closed or self._tearing_down:
            raise RuntimeError("Cannot create view on a closed or tearing-down CudaVmmBuffer.")
        return wp.array(
            ptr=self.base_ptr,
            dtype=dtype,
            shape=shape,
            strides=strides,
            capacity=self.virtual_bytes,
            copy=False,
            device=self.device,
        )

    def close(self, *, streams: Sequence[wp.Stream] = (), best_effort: bool = False) -> None:
        if self._closed:
            return
        self._tearing_down = True
        first_err: Exception | None = None
        with wp.ScopedDevice(self.device):
            for st in streams:
                wp.synchronize_stream(st)
            wp.synchronize_device(self.device)
            remaining = []
            for entry in reversed(self._chunks):
                offset_ptr, delta, handle, needs_unmap, needs_release = entry
                if needs_unmap:
                    rc_unmap = self._lib.cuMemUnmap(ctypes.c_uint64(offset_ptr), ctypes.c_size_t(delta))
                    if rc_unmap == 0:
                        needs_unmap = False
                    elif first_err is None:
                        first_err = RuntimeError(f"cuMemUnmap failed with CUDA error {rc_unmap}")
                if needs_release:
                    rc_rel = self._lib.cuMemRelease(handle)
                    if rc_rel == 0:
                        needs_release = False
                    elif first_err is None:
                        first_err = RuntimeError(f"cuMemRelease failed with CUDA error {rc_rel}")
                if needs_unmap or needs_release:
                    remaining.append([offset_ptr, delta, handle, needs_unmap, needs_release])
            self._chunks = list(reversed(remaining))
            self._mapped_bytes = sum(entry[1] for entry in self._chunks if entry[3])
            if self.base_ptr and not self._chunks:
                rc_free = self._lib.cuMemAddressFree(
                    ctypes.c_uint64(self.base_ptr), ctypes.c_size_t(self.virtual_bytes)
                )
                if rc_free == 0:
                    self.base_ptr = 0
                elif first_err is None:
                    first_err = RuntimeError(f"cuMemAddressFree failed with CUDA error {rc_free}")
        if not self._chunks and self.base_ptr == 0:
            self._closed = True
        if first_err is not None and not best_effort:
            raise first_err

    def __del__(self) -> None:
        try:
            self.close(best_effort=True)
        except Exception:
            pass


class CudaVmmBufferGroup:
    """Atomically grows a group of same-row-count CudaVmmBuffers with full stream/event ordering and rollback."""

    def __init__(self, device: wp.Device, entries: Sequence[tuple[CudaVmmBuffer, int]]):
        self.device = device
        self._entries: list[tuple[CudaVmmBuffer, int]] = list(entries)
        self._init_event = wp.Event(device)

    @property
    def virtual_bytes(self) -> int:
        return sum(buf.virtual_bytes for buf, _ in self._entries)

    @property
    def resident_bytes(self) -> int:
        return sum(buf.resident_bytes for buf, _ in self._entries)

    @classmethod
    def ensure_mapped_groups(
        cls,
        device: wp.Device,
        groups_and_counts: Sequence[tuple[CudaVmmBufferGroup, int]],
        *,
        stream: wp.Stream | None = None,
        consumer_streams: Sequence[wp.Stream] = (),
        _fail_on_index: int | None = None,
    ) -> int:
        """Atomically map and initialize all buffers across multiple groups before committing any."""
        flat: list[tuple[CudaVmmBuffer, int, int]] = []
        first_event: wp.Event | None = None
        for grp, elem_count in groups_and_counts:
            if grp is None or not grp._entries:
                continue
            if first_event is None:
                first_event = grp._init_event
            for buf, bytes_per_elem in grp._entries:
                flat.append((buf, bytes_per_elem, int(elem_count)))
        if not flat:
            return 0
        init_stream = stream if stream is not None else wp.get_stream(device)
        seen_streams = {int(init_stream.cuda_stream)}
        with wp.ScopedDevice(device):
            for cs in consumer_streams:
                if cs is not None and int(cs.cuda_stream) not in seen_streams:
                    wp.synchronize_stream(cs)
                    seen_streams.add(int(cs.cuda_stream))
            staged: list[tuple[CudaVmmBuffer, tuple[int, int, ctypes.c_uint64]]] = []
            try:
                for idx, (buf, bytes_per_elem, elem_count) in enumerate(flat):
                    if _fail_on_index is not None and idx == _fail_on_index:
                        raise RuntimeError(f"Injected VMM failure on buffer index {idx}.")
                    chunk = buf.stage_map(elem_count * bytes_per_elem, stream=init_stream)
                    if chunk is not None:
                        staged.append((buf, chunk))
                if staged and first_event is not None:
                    init_stream.record_event(first_event)
                    for cs in consumer_streams:
                        if cs is not None and int(cs.cuda_stream) != int(init_stream.cuda_stream):
                            cs.wait_event(first_event)
            except Exception as orig_exc:
                rollback_err: Exception | None = None
                for buf, chunk in reversed(staged):
                    try:
                        buf.rollback_staged(chunk, stream=init_stream)
                    except Exception as exc:
                        if rollback_err is None:
                            rollback_err = exc
                if rollback_err is not None:
                    raise RuntimeError(f"VMM group rollback failed: {rollback_err}") from orig_exc
                raise
            delta_total = 0
            for buf, chunk in staged:
                buf.commit_staged(chunk)
                delta_total += chunk[1]
            return delta_total

    def ensure_mapped_elements(
        self,
        element_count: int,
        *,
        stream: wp.Stream | None = None,
        consumer_streams: Sequence[wp.Stream] = (),
        _fail_on_index: int | None = None,
    ) -> int:
        """Atomically map and zero all buffers in the group up to ``element_count`` elements."""
        return self.ensure_mapped_groups(
            self.device,
            [(self, int(element_count))],
            stream=stream,
            consumer_streams=consumer_streams,
            _fail_on_index=_fail_on_index,
        )

    @property
    def is_closed(self) -> bool:
        return all(buf.closed for buf, _ in self._entries)

    def close(self, *, streams: Sequence[wp.Stream] = (), best_effort: bool = False) -> None:
        first_err: Exception | None = None
        for buf, _ in self._entries:
            try:
                buf.close(streams=streams, best_effort=best_effort)
            except Exception as exc:
                if first_err is None:
                    first_err = exc
        if first_err is not None and not best_effort:
            raise first_err


_PENDING_PINNED_FREES: list[tuple[object, wp.Device, ctypes.c_void_p]] = []
_PENDING_PINNED_FREES_LOCK = threading.Lock()


def drain_pending_pinned_frees() -> int:
    """Retry freeing any pinned host allocations whose cleanup failed during construction; returns remaining count."""
    with _PENDING_PINNED_FREES_LOCK:
        idx = 0
        while idx < len(_PENDING_PINNED_FREES):
            lib, device, ptr = _PENDING_PINNED_FREES[idx]
            with wp.ScopedDevice(device):
                rc = lib.cuMemFreeHost(ptr)
            if rc == 0:
                # Retire successful entry immediately so later failures/exceptions never double-free it.
                _PENDING_PINNED_FREES.pop(idx)
            else:
                idx += 1
        return len(_PENDING_PINNED_FREES)


class CudaPinnedInt32:
    """Pinned host int32 buffer for low-latency D2H demand readback without NumPy/Warp allocation."""

    def __init__(self, count: int, device: wp.Device):
        self._lib = _load_libcuda()
        if self._lib is None:
            raise RuntimeError("CUDA driver library unavailable for CudaPinnedInt32.")
        self.device = device
        self.count = int(count)
        self._nbytes = self.count * 4
        self._ptr = ctypes.c_void_p(0)
        self._event = ctypes.c_void_p(0)
        self._closed = False
        with wp.ScopedDevice(device):
            _cu_check(
                self._lib.cuMemHostAlloc(ctypes.byref(self._ptr), ctypes.c_size_t(self._nbytes), ctypes.c_uint(0)),
                "cuMemHostAlloc",
            )
            # CU_EVENT_DISABLE_TIMING = 0x2 for minimal overhead.
            rc = self._lib.cuEventCreate(ctypes.byref(self._event), ctypes.c_uint(0x2))
            if rc != 0:
                rc_free = self._lib.cuMemFreeHost(self._ptr)
                if rc_free == 0:
                    self._ptr = ctypes.c_void_p(0)
                else:
                    # Retain a reachable retry owner if both event creation and host free fail.
                    with _PENDING_PINNED_FREES_LOCK:
                        _PENDING_PINNED_FREES.append((self._lib, self.device, self._ptr))
                    self._ptr = ctypes.c_void_p(0)
                _cu_check(rc, "cuEventCreate")
        self._arr = (ctypes.c_int32 * self.count).from_address(int(self._ptr.value))
        self._nbytes_c = ctypes.c_size_t(self._nbytes)
        self._cu_dtoh = self._lib.cuMemcpyDtoHAsync_v2
        self._cu_ev_rec = self._lib.cuEventRecord
        self._cu_ev_sync = self._lib.cuEventSynchronize
        self._cu_st_sync = self._lib.cuStreamSynchronize

    def read_from_device(self, dev_arr: wp.array, *, stream: wp.Stream | None = None) -> tuple[int, ...]:
        """Copy ``count`` int32 values from ``dev_arr`` asynchronously on ``stream`` and wait on an event."""
        if self._closed:
            raise RuntimeError("Cannot read into a closed CudaPinnedInt32.")
        st = stream if stream is not None else wp.get_stream(self.device)
        st_ptr = ctypes.c_void_p(int(st.cuda_stream))
        with wp.ScopedDevice(self.device):
            _cu_check(
                self._cu_dtoh(
                    self._ptr,
                    ctypes.c_uint64(int(dev_arr.ptr)),
                    self._nbytes_c,
                    st_ptr,
                ),
                "cuMemcpyDtoHAsync_v2",
            )
            rc = self._cu_ev_rec(self._event, st_ptr)
            if rc != 0:
                self._cu_st_sync(st_ptr)
                _cu_check(rc, "cuEventRecord")
            rc = self._cu_ev_sync(self._event)
            if rc != 0:
                self._cu_st_sync(st_ptr)
                _cu_check(rc, "cuEventSynchronize")
        return tuple(int(self._arr[i]) for i in range(self.count))

    def close(self) -> None:
        if self._closed:
            return
        first_err: tuple[int, str] | None = None
        with wp.ScopedDevice(self.device):
            if self._event.value:
                rc = self._lib.cuEventDestroy_v2(self._event)
                if rc == 0:
                    self._event = ctypes.c_void_p(0)
                elif first_err is None:
                    first_err = (rc, "cuEventDestroy_v2")
            if self._ptr.value:
                rc = self._lib.cuMemFreeHost(self._ptr)
                if rc == 0:
                    self._ptr = ctypes.c_void_p(0)
                elif first_err is None:
                    first_err = (rc, "cuMemFreeHost")
        if not self._event.value and not self._ptr.value:
            self._closed = True
        if first_err is not None:
            _cu_check(first_err[0], first_err[1])

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _make_alloc_prop(ordinal: int) -> _CUmemAllocationProp:
    prop = _CUmemAllocationProp()
    prop.type = _CU_MEM_ALLOCATION_TYPE_PINNED
    prop.requestedHandleTypes = 0
    prop.location.type = _CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = int(ordinal)
    return prop


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment
