# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Block-parallel solve of ``L L^T X = B`` for large articulations, one block per articulation or row chunk.

:func:`~newton._src.solvers.steel.kernels.trisolve_loop` substitutes with one thread per articulation, which for a few
hundred DOFs (a cable mechanism of rod and revolute joints) is a chain of ``n^2`` dependent loads. Here a block keeps
a compile-time chunk of ``R`` right-hand sides in shared memory and sweeps ``16``-column panels:

- each ``16 x 16`` diagonal panel is solved inside warp 0 with ``__syncwarp()`` (no block barrier);
- the trailing forward update stages ``32 x 16`` tiles of ``L`` into per-warp shared memory using coalesced row-major
  reads and updates all ``R`` right-hand sides in increasing column order;
- the trailing backward update streams ``L`` directly with coalesced row-major reads in decreasing row order.

Per right-hand side, every subtraction and pivot division executes in the exact order of the unblocked ``R = 1``
substitution, reducing block barriers by ``~8x`` per solve and amortizing ``L`` traffic and barriers over ``R`` rows
in ``Y = H^-1 J^T``.
"""

import functools

import warp as wp

from .friction_patches import WARP_DETERMINISM_OFF

wp.set_module_options(WARP_DETERMINISM_OFF)

MAX_DOFS = 4096
"""Largest articulation the block solve takes."""

BLOCK_DIM = 256
"""Maximum thread-block size; :func:`launch_config` picks a smaller multiple of 32 for smaller ``n``."""

_BUCKET_STEP = 256
"""Shared-memory DOF bucket granularity (bounds compiled variants to at most 16 up to ``MAX_DOFS``)."""

_SHARED_RHS_BUDGET_BYTES = 8192
"""Target shared-memory cap for batched RHS rows (``R > 1``), keeping occupancy high alongside ``s_L``."""


def launch_config(n_dofs: int, max_constraints: int | None = None, n_arts: int | None = None) -> tuple[int, int, int]:
    """Return ``(max_dofs_bucket, rhs_batch, block_dim)`` for a size group of ``n_dofs`` DOFs.

    ``max_dofs_bucket`` rounds ``n_dofs`` up to a multiple of 256 (at most 16 kernel variants up to ``MAX_DOFS``) so
    shared memory is sized to the bucket rather than a flat ``4096`` floats. For the single-RHS stage-3 solve
    (``max_constraints is None``), ``rhs_batch`` is ``1`` and ``block_dim`` scales up to 128/256 threads to minimize
    per-articulation latency. For the multi-row stage-4 ``Y = H^-1 J^T`` solve, ``block_dim`` stays compact
    (1 warp for ``n <= 512``, 2 warps above) so zero or minimal warps idle during the diagonal panel solve and
    per-warp ``L`` staging stays small (2.1-4.3 KiB), while ``rhs_batch`` picks the largest power of two in
    ``{1, 2, 4, 8}`` whose shared RHS buffer fits within 8 KiB without starving small articulation counts.
    """
    if n_dofs <= 0 or n_dofs > MAX_DOFS:
        raise ValueError(f"dense_trisolve supports 1 <= n_dofs <= {MAX_DOFS}, got {n_dofs}")
    maxn = min(MAX_DOFS, ((n_dofs + _BUCKET_STEP - 1) // _BUCKET_STEP) * _BUCKET_STEP)
    if max_constraints is None:
        block_dim = min(128 if n_dofs <= 512 else BLOCK_DIM, ((n_dofs + 31) // 32) * 32)
        return maxn, 1, block_dim
    block_dim = 32 if n_dofs <= 512 else 64
    # Clamp R by n_arts as a cheap proxy for keeping total grid blocks plentiful on small-world launches
    # (e.g. single-world scenes stay at R=1 instead of under-filling the GPU with a few wide chunks).
    rhs_batch = 1
    for cand in (8, 4, 2):
        if (
            cand <= max_constraints
            and (n_arts is None or cand <= n_arts)
            and cand * maxn * 4 <= _SHARED_RHS_BUDGET_BYTES
        ):
            rhs_batch = cand
            break
    return maxn, rhs_batch, block_dim


def chunk_count(max_constraints: int, rhs_batch: int) -> int:
    """Number of row chunks per articulation for ``hinv_jt_block_kernel``.

    Must match the ``chunks = (max_constraints + TS_R - 1) / TS_R`` formula in ``_ROWS_SOURCE``.
    """
    return (max_constraints + rhs_batch - 1) // rhs_batch


# In-place solve of L L^T s[r] = s[r] (r = 0 .. TS_R - 1) for n x n lower-triangular L.
# Forward sweeps 16-column panels with warp-0 diagonal solves and coalesced per-warp L staging for trailing rows;
# backward sweeps 16-row panels with warp-0 diagonal solves and direct coalesced row reads of L.
_TRISOLVE_LOOP = r"""
    if (n > 0) {
        const int warp_id = t >> 5;
        const int lane = t & 31;
        const int n_warps = nt >> 5;
        if (t == 0) {
            const float l00 = L[0];
            #pragma unroll
            for (int r = 0; r < TS_R; ++r) {
                s[r][0] = l00 != 0.0f ? s[r][0] / l00 : 0.0f;
            }
        }
        TS_SYNC();
        // Forward: L z = rhs, in 16-column panels.
        for (int i0 = 0; i0 < n; i0 += 16) {
            const int panel_len = (i0 + 16 < n) ? 16 : (n - i0);
            if (warp_id == 0) {
                for (int k = 0; k < panel_len - 1; ++k) {
                    const int i = i0 + k;
                    float zi[TS_R];
                    #pragma unroll
                    for (int r = 0; r < TS_R; ++r) zi[r] = s[r][i];
                    const int j = i + 1 + lane;
                    if (j < i0 + panel_len) {
                        const float lji = L[(size_t)j * n + i];
                        const bool pivot = (j == i + 1);
                        const float lnext = pivot ? L[(size_t)(i + 1) * n + (i + 1)] : 0.0f;
                        #pragma unroll
                        for (int r = 0; r < TS_R; ++r) {
                            float v = s[r][j] - lji * zi[r];
                            if (pivot) v = lnext != 0.0f ? v / lnext : 0.0f;
                            s[r][j] = v;
                        }
                    }
                    __syncwarp();
                }
            }
            TS_SYNC();
            if (i0 + 16 < n) {
                // i0 + 16 < n implies panel_len == 16.
                const int row_off = lane >> 4;
                const int col_off = lane & 15;
                for (int j0 = i0 + 16 + warp_id * 32; j0 < n; j0 += n_warps * 32) {
                    // Coalesced load of a 32 x 16 strip of L into per-warp shared memory.
                    #pragma unroll
                    for (int m = 0; m < 32; m += 2) {
                        const int r_loc = m + row_off;
                        const int j_load = j0 + r_loc;
                        s_L[warp_id][r_loc][col_off] =
                            (j_load < n) ? L[(size_t)j_load * n + (i0 + col_off)] : 0.0f;
                    }
                    __syncwarp();
                    const int j = j0 + lane;
                    if (j < n) {
                        float acc[TS_R];
                        #pragma unroll
                        for (int r = 0; r < TS_R; ++r) acc[r] = s[r][j];
                        #pragma unroll
                        for (int k = 0; k < 16; ++k) {
                            const float ljk = s_L[warp_id][lane][k];
                            #pragma unroll
                            for (int r = 0; r < TS_R; ++r) acc[r] -= ljk * s[r][i0 + k];
                        }
                        if (j == i0 + 16) {
                            const float lnext = L[(size_t)j * n + j];
                            #pragma unroll
                            for (int r = 0; r < TS_R; ++r) acc[r] = lnext != 0.0f ? acc[r] / lnext : 0.0f;
                        }
                        #pragma unroll
                        for (int r = 0; r < TS_R; ++r) s[r][j] = acc[r];
                    }
                    __syncwarp();
                }
                TS_SYNC();
            }
        }
        if (t == 0) {
            const float lnn = L[(size_t)(n - 1) * n + (n - 1)];
            #pragma unroll
            for (int r = 0; r < TS_R; ++r) {
                s[r][n - 1] = lnn != 0.0f ? s[r][n - 1] / lnn : 0.0f;
            }
        }
        TS_SYNC();
        // Backward: L^T x = z, in 16-row panels (L rows are already coalesced).
        for (int i_hi = n - 1; i_hi >= 0; i_hi -= 16) {
            const int i_lo = (i_hi >= 15) ? (i_hi - 15) : 0;
            const int panel_len = i_hi - i_lo + 1;
            if (warp_id == 0) {
                for (int k = panel_len - 1; k > 0; --k) {
                    const int i = i_lo + k;
                    float xi[TS_R];
                    #pragma unroll
                    for (int r = 0; r < TS_R; ++r) xi[r] = s[r][i];
                    const int col = i_lo + lane;
                    if (col < i) {
                        const float l_ik = L[(size_t)i * n + col];
                        const bool pivot = (col == i - 1);
                        const float lprev = pivot ? L[(size_t)(i - 1) * n + (i - 1)] : 0.0f;
                        #pragma unroll
                        for (int r = 0; r < TS_R; ++r) {
                            float v = s[r][col] - l_ik * xi[r];
                            if (pivot) v = lprev != 0.0f ? v / lprev : 0.0f;
                            s[r][col] = v;
                        }
                    }
                    __syncwarp();
                }
            }
            TS_SYNC();
            if (i_lo > 0) {
                // i_lo > 0 implies panel_len == 16.
                for (int col = t; col < i_lo; col += nt) {
                    float acc[TS_R];
                    #pragma unroll
                    for (int r = 0; r < TS_R; ++r) acc[r] = s[r][col];
                    #pragma unroll
                    for (int k = 15; k >= 0; --k) {
                        const int i = i_lo + k;
                        const float l_ik = L[(size_t)i * n + col];
                        #pragma unroll
                        for (int r = 0; r < TS_R; ++r) acc[r] -= l_ik * s[r][i];
                    }
                    if (col == i_lo - 1) {
                        const float lprev = L[(size_t)(i_lo - 1) * n + (i_lo - 1)];
                        #pragma unroll
                        for (int r = 0; r < TS_R; ++r) acc[r] = lprev != 0.0f ? acc[r] / lprev : 0.0f;
                    }
                    #pragma unroll
                    for (int r = 0; r < TS_R; ++r) s[r][col] = acc[r];
                }
                TS_SYNC();
            }
        }
    }
"""

_SOURCE = (
    r"""
#if defined(__CUDA_ARCH__)
    __shared__ float s[TS_R][TS_MAXN];
    // 17 pads the row stride so the lane-major read in the forward panel update is bank-conflict-free.
    __shared__ float s_L[TS_WARPS][32][17];
    const int art = group_to_art.data[group];
    if (articulation_active.data[art] == 0) return;
    const int start = articulation_dof_start.data[art];
    const int n = n_dofs;
    const int t = threadIdx.x, nt = blockDim.x;
    const float* L = &L_group.data[(size_t)group * n * n];
    for (int i = t; i < n; i += nt) s[0][i] = joint_tau.data[start + i];
    TS_SYNC();
"""
    + _TRISOLVE_LOOP
    + r"""
    for (int i = t; i < n; i += nt) joint_qdd.data[start + i] = s[0][i];
#endif
"""
)


def _specialize_source(template: str, max_dofs: int, rhs_batch: int, block_dim: int) -> str:
    if block_dim <= 0 or (block_dim % 32) != 0:
        raise ValueError(f"block_dim must be a positive multiple of 32, got {block_dim}")
    n_warps = block_dim // 32
    sync_op = "__syncwarp()" if n_warps == 1 else "__syncthreads()"
    defines = (
        f"#if defined(__CUDA_ARCH__)\n"
        f"#define TS_MAXN {max_dofs}\n"
        f"#define TS_R {rhs_batch}\n"
        f"#define TS_WARPS {n_warps}\n"
        f"#define TS_SYNC() {sync_op}\n"
    )
    return template.replace("#if defined(__CUDA_ARCH__)\n", defines, 1)


@functools.cache
def trisolve_block_kernel(max_dofs: int = MAX_DOFS, block_dim: int = BLOCK_DIM) -> wp.Kernel:
    """Kernel solving every articulation of one size group; launch tiled over the group with ``block_dim`` threads.

    The launch ``block_dim`` must equal the specialized ``block_dim`` (launching more than ``TS_WARPS * 32`` threads
    would index past ``s_L``).
    """
    source = _specialize_source(_SOURCE, max_dofs, 1, block_dim)

    @wp.func_native(source)
    def trisolve_block_native(
        group: int,
        L_group: wp.array3d[float],
        group_to_art: wp.array[int],
        articulation_dof_start: wp.array[int],
        n_dofs: int,
        joint_tau: wp.array[float],
        articulation_active: wp.array[int],
        joint_qdd: wp.array[float],
    ): ...

    def trisolve_block(
        L_group: wp.array3d[float],
        group_to_art: wp.array[int],
        articulation_dof_start: wp.array[int],
        n_dofs: int,
        joint_tau: wp.array[float],
        articulation_active: wp.array[int],
        joint_qdd: wp.array[float],
    ):
        group, _thread = wp.tid()
        trisolve_block_native(
            group, L_group, group_to_art, articulation_dof_start, n_dofs, joint_tau, articulation_active, joint_qdd
        )

    return wp.kernel(enable_backward=False, module="unique", module_options=WARP_DETERMINISM_OFF)(trisolve_block)


_ROWS_SOURCE = (
    r"""
#if defined(__CUDA_ARCH__)
    __shared__ float s[TS_R][TS_MAXN];
    // 17 pads the row stride so the lane-major read in the forward panel update is bank-conflict-free.
    __shared__ float s_L[TS_WARPS][32][17];
    if (max_constraints <= 0) return;
    // Matches chunk_count(max_constraints, TS_R) in Python.
    const int chunks = (max_constraints + TS_R - 1) / TS_R;
    const int idx = block / chunks;
    const int c0 = (block - idx * chunks) * TS_R;
    if (idx >= n_arts) return;
    const int art = group_to_art.data[idx];
    const int world = art_to_world.data[art];
    const int raw_live = world_constraint_count.data[world];
    const int live = raw_live < max_constraints ? raw_live : max_constraints;
    if (c0 >= live) return;
    const int valid_r = (live - c0 < TS_R) ? (live - c0) : TS_R;
    const int n = n_dofs;
    const int t = threadIdx.x, nt = blockDim.x;
    const float* L = &L_group.data[(size_t)idx * n * n];
    #pragma unroll
    for (int r = 0; r < TS_R; ++r) {
        if (r < valid_r) {
            const size_t row = ((size_t)idx * max_constraints + (c0 + r)) * n;
            for (int i = t; i < n; i += nt) s[r][i] = J_group.data[row + i];
        } else {
            for (int i = t; i < n; i += nt) s[r][i] = 0.0f;
        }
    }
    TS_SYNC();
"""
    + _TRISOLVE_LOOP
    + r"""
    #pragma unroll
    for (int r = 0; r < TS_R; ++r) {
        if (r < valid_r) {
            const size_t row = ((size_t)idx * max_constraints + (c0 + r)) * n;
            for (int i = t; i < n; i += nt) Y_group.data[row + i] = s[r][i];
        }
    }
    if (write_world != 0) {
        const int off = articulation_world_dof_offset.data[art];
        const int wd = J_world.shape[2];
        #pragma unroll
        for (int r = 0; r < TS_R; ++r) {
            if (r < valid_r) {
                const int c = c0 + r;
                const size_t row = ((size_t)idx * max_constraints + c) * n;
                const size_t wrow = ((size_t)world * J_world.shape[1] + c) * wd + off;
                for (int i = t; i < n; i += nt) {
                    J_world.data[wrow + i] = J_group.data[row + i];
                    Y_world.data[wrow + i] = s[r][i];
                }
            }
        }
    }
#endif
"""
)


@functools.cache
def hinv_jt_block_kernel(max_dofs: int = MAX_DOFS, rhs_batch: int = 1, block_dim: int = BLOCK_DIM) -> wp.Kernel:
    """``Y = H^-1 J^T`` for ``rhs_batch`` consecutive rows per block; launch tiled over
    ``n_arts * chunk_count(max_constraints, rhs_batch)`` with ``block_dim`` threads.
    Same arguments as ``hinv_jt_par_row``. The launch ``block_dim`` must equal the specialized ``block_dim``
    (launching more than ``TS_WARPS * 32`` threads would index past ``s_L``)."""
    source = _specialize_source(_ROWS_SOURCE, max_dofs, rhs_batch, block_dim)

    @wp.func_native(source)
    def hinv_jt_block_native(
        block: int,
        L_group: wp.array3d[float],
        J_group: wp.array3d[float],
        group_to_art: wp.array[int],
        art_to_world: wp.array[int],
        articulation_world_dof_offset: wp.array[int],
        world_constraint_count: wp.array[int],
        n_dofs: int,
        max_constraints: int,
        n_arts: int,
        write_world: int,
        Y_group: wp.array3d[float],
        J_world: wp.array3d[float],
        Y_world: wp.array3d[float],
    ): ...

    def hinv_jt_block(
        L_group: wp.array3d[float],
        J_group: wp.array3d[float],
        group_to_art: wp.array[int],
        art_to_world: wp.array[int],
        articulation_world_dof_offset: wp.array[int],
        world_constraint_count: wp.array[int],
        n_dofs: int,
        max_constraints: int,
        n_arts: int,
        write_world: int,
        Y_group: wp.array3d[float],
        J_world: wp.array3d[float],
        Y_world: wp.array3d[float],
    ):
        block, _thread = wp.tid()
        hinv_jt_block_native(
            block,
            L_group,
            J_group,
            group_to_art,
            art_to_world,
            articulation_world_dof_offset,
            world_constraint_count,
            n_dofs,
            max_constraints,
            n_arts,
            write_world,
            Y_group,
            J_world,
            Y_world,
        )

    return wp.kernel(enable_backward=False, module="unique", module_options=WARP_DETERMINISM_OFF)(hinv_jt_block)
