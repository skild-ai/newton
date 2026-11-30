# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Pinch blocks under the immediate response: the response's side of ``pinch``.

Every contact the immediate response solves between an articulation and another moving body is a dense row of the
world's generalized coordinates, with ``J`` and ``Y = H^-1 J^T`` (a free body held by a gripper included; contacts
between two free bodies are matrix-free rows and stay with the sweep). This module supplies, from those rows:

- each candidate's diagonal parts and normals (``_mark``): ``Y`` lives on the touched articulations only, so the part
  of ``J Y`` over one articulation's DOFs is that side's share of the diagonal;
- the couplings and block matrices, ``G = J Y`` (``_couple``, ``_build``), and each block's step size (``_lipschitz``);
- the block solve (``_solve``) against the world velocity, whose impulse change moves it by ``Y dlambda``.

The search runs once per step (the rows are fixed for the step); every sweep of the step then solves the blocks at its
iteration boundaries (``SolverSteel._launch_pgs_solve``), and a step without a block keeps the fused sweep.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import warp as wp

from .friction_patches import WARP_DETERMINISM_OFF
from .kernels import PGS_CONSTRAINT_TYPE_CONTACT, PGS_CONSTRAINT_TYPE_FRICTION
from .pinch import GCAP, INNER_IMMEDIATE, KMAX, NB, PinchSearch, lipschitz_snippet, mark_row, solve_snippet

wp.set_module_options({"enable_backward": False, **WARP_DETERMINISM_OFF})

WARP_WORLDS = 4


@wp.kernel(enable_backward=False)
def _mark(
    contact_count: wp.array[int],
    path: wp.array[int],
    contact_world: wp.array[int],
    slot: wp.array[int],
    shape0: wp.array[int],
    shape1: wp.array[int],
    shape_body: wp.array[int],
    normal: wp.array[wp.vec3],
    row_count: wp.array[int],
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    body_art: wp.array[int],
    dof_art: wp.array2d[int],
    J: wp.array3d[float],
    Y: wp.array3d[float],
    tau: float,
    # outputs
    body_a: wp.array2d[int],
    body_b: wp.array2d[int],
    row_flag: wp.array2d[int],
    side_n: wp.array2d[wp.vec3],
    box: wp.array2d[float],
):
    """One thread per dense contact with its sliding pair: its normal row's diagonal parts g = J Y over each side's
    articulation DOFs, and the direction it pushes each side, for ``pinch.mark_row``."""
    c = wp.tid()
    if c >= contact_count[0] or path[c] != 0 or slot[c] < 0:
        return
    world = contact_world[c]
    r = slot[c]
    m = wp.min(row_count[world], row_type.shape[1])
    if r + 2 >= m or row_type[world, r] != PGS_CONSTRAINT_TYPE_CONTACT:
        return
    if row_type[world, r + 1] != PGS_CONSTRAINT_TYPE_FRICTION or row_parent[world, r + 1] != r:
        return
    ba = int(-1)
    bb = int(-1)
    if shape0[c] >= 0:
        ba = shape_body[shape0[c]]
    if shape1[c] >= 0:
        bb = shape_body[shape1[c]]
    aa = int(-1)
    ab = int(-1)
    if ba >= 0:
        aa = body_art[ba]
    if bb >= 0:
        ab = body_art[bb]
    if aa < 0 or ab < 0 or aa == ab:
        return
    ga = float(0.0)
    gb = float(0.0)
    for d in range(J.shape[2]):
        art = dof_art[world, d]
        if art >= 0:
            jy = J[world, r, d] * Y[world, r, d]
            if art == aa:
                ga += jy
            elif art == ab:
                gb += jy
    body_a[world, r] = ba
    body_b[world, r] = bb
    n = normal[c]
    mark_row(world, r, ba, bb, ga, gb, -n, n, tau, row_flag, side_n, box)


@wp.kernel(enable_backward=False)
def _couple(
    cand_row: wp.array2d[int],
    cand_n: wp.array[int],
    J: wp.array3d[float],
    Y: wp.array3d[float],
    # outputs
    gnn: wp.array3d[float],
):
    """The candidates' normal rows' entries of G = J Y."""
    world, p, q = wp.tid()
    k = cand_n[world]
    if p >= k or q >= k or q < p:
        return
    rp = cand_row[world, p]
    rq = cand_row[world, q]
    value = float(0.0)
    for d in range(J.shape[2]):
        value += J[world, rp, d] * Y[world, rq, d]
    gnn[world, p, q] = value
    gnn[world, q, p] = value


@wp.kernel(enable_backward=False)
def _build(
    blk_row: wp.array2d[int],
    blk_gs: wp.array2d[int],
    blk_goff: wp.array2d[int],
    blk_ng: wp.array[int],
    J: wp.array3d[float],
    Y: wp.array3d[float],
    diag: wp.array2d[float],
    # outputs
    G: wp.array2d[float],
):
    """Each block's G = J Y, one thread per block row (its diagonal is the row's own, cfm included)."""
    world, slot = wp.tid()
    ng = blk_ng[world]
    g = int(-1)
    a = int(0)
    base = int(0)
    for q in range(ng):
        n = 3 * (blk_gs[world, q + 1] - blk_gs[world, q])
        if g < 0 and slot < base + n:
            g = q
            a = slot - base
        base += n
    if g < 0:
        return
    c0 = blk_gs[world, g]
    n = 3 * (blk_gs[world, g + 1] - c0)
    off = blk_goff[world, g]
    ra = blk_row[world, c0 + a // 3] + a % 3
    for b in range(n):
        rb = blk_row[world, c0 + b // 3] + b % 3
        value = float(0.0)
        if a == b:
            value = diag[world, ra]
        else:
            for d in range(J.shape[2]):
                value += J[world, ra, d] * Y[world, rb, d]
        G[world, off + a * n + b] = value


_ROW_ACCESS = """
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int world = tile * {WW} + wid;
    if (world >= world_count) return;
    const int ng = blk_ng.data[world];
    if (ng == 0) return;
    const int M = impulses.shape[1];
    const int off = world * M;
    const int* rows = blk_row.data + world * {KMAX};
    const int* gs = blk_gs.data + world * ({KMAX} + 1);
    const int* goff = blk_goff.data + world * ({KMAX} + 1);
    const bool weighted = regularize != 0 && row_w.shape[1] > 1;
    int pb_c0 = 0, pb_n = 0;
    const float* pb_G = G.data;
    auto creg_of = [&](int a) -> float {{
        if (a % 3 != 0 || !weighted) return 0.0f;
        const float w = row_w.data[off + rows[pb_c0 + a / 3]];
        return (w > 0.0f && w < 1.0f) ? (1.0f - w) / w * pb_G[a * pb_n + a] : 0.0f;
    }};
"""


@cache
def _lipschitz_kernel():
    snippet = (
        "\n#if defined(__CUDA_ARCH__)\n"
        + _ROW_ACCESS.format(WW=WARP_WORLDS, KMAX=KMAX)
        + f"""
    __shared__ float s_y_all[{WARP_WORLDS} * {NB}];
    __shared__ float s_g_all[{WARP_WORLDS} * {NB}];
    float* s_y = s_y_all + wid * {NB};
    float* s_g = s_g_all + wid * {NB};
    for (int g = 0; g < ng; ++g) {{
        pb_c0 = gs[g];
        pb_n = 3 * (gs[g + 1] - pb_c0);
        pb_G = G.data + (size_t)world * {GCAP} + goff[g];
        const int n = pb_n;
        const float* Gg = pb_G;
        float pinch_L = 0.0f;
{lipschitz_snippet()}
        if (lane == 0) blk_L.data[world * {KMAX} + g] = pinch_L;
        __syncwarp();
    }}
#endif
"""
    )

    @wp.func_native(snippet)
    def lipschitz_native(
        tile: int,
        world_count: int,
        blk_row: wp.array2d[int],
        blk_gs: wp.array2d[int],
        blk_goff: wp.array2d[int],
        blk_ng: wp.array[int],
        G: wp.array2d[float],
        impulses: wp.array2d[float],
        row_w: wp.array2d[float],
        regularize: int,
        blk_L: wp.array2d[float],
    ): ...

    def lipschitz(
        world_count: int,
        blk_row: wp.array2d[int],
        blk_gs: wp.array2d[int],
        blk_goff: wp.array2d[int],
        blk_ng: wp.array[int],
        G: wp.array2d[float],
        impulses: wp.array2d[float],
        row_w: wp.array2d[float],
        regularize: int,
        blk_L: wp.array2d[float],
    ):
        tile, _t = wp.tid()
        lipschitz_native(tile, world_count, blk_row, blk_gs, blk_goff, blk_ng, G, impulses, row_w, regularize, blk_L)

    lipschitz.__name__ = lipschitz.__qualname__ = "immediate_block_lipschitz"
    return wp.kernel(enable_backward=False, module="unique", module_options=WARP_DETERMINISM_OFF)(lipschitz)


@cache
def _solve_kernel():
    snippet = (
        "\n#if defined(__CUDA_ARCH__)\n"
        + _ROW_ACCESS.format(WW=WARP_WORLDS, KMAX=KMAX)
        + f"""
    __shared__ float s_u_all[{WARP_WORLDS} * {NB}];
    __shared__ float s_l0_all[{WARP_WORLDS} * {NB}];
    __shared__ float s_x_all[{WARP_WORLDS} * {NB}];
    __shared__ float s_y_all[{WARP_WORLDS} * {NB}];
    __shared__ float s_g_all[{WARP_WORLDS} * {NB}];
    float* s_u = s_u_all + wid * {NB};
    float* s_l0 = s_l0_all + wid * {NB};
    float* s_x = s_x_all + wid * {NB};
    float* s_y = s_y_all + wid * {NB};
    float* s_g = s_g_all + wid * {NB};
    const int D = J.shape[2];
    const size_t jy = (size_t)world * M * D;
    const int* dofs = world_dof_indices.data + (size_t)world * world_dof_indices.shape[1];
    float* lam = impulses.data + off;
    auto mu_of = [&](int a) -> float {{ return row_mu.data[off + rows[pb_c0 + a / 3] + 1]; }};
    // The patch's other normal loads: partners in this block from the iterate x, the others from their impulses.
    auto patch_load = [&](int a, const float* x) -> float {{
        const int rn = rows[pb_c0 + a / 3];
        float ld = 0.0f;
        int p = row_parent.data[off + rn];
        for (int guard = 0; p >= 0 && p != rn && guard < 64; ++guard) {{
            float v = lam[p];
            for (int c = 0; 3 * c < pb_n; ++c)
                if (rows[pb_c0 + c] == p) v = x[3 * c];
            ld += v;
            p = row_parent.data[off + p];
        }}
        return ld;
    }};
    for (int g = 0; g < ng; ++g) {{
        pb_c0 = gs[g];
        pb_n = 3 * (gs[g + 1] - pb_c0);
        pb_G = G.data + (size_t)world * {GCAP} + goff[g];
        const int n = pb_n;
        const float* Gg = pb_G;
        for (int a = lane; a < n; a += 32) {{
            const int ra = rows[pb_c0 + a / 3] + a % 3;
            const float* Ja = J.data + jy + (size_t)ra * D;
            float u = rhs.data[off + ra];
            for (int d = 0; d < D; ++d) {{
                const int gd = dofs[d];
                if (gd >= 0) u += Ja[d] * v_out.data[gd];
            }}
            s_u[a] = u;
            s_l0[a] = lam[ra];
            s_x[a] = s_l0[a];
        }}
        __syncwarp();
        const float pinch_L = blk_L.data[world * {KMAX} + g];
{solve_snippet(INNER_IMMEDIATE)}
        for (int a = lane; a < n; a += 32) lam[rows[pb_c0 + a / 3] + a % 3] = s_x[a];
        // The world velocity moves by Y dlambda; each DOF is one lane's sum in row order (deterministic run to run).
        for (int d = lane; d < D; d += 32) {{
            const int gd = dofs[d];
            if (gd < 0) continue;
            float dv = 0.0f;
            for (int a = 0; a < n; ++a) {{
                const float da = s_x[a] - s_l0[a];
                if (da != 0.0f) dv += Y.data[jy + (size_t)(rows[pb_c0 + a / 3] + a % 3) * D + d] * da;
            }}
            v_out.data[gd] += dv;
        }}
        __syncwarp();
    }}
#endif
"""
    )

    @wp.func_native(snippet)
    def solve_native(
        tile: int,
        world_count: int,
        blk_row: wp.array2d[int],
        blk_gs: wp.array2d[int],
        blk_goff: wp.array2d[int],
        blk_ng: wp.array[int],
        G: wp.array2d[float],
        blk_L: wp.array2d[float],
        J: wp.array3d[float],
        Y: wp.array3d[float],
        rhs: wp.array2d[float],
        row_w: wp.array2d[float],
        row_mu: wp.array2d[float],
        row_parent: wp.array2d[int],
        world_dof_indices: wp.array2d[int],
        regularize: int,
        friction: int,
        impulses: wp.array2d[float],
        v_out: wp.array[float],
    ): ...

    def solve(
        world_count: int,
        blk_row: wp.array2d[int],
        blk_gs: wp.array2d[int],
        blk_goff: wp.array2d[int],
        blk_ng: wp.array[int],
        G: wp.array2d[float],
        blk_L: wp.array2d[float],
        J: wp.array3d[float],
        Y: wp.array3d[float],
        rhs: wp.array2d[float],
        row_w: wp.array2d[float],
        row_mu: wp.array2d[float],
        row_parent: wp.array2d[int],
        world_dof_indices: wp.array2d[int],
        regularize: int,
        friction: int,
        impulses: wp.array2d[float],
        v_out: wp.array[float],
    ):
        tile, _t = wp.tid()
        solve_native(
            tile, world_count, blk_row, blk_gs, blk_goff, blk_ng, G, blk_L, J, Y, rhs, row_w, row_mu, row_parent,
            world_dof_indices, regularize, friction, impulses, v_out,
        )  # fmt: skip

    solve.__name__ = solve.__qualname__ = "immediate_block_solve"
    return wp.kernel(enable_backward=False, module="unique", module_options=WARP_DETERMINISM_OFF)(solve)


class ImmediateBlock:
    """Find, build and solve the pinch blocks of the immediate response's dense rows (the search in ``pinch``)."""

    def __init__(self, solver):
        model = solver.model
        self.device = model.device
        self.worlds = solver._world_count
        self.rows = int(solver._articulation_constraint_max)
        self.search = sr = PinchSearch(self.worlds, self.rows, model.body_count, self.device)
        self.G = wp.zeros((self.worlds, GCAP), dtype=float, device=self.device)
        self.blk_L = wp.zeros((self.worlds, KMAX), dtype=float, device=self.device)
        self.body_a = wp.full((self.worlds, self.rows), -1, dtype=wp.int32, device=self.device)
        self.body_b = wp.full((self.worlds, self.rows), -1, dtype=wp.int32, device=self.device)
        # Each world DOF's articulation and each body's (-1 for one the solve does not move).
        responding = solver._articulation_response_dof_count.numpy()
        joint_art = model.joint_articulation.numpy()
        qd_start = model.joint_qd_start.numpy()
        dof_art_global = np.full(max(int(qd_start[-1]), 1), -1, dtype=np.int32)
        body_art = np.full(max(model.body_count, 1), -1, dtype=np.int32)
        child = model.joint_child.numpy()
        for j in range(model.joint_count):
            art = int(joint_art[j])
            if art >= 0 and responding[art] > 0:
                dof_art_global[qd_start[j] : qd_start[j + 1]] = art
                if child[j] >= 0:
                    body_art[child[j]] = art
        indices = solver._world_dof_indices.numpy().reshape(self.worlds, -1)
        dof_art = np.where(indices >= 0, dof_art_global[np.maximum(indices, 0)], -1).astype(np.int32)
        self.dof_art = wp.array(dof_art, dtype=wp.int32, device=self.device)
        self.body_art = wp.array(body_art, dtype=wp.int32, device=self.device)
        self.any_block = sr.any_block
        self._regularize = 0

    def prepare(self, solver, contacts, regularize: bool) -> None:
        """This step's blocks, their matrices and step sizes: the rows are fixed for the step."""
        sr = self.search
        sr.begin()
        sr.any_block.zero_()
        if contacts is not None and contacts.rigid_contact_max:
            wp.launch(
                _mark,
                dim=contacts.rigid_contact_max,
                inputs=[
                    contacts.rigid_contact_count,
                    solver._contact_path,
                    solver._contact_world,
                    solver._contact_slot,
                    contacts.rigid_contact_shape0,
                    contacts.rigid_contact_shape1,
                    solver.model.shape_body,
                    contacts.rigid_contact_normal,
                    solver._constraint_count,
                    solver._row_type,
                    solver._row_parent,
                    self.body_art,
                    self.dof_art,
                    solver._J_world,
                    solver._Y_world,
                    float(sr.tau),
                ],
                outputs=[self.body_a, self.body_b, sr.row_flag, sr.side_n, sr.box],
                device=self.device,
            )
        sr.select(solver._constraint_count, self.body_a, self.body_b, self.body_art)
        wp.launch(
            _couple,
            dim=(self.worlds, KMAX, KMAX),
            inputs=[sr.cand_row, sr.cand_n, solver._J_world, solver._Y_world],
            outputs=[sr.gnn],
            device=self.device,
        )
        sr.form_blocks(self.body_a, self.body_b)
        wp.launch(
            _build,
            dim=(self.worlds, 3 * KMAX),
            inputs=[sr.blk_row, sr.blk_gs, sr.blk_goff, sr.blk_ng, solver._J_world, solver._Y_world, solver._diag],
            outputs=[self.G],
            device=self.device,
        )
        self._regularize = int(regularize)
        # The step size bounds G plus the regularization of either pass (it only adds to the diagonal).
        wp.launch_tiled(
            _lipschitz_kernel(),
            dim=[(self.worlds + WARP_WORLDS - 1) // WARP_WORLDS],
            inputs=[
                self.worlds,
                sr.blk_row,
                sr.blk_gs,
                sr.blk_goff,
                sr.blk_ng,
                self.G,
                solver._impulses,
                solver._row_w,
                1,
            ],
            outputs=[self.blk_L],
            block_dim=32 * WARP_WORLDS,
            device=self.device,
        )

    def solve(self, solver, rhs, *, friction: bool) -> None:
        """Solve every block against the current world velocity and move it by the impulse change."""
        sr = self.search
        wp.launch_tiled(
            _solve_kernel(),
            dim=[(self.worlds + WARP_WORLDS - 1) // WARP_WORLDS],
            inputs=[
                self.worlds,
                sr.blk_row,
                sr.blk_gs,
                sr.blk_goff,
                sr.blk_ng,
                self.G,
                self.blk_L,
                solver._J_world,
                solver._Y_world,
                rhs,
                solver._row_w,
                solver._row_mu,
                solver._row_parent,
                solver._world_dof_indices,
                self._regularize,
                int(friction),
            ],
            outputs=[solver._impulses, solver._v_out],
            block_dim=32 * WARP_WORLDS,
            device=self.device,
        )
