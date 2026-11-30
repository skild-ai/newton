# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Pinch blocks under the propagation response: the response's side of ``pinch``.

The propagation sweep solves each contact against the one body it touches, so a grasp converges at the mass ratio of
the squeezed body and what squeezes it. Which contacts form a block, the block solve and their evidence are shared with
the immediate response (``pinch``). This module supplies what is particular to the propagation rows:

- each candidate's diagonal parts and normals from its bodies' own responses (``pblock_mark``);
- the bodies' twist responses T in closed form (``pblock_fast_T``): an arm's cached pair responses, a rod chain's
  backward records (kernels._refine_chain_row), a free body's own response; bodies of different articulations do not
  respond to each other. A block with a pair none of these covers keeps the plain sweep
  (STATUS_NO_CLOSED_FORM, reported). A unit-wrench probe of the tree pass, exact for any tree, is the test reference
  for T (newton/tests/steel/_pinch_probe.py);
- the couplings and block matrices G = J T J^T, and the block solve right after a tree pass, whose impulse change
  reaches the joints through a second tree pass over the articulations it touched (a free body by its own response).

A solve with no candidate in any world runs the marking kernels and otherwise the exact path it takes without blocks
(the fused latency loop): the solver branches on the device (wp.capture_if).
"""

from __future__ import annotations

from functools import cache

import warp as wp

from .friction_patches import WARP_DETERMINISM_OFF
from .kernels import (
    PGS_CONSTRAINT_TYPE_CONTACT,
    _chain_B_apply,
    _contact_friction_rows,
    _response_apply,
    propagation_row_J,
    propagation_row_mu_of,
    propagation_row_type_of,
    propagation_row_unit,
)
from .pinch import (
    GCAP,
    INNER_PROPAGATION,
    KMAX,
    NB,
    NBODY,
    PinchSearch,
    lipschitz_snippet,
    local_body,
    mark_row,
    moving,
    solve_snippet,
)

wp.set_module_options({"enable_backward": False, **WARP_DETERMINISM_OFF})


@wp.func
def _is_contact_head(
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    row_contact: wp.array2d[int],
    world: int,
    i: int,
    count: int,
):
    rc = propagation_row_unit(row_contact, world, i)
    if rc >= 0:
        return (rc & 3) == 0
    if propagation_row_type_of(row_type, world, i) != PGS_CONSTRAINT_TYPE_CONTACT:
        return False
    return _contact_friction_rows(world, i, count, row_type, row_parent) == 2


@wp.func
def _row_side(
    J_a: wp.array3d[float],
    J_b: wp.array3d[float],
    row_contact: wp.array2d[int],
    cu: wp.array[float],
    world: int,
    i: int,
    side: int,
):
    if side == 0:
        return propagation_row_J(J_a, row_contact, cu, world, i, 0)
    return propagation_row_J(J_b, row_contact, cu, world, i, 1)


@wp.func
def _row_normal(
    J_a: wp.array3d[float],
    J_b: wp.array3d[float],
    row_contact: wp.array2d[int],
    cu: wp.array[float],
    world: int,
    i: int,
    side: int,
):
    """The unit direction a contact's normal impulse pushes the body on ``side`` (its row's linear part)."""
    Jx = _row_side(J_a, J_b, row_contact, cu, world, i, side)
    n = wp.vec3(Jx[0], Jx[1], Jx[2])
    length = wp.length(n)
    if length > 0.0:
        n = n / length
    return n


@wp.kernel(enable_backward=False)
def pblock_mark(
    count_in: wp.array[int],
    max_rows: int,
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    row_contact: wp.array2d[int],
    body_a: wp.array2d[int],
    body_b: wp.array2d[int],
    body_to_art: wp.array[int],
    J_a: wp.array3d[float],
    J_b: wp.array3d[float],
    cu: wp.array[float],
    body_response: wp.array3d[float],
    tau: float,
    # outputs
    row_flag: wp.array2d[int],
    side_n: wp.array2d[wp.vec3],
    box: wp.array2d[float],
):
    """One thread per row: a contact's diagonal parts g = J R J^T from each moving side's own response R, and the
    direction it pushes each side, for ``pinch.mark_row``."""
    world, i = wp.tid()
    count = wp.min(count_in[world], max_rows)
    if i >= count:
        return
    if not _is_contact_head(row_type, row_parent, row_contact, world, i, count):
        return
    ba = body_a[world, i]
    bb = body_b[world, i]
    ma = moving(ba, body_to_art)
    mb = moving(bb, body_to_art)
    if not ma or not mb:
        return
    if ma and mb:
        if body_to_art[ba] == body_to_art[bb]:
            return
    ga = float(0.0)
    gb = float(0.0)
    if ma:
        Ja = _row_side(J_a, J_b, row_contact, cu, world, i, 0)
        ga = wp.dot(Ja, _response_apply(body_response, ba, Ja))
    if mb:
        Jb = _row_side(J_a, J_b, row_contact, cu, world, i, 1)
        gb = wp.dot(Jb, _response_apply(body_response, bb, Jb))
    na = _row_normal(J_a, J_b, row_contact, cu, world, i, 0)
    nb = _row_normal(J_a, J_b, row_contact, cu, world, i, 1)
    mark_row(world, i, ba, bb, ga, gb, na, nb, tau, row_flag, side_n, box)


@wp.kernel(enable_backward=False)
def pblock_couple(
    cand_row: wp.array2d[int],
    cand_n: wp.array[int],
    blk_body: wp.array2d[int],
    blk_nb: wp.array[int],
    body_a: wp.array2d[int],
    body_b: wp.array2d[int],
    J_a: wp.array3d[float],
    J_b: wp.array3d[float],
    row_contact: wp.array2d[int],
    cu: wp.array[float],
    T: wp.array(dtype=float, ndim=4),
    # outputs
    gnn: wp.array3d[float],
):
    """For two candidate contacts p and q: their normal rows' entry of G. Only moving bodies respond, so two contacts
    never couple through a static one."""
    world, p, q = wp.tid()
    k = cand_n[world]
    if p >= k or q >= k or q < p:
        return
    nb = blk_nb[world]
    rp = cand_row[world, p]
    rq = cand_row[world, q]
    value = float(0.0)
    for x in range(2):
        bx = body_a[world, rp]
        if x == 1:
            bx = body_b[world, rp]
        jx = local_body(blk_body, nb, world, bx)
        Jr = _row_side(J_a, J_b, row_contact, cu, world, rp, x)
        for y in range(2):
            by = body_a[world, rq]
            if y == 1:
                by = body_b[world, rq]
            jy = local_body(blk_body, nb, world, by)
            Js = _row_side(J_a, J_b, row_contact, cu, world, rq, y)
            if jx >= 0 and jy >= 0:
                for c in range(6):
                    acc = float(0.0)
                    for kk in range(6):
                        acc += Jr[kk] * T[world, jy * 6 + c, jx, kk]
                    value += acc * Js[c]
    gnn[world, p, q] = value
    gnn[world, q, p] = value


@wp.kernel(enable_backward=False)
def pblock_build(
    blk_row: wp.array2d[int],
    blk_gs: wp.array2d[int],
    blk_goff: wp.array2d[int],
    blk_ng: wp.array[int],
    blk_body: wp.array2d[int],
    blk_nb: wp.array[int],
    body_a: wp.array2d[int],
    body_b: wp.array2d[int],
    J_a: wp.array3d[float],
    J_b: wp.array3d[float],
    row_contact: wp.array2d[int],
    cu: wp.array[float],
    T: wp.array(dtype=float, ndim=4),
    cfm: float,
    G_out: wp.array2d[float],
):
    world, slot = wp.tid()  # slot: one block row a of some group
    ng = blk_ng[world]
    nb = blk_nb[world]
    # find the group and local row of this slot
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
        for x in range(2):
            bx = body_a[world, ra]
            if x == 1:
                bx = body_b[world, ra]
            jx = local_body(blk_body, nb, world, bx)
            if jx < 0:
                continue
            Jr = _row_side(J_a, J_b, row_contact, cu, world, ra, x)
            for y in range(2):
                by = body_a[world, rb]
                if y == 1:
                    by = body_b[world, rb]
                jy = local_body(blk_body, nb, world, by)
                if jy < 0:
                    continue
                Js = _row_side(J_a, J_b, row_contact, cu, world, rb, y)
                for c in range(6):
                    s = float(0.0)
                    for k in range(6):
                        s += Jr[k] * T[world, jy * 6 + c, jx, k]
                    value += s * Js[c]
        if a == b:
            value += cfm
        G_out[world, off + a * n + b] = value


@wp.func
def _cache_slot(body_list: wp.array2d[int], cache_count: wp.array[int], cmax: int, world: int, body: int):
    n = wp.min(cache_count[world], cmax)
    for i in range(n):
        if body_list[world, i] == body:
            return i
    return -1


@wp.kernel(enable_backward=False)
def pblock_fast_T(
    blk_body: wp.array2d[int],
    blk_nb: wp.array[int],
    body_to_art: wp.array[int],
    cache_world_flag: wp.array[int],
    cache_count: wp.array[int],
    body_list: wp.array2d[int],
    art_eligible: wp.array[int],
    cache_B: wp.array4d[float],
    cached: int,
    chain_flag: wp.array[int],
    chain_pos: wp.array[int],
    CR: wp.array2d[float],
    body_response: wp.array3d[float],
    is_free: wp.array[int],
    # outputs
    T: wp.array(dtype=float, ndim=4),
    no_form: wp.array2d[int],
):
    """T[world, j * 6 + c, jb, k] in closed form: the arm's cached pair blocks, the chain's backward records.

    Bodies of different articulations do not respond to each other. Two links of one chain-shaped rod tree,
    ``s`` nearer the root and ``d`` deeper, couple through ``G = B_{s+1} ... B_d``: a wrench at ``d`` moves ``s`` by
    ``R_s G`` and one at ``s`` moves ``d`` by ``G^T R_s`` (see kernels._refine_chain_row).
    """
    world, j, jb = wp.tid()
    nb = blk_nb[world]
    if j >= nb or jb >= nb:
        return
    src = blk_body[world, j]
    dst = blk_body[world, jb]
    art = body_to_art[src]
    if art != body_to_art[dst]:
        for c in range(6):
            for k in range(6):
                T[world, j * 6 + c, jb, k] = 0.0
        return
    if src == dst and is_free.shape[0] > 1 and is_free[art] != 0:
        # A free body's response to a wrench on itself: its own exact response.
        for c in range(6):
            e = wp.spatial_vector()
            e[c] = 1.0
            out = _response_apply(body_response, src, e)
            for k2 in range(6):
                T[world, j * 6 + c, jb, k2] = out[k2]
        return
    cmax = cache_B.shape[1]
    if cached != 0 and cache_world_flag[world] != 0 and art_eligible[art] != 0:
        a = _cache_slot(body_list, cache_count, cmax, world, dst)
        b = _cache_slot(body_list, cache_count, cmax, world, src)
        if a >= 0 and b >= 0:
            for c in range(6):
                for k in range(6):
                    T[world, j * 6 + c, jb, k] = cache_B[world, a, b, k * 6 + c]
            return
    if art < chain_flag.shape[0] and chain_flag[art] != 0 and chain_pos[src] >= 0 and chain_pos[dst] >= 0:
        ps = chain_pos[src]
        pd = chain_pos[dst]
        for c in range(6):
            e = wp.spatial_vector()
            e[c] = 1.0
            out = wp.spatial_vector()
            if src == dst:
                out = _response_apply(body_response, src, e)
            elif pd < ps:
                # the target is nearer the root: R_dst G e, G walked from the source up to the target
                g = e
                k = ps
                while k > pd:
                    g = _chain_B_apply(CR, k, g, 0)
                    k -= 1
                out = _response_apply(body_response, dst, g)
            else:
                # the source is nearer the root: G^T R_src e, walked down to the target
                h = _response_apply(body_response, src, e)
                k = ps + 1
                while k <= pd:
                    h = _chain_B_apply(CR, k, h, 1)
                    k += 1
                out = h
            for k2 in range(6):
                T[world, j * 6 + c, jb, k2] = out[k2]
        return
    # No closed form for this pair. Its component keeps the plain sweep (pblock_group), but the pinch test still needs
    # defined couplings: a body's own exact response to itself, and none between the two.
    for c in range(6):
        e = wp.spatial_vector()
        e[c] = 1.0
        out = wp.spatial_vector()
        if src == dst:
            out = _response_apply(body_response, src, e)
        for k2 in range(6):
            T[world, j * 6 + c, jb, k2] = out[k2]
    no_form[world, j] = 1
    no_form[world, jb] = 1


ROWW = 16  # per block row: J_a (6), J_b (6), rhs, creg, mu, unused
WARP_WORLDS = 4


@wp.kernel(enable_backward=False)
def pblock_rows(
    blk_row: wp.array2d[int],
    blk_gs: wp.array2d[int],
    blk_ng: wp.array[int],
    blk_body: wp.array2d[int],
    blk_nb: wp.array[int],
    body_a: wp.array2d[int],
    body_b: wp.array2d[int],
    J_a: wp.array3d[float],
    J_b: wp.array3d[float],
    row_contact: wp.array2d[int],
    cu: wp.array[float],
    row_mu: wp.array2d[float],
    row_w: wp.array2d[float],
    eff_mass_inv: wp.array2d[float],
    rhs: wp.array2d[float],
    regularize: int,
    row_parent: wp.array2d[int],
    # outputs
    rowf: wp.array3d[float],
    rowi: wp.array3d[int],
):
    """Each block row's Jacobians, right-hand side, regularization and friction coefficient, once per solve.

    rowi: [row index, global body a, global body b, local body a, local body b]; slots follow the groups' order.
    """
    world, slot = wp.tid()
    ng = blk_ng[world]
    if ng == 0:
        return
    total = 3 * (blk_gs[world, ng] - blk_gs[world, 0])
    if slot >= total:
        return
    nb = blk_nb[world]
    ra = blk_row[world, slot // 3] + slot % 3
    Ja = _row_side(J_a, J_b, row_contact, cu, world, ra, 0)
    Jb = _row_side(J_a, J_b, row_contact, cu, world, ra, 1)
    for k in range(6):
        rowf[world, slot, k] = Ja[k]
        rowf[world, slot, 6 + k] = Jb[k]
    rowf[world, slot, 12] = rhs[world, ra]
    creg = float(0.0)
    if slot % 3 == 0 and regularize != 0 and row_w.shape[1] > 1:
        w = row_w[world, ra]
        e = eff_mass_inv[world, ra]
        if w > 0.0 and w < 1.0 and e > 0.0:
            creg = (1.0 - w) / (w * e)
    rowf[world, slot, 13] = creg
    mu = float(0.0)
    if slot % 3 == 0:
        mu = propagation_row_mu_of(row_mu, row_contact, cu, world, ra + 1)
    rowf[world, slot, 14] = mu
    ba = body_a[world, ra]
    bb = body_b[world, ra]
    rowi[world, slot, 0] = ra
    rowi[world, slot, 1] = ba
    rowi[world, slot, 2] = bb
    rowi[world, slot, 3] = local_body(blk_body, nb, world, ba)
    rowi[world, slot, 4] = local_body(blk_body, nb, world, bb)
    # A normal row's next patch partner: its block slot, or -2 - row for a partner outside the block (-1: none).
    nxt = int(-1)
    if slot % 3 == 0 and row_parent.shape[1] > 1:
        p = row_parent[world, ra]
        if p >= 0 and p != ra:
            nxt = -2 - p
            for t in range(0, total, 3):
                if blk_row[world, t // 3] == p:
                    nxt = t
    rowi[world, slot, 5] = nxt


@cache
def pblock_warp_solve_kernel():
    """One warp per world: each block's accelerated projected gradient on G, then the impulse change to the bodies."""
    SHG = 44 * 44
    snippet = f"""
#if defined(__CUDA_ARCH__)
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int world = tile * {WARP_WORLDS} + wid;
    if (world >= world_count) return;
    const int ng = blk_ng.data[world];
    if (ng == 0) return;
    __shared__ float s_u_all[{WARP_WORLDS} * {NB}];
    __shared__ float s_l0_all[{WARP_WORLDS} * {NB}];
    __shared__ float s_lam_all[{WARP_WORLDS} * {NB}];
    __shared__ float s_G_all[{WARP_WORLDS} * {SHG}];
    __shared__ float s_y_all[{WARP_WORLDS} * {NB}];
    __shared__ float s_g_all[{WARP_WORLDS} * {NB}];
    float* s_u = s_u_all + wid * {NB};
    float* s_l0 = s_l0_all + wid * {NB};
    float* s_lam = s_lam_all + wid * {NB};
    __shared__ float s_dp_all[{WARP_WORLDS} * {NBODY} * 6];
    float* s_dp = s_dp_all + wid * {NBODY} * 6;
    const float* Gw = G.data + (size_t)world * {GCAP};
    const float* RF = rowf.data + (size_t)world * {3 * KMAX} * {ROWW};
    const int* RI = rowi.data + (size_t)world * {3 * KMAX} * 6;
    float* lam = impulses.data + (size_t)world * max_rows;
    const int* parent = row_parent.data + (size_t)world * parent_stride;
    const int s0 = blk_gs.data[world * {KMAX + 1}];
    for (int g = 0; g < ng; ++g) {{
        const int c0 = blk_gs.data[world * {KMAX + 1} + g];
        const int bk = blk_gs.data[world * {KMAX + 1} + g + 1] - c0;
        const int n = 3 * bk;
        const float* Gglob = Gw + blk_goff.data[world * {KMAX + 1} + g];
        const int base = 3 * (c0 - s0);
        // A block that fits keeps G in shared memory: every iteration reads all of it.
        const float* Gg = Gglob;
        if (n * n <= {SHG}) {{
            float* sg = s_G_all + wid * {SHG};
            for (int e = lane; e < n * n; e += 32) sg[e] = Gglob[e];
            Gg = sg;
        }}
        __syncwarp();
        for (int a = lane; a < n; a += 32) {{
            const float* f = RF + (size_t)(base + a) * {ROWW};
            const int* q = RI + (base + a) * 6;
            float u = f[12];
            // A static side (body -1) does not move.
            if (q[1] >= 0) for (int k = 0; k < 6; ++k) u += f[k] * body_qd.data[(size_t)q[1] * 6 + k];
            if (q[2] >= 0) for (int k = 0; k < 6; ++k) u += f[6 + k] * body_qd.data[(size_t)q[2] * 6 + k];
            s_u[a] = u;
            s_l0[a] = lam[q[0]];
            s_lam[a] = s_l0[a];
        }}
        __syncwarp();
        {{
            // The block solve shared with the immediate response (pinch); the propagation rows' own parts:
            float* s_x = s_lam;
            float* s_y = s_y_all + wid * {NB};
            float* s_g = s_g_all + wid * {NB};
            auto creg_of = [&](int a) -> float {{ return a % 3 == 0 ? RF[(size_t)(base + a) * {ROWW} + 13] : 0.0f; }};
            auto mu_of = [&](int a) -> float {{ return RF[(size_t)(base + a) * {ROWW} + 14]; }};
            // The patch's other normal loads: partners in this block from the iterate x, the others from their stored
            // impulses. Partners are world block slots, or -2 - row outside the block.
            auto patch_load = [&](int a, const float* x) -> float {{
                float ld = 0.0f;
                const int self_row = RI[(base + a) * 6];
                int nx = RI[(base + a) * 6 + 5];
                for (int guard = 0; nx != -1 && guard < 64; ++guard) {{
                    int row;
                    if (nx >= 0) {{
                        row = RI[nx * 6];
                        if (row == self_row) break;
                        const int local = nx - base;
                        ld += (local >= 0 && local < n) ? x[local] : lam[row];
                        nx = RI[nx * 6 + 5];
                    }} else {{
                        row = -2 - nx;
                        if (row == self_row) break;
                        ld += lam[row];
                        const int p2 = parent[row];
                        nx = (p2 >= 0 && p2 != row) ? -2 - p2 : -1;
                    }}
                }}
                return ld;
            }};
            // G is fixed for the solve: its step size once, on the first solve after the blocks were built.
            float pinch_L = 0.0f;
            float* Ls = blk_L.data + (size_t)world * {KMAX} + g;
            if (compute_L) {{
{lipschitz_snippet()}
                if (lane == 0) *Ls = pinch_L;
            }} else {{
                pinch_L = *Ls;
            }}
{solve_snippet(INNER_PROPAGATION)}
        }}
        __syncwarp();
        for (int a = lane; a < n; a += 32) lam[RI[(base + a) * 6]] = s_lam[a];
        // The change reaches each body as one sum in row order, written by one lane: deterministic run to run.
        const int nb = blk_nb.data[world];
        for (int e = lane; e < nb * 6; e += 32) {{
            const int jb = e / 6, k = e - jb * 6;
            float acc = 0.0f;
            for (int a = 0; a < n; ++a) {{
                const float da = s_lam[a] - s_l0[a];
                if (da == 0.0f) continue;
                const float* f = RF + (size_t)(base + a) * {ROWW};
                const int* q = RI + (base + a) * 6;
                if (q[3] == jb) acc += f[k] * da;
                if (q[4] == jb) acc += f[6 + k] * da;
            }}
            s_dp[e] = acc;
            if (acc != 0.0f) body_impulses.data[(size_t)blk_body.data[world * {NBODY} + jb] * 6 + k] += acc;
        }}
        __syncwarp();
        // A free body never enters the tree pass (its pending impulses are flushed, the sweep moves it directly), so
        // the block moves it here by its own response: T of the body on itself.
        const float* Tw = T.data + (size_t)world * {NBODY * 6 * NBODY * 6};
        for (int e = lane; e < nb * 6; e += 32) {{
            const int jb = e / 6, k = e - jb * 6;
            const int body = blk_body.data[world * {NBODY} + jb];
            const int art = body_to_art.data[body];
            if (free_stride <= 1 || is_free.data[art] == 0) continue;
            float dv = 0.0f;
            for (int c = 0; c < 6; ++c) dv += Tw[((jb * 6 + c) * {NBODY} + jb) * 6 + k] * s_dp[jb * 6 + c];
            body_qd.data[(size_t)body * 6 + k] += dv;
        }}
        __syncwarp();
    }}
#endif
"""

    @wp.func_native(snippet)
    def pblock_warp_native(
        tile: int,
        world_count: int,
        blk_gs: wp.array2d[int],
        blk_goff: wp.array2d[int],
        blk_ng: wp.array[int],
        blk_body: wp.array2d[int],
        blk_nb: wp.array[int],
        G: wp.array2d[float],
        rowf: wp.array3d[float],
        rowi: wp.array3d[int],
        T: wp.array(dtype=float, ndim=4),
        body_to_art: wp.array[int],
        is_free: wp.array[int],
        free_stride: int,
        row_parent: wp.array2d[int],
        parent_stride: int,
        max_rows: int,
        friction: int,
        compute_L: int,
        blk_L: wp.array2d[float],
        body_qd: wp.array2d[float],
        impulses: wp.array2d[float],
        body_impulses: wp.array2d[float],
    ): ...

    def pblock_warp_template(
        world_count: int,
        blk_gs: wp.array2d[int],
        blk_goff: wp.array2d[int],
        blk_ng: wp.array[int],
        blk_body: wp.array2d[int],
        blk_nb: wp.array[int],
        G: wp.array2d[float],
        rowf: wp.array3d[float],
        rowi: wp.array3d[int],
        T: wp.array(dtype=float, ndim=4),
        body_to_art: wp.array[int],
        is_free: wp.array[int],
        free_stride: int,
        row_parent: wp.array2d[int],
        parent_stride: int,
        max_rows: int,
        friction: int,
        compute_L: int,
        blk_L: wp.array2d[float],
        body_qd: wp.array2d[float],
        impulses: wp.array2d[float],
        body_impulses: wp.array2d[float],
    ):
        tile, _t = wp.tid()
        pblock_warp_native(
            tile, world_count, blk_gs, blk_goff, blk_ng, blk_body, blk_nb, G, rowf, rowi, T, body_to_art, is_free, free_stride, row_parent,
            parent_stride, max_rows, friction, compute_L, blk_L, body_qd, impulses, body_impulses,
        )  # fmt: skip

    name = "pblock_warp_solve"
    pblock_warp_template.__name__ = name
    pblock_warp_template.__qualname__ = name
    return wp.kernel(enable_backward=False, module="unique", module_options=WARP_DETERMINISM_OFF)(pblock_warp_template)


@wp.kernel(enable_backward=False)
def pblock_activity(
    blk_row: wp.array2d[int],
    blk_n: wp.array[int],
    body_a: wp.array2d[int],
    body_b: wp.array2d[int],
    body_to_art: wp.array[int],
    sleep_active: wp.array[int],
    art_active: wp.array[int],
):
    """The articulations the second tree pass walks: those a block touched (and awake). Worlds without a block
    skip that pass entirely."""
    world = wp.tid()
    for p in range(blk_n[world]):
        r = blk_row[world, p]
        for x in range(2):
            b = body_a[world, r]
            if x == 1:
                b = body_b[world, r]
            if b < 0:
                continue
            art = body_to_art[b]
            if art >= 0 and (sleep_active.shape[0] <= 1 or sleep_active[art] != 0):
                art_active[art] = 1


class PropagationBlock:
    """Find, build and solve the pinch blocks of a propagation solve (the shared search in ``pinch.PinchSearch``)."""

    def __init__(self, solver):
        self.solver = solver
        w = solver._world_count
        dev = solver.model.device
        self.search = sr = PinchSearch(w, solver._propagation_max_constraints, solver.model.body_count, dev)
        # The search's buffers, under the names the kernels and tests use.
        self.cand_row, self.cand_n, self.status, self.gnn, self.no_form = (
            sr.cand_row,
            sr.cand_n,
            sr.status,
            sr.gnn,
            sr.no_form,
        )
        self.blk_row, self.blk_n, self.blk_gs, self.blk_goff = sr.blk_row, sr.blk_n, sr.blk_gs, sr.blk_goff
        self.blk_ng, self.blk_body, self.blk_nb = sr.blk_ng, sr.blk_body, sr.blk_nb
        self.any_candidate, self.any_block, self.stats = sr.any_candidate, sr.any_block, sr.stats
        arts = max(int(solver.model.articulation_count), 1)
        self.art_active = wp.zeros((arts,), dtype=wp.int32, device=dev)
        free = getattr(solver, "_is_free_rigid", None)
        self.is_free = free if free is not None else wp.zeros((1,), dtype=wp.int32, device=dev)
        self._ones = wp.zeros((1,), dtype=wp.int32, device=dev)
        self.T = wp.zeros((w, NBODY * 6, NBODY, 6), dtype=wp.float32, device=dev)
        self.G = wp.zeros((w, GCAP), dtype=wp.float32, device=dev)
        self.blk_L = wp.zeros((w, KMAX), dtype=wp.float32, device=dev)
        self.rowf = wp.zeros((w, 3 * KMAX, ROWW), dtype=wp.float32, device=dev)
        self.rowi = wp.zeros((w, 3 * KMAX, 6), dtype=wp.int32, device=dev)
        # Graph capture forbids host reads: a fixed count of body slots (worlds skip the slots they lack).
        self.nb_max = NBODY
        self._fresh = False

    @property
    def tau(self) -> float:
        return self.search.tau

    @tau.setter
    def tau(self, value: float) -> None:
        self.search.tau = float(value)

    def sleep_active(self) -> wp.array:
        act = self.solver._propagation_tree_activity
        return act if act is not None else self._ones

    def warn_fallbacks(self) -> None:
        self.search.warn_fallbacks()

    def find_candidates(self) -> None:
        """Stage one of a solve, every solve: the candidate contacts and their bodies; sets ``any_candidate``."""
        s = self.solver
        sr = self.search
        rows = s._propagation_max_constraints
        sr.begin()
        wp.launch(
            pblock_mark,
            dim=(s._world_count, rows),
            inputs=[
                s._propagation_constraint_count,
                rows,
                s._propagation_row_type,
                s._propagation_row_parent,
                s._propagation_row_contact,
                s._propagation_body_a,
                s._propagation_body_b,
                s._body_to_articulation,
                s._propagation_J_a,
                s._propagation_J_b,
                s._contact_units,
                s._propagation_body_response,
                float(sr.tau),
            ],
            outputs=[sr.row_flag, sr.side_n, sr.box],
            device=s.model.device,
        )
        sr.select(
            s._propagation_constraint_count, s._propagation_body_a, s._propagation_body_b, s._body_to_articulation
        )

    def prepare(self, regularize: bool = False) -> bool:
        """Stage two, when some world has a candidate: responses, couplings, the blocks and their matrices; sets
        ``any_block``."""
        s = self.solver
        dev = s.model.device
        w = s._world_count
        self.no_form.zero_()
        self.art_active.zero_()
        self._fast_T(self.T)
        wp.launch(
            pblock_couple,
            dim=(w, KMAX, KMAX),
            inputs=[
                self.cand_row,
                self.cand_n,
                self.blk_body,
                self.blk_nb,
                s._propagation_body_a,
                s._propagation_body_b,
                s._propagation_J_a,
                s._propagation_J_b,
                s._propagation_row_contact,
                s._contact_units,
                self.T,
            ],
            outputs=[self.gnn],
            device=dev,
        )
        self.search.form_blocks(s._propagation_body_a, s._propagation_body_b)
        wp.launch(pblock_activity, dim=w, inputs=[self.blk_row, self.blk_n, s._propagation_body_a,
                  s._propagation_body_b, s._body_to_articulation, self.sleep_active()], outputs=[self.art_active],
                  device=dev)  # fmt: skip
        wp.launch(
            pblock_build,
            dim=(w, 3 * KMAX),
            inputs=[
                self.blk_row,
                self.blk_gs,
                self.blk_goff,
                self.blk_ng,
                self.blk_body,
                self.blk_nb,
                s._propagation_body_a,
                s._propagation_body_b,
                s._propagation_J_a,
                s._propagation_J_b,
                s._propagation_row_contact,
                s._contact_units,
                self.T,
                float(s._cfm),
            ],
            outputs=[self.G],
            device=dev,
        )
        wp.launch(
            pblock_rows,
            dim=(w, 3 * KMAX),
            inputs=[
                self.blk_row,
                self.blk_gs,
                self.blk_ng,
                self.blk_body,
                self.blk_nb,
                s._propagation_body_a,
                s._propagation_body_b,
                s._propagation_J_a,
                s._propagation_J_b,
                s._propagation_row_contact,
                s._contact_units,
                s._propagation_row_mu,
                s._propagation_row_w,
                s._propagation_eff_mass_inv,
                s._propagation_rhs_for_block,
                int(regularize),
                s._propagation_row_parent,
            ],
            outputs=[self.rowf, self.rowi],
            device=dev,
        )
        self._fresh = True
        return True

    def _fast_T(self, T) -> None:
        s = self.solver
        dev = s.model.device
        chain_flag, chain_pos, CR = s._refine_chain_inputs()
        wp.launch(
            pblock_fast_T,
            dim=(s._world_count, self.nb_max, self.nb_max),
            inputs=[
                self.blk_body,
                self.blk_nb,
                s._body_to_articulation,
                s._propagation_cache_world_flag,
                s._propagation_cache_body_count,
                s._propagation_body_list,
                s._propagation_cache_art_eligible,
                s._propagation_cache_B,
                int(bool(s._propagation_cached_warps)),
                chain_flag,
                chain_pos,
                CR,
                s._propagation_body_response,
                self.is_free,
            ],
            outputs=[T, self.no_form],
            device=dev,
        )

    def solve(self, *, friction: bool) -> None:
        """Solve every block against the twists of the tree pass just run; the next tree pass installs the change."""
        s = self.solver
        parent = s._propagation_row_parent
        compute_L = int(self._fresh)
        self._fresh = False
        wp.launch_tiled(
            pblock_warp_solve_kernel(),
            dim=[(s._world_count + WARP_WORLDS - 1) // WARP_WORLDS],
            inputs=[
                s._world_count,
                self.blk_gs,
                self.blk_goff,
                self.blk_ng,
                self.blk_body,
                self.blk_nb,
                self.G,
                self.rowf,
                self.rowi,
                self.T,
                s._body_to_articulation,
                self.is_free,
                int(self.is_free.shape[0]),
                parent,
                int(parent.shape[1]),
                int(s._propagation_impulses.shape[1]),
                int(friction),
                compute_L,
                self.blk_L,
            ],
            outputs=[s._propagation_body_qd, s._propagation_impulses, s._propagation_body_impulses],
            block_dim=32 * WARP_WORLDS,
            device=s.model.device,
        )
