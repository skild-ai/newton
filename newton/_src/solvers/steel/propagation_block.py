# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Pinch blocks for the propagation response.

A contact between two articulations (a gripper finger on a cable link) is solved by the propagation sweep against
each body's own response, so a light link squeezed between heavy jaws converges at the mass ratio. A pinch block
gathers a world's coupled contacts by grasp (the heavier body's articulation), takes their exact Delassus block
G = J A^-1 J^T, solves it right after a tree pass (an accelerated projected gradient on one warp per world, with the
sweep's contact model), and hands the impulse change to a second tree pass, which carries it through both
articulations.

G is assembled in closed form from the twist responses T between the block's bodies: an arm's cached pair responses
(propagation_cache_B) and a rod chain's backward records (see kernels._refine_chain_row); bodies of different
articulations do not respond to each other. A world with a pair neither covers drops its blocks
(STATUS_NO_CLOSED_FORM). A unit-wrench probe of the ordinary tree pass, exact for any tree, is kept as the reference
(g_source "probe" or "check").
"""

from __future__ import annotations

from functools import cache

import warp as wp

from .friction import FRICTION_PAIR_CUDA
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

KMAX = 64  # coupled contacts per world
KG = 32  # contacts per group
NBODY = 16  # distinct bodies per world
GCAP = (KMAX // KG) * (3 * KG) * (3 * KG)
STATUS_OVERFLOW = 1
STATUS_NO_CLOSED_FORM = 2  # a block pair neither the arm cache nor the chain records cover: block off for the world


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
def _local_body(bodies: wp.array2d[int], nb: int, world: int, body: int):
    for j in range(nb):
        if bodies[world, j] == body:
            return j
    return -1


@wp.kernel(enable_backward=False)
def pblock_collect(
    count_in: wp.array[int],
    max_rows: int,
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    row_contact: wp.array2d[int],
    body_a: wp.array2d[int],
    body_b: wp.array2d[int],
    body_to_art: wp.array[int],
    body_mass: wp.array[float],
    nbody_cap: int,
    # outputs
    blk_row: wp.array2d[int],
    blk_tag: wp.array2d[int],
    blk_n: wp.array[int],
    blk_gs: wp.array2d[int],
    blk_goff: wp.array2d[int],
    blk_ng: wp.array[int],
    blk_body: wp.array2d[int],
    blk_nb: wp.array[int],
    status: wp.array[int],
):
    world = wp.tid()
    count = wp.min(count_in[world], max_rows)
    k = int(0)
    nb = int(0)
    flags = int(0)
    for i in range(count):
        if not _is_contact_head(row_type, row_parent, row_contact, world, i, count):
            continue
        ba = body_a[world, i]
        bb = body_b[world, i]
        if ba < 0 or bb < 0:
            continue
        aa = body_to_art[ba]
        ab = body_to_art[bb]
        if aa < 0 or ab < 0 or aa == ab:
            continue
        ja = _local_body(blk_body, nb, world, ba)
        jb = _local_body(blk_body, nb, world, bb)
        need = int(0)
        if ja < 0:
            need += 1
        if jb < 0:
            need += 1
        if k == KMAX or nb + need > nbody_cap:
            flags = flags | STATUS_OVERFLOW
            continue
        if ja < 0:
            blk_body[world, nb] = ba
            nb += 1
        if jb < 0:
            blk_body[world, nb] = bb
            nb += 1
        tag = aa
        if body_mass[bb] > body_mass[ba]:
            tag = ab
        # insertion by tag, keeping row order within a tag
        q = k
        while q > 0 and blk_tag[world, q - 1] > tag:
            blk_row[world, q] = blk_row[world, q - 1]
            blk_tag[world, q] = blk_tag[world, q - 1]
            q -= 1
        blk_row[world, q] = i
        blk_tag[world, q] = tag
        k += 1
    g = int(0)
    blk_gs[world, 0] = 0
    blk_goff[world, 0] = 0
    start = int(0)
    for q in range(1, k + 1):
        if q == k or blk_tag[world, q] != blk_tag[world, q - 1] or q - start == KG:
            n = 3 * (q - start)
            blk_goff[world, g + 1] = blk_goff[world, g] + n * n
            g += 1
            blk_gs[world, g] = q
            start = q
    blk_n[world] = k
    blk_ng[world] = g
    blk_nb[world] = nb
    status[world] = flags


@wp.kernel(enable_backward=False)
def pblock_probe_set(
    blk_body: wp.array2d[int],
    blk_nb: wp.array[int],
    j: int,
    c: int,
    body_impulses: wp.array2d[float],
):
    world = wp.tid()
    if j < blk_nb[world]:
        body_impulses[blk_body[world, j], c] = 1.0


@wp.kernel(enable_backward=False)
def pblock_probe_read(
    blk_body: wp.array2d[int],
    blk_nb: wp.array[int],
    j: int,
    c: int,
    body_qd: wp.array2d[float],
    body_qd0: wp.array2d[float],
    T: wp.array(dtype=float, ndim=4),
):
    # T[world, (j * 6 + c), jb, k]: twist component k at block body jb from a unit wrench component c at block body j
    world, jb = wp.tid()
    nb = blk_nb[world]
    if j >= nb or jb >= nb:
        return
    b = blk_body[world, jb]
    for k in range(6):
        T[world, j * 6 + c, jb, k] = body_qd[b, k] - body_qd0[b, k]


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
            jx = _local_body(blk_body, nb, world, bx)
            if jx < 0:
                continue
            Jr = _row_side(J_a, J_b, row_contact, cu, world, ra, x)
            for y in range(2):
                by = body_a[world, rb]
                if y == 1:
                    by = body_b[world, rb]
                jy = _local_body(blk_body, nb, world, by)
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


@wp.kernel(enable_backward=False)
def pblock_check(
    blk_row: wp.array2d[int],
    blk_gs: wp.array2d[int],
    blk_goff: wp.array2d[int],
    blk_ng: wp.array[int],
    blk_n: wp.array[int],
    status: wp.array[int],
    G_in: wp.array2d[float],
    body_a: wp.array2d[int],
    body_b: wp.array2d[int],
    J_a: wp.array3d[float],
    J_b: wp.array3d[float],
    row_contact: wp.array2d[int],
    cu: wp.array[float],
    body_response: wp.array3d[float],
    cfm: float,
    stats: wp.array[float],
):
    # stats: [0] max relative diag error vs the exact per-body response, [1] max relative asymmetry,
    # [2] solves with an overflowing world, [3] block contacts seen
    world = wp.tid()
    for g in range(blk_ng[world]):
        c0 = blk_gs[world, g]
        n = 3 * (blk_gs[world, g + 1] - c0)
        off = blk_goff[world, g]
        for a in range(n):
            ra = blk_row[world, c0 + a // 3] + a % 3
            Ja = _row_side(J_a, J_b, row_contact, cu, world, ra, 0)
            Jb = _row_side(J_a, J_b, row_contact, cu, world, ra, 1)
            ra_b = _response_apply(body_response, body_a[world, ra], Ja)
            rb_b = _response_apply(body_response, body_b[world, ra], Jb)
            d = float(0.0)
            for k in range(6):
                d += Ja[k] * ra_b[k] + Jb[k] * rb_b[k]
            gii = G_in[world, off + a * n + a] - cfm
            if d > 0.0:
                wp.atomic_max(stats, 0, wp.abs(gii - d) / d)
            for b in range(a + 1, n):
                x = G_in[world, off + a * n + b]
                y = G_in[world, off + b * n + a]
                scale = wp.sqrt(wp.abs(G_in[world, off + a * n + a] * G_in[world, off + b * n + b])) + 1.0e-12
                wp.atomic_max(stats, 1, wp.abs(x - y) / scale)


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
    # outputs
    T: wp.array(dtype=float, ndim=4),
    status: wp.array[int],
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
    wp.atomic_or(status, world, STATUS_NO_CLOSED_FORM)


@wp.kernel(enable_backward=False)
def pblock_drop_unsupported(status: wp.array[int], blk_ng: wp.array[int], blk_nb: wp.array[int]):
    world = wp.tid()
    if status[world] & STATUS_NO_CLOSED_FORM:
        blk_ng[world] = 0
        blk_nb[world] = 0


@wp.kernel(enable_backward=False)
def pblock_compare_T(
    blk_nb: wp.array[int],
    T_a: wp.array(dtype=float, ndim=4),
    T_b: wp.array(dtype=float, ndim=4),
    stats: wp.array[float],
):
    world, row = wp.tid()
    nb = blk_nb[world]
    if row >= nb * 6:
        return
    for jb in range(nb):
        for k in range(6):
            x = T_a[world, row, jb, k]
            y = T_b[world, row, jb, k]
            wp.atomic_max(stats, 5, wp.abs(x - y) / wp.max(wp.abs(T_b[world, row, row // 6, row % 6]), 1.0e-12))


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
    rowi[world, slot, 3] = _local_body(blk_body, nb, world, ba)
    rowi[world, slot, 4] = _local_body(blk_body, nb, world, bb)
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
    """One warp per world: each group's projected Gauss-Seidel on G, then the impulse change to the bodies."""
    NB = 3 * KG
    SHG = 44 * 44
    snippet = f"""
#if defined(__CUDA_ARCH__)
{FRICTION_PAIR_CUDA}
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
    __shared__ float s_fp_all[{WARP_WORLDS} * {KG} * 5];
    __shared__ float s_y_all[{WARP_WORLDS} * {NB}];
    __shared__ float s_g_all[{WARP_WORLDS} * {NB}];
    float* s_u = s_u_all + wid * {NB};
    float* s_l0 = s_l0_all + wid * {NB};
    float* s_lam = s_lam_all + wid * {NB};
    float* s_fp = s_fp_all + wid * {KG} * 5;
    const float* Gw = G.data + (size_t)world * {GCAP};
    const float* RF = rowf.data + (size_t)world * {3 * KMAX} * {ROWW};
    const int* RI = rowi.data + (size_t)world * {3 * KMAX} * 6;
    float* lam = impulses.data + (size_t)world * max_rows;
    const int* parent = row_parent.data + (size_t)world * parent_stride;
    const bool per_row_parent = parent_stride > 1;
    const int s0 = blk_gs.data[world * {KMAX + 1}];
    for (int g = 0; g < ng; ++g) {{
        const int c0 = blk_gs.data[world * {KMAX + 1} + g];
        const int bk = blk_gs.data[world * {KMAX + 1} + g + 1] - c0;
        const int n = 3 * bk;
        const float* Gglob = Gw + blk_goff.data[world * {KMAX + 1} + g];
        const int base = 3 * (c0 - s0);
        // A group that fits keeps G in shared memory: the serial inner loop reads it every step.
        const float* Gg = Gglob;
        if (n * n <= {SHG}) {{
            float* sg = s_G_all + wid * {SHG};
            for (int e = lane; e < n * n; e += 32) sg[e] = Gglob[e];
            Gg = sg;
        }}
        __syncwarp();
        // Each contact's tangent 2x2 depends on G only: its eigenbasis once per solve.
        for (int c = lane; c < bk; c += 32) {{
            const int a = 3 * c;
            float sc, lg, sm, vx, vy;
            friction_pair_setup(Gg[(a + 1) * n + a + 1], Gg[(a + 1) * n + a + 2], Gg[(a + 2) * n + a + 2], sc, lg, sm, vx, vy);
            s_fp[c * 5] = sc; s_fp[c * 5 + 1] = lg; s_fp[c * 5 + 2] = sm; s_fp[c * 5 + 3] = vx; s_fp[c * 5 + 4] = vy;
        }}
        for (int a = lane; a < n; a += 32) {{
            const float* f = RF + (size_t)(base + a) * {ROWW};
            const int* q = RI + (base + a) * 6;
            float u = f[12];
            const float* va = body_qd.data + (size_t)q[1] * 6;
            const float* vb = body_qd.data + (size_t)q[2] * 6;
            for (int k = 0; k < 6; ++k) u += f[k] * va[k] + f[6 + k] * vb[k];
            s_u[a] = u;
            s_l0[a] = lam[q[0]];
            s_lam[a] = s_l0[a];
        }}
        __syncwarp();
        if (apgd != 0) {{
            // Accelerated projected gradient on the block (Nesterov with adaptive restart): every row and contact in
            // parallel each iteration. Same contact model as the sweep: lambda_n >= 0 with the regularization term,
            // the tangent pair inside the disk of radius mu times its patch's normal load.
            float* s_x = s_lam;
            float* s_y = s_y_all + wid * {NB};
            float* s_g = s_g_all + wid * {NB};
            // Lipschitz constant: power iteration on H = G + diag(creg).
            for (int a = lane; a < n; a += 32) s_g[a] = 1.0f;
            __syncwarp();
            float Lmax = 0.0f;
            for (int it = 0; it < 12; ++it) {{
                float nrm = 0.0f;
                for (int a = lane; a < n; a += 32) {{
                    float acc = (a % 3 == 0 ? RF[(size_t)(base + a) * {ROWW} + 13] : 0.0f) * s_g[a];
                    for (int b = 0; b < n; ++b) acc += Gg[a * n + b] * s_g[b];
                    s_y[a] = acc;
                    nrm += acc * acc;
                }}
                for (int o = 16; o > 0; o >>= 1) nrm += __shfl_xor_sync(0xFFFFFFFFu, nrm, o);
                nrm = sqrtf(fmaxf(nrm, 1.0e-30f));
                __syncwarp();
                float dot = 0.0f, gg = 0.0f;
                for (int a = lane; a < n; a += 32) {{ dot += s_g[a] * s_y[a]; gg += s_g[a] * s_g[a]; }}
                for (int o = 16; o > 0; o >>= 1) {{ dot += __shfl_xor_sync(0xFFFFFFFFu, dot, o); gg += __shfl_xor_sync(0xFFFFFFFFu, gg, o); }}
                Lmax = dot / fmaxf(gg, 1.0e-30f);
                for (int a = lane; a < n; a += 32) s_g[a] = s_y[a] / nrm;
                __syncwarp();
            }}
            const float step = 1.0f / fmaxf(1.05f * Lmax, 1.0e-20f);
            for (int a = lane; a < n; a += 32) s_y[a] = s_x[a];
            __syncwarp();
            float theta = 1.0f;
            for (int inner = 0; inner < inner_max; ++inner) {{
                // gradient at y: u0 + G (y - lambda0) + creg y; then the gradient step, in place in s_g
                for (int a = lane; a < n; a += 32) {{
                    float acc = s_u[a] + (a % 3 == 0 ? RF[(size_t)(base + a) * {ROWW} + 13] : 0.0f) * s_y[a];
                    for (int b = 0; b < n; ++b) acc += Gg[a * n + b] * (s_y[b] - s_l0[b]);
                    s_g[a] = acc;
                }}
                __syncwarp();
                float rdot = 0.0f;
                // normals first (the disks read the patch loads), then the disks
                for (int c = lane; c < bk; c += 32) {{
                    const int a = 3 * c;
                    const float xn = fmaxf(s_y[a] - step * s_g[a], 0.0f);
                    rdot += s_g[a] * (xn - s_x[a]);
                    s_g[a] = xn;
                }}
                __syncwarp();
                for (int c = lane; c < bk; c += 32) {{
                    const int a = 3 * c;
                    float t1 = 0.0f, t2 = 0.0f;
                    if (friction != 0) {{
                        // The patch's normal load: partners in this group from this iteration, the others from
                        // their stored impulses. Partners are world block slots, or -2 - row outside the block.
                        float ld = s_g[a];
                        const int self_row = RI[(base + a) * 6];
                        int nx = RI[(base + a) * 6 + 5];
                        for (int guard = 0; nx != -1 && guard < 64; ++guard) {{
                            int row;
                            if (nx >= 0) {{
                                row = RI[nx * 6];
                                if (row == self_row) break;
                                const int local = nx - base;
                                ld += (local >= 0 && local < n) ? s_g[local] : lam[row];
                                nx = RI[nx * 6 + 5];
                            }} else {{
                                row = -2 - nx;
                                if (row == self_row) break;
                                ld += lam[row];
                                const int p2 = parent[row];
                                nx = (p2 >= 0 && p2 != row) ? -2 - p2 : -1;
                            }}
                        }}
                        const float radius = fmaxf(RF[(size_t)(base + a) * {ROWW} + 14] * ld, 0.0f);
                        t1 = s_y[a + 1] - step * s_g[a + 1];
                        t2 = s_y[a + 2] - step * s_g[a + 2];
                        const float m = sqrtf(t1 * t1 + t2 * t2);
                        if (m > radius) {{ const float sc = m > 0.0f ? radius / m : 0.0f; t1 *= sc; t2 *= sc; }}
                    }}
                    rdot += s_g[a + 1] * (t1 - s_x[a + 1]) + s_g[a + 2] * (t2 - s_x[a + 2]);
                    s_g[a + 1] = t1;
                    s_g[a + 2] = t2;
                }}
                for (int o = 16; o > 0; o >>= 1) rdot += __shfl_xor_sync(0xFFFFFFFFu, rdot, o);
                __syncwarp();
                // s_g now holds x_new; momentum (restart when the step points uphill)
                float thn = 0.5f * (-theta * theta + theta * sqrtf(theta * theta + 4.0f));
                float beta = theta * (1.0f - theta) / (theta * theta + thn);
                if (rdot > 0.0f) {{ beta = 0.0f; thn = 1.0f; }}
                float moved = 0.0f;
                for (int a = lane; a < n; a += 32) {{
                    const float xn = s_g[a];
                    moved = fmaxf(moved, fabsf(xn - s_x[a]));
                    s_y[a] = xn + beta * (xn - s_x[a]);
                    s_x[a] = xn;
                }}
                for (int o = 16; o > 0; o >>= 1) moved = fmaxf(moved, __shfl_xor_sync(0xFFFFFFFFu, moved, o));
                theta = thn;
                __syncwarp();
                if (moved * Lmax < tol) break;
            }}
            // the update below reads s_u only through s_lam; keep the sweep path out
        }} else
        for (int inner = 0; inner < inner_max; ++inner) {{
            float largest = 0.0f;
            for (int c = 0; c < bk; ++c) {{
                const int a = 3 * c;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
                if (lane == 0) {{
                    const float* f = RF + (size_t)(base + a) * {ROWW};
                    const int rn = RI[(base + a) * 6];
                    const float Gnn = Gg[a * n + a];
                    const float creg = f[13];
                    const float old_n = s_lam[a];
                    float new_n = old_n;
                    if (Gnn > 0.0f) new_n = fmaxf(old_n - omega * (s_u[a] + creg * old_n) / (Gnn + creg), 0.0f);
                    d0 = new_n - old_n;
                    s_lam[a] = new_n;
                    if (per_row_parent) lam[rn] = new_n;
                    const float old_t1 = s_lam[a + 1], old_t2 = s_lam[a + 2];
                    float new_t1 = 0.0f, new_t2 = 0.0f;
                    if (friction != 0) {{
                        float load = new_n;
                        if (per_row_parent) {{
                            for (int p = parent[rn]; p >= 0 && p != rn; p = parent[p]) load += lam[p];
                        }}
                        const float radius = fmaxf(f[14] * load, 0.0f);
                        const float r0 = s_u[a + 1] + Gg[(a + 1) * n + a] * d0;
                        const float r1 = s_u[a + 2] + Gg[(a + 2) * n + a] * d0;
                        const float* fp = s_fp + c * 5;
                        const float2 pair = friction_pair_solve(fp[0], fp[1], fp[2], fp[3], fp[4], r0, r1, old_t1,
                            old_t2, radius, omega);
                        const float mag = sqrtf(pair.x * pair.x + pair.y * pair.y);
                        const float scale = mag > radius ? radius / mag : 1.0f;
                        new_t1 = pair.x * scale;
                        new_t2 = pair.y * scale;
                    }}
                    d1 = new_t1 - old_t1;
                    d2 = new_t2 - old_t2;
                    s_lam[a + 1] = new_t1;
                    s_lam[a + 2] = new_t2;
                    largest = fmaxf(largest, fabsf(d0) * Gnn);
                    largest = fmaxf(largest, fabsf(d1) * Gg[(a + 1) * n + a + 1]);
                    largest = fmaxf(largest, fabsf(d2) * Gg[(a + 2) * n + a + 2]);
                }}
                d0 = __shfl_sync(0xFFFFFFFFu, d0, 0);
                d1 = __shfl_sync(0xFFFFFFFFu, d1, 0);
                d2 = __shfl_sync(0xFFFFFFFFu, d2, 0);
                if (d0 != 0.0f || d1 != 0.0f || d2 != 0.0f) {{
                    for (int b = lane; b < n; b += 32)
                        s_u[b] += Gg[b * n + a] * d0 + Gg[b * n + a + 1] * d1 + Gg[b * n + a + 2] * d2;
                }}
                __syncwarp();
            }}
            largest = __shfl_sync(0xFFFFFFFFu, largest, 0);
            if (largest < tol) break;
        }}
        __syncwarp();
        for (int a = lane; a < n; a += 32) {{
            const float* f = RF + (size_t)(base + a) * {ROWW};
            const int* q = RI + (base + a) * 6;
            lam[q[0]] = s_lam[a];
            const float da = s_lam[a] - s_l0[a];
            if (da == 0.0f) continue;
            for (int k = 0; k < 6; ++k) {{
                atomicAdd(&body_impulses.data[(size_t)q[1] * 6 + k], f[k] * da);
                atomicAdd(&body_impulses.data[(size_t)q[2] * 6 + k], f[6 + k] * da);
            }}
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
        G: wp.array2d[float],
        rowf: wp.array3d[float],
        rowi: wp.array3d[int],
        row_parent: wp.array2d[int],
        parent_stride: int,
        max_rows: int,
        omega: float,
        friction: int,
        inner_max: int,
        tol: float,
        apgd: int,
        body_qd: wp.array2d[float],
        impulses: wp.array2d[float],
        body_impulses: wp.array2d[float],
    ): ...

    def pblock_warp_template(
        world_count: int,
        blk_gs: wp.array2d[int],
        blk_goff: wp.array2d[int],
        blk_ng: wp.array[int],
        G: wp.array2d[float],
        rowf: wp.array3d[float],
        rowi: wp.array3d[int],
        row_parent: wp.array2d[int],
        parent_stride: int,
        max_rows: int,
        omega: float,
        friction: int,
        inner_max: int,
        tol: float,
        apgd: int,
        body_qd: wp.array2d[float],
        impulses: wp.array2d[float],
        body_impulses: wp.array2d[float],
    ):
        tile, _t = wp.tid()
        pblock_warp_native(
            tile, world_count, blk_gs, blk_goff, blk_ng, G, rowf, rowi, row_parent,
            parent_stride, max_rows, omega, friction, inner_max, tol, apgd, body_qd, impulses, body_impulses,
        )  # fmt: skip

    name = "pblock_warp_solve"
    pblock_warp_template.__name__ = name
    pblock_warp_template.__qualname__ = name
    return wp.kernel(enable_backward=False, module="unique", module_options=WARP_DETERMINISM_OFF)(pblock_warp_template)


@wp.kernel(enable_backward=False)
def pblock_count(status: wp.array[int], blk_n: wp.array[int], stats: wp.array[float]):
    """Always-on capacity counters: [2] solves with an overflowing world, [3] block contacts, [4] worlds without a
    closed-form G (their block is off)."""
    world = wp.tid()
    st = status[world]
    if st & STATUS_OVERFLOW:
        wp.atomic_add(stats, 2, 1.0)
    if st & STATUS_NO_CLOSED_FORM:
        wp.atomic_add(stats, 4, 1.0)
    wp.atomic_add(stats, 3, float(blk_n[world]))


class PropagationBlock:
    """Collect, probe, build and solve the pinch blocks of a propagation solve."""

    def __init__(self, solver, inner_max: int = 32, tol: float = 1.0e-7, probe_bodies: int = NBODY):
        self.solver = solver
        self.probe_bodies = min(int(probe_bodies), NBODY)
        self.inner_max = inner_max
        self.tol = tol
        w = solver._world_count
        dev = solver.model.device
        self.blk_row = wp.zeros((w, KMAX), dtype=wp.int32, device=dev)
        self.blk_tag = wp.zeros((w, KMAX), dtype=wp.int32, device=dev)
        self.blk_n = wp.zeros((w,), dtype=wp.int32, device=dev)
        self.blk_gs = wp.zeros((w, KMAX + 1), dtype=wp.int32, device=dev)
        self.blk_goff = wp.zeros((w, KMAX + 1), dtype=wp.int32, device=dev)
        self.blk_ng = wp.zeros((w,), dtype=wp.int32, device=dev)
        self.blk_body = wp.zeros((w, NBODY), dtype=wp.int32, device=dev)
        self.blk_nb = wp.zeros((w,), dtype=wp.int32, device=dev)
        self.status = wp.zeros((w,), dtype=wp.int32, device=dev)
        self.T = wp.zeros((w, NBODY * 6, NBODY, 6), dtype=wp.float32, device=dev)
        self.G = wp.zeros((w, GCAP), dtype=wp.float32, device=dev)
        self.stats = wp.zeros((8,), dtype=wp.float32, device=dev)
        self.g_source = "fast"
        self.check = False
        self.inner_kind = "apgd"
        self.rowf = wp.zeros((w, 3 * KMAX, ROWW), dtype=wp.float32, device=dev)
        self.rowi = wp.zeros((w, 3 * KMAX, 6), dtype=wp.int32, device=dev)
        self.T_probe = None
        self._qd0 = None
        self._v0 = None
        self._p0 = None
        self._extra = None
        self._warned = (0, 0)
        self.nb_max = 0

    def warn_fallbacks(self) -> None:
        """Warn once per new count of solves in which coupled contacts kept the plain sweep (capacity or no closed
        form). Not a capacity loss: those contacts are still solved, only without their block."""
        st = self.stats.numpy()
        overflow, no_form = int(st[2]), int(st[4])
        if (overflow, no_form) != self._warned and (overflow or no_form):
            import warnings  # noqa: PLC0415

            warnings.warn(
                f"SolverSteel pinch blocks: {overflow} world solves had more coupled contacts or bodies than the "
                f"blocks hold, and {no_form} had a body pair without a closed-form response; those contacts kept "
                "the plain sweep.",
                RuntimeWarning,
                stacklevel=3,
            )
            self._warned = (overflow, no_form)

    def prepare(self, regularize: bool = False) -> bool:
        """Collect this solve's blocks and probe their G. Returns whether any world has a block."""
        s = self.solver
        dev = s.model.device
        wp.launch(
            pblock_collect,
            dim=s._world_count,
            inputs=[
                s._propagation_constraint_count,
                s._propagation_max_constraints,
                s._propagation_row_type,
                s._propagation_row_parent,
                s._propagation_row_contact,
                s._propagation_body_a,
                s._propagation_body_b,
                s._body_to_articulation,
                s.model.body_mass,
                self.probe_bodies,
            ],
            outputs=[
                self.blk_row,
                self.blk_tag,
                self.blk_n,
                self.blk_gs,
                self.blk_goff,
                self.blk_ng,
                self.blk_body,
                self.blk_nb,
                self.status,
            ],
            device=dev,
        )
        # Graph capture forbids host reads: fixed count of body slots (worlds skip the slots they lack).
        self.nb_max = self.probe_bodies
        if self.g_source in ("probe", "check"):
            self._probe(self.T)
        if self.g_source in ("fast", "check"):
            target = self.T
            if self.g_source == "check":
                if self.T_probe is None:
                    self.T_probe = wp.zeros_like(self.T)
                wp.copy(self.T_probe, self.T)
            self._fast_T(target)
            if self.g_source == "check":
                wp.launch(
                    pblock_compare_T,
                    dim=(s._world_count, NBODY * 6),
                    inputs=[self.blk_nb, self.T, self.T_probe],
                    outputs=[self.stats],
                    device=dev,
                )
        wp.launch(
            pblock_build,
            dim=(s._world_count, 3 * KMAX),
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
            dim=(s._world_count, 3 * KMAX),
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
        wp.launch(pblock_count, dim=s._world_count, inputs=[self.status, self.blk_n], outputs=[self.stats], device=dev)
        if not self.check:
            return True
        wp.launch(
            pblock_check,
            dim=s._world_count,
            inputs=[
                self.blk_row,
                self.blk_gs,
                self.blk_goff,
                self.blk_ng,
                self.blk_n,
                self.status,
                self.G,
                s._propagation_body_a,
                s._propagation_body_b,
                s._propagation_J_a,
                s._propagation_J_b,
                s._propagation_row_contact,
                s._contact_units,
                s._propagation_body_response,
                float(s._cfm),
            ],
            outputs=[self.stats],
            device=dev,
        )
        return True

    def _probe(self, T) -> None:
        s = self.solver
        dev = s.model.device
        qd = s._propagation_body_qd
        if self._qd0 is None:
            self._qd0 = wp.empty_like(qd)
            self._v0 = wp.empty_like(s._v_out)
            self._p0 = wp.empty_like(s._propagation_body_impulses)
        # A tree pass also leaves per-body state the next pass reads (body deltas, the walk's u): keep it too.
        if self._extra is None:
            self._extra = [
                (a, wp.empty_like(a))
                for a in (getattr(s, "_propagation_tree_body_delta", None), getattr(s, "_propagation_tree_u", None))
                if isinstance(a, wp.array) and a.size > 1
            ]
        wp.copy(self._qd0, qd)
        wp.copy(self._v0, s._v_out)
        wp.copy(self._p0, s._propagation_body_impulses)
        for a, b in self._extra:
            wp.copy(b, a)
        T.zero_()
        for j in range(self.nb_max):
            for c in range(6):
                s._propagation_body_impulses.zero_()
                # Cached arm worlds write snapshot + B p: the snapshot must be the twists the probe starts from.
                s._snapshot_propagation_cache_twists()
                wp.launch(
                    pblock_probe_set,
                    dim=s._world_count,
                    inputs=[self.blk_body, self.blk_nb, j, c],
                    outputs=[s._propagation_body_impulses],
                    device=dev,
                )
                s._propagation_propagate_impulses()
                wp.launch(
                    pblock_probe_read,
                    dim=(s._world_count, self.nb_max),
                    inputs=[self.blk_body, self.blk_nb, j, c, qd, self._qd0],
                    outputs=[T],
                    device=dev,
                )
                wp.copy(qd, self._qd0)
                wp.copy(s._v_out, self._v0)
        wp.copy(s._propagation_body_impulses, self._p0)
        for a, b in self._extra:
            wp.copy(a, b)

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
            ],
            outputs=[T, self.status],
            device=dev,
        )
        wp.launch(
            pblock_drop_unsupported,
            dim=s._world_count,
            inputs=[self.status, self.blk_ng, self.blk_nb],
            device=dev,
        )

    def solve(self, *, friction: bool) -> None:
        """Solve every block against the twists of the tree pass just run; the next tree pass installs the change."""
        s = self.solver
        parent = s._propagation_row_parent
        wp.launch_tiled(
            pblock_warp_solve_kernel(),
            dim=[(s._world_count + WARP_WORLDS - 1) // WARP_WORLDS],
            inputs=[
                s._world_count,
                self.blk_gs,
                self.blk_goff,
                self.blk_ng,
                self.G,
                self.rowf,
                self.rowi,
                parent,
                int(parent.shape[1]),
                int(s._propagation_impulses.shape[1]),
                float(s._relaxation),
                int(friction),
                int(self.inner_max),
                float(self.tol),
                int(self.inner_kind == "apgd"),
                s._propagation_body_qd,
            ],
            outputs=[s._propagation_impulses, s._propagation_body_impulses],
            block_dim=32 * WARP_WORLDS,
            device=s.model.device,
        )
