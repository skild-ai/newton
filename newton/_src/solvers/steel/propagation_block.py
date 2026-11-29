# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Pinch blocks of the propagation response.

The propagation sweep solves each contact against the one body it touches, so a light link squeezed between heavy
jaws converges at their mass ratio: two contacts pressing one body from opposite sides couple by
c = |G_pq| / sqrt(G_pp G_qq), and Gauss-Seidel contracts their error by about c^2 per sweep, which tends to 1 as the
squeezed body gets lighter than what squeezes it. A pinch block solves such contacts together on their exact Delassus
block G = J A^-1 J^T right after a tree pass (an accelerated projected gradient on one warp per world, with the sweep's
contact model) and runs a second tree pass, over the articulations it touched, that carries the change on.

Which contacts form a block (``pblock_mark`` .. ``pblock_group``), always under the propagation response:

- Candidates: contacts between bodies of two different articulations, at least one of them not a free body.
- Their bodies' twist responses T in closed form: an arm's cached pair responses, a rod chain's backward records
  (kernels._refine_chain_row), a free body's own response; bodies of different articulations do not respond to each
  other. A component with a pair none of these covers keeps the plain sweep (STATUS_NO_CLOSED_FORM, reported).
- Components of the coupling graph: two candidates join where their normal rows couple by c >= COUPLING. Measured on
  the Franka cable tasks over 256 jittered worlds, two seeds: every value from 0.01 to 0.2 passes twist, wrap and
  pick-and-place; 0.5 loses 46 to 55 wrap worlds and 0.7 or more breaks all three (a grasp then splits off its
  weakly coupled contacts, such as two links on one finger). COUPLING = 0.05 sits a factor 4 inside that range.
- A component is a block only if it holds a pinch: two contacts pressing one body from opposite sides that couple by
  c >= PINCH. (Steel's speculative rows carry load at a small positive gap, so the gap is no test of pressing.) In
  the grasp tasks every grasp holds such a pair at c >= 0.6 (twist: all of its 2.8 million opposed pairs); cables
  pressed together in a bundle couple at 0.1 to 0.6 (6 of 2,792 pairs above), where the plain sweep already
  contracts by c^2 <= 0.36 per sweep. PINCH = 0.7 keeps the grasps and leaves the bundle to the sweep. Known limit:
  with several contacts per jaw on a light body that can rotate, each pair's c includes that rotation and reads
  lower than the squeeze (a 4 g box held by two-point pads: 0.5 to 0.65), so such a pinch keeps the plain sweep.
- At most KMAX candidates and NBODY bodies per world are searched (STATUS_CANDIDATES_FULL past that, counted) and
  KG contacts per block; a pinch past KG keeps the plain sweep (STATUS_OVERFLOW, warned about by
  SolverSteel.check_constraint_capacity).

A solve with no candidate in any world runs one marking kernel and otherwise the exact path it takes without blocks
(contracted chains, the fused latency loop): the solver branches on the device (wp.capture_if). A unit-wrench probe
of the tree pass, exact for any tree, stays as the test reference for T (g_source "probe" or "check").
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

wp.set_module_options({"enable_backward": False, **WARP_DETERMINISM_OFF})

KMAX = 64  # coupled contacts per world
KG = 32  # contacts per group
NBODY = 16  # distinct bodies per world
GCAP = (KMAX // KG) * (3 * KG) * (3 * KG)
STATUS_OVERFLOW = 1
STATUS_NO_CLOSED_FORM = 2
STATUS_CANDIDATES_FULL = 4  # more candidates or bodies than a world's search holds: the rest were not searched
COUPLING = 0.05  # contacts join a block's component above this coupling (pblock_group)
PINCH = 0.7  # a component is a block only if a pair pressing one body from opposite sides couples above this  # a block pair neither the arm cache nor the chain records cover: block off for the world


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
def pblock_mark(
    count_in: wp.array[int],
    max_rows: int,
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    row_contact: wp.array2d[int],
    body_a: wp.array2d[int],
    body_b: wp.array2d[int],
    body_to_art: wp.array[int],
    is_free: wp.array[int],
    # outputs
    cand_row: wp.array2d[int],
    cand_n: wp.array[int],
    status: wp.array[int],
    any_candidate: wp.array[int],
):
    """Candidate contacts, one thread per row: a contact (with its two tangents) between two bodies of different
    articulations, at least one of them not a free body. Contacts within one articulation keep their exact pair rows
    (propagation_same_articulation_rows); between two free bodies each row's response is already exact."""
    world, i = wp.tid()
    count = wp.min(count_in[world], max_rows)
    if i >= count:
        return
    if not _is_contact_head(row_type, row_parent, row_contact, world, i, count):
        return
    ba = body_a[world, i]
    bb = body_b[world, i]
    if ba < 0 or bb < 0:
        return
    aa = body_to_art[ba]
    ab = body_to_art[bb]
    if aa < 0 or ab < 0 or aa == ab:
        return
    if is_free.shape[0] > 1 and is_free[aa] != 0 and is_free[ab] != 0:
        return
    slot = wp.atomic_add(cand_n, world, 1)
    if slot < KMAX:
        cand_row[world, slot] = i
    else:
        wp.atomic_or(status, world, STATUS_CANDIDATES_FULL)
    any_candidate[0] = 1


@wp.kernel(enable_backward=False)
def pblock_candidates(
    body_a: wp.array2d[int],
    body_b: wp.array2d[int],
    nbody_cap: int,
    # in/out
    cand_row: wp.array2d[int],
    cand_n: wp.array[int],
    status: wp.array[int],
    # outputs
    blk_body: wp.array2d[int],
    blk_nb: wp.array[int],
):
    """Each world's candidates in row order (the marking appends them in any order) and their bodies, up to
    nbody_cap; a candidate past the cap leaves the candidates and sets STATUS_CANDIDATES_FULL."""
    world = wp.tid()
    k = wp.min(cand_n[world], KMAX)
    for p in range(1, k):
        r = cand_row[world, p]
        q = p
        while q > 0 and cand_row[world, q - 1] > r:
            cand_row[world, q] = cand_row[world, q - 1]
            q -= 1
        cand_row[world, q] = r
    nb = int(0)
    kept = int(0)
    flags = status[world]
    for p in range(k):
        r = cand_row[world, p]
        ba = body_a[world, r]
        bb = body_b[world, r]
        ja = _local_body(blk_body, nb, world, ba)
        jb = _local_body(blk_body, nb, world, bb)
        need = int(0)
        if ja < 0:
            need += 1
        if jb < 0:
            need += 1
        if nb + need > nbody_cap:
            flags = flags | STATUS_CANDIDATES_FULL
            continue
        if ja < 0:
            blk_body[world, nb] = ba
            nb += 1
        if jb < 0 and bb != ba:
            blk_body[world, nb] = bb
            nb += 1
        cand_row[world, kept] = r
        kept += 1
    cand_n[world] = kept
    blk_nb[world] = nb
    status[world] = flags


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
    opposed: wp.array3d[int],
):
    """For two candidate contacts p and q: their normal rows' entry of G (gnn), and in ``opposed`` bit 0 whether they
    share a body and bit 1 whether they press it from opposite sides (their normal forces
    on it more than 120 degrees apart)."""
    world, p, q = wp.tid()
    k = cand_n[world]
    if p >= k or q >= k or q < p:
        return
    nb = blk_nb[world]
    rp = cand_row[world, p]
    rq = cand_row[world, q]
    value = float(0.0)
    opp = int(0)
    for x in range(2):
        bx = body_a[world, rp]
        if x == 1:
            bx = body_b[world, rp]
        jx = _local_body(blk_body, nb, world, bx)
        Jr = _row_side(J_a, J_b, row_contact, cu, world, rp, x)
        for y in range(2):
            by = body_a[world, rq]
            if y == 1:
                by = body_b[world, rq]
            jy = _local_body(blk_body, nb, world, by)
            Js = _row_side(J_a, J_b, row_contact, cu, world, rq, y)
            if jx >= 0 and jy >= 0:
                for c in range(6):
                    acc = float(0.0)
                    for kk in range(6):
                        acc += Jr[kk] * T[world, jy * 6 + c, jx, kk]
                    value += acc * Js[c]
            if bx == by and p != q:
                opp = opp | 1
                fx = wp.vec3(Jr[0], Jr[1], Jr[2])
                fy = wp.vec3(Js[0], Js[1], Js[2])
                if wp.dot(fx, fy) < -0.5 * wp.length(fx) * wp.length(fy):
                    opp = opp | 2
    gnn[world, p, q] = value
    gnn[world, q, p] = value
    opposed[world, p, q] = opp
    opposed[world, q, p] = opp


@wp.func
def _find(parent: wp.array2d[int], world: int, x: int):
    r = x
    while parent[world, r] != r:
        r = parent[world, r]
    return r


@wp.kernel(enable_backward=False)
def pblock_group(
    cand_row: wp.array2d[int],
    cand_n: wp.array[int],
    gnn: wp.array3d[float],
    opposed: wp.array3d[int],
    coupling: float,
    pinch: float,
    hist: int,
    uf: wp.array2d[int],
    body_a: wp.array2d[int],
    body_b: wp.array2d[int],
    blk_body: wp.array2d[int],
    blk_nb: wp.array[int],
    no_form: wp.array2d[int],
    # outputs
    any_block: wp.array[int],
    stats: wp.array[float],
    blk_row: wp.array2d[int],
    blk_n: wp.array[int],
    blk_gs: wp.array2d[int],
    blk_goff: wp.array2d[int],
    blk_ng: wp.array[int],
    status: wp.array[int],
):
    """Grasps: connected components of the candidates' coupling graph, joined where two contacts' normal rows couple
    by |G_pq| / sqrt(G_pp G_qq) >= coupling. A component is a pinch block when it presses some body from opposite
    sides strongly (|G_pq| / sqrt(G_pp G_qq) >= pinch: a light link between heavy jaws, not a cable resting on one
    finger). A component past KG contacts keeps the plain sweep and
    sets STATUS_OVERFLOW; one with a body pair no closed form covers keeps it and sets STATUS_NO_CLOSED_FORM."""
    world = wp.tid()
    k = cand_n[world]
    for p in range(k):
        uf[world, p] = p
    for p in range(k):
        for q in range(p + 1, k):
            d = wp.sqrt(wp.max(gnn[world, p, p] * gnn[world, q, q], 0.0))
            if hist != 0 and d > 0.0:
                # Coupling histograms (check mode): bins at 1e-4, 1e-3, 1e-2, 0.03, 0.1, 0.3, 0.6; pairs sharing a body
                # in stats[8:16], pairs coupled only through an articulation in stats[16:24].
                c = wp.abs(gnn[world, p, q]) / d
                b = int(0)
                if c >= 1.0e-4:
                    b = 1
                if c >= 1.0e-3:
                    b = 2
                if c >= 1.0e-2:
                    b = 3
                if c >= 0.03:
                    b = 4
                if c >= 0.1:
                    b = 5
                if c >= 0.3:
                    b = 6
                if c >= 0.6:
                    b = 7
                off = 16
                if (opposed[world, p, q] & 2) != 0:
                    off = 8
                wp.atomic_add(stats, off + b, 1.0)
            if d > 0.0 and wp.abs(gnn[world, p, q]) >= coupling * d:
                rp = _find(uf, world, p)
                rq = _find(uf, world, q)
                if rp != rq:
                    uf[world, wp.max(rp, rq)] = wp.min(rp, rq)
    flags = status[world]
    n_out = int(0)
    g = int(0)
    blk_gs[world, 0] = 0
    blk_goff[world, 0] = 0
    for root in range(k):
        if _find(uf, world, root) != root:
            continue
        size = int(0)
        squeezed = int(0)
        for p in range(k):
            if _find(uf, world, p) == root:
                size += 1
                for q in range(p + 1, k):
                    if squeezed == 0 and (opposed[world, p, q] & 2) != 0 and _find(uf, world, q) == root:
                        d = wp.sqrt(wp.max(gnn[world, p, p] * gnn[world, q, q], 0.0))
                        if d > 0.0 and wp.abs(gnn[world, p, q]) >= pinch * d:
                            squeezed = 1
        if size < 2 or squeezed == 0:
            continue
        uncovered = int(0)
        for p in range(k):
            if _find(uf, world, p) == root:
                r = cand_row[world, p]
                ja = _local_body(blk_body, blk_nb[world], world, body_a[world, r])
                jb = _local_body(blk_body, blk_nb[world], world, body_b[world, r])
                if no_form[world, ja] != 0 or no_form[world, jb] != 0:
                    uncovered = 1
        if uncovered != 0:
            flags = flags | STATUS_NO_CLOSED_FORM
            continue
        if size > KG:
            flags = flags | STATUS_OVERFLOW
            continue
        for p in range(k):
            if _find(uf, world, p) == root:
                blk_row[world, n_out] = cand_row[world, p]
                n_out += 1
        n = 3 * size
        blk_goff[world, g + 1] = blk_goff[world, g] + n * n
        g += 1
        blk_gs[world, g] = n_out
    if g > 0:
        wp.atomic_max(any_block, 0, 1)
    blk_n[world] = n_out
    blk_ng[world] = g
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
    no_form[world, j] = 1
    no_form[world, jb] = 1


@wp.kernel(enable_backward=False)
def pblock_compare_T(
    blk_nb: wp.array[int],
    blk_body: wp.array2d[int],
    body_to_art: wp.array[int],
    is_free: wp.array[int],
    T_a: wp.array(dtype=float, ndim=4),
    T_b: wp.array(dtype=float, ndim=4),
    stats: wp.array[float],
):
    world, row = wp.tid()
    nb = blk_nb[world]
    if row >= nb * 6:
        return
    # A free body never enters the tree pass, so the probe cannot measure it; its closed form is its own response.
    art = body_to_art[blk_body[world, row // 6]]
    if is_free.shape[0] > 1 and is_free[art] != 0:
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
    """One warp per world: each block's accelerated projected gradient on G, then the impulse change to the bodies."""
    NB = 3 * KG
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
            const float* va = body_qd.data + (size_t)q[1] * 6;
            const float* vb = body_qd.data + (size_t)q[2] * 6;
            for (int k = 0; k < 6; ++k) u += f[k] * va[k] + f[6 + k] * vb[k];
            s_u[a] = u;
            s_l0[a] = lam[q[0]];
            s_lam[a] = s_l0[a];
        }}
        __syncwarp();
        {{
            // Accelerated projected gradient on the block (Nesterov with adaptive restart): every row and contact in
            // parallel each iteration. Same contact model as the sweep: lambda_n >= 0 with the regularization term,
            // the tangent pair inside the disk of radius mu times its patch's normal load.
            float* s_x = s_lam;
            float* s_y = s_y_all + wid * {NB};
            float* s_g = s_g_all + wid * {NB};
            // Lipschitz constant: power iteration on H = G + diag(creg). Its start must not be symmetric: in a pinch the
            // largest mode is the squeeze (one normal up, its opposite down), orthogonal to a uniform vector, and a
            // power iteration from one settles on a smaller eigenvalue and oversteps.
            for (int a = lane; a < n; a += 32) s_g[a] = 1.0f + 0.37f * (float)((a * 7) % 5);
            __syncwarp();
            float Lmax = 0.0f;
            // Gershgorin: max over rows of sum |H_ab|, an upper bound on the largest eigenvalue of H.
            float Lg = 0.0f;
            for (int a = lane; a < n; a += 32) {{
                float row = (a % 3 == 0 ? RF[(size_t)(base + a) * {ROWW} + 13] : 0.0f);
                for (int b = 0; b < n; ++b) row += fabsf(Gg[a * n + b]);
                Lg = fmaxf(Lg, row);
            }}
            for (int o = 16; o > 0; o >>= 1) Lg = fmaxf(Lg, __shfl_xor_sync(0xFFFFFFFFu, Lg, o));
            for (int it = 0; it < 20; ++it) {{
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
            // Power iteration approaches the largest eigenvalue from below: a margin, never past the Gershgorin bound.
            Lmax = fminf(1.25f * Lmax, Lg);
            if (!(Lmax > 0.0f)) Lmax = Lg;
            const float step = 1.0f / fmaxf(Lmax, 1.0e-20f);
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
            // A non-finite result (it cannot come from a valid step) leaves the block to the sweep.
            int bad = 0;
            for (int a = lane; a < n; a += 32) bad |= !isfinite(s_x[a]);
            if (__any_sync(0xFFFFFFFFu, bad)) {{
                for (int a = lane; a < n; a += 32) s_x[a] = s_l0[a];
            }}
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
        omega: float,
        friction: int,
        inner_max: int,
        tol: float,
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
        omega: float,
        friction: int,
        inner_max: int,
        tol: float,
        body_qd: wp.array2d[float],
        impulses: wp.array2d[float],
        body_impulses: wp.array2d[float],
    ):
        tile, _t = wp.tid()
        pblock_warp_native(
            tile, world_count, blk_gs, blk_goff, blk_ng, blk_body, blk_nb, G, rowf, rowi, T, body_to_art, is_free, free_stride, row_parent,
            parent_stride, max_rows, omega, friction, inner_max, tol, body_qd, impulses, body_impulses,
        )  # fmt: skip

    name = "pblock_warp_solve"
    pblock_warp_template.__name__ = name
    pblock_warp_template.__qualname__ = name
    return wp.kernel(enable_backward=False, module="unique", module_options=WARP_DETERMINISM_OFF)(pblock_warp_template)


@wp.kernel(enable_backward=False)
def pblock_count(status: wp.array[int], blk_n: wp.array[int], stats: wp.array[float]):
    """Always-on counters per world solve: [2] a pinch block past KG contacts, [3] block contacts, [4] a pinch with a
    body pair no closed form covers, [6] a full candidate search (more candidates or bodies than it holds)."""
    world = wp.tid()
    st = status[world]
    if st & STATUS_OVERFLOW:
        wp.atomic_add(stats, 2, 1.0)
    if st & STATUS_NO_CLOSED_FORM:
        wp.atomic_add(stats, 4, 1.0)
    if st & STATUS_CANDIDATES_FULL:
        wp.atomic_add(stats, 6, 1.0)
    wp.atomic_add(stats, 3, float(blk_n[world]))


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
            art = body_to_art[b]
            if sleep_active.shape[0] <= 1 or sleep_active[art] != 0:
                art_active[art] = 1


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
        self.blk_n = wp.zeros((w,), dtype=wp.int32, device=dev)
        self.blk_gs = wp.zeros((w, KMAX + 1), dtype=wp.int32, device=dev)
        self.blk_goff = wp.zeros((w, KMAX + 1), dtype=wp.int32, device=dev)
        self.blk_ng = wp.zeros((w,), dtype=wp.int32, device=dev)
        self.blk_body = wp.zeros((w, NBODY), dtype=wp.int32, device=dev)
        self.blk_nb = wp.zeros((w,), dtype=wp.int32, device=dev)
        self.status = wp.zeros((w,), dtype=wp.int32, device=dev)
        self.cand_row = wp.zeros((w, KMAX), dtype=wp.int32, device=dev)
        self.cand_n = wp.zeros((w,), dtype=wp.int32, device=dev)
        self.gnn = wp.zeros((w, KMAX, KMAX), dtype=wp.float32, device=dev)
        self.opposed = wp.zeros((w, KMAX, KMAX), dtype=wp.int32, device=dev)
        self.uf = wp.zeros((w, KMAX), dtype=wp.int32, device=dev)
        self.no_form = wp.zeros((w, NBODY), dtype=wp.int32, device=dev)
        arts = max(int(solver.model.articulation_count), 1)
        self.art_active = wp.zeros((arts,), dtype=wp.int32, device=dev)
        free = getattr(solver, "_is_free_rigid", None)
        self.is_free = free if free is not None else wp.zeros((1,), dtype=wp.int32, device=dev)
        self.coupling = COUPLING
        self.pinch = PINCH
        self.any_block = wp.zeros((1,), dtype=wp.int32, device=dev)
        self.any_candidate = wp.zeros((1,), dtype=wp.int32, device=dev)
        self._ones = wp.zeros((1,), dtype=wp.int32, device=dev)
        self.T = wp.zeros((w, NBODY * 6, NBODY, 6), dtype=wp.float32, device=dev)
        self.G = wp.zeros((w, GCAP), dtype=wp.float32, device=dev)
        self.stats = wp.zeros((24,), dtype=wp.float32, device=dev)
        self.g_source = "fast"
        self.check = False
        self.rowf = wp.zeros((w, 3 * KMAX, ROWW), dtype=wp.float32, device=dev)
        self.rowi = wp.zeros((w, 3 * KMAX, 6), dtype=wp.int32, device=dev)
        self.T_probe = None
        self._qd0 = None
        self._v0 = None
        self._p0 = None
        self._extra = None
        self._warned = (0, 0)
        self.nb_max = 0

    def sleep_active(self) -> wp.array:
        act = self.solver._propagation_tree_activity
        return act if act is not None else self._ones

    def warn_fallbacks(self) -> None:
        """Warn once per new count of solves in which a pinch kept the plain sweep (past KG contacts, or no closed
        form). Not a capacity loss: those contacts are still solved, only without their block. A full candidate search
        (dense contact between articulations, as in a cable bundle) is counted in stats[6] but not warned about."""
        st = self.stats.numpy()
        overflow, no_form = int(st[2]), int(st[4])
        if (overflow, no_form) != self._warned and (overflow or no_form):
            import warnings  # noqa: PLC0415

            warnings.warn(
                f"SolverSteel pinch blocks: {overflow} world solves had a pinch of more than {KG} contacts, and "
                f"{no_form} a pinch with a body pair without a closed-form response; those contacts kept the plain "
                "sweep.",
                RuntimeWarning,
                stacklevel=3,
            )
            self._warned = (overflow, no_form)

    def find_candidates(self) -> None:
        """Stage one of a solve, every solve: the candidate contacts and their bodies; sets ``any_candidate``."""
        s = self.solver
        dev = s.model.device
        w = s._world_count
        self.cand_n.zero_()
        self.status.zero_()
        self.any_candidate.zero_()
        wp.launch(
            pblock_mark,
            dim=(w, s._propagation_max_constraints),
            inputs=[
                s._propagation_constraint_count,
                s._propagation_max_constraints,
                s._propagation_row_type,
                s._propagation_row_parent,
                s._propagation_row_contact,
                s._propagation_body_a,
                s._propagation_body_b,
                s._body_to_articulation,
                self.is_free,
            ],
            outputs=[self.cand_row, self.cand_n, self.status, self.any_candidate],
            device=dev,
        )
        wp.launch(
            pblock_candidates,
            dim=w,
            inputs=[s._propagation_body_a, s._propagation_body_b, self.probe_bodies],
            outputs=[self.cand_row, self.cand_n, self.status, self.blk_body, self.blk_nb],
            device=dev,
        )

    def prepare(self, regularize: bool = False) -> bool:
        """Stage two, when some world has a candidate: responses, couplings, the blocks and their matrices; sets
        ``any_block``."""
        s = self.solver
        dev = s.model.device
        w = s._world_count
        self.no_form.zero_()
        self.any_block.zero_()
        self.art_active.zero_()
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
                    inputs=[self.blk_nb, self.blk_body, s._body_to_articulation, self.is_free, self.T, self.T_probe],
                    outputs=[self.stats],
                    device=dev,
                )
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
            outputs=[self.gnn, self.opposed],
            device=dev,
        )
        wp.launch(
            pblock_group,
            dim=w,
            inputs=[
                self.cand_row,
                self.cand_n,
                self.gnn,
                self.opposed,
                float(self.coupling),
                float(self.pinch),
                int(self.check),
                self.uf,
                s._propagation_body_a,
                s._propagation_body_b,
                self.blk_body,
                self.blk_nb,
                self.no_form,
            ],
            outputs=[
                self.any_block,
                self.stats,
                self.blk_row,
                self.blk_n,
                self.blk_gs,
                self.blk_goff,
                self.blk_ng,
                self.status,
            ],
            device=dev,
        )
        wp.launch(pblock_activity, dim=w, inputs=[self.blk_row, self.blk_n, s._propagation_body_a,
                  s._propagation_body_b, s._body_to_articulation, self.sleep_active()], outputs=[self.art_active],
                  device=dev)  # fmt: skip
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
                self.is_free,
            ],
            outputs=[T, self.no_form],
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
                float(s._relaxation),
                int(friction),
                int(self.inner_max),
                float(self.tol),
            ],
            outputs=[s._propagation_body_qd, s._propagation_impulses, s._propagation_body_impulses],
            block_dim=32 * WARP_WORLDS,
            device=s.model.device,
        )
