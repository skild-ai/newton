# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Pinch blocks: which contacts form one, and the block solve, shared by both articulated contact responses.

A contact sweep fixes one contact at a time, so a light body squeezed between heavy ones converges at their mass ratio:
two contacts pressing one body from opposite sides couple by c = |G_pq| / sqrt(G_pp G_qq), and Gauss-Seidel contracts
their error by about c^2 per sweep, which tends to 1 as the squeezed body gets lighter than what squeezes it. A pinch
block solves such contacts together on their exact Delassus block G inside every sweep.

What the two responses share (this module):

- Candidates (``mark_row``, called from each response's marking kernel): a contact is a candidate on a moving body b
  when b holds more than TAU of its normal row's diagonal, alpha = g_b / (g_a + g_b), g the diagonal's part from each
  side. For a link of mass m between jaws of mass M, alpha = M / (M + m), the coupling a sweep converges at. TAU = 0.75
  is a mass ratio of 3; 0.6 and 0.9 gave identical results on the Franka cable tasks (256 jittered worlds, two seeds).
  Both sides must move: with contacts on static or kinematic geometry (alpha = 1) as candidates, their blocks (a link
  between a finger and the table, a cable between the table and a guide) failed pick-and-place on every seed tried
  (worlds missing the target at 256 and 1,024 worlds) and cost the cross-slide table 15% at 256 worlds, and no task
  gained. Contacts within one articulation keep their own
  rows. Under the immediate response a separated contact whose sides move apart at the step's predicted velocity is
  no candidate (``immediate_block._mark``): the pads of fingers that open after a release stay inside the contact gap
  for a while, and as candidates they formed a block with the released body's ground rows, so the body slid on the
  ground (a box set down at 5 cm/s kept 4-5 cm/s).
- Members on static geometry (immediate response): once a free body is pinched, its contacts with static geometry join
  its block, though they are no candidates. Left on the sweep, a box held by fingers that press it onto a table had its
  table row converge against the exact finger block at the hand's mass ratio to the box, and sank (box turn at 4
  substeps and 16 iterations: 2.5 mm deep with blocks against 1.4 mm without; 0.9 mm with these members). Their rows
  are matrix-free, numbered from MF_ROW in the block's row list.
- Opposition (``mark_box``, ``candidates``): a body is pinched when its candidates push it from opposite sides, the
  shortest vector in the convex hull of their unit normals being shorter than OPPOSE = 0.5: two normals more than 120
  degrees apart, a tripod at 120 degrees, flat pads on both sides however many points each touches. Steel's speculative
  rows carry load at a small positive gap, so the gap is no test of pressing. Each candidate first widens its body's
  box of normal components (order-independent atomics), and the contacts on a body whose box rules out opposite sides
  enter the candidate list only after those that may pinch, so a full list never loses a pinch to thread order. The convex-hull test, FW_STEPS of Frank-Wolfe with an exact line search (an upper bound after
  every step), runs per world only on the bodies left.
- Blocks (``group``): components of the coupling graph of the candidates, joined where two normal rows couple by
  c >= COUPLING. A component of two or more contacts holding a
  contact on a pinched body is a block. Measured on the Franka cable tasks over 256 jittered worlds, two seeds: every
  COUPLING from 0.01 to 0.2 passes twist, wrap and pick-and-place; 0.5 loses 46 to 55 wrap worlds and 0.7 or more
  breaks all three (a grasp then splits off its weakly coupled contacts, such as two links on one finger).
- The block solve (``lipschitz_snippet``, ``solve_snippet``): an accelerated projected gradient on G, every row in
  parallel on one warp, with the sweep's contact model (normal impulse >= 0 with the regularization term, each sliding
  pair inside the disk of radius mu times its patch's normal load). Gauss-Seidel on the block walks the rows one at a
  time and stalls on the squeeze mode.
- Capacity: KMAX candidates and NBODY bodies per world (STATUS_CANDIDATES_FULL past that, counted), KG contacts per
  block: a component past KG is solved as consecutive blocks of up to KG in row order (STATUS_OVERFLOW counts it).
  The bimanual knot under the immediate response holds grasps of more than KG contacts, and keeping them on the plain
  sweep instead lost the cable in 82 of 256 worlds.

Each response supplies its candidates' g and normals, the couplings between them, G of each block and the way a
block's impulse change reaches the velocities (``propagation_block``, ``contact_unit_sweep``).
"""

from __future__ import annotations

import warnings
from functools import cache

import warp as wp

from ...exceptions import NewtonWarning
from .friction_patches import WARP_DETERMINISM_OFF

wp.set_module_options({"enable_backward": False, **WARP_DETERMINISM_OFF})

KMAX = 64  # candidate contacts per world
KG = 32  # contacts per block
NB = 3 * KG  # rows per block
NBODY = 16  # moving bodies per world
GCAP = (KMAX // KG) * NB * NB  # a world's block matrices
STATUS_OVERFLOW = 1
STATUS_NO_CLOSED_FORM = 2
STATUS_CANDIDATES_FULL = 4  # more candidates or bodies than a world's search holds: the rest were not searched
# A block row id at or past MF_ROW names the response's other row family (the immediate response's free-body rows,
# MF_ROW + the row); every id below it is a row of the family ``row_parent`` and the solve's ``impulses`` index.
MF_ROW = 1 << 24
COUPLING = 0.05
TAU = 0.75
OPPOSE = 0.5
FW_STEPS = 8
# Block-solve iterations per call, by response (a solve stops sooner at TOL). Propagation solves its blocks after every
# tree pass; 32 pass every Franka cable task, and 128 cost pick-and-place 34% and wrap 11% at 1,024 worlds. The
# immediate response solves them at every sweep boundary; the bimanual knot there needs 128 (32 lost the cable in 175
# of 1,024 worlds), and twist, wrap and pick-and-place keep their pre-unification times with it.
INNER_PROPAGATION = 32
INNER_IMMEDIATE = 128
TOL = 1.0e-7  # a block solve stops when no row moves its own velocity by more than this [m/s]
WARP_WORLDS = 4  # worlds per block of the warp-per-world kernels
SHG = 44 * 44  # floats of a block's G kept in shared memory per warp


@wp.func
def moving(body: int, body_art: wp.array[int]):
    """Whether ``body`` responds: a body of an articulation the solve moves (static and kinematic bodies do not)."""
    # Warp evaluates both operands of ``and``: index only a valid body.
    if body < 0:
        return False
    return body_art[body] >= 0


@wp.func
def local_body(bodies: wp.array2d[int], nb: int, world: int, body: int):
    for j in range(nb):
        if bodies[world, j] == body:
            return j
    return -1


@wp.kernel(enable_backward=False)
def box_reset(box: wp.array2d[float]):
    b = wp.tid()
    for k in range(3):
        box[b, k] = 2.0
        box[b, 3 + k] = -2.0


@wp.func
def mark_row(
    world: int,
    i: int,
    ba: int,
    bb: int,
    ga: float,
    gb: float,
    na: wp.vec3,
    nb: wp.vec3,
    tau: float,
    row_flag: wp.array2d[int],
    side_n: wp.array2d[wp.vec3],
    box: wp.array2d[float],
):
    """Record contact row ``i`` between two moving bodies: bit x of ``row_flag`` when side x holds more than ``tau``
    of the normal row's diagonal, its unit push direction in ``side_n``, and that body's box of normal
    components widened."""
    total = ga + gb
    if total <= 0.0:
        return
    if ga <= 0.0 or gb <= 0.0:
        return
    flag = int(0)
    for x in range(2):
        bx = ba
        gx = ga
        n = na
        if x == 1:
            bx = bb
            gx = gb
            n = nb
        if gx > tau * total:
            flag = flag | (1 << x)
            length = wp.length(n)
            if length > 0.0:
                n = n / length
            side_n[world, 2 * i + x] = n
            for k in range(3):
                wp.atomic_min(box, bx, k, n[k])
                wp.atomic_max(box, bx, 3 + k, n[k])
    row_flag[world, i] = flag


@wp.func
def _box_opposes(box: wp.array2d[float], body: int):
    ok = True
    for k in range(3):
        if box[body, k] > OPPOSE or box[body, 3 + k] < -OPPOSE:
            ok = False
    return ok


@wp.kernel(enable_backward=False)
def mark_box(
    count_in: wp.array[int],
    max_rows: int,
    body_a: wp.array2d[int],
    body_b: wp.array2d[int],
    box: wp.array2d[float],
    body_art: wp.array[int],
    stage: int,
    # in/out
    row_flag: wp.array2d[int],
    # outputs
    cand_row: wp.array2d[int],
    cand_n: wp.array[int],
    status: wp.array[int],
):
    """Which flagged contacts join the world's candidate list: those on a body whose box admits opposite sides (it may
    be pinched), and those between two moving bodies (a light link on one finger next to a pinched link, which a grasp's
    block keeps with it). A body pushed from one side only against static geometry (a cable resting on a table) never
    joins. Stage 0 appends the contacts on bodies that may be pinched, stage 1 the others into the slots left, so a
    full list never loses a pinch to thread order. Bit 2 of ``row_flag`` marks a row already appended."""
    world, i = wp.tid()
    count = wp.min(count_in[world], max_rows)
    if i >= count:
        return
    flag = row_flag[world, i]
    if flag == 0 or (flag & 4) != 0:
        return
    keep = int(0)
    ba = body_a[world, i]
    bb = body_b[world, i]
    # A flagged side is a moving body; Warp evaluates both operands of ``and``, so test the flag first.
    if (flag & 1) != 0:
        if _box_opposes(box, ba) or (stage == 1 and moving(bb, body_art)):
            keep = keep | 1
    if (flag & 2) != 0:
        if _box_opposes(box, bb) or (stage == 1 and moving(ba, body_art)):
            keep = keep | 2
    if keep == 0:
        if stage == 1:
            row_flag[world, i] = 0
        return
    row_flag[world, i] = keep | 4
    slot = wp.atomic_add(cand_n, world, 1)
    if slot < KMAX:
        cand_row[world, slot] = i
    else:
        wp.atomic_or(status, world, STATUS_CANDIDATES_FULL)


@wp.func
def _hull_distance(
    cand_row: wp.array2d[int],
    k: int,
    row_flag: wp.array2d[int],
    body_a: wp.array2d[int],
    body_b: wp.array2d[int],
    side_n: wp.array2d[wp.vec3],
    world: int,
    body: int,
):
    """An upper bound on the shortest vector in the convex hull of ``body``'s candidate normals (Frank-Wolfe with an
    exact line search from the first normal): below OPPOSE the body is pressed from opposite sides."""
    v = wp.vec3(0.0)
    started = int(0)
    for step in range(FW_STEPS + 1):
        best = float(1.0e30)
        nbest = v
        for q in range(k):
            r = cand_row[world, q]
            f = row_flag[world, r]
            for y in range(2):
                by = body_a[world, r]
                if y == 1:
                    by = body_b[world, r]
                if (f & (1 << y)) != 0 and by == body:
                    n = side_n[world, 2 * r + y]
                    if started == 0:
                        v = n
                        started = 1
                    d = wp.dot(v, n)
                    if d < best:
                        best = d
                        nbest = n
        if started == 0:
            return float(1.0)
        if step == FW_STEPS or wp.dot(v, v) - best <= 1.0e-7:
            break
        dv = nbest - v
        dd = wp.dot(dv, dv)
        if dd <= 0.0:
            break
        t = wp.clamp(-wp.dot(v, dv) / dd, 0.0, 1.0)
        v = v + t * dv
    return wp.length(v)


@wp.func
def _sort_rows(values: wp.array2d[int], world: int, n: int, mask: int):
    """Insertion sort of values[world, :n] by ``value & mask``."""
    for p in range(1, n):
        v = values[world, p]
        q = p
        while q > 0:
            if (values[world, q - 1] & mask) <= (v & mask):
                break
            values[world, q] = values[world, q - 1]
            q -= 1
        values[world, q] = v


@wp.kernel(enable_backward=False)
def candidates(
    body_a: wp.array2d[int],
    body_b: wp.array2d[int],
    body_art: wp.array[int],
    row_flag: wp.array2d[int],
    side_n: wp.array2d[wp.vec3],
    # in/out
    cand_row: wp.array2d[int],
    cand_n: wp.array[int],
    status: wp.array[int],
    # outputs
    pinched: wp.array2d[int],
    cand_core: wp.array2d[int],
    blk_body: wp.array2d[int],
    blk_nb: wp.array[int],
    any_candidate: wp.array[int],
):
    """Each world's candidates in row order, those pressing a pinched body (the core) flagged in ``cand_core``, and the
    moving bodies of the contacts kept, up to NBODY (STATUS_CANDIDATES_FULL past it; the core is kept first). Sets
    ``any_candidate`` when a world keeps a core contact and another."""
    world = wp.tid()
    k = wp.min(cand_n[world], KMAX)
    _sort_rows(cand_row, world, k, 0x7FFFFFFF)
    # The pinched bodies, each tested once: pinched[world, 2 p + x] is 1 when side x of candidate p presses one.
    for p in range(k):
        r = cand_row[world, p]
        f = row_flag[world, r]
        for x in range(2):
            slot = 2 * p + x
            pinched[world, slot] = 0
            if (f & (1 << x)) == 0:
                continue
            bx = body_a[world, r]
            if x == 1:
                bx = body_b[world, r]
            seen = int(-1)
            for q in range(p + 1):
                rq = cand_row[world, q]
                for y in range(2):
                    if q < p or y < x:
                        by = body_a[world, rq]
                        if y == 1:
                            by = body_b[world, rq]
                        if seen < 0 and (row_flag[world, rq] & (1 << y)) != 0 and by == bx:
                            seen = 2 * q + y
            if seen >= 0:
                pinched[world, slot] = pinched[world, seen]
            elif _hull_distance(cand_row, k, row_flag, body_a, body_b, side_n, world, bx) < OPPOSE:
                pinched[world, slot] = 1
    # The core first (it must not lose its bodies to the cap), then the others.
    order = int(0)
    for core_pass in range(2):
        for p in range(k):
            core = int(0)
            if pinched[world, 2 * p] != 0 or pinched[world, 2 * p + 1] != 0:
                core = 1
            if (core_pass == 0 and core == 1) or (core_pass == 1 and core == 0):
                cand_core[world, order] = p | (core << 16)
                order += 1
    nb = int(0)
    kept = int(0)
    cores = int(0)
    flags = status[world]
    for o in range(k):
        p = cand_core[world, o] & 0xFFFF
        core = cand_core[world, o] >> 16
        r = cand_row[world, p]
        ba = body_a[world, r]
        bb = body_b[world, r]
        ma = moving(ba, body_art)
        mb = moving(bb, body_art)
        ja = int(-1)
        jb = int(-1)
        need = int(0)
        if ma:
            ja = local_body(blk_body, nb, world, ba)
            if ja < 0:
                need += 1
        if mb:
            jb = local_body(blk_body, nb, world, bb)
            if jb < 0 and bb != ba:
                need += 1
        if nb + need > NBODY:
            flags = flags | STATUS_CANDIDATES_FULL
            continue
        if ma and ja < 0:
            blk_body[world, nb] = ba
            nb += 1
        if mb and jb < 0 and bb != ba:
            blk_body[world, nb] = bb
            nb += 1
        # Kept candidates go to pinched[] (free now) as row | core << 30, then back in row order below.
        pinched[world, kept] = r | (core << 30)
        cores += core
        kept += 1
    _sort_rows(pinched, world, kept, 0x3FFFFFFF)
    for p in range(kept):
        cand_row[world, p] = pinched[world, p] & 0x3FFFFFFF
        cand_core[world, p] = pinched[world, p] >> 30
    cand_n[world] = kept
    blk_nb[world] = nb
    status[world] = flags
    if cores >= 1 and kept >= 2:
        any_candidate[0] = 1


@wp.func
def _find(parent: wp.array2d[int], world: int, x: int):
    r = x
    while parent[world, r] != r:
        r = parent[world, r]
    return r


@wp.kernel(enable_backward=False)
def group(
    cand_row: wp.array2d[int],
    cand_n: wp.array[int],
    gnn: wp.array3d[float],
    cand_core: wp.array2d[int],
    coupling: float,
    uf: wp.array2d[int],
    body_a: wp.array2d[int],
    body_b: wp.array2d[int],
    blk_body: wp.array2d[int],
    blk_nb: wp.array[int],
    no_form: wp.array2d[int],
    # outputs
    any_block: wp.array[int],
    blk_row: wp.array2d[int],
    blk_n: wp.array[int],
    blk_gs: wp.array2d[int],
    blk_goff: wp.array2d[int],
    blk_ng: wp.array[int],
    status: wp.array[int],
):
    """The blocks: connected components of the candidates' coupling graph (``gnn``: their normal rows' entries of G),
    joined where |G_pq| / sqrt(G_pp G_qq) >= coupling. A component of two or more contacts holding a core contact is
    solved as blocks of up to KG contacts (one past KG sets STATUS_OVERFLOW); one with a body the response has no
    response for (``no_form``) keeps the plain sweep and sets STATUS_NO_CLOSED_FORM."""
    world = wp.tid()
    k = cand_n[world]
    for p in range(k):
        uf[world, p] = p
    for p in range(k):
        for q in range(p + 1, k):
            d = wp.sqrt(wp.max(gnn[world, p, p] * gnn[world, q, q], 0.0))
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
        core = int(0)
        uncovered = int(0)
        for p in range(k):
            if _find(uf, world, p) == root:
                size += 1
                core += cand_core[world, p]
                r = cand_row[world, p]
                ja = local_body(blk_body, blk_nb[world], world, body_a[world, r])
                jb = local_body(blk_body, blk_nb[world], world, body_b[world, r])
                if ja >= 0:
                    if no_form[world, ja] != 0:
                        uncovered = 1
                if jb >= 0:
                    if no_form[world, jb] != 0:
                        uncovered = 1
        if size < 2 or core == 0:
            continue
        if uncovered != 0:
            flags = flags | STATUS_NO_CLOSED_FORM
            continue
        if size > KG:
            flags = flags | STATUS_OVERFLOW
        # A component past KG contacts is solved as consecutive blocks of up to KG, in row order; the sweep and the
        # next boundary carry the coupling between them. (A world holds at most KMAX candidates, so its blocks'
        # matrices fit GCAP.)
        start = n_out
        for p in range(k):
            if _find(uf, world, p) == root:
                blk_row[world, n_out] = cand_row[world, p]
                n_out += 1
        first = start
        while first < n_out:
            last = wp.min(first + KG, n_out)
            n = 3 * (last - first)
            blk_goff[world, g + 1] = blk_goff[world, g] + n * n
            g += 1
            blk_gs[world, g] = last
            first = last
    if g > 0:
        wp.atomic_max(any_block, 0, 1)
    blk_n[world] = n_out
    blk_ng[world] = g
    status[world] = flags


@wp.kernel(enable_backward=False)
def count(status: wp.array[int], blk_n: wp.array[int], stats: wp.array[float]):
    """Counters per world solve: [2] a block past KG contacts, [3] block contacts, [4] a block with a body pair the
    response has no response for, [6] a full candidate search (more candidates or bodies than it holds)."""
    world = wp.tid()
    st = status[world]
    if st & STATUS_OVERFLOW:
        wp.atomic_add(stats, 2, 1.0)
    if st & STATUS_NO_CLOSED_FORM:
        wp.atomic_add(stats, 4, 1.0)
    if st & STATUS_CANDIDATES_FULL:
        wp.atomic_add(stats, 6, 1.0)
    wp.atomic_add(stats, 3, float(blk_n[world]))


def lipschitz_snippet() -> str:
    """CUDA, one warp: sets ``pinch_L`` (a float the caller declares), the gradient step's Lipschitz constant on
    H = G + diag(creg) of one block. A block's G is fixed for a solve, so a caller computes it once per block.

    Expects ``lane``, ``n``, ``Gg`` (the block's n x n G, row-major), ``creg_of(a)`` (the regularization of row a,
    0 for tangent rows) and two n-float scratch arrays ``s_y`` and ``s_g``. The power iteration starts from a
    non-symmetric vector: in a pinch the largest mode is the squeeze (one normal up, its opposite down), orthogonal to a
    uniform vector, and a power iteration from one settles on a smaller eigenvalue and oversteps. It approaches the
    largest eigenvalue from below, so it takes a margin, capped by the Gershgorin bound."""
    return """
        {
            for (int a = lane; a < n; a += 32) s_g[a] = 1.0f + 0.37f * (float)((a * 7) % 5);
            __syncwarp();
            float lg = 0.0f;
            for (int a = lane; a < n; a += 32) {
                float row = creg_of(a);
                for (int b = 0; b < n; ++b) row += fabsf(Gg[a * n + b]);
                lg = fmaxf(lg, row);
            }
            for (int o = 16; o > 0; o >>= 1) lg = fmaxf(lg, __shfl_xor_sync(0xFFFFFFFFu, lg, o));
            float lmax = 0.0f;
            for (int it = 0; it < 20; ++it) {
                float nrm = 0.0f;
                for (int a = lane; a < n; a += 32) {
                    float acc = creg_of(a) * s_g[a];
                    for (int b = 0; b < n; ++b) acc += Gg[a * n + b] * s_g[b];
                    s_y[a] = acc;
                    nrm += acc * acc;
                }
                for (int o = 16; o > 0; o >>= 1) nrm += __shfl_xor_sync(0xFFFFFFFFu, nrm, o);
                nrm = sqrtf(fmaxf(nrm, 1.0e-30f));
                __syncwarp();
                float dot = 0.0f, gg = 0.0f;
                for (int a = lane; a < n; a += 32) { dot += s_g[a] * s_y[a]; gg += s_g[a] * s_g[a]; }
                for (int o = 16; o > 0; o >>= 1) {
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, o);
                    gg += __shfl_xor_sync(0xFFFFFFFFu, gg, o);
                }
                lmax = dot / fmaxf(gg, 1.0e-30f);
                for (int a = lane; a < n; a += 32) s_g[a] = s_y[a] / nrm;
                __syncwarp();
            }
            lmax = fminf(1.25f * lmax, lg);
            if (!(lmax > 0.0f)) lmax = lg;
            pinch_L = fmaxf(lmax, 1.0e-20f);
        }
"""


def solve_snippet(inner_max: int, *, g_transposed: bool = False) -> str:
    """CUDA, one warp: the accelerated projected gradient of one block (Nesterov with gradient restart).

    Expects ``lane``, ``n`` (rows, a normal and its two tangents per contact), ``Gg``, ``pinch_L``
    (``lipschitz_snippet``), the n-float arrays ``s_u`` (the rows' velocity errors at the starting impulses), ``s_l0``
    (the starting impulses), ``s_x`` (in: the starting impulses; out: the solution), ``s_y`` and ``s_g`` (scratch),
    ``friction`` (whether sliding pairs carry load), ``creg_of(a)``, ``mu_of(a)`` (the friction coefficient of the
    contact whose normal row is a) and ``patch_load(a, x)`` (the normal load of a's patch partners, with x the current
    normal impulses of the block's own rows). When ``g_transposed`` is true, also expects ``s_dy`` (n-float scratch),
    ``g_is_transposed`` (bool), ``g_shared`` (shared-memory pointer for transposed ``Gg``), ``g_stride`` (odd column
    stride of transposed ``Gg``), and ``patch_init(a, ext_ld, mask)`` (precomputes external patch load and in-block
    partner mask once per block). A non-finite result, which no valid step gives, restores the starting impulses.
    ``inner_max`` caps the iterations (INNER_PROPAGATION, INNER_IMMEDIATE)."""
    if g_transposed:
        pre_loop = """            const int a0 = lane, a1 = lane + 32, a2 = lane + 64;
            const float c0_reg = a0 < n ? creg_of(a0) : 0.0f;
            const float c1_reg = a1 < n ? creg_of(a1) : 0.0f;
            const float c2_reg = a2 < n ? creg_of(a2) : 0.0f;
            const int ca = 3 * lane;
            const float my_mu = ca < n ? mu_of(ca) : 0.0f;
            float my_ext_load = 0.0f;
            unsigned my_patch_mask = 0u;
            if (friction && ca < n) patch_init(ca, my_ext_load, my_patch_mask);"""
        grad_step = """                if (a0 < n) s_dy[a0] = s_y[a0] - s_l0[a0];
                if (a1 < n) s_dy[a1] = s_y[a1] - s_l0[a1];
                if (a2 < n) s_dy[a2] = s_y[a2] - s_l0[a2];
                __syncwarp();
                if (g_is_transposed) {
                    float acc0 = a0 < n ? (s_u[a0] + c0_reg * s_y[a0]) : 0.0f;
                    float acc1 = a1 < n ? (s_u[a1] + c1_reg * s_y[a1]) : 0.0f;
                    float acc2 = a2 < n ? (s_u[a2] + c2_reg * s_y[a2]) : 0.0f;
                    for (int b = 0; b < n; ++b) {
                        const float dyb = s_dy[b];
                        const float* col = g_shared + b * g_stride;
                        if (a0 < n) acc0 += col[a0] * dyb;
                        if (a1 < n) acc1 += col[a1] * dyb;
                        if (a2 < n) acc2 += col[a2] * dyb;
                    }
                    if (a0 < n) s_g[a0] = acc0;
                    if (a1 < n) s_g[a1] = acc1;
                    if (a2 < n) s_g[a2] = acc2;
                } else {
                    if (a0 < n) {
                        float acc = s_u[a0] + c0_reg * s_y[a0];
                        for (int b = 0; b < n; ++b) acc += Gg[a0 * n + b] * s_dy[b];
                        s_g[a0] = acc;
                    }
                    if (a1 < n) {
                        float acc = s_u[a1] + c1_reg * s_y[a1];
                        for (int b = 0; b < n; ++b) acc += Gg[a1 * n + b] * s_dy[b];
                        s_g[a1] = acc;
                    }
                    if (a2 < n) {
                        float acc = s_u[a2] + c2_reg * s_y[a2];
                        for (int b = 0; b < n; ++b) acc += Gg[a2 * n + b] * s_dy[b];
                        s_g[a2] = acc;
                    }
                }"""
        proj_step = """                float rdot = 0.0f;
                // normals first (the disks read the patch loads), then the disks
                if (ca < n) {
                    const float xn = fmaxf(s_y[ca] - pinch_step * s_g[ca], 0.0f);
                    rdot += s_g[ca] * (xn - s_x[ca]);
                    s_g[ca] = xn;
                }
                __syncwarp();
                if (ca < n) {
                    float t1 = 0.0f, t2 = 0.0f;
                    if (friction) {
                        float ld = my_ext_load;
                        unsigned pm = my_patch_mask;
                        while (pm) {
                            const int c2 = __ffs(pm) - 1;
                            ld += s_g[3 * c2];
                            pm &= pm - 1;
                        }
                        const float radius = fmaxf(my_mu * (s_g[ca] + ld), 0.0f);
                        t1 = s_y[ca + 1] - pinch_step * s_g[ca + 1];
                        t2 = s_y[ca + 2] - pinch_step * s_g[ca + 2];
                        const float m = sqrtf(t1 * t1 + t2 * t2);
                        if (m > radius) { const float sc = m > 0.0f ? radius / m : 0.0f; t1 *= sc; t2 *= sc; }
                    }
                    rdot += s_g[ca + 1] * (t1 - s_x[ca + 1]) + s_g[ca + 2] * (t2 - s_x[ca + 2]);
                    s_g[ca + 1] = t1;
                    s_g[ca + 2] = t2;
                }"""
    else:
        pre_loop = ""
        grad_step = """                for (int a = lane; a < n; a += 32) {
                    float acc = s_u[a] + creg_of(a) * s_y[a];
                    for (int b = 0; b < n; ++b) acc += Gg[a * n + b] * (s_y[b] - s_l0[b]);
                    s_g[a] = acc;
                }"""
        proj_step = """                float rdot = 0.0f;
                // normals first (the disks read the patch loads), then the disks
                for (int a = 3 * lane; a < n; a += 96) {
                    const float xn = fmaxf(s_y[a] - pinch_step * s_g[a], 0.0f);
                    rdot += s_g[a] * (xn - s_x[a]);
                    s_g[a] = xn;
                }
                __syncwarp();
                for (int a = 3 * lane; a < n; a += 96) {
                    float t1 = 0.0f, t2 = 0.0f;
                    if (friction) {
                        const float radius = fmaxf(mu_of(a) * (s_g[a] + patch_load(a, s_g)), 0.0f);
                        t1 = s_y[a + 1] - pinch_step * s_g[a + 1];
                        t2 = s_y[a + 2] - pinch_step * s_g[a + 2];
                        const float m = sqrtf(t1 * t1 + t2 * t2);
                        if (m > radius) { const float sc = m > 0.0f ? radius / m : 0.0f; t1 *= sc; t2 *= sc; }
                    }
                    rdot += s_g[a + 1] * (t1 - s_x[a + 1]) + s_g[a + 2] * (t2 - s_x[a + 2]);
                    s_g[a + 1] = t1;
                    s_g[a + 2] = t2;
                }"""
    return f"""
        {{
            const float pinch_step = 1.0f / pinch_L;
            for (int a = lane; a < n; a += 32) s_y[a] = s_x[a];
            __syncwarp();
{pre_loop}
            float pinch_theta = 1.0f;
            for (int pinch_it = 0; pinch_it < {int(inner_max)}; ++pinch_it) {{
                // the gradient at y, u0 + G (y - lambda0) + creg y; then the step, in place in s_g
{grad_step}
                __syncwarp();
{proj_step}
                for (int o = 16; o > 0; o >>= 1) rdot += __shfl_xor_sync(0xFFFFFFFFu, rdot, o);
                __syncwarp();
                // s_g holds the new iterate; momentum, restarted when the step points uphill
                float theta_next = 0.5f * (-pinch_theta * pinch_theta + pinch_theta * sqrtf(pinch_theta * pinch_theta + 4.0f));
                float beta = pinch_theta * (1.0f - pinch_theta) / (pinch_theta * pinch_theta + theta_next);
                if (rdot > 0.0f) {{ beta = 0.0f; theta_next = 1.0f; }}
                float moved = 0.0f;
                for (int a = lane; a < n; a += 32) {{
                    const float xn = s_g[a];
                    moved = fmaxf(moved, fabsf(xn - s_x[a]));
                    s_y[a] = xn + beta * (xn - s_x[a]);
                    s_x[a] = xn;
                }}
                for (int o = 16; o > 0; o >>= 1) moved = fmaxf(moved, __shfl_xor_sync(0xFFFFFFFFu, moved, o));
                pinch_theta = theta_next;
                __syncwarp();
                if (moved * pinch_L < {TOL}f) break;
            }}
            int bad = 0;
            for (int a = lane; a < n; a += 32) bad |= !isfinite(s_x[a]);
            if (__any_sync(0xFFFFFFFFu, bad)) {{
                for (int a = lane; a < n; a += 32) s_x[a] = s_l0[a];
            }}
            __syncwarp();
        }}
"""


@wp.func
def block_slot(blk_gs: wp.array2d[int], blk_ng: wp.array[int], world: int, slot: int):
    """A world's block row ``slot`` (three per contact, the blocks in order): its block and row in it; -1 past them."""
    c = slot // 3
    for g in range(blk_ng[world]):
        if c < blk_gs[world, g + 1]:
            return g, slot - 3 * blk_gs[world, g]
    return -1, 0


@wp.func
def write_block_row(
    world: int,
    slot: int,
    row: int,
    creg: float,
    mu: float,
    blk_row: wp.array2d[int],
    blk_gs: wp.array2d[int],
    blk_ng: wp.array[int],
    row_parent: wp.array2d[int],
    # outputs
    blk_rowid: wp.array2d[int],
    blk_next: wp.array2d[int],
    blk_creg: wp.array2d[float],
    blk_mu: wp.array2d[float],
):
    """The row table the block solve reads (``block_solve_snippet``), one entry per block row: the row, its
    regularization and friction coefficient (normal rows; 0 on tangents) and, for a normal row, its next patch partner
    (a block slot, or -2 - row outside the blocks; -1 for none)."""
    blk_rowid[world, slot] = row
    nxt = int(-1)
    if slot % 3 == 0:
        blk_creg[world, slot] = creg
        blk_mu[world, slot] = mu
        # A row of the other family (MF_ROW) pools no patch load: its friction carries its own normal's.
        if row_parent.shape[1] > 1 and row < MF_ROW:
            p = row_parent[world, row]
            if p >= 0 and p != row:
                nxt = -2 - p
                for c in range(blk_gs[world, blk_ng[world]]):
                    if blk_row[world, c] == p:
                        nxt = 3 * c
    else:
        blk_creg[world, slot] = 0.0
        blk_mu[world, slot] = 0.0
    blk_next[world, slot] = nxt


# CUDA, one warp per world: the block loop of both kernels below; ``body`` runs per block with ``base`` (its first
# slot), ``n`` (its rows), ``Gg`` and the row table's ``creg_of``, ``mu_of`` and ``patch_load``.
_BLOCK_LOOP = """
#if defined(__CUDA_ARCH__)
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int world = tile * {WW} + wid;
    if (world >= world_count) return;
    const int ng = blk_ng.data[world];
    if (ng == 0) return;
    __shared__ float s_y_all[{WW} * {NB}];
    __shared__ float s_g_all[{WW} * {NB}];
    float* s_y = s_y_all + wid * {NB};
    float* s_g = s_g_all + wid * {NB};
    const int* gs = blk_gs.data + world * ({KMAX} + 1);
    const int* rowid = blk_rowid.data + world * {SLOTS};
    const int* next = blk_next.data + world * {SLOTS};
    const float* creg = blk_creg.data + world * {SLOTS};
    const float* mus = blk_mu.data + world * {SLOTS};
    float* lam = impulses.data + (size_t)world * impulses.shape[1];
    const int* parent = row_parent.data + (size_t)world * row_parent.shape[1];
    // A setup may drop the rows' regularization (a block table prepared for the position solve, reused for velocity).
    float creg_scale = 1.0f;
{setup}
    // The impulse of a block row id (a response with a second row family resolves MF_ROW ids here).
    auto lam_ref = [&](int row) -> float& {{ {lam_ref} }};
    for (int g = 0; g < ng; ++g) {{
        const int base = 3 * gs[g];
        const int n = 3 * (gs[g + 1] - gs[g]);
        const float* Gg = G.data + (size_t)world * {GCAP} + blk_goff.data[world * ({KMAX} + 1) + g];
        auto creg_of = [&](int a) -> float {{ return creg_scale * creg[base + a]; }};
        auto mu_of = [&](int a) -> float {{ return mus[base + a]; }};
        // The patch's other normal loads: partners in this block from the iterate x, the others from their impulses.
        auto patch_load = [&](int a, const float* x) -> float {{
            float ld = 0.0f;
            const int self_row = rowid[base + a];
            int nx = next[base + a];
            // A patch cycle visits each of the world's rows at most once: the row capacity bounds the walk.
            const int row_capacity = row_parent.shape[1];
            for (int guard = 0; nx != -1 && guard < row_capacity; ++guard) {{
                int row;
                if (nx >= 0) {{
                    row = rowid[nx];
                    if (row == self_row) break;
                    const int local = nx - base;
                    ld += (local >= 0 && local < n) ? x[local] : lam_ref(row);
                    nx = next[nx];
                }} else {{
                    row = -2 - nx;
                    if (row == self_row) break;
                    ld += lam_ref(row);
                    // The walk may come back into this block past a partner outside it: read that partner live.
                    const int p2 = parent[row];
                    nx = -1;
                    if (p2 >= 0 && p2 != row) {{
                        nx = -2 - p2;
                        for (int c = 0; 3 * c < n; ++c)
                            if (rowid[base + 3 * c] == p2) {{ nx = base + 3 * c; break; }}
                    }}
                }}
            }}
            return ld;
        }};
        auto patch_init = [&](int a, float& ext_ld, unsigned& mask) {{
            ext_ld = 0.0f;
            mask = 0u;
            const int self_row = rowid[base + a];
            int nx = next[base + a];
            const int row_capacity = row_parent.shape[1];
            for (int guard = 0; nx != -1 && guard < row_capacity; ++guard) {{
                int row;
                if (nx >= 0) {{
                    row = rowid[nx];
                    if (row == self_row) break;
                    const int local = nx - base;
                    if (local >= 0 && local < n) mask |= (1u << (local / 3));
                    else ext_ld += lam_ref(row);
                    nx = next[nx];
                }} else {{
                    row = -2 - nx;
                    if (row == self_row) break;
                    ext_ld += lam_ref(row);
                    const int p2 = parent[row];
                    nx = -1;
                    if (p2 >= 0 && p2 != row) {{
                        nx = -2 - p2;
                        for (int c = 0; 3 * c < n; ++c)
                            if (rowid[base + 3 * c] == p2) {{ nx = base + 3 * c; break; }}
                    }}
                }}
            }}
        }};
{body}
        __syncwarp();
    }}
#endif
"""


def block_loop_snippet(
    body: str, setup: str = "", lam_ref: str = "return lam[row];", *, warp_worlds: int = WARP_WORLDS
) -> str:
    """The warp-per-world loop over a world's blocks around ``body`` (CUDA). The kernel's parameters include
    ``tile``, ``world_count``, ``blk_gs``, ``blk_goff``, ``blk_ng``, ``G``, the row table (``blk_rowid``, ``blk_next``,
    ``blk_creg``, ``blk_mu``), ``row_parent`` and ``impulses``. ``lam_ref`` is the body of ``lam_ref(row)``, a block
    row id's impulse (by reference)."""
    return _BLOCK_LOOP.format(
        WW=int(warp_worlds), NB=NB, KMAX=KMAX, SLOTS=3 * KMAX, GCAP=GCAP, setup=setup, body=body, lam_ref=lam_ref
    )


def block_solve_snippet(
    inner_max: int,
    residual: str,
    apply: str,
    setup: str = "",
    lam_ref: str = "return lam[row];",
    *,
    warp_worlds: int = WARP_WORLDS,
    shg: int = SHG,
    custom_residual: bool = False,
) -> str:
    """CUDA: every block of a world solved against the current velocities. ``residual`` sets ``u``, row ``ra``'s velocity
    error (block row ``a``); ``apply`` moves the velocities by the impulse change ``s_x - s_l0`` of the block's rows
    ``rowid[base + a]``. Besides ``block_loop_snippet``'s parameters the kernel takes ``blk_L`` and ``friction``.
    A block's G that fits stays transposed in shared memory with an odd stride (zero bank conflicts)."""
    ww = int(warp_worlds)
    shg_i = int(shg)
    if custom_residual:
        residual_block = residual
    else:
        residual_block = f"""        for (int a = lane; a < n; a += 32) {{
            const int ra = rowid[base + a];
            float u = 0.0f;
{residual}
            s_u[a] = u;
            s_l0[a] = lam_ref(ra);
            s_x[a] = s_l0[a];
        }}"""
    body = f"""
        const int g_stride = n | 1;
        const bool g_is_transposed = (n * g_stride <= {shg_i});
        float* g_shared = s_G_all + wid * {shg_i};
        if (g_is_transposed) {{
            for (int e = lane; e < n * n; e += 32) {{
                const int ga = e / n;
                const int gb = e - ga * n;
                g_shared[gb * g_stride + ga] = Gg[e];
            }}
        }}
{residual_block}
        __syncwarp();
        const float pinch_L = blk_L.data[world * {KMAX} + g];
{solve_snippet(inner_max, g_transposed=True)}
        for (int a = lane; a < n; a += 32) lam_ref(rowid[base + a]) = s_x[a];
        __syncwarp();
{apply}
"""
    decl = f"""
    __shared__ float s_u_all[{ww} * {NB}];
    __shared__ float s_l0_all[{ww} * {NB}];
    __shared__ float s_x_all[{ww} * {NB}];
    __shared__ float s_dy_all[{ww} * {NB}];
    __shared__ float s_G_all[{ww} * {shg_i}];
    float* s_u = s_u_all + wid * {NB};
    float* s_l0 = s_l0_all + wid * {NB};
    float* s_x = s_x_all + wid * {NB};
    float* s_dy = s_dy_all + wid * {NB};
{setup}"""
    return block_loop_snippet(body, decl, lam_ref, warp_worlds=ww)


@cache
def lipschitz_kernel():
    """One warp per world: each block's step size (``lipschitz_snippet``) into ``blk_L``, once per build."""
    body = f"""
        float pinch_L = 0.0f;
{lipschitz_snippet()}
        if (lane == 0) blk_L.data[world * {KMAX} + g] = pinch_L;
"""

    @wp.func_native(block_loop_snippet(body))
    def lipschitz_native(
        tile: int,
        world_count: int,
        blk_gs: wp.array2d[int],
        blk_goff: wp.array2d[int],
        blk_ng: wp.array[int],
        G: wp.array2d[float],
        blk_rowid: wp.array2d[int],
        blk_next: wp.array2d[int],
        blk_creg: wp.array2d[float],
        blk_mu: wp.array2d[float],
        row_parent: wp.array2d[int],
        impulses: wp.array2d[float],
        blk_L: wp.array2d[float],
    ): ...

    def pinch_lipschitz(
        world_count: int,
        blk_gs: wp.array2d[int],
        blk_goff: wp.array2d[int],
        blk_ng: wp.array[int],
        G: wp.array2d[float],
        blk_rowid: wp.array2d[int],
        blk_next: wp.array2d[int],
        blk_creg: wp.array2d[float],
        blk_mu: wp.array2d[float],
        row_parent: wp.array2d[int],
        impulses: wp.array2d[float],
        blk_L: wp.array2d[float],
    ):
        tile, _t = wp.tid()
        lipschitz_native(
            tile, world_count, blk_gs, blk_goff, blk_ng, G, blk_rowid, blk_next, blk_creg, blk_mu, row_parent,
            impulses, blk_L,
        )  # fmt: skip

    return wp.kernel(enable_backward=False, module="unique", module_options=WARP_DETERMINISM_OFF)(pinch_lipschitz)


class PinchSearch:
    """A response's per-world candidate and block buffers, and the shared stages of the search over them."""

    def __init__(self, world_count: int, rows: int, body_count: int, device):
        w, dev = int(world_count), device
        rows = max(int(rows), 1)
        self.row_flag = wp.zeros((w, rows), dtype=wp.int32, device=dev)
        self.side_n = wp.zeros((w, 2 * rows), dtype=wp.vec3, device=dev)
        self.box = wp.zeros((max(int(body_count), 1), 6), dtype=wp.float32, device=dev)
        self.cand_row = wp.zeros((w, KMAX), dtype=wp.int32, device=dev)
        self.cand_n = wp.zeros((w,), dtype=wp.int32, device=dev)
        self.cand_core = wp.zeros((w, KMAX), dtype=wp.int32, device=dev)
        self.pinched = wp.zeros((w, 2 * KMAX), dtype=wp.int32, device=dev)
        self.status = wp.zeros((w,), dtype=wp.int32, device=dev)
        self.gnn = wp.zeros((w, KMAX, KMAX), dtype=wp.float32, device=dev)
        self.uf = wp.zeros((w, KMAX), dtype=wp.int32, device=dev)
        self.no_form = wp.zeros((w, NBODY), dtype=wp.int32, device=dev)
        self.blk_row = wp.zeros((w, KMAX), dtype=wp.int32, device=dev)
        self.blk_n = wp.zeros((w,), dtype=wp.int32, device=dev)
        self.blk_gs = wp.zeros((w, KMAX + 1), dtype=wp.int32, device=dev)
        self.blk_goff = wp.zeros((w, KMAX + 1), dtype=wp.int32, device=dev)
        self.blk_ng = wp.zeros((w,), dtype=wp.int32, device=dev)
        self.blk_body = wp.zeros((w, NBODY), dtype=wp.int32, device=dev)
        self.blk_nb = wp.zeros((w,), dtype=wp.int32, device=dev)
        # The blocks' matrices, step sizes and row table (filled by the response's build, ``write_block_row``).
        self.G = wp.zeros((w, GCAP), dtype=wp.float32, device=dev)
        self.blk_L = wp.zeros((w, KMAX), dtype=wp.float32, device=dev)
        self.blk_rowid = wp.zeros((w, 3 * KMAX), dtype=wp.int32, device=dev)
        self.blk_next = wp.zeros((w, 3 * KMAX), dtype=wp.int32, device=dev)
        self.blk_creg = wp.zeros((w, 3 * KMAX), dtype=wp.float32, device=dev)
        self.blk_mu = wp.zeros((w, 3 * KMAX), dtype=wp.float32, device=dev)
        self.any_candidate = wp.zeros((1,), dtype=wp.int32, device=dev)
        self.any_block = wp.zeros((1,), dtype=wp.int32, device=dev)
        self.stats = wp.zeros((8,), dtype=wp.float32, device=dev)
        self.tau = TAU
        self.coupling = COUPLING
        self.world_count = w
        self.rows = rows
        self.device = dev
        self._warned = 0

    def begin(self) -> None:
        """Clear the per-solve state; the response's marking kernel runs next (``mark_row`` per contact)."""
        self.cand_n.zero_()
        self.status.zero_()
        self.any_candidate.zero_()
        self.row_flag.zero_()
        wp.launch(box_reset, dim=self.box.shape[0], inputs=[], outputs=[self.box], device=self.device)

    def select(self, count_in, body_a, body_b, body_art) -> None:
        """After marking: the candidate list (contacts on bodies that may be pinched first) and the pinched bodies."""
        for stage in range(2):
            wp.launch(
                mark_box,
                dim=(self.world_count, self.rows),
                inputs=[count_in, self.rows, body_a, body_b, self.box, body_art, stage],
                outputs=[self.row_flag, self.cand_row, self.cand_n, self.status],
                device=self.device,
            )
        wp.launch(
            candidates,
            dim=self.world_count,
            inputs=[body_a, body_b, body_art, self.row_flag, self.side_n],
            outputs=[
                self.cand_row,
                self.cand_n,
                self.status,
                self.pinched,
                self.cand_core,
                self.blk_body,
                self.blk_nb,
                self.any_candidate,
            ],
            device=self.device,
        )

    def form_blocks(self, body_a, body_b) -> None:
        """After the response's couplings (``gnn``): the blocks, and the counters."""
        self.any_block.zero_()
        wp.launch(
            group,
            dim=self.world_count,
            inputs=[
                self.cand_row,
                self.cand_n,
                self.gnn,
                self.cand_core,
                float(self.coupling),
                self.uf,
                body_a,
                body_b,
                self.blk_body,
                self.blk_nb,
                self.no_form,
            ],
            outputs=[
                self.any_block,
                self.blk_row,
                self.blk_n,
                self.blk_gs,
                self.blk_goff,
                self.blk_ng,
                self.status,
            ],
            device=self.device,
        )
        wp.launch(
            count, dim=self.world_count, inputs=[self.status, self.blk_n], outputs=[self.stats], device=self.device
        )

    def table(self) -> list:
        """The blocks and their row table, in the order the build and solve kernels take them."""
        return [self.blk_gs, self.blk_goff, self.blk_ng, self.G, self.blk_rowid, self.blk_next, self.blk_creg,
                self.blk_mu]  # fmt: skip

    def step_sizes(self, row_parent, impulses) -> None:
        """After the response's build: each block's step size, fixed while its G is."""
        wp.launch_tiled(
            lipschitz_kernel(),
            dim=[(self.world_count + WARP_WORLDS - 1) // WARP_WORLDS],
            inputs=[self.world_count, *self.table(), row_parent, impulses],
            outputs=[self.blk_L],
            block_dim=32 * WARP_WORLDS,
            device=self.device,
        )

    def warn_fallbacks(self) -> None:
        """Warn once per new count of solves in which a pinch kept the plain sweep (a body pair without a response for
        its block). Not a capacity loss: those contacts are still solved, only without their block. Grasps split into
        several blocks (stats[2]) and full candidate searches (stats[6]) are counted but not warned about."""
        no_form = int(self.stats.numpy()[4])
        if no_form != self._warned and no_form:
            warnings.warn(
                f"SolverSteel pinch blocks: {no_form} world solves had a pinch with a body pair without a closed-form "
                "response; those contacts kept the plain sweep.",
                NewtonWarning,
                stacklevel=3,
            )
            self._warned = no_form
