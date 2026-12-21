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
    INNER_PROPAGATION,
    KMAX,
    NBODY,
    WARP_WORLDS,
    PinchSearch,
    block_slot,
    block_solve_snippet,
    local_body,
    mark_row,
    moving,
    write_block_row,
)
from .provider_response import pinch_blocks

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
def _unit_linear(Jx: wp.spatial_vector):
    """The unit direction a contact's normal impulse pushes a body (its row's linear part)."""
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
    if body_to_art[ba] == body_to_art[bb]:
        return
    Ja = _row_side(J_a, J_b, row_contact, cu, world, i, 0)
    Jb = _row_side(J_a, J_b, row_contact, cu, world, i, 1)
    ga = wp.dot(Ja, _response_apply(body_response, ba, Ja))
    gb = wp.dot(Jb, _response_apply(body_response, bb, Jb))
    mark_row(world, i, ba, bb, ga, gb, _unit_linear(Ja), _unit_linear(Jb), tau, row_flag, side_n, box)


@wp.func
def _entry(
    blk_body: wp.array2d[int],
    nb: int,
    body_a: wp.array2d[int],
    body_b: wp.array2d[int],
    J_a: wp.array3d[float],
    J_b: wp.array3d[float],
    row_contact: wp.array2d[int],
    cu: wp.array[float],
    T: wp.array4d[float],
    world: int,
    ra: int,
    rb: int,
):
    """G_ab = sum over the rows' moving sides x, y of J_a,x T_xy J_b,y^T. Only moving bodies respond, so two rows never
    couple through a static one."""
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
                acc = float(0.0)
                for k in range(6):
                    acc += Jr[k] * T[world, jy * 6 + c, jx, k]
                value += acc * Js[c]
    return value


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
    T: wp.array4d[float],
    # outputs
    gnn: wp.array3d[float],
):
    """The candidates' normal rows' entries of G."""
    world, p, q = wp.tid()
    k = cand_n[world]
    if p >= k or q >= k or q < p:
        return
    value = _entry(blk_body, blk_nb[world], body_a, body_b, J_a, J_b, row_contact, cu, T, world, cand_row[world, p],
                   cand_row[world, q])  # fmt: skip
    gnn[world, p, q] = value
    gnn[world, q, p] = value


ROWW = 13  # per block row: J_a (6), J_b (6), rhs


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
    T: wp.array4d[float],
    cfm: float,
    row_mu: wp.array2d[float],
    row_w: wp.array2d[float],
    eff_mass_inv: wp.array2d[float],
    rhs: wp.array2d[float],
    regularize: int,
    row_parent: wp.array2d[int],
    # outputs
    G: wp.array2d[float],
    blk_rowid: wp.array2d[int],
    blk_next: wp.array2d[int],
    blk_creg: wp.array2d[float],
    blk_mu: wp.array2d[float],
    rowf: wp.array3d[float],
    rowi: wp.array3d[int],
):
    """One thread per block row: its row of the block's G, its entry of the row table and its Jacobians, right-hand
    side and bodies (rowi: global body a, b; local body a, b)."""
    world, slot = wp.tid()
    g, a = block_slot(blk_gs, blk_ng, world, slot)
    if g < 0:
        return
    nb = blk_nb[world]
    c0 = blk_gs[world, g]
    n = 3 * (blk_gs[world, g + 1] - c0)
    off = blk_goff[world, g]
    ra = blk_row[world, c0 + a // 3] + a % 3
    for b in range(n):
        rb = blk_row[world, c0 + b // 3] + b % 3
        value = _entry(blk_body, nb, body_a, body_b, J_a, J_b, row_contact, cu, T, world, ra, rb)
        if a == b:
            value += cfm
        G[world, off + a * n + b] = value
    creg = float(0.0)
    mu = float(0.0)
    if a % 3 == 0:
        mu = propagation_row_mu_of(row_mu, row_contact, cu, world, ra + 1)
        if regularize != 0 and row_w.shape[1] > 1:
            w = row_w[world, ra]
            e = eff_mass_inv[world, ra]
            if w > 0.0 and w < 1.0 and e > 0.0:
                creg = (1.0 - w) / (w * e)
    write_block_row(world, slot, ra, creg, mu, blk_row, blk_gs, blk_ng, row_parent, blk_rowid, blk_next, blk_creg,
                    blk_mu)  # fmt: skip
    Ja = _row_side(J_a, J_b, row_contact, cu, world, ra, 0)
    Jb = _row_side(J_a, J_b, row_contact, cu, world, ra, 1)
    for k in range(6):
        rowf[world, slot, k] = Ja[k]
        rowf[world, slot, 6 + k] = Jb[k]
    rowf[world, slot, 12] = rhs[world, ra]
    ba = body_a[world, ra]
    bb = body_b[world, ra]
    rowi[world, slot, 0] = ba
    rowi[world, slot, 1] = bb
    rowi[world, slot, 2] = local_body(blk_body, nb, world, ba)
    rowi[world, slot, 3] = local_body(blk_body, nb, world, bb)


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
    has_free: int,
    # outputs
    T: wp.array4d[float],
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
    if src == dst and has_free != 0 and is_free[art] != 0:
        # A free body's response to a wrench on itself: its own exact response.
        for c in range(6):
            for k2 in range(6):
                T[world, j * 6 + c, jb, k2] = body_response[src, k2, c]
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
        if src == dst:
            for c in range(6):
                for k2 in range(6):
                    T[world, j * 6 + c, jb, k2] = body_response[src, k2, c]
            return
        ps = chain_pos[src]
        pd = chain_pos[dst]
        for c in range(6):
            e = wp.spatial_vector()
            e[c] = 1.0
            out = wp.spatial_vector()
            if pd < ps:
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
        for k2 in range(6):
            T[world, j * 6 + c, jb, k2] = body_response[src, k2, c] if src == dst else 0.0
    no_form[world, j] = 1
    no_form[world, jb] = 1


# The residual of block row a at the bodies' twists after the tree pass (a static side, body -1, does not move), and
# the impulse change: to each body as one sum in row order, written by one lane (deterministic run to run). A free
# body never enters the tree pass (its pending impulses are flushed, the sweep moves it directly), so the block moves
# it here by its own response, T of the body on itself.
_RESIDUAL = """
            const float* f = RF + (size_t)(base + a) * ROWW;
            const int* q = RI + (base + a) * 4;
            u = f[12];
            if (q[0] >= 0) for (int k = 0; k < 6; ++k) u += f[k] * body_qd.data[(size_t)q[0] * 6 + k];
            if (q[1] >= 0) for (int k = 0; k < 6; ++k) u += f[6 + k] * body_qd.data[(size_t)q[1] * 6 + k];
"""
_APPLY = f"""
        const int nb = blk_nb.data[world];
        for (int e = lane; e < nb * 6; e += 32) {{
            const int jb = e / 6, k = e - jb * 6;
            float acc = 0.0f;
            for (int a = 0; a < n; ++a) {{
                const float da = s_x[a] - s_l0[a];
                if (da == 0.0f) continue;
                const float* f = RF + (size_t)(base + a) * ROWW;
                const int* q = RI + (base + a) * 4;
                if (q[2] == jb) acc += f[k] * da;
                if (q[3] == jb) acc += f[6 + k] * da;
            }}
            s_dp[e] = acc;
            if (acc != 0.0f) body_impulses.data[(size_t)blk_body.data[world * {NBODY} + jb] * 6 + k] += acc;
        }}
        __syncwarp();
        const float* Tw = T.data + (size_t)world * {NBODY * 6 * NBODY * 6};
        for (int e = lane; e < nb * 6; e += 32) {{
            const int jb = e / 6, k = e - jb * 6;
            const int body = blk_body.data[world * {NBODY} + jb];
            const int art = body_to_art.data[body];
            if (has_free == 0 || is_free.data[art] == 0) continue;
            float dv = 0.0f;
            for (int c = 0; c < 6; ++c) dv += Tw[((jb * 6 + c) * {NBODY} + jb) * 6 + k] * s_dp[jb * 6 + c];
            body_qd.data[(size_t)body * 6 + k] += dv;
        }}
"""
_SETUP = f"""
    const int ROWW = {ROWW};
    __shared__ float s_dp_all[{WARP_WORLDS} * {NBODY} * 6];
    float* s_dp = s_dp_all + wid * {NBODY} * 6;
    const float* RF = rowf.data + (size_t)world * {3 * KMAX} * ROWW;
    const int* RI = rowi.data + (size_t)world * {3 * KMAX} * 4;
"""


@cache
def pblock_warp_solve_kernel():
    """One warp per world: each block's solve (``pinch.block_solve_snippet``), then the impulse change to the bodies."""

    @wp.func_native(block_solve_snippet(INNER_PROPAGATION, _RESIDUAL, _APPLY, _SETUP))
    def pblock_warp_native(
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
        blk_L: wp.array2d[float],
        row_parent: wp.array2d[int],
        blk_body: wp.array2d[int],
        blk_nb: wp.array[int],
        rowf: wp.array3d[float],
        rowi: wp.array3d[int],
        T: wp.array4d[float],
        body_to_art: wp.array[int],
        is_free: wp.array[int],
        has_free: int,
        friction: int,
        body_qd: wp.array2d[float],
        impulses: wp.array2d[float],
        body_impulses: wp.array2d[float],
    ): ...

    def pblock_warp_solve(
        world_count: int,
        blk_gs: wp.array2d[int],
        blk_goff: wp.array2d[int],
        blk_ng: wp.array[int],
        G: wp.array2d[float],
        blk_rowid: wp.array2d[int],
        blk_next: wp.array2d[int],
        blk_creg: wp.array2d[float],
        blk_mu: wp.array2d[float],
        blk_L: wp.array2d[float],
        row_parent: wp.array2d[int],
        blk_body: wp.array2d[int],
        blk_nb: wp.array[int],
        rowf: wp.array3d[float],
        rowi: wp.array3d[int],
        T: wp.array4d[float],
        body_to_art: wp.array[int],
        is_free: wp.array[int],
        has_free: int,
        friction: int,
        body_qd: wp.array2d[float],
        impulses: wp.array2d[float],
        body_impulses: wp.array2d[float],
    ):
        tile, _t = wp.tid()
        pblock_warp_native(
            tile, world_count, blk_gs, blk_goff, blk_ng, G, blk_rowid, blk_next, blk_creg, blk_mu, blk_L, row_parent,
            blk_body, blk_nb, rowf, rowi, T, body_to_art, is_free, has_free, friction, body_qd, impulses, body_impulses,
        )  # fmt: skip

    return wp.kernel(enable_backward=False, module="unique", module_options=WARP_DETERMINISM_OFF)(pblock_warp_solve)


@wp.kernel(enable_backward=False)
def pblock_activity(
    blk_row: wp.array2d[int],
    blk_n: wp.array[int],
    body_a: wp.array2d[int],
    body_b: wp.array2d[int],
    body_to_art: wp.array[int],
    sleep_active: wp.array[int],
    has_sleep: int,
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
            if art >= 0 and (has_sleep == 0 or sleep_active[art] != 0):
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
        self.has_free = int(free is not None)
        self._ones = wp.zeros((1,), dtype=wp.int32, device=dev)
        self.T = wp.zeros((w, NBODY * 6, NBODY, 6), dtype=wp.float32, device=dev)
        self.G = sr.G
        self.rowf = wp.zeros((w, 3 * KMAX, ROWW), dtype=wp.float32, device=dev)
        self.rowi = wp.zeros((w, 3 * KMAX, 4), dtype=wp.int32, device=dev)
        # Graph capture forbids host reads: a fixed count of body slots (worlds skip the slots they lack).
        self.nb_max = NBODY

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
                  s._propagation_body_b, s._body_to_articulation, self.sleep_active(),
                  int(s._propagation_tree_activity is not None)], outputs=[self.art_active],
                  device=dev)  # fmt: skip
        sr = self.search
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
                s._propagation_row_mu,
                s._propagation_row_w,
                s._propagation_eff_mass_inv,
                s._propagation_rhs_for_block,
                int(regularize),
                s._propagation_row_parent,
            ],
            outputs=[sr.G, sr.blk_rowid, sr.blk_next, sr.blk_creg, sr.blk_mu, self.rowf, self.rowi],
            device=dev,
        )
        sr.step_sizes(s._propagation_row_parent, s._propagation_impulses)
        return True

    def _fast_T(self, T) -> None:
        s = self.solver
        dev = s.model.device
        if s._provider_propagation is not None:
            wp.launch(
                pinch_blocks,
                (s._world_count, self.nb_max, self.nb_max, 36),
                [
                    self.blk_body,
                    self.blk_nb,
                    s._body_to_articulation,
                    s._articulation_response_dof_count,
                    s._provider_propagation.W,
                    T,
                ],
                device=dev,
            )
            return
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
                self.has_free,
            ],
            outputs=[T, self.no_form],
            device=dev,
        )

    def solve(self, *, friction: bool) -> None:
        """Solve every block against the twists of the tree pass just run; the next tree pass installs the change."""
        s = self.solver
        sr = self.search
        wp.launch_tiled(
            pblock_warp_solve_kernel(),
            dim=[(s._world_count + WARP_WORLDS - 1) // WARP_WORLDS],
            inputs=[s._world_count, *sr.table(), sr.blk_L, s._propagation_row_parent, self.blk_body, self.blk_nb,
                    self.rowf, self.rowi, self.T, s._body_to_articulation, self.is_free, self.has_free, int(friction)],
            outputs=[s._propagation_body_qd, s._propagation_impulses, s._propagation_body_impulses],
            block_dim=32 * WARP_WORLDS,
            device=s.model.device,
        )  # fmt: skip
