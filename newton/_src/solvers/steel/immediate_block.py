# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Pinch blocks under the immediate response: the response's side of ``pinch``.

Every contact the immediate response solves between an articulation and another moving body is a dense row of the
world's generalized coordinates, with ``J`` and ``Y = H^-1 J^T`` (a free body held by a gripper included; contacts
between two free bodies are matrix-free rows and stay with the sweep). This module supplies, from those rows:

- each candidate's diagonal parts and normals (``_mark``): ``Y`` lives on the touched articulations only, so the part
  of ``J Y`` over one articulation's DOFs is that side's share of the diagonal;
- the couplings and block matrices, ``G = J Y`` (``_couple``, ``_build``), and each block's row of the shared row table (``_build``);
- the block solve (``_solve``) against the world velocity, whose impulse change moves it by ``Y dlambda``.

A block also takes the contacts of its free bodies with static or kinematic geometry (``_attach``): free-body rows,
whose ``J`` and ``Y = H^-1 J^T`` live on the body's six DOFs. They never start a block, but without them a pinched box
resting on the table converges at the mass ratio again, between the block that holds it to the fingers and the table
row the sweep solves alone: at 2 substeps x 16 iterations two descending arms pressed such a box 5 mm into the table.

The search runs once per step (the rows are fixed for the step); every sweep of the step then solves the blocks at its
iteration boundaries (``SolverSteel._launch_pgs_solve``), and a step without a block keeps the fused sweep. Each block
solve ends with its world's joint-friction rows, so no contact row moves a joint after its friction row.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import warp as wp

from .friction_patches import WARP_DETERMINISM_OFF
from .kernels import (
    PGS_CONSTRAINT_TYPE_CONTACT,
    PGS_CONSTRAINT_TYPE_FRICTION,
    PGS_CONSTRAINT_TYPE_JOINT_FRICTION,
    PGS_LOCAL_SOLVE_OWNER_GENERAL,
)
from .pinch import (
    INNER_IMMEDIATE,
    KG,
    KMAX,
    MF_ROW,
    STATUS_OVERFLOW,
    WARP_WORLDS,
    PinchSearch,
    block_slot,
    block_solve_snippet,
    mark_row,
    write_block_row,
)

wp.set_module_options({"enable_backward": False, **WARP_DETERMINISM_OFF})

# A separated contact whose sides move apart is no candidate (see ``_mark``). Module-level so a test can compare the
# rule with the former search, which took every contact inside the contact gap.
SKIP_OPENING = True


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
    art_offset: wp.array[int],
    art_dofs: wp.array[int],
    J: wp.array3d[float],
    Y: wp.array3d[float],
    tau: float,
    owner: wp.array[int],
    skip_opening: int,
    rhs: wp.array2d[float],
    velocity: wp.array[float],
    world_dofs: wp.array2d[int],
    geometric: int,
    # outputs
    body_a: wp.array2d[int],
    body_b: wp.array2d[int],
    row_flag: wp.array2d[int],
    side_n: wp.array2d[wp.vec3],
    box: wp.array2d[float],
):
    """One thread per dense contact with its sliding pair: its normal row's diagonal parts g = J Y over each side's
    articulation DOFs, and the direction it pushes each side, for ``pinch.mark_row``. A world an articulation-local
    solve owns has no J Y; ``geometric`` (before J Y exists) marks every such contact on both sides, so the search
    finds the worlds with an opposed grasp at all (``ImmediateBlock.claim``).

    With ``skip_opening``, a contact that is separated (a positive velocity target ``rhs``: its gap is open, inside the
    contact gap) and whose sides move apart at the step's predicted velocity (``J v > 0``) is no candidate. Such rows
    are the pads of fingers that open after a release. As candidates they formed a block with the released body's
    contacts on static geometry (``_attach``), and the body slid on the ground until the pads left the gap. A
    separated contact that closes, or rests at a small gap, stays a candidate (speculative rows carry load), and so
    does a touching contact whose sides separate. Measured on the bimanual cable tasks under the immediate response:
    dropping every contact that cannot close at zero impulse instead (``rhs + J v >= 0``) lost the cable in twist, wrap
    and knot: the predicted velocity alone does not show the load that the other contacts' impulses put on a row."""
    c = wp.tid()
    if c >= contact_count[0] or path[c] != 0 or slot[c] < 0:
        return
    world = contact_world[c]
    if geometric == 0 and owner[world] != PGS_LOCAL_SOLVE_OWNER_GENERAL:
        return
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
    if geometric != 0:
        ga = 1.0
        gb = 1.0
    else:
        oa = art_offset[aa]
        na = art_dofs[aa]
        for k in range(na):
            d = oa + k
            ga += J[world, r, d] * Y[world, r, d]
        ob = art_offset[ab]
        nb = art_dofs[ab]
        for k in range(nb):
            d = ob + k
            gb += J[world, r, d] * Y[world, r, d]
    body_a[world, r] = ba
    body_b[world, r] = bb
    if skip_opening != 0 and geometric == 0 and rhs[world, r] > 0.0:
        jv = float(0.0)
        for k in range(art_dofs[aa]):
            d = world_dofs[world, art_offset[aa] + k]
            if d >= 0:
                jv += J[world, r, art_offset[aa] + k] * velocity[d]
        for k in range(art_dofs[ab]):
            d = world_dofs[world, art_offset[ab] + k]
            if d >= 0:
                jv += J[world, r, art_offset[ab] + k] * velocity[d]
        if jv > 0.0:
            return
    n = normal[c]
    mark_row(world, r, ba, bb, ga, gb, -n, n, tau, row_flag, side_n, box)


@wp.kernel(enable_backward=False)
def _claim(cand_n: wp.array[int], cand_core: wp.array2d[int], owner: wp.array[int]):
    """A world with a contact pressing an opposed body leaves its articulation-local solve for the general sweep."""
    world = wp.tid()
    for p in range(cand_n[world]):
        if cand_core[world, p] != 0:
            owner[world] = PGS_LOCAL_SOLVE_OWNER_GENERAL


@wp.kernel(enable_backward=False)
def _owners(owner: wp.array[int], blk_ng: wp.array[int], plain_owner: wp.array[int], block_owner: wp.array[int]):
    """The two sweeps of a step with blocks: the plain sweep takes the general worlds without a block, the other the
    worlds with one (a nonzero owner skips the world)."""
    world = wp.tid()
    blocked = blk_ng[world] > 0
    plain_owner[world] = wp.where(owner[world] == PGS_LOCAL_SOLVE_OWNER_GENERAL and not blocked, 0, 1)
    block_owner[world] = wp.where(blocked, 0, 1)


@wp.func
def _entry(J: wp.array3d[float], Y: wp.array3d[float], world: int, ra: int, rb: int):
    """G_ab = J_a Y_b over the world's DOFs."""
    value = float(0.0)
    for d in range(J.shape[2]):
        value += J[world, ra, d] * Y[world, rb, d]
    return value


@wp.func
def _dense_free(dense: wp.array3d[float], free: wp.array3d[float], dof: int, world: int, r: int, m: int):
    """A dense row's entries on a free body's six DOFs (from ``dof``) dotted with one side of a free-body row."""
    value = float(0.0)
    if dof >= 0:
        for k in range(6):
            value += dense[world, r, dof + k] * free[world, m, k]
    return value


@wp.func
def _free_free(a: wp.array3d[float], dof_a: int, b: wp.array3d[float], dof_b: int, world: int, ma: int, mb: int):
    """One side of free-body row ``ma`` dotted with one side of ``mb`` where both act on the same body."""
    value = float(0.0)
    if dof_a >= 0 and dof_a == dof_b:
        for k in range(6):
            value += a[world, ma, k] * b[world, mb, k]
    return value


@wp.func
def _g_entry(
    J: wp.array3d[float],
    Y: wp.array3d[float],
    mf_J_a: wp.array3d[float],
    mf_J_b: wp.array3d[float],
    mf_Y_a: wp.array3d[float],
    mf_Y_b: wp.array3d[float],
    mf_dof_a: wp.array2d[int],
    mf_dof_b: wp.array2d[int],
    world: int,
    ra: int,
    rb: int,
):
    """G_ab = J_a Y_b for block row ids of either family (a free-body row is MF_ROW + its row)."""
    if ra < MF_ROW and rb < MF_ROW:
        return _entry(J, Y, world, ra, rb)
    if ra < MF_ROW:
        mb = rb - MF_ROW
        return _dense_free(J, mf_Y_a, mf_dof_a[world, mb], world, ra, mb) + _dense_free(
            J, mf_Y_b, mf_dof_b[world, mb], world, ra, mb
        )
    ma = ra - MF_ROW
    if rb < MF_ROW:
        return _dense_free(Y, mf_J_a, mf_dof_a[world, ma], world, rb, ma) + _dense_free(
            Y, mf_J_b, mf_dof_b[world, ma], world, rb, ma
        )
    mb = rb - MF_ROW
    da = mf_dof_a[world, ma]
    db = mf_dof_b[world, ma]
    ea = mf_dof_a[world, mb]
    eb = mf_dof_b[world, mb]
    return (
        _free_free(mf_J_a, da, mf_Y_a, ea, world, ma, mb)
        + _free_free(mf_J_a, da, mf_Y_b, eb, world, ma, mb)
        + _free_free(mf_J_b, db, mf_Y_a, ea, world, ma, mb)
        + _free_free(mf_J_b, db, mf_Y_b, eb, world, ma, mb)
    )


@wp.kernel(enable_backward=False)
def _attach(
    enabled: int,
    body_a: wp.array2d[int],
    body_b: wp.array2d[int],
    mf_count: wp.array[int],
    mf_type: wp.array2d[int],
    mf_parent: wp.array2d[int],
    mf_dof_a: wp.array2d[int],
    mf_dof_b: wp.array2d[int],
    mf_body_a: wp.array2d[int],
    mf_body_b: wp.array2d[int],
    mf_eff_mass_inv: wp.array2d[float],
    body_art: wp.array[int],
    is_free: wp.array[int],
    scratch: wp.array2d[int],
    # in/out
    blk_row: wp.array2d[int],
    blk_gs: wp.array2d[int],
    blk_goff: wp.array2d[int],
    blk_ng: wp.array[int],
    blk_n: wp.array[int],
    status: wp.array[int],
):
    """Append to each block the free-body contacts of its free bodies with static or kinematic geometry (a contact row
    and its sliding pair, MF_ROW + the row), to the first block holding the body, up to KG contacts a block and up to
    KMAX in the world less the original contacts of the blocks after it (one past either sets STATUS_OVERFLOW; the
    contact stays on the sweep). They join a block only by its bodies: a box between horizontal fingertips and on a table
    couples to the table row through the fingers' friction, not through the normals."""
    world = wp.tid()
    ng = blk_ng[world]
    if enabled == 0 or ng == 0:
        return
    nmf = wp.min(mf_count[world], mf_type.shape[1])
    if nmf < 3:
        return
    total = blk_gs[world, ng]
    for i in range(total):
        scratch[world, i] = blk_row[world, i]
    for g in range(ng + 1):
        scratch[world, KMAX + g] = blk_gs[world, g]
    flags = status[world]
    n_out = int(0)
    for g in range(ng):
        s0 = scratch[world, KMAX + g]
        s1 = scratch[world, KMAX + g + 1]
        start = n_out
        free = int(0)
        for i in range(s0, s1):
            r = scratch[world, i]
            blk_row[world, n_out] = r
            n_out += 1
            # The free-body flag is per articulation.
            aa = wp.where(body_a[world, r] >= 0, body_art[body_a[world, r]], -1)
            ab = wp.where(body_b[world, r] >= 0, body_art[body_b[world, r]], -1)
            if (aa >= 0 and is_free[aa] != 0) or (ab >= 0 and is_free[ab] != 0):
                free = 1
        # A block on articulated links alone (a cable between fingers) has no free-body contacts to take.
        for m in range(wp.where(free != 0, nmf - 2, 0)):
            if mf_type[world, m] != PGS_CONSTRAINT_TYPE_CONTACT or mf_eff_mass_inv[world, m] <= 0.0:
                continue
            if mf_type[world, m + 1] != PGS_CONSTRAINT_TYPE_FRICTION or mf_parent[world, m + 1] != m:
                continue
            if mf_type[world, m + 2] != PGS_CONSTRAINT_TYPE_FRICTION or mf_parent[world, m + 2] != m:
                continue
            da = mf_dof_a[world, m]
            db = mf_dof_b[world, m]
            if (da >= 0) == (db >= 0):
                continue
            body = mf_body_a[world, m]
            if db >= 0:
                body = mf_body_b[world, m]
            first = int(-1)
            for i in range(scratch[world, KMAX], s1):
                r = scratch[world, i]
                if first < 0 and (body_a[world, r] == body or body_b[world, r] == body):
                    first = i
            if first < s0:
                continue
            # Keep room for the original contacts of the blocks that follow.
            if n_out - start >= KG or n_out + (total - s1) >= KMAX:
                flags = flags | STATUS_OVERFLOW
                continue
            blk_row[world, n_out] = MF_ROW + m
            n_out += 1
        n = 3 * (n_out - start)
        blk_gs[world, g + 1] = n_out
        blk_goff[world, g + 1] = blk_goff[world, g] + n * n
    blk_n[world] = n_out
    status[world] = flags


@wp.kernel(enable_backward=False)
def _couple(
    cand_row: wp.array2d[int],
    cand_n: wp.array[int],
    J: wp.array3d[float],
    Y: wp.array3d[float],
    # outputs
    gnn: wp.array3d[float],
):
    """The candidates' normal rows' entries of G."""
    world, p, q = wp.tid()
    k = cand_n[world]
    if p >= k or q >= k or q < p:
        return
    value = _entry(J, Y, world, cand_row[world, p], cand_row[world, q])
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
    row_w: wp.array2d[float],
    row_mu: wp.array2d[float],
    row_parent: wp.array2d[int],
    mf_J_a: wp.array3d[float],
    mf_J_b: wp.array3d[float],
    mf_Y_a: wp.array3d[float],
    mf_Y_b: wp.array3d[float],
    mf_dof_a: wp.array2d[int],
    mf_dof_b: wp.array2d[int],
    mf_eff_mass_inv: wp.array2d[float],
    mf_row_w: wp.array2d[float],
    mf_row_mu: wp.array2d[float],
    regularize: int,
    # outputs
    G: wp.array2d[float],
    blk_rowid: wp.array2d[int],
    blk_next: wp.array2d[int],
    blk_creg: wp.array2d[float],
    blk_mu: wp.array2d[float],
):
    """One thread per block row: its row of the block's G (the diagonal is the row's own, cfm included) and its entry
    of the row table."""
    world, slot = wp.tid()
    g, a = block_slot(blk_gs, blk_ng, world, slot)
    if g < 0:
        return
    c0 = blk_gs[world, g]
    n = 3 * (blk_gs[world, g + 1] - c0)
    off = blk_goff[world, g]
    ra = blk_row[world, c0 + a // 3] + a % 3
    own = float(0.0)
    if ra < MF_ROW:
        own = diag[world, ra]
    else:
        inv = mf_eff_mass_inv[world, ra - MF_ROW]
        if inv > 0.0:
            own = 1.0 / inv
    for b in range(n):
        rb = blk_row[world, c0 + b // 3] + b % 3
        value = float(0.0)
        if a == b:
            value = own
        else:
            value = _g_entry(J, Y, mf_J_a, mf_J_b, mf_Y_a, mf_Y_b, mf_dof_a, mf_dof_b, world, ra, rb)
        G[world, off + a * n + b] = value
    creg = float(0.0)
    mu = float(0.0)
    if a % 3 == 0:
        w = float(1.0)
        if ra < MF_ROW:
            mu = row_mu[world, ra + 1]
            if row_w.shape[1] > 1:
                w = row_w[world, ra]
        else:
            mu = mf_row_mu[world, ra - MF_ROW + 1]
            if mf_row_w.shape[1] > 1:
                w = mf_row_w[world, ra - MF_ROW]
        if regularize != 0 and w > 0.0 and w < 1.0:
            creg = (1.0 - w) / w * own
    write_block_row(world, slot, ra, creg, mu, blk_row, blk_gs, blk_ng, row_parent, blk_rowid, blk_next, blk_creg,
                    blk_mu)  # fmt: skip


# The residual of block row a at the world velocity, and the velocity change Y dlambda, each DOF one lane's sum in row
# order (deterministic run to run). FREE_MEMBERS controls whether free-body member rows (MF_ROW ids) are compiled in.
_RESIDUAL = """
#if FREE_MEMBERS
            if (ra < MF) {
#endif
                const float* Ja = J.data + jy + (size_t)ra * D;
                u = rhs.data[(size_t)world * rhs.shape[1] + ra];
                for (int d = 0; d < D; ++d) {
                    const int gd = dofs[d];
                    if (gd >= 0) u += Ja[d] * v_out.data[gd];
                }
#if FREE_MEMBERS
            } else {
                const int m = ra - MF;
                u = mf_rhs.data[(size_t)world * mf_rhs.shape[1] + m];
                const int da = mfda[m], db = mfdb[m];
                for (int k = 0; k < 6; ++k) {
                    if (da >= 0) { const int gd = dofs[da + k]; if (gd >= 0) u += mfJa[m * 6 + k] * v_out.data[gd]; }
                    if (db >= 0) { const int gd = dofs[db + k]; if (gd >= 0) u += mfJb[m * 6 + k] * v_out.data[gd]; }
                }
            }
#endif
"""
_APPLY = """
        for (int d = lane; d < D; d += 32) {
            const int gd = dofs[d];
            if (gd < 0) continue;
            float dv = 0.0f;
            for (int a = 0; a < n; ++a) {
                const float da = s_x[a] - s_l0[a];
                if (da == 0.0f) continue;
                const int ra = rowid[base + a];
#if FREE_MEMBERS
                if (ra < MF) {
#endif
                    dv += Y.data[jy + (size_t)ra * D + d] * da;
#if FREE_MEMBERS
                } else {
                    const int m = ra - MF, fa = mfda[m], fb = mfdb[m];
                    if (fa >= 0 && d >= fa && d < fa + 6) dv += mfYa[m * 6 + d - fa] * da;
                    if (fb >= 0 && d >= fb && d < fb + 6) dv += mfYb[m * 6 + d - fb] * da;
                }
#endif
            }
            v_out.data[gd] += dv;
        }
"""
_SETUP = """
    const int D = J.shape[2];
    const size_t jy = (size_t)world * J.shape[1] * D;
    const int* dofs = world_dof_indices.data + (size_t)world * world_dof_indices.shape[1];
    // The table is prepared once per step for the position solve; velocity iterations solve the rigid law.
    if (!regularize) creg_scale = 0.0f;
#if FREE_MEMBERS
    // The free-body rows a block holds (MF_ROW ids): their J, Y = H^-1 J^T on six DOFs, DOF starts and impulses.
    const int MF = MF_BASE;
    const size_t mfo = (size_t)world * mf_rhs.shape[1];
    const float* mfJa = mf_J_a.data + mfo * 6;
    const float* mfJb = mf_J_b.data + mfo * 6;
    const float* mfYa = mf_Y_a.data + mfo * 6;
    const float* mfYb = mf_Y_b.data + mfo * 6;
    const int* mfda = mf_dof_a.data + mfo;
    const int* mfdb = mf_dof_b.data + mfo;
    float* mflam = mf_impulses.data + mfo;
#endif
""".replace("MF_BASE", str(MF_ROW))
_LAM_REF = "return row >= MF ? mflam[row - MF] : lam[row];"


@cache
def _solve_kernel(free_members: bool):
    """The block solve; ``free_members`` compiles in the free-body rows ``_attach`` adds (MF_ROW ids)."""
    flag = f"#define FREE_MEMBERS {1 if free_members else 0}\n"
    lam_ref = _LAM_REF if free_members else "return lam[row];"
    snippet = block_solve_snippet(INNER_IMMEDIATE, _RESIDUAL, _APPLY, flag + _SETUP, lam_ref)

    @wp.func_native(snippet)
    def solve_native(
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
        J: wp.array3d[float],
        Y: wp.array3d[float],
        rhs: wp.array2d[float],
        world_dof_indices: wp.array2d[int],
        mf_J_a: wp.array3d[float],
        mf_J_b: wp.array3d[float],
        mf_Y_a: wp.array3d[float],
        mf_Y_b: wp.array3d[float],
        mf_dof_a: wp.array2d[int],
        mf_dof_b: wp.array2d[int],
        mf_rhs: wp.array2d[float],
        friction: int,
        regularize: int,
        impulses: wp.array2d[float],
        mf_impulses: wp.array2d[float],
        v_out: wp.array[float],
    ): ...

    def immediate_block_solve(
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
        J: wp.array3d[float],
        Y: wp.array3d[float],
        rhs: wp.array2d[float],
        world_dof_indices: wp.array2d[int],
        mf_J_a: wp.array3d[float],
        mf_J_b: wp.array3d[float],
        mf_Y_a: wp.array3d[float],
        mf_Y_b: wp.array3d[float],
        mf_dof_a: wp.array2d[int],
        mf_dof_b: wp.array2d[int],
        mf_rhs: wp.array2d[float],
        friction: int,
        regularize: int,
        impulses: wp.array2d[float],
        mf_impulses: wp.array2d[float],
        v_out: wp.array[float],
    ):
        tile, _t = wp.tid()
        solve_native(
            tile, world_count, blk_gs, blk_goff, blk_ng, G, blk_rowid, blk_next, blk_creg, blk_mu, blk_L, row_parent,
            J, Y, rhs, world_dof_indices, mf_J_a, mf_J_b, mf_Y_a, mf_Y_b, mf_dof_a, mf_dof_b, mf_rhs, friction,
            regularize, impulses, mf_impulses, v_out,
        )  # fmt: skip

    return wp.kernel(enable_backward=False, module="unique", module_options=WARP_DETERMINISM_OFF)(immediate_block_solve)


# The sweep's joint-friction update, one warp per world with a block: the rows of a 32-row chunk in order, each
# residual a fixed-order warp sum.
_JOINT_FRICTION_PASS = f"""
#if defined(__CUDA_ARCH__)
    const int lane = threadIdx.x & 31;
    const int world = tile * {WARP_WORLDS} + (threadIdx.x >> 5);
    if (world >= world_count || blk_ng.data[world] == 0) return;
    const int m = min(row_count.data[world], row_type.shape[1]);
    const int D = J.shape[2];
    const size_t jy = (size_t)world * J.shape[1] * D;
    const int* dofs = world_dof_indices.data + (size_t)world * world_dof_indices.shape[1];
    const int* types = row_type.data + (size_t)world * row_type.shape[1];
    float* lam = impulses.data + (size_t)world * impulses.shape[1];
    for (int first = 0; first < m; first += 32) {{
        const int mine = first + lane;
        unsigned pending = __ballot_sync(0xFFFFFFFFu, mine < m && types[mine] == {int(PGS_CONSTRAINT_TYPE_JOINT_FRICTION)});
        while (pending) {{
            const int r = first + __ffs(pending) - 1;
            pending &= pending - 1;
            const float denom = diag.data[(size_t)world * diag.shape[1] + r];
            if (denom <= 0.0f) continue;
            const float* Jr = J.data + jy + (size_t)r * D;
            float sum = 0.0f;
            for (int d = lane; d < D; d += 32) {{
                const int gd = dofs[d];
                if (gd >= 0) sum += Jr[d] * v_out.data[gd];
            }}
            for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
            const float residual = __shfl_sync(0xFFFFFFFFu, sum, 0) + rhs.data[(size_t)world * rhs.shape[1] + r];
            const float mu = row_mu.data[(size_t)world * row_mu.shape[1] + r];
            const float old_impulse = lam[r];
            const float new_impulse = fminf(fmaxf(old_impulse - omega * residual / denom, -mu), mu);
            const float delta_impulse = new_impulse - old_impulse;
            __syncwarp();
            if (lane == 0) lam[r] = new_impulse;
            if (delta_impulse != 0.0f) {{
                const float* Yr = Y.data + jy + (size_t)r * D;
                for (int d = lane; d < D; d += 32) {{
                    const int gd = dofs[d];
                    if (gd >= 0) v_out.data[gd] += Yr[d] * delta_impulse;
                }}
            }}
            __syncwarp();
        }}
    }}
#endif
"""


@wp.func_native(_JOINT_FRICTION_PASS)
def _joint_friction_native(
    tile: int,
    world_count: int,
    blk_ng: wp.array[int],
    row_count: wp.array[int],
    row_type: wp.array2d[int],
    world_dof_indices: wp.array2d[int],
    rhs: wp.array2d[float],
    diag: wp.array2d[float],
    row_mu: wp.array2d[float],
    J: wp.array3d[float],
    Y: wp.array3d[float],
    omega: float,
    impulses: wp.array2d[float],
    v_out: wp.array[float],
): ...


@wp.kernel(enable_backward=False)
def _joint_friction_after_blocks(
    world_count: int,
    blk_ng: wp.array[int],
    row_count: wp.array[int],
    row_type: wp.array2d[int],
    world_dof_indices: wp.array2d[int],
    rhs: wp.array2d[float],
    diag: wp.array2d[float],
    row_mu: wp.array2d[float],
    J: wp.array3d[float],
    Y: wp.array3d[float],
    omega: float,
    impulses: wp.array2d[float],
    v_out: wp.array[float],
):
    """The joint-friction rows of each world with a block, against the velocity its blocks left."""
    tile, _t = wp.tid()
    _joint_friction_native(
        tile, world_count, blk_ng, row_count, row_type, world_dof_indices, rhs, diag, row_mu, J, Y, omega, impulses,
        v_out,
    )  # fmt: skip


class ImmediateBlock:
    """Find, build and solve the pinch blocks of the immediate response's dense rows (the search in ``pinch``)."""

    def __init__(self, solver):
        model = solver.model
        self.device = model.device
        self.worlds = solver._world_count
        self.rows = int(solver._articulation_constraint_max)
        self.search = sr = PinchSearch(self.worlds, self.rows, model.body_count, self.device)
        self.body_a = wp.full((self.worlds, self.rows), -1, dtype=wp.int32, device=self.device)
        self.body_b = wp.full((self.worlds, self.rows), -1, dtype=wp.int32, device=self.device)
        # Each body's articulation (-1 for one the solve does not move).
        responding = solver._articulation_response_dof_count.numpy()
        joint_art = model.joint_articulation.numpy()
        body_art = np.full(max(model.body_count, 1), -1, dtype=np.int32)
        child = model.joint_child.numpy()
        for j in range(model.joint_count):
            art = int(joint_art[j])
            if art >= 0 and responding[art] > 0 and child[j] >= 0:
                body_art[child[j]] = art
        self.body_art = wp.array(body_art, dtype=wp.int32, device=self.device)
        self.any_block = sr.any_block
        # Free-body members (``_attach``): the 3-row free-body contacts. Angular friction rows break that layout.
        self.attach_free = int(bool(solver._has_free_rigid_bodies) and not solver._free_rigid_angular_rows)
        self.scratch = wp.zeros((max(self.worlds, 1), 2 * KMAX + 2), dtype=wp.int32, device=self.device)
        self.plain_owner = wp.zeros(max(self.worlds, 1), dtype=wp.int32, device=self.device)
        self.block_owner = wp.zeros(max(self.worlds, 1), dtype=wp.int32, device=self.device)

    def _search(self, solver, contacts, geometric: int) -> None:
        sr = self.search
        sr.begin()
        sr.any_block.zero_()
        if contacts is not None and contacts.rigid_contact_active_capacity:
            wp.launch(
                _mark,
                dim=contacts.rigid_contact_active_capacity,
                inputs=[
                    solver._vmm_step_contact_count(contacts),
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
                    solver._articulation_world_dof_offset,
                    solver._articulation_response_dof_count,
                    solver._J_world,
                    solver._Y_world,
                    0.0 if geometric else float(sr.tau),
                    solver._local_solve_owner,
                    int(SKIP_OPENING and not geometric),
                    solver._rhs,
                    solver._v_out if solver._v_out is not None else solver._rhs.flatten(),
                    solver._world_dof_indices,
                    geometric,
                ],
                outputs=[self.body_a, self.body_b, sr.row_flag, sr.side_n, sr.box],
                device=self.device,
            )
        sr.select(solver._constraint_count, self.body_a, self.body_b, self.body_art)

    def claim(self, solver, contacts) -> None:
        """Right after the worlds' owners are chosen, before J Y: worlds with an opposed grasp take the general sweep,
        whose rows the blocks are built from (an articulation-local solve keeps its world's rows to itself)."""
        self._search(solver, contacts, 1)
        wp.launch(_claim, dim=self.worlds, inputs=[self.search.cand_n, self.search.cand_core],
                  outputs=[solver._local_solve_owner], device=self.device)  # fmt: skip

    def prepare(self, solver, contacts, regularize: bool) -> None:
        """This step's blocks, their matrices and step sizes: the rows are fixed for the step. A step without a candidate
        contact in any world skips everything past the candidate search on the device."""
        sr = self.search
        self._search(solver, contacts, 0)
        # No block until form_blocks finds one; a skipped stage leaves no stale block behind.
        sr.blk_ng.zero_()

        def blocks():
            wp.launch(
                _couple,
                dim=(self.worlds, KMAX, KMAX),
                inputs=[sr.cand_row, sr.cand_n, solver._J_world, solver._Y_world],
                outputs=[sr.gnn],
                device=self.device,
            )
            sr.form_blocks(self.body_a, self.body_b)
            if self.attach_free:
                wp.launch(
                    _attach,
                    dim=self.worlds,
                    inputs=[self.attach_free, self.body_a, self.body_b, solver._mf_constraint_count,
                            solver._mf_row_type, solver._mf_row_parent, solver._mf_dof_a, solver._mf_dof_b,
                            solver._mf_body_a, solver._mf_body_b, solver._mf_eff_mass_inv, self.body_art, solver._is_free_rigid,
                            self.scratch],
                    outputs=[sr.blk_row, sr.blk_gs, sr.blk_goff, sr.blk_ng, sr.blk_n, sr.status],
                    device=self.device,
                )  # fmt: skip
            wp.launch(
                _build,
                dim=(self.worlds, 3 * KMAX),
                inputs=[sr.blk_row, sr.blk_gs, sr.blk_goff, sr.blk_ng, solver._J_world, solver._Y_world, solver._diag,
                        solver._row_w, solver._row_mu, solver._row_parent, solver._mf_J_a, solver._mf_J_b,
                        solver._mf_MiJt_a, solver._mf_MiJt_b, solver._mf_dof_a, solver._mf_dof_b,
                        solver._mf_eff_mass_inv, solver._mf_row_w, solver._mf_row_mu, int(regularize)],
                outputs=[sr.G, sr.blk_rowid, sr.blk_next, sr.blk_creg, sr.blk_mu],
                device=self.device,
            )  # fmt: skip
            sr.step_sizes(solver._row_parent, solver._impulses)
            if solver._immediate_colors is None and solver._contact_unit_sweep is None:
                # Only the general sweep reads the owner masks (SolverSteel._launch_pgs_solve).
                wp.launch(_owners, dim=self.worlds, inputs=[solver._local_solve_owner, sr.blk_ng],
                          outputs=[self.plain_owner, self.block_owner], device=self.device)  # fmt: skip

        solver._propagation_branch(sr.any_candidate, blocks, lambda: None)

    def solve(self, solver, rhs, *, friction: bool, regularize: bool) -> None:
        """Solve every block against the current world velocity and move it by the impulse change.

        ``regularize`` is the sweep's phase flag: the table carries the position solve's regularization, which the
        velocity iterations leave out.
        """
        sr = self.search
        wp.launch_tiled(
            _solve_kernel(bool(self.attach_free)),
            dim=[(self.worlds + WARP_WORLDS - 1) // WARP_WORLDS],
            inputs=[self.worlds, *sr.table(), sr.blk_L, solver._row_parent, solver._J_world, solver._Y_world, rhs,
                    solver._world_dof_indices, solver._mf_J_a, solver._mf_J_b, solver._mf_MiJt_a, solver._mf_MiJt_b,
                    solver._mf_dof_a, solver._mf_dof_b, solver._block_mf_rhs, int(friction), int(regularize)],
            outputs=[solver._impulses, solver._mf_impulses, solver._v_out],
            block_dim=32 * WARP_WORLDS,
            device=self.device,
        )  # fmt: skip
        if solver._joint_friction_warp_kernels:
            wp.launch_tiled(
                _joint_friction_after_blocks,
                dim=[(self.worlds + WARP_WORLDS - 1) // WARP_WORLDS],
                inputs=[self.worlds, sr.blk_ng, solver._constraint_count, solver._row_type, solver._world_dof_indices,
                        rhs, solver._diag, solver._row_mu, solver._J_world, solver._Y_world, solver._relaxation],
                outputs=[solver._impulses, solver._v_out],
                block_dim=32 * WARP_WORLDS,
                device=self.device,
            )  # fmt: skip
