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
    GCAP,
    INNER_IMMEDIATE,
    KG,
    KMAX,
    MF_ROW,
    NB,
    STATUS_OVERFLOW,
    WARP_WORLDS,
    PinchSearch,
    block_solve_snippet,
    mark_row,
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
def _entry_art(
    J: wp.array3d[float],
    Y: wp.array3d[float],
    art_offset: wp.array[int],
    art_dofs: wp.array[int],
    world: int,
    ra: int,
    rb: int,
    aa: int,
    ab: int,
    ba: int,
    bb: int,
):
    """G_ab = J_a Y_b over only the shared articulation(s) of {aa, ab} and {ba, bb}."""
    value = float(0.0)
    if aa >= 0 and (aa == ba or aa == bb):
        oa = art_offset[aa]
        na = art_dofs[aa]
        for k in range(na):
            d = oa + k
            value += J[world, ra, d] * Y[world, rb, d]
    if ab >= 0 and ab != aa and (ab == ba or ab == bb):
        ob = art_offset[ab]
        nb = art_dofs[ab]
        for k in range(nb):
            d = ob + k
            value += J[world, ra, d] * Y[world, rb, d]
    return value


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
    body_a: wp.array2d[int],
    body_b: wp.array2d[int],
    body_art: wp.array[int],
    art_offset: wp.array[int],
    art_dofs: wp.array[int],
    J: wp.array3d[float],
    Y: wp.array3d[float],
    # outputs
    gnn: wp.array3d[float],
):
    """The candidates' normal rows' entries of G, dotted only over shared articulation DOFs."""
    world, p, q = wp.tid()
    k = cand_n[world]
    if p >= k or q >= k or q < p:
        return
    rp = cand_row[world, p]
    rq = cand_row[world, q]
    bap = body_a[world, rp]
    bbp = body_b[world, rp]
    baq = body_a[world, rq]
    bbq = body_b[world, rq]
    aap = body_art[bap] if bap >= 0 else -1
    abp = body_art[bbp] if bbp >= 0 else -1
    aaq = body_art[baq] if baq >= 0 else -1
    abq = body_art[bbq] if bbq >= 0 else -1
    value = _entry_art(J, Y, art_offset, art_dofs, world, rp, rq, aap, abp, aaq, abq)
    gnn[world, p, q] = value
    gnn[world, q, p] = value


_BUILD_WARPS = 4
_BUILD_SNIPPET = f"""
#if defined(__CUDA_ARCH__)
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int idx = tile * {_BUILD_WARPS} + wid;
    const int slots = {3 * KMAX};
    const int world = idx / slots;
    if (world >= world_count) return;
    const int slot = idx - world * slots;
    const int ng = blk_ng.data[world];
    if (ng == 0) return;
    const int* gs = blk_gs.data + world * ({KMAX} + 1);
    const int c_idx = slot / 3;
    if (c_idx >= gs[ng]) return;
    int g = -1;
    int a = 0;
    for (int gi = 0; gi < ng; ++gi) {{
        if (c_idx < gs[gi + 1]) {{
            g = gi;
            a = slot - 3 * gs[gi];
            break;
        }}
    }}
    if (g < 0) return;
    const int MF = {MF_ROW};
    const int c0 = gs[g];
    const int n = 3 * (gs[g + 1] - c0);
    const int off = blk_goff.data[world * ({KMAX} + 1) + g];
    const int* brow = blk_row.data + world * {KMAX};
    const int r0a = brow[c_idx];
    const int ra = r0a + (a % 3);
    const int D = J.shape[2];
    const size_t jy = (size_t)world * J.shape[1] * D;
    const size_t ba_stride = body_a.shape[1];
    const int* wba = body_a.data + (size_t)world * ba_stride;
    const int* wbb = body_b.data + (size_t)world * ba_stride;
    int aa = -1, ab = -1;
    if (ra < MF) {{
        const int b0 = wba[r0a];
        const int b1 = wbb[r0a];
        if (b0 >= 0) aa = body_art.data[b0];
        if (b1 >= 0) ab = body_art.data[b1];
    }}
    if ((a % 3) == 0 && lane == 0) {{
        const int base2 = world * (2 * {KMAX}) + 2 * c_idx;
        if (ra < MF) {{
            blk_art_off.data[base2] = aa >= 0 ? art_offset.data[aa] : 0;
            blk_art_size.data[base2] = aa >= 0 ? art_dofs.data[aa] : 0;
            const bool has_b = ab >= 0 && ab != aa;
            blk_art_off.data[base2 + 1] = has_b ? art_offset.data[ab] : 0;
            blk_art_size.data[base2 + 1] = has_b ? art_dofs.data[ab] : 0;
        }} else {{
            blk_art_off.data[base2] = 0;
            blk_art_size.data[base2] = 0;
            blk_art_off.data[base2 + 1] = 0;
            blk_art_size.data[base2 + 1] = 0;
        }}
    }}
    float own = 0.0f;
    if (ra < MF) {{
        own = diag.data[(size_t)world * diag.shape[1] + ra];
    }} else {{
        const float inv = mf_eff_mass_inv.data[(size_t)world * mf_eff_mass_inv.shape[1] + (ra - MF)];
        if (inv > 0.0f) own = 1.0f / inv;
    }}
    float* Gg = G.data + (size_t)world * {GCAP} + off;
    if (lane == 0) Gg[a * n + a] = own;
    const size_t mfo = (size_t)world * mf_dof_a.shape[1];
    const int* mfda = mf_dof_a.data + mfo;
    const int* mfdb = mf_dof_b.data + mfo;
    const float* mfJa = mf_J_a.data + mfo * 6;
    const float* mfJb = mf_J_b.data + mfo * 6;
    const float* mfYa = mf_Y_a.data + mfo * 6;
    const float* mfYb = mf_Y_b.data + mfo * 6;
    // Upper triangle only (G is symmetric), coalesced warp dot over shared articulation DOFs.
    for (int b = a + 1; b < n; ++b) {{
        const int r0b = brow[c0 + b / 3];
        const int rb = r0b + (b % 3);
        if (ra < MF && rb < MF) {{
            int ba = -1, bb = -1;
            const int c0b = wba[r0b];
            const int c1b = wbb[r0b];
            if (c0b >= 0) ba = body_art.data[c0b];
            if (c1b >= 0) bb = body_art.data[c1b];
            float acc = 0.0f;
            if (aa >= 0 && (aa == ba || aa == bb)) {{
                const int oa = art_offset.data[aa];
                const int na = art_dofs.data[aa];
                const float* Ja = J.data + jy + (size_t)ra * D + oa;
                const float* Yb = Y.data + jy + (size_t)rb * D + oa;
                for (int k = lane; k < na; k += 32) acc += Ja[k] * Yb[k];
            }}
            if (ab >= 0 && ab != aa && (ab == ba || ab == bb)) {{
                const int ob = art_offset.data[ab];
                const int nb = art_dofs.data[ab];
                const float* Ja = J.data + jy + (size_t)ra * D + ob;
                const float* Yb = Y.data + jy + (size_t)rb * D + ob;
                for (int k = lane; k < nb; k += 32) acc += Ja[k] * Yb[k];
            }}
            for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
            if (lane == 0) {{
                Gg[a * n + b] = acc;
                Gg[b * n + a] = acc;
            }}
        }} else if (lane == 0) {{
            float value = 0.0f;
            if (ra < MF) {{
                const int mb = rb - MF;
                const int da = mfda[mb], db = mfdb[mb];
                const float* Ja = J.data + jy + (size_t)ra * D;
                if (da >= 0) for (int k = 0; k < 6; ++k) value += Ja[da + k] * mfYa[mb * 6 + k];
                if (db >= 0) for (int k = 0; k < 6; ++k) value += Ja[db + k] * mfYb[mb * 6 + k];
            }} else if (rb < MF) {{
                const int ma = ra - MF;
                const int da = mfda[ma], db = mfdb[ma];
                const float* Yb = Y.data + jy + (size_t)rb * D;
                if (da >= 0) for (int k = 0; k < 6; ++k) value += Yb[da + k] * mfJa[ma * 6 + k];
                if (db >= 0) for (int k = 0; k < 6; ++k) value += Yb[db + k] * mfJb[ma * 6 + k];
            }} else {{
                const int ma = ra - MF, mb = rb - MF;
                const int da = mfda[ma], db = mfdb[ma], ea = mfda[mb], eb = mfdb[mb];
                if (da >= 0 && da == ea) for (int k = 0; k < 6; ++k) value += mfJa[ma * 6 + k] * mfYa[mb * 6 + k];
                if (da >= 0 && da == eb) for (int k = 0; k < 6; ++k) value += mfJa[ma * 6 + k] * mfYb[mb * 6 + k];
                if (db >= 0 && db == ea) for (int k = 0; k < 6; ++k) value += mfJb[ma * 6 + k] * mfYa[mb * 6 + k];
                if (db >= 0 && db == eb) for (int k = 0; k < 6; ++k) value += mfJb[ma * 6 + k] * mfYb[mb * 6 + k];
            }}
            Gg[a * n + b] = value;
            Gg[b * n + a] = value;
        }}
    }}
    if (lane == 0) {{
        const int wslot = world * slots + slot;
        blk_rowid.data[wslot] = ra;
        float creg = 0.0f;
        float mu = 0.0f;
        int nxt = -1;
        if ((slot % 3) == 0) {{
            float w = 1.0f;
            if (ra < MF) {{
                mu = row_mu.data[(size_t)world * row_mu.shape[1] + ra + 1];
                if (row_w.shape[1] > 1) w = row_w.data[(size_t)world * row_w.shape[1] + ra];
                if (row_parent.shape[1] > 1) {{
                    const int p = row_parent.data[(size_t)world * row_parent.shape[1] + ra];
                    if (p >= 0 && p != ra) {{
                        nxt = -2 - p;
                        const int total_c = gs[ng];
                        for (int cc = 0; cc < total_c; ++cc) {{
                            if (brow[cc] == p) nxt = 3 * cc;
                        }}
                    }}
                }}
            }} else {{
                mu = mf_row_mu.data[(size_t)world * mf_row_mu.shape[1] + (ra - MF) + 1];
                if (mf_row_w.shape[1] > 1) w = mf_row_w.data[(size_t)world * mf_row_w.shape[1] + (ra - MF)];
            }}
            if (regularize != 0 && w > 0.0f && w < 1.0f) creg = (1.0f - w) / w * own;
        }}
        blk_creg.data[wslot] = creg;
        blk_mu.data[wslot] = mu;
        blk_next.data[wslot] = nxt;
    }}
#endif
"""


@cache
def _build_kernel():
    """Warp-per-block-row builder for G (symmetric, shared-articulation DOFs only) and the row table."""

    @wp.func_native(_BUILD_SNIPPET)
    def build_native(
        tile: int,
        world_count: int,
        blk_row: wp.array2d[int],
        blk_gs: wp.array2d[int],
        blk_goff: wp.array2d[int],
        blk_ng: wp.array[int],
        body_a: wp.array2d[int],
        body_b: wp.array2d[int],
        body_art: wp.array[int],
        art_offset: wp.array[int],
        art_dofs: wp.array[int],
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
        G: wp.array2d[float],
        blk_rowid: wp.array2d[int],
        blk_next: wp.array2d[int],
        blk_creg: wp.array2d[float],
        blk_mu: wp.array2d[float],
        blk_art_off: wp.array2d[int],
        blk_art_size: wp.array2d[int],
    ): ...

    def immediate_block_build(
        world_count: int,
        blk_row: wp.array2d[int],
        blk_gs: wp.array2d[int],
        blk_goff: wp.array2d[int],
        blk_ng: wp.array[int],
        body_a: wp.array2d[int],
        body_b: wp.array2d[int],
        body_art: wp.array[int],
        art_offset: wp.array[int],
        art_dofs: wp.array[int],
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
        G: wp.array2d[float],
        blk_rowid: wp.array2d[int],
        blk_next: wp.array2d[int],
        blk_creg: wp.array2d[float],
        blk_mu: wp.array2d[float],
        blk_art_off: wp.array2d[int],
        blk_art_size: wp.array2d[int],
    ):
        tile, _t = wp.tid()
        build_native(
            tile, world_count, blk_row, blk_gs, blk_goff, blk_ng, body_a, body_b, body_art, art_offset, art_dofs,
            J, Y, diag, row_w, row_mu, row_parent, mf_J_a, mf_J_b, mf_Y_a, mf_Y_b, mf_dof_a, mf_dof_b,
            mf_eff_mass_inv, mf_row_w, mf_row_mu, regularize, G, blk_rowid, blk_next, blk_creg, blk_mu,
            blk_art_off, blk_art_size,
        )  # fmt: skip

    return wp.kernel(enable_backward=False, module="unique", module_options=WARP_DETERMINISM_OFF)(immediate_block_build)


# Coalesced warp-per-contact residual (s_u, s_l0, s_x) and velocity update over only the contact's two articulations.
# FREE_MEMBERS controls whether free-body member rows (MF_ROW ids) are compiled in.
_SOLVE_WARP_WORLDS = 1
_SOLVE_SHG = NB * (NB + 1)
_RESIDUAL = """
        const int c0 = gs[g];
        const int nc = n / 3;
        for (int c = 0; c < nc; ++c) {
            const int a = 3 * c;
            const int ra = rowid[base + a];
#if FREE_MEMBERS
            if (ra < MF) {
#endif
                const int c_world = c0 + c;
                const int oa0 = art_off[2 * c_world], na0 = art_size[2 * c_world];
                const int oa1 = art_off[2 * c_world + 1], na1 = art_size[2 * c_world + 1];
                const float* J0 = J.data + jy + (size_t)ra * D;
                const float* J1 = J0 + D;
                const float* J2 = J1 + D;
                float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f;
                for (int k = lane; k < na0; k += 32) {
                    const int d = oa0 + k;
                    const int gd = dofs[d];
                    if (gd >= 0) {
                        const float vd = v_out.data[gd];
                        u0 += J0[d] * vd;
                        u1 += J1[d] * vd;
                        u2 += J2[d] * vd;
                    }
                }
                for (int k = lane; k < na1; k += 32) {
                    const int d = oa1 + k;
                    const int gd = dofs[d];
                    if (gd >= 0) {
                        const float vd = v_out.data[gd];
                        u0 += J0[d] * vd;
                        u1 += J1[d] * vd;
                        u2 += J2[d] * vd;
                    }
                }
                for (int o = 16; o > 0; o >>= 1) {
                    u0 += __shfl_xor_sync(0xFFFFFFFFu, u0, o);
                    u1 += __shfl_xor_sync(0xFFFFFFFFu, u1, o);
                    u2 += __shfl_xor_sync(0xFFFFFFFFu, u2, o);
                }
                if (lane == 0) {
                    const size_t rhso = (size_t)world * rhs.shape[1] + ra;
                    s_u[a] = rhs.data[rhso] + u0;
                    s_u[a + 1] = rhs.data[rhso + 1] + u1;
                    s_u[a + 2] = rhs.data[rhso + 2] + u2;
                    s_l0[a] = lam_ref(ra); s_x[a] = s_l0[a];
                    s_l0[a + 1] = lam_ref(ra + 1); s_x[a + 1] = s_l0[a + 1];
                    s_l0[a + 2] = lam_ref(ra + 2); s_x[a + 2] = s_l0[a + 2];
                }
#if FREE_MEMBERS
            } else {
                if (lane < 3) {
                    const int m = ra - MF + lane;
                    float u = mf_rhs.data[(size_t)world * mf_rhs.shape[1] + m];
                    const int da = mfda[m], db = mfdb[m];
                    for (int k = 0; k < 6; ++k) {
                        if (da >= 0) { const int gd = dofs[da + k]; if (gd >= 0) u += mfJa[m * 6 + k] * v_out.data[gd]; }
                        if (db >= 0) { const int gd = dofs[db + k]; if (gd >= 0) u += mfJb[m * 6 + k] * v_out.data[gd]; }
                    }
                    s_u[a + lane] = u;
                    s_l0[a + lane] = lam_ref(ra + lane);
                    s_x[a + lane] = s_l0[a + lane];
                }
            }
#endif
        }
"""
_APPLY = """
        for (int c = 0; c < nc; ++c) {
            const int a = 3 * c;
            const float d0 = s_x[a] - s_l0[a];
            const float d1 = s_x[a + 1] - s_l0[a + 1];
            const float d2 = s_x[a + 2] - s_l0[a + 2];
            if (d0 == 0.0f && d1 == 0.0f && d2 == 0.0f) continue;
            const int ra = rowid[base + a];
#if FREE_MEMBERS
            if (ra < MF) {
#endif
                const int c_world = c0 + c;
                const int oa0 = art_off[2 * c_world], na0 = art_size[2 * c_world];
                const int oa1 = art_off[2 * c_world + 1], na1 = art_size[2 * c_world + 1];
                const float* Y0 = Y.data + jy + (size_t)ra * D;
                const float* Y1 = Y0 + D;
                const float* Y2 = Y1 + D;
                for (int k = lane; k < na0; k += 32) {
                    const int d = oa0 + k;
                    const int gd = dofs[d];
                    if (gd >= 0) v_out.data[gd] += Y0[d] * d0 + Y1[d] * d1 + Y2[d] * d2;
                }
                for (int k = lane; k < na1; k += 32) {
                    const int d = oa1 + k;
                    const int gd = dofs[d];
                    if (gd >= 0) v_out.data[gd] += Y0[d] * d0 + Y1[d] * d1 + Y2[d] * d2;
                }
#if FREE_MEMBERS
            } else if (lane < 6) {
                const int m = ra - MF;
                const int fa = mfda[m], fb = mfdb[m];
                if (fa >= 0) {
                    const int gd = dofs[fa + lane];
                    if (gd >= 0)
                        v_out.data[gd] += mfYa[m * 6 + lane] * d0 + mfYa[(m + 1) * 6 + lane] * d1 + mfYa[(m + 2) * 6 + lane] * d2;
                }
                if (fb >= 0) {
                    const int gd = dofs[fb + lane];
                    if (gd >= 0)
                        v_out.data[gd] += mfYb[m * 6 + lane] * d0 + mfYb[(m + 1) * 6 + lane] * d1 + mfYb[(m + 2) * 6 + lane] * d2;
                }
            }
#endif
        }
"""
_SETUP = """
    const int D = J.shape[2];
    const size_t jy = (size_t)world * J.shape[1] * D;
    const int* dofs = world_dof_indices.data + (size_t)world * world_dof_indices.shape[1];
    const int* art_off = blk_art_off.data + world * (2 * KMAX_VAL);
    const int* art_size = blk_art_size.data + world * (2 * KMAX_VAL);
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
""".replace("MF_BASE", str(MF_ROW)).replace("KMAX_VAL", str(KMAX))
_LAM_REF = "return row >= MF ? mflam[row - MF] : lam[row];"


@cache
def _solve_kernel(free_members: bool):
    """The block solve; ``free_members`` compiles in the free-body rows ``_attach`` adds (MF_ROW ids)."""
    flag = f"#define FREE_MEMBERS {1 if free_members else 0}\n"
    lam_ref = _LAM_REF if free_members else "return lam[row];"
    snippet = block_solve_snippet(
        INNER_IMMEDIATE,
        _RESIDUAL,
        _APPLY,
        flag + _SETUP,
        lam_ref,
        warp_worlds=_SOLVE_WARP_WORLDS,
        shg=_SOLVE_SHG,
        custom_residual=True,
    )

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
        blk_art_off: wp.array2d[int],
        blk_art_size: wp.array2d[int],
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
        blk_art_off: wp.array2d[int],
        blk_art_size: wp.array2d[int],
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
            tile, world_count, blk_gs, blk_goff, blk_ng, G, blk_rowid, blk_next, blk_creg, blk_mu, blk_L,
            blk_art_off, blk_art_size, row_parent, J, Y, rhs, world_dof_indices, mf_J_a, mf_J_b, mf_Y_a, mf_Y_b,
            mf_dof_a, mf_dof_b, mf_rhs, friction, regularize, impulses, mf_impulses, v_out,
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
        self.blk_art_off = wp.zeros((max(self.worlds, 1), 2 * KMAX), dtype=wp.int32, device=self.device)
        self.blk_art_size = wp.zeros((max(self.worlds, 1), 2 * KMAX), dtype=wp.int32, device=self.device)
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
                inputs=[
                    sr.cand_row,
                    sr.cand_n,
                    self.body_a,
                    self.body_b,
                    self.body_art,
                    solver._articulation_world_dof_offset,
                    solver._articulation_response_dof_count,
                    solver._J_world,
                    solver._Y_world,
                ],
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
            wp.launch_tiled(
                _build_kernel(),
                dim=[(self.worlds * 3 * KMAX + _BUILD_WARPS - 1) // _BUILD_WARPS],
                inputs=[
                    self.worlds, sr.blk_row, sr.blk_gs, sr.blk_goff, sr.blk_ng, self.body_a, self.body_b,
                    self.body_art, solver._articulation_world_dof_offset, solver._articulation_response_dof_count,
                    solver._J_world, solver._Y_world, solver._diag, solver._row_w, solver._row_mu, solver._row_parent,
                    solver._mf_J_a, solver._mf_J_b, solver._mf_MiJt_a, solver._mf_MiJt_b, solver._mf_dof_a,
                    solver._mf_dof_b, solver._mf_eff_mass_inv, solver._mf_row_w, solver._mf_row_mu, int(regularize),
                ],
                outputs=[sr.G, sr.blk_rowid, sr.blk_next, sr.blk_creg, sr.blk_mu, self.blk_art_off, self.blk_art_size],
                block_dim=32 * _BUILD_WARPS,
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
            dim=[(self.worlds + _SOLVE_WARP_WORLDS - 1) // _SOLVE_WARP_WORLDS],
            inputs=[self.worlds, *sr.table(), sr.blk_L, self.blk_art_off, self.blk_art_size, solver._row_parent,
                    solver._J_world, solver._Y_world, rhs, solver._world_dof_indices, solver._mf_J_a, solver._mf_J_b,
                    solver._mf_MiJt_a, solver._mf_MiJt_b, solver._mf_dof_a, solver._mf_dof_b, solver._block_mf_rhs,
                    int(friction), int(regularize)],
            outputs=[solver._impulses, solver._mf_impulses, solver._v_out],
            block_dim=32 * _SOLVE_WARP_WORLDS,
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
