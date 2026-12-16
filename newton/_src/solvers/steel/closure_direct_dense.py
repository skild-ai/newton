# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Dense per-thread variant of the sparse direct closure solve, for small mechanisms.

``closure_direct_sparse.py`` runs one thread block per world and factors ``P K P^T`` with a supernodal Cholesky kept
in shared memory. For a mechanism of a few DOFs (a landing four-bar: 9 DOFs, 3 closure rows) that block is mostly
idle: its levels are a single narrow supernode each, its barriers dominate, and one block per world caps the worlds
resident per SM. This module solves the same system with a few threads per world (``closure_dd_lanes``, default
:data:`DENSE_LANES`), each holding the factor of ``K`` in registers, and every loop over DOFs, supports and ancestors
is unrolled at code generation from the group's static plan (closure supports, ancestor layout, elimination order),
so no index is computed at run time. Only the entries of the factor's static fill pattern are stored and touched
(:func:`factor_pattern`): the other entries of the lower triangle are exact zeros of the factor, so skipping them
changes no output bit, while it shrinks the kernel's registers, arithmetic and source (the 55-DOF Strandbeest's
factor has 460 of the triangle's 1,540 entries).

The kernel writes exactly what the sparse solve writes, so the rest of the step is unchanged: the closure rows scaled
by ``sqrt(w)`` in place (``Jw``), ``qrow``, ``swrow``, ``kdiag``, the velocity, the closure impulses, the status
counters (pivot-shift refactors, pivots still at the floor, rows of other types in the contact range) and, with
``closure_direct_contacts="elim"``, each contact row's response ``cY`` and diagonal term (and, with
``closure_direct_contact_refinements``, the refined response and the sum ``cZ`` of its refinements). The factor uses the same
elimination order (``plan.perm``) and the same pivot floor and shift, so the two paths differ only by float32
summation order.

Selected by :class:`~newton._src.solvers.steel.closure_direct_sparse.DirectSparseBuffers` (:func:`dense_chosen`):
by default from the size of the factor and the world count (:data:`DENSE_WORLDS_BY_ENTRIES`), or for every
articulation of at most ``closure_direct_dense_max_dofs`` DOFs when that override is set (0 keeps the sparse block
solve).
"""

from __future__ import annotations

from functools import cache

import warp as wp

from .friction_patches import WARP_DETERMINISM_OFF
from .kernels import (
    PGS_CONSTRAINT_TYPE_CONNECT,
    PGS_CONSTRAINT_TYPE_CONTACT,
    PGS_CONSTRAINT_TYPE_FRICTION,
    PGS_CONSTRAINT_TYPE_JOINT_LIMIT,
    PGS_CONSTRAINT_TYPE_MIMIC,
)

wp.set_module_options({"enable_backward": False, **WARP_DETERMINISM_OFF})

DENSE_MAX_DOFS = 64
"""Largest articulation [DOFs] the dense kernel takes by default; 0 keeps the sparse block solve everywhere."""

DENSE_WORLDS_BY_ENTRIES = ((300, 1), (600, 4096), (1024, 16384))
"""Default choice of the dense kernel: ``(entries, worlds)`` pairs, from the smallest factor up.

The dense kernel takes an articulation whose factor has at most ``entries`` entries in its fill pattern
(:func:`factor_pattern`) once the group has at least ``worlds`` worlds. Each thread keeps those entries in registers,
so past 300 (a full 24-DOF triangle) the kernel spills and runs fewer worlds per SM, and the block solve stays faster
at small world counts on mechanisms without contacts. Measured on an RTX PRO 6000 Blackwell, mean ms per step:

- Folded scissor linkages (free root, no contacts, a full factor): 325 and 435 entries (25 and 29 DOFs) are up to
  16% slower than the block solve at 1 and 1,024 worlds and 8% to 36% faster from 4,096; 630 and 946 entries (35 and
  43 DOFs) are slower up to 4,096 worlds and 10% to 16% faster from 16,384; 1,326 entries (51 DOFs) compile for about
  500 s.
- Closure ladders on the ground (elim contacts, 20 to 60 DOFs, 108 to 576 entries) and the Strandbeest walker
  (55 DOFs, 460 entries): within 3% of the block solve or faster at every count from 1 to 65,536 worlds, 1.3x to 2.3x
  faster from 4,096.

Compiling the kernel takes about 10 s up to 600 entries, 85 s at 630 for a full factor and 190 s at 946.

Because the choice depends on the world count, the same world can take the block solve in a batch of 2,048 worlds and
this kernel in one of 4,096, and since the two differ in float32 summation order the runs part at rounding (rerunning
one world of a large batch to debug it, for example). ``closure_direct_dense_max_dofs`` pins the choice for every
world count.
"""

DENSE_THREADS = 64
"""Default threads per block of the dense kernel."""

DENSE_LANES = 4
"""Default threads per world of the dense kernel: each factors the world's ``K`` and they split its contact rows."""

DENSE_LANES_LARGE = (2, 100, 16384)
"""``(lanes, entries, worlds)``: groups of at least ``worlds`` worlds whose factor has at least ``entries`` entries take
``lanes`` threads per world by default. Each lane holds the whole factor, so fewer lanes keep more worlds resident;
at 16,384 and 65,536 worlds 2 lanes are as fast as 4 or up to 35% faster from 100 entries up, and up to 1.3% slower
below (the 45-entry landing four-bar)."""


def dense_chosen(D: int, entries: int, worlds: int, max_dofs: int | None = None) -> bool:
    """Whether the dense kernel takes an articulation by default (no per-world timing).

    Args:
        D: The articulation's DOF count.
        entries: Entries of its factor's fill pattern (:func:`factor_pattern`).
        worlds: Worlds in the group.
        max_dofs: The ``closure_direct_dense_max_dofs`` override; when set, every articulation of at most that many
            DOFs takes the dense kernel.
    """
    if max_dofs is not None:
        return 0 < D <= max_dofs
    if not 0 < D <= DENSE_MAX_DOFS:
        return False
    return any(entries <= e and worlds >= w for e, w in DENSE_WORLDS_BY_ENTRIES)


def dense_lanes(entries: int, worlds: int) -> int:
    """Default threads per world of the dense kernel (:data:`DENSE_LANES`, :data:`DENSE_LANES_LARGE`)."""
    lanes, min_entries, min_worlds = DENSE_LANES_LARGE
    return lanes if entries >= min_entries and worlds >= min_worlds else DENSE_LANES


def plan_key(buf) -> tuple:
    """Hashable static description of the group the dense kernel is generated for."""
    plan = buf.plan
    D, KL, KJ = buf.D, buf.KL, buf.KJ
    sup_dof = buf.sup_dof.numpy().reshape(KL, KJ)
    sup_count = buf.sup_count.numpy()
    rows = buf.rows_local.numpy()
    supports = tuple(tuple(int(x) for x in sup_dof[k, : int(sup_count[k])]) for k in range(KL))
    paths = tuple(tuple(int(plan.ancestors[d, s]) for s in range(int(plan.na[d]))) for d in range(D))
    return (
        D,
        int(plan.NA),
        KL,
        KJ,
        int(buf.MAXR),
        int(buf.M_D),
        tuple(int(x) for x in rows),
        supports,
        paths,
        tuple(int(x) for x in plan.perm),
        int(buf.cmode),
        int(buf.C),
        int(buf.KS),
        int(buf.KZ),
        int(buf.sides),
    )


def _kp(i: int, j: int) -> int:
    """Packed index of entry (i, j) of a lower triangle, row-major."""
    if i < j:
        i, j = j, i
    return i * (i + 1) // 2 + j


def factor_pattern(key: tuple) -> list[list[int]]:
    """Rows that can be nonzero in each column of the Cholesky factor of ``P K P^T`` (diagonal first, then ascending).

    ``K = H + J^T W J`` couples a DOF with its ancestors (``H``) and the DOFs of each closure's support with each other
    (``J^T W J``). The symbolic elimination of that graph in the plan's order gives the factor's fill pattern; every
    entry outside it is an exact zero of the numeric factor.

    Args:
        key: The group's static plan, see :func:`plan_key`.

    Returns:
        For each column ``j`` of the factor (in the eliminated order), its row indices: ``j`` first, then the rows
        below the diagonal that can be nonzero, ascending.
    """
    D, _NA, _KL, _KJ, _MAXR, _M_D, _rows, supports, paths, perm, *_ = key
    iperm = [0] * D
    for i, d in enumerate(perm):
        iperm[d] = i
    adj = [set() for _ in range(D)]
    for d in range(D):
        for a in paths[d][1:]:
            adj[iperm[d]].add(iperm[a])
            adj[iperm[a]].add(iperm[d])
    for sup in supports:
        for a in sup:
            for b in sup:
                if a != b:
                    adj[iperm[a]].add(iperm[b])
    cols = []
    for k in range(D):
        below = sorted(x for x in adj[k] if x > k)
        cols.append([k, *below])
        for a in below:  # eliminating k connects its remaining neighbours with each other
            adj[a].update(below)
            adj[a].discard(a)
    return cols


@cache
def get_dd_solve_kernel(
    key: tuple,
    CF: int,
    G: int = 1,
    pattern: bool = True,
    refine: int = 0,
    DW: int = 0,
    MFAC: bool = False,
    WROWS: int = 0,
    VPASS: bool = False,
) -> wp.Kernel:
    """Dense solve kernel for the group described by ``key`` (see :func:`plan_key`), ``G`` threads per world.

    The ``G`` threads of a world (consecutive lanes of one warp) all build and factor ``K`` (identical arithmetic,
    so identical factors) and split its contact rows; the first of them writes everything else. With ``pattern``
    (the default) the factor holds only the entries of :func:`factor_pattern`; without it, the whole packed lower
    triangle, which gives the same outputs bit for bit and serves as the reference in tests. ``refine`` adds that
    many proximal refinements to each contact response (``closure_direct_contact_refinements``) and writes the sum of
    the response's iterates to ``cZ``, from which the sweep takes the closure rows' share of the contact push.

    With ``CMODE`` 2 (``closure_direct_contacts="sweep"``) the world's regular dense rows get their mechanism responses
    ``Y = K^-1 J^T`` in the world buffers ``Jg`` / ``Yg`` (``[world, row, DW]``, mechanism DOFs at ``cbase[world]``)
    and ``cdiag += J Y``; the factored rows (closures, and mimic rows with ``MFAC``) get a zero diagonal. ``refine``
    refines these responses too and writes their iterate sums to ``Zg`` by world row (``[world, row - R0, D]``, ``R0``
    the row offset's unstored leading rows when ``WROWS`` is set), for the closure reaction after the sweep.

    ``VPASS`` (with ``CMODE`` 0 in ``key``): the closure solve of the velocity-only iterations, as
    :func:`~newton._src.solvers.steel.closure_direct_sparse.velocity_pass_snippet` describes: the rows keep the
    position solve's ``sqrt(w)`` scaling (so ``K`` and its factor are that solve's), ``b`` comes from ``rhs``, and the
    impulses are added to the position solve's.
    """
    D, NA, KL, KJ, MAXR, M_D, rows_local, supports, paths, perm, CMODE, C, KS, KZ, SIDES = key
    iperm = [0] * D
    for i, d in enumerate(perm):
        iperm[d] = i
    CONTACT = int(PGS_CONSTRAINT_TYPE_CONTACT)
    FRICTION = int(PGS_CONSTRAINT_TYPE_FRICTION)
    LIMIT = int(PGS_CONSTRAINT_TYPE_JOINT_LIMIT)
    MIMIC = int(PGS_CONSTRAINT_TYPE_MIMIC)
    CONNECT = int(PGS_CONSTRAINT_TYPE_CONNECT)
    support_dofs = sorted({d for s in supports for d in s})
    L = []  # output lines
    # Storage of the factor: the packed lower triangle, or only the entries of its fill pattern (column by column).
    if pattern:
        slot = {}
        for j, col in enumerate(factor_pattern(key)):
            for i in col:
                slot[(i, j)] = len(slot)
    else:
        slot = {(i, j): _kp(i, j) for i in range(D) for j in range(i + 1)}
    NK = len(slot)

    def kp(i: int, j: int) -> int:
        """Storage index of entry (i, j) of the factor."""
        return slot[(i, j) if i >= j else (j, i)]

    def nz(i: int, j: int) -> bool:
        """Whether entry (i, j) of the factor can be nonzero."""
        return ((i, j) if i >= j else (j, i)) in slot

    def emit(s: str = "") -> None:
        L.append(s)

    def tri(x: str) -> None:
        """In-place forward and backward solves with the packed factor ``K`` (inverse diagonal ``id``)."""
        for i in range(D):
            terms = "".join(f" - K[{kp(i, k)}] * {x}[{k}]" for k in range(i) if nz(i, k))
            emit(f"    {x}[{i}] = ({x}[{i}]{terms}) / K[{kp(i, i)}];")
        for i in range(D - 1, -1, -1):
            terms = "".join(f" - K[{kp(k, i)}] * {x}[{k}]" for k in range(i + 1, D) if nz(k, i))
            emit(f"    {x}[{i}] = ({x}[{i}]{terms}) / K[{kp(i, i)}];")

    emit("#if defined(__CUDA_ARCH__)")
    emit(f"    const int sub = tid % {G};")
    emit(f"    int world = tid / {G};")
    emit("    const bool writer = sub == 0 && world < Ha.shape[0];")
    emit("    if (world >= Ha.shape[0]) world = Ha.shape[0] - 1;  // keep the group whole for its warp syncs")
    emit(f"    const unsigned gmask = {(1 << G) - 1 if G < 32 else 0xFFFFFFFF}u << ((threadIdx.x & 31) & ~{G - 1});")
    emit(f"    const size_t wrow = (size_t)world * {M_D};")
    emit(f"    const float* Hw = &Ha.data[(size_t)world * {D * NA}];")
    emit(f"    const int* dofi = &world_dof_indices.data[(size_t)world * {D}];")
    emit("    const int kbase = world_closure_start.data[world];")
    emit(f"    float* Jb = &Jw.data[(size_t)world * {KL * MAXR * KJ}];")
    emit(f"    float* Qp = &qrow.data[(size_t)world * {KL * MAXR}];")
    emit(f"    float* SWp = &swrow.data[(size_t)world * {KL * MAXR}];")
    emit(f"    float* dKp = &kdiag.data[(size_t)world * {D}];")
    emit(f"    float K[{NK}], g[{D}], dk[{D}], id[{D}];")
    emit(f"    for (int i = 0; i < {D}; i++) g[i] = 0.0f;")
    # 1. Rows: weights, bias, r0 = J v_hat + b; rows scaled by sqrt(w) in place; g0 = -J^T sqrt(w) q.
    emit("    // 1. Rows: weights, bias and r0; rows scaled by sqrt(w) in place; g0 = -sum_r J_r sqrt(w_r) q_r.")
    for d in support_dofs:
        emit(f"    const int gd{d} = dofi[{d}];")
        emit(f"    const float vh{d} = gd{d} >= 0 ? v_out.data[gd{d}] : 0.0f;")
        emit(f"    const float q0{d} = (bias_mode == 1 && gd{d} >= 0) ? qd0.data[gd{d}] : 0.0f;")
        emit(f"    const float hd{d} = Hw[{d * NA}];")
    for kl in range(KL):
        sup = supports[kl]
        emit(f"    const int slot{kl} = connect_slot.data[kbase + {kl}];")
        emit(
            f"    const bool valid{kl} = slot{kl} >= 0 && geom_closure.data[(size_t)(kbase + {kl}) * {CF} + 7] != 0.0f;"
        )
        for r in range(MAXR):
            base = (kl * MAXR + r) * KJ
            names = ", ".join(f"J{kl}_{r}_{a}" for a in range(len(sup)))
            emit(f"    float Q{kl}_{r}, S{kl}_{r}{', ' + names if names else ''};")
            emit("    {")
            for a in range(len(sup)):
                emit(f"        const float j{a} = Jb[{base + a}];")
            jv = " + ".join(f"j{a} * vh{d}" for a, d in enumerate(sup)) or "0.0f"
            js = " + ".join(f"(hd{d} > 0.0f ? j{a} * j{a} / hd{d} : 0.0f)" for a, d in enumerate(sup)) or "0.0f"
            j0 = " + ".join(f"j{a} * q0{d}" for a, d in enumerate(sup)) or "0.0f"
            emit(f"        const float jv = {jv};")
            emit(f"        const float js = {js};")
            emit(f"        const float jz = {j0};")
            emit("        float sw = 0.0f, q = 0.0f;")
            if r < rows_local[kl]:
                emit(f"        if (valid{kl}) {{")
                if VPASS:
                    # The position solve's sqrt(w); the rows j are already scaled by it.
                    emit(f"            sw = SWp[{kl * MAXR + r}];")
                    emit(f"            q = jv + sw * rhs.data[wrow + slot{kl} + {r}];")
                    emit("        }")
                else:
                    emit(f"            float b = rhs.data[wrow + slot{kl} + {r}];")
                    emit("            float e = eps;")
                    emit("            if (bias_mode == 1) {")
                    emit("                const float f = 1.0f + h_dt * spring_b + h_dt * h_dt * spring_k;")
                    emit(
                        f"                b = -target_velocity.data[wrow + slot{kl} + {r}] + (h_dt * spring_k * phi.data[wrow + slot{kl} + {r}] - jz) / f;"
                    )
                    emit("                e = eps / f;")
                    emit("            }")
                    emit("            const float w = js > 0.0f ? 1.0f / (e * js) : 0.0f;")
                    emit("            sw = sqrtf(w);")
                    emit("            q = sw * (jv + b);")
                    emit("        }")
            for a, d in enumerate(sup):
                emit(f"        J{kl}_{r}_{a} = j{a}{'' if VPASS else ' * sw'};")
                emit(f"        g[{iperm[d]}] -= J{kl}_{r}_{a} * q;")
            emit(f"        Q{kl}_{r} = q; S{kl}_{r} = sw;")
            emit("    }")
    # Every thread of the group has read the rows and v_hat; only now may the writer overwrite them.
    emit("    __syncwarp(gmask);")
    emit("    if (writer) {")
    for kl in range(KL):
        for r in range(MAXR):
            base = (kl * MAXR + r) * KJ
            for a in range(len(supports[kl])):
                emit(f"        Jb[{base + a}] = J{kl}_{r}_{a};")
            emit(f"        Qp[{kl * MAXR + r}] = Q{kl}_{r}; SWp[{kl * MAXR + r}] = S{kl}_{r};")
    emit("    }")
    emit("    const int nsolve = iterations > 0 ? iterations : 1;")
    # 2./3. Assembly of P K P^T (dense, packed) and its Cholesky factor, with the pivot floor and shift.
    h_entries = []  # (packed index, Ha offset, new row i, new col j)
    for d in range(D):
        for s, a in enumerate(paths[d]):
            i, j = iperm[d], iperm[a]
            h_entries.append((kp(i, j), d * NA + s, i, j))
    h_set = {e[0] for e in h_entries}
    emit("    // 2. P K P^T = P (H + sum_r (sqrt(w_r) J_r)^T (sqrt(w_r) J_r)) P^T, pattern only; 3. its factor.")
    emit("    bool shifted = false;")
    emit("    #pragma unroll 1")
    emit("    for (int pass = 0; pass < 2; pass++) {")
    for p in range(NK):
        if p not in h_set:
            emit(f"        K[{p}] = 0.0f;")
    for p, off, _, _ in h_entries:
        emit(f"        K[{p}] = Hw[{off}];")
    # Each closure's rows are summed first and added to K once, as the block solve does. Adding them one by one
    # rounds every row's product at the size of the running entry of K: on ill-conditioned K (folded scissors of 23
    # to 31 DOFs) that made the velocity change about 1.4x less accurate than the block solve's on average.
    for kl in range(KL):
        sup = supports[kl]
        if rows_local[kl] == 0:
            continue
        for a, da in enumerate(sup):
            for b in range(a + 1):
                terms = " + ".join(f"J{kl}_{r}_{a} * J{kl}_{r}_{b}" for r in range(rows_local[kl]))
                emit(f"        K[{kp(iperm[da], iperm[sup[b]])}] += ({terms});")
    emit("        if (pass == 0) {")
    for i in range(D):
        emit(f"            dk[{i}] = K[{kp(i, i)}]; if (writer) dKp[{i}] = dk[{i}];")
    emit("        } else {")
    for i in range(D):
        emit(f"            K[{kp(i, i)}] += pivot_shift * dk[{i}];")
    emit("        }")
    emit("        bool fail = false;")
    for j in range(D):
        sq = "".join(f" - K[{kp(j, k)}] * K[{kp(j, k)}]" for k in range(j) if nz(j, k))
        emit("        {")
        emit(f"            float piv = K[{kp(j, j)}]{sq};")
        emit(f"            const float kj = dk[{j}];")
        emit("            if (!(piv > pivot_floor * kj)) {")
        emit("                if (pass) { if (writer) atomicAdd(&status.data[2], 1); } else fail = true;")
        emit("                piv = kj > 0.0f ? kj : 1.0f;")
        emit("            }")
        emit("            const float dg = sqrtf(piv);")
        emit(f"            K[{kp(j, j)}] = dg; id[{j}] = 1.0f / dg;")
        for i in range(j + 1, D):
            if not nz(i, j):
                continue
            terms = "".join(f" - K[{kp(i, k)}] * K[{kp(j, k)}]" for k in range(j) if nz(i, k) and nz(j, k))
            emit(f"            K[{kp(i, j)}] = (K[{kp(i, j)}]{terms}) * id[{j}];")
        emit("        }")
    emit("        if (pass == 1) { shifted = true; break; }")
    emit("        if (!fail) break;")
    emit("        if (writer) atomicAdd(&status.data[0], 1);")
    emit("    }")
    # 4. Solves and refinements.
    emit("    // 4. Solves: the first gives the regularized solution, each further one is a primal refinement.")
    emit(f"    float x[{D}], sm[{D}];")
    for i in range(D):
        emit(f"    x[{i}] = g[{i}]; sm[{i}] = 0.0f;")
    emit("    #pragma unroll 1")
    emit("    for (int it = 0; it < nsolve; it++) {")
    emit("        if (it > 0) {")
    emit(f"            float tv[{D}];")
    for i in range(D):
        emit(f"            tv[{i}] = shifted ? g[{i}] + pivot_shift * dk[{i}] * x[{i}] : g[{i}];")
    for _, off, i, j in h_entries:
        emit("            {")
        emit(f"                const float h = Hw[{off}];")
        emit(f"                tv[{i}] += h * x[{j}];")
        if i != j:
            emit(f"                tv[{j}] += h * x[{i}];")
        emit("            }")
    for i in range(D):
        emit(f"            x[{i}] = tv[{i}];")
    emit("        }")
    tri("x")
    for i in range(D):
        emit(f"        sm[{i}] += x[{i}];")
    emit("    }")
    # 5. Velocity and impulses.
    emit("    // 5. Velocity and impulses lam = -W (k r0 + J sum_k d_k).")
    for i in range(D):
        emit(f"    {{ const int gd = dofi[{perm[i]}]; if (writer && gd >= 0) v_out.data[gd] += x[{i}]; }}")
    for kl in range(KL):
        sup = supports[kl]
        emit(f"    if (writer && valid{kl}) {{")
        for r in range(rows_local[kl]):
            dot = " + ".join(f"J{kl}_{r}_{a} * sm[{iperm[d]}]" for a, d in enumerate(sup)) or "0.0f"
            lam = f"impulses.data[wrow + slot{kl} + {r}]"
            emit(f"        {lam} = {lam + ' ' if VPASS else ''}-S{kl}_{r} * ((float)nsolve * Q{kl}_{r} + ({dot}));")
        emit("    }")

    def emit_refine() -> None:
        """Proximal refinements of the response ``y`` (``refine`` of them) and the sum ``zs`` of its iterates.

        ``(K + S) y_k = (H + S) y_(k-1)``, as the closure solve refines its own rows: their fixed point has
        ``J_c y = 0``, the response with the closures held exactly, where ``y_0`` alone lets a closure give like a
        spring of compliance ~eps. ``H y_n = J_r^T - J_c^T W J_c sum_k y_k``, so the closure rows' share of a unit push
        on the row is ``-W J_c sum_k y_k`` (``Zg`` holds ``sum_k y_k``).
        """
        if refine <= 0:
            return
        emit(f"        float zs[{D}];")
        for i in range(D):
            emit(f"        zs[{i}] = y[{i}];")
        emit("        #pragma unroll 1")
        emit(f"        for (int rit = 0; rit < {refine}; rit++) {{")
        emit(f"            float tv[{D}];")
        for i in range(D):
            emit(f"            tv[{i}] = shifted ? pivot_shift * dk[{i}] * y[{i}] : 0.0f;")
        for _, off, i, j in h_entries:
            emit("            {")
            emit(f"                const float h = Hw[{off}];")
            emit(f"                tv[{i}] += h * y[{j}];")
            if i != j:
                emit(f"                tv[{j}] += h * y[{i}];")
            emit("            }")
        for i in range(D):
            emit(f"            y[{i}] = tv[{i}];")
        tri("y")
        for i in range(D):
            emit(f"            zs[{i}] += y[{i}];")
        emit("        }")

    # Contact responses Y_r = K^-1 J_r^T, diag_r += J_r Y_r (compact layout).
    if CMODE == 1:
        emit("    // Contact responses through the closure factor: Y_r = K^-1 J_r^T, diag_r += J_r Y_r.")
        emit(f"    const int ccnt = min(constraint_count.data[world], {M_D});")
        emit("    const int cb = cbase.data[world];")
        emit("    int nc = ccnt - cb;")
        emit(f"    if (nc > {C}) nc = {C};")
        emit(f"    const float* Jc = &Jg.data[(size_t)world * {C * KS}];")
        emit(f"    float* Yc = &Yg.data[(size_t)world * {C * D}];")
        emit(f"    const int* Hc = &chead.data[(size_t)world * {C}];")
        emit("    #pragma unroll 1")
        emit(f"    for (int r = (world == tid / {G} ? sub : nc); r < nc; r += {G}) {{")
        emit("        const int t = row_type.data[wrow + cb + r];")
        emit(
            f"        if (t != {CONTACT} && t != {FRICTION} && t != {LIMIT} && t != {MIMIC}) "
            "{ atomicAdd(&status.data[6], 1); continue; }"
        )
        emit(f"        const float* Jr = Jc + (size_t)r * {KS};")
        emit("        const int hd = Hc[r];")
        emit(f"        float y[{D}], jd[{D}];")
        emit(f"        for (int i = 0; i < {D}; i++) jd[i] = 0.0f;")
        for side in range(SIDES):
            emit(f"        switch (((hd >> {16 * side}) & 0xFFFF) - 1) {{")
            for h in range(D):
                emit(f"        case {h}:")
                for s, a in enumerate(paths[h]):
                    emit(f"            jd[{iperm[a]}] += Jr[{side * KZ + s}];")
                emit("            break;")
            emit("        default: break;")
            emit("        }")
        for i in range(D):
            emit(f"        y[{i}] = jd[{i}];")
        tri("y")
        emit_refine()
        for d in range(D):
            emit(f"        Yc[(size_t)r * {D} + {d}] = y[{iperm[d]}];")
        dot = " + ".join(f"jd[{i}] * y[{i}]" for i in range(D))
        emit(f"        cdiag.data[wrow + cb + r] += {dot};")
        if refine > 0:
            emit(f"        float* Zc = &Zg.data[(size_t)world * {C * D}];")
            for d in range(D):
                emit(f"        Zc[(size_t)r * {D} + {d}] = zs[{iperm[d]}];")
        emit("    }")
    if CMODE == 2:
        ZROWS, ZOFF = (WROWS, M_D - WROWS) if WROWS else (M_D, 0)
        emit(
            "    // Mechanism responses of the regular rows through the closure factor: Y_r = K^-1 J_r^T, diag += J_r Y_r."
        )
        for kl in range(KL):
            for r in range(rows_local[kl]):
                emit(f"    if (writer && slot{kl} >= 0) cdiag.data[wrow + slot{kl} + {r}] = 0.0f;")
        emit(f"    const int ccnt = min(constraint_count.data[world], {M_D});")
        emit(f"    const size_t jbase = (size_t)world * {(WROWS or M_D) * DW} + (size_t)cbase.data[world];")
        factored = f"t == {CONNECT}" + (f" || t == {MIMIC}" if MFAC else "")
        emit("    #pragma unroll 1")
        emit(f"    for (int r = (world == tid / {G} ? sub : ccnt); r < ccnt; r += {G}) {{")
        emit("        const int t = row_type.data[wrow + r];")
        emit(f"        if ({factored}) continue;")
        emit(f"        const float* Jr = &Jg.data[jbase + (size_t)r * {DW}];")
        emit(f"        float y[{D}], jd[{D}];")
        emit("        bool nonzero = false;")
        for d in range(D):
            emit(f"        jd[{iperm[d]}] = Jr[{d}]; nonzero |= jd[{iperm[d]}] != 0.0f;")
        if refine > 0:
            # The iterate sums, [world, row - ZOFF, DOF] (the row offset's unstored leading rows are factored).
            emit(f"        float* Zr = &Zg.data[((size_t)world * {ZROWS} + (r - {ZOFF})) * {D}];")
            emit("        if (!nonzero) {")
            for d in range(D):
                emit(f"            Zr[{d}] = 0.0f;")
            emit("            continue;  // no mechanism side: its zero response stays")
            emit("        }")
        else:
            emit("        if (!nonzero) continue;  // no mechanism side: its zero response stays")
        for i in range(D):
            emit(f"        y[{i}] = jd[{i}];")
        tri("y")
        emit_refine()
        emit(f"        float* Yr = &Yg.data[jbase + (size_t)r * {DW}];")
        for d in range(D):
            emit(f"        Yr[{d}] = y[{iperm[d]}];")
        dot = " + ".join(f"jd[{i}] * y[{i}]" for i in range(D))
        emit(f"        cdiag.data[wrow + r] += {dot};")
        if refine > 0:
            for d in range(D):
                emit(f"        Zr[{d}] = zs[{iperm[d]}];")
        emit("    }")
    emit("#endif")
    snippet = "\n".join(L) + "\n"

    @wp.func_native(snippet)
    def dd_solve_native(
        tid: int,
        world_closure_start: wp.array[int],
        connect_slot: wp.array[int],
        geom_closure: wp.array2d[float],
        world_dof_indices: wp.array2d[int],
        Ha: wp.array3d[float],
        rhs: wp.array2d[float],
        phi: wp.array2d[float],
        target_velocity: wp.array2d[float],
        qd0: wp.array[float],
        eps: float,
        pivot_floor: float,
        pivot_shift: float,
        bias_mode: int,
        h_dt: float,
        spring_k: float,
        spring_b: float,
        iterations: int,
        Jw: wp.array2d[float],
        qrow: wp.array2d[float],
        swrow: wp.array2d[float],
        kdiag: wp.array2d[float],
        status: wp.array[int],
        constraint_count: wp.array[int],
        row_type: wp.array2d[int],
        Jg: wp.array3d[float],
        Yg: wp.array3d[float],
        cbase: wp.array[int],
        chead: wp.array2d[int],
        cdiag: wp.array2d[float],
        Zg: wp.array3d[float],
        v_out: wp.array[float],
        impulses: wp.array2d[float],
    ): ...

    def dd_solve(
        world_closure_start: wp.array[int],
        connect_slot: wp.array[int],
        geom_closure: wp.array2d[float],
        world_dof_indices: wp.array2d[int],
        Ha: wp.array3d[float],
        rhs: wp.array2d[float],
        phi: wp.array2d[float],
        target_velocity: wp.array2d[float],
        qd0: wp.array[float],
        eps: float,
        pivot_floor: float,
        pivot_shift: float,
        bias_mode: int,
        h_dt: float,
        spring_k: float,
        spring_b: float,
        iterations: int,
        Jw: wp.array2d[float],
        qrow: wp.array2d[float],
        swrow: wp.array2d[float],
        kdiag: wp.array2d[float],
        status: wp.array[int],
        constraint_count: wp.array[int],
        row_type: wp.array2d[int],
        Jg: wp.array3d[float],
        Yg: wp.array3d[float],
        cbase: wp.array[int],
        chead: wp.array2d[int],
        cdiag: wp.array2d[float],
        Zg: wp.array3d[float],
        v_out: wp.array[float],
        impulses: wp.array2d[float],
    ):
        tid = wp.tid()
        dd_solve_native(
            tid,
            world_closure_start,
            connect_slot,
            geom_closure,
            world_dof_indices,
            Ha,
            rhs,
            phi,
            target_velocity,
            qd0,
            eps,
            pivot_floor,
            pivot_shift,
            bias_mode,
            h_dt,
            spring_k,
            spring_b,
            iterations,
            Jw,
            qrow,
            swrow,
            kdiag,
            status,
            constraint_count,
            row_type,
            Jg,
            Yg,
            cbase,
            chead,
            cdiag,
            Zg,
            v_out,
            impulses,
        )

    digest = abs(hash(key)) % (1 << 40)
    tag = ("" if pattern else "_full") + (f"_r{refine}" if refine else "")
    name = f"closure_dd_solve_{D}_{KL}_{MAXR}_c{CMODE}_g{G}{tag}_{digest:x}"
    if CMODE == 2:
        name += f"_dw{DW}{'_mf' if MFAC else ''}{f'_wr{WROWS}' if WROWS else ''}"
    if VPASS:
        name += "_vp"
    dd_solve.__name__ = name
    dd_solve.__qualname__ = name
    return wp.kernel(enable_backward=False, module="unique", module_options=WARP_DETERMINISM_OFF)(dd_solve)


def launch_solve(
    solver,
    rhs: wp.array,
    iterations: int,
    dt: float,
    spring_k: float,
    spring_b: float,
    qd0,
    velocity_pass: bool = False,
    v_out: wp.array | None = None,
    impulses: wp.array | None = None,
) -> None:
    """Rows, assembly, factor, solves, velocity, impulses and contact responses: ``buf.dense_lanes`` threads per world.

    ``velocity_pass``: the closure solve of the velocity-only iterations (``VPASS`` of :func:`get_dd_solve_kernel`),
    no responses. ``v_out`` and ``impulses`` default to the solver's.
    """
    from .closure_direct_sparse import CLOSURE_FLOATS  # noqa: PLC0415

    buf = solver._closure_direct_sparse
    if buf.dense_key is None:
        buf.dense_key = plan_key(buf)
    sweep = buf.cmode == 2 and not velocity_pass
    if velocity_pass:
        key = (*buf.dense_key[:10], 0, *buf.dense_key[11:])
        kernel = get_dd_solve_kernel(key, CLOSURE_FLOATS, buf.dense_lanes, buf.dense_pattern, VPASS=True)
    elif sweep:
        kernel = get_dd_solve_kernel(
            buf.dense_key,
            CLOSURE_FLOATS,
            buf.dense_lanes,
            buf.dense_pattern,
            buf.refine,
            buf.DW,
            bool(buf.mimic_factor),
            (buf.M_D - buf.row_offset) if buf.row_offset else 0,
        )
    else:
        kernel = get_dd_solve_kernel(buf.dense_key, CLOSURE_FLOATS, buf.dense_lanes, buf.dense_pattern, buf.refine)
    wp.launch(
        kernel,
        dim=buf.W * buf.dense_lanes,
        inputs=[
            *buf.closure_tables(solver),
            buf.dofi,
            buf.Ha,
            rhs,
            solver._phi,
            solver._target_velocity,
            qd0,
            float(solver._closure_direct_eps),
            float(solver._closure_direct_pivot_floor),
            float(solver._closure_direct_pivot_shift),
            int(solver._closure_direct_bias == "implicit"),
            float(dt),
            float(spring_k),
            float(spring_b),
            int(iterations),
            buf.Jw,
            buf.qrow,
            buf.swrow,
            buf.kdiag,
            buf.status,
            solver._constraint_count,
            solver._row_type,
            solver._J_world if sweep else buf.cJ,
            solver._Y_world if sweep else buf.cY,
            buf.art_off if sweep else buf.cbase,
            buf.chead,
            solver._diag,
            buf.cZ,
        ],
        outputs=[solver._v_out if v_out is None else v_out, solver._impulses if impulses is None else impulses],
        block_dim=buf.dense_threads,
        device=solver.model.device,
    )
