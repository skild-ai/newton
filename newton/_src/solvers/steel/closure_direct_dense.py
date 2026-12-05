# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Dense per-thread variant of the sparse direct closure solve, for small mechanisms.

``closure_direct_sparse.py`` runs one thread block per world and factors ``P K P^T`` with a supernodal Cholesky kept
in shared memory. For a mechanism of a few DOFs (a landing four-bar: 9 DOFs, 3 closure rows) that block is mostly
idle: its levels are a single narrow supernode each, its barriers dominate, and one block per world caps the worlds
resident per SM. This module solves the same system with a few threads per world (``closure_dd_lanes``, default
:data:`DENSE_LANES`), each holding ``K`` in registers as a packed dense lower triangle, and every loop over DOFs,
supports and ancestors is unrolled at code generation from the group's static plan (closure supports, ancestor
layout, elimination order), so no index is computed at run time.

The kernel writes exactly what the sparse solve writes, so the rest of the step is unchanged: the closure rows scaled
by ``sqrt(w)`` in place (``Jw``), ``qrow``, ``swrow``, ``kdiag``, the velocity, the closure impulses, the status
counters (pivot-shift refactors, pivots still at the floor, rows of other types in the contact range) and, with
``closure_direct_contacts="elim"``, each contact row's response ``cY`` and diagonal term. The factor uses the same
elimination order (``plan.perm``) and the same pivot floor and shift, so the two paths differ only by float32
summation order.

Selected by :class:`~newton._src.solvers.steel.closure_direct_sparse.DirectSparseBuffers` when the articulation has
at most ``closure_direct_dense_max_dofs`` DOFs (default :data:`DENSE_MAX_DOFS`); 0 keeps the sparse block solve.
"""

from __future__ import annotations

from functools import cache

import warp as wp

from .friction_patches import WARP_DETERMINISM_OFF
from .kernels import PGS_CONSTRAINT_TYPE_CONTACT, PGS_CONSTRAINT_TYPE_FRICTION

wp.set_module_options({"enable_backward": False, **WARP_DETERMINISM_OFF})

DENSE_MAX_DOFS = 24
"""Default largest articulation [DOFs] solved by the dense kernel.

Up to 23 DOFs the dense kernel steps as fast as the block solve or faster at every world count measured (1 to 65,536
worlds, RTX PRO 6000 Blackwell). Past that it depends on the mechanism: on folded scissor linkages of 25 to 31 DOFs
without contacts it is 3% to 20% slower at 1 and 1,024 worlds and faster only from 8,192, while on closure ladders
with ground contacts it is 1.4x to 2.1x faster at every count up to 30 DOFs. Its fully unrolled source also grows as
``D^3``: compiling it takes about 7 s at 23 DOFs, 11 s at 25 and 33 s at 31. Raising the limit to 32 is safe; it
trades compile time and small-world speed for large-world speed.
"""

DENSE_THREADS = 64
"""Default threads per block of the dense kernel."""

DENSE_LANES = 4
"""Default threads per world of the dense kernel: each factors the world's ``K`` and they split its contact rows."""


def dense_supported(buf, max_dofs: int) -> bool:
    """Whether the dense kernel covers ``buf``'s articulation: at most ``max_dofs`` DOFs and no per-world timing."""
    return 0 < buf.D <= max_dofs and not buf.timing_enabled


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


@cache
def get_dd_solve_kernel(key: tuple, CF: int, G: int = 1) -> wp.Kernel:
    """Dense solve kernel for the group described by ``key`` (see :func:`plan_key`), ``G`` threads per world.

    The ``G`` threads of a world (consecutive lanes of one warp) all build and factor ``K`` (identical arithmetic,
    so identical factors) and split its contact rows; the first of them writes everything else.
    """
    D, NA, KL, KJ, MAXR, M_D, rows_local, supports, paths, perm, CMODE, C, KS, KZ, SIDES = key
    iperm = [0] * D
    for i, d in enumerate(perm):
        iperm[d] = i
    NK = D * (D + 1) // 2
    CONTACT = int(PGS_CONSTRAINT_TYPE_CONTACT)
    FRICTION = int(PGS_CONSTRAINT_TYPE_FRICTION)
    support_dofs = sorted({d for s in supports for d in s})
    L = []  # output lines

    def emit(s: str = "") -> None:
        L.append(s)

    def tri(x: str) -> None:
        """In-place forward and backward solves with the packed factor ``K`` (inverse diagonal ``id``)."""
        for i in range(D):
            terms = "".join(f" - K[{_kp(i, k)}] * {x}[{k}]" for k in range(i))
            emit(f"    {x}[{i}] = ({x}[{i}]{terms}) / K[{_kp(i, i)}];")
        for i in range(D - 1, -1, -1):
            terms = "".join(f" - K[{_kp(k, i)}] * {x}[{k}]" for k in range(i + 1, D))
            emit(f"    {x}[{i}] = ({x}[{i}]{terms}) / K[{_kp(i, i)}];")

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
                emit(f"        J{kl}_{r}_{a} = j{a} * sw;")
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
            h_entries.append((_kp(i, j), d * NA + s, i, j))
    h_set = {e[0] for e in h_entries}
    emit("    // 2. P K P^T = P (H + sum_r (sqrt(w_r) J_r)^T (sqrt(w_r) J_r)) P^T, packed; 3. its Cholesky factor.")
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
                emit(f"        K[{_kp(iperm[da], iperm[sup[b]])}] += ({terms});")
    emit("        if (pass == 0) {")
    for i in range(D):
        emit(f"            dk[{i}] = K[{_kp(i, i)}]; if (writer) dKp[{i}] = dk[{i}];")
    emit("        } else {")
    for i in range(D):
        emit(f"            K[{_kp(i, i)}] += pivot_shift * dk[{i}];")
    emit("        }")
    emit("        bool fail = false;")
    for j in range(D):
        sq = "".join(f" - K[{_kp(j, k)}] * K[{_kp(j, k)}]" for k in range(j))
        emit("        {")
        emit(f"            float piv = K[{_kp(j, j)}]{sq};")
        emit(f"            const float kj = dk[{j}];")
        emit("            if (!(piv > pivot_floor * kj)) {")
        emit("                if (pass) { if (writer) atomicAdd(&status.data[2], 1); } else fail = true;")
        emit("                piv = kj > 0.0f ? kj : 1.0f;")
        emit("            }")
        emit("            const float dg = sqrtf(piv);")
        emit(f"            K[{_kp(j, j)}] = dg; id[{j}] = 1.0f / dg;")
        for i in range(j + 1, D):
            terms = "".join(f" - K[{_kp(i, k)}] * K[{_kp(j, k)}]" for k in range(j))
            emit(f"            K[{_kp(i, j)}] = (K[{_kp(i, j)}]{terms}) * id[{j}];")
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
            emit(f"        impulses.data[wrow + slot{kl} + {r}] = -S{kl}_{r} * ((float)nsolve * Q{kl}_{r} + ({dot}));")
        emit("    }")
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
        emit(f"        if (t != {CONTACT} && t != {FRICTION}) {{ atomicAdd(&status.data[6], 1); continue; }}")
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
        for d in range(D):
            emit(f"        Yc[(size_t)r * {D} + {d}] = y[{iperm[d]}];")
        dot = " + ".join(f"jd[{i}] * y[{i}]" for i in range(D))
        emit(f"        cdiag.data[wrow + cb + r] += {dot};")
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
            v_out,
            impulses,
        )

    digest = abs(hash(key)) % (1 << 40)
    name = f"closure_dd_solve_{D}_{KL}_{MAXR}_c{CMODE}_g{G}_{digest:x}"
    dd_solve.__name__ = name
    dd_solve.__qualname__ = name
    return wp.kernel(enable_backward=False, module="unique", module_options=WARP_DETERMINISM_OFF)(dd_solve)


def launch_solve(solver, rhs: wp.array, iterations: int, dt: float, spring_k: float, spring_b: float, qd0) -> None:
    """Rows, assembly, factor, solves, velocity, impulses and contact responses: ``buf.dense_lanes`` threads per world."""
    from .closure_direct_sparse import CLOSURE_FLOATS  # noqa: PLC0415

    buf = solver._closure_direct_sparse
    if buf.dense_key is None:
        buf.dense_key = plan_key(buf)
    kernel = get_dd_solve_kernel(buf.dense_key, CLOSURE_FLOATS, buf.dense_lanes)
    wp.launch(
        kernel,
        dim=buf.W * buf.dense_lanes,
        inputs=[
            buf.world_closure_start,
            solver._connect_slot,
            buf.geom_closure,
            solver._world_dof_indices,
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
            buf.cJ,
            buf.cY,
            buf.cbase,
            buf.chead,
            solver._diag,
        ],
        outputs=[solver._v_out, solver._impulses],
        block_dim=buf.dense_threads,
        device=solver.model.device,
    )
