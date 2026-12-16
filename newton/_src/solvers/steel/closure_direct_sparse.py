# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Sparse batched direct closure solve (experimental, kernel override ``closure_direct_factor="sparse"``).

Replaces the serial sweep over the loop-closure rows by one regularized direct solve per substep:
``K dv = -J^T W r0`` with ``K = H + J^T W J``, solved once plus ``iterations - 1`` primal refinements. ``W``
weights each row by ``1 / (eps * sum_d J_d^2 / H_dd)``, a diagonal estimate of the row's inverse effective mass
scaled by ``closure_direct_eps``, and ``r0`` is the rows' velocity error plus bias.
Everything the solve touches is sparse and its pattern is fixed by the joint tree and the closures, so the pattern is
analysed once on the host (``closure_direct_symbolic.SparseCholeskyPlan``: minimum-degree order, supernodes, levels)
and each world runs one thread block that keeps its whole factor in shared memory:

- ``geometry`` / ``rows``: the loop-closure rows are built straight on their static support (the DOFs between the
  two bodies, at most a few dozen), one warp per closure; no dense ``J`` exists. Gaps and lever arms of closures
  inside one articulation come from root-relative body positions.
- ``mass``: ``H`` in the ancestor layout ``Ha[d, s]`` (CRBA plus armature and implicit drive terms), only on mass
  updates.
- ``solve``: one block per world. (1) Row weights, bias and ``r0`` per closure row; the rows are scaled by
  ``sqrt(w)`` in place. (2) ``P K P^T`` gathered straight into the packed storage of ``L`` and ``g0``. (3) A
  left-looking supernodal Cholesky level by level of the supernodal elimination tree (a warp per supernode; the
  whole block on single-supernode levels, such as the dense root separator). A world whose factor meets a pivot at
  or below ``closure_direct_pivot_floor * K_jj`` (a nearly singular ``K`` that float32 cannot factor, such as a
  scissor linkage at its flat pose) is factored once more with ``closure_direct_pivot_shift * diag(K)`` added. The
  weights put about ``H_jj / eps`` on ``K``'s diagonal, so a sound factor's pivots along the mechanism's free motion
  are ``O(eps)`` of ``K_jj``; the default floor is ``1e-4 * min(1, eps / 1e-3)``.
  (4) Forward/backward solves and refinements. (5) ``v`` and the impulses.

With ``closure_direct_contacts="elim"`` the same block then forms each contact row's response ``Y = K^-1 J^T``
through the factor (``closure_direct_compact.py`` builds and sweeps those rows), refined
``closure_direct_contact_refinements`` times as the closure solve refines its own rows, ``(K + S) y_k = (H + S)
y_(k-1)``, so the sweep sees the closures held rather than as springs of compliance ~``eps``.

Valid with one articulation per world (identical articulations) and loop-closure (connect) rows as the only
articulation rows besides contacts. Deterministic (no atomics on the data path).
"""

from __future__ import annotations

from functools import cache

import numpy as np
import warp as wp

from .closure_direct_symbolic import SparseCholeskyPlan
from .friction_patches import WARP_DETERMINISM_OFF
from .kernels import (
    CONNECT_BASIS_WORLD,
    CONNECT_MAX_ROWS,
    CONNECT_PHI_MAX,
    CONNECT_ROW_REL_TOL,
    PGS_CONSTRAINT_TYPE_CONNECT,
    PGS_CONSTRAINT_TYPE_CONTACT,
    PGS_CONSTRAINT_TYPE_FRICTION,
    PGS_CONSTRAINT_TYPE_JOINT_LIMIT,
    PGS_CONSTRAINT_TYPE_MIMIC,
    SYM3_EIG_SWEEPS,
    _closure_anchor_parts,
    _connect_hinge_frame,
    _connect_rotation_rows,
    _connect_weld_rotation,
    _walk_has_free_dof,
    jcalc_integrate,
)

# Steel orders its own data paths; Warp's deterministic lowering would only add cost (see kernels.py).
wp.set_module_options({"enable_backward": False, **WARP_DETERMINISM_OFF})

SOLVE_THREADS = 512
WHOLE_W = 16  # a level that is a single supernode at least this wide runs with the whole block
ROWS_WPB = 4  # warps per block of the row builder


def rows_lanes(KJ: int) -> int:
    """Lanes per closure of the row builder: the next power of two of the support size ``KJ``, a whole warp above 16.

    A warp packs ``32 // rows_lanes(KJ)`` closures; their shuffle reductions stay within each closure's lanes.
    """
    if KJ > 16:
        return 32
    w = 1
    while w < KJ:
        w *= 2
    return w


GEOM_FLOATS = 8  # per closure row: e (3), phi, target, angular, unused (2)
CLOSURE_FLOATS = 8  # per closure: rel_a (3), rel_b (3), prescribed, valid
# Static shared memory Warp reserves in every kernel; the solve's dynamic shared memory gets the rest of the device's
# opt-in per-block limit.
WARP_STATIC_SMEM = 2 * 1024
# Dynamic shared memory per block on a device that does not report its limit: the opt-in limit of sm_86/sm_89/sm_120
# (99 KiB) less ``WARP_STATIC_SMEM``.
SMEM_LIMIT = 97 * 1024


def smem_limit(device) -> int:
    """Dynamic shared memory [bytes] one solve block may use on ``device``.

    The device's opt-in per-block limit (99 KiB on sm_86/sm_89/sm_120, 163 KiB on sm_80, 227 KiB on sm_90) less the
    static shared memory Warp reserves; ``SMEM_LIMIT`` when the device reports no limit.
    """
    available = int(getattr(device, "max_shared_memory_per_block", 0))
    return available - WARP_STATIC_SMEM if available > 0 else SMEM_LIMIT


def default_solve_threads(n_dofs: int) -> int:
    """Threads of the per-world solve block: the DOF count rounded up to a power of two, 32 to ``SOLVE_THREADS``.

    A small tree has too little parallel work per level for a wide block, whose barriers then dominate; one
    block per world also caps the worlds resident per SM, so a narrow block raises throughput at scale.
    """
    threads = 32
    while threads < n_dofs and threads < SOLVE_THREADS:
        threads *= 2
    return threads


def _set_dynamic_smem(kernel: wp.Kernel, nbytes: int) -> wp.Kernel:
    """Make Warp reserve ``nbytes`` of dynamic shared memory for a native-snippet kernel."""
    kernel.adj.get_total_required_shared = lambda: int(nbytes)
    return kernel


# ---------------------------------------------------------------------------------------------------------------
# Host-side structure
# ---------------------------------------------------------------------------------------------------------------


class DirectSparseBuffers:
    """Static plan tables of the group's articulation and the per-world buffers of the sparse direct solve."""

    def closure_tables(self, solver):
        """(start, slot, geometry) arrays of the factored rows: per-world tables when mimic rows are factored."""
        if self.mimic_factor:
            return self.f_start, self.f_slot, self.f_geom
        return self.world_closure_start, solver._connect_slot, self.geom_closure

    def __init__(self, solver):
        model = solver.model
        device = model.device
        # closure_direct_contacts="sweep": the regular dense rows of the world (any articulations and free bodies)
        # are swept by Steel's regular sweep; only the mechanism group's responses come from this factor.
        self.sweep = solver._closure_ds_contacts == "sweep"
        if not solver._jy_world_aliased and not self.sweep:
            raise NotImplementedError("closure_direct_factor='sparse' needs one articulation per world")
        # Mimic rows: "sweep" builds them as compact rows swept with the contacts (responses through the
        # closure factor); "factor" adds each as a one-row closure of the static pattern, factored with the loops.
        self.mimic_mode = str(solver._kernel_overrides.get("closure_direct_mimic", "sweep"))
        if self.mimic_mode not in ("sweep", "factor"):
            raise ValueError("closure_direct_mimic must be one of ['factor', 'sweep']")
        self.n_mimic = int(solver._mimic_count)
        if self.n_mimic and self.mimic_mode == "sweep" and solver._closure_ds_contacts not in ("elim", "sweep"):
            raise NotImplementedError(
                "closure_direct_factor='sparse' sweeps mimic rows only with closure_direct_contacts='elim' "
                "(or closure_direct_mimic='factor')"
            )
        size = solver._ds_sweep_size if self.sweep else solver._size_groups[0]
        W = solver._world_count
        M_D = solver._articulation_constraint_max
        D = size
        self.size, self.W, self.M_D, self.D = size, W, M_D, D
        art_start = model.articulation_start.numpy()
        joint_end = solver._articulation_joint_end.numpy()
        qd_start = model.joint_qd_start.numpy()
        ancestor_of = model.joint_ancestor.numpy()
        dof_start = solver._articulation_dof_start.numpy()
        g2a = solver._group_to_art[size].numpy()
        if len(g2a) != W:
            raise NotImplementedError("closure_direct_factor='sparse': group and world counts differ")
        art_world = solver._art_to_world.numpy()
        if not np.array_equal(art_world[g2a], np.arange(W)):
            raise NotImplementedError("closure_direct_factor='sparse': group index must equal the world index")
        a0 = int(g2a[0])
        j0, j1, d0 = int(art_start[a0]), int(joint_end[a0]), int(dof_start[a0])

        # DOF tree of the articulation (local DOFs, parents before children).
        parent = np.full(D, -1, dtype=np.int64)
        joint_of = np.full(D, -1, dtype=np.int64)
        last_dof = {}
        for j in range(j0, j1):
            q0, q1 = int(qd_start[j]) - d0, int(qd_start[j + 1]) - d0
            a = int(ancestor_of[j])
            pd = -1
            while a >= j0:
                if a in last_dof:
                    pd = last_dof[a]
                    break
                a = int(ancestor_of[a])
            for q in range(q0, q1):
                parent[q] = pd if q == q0 else q - 1
                joint_of[q] = j
            if q1 > q0:
                last_dof[j] = q1 - 1
            elif pd >= 0:
                last_dof[j] = pd
        if int((joint_of >= 0).sum()) != D or np.any(parent >= np.arange(D)):
            raise NotImplementedError("closure_direct_factor='sparse': unexpected DOF layout")
        # Every world runs world 0's static plan: check every articulation of the group (joint tree and DOFs per
        # joint), not a sample; a world left out would be solved with another tree's factor.
        rel = (ancestor_of[j0:j1] - j0).astype(np.int64)
        ja = art_start[g2a].astype(np.int64)
        if np.any(joint_end[g2a].astype(np.int64) - ja != j1 - j0):
            raise NotImplementedError("closure_direct_factor='sparse' needs identical articulations")
        tree_joints = ja[:, None] + np.arange(j1 - j0, dtype=np.int64)[None, :]
        other = ancestor_of[tree_joints] - ja[:, None]
        dofs_per_joint = qd_start[tree_joints + 1] - qd_start[tree_joints]
        if not np.array_equal(np.where(other < 0, -1, other), np.broadcast_to(np.where(rel < 0, -1, rel), other.shape)):
            raise NotImplementedError("closure_direct_factor='sparse' needs identical articulations")
        if np.any(dofs_per_joint != dofs_per_joint[:1]):
            raise NotImplementedError("closure_direct_factor='sparse' needs identical articulations")

        # Closures: contiguous per world, the same local list in every world.
        nk = solver._connect_count
        if nk == 0:
            raise NotImplementedError("closure_direct_factor='sparse' needs loop closures")
        c_art = solver._connect_art_np
        if np.any(np.diff(c_art) < 0):
            raise NotImplementedError("closure_direct_factor='sparse': closures must be grouped by articulation")
        c_world = art_world[c_art]
        counts = np.bincount(c_world, minlength=W)
        KL = int(counts[0])
        if np.any(counts != KL):
            raise NotImplementedError("closure_direct_factor='sparse': every world needs the same closures")
        self.KL = KL
        world_closure_start = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int32)
        closure_local = (np.arange(nk) - world_closure_start[c_world]).astype(np.int32)
        body_to_joint = solver._body_to_joint.numpy()
        kin_mask = solver._kinematic_dof_mask.numpy()
        body_p = solver._connect_body_p_np
        body_c = solver._connect_body_c.numpy()
        prescribed = solver._connect_parent_prescribed_np
        rows_np = solver._connect_rows_np

        def path(body):
            dofs = []
            curr = int(body_to_joint[body]) if body >= 0 else -1
            while curr != -1:
                dofs.extend(range(int(qd_start[curr]), int(qd_start[curr + 1])))
                curr = int(ancestor_of[curr])
            return dofs

        def local_closure(k):
            art = int(c_art[k])
            dsa = int(dof_start[art])
            pp = [] if prescribed[k] else path(int(body_p[k]))
            pc = path(int(body_c[k]))
            mid = (not prescribed[k]) and any(kin_mask[d] == 0 for d in pp) and any(kin_mask[d] == 0 for d in pc)
            sp, sc = {d - dsa for d in pp}, {d - dsa for d in pc}
            sup = sorted(sp ^ sc) if mid else sorted(sp | sc)
            side = [(1 if d in sp else 0) | (2 if d in sc else 0) for d in sup]
            return sup, side, mid, int(rows_np[k])

        locs = [local_closure(k) for k in range(KL)]
        # Every world's closures against world 0's. With identical trees a closure's support is fixed by its end
        # bodies' local joints, its parent being prescribed and the kinematic DOFs on its paths, so worlds that match
        # world 0 on those are accepted at once. A mismatch does not prove the plans differ (fixed siblings declared
        # in another order move an end body's local joint but not its DOFs), so those worlds, like worlds whose
        # kinematic DOFs differ, are compared closure by closure.
        c_j0 = art_start[c_art].astype(np.int64)
        local_p = np.where(body_p < 0, -1, body_to_joint[np.maximum(body_p, 0)].astype(np.int64) - c_j0)
        local_c = body_to_joint[body_c].astype(np.int64) - c_j0
        signature = np.stack(
            [prescribed.astype(np.int64), np.where(prescribed != 0, -2, local_p), local_c, rows_np.astype(np.int64)],
            axis=1,
        ).reshape(W, KL, 4)
        kin_local = kin_mask[dof_start[g2a].astype(np.int64)[:, None] + np.arange(D, dtype=np.int64)[None, :]] != 0
        compare = np.any(signature != signature[:1], axis=(1, 2)) | np.any(kin_local != kin_local[:1], axis=1)
        for w in np.flatnonzero(compare):
            for kl in range(KL):
                k = int(world_closure_start[w]) + kl
                if local_closure(k) != locs[kl]:
                    raise NotImplementedError("closure_direct_factor='sparse': closures differ between worlds")
        # Mimic rows: local follower/leader DOFs, the same list in every world.
        self.KL_real = KL
        self.mimic_factor = self.n_mimic > 0 and self.mimic_mode == "factor"
        self.MPW = 0
        mim_local0 = mim_local1 = mim_depth1 = mim_kl = np.zeros(1, dtype=np.int32)
        two_sided_mimic = False
        if self.n_mimic:
            m_world = solver._mimic_world.numpy()
            m_d0 = solver._mimic_dof0.numpy()
            m_d1 = solver._mimic_dof1.numpy()
            art_dof0 = dof_start[g2a]  # group index == world index
            mim_local0 = (m_d0 - art_dof0[m_world]).astype(np.int32)
            mim_local1 = (m_d1 - art_dof0[m_world]).astype(np.int32)
            mcounts = np.bincount(m_world, minlength=W)
            self.MPW = int(mcounts[0])
            if np.any(mcounts != self.MPW):
                raise NotImplementedError("closure_direct_factor='sparse': every world needs the same mimic rows")
            mim_kl = np.zeros(self.n_mimic, dtype=np.int32)
            per_world = {}
            for k in range(self.n_mimic):
                w = int(m_world[k])
                mim_kl[k] = KL + len(per_world.setdefault(w, []))
                per_world[w].append((int(mim_local0[k]), int(mim_local1[k])))
            ref = per_world[0]
            for w in range(W):
                if per_world[w] != ref:
                    raise NotImplementedError("closure_direct_factor='sparse': mimic rows differ between worlds")
            # Leader on the follower's root path: one side, at its depth; else a second side.
            mim_depth1 = np.full(self.n_mimic, -1, dtype=np.int32)
            ancestors = {}
            for d in range(D):
                chain, a = [], d
                while a >= 0:
                    chain.append(a)
                    a = int(parent[a])
                ancestors[d] = chain
            for k in range(self.n_mimic):
                chain = ancestors[int(mim_local0[k])]
                if int(mim_local1[k]) in chain:
                    mim_depth1[k] = chain.index(int(mim_local1[k]))
                else:
                    two_sided_mimic = True
            if self.mimic_factor:
                for l0, l1 in ref:
                    locs.append((sorted({l0, l1}), [0, 0], False, 1))
                KL = len(locs)
        self.two_sided_mimic = two_sided_mimic and not self.mimic_factor
        supports = [np.asarray(s, dtype=np.int64) for s, _, _, _ in locs]
        self.plan = plan = SparseCholeskyPlan(parent, supports)
        KJ = max(1, plan.KJ)
        if KJ > 64:
            raise NotImplementedError(f"closure_direct_factor='sparse': a closure touches {KJ} DOFs (max 64)")
        if KL >= 4096:
            raise NotImplementedError("closure_direct_factor='sparse': at most 4095 closures per world")
        self.KJ = KJ
        rows_all = np.array([r for _, _, _, r in locs], dtype=np.int32)
        self.MAXR = int(rows_all.max())
        self.KL = KL
        # Rows of the factored closures (and factored mimic rows) per world; with "sweep" and its row offset they
        # are the world's leading rows, which the regular J / Y buffers then do not store.
        self.R0 = int(rows_all.sum())
        self.row_offset = 0
        sup_dof = np.full((KL, KJ), 0, dtype=np.int32)
        sup_side = np.zeros((KL, KJ), dtype=np.int32)
        sup_count = np.zeros(KL, dtype=np.int32)
        for kl, (s, side, _, _) in enumerate(locs):
            sup_count[kl] = len(s)
            sup_dof[kl, : len(s)] = s
            sup_side[kl, : len(s)] = side
        self.mid = np.array([m for _, _, m, _ in locs[: self.KL_real]], dtype=bool)
        self.mid_local = wp.array(self.mid.astype(np.int32), dtype=wp.int32, device=device)

        def i32(x):
            return wp.array(np.ascontiguousarray(np.asarray(x, dtype=np.int32)), dtype=wp.int32, device=device)

        self.closure_local = i32(closure_local)
        self.world_closure_start = i32(world_closure_start)
        self.sup_dof = i32(sup_dof.reshape(-1))
        self.sup_side = i32(sup_side.reshape(-1))
        self.sup_count = i32(sup_count)
        self.rows_local = i32(rows_all)
        self.mim_local0, self.mim_local1 = i32(mim_local0), i32(mim_local1)
        self.mim_depth1, self.mim_kl = i32(mim_depth1), i32(mim_kl)
        # Closure tables the solve and sweep read (start, slot, valid flag in column 7): the solver's own unless mimic
        # rows are factored, then per-world tables of KL entries (closures, then mimic rows) refreshed every step.
        if self.mimic_factor:
            self.f_start = i32(np.arange(W, dtype=np.int64) * KL)
            self.f_slot = wp.full(W * KL, -1, dtype=wp.int32, device=device)
            self.f_geom = wp.zeros((W * KL, CLOSURE_FLOATS), dtype=wp.float32, device=device)
        self.ancestors = i32(plan.ancestors)
        self.ancestors_flat = i32(plan.ancestors.reshape(-1))
        self.na = i32(plan.na)
        self.NA = plan.NA
        self.dof_joint = i32(np.maximum(joint_of - j0, 0))
        # Plan tables.
        p = plan
        self.t_perm = i32(p.perm)
        self.t_iperm = i32(p.iperm)
        self.t_col_off = i32(p.col_off)
        self.t_rowidx = i32(p.rowidx)
        self.t_sn = i32(np.stack([p.sn_c0[:-1], p.sn_w, p.sn_q, p.upd_start[:-1], p.upd_start[1:]], axis=1).reshape(-1))
        self.t_lvl_sn = i32(p.lvl_sn)
        self.t_lvl_start = i32(p.lvl_start)
        self.t_pairs = i32(p.pairs.reshape(-1) if len(p.pairs) else np.zeros(4))
        self.t_rel = i32(p.rel if len(p.rel) else np.zeros(1))
        self.t_row_ptr = i32(p.row_ptr)
        self.t_row_ent = i32(p.row_ent if len(p.row_ent) else np.zeros(1))
        self.t_row_col = i32(p.row_col if len(p.row_col) else np.zeros(1))
        self.t_hidx = i32(p.hidx)
        self.t_asm_ptr = i32(p.asm_ptr)
        self.t_asm_list = i32(p.asm_list if len(p.asm_list) else np.zeros(1))
        cnt = np.diff(p.asm_ptr)
        first = (
            np.where(cnt > 0, p.asm_list[np.minimum(p.asm_ptr[:-1], max(len(p.asm_list) - 1, 0))], 0)
            if len(p.asm_list)
            else np.zeros(p.nnz)
        )
        second = (
            np.where(cnt > 1, p.asm_list[np.minimum(p.asm_ptr[:-1] + 1, max(len(p.asm_list) - 1, 0))], 0)
            if len(p.asm_list)
            else np.zeros(p.nnz)
        )
        if cnt.max(initial=0) > 255 or p.asm_ptr[-1] >= (1 << 23):
            raise NotImplementedError("closure_direct_factor='sparse': assembly table too large")
        self.t_asm_rec = i32(np.stack([p.hidx, first, second, (p.asm_ptr[:-1] << 8) | cnt], axis=1).reshape(-1))
        self.t_g_ptr = i32(p.g_ptr)
        self.t_g_list = i32(p.g_list if len(p.g_list) else np.zeros(1))
        self.t_h_ptr = i32(p.h_ptr)
        self.t_h_list = i32(p.h_list.reshape(-1))
        self.t_ct_ptr = i32(p.ct_ptr)
        self.t_ct_rec = i32(p.ct_rec.reshape(-1) if len(p.ct_rec) else np.zeros(4))
        self.t_row_split = i32(p.row_split)
        self.t_sc_ptr = i32(p.sc_ptr)
        self.t_sc_list = i32(p.sc_list if len(p.sc_list) else np.zeros(1))
        self.t_sc_rec = i32(p.sc_rec.reshape(-1) if len(p.sc_rec) else np.zeros(4))
        if np.any(p.sn_w[p.pairs[:, 0]] > 255) if len(p.pairs) else False:
            raise NotImplementedError("closure_direct_factor='sparse': a descendant supernode is wider than 255")
        self.NNZ, self.S, self.NLEV = p.nnz, p.S, p.nlev
        # Whole-block levels (one supernode of width >= WHOLE_W): the widest row count and tile count.
        whole = []
        for lev in range(p.nlev):
            sns = p.lvl_sn[p.lvl_start[lev] : p.lvl_start[lev + 1]]
            if len(sns) == 1 and int(p.sn_w[sns[0]]) >= WHOLE_W:
                whole.extend(int(x) for x in sns)
        self.QW = max([int(p.sn_q[x]) for x in whole], default=1)
        self.TILES = max(
            [sum((int(p.sn_q[x]) + 3) // 4 - ct for ct in range((int(p.sn_w[x]) + 3) // 4)) for x in whole], default=1
        )
        self.threads = int(solver._kernel_overrides.get("closure_ds_threads", default_solve_threads(D)))
        if self.threads < 32 or self.threads > 1024 or self.threads % 32:
            raise ValueError("closure_ds_threads must be a multiple of 32 between 32 and 1024")
        # Shared memory: 4 vectors (g0, x, rhs scratch, sum), the 32 x 33 diagonal block and pivots, L's column
        # offsets and L's storage; the dense update buffers reuse x .. sD (3 x BC columns of QW rows) when they fit.
        vec_floats = 4 * D + 32 * 33 + 32 + D + 1
        work = 3 * D + 32 * 33
        self.smem_limit = smem_limit(device)
        self.smem_L = (p.nnz + vec_floats) * 4 <= self.smem_limit
        bc = int(solver._kernel_overrides.get("closure_ds_bc", 4))
        if self.smem_L:
            self.BC = max(1, min(bc, work // (3 * self.QW)))
            self.wb_in_vec = True
            self.smem_bytes = (p.nnz + vec_floats) * 4
        else:
            # L in global memory; fewer update columns per pass on a device with less shared memory.
            self.BC = max(1, min(bc, (self.smem_limit // 4 - vec_floats) // (3 * self.QW)))
            self.wb_in_vec = False
            self.smem_bytes = (vec_floats + 3 * self.BC * self.QW) * 4
        if self.smem_bytes > self.smem_limit:
            raise ValueError(
                f"closure_direct_factor='sparse': the {D}-DOF articulation's solve block needs {self.smem_bytes} bytes "
                f"of shared memory, but {device} allows {self.smem_limit} per block"
            )
        # Per-world buffers.
        self.Ha = wp.zeros((W, D, plan.NA), dtype=wp.float32, device=device)
        self.Jw = wp.zeros((W, KL * self.MAXR * KJ), dtype=wp.float32, device=device)
        self.qrow = wp.zeros((W, KL * self.MAXR), dtype=wp.float32, device=device)
        self.swrow = wp.zeros((W, KL * self.MAXR), dtype=wp.float32, device=device)
        self.Lg = wp.zeros((1, 1) if self.smem_L else (W, p.nnz), dtype=wp.float32, device=device)
        self.kdiag = wp.zeros((W, D), dtype=wp.float32, device=device)  # diagonal of P K P^T (pivot floor and shift)
        self.geom_row = wp.zeros((nk * CONNECT_MAX_ROWS, GEOM_FLOATS), dtype=wp.float32, device=device)
        self.geom_closure = wp.zeros((nk, CLOSURE_FLOATS), dtype=wp.float32, device=device)
        # [factors repeated with the pivot shift, anchor-mode mismatches, pivots still at the floor after the shift,
        #  worlds whose factored rows are not the leading rows (sweep row offset), contact rows past the capacity,
        #  self-contact sides dropped, contact-range rows of other types, worlds whose joint velocity limits still fail
        #  after the sweep (sweep)]
        self.status = wp.zeros(8, dtype=wp.int32, device=device)
        # Contact rows (closure_direct_contacts="elim"): their responses K^-1 J^T come from the closure factor.
        self.cmode = {"elim": 1, "sweep": 2}.get(solver._closure_ds_contacts, 0)
        # The mechanism's DOFs in the world's response layout: world DOF table and offset (stride DW). With one
        # articulation per world the world table is the mechanism's own.
        self.DW = int(solver._max_world_dofs)
        if self.DW == D:
            self.dofi = solver._world_dof_indices
            self.art_off = wp.zeros(W, dtype=wp.int32, device=device)
        else:
            offset = solver._articulation_world_dof_offset.numpy()[g2a].astype(np.int64)
            world_dofs = solver._world_dof_indices.numpy()
            dofi = np.stack([world_dofs[w, offset[w] : offset[w] + D] for w in range(W)]).astype(np.int32)
            if np.any(dofi != dof_start[g2a][:, None] + np.arange(D)[None, :]):
                raise NotImplementedError("closure_direct_factor='sparse': unexpected world DOF layout")
            self.dofi = wp.array(dofi, dtype=wp.int32, device=device)
            self.art_off = i32(offset)
        # Compact contact rows (closure_direct_compact.py): J by depth along each side's root path (KZ floats per side),
        # Y dense over the DOFs, both indexed by the contact row past the world's closure rows; capacity: the
        # contact-row budget M_D minus the closure rows.
        self.compact = self.cmode == 1
        self.KZ = int(plan.NA)
        self.sides = 1
        self.C = 1
        if self.compact:
            from .closure_direct_compact import self_contacts_possible  # noqa: PLC0415

            self.sides = 2 if (self_contacts_possible(solver, a0) or self.two_sided_mimic) else 1
            self.C = max(1, M_D - int(rows_all.sum()))
        # Worlds per warp of the compact contact sweep (closure_direct_compact.py).
        self.compact_g = 1
        if self.compact:
            from .closure_direct_compact import worlds_per_warp  # noqa: PLC0415

            request = solver._kernel_overrides.get("closure_compact_worlds_per_warp", "auto")
            self.compact_g = worlds_per_warp(D, self.C, W, device, request)
        self.KS = self.KZ * self.sides
        self.cJ = wp.zeros((W, self.C, self.KS) if self.compact else (1, 1, 1), dtype=wp.float32, device=device)
        self.cY = wp.zeros((W, self.C, D) if self.compact else (1, 1, 1), dtype=wp.float32, device=device)
        # Refined responses (closure_direct_contact_refinements): the sum sum_k y_k of each contact row's iterates, from
        # which the sweep takes the closure rows' share of its push, -W J_c sum_k y_k.
        # "elim": [world, contact row, DOF]; "sweep": [world, row, DOF] over the world's rows, without the row offset's
        # unstored leading (factored) rows.
        self.refine = int(solver._closure_ds_contact_refinements) if self.cmode else 0
        z_rows = self.C if self.compact else (max(1, M_D - self.R0) if solver._ds_row_offset else M_D)
        self.cZ = wp.zeros((W, z_rows, D) if self.refine else (1, 1, 1), dtype=wp.float32, device=device)
        self.chead = wp.zeros((W, self.C) if self.compact else (1, 1), dtype=wp.int32, device=device)
        self.cbase = wp.zeros(W if self.compact else 1, dtype=wp.int32, device=device)
        # "sweep": each world's first factored slot, from which closure_direct_sweep.launch_pad_factored_rows keeps the
        # factored rows' R0 slots reserved when some are disabled.
        self.factored_row_start = wp.zeros(W if self.sweep else 1, dtype=wp.int32, device=device)
        # Contact responses: one warp per row, each warp keeping its vector in shared memory after the solve's own
        # storage (column-oriented triangular solves that skip zero entries), when that fits; else the whole block
        # solves one row at a time.
        self.yoff = self.smem_bytes // 4
        self.yw = 0
        if self.cmode:
            nw = self.threads // 32
            yw = min(nw, (self.smem_limit - self.smem_bytes) // (4 * D))
            yw = min(yw, int(solver._kernel_overrides.get("closure_ds_contact_warps", nw)))
            if yw >= 2:
                self.yw = yw
                self.smem_bytes += yw * D * 4
        # Compact layout: YR rows per warp share each pass over L (closure_ds_contact_rows_per_warp). Default: 3 when L
        # is in global memory (its loads dominate), else 2 (more rows raise register pressure in the whole kernel), as
        # long as 8 warps keep their vectors in shared memory. RTX PRO 6000 / 3090: the response phase falls 31% on
        # the P38 drop (2 rows) and 53% on the flower (3 rows).
        self.yr = 1
        if self.compact and self.yw:
            nw = self.threads // 32
            avail = (self.smem_limit - self.yoff * 4) // (4 * D)
            want = solver._kernel_overrides.get("closure_ds_contact_rows_per_warp")
            choices = [int(want)] if want is not None else [2 if self.smem_L else 3, 2]
            for r in choices:
                yw = min(nw, avail // r)
                if r > 1 and yw >= (1 if want is not None else 8):
                    self.yr, self.yw = r, yw
                    self.smem_bytes = (self.yoff + yw * r * D) * 4
                    break
        # Per-world phase times [ns] (rows, factor, solves) and world 0's level stamps, with ``closure_ds_timing``.
        self.timing_enabled = bool(solver._kernel_overrides.get("closure_ds_timing", False))
        self.timing = wp.zeros(max(W * 4, 160) if self.timing_enabled else 1, dtype=wp.int64, device=device)
        # Small mechanisms: a few threads per world with a dense factor in registers (closure_direct_dense.py), same
        # outputs. By default the size of that factor and the world count choose it; ``closure_direct_dense_max_dofs``
        # instead gives it every articulation of at most that many DOFs (0: always the block solve).
        from . import closure_direct_dense  # noqa: PLC0415

        dense_max = solver._kernel_overrides.get("closure_direct_dense_max_dofs")
        dense_max = None if dense_max is None else int(dense_max)
        self.dense = False
        self.dense_key = None
        self.dense_entries = 0
        if not self.timing_enabled and 0 < D <= max(closure_direct_dense.DENSE_MAX_DOFS, dense_max or 0):
            # the dense kernel's static plan, read on the host here rather than inside a graph capture
            self.dense_key = closure_direct_dense.plan_key(self)
            self.dense_entries = sum(len(c) for c in closure_direct_dense.factor_pattern(self.dense_key))
            self.dense = closure_direct_dense.dense_chosen(D, self.dense_entries, W, dense_max)
        if not self.dense:
            self.dense_key = None
        self.dense_threads = int(solver._kernel_overrides.get("closure_dd_threads", closure_direct_dense.DENSE_THREADS))
        if self.dense_threads < 32 or self.dense_threads > 1024 or self.dense_threads % 32:
            raise ValueError("closure_dd_threads must be a multiple of 32 between 32 and 1024")
        self.dense_lanes = int(
            solver._kernel_overrides.get("closure_dd_lanes", closure_direct_dense.dense_lanes(self.dense_entries, W))
        )
        if self.dense_lanes not in (1, 2, 4, 8, 16, 32):
            raise ValueError("closure_dd_lanes must be one of 1, 2, 4, 8, 16, 32")
        # The dense kernel stores only the factor's fill pattern; False stores the whole triangle (same outputs bit
        # for bit), the reference the tests compare it with.
        self.dense_pattern = True
        self.info = {
            "n": D,
            "nnz": p.nnz,
            "supernodes": p.S,
            "levels": p.nlev,
            "KJ": KJ,
            "KL": KL,
            "NA": plan.NA,
            "flops": p.flops,
            "smem_L": self.smem_L,
            "smem_bytes": self.smem_bytes,
            "asm": int(len(p.asm_list)),
            "pairs": int(len(p.pairs)),
            "midpoint": int(self.mid.sum()),
            "compact_rows": self.C if self.compact else 0,
            "compact_sides": self.sides if self.compact else 0,
            "mimic_rows_per_world": self.MPW,
            "mimic_mode": self.mimic_mode if self.n_mimic else "none",
            "y_warps": self.yw,
            "y_rows_per_warp": self.yr,
            "compact_worlds_per_warp": self.compact_g,
            "dense": self.dense,
            "sweep": self.sweep,
            "world_dofs": self.DW,
        }


# ---------------------------------------------------------------------------------------------------------------
# Mass updates: CRBA into the ancestor layout plus the implicit drive terms
# ---------------------------------------------------------------------------------------------------------------


@wp.kernel
def ds_crba_fill(
    D: int,
    NA: int,
    group_to_art: wp.array[int],
    articulation_start: wp.array[int],
    articulation_dof_start: wp.array[int],
    mass_update_mask: wp.array[int],
    dof_joint: wp.array[int],
    joint_ancestor: wp.array[int],
    joint_child: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_S_s: wp.array[wp.spatial_vector],
    body_I_c: wp.array[wp.spatial_matrix],
    R_group: wp.array2d[float],
    # outputs
    Ha: wp.array3d[float],
):
    """Column ``c`` of the joint-space mass matrix (with armature): its entries on the DOF's root path."""
    tid = wp.tid()
    idx = tid // D
    c = tid - idx * D
    art = group_to_art[idx]
    if mass_update_mask[art] == 0:
        return
    j0 = articulation_start[art]
    dof0 = articulation_dof_start[art]
    pivot = j0 + dof_joint[c]
    F = body_I_c[joint_child[pivot]] * joint_S_s[dof0 + c]
    s = int(0)
    curr = pivot
    top = c
    while curr >= j0 and s < NA:
        q0 = joint_qd_start[curr] - dof0
        r = top
        while r >= q0 and s < NA:
            val = wp.dot(joint_S_s[dof0 + r], F)
            if r == c:
                val += R_group[idx, c]
            Ha[idx, c, s] = val
            s += 1
            r -= 1
        curr = joint_ancestor[curr]
        if curr >= j0:
            top = joint_qd_start[curr + 1] - 1 - dof0


@wp.kernel
def ds_add_drive_diagonal(
    group_to_art: wp.array[int],
    articulation_dof_start: wp.array[int],
    max_dofs: int,
    mass_update_mask: wp.array[int],
    row_counts: wp.array[int],
    row_dof_index: wp.array[int],
    row_K: wp.array[float],
    # outputs
    Ha: wp.array3d[float],
):
    """Add the implicit drive and passive damping terms (``h kd + h^2 ke`` and ``h * damping``) to the diagonal."""
    idx = wp.tid()
    art = group_to_art[idx]
    if mass_update_mask[art] == 0:
        return
    dof0 = articulation_dof_start[art]
    for i in range(row_counts[art]):
        K = row_K[art * max_dofs + i]
        if K > 0.0:
            Ha[idx, row_dof_index[art * max_dofs + i] - dof0, 0] += K


def refresh_mass(solver, state_aug) -> None:
    """Rebuild the ancestor-layout mass matrices of the articulations due for a mass update."""
    buf = solver._closure_direct_sparse
    model = solver.model
    size = buf.size
    wp.launch(
        ds_crba_fill,
        dim=buf.W * buf.D,
        inputs=[
            buf.D,
            buf.NA,
            solver._group_to_art[size],
            model.articulation_start,
            solver._articulation_dof_start,
            solver._mass_update_mask,
            buf.dof_joint,
            model.joint_ancestor,
            model.joint_child,
            model.joint_qd_start,
            state_aug._joint_S_s,
            solver._body_I_c,
            solver._R_by_size[size],
        ],
        outputs=[buf.Ha],
        device=model.device,
    )
    # Every drive mode: the rows also carry the implicit passive joint damping (h * damping), which H gets in the
    # serial path whatever the drive mode (drive_mode="rows" only drops the drive's own h kd + h^2 ke).
    if solver._articulation_max_dofs > 0:
        wp.launch(
            ds_add_drive_diagonal,
            dim=buf.W,
            inputs=[
                solver._group_to_art[size],
                solver._articulation_dof_start,
                solver._articulation_max_dofs,
                solver._mass_update_mask,
                solver._aug_row_counts,
                solver._aug_row_dof_index,
                solver._aug_row_K,
            ],
            outputs=[buf.Ha],
            device=model.device,
        )


# ---------------------------------------------------------------------------------------------------------------
# Rows: geometry (one thread per closure row), then one warp per closure builds the normalized rows on the
# closure's static support (lane t owns support entries t, t + 32).
# ---------------------------------------------------------------------------------------------------------------


@wp.kernel
def ds_connect_geometry(
    articulation_dof_start: wp.array[int],
    art_to_world: wp.array[int],
    group_to_art: wp.array[int],
    art_group_idx: wp.array[int],
    connect_slot: wp.array[int],
    connect_art: wp.array[int],
    connect_joint: wp.array[int],
    connect_body_p: wp.array[int],
    connect_body_c: wp.array[int],
    connect_rows: wp.array[int],
    joint_axis: wp.array[wp.vec3],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    connect_parent_prescribed: wp.array[int],
    kinematic_dof_mask: wp.array[int],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    body_to_joint: wp.array[int],
    joint_ancestor: wp.array[int],
    joint_qd_start: wp.array[int],
    closure_local: wp.array[int],
    mid_local: wp.array[int],
    body_rel_t: wp.array[wp.vec3],
    articulation_ref_t: wp.array[wp.vec3],
    articulation_start: wp.array[int],
    joint_child: wp.array[int],
    # outputs
    geom_row: wp.array2d[float],
    geom_closure: wp.array2d[float],
    connect_at_midpoint: wp.array[int],
):
    """Directions, raw position errors and targets of one closure row (as ``populate_connect_J_for_size``).

    ``geom_closure[k, 7]`` is 0 for an inactive closure, 1 when the anchor mode matches the static support
    (``mid_local``), 2 otherwise (the rows kernel counts those in ``status[1]``). Each anchor is split into the
    articulation's reference point ``articulation_ref_t`` and a small offset, from the root-relative positions
    ``body_rel_t`` (see :func:`~newton._src.solvers.steel.kernels.eval_body_relative_poses`), as in
    ``populate_connect_J_for_size``.
    """
    tid = wp.tid()
    k = tid // CONNECT_MAX_ROWS
    r = tid - k * CONNECT_MAX_ROWS
    if r >= connect_rows[k]:
        return
    valid = int(1)
    art = connect_art[k]
    group_idx = art_group_idx[art]
    if group_idx < 0 or group_idx >= group_to_art.shape[0]:
        valid = 0
    elif group_to_art[group_idx] != art:
        valid = 0
    elif connect_slot[k] < 0:
        valid = 0
    if valid == 0:
        if r == 0:
            geom_closure[k, 7] = 0.0
        return
    body_p = connect_body_p[k]
    body_c = connect_body_c[k]
    prescribed = connect_parent_prescribed[k] != 0
    joint = connect_joint[k]
    anchor_p = wp.transform_get_translation(joint_X_p[joint])
    v_a = wp.vec3(0.0, 0.0, 0.0)
    if body_p >= 0 and prescribed:
        twist = body_qd[body_p]
        lever = wp.quat_rotate(wp.transform_get_rotation(body_q[body_p]), anchor_p - body_com[body_p])
        v_a = wp.spatial_top(twist) + wp.cross(wp.spatial_bottom(twist), lever)
    # Gap and lever arms from the articulation's reference point, which do not carry the float32 rounding of the
    # articulation's world position. The child is always in the articulation, the parent unless it is prescribed.
    frame_t = articulation_ref_t[art]
    root = joint_child[articulation_start[art]]
    origin = body_rel_t[root] + wp.quat_rotate(wp.transform_get_rotation(body_q[root]), body_com[root])
    big_a, small_a = _closure_anchor_parts(
        art, body_p, not prescribed, anchor_p, body_q, body_rel_t, articulation_ref_t
    )
    big_b, small_b = _closure_anchor_parts(
        art, body_c, True, wp.transform_get_translation(joint_X_c[joint]), body_q, body_rel_t, articulation_ref_t
    )
    rel_a = (big_a - frame_t) + small_a - origin
    rel_b = (big_b - frame_t) + small_b - origin
    delta = (big_a - big_b) + (small_a - small_b)
    at_midpoint = (
        not prescribed
        and _walk_has_free_dof(body_p, body_to_joint, joint_ancestor, joint_qd_start, kinematic_dof_mask)
        and _walk_has_free_dof(body_c, body_to_joint, joint_ancestor, joint_qd_start, kinematic_dof_mask)
    )
    if at_midpoint:
        rel_a = rel_a - 0.5 * delta
        rel_b = rel_a
    e = wp.vec3(0.0, 0.0, 0.0)
    phi = float(0.0)
    target = float(0.0)
    angular = float(0.0)
    if r < 3:
        # World axes; under "eig" the rows kernel rotates each row group into its eigenbasis.
        e[r] = 1.0
        phi = delta[r]
        if prescribed:
            target = -wp.dot(e, v_a)
    else:
        dirs, phis = _connect_rotation_rows(
            connect_rows[k], body_p, body_c, joint, joint_axis, joint_qd_start, joint_X_p, joint_X_c, body_q
        )
        i = r - 3
        e = dirs[i]
        phi = phis[i]
        angular = 1.0
        if prescribed and body_p >= 0:
            target = -wp.dot(e, wp.spatial_bottom(body_qd[body_p]))
    row = k * CONNECT_MAX_ROWS + r
    geom_row[row, 0] = e[0]
    geom_row[row, 1] = e[1]
    geom_row[row, 2] = e[2]
    geom_row[row, 3] = phi
    geom_row[row, 4] = target
    geom_row[row, 5] = angular
    if r == 0:
        connect_at_midpoint[k] = int(at_midpoint)
        geom_closure[k, 0] = rel_a[0]
        geom_closure[k, 1] = rel_a[1]
        geom_closure[k, 2] = rel_a[2]
        geom_closure[k, 3] = rel_b[0]
        geom_closure[k, 4] = rel_b[1]
        geom_closure[k, 5] = rel_b[2]
        geom_closure[k, 6] = float(int(prescribed))
        match = int(at_midpoint) == mid_local[closure_local[k]]
        geom_closure[k, 7] = 1.0 if match else 2.0


_SYM3_EIG_C = r"""
// Eigenvectors of the symmetric 3x3 matrix g (xx, yy, zz, xy, xz, yz) as rows of E, by decreasing eigenvalue
// (cyclic Jacobi, SYM3_EIG_SWEEPS sweeps; each row's largest component made positive). Same algorithm as
// kernels._sym3_eig_rows.
#define SYM3_EIG(g, E) do { \
    float a_[3][3] = {{g[0], g[3], g[4]}, {g[3], g[1], g[5]}, {g[4], g[5], g[2]}}; \
    float V_[3][3] = {{1.f, 0.f, 0.f}, {0.f, 1.f, 0.f}, {0.f, 0.f, 1.f}}; \
    for (int sw_ = 0; sw_ < SYM3_EIG_SWEEPS_; sw_++) { \
        for (int pr_ = 0; pr_ < 3; pr_++) { \
            const int p_ = pr_ == 2 ? 1 : 0, q_ = pr_ == 0 ? 1 : 2; \
            const float apq_ = a_[p_][q_]; \
            if (apq_ == 0.0f || fabsf(apq_) <= 1.0e-30f * (fabsf(a_[p_][p_]) + fabsf(a_[q_][q_]))) continue; \
            const float th_ = (a_[q_][q_] - a_[p_][p_]) / (2.0f * apq_); \
            const float t_ = fabsf(th_) > 1.0e15f ? 0.5f / th_ : copysignf(1.0f, th_) / (fabsf(th_) + sqrtf(th_ * th_ + 1.0f)); \
            const float c_ = 1.0f / sqrtf(t_ * t_ + 1.0f), s_ = t_ * c_; \
            for (int k_ = 0; k_ < 3; k_++) { const float x_ = a_[k_][p_], y_ = a_[k_][q_]; a_[k_][p_] = c_ * x_ - s_ * y_; a_[k_][q_] = s_ * x_ + c_ * y_; } \
            for (int k_ = 0; k_ < 3; k_++) { const float x_ = a_[p_][k_], y_ = a_[q_][k_]; a_[p_][k_] = c_ * x_ - s_ * y_; a_[q_][k_] = s_ * x_ + c_ * y_; } \
            for (int k_ = 0; k_ < 3; k_++) { const float x_ = V_[k_][p_], y_ = V_[k_][q_]; V_[k_][p_] = c_ * x_ - s_ * y_; V_[k_][q_] = s_ * x_ + c_ * y_; } \
        } \
    } \
    int o_[3] = {0, 1, 2}; \
    if (a_[o_[1]][o_[1]] > a_[o_[0]][o_[0]]) { int t2_ = o_[0]; o_[0] = o_[1]; o_[1] = t2_; } \
    if (a_[o_[2]][o_[2]] > a_[o_[1]][o_[1]]) { int t2_ = o_[1]; o_[1] = o_[2]; o_[2] = t2_; } \
    if (a_[o_[1]][o_[1]] > a_[o_[0]][o_[0]]) { int t2_ = o_[0]; o_[0] = o_[1]; o_[1] = t2_; } \
    for (int r_ = 0; r_ < 3; r_++) { \
        float x0_ = V_[0][o_[r_]], x1_ = V_[1][o_[r_]], x2_ = V_[2][o_[r_]]; \
        int b_ = 0; float m_ = fabsf(x0_); \
        if (fabsf(x1_) > m_) { b_ = 1; m_ = fabsf(x1_); } \
        if (fabsf(x2_) > m_) { b_ = 2; } \
        const float sg_ = ((b_ == 0 ? x0_ : (b_ == 1 ? x1_ : x2_)) < 0.0f) ? -1.0f : 1.0f; \
        E[r_][0] = sg_ * x0_; E[r_][1] = sg_ * x1_; E[r_][2] = sg_ * x2_; \
    } \
} while (0)
"""


@cache
def get_ds_rows_kernel(KJ: int, MAXR: int, M_D: int, EIG: int = 0) -> wp.Kernel:
    """Return the rows kernel; ``EIG`` 1 rotates every row group into the eigenbasis of its Gram matrix (as
    :func:`~newton._src.solvers.steel.kernels.rebasis_connect_rows_for_size`) and adds the relative row floor on the
    rows' responding (not kinematic) DOFs; 0 keeps the world-axis rows and their absolute floor only."""
    WPB = ROWS_WPB
    W = rows_lanes(KJ)
    CPW = 32 // W
    SL = (KJ + W - 1) // W
    eig_block = ""
    if EIG:
        eig_block = f"""
    // Eigenbasis of each row group: point rows 0-2 (and a FIXED closure's rotation rows 3-5). The geometry kernel wrote
    // them along the world axes, so (phi, target) of the group are world vectors and rotate with E.
    // Then one Jacobi rotation of the two smaller rows, from the Gram matrix of those rows turned into the eigenbasis,
    // so a weak live row and a null one are told apart (see kernels.rebasis_connect_rows_for_size).
    // A zero weight drops its component of (phi, target), as kernels._rotate_rows.
    auto live = [](float w, float x) {{ return w != 0.0f ? x : 0.0f; }};
    for (int grp = 0; grp < (rows == 6 ? 2 : 1); grp++) {{
        float g6[6] = {{0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};
        #pragma unroll
        for (int sl = 0; sl < {SL}; sl++) {{
            const float sp = (side[sl] & 1) ? 1.0f : 0.0f, sc = (side[sl] & 2) ? 1.0f : 0.0f;
            // Each lever arm only on its own side's DOFs, as the rows take it, so an unused one stays out of the Gram.
            float lv[3];
            for (int q = 0; q < 3; q++) lv[q] = ((side[sl] & 1) ? pa[sl][q] : 0.0f) - ((side[sl] & 2) ? pb[sl][q] : 0.0f);
            // Only the DOFs that respond: a direction reachable only through kinematic DOFs is a null row.
            const float x0 = fr[sl] * (grp ? (sp - sc) * ang[sl][0] : lv[0]);
            const float x1 = fr[sl] * (grp ? (sp - sc) * ang[sl][1] : lv[1]);
            const float x2 = fr[sl] * (grp ? (sp - sc) * ang[sl][2] : lv[2]);
            g6[0] += x0 * x0; g6[1] += x1 * x1; g6[2] += x2 * x2; g6[3] += x0 * x1; g6[4] += x0 * x2; g6[5] += x1 * x2;
        }}
        for (int q = 0; q < 6; q++) for (int o = {W // 2}; o > 0; o >>= 1) g6[q] += __shfl_xor_sync(gmask, g6[q], o);
        float Eg[3][3];
        SYM3_EIG(g6, Eg);
        float m11 = 0.f, m22 = 0.f, m12 = 0.f;
        #pragma unroll
        for (int sl = 0; sl < {SL}; sl++) {{
            const float sp = (side[sl] & 1) ? 1.0f : 0.0f, sc = (side[sl] & 2) ? 1.0f : 0.0f;
            float lv[3];
            for (int q = 0; q < 3; q++) lv[q] = ((side[sl] & 1) ? pa[sl][q] : 0.0f) - ((side[sl] & 2) ? pb[sl][q] : 0.0f);
            const float x0 = fr[sl] * (grp ? (sp - sc) * ang[sl][0] : lv[0]);
            const float x1 = fr[sl] * (grp ? (sp - sc) * ang[sl][1] : lv[1]);
            const float x2 = fr[sl] * (grp ? (sp - sc) * ang[sl][2] : lv[2]);
            const float y1 = Eg[1][0] * x0 + Eg[1][1] * x1 + Eg[1][2] * x2;
            const float y2 = Eg[2][0] * x0 + Eg[2][1] * x1 + Eg[2][2] * x2;
            m11 += y1 * y1; m22 += y2 * y2; m12 += y1 * y2;
        }}
        for (int o = {W // 2}; o > 0; o >>= 1) {{
            m11 += __shfl_xor_sync(gmask, m11, o);
            m22 += __shfl_xor_sync(gmask, m22, o);
            m12 += __shfl_xor_sync(gmask, m12, o);
        }}
        {{
            const float th2 = 0.5f * atan2f(2.0f * m12, m11 - m22);
            const float c2 = cosf(th2), s2 = sinf(th2);
            for (int q = 0; q < 3; q++) {{
                const float u = Eg[1][q], v = Eg[2][q];
                Eg[1][q] = c2 * u + s2 * v;
                Eg[2][q] = -s2 * u + c2 * v;
            }}
        }}
        const int b0 = 3 * grp;
        const float p0 = ph[b0], p1 = ph[b0 + 1], p2 = ph[b0 + 2];
        const float t0 = tg[b0], t1 = tg[b0 + 1], t2 = tg[b0 + 2];
        for (int i = 0; i < 3; i++) {{
            ed[b0 + i][0] = Eg[i][0]; ed[b0 + i][1] = Eg[i][1]; ed[b0 + i][2] = Eg[i][2];
            const float* w = Eg[i];
            ph[b0 + i] = w[0] * live(w[0], p0) + w[1] * live(w[1], p1) + w[2] * live(w[2], p2);
            tg[b0 + i] = w[0] * live(w[0], t0) + w[1] * live(w[1], t1) + w[2] * live(w[2], t2);
        }}
    }}
"""
    if EIG and MAXR >= 5:
        eig_block += f"""
    // A REVOLUTE closure's two hinge rows in the eigenbasis of their 2x2 Gram (one Jacobi rotation in the hinge-normal
    // plane): a hinge normal that no joint of the loop turns is then an exactly null row however the parent turns.
    if (rows == 5) {{
        // Two passes, as the 3x3 groups: the second rotation diagonalizes the Gram matrix of the turned rows.
        float th = 0.0f;
        for (int pass = 0; pass < 2; pass++) {{
            const float c1 = cosf(th), s1 = sinf(th);
            float h00 = 0.f, h11 = 0.f, h01 = 0.f;
            #pragma unroll
            for (int sl = 0; sl < {SL}; sl++) {{
                const float sp = (side[sl] & 1) ? 1.0f : 0.0f, sc = (side[sl] & 2) ? 1.0f : 0.0f;
                const float w3 = ed[3][0] * ang[sl][0] + ed[3][1] * ang[sl][1] + ed[3][2] * ang[sl][2];
                const float w4 = ed[4][0] * ang[sl][0] + ed[4][1] * ang[sl][1] + ed[4][2] * ang[sl][2];
                const float r3 = fr[sl] * (sp - sc) * w3, r4 = fr[sl] * (sp - sc) * w4;
                const float x3 = c1 * r3 + s1 * r4, x4 = -s1 * r3 + c1 * r4;
                h00 += x3 * x3; h11 += x4 * x4; h01 += x3 * x4;
            }}
            for (int o = {W // 2}; o > 0; o >>= 1) {{
                h00 += __shfl_xor_sync(gmask, h00, o);
                h11 += __shfl_xor_sync(gmask, h11, o);
                h01 += __shfl_xor_sync(gmask, h01, o);
            }}
            th += 0.5f * atan2f(2.0f * h01, h00 - h11);
        }}
        const float c = cosf(th), s = sinf(th);
        float e3[3], e4[3];
        for (int q = 0; q < 3; q++) {{ e3[q] = c * ed[3][q] + s * ed[4][q]; e4[q] = -s * ed[3][q] + c * ed[4][q]; }}
        for (int q = 0; q < 3; q++) {{ ed[3][q] = e3[q]; ed[4][q] = e4[q]; }}
        const float p3 = ph[3], p4 = ph[4], t3 = tg[3], t4 = tg[4];
        ph[3] = c * live(c, p3) + s * live(s, p4); ph[4] = -s * live(s, p3) + c * live(c, p4);
        tg[3] = c * live(c, t3) + s * live(s, t4); tg[4] = -s * live(s, t3) + c * live(c, t4);
    }}
"""
    # A row's entry on a support DOF is e . (point velocity at the parent's lever arm), minus e . (at the child's),
    # or e . omega on both sides for a rotation row, for the sides the DOF moves; with world axes this is the
    # arithmetic of populate_connect_J_for_size.
    row_value = """
            float vp, vc;
            if (angr[r]) {
                vp = ed[r][0] * ang[sl][0] + ed[r][1] * ang[sl][1] + ed[r][2] * ang[sl][2];
                vc = vp;
            } else {
                vp = ed[r][0] * pa[sl][0] + ed[r][1] * pa[sl][1] + ed[r][2] * pa[sl][2];
                vc = ed[r][0] * pb[sl][0] + ed[r][1] * pb[sl][1] + ed[r][2] * pb[sl][2];
            }
            float x = 0.0f;
            if (side[sl] & 1) x += vp;
            if (side[sl] & 2) x -= vc;"""

    def scaled(v: str) -> str:
        # An inert row is written as zeros (not scaled by zero), so a non-finite row stays inert on both bases.
        return f"(inv != 0.0f ? {v} * inv : 0.0f)"

    snippet = f"""
#if defined(__CUDA_ARCH__)
    // {CPW} closures per warp, {W} lanes each (shuffles masked to the closure's lanes).
    const int lane = (threadIdx.x & 31) & {W - 1};
    const int k = (blk * {WPB} + (threadIdx.x >> 5)) * {CPW} + ((threadIdx.x & 31) / {W});
    const unsigned gmask = {"0xFFFFFFFFu" if W == 32 else f"(0x{(1 << W) - 1:X}u << ((threadIdx.x & 31) & ~{W - 1}))"};
    if (k >= n_closures) return;
    if (geom_closure.data[k * {CLOSURE_FLOATS} + 7] == 0.0f) return;
    const int rows = connect_rows.data[k];
    const int art = connect_art.data[k];
    const int world = art_to_world.data[art];
    const int kl = closure_local.data[k];
    const int dof0 = articulation_dof_start.data[art];
    const int base = connect_slot.data[k];
    const int ns = sup_count.data[kl];
    const float* gc = &geom_closure.data[k * {CLOSURE_FLOATS}];
    // Per support DOF: the point velocity per unit rate at the parent's (pa) and child's (pb) lever arm, and the
    // angular velocity (ang).
    float pa[{SL}][3], pb[{SL}][3], ang[{SL}][3];
    int side[{SL}];
    float fr[{SL}];  // 1 for a DOF that responds, 0 for a kinematic one
    #pragma unroll
    for (int sl = 0; sl < {SL}; sl++) {{
        const int a = lane + {W} * sl;
        side[sl] = 0;
        fr[sl] = 0.0f;
        float lin[3] = {{0.f, 0.f, 0.f}};
        for (int q = 0; q < 3; q++) ang[sl][q] = 0.0f;
        if (a < ns) {{
            const int d = sup_dof.data[kl * {KJ} + a];
            side[sl] = sup_side.data[kl * {KJ} + a];
            fr[sl] = kinematic_dof_mask.data[dof0 + d] == 0 ? 1.0f : 0.0f;
            const float* Sd = (const float*)&joint_S_s.data[dof0 + d];
            lin[0] = Sd[0]; lin[1] = Sd[1]; lin[2] = Sd[2];
            ang[sl][0] = Sd[3]; ang[sl][1] = Sd[4]; ang[sl][2] = Sd[5];
        }}
        pa[sl][0] = lin[0] + (ang[sl][1] * gc[2] - ang[sl][2] * gc[1]);
        pa[sl][1] = lin[1] + (ang[sl][2] * gc[0] - ang[sl][0] * gc[2]);
        pa[sl][2] = lin[2] + (ang[sl][0] * gc[1] - ang[sl][1] * gc[0]);
        pb[sl][0] = lin[0] + (ang[sl][1] * gc[5] - ang[sl][2] * gc[4]);
        pb[sl][1] = lin[1] + (ang[sl][2] * gc[3] - ang[sl][0] * gc[5]);
        pb[sl][2] = lin[2] + (ang[sl][0] * gc[4] - ang[sl][1] * gc[3]);
    }}
    float ed[{MAXR}][3], ph[{MAXR}], tg[{MAXR}];
    bool angr[{MAXR}];
    for (int r = 0; r < {MAXR}; r++) {{
        const float* g = &geom_row.data[(size_t)(k * {CONNECT_MAX_ROWS} + r) * {GEOM_FLOATS}];
        const bool live = r < rows;
        ed[r][0] = live ? g[0] : 0.0f; ed[r][1] = live ? g[1] : 0.0f; ed[r][2] = live ? g[2] : 0.0f;
        ph[r] = live ? g[3] : 0.0f; tg[r] = live ? g[4] : 0.0f;
        angr[r] = live && g[5] != 0.0f;
    }}
{eig_block}
    // Squared row norms, then the floor: |J|^2 > 1e-8 and, with EIG, the norm on the responding DOFs above rel_tol
    // times the largest of the row's group (point rows 0-2; a FIXED closure's rotation rows 3-5; a REVOLUTE closure's
    // hinge rows 3-4).
    float sq[{MAXR}], sqf[{MAXR}];
    for (int r = 0; r < {MAXR}; r++) {{
        float s = 0.0f, sf = 0.0f;
        #pragma unroll
        for (int sl = 0; sl < {SL}; sl++) {{{row_value}
            s += x * x;
            if ({EIG}) sf += fr[sl] * x * x;
        }}
        for (int o = {W // 2}; o > 0; o >>= 1) s += __shfl_xor_sync(gmask, s, o);
        if ({EIG}) for (int o = {W // 2}; o > 0; o >>= 1) sf += __shfl_xor_sync(gmask, sf, o);
        sq[r] = s;
        sqf[r] = sf;
    }}
    const float tol2 = rel_tol * rel_tol;
    float* Jrow = &Jw.data[((size_t)world * {MAXR} * n_local + (size_t)kl * {MAXR}) * {KJ}];
    for (int r = 0; r < {MAXR}; r++) {{
        const bool live = r < rows;
        const float s = sq[r];
        float inv = s > 1.0e-8f ? 1.0f / sqrtf(s) : 0.0f;
        if ({EIG}) {{
            float gmax = sqf[r];
            if (r < 3) {{
                for (int i = 0; i < 3 && i < {MAXR}; i++) gmax = fmaxf(gmax, sqf[i]);
            }} else if (rows == 6) {{
                for (int i = 3; i < 6 && i < {MAXR}; i++) gmax = fmaxf(gmax, sqf[i]);
            }} else if (rows == 5) {{
                for (int i = 3; i < 5 && i < {MAXR}; i++) gmax = fmaxf(gmax, sqf[i]);
            }}
            if (!(sqf[r] > tol2 * gmax)) inv = 0.0f;
        }}
        #pragma unroll
        for (int sl = 0; sl < {SL}; sl++) {{
            const int a = lane + {W} * sl;{row_value}
            if (a < {KJ}) Jrow[r * {KJ} + a] = {scaled("x")};
        }}
        if (live && lane == 0) {{
            const size_t wr = (size_t)world * {M_D} + base + r;
            world_row_type.data[wr] = {PGS_CONSTRAINT_TYPE_CONNECT};
            world_row_parent.data[wr] = -1;
            world_row_mu.data[wr] = 0.0f;
            const float phi = {scaled("ph[r]")};
            world_phi.data[wr] = wp::isfinite(phi) ? fminf(fmaxf(phi, -{CONNECT_PHI_MAX}f), {CONNECT_PHI_MAX}f) : phi;
            world_target_velocity.data[wr] = {scaled("tg[r]")};
            connect_row_inv_norm.data[k * {CONNECT_MAX_ROWS} + r] = inv;
            float* dr = (float*)&connect_row_dir.data[k * {CONNECT_MAX_ROWS} + r];
            dr[0] = ed[r][0]; dr[1] = ed[r][1]; dr[2] = ed[r][2];
        }}
    }}
    if (lane == 0 && gc[7] != 1.0f) atomicAdd(&status.data[1], 1);
#endif
"""
    if EIG:
        snippet = _SYM3_EIG_C.replace("SYM3_EIG_SWEEPS_", str(SYM3_EIG_SWEEPS)) + snippet

    @wp.func_native(snippet)
    def ds_rows_native(
        blk: int,
        n_closures: int,
        n_local: int,
        connect_rows: wp.array[int],
        connect_art: wp.array[int],
        connect_slot: wp.array[int],
        art_to_world: wp.array[int],
        closure_local: wp.array[int],
        articulation_dof_start: wp.array[int],
        sup_count: wp.array[int],
        sup_dof: wp.array[int],
        sup_side: wp.array[int],
        joint_S_s: wp.array[wp.spatial_vector],
        kinematic_dof_mask: wp.array[int],
        geom_row: wp.array2d[float],
        geom_closure: wp.array2d[float],
        status: wp.array[int],
        rel_tol: float,
        Jw: wp.array2d[float],
        world_row_type: wp.array2d[int],
        world_row_parent: wp.array2d[int],
        world_row_mu: wp.array2d[float],
        world_phi: wp.array2d[float],
        world_target_velocity: wp.array2d[float],
        connect_row_inv_norm: wp.array2d[float],
        connect_row_dir: wp.array2d[wp.vec3],
    ): ...

    def ds_rows(
        n_closures: int,
        n_local: int,
        connect_rows: wp.array[int],
        connect_art: wp.array[int],
        connect_slot: wp.array[int],
        art_to_world: wp.array[int],
        closure_local: wp.array[int],
        articulation_dof_start: wp.array[int],
        sup_count: wp.array[int],
        sup_dof: wp.array[int],
        sup_side: wp.array[int],
        joint_S_s: wp.array[wp.spatial_vector],
        kinematic_dof_mask: wp.array[int],
        geom_row: wp.array2d[float],
        geom_closure: wp.array2d[float],
        status: wp.array[int],
        rel_tol: float,
        Jw: wp.array2d[float],
        world_row_type: wp.array2d[int],
        world_row_parent: wp.array2d[int],
        world_row_mu: wp.array2d[float],
        world_phi: wp.array2d[float],
        world_target_velocity: wp.array2d[float],
        connect_row_inv_norm: wp.array2d[float],
        connect_row_dir: wp.array2d[wp.vec3],
    ):
        blk, _lane = wp.tid()
        ds_rows_native(
            blk,
            n_closures,
            n_local,
            connect_rows,
            connect_art,
            connect_slot,
            art_to_world,
            closure_local,
            articulation_dof_start,
            sup_count,
            sup_dof,
            sup_side,
            joint_S_s,
            kinematic_dof_mask,
            geom_row,
            geom_closure,
            status,
            rel_tol,
            Jw,
            world_row_type,
            world_row_parent,
            world_row_mu,
            world_phi,
            world_target_velocity,
            connect_row_inv_norm,
            connect_row_dir,
        )

    name = f"closure_ds_rows_{KJ}_{MAXR}_{M_D}_{EIG}"
    ds_rows.__name__ = name
    ds_rows.__qualname__ = name
    return wp.kernel(enable_backward=False, module="unique", module_options=WARP_DETERMINISM_OFF)(ds_rows)


def launch_connect_rows(solver, state_in, state_aug) -> None:
    """Build the connect rows on their static supports (replaces ``populate_connect_J_for_size``)."""
    buf = solver._closure_direct_sparse
    model = solver.model
    nk = solver._connect_count
    size = buf.size
    eig = int(solver._connect_basis != CONNECT_BASIS_WORLD)
    rel_tol = CONNECT_ROW_REL_TOL if eig else 0.0
    wp.launch(
        ds_connect_geometry,
        dim=nk * CONNECT_MAX_ROWS,
        inputs=[
            solver._articulation_dof_start,
            solver._art_to_world,
            solver._group_to_art[size],
            solver._art_group_idx,
            solver._connect_slot,
            solver._connect_art,
            solver._connect_joint,
            solver._connect_body_p,
            solver._connect_body_c,
            solver._connect_rows,
            model.joint_axis,
            model.joint_X_p,
            model.joint_X_c,
            solver._connect_parent_prescribed,
            solver._kinematic_dof_mask,
            state_in.body_q,
            state_in.body_qd,
            model.body_com,
            solver._body_to_joint,
            model.joint_ancestor,
            model.joint_qd_start,
            buf.closure_local,
            buf.mid_local,
            solver._body_rel_t,
            solver._articulation_ref_t,
            model.articulation_start,
            model.joint_child,
        ],
        outputs=[buf.geom_row, buf.geom_closure, solver._connect_at_midpoint],
        device=model.device,
    )
    rows_per_block = ROWS_WPB * (32 // rows_lanes(buf.KJ))
    wp.launch_tiled(
        get_ds_rows_kernel(buf.KJ, buf.MAXR, buf.M_D, eig),
        dim=[(nk + rows_per_block - 1) // rows_per_block],
        inputs=[
            nk,
            buf.KL,
            solver._connect_rows,
            solver._connect_art,
            solver._connect_slot,
            solver._art_to_world,
            buf.closure_local,
            solver._articulation_dof_start,
            buf.sup_count,
            buf.sup_dof,
            buf.sup_side,
            state_aug._joint_S_s,
            solver._kinematic_dof_mask,
            buf.geom_row,
            buf.geom_closure,
            buf.status,
            float(rel_tol),
        ],
        outputs=[
            buf.Jw,
            solver._row_type,
            solver._row_parent,
            solver._row_mu,
            solver._phi,
            solver._target_velocity,
            solver._connect_row_inv_norm,
            solver._connect_row_dir,
        ],
        block_dim=32 * ROWS_WPB,
        device=model.device,
    )


@wp.kernel
def ds_pack_closure_tables(
    connect_art: wp.array[int],
    art_to_world: wp.array[int],
    closure_local: wp.array[int],
    connect_slot: wp.array[int],
    geom_closure: wp.array2d[float],
    n_local: int,
    # outputs
    f_slot: wp.array[int],
    f_geom: wp.array2d[float],
):
    """Copy each loop closure's slot and valid flag into the per-world factored-row tables."""
    k = wp.tid()
    i = art_to_world[connect_art[k]] * n_local + closure_local[k]
    f_slot[i] = connect_slot[k]
    f_geom[i, 7] = geom_closure[k, 7]


@wp.kernel
def ds_factor_mimic_rows(
    mimic_slot: wp.array[int],
    mimic_world: wp.array[int],
    mimic_kl: wp.array[int],
    mimic_local0: wp.array[int],
    mimic_local1: wp.array[int],
    mimic_q0: wp.array[int],
    mimic_q1: wp.array[int],
    mimic_equality: wp.array[int],
    mimic_owner: wp.array[int],
    equality_polycoef: wp.array2d[float],
    joint_mimic_coeffs: wp.array[wp.vec2],
    joint_q: wp.array[float],
    n_local: int,
    maxr: int,
    kj: int,
    # outputs
    world_row_type: wp.array2d[int],
    world_row_parent: wp.array2d[int],
    world_row_mu: wp.array2d[float],
    world_phi: wp.array2d[float],
    world_target_velocity: wp.array2d[float],
    Jw: wp.array2d[float],
    f_slot: wp.array[int],
    f_geom: wp.array2d[float],
):
    """Mimic rows as one-row closures of the factor (``closure_direct_mimic="factor"``): ``J = e_f - c1 e_l`` on the
    support ``sorted(f, l)``, written every step (the solve scales the row by ``sqrt(w)`` in place)."""
    k = wp.tid()
    slot = mimic_slot[k]
    world = mimic_world[k]
    kl = mimic_kl[k]
    i = world * n_local + kl
    f_slot[i] = slot
    if slot < 0:
        f_geom[i, 7] = 0.0
        return
    f_geom[i, 7] = 1.0
    equality = mimic_equality[k]
    c = wp.vec2(0.0, 0.0)
    if equality >= 0:
        c = wp.vec2(equality_polycoef[equality, 0], equality_polycoef[equality, 1])
    else:
        c = joint_mimic_coeffs[mimic_owner[k]]
    world_row_type[world, slot] = PGS_CONSTRAINT_TYPE_MIMIC
    world_row_parent[world, slot] = -1
    world_row_mu[world, slot] = 0.0
    world_phi[world, slot] = joint_q[mimic_q0[k]] - c[1] * joint_q[mimic_q1[k]] - c[0]
    world_target_velocity[world, slot] = 0.0
    base = kl * maxr * kj
    a0 = int(0)
    if mimic_local0[k] > mimic_local1[k]:
        a0 = 1
    Jw[world, base + a0] = 1.0
    Jw[world, base + 1 - a0] = -c[1]


def launch_factor_mimic_rows(solver, state_in) -> None:
    """Refresh the factored-row tables: closures from their slots, mimic rows built as one-row closures."""
    buf = solver._closure_direct_sparse
    device = solver.model.device
    if solver._connect_count:
        wp.launch(
            ds_pack_closure_tables,
            dim=solver._connect_count,
            inputs=[
                solver._connect_art,
                solver._art_to_world,
                buf.closure_local,
                solver._connect_slot,
                buf.geom_closure,
                buf.KL,
            ],
            outputs=[buf.f_slot, buf.f_geom],
            device=device,
        )
    wp.launch(
        ds_factor_mimic_rows,
        dim=solver._mimic_count,
        inputs=[
            solver._mimic_slot,
            solver._mimic_world,
            buf.mim_kl,
            buf.mim_local0,
            buf.mim_local1,
            solver._mimic_q0,
            solver._mimic_q1,
            solver._mimic_equality,
            solver._mimic_owner,
            solver._equality_polycoef,
            solver._joint_mimic_coeffs,
            state_in.joint_q,
            buf.KL,
            buf.MAXR,
            buf.KJ,
        ],
        outputs=[
            solver._row_type,
            solver._row_parent,
            solver._row_mu,
            solver._phi,
            solver._target_velocity,
            buf.Jw,
            buf.f_slot,
            buf.f_geom,
        ],
        device=device,
    )


# ---------------------------------------------------------------------------------------------------------------
# Solve: one block per world (rows, assembly, supernodal factor, solves, v and impulses)
# ---------------------------------------------------------------------------------------------------------------

_WARP_SUM = "for (int o = 16; o > 0; o >>= 1) {v} += __shfl_xor_sync(0xFFFFFFFF, {v}, o); {v} = __shfl_sync(0xFFFFFFFF, {v}, 0);"


def velocity_pass_snippet(snippet: str, MAXR: int) -> str:
    """The solve block's closure solve for the velocity-only iterations (``closure_direct_contacts="sweep"``).

    It starts from the position solve's velocity and reuses that solve's rows: ``Jw`` already holds ``sqrt(w) J`` and
    ``swrow`` ``sqrt(w)``, so they are read, not rescaled, and ``K`` and its factor are the position solve's bit for
    bit (the factor is recomputed, the solve keeps no factor between launches). ``r0 = sqrt(w) (J v + b)`` takes ``b``
    from ``rhs`` (the unbiased right-hand side) whatever the bias mode, and the impulses are added to the position
    solve's instead of replacing them. Use with ``CMODE`` 0: the regular rows keep the position solve's responses
    ``Y`` and diagonal.
    """
    weights = """                const float w = js > 0.0f ? 1.0f / (e * js) : 0.0f;
                sw = sqrtf(w);
                q = sw * (jv + b);"""
    store = f"if (lane == 0) {{ Q[kl * {MAXR} + r] = q; SW[kl * {MAXR} + r] = sw; }}"
    write = f"impulses.data[wrow + slot + r] = -SW[kl * {MAXR} + r] * ((float)nsolve * Q[kl * {MAXR} + r] + dot);"
    replacements = (
        # sw is the position solve's; jv is already a scaled row times v
        (
            weights,
            """                sw = SW[kl * {MAXR} + r];
                q = jv + sw * rhs.data[wrow + slot + r];""".replace("{MAXR}", str(MAXR)),
        ),
        ("if (bias_mode == 1) {", "if (false) {"),
        (store, f"if (lane == 0) Q[kl * {MAXR} + r] = q;"),
        (
            write,
            f"impulses.data[wrow + slot + r] = impulses.data[wrow + slot + r] - SW[kl * {MAXR} + r] * "
            f"((float)nsolve * Q[kl * {MAXR} + r] + dot);",
        ),
    )
    for old, new in replacements:
        if snippet.count(old) != 1:
            raise RuntimeError(f"unexpected closure solve shape for the velocity pass: {old.strip()[:60]!r}")
        snippet = snippet.replace(old, new, 1)
    # The rows stay as the position solve scaled them.
    lines = [line for line in snippet.split("\n") if "Jk[r * " in line and "= jr[sl] * sw;" in line]
    if len(lines) != 1:
        raise RuntimeError("unexpected closure solve shape for the velocity pass: the row scaling")
    return snippet.replace(lines[0], "", 1)


@cache
def get_ds_solve_kernel(
    D: int,
    NNZ: int,
    NLEV: int,
    KL: int,
    KJ: int,
    MAXR: int,
    NA: int,
    M_D: int,
    USE_SMEM: bool,
    NT: int = SOLVE_THREADS,
    QW: int = 1,
    TILES: int = 1,
    BC: int = 4,
    WB_IN_VEC: bool = True,
    TIMING: bool = False,
    CMODE: int = 0,
    YW: int = 0,
    YOFF: int = 0,
    C: int = 1,
    KS: int = 1,
    KZ: int = 1,
    SIDES: int = 1,
    YR: int = 1,
    REFINE: int = 0,
    DW: int = 0,
    MFAC: bool = False,
    WROWS: int = 0,
    VPASS: bool = False,
) -> wp.Kernel:
    """Per-world block solve.

    ``CMODE`` 2 (``closure_direct_contacts="sweep"``): every non-closure row of the world's regular dense rows gets
    its mechanism response ``Y = K^-1 J^T`` through the factor, read from and written to the world buffers ``Jg`` /
    ``Yg`` (``[world, row, DW]``, the mechanism's DOFs at offset ``cbase[world]``, ``WROWS`` rows stored per world,
    default ``M_D``), and ``cdiag += J Y``; the factored rows' diagonal is set to zero so the regular sweep skips them.
    ``MFAC``: the mimic rows are factored.

    ``VPASS``: the closure solve of the velocity-only iterations (:func:`velocity_pass_snippet`); use with ``CMODE`` 0.
    """
    TPT = max(1, (TILES + NT - 1) // NT)
    SLOT = NT // BC
    DZ = (528 + NT - 1) // NT  # lower-triangle entries of a 32 x 32 block per thread
    SOLVE_WHOLE = 4  # solves: levels with at most this many supernodes run them one at a time with the whole block
    WHOLE_W = globals()["WHOLE_W"]
    NW = NT // 32
    SL = (KJ + 31) // 32
    CF = CLOSURE_FLOATS

    def wsum(v):
        return _WARP_SUM.format(v=v)

    CONTACT = int(PGS_CONSTRAINT_TYPE_CONTACT)
    FRICTION = int(PGS_CONSTRAINT_TYPE_FRICTION)
    LIMIT = int(PGS_CONSTRAINT_TYPE_JOINT_LIMIT)
    MIMIC = int(PGS_CONSTRAINT_TYPE_MIMIC)
    # Contact rows (CMODE 1, "elim"): their responses Y = K^-1 J^T through the closure factor, after the closure solve.
    contact_common = f"""
    const int ccnt = min(constraint_count.data[world], {M_D});
    const float* Jc = &Jg.data[(size_t)world * {C * KS}];
"""
    contact_post = ""
    SLD = (D + 31) // 32  # entries of a D-vector per lane of a warp

    # Refined responses (REFINE > 0, closure_direct_contact_refinements): (K + S) y_k = (H + S) y_(k-1), as the closure
    # solve refines its own rows, and cZ_r = sum_k y_k, from which the sweep takes the closure rows' share of its push.
    def warp_fwd_bwd(k: str = "") -> str:
        """In-place forward and backward solves with L of one warp's vector ``xw{k}`` (new order)."""
        return f"""                for (int j = 0; j < {D}; j++) {{
                    float xj = xw{k}[j];
                    if (xj == 0.0f) continue;
                    const int o = co[j], o1 = co[j + 1];
                    xj /= L[o];
                    __syncwarp();
                    if (lane == 0) xw{k}[j] = xj;
                    for (int q = o + 1 + lane; q < o1; q += 32) xw{k}[ri[q]] -= L[q] * xj;
                    __syncwarp();
                }}
                for (int j = {D} - 1; j >= 0; j--) {{
                    const int o = co[j], o1 = co[j + 1];
                    float acc = 0.0f;
                    for (int q = o + 1 + lane; q < o1; q += 32) acc += L[q] * xw{k}[ri[q]];
                    {wsum("acc")}
                    if (lane == 0) xw{k}[j] = (xw{k}[j] - acc) / L[o];
                    __syncwarp();
                }}"""

    def warp_refine(ks: list[str]) -> str:
        """Refinements of the warp's vectors ``xw{k}``; ``zr{k}`` (per lane) keeps their sums."""
        if not REFINE:
            return ""
        decl = "\n".join(
            f"""                float zr{k}[{SLD}];
                #pragma unroll
                for (int s = 0; s < {SLD}; s++) {{ const int i = lane + 32 * s; zr{k}[s] = i < {D} ? xw{k}[i] : 0.0f; }}"""
            for k in ks
        )
        body = "\n".join(
            f"""                    {{
                        float tr[{SLD}];
                        #pragma unroll
                        for (int s = 0; s < {SLD}; s++) {{
                            const int i = lane + 32 * s;
                            float t = 0.0f;
                            if (i < {D}) {{
                                t = shifted ? pivot_shift * dK[i] * xw{k}[i] : 0.0f;
                                const int c1 = h_ptr.data[i + 1];
                                for (int c = h_ptr.data[i]; c < c1; c++) t += Hw[h_list.data[2 * c]] * xw{k}[h_list.data[2 * c + 1]];
                            }}
                            tr[s] = t;
                        }}
                        __syncwarp();
                        #pragma unroll
                        for (int s = 0; s < {SLD}; s++) {{ const int i = lane + 32 * s; if (i < {D}) xw{k}[i] = tr[s]; }}
                        __syncwarp();
                    }}
{warp_fwd_bwd(k)}
                    #pragma unroll
                    for (int s = 0; s < {SLD}; s++) {{ const int i = lane + 32 * s; if (i < {D}) zr{k}[s] += xw{k}[i]; }}"""
            for k in ks
        )
        return f"""{decl}
                for (int rit = 0; rit < {REFINE}; rit++) {{
{body}
                }}"""

    # Row r's iterate sums in cZ: "elim" by contact row, "sweep" by world row past the row offset's unstored rows.
    ZROWS, ZOFF = (C, 0) if CMODE != 2 else ((WROWS, M_D - WROWS) if WROWS else (M_D, 0))

    def z_row(row: str) -> str:
        return f"&Zg.data[((size_t)world * {ZROWS} + ({row} - {ZOFF})) * {D}]"

    def warp_store_sums(k: str, row: str, ok: str = "true") -> str:
        """Store the sums ``zr{k}`` of row ``row``'s iterates in ``cZ`` (original DOF order)."""
        if not REFINE:
            return ""
        return f"""                if ({ok}) {{
                    float* Zr = {z_row(row)};
                    #pragma unroll
                    for (int s = 0; s < {SLD}; s++) {{ const int i = lane + 32 * s; if (i < {D}) Zr[perm.data[i]] = zr{k}[s]; }}
                }}"""

    def block_refine_code() -> str:
        """Refinements of the whole block's vector ``x``; ``sm`` (the closure solve's sum, no longer needed) keeps
        their sum, ``tv`` is the scratch of ``H y``."""
        if not REFINE:
            return ""
        return f"""            for (int i = tid; i < {D}; i += {NT}) sm[i] = x[i];
            __syncthreads();
            for (int rit = 0; rit < {REFINE}; rit++) {{
                for (int i = tid; i < {D}; i += {NT}) {{
                    float s = shifted ? pivot_shift * dK[i] * x[i] : 0.0f;
                    const int c1 = h_ptr.data[i + 1];
                    for (int c = h_ptr.data[i]; c < c1; c++) s += Hw[h_list.data[2 * c]] * x[h_list.data[2 * c + 1]];
                    tv[i] = s;
                }}
                __syncthreads();
                for (int i = tid; i < {D}; i += {NT}) x[i] = tv[i];
                __syncthreads();
                trisolve();
                for (int i = tid; i < {D}; i += {NT}) sm[i] += x[i];
                __syncthreads();
            }}"""

    def block_store_code() -> str:
        """Store the sums ``sm`` of row ``r``'s iterates in ``cZ`` (original DOF order)."""
        if not REFINE:
            return ""
        return f"""            {{
                float* Zr = {z_row("r")};
                for (int i = tid; i < {D}; i += {NT}) Zr[perm.data[i]] = sm[i];
            }}
            __syncthreads();"""

    def multi_row_responses(head: str) -> str:
        """Compact layout, YR rows per warp: every pass over L serves YR rows (one load of L and its row index per
        entry), the column loops and reductions are shared; YW warps stay in flight to hide latency."""
        R = YR
        ks = range(R)

        def each(fmt: str, sep: str = " ") -> str:
            return sep.join(fmt.format(k=k) for k in ks)

        def sides_k(k: int, body: str) -> str:
            return "\n".join(
                f"""                if (ok{k}) {{
                    const int head = ((hd{k} >> {16 * s}) & 0xFFFF) - 1;
                    if (head >= 0) {{
                        const int n = na_arr.data[head];
                        const int* apath = &ancestors.data[(size_t)head * {NA}];
                        const float* Js = Jr{k} + {s * KZ};
{body.replace("xw", f"xw{k}").replace("part", f"part{k}")}
                    }}
                }}
                __syncwarp();"""
                for s in range(SIDES)
            )

        scatter = "\n".join(
            sides_k(k, "                        for (int s = lane; s < n; s += 32) xw[iperm.data[apath[s]]] += Js[s];")
            for k in ks
        )
        dot = "\n".join(
            sides_k(
                k,
                "                        for (int s = lane; s < n; s += 32) part += Js[s] * xw[iperm.data[apath[s]]];",
            )
            for k in ks
        )
        red = "".join(
            f"for (int o = 16; o > 0; o >>= 1) {{ {each('acc{k} += __shfl_xor_sync(0xFFFFFFFF, acc{k}, o);')} }}"
            for _ in [0]
        )
        redp = "".join(
            f"for (int o = 16; o > 0; o >>= 1) {{ {each('part{k} += __shfl_xor_sync(0xFFFFFFFF, part{k}, o);')} }}"
            for _ in [0]
        )
        return f"""
    {{{head}
        if (warp < {YW}) {{
            {each("float* xw{k} = ds_dyn + " + str(YOFF) + " + (warp * " + str(R) + " + {k}) * " + str(D) + ";")}
            for (int g = warp; g * {R} < nc; g += {YW}) {{
                {each("const int r{k} = g * " + str(R) + " + {k};")}
                {each("const int t{k} = r{k} < nc ? row_type.data[wrow + cb + r{k}] : -1;")}
                {each("const bool ok{k} = t{k} == " + str(CONTACT) + " || t{k} == " + str(FRICTION) + " || t{k} == " + str(LIMIT) + " || t{k} == " + str(MIMIC) + ";")}
                if (lane == 0) {{ {each("if (r{k} < nc && !ok{k}) atomicAdd(&status.data[6], 1);")} }}
                {each("const float* Jr{k} = Jc + (size_t)(ok{k} ? r{k} : 0) * " + str(KS) + ";")}
                {each("const int hd{k} = ok{k} ? Hc[r{k}] : 0;")}
                for (int d = lane; d < {D}; d += 32) {{ {each("xw{k}[d] = 0.0f;")} }}
                __syncwarp();
{scatter}
                // Forward L z = P J^T for the group's rows at once; columns zero in every row are skipped.
                for (int j = 0; j < {D}; j++) {{
                    {each("float x{k} = xw{k}[j];")}
                    if ({each("x{k} == 0.0f", " && ")}) continue;
                    const int o = co[j], o1 = co[j + 1];
                    {each("x{k} = x{k} / L[o];")}
                    __syncwarp();
                    if (lane == 0) {{ {each("xw{k}[j] = x{k};")} }}
                    for (int q = o + 1 + lane; q < o1; q += 32) {{
                        const float l = L[q];
                        const int i = ri[q];
                        {each("xw{k}[i] -= l * x{k};")}
                    }}
                    __syncwarp();
                }}
                // Backward L^T y = z.
                for (int j = {D} - 1; j >= 0; j--) {{
                    const int o = co[j], o1 = co[j + 1];
                    {each("float acc{k} = 0.0f;")}
                    for (int q = o + 1 + lane; q < o1; q += 32) {{
                        const float l = L[q];
                        const int i = ri[q];
                        {each("acc{k} += l * xw{k}[i];")}
                    }}
                    {red}
                    if (lane == 0) {{ {each("xw{k}[j] = (xw{k}[j] - acc{k}) / L[o];")} }}
                    __syncwarp();
                }}
{warp_refine([str(k) for k in ks])}
                for (int d = lane; d < {D}; d += 32) {{
                    const int id = iperm.data[d];
                    {each("if (ok{k}) Yc[(size_t)r{k} * " + str(D) + " + d] = xw{k}[id];")}
                }}
                {each("float part{k} = 0.0f;")}
{dot}
                {redp}
                if (lane == 0) {{ {each("if (ok{k}) cdiag.data[wrow + cb + r{k}] += part{k};")} }}
                __syncwarp();
{"".join(warp_store_sums(str(k), f"r{k}", f"ok{k}") for k in ks)}
            }}
        }}
        __syncthreads();
    }}
"""

    def compact_responses() -> str:
        """Compact layout: Y_r = K^-1 J_r^T and diag_r += J_r Y_r for the world's contact and friction rows.

        J_r is scattered from its support (by depth along each side's root path) and J_r Y_r runs on the support.
        """

        def sides(body: str) -> str:
            return "\n".join(
                f"""                {{
                    const int head = ((hd >> {16 * k}) & 0xFFFF) - 1;
                    if (head >= 0) {{
                        const int n = na_arr.data[head];
                        const int* apath = &ancestors.data[(size_t)head * {NA}];
                        const float* Js = Jr + {k * KZ};
{body}
                    }}
                    __syncwarp();
                }}"""
                for k in range(SIDES)
            )

        scatter_warp = sides(
            "                        for (int s = lane; s < n; s += 32) xw[iperm.data[apath[s]]] += Js[s];"
        )
        dot_warp = sides(
            "                        for (int s = lane; s < n; s += 32) part += Js[s] * xw[iperm.data[apath[s]]];"
        )
        head = f"""
    const int cb = cbase.data[world];
    int nc = ccnt - cb;
    if (nc > {C}) nc = {C};
    float* Yc = &Yg.data[(size_t)world * {C} * {D}];
    const int* Hc = &chead.data[(size_t)world * {C}];
"""
        if YW > 0 and YR > 1:
            return multi_row_responses(head)
        if YW > 0:
            return f"""
    {{{head}
        float* xw = ds_dyn + {YOFF} + warp * {D};
        if (warp < {YW}) {{
            for (int r = warp; r < nc; r += {YW}) {{
                const int t = row_type.data[wrow + cb + r];
                if (t != {CONTACT} && t != {FRICTION} && t != {LIMIT} && t != {MIMIC}) {{
                    if (lane == 0) atomicAdd(&status.data[6], 1);
                    continue;
                }}
                const float* Jr = Jc + (size_t)r * {KS};
                const int hd = Hc[r];
                for (int d = lane; d < {D}; d += 32) xw[d] = 0.0f;
                __syncwarp();
{scatter_warp}
                // Forward L z = P J^T, column by column; columns still zero are skipped. Backward L^T y = z.
{warp_fwd_bwd()}
{warp_refine([""])}
                for (int d = lane; d < {D}; d += 32) Yc[(size_t)r * {D} + d] = xw[iperm.data[d]];
                float part = 0.0f;
{dot_warp}
                {wsum("part")}
                if (lane == 0) cdiag.data[wrow + cb + r] += part;
                __syncwarp();
{warp_store_sums("", "r")}
            }}
        }}
        __syncthreads();
    }}
"""
        scatter_block = "\n".join(
            f"""            {{
                const int head = ((hd >> {16 * k}) & 0xFFFF) - 1;
                if (head >= 0) {{
                    const int n = na_arr.data[head];
                    const int* apath = &ancestors.data[(size_t)head * {NA}];
                    for (int s = tid; s < n; s += {NT}) x[iperm.data[apath[s]]] += Jr[{k * KZ} + s];
                }}
                __syncthreads();
            }}"""
            for k in range(SIDES)
        )
        dot_block = "\n".join(
            f"""            {{
                const int head = ((hd >> {16 * k}) & 0xFFFF) - 1;
                if (head >= 0) {{
                    const int n = na_arr.data[head];
                    const int* apath = &ancestors.data[(size_t)head * {NA}];
                    for (int s = tid; s < n; s += {NT}) part += Jr[{k * KZ} + s] * x[iperm.data[apath[s]]];
                }}
            }}"""
            for k in range(SIDES)
        )
        block_refine, block_store_sums = block_refine_code(), block_store_code()
        return f"""
    {{{head}
        for (int r = 0; r < nc; r++) {{
            const int t = row_type.data[wrow + cb + r];
            if (t != {CONTACT} && t != {FRICTION} && t != {LIMIT} && t != {MIMIC}) {{
                if (tid == 0) atomicAdd(&status.data[6], 1);
                continue;
            }}
            const float* Jr = Jc + (size_t)r * {KS};
            const int hd = Hc[r];
            for (int i = tid; i < {D}; i += {NT}) x[i] = 0.0f;
            __syncthreads();
{scatter_block}
            trisolve();
{block_refine}
            for (int i = tid; i < {D}; i += {NT}) Yc[(size_t)r * {D} + perm.data[i]] = x[i];
            float part = 0.0f;
{dot_block}
            {wsum("part")}
            if (lane == 0) sInv[warp] = part;
            __syncthreads();
            if (tid == 0) {{
                float sum = 0.0f;
                for (int z = 0; z < {NW}; z++) sum += sInv[z];
                cdiag.data[wrow + cb + r] += sum;
            }}
            __syncthreads();
{block_store_sums}
        }}
    }}
"""

    CONNECT = int(PGS_CONSTRAINT_TYPE_CONNECT)
    if CMODE == 2:
        factored = f"t == {CONNECT}" + (f" || t == {MIMIC}" if MFAC else "")
        common2 = f"""
    const int ccnt = min(constraint_count.data[world], {M_D});
    const size_t jbase = (size_t)world * {(WROWS or M_D) * DW} + (size_t)cbase.data[world];
"""
        warp_zero_sums = block_zero_sums = ""
        if REFINE:
            warp_zero_sums = f"""                    float* Zr = {z_row("r")};
                    for (int d = lane; d < {D}; d += 32) Zr[d] = 0.0f;"""
            block_zero_sums = f"""            float* Zr = {z_row("r")};
            for (int i = tid; i < {D}; i += {NT}) Zr[i] = 0.0f;"""
        if YW > 0:
            body2 = f"""
    {{
        float* xw = ds_dyn + {YOFF} + warp * {D};
        if (warp < {YW}) {{
            for (int r = warp; r < ccnt; r += {YW}) {{
                const int t = row_type.data[wrow + r];
                if ({factored}) continue;
                const float* Jr = &Jg.data[jbase + (size_t)r * {DW}];
                bool nonzero = false;
                for (int d = lane; d < {D}; d += 32) {{
                    const float j = Jr[d];
                    xw[iperm.data[d]] = j;
                    nonzero |= j != 0.0f;
                }}
                // A row without a mechanism side keeps its zero mechanism response (and zero iterate sum).
                if (!__any_sync(0xFFFFFFFF, nonzero)) {{
{warp_zero_sums}
                    continue;
                }}
                __syncwarp();
                // Forward L z = P J^T, column by column; columns still zero are skipped. Backward L^T y = z.
{warp_fwd_bwd()}
{warp_refine([""])}
                float* Yr = &Yg.data[jbase + (size_t)r * {DW}];
                float part = 0.0f;
                for (int d = lane; d < {D}; d += 32) {{
                    const float y = xw[iperm.data[d]];
                    Yr[d] = y;
                    part += Jr[d] * y;
                }}
                {wsum("part")}
                if (lane == 0) cdiag.data[wrow + r] += part;
                __syncwarp();
{warp_store_sums("", "r")}
            }}
        }}
        __syncthreads();
    }}
"""
        else:
            body2 = f"""
    for (int r = 0; r < ccnt; r++) {{
        const int t = row_type.data[wrow + r];
        if ({factored}) continue;
        const float* Jr = &Jg.data[jbase + (size_t)r * {DW}];
        int nonzero = 0;
        for (int i = tid; i < {D}; i += {NT}) {{
            const float j = Jr[perm.data[i]];
            x[i] = j;
            nonzero |= j != 0.0f;
        }}
        if (!__syncthreads_or(nonzero)) {{
{block_zero_sums}
            continue;
        }}
        trisolve();
{block_refine_code()}
        float* Yr = &Yg.data[jbase + (size_t)r * {DW}];
        float part = 0.0f;
        for (int i = tid; i < {D}; i += {NT}) {{
            const int d = perm.data[i];
            Yr[d] = x[i];
            part += Jr[d] * x[i];
        }}
        {wsum("part")}
        if (lane == 0) sInv[warp] = part;
        __syncthreads();
        if (tid == 0) {{
            float sum = 0.0f;
            for (int z = 0; z < {NW}; z++) sum += sInv[z];
            cdiag.data[wrow + r] += sum;
        }}
        __syncthreads();
{block_store_code()}
    }}
"""
        contact_post = (
            common2
            + """
    // Mechanism responses of the regular rows through the closure factor: Y_r = K^-1 J_r^T, diag_r += J_r Y_r.
"""
            + body2
        )

    if CMODE == 1:
        contact_post = (
            contact_common
            + """
    // Contact responses through the closure factor: Y_r = K^-1 J_r^T, diag_r += J_r Y_r (the factor stays in L).
"""
            + compact_responses()
        )

    # CMODE 2: the factored rows are solved here, so the regular sweep must skip them (zero diagonal).
    factored_diag = (
        f"""    for (int i = tid; i < {KL * MAXR}; i += {NT}) {{
        const int kl = i / {MAXR}, r = i - kl * {MAXR};
        const int slot = connect_slot.data[kbase + kl];
        if (slot >= 0 && r < rows_local.data[kl]) cdiag.data[wrow + slot + r] = 0.0f;
    }}"""
        if CMODE == 2
        else ""
    )
    snippet = f"""
#undef DS_TIMING
#define DS_TIMING {int(TIMING)}
#if defined(__CUDA_ARCH__)
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    extern __shared__ float ds_dyn[];
    float* g = ds_dyn;            // [D] g0 = -J^T W r0 (new order)
    float* x = g + {D};           // [D] solve vector (new order)
    float* tv = x + {D};          // [D] scratch
    float* sm = tv + {D};         // [D] sum of the solves (new order)
    float* sD = sm + {D};         // [32 x 33] diagonal block of a block-wide panel
    float* sInv = sD + 32 * 33;   // [32]
    int* co = (int*)(sInv + 32);  // [D + 1] column offsets of L's storage
    float* L = {"(float*)(co + " + str(D + 1) + ")" if USE_SMEM else "&Lg.data[(size_t)world * " + str(NNZ) + "]"};
    // Dense column buffers of the whole-block updates: x .. sD while factoring (or their own region).
    float* wbuf = {"x" if WB_IN_VEC else "(float*)(co + " + str(D + 1) + ") + " + (str(NNZ) if USE_SMEM else "0")};
    float* dK = &kdiag.data[(size_t)world * {D}];  // [D] diagonal of P K P^T before the factor
#if DS_TIMING
    unsigned long long t0, t1, t2, t3;
#endif
#if DS_TIMING
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
#endif
    const size_t wrow = (size_t)world * {M_D};
    float* Jb = &Jw.data[(size_t)world * {KL * MAXR * KJ}];
    float* Q = &qrow.data[(size_t)world * {KL * MAXR}];
    float* SW = &swrow.data[(size_t)world * {KL * MAXR}];
    const float* Hw = &Ha.data[(size_t)world * {D * NA}];
    const int* dofi = &world_dof_indices.data[(size_t)world * {D}];
    const int kbase = world_closure_start.data[world];
    for (int i = tid; i <= {D}; i += {NT}) co[i] = col_off.data[i];
    const int* ri = rowidx.data;
    const int* sn = sn_info.data;
    int dr[{DZ}], dc[{DZ}];  // this thread's entries of the 32 x 32 lower triangle (528 in all)
    #pragma unroll
    for (int z = 0; z < {DZ}; z++) {{
        const int e = tid + z * {NT};
        int r = (int)((sqrtf(8.0f * e + 1.0f) - 1.0f) * 0.5f);
        while (r * (r + 1) / 2 > e) r--;
        while ((r + 1) * (r + 2) / 2 <= e) r++;
        dr[z] = e < 528 ? r : 32;
        dc[z] = e < 528 ? e - r * (r + 1) / 2 : 0;
    }}
    __syncthreads();

    // 1. Rows: weights, bias, r0 = J v_hat + b; rows scaled by sqrt(w) in place.
    for (int kl = warp; kl < {KL}; kl += {NW}) {{
        const int k = kbase + kl;
        const int slot = connect_slot.data[k];
        const bool valid = slot >= 0 && geom_closure.data[(size_t)k * {CF} + 7] != 0.0f;
        const int rows = valid ? rows_local.data[kl] : 0;
        const int ns = sup_count.data[kl];
        float* Jk = Jb + (size_t)kl * {MAXR * KJ};
        float vh[{SL}], hd[{SL}], q0[{SL}];
        #pragma unroll
        for (int sl = 0; sl < {SL}; sl++) {{
            const int a = lane + 32 * sl;
            vh[sl] = 0.0f; hd[sl] = 0.0f; q0[sl] = 0.0f;
            if (a < ns) {{
                const int d = sup_dof.data[kl * {KJ} + a];
                const int gd = dofi[d];
                hd[sl] = Hw[d * {NA}];
                if (gd >= 0) {{
                    vh[sl] = v_out.data[gd];
                    if (bias_mode == 1) q0[sl] = qd0.data[gd];
                }}
            }}
        }}
        for (int r = 0; r < {MAXR}; r++) {{
            float jr[{SL}];
            float jv = 0.0f, js = 0.0f, j0 = 0.0f;
            #pragma unroll
            for (int sl = 0; sl < {SL}; sl++) {{
                const int a = lane + 32 * sl;
                jr[sl] = a < ns ? Jk[r * {KJ} + a] : 0.0f;
                jv += jr[sl] * vh[sl];
                if (hd[sl] > 0.0f) js += jr[sl] * jr[sl] / hd[sl];
                j0 += jr[sl] * q0[sl];
            }}
            {wsum("jv")}
            {wsum("js")}
            {wsum("j0")}
            float sw = 0.0f, q = 0.0f;
            if (r < rows) {{
                float b = rhs.data[wrow + slot + r];
                float e = eps;
                if (bias_mode == 1) {{
                    const float f = 1.0f + h_dt * spring_b + h_dt * h_dt * spring_k;
                    b = -target_velocity.data[wrow + slot + r] + (h_dt * spring_k * phi.data[wrow + slot + r] - j0) / f;
                    e = eps / f;
                }}
                const float w = js > 0.0f ? 1.0f / (e * js) : 0.0f;
                sw = sqrtf(w);
                q = sw * (jv + b);
            }}
            #pragma unroll
            for (int sl = 0; sl < {SL}; sl++) {{
                const int a = lane + 32 * sl;
                if (a < {KJ}) Jk[r * {KJ} + a] = jr[sl] * sw;
            }}
            if (lane == 0) {{ Q[kl * {MAXR} + r] = q; SW[kl * {MAXR} + r] = sw; }}
        }}
    }}
    __syncthreads();
#if DS_TIMING
    if (tid == 0 && world == 0) {{ unsigned long long tq; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tq)); timing.data[100] = (long long)(tq - t0); }}
#endif

    // Forward and backward solves with L (new order), in place on x; every thread of the block calls it.
    auto trisolve = [&]() {{
        // Forward L y = b: per supernode, gather the descendants' terms, then its own triangle.
        for (int lev = 0; lev < {NLEV}; lev++) {{
            const int l0 = lvl_start.data[lev], l1 = lvl_start.data[lev + 1];
            const bool whole = l1 - l0 <= {SOLVE_WHOLE};
            for (int li = l0 + (whole ? 0 : warp); li < l1; li += (whole ? 1 : {NW})) {{
                const int s = lvl_sn.data[li];
                const int c0 = sn[5 * s], w = sn[5 * s + 1];
                for (int tt = (whole ? warp : 0); tt < w; tt += (whole ? {NW} : 1)) {{
                    const int col = c0 + tt;
                    float acc = 0.0f;
                    const int e1 = row_split.data[col];
                    for (int e = row_ptr.data[col] + lane; e < e1; e += 32) acc += L[row_ent.data[e]] * x[row_col.data[e]];
                    {wsum("acc")}
                    if (lane == 0) x[col] -= acc;
                }}
                if (whole) __syncthreads(); else __syncwarp();
                for (int kb = 0; kb < w; kb += 32) {{
                    const int nb = min(32, w - kb);
                    if (!whole || warp == 0) {{
                        float xr = lane < nb ? x[c0 + kb + lane] : 0.0f;
                        for (int j = 0; j < nb; j++) {{
                            const int oj = co[c0 + kb + j] - j;
                            if (lane == j) xr /= L[oj + j];
                            const float xj = __shfl_sync(0xFFFFFFFF, xr, j);
                            if (lane > j && lane < nb) xr -= L[oj + lane] * xj;
                        }}
                        if (lane < nb) x[c0 + kb + lane] = xr;
                    }}
                    if (whole) __syncthreads(); else __syncwarp();
                    if (kb + nb < w) {{
                        const int first = kb + nb + (whole ? tid : lane);
                        for (int u = first; u < w; u += (whole ? {NT} : 32)) {{
                            float acc = 0.0f;
                            for (int j = 0; j < nb; j++) acc += L[co[c0 + kb + j] + u - (kb + j)] * x[c0 + kb + j];
                            x[c0 + u] -= acc;
                        }}
                        if (whole) __syncthreads(); else __syncwarp();
                    }}
                }}
            }}
            __syncthreads();
        }}
        // Backward L^T x = y: per supernode, gather the ancestors' terms, then its own triangle from the bottom.
        for (int lev = {NLEV} - 1; lev >= 0; lev--) {{
            const int l0 = lvl_start.data[lev], l1 = lvl_start.data[lev + 1];
            const bool whole = l1 - l0 <= {SOLVE_WHOLE};
            for (int li = l0 + (whole ? 0 : warp); li < l1; li += (whole ? 1 : {NW})) {{
                const int s = lvl_sn.data[li];
                const int c0 = sn[5 * s], w = sn[5 * s + 1], q = sn[5 * s + 2];
                const int rbase = co[c0] + w;  // the rows below the supernode, R_s[w:], as stored in column c0
                for (int tt = (whole ? warp : 0); tt < w; tt += (whole ? {NW} : 1)) {{
                    const int o = co[c0 + tt] + (w - tt);
                    float acc = 0.0f;
                    for (int e = lane; e < q - w; e += 32) acc += L[o + e] * x[ri[rbase + e]];
                    {wsum("acc")}
                    if (lane == 0) x[c0 + tt] -= acc;
                }}
                if (whole) __syncthreads(); else __syncwarp();
                for (int kb = ((w - 1) / 32) * 32; kb >= 0; kb -= 32) {{
                    const int nb = min(32, w - kb);
                    if (!whole || warp == 0) {{
                        float xr = lane < nb ? x[c0 + kb + lane] : 0.0f;
                        const int ol = co[c0 + kb + (lane < nb ? lane : 0)] - (lane < nb ? lane : 0);
                        for (int j = nb - 1; j >= 0; j--) {{
                            if (lane == j) xr /= L[ol + j];
                            const float xj = __shfl_sync(0xFFFFFFFF, xr, j);
                            if (lane < j) xr -= L[ol + j] * xj;
                        }}
                        if (lane < nb) x[c0 + kb + lane] = xr;
                    }}
                    if (whole) __syncthreads(); else __syncwarp();
                    if (kb > 0) {{
                        const int first = whole ? tid : lane;
                        for (int t = first; t < kb; t += (whole ? {NT} : 32)) {{
                            float acc = 0.0f;
                            const int obase = co[c0 + t] - t;
                            for (int j = 0; j < nb; j++) acc += L[obase + kb + j] * x[c0 + kb + j];
                            x[c0 + t] -= acc;
                        }}
                        if (whole) __syncthreads(); else __syncwarp();
                    }}
                }}
            }}
            __syncthreads();
        }}
    }};
    const int nsolve = iterations > 0 ? iterations : 1;
    // 2. g0, then the assembly of P K P^T into L's storage and its factor (3.). Float32 cannot factor a nearly
    //    singular K (such as a scissor linkage at its flat, fully extended pose, whose opening mode leaves pivots of
    //    a few ulp of K_jj): a world whose factor meets a pivot at or below pivot_floor * K_jj is assembled again with
    //    pivot_shift * K_jj added to the diagonal and factored once more. The refinements then carry the same shift
    //    in their proximal term, so it leaves their fixed point unchanged.
    for (int i = tid; i < {D}; i += {NT}) {{
        float s = 0.0f;
        const int c1 = g_ptr.data[i + 1];
        for (int c = g_ptr.data[i]; c < c1; c++) {{
            const int code = g_list.data[c];
            const int k = code >> 6, a = code & 63;
            #pragma unroll
            for (int r = 0; r < {MAXR}; r++) s += Jb[((size_t)k * {MAXR} + r) * {KJ} + a] * Q[k * {MAXR} + r];
        }}
        g[i] = -s;
        sm[i] = 0.0f;
    }}
    bool fail = false, shifted = false;  // this thread met a pivot at the floor; the shifted pass ran
    for (int pass = 0; pass < 2; pass++) {{
    {{
        // Record per entry: (H index or -1, first two contributions, (start << 8) | count); two entries in flight.
        const int4* arec = (const int4*)asm_rec.data;
        auto contrib = [&](int code) -> float {{
            const float* Jk = Jb + (size_t)(code >> 12) * {MAXR * KJ};
            const int a = (code >> 6) & 63, b = code & 63;
            float v = 0.0f;
            #pragma unroll
            for (int r = 0; r < {MAXR}; r++) v += Jk[r * {KJ} + a] * Jk[r * {KJ} + b];
            return v;
        }};
        for (int e0 = tid; e0 < {NNZ}; e0 += 2 * {NT}) {{
            const int e1 = e0 + {NT};
            const int4 ra = arec[e0];
            const int4 rb = e1 < {NNZ} ? arec[e1] : make_int4(-1, 0, 0, 0);
            const int na = ra.w & 255, nb2 = rb.w & 255;
            float va = ra.x >= 0 ? Hw[ra.x] : 0.0f;
            float vb = rb.x >= 0 ? Hw[rb.x] : 0.0f;
            if (na > 0) va += contrib(ra.y);
            if (nb2 > 0) vb += contrib(rb.y);
            if (na > 1) va += contrib(ra.z);
            if (nb2 > 1) vb += contrib(rb.z);
            for (int c = 2; c < na; c++) va += contrib(asm_list.data[(ra.w >> 8) + c]);
            for (int c = 2; c < nb2; c++) vb += contrib(asm_list.data[(rb.w >> 8) + c]);
            L[e0] = va;
            if (e1 < {NNZ}) L[e1] = vb;
        }}
    }}
    __syncthreads();
    if (pass == 0) {{
        for (int i = tid; i < {D}; i += {NT}) dK[i] = L[co[i]];
    }} else {{
        for (int i = tid; i < {D}; i += {NT}) L[co[i]] += pivot_shift * dK[i];
    }}
    __syncthreads();
#if DS_TIMING
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
#endif

    // 3. Left-looking supernodal Cholesky, one height level of the supernodal elimination tree at a time.
    //    A level that is one wide supernode (such as the dense root separator) runs with the whole block: a dense
    //    update from its descendants' columns, then panels of 32. Other levels spread their (supernode, column)
    //    update tasks over the warps, then factor each supernode within a warp.
    for (int lev = 0; lev < {NLEV}; lev++) {{
        const int l0 = lvl_start.data[lev], l1 = lvl_start.data[lev + 1];
        const bool whole = l1 - l0 == 1 && sn[5 * lvl_sn.data[l0] + 1] >= {WHOLE_W};
        if (!whole) {{
            // Updates: (supernode, column) tasks of the level spread over all warps; then a warp per supernode
            // factors its columns.
            int task = 0;
            for (int li = l0; li < l1; li++) {{
                const int s = lvl_sn.data[li];
                const int c0 = sn[5 * s], w = sn[5 * s + 1];
                for (int tc = 0; tc < w; tc++, task++) {{
                    if (task % {NW} != warp) continue;
                    const int col = c0 + tc;
                    const int obase = co[col] - tc;
                    const int i0 = ct_ptr.data[col], i1 = ct_ptr.data[col + 1];
                const int4* recs = (const int4*)ct_rec.data;
                for (int ib = i0; ib < i1; ib += 32) {{
                    const int nit = min(32, i1 - ib);
                    const int4 mine = lane < nit ? recs[ib + lane] : make_int4(0, 0, 0, 0);
                    // rel of item t (first chunk), two items in flight.
                    auto first_rel = [&](int t) -> int {{
                        const int z = __shfl_sync(0xFFFFFFFF, mine.z, t), pjt = __shfl_sync(0xFFFFFFFF, mine.w, t);
                        const int qt = __shfl_sync(0xFFFFFFFF, mine.y, t) >> 16;
                        return (t < nit && pjt + lane < qt) ? rel.data[z + pjt + lane] : 0;
                    }};
                    int rl0 = first_rel(0);
                    int rl1 = nit > 1 ? first_rel(1) : 0;
                    for (int t = 0; t < nit; t++) {{
                        const int rl2 = t + 2 < nit ? first_rel(t + 2) : 0;
                        const int c0d = __shfl_sync(0xFFFFFFFF, mine.x, t);
                        const int wq = __shfl_sync(0xFFFFFFFF, mine.y, t);
                        const int rb = __shfl_sync(0xFFFFFFFF, mine.z, t);
                        const int pj = __shfl_sync(0xFFFFFFFF, mine.w, t);
                        const int wd = wq & 0xFFFF, qd = wq >> 16;
                        for (int pb = pj; pb < qd; pb += 32) {{
                            const int pi = pb + lane;
                            const bool act = pi < qd;
                            const int tgt = act ? obase + (pb == pj ? rl0 : rel.data[rb + pi]) : 0;
                            float acc = 0.0f;
                            for (int cb = 0; cb < wd; cb += 32) {{
                                const int myoc = cb + lane < wd ? co[c0d + cb + lane] - (cb + lane) : 0;
                                const int nc = min(32, wd - cb);
                                for (int c = 0; c < nc; c++) {{
                                    const int oc = __shfl_sync(0xFFFFFFFF, myoc, c);
                                    acc += L[oc + (act ? pi : pj)] * L[oc + pj];
                                }}
                            }}
                            if (act) L[tgt] -= acc;
                        }}
                        rl0 = rl1;
                        rl1 = rl2;
                    }}
                }}
                }}
            }}
            __syncthreads();
            for (int li = l0 + warp; li < l1; li += {NW}) {{
                const int s = lvl_sn.data[li];
                const int c0 = sn[5 * s], w = sn[5 * s + 1], q = sn[5 * s + 2];
                float dkl = 0.0f;  // K_jj of 32 columns at a time, one per lane
                for (int tt = 0; tt < w; tt++) {{
                    const int o = co[c0 + tt];
                    if ((tt & 31) == 0) dkl = tt + lane < w ? dK[c0 + tt + lane] : 0.0f;
                    // A pivot at or below pivot_floor * K_jj has lost its digits to float32 rounding: flag the world
                    // for the shifted pass (count it after the shift) and keep the factor finite with K_jj.
                    const float kj = __shfl_sync(0xFFFFFFFF, dkl, tt & 31);
                    float piv = L[o];
                    if (!(piv > pivot_floor * kj)) {{
                        if (pass) {{ if (lane == 0) atomicAdd(&status.data[2], 1); }} else fail = true;
                        piv = kj > 0.0f ? kj : 1.0f;
                    }}
                    const float dg = sqrtf(piv);
                    const float id = 1.0f / dg;
                    __syncwarp();
                    if (lane == 0) L[o] = dg;
                    for (int u = tt + 1 + lane; u < q; u += 32) L[o + u - tt] *= id;
                    __syncwarp();
                    for (int t2 = tt + 1; t2 < w; t2++) {{
                        const float f = L[o + t2 - tt];
                        const int o2 = co[c0 + t2] - t2;
                        for (int u = t2 + lane; u < q; u += 32) L[o2 + u] -= L[o + u - tt] * f;
                    }}
                    __syncwarp();
                }}
            }}
            __syncthreads();
#if DS_TIMING
            if (tid == 0 && world == 0) {{ unsigned long long tq; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tq)); timing.data[5 + 2 * lev] = (long long)tq; }}
#endif
            continue;
        }}
        {{
            const int li = l0;
            const int s = lvl_sn.data[li];
            const int c0 = sn[5 * s], w = sn[5 * s + 1], q = sn[5 * s + 2];
            {{
                // Dense update: each descendant column's part on R_s is scattered into a dense q-vector
                // (three rotating buffers of BC columns), every thread keeps 4 x 4 tiles of the trapezoid.
                const int nct = (w + 3) >> 2, nrt = (q + 3) >> 2;
                int tct[{TPT}], trt[{TPT}];
                #pragma unroll
                for (int z = 0; z < {TPT}; z++) {{
                    int idx = tid + z * {NT};
                    int ct = 0;
                    while (ct < nct && idx >= nrt - ct) {{ idx -= nrt - ct; ct++; }}
                    tct[z] = ct < nct ? ct : -1;
                    trt[z] = ct < nct ? ct + idx : 0;
                }}
                float acc[{TPT}][16];
                #pragma unroll
                for (int z = 0; z < {TPT}; z++)
                    #pragma unroll
                    for (int k = 0; k < 16; k++) acc[z][k] = 0.0f;
                const int s0 = sc_ptr.data[s], ncols = sc_ptr.data[s + 1] - s0;
                const int nbat = (ncols + {BC} - 1) / {BC};
                const int4* srec = (const int4*)sc_rec.data + s0;
                // Scatter slot of this thread: column my_jb of each batch, rows p0 + my_po (+ SLOT ...).
                const int my_jb = tid / {SLOT}, my_po = tid % {SLOT};
                auto buf = [&](int b) -> float* {{ return wbuf + (size_t)(b % 3) * {BC} * q; }};
                auto zero = [&](int b) {{ float* B = buf(b); for (int i = tid; i < {BC} * q; i += {NT}) B[i] = 0.0f; }};
                auto rec_of = [&](int b) -> int4 {{
                    const int jj = b * {BC} + my_jb;
                    return (b < nbat && my_jb < {BC} && jj < ncols) ? srec[jj] : make_int4(0, 0, 0, 0);
                }};
                auto rel_of = [&](int4 r) -> int {{ return my_po + r.y < r.z ? rel.data[r.w + r.y + my_po] : -1; }};
                auto scatter = [&](int b, int4 r, int rv) {{
                    if (my_jb >= {BC}) return;
                    float* B = buf(b) + my_jb * q;
                    if (rv >= 0) B[rv] = L[r.x + r.y + my_po];
                    for (int p = r.y + my_po + {SLOT}; p < r.z; p += {SLOT}) B[rel.data[r.w + p]] = L[r.x + p];
                }};
                if (nbat > 0) {{
                    int4 r1 = rec_of(0), r2 = rec_of(1), r3 = rec_of(2);
                    int v1 = rel_of(r1), v2 = rel_of(r2);
                    zero(0);
                    if (nbat > 1) zero(1);
                    __syncthreads();
                    scatter(0, r1, v1);
                    __syncthreads();
                    r1 = r2; v1 = v2; r2 = r3;
                    for (int b = 0; b < nbat; b++) {{
                        const int4 r4 = rec_of(b + 3);
                        const int v3 = rel_of(r2);
                        const float* B = buf(b);
                        const int nj = min({BC}, ncols - b * {BC});
                        #pragma unroll
                        for (int z = 0; z < {TPT}; z++) {{
                            if (tct[z] < 0) continue;
                            const int tb = 4 * tct[z], ub = 4 * trt[z];
                            for (int jb = 0; jb < nj; jb++) {{
                                const float* col = B + jb * q;
                                float vu[4], vt[4];
                                #pragma unroll
                                for (int k = 0; k < 4; k++) {{ vu[k] = ub + k < q ? col[ub + k] : 0.0f; vt[k] = tb + k < q ? col[tb + k] : 0.0f; }}
                                #pragma unroll
                                for (int a = 0; a < 4; a++)
                                    #pragma unroll
                                    for (int k = 0; k < 4; k++) acc[z][a * 4 + k] += vu[a] * vt[k];
                            }}
                        }}
                        if (b + 1 < nbat) scatter(b + 1, r1, v1);
                        if (b + 2 < nbat) zero(b + 2);
                        __syncthreads();
                        r1 = r2; v1 = v3; r2 = r4;
                    }}
                    #pragma unroll
                    for (int z = 0; z < {TPT}; z++) {{
                        if (tct[z] < 0) continue;
                        const int tb = 4 * tct[z], ub = 4 * trt[z];
                        #pragma unroll
                        for (int k = 0; k < 4; k++) {{
                            const int t = tb + k;
                            if (t >= w) continue;
                            const int ob = co[c0 + t] - t;
                            #pragma unroll
                            for (int a = 0; a < 4; a++) {{
                                const int u = ub + a;
                                if (u < q && u >= t) L[ob + u] -= acc[z][a * 4 + k];
                            }}
                        }}
                    }}
                }}
            }}
            __syncthreads();
#if DS_TIMING
            if (tid == 0 && world == 0) {{ unsigned long long tq; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tq)); timing.data[4 + 2 * lev] = (long long)tq; }}
#endif
            // Whole-block supernode: right-looking panels of 32 columns.
            for (int k0 = 0; k0 < w; k0 += 32) {{
                const int nb = min(32, w - k0);
                // Diagonal block: right-looking rank-1 steps on an unscaled copy, the whole block (528 entries).
                for (int e = tid; e < 528; e += {NT}) {{
                    const int r = dr[e / {NT}], c = dc[e / {NT}];
                    if (r < nb) sD[r * 33 + c] = L[co[c0 + k0 + c] + r - c];
                }}
                if (tid < nb) sInv[tid] = dK[c0 + k0 + tid];  // the panel's K_jj until sInv takes 1 / L_jj below
                __syncthreads();
                for (int j = 0; j < nb; j++) {{
                    // The same pivot test as below, so the diagonal block's updates and L agree.
                    const float kj = sInv[j];
                    float pv = sD[j * 33 + j];
                    if (!(pv > pivot_floor * kj)) pv = kj > 0.0f ? kj : 1.0f;
                    const float ip = 1.0f / pv;
                    #pragma unroll
                    for (int z = 0; z < {DZ}; z++) {{
                        const int r = dr[z], c = dc[z];
                        if (c > j && r < nb) sD[r * 33 + c] -= sD[r * 33 + j] * sD[c * 33 + j] * ip;
                    }}
                    __syncthreads();
                }}
                for (int e = tid; e < 528; e += {NT}) {{
                    const int r = dr[e / {NT}], c = dc[e / {NT}];
                    if (r < nb) {{
                        const float kj = sInv[c];
                        float pv = sD[c * 33 + c];
                        if (!(pv > pivot_floor * kj)) {{
                            if (r == c) {{ if (pass) atomicAdd(&status.data[2], 1); else fail = true; }}
                            pv = kj > 0.0f ? kj : 1.0f;
                        }}
                        const float dg = sqrtf(pv);
                        const float v = r == c ? dg : sD[r * 33 + c] / dg;
                        L[co[c0 + k0 + c] + r - c] = v;
                    }}
                }}
                __syncthreads();
                for (int e = tid; e < 528; e += {NT}) {{
                    const int r = dr[e / {NT}], c = dc[e / {NT}];
                    if (r < nb) sD[r * 33 + c] = L[co[c0 + k0 + c] + r - c];
                    if (r == c && r < nb) sInv[r] = 1.0f / L[co[c0 + k0 + c]];
                }}
                __syncthreads();
#if DS_TIMING
                if (tid == 0 && world == 0 && w >= 64) {{ unsigned long long tq; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tq)); timing.data[110 + 3 * (k0 / 32) + 0] = (long long)tq; }}
#endif
                // Panel rows below the diagonal block: x L_kk^T = row, one row per thread in registers.
                for (int u = k0 + nb + tid; u < q; u += {NT}) {{
                    float xr[32];
                    #pragma unroll
                    for (int j = 0; j < 32; j++) xr[j] = j < nb ? L[co[c0 + k0 + j] + u - (k0 + j)] : 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 32; j++) {{
                        if (j < nb) {{
                            float a0 = xr[j], a1 = 0.0f;
                            #pragma unroll
                            for (int l = 0; l < j; l += 2) {{
                                a0 -= xr[l] * sD[j * 33 + l];
                                if (l + 1 < j) a1 -= xr[l + 1] * sD[j * 33 + l + 1];
                            }}
                            xr[j] = (a0 + a1) * sInv[j];
                        }}
                    }}
                    #pragma unroll
                    for (int j = 0; j < 32; j++) if (j < nb) L[co[c0 + k0 + j] + u - (k0 + j)] = xr[j];
                }}
                __syncthreads();
#if DS_TIMING
                if (tid == 0 && world == 0 && w >= 64) {{ unsigned long long tq; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tq)); timing.data[110 + 3 * (k0 / 32) + 1] = (long long)tq; }}
#endif
                // Trailing update of the supernode's remaining columns: 4 x 4 register tiles.
                {{
                    const int cb0 = k0 + nb;
                    const int nct = (w - cb0 + 3) >> 2, nrt = (q - cb0 + 3) >> 2;
                    for (int idx = tid; idx < nct * nrt; idx += {NT}) {{
                        const int ct = idx / nrt, rt = idx - ct * nrt;
                        if (rt < ct) continue;
                        const int tcb = cb0 + 4 * ct, ub = cb0 + 4 * rt;
                        int tci[4], ui[4];
                        #pragma unroll
                        for (int z = 0; z < 4; z++) {{ tci[z] = min(tcb + z, w - 1); ui[z] = min(ub + z, q - 1); }}
                        float acc[4][4];
                        #pragma unroll
                        for (int a = 0; a < 4; a++)
                            #pragma unroll
                            for (int b = 0; b < 4; b++) acc[a][b] = 0.0f;
                        for (int c = 0; c < nb; c++) {{
                            const int oc = co[c0 + k0 + c] - (k0 + c);
                            float vu[4], vt[4];
                            #pragma unroll
                            for (int z = 0; z < 4; z++) {{ vu[z] = L[oc + ui[z]]; vt[z] = L[oc + tci[z]]; }}
                            #pragma unroll
                            for (int a = 0; a < 4; a++)
                                #pragma unroll
                                for (int b = 0; b < 4; b++) acc[a][b] += vu[a] * vt[b];
                        }}
                        #pragma unroll
                        for (int b = 0; b < 4; b++) {{
                            const int tc = tcb + b;
                            if (tc >= w) continue;
                            const int ob = co[c0 + tc] - tc;
                            #pragma unroll
                            for (int a = 0; a < 4; a++) {{
                                const int u = ub + a;
                                if (u < q && u >= tc) L[ob + u] -= acc[a][b];
                            }}
                        }}
                    }}
                }}
                __syncthreads();
#if DS_TIMING
                if (tid == 0 && world == 0 && w >= 64) {{ unsigned long long tq; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tq)); timing.data[110 + 3 * (k0 / 32) + 2] = (long long)tq; }}
#endif
            }}
        }}
        __syncthreads();
#if DS_TIMING
        if (tid == 0 && world == 0) {{ unsigned long long tq; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tq)); timing.data[5 + 2 * lev] = (long long)tq; }}
#endif
    }}
    const bool any_fail = __syncthreads_or(fail) != 0;
    if (pass == 1) {{ shifted = true; break; }}
    if (!any_fail) break;
    if (tid == 0) atomicAdd(&status.data[0], 1);
    }}
#if DS_TIMING
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t2));
#endif

    // 4. Solves: the first gives the regularized solution, each further one is a primal refinement.
    for (int i = tid; i < {D}; i += {NT}) {{ x[i] = g[i]; sm[i] = 0.0f; }}
    __syncthreads();
    for (int it = 0; it < nsolve; it++) {{
        if (it > 0) {{
            for (int i = tid; i < {D}; i += {NT}) {{
                float s = shifted ? g[i] + pivot_shift * dK[i] * x[i] : g[i];
                const int c1 = h_ptr.data[i + 1];
                for (int c = h_ptr.data[i]; c < c1; c++) s += Hw[h_list.data[2 * c]] * x[h_list.data[2 * c + 1]];
                tv[i] = s;
            }}
            __syncthreads();
            for (int i = tid; i < {D}; i += {NT}) x[i] = tv[i];
            __syncthreads();
        }}
        trisolve();
        for (int i = tid; i < {D}; i += {NT}) sm[i] += x[i];
        __syncthreads();
    }}

    // 5. Velocity and impulses lam = -W (k r0 + J sum_k d_k).
    for (int i = tid; i < {D}; i += {NT}) {{
        const int gd = dofi[perm.data[i]];
        if (gd >= 0) v_out.data[gd] += x[i];
    }}
    for (int kl = warp; kl < {KL}; kl += {NW}) {{
        const int k = kbase + kl;
        const int slot = connect_slot.data[k];
        const bool valid = slot >= 0 && geom_closure.data[(size_t)k * {CF} + 7] != 0.0f;
        if (!valid) continue;
        const int rows = rows_local.data[kl];
        const int ns = sup_count.data[kl];
        const float* Jk = Jb + (size_t)kl * {MAXR * KJ};
        float sv[{SL}];
        #pragma unroll
        for (int sl = 0; sl < {SL}; sl++) {{
            const int a = lane + 32 * sl;
            sv[sl] = a < ns ? sm[iperm.data[sup_dof.data[kl * {KJ} + a]]] : 0.0f;
        }}
        for (int r = 0; r < rows; r++) {{
            float dot = 0.0f;
            #pragma unroll
            for (int sl = 0; sl < {SL}; sl++) {{
                const int a = lane + 32 * sl;
                if (a < ns) dot += Jk[r * {KJ} + a] * sv[sl];
            }}
            {wsum("dot")}
            if (lane == 0)
                impulses.data[wrow + slot + r] = -SW[kl * {MAXR} + r] * ((float)nsolve * Q[kl * {MAXR} + r] + dot);
        }}
    }}
{factored_diag}
#if DS_TIMING
    unsigned long long tc;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tc));
#endif
{contact_post}
#if DS_TIMING
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t3));
    if (tid == 0 && world > 0) {{
        timing.data[world * 4 + 0] = (long long)(t1 - t0);
        timing.data[world * 4 + 1] = (long long)(t2 - t1);
        timing.data[world * 4 + 2] = (long long)(t3 - t2);
        timing.data[world * 4 + 3] = (long long)(t3 - tc);  // contact responses
    }}
    if (tid == 0 && world == 0) {{
        timing.data[0] = (long long)(t1 - t0);
        timing.data[1] = (long long)(t2 - t1);
        timing.data[2] = (long long)(t3 - t2);
        timing.data[3] = (long long)t1;
    }}
#endif
#endif
"""
    if VPASS:
        snippet = velocity_pass_snippet(snippet, MAXR)

    @wp.func_native(snippet)
    def ds_solve_native(
        world: int,
        world_closure_start: wp.array[int],
        connect_slot: wp.array[int],
        geom_closure: wp.array2d[float],
        rows_local: wp.array[int],
        sup_count: wp.array[int],
        sup_dof: wp.array[int],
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
        perm: wp.array[int],
        iperm: wp.array[int],
        col_off: wp.array[int],
        rowidx: wp.array[int],
        sn_info: wp.array[int],
        lvl_sn: wp.array[int],
        lvl_start: wp.array[int],
        pairs: wp.array[int],
        rel: wp.array[int],
        row_ptr: wp.array[int],
        row_ent: wp.array[int],
        row_col: wp.array[int],
        hidx: wp.array[int],
        asm_ptr: wp.array[int],
        asm_list: wp.array[int],
        asm_rec: wp.array[int],
        g_ptr: wp.array[int],
        g_list: wp.array[int],
        h_ptr: wp.array[int],
        h_list: wp.array[int],
        ct_ptr: wp.array[int],
        ct_rec: wp.array[int],
        row_split: wp.array[int],
        sc_ptr: wp.array[int],
        sc_list: wp.array[int],
        sc_rec: wp.array[int],
        Jw: wp.array2d[float],
        qrow: wp.array2d[float],
        swrow: wp.array2d[float],
        Lg: wp.array2d[float],
        kdiag: wp.array2d[float],
        status: wp.array[int],
        timing: wp.array[wp.int64],
        constraint_count: wp.array[int],
        row_type: wp.array2d[int],
        row_parent: wp.array2d[int],
        row_mu: wp.array2d[float],
        Jg: wp.array3d[float],
        Yg: wp.array3d[float],
        cbase: wp.array[int],
        chead: wp.array2d[int],
        cdiag: wp.array2d[float],
        ancestors: wp.array[int],
        na_arr: wp.array[int],
        Zg: wp.array3d[float],
        v_out: wp.array[float],
        impulses: wp.array2d[float],
    ): ...

    def ds_solve(
        world_closure_start: wp.array[int],
        connect_slot: wp.array[int],
        geom_closure: wp.array2d[float],
        rows_local: wp.array[int],
        sup_count: wp.array[int],
        sup_dof: wp.array[int],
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
        perm: wp.array[int],
        iperm: wp.array[int],
        col_off: wp.array[int],
        rowidx: wp.array[int],
        sn_info: wp.array[int],
        lvl_sn: wp.array[int],
        lvl_start: wp.array[int],
        pairs: wp.array[int],
        rel: wp.array[int],
        row_ptr: wp.array[int],
        row_ent: wp.array[int],
        row_col: wp.array[int],
        hidx: wp.array[int],
        asm_ptr: wp.array[int],
        asm_list: wp.array[int],
        asm_rec: wp.array[int],
        g_ptr: wp.array[int],
        g_list: wp.array[int],
        h_ptr: wp.array[int],
        h_list: wp.array[int],
        ct_ptr: wp.array[int],
        ct_rec: wp.array[int],
        row_split: wp.array[int],
        sc_ptr: wp.array[int],
        sc_list: wp.array[int],
        sc_rec: wp.array[int],
        Jw: wp.array2d[float],
        qrow: wp.array2d[float],
        swrow: wp.array2d[float],
        Lg: wp.array2d[float],
        kdiag: wp.array2d[float],
        status: wp.array[int],
        timing: wp.array[wp.int64],
        constraint_count: wp.array[int],
        row_type: wp.array2d[int],
        row_parent: wp.array2d[int],
        row_mu: wp.array2d[float],
        Jg: wp.array3d[float],
        Yg: wp.array3d[float],
        cbase: wp.array[int],
        chead: wp.array2d[int],
        cdiag: wp.array2d[float],
        ancestors: wp.array[int],
        na_arr: wp.array[int],
        Zg: wp.array3d[float],
        v_out: wp.array[float],
        impulses: wp.array2d[float],
    ):
        world, _lane = wp.tid()
        ds_solve_native(
            world,
            world_closure_start,
            connect_slot,
            geom_closure,
            rows_local,
            sup_count,
            sup_dof,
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
            perm,
            iperm,
            col_off,
            rowidx,
            sn_info,
            lvl_sn,
            lvl_start,
            pairs,
            rel,
            row_ptr,
            row_ent,
            row_col,
            hidx,
            asm_ptr,
            asm_list,
            asm_rec,
            g_ptr,
            g_list,
            h_ptr,
            h_list,
            ct_ptr,
            ct_rec,
            row_split,
            sc_ptr,
            sc_list,
            sc_rec,
            Jw,
            qrow,
            swrow,
            Lg,
            kdiag,
            status,
            timing,
            constraint_count,
            row_type,
            row_parent,
            row_mu,
            Jg,
            Yg,
            cbase,
            chead,
            cdiag,
            ancestors,
            na_arr,
            Zg,
            v_out,
            impulses,
        )

    name = (
        f"closure_ds_solve_{D}_{NNZ}_{KL}_{KJ}_{MAXR}_{'s' if USE_SMEM else 'g'}_{NT}_{BC}_c{CMODE}w{YW}"
        + (f"_cc{C}_{KS}_{SIDES}_r{YR}" if CMODE == 1 else "")
        + (f"_ref{REFINE}" if REFINE else "")
        + (f"_dw{DW}{'_mf' if MFAC else ''}{f'_wr{WROWS}' if WROWS else ''}" if CMODE == 2 else "")
        + ("_vp" if VPASS else "")
        + ("_t" if TIMING else "")
    )
    ds_solve.__name__ = name
    ds_solve.__qualname__ = name
    # One block per SM (shared memory bound), so the block may use the whole register file.
    k = wp.kernel(
        enable_backward=False,
        module="unique",
        module_options=WARP_DETERMINISM_OFF,
        cuda_max_registers=min(255, 65536 // NT),
    )(ds_solve)
    return k


def solve_smem_bytes(buf) -> int:
    return buf.smem_bytes


def launch_solve(
    solver,
    rhs: wp.array,
    iterations: int,
    dt: float,
    velocity_pass: bool = False,
    v_out: wp.array | None = None,
    impulses: wp.array | None = None,
) -> None:
    """Rows, assembly, factor, solves, velocity and impulses: one block per world.

    ``velocity_pass`` (``closure_direct_contacts="sweep"`` with ``velocity_iterations``, and the closure position
    projection): the closure solve of the velocity-only iterations (:func:`velocity_pass_snippet`), no responses.
    ``v_out`` and ``impulses`` default to the solver's.
    """
    v_out = solver._v_out if v_out is None else v_out
    impulses = solver._impulses if impulses is None else impulses
    buf = solver._closure_direct_sparse
    device = solver.model.device
    tau = solver._closure_direct_timeconst
    zeta = solver._closure_direct_dampratio
    spring_k = 1.0 / (tau * tau * zeta * zeta)
    spring_b = 2.0 / tau
    qd0 = solver._closure_direct_qd0 if solver._closure_direct_qd0 is not None else solver._v_out
    if buf.dense:
        from . import closure_direct_dense  # noqa: PLC0415

        closure_direct_dense.launch_solve(
            solver, rhs, iterations, dt, spring_k, spring_b, qd0, velocity_pass, v_out=v_out, impulses=impulses
        )
        return
    cmode = 0 if velocity_pass else buf.cmode
    kernel = _set_dynamic_smem(
        get_ds_solve_kernel(
            buf.D,
            buf.NNZ,
            buf.NLEV,
            buf.KL,
            buf.KJ,
            buf.MAXR,
            buf.NA,
            buf.M_D,
            buf.smem_L,
            buf.threads,
            buf.QW,
            buf.TILES,
            buf.BC,
            buf.wb_in_vec,
            buf.timing_enabled,
            cmode,
            buf.yw,
            buf.yoff,
            buf.C,
            buf.KS,
            buf.KZ,
            buf.sides,
            buf.yr,
            buf.refine if cmode else 0,
            buf.DW if cmode == 2 else 0,
            bool(cmode == 2 and buf.mimic_factor),
            (buf.M_D - buf.row_offset) if buf.row_offset and cmode == 2 else 0,
            velocity_pass,
        ),
        buf.smem_bytes,
    )
    # "sweep": the responses go to the world's regular rows (the mechanism block at art_off).
    rows_j, rows_y, rows_base = (
        (solver._J_world, solver._Y_world, buf.art_off) if buf.cmode == 2 else (buf.cJ, buf.cY, buf.cbase)
    )
    wp.launch_tiled(
        kernel,
        dim=[buf.W],
        inputs=[
            *buf.closure_tables(solver),
            buf.rows_local,
            buf.sup_count,
            buf.sup_dof,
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
            buf.t_perm,
            buf.t_iperm,
            buf.t_col_off,
            buf.t_rowidx,
            buf.t_sn,
            buf.t_lvl_sn,
            buf.t_lvl_start,
            buf.t_pairs,
            buf.t_rel,
            buf.t_row_ptr,
            buf.t_row_ent,
            buf.t_row_col,
            buf.t_hidx,
            buf.t_asm_ptr,
            buf.t_asm_list,
            buf.t_asm_rec,
            buf.t_g_ptr,
            buf.t_g_list,
            buf.t_h_ptr,
            buf.t_h_list,
            buf.t_ct_ptr,
            buf.t_ct_rec,
            buf.t_row_split,
            buf.t_sc_ptr,
            buf.t_sc_list,
            buf.t_sc_rec,
            buf.Jw,
            buf.qrow,
            buf.swrow,
            buf.Lg,
            buf.kdiag,
            buf.status,
            buf.timing,
            solver._constraint_count,
            solver._row_type,
            solver._row_parent,
            solver._row_mu,
            rows_j,
            rows_y,
            rows_base,
            buf.chead,
            solver._diag,
            buf.ancestors_flat,
            buf.na,
            buf.cZ,
        ],
        outputs=[v_out, impulses],
        block_dim=buf.threads,
        device=device,
    )


@wp.kernel
def ds_closure_position_error(
    art_to_world: wp.array[int],
    connect_slot: wp.array[int],
    connect_art: wp.array[int],
    connect_joint: wp.array[int],
    connect_body_p: wp.array[int],
    connect_body_c: wp.array[int],
    connect_rows: wp.array[int],
    connect_parent_prescribed: wp.array[int],
    joint_axis: wp.array[wp.vec3],
    joint_qd_start: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    body_q: wp.array[wp.transform],
    body_rel_t: wp.array[wp.vec3],
    articulation_ref_t: wp.array[wp.vec3],
    geom_closure: wp.array2d[float],
    connect_row_dir: wp.array2d[wp.vec3],
    connect_row_inv_norm: wp.array2d[float],
    # outputs
    rhs: wp.array2d[float],
):
    """Position error of every closure row at ``body_q``, along the row directions and normalization of the step.

    Same gap and rotation errors as :func:`ds_connect_geometry`, projected onto the rows the step factored, so the
    position projection reuses their ``K`` and weights; the normalized error is clamped as the rows clamp ``phi``.
    """
    tid = wp.tid()
    k = tid // CONNECT_MAX_ROWS
    r = tid - k * CONNECT_MAX_ROWS
    if r >= connect_rows[k]:
        return
    slot = connect_slot[k]
    if slot < 0 or geom_closure[k, 7] == 0.0:
        return
    world = art_to_world[connect_art[k]]
    inv = connect_row_inv_norm[k, r]
    if inv == 0.0:
        rhs[world, slot + r] = 0.0
        return
    body_p = connect_body_p[k]
    body_c = connect_body_c[k]
    joint = connect_joint[k]
    err = wp.vec3(0.0, 0.0, 0.0)
    if r < 3:
        art = connect_art[k]
        big_a, small_a = _closure_anchor_parts(
            art,
            body_p,
            connect_parent_prescribed[k] == 0,
            wp.transform_get_translation(joint_X_p[joint]),
            body_q,
            body_rel_t,
            articulation_ref_t,
        )
        big_b, small_b = _closure_anchor_parts(
            art, body_c, True, wp.transform_get_translation(joint_X_c[joint]), body_q, body_rel_t, articulation_ref_t
        )
        err = (big_a - big_b) + (small_a - small_b)
    elif connect_rows[k] == 5:
        a_p, a_c, _e1, _e2 = _connect_hinge_frame(
            body_p, body_c, joint, joint_axis[joint_qd_start[joint]], joint_X_p, joint_X_c, body_q
        )
        err = wp.cross(a_c, a_p)
        if wp.dot(a_c, a_p) < 0.0:
            err = -err
    else:
        err = _connect_weld_rotation(body_p, body_c, joint, joint_X_p, joint_X_c, body_q)
    phi = inv * wp.dot(connect_row_dir[k, r], err)
    rhs[world, slot + r] = wp.clamp(phi, -CONNECT_PHI_MAX, CONNECT_PHI_MAX)


@wp.kernel
def apply_closure_position_correction(
    joint_type: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    kinematic_joint_mask: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    body_com: wp.array[wp.vec3],
    joint_X_c: wp.array[wp.transform],
    joint_active: wp.array[int],
    joint_q_prev: wp.array[float],
    zero_qd: wp.array[float],
    dq: wp.array[float],
    # outputs
    joint_q: wp.array[float],
    qd_scratch: wp.array[float],
):
    """Move each joint by the generalized displacement ``dq`` as one unit-time step of the integrator.

    A joint with no displacement keeps its coordinates bit for bit.
    """
    j = wp.tid()
    if joint_active[j] == 0 or kinematic_joint_mask[j] != 0:
        return
    d0 = joint_qd_start[j]
    d1 = joint_qd_start[j + 1]
    moved = int(0)
    for d in range(d0, d1):
        if dq[d] != 0.0:
            moved = 1
    if moved == 0:
        return
    jcalc_integrate(
        joint_type[j],
        joint_child[j],
        body_com,
        joint_X_c[j],
        joint_q_prev,
        zero_qd,
        dq,
        joint_q_start[j],
        d0,
        joint_dof_dim[j, 0],
        joint_dof_dim[j, 1],
        1.0,
        0.0,
        0.0,
        joint_parent[j],
        joint_q,
        qd_scratch,
    )


class ClosurePositionProjection:
    """Scratch of the post-step closure position projection (``SolverSteel(closure_position_projection=True)``)."""

    def __init__(self, solver):
        model = solver.model
        self.rhs = wp.zeros_like(solver._phi)
        self.dq = wp.zeros_like(model.joint_qd)
        self.impulses = wp.zeros_like(solver._impulses)
        self.joint_q_prev = wp.zeros_like(model.joint_q)
        self.zero_qd = wp.zeros_like(model.joint_qd)
        self.qd_scratch = wp.zeros_like(model.joint_qd)


def launch_position_projection(solver, state_out) -> None:
    """Project ``state_out.joint_q`` onto the loop closures through the step's closure factor.

    Evaluates every closure row's position error ``phi`` at the integrated pose (forward kinematics of
    ``state_out``), solves ``K dq = -J^T W phi`` with the step's rows, weights and ``K = H + J^T W J`` (the solve of the
    velocity-only iterations, :func:`velocity_pass_snippet`), and moves the joints by ``dq``. ``dq`` approximates the
    mass-weighted projection ``-H^-1 J^T (J H^-1 J^T)^-1 phi``; joint velocities are left unchanged.
    """
    model = solver.model
    proj = solver._closure_projection
    solver._stage7_update_kinematics(state_out)
    solver._launch_body_relative_poses(state_out)
    wp.launch(
        ds_closure_position_error,
        dim=solver._connect_count * CONNECT_MAX_ROWS,
        inputs=[
            solver._art_to_world,
            solver._connect_slot,
            solver._connect_art,
            solver._connect_joint,
            solver._connect_body_p,
            solver._connect_body_c,
            solver._connect_rows,
            solver._connect_parent_prescribed,
            model.joint_axis,
            model.joint_qd_start,
            model.joint_X_p,
            model.joint_X_c,
            state_out.body_q,
            solver._body_rel_t,
            solver._articulation_ref_t,
            solver._closure_direct_sparse.geom_closure,
            solver._connect_row_dir,
            solver._connect_row_inv_norm,
        ],
        outputs=[proj.rhs],
        device=model.device,
    )
    proj.dq.zero_()
    launch_solve(
        solver,
        proj.rhs,
        max(1, solver._iterations),
        solver._closure_direct_dt,
        velocity_pass=True,
        v_out=proj.dq,
        impulses=proj.impulses,
    )
    wp.copy(proj.joint_q_prev, state_out.joint_q)
    wp.launch(
        apply_closure_position_correction,
        dim=model.joint_count,
        inputs=[
            model.joint_type,
            model.joint_parent,
            model.joint_child,
            model.joint_q_start,
            model.joint_qd_start,
            solver._kinematic_joint_mask,
            model.joint_dof_dim,
            model.body_com,
            model.joint_X_c,
            solver._dynamics_joint_active,
            proj.joint_q_prev,
            proj.zero_qd,
            proj.dq,
        ],
        outputs=[state_out.joint_q, proj.qd_scratch],
        device=model.device,
    )
