# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The impulse split that serial PGS sweeps select among redundant held rows (``redundant_split="sweep"``).

Where held rows are redundant, as the normal rows of four coplanar box corners, the complementarity conditions fix
the impulses only up to directions ``x`` with ``M x = 0``. Without friction such a direction applies no
generalized force and no gradient sees it. With sliding point friction it does: shifting load between the corners
moves each corner's friction bound, so the bodies' velocities depend on which split the solve picked. The implicit
adjoint then has to choose the split's derivative, and its minimum-norm or damped choice is not the forward's.

Let ``G`` be the active contact normal rows without compliance: a sweep sets each of them by
``w_i + (diag_i / omega) delta_i = 0`` from the velocities the earlier rows left. Let ``z`` span the left null space
of ``C[G, :]`` (equivalently of ``C[G, G]``, as ``z^T C_GG z = 0`` gives ``J_G^T z = 0``), so no impulse change
changes ``z^T w_G``. Summing the rows' updates with the weights ``z`` gives

    y^T delta = 0,    y^T = z^T (D + L)[G, :]

for every sweep, whatever the other rows (friction among them) do: ``D = diag / omega`` and ``L`` the entries of
``C`` toward rows the sweep updates before the row. Sticking friction rows would fit the same argument as 2x2
blocks, but a pair that slides in an early sweep and sticks at the end breaks it, so they are not in ``G``. From the solver's zero start ``y^T lambda = 0`` holds at
the final impulses. This is the condition the forward adds to the linearization. The adjoint solves
``(M + Z Y^T)^T u = lambda_bar`` (``Z`` orthonormal) and adds the derivative of ``-y^T lambda`` in ``C`` and
``diag``, including the turn of ``z`` with ``C``, with the coefficient ``-Z^T u``.

The condition holds for plain serial sweeps over the rows in their dense order, from zero, while the rows of ``G``
are never clamped. A world where ``|y^T lambda|`` is not small against ``sum |y_j lambda_j|`` breaks one of these
(warm start, a normal row that was clamped in an early sweep, another row order); it keeps the minimum-norm adjoint
and is flagged.

``redundant_split="path"`` drops the zero start. The sum above holds in every sweep in which the rows of ``G`` solve
their rows (blocks) exactly, so ``y^T lambda`` keeps the value it has after the last sweep that did not: the
condition is ``y^T (lambda - lambda_S) = 0`` with ``lambda_S`` the iterate after the first ``S`` sweeps, which the
step tapes. Sticking point-friction pairs then also count in ``G``: a pair's update solves its 2x2 block
``K / omega`` (``K`` from ``diag`` and the pair's ``C`` entry) from the impulses before the pair, so ``D`` holds
the block and ``L`` leaves out the partner. A pair that slides in an early sweep (as a pusher's friction on the box
it pushes does in the first sweep from zero) and sticks afterwards only moves the kept value, which ``lambda_S``
carries, with its derivative through the taped sweeps. The adjoint adds ``-gamma_l y_l`` to ``lambda_S``'s.
Friction anchors fit the same argument (their pairs read the ring's load, which only sets the bound); coupled
patches update rows out of order and are not covered.

The barrier adjoint (``pgs_barrier_adjoint``) takes the same ``Z`` and ``y`` from :func:`split_compact_dense`
(its dense rows) and :func:`split_basis`. With ``Zs_a = z_a p_a`` on its normal slots, ``z_a / p_a`` is a left null
vector of the hard part of its normal equations ``p_a (C dp)_a + v_a dp_a``, so the barrier's split rests on the
small ``v_a / p_a`` terms alone; its solve and its derivative replace that combination by ``y^T p = y^T lambda``.
"""

from __future__ import annotations

import warp as wp

from .differentiable_implicit import (
    ROW_ACTIVE,
    ROW_FROZEN,
    ROW_SLIDE_RADIAL,
    ROW_SLIDE_TANGENT,
    ROW_STICK,
    pair_sticks,
    regularized_compliance,
)
from .kernels import (
    PGS_CONSTRAINT_TYPE_CONTACT,
    PGS_CONSTRAINT_TYPE_FRICTION,
    PGS_CONSTRAINT_TYPE_JOINT_FRICTION,
    PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT,
    PGS_CONSTRAINT_TYPE_TORSION,
    WARP_DETERMINISM_OFF,
)

wp.set_module_options({"enable_backward": False, **WARP_DETERMINISM_OFF})

SPLIT_MAX = wp.constant(8)
"""Most redundant directions one world resolves."""
SPLIT_PIVOT_TOLERANCE = wp.constant(1.0e-4)
"""Smallest pivot of the Jacobi-scaled ``C_GG`` (unit diagonal) that counts as independent."""
SPLIT_CONSERVED_TOLERANCE = wp.constant(1.0e-3)
"""Largest ``|y^T lambda| / sum |y_j lambda_j|`` at which the sweeps kept the condition."""

SPLIT_NONE = wp.constant(0)
SPLIT_APPLIED = wp.constant(1)
SPLIT_UNRESOLVED = wp.constant(2)


@wp.func
def _deferred(kind: int) -> bool:
    """Rows that each sweep updates after all other rows."""
    return (
        kind == PGS_CONSTRAINT_TYPE_TORSION
        or kind == PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT
        or kind == PGS_CONSTRAINT_TYPE_JOINT_FRICTION
    )


@wp.func
def _stick_pair_row(
    world: int, i: int, m: int, row_type: wp.array2d[int], row_parent: wp.array2d[int], row_class: wp.array2d[int]
) -> bool:
    """A row of a sticking point-friction pair (both rows held): the pair's sweep update solves its 2x2 block."""
    if row_type[world, i] != PGS_CONSTRAINT_TYPE_FRICTION or row_class[world, i] != ROW_STICK:
        return False
    first = row_parent[world, i] + 1
    if first < 0 or first + 1 >= m or (i != first and i != first + 1):
        return False
    return (
        row_type[world, first] == PGS_CONSTRAINT_TYPE_FRICTION
        and row_type[world, first + 1] == PGS_CONSTRAINT_TYPE_FRICTION
        and row_class[world, first] == ROW_STICK
        and row_class[world, first + 1] == ROW_STICK
    )


@wp.func
def _in_g(
    world: int,
    i: int,
    m: int,
    regularize: int,
    pairs: int,
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    row_w: wp.array2d[float],
    row_class: wp.array2d[int],
) -> bool:
    """An active contact normal row without compliance, or with ``pairs`` a row of a sticking friction pair: its
    sweep update solves its own row (block) exactly."""
    if pairs != 0 and _stick_pair_row(world, i, m, row_type, row_parent, row_class):
        return True
    if row_class[world, i] != ROW_ACTIVE or row_type[world, i] != PGS_CONSTRAINT_TYPE_CONTACT:
        return False
    return regularized_compliance(world, i, regularize, row_type, row_w) == 0.0


@wp.func
def _anchored(lam: wp.array2d[float], anchor: wp.array2d[float], anchored: int, world: int, j: int) -> float:
    """``lam - lam_S``: the impulse change since the anchor iterate (``lam`` itself when the anchor is zero)."""
    if anchored != 0:
        return lam[world, j] - anchor[world, j]
    return lam[world, j]


@wp.func
def _sweep_weight(
    world: int,
    a: int,
    b: int,
    active_rows: wp.array2d[int],
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    pairs: int,
    inv_omega: float,
) -> float:
    """Weight of ``C[a, b]`` in ``(D + L)[a, b]`` off the diagonal for a row ``a`` of ``G`` (compact indices): one
    toward rows the sweep updates before row ``a``, else zero. With ``pairs``, the partner of a friction-pair row in
    ``G`` is in the pair's update block ``K / omega`` (both rows read the impulses from before the pair)."""
    if a == b:
        return 0.0
    i = active_rows[world, a]
    j = active_rows[world, b]
    if (
        pairs != 0
        and row_type[world, i] == PGS_CONSTRAINT_TYPE_FRICTION
        and row_type[world, j] == PGS_CONSTRAINT_TYPE_FRICTION
        and row_parent[world, i] == row_parent[world, j]
        and (j == i + 1 or j == i - 1)
    ):
        return inv_omega
    if j < i and not _deferred(row_type[world, j]):
        return 1.0
    return 0.0


@wp.func
def _sweep_entry(
    world: int,
    a: int,
    b: int,
    active_rows: wp.array2d[int],
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    pairs: int,
    inv_omega: float,
    C_small: wp.array3d[float],
) -> float:
    """``(D + L)[a, b]`` off the diagonal for a row ``a`` of ``G``, in compact indices; the diagonal is separate."""
    return _sweep_weight(world, a, b, active_rows, row_type, row_parent, pairs, inv_omega) * C_small[world, a, b]


@wp.kernel
def split_basis(
    row_count: wp.array[int],
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    row_w: wp.array2d[float],
    regularize: int,
    pairs: int,
    diag: wp.array2d[float],
    lam: wp.array2d[float],
    anchor: wp.array2d[float],
    anchored: int,
    row_class: wp.array2d[int],
    active_rows: wp.array2d[int],
    active_count: wp.array[int],
    unsupported_flag: wp.array[int],
    C_small: wp.array3d[float],
    compact_max: int,
    inv_omega: float,
    S: wp.array3d[float],
    g_list: wp.array2d[int],
    perm: wp.array2d[int],
    work: wp.array2d[float],
    work2: wp.array2d[float],
    # outputs
    split_count: wp.array[int],
    split_state: wp.array[int],
    split_z: wp.array3d[float],
    split_y: wp.array3d[float],
    split_a: wp.array2d[float],
):
    """One world: the sweep-conserved split directions ``Z``, their ``y`` and the turn vector ``a`` (compact).

    ``split_state`` is SPLIT_APPLIED where the condition resolves the world's split, SPLIT_UNRESOLVED where held
    rows are redundant next to a sliding pair but the condition does not hold or does not fit, else SPLIT_NONE.
    """
    world = wp.tid()
    split_count[world] = 0
    split_state[world] = SPLIT_NONE
    m_act = active_count[world]
    if m_act == 0 or unsupported_flag[world] > 0:
        return
    m = row_count[world]
    # Only a sliding pair lets a split move the bodies; elsewhere every split gives the same gradient.
    sliding = int(0)
    for i in range(m):
        if row_class[world, i] == ROW_SLIDE_RADIAL:
            sliding = 1
    if sliding == 0:
        return
    if m_act > compact_max:
        # Not resolved on worlds the compact solve does not handle.
        n_contact = int(0)
        for i in range(m):
            if _in_g(world, i, m, regularize, pairs, row_type, row_parent, row_w, row_class):
                n_contact += 1
        if n_contact >= 4:
            split_state[world] = SPLIT_UNRESOLVED
        return

    n_g = int(0)
    for a in range(m_act):
        if _in_g(world, active_rows[world, a], m, regularize, pairs, row_type, row_parent, row_w, row_class):
            g_list[world, n_g] = a
            n_g += 1
    if n_g < 2:
        return

    # Jacobi-scaled C_GG, then a symmetric pivoted Cholesky that stops at the first small pivot.
    for p in range(n_g):
        ap = g_list[world, p]
        work[world, p] = 1.0 / wp.sqrt(wp.max(C_small[world, ap, ap], 1.0e-30))
        perm[world, p] = p
    for p in range(n_g):
        for q in range(n_g):
            S[world, p, q] = C_small[world, g_list[world, p], g_list[world, q]] * work[world, p] * work[world, q]
    rank = int(0)
    for k in range(n_g):
        best = k
        best_value = S[world, k, k]
        for p in range(k + 1, n_g):
            if S[world, p, p] > best_value:
                best_value = S[world, p, p]
                best = p
        if not (best_value > SPLIT_PIVOT_TOLERANCE):
            break
        if best != k:
            for q in range(n_g):
                tmp = S[world, k, q]
                S[world, k, q] = S[world, best, q]
                S[world, best, q] = tmp
            for p in range(n_g):
                tmp = S[world, p, k]
                S[world, p, k] = S[world, p, best]
                S[world, p, best] = tmp
            tmp_i = perm[world, k]
            perm[world, k] = perm[world, best]
            perm[world, best] = tmp_i
        pivot = wp.sqrt(best_value)
        S[world, k, k] = pivot
        for p in range(k + 1, n_g):
            S[world, p, k] = S[world, p, k] / pivot
        for p in range(k + 1, n_g):
            for q in range(k + 1, p + 1):
                value = S[world, p, q] - S[world, p, k] * S[world, q, k]
                S[world, p, q] = value
                S[world, q, p] = value
        rank += 1
    count = n_g - rank
    if count == 0:
        return
    if count > SPLIT_MAX:
        split_state[world] = SPLIT_UNRESOLVED
        return

    # Null vectors in pivoted, scaled coordinates: [ -L11^-T L21^T e_t ; e_t ], unscaled into G order, then
    # orthonormalized (Euclidean, in compact indices).
    for l in range(count):
        for b in range(m_act):
            split_z[world, l, b] = 0.0
            split_y[world, l, b] = 0.0
        t = rank + l
        for kk in range(rank):
            k = rank - 1 - kk
            value = -S[world, t, k]
            for c in range(k + 1, rank):
                value -= S[world, c, k] * work2[world, c]
            work2[world, k] = value / S[world, k, k]
        for q in range(n_g):
            x = float(0.0)
            if q < rank:
                x = work2[world, q]
            elif q == t:
                x = 1.0
            p = perm[world, q]
            split_z[world, l, g_list[world, p]] = x * work[world, p]
        for prev in range(l):
            dot = float(0.0)
            for b in range(m_act):
                dot += split_z[world, prev, b] * split_z[world, l, b]
            for b in range(m_act):
                split_z[world, l, b] = split_z[world, l, b] - dot * split_z[world, prev, b]
        norm_sq = float(0.0)
        for b in range(m_act):
            norm_sq += split_z[world, l, b] * split_z[world, l, b]
        if not (norm_sq > 0.0):
            split_state[world] = SPLIT_UNRESOLVED
            return
        inv = 1.0 / wp.sqrt(norm_sq)
        for b in range(m_act):
            split_z[world, l, b] = split_z[world, l, b] * inv

    # y_l = (D + L)^T z_l and the sweep check y_l^T lam = 0.
    for l in range(count):
        held = float(0.0)
        scale = float(0.0)
        for b in range(m_act):
            j = active_rows[world, b]
            value = float(0.0)
            for p in range(n_g):
                a = g_list[world, p]
                za = split_z[world, l, a]
                if za != 0.0:
                    if a == b:
                        value += za * diag[world, j] * inv_omega
                    else:
                        value += za * _sweep_entry(
                            world, a, b, active_rows, row_type, row_parent, pairs, inv_omega, C_small
                        )
            split_y[world, l, b] = value
            held += value * _anchored(lam, anchor, anchored, world, j)
            scale += wp.abs(value * lam[world, j])
        if not (wp.abs(held) <= SPLIT_CONSERVED_TOLERANCE * scale):
            split_state[world] = SPLIT_UNRESOLVED
            return

    # Turn of z with C: a_l solves C_GG a = v - Z Z^T v on G, v = ((D + L) lam)_G, with its null part zero.
    for p in range(n_g):
        a = g_list[world, p]
        i = active_rows[world, a]
        value = diag[world, i] * inv_omega * _anchored(lam, anchor, anchored, world, i)
        for b in range(m_act):
            value += _sweep_entry(
                world, a, b, active_rows, row_type, row_parent, pairs, inv_omega, C_small
            ) * _anchored(lam, anchor, anchored, world, active_rows[world, b])
        work2[world, p] = value
    for l in range(count):
        dot = float(0.0)
        for p in range(n_g):
            dot += split_z[world, l, g_list[world, p]] * work2[world, p]
        for p in range(n_g):
            work2[world, p] = work2[world, p] - dot * split_z[world, l, g_list[world, p]]
    # Scaled, pivoted right-hand side r_q = (D^-1/2 v_r)[perm[q]] for q < rank in work[n_g + q], then
    # L11 L11^T x = r (L11 in the lower part of S); the null part of x is zero.
    for q in range(rank):
        p = perm[world, q]
        value = work2[world, p] * work[world, p]
        for c in range(q):
            value -= S[world, q, c] * work[world, n_g + c]
        work[world, n_g + q] = value / S[world, q, q]
    for qq in range(rank):
        q = rank - 1 - qq
        value = work[world, n_g + q]
        for c in range(q + 1, rank):
            value -= S[world, c, q] * work[world, n_g + c]
        work[world, n_g + q] = value / S[world, q, q]
    for b in range(m_act):
        split_a[world, b] = 0.0
    for q in range(rank):
        p = perm[world, q]
        split_a[world, g_list[world, p]] = work[world, n_g + q] * work[world, p]
    split_count[world] = count
    split_state[world] = SPLIT_APPLIED


@wp.kernel
def split_scatter(
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    pairs: int,
    lam: wp.array2d[float],
    anchor: wp.array2d[float],
    anchored: int,
    active_rows: wp.array2d[int],
    active_count: wp.array[int],
    split_count: wp.array[int],
    split_z: wp.array3d[float],
    split_y: wp.array3d[float],
    split_a: wp.array2d[float],
    u_full: wp.array2d[float],
    inv_omega: float,
    # outputs
    row_diag_bar: wp.array2d[float],
    C_bar: wp.array3d[float],
    anchor_bar: wp.array2d[float],
):
    """Adjoint of the condition's right-hand side ``-dg``, ``g = z^T (D + L) lam``, with coefficient ``-Z^T u``.

    ``dg_l = sum_a z_la (sum_b w_ab dC_ab lam_b + d diag_a lam_a / omega) - z_l^T dC_G a`` (the last term is the
    turn of ``z``). Writes the compact ``C_bar`` of the world (zero rows outside ``G``) and adds to ``diag``'s adjoint.
    With an anchor iterate ``lam_S`` (``redundant_split="path"``), ``g = z^T (D + L) (lam - lam_S)``, and the
    anchor's adjoint gets ``-gamma_l y_l``; the sweeps that computed the anchor carry it further on the tape.
    """
    world = wp.tid()
    count = split_count[world]
    if count == 0:
        return
    m_act = active_count[world]
    if anchored != 0:
        for l in range(count):
            gamma_l = float(0.0)
            for b in range(m_act):
                gamma_l -= split_z[world, l, b] * u_full[world, active_rows[world, b]]
            for b in range(m_act):
                j = active_rows[world, b]
                anchor_bar[world, j] = anchor_bar[world, j] - gamma_l * split_y[world, l, b]
    for a in range(m_act):
        coef = float(0.0)
        for l in range(count):
            za = split_z[world, l, a]
            if za != 0.0:
                gamma = float(0.0)
                for b in range(m_act):
                    gamma -= split_z[world, l, b] * u_full[world, active_rows[world, b]]
                coef += gamma * za
        i = active_rows[world, a]
        if coef != 0.0:
            row_diag_bar[world, i] = (
                row_diag_bar[world, i] + coef * _anchored(lam, anchor, anchored, world, i) * inv_omega
            )
        for b in range(m_act):
            value = float(0.0)
            if coef != 0.0:
                weight = _sweep_weight(world, a, b, active_rows, row_type, row_parent, pairs, inv_omega)
                value = coef * (
                    weight * _anchored(lam, anchor, anchored, world, active_rows[world, b]) - split_a[world, b]
                )
            C_bar[world, a, b] = value


@wp.kernel
def split_scatter_jy(
    J: wp.array3d[float],
    Y: wp.array3d[float],
    group_to_art: wp.array[int],
    art_to_world: wp.array[int],
    active_rows: wp.array2d[int],
    active_count: wp.array[int],
    split_count: wp.array[int],
    C_bar: wp.array3d[float],
    n_dofs: int,
    J_bar: wp.array3d[float],
    Y_bar: wp.array3d[float],
):
    """``J_bar[g, a] += sum_b C_bar[a, b] Y[g, b]`` and ``Y_bar[g, a] += sum_b C_bar[b, a] J[g, b]`` (compact)."""
    g, a, d = wp.tid()
    if d >= n_dofs:
        return
    world = art_to_world[group_to_art[g]]
    if split_count[world] == 0:
        return
    m_act = active_count[world]
    if a >= m_act:
        return
    sj = float(0.0)
    sy = float(0.0)
    for b in range(m_act):
        row_b = active_rows[world, b]
        sj += C_bar[world, a, b] * Y[g, row_b, d]
        sy += C_bar[world, b, a] * J[g, row_b, d]
    row_a = active_rows[world, a]
    J_bar[g, row_a, d] = J_bar[g, row_a, d] + sj
    Y_bar[g, row_a, d] = Y_bar[g, row_a, d] + sy


@wp.kernel
def split_flags(
    split_state: wp.array[int],
    resolve: int,
    applied_bit: int,
    unresolved_bit: int,
    flags: wp.array[int],
):
    """Flag worlds whose split the adjoint took from the sweeps, and worlds with a split it did not resolve."""
    world = wp.tid()
    state = split_state[world]
    if state == SPLIT_APPLIED and resolve != 0:
        wp.atomic_or(flags, world, applied_bit)
    elif state != SPLIT_NONE:
        wp.atomic_or(flags, world, unresolved_bit)


@wp.kernel
def split_compact_dense(
    row_count: wp.array[int],
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    row_mu: wp.array2d[float],
    C: wp.array3d[float],
    rhs: wp.array2d[float],
    lam: wp.array2d[float],
    slide_tolerance: float,
    compact_max: int,
    # outputs
    row_class: wp.array2d[int],
    active_rows: wp.array2d[int],
    active_count: wp.array[int],
    unsupported_flag: wp.array[int],
    C_small: wp.array3d[float],
):
    """One world of the dense barrier path: the implicit adjoint's row classes and compact ``C`` that
    :func:`split_basis` reads, for worlds of contact normal rows and point friction pairs only.

    Normal rows with ``lambda > 0`` and mobility are active; a pair loaded by such a normal sticks or slides as in the
    implicit adjoint (``pair_sticks``); every other row is frozen. A world with any other row kind is unsupported.
    """
    world = wp.tid()
    m = row_count[world]
    active_count[world] = 0
    unsupported_flag[world] = 0
    unsupported = int(0)
    for i in range(m):
        row_class[world, i] = ROW_FROZEN
        kind = row_type[world, i]
        if kind == PGS_CONSTRAINT_TYPE_CONTACT:
            if lam[world, i] > 0.0 and C[world, i, i] > 0.0:
                row_class[world, i] = ROW_ACTIVE
        elif kind != PGS_CONSTRAINT_TYPE_FRICTION:
            unsupported = 1
    for i in range(m):
        if row_type[world, i] == PGS_CONSTRAINT_TYPE_FRICTION:
            parent = row_parent[world, i]
            if i != parent + 1 or i + 1 >= m:
                continue
            if row_type[world, i + 1] != PGS_CONSTRAINT_TYPE_FRICTION or row_parent[world, i + 1] != parent:
                unsupported = 1
                continue
            if row_class[world, parent] != ROW_ACTIVE:
                continue
            radius = row_mu[world, i] * lam[world, parent]
            if radius <= 0.0:
                continue
            sib = i + 1
            w0 = rhs[world, i]
            w1 = rhs[world, sib]
            for j in range(m):
                w0 += C[world, i, j] * lam[world, j]
                w1 += C[world, sib, j] * lam[world, j]
            if pair_sticks(
                lam[world, i], lam[world, sib], w0, w1, C[world, i, i], C[world, sib, sib], radius, slide_tolerance, 0
            ):
                if C[world, i, i] > 0.0 and C[world, sib, sib] > 0.0:
                    row_class[world, i] = ROW_STICK
                    row_class[world, sib] = ROW_STICK
            else:
                row_class[world, i] = ROW_SLIDE_RADIAL
                row_class[world, sib] = ROW_SLIDE_TANGENT
    if unsupported != 0:
        unsupported_flag[world] = 1
        return
    count = int(0)
    for i in range(m):
        if row_class[world, i] != ROW_FROZEN:
            if count < compact_max:
                active_rows[world, count] = i
            count += 1
    active_count[world] = count
    if count > compact_max:
        return
    for a in range(count):
        for b in range(count):
            C_small[world, a, b] = C[world, active_rows[world, a], active_rows[world, b]]


@wp.kernel
def split_scatter_dense(
    active_rows: wp.array2d[int],
    active_count: wp.array[int],
    split_count: wp.array[int],
    C_bar_small: wp.array3d[float],
    # outputs
    C_bar: wp.array3d[float],
):
    """``C_bar[rows[a], rows[b]] += C_bar_small[a, b]`` for the worlds whose split the adjoint took (dense rows)."""
    world, a, b = wp.tid()
    if split_count[world] == 0:
        return
    m_act = active_count[world]
    if a >= m_act or b >= m_act:
        return
    i = active_rows[world, a]
    j = active_rows[world, b]
    C_bar[world, i, j] = C_bar[world, i, j] + C_bar_small[world, a, b]


@wp.kernel
def split_drop_unhandled(
    handled: wp.array[int],
    split_state: wp.array[int],
    # outputs
    split_count: wp.array[int],
):
    """Worlds the barrier adjoint left to the implicit adjoint keep its minimum-norm split; they are flagged."""
    world = wp.tid()
    if handled[world] == 0:
        split_count[world] = 0
        if split_state[world] == SPLIT_APPLIED:
            split_state[world] = SPLIT_UNRESOLVED
