# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Implicit-function adjoint of the differentiable Steel PGS solve.

At a converged PGS point each row satisfies its complementarity condition. Linearizing those conditions on the
active set gives ``M dlambda = -B (drhs + dC lambda) + ds``, and the adjoint is one dense solve ``M^T u = lambda_bar``
per world. Row equations:

- inactive normal, limit or velocity-limit row (``lambda = 0``), zero-radius friction, unsupported kinds:
  ``dlambda_i = 0``
- active normal, limit or velocity-limit row, and every mimic row: ``dw_i + eps_i dlambda_i = 0``
- sticking friction pair: ``dw_t + eps dlambda_t = 0`` on both rows
- sliding friction pair, ``lambda_t = mu lambda_n d``: ``d^T dlambda_t = mu dlambda_n`` and
  ``(alpha + eps) p^T dlambda_t + p^T dw_t = 0`` with ``p`` perpendicular to ``d`` and ``w_t = -alpha lambda_t``
- sticking spin row (``|tau| < r (mu sum lambda_n - sum |lambda_t|)`` over its group): ``dw + eps dtau = 0``
- sliding spin row: ``dtau = s r (mu sum dlambda_n - sum d|lambda_t|)`` with ``s = sign(tau)``
- free-body rolling pairs as sliding pairs (radius ``mu_r lambda_n``); a free-body spin row as a sticking spin row, or
  ``dtau = s mu_s dlambda_n`` at its bound
- ``drive_mode="rows"`` drive row inside its effort bound: the force-drive update
  ``lambda = s lambda + g w + h`` (``s`` = drive_impulse_scale, ``g`` = drive_velocity_scale < 0, ``h`` = drive_bias)
  has the fixed point ``w + D lambda + h / g = 0`` with the drive compliance ``D = (s - 1) / g = 1 / (dt (dt ke + kd))``,
  so ``dw + D dlambda = -dD lambda - d(h / g)``; the row takes no backward damping. A drive row at its effort bound
  ``|lambda| = lambda_max`` keeps ``dlambda = sign(lambda) dlambda_max``; a drive row the solve skips (``g = 0``,
  no unit response) keeps its impulse

where ``w = rhs + C lambda``, ``lambda_n`` is the pair's normal load (with friction patches, the sum over its region's
ring of normal rows) and ``eps_i = regularization * C_ii`` damps the backward system only. A contact row regularized
by the forward (``row_w < 1``) solves ``w_i + D_i lambda_i = 0`` with ``D_i = diag_i (1 - row_w) / row_w``, so its
active equation adds ``D_i`` and differentiates it in ``diag_i``. Friction coefficients are constant. Worlds with other
row kinds or a zero pivot get NaN gradients.

Under ``velocity_limit_mode="stateless"`` a velocity-limit impulse only grows during the solve, so it can stop at
``lambda > 0`` with ``w > 0`` (stuck). Its
value then depends on the sweep history, which no fixed-point linearization sees, so such a world is unsupported too,
unless ``freeze_stuck``: then the stuck impulse is a constant, as the production forward's history-dependent
velocity-limit impulses are.
"""

from __future__ import annotations

import warp as wp

from .kernels import (
    PGS_CONSTRAINT_TYPE_CONTACT,
    PGS_CONSTRAINT_TYPE_CONTACT_ROLLING,
    PGS_CONSTRAINT_TYPE_CONTACT_SPIN,
    PGS_CONSTRAINT_TYPE_FRICTION,
    PGS_CONSTRAINT_TYPE_JOINT_LIMIT,
    PGS_CONSTRAINT_TYPE_JOINT_TARGET,
    PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT,
    PGS_CONSTRAINT_TYPE_MIMIC,
    PGS_CONSTRAINT_TYPE_TORSION,
    WARP_DETERMINISM_OFF,
)

wp.set_module_options({"enable_backward": False, **WARP_DETERMINISM_OFF})

ROW_FROZEN = wp.constant(0)
ROW_ACTIVE = wp.constant(1)
ROW_STICK = wp.constant(3)
ROW_SLIDE_RADIAL = wp.constant(4)
ROW_SLIDE_TANGENT = wp.constant(5)
ROW_UNSUPPORTED = wp.constant(6)
ROW_SPIN_STICK = wp.constant(7)
ROW_SPIN_SLIDE = wp.constant(8)
# A drive row inside its effort bound: w + D lambda + h / g = 0, with D in the row's alpha (see the module docstring).
ROW_DRIVE = wp.constant(9)
# A drive row at its effort bound: dlambda = sign(lambda) dlambda_max.
ROW_DRIVE_HELD = wp.constant(10)


@wp.func
def pair_first_row(kind: int, parent: int) -> int:
    """First row of a sliding pair (after its normal) or a free-body rolling pair (after the sliding pair)."""
    if kind == PGS_CONSTRAINT_TYPE_CONTACT_ROLLING:
        return parent + 3
    return parent + 1


@wp.func
def has_tangent_pair(row_type: wp.array2d[int], row_parent: wp.array2d[int], world: int, n: int, m: int):
    """Whether normal row n is followed by its own sliding pair."""
    return (
        n + 2 < m
        and row_type[world, n + 1] == PGS_CONSTRAINT_TYPE_FRICTION
        and row_parent[world, n + 1] == n
        and row_type[world, n + 2] == PGS_CONSTRAINT_TYPE_FRICTION
        and row_parent[world, n + 2] == n
    )


@wp.func
def spin_bound(
    world: int,
    spin: int,
    m: int,
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    row_mu: wp.array2d[float],
    torsion_group: wp.array2d[int],
    torsion_radius: wp.array2d[float],
    lam: wp.array2d[float],
    slide_tolerance: float,
) -> float:
    """Spin bound of _dense_torsion_sweep at ``lam``: ``r max(mu sum lambda_n - sum |lambda_t|, 0)`` over the group.

    Zero once the members' sliding uses all but ``slide_tolerance`` of the budget, as when every member pair slides.
    """
    load = float(0.0)
    sliding = float(0.0)
    for n in range(m):
        if row_type[world, n] == PGS_CONSTRAINT_TYPE_CONTACT and torsion_group[world, n] == spin:
            load += wp.max(lam[world, n], 0.0)
            if has_tangent_pair(row_type, row_parent, world, n, m):
                a = lam[world, n + 1]
                b = lam[world, n + 2]
                sliding += wp.sqrt(a * a + b * b)
    budget = wp.max(row_mu[world, spin], 0.0) * load
    if budget - sliding <= slide_tolerance * budget:
        return 0.0
    return torsion_radius[world, spin] * (budget - sliding)


@wp.func
def spin_slide_entry(
    world: int,
    spin: int,
    j: int,
    m: int,
    sign_radius: float,
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    row_mu: wp.array2d[float],
    torsion_group: wp.array2d[int],
    lam: wp.array2d[float],
) -> float:
    """d/d lambda_j of ``tau - s r (mu sum lambda_n - sum |lambda_t|)``, the sliding spin row's equation."""
    if j == spin:
        return 1.0
    kind = row_type[world, j]
    if kind == PGS_CONSTRAINT_TYPE_CONTACT and torsion_group[world, j] == spin:
        return -sign_radius * wp.max(row_mu[world, spin], 0.0)
    if kind == PGS_CONSTRAINT_TYPE_FRICTION:
        parent = row_parent[world, j]
        if (
            parent >= 0
            and torsion_group[world, parent] == spin
            and has_tangent_pair(row_type, row_parent, world, parent, m)
        ):
            a = lam[world, parent + 1]
            b = lam[world, parent + 2]
            norm = wp.sqrt(a * a + b * b)
            if norm > 0.0:
                return sign_radius * lam[world, j] / norm
    return 0.0


@wp.func
def pair_sticks(
    t0: float,
    t1: float,
    w0: float,
    w1: float,
    c0: float,
    c1: float,
    radius: float,
    slide_tolerance: float,
    patches: int,
) -> bool:
    """Whether a friction pair's Jacobi trial ``lambda_t - w_t / C_tt`` stays inside its disc.

    The trial, not ``|lambda_t|``, carries the slip of a pair whose load moved after its projection. A zero impulse
    has no slip direction to linearize about and sticks.
    """
    if t0 == 0.0 and t1 == 0.0:
        return True
    x0 = t0
    x1 = t1
    if c0 > 0.0:
        x0 -= w0 / c0
    if c1 > 0.0:
        x1 -= w1 / c1
    if wp.sqrt(x0 * x0 + x1 * x1) < radius * (1.0 - slide_tolerance):
        return True
    if patches != 0:
        return False
    # A point-friction pair at its edge that barely slips along its force holds its slip: redundant contacts, such as
    # a capsule's two ends, can carry a free squeezing force out to the edge, and sliding would tie it to the load.
    # The slip along the force, -(t . w) / |t|, against slide_tolerance |t| mean(C_tt), multiplied through by |t|.
    return -(t0 * w0 + t1 * w1) < slide_tolerance * (t0 * t0 + t1 * t1) * 0.5 * (c0 + c1)


@wp.func
def spin_sticks(tau: float, w: float, c: float, bound: float, slide_tolerance: float) -> bool:
    """Whether a spin or torsion row's Jacobi trial ``tau - w / C_ii`` stays inside its bound."""
    return wp.abs(tau - w / c) < bound * (1.0 - slide_tolerance)


@wp.func
def _row_velocity(world: int, i: int, m: int, C: wp.array3d[float], rhs: wp.array2d[float], lam: wp.array2d[float]):
    """``w_i = rhs_i + C_i lambda``."""
    w = rhs[world, i]
    for j in range(m):
        w += C[world, i, j] * lam[world, j]
    return w


@wp.func
def _immobile_held(row_class: int, mobility: float) -> bool:
    """A row the linearization holds at ``w = 0`` whose own mobility ``C_ii`` is zero."""
    held = row_class == ROW_ACTIVE or row_class == ROW_STICK or row_class == ROW_SPIN_STICK
    return held and mobility <= 0.0


@wp.func
def regularized_compliance(
    world: int, i: int, regularize: int, row_type: wp.array2d[int], row_w: wp.array2d[float]
) -> float:
    """``(1 - w) / w`` of a contact row the forward regularizes, else 0; the row's compliance is this times diag."""
    if regularize == 0 or row_type[world, i] != PGS_CONSTRAINT_TYPE_CONTACT:
        return 0.0
    w = row_w[world, i]
    if w >= 1.0 or w <= 0.0:
        return 0.0
    return (1.0 - w) / w


@wp.func
def drive_row_class(lam: float, velocity_scale: float, max_impulse: float) -> int:
    """ROW_DRIVE, ROW_DRIVE_HELD at the effort bound, or ROW_FROZEN for a row the solve skips (no unit response)."""
    if velocity_scale >= 0.0:
        return ROW_FROZEN
    if wp.abs(lam) >= max_impulse:
        return ROW_DRIVE_HELD
    return ROW_DRIVE


@wp.func
def drive_row_compliance(velocity_scale: float, impulse_scale: float) -> float:
    """``D = (s - 1) / g`` of a drive row the solve updates (``g < 0``)."""
    return (impulse_scale - 1.0) / velocity_scale


@wp.func
def drive_row_bar(
    world: int,
    i: int,
    cls: int,
    lam: float,
    u: float,
    drive_bias: wp.array2d[float],
    drive_velocity_scale: wp.array2d[float],
    drive_impulse_scale: wp.array2d[float],
    drive_bias_bar: wp.array2d[float],
    drive_velocity_scale_bar: wp.array2d[float],
    drive_impulse_scale_bar: wp.array2d[float],
    drive_max_impulse_bar: wp.array2d[float],
):
    """Accumulate the drive update's parameter adjoints of row ``i`` for its impulse adjoint ``u``.

    With ``b = -u`` (the row's right-hand-side adjoint), ``D = (s - 1) / g`` and ``h / g``:
    ``s_bar = b lambda / g``, ``h_bar = b / g`` and ``g_bar = b ((1 - s) lambda - h) / g^2``.
    """
    if cls == ROW_DRIVE:
        g = drive_velocity_scale[world, i]
        s = drive_impulse_scale[world, i]
        b = -u
        drive_impulse_scale_bar[world, i] = drive_impulse_scale_bar[world, i] + b * lam / g
        drive_bias_bar[world, i] = drive_bias_bar[world, i] + b / g
        drive_velocity_scale_bar[world, i] = drive_velocity_scale_bar[world, i] + b * (
            (1.0 - s) * lam - drive_bias[world, i]
        ) / (g * g)
    elif cls == ROW_DRIVE_HELD:
        drive_max_impulse_bar[world, i] = drive_max_impulse_bar[world, i] + wp.sign(lam) * u


VELOCITY_LIMIT_HELD_TOLERANCE = wp.constant(1.0e-4)
LIMIT_ROW_INACTIVE = wp.constant(0)
LIMIT_ROW_HELD = wp.constant(1)
LIMIT_ROW_STUCK = wp.constant(2)


@wp.func
def _is_equality_kind(kind: int) -> bool:
    return (
        kind == PGS_CONSTRAINT_TYPE_CONTACT
        or kind == PGS_CONSTRAINT_TYPE_JOINT_LIMIT
        or kind == PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT
        or kind == PGS_CONSTRAINT_TYPE_MIMIC
    )


@wp.func
def limit_row_state(
    kind: int, world: int, i: int, m: int, C: wp.array3d[float], rhs: wp.array2d[float], lam: wp.array2d[float]
) -> int:
    """LIMIT_ROW_HELD at ``w_i = 0`` (mimic rows always, others while ``lambda_i > 0``), else inactive or stuck."""
    if kind == PGS_CONSTRAINT_TYPE_MIMIC:
        return LIMIT_ROW_HELD
    if lam[world, i] <= 0.0:
        return LIMIT_ROW_INACTIVE
    if kind != PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT:
        return LIMIT_ROW_HELD
    w = rhs[world, i]
    for j in range(m):
        w += C[world, i, j] * lam[world, j]
    if w <= VELOCITY_LIMIT_HELD_TOLERANCE * (wp.abs(rhs[world, i]) + C[world, i, i] * lam[world, i]):
        return LIMIT_ROW_HELD
    return LIMIT_ROW_STUCK


@wp.func
def _in_ring(row_type: wp.array2d[int], ring: wp.array2d[int], patches: int, world: int, parent: int, j: int):
    """Whether row ``j`` is a normal row whose load bounds the friction pair of normal row ``parent``."""
    if patches == 0:
        return j == parent
    return row_type[world, j] == PGS_CONSTRAINT_TYPE_CONTACT and ring[world, j] == ring[world, parent]


@wp.func
def ring_load(
    row_type: wp.array2d[int],
    ring: wp.array2d[int],
    patches: int,
    world: int,
    parent: int,
    m: int,
    lam: wp.array2d[float],
) -> float:
    """Normal load bounding the friction rows of normal row ``parent``: with patches, its region's pooled load."""
    if patches == 0:
        return lam[world, parent]
    load = float(0.0)
    for j in range(m):
        if _in_ring(row_type, ring, patches, world, parent, j):
            load += lam[world, j]
    return load


@wp.func
def _solve_transposed(
    M: wp.array3d[float],
    perm: wp.array2d[int],
    world: int,
    m: int,
    b: wp.array2d[float],
    z: wp.array2d[float],
    x: wp.array2d[float],
):
    """``x = M^-T b`` from the in-place factors ``P M = L U``; ``x`` may be ``b``."""
    for k in range(m):
        value = b[world, k]
        for i in range(k):
            value -= M[world, i, k] * z[world, i]
        z[world, k] = value / M[world, k, k]
    for kk in range(m):
        k = m - 1 - kk
        value = z[world, k]
        for i in range(k + 1, m):
            value -= M[world, i, k] * z[world, i]
        z[world, k] = value
    for k in range(m):
        x[world, perm[world, k]] = z[world, k]


@wp.func
def _apply_damping_transposed(
    world: int,
    m: int,
    regularization: float,
    row_class: wp.array2d[int],
    C: wp.array3d[float],
    lam: wp.array2d[float],
    r: wp.array2d[float],
):
    """``r <- E^T r`` in place for the backward-only damping ``E = M_eps - M_0``."""
    for i in range(m):
        cls = row_class[world, i]
        if cls == ROW_ACTIVE or cls == ROW_STICK or cls == ROW_SPIN_STICK:
            r[world, i] = regularization * C[world, i, i] * r[world, i]
        elif cls == ROW_SLIDE_TANGENT:
            # The pair's radial row has no damping of its own; its entry comes from the tangent row's shift.
            t0 = lam[world, i - 1]
            t1 = lam[world, i]
            rho = wp.sqrt(t0 * t0 + t1 * t1)
            shift = regularization * 0.5 * (C[world, i - 1, i - 1] + C[world, i, i]) * r[world, i]
            r[world, i - 1] = -shift * t1 / rho
            r[world, i] = shift * t0 / rho
        elif cls != ROW_SLIDE_RADIAL:
            r[world, i] = 0.0


@wp.func
def implicit_rhs_bar(world: int, i: int, row_class: wp.array2d[int], lam: wp.array2d[float], u: wp.array2d[float]):
    """Row ``i`` of ``-B^T u``: the adjoint of the row's right-hand side for the impulse adjoint ``u``."""
    cls = row_class[world, i]
    b = float(0.0)
    if cls == ROW_ACTIVE or cls == ROW_STICK or cls == ROW_SPIN_STICK:
        b = -u[world, i]
    elif cls == ROW_SLIDE_RADIAL:
        t0 = lam[world, i]
        t1 = lam[world, i + 1]
        b = (t1 / wp.sqrt(t0 * t0 + t1 * t1)) * u[world, i + 1]
    elif cls == ROW_SLIDE_TANGENT:
        t0 = lam[world, i - 1]
        t1 = lam[world, i]
        b = -(t0 / wp.sqrt(t0 * t0 + t1 * t1)) * u[world, i]
    return b


@wp.kernel
def pgs_implicit_adjoint(
    row_count: wp.array[int],
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    row_mu: wp.array2d[float],
    C: wp.array3d[float],
    rhs: wp.array2d[float],
    lam: wp.array2d[float],
    lam_bar: wp.array2d[float],
    row_diag: wp.array2d[float],
    row_w: wp.array2d[float],
    regularize: int,
    torsion: int,
    torsion_group: wp.array2d[int],
    torsion_radius: wp.array2d[float],
    patches: int,
    ring: wp.array2d[int],
    regularization: float,
    slide_tolerance: float,
    freeze_stuck: int,
    refinement: int,
    skip_world: wp.array[int],
    drive_bias: wp.array2d[float],
    drive_velocity_scale: wp.array2d[float],
    drive_impulse_scale: wp.array2d[float],
    drive_max_impulse: wp.array2d[float],
    M: wp.array3d[float],
    row_class: wp.array2d[int],
    perm: wp.array2d[int],
    u: wp.array2d[float],
    z: wp.array2d[float],
    r: wp.array2d[float],
    # outputs, accumulated
    C_bar: wp.array3d[float],
    rhs_bar: wp.array2d[float],
    row_diag_bar: wp.array2d[float],
    status: wp.array[int],
    error: wp.array[float],
    drive_bias_bar: wp.array2d[float],
    drive_velocity_scale_bar: wp.array2d[float],
    drive_impulse_scale_bar: wp.array2d[float],
    drive_max_impulse_bar: wp.array2d[float],
):
    """One world: build M, factor it with partial pivoting, solve M^T u = lambda_bar, scatter -B^T u.

    Worlds with ``skip_world[world] != 0`` are left to another adjoint. ``refinement`` corrections move ``u`` toward
    the undamped solution; with ``error``, it receives one more correction's ``C``-norm relative to ``u``'s.
    """
    world = wp.tid()
    m = row_count[world]
    if m == 0:
        return
    if skip_world:
        if skip_world[world] != 0:
            return
    unsupported = int(0)
    for i in range(m):
        for j in range(m):
            M[world, i, j] = 0.0
        row_class[world, i] = ROW_FROZEN
    for i in range(m):
        kind = row_type[world, i]
        if _is_equality_kind(kind):
            state = limit_row_state(kind, world, i, m, C, rhs, lam)
            if state == LIMIT_ROW_HELD:
                for j in range(m):
                    M[world, i, j] = C[world, i, j]
                compliance = regularized_compliance(world, i, regularize, row_type, row_w) * row_diag[world, i]
                M[world, i, i] = M[world, i, i] + regularization * C[world, i, i] + compliance
                row_class[world, i] = ROW_ACTIVE
            else:
                M[world, i, i] = 1.0
                if state == LIMIT_ROW_STUCK and freeze_stuck == 0:
                    row_class[world, i] = ROW_UNSUPPORTED
                    unsupported += 1
        elif kind == PGS_CONSTRAINT_TYPE_FRICTION or kind == PGS_CONSTRAINT_TYPE_CONTACT_ROLLING:
            parent = row_parent[world, i]
            if i == pair_first_row(kind, parent) and i + 1 < m:
                sib = i + 1
                load = float(0.0)
                for j in range(m):
                    if _in_ring(row_type, ring, patches, world, parent, j):
                        load += lam[world, j]
                mu = row_mu[world, i]
                radius = mu * load
                t0 = lam[world, i]
                t1 = lam[world, sib]
                rho = wp.sqrt(t0 * t0 + t1 * t1)
                w0 = rhs[world, i]
                w1 = rhs[world, sib]
                for j in range(m):
                    w0 += C[world, i, j] * lam[world, j]
                    w1 += C[world, sib, j] * lam[world, j]
                if radius <= 0.0 or load <= 0.0:
                    M[world, i, i] = 1.0
                    M[world, sib, sib] = 1.0
                elif pair_sticks(t0, t1, w0, w1, C[world, i, i], C[world, sib, sib], radius, slide_tolerance, patches):
                    for j in range(m):
                        M[world, i, j] = C[world, i, j]
                        M[world, sib, j] = C[world, sib, j]
                    M[world, i, i] = M[world, i, i] + regularization * C[world, i, i]
                    M[world, sib, sib] = M[world, sib, sib] + regularization * C[world, sib, sib]
                    row_class[world, i] = ROW_STICK
                    row_class[world, sib] = ROW_STICK
                else:
                    d0 = t0 / rho
                    d1 = t1 / rho
                    p0 = -d1
                    p1 = d0
                    alpha = wp.max(-(d0 * w0 + d1 * w1), 0.0) / rho
                    alpha += regularization * 0.5 * (C[world, i, i] + C[world, sib, sib])
                    M[world, i, i] = d0
                    M[world, i, sib] = d1
                    for j in range(m):
                        if _in_ring(row_type, ring, patches, world, parent, j):
                            M[world, i, j] = M[world, i, j] - mu
                    for j in range(m):
                        M[world, sib, j] = p0 * C[world, i, j] + p1 * C[world, sib, j]
                    M[world, sib, i] = M[world, sib, i] + alpha * p0
                    M[world, sib, sib] = M[world, sib, sib] + alpha * p1
                    row_class[world, i] = ROW_SLIDE_RADIAL
                    row_class[world, sib] = ROW_SLIDE_TANGENT
        elif kind == PGS_CONSTRAINT_TYPE_CONTACT_SPIN:
            parent = row_parent[world, i]
            bound = wp.max(row_mu[world, i] * ring_load(row_type, ring, patches, world, parent, m, lam), 0.0)
            tau = lam[world, i]
            if bound <= 0.0 or C[world, i, i] <= 0.0:
                M[world, i, i] = 1.0
            elif spin_sticks(tau, _row_velocity(world, i, m, C, rhs, lam), C[world, i, i], bound, slide_tolerance):
                for j in range(m):
                    M[world, i, j] = C[world, i, j]
                M[world, i, i] = M[world, i, i] + regularization * C[world, i, i]
                row_class[world, i] = ROW_SPIN_STICK
            else:
                M[world, i, i] = 1.0
                slope = -wp.sign(tau) * wp.max(row_mu[world, i], 0.0)
                for j in range(m):
                    if _in_ring(row_type, ring, patches, world, parent, j):
                        M[world, i, j] = slope
                row_class[world, i] = ROW_SPIN_SLIDE
        elif kind == PGS_CONSTRAINT_TYPE_TORSION and torsion != 0:
            bound = spin_bound(
                world, i, m, row_type, row_parent, row_mu, torsion_group, torsion_radius, lam, slide_tolerance
            )
            tau = lam[world, i]
            # A spin row without mobility (e.g. between two bodies whose relative spin no DOF moves) stays at zero.
            if bound <= 0.0 or C[world, i, i] <= 0.0:
                M[world, i, i] = 1.0
            elif spin_sticks(tau, _row_velocity(world, i, m, C, rhs, lam), C[world, i, i], bound, slide_tolerance):
                for j in range(m):
                    M[world, i, j] = C[world, i, j]
                M[world, i, i] = M[world, i, i] + regularization * C[world, i, i]
                row_class[world, i] = ROW_SPIN_STICK
            else:
                sign_radius = wp.sign(tau) * torsion_radius[world, i]
                for j in range(m):
                    M[world, i, j] = spin_slide_entry(
                        world, i, j, m, sign_radius, row_type, row_parent, row_mu, torsion_group, lam
                    )
                row_class[world, i] = ROW_SPIN_SLIDE
        elif kind == PGS_CONSTRAINT_TYPE_JOINT_TARGET:
            drive = drive_row_class(lam[world, i], drive_velocity_scale[world, i], drive_max_impulse[world, i])
            if drive == ROW_DRIVE:
                for j in range(m):
                    M[world, i, j] = C[world, i, j]
                M[world, i, i] = M[world, i, i] + drive_row_compliance(
                    drive_velocity_scale[world, i], drive_impulse_scale[world, i]
                )
            else:
                M[world, i, i] = 1.0
            row_class[world, i] = drive
        else:
            M[world, i, i] = 1.0
            row_class[world, i] = ROW_UNSUPPORTED
            unsupported += 1
    # A held row without mobility (no DOF moves its velocity) keeps its impulse: it adds no equation.
    for i in range(m):
        if _immobile_held(row_class[world, i], C[world, i, i]):
            for j in range(m):
                M[world, i, j] = 0.0
            M[world, i, i] = 1.0
            row_class[world, i] = ROW_FROZEN

    # In-place LU with partial pivoting: row k of the factors is original row perm[k].
    for i in range(m):
        perm[world, i] = i
    singular = int(0)
    for k in range(m):
        pivot = k
        best = wp.abs(M[world, k, k])
        for i in range(k + 1, m):
            value = wp.abs(M[world, i, k])
            if value > best:
                best = value
                pivot = i
        if pivot != k:
            for j in range(m):
                tmp = M[world, k, j]
                M[world, k, j] = M[world, pivot, j]
                M[world, pivot, j] = tmp
            tmp_p = perm[world, k]
            perm[world, k] = perm[world, pivot]
            perm[world, pivot] = tmp_p
        diag = M[world, k, k]
        if diag == 0.0:
            singular += 1
            M[world, k, k] = 1.0
            diag = 1.0
        inv = 1.0 / diag
        for i in range(k + 1, m):
            factor = M[world, i, k] * inv
            M[world, i, k] = factor
            if factor != 0.0:
                for j in range(k + 1, m):
                    M[world, i, j] = M[world, i, j] - factor * M[world, k, j]

    _solve_transposed(M, perm, world, m, lam_bar, z, u)
    # The undamped solution is u + sum_k delta_k with delta_0 = M^-T E^T u and delta_k = M^-T E^T delta_(k-1).
    corrections = refinement
    if error:
        corrections += 1
    for i in range(m):
        r[world, i] = u[world, i]
    for correction in range(corrections):
        _apply_damping_transposed(world, m, regularization, row_class, C, lam, r)
        _solve_transposed(M, perm, world, m, r, z, r)
        if correction < refinement:
            for i in range(m):
                u[world, i] = u[world, i] + r[world, i]
        else:
            delta_sq = float(0.0)
            u_sq = float(0.0)
            for i in range(m):
                for j in range(m):
                    delta_sq += r[world, i] * C[world, i, j] * r[world, j]
                    u_sq += u[world, i] * C[world, i, j] * u[world, j]
            error[world] = wp.sqrt(wp.max(delta_sq, 0.0) / wp.max(u_sq, 1.0e-30))

    # b_bar = -B^T u; rhs_bar += b_bar; C_bar += b_bar lambda^T.
    for i in range(m):
        cls = row_class[world, i]
        b = float(0.0)
        if cls == ROW_DRIVE or cls == ROW_DRIVE_HELD:
            drive_row_bar(
                world,
                i,
                cls,
                lam[world, i],
                u[world, i],
                drive_bias,
                drive_velocity_scale,
                drive_impulse_scale,
                drive_bias_bar,
                drive_velocity_scale_bar,
                drive_impulse_scale_bar,
                drive_max_impulse_bar,
            )
        if cls == ROW_ACTIVE or cls == ROW_STICK or cls == ROW_SPIN_STICK or cls == ROW_DRIVE:
            b = -u[world, i]
            if cls == ROW_ACTIVE:
                compliance = regularized_compliance(world, i, regularize, row_type, row_w)
                if compliance != 0.0:
                    row_diag_bar[world, i] = row_diag_bar[world, i] + b * compliance * lam[world, i]
        elif cls == ROW_SLIDE_RADIAL:
            t0 = lam[world, i]
            t1 = lam[world, i + 1]
            rho = wp.sqrt(t0 * t0 + t1 * t1)
            b = (t1 / rho) * u[world, i + 1]
        elif cls == ROW_SLIDE_TANGENT:
            t0 = lam[world, i - 1]
            t1 = lam[world, i]
            rho = wp.sqrt(t0 * t0 + t1 * t1)
            b = -(t0 / rho) * u[world, i]
        if b != 0.0:
            rhs_bar[world, i] = rhs_bar[world, i] + b
            for j in range(m):
                C_bar[world, i, j] = C_bar[world, i, j] + b * lam[world, j]
    if unsupported > 0 or singular > 0:
        # The linearization does not hold for this world: poison its gradient rather than return a surrogate.
        for i in range(m):
            rhs_bar[world, i] = wp.nan
            if row_type[world, i] == PGS_CONSTRAINT_TYPE_JOINT_TARGET:
                drive_bias_bar[world, i] = wp.nan
        if error:
            error[world] = wp.nan
        wp.atomic_add(status, 0, unsupported)
        wp.atomic_add(status, 1, singular)


@wp.kernel
def cholesky_adjoint_phi(L: wp.array3d[float], L_bar: wp.array3d[float], n: int, phi: wp.array4d[float]):
    """phi = lower(L^T L_bar) with a halved diagonal, one entry per thread."""
    g, i, j = wp.tid()
    value = float(0.0)
    if j <= i:
        for k in range(i, n):
            value += L[g, k, i] * L_bar[g, k, j]
        if i == j:
            value *= 0.5
    phi[g, 0, i, j] = value


@wp.kernel
def cholesky_adjoint_left(L: wp.array3d[float], n: int, phi: wp.array4d[float]):
    """phi[1] = L^-T phi[0], one column per thread."""
    g, j = wp.tid()
    for ii in range(n):
        i = n - 1 - ii
        value = phi[g, 0, i, j]
        for k in range(i + 1, n):
            value -= L[g, k, i] * phi[g, 1, k, j]
        phi[g, 1, i, j] = value / L[g, i, i]


@wp.kernel
def cholesky_adjoint_right(L: wp.array3d[float], n: int, phi: wp.array4d[float]):
    """phi[0] = phi[1] L^-1, one row per thread."""
    g, i = wp.tid()
    for jj in range(n):
        j = n - 1 - jj
        value = phi[g, 1, i, j]
        for k in range(j + 1, n):
            value -= phi[g, 0, i, k] * L[g, k, j]
        phi[g, 0, i, j] = value / L[g, j, j]


@wp.kernel
def cholesky_adjoint_scatter(phi: wp.array4d[float], H_bar: wp.array3d[float], L_bar: wp.array3d[float]):
    """Accumulate the symmetric H_bar on the lower triangle the factorization reads, and consume L_bar."""
    g, i, j = wp.tid()
    if j < i:
        H_bar[g, i, j] = H_bar[g, i, j] + phi[g, 0, i, j] + phi[g, 0, j, i]
        L_bar[g, i, j] = 0.0
    elif j == i:
        H_bar[g, i, i] = H_bar[g, i, i] + phi[g, 0, i, i]
        L_bar[g, i, i] = 0.0


LANES = wp.constant(32)


@wp.func
def _barrier():
    """Block-wide barrier: a reduction syncs the block, ordering earlier global writes before later reads."""
    return wp.tile_extract(wp.tile_sum(wp.tile(0.0)), 0)


@wp.func
def _solve_transposed_tiled(
    M: wp.array3d[float],
    perm: wp.array2d[int],
    world: int,
    lane: int,
    m: int,
    b: wp.array2d[float],
    z: wp.array2d[float],
    x: wp.array2d[float],
):
    """_solve_transposed with one reduction per row; every lane writes the same value of ``z``."""
    for k in range(m):
        part = float(0.0)
        for i in range(lane, k, LANES):
            part += M[world, i, k] * z[world, i]
        s = wp.tile_extract(wp.tile_sum(wp.tile(part)), 0)
        z[world, k] = (b[world, k] - s) / M[world, k, k]
    for kk in range(m):
        k = m - 1 - kk
        part = float(0.0)
        for i in range(k + 1 + lane, m, LANES):
            part += M[world, i, k] * z[world, i]
        s = wp.tile_extract(wp.tile_sum(wp.tile(part)), 0)
        z[world, k] = z[world, k] - s
    _barrier()
    for k in range(lane, m, LANES):
        x[world, perm[world, k]] = z[world, k]
    _barrier()


@wp.kernel
def pgs_implicit_adjoint_tiled(
    row_count: wp.array[int],
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    row_mu: wp.array2d[float],
    C: wp.array3d[float],
    rhs: wp.array2d[float],
    lam: wp.array2d[float],
    lam_bar: wp.array2d[float],
    row_diag: wp.array2d[float],
    row_w: wp.array2d[float],
    regularize: int,
    torsion: int,
    torsion_group: wp.array2d[int],
    torsion_radius: wp.array2d[float],
    patches: int,
    ring: wp.array2d[int],
    regularization: float,
    slide_tolerance: float,
    freeze_stuck: int,
    refinement: int,
    skip_world: wp.array[int],
    M: wp.array3d[float],
    row_class: wp.array2d[int],
    perm: wp.array2d[int],
    u: wp.array2d[float],
    z: wp.array2d[float],
    r: wp.array2d[float],
    # outputs, accumulated
    C_bar: wp.array3d[float],
    rhs_bar: wp.array2d[float],
    row_diag_bar: wp.array2d[float],
    status: wp.array[int],
    error: wp.array[float],
):
    """pgs_implicit_adjoint with one warp per world: lanes split columns while building, rows while factoring."""
    world, lane = wp.tid()
    m = row_count[world]
    if m == 0:
        return
    if skip_world:
        if skip_world[world] != 0:
            return
    # Build: lane j % LANES owns column j of every row, so the build needs no barrier.
    for i in range(m):
        for j in range(lane, m, LANES):
            M[world, i, j] = wp.where(i == j, 1.0, 0.0)
        if lane == 0:
            row_class[world, i] = ROW_FROZEN
    unsupported = int(0)
    for i in range(m):
        kind = row_type[world, i]
        if _is_equality_kind(kind):
            state = limit_row_state(kind, world, i, m, C, rhs, lam)
            if state == LIMIT_ROW_HELD:
                reg = (
                    regularization * C[world, i, i]
                    + regularized_compliance(world, i, regularize, row_type, row_w) * row_diag[world, i]
                )
                for j in range(lane, m, LANES):
                    M[world, i, j] = C[world, i, j] + wp.where(i == j, reg, 0.0)
                if lane == 0:
                    row_class[world, i] = ROW_ACTIVE
            elif state == LIMIT_ROW_STUCK and freeze_stuck == 0:
                unsupported += 1
                if lane == 0:
                    row_class[world, i] = ROW_UNSUPPORTED
        elif kind == PGS_CONSTRAINT_TYPE_FRICTION or kind == PGS_CONSTRAINT_TYPE_CONTACT_ROLLING:
            parent = row_parent[world, i]
            if i == pair_first_row(kind, parent) and i + 1 < m:
                sib = i + 1
                load = lam[world, parent]
                if patches != 0:
                    part_load = float(0.0)
                    for j in range(lane, m, LANES):
                        if _in_ring(row_type, ring, patches, world, parent, j):
                            part_load += lam[world, j]
                    load = wp.tile_extract(wp.tile_sum(wp.tile(part_load)), 0)
                mu = row_mu[world, i]
                radius = mu * load
                t0 = lam[world, i]
                t1 = lam[world, sib]
                rho = wp.sqrt(t0 * t0 + t1 * t1)
                part0 = float(0.0)
                part1 = float(0.0)
                for j in range(lane, m, LANES):
                    part0 += C[world, i, j] * lam[world, j]
                    part1 += C[world, sib, j] * lam[world, j]
                w0 = rhs[world, i] + wp.tile_extract(wp.tile_sum(wp.tile(part0)), 0)
                w1 = rhs[world, sib] + wp.tile_extract(wp.tile_sum(wp.tile(part1)), 0)
                if radius > 0.0 and load > 0.0:
                    if pair_sticks(
                        t0, t1, w0, w1, C[world, i, i], C[world, sib, sib], radius, slide_tolerance, patches
                    ):
                        reg0 = regularization * C[world, i, i]
                        reg1 = regularization * C[world, sib, sib]
                        for j in range(lane, m, LANES):
                            M[world, i, j] = C[world, i, j] + wp.where(i == j, reg0, 0.0)
                            M[world, sib, j] = C[world, sib, j] + wp.where(sib == j, reg1, 0.0)
                        if lane == 0:
                            row_class[world, i] = ROW_STICK
                            row_class[world, sib] = ROW_STICK
                    else:
                        d0 = t0 / rho
                        d1 = t1 / rho
                        p0 = -d1
                        p1 = d0
                        alpha = wp.max(-(d0 * w0 + d1 * w1), 0.0) / rho
                        alpha += regularization * 0.5 * (C[world, i, i] + C[world, sib, sib])
                        for j in range(lane, m, LANES):
                            radial = wp.where(j == i, d0, 0.0) + wp.where(j == sib, d1, 0.0)
                            M[world, i, j] = radial - wp.where(
                                _in_ring(row_type, ring, patches, world, parent, j), mu, 0.0
                            )
                            M[world, sib, j] = (
                                p0 * C[world, i, j]
                                + p1 * C[world, sib, j]
                                + wp.where(j == i, alpha * p0, 0.0)
                                + wp.where(j == sib, alpha * p1, 0.0)
                            )
                        if lane == 0:
                            row_class[world, i] = ROW_SLIDE_RADIAL
                            row_class[world, sib] = ROW_SLIDE_TANGENT
        elif kind == PGS_CONSTRAINT_TYPE_CONTACT_SPIN:
            parent = row_parent[world, i]
            load = lam[world, parent]
            if patches != 0:
                part_load = float(0.0)
                for j in range(lane, m, LANES):
                    if _in_ring(row_type, ring, patches, world, parent, j):
                        part_load += lam[world, j]
                load = wp.tile_extract(wp.tile_sum(wp.tile(part_load)), 0)
            bound = wp.max(row_mu[world, i] * load, 0.0)
            tau = lam[world, i]
            part = float(0.0)
            for j in range(lane, m, LANES):
                part += C[world, i, j] * lam[world, j]
            w_i = rhs[world, i] + wp.tile_extract(wp.tile_sum(wp.tile(part)), 0)
            if bound > 0.0 and C[world, i, i] > 0.0:
                if spin_sticks(tau, w_i, C[world, i, i], bound, slide_tolerance):
                    reg = regularization * C[world, i, i]
                    for j in range(lane, m, LANES):
                        M[world, i, j] = C[world, i, j] + wp.where(i == j, reg, 0.0)
                    if lane == 0:
                        row_class[world, i] = ROW_SPIN_STICK
                else:
                    slope = -wp.sign(tau) * wp.max(row_mu[world, i], 0.0)
                    for j in range(lane, m, LANES):
                        M[world, i, j] = wp.where(j == i, 1.0, 0.0) + wp.where(
                            _in_ring(row_type, ring, patches, world, parent, j), slope, 0.0
                        )
                    if lane == 0:
                        row_class[world, i] = ROW_SPIN_SLIDE
        elif kind == PGS_CONSTRAINT_TYPE_TORSION and torsion != 0:
            bound = spin_bound(
                world, i, m, row_type, row_parent, row_mu, torsion_group, torsion_radius, lam, slide_tolerance
            )
            tau = lam[world, i]
            part = float(0.0)
            for j in range(lane, m, LANES):
                part += C[world, i, j] * lam[world, j]
            w_i = rhs[world, i] + wp.tile_extract(wp.tile_sum(wp.tile(part)), 0)
            if bound > 0.0 and C[world, i, i] > 0.0:
                if spin_sticks(tau, w_i, C[world, i, i], bound, slide_tolerance):
                    reg = regularization * C[world, i, i]
                    for j in range(lane, m, LANES):
                        M[world, i, j] = C[world, i, j] + wp.where(i == j, reg, 0.0)
                    if lane == 0:
                        row_class[world, i] = ROW_SPIN_STICK
                else:
                    sign_radius = wp.sign(tau) * torsion_radius[world, i]
                    for j in range(lane, m, LANES):
                        M[world, i, j] = spin_slide_entry(
                            world, i, j, m, sign_radius, row_type, row_parent, row_mu, torsion_group, lam
                        )
                    if lane == 0:
                        row_class[world, i] = ROW_SPIN_SLIDE
        else:
            unsupported += 1
            if lane == 0:
                row_class[world, i] = ROW_UNSUPPORTED
    _barrier()
    for i in range(m):
        if _immobile_held(row_class[world, i], C[world, i, i]):
            for j in range(lane, m, LANES):
                M[world, i, j] = wp.where(i == j, 1.0, 0.0)
    _barrier()
    if lane == 0:
        for i in range(m):
            perm[world, i] = i
            if _immobile_held(row_class[world, i], C[world, i, i]):
                row_class[world, i] = ROW_FROZEN
    _barrier()

    # LU with partial pivoting: lane i % LANES owns row i during elimination.
    singular = int(0)
    for k in range(m):
        best = float(-1.0)
        best_row = k
        for i in range(k + (lane - k % LANES + LANES) % LANES, m, LANES):
            value = wp.abs(M[world, i, k])
            if value > best:
                best = value
                best_row = i
        best_tile = wp.tile(best)
        winner = wp.tile_extract(wp.tile_argmax(best_tile), 0)
        pivot = wp.tile_extract(wp.tile(best_row), winner)
        if pivot != k:
            for j in range(lane, m, LANES):
                tmp = M[world, k, j]
                M[world, k, j] = M[world, pivot, j]
                M[world, pivot, j] = tmp
            if lane == 0:
                tmp_p = perm[world, k]
                perm[world, k] = perm[world, pivot]
                perm[world, pivot] = tmp_p
        _barrier()
        diag = M[world, k, k]
        if diag == 0.0:
            singular += 1
            diag = 1.0
        _barrier()
        if lane == 0 and M[world, k, k] == 0.0:
            M[world, k, k] = 1.0
        inv = 1.0 / diag
        for i in range(k + 1 + ((lane - (k + 1) % LANES + LANES) % LANES), m, LANES):
            factor = M[world, i, k] * inv
            M[world, i, k] = factor
            if factor != 0.0:
                for j in range(k + 1, m):
                    M[world, i, j] = M[world, i, j] - factor * M[world, k, j]
    _barrier()

    _solve_transposed_tiled(M, perm, world, lane, m, lam_bar, z, u)
    corrections = refinement
    if error:
        corrections += 1
    for i in range(lane, m, LANES):
        r[world, i] = u[world, i]
    _barrier()
    for correction in range(corrections):
        if lane == 0:
            # Tangent rows also write their radial row's entry, so one lane applies the damping.
            _apply_damping_transposed(world, m, regularization, row_class, C, lam, r)
        _barrier()
        _solve_transposed_tiled(M, perm, world, lane, m, r, z, r)
        if correction < refinement:
            for i in range(lane, m, LANES):
                u[world, i] = u[world, i] + r[world, i]
            _barrier()
        else:
            delta_sq = float(0.0)
            u_sq = float(0.0)
            for i in range(lane, m, LANES):
                for j in range(m):
                    delta_sq += r[world, i] * C[world, i, j] * r[world, j]
                    u_sq += u[world, i] * C[world, i, j] * u[world, j]
            delta_sq = wp.tile_extract(wp.tile_sum(wp.tile(delta_sq)), 0)
            u_sq = wp.tile_extract(wp.tile_sum(wp.tile(u_sq)), 0)
            if lane == 0:
                error[world] = wp.sqrt(wp.max(delta_sq, 0.0) / wp.max(u_sq, 1.0e-30))

    for i in range(m):
        cls = row_class[world, i]
        b = float(0.0)
        if cls == ROW_ACTIVE or cls == ROW_STICK or cls == ROW_SPIN_STICK:
            b = -u[world, i]
            if cls == ROW_ACTIVE and lane == 0:
                compliance = regularized_compliance(world, i, regularize, row_type, row_w)
                if compliance != 0.0:
                    row_diag_bar[world, i] = row_diag_bar[world, i] + b * compliance * lam[world, i]
        elif cls == ROW_SLIDE_RADIAL:
            t0 = lam[world, i]
            t1 = lam[world, i + 1]
            b = (t1 / wp.sqrt(t0 * t0 + t1 * t1)) * u[world, i + 1]
        elif cls == ROW_SLIDE_TANGENT:
            t0 = lam[world, i - 1]
            t1 = lam[world, i]
            b = -(t0 / wp.sqrt(t0 * t0 + t1 * t1)) * u[world, i]
        if b != 0.0:
            if lane == 0:
                rhs_bar[world, i] = rhs_bar[world, i] + b
            for j in range(lane, m, LANES):
                C_bar[world, i, j] = C_bar[world, i, j] + b * lam[world, j]
    if unsupported > 0 or singular > 0:
        for i in range(lane, m, LANES):
            rhs_bar[world, i] = wp.nan
        if lane == 0:
            if error:
                error[world] = wp.nan
            wp.atomic_add(status, 0, unsupported)
            wp.atomic_add(status, 1, singular)
