# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Log-barrier adjoint of the differentiable Steel PGS solve.

The forward stays the hard PGS solve. The backward replaces its impulses by the solution ``p`` of a barrier problem
on the same rows, ``v = b + C p`` with, per contact witness,

- normal impulse and slack ``p_n v_n = e``;
- friction on the Lorentz cone of radius ``r = mu p_n``: ``r eta + t . v_t = 2 e`` and ``r v_t + eta t = 0``,
  where with friction patches ``p_n`` is the pooled load of the witness's region (its ring of normal slots),

where ``e`` is the barrier energy of the witness. Active joint-limit and velocity-limit rows, every mimic row and
sticking spin rows are held as equalities ``v_i = 0``, inactive limit rows as ``p_i = 0``; a world with a stuck
velocity-limit row (see ``differentiable_implicit``) is left to the implicit adjoint. A sliding spin row keeps
``tau = s r (mu sum p_n - sum |t|)`` over its group. Free-body rolling pairs and spin rows held at their bound keep
``|r| = mu_r p_n`` with ``r`` parallel to its velocity, and ``tau = s mu_s p_n``, with ``p_n`` pooled as for
friction. Contact rows the forward regularizes
add its compliance ``D_i`` to their mobility. A bounded Mehrotra predictor-corrector, warm-started from the hard
impulses lifted into the cone interior, solves the equations; the implicit derivative at its lowest-residual iterate
gives the VJP. This follows the serial Metal backward of skild-ai/steel-metal (``ContactBlocks.metal``,
``solve_contact_world``).

With ``redundant_split="sweep"``, redundant normal rows next to sliding point friction keep the forward's impulse
split in the solve and the VJP (``differentiable_split``).
"""

from __future__ import annotations

import warp as wp

from .differentiable_implicit import (
    LIMIT_ROW_HELD,
    LIMIT_ROW_STUCK,
    limit_row_state,
    regularized_compliance,
    ring_load,
    spin_bound,
)
from .kernels import (
    PGS_CONSTRAINT_TYPE_CONTACT,
    PGS_CONSTRAINT_TYPE_CONTACT_ROLLING,
    PGS_CONSTRAINT_TYPE_CONTACT_SPIN,
    PGS_CONSTRAINT_TYPE_FRICTION,
    PGS_CONSTRAINT_TYPE_JOINT_LIMIT,
    PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT,
    PGS_CONSTRAINT_TYPE_MIMIC,
    PGS_CONSTRAINT_TYPE_TORSION,
    WARP_DETERMINISM_OFF,
)

wp.set_module_options({"enable_backward": False, **WARP_DETERMINISM_OFF})

# Slot kinds of the compacted barrier system.
SLOT_NORMAL = wp.constant(0)
SLOT_CONE = wp.constant(1)
SLOT_TANGENT = wp.constant(2)
SLOT_LIMIT = wp.constant(3)
SLOT_SPIN = wp.constant(4)
# A sliding free-body rolling pair: |r| = mu p_n on its first slot, r parallel to v on its second.
SLOT_ROLL_RADIAL = wp.constant(5)
SLOT_ROLL_ALIGN = wp.constant(6)
# A free-body spin row at its bound: tau = s mu p_n.
SLOT_BOX = wp.constant(7)
# A held row that repeats or opposes an earlier held row exactly: its impulse stays zero.
SLOT_PINNED = wp.constant(8)

# Rows of the per-world vector scratch.
V_P = wp.constant(0)
V_V = wp.constant(1)
V_DP = wp.constant(2)
V_DV = wp.constant(3)
V_MISMATCH = wp.constant(4)
V_B = wp.constant(5)
V_BEST_P = wp.constant(6)
V_BEST_V = wp.constant(7)
V_AFFINE_DP = wp.constant(8)
V_AFFINE_DV = wp.constant(9)
V_RHS = wp.constant(10)
V_ENERGY = wp.constant(11)
V_MU = wp.constant(12)
V_SLOPE = wp.constant(13)
V_ETA = wp.constant(14)
V_DETA = wp.constant(15)
V_R0 = wp.constant(16)
V_BEST_ETA = wp.constant(17)
V_AFFINE_DETA = wp.constant(18)
# d bias / d C_ii through the smooth gap's width.
V_WIDTH_SLOPE = wp.constant(19)
# s r of a sliding spin row.
V_SPIN = wp.constant(20)
# Slot of the normal row a free-body rolling or spin slot loads.
V_PARENT = wp.constant(21)
# Ring label of normal and cone slots: friction patches pool a region's normal impulses in its cones' radius.
V_RING = wp.constant(22)
# Normal slots' complementarity residuals with the sweep-conserved split's combination replaced (_error).
V_SPLIT = wp.constant(23)
VECTOR_ROWS = 24

# The sweep-conserved split in slot order (redundant_split="sweep"): rows l < SPLIT_SLOTS of ``split_slot`` hold the
# split's z vectors, rows SPLIT_SLOTS + l its y vectors, and row 2 SPLIT_SLOTS the targets c_l = y_l^T lambda of the
# forward's impulses. SPLIT_SLOTS is differentiable_split's SPLIT_MAX.
SPLIT_SLOTS = wp.constant(8)

BARRIER_DAMPED = wp.constant(4)
BARRIER_HARD_ROWS = wp.constant(8)

_TINY_MOBILITY = wp.constant(wp.float64(1.0e-10))


@wp.kernel
def barrier_row_pairs(
    contact_count: wp.array[int],
    contact_world: wp.array[int],
    contact_slot: wp.array[int],
    contact_path: wp.array[int],
    shape0: wp.array[int],
    shape1: wp.array[int],
    # outputs
    pair_a: wp.array2d[int],
    pair_b: wp.array2d[int],
):
    """Shape pair of each dense contact normal row, so a pair's barrier energy splits across its witnesses."""
    c = wp.tid()
    if c >= wp.min(contact_count[0], shape0.shape[0]):
        return
    slot = contact_slot[c]
    if contact_path[c] < 0 or contact_path[c] > 1 or slot < 0:
        return
    world = contact_world[c]
    pair_a[world, slot] = shape0[c]
    pair_b[world, slot] = shape1[c]


@wp.kernel
def clear_row_pairs(pair_a: wp.array2d[int], pair_b: wp.array2d[int]):
    world, row = wp.tid()
    pair_a[world, row] = -1
    pair_b[world, row] = -1


@wp.func
def _block(kind: int) -> int:
    if kind == SLOT_CONE:
        return 3
    return 1


@wp.func
def _mobile(Wm: wp.array3d[wp.float64], world: int, a: int) -> bool:
    return Wm[world, a, a] >= _TINY_MOBILITY


@wp.func
def _in_ring(kinds: wp.array2d[int], vec: wp.array3d[wp.float64], world: int, a: int, j: int) -> bool:
    kind = kinds[world, j]
    return (kind == SLOT_NORMAL or kind == SLOT_CONE) and vec[world, V_RING, j] == vec[world, V_RING, a]


@wp.func
def _load(kinds: wp.array2d[int], vec: wp.array3d[wp.float64], world: int, k: int, row: int, a: int) -> wp.float64:
    """Sum of ``vec[row]`` over the normal slots of slot ``a``'s ring; ``vec[row, a]`` without patches."""
    total = wp.float64(0.0)
    for j in range(k):
        if _in_ring(kinds, vec, world, a, j):
            total += vec[world, row, j]
    return total


@wp.func_native(
    """
#if defined(__CUDA_ARCH__)
__syncthreads();
#endif
"""
)
def _sync(): ...


@wp.func_native(
    """
auto v = x;
#if defined(__CUDA_ARCH__)
for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
#endif
return v;
"""
)
def _warp_sum(x: wp.float64) -> wp.float64: ...


@wp.func_native(
    """
auto v = x;
#if defined(__CUDA_ARCH__)
for (int o = 16; o > 0; o >>= 1) v = fmax(v, __shfl_xor_sync(0xffffffff, v, o));
#endif
return v;
"""
)
def _warp_max(x: wp.float64) -> wp.float64: ...


@wp.func_native(
    """
auto v = x;
#if defined(__CUDA_ARCH__)
for (int o = 16; o > 0; o >>= 1) v = fmin(v, __shfl_xor_sync(0xffffffff, v, o));
#endif
return v;
"""
)
def _warp_min(x: wp.float64) -> wp.float64: ...


@wp.func_native(
    """
auto v = value;
int r = row;
int l = lane;
#if defined(__CUDA_ARCH__)
for (int o = 16; o > 0; o >>= 1) {
    auto ov = __shfl_xor_sync(0xffffffff, v, o);
    int orow = __shfl_xor_sync(0xffffffff, r, o);
    int ol = __shfl_xor_sync(0xffffffff, l, o);
    if (ov > v || (ov == v && ol < l)) {
        v = ov;
        r = orow;
        l = ol;
    }
}
#endif
return r;
"""
)
def _warp_argmax_row(value: wp.float64, row: int, lane: int) -> int: ...


# One-warp worlds reduce with shuffles; wider blocks reduce through shared-memory tiles.
@wp.func
def _sum(x: wp.float64, lanes: int) -> wp.float64:
    if lanes == 32:
        return _warp_sum(x)
    return wp.tile_extract(wp.tile_sum(wp.tile(x)), 0)


@wp.func
def _max(x: wp.float64, lanes: int) -> wp.float64:
    if lanes == 32:
        return _warp_max(x)
    return wp.tile_extract(wp.tile_max(wp.tile(x)), 0)


@wp.func
def _min(x: wp.float64, lanes: int) -> wp.float64:
    if lanes == 32:
        return _warp_min(x)
    return wp.tile_extract(wp.tile_min(wp.tile(x)), 0)


@wp.func
def _argmax_row(value: wp.float64, row: int, lane: int, lanes: int) -> int:
    """The row of the largest value, the lowest lane on ties."""
    if lanes == 32:
        return _warp_argmax_row(value, row, lane)
    winner = wp.tile_extract(wp.tile_argmax(wp.tile(value)), 0)
    return wp.tile_extract(wp.tile(row), winner)


@wp.func
def _row_dot(
    M: wp.array3d[wp.float64],
    vec: wp.array3d[wp.float64],
    world: int,
    i: int,
    row: int,
    start: int,
    end: int,
    lane: int,
    lanes: int,
) -> wp.float64:
    """sum_j M[i, j] vec[row, j] over [start, end); lanes split the columns, so reads are coalesced."""
    part = wp.float64(0.0)
    for j in range(start + lane, end, lanes):
        part += M[world, i, j] * vec[world, row, j]
    return _sum(part, lanes)


@wp.func
def _split_load(kind: int) -> bool:
    return kind == SLOT_NORMAL or kind == SLOT_CONE


@wp.func
def _split_project(
    world: int,
    k: int,
    lane: int,
    lanes: int,
    kinds: wp.array2d[int],
    vec: wp.array3d[wp.float64],
    split_n: int,
    split_slot: wp.array3d[wp.float64],
    src: int,
    with_target: int,
):
    """Replace the redundant split's equations in ``vec[src]`` (normal-slot residuals ``p_a v_a - e`` or their
    Newton right-hand side) by the sweep's condition: ``r -= Zs (Z'^T r)`` with ``Zs_a = z_a p_a`` and
    ``Z'_a = z_a / p_a``, which removes exactly the combination the barrier's soft terms decide; with
    ``with_target`` it adds ``Zs (c - Y^T p)``, the Newton step's part that moves ``y^T p`` to the forward's ``c``."""
    zero = wp.float64(0.0)
    for l in range(split_n):
        part = zero
        drift = zero
        for a in range(lane, k, lanes):
            za = split_slot[world, l, a]
            if za != zero and _split_load(kinds[world, a]):
                part += za / vec[world, V_P, a] * vec[world, src, a]
            drift += split_slot[world, SPLIT_SLOTS + l, a] * vec[world, V_P, a]
        gamma = _sum(part, lanes)
        coefficient = -gamma
        if with_target != 0:
            coefficient += split_slot[world, 2 * SPLIT_SLOTS, l] - _sum(drift, lanes)
        _sync()
        for a in range(lane, k, lanes):
            za = split_slot[world, l, a]
            if za != zero and _split_load(kinds[world, a]):
                vec[world, src, a] = vec[world, src, a] + za * vec[world, V_P, a] * coefficient
        _sync()


@wp.func
def _split_drift(
    world: int,
    k: int,
    lane: int,
    lanes: int,
    vec: wp.array3d[wp.float64],
    split_n: int,
    split_slot: wp.array3d[wp.float64],
) -> wp.float64:
    """Largest ``|y_l^T p - c_l|`` (velocity units): how far the barrier's split is from the forward's."""
    worst = wp.float64(0.0)
    for l in range(split_n):
        drift = wp.float64(0.0)
        for a in range(lane, k, lanes):
            drift += split_slot[world, SPLIT_SLOTS + l, a] * vec[world, V_P, a]
        worst = wp.max(worst, wp.abs(_sum(drift, lanes) - split_slot[world, 2 * SPLIT_SLOTS, l]))
    return worst


@wp.func
def _cone_slot(kinds: wp.array2d[int], world: int, tangent: int) -> int:
    if kinds[world, tangent - 1] == SLOT_CONE:
        return tangent - 1
    return tangent - 2


@wp.func
def _spin_member(
    world: int,
    c: int,
    spin_slot: int,
    kinds: wp.array2d[int],
    slot_row: wp.array2d[int],
    torsion_group: wp.array2d[int],
) -> bool:
    kind = kinds[world, c]
    if kind != SLOT_NORMAL and kind != SLOT_CONE:
        return False
    return torsion_group[world, slot_row[world, c]] == slot_row[world, spin_slot]


@wp.func
def _spin_residual(
    world: int,
    a: int,
    k: int,
    kinds: wp.array2d[int],
    slot_row: wp.array2d[int],
    torsion_group: wp.array2d[int],
    vec: wp.array3d[wp.float64],
) -> wp.float64:
    """``tau - s r (mu sum p_n - sum |t|)`` of the sliding spin slot ``a``."""
    load = wp.float64(0.0)
    sliding = wp.float64(0.0)
    for c in range(k):
        if _spin_member(world, c, a, kinds, slot_row, torsion_group):
            load += vec[world, V_P, c]
            if kinds[world, c] == SLOT_CONE:
                t1 = vec[world, V_P, c + 1]
                t2 = vec[world, V_P, c + 2]
                sliding += wp.sqrt(t1 * t1 + t2 * t2)
    return vec[world, V_P, a] - vec[world, V_SPIN, a] * (vec[world, V_MU, a] * load - sliding)


@wp.func
def _angular_residual(world: int, a: int, k: int, kinds: wp.array2d[int], vec: wp.array3d[wp.float64]) -> wp.float64:
    """Residual of a sliding rolling or bounded spin slot's equation."""
    kind = kinds[world, a]
    pn = _load(kinds, vec, world, k, V_P, int(vec[world, V_PARENT, a]))
    if kind == SLOT_ROLL_RADIAL:
        r1 = vec[world, V_P, a]
        r2 = vec[world, V_P, a + 1]
        return wp.sqrt(r1 * r1 + r2 * r2) - vec[world, V_MU, a] * pn
    if kind == SLOT_ROLL_ALIGN:
        return vec[world, V_P, a - 1] * vec[world, V_V, a] - vec[world, V_P, a] * vec[world, V_V, a - 1]
    return vec[world, V_P, a] - vec[world, V_SPIN, a] * vec[world, V_MU, a] * pn


@wp.func
def _is_angular(kind: int) -> bool:
    return kind == SLOT_ROLL_RADIAL or kind == SLOT_ROLL_ALIGN or kind == SLOT_BOX


@wp.func
def _error(
    world: int,
    k: int,
    lane: int,
    lanes: int,
    kinds: wp.array2d[int],
    Wm: wp.array3d[wp.float64],
    vec: wp.array3d[wp.float64],
    slot_row: wp.array2d[int],
    torsion_group: wp.array2d[int],
    split_n: int,
    split_slot: wp.array3d[wp.float64],
) -> wp.float64:
    """Largest scaled residual in velocity units; also stores the mismatch ``v - b - W p``.

    With the sweep-conserved split, the normal slots' complementarity residuals are taken with the split's
    combination replaced by the condition ``y^T p = c`` (see ``_split_project``)."""
    for i in range(lane, k, lanes):
        value = vec[world, V_V, i] - vec[world, V_B, i]
        for j in range(k):
            value -= Wm[world, i, j] * vec[world, V_P, j]
        vec[world, V_MISMATCH, i] = value
    _sync()
    worst = wp.float64(0.0)
    if split_n > 0:
        for a in range(lane, k, lanes):
            vec[world, V_SPLIT, a] = vec[world, V_P, a] * vec[world, V_V, a] - vec[world, V_ENERGY, a]
        _sync()
        _split_project(world, k, lane, lanes, kinds, vec, split_n, split_slot, V_SPLIT, 0)
        worst = _split_drift(world, k, lane, lanes, vec, split_n, split_slot)
    for a in range(lane, k, lanes):
        kind = kinds[world, a]
        if kind == SLOT_TANGENT:
            continue
        z = wp.float64(0.0)
        scale_b = wp.float64(1.0) + wp.abs(vec[world, V_B, a])
        if kind == SLOT_LIMIT:
            z = wp.max(wp.abs(vec[world, V_V, a]), wp.abs(vec[world, V_MISMATCH, a]))
        elif kind == SLOT_PINNED:
            z = wp.max(wp.abs(vec[world, V_P, a]), wp.abs(vec[world, V_MISMATCH, a]))
        elif kind == SLOT_SPIN:
            z = wp.abs(_spin_residual(world, a, k, kinds, slot_row, torsion_group, vec))
            z = wp.max(z, wp.abs(vec[world, V_MISMATCH, a]))
        elif _is_angular(kind):
            z = wp.max(wp.abs(_angular_residual(world, a, k, kinds, vec)), wp.abs(vec[world, V_MISMATCH, a]))
        elif _mobile(Wm, world, a):
            e = vec[world, V_ENERGY, a]
            pn = vec[world, V_P, a]
            vn = vec[world, V_V, a]
            floor = wp.sqrt(e / Wm[world, a, a])
            complementarity = pn * vn - e
            if split_n > 0:
                complementarity = vec[world, V_SPLIT, a]
            z = wp.abs(complementarity) / (pn + floor)
            z = wp.max(z, wp.abs(vec[world, V_MISMATCH, a]))
            if kind == SLOT_CONE:
                mu = vec[world, V_MU, a]
                r = mu * _load(kinds, vec, world, k, V_P, a)
                eta = vec[world, V_ETA, a]
                t1 = vec[world, V_P, a + 1]
                t2 = vec[world, V_P, a + 2]
                v1 = vec[world, V_V, a + 1]
                v2 = vec[world, V_V, a + 2]
                scale = r + floor
                if mu > wp.float64(0.0):
                    z = wp.max(z, wp.abs(r * eta + t1 * v1 + t2 * v2 - wp.float64(2.0) * e) / scale)
                    c1 = r * v1 + eta * t1
                    c2 = r * v2 + eta * t2
                    z = wp.max(z, wp.sqrt(c1 * c1 + c2 * c2) / scale)
                else:
                    z = wp.max(z, wp.max(wp.abs(t1), wp.abs(t2)))
                b1 = vec[world, V_B, a + 1]
                b2 = vec[world, V_B, a + 2]
                scale_b = wp.float64(1.0) + wp.sqrt(vec[world, V_B, a] * vec[world, V_B, a] + b1 * b1 + b2 * b2)
                z = wp.max(z, wp.max(wp.abs(vec[world, V_MISMATCH, a + 1]), wp.abs(vec[world, V_MISMATCH, a + 2])))
        z = z / scale_b
        if not wp.isfinite(z):
            z = wp.float64(1.0e300)
        worst = wp.max(worst, z)
    return _max(worst, lanes)


@wp.func
def _factor(
    world: int,
    k: int,
    lane: int,
    lanes: int,
    kinds: wp.array2d[int],
    Wm: wp.array3d[wp.float64],
    vec: wp.array3d[wp.float64],
    damping: wp.float64,
    Am: wp.array3d[wp.float64],
    perm: wp.array2d[int],
    slot_row: wp.array2d[int],
    torsion_group: wp.array2d[int],
    split_n: int,
    split_slot: wp.array3d[wp.float64],
) -> bool:
    """Newton matrix of the reduced equations at the current iterate, LU-factored in place with partial pivoting.

    ``split_n > 0`` adds ``Zs Y^T`` with ``Zs_a = z_a p_a`` on the normal slots (``split_slot``): the
    sweep-conserved split's condition in place of the barrier's own choice of a redundant split (see
    ``pgs_barrier_adjoint``).
    """
    zero = wp.float64(0.0)
    for a in range(k):
        kind = kinds[world, a]
        if kind == SLOT_LIMIT:
            for j in range(lane, k, lanes):
                Am[world, a, j] = Wm[world, a, j]
        elif kind == SLOT_PINNED:
            for j in range(lane, k, lanes):
                Am[world, a, j] = wp.where(j == a, wp.float64(1.0), zero)
        elif kind == SLOT_SPIN:
            sr = vec[world, V_SPIN, a]
            for j in range(lane, k, lanes):
                value = zero
                kj = kinds[world, j]
                if j == a:
                    value = wp.float64(1.0)
                elif kj == SLOT_TANGENT:
                    c = _cone_slot(kinds, world, j)
                    if _spin_member(world, c, a, kinds, slot_row, torsion_group):
                        t1 = vec[world, V_P, c + 1]
                        t2 = vec[world, V_P, c + 2]
                        norm = wp.sqrt(t1 * t1 + t2 * t2)
                        if norm > zero:
                            value = sr * vec[world, V_P, j] / norm
                elif _spin_member(world, j, a, kinds, slot_row, torsion_group):
                    value = -sr * vec[world, V_MU, a]
                Am[world, a, j] = value
        elif kind == SLOT_ROLL_RADIAL:
            parent = int(vec[world, V_PARENT, a])
            r1 = vec[world, V_P, a]
            r2 = vec[world, V_P, a + 1]
            norm = wp.max(wp.sqrt(r1 * r1 + r2 * r2), wp.float64(1.0e-30))
            for j in range(lane, k, lanes):
                value = zero
                if j == a:
                    value = r1 / norm
                elif j == a + 1:
                    value = r2 / norm
                if _in_ring(kinds, vec, world, parent, j):
                    value -= vec[world, V_MU, a]
                Am[world, a, j] = value
        elif kind == SLOT_ROLL_ALIGN:
            # d/dp of r1 v2 - r2 v1 with v = b + W p: (v2, -v1) on (r1, r2), plus -r2 W[r1] + r1 W[r2].
            r1 = vec[world, V_P, a - 1]
            r2 = vec[world, V_P, a]
            v1 = vec[world, V_V, a - 1]
            v2 = vec[world, V_V, a]
            for j in range(lane, k, lanes):
                value = -r2 * Wm[world, a - 1, j] + r1 * Wm[world, a, j]
                if j == a - 1:
                    value += v2
                elif j == a:
                    value -= v1
                Am[world, a, j] = value
        elif kind == SLOT_BOX:
            parent = int(vec[world, V_PARENT, a])
            for j in range(lane, k, lanes):
                value = zero
                if j == a:
                    value = wp.float64(1.0)
                if _in_ring(kinds, vec, world, parent, j):
                    value -= vec[world, V_SPIN, a] * vec[world, V_MU, a]
                Am[world, a, j] = value
        elif kind == SLOT_NORMAL:
            pn = vec[world, V_P, a]
            mobile = _mobile(Wm, world, a)
            for j in range(lane, k, lanes):
                value = pn * Wm[world, a, j]
                if j == a:
                    value += vec[world, V_V, a]
                if not mobile:
                    value = wp.where(j == a, wp.float64(1.0), zero)
                Am[world, a, j] = value
        elif kind == SLOT_CONE:
            mu = vec[world, V_MU, a]
            pn = vec[world, V_P, a]
            vn = vec[world, V_V, a]
            v1 = vec[world, V_V, a + 1]
            v2 = vec[world, V_V, a + 2]
            eta = vec[world, V_ETA, a]
            r = mu * _load(kinds, vec, world, k, V_P, a)
            h1 = zero
            h2 = zero
            if r > zero:
                h1 = vec[world, V_P, a + 1] / r
                h2 = vec[world, V_P, a + 2] / r
            mobile = _mobile(Wm, world, a)
            for j in range(lane, k, lanes):
                zn = Wm[world, a, j]
                z1 = Wm[world, a + 1, j]
                z2 = Wm[world, a + 2, j]
                cn = pn * zn
                d = h1 * z1 + h2 * z2
                c1 = r * (z1 - h1 * d)
                c2 = r * (z2 - h2 * d)
                if _in_ring(kinds, vec, world, a, j):
                    c1 += mu * (v1 - eta * h1)
                    c2 += mu * (v2 - eta * h2)
                if j == a:
                    cn += vn
                elif j == a + 1:
                    c1 += eta - h1 * v1
                    c2 -= h2 * v1
                elif j == a + 2:
                    c2 += eta - h2 * v2
                    c1 -= h1 * v2
                if not mobile:
                    cn = wp.where(j == a, wp.float64(1.0), zero)
                if not mobile or mu == zero:
                    c1 = wp.where(j == a + 1, wp.float64(1.0), zero)
                    c2 = wp.where(j == a + 2, wp.float64(1.0), zero)
                Am[world, a, j] = cn
                Am[world, a + 1, j] = c1
                Am[world, a + 2, j] = c2
    _sync()
    if split_n > 0:
        for a in range(k):
            if _split_load(kinds[world, a]):
                for l in range(split_n):
                    za = split_slot[world, l, a] * vec[world, V_P, a]
                    if za != zero:
                        for j in range(lane, k, lanes):
                            Am[world, a, j] = Am[world, a, j] + za * split_slot[world, SPLIT_SLOTS + l, j]
        _sync()
    if damping > zero:
        # Row-relative damping keeps each equation's units and scale.
        for i in range(k):
            part = wp.float64(0.0)
            for j in range(lane, k, lanes):
                part += wp.abs(Am[world, i, j])
            total = _sum(part, lanes)
            if lane == 0:
                Am[world, i, i] = Am[world, i, i] + damping * wp.max(total, wp.float64(1.0e-12))
    if lanes == 32 and k <= 32:
        _sync()
        return _factor_warp(world, k, lane, Am, perm)
    for i in range(lane, k, lanes):
        perm[world, i] = i
    _sync()
    ok = int(1)
    for c in range(k):
        best = wp.float64(-1.0)
        best_row = c
        for i in range(c + (lane - c % lanes + lanes) % lanes, k, lanes):
            value = wp.abs(Am[world, i, c])
            if not wp.isfinite(value):
                value = wp.float64(1.0e300)
            if value > best:
                best = value
                best_row = i
        pivot = _argmax_row(best, best_row, lane, lanes)
        magnitude = _max(best, lanes)
        if not (magnitude > wp.float64(1.0e-30)) or not (magnitude < wp.float64(1.0e300)):
            ok = 0
            break
        if pivot != c:
            for j in range(lane, k, lanes):
                tmp = Am[world, c, j]
                Am[world, c, j] = Am[world, pivot, j]
                Am[world, pivot, j] = tmp
            if lane == 0:
                tmp_p = perm[world, c]
                perm[world, c] = perm[world, pivot]
                perm[world, pivot] = tmp_p
        _sync()
        inv = wp.float64(1.0) / Am[world, c, c]
        n = k - c - 1
        # Lanes split the trailing block element-wise, consecutive lanes on consecutive columns.
        for e in range(lane, n * n, lanes):
            i = c + 1 + e // n
            j = c + 1 + e % n
            Am[world, i, j] = Am[world, i, j] - Am[world, i, c] * inv * Am[world, c, j]
        _sync()
        for i in range(c + 1 + lane, k, lanes):
            Am[world, i, c] = Am[world, i, c] * inv
        _sync()
    return ok != 0


@wp.func_native(
    """
#if defined(__CUDA_ARCH__)
const unsigned full = 0xffffffffu;
double r[32];
#pragma unroll
for (int j = 0; j < 32; ++j) {
    r[j] = (lane < k && j < k) ? wp::index(Am, world, lane, j) : 0.0;
}
bool active = lane < k;
int position = -1;
int ok = 1;
#pragma unroll
for (int c = 0; c < 32; ++c) {
    if (c >= k) {
        break;
    }
    double v = -1.0;
    if (active) {
        v = fabs(r[c]);
        if (!isfinite(v)) {
            v = 1.0e300;
        }
    }
    double best = v;
    int best_lane = lane;
    for (int o = 16; o > 0; o >>= 1) {
        double other = __shfl_xor_sync(full, best, o);
        int other_lane = __shfl_xor_sync(full, best_lane, o);
        if (other > best || (other == best && other_lane < best_lane)) {
            best = other;
            best_lane = other_lane;
        }
    }
    if (!(best > 1.0e-30) || !(best < 1.0e300)) {
        ok = 0;
        break;
    }
    if (lane == best_lane) {
        active = false;
        position = c;
    }
    double inv = 1.0 / __shfl_sync(full, r[c], best_lane);
    double factor = r[c] * inv;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        if (j > c && j < k) {
            double pivot_value = __shfl_sync(full, r[j], best_lane);
            if (active) {
                r[j] = r[j] - factor * pivot_value;
            }
        }
    }
    if (active) {
        r[c] = factor;
    }
}
if (ok != 0 && position >= 0) {
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        if (j < k) {
            wp::index(Am, world, position, j) = r[j];
        }
    }
    wp::index(perm, world, position) = lane;
}
return ok;
#else
return 0;
#endif
"""
)
def _factor_warp_native(world: int, k: int, lane: int, Am: wp.array3d[wp.float64], perm: wp.array2d[int]) -> int: ...


@wp.func
def _factor_warp(world: int, k: int, lane: int, Am: wp.array3d[wp.float64], perm: wp.array2d[int]) -> bool:
    """_factor's pivoted LU for one warp and up to 32 slots, each lane holding one row in registers.

    Pivoting picks a lane instead of swapping rows; the factors are written back in pivot order, so ``Am`` and
    ``perm`` read as the block path leaves them. Ties pick the lowest original row.
    """
    ok = _factor_warp_native(world, k, lane, Am, perm)
    _sync()
    return ok != 0


@wp.func
def _solve(
    world: int,
    k: int,
    lane: int,
    lanes: int,
    Am: wp.array3d[wp.float64],
    perm: wp.array2d[int],
    vec: wp.array3d[wp.float64],
):
    """V_DP = A^-1 V_RHS with P A = L U."""
    for i in range(lane, k, lanes):
        vec[world, V_DP, i] = vec[world, V_RHS, perm[world, i]]
    _sync()
    for j in range(k):
        x = vec[world, V_DP, j]
        for i in range(j + 1 + lane, k, lanes):
            vec[world, V_DP, i] = vec[world, V_DP, i] - Am[world, i, j] * x
        _sync()
    for jj in range(k):
        j = k - 1 - jj
        x = vec[world, V_DP, j] / Am[world, j, j]
        _sync()
        if lane == 0:
            vec[world, V_DP, j] = x
        for i in range(lane, j, lanes):
            vec[world, V_DP, i] = vec[world, V_DP, i] - Am[world, i, j] * x
        _sync()


@wp.func
def _direction(
    world: int,
    k: int,
    lane: int,
    lanes: int,
    kinds: wp.array2d[int],
    Wm: wp.array3d[wp.float64],
    Am: wp.array3d[wp.float64],
    perm: wp.array2d[int],
    vec: wp.array3d[wp.float64],
    target_scale: wp.float64,
    correct: int,
    slot_row: wp.array2d[int],
    torsion_group: wp.array2d[int],
    split_n: int,
    split_slot: wp.array3d[wp.float64],
):
    """Newton direction towards ``p_n v_n = scale e``; ``correct`` adds the affine step's second-order terms.

    With the sweep-conserved split (``split_n > 0``, factors from ``_factor`` with the same split), the split's
    combination of the normal equations is replaced by ``y^T p = c``."""
    zero = wp.float64(0.0)
    for a in range(lane, k, lanes):
        kind = kinds[world, a]
        if kind == SLOT_LIMIT:
            vec[world, V_RHS, a] = vec[world, V_MISMATCH, a] - vec[world, V_V, a]
        elif kind == SLOT_PINNED:
            vec[world, V_RHS, a] = -vec[world, V_P, a]
        elif kind == SLOT_SPIN:
            vec[world, V_RHS, a] = -_spin_residual(world, a, k, kinds, slot_row, torsion_group, vec)
        elif _is_angular(kind):
            rhs_a = -_angular_residual(world, a, k, kinds, vec)
            if kind == SLOT_ROLL_ALIGN:
                # The velocity mismatch enters through d/dv: -r2 on v1, r1 on v2.
                rhs_a += (
                    -vec[world, V_P, a] * vec[world, V_MISMATCH, a - 1]
                    + vec[world, V_P, a - 1] * vec[world, V_MISMATCH, a]
                )
            vec[world, V_RHS, a] = rhs_a
        elif kind == SLOT_NORMAL or kind == SLOT_CONE:
            e = target_scale * vec[world, V_ENERGY, a]
            pn = vec[world, V_P, a]
            vn = vec[world, V_V, a]
            cx = zero
            if correct != 0:
                cx = vec[world, V_AFFINE_DP, a] * vec[world, V_AFFINE_DV, a]
            vec[world, V_RHS, a] = e - pn * vn + pn * vec[world, V_MISMATCH, a] - cx
            if kind == SLOT_CONE:
                mu = vec[world, V_MU, a]
                r = mu * _load(kinds, vec, world, k, V_P, a)
                eta = vec[world, V_ETA, a]
                t1 = vec[world, V_P, a + 1]
                t2 = vec[world, V_P, a + 2]
                v1 = vec[world, V_V, a + 1]
                v2 = vec[world, V_V, a + 2]
                m1 = vec[world, V_MISMATCH, a + 1]
                m2 = vec[world, V_MISMATCH, a + 2]
                cy = zero
                cz1 = zero
                cz2 = zero
                if correct != 0:
                    dpn = _load(kinds, vec, world, k, V_AFFINE_DP, a)
                    dp1 = vec[world, V_AFFINE_DP, a + 1]
                    dp2 = vec[world, V_AFFINE_DP, a + 2]
                    dv1 = vec[world, V_AFFINE_DV, a + 1]
                    dv2 = vec[world, V_AFFINE_DV, a + 2]
                    dh = vec[world, V_AFFINE_DETA, a]
                    cy = mu * dpn * dh + dp1 * dv1 + dp2 * dv2
                    cz1 = mu * dpn * dv1 + dh * dp1
                    cz2 = mu * dpn * dv2 + dh * dp2
                r0 = wp.float64(2.0) * e - cy - (r * eta + t1 * v1 + t2 * v2) + t1 * m1 + t2 * m2
                vec[world, V_R0, a] = r0
                if r > zero and mu > zero:
                    vec[world, V_RHS, a + 1] = -cz1 - r * v1 - eta * t1 + r * m1 - t1 * r0 / r
                    vec[world, V_RHS, a + 2] = -cz2 - r * v2 - eta * t2 + r * m2 - t2 * r0 / r
                else:
                    vec[world, V_RHS, a + 1] = -t1
                    vec[world, V_RHS, a + 2] = -t2
            if not _mobile(Wm, world, a):
                for i in range(a, a + _block(kind)):
                    vec[world, V_RHS, i] = zero
    _sync()
    if split_n > 0:
        _split_project(world, k, lane, lanes, kinds, vec, split_n, split_slot, V_RHS, 1)
    _solve(world, k, lane, lanes, Am, perm, vec)
    for i in range(lane, k, lanes):
        value = -vec[world, V_MISMATCH, i]
        for j in range(k):
            value += Wm[world, i, j] * vec[world, V_DP, j]
        vec[world, V_DV, i] = value
    _sync()
    for a in range(lane, k, lanes):
        value = zero
        if kinds[world, a] == SLOT_CONE:
            r = vec[world, V_MU, a] * _load(kinds, vec, world, k, V_P, a)
            if r > zero:
                value = (
                    vec[world, V_R0, a]
                    - vec[world, V_MU, a] * vec[world, V_ETA, a] * _load(kinds, vec, world, k, V_DP, a)
                    - vec[world, V_V, a + 1] * vec[world, V_DP, a + 1]
                    - vec[world, V_V, a + 2] * vec[world, V_DP, a + 2]
                    - vec[world, V_P, a + 1] * (vec[world, V_DV, a + 1] + vec[world, V_MISMATCH, a + 1])
                    - vec[world, V_P, a + 2] * (vec[world, V_DV, a + 2] + vec[world, V_MISMATCH, a + 2])
                ) / r
        vec[world, V_DETA, a] = value
    _sync()


@wp.func
def _cone_step(
    x: wp.float64,
    y1: wp.float64,
    y2: wp.float64,
    dx: wp.float64,
    dy1: wp.float64,
    dy2: wp.float64,
    cap: wp.float64,
) -> wp.float64:
    """Largest step in [0, cap] keeping (x, y) inside the Lorentz cone; the test is monotone along the segment.

    Closed form, with bisection kept for the rare iterate whose root does not confirm."""
    ex = x + cap * dx
    e1 = y1 + cap * dy1
    e2 = y2 + cap * dy2
    if ex > wp.sqrt(e1 * e1 + e2 * e2):
        return cap
    # The boundary crossing is the smallest root in (0, cap] of (x + a dx)^2 = |y + a dy|^2 with x + a dx >= 0.
    zero = wp.float64(0.0)
    qa = dx * dx - dy1 * dy1 - dy2 * dy2
    qb = x * dx - y1 * dy1 - y2 * dy2
    qc = x * x - y1 * y1 - y2 * y2
    disc = qb * qb - qa * qc
    if disc >= zero:
        sq = wp.sqrt(disc)
        q = -(qb + wp.where(qb >= zero, sq, -sq))
        best = cap
        found = int(0)
        for r in range(2):
            root = cap
            if r == 0 and qa != zero:
                root = q / qa
            elif r == 1 and q != zero:
                root = qc / q
            if root > zero and root < best and x + root * dx >= zero:
                best = root
                found = 1
        if found != 0:
            # Step back off the boundary as far as the bisection's final bracket would, then confirm the interior.
            step = best * (wp.float64(1.0) - wp.float64(1.0e-9))
            mx = x + step * dx
            m1 = y1 + step * dy1
            m2 = y2 + step * dy2
            if mx > wp.sqrt(m1 * m1 + m2 * m2):
                return step
    lo = wp.float64(0.0)
    hi = cap
    for _ in range(30):
        mid = wp.float64(0.5) * (lo + hi)
        mx = x + mid * dx
        m1 = y1 + mid * dy1
        m2 = y2 + mid * dy2
        if mx > wp.sqrt(m1 * m1 + m2 * m2):
            lo = mid
        else:
            hi = mid
    return lo


@wp.func
def _step(
    world: int,
    k: int,
    lane: int,
    lanes: int,
    kinds: wp.array2d[int],
    Wm: wp.array3d[wp.float64],
    vec: wp.array3d[wp.float64],
) -> wp.float64:
    cap = wp.float64(1.0)
    zero = wp.float64(0.0)
    for a in range(lane, k, lanes):
        kind = kinds[world, a]
        if (kind != SLOT_NORMAL and kind != SLOT_CONE) or not _mobile(Wm, world, a):
            continue
        pn = vec[world, V_P, a]
        dpn = vec[world, V_DP, a]
        vn = vec[world, V_V, a]
        dvn = vec[world, V_DV, a]
        if dpn < zero:
            cap = wp.min(cap, -pn / dpn)
        if dvn < zero:
            cap = wp.min(cap, -vn / dvn)
        mu = vec[world, V_MU, a]
        if kind == SLOT_CONE and mu > zero:
            cap = _cone_step(
                mu * _load(kinds, vec, world, k, V_P, a),
                vec[world, V_P, a + 1],
                vec[world, V_P, a + 2],
                mu * _load(kinds, vec, world, k, V_DP, a),
                vec[world, V_DP, a + 1],
                vec[world, V_DP, a + 2],
                cap,
            )
            cap = _cone_step(
                vec[world, V_ETA, a],
                vec[world, V_V, a + 1],
                vec[world, V_V, a + 2],
                vec[world, V_DETA, a],
                vec[world, V_DV, a + 1],
                vec[world, V_DV, a + 2],
                cap,
            )
    return _min(cap, lanes)


@wp.func
def _gap(
    world: int,
    k: int,
    lane: int,
    lanes: int,
    kinds: wp.array2d[int],
    Wm: wp.array3d[wp.float64],
    vec: wp.array3d[wp.float64],
    step: wp.float64,
) -> wp.float64:
    total = wp.float64(0.0)
    for a in range(lane, k, lanes):
        kind = kinds[world, a]
        if (kind != SLOT_NORMAL and kind != SLOT_CONE) or not _mobile(Wm, world, a):
            continue
        pn = vec[world, V_P, a] + step * vec[world, V_DP, a]
        vn = vec[world, V_V, a] + step * vec[world, V_DV, a]
        g = pn * vn
        mu = vec[world, V_MU, a]
        if kind == SLOT_CONE and mu > wp.float64(0.0):
            eta = vec[world, V_ETA, a] + step * vec[world, V_DETA, a]
            t1 = vec[world, V_P, a + 1] + step * vec[world, V_DP, a + 1]
            t2 = vec[world, V_P, a + 2] + step * vec[world, V_DP, a + 2]
            v1 = vec[world, V_V, a + 1] + step * vec[world, V_DV, a + 1]
            v2 = vec[world, V_V, a + 2] + step * vec[world, V_DV, a + 2]
            load = _load(kinds, vec, world, k, V_P, a) + step * _load(kinds, vec, world, k, V_DP, a)
            g = (g + mu * load * eta + t1 * v1 + t2 * v2) / wp.float64(3.0)
        total += g
    return _sum(total, lanes)


@wp.func
def _copy_row(world: int, k: int, lane: int, lanes: int, vec: wp.array3d[wp.float64], src: int, dst: int):
    for i in range(lane, k, lanes):
        vec[world, dst, i] = vec[world, src, i]
    _sync()


@wp.kernel
def pgs_barrier_adjoint(
    row_count: wp.array[int],
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    row_mu: wp.array2d[float],
    C: wp.array3d[float],
    rhs: wp.array2d[float],
    rhs_unclamped: wp.array2d[float],
    phi: wp.array2d[float],
    lam: wp.array2d[float],
    lam_bar: wp.array2d[float],
    pair_a: wp.array2d[int],
    pair_b: wp.array2d[int],
    row_diag: wp.array2d[float],
    row_w: wp.array2d[float],
    regularize: int,
    torsion: int,
    torsion_group: wp.array2d[int],
    torsion_radius: wp.array2d[float],
    slide_tolerance: float,
    patches: int,
    ring: wp.array2d[int],
    energy: float,
    baumgarte: float,
    speculative_scale: float,
    dt: float,
    smooth_gap: int,
    max_iterations: int,
    tolerance: float,
    damped_residual: float,
    lanes: int,
    min_slots: int,
    max_slots: int,
    last_band: int,
    Wm: wp.array3d[wp.float64],
    Am: wp.array3d[wp.float64],
    vec: wp.array3d[wp.float64],
    slot_row: wp.array2d[int],
    kinds: wp.array2d[int],
    perm: wp.array2d[int],
    split_count: wp.array[int],
    split_z: wp.array3d[float],
    split_y: wp.array3d[float],
    active_rows: wp.array2d[int],
    active_count: wp.array[int],
    split_slot: wp.array3d[wp.float64],
    split_u: wp.array2d[float],
    # outputs, accumulated
    C_bar: wp.array3d[float],
    rhs_bar: wp.array2d[float],
    phi_bar: wp.array2d[float],
    row_diag_bar: wp.array2d[float],
    barrier_impulse: wp.array2d[float],
    handled: wp.array[int],
    residual: wp.array[float],
    flags: wp.array[int],
    status: wp.array[int],
):
    """One block of ``lanes`` threads per world: barrier solve over its contact and active limit rows, then the VJP
    into C, rhs and the gap.

    A launch handles the worlds with ``min_slots < slots <= max_slots``; the band with ``min_slots < 0`` also handles
    empty and unsupported worlds. Worlds with other row kinds, or above ``max_slots`` in the ``last_band``, are left
    unhandled (``handled = 0``) for the implicit adjoint.
    """
    world, lane = wp.tid()
    m = row_count[world]
    zero = wp.float64(0.0)
    first_band = min_slots < 0
    # Compact the rows into slots: a cone block (normal + both friction rows), a lone normal, or a held limit/mimic row.
    # Every lane walks the rows; lane 0 writes.
    k = int(0)
    friction_rows = int(0)
    paired_rows = int(0)
    unsupported = int(0)
    normal_slot = int(-1)
    for i in range(m):
        kind = row_type[world, i]
        if kind == PGS_CONSTRAINT_TYPE_CONTACT:
            normal_slot = k
            paired = int(0)
            if i + 2 < m:
                if (
                    row_type[world, i + 1] == PGS_CONSTRAINT_TYPE_FRICTION
                    and row_parent[world, i + 1] == i
                    and row_type[world, i + 2] == PGS_CONSTRAINT_TYPE_FRICTION
                    and row_parent[world, i + 2] == i
                ):
                    paired = 1
            if paired != 0:
                if lane == 0:
                    slot_row[world, k] = i
                    kinds[world, k] = SLOT_CONE
                    vec[world, V_RING, k] = wp.float64(wp.where(patches != 0, ring[world, i], i))
                    slot_row[world, k + 1] = i + 1
                    kinds[world, k + 1] = SLOT_TANGENT
                    slot_row[world, k + 2] = i + 2
                    kinds[world, k + 2] = SLOT_TANGENT
                    vec[world, V_MU, k] = wp.float64(wp.max(row_mu[world, i + 1], 0.0))
                k += 3
                paired_rows += 2
            else:
                if lane == 0:
                    slot_row[world, k] = i
                    kinds[world, k] = SLOT_NORMAL
                    vec[world, V_MU, k] = zero
                    vec[world, V_RING, k] = wp.float64(wp.where(patches != 0, ring[world, i], i))
                k += 1
        elif kind == PGS_CONSTRAINT_TYPE_FRICTION:
            friction_rows += 1
        elif (
            kind == PGS_CONSTRAINT_TYPE_JOINT_LIMIT
            or kind == PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT
            or kind == PGS_CONSTRAINT_TYPE_MIMIC
        ):
            state = limit_row_state(kind, world, i, m, C, rhs, lam)
            if state == LIMIT_ROW_HELD:
                if lane == 0:
                    slot_row[world, k] = i
                    kinds[world, k] = SLOT_LIMIT
                k += 1
            elif state == LIMIT_ROW_STUCK:
                unsupported += 1
        elif kind == PGS_CONSTRAINT_TYPE_CONTACT_ROLLING or kind == PGS_CONSTRAINT_TYPE_CONTACT_SPIN:
            # Free-body angular rows follow their contact's normal: sticking ones hold v = 0, those at their bound
            # keep it, and a zero bound keeps them at zero.
            parent = row_parent[world, i]
            mu = wp.max(row_mu[world, i], 0.0)
            bound = mu * wp.max(ring_load(row_type, ring, patches, world, parent, m, lam), 0.0)
            if kind == PGS_CONSTRAINT_TYPE_CONTACT_SPIN:
                tau = lam[world, i]
                if bound > 0.0 and C[world, i, i] > 0.0:
                    if lane == 0:
                        slot_row[world, k] = i
                        vec[world, V_PARENT, k] = wp.float64(normal_slot)
                        vec[world, V_MU, k] = wp.float64(mu)
                        vec[world, V_SPIN, k] = wp.float64(wp.sign(tau))
                        kinds[world, k] = SLOT_LIMIT
                        if wp.abs(tau) >= bound * (1.0 - slide_tolerance):
                            kinds[world, k] = SLOT_BOX
                    k += 1
            elif i == parent + 3 and i + 1 < m and row_type[world, i + 1] == PGS_CONSTRAINT_TYPE_CONTACT_ROLLING:
                r1 = lam[world, i]
                r2 = lam[world, i + 1]
                if bound > 0.0:
                    if lane == 0:
                        slot_row[world, k] = i
                        slot_row[world, k + 1] = i + 1
                        vec[world, V_PARENT, k] = wp.float64(normal_slot)
                        vec[world, V_PARENT, k + 1] = wp.float64(normal_slot)
                        vec[world, V_MU, k] = wp.float64(mu)
                        kinds[world, k] = SLOT_LIMIT
                        kinds[world, k + 1] = SLOT_LIMIT
                        if wp.sqrt(r1 * r1 + r2 * r2) >= bound * (1.0 - slide_tolerance):
                            kinds[world, k] = SLOT_ROLL_RADIAL
                            kinds[world, k + 1] = SLOT_ROLL_ALIGN
                    k += 2
            elif i != parent + 4:
                unsupported += 1
        elif kind == PGS_CONSTRAINT_TYPE_TORSION and torsion != 0:
            # Sticking spin rows hold v = 0 like active limits, sliding ones their bound; a zero bound keeps tau = 0.
            bound = spin_bound(
                world, i, m, row_type, row_parent, row_mu, torsion_group, torsion_radius, lam, slide_tolerance
            )
            tau = lam[world, i]
            if bound > 0.0 and C[world, i, i] > 0.0:
                if lane == 0:
                    slot_row[world, k] = i
                    if wp.abs(tau) < bound * (1.0 - slide_tolerance):
                        kinds[world, k] = SLOT_LIMIT
                    else:
                        kinds[world, k] = SLOT_SPIN
                        vec[world, V_MU, k] = wp.float64(wp.max(row_mu[world, i], 0.0))
                        vec[world, V_SPIN, k] = wp.float64(wp.sign(tau) * torsion_radius[world, i])
                k += 1
        else:
            unsupported += 1
    if first_band:
        for i in range(lane, m, lanes):
            barrier_impulse[world, i] = 0.0
    oversized = k > max_slots and last_band != 0
    if (unsupported > 0 or friction_rows != paired_rows) and not first_band:
        return
    if unsupported > 0 or friction_rows != paired_rows or oversized:
        if lane == 0:
            handled[world] = 0
            residual[world] = 0.0
            flags[world] = flags[world] | BARRIER_HARD_ROWS
            wp.atomic_add(status, 2, 1)
        return
    if k <= min_slots or k > max_slots:
        return
    if k == 0:
        if lane == 0:
            handled[world] = 1
            residual[world] = 0.0
            wp.atomic_add(status, 0, 1)
        return
    _sync()

    # Exactly repeated or opposed held rows, such as the spin rows of a symmetric grasp, would make the Newton matrix
    # singular; with consistent right-hand sides the first carries the impulse. Decide into perm, then apply.
    for a in range(lane, k, lanes):
        pin = int(0)
        if kinds[world, a] == SLOT_LIMIT:
            ra = slot_row[world, a]
            for c in range(a):
                if kinds[world, c] == SLOT_LIMIT:
                    rc = slot_row[world, c]
                    same = rhs[world, ra] == rhs[world, rc]
                    opposed = rhs[world, ra] == -rhs[world, rc]
                    for j in range(m):
                        same = same and C[world, ra, j] == C[world, rc, j]
                        opposed = opposed and C[world, ra, j] == -C[world, rc, j]
                    if same or opposed:
                        pin = 1
        perm[world, a] = pin
    _sync()
    for a in range(lane, k, lanes):
        if perm[world, a] != 0:
            kinds[world, a] = SLOT_PINNED
    _sync()

    for i in range(k):
        ri = slot_row[world, i]
        for j in range(lane, k, lanes):
            Wm[world, i, j] = wp.float64(C[world, ri, slot_row[world, j]])
    _sync()
    for i in range(lane, k, lanes):
        kind_i = kinds[world, i]
        if kind_i == SLOT_NORMAL or kind_i == SLOT_CONE:
            ri = slot_row[world, i]
            compliance = regularized_compliance(world, ri, regularize, row_type, row_w)
            Wm[world, i, i] = Wm[world, i, i] + wp.float64(compliance * row_diag[world, ri])
    for i in range(lane, k, lanes):
        vec[world, V_B, i] = wp.float64(rhs[world, slot_row[world, i]])
        vec[world, V_SLOPE, i] = zero
        vec[world, V_WIDTH_SLOPE, i] = zero
        vec[world, V_ENERGY, i] = zero
        vec[world, V_ETA, i] = zero
    _sync()

    # Energy per witness: the pair's energy split across its witnesses in this world.
    local_energy = wp.float64(0.0)
    for a in range(lane, k, lanes):
        kind = kinds[world, a]
        if kind != SLOT_NORMAL and kind != SLOT_CONE:
            continue
        ia = slot_row[world, a]
        witnesses = int(0)
        for c in range(k):
            kc = kinds[world, c]
            if kc == SLOT_NORMAL or kc == SLOT_CONE:
                ic = slot_row[world, c]
                if pair_a[world, ic] == pair_a[world, ia] and pair_b[world, ic] == pair_b[world, ia]:
                    witnesses += 1
        e = wp.float64(energy) / wp.float64(wp.max(witnesses, 1))
        vec[world, V_ENERGY, a] = e
        w = wp.max(Wm[world, a, a], wp.float64(1.0e-9))
        if _mobile(Wm, world, a):
            local_energy += e
        if smooth_gap != 0 and rhs[world, ia] == rhs_unclamped[world, ia]:
            # Softplus gap of width dt sqrt(mobility e) with a sigmoid-blended Baumgarte slope.
            gap = wp.float64(phi[world, ia])
            h = wp.float64(dt)
            beta = wp.float64(baumgarte)
            spec = wp.float64(speculative_scale)
            width = h * wp.sqrt(w * e)
            s = gap / width
            soft = wp.max(gap, zero) + width * (wp.log(wp.float64(1.0) + wp.exp(-wp.abs(s))) - wp.log(wp.float64(2.0)))
            sigma = wp.float64(1.0) / (wp.float64(1.0) + wp.exp(-s))
            hard_bias = spec * gap / h
            hard_slope = spec / h
            if gap <= zero:
                hard_bias = beta * gap / h
                hard_slope = beta / h
            vec[world, V_B, a] = vec[world, V_B, a] - hard_bias + (beta * gap + (spec - beta) * soft) / h
            vec[world, V_SLOPE, a] = (beta + (spec - beta) * sigma) / h - hard_slope
            if Wm[world, a, a] > wp.float64(1.0e-9):
                # d soft / d width = log(1 + exp(-|s|)) - log 2 + |s| exp(-|s|) / (1 + exp(-|s|)); d width / d C_ii = width / (2 C_ii).
                tail = wp.exp(-wp.abs(s))
                d_soft = (
                    wp.log(wp.float64(1.0) + tail)
                    - wp.log(wp.float64(2.0))
                    + wp.abs(s) * tail / (wp.float64(1.0) + tail)
                )
                vec[world, V_WIDTH_SLOPE, a] = (spec - beta) / h * d_soft * width / (wp.float64(2.0) * w)
    total_energy = _sum(local_energy, lanes)

    # Warm start: hard impulses lifted into the cone interior; zero-load witnesses start at the scalar root.
    for a in range(lane, k, lanes):
        kind = kinds[world, a]
        ia = slot_row[world, a]
        if kind == SLOT_LIMIT or kind == SLOT_SPIN or _is_angular(kind):
            vec[world, V_P, a] = wp.float64(lam[world, ia])
        elif kind == SLOT_PINNED:
            vec[world, V_P, a] = zero
        elif kind == SLOT_NORMAL or kind == SLOT_CONE:
            e = vec[world, V_ENERGY, a]
            w = wp.max(Wm[world, a, a], wp.float64(1.0e-9))
            bn = vec[world, V_B, a]
            root = wp.sqrt(bn * bn + wp.float64(4.0) * w * e)
            scalar_root = wp.float64(2.0) * e / (root + bn)
            if bn < zero:
                scalar_root = (root - bn) / (wp.float64(2.0) * w)
            hard = wp.float64(lam[world, ia])
            pn = scalar_root
            if hard > zero:
                pn = hard
            pn = wp.max(pn, wp.sqrt(e / w))
            if not _mobile(Wm, world, a):
                pn = zero
            vec[world, V_P, a] = pn
    _sync()
    for a in range(lane, k, lanes):
        if kinds[world, a] == SLOT_CONE:
            ia = slot_row[world, a]
            t1 = wp.float64(lam[world, ia + 1])
            t2 = wp.float64(lam[world, ia + 2])
            scale = wp.min(
                wp.float64(1.0),
                wp.float64(0.99)
                * vec[world, V_MU, a]
                * _load(kinds, vec, world, k, V_P, a)
                / wp.max(wp.float64(1.0e-20), wp.sqrt(t1 * t1 + t2 * t2)),
            )
            if not _mobile(Wm, world, a):
                scale = zero
            vec[world, V_P, a + 1] = t1 * scale
            vec[world, V_P, a + 2] = t2 * scale
    _sync()
    for i in range(k):
        value = vec[world, V_B, i] + _row_dot(Wm, vec, world, i, V_P, 0, k, lane, lanes)
        kind = kinds[world, i]
        if (kind == SLOT_NORMAL or kind == SLOT_CONE) and vec[world, V_P, i] > zero:
            e = vec[world, V_ENERGY, i]
            value = wp.max(wp.abs(value), wp.max(e / vec[world, V_P, i], wp.sqrt(Wm[world, i, i] * e)))
        if lane == 0:
            vec[world, V_V, i] = value
    _sync()
    for a in range(lane, k, lanes):
        if kinds[world, a] == SLOT_CONE:
            v1 = vec[world, V_V, a + 1]
            v2 = vec[world, V_V, a + 2]
            floor = wp.sqrt(wp.max(Wm[world, a, a], wp.float64(1.0e-9)) * vec[world, V_ENERGY, a])
            vec[world, V_ETA, a] = wp.sqrt(v1 * v1 + v2 * v2) + wp.max(vec[world, V_V, a], floor)
    _sync()

    # The sweep-conserved split (redundant_split="sweep"): with z a left null vector of the held normal rows' C
    # (differentiable_split), z_a / p_a is a left null vector of the hard part of the normal equations
    # p_a (C dp)_a + v_a dp_a, so the barrier's choice of the split rests on the small v_a / p_a terms alone, and
    # its solution can carry another split than the forward's. The solve and its derivative replace that combination
    # of the equations by y^T p = c = y^T lambda (Newton matrix plus (z_a p_a) y^T), so both keep the forward's split.
    split_n = int(0)
    if split_count:
        split_n = split_count[world]
    if split_n > 0:
        for a in range(lane, k, lanes):
            b_act = int(-1)
            for c_act in range(active_count[world]):
                if active_rows[world, c_act] == slot_row[world, a]:
                    b_act = c_act
            for l in range(split_n):
                za = zero
                ya = zero
                if b_act >= 0:
                    ya = wp.float64(split_y[world, l, b_act])
                    if _split_load(kinds[world, a]):
                        za = wp.float64(split_z[world, l, b_act])
                split_slot[world, l, a] = za
                split_slot[world, SPLIT_SLOTS + l, a] = ya
        _sync()
        for l in range(split_n):
            target = zero
            for a in range(lane, k, lanes):
                target += split_slot[world, SPLIT_SLOTS + l, a] * wp.float64(lam[world, slot_row[world, a]])
            target = _sum(target, lanes)
            if lane == 0:
                split_slot[world, 2 * SPLIT_SLOTS, l] = target
        _sync()

    best = wp.float64(1.0e300)
    for it in range(max_iterations + 1):
        norm = _error(world, k, lane, lanes, kinds, Wm, vec, slot_row, torsion_group, split_n, split_slot)
        if norm < best or it == 0:
            best = norm
            _copy_row(world, k, lane, lanes, vec, V_P, V_BEST_P)
            _copy_row(world, k, lane, lanes, vec, V_V, V_BEST_V)
            _copy_row(world, k, lane, lanes, vec, V_ETA, V_BEST_ETA)
        if norm < wp.float64(tolerance) or it == max_iterations:
            break
        if not _factor(
            world, k, lane, lanes, kinds, Wm, vec, zero, Am, perm, slot_row, torsion_group, split_n, split_slot
        ):
            break
        # Predict the attainable complementarity, then reuse the factors for the centred direction.
        gap = _gap(world, k, lane, lanes, kinds, Wm, vec, zero)
        _direction(
            world, k, lane, lanes, kinds, Wm, Am, perm, vec, zero, 0, slot_row, torsion_group, split_n, split_slot
        )
        _copy_row(world, k, lane, lanes, vec, V_DP, V_AFFINE_DP)
        _copy_row(world, k, lane, lanes, vec, V_DV, V_AFFINE_DV)
        _copy_row(world, k, lane, lanes, vec, V_DETA, V_AFFINE_DETA)
        affine = _step(world, k, lane, lanes, kinds, Wm, vec)
        ratio = wp.clamp(
            _gap(world, k, lane, lanes, kinds, Wm, vec, affine) / wp.max(gap, wp.float64(1.0e-300)),
            zero,
            wp.float64(1.0),
        )
        scale = wp.max(wp.float64(1.0), ratio * ratio * ratio * gap / wp.max(total_energy, wp.float64(1.0e-300)))
        correct = int(0)
        if scale > wp.float64(1.0):
            correct = 1
        _direction(
            world,
            k,
            lane,
            lanes,
            kinds,
            Wm,
            Am,
            perm,
            vec,
            scale,
            correct,
            slot_row,
            torsion_group,
            split_n,
            split_slot,
        )
        alpha = _step(world, k, lane, lanes, kinds, Wm, vec)
        if alpha < wp.float64(1.0):
            alpha *= wp.float64(0.98)
        if not (alpha > wp.float64(1.0e-10)):
            break
        for i in range(lane, k, lanes):
            vec[world, V_P, i] = vec[world, V_P, i] + alpha * vec[world, V_DP, i]
            vec[world, V_V, i] = vec[world, V_V, i] + alpha * vec[world, V_DV, i]
            vec[world, V_ETA, i] = vec[world, V_ETA, i] + alpha * vec[world, V_DETA, i]
        _sync()
    _copy_row(world, k, lane, lanes, vec, V_BEST_P, V_P)
    _copy_row(world, k, lane, lanes, vec, V_BEST_V, V_V)
    _copy_row(world, k, lane, lanes, vec, V_BEST_ETA, V_ETA)

    # A finite unconverged iterate still gives a bounded, world-local damped derivative.
    damped = not (best <= wp.float64(damped_residual))
    ready = False
    if not damped:
        ready = _factor(
            world, k, lane, lanes, kinds, Wm, vec, zero, Am, perm, slot_row, torsion_group, split_n, split_slot
        )
    if not ready:
        damped = True
        ready = _factor(
            world,
            k,
            lane,
            lanes,
            kinds,
            Wm,
            vec,
            wp.float64(1.0e-4),
            Am,
            perm,
            slot_row,
            torsion_group,
            split_n,
            split_slot,
        )
        if not ready:
            ready = _factor(
                world,
                k,
                lane,
                lanes,
                kinds,
                Wm,
                vec,
                wp.float64(2.0),
                Am,
                perm,
                slot_row,
                torsion_group,
                split_n,
                split_slot,
            )
    if not ready:
        if lane == 0:
            handled[world] = 0
            residual[world] = 0.0
            flags[world] = flags[world] | BARRIER_HARD_ROWS
            wp.atomic_add(status, 2, 1)
        return

    # A^T u = p_bar with P A = L U: U^T y = p_bar, L^T z = y, u[perm[i]] = z[i].
    for i in range(lane, k, lanes):
        vec[world, V_RHS, i] = wp.float64(lam_bar[world, slot_row[world, i]])
    _sync()
    for i in range(k):
        y = vec[world, V_RHS, i] / Am[world, i, i]
        _sync()
        if lane == 0:
            vec[world, V_RHS, i] = y
        for j in range(i + 1 + (lane - (i + 1) % lanes + lanes) % lanes, k, lanes):
            vec[world, V_RHS, j] = vec[world, V_RHS, j] - Am[world, i, j] * y
        _sync()
    for ii in range(k):
        i = k - 1 - ii
        z = vec[world, V_RHS, i]
        for j in range(lane, i, lanes):
            vec[world, V_RHS, j] = vec[world, V_RHS, j] - Am[world, i, j] * z
        _sync()
    for i in range(lane, k, lanes):
        vec[world, V_DP, perm[world, i]] = vec[world, V_RHS, i]
    _sync()
    if split_n > 0:
        # The condition's coefficient -Zs^T u, per normal row (differentiable_split.split_scatter reads it).
        for a in range(lane, k, lanes):
            kind_a = kinds[world, a]
            if kind_a == SLOT_NORMAL or kind_a == SLOT_CONE:
                split_u[world, slot_row[world, a]] = float(vec[world, V_P, a] * vec[world, V_DP, a])
        _sync()
    # b_bar = -Q^T u: Q is the derivative of the reduced equations in the row velocities.
    bad = wp.float64(0.0)
    for a in range(lane, k, lanes):
        kind = kinds[world, a]
        if kind == SLOT_LIMIT:
            vec[world, V_DV, a] = -vec[world, V_DP, a]
        elif kind == SLOT_SPIN or kind == SLOT_BOX or kind == SLOT_PINNED:
            vec[world, V_DV, a] = zero
        elif kind == SLOT_ROLL_RADIAL:
            # The partner's equation r1 v2 - r2 v1 has d/dv1 = -r2.
            vec[world, V_DV, a] = vec[world, V_P, a + 1] * vec[world, V_DP, a + 1]
        elif kind == SLOT_ROLL_ALIGN:
            vec[world, V_DV, a] = -vec[world, V_P, a - 1] * vec[world, V_DP, a]
        elif kind == SLOT_NORMAL or kind == SLOT_CONE:
            pn = vec[world, V_P, a]
            vec[world, V_DV, a] = -pn * vec[world, V_DP, a]
            if kind == SLOT_CONE:
                r = vec[world, V_MU, a] * _load(kinds, vec, world, k, V_P, a)
                q1 = zero
                q2 = zero
                if r > zero:
                    h1 = vec[world, V_P, a + 1] / r
                    h2 = vec[world, V_P, a + 2] / r
                    u1 = vec[world, V_DP, a + 1]
                    u2 = vec[world, V_DP, a + 2]
                    d = h1 * u1 + h2 * u2
                    q1 = r * (u1 - h1 * d)
                    q2 = r * (u2 - h2 * d)
                vec[world, V_DV, a + 1] = -q1
                vec[world, V_DV, a + 2] = -q2
            if not _mobile(Wm, world, a):
                for i in range(a, a + _block(kind)):
                    vec[world, V_DV, i] = zero
    _sync()
    for i in range(lane, k, lanes):
        if not wp.isfinite(vec[world, V_DV, i]):
            bad = wp.float64(1.0)
    if _max(bad, lanes) > zero:
        if lane == 0:
            handled[world] = 0
            residual[world] = 0.0
            flags[world] = flags[world] | BARRIER_HARD_ROWS
            wp.atomic_add(status, 2, 1)
        return
    for i in range(k):
        ri = slot_row[world, i]
        b = vec[world, V_DV, i]
        if lane == 0:
            barrier_impulse[world, ri] = float(vec[world, V_P, i])
            if b != zero:
                rhs_bar[world, ri] = rhs_bar[world, ri] + float(b)
                phi_bar[world, ri] = phi_bar[world, ri] + float(b * vec[world, V_SLOPE, i])
                kind_i = kinds[world, i]
                if kind_i == SLOT_NORMAL or kind_i == SLOT_CONE:
                    compliance = regularized_compliance(world, ri, regularize, row_type, row_w)
                    if compliance != 0.0:
                        mobility_bar = b * (vec[world, V_P, i] + vec[world, V_WIDTH_SLOPE, i])
                        row_diag_bar[world, ri] = row_diag_bar[world, ri] + float(mobility_bar) * compliance
        if b != zero:
            for j in range(lane, k, lanes):
                c_adjoint = b * vec[world, V_P, j]
                if j == i:
                    c_adjoint += b * vec[world, V_WIDTH_SLOPE, i]
                C_bar[world, ri, slot_row[world, j]] = C_bar[world, ri, slot_row[world, j]] + float(c_adjoint)
    if lane == 0:
        handled[world] = 1
        residual[world] = float(best)
        wp.atomic_add(status, 0, 1)
        if damped:
            flags[world] = flags[world] | BARRIER_DAMPED
            wp.atomic_add(status, 1, 1)
