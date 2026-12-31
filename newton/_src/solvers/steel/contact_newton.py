# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Newton pre-solve of the contacts between free bodies (``SolverSteel(contact_newton_iterations=...)``).

Gauss-Seidel moves load one contact per sweep. A light body between a heavy one and its support couples its two contacts
by ``M / (M + m)``, so the sweep needs about ``M / m`` iterations and the default 12 let a 100:1 stack sink. This
module solves those contacts together, before the sweeps, on the bodies' velocities instead of on the rows. The sweeps
then start next to the solution.

The rows are the ones the sweeps read, so both have the same fixed point. Each contact island (free bodies that touch,
directly or through others) has its own solve, budget and result. One island solves

    minimize over v   1/2 |v - v0|^2_H + sum_i psi_i(lam_i - (J_i v + b_i) / R_i)

with the proximal (augmented Lagrangian) penalty ``R_i`` relative to the row's diagonal: ``psi`` gives a normal row
``max(0, .)`` and a friction pair the projection on the disk of its patch's normal load. A semismooth Newton step
factors ``H + J^T D J``, six unknowns per body. ``H`` keeps the matrix positive definite, so statically indeterminate
supports need no rank decision. After each round the multipliers move to the minimizer's impulses and the friction
radii to their normal loads (``_SCHEDULE``). The first round lets friction stick, which is what carries a stack.
Friction starts soft and stiffens: on the edge of a stiff disk Newton makes only short steps, and boxes that slide
together do not converge.

The impulses, not the penalty velocity, are the result: they are projected on the sweep's bounds and reach the
velocities through the rows' own responses ``H^-1 J^T``, so every impulse acts on both of its bodies and the pre-solve
conserves momentum as the sweep does. Only a converged solve is used: new multipliers and friction radii must leave its
minimizer in place. Otherwise the island's sweeps start from the state they would have had without it.

Only bodies in a contact between two free bodies take part, and a world with none returns after one pass over its
rows. The native source runs one warp per world on CUDA, which takes the islands in turn, and one lane per world on the
CPU, with the same arithmetic. The shared memory of a warp depends on ``MAX_BODIES`` only, not on the row capacity.
"""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

import numpy as np
import warp as wp

from .friction_patches import WARP_DETERMINISM_OFF
from .kernels import PGS_CONSTRAINT_TYPE_CONTACT, PGS_CONSTRAINT_TYPE_FRICTION

if TYPE_CHECKING:
    from .solver_steel import SolverSteel

wp.set_module_options({"enable_backward": False, **WARP_DETERMINISM_OFF})

MAX_BODIES = 16
"""Bodies one island's system holds; a larger island is left to the sweeps."""

_WORLD_BODIES = 64  # free bodies a world may have (one bit each)
_ROW_WIDTH = 9
# Proximal penalty of each round relative to the row diagonal: (normal rows, friction rows). Softer friction keeps the
# sliding pairs' Newton steps long; the multiplier updates remove the softness of the pairs that stick.
_SCHEDULE = ((1.0e-3, 1.0e-1), (1.0e-4, 1.0e-2), (1.0e-4, 1.0e-3), (1.0e-5, 1.0e-3))
_SOFTEST = 0.1  # largest friction penalty after rounds without a minimizer
_STEPS = 16  # Newton steps a round may take
_FAILURES = 3  # rounds without a minimizer before an island is left to the sweeps

_SOURCE = """
#if defined(__CUDA_ARCH__)
#define CN_LANES 32
#define CN_SYNC __syncthreads()
#define CN_SHARED __shared__
#define CN_OR(x, y) atomicOr(&(x), (y))
#else
#define CN_LANES 1
#define CN_SYNC
#define CN_SHARED
#define CN_OR(x, y) (x) |= (y)
#endif
// The island's rows: one lane's share, and all of them on every lane.
#define CN_LANE_ROWS(i) for (int at_ = lane, i; at_ < rows && (i = list[at_], true); at_ += CN_LANES)
#define CN_ALL_ROWS(i) for (int at_ = 0, i; at_ < rows && (i = list[at_], true); ++at_)
    const int MR = @ROWS@, MB = @BODIES@, RW = @WIDTH@;
    enum { U, JD, LK, LAM, W11, W12, W22, RAD, LOAD };
    auto sum = [&](float x) -> float {
#if defined(__CUDA_ARCH__)
        for (int s = 16; s > 0; s >>= 1) x += __shfl_xor_sync(0xFFFFFFFFu, x, s);
#endif
        return x;
    };
    int m = count.data[world];
    if (rows_end.data[world] < m) m = rows_end.data[world];
    if (m > MR) m = MR;
    if (m <= 0) return;
    const size_t base = (size_t)world * MR;
    const int* type = row_type.data + base;
    const int* parent = row_parent.data + base;
    const int* ba = body_a.data + base;
    const int* bb = body_b.data + base;
    const float* Ja = J_a.data + 6 * base;
    const float* Jb = J_b.data + 6 * base;
    const float* Ya = Y_a.data + 6 * base;
    const float* Yb = Y_b.data + 6 * base;
    const float* b = rhs.data + base;
    const float* einv = eff_mass_inv.data + base;
    const float* fric = row_mu.data + base;
    const float* reg = row_w.data + base;
    float* lam0 = impulses.data + base;
    float* row = scratch.data + RW * base;
    int* head = links.data + 4 * base;  // first row of the contact's patch
    int *pa = head + MR, *pb = pa + MR, *list = pb + MR;  // places of the row's bodies; the rows of one island
    auto slot_of = [&](int body) -> int { return body >= 0 ? body_slot.data[body] : -1; };

    // Contacts between two free bodies, as one bit set of partners for each free body of the world.
    CN_SHARED unsigned long long touch[64];
    for (int k = lane; k < 64; k += CN_LANES) touch[k] = 0;
    CN_SYNC;
    for (int i = lane; i < m; i += CN_LANES) {
        if (type[i] != @CONTACT@) continue;
        const int sa = slot_of(ba[i]), sb = slot_of(bb[i]);
        if (sa < 0 || sb < 0 || body_Hinv.data[ba[i]].data[0][0] <= 0.0f || body_Hinv.data[bb[i]].data[0][0] <= 0.0f)
            continue;
        CN_OR(touch[sa], 1ull << sb);
        CN_OR(touch[sb], 1ull << sa);
    }
    CN_SYNC;

    // Lower triangle by rows; row n is the right-hand side. A block of 16 bodies must fit the 48 KB of shared memory,
    // so nothing here grows with the row capacity.
    CN_SHARED float A[(6 * @BODIES@ + 1) * (6 * @BODIES@ + 2) / 2];
    CN_SHARED float H[@BODIES@ * 36];
    CN_SHARED float v0[6 * @BODIES@], v[6 * @BODIES@], d[6 * @BODIES@], Hv[6 * @BODIES@], moved[6 * @BODIES@], dv[6 * @BODIES@];
    CN_SHARED int dof[@BODIES@], offset[33];

    // One solve, budget and acceptance for each contact island: islands share no movable body.
    unsigned long long seen = 0;
    for (int seed = 0; seed < world_body_count.data[world]; ++seed) {
        if (((seen >> seed) & 1ull) || touch[seed] == 0) continue;
        unsigned long long mask = 1ull << seed;
        for (unsigned long long grown = touch[seed] & ~mask; grown;) {
            mask |= grown;
            unsigned long long next = 0;
            for (int k = 0; k < 64; ++k)
                if ((grown >> k) & 1ull) next |= touch[k];
            grown = next & ~mask;
        }
        seen |= mask;
        int nb = 0;
        for (unsigned long long x = mask; x; x &= x - 1) ++nb;
        if (nb > MB) continue;
        const int n = 6 * nb;
        // A body's place in the system, or -1.
        auto place = [&](int body) -> int {
            const int s = slot_of(body);
            if (s < 0 || !((mask >> s) & 1ull)) return -1;
            int p = 0;
            for (unsigned long long x = mask & ((1ull << s) - 1ull); x; x &= x - 1) ++p;
            return p;
        };

        // Inertia of each body from its inverse, in double: a small body's block is badly scaled.
        for (int k = 0, p = 0; k < world_body_count.data[world]; ++k) {
            if (!((mask >> k) & 1ull)) continue;
            if (p % CN_LANES == lane) {
                const int body = world_bodies.data[world * world_bodies.shape[1] + k];
                dof[p] = body_dof.data[body];
                double M[6][12];
                for (int r = 0; r < 6; ++r)
                    for (int c = 0; c < 6; ++c) {
                        M[r][c] = body_Hinv.data[body].data[r][c];
                        M[r][6 + c] = r == c ? 1.0 : 0.0;
                    }
                for (int j = 0; j < 6; ++j) {
                    const double q = 1.0 / M[j][j];
                    for (int c = 0; c < 12; ++c) M[j][c] *= q;
                    for (int r = 0; r < 6; ++r) {
                        if (r == j) continue;
                        const double f = M[r][j];
                        for (int c = 0; c < 12; ++c) M[r][c] -= f * M[j][c];
                    }
                }
                for (int r = 0; r < 6; ++r)
                    for (int c = 0; c < 6; ++c) H[36 * p + 6 * r + c] = (float)(0.5 * (M[r][6 + c] + M[c][6 + r]));
                for (int r = 0; r < 6; ++r) v0[6 * p + r] = v[6 * p + r] = v_out.data[dof[p] + r];
            }
            ++p;
        }
        // Only contact normals and the friction pair behind each one; every other row keeps its impulse. Each lane
        // lists the rows of its own stretch, so the list keeps the row order.
        const int from = (int)((long long)m * lane / CN_LANES), to = (int)((long long)m * (lane + 1) / CN_LANES);
        int found = 0;
        for (int i = from; i < to; ++i) {
            const int t = type[i];
            const bool normal = t == @CONTACT@;
            const bool pair = t == @FRICTION@ && i > 0 &&
                (parent[i] + 1 == i ? i + 1 < m && type[i + 1] == @FRICTION@
                                    : type[i - 1] == @FRICTION@ && parent[i - 1] + 1 == i - 1);
            const int a = normal || pair ? place(ba[i]) : -1, c = normal || pair ? place(bb[i]) : -1;
            pa[i] = a;
            pb[i] = c;
            if (a < 0 && c < 0) continue;
            ++found;
            head[i] = i;
            if (normal) {
                for (int r = parent[i]; r >= 0 && r != i; r = parent[r])
                    if (r < head[i]) head[i] = r;
            }
            float* w = row + RW * i;
            for (int k = 0; k < RW; ++k) w[k] = 0.0f;
            w[LK] = lam0[i];
            w[RAD] = 1.0e30f;
        }
        offset[lane + 1] = found;
        CN_SYNC;
        if (lane == 0) {
            offset[0] = 0;
            for (int k = 0; k < CN_LANES; ++k) offset[k + 1] += offset[k];
        }
        CN_SYNC;
        for (int i = from, k = offset[lane]; i < to; ++i)
            if (pa[i] >= 0 || pb[i] >= 0) list[k++] = i;
        const int rows = offset[CN_LANES];
        CN_SYNC;
        auto at = [](int r) -> int { return r * (r + 1) / 2; };
        float* rhs_row = A + at(n);
        auto first = [&](int i) -> bool { return type[i] == @FRICTION@ && parent[i] + 1 == i; };
        auto dot = [&](int i, const float* x) -> float {
            float s = 0.0f;
            if (pa[i] >= 0) for (int k = 0; k < 6; ++k) s += Ja[6 * i + k] * x[6 * pa[i] + k];
            if (pb[i] >= 0) for (int k = 0; k < 6; ++k) s += Jb[6 * i + k] * x[6 * pb[i] + k];
            return s;
        };
        // The row's own compliance: a regularized row solves (W + C) lam = -u.
        auto compliance = [&](int i) -> float {
            if (!regularize || type[i] != @CONTACT@ || reg[i] >= 1.0f || reg[i] <= 0.0f || einv[i] <= 0.0f) return 0.0f;
            return (1.0f - reg[i]) / (reg[i] * einv[i]);
        };
        float eps_n = 0.0f, eps_f = 0.0f;
        // Impulses at row velocity u + t jd; `weights` also stores the generalized derivative -dlam/du.
        auto respond = [&](int i, float t, bool weights, float& l1, float& l2) {
            float* w = row + RW * i;
            if (type[i] == @CONTACT@) {
                const float R = eps_n / einv[i], q = 1.0f / (R + compliance(i));
                const float s = (R * w[LK] - (w[U] + t * w[JD])) * q;
                l1 = s > 0.0f ? s : 0.0f;
                l2 = 0.0f;
                if (weights) w[W11] = s > 0.0f ? q : 0.0f;
                return;
            }
            float* z = w + RW;
            const float small = einv[i] < einv[i + 1] ? einv[i] : einv[i + 1];
            const float q = small / eps_f;
            const float s1 = w[LK] - (w[U] + t * w[JD]) * q, s2 = z[LK] - (z[U] + t * z[JD]) * q;
            const float len = sqrtf(s1 * s1 + s2 * s2);
            if (len <= w[RAD]) {
                l1 = s1;
                l2 = s2;
                if (weights) {
                    w[W11] = w[W22] = q;
                    w[W12] = 0.0f;
                }
            } else {
                const float f = w[RAD] / len, x = s1 / len, y = s2 / len;
                l1 = f * s1;
                l2 = f * s2;
                if (weights) {
                    w[W11] = q * f * (1.0f - x * x);
                    w[W22] = q * f * (1.0f - y * y);
                    w[W12] = -q * f * x * y;
                }
            }
        };
        // out = H x, or sum_i Y_i^T (z_i - lam0_i); each lane owns fixed components, so the sums keep the row order.
        auto times_H = [&](const float* x, const float* y, float* out) {
            for (int k = lane; k < n; k += CN_LANES) {
                const int p = k / 6;
                float s = 0.0f;
                for (int c = 0; c < 6; ++c) s += H[36 * p + 6 * (k % 6) + c] * (x[6 * p + c] - (y ? y[6 * p + c] : 0.0f));
                out[k] = s;
            }
            CN_SYNC;
        };
        int budget = iterations, failed = 0;
        float softer = 1.0f;
        const float schedule[@ROUNDS@][2] = @SCHEDULE@;
        bool settled = false;
        for (int round = 0; !settled && budget > 0; ++round) {
            // The last penalties repeat until the new multipliers and friction radii no longer move the minimizer.
            const int stage = round < @ROUNDS@ ? round : @ROUNDS@ - 1;
            eps_n = schedule[stage][0];
            eps_f = schedule[stage][1] * softer;
            if (eps_f > @SOFTEST@f) eps_f = @SOFTEST@f;
            bool converged = false;
            CN_SYNC;
            CN_LANE_ROWS(i) row[RW * i + U] = dot(i, v) + b[i];
            CN_SYNC;
            for (int inner = 0; inner < @STEPS@ && budget > 0; ++inner, --budget) {
                CN_LANE_ROWS(i) {
                    if (type[i] == @FRICTION@ && !first(i)) continue;
                    float l1, l2;
                    respond(i, 0.0f, true, l1, l2);
                    row[RW * i + LAM] = l1;
                    if (type[i] == @FRICTION@) row[RW * (i + 1) + LAM] = l2;
                }
                // Newton system; row n holds the negative gradient.
                for (int k = lane; k < (n + 1) * (n + 2) / 2; k += CN_LANES) A[k] = 0.0f;
                times_H(v, v0, Hv);
                for (int p = 0; p < nb; ++p)
                    for (int r = 0; r < 6; ++r) {
                        if (r % CN_LANES == lane) rhs_row[6 * p + r] = -Hv[6 * p + r];
                        for (int c = 0; c <= r; ++c)
                            if ((6 * r + c) % CN_LANES == lane) A[at(6 * p + r) + 6 * p + c] = H[36 * p + 6 * r + c];
                    }
                CN_ALL_ROWS(i) {
                    const float* w = row + RW * i;
                    const bool pair = type[i] == @FRICTION@;
                    const float g = w[LAM] - lam0[i];
                    if (g != 0.0f)
                        for (int r = lane; r < 6; r += CN_LANES) {
                            if (pa[i] >= 0) rhs_row[6 * pa[i] + r] += Ja[6 * i + r] * g;
                            if (pb[i] >= 0) rhs_row[6 * pb[i] + r] += Jb[6 * i + r] * g;
                        }
                    if ((pair && !first(i)) || (w[W11] == 0.0f && (!pair || w[W22] == 0.0f))) continue;
                    // Read a lane's factors together, so their loads overlap.
                    const int qa = pa[i], qb = pb[i];
                    const float w1 = w[W11], w2 = pair ? w[W22] : 0.0f, w12 = pair ? w[W12] : 0.0f;
                    for (int e = lane; e < 36; e += CN_LANES) {
                        const int r = e / 6, c = e % 6;
                        const float* j = Ja + 6 * i;
                        const float* k = Jb + 6 * i;
                        const int o = pair ? 6 : 0;
                        const float ar = j[r], ac = j[c], br = k[r], bc = k[c];
                        const float ar2 = j[o + r], ac2 = j[o + c], br2 = k[o + r], bc2 = k[o + c];
                        if (qa >= 0 && c <= r)
                            A[at(6 * qa + r) + 6 * qa + c] += w1 * ar * ac + w12 * (ar * ac2 + ar2 * ac) + w2 * ar2 * ac2;
                        if (qb >= 0 && c <= r)
                            A[at(6 * qb + r) + 6 * qb + c] += w1 * br * bc + w12 * (br * bc2 + br2 * bc) + w2 * br2 * bc2;
                        if (qa > qb && qb >= 0)
                            A[at(6 * qa + r) + 6 * qb + c] += w1 * ar * bc + w12 * (ar * bc2 + ar2 * bc) + w2 * ar2 * bc2;
                        if (qb > qa && qa >= 0)
                            A[at(6 * qb + r) + 6 * qa + c] += w1 * br * ac + w12 * (br * ac2 + br2 * ac) + w2 * br2 * ac2;
                    }
                }
                CN_SYNC;
                // Right-looking Cholesky; the right-hand side row makes the forward solve part of it.
                for (int j = 0; j < n; ++j) {
                    if (lane == 0) A[at(j) + j] = sqrtf(A[at(j) + j] > 1.0e-30f ? A[at(j) + j] : 1.0e-30f);
                    CN_SYNC;
                    const float q = 1.0f / A[at(j) + j];
                    for (int i = j + 1 + lane; i <= n; i += CN_LANES)
                        if (A[at(i) + j] != 0.0f) A[at(i) + j] *= q;
                    CN_SYNC;
                    for (int i = j + 1 + lane; i < n; i += CN_LANES) {
                        const float f = A[at(i) + j];
                        if (f == 0.0f) continue;
                        rhs_row[i] -= f * rhs_row[j];
                        for (int k = j + 1; k <= i; ++k) A[at(i) + k] -= f * A[at(k) + j];
                    }
                    CN_SYNC;
                }
                float decrease = 0.0f;
                for (int k = lane; k < n; k += CN_LANES) decrease += rhs_row[k] * rhs_row[k];
                decrease = sum(decrease);
                for (int j = n - 1; j >= 0; --j) {
                    if (lane == 0) d[j] = rhs_row[j] / A[at(j) + j];
                    CN_SYNC;
                    for (int i = lane; i < j; i += CN_LANES) rhs_row[i] -= A[at(j) + i] * d[j];
                    CN_SYNC;
                }
                // Line search on the derivative of the convex objective along d.
                float dHv = 0.0f, dHd = 0.0f;
                for (int k = lane; k < n; k += CN_LANES) {
                    moved[k] = Hv[k];
                    dHv += d[k] * Hv[k];
                }
                times_H(d, nullptr, Hv);
                for (int k = lane; k < n; k += CN_LANES) dHd += d[k] * Hv[k];
                dHv = sum(dHv);
                dHd = sum(dHd);
                CN_LANE_ROWS(i) row[RW * i + JD] = dot(i, d);
                CN_SYNC;
                auto slope = [&](float t) -> float {
                    float s = 0.0f;
                    CN_LANE_ROWS(i) {
                        if (type[i] == @FRICTION@ && !first(i)) continue;
                        float l1, l2;
                        respond(i, t, false, l1, l2);
                        s += row[RW * i + JD] * (l1 - lam0[i]);
                        if (type[i] == @FRICTION@) s += row[RW * (i + 1) + JD] * (l2 - lam0[i + 1]);
                    }
                    return dHv + t * dHd - sum(s);
                };
                float t = 1.0f, lo = 0.0f, hi = 1.0f, slo = -decrease, shi = slope(1.0f);
                const float tolerance = 0.1f * decrease;
                if (shi > tolerance) {
                    for (int k = 0; k < 6; ++k) {
                        t = lo - slo * (hi - lo) / (shi - slo);
                        const float edge = 0.1f * (hi - lo);
                        if (t < lo + edge) t = lo + edge;
                        if (t > hi - edge) t = hi - edge;
                        const float s = slope(t);
                        if (s <= tolerance && -s <= tolerance) break;
                        if (s > 0.0f) {
                            hi = t;
                            shi = s;
                        } else {
                            lo = t;
                            slo = s;
                        }
                    }
                }
                // Energy of the velocity change so far: unlike v0's it does not depend on the bodies' common motion.
                float change = 0.0f;
                for (int k = lane; k < n; k += CN_LANES) {
                    v[k] += t * d[k];
                    change += (v[k] - v0[k]) * (moved[k] + t * Hv[k]);
                }
                change = sum(change);
                CN_LANE_ROWS(i) row[RW * i + U] += t * row[RW * i + JD];
                CN_SYNC;
                if (decrease <= 1.0e-7f * change) {
                    converged = true;
                    settled = inner == 0 && round >= @ROUNDS@ - 1;
                    --budget;
                    break;
                }
            }
            // Stiff friction on the edge of its disk leaves Newton only short steps. Soften it for the next rounds: the
            // multipliers reach the same solution in more of them. A solve that keeps failing is left to the sweeps.
            if (!converged) {
                if (++failed == @FAILURES@) break;
                softer *= 10.0f;
            }
            // Multipliers, patch loads and friction radii at the minimizer.
            CN_LANE_ROWS(i) {
                row[RW * i + LOAD] = 0.0f;
                if (type[i] == @FRICTION@ && !first(i)) continue;
                float l1, l2;
                respond(i, 0.0f, false, l1, l2);
                row[RW * i + LAM] = l1;
                if (type[i] == @FRICTION@) row[RW * (i + 1) + LAM] = l2;
            }
            CN_SYNC;
            CN_LANE_ROWS(i) {
                if (type[i] != @CONTACT@ || head[i] != i) continue;
                float s = row[RW * i + LAM];
                for (int r = parent[i]; r >= 0 && r != i; r = parent[r]) s += row[RW * r + LAM];
                row[RW * i + LOAD] = s;
            }
            CN_SYNC;
            CN_LANE_ROWS(i) {
                if (type[i] == @FRICTION@ && !first(i)) continue;
                float* w = row + RW * i;
                w[LK] = w[LAM];
                if (type[i] != @FRICTION@) continue;
                float* z = w + RW;
                z[LK] = z[LAM];
                const float radius = fric[i] * row[RW * head[parent[i]] + LOAD];
                const float len = sqrtf(w[LAM] * w[LAM] + z[LAM] * z[LAM]);
                w[RAD] = radius;
                if (len > radius) {
                    w[LAM] *= radius / len;
                    z[LAM] *= radius / len;
                }
            }
            CN_SYNC;
        }
        if (!settled) continue;
        // Install through the rows' responses.
        for (int k = lane; k < n; k += CN_LANES) dv[k] = 0.0f;
        CN_SYNC;
        CN_ALL_ROWS(i) {
            const float g = row[RW * i + LAM] - lam0[i];
            if (g == 0.0f) continue;
            for (int r = lane; r < 6; r += CN_LANES) {
                if (pa[i] >= 0) dv[6 * pa[i] + r] += Ya[6 * i + r] * g;
                if (pb[i] >= 0) dv[6 * pb[i] + r] += Yb[6 * i + r] * g;
            }
        }
        CN_SYNC;
        for (int k = lane; k < n; k += CN_LANES) v_out.data[dof[k / 6] + k % 6] = v0[k] + dv[k];
        CN_LANE_ROWS(i) lam0[i] = row[RW * i + LAM];
        CN_SYNC;
    }
#undef CN_LANES
#undef CN_SYNC
#undef CN_SHARED
#undef CN_OR
#undef CN_LANE_ROWS
#undef CN_ALL_ROWS
"""


@cache
def _kernel(rows: int, bodies: int):
    """Return the pre-solve kernel for ``rows`` free-body rows per world and islands of up to ``bodies`` bodies."""
    source = _SOURCE
    schedule = "{" + ", ".join(f"{{{n!r}f, {f!r}f}}" for n, f in _SCHEDULE) + "}"
    for name, value in (
        ("ROWS", rows),
        ("BODIES", bodies),
        ("WIDTH", _ROW_WIDTH),
        ("ROUNDS", len(_SCHEDULE)),
        ("SCHEDULE", schedule),
        ("SOFTEST", _SOFTEST),
        ("STEPS", _STEPS),
        ("FAILURES", _FAILURES),
        ("CONTACT", PGS_CONSTRAINT_TYPE_CONTACT),
        ("FRICTION", PGS_CONSTRAINT_TYPE_FRICTION),
    ):
        source = source.replace(f"@{name}@", str(value))

    @wp.func_native(source)
    def presolve_native(
        world: int,
        lane: int,
        iterations: int,
        regularize: int,
        count: wp.array[int],
        rows_end: wp.array[int],
        row_type: wp.array2d[int],
        row_parent: wp.array2d[int],
        body_a: wp.array2d[int],
        body_b: wp.array2d[int],
        J_a: wp.array3d[float],
        J_b: wp.array3d[float],
        Y_a: wp.array3d[float],
        Y_b: wp.array3d[float],
        eff_mass_inv: wp.array2d[float],
        rhs: wp.array2d[float],
        row_mu: wp.array2d[float],
        row_w: wp.array2d[float],
        body_Hinv: wp.array[wp.spatial_matrix],
        body_slot: wp.array[int],
        body_dof: wp.array[int],
        world_body_count: wp.array[int],
        world_bodies: wp.array2d[int],
        links: wp.array2d[int],
        scratch: wp.array3d[float],
        impulses: wp.array2d[float],
        v_out: wp.array[float],
    ): ...

    def contact_newton_presolve(
        iterations: int,
        regularize: int,
        count: wp.array[int],
        rows_end: wp.array[int],
        row_type: wp.array2d[int],
        row_parent: wp.array2d[int],
        body_a: wp.array2d[int],
        body_b: wp.array2d[int],
        J_a: wp.array3d[float],
        J_b: wp.array3d[float],
        Y_a: wp.array3d[float],
        Y_b: wp.array3d[float],
        eff_mass_inv: wp.array2d[float],
        rhs: wp.array2d[float],
        row_mu: wp.array2d[float],
        row_w: wp.array2d[float],
        body_Hinv: wp.array[wp.spatial_matrix],
        body_slot: wp.array[int],
        body_dof: wp.array[int],
        world_body_count: wp.array[int],
        world_bodies: wp.array2d[int],
        links: wp.array2d[int],
        scratch: wp.array3d[float],
        impulses: wp.array2d[float],
        v_out: wp.array[float],
    ):
        world, lane = wp.tid()
        presolve_native(
            world, lane, iterations, regularize, count, rows_end, row_type, row_parent, body_a, body_b, J_a, J_b, Y_a,
            Y_b, eff_mass_inv, rhs, row_mu, row_w, body_Hinv, body_slot, body_dof, world_body_count, world_bodies,
            links, scratch, impulses, v_out,
        )  # fmt: skip

    name = f"contact_newton_presolve_{rows}_{bodies}"
    contact_newton_presolve.__name__ = contact_newton_presolve.__qualname__ = name
    return wp.kernel(enable_backward=False, module="unique", module_options=WARP_DETERMINISM_OFF)(
        contact_newton_presolve
    )


class ContactNewton:
    """The free bodies of each world, the scratch and the launch of the pre-solve."""

    def __init__(self, solver: SolverSteel, iterations: int):
        self.iterations = iterations
        self.kernel = None
        plan = solver._model_plan
        model = solver.model
        body_art = solver._body_to_articulation.numpy()
        free = np.flatnonzero((body_art >= 0) & (np.asarray(plan.is_free_rigid)[np.maximum(body_art, 0)] != 0))
        worlds = solver._art_to_world.numpy()[body_art[free]]
        counts = np.bincount(worlds, minlength=solver._world_count).astype(np.int32)
        most = int(counts.max(initial=0))
        if most < 2 or not solver._mf_rows_possible:
            return
        if most > _WORLD_BODIES:
            raise ValueError(
                f"contact_newton_iterations supports up to {_WORLD_BODIES} free bodies per world, but a world has {most}"
            )
        slots = np.full(model.body_count, -1, np.int32)
        dofs = np.full(model.body_count, -1, np.int32)
        table = np.full((solver._world_count, most), -1, np.int32)
        fill = np.zeros(solver._world_count, np.int32)
        starts = solver._articulation_dof_start.numpy()
        for body, world in zip(free, worlds, strict=True):
            slots[body] = fill[world]
            dofs[body] = starts[body_art[body]]
            table[world, fill[world]] = body
            fill[world] += 1
        device = model.device
        rows = solver._mf_impulses.shape[1]
        self.body_slot = wp.array(slots, dtype=int, device=device)
        self.body_dof = wp.array(dofs, dtype=int, device=device)
        self.world_body_count = wp.array(counts, dtype=int, device=device)
        self.world_bodies = wp.array(table, dtype=int, device=device)
        self.links = wp.zeros((solver._world_count, 4 * rows), dtype=int, device=device)
        self.scratch = wp.zeros((solver._world_count, rows, _ROW_WIDTH), dtype=float, device=device)
        self.kernel = _kernel(rows, min(most, MAX_BODIES))

    def launch(self, solver: SolverSteel, regularize: bool) -> None:
        """Replace the contact impulses and the velocities of every island whose pre-solve converges."""
        if self.kernel is None:
            return
        lanes = 32 if solver.model.device.is_cuda else 1
        wp.launch(
            self.kernel,
            dim=(solver._world_count, lanes),
            inputs=[
                self.iterations,
                int(regularize),
                solver._mf_constraint_count,
                solver._mf_contact_rows_end,
                solver._mf_row_type,
                solver._mf_row_parent,
                solver._mf_body_a,
                solver._mf_body_b,
                solver._mf_J_a,
                solver._mf_J_b,
                solver._mf_MiJt_a,
                solver._mf_MiJt_b,
                solver._mf_eff_mass_inv,
                solver._mf_rhs,
                solver._mf_row_mu,
                solver._mf_row_w,
                solver._mf_body_Hinv,
                self.body_slot,
                self.body_dof,
                self.world_body_count,
                self.world_bodies,
                self.links,
                self.scratch,
            ],
            outputs=[solver._mf_impulses, solver._v_out],
            block_dim=32,
            device=solver.model.device,
        )
