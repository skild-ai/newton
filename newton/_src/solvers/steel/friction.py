# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Coulomb friction helpers: the contact tangent basis and the coupled tangent-pair solve.

:func:`friction_pair_candidate` (Warp, used by the CPU kernels) and ``FRICTION_PAIR_CUDA`` (a
CUDA snippet spliced into the native Gauss-Seidel kernels) implement the same solve. It
minimizes the two-tangent quadratic of one contact on the Coulomb disk of the current
normal impulse: sticking uses the block inverse, sliding solves ``(A + alpha I) x = b`` with
``|x| = radius`` by safeguarded Newton (Halley for split CUDA patches) with a bisection fallback. Feasible sliding
impulses that already satisfy the KKT conditions to a relative accuracy of 2e-7 are kept
to avoid round-off cycles.
"""

import warp as wp


@wp.func
def contact_plane_basis(n: wp.vec3):
    """Return a right-handed tangent pair ``(t0, t1)`` of the plane normal to ``n``, with ``t0 x t1 = n``.

    Geometry that only needs axes in the contact plane (a footprint's principal extent) uses this pair. Friction rows
    use :func:`contact_tangent_basis`.
    """
    tangent0 = wp.cross(n, wp.vec3(1.0, 0.0, 0.0))
    if wp.length_sq(tangent0) < 1.0e-12:
        tangent0 = wp.cross(n, wp.vec3(0.0, 1.0, 0.0))
    tangent0 = wp.normalize(tangent0)
    tangent1 = wp.normalize(wp.cross(n, tangent0))
    return tangent0, tangent1


@wp.func
def contact_pair_reversed(shape_body: wp.array[int], shape_a: int, shape_b: int) -> bool:
    """Whether a contact lists its two bodies against their canonical order (the friction patch key's).

    Bodies come first in index order, then static shapes in shape order; ``-1`` sorts after every shape. The result
    depends only on the pair, never on the normal, and is opposite for the two orders of one pair.
    """
    key_a = 1 << 30
    key_b = 1 << 30
    if shape_a >= 0:
        if shape_body[shape_a] >= 0:
            key_a = shape_body[shape_a]
        else:
            key_a += shape_a
    else:
        key_a += shape_body.shape[0]
    if shape_b >= 0:
        if shape_body[shape_b] >= 0:
            key_b = shape_body[shape_b]
        else:
            key_b += shape_b
    else:
        key_b += shape_body.shape[0]
    return key_a > key_b


@wp.func
def contact_tangent_basis(n: wp.vec3, pair_reversed: bool):
    """Return the deterministic tangent pair every Steel friction row uses for ``n``.

    ``pair_reversed`` is :func:`contact_pair_reversed` of the contact. The pair is odd under a swap of the bodies:
    ``contact_tangent_basis(-n, not pair_reversed)`` is ``(-t0, -t1)``. A contact row pushes its body A along ``+d`` and its
    body B along ``-d``, so two rows that list the same two bodies in opposite orders, and therefore have opposite
    normals, give their tangent impulses in one frame: impulse ``x`` on either row is the same force on each body.
    Friction patches mix such rows (one body with several shapes, the other body's shape index between them) and add
    their anchors' impulses together.

    It is :func:`contact_plane_basis` with ``t1`` negated for a reversed contact, since
    ``contact_plane_basis(-n) = (-t0, t1)``. The sign comes from the body order, not from the normal: rows of one
    order keep the plane basis, which is continuous in ``n``, so nearly parallel normals of one patch give nearly equal
    tangents wherever they point. No row's solve depends on the sign of ``t1``: the row and its impulse change sign
    together. Negating ``t1`` of the plane basis of ``n`` itself, rather than negating the basis of ``-n``, keeps every
    result bitwise that of the plane basis up to that sign, however a compiler contracts the products.
    """
    tangent0, tangent1 = contact_plane_basis(n)
    if pair_reversed:
        tangent1 = -tangent1
    return tangent0, tangent1


@wp.func
def friction_pair_candidate(
    a: float, c: float, d: float, residual: wp.vec2, old: wp.vec2, radius: float, omega: float
) -> wp.vec2:
    """Minimize the tangent quadratic on a disk, then apply relaxation.

    The caller projects the relaxed result back onto the disk. Sticking uses
    the block inverse; sliding solves (A + alpha I)x = b with |x| = radius.
    Incremental sticking avoids perturbing fixed points. An orthonormal
    eigenbasis avoids cancellation in nearly singular blocks.
    Safeguarded Newton accelerates sliding; bisection retains a feasible
    fallback. Feasible sliding impulses already satisfying the KKT conditions
    to the same relative accuracy (2e-7) are retained to avoid roundoff cycles.
    Normal load is fixed in this solve.
    """
    if radius <= 0.0:
        return wp.vec2(0.0)
    scale = wp.max(wp.max(a, d), 1.0e-20)
    a /= scale
    c /= scale
    d /= scale
    largest = 0.5 * (a + d + wp.sqrt((a - d) * (a - d) + 4.0 * c * c))
    smallest = float(0.0)
    if largest > 0.0:
        smallest = wp.max((a * d - c * c) / largest, 0.0)
    axis = wp.vec2(c, largest - a)
    if a >= d:
        axis = wp.vec2(largest - d, c)
    if wp.length(axis) > 0.0:
        axis = wp.normalize(axis)
    else:
        axis = wp.vec2(1.0, 0.0)
    perpendicular = wp.vec2(-axis[1], axis[0])
    residual_rotated = wp.vec2(wp.dot(axis, residual), wp.dot(perpendicular, residual)) / scale
    result = old
    sticking = bool(False)
    if largest > 0.0 and (smallest > 0.0 or residual_rotated[1] == 0.0):
        correction = (residual_rotated[0] / largest) * axis
        if smallest > 0.0:
            correction += (residual_rotated[1] / smallest) * perpendicular
        # Incremental sticking preserves a feasible zero-residual impulse exactly.
        result = old - correction
        sticking = wp.length(result) <= radius
    if not sticking:
        # Retain an already feasible sliding solution within the same relative
        # accuracy as the root solve. Re-solving it can otherwise introduce
        # roundoff cycles that prevent a stationary PGS sweep.
        old_norm = wp.length(old)
        residual_norm = wp.length(residual)
        cross_residual = residual[0] * old[1] - residual[1] * old[0]
        if (
            old_norm > 0.0
            and old_norm <= radius
            and radius - old_norm <= 2.0e-7 * radius
            and wp.dot(residual, old) <= 0.0
            and wp.abs(cross_residual) <= 2.0e-7 * old_norm * residual_norm
        ):
            return old
        old_rotated = wp.vec2(wp.dot(axis, old), wp.dot(perpendicular, old))
        b = wp.vec2(largest * old_rotated[0], smallest * old_rotated[1]) - residual_rotated
        solution = wp.vec2(0.0)
        lo = float(0.0)
        hi = wp.length(b) / radius
        if hi > 0.0:
            # Both bounds are <= the multiplier root; together they also bound
            # the starting norm by sqrt(2) * radius. The reciprocal norm is
            # increasing and concave, giving Newton a useful step near singularity.
            lo = wp.max(wp.max(hi - largest, wp.abs(b[1]) / radius - smallest), 0.0)
            alpha = lo
            converged = bool(False)
            for _ in range(8):
                inv0 = 1.0 / (largest + alpha)
                inv1 = float(0.0)
                if smallest + alpha > 0.0:
                    inv1 = 1.0 / (smallest + alpha)
                trial = old_rotated - wp.vec2(
                    (residual_rotated[0] + alpha * old_rotated[0]) * inv0,
                    (residual_rotated[1] + alpha * old_rotated[1]) * inv1,
                )
                norm = wp.length(trial)
                # The stopping error is relative to the impulse budget. The
                # caller projects after relaxation; keep bisection for hard cases.
                if wp.abs(norm - radius) <= 2.0e-7 * radius or (alpha == 0.0 and norm <= radius):
                    solution = trial
                    converged = True
                    break
                if norm > radius:
                    lo = alpha
                else:
                    hi = alpha
                slope = trial[0] * trial[0] * inv0 + trial[1] * trial[1] * inv1
                candidate = alpha
                if slope > 0.0:
                    candidate = alpha + (norm / radius - 1.0) * norm * norm / slope
                alpha = 0.5 * (lo + hi)
                if candidate > lo and candidate < hi:
                    alpha = candidate
            if not converged:
                for _ in range(24):
                    alpha = 0.5 * (lo + hi)
                    trial = wp.vec2(b[0] / (largest + alpha), b[1] / (smallest + alpha))
                    if wp.length(trial) > radius:
                        lo = alpha
                    else:
                        hi = alpha
                solution = wp.vec2(b[0] / (largest + hi), b[1] / (smallest + hi))
        result = old + (solution[0] - old_rotated[0]) * axis + (solution[1] - old_rotated[1]) * perpendicular
    return old + omega * (result - old)


# Native kernels use the same bounded solve as the Warp function above.
FRICTION_PAIR_CUDA = """
    // The pair's 2x2 operator [a c; c d] in its scaled eigenbasis. It depends only on the
    // rows, so a solve that sees the same pair every sweep can compute it once.
    const auto friction_pair_setup = [](
        float a, float c, float d,
        float& scale, float& largest, float& smallest, float& vx, float& vy) {
        scale = fmaxf(fmaxf(a, d), 1.0e-20f);
        a /= scale; c /= scale; d /= scale;
        largest = 0.5f * (a + d + sqrtf((a-d)*(a-d) + 4.0f*c*c));
        smallest = largest > 0.0f ? fmaxf((a*d-c*c) / largest, 0.0f) : 0.0f;
        vx = c; vy = largest-a;
        if (a >= d) { vx = largest-d; vy = c; }
        float norm = sqrtf(vx*vx + vy*vy);
        if (norm > 0.0f) { vx /= norm; vy /= norm; }
        else { vx = 1.0f; vy = 0.0f; }
    };
    const auto friction_pair_solve = [](
        float scale, float largest, float smallest, float vx, float vy,
        float r0, float r1, float old0, float old1, float radius, float omega, bool split_patch = false) {
        if (radius <= 0.0f) return make_float2(0.0f, 0.0f);
        // Split patches use fast trial divisions. Keep the convergence
        // test and the bisection fallback at full precision.
        const auto divide = [=](float a, float b) { return split_patch ? __fdividef(a, b) : a / b; };
        float r0_rotated = divide(vx*r0 + vy*r1, scale);
        float r1_rotated = divide(-vy*r0 + vx*r1, scale);
        float result0 = old0, result1 = old1;
        bool sticking = false;
        if (largest > 0.0f && (smallest > 0.0f || r1_rotated == 0.0f)) {
            float dx = divide(r0_rotated, largest);
            float dy = smallest > 0.0f ? divide(r1_rotated, smallest) : 0.0f;
            result0 = old0 - (vx*dx - vy*dy);
            result1 = old1 - (vy*dx + vx*dy);
            sticking = sqrtf(result0*result0 + result1*result1) <= radius;
        }
        if (!sticking) {
            float old_norm = sqrtf(old0*old0 + old1*old1);
            float residual_norm = sqrtf(r0*r0 + r1*r1);
            if (old_norm > 0.0f && old_norm <= radius
                && radius-old_norm <= 2.0e-7f*radius
                && r0*old0+r1*old1 <= 0.0f
                && fabsf(r0*old1-r1*old0) <= 2.0e-7f*old_norm*residual_norm) {
                return make_float2(old0, old1);
            }
            float old_x = vx*old0 + vy*old1;
            float old_y = -vy*old0 + vx*old1;
            float b0 = largest * old_x - r0_rotated;
            float b1 = smallest * old_y - r1_rotated;
            float x = 0.0f, y = 0.0f;
            float lo = 0.0f;
            float hi = sqrtf(b0*b0 + b1*b1) / radius;
            if (hi > 0.0f) {
                lo = fmaxf(fmaxf(hi-largest, fabsf(b1)/radius-smallest), 0.0f);
                // Subtract first to retain the residual near the friction boundary.
                const float inv_radius = split_patch ? 1.0f / radius : 0.0f;
                float alpha = lo;
                bool converged = false;
                for (int iteration = 0; iteration < 8; ++iteration) {
                    float inv0 = divide(1.0f, largest+alpha);
                    float inv1 = smallest+alpha > 0.0f ? divide(1.0f, smallest+alpha) : 0.0f;
                    float tx = old_x - (r0_rotated + alpha*old_x)*inv0;
                    float ty = old_y - (r1_rotated + alpha*old_y)*inv1;
                    float norm = sqrtf(tx*tx + ty*ty);
                    if (fabsf(norm-radius) <= 2.0e-7f * radius || (alpha == 0.0f && norm <= radius)) {
                        x = tx; y = ty;
                        converged = true;
                        break;
                    }
                    if (norm > radius) lo = alpha;
                    else hi = alpha;
                    float slope = tx*tx*inv0 + ty*ty*inv1;
                    float candidate = alpha;
                    const float error = split_patch ? (norm-radius)*inv_radius : norm/radius-1.0f;
                    if (split_patch) {
                        // Halley step for 1/norm - 1/radius. Reject steps outside
                        // the bracket using the same safeguard as Newton.
                        // A vanishing denominator produces a nonfinite trial
                        // that fails the strict bounds below.
                        const float cross = tx*ty*(inv0-inv1);
                        candidate = alpha + divide(error*norm*norm*slope, slope*slope - 1.5f*error*cross*cross);
                    } else if (slope > 0.0f) candidate = alpha + divide(error*norm*norm, slope);
                    alpha = 0.5f * (lo+hi);
                    if (candidate > lo && candidate < hi) alpha = candidate;
                }
                if (!converged) {
                    for (int iteration = 0; iteration < 24; ++iteration) {
                        alpha = 0.5f * (lo + hi);
                        float tx = b0 / (largest + alpha);
                        float ty = b1 / (smallest + alpha);
                        if (sqrtf(tx*tx + ty*ty) > radius) lo = alpha;
                        else hi = alpha;
                    }
                    x = b0 / (largest + hi);
                    y = b1 / (smallest + hi);
                }
            }
            result0 = old0 + vx*(x-old_x) - vy*(y-old_y);
            result1 = old1 + vy*(x-old_x) + vx*(y-old_y);
        }
        return make_float2(old0 + omega*(result0-old0), old1 + omega*(result1-old1));
    };
    const auto friction_pair_candidate = [&](
        float a, float c, float d, float r0, float r1,
        float old0, float old1, float radius, float omega) {
        if (radius <= 0.0f) return make_float2(0.0f, 0.0f);
        float scale, largest, smallest, vx, vy;
        friction_pair_setup(a, c, d, scale, largest, smallest, vx, vy);
        return friction_pair_solve(scale, largest, smallest, vx, vy, r0, r1, old0, old1, radius, omega);
    };
"""


_COUPLED_CONTACT_HEAD = """
    // One contact's normal and sliding pair solved together on its 3x3 Delassus block G, from the
    // velocities u (impulses old included), the normal target velocity, and the coefficient mu.
    const auto contact_block_solve = [&](
        float u_n, float u_t1, float u_t2,
        float G_nn, float G_nt1, float G_nt2, float G_t1t1, float G_t1t2, float G_t2t2,
        float target_vel_n, float mu, float old_lambda_n, float old_lambda_t1, float old_lambda_t2,
        float& new_lambda_n, float& new_lambda_t1, float& new_lambda_t2) {
        new_lambda_n = old_lambda_n;
        new_lambda_t1 = old_lambda_t1;
        new_lambda_t2 = old_lambda_t2;
        // A singular block (a link with fewer than two tangential mobilities) keeps the normal
        // impulse its contact row just solved and takes the fixed_normal pair on that disk.
        // Rounding leaves a locked tangent a tiny response, so the test is relative to the trace.
        const auto fixed_normal_pair = [&]() {
            const float radius = fmaxf(mu * old_lambda_n, 0.0f);
            const float2 pair = friction_pair_candidate(
                G_t1t1, G_t1t2, G_t2t2, u_t1, u_t2, old_lambda_t1, old_lambda_t2, radius, 1.0f);
            const float mag = sqrtf(pair.x * pair.x + pair.y * pair.y);
            const float scale = mag > radius ? radius / mag : 1.0f;
            new_lambda_t1 = pair.x * scale;
            new_lambda_t2 = pair.y * scale;
        };
        const float tangent_trace = G_t1t1 + G_t2t2;
        // A contact with no tangential mobility carries no friction.
        const bool tangent_free = tangent_trace <= 1.0e-6f * G_nn;
        if (tangent_free) {
            new_lambda_t1 = 0.0f;
            new_lambda_t2 = 0.0f;
            return;
        }
        if (G_t1t1 * G_t2t2 - G_t1t2 * G_t1t2 <= 1.0e-6f * tangent_trace * tangent_trace) {
            fixed_normal_pair();
            return;
        }
"""

# Repeats the arithmetic of _MF_BISECTION_FRICTION_SOURCE and _DENSE_BISECTION_FRICTION_SOURCE in solver_steel.py;
# change all three together.
_COUPLED_CONTACT_BISECTION = """
        if (G_nn < 1.0e-20f) return;
        // At zero load the cone also zeroes the sliding pair.
        float u_n_at_zero = u_n - G_nn * old_lambda_n - G_nt1 * old_lambda_t1 - G_nt2 * old_lambda_t2;
        if (u_n_at_zero >= target_vel_n) {
            new_lambda_n = 0.0f;
            new_lambda_t1 = 0.0f;
            new_lambda_t2 = 0.0f;
            return;
        }
        // A contact whose coupled sticking solution lies inside the cone needs no search. The cofactor solve is
        // refined once and accepted only if it leaves the contact at rest; ill-conditioned blocks fall back.
        const float minor_nn = G_t1t1 * G_t2t2 - G_t1t2 * G_t1t2;
        const float minor_n1 = G_nt2 * G_t1t2 - G_nt1 * G_t2t2;
        const float minor_n2 = G_nt1 * G_t1t2 - G_nt2 * G_t1t1;
        const float det_block = G_nn * minor_nn + G_nt1 * minor_n1 + G_nt2 * minor_n2;
        bool sticks = false;
        if (!tangent_free && minor_nn > 0.0f && det_block > 1.0e-6f * G_nn * minor_nn) {
            const float inv_det = 1.0f / det_block;
            const float minor_11 = G_nn * G_t2t2 - G_nt2 * G_nt2;
            const float minor_12 = G_nt1 * G_nt2 - G_nn * G_t1t2;
            const float minor_22 = G_nn * G_t1t1 - G_nt1 * G_nt1;
            const float r_n = u_n - target_vel_n;
            float d_n = 0.0f, d_t1 = 0.0f, d_t2 = 0.0f;
            float e_n = r_n, e_t1 = u_t1, e_t2 = u_t2;
            for (int _refine = 0; _refine < 2; _refine++) {
                d_n -= (minor_nn * e_n + minor_n1 * e_t1 + minor_n2 * e_t2) * inv_det;
                d_t1 -= (minor_n1 * e_n + minor_11 * e_t1 + minor_12 * e_t2) * inv_det;
                d_t2 -= (minor_n2 * e_n + minor_12 * e_t1 + minor_22 * e_t2) * inv_det;
                e_n = r_n + G_nn * d_n + G_nt1 * d_t1 + G_nt2 * d_t2;
                e_t1 = u_t1 + G_nt1 * d_n + G_t1t1 * d_t1 + G_t1t2 * d_t2;
                e_t2 = u_t2 + G_nt2 * d_n + G_t1t2 * d_t1 + G_t2t2 * d_t2;
            }
            const float scale = fabsf(r_n) + fabsf(u_t1) + fabsf(u_t2)
                + G_nn * fabsf(d_n) + G_t1t1 * fabsf(d_t1) + G_t2t2 * fabsf(d_t2);
            const float stick_n = old_lambda_n + d_n;
            const float stick_t1 = old_lambda_t1 + d_t1;
            const float stick_t2 = old_lambda_t2 + d_t2;
            if (fabsf(e_n) + fabsf(e_t1) + fabsf(e_t2) <= 1.0e-5f * scale && stick_n >= 0.0f
                && sqrtf(stick_t1 * stick_t1 + stick_t2 * stick_t2) <= mu * stick_n) {
                new_lambda_n = stick_n;
                new_lambda_t1 = stick_t1;
                new_lambda_t2 = stick_t2;
                sticks = true;
            }
        }
        if (!sticks) {
            // Each probe solves the tangent pair on the friction disk of its load, like fixed_normal, and returns
            // the normal velocity residual of that load and pair.
            float pair_scale, pair_largest, pair_smallest, pair_vx, pair_vy;
            friction_pair_setup(
                G_t1t1, G_t1t2, G_t2t2, pair_scale, pair_largest, pair_smallest, pair_vx, pair_vy);
            // A rank-one tangent block (a one-DoF link) moves only along its axis. While its slip off the axis stays at
            // rounding level at every load, the pair is the clamped axis impulse, since the disk solve would spend the
            // budget on that slip.
            const bool rank_one = !tangent_free && pair_smallest <= 1.0e-6f * pair_largest;
            const float axis_nt = pair_vx * G_nt1 + pair_vy * G_nt2;
            const float axis_tt = pair_scale * pair_largest;
            const float load_scale = fmaxf(old_lambda_n, (target_vel_n - u_n_at_zero) / G_nn);
            const bool clamp_axis = rank_one
                && fabsf(pair_vx * G_nt2 - pair_vy * G_nt1) <= 1.0e-4f * (fabsf(axis_nt) + mu * axis_tt)
                && fabsf(pair_vx * u_t2 - pair_vy * u_t1)
                    <= 1.0e-4f * (fabsf(pair_vx * u_t1 + pair_vy * u_t2) + mu * axis_tt * load_scale);
            const auto probe = [&](float lambda_n, float& tangent1, float& tangent2) {
                const float d_n = lambda_n - old_lambda_n;
                const float radius = tangent_free ? 0.0f : fmaxf(mu * lambda_n, 0.0f);
                const float r_t1 = u_t1 + G_nt1 * d_n, r_t2 = u_t2 + G_nt2 * d_n;
                float2 pair;
                if (clamp_axis) {
                    const float axis = pair_vx * (old_lambda_t1 - r_t1 / axis_tt)
                        + pair_vy * (old_lambda_t2 - r_t2 / axis_tt);
                    const float clamped = fminf(fmaxf(axis, -radius), radius);
                    pair = make_float2(pair_vx * clamped, pair_vy * clamped);
                } else {
                    pair = friction_pair_solve(
                        pair_scale, pair_largest, pair_smallest, pair_vx, pair_vy, r_t1, r_t2, old_lambda_t1,
                        old_lambda_t2, radius, 1.0f);
                }
                const float mag = sqrtf(pair.x * pair.x + pair.y * pair.y);
                const float sc = mag > radius ? radius / mag : 1.0f;
                tangent1 = pair.x * sc;
                tangent2 = pair.y * sc;
                return u_n + G_nn * d_n + G_nt1 * (tangent1 - old_lambda_t1) + G_nt2 * (tangent2 - old_lambda_t2)
                    - target_vel_n;
            };
            // One probe call site keeps one inlined copy of the disk solve. The first probe is the current
            // load, close to the root in later sweeps. Friction can raise the root above the frictionless one,
            // so the bracket doubles until it holds the root; Illinois regula falsi, exact where the residual
            // is linear in the load, narrows it, and the last probe takes the root interpolated in it.
            float lo = 0.0f, f_lo = u_n_at_zero - target_vel_n;
            float hi = 0.0f, f_hi = 0.0f;
            bool bracketed = false, last_probe = false;
            int last_side = 0;
            float x = fmaxf(old_lambda_n, -f_lo / G_nn);
            // A singular block that sticks at every large load has a residual that flattens as the load grows, often
            // with no root. A rank-one tangent block is tested on its axis. The cone's boundary counts as inside.
            const bool jammed = !tangent_free && (rank_one
                ? fabsf(axis_nt) <= mu * axis_tt * (1.0f + 1.0e-5f)
                    && G_nn * axis_tt - axis_nt * axis_nt <= 1.0e-4f * G_nn * axis_tt
                : minor_nn > 0.0f && det_block <= 1.0e-6f * G_nn * minor_nn
                    && minor_n1 * minor_n1 + minor_n2 * minor_n2 <= mu * mu * minor_nn * minor_nn * (1.0f + 2.0e-5f));
            // A jammed search pursues a root up to 2^15 times its first load; without one it keeps that load.
            const float x_first = x, gap = fabsf(f_lo);
            for (int _it = 0; _it < 64; _it++) {
                const float f_x = probe(x, new_lambda_t1, new_lambda_t2);
                new_lambda_n = x;
                // Until a jammed search brackets a root, a residual within four float32 epsilons of its terms certifies
                // neither a root nor a sign change, so it counts as below the root.
                const float noise = jammed && !bracketed
                    ? 4.8e-7f * (fabsf(u_n - target_vel_n) + G_nn * fabsf(x - old_lambda_n)
                        + fabsf(G_nt1 * (new_lambda_t1 - old_lambda_t1)) + fabsf(G_nt2 * (new_lambda_t2 - old_lambda_t2)))
                    : 0.0f;
                // Within what a 1e-5 relative error in the load would leave. A jammed block, whose load can grow without
                // approaching a root, is held to its starting gap instead.
                if (last_probe || fabsf(f_x) + noise <= (jammed ? 1.0e-5f * gap : 1.0e-5f * G_nn * x)) break;
                if (jammed && f_x < noise) {
                    bool sticks_here = false;
                    if (clamp_axis || !rank_one) {
                        // The probe sticks if its unconstrained tangent pair lies in the cone, within rounding.
                        const float r_t1 = u_t1 + G_nt1 * (x - old_lambda_n), r_t2 = u_t2 + G_nt2 * (x - old_lambda_n);
                        float stick_t1, stick_t2;
                        if (clamp_axis) {
                            const float axis = pair_vx * (old_lambda_t1 - r_t1 / axis_tt) + pair_vy * (old_lambda_t2 - r_t2 / axis_tt);
                            stick_t1 = pair_vx * axis;
                            stick_t2 = pair_vy * axis;
                        } else {
                            stick_t1 = old_lambda_t1 - (G_t2t2 * r_t1 - G_t1t2 * r_t2) / minor_nn;
                            stick_t2 = old_lambda_t2 - (G_t1t1 * r_t2 - G_t1t2 * r_t1) / minor_nn;
                        }
                        sticks_here = stick_t1 * stick_t1 + stick_t2 * stick_t2 <= mu * mu * x * x * (1.0f + 2.0e-5f);
                    }
                    // A sticking jam keeps its first load, even when its Schur complement is slightly positive: on a jammed block that
                    // complement is at float32 rounding, so no root above the probe can be certified. Past the cap, the same.
                    if (sticks_here || (!bracketed && x >= 32768.0f * x_first)) {
                        if (_it >= 63 || x <= x_first) break;
                        x = x_first;
                        last_probe = true;
                        continue;
                    }
                }
                if (f_x < noise) {
                    lo = x;
                    f_lo = f_x;
                    if (last_side < 0) f_hi *= 0.5f;
                    last_side = -1;
                } else {
                    hi = x;
                    f_hi = f_x;
                    bracketed = true;
                    if (last_side > 0) f_lo *= 0.5f;
                    last_side = 1;
                }
                if (!bracketed) {
                    x *= 2.0f;
                } else if (hi - lo <= 1.0e-5f * hi || _it >= 62) {
                    x = lo - f_lo * (hi - lo) / (f_hi - f_lo);
                    last_probe = true;
                } else {
                    x = (lo * f_hi - hi * f_lo) / (f_hi - f_lo);
                    if (!(x > lo && x < hi)) x = 0.5f * (lo + hi);
                }
            }
        }
    };
"""

# Repeats the arithmetic of _MF_COULOMB_NEWTON_FRICTION_SOURCE in solver_steel.py; change both together.
_COUPLED_CONTACT_COULOMB_NEWTON = """
        if (G_nn < 1.0e-20f) return;
        float u_free_n = u_n - (G_nn * old_lambda_n + G_nt1 * old_lambda_t1 + G_nt2 * old_lambda_t2);
        float u_free_t1 = u_t1 - (G_nt1 * old_lambda_n + G_t1t1 * old_lambda_t1 + G_t1t2 * old_lambda_t2);
        float u_free_t2 = u_t2 - (G_nt2 * old_lambda_n + G_t1t2 * old_lambda_t1 + G_t2t2 * old_lambda_t2);
        if (u_free_n >= target_vel_n) {
            new_lambda_n = 0.0f;
            new_lambda_t1 = 0.0f;
            new_lambda_t2 = 0.0f;
            return;
        }
        float bN = u_free_n - target_vel_n;
        float bT0 = u_free_t1;
        float bT1 = u_free_t2;
        float WN = G_nn;
        float wNT0 = G_nt1;
        float wNT1 = G_nt2;
        float AT00 = G_t1t1 - (wNT0 * wNT0) / WN;
        float AT01 = G_t1t2 - (wNT0 * wNT1) / WN;
        float AT10 = G_t1t2 - (wNT1 * wNT0) / WN;
        float AT11 = G_t2t2 - (wNT1 * wNT1) / WN;
        if (AT00 * AT11 - AT01 * AT10 <= 1.0e-6f * tangent_trace * tangent_trace) {
            fixed_normal_pair();
            return;
        }
        float cT0 = bT0 - (bN / WN) * wNT0;
        float cT1 = bT1 - (bN / WN) * wNT1;
        float inv_det0 = 1.0f / (AT00 * AT11 - AT01 * AT10);
        float s0_0 = (AT11 * cT0 - AT01 * cT1) * inv_det0;
        float s0_1 = (AT00 * cT1 - AT10 * cT0) * inv_det0;
        float norm_s0 = sqrtf(s0_0 * s0_0 + s0_1 * s0_1);
        float phi0 = norm_s0 - mu * (wNT0 * s0_0 + wNT1 * s0_1 - bN) / WN;
        float last_s0 = 0.0f, last_s1 = 0.0f;
        if (phi0 <= 0.0f) {
            last_s0 = s0_0;
            last_s1 = s0_1;
        } else {
            float hi = 1.0f;
            for (int _e = 0; _e < 30; _e++) {
                float a_hi = AT00 + hi;
                float d_hi = AT11 + hi;
                float idet_hi = 1.0f / (a_hi * d_hi - AT01 * AT10);
                float sh0 = (d_hi * cT0 - AT01 * cT1) * idet_hi;
                float sh1 = (a_hi * cT1 - AT10 * cT0) * idet_hi;
                float ns_hi = sqrtf(sh0 * sh0 + sh1 * sh1);
                float phi_hi = ns_hi - mu * (wNT0 * sh0 + wNT1 * sh1 - bN) / WN;
                if (phi_hi < 0.0f) break;
                hi *= 2.0f;
            }
            float lo = 0.0f;
            float x = 0.5f * (lo + hi);
            float tol = 1.0e-6f + 1.0e-6f * phi0;
            for (int _it = 0; _it < 50; _it++) {
                float ax = AT00 + x;
                float dx = AT11 + x;
                float idet = 1.0f / (ax * dx - AT01 * AT10);
                float s0 = (dx * cT0 - AT01 * cT1) * idet;
                float s1 = (ax * cT1 - AT10 * cT0) * idet;
                float t0 = (dx * s0 - AT01 * s1) * idet;
                float t1 = (ax * s1 - AT10 * s0) * idet;
                float ns = sqrtf(s0 * s0 + s1 * s1);
                float fx = ns - mu * (wNT0 * s0 + wNT1 * s1 - bN) / WN;
                float dfx = -(s0 * t0 + s1 * t1) / ns + mu * (wNT0 * t0 + wNT1 * t1) / WN;
                last_s0 = s0;
                last_s1 = s1;
                if (fabsf(fx) < tol || fabsf(hi - lo) < 1.0e-6f * (1.0f + hi)) break;
                if (fx > 0.0f) lo = x;
                else hi = x;
                float x_new = 0.5f * (lo + hi);
                if (dfx != 0.0f) {
                    float x_newton = x - fx / dfx;
                    if (x_newton > lo && x_newton < hi) x_new = x_newton;
                }
                x = x_new;
            }
        }
        float rT0 = -last_s0;
        float rT1 = -last_s1;
        // The finite search can end just below zero load; the exact root is non-negative.
        new_lambda_n = fmaxf(-(wNT0 * rT0 + wNT1 * rT1 + bN) / WN, 0.0f);
        new_lambda_t1 = rT0;
        new_lambda_t2 = rT1;
        // The root search stops within a tolerance and leaves a residual tangent at mu = 0.
        const float flimit = fmaxf(mu * new_lambda_n, 0.0f);
        const float tmag = sqrtf(new_lambda_t1 * new_lambda_t1 + new_lambda_t2 * new_lambda_t2);
        if (tmag > flimit) {
            const float sc = flimit / tmag;
            new_lambda_t1 *= sc;
            new_lambda_t2 *= sc;
        }
    };
"""


def coupled_contact_cuda(friction_mode: str) -> str:
    """CUDA for ``contact_block_solve``, the coupled contact update of a ``friction_mode`` other than fixed_normal.

    The arithmetic is the matrix-free Gauss-Seidel kernel's for its free-rigid contact rows.
    """
    if friction_mode == "coulomb_newton":
        return _COUPLED_CONTACT_HEAD + _COUPLED_CONTACT_COULOMB_NEWTON
    if friction_mode == "bisection_desaxce":
        # de Saxce: the normal target velocity gains mu times the tangential speed.
        bias = "        target_vel_n = target_vel_n + mu * sqrtf(u_t1 * u_t1 + u_t2 * u_t2);\n"
        return _COUPLED_CONTACT_HEAD + bias + _COUPLED_CONTACT_BISECTION
    if friction_mode == "bisection":
        return _COUPLED_CONTACT_HEAD + _COUPLED_CONTACT_BISECTION
    raise ValueError(f"friction_mode {friction_mode!r} has no coupled contact solve")


# Limit-surface friction of a two-anchor patch (``friction_patch_limit_surface="ellipsoid"``).
#
# The anchors' four tangent rows x = (f1, f2), with budget shares s1 + s2 = 1, are written as z = (F, g):
# f1 = s1 F - g, f2 = s2 F + g. F is the patch's friction force at its center of pressure and g its couple:
# the moment about the center is |D| g_perp (D the anchor span). For one body pair the rows of g along the span
# have no velocity, so only y = (F, kappa g_perp) remains, kappa = |D| / r, and the bound
# |F|^2 + (tau / r)^2 <= (mu N)^2 is the ball |y| <= mu N. The direction of g_perp is the operator's own: the
# top eigenvector of the 2x2 block of g, which has rank one.


@wp.func
def _ellipsoid_reduce(A: wp.mat44, r: wp.vec4, x: wp.vec4, s1: float, s2: float, kappa: float):
    """Return the 3x3 operator, gradient, old impulse and twist direction of the reduced patch problem."""
    M = wp.mat44(s1, 0.0, -1.0, 0.0, 0.0, s1, 0.0, -1.0, s2, 0.0, 1.0, 0.0, 0.0, s2, 0.0, 1.0)
    Az = wp.transpose(M) * A * M
    rz = wp.transpose(M) * r
    ga = Az[2, 2]
    gc = Az[2, 3]
    gd = Az[3, 3]
    largest = 0.5 * (ga + gd + wp.sqrt((ga - gd) * (ga - gd) + 4.0 * gc * gc))
    e = wp.vec2(gc, largest - ga)
    if ga >= gd:
        e = wp.vec2(largest - gd, gc)
    if wp.length(e) > 0.0:
        e = wp.normalize(e)
    else:
        e = wp.vec2(1.0, 0.0)
    q = 1.0 / kappa
    Q = wp.matrix(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, q * e[0], 0.0, 0.0, q * e[1], shape=(4, 3), dtype=float)
    Ay = wp.transpose(Q) * Az * Q
    ry = wp.transpose(Q) * rz
    g = wp.vec2(s1 * x[2] - s2 * x[0], s1 * x[3] - s2 * x[1])
    y_old = wp.vec3(x[0] + x[2], x[1] + x[3], kappa * wp.dot(e, g))
    return Ay, ry, y_old, e


@wp.func
def patch_ellipsoid_root(A: wp.mat44, r: wp.vec4, x: wp.vec4, s1: float, s2: float, kappa: float, bound: float):
    """Return patch_ellipsoid_solve's unrelaxed root ``y``, its shift ``nu``, whether it slides, and its reduction.

    The reduction is the twist direction, the scaled operator ``S``, its scale and the old impulse ``y_old``.
    """
    Ay, ry, y_old, e = _ellipsoid_reduce(A, r, x, s1, s2, kappa)
    scale = wp.max(wp.max(Ay[0, 0], Ay[1, 1]), wp.max(Ay[2, 2], 1.0e-20))
    # A direction without a response (a footprint without twist, a joint that blocks a tangent) adds 1e-6 of the
    # largest diagonal to every diagonal entry: it keeps the impulse there and leaves the others nearly unchanged.
    Ay = Ay / scale + 1.0e-6 * wp.identity(3, dtype=float)
    c = Ay * y_old - ry / scale
    y = wp.inverse(Ay) * c
    nu = float(0.0)
    slides = wp.length(y) > bound
    if slides:
        trial = float(0.0)
        for _ in range(16):
            inv = wp.inverse(Ay + trial * wp.identity(3, dtype=float))
            y = inv * c
            nu = trial
            norm = wp.length(y)
            if wp.abs(norm - bound) <= 1.0e-6 * bound:
                break
            slope = wp.dot(y, inv * y)
            if slope <= 0.0:
                break
            trial = wp.max(trial + (norm / bound - 1.0) * norm * norm / slope, 0.0)
    return y, nu, slides, e, Ay, scale, y_old


@wp.func
def patch_ellipsoid_solve(
    A: wp.mat44, r: wp.vec4, x: wp.vec4, s1: float, s2: float, kappa: float, bound: float, omega: float
) -> wp.vec4:
    """Minimize a two-anchor patch's quadratic on the ellipsoid ``|F|^2 + (tau / r)^2 <= bound^2``.

    ``A`` is the anchors' 4x4 operator, ``r`` their residuals and ``x`` their impulses (anchor 1's tangent pair,
    then anchor 2's). Sticking uses the 3x3 inverse; sliding solves ``(A_y + nu I) y = c`` with ``|y| = bound``
    by Newton on ``1 / |y|``, which is concave in ``nu``, from ``nu = 0``. Relaxation as the pair solve.
    """
    if bound <= 0.0 or kappa <= 0.0:
        return wp.vec4(0.0)
    y, _nu, _slides, e, _shifted, _scale, y_old = patch_ellipsoid_root(A, r, x, s1, s2, kappa, bound)
    y = y_old + omega * (y - y_old)
    norm = wp.length(y)
    if norm > bound:
        y = y * (bound / norm)
    g = (y[2] / kappa) * e
    return wp.vec4(s1 * y[0] - g[0], s1 * y[1] - g[1], s2 * y[0] + g[0], s2 * y[1] + g[1])


@wp.func
def patch_ellipsoid_measure(x: wp.vec4, s1: float, s2: float, kappa: float) -> float:
    """Return ``sqrt(|F|^2 + kappa^2 |g|^2)`` of two anchors' impulses ``x`` (an upper bound of the ellipsoid use)."""
    F = wp.vec2(x[0] + x[2], x[1] + x[3])
    g = wp.vec2(s1 * x[2] - s2 * x[0], s1 * x[3] - s2 * x[1])
    return wp.sqrt(wp.length_sq(F) + kappa * kappa * wp.length_sq(g))


# Native kernels use the same solve as ``patch_ellipsoid_solve``, written out on the 2x2 blocks of the anchors'
# operator: A = [A11 A12; A12^T A22] in packed upper-triangle order (a00 a01 a02 a03 a11 a12 a13 a22 a23 a33).
PATCH_ELLIPSOID_CUDA = """
    const auto patch_ellipsoid_solve = [](const float* a, const float* r, const float* x,
        float s1, float s2, float kappa, float bound, float omega, float* out) {
        out[0] = out[1] = out[2] = out[3] = 0.0f;
        if (bound <= 0.0f || kappa <= 0.0f) return;
        // Blocks of the operator in z = (F, g): f1 = s1 F - g, f2 = s2 F + g.
        const float p00 = a[0], p01 = a[1], p11 = a[4];             // A11
        const float c00 = a[2], c01 = a[3], c10 = a[5], c11 = a[6];  // A12
        const float q00 = a[7], q01 = a[8], q11 = a[9];             // A22
        const float ff00 = s1 * s1 * p00 + 2.0f * s1 * s2 * c00 + s2 * s2 * q00;
        const float ff01 = s1 * s1 * p01 + s1 * s2 * (c01 + c10) + s2 * s2 * q01;
        const float ff11 = s1 * s1 * p11 + 2.0f * s1 * s2 * c11 + s2 * s2 * q11;
        const float b00 = -s1 * p00 + s1 * c00 - s2 * c00 + s2 * q00;
        const float b01 = -s1 * p01 + s1 * c01 - s2 * c10 + s2 * q01;
        const float b10 = -s1 * p01 + s1 * c10 - s2 * c01 + s2 * q01;
        const float b11 = -s1 * p11 + s1 * c11 - s2 * c11 + s2 * q11;
        const float ga = p00 - 2.0f * c00 + q00, gc = p01 - c01 - c10 + q01, gd = p11 - 2.0f * c11 + q11;
        // The couple's only active direction: the top eigenvector of its rank-one block.
        const float largest = 0.5f * (ga + gd + sqrtf((ga - gd) * (ga - gd) + 4.0f * gc * gc));
        float ex = gc, ey = largest - ga;
        if (ga >= gd) { ex = largest - gd; ey = gc; }
        const float en = sqrtf(ex * ex + ey * ey);
        if (en > 0.0f) { ex /= en; ey /= en; } else { ex = 1.0f; ey = 0.0f; }
        const float q = 1.0f / kappa;
        // y = (F, u), u = kappa e.g: the ball |y| <= bound.
        float A00 = ff00, A01 = ff01, A11 = ff11;
        float A02 = q * (b00 * ex + b01 * ey), A12 = q * (b10 * ex + b11 * ey);
        float A22 = q * q * (ga * ex * ex + 2.0f * gc * ex * ey + gd * ey * ey);
        const float rF0 = s1 * r[0] + s2 * r[2], rF1 = s1 * r[1] + s2 * r[3];
        const float ru = q * (ex * (r[2] - r[0]) + ey * (r[3] - r[1]));
        const float y0o = x[0] + x[2], y1o = x[1] + x[3];
        const float y2o = kappa * (ex * (s1 * x[2] - s2 * x[0]) + ey * (s1 * x[3] - s2 * x[1]));
        const float scale = fmaxf(fmaxf(A00, A11), fmaxf(A22, 1.0e-20f));
        const float inv_scale = 1.0f / scale;
        A00 *= inv_scale; A01 *= inv_scale; A11 *= inv_scale; A02 *= inv_scale; A12 *= inv_scale; A22 *= inv_scale;
        A00 += 1.0e-6f; A11 += 1.0e-6f; A22 += 1.0e-6f;
        const float h0 = A00 * y0o + A01 * y1o + A02 * y2o - rF0 * inv_scale;
        const float h1 = A01 * y0o + A11 * y1o + A12 * y2o - rF1 * inv_scale;
        const float h2 = A02 * y0o + A12 * y1o + A22 * y2o - ru * inv_scale;
        float y0, y1, y2, nu = 0.0f, norm = 0.0f;
        for (int iteration = 0; iteration < 17; ++iteration) {
            // (A + nu I)^-1 h by the adjugate of the symmetric 3x3.
            const float d0 = A00 + nu, d1 = A11 + nu, d2 = A22 + nu;
            const float k00 = d1 * d2 - A12 * A12, k01 = A02 * A12 - A01 * d2, k02 = A01 * A12 - A02 * d1;
            const float k11 = d0 * d2 - A02 * A02, k12 = A01 * A02 - d0 * A12, k22 = d0 * d1 - A01 * A01;
            const float det = d0 * k00 + A01 * k01 + A02 * k02;
            const float inv = det != 0.0f ? 1.0f / det : 0.0f;
            y0 = (k00 * h0 + k01 * h1 + k02 * h2) * inv;
            y1 = (k01 * h0 + k11 * h1 + k12 * h2) * inv;
            y2 = (k02 * h0 + k12 * h1 + k22 * h2) * inv;
            norm = sqrtf(y0 * y0 + y1 * y1 + y2 * y2);
            if ((iteration == 0 && norm <= bound) || fabsf(norm - bound) <= 1.0e-6f * bound || iteration == 16) break;
            // Newton on 1 / |y(nu)|, concave in nu: y^T (A + nu I)^-1 y with the same adjugate.
            const float w0 = (k00 * y0 + k01 * y1 + k02 * y2) * inv;
            const float w1 = (k01 * y0 + k11 * y1 + k12 * y2) * inv;
            const float w2 = (k02 * y0 + k12 * y1 + k22 * y2) * inv;
            const float slope = y0 * w0 + y1 * w1 + y2 * w2;
            if (slope <= 0.0f) break;
            nu = fmaxf(nu + (norm / bound - 1.0f) * norm * norm / slope, 0.0f);
        }
        y0 = y0o + omega * (y0 - y0o);
        y1 = y1o + omega * (y1 - y1o);
        y2 = y2o + omega * (y2 - y2o);
        norm = sqrtf(y0 * y0 + y1 * y1 + y2 * y2);
        if (norm > bound) {
            const float shrink = bound / norm;
            y0 *= shrink; y1 *= shrink; y2 *= shrink;
        }
        const float g0 = y2 * q * ex, g1 = y2 * q * ey;
        out[0] = s1 * y0 - g0;
        out[1] = s1 * y1 - g1;
        out[2] = s2 * y0 + g0;
        out[3] = s2 * y1 + g1;
    };
"""
