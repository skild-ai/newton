# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Mass-metric projection of the dense joint speed bounds used by SolverSteel."""

import warp as wp

from .kernels import PGS_CONSTRAINT_TYPE_JOINT_TARGET, PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT

# Shared by the warp-cooperative CUDA solve and its scalar CPU twin. The stored
# inverse is the inverse Delassus matrix on the active faces. Each partial step
# releases a face whose unilateral reaction has reached zero.
SPEED_LIMIT_BLOCK = """
struct SteelSpeedStep {
    int rows[8], count;
    float column[8], delta[8], impulse;
};

struct SteelSpeedLimitBlock {
    enum { capacity = 8 };
    bool iterative = false;
    int count = 0, rows[capacity];
    float reaction[capacity], inverse[capacity][capacity];

    inline void release(int k) {
        const int last = --count;
        const float pivot = inverse[k][k];
        #pragma unroll 1
        for (int i = 0; i <= last; ++i) {
            if (i == k) continue;
            #pragma unroll 1
            for (int j = 0; j <= last; ++j) {
                if (j != k) inverse[i][j] -= inverse[i][k] * inverse[k][j] / pivot;
            }
        }
        if (k != last) {
            #pragma unroll 1
            for (int i = 0; i < last; ++i) {
                if (i != k) inverse[i][k] = inverse[k][i] = inverse[last][i];
            }
            inverse[k][k] = inverse[last][last];
            rows[k] = rows[last];
            reaction[k] = reaction[last];
        }
    }

    inline void project(int row, float correction, float diagonal, SteelSpeedStep& step) {
        if (count == capacity) {
            step.count = 0;
            step.impulse = 0;
            iterative = true;
            return;
        }
        int slot[capacity];
        step.count = count;
        step.impulse = 0;
        #pragma unroll 1
        for (int k = 0; k < count; ++k) {
            slot[k] = k;
            step.rows[k] = rows[k];
            step.delta[k] = 0;
        }
        // Each partial step releases one old face. The last step adds the new face.
        #pragma unroll 1
        for (;;) {
            float direction[capacity];
            float pivot = diagonal;
            #pragma unroll 1
            for (int k = 0; k < count; ++k) {
                direction[k] = 0;
                #pragma unroll 1
                for (int j = 0; j < count; ++j) direction[k] += inverse[k][j] * step.column[slot[j]];
                pivot -= step.column[slot[k]] * direction[k];
            }
            // Dependent faces cannot provide an independent search direction.
            if (!(pivot > 1e-5f * diagonal)) {
                if (step.impulse != 0) { rows[count] = row; reaction[count++] = step.impulse; }
                iterative = true;
                return;
            }
            float impulse = correction / pivot;
            float fraction = 1;
            int leaving = -1;
            #pragma unroll 1
            for (int k = 0; k < count; ++k) {
                const float withdrawn = direction[k] * impulse;
                if (withdrawn * reaction[k] > 0) {
                    const float available = reaction[k] / withdrawn;
                    if (available < fraction) { fraction = available; leaving = k; }
                }
            }
            impulse *= fraction;
            #pragma unroll 1
            for (int k = 0; k < count; ++k) {
                const float delta = -direction[k] * impulse;
                reaction[k] += delta;
                step.delta[slot[k]] += delta;
            }
            step.impulse += impulse;
            if (leaving >= 0) {
                correction *= 1 - fraction;
                release(leaving);
                slot[leaving] = slot[count];
                continue;
            }
            #pragma unroll 1
            for (int k = 0; k < count; ++k) {
                #pragma unroll 1
                for (int j = 0; j < count; ++j) inverse[k][j] += direction[k] * direction[j] / pivot;
                inverse[k][count] = inverse[count][k] = -direction[k] / pivot;
            }
            inverse[count][count] = 1 / pivot;
            rows[count] = row;
            reaction[count++] = step.impulse;
            return;
        }
    }
};

SteelSpeedLimitBlock speed_block;
auto project_speed = [&](int row, float correction, float diagonal) {
    if (speed_block.iterative) {
        const float delta = correction / diagonal;
        speed_add_dual(row, delta);
        speed_apply(row, delta);
        return;
    }
    SteelSpeedStep step;
    #pragma unroll 1
    for (int k = 0; k < speed_block.count; ++k) step.column[k] = speed_cross(speed_block.rows[k], row);
    speed_block.project(row, correction, diagonal, step);
    #pragma unroll 1
    for (int k = 0; k < step.count; ++k) {
        if (step.delta[k] != 0.0f) speed_apply(step.rows[k], step.delta[k]);
    }
    if (step.impulse != 0.0f) speed_apply(row, step.impulse);
    if (speed_block.iterative) {
        // Carry every existing reaction into dual coordinate descent.
        speed_clear_dual();
        #pragma unroll 1
        for (int k = 0; k < speed_block.count; ++k) speed_add_dual(speed_block.rows[k], speed_block.reaction[k]);
    }
};
"""


@wp.func_native(
    f"""
    const int limit_type = {int(PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT)};
    const int drive_type = {int(PGS_CONSTRAINT_TYPE_JOINT_TARGET)};
    """
    + """
    auto speed_dual = [&](int row) { return wp::index(dual_scratch, world, row); };
    auto speed_add_dual = [&](int row, float delta) { wp::index(dual_scratch, world, row) += delta; };
    auto speed_clear_dual = [&]() { for (int i = 0; i < nrows; ++i) wp::index(dual_scratch, world, i) = 0; };
    auto speed_cross = [&](int a, int b) {
        float cross = 0;
        for (int d = 0; d < dofs; ++d) cross += wp::index(J, world, a, d) * wp::index(Y, world, b, d);
        return cross;
    };
    auto speed_apply = [&](int row, float impulse) {
        if (wp::index(types, world, row) == limit_type) wp::index(impulses, world, row) += impulse;
        for (int d = 0; d < dofs; ++d) wp::index(v, world, d) += wp::index(Y, world, row, d) * impulse;
    };
    """
    + SPEED_LIMIT_BLOCK
    + """
    int changed = 0;
    for (int pass = 0; pass < (speed_block.iterative ? 1024 : 64); ++pass) {
        bool adjusted = false;
        // Dedicated rows precede the fused clamps in the velocity-limit phase.
        for (int family = 0; family <= (fused != 0); ++family) {
            for (int row = 0; row < nrows; ++row) {
                if (wp::index(types, world, row) != (family ? drive_type : limit_type)) continue;
                const float diag = wp::index(diagonal, world, row);
                if (!(diag > 0)) continue;
                const float limit = family ? wp::index(limits, world, row) : wp::index(rhs, world, row);
                if (!family && !pass) wp::index(impulses, world, row) = 0;
                float speed = 0;
                for (int d = 0; d < dofs; ++d) speed += wp::index(J, world, row, d) * wp::index(v, world, d);
                const float old = speed_block.iterative ? speed_dual(row) : 0.0f;
                const float correction = family ? wp::min(wp::max(speed - diag * old, -limit), limit) - speed
                                                : wp::max(-limit - speed, -diag * old);
                if (wp::abs(correction) <= 1e-5f * wp::max(1.0f, limit)) continue;
                project_speed(row, correction, diag);
                adjusted = true;
            }
        }
        if (!adjusted) break;
        changed = 1;
    }
    return changed;
    """
)
def project_speed_limits_cpu(
    world: int,
    nrows: int,
    dofs: int,
    fused: int,
    types: wp.array2d[int],
    diagonal: wp.array2d[float],
    rhs: wp.array2d[float],
    limits: wp.array2d[float],
    J: wp.array3d[float],
    Y: wp.array3d[float],
    impulses: wp.array2d[float],
    v: wp.array2d[float],
    dual_scratch: wp.array2d[float],
) -> int:
    """Project admitted speed bounds and return whether an impulse was applied."""
    ...
