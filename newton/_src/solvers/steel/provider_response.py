# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Body-space propagation of a generalized factor supplied before row assembly.

A provider can introduce couplings across branches. The original articulated
tree recursion no longer factors that operator. Project only row-bearing bodies,
then apply the accumulated body impulses once per sweep in joint order.

Provider contract (installed at construction via ``kernel_overrides({"response_provider": provider})``;
internal extension point with a version-specific ABI and no cross-version compatibility guarantee):

- ``prepare(solver, state_in, state_aug, control, contacts, dt)`` may update the free velocity and
  matching response factors in place before constraint assembly. Only the lower triangles of
  ``solver._L_by_size`` (positive Cholesky factors) and ``solver._v_hat`` may be modified.
- ``finish(solver, state_in, state_aug, control, contacts, dt)`` receives the same arguments after
  the velocity solve and before integration, and may read ``solver._v_out``.
- All other solver, state and augmented arrays are borrowed, read-only and valid only during the call.
- Requires fresh dense factors and no kinematic DOFs, pre-elimination or subsequent velocity passes.
- BALL, REVOLUTE and FIXED loop closures are constraint rows assembled after ``prepare``, so they are
  solved with the provider's factor. The factor covers tree DOFs only: the DOFs of a loop joint have
  entries in ``solver._v_hat`` and ``solver._v_out`` but none in ``solver._L_by_size``. Loop-closing
  rods and the sparse direct closure solve are rejected.
- For sleeping, implement ``mark_awake(solver, mask)`` to flag every articulation with an incoming
  load in a cleared ``int32`` array before island selection.
- Propagation projects the new factor to body space instead of using tree inertia.
- The provider owns its buffers, must support the selected solver configuration, and must enqueue
  capture-safe operations on the current stream during graph capture.
"""

import warp as wp

from .friction_patches import WARP_DETERMINISM_OFF

wp.set_module_options({"enable_backward": False, **WARP_DETERMINISM_OFF})


@wp.kernel
def _count(art: wp.array[int], seen: wp.array[int], counts: wp.array[int]):
    b = wp.tid()
    if art[b] >= 0 and seen[b]:
        wp.atomic_add(counts, art[b], 1)


@wp.kernel
def _project(
    arts: wp.array[int],
    ranges: wp.array[int],
    child: wp.array[int],
    parent: wp.array[int],
    joint: wp.array[int],
    starts: wp.array[int],
    seen: wp.array[int],
    com: wp.array2d[float],
    axes: wp.array[wp.spatial_vector],
    L: wp.array3d[float],
    W: wp.array3d[float],
    Y: wp.array3d[float],
):
    g, slot, k = wp.tid()
    a = arts[g]
    first = ranges[2 * a]
    j = first + slot
    if j >= ranges[2 * a + 1]:
        return
    b = child[j]
    if not seen[b]:
        return
    r = wp.vec3(com[b, 0], com[b, 1], com[b, 2])
    off = starts[first]
    n = L.shape[1]
    # J maps joint rates to world-axis twists at the body's COM.
    for i in range(n):
        W[b, k, i] = 0.0
    while j >= first:
        for d in range(starts[j], starts[j + 1]):
            axis = axes[d]
            ang = wp.spatial_bottom(axis)
            twist = wp.spatial_vector(wp.spatial_top(axis) + wp.cross(ang, r), ang)
            W[b, k, d - off] = twist[k]
        p = parent[j]
        if p < 0:
            break
        j = joint[p]
    # W = J L^-T and Y = W L^-1.
    for i in range(n):
        x = W[b, k, i]
        for t in range(i):
            x -= L[g, i, t] * W[b, k, t]
        W[b, k, i] = x / L[g, i, i]
    for rev in range(n):
        i = n - rev - 1
        y = W[b, k, i]
        for t in range(i + 1, n):
            y -= L[g, t, i] * Y[b, k, t]
        Y[b, k, i] = y / L[g, i, i]


@wp.kernel
def _blocks(
    art: wp.array[int],
    seen: wp.array[int],
    counts: wp.array[int],
    widths: wp.array[int],
    W: wp.array3d[float],
    response: wp.array3d[float],
    split: wp.array3d[float],
):
    b, i, j = wp.tid()
    a = art[b]
    if a < 0 or not seen[b]:
        return
    value = float(0.0)
    for t in range(widths[a]):
        value += W[b, i, t] * W[b, j, t]
    response[b, i, j] = value
    # ||sum_b W_b^T p_b||² <= count * sum_b ||W_b^T p_b||².
    # Only the parallel sweep metric is split. The impulse return is exact.
    split[b, i, j] = float(counts[a]) * value


@wp.kernel
def _apply(
    arts: wp.array[int],
    ranges: wp.array[int],
    child: wp.array[int],
    starts: wp.array[int],
    seen: wp.array[int],
    Y: wp.array3d[float],
    impulse: wp.array2d[float],
    velocity: wp.array[float],
):
    g, i = wp.tid()
    a = arts[g]
    first = ranges[2 * a]
    dv = float(0.0)
    for j in range(first, ranges[2 * a + 1]):
        b = child[j]
        if seen[b]:
            for k in range(6):
                dv += Y[b, k, i] * impulse[b, k]
    velocity[starts[first] + i] += dv


class ProviderPropagation:
    def __init__(self, solver):
        m = solver.model
        self.counts = wp.zeros(m.articulation_count, dtype=int, device=m.device)
        self.W = wp.empty((m.body_count, 6, max(solver._size_groups, default=1)), dtype=float, device=m.device)
        self.Y = wp.empty_like(self.W)

    def project(self, s, aug):
        m = s.model
        seen = s._propagation_body_split_seen
        self.counts.zero_()
        wp.launch(_count, m.body_count, [s._body_to_articulation, seen, self.counts], device=m.device)
        for n in s._propagation_tree_sizes:
            wp.launch(
                _project,
                (s._n_arts_by_size[n], s._propagation_max_joints[n], 6),
                [
                    s._group_to_art[n],
                    s._propagation_joint_range,
                    m.joint_child,
                    m.joint_parent,
                    s._body_to_joint,
                    m.joint_qd_start,
                    seen,
                    s._propagation_body_com_rel,
                    aug._joint_S_s,
                    s._L_by_size[n],
                    self.W,
                    self.Y,
                ],
                device=m.device,
            )
        wp.launch(
            _blocks,
            (m.body_count, 6, 6),
            [
                s._body_to_articulation,
                seen,
                self.counts,
                s._articulation_response_dof_count,
                self.W,
                s._propagation_body_response,
                s._propagation_body_response_split,
            ],
            device=m.device,
        )

    def apply(self, s):
        m = s.model
        for n in s._propagation_tree_sizes:
            wp.launch(
                _apply,
                (s._n_arts_by_size[n], n),
                [
                    s._group_to_art[n],
                    s._propagation_joint_range,
                    m.joint_child,
                    m.joint_qd_start,
                    s._propagation_body_split_seen,
                    self.Y,
                    s._propagation_body_impulses,
                    s._v_out,
                ],
                device=m.device,
            )
        s._propagation_body_impulses.zero_()
        s._propagation_refresh_twists(force=True)


@wp.kernel
def pinch_blocks(
    bodies: wp.array2d[int],
    count: wp.array[int],
    owner: wp.array[int],
    widths: wp.array[int],
    W: wp.array3d[float],
    response: wp.array4d[float],
):
    """Cross-body mobility for the selected pinch, including arbitrary branch couplings."""
    world, src, dst, lane = wp.tid()
    if src >= count[world] or dst >= count[world]:
        return
    a = bodies[world, src]
    b = bodies[world, dst]
    i, j = lane // 6, lane % 6
    value = float(0.0)
    if owner[a] >= 0 and owner[a] == owner[b]:
        for k in range(widths[owner[a]]):
            value += W[a, i, k] * W[b, j, k]
    response[world, src * 6 + i, dst, j] = value
