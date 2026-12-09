# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Test and tuning seam that pins the kernel and launch choices of SolverSteel."""

import contextlib
import contextvars
from collections.abc import Iterator, Mapping

_KERNEL_OVERRIDES: contextvars.ContextVar[Mapping[str, object] | None] = contextvars.ContextVar(
    "steel_kernel_overrides", default=None
)


@contextlib.contextmanager
def kernel_overrides(overrides: Mapping[str, object]) -> Iterator[None]:
    """Pin the kernel and launch choices of every solver constructed in this context.

    A solver reads the overrides once at construction and keeps them. Tasks and threads that
    inherit this context see the overrides; others do not. Keys: ``cholesky_kernel``, ``trisolve_kernel``,
    ``hinv_jt_kernel``, ``tile_threads``, ``serial_kernel_block_dim``,
    ``sparse_mass_matrix``, ``diagonal_mass``, ``propagation_tree_kernel``, ``mass_solve``
    (``"articulated_body"`` replaces the dense Cholesky factor, solve and ``H^-1 J^T`` of the dense articulation
    groups with articulated-body passes), ``parallel_tree_ab_factor_max_articulations`` (with
    ``mass_solve="articulated_body"`` and ``parallel_tree``, a non-negative integer, default ``None`` = no cap:
    factors the articulations of one DOF count over their trees only while there are at most that many of them;
    more keep the serial articulated-body factor, one thread per articulation, whose fuller warps are faster once
    the articulations fill the device. The tree tau solve is unaffected, and both factors give the same result
    bit for bit), ``contact_unit_sweep`` (``False``
    keeps rod worlds on the fused row sweep), ``rod_cholesky`` (``"panels"`` factors rod articulations with the
    double-precision panels), ``split_contact_jacobian`` (``False`` builds rod contact Jacobians one thread per
    contact), ``propagation_refine_paths`` (``False`` refines same-articulation propagation rows one
    articulation per thread), ``propagation_split_same_articulation_rows`` (``False`` steps those rows with
    their exact, unsplit response), ``tree_dynamics`` (``False`` keeps rod trees on the dense unconstrained
    velocity), ``rod_tree_kernel`` and ``rod_tree_factor``/``rod_tree_response``/``rod_tree_propagate``
    (``False`` keeps rod trees on the generic multi-DOF tree kernels), ``rod_serial_immediate`` (``False``
    colors the immediate response of rod worlds in ``solve_mode="colored"``), ``propagation_serial_units``
    (``False`` keeps the serial propagation sweep on its row-at-a-time kernel) and the ``colored_*`` sweep
    variants.

    ``closure_direct_factor="sparse"`` replaces the serial sweep over loop-closure rows by the
    experimental sparse direct solve (see ``closure_direct_sparse.py``), tuned by
    ``closure_direct_eps`` (row regularization, default ``1e-3``), ``closure_direct_bias``
    (``"baumgarte"`` or ``"implicit"`` with ``closure_direct_timeconst`` [s] and
    ``closure_direct_dampratio``), ``closure_direct_pivot_floor`` and ``closure_direct_pivot_shift``
    (defaults ``1e-4`` and ``1e-3``: a world whose factor meets a pivot at or below the floor times its
    diagonal entry of ``K``, which float32 cannot resolve, is factored again with the shift times
    ``diag(K)`` added, also in the refinements' proximal term; ``_closure_direct_sparse.status[0]``
    counts those refactors), ``closure_ds_threads`` (threads per world block),
    ``closure_ds_bc`` (update columns per pass) and ``closure_ds_timing`` (per-world phase times).
    The shift trades accuracy along the nearly singular direction for a finite factor: on a flat scissor's
    opening mode the shifted solve's velocities differ from the unshifted solution by tens of percent (the first
    steps of flat 6- and 8-unit scissors land 12-17% off a 256-iteration serial sweep instead of 1-3%), while
    worlds whose factor never meets the floor run the unshifted arithmetic. Where that mode's accuracy matters,
    use the serial sweep.
    Small factors take a dense variant instead (``closure_direct_dense.py``): ``closure_dd_lanes`` threads per
    world (default 4; 2 from 16,384 worlds for factors of at least 100 entries) each hold the factor of ``K`` in
    registers, only the entries of its fill pattern, and split the contact rows, ``closure_dd_threads`` per block
    (default 64). By default it takes articulations of up to 64 DOFs whose factor has at most 300 entries (a full
    24-DOF triangle), at most 600 from 4,096 worlds and at most 1,024 from 16,384 worlds;
    ``closure_direct_dense_max_dofs`` instead gives it every articulation of at most that many DOFs (0: the block
    solve everywhere). The two paths agree to float32 rounding, not bitwise, and the default choice depends on the
    world count: the same world can take the block solve in a batch of 2,048 worlds and the dense kernel in one of
    4,096, and the two runs part at rounding. To rerun one world of a large batch on the same path, set
    ``closure_direct_dense_max_dofs`` (with ``closure_direct_contacts="elim"``, also
    ``closure_compact_worlds_per_warp``, whose default also depends on the world count). The dense kernel is
    generated for each mechanism and compiled on its first step, then loaded from Warp's kernel cache: about 10 s up
    to 600 entries, but about 190 s for a full 946-entry factor (a 43-DOF folded scissor), which the default takes
    from 16,384 worlds.
    ``closure_direct_contacts="elim"`` adds contact rows to it: their responses come from the
    closure factor and ``closure_direct_contact_sweeps`` (default 16) sweeps solve them
    (``closure_ds_contact_warps`` and ``closure_ds_contact_rows_per_warp`` shape the response phase).
    The closure rows' impulses include their share of each contact push, so ``H (v_out - v_hat) = J^T lambda`` holds
    over all rows whenever the pivot shift does not fire (when it does, the contact responses use the shifted ``K``
    and the balance misses the shift's share), and ``body_parent_f`` carries the contact loads. Where a closure has
    redundant rows (a BALL closure on a planar loop needs two of its three), the regularization, not the physics,
    sets how the reaction splits along the redundant direction: the split is self-balancing and leaves
    ``J^T lambda`` unchanged, but ``body_parent_f`` can differ from the serial sweep's along that axis. On the
    landing four-bar at rest that is a hinge-axial squeeze of about 3 N at ``closure_direct_eps=1e-3`` and 0.07 N at
    ``1e-4``; under the landing impact it reaches about 200 N on the non-root bodies, about half the serial sweep's
    parent force, while the in-plane part stays within the serial sweeps' own spread (about 0.1% of the closure
    force at ``1e-4`` with 64 sweeps).
    With ``closure_direct_contacts="elim"`` the solve also takes joint-limit rows and mimic rows: like contact
    rows, their responses come from the closure factor and the same sweeps solve them, the limit rows projected to a
    non-negative impulse and the mimic rows bilateral. ``closure_direct_mimic="factor"`` instead adds each mimic row to
    the factor's static pattern as a one-row closure (default ``"sweep"``). These sweeps run plain by default;
    ``SolverSteel(nesterov_momentum=True)`` adds Steel's Nesterov momentum to them, which on a gripper holding an
    object lets one substep reach what plain sweeps need many substeps for. Without ``"elim"``, joint limits and swept
    mimic rows raise :class:`NotImplementedError`, as does a free rigid body or more than one articulation per world.
    ``closure_compact_worlds_per_warp`` packs that many worlds into each warp of those sweeps (1, 2, 4, 8,
    16 or 32, each world on ``32 / G`` lanes; same results to float32 rounding, bitwise when ``32 / G`` lanes
    cover the longest DOF path). The default ``"auto"`` keeps one world per warp until the warps no longer fit
    on the device at once and caps G by the mechanism's size and contact-row capacity
    (``closure_direct_compact.auto_worlds_per_warp``); a G whose shared memory does not fit raises
    :class:`ValueError` at construction.
    The sparse direct solve is correct on either mass solve, but on large looped mechanisms the dense Cholesky
    mass solve dominates the step (the Hoberman flower at resolution 2, one world: 199 ms per frame against
    2.37 ms with ``mass_solve="articulated_body"``), so pair it with the articulated-body solve there. Past the
    device's shared memory for its tiled triangular solve (157 DOFs at 99 KiB per block), the Cholesky
    mass solve takes one thread block per articulation instead.
    """
    token = _KERNEL_OVERRIDES.set(dict(overrides))
    try:
        yield
    finally:
        _KERNEL_OVERRIDES.reset(token)


def current_kernel_overrides() -> dict[str, object]:
    """Return a copy of the overrides active in the current context."""
    return dict(_KERNEL_OVERRIDES.get() or {})
