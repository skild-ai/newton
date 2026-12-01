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
    groups with articulated-body passes), ``contact_unit_sweep`` (``False``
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
    The sparse direct solve is correct on either mass solve, but on large looped mechanisms the dense Cholesky
    mass solve dominates the step (the Hoberman flower at resolution 2, one world: 199 ms per frame against
    2.37 ms with ``mass_solve="articulated_body"``), so pair it with the articulated-body solve there. Past the
    device's shared memory for its tiled triangular solve (157 DOFs at 99 KiB per block), the Cholesky
    mass solve raises :class:`ValueError` at construction and suggests the articulated-body solve.
    """
    token = _KERNEL_OVERRIDES.set(dict(overrides))
    try:
        yield
    finally:
        _KERNEL_OVERRIDES.reset(token)


def current_kernel_overrides() -> dict[str, object]:
    """Return a copy of the overrides active in the current context."""
    return dict(_KERNEL_OVERRIDES.get() or {})
