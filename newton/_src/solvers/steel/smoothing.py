# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Randomized smoothing of rollout gradients across contact events."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class SmoothedGradient:
    """Estimate of the gradient of a Gaussian-smoothed loss, returned by :func:`smoothed_gradient`.

    .. experimental::

        The estimators and fields may change without prior notice.
    """

    gradient: np.ndarray
    """Estimate of ``d/dtheta E[L(theta + sigma z)]``, ``z ~ N(0, I)``, from the selected estimator."""
    standard_error: np.ndarray
    """Standard error of :attr:`gradient` per component, from the spread of the antithetic pairs."""
    loss: float
    """Mean of the sampled losses: an estimate of the smoothed loss ``E[L(theta + sigma z)]``."""
    samples: int
    """Rollouts evaluated (twice the number of antithetic pairs)."""
    first_order: np.ndarray | None
    """Mean of the sampled tape gradients (``estimator="first_order"`` or ``"both"``), else ``None``."""
    zeroth_order: np.ndarray | None
    """Mean of the antithetic loss differences ``(L(theta + sigma z) - L(theta - sigma z)) z / (2 sigma)``
    (``estimator="zeroth_order"`` or ``"both"``), else ``None``."""
    bias_score: float | None
    """``estimator="both"``: the largest ``|first_order - zeroth_order|`` per component over its standard error,
    taken from the spread of the pairs' differences. The zeroth-order estimate is unbiased for the smoothed loss; the
    first-order one is too where the loss is continuous inside the smoothing radius and the tape gradient is the
    derivative of the forward. Values above about 3 mean the tape gradients are biased: the loss jumps inside the
    radius, or the backward differentiates a smoothed problem, as the barrier adjoint does. The noise of the
    zeroth-order estimate lowers the score, so a small score is no proof of zero bias. Over ``n`` unbiased components
    the largest ratio is typically ``sqrt(2 ln n)``, so compare large inputs against that. ``None`` otherwise."""
    zeroth_order_error: np.ndarray | None
    """Standard error of :attr:`zeroth_order` per component, else ``None``."""


def _evaluate(fn: Callable, theta: np.ndarray, need_gradient: bool) -> tuple[float, np.ndarray | None]:
    result = fn(theta)
    if isinstance(result, tuple):
        loss, gradient = result
        gradient = np.asarray(gradient, dtype=np.float64).reshape(theta.shape)
    else:
        if need_gradient:
            raise ValueError('smoothed_gradient: estimator "first_order" and "both" need fn to return (loss, gradient)')
        loss, gradient = result, None
    return float(loss), gradient


def smoothed_gradient(
    fn: Callable[[np.ndarray], float | tuple[float, np.ndarray]],
    theta: np.ndarray,
    sigma: float | np.ndarray,
    pairs: int,
    *,
    estimator: Literal["first_order", "zeroth_order", "both"] = "first_order",
    rng: np.random.Generator | int | None = None,
) -> SmoothedGradient:
    """Estimate the gradient of the Gaussian-smoothed loss ``E[L(theta + sigma z)]`` by randomized smoothing.

    A rollout through contact is piecewise smooth in its inputs: each impact, release or stick-slip change moves the
    rollout to another piece. The tape gradient of one rollout is the derivative of its own piece. Across a long
    horizon with impacts it can change sign between nearby inputs, while central differences change with their step.
    The smoothed loss has a gradient that varies smoothly with ``theta``; this function samples it with ``pairs``
    antithetic pairs ``theta +- sigma z``, which cancel the even terms of the loss around ``theta``.

    ``estimator="first_order"`` averages the tape gradients of the sampled rollouts. Its variance is low, and it is
    the smoothed gradient when the loss is continuous in ``theta``. Where the loss jumps (a contact that the
    collision pipeline reports only after penetration, a box that tips over or not), the tape gradients miss the
    jumps and the average is biased. ``"zeroth_order"`` uses only the losses: it is unbiased for any loss, but its
    variance grows with the dimension of ``theta`` and with ``1 / sigma^2``. ``"both"`` computes the two estimates
    from the same samples, returns the first-order one as :attr:`SmoothedGradient.gradient`, and reports their
    disagreement in :attr:`SmoothedGradient.bias_score`.

    ``sigma`` sets the trade-off: a larger radius smooths more contact events (lower variance across ``theta``)
    and moves the optimum of the smoothed loss further from the optimum of the loss itself (more bias). Each
    estimate costs ``2 * pairs`` rollouts. For a deterministic smoothed gradient at the cost of one rollout, see the
    barrier adjoint (``DifferentiableOptions(pgs_adjoint="barrier")``) in ``docs/solvers/steel_differentiable.rst``.

    .. experimental::

        The estimators and their arguments may change without prior notice.

    Args:
        fn: The rollout. It takes ``theta`` (a float64 array of ``theta``'s shape) and returns the loss, or
            ``(loss, gradient)`` with ``gradient`` the tape gradient of the loss in ``theta``. The first-order and
            ``"both"`` estimators need the gradient.
        theta: Inputs at which to estimate the smoothed gradient.
        sigma: Smoothing radius, a positive scalar or an array of ``theta``'s shape (one radius per input).
        pairs: Number of antithetic pairs, at least 2.
        estimator: ``"first_order"``, ``"zeroth_order"`` or ``"both"``.
        rng: Random generator or seed of the perturbations. Pass the same seed at two inputs for common random
            numbers.

    Returns:
        The estimate and its standard error.
    """
    if estimator not in ("first_order", "zeroth_order", "both"):
        raise ValueError(f"unknown estimator {estimator!r}")
    if int(pairs) != pairs or pairs < 2:
        raise ValueError(f"pairs must be an integer of at least 2, got {pairs}")
    pairs = int(pairs)
    theta = np.asarray(theta, dtype=np.float64)
    sigma = np.broadcast_to(np.asarray(sigma, dtype=np.float64), theta.shape)
    if not np.all(np.isfinite(sigma)) or not np.all(sigma > 0.0):
        raise ValueError("sigma must be finite and > 0")
    rng = np.random.default_rng(rng)
    need_gradient = estimator != "zeroth_order"
    first, zeroth, losses = [], [], []
    for _ in range(pairs):
        z = rng.standard_normal(theta.shape)
        loss_plus, gradient_plus = _evaluate(fn, theta + sigma * z, need_gradient)
        loss_minus, gradient_minus = _evaluate(fn, theta - sigma * z, need_gradient)
        losses += [loss_plus, loss_minus]
        if need_gradient:
            first.append(0.5 * (gradient_plus + gradient_minus))
        if estimator != "first_order":
            zeroth.append((loss_plus - loss_minus) * z / (2.0 * sigma))

    def mean_and_error(values):
        values = np.stack(values)
        return values.mean(axis=0), values.std(axis=0, ddof=1) / np.sqrt(len(values))

    first_order = first_error = zeroth_order = zeroth_error = None
    if first:
        first_order, first_error = mean_and_error(first)
    if zeroth:
        zeroth_order, zeroth_error = mean_and_error(zeroth)
    bias_score = None
    if first and zeroth:
        difference, scale = mean_and_error([a - b for a, b in zip(first, zeroth, strict=True)])
        difference = np.abs(difference)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(scale > 0.0, difference / scale, np.where(difference > 0.0, np.inf, 0.0))
        bias_score = float(np.max(ratio))
    gradient, error = (zeroth_order, zeroth_error) if estimator == "zeroth_order" else (first_order, first_error)
    return SmoothedGradient(
        gradient=gradient,
        standard_error=error,
        loss=float(np.mean(losses)),
        samples=2 * pairs,
        first_order=first_order,
        zeroth_order=zeroth_order,
        bias_score=bias_score,
        zeroth_order_error=zeroth_error,
    )
