# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Steel solver module.

Use :class:`~newton.solvers.SolverSteel` as the canonical public solver class.
"""

from .differentiable import DifferentiableDiagnostics, DifferentiableOptions
from .smoothing import SmoothedGradient, smoothed_gradient

__all__ = [
    "DifferentiableDiagnostics",
    "DifferentiableOptions",
    "SmoothedGradient",
    "smoothed_gradient",
]
