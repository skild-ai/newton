# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Steel solver module.

Use :class:`~newton.solvers.SolverSteel` as the canonical public solver class.

Steel's manual, tutorials, option reference and changelog are at
https://steel.skild.ai/ and are not shipped in this package.
"""

from .differentiable import DifferentiableDiagnostics, DifferentiableOptions

__all__ = [
    "DifferentiableDiagnostics",
    "DifferentiableOptions",
]
