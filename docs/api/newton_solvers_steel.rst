.. SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

newton.solvers.steel
====================

Steel solver module.

Use :class:`~newton.solvers.SolverSteel` as the canonical public solver class.

.. note::

   This page documents helper functions exposed through the ``newton.solvers.steel`` attribute.
   Because ``newton.solvers`` is a module rather than a package, use
   ``from newton.solvers import steel`` instead of ``import newton.solvers.steel``.

.. py:module:: newton.solvers.steel
.. currentmodule:: newton.solvers.steel

.. rubric:: Classes

.. autoclass:: CheckpointedRollout

.. autoclass:: DifferentiableDiagnostics

.. autoclass:: DifferentiableOptions

.. autoclass:: SmoothedGradient

.. autoclass:: TorchRollout

.. rubric:: Functions

.. autofunction:: smoothed_gradient
