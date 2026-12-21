# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Compatibility alias to Newton's shared CUDA virtual-memory utility."""

from __future__ import annotations

import sys

from ...core import vmm as _core_vmm

sys.modules[__name__] = _core_vmm
