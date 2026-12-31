# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""End-to-end automated tests for the Mariachii Closed Dev-Tester Pipeline."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_HUB_DIR = Path(__file__).resolve().parent
if str(_HUB_DIR) not in sys.path:
    sys.path.insert(0, str(_HUB_DIR))

from hub_test_e2e_core import TesterHubE2ECoreMixin  # noqa: E402
from hub_test_e2e_ops import TesterHubE2EOpsMixin  # noqa: E402
from hub_test_processed import (  # noqa: E402
    GoldenInboxTest,
    ProcessedTabWorkflowTest,
    ReplayOutcomeTest,
)
from hub_test_support import TesterHubE2EBase  # noqa: E402


class TesterHubE2ETest(TesterHubE2ECoreMixin, TesterHubE2EOpsMixin, TesterHubE2EBase):
    """Composed E2E test suite preserving exact class/test names and zero-duplicate discovery."""


__all__ = [
    "GoldenInboxTest",
    "ProcessedTabWorkflowTest",
    "ReplayOutcomeTest",
    "TesterHubE2ETest",
]

if __name__ == "__main__":
    unittest.main()
