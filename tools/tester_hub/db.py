# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""SQLite persistence, crash clustering, chunk tracking, AI queue, and LRU quota management
for the Mariachii Closed Dev-Tester Pipeline."""

from __future__ import annotations

import sys
import types

try:
    from . import db_ai_queue as _db_ai_queue
    from . import db_core as _db_core
    from . import db_maintenance as _db_maintenance
    from . import db_reports as _db_reports
    from .db_ai_queue import TesterHubDBAiQueueMixin
    from .db_core import TesterHubDBCoreMixin
    from .db_maintenance import TesterHubDBMaintenanceMixin
    from .db_reports import TesterHubDBReportsMixin
except ImportError:
    import db_ai_queue as _db_ai_queue
    import db_core as _db_core
    import db_maintenance as _db_maintenance
    import db_reports as _db_reports
    from db_ai_queue import TesterHubDBAiQueueMixin
    from db_core import TesterHubDBCoreMixin
    from db_maintenance import TesterHubDBMaintenanceMixin
    from db_reports import TesterHubDBReportsMixin

_SUBMODULES = (_db_core, _db_reports, _db_ai_queue, _db_maintenance)

globals().update({k: v for k, v in vars(_db_core).items() if not k.startswith("__")})


class TesterHubDB(
    TesterHubDBCoreMixin,
    TesterHubDBReportsMixin,
    TesterHubDBAiQueueMixin,
    TesterHubDBMaintenanceMixin,
):
    """Thread-safe SQLite database facade composing core, reports, AI queue, and maintenance mixins."""


class _DbFacadeModule(types.ModuleType):
    """Propagate module-level attribute monkeypatches (e.g. unittest.mock.patch('db.X')) to mixins."""

    def __setattr__(self, name: str, value) -> None:
        super().__setattr__(name, value)
        if not name.startswith("__") and name != "TesterHubDB":
            for mod in _SUBMODULES:
                if hasattr(mod, name):
                    setattr(mod, name, value)

    def __delattr__(self, name: str) -> None:
        super().__delattr__(name)
        if not name.startswith("__") and name != "TesterHubDB":
            for mod in _SUBMODULES:
                if hasattr(mod, name):
                    delattr(mod, name)


sys.modules[__name__].__class__ = _DbFacadeModule
