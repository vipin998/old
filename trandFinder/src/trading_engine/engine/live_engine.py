"""Live trading engine orchestrator (Quick-Live execution path).

``Application`` is a thin composition of single-responsibility mixins, one
per file in this package:

- ``StabilityEngineMixin``   - stability ranking (trading_engine.stability)
- ``WinnerSelectionMixin``   - canonical preset ranking + hysteresis/gates
- ``ExecStateMixin``         - execution-state JSON writing (phases)
- ``ExecLedgerMixin``        - ledger carry-forward / promotion merge
- ``ExecStateHelpersMixin``  - ledger helpers (archive, carried closes, ...)
- ``PresetSweepMixin``       - the all-presets sweep orchestration
- ``PresetHelpersMixin``     - per-preset row runner + clone detection
- ``SweepFinalizeMixin``     - ranking/comparison/exec-state finalization
- ``LiveFeedRunnerMixin``    - live session runner
- ``LiveFeedIterationMixin`` - per-trigger iteration body
- ``LiveFeedHelpersMixin``   - trigger/deadline/open-position helpers
- ``SingleRunMixin``         - single/gradual runs + preflight guards
- ``OutputReportingMixin``   - console tables + CSV comparison output
- ``TodayFilterMixin``       - today filtering + open-position summaries

Extracted from the original project's ``src/application.py``. Only the live
market-feed flow is implemented: configuration collection, warm-up,
WebSocket bar building, per-trigger preset sweeps, stability ranking and
execution-state ledger publication.
"""

from __future__ import annotations

import logging

from trading_engine.execution.optimizer import TimeframeOptimizer  # noqa: F401  (re-exported via mixins)
from trading_engine.factories import DependencyContainer
from trading_engine.models import TimeFrame
from trading_engine.prompts import InputHandler
from trading_engine.stability.engine import PF_CAP, StabilityEngineMixin  # noqa: F401
from trading_engine.utils.clock import RealClock

from .exec_ledger import ExecLedgerMixin
from .exec_state import ExecStateMixin
from .exec_state_helpers import ExecStateHelpersMixin
from .live_feed_helpers import LiveFeedHelpersMixin
from .live_feed_iteration import LiveFeedIterationMixin
from .live_feed_runner import LiveFeedRunnerMixin
from .output_reporting import OutputReportingMixin
from .preset_helpers import PresetHelpersMixin
from .preset_sweep import PresetSweepMixin
from .single_run import SingleRunMixin
from .sweep_finalize import SweepFinalizeMixin
from .today_filter import TodayFilterMixin
from .winner_selection import WinnerSelectionMixin

_log = logging.getLogger(__name__)

# Minimum #1 finishes before the stable-winner skip optimization activates
# (see PresetSweepMixin._run_all_presets). Overridable via LIVE_SKIP_MIN_FIRSTS.
STABLE_WINNER_MIN_FIRSTS = 15


def _stage_sets():
    return [
        ("stage1_15m", [TimeFrame.M15]),
        ("stage2_5m_15m", [TimeFrame.M5, TimeFrame.M15]),
        ("stage3_3m_5m_15m", [TimeFrame.M3, TimeFrame.M5, TimeFrame.M15]),
        ("stage4_2m_3m_5m_15m", [TimeFrame.M2, TimeFrame.M3, TimeFrame.M5, TimeFrame.M15]),
        ("stage5_1m_2m_3m_5m_15m", [TimeFrame.M1, TimeFrame.M2, TimeFrame.M3, TimeFrame.M5, TimeFrame.M15]),
    ]


class Application(
    StabilityEngineMixin,
    WinnerSelectionMixin,
    ExecStateMixin,
    ExecStateHelpersMixin,
    PresetSweepMixin,
    PresetHelpersMixin,
    SweepFinalizeMixin,
    LiveFeedRunnerMixin,
    LiveFeedIterationMixin,
    LiveFeedHelpersMixin,
    SingleRunMixin,
    OutputReportingMixin,
    TodayFilterMixin,
):
    def __init__(self):
        self.container = DependencyContainer()
        self.input_handler = InputHandler()
        self._clock = RealClock()

    def _now(self):
        return self._clock.now()

    def _today(self):
        return self._clock.today()

    def _date_str(self, fmt="%Y%m%d"):
        return self._now().strftime(fmt)
