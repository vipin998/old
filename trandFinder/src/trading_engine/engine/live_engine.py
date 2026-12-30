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
from datetime import date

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
from .preset_sweep import STABLE_WINNER_MIN_FIRSTS, PresetSweepMixin
from .single_run import SingleRunMixin
from .sweep_decision_v2 import SweepDecisionV2Mixin
from .sweep_finalize import SweepFinalizeMixin
from .today_filter import TodayFilterMixin
from .winner_selection import WinnerSelectionMixin

_log = logging.getLogger(__name__)

# Re-exported from .preset_sweep (canonical home), where the stable-winner
# skip optimization actually reads it. Kept importable from this module for
# backward compatibility (see trading_engine.engine.__init__).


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
    SweepDecisionV2Mixin,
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

    def _make_clock(self, config):
        """RealClock for LIVE; ReplayClock for HISTORICAL (same interface).

        The live flow only calls now()/today() — swapping the clock changes
        timestamps (session dirs, today-filters, deadlines), never logic.
        """
        if str(getattr(config, "data_mode", "LIVE") or "LIVE").upper() == "HISTORICAL":
            from trading_engine.utils.clock import ReplayClock

            replay_date = str(getattr(config, "replay_date", "") or "").strip()
            session_date = (
                date.fromisoformat(replay_date) if replay_date else self._today()
            )
            speed_raw = getattr(config, "replay_speed", None)
            speed = 60.0 if speed_raw is None else float(speed_raw)  # 0 = instant
            return ReplayClock(
                session_date=session_date,
                start_time=getattr(config, "replay_start_time", "") or "09:15",
                speed=speed,
                end_time=getattr(config, "replay_end_time", "") or None,
            )
        return RealClock()

    def _now(self):
        return self._clock.now()

    def _today(self):
        return self._clock.today()

    def _date_str(self, fmt="%Y%m%d"):
        return self._now().strftime(fmt)
