"""Deterministic synthetic/historical scenario simulator for trandFinder.

See ``simulator.md`` in the project root for the design and catalog of
scenario families.  The package is split into small, testable modules:

* :mod:`trading_engine.simulator.spec` — scenario dataclasses + YAML loader
* :mod:`trading_engine.simulator.calendar` — IST right-labelled sessions
* :mod:`trading_engine.simulator.sources` — historical/hybrid data sources
* :mod:`trading_engine.simulator.generator` — synthetic candle generation
* :mod:`trading_engine.simulator.features` — exact feature-table helpers
* :mod:`trading_engine.simulator.oracles` — independent reference oracles
* :mod:`trading_engine.simulator.anchors` — synthetic HTF anchors / merge
* :mod:`trading_engine.simulator.runner` — scenario execution + assertions
* :mod:`trading_engine.simulator.catalog` — built-in scenarios and grids
* :mod:`trading_engine.simulator.report` — artifact/report writers
"""

from __future__ import annotations

__all__ = [
    "ScenarioSpec",
    "ScenarioRunner",
    "ScenarioResult",
]

from .runner import ScenarioResult, ScenarioRunner
from .spec import ScenarioSpec
