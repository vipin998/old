"""CLI for the deterministic candle/scenario simulator.

Usage (from trandFinder project root)::

    .venv\\Scripts\\python.exe scripts\\run_simulator.py --list
    .venv\\Scripts\\python.exe scripts\\run_simulator.py --scenario orb_1m_blind_then_visible
    .venv\\Scripts\\python.exe scripts\\run_simulator.py --scenario all --out exports/simulator/run
    .venv\\Scripts\\python.exe scripts\\run_simulator.py --scenario tests/simulator/scenarios/my.yaml

Exit code is non-zero if any scenario fails.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path


def _ensure_src_on_path() -> None:
    root = Path(__file__).resolve().parents[1]
    src = root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))


_ensure_src_on_path()

from trading_engine.simulator.catalog import (  # noqa: E402
    get_scenario,
    iter_scenarios,
)
from trading_engine.simulator.runner import ScenarioRunner  # noqa: E402
from trading_engine.simulator.spec import load_scenarios  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenario", "-s", default="all",
        help="Scenario id, 'all', or path to a YAML/JSON scenario file",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Override scenario seed (only with a single scenario id/file)",
    )
    parser.add_argument(
        "--out", default=None,
        help="Artifact directory (one subdirectory per scenario id)",
    )
    parser.add_argument(
        "--list", action="store_true", help="List built-in scenario ids and exit",
    )
    parser.add_argument(
        "--no-grid", action="store_true", help="Exclude programmatic grid scenarios",
    )
    parser.add_argument("--json", action="store_true", help="Print JSON summary")
    args = parser.parse_args(argv)

    include_grid = not args.no_grid
    if args.list:
        for spec in iter_scenarios(include_grid=include_grid):
            print(f"{spec.id}\t{spec.description}")
        return 0

    if args.scenario == "all":
        specs = iter_scenarios(include_grid=include_grid)
    else:
        p = Path(args.scenario)
        if p.exists():
            specs = load_scenarios(p)
        else:
            spec = get_scenario(args.scenario, include_grid=include_grid)
            if spec is None:
                print(f"Unknown scenario: {args.scenario!r}", file=sys.stderr)
                return 2
            specs = [spec]
    if args.seed is not None and len(specs) != 1:
        print("--seed requires a single scenario", file=sys.stderr)
        return 2
    if args.seed is not None:
        specs = [replace(specs[0], seed=int(args.seed))]

    runner = ScenarioRunner(artifacts_dir=args.out, write_artifacts=True)
    results = []
    failed = 0
    for spec in specs:
        result = runner.run(spec)
        results.append(result)
        if not result.passed:
            failed += 1
        status = "PASS" if result.passed else "FAIL"
        print(f"[{status}] {spec.id} ({result.duration_ms:.1f} ms)")
        if not result.passed:
            print(result.explain_failure())
            if result.artifacts_dir:
                print(f"  artifacts: {result.artifacts_dir}")

    if args.json:
        print(json.dumps(
            {
                "total": len(results),
                "passed": len(results) - failed,
                "failed": failed,
                "results": [r.to_dict() for r in results],
            },
            indent=2, default=str,
        ))
    else:
        print(f"\n{len(results) - failed}/{len(results)} scenarios passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
