"""Artifact and report writers for simulator runs."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List


def jsonable(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    try:
        import numpy as np
        import pandas as pd

        if isinstance(value, np.generic):
            return jsonable(value.item())
        if isinstance(value, pd.Timestamp):
            return str(value)
        if isinstance(value, (list, tuple)):
            return [jsonable(v) for v in value]
        if isinstance(value, dict):
            return {str(k): jsonable(v) for k, v in value.items()}
    except Exception:
        pass
    return str(value)


def write_report(result, run_dir: str | Path) -> Dict[str, str]:
    """Write ``report.json`` and ``report.md`` for a ScenarioResult."""
    out_dir = Path(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = result.to_dict() if hasattr(result, "to_dict") else dict(result)
    json_path = out_dir / "report.json"
    json_path.write_text(
        json.dumps(jsonable(payload), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    lines: List[str] = []
    lines.append(f"# Simulator Scenario Report: {payload.get('id', '?')}")
    lines.append("")
    lines.append(f"- **Status:** {'PASS' if payload.get('passed') else 'FAIL'}")
    lines.append(f"- **Description:** {payload.get('description', '')}")
    if payload.get("error"):
        lines.append(f"- **Error:** `{payload['error']}`")
    lines.append(f"- **Covers:** {', '.join(payload.get('covers', []))}")
    lines.append("")
    lines.append("## Expectations")
    lines.append("")
    lines.append("| Result | Predicate | Message |")
    lines.append("|---|---|---|")
    for exp in payload.get("expectations", []):
        status = "PASS" if exp.get("passed") else "FAIL"
        msg = str(exp.get("message", "")).replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {status} | `{exp.get('predicate', '')}` | {msg} |")
    lines.append("")
    lines.append("## Observations")
    lines.append("")
    obs = payload.get("observations", {})
    for key, val in obs.items():
        if isinstance(val, dict):
            lines.append(f"- **{key}:** {json.dumps(jsonable(val), ensure_ascii=False)}")
        else:
            lines.append(f"- **{key}:** {jsonable(val)}")
    lines.append("")
    md_path = out_dir / "report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return {"json": str(json_path), "markdown": str(md_path)}
