import os
import re


_VIOLATION_FOLDERS = ("strategies", "services")
_EXCLUDE_FILES = {"backtest_service.py", "lint_rules.py"}
_NORMALIZATION_DANGER_PATTERNS = [
    (
        re.compile(r"MinMaxScaler|StandardScaler|RobustScaler|Normalizer|maxabs_scale|minmax_scale"),
        "sklearn.preprocessing scaler imported",
    ),
    (
        re.compile(r"\.fit_transform\(\s*(?:df|data|df_all|df_full|combined|features)\b"),
        ".fit_transform() on full dataset (no train/test split visible)",
    ),
    (
        re.compile(r"_scaler\.fit\(\s*(?:df|data|df_all|df_full|combined|features)\b"),
        "scaler.fit() on full dataset (fit on training data only required)",
    ),
    (
        re.compile(r"preprocessing\.(?:scale|normalize|minmax_scale)\(\s*(?:df|data|df_full)\b"),
        "sklearn.preprocessing applied to full dataset",
    ),
]
_FULL_ILLEGAL_PATTERNS = [
    (
        re.compile(r"normalization_mode\s*=\s*['\"]full_illegal['\"]"),
        "normalization_mode='full_illegal' is explicitly blocked",
    ),
]
_MERGE_ASOF_DANGER_PATTERNS = [
    (
        re.compile(r"merge_asof\(.*direction\s*=\s*['\"]forward['\"]"),
        "merge_asof with direction='forward' -- future data leak (look-ahead)",
    ),
    (
        re.compile(r"merge_asof\(.*direction\s*=\s*['\"]nearest['\"]"),
        "merge_asof with direction='nearest' -- ambiguous at boundaries",
    ),
    (
        re.compile(r"merge_asof\(.*direction\s*=\s*['\"]backward['\"]"),
        "merge_asof with direction='backward' -- correct, safe",
    ),
]
_MERGE_ASOF_FORWARD_PATTERNS = [
    (
        re.compile(r"merge_asof\(.*direction\s*=\s*['\"]forward['\"]"),
        "merge_asof direction='forward' used -- look-ahead bias",
    ),
]


def _has_negative_shift(source_code: str) -> bool:
    shift_pattern = re.compile(r"\.shift\(\s*-+")
    if not shift_pattern.search(source_code):
        return False
    return True


def _scan_file(filepath: str) -> list[tuple[int, str]]:
    violations = []
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            lines = f.readlines()
    except Exception:
        return violations
    for i, line in enumerate(lines, start=1):
        if _has_negative_shift(line):
            violations.append((i, line.rstrip("\n").rstrip()))
    return violations


def _scan_directory(directory: str) -> dict[str, list[tuple[int, str]]]:
    results: dict[str, list[tuple[int, str]]] = {}
    if not os.path.isdir(directory):
        return results
    for root, _dirs, files in os.walk(directory):
        for fname in files:
            if not fname.endswith(".py"):
                continue
            fullpath = os.path.join(root, fname)
            relpath = os.path.relpath(fullpath, directory)
            if fname in _EXCLUDE_FILES:
                continue
            violations = _scan_file(fullpath)
            if violations:
                results[relpath] = violations
    return results


def _scan_file_for_patterns(filepath: str, patterns: list) -> list[tuple[int, str, str]]:
    hits = []
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            lines = f.readlines()
    except Exception:
        return hits
    for i, line in enumerate(lines, start=1):
        for pat, desc in patterns:
            if pat.search(line):
                hits.append((i, line.rstrip("\n").rstrip(), desc))
                break
    return hits


def _scan_directory_for_patterns(directory: str, patterns: list) -> dict[str, list[tuple[int, str, str]]]:
    results: dict[str, list[tuple[int, str, str]]] = {}
    if not os.path.isdir(directory):
        return results
    for root, _dirs, files in os.walk(directory):
        for fname in files:
            if not fname.endswith(".py"):
                continue
            fullpath = os.path.join(root, fname)
            relpath = os.path.relpath(fullpath, directory)
            if fname in _EXCLUDE_FILES:
                continue
            hits = _scan_file_for_patterns(fullpath, patterns)
            if hits:
                results[relpath] = hits
    return results


def run_negative_shift_ban(config) -> None:
    if not bool(getattr(config, "negative_shift_ban", False)):
        return

    src_path = os.path.join(os.path.dirname(__file__), "..")
    src_path = os.path.abspath(src_path)

    all_violations: dict[str, list[tuple[int, str]]] = {}
    for folder in _VIOLATION_FOLDERS:
        target_dir = os.path.join(src_path, folder)
        violations = _scan_directory(target_dir)
        for relpath, vlist in violations.items():
            key = f"src/{folder}/{relpath}"
            all_violations[key] = vlist

    if not all_violations:
        return

    lines = ["NEGATIVE SHIFT BAN: negative shift detected in strategy/backtest code:"]
    for filepath, vlist in sorted(all_violations.items()):
        lines.append(f"\n  {filepath}:")
        for lineno, line_text in vlist:
            lines.append(f"    L{lineno}: {line_text}")
    lines.append(
        "\nFix: replace negative shifts with .shift(1) or another lagged access. "
        "Negative shifts read future data and cause lookahead bias."
    )
    raise ValueError("\n".join(lines))


def run_normalization_lookahead_check(config) -> None:
    mode = str(getattr(config, "normalization_mode", "none") or "none")
    do_test = bool(getattr(config, "normalization_lookahead_test", True))
    do_warn = bool(getattr(config, "normalization_warn_if_full_dataset", True))

    if mode == "full_illegal":
        raise ValueError(
            "NORMALIZATION LOOKAHEAD: normalization_mode='full_illegal' is "
            "explicitly blocked. Use 'none' (default), 'expanding', or 'rolling'. "
            "MinMaxScaler.fit() on the full dataset leaks future price ranges into "
            "training data -- pure lookahead bias."
        )

    if not do_test and not do_warn:
        return

    src_path = os.path.join(os.path.dirname(__file__), "..")
    src_path = os.path.abspath(src_path)

    all_patterns = [p for p in _NORMALIZATION_DANGER_PATTERNS]
    if mode == "full_illegal":
        all_patterns.extend(_FULL_ILLEGAL_PATTERNS)

    all_hits: dict[str, list[tuple[int, str, str]]] = {}
    for folder in _VIOLATION_FOLDERS:
        target_dir = os.path.join(src_path, folder)
        hits = _scan_directory_for_patterns(target_dir, all_patterns)
        for relpath, vlist in hits.items():
            key = f"src/{folder}/{relpath}"
            all_hits[key] = vlist

    if not all_hits:
        return

    lines = ["NORMALIZATION LOOKAHEAD CHECK: potential data leak detected:"]
    for filepath, vlist in sorted(all_hits.items()):
        lines.append(f"\n  {filepath}:")
        for lineno, line_text, desc in vlist:
            lines.append(f"    L{lineno}: {desc}")
            lines.append(f"          {line_text}")
    lines.append(
        "\nFix: fit scaler on training data only. Example: "
        "scaler = MinMaxScaler().fit(train_data[['feature']]) then "
        "scaled_train = scaler.transform(train_data); "
        "scaled_test = scaler.transform(test_data). "
        "Never fit on the combined train+test dataset."
    )

    if do_test:
        raise ValueError("\n".join(lines))
    elif do_warn:
        print(f"  [NORMALIZATION-WARN] {lines[0]}")
        for filepath, vlist in sorted(all_hits.items()):
            print(f"    {filepath}:")
            for lineno, _line_text, desc in vlist:
                print(f"      L{lineno}: {desc}")


def run_merge_asof_direction_audit(config) -> None:
    if not bool(getattr(config, "mtf_merge_direction_audit", True)):
        return

    direction = str(getattr(config, "mtf_merge_asof_direction", "backward") or "backward")
    if direction not in ("backward", "forward"):
        raise ValueError(
            f"MTF MERGE DIRECTION: mtf_merge_asof_direction='{direction}' is invalid. "
            "Use 'backward' (safe, no look-ahead) or 'forward' (debug only for negative test)."
        )

    if direction == "forward":
        do_neg_test = bool(getattr(config, "mtf_forward_merge_negative_test", True))
        if do_neg_test:
            print(
                "  [MTF-FORWARD-TEST] direction='forward' is ACTIVE -- negative test mode. "
                "P&L will be unrealistically high (look-ahead bias). "
                "Set mtf_forward_merge_negative_test=False to suppress."
            )
        return

    src_path = os.path.join(os.path.dirname(__file__), "..")
    src_path = os.path.abspath(src_path)

    all_hits: dict[str, list[tuple[int, str, str]]] = {}
    for folder in _VIOLATION_FOLDERS:
        target_dir = os.path.join(src_path, folder)
        hits = _scan_directory_for_patterns(target_dir, _MERGE_ASOF_DANGER_PATTERNS)
        for relpath, vlist in hits.items():
            key = f"src/{folder}/{relpath}"
            all_hits[key] = vlist

    dangerous = {}
    for filepath, vlist in all_hits.items():
        bad = [(ln, txt, desc) for ln, txt, desc in vlist if "forward" in desc or "nearest" in desc]
        if bad:
            dangerous[filepath] = bad

    if not dangerous:
        return

    lines = ["MERGE_ASOF DIRECTION AUDIT: non-backward merge_asof detected:"]
    for filepath, vlist in sorted(dangerous.items()):
        lines.append(f"\n  {filepath}:")
        for lineno, line_text, desc in vlist:
            lines.append(f"    L{lineno}: {desc}")
            lines.append(f"          {line_text}")
    lines.append(
        "\nFix: use direction='backward' for all merge_asof calls in backtest code. "
        "direction='forward' returns HTF bars at time >= LTF bar (future data). "
        "direction='nearest' is ambiguous at boundaries."
    )
    raise ValueError("\n".join(lines))
