"""Lightweight report reader shared by the obstruction trainer and UI."""

import json
import re
from pathlib import Path
from typing import Any

OBSTRUCTION_CANDIDATES = {
    f"{design}-{jitter}": (label, jitter)
    for design, label in (
        ("current", "Current CNN"), ("multiscale", "Multi-scale CNN"),
        ("mobilenet-v3-small", "MobileNetV3-Small"),
    )
    for jitter in ("none", "mild")
}
EXTENDED_MAX_EPOCHS = 60
EXTENDED_CANDIDATES = {
    f"{candidate.removesuffix(f'-{jitter}')}-60e-{jitter}": (f"{label} (up to {EXTENDED_MAX_EPOCHS} epochs)", jitter)
    for candidate, (label, jitter) in OBSTRUCTION_CANDIDATES.items()
}
OBSTRUCTION_RECIPES = OBSTRUCTION_CANDIDATES | EXTENDED_CANDIDATES


def load_obstruction_report(path: Path) -> dict[str, Any]:
    report = json.loads(path.read_bytes())
    if not isinstance(report, dict) or report.get("schema_version") != 1:
        raise ValueError(f"{path}: unsupported obstruction report.")
    rows = report.get("results")
    if not isinstance(report.get("split"), dict) or not isinstance(rows, list) or not rows:
        raise ValueError(f"{path}: missing split or candidate results.")
    if (
        any(type(report.get(key)) is not int or report[key] < 1 for key in ("epochs", "batch_size"))
        or type(report.get("seed")) is not int or report["seed"] < 0
        or report.get("device") not in ("directml", "cpu")
    ):
        raise ValueError(f"{path}: invalid experiment settings.")
    for row in rows:
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("candidate"), str) or row["candidate"] not in OBSTRUCTION_RECIPES
            or not isinstance(row.get("model_digest"), str)
            or re.fullmatch(r"[a-f0-9]{64}", row["model_digest"]) is None
            or any(type(row.get(key)) is not int or row[key] < 0 for key in (
                "false_clears", "obstructed_images", "false_blocks", "clear_images",
                "unknown_clear", "unknown_obstructed",
            ))
            or any(type(row.get(key)) not in (int, float) or not 0 <= row[key] < float("inf") for key in (
                "median_ms", "p95_ms",
            ))
        ):
            raise ValueError(f"{path}: invalid candidate result.")
    return report


def obstruction_report_identity(report: dict[str, Any]) -> tuple[object, ...]:
    return tuple(report.get(key) for key in ("seed", "epochs", "batch_size", "device", "split"))


def load_obstruction_workspace(
    workspace: Path,
) -> tuple[tuple[Path, dict[str, Any]] | None, dict[str, tuple[Path, dict[str, Any]]]]:
    root_report = workspace / "report.json"
    paths = sorted(workspace.glob("run-*/report.json"))
    if root_report.is_file():
        paths.insert(0, root_report)
    elif any(workspace.glob("*.onnx")):
        raise ValueError("This batch workspace has not published a completed report yet.")
    reference = None
    rows = {}
    for path in paths:
        report = load_obstruction_report(path)
        if reference is None:
            reference = path, report
        elif obstruction_report_identity(report) != obstruction_report_identity(reference[1]):
            raise ValueError(f"{path}: dataset split or training settings differ.")
        for row in report["results"]:
            rows[row["candidate"]] = path, row
    return reference, rows
