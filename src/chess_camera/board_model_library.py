"""Persistent Board Recognition runs and explicit gameplay approvals."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from shutil import copyfile
from typing import Any
from uuid import uuid4

from .board_evaluation import CANDIDATES, _artifact, _digest_artifact, _json, load_results
from .board_recognition import load_playable_model

ROOT_SETTING = "vision/board_model_library"
FAMILIES = {
    "current-512": "Legacy CNN (512 x 512)",
    "residual": "Higher-resolution residual CNN",
    "multiscale": "Multi-scale CNN",
    "mobilenet-v3-small": "MobileNetV3-Small",
    "current-384": "Legacy CNN (384 x 384)",
}


def library_root(value: str = "") -> Path:
    return Path(value or Path.home() / "ChessExperiments" / "board-recognition").resolve()


def family_for(candidate: str) -> str:
    if candidate not in CANDIDATES:
        raise ValueError(f"Unknown Board Recognition recipe: {candidate}.")
    return candidate.rsplit("-", 1)[0].removesuffix("-60e")


def write_record(path: Path, data: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}-{uuid4().hex}")
    try:
        temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class BoardRun:
    directory: Path
    candidate: str

    @classmethod
    def open(cls, directory: Path) -> BoardRun:
        candidate = _json(directory / "run.json").get("candidate")
        if not isinstance(candidate, str) or family_for(candidate) != directory.parent.name:
            raise ValueError(f"Invalid recipe for Board Recognition run: {directory}")
        return cls(directory, candidate)

    @property
    def artifact(self) -> Path:
        return _artifact(self.directory, self.candidate)

    @property
    def record(self) -> dict[str, Any]:
        return _json(self.directory / "run.json")

    @property
    def evaluation(self) -> dict[str, Any] | None:
        return load_results(self.directory)["rows"].get(self.candidate)


def create_run_directory(root: Path, family: str, timestamp: datetime | None = None) -> Path:
    run_date = (timestamp or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    directory = root / family / f"{run_date}-{uuid4().hex[:8]}"
    directory.mkdir(parents=True)
    return directory


def create_run(root: Path, candidate: str, *, timestamp: datetime | None = None, **record: Any) -> BoardRun:
    run = BoardRun(create_run_directory(root, family_for(candidate), timestamp), candidate)
    write_record(run.directory / "run.json", {**record, "candidate": candidate})
    return run


def runs(root: Path) -> list[BoardRun]:
    directories = [path.parent for family in FAMILIES for path in (root / family).glob("*/run.json")]
    return [BoardRun.open(path) for path in sorted(directories, key=lambda path: path.name, reverse=True)]


@dataclass(frozen=True)
class BoardApproval:
    artifact: Path
    digest: str


def approval_key(run_directory: Path) -> str:
    return f"{run_directory.parent.name}/{run_directory.name}"


def run_approval(directory: Path, artifact: Path) -> BoardApproval | None:
    marker = directory / "approved.json"
    if marker.is_file():
        approval = _json(marker)
        if approval.get("run") != directory.name:
            raise ValueError(f"Approval does not match run: {directory}")
    else:
        legacy = directory.parent / "approved.json"
        if not legacy.is_file():
            return None
        approval = _json(legacy)
        if approval.get("run") != directory.name:
            return None
    digests = _digest_artifact(artifact)
    if digests is None or digests != (approval.get("artifact_digest"), approval.get("metadata_digest")):
        raise ValueError(f"Approved model is missing or changed: {artifact}")
    return BoardApproval(artifact, digests[0])


def resolve_approval(
    root: Path, selection: str, families: dict[str, str], artifact_for_run: Callable[[Path], Path],
) -> BoardApproval:
    family, separator, run_id = selection.partition("/")
    if family not in families:
        raise ValueError(f"Unknown model type: {family}.")
    if not separator:
        run_id = _json(root / family / "approved.json").get("run")
    if not isinstance(run_id, str) or not run_id or Path(run_id).name != run_id or run_id in (".", ".."):
        raise ValueError(f"Invalid approved run ID for {family}.")
    directory = root / family / run_id
    approval = run_approval(directory, artifact_for_run(directory))
    if approval is None:
        raise ValueError(f"Model run is not approved: {selection}")
    return approval


def approved_model(root: Path, selection: str) -> BoardApproval:
    return resolve_approval(root, selection, FAMILIES, lambda directory: BoardRun.open(directory).artifact)


def write_approval(run_directory: Path, digests: tuple[str, str]) -> None:
    write_record(run_directory / "approved.json", {
        "run": run_directory.name,
        "artifact_digest": digests[0],
        "metadata_digest": digests[1],
        "approved_at": datetime.now(timezone.utc).isoformat(),
    })


def evaluated_digests(run: BoardRun) -> tuple[str, str]:
    row = run.evaluation
    digests = _digest_artifact(run.artifact)
    if row is None or digests is None or digests != (row.get("artifact_digest"), row.get("metadata_digest")):
        raise ValueError("Evaluate this exact model and metadata successfully first.")
    return digests


def approve(root: Path, run: BoardRun) -> None:
    family = family_for(run.candidate)
    if run.directory.parent != root / family:
        raise ValueError("The run is outside this model library.")
    digests = evaluated_digests(run)
    load_playable_model(run.artifact, digests[0])
    if _digest_artifact(run.artifact) != digests:
        raise ValueError("The Board Recognition artifact changed during approval.")
    write_approval(run.directory, digests)


def import_legacy(root: Path, source: Path) -> None:
    marker = root / "legacy-import.json"
    if marker.is_file():
        return
    if not (source / "artifacts").is_dir():
        raise ValueError(f"No prepared Board Recognition artifacts in {source}.")
    root.mkdir(parents=True, exist_ok=True)
    results = load_results(source)
    training_file = source / "phase2-training-report.json"
    training = _json(training_file).get("arms", {}) if training_file.is_file() else {}
    benchmark_file = source / "benchmark.json"
    benchmark = _json(benchmark_file) if benchmark_file.is_file() else None
    imported = {run.record.get("legacy_artifact"): run for run in runs(root)}
    for candidate in CANDIDATES:
        original = _artifact(source, candidate)
        if _digest_artifact(original) is None:
            continue
        key = str(original)
        run = imported.get(key) or create_run(
            root, candidate, timestamp=datetime.fromtimestamp(original.stat().st_mtime, timezone.utc),
            legacy_artifact=key,
        )
        if run.record.get("status") == "trained":
            continue
        run.artifact.parent.mkdir(exist_ok=True)
        copyfile(original, run.artifact)
        copyfile(original.with_suffix(".json"), run.artifact.with_suffix(".json"))
        if benchmark is not None:
            for case in benchmark["cases"]:
                image = (source / case["image"]).resolve()
                if not image.is_relative_to(source):
                    raise ValueError(f"Benchmark image is outside its experiment: {image}")
                target = run.directory / image.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                copyfile(image, target)
            copyfile(benchmark_file, run.directory / benchmark_file.name)
        if candidate in results["rows"]:
            write_record(run.directory / "results.json", {
                "schema_version": results["schema_version"],
                "rows": {candidate: results["rows"][candidate]}, "repeat_rows": {},
            })
        stats = training.get(candidate, {})
        write_record(run.directory / "run.json", {
            **run.record, "status": "trained",
            "training_seconds": stats.get("training_and_validation_seconds"),
            "completed_epochs": len(stats["learning_curve"]) if stats.get("learning_curve") else None,
            "selected_epoch": _json(run.artifact.with_suffix(".json")).get("epochs"),
        })
    write_record(marker, {"source": str(source)})
