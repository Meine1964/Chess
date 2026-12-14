"""Timestamped obstruction runs with explicit, digest-bound approvals."""

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from shutil import copyfile
from typing import Any

from .board_evaluation import _digest_artifact, _json
from .board_model_library import BoardApproval, create_run_directory, resolve_approval, write_approval, write_record
from .obstruction_ai import load_evaluated_obstruction_model
from .obstruction_evaluation import OBSTRUCTION_CANDIDATES, OBSTRUCTION_RECIPES, load_obstruction_report

ROOT_SETTING = "vision/obstruction_model_library"
FAMILIES = {name.rsplit("-", 1)[0]: label for name, (label, _) in OBSTRUCTION_CANDIDATES.items()}


def library_root(value: str = "") -> Path:
    return Path(value or Path.home() / "ChessExperiments" / "obstruction").resolve()


def family_for(candidate: str) -> str:
    if candidate not in OBSTRUCTION_RECIPES:
        raise ValueError(f"Unknown obstruction recipe: {candidate}.")
    return candidate.rsplit("-", 1)[0].removesuffix("-60e")


@dataclass(frozen=True)
class ObstructionRun:
    directory: Path
    candidate: str

    @classmethod
    def open(cls, directory: Path) -> "ObstructionRun":
        candidate = _json(directory / "run.json").get("candidate")
        if not isinstance(candidate, str) or family_for(candidate) != directory.parent.name:
            raise ValueError(f"Invalid recipe for obstruction run: {directory}")
        return cls(directory, candidate)

    @property
    def artifact(self) -> Path:
        return self.directory / "model" / f"{self.candidate}.onnx"

    @property
    def record(self) -> dict[str, Any]:
        return _json(self.directory / "run.json")

    @property
    def evaluation(self) -> dict[str, Any] | None:
        path = self.directory / "report.json"
        if not path.is_file():
            return None
        rows = load_obstruction_report(path)["results"]
        if len(rows) != 1 or rows[0]["candidate"] != self.candidate:
            raise ValueError(f"Evaluation does not match obstruction run: {self.directory}")
        return rows[0]


def create_run(
    root: Path, candidate: str, *, timestamp: datetime | None = None, **record: Any,
) -> ObstructionRun:
    run = ObstructionRun(create_run_directory(root, family_for(candidate), timestamp), candidate)
    write_record(run.directory / "run.json", {**record, "candidate": candidate})
    return run


def runs(root: Path) -> list[ObstructionRun]:
    directories = [path.parent for family in FAMILIES for path in (root / family).glob("*/run.json")]
    return [ObstructionRun.open(path) for path in sorted(directories, key=lambda path: path.name, reverse=True)]


def approved_model(root: Path, selection: str) -> BoardApproval:
    return resolve_approval(root, selection, FAMILIES, lambda directory: ObstructionRun.open(directory).artifact)


def evaluated_digests(run: ObstructionRun) -> tuple[str, str]:
    row = run.evaluation
    digests = _digest_artifact(run.artifact)
    if row is None or digests is None or digests != (row.get("model_digest"), row.get("metadata_digest")):
        raise ValueError("Evaluate this exact obstruction model and metadata successfully first.")
    return digests


def approve(root: Path, run: ObstructionRun) -> None:
    parent = root / family_for(run.candidate)
    if run.directory.parent != parent:
        raise ValueError("The run is outside this model library.")
    digests = evaluated_digests(run)
    load_evaluated_obstruction_model(run.artifact, digests[0])
    if _digest_artifact(run.artifact) != digests:
        raise ValueError("The obstruction artifact changed during approval.")
    write_approval(run.directory, digests)


def import_legacy(root: Path, source: Path) -> None:
    marker = root / "legacy-import.json"
    if marker.is_file():
        return
    paths = sorted(source.glob("run-*/report.json"))
    if (source / "report.json").is_file():
        paths.insert(0, source / "report.json")
    if not paths:
        raise ValueError(f"No completed obstruction experiments in {source}.")
    imported = {run.record.get("legacy_artifact"): run for run in runs(root)}
    for path in paths:
        report = load_obstruction_report(path)
        for row in report["results"]:
            candidate = row["candidate"]
            original = path.with_name(f"{candidate}.onnx")
            digests = _digest_artifact(original)
            if digests is None or digests[0] != row["model_digest"]:
                raise ValueError(f"Missing or modified legacy obstruction model: {original}")
            if row.get("metadata_digest", digests[1]) != digests[1]:
                raise ValueError(f"Modified legacy obstruction metadata: {original}")
            metadata = _json(original.with_suffix(".json"))
            if row.get("threshold", metadata.get("threshold")) != metadata.get("threshold"):
                raise ValueError(f"Modified legacy obstruction threshold: {original}")
            run = imported.get(str(original)) or create_run(
                root, candidate, timestamp=datetime.fromtimestamp(original.stat().st_mtime, timezone.utc),
                legacy_artifact=str(original),
            )
            if run.record.get("status") == "trained":
                continue
            run.artifact.parent.mkdir(exist_ok=True)
            copyfile(original, run.artifact)
            copyfile(original.with_suffix(".json"), run.artifact.with_suffix(".json"))
            if _digest_artifact(run.artifact) != digests:
                raise ValueError(f"The legacy obstruction artifact changed during import: {original}")
            write_record(run.directory / "report.json", {
                **report, "results": [{**row, "metadata_digest": digests[1]}],
            })
            write_record(run.directory / "run.json", {
                **run.record, "status": "trained", "completed_epochs": row.get("completed_epochs", report["epochs"]),
                "selected_epoch": row.get("selected_epoch"),
                "validation_loss": row.get("validation_metrics", {}).get("loss"),
                "training_seconds": row.get("training_seconds"),
            })
    write_record(marker, {"source": str(source)})
