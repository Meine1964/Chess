"""Build a partial Phase 2 benchmark from the frozen pilot validation split."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from uuid import uuid4

import cv2

from scripts.experiment_board_architectures import PILOT_REPORT, _pilot_split, _read_object
from scripts.experiment_board_augmentation import ROOT, STRESS, jitter
from src.chess_camera.whole_board_data import StoredCapture, WholeBoardDataset


def prepare(workspace: Path) -> Path:
    workspace = workspace.resolve()
    if workspace.is_relative_to(ROOT):
        raise ValueError("Use an experiment workspace outside the checkout.")
    pilot = _read_object(workspace / PILOT_REPORT).get("manifest")
    if not isinstance(pilot, dict):
        raise ValueError("Pilot report does not contain a manifest.")
    dataset = WholeBoardDataset(workspace / "dataset")
    _, validation, _ = _pilot_split(dataset, pilot)
    return prepare_validation_benchmark(
        workspace, dataset, validation, version="pilot-development-canonical-v1",
        seed=pilot["seed"], colour_confidence=pilot["colour_confidence"],
    )


def prepare_validation_benchmark(
    workspace: Path, dataset: WholeBoardDataset, validation: Sequence[StoredCapture],
    *, version: str, seed: int, colour_confidence: float,
) -> Path:
    benchmark = workspace / "benchmark.json"
    if benchmark.exists():
        raise FileExistsError(f"Benchmark already exists: {benchmark}")
    stress_directory = workspace / "pilot-benchmark-stress"
    stress_directory.mkdir(exist_ok=True)
    cases = []
    for capture in validation:
        case = {
            "id": capture.capture_id,
            "session": capture.session_id,
            "split": "dev",
            "condition": "clean",
            "image": str(Path("dataset") / capture.image_path),
            "fen": capture.fen_piece_placement,
            "review_mask": list(capture.training_mask),
        }
        cases.append(case)
        original = dataset.image(capture)
        for index, transform in enumerate(STRESS):
            case_id = f"{capture.capture_id}-stress-{index + 1}"
            path = stress_directory / f"{case_id}.png"
            encoded, payload = cv2.imencode(".png", jitter(original, transform))
            if not encoded:
                raise ValueError(f"Could not encode benchmark image {case_id}.")
            path.write_bytes(payload.tobytes())
            cases.append({
                **case, "id": case_id, "condition": "stress",
                "image": str(path.relative_to(workspace)), "source_id": capture.capture_id,
            })
    temporary = workspace / f"benchmark-{uuid4().hex}.tmp"
    try:
        temporary.write_text(json.dumps({
            "version": version,
            "seed": seed,
            "rules": {"colour_confidence_threshold": colour_confidence},
            "cases": cases,
        }, indent=2), encoding="utf-8")
        temporary.rename(benchmark)
    finally:
        temporary.unlink(missing_ok=True)
    return benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args()
    try:
        path = prepare(args.workspace)
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"Could not prepare pilot benchmark: {error}\n")
    print(f"Partial development benchmark: {path}")


if __name__ == "__main__":
    main()
