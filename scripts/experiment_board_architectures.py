"""Train and export Phase 2 Board Recognition candidates in an isolated workspace."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from shutil import copyfile
from time import perf_counter
from typing import Any, TypedDict

import numpy as np
import torch

from scripts.board_architecture_models import (
    COLOUR_CONFIDENCE,
    COLOUR_WEIGHT,
    DESIGNS,
    MOBILE_WEIGHTS,
    OCCUPANCY_THRESHOLD,
    OCCUPANCY_UNCERTAINTY,
    RGB_MEAN,
    RGB_STD,
    Design,
    build_model,
    export_artifact,
    input_size,
)
from scripts.directml_training import DirectmlAdam
from scripts.experiment_board_augmentation import (
    ROOT,
    STRESS,
    Rows,
    _directml_gpu,
    _save_checkpoint,
    jitter,
    metrics,
    snapshot,
    split,
)
from scripts.train_board_recognition import board_loss, board_targets
from src.chess_camera.board_evaluation import EXTENDED_CANDIDATES, EXTENDED_MAX_EPOCHS
from src.chess_camera.board_recognition import prepare_board_input
from src.chess_camera.whole_board_data import StoredCapture, WholeBoardDataset

PILOT_SEED = 17
FIXED_EPOCH = 20
EXTENDED_PATIENCE = 6
LEARNING_RATE = 0.001
JITTER = {"probability": 0.5, "max_translation_squares": 0.05, "max_rotation_degrees": 0.5}
PILOT_ARMS = {"none": "A-control", "mild": "B-jitter"}
MANIFEST = "phase2-manifest.json"
REPORT = "phase2-training-report.json"
PILOT_REPORT = "pilot-report.json"

Score = dict[str, int | float | None]


class Validation(TypedDict):
    original_captures: int
    overall: Score
    sessions: dict[str, Score]


def _write_json(path: Path, report: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def _digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _read_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot read experiment data from {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return value


def _pilot(workspace: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    report_path = workspace / "report.json"
    report = _read_object(report_path)
    manifest = report.get("manifest")
    if not isinstance(manifest, dict):
        raise ValueError(f"Missing pilot manifest in {report_path}.")
    expected = {
        "checkpoint_version": 1, "seed": PILOT_SEED, "augmentation_seed": PILOT_SEED + 1,
        "epochs": FIXED_EPOCH, "learning_rate": LEARNING_RATE,
        "jitter": JITTER, "stress_transforms": [list(transform) for transform in STRESS],
        "occupancy_cutoffs": [0.45, 0.55], "colour_confidence": COLOUR_CONFIDENCE,
    }
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError(f"{report_path} does not describe the frozen seed-17, 20-epoch pilot protocol.")
    if type(manifest.get("batch_size")) is not int or manifest["batch_size"] < 1:
        raise ValueError(f"Missing valid pilot batch size in {report_path}.")
    results = report.get("results")
    checkpoints = {}
    for name in PILOT_ARMS.values():
        result = results.get(name) if isinstance(results, dict) else None
        if not isinstance(result, dict) or not all(
            isinstance(result.get(protocol), dict)
            and isinstance(result[protocol].get("overall"), dict)
            for protocol in ("clean", "stress")
        ):
            raise ValueError(f"Missing clean/stress results for pilot {name} in {report_path}.")
        checkpoint = workspace / f"{name}.pt"
        if not checkpoint.is_file():
            raise ValueError(f"Required pilot checkpoint is unavailable: {checkpoint}")
        checkpoints[name] = _digest(checkpoint)
    return report, {
        "workspace": str(workspace), "report_sha256": _digest(report_path),
        "checkpoint_sha256": checkpoints, "measurement_protocol": "pilot PyTorch validation",
    }


def _pilot_split(
    dataset: WholeBoardDataset, manifest: dict[str, Any],
) -> tuple[list[StoredCapture], list[StoredCapture], str]:
    partitions = manifest.get("partitions")
    held = partitions.get("validation_sessions") if isinstance(partitions, dict) else None
    if not isinstance(held, list) or len(held) < 2 or dataset.identity != manifest.get("dataset"):
        raise ValueError("Pilot split is missing or its dataset identity does not match the snapshot.")
    training, validation, actual = split(dataset, len(held))
    if actual != partitions:
        raise ValueError("Snapshot session partitions do not match the pilot split.")
    fingerprint = []
    for name, captures in (("training", training), ("validation", validation)):
        describe = manifest.get(name)
        if not isinstance(describe, dict) or describe.get("captures") != [row.capture_id for row in captures]:
            raise ValueError(f"Snapshot capture IDs/order do not match the pilot's {name} split.")
        if (
            describe.get("trusted_squares") != sum(sum(row.training_mask) for row in captures)
            or describe.get("fully_trusted_boards") != sum(all(row.training_mask) for row in captures)
        ):
            raise ValueError(f"Snapshot trusted label counts do not match the pilot's {name} split.")
        fingerprint.append([
            (row.capture_id, row.session_id, row.image_sha256, row.fen_piece_placement, row.training_mask)
            for row in captures
        ])
    return training, validation, hashlib.sha256(json.dumps(fingerprint).encode("utf-8")).hexdigest()


def _rank(result: Score) -> tuple[int, int, int]:
    def count(key: str) -> int:
        value = result[key]
        if not isinstance(value, int):
            raise ValueError(f"Missing checkpoint ranking count: {key}")
        return value

    return (
        count("exact_boards"),
        -count("false_empty") - count("false_occupied"),
        count("colour_correct_full_coverage") - count("colour_eligible"),
    )


@dataclass
class CheckpointSelection:
    max_epochs: int
    patience: int
    best_epoch: int = 0
    best_rank: tuple[int, int, int] | tuple[int, int, int, float] | None = None
    patience_starts_at: int = 0

    def update(self, epoch: int, rank: tuple[int, int, int] | tuple[int, int, int, float]) -> tuple[bool, str | None]:
        improved = self.best_rank is None or rank > self.best_rank
        if improved:
            self.best_rank, self.best_epoch = rank, epoch
        if epoch == self.max_epochs:
            return improved, "max_epochs"
        if epoch >= FIXED_EPOCH and epoch - max(self.best_epoch, self.patience_starts_at) >= self.patience:
            return improved, "early_stopping"
        return improved, None


def _state_digest(model: torch.nn.Module) -> str:
    fingerprint = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        fingerprint.update(name.encode("utf-8"))
        fingerprint.update(tensor.detach().cpu().numpy().tobytes())
    return fingerprint.hexdigest()


def _validate(
    model: torch.nn.Module, dataset: WholeBoardDataset, captures: Sequence[StoredCapture],
    device: torch.device, size: int, batch_size: int,
) -> Validation:
    by_session: dict[str, list[Rows]] = {}
    with torch.no_grad():
        for start in range(0, len(captures), batch_size):
            batch = captures[start:start + batch_size]
            images = np.stack([prepare_board_input(dataset.image(row), size=size) for row in batch])
            occupancy, colour = (head.cpu().numpy() for head in model(torch.from_numpy(images).to(device)))
            for capture, a, b in zip(batch, occupancy, colour, strict=True):
                occupied, white, mask = board_targets(capture)
                by_session.setdefault(capture.session_id, []).append(
                    (a.ravel(), b.ravel(), np.stack((occupied.ravel(), white.ravel())), mask.ravel()),
                )
    return {
        "original_captures": len(captures),
        "overall": metrics([row for rows in by_session.values() for row in rows]),
        "sessions": {key: metrics(rows) for key, rows in by_session.items()},
    }


def _validation_progress(score: Score) -> str:
    occupancy_loss = score["occupancy_loss"]
    colour_loss = score["colour_loss"]
    occupancy_text = f"{occupancy_loss:.5f}" if occupancy_loss is not None else "n/a"
    colour_text = f"{colour_loss:.5f}" if colour_loss is not None else "n/a"
    return (
        f"Validation loss: occupancy {occupancy_text}, colour {colour_text} | "
        f"Exact boards: {score['exact_boards']}/{score['full_boards']} | "
        f"Squares: {score['false_empty']} missed, {score['false_occupied']} false occupied, "
        f"{score['uncertain']} uncertain | "
        f"Colour correct: {score['colour_correct_full_coverage']}/{score['colour_eligible']} occupied squares"
    )


def _train(
    dataset: WholeBoardDataset, training: Sequence[StoredCapture], validation: Sequence[StoredCapture],
    device: torch.device, design: Design, arm: str, seed: int, batch_size: int,
    max_epochs: int, patience: int, checkpoint_dir: Path,
    *, extended: bool = False,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    torch.manual_seed(seed)
    model = build_model(design)
    initialization = _state_digest(model)
    model = model.to(device)
    optimizer = DirectmlAdam(list(model.parameters()), learning_rate=LEARNING_RATE)
    order = np.random.default_rng(seed)
    transforms = np.random.default_rng(seed + 1)
    targets = [board_targets(capture) for capture in training]
    size = input_size(design)
    selection = CheckpointSelection(max_epochs, patience, patience_starts_at=FIXED_EPOCH if extended else 0)
    curve = []
    name = f"{design}-60e-{arm}" if extended else f"{design}-{arm}"
    selected_path = checkpoint_dir / f"{name}.best.pt"
    fixed_path = checkpoint_dir / f"{name}.epoch-{FIXED_EPOCH}.pt"
    started = perf_counter()
    for epoch in range(1, max_epochs + 1):
        epoch_started = perf_counter()
        model.train()
        indices = order.permutation(len(training))
        losses = []
        for start in range(0, len(indices), batch_size):
            samples = []
            for index in indices[start:start + batch_size]:
                image = dataset.image(training[index])
                if arm == "mild" and transforms.random() < JITTER["probability"]:
                    limit = JITTER["max_translation_squares"]
                    dx, dy = transforms.uniform(-limit, limit, 2)
                    angle = JITTER["max_rotation_degrees"]
                    image = jitter(image, (float(dx), float(dy), float(transforms.uniform(-angle, angle))))
                samples.append((prepare_board_input(image, size=size), *targets[index]))
            inputs, occupied, white, mask = (
                torch.from_numpy(np.stack(column)).to(device) for column in zip(*samples, strict=True)
            )
            optimizer.zero_grad()
            a, b = model(inputs)
            loss = board_loss(a, b, occupied, white, mask, colour_weight=COLOUR_WEIGHT)
            value = float(loss.detach().cpu().item())
            if not np.isfinite(value):
                raise ValueError(f"{name}: non-finite training loss at epoch {epoch}, update {optimizer.step_count + 1}.")
            loss.backward()
            optimizer.step()
            losses.append(value)
        clean = _validate(model.eval(), dataset, validation, device, size, batch_size)
        improved, stop_reason = selection.update(epoch, _rank(clean["overall"]))
        training_loss = sum(losses) / len(losses)
        row = {
            "epoch": epoch, "optimizer_updates": optimizer.step_count,
            "training_loss_mean_per_update": training_loss, "clean": clean,
        }
        curve.append(row)
        if improved or epoch == FIXED_EPOCH:
            state = {"model": {key: value.cpu() for key, value in model.state_dict().items()}, **row}
            if improved:
                _save_checkpoint(selected_path, state)
            if epoch == FIXED_EPOCH:
                _save_checkpoint(fixed_path, state)
        checkpoint_status = "new best" if improved else f"best epoch {selection.best_epoch}"
        print(
            f"{name}: epoch {epoch}/{max_epochs} ({perf_counter() - epoch_started:.1f} s), "
            f"{optimizer.step_count} updates | Mean training loss: {training_loss:.5f} | {checkpoint_status}\n"
            f"  {_validation_progress(clean['overall'])}",
            flush=True,
        )
        if stop_reason is not None:
            reason = (
                f"no validation improvement for {patience} epochs"
                if stop_reason == "early_stopping" else "epoch limit reached"
            )
            print(f"{name}: training stopped ({reason}); selected epoch {selection.best_epoch}.", flush=True)
            break
    training_seconds = perf_counter() - started
    model = model.cpu()
    model.load_state_dict(torch.load(selected_path, map_location="cpu", weights_only=True)["model"])

    def checkpoint(path: Path, epoch: int) -> dict[str, Any]:
        return {
            **curve[epoch - 1],
            "checkpoint": str(path.relative_to(checkpoint_dir.parent)),
            "checkpoint_sha256": _digest(path),
        }

    return model, {
        "initialization_sha256": initialization,
        "learning_curve": curve, "stop_reason": stop_reason,
        "training_and_validation_seconds": training_seconds,
        "fixed_budget": checkpoint(fixed_path, FIXED_EPOCH),
        "selected": checkpoint(selected_path, selection.best_epoch),
    }


def run(
    workspace: Path, *, pilot_workspace: Path | None = None, initial_workspace: Path | None = None,
    seed: int = PILOT_SEED, designs: Sequence[Design] = (),
    max_epochs: int | None = None, patience: int | None = None,
    candidate: str | None = None,
) -> Path:
    workspace = workspace.resolve()
    if seed == PILOT_SEED:
        if pilot_workspace is None or initial_workspace is not None or designs:
            raise ValueError("Seed 17 requires --pilot-workspace and runs every design.")
        source = pilot_workspace.resolve()
    else:
        if candidate is not None:
            raise ValueError("Single-variant preparation is only supported for the initial seed.")
        if initial_workspace is None or pilot_workspace is not None or not designs:
            raise ValueError("Repeat seeds require --initial-workspace and shortlisted --design values.")
        source = initial_workspace.resolve()
    if (
        workspace.is_relative_to(ROOT) or ROOT.is_relative_to(workspace)
        or workspace.is_relative_to(source) or source.is_relative_to(workspace)
    ):
        raise ValueError("Use an independent output workspace outside the checkout and the source workspace.")
    if not 0 <= seed < 2**64 - 1:
        raise ValueError("Use a nonnegative 64-bit seed with room for seed + 1.")
    requested = set(designs) | {"current-512"}
    if requested - set(DESIGNS):
        raise ValueError("Unknown Board Recognition design.")
    selected = DESIGNS if seed == PILOT_SEED else tuple(design for design in DESIGNS if design in requested)
    expected = {f"{design}-{arm}" for design in selected for arm in PILOT_ARMS}
    allowed = expected | set(EXTENDED_CANDIDATES) if seed == PILOT_SEED else expected
    extended = candidate in EXTENDED_CANDIDATES
    if candidate is not None and candidate not in allowed:
        raise ValueError(f"Unknown Board Recognition variant: {candidate}.")
    reference = None
    if seed == PILOT_SEED:
        pilot_report, provenance = _pilot(source)
        pilot_report_path = source / "report.json"
    else:
        initial = _read_object(source / REPORT)
        if initial.get("status") != "complete" or initial.get("config", {}).get("seed") != PILOT_SEED:
            raise ValueError("Repeat seeds require a completed seed-17 Phase 2 workspace.")
        reference = _read_object(source / MANIFEST)
        provenance = reference["pilot"]
        pilot_report_path = source / PILOT_REPORT
        if _digest(pilot_report_path) != provenance["report_sha256"]:
            raise ValueError("The initial workspace pilot report no longer matches its recorded digest.")
        pilot_report = _read_object(pilot_report_path)
    if max_epochs is None:
        max_epochs = reference["max_epochs"] if reference else 40
    if patience is None:
        patience = reference["patience"] if reference else 6
    if max_epochs <= FIXED_EPOCH or patience < 1:
        raise ValueError("Use max epochs above 20 and positive validation patience.")
    if reference is not None and (max_epochs != reference["max_epochs"] or patience != reference["patience"]):
        raise ValueError("Repeat seeds must use the initial workspace's epoch cap and patience.")
    pilot_manifest = pilot_report["manifest"]
    batch_size = pilot_manifest["batch_size"]
    manifest_path = workspace / MANIFEST
    setup_path = workspace / ".phase2-setup.json"

    def verify_snapshot(
        dataset: WholeBoardDataset,
    ) -> tuple[list[StoredCapture], list[StoredCapture], dict[str, Any]]:
        if _digest(workspace / PILOT_REPORT) != provenance["report_sha256"]:
            raise ValueError("The copied pilot report does not match its recorded digest.")
        training, validation, split_digest = _pilot_split(dataset, pilot_manifest)
        updates = (len(training) + batch_size - 1) // batch_size
        if pilot_manifest.get("updates_per_run") != FIXED_EPOCH * updates:
            raise ValueError("Pilot optimizer-update budget does not match the frozen training split.")
        manifest = {
            "schema_version": 1, "pilot": provenance,
            "dataset_id": dataset.identity, "split_sha256": split_digest,
            "split_seed": PILOT_SEED, "training_capture_ids": [row.capture_id for row in training],
            "validation_capture_ids": [row.capture_id for row in validation],
            "partitions": pilot_manifest["partitions"],
            "batch_size": batch_size, "fixed_epoch": FIXED_EPOCH, "max_epochs": max_epochs,
            "patience": patience, "updates_per_epoch": updates,
            "optimizer": "DirectmlAdam", "learning_rate": LEARNING_RATE, "colour_weight": COLOUR_WEIGHT,
            "jitter": JITTER, "occupancy_threshold": OCCUPANCY_THRESHOLD,
            "occupancy_uncertainty": OCCUPANCY_UNCERTAINTY, "colour_confidence": COLOUR_CONFIDENCE,
            "checkpoint_ranking": ["exact_boards", "combined_false_empty_and_occupied", "colour_mistakes_at_full_coverage"],
        }
        if reference is not None and manifest != reference:
            raise ValueError("Repeat seeds must use the initial workspace's frozen split and training settings.")
        return training, validation, manifest

    if manifest_path.exists():
        dataset = WholeBoardDataset(workspace / "dataset")
        training, validation, manifest = verify_snapshot(dataset)
        if _read_object(manifest_path) != manifest:
            raise ValueError("Phase 2 requires the original pilot, frozen split, and training settings.")
    else:
        setup = {
            "source": str(source), "pilot": provenance, "seed": seed,
            "max_epochs": max_epochs, "patience": patience,
        }
        resuming_setup = setup_path.is_file()
        if resuming_setup:
            if _read_object(setup_path) != setup:
                raise ValueError("Incomplete Phase 2 setup requires the original source and settings.")
        else:
            workspace.mkdir(parents=True, exist_ok=True)
            if any(workspace.iterdir()):
                raise FileExistsError(f"Phase 2 workspace is not empty and has no training manifest: {workspace}")
            _write_json(setup_path, setup)
        print(f"Preparing the frozen dataset in {workspace}", flush=True)
        dataset = snapshot(source / "dataset", workspace / "dataset", resume=resuming_setup)
        copyfile(pilot_report_path, workspace / PILOT_REPORT)
        training, validation, manifest = verify_snapshot(dataset)
        _write_json(manifest_path, manifest)
        setup_path.unlink()
    updates_per_epoch = manifest["updates_per_epoch"]
    capture_ids = manifest["validation_capture_ids"]
    report_path = workspace / REPORT
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    device, adapter = _directml_gpu()
    artifacts = workspace / "artifacts"
    checkpoint_dir = workspace / "checkpoints"
    artifacts.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "seed": seed, "augmentation_seed": seed + 1, "designs": list(selected),
        "device": str(device), "adapter": adapter, "revision": revision,
        "torch_version": str(torch.__version__),
    }
    report = _read_object(report_path) if report_path.exists() else {"config": config, "arms": {}}
    original_config = report.get("config")
    if not isinstance(original_config, dict) or (original_config | {"revision": revision}) != config:
        raise ValueError("Continuing Phase 2 requires its original seed, designs, device, and PyTorch version.")
    arms = report["arms"]
    if not arms.keys() <= allowed or (report.get("status") == "complete" and not expected <= arms.keys()):
        raise ValueError("The existing training report does not match its configured arms.")
    for name, result in arms.items():
        path = artifacts / f"{name}.onnx"
        if _digest(path) != result["onnx_sha256"] or _digest(path.with_suffix(".json")) != result["metadata_sha256"]:
            raise ValueError(f"Completed artifact {path} no longer matches its recorded digest.")
    if (candidate is None and report.get("status") == "complete") or candidate in arms:
        return report_path
    if report.get("status") != "complete" or "failure" in report:
        report["status"] = "complete" if expected <= arms.keys() else "in_progress"
        report.pop("failure", None)
        _write_json(report_path, report)
    for design in selected:
        for arm, pilot_name in PILOT_ARMS.items():
            prefix = f"{design}-60e" if extended else design
            name = f"{prefix}-{arm}"
            if name in arms or (candidate is not None and candidate != name):
                continue
            try:
                if design == "current-512" and seed == PILOT_SEED and not extended:
                    print(f"{name}: exporting the saved pilot checkpoint", flush=True)
                    saved_path = source / f"{pilot_name}.pt"
                    saved = pilot_report["results"][pilot_name]
                    model = build_model(design)
                    model.load_state_dict(torch.load(saved_path, map_location="cpu", weights_only=True))
                    comparison = {
                        "epoch": FIXED_EPOCH, "optimizer_updates": FIXED_EPOCH * updates_per_epoch,
                        "clean": saved["clean"], "stress": saved["stress"],
                        "checkpoint": str(saved_path), "checkpoint_sha256": provenance["checkpoint_sha256"][pilot_name],
                    }
                    result = {
                        "source": "pilot PyTorch validation", "stop_reason": "reused_pilot",
                        "learning_curve": None, "fixed_budget": comparison, "selected": comparison,
                    }
                    training_adapter = pilot_manifest.get("adapter") or pilot_manifest["device"]
                else:
                    print(f"{name}: training on {adapter}", flush=True)
                    model, result = _train(
                        dataset, training, validation, device, design, arm, seed, batch_size,
                        EXTENDED_MAX_EPOCHS if extended else max_epochs,
                        EXTENDED_PATIENCE if extended else patience,
                        checkpoint_dir, extended=extended,
                    )
                    if extended:
                        result["training_budget"] = {
                            "max_epochs": EXTENDED_MAX_EPOCHS,
                            "patience": EXTENDED_PATIENCE,
                            "patience_starts_at": FIXED_EPOCH,
                        }
                    result["source"] = "Phase 2 PyTorch development validation"
                    training_adapter = adapter
                    other = arms.get(f"{prefix}-{'mild' if arm == 'none' else 'none'}")
                    if other and result["initialization_sha256"] != other["initialization_sha256"]:
                        raise ValueError(f"{design} arms did not start from identical weights.")
                path = artifacts / f"{name}.onnx"
                metadata = export_artifact(
                    model, design, path, seed=seed, epoch=result["selected"]["epoch"],
                    training_count=len(training), validation_ids=capture_ids,
                    validation_metrics=result["selected"]["clean"]["overall"], device_name=training_adapter,
                )
                arms[name] = {
                    **result, "design": design, "arm": arm,
                    "preparation_revision": revision,
                    "training_revision": (
                        pilot_manifest.get("revision") if result["stop_reason"] == "reused_pilot" else revision
                    ),
                    "artifact": str(path.relative_to(workspace)), "onnx_sha256": metadata["onnx_sha256"],
                    "metadata_sha256": _digest(path.with_suffix(".json")),
                    "input_size": input_size(design), "input_preprocessing": "canonical crop, resized RGB CHW [0, 1]",
                    "initialization": (
                        "reused pilot checkpoint" if result["stop_reason"] == "reused_pilot"
                        else MOBILE_WEIGHTS if design == "mobilenet-v3-small" else "seeded random"
                    ),
                    "embedded_normalization": (
                        {"mean": RGB_MEAN, "std": RGB_STD} if design == "mobilenet-v3-small" else None
                    ),
                }
            except Exception as error:
                report.update(
                    status="complete" if expected <= arms.keys() else "failed",
                    failure={"arm": name, "error": str(error)},
                )
                _write_json(report_path, report)
                raise
            report["status"] = "complete" if expected <= arms.keys() else "partial"
            _write_json(report_path, report)
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pilot-workspace", type=Path, help="Completed Phase 1 workspace for seed 17.")
    source.add_argument("--initial-workspace", type=Path, help="Completed Phase 2 seed-17 workspace for a repeat.")
    parser.add_argument("--workspace", required=True, type=Path, help="Separate Phase 2 output workspace.")
    parser.add_argument("--seed", type=int, default=PILOT_SEED, help="New initialization/order seed for a repeat.")
    parser.add_argument(
        "--design", action="append", choices=DESIGNS, default=[],
        help="Shortlisted design for a repeat seed; can be repeated. The current-512 pair is included.",
    )
    parser.add_argument("--max-epochs", type=int, help="Shared epoch cap above 20 (initial default: 40).")
    parser.add_argument("--patience", type=int, help="Shared validation patience in epochs (initial default: 6).")
    args = parser.parse_args()
    report = run(
        args.workspace, pilot_workspace=args.pilot_workspace, initial_workspace=args.initial_workspace,
        seed=args.seed, designs=args.design, max_epochs=args.max_epochs, patience=args.patience,
    )
    print(f"Report: {report}")


if __name__ == "__main__":
    main()
