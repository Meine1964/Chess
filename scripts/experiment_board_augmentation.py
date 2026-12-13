"""Run an isolated paired Board Recognition training experiment."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import traceback
from collections import Counter
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import cv2
import numpy as np
import torch

from scripts.directml_training import DirectmlAdam, WholeBoardVisionNet
from scripts.train_board_recognition import board_loss, board_targets
from src.chess_camera.board_recognition import prepare_board_input
from src.chess_camera.whole_board_data import DATASET_FILENAME, StoredCapture, WholeBoardDataset

ROOT = Path(__file__).resolve().parents[1]
STRESS = ((0.05, 0, 0), (0, -0.05, 0), (0, 0, 0.5), (-0.05, 0.05, -0.5))
Transform = tuple[float, float, float]
Rows = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def snapshot(source: Path, destination: Path, *, resume: bool = False) -> WholeBoardDataset:
    destination.mkdir(exist_ok=resume)
    database = (source / DATASET_FILENAME).resolve().as_uri()
    with (
        closing(sqlite3.connect(f"{database}?mode=ro", uri=True)) as origin,
        closing(sqlite3.connect(destination / DATASET_FILENAME)) as copy,
    ):
        origin.backup(copy)
        paths = copy.execute("SELECT DISTINCT image_path FROM captures").fetchall()
    for (relative,) in paths:
        image = (source / relative).resolve()
        target = (destination / relative).resolve()
        if not image.is_relative_to(source) or not target.is_relative_to(destination):
            raise ValueError("Capture path escapes the dataset.")
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(image, target)
    return WholeBoardDataset(destination)


def split(
    dataset: WholeBoardDataset, session_count: int,
) -> tuple[list[StoredCapture], list[StoredCapture], dict[str, object]]:
    captures = dataset.captures("board")
    test_ids = dataset.partition_ids("board", "test")
    test = [capture for capture in captures if capture.capture_id in test_ids]
    test_sessions = {capture.session_id for capture in test}
    if len(test) != len(test_ids):
        raise ValueError("The frozen test partition contains unknown captures.")

    def keys(rows: Sequence[StoredCapture]) -> tuple[set[str], set[str | None]]:
        return {row.image_sha256 for row in rows}, {row.fen_piece_placement for row in rows}

    test_hashes, test_positions = keys(
        [row for row in captures if row.session_id in test_sessions]
    )
    eligible = []
    for row in captures:
        if (
            row.session_id in test_sessions
            or row.verification_status not in ("verified", "partially_verified")
            or not any(row.training_mask)
            or row.image_sha256 in test_hashes
            or row.fen_piece_placement in test_positions
        ):
            continue
        board_targets(row)
        eligible.append(row)
    full_gameplay_sessions = {
        row.session_id for row in eligible if row.capture_type == "gameplay" and all(row.training_mask)
    }
    recent_sessions = list(dict.fromkeys(
        row.session_id for row in reversed(eligible)
        if row.capture_type == "gameplay" and row.session_id in full_gameplay_sessions
    ))
    if len(recent_sessions) < session_count:
        raise ValueError(f"Need {session_count} gameplay sessions with fully trusted captures.")
    held = set(recent_sessions[:session_count])
    hashes, positions = keys([row for row in captures if row.session_id in held])
    validation = [row for row in eligible if row.session_id in held and row.capture_type == "gameplay"]
    training = [
        row for row in eligible
        if row.session_id not in held
        and row.image_sha256 not in hashes and row.fen_piece_placement not in positions
    ]
    for name, rows in (("training", training), ("validation", validation)):
        labels = set()
        for row in rows:
            occupied, white, mask = board_targets(row)
            labels.update((occupied * (1 + white))[mask.astype(bool)].tolist())
        if labels != {0, 1, 2}:
            raise ValueError(f"Experiment {name} needs trusted empty, White, and Black squares.")
    return training, validation, {
        "reserved_test_sessions": sorted(test_sessions),
        "validation_sessions": sorted(held),
    }


def jitter(image: np.ndarray, transform: Transform) -> np.ndarray:
    dx, dy, degrees = transform
    side = image.shape[0]
    centre = (side - 1) / 2
    affine = cv2.getRotationMatrix2D((centre, centre), degrees, 1.0)
    affine[:, 2] += np.asarray((dx, dy)) * (side / 12)
    return cv2.warpAffine(image, affine, (side, side), flags=cv2.INTER_LINEAR)


def _gpu_memory(device: torch.device) -> dict[str, object]:
    if device.type != "privateuseone" or os.name != "nt":
        return {"unavailable": "Windows DirectML process counters are not applicable."}
    command = (
        "$ErrorActionPreference = 'Stop'; "
        "Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory | "
        f"Where-Object Name -like 'pid_{os.getpid()}_*' | "
        "Select-Object Name,DedicatedUsage,SharedUsage | ConvertTo-Json -Compress"
    )
    try:
        output = subprocess.check_output(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
            timeout=5, stderr=subprocess.STDOUT,
        )
        return (
            {"windows_process_counters_bytes": json.loads(output)}
            if output.strip() else {"unavailable": "No GPU process counters were returned."}
        )
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        return {"unavailable": str(error)}


def _save_checkpoint(path: Path, state: dict[str, object]) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def train(
    dataset: WholeBoardDataset, captures: Sequence[StoredCapture], device: torch.device,
    *, epochs: int, batch_size: int, seed: int, augmented: bool, name: str,
    workspace: Path, resume: bool,
) -> tuple[WholeBoardVisionNet, float]:
    torch.manual_seed(seed)
    order = np.random.default_rng(seed)
    transforms = np.random.default_rng(seed + 1)
    targets = [board_targets(capture) for capture in captures]
    model = WholeBoardVisionNet().to(device)
    optimizer = DirectmlAdam(list(model.parameters()), learning_rate=0.001)
    checkpoint = workspace / f"{name}.latest.pt"
    completed, elapsed = 0, 0.0
    if resume and checkpoint.is_file():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        completed, elapsed = state["completed_epochs"], state["training_seconds"]
        if not 1 <= completed <= epochs:
            raise ValueError(f"Invalid completed epoch count in {checkpoint}.")
        model.load_state_dict(state["model"])
        optimizer.step_count = state["steps"]
        for moments, key in ((optimizer.first_moments, "first"), (optimizer.second_moments, "second")):
            for destination, saved in zip(moments, state[key], strict=True):
                destination.copy_(saved)
        order.bit_generator.state = state["sample_order"]
        transforms.bit_generator.state = state["augmentation"]
        torch.set_rng_state(state["torch_rng"])
        print(f"{name}: resuming after epoch {completed}/{epochs}", flush=True)
    context: dict[str, object] = {"run": name, "device": str(device)}
    try:
        for epoch in range(completed, epochs):
            started = perf_counter()
            indices = order.permutation(len(captures))
            for start in range(0, len(indices), batch_size):
                batch = indices[start:start + batch_size]
                applied: list[Transform | None] = []
                context.update(
                    epoch=epoch + 1, batch=start // batch_size + 1,
                    capture_ids=[captures[index].capture_id for index in batch],
                    transforms=applied, operation="prepare images",
                )
                samples = []
                for index in batch:
                    image = dataset.image(captures[index])
                    transform = None
                    if augmented and transforms.random() < 0.5:
                        dx, dy = transforms.uniform(-0.05, 0.05, 2)
                        angle = transforms.uniform(-0.5, 0.5)
                        transform = (float(dx), float(dy), float(angle))
                    applied.append(transform)
                    if transform is not None:
                        image = jitter(image, transform)
                    samples.append((prepare_board_input(image), *targets[index]))
                context["operation"] = "transfer batch to device"
                images, occupied, white, mask = (
                    torch.from_numpy(np.stack(column)).to(device) for column in zip(*samples, strict=True)
                )
                optimizer.zero_grad()
                context["operation"] = "forward"
                occupancy_logits, colour_logits = model(images)
                context["operation"] = "board loss"
                loss = board_loss(occupancy_logits, colour_logits, occupied, white, mask, colour_weight=1.0)
                context["operation"] = "backward"
                loss.backward()
                context["operation"] = "Adam update"
                optimizer.step()
            context["operation"] = "checkpoint"
            loss_value = float(loss.detach().cpu().item())
            if not np.isfinite(loss_value):
                raise ValueError("Non-finite training loss at the end of the epoch.")
            elapsed += perf_counter() - started
            _save_checkpoint(checkpoint, {
                "completed_epochs": epoch + 1, "training_seconds": elapsed,
                "model": {key: value.cpu() for key, value in model.state_dict().items()},
                "steps": optimizer.step_count,
                "first": [value.cpu() for value in optimizer.first_moments],
                "second": [value.cpu() for value in optimizer.second_moments],
                "sample_order": order.bit_generator.state,
                "augmentation": transforms.bit_generator.state,
                "torch_rng": torch.get_rng_state(),
            })
            completed = epoch + 1
            print(f"{name}: epoch {completed}/{epochs}, last batch loss {loss_value:.5f} (checkpoint saved)", flush=True)
    except (RuntimeError, ValueError, OSError, cv2.error) as error:
        error.add_note(
            f"{name}: epoch {context.get('epoch')}, batch {context.get('batch')}, "
            f"{context.get('operation')}; last checkpoint epoch: {completed}."
        )
        diagnostic = {
            **context, "completed_epochs": completed, "optimizer_steps": optimizer.step_count,
            "gpu_memory": _gpu_memory(device), "traceback": traceback.format_exc(),
        }
        path = workspace / f"{name}.failure.json"
        try:
            path.write_text(json.dumps(diagnostic, indent=2), encoding="utf-8")
        except OSError as write_error:
            error.add_note(f"Could not write failure diagnostics: {write_error}")
        else:
            error.add_note(f"Failure diagnostics: {path}")
        raise
    model = model.to("cpu").eval()
    return model, elapsed


def metrics(rows: Sequence[Rows]) -> dict[str, int | float | None]:
    occupancy_logits, colour_logits, labels, mask = (
        np.stack(column) for column in zip(*rows, strict=True)
    )
    if not (np.isfinite(occupancy_logits).all() and np.isfinite(colour_logits).all()):
        raise ValueError("Experiment produced non-finite model outputs.")
    occupied, white = labels[:, 0].astype(bool), labels[:, 1].astype(bool)
    trusted = mask.astype(bool)
    colour_mask = trusted & occupied
    occupancy = torch.from_numpy(occupancy_logits).sigmoid().numpy()
    colour = torch.from_numpy(colour_logits).sigmoid().numpy()
    high, low = occupancy >= 0.55, occupancy <= 0.45
    full = trusted.all(axis=1)
    correct = np.where(occupied, high, low)
    confident = colour_mask & ((colour >= 0.8) | (colour <= 0.2))
    colour_correct = (colour >= 0.5) == white
    colour_total = int(colour_mask.sum())
    colour_confident = int(confident.sum())
    correct_full_coverage = int((colour_mask & colour_correct).sum())
    correct_confident = int((confident & colour_correct).sum())

    def loss(logits: np.ndarray, truth: np.ndarray, selected: np.ndarray) -> float | None:
        x, y = logits[selected], truth[selected]
        return float(np.mean(np.logaddexp(0, x) - x * y)) if x.size else None

    return {
        "occupancy_loss": loss(occupancy_logits, occupied, trusted),
        "colour_loss": loss(colour_logits, white, colour_mask),
        "trusted_squares": int(trusted.sum()),
        "full_boards": int(full.sum()),
        "exact_boards": int((full & correct.all(axis=1)).sum()),
        "false_empty": int((trusted & occupied & low).sum()),
        "false_occupied": int((trusted & ~occupied & high).sum()),
        "uncertain": int((trusted & ~(low | high)).sum()),
        "colour_eligible": colour_total,
        "colour_correct_full_coverage": correct_full_coverage,
        "colour_accuracy_full_coverage": correct_full_coverage / colour_total if colour_total else None,
        "colour_confident": colour_confident,
        "colour_confident_correct": correct_confident,
        "colour_accuracy_at_cutoff": correct_confident / colour_confident if colour_confident else None,
        "colour_coverage_at_cutoff": colour_confident / colour_total if colour_total else None,
    }


def evaluate(
    model: WholeBoardVisionNet, dataset: WholeBoardDataset, captures: Sequence[StoredCapture],
    transforms: Sequence[Transform | None],
) -> dict[str, object]:
    by_session: dict[str, list[Rows]] = {}
    device = next(model.parameters()).device
    with torch.no_grad():
        for capture in captures:
            original = dataset.image(capture)
            occupied, white, mask = board_targets(capture)
            rows = by_session.setdefault(capture.session_id, [])
            for transform in transforms:
                image = original if transform is None else jitter(original, transform)
                a, b = model(torch.from_numpy(prepare_board_input(image)[None, ...]).to(device))
                rows.append((a.cpu().numpy().ravel(), b.cpu().numpy().ravel(),
                             np.stack((occupied.ravel(), white.ravel())), mask.ravel()))
    return {
        "original_captures": len(captures),
        "overall": metrics([row for rows in by_session.values() for row in rows]),
        "sessions": {key: metrics(rows) for key, rows in by_session.items()},
    }


def _directml_gpu() -> tuple[torch.device, str]:
    try:
        import torch_directml
    except ImportError as error:
        raise RuntimeError("This experiment requires DirectML GPU support.") from error
    if not torch_directml.is_available():
        raise RuntimeError("No DirectML GPU is available; CPU fallback is disabled.")
    index = torch_directml.default_device()
    device = torch_directml.device(index)
    return device, torch_directml.device_name(index).rstrip("\x00")


def run(
    source: Path, workspace: Path, *, epochs: int = 20,
    batch_size: int = 4, seed: int = 17, validation_sessions: int = 2,
    resume: bool = False,
) -> None:
    source, workspace = source.resolve(), workspace.resolve()
    if workspace.is_relative_to(ROOT) or workspace.is_relative_to(source):
        raise ValueError("The experiment workspace must be outside the checkout and dataset.")
    if min(epochs, batch_size) < 1 or seed < 0 or validation_sessions < 2:
        raise ValueError("Use positive epochs and batch size, a nonnegative seed, and at least two validation sessions.")
    device, adapter = _directml_gpu()
    print(f"Experiment device: {adapter} ({device})", flush=True)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    manifest_path = workspace / "manifest.json"
    if resume:
        if (workspace / "report.json").exists():
            raise ValueError("This experiment already has a completed report.")
        previous_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        dataset = WholeBoardDataset(workspace / "dataset")
    else:
        workspace.mkdir(parents=True, exist_ok=False)
        dataset = snapshot(source, workspace / "dataset")
    training, validation, partitions = split(dataset, validation_sessions)

    def describe(rows: Sequence[StoredCapture]) -> dict[str, object]:
        return {
            "captures": [row.capture_id for row in rows],
            "by_source": dict(Counter(row.capture_type for row in rows)),
            "by_session": dict(Counter(row.session_id for row in rows)),
            "trusted_squares": sum(sum(row.training_mask) for row in rows),
            "fully_trusted_boards": sum(all(row.training_mask) for row in rows),
        }

    manifest = {
        "checkpoint_version": 1,
        "dataset": dataset.identity, "revision": revision, "partitions": partitions,
        "training": describe(training), "validation": describe(validation),
        "device": str(device), "adapter": adapter, "seed": seed, "augmentation_seed": seed + 1,
        "epochs": epochs, "batch_size": batch_size, "learning_rate": 0.001,
        "updates_per_run": epochs * ((len(training) + batch_size - 1) // batch_size),
        "stress_transforms": STRESS, "occupancy_cutoffs": [0.45, 0.55], "colour_confidence": 0.80,
        "jitter": {"probability": 0.5, "max_translation_squares": 0.05, "max_rotation_degrees": 0.5},
    }
    serialized = json.dumps(manifest, indent=2)
    if resume:
        if previous_manifest != json.loads(serialized):
            raise ValueError("Resume requires the original run arguments, revision, dataset split, and device.")
    else:
        manifest_path.write_text(serialized, encoding="utf-8")
    results = {}
    for name, augmented in (("A-control", False), ("B-jitter", True)):
        model, elapsed = train(
            dataset, training, device, epochs=epochs, batch_size=batch_size,
            seed=seed, augmented=augmented, name=name, workspace=workspace, resume=resume,
        )
        torch.save(model.state_dict(), workspace / f"{name}.pt")
        model = model.to(device)
        results[name] = {
            "training_seconds": elapsed,
            "clean": evaluate(model, dataset, validation, (None,)),
            "stress": evaluate(model, dataset, validation, STRESS),
        }
    report = {"manifest": manifest, "results": results, "gameplay_activation": "not attempted"}
    temporary_report = workspace / "report.tmp"
    temporary_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    temporary_report.replace(workspace / "report.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "vision-data" / "board-recognition")
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--validation-sessions", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(
        args.dataset, args.workspace, epochs=args.epochs,
        batch_size=args.batch_size, seed=args.seed, validation_sessions=args.validation_sessions,
        resume=args.resume,
    )
    print(f"Report: {args.workspace / 'report.json'}")


if __name__ == "__main__":
    main()
