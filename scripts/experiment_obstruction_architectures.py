"""Train and compare obstruction classifiers without modifying gameplay."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Literal, Sequence, TypedDict

import cv2
import numpy as np
import torch
from torch import nn

from scripts.board_architecture_models import RGB_MEAN, RGB_STD
from scripts.directml_training import DirectmlAdam, ObstructionVisionNet
from scripts.experiment_board_architectures import CheckpointSelection, EXTENDED_PATIENCE, FIXED_EPOCH
from scripts.experiment_board_augmentation import jitter
from scripts.train_obstruction_detector import select_safe_threshold
from src.chess_camera.obstruction_ai import (
    MODEL_CHANNELS,
    MODEL_INPUT_SIZE,
    MODEL_SCHEMA_VERSION,
    ObstructionAiModel,
    ObstructionDecision,
    prepare_obstruction_input,
)
from src.chess_camera.obstruction_evaluation import (
    EXTENDED_CANDIDATES,
    EXTENDED_MAX_EPOCHS,
    OBSTRUCTION_RECIPES,
    load_obstruction_report,
    obstruction_report_identity,
)
from src.chess_camera.whole_board_data import StoredCapture, WholeBoardDataset

Design = Literal["current", "multiscale", "mobilenet-v3-small"]
DESIGNS: tuple[Design, ...] = ("current", "multiscale", "mobilenet-v3-small")
PARTITIONS = ("train", "validation", "test")
UNCERTAINTY = 0.05


def split_captures(
    captures: Sequence[StoredCapture], reserved_ids: frozenset[str], seed: int,
) -> dict[str, list[StoredCapture]]:
    eligible = sorted(
        (row for row in captures if row.verification_status == "verified"
         and row.obstruction_label in ("clear", "obstructed")),
        key=lambda row: row.capture_id,
    )
    reserved = {row.session_id for row in captures if row.capture_id in reserved_ids}
    # Exact duplicates also bind sessions together, including reserved ones.
    parents = {row.session_id: row.session_id for row in captures}

    def root(session: str) -> str:
        while parents[session] != session:
            session = parents[session]
        return session

    by_hash: dict[str, str] = {}
    for row in captures:
        original = by_hash.setdefault(row.image_sha256, row.session_id)
        parents[root(row.session_id)] = root(original)
    test_groups = {root(session) for session in reserved}
    groups: dict[str, list[StoredCapture]] = {}
    for row in eligible:
        groups.setdefault(root(row.session_id), []).append(row)
    free = sorted(groups.keys() - test_groups)
    fixed_test = sorted(groups.keys() & test_groups)
    size = max(1, round(len(groups) * 0.2))
    extra_test = max(0, size - len(fixed_test))
    rng = np.random.default_rng(seed)
    for _ in range(256):
        rng.shuffle(free)
        partitions = {
            "test": fixed_test + free[:extra_test],
            "validation": free[extra_test:extra_test + size],
            "train": free[extra_test + size:],
        }
        split = {
            name: sorted((row for group in keys for row in groups[group]), key=lambda row: row.capture_id)
            for name, keys in partitions.items()
        }
        if all({row.obstruction_label for row in rows} == {"clear", "obstructed"} for rows in split.values()):
            return split
    raise ValueError("Could not form session-disjoint train, validation and test splits with both labels.")


class _Multiscale(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.local = nn.Sequential(
            nn.Conv2d(3, 16, 5, 2, 2), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.ReLU(),
        )
        self.context = nn.Sequential(
            nn.Conv2d(32, 48, 3, 2, 1), nn.BatchNorm2d(48), nn.ReLU(),
            nn.Conv2d(48, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),
        )
        self.classifier = nn.Linear(96, 1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        local = self.local(image)
        pooled = torch.cat((local.amax(dim=(2, 3)), self.context(local).mean(dim=(2, 3))), dim=1)
        return self.classifier(pooled).squeeze(1)


class _Mobile(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

        model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        model.classifier[-1] = nn.Linear(1024, 1)
        self.model = model
        self.register_buffer("mean", torch.tensor(RGB_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(RGB_STD).view(1, 3, 1, 1))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.model((image - self.mean) / self.std).squeeze(1)


def _build(design: Design) -> nn.Module:
    if design == "current":
        return ObstructionVisionNet()
    if design == "multiscale":
        return _Multiscale()
    return _Mobile()


def count_decisions(
    labels: Sequence[int], decisions: Sequence[ObstructionDecision],
) -> dict[str, int]:
    pairs = list(zip(labels, decisions, strict=True))
    return {
        "clear_images": sum(label == 0 for label in labels),
        "obstructed_images": sum(label == 1 for label in labels),
        "false_blocks": sum(label == 0 and decision != "clear" for label, decision in pairs),
        "false_clears": sum(label == 1 and decision == "clear" for label, decision in pairs),
        "unknown_clear": sum(label == 0 and decision == "unknown" for label, decision in pairs),
        "unknown_obstructed": sum(label == 1 and decision == "unknown" for label, decision in pairs),
    }


class TrainingStats(TypedDict):
    training_seconds: float
    completed_epochs: int
    selected_epoch: int


def _validation_logits(model: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return torch.cat([model(batch).cpu() for batch in inputs.split(8)])


def _validation_metrics(logits: torch.Tensor, labels: np.ndarray) -> tuple[np.ndarray, float, dict[str, float]]:
    targets = torch.as_tensor(labels, dtype=logits.dtype)
    loss = float(nn.functional.binary_cross_entropy_with_logits(logits, targets).item())
    if not torch.isfinite(logits).all().item() or not np.isfinite(loss):
        raise ValueError("Non-finite obstruction validation logits or loss.")
    probabilities = logits.sigmoid().numpy()
    threshold, metrics = select_safe_threshold(probabilities, labels, uncertainty=UNCERTAINTY)
    return probabilities, threshold, {**metrics, "loss": loss}


def _train(
    model: nn.Module, images: np.ndarray, clean: np.ndarray, labels: np.ndarray, *,
    augmented: bool, seed: int, epochs: int, batch_size: int, device: torch.device, name: str,
    validation: tuple[np.ndarray, np.ndarray] | None = None,
) -> TrainingStats:
    model.to(device).train()
    optimizer = DirectmlAdam(list(model.parameters()), learning_rate=0.001)
    order_rng = np.random.default_rng(seed)
    jitter_rng = np.random.default_rng(seed + 1)
    selection = CheckpointSelection(epochs, EXTENDED_PATIENCE, patience_starts_at=FIXED_EPOCH)
    best: dict[str, torch.Tensor] | None = None
    validation_inputs = torch.from_numpy(validation[0]).to(device) if validation is not None else None
    completed = 0
    started = perf_counter()
    for epoch in range(epochs):
        losses = []
        epoch_started = perf_counter()
        for indices in np.array_split(order_rng.permutation(len(labels)), np.arange(batch_size, len(labels), batch_size)):
            batch = clean[indices]
            if augmented:
                for position, index in enumerate(indices):
                    if jitter_rng.random() < 0.5:
                        dx, dy = jitter_rng.uniform(-0.05, 0.05, size=2)
                        angle = float(jitter_rng.uniform(-0.5, 0.5))
                        batch[position] = prepare_obstruction_input(jitter(images[index], (dx, dy, angle)))
            inputs = torch.from_numpy(batch).to(device)
            targets = torch.from_numpy(labels[indices]).to(device)
            optimizer.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(model(inputs), targets)
            value = float(loss.detach().cpu().item())
            if not np.isfinite(value):
                raise ValueError(f"{name}: non-finite loss at epoch {epoch + 1}.")
            losses.append(value)
            loss.backward()
            optimizer.step()
        completed = epoch + 1
        progress = f"{name}: epoch {completed}/{epochs} | Mean training loss: {sum(losses) / len(losses):.5f}"
        stop = None
        if validation is not None and validation_inputs is not None:
            _, _, metrics = _validation_metrics(_validation_logits(model.eval(), validation_inputs), validation[1])
            obstructed = int(np.count_nonzero(validation[1]))
            clear = len(validation[1]) - obstructed
            rank = (
                -round(metrics["false_clear_rate"] * obstructed),
                round(metrics["clear_recall"] * clear),
                round(metrics["obstructed_recall"] * obstructed),
                -metrics["loss"],
            )
            improved, stop = selection.update(completed, rank)
            if improved:
                best = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            model.train()
            progress += (
                f" | Validation loss: {metrics['loss']:.5f} | "
                f"Validation false clears: {-rank[0]}/{obstructed}; clear: {rank[1]}/{clear}; "
                f"obstructed: {rank[2]}/{obstructed} | Best epoch: {selection.best_epoch}"
            )
        print(f"{progress} | {perf_counter() - epoch_started:.1f} s", flush=True)
        if stop is not None:
            break
    elapsed = perf_counter() - started
    if best is not None:
        model.load_state_dict(best)
    return {
        "training_seconds": elapsed, "completed_epochs": completed,
        "selected_epoch": selection.best_epoch if best is not None else completed,
    }


def _export(
    model: nn.Module, path: Path, validation: np.ndarray, labels: np.ndarray, examples: np.ndarray,
) -> tuple[ObstructionAiModel, dict[str, float]]:
    model.cpu().eval()
    inputs = torch.from_numpy(validation)
    probabilities, threshold, metrics = _validation_metrics(_validation_logits(model, inputs), labels)
    with torch.no_grad():
        example = inputs[:1]
        torch.onnx.export(
            model, example, str(path), input_names=["current"], output_names=["obstruction"],
            opset_version=17,
        )
    metadata = {
        "schema_version": MODEL_SCHEMA_VERSION,
        "input_size": MODEL_INPUT_SIZE,
        "input_channels": MODEL_CHANNELS,
        "threshold": threshold,
        "uncertainty": UNCERTAINTY,
        "onnx_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    runtime = ObstructionAiModel(path)
    actual = [runtime.predict(image) for image in examples]
    if not np.allclose(actual, probabilities[:len(actual)], rtol=1e-3, atol=1e-4):
        raise ValueError(f"{path.name}: exported probabilities differ from PyTorch.")
    return runtime, metrics


def score_arms(
    arms: list[tuple[str, ObstructionAiModel, dict[str, float]]],
    test_images: Sequence[np.ndarray], labels: Sequence[int], timed_frames: int,
) -> list[dict[str, object]]:
    samples: dict[str, list[float]] = {name: [] for name, _, _ in arms}
    for round_index in range(3):
        offset = round_index % len(arms)
        for name, model, _ in arms[offset:] + arms[:offset]:
            for index in range(20):
                model.predict(test_images[index % len(test_images)])
            for index in range(timed_frames):
                image = test_images[index % len(test_images)]
                started = perf_counter()
                model.classify(model.predict(image))
                samples[name].append((perf_counter() - started) * 1000)
    return [
        {
            "candidate": name, "model_digest": model.model_digest, "threshold": model.threshold,
            "validation_metrics": validation_metrics,
            **count_decisions(labels, [model.classify(model.predict(image)) for image in test_images]),
            "median_ms": median(samples[name]), "p95_ms": float(np.percentile(samples[name], 95)),
        }
        for name, model, validation_metrics in arms
    ]


def run(
    dataset_root: Path, workspace: Path, *, epochs: int = 20, batch_size: int = 8,
    seed: int = 17, device_name: str = "directml",
    designs: Sequence[Design] = DESIGNS, timed_frames: int = 200,
    candidate: str | None = None, reference_report: Path | None = None, train_only: bool = False,
) -> None:
    if min(epochs, batch_size, timed_frames) < 1:
        raise ValueError("Epochs, batch size and timed frames must be positive.")
    extended = candidate in EXTENDED_CANDIDATES
    if extended:
        epochs = EXTENDED_MAX_EPOCHS
    workspace = workspace.resolve()
    if workspace.is_relative_to(Path(__file__).resolve().parents[1]) or workspace.is_relative_to(dataset_root.resolve()):
        raise ValueError("Choose a fresh workspace outside the checkout and dataset.")
    dataset = WholeBoardDataset(dataset_root)
    split = split_captures(dataset.captures("obstruction"), dataset.partition_ids("obstruction", "test"), seed)
    report = {
        "schema_version": 1, "seed": seed, "epochs": epochs, "batch_size": batch_size, "device": device_name,
        "timing": {"rectification": False, "rounds": 3, "warmup_per_round": 20, "frames_per_round": timed_frames},
        "split": {
            name: [{"capture_id": row.capture_id, "session": row.session_id, "label": row.obstruction_label,
                    "image_sha256": row.image_sha256} for row in rows] for name, rows in split.items()
        },
    }
    if reference_report is not None and (
        obstruction_report_identity(report)
        != obstruction_report_identity(load_obstruction_report(reference_report))
    ):
        raise ValueError("The dataset split or training settings changed. Choose a new experiment folder.")
    suffix = "-60e" if extended else ""
    variants = [
        (design, augmented, f"{design}{suffix}-{'mild' if augmented else 'none'}")
        for design in designs for augmented in (False, True)
    ]
    selected = [variant for variant in variants if candidate is None or variant[2] == candidate]
    if not selected:
        raise ValueError("No matching obstruction architecture variant was selected.")
    if device_name == "directml":
        import torch_directml

        device = torch_directml.device()
    elif device_name == "cpu":
        device = torch.device("cpu")
    else:
        raise ValueError("Use directml or cpu.")
    workspace.mkdir()
    training_images = np.stack([
        cv2.resize(dataset.image(row), (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE), interpolation=cv2.INTER_AREA)
        for row in split["train"]
    ])
    validation_examples = [dataset.image(row) for row in split["validation"][:8]]
    targets = {
        name: np.asarray([row.obstruction_label == "obstructed" for row in rows], dtype=np.float32)
        for name, rows in split.items()
    }
    training_inputs = np.stack([prepare_obstruction_input(image) for image in training_images])
    validation_inputs = np.stack([
        prepare_obstruction_input(dataset.image(row)) for row in split["validation"]
    ])
    print("Split: " + ", ".join(f"{name}={len(split[name])}" for name in PARTITIONS), flush=True)
    arms: list[tuple[str, ObstructionAiModel, dict[str, float]]] = []
    training_stats: dict[str, TrainingStats] = {}
    for design, augmented, name in selected:
        torch.manual_seed(seed)
        model = _build(design)
        stats = _train(
            model, training_images, training_inputs, targets["train"], augmented=augmented,
            seed=seed, epochs=epochs, batch_size=batch_size, device=device, name=name,
            validation=(validation_inputs, targets["validation"]) if extended else None,
        )
        training_stats[name] = stats
        print(
            f"{name}: completed {stats['completed_epochs']} epochs in {stats['training_seconds']:.1f} seconds; "
            f"exporting checkpoint from epoch {stats['selected_epoch']}.", flush=True,
        )
        runtime, metrics = _export(
            model, workspace / f"{name}.onnx", validation_inputs, targets["validation"],
            validation_examples,
        )
        print(f"{name}: exported checkpoint validation loss: {metrics['loss']:.5f}.", flush=True)
        arms.append((name, runtime, metrics))
    if train_only:
        (workspace / "training.json").write_text(json.dumps({
            **report,
            "models": {
                name: {"model_digest": model.model_digest, "validation_metrics": metrics, **training_stats[name]}
                for name, model, metrics in arms
            },
        }, indent=2), encoding="utf-8")
        return
    test_images = [dataset.image(row) for row in split["test"]]
    counts = [int(value) for value in targets["test"]]
    results = score_arms(arms, test_images, counts, timed_frames)
    lines = [
        "# Obstruction AI architecture comparison", "",
        f"Seed {seed}; {epochs} epochs; batch {batch_size}; training device: {device_name}.", "",
        "Split: " + ", ".join(
            f"{name}: {len(split[name])} images, {len({row.session_id for row in split[name]})} sessions"
            for name in PARTITIONS
        ) + ".", "",
        "Unknown counts as blocked. Timing includes preprocessing and inference, not camera rectification.",
        "Test images are held out from these runs, not a new blind deployment set.", "",
        "| Model | False clears / obstructed | False blocks / clear | Unknown (clear / obstructed) | Median / p95 (ms) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for metrics in results:
        name = str(metrics["candidate"])
        metrics.update(training_stats[name])
        metrics["metadata_digest"] = hashlib.sha256((workspace / f"{name}.json").read_bytes()).hexdigest()
        lines.append(
            f"| {name} | {metrics['false_clears']}/{metrics['obstructed_images']} "
            f"| {metrics['false_blocks']}/{metrics['clear_images']} "
            f"| {metrics['unknown_clear']} / {metrics['unknown_obstructed']} "
            f"| {metrics['median_ms']:.2f} / {metrics['p95_ms']:.2f} |"
        )
    lines.extend(["", "No model was activated. Per-image scores do not measure gameplay reopening delay.", ""])
    complete = {**report, "results": results}
    for filename, text in (("report.md", "\n".join(lines)), ("report.json", json.dumps(complete, indent=2))):
        path = workspace / filename
        temporary = path.with_suffix(".tmp")
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
    print("\n".join(lines), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("vision-data/obstruction-detection"))
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", choices=("directml", "cpu"), default="directml")
    parser.add_argument("--candidate", choices=OBSTRUCTION_RECIPES)
    parser.add_argument("--reference-report", type=Path)
    args = parser.parse_args()
    run(args.dataset, args.workspace, epochs=args.epochs, batch_size=args.batch_size,
        seed=args.seed, device_name=args.device, candidate=args.candidate,
        reference_report=args.reference_report)


if __name__ == "__main__":
    main()
