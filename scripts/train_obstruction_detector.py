"""Train and export the unmasked current-image Obstruction AI."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from scripts.directml_training import DirectmlAdam, ObstructionVisionNet
from scripts.gameplay_holdout import report_holdout, reserve_holdout
from src.chess_camera.obstruction_ai import (
    DEFAULT_MODEL_PATH,
    MODEL_CHANNELS,
    MODEL_INPUT_SIZE,
    MODEL_SCHEMA_VERSION,
    prepare_obstruction_input,
)
from src.chess_camera.whole_board_data import StoredCapture, WholeBoardDataset


def select_safe_threshold(
    probabilities: np.ndarray,
    labels: np.ndarray,
    *,
    uncertainty: float = 0.05,
) -> tuple[float, dict[str, float]]:
    if probabilities.size == 0 or probabilities.shape != labels.shape:
        raise ValueError("Threshold selection requires matching observations.")
    obstructed = labels == 1
    clear = labels == 0
    if not np.any(obstructed) or not np.any(clear):
        raise ValueError(
            "Obstruction validation requires clear and obstructed examples."
        )
    lowest_obstructed = float(np.min(probabilities[obstructed]))
    threshold = min(0.94, max(0.06, lowest_obstructed + uncertainty / 2.0))
    clear_boundary = threshold - uncertainty
    obstructed_boundary = threshold + uncertainty
    decisions = np.full(probabilities.shape, -1, np.int8)
    decisions[probabilities <= clear_boundary] = 0
    decisions[probabilities >= obstructed_boundary] = 1
    false_clear = float(np.mean(decisions[obstructed] == 0))
    clear_recall = float(np.mean(decisions[clear] == 0))
    obstructed_recall = float(np.mean(decisions[obstructed] == 1))
    unknown_rate = float(np.mean(decisions == -1))
    return threshold, {
        "false_clear_rate": false_clear,
        "clear_recall": clear_recall,
        "obstructed_recall": obstructed_recall,
        "unknown_rate": unknown_rate,
    }


def _partition_captures(
    dataset: WholeBoardDataset,
) -> tuple[list[StoredCapture], list[StoredCapture]]:
    captures = dataset.non_test_captures("obstruction")
    eligible = [
        capture for capture in captures
        if capture.verification_status == "verified"
        and capture.obstruction_label in ("clear", "obstructed")
    ]
    frozen_ids = dataset.partition_ids("obstruction", "validation")
    if frozen_ids:
        validation_sessions = {
            capture.session_id for capture in captures if capture.capture_id in frozen_ids
        }
        validation = [capture for capture in eligible if capture.capture_id in frozen_ids]
    else:
        sessions = sorted({capture.session_id for capture in eligible})
        if len(sessions) < 2:
            raise ValueError("Training requires at least two obstruction sessions.")
        validation_sessions = set(sessions[:max(1, round(len(sessions) * 0.2))])
        validation = [
            capture for capture in eligible if capture.session_id in validation_sessions
        ]
    training = [
        capture for capture in eligible if capture.session_id not in validation_sessions
    ]
    for name, split in (("Training", training), ("Validation", validation)):
        if {capture.obstruction_label for capture in split} != {"clear", "obstructed"}:
            raise ValueError(f"{name} requires verified clear and obstructed captures.")
    if not frozen_ids:
        dataset.freeze_partition("obstruction", "validation", [
            capture.capture_id for capture in validation
        ])
    return training, validation


def train(
    dataset_root: Path,
    output: Path = DEFAULT_MODEL_PATH,
    *,
    epochs: int = 20,
    batch_size: int = 8,
    learning_rate: float = 0.001,
    device_name: str = "directml",
    gameplay_holdout: bool = False,
) -> dict[str, object]:
    dataset = WholeBoardDataset(dataset_root)
    training, validation = _partition_captures(dataset)
    if gameplay_holdout and reserve_holdout(dataset, "obstruction", training):
        training, validation = _partition_captures(dataset)
    test_ids = dataset.partition_ids("obstruction", "test") if gameplay_holdout else frozenset()
    images = torch.from_numpy(np.stack([
        prepare_obstruction_input(dataset.image(capture))
        for capture in training
    ]))
    labels = torch.tensor([
        float(capture.obstruction_label == "obstructed")
        for capture in training
    ], dtype=torch.float32)

    if device_name == "directml":
        try:
            import torch_directml
        except ImportError as error:
            raise RuntimeError("DirectML training is unavailable.") from error
        device = torch_directml.device()
    elif device_name == "cpu":
        device = torch.device("cpu")
    else:
        raise ValueError("Device must be directml or cpu.")
    model = ObstructionVisionNet().to(device)
    optimizer = DirectmlAdam(
        list(model.parameters()),
        learning_rate=learning_rate,
    )
    loader = DataLoader(
        TensorDataset(images, labels),
        batch_size=batch_size,
        shuffle=True,
    )
    model.train()
    for epoch in range(epochs):
        for batch_images, batch_labels in loader:
            batch_images = batch_images.to(device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad()
            logits = model(batch_images)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits,
                batch_labels,
            )
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch + 1}/{epochs} complete.", file=sys.stderr, flush=True)

    print("Validating and exporting the model...", file=sys.stderr, flush=True)
    model = model.to("cpu").eval()
    with torch.no_grad():
        validation_images = torch.from_numpy(np.stack([
            prepare_obstruction_input(dataset.image(capture))
            for capture in validation
        ]))
        validation_probabilities = torch.sigmoid(
            model(validation_images)
        ).numpy()
    validation_labels = np.asarray([
        float(capture.obstruction_label == "obstructed")
        for capture in validation
    ], dtype=np.float32)
    uncertainty = 0.05
    threshold, validation_metrics = select_safe_threshold(
        validation_probabilities,
        validation_labels,
        uncertainty=uncertainty,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.onnx")
    torch.onnx.export(
        model,
        torch.zeros((1, 3, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE)),
        str(temporary),
        input_names=["current"],
        output_names=["obstruction"],
        dynamic_axes={"current": {0: "batch"}},
        opset_version=17,
    )
    model_bytes = temporary.read_bytes()
    metadata: dict[str, object] = {
        "schema_version": MODEL_SCHEMA_VERSION,
        "input_size": MODEL_INPUT_SIZE,
        "input_channels": MODEL_CHANNELS,
        "threshold": threshold,
        "uncertainty": uncertainty,
        "epochs": epochs,
        "training_count": len(training),
        "validation_capture_ids": [capture.capture_id for capture in validation],
        "validation_metrics": validation_metrics,
        "device": device_name,
        "onnx_sha256": hashlib.sha256(model_bytes).hexdigest(),
    }
    temporary_metadata = output.with_suffix(".tmp.json")
    temporary_metadata.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    temporary.replace(output)
    temporary_metadata.replace(output.with_suffix(".json"))
    if gameplay_holdout:
        report_holdout(dataset, "obstruction", output, test_ids)
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("vision-data/obstruction-detection"),
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--device", choices=("directml", "cpu"), default="directml")
    parser.add_argument("--gameplay-holdout", action="store_true")
    arguments = parser.parse_args()
    print(json.dumps(train(
        arguments.dataset,
        arguments.output,
        epochs=arguments.epochs,
        device_name=arguments.device,
        gameplay_holdout=arguments.gameplay_holdout,
    ), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
