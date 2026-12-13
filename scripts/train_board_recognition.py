"""Train and export the whole-board occupancy and colour model."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from scripts.directml_training import DirectmlAdam, WholeBoardVisionNet
from scripts.gameplay_holdout import report_holdout, reserve_holdout
from src.chess_camera.board_recognition import (
    DEFAULT_MODEL_PATH,
    MODEL_CHANNELS,
    MODEL_INPUT_SIZE,
    MODEL_SCHEMA_VERSION,
    prepare_board_input,
)
from src.chess_camera.whole_board_data import (
    StoredCapture,
    WholeBoardDataset,
    parse_fen_piece_placement,
)


class BoardDataset(
    Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]
):
    def __init__(
        self,
        rows: Sequence[
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ],
    ) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        image, occupancy, colour, mask = self.rows[index]
        return tuple(
            torch.from_numpy(value)
            for value in (image, occupancy, colour, mask)
        )  # type: ignore[return-value]


def prepare_records(
    dataset: WholeBoardDataset,
    captures: Sequence[StoredCapture],
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    prepared = []
    for capture in captures:
        if capture.task != "board" or capture.fen_piece_placement is None:
            continue
        if capture.verification_status not in ("partially_verified", "verified"):
            continue
        prepared.append((
            prepare_board_input(dataset.image(capture)),
            *board_targets(capture),
        ))
    return prepared


def board_targets(
    capture: StoredCapture,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if capture.fen_piece_placement is None:
        raise ValueError(f"Board capture {capture.capture_id} has no position label.")
    position = parse_fen_piece_placement(capture.fen_piece_placement)
    occupancy = np.zeros((1, 8, 8), np.float32)
    colour = np.zeros((1, 8, 8), np.float32)
    for (row, column), piece in position.items():
        occupancy[0, row, column] = 1.0
        colour[0, row, column] = float(piece.isupper())
    return occupancy, colour, np.asarray(capture.training_mask, np.float32).reshape(1, 8, 8)


def board_loss(
    occupancy_logits: torch.Tensor,
    colour_logits: torch.Tensor,
    occupancy_targets: torch.Tensor,
    colour_targets: torch.Tensor,
    training_mask: torch.Tensor,
    *,
    colour_weight: float,
) -> torch.Tensor:
    # Binary cross-entropy via softplus avoids DirectML's log-sigmoid CPU fallback.
    occupancy_values = nn.functional.softplus(
        torch.where(occupancy_targets == 1, -occupancy_logits, occupancy_logits)
    )
    occupancy_loss = (
        (occupancy_values * training_mask).sum()
        / training_mask.sum().clamp_min(1.0)
    )
    colour_mask = training_mask * occupancy_targets
    colour_values = nn.functional.softplus(
        torch.where(colour_targets == 1, -colour_logits, colour_logits)
    )
    colour_loss = (
        (colour_values * colour_mask).sum()
        / colour_mask.sum().clamp_min(1.0)
    )
    return occupancy_loss + colour_weight * colour_loss


def _validation_sessions(captures: Sequence[StoredCapture]) -> frozenset[str]:
    sessions = sorted({capture.session_id for capture in captures})
    if len(sessions) < 2:
        raise ValueError("Training requires at least two capture sessions.")
    count = max(1, round(len(sessions) * 0.2))
    return frozenset(sessions[:count])


def _partition_captures(
    dataset: WholeBoardDataset,
) -> tuple[list[StoredCapture], list[StoredCapture]]:
    captures = dataset.non_test_captures("board")
    eligible = [
        capture for capture in captures
        if capture.verification_status in ("partially_verified", "verified")
        and any(capture.training_mask)
    ]
    validation_ids = dataset.partition_ids("board", "validation")
    if validation_ids:
        validation_sessions = {
            capture.session_id for capture in captures
            if capture.capture_id in validation_ids
        }
    else:
        validation_sessions = _validation_sessions(eligible)
        validation_ids = dataset.freeze_partition("board", "validation", [
            capture.capture_id for capture in eligible
            if capture.session_id in validation_sessions
        ])
    return (
        [capture for capture in eligible if capture.session_id not in validation_sessions],
        [capture for capture in eligible if capture.capture_id in validation_ids],
    )


def select_binary_threshold(
    probabilities: np.ndarray,
    targets: np.ndarray,
) -> tuple[float, float]:
    if probabilities.size == 0 or probabilities.shape != targets.shape:
        raise ValueError("Threshold selection requires matching observations.")
    best_threshold = 0.5
    best_score = -1.0
    for threshold in np.linspace(0.1, 0.9, 81):
        prediction = probabilities >= threshold
        positive = targets == 1
        negative = ~positive
        sensitivity = (
            float(np.mean(prediction[positive])) if np.any(positive) else 1.0
        )
        specificity = (
            float(np.mean(~prediction[negative])) if np.any(negative) else 1.0
        )
        score = (sensitivity + specificity) / 2.0
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold, best_score


def evaluate(
    model: WholeBoardVisionNet,
    records: Sequence[
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ],
) -> dict[str, float]:
    occupancy_probabilities: list[np.ndarray] = []
    colour_probabilities: list[np.ndarray] = []
    occupancy_targets: list[np.ndarray] = []
    colour_targets: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    with torch.no_grad():
        for image, occupancy, colour, mask in records:
            occupancy_logits, colour_logits = model(
                torch.from_numpy(image[None, ...])
            )
            occupancy_probabilities.append(
                torch.sigmoid(occupancy_logits)[0].numpy()
            )
            colour_probabilities.append(
                torch.sigmoid(colour_logits)[0].numpy()
            )
            occupancy_targets.append(occupancy)
            colour_targets.append(colour)
            masks.append(mask.astype(bool))
    occupancy_probability = np.stack(occupancy_probabilities)
    colour_probability = np.stack(colour_probabilities)
    occupancy_target = np.stack(occupancy_targets)
    colour_target = np.stack(colour_targets)
    trusted = np.stack(masks)
    threshold, balanced_accuracy = select_binary_threshold(
        occupancy_probability[trusted],
        occupancy_target[trusted],
    )
    occupancy_correct = (
        (occupancy_probability >= threshold) == occupancy_target.astype(bool)
    )
    occupancy_accuracy = float(np.mean(occupancy_correct[trusted]))
    board_correct = np.all(occupancy_correct | ~trusted, axis=(1, 2, 3))

    trusted_occupied = trusted & occupancy_target.astype(bool)
    colour_threshold = 0.8
    colour_accuracy = 1.0
    colour_coverage = 0.0
    if np.any(trusted_occupied):
        for candidate in np.linspace(0.95, 0.5, 46):
            confident = trusted_occupied & (
                (colour_probability >= candidate)
                | (colour_probability <= 1.0 - candidate)
            )
            if not np.any(confident):
                continue
            correct = (
                (colour_probability >= 0.5)
                == colour_target.astype(bool)
            )
            accuracy = float(np.mean(correct[confident]))
            if accuracy >= 0.98:
                colour_threshold = float(candidate)
                colour_accuracy = accuracy
                colour_coverage = float(
                    np.count_nonzero(confident)
                    / np.count_nonzero(trusted_occupied)
                )
    return {
        "occupancy_threshold": threshold,
        "occupancy_balanced_accuracy": balanced_accuracy,
        "occupancy_accuracy": occupancy_accuracy,
        "complete_board_accuracy": float(np.mean(board_correct)),
        "colour_confidence_threshold": colour_threshold,
        "colour_accuracy": colour_accuracy,
        "colour_coverage": colour_coverage,
    }


def train(
    dataset_root: Path,
    output: Path = DEFAULT_MODEL_PATH,
    *,
    epochs: int = 20,
    batch_size: int = 4,
    learning_rate: float = 0.001,
    colour_weight: float = 1.0,
    seed: int = 17,
    device_name: str = "directml",
    gameplay_holdout: bool = False,
) -> dict[str, object]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    dataset = WholeBoardDataset(dataset_root)
    training_captures, validation_captures = _partition_captures(dataset)
    if gameplay_holdout and reserve_holdout(dataset, "board", training_captures):
        training_captures, validation_captures = _partition_captures(dataset)
    test_ids = dataset.partition_ids("board", "test") if gameplay_holdout else frozenset()
    training = prepare_records(
        dataset,
        training_captures,
    )
    validation = prepare_records(dataset, validation_captures)
    if not training or not validation:
        raise ValueError("Training and validation both require eligible captures.")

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

    model = WholeBoardVisionNet().to(device)
    optimizer = DirectmlAdam(
        list(model.parameters()),
        learning_rate=learning_rate,
    )
    loader = DataLoader(
        BoardDataset(training),
        batch_size=batch_size,
        shuffle=True,
    )
    model.train()
    for epoch in range(epochs):
        for images, occupancy, colour, mask in loader:
            images = images.to(device)
            occupancy = occupancy.to(device)
            colour = colour.to(device)
            mask = mask.to(device)
            optimizer.zero_grad()
            occupancy_logits, colour_logits = model(images)
            loss = board_loss(
                occupancy_logits,
                colour_logits,
                occupancy,
                colour,
                mask,
                colour_weight=colour_weight,
            )
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch + 1}/{epochs} complete.", file=sys.stderr, flush=True)

    print("Validating and exporting the model...", file=sys.stderr, flush=True)
    model = model.to("cpu").eval()
    validation_metrics = evaluate(model, validation)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.onnx")
    torch.onnx.export(
        model,
        torch.zeros((1, 3, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE)),
        str(temporary),
        input_names=["board"],
        output_names=["occupancy", "white"],
        dynamic_axes={"board": {0: "batch"}},
        opset_version=17,
    )
    model_bytes = temporary.read_bytes()
    metadata: dict[str, object] = {
        "schema_version": MODEL_SCHEMA_VERSION,
        "input_size": MODEL_INPUT_SIZE,
        "input_channels": MODEL_CHANNELS,
        "output_order": ["occupancy", "white"],
        "square_order": "a8-h8,...,a1-h1",
        "occupancy_threshold": validation_metrics["occupancy_threshold"],
        "occupancy_uncertainty": 0.05,
        "colour_confidence_threshold": validation_metrics[
            "colour_confidence_threshold"
        ],
        "colour_weight": colour_weight,
        "seed": seed,
        "epochs": epochs,
        "training_count": len(training),
        "validation_count": len(validation),
        "validation_capture_ids": [capture.capture_id for capture in validation_captures],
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
        report_holdout(dataset, "board", output, test_ids)
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("vision-data/board-recognition"),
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
