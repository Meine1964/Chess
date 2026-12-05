"""Train and export the separate piece-colour detector on DirectML."""

import argparse
import hashlib
import json
import random
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

import numpy as np
import onnx
import torch
import torch_directml
from torch import nn
from torch.utils.data import DataLoader, Dataset

from scripts.train_occupancy_detector import (
    TinyOccupancyNet,
    directml_weighted_binary_cross_entropy,
)
from src.chess_camera.occupancy_ai import (
    MODEL_CHANNELS,
    MODEL_INPUT_SIZE,
    prepare_occupancy_input,
)
from src.chess_camera.piece_colour_ai import (
    DEFAULT_MODEL_PATH,
    MODEL_SCHEMA_VERSION,
    choose_piece_colour_session_splits,
    piece_colour_metrics,
    select_piece_colour_threshold,
)
from src.chess_camera.vision_data import StoredSample, VisionDataset


class PieceColourDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        dataset: VisionDataset,
        records: Sequence[StoredSample],
        *,
        augment: bool,
    ) -> None:
        self.dataset = dataset
        self.records = list(records)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        record = self.records[index]
        images = self.dataset.images(
            record.sample_id,
            roles=("crop", "valid"),
        )
        tensor = torch.from_numpy(
            prepare_occupancy_input(images["crop"], images["valid"])
        )
        if self.augment:
            if torch.rand(()) < 0.5:
                tensor = torch.flip(tensor, (2,))
            if torch.rand(()) < 0.5:
                tensor = torch.flip(tensor, (1,))
            brightness = 0.80 + 0.40 * torch.rand(())
            tensor = torch.cat((
                torch.clamp(tensor[:3] * brightness, 0.0, 1.0),
                tensor[3:],
            ))
        return tensor, torch.tensor(
            1.0 if record.metadata["piece_colour"] == "white" else 0.0,
            dtype=torch.float32,
        )


class DirectmlAdam:
    def __init__(
        self,
        parameters: Sequence[nn.Parameter],
        *,
        learning_rate: float,
    ) -> None:
        self.parameters = list(parameters)
        self.learning_rate = learning_rate
        self.step_count = 0
        self.first_moments = [
            torch.zeros_like(parameter)
            for parameter in self.parameters
        ]
        self.second_moments = [
            torch.zeros_like(parameter)
            for parameter in self.parameters
        ]

    def zero_grad(self) -> None:
        for parameter in self.parameters:
            parameter.grad = None

    def step(self) -> None:
        beta1 = 0.9
        beta2 = 0.999
        epsilon = 1e-8
        self.step_count += 1
        first_correction = 1.0 - beta1 ** self.step_count
        second_correction = 1.0 - beta2 ** self.step_count
        step_size = self.learning_rate / first_correction
        with torch.no_grad():
            for parameter, first, second in zip(
                self.parameters,
                self.first_moments,
                self.second_moments,
                strict=True,
            ):
                gradient = parameter.grad
                if gradient is None:
                    continue
                first.mul_(beta1).add_(gradient, alpha=1.0 - beta1)
                second.mul_(beta2).add_(
                    gradient * gradient,
                    alpha=1.0 - beta2,
                )
                denominator = (
                    second.sqrt() / second_correction ** 0.5
                ).add_(epsilon)
                parameter.addcdiv_(
                    first,
                    denominator,
                    value=-step_size,
                )


def _probabilities(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> tuple[list[int], list[float]]:
    labels: list[int] = []
    probabilities: list[float] = []
    model.eval()
    with torch.no_grad():
        for inputs, targets in loader:
            logits = model(inputs.to(device))
            probabilities.extend(
                torch.sigmoid(logits).cpu().numpy().tolist()
            )
            labels.extend(targets.to(torch.int64).numpy().tolist())
    return labels, probabilities


def train(
    dataset_root: Path,
    output: Path,
    *,
    epochs: int,
    seed: int,
) -> dict[str, object]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    dataset = VisionDataset(dataset_root)
    records = [
        record
        for record in dataset.records(training_only=True)
        if record.kind == "occupancy"
        and record.reviewed
        and record.label == "occupied"
        and record.metadata.get("piece_colour") in ("white", "black")
    ]
    training_sessions, validation_sessions, test_sessions = (
        choose_piece_colour_session_splits([
            (record.session_id, str(record.metadata["piece_colour"]))
            for record in records
        ])
    )
    training = [
        record for record in records
        if record.session_id in training_sessions
    ]
    validation = [
        record for record in records
        if record.session_id in validation_sessions
    ]
    test = [
        record for record in records
        if record.session_id in test_sessions
    ]
    device = torch_directml.device()
    model = TinyOccupancyNet().to(device)
    white = sum(
        record.metadata["piece_colour"] == "white"
        for record in training
    )
    black = len(training) - white
    positive_weight = torch.tensor(
        black / max(1, white),
        device=device,
    )
    optimizer = DirectmlAdam(
        list(model.parameters()),
        learning_rate=0.001,
    )
    generator = torch.Generator().manual_seed(seed)
    loaders = [
        DataLoader(
            PieceColourDataset(dataset, split, augment=augment),
            batch_size=32,
            shuffle=augment,
            generator=generator if augment else None,
            num_workers=0,
        )
        for split, augment in (
            (training, True),
            (validation, False),
            (test, False),
        )
    ]
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for inputs, targets in loaders[0]:
            optimizer.zero_grad()
            logits = model(inputs.to(device))
            loss = directml_weighted_binary_cross_entropy(
                logits,
                targets.to(device),
                positive_weight,
            )
            loss.backward()
            optimizer.step()
            running_loss += float(loss.detach().cpu()) * len(targets)
        print(
            f"epoch {epoch + 1:02d}/{epochs}: "
            f"loss={running_loss / len(training):.4f}"
        )
    validation_labels, validation_probabilities = _probabilities(
        model, loaders[1], device,
    )
    threshold, validation_metrics = select_piece_colour_threshold(
        validation_labels,
        validation_probabilities,
    )
    test_labels, test_probabilities = _probabilities(
        model, loaders[2], device,
    )
    test_metrics = piece_colour_metrics(
        test_labels,
        test_probabilities,
        threshold,
    )
    model = model.cpu().eval()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_model = output.with_suffix(".onnx.tmp")
    temporary_metadata = output.with_suffix(".json.tmp")
    metadata_path = output.with_suffix(".json")
    try:
        torch.onnx.export(
            model,
            torch.zeros(
                (1, MODEL_CHANNELS, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE)
            ),
            temporary_model,
            input_names=["input"],
            output_names=["logit"],
            opset_version=17,
            dynamic_axes={
                "input": {0: "batch"},
                "logit": {0: "batch"},
            },
        )
        exported = onnx.load(temporary_model)
        onnx.checker.check_model(exported)
        model_bytes = temporary_model.read_bytes()
        metadata: dict[str, object] = {
            "schema_version": MODEL_SCHEMA_VERSION,
            "dataset_identity": dataset.identity,
            "input_size": MODEL_INPUT_SIZE,
            "input_channels": MODEL_CHANNELS,
            "training_device": "DirectML",
            "epochs": epochs,
            "seed": seed,
            "training_samples": len(training),
            "validation_samples": len(validation),
            "test_samples": len(test),
            "training_black": black,
            "training_white": white,
            "training_sessions": sorted(training_sessions),
            "validation_sessions": sorted(validation_sessions),
            "test_sessions": sorted(test_sessions),
            "confidence_threshold": threshold,
            "validation_metrics": asdict(validation_metrics),
            "test_metrics": asdict(test_metrics),
            "onnx_sha256": hashlib.sha256(model_bytes).hexdigest(),
        }
        temporary_metadata.write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )
        temporary_model.replace(output)
        temporary_metadata.replace(metadata_path)
    finally:
        temporary_model.unlink(missing_ok=True)
        temporary_metadata.unlink(missing_ok=True)
    print(json.dumps(metadata, indent=2))
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("vision-data/piece-detection"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_MODEL_PATH,
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=1964)
    arguments = parser.parse_args()
    if arguments.epochs < 1:
        parser.error("--epochs must be positive")
    train(
        arguments.dataset,
        arguments.output,
        epochs=arguments.epochs,
        seed=arguments.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
