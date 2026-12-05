"""Train and export the proof-of-concept occupancy detector on DirectML."""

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
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from src.chess_camera.occupancy_ai import (
    DEFAULT_MODEL_PATH,
    MODEL_CHANNELS,
    MODEL_INPUT_SIZE,
    MODEL_SCHEMA_VERSION,
    choose_occupancy_session_splits,
    occupancy_metrics,
    prepare_occupancy_input,
    select_occupancy_threshold,
)
from src.chess_camera.vision_data import StoredSample, VisionDataset


class OccupancyDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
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
        target = torch.tensor(
            1.0 if record.label == "occupied" else 0.0,
            dtype=torch.float32,
        )
        return tensor, target


class TinyOccupancyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(MODEL_CHANNELS, 16, 5, stride=2, padding=2),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(
            self.features(inputs).flatten(1)
        ).squeeze(1)


def directml_weighted_binary_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    positive_weight: torch.Tensor,
) -> torch.Tensor:
    return (
        (torch.ones_like(targets) - targets) * F.softplus(logits)
        + positive_weight * targets * F.softplus(-logits)
    ).mean()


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
        and record.label in ("empty", "occupied")
    ]
    training_sessions, validation_sessions, test_sessions = (
        choose_occupancy_session_splits([
            (record.session_id, record.label) for record in records
        ])
    )
    training = [
        record
        for record in records
        if record.session_id in training_sessions
    ]
    validation = [
        record
        for record in records
        if record.session_id in validation_sessions
    ]
    test = [
        record
        for record in records
        if record.session_id in test_sessions
    ]
    device = torch_directml.device()
    model = TinyOccupancyNet().to(device)
    occupied = sum(record.label == "occupied" for record in training)
    empty = len(training) - occupied
    positive_weight = torch.tensor(
        empty / max(1, occupied),
        device=device,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    generator = torch.Generator().manual_seed(seed)
    training_loader = DataLoader(
        OccupancyDataset(dataset, training, augment=True),
        batch_size=32,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    validation_loader = DataLoader(
        OccupancyDataset(dataset, validation, augment=False),
        batch_size=32,
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        OccupancyDataset(dataset, test, augment=False),
        batch_size=32,
        shuffle=False,
        num_workers=0,
    )
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for inputs, targets in training_loader:
            optimizer.zero_grad(set_to_none=True)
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
        model,
        validation_loader,
        device,
    )
    threshold, validation_metrics = select_occupancy_threshold(
        validation_labels,
        validation_probabilities,
    )
    test_labels, test_probabilities = _probabilities(
        model,
        test_loader,
        device,
    )
    test_metrics = occupancy_metrics(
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
            "training_empty": empty,
            "training_occupied": occupied,
            "validation_empty": validation_labels.count(0),
            "validation_occupied": validation_labels.count(1),
            "test_empty": test_labels.count(0),
            "test_occupied": test_labels.count(1),
            "training_sessions": sorted(training_sessions),
            "validation_sessions": sorted(validation_sessions),
            "test_sessions": sorted(test_sessions),
            "threshold": threshold,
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
