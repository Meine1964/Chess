"""Train and export the proof-of-concept hand detector on DirectML."""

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

from src.chess_camera.hand_ai import (
    DEFAULT_MODEL_PATH,
    MODEL_CHANNELS,
    MODEL_INPUT_SIZE,
    MODEL_SCHEMA_VERSION,
    binary_metrics,
    choose_validation_sessions,
    prepare_hand_input,
    select_threshold,
)
from src.chess_camera.vision_data import StoredSample, VisionDataset


class HandDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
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
            record.sample_id, roles=("current", "current_valid"),
        )
        array = prepare_hand_input(
            images["current"], images["current_valid"],
        )
        tensor = torch.from_numpy(array)
        if self.augment:
            if torch.rand(()) < 0.5:
                tensor = torch.flip(tensor, (2,))
            if torch.rand(()) < 0.5:
                tensor = torch.flip(tensor, (1,))
            brightness = 0.85 + 0.30 * torch.rand(())
            tensor = torch.cat((
                torch.clamp(tensor[:3] * brightness, 0.0, 1.0),
                tensor[3:],
            ))
        target = torch.tensor(
            1.0 if record.label == "crossing" else 0.0,
            dtype=torch.float32,
        )
        return tensor, target


class TinyHandNet(nn.Module):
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
        return self.classifier(self.features(inputs).flatten(1)).squeeze(1)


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
        record for record in dataset.records(training_only=True)
        if record.kind == "hand" and record.reviewed
        and record.label in ("clear", "crossing")
    ]
    validation_sessions = choose_validation_sessions([
        (record.session_id, record.label) for record in records
    ])
    training = [
        record for record in records
        if record.session_id not in validation_sessions
    ]
    validation = [
        record for record in records
        if record.session_id in validation_sessions
    ]
    device = torch_directml.device()
    model = TinyHandNet().to(device)
    crossing = sum(record.label == "crossing" for record in training)
    clear = len(training) - crossing
    loss_function = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(clear / max(1, crossing), device=device),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    generator = torch.Generator().manual_seed(seed)
    training_loader = DataLoader(
        HandDataset(dataset, training, augment=True),
        batch_size=16,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    validation_loader = DataLoader(
        HandDataset(dataset, validation, augment=False),
        batch_size=16,
        shuffle=False,
        num_workers=0,
    )
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for inputs, targets in training_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs.to(device))
            loss = loss_function(logits, targets.to(device))
            loss.backward()
            optimizer.step()
            running_loss += float(loss.detach().cpu()) * len(targets)
        print(
            f"epoch {epoch + 1:02d}/{epochs}: "
            f"loss={running_loss / len(training):.4f}"
        )
    labels, probabilities = _probabilities(
        model, validation_loader, device,
    )
    threshold, metrics = select_threshold(labels, probabilities)
    model = model.cpu().eval()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_model = output.with_suffix(".onnx.tmp")
    temporary_metadata = output.with_suffix(".json.tmp")
    metadata_path = output.with_suffix(".json")
    try:
        torch.onnx.export(
            model,
            torch.zeros((1, MODEL_CHANNELS, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE)),
            temporary_model,
            input_names=["input"],
            output_names=["logit"],
            opset_version=17,
            dynamic_axes={"input": {0: "batch"}, "logit": {0: "batch"}},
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
            "training_clear": clear,
            "training_crossing": crossing,
            "validation_clear": labels.count(0),
            "validation_crossing": labels.count(1),
            "validation_sessions": sorted(validation_sessions),
            "threshold": threshold,
            "edge_case_logit_margin": 1.5,
            "metrics": asdict(metrics),
            "onnx_sha256": hashlib.sha256(model_bytes).hexdigest(),
        }
        temporary_metadata.write_text(
            json.dumps(metadata, indent=2), encoding="utf-8",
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
        default=Path("vision-data/hand-detection"),
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--epochs", type=int, default=50)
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
