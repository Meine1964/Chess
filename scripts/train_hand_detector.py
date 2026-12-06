"""Train and export the proof-of-concept hand detector on DirectML."""

import argparse
import hashlib
import json
import random
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import Mapping, Sequence

import numpy as np
import onnx
import torch
import torch_directml
from torch import nn
from torch.utils.data import DataLoader, Dataset

from scripts.directml_training import (
    VISION_ARCHITECTURES,
    BinaryVisionNet,
    DirectmlAdam,
    VisionArchitecture,
    parameter_count,
)
from scripts.train_occupancy_detector import (
    directml_weighted_binary_cross_entropy,
)
from src.chess_camera.hand_ai import (
    DEFAULT_MODEL_PATH,
    MODEL_CHANNELS,
    MODEL_INPUT_SIZE,
    MODEL_SCHEMA_VERSION,
    binary_metrics,
    choose_validation_groups,
    prepare_hand_input,
    select_threshold,
)
from src.chess_camera.vision_data import StoredSample, VisionDataset


class HandDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        prepared: Mapping[str, torch.Tensor],
        records: Sequence[StoredSample],
    ) -> None:
        self.prepared = prepared
        self.records = list(records)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        record = self.records[index]
        target = torch.tensor(
            1.0 if record.label == "crossing" else 0.0,
            dtype=torch.float32,
        )
        return self.prepared[record.sample_id], target


def prepare_hand_samples(
    dataset: VisionDataset,
    records: Sequence[StoredSample],
) -> dict[str, torch.Tensor]:
    total = len(records)
    interval = max(1, total // 20)
    prepared: dict[str, torch.Tensor] = {}
    print(
        f"Preparing {total} verified hand samples once...",
        flush=True,
    )
    started = perf_counter()
    for index, record in enumerate(records, start=1):
        images = dataset.images(
            record.sample_id,
            roles=("current", "current_valid"),
        )
        values = prepare_hand_input(
            images["current"],
            images["current_valid"],
        )
        prepared[record.sample_id] = torch.from_numpy(
            np.rint(values * 255.0).astype(np.uint8)
        )
        if index == 1 or index % interval == 0 or index == total:
            print(
                f"  prepared {index}/{total} samples "
                f"({perf_counter() - started:.1f}s)",
                flush=True,
            )
    return prepared


def _augment_hand_batch(inputs: torch.Tensor) -> torch.Tensor:
    values = inputs.to(dtype=torch.float32).div_(255.0)
    horizontal = torch.rand(
        (len(values), 1, 1, 1),
    ) < 0.5
    vertical = torch.rand(
        (len(values), 1, 1, 1),
    ) < 0.5
    values = torch.where(
        horizontal,
        torch.flip(values, (3,)),
        values,
    )
    values = torch.where(
        vertical,
        torch.flip(values, (2,)),
        values,
    )
    brightness = 0.85 + 0.30 * torch.rand(
        (len(values), 1, 1, 1),
    )
    return torch.cat((
        torch.clamp(values[:, :3] * brightness, 0.0, 1.0),
        values[:, 3:],
    ), dim=1)


def _device_inputs(
    inputs: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    if inputs.dtype == torch.uint8:
        inputs = inputs.to(dtype=torch.float32).div_(255.0)
    return inputs.to(device)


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
            logits = model(_device_inputs(inputs, device))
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
    architecture: VisionArchitecture = "baseline",
) -> dict[str, object]:
    total_started = perf_counter()
    print(
        "Hand training requested: "
        f"architecture={architecture}, epochs={epochs}, seed={seed}.",
        flush=True,
    )
    print(f"Opening dataset: {dataset_root}", flush=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    dataset = VisionDataset(dataset_root)
    records = [
        record for record in dataset.records(training_only=True)
        if record.kind == "hand" and record.reviewed
        and record.label in ("clear", "crossing")
    ]
    print(
        f"Eligible reviewed samples: {len(records)}.",
        flush=True,
    )
    validation_days = choose_validation_groups([
        (record.local_capture_day, record.label) for record in records
    ])
    training = [
        record for record in records
        if record.local_capture_day not in validation_days
    ]
    validation = [
        record for record in records
        if record.local_capture_day in validation_days
    ]
    print(
        "Local capture-day-grouped split: "
        f"training={len(training)}, validation={len(validation)} samples.",
        flush=True,
    )
    prepared = prepare_hand_samples(dataset, records)
    print("Initializing DirectML model and optimizer...", flush=True)
    device = torch_directml.device()
    model = BinaryVisionNet(MODEL_CHANNELS, architecture).to(device)
    model_parameters = parameter_count(model)
    crossing = sum(record.label == "crossing" for record in training)
    clear = len(training) - crossing
    positive_weight = torch.tensor(
        clear / max(1, crossing),
        device=device,
    )
    optimizer = DirectmlAdam(
        list(model.parameters()),
        learning_rate=0.001,
    )
    generator = torch.Generator().manual_seed(seed)
    training_loader = DataLoader(
        HandDataset(prepared, training),
        batch_size=16,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    validation_loader = DataLoader(
        HandDataset(prepared, validation),
        batch_size=16,
        shuffle=False,
        num_workers=0,
    )
    print(
        f"DirectML ready; {len(training_loader)} training batches per epoch.",
        flush=True,
    )
    for epoch in range(epochs):
        epoch_started = perf_counter()
        print(
            f"epoch {epoch + 1:02d}/{epochs} started.",
            flush=True,
        )
        model.train()
        running_loss = 0.0
        batch_interval = max(1, len(training_loader) // 5)
        completed = 0
        for batch, (inputs, targets) in enumerate(
            training_loader,
            start=1,
        ):
            optimizer.zero_grad()
            logits = model(_augment_hand_batch(inputs).to(device))
            loss = directml_weighted_binary_cross_entropy(
                logits,
                targets.to(device),
                positive_weight,
            )
            loss.backward()
            optimizer.step()
            running_loss += float(loss.detach().cpu()) * len(targets)
            completed += len(targets)
            if (
                batch == 1
                or batch % batch_interval == 0
                or batch == len(training_loader)
            ):
                print(
                    f"  epoch {epoch + 1:02d}: batch "
                    f"{batch}/{len(training_loader)}, "
                    f"samples={completed}/{len(training)}, "
                    f"loss={running_loss / completed:.4f}",
                    flush=True,
                )
        print(
            f"epoch {epoch + 1:02d}/{epochs}: "
            f"loss={running_loss / len(training):.4f}, "
            f"elapsed={perf_counter() - epoch_started:.1f}s",
            flush=True,
        )
    print("Evaluating validation split...", flush=True)
    labels, probabilities = _probabilities(
        model, validation_loader, device,
    )
    threshold, metrics = select_threshold(labels, probabilities)
    print(
        f"Validation complete; selected threshold={threshold:.2%}.",
        flush=True,
    )
    print(f"Exporting ONNX model to {output}...", flush=True)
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
            "architecture": architecture,
            "parameter_count": model_parameters,
            "epochs": epochs,
            "seed": seed,
            "training_samples": len(training),
            "validation_samples": len(validation),
            "training_clear": clear,
            "training_crossing": crossing,
            "validation_clear": labels.count(0),
            "validation_crossing": labels.count(1),
            "validation_days": sorted(validation_days),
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
    print(
        f"Export complete; total elapsed "
        f"{perf_counter() - total_started:.1f}s.",
        flush=True,
    )
    print(json.dumps(metadata, indent=2), flush=True)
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
    parser.add_argument(
        "--architecture",
        choices=VISION_ARCHITECTURES,
        default="baseline",
    )
    arguments = parser.parse_args()
    if arguments.epochs < 1:
        parser.error("--epochs must be positive")
    train(
        arguments.dataset,
        arguments.output,
        epochs=arguments.epochs,
        seed=arguments.seed,
        architecture=arguments.architecture,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
