"""Train and export the proof-of-concept occupancy detector on DirectML."""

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
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from scripts.directml_training import (
    VISION_ARCHITECTURES,
    BinaryVisionNet,
    DirectmlAdam,
    VisionArchitecture,
    parameter_count,
)
from src.chess_camera.occupancy_ai import (
    DEFAULT_MODEL_PATH,
    MODEL_CHANNELS,
    MODEL_INPUT_SIZE,
    MODEL_SCHEMA_VERSION,
    OccupancyAiModel,
    OccupancyMetrics,
    choose_occupancy_validation_groups,
    occupancy_metrics,
    prepare_occupancy_input,
    select_occupancy_threshold,
)
from src.chess_camera.vision_data import StoredSample, VisionDataset


class OccupancyDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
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
            1.0 if record.label == "occupied" else 0.0,
            dtype=torch.float32,
        )
        return self.prepared[record.sample_id], target


def prepare_occupancy_samples(
    dataset: VisionDataset,
    records: Sequence[StoredSample],
) -> dict[str, torch.Tensor]:
    total = len(records)
    interval = max(1, total // 20)
    prepared: dict[str, torch.Tensor] = {}
    print(
        f"Preparing {total} verified occupancy samples once...",
        flush=True,
    )
    started = perf_counter()
    for index, record in enumerate(records, start=1):
        images = dataset.images(
            record.sample_id,
            roles=("crop", "valid"),
        )
        values = prepare_occupancy_input(
            images["crop"],
            images["valid"],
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


def _augment_occupancy_batch(inputs: torch.Tensor) -> torch.Tensor:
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
    brightness = 0.80 + 0.40 * torch.rand(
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
            logits = model(_device_inputs(inputs, device))
            probabilities.extend(
                torch.sigmoid(logits).cpu().numpy().tolist()
            )
            labels.extend(targets.to(torch.int64).numpy().tolist())
    return labels, probabilities


def choose_historical_validation_ids(
    records: Sequence[StoredSample],
) -> frozenset[str]:
    if not records:
        raise ValueError("No eligible occupancy samples are available.")
    oldest_day = min(record.local_capture_day for record in records)
    historical = [
        record
        for record in records
        if record.local_capture_day == oldest_day
    ]
    validation_sessions = choose_occupancy_validation_groups(
        [
            (record.session_id, record.label)
            for record in historical
        ],
        len(records) * 0.20,
    )
    validation_ids = frozenset(
        record.sample_id
        for record in historical
        if record.session_id in validation_sessions
    )
    training_labels = {
        record.label
        for record in records
        if record.sample_id not in validation_ids
    }
    if len(training_labels) < 2:
        raise ValueError("Training split must contain both occupancy classes.")
    return validation_ids


def candidate_preserves_deployed_quality(
    candidate: OccupancyMetrics,
    deployed: OccupancyMetrics,
) -> bool:
    return (
        candidate.balanced_accuracy >= deployed.balanced_accuracy - 0.02
        and candidate.false_occupied_rate
        <= deployed.false_occupied_rate + 0.02
    )


def evaluate_deployed_model(
    dataset: VisionDataset,
    records: Sequence[StoredSample],
    path: Path,
) -> OccupancyMetrics | None:
    if not path.is_file():
        return None
    try:
        model = OccupancyAiModel(path)
    except ValueError as error:
        print(
            f"Deployed-model quality comparison unavailable: {error}",
            flush=True,
        )
        return None
    labels: list[int] = []
    probabilities: list[float] = []
    for offset in range(0, len(records), 32):
        batch = records[offset : offset + 32]
        inputs = []
        for record in batch:
            images = dataset.images(
                record.sample_id,
                roles=("crop", "valid"),
            )
            inputs.append((images["crop"], images["valid"]))
        probabilities.extend(model.predict_batch(inputs))
        labels.extend(
            1 if record.label == "occupied" else 0
            for record in batch
        )
    return occupancy_metrics(labels, probabilities, model.threshold)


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
        "Occupancy training requested: "
        f"architecture={architecture}, epochs={epochs}, seed={seed}.",
        flush=True,
    )
    print(f"Opening dataset: {dataset_root}", flush=True)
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
    print(
        f"Eligible reviewed samples: {len(records)}.",
        flush=True,
    )
    validation_ids = dataset.training_partition_ids(
        "occupancy",
        "validation",
    )
    if validation_ids:
        print(
            f"Reusing {len(validation_ids)} fixed historical validation samples.",
            flush=True,
        )
    else:
        validation_ids = dataset.freeze_training_partition(
            "occupancy",
            "validation",
            choose_historical_validation_ids(records),
        )
        print(
            f"Established {len(validation_ids)} fixed historical "
            "validation samples.",
            flush=True,
        )
    eligible_ids = {record.sample_id for record in records}
    unavailable_validation = validation_ids - eligible_ids
    if unavailable_validation:
        raise ValueError(
            f"{len(unavailable_validation)} fixed validation sample(s) "
            "are no longer eligible."
        )
    training = [
        record
        for record in records
        if record.sample_id not in validation_ids
    ]
    validation = [
        record
        for record in records
        if record.sample_id in validation_ids
    ]
    if {record.label for record in training} != {"empty", "occupied"}:
        raise ValueError("Training split must contain both occupancy classes.")
    if {record.label for record in validation} != {"empty", "occupied"}:
        raise ValueError(
            "Fixed validation split must contain both occupancy classes."
        )
    print(
        "Persistent adaptive split: "
        f"training={len(training)}, validation={len(validation)} samples.",
        flush=True,
    )
    deployed_metrics = evaluate_deployed_model(
        dataset,
        validation,
        output,
    )
    if deployed_metrics is not None:
        print(
            "Deployed model on fixed validation: "
            f"balanced_accuracy={deployed_metrics.balanced_accuracy:.2%}, "
            f"false_occupied={deployed_metrics.false_occupied_rate:.2%}.",
            flush=True,
        )
    prepared = prepare_occupancy_samples(dataset, records)
    print("Initializing DirectML model and optimizer...", flush=True)
    device = torch_directml.device()
    model = BinaryVisionNet(MODEL_CHANNELS, architecture).to(device)
    model_parameters = parameter_count(model)
    occupied = sum(record.label == "occupied" for record in training)
    empty = len(training) - occupied
    positive_weight = torch.tensor(
        empty / max(1, occupied),
        device=device,
    )
    optimizer = DirectmlAdam(
        list(model.parameters()),
        learning_rate=0.001,
    )
    generator = torch.Generator().manual_seed(seed)
    training_loader = DataLoader(
        OccupancyDataset(prepared, training),
        batch_size=32,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    validation_loader = DataLoader(
        OccupancyDataset(prepared, validation),
        batch_size=32,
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
            augmented = _augment_occupancy_batch(inputs)
            logits = model(augmented.to(device))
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
    validation_labels, validation_probabilities = _probabilities(
        model,
        validation_loader,
        device,
    )
    threshold, validation_metrics = select_occupancy_threshold(
        validation_labels,
        validation_probabilities,
    )
    print(
        "Validation complete; "
        f"selected threshold={threshold:.2%}, "
        f"balanced_accuracy={validation_metrics.balanced_accuracy:.2%}, "
        f"false_occupied={validation_metrics.false_occupied_rate:.2%}.",
        flush=True,
    )
    if (
        deployed_metrics is not None
        and not candidate_preserves_deployed_quality(
            validation_metrics,
            deployed_metrics,
        )
    ):
        raise ValueError(
            "Candidate rejected: fixed-validation quality regressed "
            f"(candidate balanced accuracy "
            f"{validation_metrics.balanced_accuracy:.2%}, deployed "
            f"{deployed_metrics.balanced_accuracy:.2%}; candidate "
            f"false occupied {validation_metrics.false_occupied_rate:.2%}, "
            f"deployed {deployed_metrics.false_occupied_rate:.2%})."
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
            "architecture": architecture,
            "parameter_count": model_parameters,
            "epochs": epochs,
            "seed": seed,
            "training_samples": len(training),
            "validation_samples": len(validation),
            "test_samples": 0,
            "training_empty": empty,
            "training_occupied": occupied,
            "validation_empty": validation_labels.count(0),
            "validation_occupied": validation_labels.count(1),
            "test_empty": 0,
            "test_occupied": 0,
            "partition_strategy": "fixed-historical-validation",
            "training_days": sorted({
                record.local_capture_day for record in training
            }),
            "validation_days": sorted({
                record.local_capture_day for record in validation
            }),
            "test_days": [],
            "validation_sessions": sorted({
                record.session_id for record in validation
            }),
            "training_sample_ids": sorted(
                record.sample_id for record in training
            ),
            "validation_sample_ids": sorted(validation_ids),
            "threshold": threshold,
            "validation_metrics": asdict(validation_metrics),
            "test_metrics": None,
            "deployed_validation_metrics": (
                asdict(deployed_metrics)
                if deployed_metrics is not None
                else None
            ),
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
        default=Path("vision-data/piece-detection"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_MODEL_PATH,
    )
    parser.add_argument("--epochs", type=int, default=40)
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
