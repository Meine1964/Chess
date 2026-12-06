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
from src.chess_camera.occupancy_ai import (
    MODEL_CHANNELS,
    MODEL_INPUT_SIZE,
    choose_occupancy_validation_groups,
    prepare_occupancy_input,
)
from src.chess_camera.piece_colour_ai import (
    DEFAULT_MODEL_PATH,
    MODEL_SCHEMA_VERSION,
    PieceColourAiModel,
    PieceColourMetrics,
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


def choose_historical_piece_colour_validation_ids(
    records: Sequence[StoredSample],
) -> frozenset[str]:
    if not records:
        raise ValueError("No eligible piece-colour samples are available.")
    oldest_day = min(record.local_capture_day for record in records)
    historical = [
        record
        for record in records
        if record.local_capture_day == oldest_day
    ]
    validation_sessions = choose_occupancy_validation_groups(
        [
            (
                record.session_id,
                (
                    "occupied"
                    if record.metadata["piece_colour"] == "white"
                    else "empty"
                ),
            )
            for record in historical
        ],
        len(records) * 0.20,
    )
    validation_ids = frozenset(
        record.sample_id
        for record in historical
        if record.session_id in validation_sessions
    )
    training_colours = {
        record.metadata["piece_colour"]
        for record in records
        if record.sample_id not in validation_ids
    }
    if training_colours != {"white", "black"}:
        raise ValueError(
            "Piece-colour training split must contain both colours."
        )
    return validation_ids


def candidate_preserves_deployed_piece_colour_quality(
    candidate: PieceColourMetrics,
    deployed: PieceColourMetrics,
) -> bool:
    return (
        candidate.balanced_accuracy >= deployed.balanced_accuracy - 0.02
        and candidate.classified_accuracy
        >= deployed.classified_accuracy - 0.02
        and candidate.coverage >= deployed.coverage - 0.02
    )


def evaluate_deployed_piece_colour_model(
    dataset: VisionDataset,
    records: Sequence[StoredSample],
    path: Path,
) -> PieceColourMetrics | None:
    if not path.is_file():
        return None
    try:
        model = PieceColourAiModel(path)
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
            1 if record.metadata["piece_colour"] == "white" else 0
            for record in batch
        )
    return piece_colour_metrics(
        labels,
        probabilities,
        model.confidence_threshold,
    )


def train(
    dataset_root: Path,
    output: Path,
    *,
    epochs: int,
    seed: int,
    architecture: VisionArchitecture = "baseline",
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
    print(f"Eligible reviewed samples: {len(records)}.", flush=True)
    validation_ids = dataset.training_partition_ids(
        "piece-colour",
        "validation",
    )
    if validation_ids:
        print(
            f"Reusing {len(validation_ids)} fixed historical validation samples.",
            flush=True,
        )
    else:
        validation_ids = dataset.freeze_training_partition(
            "piece-colour",
            "validation",
            choose_historical_piece_colour_validation_ids(records),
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
        record for record in records
        if record.sample_id not in validation_ids
    ]
    validation = [
        record for record in records
        if record.sample_id in validation_ids
    ]
    if {
        record.metadata["piece_colour"] for record in training
    } != {"white", "black"}:
        raise ValueError(
            "Piece-colour training split must contain both colours."
        )
    if {
        record.metadata["piece_colour"] for record in validation
    } != {"white", "black"}:
        raise ValueError(
            "Fixed piece-colour validation split must contain both colours."
        )
    print(
        "Persistent adaptive split: "
        f"training={len(training)}, validation={len(validation)} samples.",
        flush=True,
    )
    deployed_metrics = evaluate_deployed_piece_colour_model(
        dataset,
        validation,
        output,
    )
    if deployed_metrics is not None:
        print(
            "Deployed model on fixed validation: "
            f"balanced_accuracy={deployed_metrics.balanced_accuracy:.2%}, "
            f"classified_accuracy={deployed_metrics.classified_accuracy:.2%}, "
            f"coverage={deployed_metrics.coverage:.2%}.",
            flush=True,
        )
    device = torch_directml.device()
    model = BinaryVisionNet(MODEL_CHANNELS, architecture).to(device)
    model_parameters = parameter_count(model)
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
    print(
        "Validation complete; "
        f"selected threshold={threshold:.2%}, "
        f"balanced_accuracy={validation_metrics.balanced_accuracy:.2%}, "
        f"classified_accuracy={validation_metrics.classified_accuracy:.2%}, "
        f"coverage={validation_metrics.coverage:.2%}.",
        flush=True,
    )
    if (
        deployed_metrics is not None
        and not candidate_preserves_deployed_piece_colour_quality(
            validation_metrics,
            deployed_metrics,
        )
    ):
        raise ValueError(
            "Candidate rejected: fixed-validation piece-colour quality "
            "regressed "
            f"(candidate balanced accuracy "
            f"{validation_metrics.balanced_accuracy:.2%}, deployed "
            f"{deployed_metrics.balanced_accuracy:.2%}; candidate "
            f"classified accuracy "
            f"{validation_metrics.classified_accuracy:.2%}, deployed "
            f"{deployed_metrics.classified_accuracy:.2%}; candidate "
            f"coverage {validation_metrics.coverage:.2%}, deployed "
            f"{deployed_metrics.coverage:.2%})."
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
            "architecture": architecture,
            "parameter_count": model_parameters,
            "epochs": epochs,
            "seed": seed,
            "training_samples": len(training),
            "validation_samples": len(validation),
            "test_samples": 0,
            "training_black": black,
            "training_white": white,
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
            "confidence_threshold": threshold,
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
