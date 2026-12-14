"""Train a single managed Board Recognition run without benchmarking or approving it."""

import argparse
from pathlib import Path

from scripts.board_architecture_models import DESIGNS, export_artifact
from scripts.experiment_board_architectures import (
    COLOUR_CONFIDENCE,
    EXTENDED_PATIENCE,
    JITTER,
    PILOT_SEED,
    _train,
)
from scripts.experiment_board_augmentation import _directml_gpu, snapshot, split
from scripts.prepare_board_pilot_benchmark import prepare_validation_benchmark
from src.chess_camera.board_evaluation import EXTENDED_CANDIDATES, EXTENDED_MAX_EPOCHS
from src.chess_camera.board_model_library import BoardRun, family_for, import_legacy, write_record


def train(directory: Path, source: Path) -> None:
    run = BoardRun.open(directory)
    if run.record.get("status") != "pending":
        raise ValueError(f"Create a new run instead of overwriting {directory.name}.")
    family = family_for(run.candidate)
    design = next(design for design in DESIGNS if design == family)
    arm = run.candidate.rsplit("-", 1)[1]
    extended = run.candidate in EXTENDED_CANDIDATES
    max_epochs = EXTENDED_MAX_EPOCHS if extended else 40
    batch_size = 4
    try:
        device, adapter = _directml_gpu()
        write_record(directory / "run.json", {**run.record, "status": "training"})
        print(f"Freezing the dataset for {run.candidate} on {adapter}.", flush=True)
        dataset = snapshot(source.resolve(), directory / "dataset")
        training, validation, partitions = split(dataset, 2)
        checkpoints = directory / "checkpoints"
        checkpoints.mkdir()
        validation_ids = [capture.capture_id for capture in validation]
        model, result = _train(
            dataset, training, validation, device, design, arm, PILOT_SEED, batch_size,
            max_epochs, EXTENDED_PATIENCE, checkpoints, extended=extended,
        )
        selected = result["selected"]
        print("Exporting the selected checkpoint and preparing the benchmark inputs.", flush=True)
        run.artifact.parent.mkdir()
        export_artifact(
            model, design, run.artifact, seed=PILOT_SEED, epoch=selected["epoch"],
            training_count=len(training), validation_ids=validation_ids,
            validation_metrics=selected["clean"]["overall"], device_name=adapter,
        )
        prepare_validation_benchmark(
            directory, dataset, validation, version="managed-development-canonical-v1",
            seed=PILOT_SEED, colour_confidence=COLOUR_CONFIDENCE,
        )
        write_record(directory / "training.json", {
            **result, "dataset_id": dataset.identity, "partitions": partitions,
            "training_capture_ids": [capture.capture_id for capture in training],
            "validation_capture_ids": validation_ids, "seed": PILOT_SEED,
            "batch_size": batch_size, "max_epochs": max_epochs, "patience": EXTENDED_PATIENCE,
            "jitter": JITTER if arm == "mild" else None, "device": adapter,
        })
        elapsed = result["training_and_validation_seconds"]
        completed_epochs = len(result["learning_curve"])
        write_record(directory / "run.json", {
            **run.record, "status": "trained", "selected_epoch": selected["epoch"],
            "completed_epochs": completed_epochs, "training_seconds": elapsed,
        })
        print(
            f"Completed {completed_epochs} epochs; exported checkpoint from epoch {selected['epoch']}. "
            f"Training and validation took {elapsed:.1f} seconds.", flush=True,
        )
    except Exception as error:
        write_record(directory / "run.json", {**run.record, "status": "failed", "error": str(error)})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--run", type=Path)
    modes.add_argument("--library", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--import-workspace", type=Path)
    args = parser.parse_args()
    if args.run is not None and args.dataset is not None:
        train(args.run.resolve(), args.dataset)
    elif args.library is not None and args.import_workspace is not None:
        import_legacy(args.library.resolve(), args.import_workspace.resolve())
    else:
        parser.error("Use --run with --dataset, or --library with --import-workspace.")
