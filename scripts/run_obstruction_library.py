"""Train, evaluate, or import an Obstruction AI library run."""

import argparse
from pathlib import Path

from scripts.experiment_board_augmentation import snapshot
from scripts.experiment_obstruction_architectures import run as train_experiment
from scripts.experiment_obstruction_architectures import score_arms
from src.chess_camera.board_evaluation import _digest_artifact, _json
from src.chess_camera.board_model_library import write_record
from src.chess_camera.obstruction_ai import load_evaluated_obstruction_model
from src.chess_camera.obstruction_evaluation import load_obstruction_report
from src.chess_camera.obstruction_model_library import ObstructionRun, import_legacy
from src.chess_camera.whole_board_data import WholeBoardDataset


def train(run: ObstructionRun, source: Path) -> None:
    directory = run.directory
    if run.record.get("status") != "pending":
        raise ValueError(f"Create a new run instead of overwriting {directory.name}.")
    try:
        write_record(directory / "run.json", {**run.record, "status": "training"})
        print(f"Freezing the obstruction dataset for {run.candidate}.", flush=True)
        snapshot(source.resolve(), directory / "dataset")
        train_experiment(directory / "dataset", run.artifact.parent, candidate=run.candidate, train_only=True)
        training = _json(run.artifact.parent / "training.json")
        model = training["models"][run.candidate]
        digests = _digest_artifact(run.artifact)
        if digests is None or digests[0] != model["model_digest"]:
            raise ValueError("The exported obstruction model does not match the training record.")
        write_record(directory / "run.json", {
            **run.record, "status": "trained", "completed_epochs": model["completed_epochs"],
            "selected_epoch": model["selected_epoch"],
            "validation_loss": model["validation_metrics"].get("loss"),
            "training_seconds": model["training_seconds"], "metadata_digest": digests[1],
        })
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as error:
        write_record(directory / "run.json", {**run.record, "status": "failed", "error": str(error)})
        raise


def evaluate(run: ObstructionRun, source: Path) -> None:
    directory = run.directory
    if run.record.get("status") != "trained":
        raise ValueError("Complete training or import the model before evaluating it.")
    if (directory / "dataset").is_dir():
        dataset = WholeBoardDataset(directory / "dataset")
        training = _json(run.artifact.parent / "training.json")
        model_info = training.pop("models")[run.candidate]
        metadata_digest = run.record["metadata_digest"]
    else:
        dataset = WholeBoardDataset(source)
        training = load_obstruction_report(directory / "report.json")
        (model_info,) = training.pop("results")
        metadata_digest = model_info["metadata_digest"]
    digests = _digest_artifact(run.artifact)
    if digests is None or digests != (model_info["model_digest"], metadata_digest):
        raise ValueError("The obstruction artifact no longer matches its saved run.")
    model = load_evaluated_obstruction_model(run.artifact, digests[0])
    by_id = {capture.capture_id: capture for capture in dataset.captures("obstruction")}
    test_images = []
    labels = []
    for saved in training["split"]["test"]:
        capture = by_id.get(saved["capture_id"])
        if (
            capture is None or capture.verification_status != "verified"
            or capture.obstruction_label not in ("clear", "obstructed")
            or (capture.session_id, capture.obstruction_label, capture.image_sha256)
            != (saved["session"], saved["label"], saved["image_sha256"])
        ):
            raise ValueError(f"Held-out observation no longer matches the run: {saved['capture_id']}")
        test_images.append(dataset.image(capture))
        labels.append(int(capture.obstruction_label == "obstructed"))
    if set(labels) != {0, 1}:
        raise ValueError("The frozen obstruction test split must contain clear and obstructed images.")
    print(f"Benchmarking {run.candidate} on {len(labels)} held-out images.", flush=True)
    (result,) = score_arms(
        [(run.candidate, model, model_info.get("validation_metrics", {}))],
        test_images, labels, training["timing"]["frames_per_round"],
    )
    if _digest_artifact(run.artifact) != digests:
        raise ValueError("The obstruction artifact changed during evaluation.")
    write_record(directory / "report.json", {
        **training, "results": [{**result, "metadata_digest": digests[1],
                                 "training_seconds": run.record.get("training_seconds"),
                                 "completed_epochs": run.record.get("completed_epochs"),
                                 "selected_epoch": run.record.get("selected_epoch")}],
    })
    print(f"False clears: {result['false_clears']}/{result['obstructed_images']}; "
          f"false blocks: {result['false_blocks']}/{result['clear_images']}.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--train", type=Path)
    actions.add_argument("--evaluate", type=Path)
    actions.add_argument("--import-workspace", type=Path)
    parser.add_argument("--dataset", type=Path, default=Path("vision-data/obstruction-detection"))
    parser.add_argument("--library", type=Path)
    args = parser.parse_args()
    if args.train:
        train(ObstructionRun.open(args.train.resolve()), args.dataset)
    elif args.evaluate:
        evaluate(ObstructionRun.open(args.evaluate.resolve()), args.dataset)
    elif args.library is not None:
        import_legacy(args.library.resolve(), args.import_workspace.resolve())
    else:
        parser.error("--import-workspace requires --library.")


if __name__ == "__main__":
    main()
