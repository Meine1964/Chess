"""Train and benchmark alternative vision-model architectures offline."""

import argparse
import csv
import json
import platform
import subprocess
import sys
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from typing import Any

import cv2
import numpy as np

from scripts.directml_training import (
    VISION_ARCHITECTURES,
    VisionArchitecture,
)

_TASKS = {
    "occupancy": {
        "module": "scripts.train_occupancy_detector",
        "dataset": Path("vision-data/piece-detection"),
        "epochs": 40,
        "batch_size": 64,
    },
    "piece-colour": {
        "module": "scripts.train_piece_colour_detector",
        "dataset": Path("vision-data/piece-detection"),
        "epochs": 40,
        "batch_size": 32,
    },
    "hand": {
        "module": "scripts.train_hand_detector",
        "dataset": Path("vision-data/hand-detection"),
        "epochs": 50,
        "batch_size": 1,
    },
}
_PROGRESS_NAME = "progress.json"
_PARTITION_GROUPING = {
    "occupancy": "fixed-historical-validation",
    "piece-colour": "fixed-historical-validation",
    "hand": "local-capture-day",
}


def _benchmark(
    model_path: Path,
    *,
    batch_size: int,
    warmups: int,
    repetitions: int,
) -> dict[str, float]:
    network = cv2.dnn.readNetFromONNX(str(model_path))
    inputs = np.random.default_rng(1964).random(
        (batch_size, 4, 128, 128),
        dtype=np.float32,
    )
    for _index in range(warmups):
        network.setInput(inputs)
        network.forward()
    durations: list[float] = []
    for _index in range(repetitions):
        started = perf_counter()
        network.setInput(inputs)
        network.forward()
        durations.append((perf_counter() - started) * 1000.0)
    return {
        "batch_size": float(batch_size),
        "median_ms": median(durations),
        "mean_ms": mean(durations),
        "minimum_ms": min(durations),
        "maximum_ms": max(durations),
    }


def _metric_summary(task: str, metadata: dict[str, Any]) -> dict[str, float]:
    if task == "hand":
        metrics = metadata["metrics"]
        return {
            "balanced_accuracy": float(metrics["balanced_accuracy"]),
            "false_positive_rate": float(metrics["false_block_rate"]),
            "false_negative_rate": float(metrics["false_clear_rate"]),
            "coverage": 1.0,
        }
    metrics = metadata["test_metrics"]
    if task == "occupancy":
        return {
            "balanced_accuracy": float(metrics["balanced_accuracy"]),
            "false_positive_rate": float(
                metrics["false_occupied_rate"]
            ),
            "false_negative_rate": float(metrics["false_empty_rate"]),
            "coverage": 1.0,
        }
    return {
        "balanced_accuracy": float(metrics["balanced_accuracy"]),
        "false_positive_rate": 1.0
        - float(metrics["classified_accuracy"]),
        "false_negative_rate": 1.0
        - float(metrics["balanced_accuracy"]),
        "coverage": float(metrics["coverage"]),
    }


def _write_reports(output: Path, rows: list[dict[str, Any]]) -> None:
    report = {
        "schema_version": 1,
        "python": sys.version,
        "platform": platform.platform(),
        "opencv": cv2.__version__,
        "architectures": list(VISION_ARCHITECTURES),
        "partition_grouping": _PARTITION_GROUPING,
        "results": rows,
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    csv_fields = (
        "task",
        "architecture",
        "parameter_count",
        "onnx_bytes",
        "training_seconds",
        "balanced_accuracy",
        "false_positive_rate",
        "false_negative_rate",
        "coverage",
        "batch_size",
        "median_ms",
        "mean_ms",
        "eligible_substitute",
    )
    with (output / "report.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(
            {field: row[field] for field in csv_fields}
            for row in rows
        )
    lines = [
        "# Vision model architecture comparison",
        "",
        (
            "| Task | Architecture | Parameters | ONNX KiB | "
            "Balanced accuracy | False positive | Coverage | "
            "CPU batch | Median ms | Substitute |"
        ),
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['task']} | {row['architecture']} | "
            f"{row['parameter_count']:,} | "
            f"{row['onnx_bytes'] / 1024.0:.1f} | "
            f"{row['balanced_accuracy']:.2%} | "
            f"{row['false_positive_rate']:.2%} | "
            f"{row['coverage']:.2%} | "
            f"{row['batch_size']} | {row['median_ms']:.3f} | "
            f"{'yes' if row['eligible_substitute'] else 'no'} |"
        )
    (output / "report.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def _update_eligibility(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        row["eligible_substitute"] = False
    for task in _TASKS:
        task_rows = [row for row in rows if row["task"] == task]
        baseline = next(
            (
                row
                for row in task_rows
                if row["architecture"] == "baseline"
            ),
            None,
        )
        if baseline is None:
            continue
        for row in task_rows:
            row["eligible_substitute"] = (
                row["architecture"] != "baseline"
                and row["balanced_accuracy"]
                >= baseline["balanced_accuracy"] - 0.02
                and row["false_positive_rate"]
                <= baseline["false_positive_rate"] + 0.02
                and row["median_ms"] < baseline["median_ms"]
                and row["training_seconds"]
                <= baseline["training_seconds"]
            )


def _comparison_configuration(
    architectures: tuple[VisionArchitecture, ...],
    *,
    seed: int,
    warmups: int,
    repetitions: int,
    epoch_overrides: dict[str, int],
) -> dict[str, Any]:
    return {
        "architectures": list(architectures),
        "partition_grouping": _PARTITION_GROUPING,
        "seed": seed,
        "warmups": warmups,
        "repetitions": repetitions,
        "epochs": epoch_overrides,
    }


def _load_progress(
    output: Path,
    configuration: dict[str, Any],
) -> list[dict[str, Any]]:
    path = output / _PROGRESS_NAME
    if not path.exists():
        return []
    progress = json.loads(path.read_text(encoding="utf-8"))
    if progress.get("configuration") != configuration:
        return []
    rows = list(progress.get("results", []))
    for row in rows:
        model_path = (
            output / str(row["task"]) / f"{row['architecture']}.onnx"
        )
        if not model_path.is_file():
            return []
    return rows


def _write_progress(
    output: Path,
    configuration: dict[str, Any],
    rows: list[dict[str, Any]],
) -> None:
    path = output / _PROGRESS_NAME
    temporary_path = path.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "configuration": configuration,
                "results": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    temporary_path.replace(path)


def compare(
    output: Path,
    architectures: tuple[VisionArchitecture, ...],
    *,
    seed: int,
    warmups: int,
    repetitions: int,
    epoch_overrides: dict[str, int],
) -> list[dict[str, Any]]:
    output.mkdir(parents=True, exist_ok=True)
    comparison_configuration = _comparison_configuration(
        architectures,
        seed=seed,
        warmups=warmups,
        repetitions=repetitions,
        epoch_overrides=epoch_overrides,
    )
    rows = _load_progress(output, comparison_configuration)
    completed = {
        (str(row["task"]), str(row["architecture"]))
        for row in rows
    }
    if rows:
        print(
            f"Resuming with {len(rows)} completed model(s).",
            flush=True,
        )
    for task, configuration in _TASKS.items():
        task_output = output / task
        task_output.mkdir(parents=True, exist_ok=True)
        for architecture in architectures:
            if (task, architecture) in completed:
                print(
                    f"Reusing {task} / {architecture}.",
                    flush=True,
                )
                continue
            model_path = task_output / f"{architecture}.onnx"
            epochs = epoch_overrides.get(
                task,
                int(configuration["epochs"]),
            )
            command = [
                sys.executable,
                "-m",
                str(configuration["module"]),
                "--dataset",
                str(configuration["dataset"]),
                "--output",
                str(model_path),
                "--epochs",
                str(epochs),
                "--seed",
                str(seed),
                "--architecture",
                architecture,
            ]
            print(
                f"Training {task} / {architecture} for {epochs} epochs...",
                flush=True,
            )
            baseline = next(
                (
                    row
                    for row in rows
                    if row["task"] == task
                    and row["architecture"] == "baseline"
                ),
                None,
            )
            timeout = (
                None
                if architecture == "baseline" or baseline is None
                else float(baseline["training_seconds"])
            )
            started = perf_counter()
            try:
                subprocess.run(
                    command,
                    check=True,
                    timeout=timeout,
                )
            except subprocess.TimeoutExpired as error:
                raise RuntimeError(
                    f"{task} / {architecture} exceeded the baseline "
                    f"training duration of {timeout:.1f} seconds"
                ) from error
            training_seconds = perf_counter() - started
            metadata = json.loads(
                model_path.with_suffix(".json").read_text(
                    encoding="utf-8"
                )
            )
            metrics = _metric_summary(task, metadata)
            timing = _benchmark(
                model_path,
                batch_size=int(configuration["batch_size"]),
                warmups=warmups,
                repetitions=repetitions,
            )
            rows.append({
                "task": task,
                "architecture": architecture,
                "parameter_count": int(metadata["parameter_count"]),
                "onnx_bytes": model_path.stat().st_size,
                "training_seconds": training_seconds,
                **metrics,
                "batch_size": int(timing["batch_size"]),
                "median_ms": timing["median_ms"],
                "mean_ms": timing["mean_ms"],
                "minimum_ms": timing["minimum_ms"],
                "maximum_ms": timing["maximum_ms"],
                "eligible_substitute": False,
            })
            _update_eligibility(rows)
            _write_progress(
                output,
                comparison_configuration,
                rows,
            )
            _write_reports(output, rows)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("diagnostics/model-comparison"),
    )
    parser.add_argument(
        "--architectures",
        nargs="+",
        choices=VISION_ARCHITECTURES,
        default=list(VISION_ARCHITECTURES),
    )
    parser.add_argument("--seed", type=int, default=1964)
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--repetitions", type=int, default=50)
    parser.add_argument("--occupancy-epochs", type=int, default=40)
    parser.add_argument("--piece-colour-epochs", type=int, default=40)
    parser.add_argument("--hand-epochs", type=int, default=50)
    arguments = parser.parse_args()
    if "baseline" not in arguments.architectures:
        parser.error("--architectures must include baseline")
    if arguments.warmups < 0 or arguments.repetitions < 1:
        parser.error("benchmark counts must be non-negative/positive")
    epoch_overrides = {
        "occupancy": arguments.occupancy_epochs,
        "piece-colour": arguments.piece_colour_epochs,
        "hand": arguments.hand_epochs,
    }
    if any(epochs < 1 for epochs in epoch_overrides.values()):
        parser.error("epoch counts must be positive")
    compare(
        arguments.output,
        tuple(arguments.architectures),
        seed=arguments.seed,
        warmups=arguments.warmups,
        repetitions=arguments.repetitions,
        epoch_overrides=epoch_overrides,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
