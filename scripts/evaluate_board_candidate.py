"""Prepare and evaluate one Board Recognition variant."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.chess_camera.board_evaluation import CANDIDATES, evaluate


def run(workspace: Path, candidate: str, *, pilot_workspace: Path | None = None) -> None:
    if candidate not in CANDIDATES:
        raise ValueError(f"Unknown Board Recognition variant: {candidate}.")
    artifact = workspace / "artifacts" / f"{candidate}.onnx"
    if not (artifact.is_file() and artifact.with_suffix(".json").is_file()):
        from scripts import experiment_board_architectures as training

        manifest_path = workspace / training.MANIFEST
        max_epochs = patience = None
        if manifest_path.is_file():
            manifest = training._read_object(manifest_path)
            pilot = manifest.get("pilot")
            if pilot_workspace is None and isinstance(pilot, dict):
                source = pilot.get("workspace")
                if isinstance(source, str) and source:
                    pilot_workspace = Path(source)
            max_epochs, patience = manifest.get("max_epochs"), manifest.get("patience")
            if type(max_epochs) is not int or type(patience) is not int:
                raise ValueError(f"Training manifest is missing epoch cap or patience: {manifest_path}")
        if pilot_workspace is None:
            raise ValueError("Choose the original pilot folder or a linked Phase 2 workspace.")
        training.run(
            workspace, pilot_workspace=pilot_workspace, candidate=candidate,
            max_epochs=max_epochs, patience=patience,
        )

    if not (workspace / "benchmark.json").is_file():
        from scripts.prepare_board_pilot_benchmark import prepare

        print("No benchmark supplied; preparing partial pilot development inputs.", flush=True)
        prepare(workspace)
    evaluate(workspace, candidate, progress=lambda message: print(message, flush=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--pilot-workspace", type=Path)
    parser.add_argument("--candidate", choices=CANDIDATES, required=True)
    args = parser.parse_args()
    try:
        run(args.workspace, args.candidate, pilot_workspace=args.pilot_workspace)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Board evaluation failed: {error}\n")


if __name__ == "__main__":
    main()
