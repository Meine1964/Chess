import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_checkpoint_selection_respects_budget_rank_and_earliest_tie() -> None:
    pytest.importorskip("torch")
    from scripts.experiment_board_architectures import CheckpointSelection, _rank

    def rank(exact, false_empty, false_occupied, correct):
        return _rank({
            "exact_boards": exact, "false_empty": false_empty, "false_occupied": false_occupied,
            "colour_eligible": 300, "colour_correct_full_coverage": correct,
        })

    worse = rank(29, 0, 0, 300)
    first = rank(30, 6, 8, 290)
    better = rank(30, 4, 9, 288)
    best = rank(30, 10, 3, 289)
    assert worse < first < better < best
    selected = CheckpointSelection(max_epochs=25, patience=2)
    for epoch in range(1, 20):
        assert selected.update(epoch, first) == (epoch == 1, None)
    assert selected.update(20, better) == (True, None)
    assert selected.update(21, better) == (False, None)
    assert selected.update(22, best) == (True, None)
    assert selected.update(23, best) == (False, None)
    assert selected.update(24, best) == (False, "early_stopping")
    assert selected.best_epoch == 22
    capped = CheckpointSelection(max_epochs=21, patience=10)
    assert capped.update(21, first) == (True, "max_epochs")


def test_extended_checkpoint_patience_starts_after_epoch_twenty() -> None:
    pytest.importorskip("torch")
    from scripts.experiment_board_architectures import CheckpointSelection

    selection = CheckpointSelection(max_epochs=60, patience=6, patience_starts_at=20)
    for epoch in range(1, 26):
        assert selection.update(epoch, (1, 0, 0))[1] is None
    assert selection.update(26, (2, 0, 0)) == (True, None)
    for epoch in range(27, 32):
        assert selection.update(epoch, (2, 0, 0)) == (False, None)
    assert selection.update(32, (2, 0, 0)) == (False, "early_stopping")


def test_training_progress_reports_epoch_metrics_and_selected_checkpoint(tmp_path, monkeypatch, capsys) -> None:
    torch = pytest.importorskip("torch")
    import numpy as np

    from scripts import experiment_board_architectures as phase2

    class TinyBoard(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.heads = torch.nn.Conv2d(1, 2, 1)

        def forward(self, inputs):
            return self.heads(inputs).split(1, dim=1)

    sample = np.ones((1, 1, 1), dtype=np.float32)
    score = {
        "occupancy_loss": 0.125, "colour_loss": None,
        "exact_boards": 2, "full_boards": 3,
        "false_empty": 1, "false_occupied": 2, "uncertain": 3,
        "colour_correct_full_coverage": 0, "colour_eligible": 0,
    }
    monkeypatch.setattr(phase2, "build_model", lambda design: TinyBoard())
    monkeypatch.setattr(phase2, "prepare_board_input", lambda image, *, size: image)
    monkeypatch.setattr(phase2, "board_targets", lambda capture: (sample, sample, sample))
    monkeypatch.setattr(phase2, "_validate", lambda *args: {"overall": score})
    phase2._train(
        SimpleNamespace(image=lambda capture: sample), [None], [None],
        torch.device("cpu"), "residual", "none", 17, 1, 21, 2, tmp_path,
    )

    output = capsys.readouterr().out
    assert "epoch 1/21" in output and "Mean training loss:" in output and "new best" in output
    assert "Validation loss: occupancy 0.12500, colour n/a" in output
    assert "Exact boards: 2/3" in output
    assert "1 missed, 2 false occupied, 3 uncertain" in output
    assert "best epoch 1" in output
    assert "training stopped (no validation improvement for 2 epochs); selected epoch 1." in output


def test_board_evaluation_offers_extended_training_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication, QPushButton, QWidget

    from src.chess_camera import whole_board_tools

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    settings = QSettings(str(tmp_path / "test.ini"), QSettings.Format.IniFormat)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "phase2-manifest.json").write_text("{}", encoding="utf-8")
    settings.setValue(whole_board_tools._BOARD_EVALUATION_WORKSPACE_SETTING, str(workspace))
    parent._settings = settings
    dialog = whole_board_tools._BoardEvaluationDialog(SimpleNamespace(window=parent))
    clicked = []
    monkeypatch.setattr(dialog, "_evaluate", clicked.append)
    try:
        table = dialog._table
        rows = [row for row in range(1, table.rowCount()) if "up to 60 epochs" in table.item(row, 0).text()]
        assert len(rows) == 10
        for row in rows:
            assert table.item(row, 2).text() == "Ready to train"
            button = table.cellWidget(row, table.columnCount() - 1)
            assert isinstance(button, QPushButton) and button.isEnabled()
            button.click()
        assert clicked == [
            "current-512-60e-none", "current-512-60e-mild", "multiscale-60e-none", "multiscale-60e-mild",
            "residual-60e-none", "residual-60e-mild",
            "mobilenet-v3-small-60e-none", "mobilenet-v3-small-60e-mild",
            "current-384-60e-none", "current-384-60e-mild",
        ]
        (workspace / "phase2-training-report.json").write_text(json.dumps({
            "config": {"seed": 17},
            "arms": {"current-384-60e-mild": {"learning_curve": [{}] * 26}},
        }), encoding="utf-8")
        dialog._refresh()
        assert "Epochs completed: 26" in table.item(rows[-1], 0).text()
        assert "Epochs completed" not in table.item(rows[-2], 0).text()
    finally:
        dialog.close()
        parent.close()
        app.processEvents()


@pytest.mark.parametrize("design", ("current-512", "residual", "multiscale", "mobilenet-v3-small", "current-384"))
def test_synthetic_onnx_export_loads_and_forwards_in_opencv(design: str, tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    if design == "mobilenet-v3-small":
        pytest.importorskip("torchvision")
    import cv2
    import numpy as np

    from scripts.board_architecture_models import build_model, export_artifact

    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        path = tmp_path / f"{design}-none.onnx"
        export_artifact(
            build_model(design, pretrained=False), design, path, seed=17, epoch=20,
            training_count=1, validation_ids=["synthetic"], validation_metrics={}, device_name="synthetic CPU",
        )
        metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        assert metadata.keys() == {
            "schema_version", "input_size", "input_channels", "output_order", "square_order",
            "occupancy_threshold", "occupancy_uncertainty", "colour_confidence_threshold",
            "colour_weight", "seed", "epochs", "training_count", "validation_count",
            "validation_capture_ids", "validation_metrics", "device", "onnx_sha256",
        }
        assert metadata["onnx_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        resolution = 384 if design == "current-384" else 512
        assert metadata["input_size"] == resolution
        network = cv2.dnn.readNetFromONNX(str(path))
        inputs = np.random.default_rng(97).random((1, 3, resolution, resolution), dtype=np.float32)
        network.setInput(inputs)
        names = network.getUnconnectedOutLayersNames()
        assert list(names) == metadata["output_order"] == ["occupancy", "white"]
        assert all(output.shape == (1, 1, 8, 8) and np.isfinite(output).all() for output in network.forward(names))
    finally:
        torch.set_num_threads(threads)


def test_initial_reuses_pilot_pair_and_repeat_uses_same_artifact_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    from scripts import experiment_board_architectures as phase2
    from scripts import evaluate_board_candidate
    from scripts import prepare_board_pilot_benchmark

    checkout = tmp_path / "checkout"
    checkout.mkdir()
    pilot = tmp_path / "pilot"
    pilot.mkdir()
    initial = tmp_path / "initial"
    repeat = tmp_path / "repeat"
    monkeypatch.setattr(phase2, "ROOT", checkout)
    monkeypatch.setattr(phase2, "_directml_gpu", lambda: (torch.device("cpu"), "stub GPU"))
    revision = "original revision"
    monkeypatch.setattr(phase2.subprocess, "check_output", lambda *args, **kwargs: revision)
    monkeypatch.setattr(phase2, "build_model", lambda *args, **kwargs: torch.nn.Linear(1, 1))

    partitions = {"validation_sessions": ["game-a", "game-b"], "reserved_test_sessions": ["blind"]}
    rows = [
        SimpleNamespace(
            capture_id=name, session_id=name, image_sha256=name, fen_piece_placement=name,
            training_mask=(True,) * 64,
        )
        for name in ("train", "game-a", "game-b")
    ]
    dataset = SimpleNamespace(identity="synthetic")
    copies = []
    interrupt_copy = True

    def copy_snapshot(source, target, *, resume=False):
        nonlocal interrupt_copy
        copies.append((source, target, resume))
        target.mkdir(exist_ok=resume)
        if interrupt_copy:
            interrupt_copy = False
            raise OSError("interrupted while copying")
        return dataset

    monkeypatch.setattr(phase2, "snapshot", copy_snapshot)
    def deny_workspace_rename(source, target):
        raise PermissionError("Windows denied a directory rename")

    monkeypatch.setattr(Path, "rename", deny_workspace_rename)
    monkeypatch.setattr(phase2, "WholeBoardDataset", lambda path: dataset)
    monkeypatch.setattr(phase2, "split", lambda dataset, count: (rows[:1], rows[1:], partitions))
    clean = {"overall": {"exact_boards": 2}}
    original = {
        "manifest": {
            "dataset": "synthetic", "checkpoint_version": 1, "seed": 17, "epochs": 20, "augmentation_seed": 18,
            "batch_size": 4, "updates_per_run": 20, "learning_rate": 0.001, "jitter": phase2.JITTER,
            "stress_transforms": phase2.STRESS, "occupancy_cutoffs": [0.45, 0.55], "colour_confidence": 0.80,
            "partitions": partitions, "device": "pilot GPU", "revision": "pilot revision",
            "training": {"captures": ["train"], "trusted_squares": 64, "fully_trusted_boards": 1},
            "validation": {"captures": ["game-a", "game-b"], "trusted_squares": 128, "fully_trusted_boards": 2},
        },
        "results": {name: {"clean": clean, "stress": clean} for name in ("A-control", "B-jitter")},
    }
    original_bytes = json.dumps(original, indent=4).encode()
    (pilot / "report.json").write_bytes(original_bytes)
    with pytest.raises(ValueError, match="Required pilot checkpoint is unavailable"):
        phase2.run(initial, pilot_workspace=pilot)
    assert not initial.exists()
    for step, name in enumerate(("A-control", "B-jitter"), 1):
        torch.save({"weight": torch.tensor([[float(step)]]), "bias": torch.zeros(1)}, pilot / f"{name}.pt")

    trained = []

    def fake_train(
        dataset, training, validation, device, design, arm, seed, batch_size,
        max_epochs, patience, directory, *, extended=False,
    ):
        assert extended == (max_epochs == 60)
        trained.append((design, arm, seed, batch_size, max_epochs, patience))
        return torch.nn.Linear(1, 1), {
            "initialization_sha256": design, "stop_reason": "max_epochs",
            "selected": {"epoch": 21, "clean": clean},
        }

    def fake_export(model, design, path, **metadata):
        if design == "current-512" and metadata["seed"] == 17 and "-60e-" not in path.stem:
            assert model.weight.item() == (1 if path.stem.endswith("-none") else 2)
            assert metadata["epoch"] == 20
        path.write_bytes(b"stub ONNX")
        path.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")
        return {"onnx_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    monkeypatch.setattr(phase2, "_train", fake_train)
    monkeypatch.setattr(phase2, "export_artifact", fake_export)
    evaluated = []

    def prepare(workspace):
        (workspace / "benchmark.json").write_text("{}", encoding="utf-8")

    def evaluate(workspace, candidate, *, progress):
        assert (workspace / "benchmark.json").is_file()
        assert (workspace / "artifacts" / f"{candidate}.onnx").is_file()
        evaluated.append(candidate)

    monkeypatch.setattr(prepare_board_pilot_benchmark, "prepare", prepare)
    monkeypatch.setattr(evaluate_board_candidate, "evaluate", evaluate)
    with pytest.raises(OSError, match="interrupted while copying"):
        phase2.run(initial, pilot_workspace=pilot, max_epochs=24, patience=3, candidate="current-512-none")
    assert not (initial / phase2.MANIFEST).exists()
    with pytest.raises(ValueError, match="original source and settings"):
        phase2.run(initial, pilot_workspace=pilot, max_epochs=25, patience=3, candidate="current-512-none")
    phase2.run(initial, pilot_workspace=pilot, max_epochs=24, patience=3, candidate="current-512-none")
    evaluate_board_candidate.run(initial, "current-512-none")
    assert not trained
    assert evaluated == ["current-512-none"]
    assert json.loads((initial / phase2.REPORT).read_bytes())["status"] == "partial"
    evaluate_board_candidate.run(initial, "residual-mild")
    evaluate_board_candidate.run(initial, "residual-mild")
    assert trained == [("residual", "mild", 17, 4, 24, 3)]
    assert evaluated == ["current-512-none", "residual-mild", "residual-mild"]

    previous_report = json.loads((initial / phase2.REPORT).read_bytes())
    revision = "new revision"
    evaluate_board_candidate.run(initial, "multiscale-none")
    continued = json.loads((initial / phase2.REPORT).read_bytes())
    assert continued["config"] == previous_report["config"]
    assert all(continued["arms"][name] == arm for name, arm in previous_report["arms"].items())
    assert continued["arms"]["multiscale-none"]["training_revision"] == revision
    assert continued["arms"]["multiscale-none"]["preparation_revision"] == revision
    assert trained[-1] == ("multiscale", "none", 17, 4, 24, 3)
    assert len(trained) == 2 and evaluated[-1] == "multiscale-none"

    path = phase2.run(initial, pilot_workspace=pilot, max_epochs=24, patience=3)
    initial_report = path.read_bytes()
    arms = json.loads(initial_report)["arms"]
    assert len(arms) == 10 and len(trained) == 8
    assert arms["current-512-none"]["selected"]["clean"] == clean
    assert arms["current-512-none"]["learning_curve"] is None
    assert arms["current-512-none"]["training_revision"] == "pilot revision"
    assert arms["current-512-none"]["preparation_revision"] == "original revision"

    extended_designs = ("current-512", "multiscale", "residual", "mobilenet-v3-small", "current-384")
    extended_names = [f"{design}-60e-{arm}" for design in extended_designs for arm in ("none", "mild")]
    for name in extended_names:
        evaluate_board_candidate.run(initial, name)
    evaluate_board_candidate.run(initial, extended_names[0])
    extended_report_bytes = path.read_bytes()
    extended_report = json.loads(extended_report_bytes)
    assert extended_report["status"] == "complete"
    assert all(extended_report["arms"][name] == result for name, result in arms.items())
    assert list(extended_report["arms"])[len(arms):] == extended_names
    assert evaluated[-(len(extended_names) + 1):] == [*extended_names, extended_names[0]]
    assert trained[-len(extended_names):] == [
        (design, arm, 17, 4, 60, 6) for design in extended_designs for arm in ("none", "mild")
    ]

    repeat_report = phase2.run(repeat, initial_workspace=initial, seed=23, designs=("residual",))
    repeated = json.loads(repeat_report.read_bytes())["arms"]
    assert set(repeated) == {"current-512-none", "current-512-mild", "residual-none", "residual-mild"}
    assert trained[-4:] == [
        (design, arm, 23, 4, 24, 3) for design in ("current-512", "residual") for arm in ("none", "mild")
    ]
    assert {row["artifact"] for row in repeated.values()} <= {row["artifact"] for row in arms.values()}
    assert (repeat / "pilot-report.json").read_bytes() == (initial / "pilot-report.json").read_bytes() == original_bytes
    assert copies == [
        (pilot / "dataset", initial / "dataset", False),
        (pilot / "dataset", initial / "dataset", True),
        (initial / "dataset", repeat / "dataset", False),
    ]
    assert path.read_bytes() == extended_report_bytes
    before_rerun = len(trained)
    rerun = phase2.run(repeat, initial_workspace=initial, seed=23, designs=("residual",))
    assert rerun == repeat_report and len(trained) == before_rerun

    rows[0].image_sha256 = "changed"
    with pytest.raises(ValueError, match="frozen split and training settings"):
        phase2.run(repeat, initial_workspace=initial, seed=23, designs=("residual",))
