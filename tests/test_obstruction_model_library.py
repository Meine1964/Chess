from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.chess_camera import obstruction_model_library as library
from src.chess_camera.board_evaluation import _digest_artifact
from src.chess_camera.board_model_library import write_record


def _model(artifact: Path) -> tuple[str, str]:
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_bytes(b"obstruction model")
    write_record(artifact.with_suffix(".json"), {"threshold": 0.6})
    digests = _digest_artifact(artifact)
    assert digests is not None
    return digests


def _protocol() -> dict:
    return {
        "schema_version": 1, "seed": 17, "epochs": 20, "batch_size": 8, "device": "directml",
        "timing": {"frames_per_round": 1},
        "split": {"test": [
            {"capture_id": "clear", "session": "first", "label": "clear", "image_sha256": "a"},
            {"capture_id": "blocked", "session": "second", "label": "obstructed", "image_sha256": "b"},
        ]},
    }


def _scored(candidate: str, digests: tuple[str, str]) -> dict:
    return {
        "candidate": candidate, "model_digest": digests[0], "metadata_digest": digests[1],
        "threshold": 0.6, "false_clears": 0, "obstructed_images": 1,
        "false_blocks": 0, "clear_images": 1, "unknown_clear": 0, "unknown_obstructed": 0,
        "median_ms": 3.2, "p95_ms": 4.5,
    }


def test_obstruction_train_and_evaluate_are_separate_and_record_elapsed_time(tmp_path, monkeypatch) -> None:
    pytest.importorskip("torch")
    from scripts import run_obstruction_library as worker

    run = library.create_run(tmp_path / "library", "multiscale-60e-mild", status="pending")
    assert run.directory.parent.name == "multiscale"
    another = library.create_run(tmp_path / "library", run.candidate, status="pending")
    assert another.directory != run.directory

    def train_experiment(dataset, workspace, *, candidate, train_only):
        assert dataset == run.directory / "dataset"
        assert workspace == run.artifact.parent and candidate == run.candidate and train_only
        model_digest, _ = _model(run.artifact)
        write_record(workspace / "training.json", {
            **_protocol(), "epochs": 60, "models": {candidate: {
                "model_digest": model_digest, "training_seconds": 18.4, "validation_metrics": {"loss": 0.24},
                "completed_epochs": 26, "selected_epoch": 17,
            }},
        })

    monkeypatch.setattr(worker, "snapshot", lambda source, target: target.mkdir())
    stub_trainer = MagicMock(side_effect=train_experiment)
    monkeypatch.setattr(worker, "train_experiment", stub_trainer)
    worker.train(run, tmp_path / "source")
    assert run.record["training_seconds"] == 18.4
    assert run.record["validation_loss"] == 0.24
    assert (run.record["selected_epoch"], run.record["completed_epochs"]) == (17, 26)
    assert run.evaluation is None and not (run.directory.parent / "approved.json").exists()

    captures = [
        SimpleNamespace(
            capture_id=row["capture_id"], session_id=row["session"], image_sha256=row["image_sha256"],
            obstruction_label=row["label"], verification_status="verified",
        ) for row in _protocol()["split"]["test"]
    ]
    monkeypatch.setattr(worker, "WholeBoardDataset", lambda path: SimpleNamespace(
        captures=lambda task: captures,
        image=lambda capture: np.full((1, 1, 3), int(capture.capture_id == "blocked"), dtype=np.uint8),
    ))
    digests = _digest_artifact(run.artifact)
    assert digests is not None
    model = SimpleNamespace(
        model_digest=digests[0], threshold=0.6,
        predict=lambda image: float(image[0, 0, 0]), classify=lambda score: "obstructed" if score else "clear",
    )
    monkeypatch.setattr(worker, "load_evaluated_obstruction_model", lambda path, digest: model)
    worker.evaluate(run, tmp_path / "source")
    stub_trainer.assert_called_once()
    result = run.evaluation
    assert result is not None
    assert result["training_seconds"] == 18.4
    assert result["validation_metrics"]["loss"] == 0.24
    assert (result["selected_epoch"], result["completed_epochs"]) == (17, 26)
    assert result["false_clears"] == result["false_blocks"] == 0
    assert result["clear_images"] == result["obstructed_images"] == 1
    saved = (run.directory / "report.json").read_bytes()
    captures[0].obstruction_label = "obstructed"
    with pytest.raises(ValueError, match="Held-out observation no longer matches"):
        worker.evaluate(run, tmp_path / "source")
    assert (run.directory / "report.json").read_bytes() == saved


def test_import_and_approval_preserve_history_and_reject_changed_metadata(tmp_path, monkeypatch) -> None:
    source, root = tmp_path / "batch", tmp_path / "library"
    candidate = "current-none"
    digests = _model(source / f"{candidate}.onnx")
    row = _scored(candidate, digests)
    write_record(source / "report.json", {**_protocol(), "results": [{**row, "metadata_digest": "0" * 64}]})
    with pytest.raises(ValueError, match="Modified legacy obstruction metadata"):
        library.import_legacy(root, source)
    row.pop("metadata_digest")
    write_record(source / "report.json", {**_protocol(), "results": [row]})
    library.import_legacy(root, source)
    library.import_legacy(root, source)
    (imported,) = library.runs(root)
    assert imported.record["training_seconds"] is None
    assert not (root / "current" / "approved.json").exists()

    newer = library.create_run(root, "current-60e-mild", status="trained")
    new_digests = _model(newer.artifact)
    with pytest.raises(ValueError, match="Evaluate this exact"):
        library.approve(root, newer)
    write_record(newer.directory / "report.json", {**_protocol(), "results": [_scored(newer.candidate, new_digests)]})
    monkeypatch.setattr(library, "load_evaluated_obstruction_model", lambda path, digest: object())
    library.approve(root, imported)
    from src.chess_camera.board_model_library import approval_key

    older_key, newer_key = approval_key(imported.directory), approval_key(newer.directory)
    assert library.approved_model(root, older_key).artifact == imported.artifact
    library.approve(root, newer)
    assert library.approved_model(root, newer_key).artifact == newer.artifact
    assert library.approved_model(root, older_key).artifact == imported.artifact
    write_record(newer.artifact.with_suffix(".json"), {"threshold": 0.7})
    with pytest.raises(ValueError, match="missing or changed"):
        library.approved_model(root, newer_key)
    assert library.approved_model(root, older_key).artifact == imported.artifact


def test_obstruction_review_uses_evaluated_library_run_without_approval(tmp_path, monkeypatch) -> None:
    from src.chess_camera import whole_board_tools

    run = library.create_run(tmp_path, "multiscale-none")
    digests = _model(run.artifact)
    write_record(run.directory / "report.json", {**_protocol(), "results": [_scored(run.candidate, digests)]})
    library.create_run(tmp_path, "multiscale-60e-none", status="pending")
    monkeypatch.setattr(whole_board_tools, "load_evaluated_obstruction_model", lambda path, digest: (path, digest))
    assert whole_board_tools._load_obstruction_review_model(tmp_path) == (run.artifact, digests[0])
    assert not (tmp_path / "multiscale" / "approved.json").exists()
    run.artifact.with_suffix(".json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Evaluate this exact obstruction model"):
        whole_board_tools._load_obstruction_review_model(tmp_path)


def test_new_game_loads_selected_obstruction_approval_or_fails_closed(tmp_path, monkeypatch) -> None:
    from src.chess_camera import camera_app
    from src.chess_camera.board_model_library import BoardApproval

    window = MagicMock(
        _obstruction_model_selection="current/pinned-run", _obstruction_model_path="pinned.onnx",
        _obstruction_model_digest="pinned",
    )
    approved_path = tmp_path / "approved.onnx"
    approval = MagicMock(side_effect=[BoardApproval(approved_path, "digest"), ValueError("metadata changed")])
    model = object()
    warning = MagicMock()
    monkeypatch.setattr(library, "approved_model", approval)
    monkeypatch.setattr(camera_app, "load_evaluated_obstruction_model", lambda path, digest: model)
    monkeypatch.setattr(camera_app, "_show_message", warning)
    camera_app.CameraWindow._refresh_approved_obstruction_model(window)
    assert window._obstruction_ai.model is model
    assert window._obstruction_model_path == str(approved_path) and window._obstruction_blocking
    camera_app.CameraWindow._refresh_approved_obstruction_model(window)
    assert window._obstruction_ai is None and window._obstruction_blocking
    assert window._obstruction_model_selection == "current/pinned-run"
    approval.assert_called_with(window._obstruction_library_root(), "current/pinned-run")
    warning.assert_called_once()
    window._alignment_monitor.output_mode = "black"
    window._calibrator.active = window._exclusive_board_diagnostic_active = False
    window._latest_frame = object()
    camera_app.CameraWindow._sample_obstruction(window)
    assert camera_app.CameraWindow._obstruction_blocks(window)
    window._vision_tools.observe_gameplay_obstruction.assert_not_called()


def test_obstruction_library_table_keeps_definitions_and_routes_run_actions(tmp_path, monkeypatch) -> None:
    from PySide6.QtCore import QSettings, Qt
    from PySide6.QtWidgets import QApplication, QWidget

    from src.chess_camera.whole_board_tools import _ObstructionLibraryDialog

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    parent._settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    root = tmp_path / "library"
    parent._settings.setValue(library.ROOT_SETTING, str(root))
    tools = SimpleNamespace(
        window=parent, board_experiment_ready=lambda *args, **kwargs: True,
        _run_board_experiment=MagicMock(), test_obstruction=MagicMock(),
    )
    dialog = _ObstructionLibraryDialog(tools)
    try:
        table = dialog._table
        assert table.rowCount() == 13
        assert table.verticalHeaderItem(0).text() == ""
        assert table.verticalHeaderItem(1).text() == "1"
        assert not table.item(0, 0).flags() & Qt.ItemFlag.ItemIsSelectable
        assert "already-rectified" in table.item(0, 6).text()
        assert not dialog._train_button.isEnabled()
        extended = {
            table.item(row, 1).text(): row for row in range(1, table.rowCount())
            if "up to 60 epochs" in table.item(row, 1).text()
        }
        assert set(extended) == {
            f"{design} (up to 60 epochs) - {jitter} jitter"
            for design in ("Current CNN", "Multi-scale CNN", "MobileNetV3-Small") for jitter in ("none", "mild")
        }
        row = extended["Multi-scale CNN (up to 60 epochs) - mild jitter"]
        assert table.item(row, 7).text() == "--"
        assert table.item(row, 8).text() == "Not trained"
        table.selectRow(row)
        assert dialog._train_button.isEnabled() and not dialog._evaluate_button.isEnabled()
        dialog._train_button.click()
        (run,) = library.runs(root)
        assert run.candidate == "multiscale-60e-mild"
        assert tools._run_board_experiment.call_args.args[0]._args[-2:] == ["--train", str(run.directory)]
        assert not dialog._evaluate_button.isEnabled()
        digests = _model(run.artifact)
        write_record(run.directory / "run.json", {
            **run.record, "status": "trained", "training_seconds": 9.5, "completed_epochs": 26, "selected_epoch": 17,
            "validation_loss": 0.123456,
        })
        dialog._refresh(run)
        assert table.item(row, 2).text() == "9.5 s"
        assert table.item(row, 7).text() == "0.12346"
        assert "26 epochs completed; exported epoch 17" in table.item(row, 1).text()
        assert dialog._evaluate_button.isEnabled() and not dialog._approve_button.isEnabled()
        dialog._evaluate()
        assert tools._run_board_experiment.call_args.args[0]._args[-2:] == ["--evaluate", str(run.directory)]
        write_record(run.directory / "report.json", {**_protocol(), "results": [_scored(run.candidate, digests)]})
        dialog._refresh(run)
        assert table.item(row, 6).text() == "3.20 / 4.50"
        assert table.item(row, 6).textAlignment() == Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
        assert dialog._approve_button.isEnabled()
        dialog._live_test()
        tools.test_obstruction.assert_called_once_with(run.artifact, expected_digest=digests[0])

        older = library.create_run(
            root, run.candidate, status="trained", timestamp=datetime(2025, 1, 1, tzinfo=timezone.utc),
        )
        older_digests = _model(older.artifact)
        write_record(older.directory / "report.json", {**_protocol(), "results": [_scored(older.candidate, older_digests)]})
        dialog._refresh()
        assert table.rowCount() == 13 and table.item(row, 0).text() == run.directory.name
        dialog._history.click()
        assert table.rowCount() == 3 and table.item(2, 0).text() == older.directory.name
        table.selectRow(2)
        assert dialog._approve_button.isEnabled()
        dialog._live_button.click()
        tools.test_obstruction.assert_called_with(older.artifact, expected_digest=older_digests[0])
        dialog._history.click()
        assert table.rowCount() == 13 and table.item(table.currentRow(), 0).text() == run.directory.name
    finally:
        dialog.close()
        parent.close()
        app.processEvents()
