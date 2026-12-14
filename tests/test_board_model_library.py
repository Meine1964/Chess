import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.chess_camera import board_model_library as library
from src.chess_camera.board_evaluation import _digest_artifact


def _write_model(run: library.BoardRun, model: bytes = b"model") -> tuple[str, str]:
    run.artifact.parent.mkdir(exist_ok=True)
    run.artifact.write_bytes(model)
    run.artifact.with_suffix(".json").write_text('{"epochs": 17}', encoding="utf-8")
    digests = _digest_artifact(run.artifact)
    assert digests is not None
    return digests


def _write_evaluation(run: library.BoardRun, digests: tuple[str, str], **result) -> None:
    library.write_record(run.directory / "results.json", {
        "schema_version": 1, "repeat_rows": {},
        "rows": {run.candidate: {
            "artifact_digest": digests[0], "metadata_digest": digests[1],
            "runtime_digest": "old timing",
            **result,
        }},
    })


def test_approval_is_explicit_digest_bound_and_resolved_by_type(tmp_path, monkeypatch) -> None:
    from src.chess_camera import camera_app

    root = tmp_path / "library"
    first = library.create_run(root, "residual-60e-none")
    second = library.create_run(root, "residual-60e-mild")
    assert first.directory != second.directory
    monkeypatch.setattr(library, "load_playable_model", lambda path, digest: None)
    first_digests = _write_model(first)
    second_digests = _write_model(second, b"other")
    with pytest.raises(ValueError, match="Evaluate this exact model"):
        library.approve(root, first)
    _write_evaluation(first, first_digests)
    _write_evaluation(second, second_digests)
    library.approve(root, first)
    (first.directory / "approved.json").replace(first.directory.parent / "approved.json")
    assert library.approved_model(root, "residual").artifact == first.artifact
    installed = []
    window = SimpleNamespace(
        _board_library_root=lambda: root, _board_model_selection=library.approval_key(second.directory),
        _board_model_path=str(first.artifact), _board_model_digest=first_digests[0],
        _install_board_recognition_model=lambda *args: installed.append(args),
    )
    monkeypatch.setattr(camera_app, "load_playable_model", lambda path, digest: "loaded")
    library.approve(root, second)
    assert library.approved_model(root, "residual").artifact == first.artifact
    assert library.approved_model(root, library.approval_key(first.directory)).artifact == first.artifact
    assert library.approved_model(root, window._board_model_selection).artifact == second.artifact
    assert not installed
    camera_app.CameraWindow._refresh_approved_board_model(window)
    assert installed == [("loaded", str(second.artifact), second_digests[0])]
    second.artifact.with_suffix(".json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="missing or changed"):
        library.approved_model(root, window._board_model_selection)
    library.approve(root, first)
    assert library.approved_model(root, "residual").artifact == first.artifact


def test_import_preserves_training_time_and_results_without_approval(tmp_path: Path) -> None:
    source, root = tmp_path / "old", tmp_path / "library"
    original = library.BoardRun(source, "current-512-60e-none")
    source.mkdir()
    _write_evaluation(original, _write_model(original))
    library.write_record(source / "phase2-training-report.json", {
        "arms": {original.candidate: {"training_and_validation_seconds": 19.5, "learning_curve": [{}] * 26}},
    })
    for _ in range(2):
        library.import_legacy(root, source)
    (imported,) = library.runs(root)
    assert imported.record["training_seconds"] == 19.5
    assert imported.record["completed_epochs"] == 26
    assert imported.evaluation == original.evaluation
    assert imported.artifact.read_bytes() == original.artifact.read_bytes()
    assert not (root / "current-512" / "approved.json").exists()


def test_board_review_uses_evaluated_library_run_without_approval(tmp_path, monkeypatch) -> None:
    from PySide6.QtCore import QSettings
    from src.chess_camera import whole_board_tools

    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    root = tmp_path / "library"
    settings.setValue(library.ROOT_SETTING, str(root))
    run = library.create_run(root, "residual-none")
    digests = _write_model(run)
    _write_evaluation(run, digests)
    library.create_run(root, "residual-mild", status="pending")
    monkeypatch.setattr(whole_board_tools, "load_playable_model", lambda path, digest: (path, digest))
    assert whole_board_tools._load_board_review_model(settings) == (run.artifact, digests[0])
    assert not (root / "residual" / "approved.json").exists()
    run.artifact.with_suffix(".json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Evaluate this exact model"):
        whole_board_tools._load_board_review_model(settings)


@pytest.mark.parametrize(("design", "arm"), [("mobilenet-v3-small", "mild"), ("current-384", "none")])
def test_managed_training_records_duration_separately_from_evaluation(
    tmp_path, monkeypatch, capsys, design, arm,
) -> None:
    pytest.importorskip("torch")
    from scripts import train_board_library_run as trainer

    run = library.create_run(tmp_path, f"{design}-60e-{arm}", status="pending")
    dataset = SimpleNamespace(identity="snapshot")
    capture = SimpleNamespace(capture_id="capture")
    monkeypatch.setattr(trainer, "_directml_gpu", lambda: ("device", "adapter"))
    monkeypatch.setattr(trainer, "snapshot", lambda *args: dataset)
    monkeypatch.setattr(trainer, "split", lambda *args: ([capture], [capture], {}))

    def train(*args, extended):
        assert args[4:10] == (design, arm, 17, 4, 60, 6)
        assert extended
        return "model", {
            "selected": {"epoch": 17, "clean": {"overall": {}}},
            "learning_curve": [{}] * 26, "training_and_validation_seconds": 12.5,
        }

    monkeypatch.setattr(trainer, "_train", train)
    monkeypatch.setattr(trainer, "export_artifact", lambda *args, **kwargs: _write_model(run))
    monkeypatch.setattr(trainer, "prepare_validation_benchmark", lambda *args, **kwargs: None)
    trainer.train(run.directory, tmp_path / "source")
    assert run.record == {
        "candidate": run.candidate, "status": "trained", "selected_epoch": 17,
        "completed_epochs": 26, "training_seconds": 12.5,
    }
    assert run.evaluation is None
    assert json.loads((run.directory / "training.json").read_text())["dataset_id"] == "snapshot"
    assert "Completed 26 epochs; exported checkpoint from epoch 17." in capsys.readouterr().out
    with pytest.raises(ValueError, match="instead of overwriting"):
        trainer.train(run.directory, tmp_path / "source")


def test_library_dialog_separates_train_and_evaluate(tmp_path, monkeypatch) -> None:
    from PySide6.QtCore import QSettings, Qt
    from PySide6.QtWidgets import QApplication, QWidget

    from src.chess_camera.whole_board_tools import _BoardLibraryDialog

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    parent._settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    root = tmp_path / "library"
    parent._settings.setValue(library.ROOT_SETTING, str(root))
    dispatched = []
    live_tested = []
    tools = SimpleNamespace(
        window=parent, board_experiment_ready=lambda *args, **kwargs: True,
        _run_board_experiment=lambda dialog, **kwargs: dispatched.append(dialog._args),
        test_occupation=live_tested.append,
    )
    dialog = _BoardLibraryDialog(tools)
    try:
        table = dialog._table
        assert table.rowCount() == 1
        definitions = [table.item(0, column) for column in range(table.columnCount())]
        assert all(item.text() and not item.flags() & Qt.ItemFlag.ItemIsSelectable for item in definitions)
        assert "100 reviewed squares" in definitions[4].text()
        assert "not move acceptance" in definitions[6].text()
        for design in ("mobilenet-v3-small", "current-384"):
            for arm in ("none", "mild"):
                index = dialog._recipe.findData(f"{design}-60e-{arm}")
                assert index >= 0 and "up to 60 epochs" in dialog._recipe.itemText(index)
        dialog._recipe.setCurrentIndex(dialog._recipe.findData("residual-60e-mild"))
        dialog._train()
        (run,) = library.runs(root)
        assert dispatched[0][:4] == ["-m", "scripts.train_board_library_run", "--run", str(run.directory)]
        assert not dialog._evaluate_button.isEnabled()
        _write_model(run)
        library.write_record(run.directory / "run.json", {
            **run.record, "status": "trained", "training_seconds": 19.5, "selected_epoch": 17, "completed_epochs": 26,
        })
        library.write_record(run.directory / "benchmark.json", {})
        dialog._refresh(run)
        assert table.rowCount() == 2
        assert table.item(0, 2) is definitions[2]
        assert table.item(1, 2).text() == "19.5 s"
        assert table.item(1, 3).text() == "17 / 26"
        assert dialog._evaluate_button.isEnabled() and not dialog._approve_button.isEnabled()
        assert not dialog._live_button.isEnabled()
        dialog._evaluate()
        assert dispatched[1] == [
            "-m", "src.chess_camera.board_evaluation", "--workspace", str(run.directory),
            "--candidate", "residual-60e-mild",
        ]
        clean = {"exact_boards": 1, "boards": 1, "false_empty": 0, "false_occupied": 0,
                 "uncertain": 0, "squares": 64, "colour_correct": 16, "colour_scored": 16}
        _write_evaluation(
            run, _write_model(run), accuracy={"dev": {"clean": clean}},
            timing={"median_ms": 8.0, "p95_ms": 9.0, "scope": "partial"},
        )
        dialog._refresh(run)
        assert dialog._live_button.isEnabled()
        dialog._live_button.click()
        assert live_tested == [run]
        assert not (root / "residual" / "approved.json").exists()
        assert table.item(1, 4).text() == "0.0 (0/64)"
        assert table.item(1, 6).text() == "8.0 / 9.0 ms"
        assert "All timings start with already-rectified boards." in table.item(0, 6).text()
        complete_run = library.create_run(root, "residual-60e-none")
        _write_evaluation(
            complete_run, _write_model(complete_run), accuracy={"dev": {"clean": clean}, "blind": {"clean": clean}},
            timing={"median_ms": 10.0, "p95_ms": 12.0, "scope": "complete"},
        )
        dialog._refresh(run)
        alignment = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
        assert all(
            table.item(row, column).textAlignment() == alignment
            for row in range(table.rowCount()) for column in range(table.columnCount())
        )
        assert all(table.horizontalHeaderItem(i).textAlignment() == alignment for i in range(table.columnCount()))
        partial_row = table.currentRow()
        complete_row = 3 - partial_row
        assert table.item(partial_row, 6).text() == "8.0 / 9.0 ms *"
        assert table.item(complete_row, 6).text() == "10.0 / 12.0 ms"
        assert table.item(complete_row, 4).text() == "Dev\n0.0 (0/64)\nBlind holdout\n0.0 (0/64)"
    finally:
        dialog.close()
        parent.close()
        app.processEvents()
