from dataclasses import replace

import numpy as np
import pytest

from src.chess_camera.whole_board_data import StoredCapture


def test_obstruction_split_preserves_reserved_sessions_and_duplicate_images() -> None:
    pytest.importorskip("torch")
    from scripts.experiment_obstruction_architectures import split_captures

    template = StoredCapture(
        capture_id="clear", task="obstruction", image_path="capture.jpg",
        image_sha256="clear", fen_piece_placement=None, requested_fen_piece_placement=None,
        verification_status="verified", training_mask=(), obstruction_label="clear",
        capture_type="diagnostic", captured_at="", frame_timestamp="", session_id="session",
        board_id=1, piece_set_id=1, metadata={},
    )
    rows = []
    for session in range(10):
        clear_id = f"{session}-clear"
        blocked_id = f"{session}-blocked"
        rows.extend((
            replace(template, session_id=str(session), capture_id=clear_id, image_sha256=clear_id),
            replace(template, session_id=str(session), capture_id=blocked_id,
                    image_sha256=blocked_id, obstruction_label="obstructed"),
        ))
    rows[2] = replace(rows[2], image_sha256=rows[0].image_sha256)
    reserved = frozenset({"0-clear"})
    split = split_captures(rows, reserved, 17)
    assert split == split_captures(list(reversed(rows)), reserved, 17)
    assert {row.session_id for row in split["test"]} >= {"0", "1"}
    assert sum(map(len, split.values())) == len(rows)
    groups = [{row.session_id for row in captures} for captures in split.values()]
    assert sum(map(len, groups)) == len(set.union(*groups))


@pytest.mark.parametrize(
    ("scenario", "completed", "selected"),
    [("plateau", 26, 1), ("improving", 60, 60), ("loss_tiebreaker", 26, 2)],
)
def test_extended_training_stops_and_restores_selected_checkpoint(
    monkeypatch, capsys, scenario, completed, selected,
) -> None:
    torch = pytest.importorskip("torch")
    import numpy as np

    from scripts import experiment_obstruction_architectures as experiment

    model = torch.nn.Sequential(torch.nn.Linear(1, 1), torch.nn.Flatten(0))
    inputs = np.array([[0.0], [1.0]], dtype=np.float32)
    labels = np.array([0, 1], dtype=np.float32)
    validation_labels = np.array([0] * 60 + [1], dtype=np.float32)
    checkpoints = []

    def logits(model, inputs):
        checkpoints.append(model[0].weight.detach().clone())
        epoch = len(checkpoints)
        if scenario == "loss_tiebreaker":
            # Epoch 2 improves loss without changing decisions; later epochs lower loss but misclassify one clear image.
            clear = [0.2] * 60 if epoch == 1 else [0.1] * 60 if epoch == 2 else [0.01] * 59 + [0.91]
        else:
            correct = epoch if scenario == "improving" else 1
            clear = [0.1] * correct + [0.8] * (60 - correct)
        return torch.logit(torch.tensor([*clear, 0.8], dtype=torch.float32))

    monkeypatch.setattr(experiment, "_validation_logits", logits)
    stats = experiment._train(
        model, inputs, inputs, labels, augmented=False, seed=17, epochs=60, batch_size=8,
        device=torch.device("cpu"), name="current-60e-none",
        validation=(np.zeros((61, 1), dtype=np.float32), validation_labels),
    )
    assert stats["completed_epochs"] == completed and len(checkpoints) == completed
    assert stats["selected_epoch"] == selected
    torch.testing.assert_close(model[0].weight, checkpoints[selected - 1])
    assert capsys.readouterr().out.count("Validation loss:") == completed


@pytest.mark.parametrize(("recipe", "budget", "completed"), [("current-none", 20, 20), ("current-60e-none", 60, 26)])
def test_obstruction_run_dispatches_recipe_budget_and_records_completed_epochs(
    tmp_path, monkeypatch, recipe, budget, completed,
) -> None:
    pytest.importorskip("torch")
    import json
    from types import SimpleNamespace

    import numpy as np

    from scripts import experiment_obstruction_architectures as experiment

    dataset = SimpleNamespace(
        captures=lambda task: [], partition_ids=lambda task, split: frozenset(),
        image=lambda capture: np.zeros((256, 256, 3), dtype=np.uint8),
    )
    rows = {
        split: [
            SimpleNamespace(capture_id=f"{split}-{label}", session_id=split, obstruction_label=label, image_sha256=label)
            for label in ("clear", "obstructed")
        ] for split in ("train", "validation", "test")
    }
    monkeypatch.setattr(experiment, "WholeBoardDataset", lambda root: dataset)
    monkeypatch.setattr(experiment, "split_captures", lambda captures, reserved, seed: rows)
    monkeypatch.setattr(experiment, "_build", lambda design: object())

    def train(*args, name, epochs, validation, **kwargs):
        assert name == recipe and epochs == budget
        if budget == 60:
            assert validation is not None
            assert validation[1].tolist() == [0, 1]
        else:
            assert validation is None
        return {"training_seconds": 1.0, "completed_epochs": completed, "selected_epoch": completed - (budget == 60)}

    monkeypatch.setattr(experiment, "_train", train)
    monkeypatch.setattr(experiment, "_export", lambda *args: (SimpleNamespace(model_digest="digest"), {"loss": 0.24}))
    workspace = tmp_path / "run"
    experiment.run(tmp_path / "dataset", workspace, candidate=recipe, device_name="cpu", train_only=True)
    record = json.loads((workspace / "training.json").read_text(encoding="utf-8"))
    assert record["epochs"] == budget
    assert record["models"][recipe]["completed_epochs"] == completed
    assert record["models"][recipe]["validation_metrics"]["loss"] == 0.24
    assert not (workspace / "report.json").exists()


def test_obstruction_scores_unknown_as_blocked_but_not_false_clear() -> None:
    pytest.importorskip("torch")
    from scripts.experiment_obstruction_architectures import count_decisions

    assert count_decisions(
        [0, 0, 0, 1, 1, 1], ["clear", "unknown", "obstructed", "clear", "unknown", "obstructed"],
    ) == {
        "clear_images": 3, "obstructed_images": 3, "false_blocks": 2,
        "false_clears": 1, "unknown_clear": 1, "unknown_obstructed": 1,
    }


@pytest.mark.parametrize("design", ["current", "multiscale"])
def test_obstruction_candidates_export_with_matching_opencv_probabilities(design, tmp_path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    from scripts.experiment_obstruction_architectures import _build, _export
    from src.chess_camera.obstruction_ai import prepare_obstruction_input

    images = np.random.default_rng(3).integers(0, 256, (2, 256, 256, 3), dtype=np.uint8)
    inputs = np.stack([prepare_obstruction_input(image) for image in images])
    model, _ = _export(_build(design), tmp_path / "test.onnx", inputs, np.array([0, 1]), images)
    assert 0 < model.predict(images[0]) < 1
