"""Reserve independent sessions and score exported whole-board models."""

import json
from collections import Counter
from itertools import chain, combinations
from pathlib import Path
from sqlite3 import Error as DatasetError
from typing import Sequence

import cv2
import numpy as np

from src.chess_camera.board_recognition import BoardRecognitionModel
from src.chess_camera.obstruction_ai import ObstructionAiModel
from src.chess_camera.whole_board_data import (
    CaptureTask,
    StoredCapture,
    WholeBoardDataset,
    parse_fen_piece_placement,
)


def _board_mask(capture: StoredCapture) -> np.ndarray:
    if capture.verification_status == "verified":
        return np.asarray(capture.training_mask, dtype=bool).reshape(8, 8)
    verified = capture.verified_squares if capture.verification_status == "partially_verified" else ()
    return np.asarray([
        included and index in verified
        for index, included in enumerate(capture.training_mask)
    ], dtype=bool).reshape(8, 8)


def reserve_holdout(
    dataset: WholeBoardDataset, task: CaptureTask, training: Sequence[StoredCapture],
) -> bool:
    if dataset.partition_ids(task, "test"):
        return False
    by_session: dict[str, list[StoredCapture]] = {}
    for capture in sorted(training, key=lambda item: item.captured_at, reverse=True):
        by_session.setdefault(capture.session_id, []).append(capture)
    sessions = list(by_session)
    choices = ((session,) for session in sessions)
    if task == "board":
        for (session,) in choices:
            if len(sessions) > 1 and any(
                capture.fen_piece_placement is not None
                and _board_mask(capture).all()
                and 0 < len(parse_fen_piece_placement(capture.fen_piece_placement)) < 64
                for capture in by_session[session]
            ):
                dataset.freeze_partition(task, "test", [
                    capture.capture_id for capture in by_session[session]
                ])
                return True
    else:
        counts = {
            session: Counter(capture.obstruction_label for capture in captures)
            for session, captures in by_session.items()
        }
        total = Counter(capture.obstruction_label for capture in training)
        for selected in chain(choices, combinations(sessions, 2)):
            if all(
                0 < sum(counts[session][label] for session in selected) < total[label]
                for label in ("clear", "obstructed")
            ):
                dataset.freeze_partition(task, "test", [
                    capture.capture_id for session in selected for capture in by_session[session]
                ])
                return True
    return False


def score_board(
    model: BoardRecognitionModel, dataset: WholeBoardDataset, captures: Sequence[StoredCapture],
) -> tuple[bool, str]:
    empty = occupied = correct_empty = correct_occupied = 0
    complete = correct_complete = covered = correct_colour = 0
    for capture in captures:
        mask = _board_mask(capture)
        if capture.fen_piece_placement is None or not mask.any():
            continue
        position = parse_fen_piece_placement(capture.fen_piece_placement)
        presence = np.zeros((8, 8), dtype=bool)
        white = presence.copy()
        for square, piece in position.items():
            presence[square] = True
            white[square] = piece.isupper()
        prediction = model.predict(dataset.image(capture))
        if not (np.isfinite(prediction.occupancy).all() and np.isfinite(prediction.white).all()):
            raise ValueError("Board Recognition AI returned non-finite holdout predictions.")
        expected_empty = mask & ~presence
        expected_occupied = mask & presence
        found_empty = prediction.occupancy <= model.occupancy_threshold - model.occupancy_uncertainty
        found_occupied = prediction.occupancy >= model.occupancy_threshold + model.occupancy_uncertainty
        empty += int(expected_empty.sum())
        occupied += int(expected_occupied.sum())
        correct_empty += int((expected_empty & found_empty).sum())
        correct_occupied += int((expected_occupied & found_occupied).sum())
        if mask.all():
            complete += 1
            correct_complete += int(np.all(np.where(presence, found_occupied, found_empty)))
        colour_probability = prediction.white.astype(np.float64)
        found_white = colour_probability >= model.colour_confidence_threshold
        found_black = colour_probability <= 1.0 - model.colour_confidence_threshold
        covered += int((expected_occupied & (found_white | found_black)).sum())
        correct_colour += int((expected_occupied & np.where(white, found_white, found_black)).sum())
    if not (empty and occupied and complete):
        return False, "Holdout needs trusted empty and occupied squares and fully labelled boards."
    balanced = (correct_empty / empty + correct_occupied / occupied) / 2
    exact = correct_complete / complete
    coverage = covered / occupied
    colour = correct_colour / covered if covered else 0.0
    return balanced >= 0.95 and exact >= 0.80 and coverage >= 0.95 and colour >= 0.95, (
        f"Holdout: balanced occupancy {balanced:.1%}, exact boards {correct_complete}/{complete}, "
        f"colour accuracy {colour:.1%}, colour coverage {coverage:.1%}."
    )


def score_obstruction(
    model: ObstructionAiModel, dataset: WholeBoardDataset, captures: Sequence[StoredCapture],
) -> tuple[bool, str]:
    clear = obstructed = correct_clear = correct_obstructed = false_clear = 0
    for capture in captures:
        label = capture.obstruction_label
        if capture.verification_status != "verified" or label not in ("clear", "obstructed"):
            continue
        decision = model.classify(model.predict(dataset.image(capture)))
        if label == "clear":
            clear += 1
            correct_clear += int(decision == "clear")
        else:
            obstructed += 1
            correct_obstructed += int(decision == "obstructed")
            false_clear += int(decision == "clear")
    if not (clear and obstructed):
        return False, "Holdout needs verified clear and obstructed observations."
    return false_clear == 0 and correct_clear / clear >= 0.75 and correct_obstructed / obstructed >= 0.75, (
        f"Holdout: clear {correct_clear}/{clear}, obstructed {correct_obstructed}/{obstructed}, "
        f"false clears {false_clear}."
    )


def report_holdout(
    dataset: WholeBoardDataset, task: CaptureTask, output: Path, ids: frozenset[str],
) -> None:
    try:
        captures = [capture for capture in dataset.captures(task) if capture.capture_id in ids] if ids else []
        if not ids:
            passed, message = False, "No independent holdout could be reserved."
        elif len(captures) != len(ids):
            passed, message = False, "Reserved holdout captures were removed during training."
        elif task == "board":
            passed, message = score_board(BoardRecognitionModel(output), dataset, captures)
        else:
            passed, message = score_obstruction(ObstructionAiModel(output), dataset, captures)
    except (DatasetError, OSError, ValueError, cv2.error) as error:
        passed, message = False, f"Could not evaluate the holdout: {error}"
    output.with_suffix(".evaluation.json").write_text(
        json.dumps({"passed": passed, "message": message}), encoding="utf-8",
    )
