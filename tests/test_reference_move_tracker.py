from types import SimpleNamespace
from typing import Literal
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from src.chess_camera.board_detector import ImageArray
from src.chess_camera.chess_position import (
    PiecePositionSynchronizer,
    starting_occupied_squares,
)
from src.chess_camera.legal_game import LegalGame, LegalMoveSignature
from src.chess_camera.lichess_game_controller import LichessGameController
from src.chess_camera.board_recognition import (
    BoardProbabilities,
    PieceColorClassification,
)
from src.chess_camera.reference_move_tracker import (
    ReferenceMoveTracker,
    ReferenceTrackerUpdate,
    _has_large_obstruction,
    _matches_signature_result_state,
    square_change_scores,
)


def _camera_grid(size: int = 800) -> np.ndarray:
    coordinates = np.linspace(0, size - 1, 9, dtype=np.float32)
    x_grid, y_grid = np.meshgrid(coordinates, coordinates)
    return np.stack((x_grid, y_grid), axis=2)


def _empty_board() -> np.ndarray:
    image = np.zeros((800, 800, 3), dtype=np.uint8)
    for row in range(8):
        for column in range(8):
            image[
                row * 100 : (row + 1) * 100,
                column * 100 : (column + 1) * 100,
            ] = (
                (190, 210, 225)
                if (row + column) % 2 == 0
                else (65, 90, 120)
            )
    return image


def _draw_piece(
    image: np.ndarray,
    square: tuple[int, int],
    color: tuple[int, int, int] = (20, 20, 20),
) -> None:
    row, column = square
    cv2.circle(
        image,
        (column * 100 + 50, row * 100 + 55),
        28,
        color,
        -1,
        cv2.LINE_AA,
    )
    cv2.circle(
        image,
        (column * 100 + 50, row * 100 + 30),
        18,
        color,
        -1,
        cv2.LINE_AA,
    )


class _SyntheticPieceColourModel:
    occupancy_threshold = 0.5
    occupancy_uncertainty = 0.05
    colour_confidence_threshold = 0.8
    model_digest = "synthetic"

    def predict(self, canonical: ImageArray) -> BoardProbabilities:
        board = canonical[200:1000, 200:1000]
        white = np.zeros((8, 8), np.float32)
        for row in range(8):
            for column in range(8):
                square = board[
                    row * 100 : (row + 1) * 100,
                    column * 100 : (column + 1) * 100,
                ]
                white[row, column] = (
                    1.0
                    if float(np.mean(square[40:60, 40:60])) > 150
                    else 0.0
                )
        return BoardProbabilities(np.ones((8, 8), np.float32), white)


@pytest.fixture(autouse=True)
def _use_synthetic_piece_colour_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "src.chess_camera.reference_move_tracker.BoardRecognitionModel",
        _SyntheticPieceColourModel,
    )
    monkeypatch.setattr(
        "src.chess_camera.board_recognition.canonical_board_image",
        lambda frame, _grid, _turns: np.pad(
            frame,
            ((200, 200), (200, 200), (0, 0)),
        ),
    )


def _synthetic_occupied_squares(
    frame: np.ndarray,
) -> frozenset[tuple[int, int]]:
    empty = _empty_board()
    return frozenset(
        (row, column)
        for row in range(8)
        for column in range(8)
        if float(np.mean(np.abs(
            frame[
                row * 100 : (row + 1) * 100,
                column * 100 : (column + 1) * 100,
            ].astype(np.int16)
            - empty[
                row * 100 : (row + 1) * 100,
                column * 100 : (column + 1) * 100,
            ].astype(np.int16)
        ))) > 1.0
    )


def _accepted_update(
    tracker: ReferenceMoveTracker,
    image: np.ndarray,
    position: dict[tuple[int, int], str],
    legal_signatures: tuple = (),
    *,
    required_signature: LegalMoveSignature | None = None,
    compound_signatures: tuple[LegalMoveSignature, ...] = (),
    allow_destination_inference: bool = False,
    settled_occupied_squares: frozenset[tuple[int, int]] | None = None,
) -> object:
    update = None
    observed_occupied_squares = settled_occupied_squares
    for _index in range(5):
        update = tracker.observe(
            image,
            _camera_grid(),
            0,
            position,
            legal_signatures,
            required_signature=required_signature,
            compound_signatures=compound_signatures,
            allow_destination_inference=allow_destination_inference,
            settled_occupied_squares=observed_occupied_squares,
        )
        if (
            observed_occupied_squares is None
            and (
                update.state == "ambiguous"
                or update.state.startswith("pending-")
            )
        ):
            observed_occupied_squares = _synthetic_occupied_squares(image)
        if update.state in (
            "accepted",
            "compound-accepted",
            "compound-correction",
            "compound-correction-restored",
            "illegal-relocation",
            "illegal-board-change",
        ):
            return update
    assert update is not None
    return update


def test_tracker_records_observation_timing_and_last_state() -> None:
    tracker = ReferenceMoveTracker()

    assert tracker.observe(_empty_board(), _camera_grid(), 0, {}).state == (
        "uninitialized"
    )
    assert tracker.last_state == "uninitialized"

    tracker.set_reference(_empty_board(), _camera_grid(), 0)
    with pytest.raises(ValueError):
        tracker.observe(
            _empty_board(),
            np.zeros((2, 2, 2), dtype=np.float32),
            0,
            {},
        )

    assert tracker.observation_count == 2
    assert tracker.last_state is None
    assert tracker.last_observation_seconds >= 0.0


def test_staged_reference_remains_provisional_until_commit() -> None:
    tracker = ReferenceMoveTracker()
    reference = _empty_board()
    moved = reference.copy()
    _draw_piece(moved, (3, 1), (255, 255, 255))
    move = ((6, 4), (3, 1))
    tracker.set_reference(reference, _camera_grid(), 0)

    tracker.stage_accepted_reference(moved, _camera_grid(), 0, move)

    np.testing.assert_array_equal(tracker.reference, reference)
    tracker.commit_accepted(move)
    np.testing.assert_allclose(tracker.reference, moved, atol=3)


def test_required_signature_accepts_exact_geometric_relocation() -> None:
    game = LegalGame(
        "rnb1k2r/ppB1nppp/1bp1p3/3p4/3P4/2P2NP1/"
        "PP2PPBP/RN1Q1RK1 b kq - 0 8"
    )
    signature = game.legal_move_signature("e8f8")
    reference = _empty_board()
    for square, piece in game.position.items():
        _draw_piece(
            reference,
            square,
            (255, 255, 255) if piece.isupper() else (20, 20, 20),
        )
    moved = reference.copy()
    empty = _empty_board()
    for square in (signature.source, signature.destination):
        row, column = square
        moved[
            row * 100 : (row + 1) * 100,
            column * 100 : (column + 1) * 100,
        ] = empty[
            row * 100 : (row + 1) * 100,
            column * 100 : (column + 1) * 100,
        ]
    _draw_piece(moved, signature.destination)
    tracker = ReferenceMoveTracker()
    tracker.set_reference(reference, _camera_grid(), 0)

    with patch(
        "src.chess_camera.reference_move_tracker."
        "match_legal_move_signature",
        return_value=SimpleNamespace(signature=None),
    ):
        update = _accepted_update(
            tracker,
            moved,
            game.position,
            (signature,),
            required_signature=signature,
        )

    assert update.state == "accepted"
    assert update.move == (signature.source, signature.destination)


def test_compound_signature_accepts_only_clear_final_two_ply_position() -> None:
    controller = LichessGameController(
        "game1234",
        "startpos",
        "black",
        "Opponent",
    )
    controller.accept_server_history(())
    controller.accept_server_history(("e2e4",))
    expected = controller.expected_signature
    assert expected is not None
    candidate = next(
        item
        for item in controller.compound_move_candidates
        if item.reply_signature.uci == "e7e5"
    )
    reference = _empty_board()
    for square, piece in controller.physical_position.items():
        _draw_piece(
            reference,
            square,
            (255, 255, 255) if piece.isupper() else (20, 20, 20),
        )
    final = _empty_board()
    for square, piece in candidate.final_result.position.items():
        _draw_piece(
            final,
            square,
            (255, 255, 255) if piece.isupper() else (20, 20, 20),
        )
    tracker = ReferenceMoveTracker()
    tracker.set_reference(reference, _camera_grid(), 0)

    update = _accepted_update(
        tracker,
        final,
        controller.physical_position,
        (expected,),
        required_signature=expected,
        compound_signatures=(candidate.verification_signature,),
    )

    assert update.state == "compound-accepted"
    assert update.move == ((1, 4), (3, 4))
    assert update.compound_uci == "e7e5"
    np.testing.assert_array_equal(tracker.reference, reference)

    subset_tracker = ReferenceMoveTracker()
    subset_tracker.set_reference(reference, _camera_grid(), 0)
    with patch(
        "src.chess_camera.reference_move_tracker."
        "match_legal_move_signature",
        return_value=SimpleNamespace(
            signature=expected,
            candidates=(
                SimpleNamespace(signature=expected),
                SimpleNamespace(signature=candidate.verification_signature),
            ),
        ),
    ):
        subset_update = _accepted_update(
            subset_tracker,
            final,
            controller.physical_position,
            (expected,),
            required_signature=expected,
            compound_signatures=(candidate.verification_signature,),
        )

    assert subset_update.state == "compound-accepted"
    assert subset_update.compound_uci == "e7e5"

    obstructed_tracker = ReferenceMoveTracker()
    obstructed_tracker.set_reference(reference, _camera_grid(), 0)
    opponent_move = (
        candidate.opponent_signature.source,
        candidate.opponent_signature.destination,
    )
    with patch(
        "src.chess_camera.reference_move_tracker."
        "_has_released_piece_footprint",
        side_effect=lambda _reference, _candidate, move, **_kwargs: (
            move != opponent_move
        ),
    ):
        obstructed_updates = [
            obstructed_tracker.observe(
                final,
                _camera_grid(),
                0,
                controller.physical_position,
                (expected,),
                required_signature=expected,
                compound_signatures=(candidate.verification_signature,),
            )
            for _index in range(5)
        ]

    assert any(
        item.state == "waiting-for-clear" for item in obstructed_updates
    )
    assert all(
        item.state != "compound-accepted" for item in obstructed_updates
    )


def test_required_signature_rejects_different_geometric_relocation() -> None:
    game = LegalGame(
        "rnb1k2r/ppB1nppp/1bp1p3/3p4/3P4/2P2NP1/"
        "PP2PPBP/RN1Q1RK1 b kq - 0 8"
    )
    signature = game.legal_move_signature("e8f8")
    source = signature.source
    destination = (0, 3)
    reference = _empty_board()
    for square, piece in game.position.items():
        _draw_piece(
            reference,
            square,
            (225, 225, 225) if piece.isupper() else (20, 20, 20),
        )
    moved = reference.copy()
    empty = _empty_board()
    for square in (source, destination):
        row, column = square
        moved[
            row * 100 : (row + 1) * 100,
            column * 100 : (column + 1) * 100,
        ] = empty[
            row * 100 : (row + 1) * 100,
            column * 100 : (column + 1) * 100,
        ]
    _draw_piece(moved, destination)
    tracker = ReferenceMoveTracker()
    tracker.set_reference(reference, _camera_grid(), 0)

    update = _accepted_update(
        tracker,
        moved,
        game.position,
        (signature,),
        required_signature=signature,
    )

    assert update.state == "illegal-relocation"
    assert update.move == (source, destination)


def test_compound_correction_commits_only_proven_opponent_move() -> None:
    controller = LichessGameController(
        "game1234",
        "startpos",
        "white",
        "Opponent",
        physical_fen=(
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/"
            "RNBQKBNR b KQkq - 0 1"
        ),
    )
    controller.accept_server_history(("e2e4",))
    controller.accept_server_history(("e2e4", "e7e5"))
    expected = controller.expected_signature
    opponent_result = controller.pending_result
    assert expected is not None
    assert opponent_result is not None

    reference = _empty_board()
    for square, piece in controller.physical_position.items():
        _draw_piece(
            reference,
            square,
            (255, 255, 255) if piece.isupper() else (20, 20, 20),
        )
    incorrect_position = dict(opponent_result.position)
    incorrect_position[(3, 5)] = incorrect_position.pop((6, 5))
    incorrect = _empty_board()
    for square, piece in incorrect_position.items():
        _draw_piece(
            incorrect,
            square,
            (255, 255, 255) if piece.isupper() else (20, 20, 20),
        )
    tracker = ReferenceMoveTracker()
    tracker.set_reference(reference, _camera_grid(), 0)

    update = _accepted_update(
        tracker,
        incorrect,
        controller.physical_position,
        (expected,),
        required_signature=expected,
        compound_signatures=tuple(
            candidate.verification_signature
            for candidate in controller.compound_move_candidates
        ),
    )

    assert update.state == "compound-correction"
    assert update.opponent_move_proven is True
    assert update.correction_moves[-1] == ((6, 5), (3, 5))
    assert update.correction_squares == ((6, 5), (3, 5))
    np.testing.assert_array_equal(tracker.reference, reference)

    opponent_only = _empty_board()
    for square, piece in opponent_result.position.items():
        _draw_piece(
            opponent_only,
            square,
            (255, 255, 255) if piece.isupper() else (20, 20, 20),
        )
    restored = _accepted_update(
        tracker,
        opponent_only,
        opponent_result.position,
    )

    assert restored.state == "compound-correction-restored"
    tracker.commit_compound_correction_reference()
    np.testing.assert_allclose(
        tracker.reference,
        opponent_only,
        atol=2,
    )


def test_compound_correction_rejects_both_when_opponent_move_is_wrong() -> None:
    controller = LichessGameController(
        "game1234",
        "startpos",
        "white",
        "Opponent",
        physical_fen=(
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/"
            "RNBQKBNR b KQkq - 0 1"
        ),
    )
    controller.accept_server_history(("e2e4",))
    controller.accept_server_history(("e2e4", "e7e5"))
    expected = controller.expected_signature
    assert expected is not None

    reference = _empty_board()
    for square, piece in controller.physical_position.items():
        _draw_piece(
            reference,
            square,
            (255, 255, 255) if piece.isupper() else (20, 20, 20),
        )
    incorrect_position = dict(controller.physical_position)
    incorrect_position[(2, 4)] = incorrect_position.pop((1, 4))
    incorrect_position[(5, 5)] = incorrect_position.pop((6, 5))
    incorrect = _empty_board()
    for square, piece in incorrect_position.items():
        _draw_piece(
            incorrect,
            square,
            (255, 255, 255) if piece.isupper() else (20, 20, 20),
        )
    tracker = ReferenceMoveTracker()
    tracker.set_reference(reference, _camera_grid(), 0)

    update = _accepted_update(
        tracker,
        incorrect,
        controller.physical_position,
        (expected,),
        required_signature=expected,
        compound_signatures=tuple(
            candidate.verification_signature
            for candidate in controller.compound_move_candidates
        ),
    )

    assert update.state == "compound-correction"
    assert update.opponent_move_proven is False
    assert update.correction_moves == (
        ((1, 4), (2, 4)),
        ((6, 5), (5, 5)),
    )
    assert update.correction_squares == (
        (1, 4),
        (2, 4),
        (6, 5),
        (5, 5),
    )
    np.testing.assert_array_equal(tracker.reference, reference)


def test_change_scores_localize_source_and_destination() -> None:
    source = (0, 1)
    destination = (0, 3)
    reference = _empty_board()
    _draw_piece(reference, source)
    moved = _empty_board()
    _draw_piece(moved, destination)

    scores = square_change_scores(reference, moved)
    ranked = sorted(
        (
            (float(scores[row, column]), (row, column))
            for row in range(8)
            for column in range(8)
        ),
        reverse=True,
    )

    assert {ranked[0][1], ranked[1][1]} == {source, destination}
    assert ranked[1][0] > ranked[2][0] + 0.025


def _adjacent_queen_residual(
    retained_piece: str,
) -> tuple[np.ndarray, np.ndarray, dict[tuple[int, int], str]]:
    source = (6, 3)
    retained = (7, 3)
    destination = (2, 7)
    reference = _empty_board()
    moved = _empty_board()
    _draw_piece(reference, retained, (235, 235, 235))
    _draw_piece(moved, retained, (235, 235, 235))
    _draw_piece(reference, source)
    _draw_piece(moved, destination)
    cv2.rectangle(
        reference,
        (315, 700),
        (385, 748),
        (20, 20, 20),
        -1,
    )
    return (
        reference,
        moved,
        {source: "q", retained: retained_piece},
    )


def test_retained_opposite_piece_resolves_adjacent_residual() -> None:
    reference, moved, position = _adjacent_queen_residual("Q")
    tracker = ReferenceMoveTracker()
    tracker.set_reference(reference, _camera_grid(), 0)

    update = _accepted_update(tracker, moved, position)

    assert update.state == "accepted"
    assert update.move == ((6, 3), (2, 7))


def test_same_color_adjacent_residual_remains_ambiguous() -> None:
    reference, moved, position = _adjacent_queen_residual("r")
    tracker = ReferenceMoveTracker()
    tracker.set_reference(reference, _camera_grid(), 0)

    update = _accepted_update(tracker, moved, position)

    assert update.state == "ambiguous"
    assert update.move is None


def test_accepts_non_legal_single_piece_relocation() -> None:
    source = (0, 1)
    destination = (0, 3)
    reference = _empty_board()
    _draw_piece(reference, source)
    moved = _empty_board()
    _draw_piece(moved, destination)
    tracker = ReferenceMoveTracker()
    tracker.set_reference(reference, _camera_grid(), 0)

    update = _accepted_update(tracker, moved, {source: "n"})

    assert update.state == "accepted"
    assert update.move == (source, destination)
    np.testing.assert_array_equal(tracker.reference, reference)
    tracker.commit_accepted(update.move)
    np.testing.assert_allclose(tracker.reference, moved, atol=3)


def test_obstruction_suspension_preserves_first_candidate_observation() -> None:
    source = (2, 2)
    destination = (3, 4)
    reference = _empty_board()
    _draw_piece(reference, source)
    moved = _empty_board()
    _draw_piece(moved, destination)
    tracker = ReferenceMoveTracker(settled_observations=1)
    tracker.set_reference(reference, _camera_grid(), 0)

    candidate = tracker.observe(
        moved,
        _camera_grid(),
        0,
        {source: "n"},
    )
    tracker.suspend_for_obstruction()
    accepted = tracker.observe(
        moved,
        _camera_grid(),
        0,
        {source: "n"},
    )

    assert candidate.state == "candidate"
    assert accepted.state == "accepted"
    assert accepted.move == (source, destination)


def test_obstruction_suspension_does_not_confirm_a_different_move() -> None:
    source = (2, 2)
    first_destination = (3, 4)
    second_destination = (3, 0)
    reference = _empty_board()
    _draw_piece(reference, source)
    first_move = _empty_board()
    _draw_piece(first_move, first_destination)
    second_move = _empty_board()
    _draw_piece(second_move, second_destination)
    tracker = ReferenceMoveTracker(settled_observations=1)
    tracker.set_reference(reference, _camera_grid(), 0)

    first_candidate = tracker.observe(
        first_move,
        _camera_grid(),
        0,
        {source: "n"},
    )
    tracker.suspend_for_obstruction()
    different_candidate = tracker.observe(
        second_move,
        _camera_grid(),
        0,
        {source: "n"},
    )

    assert first_candidate.state == "candidate"
    assert different_candidate.state == "candidate"
    assert different_candidate.move is None
    assert "c6-a5 (1/2)" in different_candidate.message


def test_obstruction_suspension_preserves_staged_accepted_reference() -> None:
    source = (2, 2)
    destination = (3, 4)
    reference = _empty_board()
    _draw_piece(reference, source)
    moved = _empty_board()
    _draw_piece(moved, destination)
    tracker = ReferenceMoveTracker(settled_observations=1)
    tracker.set_reference(reference, _camera_grid(), 0)

    candidate = tracker.observe(moved, _camera_grid(), 0, {source: "n"})
    accepted = tracker.observe(moved, _camera_grid(), 0, {source: "n"})
    tracker.suspend_for_obstruction()
    tracker.commit_accepted((source, destination))

    assert candidate.state == "candidate"
    assert accepted.state == "accepted"
    np.testing.assert_allclose(tracker.reference, moved, atol=3)


@pytest.mark.parametrize(
    ("fen", "source", "destination", "uci", "moving_piece"),
    (
        (
            "4k3/8/8/8/1n6/P7/8/4K3 w - - 0 1",
            (5, 0),
            (4, 1),
            "a3b4",
            "P",
        ),
        (
            "4k3/8/8/8/1n6/3Q4/8/4K3 b - - 0 1",
            (4, 1),
            (5, 3),
            "b4d3",
            "n",
        ),
    ),
)
def test_legal_signature_tracker_accepts_ordinary_capture(
    fen: str,
    source: tuple[int, int],
    destination: tuple[int, int],
    uci: str,
    moving_piece: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    game = LegalGame(fen)
    reference = _empty_board()
    for square, piece in game.position.items():
        _draw_piece(
            reference,
            square,
            (225, 225, 225) if piece.isupper() else (20, 20, 20),
        )
    moved = reference.copy()
    empty = _empty_board()
    for square in (source, destination):
        row, column = square
        moved[
            row * 100 : (row + 1) * 100,
            column * 100 : (column + 1) * 100,
        ] = empty[
            row * 100 : (row + 1) * 100,
            column * 100 : (column + 1) * 100,
        ]
    _draw_piece(
        moved,
        destination,
        (225, 225, 225) if moving_piece.isupper() else (20, 20, 20),
    )
    tracker = ReferenceMoveTracker()
    tracker.set_reference(reference, _camera_grid(), 0)
    monkeypatch.setattr(
        tracker,
        "classify_piece_colors",
        lambda *_args, **_kwargs: pytest.fail(
            "Exact unique capture geometry must not require occupancy or colour."
        ),
    )

    update = None
    candidate_seen = False
    for _index in range(6):
        update = tracker.observe(
            moved,
            _camera_grid(),
            0,
            game.position,
            game.legal_move_signatures,
        )
        if update.state == "candidate":
            candidate_seen = True
            assert update.decision_details is not None
            assert update.decision_details["uci"] == uci
        if update.state == "accepted":
            break

    assert update is not None
    assert candidate_seen
    assert update.state == "accepted"
    assert update.move == (source, destination)
    assert update.decision_details is not None
    assert update.decision_details["source_occupancy"] == "unavailable"
    assert update.decision_details["destination_colour"] == "unavailable"
    signature = next(
        signature
        for signature in game.legal_move_signatures
        if signature.uci == uci
    )
    assert signature.kind == "capture"


@pytest.mark.parametrize(
    "piece_colour",
    ("white", "black", "uncertain"),
)
def test_rook_capture_records_board_colour_at_occupied_destination(
    piece_colour: Literal["white", "black", "uncertain"],
) -> None:
    class Model:
        occupancy_threshold = 0.5
        occupancy_uncertainty = 0.05
        colour_confidence_threshold = 0.8
        model_digest = "capture-colour"

        def predict(self, _canonical: ImageArray) -> BoardProbabilities:
            white = np.full((8, 8), 0.5, np.float32)
            white[destination] = {
                "white": 0.9,
                "black": 0.1,
                "uncertain": 0.5,
            }[piece_colour]
            return BoardProbabilities(np.ones((8, 8), np.float32), white)

    game = LegalGame("4k3/8/8/8/1p6/8/8/1R2K3 w - - 0 1")
    source = (7, 1)
    destination = (4, 1)
    reference = _empty_board()
    for square, piece in game.position.items():
        _draw_piece(
            reference,
            square,
            (255, 255, 255) if piece.isupper() else (20, 20, 20),
        )
    moved = reference.copy()
    empty = _empty_board()
    for square in (source, destination):
        row, column = square
        moved[
            row * 100 : (row + 1) * 100,
            column * 100 : (column + 1) * 100,
        ] = empty[
            row * 100 : (row + 1) * 100,
            column * 100 : (column + 1) * 100,
        ]
    _draw_piece(moved, destination, (255, 255, 255))
    tracker = ReferenceMoveTracker(piece_colour_model=Model())
    tracker.set_reference(reference, _camera_grid(), 0)
    occupied = frozenset(game.position) - {source}

    update = _accepted_update(
        tracker,
        moved,
        game.position,
        game.legal_move_signatures,
        settled_occupied_squares=occupied,
    )

    assert update.state == "accepted"
    assert update.occupancy_head_used
    assert update.colour_model_digest == "capture-colour"
    assert update.uncertain_colour_predictions == len(occupied) - (piece_colour != "uncertain")
    assert update.move == (source, destination)
    assert update.decision_details is not None
    assert (
        update.decision_details["verification"]
        == "stable-unique-capture"
    )
    assert update.decision_details["destination_colour"] == piece_colour
    assert update.decision_details["destination_colour_disagreed"] is (
        piece_colour != "white"
    )


@pytest.mark.parametrize(
    "destination_white_probability",
    (0.9, 0.1, 0.5),
)
def test_unique_capture_uses_raw_destination_colour_when_occupancy_misses_it(
    destination_white_probability: float,
) -> None:
    source = (7, 1)
    destination = (4, 1)

    class Model:
        occupancy_threshold = 0.5
        occupancy_uncertainty = 0.05
        colour_confidence_threshold = 0.8
        model_digest = "capture-colour"

        def predict(self, _canonical: ImageArray) -> BoardProbabilities:
            white = np.full((8, 8), 0.5, np.float32)
            white[destination] = destination_white_probability
            return BoardProbabilities(np.ones((8, 8), np.float32), white)

    game = LegalGame("4k3/8/8/8/1p6/8/8/1R2K3 w - - 0 1")
    reference = _empty_board()
    for square, piece in game.position.items():
        _draw_piece(
            reference,
            square,
            (255, 255, 255) if piece.isupper() else (20, 20, 20),
        )
    moved = reference.copy()
    empty = _empty_board()
    for square in (source, destination):
        row, column = square
        moved[
            row * 100 : (row + 1) * 100,
            column * 100 : (column + 1) * 100,
        ] = empty[
            row * 100 : (row + 1) * 100,
            column * 100 : (column + 1) * 100,
        ]
    _draw_piece(moved, destination, (255, 255, 255))
    tracker = ReferenceMoveTracker(piece_colour_model=Model())
    tracker.set_reference(reference, _camera_grid(), 0)
    occupied_without_destination = frozenset(game.position) - {
        source,
        destination,
    }

    update = _accepted_update(
        tracker,
        moved,
        game.position,
        game.legal_move_signatures,
        settled_occupied_squares=occupied_without_destination,
    )

    assert update.state == "accepted"
    assert update.move == (source, destination)
    assert update.decision_details is not None
    assert (
        update.decision_details["verification"]
        == "stable-unique-capture"
    )


def test_exact_bishop_capture_accepts_despite_opposite_destination_colour(
) -> None:
    source = (0, 2)
    destination = (5, 7)

    class Model:
        occupancy_threshold = 0.5
        occupancy_uncertainty = 0.05
        colour_confidence_threshold = 0.8
        model_digest = "capture-colour"

        def predict(self, _canonical: ImageArray) -> BoardProbabilities:
            white = np.full((8, 8), 0.5, np.float32)
            white[destination] = 0.9
            return BoardProbabilities(np.ones((8, 8), np.float32), white)

    game = LegalGame(
        "rnbqkbnr/pp2pppp/3p4/3N4/5P2/4P1PB/P1PP3P/"
        "q1BQK1NR b Kkq - 1 7"
    )
    reference = _empty_board()
    for square, piece in game.position.items():
        _draw_piece(
            reference,
            square,
            (255, 255, 255) if piece.isupper() else (20, 20, 20),
        )
    moved = reference.copy()
    empty = _empty_board()
    for square in (source, destination):
        row, column = square
        moved[
            row * 100 : (row + 1) * 100,
            column * 100 : (column + 1) * 100,
        ] = empty[
            row * 100 : (row + 1) * 100,
            column * 100 : (column + 1) * 100,
        ]
    _draw_piece(moved, destination, (20, 20, 20))
    tracker = ReferenceMoveTracker(piece_colour_model=Model())
    tracker.set_reference(reference, _camera_grid(), 0)

    update = _accepted_update(
        tracker,
        moved,
        game.position,
        game.legal_move_signatures,
        settled_occupied_squares=frozenset(game.position) - {source},
    )

    assert update.state == "accepted"
    assert update.move == (source, destination)
    assert update.decision_details is not None
    assert update.decision_details["destination_colour"] == "white"
    assert update.decision_details["destination_colour_disagreed"] is True


def test_exact_ordinary_signature_skips_piece_color_classification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    game = LegalGame()
    source = (6, 3)
    destination = (4, 3)
    reference = _empty_board()
    for square, piece in game.position.items():
        _draw_piece(
            reference,
            square,
            (225, 225, 225) if piece.isupper() else (20, 20, 20),
        )
    moved = reference.copy()
    empty = _empty_board()
    for square in (source, destination):
        row, column = square
        moved[
            row * 100 : (row + 1) * 100,
            column * 100 : (column + 1) * 100,
        ] = empty[
            row * 100 : (row + 1) * 100,
            column * 100 : (column + 1) * 100,
        ]
    _draw_piece(moved, destination, (225, 225, 225))
    tracker = ReferenceMoveTracker()
    tracker.set_reference(reference, _camera_grid(), 0)
    monkeypatch.setattr(
        tracker,
        "classify_piece_colors",
        lambda *_args, **_kwargs: pytest.fail(
            "Exact ordinary geometry must not classify piece colors."
        ),
    )

    update = _accepted_update(
        tracker,
        moved,
        game.position,
        game.physical_move_signatures,
        settled_occupied_squares=frozenset(game.position) - {source} | {destination},
    )
    assert update.state == "accepted"
    assert update.move == (source, destination)
    assert not update.occupancy_head_used
    assert update.colour_model_digest is None


def test_occupancy_overrides_only_destination_footprint_ratio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    game = LegalGame()
    source = (6, 3)
    destination = (4, 3)
    reference = _empty_board()
    for square, piece in game.position.items():
        _draw_piece(
            reference,
            square,
            (225, 225, 225) if piece.isupper() else (20, 20, 20),
        )
    moved = reference.copy()
    empty = _empty_board()
    for square in (source, destination):
        row, column = square
        moved[
            row * 100 : (row + 1) * 100,
            column * 100 : (column + 1) * 100,
        ] = empty[
            row * 100 : (row + 1) * 100,
            column * 100 : (column + 1) * 100,
        ]
    _draw_piece(moved, destination, (225, 225, 225))
    occupied_after = frozenset(
        set(game.position) - {source} | {destination}
    )

    def footprint_check(
        *_args: object,
        allow_large_destination_ratio: bool = False,
        **_kwargs: object,
    ) -> bool:
        return allow_large_destination_ratio

    monkeypatch.setattr(
        "src.chess_camera.reference_move_tracker."
        "_has_released_piece_footprint",
        footprint_check,
    )
    tracker = ReferenceMoveTracker()
    tracker.set_reference(reference, _camera_grid(), 0)

    accepted = _accepted_update(
        tracker,
        moved,
        game.position,
        game.physical_move_signatures,
        settled_occupied_squares=occupied_after,
    )

    assert accepted.state == "accepted"
    assert accepted.move == (source, destination)
    assert accepted.decision_details is not None
    assert (
        accepted.decision_details["footprint_verification"]
        == "occupancy"
    )

    tracker = ReferenceMoveTracker()
    tracker.set_reference(reference, _camera_grid(), 0)
    missing_destination_updates = [
        tracker.observe(
            moved,
            _camera_grid(),
            0,
            game.position,
            game.physical_move_signatures,
            settled_occupied_squares=occupied_after - {destination},
        )
        for _index in range(5)
    ]

    assert any(
        update.state == "waiting-for-clear"
        for update in missing_destination_updates
    )
    assert all(
        update.state != "accepted"
        for update in missing_destination_updates
    )


def test_offline_destination_inference_accepts_low_contrast_pawn_move() -> None:
    game = LegalGame()
    low_contrast_white = (200, 220, 235)
    reference = _empty_board()
    for square, piece in game.position.items():
        _draw_piece(
            reference,
            square,
            low_contrast_white if piece.isupper() else (20, 20, 20),
        )
    moved = reference.copy()
    moved[600:700, 400:500] = _empty_board()[600:700, 400:500]
    _draw_piece(moved, (5, 4), low_contrast_white)

    results = []
    for allow_inference in (False, True):
        tracker = ReferenceMoveTracker()
        tracker.set_reference(reference, _camera_grid(), 0)
        results.append(
            _accepted_update(
                tracker,
                moved,
                game.position,
                game.physical_move_signatures,
                allow_destination_inference=allow_inference,
            )
        )
    without_inference, with_inference = results

    assert without_inference.state != "accepted"
    assert with_inference.state == "accepted"
    assert with_inference.move == ((6, 4), (5, 4))
    assert with_inference.decision_details is not None
    assert (
        with_inference.decision_details["verification"]
        == "destination-inferred"
    )


def test_two_action_capture_waits_for_attacker_before_accepting() -> None:
    game = LegalGame("4k3/8/8/8/1n6/P7/8/4K3 w - - 0 1")
    source = (5, 0)
    destination = (4, 1)
    reference = _empty_board()
    for square, piece in game.position.items():
        _draw_piece(
            reference,
            square,
            (225, 225, 225) if piece.isupper() else (20, 20, 20),
        )
    empty = _empty_board()
    captured_piece_removed = reference.copy()
    row, column = destination
    captured_piece_removed[
        row * 100 : (row + 1) * 100,
        column * 100 : (column + 1) * 100,
    ] = empty[
        row * 100 : (row + 1) * 100,
        column * 100 : (column + 1) * 100,
    ]
    tracker = ReferenceMoveTracker()
    tracker.set_reference(reference, _camera_grid(), 0)

    pending = _accepted_update(
        tracker,
        captured_piece_removed,
        game.position,
        game.physical_move_signatures,
    )

    assert pending.state == "pending-capture"
    assert pending.move is None
    assert "removed from b4" in pending.message
    assert "from a3" in pending.message
    assert game.fen == "4k3/8/8/8/1n6/P7/8/4K3 w - - 0 1"
    np.testing.assert_array_equal(tracker.reference, reference)

    restored = _accepted_update(
        tracker,
        reference,
        game.position,
        game.physical_move_signatures,
    )

    assert restored.state == "watching"
    pending_again = _accepted_update(
        tracker,
        captured_piece_removed,
        game.position,
        game.physical_move_signatures,
    )
    assert pending_again.state == "pending-capture"

    completed = captured_piece_removed.copy()
    row, column = source
    completed[
        row * 100 : (row + 1) * 100,
        column * 100 : (column + 1) * 100,
    ] = empty[
        row * 100 : (row + 1) * 100,
        column * 100 : (column + 1) * 100,
    ]
    _draw_piece(completed, destination, (225, 225, 225))

    accepted = _accepted_update(
        tracker,
        completed,
        game.position,
        game.physical_move_signatures,
    )

    assert accepted.state == "accepted"
    assert accepted.move == (source, destination)


def test_king_first_castling_relocation_waits_when_visual_match_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.chess_camera.reference_move_tracker as tracker_module
    from src.chess_camera.legal_signature_matcher import PendingCastlingMatch

    monkeypatch.setattr(
        tracker_module,
        "match_pending_castling",
        lambda *_args, **_kwargs: PendingCastlingMatch(
            None,
            None,
            None,
            "Visual castling match unavailable.",
        ),
    )
    game = LegalGame("4k3/8/8/8/8/8/8/4K2R w K - 0 1")
    king_source = (7, 4)
    king_destination = (7, 6)
    rook_source = (7, 7)
    rook_destination = (7, 5)
    reference = _empty_board()
    for square, piece in game.position.items():
        _draw_piece(
            reference,
            square,
            (225, 225, 225) if piece.isupper() else (20, 20, 20),
        )
    empty = _empty_board()
    king_moved = reference.copy()
    king_moved[
        king_source[0] * 100 : (king_source[0] + 1) * 100,
        king_source[1] * 100 : (king_source[1] + 1) * 100,
    ] = empty[
        king_source[0] * 100 : (king_source[0] + 1) * 100,
        king_source[1] * 100 : (king_source[1] + 1) * 100,
    ]
    _draw_piece(king_moved, king_destination, (225, 225, 225))
    tracker = ReferenceMoveTracker()
    tracker.set_reference(reference, _camera_grid(), 0)

    pending = _accepted_update(
        tracker,
        king_moved,
        game.position,
        game.physical_move_signatures,
    )

    assert pending.state == "pending-castling"
    assert pending.move is None
    assert "rook from h1 to f1" in pending.message
    np.testing.assert_array_equal(tracker.reference, reference)

    completed = king_moved.copy()
    completed[
        rook_source[0] * 100 : (rook_source[0] + 1) * 100,
        rook_source[1] * 100 : (rook_source[1] + 1) * 100,
    ] = empty[
        rook_source[0] * 100 : (rook_source[0] + 1) * 100,
        rook_source[1] * 100 : (rook_source[1] + 1) * 100,
    ]
    _draw_piece(completed, rook_destination, (225, 225, 225))

    accepted = _accepted_update(
        tracker,
        completed,
        game.position,
        game.physical_move_signatures,
    )

    assert accepted.state == "accepted"
    assert accepted.move == (king_source, king_destination)


def test_exact_four_square_castling_skips_ai_and_shape_footprints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    game = LegalGame("4k3/8/8/8/8/8/8/4K2R w K - 0 1")
    king_source = (7, 4)
    king_destination = (7, 6)
    rook_source = (7, 7)
    rook_destination = (7, 5)
    reference = _empty_board()
    for square, piece in game.position.items():
        _draw_piece(
            reference,
            square,
            (225, 225, 225) if piece.isupper() else (20, 20, 20),
        )
    completed = _empty_board()
    _draw_piece(completed, (0, 4), (20, 20, 20))
    _draw_piece(completed, king_destination, (225, 225, 225))
    _draw_piece(completed, rook_destination, (225, 225, 225))
    tracker = ReferenceMoveTracker()
    tracker.set_reference(reference, _camera_grid(), 0)
    monkeypatch.setattr(
        tracker,
        "classify_piece_colors",
        lambda *_args, **_kwargs: pytest.fail(
            "Exact four-square castling must not classify piece colours."
        ),
    )
    monkeypatch.setattr(
        "src.chess_camera.reference_move_tracker._has_released_piece_footprint",
        lambda *_args, **_kwargs: False,
    )

    accepted = _accepted_update(
        tracker,
        completed,
        game.position,
        game.physical_move_signatures,
        settled_occupied_squares=frozenset(
            {(0, 4), king_destination, rook_destination}
        ),
    )

    assert accepted.state == "accepted"
    assert accepted.move == (king_source, king_destination)
    assert not accepted.occupancy_head_used
    assert accepted.decision_details is not None
    assert accepted.decision_details["uci"] == "e1g1"
    assert (
        accepted.decision_details["verification"]
        == "geometry-only-castling"
    )
    assert "footprint_verification" not in accepted.decision_details
    assert set(accepted.decision_details["changed_scores"]) == {
        "e1",
        "f1",
        "g1",
        "h1",
    }


def test_complete_castling_without_rights_rejects_king_move() -> None:
    game = LegalGame("4k3/8/8/8/8/8/8/R3K3 w - - 0 1")
    reference = _empty_board()
    for square, piece in game.position.items():
        _draw_piece(
            reference,
            square,
            (225, 225, 225) if piece.isupper() else (20, 20, 20),
        )
    completed = _empty_board()
    _draw_piece(completed, (0, 4), (20, 20, 20))
    _draw_piece(completed, (7, 2), (225, 225, 225))
    _draw_piece(completed, (7, 3), (225, 225, 225))
    tracker = ReferenceMoveTracker()
    tracker.set_reference(reference, _camera_grid(), 0)

    rejected = _accepted_update(
        tracker,
        completed,
        game.position,
        game.physical_move_signatures,
        settled_occupied_squares=frozenset({(0, 4), (7, 2), (7, 3)}),
    )

    assert rejected.state == "illegal-board-change"
    assert rejected.move is None
    assert set(rejected.correction_squares) == {(7, 0), (7, 2), (7, 3), (7, 4)}


def test_illegal_castling_like_change_does_not_require_king_on_home_square() -> None:
    game = LegalGame("3k3r/8/8/8/8/8/8/4K3 b - - 0 1")
    reference = _empty_board()
    _draw_piece(reference, (0, 3), (20, 20, 20))
    _draw_piece(reference, (0, 7), (20, 20, 20))
    _draw_piece(reference, (7, 4), (225, 225, 225))
    moved = _empty_board()
    _draw_piece(moved, (0, 2), (20, 20, 20))
    _draw_piece(moved, (0, 5), (20, 20, 20))
    _draw_piece(moved, (7, 4), (225, 225, 225))
    tracker = ReferenceMoveTracker()
    tracker.set_reference(reference, _camera_grid(), 0)

    update = _accepted_update(
        tracker, moved, game.position, game.physical_move_signatures,
        settled_occupied_squares=frozenset({(0, 2), (0, 5), (7, 4)}),
    )

    assert update.state == "illegal-board-change"
    assert update.move is None
    assert set(update.correction_squares) == {(0, 2), (0, 3), (0, 5), (0, 7)}


@pytest.mark.parametrize("castled", [True, False])
def test_castling_out_of_check_is_not_mistaken_for_kf1(
    monkeypatch: pytest.MonkeyPatch, castled: bool,
) -> None:
    game = LegalGame("4k3/8/8/8/1b6/8/8/4K2R w K - 0 1")
    king_source, rook_destination, king_destination, rook_source = (
        (7, 4), (7, 5), (7, 6), (7, 7)
    )
    reference = _empty_board()
    for square, piece in game.position.items():
        _draw_piece(reference, square, (225, 225, 225) if piece.isupper() else (20, 20, 20))
    observed = _empty_board()
    for square in ((0, 4), (4, 1)):
        _draw_piece(observed, square, (20, 20, 20))
    _draw_piece(observed, rook_destination, (225, 225, 225))
    _draw_piece(observed, king_destination if castled else rook_source, (225, 225, 225))

    scores = np.zeros((8, 8), dtype=np.float32)
    scores[king_source], scores[rook_destination] = 0.110, 0.153
    scores[king_destination], scores[rook_source] = 0.091, 0.110
    monkeypatch.setattr(
        "src.chess_camera.reference_move_tracker.square_change_scores",
        lambda *_args: scores,
    )
    monkeypatch.setattr(
        "src.chess_camera.reference_move_tracker._has_large_obstruction",
        lambda *_args, **_kwargs: False,
    )
    monkeypatch.setattr(
        "src.chess_camera.reference_move_tracker._has_released_piece_footprint",
        lambda *_args, **_kwargs: True,
    )
    tracker = ReferenceMoveTracker()
    tracker.set_reference(reference, _camera_grid(), 0)
    misleading_colors = {
        king_source: PieceColorClassification("empty", 0.01, 0.2),
        rook_destination: PieceColorClassification("white", 0.01, 0.2),
        king_destination: PieceColorClassification("empty", 0.01, 0.2),
        rook_source: PieceColorClassification("white", 0.01, 0.2),
    }
    monkeypatch.setattr(tracker, "classify_piece_colors", lambda *_args: misleading_colors)

    for _ in range(4):
        pending = tracker.observe(
            observed, _camera_grid(), 0, game.position, game.physical_move_signatures,
            allow_destination_inference=True,
        )
    assert pending.state == "ambiguous"
    assert pending.move is None

    if castled:
        partial = tracker.observe(
            observed, _camera_grid(), 0, game.position, game.physical_move_signatures,
            allow_destination_inference=True,
            settled_occupied_squares=frozenset({(0, 4), (4, 1), rook_destination}),
        )
        assert partial.state == "ambiguous"
        assert partial.move is None

    result = _accepted_update(
        tracker, observed, game.position, game.physical_move_signatures,
        allow_destination_inference=True,
        settled_occupied_squares=frozenset(_synthetic_occupied_squares(observed)),
    )
    if castled:
        assert result.state == "illegal-board-change"
        assert result.move is None
        assert set(result.correction_squares) == {
            king_source, king_destination, rook_source, rook_destination,
        }
        scores.fill(0)
        for _ in range(6):
            restored = tracker.observe(
                reference, _camera_grid(), 0, game.position, game.physical_move_signatures,
            )
            if restored.state == "watching":
                break
        assert restored.state == "watching"
    else:
        assert result.state == "accepted"
        assert result.move == (king_source, rook_destination)


def test_board_colour_head_classifies_only_occupied_squares() -> None:
    reference = _empty_board()
    inference_calls = 0

    class Model:
        occupancy_threshold = 0.5
        occupancy_uncertainty = 0.05
        colour_confidence_threshold = 0.8
        model_digest = "occupied-only"

        def predict(self, _canonical: ImageArray) -> BoardProbabilities:
            nonlocal inference_calls
            inference_calls += 1
            white = np.full((8, 8), 0.5, np.float32)
            white[0, 0] = 0.99
            white[7, 7] = 0.01
            return BoardProbabilities(np.ones((8, 8), np.float32), white)

    tracker = ReferenceMoveTracker(piece_colour_model=Model())

    colors = tracker.classify_piece_colors(
        reference,
        _camera_grid(),
        0,
        frozenset({(0, 0), (7, 7)}),
    )

    assert inference_calls == 1
    assert colors[(0, 0)].label == "white"
    assert colors[(7, 7)].label == "black"
    assert colors[(4, 4)].label == "empty"


def test_captured_pawn_first_en_passant_waits_for_attacker() -> None:
    game = LegalGame(
        "rnbqkbnr/1pp1pppp/p7/3pP3/8/8/PPPP1PPP/"
        "RNBQKBNR w KQkq d6 0 3"
    )
    source = (3, 4)
    destination = (2, 3)
    captured = (3, 3)
    reference = _empty_board()
    for square, piece in game.position.items():
        _draw_piece(
            reference,
            square,
            (225, 225, 225) if piece.isupper() else (20, 20, 20),
        )
    empty = _empty_board()
    captured_removed = reference.copy()
    captured_removed[
        captured[0] * 100 : (captured[0] + 1) * 100,
        captured[1] * 100 : (captured[1] + 1) * 100,
    ] = empty[
        captured[0] * 100 : (captured[0] + 1) * 100,
        captured[1] * 100 : (captured[1] + 1) * 100,
    ]
    tracker = ReferenceMoveTracker()
    tracker.set_reference(reference, _camera_grid(), 0)

    pending = _accepted_update(
        tracker,
        captured_removed,
        game.position,
        game.physical_move_signatures,
    )

    assert pending.state == "pending-en-passant"
    assert pending.move is None
    assert "from e5 to d6" in pending.message
    np.testing.assert_array_equal(tracker.reference, reference)

    completed = captured_removed.copy()
    completed[
        source[0] * 100 : (source[0] + 1) * 100,
        source[1] * 100 : (source[1] + 1) * 100,
    ] = empty[
        source[0] * 100 : (source[0] + 1) * 100,
        source[1] * 100 : (source[1] + 1) * 100,
    ]
    _draw_piece(completed, destination, (225, 225, 225))

    accepted = _accepted_update(
        tracker,
        completed,
        game.position,
        game.physical_move_signatures,
    )

    assert accepted.state == "accepted"
    assert accepted.move == (source, destination)


def test_captured_piece_first_capture_promotion_waits_for_pawn() -> None:
    game = LegalGame("1r5k/P7/8/8/8/8/8/7K w - - 0 1")
    source = (1, 0)
    destination = (0, 1)
    reference = _empty_board()
    for square, piece in game.position.items():
        _draw_piece(
            reference,
            square,
            (225, 225, 225) if piece.isupper() else (20, 20, 20),
        )
    empty = _empty_board()
    captured_removed = reference.copy()
    captured_removed[
        destination[0] * 100 : (destination[0] + 1) * 100,
        destination[1] * 100 : (destination[1] + 1) * 100,
    ] = empty[
        destination[0] * 100 : (destination[0] + 1) * 100,
        destination[1] * 100 : (destination[1] + 1) * 100,
    ]
    tracker = ReferenceMoveTracker()
    tracker.set_reference(reference, _camera_grid(), 0)

    pending = _accepted_update(
        tracker,
        captured_removed,
        game.position,
        game.physical_move_signatures,
    )

    assert pending.state == "pending-capture"
    assert pending.move is None
    assert "from a7" in pending.message
    np.testing.assert_array_equal(tracker.reference, reference)

    completed = captured_removed.copy()
    completed[
        source[0] * 100 : (source[0] + 1) * 100,
        source[1] * 100 : (source[1] + 1) * 100,
    ] = empty[
        source[0] * 100 : (source[0] + 1) * 100,
        source[1] * 100 : (source[1] + 1) * 100,
    ]
    _draw_piece(completed, destination, (225, 225, 225))

    accepted = _accepted_update(
        tracker,
        completed,
        game.position,
        game.physical_move_signatures,
    )

    assert accepted.state == "accepted"
    assert accepted.move == (source, destination)


def test_capture_explains_residuals_that_preserve_authoritative_state() -> None:
    game = LegalGame(
        "r1bqk1nr/pp1n1ppp/2p1p3/1Bb5/4p3/"
        "P1NP1NP1/1PP2P1P/R1BQK2R w KQkq - 0 8"
    )
    signature = next(
        signature
        for signature in game.physical_move_signatures
        if signature.uci == "d3e4"
    )
    colors = {
        (3, 3): PieceColorClassification("empty", 0.01, 0.2),
        (3, 2): PieceColorClassification("black", 0.01, 0.2),
        (7, 7): PieceColorClassification("white", 0.01, 0.2),
    }

    assert _matches_signature_result_state(
        (3, 3),
        signature,
        game.position,
        colors,
    )
    assert _matches_signature_result_state(
        (3, 2),
        signature,
        game.position,
        colors,
    )
    assert _matches_signature_result_state(
        (7, 7),
        signature,
        game.position,
        colors,
    )


def test_legal_capture_waits_for_motion_to_settle() -> None:
    game = LegalGame("4k3/8/8/8/1n6/P7/8/4K3 w - - 0 1")
    source = (5, 0)
    destination = (4, 1)
    reference = _empty_board()
    for square, piece in game.position.items():
        _draw_piece(
            reference,
            square,
            (225, 225, 225) if piece.isupper() else (20, 20, 20),
        )
    captured = _empty_board()
    for square, piece in game.position.items():
        if square not in (source, destination):
            _draw_piece(
                captured,
                square,
                (225, 225, 225) if piece.isupper() else (20, 20, 20),
            )
    _draw_piece(captured, destination, (225, 225, 225))
    tracker = ReferenceMoveTracker()
    tracker.set_reference(reference, _camera_grid(), 0)
    tracker._previous_motion_image = np.zeros((100, 100), dtype=np.uint8)

    updates = [
        tracker.observe(
            captured,
            _camera_grid(),
            0,
            game.position,
            game.physical_move_signatures,
            settled_occupied_squares=_synthetic_occupied_squares(captured),
        )
        for _index in range(5)
    ]

    assert updates[0].state == "activity"
    assert updates[-1].state == "accepted"
    assert updates[-1].move == (source, destination)


def test_wrong_side_relocation_is_reported_as_illegal() -> None:
    game = LegalGame("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1")
    reference = _empty_board()
    for square, piece in game.position.items():
        _draw_piece(
            reference,
            square,
            (225, 225, 225) if piece.isupper() else (20, 20, 20),
        )
    source = (3, 3)
    destination = (2, 3)
    changed = reference.copy()
    empty = _empty_board()
    changed[
        source[0] * 100 : (source[0] + 1) * 100,
        source[1] * 100 : (source[1] + 1) * 100,
    ] = empty[
        source[0] * 100 : (source[0] + 1) * 100,
        source[1] * 100 : (source[1] + 1) * 100,
    ]
    _draw_piece(changed, destination, (20, 20, 20))
    tracker = ReferenceMoveTracker()
    tracker.set_reference(reference, _camera_grid(), 0)

    update = _accepted_update(
        tracker,
        changed,
        game.position,
        game.physical_move_signatures,
    )

    assert update.state == "illegal-relocation"
    assert update.move == (source, destination)
    np.testing.assert_array_equal(tracker.reference, reference)


def test_illegal_capture_is_reported_as_illegal_relocation() -> None:
    game = LegalGame(
        "rnbq1rk1/pppp1ppp/4p3/2b5/2P3n1/5NP1/"
        "PP1PPPBP/RNBQ1RK1 w - - 1 6"
    )
    source = (6, 3)
    destination = (3, 2)
    reference = _empty_board()
    for square, piece in game.position.items():
        _draw_piece(
            reference,
            square,
            (225, 225, 225) if piece.isupper() else (20, 20, 20),
        )
    changed = reference.copy()
    empty = _empty_board()
    for square in (source, destination):
        row, column = square
        changed[
            row * 100 : (row + 1) * 100,
            column * 100 : (column + 1) * 100,
        ] = empty[
            row * 100 : (row + 1) * 100,
            column * 100 : (column + 1) * 100,
        ]
    _draw_piece(changed, destination, (225, 225, 225))
    tracker = ReferenceMoveTracker()
    tracker.set_reference(reference, _camera_grid(), 0)

    update = _accepted_update(
        tracker,
        changed,
        game.position,
        game.physical_move_signatures,
    )

    assert update.state == "illegal-relocation"
    assert update.move == (source, destination)
    np.testing.assert_array_equal(tracker.reference, reference)


def test_b2_b4_is_illegal_when_black_is_to_move() -> None:
    game = LegalGame(
        "rnbqkbnr/p3pppp/2p5/1p3P2/2PpP3/3P4/PP4PP/"
        "RNBQKBNR b KQkq - 0 1"
    )
    source = (6, 1)
    destination = (4, 1)
    reference = _empty_board()
    for square, piece in game.position.items():
        _draw_piece(
            reference,
            square,
            (225, 225, 225) if piece.isupper() else (20, 20, 20),
        )
    moved = reference.copy()
    moved[
        source[0] * 100 : (source[0] + 1) * 100,
        source[1] * 100 : (source[1] + 1) * 100,
    ] = _empty_board()[
        source[0] * 100 : (source[0] + 1) * 100,
        source[1] * 100 : (source[1] + 1) * 100,
    ]
    _draw_piece(moved, destination, (225, 225, 225))
    tracker = ReferenceMoveTracker()
    tracker.set_reference(reference, _camera_grid(), 0)

    update = _accepted_update(
        tracker,
        moved,
        game.position,
        game.physical_move_signatures,
    )

    assert update.state == "illegal-relocation"
    assert update.move == (source, destination)
    np.testing.assert_array_equal(tracker.reference, reference)


def test_c4_c5_wrong_side_move_ignores_stable_a2_residual() -> None:
    game = LegalGame(
        "rn2kbnr/p3p1pp/b1p2p2/1p3P2/2P1P3/B2P1N2/P3B1PP/"
        "3K3R b kq - 0 1"
    )
    source = (4, 2)
    destination = (3, 2)
    residual = (6, 0)
    reference = _empty_board()
    for square, piece in game.position.items():
        _draw_piece(
            reference,
            square,
            (225, 225, 225) if piece.isupper() else (20, 20, 20),
        )
    moved = reference.copy()
    moved[
        source[0] * 100 : (source[0] + 1) * 100,
        source[1] * 100 : (source[1] + 1) * 100,
    ] = _empty_board()[
        source[0] * 100 : (source[0] + 1) * 100,
        source[1] * 100 : (source[1] + 1) * 100,
    ]
    _draw_piece(moved, destination, (225, 225, 225))
    row, column = residual
    moved[
        row * 100 : (row + 1) * 100,
        column * 100 : (column + 1) * 100,
    ] = cv2.convertScaleAbs(
        moved[
            row * 100 : (row + 1) * 100,
            column * 100 : (column + 1) * 100,
        ],
        alpha=1.0,
        beta=12,
    )
    tracker = ReferenceMoveTracker()
    tracker.set_reference(reference, _camera_grid(), 0)

    update = _accepted_update(
        tracker,
        moved,
        game.position,
        game.physical_move_signatures,
    )

    assert update.state == "illegal-relocation"
    assert update.move == (source, destination)
    assert update.change_scores is not None
    assert update.change_scores[residual] >= 0.05
    np.testing.assert_array_equal(tracker.reference, reference)


def test_illegal_bishop_vertical_move_is_not_reduced_to_removal() -> None:
    game = LegalGame(
        "rn3bnr/pb1kp1pp/2p2p2/1p3P2/2P1P2P/B2P1NP1/"
        "P3B3/3K3R b - - 0 1"
    )
    source = (1, 1)
    destination = (2, 1)
    reference = _empty_board()
    for square, piece in game.position.items():
        _draw_piece(
            reference,
            square,
            (225, 225, 225) if piece.isupper() else (20, 20, 20),
        )
    moved = reference.copy()
    moved[
        source[0] * 100 : (source[0] + 1) * 100,
        source[1] * 100 : (source[1] + 1) * 100,
    ] = _empty_board()[
        source[0] * 100 : (source[0] + 1) * 100,
        source[1] * 100 : (source[1] + 1) * 100,
    ]
    _draw_piece(moved, destination, (20, 20, 20))
    tracker = ReferenceMoveTracker()
    tracker.set_reference(reference, _camera_grid(), 0)

    update = _accepted_update(
        tracker,
        moved,
        game.position,
        game.physical_move_signatures,
    )

    assert update.state == "illegal-relocation"
    assert update.move == (source, destination)
    np.testing.assert_array_equal(tracker.reference, reference)


def test_uncapturable_opponent_removal_is_marked_illegal() -> None:
    game = LegalGame("4k3/8/8/4P3/1n6/8/8/4K3 w - - 0 1")
    removed_square = (4, 1)
    reference = _empty_board()
    for square, piece in game.position.items():
        _draw_piece(
            reference,
            square,
            (225, 225, 225) if piece.isupper() else (20, 20, 20),
        )
    removed = reference.copy()
    empty = _empty_board()
    row, column = removed_square
    removed[
        row * 100 : (row + 1) * 100,
        column * 100 : (column + 1) * 100,
    ] = empty[
        row * 100 : (row + 1) * 100,
        column * 100 : (column + 1) * 100,
    ]
    tracker = ReferenceMoveTracker()
    tracker.set_reference(reference, _camera_grid(), 0)

    update = _accepted_update(
        tracker,
        removed,
        game.position,
        game.physical_move_signatures,
    )

    assert update.state == "illegal-removal"
    assert update.move == (removed_square, removed_square)
    assert "Illegal removal from b4" in update.message
    np.testing.assert_array_equal(tracker.reference, reference)

    restored = _accepted_update(
        tracker,
        reference,
        game.position,
        game.physical_move_signatures,
    )

    assert tracker.rejected_move_is_restored(
        restored,
        (removed_square, removed_square),
    )


def test_b4_removal_after_b4_e5_is_marked_illegal() -> None:
    game = LegalGame(
        "rnbqkbnr/pppp1ppp/8/4p3/1P6/8/P1PPPPPP/"
        "RNBQKBNR w KQkq - 0 2"
    )
    removed_square = (4, 1)
    reference = _empty_board()
    for square, piece in game.position.items():
        _draw_piece(
            reference,
            square,
            (225, 225, 225) if piece.isupper() else (20, 20, 20),
        )
    removed = reference.copy()
    empty = _empty_board()
    row, column = removed_square
    removed[
        row * 100 : (row + 1) * 100,
        column * 100 : (column + 1) * 100,
    ] = empty[
        row * 100 : (row + 1) * 100,
        column * 100 : (column + 1) * 100,
    ]
    tracker = ReferenceMoveTracker()
    tracker.set_reference(reference, _camera_grid(), 0)

    update = _accepted_update(
        tracker,
        removed,
        game.position,
        game.physical_move_signatures,
    )

    assert update.state == "illegal-removal"
    assert update.move == (removed_square, removed_square)
    np.testing.assert_array_equal(tracker.reference, reference)


def test_illegal_game_move_preserves_position_and_reference() -> None:
    source = (7, 6)
    destination = (5, 6)
    reference = _empty_board()
    position = {
        (row, column): piece
        for (row, column), piece in LegalGame().position.items()
    }
    for square in position:
        _draw_piece(reference, square)
    moved = reference.copy()
    moved[
        source[0] * 100 : (source[0] + 1) * 100,
        source[1] * 100 : (source[1] + 1) * 100,
    ] = _empty_board()[
        source[0] * 100 : (source[0] + 1) * 100,
        source[1] * 100 : (source[1] + 1) * 100,
    ]
    _draw_piece(moved, destination)
    tracker = ReferenceMoveTracker()
    tracker.set_reference(reference, _camera_grid(), 0)
    synchronizer = PiecePositionSynchronizer()
    synchronizer.observe(starting_occupied_squares())
    accepted = _accepted_update(tracker, moved, position)

    assert accepted.state == "accepted"
    with pytest.raises(ValueError, match="g1-g3 is not legal"):
        LegalGame().apply_move(source, destination)
    tracker.reset_activity()

    assert synchronizer.position == position
    np.testing.assert_array_equal(tracker.reference, reference)


def test_capture_promotion_that_does_not_resolve_check_is_detected() -> None:
    game = LegalGame("4k3/3P4/8/8/8/8/4p3/5N1K b - - 0 1")
    source = (6, 4)
    destination = (7, 5)
    reference = _empty_board()
    for square, piece in game.position.items():
        _draw_piece(
            reference,
            square,
            (225, 225, 225) if piece.isupper() else (20, 20, 20),
        )
    moved = reference.copy()
    empty = _empty_board()
    for square in (source, destination):
        row, column = square
        moved[
            row * 100 : (row + 1) * 100,
            column * 100 : (column + 1) * 100,
        ] = empty[
            row * 100 : (row + 1) * 100,
            column * 100 : (column + 1) * 100,
        ]
    _draw_piece(moved, destination, (20, 20, 20))
    tracker = ReferenceMoveTracker()
    tracker.set_reference(reference, _camera_grid(), 0)

    accepted = _accepted_update(
        tracker,
        moved,
        game.position,
        game.physical_move_signatures,
    )

    assert accepted.state == "accepted"
    assert accepted.move == (source, destination)
    assert accepted.decision_details is not None
    assert (
        accepted.decision_details["verification"]
        == "stable-unique-capture"
    )
    with pytest.raises(ValueError, match="e2-f1 is not legal for black"):
        game.apply_move(source, destination)
    tracker.reset_activity()
    np.testing.assert_array_equal(tracker.reference, reference)


def test_discarding_accepted_candidate_preserves_reference() -> None:
    source = (0, 1)
    destination = (0, 3)
    reference = _empty_board()
    _draw_piece(reference, source)
    moved = _empty_board()
    _draw_piece(moved, destination)
    tracker = ReferenceMoveTracker()
    tracker.set_reference(reference, _camera_grid(), 0)

    update = _accepted_update(tracker, moved, {source: "n"})
    assert update.state == "accepted"
    tracker.reset_activity()

    np.testing.assert_array_equal(tracker.reference, reference)


def test_restored_rejected_move_allows_small_source_residual() -> None:
    tracker = ReferenceMoveTracker()
    scores = np.full((8, 8), 0.07, dtype=np.float32)
    scores[3, 3] = 0.087
    update = ReferenceTrackerUpdate(
        "ambiguous",
        None,
        "Ambiguous settled board change.",
        scores,
    )

    assert tracker.rejected_move_is_restored(
        update,
        ((3, 3), (4, 3)),
    )

    destination_changed = scores.copy()
    destination_changed[4, 3] = 0.09
    assert not tracker.rejected_move_is_restored(
        ReferenceTrackerUpdate(
            "ambiguous",
            None,
            "Ambiguous settled board change.",
            destination_changed,
        ),
        ((3, 3), (4, 3)),
    )


def test_global_exposure_change_does_not_produce_move() -> None:
    reference = _empty_board()
    _draw_piece(reference, (0, 1))
    brighter = cv2.convertScaleAbs(reference, alpha=1.0, beta=18)
    tracker = ReferenceMoveTracker()
    tracker.set_reference(reference, _camera_grid(), 0)

    updates = [
        tracker.observe(brighter, _camera_grid(), 0, {(0, 1): "n"})
        for _index in range(4)
    ]

    assert updates[-1].state == "watching"
    assert all(update.move is None for update in updates)


def test_small_image_translation_does_not_produce_move() -> None:
    reference = _empty_board()
    _draw_piece(reference, (0, 1))
    translated = cv2.warpAffine(
        reference,
        np.float32([[1, 0, 2], [0, 1, 2]]),
        (800, 800),
        borderMode=cv2.BORDER_REFLECT,
    )
    tracker = ReferenceMoveTracker()
    tracker.set_reference(reference, _camera_grid(), 0)

    updates = [
        tracker.observe(translated, _camera_grid(), 0, {(0, 1): "n"})
        for _index in range(4)
    ]

    assert updates[-1].state == "watching"
    assert all(update.move is None for update in updates)


def test_accepts_knight_move_after_small_grid_remap() -> None:
    source = (7, 6)
    destination = (5, 5)
    reference = _empty_board()
    _draw_piece(reference, source)
    moved = _empty_board()
    _draw_piece(moved, destination)
    corners = np.float32(
        [[0, 0], [799, 0], [799, 799], [0, 799]]
    )
    remapped_corners = np.float32(
        [[3, 0], [796, 3], [799, 796], [0, 799]]
    )
    remapped = cv2.warpPerspective(
        moved,
        cv2.getPerspectiveTransform(corners, remapped_corners),
        (800, 800),
        borderMode=cv2.BORDER_REFLECT,
    )
    tracker = ReferenceMoveTracker()
    tracker.set_reference(reference, _camera_grid(), 0)

    update = _accepted_update(tracker, remapped, {source: "N"})

    assert update.state == "accepted"
    assert update.move == (source, destination)


def test_stationary_large_obstruction_is_not_evaluated_as_move() -> None:
    reference = _empty_board()
    _draw_piece(reference, (0, 1))
    obstructed = reference.copy()
    cv2.rectangle(obstructed, (120, 100), (650, 650), (30, 40, 220), -1)
    tracker = ReferenceMoveTracker()
    tracker.set_reference(reference, _camera_grid(), 0)

    activity = tracker.observe(
        obstructed,
        _camera_grid(),
        0,
        {(0, 1): "n"},
    )
    waiting = tracker.observe(
        obstructed,
        _camera_grid(),
        0,
        {(0, 1): "n"},
    )

    assert activity.state in ("activity", "waiting-for-clear")
    assert waiting.state == "waiting-for-clear"
    assert waiting.move is None


def test_interframe_motion_blocks_legal_signature_evaluation() -> None:
    game = LegalGame()
    signature = game.legal_move_signature("e2e4")
    reference = _empty_board()
    for square, piece in game.position.items():
        _draw_piece(
            reference,
            square,
            (255, 255, 255) if piece.isupper() else (20, 20, 20),
        )
    moving = reference.copy()
    source_region = moving[600:700, 400:500]
    source_region[:] = _empty_board()[600:700, 400:500]
    _draw_piece(moving, signature.destination, (255, 255, 255))
    cv2.rectangle(moving, (100, 250), (350, 500), (80, 120, 190), -1)
    tracker = ReferenceMoveTracker()
    tracker.set_reference(reference, _camera_grid(), 0)
    tracker.observe(
        reference,
        _camera_grid(),
        0,
        game.position,
        (signature,),
    )

    update = tracker.observe(
        moving,
        _camera_grid(),
        0,
        game.position,
        (signature,),
    )

    assert update.state == "activity"
    assert update.move is None


def test_multi_edge_remap_residual_is_not_a_hand_after_grid_update() -> None:
    reference = _empty_board()
    remapped = reference.copy()
    cv2.rectangle(remapped, (0, 500), (60, 799), (90, 120, 150), -1)
    cv2.rectangle(remapped, (740, 0), (799, 200), (90, 120, 150), -1)

    assert _has_large_obstruction(reference, remapped)
    assert not _has_large_obstruction(
        reference,
        remapped,
        allow_boundary_remap_residuals=True,
    )


def test_boundary_remap_score_does_not_hide_interior_relocation() -> None:
    tracker = ReferenceMoveTracker()
    scores = np.zeros((8, 8), dtype=np.float32)
    scores[2, 4] = 0.215
    scores[3, 4] = 0.153
    scores[5, 0] = 0.125
    reference = _empty_board()

    blocked = tracker._select_move(
        scores,
        {(2, 4): "p"},
        reference,
        reference,
    )
    selected = tracker._select_move(
        scores,
        {(2, 4): "p"},
        reference,
        reference,
        allow_boundary_residuals=True,
    )

    assert blocked is None
    assert selected == ((2, 4), (3, 4))


def test_interior_obstruction_is_not_ignored_after_grid_update() -> None:
    reference = _empty_board()
    obstructed = reference.copy()
    cv2.rectangle(obstructed, (250, 250), (550, 550), (30, 40, 220), -1)
    cv2.rectangle(obstructed, (0, 0), (60, 200), (90, 120, 150), -1)
    cv2.rectangle(obstructed, (740, 600), (799, 799), (90, 120, 150), -1)

    assert _has_large_obstruction(
        reference,
        obstructed,
        allow_boundary_remap_residuals=True,
    )


def test_two_square_hand_region_blocks_intermediate_move() -> None:
    source = (7, 7)
    destination = (7, 6)
    reference = _empty_board()
    _draw_piece(reference, source)
    held = _empty_board()
    _draw_piece(held, destination)
    cv2.rectangle(held, (610, 700), (799, 799), (80, 120, 190), -1)
    tracker = ReferenceMoveTracker()
    tracker.set_reference(reference, _camera_grid(), 0)

    updates = [
        tracker.observe(held, _camera_grid(), 0, {source: "R"})
        for _index in range(4)
    ]

    assert updates[-1].state == "waiting-for-clear"
    assert all(update.move is None for update in updates)


def test_wide_piece_crossing_square_edge_is_not_an_obstruction() -> None:
    source = (7, 4)
    destination = (6, 4)
    reference = _empty_board()
    moved = _empty_board()
    cv2.ellipse(
        reference,
        (480, 750),
        (38, 48),
        0,
        0,
        360,
        (20, 20, 20),
        -1,
        cv2.LINE_AA,
    )
    cv2.ellipse(
        moved,
        (480, 650),
        (38, 48),
        0,
        0,
        360,
        (20, 20, 20),
        -1,
        cv2.LINE_AA,
    )
    tracker = ReferenceMoveTracker()
    tracker.set_reference(reference, _camera_grid(), 0)

    update = _accepted_update(tracker, moved, {source: "K"})

    assert update.state == "accepted"
    assert update.move == (source, destination)


def test_large_released_king_footprint_is_accepted() -> None:
    source = (7, 4)
    destination = (7, 5)
    reference = _empty_board()
    moved = _empty_board()
    cv2.ellipse(
        reference,
        (450, 750),
        (44, 45),
        0,
        0,
        360,
        (20, 20, 20),
        -1,
        cv2.LINE_AA,
    )
    cv2.ellipse(
        moved,
        (550, 750),
        (44, 45),
        0,
        0,
        360,
        (20, 20, 20),
        -1,
        cv2.LINE_AA,
    )
    tracker = ReferenceMoveTracker()
    tracker.set_reference(reference, _camera_grid(), 0)

    update = _accepted_update(tracker, moved, {source: "K"})

    assert update.state == "accepted"
    assert update.move == (source, destination)


def test_single_square_hand_footprint_blocks_move_until_release() -> None:
    source = (7, 7)
    destination = (7, 6)
    reference = _empty_board()
    _draw_piece(reference, source)
    held = _empty_board()
    cv2.rectangle(held, (605, 705), (695, 795), (80, 120, 190), -1)
    tracker = ReferenceMoveTracker()
    tracker.set_reference(reference, _camera_grid(), 0)

    held_updates = [
        tracker.observe(held, _camera_grid(), 0, {source: "R"})
        for _index in range(6)
    ]

    assert any(
        update.state == "waiting-for-clear" for update in held_updates
    )
    assert all(update.state != "accepted" for update in held_updates)
    assert all(update.move is None for update in held_updates)

    released = _empty_board()
    _draw_piece(released, destination)
    accepted = _accepted_update(tracker, released, {source: "R"})

    assert accepted.state == "accepted"
    assert accepted.move == (source, destination)


def test_ambiguous_multi_square_change_preserves_reference() -> None:
    reference = _empty_board()
    sources = {(0, 1): "n", (1, 1): "p"}
    for square in sources:
        _draw_piece(reference, square)
    changed = _empty_board()
    _draw_piece(changed, (3, 3))
    _draw_piece(changed, (4, 4))
    tracker = ReferenceMoveTracker()
    tracker.set_reference(reference, _camera_grid(), 0)
    original_reference = tracker.reference

    update = _accepted_update(tracker, changed, sources)

    assert update.state == "ambiguous"
    np.testing.assert_array_equal(tracker.reference, original_reference)
