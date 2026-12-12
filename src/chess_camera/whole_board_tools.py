"""UI and runtime collection for canonical whole-board vision data."""

from __future__ import annotations

import json
import sys
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from random import randint
from sqlite3 import Error as DatasetError
from tempfile import TemporaryDirectory
from time import monotonic, time_ns
from typing import TYPE_CHECKING, Callable, Literal
from uuid import uuid4

import cv2
import numpy as np
from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QPoint, QProcess, QSettings, QTimer, Qt
from PySide6.QtGui import QImage, QKeySequence, QPixmap, QResizeEvent, QShortcut, QTextCursor
from PySide6.QtMultimedia import QAudioFormat, QAudioSink, QMediaDevices, QtAudio
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .board_detector import FloatArray, ImageArray
from .board_recognition import BoardPredictor, BoardRecognitionModel
from .chess_position import PieceCode, Position, Square, square_name, standard_position
from .chessboard_widget import ChessboardWidget, square_at_position
from .guidance_activity import BoardEdgeActivityDetector
from .model_installation import activate_gameplay_model
from .obstruction_ai import DEFAULT_MODEL_PATH as OBSTRUCTION_MODEL_PATH
from .obstruction_ai import ObstructionAiModel, ObstructionResult
from .projector import DisplayMode
from .projector_calibration import (
    CalibrationError,
    bgr_to_gray,
    detect_board_orientation,
)
from .whole_board_data import (
    CANONICAL_IMAGE_SIZE,
    StoredCapture,
    WholeBoardDataset,
    VerificationStatus,
    ObstructionLabel,
    canonical_board_image,
    fen_piece_placement,
    generated_training_position,
    parse_fen_piece_placement,
    STANDARD_EQUIPMENT_INVENTORY,
    utc_now,
)

if TYPE_CHECKING:
    from .camera_app import CameraWindow

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_BOARD_DATA = _PROJECT_ROOT / "vision-data" / "board-recognition"
_OBSTRUCTION_DATA = _PROJECT_ROOT / "vision-data" / "obstruction-detection"
_TEST_MODELS = _PROJECT_ROOT / "models" / "board-recognition-test"
_OBSTRUCTION_TEST_MODELS = OBSTRUCTION_MODEL_PATH.parent / "obstruction-detection-test"
_CANDIDATE_FILENAME = "board-recognition.onnx"
_EXPLORER_GEOMETRY = "vision/image_explorer_geometry"
_REVIEW_FILTERS = ("All images", "Unverified AI disagreements", "All AI disagreements")
_REVIEW_PIECES: tuple[tuple[str, PieceCode, PieceCode], ...] = (
    ("King", "K", "k"),
    ("Queen", "Q", "q"),
    ("Rook", "R", "r"),
    ("Bishop", "B", "b"),
    ("Knight", "N", "n"),
    ("Pawn", "P", "p"),
)
_BOARD_ID_SETTING = "vision/board_id"
_PIECE_SET_ID_SETTING = "vision/piece_set_id"
_CAPTURE_INTERVAL_SETTING = "vision/gameplay_capture_interval"
_COLLECT_GAMEPLAY_OCCUPATION_SETTING = "vision/collect_gameplay_occupation"
_COLLECT_GAMEPLAY_OBSTRUCTION_SETTING = "vision/collect_gameplay_obstruction"
_MANUAL_OCCUPATION_SOURCE = "manual-gameplay-occupation"
_PIECE_LABELS = {
    "K": "WK",
    "Q": "WQ",
    "R": "WR",
    "B": "WB",
    "N": "WN",
    "P": "WP",
    "k": "BK",
    "q": "BQ",
    "r": "BR",
    "b": "BB",
    "n": "BN",
    "p": "BP",
}
_CAPTURE_SOURCES = {
    "generated": "Generated position",
    "gameplay": "Gameplay",
    "verified_error": "Verified error",
    "diagnostic": "Diagnostic",
}


def _training_image(
    frame: ImageArray, grid: FloatArray, turns: int,
) -> ImageArray:
    try:
        parity = detect_board_orientation(bgr_to_gray(frame), grid)
    except CalibrationError as error:
        raise ValueError(
            f"Board orientation could not be checked: {error}"
        ) from error
    if parity != turns % 2:
        raise ValueError(
            "The bottom-left square must be dark when viewed from White's "
            "side. Check the physical board and its calibrated orientation."
        )
    return canonical_board_image(frame, grid, turns)


def _pixmap(image: ImageArray) -> QPixmap:
    rgb = image[:, :, ::-1].copy()
    height, width = rgb.shape[:2]
    qimage = QImage(
        rgb.data,
        width,
        height,
        int(rgb.strides[0]),
        QImage.Format.Format_RGB888,
    ).copy()
    return QPixmap.fromImage(qimage)


def _latest_candidate(root: Path, train_action: str) -> Path:
    latest = max(
        (path for path in root.glob("[0-9]*") if path.is_dir()),
        default=None,
    )
    if latest is None:
        raise ValueError(f"No test model is available. Run {train_action} first.")
    return latest


def _load_test_model() -> BoardRecognitionModel:
    return BoardRecognitionModel(
        _latest_candidate(_TEST_MODELS, "Train occupation AI") / _CANDIDATE_FILENAME
    )


def _load_obstruction_test_model() -> ObstructionAiModel:
    candidate = _latest_candidate(_OBSTRUCTION_TEST_MODELS, "Train obstruction AI")
    return ObstructionAiModel(candidate / OBSTRUCTION_MODEL_PATH.name)


class _CapturePhoto(QLabel):
    def __init__(self) -> None:
        super().__init__()
        self._source = QPixmap()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)

    def set_photo(self, photo: QPixmap) -> None:
        self._source = photo
        self._scale_photo()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._scale_photo()

    def _scale_photo(self) -> None:
        if self._source.isNull() or self.contentsRect().isEmpty():
            self.clear()
        else:
            self.setPixmap(self._source.scaled(
                self.contentsRect().size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            ))


class ImageExplorer(QDialog):
    def __init__(
        self,
        dataset: WholeBoardDataset,
        parent: "CameraWindow",
        *,
        capture_id: str | None = None,
        settings: QSettings | None = None,
        task: Literal["board", "obstruction"] = "board",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(
            "Occupation Image Explorer" if task == "board" else "Obstruction Image Explorer"
        )
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint)
        self.resize(1200, 700)
        self._dataset = dataset
        self._task = task
        self._captures = dataset.captures(task)
        self._index = next(
            (
                i for i, capture in enumerate(self._captures)
                if capture.capture_id == capture_id
            ),
            max(0, len(self._captures) - 1),
        )
        self._training_mask: tuple[bool, ...] = ()
        self._verified_labels: dict[int, PieceCode | None] = {}
        self._predictions: dict[str, tuple[int, ...]] = {}
        self._review_model: BoardPredictor | None = None
        self._obstruction_predictions: dict[str, ObstructionResult] = {}
        self._obstruction_review_model: ObstructionAiModel | None = None
        self._scan_queue: deque[StoredCapture] = deque()
        self._scan_timer = QTimer(self)
        self._scan_timer.timeout.connect(self._scan_image)
        self.finished.connect(self._scan_timer.stop)
        self._scan_errors: list[str] = []
        self._filter_index = 0
        self._board = ChessboardWidget()
        self._board.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._board.customContextMenuRequested.connect(self._show_square_menu)
        self._board.setToolTip(
            "Right-click a square to confirm or change its label, or edit training inclusion."
        )
        self._image = _CapturePhoto()
        self._image.setMinimumWidth(self._board.minimumWidth())
        self._filter = QComboBox()
        self._filter.addItems(
            _REVIEW_FILTERS if task == "board" else ("All images", "AI disagreements")
        )
        self._filter.currentIndexChanged.connect(self._change_filter)
        self._scan_status = QLabel()
        self._scan_status.setWordWrap(True)
        self._disagreement_status = QLabel()
        self._disagreement_status.setWordWrap(True)
        self._details = QLabel()
        self._details.setTextFormat(Qt.TextFormat.PlainText)
        self._details.setWordWrap(True)
        self._details.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self._fen = QLineEdit()
        self._fen.textEdited.connect(self._preview_position)
        self._fen.textEdited.connect(self._update_edit_state)
        self._fen.editingFinished.connect(self._save_labels)
        self._obstruction_choice = QComboBox()
        self._obstruction_choice.setPlaceholderText("Unlabelled")
        self._obstruction_choice.addItem("Obstructed", "obstructed")
        self._obstruction_choice.addItem("Not obstructed", "clear")
        self._obstruction_choice.currentIndexChanged.connect(self._colour_obstruction_choice)
        self._obstruction_choice.activated.connect(self._review_obstruction_label)
        self._board_selector = QComboBox()
        self._piece_set_selector = QComboBox()
        self._illumination = QSpinBox()
        self._illumination.setRange(-1, 100)
        self._illumination.setSpecialValueText("Unknown")
        self._illumination.setSuffix("%")
        for selector in (self._board_selector, self._piece_set_selector):
            selector.setMinimumContentsLength(5)
            selector.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
            )
        entry_width = max(
            self._board_selector.sizeHint().width(),
            self._illumination.sizeHint().width(),
        )
        for field in (self._board_selector, self._piece_set_selector, self._illumination):
            field.setFixedWidth(entry_width)
        self._notes = QPlainTextEdit()
        self._notes.setTabChangesFocus(True)
        self._notes.setFixedHeight(
            3 * self._notes.fontMetrics().lineSpacing()
            + round(2 * self._notes.document().documentMargin())
            + 2 * self._notes.frameWidth()
        )
        self._equipment_error: str | None = None
        self._label_error = ""
        self._property_error = ""
        self._edit_state = QLabel()
        self._edit_state.setWordWrap(True)
        previous = QPushButton("Previous")
        next_button = QPushButton("Next")
        self._accept_image = QPushButton("Accept image")
        self._accept_image.setToolTip("Verify every square and save any label changes.")
        self._exclude = QPushButton("Exclude from training")
        self._exclude.setToolTip("Keep this capture and its saved labels, but exclude it from training.")
        self._delete = QPushButton("Delete")
        self._delete.setToolTip("Permanently remove this capture and its image.")
        close = QPushButton("Close")
        for button in (previous, next_button, self._accept_image, self._exclude, self._delete, close):
            button.setAutoDefault(False)
        previous.clicked.connect(lambda: self._navigate(-1))
        next_button.clicked.connect(lambda: self._navigate(1))
        self._previous_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Left), self)
        self._next_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Right), self)
        self._previous_shortcut.activated.connect(lambda: self._navigate(-1))
        self._next_shortcut.activated.connect(lambda: self._navigate(1))
        self._obstruction_shortcuts: list[QShortcut] = []
        if task == "obstruction":
            for key, label in ((Qt.Key.Key_O, "obstructed"), (Qt.Key.Key_N, "clear")):
                shortcut = QShortcut(QKeySequence(key), self)
                shortcut.setAutoRepeat(False)
                shortcut.activated.connect(
                    lambda value=label: self._select_obstruction_label(value)
                )
                self._obstruction_shortcuts.append(shortcut)
            delete_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Delete), self)
            delete_shortcut.setAutoRepeat(False)
            delete_shortcut.activated.connect(lambda: self._delete_capture(confirm=False))
            self._obstruction_shortcuts.append(delete_shortcut)
            self._delete.setToolTip("Del permanently deletes this capture without confirmation.")
            self._obstruction_choice.setToolTip("O: Obstructed. N: Not obstructed.")
        app = QApplication.instance()
        if isinstance(app, QApplication):
            app.focusChanged.connect(self._update_navigation_shortcuts)
        self._accept_image.clicked.connect(
            self._accept_review
        )
        self._exclude.clicked.connect(self._exclude_capture)
        self._delete.clicked.connect(self._delete_capture)
        close.clicked.connect(self.reject)
        panels = QHBoxLayout()
        panels.addWidget(self._board, 1)
        panels.addWidget(self._image, 1)
        buttons = QHBoxLayout()
        self._first_unlabelled: QPushButton | None = None
        if task == "obstruction":
            first = QPushButton("First image")
            first.setAutoDefault(False)
            first.clicked.connect(lambda: self._navigate(-self._index))
            buttons.addWidget(first)
            self._first_unlabelled = QPushButton("First unlabelled image")
            self._first_unlabelled.setAutoDefault(False)
            self._first_unlabelled.clicked.connect(self._go_to_first_unlabelled)
            buttons.addWidget(self._first_unlabelled)
        buttons.addWidget(previous)
        buttons.addWidget(next_button)
        if task == "board":
            buttons.addWidget(self._accept_image)
        else:
            self._accept_image.hide()
        buttons.addWidget(self._exclude)
        buttons.addWidget(self._delete)
        buttons.addStretch(1)
        buttons.addWidget(close)
        layout = QVBoxLayout(self)
        filters = QFormLayout()
        filters.addRow("Show:", self._filter)
        layout.addLayout(filters)
        layout.addWidget(self._scan_status)
        layout.addWidget(self._disagreement_status)
        if task == "obstruction":
            self._board.hide()
        layout.addLayout(panels, 1)
        position_form = QFormLayout()
        label = QLabel("Position (FEN):" if task == "board" else "Obstruction label:")
        editor = self._fen if task == "board" else self._obstruction_choice
        label.setBuddy(editor)
        position_form.addRow(label, editor)
        layout.addLayout(position_form)
        equipment = QFormLayout()
        equipment.addRow("Board:", self._board_selector)
        equipment.addRow("Piece set:", self._piece_set_selector)
        equipment.addRow("Projector illumination:", self._illumination)
        notes = QVBoxLayout()
        notes_label = QLabel("Reviewer notes:")
        notes_label.setBuddy(self._notes)
        notes.addWidget(notes_label)
        notes.addWidget(self._notes)
        notes.addStretch()
        property_row = QHBoxLayout()
        property_row.addLayout(equipment)
        property_row.addLayout(notes, 1)
        layout.addLayout(property_row)
        layout.addWidget(self._edit_state)
        layout.addWidget(self._details)
        layout.addLayout(buttons)
        self._load_equipment()
        self._board_selector.currentIndexChanged.connect(self._update_edit_state)
        self._piece_set_selector.currentIndexChanged.connect(self._update_edit_state)
        self._board_selector.activated.connect(self._save_properties)
        self._piece_set_selector.activated.connect(self._save_properties)
        self._illumination.valueChanged.connect(self._update_edit_state)
        self._illumination.editingFinished.connect(self._save_properties)
        self._notes.textChanged.connect(self._update_edit_state)
        self._display()
        next_button.setFocus()
        if settings is not None:
            geometry = settings.value(_EXPLORER_GEOMETRY)
            if isinstance(geometry, QByteArray):
                self.restoreGeometry(geometry)

            def save_geometry() -> None:
                settings.setValue(_EXPLORER_GEOMETRY, self.saveGeometry())
                settings.sync()

            self.finished.connect(save_geometry)

    def _first_unlabelled_index(self) -> int | None:
        return next(
            (
                index for index, capture in enumerate(self._captures)
                if capture.obstruction_label not in ("clear", "obstructed")
            ),
            None,
        )

    def _go_to_first_unlabelled(self) -> None:
        index = self._first_unlabelled_index()
        if index is not None and index != self._index:
            self._navigate(index - self._index)

    def _update_unlabelled_navigation(self) -> None:
        if self._first_unlabelled is not None:
            self._first_unlabelled.setEnabled(self._first_unlabelled_index() is not None)

    def _navigate(self, offset: int) -> None:
        index = self._index + offset
        if not self._captures:
            return
        current = self._captures[self._index]
        if not 0 <= index < len(self._captures) and (
            not self._filter_index
            or self._matches_disagreement_filter(current)
        ):
            return
        target = self._captures[index] if 0 <= index < len(self._captures) else current
        if self._confirm_discard_changes():
            self._reload_captures(target.capture_id)
            self._display()

    def _change_filter(self, index: int) -> None:
        if not self._confirm_discard_changes():
            self._set_filter_choice(self._filter_index)
            return
        if index:
            try:
                if self._task == "obstruction":
                    if self._obstruction_review_model is None:
                        self._obstruction_review_model = _load_obstruction_test_model()
                elif self._review_model is None:
                    self._review_model = _load_test_model()
            except (OSError, ValueError) as error:
                self._scan_status.setText(str(error))
                self._set_filter_choice(self._filter_index)
                return
        self._scan_timer.stop()
        self._filter_index = index
        current = self._captures[self._index].capture_id if self._captures else None
        self._reload_captures(current)
        self._display()
        self._scan_status.clear()
        self._scan_status.setToolTip("")
        if index:
            self._scan_queue = deque(
                capture for capture in self._dataset.captures(self._task)
                if (
                    capture.capture_id not in self._obstruction_predictions
                    and capture.obstruction_label in ("clear", "obstructed")
                    if self._task == "obstruction"
                    else capture.capture_id not in self._predictions
                )
            )
            self._scan_errors.clear()
            if self._scan_queue:
                self._scan_status.setText(f"Checking {len(self._scan_queue)} images...")
                self._scan_timer.start(0)

    def _set_filter_choice(self, index: int) -> None:
        blocked = self._filter.blockSignals(True)
        self._filter.setCurrentIndex(index)
        self._filter.blockSignals(blocked)

    def _scan_image(self) -> None:
        capture = self._scan_queue.popleft()
        try:
            image = self._dataset.image(capture)
            if self._task == "obstruction":
                obstruction_model = self._obstruction_review_model
                assert obstruction_model is not None
                probability = obstruction_model.predict(image)
                self._obstruction_predictions[capture.capture_id] = ObstructionResult(
                    obstruction_model.classify(probability), probability,
                )
            else:
                model = self._review_model
                assert model is not None
                scores = model.predict(image)
                if not (np.isfinite(scores.occupancy).all() and np.isfinite(scores.white).all()):
                    raise ValueError("The test model returned non-finite predictions.")
                labels = np.where(
                    scores.occupancy >= model.occupancy_threshold,
                    np.where(scores.white >= 0.5, 1, 2),
                    0,
                )
                self._predictions[capture.capture_id] = tuple(labels.ravel().tolist())
        except (ValueError, OSError, cv2.error) as error:
            self._scan_errors.append(f"{capture.image_path}: {error}")
        if self._scan_queue:
            self._scan_status.setText(f"Checking images: {len(self._scan_queue)} remaining...")
            return
        self._scan_timer.stop()
        self._scan_status.setText(
            f"{len(self._scan_errors)} images could not be checked. {self._scan_errors[0]}"
            if self._scan_errors else "AI check complete."
        )
        self._scan_status.setToolTip("\n".join(self._scan_errors))
        current = self._captures[self._index].capture_id if self._captures else None
        if self._has_label_draft() or self._has_property_draft():
            return
        self._reload_captures(current, pin_pending=True)
        self._display()

    @staticmethod
    def _matching_verifications(
        position: Position, labels: dict[int, PieceCode | None],
    ) -> frozenset[int]:
        return frozenset(
            index for index, label in labels.items() if position.get(divmod(index, 8)) == label
        )

    def _disagreements(
        self, capture: StoredCapture, position: Position, verified: frozenset[int],
    ) -> tuple[Square, ...]:
        if not self._filter_index:
            displayed = capture.metadata.get("displayed_occupancy")
            if (
                capture.metadata.get("label_provenance") != _MANUAL_OCCUPATION_SOURCE
                or not isinstance(displayed, list)
            ):
                return ()
            occupied = {
                divmod(index, 8) for index in displayed if type(index) is int and 0 <= index < 64
            }
            return tuple(
                square for square in sorted(occupied ^ position.keys())
                if square[0] * 8 + square[1] not in verified
            )
        mismatches = []
        for index, predicted in enumerate(self._predictions.get(capture.capture_id, ())):
            if self._filter_index == 1 and index in verified:
                continue
            square = divmod(index, 8)
            piece = position.get(square)
            stored = 0 if piece is None else 1 if piece.isupper() else 2
            if stored != predicted:
                mismatches.append(square)
        return tuple(mismatches)

    def _matches_disagreement_filter(self, capture: StoredCapture) -> bool:
        if self._task == "obstruction":
            prediction = self._obstruction_predictions.get(capture.capture_id)
            return (
                prediction is not None
                and prediction.decision != "unknown"
                and capture.obstruction_label in ("clear", "obstructed")
                and capture.obstruction_label != prediction.decision
            )
        return bool(self._disagreements(
            capture, parse_fen_piece_placement(capture.fen_piece_placement or ""),
            capture.verified_squares,
        ))

    def _reload_captures(self, capture_id: str | None, *, pin_pending: bool = False) -> None:
        captures = self._dataset.captures(self._task)
        if self._filter_index:
            captures = [
                capture for capture in captures
                if (
                    pin_pending and capture.capture_id == capture_id
                    and capture.metadata.get("review_pending_acceptance") is True
                ) or self._matches_disagreement_filter(capture)
            ]
        self._captures = captures
        self._index = next(
            (i for i, capture in enumerate(captures) if capture.capture_id == capture_id),
            min(self._index, max(0, len(captures) - 1)),
        )

    def _show_disagreements(self, position: Position) -> None:
        capture = self._captures[self._index]
        if self._task == "obstruction":
            prediction = self._obstruction_predictions.get(capture.capture_id)
            if self._filter_index and prediction is not None and self._matches_disagreement_filter(capture):
                stored = "Obstructed" if capture.obstruction_label == "obstructed" else "Not obstructed"
                predicted = "Obstructed" if prediction.decision == "obstructed" else "Not obstructed"
                self._disagreement_status.setText(
                    f"Saved: {stored}. AI: {predicted} ({prediction.probability:.0%} obstruction)."
                )
            else:
                self._disagreement_status.clear()
            return
        squares = self._disagreements(
            capture, position,
            self._matching_verifications(position, self._verified_labels),
        )
        self._board.set_reconciliation_squares(squares)
        source = "AI disagrees on" if self._filter_index else "Captured display disagrees on"
        self._disagreement_status.setText(
            f"{source}: " + ", ".join(map(square_name, squares)) if squares else ""
        )

    def _update_navigation_shortcuts(
        self, previous: QWidget | None, focused: QWidget | None,
    ) -> None:
        if previous is self._notes and self._notes.isEnabled():
            self._save_properties()
        enabled = focused is self._obstruction_choice or not isinstance(
            focused, (QLineEdit, QComboBox, QSpinBox, QPlainTextEdit)
        )
        self._previous_shortcut.setEnabled(enabled)
        self._next_shortcut.setEnabled(enabled)
        for shortcut in self._obstruction_shortcuts:
            shortcut.setEnabled(enabled)

    def reject(self) -> None:
        if self._confirm_discard_changes():
            super().reject()

    def _has_label_draft(self) -> bool:
        if not self._captures:
            return False
        capture = self._captures[self._index]
        if capture.task == "obstruction":
            selected = self._obstruction_choice.currentData()
            return selected is not None and selected != capture.obstruction_label
        return (
            self._fen.text() != capture.fen_piece_placement
            or self._training_mask != capture.training_mask
            or (
                capture.fen_piece_placement is not None
                and self._matching_verifications(
                    parse_fen_piece_placement(capture.fen_piece_placement),
                    self._verified_labels,
                ) != capture.verified_squares
            )
        )

    def _colour_obstruction_choice(self) -> None:
        colour = {
            "obstructed": "#a61b29",
            "clear": "#14663a",
        }.get(self._obstruction_choice.currentData())
        self._obstruction_choice.setStyleSheet(
            f"QComboBox {{ background-color: {colour}; color: white; }}"
            if colour else ""
        )

    def _confirm_discard_changes(self) -> bool:
        if self._has_label_draft():
            self._save_labels()
        if self._has_property_draft():
            self._save_properties()
        return not (self._has_label_draft() or self._has_property_draft()) or QMessageBox.question(
            self, "Discard unsaved changes?",
            "The saved capture will not change. Discard these edits?",
            QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        ) == QMessageBox.StandardButton.Discard

    def _update_edit_state(self) -> None:
        if not self._captures:
            self._accept_image.setEnabled(False)
            self._accept_image.setStyleSheet("")
            self._edit_state.clear()
            return
        capture = self._captures[self._index]
        draft = self._has_label_draft()
        property_draft = self._has_property_draft()
        board = capture.task == "board"
        pending = capture.metadata.get("review_pending_acceptance") is True
        accepted = len(capture.verified_squares) == 64 and not pending
        self._accept_image.setEnabled(board and (draft or property_draft or not accepted))
        self._accept_image.setStyleSheet(
            "QPushButton:enabled { background-color: #ffbf47; color: #201600; }"
            if pending else ""
        )
        status = (
            "Unsaved label changes." if draft else (
                "Showing the saved position."
                if board else "Showing the saved obstruction label."
            )
        )
        if property_draft:
            status += " Unsaved capture properties."
        if capture.verification_status == "unverified" and (
            capture.metadata.get("label_provenance") == _MANUAL_OCCUPATION_SOURCE
        ):
            status += " Compare the draft with the photo before accepting it for training."
        elif pending:
            status += " Changes saved; image awaiting acceptance."
        if self._label_error:
            status += f" Label not saved: {self._label_error}"
        if self._property_error:
            status += f" Properties not saved: {self._property_error}"
        if board and capture.verification_status in ("verified", "partially_verified"):
            excluded_count = self._training_mask.count(False)
            if excluded_count:
                status += f" Squares excluded from training: {excluded_count}."
        if self._equipment_error is not None:
            status += f" Capture properties unavailable: {self._equipment_error}"
        self._edit_state.setText(status)

    def _display(self) -> None:
        self._label_error = ""
        self._property_error = ""
        self._training_mask = ()
        self._verified_labels = {}
        self._board.set_reconciliation_squares(())
        self._disagreement_status.clear()
        self._update_unlabelled_navigation()
        self._delete.setEnabled(bool(self._captures))
        self._fen.setEnabled(bool(self._captures))
        self._obstruction_choice.setEnabled(bool(self._captures))
        properties_enabled = bool(self._captures) and self._equipment_error is None
        for field in (self._board_selector, self._piece_set_selector, self._illumination, self._notes):
            field.setEnabled(properties_enabled)
        if not self._captures:
            self._exclude.setText("Exclude from training")
            self._exclude.setEnabled(False)
            self._details.setText(
                "No images match the filter." if self._filter_index else "No whole-board captures."
            )
            self._board.set_pieces({})
            self._fen.clear()
            self._obstruction_choice.setCurrentIndex(-1)
            self._image.set_photo(QPixmap())
            self._set_property_values(None, None, -1, "")
            self._update_edit_state()
            return
        capture = self._captures[self._index]
        self._training_mask = capture.training_mask
        excluded = capture.verification_status == "rejected"
        self._exclude.setText(
            "Excluded from training" if excluded else "Exclude from training"
        )
        self._exclude.setEnabled(not excluded)
        self._board.setVisible(capture.task == "board")
        position = (
            {}
            if capture.fen_piece_placement is None
            else parse_fen_piece_placement(capture.fen_piece_placement)
        )
        self._board.set_pieces(position)
        self._verified_labels = {
            index: position.get(divmod(index, 8)) for index in capture.verified_squares
        }
        self._show_disagreements(position)
        self._fen.setText(capture.fen_piece_placement or "")
        self._obstruction_choice.setCurrentIndex(
            self._obstruction_choice.findData(capture.obstruction_label)
            if capture.obstruction_label in ("clear", "obstructed") else -1
        )
        self._fen.setToolTip("")
        self._set_property_values(*self._saved_property_values(capture))
        self._update_edit_state()
        try:
            image = self._dataset.image(capture)
        except ValueError as error:
            self._image.set_photo(QPixmap())
            image_status = str(error)
        else:
            self._image.set_photo(_pixmap(image))
            image_status = capture.image_path
        details = [
            f"Source: {_CAPTURE_SOURCES[capture.capture_type]}",
            f"Captured: {capture.captured_at}",
            f"Capture ID: {capture.capture_id}\nSession: {capture.session_id}",
            f"Image: {image_status}",
        ]
        if capture.requested_fen_piece_placement is not None:
            details.insert(
                0, f"Original position (FEN): {capture.requested_fen_piece_placement}",
            )
        if capture.metadata.get("label_provenance") == _MANUAL_OCCUPATION_SOURCE:
            game_fen = capture.metadata.get("accepted_game_fen")
            if isinstance(game_fen, str):
                details.insert(0, f"Accepted game FEN at capture: {game_fen}")
            details.append(f"Projector mode at capture: {capture.metadata['projector_mode']}")
        self._details.setText("\n".join(details))

    def _show_square_menu(self, point: QPoint) -> None:
        if not self._captures:
            return
        capture = self._captures[self._index]
        if capture.task != "board":
            return
        square = square_at_position(
            point.toPointF(), self._board.width(), self._board.height(),
        )
        if square is None:
            return
        menu = QMenu(self)
        menu.addSection(square_name(square))
        menu.addAction("Verify current label").triggered.connect(
            lambda: self._verify_square_label(square)
        )
        menu.addSeparator()
        menu.addAction("Empty").triggered.connect(
            lambda: self._set_square_piece(square, None)
        )
        white_menu = menu.addMenu("White")
        black_menu = menu.addMenu("Black")
        for name, white, black in _REVIEW_PIECES:
            white_menu.addAction(name).triggered.connect(
                lambda _checked=False, piece=white: self._set_square_piece(square, piece)
            )
            black_menu.addAction(name).triggered.connect(
                lambda _checked=False, piece=black: self._set_square_piece(square, piece)
            )
        if capture.verification_status in ("verified", "partially_verified"):
            row, column = square
            index = row * 8 + column
            included = self._training_mask[index]
            menu.addSeparator()
            menu.addAction(
                "Exclude this square from training" if included
                else "Include this square in training"
            ).triggered.connect(lambda: self._set_square_inclusion(index, not included))
        menu.aboutToHide.connect(menu.deleteLater)
        menu.popup(self._board.mapToGlobal(point))

    def _set_square_piece(self, square: Square, piece: PieceCode | None) -> None:
        try:
            position = parse_fen_piece_placement(self._fen.text().strip())
            if piece is None:
                position.pop(square, None)
            else:
                position[square] = piece
            fen = fen_piece_placement(position)
        except ValueError as error:
            QMessageBox.warning(self, "Square not changed", str(error))
            return
        self._fen.setText(fen)
        self._verified_labels[square[0] * 8 + square[1]] = piece
        self._preview_position(fen)
        self._save_labels()

    def _verify_square_label(self, square: Square) -> None:
        try:
            position = parse_fen_piece_placement(self._fen.text().strip())
        except ValueError as error:
            QMessageBox.warning(self, "Square not verified", str(error))
            return
        self._verified_labels[square[0] * 8 + square[1]] = position.get(square)
        self._show_disagreements(position)
        self._save_labels()

    def _set_square_inclusion(self, index: int, included: bool) -> None:
        mask = list(self._training_mask)
        mask[index] = included
        self._training_mask = tuple(mask)
        self._save_labels()

    def _preview_position(self, value: str) -> None:
        if not self._captures or self._captures[self._index].task != "board":
            return
        try:
            position = parse_fen_piece_placement(value.strip())
        except ValueError as error:
            self._fen.setToolTip(str(error))
            return
        self._fen.setToolTip("")
        self._board.set_pieces(position)
        self._show_disagreements(position)

    def _load_equipment(self) -> None:
        try:
            boards, piece_sets = self._dataset.capture_equipment()
        except (DatasetError, ValueError) as error:
            self._equipment_error = str(error)
            return
        for selector, choices in (
            (self._board_selector, boards), (self._piece_set_selector, piece_sets),
        ):
            for number, name in choices:
                selector.addItem(f"{number} — {name}" if name else str(number), number)

    @staticmethod
    def _saved_property_values(capture: StoredCapture) -> tuple[int, int, int, str]:
        level = capture.metadata.get("illumination_level")
        return (
            capture.board_id, capture.piece_set_id,
            level if isinstance(level, int) and 0 <= level <= 100 else -1,
            str(capture.metadata.get("notes") or ""),
        )

    def _property_values(self) -> tuple[int | None, int | None, int, str]:
        board = self._board_selector.currentData()
        piece_set = self._piece_set_selector.currentData()
        return (
            board if isinstance(board, int) else None,
            piece_set if isinstance(piece_set, int) else None,
            self._illumination.value(), self._notes.toPlainText(),
        )

    def _set_property_values(
        self, board: int | None, piece_set: int | None, level: int, notes: str,
    ) -> None:
        self._board_selector.setCurrentIndex(
            -1 if board is None else self._board_selector.findData(board)
        )
        self._piece_set_selector.setCurrentIndex(
            -1 if piece_set is None else self._piece_set_selector.findData(piece_set)
        )
        self._illumination.setValue(level)
        self._notes.setPlainText(notes)

    def _has_property_draft(self) -> bool:
        return (
            bool(self._captures)
            and self._equipment_error is None
            and self._property_values()
            != self._saved_property_values(self._captures[self._index])
        )

    def _save_properties(self) -> None:
        if not self._has_property_draft():
            self._property_error = ""
            self._update_edit_state()
            return
        capture = self._captures[self._index]
        board, piece_set, level, notes = self._property_values()
        try:
            if board is None or piece_set is None:
                raise ValueError("Select a registered board and piece set.")
            self._dataset.edit_capture_properties(
                capture.capture_id,
                board_id=board,
                piece_set_id=piece_set,
                illumination=None if level == -1 else level,
                notes=notes,
            )
            saved = self._reload_current_capture(capture)
        except (DatasetError, ValueError) as error:
            self._property_error = str(error)
            self._update_edit_state()
            return
        self._property_error = ""
        self._set_property_values(*self._saved_property_values(saved))
        self._update_edit_state()

    def _save_labels(self) -> None:
        if self._has_label_draft() or (
            self._task == "obstruction" and self._captures
            and self._captures[self._index].verification_status == "unverified"
            and self._obstruction_choice.currentIndex() >= 0
        ):
            self._save_review(exclude=False)
        else:
            self._label_error = ""
            self._update_edit_state()

    def _select_obstruction_label(self, label: str) -> None:
        if self._captures:
            self._obstruction_choice.setCurrentIndex(self._obstruction_choice.findData(label))
            self._review_obstruction_label()

    def _review_obstruction_label(self) -> None:
        self._save_labels()
        if not self._label_error:
            self._update_unlabelled_navigation()
            self._navigate(1)

    def _accept_review(self) -> None:
        if self._has_property_draft():
            self._save_properties()
        if not self._has_property_draft():
            self._save_review(exclude=False, accept_image=True)

    def _exclude_capture(self) -> None:
        if self._confirm_discard_changes():
            self._save_review(exclude=True)

    def _save_review(self, *, exclude: bool, accept_image: bool = False) -> None:
        if not self._captures:
            return
        try:
            capture = self._captures[self._index]
            status: VerificationStatus
            if capture.task == "board":
                value = (
                    (capture.fen_piece_placement or "")
                    if exclude else self._fen.text().strip()
                )
                position = parse_fen_piece_placement(value)
                status = "rejected" if exclude else capture.verification_status
                if (
                    accept_image and not exclude and status == "unverified"
                    and capture.metadata.get("label_provenance") == _MANUAL_OCCUPATION_SOURCE
                ):
                    status = "verified"
                verified = (
                    None if exclude else
                    self._matching_verifications(position, self._verified_labels)
                )
                self._dataset.review_board_capture(
                    capture.capture_id,
                    position,
                    capture.training_mask if exclude else self._training_mask,
                    status,
                    verified_squares=verified,
                    accept_image=accept_image,
                )
            else:
                label: ObstructionLabel
                if exclude and capture.obstruction_label is not None:
                    label = capture.obstruction_label
                else:
                    selected = self._obstruction_choice.currentData()
                    if selected == "clear":
                        label = "clear"
                    elif selected == "obstructed":
                        label = "obstructed"
                    else:
                        raise ValueError("Select Obstructed or Not obstructed.")
                status = "rejected" if exclude else "verified"
                self._dataset.review_obstruction_capture(
                    capture.capture_id,
                    label,
                    status,
                )
            if accept_image or exclude:
                self._reload_captures(capture.capture_id)
                saved = None
            else:
                saved = self._reload_current_capture(capture)
        except (DatasetError, ValueError) as error:
            self._label_error = str(error)
            self._update_edit_state()
            return
        self._label_error = ""
        if saved is None:
            self._display()
        else:
            if saved.fen_piece_placement is not None:
                self._fen.setText(saved.fen_piece_placement)
                position = parse_fen_piece_placement(saved.fen_piece_placement)
                self._verified_labels = {
                    index: position.get(divmod(index, 8)) for index in saved.verified_squares
                }
                self._preview_position(saved.fen_piece_placement)
            self._update_edit_state()

    def _delete_capture(self, *, confirm: bool = True) -> None:
        if not self._captures:
            return
        if confirm and QMessageBox.question(
            self, "Delete capture?",
            "Permanently delete this capture, its image, and its saved labels?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        ) != QMessageBox.StandardButton.Yes:
            return
        capture = self._captures[self._index]
        try:
            self._dataset.delete_capture(capture.capture_id)
        except (DatasetError, OSError, ValueError) as error:
            QMessageBox.warning(self, "Capture deletion problem", str(error))
        self._reload_captures(capture.capture_id)
        self._display()

    def _reload_current_capture(self, capture: StoredCapture) -> StoredCapture:
        matches = self._dataset.captures(capture_id=capture.capture_id)
        if not matches:
            raise ValueError("The capture is no longer in the dataset.")
        saved = matches[0]
        self._captures[self._index] = saved
        return saved


class GeneratedPositionCollector(QDialog):
    def __init__(
        self,
        tools: "WholeBoardVisionTools",
        parent: "CameraWindow",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Generated-position collection")
        self._tools = tools
        self._position = generated_training_position()
        self._board = ChessboardWidget()
        self._status = QLabel()
        self._status.setWordWrap(True)
        self._capture_timer = QTimer(self)
        self._capture_timer.setSingleShot(True)
        self._capture_timer.timeout.connect(self._capture)
        self.finished.connect(self._capture_timer.stop)
        self.finished.connect(self._clear_projection)
        self._frame_before_blackout: ImageArray | None = None
        self._capture_illumination: int | None = None
        self._open_review = False
        self._using_saved_grid = False
        new_position = QPushButton("New position")
        starting_position = QPushButton("Standard starting position")
        capture_only = QPushButton("Capture only")
        capture_and_review = QPushButton("Capture and review")
        close = QPushButton("Close")
        new_position.clicked.connect(self._next_position)
        starting_position.clicked.connect(self._show_starting_position)
        capture_only.clicked.connect(lambda: self._capture_after_blackout(False))
        capture_and_review.clicked.connect(lambda: self._capture_after_blackout(True))
        close.clicked.connect(self.accept)
        buttons = QHBoxLayout()
        self._position_buttons = (
            new_position, starting_position, capture_only, capture_and_review,
        )
        for button in self._position_buttons:
            buttons.addWidget(button)
        buttons.addStretch(1)
        buttons.addWidget(close)
        layout = QVBoxLayout(self)
        layout.addWidget(self._board, 1)
        layout.addWidget(self._status)
        layout.addLayout(buttons)
        self._project_position()

    def _next_position(self) -> None:
        self._position = generated_training_position(self._position)
        self._project_position()

    def _show_starting_position(self) -> None:
        self._position = standard_position()
        self._project_position()

    def _project_position(self) -> None:
        window = self._tools.window
        self._board.set_pieces(self._position)
        if not window._open_projector():
            self._status.setText("Projection unavailable: could not open the projector.")
            return
        saved_notice = ""
        if window._calibration_result is None:
            try:
                saved = window._saved_collection_projection_grid()
            except (OSError, ValueError) as error:
                self._status.setText(f"Projection unavailable: {error}")
                return
            if saved is None:
                self._status.setText(
                    "Projection unavailable: no saved grid matches this display."
                )
                return
            source, grid = saved
            window._projector_window.set_projector_grid(grid)
            self._using_saved_grid = True
            saved_notice = (
                f"Using old grid ({source.name}) for projection only. "
                "Calibrate the board before capturing images.\n"
            )
        pieces = tuple(
            (
                *window._physical_board_square(row, column),
                _PIECE_LABELS[piece],
            )
            for (row, column), piece in self._position.items()
        )
        window._cancel_pending_alignment_mapping()
        window._suspend_selected_square()
        window._alignment_monitor.set_paused("generated-position alignment grid")
        window._projector_window.show_training_position(pieces)
        self._status.setText(
            f"{saved_notice}Align the board with the grid and arrange the pieces."
            + ("" if saved_notice else " Capture only when the pieces match the displayed position.")
        )

    def _clear_projection(self) -> None:
        window = self._tools.window
        self._restore_capture_illumination()
        if window._projector_window.output_mode == "training_position":
            window._black_projector()
        else:
            window._alignment_monitor.set_black()
        if self._using_saved_grid and window._calibration_result is None:
            window._projector_window.clear_projector_grid()

    def _capture_after_blackout(self, open_review: bool) -> None:
        window = self._tools.window
        if window._calibration_result is None:
            self._status.setText(
                "Capture unavailable: calibrate the board before saving training images."
            )
            return
        self._frame_before_blackout = window._latest_frame
        window._black_projector()
        if (
            window._projector_window.output_mode != "black"
            or not window._projector_window.isVisible()
        ):
            self._status.setText("Capture unavailable: could not clear the projector.")
            return
        window._alignment_monitor.set_paused("generated-position capture blackout")
        self._capture_illumination = randint(10, 60)
        window._projector_window.set_board_illumination_percent(self._capture_illumination)
        if (
            window._projector_window.effective_board_illumination_percent
            != self._capture_illumination
        ):
            self._restore_capture_illumination()
            self._status.setText("Capture unavailable: calibrated board illumination is off.")
            return
        self._open_review = open_review
        for button in self._position_buttons:
            button.setEnabled(False)
        self._status.setText(f"Waiting for {self._capture_illumination}% illumination to settle...")
        self._capture_timer.start(1000)

    def _restore_capture_illumination(self) -> None:
        if self._capture_illumination is not None:
            window = self._tools.window
            window._projector_window.set_board_illumination_percent(
                window._board_illumination_percent
            )
            self._capture_illumination = None

    def _capture(self) -> None:
        for button in self._position_buttons:
            button.setEnabled(True)
        window = self._tools.window
        illumination = self._capture_illumination
        frame = window._latest_frame
        applied = window._projector_window.effective_board_illumination_percent
        self._restore_capture_illumination()
        if (
            illumination is None
            or illumination != applied
            or window._projector_window.output_mode != "black"
            or not window._projector_window.isVisible()
        ):
            self._status.setText("Capture unavailable: capture illumination was interrupted.")
            return
        calibration = window._calibration_result
        if (
            frame is None
            or frame is self._frame_before_blackout
            or calibration is None
        ):
            self._status.setText(
                "Capture unavailable: no fresh calibrated camera frame."
            )
            return
        try:
            canonical = _training_image(
                frame,
                calibration.mapping.camera_grid,
                self._tools.window._board_quarter_turns,
            )
            capture_id = self._tools.board_dataset.save_board_capture(
                canonical,
                self._position,
                requested_position=self._position,
                verification_status="verified",
                training_mask=[True] * 64,
                capture_type="generated",
                frame_timestamp=utc_now(),
                session_id=self._tools.session_id,
                board_id=self._tools.board_id,
                piece_set_id=self._tools.piece_set_id,
                metadata={
                    "illumination_level": illumination,
                    "label_provenance": "displayed-generated-position",
                },
            )
        except (DatasetError, OSError, ValueError) as error:
            self._status.setText(f"Capture failed: {error}")
            return
        saved = "Image and displayed position saved for training."
        if self._open_review:
            self._status.setText(saved)
            self._tools.show_explorer(capture_id=capture_id)
        else:
            self._next_position()
            self._status.setText(f"{saved}\n{self._status.text()}")


class ObstructionCollector(QDialog):
    def __init__(self, tools: "WholeBoardVisionTools", parent: "CameraWindow") -> None:
        super().__init__(parent)
        self.setWindowTitle("Obstruction image collection")
        self.resize(640, 620)
        self._tools = tools
        self._session_id = uuid4().hex
        self._saved: list[tuple[str, ObstructionLabel]] = []
        self._label: ObstructionLabel = "clear"
        self._remaining = 0
        self._countdown = 0
        self._previous_frame: ImageArray | None = None
        self._illumination: int | None = None
        self._last_illumination: int | None = None
        self._tone_sink: QAudioSink | None = None
        self._tone_buffer = QBuffer(self)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._capture_next)
        self.finished.connect(self._timer.stop)
        self.finished.connect(self._restore_illumination)

        self._photo = _CapturePhoto()
        self._counts = QLabel()
        self._status = QLabel(
            "Keep the board aligned. Leave the pieces in place and capture both "
            "clear views and obstructions, including at the edges."
        )
        self._status.setWordWrap(True)
        self._audio_status = QLabel()
        self._audio_status.setWordWrap(True)
        self._audio_status.hide()
        self._clear = QPushButton("Capture clear")
        self._obstructed = QPushButton("Capture obstructed")
        self._undo = QPushButton("Undo last capture")
        close = QPushButton("Close")
        self._clear.clicked.connect(lambda: self._start("clear"))
        self._obstructed.clicked.connect(lambda: self._start("obstructed"))
        self._undo.clicked.connect(self._undo_capture)
        close.clicked.connect(self.accept)
        buttons = QHBoxLayout()
        for button in (self._clear, self._obstructed, self._undo, close):
            button.setAutoDefault(False)
            buttons.addWidget(button)
        layout = QVBoxLayout(self)
        layout.addWidget(self._photo, 1)
        layout.addWidget(self._counts)
        layout.addWidget(self._status)
        layout.addWidget(self._audio_status)
        layout.addLayout(buttons)
        self._update_controls()

    def _update_controls(self) -> None:
        clear = sum(label == "clear" for _, label in self._saved)
        self._counts.setText(
            f"This session: {clear} clear, {len(self._saved) - clear} obstructed."
        )
        idle = self._remaining == 0
        self._clear.setEnabled(idle)
        self._obstructed.setEnabled(idle)
        self._undo.setEnabled(idle and bool(self._saved))

    def _start(self, label: ObstructionLabel) -> None:
        self._label = label
        self._remaining = 3 if label == "obstructed" else 1
        self._countdown = 3 if label == "obstructed" else 0
        self._update_controls()
        self._status.setText(
            "Position the obstruction. Capture starts in 3 seconds..."
            if self._countdown else "Waiting for a fresh camera frame..."
        )
        if self._countdown:
            self._timer.start(1000)
        else:
            self._prepare_frame(150)

    def _prepare_frame(self, camera_only_delay: int) -> None:
        window = self._tools.window
        projector = window._projector_window
        self._previous_frame = window._latest_frame
        if not projector.isVisible() and self._illumination is None:
            self._status.setText(f"{self._status.text()} No active projector; using ambient light.")
            self._timer.start(camera_only_delay)
            return
        if not projector.isVisible() or projector.output_mode != "black":
            self._stop_capture("Projector lighting is unavailable or an overlay is active.")
            return
        previous = self._last_illumination
        illumination = randint(10, 60 if previous is None else 59)
        if previous is not None and illumination >= previous:
            illumination += 1
        self._illumination = illumination
        projector.set_board_illumination_percent(illumination)
        if projector.effective_board_illumination_percent != illumination:
            self._stop_capture("Calibrated projector illumination could not be applied.")
            return
        self._timer.start(1000)

    def _restore_illumination(self) -> None:
        if self._illumination is not None:
            window = self._tools.window
            window._projector_window.set_board_illumination_percent(
                window._board_illumination_percent
            )
            self._illumination = None

    def _stop_capture(self, error: str) -> None:
        self._remaining = 0
        self._restore_illumination()
        self._status.setText(f"Capture stopped: {error}")
        self._update_controls()

    def _play_capture_tone(self) -> None:
        sink = self._tone_sink
        if sink is None:
            output = QMediaDevices.defaultAudioOutput()
            audio_format = QAudioFormat()
            sample_rate = 48_000
            audio_format.setSampleRate(sample_rate)
            audio_format.setChannelCount(2)
            audio_format.setSampleFormat(QAudioFormat.SampleFormat.Int16)
            if output.isNull() or not output.isFormatSupported(audio_format):
                self._show_audio_error("No compatible default audio output.")
                return
            sample = np.arange(6_720)
            fade = np.minimum(np.minimum(sample, sample.size - 1 - sample) / 384, 1)
            tone = 11_000 * fade * np.sin(2 * np.pi * 900 * sample / sample_rate)
            stereo = np.repeat(tone.astype(np.int16), 2)
            self._tone_buffer.setData(QByteArray(stereo.tobytes()))
            if not self._tone_buffer.open(QIODevice.OpenModeFlag.ReadOnly):
                self._show_audio_error(self._tone_buffer.errorString())
                return
            sink = QAudioSink(output, audio_format, self)
            sink.stateChanged.connect(self._capture_audio_state_changed)
            self._tone_sink = sink
        else:
            sink.reset()
        if not self._tone_buffer.seek(0):
            self._show_audio_error(self._tone_buffer.errorString())
            return
        self._audio_status.hide()
        sink.start(self._tone_buffer)
        self._capture_audio_state_changed()

    def _capture_audio_state_changed(self) -> None:
        sink = self._tone_sink
        if sink is not None:
            error = sink.error()
            if error != QtAudio.Error.NoError:
                self._show_audio_error(error.name)

    def _show_audio_error(self, message: str) -> None:
        self._audio_status.setText(f"Capture tone unavailable: {message}")
        self._audio_status.show()

    def _capture_next(self) -> None:
        if self._countdown:
            self._countdown -= 1
            if self._countdown:
                self._status.setText(f"Capture starts in {self._countdown}...")
                if self._countdown == 1:
                    self._prepare_frame(1000)
                else:
                    self._timer.start(1000)
                return
        window = self._tools.window
        frame = window._latest_frame
        calibration = window._calibration_result
        projector = window._projector_window
        try:
            if (
                frame is None or frame is self._previous_frame
                or calibration is None or not window._camera_geometry_ready
            ):
                raise ValueError("No fresh frame with verified camera calibration.")
            illumination = self._illumination
            if (
                projector.isVisible() != (illumination is not None)
                or (
                    illumination is not None and (
                        projector.output_mode != "black"
                        or projector.effective_board_illumination_percent != illumination
                    )
                )
            ):
                raise ValueError("Capture illumination was interrupted.")
            rectify = _training_image if self._label == "clear" else canonical_board_image
            image = rectify(frame, calibration.mapping.camera_grid, window._board_quarter_turns)
            capture_id = self._tools.obstruction_dataset.save_obstruction_capture(
                image,
                self._label,
                verification_status="verified",
                capture_type="diagnostic",
                frame_timestamp=utc_now(),
                session_id=self._session_id,
                board_id=self._tools.board_id,
                piece_set_id=self._tools.piece_set_id,
                metadata={
                    "label_provenance": "operator-obstruction-collection",
                    "illumination_level": 0 if illumination is None else illumination,
                },
            )
        except (DatasetError, OSError, ValueError, cv2.error) as error:
            self._stop_capture(str(error))
            return
        else:
            if illumination is not None:
                self._last_illumination = illumination
            self._saved.append((capture_id, self._label))
            self._play_capture_tone()
            self._photo.set_photo(_pixmap(image))
            self._remaining -= 1
            self._status.setText(
                f"Saved {self._label} image. Move the obstruction before the next shot..."
                if self._remaining else f"Saved {self._label} image."
            )
            if self._remaining:
                self._prepare_frame(1000)
            else:
                self._restore_illumination()
        self._update_controls()

    def _undo_capture(self) -> None:
        dataset = self._tools.obstruction_dataset
        capture_id, _ = self._saved[-1]
        try:
            dataset.delete_capture(capture_id)
        except (DatasetError, OSError, ValueError) as error:
            self._status.setText(f"Could not undo capture: {error}")
            return
        self._saved.pop()
        self._photo.set_photo(QPixmap())
        self._status.setText("Last capture removed.")
        if self._saved:
            try:
                previous = dataset.captures(capture_id=self._saved[-1][0])
                if not previous:
                    raise ValueError("Previous capture is no longer in the dataset.")
                self._photo.set_photo(_pixmap(dataset.image(previous[0])))
            except (DatasetError, OSError, ValueError) as error:
                self._status.setText(f"Last capture removed. Preview unavailable: {error}")
        self._update_controls()


def _publish_occupation_candidate(staging: Path, destination: Path) -> None:
    model = BoardRecognitionModel(staging / _CANDIDATE_FILENAME)
    sample = np.zeros((CANONICAL_IMAGE_SIZE, CANONICAL_IMAGE_SIZE, 3), np.uint8)
    prediction = model.predict(sample)
    if not (
        np.isfinite(prediction.occupancy).all()
        and np.isfinite(prediction.white).all()
    ):
        raise ValueError("The test candidate returned non-finite predictions.")
    staging.rename(destination)


def _publish_obstruction_candidate(staging: Path, destination: Path) -> None:
    model = ObstructionAiModel(staging / OBSTRUCTION_MODEL_PATH.name)
    sample = np.zeros((CANONICAL_IMAGE_SIZE, CANONICAL_IMAGE_SIZE, 3), np.uint8)
    model.classify(model.predict(sample))
    staging.rename(destination)


def _promote_if_eligible(candidate: Path) -> str:
    try:
        evaluation = json.loads(candidate.with_suffix(".evaluation.json").read_text(encoding="utf-8"))
        if (
            not isinstance(evaluation, dict)
            or type(evaluation.get("passed")) is not bool
            or not isinstance(evaluation.get("message"), str)
        ):
            raise ValueError("Invalid gameplay holdout report.")
        if not evaluation["passed"]:
            return f"Test model saved. Gameplay model unchanged. {evaluation['message']}"
        activate_gameplay_model(candidate)
    except (OSError, ValueError) as error:
        return f"Test model saved. Gameplay model unchanged: {error}"
    return f"Gameplay model installed. Restart the app to use it. {evaluation['message']}"


class _LiveVisionTest(QDialog):
    def __init__(self, window: CameraWindow, title: str, mode: DisplayMode) -> None:
        super().__init__(window)
        self._window = window
        self._mode = mode
        self._calibration = window._calibration_result
        self._settled_frame: ImageArray | None = None
        self._frame_deadline = 0.0
        self._phase: Literal["settling", "reading", "showing"] = "settling"
        self.setWindowTitle(title)
        self._status = QLabel("Waiting for a clean camera frame...")
        self._status.setWordWrap(True)
        stop = QPushButton("Stop test")
        stop.clicked.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(self._status)
        layout.addWidget(stop)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self._step)

    def start(self) -> None:
        self._begin_reading()

    def clear(self) -> None:
        self._timer.stop()
        if self._window._projector_window.output_mode == self._mode:
            self._window._projector_window.show_black()

    def _begin_reading(self) -> None:
        self._render_prediction(None)
        self._phase = "settling"
        self._timer.start(200)

    def _step(self) -> None:
        window = self._window
        projector = window._projector_window
        calibration = window._calibration_result
        try:
            if (
                not projector.isVisible()
                or projector.output_mode != self._mode
                or calibration is None
                or calibration is not self._calibration
            ):
                raise ValueError("The calibrated projector is no longer available.")
            if self._phase == "showing":
                self._begin_reading()
                return
            frame = window._latest_frame
            if self._phase == "settling":
                # Discard even the latest frame delivered during settling.
                self._settled_frame = frame
                self._frame_deadline = monotonic() + 2.0
                self._phase = "reading"
            if frame is None or frame is self._settled_frame:
                if monotonic() >= self._frame_deadline:
                    raise ValueError(
                        "No fresh camera frame arrived after clearing the highlights."
                    )
                self._timer.start(25)
                return
            image = canonical_board_image(
                frame, calibration.mapping.camera_grid, window._board_quarter_turns,
            )
            self._render_prediction(image)
            self._phase = "showing"
            self._timer.start(500)
        except (ValueError, RuntimeError, cv2.error) as error:
            self.clear()
            self._status.setText(f"Test stopped: {error}")

    def _render_prediction(self, image: ImageArray | None) -> None:
        raise NotImplementedError


class OccupationTest(_LiveVisionTest):
    def __init__(self, window: CameraWindow, model: BoardPredictor) -> None:
        super().__init__(window, "Test occupation AI", "occupation_test")
        self._model = model

    def _render_prediction(self, image: ImageArray | None) -> None:
        window = self._window
        projector = window._projector_window
        if image is None:
            projector.show_test_occupation(())
            return
        prediction = self._model.predict(image)
        occupied = prediction.occupancy >= self._model.occupancy_threshold
        if not (
            np.isfinite(prediction.occupancy).all()
            and np.isfinite(prediction.white[occupied]).all()
        ):
            raise ValueError("The test candidate returned non-finite predictions.")
        squares = tuple(
            (
                *window._physical_board_square(row, col),
                bool(prediction.white[row, col] >= 0.5),
            )
            for row in range(8)
            for col in range(8)
            if occupied[row, col]
        )
        projector.show_test_occupation(squares)
        self._status.setText(f"Predicted occupied squares: {len(squares)}")


class ObstructionTest(_LiveVisionTest):
    def __init__(self, window: CameraWindow, model: ObstructionAiModel) -> None:
        super().__init__(window, "Test obstruction AI", "obstruction_test")
        self._model = model

    def _render_prediction(self, image: ImageArray | None) -> None:
        window = self._window
        obstructed = False
        if image is not None:
            probability = self._model.predict(image)
            decision = self._model.classify(probability)
            obstructed = decision == "obstructed"
            self._status.setText(f"Obstruction AI: {decision} ({probability:.0%})")
        window._projector_window.show_test_obstruction(obstructed, window._board_quarter_turns)


class _VisionTraining(QDialog):
    def __init__(
        self, parent: QWidget, dataset_root: Path, task: Literal["occupation", "obstruction"],
    ) -> None:
        super().__init__(parent)
        self.task = task
        self._destination = _TEST_MODELS if task == "occupation" else _OBSTRUCTION_TEST_MODELS
        self._destination.mkdir(parents=True, exist_ok=True)
        self._staging = TemporaryDirectory(prefix=".training-", dir=self._destination)
        self._dataset_root = dataset_root
        self._running = False
        self._cancelled = False
        self.setWindowTitle(f"Train {task} AI")
        self.resize(640, 400)
        self._status = QLabel("Training a DirectML candidate and checking the gameplay holdout...")
        self._status.setWordWrap(True)
        self._log = QPlainTextEdit()
        self._log.setReadOnly(True)
        self._log.setMaximumBlockCount(500)
        self._button = QPushButton("Cancel training")
        self._button.clicked.connect(self._cancel_or_close)
        layout = QVBoxLayout(self)
        layout.addWidget(self._status)
        layout.addWidget(self._log)
        layout.addWidget(self._button)
        self._process = QProcess(self)
        self._process.setWorkingDirectory(str(_PROJECT_ROOT))
        self._process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self._process.readyReadStandardOutput.connect(self._append_output)
        self._process.finished.connect(self._process_finished)
        self._process.errorOccurred.connect(self._process_error)

    def start(self) -> None:
        self._running = True
        module, filename = (
            ("scripts.train_board_recognition", _CANDIDATE_FILENAME)
            if self.task == "occupation"
            else ("scripts.train_obstruction_detector", OBSTRUCTION_MODEL_PATH.name)
        )
        self._process.start(sys.executable, [
            "-u", "-m", module,
            "--dataset", str(self._dataset_root),
            "--output", str(Path(self._staging.name) / filename),
            "--device", "directml", "--gameplay-holdout",
        ])

    def reject(self) -> None:
        if self._running:
            self.hide()
        else:
            super().reject()

    def _cancel_or_close(self) -> None:
        if self._running:
            self._cancelled = True
            self._button.setEnabled(False)
            self._status.setText("Cancelling training...")
            self._process.kill()
        else:
            self.reject()

    def shutdown(self) -> None:
        self._cancelled = True
        if self._process.state() != QProcess.ProcessState.NotRunning:
            self._process.kill()
            if not self._process.waitForFinished():
                raise OSError(f"Could not stop training: {self._process.errorString()}")
        self.reject()

    def _append_output(self) -> None:
        output = bytes(self._process.readAllStandardOutput().data()).decode("utf-8", "replace")
        self._log.moveCursor(QTextCursor.MoveOperation.End)
        self._log.insertPlainText(output)
        self._log.ensureCursorVisible()

    def _process_finished(self, code: int, exit_status: QProcess.ExitStatus) -> None:
        self._append_output()
        if self._cancelled:
            message = "Training cancelled. Previous test model unchanged."
        elif code != 0 or exit_status != QProcess.ExitStatus.NormalExit:
            message = f"Training failed (exit code {code}); see output below."
        else:
            try:
                publish = (
                    _publish_occupation_candidate if self.task == "occupation"
                    else _publish_obstruction_candidate
                )
                destination = self._destination / f"{time_ns()}-{uuid4().hex}"
                publish(Path(self._staging.name), destination)
            except (OSError, ValueError, cv2.error) as error:
                message = f"Candidate was not saved: {error}"
            else:
                filename = _CANDIDATE_FILENAME if self.task == "occupation" else OBSTRUCTION_MODEL_PATH.name
                message = _promote_if_eligible(destination / filename)
        self._finish(message)

    def _process_error(self, error: QProcess.ProcessError) -> None:
        if error == QProcess.ProcessError.FailedToStart:
            self._finish(
                "Training cancelled. Previous test model unchanged."
                if self._cancelled else f"Could not start training: {self._process.errorString()}"
            )

    def _finish(self, message: str) -> None:
        self._running = False
        try:
            self._staging.cleanup()
        except OSError as error:
            message += f" Could not clean up training files: {error}"
        self._status.setText(message)
        self._button.setText("Close")
        self._button.setEnabled(True)


@dataclass(frozen=True)
class _TrialFrame:
    image: ImageArray
    timestamp: str
    decision: str


class _OfflineObstructionTrial:
    def __init__(self) -> None:
        self.detector = BoardEdgeActivityDetector(quiet_observations=3)
        self.model: ObstructionAiModel | None = None
        self.reset()

    def reset(self) -> None:
        self.detector.reset()
        self._previous_frame: ImageArray | None = None
        self._blocking = True
        self.discard_capture()

    def discard_capture(self) -> None:
        self._entry: _TrialFrame | None = None
        self._peak: _TrialFrame | None = None
        self._peak_score = 0

    def observe(
        self, frame: ImageArray, grid: FloatArray, turns: int, *, collect_images: bool,
        promotion_regions: FloatArray | None = None,
    ) -> tuple[bool, str, tuple[tuple[str, _TrialFrame], ...]]:
        if frame is self._previous_frame:
            return self._blocking, "", ()
        active = self.detector.observe(frame, grid, promotion_regions=promotion_regions)
        self._previous_frame = frame
        self._blocking = active or not self.detector.armed
        if self.model is None:
            decision = "unavailable"
            advisory = "candidate unavailable"
        else:
            try:
                canonical = canonical_board_image(frame, grid, turns)
                decision = self.model.classify(self.model.predict(canonical))
                advisory = f"AI says {decision}"
            except (ValueError, RuntimeError, cv2.error) as error:
                decision = "error"
                advisory = f"advisory AI failed: {error}"
        if not collect_images:
            return self._blocking, advisory, ()
        if active and (self.detector.crossing_detected or self._entry is not None):
            sample = _TrialFrame(frame, utc_now(), decision)
            if self._entry is None:
                self._entry = sample
                self._peak_score = 0
            elif self.detector.largest_component_inside_pixels > self._peak_score:
                self._peak = sample
                self._peak_score = self.detector.largest_component_inside_pixels
        if self._blocking or self._entry is None:
            return self._blocking, advisory, ()
        samples = [("entry", self._entry)]
        if self._peak is not None:
            samples.append(("handling", self._peak))
        samples.append(("quiet", _TrialFrame(frame, utc_now(), decision)))
        self._entry = self._peak = None
        return False, advisory, tuple(samples)


def _save_trial_frames(
    dataset: WholeBoardDataset,
    samples: tuple[tuple[str, _TrialFrame], ...],
    grid: FloatArray,
    turns: int,
    session: str,
    board_id: int,
    piece_set_id: int,
    illumination: int,
) -> None:
    entry: ImageArray | None = None
    attempt = uuid4().hex
    for phase, sample in samples:
        canonical = canonical_board_image(sample.image, grid, turns)
        if phase != "quiet":
            thumbnail = cv2.resize(canonical, (96, 96), interpolation=cv2.INTER_AREA)
            if phase == "entry":
                entry = thumbnail
            elif entry is not None and np.mean(np.max(cv2.absdiff(entry, thumbnail), axis=2) > 12) < 0.01:
                continue
        dataset.save_obstruction_capture(
            canonical, "unknown", verification_status="unverified", capture_type="gameplay",
            frame_timestamp=sample.timestamp, session_id=session, board_id=board_id,
            piece_set_id=piece_set_id, metadata={
                "label_provenance": "offline-obstruction-trial",
                "reach_id": attempt,
                "reach_phase": phase,
                "advisory_decision": sample.decision,
                "illumination_level": illumination,
            },
        )


@dataclass
class WholeBoardVisionTools:
    window: "CameraWindow"
    _trial_writer: ThreadPoolExecutor | None = None

    def __post_init__(self) -> None:
        self._diagnostic_dialog: QDialog | None = None
        self._training_dialog: _VisionTraining | None = None
        self.board_dataset = WholeBoardDataset.create(_BOARD_DATA)
        self.obstruction_dataset = WholeBoardDataset.create(_OBSTRUCTION_DATA)
        self.board_id = max(
            1,
            int(str(self.window._settings.value(_BOARD_ID_SETTING, 1))),
        )
        self.piece_set_id = max(
            1,
            int(str(self.window._settings.value(_PIECE_SET_ID_SETTING, 1))),
        )
        self.collect_gameplay_occupation = bool(self.window._settings.value(
            _COLLECT_GAMEPLAY_OCCUPATION_SETTING, True, type=bool,
        ))
        self.collect_gameplay_obstruction = bool(self.window._settings.value(
            _COLLECT_GAMEPLAY_OBSTRUCTION_SETTING, True, type=bool,
        ))
        self.capture_interval = max(
            1,
            int(
                str(
                    self.window._settings.value(
                        _CAPTURE_INTERVAL_SETTING,
                        10,
                    )
                )
            ),
        )
        self.move_count = 0
        self.session_id = uuid4().hex
        self.last_obstruction: bool | None = None
        self.offline_trial: _OfflineObstructionTrial | None = None
        self._trial_write: Future[None] | None = None
        self._trial_write_timer = QTimer(self.window)
        self._trial_write_timer.setInterval(100)
        self._trial_write_timer.timeout.connect(self._finish_trial_write)
        self.board_dataset.register_board(self.board_id)
        self.board_dataset.register_piece_set(
            self.piece_set_id,
            STANDARD_EQUIPMENT_INVENTORY,
        )
        self.obstruction_dataset.register_board(self.board_id)
        self.obstruction_dataset.register_piece_set(
            self.piece_set_id,
            STANDARD_EQUIPMENT_INVENTORY,
        )

    def show_explorer(self, *, capture_id: str | None = None) -> None:
        ImageExplorer(
            self.board_dataset, self.window, capture_id=capture_id,
            settings=self.window._settings,
        ).exec()

    def show_obstruction_explorer(self) -> None:
        ImageExplorer(
            self.obstruction_dataset, self.window, settings=self.window._settings,
            task="obstruction",
        ).exec()

    def toggle_offline_trial(self, enabled: bool) -> None:
        self.window._occupancy_detector.reset_observations()
        self.window._reference_move_tracker.reset_activity()
        self.window._gameplay_confirmation_occupied_ui = None
        if not enabled:
            self.offline_trial = None
            self.window._projector_status.setText("Offline obstruction trial off.")
            return
        trial = _OfflineObstructionTrial()
        self.offline_trial = trial
        try:
            trial.model = _load_obstruction_test_model()
        except (OSError, ValueError) as error:
            self.window._projector_status.setText(f"Trial advisory model unavailable: {error}")
        else:
            self.window._projector_status.setText("Offline obstruction trial on; select Offline legal game.")

    def observe_offline_trial(
        self, trial: _OfflineObstructionTrial, *, promotion_regions: FloatArray | None = None,
    ) -> bool:
        window = self.window
        frame = window._latest_frame
        calibration = window._calibration_result
        if frame is None or calibration is None:
            return True
        grid = calibration.mapping.camera_grid
        try:
            blocking, advisory, samples = trial.observe(
                frame, grid, window._board_quarter_turns,
                collect_images=self.collect_gameplay_obstruction,
                promotion_regions=promotion_regions,
            )
        except (ValueError, RuntimeError, cv2.error) as error:
            trial.reset()
            window._occupancy_status.setText(f"Offline obstruction trial paused: {error}")
            return True
        if blocking:
            window._occupancy_status.setText("Offline trial waiting for the board view to settle.")
        if advisory:
            window._projector_status.setText(f"Offline obstruction trial: {advisory} (advisory only).")
        if samples:
            self._finish_trial_write()
            if self._trial_write is not None:
                self._report_trial_capture("Offline trial capture skipped: the image writer is busy.")
            else:
                if self._trial_writer is None:
                    self._trial_writer = ThreadPoolExecutor(max_workers=1)
                self._trial_write = self._trial_writer.submit(
                    _save_trial_frames, self.obstruction_dataset, samples, grid.copy(),
                    window._board_quarter_turns, self.session_id, self.board_id,
                    self.piece_set_id, window._board_illumination_percent,
                )
                self._trial_write_timer.start()
        return blocking

    def _report_trial_capture(self, message: str) -> None:
        self.window._projector_status.setText(message)
        self.window._record_runtime_diagnostic("obstruction-trial-capture", message)

    def _finish_trial_write(self) -> None:
        pending = self._trial_write
        if pending is None or not pending.done():
            return
        self._trial_write = None
        self._trial_write_timer.stop()
        try:
            pending.result()
        except (DatasetError, OSError, ValueError, cv2.error) as error:
            self._report_trial_capture(f"Offline trial capture failed: {error}")

    def collect_generated_positions(self) -> None:
        GeneratedPositionCollector(self, self.window).exec()

    def collect_obstruction_images(self) -> None:
        window = self.window
        title = "Obstruction image collection"
        if (
            window._latest_frame is None or window._calibration_result is None
            or not window._camera_geometry_ready
        ):
            QMessageBox.warning(window, title, "A live camera and verified calibration are required.")
            return

        def run() -> None:
            dialog = ObstructionCollector(self, window)
            self._diagnostic_dialog = dialog
            try:
                dialog.exec()
            finally:
                self._diagnostic_dialog = None
                dialog.deleteLater()
                window._alignment_monitor.set_black()

        window._run_exclusive_board_diagnostic(title, run)

    def train_occupation(self) -> None:
        self._train("occupation")

    def train_obstruction(self) -> None:
        self._train("obstruction")

    def _train(self, task: Literal["occupation", "obstruction"]) -> None:
        dialog = self._training_dialog
        if dialog is not None and dialog.task != task and not dialog._running:
            dialog.reject()
            dialog = None
        if dialog is None:
            dataset = self.board_dataset if task == "occupation" else self.obstruction_dataset
            try:
                dialog = _VisionTraining(self.window, dataset.root, task)
            except OSError as error:
                QMessageBox.warning(self.window, f"Train {task} AI", str(error))
                return
            self._training_dialog = dialog

            def release_dialog() -> None:
                self._training_dialog = None
                dialog.deleteLater()

            dialog.finished.connect(release_dialog)
            dialog.start()
        dialog.showNormal()
        dialog.raise_()
        dialog.activateWindow()

    def test_occupation(self) -> None:
        title = "Test occupation AI"
        window = self.window
        if window._calibration_result is None or window._latest_frame is None:
            QMessageBox.warning(window, title, "A live camera and active calibration are required.")
            return
        try:
            model = _load_test_model()
        except (OSError, ValueError) as error:
            QMessageBox.warning(window, title, str(error))
            return
        self._run_live_test(title, lambda: OccupationTest(window, model))

    def test_obstruction(self) -> None:
        title = "Test obstruction AI"
        window = self.window
        if window._calibration_result is None or window._latest_frame is None:
            QMessageBox.warning(window, title, "A live camera and active calibration are required.")
            return
        try:
            model = _load_obstruction_test_model()
        except (OSError, ValueError) as error:
            QMessageBox.warning(window, title, str(error))
            return
        self._run_live_test(title, lambda: ObstructionTest(window, model))

    def _run_live_test(self, title: str, create_dialog: Callable[[], _LiveVisionTest]) -> None:
        window = self.window
        def run() -> None:
            if not window._open_projector():
                return
            window._cancel_pending_alignment_mapping()
            window._suspend_selected_square()
            window._alignment_monitor.set_paused(title)
            dialog = create_dialog()
            self._diagnostic_dialog = dialog
            try:
                dialog.start()
                dialog.exec()
            except (ValueError, RuntimeError) as error:
                QMessageBox.warning(window, title, str(error))
            finally:
                dialog.clear()
                self._diagnostic_dialog = None
                dialog.deleteLater()
                window._alignment_monitor.set_black()

        window._run_exclusive_board_diagnostic(title, run)

    def select_equipment(self) -> None:
        board_id, accepted = QInputDialog.getInt(
            self.window,
            "Select board",
            "Board number:",
            self.board_id,
            1,
            9999,
        )
        if not accepted:
            return
        piece_set_id, accepted = QInputDialog.getInt(
            self.window,
            "Select piece set",
            "Piece-set number:",
            self.piece_set_id,
            1,
            9999,
        )
        if not accepted:
            return
        self.board_id = board_id
        self.piece_set_id = piece_set_id
        for dataset in (self.board_dataset, self.obstruction_dataset):
            dataset.register_board(board_id)
            dataset.register_piece_set(
                piece_set_id,
                STANDARD_EQUIPMENT_INVENTORY,
            )
        self.window._settings.setValue(_BOARD_ID_SETTING, board_id)
        self.window._settings.setValue(_PIECE_SET_ID_SETTING, piece_set_id)
        self.window._settings.sync()

    def configure_capture_interval(self) -> None:
        value, accepted = QInputDialog.getInt(
            self.window,
            "Automatic gameplay capture",
            "Capture every accepted player moves:",
            self.capture_interval,
            1,
            1000,
        )
        if accepted:
            self.capture_interval = value
            self.window._settings.setValue(_CAPTURE_INTERVAL_SETTING, value)
            self.window._settings.sync()

    def set_gameplay_occupation_collection(self, enabled: bool) -> None:
        self.collect_gameplay_occupation = enabled
        self.window._settings.setValue(_COLLECT_GAMEPLAY_OCCUPATION_SETTING, enabled)
        self.window._settings.sync()

    def set_gameplay_obstruction_collection(self, enabled: bool) -> None:
        self.collect_gameplay_obstruction = enabled
        self.last_obstruction = None
        if not enabled and self.offline_trial is not None:
            self.offline_trial.discard_capture()
        self.window._settings.setValue(_COLLECT_GAMEPLAY_OBSTRUCTION_SETTING, enabled)
        self.window._settings.sync()

    def capture_gameplay_position(self, position: Position) -> None:
        self.move_count += 1
        if not self.collect_gameplay_occupation or self.move_count % self.capture_interval:
            return
        frame = self.window._latest_frame
        calibration = self.window._calibration_result
        if frame is None or calibration is None:
            return
        try:
            canonical = _training_image(
                frame,
                calibration.mapping.camera_grid,
                self.window._board_quarter_turns,
            )
            model = self.window._occupancy_detector.model
            prediction = model.predict(canonical)
            trusted: list[bool] = []
            low = model.occupancy_threshold - model.occupancy_uncertainty
            high = model.occupancy_threshold + model.occupancy_uncertainty
            colour_threshold = model.colour_confidence_threshold
            for row in range(8):
                for column in range(8):
                    piece = position.get((row, column))
                    occupancy = float(prediction.occupancy[row, column])
                    white = float(prediction.white[row, column])
                    if piece is None:
                        trusted.append(occupancy <= low)
                    elif piece.isupper():
                        trusted.append(
                            occupancy >= high
                            and white >= colour_threshold
                        )
                    else:
                        trusted.append(
                            occupancy >= high
                            and white <= 1.0 - colour_threshold
                            and white < 0.5
                        )
            capture_id = self.board_dataset.save_board_capture(
                canonical,
                position,
                requested_position=None,
                verification_status=(
                    "partially_verified" if any(trusted) else "unverified"
                ),
                training_mask=trusted,
                capture_type="gameplay",
                frame_timestamp=utc_now(),
                session_id=self.session_id,
                board_id=self.board_id,
                piece_set_id=self.piece_set_id,
                metadata={
                    "move_number": self.move_count,
                    "illumination_level": self.window._board_illumination_percent,
                    "label_provenance": "accepted-gameplay-position",
                },
            )
            self.board_dataset.save_prediction(
                capture_id,
                model.model_digest,
                "board",
                {
                    "occupancy": prediction.occupancy.tolist(),
                    "white": prediction.white.tolist(),
                },
            )
        except (DatasetError, OSError, ValueError) as error:
            self.window._occupancy_status.setText(
                f"Automatic gameplay capture failed: {error}"
            )

    def capture_occupation_error(self) -> None:
        window = self.window
        title = "Capture occupation error"
        frame = window._latest_frame
        calibration = window._calibration_result
        if frame is None or calibration is None:
            missing = "a live camera frame" if frame is None else "a calibrated camera grid"
            QMessageBox.warning(window, title, f"Could not save the capture without {missing}.")
            return
        controller = window._lichess_game_controller
        if controller is not None:
            position, fen = controller.physical_position, controller.physical_fen
        elif window._game_mode == "offline-game":
            position, fen = window._legal_game.position, window._legal_game.fen
        else:
            position, fen = window._board_widget.pieces, None
        timestamp = utc_now()
        try:
            canonical = canonical_board_image(
                frame, calibration.mapping.camera_grid, window._board_quarter_turns,
            )
            self.board_dataset.save_board_capture(
                canonical, position, requested_position=position,
                verification_status="unverified", training_mask=(True,) * 64,
                capture_type="diagnostic", frame_timestamp=timestamp,
                session_id=self.session_id, board_id=self.board_id, piece_set_id=self.piece_set_id,
                metadata={
                    "label_provenance": _MANUAL_OCCUPATION_SOURCE,
                    "accepted_game_fen": fen,
                    "displayed_occupancy": [
                        row * 8 + col for row, col in sorted(window._board_widget.occupied_squares)
                    ],
                    "projector_mode": window._projector_window.output_mode,
                    "illumination_level": window._board_illumination_percent,
                    "review_pending_acceptance": True,
                },
            )
        except (DatasetError, OSError, ValueError, cv2.error) as error:
            QMessageBox.warning(window, title, f"Could not save the capture: {error}")
            return
        window.statusBar().showMessage("Occupation error saved for review.", 5000)

    def capture_obstruction(self, obstructed: bool) -> None:
        if not self.collect_gameplay_obstruction or obstructed == self.last_obstruction:
            return
        frame = self.window._latest_frame
        calibration = self.window._calibration_result
        if frame is None or calibration is None:
            return
        try:
            canonical = _training_image(
                frame,
                calibration.mapping.camera_grid,
                self.window._board_quarter_turns,
            )
            self.obstruction_dataset.save_obstruction_capture(
                canonical,
                "obstructed" if obstructed else "clear",
                verification_status="unverified",
                capture_type="gameplay",
                frame_timestamp=utc_now(),
                session_id=self.session_id,
                board_id=self.board_id,
                piece_set_id=self.piece_set_id,
                metadata={"label_provenance": "runtime-proposal"},
            )
            self.last_obstruction = obstructed
        except (DatasetError, OSError, ValueError) as error:
            self.window._projector_status.setText(
                f"Obstruction capture failed: {error}"
            )

    def close(self) -> None:
        if self._trial_writer is not None:
            self._trial_writer.shutdown(wait=True)
            self._finish_trial_write()
            self._trial_writer = None
        if self._diagnostic_dialog is not None:
            self._diagnostic_dialog.reject()
        if self._training_dialog is not None:
            try:
                self._training_dialog.shutdown()
            except OSError as error:
                QMessageBox.warning(self.window, self._training_dialog.windowTitle(), str(error))


def install_vision_tools(
    window: "CameraWindow",
    diagnostics_menu: QMenu | None = None,
) -> WholeBoardVisionTools:
    tools = WholeBoardVisionTools(window)
    menu = window.menuBar().addMenu("&Tools")
    menu.addAction("Collect generated positions...").triggered.connect(
        window._run_generated_position_collection
    )
    menu.addAction("Occupation Image Explorer...").triggered.connect(
        lambda: tools.show_explorer()
    )
    capture_error = menu.addAction("Capture occupation error")
    capture_error.setShortcut(QKeySequence("Ctrl+Shift+O"))
    capture_error.triggered.connect(tools.capture_occupation_error)
    menu.addAction("Train occupation AI").triggered.connect(tools.train_occupation)
    menu.addAction("Test occupation AI").triggered.connect(tools.test_occupation)
    menu.addSeparator()
    menu.addAction("Collect obstruction images...").triggered.connect(
        tools.collect_obstruction_images
    )
    menu.addAction("Obstruction Image Explorer...").triggered.connect(
        tools.show_obstruction_explorer
    )
    menu.addAction("Train obstruction AI").triggered.connect(tools.train_obstruction)
    menu.addAction("Test obstruction AI").triggered.connect(tools.test_obstruction)
    trial = menu.addAction("Offline obstruction trial")
    trial.setCheckable(True)
    trial.toggled.connect(tools.toggle_offline_trial)
    menu.addSeparator()
    menu.addAction("Select board and piece set...").triggered.connect(
        tools.select_equipment
    )
    occupation_collection = menu.addAction("Collect gameplay occupation images")
    occupation_collection.setCheckable(True)
    occupation_collection.setChecked(tools.collect_gameplay_occupation)
    occupation_collection.toggled.connect(tools.set_gameplay_occupation_collection)
    obstruction_collection = menu.addAction("Collect gameplay obstruction images")
    obstruction_collection.setCheckable(True)
    obstruction_collection.setChecked(tools.collect_gameplay_obstruction)
    obstruction_collection.toggled.connect(tools.set_gameplay_obstruction_collection)
    menu.addAction("Automatic capture interval...").triggered.connect(
        tools.configure_capture_interval
    )
    if diagnostics_menu is not None:
        diagnostics_menu.addAction("Occupation Image Explorer...").triggered.connect(
            lambda: tools.show_explorer()
        )
    return tools


def vision_discontinuity(window: "CameraWindow", _reason: str) -> None:
    tools = getattr(window, "_vision_tools", None)
    if tools is not None:
        tools.session_id = uuid4().hex
        tools.move_count = 0
        tools.last_obstruction = None
        trial = getattr(tools, "offline_trial", None)
        if trial is not None:
            trial.reset()


def vision_submission(
    _window: "CameraWindow",
    _previous: Position,
    _position: Position,
) -> None:
    pass


def vision_move_accepted(
    window: "CameraWindow",
    _previous: Position,
    position: Position,
    *,
    submission: bool = False,
    finished: bool = False,
) -> None:
    del submission, finished
    tools = getattr(window, "_vision_tools", None)
    if tools is not None:
        tools.capture_gameplay_position(position)


def vision_move_rejected(_window: "CameraWindow") -> None:
    pass


def vision_obstruction_observation(
    window: "CameraWindow",
    crossing: bool,
) -> None:
    tools = getattr(window, "_vision_tools", None)
    if tools is not None:
        tools.capture_obstruction(crossing)


def close_vision_tools(window: "CameraWindow") -> None:
    tools = getattr(window, "_vision_tools", None)
    if tools is not None:
        tools.close()
