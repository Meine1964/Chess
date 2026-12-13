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
from typing import TYPE_CHECKING, Any, Callable, Literal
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
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .board_detector import FloatArray, ImageArray
from .board_evaluation import CANDIDATES, load_results, occupancy_mistakes_per_100, row_statuses
from .board_recognition import BoardPredictor, BoardRecognitionModel
from .chess_position import PieceCode, Position, Square, square_name, standard_position
from .chessboard_widget import ChessboardWidget, square_at_position
from .guidance_activity import BoardEdgeActivityDetector
from .live_gameplay_telemetry import LiveGameplayTiming, query_live_gameplay
from .model_installation import activate_gameplay_model
from .obstruction_ai import DEFAULT_MODEL_PATH as OBSTRUCTION_MODEL_PATH
from .obstruction_ai import ObstructionAiModel, ObstructionResult
from .obstruction_comparison import (
    ComparisonClip,
    ObstructionComparison,
    ReviewLabel,
    describe_comparison,
    score_comparison,
)
from .obstruction_evaluation import (
    OBSTRUCTION_CANDIDATES,
    load_obstruction_workspace,
)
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
_BOARD_EVALUATION_WORKSPACE_SETTING = "vision/board_evaluation_workspace"
_OBSTRUCTION_EVALUATION_WORKSPACE_SETTING = "vision/obstruction_evaluation_workspace"
_BOARD_EVALUATION_MODELS = {
    "current-512": "Current CNN (512 x 512)",
    "residual": "Higher-resolution residual CNN",
    "multiscale": "Multi-scale CNN",
    "mobilenet-v3-small": "MobileNetV3-Small",
    "current-384": "Current CNN (384 x 384)",
}


def evaluated_obstruction_model_options(settings: QSettings) -> dict[str, tuple[str, str]]:
    selected = str(settings.value(_OBSTRUCTION_EVALUATION_WORKSPACE_SETTING, ""))
    if not selected:
        return {}
    workspace = Path(selected)
    if not workspace.is_dir():
        raise ValueError("The Obstruction AI evaluation workspace is unavailable.")
    _, rows = load_obstruction_workspace(workspace)
    options = {}
    for candidate, (report, row) in rows.items():
        artifact = report.with_name(f"{candidate}.onnx")
        if artifact.is_file() and artifact.with_suffix(".json").is_file():
            label, jitter = OBSTRUCTION_CANDIDATES[candidate]
            options[str(artifact.resolve())] = (f"{label} - {jitter} jitter", row["model_digest"])
    return options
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


class _ObstructionReviewDialog(QDialog):
    def __init__(self, clip: ComparisonClip, parent: QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle("Review obstruction comparison")
        self.resize(800, 700)
        self._clip = clip
        self._labels = clip.load_review()
        self._saved_labels = self._labels.copy()
        self._range_start: int | None = None
        self._photo = _CapturePhoto()
        self._status = QLabel()
        self._position = QSpinBox()
        self._position.setRange(1, len(clip.frames))
        self._position.valueChanged.connect(self._display_frame)

        navigation = QHBoxLayout()
        for text, step in (("Previous", -1), ("Next", 1)):
            button = QPushButton(text)
            button.clicked.connect(lambda checked=False, delta=step: self._step(delta))
            navigation.addWidget(button)
        navigation.addWidget(QLabel("Frame:"))
        navigation.addWidget(self._position)
        navigation.addWidget(QLabel(f"of {len(clip.frames)}"))
        range_button = QPushButton("Mark range start")
        range_button.clicked.connect(self._mark_range_start)
        navigation.addWidget(range_button)
        navigation.addStretch()

        review = QHBoxLayout()
        labels: tuple[ReviewLabel | None, ...] = ("clear", "obstructed", "uncertain", None)
        for label in labels:
            button = QPushButton(label.capitalize() if label else "Unreviewed")
            button.clicked.connect(lambda checked=False, value=label: self._label(value))
            review.addWidget(button)
        review.addStretch()
        for text, action in (
            ("Save review", self._save), ("Show score", self._show_score), ("Close", self.reject),
        ):
            button = QPushButton(text)
            button.clicked.connect(action)
            review.addWidget(button)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            "Label only what is visible. To label a range, mark its start, go to its end, then choose a label."
        ))
        layout.addWidget(self._photo, 1)
        layout.addWidget(self._status)
        layout.addLayout(navigation)
        layout.addLayout(review)
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)
        self._display_frame()

    def _step(self, delta: int) -> None:
        self._position.setValue(self._position.value() + delta)

    def _display_frame(self) -> None:
        frame = self._clip.frames[self._position.value() - 1]
        photo = QPixmap(str(self._clip.directory / frame.image))
        self._photo.set_photo(photo)
        if photo.isNull():
            QMessageBox.warning(self, self.windowTitle(), f"Could not read comparison image {frame.image}.")
        self._show_frame_status()

    def _show_frame_status(self) -> None:
        index = self._position.value() - 1
        label = self._labels[index] or "unreviewed"
        offset = self._clip.frames[index].offset_ms / 1000
        range_status = "" if self._range_start is None else f" · Range starts at frame {self._range_start + 1}"
        self._status.setText(f"{offset:.3f} s · {label.capitalize()}{range_status}")

    def _mark_range_start(self) -> None:
        self._range_start = self._position.value() - 1
        self._show_frame_status()

    def _label(self, label: ReviewLabel | None) -> None:
        index = self._position.value() - 1
        start = index if self._range_start is None else self._range_start
        for position in range(min(start, index), max(start, index) + 1):
            self._labels[position] = label
        self._range_start = None
        self._show_frame_status()

    def _save(self) -> None:
        try:
            self._clip.save_review(self._labels)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, self.windowTitle(), f"Could not save review: {error}")
            return
        self._saved_labels = self._labels.copy()
        self._status.setText(f"{self._status.text()} · Review saved")

    def _show_score(self) -> None:
        message = QMessageBox(self)
        message.setWindowTitle("Obstruction comparison score")
        message.setTextFormat(Qt.TextFormat.PlainText)
        message.setText(describe_comparison(self._clip, score_comparison(self._clip, self._labels)))
        message.exec()

    def reject(self) -> None:
        if self._labels != self._saved_labels and QMessageBox.question(
            self, self.windowTitle(), "Discard unsaved review changes?",
            QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        ) != QMessageBox.StandardButton.Discard:
            return
        super().reject()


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


class _ExperimentProcess(QDialog):
    def __init__(
        self, parent: QWidget, title: str, args: list[str], report: Path,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(640, 400)
        self._args = args
        self._report = report
        self._cancelled = False
        self._status = QLabel("Running the experiment. Board detection is paused.")
        self._status.setWordWrap(True)
        self._log = QPlainTextEdit()
        self._log.setReadOnly(True)
        self._log.setMaximumBlockCount(500)
        self._button = QPushButton("Cancel experiment")
        self._button.clicked.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(self._status)
        layout.addWidget(self._log)
        layout.addWidget(self._button)
        self._process = QProcess(self)
        self._process.setWorkingDirectory(str(_PROJECT_ROOT))
        self._process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self._process.readyReadStandardOutput.connect(self._append_output)
        self._process.finished.connect(self._finished)
        self._process.errorOccurred.connect(self._process_error)

    def run(self) -> None:
        self._process.start(sys.executable, ["-u", *self._args])
        try:
            self.exec()
        finally:
            if self._process.state() != QProcess.ProcessState.NotRunning:
                self._process.kill()
                if not self._process.waitForFinished():
                    raise OSError(f"Could not stop experiment: {self._process.errorString()}")

    def reject(self) -> None:
        if self._process.state() == QProcess.ProcessState.NotRunning:
            super().reject()
        elif not self._cancelled:
            self._cancelled = True
            self._status.setText("Cancelling experiment...")
            self._button.setEnabled(False)
            self._process.kill()

    def _append_output(self) -> None:
        output = bytes(self._process.readAllStandardOutput().data()).decode("utf-8", "replace")
        self._log.moveCursor(QTextCursor.MoveOperation.End)
        self._log.insertPlainText(output)
        self._log.ensureCursorVisible()

    def _finished(self, code: int, exit_status: QProcess.ExitStatus) -> None:
        self._append_output()
        report = self._report
        if self._cancelled:
            self._finish("Experiment cancelled. No gameplay model was changed.")
        elif code != 0 or exit_status != QProcess.ExitStatus.NormalExit:
            self._finish(f"Experiment failed (exit code {code}); see output below.")
        elif not report.is_file():
            self._finish("Experiment exited without a report; see output below.")
        else:
            self._finish(f"Experiment complete. Report: {report}")

    def _process_error(self, error: QProcess.ProcessError) -> None:
        if error == QProcess.ProcessError.FailedToStart:
            self._finish(f"Could not start experiment: {self._process.errorString()}")

    def _finish(self, message: str) -> None:
        self._status.setText(message)
        self._button.setText("Close")
        self._button.setEnabled(True)


class _BoardAugmentationExperiment(_ExperimentProcess):
    def __init__(self, parent: QWidget, workspace: Path) -> None:
        super().__init__(
            parent, "Board augmentation experiment",
            ["-m", "scripts.experiment_board_augmentation", "--workspace", str(workspace)],
            workspace / "report.json",
        )


def _pilot_board_evaluation(
    workspace: Path, *, filename: str = "pilot-report.json",
) -> dict[str, tuple[str, ...]]:
    report = workspace / filename
    if not report.is_file():
        return {}
    saved = json.loads(report.read_text(encoding="utf-8"))
    rows = {}
    for name, key in (("current-512-none", "A-control"), ("current-512-mild", "B-jitter")):
        try:
            result = saved["results"][key]
            metrics = {}
            for condition in ("clean", "stress"):
                group = result[condition]["overall"]
                occupied = group.get("colour_eligible")
                squares = group.get("trusted_squares")
                metrics[condition] = {
                    **group, "boards": group["full_boards"], "squares": squares,
                    "occupied_squares": occupied,
                    "empty_squares": squares - occupied if squares is not None and occupied is not None else None,
                    "colour_correct": group.get("colour_correct_full_coverage"),
                    "colour_scored": occupied,
                }
            rows[name] = _board_accuracy_cells({"": metrics})
        except (TypeError, KeyError) as error:
            raise ValueError("Pilot report does not contain both measured control arms.") from error
    return rows


def _board_evaluation_workspaces(settings: QSettings) -> tuple[Path | None, Path | None]:
    selected = str(settings.value(_BOARD_EVALUATION_WORKSPACE_SETTING, ""))
    if not selected:
        return None, None
    workspace = Path(selected).resolve()
    if (workspace / "report.json").is_file() and (workspace / "dataset").is_dir():
        return workspace.with_name(f"{workspace.name}-phase2"), workspace
    return workspace, None


def evaluated_board_model_options(settings: QSettings) -> dict[str, tuple[str, str]]:
    workspace, _ = _board_evaluation_workspaces(settings)
    if workspace is None:
        return {}
    saved = load_results(workspace)
    options = {}
    for candidate, state in row_statuses(workspace, saved).items():
        if state != "current":
            continue
        result = saved["rows"][candidate]
        design, arm = candidate.rsplit("-", 1)
        label = f"{_BOARD_EVALUATION_MODELS[design]} - {arm} jitter (seed {result['seed']})"
        options[str(workspace / "artifacts" / f"{candidate}.onnx")] = (
            label, result["artifact_digest"],
        )
    return options


def _count_cell(metrics: dict[str, Any], numerator: str, denominator: str) -> str:
    return f"{metrics[numerator]}/{metrics[denominator]}" if metrics.get(denominator) else "--"


def _board_accuracy_cells(groups: dict[str, Any]) -> tuple[str, ...]:
    cells: list[list[str]] = [[] for _ in range(6)]
    for label, accuracy in groups.items():
        prefix = f"{label}\n" if label else ""
        for index, condition in enumerate(("clean", "stress")):
            metrics = accuracy.get(condition)
            if metrics is None:
                continue
            exact = _count_cell(metrics, "exact_boards", "boards")
            cells[2 + index].append(f"{prefix}{exact}")
            errors = [metrics.get(key) for key in ("false_empty", "false_occupied", "uncertain")]
            if all(isinstance(value, int) for value in errors):
                missed, false, uncertain = errors
                squares = metrics.get("squares") or 0
                rate = occupancy_mistakes_per_100(missed, false, uncertain, squares)
                if rate is not None:
                    cells[index].append(f"{prefix}{rate:.1f} ({sum(errors)}/{squares})")
                breakdown = []
                for name, count, denominator in (
                    ("missed", missed, metrics.get("occupied_squares")),
                    ("false", false, metrics.get("empty_squares")),
                    ("uncertain", uncertain, squares),
                ):
                    percentage = f" ({100 * count / denominator:.1f}%)" if denominator else ""
                    breakdown.append(f"{name} {count}{percentage}")
                cells[4].append(f"{prefix}{condition.capitalize()}:\n" + "\n".join(breakdown))
            if condition == "clean":
                cells[5].append(f"{prefix}{_count_cell(metrics, 'colour_correct', 'colour_scored')}")
    return tuple("\n".join(parts) or "--" for parts in cells)


def _controlled_board_evaluation(result: dict[str, Any]) -> tuple[tuple[str, ...], str, str]:
    accuracy = _board_accuracy_cells({
        label: result["accuracy"].get(split, {})
        for split, label in (("dev", "Development set"), ("blind", "Blind holdout"))
    })
    timing = result["timing"]
    latency = f"{timing['median_ms']:.1f} / {timing['p95_ms']:.1f} ms"
    return accuracy, latency, timing["scope"]


def _live_board_evaluation(digest: str) -> tuple[str, str]:
    try:
        summary = query_live_gameplay(digest)
    except (DatasetError, OSError) as error:
        return f"Unavailable: {error}", "--"

    def timing(value: LiveGameplayTiming) -> str:
        if value.median_seconds is None or value.p95_seconds is None:
            return "--"
        return f"{value.median_seconds * 1000:.1f} / {value.p95_seconds * 1000:.1f} ms ({value.accepted_moves})"

    ai, skipped = timing(summary.ai), timing(summary.skipped)
    reviewed = (
        f"{summary.missed_moves} / {summary.wrong_acceptances} ({summary.reviewed_moves})"
        if summary.reviewed_moves is not None else "--"
    )
    return (f"AI {ai}; skipped {skipped}" if ai != "--" or skipped != "--" else "--"), reviewed


def _board_evaluation_rows(
    workspace: Path | None, *, pilot_workspace: Path | None = None,
) -> list[tuple[str, str, str, str, bool, str | None, tuple[str, ...]]]:
    pilot = _pilot_board_evaluation(workspace) if workspace else {}
    if not pilot and pilot_workspace is not None:
        pilot = _pilot_board_evaluation(pilot_workspace, filename="report.json")
    saved = load_results(workspace) if workspace else None
    measured = saved["rows"] if saved is not None else {}
    states = row_statuses(workspace, saved) if workspace else {}
    rows = []
    for name in CANDIDATES:
        state = states.get(name, "unavailable").capitalize()
        design, arm = name.rsplit("-", 1)
        label = _BOARD_EVALUATION_MODELS[design]
        result = measured.get(name)
        pilot_values = pilot.get(name)
        accuracy = ("--",) * 6
        latency = "--"
        timing_scope = None
        live = ("--", "--")
        installed = False
        if workspace is not None:
            artifact = workspace / "artifacts" / f"{name}.onnx"
            installed = artifact.is_file() and artifact.with_suffix(".json").is_file()
        if result is not None:
            digest = result["artifact_digest"]
            label = f"{label} (seed {result['seed']})"
            accuracy, latency, timing_scope = _controlled_board_evaluation(result)
            live = _live_board_evaluation(digest)
        if pilot_values is not None:
            accuracy = tuple(
                pilot_value if value == "--" else value
                for value, pilot_value in zip(accuracy, pilot_values, strict=True)
            )
        values = (*accuracy[:2], latency, *accuracy[2:], *live)
        rows.append((name, label, arm.capitalize(), state, installed, timing_scope, values))
    return rows


class _BoardEvaluationDialog(QDialog):
    _TIMING_COLUMN = 5
    _TIMING_DEFINITION = "Time per board (ms). 95% of runs took no longer than p95."

    def __init__(self, tools: WholeBoardVisionTools) -> None:
        super().__init__(tools.window)
        self._tools = tools
        self._settings = tools.window._settings
        self.setWindowTitle("Board Recognition evaluation")
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint)
        self.resize(1200, 450)
        self.setWindowState(self.windowState() | Qt.WindowState.WindowMaximized)
        self._status = QLabel()
        self._status.setWordWrap(True)
        choose = QPushButton("Choose experiment workspace...")
        choose.clicked.connect(self._choose_workspace)
        self._evaluate_all = QPushButton("Evaluate all")
        self._evaluate_all.clicked.connect(lambda: self._evaluate())
        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        controls = QHBoxLayout()
        controls.addWidget(choose)
        controls.addWidget(self._evaluate_all)
        controls.addStretch()
        controls.addWidget(close)
        self._table = QTableWidget()
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._table.setWordWrap(True)
        self._table.setTextElideMode(Qt.TextElideMode.ElideNone)
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._table.verticalHeader().hide()
        columns = (
            ("Model", "Architecture and training seed."),
            ("Training\njitter", "Small shifts and rotations added during training."),
            ("Status", "Preparation or result status."),
            ("Clean mistakes\n/ 100", "Wrong or uncertain occupancy per 100 reviewed squares."),
            ("Misaligned\nmistakes / 100", "Same rate with simulated misalignment."),
            ("Board time\nmedian / p95", self._TIMING_DEFINITION),
            ("Clean exact", "Clean boards with all 64 squares correct."),
            ("Misaligned\nexact", "Misaligned boards with all 64 squares correct."),
            ("Occupancy\nbreakdown", "Missed % of occupied, false % of empty, uncertain % of all reviewed squares."),
            ("Colour\naccuracy", "Correct colours out of scored occupied squares at common coverage."),
            ("Live time\nmedian / p95", "From first eligible frame to local move acceptance; AI and skipped AI shown separately."),
            ("Live moves\nmissed / wrong", "Misses and wrong acceptances out of independently reviewed moves."),
            ("Action", "Prepare and test, or test again."),
        )
        self._table.setColumnCount(len(columns))
        self._table.setRowCount(1)
        for index, (title, explanation) in enumerate(columns):
            self._table.setHorizontalHeaderItem(index, QTableWidgetItem(title))
            self._table.setItem(0, index, QTableWidgetItem(explanation))
        self._resize_rows_timer = QTimer(self)
        self._resize_rows_timer.setSingleShot(True)
        self._resize_rows_timer.timeout.connect(self._table.resizeRowsToContents)
        self._table.horizontalHeader().sectionResized.connect(
            lambda *_: self._resize_rows_timer.start(0)
        )
        layout = QVBoxLayout(self)
        layout.addWidget(self._status)
        key = QLabel(
            "Development set: images used to compare models before final confirmation. "
            "Blind holdout: separate images kept out of training and model selection.\n"
            "Rectification excluded: timing starts with already-straightened board images "
            "and cannot rank full-board speed. A dash means no measurement is available."
        )
        key.setWordWrap(True)
        layout.addWidget(key)
        layout.addWidget(self._table)
        layout.addLayout(controls)
        self._refresh()

    def _workspace(self) -> Path | None:
        value = str(self._settings.value(_BOARD_EVALUATION_WORKSPACE_SETTING, ""))
        return Path(value) if value else None

    def _refresh(self) -> None:
        workspace, pilot = _board_evaluation_workspaces(self._settings)
        status = str(workspace) if workspace else "Choose the pilot or a Phase 2 workspace."
        if pilot is not None:
            status += f"\nReusing the pilot in {pilot}"
        can_prepare = pilot is not None or (
            workspace is not None and (workspace / "phase2-manifest.json").is_file()
        )
        self._table.setRowCount(1)
        available = False
        try:
            if can_prepare and pilot is None and workspace is not None:
                training_report = workspace / "phase2-training-report.json"
                if training_report.is_file():
                    training = json.loads(training_report.read_text(encoding="utf-8"))
                    can_prepare = training["config"]["seed"] == 17
            rows = _board_evaluation_rows(workspace, pilot_workspace=pilot)
        except (OSError, ValueError, KeyError, TypeError) as error:
            status += f"\nCould not read evaluation results: {error}"
            rows = _board_evaluation_rows(None)
            can_prepare = False
        timing_scopes = {scope for _, _, _, _, _, scope, _ in rows if scope is not None}
        partial_only = timing_scopes == {"partial"}
        timing_definition = self._TIMING_DEFINITION
        if partial_only:
            timing_definition += "\nRectification excluded for all timings."
        self._table.setItem(0, self._TIMING_COLUMN, QTableWidgetItem(timing_definition))
        for candidate, label, arm, state, installed, timing_scope, values in rows:
            index = self._table.rowCount()
            self._table.insertRow(index)
            if state == "Unavailable" and not installed and can_prepare:
                state = "Ready to export" if candidate.startswith("current-512-") else "Ready to train"
            for column, value in enumerate((label, arm, state, *values)):
                if column == self._TIMING_COLUMN and timing_scope == "partial" and not partial_only:
                    value += "\nRectification excluded"
                self._table.setItem(index, column, QTableWidgetItem(value))
            button = QPushButton("Evaluate")
            button.setEnabled(installed or can_prepare)
            button.clicked.connect(lambda _checked=False, name=candidate: self._evaluate(name))
            self._table.setCellWidget(index, self._table.columnCount() - 1, button)
            available |= installed
        self._table.resizeRowsToContents()
        self._status.setText(status)
        self._evaluate_all.setEnabled(available)

    def _choose_workspace(self) -> None:
        workspace = self._workspace()
        selected = QFileDialog.getExistingDirectory(
            self, "Choose the Board Recognition experiment workspace",
            str(workspace or Path.home()),
        )
        if not selected:
            return
        directory = Path(selected).resolve()
        if directory.is_relative_to(_PROJECT_ROOT):
            QMessageBox.warning(self, self.windowTitle(), "Choose a workspace outside the checkout.")
            return
        self._settings.setValue(_BOARD_EVALUATION_WORKSPACE_SETTING, str(directory))
        self._refresh()

    def _evaluate(self, candidate: str | None = None) -> None:
        workspace, pilot = _board_evaluation_workspaces(self._settings)
        if workspace is None or not self._tools.board_experiment_ready(
            self.windowTitle(), automatic_setup=True,
        ):
            return
        if candidate is None:
            args = ["-m", "src.chess_camera.board_evaluation", "--workspace", str(workspace)]
        else:
            args = [
                "-m", "scripts.evaluate_board_candidate", "--workspace", str(workspace),
                "--candidate", candidate,
            ]
            if pilot is not None:
                args.extend(("--pilot-workspace", str(pilot)))
        self._tools._run_board_experiment(
            _ExperimentProcess(self, self.windowTitle(), args, workspace / "results.json"),
            automatic_setup=True,
        )
        self._refresh()


@dataclass(frozen=True)
class _ReachFrame:
    image: ImageArray
    timestamp: str


class _ObstructionEvaluationDialog(QDialog):
    def __init__(self, tools: WholeBoardVisionTools) -> None:
        super().__init__(tools.window)
        self._tools = tools
        self._settings = tools.window._settings
        self._workspace: Path | None = None
        self._reference: tuple[Path, dict[str, Any]] | None = None
        self.setWindowTitle("Obstruction AI evaluation")
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint)
        self.setWindowState(self.windowState() | Qt.WindowState.WindowMaximized)
        self.resize(1100, 480)
        self._status = QLabel()
        self._status.setWordWrap(True)
        self._table = QTableWidget()
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._table.setWordWrap(True)
        self._table.setTextElideMode(Qt.TextElideMode.ElideNone)
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._table.verticalHeader().hide()
        columns = (
            ("Model", "Architecture and its evaluation status."),
            ("Training jitter", "Small shifts and rotations added during training."),
            ("False clears", "Called clear / labeled obstructed. Lower is better."),
            ("False blocks", "Called obstructed or unknown / labeled clear. Lower is better."),
            ("Unknown", "Uncertain results, on clear / obstructed images."),
            ("Median / p95 (ms)", "Resize, normalization and inference. Camera rectification excluded."),
            ("Action", "Train and score this row."),
            ("Live test", "Run this evaluated model against the camera without installing it."),
        )
        self._table.setColumnCount(len(columns))
        self._table.setRowCount(len(OBSTRUCTION_CANDIDATES) + 1)
        for index, (title, definition) in enumerate(columns):
            self._table.setHorizontalHeaderItem(index, QTableWidgetItem(title))
            self._table.setItem(0, index, QTableWidgetItem(definition))
        self._resize_rows_timer = QTimer(self)
        self._resize_rows_timer.setSingleShot(True)
        self._resize_rows_timer.timeout.connect(self._table.resizeRowsToContents)
        self._table.horizontalHeader().sectionResized.connect(lambda *_: self._resize_rows_timer.start(0))
        choose = QPushButton("Choose experiment workspace...")
        choose.clicked.connect(self._choose_workspace)
        self._evaluate_all = QPushButton("Evaluate all")
        self._evaluate_all.clicked.connect(lambda: self._evaluate())
        latest = QPushButton("Live test latest training candidate")
        latest.clicked.connect(lambda: self._tools.test_obstruction())
        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        controls = QHBoxLayout()
        controls.addWidget(choose)
        controls.addWidget(self._evaluate_all)
        controls.addWidget(latest)
        controls.addStretch()
        controls.addWidget(close)
        layout = QVBoxLayout(self)
        layout.addWidget(self._status)
        layout.addWidget(self._table)
        layout.addLayout(controls)
        stored = str(self._settings.value(_OBSTRUCTION_EVALUATION_WORKSPACE_SETTING, ""))
        if stored:
            self._workspace = Path(stored)
        self._refresh()

    def _choose_workspace(self) -> None:
        selected = QFileDialog.getExistingDirectory(
            self, "Choose an empty folder or an existing obstruction workspace",
            str(self._workspace or Path.home()),
        )
        if not selected:
            return
        try:
            directory = Path(selected).resolve()
            if directory.is_relative_to(_PROJECT_ROOT):
                raise ValueError("Choose a workspace outside the checkout.")
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, self.windowTitle(), str(error))
            return
        self._workspace = directory
        self._settings.setValue(_OBSTRUCTION_EVALUATION_WORKSPACE_SETTING, str(directory))
        self._refresh()

    def _refresh(self) -> None:
        workspace = self._workspace
        self._reference = None
        rows: dict[str, tuple[Path, dict[str, Any]]] = {}
        available = False
        status = "Choose an empty folder or a completed obstruction experiment workspace."
        if workspace is not None:
            try:
                if not workspace.is_dir() or workspace.resolve().is_relative_to(_PROJECT_ROOT):
                    raise ValueError("Choose an existing folder outside the checkout.")
                self._reference, rows = load_obstruction_workspace(workspace)
                available = True
                status = str(workspace)
                if self._reference is not None:
                    settings = self._reference[1]
                    status += (
                        f"\nSeed {settings['seed']}; {settings['epochs']} epochs; batch {settings['batch_size']}; "
                        f"{settings['device']}. Held-out labeled images, not a blind deployment test."
                    )
                if len({path for path, _ in rows.values()}) > 1:
                    status += "\nTimings from separate runs are not directly comparable. Use Evaluate all for shared timing."
            except (OSError, ValueError) as error:
                self._reference = None
                rows.clear()
                status = f"Cannot open obstruction workspace: {error}"
        self._status.setText(status)
        self._evaluate_all.setEnabled(available)
        for index, (candidate, (label, jitter)) in enumerate(OBSTRUCTION_CANDIDATES.items(), start=1):
            result = rows.get(candidate)
            if result is None:
                values = (f"{label}\nNot evaluated", jitter.capitalize(), "-", "-", "-", "-")
            else:
                _, row = result
                values = (
                    label, jitter.capitalize(), f"{row['false_clears']} / {row['obstructed_images']}",
                    f"{row['false_blocks']} / {row['clear_images']}",
                    f"{row['unknown_clear']} / {row['unknown_obstructed']}",
                    f"{row['median_ms']:.2f} / {row['p95_ms']:.2f}",
                )
            for column, value in enumerate(values):
                self._table.setItem(index, column, QTableWidgetItem(value))
            button = QPushButton("Evaluate")
            button.setEnabled(available)
            button.clicked.connect(lambda checked=False, name=candidate: self._evaluate(name))
            self._table.setCellWidget(index, len(values), button)
            live_test = QPushButton("Live test")
            live_test.setEnabled(result is not None)
            if result is not None:
                report_path, row = result
                artifact = report_path.with_name(f"{candidate}.onnx")
                live_test.clicked.connect(
                    lambda checked=False, path=artifact, digest=row["model_digest"]:
                    self._tools.test_obstruction(path, expected_digest=digest)
                )
            self._table.setCellWidget(index, len(values) + 1, live_test)
        self._table.resizeRowsToContents()

    def _evaluate(self, candidate: str | None = None) -> None:
        workspace = self._workspace
        if workspace is None or not self._tools.board_experiment_ready(self.windowTitle(), automatic_setup=True):
            return
        directory = workspace / f"run-{time_ns()}-{uuid4().hex[:8]}"
        args = ["-m", "scripts.experiment_obstruction_architectures", "--workspace", str(directory)]
        if candidate is not None:
            args.extend(("--candidate", candidate))
        if self._reference is not None:
            path, report = self._reference
            args.extend(("--reference-report", str(path)))
            for key, option in (
                ("seed", "--seed"), ("epochs", "--epochs"), ("batch_size", "--batch-size"), ("device", "--device"),
            ):
                args.extend((option, str(report[key])))
        job = _ExperimentProcess(self._tools.window, self.windowTitle(), args, directory / "report.json")
        self._tools._run_board_experiment(job, automatic_setup=True)
        self._refresh()


class _GameplayObstruction:
    def __init__(self) -> None:
        self.detector = BoardEdgeActivityDetector(
            quiet_observations=3, ignore_compact_stationary_changes=True,
        )
        self.reset()

    def reset(self) -> None:
        self.detector.reset()
        self._previous_frame: ImageArray | None = None
        self._blocking = True
        self.discard_capture()

    def discard_capture(self) -> None:
        self._entry: _ReachFrame | None = None
        self._peak: _ReachFrame | None = None
        self._peak_score = 0

    def replace_baseline(self, frame: ImageArray, grid: FloatArray) -> None:
        self.detector.replace_baseline(frame, grid)
        self._previous_frame = frame
        self._blocking = False
        self.discard_capture()

    def observe(
        self, frame: ImageArray, grid: FloatArray, *, collect_images: bool,
    ) -> tuple[bool, tuple[tuple[str, _ReachFrame], ...]]:
        if frame is self._previous_frame:
            return self._blocking, ()
        active = self.detector.observe(frame, grid)
        self._previous_frame = frame
        self._blocking = active or not self.detector.armed
        if not collect_images:
            return self._blocking, ()
        if active and (self.detector.crossing_detected or self._entry is not None):
            sample = _ReachFrame(frame, utc_now())
            if self._entry is None:
                self._entry = sample
                self._peak_score = 0
            elif self.detector.largest_component_inside_pixels > self._peak_score:
                self._peak = sample
                self._peak_score = self.detector.largest_component_inside_pixels
        if self._blocking or self._entry is None:
            return self._blocking, ()
        samples = [("entry", self._entry)]
        if self._peak is not None:
            samples.append(("handling", self._peak))
        samples.append(("quiet", _ReachFrame(frame, utc_now())))
        self._entry = self._peak = None
        return False, tuple(samples)


def _save_reach_frames(
    dataset: WholeBoardDataset,
    samples: tuple[tuple[str, _ReachFrame], ...],
    grid: FloatArray,
    turns: int,
    session: str,
    board_id: int,
    piece_set_id: int,
    illumination: int,
) -> str | None:
    advisory_error = None
    try:
        model = _load_obstruction_test_model()
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        model = None
        advisory_error = f"Gameplay obstruction advisory unavailable: {error}"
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
        decision = "unavailable"
        if model is not None:
            try:
                decision = model.classify(model.predict(canonical))
            except (ValueError, RuntimeError, cv2.error) as error:
                decision = "error"
                advisory_error = f"Gameplay obstruction advisory failed: {error}"
        dataset.save_obstruction_capture(
            canonical, "unknown", verification_status="unverified", capture_type="gameplay",
            frame_timestamp=sample.timestamp, session_id=session, board_id=board_id,
            piece_set_id=piece_set_id, metadata={
                "label_provenance": "gameplay-board-edge",
                "reach_id": attempt,
                "reach_phase": phase,
                "advisory_decision": decision,
                "illumination_level": illumination,
            },
        )
    return advisory_error


@dataclass
class WholeBoardVisionTools:
    window: "CameraWindow"
    _reach_writer: ThreadPoolExecutor | None = None
    _obstruction_comparison: ObstructionComparison | None = None

    @property
    def obstruction_comparison_active(self) -> bool:
        return self._obstruction_comparison is not None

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
        self.gameplay_obstruction = _GameplayObstruction()
        self._reach_write: Future[str | None] | None = None
        self._reach_write_timer = QTimer(self.window)
        self._reach_write_timer.setInterval(100)
        self._reach_write_timer.timeout.connect(self._finish_reach_write)
        self._comparison_timer = QTimer(self.window)
        self._comparison_timer.setInterval(100)
        self._comparison_timer.timeout.connect(self._finish_obstruction_comparison)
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

    def observe_gameplay_obstruction(self) -> bool:
        window = self.window
        frame = window._latest_frame
        calibration = window._calibration_result
        if frame is None or calibration is None:
            return True
        grid = calibration.mapping.camera_grid
        try:
            blocking, samples = self.gameplay_obstruction.observe(
                frame, grid,
                collect_images=self.collect_gameplay_obstruction,
            )
        except (ValueError, RuntimeError, cv2.error) as error:
            self.gameplay_obstruction.reset()
            window._projector_status.setText(f"Physical recognition paused: {error}")
            return True
        comparison = self._obstruction_comparison
        if comparison is not None and self._obstruction_comparison_available():
            try:
                comparison.observe(frame, grid, window._board_quarter_turns, blocking, monotonic())
            except (OSError, ValueError, RuntimeError, cv2.error) as error:
                self._end_obstruction_comparison(f"Obstruction comparison failed: {error}")
        if samples:
            self._finish_reach_write()
            if self._reach_write is not None:
                self._report_reach_capture("Reach capture skipped: the image writer is busy.")
            else:
                if self._reach_writer is None:
                    self._reach_writer = ThreadPoolExecutor(max_workers=1)
                self._reach_write = self._reach_writer.submit(
                    _save_reach_frames, self.obstruction_dataset, samples, grid.copy(),
                    window._board_quarter_turns, self.session_id, self.board_id,
                    self.piece_set_id, window._board_illumination_percent,
                )
                self._reach_write_timer.start()
        return blocking

    def _obstruction_comparison_available(self) -> bool:
        window = self.window
        return (
            (window._game_mode == "offline-game" or window._lichess_game_controller is not None)
            and not window._board_orientation_needs_detection
            and not window._piece_side_orientation_needs_detection
        )

    def record_obstruction_comparison(self) -> None:
        window = self.window
        title = "Record obstruction comparison"
        if window._obstruction_model_path:
            QMessageBox.information(window, title, "Select Board-edge motion (legacy) in Settings first.")
            return
        if self._obstruction_comparison is not None:
            window.statusBar().showMessage("An obstruction comparison is already recording.", 5000)
            return
        if not self._obstruction_comparison_available() or window._calibration_result is None:
            QMessageBox.information(window, title, "Start calibrated Offline or Lichess play first.")
            return
        folder = QFileDialog.getExistingDirectory(window, "Save obstruction comparison to", str(Path.home()))
        if not folder:
            return
        try:
            destination = Path(folder).resolve()
            if destination.is_relative_to(_PROJECT_ROOT):
                raise ValueError("Choose an output folder outside the checkout.")
            model = _load_obstruction_test_model()
            directory = destination / f"obstruction-comparison-{uuid4().hex[:12]}"
            self._obstruction_comparison = ObstructionComparison(directory, model, monotonic())
        except (OSError, ValueError, cv2.error) as error:
            QMessageBox.warning(window, title, str(error))
            return
        self._comparison_timer.start()
        window.statusBar().showMessage("Recording obstruction comparison for 10 seconds...")

    def review_obstruction_comparison(self) -> None:
        window = self.window
        title = "Review obstruction comparison"
        selected, _ = QFileDialog.getOpenFileName(window, title, str(Path.home()), "Comparison (comparison.json)")
        if not selected:
            return
        try:
            clip = ComparisonClip.load(Path(selected))
            dialog = _ObstructionReviewDialog(clip, window)
        except (OSError, ValueError) as error:
            QMessageBox.warning(window, title, str(error))
            return
        try:
            dialog.exec()
        finally:
            dialog.deleteLater()

    def _finish_obstruction_comparison(self) -> None:
        comparison = self._obstruction_comparison
        if comparison is None:
            return
        try:
            finished = comparison.finish_if_ready(monotonic())
        except (OSError, ValueError, RuntimeError, cv2.error) as error:
            self._end_obstruction_comparison(f"Obstruction comparison failed: {error}")
        else:
            if finished:
                self._end_obstruction_comparison(f"Obstruction comparison saved to {comparison.directory}")

    def _end_obstruction_comparison(self, message: str, *, wait: bool = False) -> None:
        comparison = self._obstruction_comparison
        if comparison is not None:
            comparison.close(wait=wait)
        self._obstruction_comparison = None
        self._comparison_timer.stop()
        self.window.statusBar().showMessage(message, 15000)
        self.window._record_runtime_diagnostic("obstruction-comparison", message)

    def _report_reach_capture(self, message: str) -> None:
        self.window._projector_status.setText(message)
        self.window._record_runtime_diagnostic("obstruction-reach-capture", message)

    def _finish_reach_write(self) -> None:
        pending = self._reach_write
        if pending is None or not pending.done():
            return
        self._reach_write = None
        self._reach_write_timer.stop()
        try:
            advisory_error = pending.result()
        except (DatasetError, OSError, ValueError, cv2.error) as error:
            self._report_reach_capture(f"Reach capture failed: {error}")
        else:
            if advisory_error is not None:
                self.window._record_runtime_diagnostic(
                    "obstruction-advisory-unavailable", advisory_error,
                )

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

    def board_operation_in_progress(self) -> bool:
        window = self.window
        return (
            window._lichess_submission_thread is not None
            or window._lichess_ai_creation_thread is not None
            or window._lichess_game_action_thread is not None
            or window._calibrator.active
            or window._exclusive_board_diagnostic_active
            or window._reset_to_start_requested
            or window._pending_promotion_selection is not None
            or (self._training_dialog is not None and self._training_dialog._running)
        )

    def board_experiment_ready(self, title: str, *, automatic_setup: bool = False) -> bool:
        window = self.window
        busy = self.board_operation_in_progress()
        if automatic_setup:
            if not busy:
                return True
            message = "Finish any pending game, calibration, or training work, then try again."
        elif not busy and (
            window._game_mode == "diagnostic"
            and window._lichess_thread is None
            and window._lichess_worker is None
        ):
            return True
        else:
            message = (
                "Switch to Board setup / diagnostic mode, disconnect from Lichess, "
                "and finish any pending game, calibration, or training work."
            )
        QMessageBox.information(window, title, message)
        return False

    def run_board_augmentation_experiment(self) -> None:
        title = "Board augmentation experiment"
        window = self.window
        if not self.board_experiment_ready(title):
            return
        selected = QFileDialog.getExistingDirectory(
            window, "Choose an experiment output folder outside the checkout", str(Path.home()),
        )
        if not selected:
            return
        directory = Path(selected).resolve()
        if directory.is_relative_to(_PROJECT_ROOT):
            QMessageBox.warning(window, title, "Choose an output folder outside the checkout.")
            return
        if not self.board_experiment_ready(title):
            return
        workspace = directory / f"chess-board-jitter-{uuid4().hex[:12]}"
        self._run_board_experiment(_BoardAugmentationExperiment(window, workspace))

    def show_board_evaluation(self) -> None:
        dialog = _BoardEvaluationDialog(self)
        try:
            dialog.exec()
        finally:
            dialog.deleteLater()

    def show_obstruction_evaluation(self) -> None:
        dialog = _ObstructionEvaluationDialog(self)
        try:
            dialog.exec()
        finally:
            dialog.deleteLater()

    def _run_board_experiment(
        self, dialog: _ExperimentProcess, *, automatic_setup: bool = False,
    ) -> None:
        window = self.window
        try:
            if automatic_setup:
                window._run_exclusive_board_diagnostic(dialog.windowTitle(), dialog.run)
            else:
                window._exclusive_board_diagnostic_active = True
                try:
                    dialog.run()
                finally:
                    window._exclusive_board_diagnostic_active = False
        except OSError as error:
            QMessageBox.warning(window, dialog.windowTitle(), str(error))
        finally:
            dialog.deleteLater()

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

    def test_obstruction(self, artifact: Path | None = None, *, expected_digest: str | None = None) -> None:
        title = "Test obstruction AI"
        window = self.window
        if window._calibration_result is None or window._latest_frame is None:
            QMessageBox.warning(window, title, "A live camera and active calibration are required.")
            return
        try:
            model = _load_obstruction_test_model() if artifact is None else ObstructionAiModel(artifact)
            if expected_digest is not None and model.model_digest != expected_digest:
                raise ValueError("The obstruction model no longer matches the evaluated result.")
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
        if not enabled:
            self.gameplay_obstruction.discard_capture()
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

    def close(self) -> None:
        if self._obstruction_comparison is not None:
            self._end_obstruction_comparison("Obstruction comparison cancelled during shutdown.", wait=True)
        if self._reach_writer is not None:
            self._reach_writer.shutdown(wait=True)
            self._finish_reach_write()
            self._reach_writer = None
        if self._diagnostic_dialog is not None:
            self._diagnostic_dialog.reject()
        if self._training_dialog is not None:
            try:
                self._training_dialog.shutdown()
            except OSError as error:
                QMessageBox.warning(self.window, self._training_dialog.windowTitle(), str(error))


def install_vision_tools(window: "CameraWindow") -> WholeBoardVisionTools:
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
    menu.addAction("Run board augmentation experiment...").triggered.connect(
        tools.run_board_augmentation_experiment
    )
    menu.addAction("Board Recognition evaluation...").triggered.connect(
        tools.show_board_evaluation
    )
    menu.addAction("Test occupation AI").triggered.connect(tools.test_occupation)
    menu.addSeparator()
    menu.addAction("Collect obstruction images...").triggered.connect(
        tools.collect_obstruction_images
    )
    menu.addAction("Obstruction Image Explorer...").triggered.connect(
        tools.show_obstruction_explorer
    )
    menu.addAction("Train obstruction AI").triggered.connect(tools.train_obstruction)
    menu.addAction("Obstruction AI evaluation...").triggered.connect(tools.show_obstruction_evaluation)
    menu.addAction("Record obstruction comparison...").triggered.connect(tools.record_obstruction_comparison)
    menu.addAction("Review obstruction comparison...").triggered.connect(tools.review_obstruction_comparison)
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
    return tools


def vision_discontinuity(window: "CameraWindow", _reason: str) -> None:
    tools = getattr(window, "_vision_tools", None)
    if tools is not None:
        tools.session_id = uuid4().hex
        tools.move_count = 0
        tools.gameplay_obstruction.discard_capture()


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


def close_vision_tools(window: "CameraWindow") -> None:
    tools = getattr(window, "_vision_tools", None)
    if tools is not None:
        tools.close()
