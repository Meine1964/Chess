"""Modeless vision tools and optional, one-way gameplay notifications."""

import hashlib
import json
import re
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from queue import Empty
from threading import Thread
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

import cv2
import numpy as np
from PySide6.QtCore import (
    QObject, QProcess, QSettings, QStandardPaths, QTimer, Qt, Signal,
)
from PySide6.QtGui import (
    QAction, QImage, QKeySequence, QPixmap, QResizeEvent, QShortcut,
)
from PySide6.QtWidgets import (
    QComboBox, QDialog, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout,
    QLabel, QMessageBox,
    QMenu,
    QInputDialog,
    QPlainTextEdit,
    QPushButton, QScrollBar, QSizePolicy, QSpinBox, QVBoxLayout, QWidget,
)

from .board_detector import FloatArray, ImageArray
from .chess_position import (
    Position,
    standard_position,
    starting_occupied_squares,
)
from .chessboard_widget import rotate_square
from .hand_ai import HAND_AI_DIAGNOSTIC_THRESHOLD, HandAiModel
from .model_disagreement import (
    ModelPrediction,
    disagreement_model_signature,
    scan_model_predictions,
)
from .occupancy_ai import OccupancyAiModel
from .piece_colour_ai import PieceColourAiModel
from .projector_calibration import CalibrationError, detect_board_orientation
from .vision_collection import (
    COLLECTION_ERRORS, AiOccupancyCapture, Capture, HandCapture,
    InterestingSquare, InterestingSquareCapture, PieceColourAiCapture,
    VisionCollector, ai_occupancy_correction_samples,
    piece_colour_correction_samples,
)
from .vision_data import (
    BOARD_ORIENTATIONS, LABELS, PIECE_COLOURS, PIECE_TYPES, SQUARE_COLOURS,
    SquareInputField, StoredSample, VisionDataset,
    display_quarter_turns, normalize_view, ring_coverage,
)

if TYPE_CHECKING:
    from .camera_app import CameraWindow


_VISION_DATA_ROOT = Path(__file__).resolve().parents[2] / "vision-data"
_OCCUPANCY_AI_SETTLE_MS = 1000
_INTERESTING_CANDIDATE_LIMIT = 8
_MODEL_DISAGREEMENTS_FILTER = "Model disagreements"
_VISION_DIALOG_SETTINGS_PREFIX = "vision/dialog"
_LABEL_DISPLAY: dict[str, tuple[str, ...]] = {
    "occupancy": ("not occupied", "occupied", "unknown"),
    "hand": ("clear", "crossed", "unknown"),
}


def image_pixmap(image: ImageArray) -> QPixmap:
    if image.ndim == 2:
        image = np.asarray(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), dtype=np.uint8)
    rgb = np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    height, width = rgb.shape[:2]
    return QPixmap.fromImage(
        QImage(
            rgb.data, width, height, rgb.strides[0], QImage.Format.Format_RGB888,
        ).copy()
    )


def show_image(label: QLabel, image: ImageArray) -> None:
    label.setPixmap(image_pixmap(image).scaled(
        600, 500, Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    ))


def white_bottom_image(image: ImageArray, turns: int | None) -> ImageArray:
    return np.ascontiguousarray(np.rot90(image, turns or 0), dtype=np.uint8)


def _candidate_descriptor(image: ImageArray) -> np.ndarray:
    height, width = image.shape[:2]
    target = image[
        height // 4 : 3 * height // 4,
        width // 4 : 3 * width // 4,
    ]
    gray = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
    return np.asarray(
        cv2.resize(gray, (16, 16), interpolation=cv2.INTER_AREA),
        dtype=np.float32,
    )


class ReviewImage(QLabel):
    def __init__(self) -> None:
        super().__init__()
        self.original = QPixmap()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(120, 120)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)

    def set_image(self, image: ImageArray, turns: int | None = None) -> None:
        self.original = image_pixmap(white_bottom_image(image, turns))
        self.scale_image()

    def clear(self) -> None:
        self.original = QPixmap()
        super().clear()

    def scale_image(self) -> None:
        if not self.original.isNull():
            self.setPixmap(self.original.scaled(
                self.contentsRect().size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            ))

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self.scale_image()


class _DisagreementScanSignals(QObject):
    completed = Signal(int, object, object, object)
    failed = Signal(int, str)
    progress = Signal(int, int, int)


class VisionReviewDialog(QDialog):
    def __init__(
        self, parent: QWidget | None = None, dataset: VisionDataset | None = None,
        *, settings: QSettings | None = None, embedded: bool = False,
    ) -> None:
        super().__init__(parent)
        self.embedded = embedded
        self.follow_latest = embedded
        if embedded:
            self.setWindowFlags(Qt.WindowType.Widget)
        self.setWindowTitle("Training image labels")
        if not embedded:
            self.setMinimumSize(960, 640)
            self.resize(1050, 750)
        self.dataset = dataset
        self.settings = (
            settings if settings is not None
            else QSettings("ChessProject", "ChessboardCamera")
        )
        self.records: list[StoredSample] = []
        self.index = 0
        self.label_sample_id: str | None = None
        self.occupied_colour = "unknown"
        self.occupied_piece_type = "unknown"
        self.shortcuts: list[QShortcut] = []
        self._disagreement_predictions: dict[str, ModelPrediction] = {}
        self._disagreement_cache_key: tuple[object, ...] | None = None
        self._disagreement_cache_revision: tuple[int, int] | None = None
        self._disagreement_scan_generation = 0
        self._disagreement_scan_active = False
        self._disagreement_scan_pending = False
        self._disagreement_active_key: tuple[object, ...] | None = None
        self._disagreement_active_revision: tuple[int, int] | None = None
        self._disagreement_signals = _DisagreementScanSignals(self)
        self._disagreement_signals.completed.connect(
            self._disagreement_scan_completed
        )
        self._disagreement_signals.failed.connect(
            self._disagreement_scan_failed
        )
        self._disagreement_signals.progress.connect(
            self._disagreement_scan_progress
        )
        layout = QVBoxLayout(self)
        toolbar = QHBoxLayout()
        self.filter_layout = toolbar
        self.open_button = QPushButton("Open dataset...")
        self.open_button.clicked.connect(self.open_dataset)
        toolbar.addWidget(self.open_button)
        self.kind = QComboBox()
        self.kind.addItems(
            ["All examples", "Piece detection", "Hand detection"]
        )
        self.kind.currentIndexChanged.connect(self._review_context_changed)
        toolbar.addWidget(self.kind)
        self.date_filter = QComboBox()
        self.date_filter.addItems(["Today", "All dates"])
        self.date_filter.currentIndexChanged.connect(self.reload)
        toolbar.addWidget(self.date_filter)
        self.label_filter = QComboBox()
        self.label_filter.addItems([
            "Unlabelled",
            "Edge cases",
            "All labels",
            _MODEL_DISAGREEMENTS_FILTER,
        ])
        self.label_filter.currentIndexChanged.connect(
            self._label_filter_changed
        )
        toolbar.addWidget(self.label_filter)
        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.clicked.connect(self._refresh_requested)
        toolbar.addWidget(self.refresh_button)
        self.export_button = QPushButton("Export manifest...")
        self.export_button.clicked.connect(self.export)
        toolbar.addWidget(self.export_button)
        self.details_button = QPushButton("Technical details...")
        self.details_button.clicked.connect(self.show_details)
        toolbar.addWidget(self.details_button)
        if embedded:
            self.open_button.hide()
            self.kind.hide()
            self.refresh_button.hide()
            self.export_button.hide()
            self.details_button.hide()
        else:
            self.date_filter.blockSignals(True)
            self.label_filter.blockSignals(True)
            self.date_filter.setCurrentIndex(1)
            self.label_filter.setCurrentIndex(2)
            self.date_filter.blockSignals(False)
            self.label_filter.blockSignals(False)
        layout.addLayout(toolbar)
        self.description = QLabel("Open a dataset; no camera or projector is required.")
        self.description.setWordWrap(True)
        layout.addWidget(self.description)
        self.observation_group = QGroupBox("Observation")
        images = QHBoxLayout(self.observation_group)
        self.before_panel = QWidget()
        before_layout = QVBoxLayout(self.before_panel)
        self.before_caption = QLabel()
        self.before = ReviewImage()
        before_layout.addWidget(self.before_caption)
        before_layout.addWidget(self.before, 1)
        self.after_panel = QWidget()
        after_layout = QVBoxLayout(self.after_panel)
        self.after_caption = QLabel("Current observation")
        self.after = ReviewImage()
        after_layout.addWidget(self.after_caption)
        after_layout.addWidget(self.after, 1)
        images.addWidget(self.before_panel, 1)
        images.addWidget(self.after_panel, 1)
        layout.addWidget(self.observation_group, 1)
        self.picture_scrollbar = QScrollBar(Qt.Orientation.Horizontal)
        self.picture_scrollbar.setToolTip(
            "Drag to move quickly through the filtered pictures."
        )
        self.picture_scrollbar.valueChanged.connect(self.select_index)
        layout.addWidget(self.picture_scrollbar)
        fields = QHBoxLayout()
        self.input_group = QGroupBox("Model inputs (capture corrections)")
        self.output_group = QGroupBox("Model outputs (training labels)")
        self.input_form = QFormLayout(self.input_group)
        self.output_form = QFormLayout(self.output_group)
        fields.addWidget(self.input_group, 1)
        fields.addWidget(self.output_group, 1)
        layout.addLayout(fields)
        self.square_colour = QComboBox()
        self.square_colour.addItems(SQUARE_COLOURS)
        self.square_colour.activated.connect(lambda: self.save_input("square_colour"))
        self.input_form.addRow("Square colour:", self.square_colour)
        self.primary_label_title = QLabel("Piece present:")
        self.primary_label = QComboBox()
        self.output_form.addRow(self.primary_label_title, self.primary_label)
        self.piece_colour = QComboBox()
        self.piece_colour.addItems(PIECE_COLOURS)
        self.output_form.addRow("Piece colour:", self.piece_colour)
        self.piece_type = QComboBox()
        self.piece_type.addItems(PIECE_TYPES)
        self.output_form.addRow("Piece type:", self.piece_type)
        self.primary_label.activated.connect(lambda: self.save_labels("primary"))
        self.piece_colour.activated.connect(
            lambda: self.save_labels("piece")
        )
        self.piece_type.activated.connect(lambda: self.save_labels("type"))
        self.coverage_warning = QLabel()
        self.coverage_warning.setWordWrap(True)
        layout.addWidget(self.coverage_warning)
        buttons = QHBoxLayout()
        self.first_button = QPushButton("First")
        self.first_button.clicked.connect(lambda: self.select_index(0))
        buttons.addWidget(self.first_button)
        self.previous_button = QPushButton("Previous")
        self.previous_button.clicked.connect(lambda: self.navigate(-1))
        buttons.addWidget(self.previous_button)
        self.next_button = QPushButton("Next (Right)")
        self.next_button.setToolTip("Next observation. Label selections are saved immediately.")
        self.next_button.clicked.connect(lambda: self.navigate(1))
        buttons.addWidget(self.next_button)
        self.accept_all_button = QPushButton("Accept all displayed")
        self.accept_all_button.setToolTip(
            "Keep the automatic labels for all displayed piece observations "
            "and mark them reviewed."
        )
        self.accept_all_button.clicked.connect(self.accept_all_displayed)
        buttons.addWidget(self.accept_all_button)
        self.discard_button = QPushButton("Discard observation")
        self.discard_button.setToolTip(
            "Delete this observation (lowercase d or Delete)."
        )
        self.discard_button.clicked.connect(self.discard)
        buttons.addWidget(self.discard_button)
        self.discard_session_button = QPushButton("Discard session...")
        self.discard_session_button.clicked.connect(self.discard_session)
        buttons.addWidget(self.discard_session_button)
        if embedded:
            self.discard_session_button.hide()
        layout.addLayout(buttons)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        for key, action in (
            ("Right", lambda: self.navigate(1)),
            ("Left", lambda: self.navigate(-1)),
            ("Delete", self.discard),
            ("D", self.discard),
            ("1", lambda: self.set_label(0)),
            ("2", lambda: self.set_label(1)),
            ("3", lambda: self.set_label(2)),
            ("B", lambda: self.set_piece_colour_shortcut("black")),
            ("W", lambda: self.set_piece_colour_shortcut("white")),
        ):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.activated.connect(action)
            self.shortcuts.append(shortcut)
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)
        self.reload()

    def open_dataset(self) -> None:
        directory = (
            str(self.dataset.path.parent) if self.dataset is not None else ""
        )
        path = QFileDialog.getExistingDirectory(self, "Open vision dataset", directory)
        if not path:
            return
        try:
            self.dataset = VisionDataset(Path(path))
            self.index = 0
            self._invalidate_disagreement_cache()
            self._review_context_changed()
        except COLLECTION_ERRORS as error:
            self.status.setText(f"Could not open dataset: {error}")
            return

    def _selected_review_kind(self) -> Literal["occupancy", "hand"] | None:
        if self.kind.currentIndex() == 1:
            return "occupancy"
        if self.kind.currentIndex() == 2:
            return "hand"
        return None

    def _disagreement_filter_active(self) -> bool:
        return self.label_filter.currentText() == _MODEL_DISAGREEMENTS_FILTER

    def _invalidate_disagreement_cache(self) -> None:
        self._disagreement_scan_generation += 1
        self._disagreement_predictions = {}
        self._disagreement_cache_key = None
        self._disagreement_cache_revision = None

    def _review_context_changed(self) -> None:
        self._invalidate_disagreement_cache()
        if self._disagreement_filter_active():
            self._start_disagreement_scan()
        else:
            self.reload()

    def _label_filter_changed(self) -> None:
        self._disagreement_scan_generation += 1
        if self._disagreement_filter_active():
            self._start_disagreement_scan()
        else:
            self.reload()

    def _refresh_requested(self) -> None:
        if self._disagreement_filter_active():
            self._invalidate_disagreement_cache()
            self._start_disagreement_scan()
        else:
            self.reload()

    def _disagreement_context(
        self,
    ) -> tuple[
        tuple[object, ...],
        tuple[int, int],
        Literal["occupancy", "hand"],
    ]:
        if self.dataset is None:
            raise ValueError("Open a dataset first.")
        kind = self._selected_review_kind()
        if kind is None:
            raise ValueError(
                "Choose Piece detection or Hand detection for model disagreements."
            )
        signature = disagreement_model_signature(kind)
        return (
            (self.dataset.identity, kind, *signature),
            self.dataset.revision,
            kind,
        )

    def _start_disagreement_scan(self) -> None:
        try:
            key, revision, kind = self._disagreement_context()
        except COLLECTION_ERRORS as error:
            self.records = []
            self.display()
            self.status.setText(f"Model disagreement scan unavailable: {error}")
            return
        if (
            self._disagreement_cache_key == key
            and self._disagreement_cache_revision == revision
        ):
            self.reload()
            return
        if self._disagreement_scan_active:
            if (
                self._disagreement_active_key == key
                and self._disagreement_active_revision == revision
            ):
                self.status.setText(
                    "Scanning model disagreements in the background..."
                )
                return
            self._disagreement_scan_pending = True
            self.records = []
            self.display()
            self.status.setText(
                "Waiting to restart the model disagreement scan..."
            )
            return
        self._disagreement_scan_generation += 1
        generation = self._disagreement_scan_generation
        dataset = self.dataset
        if dataset is None:
            return
        self._disagreement_scan_active = True
        self._disagreement_scan_pending = False
        self._disagreement_active_key = key
        self._disagreement_active_revision = revision
        self.records = []
        self.display()
        self.status.setText("Scanning model disagreements in the background...")

        def scan() -> None:
            try:
                predictions = scan_model_predictions(
                    dataset,
                    kind,
                    stop_requested=lambda: (
                        generation != self._disagreement_scan_generation
                    ),
                    progress=lambda completed, total: (
                        self._disagreement_signals.progress.emit(
                            generation,
                            completed,
                            total,
                        )
                    ),
                )
            except COLLECTION_ERRORS as error:
                self._disagreement_signals.failed.emit(
                    generation,
                    str(error),
                )
                return
            self._disagreement_signals.completed.emit(
                generation,
                key,
                revision,
                predictions,
            )

        Thread(
            target=scan,
            name="model-disagreement-scan",
            daemon=True,
        ).start()

    def _disagreement_scan_progress(
        self,
        generation: int,
        completed: int,
        total: int,
    ) -> None:
        if (
            generation == self._disagreement_scan_generation
            and self._disagreement_filter_active()
        ):
            self.status.setText(
                "Scanning model disagreements in the background: "
                f"{completed}/{total} model inputs."
            )

    def _disagreement_scan_completed(
        self,
        generation: int,
        key: object,
        revision: object,
        predictions: object,
    ) -> None:
        self._disagreement_scan_active = False
        self._disagreement_active_key = None
        self._disagreement_active_revision = None
        if (
            generation != self._disagreement_scan_generation
            or not self._disagreement_filter_active()
        ):
            if self._disagreement_scan_pending:
                self._start_disagreement_scan()
            return
        if (
            not isinstance(key, tuple)
            or not isinstance(revision, tuple)
            or not isinstance(predictions, dict)
        ):
            self._disagreement_scan_failed(
                generation,
                "The background scan returned invalid results.",
            )
            return
        self._disagreement_cache_key = key
        self._disagreement_cache_revision = revision
        self._disagreement_predictions = predictions
        try:
            if self.dataset is None or self.dataset.revision != revision:
                self._invalidate_disagreement_cache()
                self._start_disagreement_scan()
                return
            self.reload()
        except COLLECTION_ERRORS as error:
            self._disagreement_scan_failed(generation, str(error))
            return
        if not self.records:
            self.status.setText(
                "No confident model disagreements match the active filters."
            )

    def _disagreement_scan_failed(
        self,
        generation: int,
        message: str,
    ) -> None:
        self._disagreement_scan_active = False
        self._disagreement_active_key = None
        self._disagreement_active_revision = None
        if generation != self._disagreement_scan_generation:
            if self._disagreement_scan_pending:
                self._start_disagreement_scan()
            return
        self._disagreement_predictions = {}
        self._disagreement_cache_key = None
        self._disagreement_cache_revision = None
        self.records = []
        self.display()
        self.status.setText(f"Model disagreement scan failed: {message}")

    def _refresh_cached_dataset_revision(self) -> None:
        if (
            self.dataset is not None
            and self._disagreement_cache_key is not None
        ):
            self._disagreement_cache_revision = self.dataset.revision

    def reload(self) -> None:
        if self._disagreement_filter_active():
            try:
                context = self._disagreement_context()
                key, revision = context[0], context[1]
            except COLLECTION_ERRORS as error:
                self.records = []
                self.display()
                self.status.setText(
                    f"Model disagreement scan unavailable: {error}"
                )
                return
            if (
                self._disagreement_cache_key != key
                or self._disagreement_cache_revision != revision
            ):
                self._start_disagreement_scan()
                return
        try:
            self.records = [] if self.dataset is None else self.dataset.records()
            self.records = [
                item for item in self.records if self._matches_filters(item)
            ]
            if self.follow_latest:
                self.index = max(0, len(self.records) - 1)
            else:
                self.index = min(self.index, max(0, len(self.records) - 1))
            self.display()
        except COLLECTION_ERRORS as error:
            self.records = []
            self.display()
            self.status.setText(f"Could not load examples: {error}")

    def _matches_filters(self, item: StoredSample) -> bool:
        selected = ("", "occupancy", "hand")[self.kind.currentIndex()]
        if selected and item.kind != selected:
            return False
        if self.date_filter.currentIndex() == 0:
            today = datetime.now().astimezone().date()
            if datetime.fromisoformat(item.created_at).astimezone().date() != today:
                return False
        if self.label_filter.currentIndex() == 0:
            return not item.reviewed
        if self.label_filter.currentIndex() == 1:
            return item.metadata.get("edge_case_candidate") is True
        if self._disagreement_filter_active():
            prediction = self._disagreement_predictions.get(item.sample_id)
            return (
                prediction is not None
                and bool(prediction.disagreement_reasons(item))
            )
        return True

    def _update_current_record(
        self,
        item: StoredSample,
        *,
        advance: bool = False,
    ) -> None:
        current = self.current()
        if current is None or current.sample_id != item.sample_id:
            raise ValueError("The reviewed observation selection changed.")
        if self._matches_filters(item):
            self.records[self.index] = item
            self.display()
            if advance:
                self.navigate(1)
            return
        self.records.pop(self.index)
        self.index = min(self.index, max(0, len(self.records) - 1))
        self.display()

    def _remove_current_record(self) -> None:
        if self.current() is None:
            return
        self.records.pop(self.index)
        self.index = min(self.index, max(0, len(self.records) - 1))
        self.display()

    def display(self) -> None:
        for label in (self.before, self.after):
            label.clear()
        item = self.current()
        sample_id = item.sample_id if item is not None else None
        if sample_id != self.label_sample_id:
            self.label_sample_id = sample_id
            self.occupied_colour = "unknown"
            self.occupied_piece_type = "unknown"
        self.previous_button.setEnabled(item is not None and self.index > 0)
        self.next_button.setEnabled(item is not None and self.index < len(self.records) - 1)
        self.first_button.setEnabled(item is not None and self.index > 0)
        self.picture_scrollbar.blockSignals(True)
        self.picture_scrollbar.setRange(0, max(0, len(self.records) - 1))
        self.picture_scrollbar.setPageStep(max(1, len(self.records) // 10))
        self.picture_scrollbar.setValue(self.index if item is not None else 0)
        self.picture_scrollbar.setEnabled(len(self.records) > 1)
        self.picture_scrollbar.blockSignals(False)
        self.discard_button.setEnabled(item is not None)
        self.primary_label.setEnabled(item is not None)
        square_example = item is not None and item.kind == "occupancy"
        piece_filter = self.kind.currentIndex() == 1
        eligible_displayed = any(
            record.kind == "occupancy"
            and record.label in ("empty", "occupied")
            and not record.demo
            and not record.reviewed
            for record in self.records
        )
        self.accept_all_button.setVisible(piece_filter)
        self.accept_all_button.setEnabled(piece_filter and eligible_displayed)
        self.before_panel.setVisible(False)
        self.input_group.setVisible(square_example)
        self.piece_colour.setEnabled(square_example)
        self.piece_type.setEnabled(square_example)
        self.square_colour.setEnabled(square_example)
        self.input_form.setRowVisible(self.square_colour, square_example)
        self.output_form.setRowVisible(self.piece_colour, square_example)
        self.output_form.setRowVisible(self.piece_type, False)
        self.after_caption.setText("Square image" if square_example else "Current observation")
        self.primary_label_title.setText(
            "Piece present:" if square_example else "Current obstruction:"
        )
        self.primary_label.clear()
        self.piece_colour.setCurrentText("unknown")
        self.piece_type.setCurrentText("unknown")
        self.square_colour.setCurrentText("unknown")
        self.coverage_warning.clear()
        if item is None or self.dataset is None:
            self.observation_group.setTitle("Observation")
            self.description.setText("No examples. Open a dataset or generate demonstration examples.")
            self.status.clear()
            return
        prefix = "DEMO ONLY - excluded from training. " if item.demo else ""
        self.observation_group.setTitle(
            f"Observation {self.index + 1} of {len(self.records)} - {item.sample_id[:8]}"
        )
        self.description.setText(
            f"{prefix}{self.index + 1}/{len(self.records)} | "
            f"{'piece detection' if square_example else 'hand detection'} | "
            f"label: {item.label} | original: {item.original_label} | "
            f"{'reviewed' if item.reviewed else 'unreviewed'}"
        )
        for number, (label, display) in enumerate(
            zip(LABELS[item.kind], _LABEL_DISPLAY[item.kind]), start=1,
        ):
            self.primary_label.addItem(f"{number}: {display}", label)
        self.primary_label.setCurrentIndex(
            self.primary_label.findData(item.label)
        )
        try:
            review_problem = ""
            turns = display_quarter_turns(item.metadata)
            orientation_status = (
                BOARD_ORIENTATIONS[turns + 1] if turns is not None
                else "Orientation unknown"
            )
            self.observation_group.setTitle(
                self.observation_group.title() + " | " + orientation_status
            )
            if item.kind == "occupancy":
                colour = item.metadata.get("piece_colour", "unknown")
                if colour not in PIECE_COLOURS:
                    raise ValueError("Invalid recorded piece colour.")
                self.piece_colour.setCurrentText(str(colour))
                if colour in ("white", "black"):
                    self.occupied_colour = str(colour)
                piece_type = item.metadata.get("piece_type", "unknown")
                if piece_type not in PIECE_TYPES:
                    review_problem = "Invalid saved piece type; choose a correction."
                    piece_type = "unknown"
                self.piece_type.setCurrentText(str(piece_type))
                if piece_type not in ("none", "unknown"):
                    self.occupied_piece_type = str(piece_type)
                square_colour = item.metadata.get("square_colour", "unknown")
                if square_colour not in SQUARE_COLOURS:
                    review_problem += " Invalid saved square colour; choose a correction."
                    square_colour = "unknown"
                self.square_colour.setCurrentText(str(square_colour))
            images = self.dataset.images(
                item.sample_id, roles=(
                    ("crop", "valid") if square_example else ("current", "current_valid")
                ),
            )
            masks = [image for role, image in images.items()
                     if role in ("valid", "current_valid")]
            incomplete = False
            for mask in masks:
                if item.kind == "hand":
                    # The central 6x6 board is excluded, not missing coverage.
                    height, width = mask.shape
                    mask = mask.copy()
                    mask[height // 4:3 * height // 4,
                         width // 4:3 * width // 4] = 255
                incomplete |= bool(np.any(mask == 0))
            if incomplete:
                self.coverage_warning.setText(
                    "Warning: incomplete camera coverage; purple pixels are unavailable."
                )
            if item.kind == "occupancy":
                image = images["crop"].copy()
                valid = images["valid"]
                image[valid == 0] = (120, 0, 120)
                h, w = image.shape[:2]
                cv2.rectangle(image, (w // 4, h // 4), (3 * w // 4, 3 * h // 4),
                              (0, 220, 255), 2)
                self.after.set_image(image, turns)
                self.after_caption.setText("Square image - target outlined in yellow")
            else:
                image = images["current"].copy()
                image[images["current_valid"] == 0] = (60, 0, 60)
                self.after.set_image(image, turns)
            status = (
                (review_problem + "\n" if review_problem else "")
                + "Label selections save immediately. B/W commit occupied "
                "+ colour; shortcuts B/W/1/2/3 show the next image."
            )
            prediction = self._disagreement_predictions.get(item.sample_id)
            if self._disagreement_filter_active() and prediction is not None:
                reasons = prediction.disagreement_reasons(item)
                if reasons:
                    status += (
                        "\nModel disagreement review candidate; no label was "
                        "changed automatically.\n"
                        + "\n".join(reasons)
                    )
            self.status.setText(status)
        except (KeyError, *COLLECTION_ERRORS) as error:
            self.primary_label.setEnabled(False)
            self.piece_colour.setEnabled(False)
            self.piece_type.setEnabled(False)
            self.square_colour.setEnabled(False)
            self.status.setText(f"Cannot review corrupt example: {error}")

    def show_details(self) -> None:
        item = self.current()
        if item is None or self.dataset is None:
            self.status.setText("Open a dataset with examples first.")
            return
        dialog = QDialog(self)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.setWindowTitle(f"Technical details - observation {item.sample_id[:8]}")
        dialog.resize(700, 500)
        layout = QVBoxLayout(dialog)

        metadata = QPlainTextEdit()
        metadata.setReadOnly(True)
        metadata.setPlainText(json.dumps(item.metadata, indent=2))
        layout.addWidget(metadata)
        dialog.show()

    def save_input(self, field: SquareInputField) -> None:
        item = self.current()
        if item is None or self.dataset is None or not self.square_colour.isEnabled():
            return
        try:
            self.dataset.review_input(
                item.sample_id, field, self.square_colour.currentText(),
            )
            self._refresh_cached_dataset_revision()
            self._update_current_record(self.dataset.record(item.sample_id))
        except COLLECTION_ERRORS as error:
            self.display()
            self.status.setText(f"Could not save input: {error}. Stored inputs restored.")

    def current(self) -> StoredSample | None:
        return self.records[self.index] if self.records else None

    def navigate(self, offset: int) -> None:
        if self.records:
            self.select_index(self.index + offset)

    def select_index(self, index: int) -> None:
        if self.records:
            selected = max(0, min(index, len(self.records) - 1))
            if selected != self.index:
                self.follow_latest = False
                self.index = selected
                self.display()

    def show_latest(self) -> None:
        self.follow_latest = True
        self.reload()

    def set_label(self, index: int) -> None:
        item = self.current()
        if item is not None and self.primary_label.isEnabled():
            self.primary_label.setCurrentIndex(index)
            self.save_labels("primary", advance=True)

    def set_piece_colour_shortcut(self, colour: Literal["black", "white"]) -> None:
        item = self.current()
        if (
            item is None
            or item.kind != "occupancy"
            or not self.piece_colour.isEnabled()
        ):
            return
        self.piece_colour.setCurrentText(colour)
        self.save_labels("piece", advance=True)

    def save_labels(
        self,
        field: Literal["primary", "piece", "type"],
        *,
        advance: bool = False,
    ) -> None:
        item = self.current()
        control = {
            "primary": self.primary_label, "piece": self.piece_colour,
            "type": self.piece_type,
        }[field]
        if item is None or self.dataset is None or not control.isEnabled():
            return
        try:
            label = str(self.primary_label.currentData())
            colour = None
            piece_type = None
            if item.kind == "occupancy":
                colour = self.piece_colour.currentText()
                piece_type = self.piece_type.currentText()
                if field == "primary":
                    colour = {
                        "empty": "none", "occupied": self.occupied_colour,
                        "unknown": "unknown",
                    }[label]
                    piece_type = {
                        "empty": "none", "occupied": self.occupied_piece_type,
                        "unknown": "unknown",
                    }[label]
                elif field == "piece":
                    if colour in ("white", "black"):
                        label = "occupied"
                        if piece_type == "none":
                            piece_type = self.occupied_piece_type
                    elif colour == "none":
                        label, piece_type = "empty", "none"
                elif field == "type":
                    if piece_type == "none":
                        label, colour = "empty", "none"
                    elif piece_type != "unknown":
                        label = "occupied"
                        if colour == "none":
                            colour = self.occupied_colour
            self.dataset.review(
                item.sample_id, label, piece_colour=colour, piece_type=piece_type,
            )
            self._refresh_cached_dataset_revision()
            if field == "piece" and colour is not None and colour != "none":
                self.occupied_colour = colour
            if field == "type" and piece_type is not None and piece_type != "none":
                self.occupied_piece_type = piece_type
            self._update_current_record(
                self.dataset.record(item.sample_id),
                advance=advance,
            )
        except COLLECTION_ERRORS as error:
            self.display()
            self.status.setText(f"Could not save label: {error}. Stored labels restored.")

    def discard(self) -> None:
        item = self.current()
        if item is None or self.dataset is None:
            return
        try:
            self.dataset.discard(sample_id=item.sample_id, reason="reviewer-discard")
            self._refresh_cached_dataset_revision()
            self._disagreement_predictions.pop(item.sample_id, None)
            self._remove_current_record()
        except COLLECTION_ERRORS as error:
            self.status.setText(f"Could not discard example: {error}")

    def accept_all_displayed(self) -> None:
        if self.dataset is None or self.kind.currentIndex() != 1:
            return
        identifiers = [
            item.sample_id
            for item in self.records
            if item.kind == "occupancy"
        ]
        try:
            accepted = self.dataset.accept_occupancy_labels(identifiers)
            self.reload()
            self.status.setText(
                f"Accepted {accepted} displayed piece observation(s)."
            )
        except COLLECTION_ERRORS as error:
            self.reload()
            self.status.setText(
                f"Could not accept displayed observations: {error}"
            )

    def export(self) -> None:
        if self.dataset is None:
            self.status.setText("Open a dataset first.")
            return
        filename, _ = QFileDialog.getSaveFileName(
            self, "Export vision manifest", filter="JSON lines (*.jsonl)"
        )
        if filename:
            try:
                self.dataset.export_manifest(Path(filename))
                self.status.setText("Manifest exported; image assets remain in the dataset.")
            except COLLECTION_ERRORS as error:
                self.status.setText(f"Could not export manifest: {error}")

    def discard_session(self) -> None:
        item = self.current()
        if item is None or self.dataset is None:
            return
        if QMessageBox.question(
            self, "Discard collection session",
            f"Delete all examples in session {item.session_id}? This cannot be undone.",
        ) != QMessageBox.StandardButton.Yes:
            return
        try:
            self.dataset.discard(session_id=item.session_id, reason="user-session-discard")
            self.reload()
        except COLLECTION_ERRORS as error:
            self.status.setText(f"Could not discard session: {error}")


class VisionDataDialog(QDialog):
    def __init__(self, tools: "VisionTools") -> None:
        super().__init__(tools.window)
        self.tools = tools
        self.setWindowTitle("Vision data - collection is opt-in")
        self.resize(1100, 900)
        self.recorded: tuple[ImageArray, FloatArray] | None = None
        self.recorded_orientation_key: str | None = None
        layout = QVBoxLayout(self)
        self.status = QLabel("Collection OFF. Previewing never starts collection.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.dataset_label = QLabel(
            f"Piece detection: {self.tools.dataset.path.parent}"
        )
        layout.addWidget(self.dataset_label)
        self.hand_dataset_label = QLabel(
            f"Hand detection: {self.tools.hand_dataset.path.parent}"
        )
        layout.addWidget(self.hand_dataset_label)
        toolbar = QHBoxLayout()
        toolbar.addWidget(QLabel("Collect:"))
        self.collection_target = QComboBox()
        self.collection_target.addItem("Piece detection", "piece")
        self.collection_target.addItem(
            "Interesting piece candidates",
            "candidates",
        )
        self.collection_target.addItem("Hand detection", "hand")
        self.collection_target.addItem("Both", "both")
        toolbar.addWidget(self.collection_target)
        self.quota = QSpinBox()
        self.quota.setRange(1, 800)
        self.quota.setValue(20)
        self.quota.setSuffix(" GB per detection type")
        toolbar.addWidget(self.quota)
        self.recording_button = QPushButton()
        self.recording_button.clicked.connect(self.toggle_collection)
        toolbar.addWidget(self.recording_button)
        layout.addLayout(toolbar)

        recorded = QPushButton("Load recorded image + grid...")
        recorded.clicked.connect(self.load_recorded)
        live = QPushButton("Use live view")
        live.clicked.connect(self.use_live)
        generate = QPushButton("Generate demo examples")
        generate.clicked.connect(self.generate_demo)
        recorded.hide()
        live.hide()
        generate.hide()
        self.view_mode = QComboBox()
        self.view_mode.addItems([
            "Full normalized view", "Hand-model ring", "Selected-square crop",
        ])
        self.view_mode.currentIndexChanged.connect(self.refresh_preview)
        self.view_mode.hide()
        self.target = QComboBox()
        self.target.addItems([
            f"Physical row {row}, column {column}"
            for row in range(8) for column in range(8)
        ])
        self.target.currentIndexChanged.connect(self.refresh_preview)
        self.target.hide()
        self.preview_orientation = QComboBox()
        self.preview_orientation.addItems(["Automatic / unknown", *BOARD_ORIENTATIONS[1:]])
        self.preview_orientation.currentIndexChanged.connect(self.refresh_preview)
        self.preview_orientation.activated.connect(self.save_preview_orientation)
        self.preview_orientation.hide()
        self.preview = QLabel("No camera needed: load a recorded camera image and its matching grid JSON.")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.hide()
        self.details = QLabel()
        self.details.setWordWrap(True)
        self.details.hide()

        self.review_target = QComboBox()
        self.review_target.addItems(["Hand detection", "Piece detection"])
        self.review_target.currentIndexChanged.connect(
            self._review_target_changed
        )
        self.embedded_review = VisionReviewDialog(
            self,
            self.tools.hand_dataset,
            settings=self.tools.settings,
            embedded=True,
        )
        self.embedded_review.kind.setCurrentIndex(2)
        self.embedded_review.filter_layout.insertWidget(0, self.review_target)
        layout.addWidget(self.embedded_review, 1)
        self.tools.reviewer = self.embedded_review
        self._restore_dialog_choices()
        self.collection_target.currentIndexChanged.connect(
            self._save_dialog_choices
        )
        self.quota.valueChanged.connect(self._save_dialog_choices)
        self.review_target.currentIndexChanged.connect(
            self._save_dialog_choices
        )
        self.embedded_review.date_filter.currentIndexChanged.connect(
            self._save_dialog_choices
        )
        self.embedded_review.label_filter.currentIndexChanged.connect(
            self._save_dialog_choices
        )
        self.update_recording_state()

        self.preview_timer = QTimer(self)
        self.preview_timer.setInterval(1000)
        self.preview_timer.timeout.connect(self.refresh_latest_review)

    def _restore_dialog_choices(self) -> None:
        settings = self.tools.settings
        invalid = False

        def restore_index(
            combo: QComboBox,
            name: str,
            default: int,
        ) -> None:
            nonlocal invalid
            raw = settings.value(
                f"{_VISION_DIALOG_SETTINGS_PREFIX}/{name}",
                default,
            )
            try:
                index = int(raw)
            except (TypeError, ValueError):
                index = default
                invalid = True
            if not 0 <= index < combo.count():
                index = default
                invalid = True
            combo.setCurrentIndex(index)

        raw_target = settings.value(
            f"{_VISION_DIALOG_SETTINGS_PREFIX}/collectionTarget",
            "piece",
        )
        if isinstance(raw_target, str):
            target_index = self.collection_target.findData(raw_target)
        else:
            legacy_targets = ("piece", "hand", "both")
            try:
                legacy_index = int(raw_target)
                legacy_target = legacy_targets[legacy_index]
            except (TypeError, ValueError, IndexError):
                target_index = -1
            else:
                target_index = self.collection_target.findData(legacy_target)
        if target_index < 0:
            target_index = self.collection_target.findData("piece")
            invalid = True
        self.collection_target.setCurrentIndex(target_index)
        raw_quota = settings.value(
            f"{_VISION_DIALOG_SETTINGS_PREFIX}/quotaGb",
            20,
        )
        try:
            quota = int(raw_quota)
        except (TypeError, ValueError):
            quota = 20
            invalid = True
        if not self.quota.minimum() <= quota <= self.quota.maximum():
            quota = 20
            invalid = True
        self.quota.setValue(quota)
        restore_index(self.review_target, "reviewTarget", 0)
        restore_index(
            self.embedded_review.date_filter,
            "dateFilter",
            0,
        )
        restore_index(
            self.embedded_review.label_filter,
            "labelFilter",
            0,
        )
        if invalid:
            self.status.setText(
                "Some saved Vision Data choices were invalid and were "
                "reset."
            )

    def _save_dialog_choices(self, _value: object = None) -> None:
        settings = self.tools.settings
        values = {
            "collectionTarget": self.collection_target.currentData(),
            "quotaGb": self.quota.value(),
            "reviewTarget": self.review_target.currentIndex(),
            "dateFilter": self.embedded_review.date_filter.currentIndex(),
            "labelFilter": self.embedded_review.label_filter.currentIndex(),
        }
        for name, value in values.items():
            settings.setValue(
                f"{_VISION_DIALOG_SETTINGS_PREFIX}/{name}",
                value,
            )
        settings.sync()
        if settings.status() != QSettings.Status.NoError:
            self.status.setText(
                "Could not save the Vision Data dialog choices."
            )

    def _review_target_changed(self, index: int) -> None:
        self.embedded_review.dataset = (
            self.tools.hand_dataset if index == 0 else self.tools.dataset
        )
        self.embedded_review.kind.setCurrentIndex(2 if index == 0 else 1)
        self.embedded_review.show_latest()

    def refresh_latest_review(self) -> None:
        self.embedded_review.show_latest()

    def use_live(self) -> None:
        self.recorded = None
        self.recorded_orientation_key = None
        self.preview_orientation.setCurrentIndex(0)
        self.refresh_preview()

    def preview_turns(self) -> int | None:
        if self.preview_orientation.currentIndex() > 0:
            return self.preview_orientation.currentIndex() - 1
        if self.recorded is not None:
            return None
        return display_quarter_turns({
            "quarter_turns": getattr(self.tools.window, "_board_quarter_turns", None),
        })

    def save_preview_orientation(self) -> None:
        if self.recorded_orientation_key is None:
            return
        settings = self.tools.settings
        settings.setValue(
            self.recorded_orientation_key,
            BOARD_ORIENTATIONS[self.preview_orientation.currentIndex()],
        )
        settings.sync()
        if settings.status() != QSettings.Status.NoError:
            self.status.setText("Could not save the recorded image's viewing orientation.")

    def toggle_collection(self) -> None:
        if self.tools.collecting:
            self.tools.pause()
            self.update_recording_state()
            return
        target = str(self.collection_target.currentData())
        self.review_target.setCurrentIndex(
            0 if target == "hand" else 1
        )
        self.tools.start(
            self.quota.value() * 1_000_000_000,
            self.quota.value() * 1_000_000_000,
            target=target,
        )
        self.update_recording_state()

    def update_recording_state(self) -> None:
        if self.tools.collecting:
            self.collection_target.setEnabled(False)
            self.recording_button.setText(
                f"Stop {self.collection_target.currentText().lower()} "
                "recording"
            )
            self.recording_button.setStyleSheet(
                "QPushButton { background: #b71c1c; color: white; font-weight: bold; }"
            )
        else:
            self.collection_target.setEnabled(True)
            self.recording_button.setText("Start recording")
            self.recording_button.setStyleSheet("")

    def load_recorded(self) -> None:
        image_path, _ = QFileDialog.getOpenFileName(
            self, "Recorded camera image", filter="Images (*.png *.jpg *.jpeg)"
        )
        if not image_path:
            return
        grid_path, _ = QFileDialog.getOpenFileName(
            self, "Matching calibration/grid JSON", filter="JSON (*.json)"
        )
        if not grid_path:
            return
        try:
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError("Could not read the recorded camera image.")
            image = np.asarray(image, dtype=np.uint8)
            data = json.loads(Path(grid_path).read_text(encoding="utf-8"))
            grid = np.asarray(data["board"]["camera_grid"], dtype=np.float32)
            normalize_view(image, grid)
            signature = hashlib.sha256(image.tobytes() + grid.tobytes()).hexdigest()
            key = f"vision/recordedOrientations/{signature}"
            orientation = self.tools.settings.value(key, "Unknown")
            if orientation not in BOARD_ORIENTATIONS:
                raise ValueError("Invalid saved recorded-image orientation.")
            self.recorded = (image, grid)
            self.recorded_orientation_key = key
            self.preview_orientation.setCurrentIndex(BOARD_ORIENTATIONS.index(str(orientation)))
            self.refresh_preview()
            self.status.setText(
                "Recorded preview only. Check that the grid matches this image; "
                "generated examples are demonstration-only."
            )
        except (KeyError, TypeError, *COLLECTION_ERRORS) as error:
            self.status.setText(f"Could not load recorded input: {error}")

    def refresh_preview(self) -> None:
        if not self.isVisible():
            return
        source = self.recorded or self.tools.live_source()
        if source is None:
            self.preview.setText("No verified live grid. Load recorded input to work without hardware.")
            return
        try:
            view = normalize_view(*source)
            image = view.image.copy()
            image[view.valid == 0] = (120, 0, 120)
            p = view.pixels_per_square
            cv2.rectangle(image, (2 * p, 2 * p), (10 * p, 10 * p), (0, 255, 0), 2)
            cv2.rectangle(image, (3 * p, 3 * p), (9 * p, 9 * p), (255, 160, 0), 2)
            if self.view_mode.currentIndex() == 1:
                image, valid = view.ring()
                image[valid == 0] = (60, 0, 60)
            elif self.view_mode.currentIndex() == 2:
                row, column = divmod(self.target.currentIndex(), 8)
                image, valid = view.square(row, column)
                image[valid == 0] = (120, 0, 120)
                cv2.rectangle(
                    image, (p // 2, p // 2), (3 * p // 2, 3 * p // 2),
                    (0, 220, 255), 2,
                )
            turns = self.preview_turns()
            image = white_bottom_image(image, turns)
            if self.view_mode.currentIndex() == 0:
                for row in range(8):
                    for column in range(8):
                        display_row, display_column = rotate_square(
                            row, column, (-(turns or 0)) % 4,
                        )
                        cv2.putText(
                            image, f"{row},{column}",
                            ((display_column + 2) * p + 4, (display_row + 2) * p + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1,
                        )
            show_image(self.preview, image)
            self.details.setText(
                ("White at bottom. " if turns is not None else
                 "Orientation unknown - select White in source. ")
                + "Green: playing board. Blue: central 6x6 region excluded from hand input. "
                "Purple: unavailable pixels. Edge coverage: "
                + ", ".join(f"{key} {value:.0%}" for key, value in ring_coverage(view).items())
            )
        except COLLECTION_ERRORS as error:
            self.details.setText(f"Preview unavailable: {error}")

    def generate_demo(self) -> None:
        if self.tools.dataset is None:
            self.status.setText("Select a dataset first.")
            return
        if self.recorded is None:
            self.status.setText("Load a recorded camera image and its matching grid first.")
            return
        if self.tools.collector is not None and not self.tools.collector.closed.is_set():
            self.status.setText("Pause live collection and wait for it to finish before generating demos.")
            return
        started = self.tools.start_writer(self.quota.value() * 1_000_000_000)
        if started and self.tools.collector is not None:
            self.tools.collector.recorded_demo(*self.recorded, turns=self.preview_turns())
            self.status.setText("Generating demonstration-only examples; live collection remains OFF.")


class OccupancyTrainingDialog(QDialog):
    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle("Retrain Occupancy AI")
        self.resize(800, 560)
        layout = QVBoxLayout(self)
        self.status = QLabel("Preparing Occupancy AI training...")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        layout.addWidget(self.output, 1)
        self.close_button = QPushButton("Close")
        self.close_button.setEnabled(False)
        self.close_button.clicked.connect(self.close)
        layout.addWidget(self.close_button)

    def append_output(self, text: str) -> None:
        if not text:
            return
        cursor = self.output.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        cursor.insertText(text)
        self.output.setTextCursor(cursor)
        self.output.ensureCursorVisible()


class VisionTools(QObject):
    def __init__(self, window: "CameraWindow") -> None:
        super().__init__(window)
        self.window = window
        self.settings = QSettings("ChessProject", "ChessboardCamera")
        self.dataset = VisionDataset.create(
            _VISION_DATA_ROOT / "piece-detection"
        )
        self.hand_dataset = VisionDataset.create(
            _VISION_DATA_ROOT / "hand-detection"
        )
        self.collector: VisionCollector | None = None
        self.hand_collector: VisionCollector | None = None
        self.collectors: list[VisionCollector] = []
        self.collecting = False
        self.dialog: VisionDataDialog | None = None
        self.reviewer: VisionReviewDialog | None = None
        self.pending_submission: Capture | None = None
        self.timer = QTimer(self)
        self.timer.setInterval(250)
        self.timer.timeout.connect(self.poll)
        self.hand_capture_timer = QTimer(self)
        self.hand_capture_timer.setInterval(1000)
        self.hand_capture_timer.timeout.connect(self.capture_hand_training_frame)
        self.hand_ai_timer = QTimer(self)
        self.hand_ai_timer.setInterval(250)
        self.hand_ai_timer.timeout.connect(self.hand_ai_test_tick)
        self.hand_ai_model: HandAiModel | None = None
        self.hand_ai_probability: float | None = None
        self.hand_ai_action: QAction | None = None
        self.occupancy_ai_action: QAction | None = None
        self.occupancy_ai_correction_action: QAction | None = None
        self.piece_colour_ai_correction_action: QAction | None = None
        self.occupancy_training_action: QAction | None = None
        self.occupancy_training_process: QProcess | None = None
        self.occupancy_training_dialog: OccupancyTrainingDialog | None = None
        self.hand_training_action: QAction | None = None
        self.hand_training_process: QProcess | None = None
        self.hand_training_dialog: OccupancyTrainingDialog | None = None
        self.piece_colour_training_action: QAction | None = None
        self.piece_colour_training_process: QProcess | None = None
        self.piece_colour_training_dialog: OccupancyTrainingDialog | None = None
        self.occupancy_ai_model: OccupancyAiModel | None = None
        self.piece_colour_ai_model: PieceColourAiModel | None = None
        self.occupancy_ai_clear_frame: ImageArray | None = None
        self.occupancy_ai_last_capture: AiOccupancyCapture | None = None
        self.piece_colour_ai_last_capture: PieceColourAiCapture | None = None
        self.occupancy_ai_generation = 0
        self.occupancy_ai_hand_present = False
        self.last_hand: tuple[bool, bool, bool] | None = None
        self.game_end_seen = False
        self.recording_light_square_parity: int | None = None
        self.collection_target: Literal[
            "hand", "piece", "both", "candidates",
        ] | None = None
        self.candidate_hand_present = False
        self.candidate_generation = 0
        self.candidate_clear_frame: ImageArray | None = None
        self.candidate_previous_descriptors: tuple[
            np.ndarray, ...
        ] | None = None
        self.candidate_seen_descriptors: list[np.ndarray] = []

    def message(self, text: str) -> None:
        if self.dialog is not None:
            self.dialog.status.setText(text)
            self.dialog.update_recording_state()
        self.window.statusBar().showMessage(text)

    def show(self) -> None:
        if self.dialog is None:
            self.dialog = VisionDataDialog(self)
        self.dialog.show()
        self.dialog.raise_()
        self.dialog.activateWindow()
        self.dialog.refresh_preview()

    def show_review(self) -> None:
        self.show()
        if self.dialog is not None:
            self.dialog.review_target.setCurrentIndex(1)

    def show_hand_review(self) -> None:
        self.show()
        if self.dialog is not None:
            self.dialog.review_target.setCurrentIndex(0)

    def retrain_occupancy_ai(self) -> None:
        if self.collecting:
            self.message(
                "Stop vision-data collection before retraining Occupancy AI."
            )
            return
        if self.occupancy_ai_test_active:
            self.message(
                "Disable the Occupancy AI live test before retraining."
            )
            return
        if self.hand_ai_test_active:
            self.message(
                "Disable the Hand AI percentage test before retraining "
                "Occupancy AI."
            )
            return
        if self.hand_training_process is not None:
            self.message("Wait for Hand AI retraining to finish.")
            return
        if self.piece_colour_training_process is not None:
            self.message("Wait for Piece Colour AI retraining to finish.")
            return
        if self.occupancy_training_process is not None:
            self.message("Occupancy AI retraining is already running.")
            if self.occupancy_training_dialog is not None:
                self.occupancy_training_dialog.show()
                self.occupancy_training_dialog.raise_()
            return

        dialog = OccupancyTrainingDialog(self.window)
        process = QProcess(self)
        process.setWorkingDirectory(
            str(Path(__file__).resolve().parents[2])
        )
        process.setProcessChannelMode(
            QProcess.ProcessChannelMode.MergedChannels
        )
        process.readyReadStandardOutput.connect(
            self._read_occupancy_training_output
        )
        process.started.connect(self._occupancy_training_started)
        process.errorOccurred.connect(self._occupancy_training_error)
        process.finished.connect(self._occupancy_training_finished)
        self.occupancy_training_dialog = dialog
        self.occupancy_training_process = process
        if self.occupancy_training_action is not None:
            self.occupancy_training_action.setEnabled(False)
        dialog.show()
        process.start(
            sys.executable,
            ["-u", "-m", "scripts.train_occupancy_detector"],
        )
        self.message("Starting Occupancy AI retraining...")

    def _occupancy_training_started(self) -> None:
        if self.occupancy_training_dialog is not None:
            self.occupancy_training_dialog.status.setText(
                "Training Occupancy AI. The current model remains active "
                "until export succeeds."
            )

    def _read_occupancy_training_output(self) -> None:
        process = self.occupancy_training_process
        dialog = self.occupancy_training_dialog
        if process is None or dialog is None:
            return
        text = bytes(process.readAllStandardOutput()).decode(
            "utf-8",
            errors="replace",
        )
        dialog.append_output(text)

    def _occupancy_training_error(
        self,
        error: QProcess.ProcessError,
    ) -> None:
        process = self.occupancy_training_process
        dialog = self.occupancy_training_dialog
        if process is None or dialog is None:
            return
        message = f"Occupancy AI trainer process error: {process.errorString()}"
        dialog.append_output(f"\n{message}\n")
        if error == QProcess.ProcessError.FailedToStart:
            self._complete_occupancy_training(message)

    def _occupancy_training_finished(
        self,
        exit_code: int,
        exit_status: QProcess.ExitStatus,
    ) -> None:
        self._read_occupancy_training_output()
        detail = (
            "Occupancy AI retraining completed successfully. The new model "
            "will load when the live test is next enabled."
            if (
                exit_status == QProcess.ExitStatus.NormalExit
                and exit_code == 0
            )
            else (
                "Occupancy AI retraining failed "
                f"(exit code {exit_code}); the previous model was preserved."
            )
        )
        self._complete_occupancy_training(detail)

    def _complete_occupancy_training(self, detail: str) -> None:
        process = self.occupancy_training_process
        self.occupancy_training_process = None
        if process is not None:
            process.deleteLater()
        if self.occupancy_training_action is not None:
            self.occupancy_training_action.setEnabled(True)
        if self.occupancy_training_dialog is not None:
            self.occupancy_training_dialog.status.setText(detail)
            self.occupancy_training_dialog.close_button.setEnabled(True)
        self.message(detail)

    def cancel_occupancy_training(self) -> None:
        process = self.occupancy_training_process
        if process is None:
            return
        process.terminate()
        if not process.waitForFinished(3000):
            process.kill()
            process.waitForFinished(3000)
        if self.occupancy_training_process is process:
            self._complete_occupancy_training(
                "Occupancy AI retraining was cancelled; the previous model "
                "was preserved."
            )

    @property
    def hand_ai_test_active(self) -> bool:
        return (
            self.hand_ai_model is not None
            and self.hand_ai_action is not None
            and self.hand_ai_action.isChecked()
        )

    def retrain_hand_ai(self) -> None:
        if self.collecting:
            self.message(
                "Stop vision-data collection before retraining Hand AI."
            )
            return
        if self.occupancy_ai_test_active:
            self.message(
                "Disable the Occupancy AI live test before retraining Hand AI."
            )
            return
        if self.occupancy_training_process is not None:
            self.message("Wait for Occupancy AI retraining to finish.")
            return
        if self.piece_colour_training_process is not None:
            self.message("Wait for Piece Colour AI retraining to finish.")
            return
        if self.hand_training_process is not None:
            self.message("Hand AI retraining is already running.")
            if self.hand_training_dialog is not None:
                self.hand_training_dialog.show()
                self.hand_training_dialog.raise_()
            return

        dialog = OccupancyTrainingDialog(self.window)
        dialog.setWindowTitle("Retrain Hand AI")
        dialog.status.setText("Preparing Hand AI training...")
        process = QProcess(self)
        process.setWorkingDirectory(
            str(Path(__file__).resolve().parents[2])
        )
        process.setProcessChannelMode(
            QProcess.ProcessChannelMode.MergedChannels
        )
        process.readyReadStandardOutput.connect(
            self._read_hand_training_output
        )
        process.started.connect(self._hand_training_started)
        process.errorOccurred.connect(self._hand_training_error)
        process.finished.connect(self._hand_training_finished)
        self.hand_training_dialog = dialog
        self.hand_training_process = process
        if self.hand_training_action is not None:
            self.hand_training_action.setEnabled(False)
        dialog.show()
        process.start(
            sys.executable,
            ["-u", "-m", "scripts.train_hand_detector"],
        )
        self.message("Starting Hand AI retraining...")

    def _hand_training_started(self) -> None:
        if self.hand_training_dialog is not None:
            self.hand_training_dialog.status.setText(
                "Training Hand AI. The current model remains active until "
                "export succeeds."
            )

    def _read_hand_training_output(self) -> None:
        process = self.hand_training_process
        dialog = self.hand_training_dialog
        if process is None or dialog is None:
            return
        text = bytes(process.readAllStandardOutput()).decode(
            "utf-8",
            errors="replace",
        )
        dialog.append_output(text)

    def _hand_training_error(
        self,
        error: QProcess.ProcessError,
    ) -> None:
        process = self.hand_training_process
        dialog = self.hand_training_dialog
        if process is None or dialog is None:
            return
        message = f"Hand AI trainer process error: {process.errorString()}"
        dialog.append_output(f"\n{message}\n")
        if error == QProcess.ProcessError.FailedToStart:
            self._complete_hand_training(message)

    def _hand_training_finished(
        self,
        exit_code: int,
        exit_status: QProcess.ExitStatus,
    ) -> None:
        self._read_hand_training_output()
        detail = (
            "Hand AI retraining completed successfully. The new model will "
            "load when the percentage test is next enabled."
            if (
                exit_status == QProcess.ExitStatus.NormalExit
                and exit_code == 0
            )
            else (
                "Hand AI retraining failed "
                f"(exit code {exit_code}); the previous model was preserved."
            )
        )
        self._complete_hand_training(detail)

    def _complete_hand_training(self, detail: str) -> None:
        process = self.hand_training_process
        self.hand_training_process = None
        if process is not None:
            process.deleteLater()
        if self.hand_training_action is not None:
            self.hand_training_action.setEnabled(True)
        if self.hand_training_dialog is not None:
            self.hand_training_dialog.status.setText(detail)
            self.hand_training_dialog.close_button.setEnabled(True)
        self.message(detail)

    def cancel_hand_training(self) -> None:
        process = self.hand_training_process
        if process is None:
            return
        process.terminate()
        if not process.waitForFinished(3000):
            process.kill()
            process.waitForFinished(3000)
        if self.hand_training_process is process:
            self._complete_hand_training(
                "Hand AI retraining was cancelled; the previous model was "
                "preserved."
            )

    def retrain_piece_colour_ai(self) -> None:
        if self.collecting:
            self.message(
                "Stop vision-data collection before retraining Piece Colour AI."
            )
            return
        if self.hand_ai_test_active:
            self.message(
                "Disable the Hand AI percentage test before retraining "
                "Piece Colour AI."
            )
            return
        if self.occupancy_ai_test_active:
            self.message(
                "Disable the Occupancy AI live test before retraining "
                "Piece Colour AI."
            )
            return
        if self.occupancy_training_process is not None:
            self.message("Wait for Occupancy AI retraining to finish.")
            return
        if self.hand_training_process is not None:
            self.message("Wait for Hand AI retraining to finish.")
            return
        if self.piece_colour_training_process is not None:
            self.message("Piece Colour AI retraining is already running.")
            if self.piece_colour_training_dialog is not None:
                self.piece_colour_training_dialog.show()
                self.piece_colour_training_dialog.raise_()
            return

        dialog = OccupancyTrainingDialog(self.window)
        dialog.setWindowTitle("Retrain Piece Colour AI")
        dialog.status.setText("Preparing Piece Colour AI training...")
        process = QProcess(self)
        process.setWorkingDirectory(
            str(Path(__file__).resolve().parents[2])
        )
        process.setProcessChannelMode(
            QProcess.ProcessChannelMode.MergedChannels
        )
        process.readyReadStandardOutput.connect(
            self._read_piece_colour_training_output
        )
        process.started.connect(self._piece_colour_training_started)
        process.errorOccurred.connect(self._piece_colour_training_error)
        process.finished.connect(self._piece_colour_training_finished)
        self.piece_colour_training_dialog = dialog
        self.piece_colour_training_process = process
        if self.piece_colour_training_action is not None:
            self.piece_colour_training_action.setEnabled(False)
        dialog.show()
        process.start(
            sys.executable,
            ["-u", "-m", "scripts.train_piece_colour_detector"],
        )
        self.message("Starting Piece Colour AI retraining...")

    def _piece_colour_training_started(self) -> None:
        if self.piece_colour_training_dialog is not None:
            self.piece_colour_training_dialog.status.setText(
                "Training Piece Colour AI. The current model remains active "
                "until export succeeds."
            )

    def _read_piece_colour_training_output(self) -> None:
        process = self.piece_colour_training_process
        dialog = self.piece_colour_training_dialog
        if process is None or dialog is None:
            return
        text = bytes(process.readAllStandardOutput()).decode(
            "utf-8",
            errors="replace",
        )
        dialog.append_output(text)

    def _piece_colour_training_error(
        self,
        error: QProcess.ProcessError,
    ) -> None:
        process = self.piece_colour_training_process
        dialog = self.piece_colour_training_dialog
        if process is None or dialog is None:
            return
        message = (
            "Piece Colour AI trainer process error: "
            f"{process.errorString()}"
        )
        dialog.append_output(f"\n{message}\n")
        if error == QProcess.ProcessError.FailedToStart:
            self._complete_piece_colour_training(message)

    def _piece_colour_training_finished(
        self,
        exit_code: int,
        exit_status: QProcess.ExitStatus,
    ) -> None:
        self._read_piece_colour_training_output()
        detail = (
            "Piece Colour AI retraining completed successfully. The new model "
            "will load when Piece Colour AI is next needed."
            if (
                exit_status == QProcess.ExitStatus.NormalExit
                and exit_code == 0
            )
            else (
                "Piece Colour AI retraining failed "
                f"(exit code {exit_code}); the previous model was preserved."
            )
        )
        self._complete_piece_colour_training(detail)

    def _complete_piece_colour_training(self, detail: str) -> None:
        process = self.piece_colour_training_process
        self.piece_colour_training_process = None
        if process is not None:
            process.deleteLater()
        if self.piece_colour_training_action is not None:
            self.piece_colour_training_action.setEnabled(True)
        if self.piece_colour_training_dialog is not None:
            self.piece_colour_training_dialog.status.setText(detail)
            self.piece_colour_training_dialog.close_button.setEnabled(True)
        self.message(detail)

    def cancel_piece_colour_training(self) -> None:
        process = self.piece_colour_training_process
        if process is None:
            return
        process.terminate()
        if not process.waitForFinished(3000):
            process.kill()
            process.waitForFinished(3000)
        if self.piece_colour_training_process is process:
            self._complete_piece_colour_training(
                "Piece Colour AI retraining was cancelled; the previous model "
                "was preserved."
            )

    def live_source(self) -> tuple[ImageArray, FloatArray] | None:
        window = self.window
        if (
            window._latest_frame is None or window._calibration_result is None
            or not window._camera_geometry_ready or window._calibrator.active
        ):
            return None
        return window._latest_frame, window._calibration_result.mapping.camera_grid

    @property
    def occupancy_ai_test_active(self) -> bool:
        return (
            self.occupancy_ai_model is not None
            and self.occupancy_ai_action is not None
            and self.occupancy_ai_action.isChecked()
        )

    @property
    def candidate_collection_active(self) -> bool:
        return (
            self.collecting
            and self.collection_target == "candidates"
            and self.collector is not None
            and self.collector.active
            and self.occupancy_ai_model is not None
            and self.piece_colour_ai_model is not None
        )

    @property
    def move_collection_active(self) -> bool:
        return (
            self.collecting
            and self.collection_target in ("piece", "both")
            and self.collector is not None
            and self.collector.active
        )

    def start_writer(self, quota: int) -> bool:
        if self.dataset is None:
            self.message("Select a dataset first.")
            return False
        if self.collector is not None and not self.collector.closed.is_set():
            self.message("The previous writer is still running.")
            return False
        control = Path(QStandardPaths.writableLocation(
            QStandardPaths.StandardLocation.AppLocalDataLocation
        )) / "vision-control"
        try:
            self.collector = VisionCollector(
                self.dataset,
                quota,
                control,
                phase=1,
                setup_id="default",
            )
        except COLLECTION_ERRORS as error:
            self.message(f"Could not start collection: {error}")
            return False
        self.collectors.append(self.collector)
        self.timer.start()
        return True

    def start_hand_writer(self, quota: int) -> bool:
        if self.hand_dataset is None:
            self.message("Select a hand dataset first.")
            return False
        if (
            self.hand_collector is not None
            and not self.hand_collector.closed.is_set()
        ):
            self.message("The previous hand writer is still running.")
            return False
        control = Path(QStandardPaths.writableLocation(
            QStandardPaths.StandardLocation.AppLocalDataLocation
        )) / "vision-control"
        try:
            self.hand_collector = VisionCollector(
                self.hand_dataset,
                quota,
                control,
                phase=1,
                setup_id="default",
            )
        except COLLECTION_ERRORS as error:
            self.message(f"Could not start hand collection: {error}")
            return False
        self.collectors.append(self.hand_collector)
        self.timer.start()
        return True

    def start(
        self,
        quota: int,
        hand_quota: int | None = None,
        *,
        target: Literal[
            "hand", "piece", "both", "candidates",
        ] = "both",
    ) -> None:
        if self.live_source() is None:
            self.message("Live collection requires a verified camera grid; use recorded demos without hardware.")
            return
        if (
            self.collector is not None
            and not self.collector.closed.is_set()
        ) or (
            self.hand_collector is not None
            and not self.hand_collector.closed.is_set()
        ):
            self.message("Pause the current writer and wait before restarting.")
            return
        if (
            target in ("piece", "both", "candidates")
            and self.occupancy_ai_test_active
        ):
            if self.occupancy_ai_action is not None:
                self.occupancy_ai_action.setChecked(False)
            self.message(
                "Occupancy AI live test disabled; preparing a clean "
                "piece-recording frame."
            )
            QTimer.singleShot(
                _OCCUPANCY_AI_SETTLE_MS,
                lambda: self.start(
                    quota,
                    hand_quota,
                    target=target,
                ),
            )
            return
        if (
            target in ("piece", "both", "candidates")
            and not self._prepare_piece_orientation()
        ):
            return
        if target == "candidates" and not self._prepare_candidate_collection():
            return
        piece_started = (
            target in ("piece", "both", "candidates")
            and self.start_writer(quota)
        )
        hand_started = (
            target in ("hand", "both")
            and self.start_hand_writer(hand_quota or quota)
        )
        if target == "candidates" and not piece_started:
            self.occupancy_ai_model = None
            self.piece_colour_ai_model = None
            self.candidate_previous_descriptors = None
            self.candidate_seen_descriptors = []
        if piece_started or hand_started:
            self.collecting = True
            self.collection_target = target
            self.last_hand = None
            if hand_started:
                self.capture_hand_training_frame()
                self.hand_capture_timer.start()
            if (
                target == "hand" and hand_started
                or target in ("piece", "candidates") and piece_started
                or target == "both" and piece_started and hand_started
            ):
                if target == "hand":
                    self.message(
                        "Hand collection ON. Game mode is unchanged."
                    )
                elif target == "piece":
                    self.message(
                        "Piece collection ON. Accepted ordinary moves will "
                        "record their source and destination."
                    )
                elif target == "candidates":
                    self.message(
                        "Interesting piece candidates ON. Up to eight "
                        "squares will be retained after each hand departure."
                    )
                else:
                    self.message(
                        "Hand and piece collection ON. Accepted ordinary "
                        "moves will record their source and destination."
                    )

    def pause(self) -> None:
        self.collecting = False
        self.hand_capture_timer.stop()
        self.pending_submission = None
        self.recording_light_square_parity = None
        self.collection_target = None
        self.candidate_generation += 1
        self.candidate_hand_present = False
        self.candidate_clear_frame = None
        self.candidate_previous_descriptors = None
        self.candidate_seen_descriptors = []
        self.occupancy_ai_model = None
        self.piece_colour_ai_model = None
        for collector in (self.collector, self.hand_collector):
            if collector is not None:
                collector.close()
        self.message("Collection OFF. Unconfirmed positions and queued captures are discarded.")

    def poll(self) -> None:
        if self.collector is None and self.hand_collector is None:
            return
        received_message = False
        for collector in self.collectors:
            while True:
                try:
                    self.message(collector.messages.get_nowait())
                    received_message = True
                except Empty:
                    break
        if received_message and self.dialog is not None:
            self.dialog.refresh_latest_review()
        active_collectors = [
            collector
            for collector in (self.collector, self.hand_collector)
            if collector is not None and collector.active
        ]
        if not active_collectors:
            self.collecting = False
            self.hand_capture_timer.stop()
            self.pending_submission = None
            self.collection_target = None
            self.candidate_generation += 1
            self.candidate_hand_present = False
            self.candidate_clear_frame = None
            self.candidate_previous_descriptors = None
            self.candidate_seen_descriptors = []
            self.occupancy_ai_model = None
            self.piece_colour_ai_model = None
            if self.dialog is not None:
                self.dialog.update_recording_state()
        if all(collector.closed.is_set() for collector in self.collectors):
            self.timer.stop()
        if self.collecting and self.live_source() is None:
            self.pause()
            self.message("Collection paused: camera or verified grid unavailable.")
        if self.collecting:
            remote = self.window._latest_lichess_state
            finished = (
                remote.result != "*"
                if self.window._lichess_game_controller is not None
                and remote is not None
                else (
                    self.window._legal_game.status.is_game_over
                    if self.window._game_mode == "offline-game"
                    else False
                )
            )
            clock = self.window._offline_clock
            if (
                self.window._lichess_game_controller is None
                and self.window._game_mode == "offline-game"
                and self.window._offline_clock_enabled
            ):
                finished = finished or clock.snapshot().expired_player is not None
            if finished and not self.game_end_seen:
                for collector in (self.collector, self.hand_collector):
                    if collector is not None:
                        collector.end_game()
                self.pending_submission = None
            self.game_end_seen = finished

    def capture_hand_training_frame(self) -> None:
        if (
            not self.collecting
            or self.hand_collector is None
            or not self.hand_collector.active
        ):
            return
        source = self.live_source()
        if source is None:
            return
        frame, grid = source
        monitor = getattr(self.window, "_alignment_monitor", None)
        probability = self.hand_ai_probability
        edge_case = (
            probability is not None
            and self.hand_ai_model is not None
            and self.hand_ai_model.is_edge_case(
                probability,
                threshold=HAND_AI_DIAGNOSTIC_THRESHOLD,
            )
        )
        self.hand_collector.hand(HandCapture(
            frame.copy(),
            grid.copy(),
            False,
            uncertain=True,
            turns=getattr(self.window, "_board_quarter_turns", None),
            deduplicate=False,
            projector_state=str(getattr(monitor, "output_mode", "unknown")),
            model_probability=probability,
            edge_case_candidate=edge_case,
        ))

    def set_hand_ai_test_mode(self, enabled: bool) -> None:
        if not enabled:
            self.hand_ai_timer.stop()
            self.hand_ai_model = None
            self.hand_ai_probability = None
            self.window._projector_window.set_hand_ai_percentage(None)
            self.message("Hand AI percentage test OFF.")
            return
        try:
            self.hand_ai_model = HandAiModel()
        except ValueError as error:
            self.hand_ai_model = None
            if self.hand_ai_action is not None:
                self.hand_ai_action.blockSignals(True)
                self.hand_ai_action.setChecked(False)
                self.hand_ai_action.blockSignals(False)
            self.message(str(error))
            return
        self.hand_ai_probability = None
        self.hand_ai_timer.start()
        self.message(
            "Hand AI percentage test ON; gameplay decisions are unchanged."
        )

    def hand_ai_test_tick(self) -> None:
        model = self.hand_ai_model
        source = self.live_source()
        if model is None or source is None:
            return
        try:
            view = normalize_view(*source)
            image, valid = view.ring()
            probability = model.predict(image, valid)
        except COLLECTION_ERRORS as error:
            if self.hand_ai_action is not None:
                self.hand_ai_action.blockSignals(True)
                self.hand_ai_action.setChecked(False)
                self.hand_ai_action.blockSignals(False)
            self.set_hand_ai_test_mode(False)
            self.message(f"Hand AI percentage test stopped: {error}")
            return
        self.hand_ai_probability = probability
        percentage = min(100, max(0, int(probability * 100.0 + 0.5)))
        self.window._projector_window.set_hand_ai_percentage(
            percentage,
            crossing=probability >= HAND_AI_DIAGNOSTIC_THRESHOLD,
        )
        edge = (
            " edge-case candidate"
            if model.is_edge_case(
                probability,
                threshold=HAND_AI_DIAGNOSTIC_THRESHOLD,
            )
            else ""
        )
        self.window.statusBar().showMessage(
            f"Hand AI: {probability:.1%} crossing "
            f"(diagnostic threshold {HAND_AI_DIAGNOSTIC_THRESHOLD:.1%}){edge}"
        )

    def set_occupancy_ai_test_mode(self, enabled: bool) -> None:
        self.occupancy_ai_generation += 1
        generation = self.occupancy_ai_generation
        if not enabled:
            self.occupancy_ai_model = None
            self.piece_colour_ai_model = None
            self.occupancy_ai_clear_frame = None
            self._set_occupancy_ai_correction_capture(None)
            self._set_piece_colour_ai_correction_capture(None)
            self.occupancy_ai_hand_present = False
            self.window._projector_window.set_occupancy_ai_results(None)
            self._set_physical_occupancy_preview(None)
            self.window._alignment_monitor.set_paused(
                "Occupancy AI overlay blackout settling"
            )
            self.window._reference_move_tracker.reset_activity()
            QTimer.singleShot(
                1000,
                lambda: self._finish_occupancy_ai_blackout(generation),
            )
            self.message("Occupancy AI live test OFF.")
            return
        source = self.live_source()
        if (
            source is None
            or self.window._projector_window.output_mode != "black"
        ):
            self._fail_occupancy_ai_test(
                "Occupancy AI live test requires a calibrated clean board "
                "under normal illumination."
            )
            return
        if not self.window._open_projector():
            self._fail_occupancy_ai_test(
                "Occupancy AI live test requires a calibrated projector."
            )
            return
        try:
            self.occupancy_ai_model = OccupancyAiModel()
            self.piece_colour_ai_model = PieceColourAiModel()
        except COLLECTION_ERRORS as error:
            self._fail_occupancy_ai_test(str(error))
            return
        diagnostic_index = self.window._game_mode_selector.findData(
            "diagnostic"
        )
        if diagnostic_index < 0:
            self._fail_occupancy_ai_test(
                "Occupancy AI live test requires Board setup / diagnostic "
                "mode."
            )
            return
        self.occupancy_ai_hand_present = False
        self.window._game_mode_selector.setCurrentIndex(diagnostic_index)
        if self.window._game_mode != "diagnostic":
            self.window._activate_board_setup_mode()
        if self.hand_ai_action is not None:
            self.hand_ai_action.setChecked(False)
        self.window._alignment_monitor.set_paused(
            "Occupancy AI live test"
        )
        self.window._reference_move_tracker.reset_activity()
        self._start_occupancy_ai_clean_phase(source[0])
        QTimer.singleShot(
            _OCCUPANCY_AI_SETTLE_MS,
            lambda: self._capture_occupancy_ai_cycle(generation),
        )

    def occupancy_ai_hand_observation(self, crossing: bool) -> None:
        if not self.occupancy_ai_test_active:
            return
        if crossing:
            if self.occupancy_ai_hand_present:
                return
            self.occupancy_ai_hand_present = True
            self.occupancy_ai_generation += 1
            self.occupancy_ai_clear_frame = None
            self._set_occupancy_ai_correction_capture(None)
            self._set_piece_colour_ai_correction_capture(None)
            self.window._projector_window.set_occupancy_ai_results(None)
            self._set_physical_occupancy_preview(None)
            self.message(
                "Occupancy AI detected a hand; waiting for departure."
            )
            return
        if not self.occupancy_ai_hand_present:
            return
        self.occupancy_ai_hand_present = False
        source = self.live_source()
        if source is None:
            self._fail_occupancy_ai_test(
                "Occupancy AI live test stopped: no calibrated camera frame "
                "is available after hand departure."
            )
            return
        generation = self.occupancy_ai_generation
        self._start_occupancy_ai_clean_phase(source[0])
        QTimer.singleShot(
            _OCCUPANCY_AI_SETTLE_MS,
            lambda: self._capture_occupancy_ai_cycle(generation),
        )

    def candidate_hand_observation(self, crossing: bool) -> None:
        if not self.candidate_collection_active:
            return
        if crossing:
            if self.candidate_hand_present:
                return
            self.candidate_hand_present = True
            self.candidate_generation += 1
            self.candidate_clear_frame = None
            self.message(
                "Candidate collector detected a hand; waiting for departure."
            )
            return
        if not self.candidate_hand_present:
            return
        self.candidate_hand_present = False
        source = self.live_source()
        if source is None:
            self._fail_candidate_collection(
                "Interesting-square collection stopped: no calibrated "
                "camera frame is available after hand departure."
            )
            return
        generation = self.candidate_generation
        self.candidate_clear_frame = source[0]
        QTimer.singleShot(
            _OCCUPANCY_AI_SETTLE_MS,
            lambda: self._capture_interesting_candidates(generation),
        )

    def _prepare_candidate_collection(self) -> bool:
        source = self.live_source()
        if source is None:
            self.message(
                "Interesting-square collection requires a verified live "
                "camera frame."
            )
            return False
        try:
            self.occupancy_ai_model = OccupancyAiModel()
            self.piece_colour_ai_model = PieceColourAiModel()
            view = normalize_view(*source)
            descriptors = tuple(
                _candidate_descriptor(view.square(row, column)[0])
                for row in range(8)
                for column in range(8)
            )
            self.window._board_edge_hand_gate.capture_baseline(
                source[0],
                source[1],
            )
        except (ValueError, RuntimeError, cv2.error, OSError) as error:
            self.occupancy_ai_model = None
            self.piece_colour_ai_model = None
            self.message(
                f"Could not start interesting-square collection: {error}"
            )
            return False
        self.window._projector_window.set_occupancy_ai_results(None)
        self.window._projector_window.set_piece_colour_ai_results(None)
        self.window._alignment_monitor.set_black()
        self.candidate_generation += 1
        self.candidate_hand_present = False
        self.candidate_clear_frame = None
        self.candidate_previous_descriptors = descriptors
        self.candidate_seen_descriptors = []
        return True

    def _capture_interesting_candidates(self, generation: int) -> None:
        model = self.occupancy_ai_model
        colour_model = self.piece_colour_ai_model
        collector = self.collector
        source = self.live_source()
        if (
            generation != self.candidate_generation
            or not self.candidate_collection_active
            or model is None
            or colour_model is None
            or collector is None
        ):
            return
        if (
            source is None
            or self.window._alignment_monitor.output_mode != "black"
            or source[0] is self.candidate_clear_frame
        ):
            self._fail_candidate_collection(
                "Interesting-square collection stopped: no fresh clean "
                "black-board frame is available after hand departure."
            )
            return
        previous = self.candidate_previous_descriptors
        try:
            view = normalize_view(*source)
            model_inputs = [
                view.square(row, column)
                for row in range(8)
                for column in range(8)
            ]
            occupancy_probabilities = model.predict_batch(model_inputs)
            colour_probabilities = colour_model.predict_batch(model_inputs)
            descriptors = tuple(
                _candidate_descriptor(image)
                for image, _valid in model_inputs
            )
        except COLLECTION_ERRORS as error:
            self._fail_candidate_collection(
                f"Interesting-square inference failed: {error}"
            )
            return
        ranked: list[tuple[float, int, InterestingSquare]] = []
        for index, (
            occupancy_probability,
            colour_probability,
            descriptor,
        ) in enumerate(zip(
            occupancy_probabilities,
            colour_probabilities,
            descriptors,
            strict=True,
        )):
            change = (
                0.0
                if previous is None
                else float(np.mean(np.abs(
                    descriptor - previous[index]
                ))) / 255.0
            )
            novelty = (
                1.0
                if not self.candidate_seen_descriptors
                else min(
                    float(np.mean(np.abs(descriptor - seen))) / 255.0
                    for seen in self.candidate_seen_descriptors
                )
            )
            occupancy_uncertainty = 1.0 - min(
                1.0,
                abs(occupancy_probability - model.threshold)
                / max(model.threshold, 1.0 - model.threshold),
            )
            colour_uncertainty = max(
                0.0,
                1.0 - 2.0 * abs(colour_probability - 0.5),
            )
            uncertainty = max(
                occupancy_uncertainty,
                occupancy_probability * colour_uncertainty,
            )
            priority = min(
                1.0,
                0.40 * change
                + 0.35 * uncertainty
                + 0.25 * novelty,
            )
            if (
                novelty < 2.0 / 255.0
                and change < 2.0 / 255.0
            ):
                continue
            ranked.append((
                priority,
                index,
                InterestingSquare(
                    (index // 8, index % 8),
                    float(occupancy_probability),
                    float(colour_probability),
                    change,
                    uncertainty,
                    novelty,
                    priority,
                ),
            ))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        selected = ranked[:_INTERESTING_CANDIDATE_LIMIT]
        self.candidate_previous_descriptors = descriptors
        self.candidate_clear_frame = None
        for _priority, index, _candidate in selected:
            self.candidate_seen_descriptors.append(
                descriptors[index].copy()
            )
        try:
            self.window._board_edge_hand_gate.capture_baseline(
                source[0],
                source[1],
            )
        except (ValueError, RuntimeError, cv2.error) as error:
            self._fail_candidate_collection(
                f"Interesting-square hand baseline failed: {error}"
            )
            return
        if not selected:
            self.message(
                "No sufficiently changed or novel square candidates were "
                "retained after this hand departure."
            )
            return
        parity = self.recording_light_square_parity
        if parity not in (0, 1):
            self._fail_candidate_collection(
                "Interesting-square collection lost its square-colour parity."
            )
            return
        collector.interesting_squares(InterestingSquareCapture(
            source[0].copy(),
            source[1].copy(),
            self.window._board_quarter_turns,
            parity,
            int(getattr(self.window, "_board_illumination_percent", 20)),
            model.threshold,
            model.model_digest,
            colour_model.confidence_threshold,
            colour_model.model_digest,
            tuple(candidate for _priority, _index, candidate in selected),
        ))

    def _fail_candidate_collection(self, message: str) -> None:
        self.pause()
        self.message(message)

    def _start_occupancy_ai_clean_phase(
        self,
        current_frame: ImageArray,
    ) -> None:
        self.window._projector_window.set_occupancy_ai_results(None)
        self._set_physical_occupancy_preview(None)
        self.occupancy_ai_clear_frame = current_frame

    def _capture_occupancy_ai_cycle(self, generation: int) -> None:
        if (
            generation != self.occupancy_ai_generation
            or self.occupancy_ai_model is None
            or self.piece_colour_ai_model is None
            or self.occupancy_ai_action is None
            or not self.occupancy_ai_action.isChecked()
        ):
            return
        source = self.live_source()
        if (
            source is None
            or self.window._projector_window.output_mode != "black"
            or source[0] is self.occupancy_ai_clear_frame
        ):
            self._fail_occupancy_ai_test(
                "Occupancy AI live test stopped: no post-clear calibrated "
                "camera frame is available."
            )
            return
        try:
            self.window._board_edge_hand_gate.capture_baseline(
                source[0],
                source[1],
            )
        except (ValueError, RuntimeError, cv2.error) as error:
            self._fail_occupancy_ai_test(
                f"Occupancy AI hand detection unavailable: {error}"
            )
            return
        self.occupancy_ai_clear_frame = None
        model = self.occupancy_ai_model
        colour_model = self.piece_colour_ai_model
        try:
            view = normalize_view(*source)
            physical_squares = [
                (row, column)
                for row in range(8)
                for column in range(8)
            ]
            model_inputs = [
                view.square(row, column)
                for row, column in physical_squares
            ]
            probabilities = model.predict_batch(model_inputs)
            occupied_indexes = [
                index
                for index, probability in enumerate(probabilities)
                if probability >= model.threshold
            ]
            colour_probabilities = colour_model.predict_batch([
                model_inputs[index] for index in occupied_indexes
            ])
        except COLLECTION_ERRORS as error:
            self._fail_occupancy_ai_test(str(error))
            return
        results: list[tuple[int, int, int, bool]] = []
        occupied_count = 0
        for square, probability in zip(
            physical_squares,
            probabilities,
            strict=True,
        ):
            predicted = probability >= model.threshold
            occupied_count += predicted
            results.append((
                square[0],
                square[1],
                min(100, max(0, int(probability * 100.0 + 0.5))),
                predicted,
            ))
        self.window._projector_window.set_occupancy_ai_results(
            tuple(results)
        )
        self._set_physical_occupancy_preview(
            frozenset(
                square
                for square, probability in zip(
                    physical_squares,
                    probabilities,
                    strict=True,
                )
                if probability >= model.threshold
            )
        )
        colour_results: list[tuple[int, int, int, str]] = []
        all_colour_probabilities: list[float | None] = [None] * 64
        for index, probability in zip(
            occupied_indexes,
            colour_probabilities,
            strict=True,
        ):
            all_colour_probabilities[index] = probability
            row, column = physical_squares[index]
            colour_results.append((
                row,
                column,
                min(100, max(0, int(
                    max(probability, 1.0 - probability) * 100.0 + 0.5
                ))),
                colour_model.classify(probability),
            ))
        self.window._projector_window.set_piece_colour_ai_results(
            tuple(colour_results)
        )
        self._set_occupancy_ai_correction_capture(AiOccupancyCapture(
            source[0].copy(),
            source[1].copy(),
            tuple(float(value) for value in probabilities),
            model.threshold,
            model.model_digest,
            self.window._board_quarter_turns,
            int(getattr(self.window, "_board_illumination_percent", 20)),
        ))
        self._set_piece_colour_ai_correction_capture(PieceColourAiCapture(
            source[0].copy(),
            source[1].copy(),
            tuple(all_colour_probabilities),
            colour_model.confidence_threshold,
            colour_model.model_digest,
            self.window._board_quarter_turns,
            int(getattr(self.window, "_board_illumination_percent", 20)),
        ))
        self.message(
            f"Occupancy AI: {occupied_count}/64 occupied; "
            f"threshold {model.threshold:.1%}."
        )

    def _fail_occupancy_ai_test(self, message: str) -> None:
        self.occupancy_ai_generation += 1
        generation = self.occupancy_ai_generation
        self.occupancy_ai_model = None
        self.piece_colour_ai_model = None
        self.occupancy_ai_clear_frame = None
        self._set_occupancy_ai_correction_capture(None)
        self._set_piece_colour_ai_correction_capture(None)
        self.occupancy_ai_hand_present = False
        if self.occupancy_ai_action is not None:
            self.occupancy_ai_action.blockSignals(True)
            self.occupancy_ai_action.setChecked(False)
            self.occupancy_ai_action.blockSignals(False)
        self.window._projector_window.set_occupancy_ai_results(None)
        self._set_physical_occupancy_preview(None)
        self.window._alignment_monitor.set_paused(
            "Occupancy AI overlay blackout settling"
        )
        self.window._reference_move_tracker.reset_activity()
        QTimer.singleShot(
            1000,
            lambda: self._finish_occupancy_ai_blackout(generation),
        )
        self.message(message)

    def _set_physical_occupancy_preview(
        self,
        physical_squares: frozenset[tuple[int, int]] | None,
    ) -> None:
        if physical_squares is None:
            preview_position = self.window._piece_synchronizer.position
            occupied_ui = frozenset(preview_position)
        else:
            turns = self.window._board_quarter_turns
            occupied_ui = frozenset(
                rotate_square(row, column, -turns)
                for row, column in physical_squares
            )
            if occupied_ui == starting_occupied_squares():
                preview_position = standard_position()
            else:
                preview_position = {
                    square: piece
                    for square, piece
                    in self.window._piece_synchronizer.position.items()
                    if square in occupied_ui
                }
        self.window._board_widget.set_pieces(preview_position)
        self.window._board_widget.set_occupied_squares(occupied_ui)

    def _set_occupancy_ai_correction_capture(
        self,
        capture: AiOccupancyCapture | None,
    ) -> None:
        self.occupancy_ai_last_capture = capture
        if self.occupancy_ai_correction_action is not None:
            self.occupancy_ai_correction_action.setEnabled(capture is not None)

    def prompt_occupancy_ai_corrections(self) -> None:
        text, accepted = QInputDialog.getText(
            self.window,
            "Correct Occupancy AI squares",
            "Misclassified squares (for example: c4 f6, h2):",
        )
        if accepted:
            self.save_occupancy_ai_corrections(text)

    def save_occupancy_ai_corrections(self, text: str) -> None:
        capture = self.occupancy_ai_last_capture
        if capture is None:
            self.message(
                "No displayed Occupancy AI result is available to correct."
            )
            return
        tokens = [token for token in re.split(r"[\s,]+", text.strip()) if token]
        if not tokens:
            self.message("Enter at least one square, for example c4 f6.")
            return
        invalid = [
            token for token in tokens
            if re.fullmatch(r"[a-hA-H][1-8]", token) is None
        ]
        if invalid:
            self.message(
                "Invalid square name(s): " + ", ".join(invalid) + "."
            )
            return
        logical_squares = tuple(dict.fromkeys(
            (8 - int(token[1]), ord(token[0].lower()) - ord("a"))
            for token in tokens
        ))
        samples = ai_occupancy_correction_samples(
            capture,
            logical_squares,
            f"live-ai-correction-{uuid4().hex}",
        )
        try:
            self.dataset.save(
                samples,
                self._vision_dataset_quota_bytes(),
            )
        except COLLECTION_ERRORS as error:
            self.message(f"Could not save Occupancy AI correction: {error}")
            return
        if self.dialog is not None:
            self.dialog.refresh_latest_review()
        names = " ".join(
            chr(column + ord("a")) + str(8 - row)
            for row, column in logical_squares
        )
        self.message(
            f"Saved {len(samples)} unreviewed Occupancy AI correction(s): "
            f"{names}."
        )

    def _set_piece_colour_ai_correction_capture(
        self,
        capture: PieceColourAiCapture | None,
    ) -> None:
        self.piece_colour_ai_last_capture = capture
        if self.piece_colour_ai_correction_action is not None:
            self.piece_colour_ai_correction_action.setEnabled(
                capture is not None
            )

    def prompt_piece_colour_ai_corrections(self) -> None:
        white, accepted = QInputDialog.getText(
            self.window,
            "Correct Piece Colour AI squares",
            "White pieces (for example: c4 f6):",
        )
        if not accepted:
            return
        black, accepted = QInputDialog.getText(
            self.window,
            "Correct Piece Colour AI squares",
            "Black pieces (for example: a7 d5):",
        )
        if accepted:
            self.save_piece_colour_ai_corrections(white, black)

    @staticmethod
    def _parse_square_list(text: str) -> tuple[tuple[int, int], ...]:
        tokens = [token for token in re.split(r"[\s,]+", text.strip()) if token]
        invalid = [
            token for token in tokens
            if re.fullmatch(r"[a-hA-H][1-8]", token) is None
        ]
        if invalid:
            raise ValueError(
                "Invalid square name(s): " + ", ".join(invalid) + "."
            )
        return tuple(dict.fromkeys(
            (8 - int(token[1]), ord(token[0].lower()) - ord("a"))
            for token in tokens
        ))

    def save_piece_colour_ai_corrections(
        self,
        white_text: str,
        black_text: str,
    ) -> None:
        capture = self.piece_colour_ai_last_capture
        if capture is None:
            self.message(
                "No displayed Piece Colour AI result is available to correct."
            )
            return
        try:
            white = self._parse_square_list(white_text)
            black = self._parse_square_list(black_text)
        except ValueError as error:
            self.message(str(error))
            return
        if not white and not black:
            self.message("Enter at least one White or Black piece square.")
            return
        overlap = set(white) & set(black)
        if overlap:
            names = " ".join(
                chr(column + ord("a")) + str(8 - row)
                for row, column in sorted(overlap)
            )
            self.message(
                f"Squares cannot be both White and Black: {names}."
            )
            return
        colours = {
            **{square: "white" for square in white},
            **{square: "black" for square in black},
        }
        try:
            samples = piece_colour_correction_samples(
                capture,
                colours,
                f"live-piece-colour-correction-{uuid4().hex}",
            )
            self.dataset.save(
                samples,
                self._vision_dataset_quota_bytes(),
            )
        except COLLECTION_ERRORS as error:
            self.message(f"Could not save Piece Colour AI correction: {error}")
            return
        if self.dialog is not None:
            self.dialog.refresh_latest_review()
        self.message(
            f"Saved {len(samples)} unreviewed Piece Colour AI correction(s)."
        )

    def _vision_dataset_quota_bytes(self) -> int:
        raw_quota = self.settings.value(
            f"{_VISION_DIALOG_SETTINGS_PREFIX}/quotaGb",
            20,
        )
        try:
            quota_gb = int(raw_quota) if isinstance(
                raw_quota,
                (int, str),
            ) else 20
        except (TypeError, ValueError):
            quota_gb = 20
        if not 1 <= quota_gb <= 800:
            quota_gb = 20
        return quota_gb * 1_000_000_000

    def _finish_occupancy_ai_blackout(self, generation: int) -> None:
        if (
            generation != self.occupancy_ai_generation
            or (
                self.occupancy_ai_action is not None
                and self.occupancy_ai_action.isChecked()
            )
        ):
            return
        self.window._alignment_monitor.set_black()
        self.window._reference_move_tracker.reset_activity()

    def snapshot(
        self,
        previous: Position,
        position: Position,
        *,
        finished: bool = False,
    ) -> Capture | None:
        source = self.live_source()
        if not self.collecting or self.collector is None or source is None:
            return None
        if self.window._alignment_monitor.output_mode != "black":
            self.invalidate(
                "Accepted capture is not a black-board observation."
            )
            return None
        if self.recording_light_square_parity not in (0, 1):
            self.invalidate("Piece-recording square orientation is unresolved.")
            return None
        frame, grid = source
        controller = self.window._lichess_game_controller
        if controller is not None:
            game_key = hashlib.sha256(controller.game_id.encode()).hexdigest()
        elif self.window._game_mode == "offline-game":
            game_key = f"offline-{id(self.window._legal_game)}"
        else:
            game_key = f"diagnostic-{id(self.window._piece_synchronizer)}"
        return Capture(
            frame.copy(),
            grid.copy(),
            dict(position),
            dict(previous),
            self.window._board_quarter_turns,
            game_key,
            uuid4().hex,
            finished,
            projector_state=str(self.window._alignment_monitor.output_mode),
            board_illumination_percent=int(
                getattr(self.window, "_board_illumination_percent", 20)
            ),
            light_square_parity=self.recording_light_square_parity,
        )

    def _prepare_piece_orientation(self) -> bool:
        source = self.live_source()
        if source is None:
            self.message(
                "Piece recording requires a verified live camera frame."
            )
            return False
        frame, grid = source
        try:
            light_square_parity = detect_board_orientation(
                np.asarray(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                    dtype=np.uint8,
                ),
                grid,
            )
        except (CalibrationError, ValueError, cv2.error) as error:
            self.message(
                f"Could not determine visible square colours: {error}"
            )
            return False
        orientation_choices = (
            (
                ("White at bottom (0° grid mapping)", 0),
                ("White at top (180° grid mapping)", 2),
            )
            if light_square_parity == 0
            else (
                ("White at left in camera view (90° grid mapping)", 1),
                ("White at right in camera view (270° grid mapping)", 3),
            )
        )
        choices = tuple(label for label, _turns in orientation_choices)
        current = next(
            (
                index
                for index, (_label, turns) in enumerate(orientation_choices)
                if turns == self.window._board_quarter_turns
            ),
            0,
        )
        selected, accepted = QInputDialog.getItem(
            self.window,
            "Piece-recording orientation",
            "Choose the physical White side:",
            choices,
            current,
            False,
        )
        if not accepted:
            self.message("Piece recording cancelled: orientation not selected.")
            return False
        turns = dict(orientation_choices)[selected]
        try:
            self.window._set_piece_recording_orientation(turns)
        except (OSError, ValueError) as error:
            self.message(f"Could not set piece-recording orientation: {error}")
            return False
        self.recording_light_square_parity = light_square_parity
        return True

    def invalidate(self, reason: str) -> None:
        self.pending_submission = None
        self.last_hand = None
        if self.collector is not None:
            self.collector.invalidate(reason)
        if self.hand_collector is not None:
            self.hand_collector.end_game()
        if self.collector is not None or self.hand_collector is not None:
            self.timer.start()


def install_vision_tools(
    window: "CameraWindow",
    diagnostics_menu: QMenu | None = None,
) -> VisionTools:
    tools = VisionTools(window)
    if diagnostics_menu is not None:
        tools.hand_ai_action = diagnostics_menu.addAction(
            "Hand AI percentage test"
        )
        tools.hand_ai_action.setCheckable(True)
        tools.hand_ai_action.toggled.connect(tools.set_hand_ai_test_mode)
        tools.occupancy_ai_action = diagnostics_menu.addAction(
            "Occupancy AI live test"
        )
        tools.occupancy_ai_action.setCheckable(True)
        tools.occupancy_ai_action.toggled.connect(
            tools.set_occupancy_ai_test_mode
        )
        tools.occupancy_ai_correction_action = diagnostics_menu.addAction(
            "Correct Occupancy AI squares..."
        )
        tools.occupancy_ai_correction_action.setEnabled(False)
        tools.occupancy_ai_correction_action.triggered.connect(
            tools.prompt_occupancy_ai_corrections
        )
        tools.piece_colour_ai_correction_action = diagnostics_menu.addAction(
            "Correct Piece Colour AI squares..."
        )
        tools.piece_colour_ai_correction_action.setEnabled(False)
        tools.piece_colour_ai_correction_action.triggered.connect(
            tools.prompt_piece_colour_ai_corrections
        )
        tools.occupancy_training_action = diagnostics_menu.addAction(
            "Retrain Occupancy AI..."
        )
        tools.occupancy_training_action.triggered.connect(
            tools.retrain_occupancy_ai
        )
        tools.piece_colour_training_action = diagnostics_menu.addAction(
            "Retrain Piece Colour AI..."
        )
        tools.piece_colour_training_action.triggered.connect(
            tools.retrain_piece_colour_ai
        )
        tools.hand_training_action = diagnostics_menu.addAction(
            "Retrain Hand AI..."
        )
        tools.hand_training_action.triggered.connect(
            tools.retrain_hand_ai
        )
    menu = window.menuBar().addMenu("&Tools")
    menu.addAction("Vision data...").triggered.connect(tools.show)
    return tools


def vision_discontinuity(window: "CameraWindow", reason: str) -> None:
    tools = getattr(window, "_vision_tools", None)
    if tools is not None and tools.collecting:
        tools.invalidate(reason)


def vision_submission(
    window: "CameraWindow",
    previous: Position,
    position: Position,
) -> None:
    tools = getattr(window, "_vision_tools", None)
    if tools is not None and tools.move_collection_active:
        tools.pending_submission = tools.snapshot(previous, position)


def vision_move_accepted(
    window: "CameraWindow",
    previous: Position,
    position: Position,
    *,
    submission: bool = False,
    finished: bool = False,
) -> None:
    tools = getattr(window, "_vision_tools", None)
    if (
        tools is None
        or not tools.move_collection_active
        or tools.collector is None
    ):
        return
    capture = (
        tools.pending_submission
        if submission
        else tools.snapshot(previous, position, finished=finished)
    )
    tools.pending_submission = None
    if capture is not None:
        tools.collector.accepted(replace(capture, finished=finished))
        tools.last_hand = None


def vision_move_rejected(window: "CameraWindow") -> None:
    tools = getattr(window, "_vision_tools", None)
    if tools is not None and tools.move_collection_active:
        tools.pending_submission = None


def vision_occupancy_correction_capture(
    window: "CameraWindow",
    capture: AiOccupancyCapture | None,
) -> None:
    tools = getattr(window, "_vision_tools", None)
    setter = getattr(tools, "_set_occupancy_ai_correction_capture", None)
    if (
        setter is not None
        and not getattr(tools, "occupancy_ai_test_active", False)
    ):
        setter(capture)


def vision_hand_observation(
    window: "CameraWindow", crossing: bool,
) -> None:
    tools = getattr(window, "_vision_tools", None)
    if (
        tools is None
        or not tools.collecting
        or tools.hand_collector is None
        or not tools.hand_collector.active
    ):
        return
    source = tools.live_source()
    if source is None or window._alignment_monitor.output_mode != "black":
        return
    frame, grid = source
    tools.hand_collector.hand(
        HandCapture(
            frame.copy(),
            grid.copy(),
            crossing,
            turns=window._board_quarter_turns,
            projector_state=str(window._alignment_monitor.output_mode),
        )
    )


def close_vision_tools(window: "CameraWindow") -> None:
    tools = getattr(window, "_vision_tools", None)
    if tools is not None:
        tools.set_hand_ai_test_mode(False)
        tools.cancel_piece_colour_training()
        tools.cancel_hand_training()
        tools.cancel_occupancy_training()
        tools.pause()
        for collector in tools.collectors:
            collector.close()
