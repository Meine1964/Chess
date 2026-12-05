"""Modeless vision tools and optional, one-way gameplay notifications."""

import hashlib
import json
from datetime import datetime
from dataclasses import replace
from pathlib import Path
from queue import Empty
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

import cv2
import numpy as np
from PySide6.QtCore import QObject, QSettings, QStandardPaths, QTimer, Qt
from PySide6.QtGui import QImage, QKeySequence, QPixmap, QResizeEvent, QShortcut
from PySide6.QtWidgets import (
    QComboBox, QDialog, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout,
    QLabel, QMessageBox,
    QPlainTextEdit,
    QPushButton, QScrollBar, QSizePolicy, QSpinBox, QVBoxLayout, QWidget,
)

from .board_detector import FloatArray, ImageArray
from .chess_position import Position
from .chessboard_widget import rotate_square
from .vision_collection import (
    COLLECTION_ERRORS, Capture, HandCapture, VisionCollector,
)
from .vision_data import (
    BOARD_ORIENTATIONS, LABELS, PIECE_COLOURS, PIECE_TYPES, SQUARE_COLOURS,
    SquareInputField, StoredSample, VisionDataset,
    display_quarter_turns, normalize_view, ring_coverage,
)

if TYPE_CHECKING:
    from .camera_app import CameraWindow


_VISION_DATA_ROOT = Path(__file__).resolve().parents[2] / "vision-data"
_LABEL_DISPLAY: dict[str, tuple[str, ...]] = {
    "occupancy": ("empty", "occupied", "unknown"),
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
        self.kind.currentIndexChanged.connect(self.reload)
        toolbar.addWidget(self.kind)
        self.date_filter = QComboBox()
        self.date_filter.addItems(["Today", "All dates"])
        self.date_filter.currentIndexChanged.connect(self.reload)
        toolbar.addWidget(self.date_filter)
        self.label_filter = QComboBox()
        self.label_filter.addItems(["Unlabelled", "All labels"])
        self.label_filter.currentIndexChanged.connect(self.reload)
        toolbar.addWidget(self.label_filter)
        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.clicked.connect(self.reload)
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
            self.label_filter.setCurrentIndex(1)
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
        self.piece_colour.activated.connect(lambda: self.save_labels("piece"))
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
        self.discard_button = QPushButton("Discard observation")
        self.discard_button.setToolTip("Delete this observation (Delete).")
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
            ("1", lambda: self.set_label(0)),
            ("2", lambda: self.set_label(1)),
            ("3", lambda: self.set_label(2)),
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
            self.reload()
        except COLLECTION_ERRORS as error:
            self.status.setText(f"Could not open dataset: {error}")
            return
    def reload(self) -> None:
        try:
            self.records = [] if self.dataset is None else self.dataset.records()
            selected = ("", "occupancy", "hand")[self.kind.currentIndex()]
            if selected:
                self.records = [item for item in self.records if item.kind == selected]
            if self.date_filter.currentIndex() == 0:
                today = datetime.now().astimezone().date()
                self.records = [
                    item
                    for item in self.records
                    if datetime.fromisoformat(item.created_at)
                    .astimezone()
                    .date()
                    == today
                ]
            if self.label_filter.currentIndex() == 0:
                self.records = [
                    item for item in self.records if not item.reviewed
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
        self.before_panel.setVisible(False)
        self.input_group.setVisible(square_example)
        self.piece_colour.setEnabled(square_example)
        self.piece_type.setEnabled(square_example)
        self.square_colour.setEnabled(square_example)
        self.input_form.setRowVisible(self.square_colour, square_example)
        self.output_form.setRowVisible(self.piece_colour, square_example)
        self.output_form.setRowVisible(self.piece_type, square_example)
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
                "White at bottom" if turns is not None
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
            self.status.setText(
                (review_problem + "\n" if review_problem else "")
                + "Label selections save immediately without advancing. "
                "Shortcuts 1/2/3 save the primary label and show the next image."
            )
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
            self.reload()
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
            if field == "piece" and colour is not None and colour != "none":
                self.occupied_colour = colour
            if field == "type" and piece_type is not None and piece_type != "none":
                self.occupied_piece_type = piece_type
            previous_sample_id = item.sample_id
            self.reload()
            if (
                advance
                and self.current() is not None
                and self.current().sample_id == previous_sample_id
            ):
                self.navigate(1)
        except COLLECTION_ERRORS as error:
            self.display()
            self.status.setText(f"Could not save label: {error}. Stored labels restored.")

    def discard(self) -> None:
        item = self.current()
        if item is None or self.dataset is None:
            return
        try:
            self.dataset.discard(sample_id=item.sample_id, reason="reviewer-discard")
            self.reload()
        except COLLECTION_ERRORS as error:
            self.status.setText(f"Could not discard example: {error}")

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
        self.collection_target.addItems(
            ["Hand detection", "Piece detection", "Both"]
        )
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
        self.update_recording_state()

        self.preview_timer = QTimer(self)
        self.preview_timer.setInterval(1000)
        self.preview_timer.timeout.connect(self.refresh_latest_review)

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
        target = ("hand", "piece", "both")[
            self.collection_target.currentIndex()
        ]
        self.tools.start(
            self.quota.value() * 1_000_000_000,
            self.quota.value() * 1_000_000_000,
            target=target,
        )
        self.update_recording_state()

    def update_recording_state(self) -> None:
        if self.tools.collecting:
            self.recording_button.setText("Stop recording")
            self.recording_button.setStyleSheet(
                "QPushButton { background: #b71c1c; color: white; font-weight: bold; }"
            )
        else:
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
        self.last_hand: tuple[bool, bool, bool] | None = None
        self.game_end_seen = False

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

    def live_source(self) -> tuple[ImageArray, FloatArray] | None:
        window = self.window
        if (
            window._latest_frame is None or window._calibration_result is None
            or not window._camera_geometry_ready or window._calibrator.active
        ):
            return None
        return window._latest_frame, window._calibration_result.mapping.camera_grid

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
        target: Literal["hand", "piece", "both"] = "both",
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
        piece_started = (
            target in ("piece", "both") and self.start_writer(quota)
        )
        hand_started = (
            target in ("hand", "both")
            and self.start_hand_writer(hand_quota or quota)
        )
        if piece_started or hand_started:
            self.collecting = True
            self.last_hand = None
            if hand_started:
                self.capture_hand_training_frame()
                self.hand_capture_timer.start()
            if (
                (target == "hand" or piece_started)
                and (target == "piece" or hand_started)
            ):
                self.message(
                    "Collection ON. Gameplay decisions are unchanged."
                )

    def pause(self) -> None:
        self.collecting = False
        self.hand_capture_timer.stop()
        self.pending_submission = None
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
        self.hand_collector.hand(HandCapture(
            frame.copy(),
            grid.copy(),
            False,
            uncertain=True,
            turns=getattr(self.window, "_board_quarter_turns", None),
            deduplicate=False,
            projector_state=str(getattr(monitor, "output_mode", "unknown")),
        ))

    def snapshot(
        self, previous: Position, position: Position, *, finished: bool = False,
    ) -> Capture | None:
        source = self.live_source()
        if not self.collecting or self.collector is None or source is None:
            return None
        if self.window._alignment_monitor.output_mode != "black":
            self.invalidate("Accepted capture is not a black-board observation.")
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
            frame.copy(), grid.copy(), dict(position), dict(previous),
            self.window._board_quarter_turns, game_key, uuid4().hex, finished,
        )

    def invalidate(self, reason: str) -> None:
        self.pending_submission = None
        self.last_hand = None
        if self.collector is not None:
            self.collector.invalidate(reason)
        if self.hand_collector is not None:
            self.hand_collector.end_game()
        if self.collector is not None or self.hand_collector is not None:
            self.timer.start()


def install_vision_tools(window: "CameraWindow") -> VisionTools:
    tools = VisionTools(window)
    menu = window.menuBar().addMenu("&Tools")
    menu.addAction("Vision data...").triggered.connect(tools.show)
    return tools


def vision_discontinuity(window: "CameraWindow", reason: str) -> None:
    tools = getattr(window, "_vision_tools", None)
    if tools is not None:
        tools.invalidate(reason)


def vision_submission(
    window: "CameraWindow", previous: Position, position: Position,
) -> None:
    tools = getattr(window, "_vision_tools", None)
    if tools is not None and tools.collecting:
        tools.pending_submission = tools.snapshot(previous, position)


def vision_move_accepted(
    window: "CameraWindow", previous: Position, position: Position,
    *, submission: bool = False, finished: bool = False,
) -> None:
    tools = getattr(window, "_vision_tools", None)
    if tools is None or not tools.collecting or tools.collector is None:
        return
    capture = (
        tools.pending_submission if submission
        else tools.snapshot(previous, position, finished=finished)
    )
    tools.pending_submission = None
    if capture is not None:
        tools.collector.accepted(replace(capture, finished=finished))
        tools.last_hand = None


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
        tools.pause()
        for collector in tools.collectors:
            collector.close()
