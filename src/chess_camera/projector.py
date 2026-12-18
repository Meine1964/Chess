from dataclasses import dataclass
from typing import Literal, cast

import cv2
import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QImage,
    QPaintEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
    QScreen,
    QTransform,
)
from PySide6.QtWidgets import QWidget

from .automatic_calibration import RIM_MARKER_RGB, rim_marker_polygons
from .projector_calibration import (
    board_circle_polygon,
    board_quadrilateral_polygon,
    square_polygons,
)
from .legal_game import PromotionPiece
from .promotion_selection import (
    PROMOTION_CHOICES,
    PromotionEdge,
    outside_edge_strip_polygon,
    promotion_choice_polygons,
    validate_outside_edge_strip,
    validate_promotion_polygons,
)

DisplayMode = Literal[
    "black",
    "pattern",
    "grid",
    "squares",
    "selected_square",
    "move",
    "illegal",
    "correction",
    "reconciliation",
    "promotion_choices",
    "promotion_confirmation",
    "occupancy_collection_instruction",
    "training_position",
    "occupation_test",
    "obstruction_test",
]
ProjectedResult = Literal["1-0", "0-1", "1/2-1/2"]


@dataclass(frozen=True)
class CorrectionLabel:
    square: tuple[int, int]
    letter: str
    player_edge: PromotionEdge


PROJECTED_ON_LIGHT_SQUARE = QColor("#007fff")
PROJECTED_ON_DARK_SQUARE = QColor("#00ffff")
PROJECTED_LEGAL_MOVE = QColor("#00ff00")
PROJECTED_ILLEGAL_MOVE = QColor("#ff0000")
PROJECTED_FOREGROUND = QColor("#ffffff")
PROJECTED_COLLECTION_PLACE = QColor("#007fff")
PROJECTED_COLLECTION_REMOVE = QColor("#ff7f00")
_TURN_INDICATOR_DISPLAY_MODES: frozenset[DisplayMode] = frozenset(
    {
        "black",
        "move",
        "illegal",
        "correction",
        "reconciliation",
        "promotion_choices",
        "promotion_confirmation",
    }
)
_MAX_EDGE_STROKE_COMPENSATION = 1.5
_EDGE_CLOCK_WIDTH = 256.0
_EDGE_CLOCK_HEIGHT = 128.0
_EDGE_CLOCK_GLYPH_HEIGHT = _EDGE_CLOCK_HEIGHT * 0.84
DEFAULT_BOARD_ILLUMINATION_PERCENT = 20
MAX_CLOCK_OFFSET_PERCENT = 400
PROMOTION_GLYPHS: dict[PromotionPiece, str] = {
    "n": "♞",
    "b": "♝",
    "r": "♜",
    "q": "♛",
}
_SEVEN_SEGMENT_DIGITS: dict[str, frozenset[str]] = {
    "-": frozenset("g"),
    "0": frozenset("abcdef"),
    "1": frozenset("bc"),
    "2": frozenset("abdeg"),
    "3": frozenset("abcdg"),
    "4": frozenset("bcfg"),
    "5": frozenset("acdfg"),
    "6": frozenset("acdefg"),
    "7": frozenset("abc"),
    "8": frozenset("abcdefg"),
    "9": frozenset("abcdfg"),
}


def focus_pattern(
    width: int,
    height: int,
    *,
    cell_size: int = 16,
) -> NDArray[np.uint8]:
    if width <= 0 or height <= 0:
        raise ValueError("Focus-pattern dimensions must be positive.")
    if cell_size < 2:
        raise ValueError("Focus-pattern cell size must be at least two pixels.")

    y_coordinates, x_coordinates = np.indices((height, width))
    checkerboard = (
        (x_coordinates // cell_size + y_coordinates // cell_size) % 2
    )
    pattern = (checkerboard * 255).astype(np.uint8)

    center_x = width // 2
    center_y = height // 2
    pattern[:, max(0, center_x - 4) : min(width, center_x + 5)] = 0
    pattern[:, max(0, center_x - 1) : min(width, center_x + 2)] = 255
    pattern[max(0, center_y - 4) : min(height, center_y + 5), :] = 0
    pattern[max(0, center_y - 1) : min(height, center_y + 2), :] = 255

    border = min(3, width, height)
    pattern[:border, :] = 255
    pattern[-border:, :] = 255
    pattern[:, :border] = 255
    pattern[:, -border:] = 255
    return pattern


def board_focus_pattern(
    width: int,
    height: int,
    projector_grid: NDArray[np.float32],
) -> NDArray[np.uint8]:
    """Focus pattern limited to a board area enlarged by one square."""
    pattern = focus_pattern(width, height)
    grid = np.asarray(projector_grid, dtype=np.float32)
    outer = grid[[0, 0, 8, 8], [0, 8, 8, 0]]
    center = np.mean(outer, axis=0)
    enlarged = center + (outer - center) * 1.25
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.round(enlarged).astype(np.int32), 255)
    pattern[mask == 0] = 0
    return pattern


class ProjectorWindow(QWidget):
    projection_changed = Signal()

    def __init__(self) -> None:
        super().__init__(
            None,
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint,
        )
        self._display_mode: DisplayMode = "black"
        self._calibration_overlays_suppressed = False
        self._board_illumination_percent = (
            DEFAULT_BOARD_ILLUMINATION_PERCENT
        )
        self._clock_offset_percent = 0
        self._pattern: QImage | None = None
        self._projector_grid: NDArray[np.float32] | None = None
        self._alignment_markers: tuple[NDArray[np.float32], ...] = ()
        self._alignment_pattern: QImage | None = None
        self._alignment_output_exclusive = False
        self._selected_square: tuple[int, int] | None = None
        self._selected_square_is_light: bool | None = None
        self._illegal_square: tuple[int, int] | None = None
        self._correction_squares: tuple[
            tuple[int, int],
            tuple[int, int],
        ] | None = None
        self._reconciliation_squares: tuple[tuple[int, int], ...] = ()
        self._correction_labels: tuple[CorrectionLabel, ...] = ()
        self._move_squares: tuple[tuple[int, int, bool], ...] = ()
        self._test_occupation_squares: tuple[tuple[int, int, bool], ...] = ()
        self._test_obstruction_active = False
        self._test_obstruction_turns = 0
        self._promotion_edge: PromotionEdge | None = None
        self._promotion_piece: PromotionPiece | None = None
        self._promotion_destination: tuple[int, int] | None = None
        self._collection_instruction: str | None = None
        self._collection_instruction_edge: PromotionEdge | None = None
        self._collection_targets: tuple[tuple[int, int], ...] = ()
        self._collection_place = True
        self._guided_collection_active = False
        self._training_position: tuple[tuple[int, int, str], ...] = ()
        self._turn_indicator_player: Literal["white", "black"] | None = None
        self._turn_indicator_quarter_turns = 0
        self._white_clock_text: str | None = None
        self._black_clock_text: str | None = None
        self._show_last_move = False
        self._illegal_clock_player: Literal["white", "black"] | None = None
        self._last_projected_move: tuple[Literal["white", "black"], str] | None = None
        self._result_text: ProjectedResult | None = None
        self._expired_player: Literal["white", "black"] | None = None
        self._clock_board_quarter_turns = 0
        self._edge_activity_indicator_active = False
        self.setWindowTitle("Chess Projector Output")
        self.setCursor(Qt.CursorShape.BlankCursor)

    @property
    def output_mode(self) -> DisplayMode:
        return self._display_mode

    def show_on_screen(self, screen: QScreen) -> None:
        self.winId()
        window_handle = self.windowHandle()
        if window_handle is None:
            raise RuntimeError("Could not create the projector window.")
        window_handle.setScreen(screen)
        self.setGeometry(screen.geometry())
        self.show()
        self.setGeometry(screen.geometry())
        actual_screen = self.screen()
        if actual_screen is not screen:
            self.close()
            raise RuntimeError(
                f'Projector window opened on "{actual_screen.name()}" instead '
                f'of selected display "{screen.name()}".'
            )
        self.raise_()
        self.activateWindow()

    def show_black(self) -> None:
        self._show_mode("black")

    def set_guided_collection_active(self, active: bool) -> None:
        if self._guided_collection_active == active:
            return
        self._guided_collection_active = active
        self.update()

    def set_edge_activity_indicator(self, active: bool) -> None:
        if self._edge_activity_indicator_active == active:
            return
        self._edge_activity_indicator_active = active
        self.update()

    def show_training_position(
        self,
        pieces: tuple[tuple[int, int, str], ...],
    ) -> None:
        squares: set[tuple[int, int]] = set()
        for row, column, label in pieces:
            if (
                not 0 <= row < 8
                or not 0 <= column < 8
                or label not in {
                    "WK", "WQ", "WR", "WB", "WN", "WP",
                    "BK", "BQ", "BR", "BB", "BN", "BP",
                }
            ):
                raise ValueError("Invalid training-position piece.")
            squares.add((row, column))
        if len(squares) != len(pieces):
            raise ValueError("Training-position squares must be unique.")
        self._training_position = pieces
        self._show_mode("training_position")

    def set_calibration_overlays_suppressed(self, suppressed: bool) -> None:
        if self._calibration_overlays_suppressed == suppressed:
            return
        self._calibration_overlays_suppressed = suppressed
        self.update()

    @property
    def effective_board_illumination_percent(self) -> int:
        if (
            self._calibration_overlays_suppressed
            or self._display_mode == "pattern"
            or self._projector_grid is None
        ):
            return 0
        return self._board_illumination_percent

    def set_board_illumination_percent(self, percent: int) -> None:
        if not 0 <= percent <= 100:
            raise ValueError(
                "Board illumination must be between 0% and 100%."
            )
        if self._board_illumination_percent == percent:
            return
        self._board_illumination_percent = percent
        self.update()

    def set_turn_indicator(
        self,
        player: Literal["white", "black"] | None,
        *,
        board_quarter_turns: int = 0,
    ) -> None:
        self._turn_indicator_player = player
        self._turn_indicator_quarter_turns = board_quarter_turns
        self.update()

    @property
    def clock_offset_percent(self) -> int:
        return self._clock_offset_percent

    def set_clock_offset_percent(self, percent: int) -> None:
        if not 0 <= percent <= MAX_CLOCK_OFFSET_PERCENT:
            raise ValueError("Clock offset must be between 0% and 400% of a square.")
        if self._clock_offset_percent != percent:
            self._clock_offset_percent = percent
            self.update()

    @property
    def show_last_move(self) -> bool:
        return self._show_last_move

    def set_show_last_move(self, enabled: bool) -> None:
        if self._show_last_move != enabled:
            self._show_last_move = enabled
            self.update()

    def set_edge_clocks(
        self,
        white_clock: str | None,
        black_clock: str | None,
        *,
        board_quarter_turns: int,
        result: ProjectedResult | None = None,
        expired_player: Literal["white", "black"] | None = None,
        last_move: tuple[Literal["white", "black"], str] | None = None,
        illegal_player: Literal["white", "black"] | None = None,
    ) -> None:
        if (white_clock is None) != (black_clock is None):
            raise ValueError("Both projected clocks must be set or cleared.")
        for clock in (white_clock, black_clock):
            if clock is not None and (
                clock.count(":") != 1
                or clock.count(".") > 1
                or any(
                    character not in "0123456789:."
                    for character in clock
                )
            ):
                raise ValueError(
                    "Projected clocks must use digits, one colon, and an "
                    "optional hour or fractional full stop."
                )
        if result not in (None, "1-0", "0-1", "1/2-1/2"):
            raise ValueError(
                "The projected result must be 1-0, 0-1, or 1/2-1/2."
            )
        if expired_player is not None and result is None:
            raise ValueError("An expiration flag requires projected results.")
        self._white_clock_text = white_clock
        self._black_clock_text = black_clock
        self._last_projected_move = last_move
        self._illegal_clock_player = illegal_player if result is None else None
        self._result_text = result
        self._expired_player = expired_player
        self._clock_board_quarter_turns = board_quarter_turns % 4
        self.update()

    def show_pattern(self, pattern: NDArray[np.uint8]) -> None:
        """Show a grayscale (H, W) or RGB (H, W, 3) projector image."""
        self._pattern = self._pattern_image(pattern)
        self._show_mode("pattern")

    @staticmethod
    def _pattern_image(pattern: NDArray[np.uint8]) -> QImage:
        contiguous_pattern = np.ascontiguousarray(pattern, dtype=np.uint8)
        if contiguous_pattern.ndim == 2:
            image_format = QImage.Format.Format_Grayscale8
        elif contiguous_pattern.ndim == 3 and contiguous_pattern.shape[2] == 3:
            image_format = QImage.Format.Format_RGB888
        else:
            raise ValueError(
                "Projector patterns must be grayscale or RGB images."
            )
        height, width = contiguous_pattern.shape[:2]
        return QImage(
            contiguous_pattern.data,
            width,
            height,
            contiguous_pattern.strides[0],
            image_format,
        ).copy()

    def set_projector_grid(self, grid: NDArray[np.float32]) -> None:
        if grid.shape != (9, 9, 2):
            raise ValueError("The projector grid must have shape (9, 9, 2).")
        self._projector_grid = np.asarray(grid, dtype=np.float32).copy()
        self.update()

    def clear_projector_grid(self) -> None:
        self._projector_grid = None
        self._selected_square = None
        self.show_black()

    def set_alignment_output(
        self,
        pattern: NDArray[np.uint8] | None,
        grid: NDArray[np.float32] | None,
        *,
        exclusive: bool = False,
    ) -> None:
        self._alignment_markers = () if grid is None else rim_marker_polygons(grid)
        self._alignment_pattern = None if pattern is None else self._pattern_image(pattern)
        self._alignment_output_exclusive = exclusive
        self.update()

    def show_grid(self) -> None:
        if self._projector_grid is None:
            raise RuntimeError("No calibrated projector grid is available.")
        self._show_mode("grid")

    def show_test_occupation(
        self, squares: tuple[tuple[int, int, bool], ...],
    ) -> None:
        if self._projector_grid is None:
            raise RuntimeError("No calibrated projector grid is available.")
        if any(not (0 <= row < 8 and 0 <= col < 8) for row, col, _ in squares):
            raise ValueError("Projected square must be inside the 8x8 board.")
        self._test_occupation_squares = squares
        self._show_mode("occupation_test")

    def show_test_obstruction(self, obstructed: bool, board_quarter_turns: int) -> None:
        if self._projector_grid is None:
            raise RuntimeError("No calibrated projector grid is available.")
        self._test_obstruction_active = obstructed
        self._test_obstruction_turns = board_quarter_turns
        self._show_mode("obstruction_test")

    def show_all_squares(self) -> None:
        if self._projector_grid is None:
            raise RuntimeError("No calibrated projector grid is available.")
        self._show_mode("squares")

    def show_square(
        self,
        row: int,
        column: int,
        *,
        light_square: bool | None = None,
    ) -> None:
        if self._projector_grid is None:
            raise RuntimeError("No calibrated projector grid is available.")
        if not 0 <= row < 8 or not 0 <= column < 8:
            raise ValueError("Projected square must be inside the 8x8 board.")
        self._selected_square = (row, column)
        self._selected_square_is_light = light_square
        self._show_mode("selected_square")

    def show_move(
        self,
        source: tuple[int, int],
        destination: tuple[int, int],
        *,
        source_is_light: bool,
        destination_is_light: bool,
    ) -> None:
        self.show_move_squares(
            (
                (*source, source_is_light),
                (*destination, destination_is_light),
            ),
        )

    def show_move_squares(
        self,
        squares: tuple[tuple[int, int, bool], ...],
    ) -> None:
        if self._projector_grid is None:
            raise RuntimeError("No calibrated projector grid is available.")
        if not squares:
            raise ValueError("At least one projected move square is required.")
        for row, column, _is_light in squares:
            if not 0 <= row < 8 or not 0 <= column < 8:
                raise ValueError(
                    "Projected move squares must be inside the 8x8 board."
                )
        self._move_squares = tuple(dict.fromkeys(squares))
        self._show_mode("move")

    def show_illegal_square(
        self,
        row: int,
        column: int,
        *,
        labels: tuple[CorrectionLabel, ...] = (),
    ) -> None:
        if self._projector_grid is None:
            raise RuntimeError("No calibrated projector grid is available.")
        if not 0 <= row < 8 or not 0 <= column < 8:
            raise ValueError("Projected square must be inside the 8x8 board.")
        self._illegal_square = (row, column)
        self._correction_labels = labels
        self._show_mode("illegal")

    def show_correction(
        self,
        source: tuple[int, int],
        destination: tuple[int, int],
        *,
        labels: tuple[CorrectionLabel, ...] = (),
    ) -> None:
        if self._projector_grid is None:
            raise RuntimeError("No calibrated projector grid is available.")
        for row, column in (source, destination):
            if not 0 <= row < 8 or not 0 <= column < 8:
                raise ValueError(
                    "Projected correction squares must be inside the board."
                )
        self._correction_squares = (source, destination)
        self._correction_labels = labels
        self._show_mode("correction")

    def show_reconciliation(
        self,
        squares: tuple[tuple[int, int], ...],
        *,
        labels: tuple[CorrectionLabel, ...] = (),
    ) -> None:
        if self._projector_grid is None:
            raise RuntimeError("No calibrated projector grid is available.")
        if not squares:
            raise ValueError("At least one reconciliation square is required.")
        for row, column in squares:
            if not 0 <= row < 8 or not 0 <= column < 8:
                raise ValueError(
                    "Projected reconciliation squares must be inside the board."
                )
        self._reconciliation_squares = tuple(dict.fromkeys(squares))
        self._correction_labels = labels
        self._show_mode("reconciliation")

    def show_promotion_choices(
        self,
        edge: PromotionEdge,
    ) -> None:
        polygons = self._promotion_polygons(edge)
        validate_promotion_polygons(
            polygons,
            max(1, self.width()),
            max(1, self.height()),
        )
        self._promotion_edge = edge
        self._promotion_piece = None
        self._promotion_destination = None
        self._show_mode("promotion_choices")

    def show_promotion_confirmation(
        self,
        edge: PromotionEdge,
        piece: PromotionPiece,
        destination: tuple[int, int],
    ) -> None:
        polygons = self._promotion_polygons(edge)
        validate_promotion_polygons(
            polygons,
            max(1, self.width()),
            max(1, self.height()),
        )
        row, column = destination
        if not 0 <= row < 8 or not 0 <= column < 8:
            raise ValueError("Promotion destination must be on the board.")
        self._promotion_edge = edge
        self._promotion_piece = piece
        self._promotion_destination = destination
        self._show_mode("promotion_confirmation")

    def show_occupancy_collection_instruction(
        self,
        instruction: str,
        edge: PromotionEdge,
        targets: tuple[tuple[int, int], ...],
        *,
        place: bool,
    ) -> None:
        if self._projector_grid is None:
            raise RuntimeError("No calibrated projector grid is available.")
        text = instruction.strip()
        if not text:
            raise ValueError("Collection instruction text is required.")
        unique_targets = tuple(dict.fromkeys(targets))
        if not unique_targets:
            raise ValueError("At least one collection target is required.")
        for row, column in unique_targets:
            if not 0 <= row < 8 or not 0 <= column < 8:
                raise ValueError("Collection targets must be inside the board.")
        polygon = outside_edge_strip_polygon(self._projector_grid, edge)
        validate_outside_edge_strip(
            polygon,
            max(1, self.width()),
            max(1, self.height()),
        )
        self._collection_instruction = text
        self._collection_instruction_edge = edge
        self._collection_targets = unique_targets
        self._collection_place = place
        self._show_mode("occupancy_collection_instruction")

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(0, 0, 0))
        if self._alignment_output_exclusive:
            if self._alignment_pattern is not None:
                painter.drawImage(self.rect(), self._alignment_pattern)
            else:
                self._paint_alignment_markers(painter)
            painter.end()
            event.accept()
            return
        illumination = self.effective_board_illumination_percent
        if illumination > 0 and self._projector_grid is not None:
            intensity = round(255 * illumination / 100)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(intensity, intensity, intensity))
            painter.drawPolygon(
                self._polygon(
                    board_quadrilateral_polygon(
                        self._projector_grid,
                        (
                            (0.0, 0.0),
                            (8.0, 0.0),
                            (8.0, 8.0),
                            (0.0, 8.0),
                        ),
                    )
                )
            )
        if self._display_mode == "pattern" and self._pattern is not None:
            painter.drawImage(self.rect(), self._pattern)
        elif (
            self._display_mode in ("grid", "training_position")
            and self._projector_grid is not None
        ):
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(QPen(QColor(255, 0, 0), 2))
            for row in range(9):
                painter.drawPolyline(self._polygon(self._projector_grid[row]))
            for column in range(9):
                painter.drawPolyline(
                    self._polygon(self._projector_grid[:, column])
                )
        elif (
            self._display_mode == "squares"
            and self._projector_grid is not None
        ):
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(255, 0, 0))
            for polygon in square_polygons(self._projector_grid):
                painter.drawPolygon(self._polygon(polygon))
        elif (
            self._display_mode == "selected_square"
            and self._projector_grid is not None
            and self._selected_square is not None
        ):
            row, column = self._selected_square
            polygon = square_polygons(self._projector_grid)[row * 8 + column]
            color = (
                PROJECTED_ON_LIGHT_SQUARE
                if (
                    self._selected_square_is_light
                    if self._selected_square_is_light is not None
                    else (row + column) % 2 == 0
                )
                else PROJECTED_ON_DARK_SQUARE
            )
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            painter.drawPolygon(self._polygon(polygon))
        elif (
            self._display_mode in ("move", "occupation_test")
            and self._projector_grid is not None
        ):
            polygons = square_polygons(self._projector_grid)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            testing = self._display_mode == "occupation_test"
            squares = self._test_occupation_squares if testing else self._move_squares
            for row, column, is_white in squares:
                painter.setBrush(
                    PROJECTED_ILLEGAL_MOVE
                    if testing and not is_white
                    else PROJECTED_LEGAL_MOVE
                )
                painter.drawPolygon(
                    self._polygon(polygons[row * 8 + column])
                )
        elif (
            self._display_mode == "illegal"
            and self._projector_grid is not None
            and self._illegal_square is not None
        ):
            self._draw_correction_marks(painter, self._projector_grid, (self._illegal_square,))
        elif (
            self._display_mode == "correction"
            and self._projector_grid is not None
            and self._correction_squares is not None
        ):
            self._draw_correction_marks(painter, self._projector_grid, self._correction_squares)
        elif (
            self._display_mode == "reconciliation"
            and self._projector_grid is not None
            and self._reconciliation_squares
        ):
            self._draw_correction_marks(painter, self._projector_grid, self._reconciliation_squares)
        elif (
            self._display_mode
            in ("promotion_choices", "promotion_confirmation")
            and self._projector_grid is not None
            and self._promotion_edge is not None
        ):
            choice_polygons = promotion_choice_polygons(
                self._projector_grid,
                self._promotion_edge,
            )
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            if self._display_mode == "promotion_choices":
                for piece, polygon in zip(
                    PROMOTION_CHOICES,
                    choice_polygons,
                    strict=True,
                ):
                    self._draw_promotion_glyph(
                        painter,
                        polygon,
                        piece,
                        self._promotion_edge,
                        choice_region=True,
                    )
            elif (
                self._promotion_piece is not None
                and self._promotion_destination is not None
            ):
                selected_index = PROMOTION_CHOICES.index(
                    self._promotion_piece
                )
                for index, (piece, polygon) in enumerate(
                    zip(
                        PROMOTION_CHOICES,
                        choice_polygons,
                        strict=True,
                    )
                ):
                    if index == selected_index:
                        painter.setPen(Qt.PenStyle.NoPen)
                        painter.setBrush(PROJECTED_FOREGROUND)
                        painter.drawPolygon(self._polygon(polygon))
                    else:
                        self._draw_promotion_glyph(
                            painter,
                            polygon,
                            piece,
                            self._promotion_edge,
                            choice_region=True,
                        )
                row, column = self._promotion_destination
                destination = square_polygons(self._projector_grid)[
                    row * 8 + column
                ]
                self._draw_promotion_glyph(
                    painter,
                    destination,
                    self._promotion_piece,
                    self._promotion_edge,
                )
        elif (
            self._display_mode == "occupancy_collection_instruction"
            and self._projector_grid is not None
            and self._collection_instruction is not None
            and self._collection_instruction_edge is not None
            and self._collection_targets
        ):
            polygons = square_polygons(self._projector_grid)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(
                PROJECTED_COLLECTION_PLACE
                if self._collection_place
                else PROJECTED_COLLECTION_REMOVE
            )
            for target_row, target_column in self._collection_targets:
                painter.drawPolygon(self._polygon(
                    polygons[target_row * 8 + target_column]
                ))
            self._draw_collection_instruction(
                painter,
                outside_edge_strip_polygon(
                    self._projector_grid,
                    self._collection_instruction_edge,
                ),
                self._collection_instruction_edge,
                self._collection_instruction,
            )
        if (
            not self._calibration_overlays_suppressed
            and not self._guided_collection_active
            and self._display_mode
            in (
                "black",
                "move",
                "illegal",
                "correction",
                "reconciliation",
                "promotion_choices",
                "promotion_confirmation",
            )
            and self._projector_grid is not None
            and (
                (
                    self._white_clock_text is not None
                    and self._black_clock_text is not None
                )
                or self._result_text is not None
            )
        ):
            offset_squares = self._clock_offset_percent / 100
            white_clock_polygon = self._edge_clock_polygon(
                self._projector_grid,
                6,
                8,
                board_quarter_turns=self._clock_board_quarter_turns,
                offset_squares=offset_squares,
            )
            black_clock_polygon = self._edge_clock_polygon(
                self._projector_grid,
                0,
                2,
                board_quarter_turns=self._clock_board_quarter_turns,
                offset_squares=offset_squares,
            )
            result_polygon = self._edge_result_polygon(
                self._projector_grid,
                board_quarter_turns=self._clock_board_quarter_turns,
                offset_squares=offset_squares,
            )
            stroke_scales = self._edge_stroke_compensation(
                [
                    white_clock_polygon,
                    black_clock_polygon,
                    result_polygon,
                ]
            )
            if (
                self._white_clock_text is not None
                and self._black_clock_text is not None
            ):
                self._draw_edge_clock(
                    painter,
                    white_clock_polygon,
                    self._white_clock_text,
                    stroke_scale=stroke_scales[0],
                )
                self._draw_edge_clock(
                    painter,
                    black_clock_polygon,
                    self._black_clock_text,
                    stroke_scale=stroke_scales[1],
                )
                label = (
                    (self._illegal_clock_player, "Illegal")
                    if self._illegal_clock_player is not None
                    else self._last_projected_move if self._show_last_move else None
                )
                if label is not None:
                    mover, text = label
                    self._draw_edge_last_move(
                        painter,
                        white_clock_polygon if mover == "white" else black_clock_polygon,
                        text,
                    )
            if self._result_text is not None:
                self._draw_edge_result(
                    painter,
                    result_polygon,
                    self._result_text,
                    stroke_scale=stroke_scales[2],
                )
                if self._expired_player is not None:
                    start_row, end_row = (
                        (5, 6)
                        if self._expired_player == "white"
                        else (2, 3)
                    )
                    self._draw_expiration_flag(
                        painter,
                        self._edge_clock_polygon(
                            self._projector_grid,
                            start_row,
                            end_row,
                            board_quarter_turns=(
                                self._clock_board_quarter_turns
                            ),
                            offset_squares=offset_squares,
                        ),
                    )
        if (
            not self._calibration_overlays_suppressed
            and not self._guided_collection_active
            and self._display_mode in _TURN_INDICATOR_DISPLAY_MODES
            and self._projector_grid is not None
            and self._turn_indicator_player is not None
            and self._result_text is None
        ):
            polygon = self._turn_indicator_polygon(
                self._projector_grid,
                self._turn_indicator_player,
                board_quarter_turns=self._turn_indicator_quarter_turns,
                offset_squares=self._clock_offset_percent / 100,
            )
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(PROJECTED_FOREGROUND)
            painter.drawPolygon(self._polygon(polygon))
        testing_obstruction = self._display_mode == "obstruction_test"
        show_obstruction = (
            self._test_obstruction_active
            if testing_obstruction
            else self._edge_activity_indicator_active
            and not (
                self._result_text is not None
                and self._display_mode in _TURN_INDICATOR_DISPLAY_MODES
            )
        )
        if (
            not self._calibration_overlays_suppressed
            and not self._guided_collection_active
            and show_obstruction
            and self._projector_grid is not None
        ):
            self._draw_obstruction_hand(
                painter,
                self._edge_clock_polygon(
                    self._projector_grid,
                    3,
                    5,
                    board_quarter_turns=(
                        self._test_obstruction_turns
                        if testing_obstruction
                        else self._clock_board_quarter_turns
                    ),
                    offset_squares=self._clock_offset_percent / 100,
                ),
            )
        if (
            self._display_mode == "training_position"
            and self._projector_grid is not None
        ):
            polygons = square_polygons(self._projector_grid)
            for row, column, label in self._training_position:
                self._draw_training_label(
                    painter,
                    polygons[row * 8 + column],
                    label,
                )
        if self._display_mode != "pattern" and not self._calibration_overlays_suppressed:
            self._paint_alignment_markers(painter)
        painter.end()
        event.accept()

    def _paint_alignment_markers(self, painter: QPainter) -> None:
        if self._alignment_markers:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(*RIM_MARKER_RGB))
            for polygon in self._alignment_markers:
                painter.drawPolygon(self._polygon(polygon))

    def _show_mode(self, mode: DisplayMode) -> None:
        self._display_mode = mode
        self.projection_changed.emit()
        self.update()

    @staticmethod
    def _polygon(points: NDArray[np.float32]) -> QPolygonF:
        return QPolygonF(
            [
                QPointF(float(point[0]), float(point[1]))
                for point in points
            ]
        )

    def _promotion_polygons(
        self,
        edge: PromotionEdge,
    ) -> NDArray[np.float32]:
        if self._projector_grid is None:
            raise RuntimeError("No calibrated projector grid is available.")
        return promotion_choice_polygons(self._projector_grid, edge)

    @staticmethod
    def _turn_indicator_polygon(
        grid: NDArray[np.float32],
        player: Literal["white", "black"],
        *,
        board_quarter_turns: int,
        offset_squares: float = 0.0,
    ) -> NDArray[np.float32]:
        x = -0.5 - offset_squares
        y = 5.6 if player == "white" else 2.4
        for _ in range(board_quarter_turns % 4):
            x, y = 8.0 - y, x
        return board_circle_polygon(
            grid,
            x,
            y,
            0.14,
        )

    @staticmethod
    def _edge_clock_polygon(
        grid: NDArray[np.float32],
        start_row: int,
        end_row: int,
        *,
        board_quarter_turns: int,
        offset_squares: float = 0.0,
    ) -> NDArray[np.float32]:
        if grid.shape != (9, 9, 2):
            raise ValueError("The projector grid must have shape (9, 9, 2).")
        if not 0 <= start_row < end_row <= 8:
            raise ValueError("Clock rows must define a non-empty board edge.")

        def grid_point(row: int, column: int) -> NDArray[np.float32]:
            for _ in range(board_quarter_turns % 4):
                row, column = column, 8 - row
            return grid[row, column]

        start_boundary = grid_point(start_row, 0)
        end_boundary = grid_point(end_row, 0)
        start_step = start_boundary - grid_point(start_row, 1)
        end_step = end_boundary - grid_point(end_row, 1)
        return np.asarray(
            (
                start_boundary + offset_squares * start_step,
                end_boundary + offset_squares * end_step,
                end_boundary + (offset_squares + 1) * end_step,
                start_boundary + (offset_squares + 1) * start_step,
            ),
            dtype=np.float32,
        )

    @staticmethod
    def _edge_result_polygon(
        grid: NDArray[np.float32],
        *,
        board_quarter_turns: int,
        offset_squares: float,
    ) -> NDArray[np.float32]:
        logical_points = (
            (3.4, 0.0),
            (4.6, 0.0),
            (4.6, -1.0),
            (3.4, -1.0),
        )
        rotated_points: list[tuple[float, float]] = []
        for row, column in logical_points:
            column -= offset_squares
            for _ in range(board_quarter_turns % 4):
                row, column = column, 8.0 - row
            rotated_points.append((column, row))
        return board_quadrilateral_polygon(
            grid,
            (
                rotated_points[0],
                rotated_points[1],
                rotated_points[2],
                rotated_points[3],
            ),
        )

    @staticmethod
    def _draw_obstruction_hand(
        painter: QPainter,
        polygon: NDArray[np.float32],
    ) -> None:
        outline = QPolygonF(
            [
                QPointF(x, y)
                for x, y in (
                    (41, 80), (41, 72), (30, 58), (30, 54), (33, 51),
                    (36, 52), (41, 59), (41, 29), (44, 26), (47, 28),
                    (47, 44), (49, 21), (52, 19), (54, 21), (54, 42),
                    (56, 24), (59, 22), (62, 25), (62, 44), (64, 32),
                    (67, 30), (70, 33), (70, 56), (66, 68), (62, 73),
                    (62, 80),
                )
            ]
        )
        transform = ProjectorWindow._edge_clock_paint_transform(polygon, 100.0, 100.0)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(PROJECTED_FOREGROUND)
        painter.drawPolygon(transform.map(outline))

    @staticmethod
    def _draw_edge_clock(
        painter: QPainter,
        polygon: NDArray[np.float32],
        text: str,
        *,
        stroke_scale: tuple[float, float] = (1.0, 1.0),
    ) -> None:
        canonical_width = _EDGE_CLOCK_WIDTH
        canonical_height = _EDGE_CLOCK_HEIGHT
        transform = ProjectorWindow._edge_clock_paint_transform(
            polygon,
            canonical_width,
            canonical_height,
        )
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(PROJECTED_FOREGROUND)
        painter.setWorldTransform(transform, combine=True)
        margin = 8.0
        cell_width = (canonical_width - margin * 2) / len(text)
        for index, character in enumerate(text):
            left = margin + index * cell_width
            if character == ":":
                radius = min(cell_width, canonical_height) * 0.1
                center_x = left + cell_width / 2
                for center_y in (canonical_height * 0.38, canonical_height * 0.68):
                    painter.drawEllipse(
                        QPointF(center_x, center_y),
                        radius * stroke_scale[0],
                        radius * stroke_scale[1],
                    )
                continue
            if character == ".":
                radius = min(cell_width, canonical_height) * 0.1
                painter.drawEllipse(
                    QPointF(
                        left + cell_width / 2,
                        canonical_height * 0.82,
                    ),
                    radius * stroke_scale[0],
                    radius * stroke_scale[1],
                )
                continue
            ProjectorWindow._draw_seven_segment_digit(
                painter,
                QRectF(
                    left + cell_width * 0.08,
                    canonical_height * 0.08,
                    cell_width * 0.84,
                    _EDGE_CLOCK_GLYPH_HEIGHT,
                ),
                character,
                thickness_scale=stroke_scale,
            )
        painter.restore()

    @staticmethod
    def _draw_edge_last_move(
        painter: QPainter,
        polygon: NDArray[np.float32],
        text: str,
    ) -> None:
        font = QFont(painter.font())
        font.setBold(True)
        font.setPixelSize(int(_EDGE_CLOCK_HEIGHT))
        glyphs = QPainterPath()
        glyphs.addText(0.0, 0.0, font, text)
        bounds = glyphs.boundingRect()
        if bounds.isEmpty():
            return
        height_scale = _EDGE_CLOCK_GLYPH_HEIGHT / bounds.height()
        width_scale = min(height_scale, (_EDGE_CLOCK_WIDTH - 16.0) / bounds.width())
        fit = QTransform()
        fit.translate(_EDGE_CLOCK_WIDTH / 2, -_EDGE_CLOCK_HEIGHT / 2)
        fit.scale(width_scale, height_scale)
        fit.translate(-bounds.center().x(), -bounds.center().y())
        transform = ProjectorWindow._edge_clock_paint_transform(
            polygon, _EDGE_CLOCK_WIDTH, _EDGE_CLOCK_HEIGHT,
        )
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setWorldTransform(transform, combine=True)
        painter.fillPath(fit.map(glyphs), PROJECTED_FOREGROUND)
        painter.restore()

    @staticmethod
    def _draw_edge_result(
        painter: QPainter,
        polygon: NDArray[np.float32],
        result: ProjectedResult,
        *,
        stroke_scale: tuple[float, float] = (1.0, 1.0),
    ) -> None:
        if result != "1/2-1/2":
            ProjectorWindow._draw_edge_clock(
                painter,
                polygon,
                result,
                stroke_scale=stroke_scale,
            )
            return
        canonical_width = 256.0
        canonical_height = 128.0
        transform = ProjectorWindow._edge_clock_paint_transform(
            polygon,
            canonical_width,
            canonical_height,
        )
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(PROJECTED_FOREGROUND)
        painter.setWorldTransform(transform, combine=True)
        margin = 8.0
        cell_width = (canonical_width - margin * 2) / 3
        for index in (0, 2):
            left = margin + index * cell_width
            digit_left = left + cell_width * 0.28
            digit_width = cell_width * 0.44
            numerator_width = 14.0
            numerator_left = (
                left + cell_width / 2 - numerator_width + 3.5
            )
            ProjectorWindow._draw_seven_segment_digit(
                painter,
                QRectF(numerator_left, 8.0, numerator_width, 45.0),
                "1",
                thickness=7.0,
                thickness_scale=stroke_scale,
            )
            fraction_bar_height = 6.0 * stroke_scale[1]
            painter.drawRect(
                QRectF(
                    left + cell_width * 0.16,
                    64.0 - fraction_bar_height / 2,
                    cell_width * 0.68,
                    fraction_bar_height,
                )
            )
            ProjectorWindow._draw_seven_segment_digit(
                painter,
                QRectF(digit_left, 75.0, digit_width, 45.0),
                "2",
                thickness=7.0,
                thickness_scale=stroke_scale,
            )
        dash_left = margin + cell_width
        ProjectorWindow._draw_seven_segment_digit(
            painter,
            QRectF(
                dash_left + cell_width * 0.08,
                canonical_height * 0.08,
                cell_width * 0.84,
                canonical_height * 0.84,
            ),
            "-",
            thickness_scale=stroke_scale,
        )
        painter.restore()

    @staticmethod
    def _edge_stroke_compensation(
        polygons: list[NDArray[np.float32]],
        *,
        canonical_width: float = 256.0,
        canonical_height: float = 128.0,
    ) -> list[tuple[float, float]]:
        if not polygons:
            raise ValueError("At least one edge polygon is required.")
        densities: list[tuple[float, float]] = []
        for polygon in polygons:
            if polygon.shape != (4, 2):
                raise ValueError("Each edge polygon must have shape (4, 2).")
            horizontal_density = (
                float(np.linalg.norm(polygon[1] - polygon[0]))
                + float(np.linalg.norm(polygon[2] - polygon[3]))
            ) / (2.0 * canonical_width)
            vertical_density = (
                float(np.linalg.norm(polygon[3] - polygon[0]))
                + float(np.linalg.norm(polygon[2] - polygon[1]))
            ) / (2.0 * canonical_height)
            if horizontal_density <= 0.0 or vertical_density <= 0.0:
                raise ValueError("Edge polygons must have positive area.")
            densities.append((horizontal_density, vertical_density))
        reference_horizontal = max(density[0] for density in densities)
        reference_vertical = max(density[1] for density in densities)
        return [
            (
                min(
                    reference_horizontal / horizontal_density,
                    _MAX_EDGE_STROKE_COMPENSATION,
                ),
                min(
                    reference_vertical / vertical_density,
                    _MAX_EDGE_STROKE_COMPENSATION,
                ),
            )
            for horizontal_density, vertical_density in densities
        ]

    @staticmethod
    def _draw_expiration_flag(
        painter: QPainter,
        polygon: NDArray[np.float32],
    ) -> None:
        canonical_size = 128.0
        transform = ProjectorWindow._edge_clock_paint_transform(
            polygon,
            canonical_size,
            canonical_size,
        )
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(PROJECTED_FOREGROUND)
        painter.setWorldTransform(transform, combine=True)
        painter.drawRect(QRectF(30.0, 18.0, 10.0, 92.0))
        painter.drawPolygon(
            QPolygonF(
                [
                    QPointF(40.0, 18.0),
                    QPointF(102.0, 38.0),
                    QPointF(40.0, 60.0),
                ]
            )
        )
        painter.restore()

    @staticmethod
    def _edge_clock_paint_transform(
        polygon: NDArray[np.float32],
        width: float,
        height: float,
    ) -> QTransform:
        source = QPolygonF(
            [
                QPointF(0.0, 0.0),
                QPointF(width, 0.0),
                QPointF(width, height),
                QPointF(0.0, height),
            ]
        )
        perspective = cast(
            QTransform,
            QTransform.quadToQuad(
                source,
                ProjectorWindow._polygon(polygon),
            ),
        )
        return (
            ProjectorWindow._edge_clock_content_transform(width, height)
            * perspective
        )

    @staticmethod
    def _edge_clock_content_transform(
        width: float,
        height: float,
    ) -> QTransform:
        transform = QTransform()
        transform.translate(width / 2, height / 2)
        transform.rotate(180.0)
        transform.scale(1.0, 0.7)
        transform.translate(-width / 2, -height / 2)
        return transform

    @staticmethod
    def _draw_seven_segment_digit(
        painter: QPainter,
        bounds: QRectF,
        digit: str,
        *,
        thickness: float | None = None,
        thickness_scale: tuple[float, float] = (1.0, 1.0),
    ) -> None:
        segments = _SEVEN_SEGMENT_DIGITS[digit]
        width = bounds.width()
        height = bounds.height()
        if thickness is None:
            thickness = min(width * 0.22, height * 0.09)
        vertical_thickness = thickness * thickness_scale[0]
        horizontal_thickness = thickness * thickness_scale[1]
        horizontal_width = width - vertical_thickness * 2
        vertical_height = height / 2 - horizontal_thickness * 1.5
        rectangles = {
            "a": QRectF(
                bounds.left() + vertical_thickness,
                bounds.top(),
                horizontal_width,
                horizontal_thickness,
            ),
            "b": QRectF(
                bounds.right() - vertical_thickness,
                bounds.top() + horizontal_thickness,
                vertical_thickness,
                vertical_height,
            ),
            "c": QRectF(
                bounds.right() - vertical_thickness,
                bounds.center().y() + horizontal_thickness / 2,
                vertical_thickness,
                vertical_height,
            ),
            "d": QRectF(
                bounds.left() + vertical_thickness,
                bounds.bottom() - horizontal_thickness,
                horizontal_width,
                horizontal_thickness,
            ),
            "e": QRectF(
                bounds.left(),
                bounds.center().y() + horizontal_thickness / 2,
                vertical_thickness,
                vertical_height,
            ),
            "f": QRectF(
                bounds.left(),
                bounds.top() + horizontal_thickness,
                vertical_thickness,
                vertical_height,
            ),
            "g": QRectF(
                bounds.left() + vertical_thickness,
                bounds.center().y() - horizontal_thickness / 2,
                horizontal_width,
                horizontal_thickness,
            ),
        }
        corner_radius = min(vertical_thickness, horizontal_thickness) * 0.35
        for segment in segments:
            painter.drawRoundedRect(
                rectangles[segment],
                corner_radius,
                corner_radius,
            )

    @staticmethod
    def _draw_training_label(
        painter: QPainter,
        polygon: NDArray[np.float32],
        label: str,
    ) -> None:
        bounds = ProjectorWindow._polygon(polygon).boundingRect()
        font = QFont(painter.font())
        font.setBold(True)
        font.setPixelSize(
            max(8, round(min(bounds.width(), bounds.height()) * 0.42))
        )
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(PROJECTED_FOREGROUND)
        painter.setFont(font)
        painter.drawText(bounds, Qt.AlignmentFlag.AlignCenter, label)
        painter.restore()

    @staticmethod
    def _draw_promotion_glyph(
        painter: QPainter,
        polygon: NDArray[np.float32],
        piece: PromotionPiece,
        edge: PromotionEdge,
        *,
        choice_region: bool = False,
    ) -> None:
        canonical_size = 256.0
        transform = ProjectorWindow._promotion_glyph_transform(
            polygon,
            edge,
            canonical_size,
            choice_region=choice_region,
        )
        font = QFont(painter.font())
        font.setBold(True)
        font.setPixelSize(round(canonical_size * 0.68))
        painter.save()
        painter.setPen(PROJECTED_FOREGROUND)
        painter.setFont(font)
        painter.setWorldTransform(transform, combine=True)
        painter.translate(canonical_size / 2, canonical_size / 2)
        painter.drawText(
            QRectF(
                -canonical_size / 2,
                -canonical_size / 2,
                canonical_size,
                canonical_size,
            ),
            Qt.AlignmentFlag.AlignCenter,
            PROMOTION_GLYPHS[piece],
        )
        painter.restore()

    def _draw_correction_marks(
        self, painter: QPainter, grid: NDArray[np.float32],
        squares: tuple[tuple[int, int], ...],
    ) -> None:
        polygons = square_polygons(grid)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(PROJECTED_ILLEGAL_MOVE)
        for row, column in squares:
            painter.drawPolygon(self._polygon(polygons[row * 8 + column]))
        for label in self._correction_labels:
            if label.square not in squares:
                continue
            row, column = label.square
            size = 256.0
            transform = self._square_glyph_transform(
                polygons[row * 8 + column], label.player_edge, size,
            )
            font = QFont(painter.font())
            font.setBold(True)
            font.setPixelSize(round(size * 0.84))
            outline = QPainterPath()
            outline.addText(QPointF(0, 0), font, label.letter)
            center = outline.boundingRect().center()
            painter.save()
            painter.setBrush(PROJECTED_FOREGROUND)
            painter.setWorldTransform(transform, combine=True)
            painter.translate(size / 2 - center.x(), size / 2 - center.y())
            painter.drawPath(outline)
            painter.restore()

    @staticmethod
    def _draw_collection_instruction(
        painter: QPainter,
        polygon: NDArray[np.float32],
        edge: PromotionEdge,
        text: str,
    ) -> None:
        values = np.asarray(polygon, dtype=np.float32)
        minimum = np.min(values, axis=0)
        maximum = np.max(values, axis=0)
        horizontal = edge in ("top", "bottom")
        long_side = float(
            maximum[0] - minimum[0]
            if horizontal
            else maximum[1] - minimum[1]
        )
        thickness = float(
            maximum[1] - minimum[1]
            if horizontal
            else maximum[0] - minimum[0]
        )
        image = QImage(
            max(1, round(long_side)),
            max(1, round(thickness)),
            QImage.Format.Format_ARGB32_Premultiplied,
        )
        image.fill(Qt.GlobalColor.transparent)
        text_painter = QPainter(image)
        text_painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        font = QFont(text_painter.font())
        font.setBold(True)
        font.setPixelSize(max(8, round(thickness * 0.48)))
        text_painter.setPen(PROJECTED_FOREGROUND)
        text_painter.setFont(font)
        text_painter.drawText(
            image.rect(),
            Qt.AlignmentFlag.AlignCenter,
            text,
        )
        text_painter.end()
        angle = {
            "top": 180.0,
            "right": -90.0,
            "bottom": 0.0,
            "left": 90.0,
        }[edge]
        if angle:
            image = image.transformed(
                QTransform().rotate(angle),
                Qt.TransformationMode.SmoothTransformation,
            )
        painter.drawImage(
            QRectF(
                float(minimum[0]),
                float(minimum[1]),
                float(maximum[0] - minimum[0]),
                float(maximum[1] - minimum[1]),
            ),
            image,
        )

    @staticmethod
    def _promotion_glyph_transform(
        polygon: NDArray[np.float32],
        edge: PromotionEdge,
        canonical_size: float = 256.0,
        *,
        choice_region: bool = False,
    ) -> QTransform:
        if choice_region and edge in ("left", "right"):
            polygon = polygon[[0, 3, 2, 1]]
        opposite: dict[PromotionEdge, PromotionEdge] = {
            "top": "bottom", "right": "left", "bottom": "top", "left": "right",
        }
        return ProjectorWindow._square_glyph_transform(polygon, opposite[edge], canonical_size)

    @staticmethod
    def _square_glyph_transform(
        polygon: NDArray[np.float32], base_edge: PromotionEdge, canonical_size: float,
    ) -> QTransform:
        source = QPolygonF(
            [
                QPointF(0.0, 0.0),
                QPointF(canonical_size, 0.0),
                QPointF(canonical_size, canonical_size),
                QPointF(0.0, canonical_size),
            ]
        )
        # The last two corners receive the bottom of the upright glyph.
        first_corner = {"bottom": 0, "left": 1, "top": 2, "right": 3}[base_edge]
        ordered_polygon = np.roll(polygon, -first_corner, axis=0)
        transform = QTransform.quadToQuad(
            source,
            ProjectorWindow._polygon(ordered_polygon),
        )
        if not isinstance(transform, QTransform):
            raise ValueError("Projected glyph requires a nondegenerate destination.")
        return transform
