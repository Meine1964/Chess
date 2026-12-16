import os
from pathlib import Path
from typing import cast
from unittest.mock import MagicMock

import pytest
from PySide6.QtCore import QByteArray, QPoint, QPointF, QRect, QSettings, Qt
from PySide6.QtGui import QAction, QColor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QGridLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QToolButton,
    QWidget,
)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from src.chess_camera.chessboard_widget import (
    ChessboardWidget,
    LICHESS_DARK,
    LICHESS_ILLEGAL,
    LICHESS_LIGHT,
    rotate_square,
    square_at_position,
)
from src.chess_camera.chess_position import (
    position_fen_with_inferred_rights,
    standard_position,
)
from src.chess_camera.legal_game import LegalGame
from src.chess_camera.lichess_client import OngoingGame


@pytest.fixture(scope="module")
def application() -> QApplication:
    existing = QApplication.instance()
    if isinstance(existing, QApplication):
        return existing
    return QApplication([])


def test_lichess_layout_switches_panes_and_restores_window(
    application: QApplication,
) -> None:
    from types import SimpleNamespace

    from src.chess_camera.camera_app import CameraWindow

    container = QWidget()
    grid = QGridLayout(container)
    camera = QWidget()
    physical = QWidget()
    interaction = QWidget()
    lichess = QWidget()
    top_stack = QStackedWidget()
    top_stack.addWidget(physical)
    top_stack.addWidget(camera)
    grid.addWidget(top_stack, 0, 0)
    grid.addWidget(interaction, 1, 0)
    lichess.hide()
    selector = QComboBox()
    selector.addItem("Waiting for ongoing games...", None)
    preview_action = QAction()
    preview_action.setCheckable(True)
    screen = application.primaryScreen()
    assert screen is not None
    geometry = QByteArray(b"previous")
    window = SimpleNamespace(
        _camera_panel=camera,
        _physical_panel=physical,
        _top_stack=top_stack,
        _lichess_layout_active=False,
        _pre_lichess_geometry=None,
        _preview=QLabel(),
        _settings=MagicMock(),
        _lichess_worker=object(),
        _lichess_browser_attempted_games=set(),
        _open_selected_lichess_browser=MagicMock(),
        _lichess_disconnect_requested=False,
        _lichess_game_id="game1",
        _preferred_lichess_game_id="game1",
        _lichess_game_selector=selector,
        _latest_lichess_game=SimpleNamespace(
            game_id="game1",
            state=SimpleNamespace(status="started", result="*"),
        ),
        _snapshot_visible=False,
        _live_preview_action=preview_action,
        _focus_dialog=None,
        _focus_pattern_preview_active=False,
        screen=MagicMock(return_value=screen),
        saveGeometry=MagicMock(return_value=geometry),
        geometry=MagicMock(return_value=QRect(20, 20, 600, 500)),
        frameGeometry=MagicMock(return_value=QRect(12, -10, 616, 538)),
        isMaximized=MagicMock(return_value=False),
        showNormal=MagicMock(),
        setGeometry=MagicMock(),
        restoreGeometry=MagicMock(return_value=True),
    )

    CameraWindow._refresh_lichess_layout(window)

    assert window._lichess_layout_active
    assert window._top_stack.currentWidget() is physical
    window._open_selected_lichess_browser.assert_called_once_with()
    assert grid.itemAtPosition(1, 0).widget() is interaction
    assert lichess.isHidden()
    available = screen.availableGeometry()
    window.setGeometry.assert_called_once_with(
        available.x() + 8,
        available.y() + 30,
        available.width() // 2 - 16,
        available.height() - 38,
    )

    preview_action.setChecked(True)
    CameraWindow._refresh_lichess_layout(window)
    assert window._top_stack.currentWidget() is camera
    preview_action.setChecked(False)
    window._snapshot_visible = True
    CameraWindow._refresh_lichess_layout(window)
    assert window._top_stack.currentWidget() is camera
    window._snapshot_visible = False
    window._focus_pattern_preview_active = True
    CameraWindow._refresh_lichess_layout(window)
    assert window._top_stack.currentWidget() is camera
    window._focus_pattern_preview_active = False
    CameraWindow._refresh_lichess_layout(window)
    assert window._top_stack.currentWidget() is physical
    window._open_selected_lichess_browser.assert_called_once_with()

    selector.addItem("Second game", "game2")
    selector.setCurrentIndex(1)
    window._lichess_game_id = "game2"
    window._latest_lichess_game.game_id = "game2"
    CameraWindow._refresh_lichess_layout(window)
    assert window._open_selected_lichess_browser.call_count == 2
    selector.setCurrentIndex(0)
    window._lichess_game_id = "game1"
    window._latest_lichess_game.game_id = "game1"
    CameraWindow._refresh_lichess_layout(window)
    assert window._open_selected_lichess_browser.call_count == 2

    window._latest_lichess_game.state.status = "outoftime"
    window._latest_lichess_game.state.result = "0-1"
    selector.clear()
    selector.addItem("No ongoing games", None)
    CameraWindow._refresh_lichess_layout(window)
    assert window._lichess_layout_active
    window.restoreGeometry.assert_not_called()
    assert window._open_selected_lichess_browser.call_count == 2

    selector.clear()
    selector.addItem("Game", "game1")
    window._latest_lichess_game.state.status = "mate"
    CameraWindow._refresh_lichess_layout(window)
    assert not window._lichess_layout_active
    assert grid.itemAtPosition(0, 0).widget() is top_stack
    assert grid.itemAtPosition(1, 0).widget() is interaction
    preview_action.setChecked(True)
    CameraWindow._refresh_lichess_layout(window)
    assert window._top_stack.currentWidget() is camera
    preview_action.setChecked(False)
    CameraWindow._refresh_lichess_layout(window)
    assert window._top_stack.currentWidget() is physical
    window.restoreGeometry.assert_called_once_with(geometry)

    window._latest_lichess_game.state.status = "started"
    window._latest_lichess_game.state.result = "*"
    CameraWindow._refresh_lichess_layout(window)
    assert window._lichess_layout_active
    window._lichess_disconnect_requested = True
    CameraWindow._refresh_lichess_layout(window)
    assert not window._lichess_layout_active
    assert window.restoreGeometry.call_count == 2


def test_square_at_position_supports_left_aligned_board() -> None:
    position = QPointF(25, 125)

    assert square_at_position(position, 400, 200) is None
    assert square_at_position(
        position,
        400,
        200,
        left_aligned=True,
    ) == (5, 1)


def test_lichess_browser_failure_is_visible_and_retryable(
    application: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from src.chess_camera import camera_app
    from src.chess_camera.lichess_browser import LichessBrowserError

    selector = QComboBox()
    selector.addItem("Game", "abc12345")
    status = QLabel()
    screen = application.primaryScreen()
    assert screen is not None
    window = SimpleNamespace(
        _latest_lichess_game=SimpleNamespace(
            game_id="abc12345",
            state=SimpleNamespace(status="started", result="*"),
        ),
        _lichess_game_id="abc12345",
        _lichess_game_selector=selector,
        _lichess_worker=object(),
        _lichess_disconnect_requested=False,
        _lichess_player_color="white",
        _browser_clock_reader=None,
        _lichess_browser_status=status,
        _record_runtime_diagnostic=MagicMock(),
        screen=MagicMock(return_value=screen),
    )
    launch = MagicMock(side_effect=[LichessBrowserError("No profile"), None])
    monkeypatch.setattr(camera_app, "open_lichess_game", launch)
    clock_reader = MagicMock()
    monkeypatch.setattr(camera_app, "BrowserClockReader", clock_reader)

    camera_app.CameraWindow._open_selected_lichess_browser(window)
    assert "No profile" in status.text()
    assert "retry" in status.text()
    window._record_runtime_diagnostic.assert_called_once()

    camera_app.CameraWindow._open_selected_lichess_browser(window)
    assert "positioning" in status.text()
    launch.call_args.args[2](None, 12345)
    assert "positioned" in status.text()
    assert launch.call_count == 2
    clock_reader.assert_called_once_with(12345, "abc12345", "white")
    assert window._browser_clock_reader is clock_reader.return_value


@pytest.mark.parametrize("maximized", [False, True])
def test_lichess_layout_fits_half_the_screen(
    application: QApplication, maximized: bool
) -> None:
    from src.chess_camera.camera_app import CameraWindow

    window = QMainWindow()
    container = QWidget()
    grid = QGridLayout(container)
    camera = QWidget()
    camera_layout = QGridLayout(camera)
    preview = QLabel()
    preview.setMinimumSize(240, 180)
    camera_layout.addWidget(preview)
    physical = ChessboardWidget()
    physical.setMinimumSize(240, 240)
    interaction = QWidget()
    top_stack = QStackedWidget()
    top_stack.addWidget(physical)
    top_stack.addWidget(camera)
    grid.addWidget(top_stack, 0, 0)
    grid.addWidget(interaction, 1, 0)
    window.setCentralWidget(container)
    window.resize(700, 600)
    if maximized:
        window.showMaximized()
    else:
        window.show()
    application.processEvents()
    screen = window.screen()
    assert screen is not None
    available = screen.availableGeometry()
    original_geometry = window.geometry()
    window._camera_panel = camera
    window._physical_panel = physical
    window._lichess_layout_active = False
    window._pre_lichess_geometry = None
    window._preview = preview
    window._settings = MagicMock()

    CameraWindow._set_lichess_layout(window, True)
    application.processEvents()
    assert window.frameGeometry() == QRect(
        available.x(), available.y(), available.width() // 2, available.height()
    )

    CameraWindow._set_lichess_layout(window, False)
    application.processEvents()
    assert window.geometry().size() == original_geometry.size()
    assert window.isMaximized() == maximized
    assert window.screen() is screen
    window.close()


def test_lichess_board_colors_match_classic_brown_theme() -> None:
    assert LICHESS_LIGHT.name() == "#f0d9b5"
    assert LICHESS_DARK.name() == "#b58863"


def test_rotates_logical_square_into_physical_orientation() -> None:
    assert rotate_square(1, 2, 0) == (1, 2)
    assert rotate_square(1, 2, 1) == (2, 6)
    assert rotate_square(1, 2, 2) == (6, 5)
    assert rotate_square(1, 2, 3) == (5, 1)


def test_square_at_position_maps_top_left_to_bottom_right() -> None:
    assert square_at_position(QPointF(5, 5), 800, 800) == (0, 0)
    assert square_at_position(QPointF(795, 5), 800, 800) == (0, 7)
    assert square_at_position(QPointF(5, 795), 800, 800) == (7, 0)
    assert square_at_position(QPointF(795, 795), 800, 800) == (7, 7)


def test_square_at_position_ignores_space_outside_centered_board() -> None:
    assert square_at_position(QPointF(10, 100), 1000, 800) is None
    assert square_at_position(QPointF(110, 100), 1000, 800) == (1, 0)


def test_widget_stores_validated_occupied_squares(
    application: QApplication,
) -> None:
    widget = ChessboardWidget()

    widget.set_occupied_squares({(0, 0), (3, 4), (7, 7)})

    assert widget.occupied_squares == frozenset({(0, 0), (3, 4), (7, 7)})
    with pytest.raises(ValueError, match="inside the 8x8 board"):
        widget.set_occupied_squares({(8, 0)})


def test_position_fen_infers_permissive_physical_metadata() -> None:
    assert position_fen_with_inferred_rights(standard_position()) == (
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR "
        "w KQkq - 0 1"
    )
    assert position_fen_with_inferred_rights(
        {
            (0, 4): "k",
            (3, 3): "p",
            (3, 4): "P",
            (7, 4): "K",
            (7, 7): "R",
        }
    ) == (
        "4k3/8/8/3pP3/8/8/8/4K2R w K d6 0 1"
    )
    assert position_fen_with_inferred_rights(
        {
            (0, 4): "k",
            (4, 3): "P",
            (4, 4): "p",
            (7, 4): "K",
        },
        turn="black",
    ) == (
        "4k3/8/8/8/3Pp3/8/8/4K3 b - d3 0 1"
    )
    assert position_fen_with_inferred_rights(
        {
            (0, 4): "k",
            (3, 2): "p",
            (3, 3): "P",
            (3, 5): "p",
            (3, 6): "P",
            (7, 4): "K",
        }
    ).split()[3] == "-"
    assert position_fen_with_inferred_rights(
        {(0, 0): "k", (7, 7): "K"}
    ) == (
        "k7/8/8/8/8/8/8/7K w - - 0 1"
    )
    with pytest.raises(ValueError, match="inside the 8x8 board"):
        position_fen_with_inferred_rights({(8, 0): "K"})


def test_widget_context_actions_emit_copy_requests(
    application: QApplication,
) -> None:
    widget = ChessboardWidget()
    copy_fen = MagicMock()
    copy_board = MagicMock()
    widget.copy_fen_requested.connect(copy_fen)
    widget.copy_board_requested.connect(copy_board)
    actions = {action.text(): action for action in widget.actions()}

    actions["Copy FEN"].trigger()
    actions["Copy Board"].trigger()

    copy_fen.assert_called_once_with()
    copy_board.assert_called_once_with()
    assert (
        widget.contextMenuPolicy()
        == Qt.ContextMenuPolicy.ActionsContextMenu
    )


def test_rendered_board_pixmap_excludes_layout_margins(
    application: QApplication,
) -> None:
    widget = ChessboardWidget()
    widget.resize(400, 320)
    widget.set_pieces(standard_position())
    widget.show()
    application.processEvents()

    pixmap = widget.rendered_board_pixmap()

    assert pixmap.width() == 320
    assert pixmap.height() == 320
    widget.close()


def test_board_copy_handlers_use_physical_defaults_and_lichess_authority(
    application: QApplication,
) -> None:
    from types import SimpleNamespace

    from src.chess_camera.camera_app import CameraWindow

    physical = ChessboardWidget()
    physical.set_pieces(standard_position())
    lichess = ChessboardWidget()
    lichess.set_pieces({(0, 0): "k", (7, 7): "K"})
    authoritative_fen = "8/8/8/8/8/8/4k3/4K3 b - - 17 42"
    status_bar = MagicMock()
    window = SimpleNamespace(
        _board_widget=physical,
        _lichess_board_widget=lichess,
        _lichess_game_controller=SimpleNamespace(
            server_fen=authoritative_fen
        ),
        statusBar=MagicMock(return_value=status_bar),
    )

    CameraWindow._copy_physical_board_fen(window)
    assert application.clipboard().text() == (
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR "
        "w KQkq - 0 1"
    )

    CameraWindow._copy_lichess_board_fen(window)
    assert application.clipboard().text() == authoritative_fen
    assert status_bar.showMessage.call_count == 2


def test_flipped_widget_draws_and_clicks_from_black_side(
    application: QApplication,
) -> None:
    widget = ChessboardWidget()
    widget.resize(320, 320)
    flip_requests = MagicMock()
    widget.flip_requested.connect(flip_requests)
    clicks = MagicMock()
    widget.square_clicked.connect(clicks)
    projections = MagicMock()
    widget.square_projection_requested.connect(projections)
    widget.setEnabled(True)
    actions = {action.text(): action for action in widget.actions()}

    actions["Flip board"].trigger()
    flip_requests.assert_called_once_with(True)
    assert not widget.flipped

    widget.set_flipped(True)
    widget.set_occupied_squares({(0, 0)})
    widget.show()
    application.processEvents()
    image = widget.grab().toImage()

    assert actions["Flip board"].isChecked()
    assert QColor(image.pixel(300, 300)).name() == "#111111"
    assert QColor(image.pixel(20, 20)).name() != "#111111"
    QTest.mouseClick(
        widget,
        Qt.MouseButton.LeftButton,
        pos=QPoint(20, 300),
    )
    clicks.assert_called_once_with(0, 7)
    QTest.mouseClick(
        widget,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.ShiftModifier,
        pos=QPoint(20, 300),
    )
    projections.assert_called_once_with(0, 7)
    clicks.assert_called_once_with(0, 7)
    widget.close()


def test_set_board_flipped_flips_both_boards_and_swaps_lichess_rows(
    application: QApplication,
) -> None:
    from types import SimpleNamespace

    from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton

    from src.chess_camera.camera_app import (
        _BOARD_FLIPPED_SETTING,
        CameraWindow,
    )

    window = SimpleNamespace(
        _board_flipped=False,
        _board_widget=ChessboardWidget(),
        _lichess_board_widget=ChessboardWidget(),
        _settings=MagicMock(),
        _lichess_black_player=QLabel("Black"),
        _lichess_black_clock=QLabel("5:00"),
        _lichess_white_player=QLabel("White"),
        _lichess_white_clock=QLabel("4:00"),
        _lichess_connection_button=QPushButton("Connect"),
        _lichess_top_player_layout=QHBoxLayout(),
        _lichess_bottom_player_layout=QHBoxLayout(),
    )
    CameraWindow._arrange_lichess_player_rows(window)
    top = window._lichess_top_player_layout
    bottom = window._lichess_bottom_player_layout
    assert top.itemAt(0).widget() is window._lichess_black_player

    CameraWindow._set_board_flipped(window, True)

    assert window._board_widget.flipped
    assert window._lichess_board_widget.flipped
    window._settings.setValue.assert_called_once_with(
        _BOARD_FLIPPED_SETTING,
        True,
    )
    assert top.itemAt(0).widget() is window._lichess_white_player
    assert top.itemAt(2).widget() is window._lichess_connection_button
    assert top.itemAt(4).widget() is window._lichess_white_clock
    assert bottom.itemAt(0).widget() is window._lichess_black_player
    assert bottom.count() == 3


def test_widget_renders_black_dot_at_occupied_square_center(
    application: QApplication,
) -> None:
    widget = ChessboardWidget()
    widget.resize(320, 320)
    widget.set_occupied_squares({(0, 0)})
    widget.show()
    application.processEvents()

    image = widget.grab().toImage()

    assert QColor(image.pixel(20, 20)).name() == "#111111"
    assert QColor(image.pixel(60, 20)).name() != "#111111"
    widget.close()


def test_occupancy_only_hides_and_restores_retained_board_state(
    application: QApplication,
) -> None:
    widget = ChessboardWidget()
    widget.resize(320, 320)
    widget.set_pieces({(0, 0): "r"})
    widget.set_occupied_squares(
        {(0, 0), (0, 1), (0, 2)},
        observed_colours={(0, 0): "white", (0, 1): "black"},
    )
    widget.set_illegal_source((0, 1))
    widget.show()
    application.processEvents()
    normal = widget.grab().toImage()

    widget.set_occupancy_only(True)
    application.processEvents()
    occupancy = widget.grab().toImage()

    assert widget.occupancy_only
    assert occupancy.pixelColor(20, 20).name() == "#ffffff"
    assert occupancy.pixelColor(60, 20).name() == "#000000"
    assert occupancy.pixelColor(100, 20).name() == "#808080"
    assert occupancy != normal
    assert widget.pieces == {(0, 0): "r"}
    assert widget.illegal_source == (0, 1)

    widget.set_occupancy_only(False)
    application.processEvents()
    assert widget.grab().toImage() == normal
    widget.set_occupancy_only(True)
    widget.set_occupied_squares({(0, 0)})
    assert widget.grab().toImage().pixelColor(20, 20).name() == "#808080"
    widget.set_occupied_squares(())
    assert not widget.occupied_squares
    assert widget.grab().toImage().pixelColor(20, 20).name() != "#808080"
    widget.close()


def test_widget_renders_standard_cburnett_position(
    application: QApplication,
) -> None:
    widget = ChessboardWidget()
    widget.resize(320, 320)
    widget.set_occupied_squares({(6, 0)})
    widget.set_pieces(standard_position())
    widget.show()
    application.processEvents()

    image = widget.grab().toImage()

    assert len(widget.pieces) == 32
    assert QColor(image.pixel(20, 260)).name() != "#111111"
    widget.close()


def test_widget_persists_last_move_source_and_destination_highlight(
    application: QApplication,
) -> None:
    widget = ChessboardWidget()
    widget.resize(320, 320)
    widget.set_last_move(((4, 4), (5, 4)))
    widget.show()
    application.processEvents()

    image = widget.grab().toImage()

    assert widget.last_move == ((4, 4), (5, 4))
    assert QColor(image.pixel(180, 180)).name() == "#00ff00"
    assert QColor(image.pixel(180, 220)).name() == "#00ff00"
    assert QColor(image.pixel(220, 180)).name() == LICHESS_DARK.name()

    widget.set_last_move(((3, 0), (2, 0)))
    assert widget.last_move == ((3, 0), (2, 0))
    widget.set_last_move(None)
    assert widget.last_move is None
    with pytest.raises(ValueError, match="inside the 8x8 board"):
        widget.set_last_move(((4, 4), (8, 4)))
    widget.close()


def test_widget_marks_illegal_source_without_moving_piece(
    application: QApplication,
) -> None:
    widget = ChessboardWidget()
    widget.resize(320, 320)
    position = standard_position()
    widget.set_pieces(position)
    widget.set_illegal_source((7, 6))
    widget.show()
    application.processEvents()

    image = widget.grab().toImage()
    marked_square_colors = {
        QColor(image.pixel(x, y)).name()
        for x in range(240, 280)
        for y in range(280, 320)
    }

    assert widget.illegal_source == (7, 6)
    assert widget.pieces == position
    assert LICHESS_ILLEGAL.name() in marked_square_colors
    widget.set_illegal_source(None)
    assert widget.illegal_source is None
    with pytest.raises(ValueError, match="inside the 8x8 board"):
        widget.set_illegal_source((8, 0))
    widget.close()


def test_widget_marks_multiple_reconciliation_squares(
    application: QApplication,
) -> None:
    widget = ChessboardWidget()
    widget.resize(320, 320)
    widget.set_reconciliation_squares({(0, 0), (7, 7)})
    widget.show()
    application.processEvents()

    image = widget.grab().toImage()

    assert widget.reconciliation_squares == frozenset({(0, 0), (7, 7)})
    assert QColor(image.pixel(20, 20)).name() == LICHESS_ILLEGAL.name()
    assert QColor(image.pixel(300, 300)).name() == LICHESS_ILLEGAL.name()
    with pytest.raises(ValueError, match="inside the 8x8 board"):
        widget.set_reconciliation_squares({(8, 0)})
    widget.close()


def test_widget_shows_pending_legal_move_in_white(
    application: QApplication,
) -> None:
    widget = ChessboardWidget()
    widget.resize(320, 320)
    widget.set_guidance_move(((1, 1), (3, 2)))
    widget.show()
    application.processEvents()

    image = widget.grab().toImage()

    assert widget.guidance_move == ((1, 1), (3, 2))
    assert QColor(image.pixel(60, 60)).name() == "#ffffff"
    assert QColor(image.pixel(100, 140)).name() == "#ffffff"
    widget.set_guidance_move(None)
    assert widget.guidance_move is None
    with pytest.raises(ValueError, match="inside the 8x8 board"):
        widget.set_guidance_move(((1, 1), (8, 2)))
    widget.close()


def test_widget_shows_multiple_guidance_squares_in_white(
    application: QApplication,
) -> None:
    widget = ChessboardWidget()
    widget.resize(320, 320)
    squares = ((7, 4), (7, 6), (7, 7), (7, 5))
    widget.set_guidance_squares(squares)
    widget.show()
    application.processEvents()

    image = widget.grab().toImage()

    assert widget.guidance_squares == squares
    for column in (4, 5, 6, 7):
        assert QColor(image.pixel(column * 40 + 20, 300)).name() == "#ffffff"
    widget.close()


def test_multiple_ongoing_games_require_explicit_ui_selection(
    application: QApplication,
) -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from src.chess_camera.camera_app import CameraWindow

    games = (
        OngoingGame(
            "oldGame1",
            "oldGame1abcd",
            "black",
            "unused",
            "Older opponent",
            True,
        ),
        OngoingGame(
            "jgWZLWs6",
            "jgWZLWs6abcd",
            "white",
            "unused",
            "Stockfish level 1",
            False,
        ),
    )
    selector = QComboBox()
    selector.addItem("Waiting for ongoing games...", None)
    worker = MagicMock()
    window = cast(
        CameraWindow,
        SimpleNamespace(
            _lichess_game_selector=selector,
            _lichess_worker=worker,
            _lichess_status=MagicMock(),
            _rebuild_lichess_games_menu=MagicMock(),
            _preferred_lichess_game_id="",
            _latest_lichess_game=None,
            _remember_lichess_game_selection=MagicMock(),
            _lichess_game_id=None,
            _clear_lichess_game_information=MagicMock(),
            _last_lichess_game_prompt_ids=None,
            _choose_lichess_game=MagicMock(return_value=None),
            _show_lichess_connected=MagicMock(),
        ),
    )

    CameraWindow._lichess_ongoing_games_received(window, games)

    assert selector.isEnabled()
    assert selector.count() == 3
    assert selector.currentData() is None
    worker.select_game.assert_called_once_with(None)

    selector.setCurrentIndex(selector.findData("jgWZLWs6"))
    CameraWindow._lichess_game_selection_changed(
        window,
        selector.currentIndex(),
    )

    worker.select_game.assert_called_with("jgWZLWs6")
    window._remember_lichess_game_selection.assert_called_once_with(
        "jgWZLWs6"
    )
    window._clear_lichess_game_information.assert_called_once_with(
        "Loading selected Lichess game information."
    )
    selector.close()


def test_remembered_lichess_game_is_not_replaced_by_another_game(
    application: QApplication,
) -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from src.chess_camera.camera_app import CameraWindow

    selector = QComboBox()
    worker = MagicMock()
    window = cast(
        CameraWindow,
        SimpleNamespace(
            _lichess_game_selector=selector,
            _lichess_worker=worker,
            _preferred_lichess_game_id="remembered",
            _latest_lichess_game=None,
            _remember_lichess_game_selection=MagicMock(),
            _rebuild_lichess_games_menu=MagicMock(),
            _last_lichess_game_prompt_ids=None,
            _show_lichess_connected=MagicMock(),
        ),
    )
    available = OngoingGame(
        "different",
        "differentabcd",
        "white",
        "unused",
        "Different opponent",
        True,
    )

    CameraWindow._lichess_ongoing_games_received(window, (available,))

    assert selector.currentData() is None
    assert selector.findData("different") == 1
    worker.select_game.assert_called_once_with(None)
    window._remember_lichess_game_selection.assert_not_called()
    selector.close()


def test_mated_game_is_retained_when_another_game_remains_ongoing(
    application: QApplication,
) -> None:
    from types import SimpleNamespace

    from src.chess_camera.camera_app import CameraWindow
    from src.chess_camera.lichess_client import (
        LichessGameFull,
        LichessGameState,
        LichessPlayer,
    )

    terminal = LichessGameFull(
        "finished1",
        "unused",
        LichessPlayer("white", "Local", 1500),
        LichessPlayer("black", "Remote", None),
        LichessGameState(
            (),
            "unused",
            "white",
            81_000,
            613_000,
            0,
            0,
            "mate",
            "white",
            "1-0",
        ),
    )
    available = OngoingGame(
        "older1",
        "older1abcd",
        "white",
        "unused",
        "Older opponent",
        True,
    )
    selector = QComboBox()
    worker = MagicMock()
    window = cast(
        CameraWindow,
        SimpleNamespace(
            _show_lichess_connected=MagicMock(),
            _latest_lichess_game=terminal,
            _preferred_lichess_game_id=terminal.game_id,
            _last_lichess_game_prompt_ids=frozenset(),
            _lichess_game_selector=selector,
            _start_new_lichess_game_button=MagicMock(),
            _lichess_ai_creation_thread=None,
            _pending_created_lichess_game_id=None,
            _rebuild_lichess_games_menu=MagicMock(),
            _lichess_worker=worker,
        ),
    )

    CameraWindow._lichess_ongoing_games_received(window, (available,))

    assert selector.currentData() == terminal.game_id
    assert selector.findData(available.game_id) == 1
    assert selector.isEnabled()
    worker.select_game.assert_called_once_with(terminal.game_id)
    selector.close()


def test_multiple_game_dialog_previews_position_without_hash(
    application: QApplication,
) -> None:
    from src.chess_camera.camera_app import LichessGameSelectionDialog

    game = LegalGame()
    moved = game.apply_move((6, 4), (4, 4))
    games = (
        OngoingGame(
            "oldGame1",
            "oldGame1abcd",
            "black",
            LegalGame().fen,
            "Older opponent",
            True,
        ),
        OngoingGame(
            "newGame2",
            "newGame2abcd",
            "white",
            moved.fen,
            "New opponent",
            False,
            "e2e4",
        ),
    )
    dialog = LichessGameSelectionDialog(games)

    assert dialog._board.flipped
    assert "oldGame1" not in dialog._selector.itemText(0)
    assert dialog._selector.itemText(0) == (
        "Older opponent - playing Black, your turn"
    )
    dialog._selector.setCurrentIndex(1)
    assert not dialog._board.flipped
    assert dialog.selected_game_id == "newGame2"
    assert dialog._board.pieces[(4, 4)] == "P"
    assert dialog._board.last_move == ((6, 4), (4, 4))
    assert "Opponent: New opponent." in dialog._details.text()
    dialog.close()


def test_multiple_game_popup_selection_is_applied_once(
    application: QApplication,
) -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from src.chess_camera.camera_app import CameraWindow

    games = (
        OngoingGame(
            "oldGame1",
            "oldGame1abcd",
            "black",
            LegalGame().fen,
            "Older opponent",
            True,
        ),
        OngoingGame(
            "newGame2",
            "newGame2abcd",
            "white",
            LegalGame().fen,
            "New opponent",
            False,
        ),
    )
    selector = QComboBox()
    worker = MagicMock()
    choose = MagicMock(return_value="newGame2")
    remember = MagicMock()
    window = cast(
        CameraWindow,
        SimpleNamespace(
            _lichess_game_selector=selector,
            _lichess_worker=worker,
            _preferred_lichess_game_id="",
            _latest_lichess_game=None,
            _remember_lichess_game_selection=remember,
            _rebuild_lichess_games_menu=MagicMock(),
            _last_lichess_game_prompt_ids=None,
            _choose_lichess_game=choose,
            _show_lichess_connected=MagicMock(),
        ),
    )
    remember.side_effect = lambda game_id: setattr(
        window,
        "_preferred_lichess_game_id",
        game_id,
    )

    CameraWindow._lichess_ongoing_games_received(window, games)
    CameraWindow._lichess_ongoing_games_received(window, games)

    choose.assert_called_once_with(games)
    remember.assert_called_once_with("newGame2")
    assert selector.currentData() == "newGame2"
    worker.select_game.assert_called_with("newGame2")
    selector.close()


def test_settings_lists_remembered_unavailable_device() -> None:
    from src.chess_camera.camera_app import _persistent_choice_options

    options, selected_index = _persistent_choice_options(
        (("Camera B", "b"),),
        "a",
        "Mini projector",
    )

    assert options == (
        ("Camera B", "b"),
        ("Mini projector (unavailable)", "a"),
    )
    assert selected_index == 1


def test_main_commands_are_available_from_menus(
    application: QApplication,
) -> None:
    from src.chess_camera.camera_app import CameraWindow

    class MenuTestWindow(CameraWindow):
        def __init__(self) -> None:
            QMainWindow.__init__(self)
            action_names = (
                "_snapshot_button",
                "_resume_button",
                "_live_preview_action",
                "_reconcile_button",
                "_open_projector_button",
                "_focus_pattern_button",
                "_black_projector_button",
                "_close_projector_button",
                "_show_grid_button",
                "_show_squares_button",
                "_focus_and_point_cropped_button",
                "_focus_and_point_full_button",
                "_simple_calibration_button",
                "_gray_calibration_button",
                "_adaptive_calibration_button",
                "_validate_calibration_button",
                "_cancel_calibration_button",
            )
            for name in action_names:
                setattr(self, name, QAction(name, self))
            self._game_mode_selector = QComboBox()
            self._game_mode_selector.addItem(
                "Diagnostic movement",
                "diagnostic",
            )
            self._game_mode_selector.addItem(
                "Offline legal game",
                "offline-game",
            )
            self._lichess_game_selector = QComboBox()
            self._lichess_game_selector.addItem("No ongoing games", None)
            self._lichess_connection_button = QPushButton()
            self._board_widget = ChessboardWidget()
            self._calibrator = MagicMock(active=False)
            self._calibration_result = None
            self._game_mode = "diagnostic"
            self._settings = MagicMock()
            self._settings.value.side_effect = (
                lambda _key, default, **_kwargs: default
            )
            self._create_application_menus()

        def _show_settings_dialog(self) -> None:
            return

    window = MenuTestWindow()

    assert [
        action.menu().title()
        for action in window.menuBar().actions()
        if action.menu() is not None
    ] == [
        "&File",
        "&Camera",
        "&Game",
        "&Projector",
        "&Calibration",
        "&Diagnostics",
        "&Tools",
    ]
    diagnostics_menu = window.menuBar().actions()[5].menu()
    assert diagnostics_menu is not None
    assert [action.text() for action in diagnostics_menu.actions()] == [
        "Board setup / diagnostic",
        "",
        "Capture raw camera frame",
        "Show physical occupancy only",
        "Reset obstruction baseline",
    ]
    game_menu = window.menuBar().actions()[2].menu()
    assert game_menu is not None
    assert all(action.menu() is None for action in game_menu.actions())
    assert [action.text() for action in game_menu.actions()] == [
        "Resync to Lichess",
        "Offline legal game",
        "Confirm physical board matches",
        "",
        "Connect / Disconnect",
        "Open selected game in browser",
        "",
        "No ongoing games",
    ]
    assert not window._board_widget.isEnabled()
    window._game_mode = "offline-game"
    window._game_mode_selector.setCurrentIndex(1)
    window._sync_game_mode_actions()
    assert window._board_widget.isEnabled()
    assert not window._board_widget.occupancy_only
    window._occupancy_only_action.setChecked(True)
    assert window._board_widget.occupancy_only
    tools_menu = window.menuBar().actions()[6].menu()
    assert tools_menu is not None
    assert [None if action.isSeparator() else action.text() for action in tools_menu.actions()] == [
        "Collect generated positions...",
        "Occupation Image Explorer...",
        "Capture occupation error",
        None,
        "Collect obstruction images...",
        "Obstruction Image Explorer...",
        "Record obstruction comparison...",
        "Review obstruction comparison...",
        None,
        "Train and evaluate models",
        "View gameplay diagnostics...",
        None,
        "Select board and piece set...",
        "Collect gameplay occupation images",
        "Collect gameplay obstruction images",
        "Automatic capture interval...",
    ]
    tools_actions = {action.text(): action for action in tools_menu.actions()}
    model_menu = tools_actions["Train and evaluate models"].menu()
    assert model_menu is not None
    assert [action.text() for action in model_menu.actions()] == [
        "Board Recognition evaluation...", "Obstruction AI evaluation...",
    ]
    occupation = tools_actions["Collect gameplay occupation images"]
    obstruction = tools_actions["Collect gameplay obstruction images"]
    assert occupation.isChecked() and obstruction.isChecked()
    obstruction.trigger()
    window._settings.setValue.assert_called_with("vision/collect_gameplay_obstruction", False)
    assert occupation.isChecked()
    assert not window._vision_tools.collect_gameplay_obstruction
    occupation.trigger()
    window._settings.setValue.assert_called_with("vision/collect_gameplay_occupation", False)
    assert not window._vision_tools.collect_gameplay_occupation
    capture_error = next(action for action in tools_menu.actions() if action.text() == "Capture occupation error")
    assert capture_error.shortcut().toString() == "Ctrl+Shift+O"
    assert window._settings_action.text() == "Settings..."
    camera_actions = {
        action.text()
        for action in window.menuBar().actions()[1].menu().actions()
        if not action.isSeparator()
    }
    assert {
        "_snapshot_button",
        "_resume_button",
        "_live_preview_action",
        "_reconcile_button",
    } <= camera_actions
    projector_menu = window.menuBar().actions()[3].menu()
    assert projector_menu is not None
    assert [
        "<separator>" if action.isSeparator() else action.text()
        for action in projector_menu.actions()
    ] == [
        "_open_projector_button",
        "_focus_pattern_button",
        "_black_projector_button",
        "_close_projector_button",
        "<separator>",
        "_show_grid_button",
        "_show_squares_button",
    ]
    calibration_menu = window.menuBar().actions()[4].menu()
    assert calibration_menu is not None
    assert [
        "<separator>" if action.isSeparator() else action.text()
        for action in calibration_menu.actions()
    ] == [
        "Focus and point camera",
        "_simple_calibration_button",
        "_gray_calibration_button",
        "_adaptive_calibration_button",
        "_validate_calibration_button",
        "<separator>",
        "_cancel_calibration_button",
    ]
    focus_and_point_menu = calibration_menu.actions()[0].menu()
    assert focus_and_point_menu is not None
    assert [action.text() for action in focus_and_point_menu.actions()] == [
        "_focus_and_point_cropped_button",
        "_focus_and_point_full_button",
    ]
    clicked = MagicMock()
    window._lichess_connection_button.clicked.connect(clicked)
    next(
        action
        for action in game_menu.actions()
        if action.text() == "Connect / Disconnect"
    ).trigger()
    clicked.assert_called_once()
    window._lichess_game_selector.clear()
    window._lichess_game_selector.addItem("Game one", "game-1")
    window._lichess_game_selector.addItem("Game two", "game-2")
    window._lichess_game_selector.setCurrentIndex(1)
    window._rebuild_lichess_games_menu()
    game_actions = game_menu.actions()
    assert all(action.menu() is None for action in game_actions)
    assert [action.text() for action in game_actions[-2:]] == [
        "Game one",
        "Game two",
    ]
    assert game_actions[-2].isCheckable()
    assert not game_actions[-2].isChecked()
    assert game_actions[-1].isChecked()
    assert "Start new Lichess game" not in {
        action.text() for action in game_menu.actions()
    }
    window.deleteLater()


def test_lichess_control_button_has_icon_accessibility_and_placeholder_state(
    application: QApplication,
) -> None:
    from src.chess_camera.camera_app import (
        _configure_lichess_control_button,
    )

    button = QToolButton()

    _configure_lichess_control_button(
        button,
        "↶",
        "Request takeback",
        "Request takeback (not implemented)",
        enabled=False,
    )

    assert button.text() == "↶"
    assert button.accessibleName() == "Request takeback"
    assert button.toolTip() == "Request takeback (not implemented)"
    assert not button.isEnabled()
    assert button.autoRaise()
    button.close()


def test_ai_game_dialog_uses_requested_development_defaults(
    application: QApplication,
) -> None:
    from src.chess_camera.camera_app import LichessAiGameDialog

    dialog = LichessAiGameDialog(
        level=4,
        color="white",
        clock_enabled=True,
        clock_limit_seconds=600,
        clock_increment_seconds=5,
    )

    assert dialog.configuration == (4, "white", 600, 5)
    clock_limit = dialog.findChild(QComboBox, "lichessClockLimit")
    clock_increment = dialog.findChild(
        QComboBox, "lichessClockIncrement"
    )
    assert clock_limit is not None
    assert clock_increment is not None
    assert clock_limit.findData(0) >= 0
    assert clock_limit.findData(5400) >= 0
    assert clock_limit.findData(10800) >= 0
    assert clock_limit.findText("Custom") == -1
    clock_limit.setCurrentIndex(clock_limit.findData(0))
    assert clock_increment.findData(0) == -1
    assert dialog.configuration == (4, "white", 0, 5)
    dialog.close()


def test_new_lichess_game_saves_confirmed_choices_but_not_cancelled_edits(
    application: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from PySide6.QtWidgets import QDialog

    from src.chess_camera.camera_app import CameraWindow, LichessAiGameDialog

    class SetupTestWindow(CameraWindow):
        def __init__(self) -> None:
            QMainWindow.__init__(self)
            self._settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
            self._latest_lichess_state = None
            self._lichess_ai_creation_thread = None
            self._pending_created_lichess_game_id = None
            self._lichess_worker = None
            self.connect_attempts = 0

        def _toggle_lichess_connection(self) -> None:
            self.connect_attempts += 1

    def confirm(dialog: LichessAiGameDialog) -> int:
        dialog._level.setValue(7)
        dialog._color.setCurrentIndex(dialog._color.findData("black"))
        dialog._clock_limit.setCurrentIndex(dialog._clock_limit.findData(120))
        dialog._clock_increment.setCurrentIndex(dialog._clock_increment.findData(3))
        dialog._clock_enabled.setChecked(False)
        assert dialog.configuration == (7, "black", None, None)
        return QDialog.DialogCode.Accepted

    def cancel(dialog: LichessAiGameDialog) -> int:
        assert dialog.preferences == (7, "black", False, 120, 3)
        dialog._level.setValue(2)
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(LichessAiGameDialog, "exec", confirm)
    window = SetupTestWindow()
    window._start_new_lichess_game()
    assert window.connect_attempts == 1

    monkeypatch.setattr(LichessAiGameDialog, "exec", cancel)
    reopened = SetupTestWindow()
    reopened._start_new_lichess_game()
    reopened._start_new_lichess_game()
    assert reopened.connect_attempts == 0


def test_legacy_lichess_clock_preset_migrates_to_separate_values(
    tmp_path: Path,
) -> None:
    from src.chess_camera.camera_app import _stored_lichess_ai_clock

    settings = QSettings(
        str(tmp_path / "settings.ini"),
        QSettings.Format.IniFormat,
    )
    settings.setValue("lichess/ai_clock", "15+10")

    assert _stored_lichess_ai_clock(settings) == (True, 900, 10)


def test_lichess_ai_defaults_apply_and_cancel_transactionally(
    application: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from PySide6.QtGui import QScreen
    from PySide6.QtWidgets import (
        QCheckBox,
        QDialog,
        QDialogButtonBox,
        QGroupBox,
        QLabel,
        QSpinBox,
    )

    from src.chess_camera import camera_app
    from src.chess_camera.camera_app import CameraWindow
    from src.chess_camera.projector import ProjectorWindow

    class SettingsTestWindow(CameraWindow):
        def __init__(self) -> None:
            QMainWindow.__init__(self)
            self._settings = QSettings(
                str(tmp_path / "settings.ini"),
                QSettings.Format.IniFormat,
            )
            self._devices = []
            self._screens = list(application.screens())
            self._camera_selector = QComboBox()
            self._projector_selector = QComboBox()
            self._save_diagnostics = QCheckBox()
            self._lichess_status = QLabel("Disconnected")
            self._promotion_mode = "auto-queen"
            self._project_turn_indicator = True
            self._board_illumination_percent = 20
            self._projector_window = ProjectorWindow()

        def _refresh_projector_screens(
            self,
            screens: list[QScreen],
        ) -> None:
            self._screens = screens

        def _set_promotion_mode(self, mode: str) -> None:
            assert mode == "auto-queen"

        def _set_project_turn_indicator(self, enabled: bool) -> None:
            self._project_turn_indicator = enabled
            self._settings.setValue(
                "chess/project_turn_indicator",
                enabled,
            )

    window = SettingsTestWindow()
    window._board_model_path = "existing-file.onnx"
    from src.chess_camera import board_model_library, obstruction_model_library
    from src.chess_camera.board_evaluation import _digest_artifact

    library = tmp_path / "library"
    window._settings.setValue(board_model_library.ROOT_SETTING, str(library))

    def publish(run):
        run.artifact.parent.mkdir(exist_ok=True)
        run.artifact.write_bytes(b"model")
        run.artifact.with_suffix(".json").write_text("{}", encoding="utf-8")
        digests = _digest_artifact(run.artifact)
        assert digests is not None
        board_model_library.write_approval(run.directory, digests)
        return board_model_library.approval_key(run.directory), digests[0]

    board_run = board_model_library.create_run(library, "residual-60e-mild")
    board_key, board_digest = publish(board_run)
    other_board_key, _ = publish(board_model_library.create_run(library, "residual-none"))
    changed = board_model_library.create_run(library, "residual-mild")
    publish(changed)
    changed.artifact.with_suffix(".json").write_text('{"changed":true}', encoding="utf-8")
    board_model_library.create_run(library, "current-512-mild", status="trained")
    select_model = MagicMock()
    monkeypatch.setattr(window, "_select_board_recognition_model", select_model)

    obstruction_root = tmp_path / "obstruction"
    window._settings.setValue(obstruction_model_library.ROOT_SETTING, str(obstruction_root))
    obstruction_run = obstruction_model_library.create_run(obstruction_root, "multiscale-60e-mild")
    obstruction_key, obstruction_digest = publish(obstruction_run)
    other_obstruction_key, _ = publish(obstruction_model_library.create_run(obstruction_root, "multiscale-none"))
    select_obstruction = MagicMock()
    monkeypatch.setattr(window, "_select_obstruction_model", select_obstruction)
    vision_tools = MagicMock()
    vision_tools.board_experiment_ready.return_value = False
    window._vision_tools = vision_tools
    invocation = 0

    def interact(dialog: QDialog) -> int:
        nonlocal invocation
        assert all(
            label.text() != "Disconnected"
            for label in dialog.findChildren(QLabel)
        )
        defaults = next(
            group
            for group in dialog.findChildren(QGroupBox)
            if group.title() == "New AI game defaults"
        )
        level = next(
            spin
            for spin in defaults.findChildren(QSpinBox)
            if not spin.objectName()
        )
        clock_limit = defaults.findChild(
            QComboBox, "lichessDefaultClockLimit"
        )
        clock_increment = defaults.findChild(
            QComboBox, "lichessDefaultClockIncrement"
        )
        combos = defaults.findChildren(QComboBox)
        color = next(combo for combo in combos if combo.findData("random") >= 0)
        clock_enabled = next(
            checkbox
            for checkbox in defaults.findChildren(QCheckBox)
            if checkbox.text() == "Use a clock"
        )
        assert level is not None
        assert clock_limit is not None
        assert clock_increment is not None
        board_illumination = dialog.findChild(
            QSpinBox,
            "boardIlluminationPercent",
        )
        assert board_illumination is not None
        clock_offset = dialog.findChild(QSpinBox, "projectorClockOffsetPercent")
        assert clock_offset is not None
        show_last_move = dialog.findChild(QCheckBox, "showProjectedLastMove")
        assert show_last_move is not None
        if invocation == 0:
            assert (
                level.value(),
                color.currentData(),
                clock_enabled.isChecked(),
                clock_limit.currentData(),
                clock_increment.currentData(),
            ) == (
                4,
                "white",
                True,
                600,
                5,
            )
            assert board_illumination.value() == 20
            assert clock_offset.value() == 0
            assert not show_last_move.isChecked()
            level.setValue(6)
            board_illumination.setValue(35)
            clock_offset.setValue(75)
            show_last_move.setChecked(True)
            color.setCurrentIndex(color.findData("black"))
            clock_limit.setCurrentIndex(clock_limit.findData(5400))
            clock_increment.setCurrentIndex(
                clock_increment.findData(30)
            )
            model = dialog.findChild(QComboBox, "boardRecognitionModel")
            assert model is not None
            assert {model.itemData(i) for i in range(model.count())} == {"", board_key, other_board_key}
            assert model.currentIndex() == -1
            model.setCurrentIndex(model.findData(board_key))
            assert "up to 60 epochs" in model.currentText() and board_run.directory.name in model.currentText()
            obstruction_model = dialog.findChild(QComboBox, "obstructionRecognitionModel")
            assert obstruction_model is not None
            assert {obstruction_model.itemData(i) for i in range(obstruction_model.count())} == {
                "", obstruction_key, other_obstruction_key,
            }
            assert obstruction_model.currentText() == "Board-edge motion (legacy)"
            obstruction_model.setCurrentIndex(obstruction_model.findData(obstruction_key))
            buttons = dialog.findChild(QDialogButtonBox)
            assert buttons is not None
            apply_button = buttons.button(
                QDialogButtonBox.StandardButton.Apply
            )
            assert apply_button is not None
            apply_button.click()
            select_model.assert_called_once_with(str(board_run.artifact), board_digest, selection=board_key)
            select_obstruction.assert_called_once_with(
                str(obstruction_run.artifact), obstruction_digest, selection=obstruction_key,
            )
        else:
            assert board_illumination.value() == 35
            assert clock_offset.value() == 75
            assert show_last_move.isChecked()
            board_illumination.setValue(70)
            clock_offset.setValue(125)
            show_last_move.setChecked(False)
            level.setValue(2)
            color.setCurrentIndex(color.findData("random"))
            clock_enabled.setChecked(False)
        invocation += 1
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(QDialog, "exec", interact)

    window._show_settings_dialog()
    window._show_settings_dialog()

    assert window._projector_window.show_last_move
    assert window._settings.value("projector/show_last_move", type=bool) is True
    assert window._settings.value("lichess/ai_level", type=int) == 6
    assert window._settings.value("lichess/ai_color") == "black"
    assert (
        window._settings.value(
            "projector/board_illumination_percent",
            type=int,
        )
        == 35
    )
    assert window._board_illumination_percent == 35
    assert window._settings.value("projector/clock_offset_percent", type=int) == 75
    assert window._projector_window.clock_offset_percent == 75
    assert (
        window._settings.value("lichess/ai_clock_enabled", type=bool) is True
    )
    assert (
        window._settings.value(
            "lichess/ai_clock_limit_seconds", type=int
        )
        == 5400
    )
    assert (
        window._settings.value(
            "lichess/ai_clock_increment_seconds", type=int
        )
        == 30
    )
    window.deleteLater()


def test_interaction_panel_font_is_readable(
    application: QApplication,
) -> None:
    from PySide6.QtWidgets import QLabel, QWidget

    from src.chess_camera.camera_app import _set_readable_interaction_font

    panel = QWidget()
    _set_readable_interaction_font(panel)
    status = QLabel("Camera status", panel)

    assert status.font().pointSize() >= 12
    panel.close()


def test_main_window_geometry_restores_previous_size(
    application: QApplication,
) -> None:
    from src.chess_camera.camera_app import _restore_window_geometry

    previous = QMainWindow()
    previous.resize(700, 500)
    stored = previous.saveGeometry()
    restored = QMainWindow()
    restored.resize(320, 240)

    assert _restore_window_geometry(restored, stored)
    assert restored.size() == previous.size()

    previous.close()
    restored.close()


def test_main_window_placement_restores_screen_position_and_size(
    application: QApplication,
    tmp_path: Path,
) -> None:
    from src.chess_camera.camera_app import (
        _restore_window_placement,
        _save_window_placement,
    )

    settings = QSettings(
        str(tmp_path / "window-placement.ini"),
        QSettings.Format.IniFormat,
    )
    screen = application.primaryScreen()
    assert screen is not None
    available = screen.availableGeometry()
    expected_x = available.x() + 80
    expected_y = available.y() + 90
    expected_width = min(700, available.width() - 80)
    expected_height = min(500, available.height() - 90)
    previous = QMainWindow()
    previous.setGeometry(
        expected_x,
        expected_y,
        expected_width,
        expected_height,
    )

    _save_window_placement(previous, settings)

    restored = QMainWindow()
    restored.resize(320, 240)
    assert _restore_window_placement(restored, settings)
    assert restored.geometry().getRect() == (
        expected_x,
        expected_y,
        expected_width,
        expected_height,
    )

    previous.close()
    restored.close()
