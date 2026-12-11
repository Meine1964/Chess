"""Canonical whole-board images and transactional vision datasets."""

from __future__ import annotations

import hashlib
import json
import random
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Collection, Generator, Literal, Sequence
from uuid import UUID, uuid4

import cv2
import numpy as np

from .board_detector import FloatArray, ImageArray
from .chess_position import PieceCode, Position

CANONICAL_SQUARES = 12
BOARD_OFFSET_SQUARES = 2
DEFAULT_PIXELS_PER_SQUARE = 128
CANONICAL_IMAGE_SIZE = CANONICAL_SQUARES * DEFAULT_PIXELS_PER_SQUARE
JPEG_QUALITY = 95
DATASET_VERSION = 1
DATASET_FILENAME = "vision.sqlite3"

CaptureTask = Literal["board", "obstruction"]
VerificationStatus = Literal[
    "unverified", "partially_verified", "verified", "rejected"
]
CaptureType = Literal[
    "generated", "gameplay", "verified_error", "diagnostic"
]
ObstructionLabel = Literal["clear", "obstructed", "unknown"]
STANDARD_PIECE_INVENTORY: dict[PieceCode, int] = {
    "K": 1,
    "Q": 1,
    "R": 2,
    "B": 2,
    "N": 2,
    "P": 8,
    "k": 1,
    "q": 1,
    "r": 2,
    "b": 2,
    "n": 2,
    "p": 8,
}
STANDARD_EQUIPMENT_INVENTORY: dict[str, int] = {
    f"{colour}_{name}": count
    for colour, pieces in (
        ("white", {"king": 1, "queen": 1, "rook": 2, "bishop": 2,
                   "knight": 2, "pawn": 8}),
        ("black", {"king": 1, "queen": 1, "rook": 2, "bishop": 2,
                   "knight": 2, "pawn": 8}),
    )
    for name, count in pieces.items()
}


def generated_training_position(
    previous: Position | None = None,
    *,
    random_source: random.Random | None = None,
) -> Position:
    """Generate a fresh layout differing on at least 16 occupied/empty squares."""
    generator = random_source or random.Random()
    occupied = previous if previous is not None else {}
    minimum_changes = 16 if previous is not None else 0
    minimum_count = max(1, minimum_changes - len(occupied))
    if minimum_count <= 5 and generator.randrange(5) == 0:
        count = generator.randint(minimum_count, 5)
    else:
        count = generator.randint(max(8, minimum_count), 24)
    pieces: list[PieceCode] = [
        piece
        for piece, count in STANDARD_PIECE_INVENTORY.items()
        for _ in range(count)
    ]
    generator.shuffle(pieces)
    squares = [(row, column) for row in range(8) for column in range(8)]
    generator.shuffle(squares)
    # Each square occupied in both layouts subtracts two occupancy changes.
    overlap_budget = (len(occupied) + count - minimum_changes) // 2
    position: Position = {}
    for square in squares:
        if square in occupied:
            if not overlap_budget:
                continue
            overlap_budget -= 1
        position[square] = pieces[len(position)]
        if len(position) == count:
            break
    return position


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def fen_piece_placement(position: Position) -> str:
    ranks: list[str] = []
    for row in range(8):
        rank: list[str] = []
        empty = 0
        for column in range(8):
            piece = position.get((row, column))
            if piece is None:
                empty += 1
                continue
            if empty:
                rank.append(str(empty))
                empty = 0
            rank.append(piece)
        if empty:
            rank.append(str(empty))
        ranks.append("".join(rank))
    return "/".join(ranks)


def parse_fen_piece_placement(value: str) -> Position:
    ranks = value.split("/")
    if len(ranks) != 8:
        raise ValueError("FEN piece placement must contain eight ranks.")
    position: Position = {}
    allowed = frozenset("KQRBNPkqrbnp")
    for row, rank in enumerate(ranks):
        column = 0
        for token in rank:
            if token.isdigit():
                count = int(token)
                if count not in range(1, 9):
                    raise ValueError("FEN empty-square runs must be from 1 to 8.")
                column += count
            elif token in allowed:
                if column >= 8:
                    raise ValueError("FEN rank contains more than eight squares.")
                position[(row, column)] = token  # type: ignore[assignment]
                column += 1
            else:
                raise ValueError(f"Invalid FEN piece token: {token}")
        if column != 8:
            raise ValueError("Every FEN rank must describe eight squares.")
    return position


def _validate_frame_and_grid(frame: ImageArray, grid: FloatArray) -> None:
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Canonical capture requires a uint8 BGR camera frame.")
    if grid.shape != (9, 9, 2) or not np.isfinite(grid).all():
        raise ValueError("Canonical capture requires a finite 9x9 camera grid.")
    corners = np.asarray(grid[[0, 0, 8, 8], [0, 8, 8, 0]], np.float32)
    if not cv2.isContourConvex(corners) or abs(cv2.contourArea(corners)) < 64:
        raise ValueError("Board corners must define a nondegenerate convex board.")


def canonical_board_image(
    frame: ImageArray,
    grid: FloatArray,
    white_quarter_turns: int,
    *,
    pixels_per_square: int = DEFAULT_PIXELS_PER_SQUARE,
    source_clearance: int = 4,
) -> ImageArray:
    """Return a complete unmasked 12x12 view in White-player orientation."""
    _validate_frame_and_grid(frame, grid)
    if white_quarter_turns not in range(4):
        raise ValueError("White orientation must be a quarter-turn count.")
    if not 32 <= pixels_per_square <= 256:
        raise ValueError("Pixels per square must be between 32 and 256.")
    if source_clearance < 0:
        raise ValueError("Source clearance cannot be negative.")

    p = pixels_per_square
    size = CANONICAL_SQUARES * p
    source = np.asarray(
        grid[[0, 0, 8, 8], [0, 8, 8, 0]],
        dtype=np.float32,
    )
    destination = np.asarray(
        [[2 * p, 2 * p], [10 * p, 2 * p], [10 * p, 10 * p], [2 * p, 10 * p]],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(source, destination)
    inverse = np.linalg.inv(transform)
    normalized_corners = np.asarray(
        [[[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]]],
        dtype=np.float32,
    )
    camera_corners = cv2.perspectiveTransform(
        normalized_corners,
        inverse.astype(np.float32),
    )[0]
    height, width = frame.shape[:2]
    if (
        np.any(camera_corners[:, 0] < source_clearance)
        or np.any(camera_corners[:, 1] < source_clearance)
        or np.any(camera_corners[:, 0] > width - 1 - source_clearance)
        or np.any(camera_corners[:, 1] > height - 1 - source_clearance)
    ):
        raise ValueError(
            "The camera must show the board plus two square-widths outside "
            "every edge."
        )

    image = cv2.warpPerspective(
        frame,
        transform,
        (size, size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )
    valid = cv2.warpPerspective(
        np.full(frame.shape[:2], 255, np.uint8),
        transform,
        (size, size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )
    if not np.all(valid == 255):
        raise ValueError("Canonical 12x12 capture has incomplete camera coverage.")
    return np.ascontiguousarray(
        np.rot90(image, white_quarter_turns),
        dtype=np.uint8,
    )


def board_region(canonical: ImageArray) -> ImageArray:
    if (
        canonical.dtype != np.uint8
        or canonical.ndim != 3
        or canonical.shape[2] != 3
        or canonical.shape[0] != canonical.shape[1]
        or canonical.shape[0] % CANONICAL_SQUARES
    ):
        raise ValueError("A square uint8 12x12 canonical image is required.")
    p = canonical.shape[0] // CANONICAL_SQUARES
    return canonical[2 * p : 10 * p, 2 * p : 10 * p].copy()


@dataclass(frozen=True)
class RegisteredEquipment:
    equipment_id: int
    name: str | None
    notes: str | None
    image_path: str | None


@dataclass(frozen=True)
class StoredCapture:
    capture_id: str
    task: CaptureTask
    image_path: str
    image_sha256: str
    fen_piece_placement: str | None
    requested_fen_piece_placement: str | None
    verification_status: VerificationStatus
    training_mask: tuple[bool, ...]
    obstruction_label: ObstructionLabel | None
    capture_type: CaptureType
    captured_at: str
    frame_timestamp: str
    session_id: str
    board_id: int
    piece_set_id: int
    metadata: dict[str, object]

    @property
    def verified_squares(self) -> frozenset[int]:
        return _verified_square_indices(self.metadata.get("verified_squares"))


def _verified_square_indices(values: object) -> frozenset[int]:
    if not isinstance(values, list):
        return frozenset()
    return frozenset(index for index in values if type(index) is int and 0 <= index < 64)


class WholeBoardDataset:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.path = self.root / DATASET_FILENAME
        with self._connect() as connection:
            row = connection.execute(
                "SELECT version, identity FROM dataset"
            ).fetchone()
        if row is None or row[0] != DATASET_VERSION:
            raise ValueError("Unsupported or incomplete whole-board dataset.")
        self.identity = UUID(str(row[1])).hex
        self._restore_reviewed_gameplay_masks()

    @staticmethod
    def _accepted_gameplay_mask(
        connection: sqlite3.Connection, capture_id: str, mask: Sequence[bool],
    ) -> list[bool]:
        if all(mask):
            return list(mask)
        excluded = set()
        for previous, current in connection.execute(
            "SELECT previous_value, new_value FROM capture_revisions "
            "WHERE capture_id=? AND field='training_mask'",
            (capture_id,),
        ):
            excluded.update(
                index for index, (before, after) in enumerate(
                    zip(json.loads(previous), json.loads(current), strict=True)
                ) if before and not after
            )
        return [included or index not in excluded for index, included in enumerate(mask)]

    def _restore_reviewed_gameplay_masks(self) -> None:
        query = (
            "SELECT id, training_mask FROM captures WHERE task='board' "
            "AND capture_type='gameplay' AND verification='partially_verified' "
            "AND instr(training_mask, 'false') > 0 "
            "AND json_array_length(metadata, '$.verified_squares')=64 "
            "AND json_extract(metadata, '$.review_pending_acceptance') IS NOT 1"
        )
        with self._connect() as connection, connection:
            if connection.execute(query + " LIMIT 1").fetchone() is None:
                return
            connection.execute("BEGIN IMMEDIATE")
            for capture_id, previous in connection.execute(query).fetchall():
                mask = json.loads(previous)
                accepted = self._accepted_gameplay_mask(connection, capture_id, mask)
                if accepted == mask:
                    continue
                updated = json.dumps(accepted)
                connection.execute(
                    "UPDATE captures SET training_mask=? WHERE id=?", (updated, capture_id),
                )
                connection.execute(
                    "INSERT INTO capture_revisions VALUES (?, ?, ?, ?, ?)",
                    (capture_id, "training_mask", previous, updated, utc_now()),
                )

    @classmethod
    def create(cls, root: Path) -> "WholeBoardDataset":
        root = root.resolve()
        root.mkdir(parents=True, exist_ok=True)
        (root / "images").mkdir(exist_ok=True)
        path = root / DATASET_FILENAME
        if path.exists():
            return cls(root)
        with path.open("xb"):
            pass
        try:
            with closing(sqlite3.connect(path)) as connection, connection:
                connection.executescript(
                    """
                    PRAGMA foreign_keys=ON;
                    CREATE TABLE dataset(version INTEGER NOT NULL, identity TEXT NOT NULL);
                    CREATE TABLE boards(
                        id INTEGER PRIMARY KEY,
                        name TEXT,
                        notes TEXT,
                        image_path TEXT);
                    CREATE TABLE piece_sets(
                        id INTEGER PRIMARY KEY,
                        name TEXT,
                        notes TEXT,
                        inventory TEXT NOT NULL,
                        image_path TEXT);
                    CREATE TABLE captures(
                        id TEXT PRIMARY KEY,
                        task TEXT NOT NULL,
                        image_path TEXT NOT NULL,
                        image_sha256 TEXT NOT NULL,
                        image_size INTEGER NOT NULL,
                        fen TEXT,
                        requested_fen TEXT,
                        verification TEXT NOT NULL,
                        training_mask TEXT NOT NULL,
                        obstruction_label TEXT,
                        capture_type TEXT NOT NULL,
                        captured_at TEXT NOT NULL,
                        frame_timestamp TEXT NOT NULL,
                        session TEXT NOT NULL,
                        board_id INTEGER NOT NULL REFERENCES boards(id),
                        piece_set_id INTEGER NOT NULL REFERENCES piece_sets(id),
                        metadata TEXT NOT NULL);
                    CREATE TABLE capture_revisions(
                        capture_id TEXT NOT NULL REFERENCES captures(id) ON DELETE CASCADE,
                        field TEXT NOT NULL,
                        previous_value TEXT,
                        new_value TEXT,
                        changed_at TEXT NOT NULL);
                    CREATE TABLE predictions(
                        capture_id TEXT NOT NULL REFERENCES captures(id) ON DELETE CASCADE,
                        model_digest TEXT NOT NULL,
                        task TEXT NOT NULL,
                        payload TEXT NOT NULL,
                        inferred_at TEXT NOT NULL,
                        PRIMARY KEY(capture_id, model_digest, task, inferred_at));
                    CREATE TABLE partitions(
                        capture_id TEXT NOT NULL REFERENCES captures(id) ON DELETE CASCADE,
                        task TEXT NOT NULL,
                        partition TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        PRIMARY KEY(capture_id, task));
                    CREATE INDEX captures_session ON captures(session);
                    """
                )
                connection.execute(
                    "INSERT INTO dataset VALUES (?, ?)",
                    (DATASET_VERSION, uuid4().hex),
                )
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        return cls(root)

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        try:
            connection = sqlite3.connect(self.path)
        except sqlite3.Error as error:
            raise ValueError(f"Could not open whole-board dataset: {error}") from error
        try:
            connection.execute("PRAGMA foreign_keys=ON")
            yield connection
        finally:
            connection.close()

    def register_board(
        self,
        board_id: int,
        *,
        name: str | None = None,
        notes: str | None = None,
        image_path: str | None = None,
    ) -> None:
        self._register_equipment("boards", board_id, name, notes, image_path, None)

    def register_piece_set(
        self,
        piece_set_id: int,
        inventory: dict[str, int],
        *,
        name: str | None = None,
        notes: str | None = None,
        image_path: str | None = None,
    ) -> None:
        allowed = {f"{colour}_{piece}" for colour in ("white", "black") for piece in (
            "king", "queen", "rook", "bishop", "knight", "pawn"
        )}
        if set(inventory) - allowed or any(
            type(count) is not int or count < 0 for count in inventory.values()
        ):
            raise ValueError("Piece-set inventory is invalid.")
        self._register_equipment(
            "piece_sets",
            piece_set_id,
            name,
            notes,
            image_path,
            json.dumps(inventory, sort_keys=True),
        )

    def _register_equipment(
        self,
        table: str,
        equipment_id: int,
        name: str | None,
        notes: str | None,
        image_path: str | None,
        inventory: str | None,
    ) -> None:
        if type(equipment_id) is not int or equipment_id < 1:
            raise ValueError("Equipment numbers must be positive integers.")
        if table not in ("boards", "piece_sets"):
            raise ValueError("Unknown equipment type.")
        columns = "id, name, notes, image_path"
        values: tuple[object, ...] = (equipment_id, name, notes, image_path)
        if table == "piece_sets":
            columns = "id, name, notes, inventory, image_path"
            values = (equipment_id, name, notes, inventory or "{}", image_path)
        with self._connect() as connection, connection:
            connection.execute(
                f"INSERT INTO {table}({columns}) VALUES "
                f"({','.join('?' for _ in values)}) "
                f"ON CONFLICT(id) DO UPDATE SET "
                + ", ".join(
                    f"{column}=excluded.{column}"
                    for column in columns.split(", ")[1:]
                ),
                values,
            )

    def save_board_capture(
        self,
        image: ImageArray,
        position: Position,
        *,
        requested_position: Position | None,
        verification_status: VerificationStatus,
        training_mask: Sequence[bool],
        capture_type: CaptureType,
        frame_timestamp: str,
        session_id: str,
        board_id: int,
        piece_set_id: int,
        metadata: dict[str, object] | None = None,
    ) -> str:
        fen = fen_piece_placement(position)
        requested = (
            None if requested_position is None
            else fen_piece_placement(requested_position)
        )
        return self._save_capture(
            "board",
            image,
            fen=fen,
            requested_fen=requested,
            verification_status=verification_status,
            training_mask=training_mask,
            obstruction_label=None,
            capture_type=capture_type,
            frame_timestamp=frame_timestamp,
            session_id=session_id,
            board_id=board_id,
            piece_set_id=piece_set_id,
            metadata=metadata or {},
        )

    def save_obstruction_capture(
        self,
        image: ImageArray,
        label: ObstructionLabel,
        *,
        verification_status: VerificationStatus,
        capture_type: CaptureType,
        frame_timestamp: str,
        session_id: str,
        board_id: int,
        piece_set_id: int,
        metadata: dict[str, object] | None = None,
    ) -> str:
        if label not in ("clear", "obstructed", "unknown"):
            raise ValueError("Invalid obstruction label.")
        return self._save_capture(
            "obstruction",
            image,
            fen=None,
            requested_fen=None,
            verification_status=verification_status,
            training_mask=(),
            obstruction_label=label,
            capture_type=capture_type,
            frame_timestamp=frame_timestamp,
            session_id=session_id,
            board_id=board_id,
            piece_set_id=piece_set_id,
            metadata=metadata or {},
        )

    def _save_capture(
        self,
        task: CaptureTask,
        image: ImageArray,
        *,
        fen: str | None,
        requested_fen: str | None,
        verification_status: VerificationStatus,
        training_mask: Sequence[bool],
        obstruction_label: ObstructionLabel | None,
        capture_type: CaptureType,
        frame_timestamp: str,
        session_id: str,
        board_id: int,
        piece_set_id: int,
        metadata: dict[str, object],
    ) -> str:
        if verification_status not in (
            "unverified", "partially_verified", "verified", "rejected"
        ):
            raise ValueError("Invalid verification status.")
        if capture_type not in (
            "generated", "gameplay", "verified_error", "diagnostic"
        ):
            raise ValueError("Invalid capture type.")
        if task == "board" and len(training_mask) != 64:
            raise ValueError("Board captures require a 64-square training mask.")
        if (
            image.dtype != np.uint8
            or image.ndim != 3
            or image.shape != (CANONICAL_IMAGE_SIZE, CANONICAL_IMAGE_SIZE, 3)
        ):
            raise ValueError("Stored captures must use the canonical image shape.")
        try:
            encoded_ok, encoded = cv2.imencode(
                ".jpg",
                image,
                (cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY),
            )
        except cv2.error as error:
            raise ValueError(f"Could not encode canonical image: {error}") from error
        if not encoded_ok:
            raise ValueError("Could not encode canonical image.")
        payload = encoded.tobytes()
        digest = hashlib.sha256(payload).hexdigest()
        capture_id = uuid4().hex
        relative = Path("images") / f"{capture_id}.jpg"
        destination = self.root / relative
        temporary = destination.with_suffix(".tmp")
        try:
            temporary.write_bytes(payload)
            decoded = cv2.imread(str(temporary), cv2.IMREAD_COLOR)
            if decoded is None or decoded.shape != image.shape:
                raise ValueError("Encoded canonical image could not be verified.")
            temporary.replace(destination)
            with self._connect() as connection, connection:
                connection.execute(
                    """
                    INSERT INTO captures VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        capture_id,
                        task,
                        relative.as_posix(),
                        digest,
                        len(payload),
                        fen,
                        requested_fen,
                        verification_status,
                        json.dumps([bool(value) for value in training_mask]),
                        obstruction_label,
                        capture_type,
                        utc_now(),
                        frame_timestamp,
                        session_id,
                        board_id,
                        piece_set_id,
                        json.dumps(metadata, allow_nan=False, sort_keys=True),
                    ),
                )
        except BaseException:
            temporary.unlink(missing_ok=True)
            destination.unlink(missing_ok=True)
            raise
        return capture_id

    def captures(
        self, task: CaptureTask | None = None, *, capture_id: str | None = None,
    ) -> list[StoredCapture]:
        query = (
            "SELECT id, task, image_path, image_sha256, fen, requested_fen, "
            "verification, training_mask, obstruction_label, capture_type, "
            "captured_at, frame_timestamp, session, board_id, piece_set_id, metadata "
            "FROM captures"
        )
        conditions = []
        parameters = []
        if task is not None:
            conditions.append("task=?")
            parameters.append(task)
        if capture_id is not None:
            conditions.append("id=?")
            parameters.append(capture_id)
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY captured_at, id"
        with self._connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return [
            StoredCapture(
                str(row[0]),
                str(row[1]),  # type: ignore[arg-type]
                str(row[2]),
                str(row[3]),
                None if row[4] is None else str(row[4]),
                None if row[5] is None else str(row[5]),
                str(row[6]),  # type: ignore[arg-type]
                tuple(bool(value) for value in json.loads(str(row[7]))),
                None if row[8] is None else str(row[8]),  # type: ignore[arg-type]
                str(row[9]),  # type: ignore[arg-type]
                str(row[10]),
                str(row[11]),
                str(row[12]),
                int(row[13]),
                int(row[14]),
                json.loads(str(row[15])),
            )
            for row in rows
        ]

    def image(self, capture: StoredCapture) -> ImageArray:
        path = (self.root / capture.image_path).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Capture image path escapes the dataset.")
        try:
            payload = path.read_bytes()
        except OSError as error:
            raise ValueError(f"Could not read canonical image: {error}") from error
        if hashlib.sha256(payload).hexdigest() != capture.image_sha256:
            raise ValueError("Canonical image hash does not match the dataset.")
        image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape != (
            CANONICAL_IMAGE_SIZE,
            CANONICAL_IMAGE_SIZE,
            3,
        ):
            raise ValueError("Canonical image is corrupt or has an invalid shape.")
        return np.asarray(image, dtype=np.uint8)

    def delete_capture(self, capture_id: str) -> None:
        staged_image: Path | None = None
        image_path = self.root / "images" / f"{capture_id}.jpg"
        try:
            with self._connect() as connection, connection:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    "SELECT image_path FROM captures WHERE id=?", (capture_id,),
                ).fetchone()
                if row is None:
                    raise ValueError("Capture does not exist.")
                if (
                    image_path.parent != self.root / "images"
                    or Path(row[0]) != image_path.relative_to(self.root)
                    or image_path.resolve() != image_path
                ):
                    raise ValueError("The capture does not point to its own dataset image.")
                staging = image_path.with_name(f".{uuid4().hex}.deleting")
                try:
                    image_path.rename(staging)
                except FileNotFoundError:
                    pass
                else:
                    staged_image = staging
                connection.execute("DELETE FROM captures WHERE id=?", (capture_id,))
        except (OSError, sqlite3.Error):
            if staged_image is not None:
                staged_image.rename(image_path)
            raise
        if staged_image is not None:
            try:
                staged_image.unlink()
            except OSError as error:
                raise OSError(
                    f"Capture removed, but the staged image could not be deleted: {error}"
                ) from error

    def capture_equipment(
        self,
    ) -> tuple[list[tuple[int, str | None]], list[tuple[int, str | None]]]:
        with self._connect() as connection:
            boards = connection.execute(
                "SELECT id, name FROM boards ORDER BY id"
            ).fetchall()
            piece_sets = connection.execute(
                "SELECT id, name FROM piece_sets ORDER BY id"
            ).fetchall()
        return boards, piece_sets

    def edit_capture_properties(
        self,
        capture_id: str,
        *,
        board_id: int,
        piece_set_id: int,
        illumination: int | None,
        notes: str,
    ) -> None:
        if illumination is not None and not 0 <= illumination <= 100:
            raise ValueError(
                "Projector illumination must be between 0 and 100%."
            )
        with self._connect() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT board_id, piece_set_id, metadata, task FROM captures WHERE id=?",
                (capture_id,),
            ).fetchone()
            if row is None:
                raise ValueError("Capture does not exist.")
            if connection.execute(
                "SELECT 1 FROM boards WHERE id=?", (board_id,),
            ).fetchone() is None or connection.execute(
                "SELECT 1 FROM piece_sets WHERE id=?", (piece_set_id,),
            ).fetchone() is None:
                raise ValueError("Select a registered board and piece set.")
            metadata = json.loads(row[2])
            notes = notes.strip()
            changed_at = utc_now()
            for field, previous, current in (
                ("board_id", row[0], board_id),
                ("piece_set_id", row[1], piece_set_id),
                (
                    "illumination_level",
                    metadata.get("illumination_level"),
                    illumination,
                ),
                ("notes", metadata.get("notes") or None, notes or None),
            ):
                if previous != current:
                    if row[3] == "board":
                        metadata["review_pending_acceptance"] = True
                    connection.execute(
                        "INSERT INTO capture_revisions VALUES (?, ?, ?, ?, ?)",
                        (
                            capture_id, field, json.dumps(previous),
                            json.dumps(current), changed_at,
                        ),
                    )
            for key, value in (
                ("illumination_level", illumination), ("notes", notes or None),
            ):
                if value is None:
                    metadata.pop(key, None)
                else:
                    metadata[key] = value
            connection.execute(
                "UPDATE captures SET board_id=?, piece_set_id=?, metadata=? WHERE id=?",
                (
                    board_id, piece_set_id,
                    json.dumps(metadata, allow_nan=False, sort_keys=True),
                    capture_id,
                ),
            )

    def review_board_capture(
        self,
        capture_id: str,
        position: Position,
        training_mask: Sequence[bool],
        status: VerificationStatus,
        *,
        verified_squares: Collection[int] | None = None,
        accept_image: bool = False,
    ) -> None:
        if len(training_mask) != 64:
            raise ValueError("Board review requires a 64-square training mask.")
        if verified_squares is not None and any(
            type(index) is not int or not 0 <= index < 64 for index in verified_squares
        ):
            raise ValueError("Verified squares must be inside the board.")
        if status not in (
            "unverified", "partially_verified", "verified", "rejected"
        ):
            raise ValueError("Invalid verification status.")
        fen = fen_piece_placement(position)
        mask = [bool(value) for value in training_mask]
        with self._connect() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT task, fen, training_mask, verification, metadata, capture_type "
                "FROM captures WHERE id=?",
                (capture_id,),
            ).fetchone()
            if row is None or row[0] != "board":
                raise ValueError("Board capture does not exist.")
            changed_at = utc_now()
            metadata = json.loads(row[4])
            previous_verified = sorted(_verified_square_indices(metadata.get("verified_squares")))
            if accept_image:
                verified_squares = range(64)
                if row[5] == "gameplay" and status == "partially_verified":
                    mask = self._accepted_gameplay_mask(connection, capture_id, mask)
            elif verified_squares is None:
                previous_position = parse_fen_piece_placement(row[1])
                verified_squares = {
                    index for index in previous_verified
                    if previous_position.get(divmod(index, 8)) == position.get(divmod(index, 8))
                }
            verified = sorted(set(verified_squares))
            if verified:
                metadata["verified_squares"] = verified
            else:
                metadata.pop("verified_squares", None)
            mask_json = json.dumps(mask)
            for field, previous, current in (
                ("fen", row[1], fen),
                ("training_mask", row[2], mask_json),
                ("verification", row[3], status),
                ("verified_squares", json.dumps(previous_verified), json.dumps(verified)),
            ):
                if previous != current:
                    if field != "verification":
                        metadata["review_pending_acceptance"] = True
                    connection.execute(
                        "INSERT INTO capture_revisions VALUES (?, ?, ?, ?, ?)",
                        (capture_id, field, previous, current, changed_at),
                    )
            if accept_image:
                metadata.pop("review_pending_acceptance", None)
            connection.execute(
                "UPDATE captures SET fen=?, training_mask=?, verification=?, metadata=? "
                "WHERE id=?",
                (fen, mask_json, status, json.dumps(metadata, sort_keys=True), capture_id),
            )

    def review_obstruction_capture(
        self,
        capture_id: str,
        label: ObstructionLabel,
        status: VerificationStatus,
    ) -> None:
        if label not in ("clear", "obstructed", "unknown"):
            raise ValueError("Invalid obstruction label.")
        if status not in (
            "unverified", "partially_verified", "verified", "rejected"
        ):
            raise ValueError("Invalid verification status.")
        with self._connect() as connection, connection:
            row = connection.execute(
                "SELECT task, obstruction_label, verification "
                "FROM captures WHERE id=?",
                (capture_id,),
            ).fetchone()
            if row is None or row[0] != "obstruction":
                raise ValueError("Obstruction capture does not exist.")
            changed_at = utc_now()
            for field, previous, current in (
                ("obstruction_label", row[1], label),
                ("verification", row[2], status),
            ):
                if previous != current:
                    connection.execute(
                        "INSERT INTO capture_revisions VALUES (?, ?, ?, ?, ?)",
                        (capture_id, field, previous, current, changed_at),
                    )
            connection.execute(
                "UPDATE captures SET obstruction_label=?, verification=? "
                "WHERE id=?",
                (label, status, capture_id),
            )

    def save_prediction(
        self,
        capture_id: str,
        model_digest: str,
        task: CaptureTask,
        payload: dict[str, object],
    ) -> None:
        if not model_digest:
            raise ValueError("Prediction model digest is required.")
        with self._connect() as connection, connection:
            if connection.execute(
                "SELECT 1 FROM captures WHERE id=?",
                (capture_id,),
            ).fetchone() is None:
                raise ValueError("Prediction capture does not exist.")
            connection.execute(
                "INSERT INTO predictions VALUES (?, ?, ?, ?, ?)",
                (
                    capture_id,
                    model_digest,
                    task,
                    json.dumps(payload, allow_nan=False, sort_keys=True),
                    utc_now(),
                ),
            )

    def freeze_partition(
        self,
        task: CaptureTask,
        partition: Literal["validation", "test"],
        capture_ids: Sequence[str],
    ) -> frozenset[str]:
        selected = frozenset(capture_ids)
        if not selected:
            raise ValueError("A partition must contain at least one capture.")
        with self._connect() as connection, connection:
            existing = frozenset(
                str(row[0])
                for row in connection.execute(
                    "SELECT capture_id FROM partitions "
                    "WHERE task=? AND partition=?",
                    (task, partition),
                )
            )
            if existing and existing != selected:
                raise ValueError("The dataset partition is already assigned.")
            rows = connection.execute(
                "SELECT id, task FROM captures "
                f"WHERE id IN ({','.join('?' for _ in selected)})",
                tuple(selected),
            ).fetchall()
            if len(rows) != len(selected) or any(row[1] != task for row in rows):
                raise ValueError("Partition captures do not match the task.")
            for capture_id in selected:
                connection.execute(
                    "INSERT OR IGNORE INTO partitions VALUES (?, ?, ?, ?)",
                    (capture_id, task, partition, utc_now()),
                )
        return selected

    def partition_ids(
        self,
        task: CaptureTask,
        partition: Literal["validation", "test"],
    ) -> frozenset[str]:
        with self._connect() as connection:
            return frozenset(
                str(row[0])
                for row in connection.execute(
                    "SELECT capture_id FROM partitions "
                    "WHERE task=? AND partition=?",
                    (task, partition),
                )
            )

    def non_test_captures(self, task: CaptureTask) -> list[StoredCapture]:
        captures = self.captures(task)
        test_ids = self.partition_ids(task, "test")
        if not test_ids:
                return captures
        test_sessions = {
            capture.session_id for capture in captures if capture.capture_id in test_ids
        }
        validation_ids = self.partition_ids(task, "validation")
        if any(
            capture.capture_id in validation_ids and capture.session_id in test_sessions
            for capture in captures
        ):
            raise ValueError("A capture session cannot be in both validation and test.")
        return [capture for capture in captures if capture.session_id not in test_sessions]
