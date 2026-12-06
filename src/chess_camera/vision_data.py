"""Normalized camera images and an isolated, transactional vision dataset."""

import hashlib
import json
import shutil
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator, Literal
from uuid import UUID, uuid4

import cv2
import numpy as np
from numpy.typing import NDArray

from .board_detector import FloatArray, ImageArray

SampleKind = Literal["occupancy", "hand"]
Mask = NDArray[np.uint8]
LABELS: dict[str, tuple[str, ...]] = {
    "occupancy": ("empty", "occupied", "unknown"),
    "hand": ("clear", "crossing", "unknown"),
}
PIECE_COLOURS = ("white", "black", "none", "unknown")
PIECE_TYPES = ("king", "queen", "rook", "bishop", "knight", "pawn", "none", "unknown")
SQUARE_COLOURS = ("light", "dark", "unknown")
BOARD_ORIENTATIONS = (
    "Unknown", "White at bottom", "White at left", "White at top", "White at right",
)
SquareInputField = Literal["square_colour"]
TrainingTask = Literal["occupancy", "piece-colour"]
TrainingPartition = Literal["validation"]
DATASET_FILENAME = "vision.sqlite3"
DATASET_VERSION = 3
HAND_IMAGE_SIZE = 512
JPEG_QUALITY = 95


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def display_quarter_turns(metadata: dict[str, object]) -> int | None:
    if "display_orientation" in metadata:
        orientation = metadata["display_orientation"]
        if orientation in BOARD_ORIENTATIONS[1:]:
            return BOARD_ORIENTATIONS.index(str(orientation)) - 1
        return None
    turns = metadata.get("quarter_turns")
    return turns if type(turns) is int and turns in range(4) else None


def square_colour_input(metadata: dict[str, object]) -> str:
    value = metadata.get("square_colour", "unknown")
    return str(value) if value in SQUARE_COLOURS else "unknown"


@dataclass(frozen=True)
class NormalizedView:
    image: ImageArray
    valid: Mask
    transform: NDArray[np.float64]
    pixels_per_square: int

    def square(self, row: int, column: int) -> tuple[ImageArray, Mask]:
        if not (0 <= row < 8 and 0 <= column < 8):
            raise ValueError("Target square must be inside the board.")
        p = self.pixels_per_square
        x, y = round((column + 1.5) * p), round((row + 1.5) * p)
        return (
            self.image[y : y + 2 * p, x : x + 2 * p].copy(),
            self.valid[y : y + 2 * p, x : x + 2 * p].copy(),
        )

    def ring(self) -> tuple[ImageArray, Mask]:
        p = self.pixels_per_square
        image, mask = self.image.copy(), self.valid.copy()
        image[3 * p : 9 * p, 3 * p : 9 * p] = 0
        mask[3 * p : 9 * p, 3 * p : 9 * p] = 0
        return image, mask


def normalize_view(
    frame: ImageArray, grid: FloatArray, pixels_per_square: int = 100
) -> NormalizedView:
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("A uint8 BGR camera image is required.")
    if grid.shape != (9, 9, 2) or not np.isfinite(grid).all():
        raise ValueError("A finite 9x9 camera grid is required.")
    if pixels_per_square < 16 or pixels_per_square > 200:
        raise ValueError("Pixels per square must be between 16 and 200.")
    source = np.asarray(grid[[0, 0, 8, 8], [0, 8, 8, 0]], np.float32)
    if not cv2.isContourConvex(source) or abs(cv2.contourArea(source)) < 64:
        raise ValueError("Board corners must define a nondegenerate convex board.")
    p = pixels_per_square
    destination = np.asarray(
        [[2 * p, 2 * p], [10 * p, 2 * p], [10 * p, 10 * p], [2 * p, 10 * p]],
        np.float32,
    )
    transform = cv2.getPerspectiveTransform(source, destination)
    size = 12 * p
    image = cv2.warpPerspective(
        frame, transform, (size, size),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
    )
    # Linear interpolation requires a completely observed source footprint.
    valid = cv2.warpPerspective(
        np.full(frame.shape[:2], 255, np.uint8),
        transform, (size, size), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )
    valid = np.where(valid == 255, 255, 0).astype(np.uint8)
    image[valid == 0] = 0
    return NormalizedView(
        np.asarray(image, dtype=np.uint8), valid,
        np.asarray(transform, dtype=np.float64), p,
    )


def coverage(mask: Mask) -> float:
    return float(np.count_nonzero(mask) / mask.size)


def ring_coverage(view: NormalizedView) -> dict[str, float]:
    p = view.pixels_per_square
    return {
        "top": coverage(view.valid[: 3 * p]),
        "bottom": coverage(view.valid[9 * p :]),
        "left": coverage(view.valid[:, : 3 * p]),
        "right": coverage(view.valid[:, 9 * p :]),
    }


@dataclass(frozen=True)
class VisionSample:
    kind: SampleKind
    label: str
    images: dict[str, ImageArray | Mask]
    metadata: dict[str, object]
    session_id: str
    demo: bool = False


@dataclass(frozen=True)
class StoredSample:
    sample_id: str
    kind: SampleKind
    label: str
    original_label: str
    session_id: str
    demo: bool
    metadata: dict[str, object]
    reviewed: bool
    created_at: str

    @property
    def training_targets(self) -> dict[str, bool]:
        known = not self.demo and self.label != "unknown"
        if self.kind == "occupancy":
            return {"occupancy": known}
        return {"current_obstruction": known}

    @property
    def local_capture_day(self) -> str:
        captured = datetime.fromisoformat(self.created_at)
        if captured.tzinfo is None or captured.utcoffset() is None:
            raise ValueError("Stored sample creation time must include a UTC offset.")
        return captured.date().isoformat()


class VisionDataset:
    """Connections are short lived; never recreate a missing external dataset."""

    def __init__(self, root: Path) -> None:
        self.path = root.resolve() / DATASET_FILENAME
        with self._connect() as connection:
            row = connection.execute(
                "SELECT version, identity FROM dataset"
            ).fetchone()
            if row is None or row[0] != DATASET_VERSION:
                raise ValueError("Unsupported or incomplete vision dataset.")
            self.identity = UUID(str(row[1])).hex
            if self.identity != row[1]:
                raise ValueError("Invalid dataset identity.")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS training_partitions(
                    task TEXT NOT NULL,
                    sample TEXT NOT NULL REFERENCES samples(id) ON DELETE CASCADE,
                    partition TEXT NOT NULL,
                    created TEXT NOT NULL,
                    PRIMARY KEY(task, sample))
                """
            )

    @property
    def revision(self) -> tuple[int, int]:
        try:
            status = self.path.stat()
        except OSError as error:
            raise ValueError(f"Could not inspect the vision dataset: {error}") from error
        return status.st_mtime_ns, status.st_size

    @classmethod
    def create(cls, root: Path) -> "VisionDataset":
        if root.resolve().is_relative_to((Path.cwd() / "diagnostics").resolve()):
            raise ValueError(
                "Choose a directory outside diagnostics; diagnostic retention can delete it."
            )
        root.mkdir(parents=True, exist_ok=True)
        path = root / DATASET_FILENAME
        if path.exists():
            return cls(root)
        # Exclusive file creation avoids overwriting an existing dataset.
        with path.open("xb"):
            pass
        try:
            with closing(sqlite3.connect(path)) as connection, connection:
                connection.executescript(
                    """
                    PRAGMA foreign_keys = ON;
                    CREATE TABLE dataset(version INTEGER, identity TEXT);
                    CREATE TABLE assets(
                        hash TEXT PRIMARY KEY,
                        path TEXT NOT NULL UNIQUE,
                        bytes INTEGER NOT NULL);
                    CREATE TABLE samples(
                        id TEXT PRIMARY KEY, kind TEXT NOT NULL,
                        label TEXT NOT NULL, original_label TEXT NOT NULL,
                        session TEXT NOT NULL, demo INTEGER NOT NULL,
                        metadata TEXT NOT NULL, created TEXT NOT NULL,
                        reviewed INTEGER NOT NULL DEFAULT 0);
                    CREATE TABLE sample_assets(
                        sample TEXT REFERENCES samples(id) ON DELETE CASCADE,
                        role TEXT NOT NULL, hash TEXT REFERENCES assets(hash),
                        PRIMARY KEY(sample, role));
                    CREATE TABLE revisions(
                        sample TEXT REFERENCES samples(id) ON DELETE CASCADE,
                        label TEXT NOT NULL, created TEXT NOT NULL);
                    CREATE TABLE deletions(
                        sample TEXT PRIMARY KEY, reason TEXT, created TEXT);
                    CREATE TABLE training_partitions(
                        task TEXT NOT NULL,
                        sample TEXT NOT NULL REFERENCES samples(id) ON DELETE CASCADE,
                        partition TEXT NOT NULL,
                        created TEXT NOT NULL,
                        PRIMARY KEY(task, sample));
                    CREATE INDEX samples_session ON samples(session);
                    """
                )
                connection.execute(
                    "INSERT INTO dataset VALUES (?, ?)",
                    (DATASET_VERSION, uuid4().hex),
                )
        except (OSError, sqlite3.Error):
            path.unlink(missing_ok=True)
            raise
        return cls(root)

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        connection = sqlite3.connect(
            self.path.as_uri() + "?mode=rw", uri=True, timeout=0.2
        )
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            identity = getattr(self, "identity", None)
            if identity is not None:
                row = connection.execute("SELECT identity FROM dataset").fetchone()
                if row is None or row[0] != identity:
                    raise ValueError("The selected dataset identity changed.")
            with connection:
                yield connection
        finally:
            connection.close()

    def save(
        self,
        samples: list[VisionSample],
        quota_bytes: int,
        *,
        reviewed: bool = False,
    ) -> list[str]:
        encoded: list[
            tuple[
                VisionSample,
                dict[str, ImageArray | Mask],
                dict[str, tuple[str, bytes, str]],
            ]
        ] = []
        for sample in samples:
            if sample.kind not in LABELS or sample.label not in LABELS[sample.kind]:
                raise ValueError("Invalid sample label.")
            roles = set(sample.images)
            expected = (
                {"crop", "valid"}
                if sample.kind == "occupancy"
                else {"current", "current_valid"}
            )
            if roles != expected:
                raise ValueError("Missing or unexpected sample image roles.")
            for role, image in sample.images.items():
                if image.dtype != np.uint8:
                    raise ValueError("Sample images must use uint8 pixels.")
                if "valid" in role:
                    if image.ndim != 2:
                        raise ValueError("Validity masks must be two dimensional.")
                elif image.ndim != 3 or image.shape[2] != 3:
                    raise ValueError("Colour assets must have three channels.")
            pairs = (
                [("crop", "valid")] if sample.kind == "occupancy" else
                [("current", "current_valid")]
            )
            for image_role, mask_role in pairs:
                if sample.images[image_role].shape[:2] != sample.images[mask_role].shape:
                    raise ValueError("Image and validity mask dimensions differ.")
            stored_images = dict(sample.images)
            if sample.kind == "hand":
                stored_images = {
                    role: np.asarray(cv2.resize(
                        image,
                        (HAND_IMAGE_SIZE, HAND_IMAGE_SIZE),
                        interpolation=(
                            cv2.INTER_NEAREST
                            if "valid" in role
                            else cv2.INTER_AREA
                        ),
                    ), dtype=np.uint8)
                    for role, image in sample.images.items()
                }
            assets: dict[str, tuple[str, bytes, str]] = {}
            for role, image in stored_images.items():
                extension = ".png" if "valid" in role else ".jpg"
                parameters = (
                    []
                    if extension == ".png"
                    else [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
                )
                success, encoded_image = cv2.imencode(
                    extension, image, parameters,
                )
                if not success:
                    raise ValueError(f"Could not encode {role}.")
                data = encoded_image.tobytes()
                assets[role] = (
                    hashlib.sha256(data).hexdigest(), data, extension,
                )
            encoded.append((sample, stored_images, assets))
        estimated = sum(
            len(data)
            for _, _, assets in encoded
            for _, data, _ in assets.values()
        )
        if shutil.disk_usage(self.path.parent).free < estimated + 8_000_000:
            raise OSError("Insufficient free space on the dataset drive.")
        identifiers: list[str] = []
        new_asset_paths: list[Path] = []
        try:
            with self._connect() as connection:
                for sample, stored_images, assets in encoded:
                    identifier = uuid4().hex
                    captured_at = datetime.now().astimezone()
                    created = captured_at.isoformat()
                    date_directory = self.path.parent / captured_at.date().isoformat()
                    connection.execute(
                        "INSERT INTO samples VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (identifier, sample.kind, sample.label, sample.label,
                         sample.session_id, int(sample.demo),
                         json.dumps({
                             **sample.metadata,
                             "asset_shapes": {
                                 role: list(image.shape)
                                 for role, image in stored_images.items()
                             },
                         }, allow_nan=False), created, int(reviewed)),
                    )
                    if reviewed:
                        connection.execute(
                            "INSERT INTO revisions VALUES (?, ?, ?)",
                            (identifier, sample.label, created),
                        )
                    for role, (digest, data, extension) in assets.items():
                        existing = connection.execute(
                            "SELECT path FROM assets WHERE hash=?",
                            (digest,),
                        ).fetchone()
                        if existing is None:
                            relative_path = (
                                Path(captured_at.date().isoformat())
                                / f"{identifier}-{role}{extension}"
                            )
                            asset_path = self.path.parent / relative_path
                            date_directory.mkdir(parents=True, exist_ok=True)
                            temporary_path = asset_path.with_suffix(
                                extension + ".tmp"
                            )
                            try:
                                temporary_path.write_bytes(data)
                                temporary_path.replace(asset_path)
                            finally:
                                temporary_path.unlink(missing_ok=True)
                            new_asset_paths.append(asset_path)
                            connection.execute(
                                "INSERT INTO assets VALUES (?, ?, ?)",
                                (digest, str(relative_path), len(data)),
                            )
                        connection.execute(
                            "INSERT INTO sample_assets VALUES (?, ?, ?)",
                            (identifier, role, digest),
                        )
                    identifiers.append(identifier)
                page_size = connection.execute("PRAGMA page_size").fetchone()[0]
                pages = connection.execute("PRAGMA page_count").fetchone()[0]
                free_pages = connection.execute("PRAGMA freelist_count").fetchone()[0]
                asset_bytes = connection.execute(
                    "SELECT COALESCE(SUM(bytes), 0) FROM assets"
                ).fetchone()[0]
                if asset_bytes + (pages - free_pages) * page_size > quota_bytes:
                    raise OSError("Dataset quota reached; collection paused.")
        except (OSError, ValueError, sqlite3.Error):
            for path in new_asset_paths:
                path.unlink(missing_ok=True)
            raise
        return identifiers

    def records(self, *, training_only: bool = False) -> list[StoredSample]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT s.id, kind, label, original_label, session, demo, "
                "metadata, created, reviewed FROM samples s "
                "ORDER BY created, s.rowid"
            ).fetchall()
        result: list[StoredSample] = []
        for row in rows:
            item = self._stored_sample(row)
            if not training_only or any(item.training_targets.values()):
                result.append(item)
        return result

    def training_partition_ids(
        self,
        task: TrainingTask,
        partition: TrainingPartition,
    ) -> frozenset[str]:
        if task not in ("occupancy", "piece-colour") or partition != "validation":
            raise ValueError("Unsupported training partition.")
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT sample FROM training_partitions "
                "WHERE task = ? AND partition = ? ORDER BY sample",
                (task, partition),
            ).fetchall()
        return frozenset(str(row[0]) for row in rows)

    def freeze_training_partition(
        self,
        task: TrainingTask,
        partition: TrainingPartition,
        sample_ids: frozenset[str],
    ) -> frozenset[str]:
        if task not in ("occupancy", "piece-colour") or partition != "validation":
            raise ValueError("Unsupported training partition.")
        if not sample_ids:
            raise ValueError("A training partition cannot be empty.")
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = frozenset(
                str(row[0])
                for row in connection.execute(
                    "SELECT sample FROM training_partitions "
                    "WHERE task = ? AND partition = ?",
                    (task, partition),
                ).fetchall()
            )
            if existing:
                if existing != sample_ids:
                    raise ValueError(
                        "The fixed training partition is already assigned."
                    )
                return existing
            placeholders = ",".join("?" for _ in sample_ids)
            rows = connection.execute(
                f"SELECT id, kind FROM samples WHERE id IN ({placeholders})",
                tuple(sample_ids),
            ).fetchall()
            if (
                len(rows) != len(sample_ids)
                or any(str(row[1]) != "occupancy" for row in rows)
            ):
                raise ValueError(
                    "Training partitions require stored piece observations."
                )
            created = utc_now()
            connection.executemany(
                "INSERT INTO training_partitions VALUES (?, ?, ?, ?)",
                (
                    (task, sample_id, partition, created)
                    for sample_id in sorted(sample_ids)
                ),
            )
        return sample_ids

    def record(self, sample_id: str) -> StoredSample:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT s.id, kind, label, original_label, session, demo, "
                "metadata, created, reviewed FROM samples s WHERE s.id = ?",
                (sample_id,),
            ).fetchone()
        if row is None:
            raise ValueError("Missing observation.")
        return self._stored_sample(row)

    @staticmethod
    def _stored_sample(row: tuple[object, ...]) -> StoredSample:
        metadata = json.loads(str(row[6]))
        kind = str(row[1])
        label = str(row[2])
        original_label = str(row[3])
        if kind == "occupancy":
            sample_kind: SampleKind = "occupancy"
        elif kind == "hand":
            sample_kind = "hand"
        else:
            raise ValueError("Invalid stored sample schema or label.")
        if (
            label not in LABELS[sample_kind]
            or original_label not in LABELS[sample_kind]
            or not isinstance(metadata, dict)
        ):
            raise ValueError("Invalid stored sample schema or label.")
        return StoredSample(
            str(row[0]),
            sample_kind,
            label,
            original_label,
            str(row[4]),
            bool(row[5]),
            metadata,
            bool(row[8]),
            str(row[7]),
        )

    def images(
        self, sample_id: str, *, roles: tuple[str, ...] | None = None,
    ) -> dict[str, ImageArray | Mask]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT role, assets.hash, path FROM sample_assets "
                "JOIN assets ON assets.hash = sample_assets.hash "
                "WHERE sample = ?",
                (sample_id,),
            ).fetchall()
        if roles is not None:
            rows = [row for row in rows if row[0] in roles]
            if {row[0] for row in rows} != set(roles):
                raise ValueError("Missing requested sample image assets.")
        if not rows:
            raise ValueError("Sample has no image assets.")
        result: dict[str, ImageArray | Mask] = {}
        for role, digest, relative_path in rows:
            path = (self.path.parent / relative_path).resolve()
            if not path.is_relative_to(self.path.parent):
                raise ValueError(f"Invalid image asset path: {role}.")
            mask = "valid" in role
            expected_suffix = ".png" if mask else ".jpg"
            if path.suffix.lower() != expected_suffix:
                raise ValueError(f"Invalid image asset format: {role}.")
            try:
                data = path.read_bytes()
            except OSError as error:
                raise ValueError(
                    f"Unreadable image asset: {role}: {error}"
                ) from error
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Corrupt image asset: {role}.")
            signature_valid = (
                data.startswith(b"\x89PNG\r\n\x1a\n")
                if mask
                else data.startswith(b"\xff\xd8\xff")
            )
            if not signature_valid:
                raise ValueError(f"Invalid image asset format: {role}.")
            image = cv2.imdecode(
                np.frombuffer(data, np.uint8),
                cv2.IMREAD_GRAYSCALE if mask else cv2.IMREAD_COLOR,
            )
            if image is None:
                raise ValueError(f"Unreadable image asset: {role}.")
            result[role] = np.asarray(image, dtype=np.uint8)
        return result

    def review(
        self, sample_id: str, label: str | None = None, *, piece_colour: str | None = None,
        piece_type: str | None = None,
    ) -> None:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT kind, metadata FROM samples WHERE id = ?", (sample_id,)
            ).fetchone()
            if row is None or label is not None and label not in LABELS[row[0]]:
                raise ValueError("Missing sample or invalid review label.")
            if label is None:
                raise ValueError("Choose a current label.")
            metadata = json.loads(row[1])
            if not isinstance(metadata, dict):
                raise ValueError("Invalid sample metadata.")
            if row[0] == "hand":
                metadata["current_label_source"] = "reviewer"
                metadata["current_label_strength"] = "reviewed"
            targets = (
                ("piece_colour", piece_colour, PIECE_COLOURS, "piece colour"),
                ("piece_type", piece_type, PIECE_TYPES, "piece type"),
            )
            for field, value, choices, title in targets:
                if value is not None and (row[0] != "occupancy" or value not in choices):
                    raise ValueError(f"Invalid {title} for this example.")
            if row[0] == "occupancy":
                colour = piece_colour if piece_colour is not None else metadata.get(
                    "piece_colour", "unknown",
                )
                kind = piece_type if piece_type is not None else metadata.get(
                    "piece_type", "unknown",
                )
                if colour not in PIECE_COLOURS or kind not in PIECE_TYPES:
                    raise ValueError("Invalid stored piece colour or type.")
                if (
                    label == "empty" and (
                        colour not in ("none", "unknown") or kind not in ("none", "unknown")
                    )
                    or label == "occupied" and (colour == "none" or kind == "none")
                ):
                    raise ValueError(
                        "Conflicting labels: empty needs none/unknown; "
                        "occupied needs a piece colour/type or unknown."
                    )
            for field, value, _choices, title in targets:
                if value is not None and value != metadata.get(field, "unknown"):
                    history = metadata.setdefault(f"{field}_revisions", [])
                    if not isinstance(history, list):
                        raise ValueError(f"Invalid {title} revision history.")
                    history.append({
                        "previous": metadata.get(field),
                        "previous_source": metadata.get(f"{field}_source"),
                        "label": value, "source": "reviewer",
                        "created": utc_now(),
                    })
                    metadata[field] = value
                    metadata[f"{field}_source"] = "reviewer"
            connection.execute(
                "UPDATE samples SET label = ?, metadata = ?, reviewed = 1 WHERE id = ?",
                (label, json.dumps(metadata, allow_nan=False), sample_id),
            )
            connection.execute(
                "INSERT INTO revisions VALUES (?, ?, ?)", (sample_id, label, utc_now())
            )

    def accept_occupancy_labels(self, sample_ids: list[str]) -> int:
        identifiers = tuple(dict.fromkeys(sample_ids))
        if not identifiers:
            return 0
        accepted = 0
        reviewed_at = utc_now()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            for sample_id in identifiers:
                row = connection.execute(
                    "SELECT kind, label, demo, reviewed FROM samples "
                    "WHERE id = ?",
                    (sample_id,),
                ).fetchone()
                if row is None:
                    raise ValueError("Missing observation.")
                kind, label, demo, reviewed = row
                if (
                    kind != "occupancy"
                    or label not in ("empty", "occupied")
                    or bool(demo)
                    or bool(reviewed)
                ):
                    continue
                connection.execute(
                    "UPDATE samples SET reviewed = 1 WHERE id = ?",
                    (sample_id,),
                )
                connection.execute(
                    "INSERT INTO revisions VALUES (?, ?, ?)",
                    (sample_id, label, reviewed_at),
                )
                accepted += 1
        return accepted

    def review_input(
        self, sample_id: str, field: SquareInputField, value: str,
    ) -> dict[str, object]:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT kind, metadata FROM samples WHERE id=?", (sample_id,),
            ).fetchone()
            if row is None:
                raise ValueError("Missing observation.")
            if row[0] != "occupancy":
                raise ValueError(
                    "Only occupancy observations have square colour input."
                )
            if field != "square_colour" or value not in SQUARE_COLOURS:
                raise ValueError("Invalid input field or value.")
            metadata = json.loads(row[1])
            if not isinstance(metadata, dict):
                raise ValueError("Invalid sample metadata.")
            history = metadata.setdefault("input_revisions", [])
            sources = metadata.setdefault("input_sources", {})
            if not isinstance(history, list) or not isinstance(sources, dict):
                raise ValueError("Invalid input revision metadata.")
            source = "reviewer"
            if value != metadata.get(field) or source != sources.get(field):
                history.append({
                    "field": field, "previous": metadata.get(field),
                    "previous_source": sources.get(field, "capture-metadata"),
                    "value": value, "source": source, "created": utc_now(),
                })
            sources[field] = source
            metadata[field] = value
            connection.execute(
                "UPDATE samples SET metadata=? WHERE id=?",
                (json.dumps(metadata, allow_nan=False), sample_id),
            )
        return metadata

    def summary(self) -> str:
        with self._connect() as connection:
            count = connection.execute("SELECT COUNT(*) FROM samples").fetchone()[0]
            page_size = connection.execute("PRAGMA page_size").fetchone()[0]
            pages = connection.execute("PRAGMA page_count").fetchone()[0]
            free_pages = connection.execute("PRAGMA freelist_count").fetchone()[0]
            asset_bytes = connection.execute(
                "SELECT COALESCE(SUM(bytes), 0) FROM assets"
            ).fetchone()[0]
        return (
            f"{count} examples; "
            f"{(asset_bytes + (pages - free_pages) * page_size) / 1_000_000:.1f} MB "
            "images and index."
        )

    def discard(
        self, *, sample_id: str | None = None,
        session_id: str | None = None, reason: str,
    ) -> int:
        if (sample_id is None) == (session_id is None):
            raise ValueError("Choose exactly one sample or session to discard.")
        field, value = ("id", sample_id) if sample_id else ("session", session_id)
        orphan_paths: list[Path] = []
        with self._connect() as connection:
            rows = connection.execute(
                f"SELECT id FROM samples WHERE {field} = ?", (value,)
            ).fetchall()
            connection.executemany(
                "INSERT OR REPLACE INTO deletions VALUES (?, ?, ?)",
                [(row[0], reason, utc_now()) for row in rows],
            )
            connection.execute(f"DELETE FROM samples WHERE {field} = ?", (value,))
            orphan_paths = [
                self.path.parent / row[0]
                for row in connection.execute(
                    "SELECT path FROM assets WHERE hash NOT IN "
                    "(SELECT hash FROM sample_assets)"
                ).fetchall()
            ]
            connection.execute(
                "DELETE FROM assets WHERE hash NOT IN (SELECT hash FROM sample_assets)"
            )
        for path in orphan_paths:
            path.unlink(missing_ok=True)
        return len(rows)

    def export_manifest(self, destination: Path) -> None:
        if destination.resolve() == self.path:
            raise ValueError("The manifest must not overwrite the dataset.")
        records = self.records()
        with self._connect() as connection:
            assets = connection.execute(
                "SELECT sample, role, sample_assets.hash, bytes "
                "FROM sample_assets JOIN assets ON assets.hash = sample_assets.hash"
            ).fetchall()
        hashes: dict[str, dict[str, object]] = {}
        for sample_id, role, digest, size in assets:
            hashes.setdefault(sample_id, {})[role] = {
                "sha256": digest, "bytes": size,
            }
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        try:
            temporary.write_text(
                "\n".join(
                    json.dumps({
                        "schema_version": DATASET_VERSION, "id": item.sample_id,
                        "kind": item.kind, "label": item.label,
                        "original_label": item.original_label,
                        "session": item.session_id, "demo": item.demo,
                        "reviewed": item.reviewed, "metadata": item.metadata,
                        "assets": hashes.get(item.sample_id, {}),
                        "training_targets": item.training_targets,
                        "square_inputs": {
                            "schema_version": DATASET_VERSION,
                            "square_colour": square_colour_input(item.metadata),
                        } if item.kind == "occupancy" else None,
                    }, allow_nan=False)
                    for item in records
                ) + "\n", encoding="utf-8",
            )
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def demonstration_samples(
    frame: ImageArray, grid: FloatArray,
) -> tuple[NormalizedView, list[VisionSample]]:
    view = normalize_view(frame, grid)
    session = "demo-" + uuid4().hex
    source_hash = hashlib.sha256(frame.tobytes()).hexdigest()
    common: dict[str, object] = {
        "source": "recorded-image-demo", "source_hash": source_hash,
        "label_source": "unreviewed-demo", "training_excluded": True,
        "pixels_per_square": view.pixels_per_square,
        "transform": view.transform.tolist(),
        "camera_grid": grid.tolist(),
        "ring_coverage": ring_coverage(view),
    }
    samples: list[VisionSample] = []
    for row, column in ((0, 0), (0, 7), (3, 3), (4, 4), (7, 0), (7, 7)):
        crop, valid = view.square(row, column)
        samples.append(VisionSample(
            "occupancy", "unknown", {"crop": crop, "valid": valid},
            {**common, "physical_square": [row, column],
             "parity": (row + column) % 2, "valid_fraction": coverage(valid)},
            session, True,
        ))
    clear, valid = view.ring()
    crossing = clear.copy()
    # Deliberately artificial, for exercising review rather than training.
    p = view.pixels_per_square
    cv2.rectangle(
        crossing,
        (5 * p, 0),
        (6 * p, 3 * p - 1),
        (80, 140, 190),
        -1,
    )
    crossing[valid == 0] = 0
    for image, label, synthetic in (
        (clear, "clear", False),
        (crossing, "crossing", True),
    ):
        samples.append(VisionSample(
            "hand", label,
            {"current": image, "current_valid": valid},
            {**common, "synthetic_overlay": synthetic,
             "label_source": "demo-proposal-not-ground-truth"},
            session, True,
        ))
    return view, samples
