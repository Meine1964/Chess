"""Controlled Board Recognition evaluation, independent of gameplay state.

Place ``benchmark.json`` at the workspace root. Example (paths are relative
to that root; a length-8 FEN placement is sufficient)::

    {"version": "chess-pc-v1", "seed": 17,
     "repeat_seed": 18, "repeat_workspace": "../seed-18",
     "environment": {"driver": "...", "projector": "off", "load": "idle"},
     "cases": [{"id": "board-a", "session": "session-a", "split": "dev",
                "condition": "clean", "image": "frames/board-a.png",
                "fen": "8/8/8/3p4/4P3/8/8/8",
                "grid": [ ... nine rows of nine [x, y] points ... ],
                "white_quarter_turns": 0}]}

Use manually reviewed ``blind`` sessions disjoint from development; never
use them for tuning or shortlisting. Where a pilot report is supplied,
its training and validation sessions cannot be reused as blind.
Stress records can reference their
original clean record via ``source_id`` and provide a perturbed grid or a
separate image. ``review_mask`` optionally supplies 64 booleans (flat
``a8-h8,...,a1-h1`` or 8x8) per case; omit it for fully reviewed boards.
Unreviewed squares are excluded from every score, and only fully reviewed
boards enter the exact-board denominator. A fixture with *no* grids
instead takes canonical, already
White-oriented 12x12 images (including the two-square margin) and yields
partial, unrankable timing. Mixing the two modes is rejected. A fixture
needs at least one clean development case. Optional ``rules`` fields lock
``occupancy_threshold`` (default .50), ``occupancy_uncertainty`` (.05),
``colour_confidence_threshold`` (.80) and ``colour_coverage`` (1.0).

Artifacts in each workspace are ``artifacts/<candidate>.onnx`` with their
runtime ``.json`` sidecars. ``repeat_seed`` and ``repeat_workspace`` are
optional but must be supplied together. Optional original PyTorch evidence
is read from ``pilot-report.json`` and
kept separate. ``results.json`` (schema 1) contains ``rows`` indexed by
candidate, optional ``repeat_rows``, ``comparison`` provenance, ``pilot``
and a ``recommendation`` snapshot. Recompute with ``recommend`` when
reading saved results: files, benchmark and runtime settings can change.
``row_statuses`` is the efficient bulk freshness API. A single-row run is
diagnostic and cannot replace any of the measurements used for an all-row
timing comparison.

``predict_*_ms`` includes crop, resize, normalization and output conversion.
``inference_*_ms`` is the runtime's measurement of the graph forward pass.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2
import numpy as np
from numpy.typing import NDArray

from .board_detector import FloatArray, ImageArray
from .board_recognition import BoardRecognitionModel
from .whole_board_data import canonical_board_image, parse_fen_piece_placement

EXTENDED_MAX_EPOCHS = 60
EXTENDED_DESIGNS = ("current-512", "multiscale", "residual", "mobilenet-v3-small", "current-384")
EXTENDED_CANDIDATES = tuple(
    f"{design}-60e-{arm}"
    for design in EXTENDED_DESIGNS
    for arm in ("none", "mild")
)
CANDIDATES = tuple(
    f"{design}-{arm}"
    for design in ("current-512", "residual", "multiscale", "mobilenet-v3-small", "current-384")
    for arm in ("none", "mild")
) + EXTENDED_CANDIDATES
CONTROL = CANDIDATES[0]
SCHEMA_VERSION = 1
WARMUP = 20
ROUNDS = 3
SAMPLES = 200


@dataclass(frozen=True)
class Rules:
    occupancy_threshold: float = 0.50
    occupancy_uncertainty: float = 0.05
    colour_confidence_threshold: float = 0.80
    colour_coverage: float = 1.0


@dataclass(frozen=True)
class Case:
    id: str
    session: str
    split: str
    condition: str
    path: Path
    grid: FloatArray | None
    turns: int
    truth: NDArray[np.int8]
    review_mask: NDArray[np.bool_]
    source_id: str | None


@dataclass(frozen=True)
class Fixture:
    version: str
    seed: int
    repeat_seed: int | None
    repeat_workspace: Path | None
    rules: Rules
    cases: tuple[Case, ...]
    image_digests: dict[Path, str]
    fingerprint: str
    environment: dict[str, Any]
    scope: str


def _json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return payload


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode("utf-8")
    ).hexdigest()


def _string(data: dict[str, Any], name: str) -> str:
    value = data.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected a nonempty {name}.")
    return value


def _fixture(workspace: Path) -> Fixture:
    data = _json(workspace / "benchmark.json")
    version = _string(data, "version")
    seed, repeat = data.get("seed", 17), data.get("repeat_seed")
    if type(seed) is not int or seed < 0 or (
        repeat is not None and (type(repeat) is not int or repeat < 0 or repeat == seed)
    ):
        raise ValueError("Benchmark seeds must be distinct nonnegative integers.")
    repeat_workspace = None
    if repeat is not None:
        repeat_workspace = (workspace / _string(data, "repeat_workspace")).resolve()
        if repeat_workspace == workspace:
            raise ValueError("Use a separate workspace for the second seed.")
    elif "repeat_workspace" in data:
        raise ValueError("repeat_workspace requires repeat_seed.")
    overrides, environment = data.get("rules", {}), data.get("environment", {})
    if not isinstance(overrides, dict) or not isinstance(environment, dict):
        raise ValueError("Benchmark rules and environment must be objects.")
    defaults = vars(Rules())
    if not overrides.keys() <= defaults.keys() or any(
        type(value) not in (float, int) or not math.isfinite(value)
        for value in overrides.values()
    ):
        raise ValueError("Invalid benchmark decision rule.")
    rules = Rules(**overrides)
    if not (
        rules.occupancy_uncertainty >= 0
        and 0 < rules.occupancy_threshold - rules.occupancy_uncertainty
        <= rules.occupancy_threshold + rules.occupancy_uncertainty < 1
        and 0.5 <= rules.colour_confidence_threshold < 1
        and 0 < rules.colour_coverage <= 1
    ):
        raise ValueError("Invalid benchmark thresholds or common colour coverage.")
    records = data.get("cases")
    if not isinstance(records, list) or not records:
        raise ValueError("Benchmark requires a nonempty cases list.")
    cases: dict[str, Case] = {}
    digests: dict[Path, str] = {}
    sessions: dict[str, str] = {}
    images: dict[str, str] = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Benchmark cases must be objects.")
        name, session = _string(record, "id"), _string(record, "session")
        split, condition = _string(record, "split"), _string(record, "condition")
        if name in cases or split not in ("dev", "blind") or condition not in ("clean", "stress"):
            raise ValueError(f"Duplicate case ID or invalid split/condition: {name}.")
        if sessions.setdefault(session, split) != split:
            raise ValueError(f"Session {session} crosses development and blind splits.")
        relative = Path(_string(record, "image"))
        path = (workspace / relative).resolve()
        if relative.anchor or not path.is_relative_to(workspace):
            raise ValueError(f"Case {name} image is outside the workspace.")
        if path not in digests:
            digests[path] = _digest(path)
        if images.setdefault(digests[path], split) != split:
            raise ValueError(f"Image for {name} crosses development and blind splits.")
        grid = None
        if record.get("grid") is not None:
            try:
                grid = np.asarray(record["grid"], dtype=np.float32)
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid camera grid in case {name}.") from error
            if grid.shape != (9, 9, 2) or not np.isfinite(grid).all():
                raise ValueError(f"Case {name} needs a finite 9x9x2 grid.")
        turns = record.get("white_quarter_turns", 0)
        if type(turns) is not int or turns not in range(4) or (grid is None and turns):
            raise ValueError(f"Invalid white_quarter_turns in case {name}.")
        truth = np.zeros((8, 8), dtype=np.int8)
        for square, piece in parse_fen_piece_placement(_string(record, "fen").split()[0]).items():
            truth[square] = 1 if piece.isupper() else 2
        mask = np.ones((8, 8), dtype=np.bool_)
        if "review_mask" in record:
            mask = np.asarray(record["review_mask"])
            if mask.shape not in ((8, 8), (64,)) or mask.dtype != np.bool_ or not mask.any():
                raise ValueError(f"Case {name} needs a 64-square boolean review mask with reviewed squares.")
            mask = mask.reshape(8, 8)
        source = _string(record, "source_id") if "source_id" in record else None
        cases[name] = Case(name, session, split, condition, path, grid, turns, truth, mask, source)
    for case in cases.values():
        if case.source_id is None:
            continue
        source_case = cases.get(case.source_id)
        if (
            case.condition != "stress" or source_case is None or source_case.condition != "clean"
            or (case.session, case.split) != (source_case.session, source_case.split)
            or not np.array_equal(case.review_mask, source_case.review_mask)
            or not np.array_equal(case.truth[case.review_mask], source_case.truth[case.review_mask])
        ):
            raise ValueError(f"Stress case {case.id} does not match its clean source.")
    modes = {case.grid is not None for case in cases.values()}
    if len(modes) != 1 or not any(
        case.split == "dev" and case.condition == "clean" for case in cases.values()
    ):
        raise ValueError("Use one fixture mode and provide clean development cases.")
    pilot_path = workspace / "pilot-report.json"
    fingerprint = _hash([
        data,
        {str(path.relative_to(workspace)): value for path, value in digests.items()},
        _digest(pilot_path) if pilot_path.is_file() else None,
    ])
    return Fixture(
        version, seed, repeat, repeat_workspace, rules, tuple(cases.values()), digests, fingerprint,
        environment, "complete" if True in modes else "partial",
    )


def _runtime(environment: dict[str, Any]) -> dict[str, Any]:
    return {
        "runtime": "OpenCV DNN",
        "opencv_version": cv2.__version__,
        "opencv_build_sha256": _hash(cv2.getBuildInformation()),
        "provider": "OpenCV CPU",
        "operator_fallback": "not applicable (CPU provider)",
        "opencv_threads": cv2.getNumThreads(),
        "hardware": {"machine": platform.machine(), "processor": platform.processor(),
                     "logical_cpus": os.cpu_count()},
        "system": platform.platform(),
        "python": platform.python_version(),
        "environment": environment,
        "implementation_sha256": [
            _digest(Path(__file__).with_name(name))
            for name in ("board_evaluation.py", "board_recognition.py", "whole_board_data.py")
        ],
        "batch_size": 1, "warmup": WARMUP, "rounds": ROUNDS, "minimum_samples": SAMPLES,
    }


def _artifact(workspace: Path, candidate: str) -> Path:
    return workspace / "artifacts" / f"{candidate}.onnx"


def _digest_artifact(path: Path) -> tuple[str, str] | None:
    try:
        return _digest(path), _digest(path.with_suffix(".json"))
    except FileNotFoundError:
        return None


def _empty_results() -> dict[str, Any]:
    return {"schema_version": SCHEMA_VERSION, "rows": {}, "repeat_rows": {},
            "comparison": None, "pilot": None, "recommendation": None}


def load_results(workspace: Path | str) -> dict[str, Any]:
    """Read saved results without running inference or changing the workspace."""
    try:
        results = _json(Path(workspace) / "results.json")
    except FileNotFoundError:
        return _empty_results()
    if results.get("schema_version") != SCHEMA_VERSION or not all(
        isinstance(results.get(key), dict) for key in ("rows", "repeat_rows")
    ):
        raise ValueError("Unsupported board evaluation results schema.")
    return results


def _status(
    artifact: Path, row: dict[str, Any] | None, fixture: Fixture | None, runtime: str | None,
) -> str:
    if not artifact.is_file() or not artifact.with_suffix(".json").is_file():
        return "unavailable"
    if row is None:
        return "not evaluated" if fixture is not None else "unavailable"
    digests = _digest_artifact(artifact)
    if fixture is None or digests is None or (
        row.get("benchmark_digest") != fixture.fingerprint
        or row.get("runtime_digest") != runtime
        or (row.get("artifact_digest"), row.get("metadata_digest")) != digests
    ):
        return "stale"
    return "current"


def row_statuses(
    workspace: Path | str, results: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Return unavailable, not evaluated, stale, or current for each primary row."""
    workspace = Path(workspace).resolve()
    if results is None:
        results = load_results(workspace)
    try:
        fixture = _fixture(workspace)
    except (OSError, ValueError):
        fixture = None
    runtime = _hash(_runtime(fixture.environment)) if fixture is not None else None
    return {
        candidate: _status(_artifact(workspace, candidate), results["rows"].get(candidate), fixture, runtime)
        for candidate in CANDIDATES
    }


def row_status(
    workspace: Path | str, candidate: str, results: dict[str, Any] | None = None,
) -> str:
    """Return the current freshness state of one candidate."""
    return row_statuses(workspace, results)[candidate]


def _decode(fixture: Fixture) -> dict[Path, ImageArray]:
    images = {}
    for path, digest in fixture.image_digests.items():
        contents = path.read_bytes()
        if hashlib.sha256(contents).hexdigest() != digest:
            raise ValueError(f"Benchmark image changed while reading: {path}.")
        image = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot decode benchmark image: {path}.")
        images[path] = image
    return images


@dataclass(frozen=True)
class Prediction:
    occupied: NDArray[np.int8]
    colour: NDArray[np.int8]
    white: NDArray[np.float32]
    occupancy: NDArray[np.float32]
    elapsed_ms: float
    predict_ms: float
    inference_ms: float | None


def _evaluate_case(
    model: BoardRecognitionModel, case: Case, frame: ImageArray, rules: Rules,
) -> Prediction:
    start = time.perf_counter_ns()
    canonical = frame if case.grid is None else canonical_board_image(frame, case.grid, case.turns)
    before_predict = time.perf_counter_ns()
    prediction = model.predict(canonical)
    after_predict = time.perf_counter_ns()
    low = rules.occupancy_threshold - rules.occupancy_uncertainty
    high = rules.occupancy_threshold + rules.occupancy_uncertainty
    occupied = np.full((8, 8), -1, dtype=np.int8)
    occupied[prediction.occupancy <= low] = 0
    occupied[prediction.occupancy >= high] = 1
    colour = np.full((8, 8), -1, dtype=np.int8)
    colour[occupied == 0] = 0
    colour[(occupied == 1) & (prediction.white <= 1 - rules.colour_confidence_threshold)] = 2
    colour[(occupied == 1) & (prediction.white >= rules.colour_confidence_threshold)] = 1
    elapsed_ms = (time.perf_counter_ns() - start) / 1e6
    return Prediction(
        occupied, colour, prediction.white, prediction.occupancy, elapsed_ms,
        (after_predict - before_predict) / 1e6, model.last_inference_ms,
    )


def _counts(
    cases: Sequence[tuple[Case, Prediction]], rules: Rules,
) -> dict[str, Any]:
    exact = reviewed_boards = reviewed_squares = 0
    false_empty = false_occupied = uncertain = colour_confident = usable_colour = 0
    colours: list[tuple[float, bool]] = []
    for case, prediction in cases:
        reviewed = case.review_mask
        occupied = reviewed & (case.truth != 0)
        empty = reviewed & (case.truth == 0)
        reviewed_squares += int(np.count_nonzero(reviewed))
        if reviewed.all():
            reviewed_boards += 1
            exact += int(np.array_equal(prediction.occupied, occupied))
        false_empty += int(np.count_nonzero(occupied & (prediction.occupied == 0)))
        false_occupied += int(np.count_nonzero(empty & (prediction.occupied == 1)))
        uncertain += int(np.count_nonzero(reviewed & (prediction.occupied < 0)))
        usable_colour += int(np.count_nonzero(occupied & (prediction.colour > 0)))
        for probability, truth in zip(prediction.white[occupied], case.truth[occupied]):
            white = float(probability)
            colour_confident += int(
                white >= rules.colour_confidence_threshold
                or white <= 1 - rules.colour_confidence_threshold
            )
            colours.append((abs(white - 0.5), (white >= 0.5) == (int(truth) == 1)))
    # Common coverage uses a fixed fraction of labelled occupied squares for
    # every model. Stable ties use fixture then square order, not the labels.
    colours.sort(key=lambda item: item[0], reverse=True)
    scored = math.ceil(len(colours) * rules.colour_coverage)
    correct = sum(item[1] for item in colours[:scored])
    return {
        "exact_boards": exact, "boards": reviewed_boards, "squares": reviewed_squares,
        "cases": len(cases), "unreviewed_squares": 64 * len(cases) - reviewed_squares,
        "occupied_squares": len(colours), "empty_squares": reviewed_squares - len(colours),
        "false_empty": false_empty, "false_occupied": false_occupied, "uncertain": uncertain,
        "occupancy_mistakes_per_100": occupancy_mistakes_per_100(
            false_empty, false_occupied, uncertain, reviewed_squares,
        ),
        "false_empty_percent": 100 * false_empty / len(colours) if colours else None,
        "false_occupied_percent": (
            100 * false_occupied / (reviewed_squares - len(colours))
            if reviewed_squares > len(colours) else None
        ),
        "colour_correct": correct, "colour_scored": scored, "colour_mistakes": scored - correct,
        "colour_confident": colour_confident, "usable_colour": usable_colour,
    }


def _accuracy(
    model: BoardRecognitionModel, cases: Sequence[Case], images: dict[Path, ImageArray], rules: Rules,
) -> dict[str, Any]:
    groups: dict[tuple[str, str], list[tuple[Case, Prediction]]] = defaultdict(list)
    for case in cases:
        prediction = _evaluate_case(model, case, images[case.path], rules)
        for probabilities in (prediction.occupancy, prediction.white):
            if not (np.isfinite(probabilities).all() and ((0 <= probabilities) & (probabilities <= 1)).all()):
                raise ValueError(f"Invalid model probabilities for {case.id}.")
        groups[case.split, case.condition].append((case, prediction))
    result: dict[str, Any] = {}
    for (split, condition), pairs in groups.items():
        group = _counts(pairs, rules)
        sessions: dict[str, list[tuple[Case, Prediction]]] = defaultdict(list)
        for case, prediction in pairs:
            sessions[case.session].append((case, prediction))
        group["sessions"] = {session: _counts(subset, rules) for session, subset in sessions.items()}
        result.setdefault(split, {})[condition] = group
    return result


def _latency(samples: Sequence[Prediction]) -> dict[str, Any]:
    def stats(values: Sequence[float]) -> tuple[float, float]:
        return statistics.median(values), float(np.percentile(values, 95))

    median, p95 = stats([sample.elapsed_ms for sample in samples])
    predict_median, predict_p95 = stats([sample.predict_ms for sample in samples])
    inference = [sample.inference_ms for sample in samples if sample.inference_ms is not None]
    inference_median, inference_p95 = stats(inference) if len(inference) == len(samples) else (None, None)
    return {
        "samples": len(samples), "median_ms": median, "p95_ms": p95,
        "predict_median_ms": predict_median, "predict_p95_ms": predict_p95,
        "inference_median_ms": inference_median, "inference_p95_ms": inference_p95,
    }


def _load_model(path: Path, seed: int) -> BoardRecognitionModel:
    metadata = _json(path.with_suffix(".json"))
    if type(metadata.get("seed")) is not int or metadata["seed"] != seed:
        raise ValueError(f"Unexpected training seed in {path.name}; expected {seed}.")
    return BoardRecognitionModel(path, measure_inference=True)


def _timed(
    paths: dict[str, Path], seed: int, fixture: Fixture, images: dict[Path, ImageArray],
    progress: Callable[[str], None],
) -> dict[str, Any]:
    names = list(paths)
    cases = [case for case in fixture.cases if case.split == "dev" and case.condition == "clean"]
    rounds: dict[str, list[dict[str, Any]]] = defaultdict(list)
    pooled: dict[str, list[Prediction]] = defaultdict(list)
    for index in range(ROUNDS):
        # Move the start by roughly a third of the field each round.
        shift = index * len(names) // ROUNDS if len(names) >= ROUNDS else index % max(1, len(names))
        for name in names[shift:] + names[:shift]:
            progress(f"Seed {seed}: {name}, timing round {index + 1}/{ROUNDS}")
            model = _load_model(paths[name], seed)

            def run(number: int) -> Prediction:
                case = cases[number % len(cases)]
                return _evaluate_case(model, case, images[case.path], fixture.rules)

            cold = run(0)
            for warmup in range(WARMUP):
                run(warmup)
            samples = [run(i) for i in range(max(SAMPLES, len(cases)))]
            pooled[name].extend(samples)
            rounds[name].append({
                **_latency(samples), "round": index + 1, "cold_ms": cold.elapsed_ms,
                "cold_predict_ms": cold.predict_ms, "cold_inference_ms": cold.inference_ms,
            })
    return {
        name: {
            **_latency(pooled[name]), "rounds": rounds[name], "scope": fixture.scope,
            "cold_ms": rounds[name][0]["cold_ms"],
        }
        for name in names
    }


def _metrics(row: dict[str, Any], split: str, condition: str) -> dict[str, Any] | None:
    return row["accuracy"].get(split, {}).get(condition)


def occupancy_mistakes_per_100(
    false_empty: int, false_occupied: int, uncertain: int, reviewed_squares: int,
) -> float | None:
    if reviewed_squares <= 0:
        return None
    return 100 * (false_empty + false_occupied + uncertain) / reviewed_squares


def _occupancy_error_rate(metric: dict[str, Any]) -> float | None:
    return occupancy_mistakes_per_100(
        metric["false_empty"], metric["false_occupied"], metric["uncertain"], metric["squares"],
    )


def _errors(metric: dict[str, Any]) -> tuple[float, int]:
    rate = _occupancy_error_rate(metric)
    return (rate if rate is not None else math.inf, metric["colour_mistakes"])


def _stress(row: dict[str, Any], split: str) -> float | None:
    metric = _metrics(row, split, "stress")
    return _occupancy_error_rate(metric) if metric is not None else None


def _pareto(rows: dict[str, Any]) -> list[str]:
    vectors = {}
    for name, row in rows.items():
        clean = _metrics(row, "dev", "clean")
        if clean is not None and row["timing"]["scope"] == "complete":
            stress = _stress(row, "dev")
            vectors[name] = (
                *_errors(clean), stress if stress is not None else math.inf, row["timing"]["p95_ms"],
            )
    return [
        name for name, vector in vectors.items()
        if not any(
            other[-1] <= vector[-1] and other != vector
            and all(left <= right for left, right in zip(other, vector))
            for other in vectors.values()
        )
    ]


def _pair(name: str) -> tuple[str, str]:
    design = name.rsplit("-", 1)[0]
    return f"{design}-none", f"{design}-mild"


def _paired(rows: dict[str, Any]) -> dict[str, Any]:
    result = {}
    for name in CANDIDATES[::2]:
        none, mild = _pair(name)
        if none not in rows or mild not in rows:
            continue
        groups = {}
        for split in ("dev", "blind"):
            for condition in ("clean", "stress"):
                a, b = _metrics(rows[none], split, condition), _metrics(rows[mild], split, condition)
                if a is not None and b is not None:
                    groups.setdefault(split, {})[condition] = {
                        key: b[key] - a[key]
                        for key in ("exact_boards", "false_empty", "false_occupied", "uncertain",
                                    "colour_correct", "colour_mistakes")
                    }
                    a_rate, b_rate = _occupancy_error_rate(a), _occupancy_error_rate(b)
                    groups[split][condition]["occupancy_mistakes_per_100"] = (
                        b_rate - a_rate if a_rate is not None and b_rate is not None else None
                    )
        result[name.rsplit("-", 1)[0]] = groups
    return result


def _compare(
    rows: dict[str, Any], repeats: dict[str, Any], *, cohort_current: bool,
) -> dict[str, Any]:
    frontier = _pareto(rows)
    shortlisted_arms = {arm for candidate in [CONTROL, *frontier] for arm in _pair(candidate)}
    shortlist = [name for name in CANDIDATES if name in shortlisted_arms and name in rows]
    result: dict[str, Any] = {
        "candidate": CONTROL, "status": "pending", "reason": "",
        "shortlist": shortlist, "frontier": frontier, "tradeoffs": {},
        "paired_jitter": {"primary": _paired(rows), "repeat": _paired(repeats)},
    }

    def finish(reason: str, status: str = "pending") -> dict[str, Any]:
        result.update(reason=reason, status=status)
        return result

    if not cohort_current or CONTROL not in rows:
        return finish("A current all-row comparison including the control is required.")
    control = rows[CONTROL]
    if control["timing"]["scope"] != "complete":
        return finish("Pre-rectified timings are partial and cannot rank deployment speed.")
    blind = _metrics(control, "blind", "clean")
    if blind is None or not blind["squares"] or not blind["colour_scored"]:
        return finish("Blind clean confirmation needs reviewed squares and labelled colours.")
    control_errors = _errors(blind)
    viable = []
    for name, row in rows.items():
        if name == CONTROL:
            continue
        metric = _metrics(row, "blind", "clean")
        if metric is None or not metric["squares"]:
            continue
        errors = _errors(metric)
        if (
            metric["colour_scored"] != blind["colour_scored"]
            or any(a > b for a, b in zip(errors, control_errors))
        ):
            if row["timing"]["p95_ms"] < control["timing"]["p95_ms"]:
                result["tradeoffs"][name] = {
                    "blind_error_deltas": [a - b for a, b in zip(errors, control_errors)],
                    "p95_delta_ms": row["timing"]["p95_ms"] - control["timing"]["p95_ms"],
                    "error_order": ["occupancy_mistakes_per_100", "colour_mistakes"],
                }
            continue
        if name in shortlist and all(arm in rows and arm in repeats for arm in (*_pair(name), *_pair(CONTROL))):
            repeat_row, repeat_control = repeats[name], repeats[CONTROL]
            second = _metrics(repeat_row, "blind", "clean")
            second_base = _metrics(repeat_control, "blind", "clean")
            if (
                second is not None and second_base is not None
                and second["squares"] > 0 and second_base["squares"] > 0
                and second["colour_scored"] == second_base["colour_scored"] > 0
                and all(a <= b for a, b in zip(_errors(second), _errors(second_base)))
            ):
                viable.append(name)
    if not all(name in repeats for name in _pair(CONTROL)):
        return finish("A matched second-seed control pair is required.")

    def ranges(name: str, other: str) -> list[tuple[float, float]]:
        differences = []
        for group in (rows, repeats):
            first = [item["p95_ms"] for item in group[name]["timing"]["rounds"]]
            second = [item["p95_ms"] for item in group[other]["timing"]["rounds"]]
            differences.append((min(first) - max(second), max(first) - min(second)))
        return differences

    def stress_better(name: str, other: str) -> bool:
        differences = [
            (_stress(group[name], "blind"), _stress(group[other], "blind"))
            for group in (rows, repeats)
        ]
        return all(a is not None and b is not None and a < b for a, b in differences)

    faster, tied = [], []
    for name in viable:
        deltas = ranges(name, CONTROL)
        if all(high < 0 for _, high in deltas):
            faster.append(name)
        elif all(low <= 0 for low, _ in deltas) and stress_better(name, CONTROL):
            tied.append(name)
    options = faster or tied
    if not options:
        unconfirmed = any(
            name != CONTROL and not all(arm in repeats for arm in _pair(name))
            for name in shortlist
        )
        return finish(
            "No repeatable advantage established; some shortlisted pairs lack second-seed results."
            if unconfirmed else "No blind-safe replacement demonstrated a repeatable advantage.",
            "pending" if unconfirmed else "keep control",
        )
    winner = min(options, key=lambda name: max(group[name]["timing"]["p95_ms"] for group in (rows, repeats)))
    for name in options:
        if name != winner and all(low <= 0 <= high for low, high in ranges(name, winner)) and stress_better(name, winner):
            winner = name
    result["candidate"] = winner
    return finish(
        "Blind clean criteria met in both seeds; " + (
            "p95 advantage reproduced across timing rounds." if faster
            else "p95 overlaps the control and blind stress occupancy improved in both seeds."
        ),
        "replacement",
    )


def _recommend(
    workspace: Path, results: dict[str, Any], fixture: Fixture | None, runtime: str | None,
) -> dict[str, Any]:
    comparison = results.get("comparison") or {}
    cohort = comparison.get("id")
    compared = comparison.get("candidates", [])
    sources = results["rows"] | comparison.get("superseded_rows", {})
    rows = {
        name: row for name, row in sources.items()
        if name in CANDIDATES and _status(_artifact(workspace, name), row, fixture, runtime) == "current"
    }
    repeats: dict[str, Any] = {}
    if fixture is not None and fixture.repeat_workspace is not None:
        repeat_workspace = fixture.repeat_workspace
        repeats = {
            name: row for name, row in results["repeat_rows"].items()
            if name in CANDIDATES and _status(
                _artifact(repeat_workspace, name), row, fixture, runtime
            ) == "current"
        }
    installed = [
        name for name in CANDIDATES
        if (path := _artifact(workspace, name)).is_file() and path.with_suffix(".json").is_file()
    ]
    cohort_current = (
        bool(cohort) and compared == installed and set(rows) == set(compared)
        and all(row.get("comparison_id") == cohort for row in rows.values())
    )
    repeats = {name: row for name, row in repeats.items() if row.get("comparison_id") == cohort}
    return _compare(rows, repeats, cohort_current=cohort_current)


def recommend(workspace: Path | str, results: dict[str, Any] | None = None) -> dict[str, Any]:
    """Report the current trade-off, paired jitter evidence and recommendation."""
    workspace = Path(workspace).resolve()
    if results is None:
        results = load_results(workspace)
    try:
        fixture = _fixture(workspace)
    except (OSError, ValueError):
        fixture = None
    runtime = _hash(_runtime(fixture.environment)) if fixture is not None else None
    return _recommend(workspace, results, fixture, runtime)


def _pilot(workspace: Path) -> dict[str, Any] | None:
    path = workspace / "pilot-report.json"
    try:
        payload = path.read_bytes()
    except FileNotFoundError:
        return None
    report = json.loads(payload.decode("utf-8"))
    if not isinstance(report, dict):
        raise ValueError("Expected an object in the original pilot report.")
    return {
        "protocol": "PyTorch pilot validation (not production ONNX or blind)",
        "path": str(path.relative_to(workspace)),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "report": report,
    }


def _reject_pilot_leakage(fixture: Fixture, pilot: dict[str, Any] | None) -> None:
    if pilot is None:
        return
    manifest = pilot["report"].get("manifest", {})
    known_sessions = {
        session for role in ("training", "validation")
        for session in manifest.get(role, {}).get("by_session", {})
    }
    known_captures = {
        capture for role in ("training", "validation")
        for capture in manifest.get(role, {}).get("captures", [])
    }
    if any(
        case.split == "blind" and (case.session in known_sessions or case.id in known_captures)
        for case in fixture.cases
    ):
        raise ValueError("Blind benchmark cases overlap the original pilot split.")


def _save(workspace: Path, results: dict[str, Any]) -> None:
    target = workspace / "results.json"
    scratch = workspace / f".results-{uuid4().hex}.tmp"
    payload = json.dumps(results, indent=2, allow_nan=False) + "\n"
    try:
        with scratch.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        scratch.replace(target)
    finally:
        scratch.unlink(missing_ok=True)


def evaluate(
    workspace: Path | str, candidate: str | None = None, *,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Evaluate a diagnostic row or an all-row cohort and publish atomically.

    ``progress`` receives status messages before each long-running stage.
    Raising from it or terminating the subprocess before publication leaves
    previous results intact. Installed artifacts that fail to run abort the
    run; missing artifacts are listed as unavailable, never measured as zero.
    All-row runs shortlist on development cases, evaluate repeat pairs when
    available, and then disclose blind accuracy only for shortlisted rows
    (partial-only fixtures can score blind accuracy for all rows).
    """
    workspace = Path(workspace).resolve()
    if candidate is not None and candidate not in CANDIDATES:
        raise ValueError(f"Unknown candidate: {candidate}.")
    notify = progress if progress is not None else lambda _: None
    fixture = _fixture(workspace)
    runtime = _runtime(fixture.environment)
    runtime_digest = _hash(runtime)
    pilot = _pilot(workspace)
    _reject_pilot_leakage(fixture, pilot)
    images = _decode(fixture)
    all_rows = candidate is None
    selected = CANDIDATES if candidate is None else (candidate,)
    artifacts: dict[Path, tuple[str, str]] = {}
    unavailable = []
    repeat_unavailable = []

    def discover(names: Sequence[str], *, repeat: bool = False) -> dict[str, Path]:
        root = fixture.repeat_workspace if repeat else workspace
        if root is None:
            return {}
        found = {}
        for name in names:
            path = _artifact(root, name)
            digest = _digest_artifact(path)
            if digest is None:
                (repeat_unavailable if repeat else unavailable).append(name)
                notify(f"Unavailable: {name}" + (f" (seed {fixture.repeat_seed})" if repeat else ""))
            else:
                found[name] = path
                artifacts[path] = digest
        return found

    paths = discover(selected)
    if not paths:
        raise ValueError("No requested benchmark artifacts are installed.")
    development = [case for case in fixture.cases if case.split == "dev"]
    blind = [case for case in fixture.cases if case.split == "blind"]
    run_id = uuid4().hex

    def measure(available: dict[str, Path], seed: int) -> dict[str, Any]:
        timing = _timed(available, seed, fixture, images, notify)
        rows = {}
        for name, path in available.items():
            notify(f"Seed {seed}: {name}, development accuracy")
            model = _load_model(path, seed)
            accuracy = _accuracy(model, development, images, fixture.rules)
            artifact_digest, metadata_digest = artifacts[path]
            metadata = _json(path.with_suffix(".json"))
            rows[name] = {
                "candidate": name, "seed": seed,
                "selected_epoch": metadata.get("epochs"),
                "artifact": str(path.relative_to(workspace) if path.is_relative_to(workspace) else path),
                "artifact_digest": artifact_digest,
                "metadata_digest": metadata_digest, "benchmark_version": fixture.version,
                "benchmark_digest": fixture.fingerprint, "runtime_digest": runtime_digest,
                "runtime": runtime, "comparison_id": run_id if all_rows else None,
                "accuracy": accuracy, "timing": timing[name],
            }
        return rows

    rows = measure(paths, fixture.seed)
    repeat_rows = {}
    if all_rows:
        shortlist = _compare(rows, {}, cohort_current=False)["shortlist"]
        if fixture.repeat_seed is not None and fixture.scope == "complete":
            repeat_paths = discover(shortlist, repeat=True)
            repeat_rows = measure(repeat_paths, fixture.repeat_seed)
        else:
            repeat_paths = {}
        for group, artifacts_for_seed in ((rows, paths), (repeat_rows, repeat_paths)):
            for name, row in group.items():
                if blind and (name in shortlist or fixture.scope == "partial"):
                    notify(f"Seed {row['seed']}: {name}, blind accuracy")
                    model = _load_model(artifacts_for_seed[name], row["seed"])
                    row["accuracy"].update(_accuracy(model, blind, images, fixture.rules))
    else:
        shortlist = []

    notify("Verifying benchmark and artifacts before publishing results")
    if _fixture(workspace).fingerprint != fixture.fingerprint or any(
        _digest_artifact(path) != digest for path, digest in artifacts.items()
    ) or _hash(_runtime(fixture.environment)) != runtime_digest:
        raise ValueError("Benchmark inputs, runtime or artifacts changed during evaluation.")
    finished_at = datetime.now(timezone.utc).isoformat()
    for row in (*rows.values(), *repeat_rows.values()):
        row["evaluated_at"] = finished_at
    results = load_results(workspace)
    if all_rows:
        results.update(
            rows=rows, repeat_rows=repeat_rows,
            comparison={
                "id": run_id, "evaluated_at": finished_at, "seed": fixture.seed,
                "repeat_seed": fixture.repeat_seed, "candidates": list(paths),
                "unavailable": unavailable, "repeat_unavailable": repeat_unavailable,
                "shortlist": shortlist, "benchmark_version": fixture.version,
                "benchmark_digest": fixture.fingerprint, "runtime": runtime,
                "rules": vars(fixture.rules),
                "sessions": {
                    split: sorted({case.session for case in fixture.cases if case.split == split})
                    for split in ("dev", "blind")
                },
            },
        )
    else:
        comparison = results.get("comparison")
        if comparison is not None:
            for name in rows:
                previous = results["rows"].get(name)
                if previous is not None and previous.get("comparison_id") == comparison["id"]:
                    comparison.setdefault("superseded_rows", {})[name] = previous
        results["rows"].update(rows)
    results["pilot"] = pilot
    results["recommendation"] = _recommend(workspace, results, fixture, runtime_digest)
    _save(workspace, results)
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Controlled Board Recognition evaluation.")
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--candidate", choices=CANDIDATES)
    args = parser.parse_args(argv)
    try:
        evaluate(args.workspace, args.candidate, progress=lambda message: print(message, flush=True))
    except (OSError, ValueError, cv2.error) as error:
        print(f"Board evaluation failed: {error}", file=sys.stderr, flush=True)
        return 1
    print(f"Results saved: {args.workspace / 'results.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
