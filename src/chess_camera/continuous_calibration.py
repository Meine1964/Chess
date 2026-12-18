from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from time import monotonic
from typing import Literal

import cv2
import numpy as np
from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal, Slot

from .alignment_monitor import (
    corrected_projector_grid,
    grid_symmetries,
    measure_pattern_offset,
    normalized_recovery_response,
    offset_pattern_score,
    pattern_offset_fraction,
    recovery_pattern_image,
)
from .automatic_calibration import (
    AcquisitionTargets,
    AcquisitionTargetsMissing,
    PhaseKey,
    RimMarkersMissing,
    acquisition_check_pattern,
    acquisition_patterns,
    fit_acquisition_candidate,
    measure_acquisition_targets,
    measure_rim_alignment,
    select_acquisition_targets,
    square_width,
)
from .board_detector import BoardDetection, BoardDetector, FloatArray, ImageArray
from .calibration_controller import CalibrationResult
from .projector_calibration import (
    CalibrationError,
    GrayImage,
    MappingResult,
    bgr_to_gray,
    fit_partial_board_lattice,
    remap_projector_mapping,
)

_SETTLE_SECONDS = 0.35
_SAMPLE_SECONDS = 0.35
_EVIDENCE_GRACE_SECONDS = 2.0
_RETRY_SECONDS = 5.0
_PAIR_RETRY_SECONDS = 15.0
_TARGET_LIMIT = 0.10
_TARGET_RECHECK_LIMIT = 0.12
_TARGET_RECHECK_SECONDS = 0.10
_AGREEMENT_FRACTION = 0.045
_UPDATE_FRACTION = 0.035
_LOCAL_GRID_LIMIT = 0.35
_PAIR_MINIMUM_SCORE = 0.4
_PAIR_MAXIMUM_CORRECTION = 0.75

_Stage = Literal["off", "rim", "black", "capture", "recheck", "verify"]
_CaptureKey = PhaseKey | Literal["normal", "inverse"]


@dataclass(frozen=True)
class _RimObservation:
    result: CalibrationResult


@dataclass(frozen=True)
class _RimUnavailable:
    detection: BoardDetection
    message: str


@dataclass(frozen=True)
class _TargetMiss:
    message: str
    maximum_square_fraction: float | None = None


_WorkResult = (
    BoardDetection | MappingResult | CalibrationResult | _TargetMiss | _RimObservation
    | _RimUnavailable
)


class _WorkSignals(QObject):
    complete = Signal(int, object)
    failed = Signal(int, str)


class _CalibrationWork(QRunnable):
    def __init__(
        self, generation: int,
        work: Callable[[], _WorkResult],
    ) -> None:
        super().__init__()
        self.signals = _WorkSignals()
        self._generation = generation
        self._work = work

    def run(self) -> None:
        try:
            result = self._work()
        except (CalibrationError, ValueError, cv2.error, np.linalg.LinAlgError) as error:
            self.signals.failed.emit(self._generation, str(error))
        else:
            self.signals.complete.emit(self._generation, result)


def _grid_delta(left: FloatArray, right: FloatArray) -> float:
    return float(np.max(np.linalg.norm(left - right, axis=2))) / max(
        square_width(right), 1.0
    )


def _match_grid(detection: BoardDetection, reference: BoardDetection) -> BoardDetection:
    return replace(detection, grid_points=min(
        grid_symmetries(detection.grid_points),
        key=lambda grid: _grid_delta(grid, reference.grid_points),
    ))


def _recovery_patterns(
    grid: FloatArray, size: tuple[int, int],
) -> Iterator[tuple[_CaptureKey, GrayImage]]:
    yield "normal", recovery_pattern_image(grid, size, inverted=False, offset=True)
    yield "inverse", recovery_pattern_image(grid, size, inverted=True, offset=True)


def _fit_pattern_pair(
    black: GrayImage, normal: GrayImage, inverse: GrayImage,
    rendered: MappingResult, detection: BoardDetection, size: tuple[int, int],
) -> MappingResult:
    grid = rendered.camera_grid
    response = normalized_recovery_response(black, normal, inverse)
    warp = measure_pattern_offset(response, grid)
    measured = np.asarray(
        cv2.perspectiveTransform(grid.reshape(-1, 1, 2), warp),
        dtype=np.float32,
    ).reshape(grid.shape)
    if (
        not np.all(np.isfinite(measured))
        or pattern_offset_fraction(warp, grid) > _PAIR_MAXIMUM_CORRECTION
        or offset_pattern_score(response, measured) < _PAIR_MINIMUM_SCORE
    ):
        raise CalibrationError("The projected recovery pair did not match the live board.")
    corrected = corrected_projector_grid(
        grid, rendered.projector_grid, detection.grid_points,
        rendered.projector_grid, warp,
    )
    if not np.all(np.isfinite(corrected)) or np.any(corrected < 0) or np.any(corrected >= size):
        raise CalibrationError("The recovery pair places the board outside the projector.")
    homography, _ = cv2.findHomography(
        detection.grid_points.reshape(-1, 2), corrected.reshape(-1, 2),
    )
    if homography is None or not np.all(np.isfinite(homography)):
        raise CalibrationError("The recovery pair produced an invalid mapping.")
    return replace(
        rendered,
        camera_grid=detection.grid_points.copy(),
        projector_grid=corrected,
        camera_to_projector_homography=np.asarray(homography, dtype=np.float32),
    )


class ContinuousCalibration(QObject):
    """Frame-driven acquisition and continuous rim measurement."""

    output = Signal(object, object)  # acquisition pattern, rim grid
    accepted = Signal(object, bool)  # verified result, newly established
    status = Signal(str)
    suspended = Signal(str)

    def __init__(
        self, detector: BoardDetector, *, clock: Callable[[], float] = monotonic,
        occupied_squares: Callable[[], frozenset[tuple[int, int]]] = frozenset,
    ) -> None:
        super().__init__()
        self._detector = detector
        self._clock = clock
        self._occupied_squares = occupied_squares
        self._generation = 0
        self._stage: _Stage = "off"
        self._size = (0, 0)
        self._due = 0.0
        self._resume_at = 0.0
        self._last_evidence = 0.0
        self._last_stable_geometry = 0.0
        self._visible_after = 0.0
        self._work_pending = False
        self._ready = False
        self._rendered: MappingResult | None = None
        self._seed: MappingResult | None = None
        self._verified: MappingResult | None = None
        self._previous: MappingResult | None = None
        self._grid_reference: BoardDetection | None = None
        self._initial_detection: BoardDetection | None = None
        self._rim_degraded = False
        self._candidate: MappingResult | None = None
        self._verification_black: GrayImage | None = None
        self._target_rechecked = False
        self._target_layout: AcquisitionTargets = ()
        self._alternate_targets = False
        self.measurement_frame: ImageArray | None = None
        self._patterns: Iterator[tuple[_CaptureKey, GrayImage]] = iter(())
        self._pair_mapping: MappingResult | None = None
        self._using_pair = False
        self._pair_failures = 0
        self._black_reference: GrayImage | None = None
        self._captures: dict[_CaptureKey, GrayImage] = {}
        self._capture_key: _CaptureKey | None = None

    @property
    def active(self) -> bool:
        return self._stage != "off"

    @property
    def gameplay_ready(self) -> bool:
        return self._ready and self._clock() >= self._resume_at

    def start(
        self, size: tuple[int, int], seed: CalibrationResult | None
    ) -> None:
        self.stop()
        self._size = size
        self._grid_reference = None if seed is None else seed.board_detection
        self._seed = None if seed is None else seed.mapping
        self._verified = None
        self._begin_acquisition()

    def stop(self) -> None:
        self._generation += 1
        self._stage = "off"
        self._ready = False
        self._work_pending = False
        self._rendered = None
        self._previous = None
        self._initial_detection = None
        self._capture_key = None
        self._seed = None
        self._pair_mapping = None
        self._using_pair = False
        self._pair_failures = 0
        self._black_reference = None
        self._candidate = None
        self._verification_black = None
        self.measurement_frame = None
        self._rim_degraded = False
        self._patterns = iter(())
        self._captures.clear()

    def accept_frame(self, frame: ImageArray) -> None:
        if self._stage == "off" or self._work_pending:
            return
        now = self._clock()
        if now < self._due:
            return
        if self._stage == "capture":
            if self._capture_key is not None:
                self._captures[self._capture_key] = bgr_to_gray(frame)
            self._advance_capture()
        elif self._stage in ("black", "recheck"):
            initial = self._initial_detection
            stage = self._stage
            reference = initial if stage == "recheck" else self._grid_reference
            captures = self._captures.copy()
            size = self._size
            pair = self._pair_mapping
            black = self._black_reference
            if stage == "black":
                self._black_reference = bgr_to_gray(frame)
            else:
                self._verification_black = bgr_to_gray(frame)

            def acquire() -> BoardDetection | MappingResult:
                detection = self._detect(frame, reference)
                if stage == "black":
                    return detection
                if initial is None or _grid_delta(
                    detection.grid_points, initial.grid_points
                ) > _AGREEMENT_FRACTION:
                    raise CalibrationError(
                        "The board grid could not be confirmed unchanged after acquisition."
                    )
                if pair is not None and black is not None:
                    return _fit_pattern_pair(
                        black, captures["normal"], captures["inverse"], pair,
                        detection, size,
                    )
                return fit_acquisition_candidate(
                    detection,
                    {key: image for key, image in captures.items() if isinstance(key, tuple)},
                    size,
                )

            self.measurement_frame = frame
            self._submit(acquire)
        elif self._stage == "verify":
            candidate = self._candidate
            baseline = self._verification_black
            reference = self._grid_reference
            layout = self._target_layout
            if candidate is None or baseline is None:
                self._begin_cooldown("The acquisition validation frames are missing.")
                return

            def verify() -> CalibrationResult | _TargetMiss:
                detection = self._detect(frame, reference)
                if _grid_delta(detection.grid_points, candidate.camera_grid) > _AGREEMENT_FRACTION:
                    raise CalibrationError("The board moved during the projected target check.")
                try:
                    validation = measure_acquisition_targets(
                        baseline, bgr_to_gray(frame), candidate.camera_grid, layout,
                    )
                except AcquisitionTargetsMissing as error:
                    return _TargetMiss(str(error))
                fraction = validation.maximum_square_fraction
                if fraction >= _TARGET_LIMIT:
                    return _TargetMiss(
                        f"Projected validation targets miss by {fraction:.1%} of a square "
                        f"(limit: {_TARGET_LIMIT:.0%}).",
                        fraction,
                    )
                return CalibrationResult(detection, candidate, validation, mode="full")

            self.measurement_frame = frame
            self._submit(verify)
        elif self._rendered is not None:
            rendered = self._rendered
            reference = self._grid_reference
            size = self._size

            def observe() -> _RimObservation | _RimUnavailable:
                detection = self._detect(frame, reference)
                try:
                    mapping, validation = measure_rim_alignment(frame, detection, rendered, size)
                except RimMarkersMissing as error:
                    return _RimUnavailable(detection, str(error))
                return _RimObservation(
                    CalibrationResult(detection, mapping, validation, mode="rim")
                )

            self.measurement_frame = frame
            self._submit(observe)

    def _detect(
        self, frame: ImageArray, reference: BoardDetection | None,
    ) -> BoardDetection:
        local_error: str | None = None
        if reference is not None:
            gray = bgr_to_gray(frame)
            try:
                refined = fit_partial_board_lattice(gray, reference)
            except CalibrationError as error:
                local_error = str(error)
            else:
                corners = refined.outer_corners
                height, width = frame.shape[:2]
                if (
                    np.all(np.isfinite(refined.grid_points))
                    and np.all(corners >= 0)
                    and np.all(corners < (width, height))
                    and _grid_delta(refined.grid_points, reference.grid_points)
                    <= _LOCAL_GRID_LIMIT
                ):
                    return refined
                local_error = "The fitted grid is outside the local search region."
            margin = round(2.25 * square_width(reference.grid_points))
            left, top = np.maximum(
                0, np.floor(reference.outer_corners.min(axis=0)).astype(int) - margin,
            )
            right, bottom = np.minimum(
                (frame.shape[1], frame.shape[0]),
                np.ceil(reference.outer_corners.max(axis=0)).astype(int) + margin,
            )
            if right > left and bottom > top:
                cropped = self._detector.detect(frame[top:bottom, left:right])
                if cropped is not None:
                    origin = np.asarray([left, top], dtype=np.float32)
                    hint = replace(
                        cropped, grid_points=cropped.grid_points + origin,
                    )
                    try:
                        detection = fit_partial_board_lattice(gray, hint)
                    except CalibrationError as error:
                        local_error = str(error)
                    else:
                        corners = detection.outer_corners
                        if np.all(np.isfinite(corners)) and np.all(corners >= 0) and np.all(
                            corners < (frame.shape[1], frame.shape[0])
                        ):
                            return _match_grid(detection, reference)
                        local_error = "The cropped fit places the board outside the camera image."
        detection = self._detector.detect(frame)
        if detection is None:
            message = "The physical board is not clearly visible."
            if local_error is not None:
                message = f"{message} Local corner check: {local_error}"
            raise CalibrationError(message)
        if reference is None:
            return detection
        return _match_grid(detection, reference)

    def _submit(
        self, work: Callable[[], _WorkResult],
    ) -> None:
        self._work_pending = True
        task = _CalibrationWork(self._generation, work)
        task.signals.complete.connect(self._completed)
        task.signals.failed.connect(self._failed)
        QThreadPool.globalInstance().start(task)

    @Slot(int, object)
    def _completed(self, generation: int, result: object) -> None:
        if generation != self._generation:
            return
        self._work_pending = False
        if isinstance(result, BoardDetection):
            self._grid_reference = result
            now = self._clock()
            if now < self._visible_after:
                self._due = min(self._visible_after, now + _SAMPLE_SECONDS)
                self.status.emit(
                    f"Board visible; retrying optical alignment in {self._visible_after - now:.0f}s."
                )
                return
            self._initial_detection = result
            seed = self._seed
            if seed is None or self._pair_failures >= 2:
                self._pair_failures = 0
                self._patterns = acquisition_patterns(self._size)
                self.status.emit("Measuring alignment without a saved estimate.")
            else:
                self._using_pair = True
                try:
                    self._pair_mapping = remap_projector_mapping(
                        seed, result.grid_points, self._size,
                    )
                except (CalibrationError, ValueError, cv2.error) as error:
                    self._begin_cooldown(str(error))
                    return
                self._patterns = _recovery_patterns(
                    self._pair_mapping.projector_grid, self._size,
                )
                self.status.emit("Measuring alignment with the cropped patterns.")
            self._advance_capture()
        elif isinstance(result, MappingResult):
            self._captures.clear()
            self._candidate = result
            self._target_rechecked = False
            self._alternate_targets = False
            try:
                self._show_target_check(result)
            except CalibrationError as error:
                self._begin_cooldown(str(error))
        elif isinstance(result, CalibrationResult):
            self._activate(result)
        elif isinstance(result, _TargetMiss):
            fraction = result.maximum_square_fraction
            if (
                not self._target_rechecked and fraction is not None
                and fraction <= _TARGET_RECHECK_LIMIT
            ):
                self._target_rechecked = True
                self._due = self._clock() + _TARGET_RECHECK_SECONDS
                self.status.emit(f"{result.message} Checking one more frame.")
                return
            if not self._alternate_targets and self._candidate is not None:
                self._alternate_targets = True
                try:
                    if self._show_target_check(self._candidate, self._target_layout):
                        self.status.emit(f"{result.message} Checking different clear squares.")
                        return
                except CalibrationError as error:
                    self._begin_cooldown(f"{result.message} {error}")
                    return
            self._begin_cooldown(result.message)
        elif isinstance(result, _RimObservation):
            self._accept_rim_observation(result.result)
        elif isinstance(result, _RimUnavailable):
            if self._verified is not None and _grid_delta(
                result.detection.grid_points, self._verified.camera_grid,
            ) <= _AGREEMENT_FRACTION:
                self._previous = None
                self._last_stable_geometry = self._clock()
                self._due = self._clock() + _SAMPLE_SECONDS
                if (
                    not self._rim_degraded
                    and self._clock() - self._last_evidence >= _EVIDENCE_GRACE_SECONDS
                ):
                    self._rim_degraded = True
                    self.status.emit(
                        "Rim markers unavailable; holding verified alignment while the board stays still."
                    )
            else:
                self._failed(generation, result.message)

    @Slot(int, str)
    def _failed(self, generation: int, message: str) -> None:
        if generation != self._generation:
            return
        self._work_pending = False
        self._previous = None
        now = self._clock()
        if self._stage == "black":
            self._due = now + _SAMPLE_SECONDS
            self.status.emit(f"Waiting for a clear board image: {message}")
        elif (
            self._stage == "rim"
            and now - self._last_stable_geometry < _EVIDENCE_GRACE_SECONDS
        ):
            self._due = now + _SAMPLE_SECONDS
        elif self._stage == "rim":
            self.suspended.emit(message)
            self._begin_acquisition()
        else:
            self._begin_cooldown(message)

    def _begin_acquisition(self, delay: float = 0.0) -> None:
        self._stage = "black"
        self._ready = False
        self._rendered = None
        self._previous = None
        self._initial_detection = None
        self._pair_mapping = None
        self._using_pair = False
        self._black_reference = None
        self._candidate = None
        self._verification_black = None
        self._captures.clear()
        self.output.emit(None, None)
        now = self._clock()
        self._due = now + _SETTLE_SECONDS
        self._visible_after = now + delay
        self.status.emit("Acquiring alignment automatically; keep the board still.")

    def _show_target_check(
        self, mapping: MappingResult, previous: AcquisitionTargets = (),
    ) -> bool:
        baseline = self._verification_black
        if baseline is None:
            raise CalibrationError("The acquisition validation baseline is missing.")
        layout = select_acquisition_targets(
            baseline, mapping.camera_grid, self._occupied_squares(), previous,
        )
        if previous and all(
            np.array_equal(old, new) for old, new in zip(previous, layout, strict=True)
        ):
            return False
        self._target_layout = layout
        self._stage = "verify"
        self.output.emit(acquisition_check_pattern(mapping.projector_grid, self._size, layout), None)
        self._due = self._clock() + _SETTLE_SECONDS
        return True

    def _advance_capture(self) -> None:
        item = next(self._patterns, None)
        if item is None:
            self._stage = "recheck"
            self._capture_key = None
            self.output.emit(None, None)
        else:
            self._stage = "capture"
            self._capture_key, pattern = item
            self.output.emit(pattern, None)
        self._due = self._clock() + _SETTLE_SECONDS

    def _show_rim(self, mapping: MappingResult) -> None:
        self._stage = "rim"
        self._rendered = mapping
        self._previous = None
        self._last_evidence = self._clock()
        self._last_stable_geometry = self._last_evidence
        self.output.emit(None, mapping.projector_grid)
        self._due = self._clock() + _SETTLE_SECONDS
        self._resume_at = self._due

    def _accept_rim_observation(self, result: CalibrationResult) -> None:
        now = self._clock()
        self._last_evidence = now
        self._last_stable_geometry = now
        self._due = now + _SAMPLE_SECONDS
        measured = result.mapping
        previous = self._previous
        self._previous = measured
        if previous is None or max(
            _grid_delta(previous.camera_grid, measured.camera_grid),
            _grid_delta(previous.projector_grid, measured.projector_grid),
        ) > _AGREEMENT_FRACTION:
            return
        if self._rim_degraded:
            self._rim_degraded = False
            self.status.emit("Automatic rim alignment verified.")
        verified = self._verified
        if self._ready and verified is not None and max(
            _grid_delta(verified.camera_grid, measured.camera_grid),
            _grid_delta(verified.projector_grid, measured.projector_grid),
        ) < _UPDATE_FRACTION:
            return
        self._activate(result)

    def _activate(self, result: CalibrationResult) -> None:
        measured = result.mapping
        establishing = not self._ready
        self._verified = measured
        self._seed = measured
        self._pair_failures = 0
        self._grid_reference = result.board_detection
        self._ready = True
        self._rim_degraded = False
        self._candidate = None
        self._verification_black = None
        self._show_rim(measured)
        self.accepted.emit(result, establishing)

    def _begin_cooldown(self, message: str) -> None:
        delay = _PAIR_RETRY_SECONDS if self._using_pair else _RETRY_SECONDS
        self._pair_failures += int(self._using_pair)
        self._begin_acquisition(delay)
        self.suspended.emit(message)
        self.status.emit(f"Automatic alignment inconclusive: {message} Retrying in {delay:g}s.")
