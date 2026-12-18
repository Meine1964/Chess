# Continuous Automatic Calibration Preliminary Specification

**Version:** 0.1
**Status:** Default application workflow; hardware acceptance pending
**Platform:** Python on Windows

## Approved direction and implementation order

The sections below describe the earlier design exploration. Where they
conflict with this section, the following requirements take precedence:

- Startup establishes a mapping automatically, even with no saved mapping.
  A compatible saved mapping seeds the two cropped recovery patterns on
  the first usable black camera frame. Do not wait for saved rim markers
  at startup. A failed board search before any visible pattern retries on
  the measurement cadence; visible failures retain their cooldown.
- In the live trial, keep small steady markers on a coplanar rim at least
  0.2 of a square wide. Measure on a regular cadence without first detecting
  movement. Fit against fresh physical board geometry and observed marker
  positions. Require distributed evidence, separate check markers, and
  agreement over consecutive observations; ignore immaterial changes.
  Temporarily missing evidence holds the last mapping. If the rim signal
  remains unavailable but live checker geometry still agrees with the
  last verified grid, keep that mapping and report degraded monitoring.
  Continue sampling the rim. Lost or changed board geometry after the
  grace period suspends guidance and starts automatic reacquisition.
  A fresh lattice consistent with the verified grid restarts the geometry
  grace period, even when the rim markers are missing.
  In degraded monitoring, projector-only displacement cannot be measured.
- The new automatic path is designed without Gray-code patterns. Keep
  the existing Gray-code implementation for reference and rollback only.
- Acquisition and maintenance must support legal play with up to 32 pieces
  within their squares. Use exposed board-plane evidence, not piece tops.
  Require distributed evidence and independent verification before activation.
  When a prior camera grid is available, use it to locate and refit visible
  checker intersections on the current frame before attempting full-frame
  localization. A failed local fit must not be treated as confirmation of
  the prior grid. Search a crop around the prior grid with a margin of
  slightly more than two squares, then refit a crop detection using the
  same distributed live lattice evidence. During acquisition use the fresh
  pre-capture grid as the search hint for the post-capture check. Preserve the movement
  rejection threshold and independent optical checks. On failure, include
  the latest camera image in runtime diagnostics for replay.
- Maximum independently checked error is 0.10 of the local square width;
  0.05 is preferred. Target 3 seconds from a stable, unobstructed view for
  warm startup and ordinary board movement. Measure cold-start latency
  separately on hardware.
- An inconclusive candidate cannot replace the last verified calibration.
  Suspend potentially misplaced guidance until verification succeeds.
  Active measurement frames must be excluded from gameplay recognition.
- Normal application startup always uses continuous calibration, with no
  environment variable or menu action required. The old Calibration menu
  and its manual actions are unavailable. Retain the legacy calibration
  algorithms for reference and code rollback only. The separate Projector
  focus preview remains available.

The first implementation slice is a seed-independent cold-acquisition
measurement prototype, separate from the live application. Use a coarse
absolute phase ramp and a finer phase ramp per axis. The coarse ramp resolves
the fine ramp's cycle without depending on a previous mapping. Given a fresh
camera grid and sixteen stable captures (four phases for each of two
frequencies on each axis), reject weak modulation, require distributed
board-plane support, and return a global planar candidate only. Do not
activate or save the result. Synthetic tests must exercise perspective,
piece contamination, and insufficient support. The next gate is a hardware
capture trial with separate projected validation targets, measuring timing,
visibility, and accuracy on populated boards before connecting this path
to automatic startup. The production startup and menu remain unchanged
until that gate passes. Phase ramps keep mean illumination steadier than
black-and-white patterns but can still be visible; their use is limited
to the acquisition trial, not periodic gameplay monitoring.

**Prototype baseline:** The phase renderer and candidate fitter are
implemented. Simulated perspective captures recovered the grid within 5%
of a square with zero and 32 pieces; captures with weak or one-sided
support were rejected. Use the full-area phase sequence when no compatible
mapping exists or after two failed cropped acquisitions. With a saved or previously verified mapping,
use the legacy half-square-shifted board pattern and its inverse, cropped
to the predicted board region. This
pair measures and corrects the actual optical displacement; the old mapping
alone is never evidence. Do not use the phase sequence for routine
monitoring. After a phase attempt, try the cropped path again when a seed
exists. Recovery never stops or saves an unverified candidate. Acquisition frames and settling
are excluded from gameplay. An acquisition candidate must pass an independent
check before it can become authoritative: project one frame of bright targets
inside the playing grid and compare with the post-acquisition black frame.
Place targets inside squares with a clear, even checker surface in the
live black frame. Exclude tracked occupied squares when physical orientation
is known. Prefer the usual locations on the middle ranks when clear; choose
other squares when necessary. Require an observed
target in each quadrant, no observed error at or above 10% of a square,
and an unchanged camera lattice. On an initial miss from 10% through 12%,
hold the same dots and check one fresh frame after 100 ms without replaying
either acquisition pattern. If optical checks are still inconclusive,
try one distinct dot layout on the same candidate if available. Motion or
a failed alternate layout follows the normal failure cooldown. Keep the exact failed
measurement frame in diagnostics. An unverified
mapping is never saved. Failed attempts return to black and have a cooldown;
after a failed visible pair, wait 15 seconds before another visible attempt,
but continue checking the camera lattice and report that recovery is waiting.
Hardware timing and visibility remain to be verified.

### Running and validating automatic calibration

```powershell
.\.venv\Scripts\python.exe .\main.py
```

Launch the app normally from VS Code or the command above. It starts with
the cropped pair if a compatible mapping exists, otherwise it runs
seed-independent acquisition. During maintenance it uses
three magenta markers per edge, centered 0.10 of a square outside the grid.
The eight outer markers fit the plane mapping; the four middle markers
check it independently. Two consistent observations are required to
activate a mapping. Changes smaller than 3.5% of a square do not move the
projection. A brief loss of evidence is tolerated for two seconds before
reacquisition. Failed attempts retry after five seconds, or 15 seconds
after a failed visible pair. Verified startup and reacquisition are saved;
routine corrections remain in memory.

Automated validation covers localization of a rendered starting position
with all 32 pieces, a shifted camera grid, and the full-frame detector
returning no result. It also covers empty and 32-piece phase fitting,
seed-independent cold acquisition, correcting a simulated optical shift
with the cropped pair, rejecting missing or displaced bright targets,
retrying before any visible pattern, and retaining verified guidance
only while the board stays put when rim markers are missing. The calibration
and game UI modules passed (315 tests) for the initial bright-target path.
The fast-recheck change passed all 145 calibration tests, including bright
and dark square response, a near-threshold miss that succeeds without
replaying acquisition, and a repeated miss that keeps guidance suspended.
Adaptive recovery passed the calibration and game UI suites (319 tests),
including a midgame layout with tracked and visible pieces on the old check
squares, a distinct verification layout, continued camera measurements
during cooldown, and a switch to seed-independent acquisition after two
cropped failures. The full local quality gate also passed (851 tests),
including the Black button's handoff to pending move observation with
continuous calibration active. A replay of the failed midgame camera frame yielded two
non-overlapping sets of targets with two in each quadrant; it does not
verify optical alignment on the hardware.
Replay of a captured
populated-board startup failure recovered 47 checker intersections at
0.15 camera pixels RMS; this measures lattice fit, not projector alignment.
Hardware acceptance still needs to establish camera visibility of the
small markers, warm-start and recovery latency, acquisition visibility,
accuracy across the whole grid on populated boards, and whether steady
markers affect obstruction detection.
**Related specifications:**

- [Projector/camera chessboard system](./projector-camera-chessboard-specification.md)
- [Adaptive board-cropped calibration](./adaptive-board-cropped-calibration-specification.md)
- [Piece-aware board localization and calibration](./piece-aware-board-localization-specification.md)
- [Chess-piece UI rendering and move synchronization](./chess-piece-ui-tracking-specification.md)
- [Move-detection performance](./move-detection-performance-specification.md)

## 1. Purpose

Explore continuous automatic maintenance of camera-to-board and
projector-to-board alignment after a verified calibration has been loaded.
The intended precision is approximately 5-10% of one local square width,
rather than the highest precision available from a full calibration.

This proposal distinguishes continuous monitoring from continuous projection:
the monitor may remain active throughout operation, while active optical
measurements occur only during safe, stable windows.

## 2. Historical baseline

The following describes the retired manual workflow, not current
application behavior:

- Startup does not perform automatic full calibration.
- Startup loads and verifies a compatible saved calibration.
- Explicit focus and calibration operations remain user actions in the
  Calibration menu.
- A failed or inconclusive automatic measurement shall not overwrite a saved
  verified calibration.

## 3. Goals

The proposed subsystem should:

1. Detect gradual or accidental movement of the camera, projector, or board.
2. Maintain useful projector alignment to within approximately 5-10% of a
   square when sufficient evidence is available.
3. Use visible, planar parts of the playing surface while pieces are present.
4. Minimize distraction to the players.
5. Avoid contaminating authoritative move, occupancy, colour, and obstruction
   observations.
6. Preserve the last verified mapping whenever evidence is weak, obstructed,
   inconsistent, or unavailable.
7. Distinguish a candidate correction from a committed verified correction.

## 4. Non-Goals

The preliminary proposal does not:

- replace the initial explicit full calibration needed to establish a trusted
  mapping;
- calibrate while a hand or other obstruction is moving over the board;
- treat piece surfaces as samples of the board plane;
- guarantee an invisible projected signal before hardware testing;
- continuously replace confirmed geometry with noisy detections;
- accept a planar remap after board tilt, lifting, or support-height change;
- require continuous active projection during gameplay.

## 5. Movement Cases

The subsystem must reason separately about:

1. **Camera-to-board movement:** the physical board moves in the camera image,
   or the camera moves relative to the board.
2. **Board-to-projector movement:** the board moves within the projected area.
3. **Projector-to-camera movement:** the projector moves while the camera and
   board remain fixed.
4. **Non-planar change:** the board is tilted, lifted, warped, or moved to a
   different support height.

Passive camera observations can track the camera-side board grid but cannot
always distinguish camera movement from board movement. Projected evidence is
required to verify where projector coordinates land on the board plane.

## 6. Proposed Measurement Architecture

### 6.1 Passive board tracking

The application should continuously monitor the physical 9x9 board grid
without changing projector output.

- Use only stable frames.
- Freeze candidate updates during hand motion, obstruction, or scene motion.
- Retain the last confirmed geometry when a current detection is incomplete.
- Treat a meaningful stable displacement as a reason to request optical
  verification, not as sufficient evidence to rewrite the projector mapping.
- Reuse planar remapping only when the evidence is consistent with planar
  board movement.

### 6.2 Low-cost optical health check

When a safe measurement window is available, the application may project a
low-contrast complementary coded pattern over usable board squares.

The health check should classify the active mapping as:

- aligned;
- measurably displaced;
- inconclusive; or
- invalid because the evidence indicates a non-planar or unsupported change.

The health check shall not directly commit a correction.

### 6.3 Fine optical measurement

When the health check indicates displacement, the application may perform a
fine measurement using low-contrast, phase-shifted fringes:

1. Select empty, planar, high-confidence squares.
2. Require spatially distributed evidence across the board.
3. Capture complementary or phase-shifted observations around a stable mean
   illumination.
4. Decode horizontal and vertical phase relative to the prior mapping.
5. Fit a global board-plane homography.
6. Apply local correction only where enough valid board-plane samples exist.
7. Reserve independent evidence for validation.
8. Keep the result as a candidate until repeated and independently validated.

The existing square-coded recovery pattern is suitable for coarse
disambiguation. Existing one-square-period, four-phase fringes are a more
promising basis for 5-10% fine alignment than increasing the spatial
resolution of a static checker pattern.

### 6.4 Candidate activation

A candidate correction should be activated only when:

- the board and camera observations were stable;
- no hand or obstruction contaminated the capture;
- usable samples came from the board plane rather than pieces;
- evidence was sufficiently distributed;
- at least two compatible measurement cycles agreed;
- held-out validation met the configured error limit; and
- the candidate did not indicate an unsupported non-planar change.

An inconclusive or rejected candidate shall leave the active verified mapping
unchanged.

## 7. Projected Signal and Player Visibility

### 7.1 Expected visibility

A modulation between 0% and 20% projector output is expected to be clearly
visible. Large-area temporal modulation and phase-shifted stripes are likely
to be more noticeable than a static pattern because human vision is sensitive
to flicker and apparent motion, including in peripheral vision.

Illustrative amplitudes around a 20% mean illumination are:

- 15% and 25%: likely visible;
- 18% and 22%: potentially visible, particularly in a dim room;
- 19% and 21%: potentially unobtrusive, but possibly too weak for reliable
  camera measurement.

These values are hypotheses, not acceptance thresholds.

### 7.2 Mean-preserving modulation

The measurement should vary around the configured board illumination instead
of alternating between black and a positive level. Mean-preserving modulation
reduces overall brightness changes and reduces the chance of triggering camera
exposure or white-balance adjustment.

The projector gamma curve, camera response, ambient light, board reflectance,
camera compression, and exposure behavior shall be measured on the target
hardware. Software shall not assume that equal projector percentage steps
produce equal camera intensity steps.

### 7.3 Temporal switching

Switching above human flicker perception would require reliable projector
refresh timing and synchronized camera exposure. An ordinary 60 Hz HDMI
projector and unsynchronized webcam shall not be assumed to provide invisible
high-frequency structured light. Rolling bands, projector pulse-width
modulation, or colour-wheel behavior may reduce measurement reliability.

### 7.4 Practical presentation policy

The initial design target is a brief, unobtrusive measurement rather than a
guaranteed invisible continuous pattern.

Measurements should:

- use the smallest reliable modulation amplitude;
- run only for the frames required by the selected code;
- prefer moments after a move when the hand has departed and the scene is
  stable;
- avoid running while a player is manipulating a piece;
- avoid a fixed frequent cadence when passive tracking shows no movement; and
- stop immediately when motion, obstruction, or a gameplay projection starts.

## 8. Interaction with Gameplay Recognition

Current authoritative gameplay observations require controlled projector
state, frequently projector black. A low-contrast pattern still changes the
camera input and may affect reference-image tracking, occupancy, colour,
obstruction, and board localization.

Therefore:

- active calibration frames shall be identified and excluded from normal
  gameplay inference;
- no move candidate shall be accepted from an active measurement frame;
- an active measurement shall not start while move confirmation or correction
  is pending;
- normal recognition shall resume only after the required projector-state and
  camera-exposure settling contract completes; and
- subtraction of the projected pattern from gameplay frames shall not be an
  initial requirement because camera response, pieces, shadows, and
  reflections are not reliably linear.

## 9. Alternative Projection Locations

### 9.1 Markers outside the 8x8 grid

Markers or a narrow halo outside the board may be brighter and less
distracting than a pattern on the playing surface.

Advantages:

- less contamination of playing squares;
- potentially stronger camera signal;
- quick detection of projector-to-camera movement; and
- tolerance of local occlusion when evidence is distributed along several
  edges.

Limitations:

- the camera must include the outside region;
- pieces, clocks, or captured pieces may occlude it;
- the surrounding table may be at a different height from the playing
  surface;
- external markers do not prove that the board itself has not moved; and
- board thickness introduces parallax between table-plane and board-plane
  measurements.

External markers are therefore proposed as a fast health signal or trigger,
not as the sole authoritative board alignment measurement.

### 9.2 Permanent projected 8x8 line grid

A projected line grid provides an intuitive manual diagnostic but is not the
preferred automatic estimator.

Near correct alignment, projected and physical lines overlap and produce a
weak null measurement. Pieces, variable line width, gloss, wear, shadows, and
guidance overlays further complicate line extraction. Deliberately shifting
the lines through several phases could improve measurement, but that becomes
equivalent to a phase-fringe method.

The line grid should remain a candidate for user-visible diagnostics rather
than the initial automatic calibration mechanism.

## 10. Preliminary Error Policy

The following values are discussion points to be validated experimentally:

- at most 3% of a square: treat as aligned and do not update;
- 3-5%: gather another independent measurement;
- 5-10%: allow a candidate correction subject to repeated agreement and
  held-out validation;
- greater than 10%: stop relying on the old projection for precise board
  marking until recovery succeeds;
- insufficient or poorly distributed evidence: retain the previous mapping;
- evidence of tilt, lift, or height change: reject planar recovery and require
  explicit calibration.

Hysteresis shall prevent repeated activation and deactivation around a single
threshold.

## 11. Failure and Safety Requirements

- Never overwrite a verified calibration with a single measurement cycle.
- Never update geometry during hand motion or obstruction.
- Never use piece surfaces as board-plane calibration samples.
- Never report success when the optical signal is below its measured
  reliability threshold.
- Preserve the previous mapping on timeout, cancellation, weak modulation,
  insufficient distribution, inconsistent repeated cycles, or failed
  validation.
- Return to the safe projector state after interruption or failure.
- Record the reason when a candidate is rejected or remains inconclusive.
- Require explicit calibration when no trusted prior mapping exists.

## 12. Hardware Experiment

Before selecting the modulation amplitude or measurement cadence, run a
controlled experiment on the target projector, camera, board, and room.

Test at least:

- modulation amplitudes of plus/minus 1%, 2%, 3%, and 5% around 20%;
- light and dark squares;
- normal room lighting and a dim room;
- empty squares and boards with normal piece distributions;
- central and peripheral player viewing positions;
- stationary alignment and known offsets of approximately 3%, 5%, and 10% of
  a square;
- camera auto-exposure enabled and, when supported, fixed exposure;
- normal 60 Hz presentation timing.

For each trial, record:

- camera-space modulation and noise;
- number and distribution of usable squares;
- fitted and held-out alignment error;
- false correction rate when nothing moved;
- recovery success after a known movement;
- total visible measurement duration;
- whether seated players noticed the pattern;
- whether they found it distracting; and
- time until gameplay recognition can safely resume.

The selected operating point shall satisfy both camera reliability and player
acceptability. If no low-contrast board pattern satisfies both, evaluate
external markers and less frequent active measurements.

## 13. Preliminary Acceptance Criteria

A future implementation may be accepted when:

1. It preserves current explicit full-calibration and startup-verification
   behavior.
2. Passive monitoring does not alter a stable verified mapping.
3. Active measurement frames cannot enter gameplay inference.
4. A 5% known displacement is detected reliably under the supported hardware
   conditions.
5. An accepted candidate has independently measured residual error within the
   configured limit.
6. Weak, obstructed, or spatially concentrated evidence remains inconclusive.
7. Board tilt or height change cannot be committed as a planar correction.
8. Failures preserve the previous verified calibration and restore the safe
   projector state.
9. Player visibility and distraction results are documented from physical
   testing.

## 14. Open Questions

Later discussion must decide:

1. Whether active measurements are periodic, movement-triggered, or both.
2. The minimum and maximum interval between optical health checks.
3. The acceptable visible duration of one measurement cycle.
4. The maximum player-noticeability rate in hardware testing.
5. Whether camera exposure and white balance must be locked during capture.
6. Whether modulation is relative to the configured illumination or uses a
   dedicated calibrated optical baseline.
7. Whether outside-board markers are available in the normal camera framing.
8. Which evidence is held out for independent validation.
9. Whether a verified automatic correction is persisted or remains
   session-local until explicitly confirmed.
10. Which conditions pause gameplay projection entirely after an alignment
    failure.

## 15. Proposed First Prototype

The first prototype should:

1. Keep the saved verified calibration as the trusted base.
2. Reuse the current complementary recovery pattern for coarse checking.
3. Reuse the current four-phase fringes for fine measurement.
4. Add adjustable mean-preserving low-contrast rendering.
5. Capture only during a stable idle window.
6. Produce diagnostics and a candidate result without activating or saving
   it.
7. Compare measured accuracy and player visibility across amplitudes.

Automatic activation, persistence, external markers, and continuous gameplay
integration should follow only after the hardware experiment establishes a
reliable and acceptably unobtrusive signal.
