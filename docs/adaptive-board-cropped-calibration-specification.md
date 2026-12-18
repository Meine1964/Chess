# Adaptive Board-Cropped Calibration Specification

## Purpose

Provide a third projector calibration method that minimizes light outside the
physical chessboard while preserving the existing empty-board Gray-code and
populated complementary-coded calibration methods unchanged.

## Capture Sequence

1. Capture a stable projector-black populated-board reference.
2. Detect the physical board once while the projector remains black.
3. Briefly project one full-field uniquely coded discovery pattern.
4. Allow at least 250 ms for the camera pipeline to begin reaching the coded
   pattern, reject frames that still match the black reference, and require
   three mutually stable changed frames. Return the projector to black before
   performing coded-marker detection and rough-fit processing.
5. Fit a rough camera-to-projector homography from at least four coded
   markers observed on the board plane. If too few markers decode or too few
   corners agree, retry marker decoding on the same captured images at twice
   the resolution. Convert the recovered corners back to native camera
   coordinates before fitting and apply the same fit thresholds. This rough
   fit localizes later projection; it is not a substitute for Gray code or
   validation in Full calibration. If a new automatic attempt is needed,
   alternate between two marker placements so that a marker split by a
   light/dark square boundary is not always projected in the same place.
   When a previously active mapping for the same selected camera and
   projector is available, a coded-discovery fit failure may instead remap
   that mapping from its saved camera grid to the freshly detected board grid
   and use it only as the rough discovery seed. This fallback is specifically
   for board movement: it shall require a fresh projector-black board
   detection, validate that the remapped projector grid remains on the
   selected projector, and record the rejected coded-discovery reason.
   Gray-code and Full calibration shall continue with their normal dense
   measurement and validation stages; the seed never substitutes for those
   stages. Pattern-only calibration may complete from the remapped active
   mapping and shall return to the normal alignment monitor for subsequent
   live verification. Without an active mapping, or when remapping is invalid,
   retain the coded-discovery failure.
6. Transform the board into projector coordinates and create a convex mask
   expanded by half the median projected square size.
7. Project every normal and inverse Gray-code image only inside that expanded
   mask; all pixels outside it remain black.
8. Decode the cropped Gray-code captures inside the camera-space board mask,
   fit the final dense projector mapping, and validate it with surplus
   targets on usable squares (see "Validation with pieces").

## Exposure and Failure Handling

- The full-field discovery pattern shall use a black background, settle for at
  least 250 ms, and remain visible until three changed, mutually stable camera
  frames have been averaged. Frames that still match the black reference and
  unstable transition frames shall not count toward the average. The existing
  capture watchdog bounds the visible interval.
- Marker detection and rough-homography fitting shall occur while the
  projector is black. A failed rough fit shall report the underlying
  calibration error and end the attempt rather than repeatedly flashing the
  discovery pattern, except when the active-mapping board-movement fallback
  above supplies the rough seed within the same attempt.
- Projector-black reference capture may continue to average the existing
  number of frames because it does not disturb nearby players.
- Cropped Gray-code capture shall be transition-synchronized rather than use a
  fixed settling delay. After displaying each pattern, reject camera frames
  that still match the previously accepted pattern. Accept the new pattern
  only after two consecutive frames are mutually stable, then average those
  two frames. The required change threshold shall scale down for patterns
  whose projector-space difference inside the board mask is small.
- **Black resynchronization.** Before the first Gray-code pattern, and before
  every pair recapture, keep the projector black and wait until the camera
  shows it. Each change-detection comparison is only valid when the
  reference image matches what the camera currently sees.
  - Accept two consecutive frames that each differ from the black reference
    on at most 2% of the board pixels. Their average becomes the new
    reference.
  - After one second without a match (for example after an exposure or
    room-light change), accept two consecutive mutually stable frames
    instead. By then the camera pipeline shows the black projector.
  - The capture watchdog bounds the wait.
  - Field evidence: rough fitting blocks the event loop, so camera frames
    still showing the coded discovery pattern were delivered after the
    first Gray-code pattern appeared. They differed from the old black
    reference and were accepted. Every later capture then showed the
    previous pattern: the X bit 1 pair was exactly inverted (93% contrast,
    0.4% agreement), and the recaptures kept the lag.
- If two successive cropped projector patterns are identical inside the board
  mask, reuse the previous camera capture without projecting or waiting for a
  redundant image.
- If transition synchronization has not accepted a pattern after 600 ms,
  fall back to three-frame averaging for that pattern. The delay must exceed
  the projector and camera pipeline latency, so a forced capture never shows
  the previous pattern. Field evidence: with a 250 ms fallback, a startup run
  decoded only 14,000 of about 140,000 board pixels, and empty squares failed
  as well as occupied ones.

### Gray-code pair verification

After each inverse capture, check the normal/inverse pair before using it:

- **Contrast:** the fraction of camera board pixels whose normal and inverse
  images differ by at least eight grey levels.
- **Pattern agreement:**
  - Predict each board pixel's projector position with the rough discovery
    homography.
  - Sample the projected normal pattern there, but only where the pattern is
    uniform for 8 projector pixels in every direction. This tolerates rough
    error and piece parallax.
  - Agreement is the fraction of those pixels whose normal and inverse
    images differ by at least eight grey levels with the brighter image
    matching the prediction. Pixels without that difference count against
    agreement: a stale normal frame (still showing the previous projector
    state) differs from the inverse on only about half of them, while every
    pixel that does differ still has the correct sign.
  - The check applies only when at least 5% of the board pixels are usable,
    which covers the coarse bits.
- **Accept** the pair when contrast is at least 30% and, where checked,
  agreement is at least 70%. A stale or mis-synchronized frame gives roughly
  50% agreement or a collapsed contrast. The 70% threshold leaves room for
  dark or occupied squares, whose contrast and parallax lower agreement.
- **Recapture** a failing pair (normal and inverse) at most twice, each time
  after black resynchronization. This re-takes a single image pair and does
  not repeat the calibration.
- **Fail** if the pair still fails: end the attempt with an error that names
  the axis, the bit, and the measured contrast and agreement. Contrast below
  30% is a projector-focus failure; otherwise the attempt is retried (see
  "Failure instructions and automatic retry").

### Capture diagnostics

- For every Gray-code capture, record the step key, the synchronization mode
  (`transition`, `forced`, or `reused`), the changed-pixel ratio, and the
  elapsed time since the pattern was shown.
- For every pair, record the contrast, the agreement, and the number of
  recaptures.
- Store these in the `gray_code_captures` and `gray_code_pairs` details of
  the calibration event.
- On failure, also save the weakest pair as
  `runtime-calibration-gray-weakest-normal.png` and
  `runtime-calibration-gray-weakest-inverse.png`.
- Record the black resynchronization as a `black-sync` capture entry whose
  mode is `matched` or `settled`.
- When coded discovery fails, save the rejected discovery frame as
  `runtime-calibration-coded.png`.

### Failure instructions and automatic retry

Every failure has a category. The category decides whether the attempt is
repeated automatically and which instruction the player sees.

| Category | Typical cause | Automatic retry | Instruction |
|---|---|---|---|
| Board not visible | Board not detected with the projector black and no current live-verified board grid proves that the board region remains inside the camera image, or an outer board corner lies outside the camera image | No | Point the camera so the whole board, including its border, is visible. |
| Board outside projection | The board grid extends beyond the projector display | No | Move the board or aim the projector so the projected image covers the whole board. |
| Clear pieces | Board lattice hidden, a current live-verified board grid is fully inside the camera image but fresh lattice detection fails, insufficient plane support, or too few usable validation squares | No | Clear the identified red-outlined/red squares when available; when initial detection fails before obstructing squares can be identified, remove all pieces. |
| Projector focus | A Gray-code pair keeps less than 30% contrast | No | Focus the projector, keep shadows off the board, and dim strong room light. |
| Camera | No fresh camera frames in time, or the camera resolution changed | Yes | Check the camera connection and close other programs that use the camera. |
| Unreliable capture | Anything else: few coded markers, Gray-code agreement, mapping fit, or validation error | Yes | Keep hands and moving objects away, keep the camera and board still, and check that the projection is sharp. |

- A retryable failure starts a fresh attempt from the black reference after
  one second, at most three attempts in total. The status line reports the
  failed attempt and the retry.
- Each retried failure is recorded as a `calibration-attempt-failed`
  diagnostic with the attempt's images. The final event lists the earlier
  attempt failures.
- Cancelling the calibration also cancels a pending retry.
- When calibration finally fails, show the instruction first, then the
  technical details, in a silent dialog (see the application menu
  specification) and in the projector status line.
- Every instruction ends with "then start Calibration > Full calibration
  again."
- Cancellation, timeout, camera-resolution change, insufficient markers,
  invalid rough geometry, Gray-code decode failure, or validation failure
  shall immediately return the projector to black.
- Failure shall preserve the previous verified calibration and shall not
  automatically invoke either existing calibration method.
- Game clocks, game results, and the board-edge occlusion/activity indicator
  shall remain suppressed throughout discovery, Gray-code capture, and
  validation.
- After successful validation, return to black immediately, without a
  calibrated-grid preview, and restore any remembered square.

## Calibration With Pieces On The Board

Board-cropped calibration shall succeed with pieces in any legal or partial
position, so players never have to clear the board. Pieces are off the board
plane. Their decoded projector coordinates are valid Gray codes but do not
belong to the camera-to-board-plane mapping, and they also cast projector
shadows and occlude neighbouring squares. The calibration therefore searches
for informative board-plane places instead of using every decoded pixel.

Field evidence: with 22 pieces on the board, discovery succeeded, but the
unfiltered dense fit was rejected with "33% inliers, 1.30 px RMS error".

### Empty-square candidates

- After the black reference and board detection, classify every square from
  the colour black-reference frame with the camera-only occupancy model.
- Because the board orientation is unknown, build the empty-square model for
  both rank and file parities. A square is an empty candidate only when both
  models label it empty.
- Occupancy is only a prior. Plane consistency, described below, is the
  deciding test. If occupancy fails or the retained candidates do not satisfy
  the spread rules, repeat the selection using every square.

### Board lattice with pieces

Initial black-frame board detection (`BoardDetector.detect`) first tries all
7×7 interior corners and then the alternating-color quadrilateral detector.
When pieces cover the outer ranks (for example in the starting position),
neither all 7×7 corners nor 85% perimeter color consistency may hold. In that
case, `BoardDetector.detect` falls back to locating the 8×8 board from a
visible 7×5 (or 5×7) block of interior corners:

- Detect `(7, 5)` and `(5, 7)` interior-corner lattices on grayscale (with a
  CLAHE fallback).
- For each detected 5×7 lattice, evaluate the three valid 8×8 board
  placements along the 5-corner axis (`row_start` in `1, 2, 3`, spanning rows
  `1..5`, `2..6`, or `3..7`, and columns `1..7`) with a RANSAC homography.
- Reject candidates whose extrapolated 9×9 grid fails `_is_valid_grid`, whose
  RANSAC inlier ratio is below `0.7`, whose reprojection error exceeds
  `4.0` px, or whose detected 4×8 band has light/dark median contrast below
  `15.0` grey levels.
- Score each valid placement by combining (a) the sum across all 8 rows of
  each row's positive alternating contrast normalized by the detected 4×8
  band contrast, and (b) the minimum Sobel edge strength along the two
  extrapolated outer borders (`row = 0` and `row = 8`), capped at `1.0` of
  the band contrast. Pick the highest-scoring placement as
  `method="visible middle corners"`.

Discovery then refines the rough camera board grid from the black reference.
The existing method needs an unbroken 7×5 block of interior corners, which
only a nearly empty middle board provides. Field evidence: with about 35
pieces spread over the board, discovery failed with "The visible 7x5
middle-board intersections were not detected", before plane support or any
board map existed, so the player received only a generic instruction.

When the 7×5 block is not found, or the block found disagrees with the rough
board location (pieces can form a false lattice), and the rough detection is
not a verified internal-corner detection, the lattice is fitted from
individually visible corners:

- **Candidates:** each of the 49 interior corners is refined with sub-pixel
  corner search, starting from its rough-grid position. A candidate moving
  more than a quarter of a square is discarded.
- **Corner test:** four samples, offset from the candidate by 0.2 of a square
  along both grid axes towards each adjacent square, must form a
  checkerboard corner: both diagonally opposite samples are brighter than
  both of the other pair by at least 16 grey levels. A piece covering a
  sample breaks this pattern, so the corner is discarded.
- **Parity:** the brighter diagonal alternates from corner to corner. Corners
  whose parity disagrees with the majority are discarded.
- **Fit:** a RANSAC homography from board coordinates to camera pixels, with
  a threshold of 5% of a square, selects the inliers. The fit needs at least
  12 inliers, an inlier strictly inside each 4×4 quadrant, and at most
  2 camera pixels RMS error after a least-squares refit. The 9×9 grid is
  then extrapolated from it.

### Clearing instruction when the board is hidden

If the lattice still cannot be fitted, no projector mapping exists yet, so
nothing can be projected. Instead:

- The calibration fails with "Too many pieces cover the board squares."
- The camera preview freezes on the black reference, with four middle rows
  of squares outlined in red. These are grid rows 2–5, or grid columns 2–5
  when more verified corners lie there. Clearing them leaves at least 21
  fully surrounded corners spread over all quadrants.
- The corrective action is "Too many pieces hide the board. Clear the
  squares outlined in red in the camera view, then start Calibration > Full
  calibration again."
- The next calibration start resumes the live preview.

### Phase 1: discovery markers

- Discard coded markers whose camera-space centre lies in a square that is not
  an empty candidate. When fewer than four markers remain, use every
  on-board marker.
- RANSAC on the remaining markers rejects off-plane markers. The rough
  mapping only positions the cropped Gray-code mask, which has a half-square
  margin, so moderate rough error is harmless.

### Phase 2: Gray-code pixel selection

Apply these filters in order, and record how many pixels survive each one:

1. **Contrast:** every normal/inverse bit pair differs by at least eight
   grey levels, and the decoded coordinate lies inside the projector.
2. **Smoothness:** the decoded projector x and y lie within 4 projector
   pixels of their 5×5 camera-neighbourhood median. This removes bit errors,
   piece silhouettes, and shadow edges.
3. **Square interior:** the pixel lies inside the central 80% of a
   candidate square. The square polygon comes from the detected camera grid,
   scaled 0.8 about its centre. This excludes grid lines and the bleed of
   neighbouring pieces.
4. **Per-square plane consistency:**
   - Fit a RANSAC homography, with a 2.5 projector-pixel threshold, to the
     surviving pixels.
   - Keep a square only when it has at least 40 surviving pixels and at least
     80% of them are plane inliers.
   - A square containing a piece fails this test, even if occupancy missed
     it.
5. **Spread:**
   - At least 12 squares are retained.
   - Every 4×4 board quadrant contains a retained square.
   - Retained squares span at least three ranks and three files.

The surviving pixels of retained squares feed the existing dense fit. Its
70% inlier, 2.0 px RMS, and distributed-support checks then apply to the
retained squares, not to the whole board.

Local corner corrections use only plane-consistent pixels from retained
squares. A grid point with fewer than 20 nearby samples, for example the
corner of an occupied square, keeps the global board-plane homography value.
### Validation with pieces

The fixed validation targets of the other methods avoid only the starting
position. In a mid-game position they can land on, or be hidden behind, a
piece. Field evidence: a startup run decoded every Gray-code pair at over 90%
contrast and agreement and passed plane support. Its centre target at
(4.00, 4.00), next to an occupied square, was then measured 37% of a square
off, and the run failed. Board-cropped validation therefore projects more
targets than it needs and tolerates misses:

- **Target placement:** 13 nominal squares, namely the ring of rows and
  columns {1, 3, 4, 6} without its inner four squares, plus the centre
  square (3, 3). Each nominal square is replaced by the nearest unused
  retained square within two squares, preferring squares with fewer
  unretained neighbours. A score of distance plus 0.5 per unretained
  neighbour decides. The target is the centre of that square, so the dot
  lies on the empty board plane. A nominal square with no candidate is
  skipped.
- **Misses:** a target that is not detected, or whose error is at least 10%
  of a square, counts as a miss: a piece hid it or shifted it. No alternative
  location is tried and no refinement is run from the measurements, so a
  piece-displaced dot can never distort the grid.
- **Acceptance:** at least 9 targets must hit, and every 4×4 board quadrant
  must contain a hit. The stored validation result contains only the hits.
  The diagnostics record every target with its square, error, and outcome.
- **Failure:** if too few targets hit, calibration fails with a message
  stating how many hit and how many were required.

The empty-board and populated methods and quick verification keep their
fixed targets, alternatives, and refinement.

### Board map on failure

A failed board-cropped calibration projects a board map whenever plane
support was computed, so the player can see what the calibration could use:

- **Green:** every retained square, meaning usable for calibration.
- **Red:** squares the player must clear. When too few plane-consistent
  squares remain, these are the unretained squares of the central 4×4 block
  (grid rows and columns 2–5). With all 16 retained, every spread rule is
  met. Otherwise no square is red.
- Each square is drawn at 80% of its size, so the board lines stay visible
  between squares. The final mapping is used when available, otherwise the
  rough discovery mapping.
- The map stays on until the next calibration starts or another projector
  output replaces it. It is never shown after a successful calibration.
- Clearing failures are not repeated automatically; only camera and
  unreliable-capture failures are retried (see Failure instructions and
  automatic retry).

### Failure instructions

Every board-cropped failure shows an instruction that matches its category
(see Failure instructions and automatic retry), followed by the details:

- With a map and red squares, or a clear-pieces failure with a map: "Too
  many pieces block the calibration. Green squares were usable; remove the
  pieces from the red squares, then start Calibration > Full calibration
  again."
- When pieces hide the board lattice: "Too many pieces hide the board. Clear
  the squares outlined in red in the camera view, then start Calibration >
  Full calibration again."
- When a current live-verified board grid proves that the board region remains
  inside the camera image but the initial black-frame detector cannot recover
  the lattice, report that pieces prevent board detection and instruct the
  player to remove all pieces. Do not report that the board is outside the
  camera view. Exact obstructing squares are unavailable at this stage.
- Otherwise the category instruction, prefixed by "Green squares were usable
  for calibration." when a map is shown, and by "Calibration failed after N
  attempts." when automatic retries were made.

### Diagnostics

- Every board-cropped calibration records the per-filter pixel counts, the
  retained, plane-rejected, sparse, and occupancy-excluded squares, and
  whether the occupancy prior was used. These are stored in the
  `calibration-completed` or `calibration-failed` runtime event.
- It also saves `runtime-calibration-plane-support.png`, which draws on the
  black reference:
  - accepted pixels in green;
  - smooth pixels rejected by the plane test in red;
  - retained squares outlined in green;
  - plane-rejected squares outlined in red;
  - occupancy-excluded squares outlined in blue.

## Startup And The Calibration Menu

This section describes the retired UI for reference. The application now
uses [continuous automatic calibration](./continuous-automatic-calibration-preliminary-specification.md)
at startup and does not expose the manual Calibration menu.

- Startup never calibrates automatically. Whenever the camera starts or the
  projector selection changes, the application loads the saved calibration
  for the selected projector and verifies it live with the alignment
  monitor, as described in `chess-piece-ui-tracking-specification.md`. While
  the startup camera-grid and optical checks are pending, the idle board
  illumination is suppressed so levels up to 100% cannot erase the physical
  square contrast required for board detection. The configured illumination
  is restored when startup verification completes.
- A matching live camera grid verifies the camera only. Startup also
  performs a live optical check, even when the camera grid matches. Previous
  dot validation does not count as a live check. The matching-grid fast path
  copies the first available projector-black frame, immediately displays its
  first verification pattern, and runs live full-board localization from the
  copied black frame while that pattern is visible. Optical capture still
  begins only after live localization confirms the board grid, because a
  saved-grid optical response alone cannot distinguish projector alignment
  from board movement. Once localized, the shifted measurement pattern and
  inverse accept the saved mapping unchanged when the optical score is at
  least 0.4 and the measured residual is at most 5% of a square.
  Mark projector alignment OK and resume gameplay only after optical
  verification succeeds. An aligned mapping is not rewritten; a verified
  correction replaces it through the normal recovery save path. If the
  check fails, leave projection black and keep the saved calibration for
  later recovery; report the failure without automatically starting Full
  calibration. A selected-square check during gameplay reports only local
  alignment. **Calibration > Validate calibration** still runs independent
  dot validation.
- Without a usable saved calibration, the application stays uncalibrated and
  the projector status says: "Not calibrated. Use Calibration > Full
  calibration." Board features stay disabled until a calibration succeeds.
  No dialog is shown.
- The board-cropped calibration has three menu completion levels:

- **Calibration > Simple calibration (pattern only)** accepts the rough mapping
  fitted from the black reference and coded discovery pattern, then stops
  before Gray-code capture and validation dots.
- **Calibration > Calibration without dots** continues through cropped
  Gray-code decoding and the dense mapping fit, then stops before validation
  dots and local refinement.
- **Calibration > Full calibration** continues through independent validation
  dots and bounded local mesh refinement.

The first two results are explicitly unvalidated. They may be activated and
saved for development use, but their persisted metadata must not contain
fabricated validation measurements or zero-error metrics.
  It works with or without pieces on the board.
- **Calibration > Focus and point camera** is a submenu with two actions so
  the player can focus the camera and the projector and point the camera at
  the board:
  - **Cropped to previous calibration...**: when a saved calibration exists
    for the selected projector display and resolution, the focus pattern is
    limited to the saved board area enlarged by one square on every side
    (everything else stays black). Without such a saved calibration, the
    full-screen focus pattern is shown. When the saved calibration also
    matches the camera and its resolution, the live camera preview outlines
    the saved board position in green, so the player can aim the camera until
    the board fills the outline.
  - **Full screen (not cropped)...**: always shows the full-screen focus
    pattern without cropping to a saved calibration and without a saved-board
    camera guide outline.
  - Both actions open the same non-modal silent pop-up, "Focus and point the
    camera", offering **OK**. The live preview keeps updating behind it.
  - **OK** turns the projector black and removes any outline. It does not
    start a calibration.
  - Restarting the camera or changing the projector closes an open pop-up.
  - Both actions are unavailable while a calibration runs or no camera is
    active.
- On success, a calibration is activated and saved. On failure, the
  previous verified calibration stays active when there is one; otherwise
  the application stays uncalibrated.

## Isolation

- The Calibration menu offers the **Focus and point camera** submenu
  (**Cropped to previous calibration...** and **Full screen (not
  cropped)...**), **Simple calibration (pattern only)**, **Calibration without
  dots**, **Full calibration**, **Validate calibration**, and **Cancel
  calibration**.
- The empty-board, populated, and quick-realignment calibration code stays in
  place but has no menu action. Its removal is a separate decision.
- Saved calibration schema 2 records the calibration mode and uses a null
  validation value for the two reduced modes. Schema 1 full calibrations remain
  loadable.

## Acceptance Criteria

1. The discovery phase detects the board while black, waits at least 250 ms,
   rejects stale and unstable camera frames, averages three stable coded
   frames, and returns to black before fitting the rough mapping.
2. Every Gray-code frame is black outside the expanded projector-board mask.
3. The final mapping comes from dense Gray-code decoding, not the rough coded
   homography.
4. Existing calibration methods retain their current steps and timing.
5. The third action participates in the existing active/cancel UI lifecycle.
6. Focused controller and pattern tests cover masking, capture timing, final
   dense fitting, and isolation of existing modes.
7. Calibration overlays remain absent throughout capture, and success returns
   the projector to black without a grid preview.
8. With synthetic off-plane piece regions covering the starting position, the
   unfiltered dense fit is rejected, and the piece-tolerant selection produces
   a grid within one projector pixel of the true grid.
9. Too few plane-consistent squares produce a calibration error that names
   the retained-square count.
10. Startup loads and optically verifies the saved calibration, even if the
    camera grid matches, and never starts Full calibration. Startup suppresses
    idle board illumination until verification succeeds. Without a saved
    calibration it
    stays uncalibrated and points the player to Calibration > Full calibration.
11. A Gray-code pair whose predicted-pattern agreement or contrast is too low
    is recaptured at most twice, and then fails with a message naming the
    bit.
12. A failure after plane support projects retained squares in green, and
    after a plane-support failure also the unretained squares of the central
    4×4 block in red. Every failure states a corrective action.
13. Validation targets lie on retained square centres. Calibration succeeds
    when at least 9 targets hit and every quadrant has a hit, even if a
    piece hides or displaces the others. Misses never feed refinement.
14. With pieces breaking every 7×5 block, discovery fits the board lattice
    from individually visible corners to within one camera pixel. When too
    few corners are visible, the failure outlines the squares to clear in the
    camera view and names that action.
15. Calibration > Focus and point camera offers **Cropped to previous
    calibration...** (crops the focus pattern to the saved board area plus
    one square, or full-screen without a saved calibration, and outlines the
    saved board when the camera matches) and **Full screen (not cropped)...**
    (always shows the full-screen focus pattern without cropping or a
    saved-board outline). In both modes, OK returns the projector to black
    without calibrating.
16. Camera frames that still show the coded discovery pattern after the
    first Gray-code pattern appears are not accepted as Gray-code captures,
    and a recaptured pair is not compared with a stale reference.
17. Each failure shows the instruction for its category. Camera and
    unreliable-capture failures are retried automatically up to three
    attempts in total before the player is asked to act.
18. When pieces cover the outer ranks so that neither 7×7 inner corners nor
    85% perimeter color consistency succeeds, `BoardDetector.detect` locates
    the 8×8 board from a visible 7×5 or 5×7 interior-corner lattice, picking
    the true 8×8 placement (`row_start` in `1, 2, 3`) to within a few camera
    pixels.
19. Board discovery and grid validation impose no lower bound on the board's
    area relative to the camera image. A small but detectable board may
    calibrate. The board must still be fully inside the camera image and pass
    convexity, grid-spacing consistency, corner evidence, and reprojection
    checks; removing the relative-area floor does not turn an undetectable
    board into a successful calibration.
20. Removing the relative-area floor shall not make calibration perform
    unbounded expensive analysis of camera noise. Quadrilateral discovery
    deduplicates equivalent contours across threshold passes, ranks candidates
    by geometric area, and applies expensive grid scoring to a bounded set.
    This work bound is independent of the candidate's percentage of the camera
    image and therefore does not reintroduce the small-board rejection.

## Implementation Status

Implemented as three staged Calibration-menu actions sharing the board-cropped
pipeline. The existing empty-board and populated methods retain their original
capture sequences and code but no longer have menu actions. Hardware testing
confirmed successful dense calibration and the faster
transition-synchronized cropped Gray-code cycle. The
transition-synchronized, watchdog-bounded three-frame discovery policy and
five-second completion-preview lifecycle are automated-test validated and
await a final physical retest.

Piece-tolerant plane-support selection, occupancy-prior marker filtering,
and the plane-support diagnostics are implemented and validated by automated
tests. The synthetic starting-position test confirms that the unfiltered fit
is rejected while the plane-support fit stays within one projector pixel.

The 600 ms forced-capture delay, Gray-code pair verification with at most
two recaptures, and the per-capture and per-pair diagnostics are implemented
and validated by automated tests (matching, stale, and collapsed pairs;
recapture then failure). A hardware startup run with pieces confirmed that
every pair passed with over 90% contrast and agreement and that plane support
succeeded. The fixed starting-position validation targets then failed on a
piece, which led to the surplus-target validation.

Surplus-target validation on retained squares, the green/red board map on
failure, and the corrective action for every failure are implemented and
validated by automated tests: target selection avoids unretained squares,
validation succeeds with 10 of 13 hits without refinement and fails with 8,
the map colours, and RGB projector output. They await a hardware retest. The
contrast and agreement thresholds, the forced-capture delay, and the
smoothness and per-square inlier thresholds also await further hardware
validation with pieces on the board.

The piece-tolerant board lattice and the camera-view clearing instruction are
implemented and validated by automated tests: the starting position and a
scattered position with an unverified rough grid fit within one camera pixel,
fully covering pieces raise the clearing error with red outlines on the middle
band, and a calibration failure freezes the camera view with the clearing action.
On the field image of the failed 35-piece startup, the fit verified 41 of the
49 interior corners at 0.65 camera-pixel RMS. A hardware rerun of the
complete calibration with that position confirmed it.

Startup never runs Full calibration. It loads the saved mapping and starts
optical verification using the saved occupied squares, or reports "Not
calibrated" without a dialog. Automated tests cover an unchanged camera grid
with an aligned, shifted, or missing optical response. Physical startup
verification of these cases remains pending.

The **Calibration > Focus and point camera** submenu (**Cropped to previous
calibration...** and **Full screen (not cropped)...**) is implemented and
validated by automated tests: the cropped action crops the pattern to the
enlarged saved board area (or falls back to full-screen without a saved
calibration) and sets the camera guide outline only when the saved calibration
matches the camera; the full-screen action always shows the full-screen
pattern without cropping or a camera guide outline even when a saved
calibration exists; the dialog offers only OK, OK returns the projector to
black without calibrating, and a stale dialog is ignored. The dialog
interaction and the preview outline await hardware confirmation.

Visible-middle board localization (`BoardDetector._detect_from_visible_middle`)
is implemented and validated by automated tests (populated starting position
and shifted 7×5 visible lattice) and against the captured black-reference
field frame (`runtime-calibration-black.png`, matching the saved calibration
within 1 camera pixel).

All pop-ups use no icon so Windows plays no alert sound; an automated test
confirms that the shared helpers set no icon and that confirmations return
true only for Yes. The silence itself awaits hardware confirmation.

Device loss is implemented and validated by automated tests: removing the
active camera cancels calibration, blacks the projector and deactivates the
calibration; removing the projector display closes the projector window and
deactivates the calibration, and its return reopens the window black and
reloads the saved calibration. The camera-error path blacks the projector
without deactivating the calibration.

Black resynchronization, failure categories, automatic retry, and the
instruction dialog are implemented and validated by automated tests:
lagging pattern frames are rejected until two frames match the black
reference, an unreliable failure is retried twice and then reported with
the earlier attempt failures, a board-not-visible failure is reported
without retry, each category produces its instruction, and Full calibration
failures show the instruction dialog. The resynchronization fix for the field
failures (stale coded frames in the first Gray-code capture) awaits a
hardware retest.

Automated tests cover magnified marker decoding and staggered retries.
The moved-board active-mapping fallback is implemented and automated-test
validated: coded discovery is attempted normally, an unreliable fit can remap
the active mapping to a fresh black-frame board grid, and the resulting seed
continues through the selected calibration stage. Full calibration still
performs dense Gray-code measurement and validation. If startup alignment
recovery rejects a loaded saved calibration, invalidation shall retain that
same-camera/projector mapping as a calibration-only fallback seed. A subsequent
Simple or Full calibration may remap it to the fresh board grid even though no
mapping remains active for gameplay. Other calibration invalidation paths clear
the fallback, and successful activation clears any obsolete retained seed.
Hardware confirmation with a deliberately moved populated board remains
pending.
Replaying the captured marker frames that previously failed reaches Gray
code and passes dot validation with simulated later frames. Live hardware
confirmation remains separate from that replay.

Validation:

- Projector calibration module after retained-seed recovery fix: 125 passed.
