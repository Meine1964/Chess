# Move Detection Performance Specification

## 1. Purpose

Physical moves shall be recognized and acted on as quickly as possible without
weakening the existing protection against false acceptances. This document
defines a staged improvement. Each stage is specified, implemented, covered by
focused tests, passed through the quality gate, and checked on the real
camera/projector before the next stage starts.

## 2. Baseline Analysis

An offline benchmark on a recorded 1920x1080 camera frame with the stored
calibration produced these costs on the GUI thread:

| Work | Cost |
| --- | --- |
| Board-edge activity detector, full frame | about 107 ms per observation |
| Reference move tracker, quiet board | about 41 ms per observation |
| Reference move tracker, changed board | about 58 ms per observation |
| Live preview conversion and smooth scaling | about 10 ms per frame, about 300 ms per second at 30 fps |

The occupancy timer requests a tick every 100 ms, but one tick costs about
150-165 ms, so the effective observation period is about 200-250 ms.
Acceptance needs four tracker observations after the hand leaves: the first
quiet frame still differs from the last hand frame, two settled observations
follow, and the candidate must be seen twice. Offline play then marks the
accepted move for one second and waits a further fixed second for projector
black before observation resumes.

Lichess opponent moves arrive through the account and board event streams.
On a network that blocks streaming response headers, the worker falls back to
polling `/api/account/playing` every five seconds.

## 3. Stages

1. Measurement and optional live preview.
2. Cheaper image processing: cropped board-edge detection with geometry
   cached per camera grid, and cheaper tracker brightness normalization.
3. Shorter Offline blind period: accepted-move marking for 0.5 seconds and
   frame-confirmed projector black instead of a fixed one-second wait.
4. Background detection with frame-to-frame motion comparison, a 50 ms
   observation period, and time-based settling and candidate stability.
5. Reliable Lichess event streaming, with polling retained as a diagnosed
   fallback.

Stages 4-5 are planned and are specified in detail when they start.

## 4. Stage 1: Measurement and Optional Live Preview

### 4.1 Detection timing diagnostics

The application shall measure every occupancy tick:

- Total tick duration.
- Interval between consecutive tick starts (the effective observation period).
- Board-edge detector observation duration when the detector ran in that tick.
- Reference move tracker observation duration when the tracker ran in that
  tick.

Timing statistics cover the most recent 50 measurements per quantity and
report the mean and maximum in milliseconds.

The application shall measure the move detection latency: the time from the
last tick that still showed motion to the tick that accepted the move. A tick
shows motion when the board-edge indicator is active or the tracker reports
`activity` or `waiting-for-clear`. Latency is recorded for `accepted` and
`compound-accepted` tracker results only when motion was observed since the
previous acceptance. Camera capture latency before a frame reaches the
application is not included.

Each acceptance with a measured latency records a `move-detection-timing`
runtime event containing the latency and the timing statistics. Every runtime
state snapshot includes the current timing statistics and the most recent
latencies under `tracker.detection_timing`.

Timing measurement shall not change any detection decision.

### 4.2 Optional live camera preview

The Camera menu shall contain a checkable **Show live preview** action. The
choice persists and defaults to off.

- While the action is off, incoming camera frames are still decoded and passed
  to calibration, alignment monitoring, occupancy, and move tracking, but they
  are not converted, scaled, or drawn in the preview. In both offline and
  Lichess modes, the physical position occupies the top pane; enabling
  preview replaces it.
- While the **Focus and point camera** dialog is open, or while the projector
  shows the pattern from **Projector > Show focus pattern**, the live preview
  is shown regardless of the setting; the focus dialog also draws the
  saved-board guide outline. When the dialog closes or the projector output
  changes, the physical position returns if the setting is off.
- Camera acquisition and all detection consumers continue at the camera's
  available rate, but live-preview conversion, smooth scaling, and drawing are
  limited to at most 10 frames per second. Each preview refresh uses the newest
  available frame; preview throttling must not queue stale frames or change
  calibration, alignment, occupancy, or move-tracking input.
- Snapshots, calibration clearance views, and other frozen still images can
  be opened with live preview off. Turning **Show live preview** off dismisses
  any frozen image and immediately returns to the physical position unless a
  focus preview is active. **Resume live camera** dismisses the frozen image
  and immediately shows the live preview or physical position according to
  the setting and focus state.

### 4.3 Acceptance criteria

1. With the preview off, a full Offline game is detected as before.
2. Runtime events include `move-detection-timing` after accepted moves, and
   the runtime state reports tick and detector timings.
3. The focus dialog shows the live preview with the preview setting off.
4. The preview setting persists across restarts.
5. A 30 FPS camera causes at most 10 live-preview renders per second while
   detection continues to receive every delivered frame.

### 4.4 Implementation status

Implemented. `src/chess_camera/detection_timing.py` provides the rolling
statistics and latency measurement. The board-edge detector and the reference
tracker expose their observation count, last observation duration, and, for
the tracker, last state; `CameraWindow` measures each occupancy tick around
the unchanged occupancy logic. Live preview rendering is driven by a 100 ms
timer from the latest decoded frame rather than by every camera-frame callback.
Focused tests cover the statistics, the latency rules, the detector timing
properties, and the preview gating and refresh behavior.

Hardware baseline with the preview off (50 ticks, three Offline moves):
occupancy tick mean 99 ms (max 391 ms), tick period mean 190 ms (max
409 ms), board-edge detector mean 66 ms (max 209 ms), reference tracker mean
60 ms (max 228 ms), and move latency after the last observed motion of 0.38,
0.92, and 1.34 seconds.

## 5. Stage 2: Cheaper Image Processing

Stage 2 reduces processing cost without changing detection decisions.

### 5.1 Cropped board-edge detection

- **Diagnostics > Reset obstruction baseline** lets the operator recover
  from a stuck crossing without moving the chess pieces. Clear hands and
  other objects, then select the action to confirm the board is unobstructed.
  With a calibrated, verified live camera and normal black projector output,
  the action waits for distinct fresh frames to settle before replacing
  the gameplay edge detector's baseline. While waiting, the obstruction
  gate remains blocking. It must not capture on timeout, loss of eligible
  camera/output, or capture error; report the failure and leave the previous
  baseline unchanged by the action. On success, normal adaptive updates
  resume immediately. The action does not replace the move reference,
  alter game state or clocks, or save a dataset image.

- The board-edge detector processes only a crop of the camera frame: the
  bounding rectangle of the guidance region (board plus one-square halo)
  expanded by 24 pixels and clipped to the frame.
- The crop, the guidance, board, outside, and outer-halo masks, the
  illumination smoothing kernel, the median square area, and the normalized
  smoothing weights are computed once and reused while the camera grid and
  frame size are unchanged.
- A changed camera grid rebuilds the cached geometry. The crop itself is kept
  while the new guidance bounding rectangle, expanded by 4 pixels, still fits
  inside it, so small alignment remaps keep the detector baseline. When the
  guidance region no longer fits, the detector builds a new crop and resets
  its baseline and active state, as when it is first armed.
- Reported component bounds remain in full-frame camera coordinates.
- Region-weighted illumination smoothing treats pixels outside the crop as
  outside the region (zero weight). The previous implementation reflected the
  frame at its border; this only matters where the guidance region touches the
  frame edge, and decisions were verified to be unchanged there.

### 5.2 Exact cheaper statistics

- The median brightness difference between two 8-bit images is computed from
  a histogram of the differences and equals the floating-point median,
  including the half-value result for an even pixel count.
- Applying a brightness offset to an 8-bit image uses a lookup table that
  reproduces the previous floating-point clip and truncation exactly.
- The board-edge detector and the reference tracker's candidate brightness
  normalization use these helpers.

### 5.3 Unchanged behavior

Registration of the canonical board keeps full-resolution phase correlation,
because half-resolution correlation produced shift errors up to 0.6 pixels.
Thresholds, morphology, component rules, and tracker decisions are unchanged.

### 5.4 Acceptance criteria

1. On recorded camera frames with simulated hand crossings, brightness
   changes, and noise, the edge detector reports the same active and crossing
   decisions and component statistics as before.
2. Candidate normalization output is pixel-identical to the previous
   implementation.
3. The board-edge indicator and Offline move acceptance behave as before on
   hardware, with lower `tracker.detection_timing` values.

### 5.5 Implementation status

Implemented in `src/chess_camera/image_statistics.py`,
`src/chess_camera/guidance_activity.py`, and
`src/chess_camera/reference_move_tracker.py`. Focused tests cover the exact
statistics helpers and the crop-invariance of edge detection.

A one-off comparison against the Stage 1 implementation on the recorded
1920x1080 camera frame (40 frames with simulated crossings, gradients,
brightness steps, and noise, and the same frames shifted so the guidance
region touches the top of the frame) produced identical decisions and
component statistics and pixel-identical normalization. Measured on the
development machine, the board-edge detector mean dropped from 133 ms to
32 ms and candidate normalization from 23 ms to 10 ms.

Hardware check with the preview off (50 ticks, Offline play, with the Option 1
hand indicator in place so the board-edge detector no longer runs on the
black board): occupancy tick mean 57 ms (max 278 ms), tick period mean 141 ms
(max 327 ms), reference tracker mean 49 ms (max 181 ms), and move latency
after the last observed motion of 0.44, 0.45, 0.62, and 0.67 seconds.

## 6. Stage 3: Shorter Offline Blind Period

After an accepted Offline move, ordinary move verification is paused while
the accepted squares are marked and while projector black settles. A quick
reply made during this pause is only evaluated after it ends. Stage 3 shortens
the pause without weakening the settling guarantee.

### 6.1 Behavior

- The accepted-move marking is shown for 0.5 seconds instead of one second.
- After the marking is removed, a dedicated `BlackoutSettlingDetector`
  instance, separate from the Lichess guidance detector, observes each
  occupancy tick with the parameters proven for Lichess guidance: frames from
  the first 400 ms are discarded, and three consecutive observations with
  stable global luminance and stable per-square exposure end the pause early.
  An unstable observation resets the count.
- The detector's own one-second limit and the generation-guarded one-second
  timer both remain fallbacks, so the pause never exceeds the previous fixed
  one second. If the detector cannot run (no frame, no calibration, or an
  error), the timer ends the pause.
- A hand or other motion during settling keeps the observations unstable, so
  the pause ends at the fallback, as before Stage 3.
- When the pause ends for any reason, transient tracker activity is reset, as
  before. The runtime event stream is not extended for each pause, but the
  projector status reports whether settling was confirmed by frames or ended
  at the fallback.

### 6.2 Unchanged behavior

The next-turn dot, the generation guards, the alignment-monitor pause and
black transitions, and every Lichess, illegal correction, reconciliation, and
startup blackout are unchanged. When fresh camera frames confirm that the
accepted-move marking has returned to stable black output, use that settled
frame as the accepted visual reference and persist it before watching for the
next move. Logical position, turn, clocks, and the accepted move remain
unchanged. The one-second fallback retains the already committed acceptance
frame because it has no frame-confirmed settled replacement.

### 6.3 Acceptance criteria

1. The Offline marking is visible for 0.5 seconds.
2. With a still board, verification resumes after frame-confirmed black,
   typically about 0.4 seconds plus three observations after the blackout.
3. With motion during settling, verification resumes at the one-second
   fallback.
4. No false move or ambiguity is reported after an Offline acceptance.
5. A frame-confirmed black transition refreshes the accepted visual reference;
   a timeout fallback does not replace it.

### 6.4 Implementation status

Implemented in `CameraWindow` (`_project_offline_accepted_move`,
`_finish_offline_move_marking`, `_observe_offline_move_marking_blackout`, and
`_finish_offline_move_marking_blackout`). Focused tests cover the 0.5-second
marking, early frame-confirmed completion and reference refresh, the
non-refreshing one-second fallback, and stale generation handling. Hardware
check (2026-11-22, together with the
board-edge hand gate refinement): the user judged Offline move registration
acceptably fast; the recorded move latency was 0.48 s, with a 109.5 ms mean
tick period and a 29.2 ms mean tick. Only one latency sample was retained, so
a multi-move average remains to be recorded.

## 7. Stage 4: Reference-First Gameplay

Continuous 64-square Board Recognition inference shall not precede every
reference-tracker observation after the physical position and accepted
reference are initialized. Once the mode's obstruction gate is clear, the reference tracker shall receive the
current frame directly. Ordinary move acceptance, activity, settling, and
unchanged board observations therefore avoid Board Recognition inference.
[Gameplay obstruction detection](./chessboard-vision-training-specification.md#121-gameplay-obstruction-detection-and-collection)
uses the board-edge motion gate in Offline and active Lichess games. This
does not change reference-first or legal-move verification.

The Board Recognition occupancy head remains authoritative and shall still run:

- During initialization, automatic starting-position detection, reset
  verification, reconciliation, saved-game restoration, and diagnostic mode.
- After an accepted move, once projection/blackout handling permits, to refresh
  the stabilized gameplay occupancy and correction-report evidence.
- Once when the tracker newly enters `pending-castling` or `ambiguous`, so
  authoritative occupancy can resolve exact castling and multi-square evidence.
- Once when the tracker newly enters `waiting-for-clear`, so stable occupancy
  can confirm an otherwise exact ordinary move whose destination footprint is
  disproportionately stronger than its vacated source.

A fallback request shall collect the existing three-observation, two-agreement
full-board result. If that stable result does not resolve the tracker state, the
application shall return to reference-first observation rather than repeatedly
running full-board inference on an unchanged ambiguous position. New activity
may request another fallback cycle.

Starting-position detection shall consume this same on-demand whole-board
result. It shall tolerate one expected starting-rank square whose occupancy
label is `empty` only when its latest occupancy score is at least 75% of the
model threshold and no square outside the 32 starting squares is labelled
occupied.

During gameplay, ten reference-first ticks without an on-demand occupancy
request shall request one full-board stabilization cycle. A non-starting
stable result restarts the ten-tick interval instead of continuing inference.
An expired Offline clock still blocks move tracking, but eligible gameplay
ticks count toward the same starting-position probe without a tracker
observation. An illegal-correction or Lichess guidance blackout also requests a
fresh stabilization cycle when it finishes, before the tracker can reproject
the same correction. If the result does not qualify as a starting position,
normal correction verification resumes without resetting the accepted game.
A verified new starting position replaces the local game,
resets its Offline clock, and saves the new game and reference. Until then,
the timeout and accepted position remain unchanged. The probe still requires
settled black projector output, verified geometry, and a clear obstruction
gate.
For a stable starting result, use fresh physical White/Black side evidence
before accepting or updating the starting reference, even if an orientation
is saved: a half-turn leaves starting occupancy unchanged. If the side is
unresolved, report that and keep checking without replacing the game or allowing
reference-first move processing to skip the check. If confirmed, use the
verified orientation for the new reference. If the game and board are already
at the starting position and the confirmed orientation did not change, retain
the game, reference, and clock rather than resetting them repeatedly.

Obstruction AI, projector safety states, accepted-reference commits, move
legality, and existing full-board occupancy consumers remain unchanged.

### Direct Offline board play

Ordinary board clicks select a piece of the side to move and a legal
destination. Commit a legal move immediately to the Offline game, update its
clock and turn, and save it without consulting the camera. Use the existing
promotion preference. Reject illegal selections with feedback. Do not start
a move from an unresolved turn or while a conflicting physical reset,
restoration or promotion is in progress. Camera-tracked moves remain possible
until an actual UI move commits; a source selection alone does not pause them.

The first committed UI move invalidates the active physical reference and
pauses Offline camera move acceptance. Persist
the pause along with the game. Both players may continue on the UI board;
UI moves do not write physical reference images, collect gameplay training
images, or project accepted-move marks.

Automatically check the physical board against the current UI position
while tracking is paused. No menu command is needed. Under the existing
camera geometry, projector and obstruction gates, require fresh, distinct
frames with stable exact occupancy, no unknown squares, and a matching
latest frame. Use that frame as the new reference and clear the persisted
pause without changing the logical game, turn, or clock. The occupancy check
does not identify piece types or colours; the operator must place the same
pieces shown in the UI. When the physical occupancy does not match the saved
game, automatic starting-position reset still runs. A stable
standard setup that passes the usual occupancy and White-side checks starts a
new Offline game, resets its clock, establishes a new reference, and clears
the persisted pause without a menu action. A match to the saved game's
occupancy instead resumes that game without resetting it. Any other mismatch,
uncertain frame, or unavailable recognition keeps tracking paused.
A new UI move restarts verification against the new position. An explicit
verified new-game reset also clears the pause.

The **Undo last move** button beside **Turn** is available only for Offline
play and requires an accepted move in the current game and app session.
Each click rolls back one accepted move, whether played on the physical board
or on the UI, restoring the complete legal state and updating the displayed
position and turn immediately. It clears obsolete move and correction
markings, persists the rolled-back game, and invalidates the physical reference
without saving gameplay images. The camera resumes using the same matching
and confirmation rules as for a UI move. An active setup, restoration,
reconciliation, or promotion must finish before undo can run. Undo does not
affect Lichess or require a working camera; no history is loaded on restart.

If occupancy keeps disagreeing, **Game > Confirm physical board matches**
allows the operator to confirm that every piece matches the current UI
position, including colour and piece type. This one-shot fallback is only for
paused Offline camera tracking. It skips occupancy matching for that reference
only. Require a fresh frame after confirmation with verified camera geometry,
known orientation, black projector output, and a clear obstruction gate.
A new move, position or orientation change, camera reset, or mode change
invalidates the confirmation. Replace the reference and persist the resumed
state without applying a move or changing the turn or clock. If reference
creation fails, report it and keep tracking paused. Subsequent camera moves
use normal validation.

After a settled change, the reference tracker shall first attempt an exact
unique two-square ordinary legal signature using geometric evidence alone.
This fast path shall not consult the Board Recognition colour head.
Piece-color classification remains the fallback for every non-ordinary
signature, compound move, weak or ambiguous ordinary signature, destination
inference, and illegal-move analysis.

That fallback shall use the colour output from the same whole-board inference
only after stable occupancy is available. Exact
ordinary geometry shall continue to avoid both occupancy and colour inference.
Ambiguous, pending-capture, pending-castling, pending-en-passant, and
waiting-for-clear results shall request stable occupancy whenever they remain
unresolved. A previous stable cycle that did not resolve the observation shall
not permanently suppress later occupancy cycles for the same physical board;
the application must retry until the tracker accepts, rejects, returns to
watching, or the physical observation changes.
Once a fallback cycle produces stable occupancy, that occupied-square set
shall remain attached to consecutive tracker observations while the tracker is
settling, confirming a candidate, or waiting for completion of the same
capture, castling, or en-passant signature. Hand entry, renewed activity,
acceptance, rejection, reset, or another stable occupancy cycle invalidates or
replaces the retained set. Candidate confirmation must never alternate between
occupancy-backed and occupancy-free observations.

### 7.1 Acceptance criteria

1. An initialized unchanged gameplay board runs the reference tracker without
   invoking Board Recognition.
2. Ordinary legal and illegal relocations retain their existing tracker and UI
   results.
3. Pending or ambiguous colour-dependent evidence requests a stable full-board
   occupancy cycle and forwards it to the tracker. If the result remains
   unresolved, a later cycle is requested again rather than leaving the
   tracker permanently without occupancy. Stable fallback evidence remains
   available for every consecutive candidate-confirmation observation.
4. Accepted moves request a deferred full-board refresh without delaying move
   acceptance.
5. Initialization, reset, reconciliation, restoration, and diagnostic mode
   continue to evaluate all 64 squares.
6. A physically complete starting position is
   recognized even when the reference tracker continuously reports `watching`.
7. An exact unique ordinary legal move is accepted without invoking piece-color
   classification, while weak and special-move regressions retain their
   previous results.
8. A stable starting position with one strong sub-threshold expected square
   and no unexpected occupied square starts a new game; a genuinely absent
   piece or any occupied middle square does not.
9. After an Offline timeout, automatic reset continues probing at the bounded
   interval without accepting moves. The new game and reset clock are saved
   only after starting occupancy and the White side are verified.
10. When returning a moved pawn to its home square triggers illegal correction,
    a complete starting setup is recognized after the correction blackout.
    A partial setup leaves the accepted game intact and allows correction
    verification to continue.
### 7.2 Implementation status

Implemented. Reference-first scheduling performs no neural inference for an
exact ordinary move. Colour-dependent ambiguous or pending results request
stable Board Recognition output, then consume the occupancy and colour heads
from one complete-board inference. The dedicated starting-position model and
all crop-based inference paths have been removed.

The Offline correction-blackout path is covered by automated regressions for
a complete starting setup and a partial setup.
Physical camera/projector verification remains pending.

## 8. Stage 5: Passive per-move profiling

### 8.1 Persistent per-move profile

Every accepted camera-recognized Offline or Lichess move shall retain the
existing active eligible-recognition time and additionally record:

- UCI and SAN identity;
- total wall time from the first observed tracker activity through local
  acceptance;
- recognition wall time from the first observed tracker activity until the
  camera has recognized a promotion relocation and opens piece selection;
- promotion-selection time from that recognition boundary through final local
  acceptance;
- eligible fresh-frame count and verification retries;
- tracker-state observation counts and elapsed time by state;
- cumulative reference-tracker and Board Recognition processing time;
- occupancy and colour-head usage and uncertainty counts;
- the final recognition decision details.

The SQLite schema shall migrate existing databases in place. Historical rows
remain queryable with unavailable new fields left null or empty. Writes shall
name columns explicitly so future additive migrations cannot misalign values.
Telemetry failures remain observational: report them through the existing
logger and never reject or delay a move.

### 8.2 Unresolved Offline attempts

Passive profiling shall also retain an Offline recognition attempt when
tracker evidence entered an unresolved recognition state and was then
abandoned, replaced, reset, or returned to watching without acceptance.
Relevant states include ambiguous, candidate, pending capture, pending
castling, pending en passant, and waiting for clear. Activity, settling, and
ordinary unchanged-board observations alone shall not create unresolved rows.

An unresolved row shall include the game session, end reason, active and wall
time, eligible frames, tracker-state counts and durations, processing totals,
model usage and uncertainty, decision details, and the last tracker message.
Persistence remains observational and must not alter tracker decisions,
projector behavior, clocks, or move acceptance.

When decision details identify a proposed UCI and a later observation identifies
a different proposed UCI before acceptance, close the previous attempt as
`candidate-changed` immediately before accounting for the new proposal. Start a
new attempt with the current observation so the ultimately accepted move does
not inherit elapsed time, retries, states, or model evidence from a different
physical relocation. Repeated observations of the same UCI remain one attempt.

### 8.3 Offline timing report

**Tools > Offline move timing report...** opens an automatically refreshing
report for the current Offline game, or the latest recorded Offline game when
no current game has data. No benchmark, fixed sequence, expected move, start
button, countdown, or separate gameplay mode is required.

The report combines accepted moves and unresolved attempts in recording order.
Accepted rows show UCI/SAN, move kind, active time, recognition wall time,
promotion-selection time, total wall time, eligible frames, verification
retries, geometry/AI path, and tracker-state counts. For non-promotion and
historical rows, recognition wall time defaults to the available total wall
time and promotion-selection time is unavailable. Unresolved rows show their
end reason and last tracker message with the same available timing and state
evidence. A summary reports accepted count, median and p95 active latency, and
unresolved count. The current in-memory unresolved attempt shall be shown while
it is still active, but is not part of persisted totals until it ends.
Application shutdown ends and persists such an active attempt.

Passive observation can measure accepted-move latency and expose unresolved
recognition work. It cannot independently identify a physically executed move
that produced no relevant tracker evidence, nor prove that an accepted move
was physically correct. Miss and wrong-acceptance rates therefore require a
separate declared or reviewed source of truth and are not claimed by this
report.

### 8.4 Acceptance criteria

1. An existing telemetry database migrates without losing historical rows.
2. Newly accepted moves retain UCI/SAN and the available stage breakdown.
3. Tracker activity, blocked intervals, and eligible recognition contribute to
   wall and active time according to their distinct definitions.
4. An unresolved special-move or ambiguous attempt is persisted once when it
   ends without acceptance; ordinary watching and activity noise are not.
5. The report combines current-game accepted and unresolved rows without
   requiring operator declarations or changing normal Offline gameplay.
6. Profiling does not change move-recognition decisions, gameplay model
   selection, clocks, projection, or normal move persistence.
7. Promotion reports separate camera recognition latency from operator
   piece-selection latency while preserving total wall time.
8. A changed proposed UCI produces a separate unresolved attempt and the final
   accepted move contains only its own timing evidence.

### 8.5 Implementation status

Implemented. Detailed accepted moves and unresolved Offline attempts are
persisted automatically, and **Tools > Offline move timing report...** combines
them by game with accepted latency statistics. Promotion rows retain total
wall time while reporting camera recognition wall time and operator
piece-selection time separately. Existing databases migrate additively. The
former guided fixed-sequence benchmark, its menu action, lifecycle tags, fixed
protocol, timing controls, and camera-acceptance signal have been removed.

Focused validation covers legacy-schema migration, detailed accepted and
promotion timing, single-write unresolved special-move evidence, suppression
of settling-only noise, candidate-change attribution, report rendering, and
existing tracker and whole-board behavior.
