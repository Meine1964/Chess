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
4. Reference-first gameplay that avoids neural inference for exact geometry.
5. Passive per-move profiling of accepted and unresolved attempts.
6. Fresh-frame-driven background recognition with time-based state
   transitions, bounded latest-frame backpressure, and deadline-only timers.
7. Reliable Lichess event streaming, with polling retained as a diagnosed
   fallback.

The first Stage 6 migration is implemented; its owned-worker and asynchronous
fallback phases remain planned. Stage 7 is specified in the Lichess
synchronization document.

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
  the setting and focus state. Successful calibration also dismisses any
  frozen pre-calibration image so Offline and Lichess modes return to the
  physical position automatically when live preview is off.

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

During gameplay, five seconds of reference-first operation without an
on-demand occupancy request shall request one full-board stabilization cycle
for automatic starting-position detection. A non-starting stable result
restarts the five-second interval instead of continuing inference.
An expired Offline clock still blocks move tracking, but eligible gameplay
time counts toward the same starting-position probe without a tracker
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

### 8.3 Gameplay diagnostics viewer

Gameplay telemetry is collected and persisted automatically during normal
play. Collection does not depend on opening a window or selecting a menu item.
**Tools > View gameplay diagnostics...** only opens an automatically refreshing
viewer for the current Offline game, or the latest recorded Offline game when
no current game has data. No benchmark, fixed sequence, expected move, start
button, countdown, or separate gameplay mode is required.

For Offline play, camera acceptance is authoritative and closes the attempt as
accepted. For Lichess play, camera acceptance starts the submission phase but
does not yet create an accepted telemetry row. The attempt closes as accepted
only after authoritative Lichess confirmation, while explicit rejection or an
uncertain submission outcome closes it as unresolved. Network confirmation
latency shall not be added to active recognition time, and rejected retries
shall never appear as accepted moves.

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
9. A local Lichess move is persisted as accepted only after authoritative
   confirmation; rejected and uncertain submissions remain unresolved.

### 8.5 Implementation status

Implemented. Detailed accepted moves and unresolved Offline attempts are
persisted automatically, and **Tools > View gameplay diagnostics...** displays
the recorded information by game with accepted latency statistics. The viewer
does not enable, disable, or otherwise control collection. Promotion rows
retain total wall time while reporting camera recognition wall time and
operator piece-selection time separately. Local Lichess attempts now remain
pending until authoritative confirmation; rejected, uncertain, and
local-commit-failed submissions persist as unresolved rather than accepted.
Existing databases migrate additively. The former guided fixed-sequence
benchmark, its menu action,
lifecycle tags, fixed protocol, timing controls, and camera-acceptance signal
have been removed.

Focused validation covers legacy-schema migration, detailed accepted and
promotion timing, single-write unresolved special-move evidence, suppression
of settling-only noise, candidate-change attribution, authoritative Lichess
acceptance, unresolved Lichess rejection, report rendering, and existing
tracker and whole-board behavior.

## 9. Stage 6: Fresh-frame-driven recognition

### 9.1 Scheduling model

Gameplay recognition shall not depend on a fixed-period occupancy polling tick.
The arrival of a fresh camera frame shall be the normal event that offers new
visual evidence to the recognition state machine. Control events such as a
projector-mode transition, calibration replacement, game-position change, or
deadline expiry may invalidate or pause recognition, but shall not fabricate a
visual observation or advance a visual confirmation count.

Each delivered frame shall carry an immutable envelope containing at least:

- a strictly increasing frame sequence;
- its camera capture or delivery timestamp;
- the active camera-grid/calibration generation;
- the active projector-output generation and mode; and
- the logical game/reference generation against which it may be evaluated.

The same frame sequence shall never satisfy more than one required fresh-frame
confirmation. A frame captured before the current black-projector generation,
calibration generation, accepted reference, or logical position shall be
ineligible for move acceptance.

### 9.2 Bounded worker and backpressure

Camera delivery shall remain non-blocking. OpenCV, reference comparison, Board
Recognition, and obstruction processing shall not run synchronously inside the
Qt camera callback or block camera acquisition.

At most one gameplay-recognition job shall be in flight. While it runs, retain
only the newest eligible pending frame and replace any older pending frame.
After the current job completes, process that newest frame if it is still
eligible. Do not create an unbounded frame queue and do not process a backlog
of obsolete intermediate frames.

Recognition state shall have one serialized owner. Worker results returned to
the UI shall include their frame and state generations. The UI shall discard,
rather than apply, a result whose calibration, projector, reference, game, or
recognition generation is no longer current.

### 9.3 Obstruction-first priority

Every eligible fresh gameplay frame shall enter the obstruction lane before
Board Recognition, move-candidate analysis, starting-position probes, or
deferred board refreshes. An `obstructed` or `unknown` decision blocks
immediately. Missing, failed, stale, or ineligible obstruction inference shall
also leave the gate blocked; it shall never authorize downstream recognition.

While the obstruction gate is blocked, the frame pipeline shall run only
Obstruction AI and essential camera, calibration, projector, cancellation, and
status checks. It shall not run occupancy or colour inference, reference
geometry, legal-signature matching, or periodic board probes. The obstruction
lane shall use the same bounded rule: at most one inference is in flight and
only the newest eligible pending frame is retained.

The gate shall reopen only after both:

- at least four distinct eligible frames are classified `clear`; and
- a configured minimum clear duration has elapsed from the first qualifying
  clear frame.

The first migration shall benchmark clear durations of 80, 100, and 120 ms;
none is a permanent release value until reviewed hardware sequences select it.
An `obstructed` or `unknown` result, inference failure, projector or calibration
invalidation, model change, or inter-observation gap beyond the configured
maximum resets the clear sequence. The release maximum is 500 ms. This covers
the observed 212 ms mean and 308 ms maximum evaluated-frame periods of the
supported C930e setup while still rejecting a missing observation interval
longer than two normal low-light camera periods. Frames deliberately coalesced
before obstruction inference provide no clear evidence; if the resulting
interval between evaluated frames remains within the maximum gap, the sequence
need not reset solely because unused camera frames had intervening sequence
numbers.

The clear frame that opens the gate shall be handed immediately to the tracker
as the initial `settling` frame and baseline for the next similarity check. It
shall not wait for another scheduler event. That frame may provide independent
obstruction and settling evidence, but it shall not count twice within either
temporal confirmation sequence; at least one later distinct frame is required
to demonstrate tracker stability.

Obstruction clearing and tracker settling answer separate questions. The first
proves that the board view has remained unobstructed; the second proves that
the resulting board position and image have become stationary. A more accurate
Obstruction AI shall not by itself remove tracker settling.

### 9.4 Time-based state transitions

`activity`, `waiting-for-clear`, `settling`, and `candidate` remain explicit
states, but their stability requirements shall be expressed as elapsed
durations plus minimum counts of distinct fresh frames, not a number of timer
ticks. Configuration shall state both requirements. Meeting a duration with
one repeated frame is insufficient.

A clean implementation shall initially benchmark multiple duration profiles
against the existing 100 ms scheduler, including profiles intended for cameras
delivering frames every 30-50 ms. Select the profile from passive gameplay
telemetry and independently reviewed physical attempts; do not lower a
duration merely because a synthetic test runs faster.

Necessary physical waiting remains authoritative:

- motion and obstruction must clear;
- projector black must be observed in frames captured after that transition;
- a candidate must remain stable in distinct frames;
- ambiguous evidence must remain unresolved rather than time out into
  acceptance; and
- accepted-reference replacement must use the exact accepted fresh frame.

### 9.5 Asynchronous fallback inference

Exact geometry shall remain the immediate path. When the state machine requests
occupancy, colour, or obstruction fallback, that inference may run
asynchronously without stopping the acquisition of newer camera frames.

Each fallback request shall be tied to the candidate, frame, reference, and
logical-position generations that created it. Apply the result only when those
generations are still current and the candidate still requires that evidence.
Renewed motion, a changed candidate, acceptance, rejection, reset, calibration
change, projector transition, or newer authoritative fallback result shall
invalidate the old result.

Periodic starting-position probes and deferred post-accept board refreshes
shall not suspend an otherwise eligible reference-geometry observation.
They may share a bounded inference worker or wait for capacity, but their
stale results shall be discarded and they shall never overwrite a newer move
state.

### 9.6 Deadline-only timers

Timers remain appropriate only when elapsed wall time is itself part of the
contract, including:

- accepted-move marking duration;
- projector-black fallback deadlines;
- illegal-correction and promotion deadlines;
- calibration and network timeouts;
- chess-clock display updates; and
- delayed operator assistance for persistent uncertainty.

A timer callback shall validate its generation before changing state. It may
expire a deadline, request work, or report a timeout; it shall not count as a
camera observation.

### 9.7 Telemetry

Passive telemetry shall additionally record enough evidence to compare the
new scheduler with the existing baseline:

- frame sequence and frame age when processing starts;
- capture-to-processing and capture-to-decision latency;
- processing duration by geometry, obstruction, and AI stage;
- obstruction decisions, distinct clear-frame count, clear duration, reset
  reason, and hand-withdrawal-to-reopen latency;
- frames coalesced by latest-frame backpressure;
- stale worker and AI results discarded by reason;
- distinct fresh-frame counts and elapsed duration in each tracker state; and
- deadline expiries that delayed or terminated an attempt.

Scheduler telemetry remains observational and shall not delay or alter move
acceptance.

For each persisted accepted or unresolved attempt, telemetry shall retain a
bounded sequence of the most recent scheduler and obstruction observations.
Each scheduler observation records the processed frame sequence, processing
start interval, frame age at processing start, processing duration, and the
number of older frames coalesced since the preceding drain. Each Obstruction
AI observation records the decision, probability, inference duration,
evaluated-frame gap, clear-frame count, clear duration, blocking result, and
any gate-reset reason. The bounded history must include observations made
before the first eligible tracker frame so obstruction reopening at the start
of a move remains measurable.

Accepted-move telemetry shall also record acceptance-to-UI-update and
acceptance-to-projector-request durations. These timestamps measure when the
logical board widgets have been updated and when accepted-move projection is
requested; they do not claim that a physical projector has presented the
frame.

#### 9.7.1 Offline move-conclusion stability evidence

Offline play shall collect bounded, non-authoritative evidence for deciding how
many consecutive observations are useful before accepting a move. The
collector retains the six most recent consecutive Obstruction AI `clear`
camera observations. A non-clear decision discards the pending sequence. When an Offline move is accepted, or when gameplay telemetry finalizes a
candidate-bearing unresolved attempt, the collector submits a background
record containing:

- the pre-move canonical reference image;
- up to six complete canonical 12x12 observation images in chronological
  order, retaining the calibrated two-square margin around the board;
- the pre-move FEN, outcome, and accepted UCI when available;
- the accepted post-move occupied squares when available;
- the camera grid and board orientation used for canonicalization;
- each observation's AI decision, probability, gate clear count, clear
  duration, observation gap, and gate-blocking result; and
- the selected Obstruction AI model digest.

Candidate changes, obstruction resets after a candidate, game resets,
observation changes, and application shutdown therefore retain the same
bounded visual evidence as accepted attempts. An unresolved record is
observational and has no accepted move against which to score agreement.

Records are stored outside the checkout under the application data directory,
are bounded to the latest 100 accepted Offline moves, and are never used by
live recognition. Capture, conversion, queue, or write failures shall be
reported through runtime diagnostics without delaying or rejecting a move.
Shutdown shall drain or cancel the owned writer.

The evidence analyzer shall replay every retained observation independently
against the same pre-move reference and legal position, using one settled and
one candidate observation for the shadow conclusion only. Accepted records use
the final occupied squares so capture, en-passant, and occupancy-assisted
footprint decisions receive the evidence available after the physical move.
Its report shall show the conclusion at observation 1 through 6, agreement
with the accepted UCI when one exists, candidate changes in unresolved
records, and the earliest observation after which an accepted conclusion
remains stable. Shadow results never alter the authoritative four-clear-frame,
two-settled-observation, or two-candidate-observation requirements.
Run the analyzer from the repository root with
`.venv\Scripts\python.exe -m scripts.analyze_move_conclusion_evidence`.

### 9.8 Acceptance criteria

1. A camera frame callback never performs gameplay recognition synchronously.
2. At most one recognition job and one newest pending frame exist. Recognition
   starts use a precise timer. Normal downstream recognition is limited to
   approximately 15 Hz. While Obstruction AI is authoritatively blocking and
   gameplay is otherwise ready, or while the Offline reference tracker is
   confirming `settling` or `candidate`, starts are limited to approximately
   30 Hz. When a job itself takes at least its active minimum interval, the
   newest pending frame starts without any additional delay.
3. Repeated delivery or reuse of one frame cannot satisfy two fresh-frame
   confirmations.
4. State transitions use elapsed duration and distinct-frame evidence rather
   than timer-tick counts.
5. Projector, calibration, reference, and logical-position generations reject
   stale frames and worker results.
6. Obstructed, unknown, failed, stale, and ineligible obstruction results
   prevent all downstream recognition work.
7. While blocked, only obstruction inference and essential safety/control work
   run; the qualifying gate-opening frame enters tracker settling immediately.
8. Reopening requires the configured elapsed clear duration and at least four
   distinct eligible clear frames.
9. Periodic occupancy work does not block an eligible exact-geometry move.
10. Stale asynchronous AI output cannot change the active candidate or accepted
   position.
11. Existing ambiguity, obstruction, legality, correction, and reference
   integrity tests continue to pass.
12. Hardware profiling demonstrates lower median or tail recognition latency
   without a worse independently reviewed miss or wrong-acceptance rate.
13. Application shutdown cancels or drains owned workers without applying
    delayed results.
14. Offline move-conclusion evidence can compare observations 1 through 6
    without changing live gate, tracker, UI, or projector behavior.
15. After an Offline move is accepted and the physical board UI is updated,
    the projector request is issued before synchronous persistence and
    secondary notification work. Projection never precedes authoritative
    acceptance or the physical board UI update.

### 9.9 Implementation status

Partially implemented. Every decoded camera frame now receives a monotonically
increasing sequence and offers recognition work to a bounded dispatcher. The
dispatcher retains only the newest pending sequence, schedules at most one
drain at a time, and uses a dedicated Qt precise timer. Normal downstream
recognition uses a 67 ms minimum start interval, approximately 15 Hz. While
Obstruction AI is blocking, gameplay is otherwise ready, and no downstream
recognition can run, the interval is 34 ms, approximately 30 Hz. Offline
recognition retains that interval while the reference tracker reports
`settling` or `candidate`, then restores 67 ms after acceptance or any other
state. All four clear-frame, two-settled-observation, and
two-candidate-observation requirements remain unchanged. A drain taking at
least its active interval starts the newest pending frame immediately on
completion; a faster drain waits only for the remainder. Accepted Offline
moves update the physical board UI and request projector output before
synchronous position, reference, and game-state persistence. Gameplay
recognition is no longer connected to the occupancy timer;
the timer remains for unrelated layout refresh. Automatic starting-position
probes use monotonic elapsed time on a five-second cadence rather than running
full-board occupancy every second.

The live-gameplay database persists bounded scheduler and Obstruction AI
observations with each attempt, including pre-eligibility observations held
while the gate is closed. Accepted rows also persist the measured UI-update
and projector-request offsets. Existing databases migrate by adding nullable
or JSON-defaulted columns without rewriting prior rows. Telemetry failures
remain non-fatal and cannot change recognition or acceptance.

The alignment monitor uses its responsive 200 ms cadence during startup,
automatic recovery, and active projected-square verification. With verified
geometry and black projector output, full-board localization runs on a
30-second idle cadence so it cannot continuously contend with move recognition.

The selected Obstruction AI now blocks immediately on a non-clear result and
reopens only after at least four evaluated clear frames spanning 100 ms, with
a 500 ms maximum evaluated-frame gap. Comparison replay uses recorded frame
timestamps for the same temporal decision. A transient block after candidate
1/2 suspends motion and settling evidence without erasing that provisional
move; only a later distinct clear frame that independently derives the same
move supplies candidate 2/2. This prevents intermittent obstruction results
from indefinitely restarting a valid move while preserving the consecutive
confirmation requirement.

Hardware validation on 2026-12-16 produced fresh-frame-game medians of 0.438
and 0.422 seconds. The second game accepted all 18 recorded moves within one
second of active recognition. Repeating the same physical sequence that had
previously stalled a legal `Nc6-e5` at candidate 1/2 accepted `Ne5` after
obstruction suspension was changed to preserve the provisional candidate.
Focused tests separately verify that a different move after suspension cannot
inherit candidate 2/2.

Recognition still executes in the Qt owning thread. The owned recognition
worker, asynchronous fallback AI, generation-based stale-result rejection, and
hardware selection among the 80/100/120 ms obstruction profiles remain to be
implemented before Stage 6 is complete.
