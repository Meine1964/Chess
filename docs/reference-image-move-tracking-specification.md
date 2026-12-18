# Reference-Image Chess Move Tracking Specification

**Version:** 0.3
**Status:** Implemented for ordinary moves, captures, castling, en passant, and promotion signatures
**Platform:** Python on Windows  

**Related specifications:**

- [Projector/camera chessboard system](./projector-camera-chessboard-specification.md)
- [Chess-square occupancy and UI marking](./chess-square-occupancy-ui-specification.md)
- [Chess-piece UI rendering and move synchronization](./chess-piece-ui-tracking-specification.md)
- [Lichess physical-board integration roadmap](./lichess-integration-roadmap.md)

## 1. Purpose

This specification defines an event-driven method for tracking physical chess
piece relocations by comparing each settled camera image with the image stored
after the last accepted position.

After initialization, move tracking shall answer:

1. Has activity occurred above the board?
2. Has the hand or other obstruction left the board?
3. Which squares changed relative to the last accepted position?
4. Do the changed squares match one permitted physical signature, including
   multi-square and staged special-move evidence?

The system shall not continuously derive a complete logical position from
independent absolute classifications of all 64 squares.

## 2. Design Principle

The last accepted position is authoritative.

After the standard starting position has been confirmed, the application shall
store:

- The logical piece position.
- The accepted logical occupied-square set.
- A canonical rectified reference image of the board.
- Per-square reference descriptors derived from that image.
- The camera-grid generation and orientation used to create the reference.

The logical position and reference shall change only after an unambiguous
permitted physical signature is accepted, a verified starting-position reset
completes, or explicit reconciliation adopts an authoritative position.

Rejected, obstructed, unstable, or ambiguous observations shall never replace
the reference.

## 3. Scope

### 3.1 Included

The first implementation shall support:

- Initialization from the complete standard starting position.
- Detection of activity above the board.
- Detection that the board is clear and visually settled.
- Comparison with the last accepted reference.
- One known piece moving from one source square to one empty destination.
- Deliberately non-legal chess relocations.
- Persistent UI source/destination highlighting.
- Optional two-second physical source/destination projection.
- Conservative rejection without loss of the accepted position.

### 3.2 Excluded from the first implementation

- Captures.
- Castling.
- En passant.
- Promotion identity.
- Simultaneous movement of multiple pieces.
- Arbitrary-position piece recognition.
- Recovery of piece identity from occupancy alone.
- Chess-rule or turn-order enforcement.

Chess legality shall not be used to accept or reject a physical relocation.

## 4. Coordinate Systems

### 4.1 Camera frame

The raw USB-camera image may contain perspective, board movement, surrounding
objects, and illumination changes.

### 4.2 Camera grid

The current camera-space `9x9` grid defines the 64 physical board squares.
Board localization and alignment monitoring own this grid.

### 4.3 Canonical board image

Every image used for comparison shall be rectified through the current camera
grid into a fixed-size top-down board image.

The initial implementation shall use an `800x800` canonical image, producing
`100x100` pixels per square.

### 4.4 Logical UI coordinates

Physical squares shall be transformed through the persisted complete
quarter-turn orientation before they are associated with logical source and
destination squares.

The logical position shall remain independent of camera and projector
coordinates.

## 5. Initialization

Initialization shall require:

- A valid camera-space board grid.
- A stable, unobstructed camera image.
- Complete binary occupancy with exactly the standard 32 starting squares.
- White-side orientation established from physical piece colors.

After confirmation, the application shall:

1. Create the standard logical position.
2. Rectify the accepted camera image.
3. Store it as the reference image.
4. Compute and store per-square reference descriptors.
5. Enter the `watching` state.

Absolute 64-square occupancy classification may be used for initialization.
It shall not remain the primary move-tracking mechanism afterward.

## 6. Reference Image

### 6.1 Contents

The stored reference shall contain:

- Canonical color image.
- Canonical luminance image.
- Per-square normalized color histograms.
- Per-square edge or texture descriptors.
- Logical position.
- Logical occupied-square set.
- Camera-grid generation.
- Orientation generation.
- Acceptance timestamp or frame sequence.

### 6.2 Persistence

The logical position shall persist across process restarts.

The canonical reference may also persist when it can be associated safely with
the same:

- Camera identity.
- Camera resolution.
- Board calibration.
- Orientation.

If the persisted image reference cannot be trusted after restart, the logical
position shall remain visible, but automatic move acceptance shall remain
paused until a new reference is established from a camera observation matching
the logical occupied-square set.

### 6.3 Replacement

The reference shall be replaced only:

- After initialization.
- After an accepted move.
- After an explicit user reset.
- After an explicit reference-recapture operation that verifies the physical
  occupancy matches the logical position.
- After the user starts an Offline game from the accepted current position.

Current-position Offline startup shall not compare the live image with the
previous reference. It shall black the projector, discard at least one second
of exposure transition, require a stable quiet observation, and install and
persist that observation as the new reference before entering `watching`.

A saved Offline game restored at process startup shall follow the same
recapture sequence even when the saved legal position and accepted piece map
already match. The accepted piece map remains authoritative, and incomplete
binary occupancy shall not block recapture. Until a stable quiet frame has
replaced the reference, the persisted appearance reference shall not be used
for move tracking.

When a confidently detected king relocation exactly matches the king leg of
an available castling signature, the tracker shall enter `pending-castling`
even if appearance classification cannot confidently prove that the rook
squares are unchanged. The authoritative legal signature supplies the rook
source and destination. The castling move remains unaccepted until the full
four-square signature is observed.

When complete castling does not meet the exact four-square geometry fast path
but the same settled frame has a stable authoritative Board Recognition
occupancy result, verification shall use that result for the four signature
squares: the king and rook sources must be empty, and their destinations must
be occupied. This exact final-state occupancy takes precedence over an
uncertain legacy piece-colour classification, but it does not relax the legal
signature, obstruction, uniqueness, or consecutive-candidate requirements.
Missing or contradictory stable occupancy shall not accept this weaker
fallback; it does not affect a complete exact geometry match.

If the logical position still contains a king and rook on their castling
source squares but no legal castling signature exists for that side, an exact
four-square castling relocation shall be rejected as the illegal king move.
The tracker shall require both sources to become empty, both normal castling
destinations to become occupied, all four visual-change scores to meet the
normal relaxed castling threshold, and no unexplained strong residual. It
shall then mark the king source and destination for red correction. This rule
shall not classify an available legal castling signature as illegal, and
incomplete or ambiguous multi-square changes shall remain unaccepted.
In single-move legal tracking, this four-square pattern takes precedence over
ordinary move matching (including destination inference). When a pattern for
unavailable castling is present, wait for stable occupancy before resolving it:
reject the king relocation if occupancy confirms both pieces moved; otherwise
permit an ordinary king move to the rook's castling destination only if
occupancy shows the rook still on its source and the king's castling
destination empty. This keeps a completed illegal castle from being recorded
as a legal adjacent king move, while allowing a genuine adjacent king move
despite noisy scores on the other squares. Rejection must not advance the
game or replace the accepted reference.

## 7. Runtime State Machine

### 7.0 Event delivery and transition clock

The state machine shall be offered visual evidence by distinct fresh camera
frames, not by a fixed-period polling tick. Each frame shall carry a sequence,
capture/delivery timestamp, and the current calibration, projector, reference,
and logical-position generations. A control event may pause, reset, or
invalidate state, but shall not count as a camera observation.

Recognition processing shall use a bounded latest-frame worker: at most one
frame is processed and at most one newer pending frame is retained. Superseded
pending frames are coalesced. Results whose generations are stale when they
return shall be discarded explicitly.

State stability shall combine elapsed time with a minimum number of distinct
fresh frames. The same frame shall never count twice within one temporal
confirmation sequence, and elapsed time alone shall never prove visual
stability. One frame may supply independent obstruction and tracker evidence
when the obstruction gate hands its qualifying clear frame directly into
`settling`, but a later distinct frame is still required to establish tracker
similarity. Timers are reserved for genuine deadlines and generation-guarded
fallbacks; a timer callback does not advance visual confirmation.

The detailed scheduling, asynchronous fallback, telemetry, and migration
requirements are authoritative in Stage 6 of the
[Move Detection Performance Specification](./move-detection-performance-specification.md).

The tracker shall expose the following states.

### 7.1 `uninitialized`

No accepted logical position or reference exists.

### 7.2 `watching`

The board matches the reference closely enough that no activity is underway.

The application performs only the lightweight activity check.

### 7.3 `activity`

A significant image difference indicates a hand, arm, piece, shadow, or other
object is moving above the board.

No move inference or occupancy update is allowed in this state.

### 7.4 `waiting-for-clear`

Motion has reduced, but a large connected foreground region or widespread
change still suggests that the board is obstructed.

Every eligible fresh frame shall be evaluated by the selected obstruction gate
before move inference. `obstructed`, `unknown`, failed, stale, or ineligible
results keep the gate blocked. While blocked, do not run reference geometry,
Board Recognition, legal-signature matching, or periodic board probes.

AI obstruction clearing requires at least four distinct eligible `clear`
frames spanning the configured minimum clear duration. Initially benchmark
80, 100, and 120 ms against reviewed hardware sequences. Any non-clear result,
inference failure, invalidating projector/calibration/model transition, or
excessive inter-observation gap resets the clear sequence. Coalesced camera
frames provide no evidence but do not reset an otherwise contiguous evaluated
sequence solely because their sequence numbers were skipped.

A transient obstruction result after the first candidate observation shall
pause motion and settling evidence but shall not erase that provisional move.
After the obstruction gate reopens, the tracker must independently derive the
same move from a later distinct clear frame before acceptance. A different
move replaces the provisional candidate, a board matching the accepted
reference clears it, and calibration, model, game-position, or explicit
tracking resets still discard it. Obstruction suspension alone shall never
count as the second candidate observation.

After candidate 2/2 has staged an accepted image for an in-flight Lichess
submission, obstruction suspension shall also preserve that staged image until
the authoritative submission outcome commits or rejects it. Camera inference
remains paused during submission. A transient obstruction result during the
network round trip shall not make an accepted server move fail its local
two-phase commit.

### 7.5 `settling`

The board appears clear. The tracker waits for the configured settling
duration and minimum number of mutually similar distinct fresh frames to
ensure the candidate position is stationary.

The frame that satisfies the obstruction-clear gate shall enter this state
immediately as its initial comparison baseline. Obstruction clearance does not
prove that a piece, shadow, exposure, or resulting board image is stationary,
so tracker settling remains mandatory even for a perfectly classified clear
frame.

### 7.6 `candidate`

A settled image differs from the reference on the squares required by one
ordinary relocation or supplied legal physical signature. Targeted source,
destination, captured-piece, rook, or en-passant-square tests are running as
required by that signature.

### 7.7 `accepted`

One unambiguous relocation or completed legal physical signature has been
accepted atomically. The UI and reference are updated before returning to
`watching`.

### 7.8 `ambiguous`

The settled image cannot be represented safely as one supported relocation or
permitted legal physical signature. The accepted position and reference remain
unchanged. The tracker continues comparing future clear frames with the same
reference.

## 8. Lightweight Activity Detection

Activity detection shall run continuously on a low-resolution canonical board
image.

The detector shall compare the current image with:

- The immediately preceding camera image, to measure motion.
- The accepted reference image, to measure persistent board change.

Useful signals include:

- Mean absolute luminance difference.
- Fraction of pixels exceeding a difference threshold.
- Size of the largest connected changed region.
- Number of board squares intersected by that region.
- Optical or translational board movement reported by alignment monitoring.

A hand or arm normally creates a large connected changed region spanning
multiple squares. A completed one-piece move normally leaves localized
persistent changes concentrated in two squares.

Before connected-component analysis, thin board-edge residuals caused by a
small camera-grid remap shall be removed. Those residuals shall not be joined
into a false board-sized obstruction. The shape filter shall retain broad,
filled regions produced by a hand, arm, or other real obstruction.

A component shall count as covering a square only when a meaningful fraction
of that square's pixels belongs to the component. Its rectangular bounding box
shall not determine the covered-square count, because a wide piece silhouette
may slightly cross a neighboring square boundary without occupying that square.

A sufficiently large filled region spanning two adjacent squares shall also
remain obstructed. Before accepting a candidate, source and destination change
footprints shall be compatible with a released physical piece. A hand-sized
single-square footprint or a destination footprint grossly larger than the
vacated source shall remain `waiting-for-clear`. These checks shall not add a
fixed post-motion delay.

When a uniquely matched ordinary legal signature passes the general
obstruction checks but fails only because its destination footprint is more
than three times its source footprint, `waiting-for-clear` shall request one
stable Board Recognition fallback cycle. That stable result may waive only the
upper destination-to-source footprint ratio when it confirms the source empty
and destination occupied. The 70% hand-sized per-square bound, unexpected
occupied squares, general obstruction checks, ambiguity checks, special moves,
compound moves, and illegal relocations remain unchanged.

Obstruction classification shall not reject a settled frame solely because the
connected source and destination silhouettes are large. Candidate squares
shall first be localized, then excluded from the general obstruction mask.
Obstruction evidence elsewhere on the board shall continue to block the move.
The released-piece footprint bound shall accommodate the largest normal chess
piece while remaining below the tested hand-sized footprint. The implemented
profile permits up to 70% changed-pixel coverage within either candidate square;
the hand-sized regression exceeds that bound.

Skin-color detection shall not be required.

## 9. Board-Clear Detection

The tracker shall evaluate move evidence only after the board is clear.

The board may be declared clear when:

- Frame-to-frame motion is below threshold.
- No large connected changed region spans multiple squares.
- No board boundary is obscured.
- The projector output is black or unavailable.
- Camera-grid alignment is valid.
- Two or three consecutive clear frames are mutually similar.

The clear decision shall be evidence-based, not a fixed one-second delay.

The target clear-detection latency is `100-300 ms` after the hand leaves the
board under stable camera conditions.

## 10. Photometric Normalization

Before comparison, the candidate and reference shall be normalized to reduce
false differences caused by camera exposure and illumination.

Normalization may include:

- Small global translation registration against the accepted reference.
- A robust luminance offset estimated from aligned per-pixel differences.
- Per-channel normalization in LAB color space.
- Mild blur before low-resolution activity comparison.
- Exclusion of clipped highlights and deep shadows from gain estimation.

Normalization shall preserve localized piece appearance changes.

The application shall reject a frame rather than normalize it when the global
illumination change is too large or spatially non-uniform.

## 11. Per-Square Difference Measurement

For every square, the tracker shall calculate a change score between the
reference and settled candidate.

The score should combine:

- Interior absolute color difference.
- Normalized color-histogram distance.
- Edge-map difference.
- Texture difference.
- Change in a lower/base region near the board plane.

Square-boundary margins shall reduce contamination from adjacent squares.

The lower/base region shall receive additional weight because tall piece
silhouettes may extend into neighboring squares while the physical piece base
remains on only one square.

## 12. Candidate-Square Selection

The 64 square-change scores shall be ranked.

A candidate one-piece relocation requires:

- Exactly two dominant changed squares, or two squares whose combined evidence
  is clearly separated from all remaining squares.
- One dominant square corresponding to a known logical source piece.
- One dominant square corresponding to a logically empty destination.
- All remaining square changes below the ambiguity threshold.

No chess movement rule shall constrain the source/destination pair.

The unrestricted two-square rule applies to Board setup / diagnostic movement.
When Offline legal play or Lichess synchronization supplies permitted physical
signatures, candidate selection shall instead match one exact signature.
Supported signatures may include an occupied capture destination, four
castling squares, a separate en passant captured-pawn square, or promotion
source/destination evidence. Recognized captured-piece-first, king-first, and
captured-pawn-first evidence shall remain pending against the original
reference until the signature completes.

The Board Recognition colour head is the sole authority for White/Black
classification during gameplay and reconciliation. The deterministic
reference-feature colour classifier shall not participate in runtime decisions.
The occupancy and colour probabilities come from one shared whole-board
inference. Stable occupancy supplies `empty` labels and limits consumption of
colour output to squares it labels occupied. A colour-dependent move without
stable occupancy shall request the existing one-cycle whole-board fallback
before it can be accepted or rejected.

An exact unique ordinary legal signature containing only its source and
destination may be selected from geometric change evidence before piece-color
classification when both squares meet the normal evidence requirements and no
unexpected strong residual remains. The tracker shall defer full-board
piece-color classification unless this geometry-only pass cannot uniquely
accept the move.

The same geometric fast path may select a capture, promotion, or
capture-promotion when all matching legal signatures describe one physical
source/destination relocation. Promotion-piece alternatives at the same two
squares count as one physical relocation. The destination shall be occupied in
the accepted position for a capture, both changed squares shall meet the normal
geometric evidence threshold, no unexpected strong residual may remain, and
the ordinary consecutive-candidate and released-piece-footprint checks still
apply. A capture destination may have a larger changed-footprint ratio than an
ordinary empty destination because replacing one piece with another can change
most of that square.

For an exact unique two-square capture or promotion, stable occupancy and
destination colour are diagnostic rather than authoritative. When stable
occupancy is available, record whether it still labels the source occupied.
The tracker may read the shared model's raw destination-colour probability
even when occupancy temporarily labels that changed destination empty.
Unavailable or contradictory occupancy and missing, uncertain, or
opposite-colour output shall not veto otherwise exact repeated geometry.
Released-piece-footprint, obstruction, and consecutive-candidate checks remain
mandatory and provide the physical vacancy/placement guard. This exception
applies only to the geometrically proven relocation. It does not permit partial
captures, competing relocations, unexpected residuals, or colour-based
inference on any other occupancy-empty square. Decision details shall retain
the observed source occupancy, destination colour, and whether either
diagnostic disagreed with the expected result.

Castling, en passant, compound moves, competing physical relocations,
captured-piece-first partial captures, weak-evidence inference, ambiguity, and
illegal-move analysis retain their existing colour-dependent verification,
using the Board Recognition colour head after stable occupancy is available.

A complete exact castling signature may use a four-square geometry fast path
before occupancy or colour classification. Require exactly one legal castling
signature, normal geometric evidence on the king source/destination and rook
source/destination, no unexpected strong residual, no large obstruction
outside those squares, and normal consecutive candidate confirmation. Publish
its UCI and all four scores immediately. Because complete four-square geometry
already proves both relocations, do not apply ordinary two-square piece-shape
ratios or require stable occupancy. If the geometry is weak, retain the
existing colour/occupancy fallback, including an exact four-square occupancy
override for shape-ratio failure. King-first or rook-incomplete evidence
remains pending and cannot use either complete-castling override.

For an ordinary permitted relocation, the destination may use the same reduced
evidence floor as the vacated source only when piece-color classification
independently confirms that the source is empty and the destination contains
the moving piece's color. An uncertain or wrong-color destination shall retain
the normal evidence floor. This exception supports low-contrast quiet moves
without globally lowering movement or ambiguity thresholds.

In Offline legal play only, a free player move may additionally be inferred
from its destination when the source evidence alone is too weak, for example a
white pawn leaving a light square. This destination inference applies only
when no regular signature, pending capture, castling, or en passant evidence
explains the settled board, no large obstruction is present, and all of the
following hold:

- The permitted signature is an ordinary, non-capturing, non-promoting move,
  and it is the only permitted signature of any kind ending on its
  destination.
- The destination change meets the normal evidence floor and piece-color
  classification confirms the moving piece's color on the destination.
- The source change reaches at least 40% of the normal floor (half the regular
  reduced source floor of 70%), is stronger than every square outside the
  signature, and the source is not classified as still holding a piece of
  either color.
- No other square exceeds the normal unexpected-change limit.

The destination-inferred move still requires consecutive identical
observations and the remaining obstruction checks. Its released-piece
footprint check drops only the requirements that depend on a visible source:
the vacated source may leave no strongly changed pixels, and the upper
destination-to-source ratio bound does not apply, because a weak source is the
reason for the inference. The destination must still show a changed footprint,
neither square may exceed the hand-sized coverage bound, and the destination
footprint must not be grossly smaller than the source footprint. The accepted
update records `verification: destination-inferred` with the source and
destination scores.
Lichess play, required opponent signatures, compound replies, and Board setup
/ diagnostic movement never use destination inference.

If more squares remain materially changed than the active signature permits
after normalization and boundary suppression, the observation shall normally
be ambiguous. A
high-scoring square adjacent to the provisional source may be treated as a
silhouette residual only when it is logically occupied by the opposite color
and its current lower/base color signature still matches the accepted
reference. This targeted check confirms that the competing piece remains in
place; logical color alone shall not suppress the ambiguity.

### 12.1 Implementation status

Implemented. Gameplay colour-dependent verification consumes the whole-board
colour head only after stable occupancy evidence is available. Exact ordinary
geometry remains colour-free. Exact captures and promotions use the stable
unique-relocation path without waiting for Board Recognition. When available,
source occupancy and raw destination colour are retained as diagnostic
evidence but cannot veto the exact geometry. Capture destination footprints
may exceed the ordinary destination/source ratio. The deterministic
reference-feature classifier has been removed. Focused coverage includes
occupancy-free ordinary captures, capture promotions, captured-piece-first
pending captures, occupancy-missed destinations, and the legal `Bc8xh3`
capture with an opposite-colour destination prediction. Complete castling uses
geometry-only verification when all four squares match exactly, publishes its
UCI and four-square scores immediately, and skips AI and piece-shape ratios.
Exact stable four-square occupancy remains the weaker-evidence fallback, while
incomplete castling remains pending.

## 13. Targeted Vacancy Tests

Absolute vacancy classification shall be performed only on squares involved
in the candidate relocation or active legal signature.

### 13.1 Source test

The source test shall confirm that:

- A known logical piece occupied the source in the reference position.
- The candidate source's base-region evidence decreased substantially.
- The candidate source now resembles an empty square of matching parity.
- Residual upper-body silhouettes from adjacent pieces do not count as a
  remaining source piece.

### 13.2 Destination test

The destination test shall confirm that:

- The logical destination was empty, unless the active signature is a capture.
- Piece-base evidence increased substantially.
- The candidate destination no longer resembles its reference empty square.

### 13.3 Confirmation

Both tests shall pass for the configured candidate-stability duration and
minimum number of mutually similar distinct fresh frames before the move is
accepted. The initial migration profile shall require at least two distinct
frames.

## 14. Move Acceptance

An accepted move shall be applied atomically:

1. Apply the complete accepted relocation or legal move signature to the
   authoritative physical position.
2. Preserve the selected promotion identity and every capture, rook, or en
   passant side effect represented by that signature.
3. Update the UI piece map.
4. Highlight source and destination on the UI until the next accepted move.
5. Store the settled candidate as the new reference.
6. Persist the logical position and reference metadata.
7. Return to `watching`.

Offline legal play shall project the accepted source and destination in
saturated green for exactly 0.5 seconds after the move and its new reference
have been committed. The green marking is painted over the configured board
illumination and remains authoritative when illumination is 100%. The marking
may include the optional next-turn dot. Ordinary move verification shall
remain paused while the marking is visible. After 0.5 seconds, the
projector shall return to black and verification shall remain paused until
camera frames confirm that projector black has settled: frames from the first
400 ms are discarded, then three consecutive stable black-projector
observations end the pause early. A one-second timer from the start of the
blackout remains the mandatory fallback. Verification then resumes against
the committed reference.

This brief lifecycle shall use generation-guarded timers so stale callbacks
cannot clear a newer marking. It shall not use hand detection, automatic
reprojection, or a configurable duration. Diagnostic
movement may retain temporary accepted-square projection, and illegal
correction may retain its red projection. Every gameplay projection state shall
preserve the current side-to-move dot without blinking; calibration output may
suppress it.

Illegal-relocation correction shall project both the authoritative source and
observed destination in red until a board-and-halo activity detector confirms
that the restoring hand has entered and subsequently left. Camera comparison
shall resume only after the red output is removed and projector light has
settled. If the rejected physical position remains, the same two-square red
correction shall be restored; a correction shall never degrade to showing only
one of the two relocation squares. When an empty source and same-color
destination are both confidently classified, the complete illegal relocation
shall take precedence over an illegal-removal hypothesis for that source.
Correction hand detection shall exclude the two illuminated square polygons
from image differencing so steady red output cannot trigger its own blackout;
the surrounding board and one-square halo remain active for hand detection.
This correction-specific detector shall require a hand-sized connected change
of at least half the median square area, preventing small calibration-edge
spill or local exposure variation around the red polygons from being treated
as a restoring hand. Before genuine manipulation begins, it shall compare
against a rolling previous-frame baseline rather than one fixed projected
frame, so gradual exposure drift cannot accumulate into false activity. One
hand-sized temporal change is sufficient to begin manipulation tracking;
afterward, consecutive quiet observations determine when the hand has left.
For illegal-correction tracking, the connected change must also extend from
the board into the one-square exterior halo. A restoring hand or arm enters
through this halo, while projector light confined to the calibrated 8x8 board
cannot satisfy the condition.

Resetting any guidance or correction activity detector shall return it to a
fully inactive lifecycle state: baseline, arming progress, activity
confirmation, active-manipulation state, and quiet progress shall all be
cleared. A detector reused after blackout shall never inherit a completed
manipulation from the preceding projection.

Runtime diagnostics shall record each illegal-correction lifecycle transition
once: projection or reprojection, confirmed hand entry, blackout after hand
departure, readiness for black-frame verification, and restoration of the
accepted reference. Each event shall include the correction generation and
relevant logical or physical squares, and the current diagnostic state shall
expose projection-active, blackout-pending, and detector-active flags.

When settled black-frame verification confirms that an illegal relocation has
been physically restored, replace the visual move reference with that verified
restored frame and persist it without changing the accepted legal position,
turn, or clock. This refresh is part of restoration: it prevents harmless
piece-placement or shadow differences from remaining as a permanent changed
square after the correction. It shall not run when restoration verification
fails, while the correction projection or blackout is active, or for an
unverified physical position.

When legal signatures are supplied and no signature matches, an otherwise
unambiguous settled source-to-empty-destination relocation shall be reported
as an illegal relocation rather than accepted or left ambiguous. This outcome
shall not advance the reference or authoritative position. Offline legal mode
shall use it to mark and project the observed source and destination in red,
including when a player moves the wrong side's piece. Illegal-relocation
inference shall use piece-color classification to require that the source now
looks empty and the destination now looks like the source piece's color;
small change-score residuals on still-occupied squares shall not compete as
possible sources.

In legal play, compare stable occupancy with the last accepted position
when at least two squares are vacated or at least two previously empty
squares become occupied. If the directional changes cannot be the result
or an in-progress subset of a permitted legal signature, require reference
image evidence on each changed square and reject an obstructed view.
Report a verified illegal board change with every vacated and newly occupied
square, without guessing individual relocations. This includes attempts
to castle with a king that is no longer on its starting square. Do not mark
an inconclusive change or alter board-setup mode. Keep the existing legal
capture, castling, en passant, promotion and verified Lichess compound paths.
Regression coverage includes a castling-like attempt from d8, an incomplete
castling observation, and a legal capture whose destination was missed by
occupancy classification.

No intermediate repaint shall show the piece missing from both squares or
present on both squares.

## 15. Ambiguity and Failure Behavior

The tracker shall reject, without changing the reference or logical position:

- A hand or object still above the board.
- Global or non-uniform illumination changes.
- Camera-grid alignment uncertainty.
- More materially changed squares than the candidate signature permits.
- No dominant source.
- No dominant destination.
- Source without a known logical piece.
- Destination occupancy that is inconsistent with the candidate signature.
- Weak or contradictory base-region vacancy evidence.
- Candidate frames that do not agree.

The normal user-facing status line shall present stable, actionable guidance
rather than every internal tracker transition. `activity`, `settling`, and
`candidate` are short-lived processing phases and shall not overwrite the last
useful instruction. The visible line shall change for durable or actionable
states such as:

- Move a hand or object away from the board.
- Restore an unclear board change.
- Complete a pending capture.
- Correct an illegal move or removal.
- Confirm an accepted move.
- Confirm that the board matches the accepted reference.

Tracker state, dominant changed squares and scores, source/destination evidence,
and rejection details shall remain available to diagnostics rather than
flashing through the normal UI.

It shall not display raw absolute occupancy dots as authoritative move state
after initialization. Diagnostic overlays may show difference scores.

## 16. Board Movement and Remapping

Board alignment shall remain independent of move inference.

When alignment monitoring updates the camera grid:

1. Treat the updated grid as pending while a physical move may still be under
   evaluation. Alignment monitoring shall not reset a candidate, supported
   multi-stage move, accepted move awaiting submission, or illegal-move
   correction before that outcome is handled.
2. Commit the pending grid after the current move evaluation reaches a safe
   boundary. When no move evaluation is active, a bounded delay may commit the
   grid so genuine whole-board movement continues to be followed.
3. Pause activity and move evaluation once for the committed grid.
4. Rectify the current frame with the new grid.
5. Register any small residual canonical translation against the accepted
   reference.
6. Suppress thin grid-edge residuals before obstruction analysis.
7. Resume `watching` with the existing accepted canonical reference.

A camera-grid change shall never clear or replace the logical piece position.

Geometry changes themselves shall not be treated as piece movement.

Repeated near-threshold grid fits shall not starve physical move recognition.
When alignment and move observations overlap, the localized chess-move
evaluation has priority over committing the pending global remap.

If a settled one-piece relocation has dominant source/destination evidence and
a valid released-piece footprint, broad residuals confined to the outer board
files or ranks may be classified as camera-grid remap residuals rather than a
hand only when they touch the canonical image boundary and do not overlap the
candidate squares. This exception exists so an illegal relocation can still
reach correction guidance after remapping. Interior obstruction components,
or any boundary component overlapping the candidate, shall continue to block
acceptance. The exception shall never commit an illegal move; it only permits
the existing legality rejection and red correction workflow on both source and
destination to run.

## 17. Calibration Requirement

The tracker shall operate only with a saved or fresh calibration that matches
both the active camera and the selected projector display, including their
identities and resolutions. A saved calibration shall be used for occupancy
and move detection only after the alignment monitor has checked, and when
necessary remapped, the saved camera grid against the live board.

Camera-only operation without a calibrated projector is not supported. When
the calibrated projector is unavailable or no saved calibration matches both
devices, occupancy and move tracking shall pause, the condition shall be
reported non-modally, and calibration shall start only on explicit user
action. The application shall not open an unrelated display as a substitute
projector.

## 18. Diagnostics

For every activity episode, diagnostics shall be able to record:

- Reference image.
- First motion frame.
- Last obstructed frame.
- Settled candidate image.
- Normalized difference image.
- Connected-component mask.
- Per-square change scores.
- Source and destination base-region crops.
- Camera grid and orientation.
- State transitions and timestamps.
- Acceptance or rejection reason.

Diagnostics shall make it possible to reproduce a missed or incorrect move
without relying on screenshots of the UI.

Routine `watching`, `settling`, `activity`, and first-candidate observations
shall not synchronously encode images or write runtime files. Significant
tracker decisions may capture immutable diagnostic snapshots on the UI
thread, but JSON serialization, PNG encoding, event truncation, and disk
writes shall run on one bounded background writer. The move decision shall
continue immediately after a diagnostic record is queued. Repeated ambiguous
or pending observations shall be coalesced until the tracker changes state.
Queue overflow and writer failures shall be surfaced explicitly rather than
silently discarding significant diagnostics.

## 19. Performance Requirements

On the current 1920x1080 C930e camera:

- Lightweight activity detection should run at camera rate or at least 10 Hz.
- Board-clear detection target: `100-300 ms` after the hand leaves.
- Settled candidate comparison target: under `100 ms`.
- Typical accepted-move latency target: under `700 ms` after the hand leaves.
- UI and projector updates shall not block camera capture.
- Runtime diagnostic compression and file output shall not block move
  acceptance.
- Camera callbacks shall submit immutable frame envelopes without running
  gameplay recognition synchronously.
- Recognition shall keep at most one in-flight frame and one newest pending
  frame; stale backlogs shall never be processed.
- Timing requirements shall use capture timestamps and distinct fresh frames,
  not scheduler-tick counts.

Performance optimization shall not weaken reference integrity or ambiguity
rejection.

Per-square appearance features derived from the accepted reference shall be
computed once and cached with the logical position used to label reference
samples. Candidate observations shall reuse that immutable model. The cache
shall be invalidated whenever the reference is cleared, replaced, remapped,
or advanced after an accepted move, and whenever the supplied logical
position differs. Cached classification shall produce the same labels,
distances, and margins as classification from a freshly built model.

Before complete legal-signature residual analysis, the tracker shall apply a
conservative change-score prefilter. A signature may be excluded from that
expensive path only when its source or destination lacks even the lowest
change evidence that the complete matcher could accept. Partial capture,
castling, en-passant, promotion, removal, and illegal-relocation analysis
shall continue to receive the full authoritative signature set. Prefiltering
shall therefore change processing cost, never the accepted or rejected
result.

## 20. Tests

### 20.1 Initialization

- Standard starting position creates a reference.
- Incomplete setup does not initialize.
- White-side orientation is retained.

### 20.2 Activity and board-clear detection

- Moving hand enters `activity`.
- Stationary hand remains obstructed.
- Hand removal reaches `settling` quickly.
- Shadows spanning several squares remain obstructed.
- A stationary clear board returns to `watching`.

### 20.3 Difference localization

- `e2-e4` produces dominant changes on `e2` and `e4`.
- `Nb8-c6` produces dominant changes on `b8` and `c6`.
- Deliberately non-legal `Nb8-d8` is supported.
- Tall-piece silhouettes do not create a third authoritative square.
- Small grid translations do not become candidate moves.
- `Ng1-f3` remains detectable after a small perspective/grid remap.
- A wide king crossing a square boundary is not classified as a multi-square
  obstruction.
- `Ke1-f1` remains detectable when the released king covers slightly more than
  60% of its destination square.
- `Qd2-h6` remains detectable when uncovering the opposite-color queen on d1
  creates a strong adjacent residual but the d1 lower/base signature remains.
- An equivalent same-color adjacent residual remains ambiguous.
- Thin grid-edge residuals do not become a false multi-square obstruction.
- Moderate global exposure changes normalize away.
- In Offline play, a low-contrast white pawn leaving light square `e2` for
  `e3` is accepted by destination inference, and the same evidence is not
  accepted without it. Destination inference rejects a source still
  classified as occupied, an unconfirmed destination color, a stronger
  competing square, a source below 40% of the floor, and a destination reached
  by more than one permitted move.

### 20.4 Vacancy tests

- Vacated source passes the empty-base test.
- Destination passes the occupied-base test.
- Residual source silhouette does not block acceptance.
- Adjacent real pieces remain occupied.

### 20.5 Rejection

- One changed square is rejected.
- Three or more dominant changed squares are rejected.
- Conflicting settled frames are rejected.
- Destination already logically occupied is rejected.
- Obstructed frames never replace the reference.

### 20.6 Persistence and remapping

- Logical position survives process restart.
- Trusted reference survives process restart.
- Untrusted reference pauses acceptance until recaptured.
- Startup with a saved calibration verifies the live grid before comparison.
- Board remapping preserves the logical position and reference semantics.
- Explicit reset verifies live starting occupancy before replacing either the
  logical position or reference.
- Failed reset verification preserves the previous logical position and
  reference.

## 21. Acceptance Criteria

The replacement tracker is accepted when:

1. Starting-position initialization produces a reference and logical position.
2. A hand above the board never changes the logical position.
3. A settled one-piece relocation is accepted from reference differences.
4. Typical move latency is below `700 ms` after hand removal.
5. Tall-piece spillover does not create duplicate occupancy.
6. Non-legal one-piece relocations are tracked.
7. Ambiguous changes preserve the previous reference and position.
8. Board remapping does not create false moves or clear pieces.
9. Tracking pauses without a calibration matching both camera and projector,
   and never opens a substitute projector.
10. UI highlighting and optional physical projection use only accepted moves.
11. Explicit reset succeeds from a verified physical starting setup and never
    resets from stale cached occupancy.
12. Candidate source and destination squares are excluded from general
    obstruction analysis only after localization; obstruction evidence
    elsewhere still blocks acceptance.
13. An adjacent opposite-color residual is suppressed only when its retained
    lower/base signature matches the accepted reference.
14. Captures, castling, en passant, and promotion advance the position and
    reference only after their exact legal physical signatures complete.
15. Captured-piece-first, king-first, and captured-pawn-first intermediate
    states preserve the original reference until the remaining action
    completes.

## 22. Migration Plan

### Phase 1: Reference capture and activity detection

- Capture a canonical reference after starting-position confirmation.
- Add lightweight frame/reference difference measurement.
- Add explicit tracker states and diagnostics.

### Phase 2: Board-clear and square ranking

- Detect large connected obstruction regions.
- Detect clear settled frames.
- Produce per-square change scores and diagnostic overlays.

### Phase 3: Targeted vacancy and move acceptance

- Add source/destination base-region tests.
- Update logical position and reference atomically.
- Drive UI and optional projector indications.

### Phase 4: Remove superseded move inference

After reference tracking passes recorded and live acceptance tests:

- Stop using continuous 64-square absolute occupancy as the move trigger.
- Remove hidden-source legal or pseudo-legal inference.
- Remove global spillover thresholds used only for post-initialization moves.
- Remove fixed post-motion quiet delays.
- Retain absolute occupancy only for initialization, reset verification, and
  diagnostics.

Superseded logic shall not remain active as a fallback because competing move
trackers can produce contradictory state transitions.

All four migration phases are implemented for ordinary relocations and the
supported legal special-move signatures. Absolute occupancy remains available
for initialization, explicit and automatic starting-position reset
verification, orientation, and reconciliation rather than as a competing
general post-initialization move trigger.

Offline destination inference (section 12) is implemented by
`match_destination_inferred_move` in `legal_signature_matcher.py`, enabled
only for Offline play through `ReferenceMoveTracker.observe(...,
allow_destination_inference=True)`. Its thresholds are derived from hardware
evidence (`e3=0.134`, `e2=0.046`, strongest other `0.031`); a hardware
regression check of low-contrast quiet moves remains pending.
