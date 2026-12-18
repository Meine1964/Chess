# Whole-Board Vision Data, Training, and Recognition Specification

**Version:** 3.0 draft
**Status:** Implemented and automated-test validated; trained production
artifacts and target-hardware accuracy remain dependent on collecting and
reviewing the new datasets
**Updated:** 10 December 2026
**Platform:** Python on Windows

## 1. Purpose and authority

This specification defines the replacement vision system for:

- collecting and reviewing chessboard-recognition data;
- recognizing occupancy and piece colour from one current board image; and
- recognizing whether the current view is obstructed.

The replacement deliberately does not support the previous square-crop dataset,
separate Occupancy and Piece Colour networks, masked Hand AI records, or their
runtime artifacts. Those assets are discarded when the replacement removes
their implementation. This document is the sole neural-vision authority.

The following specifications retain authority for behavior outside this
replacement:

- [Reference-image move tracking](./reference-image-move-tracking-specification.md)
  owns move interpretation, move acceptance, and accepted-reference handling.
- [Move detection performance](./move-detection-performance-specification.md)
  owns reference-first scheduling and when gameplay requests absolute board
  recognition.
- [Projector/camera chessboard calibration](./projector-camera-chessboard-specification.md)
  owns camera/projector calibration, projection, feedback, and settling.
- [Chess-piece UI tracking](./chess-piece-ui-tracking-specification.md) owns
  logical position and UI behavior.

## 2. Design principles

1. Visual recognition reports current visible evidence. Chess rules, previous
   positions, move history, and legal-move selection remain outside neural
   inputs.
2. The canonical asset is one rich board observation, not permanently stored
   square crops. Model inputs are derived reproducibly from that asset.
3. One board-recognition CNN shares feature extraction and produces spatial
   occupancy and piece-colour outputs for all 64 squares.
4. Obstruction recognition is a separate task and model, but uses the same
   canonical image geometry.
5. Generated positions provide systematic coverage; automatic gameplay
   captures provide realistic positions; verified errors provide targeted
   evidence.
6. Labels, image integrity, dataset partitions, model configuration, and model
   predictions are reproducible and auditable.
7. Architecture and runtime choices are promoted by measured board accuracy,
   safety, and latency on the target computer, not by assumption.
8. The implementation remains simple: no dual production architectures and no
   compatibility layer for the replaced data or models.

## 3. Scope

### 3.1 Included

- a common unmasked 12x12 rectified RGB image;
- separate numbered board and piece-set registries;
- verified FEN piece-placement labels;
- projector-assisted generated-position collection;
- periodic automatic gameplay collection without duplicate acquisition;
- full-image review with focused doubtful-square verification;
- a whole-board CNN with one shared backbone and two 8x8 output heads;
- a replacement current-image Obstruction AI;
- offline training, evaluation, artifact promotion, and rollback;
- removal of the replaced neural implementation and data.

### 3.2 Excluded

- feeding previous images, previous FEN, move history, or legal moves to a CNN;
- training a network to select chess moves;
- identifying the type of an obstruction;
- visually classifying chess piece type in the first production model;
- redesigning move interpretation, projector feedback, clocks, or game state;
- permanent storage of 64 derived square crops;
- reading or converting the replaced datasets in the new application;
- maintaining old and new recognition architectures in production;
- temporal neural networks, YOLO, or sophisticated active learning;
- automatic online retraining during gameplay.

## 4. Canonical geometry and image contract

### 4.1 Camera coverage

The camera shall genuinely capture:

- the complete physical 8x8 board; and
- at least two square-widths outside every board edge.

Together these form a normalized 12x12 region. Camera selection, placement,
focus, and calibration are unacceptable when any part of that region falls
outside the source image or lacks sufficient optical detail. Missing regions
shall not be synthesized, padded, reflected, or represented as valid pixels.

The application may use a better camera when the current device cannot satisfy
this contract. Upscaling does not count as additional captured detail.

### 4.2 Rectification and orientation

Every stored observation shall be perspective-rectified into a square raster
and rotated into White-player orientation. The physical camera may observe the
board from its side, with the White player seated at the physical left side of
the camera view; camera orientation does not determine stored orientation.

In the stored image:

- the central 8x8 region is the physical board;
- rank 8 is at the top and rank 1 at the bottom;
- file `a` is at the left and file `h` at the right;
- `a8` is the top-left board square; and
- `a1` is the dark bottom-left square when viewed from White's side (the
  physical left side of the installation).

The same mapping applies to labels, review, model outputs, metrics, and error
annotations.

Before saving a training image, check the live checkerboard parity against
the calibrated White orientation. If the bottom-left would be light, or the
parity cannot be measured, report the reason and do not save the capture.
Do not silently rotate the image or change the saved orientation. This check
detects quarter-turn parity errors, not a 180-degree reversal; the existing
White-side orientation remains authoritative.

### 4.3 Stored pixels

The initial canonical raster is 1536x1536 RGB: 128 pixels for each of the 12
normalized square-widths. The final camera and interpolation settings shall be
confirmed by optical-detail measurements, but the data model and coordinate
contract do not change with camera hardware.

Images are stored unmasked. A mask, crop, resize, normalization tensor, or
smaller model input is derived during preprocessing and is never the only
retained asset.

Because incomplete canonical images are prohibited, a persisted validity mask
is unnecessary. Coverage validation may use a transient mask internally and
shall reject a calibration or capture unless the complete 12x12 output is
genuine camera evidence.

JPEG quality 95 is the initial storage format. PNG may be used for measured
lossless comparisons. The selected format is recorded in dataset metadata.

### 4.4 Freshness and projector safety

Canonical images used for labels or recognition shall come from fresh,
timestamped camera frames. Temporary board projection shall be removed and the
existing projector/camera settling contract shall complete before capture.
Obstructed, stale, blurred, incomplete, or geometrically invalid observations
shall not be reported as successful captures.

## 5. Registered boards and piece sets

Boards and piece sets are independent entities.

Each board has:

- an immutable numbered `board_id`;
- an optional name and notes; and
- an optional user-supplied reference image.

Each piece set has:

- an immutable numbered `piece_set_id`;
- an optional name and notes;
- an inventory by colour and piece type; and
- an optional user-supplied reference image.

Reference images may be photographed or uploaded later. They are selection
aids, not CNN inputs or identity keys. Replacement of a reference image does
not change the associated identity. User-supplied images must be images the
user is entitled to use.

Every recognition and obstruction capture records both `board_id` and
`piece_set_id`. Evaluation reports board, piece-set, and combined results
separately.

## 6. Dataset and storage

### 6.1 Dataset locations

The replacement uses separate task databases below `vision-data/`:

```text
vision-data/
  board-recognition/
    vision.sqlite3
    images/
  obstruction-detection/
    vision.sqlite3
    images/
```

The application selects these fixed locations without a folder chooser.
Image bytes remain external files; SQLite stores transactional metadata and
asset references.

### 6.2 Board-capture record

Each board-recognition record includes at least:

| Field | Meaning |
| --- | --- |
| `capture_id` | Immutable unique identifier |
| `image_path`, `image_sha256`, `image_size` | Canonical asset integrity |
| `fen_piece_placement` | Current best physical arrangement |
| `requested_fen_piece_placement` | Generated instruction, when applicable |
| `verification_status` | `unverified`, `partially_verified`, `verified`, or `rejected` |
| `training_mask` | 64 booleans identifying trusted square labels |
| `capture_type` | `generated`, `gameplay`, `verified_error`, `diagnostic`, or another controlled value |
| `captured_at`, `frame_timestamp` | Record and source-frame times |
| `session_id` | Game or collection-session grouping |
| `board_id`, `piece_set_id` | Physical equipment identities |
| `camera_config_id` | Camera and placement identity |
| `rectification_version` | Geometry and preprocessing provenance |
| `illumination_mode`, `illumination_level` | Capture lighting |
| `notes` | Editable observations |

`fen_piece_placement` means only the board-placement field, not side to move,
castling rights, en passant state, or move counters. Chess-illegal generated
positions are valid dataset labels.

Piece type is retained in the FEN label and metadata even though the first
recognition model predicts only occupancy and colour.

### 6.3 Obstruction record

Each obstruction record uses the same canonical image and equipment,
geometry, time, session, and integrity fields. Its label is:

- `clear`;
- `obstructed`; or
- `unknown`.

`obstructed` means that a person, body part, foreign object, or transient visual
condition makes reliable board recognition unsafe. The dataset does not label
the object's type.

### 6.4 Integrity and revisions

- Assets are written to task-specific temporary files, hashed, decoded, and
  atomically renamed before the database transaction commits.
- A failed database transaction removes newly created unreferenced assets.
- Reads verify relative paths, size, hash, dimensions, channels, and
  decodability.
- Missing or corrupt assets fail explicitly and are never training-eligible.
- Label, verification, equipment, and note edits retain revision history.
- Original images, capture IDs, frame timestamps, historical predictions, and
  prior audit records are immutable.
- Incomplete temporary captures are deleted on cancellation, failure, or
  shutdown and never become training-eligible.

### 6.5 Historical model predictions

Predictions are stored separately from editable labels and identify:

- capture and model artifact;
- artifact digest and input configuration;
- all occupancy and colour probabilities;
- obstruction probability where applicable;
- thresholds and derived classes;
- inference timestamp; and
- flagged-square reasons.

New inference never overwrites a historical prediction.

## 7. Collection workflows

### 7.1 Projector-generated positions

The generator proposes a physical arrangement that respects the registered
piece-set inventory. The projector displays large piece abbreviations such as
`WQ`, `WP`, and `BB` inside target squares. Text is fitted to each projected
square and remains readable from the White player's position. Graphical symbols
are not required by the initial implementation.

The workflow is:

1. Select the numbered board and piece set.
2. Opening collection leaves gameplay for **Board setup / diagnostic** mode,
   preserving the offline game and pausing its clock. A Lichess connection
   is stopped locally without aborting or resigning the remote game; the
   server clock can continue running. Opening collection cancels any in-progress
   calibration; it does not wait for automatic alignment recovery. Collection
   cannot begin while a remote game command is in flight.
   The collector immediately generates, displays, and projects its first
   arrangement. **New position** does the same for subsequent arrangements;
   there is no separate projection button. If calibration or the projector
   is    unavailable, the collector reports that projection failed. If the active
   calibration was lost, use the most recent readable saved projector grid
   for the same display and resolution, including archived calibrations.
   Identify the old grid as a projection-only guide; it is not activated,
   saved over the active calibration, or used to label training images.
3. Keep the calibrated 8x8 grid visible alongside the piece labels so the user
   can realign a shifted board before arranging the pieces. Pause live
   alignment while this guide is projected so it does not follow the board.
4. Once the physical board matches the displayed position, choose **Capture
   only** or **Capture and review**. Either action accepts the entire displayed
   position as the training label; it does not independently recognize the
   physical pieces.
5. Remove the grid and piece labels and randomly select an integer board
   illumination between 10% and 60% for each capture attempt. Keep automatic
   alignment paused during settling and require a fresh camera frame with valid
   checkerboard parity and complete canonical coverage. Record the applied
   percentage with the image. If the projector cannot apply the selected
   illumination, do not save an image. Restore the normal illumination after
   capture, failure, or closing; do not change the saved projector setting.
6. Atomically save the image with the displayed FEN as training-ready and all
   64 squares eligible for training. Record that the label came from the
   displayed generated position. After a successful **Capture only**, immediately
   generate a different position and project it with the alignment grid, without
   opening Image Explorer. A failed capture keeps the same position for retry.
   If projecting the next position fails, report that separately from the
   already successful save. **Capture and review** opens Image Explorer on the
   new record without advancing.
7. In Image Explorer, the reviewer can correct the FEN or exclude the capture
   if it does not match the image. The original requested FEN remains intact.

Closing the collector before the pending capture completes saves nothing;
closing review does not discard an already saved capture. Closing the
collector clears its projection if the
guide is still active and restores normal alignment. Physical move and
automatic start detection are suspended throughout collection, including
capture blackout; closing collection does not resume a game or reconnect.

### 7.2 Initial generation strategy

**Standard starting position** switches the collector to the normal 32-piece
starting layout and immediately projects its grid and piece labels. It does
not capture anything until the operator arranges the pieces and uses a
capture action. Both capture actions save the standard starting FEN with
the usual random illumination, verification, and failure handling.
The button is disabled while a capture is pending. **Capture only** still
advances to a generated layout; selecting the standard layout on demand
does not change the random generator's rules.

Generated layouts contain either 1–5 pieces (sparse) or 8–24 pieces, sampled
without exceeding the standard inventory. The generator chooses a sparse
layout one time in five when opening collection or when the previous layout
allows a sparse layout to meet the 16-square difference rule. It never
generates a completely empty board. Sparse layouts project the usual grid
and piece labels and are saved with all 64 squares labeled.
For **New position** and automatic advance after
**Capture only**, at least 16 of the 64 squares must change between occupied
and empty compared with the current layout. Same-square piece swaps do not
count. The generator samples a fresh layout subject to this minimum rather
than optimizing for fewer pieces to move.

Positions need not be legal chess positions. Systematic coverage balancing by
square, piece type, adjacency, and camera-direction occlusion, as well as
active learning, are deferred.

### 7.3 Automatic gameplay capture

Gameplay collection reuses the same clean, settled, projection-free frame that
the existing move workflow used to determine or confirm an accepted move. It
shall not request another camera frame, repeat blackout, start another settling
cycle, or delay gameplay.

After move acceptance, the application may persist that retained frame with
the accepted post-move FEN piece placement. The initial default is every ten
accepted player moves, with the interval stored as an explicit number of plies.
The initial and final settled positions may also be retained.

An automatic gameplay record is eligible only when:

- move acceptance and the logical position are authoritative;
- no correction or reconciliation remains pending;
- the retained frame passed the normal freshness, projection, obstruction,
  stability, geometry, board, and piece-set checks; and
- delayed work still belongs to the same accepted move generation.

Rejected, unresolved, stale, or superseded frames save nothing. Gameplay
records identify their game/session and move number.

### 7.4 Doubtful-square verification

The application compares the accepted piece placement with the board model and
flags squares having:

- strong occupancy disagreement;
- occupancy probability in the uncertainty interval;
- strong colour disagreement on a labelled occupied square; or
- colour probability in the uncertainty interval.

Additional blur, geometry, or obstruction checks may reject the complete
capture but shall not invent a label.

The 64-value training mask allows trusted squares to train while unresolved
squares contribute no loss. **Accept image** restores automatically masked
gameplay squares after the operator confirms all 64 labels. It preserves
explicit square exclusions and never re-enables a rejected image. Opening
an existing dataset repairs the same mask on previously accepted gameplay
images using recorded verification and mask revisions, without changing
labels, partition assignments, or images. Record any repair in the mask
revision history.

### 7.5 Error and representative capture

A verified gameplay inference error stores the complete canonical image,
corrected FEN piece placement, model artifact, all probabilities, and error
squares. Periodic ordinary gameplay and generated records remain necessary so
the dataset does not become composed only of failures.

**Tools > Capture occupation error** (`Ctrl+Shift+O`) immediately saves the
latest camera frame using the current camera grid and board orientation as a
complete canonical 12x12 image. It does not wait for a move, validate the
visible position against the camera, require a move reference or active
gameplay, or open a modal review window. It saves the current Offline UI
position, the physical position for a selected Lichess game, or the displayed
piece placement in Board setup. The current placement becomes the editable
draft and the original placement is preserved. When a game supplies a full
FEN, preserve it as metadata along with the currently displayed occupied
squares for review.
The displayed squares are evidence of the indication, not ground truth or
necessarily an inference made on the exact saved frame. Projection state is
recorded so projected markings can be identified in review. If the frame or
camera grid is missing, a complete image cannot be produced, or saving fails,
report the reason. A capture is not confirmation of alignment or piece labels.

The Occupation Image Explorer highlights draft occupancy disagreements with
the recorded display. These manually captured drafts are unverified and
excluded from training until explicitly accepted via **Accept image** after
checking the photograph and correcting any labels. This action makes only
this new kind of draft training-eligible; accepting other existing capture
types retains their current eligibility. A capture can be excluded instead.
Saving a draft does not change move tracking or the live game's FEN.

### 7.6 Obstruction collection

Obstruction collection stores the complete unmasked canonical image. Masks,
edge rings, and reduced inputs may be generated later from the same asset.

Automatic interaction state may propose `clear` or `obstructed`, but such a
proposal is not neural ground truth. Explicit collection protocols or review
make labels training-eligible. Collection shall include:

- hands, arms, heads, sleeves, and unrelated objects;
- central, edge-crossing, and partially visible obstructions;
- hard negatives near but outside the unsafe region;
- varied boards, piece sets, positions, people, lighting, and projector states;
- clear boards with ordinary pieces and shadows.

**Tools > Collect obstruction images...** opens an exclusive Board setup
collector. Move registration and automatic alignment are suspended while it
is open. It requires a live, verified camera calibration, not an installed AI
model or a projector. Keep the board aligned and configure the White-side
orientation before collecting. If a projector is active, only its normal
board lighting may appear in captures; overlays and patterns are not allowed.

- **Capture clear** saves one fresh frame after a short settle. Keep normal
  chess pieces on the board, but keep the board view unobstructed. The visible
  square parity is checked before saving.
- **Capture obstructed** waits three seconds, then captures three fresh
  frames one second apart. Use the countdown to position the obstruction,
  then reposition it after each beep.
  Use the calibrated geometry and configured orientation without checking
  visible square parity, since the obstruction can hide the squares.
- With a visible calibrated projector, each frame uses a new random
  10-60% illumination setting, different from the previous capture, with
  one second to settle. The applied percentage is stored with the image.
  Restore the normal setting after the capture sequence, on failure, or
  on close without changing the saved preference. Camera-only collection
  remains available and records 0%. The app plays a short tone through the
  default audio output once per successfully saved image, including a single
  clear capture. It does not use Windows system alert sounds. Failed
  captures do not play a tone, and audio failures are shown in the collector
  without affecting the saved image or burst timing.
- The selected label is stored as verified with operator provenance and the
  active board and piece set. Each opening gets its own session ID. Collect
  both labels in each of at least two separate sessions for training and
  validation.
- The dialog shows the latest saved image and counts by label for this
  session. **Undo last capture** deletes only the most recent saved image
  from this session, not the entire burst. Labels remain editable in
  **Obstruction Image Explorer**.
- Missing, stale, or incompletely covered frames, interrupted lighting, and
  storage errors stop the current capture sequence and report why. Previously
  saved images remain available. Closing the dialog cancels pending captures
  and returns to Board setup.

## 8. Image Explorer

**Tools > Occupation Image Explorer...** and **Tools > Obstruction Image
Explorer...** open the respective records
without requiring live camera or projector access.

For board recognition it shows:

- the same Lichess-style board and file/rank coordinates as the main UI, in
  canonical White orientation to align with the photograph. The editable FEN
  piece placement remains the stored format and updates the board preview
  when it parses successfully. The bottom-right square (`h1`) remains light
  and the bottom-left (`a1`) dark;
- the complete canonical camera image in the same orientation;
- requested and current piece placements;
- capture source, session, equipment, camera, geometry, illumination, model
  predictions, notes, and revision history.

For obstruction records it shows the complete image, label, probability,
threshold, provenance, and revision history.

The Right and Left arrow keys act as **Next** and **Previous** when not
editing a field. They use the same end-of-list and unsaved-edit behavior
as the buttons. Editing controls retain their normal arrow-key behavior.

The Explorer stacks Board, Piece set, and Projector illumination (0–100% or
Unknown) on the left with compact entries wide enough for five characters.
Reviewer notes is a three-line text area that fills the remaining width.
The window supports normal maximizing and restores its saved geometry and
maximized state when reopened.
The board and captured image get equal-width panes, including when maximized.
The photo retains its aspect ratio and scales to fit its pane.

On the board Explorer, a left click on a piece with at least one legal move
selects it and a second left click executes a legal destination. Because stored
captures contain piece placement rather than complete game state, the selected
piece's colour is treated as the side to move. A king and same-colour rook on
their original squares are assumed to retain the corresponding castling right;
normal path, check, and attacked-square restrictions still apply. An opposing
pawn adjacent to a selected pawn on its fifth rank may be treated as having
just advanced two squares, allowing either otherwise-legal en passant capture
that the placement supports. Legality otherwise includes king safety, captures,
and check restrictions. Promotion defaults to a queen. Clicking the selected
source again cancels the selection; an illegal destination leaves the source
selected and the position unchanged. A successful move updates the FEN piece
placement, marks every changed label as manually verified, and uses the same
automatic save path as right-click square edits. Navigating to another capture
or editing the FEN clears any pending source selection. Right-click label and
training-inclusion editing remains available.

The board Explorer offers **All images**, **Unverified AI disagreements**,
and **All AI disagreements**. Selecting a disagreement filter checks saved
images using the newest evaluated Board Recognition library run, without a live
camera. It flags occupancy disagreements and White/Black disagreements on
squares predicted and labeled occupied. It uses the test candidate's occupancy
threshold and the diagnostic's 0.5 colour decision; it cannot compare piece
types. Report scan progress and any unreadable images or model errors.
Highlight the disagreeing squares on the UI board and list their coordinates.
The unverified filter hides manually verified squares, not entire captures;
the all-disagreements filter ignores verification and training eligibility.

The Obstruction Explorer offers **All images** and **AI disagreements**.
The filter checks saved images with the newest evaluated Obstruction AI
candidate, without using the live camera. It shows only saved **Obstructed**
or **Not obstructed** labels that disagree with a confident opposite model
decision, including verified labels. Unlabelled images and uncertain
predictions are not disagreements. Show the saved label, the model's decision
and probability, scan progress, and any model or image errors. Checking
images never changes their labels; only the reviewer can correct them.
Switch to **All images** to jump to the first unlabelled image.

Choose **Verify current label** in the square menu to confirm the square
without changing it. Choosing a piece or **Empty** also verifies that square.
Square-menu actions save immediately, including verification and training
inclusion changes. Typed fields save when editing finishes; leaving the
capture also attempts to save outstanding valid edits. There are no separate
save buttons. Automatic saves do not jump to another image, even if the
current image no longer matches the filter.
Use **Accept image** after checking the whole board. It verifies all 64 labels
even if nothing changed. For gameplay images it includes automatically
masked squares in training while retaining explicit exclusions. The button
is amber after edits have been saved and stays amber until the image is
accepted. The indicator persists when the Explorer is reopened.
A later FEN edit invalidates verification on squares whose labels changed,
unless those new labels are explicitly verified through the square menu.
Properties and labels are saved independently and record revisions atomically.
The UI reports invalid input or save errors, leaves that edit unsaved, and warns
before navigation or closing would discard it. Property edits do not modify the image,
original requested placement, verification, source, timestamps, session, or
technical provenance. Verification changes only through explicit review
actions:

- The explorer opens on the saved labels. Right-click a board square to make
  it empty, choose a specific White or Black piece, or exclude that square
  from training without changing its label. An excluded square can be
  included again explicitly on an eligible capture. Unknown pieces and
  colours are not stored. Both recognition heads ignore excluded squares.
- Editing a piece does not change its mask, and editing a mask does not
  change the capture's training eligibility.
- For obstruction captures, the dropdown offers **Obstructed** and **Not
  obstructed**. Selecting either saves and confirms the label immediately,
  even when confirming an unchanged unverified label. Existing captures
  labelled `unknown` show **Unlabelled** until a selection is made; merely
  opening or browsing the Explorer does not change those captures.
  The dropdown background is red for **Obstructed**, green for **Not
  obstructed**, and neutral for **Unlabelled**.
  **O** selects Obstructed and **N** selects Not obstructed. Label selection
  advances to the next image only after successful review; the last image
  stays selected. **Left** and **Right** navigate even when the closed label
  dropdown has focus, and **First image** returns to the start.
  **First unlabelled image** jumps to the first image shown as **Unlabelled**
  in the existing browse order and is disabled when none remain. It uses
  the same unsaved-edit protection as other navigation. Metadata
  editors keep their usual keyboard behaviour. **Del** immediately deletes
  the displayed obstruction image without confirmation and does not act
  while editing metadata. The **Delete** button still asks for confirmation.
- **Exclude from training** keeps the saved capture and labels but removes
  it from training eligibility. For an
  excluded capture, the disabled button reads **Excluded from training**;
  internal verification status is not shown as a capture property.
- **Delete** requires confirmation and removes the capture, its image,
  revisions, predictions, and partition assignment. It does not remove any
  other capture or the shared equipment records.

Missing or corrupt images show the exact error rather than a success-shaped
placeholder.

## 9. Board-recognition CNN

### 9.1 Input

The initial model derives the central 8x8 board from the 12x12 canonical image
and resizes it to 512x512 RGB. This provides 64 input pixels per chess square.
Exact-board, limited-margin, and complete-view inputs may be compared without
changing stored data.

The CNN receives no validity mask, previous image, previous prediction, FEN,
move history, legal-move set, board identity, or piece-set identity.

### 9.2 Architecture

The initial architecture is fully convolutional and square aligned:

1. A lightweight shared backbone processes the board once.
2. It retains a spatial feature map with multiple feature cells per chess
   square, initially targeting 32x32 for a 512x512 input.
3. Fixed or learned square-aligned aggregation produces an 8x8 feature map.
4. Separate spatially shared heads emit:
   - occupancy logits with shape `[batch, 1, 8, 8]`; and
   - White/Black colour logits with shape `[batch, 1, 8, 8]`.

The heads have separate parameters; all squares within one head share those
parameters. The model shall not flatten the board into a fully connected
128-value output. Backbone receptive fields may cross square boundaries so
each prediction can use neighbouring context.

Output indexing is:

```text
[0, 0] = a8    [0, 7] = h8
[7, 0] = a1    [7, 7] = h1
```

### 9.3 Loss

Occupancy loss is calculated over training-eligible squares. Colour loss is
calculated only where the training label says the square is occupied and its
colour label is eligible. Predicted occupancy never decides whether colour
loss applies.

```text
total_loss = occupancy_loss + colour_weight * colour_loss
```

Class weighting or focal loss may counter empty-square dominance. The selected
loss and weight are recorded with every training run.

### 9.4 Recognition adapter

The raw model returns two 8x8 probability arrays. A narrow adapter converts
them into the semantics required by existing gameplay:

- occupancy: `empty`, `occupied`, or `unknown`;
- colour: `empty`, `white`, `black`, or `uncertain`.

Colour is ignored for empty or occupancy-unknown squares and never changes
occupancy. Thresholds, uncertainty boundaries, required observation
stabilization, input geometry, preprocessing, output order, and artifact
digest are validated model metadata.

The rest of the application depends on this adapter, not on CNN tensors or a
specific inference runtime.

## 10. Obstruction AI

Obstruction AI completely replaces the previous masked Hand AI and neural
board-edge task. The new application carries no old model adapter.

The model:

- receives one current RGB image derived from the unmasked canonical 12x12
  observation;
- receives no reference image, previous image, object identity, game state, or
  move history;
- predicts an obstruction probability; and
- maps it to `clear`, `obstructed`, or `unknown`.

The initial model compares practical full-view resolutions and lightweight CNN
backbones. Reducing the model input does not reduce the stored source asset.

Obstruction AI is not the default gate. The explicit evaluated-model
selection in section 12.1 permits a live opt-in trial; default rollout still
requires independent held-out evaluation. A failure, unavailable artifact,
or uncertain result is not reported as confidently clear.

## 11. Training and evaluation

### 11.1 Splits

- Partitions are assigned persistently before augmentation.
- Complete generated sessions, games, near-duplicate groups, and derived
  variants remain in one partition.
- Adjacent gameplay positions never leak across partitions.
- The test set remains untouched during architecture and threshold selection.
- Captures from additional boards and piece sets are first evaluated as unseen
  groups before they may enter training.

### 11.2 Sampling

Training deliberately balances generated, gameplay, and verified-error sources
rather than allowing the largest raw source to dominate. It monitors
empty/White/Black labels by square, piece type, game phase, board, piece set,
illumination, neighbour pattern, and camera-relative occlusion.

### 11.3 Augmentation

Permitted augmentation includes realistic brightness, contrast, colour
temperature, blur, noise, and small geometric perturbations. Geometry must
transform the image and labels consistently. Validation and test images are
never augmented. Flips and 90/180-degree rotations are disabled by default
because the physical camera direction has meaningful occlusion.

### 11.4 Board-recognition metrics

Report at least:

- occupancy precision, recall, false-occupied rate, and false-empty rate;
- colour accuracy and coverage on truly occupied eligible squares;
- per-square and per-class results;
- joint occupancy-plus-colour accuracy;
- fraction of completely correct boards;
- results by board, piece set, combined setup, capture source, lighting,
  location, and neighbour/occlusion pattern;
- median and 95th-percentile model and end-to-end latency.

### 11.5 Obstruction metrics

Report at least:

- false-clear and false-obstructed rates;
- precision, recall, balanced accuracy, and calibration;
- time to confidently clear after an obstruction leaves;
- central, boundary-crossing, partial, and hard-negative results;
- results by person, clothing, object, setup, lighting, projector state, and
  board position;
- median and 95th-percentile latency.

### 11.6 Reproducibility and artifacts

Every run records source revision, dataset identity and partitions, selected
sample IDs, architecture, preprocessing, augmentation, loss, optimizer, seed,
epochs, device, timing, metrics, thresholds, and artifact digest.

The trainer may select a colour confidence threshold of exactly `0.5`.
The runtime accepts thresholds in `[0.5, 1.0)`. At `0.5`, every occupied
square receives a colour decision, with an exact tie classified as White,
consistent with validation. Gameplay capture masks use the same tie rule.

Training may use DirectML, CUDA, or another measured accelerator. Production
artifacts are backend-neutral where practical, initially ONNX. Runtime remains
capable of measured CPU inference. Missing acceleration fails explicitly when
a training command requires it; no run silently claims a different device.

Candidate artifacts are written atomically and never replace production files
until validation, metadata compatibility, and ONNX inference checks pass.

Use **Tools > Train and evaluate models** for the [Board Recognition
library](./board-model-library-specification.md) and [Obstruction AI
library](./obstruction-architecture-experiment-specification.md). Both
snapshot the dataset and keep training, evaluation and approval separate. The
standalone trainers and their automatic gameplay promotion are no longer part of
the app. Recent or historical evaluation artifacts must match their saved ONNX
and metadata digests before live testing or use by a diagnostic.

The Image Explorers use the newest evaluated run for their task when a
disagreement filter is selected. Obstruction comparison and the optional
gameplay capture advisory use the newest evaluated Obstruction AI run. Missing
or invalid runs are reported; captures can still be saved without advisory
labels. These diagnostics do not require approval or change gameplay settings.

For the local physical-play rollout, check exported ONNX models on reserved
sessions before installation. Require no obstruction classified `clear`,
at least 75% of clear observations classified `clear`, and at least 75% of
obstructed observations classified `obstructed`. For board recognition,
require at least 95% balanced occupancy accuracy, 80% of fully labelled test
boards with all 64 occupancies correct, and at least 95% colour accuracy
with at least 95% colour coverage on labelled occupied squares. These
are local trial gates, not production release certification. Apply the runtime
confidence cutoffs; uncertain occupancy counts as incorrect, and uncertain
colour reduces coverage. Use only verified labels included by the review mask
and count exact boards only when all 64 labels are trusted. Both obstruction
classes and both occupancy classes must be represented.

Existing local `.active` model selections and manually installed ONNX/JSON
pairs remain readable as the existing default. Invalid selections are
reported rather than silently bypassed. Train and Evaluate do not create or
change those pointers. To change to a library model, explicitly approve the
run and select it in Settings.

The first local rollout attempt did not pass. Inverse-frequency class
weighting was tried but not retained: the exported obstruction model rejected
all nine clear test views. The board model got no fully labelled test board
exactly right, and the dataset contained no labelled standard starting
position. No gameplay model was installed. Collect representative clear and
obstructed views at the same lighting levels, and labelled standard starting
positions in separate sessions, before trying deployment again.

## 12. Runtime integration

One camera acquisition component owns the USB camera and supplies timestamped
frames. Board Recognition AI and Obstruction AI load their models once and
reuse allocated resources.

The replacement changes recognition implementation, not gameplay policy:

- reference-first geometry remains the ordinary move path;
- existing callers request stabilized absolute board evidence when their
  specifications require it;
- one board-recognition inference supplies occupancy and colour probabilities
  from the same frame;
- Board Recognition occupancy squares and scores are already in canonical
  White-player coordinates. Use them directly for overlays, starting-position
  checks, and move confirmation at all four camera orientations. Convert to
  camera-grid coordinates only when measuring the physical starting sides.
  If that check changes the orientation, discard the previous occupancy
  observations before processing the next one.
- projector feedback and blackout settling remain owned by their current
  specifications;
- automatic gameplay collection reuses the retained accepted-move frame;
- delayed results are generation guarded and discarded after renewed
  obstruction, activity, reset, mode change, or shutdown.

Errors are explicit. Missing, invalid, slow, or incompatible models do not
produce empty boards, clear-obstruction decisions, or success-shaped defaults.
In modes using the installed Obstruction AI, if it cannot run,
the move-detection status reports the error and states that physical recognition
is paused. Selecting Offline game from an
already-matching tracked position enables the logical game but does not confirm
a fresh physical observation. The runtime must not substitute a test candidate
for a missing gameplay model.

### 12.1 Gameplay obstruction detection and collection

By default, Offline legal games, active Lichess games and Board setup
use board-edge motion, including after restart, without an installed
model. This default is listed as **Board-edge motion (legacy)**.
Physical move recognition waits for the
board-edge detector to arm, blocks during crossings and
until three fresh no-crossing observations have elapsed, and otherwise retain the
existing camera, orientation, projector, reference-settling and legal-move checks.
Motion-detector failure pauses physical recognition rather than allowing
it. Missing or failed advisory AI never blocks a move when the legacy gate
is selected.

**Settings > Chess > Obstruction recognition model**, directly below Board
Recognition, explicitly selects an exact approved run from the
[Obstruction AI model library](./obstruction-architecture-experiment-specification.md),
or restores the legacy gate. The app verifies the selected run at startup or
a new game boundary. Approving another run does not change the selection or
the detector in an active game. An explicit Settings switch takes
effect without a restart, mode change or Lichess disconnect.
Pending game/calibration/diagnostic work can block the switch; a load or save
failure leaves the previous selection active. An unavailable saved artifact
is reported at startup and blocks physical recognition until the user picks a
valid model or restores the legacy gate. Never silently fall back.

When AI is selected, it is the sole obstruction gate in Offline, Lichess and
Board setup, including starting-position and promotion checks. Use only
fresh eligible calibrated images with resolved board orientation; piece-side
inference can still follow the gate. `obstructed` and
`unknown` block immediately. Reopen only after at least four distinct
consecutive `clear` observations spanning the configured minimum clear
duration. The first fresh-frame migration shall compare 80, 100, and 120 ms
profiles; hardware sequence review selects the release value. Reset the streak
on a gap over the configured maximum (500 ms for the supported low-light
camera cadence), on an ineligible
observation, on an inference error, on any non-clear result, or when changing
models. Coalesced camera frames are not observations and add no clear evidence;
intervening sequence numbers alone do not reset the streak while evaluated
frames remain inside the maximum gap. The projected hand reflects positive
obstruction evidence, not uncertainty. Existing projection and legal-move
verification still apply. The separate edge motion signals used for projection
gestures are not a second gameplay gate. The evaluation table and live test
never change the selected gate.

Every eligible gameplay frame shall pass the selected obstruction gate before
reference geometry, Board Recognition, or legal-signature matching. While the
gate is blocked, run no other recognition model or candidate analysis; retain
only the newest pending obstruction frame. When the gate opens, hand its
qualifying clear frame directly to tracker settling as the initial comparison
baseline. A later distinct frame remains necessary to prove tracker stability.
Obstruction clearing proves visibility; tracker settling independently proves
that the resulting image is stationary.

Legacy baseline reset, edge-triggered reach capture, and recording an
edge-versus-AI comparison use the legacy gate and are unavailable while the
AI gate is selected. An in-progress comparison must finish before switching.
Acceptance: selecting an AI never consults the legacy gate to accept a move;
the configured elapsed clear duration and at least four distinct fresh clear
observations reopen it; uncertainty, stale observations, an invalid artifact
and inference failure cannot authorize recognition.

The current implementation samples obstruction independently of the move
tracker from a bounded fresh-frame dispatcher before gameplay consumes the
result. It retains only the newest pending camera-frame sequence and uses a
100 ms minimum clear duration, four required clear observations, a 500 ms
maximum evaluated-frame gap, and limits recognition starts to approximately
15 Hz. Work taking at least 67 ms adds no further delay before the newest
pending frame.
This first migration
still executes in the Qt owning thread. The next migration
replaces that execution context with the specified obstruction-first worker:
one inference in flight and only the newest eligible pending frame.
Only fresh calibrated frames in normal black-output mode can update the
detector. Non-observation periods provide no clear evidence. A game reset,
undo, or change of turn does not reset the optical baseline. Gameplay edge
detection treats compact stationary edge changes alike on every edge,
independent of game state; larger or moving crossings still block. A sustained
block reports the detector's component bounds and pixel counts in runtime
diagnostics. Only positive obstruction evidence drives the projected hand. A
large stationary change that still crosses the board edge can keep the gate
blocked against its baseline; a live instance was observed after the board was
reset physically, but the exact visual cause was not captured.

**Tools > Collect gameplay occupation images** and **Tools > Collect gameplay
obstruction images** persist independently and default to on. The occupation
switch only controls interval-based saving after accepted moves. The obstruction
switch controls both board-edge reach captures and current-image Obstruction AI
episode captures. Turning it off drops an unfinished reach or AI episode
without resetting the active detector. A write already submitted can finish.
Neither switch changes recognition, move acceptance, or manual capture.

With current-image Obstruction AI selected, an episode begins on the first
`obstructed` or `unknown` decision. Collection retains the entry frame, the
highest-probability obstructed frame when distinct, and the clear frame that
reopens the obstruction gate. The episode is bounded in memory and is written
only after the gate reopens; an unfinished episode is discarded on vision
discontinuity or shutdown. Saved labels remain `unknown` and unverified because
the live model decision is advisory evidence, not ground truth. Metadata
records the episode identifier, phase, live decision and probability, selected
model digest, and illumination level.

AI episode persistence uses the existing single-worker obstruction writer.
Writer backlog skips the completed episode with an explicit diagnostic rather
than blocking recognition, while dataset, conversion, and I/O failures remain
visible and do not reject a legal move.

When gameplay obstruction collection is on, on the calibrated black-output
gameplay path collect the first frame of an
edge crossing, the distinct frame during that reach with the most changed pixels inside
the board (a handling proxy, not a hand label), and the post-crossing quiet frame.
Short reaches need no fixed one-second delay. Skip repetitive handling frames
that are visually similar to entry; save at most three per reach. Write complete
canonical 12x12 captures in a bounded background job with one session per game
segment, `unknown` and unverified until reviewed in the Obstruction Image
Explorer. On the background capture path only, use the latest diagnostic
candidate, if available, to record an advisory decision as metadata alongside
the phase, never as the training label. Report advisory failures independently
of move recognition. Cancel an incomplete reach on vision discontinuity.
Report capture failures or backlog without rejecting a legal move.

Automated checks cover board-edge and current-image AI gating in Offline and
active Lichess games, projection gaps and stale frames, sustained-crossing
diagnostics, promotion blackout checks, board-edge reach capture with or
without an advisory candidate, and bounded AI episode capture through the
clear gate transition.
Verification on the physical board after restart remains pending.

#### Obstruction AI shadow trial

**Tools > Record obstruction comparison...** records one ten-second clip
from the live gameplay observation path. It can start in Offline play or in
active Lichess play without pausing or disconnecting. It uses the latest
diagnostic Obstruction AI candidate, not an installed gameplay model. The
board-edge gate remains authoritative, and its decisions are sampled whether
blocking or clear, independently of automatic training-image collection.
Only fresh eligible frames are recorded. The operator chooses an output
folder outside the checkout; each clip has its own subfolder.

The clip records the lossless canonical images and a `comparison.json` with
relative frame times, the live gate's blocking decision, AI probability and
decision, camera-to-decision processing time (rectification, preprocessing
and inference, excluding queue and write time), candidate digest, and the
count of observations skipped because the bounded background writer was
busy. A failure is reported and does not publish a completed manifest or
change gameplay. These are comparison clips, not automatically labelled
training data. The clips contain camera images of the board area.

Review complete sequences, including ordinary play, unobstructed scenes
where the current gate gets stuck, and actual hand crossings. Reserve whole
sessions for held-out testing; never treat either detector as ground truth.
Compare premature clears, false-block time, and hand-withdrawal-to-reopen
latency for each candidate clear-duration profile. Do not infer reopening times
across missing evaluated frames or excessive observation gaps. Per-image zero
errors alone cannot select or remove the temporal gate; the evidence must
include complete reviewed entry, obstruction, withdrawal, and post-withdrawal
sequences from independent sessions. Trial an AI-controlled gate only after
this comparison, as a separate opt-in change; the edge gate must not remain a
second veto in that trial.

#### Reviewing and scoring a comparison

- **Tools > Review obstruction comparison...** opens an existing completed
  `comparison.json` without running either detector or affecting play. Review
  the recorded frames individually or label an inclusive range. Label the
  physical view `clear`, `obstructed`, or `uncertain` (cannot tell); untouched
  frames are unreviewed. A frame's detector outputs are hidden while reviewing.
  Never derive review labels from the detector output or the board state.
- **Save review** writes `review.json` beside the clip, atomically, tied to the
  exact manifest digest. Reopening restores the saved labels. **Show score**
  uses the current labels, including edits not yet saved, and identifies results
  as one clip for one candidate. Do not edit the manifest, images, training
  dataset, or installed model. Report malformed files, missing images, digest
  mismatches and write errors. A failed save must not overwrite the old review.
- Compare the recorded edge decisions with replayed AI-gate profiles. Start
  blocked, block immediately on `obstructed` or `unknown`, and reopen only when
  both the third distinct consecutive `clear` and the profile's minimum clear
  duration have been reached. Evaluate at least 80, 100, and 120 ms initially.
  Reset across a missing evaluated observation or a timestamp gap over the
  profile's maximum gap, currently 500 ms. Unreviewed and uncertain labels are
  not evidence, but do not change the replay of the AI's decisions.
- Report review coverage; premature clear frames per reviewed obstructed
  frame; and estimated false-block time per assessed clear time. Count a time
  interval only between contiguous frames both reviewed clear, using the
  decision at its start. For reopening delay, begin at the first reviewed clear
  frame immediately after a contiguous reviewed obstructed frame. Count an
  already-open gate as zero delay. Follow only the same uninterrupted run of
  reviewed clear frames. Report the number with a measured reopening,
  median/max of those delays, and the number with no observed reopening.
  A clip that starts clear can still measure false blocking, but not
  withdrawal delay until a withdrawal is actually observed. Show `not
  measured` where there is no denominator or no measured delay. Report AI
  processing p95 separately; it is not reopening or move-recognition latency.
- Acceptance: conflicting detector outputs do not alter gameplay or review
  labels; persisted reviews survive reopening; missing, dropped and uncertain
  observations do not inflate duration or create an apparent reopening; an
  always-blocking detector scores poorly on reviewed clear time and never
  reports a quick reopening just because a clip ends. No threshold or gate is
  promoted by the scorecard. Live comparisons still require physical captures.

The recorder and reviewer are implemented. Automated tests cover conflicting
detector decisions without a gameplay change, review persistence and manifest
identity, and scoring across missing and uncertain observations. The live AI
gate is not part of this implementation.

### 12.2 Live occupation test

**Tools > Train and evaluate models > Board Recognition evaluation... > Live
test** requires a selected evaluated library model, active
calibration, a camera frame, and the selected projector. It uses the same
exclusive Board setup transition as generated collection; gameplay detection
and automatic alignment are suspended until the dialog closes. Each cycle
clears both highlight colours, allows the projection to settle, waits for a
new camera frame, then predicts once. At or above the candidate's occupancy
threshold, a White probability of at least 0.5 projects green; otherwise the
square is red. Below the occupancy threshold there is no highlight. The usual
board illumination remains unchanged. This test shows the model's best
colour guess without applying gameplay colour-confidence or obstruction gates.
The test does not save frames or apply moves. Missing frames, projector loss, and
inference failures stop the test with an explanation and clear its overlay.
Closing an exclusive board diagnostic clears its pause message if that message
is still displayed. The app remains in Board setup and subsequent camera ticks
report the actual recognition state.

### 12.3 Live obstruction test

**Tools > Train and evaluate models > Obstruction AI evaluation... > Live test** uses the chosen
evaluated model, a calibrated live camera, and the selected calibrated
projector.
It pauses gameplay and alignment in Board setup, runs inference on fresh
full-view frames without the projected marker, and displays the model's
decision and probability in the dialog. Only `obstructed` shows a white hand
silhouette at the same a-file midpoint as the gameplay indicator, using the
configured board orientation and extra clock offset. `clear` and `unknown` show
no hand. The hand is briefly cleared before each new inference so it cannot
affect the model's input. Normal board lighting is unchanged. Stopping,
losing the camera/projector, or encountering an inference error clears the
marker. The test does not save captures, register moves, or install a model.

## 13. Removal of the replaced implementation

The project starts a new dataset and model generation. Previous training
images, SQLite databases, generated model artifacts, and metadata are not
copied, converted, imported, or preserved for the replacement.

After the replacement passes its phase acceptance criteria, delete obsolete
crop collectors, masked Hand AI collection, old datasets, models and adapters,
trainers, menus, scripts, tests, dependencies, and documentation. Do not retain
readers, converters, compatibility shims, fallback models, or dormant copies.
Ordinary Git history is sufficient for tracked source files.

## 14. Failure handling

- Incomplete 12x12 coverage or invalid rectification: reject the calibration or
  capture.
- Stale, obstructed, unsettled, or projected frame: save nothing and report the
  reason.
- Invalid FEN piece placement or inventory: reject without changing the prior
  record.
- Asset or transaction failure: roll back metadata and remove orphaned new
  assets.
- Missing or corrupt asset: exclude it and show the exact error.
- Unresolved square: clear its training-mask bit; do not invent a label.
- Missing or incompatible model: disable the dependent action and report the
  incompatibility.
- Training failure, cancellation, rejected candidate, or application shutdown:
  preserve the last valid production artifact.
- Delayed work from an obsolete generation: discard it without mutating current
  state.

## 15. Implementation status

Implemented:

1. Common 12x12 rectification, coverage validation, image integrity, separate
   equipment registries, and transactional board/obstruction datasets.
2. Image Explorer review with automatic saving, persistent acceptance
   indication, and per-square training masks; generated-position
   projection/capture with randomized illumination; and accepted-frame
   gameplay capture.
3. Spatial shared-backbone Board Recognition and current-image Obstruction AI
   trainers, frozen session-grouped validation, data-driven thresholds,
   independent metrics, and atomic ONNX/metadata export.
4. Runtime adapters for occupancy, colour, and obstruction decisions.
5. Removal of the crop-based collectors, models, trainers, tests, local legacy
   datasets, dedicated starting-position model, and deterministic hand gate.
6. Background occupation training with separate test candidates and live
   two-colour square testing.
   The test leaves gameplay paused in Board setup when closed. Automated tests
   cover candidate publication, frozen validation sessions, both projected
   colours, and fresh-frame selection. Synthetic CPU training was validated
   through ONNX inference; DirectML training and live projection still need
   target-hardware validation.
7. Independent-session gameplay promotion, an opt-in Offline obstruction
   collection trial, manual occupation-error review, and starting-position
   reset that rechecks the physical White side.

The local quality gate (`.venv\Scripts\python.exe scripts/run_quality.py`)
passed all 666 tests. Offscreen tests cover capture and review, failed
writes, candidate promotion and activation, trial capture, and rotated
starting positions. The tests do not establish model accuracy on a new
camera, board, or piece set.

Remaining operational work is data and hardware validation rather than another
software architecture: collect and review the new datasets, train production
artifacts, benchmark them on the target camera/GPU, and tune only from measured
validation and gameplay results.

## 16. Acceptance criteria

### 16.1 Data foundation

1. Every stored source image is a complete, unmasked, canonical 12x12 RGB
   observation in White-player orientation.
2. The central board maps exactly from `a8` at top-left to `h1` at bottom-right.
3. Board and piece-set identities are independent and every capture records
   both.
4. **Capture only** saves a fresh image and the displayed FEN for immediate
   training on all 64 squares, then
   projects the next position without opening Image Explorer. It does not
   advance on a failed save. **Capture and review** opens the saved record
   with the same training eligibility and without advancing.
5. Gameplay capture reuses the retained move frame and starts no second
   acquisition or settling cycle.
6. Doubtful squares are highlighted and unresolved labels contribute no loss.
7. Asset integrity, revisions, historical predictions, and persistent grouped
   partitions survive restart and explicit corruption tests.
8. Training capture rejects reversed checkerboard parity and insufficient
   contrast. The canonical image has a dark `a1` at bottom-left.
9. Editing capture properties preserves the image, original position, review,
   and source. Saving valid corrections records each changed field; invalid
   equipment selections save nothing.
10. **New position** projects the labels and calibrated grid in one action.
    No grid or labels remain during capture or after closing the collector.
11. The first position is projected on entry without a button click, after
    leaving gameplay. No collection frames are interpreted as game moves.

Offscreen tests cover sparse-position generation and capture, FEN preview,
keyboard navigation, right-click square edits and saved training exclusions,
property persistence, and the orientation check. A temporary ONNX artifact
with a `0.5` colour threshold was loaded and published successfully. Live
camera and projector verification remains a hardware check.

### 16.2 Board recognition

1. One model invocation returns correctly ordered 8x8 occupancy and colour
   probabilities from one current RGB input.
2. Occupancy and colour heads share a backbone but have separate spatially
   shared parameters.
3. Colour loss and output semantics are gated by ground-truth and recognized
   occupancy respectively.
4. Numerical release thresholds cover false-empty, false-occupied, colour
   accuracy/coverage, completely correct boards, setup breakdowns, and target
   hardware latency.
5. The adapter preserves existing gameplay uncertainty and failure semantics.
6. Only a successful test-model export and runtime inference publish a
   candidate; failure or cancellation leaves gameplay and prior candidates
   unchanged.
7. The test ignores obstruction state. It projects occupied squares in the
   predicted colour (White green, Black red) in calibrated physical orientation,
   using a distinct post-settle frame after both highlight colours are cleared.
   Empty squares are not highlighted, and closing clears the projection.

### 16.3 Obstruction recognition

1. Collection and inference use unmasked current-image evidence.
2. The model recognizes central and edge obstructions as well as hard
   negatives without identifying object type.
3. Numerical release thresholds cover false clear, false obstructed, stable
   clearing, setup breakdowns, and target hardware latency.
4. Missing, failed, or uncertain inference never becomes a confident clear
   result.

### 16.4 Replacement

1. The production application uses only the replacement model contracts.
2. No replaced dataset reader, model adapter, dual inference path, or
   compatibility shim remains.
3. Previous training assets and generated model artifacts have been deleted.
4. Existing move interpretation, projector behavior, clocks, and logical game
   state pass their directly affected regression checks.

## 17. Measurements still required

The following are measured implementation choices, not unresolved architecture:

1. final camera and lens required for genuine 1536x1536 canonical detail;
2. exact-board versus limited-margin recognition input;
3. custom versus adapted lightweight pretrained backbone;
4. obstruction input resolution and backbone;
5. CPU, DirectML, CUDA, and ONNX runtime latency on the target computer;
6. numerical model-promotion thresholds;
7. source-balancing weights and the final automatic gameplay interval.

The [geometric augmentation pilot](./board-recognition-geometric-augmentation-experiment.md)
compares the current Board Recognition model with and without mild jitter
without changing gameplay or promoting a model.
