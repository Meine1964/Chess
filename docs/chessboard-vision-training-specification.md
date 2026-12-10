# Whole-Board Vision Data, Training, and Recognition Specification

**Version:** 3.0 draft
**Status:** Authoritative target design; implementation pending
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
- `h1` is the bottom-right board square.

The same mapping applies to labels, review, model outputs, metrics, and error
annotations.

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
2. Generate and display the requested arrangement.
3. Let the user arrange the pieces.
4. Accept **OK** only as a signal that arrangement is complete.
5. Remove board instructions and complete normal fresh-frame settling.
6. Capture one unobstructed canonical image.
7. Display the captured image beside the requested board.
8. Let the user correct the FEN piece placement.
9. Require explicit confirmation of image/label agreement.
10. Atomically save the verified capture.

Pressing **OK** does not itself verify the label. The requested and corrected
piece placements are both retained. Cancellation preserves earlier committed
records but saves no unfinished arrangement.

### 7.2 Initial generation strategy

The first generator uses a simple coverage score. It shall:

- balance empty, White, and Black observations by square;
- distribute available piece types across locations;
- vary adjacent empty, same-colour, and opposite-colour configurations;
- vary near/far occlusion relationships in the physical camera direction;
- include central and perimeter squares;
- avoid exact and near-duplicate arrangements; and
- use reduced rearrangement effort as a secondary tie-breaker.

Positions need not be legal chess positions. Sophisticated optimization and
active learning are deferred.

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

The Image Explorer presents flagged squares first. A reviewer may confirm or
correct each square, leave it unresolved, or reject the capture. The 64-value
training mask allows confirmed and otherwise trusted squares to train while
unresolved squares contribute no loss. Correcting a square updates the FEN
piece placement and audit history.

### 7.5 Error and representative capture

A verified gameplay inference error stores the complete canonical image,
corrected FEN piece placement, model artifact, all probabilities, and error
squares. Periodic ordinary gameplay and generated records remain necessary so
the dataset does not become composed only of failures.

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

## 8. Image Explorer

**Tools > Image Explorer...** opens board-recognition or obstruction records
without requiring live camera or projector access.

For board recognition it shows:

- a board rendered from the stored FEN piece placement;
- the complete canonical camera image in the same orientation;
- corresponding square selection and zoom;
- doubtful and erroneous square highlights;
- requested and current piece placements;
- verification and training-mask state;
- capture source, session, equipment, camera, geometry, illumination, model
  predictions, notes, and revision history.

For obstruction records it shows the complete image, label, probability,
threshold, provenance, and revision history.

Default mode is read-only. Explicit **Edit**, **Save**, and **Cancel** controls
protect changes. Navigation warns before discarding unsaved edits. Missing or
corrupt images show the exact error rather than a success-shaped placeholder.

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

Obstruction AI controls whether board recognition is safe only after
independent held-out evaluation meets the false-clear, false-obstructed, and
latency thresholds. A failure, unavailable artifact, or uncertain result is
not reported as confidently clear.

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

Training may use DirectML, CUDA, or another measured accelerator. Production
artifacts are backend-neutral where practical, initially ONNX. Runtime remains
capable of measured CPU inference. Missing acceleration fails explicitly when
a training command requires it; no run silently claims a different device.

Candidate artifacts are written atomically and never replace production files
until validation, metadata compatibility, and ONNX inference checks pass.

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
- projector feedback and blackout settling remain owned by their current
  specifications;
- automatic gameplay collection reuses the retained accepted-move frame;
- delayed results are generation guarded and discarded after renewed
  obstruction, activity, reset, mode change, or shutdown.

Errors are explicit. Missing, invalid, slow, or incompatible models do not
produce empty boards, clear-obstruction decisions, or success-shaped defaults.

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

## 15. Implementation sequence

1. Implement common 12x12 rectification, coverage validation, and image
   integrity.
2. Implement separate board and piece-set registries.
3. Implement board/obstruction databases and Image Explorer.
4. Implement generated-position collection and FEN confirmation.
5. Integrate periodic gameplay persistence using the retained accepted-move
   frame and focused doubtful-square review.
6. Train and evaluate the spatial two-head board-recognition CNN.
7. Train and evaluate the replacement Obstruction AI.
8. Integrate both through narrow adapters while preserving existing gameplay
   and projector behavior.
9. Validate on target hardware, promote the replacement, and remove obsolete
    implementation surfaces.

## 16. Acceptance criteria

### 16.1 Data foundation

1. Every stored source image is a complete, unmasked, canonical 12x12 RGB
   observation in White-player orientation.
2. The central board maps exactly from `a8` at top-left to `h1` at bottom-right.
3. Board and piece-set identities are independent and every capture records
   both.
4. Generated captures require image/FEN confirmation; pressing **OK** alone
   never verifies a label.
5. Gameplay capture reuses the retained move frame and starts no second
   acquisition or settling cycle.
6. Doubtful squares are highlighted and unresolved labels contribute no loss.
7. Asset integrity, revisions, historical predictions, and persistent grouped
   partitions survive restart and explicit corruption tests.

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
