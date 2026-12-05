# Neural Vision Data and Recognition Specification

**Version:** 0.21
**Status:** Data collection and review implemented and automated-test validated.
Neural training, inference, and gameplay authority remain pending.
**Platform:** Python on Windows

## 1. Purpose

Define a decoupled vision-data foundation for:

- detecting whether a chess square contains a piece; and
- detecting whether a hand or arm crosses the board boundary.

Collection, review, training, inference, and gameplay authority are separate
concerns. The implemented collector records training candidates only and cannot
change calibration, move acceptance, projection, or game state.

## 2. Authoritative State and Safety Boundaries

- The calibrated camera grid is the authoritative geometric input.
- Accepted logical positions are the source of automatic piece labels.
- The deterministic board-edge hand gate may propose weak hand labels, but
  those proposals are not neural ground truth.
- Collection is off at every application start and begins only through
  **Tools > Vision data...**.
- Opening the vision-data window never starts calibration or collection.
- Collection and PNG encoding run on bounded background writers. Overflow,
  storage errors, invalid geometry, or inadequate image coverage pause the
  affected collector visibly instead of delaying gameplay.
- Review can open an existing dataset without camera or projector access.
- No collected image is uploaded.
- Demonstration examples are marked as such and excluded from normal training
  selection.

## 3. Fixed Dataset Locations

The application uses exactly two workspace-relative task directories:

```text
vision-data/
  hand-detection/
    vision.sqlite3
    YYYY-MM-DD/
      <sample-id>-current.jpg
      <sample-id>-current_valid.png
  piece-detection/
    vision.sqlite3
    YYYY-MM-DD/
      <sample-id>-crop.jpg
      <sample-id>-valid.png
```

The UI has no folder or collection-phase selector. Each SQLite database stores
the transactional index, labels, metadata, revisions, content hashes, byte
sizes, and relative asset paths. Image bytes are not stored in SQLite.

Colour assets use JPEG quality 95; validity masks use lossless PNG. Hand colour
images are resized to 512 by 512 before persistence, with masks resized by
nearest-neighbour interpolation to preserve exact validity values. Piece crops
retain their normalized crop dimensions. Existing indexed PNG colour assets
are unsupported; datasets use this format without a legacy compatibility path.

Exact duplicate assets may share one content-addressed path. Deleting a
sample removes an asset only when no remaining sample references it.
`vision-data/` is ignored by Git and is not subject to diagnostic retention
cleanup.

## 4. Normalized Camera View

### 4.1 Geometry

The shared normalized view is a 12 by 12 square canvas:

- the physical 8 by 8 board occupies normalized coordinates 2 through 10;
- two square-widths of context are retained outside every board edge;
- unavailable source pixels are represented by a separate validity mask;
- image pixels are never silently invented to indicate valid coverage.

All normalization uses the calibrated 9 by 9 camera grid and perspective
mapping. Orientation metadata records how to display White at the bottom
without changing stored pixels or physical square identities.

### 4.2 Coverage

Piece crops require at least 99% valid pixels.

Hand examples use the board-edge ring consisting of one square-width inside
the boundary and two square-widths outside it. The central 6 by 6 board region
is masked because it is not a hand-model input. Every evaluated edge requires
at least 99% valid pixels. Insufficient edge coverage pauses hand collection
with an explicit error.

## 5. Piece-Detection Examples

### 5.1 Assets

Each sample contains:

- `crop`: a normalized 2 by 2 square image centred on one physical square; and
- `valid`: the corresponding validity mask.

The target square is the central half of the crop. Review previews outline it
in yellow.

### 5.2 Capture

After an accepted move, collect only destination squares whose accepted piece
differs from the prior logical position. Do not store emptied source squares,
unchanged squares, or automatic 64-square snapshots.

Correction, reset, or reconciliation events discard affected unverified
session samples. The collector must not infer a verified checkpoint.

### 5.3 Labels and metadata

Primary labels are:

- `empty`
- `occupied`
- `unknown`

Piece colour is `white`, `black`, `none`, or `unknown`. Piece type is
`king`, `queen`, `rook`, `bishop`, `knight`, `pawn`, `none`, or `unknown`.
These fields must remain internally consistent and save atomically.

Required metadata includes session, capture time, physical square, orientation,
coverage, collection phase, setup identifier, and label provenance. Camera
geometry and projector state are audit metadata, not output labels.

## 6. Hand-Detection Examples

### 6.1 Current-image-only contract

Each hand sample contains exactly:

- `current`: a 512 by 512 JPEG-quality normalized board-edge ring from the
  observed frame; and
- `current_valid`: its validity mask.

No reference image, paired image, reference-validity label, shared-reference
identity, or comparison target is part of hand storage, review, manifests, or
the model contract. Unexpected image roles are rejected rather than ignored.

This contract intentionally trains the model to classify the current
observation from its visible content. The deterministic runtime gate may keep
private state for its existing algorithm, but that state is not training data
and does not affect the neural input schema.

### 6.2 Labels

Primary labels are:

- `clear`: no hand or arm crosses the board boundary;
- `crossing`: a hand or arm crosses the boundary; and
- `unknown`: evidence is uncertain or awaits review.

Automatic gate-transition labels are weak proposals. A stillness timeout is
stored as `unknown` with explicit provenance. Reviewer edits make the selected
current-image label eligible for training while preserving the original label
and revision history.

### 6.3 Capture efficiency

The live collector stores one unlabelled current image immediately when hand
recording starts and then one unlabelled image per second while recording
remains active. Timed capture does not depend on the deterministic gate having
a reference or detecting a transition. Gate transitions may additionally
provide weak proposed labels; repeated observations with the same gate state
remain deduplicated. Each retained sample records orientation, edge coverage,
capture time, collection phase, setup identifier, projector state, and label
provenance.

An initial useful target is about 2,000 reviewed observations, balanced near
1,000 `clear` and 1,000 `crossing` examples. A broader robust dataset should
contain roughly 5,000 to 10,000 diverse reviewed observations across people,
sleeves, entry edges, lighting, boards, camera placements, and hard negatives.
Splits must be grouped by recording session or setup to avoid near-duplicate
leakage.

## 7. Storage Integrity

- Dataset schema version 3 stores external asset paths and SHA-256 hashes.
- Assets are written to temporary files and atomically renamed before database
  commit.
- If the database transaction fails, newly created unreferenced PNGs are
  removed.
- Reading verifies the file size, hash, and decodability. Missing or corrupt
  assets fail explicitly.
- Quota accounting includes visible asset bytes and active SQLite pages.
- Collection errors pause the relevant writer and are surfaced to the user.
- Deletion intent needed for correction handling is journaled locally and
  replayed before further collection.
- Stopping or shutting down discards unprocessed captures rather than blocking
  gameplay to flush them.

## 8. Review Workflow

**Tools > Vision data...** is one modeless collection and labelling window.
Labelling is embedded; it does not open a second review popup.

The user can:

- collect Hand detection, Piece detection, or both;
- set one quota;
- start or stop recording with one toggle button;
- select the Hand detection or Piece detection dataset;
- filter by **Today / All dates**;
- filter by **Unlabelled / All labels**;
- inspect the latest matching image by default;
- label with numbered dropdown choices or shortcuts 1, 2, and 3;
- drag a horizontal picture-position scrollbar directly below the image;
- jump to the first matching picture with **First**;
- navigate with Previous/Next or Left/Right without wrapping;
- discard the current observation with Delete; and
- export a manifest.

Hand review shows only **Current observation** and **Current obstruction**.
There is no second image panel or secondary validity control. Piece review also
shows piece colour, piece type, square colour, and location corrections.

The dataset, date, and label-state filters appear next to each other without a
separate "Label:" caption. The single toggle says **Start recording** while inactive and changes to a
prominently coloured **Stop recording** button while active. No separate
recording-state label duplicates the button state.

The three primary choices are displayed as `1: <label>`, `2: <label>`, and
`3: <label>`. For hand observations these are **1: clear**, **2: crossed**, and
**3: unknown**. The numbers are UI shortcuts only; storage and model manifests
retain the semantic labels `clear`, `crossing`, and `unknown`.

Dropdown label changes save immediately without advancing. Pressing 1, 2, or 3
saves the corresponding label and immediately displays the next matching image.
At a filtered-list boundary, the newly labelled image disappears naturally
when it no longer matches **Unlabelled**; with **All labels**, navigation stops
at the final image rather than wrapping. Failed writes restore stored values
and show the error. Technical metadata is available through a separate
read-only **Technical details...** view. Review never changes source pixels.

## 9. Manifest and Training Selection

Manifest rows identify the sample, schema version, kind, current label,
reviewed state, session, metadata, external assets, and training targets.

Hand rows expose only:

```json
{"current_obstruction": true}
```

for eligible reviewed or independently labelled `clear`/`crossing` examples.
Unknown, discarded, corrupt, and demonstration examples are excluded from
default training selection.

Piece rows expose their supported occupancy and piece-recognition targets.
Training snapshots must retain dataset identity and sample identifiers so a
model can be reproduced and deletion requests can be traced.

## 10. Model Contracts

### 10.1 Piece model

The initial piece model consumes a 2 by 2 normalized crop plus validity mask
and predicts occupancy. Piece colour and piece type are optional later heads;
their addition does not change current gameplay authority.

### 10.2 Hand model

The hand model consumes one current board-edge ring plus its validity mask and
predicts probabilities for `clear` and `crossing`, with an inconclusive result
when confidence is insufficient.

The initial candidate architecture is a small image encoder such as
MobileNetV3-Small. Start at 384 by 384 and compare 512 by 512 only if boundary
detail is measurably lost. Architecture choice must follow recorded
cross-validation rather than preference.

The neural model remains non-authoritative until offline replay and shadow-mode
evaluation satisfy the acceptance criteria. The existing deterministic gate
continues to own gameplay behavior during collection and evaluation.

## 11. Training and Evaluation

- Split by session/setup before augmentation.
- Preserve class balance and report class counts by split.
- Do not place adjacent frames or exact duplicates in different splits.
- Augmentation may vary brightness, contrast, blur, noise, and modest geometry
  while preserving masks and labels.
- Do not create synthetic hands as substitutes for real evaluation examples.
- Report precision, recall, false-clear rate, false-block rate, calibration,
  and latency for the hand model.
- Report occupancy precision/recall and piece-head metrics independently.
- Evaluate by setup and by person/sleeve condition, not only pooled samples.
- Keep an untouched held-out test split for release decisions.

## 12. Failure Handling

- Invalid grid or normalization geometry: reject the capture.
- Inadequate validity coverage: pause the affected collector.
- Queue overflow: pause and report; never block gameplay.
- Storage or transaction failure: roll back the sample and remove orphaned new
  assets.
- Missing or corrupt PNG: disable review of that sample and show the error.
- Invalid label combination: reject atomically and retain prior values.
- Orientation unknown: display it explicitly; do not guess.
- Model unavailable, slow, or inconclusive: retain deterministic behavior and
  report the neural result as unavailable during evaluation.

## 13. Validation

Focused automated tests must cover:

- normalized geometry, orientation, masks, and edge coverage;
- current-only hand role validation;
- transition deduplication and stillness-release provenance;
- fixed date-grouped PNG storage, hashing, corruption detection, and cleanup;
- quota and transaction rollback behavior;
- review, filtering, latest-image selection, discard, and manifest export;
- absence of hand reference-image controls and targets;
- menu integration and collection defaulting to off; and
- gameplay isolation.

Hardware-free tests do not establish live camera, projector, external-drive
throughput, or real-time acceptance. Those checks remain required on the
target setup.

## 14. Acceptance Criteria

The data foundation is accepted when:

1. The fixed hand and piece directories are created without folder selection.
2. Colour images are visible as date-grouped JPEGs, validity masks as PNGs,
   and SQLite contains no image BLOBs.
3. Collection is opt-in, asynchronous, bounded, and gameplay-independent.
4. Every hand sample has only `current` and `current_valid`.
5. Hand review shows one current image and one obstruction label.
6. Repeated unchanged hand states are not stored.
7. Invalid, corrupt, unknown, and demonstration samples are excluded correctly.
8. Label revisions, deletion, quotas, and manifest export are persistent and
   tested.
9. One coloured recording toggle reflects the active collection state without
   a duplicate status label.
10. Number shortcuts save semantic labels and advance without wrapping.
11. Hand recording stores an initial image and continues at one image per
    second even when the deterministic gate produces no transitions.

A hand model may become a candidate for guarded runtime assistance only after:

1. session-grouped held-out evaluation meets agreed false-clear and false-block
   limits;
2. recorded replay proves deterministic gameplay behavior is unchanged while
   shadow inference is enabled;
3. latency and queue bounds are met on target hardware; and
4. failures and inconclusive results safely defer to deterministic behavior.

## 15. Implementation Status

Implemented:

- shared normalized 12 by 12 view;
- fixed task directories and date-grouped external JPEG/PNG storage;
- opt-in bounded collection writers;
- accepted-destination piece collection;
- current-only transition-based hand collection;
- embedded filtered review with latest-image selection;
- persistent corrections, deletion, manifests, integrity checks, and quotas;
- recorded-image demonstration generation; and
- hardware-free automated coverage.

Pending:

- dataset curation and session-grouped split tooling;
- neural training entry points;
- offline evaluation reports;
- shadow inference;
- guarded neural assistance; and
- live hardware acceptance.
