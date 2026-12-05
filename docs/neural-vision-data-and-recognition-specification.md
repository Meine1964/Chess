# Neural Vision Data and Recognition Specification

**Version:** 0.23
**Status:** Data collection, review, DirectML training, authoritative Occupancy
AI, and non-authoritative Piece Colour AI diagnostics are implemented and
automated-test validated. Neural piece colour remains in shadow validation.
**Platform:** Python on Windows

## 1. Purpose

Define a decoupled vision-data foundation for:

- detecting whether a chess square contains a piece; and
- classifying an occupied square's piece as White or Black; and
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

Starting piece recording may use any physical position and
automatically enters Board setup / diagnostic mode. The previous application
mode is not restored automatically because arbitrary diagnostic relocations no
longer constitute a valid continuation of an Offline or Lichess game. The
first distinct stable Occupancy AI snapshot, and each later stable changed
snapshot, captures all 64 squares as unreviewed proposals. Stopping and
restarting establishes a new dataset session and proposal baseline. The
recording workflow does not require the retained logical piece map and does not
store move-derived labels.

Normal configured board illumination remains present during capture. Temporary
move-confirmation marks and calibration patterns are not training inputs.
Collection sessions may deliberately vary the configured board-illumination
percentage and ambient lighting, with both classes represented under every
condition.

A rejected or illegal physical observation discards only its pending,
unaccepted capture and preserves samples from earlier accepted positions.
Reset or reconciliation events may discard the affected unverified session.
The collector must not infer a verified checkpoint.

### 5.3 Labels and metadata

Primary labels are:

- `empty`
- `occupied`
- `unknown`

The review UI presents these as **1: not occupied**, **2: occupied**, and
**3: unknown**. `unknown` is a review/exclusion state rather than a model
class. Piece colour and piece type may remain audit metadata derived from the
accepted logical position but are not reviewer controls or occupancy-model
targets.

Piece review provides **Accept all displayed**. It atomically marks every
currently displayed, unreviewed, non-demo `empty` or `occupied` observation as
reviewed without changing its automatic label. Active date, label, and kind
filters define the scope. Unknown, hand, demo, already reviewed, and
filtered-out observations remain unchanged.

Required metadata includes session, capture time, physical square, orientation,
coverage, collection phase, setup identifier, and label provenance. Camera
geometry, projector state, configured board-illumination percentage, and
whether the sample belongs to the initial full-position snapshot are audit
metadata, not output labels.

### 5.4 Occupancy proof-of-concept model and test

The occupancy proof of concept uses the normalized 2 by 2 square crop plus its
validity mask as a four-channel input and produces an occupied probability.
Training, validation, and final test partitions are grouped by complete
collection session. The exported ONNX metadata records all three partitions,
the validation-selected threshold, class counts, metrics, dataset identity,
training device, seed, and model digest.

Occupancy training shall keep the complete forward and backward loss
calculation on DirectML. It uses the numerically stable, positive-class-weighted
binary cross-entropy identity
`(1-y) * softplus(logit) + positive_weight * y * softplus(-logit)`, averaged
over the batch. It shall not use `BCEWithLogitsLoss`, whose
`log_sigmoid_forward` operation falls back to the CPU on the pinned DirectML
backend.

**Occupancy AI live test** is a non-authoritative, checkable Diagnostics
action that works with every accepted piece position; it has no starting-
position or legal-game requirement. Enabling it requires normal board
illumination and a calibrated live frame and automatically enters Board setup
/ diagnostic mode so arbitrary physical arrangements are permitted. Enabling
the test performs one initial clean measurement. After that, the deterministic
board-edge hand gate replaces periodic refreshes as the only measurement
trigger. Confirmed hand entry immediately removes the previous result
projection and restores normal uniform board illumination. When that same gate
confirms departure, the application waits one clean second before inference.
During this interval it requires a camera frame received after departure.
Move/reference interpretation, deterministic occupancy, gameplay updates, and
every other projection path remain suppressed.

After the clean interval, the application requires a post-clear camera frame.
If the camera frame is stale, the test stops visibly. Otherwise it runs all 64
physical-square crops as one inference batch and displays the results as a
persistent overlay until the next confirmed hand entry.

The overlay is based only on the Occupancy AI prediction and never uses the
deterministic occupancy detector or accepted logical piece map as a reference.
Every probability is shown as a rounded 0–100 integer. A square classified as
occupied at the model threshold is filled white with black text. A square
classified as empty remains unfilled and shows only white text. The status bar
reports the predicted occupied count and active threshold. Because the live
test has no authoritative reference, it does not assess correctness and does
not collect hard examples automatically.

While a result remains displayed, **Correct Occupancy AI squares...** accepts
one or more case-insensitive algebraic square names separated by whitespace or
commas, for example `c4 f6, h2`. Each distinct valid square saves the crop from
the exact projection-free frame used for the displayed inference, not a newer
camera frame. The user correction is the inverse of the displayed binary
prediction and is stored immediately as a reviewed `occupied` or `empty`
training observation. Its metadata records the UI and physical square,
original prediction, probability, threshold, model digest, orientation,
geometry, and `user-correction` provenance. Invalid input, a missing displayed
result, or a persistence failure saves nothing and reports the error visibly.

Generation guards discard delayed captures after the action is disabled,
restarted, or interrupted by renewed hand entry. Hand entry and test shutdown
also invalidate the retained correction frame and disable the correction
action. The entry blackout and post-departure clean capture prevent the model
from observing projected results or a present hand.

### 5.5 Authoritative AI occupancy

The validated Occupancy AI artifact is the sole runtime source of square
occupancy in Board setup / diagnostic, Offline, and Lichess modes. The former
colour/feature empty-square detector shall not provide UI dots, initialization,
move deltas, starting-position recognition, reset verification, reconciliation,
or calibration empty-square selection, and shall not act as a fallback.
Reference-image tracking remains a separate geometric move-verification
mechanism; it is not an occupancy authority.

One AI observation evaluates all 64 physical-square crops from the same
projection-free frame. Runtime occupancy requires three observations and
two-way agreement per square. A square without agreement remains `unknown`;
an update containing an unknown square is provisional and cannot initialize or
change authoritative game state. Stable physical predictions are transformed
once into UI orientation and supply the normal occupancy dots and every
existing occupancy consumer.

The first stable snapshot establishes the current occupancy baseline. After
that, the board-edge hand gate suppresses occupancy inference while a hand is
present; confirmed departure resets transient AI observations and starts a new
stabilization window. A stable ordinary diagnostic relocation has exactly one
occupied-to-empty square and one empty-to-occupied square. Other deltas remain
ambiguous and do not mutate piece identities.

While Piece detection recording is active, each distinct stable AI snapshot
stores all 64 projection-free crops with the AI threshold result as an
**unreviewed proposal**. Proposal metadata records probability, threshold,
model digest, orientation, frame geometry, and physical/UI square. Proposals
are excluded from training until a user accepts or corrects them; the model
never trains automatically from its own unchecked output.

The current proof-of-concept artifact was trained on DirectML with 490
training, 166 validation, and 164 final-test observations from disjoint
sessions. Its validation-selected threshold is 36.69%. The untouched test
partition measured 92.07% balanced accuracy, 4.88% false-occupied rate, and
10.98% false-empty rate.

### 5.6 Piece-colour AI

Piece colour is a separate binary neural model, not an additional output of
the occupancy model. The occupancy model remains the sole authority for
whether a square is occupied. Only stable AI-occupied square crops are passed
to the colour model, which returns a White probability and classifies each as
`white`, `black`, or `uncertain`. A configurable symmetric confidence boundary
around 50% produces `uncertain`; low-confidence colour must never change
occupancy or be forced into either colour.

Training uses only reviewed, non-demo occupancy observations whose current
label is `occupied` and whose reviewed metadata explicitly identifies
`piece_colour` as `white` or `black`. Splits are grouped by capture session,
and every training, validation, and test split contains both colours. The
model uses the same normalized BGR-plus-validity-mask crop contract as
Occupancy AI, but has its own ONNX artifact, digest, metadata, thresholds,
metrics, and retraining lifecycle.

The Occupancy AI live test loads both models. It continues to show occupancy
for all 64 squares and additionally shows White/Black probability and colour
on AI-occupied squares. Colour inference and projection use the same retained
projection-free frame as occupancy inference. If the colour artifact is
missing or invalid, enabling the live test fails visibly rather than silently
using the reference-based classifier.

**Correct Piece Colour AI squares...** accepts explicit White and Black square
lists. Each correction stores the retained crop as a reviewed occupied sample
with reviewer-provided `piece_colour`, original colour probability and
prediction, model threshold and digest, physical/UI square, orientation, and
geometry. A square cannot be submitted as both colours. Corrections are
invalidated with the retained live result on hand entry or shutdown.

The existing reference-based piece-colour classifier remains authoritative
for gameplay and reconciliation during shadow validation. The neural colour
model shall not replace it until held-out metrics and live reviewed
corrections demonstrate adequate accuracy and coverage.

The initial validated artifact was trained for 40 epochs from 494 reviewed
occupied crops grouped by 14 capture sessions per colour. Its validation split
achieved 97.96% balanced accuracy at 100% coverage; its independent test split
achieved 100% balanced accuracy and coverage. Training uses a DirectML-safe
Adam-equivalent update expressed with multiplication, addition, square root,
and division rather than PyTorch Adam's unsupported `lerp` operation.

### 5.7 In-app occupancy retraining

**Diagnostics > Retrain Occupancy AI...** starts the repository occupancy
trainer with the application's current Python interpreter and repository root.
Training runs in a separate process so camera and UI event processing remain
responsive. A modeless progress window retains the complete combined trainer
output and reports start, successful completion, process errors, and nonzero
exit status explicitly.

Retraining is rejected while vision collection, the Occupancy AI live test, or
another retraining process is active. Only reviewed `empty` and `occupied`
piece samples are consumed; unreviewed hard examples remain excluded. The
trainer continues to use session-grouped partitions and atomic temporary-file
export, so a failed or cancelled run cannot replace the last valid ONNX model
and metadata. A successfully exported model is loaded the next time the live
test is enabled; the application need not restart. Closing the application
cancels an active trainer process without treating it as successful.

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

The dialog persists every visible user choice through the application's
settings and restores it on the next application start: collection target,
per-detection-type quota, review target, date filter, and label filter.
Persistence never restarts collection; collection remains off at every
application start. Invalid or unwritable saved dialog settings are reported
visibly and reset to validated defaults.

The user can:

- collect Hand detection, Piece detection, or both;
- set one quota;
- start or stop recording with one toggle button;
- select the Hand detection or Piece detection dataset;
- filter by **Today / All dates**;
- filter by **Unlabelled / Edge cases / All labels**;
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

The proof-of-concept model is a compact four-channel convolutional classifier:
three colour channels plus the exact validity mask, resized to 128 by 128.
Training uses reviewed schema-3 hand observations only. Sessions, rather than
individual adjacent frames, are assigned wholly to training or validation.
The trainer reports class counts, precision, recall, false-clear rate,
false-block rate, balanced accuracy, and the selected crossing threshold.

On this Windows/Intel-GPU setup, training shall require the DirectML device from
the pinned `torch-directml` training dependencies. It shall fail explicitly
rather than silently train on the CPU. The exported runtime artifact is ONNX so
normal application inference uses the existing OpenCV DNN runtime and does not
depend on PyTorch or DirectML.

The model artifact and adjacent JSON metadata are stored under `models/`. The
metadata records dataset identity, session split, class counts, input contract,
training device, metrics, threshold, and edge-case interval. A model whose
metadata does not match the runtime input contract is rejected.

The neural model remains non-authoritative until offline replay and shadow-mode
evaluation satisfy the acceptance criteria. The existing deterministic gate
continues to own gameplay behavior during collection and evaluation.

### 10.3 Hand AI percentage test

**Diagnostics > Hand AI percentage test** is a checkable, non-authoritative
mode. Enabling it loads the validated ONNX artifact and evaluates the latest
verified camera/grid observation at a bounded cadence. The current crossing
probability, rounded to the nearest whole percentage from 0 through 100, is
projected in the middle of the board and shown with the model threshold in the
status bar. The projected number is red when the probability is at or above the
active diagnostic threshold and white below it. The proof-of-concept diagnostic
threshold is 30%. The model artifact retains its training-selected threshold and
metrics for reproducibility; the diagnostic threshold shall be recalculated
after representative live sessions have been labelled.

Disabling the mode stops inference and removes the projected percentage.
Missing, invalid, or incompatible model artifacts prevent activation and report
the exact error. The mode never blocks move detection, changes the deterministic
hand gate, or changes gameplay state.

When ordinary hand recording is active at the same time, each timed training
sample records the model probability. Samples whose probability lies in the
metadata-defined uncertainty interval around the active diagnostic threshold are marked
`edge_case_candidate`. This provides a reviewable stream of hands just above,
barely crossing, or visually ambiguous at the board edge without inventing
labels. The **Edge cases** filter isolates these observations; the reviewer
remains responsible for assigning `clear` or `crossing`.

#### Validated proof-of-concept artifact

The current `models/hand-detection.onnx` artifact was trained with:

```powershell
.venv\Scripts\python.exe -m scripts.train_hand_detector
```

The pinned DirectML device executed the convolutional training workload on the
Intel Iris Xe GPU. PyTorch DirectML explicitly reported one unsupported scalar
loss operation falling back to CPU; the trainer did not fall back to training
the model on the CPU. The reproducibility metadata records this run as 393
training and 102 whole-session validation observations (495 total), with 164/229
clear/crossing training and 43/59 validation examples.

At the safety-oriented threshold selected for at least 90% crossing recall,
held-out metrics are:

- precision: 87.5%;
- recall: 94.9%;
- false-clear rate: 5.1%;
- false-block rate: 18.6%; and
- balanced accuracy: 88.2%.

OpenCV ONNX inference reproduced those metrics and averaged about 1.2 ms per
image on the development machine. This proves the training/export/runtime
pipeline, not production generalization: all observations came from one setup
and a short collection period. The model remains beep-test-only.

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
- Missing or corrupt JPEG/PNG asset: disable review of that sample and show the
  error.
- Invalid label combination: reject atomically and retain prior values.
- Orientation unknown: display it explicitly; do not guess.
- Model unavailable, slow, or inconclusive: retain deterministic behavior and
  report the neural result as unavailable during evaluation.
- GPU training device unavailable: abort training; never claim CPU training
  satisfied a GPU request.

## 13. Validation

Focused automated tests must cover:

- normalized geometry, orientation, masks, and edge coverage;
- current-only hand role validation;
- transition deduplication and stillness-release provenance;
- fixed date-grouped JPEG/PNG storage, hashing, corruption detection, and
  cleanup;
- quota and transaction rollback behavior;
- review, filtering, latest-image selection, discard, and manifest export;
- absence of hand reference-image controls and targets;
- menu integration and collection defaulting to off; and
- gameplay isolation.
- session-grouped training splits and metric calculations;
- strict model metadata/input validation;
- a whole-number projected percentage during the Hand AI percentage test; and
- uncertainty metadata on simultaneously recorded edge-case candidates.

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
- current-only timed and transition-assisted hand collection;
- DirectML GPU proof-of-concept training and ONNX export;
- non-authoritative hand-AI percentage projection and edge-case candidate metadata;
- embedded filtered review with latest-image selection;
- persistent corrections, deletion, manifests, integrity checks, and quotas;
- recorded-image demonstration generation; and
- hardware-free automated coverage.

Pending:

- broader people, sleeve, lighting, board, and camera diversity;
- an independently collected held-out test dataset;
- live-hardware beep and edge-case-collection acceptance;
- authoritative shadow-mode evaluation;
- guarded neural assistance; and
- live hardware acceptance.
