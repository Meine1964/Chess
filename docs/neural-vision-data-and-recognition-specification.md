# Neural Vision Data and Recognition Specification

**Version:** 0.24
**Status:** Data collection, review, DirectML training, authoritative Occupancy
AI, and authoritative Piece Colour AI diagnostics, gameplay verification, and
reconciliation are implemented and automated-test validated.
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

Starting piece recording preserves the active game mode and requires the
retained logical position and reference-move tracker used by normal gameplay.
It disables the conflicting Occupancy AI live test, because that diagnostic
pauses alignment monitoring and reference-move tracking. After a clean
black-board frame is available, recording measures visible light/dark square
brightness to determine the camera-grid parity. For even parity it asks
whether White is at the bottom (0°) or top (180°); for odd parity it asks
whether White is at the left (90°) or right (270°) of the camera view. These
directions describe the mapping from the logical board to calibrated camera
grid indices, not whether the physical board is conventionally oriented for
the players. Square colours come from the measured physical parity and never
from piece placement. Cancelling the orientation choice or insufficient
square contrast leaves recording off with an explicit status. All four
quarter-turn mappings are supported. The selected orientation is persisted
and the move-reference frame is rebuilt before collection starts.

Recording starts without saving the current position. Each later accepted
ordinary relocation saves only its vacated source and occupied destination as
move-derived weak labels.

An independent **Interesting piece candidates** collection target bootstraps
boards for which accepted-move detection is unreliable. It never submits an
initial batch and never depends on move acceptance. The board-edge hand gate
arms the collector on confirmed hand entry. One second after confirmed
departure, using a fresh clean black-board frame, the collector reevaluates all
64 squares and retains at most eight.

Candidate priority combines three normalized signals: visual change since the
previous hand cycle, uncertainty from Occupancy AI and Piece Colour AI, and
visual novelty relative to candidates already retained in the current
collection session. Near-identical candidates are suppressed. The current
frame becomes the comparison baseline even when no candidate is retained.
Candidate inference probabilities and ranking components are provenance only:
the stored occupancy and piece-colour labels are `unknown`, unreviewed, and
excluded from training until a reviewer supplies the labels. Candidate
collection uses the same verified square-colour parity and four-way
camera-grid orientation workflow as accepted-move collection.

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
metadata, not output labels. Accepted-move captures, interesting-square
candidates, and Occupancy or Piece Colour live-AI corrections all record the
configured board-illumination percentage from the frame they retain.

### 5.4 Occupancy proof-of-concept model and test

The occupancy proof of concept uses the normalized 2 by 2 square crop plus its
validity mask as a four-channel input and produces an occupied probability.
The dataset persistently identifies a fixed historical validation benchmark
made from complete recording sessions on the oldest eligible capture day.
Every other eligible sample is training data, including all newly collected
and corrected observations from the current setup. The exported ONNX metadata
records the fixed validation sample IDs and sessions, class counts, metrics,
dataset identity, training device, seed, and model digest.

Historical benchmark selection is deterministic and bounded as the number of collection
sessions grows. It uses a capped beam of aggregate sample/class counts rather
than enumerating every session subset. Adding collection sessions must not
cause exponential startup time.

Occupancy training shall keep the complete forward and backward loss
calculation on DirectML. It uses the numerically stable, positive-class-weighted
binary cross-entropy identity
`(1-y) * softplus(logit) + positive_weight * y * softplus(-logit)`, averaged
over the batch. It shall not use `BCEWithLogitsLoss`, whose
`log_sigmoid_forward` operation falls back to the CPU on the pinned DirectML
backend.

The occupancy trainer validates, decodes, and prepares each selected crop once
before training, reports loading progress, and retains the prepared CPU tensors
in memory for reuse across all epochs. Epochs must not reopen SQLite or
reread, rehash, and decode image assets. Random flips and brightness
augmentation remain per-epoch operations on the cached tensors. Occupancy
training uses the same DirectML-safe Adam-equivalent update as Piece Colour AI
rather than PyTorch Adam's unsupported `lerp` operation.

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
persistent overlay until the next confirmed hand entry. While that result is
displayed, the Physical board's occupancy markers shall show the same predicted
occupied squares after physical-to-UI orientation mapping. Clearing or
disabling the live result restores the accepted logical position's occupancy
markers and pieces. During the preview, accepted piece icons remain only on
squares that are still predicted occupied; newly occupied squares remain
type-unknown dots. An exact standard starting occupancy may show the standard
starting pieces as a non-authoritative preview. The preview never changes
accepted pieces or game state.

The same Piece Colour AI artifact is the sole runtime White/Black classifier
for gameplay move verification and physical reconciliation. Runtime colour
inference uses the same normalized two-square crops as the diagnostic. Stable
Occupancy AI determines which squares are empty; Piece Colour AI runs as one
batch only for occupied squares whose colour is needed. The legacy
reference-feature colour classifier is not a fallback.

The overlay is based only on the Occupancy AI prediction and never uses the
deterministic occupancy detector or accepted logical piece map as a reference.
Every probability is shown as a rounded 0–100 integer. A square classified as
occupied at the model threshold is filled white with black text. A square
classified as empty remains unfilled and shows only white text. The status bar
reports the predicted occupied count and active threshold. Because the live
test has no authoritative reference, it does not assess correctness and does
not collect hard examples automatically.

While a live-test result remains displayed, or while a stable authoritative
occupancy result remains current during Board setup, Offline, or Lichess
gameplay, **Correct Occupancy AI squares...** accepts one or more
case-insensitive algebraic square names separated by whitespace or commas, for
example `c4 f6, h2`. Each distinct valid square saves the crop from the exact
projection-free frame used for that inference, not a newer camera frame. For a
stabilized gameplay result, the stored original prediction is the stabilized
multi-observation label while the probability remains the value from the saved
frame.

The user correction is the inverse of that binary prediction and is stored as
an unreviewed correction candidate with a proposed `occupied` or `empty` label.
It remains excluded from training until confirmed in Vision Data. Its metadata
records the UI and physical square, original prediction, probability,
threshold, model digest, orientation, geometry, and `user-correction`
provenance. Reporting a correction supplies training evidence only; it does not
override the current occupancy result or mutate game state. Invalid input, a
missing current result, or a persistence failure saves nothing and reports the
error visibly.

Generation guards discard delayed live-test captures after the action is
disabled, restarted, or interrupted by renewed hand entry. Hand entry, an
unsafe gameplay observation state, and live-test shutdown invalidate the
retained correction frame and disable the correction action. The entry blackout
and post-departure clean capture prevent the model from observing projected
results or a present hand.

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

After gameplay initialization, reference-image tracking is the continuous move
trigger and does not wait for a 64-square AI observation. Full-board Occupancy
AI runs on demand after accepted moves to refresh correction evidence, and
when newly pending castling or ambiguous multi-square evidence needs
authoritative occupancy. Initialization, reset verification, reconciliation,
restoration, and diagnostic mode continue to run full-board observations
directly.

Automatic starting-position reset additionally requests one three-observation
full-board cycle after ten consecutive unchanged gameplay ticks when the
logical Offline game is not already at its initial state. A non-starting result
returns to reference-first tracking for another ten ticks; it does not enable
continuous inference.

The first stable snapshot establishes the current occupancy baseline. After
that, the board-edge hand gate suppresses occupancy inference while a hand is
present; confirmed departure resets transient AI observations and starts a new
stabilization window. A stable ordinary diagnostic relocation has exactly one
occupied-to-empty square and one empty-to-occupied square. Other deltas remain
ambiguous and do not mutate piece identities.

Piece detection recording retains the original move-driven workflow. Starting
recording does not save the initial position and does not change the active
game mode. It disables Occupancy AI live test when necessary so the normal
reference-move tracker can observe relocations. It then verifies visible
square-colour parity, obtains the matching bottom/top or left/right White-side
choice, and rebuilds the move reference. After an accepted ordinary relocation
from a known logical position, it stores only the vacated source crop as
`empty` and the occupied destination crop with the moved piece's logical
colour and type.
Square colour is derived from the verified physical parity. The accepted
post-move black-board frame and current orientation provide the images.

Submission-based Lichess moves retain their pre-submission frame until server
acceptance; rejection discards that pending capture. Captures, castling,
promotion, compound changes, and ambiguous deltas do not satisfy the original
one-source/one-destination recording contract and save no piece samples.
Continuous AI occupancy inference and threshold flicker never submit training
data. Move-derived samples remain weak labels requiring review before training.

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
lists. Each correction stores the retained crop as an unreviewed occupied
candidate with the proposed `piece_colour`, original colour probability and
prediction, model threshold and digest, physical/UI square, orientation, and
geometry. It remains excluded from training until confirmed in Vision Data. A
square cannot be submitted as both colours. Corrections are invalidated with
the retained live result on hand entry or shutdown.

Piece Colour AI is authoritative for gameplay and reconciliation. Occupancy AI
supplies empty/occupied state before colour inference, and the deterministic
reference-feature classifier has been removed. Missing, invalid, or uncertain
neural colour evidence must remain visible as an error or uncertain result; it
must not select a deterministic fallback.

The initial validated artifact was trained for 40 epochs from 494 reviewed
occupied crops grouped by 14 capture sessions per colour. Its validation split
achieved 97.96% balanced accuracy at 100% coverage; its independent test split
achieved 100% balanced accuracy and coverage. Training uses a DirectML-safe
Adam-equivalent update expressed with multiplication, addition, square root,
and division rather than PyTorch Adam's unsupported `lerp` operation.

Runtime migration is complete. The neural helper rotates UI squares into
physical camera coordinates, batches only Occupancy AI-confirmed occupied
squares, and returns `empty` from occupancy rather than colour inference. Its
orientation, batching, missing-occupancy, gameplay, matcher, and reconciliation
contracts are automated-test validated; the repository quality gate passes
with 731 tests. Live camera performance and accuracy remain subject to the
hardware-validation limitation in section 10.

### 5.7 In-app occupancy retraining

**Diagnostics > Retrain Occupancy AI...** starts the repository occupancy
trainer with the application's current Python interpreter and repository root.
Training runs in a separate process so camera and UI event processing remain
responsive. A modeless progress window retains the complete combined trainer
output and reports start, successful completion, process errors, and nonzero
exit status explicitly.

Output begins before dataset loading and reports the eligible sample count,
fixed historical validation assignment, adaptive split counts, deployed-model
benchmark, prepared-sample progress, DirectML initialization, each epoch with
elapsed time and loss, validation, promotion decision, and export. Output is
flushed immediately so the progress window never appears blank while work is
active.

Retraining is rejected while vision collection, the Occupancy AI live test, or
another retraining process is active. Only reviewed `empty` and `occupied`
piece samples are consumed; unreviewed hard examples remain excluded. On the
first adaptive retraining run, complete recording sessions are selected from
the oldest eligible capture day to form an approximately 20% class-complete
validation benchmark. Those sample assignments are stored transactionally in
the dataset and reused unchanged. Samples not in that benchmark are training
data, so later/current-setup observations affect the trained weights rather
than being withheld because of their date.

The fixed validation benchmark selects the operational threshold and compares
the candidate with the currently deployed model on exactly the same samples.
A candidate may replace the deployed model only when its balanced accuracy and
false-occupied rate are each no more than two percentage points worse. A
rejected candidate reports both metric sets and leaves the deployed files
unchanged. If no valid deployed model exists, successful validation and ONNX
verification may establish the first artifact. Atomic temporary-file export
ensures that a failed, cancelled, or rejected run cannot replace the last
valid ONNX model and metadata. A successfully promoted model is loaded the
next time the live test is enabled; the application need not restart. Closing
the application cancels an active trainer process without treating it as
successful.

### 5.8 In-app Hand AI retraining

**Diagnostics > Retrain Hand AI...** starts the repository hand trainer with
the application's current Python interpreter and repository root. It uses a
separate modeless progress window with the same immediate loading, split,
batch, epoch, validation, and export output contract as occupancy retraining.
Hand retraining is rejected during vision collection, Occupancy AI live
testing, or any other active model trainer. The Hand AI percentage test may
remain active during retraining: it keeps using its already loaded OpenCV
model, while the trainer runs separately and exports atomically.

Only reviewed `clear` and `crossing` hand samples are eligible. Local
capture-day splitting is deterministic and bounded; all observations from one
day remain together, and at least two eligible days are required for disjoint
training and validation partitions. Each selected current image and mask is
validated, decoded, and compactly prepared once for reuse across all epochs.
Training keeps forward, backward, weighted binary cross-entropy, and a
DirectML-safe Adam-equivalent update on DirectML. Export uses atomic temporary
files, so failure or cancellation preserves the current Hand AI model.
Successful output is loaded the next time Hand AI percentage testing is
enabled. Closing the application cancels active hand retraining.

### 5.9 In-app Piece Colour AI retraining

**Diagnostics > Retrain Piece Colour AI...** starts the repository piece-colour
trainer with the application's current Python interpreter and repository root.
Training runs in a separate process and reports its combined output in a
modeless progress window. Only reviewed occupied samples whose piece colour is
labelled White or Black are eligible. On the first adaptive retraining run,
complete recording sessions from the oldest eligible capture day form an
approximately 20% class-complete validation benchmark. The dataset stores
those sample assignments permanently. Every other eligible observation,
including all newly collected and corrected samples from the current setup,
trains the candidate.

Piece Colour retraining is rejected during vision collection, Hand AI
percentage testing, Occupancy AI live testing, or any other active model
trainer. A nonzero exit, process error, cancellation, or application shutdown
is reported explicitly and preserves the previous model. The candidate and
deployed model are evaluated on the same fixed benchmark. Promotion requires
balanced accuracy, classified accuracy, and coverage each to remain within two
percentage points of the deployed model. A rejected candidate reports both
metric sets and leaves the deployed files unchanged. If no valid deployed
model exists, successful validation and ONNX verification may establish the
first artifact. The new artifact is loaded when Piece Colour AI is next
needed.

### 5.10 Offline architecture comparison

Architecture evaluation shall train Occupancy, Piece Colour, and Hand AI
without launching the application. Every candidate for one task uses the same
eligible records, deterministic local capture-day split, seed, epoch count,
augmentation, loss, optimizer, threshold selection, and held-out evaluation as
that task's runtime trainer. Comparison output is written below ignored
`diagnostics/model-comparison/` and never replaces a runtime model.

The initial comparison matrix is:

- `baseline`: the current 16/32/64-channel convolutional network with its
  128-unit fully connected classifier;
- `compact-gap`: 8/16/24 convolution channels followed by global average
  pooling and one output; and
- `micro-gap`: 6/10/16 convolution channels followed by global average pooling
  and one output.

For every trained artifact the report records architecture, parameter count,
ONNX bytes, selected threshold, validation metrics, held-out metrics where the
task defines a test split, training duration, and OpenCV DNN CPU latency. CPU
latency uses the task's runtime batch shape: 64 square crops for Occupancy, 32
occupied crops for Piece Colour, and one board-edge ring for Hand AI. It reports
warm-up-excluded median and mean latency over a fixed repeated run.

A smaller candidate may replace a runtime model only after it preserves the
task's safety-relevant held-out metric within two percentage points of the
retrained baseline and does not materially worsen its task-specific false
positive rate. Its complete training duration must not exceed the retrained
baseline for the same task. The runner uses that measured baseline duration as
the candidate timeout.

Comparison progress and reports are written after every completed model.
Restarting an interrupted comparison with an identical architecture list,
seed, epoch counts, and benchmark settings reuses completed artifacts and
measurements instead of retraining them. A changed comparison configuration
starts a new run and does not silently mix results. Architecture comparison
alone does not install a winner.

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

- collect Hand detection, accepted-move Piece detection, Interesting piece
  candidates, or both accepted-move and Hand detection;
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
- discard the current hand or piece-occupancy observation with lowercase
  **d** or Delete; and
- export a manifest.

Hand review shows only **Current observation** and **Current obstruction**.
There is no second image panel or secondary validity control. Piece review also
shows piece colour, piece type, square colour, and location corrections.
For piece observations, **B** commits occupied + Black and **W** commits
occupied + White. Either shortcut marks the observation reviewed and advances
to the next displayed observation. Numbered occupancy shortcuts retain their
normal advancing behavior.

The dataset, date, and label-state filters appear next to each other without a
separate "Label:" caption. The single toggle says **Start recording** while inactive and changes to a
prominently coloured **Stop recording** button while active. No separate
recording-state label duplicates the button state.

The three primary choices are displayed as `1: <label>`, `2: <label>`, and
`3: <label>`. For hand observations these are **1: clear**, **2: crossed**, and
**3: unknown**. The numbers are UI shortcuts only; storage and model manifests
retain the semantic labels `clear`, `crossing`, and `unknown`.

The label-state filter also provides **Model disagreements**. Selecting it
starts a background scan with the currently exported model artifacts and keeps
the UI responsive. The scan loads each model once, reads each eligible image
once, and uses bounded batches. Results are non-authoritative review
candidates: no label is changed automatically.

- Occupancy flags reviewed `empty` observations with at least 80% model
  probability of occupied, and reviewed `occupied` observations with at most
  20% model probability of occupied. The operational threshold must also
  predict the opposite class.
- Piece Colour flags reviewed occupied White/Black observations only when the
  model's existing confidence threshold classifies the opposite colour;
  uncertain predictions are not flagged.
- Hand flags reviewed `clear`/`crossing` observations when the operational
  threshold predicts the opposite class and the prediction is outside the
  model's existing edge-case interval.
- Unknown, unreviewed, demo, corrupt, and task-inapplicable observations are
  not disagreement candidates.

Each candidate displays the stored label, opposite model prediction,
probability/confidence, operational threshold, and whether its local capture
day was a training, validation, test, unseen, or legacy-unknown day for that
model. A disagreement can be a wrong label, a model error, or genuine
ambiguity; the reviewer remains responsible for deciding.

Prediction results are cached in memory by dataset identity, model digests,
and dataset revision. Label changes reuse the same prediction and immediately
re-evaluate whether the observation still matches the filter. Model
replacement, newly collected data, external dataset changes, target changes,
or an explicit refresh invalidate the applicable cache and start a new
background scan. Model, asset, or inference failures leave the filter empty
and show the exact error; they never fall back to treating observations as
agreements or disagreements.

Dropdown label changes save immediately without advancing. Pressing 1, 2, or 3
saves the corresponding label and immediately displays the next matching image.
For hand review these shortcuts remain **1: clear**, **2: crossed**, and
**3: unknown**. Pressing unmodified lowercase **d** discards the current
observation in both Hand detection and Piece detection review.
At a filtered-list boundary, the newly labelled image disappears naturally
when it no longer matches **Unlabelled**; with **All labels**, navigation stops
at the final image rather than wrapping. Failed writes restore stored values
and show the error. Technical metadata is available through a separate
read-only **Technical details...** view. Review never changes source pixels.

Single-observation label, input, and discard operations update the current
filtered review list incrementally. They must not reload and parse every
dataset record. A successful label or input write reads back only the changed
record before updating the display; discard removes the current record
locally. Opening a dataset, changing a filter, selecting the latest image,
discarding a complete session, and bulk acceptance may perform a full reload.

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
Training uses reviewed schema-3 hand observations only. Local calendar days,
rather than sessions or individual adjacent frames, are assigned wholly to
training or validation. The local date and UTC offset stored in each sample's
creation timestamp are authoritative; retraining in another time zone does not
move a sample to another day.
The trainer reports class counts, precision, recall, false-clear rate,
false-block rate, balanced accuracy, and the selected crossing threshold.

On this Windows/Intel-GPU setup, training shall require the DirectML device from
the pinned `torch-directml` training dependencies. It shall fail explicitly
rather than silently train on the CPU. The exported runtime artifact is ONNX so
normal application inference uses the existing OpenCV DNN runtime and does not
depend on PyTorch or DirectML.

The model artifact and adjacent JSON metadata are stored under `models/`. The
metadata records dataset identity, capture-day split, class counts, input contract,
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

When ordinary hand recording is active at the same time, the first timed
training sample is retained. Later timed observations are compared with the
most recently retained normalized edge ring after compensating for its median
brightness shift. An observation is retained only when its mean absolute
grayscale difference exceeds 2.5 levels and more than 1.5% of jointly valid
pixels differ by over 12 levels. This suppresses repeated camera-noise variants
of an unchanged clear board while preserving meaningful local changes.
Deterministic hand-gate transitions remain independently state-deduplicated and
are not rejected by this visual-change check.

Each retained timed training sample records the model probability. Samples
whose probability lies in the metadata-defined uncertainty interval around the
active diagnostic threshold are marked `edge_case_candidate`. This provides a
reviewable stream of hands just above, barely crossing, or visually ambiguous
at the board edge without inventing labels. The **Edge cases** filter isolates
these observations; the reviewer remains responsible for assigning `clear` or
`crossing`.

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
- background model-disagreement scanning, confidence gates, evidence display,
  cache invalidation, corrected-label re-evaluation, and explicit failures;
- absence of hand reference-image controls and targets;
- menu integration and collection defaulting to off; and
- gameplay isolation.
- local capture-day-grouped training splits and metric calculations;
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
11. Hand recording stores an initial image and checks at one-second intervals
    even when the deterministic gate produces no transitions, but stores a
    later timed image only after a significant normalized edge-ring change.

A hand model may become a candidate for guarded runtime assistance only after:

1. capture-day-grouped held-out evaluation meets agreed false-clear and false-block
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
- non-authoritative background model-disagreement review for Occupancy, Piece
  Colour, and Hand labels;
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
