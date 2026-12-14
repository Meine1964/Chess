# Board Recognition model library

## Run storage and workflow

**Tools > Train and evaluate models > Board Recognition evaluation** uses a managed library under
`ChessExperiments/board-recognition` in the user's home directory by default.
The evaluation window can change the library root as a persistent preference;
training and evaluation require no per-run folder selection.

Store immutable trained artifacts and their provenance under
`<root>/<architecture>/<UTC timestamp>-<unique suffix>/`. Gameplay selection
identifies an exact run; jitter, resolution/budget variant, seed, split, and actual
checkpoint are recorded per run. Training creates a new run from the verified
Board Recognition data and a frozen session-grouped split. All five designs
(512 CNN, multi-scale CNN, residual CNN, MobileNetV3-Small, and 384 CNN) offer
separate no-jitter and mild-jitter recipes with a 60-epoch cap and six-epoch
patience counted only after epoch 20 (earliest stop: epoch 26). These use
the existing checkpoint selection and do not replace earlier runs. Standard
recipes keep the existing 40-epoch cap and validation patience,
with an epoch-20 comparison checkpoint. Save measured wall time for the
training-and-validation loop, excluding data snapshot, export, and benchmark
evaluation. Save the number of completed epochs in each run record and
display it separately from the best checkpoint epoch (for example, `17 / 26`
means checkpoint 17 was exported after 26 epochs of training). Report both
counts when training finishes. Leave unavailable historical counts blank.
Show a non-selectable row of column definitions immediately below the table
headings, including when there are no runs and after refreshing the table.
Explain the error-rate denominator and distinguish per-board benchmark time
from gameplay move acceptance time.
Align headers, definitions, and run cells at the top left. Do not repeat the
development-set label or rectification note in each cell. If results include
blind scores, identify development and blind figures separately. Explain
timing scope once in the definitions row; when scopes differ, mark the
timings that start with an already-rectified board.

- **Train** trains and exports a new candidate but does not evaluate or approve it.
- **Evaluate** benchmarks the selected saved artifact separately. Failed or
  cancelled evaluation must not replace a prior result, and never trains.
- **Live test** uses the selected evaluated run after checking both digests.
  It does not approve the run or change gameplay settings.
- **Approve** explicitly records a successful evaluation's artifact and
  metadata digests in that run's folder after checking the model loads.
  Approving one run never replaces another approval. Approval is not a claim
  of blind or live validation. Benchmark freshness is separate from approval;
  altered or missing artifacts cannot be newly approved or loaded.

**Import previous experiments** imports prepared variants from the previously
selected experiment workspace once per library, preserving results and recorded training times
where available. Never invent missing times or automatically approve imports.
Keep the previous saved gameplay model usable until the user selects an
approved run or the default. Keep earlier run history; switching back to a
previously approved run does not require reapproval.

## Gameplay authority and failure handling

Settings lists the existing default and every valid approved run, labelled
with its recipe and timestamped run ID. Unapproved and changed artifacts are
not selectable. A previously selected legacy file remains loaded until a
different choice is applied; it isn't a new selectable option. Existing
architecture-level approvals are recognized for the single run they name,
and old saved architecture selections keep resolving that run. Historical
approvals already replaced cannot be reconstructed. The selected run is
verified at startup and new game boundaries. Approval never changes the
selection or the model pinned to the current game. An explicit
Settings change retains the existing guarded gameplay switch behavior.
Both gameplay consumers must load the same verified artifact. Report missing,
invalid, or modified approvals; do not silently select an older approved run.

Acceptance checks: train twice under distinct run IDs; evaluate an existing
run without retraining; persist elapsed time; preserve imported scores;
reject approval for unevaluated, missing, or modified artifacts; resolve the
exact selected approval independently of benchmark/timing freshness.
Approving two runs of the same architecture must leave both selectable.
Both jitter options for each design must appear in the extended recipe list
and dispatch with the existing 60-epoch training policy. Adding the recipes
must not start training or switch the active model.

Implemented: focused tests exercise independent approvals, exact-run
selection in Settings, compatibility with existing architecture approvals,
and exclusion of modified artifacts. Live physical-board testing is separate
from these automated checks.
