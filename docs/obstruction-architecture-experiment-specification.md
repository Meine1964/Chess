# Obstruction AI architecture experiment

Compare current-image obstruction classifiers using the existing manually
verified clear/obstructed 12×12 board views. No video, new labels, or
board-edge gate output is required. This is separate from the live gate
comparison and never activates a model or changes gameplay.

## Training and evaluation protocol

- Train the existing 256×256 CNN control, a multi-scale CNN with local and
  global pooling, and MobileNetV3-Small with ImageNet initialization. All
  receive the same complete 256×256 RGB input and output one obstruction logit.
- Train each design with and without mild geometric jitter. Use the same
  initialization, batch order and update budget within a pair. Mild jitter
  uses the Board Recognition experiment's 50% presentation probability,
  ±0.05-square translation and ±0.5° rotation. Only training images are
  transformed. Keep the 0.05 uncertainty margin and choose the threshold
  using the existing validation-only rule. Default to seed 17, 20 epochs,
  batch size 8, DirectML and the same optimizer/loss across candidates.
- Use only verified binary labels. Preserve any existing test sessions as
  test-only; choose the remaining split deterministically by whole session.
  Keep both labels in train, validation and test, and reserve about 20% each
  for validation and test, including the existing test sessions in that
  target. Byte-identical images link their sessions into one split group.
  Fail explicitly if a valid split cannot be formed. The source
  labels and partitions are read-only. Save IDs, sessions, labels and image
  hashes in the report. This comparison set comes from an existing dataset;
  it is not a new blind holdout for deployment.
- Export every arm to a separate OpenCV-compatible ONNX/JSON pair outside
  the checkout. Verify exported predictions against PyTorch before scoring.
  Compare the arms on the same unaugmented test images. Report false clears
  per obstructed image, false blocks per clear image (unknown counts as
  blocked), unknown counts by class, and median/p95 batch-one latency using
  the exported runtime, including resize and normalization but excluding
  camera rectification. Warm up before timing and rotate candidate order.
- Write the comparison as Markdown and JSON in the chosen workspace, with
  counts and denominators, split provenance, timings and candidate digests.
  A failed or interrupted run must not publish a completed report. Accept
  only a fresh output directory so previous reports and artifacts are never
  overwritten. The report must not imply frame-level accuracy measures
  gameplay reopening delay or qualifies a model to replace the live gate.

## Managed model runs

**Tools > Train and evaluate models > Obstruction AI evaluation...** uses a managed library under
`ChessExperiments/obstruction` in the user's home directory by default. Change
the root once if desired; no folder selection is needed per run. Each
architecture has UTC-timestamped run folders. Jitter remains a recipe, not a
separate architecture. The table has a non-selectable definitions row, all cells
are aligned top-left, and shared timing scope is stated once. The definitions
row is not numbered.

The default view shows one row per recipe, including all six 60-epoch recipes
before they are trained. Each row shows the newest timestamped run for that
recipe, even if it is incomplete, or **Not trained** if none exists. Select
a recipe row and click **Train** to create a fresh run; Evaluate, Approve and
Live test apply only to the actual run shown on the selected row. **Show run
history** switches to all timestamped runs so earlier evaluations and approved
checkpoints remain accessible. Switching views does not alter saved runs or
approvals.

- **Train** creates a fresh run, freezes the labelled dataset and split, and
  exports one candidate using the existing default protocol. Show epoch loss
  and record elapsed training time per model (excluding snapshot, export,
  final export-time threshold calibration, and held-out evaluation).
  In addition to the six existing fixed 20-epoch recipes, offer six
  **up to 60 epochs** recipes: each of the three architectures with no jitter
  or mild jitter. Extended recipes use the same split, optimizer, batch size,
  augmentation and threshold rule. At each extended epoch report mean training
  loss and mean binary cross-entropy on the unaugmented validation split.
  Rank checkpoints on validation
  images by fewest false clears, then most correctly cleared images, then most
  correctly blocked obstructed images (excluding unknowns). Use lower validation
  loss only if all three counts tie, and keep the earliest checkpoint if the
  loss also ties. Stop at 60 or after six epochs without improvement,
  counting patience only after epoch 20 (earliest stop: epoch 26). Export the
  best checkpoint. The training time includes per-epoch validation when used.
  Record and display the completed epoch count separately from the exported
  checkpoint epoch. Held-out test images never select the checkpoint.
  Record the exported checkpoint's validation loss in new training and
  evaluation reports, including fixed 20-epoch recipes. Show it in the
  managed comparison even before evaluation, with no value for historical
  runs lacking this measure. Keep it separate from the held-out test scores.
  Keep the original recipes, results, approvals, and legacy comparison
  unchanged. Adding the recipes does not start training or change gameplay.
- **Evaluate** scores the saved artifact on the frozen held-out images without
  retraining. A failed or cancelled run cannot replace a prior result.
- **Approve** requires a successful evaluation and matching ONNX and metadata
  digests. It makes that exact run eligible without altering any other
  approval or the model pinned to the current game. Choose any approved run
  in Settings; rollback does not require reapproval. Approval is not a claim
  of blind or live validation.
- **Live test** uses the selected evaluated artifact. It never approves or
  activates a model. There is no separate standalone training candidate.
- **Import previous experiments** copies compatible runs from the previously
  selected workspace without approving them. Verify the saved metadata digest
  when the source report records one. Historical missing training
  times remain unavailable. To re-evaluate an imported artifact, resolve its
  recorded test IDs from the existing dataset, and reject changed labels,
  sessions, hashes, or missing images.

**Settings > Chess > Obstruction recognition model** lists all approved runs
whose ONNX and metadata still match, labelled by recipe and timestamped run ID,
plus **Board-edge motion (legacy)**, which remains the default. Existing
architecture-level approvals still apply to the run they name and existing
saved architecture selections continue to resolve that run. A game pins its
selected run; verify the exact approval on startup or at a new game boundary.
Approving another run must not change this selection. An explicit Settings switch retains the
existing busy guards and resets provisional gate observations. An invalid
approval must be reported, not silently replaced by an older run or the
legacy gate. Retain any existing explicit file selection until the user
chooses an architecture or the default. Training, evaluation and import use the
existing guarded Board setup transition.

## Legacy comparison and batch runs

Use **Legacy comparison...** in the evaluation window for the shared-timing comparison table.
Choose an existing folder outside the checkout: an empty folder for a new
comparison, or a full experiment's workspace to display its report. Opening
the table or choosing a folder starts no training and does not change modes.
Each **Evaluate** button trains and scores only that row in a fresh run
directory, using the common experiment settings. **Evaluate all** trains
and times all six together in one fresh run. Starting either job intentionally
enters Board setup, as for Board Recognition evaluation. A busy game,
calibration or training operation can block the start. Cancelled or failed jobs
leave prior results intact. The newest completed run for a row replaces the
displayed result. The first completed report pins the dataset split and training
settings; reject further runs if the captured IDs, labels, hashes, or settings
no longer match. Use a new folder for a different dataset or protocol.
Results with separately measured timings are marked as such and are not a
controlled head-to-head speed comparison.

**Live test** on an evaluated row runs the ONNX/JSON pair beside that row's
report, using the existing calibrated camera/projector diagnostic. Before
starting, verify that the exported model digest matches the result. Unscored
rows cannot be tested. Missing or incompatible files and digest mismatches
are reported; never substitute a different model. The diagnostic does not
install a model or change the live gameplay gate. Standalone training and
testing entries are removed.
Import and approve a legacy result before choosing its exact run in
Settings. Neither evaluation nor import activates the model.

The optional batch command trains all six without the interface:

```powershell
& '.venv\Scripts\python.exe' -u -m scripts.experiment_obstruction_architectures --workspace 'C:\path\outside\checkout\obstruction-seed17'
```

The workspace's parent must already exist. The command prints per-epoch
progress and the final table. Open `report.md` for the table or `report.json`
for counts, timings, model identities, and split membership. The JSON is
published last. Compare false clears and false blocks together; among
similarly accurate candidates, prefer the lower p95. A second seed and a
fresh blind holdout are needed before treating a small difference as robust.

## Acceptance

The local experiment command can train and compare multiple exported models
without touching the training dataset or active models. Tests cover grouped
split integrity and false-clear/false-block accounting. A CPU smoke run may
use a reduced training budget, but a full comparison uses the common
configured budget and clearly reports the training settings.

Implemented: the seed-17 DirectML batch completed all six variants using 513
training, 136 validation, and 75 test images. Automated checks cover report
loading, row launch, export, and selecting and switching back from the
experimental gate. The managed workflow is implemented; focused tests cover
separate training and evaluation, evaluation failure preserving scores, elapsed
time, import, approval and rollback, table layout, and fail-closed game
refresh. A full managed DirectML run, live behavior on the physical board,
and validation on a fresh blind holdout have not been verified for this change.
Acceptance for extended recipes: all six appear in the managed picker, resolve
to the existing gameplay families, and persist the selected and completed
epochs separately. A plateau must stop at epoch 26 and export the earlier best
checkpoint; a continuously improving run must not exceed 60 epochs.
