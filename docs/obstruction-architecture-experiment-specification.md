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

## Running locally

Use **Tools > Obstruction AI evaluation...** for the in-app comparison table.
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
are reported; never substitute a different model. The diagnostic can also
test the latest manually trained candidate from a separate button in the
same dialog. Neither action installs a model or changes the live gameplay
gate. The standalone **Test obstruction AI** menu item is removed.
To opt in to an evaluated model during gameplay, choose it separately in
**Settings > Chess > Obstruction recognition model**. Evaluation does not
activate the model and does not establish that it should become the default.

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
experimental gate. Live behavior on the physical board and validation on a
fresh blind holdout are still pending.
