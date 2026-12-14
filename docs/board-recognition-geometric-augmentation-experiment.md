# Board Recognition geometric augmentation experiment

**Status:** Implemented and completed on the pilot dataset. This is a pilot,
not a model promotion or a change to gameplay.

The runner is a standalone CLI with a **Tools > Run board augmentation
experiment...** launcher. Require an explicit fresh workspace outside
the checkout. Training and validation inference require a DirectML GPU.
If no DirectML GPU is available, stop with an error rather than falling
back to CPU. Record the selected adapter in the report. By default reserve
two gameplay sessions and use 20 epochs, batch size 4, learning rate 0.001
and seed 17. Report with fixed occupancy cutoffs of 0.45 and 0.55, plus colour
accuracy at full coverage and at a fixed confidence of 0.80. No thresholds
are fitted for the pilot. Checkpoints are experiment-only PyTorch weights.

From the repository root, using the training environment:

```powershell
.venv\Scripts\python.exe -m scripts.experiment_board_augmentation --workspace 'C:\Experiments\Chess\jitter-seed17'
```

Use `--seed` and a different fresh workspace for a repeat. The command writes
`manifest.json`, two `.pt` checkpoints, and `report.json` into the chosen
workspace; it does not publish gameplay ONNX models.

After each completed epoch, atomically replace the run's `*.latest.pt`
checkpoint. These checkpoints contain the model, Adam moments and step
count, next-epoch random generator states, and accumulated training time.
An interrupted epoch is repeated, not skipped. Resume with `--resume`,
the same workspace, and the same run arguments. Use only checkpoints you
created locally and do not resume a workspace while another process is
using it. Refuse resume if the manifest does not match or a report already
exists. Older runs without checkpoints cannot recover completed epochs.

```powershell
.venv\Scripts\python.exe -m scripts.experiment_board_augmentation --resume --workspace 'C:\Experiments\Chess\jitter-seed17'
```

On a training failure, preserve the last complete checkpoint and report the
run, epoch, batch, capture IDs, augmentation transforms, operation, and
original traceback in `*.failure.json`. Attempt a Windows per-process GPU
memory reading on failure; mark it unavailable if the counters cannot be
read. There is no retry on CPU.

The menu launcher is for use between games: switch to Board setup /
diagnostic mode and disconnect from Lichess first. The launcher must refuse
to start during gameplay, calibration, another exclusive diagnostic, or
pending game work; it must not disconnect or reset anything automatically.
Choose an output parent folder outside the checkout. The
launcher creates a new run subfolder and runs the standalone CLI in a child
process. A modal progress log and temporary detection pause prevent play from
starting during the run. Cancel stops the child and leaves any partial output
isolated. Completion, cancellation, or failure displays the status; closing
the progress dialog restores normal detection without activating a model.

## Objective

Determine whether small translations and rotations during training make the
current Board Recognition CNN more tolerant of camera alignment error without
reducing accuracy on clean gameplay images. Keep the existing architecture,
input size, and two 8x8 occupancy and piece-colour heads. Obstruction
detection and move tracking are out of scope.

## Isolation and data split

- Snapshot the Board Recognition dataset into a separate experiment workspace.
  Record the dataset identity, capture IDs, and source revision. The runtime
  dataset, existing frozen partitions, model files and active selection,
  settings, and calibration must remain unchanged.
- Run training outside the app process. Do not invoke model activation code.
  Write manifests, models, and reports only to the
  experiment workspace. Train on another computer or while the chess PC is
  idle; do not compete with live gameplay for compute.
- Before fitting, freeze an experiment-only split by capture session. Reserve
  several complete gameplay sessions for validation (aim for at least two),
  with occupied and empty squares, both piece colours, and enough fully
  trusted boards to report an exact-board result. Keep all captures from
  those sessions out of training, including related diagnostic captures.
  Keep duplicate and derived images together; exclude conflicting duplicates
  rather than letting them bridge splits.
- Use eligible verified and partially verified samples and honour their
  square masks. Record counts by source, session, and label coverage. Do not
  use the existing frozen test capture or any capture from its session for
  training or tuning. Do not claim a final result from that single test
  image. A later confirmation needs fresh, independently reviewed gameplay
  sessions held out from all pilot decisions.

## Paired runs

| Run | Training image treatment |
| --- | --- |
| A: control | Use the current preprocessing with no geometric augmentation. |
| B: mild jitter | For each training sample presentation, apply jitter with 50% probability. For a jittered sample, independently draw horizontal and vertical translations uniformly from +/-0.05 square widths and rotation uniformly from +/-0.5 degrees. |

Rotate about the canonical board centre and translate in board coordinates
before extracting and resizing the model's normal 8x8-board crop. Use the
stored 12x12 view as the image source so the crop does not need fabricated
borders. Keep the logical 8x8 labels and review mask unchanged: the transform
simulates camera misalignment, not a move or a board reorientation. Confirm
the transform visually against square boundaries before training.

Apply jitter only to training inputs, not by adding extra copies. Run A and
B from the same seeded initialization with the same sample order, batch size,
loss, optimizer, learning-rate schedule, and fixed number of updates. Use
an independent, recorded augmentation seed so jitter does not change
the sample order. Evaluate the checkpoint at the agreed update count for
both runs. Record elapsed training time and the training device for each.

## Evaluation and decision

1. **Clean gameplay validation:** Evaluate both runs on the same untouched
   images. Report occupancy and colour validation loss separately, exact
   occupancy boards correct out of all fully trusted boards, and counts of
   false-empty, false-occupied, and uncertain squares. Report colour accuracy
   on trusted occupied squares at comparable coverage; show accuracy and
   coverage together. If selecting confidence thresholds, use the same
   predeclared rule on clean validation for both runs and lock them before
   stress testing.
2. **Misalignment stress test:** From the same validation captures, create
   an evaluation-only set using a fixed, recorded set of nonzero transforms
   within the pilot bounds. Use identical transformed inputs for both models
   and report the same metrics separately. Group results by original capture
   or session; transformed copies are not additional independent evidence.
3. **Decision:** Use loss to diagnose optimization, not to select a winner
   by itself. Mild jitter is promising if it improves exact-board occupancy
   on the stress set without a material drop on clean boards or colour
   accuracy at comparable coverage. Report raw counts and per-session
   differences so the size and consistency of the effect are visible.
   If results are mixed or the difference is small, repeat both runs with
   a second shared initialization seed and report the outcome as inconclusive
   if it does not replicate. No pilot result activates a gameplay model.

Stop and report any unavailable snapshot, invalid label or partition,
unsupported image transform, or training/evaluation error. Do not silently
change the split, transform range, or training device. The experiment is
complete when the paired report includes the frozen split, run parameters,
clean and stress metrics, training time, and confirmation that gameplay
state was left untouched.

## Phase 2: Architecture and evaluation-time comparison

**Status:** Implemented and validated. Selected variants have been evaluated
on the development set; the full Phase 2 comparison has not been run.
This phase compares five Board Recognition model designs, each
trained with and without mild jitter (ten configurations). It does not
evaluate the obstruction model.

Validation covered training orchestration, all five ONNX exports, benchmark
scoring and persistence, live telemetry, and the menu and model switch.
Both real pilot ONNX exports reproduced their clean and stress exact-board
counts in a partial development smoke test. No smoke timing is a full-board
benchmark result.
The local quality gate (`.venv\Scripts\python.exe scripts/run_quality.py`)
passed all 749 tests. Full-board speed and a replacement recommendation
remain unvalidated without complete timing inputs and blind confirmation.
The single-row action was also verified by exporting and scoring one saved
pilot checkpoint without preparing any other row.
Keep the pilot's isolation rules: use a dataset snapshot and experiment
outputs, train on GPU, and do not change the active model, runtime settings,
move tracker, or obstruction detector. Benchmark on the chess PC between
games, not during live play.

### Run the comparison

For one variant, open **Tools > Train and evaluate models > Board Recognition
evaluation... > Legacy comparison...**, choose the
completed pilot folder, and click **Evaluate** on that row. The app writes new outputs
to the separate `-phase2` workspace without altering the pilot or activating
the model.

To prepare all variants from the command line, point the Phase 2 training
runner at the completed pilot workspace and a new workspace outside the checkout. The training
runner uses DirectML and does not install models for gameplay:

```powershell
.\.venv\Scripts\python.exe -m scripts.experiment_board_architectures --pilot-workspace 'C:\Experiments\pilot' --workspace 'C:\Experiments\phase2'
```

The new workspace contains the ONNX artifacts and metadata under `artifacts`,
the retained `pilot-report.json`, and `phase2-training-report.json` with the
frozen split and checkpoint selection. Put a frozen `benchmark.json` in the
workspace; the [benchmark format](../src/chess_camera/board_evaluation.py)
defines how to supply decoded camera-frame inputs, calibrated grids, reviewed
labels, development/blind sessions, and matched stress cases. If only the
pilot captures are available, generate a development-only manifest from the
frozen split, review masks, and original stress transforms:

```powershell
.\.venv\Scripts\python.exe -m scripts.prepare_board_pilot_benchmark --workspace 'C:\Experiments\phase2'
```

This shortcut does not overwrite an existing manifest. Canonical captures
without grids support accuracy and partial timing, not a speed recommendation.

A Git revision change does not prevent preparing a missing variant in an
existing workspace. Interrupted Phase 2 variants restart from initialization;
they do not continue from a partially trained checkpoint. The frozen split,
training settings, device, and completed artifact digest checks still apply.
The report keeps the initial workspace revision and records the preparation
and training revisions for newly completed variants. Older entries retain
their original provenance: the initial report revision for Phase 2 training,
or the original pilot manifest revision for reused checkpoints.

Open **Legacy comparison...** in the Board Recognition library, choose the workspace, and select
**Evaluate all**. The same benchmark runs from the command line:

```powershell
.\.venv\Scripts\python.exe -m src.chess_camera.board_evaluation --workspace 'C:\Experiments\phase2'
```

Use the development shortlist in `results.json` to choose designs for the
second seed. For example, if `residual` is shortlisted:

```powershell
.\.venv\Scripts\python.exe -m scripts.experiment_board_architectures --initial-workspace 'C:\Experiments\phase2' --workspace 'C:\Experiments\phase2-repeat' --seed 23 --design residual
```

The repeat always includes both arms of the control. Add `repeat_seed` and
`repeat_workspace` to the original benchmark manifest and run **Evaluate
all** again for the confirmed comparison. Review the results before
explicitly selecting any variant in **File > Settings > Chess**.

Full latency and a replacement recommendation still require matching raw
camera frames and calibrated grids, plus a fresh, independently reviewed
blind holdout. Live missed/wrong rates remain unmeasured until independent
move reviews have been recorded; accepted-move timing does not require
those reviews.

### Candidates and training controls

| Candidate | Design to test |
| --- | --- |
| Current CNN (512 x 512) | Reuse the completed pilot pair as the architecture baseline. |
| Higher-resolution residual CNN | Use residual blocks and delay spatial downsampling to retain fine detail before the 8x8 heads. |
| Multi-scale CNN | Fuse higher-resolution local features with coarser board context before the 8x8 heads. |
| MobileNetV3-Small | Fine-tune a lightweight pretrained backbone and adapt its spatial features to the 8x8 heads. Record the pretrained weights and required normalization. |
| Current CNN (384 x 384) | Retrain the same architecture with the smaller input; keep the field of view, heads, and training recipe unchanged to isolate resolution. |

All designs take the same canonical board view and produce occupancy and
colour outputs in the same square order. Use 512 x 512 inputs except for
the 384 x 384 design. For each design, run a no-jitter arm and a mild-jitter
arm using the pilot's training-only transform: 50% probability per sample
presentation, independent translations up to +/-0.05 square widths and
rotation up to +/-0.5 degrees. Within a seed, share capture IDs, label masks,
sample order and batch size across designs, and share the augmentation draws
across the jitter arms. Within a pair, use identical starting weights, loss,
optimizer and learning-rate schedule. Use a separate, recorded augmentation
seed so jitter does not change sample order. Record design-specific
preprocessing and initialization; include all preprocessing in the timing.
The primary comparison is between deployable configurations, not a claim
that pretraining or architecture alone caused any difference. The pilot's
512 x 512 no-jitter arm is the comparison control.

The legacy comparison, available from [Board Recognition evaluation](./board-model-library-specification.md),
also offers ten separate **up to 60 epochs** rows: the current 512 CNN,
multi-scale CNN, higher-resolution residual CNN, MobileNetV3-Small, and
current 384 CNN, each with no jitter or the same mild jitter.
Evaluating a new row trains it from scratch
on the frozen seed-17 split with the existing optimizer, batch size, and
validation ranking. It saves the epoch-20 checkpoint and learning curve,
and exports and scores the best validation checkpoint, which may be earlier
than epoch 20. Train for at most 60 epochs and stop after six consecutive
epochs without a validation improvement, counting patience only after epoch
20. The earliest early stop is epoch 26. The original arms, reports, and
artifacts keep their existing IDs and training budgets. The extended rows
have separate checkpoint, artifact, and result IDs in the same workspace and
reuse its benchmark. A row is evaluated only after successful training and
export; failures are reported without replacing results for the original
arms. Re-evaluating a prepared row scores its saved artifact. Adding these
rows does not train or activate a model automatically.

For each completed training epoch, the progress window shows the mean
training loss per update, clean validation occupancy and colour losses,
exact boards, missed/false/uncertain squares, colour accuracy at full
coverage, the best checkpoint so far, and time for the epoch. A missing
validation loss is shown as `n/a`. The final training message gives the stop
reason and the selected checkpoint before export. These are measurements
already computed during training; the progress view adds no validation
passes and does not change checkpoint selection or stopping.
The comparison table shows the total number of completed epochs from the
training report separately from the selected checkpoint when recorded.

Reuse the pilot's seed-17, 20-epoch checkpoints (`A-control` and `B-jitter`)
and their `report.json`. The exact-board results were 30/32 clean and 86/128
misaligned without jitter, and 32/32 clean and 111/128 misaligned with jitter.
Keep the original measured results and their provenance. Reuse them directly
for the fixed-budget comparison when the split, inputs, labels, and scoring
protocol match. If a benchmark changes, keep the original results labelled
as pilot measurements and score the saved checkpoints on the new benchmark
instead of retraining. If a requested checkpoint is unavailable, report that
explicitly; do not silently substitute another model.

Compare all arms at the common 20-epoch checkpoint (the same number of
optimizer updates) on development validation. This is a fixed-budget
comparison, not a training limit for new runs. Before training, record a
shared maximum epoch count above 20 and an early-stopping patience. Check
clean development validation after each epoch. Rank checkpoints first by more exact occupancy
boards, then by fewer combined false-empty and false-occupied squares, then
by fewer colour mistakes at common coverage; keep the earliest checkpoint
on a tie. Do not stop before the 20-epoch comparison. After it, stop an arm
when patience is exhausted without improvement or the shared cap is reached.
Record learning curves against optimizer updates, the stop reason, and the
selected epoch for each new run. Export the best validation checkpoint for
benchmarking; report the 20-epoch results separately. For the existing
seed-17 control pair, export the saved 20-epoch checkpoints as-is; do not
retrain or invent learning curves to fill fields that were not recorded.

Freeze the session-grouped split before training. Use the pilot split and
seed for the first comparison so the saved pair and the eight new arms share
the same data. Reserve new, manually reviewed gameplay sessions from
different days, lighting and piece sets for blind confirmation. Do not tune
on those sessions. Use the same confidence rules
for every arm and lock them before the blind evaluation. Using development
results and controlled timing, shortlist the leading challengers, then
repeat both arms of each shortlisted design and of the 512 x 512 control
with a second shared seed before making a
recommendation. Freeze artifacts before blind confirmation; do not use blind
results to shortlist, tune, or select checkpoints. Keep synthetic
misalignment variants grouped with their original boards.

### Accuracy and evaluation time

- Score the exported ONNX artifacts, not just the training checkpoints.
  Lead with occupancy mistakes per 100 reviewed squares: multiply the
  sum of false-empty, false-occupied and uncertain predictions by 100
  and divide by the reviewed square count. Lower is better. Report this
  separately for clean and misaligned boards. Show the three counts,
  with false-empty rate per reviewed occupied square and false-occupied
  rate per reviewed empty square. Exclude unreviewed squares; a missing or
  zero denominator is unmeasured. Derive rates from the counts in existing
  reports, without retraining or overwriting the original evidence.
  Report exact occupancy boards, false-empty and false-occupied squares,
  uncertain squares, and colour accuracy at common coverage. Count an
  uncertain square as not correct for exact-board scoring. Report clean
  gameplay and fixed misalignment stress results separately, with raw
  denominators and per-session results. Loss remains diagnostic only. The
  pilot measured PyTorch validation, not production ONNX. For the saved
  control pair, check the exports against the pilot results and add the
  missing Phase 2 measurements: production ONNX accuracy on the shared
  benchmark and blind holdout, complete-board timing, and live gameplay
  observations when collected. Do not count pilot data as blind evidence.
- The primary latency metric is **p95 wall-clock time per complete board
  evaluation**, at batch size one. Start with a decoded camera frame and
  its calibration grid. Include board rectification, crop and resize,
  normalization, transfers, inference for both heads, and conversion to
  usable 8x8 decisions. Stop only when both outputs are available to the
  caller. Exclude camera acquisition, hand-settling waits, disk I/O and
  move-tracker logic. Also report median latency, inference-only latency,
  and cold first-call time separately. Training time is not a gameplay
  latency measure.
- Use the app's intended production ONNX runtime and provider on the chess
  PC, with the same settings, projector state and background load for all
  arms. Record hardware, driver, runtime, provider, and any operator
  fallback; do not silently compare different providers. Use identical
  decoded frames and grids. Warm each model with 20 evaluations, then time
  at least 200 evaluations per arm in each of three rounds with
  rotated arm order. Jitter adds no inference step, but time both exports.
  Report per-round median and p95 as well as the
  pooled values. If only pre-rectified inputs are available, label that
  timing as partial and do not use it for the final speed ranking.

### Live gameplay measurements

Record move recognition timing systematically in Offline and Lichess
play, grouped by active model artifact, game/session, mode, and move type.
Use monotonic time from the first frame eligible for move verification to
local acceptance. Exclude intervals blocked by obstruction or projector
settling and any wait for Lichess acknowledgement. Do not instrument hand
departure or change the obstruction or move-verification rules. Report
median, p95, and the accepted-move sample count.

Also record eligible frames needed, uncertain predictions and verification
retries, and whether the occupancy or colour head was used for the move
decision. Separate timings for moves that used the AI from those that took
a path that skipped it. Count missed moves and wrong acceptances only
when the expected move is independently known, such as a guided Lichess
move or a manually reviewed example. Define the observation window before
scoring and report the number of eligible reviewed moves alongside the
error counts; a quiet interval is not a missed move. Keep observational
live results separate from controlled benchmark results because different
games and move types are not directly comparable.

### In-app evaluation and model selection

The Board Recognition library's **Legacy comparison...** shows one row per model and jitter
arm, with the selected checkpoint's results and its seed identified.
The evaluation window opens maximized and can be restored from its title bar.
Show saved pilot scores without a source prefix when no newer score is
available for that cell. Keep original evidence in the saved reports.
Show raw counts with rates or denominators. Distinguish not evaluated,
unavailable, stale, and current results; do not show missing measurements
as zero. Put clean and misaligned occupancy mistakes per 100 squares
beside median/p95 board evaluation time. Keep exact-board counts,
occupancy breakdown, colour accuracy, and live metrics as secondary
columns. Distinguish pilot, development, and blind measurements. Every
column title has a short, visible definition in the row directly below it.
Fit columns to the available window width and wrap content, with each
occupancy breakdown component on its own line.
Use plain-language result labels and a visible key: **Development set** is the benchmark used to compare
models before final confirmation; **Blind holdout** is a separate benchmark
not used for training or model selection. Label pre-rectified timings
**Rectification excluded** once in the timing column's definition when all
recorded timings share that scope. If scopes differ, mark the affected
cells individually. Timings without rectification cannot rank full-board speed.

- Clicking **Evaluate** or **Evaluate all** intentionally
  leaves play without another confirmation. Switch to Board setup /
  diagnostic mode, pause Offline play without discarding its saved game,
  and request a local Lichess disconnection without resigning or aborting
  the remote game. Ignore incoming gameplay events during disconnection
  and keep gameplay detection paused while the job runs. Remain in Board
  setup when it completes, fails, or is cancelled. If game work,
  calibration, or another exclusive task or training run is already
  in progress, report the blocker without switching modes or starting the
  job. Opening the table alone does not change gameplay state.
- **Evaluate** prepares only the selected variant when its ONNX artifact
  is missing, then scores it. The seed-17 control pair is exported from
  the existing pilot checkpoints; other missing variants train on DirectML
  using the frozen pilot split. A single-row job does not train other rows.
  If the original pilot folder is selected, use a separate sibling with
  `-phase2` appended to its name for all new outputs. An existing Phase 2
  workspace uses the pilot source recorded in its training manifest.
- Initialize the snapshot in the destination without renaming the whole
  workspace. Write the training manifest only after verifying the copy.
  If copying is interrupted, retry only an incomplete setup with matching
  source and settings; never overwrite unrelated contents.
- Use the workspace's existing benchmark if present. Otherwise, prepare
  the partial pilot development benchmark from the frozen images and review
  masks; it cannot supply a full latency ranking or blind results.
  **Evaluate** uses the existing artifact without retraining if it is already present. Neither
  action activates a gameplay model or replaces live measurements.
  Failure or cancellation must not publish a new evaluation result;
  retrying a row can reuse its completed export.
- **Evaluate all** runs the installed variants sequentially with the
  shared benchmark and rotated round order. Use that run for final
  comparative timing; a single-row run is a diagnostic check. Report
  unavailable variants explicitly. Run only between games, with progress
  and Cancel. Cancellation or failure must preserve previously completed
  results and must not publish a partial run as a completed comparison.
- Persist results with the model digest, benchmark version, runtime
  provider, and evaluation date. If the model, benchmark, or timing
  configuration changes, mark the affected results stale and exclude them
  from current rankings.
- **Settings > Chess > Board Recognition model** lets the user explicitly
  select an [approved model type](./board-model-library-specification.md) in Board setup, Offline
  play, or while connected to Lichess, including during an active game.
  Applying the selection must preserve the current mode, Lichess connection,
  accepted game position, and accepted camera reference. Pending game
  operations (such as a Lichess move submission or promotion selection),
  calibration, and exclusive diagnostic or training work block the switch
  with a retry message, not a request to change modes.
  Show the active model and provide a return to the existing default. Persist
  a successful selection; if loading or saving fails, report the error and
  keep the current selection. Both occupancy and colour consumers must use the
  selected model, including its declared input size. Restart provisional
  observations rather than carrying decisions from the previous predictor
  into the new one. Training and evaluation never switch the gameplay model
  automatically; evaluation retains its separate play-pausing behavior.

### Selection rule

Publish the accuracy/latency trade-off rather than blending mistakes and time
into one loss score. Eliminate candidates that are both slower and no more
accurate than another. For a replacement recommendation, require no increase
over the no-jitter control in clean occupancy mistakes per 100 reviewed
squares or colour mistakes at common coverage on the blind set. Exact
boards are secondary, not a separate eligibility requirement. Among
candidates that pass, prefer the lowest reproducible p95; use fewer
misalignment occupancy mistakes per 100 reviewed squares where timing differences are
within run-to-run variation. If a faster candidate makes more clean mistakes,
show the trade-off explicitly rather than declaring it the winner. If no
candidate shows a repeatable advantage, keep the control recommendation.

The report must include paths or digests for the evaluated artifacts,
the frozen split and seeds, accuracy counts, paired jitter differences by
design and seed on clean and stress data, latency scope and measurements,
and the reason for the recommendation. Do not adopt jitter as a default
based on the pilot alone. No experiment result activates a gameplay model
automatically.
