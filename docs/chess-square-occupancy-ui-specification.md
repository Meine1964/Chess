# Chess-Square Occupancy and UI Marking Specification

**Version:** 1.0
**Status:** Implemented; hardware tuning remains dependent on trained
whole-board models
**Platform:** Python on Windows

## 1. Purpose

Define how authoritative whole-board occupancy appears in the application
without duplicating the recognition architecture specified by
[Whole-Board Vision Data, Training, and Recognition](./chessboard-vision-training-specification.md).

## 2. Recognition authority

The stabilized Board Recognition adapter is the sole absolute square-occupancy
provider. It receives the current canonical image and returns one probability
per square. Three clean observations with two-way agreement are required before
the normal UI treats a result as stable.

An uncertain square remains `unknown`; it shall not be silently converted to
empty or occupied. Model, geometry, or inference failures shall be reported
explicitly and shall not produce a success-shaped board state.

Reference-image move tracking remains the fast gameplay path after
initialization. Board Recognition runs on demand for initialization, reset,
reconciliation, restoration, automatic starting-position probes, and unresolved
move evidence as defined by
[Move-Detection Performance](./move-detection-performance-specification.md).

## 3. Physical-position board

The Physical position board shows the latest accepted piece identities. When
**Diagnostics > Show physical occupancy only** is enabled, it temporarily:

- hides retained piece identities and move/reconciliation markings;
- draws a large white or black centre dot for an occupied square with a
  confident colour prediction, and a grey dot when the colour is uncertain
  or there is no camera colour observation for the displayed occupancy;
- leaves unknown squares unmarked;
- changes rendering only and does not mutate logical or physical state.

Disabling the option immediately restores the normal piece-aware rendering.
Colours come from the same Board Recognition observation used for stable
occupancy, using the model's colour confidence threshold. Do not infer them
from the retained piece map or run an extra inference for the diagnostic.
An occupancy change without observed colours clears the previous colours.
Clearing occupancy during Board Recognition evaluation setup requires no
colour observation and must not prevent the evaluation process from opening.

## 4. Orientation

Model output uses canonical White-player orientation: `a8` is top-left and
`h1` is bottom-right. The UI applies the current physical-board rotation before
display. Orientation transforms must not alter stored canonical images, FEN
labels, or model output ordering.

## 5. Failure and safety behavior

- Missing or incompatible Board Recognition model files disable absolute
  occupancy and report the exact failure.
- The board-edge obstruction gate must be clear before a new live occupancy
  observation in Board setup, Offline, or Lichess.
- Projected non-black output, active calibration, and unresolved board
  orientation pause occupancy observation.
- A provisional or failed result never overwrites the last accepted piece map.

## 6. Acceptance criteria

1. A stable whole-board result maps all 64 canonical outputs to the correct UI
   squares.
2. Unknown squares remain visibly non-authoritative.
3. Occupancy-only display changes rendering without changing game state.
4. Reference-first gameplay avoids unnecessary Board Recognition inference.
5. Model and geometry failures are visible and do not fabricate occupancy.
