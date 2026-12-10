# Application Menu and Settings Specification

**Status:** Implemented and automated-test validated, except that the current
vision-data and neural diagnostic controls documented below are superseded by
the pending whole-board vision replacement.

## 1. Purpose

The main window shall expose operational commands through a conventional menu
bar instead of permanent button grids. Live status, board displays, camera
preview, turn indication, and calibration progress shall remain visible in the
main window.

## 2. Menu Structure

### Tools: Vision data foundation

> **Replacement boundary:** This section records the currently implemented
> crop-based collection UI until it is removed. It does not define a
> compatibility requirement. The replacement registries, generated-position
> collection, automatic gameplay capture, Image Explorer, Board Recognition
> AI, and Obstruction AI controls are defined by
> [Whole-Board Vision Data, Training, and Recognition](./chessboard-vision-training-specification.md).

- **Vision data...** opens a modeless normalized-view and opt-in collection
  and embedded labelling window. It does not change gameplay, calibrate, or
  start collection by itself. The application uses the fixed
  `vision-data/hand-detection` and `vision-data/piece-detection` directories;
  no folder or collection-phase selection is required.
- Its collection target, quota, review target, date filter, and label filter
  persist across application starts. Restoring those choices never restores an
  active recording session.
- **Piece detection** is the default recording target. Starting Piece
  detection or Both recording automatically selects the piece review, enters
  Board setup / diagnostic mode, and reports that target explicitly. Starting
  Hand detection recording leaves the game mode unchanged and reports that
  only hand images are being collected. While recording, the target selector
  is locked and the Stop button names the active target.
- The same window corrects piece-detection and hand-detection examples;
  labelling shall not open a separate window.
  Label selections save immediately without advancing; there is no Save button.
  Occupancy and piece colour remain consistent, remembering the previous piece
  colour when toggling Empty/Occupied within the same observation. This
  temporary choice is cleared on changing observations or closing the tool. Labels and
  their semantic summary remain visible without scrolling; raw metadata is
  available separately through **Technical details...**.
  Separate titled groups identify **Model inputs** (images/masks,
  square colour, location) and editable **Model outputs** (occupancy, piece
  colour, and piece type, or the current-obstruction label for hand examples).
  Projector state and colour
  provenance remain in technical details, not the main label panel. Location
  has side-by-side **Column** (a-h/unknown), then **Row** (1-8/unknown) entries,
  both supporting typing and dropdown selection, above square colour. Partial locations retain
  the missing coordinate as unknown. Only valid entries can be saved.
  Technical details contains derived numeric
  file/rank inputs and read-only horizontal/vertical perspective and ranged elevation,
  with **Unknown** and a reason when calibrated angles are unavailable.
  These are capture inputs, not editable output labels. Camera-relative
  coordinates remain in technical details.
  Square colour and square name are editable capture corrections and save
  immediately without reviewing output labels. A known name also sets colour;
  conflicting colour edits are rejected with guidance to correct/clear the name.
  Both datasets show **unverified** square-local **Horizontal perspective**
  (Left/Middle/Right), **Vertical perspective** (Front/Middle/Back), and
  **Elevation** directly in the main input panel. Middle spans -15 through
  +15 degrees on each axis. Front/back refer to the displayed crop's bottom/top
  edges, not White/Black sides. Elevation choices show their ranges:
  Shallow (0 to <30 deg), Oblique (30 to <70 deg), Overhead (70 to 90 deg).
  These descriptions never substitute for
  numeric angles. Technical details remains read-only. Input revisions preserve
  previous values/provenance; failed writes restore stored selections.
  Images display White at the bottom using recorded orientation. **White in
  source** permits a remembered per-example viewing correction, including for
  older hand/demo examples; unknown orientation is explicitly marked.
  Perspective words rotate with the display and save back in source axes.
  Stored pixels, square identities, and output review status remain unchanged.
  Recorded previews remember manual orientation per image/grid contents.
  Piece type offers king/queen/rook/bishop/knight/pawn/none/unknown for future
  recognition training. New captures prefill it from the accepted logical
  position; existing records without a type remain unknown. Type, colour, and
  occupancy save atomically and consistently. Empty/Occupied toggling restores
  the previous type/colour only within the current picture. This adds data
  labels, not a new neural model or gameplay authority.
  There is no redundant **Images** text row. **Previous/Next** stop at the
  filtered-list boundaries without wrapping. A horizontal scrollbar directly
  beneath the image moves quickly through the filtered pictures and remains
  synchronized with the current picture. **First** jumps directly to the first
  matching picture without changing the active filters.
  Hand observations show only **Current observation** and the
  **Current obstruction** label. Hand training data has no linked reference
  image or reference-validity control. Failed writes restore stored selections
  and report the outcome.
  Dataset, date, and label-state filters are shown next to each other without
  a separate **Label:** caption. One **Start recording / Stop recording**
  toggle replaces separate start and pause controls. The coloured
  **Stop recording** button is the sole recording-state indicator; no separate
  **RECORDING** label duplicates it. Hand recording captures immediately and
  then once per second without depending on gate transitions.
  Primary labels are displayed with shortcut numbers. For hand detection these
  are **1: clear**, **2: crossed**, and **3: unknown**; the numbers are UI
  shortcuts and are not stored as model labels. Pressing a number saves the
  semantic label and immediately shows the next matching image without wrapping.
  The labelling area shows the latest image by default and provides
  **Today / All dates** and **Unlabelled / Edge cases / All labels** filters.

The replacement controls and data contracts are defined by
[Whole-Board Vision Data, Training, and Recognition](./chessboard-vision-training-specification.md).

### 2.1 File

- **Settings...** opens the settings dialog.
- **Exit** closes the application through the normal window shutdown path.

### 2.2 Camera

- **Take snapshot**
- **Resume live camera**
- **Show live preview**, a persistent checkable choice that defaults to off.
  The focus dialog and the projector focus pattern always show the live
  preview. See
  [move-detection-performance-specification.md](move-detection-performance-specification.md).
- **Reset pieces to starting position**, visible only when automatic
  starting-position reset is disabled.
- **Reconcile physical board** is temporarily disabled while reconciliation is
  under further development. Its implementation remains available for later
  re-enablement. Automatic reconciliation entry points are disabled by the
  same feature gate, and no reconciliation marks are projected.

### 2.3 Game

- The menu shall be flat and contain no submenus.
- **Offline legal game** is the normal local-play action.
- **Connect / Disconnect** and **Open selected game in browser** expose the
  Lichess commands directly.
- Each ongoing Lichess game shall appear as a direct checkable action after the
  static Lichess commands. A disabled placeholder shall be shown when no game
  is available.

**Board setup / diagnostic** shall be a checkable action in **Diagnostics**,
mutually exclusive with **Offline legal game** even though the actions are in
different menus. It is reserved for arbitrary position setup, camera diagnosis,
and recovery when no legal history is active; it shall not be presented as an
equivalent gameplay mode. Entering it immediately removes any projected
Offline or Lichess edge clocks.

The interaction pane shall provide a visible **Start new Lichess game** button
for the existing computer-game setup, in both offline and Lichess modes. The
player uses the separate browser for ongoing-game controls. The connection
command remains in the Game menu, and the application's
synchronization and connection status remain in the interaction pane.

The new-game button shall be available while no Lichess game is loaded and
after the loaded game has finished, but not during active play or while a
creation request is pending. It shall open a native AI-game setup dialog with
level 1 through 8, player color, and clock choices. The dialog shall be
prefilled from the persistent defaults in File > Settings > Lichess; initial
defaults are level 4, White, and 10+5. Changes made only in the setup dialog
apply to that game and shall not replace the persistent defaults. Confirming
shall create a standard game through the authenticated Lichess AI challenge
API outside the UI thread. Cancelling shall make no state or network change.

When the account event stream reports the selected game finished, or polling
removes it from the ongoing-game list, the cached game state shall become
terminal before the new-game button is enabled. Stale `created` or `started`
state shall not block a replacement
game after resignation or another terminal outcome.

After Lichess confirms creation, the application shall persist and follow the
returned exact game ID. Rejected and uncertain
creation outcomes shall be reported explicitly without a browser fallback or
success-shaped local game.

When connection discovers multiple ongoing games and the exact remembered game
does not identify the intended selection,
the application shall open a modal game chooser. The chooser shall identify
each game by opponent, player color, and side to move rather than using the game
ID as its primary label, and shall show the current board position for the
highlighted choice. Confirming selects and persists that exact game. Cancelling
leaves every game unselected and shall not reopen the same chooser on every
poll; a changed ongoing-game set may prompt again.

### 2.4 Projector

- **Open projector black**
- **Show focus pattern**
- **Black projector**
- **Close projector**
- separator
- **Project 8x8 grid**
- **Project all 64 squares**

### 2.5 Calibration

- **Focus and point camera** submenu
  - **Cropped to previous calibration...**
  - **Full screen (not cropped)...**
- **Simple calibration (pattern only)** (fast rough mapping; no Gray code or
  dot validation)
- **Calibration without dots** (coded discovery and board-cropped Gray code;
  no dot validation or local refinement)
- **Full calibration** (works with or without pieces on the board)
- **Validate calibration**
- **Cancel calibration**

Reduced calibrations shall be identified and stored as unvalidated rather than
receiving synthetic zero-error validation results. Full calibration remains
the authoritative accuracy path: its independently projected dots measure
residual camera-space error and permit bounded local mesh refinement. The
empty-board, populated, and quick-realignment calibrations have no menu action.
Existing availability rules shall continue to enable and disable the matching
menu actions.

### 2.6 Diagnostics

> **Vision diagnostics transition:** The Hand AI, separate Occupancy AI, and
> separate Piece Colour AI controls below describe the implementation being
> replaced.
> They are removed rather than adapted when the whole-board Board Recognition
> AI and replacement Obstruction AI are integrated. Non-vision diagnostics in
> this section remain unchanged.

- The always-visible **Diagnostics** menu shall contain **Capture raw camera
  frame**.
- The command shall copy and save the latest camera frame through an
  independently testable capture service. It shall not run board detection,
  change the displayed preview, alter gameplay, operate the projector, or
  change calibration.
- A successful capture shall use the existing bounded diagnostic-capture
  storage and report the exact `diagnostics/<capture-directory>` location in
  the camera status. Its metadata shall identify the active camera and record
  that no board-detection result belongs to the raw capture.
- If no camera frame is available, the command shall save nothing and report
  that condition in the camera status. Storage failures shall be shown
  explicitly and shall not be reported as successful captures.
- The same menu shall contain checkable **Show physical occupancy only**,
  defaulting off on every launch. While enabled, the normal Physical position
  board hides retained piece identities, selected/last/guidance squares, and
  illegal/reconciliation markings, and draws the existing large black centre
  dot on every currently detected occupied square. The toggle changes only
  rendering: all hidden state remains current and is restored immediately when
  disabled.
- The same menu shall contain checkable **Hand AI percentage test**, defaulting
  off on every launch. Enabling it loads the trained ONNX hand model and reports
  activation errors explicitly.
- While enabled, it shall project the current crossing probability as an
  integer from 0 through 100 in the middle of the board and show
  probability/threshold status without affecting gameplay. The number shall be
  red at or above the active 30% diagnostic threshold and white below it, and
  shall be removed when the test is disabled. When hand recording is also
  active, uncertain predictions around that threshold shall mark those
  unlabelled samples as edge-case candidates for rapid review.
- The same menu shall contain checkable **Occupancy AI live test**, defaulting
  off on every launch. Enabling it automatically enters Board setup / diagnostic
  mode and performs one initial clean measurement. It does not refresh on a
  timer. Deterministic board-edge hand entry removes the previous results;
  confirmed departure starts a one-second clean measurement under normal board
  illumination. Deterministic occupancy and the accepted piece map are not
  references in this mode. Every thresholded AI-occupied square is filled
  white with its probability in black; every AI-empty square remains unfilled
  and shows only its probability in white. The result remains projected until
  the next hand entry. The mode neither assesses correctness nor collects hard
  examples. Disabling it removes the overlay and waits for normal board
  illumination to settle before move tracking resumes.
- Outside the optional projected live-test overlay, Occupancy AI is always the
  sole square-occupancy provider for the normal UI, diagnostic setup, Offline
  games, Lichess synchronization, reset checks, reconciliation, calibration
  empty-square selection, and piece-data recording. Three clean observations
  with two-way per-square agreement are required before a snapshot is
  authoritative. Unknown squares keep the snapshot provisional. The former
  deterministic occupancy classifier is not used as a fallback.
- The same menu shall contain **Retrain Occupancy AI...**. It starts the
  adaptive DirectML trainer with its fixed historical validation benchmark in
  a separate process using the current interpreter and shows complete
  progress/output in a modeless window. The
  action is unavailable during collection, an Occupancy AI live test, or
  another training run. Failure or cancellation preserves the current model;
  success becomes active the next time the live test is enabled.

Acceptance criteria:

1. The menu and command are available without enabling a developer setting.
2. Capturing writes an unmodified copy of the latest frame and camera metadata.
3. Invoking the command never calls the board detector.
4. No-frame and storage-failure paths leave application state unchanged apart
   from their visible status/error reporting.
5. Hand AI testing is non-authoritative, projects a whole-number probability,
   and stops inference and clears the number when unchecked.
6. Occupancy AI testing is non-authoritative, captures before projecting,
   reports all 64 probabilities, and clears the frozen overlay when unchecked.

### 2.7 Silent pop-ups

No pop-up shall play a sound, because the application runs next to a chess
game. Message, warning, error, and confirmation pop-ups shall therefore show
no message icon; Windows plays its alert sound according to that icon.

## 3. Settings Dialog

**File > Settings...** shall open a modal settings dialog with:

- **Devices:** camera and projector display selectors.
- **Chess:** promotion mode with **Auto-queen** and
  **Select promoted piece** choices, plus **Automatically reset a detected
  starting position** and
  **Project turn indicator beside the board**.
  Auto-queen, automatic starting-position reset, and physical turn projection
  remain the defaults.
- **Diagnostics:** the **Save diagnostic snapshots** setting.
- **Lichess:** persistent AI-game defaults for AI level, player color, and
  clock, plus a fresh configured/not-configured check of `LICHESS_TOKEN` from
  the process environment, without displaying or persisting the authentication
  token. Live connection and current-game status shall remain outside Settings.
  Startup status shall use the same environment check and shall not claim that
  configuration is missing when a non-blank token is available.

**Apply** shall apply the selected values while leaving the dialog open.
**OK** shall apply them and close the dialog. **Cancel** shall close the dialog
without applying changes made since the most recent Apply.

The promotion mode shall persist. **Auto-queen** shall immediately interpret a
local promotion as queen promotion once its physical evidence is complete.
**Select promoted piece** shall start the projected virtual-rank selection
workflow defined by the Lichess physical-move synchronization specification.
Changing the setting while a promotion workflow is already pending shall not
change that workflow; the new mode shall apply to the next promotion.

The automatic starting-position reset setting shall persist and default to
enabled. When enabled and no Lichess game is active, the application shall
passively verify live occupancy while the projector is black. A stable standard
starting setup shall automatically trigger the reset even when the application
is already in Board setup / diagnostic mode; the user shall not have to select
Offline mode first. An Offline-mode position mismatch shall use the same live
verification. Once the standard occupancy is provisionally recognized, the UI
shall report that stability confirmation is underway. The optimized passive
check shall normally complete within one second after the board becomes clear,
without weakening the normal occupancy and move-verification detectors. When
complete, the UI shall explicitly report that the automatic reset succeeded
and White may move. When disabled, an incompatible saved Offline game shall
remain pending without an automatic reset or startup dialog. Startup shall
report pending recovery non-modally in the application status. While automatic
reset is enabled, the Camera menu shall hide **Reset pieces to starting
position** because the command is redundant. The command shall reappear when
automatic reset is disabled. If an automatic startup check does not find the
standard setup, it shall also report pending recovery non-modally. The recovery
dialog, including its **Reset to starting position** choice, may open only
after the user explicitly selects Offline mode to resolve the mismatch.

The physical turn-indicator setting shall persist and default to enabled. When
enabled during an active Offline or Lichess game, the projector shall show one
white dot on the continuation of the h1-a8 diagonal: half a square beyond h1
for White's turn and half a square beyond a8 for Black's turn. Board
orientation shall transform those logical corners to their calibrated physical
corners. The dot shall remain outside the calibrated 8x8 evidence area, shall
not block camera move processing, and shall remain steadily visible through
move guidance, correction, reconciliation, promotion, blackout, settling, and
other temporary gameplay projection modes. Those transitions shall never blink
or temporarily suppress the dot. Calibration patterns and calibration blackout
may suppress it. A turn transition may be delayed until the newly authoritative
side is ready for presentation, but the displayed side shall not alternate.
No dot shall be shown in Board setup / diagnostic mode, while the Offline side
to move remains unresolved, or after game completion.

The dialog shall be populated from the current live selectors each time it is
opened so camera and screen hot-plug changes remain authoritative.

Camera and projector choices are persistent identities, not availability
hints. Startup and hot-plug handling shall never replace a remembered choice
with the system default, first available camera, primary display, calibrated
display, or any other available device. If the remembered device is absent or
switched off, its persisted identity shall remain unchanged, the corresponding
live selector shall have no active replacement, and dependent operations shall
remain unavailable. If that same device returns, the application may reattach
to it automatically because the selected identity has not changed. Only an
explicit user choice in Settings or an explicit camera command-line selector
may replace the persisted identity.

The Devices tab shall list the remembered camera and projector even while they
are unavailable, label them as unavailable, and keep those entries selected.
Available alternatives may also be listed, but merely opening, applying, or
accepting Settings without choosing one shall not replace the remembered
identity. Human-readable device labels shall be persisted alongside hardware
identities when available.

Opening Settings shall refresh Qt's current display enumeration before
building the Devices list. The application shall not rely solely on startup
enumeration or screen-added notifications, because Windows may activate a
connected projector without delivering that notification to the running Qt
window.

While Settings is open, the projector dropdown shall remain subscribed to
screen-added and screen-removed events. A projector reported by Qt shall appear
in the dropdown immediately without closing or reopening the dialog, while the
currently selected identity remains unchanged until the user explicitly
chooses and applies another display.

The diagnostic-snapshot checkbox, the live-preview choice, and the selected
Lichess game ID shall also persist. A remembered Lichess game may be restored only when that exact game
is still present in the ongoing-game list; the application shall not replace a
remembered game with a different ongoing game. When no game has previously
been selected, the existing single-ongoing-game automatic selection may become
the remembered choice.

Transient operational state shall not persist. Startup shall not resume a
Lichess connection, projector output other than black, calibration,
validation, reconciliation, a frozen camera snapshot, or any one-shot command.
Automatic startup connection requires a separate future opt-in preference.

## 4. Main Window

The main window shall retain:

- Camera preview.
- Physical and Lichess boards.
- Turn indicator.
- Calibration progress and state indicators.
- Camera, detection, projector, alignment, occupancy, piece, Lichess
  connection, and synchronization status text.

The main-window placement shall persist on a normal close and restore after
the next startup. The application shall store the named screen, position
relative to that screen's available area, normal size, and maximized state.
Qt's native geometry state shall remain a fallback when the named screen or
explicit placement is unavailable. If all stored placement data is absent or
invalid, the application shall use its default 1500-by-900 size.

The lower-left interaction panel shall use a minimum 12-point font for its
turn indicator text, calibration state, progress text, status messages, and
instructions so they remain readable at the normal operating distance. This
font increase shall not enlarge text rendered inside the camera preview or
either chessboard.

The removed main-window controls shall not leave empty button, selector, or
interaction rows.

## 5. Failure Handling

- Invalid or unavailable settings selections shall preserve the persisted
  device identity and shall not select a substitute.
- Normal startup shall select Offline legal game unless an active Lichess game
  or pending Offline recovery requires another state. Board setup / diagnostic
  is temporary and shall not persist as the next-launch mode. The last valid
  Offline FEN and clock state remain persisted while diagnostic mode is active.
- If the saved offline legal position and restored accepted physical position
  differ, startup or an attempt to activate Offline legal game shall first
  verify the live physical occupancy automatically. If it is the standard
  starting position, the application shall perform the Reset to starting
  position behavior without prompting and be ready for White's first move.
  Otherwise it shall show an explicit modal explanation and offer:
  - **Restore saved offline position:** retain the saved legal game and enter
    correction guidance until the physical board matches it.
  - **Reset to starting position:** verify the standard physical setup, reset
    both logical and physical game state, and then activate Offline legal game.
  - **Start Offline game from current position:** retain the accepted physical
    position, infer home-square castling rights and any unique physically
    plausible en-passant target, and activate Offline play without choosing a
    side to move until the first accepted move identifies it.
- Closing or cancelling the mismatch dialog shall make no mode or persisted
  state change. Merely detecting a mismatch shall never rewrite the persisted
  mode.
- Existing command-level warnings and errors shall remain authoritative.
- A disabled command shall remain visible but unavailable in its menu.
- Lichess credentials shall continue to come from the existing environment
  configuration and shall never be copied into application settings.

## 6. Acceptance Criteria

1. Every former main-window button is available as a menu action.
2. Menu action text and enabled state follow the existing command state,
   except that **Reconcile physical board** remains disabled.
3. The active rules mode and active Lichess game are represented by checked
   menu actions.
4. File > Settings supports Apply, OK, and Cancel semantics for device and
   diagnostic settings; Offline play is selected in Game and temporary Board
   setup is selected in Diagnostics.
5. No operational button grid or device/rules selector remains in the main
   interaction panel.
6. Existing camera, projector, calibration, game, and Lichess behavior remains
   unchanged except that manual and automatic reconciliation are temporarily
   disabled.
7. Text in the lower-left interaction panel is rendered at no less than
   12 points.
8. Camera, projector, the last Offline game, diagnostic snapshots, and exact
   Lichess game selection persist; unavailable identities are retained without
   substitution. Temporary Board setup mode does not persist. The promotion
   mode also persists and offers **Auto-queen** and **Select promoted piece**,
   with Auto-queen as the default.
9. Connection and in-progress hardware operation state does not persist.
10. Remembered unavailable camera and projector identities remain visible and
    selected in the Devices tab.
11. A normally closed main window reopens with its previous screen, position,
    size, and maximized state.
12. A compatible saved Offline legal game reopens in Offline legal mode.
13. An incompatible saved Offline legal game first performs automatic
    starting-position verification when that setting is enabled; a confirmed
    start activates Offline legal mode, while any other setup remains pending
    in Board setup / diagnostic with non-modal status. Startup never opens the
    recovery dialog.
14. Disabling automatic starting-position reset restores the Camera-menu reset
    action and bypasses the automatic verification attempt. The recovery
    dialog opens only after explicit Offline-mode selection.
15. Game has no submenus; active Lichess games are direct actions, and Board
    setup / diagnostic appears in Diagnostics.

## 7. Validation Status

The implemented menu bar exposes File, Camera, Game, Projector, Calibration,
and Diagnostics menus. Game is flat, active Lichess games are direct actions,
Board setup is under Diagnostics, and normal startup restores Offline play
rather than temporary diagnostic mode. The complete automated suite contains
723 passing tests, including the direct placement and ordering of both
projector test-pattern actions, transactional selector-copy behavior, existing UI
state transitions, reconciliation controls, and the readable interaction-font
minimum. Token-status coverage confirms configured and missing environment
states without exposing credential values. Device-selection coverage confirms
that unavailable remembered hardware never causes a camera or projector
substitution. Preference coverage confirms diagnostic snapshot persistence and
exact Lichess game restoration without selecting a replacement. An offscreen
full-window smoke check also confirms that the complete Qt window constructs
the expected menu bar and File > Settings action. Projector-refresh coverage
confirms that current Qt display enumeration replaces stale cached availability
without changing the remembered selection. Window-state coverage confirms that
placement is written only on an accepted close and restored through the named
screen when it remains available. Auto-queen and Select promoted piece are
implemented persistent promotion settings. The local projected virtual-rank
workflow is automated-test validated and awaits live camera/projector
acceptance. The setup-mode rename, explicit offline-position recovery dialog,
camera-confirmed saved-position restoration, verified starting-position reset,
passive stable-start detection, conditional reset-action visibility, and
no-silent-downgrade behavior are implemented and automated-test validated;
live automatic-reset and recovery acceptance remains pending.
