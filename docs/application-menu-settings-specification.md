# Application Menu and Settings Specification

**Status:** Implemented and automated-test validated.

## 1. Purpose

The main window shall expose operational commands through a conventional menu
bar instead of permanent button grids. Live status, board displays, camera
preview, turn indication, and calibration progress shall remain visible in the
main window.

## 2. Menu Structure

### Tools: Vision data foundation

- **Run board augmentation experiment...** launches the isolated
  [Board Recognition pilot](./board-recognition-geometric-augmentation-experiment.md)
  from Board setup / diagnostic mode with Lichess disconnected.
- **Board Recognition evaluation...** opens the comparison for an external
  pilot or Phase 2 workspace. Evaluate a row to prepare and score that
  variant, or evaluate all installed variants together. Starting evaluation
  automatically enters Board setup / diagnostic mode and disconnects Lichess
  locally unless another operation must finish first. Opening the table
  alone does not change play.
  Evaluation does not select a gameplay model. **File > Settings > Chess >
  Board Recognition model** selects a loadable evaluated variant explicitly
  or restores the existing default, without leaving the current mode or
  disconnecting Lichess. **Obstruction recognition model**, directly below it,
  uses an evaluated AI variant in all gameplay modes or restores the default
  **Board-edge motion (legacy)** gate. If pending game, calibration, or training work
  blocks the switch, finish it and apply the selection again.
- **Occupation Image Explorer...** is available only under Tools and opens the whole-board review window. It shows the
  canonical camera image beside the FEN-rendered board, permits FEN correction,
  and lets the reviewer include or exclude individual squares from training.
- **Capture occupation error** (`Ctrl+Shift+O`) immediately saves the latest
  camera image and current board position as a draft for occupation review.
  It does not require active gameplay or a move reference.
- **Obstruction Image Explorer...** reviews and corrects stored obstruction
  labels. **Collect obstruction images...** captures operator-labelled clear
  or obstructed views without requiring a trained model.
- **Obstruction AI evaluation...** compares architectures on the existing
  reviewed still images. Evaluate one row or all rows; evaluation does not
  activate a gameplay model. Opening the table does not start training.
- **Record obstruction comparison...** records live edge and shadow AI
  decisions on the same board images. **Review obstruction comparison...**
  opens a saved clip to label individual frames or ranges and compare gate
  behavior. Neither command changes which detector controls play.
- **Select board and piece set...** stores independent positive numeric
  identities for the active physical board and piece set.
- **Automatic capture interval...** configures the number of accepted player
  moves between automatic gameplay occupation captures; the default is ten.
- **Collect gameplay occupation images** and **Collect gameplay obstruction
  images** independently control automatic image saving. Both are on by
  default for existing behavior, and changes persist across restarts.
  These switches do not alter move detection or manual capture tools.
- Separators divide Tools into occupation (collect, review, train, test),
  obstruction (collect, review, train, test), and shared capture settings.
- **Train occupation AI** and **Train obstruction AI** train in the
  background and automatically install their respective model for gameplay
  if it passes the independent-session rollout checks. Restart the app to
  use a newly installed model. Failed checks leave gameplay unchanged.
- **Live test** in **Obstruction AI evaluation...** runs the selected
  evaluated model against the live camera. The dialog also offers
  **Live test latest training candidate**. A white hand is projected between
  the clocks when the tested model reports an obstruction.
- By default, Offline legal games and active Lichess games use board-edge motion for
  obstruction detection without requiring a model. Gameplay reach images
  are saved only if **Collect gameplay obstruction images** is on.
- Board-recognition data is stored in
  `vision-data/board-recognition`; obstruction data is stored in
  `vision-data/obstruction-detection`.
- The complete contracts are defined by
  [Whole-Board Vision Data, Training, and Recognition](./chessboard-vision-training-specification.md).

### 2.1 File

- **Settings...** opens the settings dialog.
- **Exit** closes the application through the normal window shutdown path.

### 2.2 Camera

- **Take snapshot**
- **Resume live camera**, dismisses a frozen image and returns to the UI
  board if live preview is off and no focus preview is active.
- **Show live preview**, a persistent checkable choice that defaults to off.
  Turning it off dismisses a frozen image and returns to the UI board.
  The focus dialog and the projector focus pattern always show the live
  preview. See
  [move-detection-performance-specification.md](move-detection-performance-specification.md).
- **Reconcile physical board** is temporarily disabled while reconciliation is
  under further development. Its implementation remains available for later
  re-enablement. Automatic reconciliation entry points are disabled by the
  same feature gate, and no reconciliation marks are projected.

### 2.3 Game

- **Resync to Lichess** requests an immediate check in addition to automatic
  recovery. It verifies that the physical board matches the active
  server position and refreshes the camera reference without submitting a
  move. If a check is already active, the action repeats the recovery prompt.

- The menu shall be flat and contain no submenus.
- **Offline legal game** is the normal local-play action.
- In **Offline legal game**, click a piece of the side to move and then a
  legal destination to play directly on the UI board. Click the selected
  source again to deselect it. No move-entry command or camera confirmation
  is required. Shift-click projects a square; in other modes ordinary clicks
  still project squares and do not enter moves.
- After a UI move pauses camera tracking, restore the same position on the
  physical board. Tracking resumes automatically once the camera confirms
  matching occupancy. No menu command is required.
- If automatic matching fails after a UI move, **Confirm physical board
  matches** manually confirms the current Offline position. Use it only
  after checking every piece against the UI. The app takes a new reference
  once the camera view is clear; this does not play a move.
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
defaults are level 4, White, and 10+5. Confirming saves the displayed choices
as the shared defaults for future games and restarts, even if the connection
or challenge subsequently fails. With the clock off, retain the selected
initial time and increment for when it is enabled again. Confirming shall
create a standard game through the authenticated Lichess AI challenge API
outside the UI thread. Cancelling shall make no state or network change.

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
- **Reset obstruction baseline** captures a fresh, stable gameplay obstruction
  baseline after the operator clears the view. It does not reset the game or
  the move reference.
- Board Recognition and Obstruction AI runtime failures shall be reported
  explicitly in the visible status area. An unavailable or uncertain
  obstruction result shall block move registration rather than appearing
  clear.

Acceptance criteria:

1. The menu and command are available without enabling a developer setting.
2. Capturing writes an unmodified copy of the latest frame and camera metadata.
3. Invoking the command never calls the board detector.
4. No-frame and storage-failure paths leave application state unchanged apart
   from their visible status/error reporting.
5. Image Explorer opens the current whole-board datasets without changing
   gameplay or projector state.

### 2.7 Tools: occupation AI

These commands are in the occupation section of the Tools menu.

- **Train occupation AI** runs the whole-board trainer in the background.
  Its progress window does not block other app actions. Closing it hides
  progress; choosing the menu item again reopens the current run.
  **Cancel training** stops the run. A successfully published candidate also
  becomes the gameplay model for the next launch if it passes the
  independent-session rollout checks.
- **Test occupation AI** opens a stoppable live projector diagnostic using
  the newest successful test candidate. Predicted White pieces are green,
  predicted Black pieces are red, and empty squares are not highlighted.
  The diagnostic does not use Obstruction AI or register moves.

### 2.8 Silent pop-ups

No pop-up shall play a sound, because the application runs next to a chess
game. Message, warning, error, and confirmation pop-ups shall therefore show
no message icon; Windows plays its alert sound according to that icon.

## 3. Settings Dialog

**File > Settings...** shall open a modal settings dialog with:

- **Devices:** camera and projector display selectors.
- **Projector:** **Board illumination**, **Extra clock offset**, and
  **Show last move above projected clock**. The last-move option defaults to
  off, applies on Apply or OK, and persists across restarts. The
  offset is measured outward from the default clock placement, from 0% to
  400% of one local square width. It defaults to 0%, applies immediately on
  Apply or OK, and persists across restarts. The projected clocks, game
  result, timeout flag, obstruction hand, and turn dot use the same offset.
  The result follows that offset even when the clocks are hidden. The offset
  does not expand the projector's visible area.
- **Chess:** promotion mode with **Auto-queen** and
  **Select promoted piece** choices, plus **Project turn indicator beside
  the board**. Auto-queen and physical turn projection remain the defaults.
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

Starting-position reset is always on and has no Settings toggle or Camera
menu action. It applies in Board setup and during play. If an automatic startup check does not find the
standard setup, it shall also report pending recovery non-modally. The recovery
dialog, including its **Reset to starting position** choice, may open only
after the user explicitly selects Offline mode to resolve the mismatch.

The physical turn-indicator setting shall persist and default to enabled. When
enabled during an active Offline or Lichess game, the projector shall show one
white dot beside the active player's clock position, on its side toward the
board midpoint. It shall follow the clock offset and board orientation.
The dot shall remain outside the calibrated 8x8 evidence area, shall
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
may replace the persisted identity. If the remembered projector is absent at
startup, defer opening its output without showing a modal error. When Qt
reports that same display, open the output in its normal black mode and load
and verify the saved calibration without running calibration. Do not open any
substitute display. Explicitly closing the projector cancels the deferred open.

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
   unchanged except that general physical-board reconciliation is temporarily
   disabled. Server-only Lichess resync remains available as described in 2.3.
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
    starting-position verification; a confirmed
    start activates Offline legal mode, while any other setup remains pending
    in Board setup / diagnostic with non-modal status. Startup never opens the
    recovery dialog.
14. Confirmed starting occupancy resets the local board even in Board setup.
    An active Lichess game with a different position disconnects locally only.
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
