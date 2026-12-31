# Model Forensic tab: page design (2026-12-31)

Goal: one engineer finds an Azure ML run, gets `last.ckpt` + `composed_config.yaml`, presses "Use for recompute".
Setup happens once, or when something broke. Owner's verdict on the old page: "not modern at all, the way we see information".

## The user's path
1. Open the tab. The pill says the truth (`status.state`): ready / needs confirming / not working / not set up / off.
2. If something is in the way, **one** notice under the title says it in one sentence, with the one button that fixes it.
3. Left: search or paste a run id, pick a run. Right: that run.
4. Run is here: "Use for recompute" is the primary button. Run is not here: "Fetch file list", then "Download".
5. Setup is a second view of the same page (button "Setup" / "Done"), not a wall at the bottom.

## Layout
- **Title row:** name, pill, version (dim). Right: Check Azure sign-in, Setup, Refresh.
- **Notice** (at most one, by priority): view-only (LAN gate) > confirm (full program path + "Confirm and allow") >
  state problem (`state_text` + "Open setup") > left-over download ("Kill it").
- **Activity** (only while a job runs or its result matters): one line, Cancel / Dismiss, output behind "Output".
  A failure says one sentence and has one fix button; the output is there once.
- **Runs view:** run list (300-420 px) | run. The run pane is a container: from 980 px it shows
  "On this machine" and "Get files" side by side, so a 2000 px monitor is used; below that they stack.
  A run that is not downloaded shows only "Get files" (no empty card); no numbered empty steps.
- **Setup view:** three cards in a grid (two columns when wide, max 1500 px):
  Model Forensic folder · Python environment · Folders (downloads, checkpoints). Then "Advanced".
- **Python environment:** three radio rows, always: Model Forensic folder / Project root / Another environment.
  Each: short path, one state word (ready, packages missing, broken, not found, not chosen), one sentence why,
  "Copy fix command" when there is one, "Test". Choosing a row saves it. "Back to automatic" when chosen by hand.
  One line: "The code that runs is always Model Forensic's own; the environment only supplies Python and packages."
- **Paths:** `shortPath()` (logic) + `pathEl()` (DOM): relative to a named root ("downloads/…", "Model Forensic/…"),
  else the middle folders become "…"; the file name always stays. Full path on hover/focus (`data-full`,
  components/fullText.js, as Run Control does) and with Copy. Never bold, never wrapped over three lines.

## States
- loading: "Looking for Model Forensic"; backend error: error box with Retry.
- off: one sentence + "Open Settings". no_folder: the Setup view opens by itself, the folder card says why.
- no_program / broken: runs on this machine stay usable (Use for recompute needs no program); search, fetch and
  download are off and say only "Not available until …". The reason is in the notice, once.
- confirm: notice with the full path; everything that starts a program is off until confirmed.
- ready, nothing selected: empty state "Pick a run". List groups have their own empty lines.
- job running: activity line with spinner, thin bar, Cancel; buttons that would start a second job are off.

## Removed or merged
- "ready" from `available` (wrong); the sub-line with the download folder (now in Setup, Folders).
- The failure card no longer repeats the output three times (error + first line + tail + log): sentence + "Output".
- A failed start is not repeated in the search box: the search does not run while the state is not ready.
- "Where the backend looked", environment variables, other programs, clear, saved-to file: under Advanced.
- Stage folder ids of a run: behind "Details" in "On this machine".
- Candidate list with Use/Test for every program: the three rows; any other candidate is under Advanced.

## Kept reachable (nothing lost)
folder: type / browse / detect · environment: choose, custom folder, browse, test, confirm, automatic ·
download folder + "Use what MF uses" · checkpoint folder + forget · clear · repair unreadable file · doctor ·
sync · search · open any run id · checkpoint + configs + all files + filter + presets · place in checkpoint folder ·
clash (replace / keep both) · retry failed files · cancel · kill left-over download · logs · env table.

## Security (unchanged)
Launch gate / view-only notice; confirmation always shows the full program path as text; no field takes a command;
writes go only through the existing routes (`setup` with `path`, `command_id`, `venv`, `cache_dir`,
`checkpoint_dir`); DOM nodes and text nodes only.

## Rejected
- Setup as a right-hand drawer: on 1100 px it squeezes the run pane; on 2000 px it is a third column of noise.
- Tabs "Runs | Setup" as a segmented control: gives a once-only task the same weight as the daily one.
- Keeping setup at the bottom, collapsed: still needs scrolling, and the problem would be far from its fix.
- Auto-fetching the file list on selection: it takes the single job slot and asks Azure without being asked.

## Critique (as a demanding senior designer) and corrections
1. "Three stacked bars (notice, activity, header) is the old noise again." -> one notice at a time by priority;
   when a job failed because the environment is broken and the notice already says so, the activity line drops
   its own hint and button.
2. "Use + Test on every environment row is a button wall." -> the row is the choice (radio); Test is a quiet text
   button; fix commands are copied, not printed in full.
3. "In Setup the notice and the row would both say why it is broken." -> in the Setup view the state notice is
   not shown; the card shows the reason in place, next to the control that fixes it. Confirm stays on top.
4. "A not-downloaded run showing an empty 'On this machine' card wastes the best spot." -> not rendered; a chip says it.
5. "Fallbacks hide contract drift." -> an older backend without `state` / `environments` is rendered from the old
   fields by pure functions (`stateView`, `environmentRows`), tested; nothing is guessed in the DOM code.

## Addition: configs listed twice
A later stage repeats an earlier stage's config. `mainConfigs(files)` keeps one per real step (directly in
`summaries/<folder>/`; a path seen in an earlier stage is a copy); copies stay under "All files". Several real ones in
a stage are named by folder, a repeated step by the end of its run id. Downloaded configs: same rule (`localConfigs`).
