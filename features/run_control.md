# Run Control (W34) ✅ backend + tab · Linux (POSIX) to start runs

Tab `#/launcher` ("Run Control"). Backend `backend/gtdebug_backend/launcher.py` (mechanism: gates, runner, form memory) and `integrations/gtwb_integ_ref/launch_commands.py` (the command table, read by name through the plugin manifest), routes `ext/launcher.py`
(`/api/x/launcher/`). Frontend `frontend/js/tabs/ext/launcher{,_api,_logic}.js`, the card's lines `launcher_card.js` and the command list `launcher_picker.js`
(both with the pure logic in `launcher_calm_logic.js`), the next step after a run `next_steps.js` (scene facts: `scene_facts_{logic,open}.js`, the
night: `overnight_{logic,open}.js`).

## What it answers
- Can I start a sensor export, a data check or a model validation from the workbench, without a terminal?
  (Yes: pick a command, adjust its options, press Start.)
- What is running right now, how far along is it, and what does its log say? (Runs list + live log.)
- How do I stop a run, or the leftovers of an earlier one? (Stop button; Processes panel with "Stop stale leftovers".)
- Where is the result? ("Open in Sensor Player" for exported runs; the report files of a validation run.)

## How it works
- **The same scripts as the terminal.** Every command is one of `commands/*.sh`. A run started here writes the
  usual run folder `artifacts/command_runs/<date_time>_<script>/` (`log.txt`, `command.txt`, `env.txt`, `pid`,
  `exit_code`, `report/`), and runs started in a terminal appear in the list too.
- **Radar scans per sensor** (Capture, advanced; `EVAL_RADAR_FRAMES`, empty = model default 6): sets how many of the newest radar scans per sensor the voxelizer keeps (decision 0008). Not 6 = a what-if run; the run picker shows " · radar k=N".
- **Finding a command**: "All commands" opens the list with the search box "What do you want to do?". Type what you want ("play", "facts",
  "recompute", "night"): one list, best match first; arrow keys move, Enter takes the first or the focused one, Esc clears the text and then
  closes. Each command says in one line what you get (`goal`) and has more search words (`keywords`), both in the command table.
- **The run card**: commands with a Config (Evaluate, sensor data, mirror, data checks, Overnight, What-if server, batch-size bench) or with a
  results store (Build scene facts) show one closed line per thing a run is about: Recent setups, What to do, Config, Checkpoint, Data, Results
  store, Amount, Options, and required folders. Each line shows its
  value; a click opens its editor and closes the others. A file that is gone, a source without the split and an empty required field are said on
  the line. Start with a wrong value opens the line, marks the field and shows the message under it. Commands with a preset, or with
  neither a Config nor a results store, keep the plain form.
- **After "Build scene facts"**: a finished check reads "checked" (not "finished") and offers **Build now**, which starts the build with the
  options of that run; a try offers **Open in player** and **Build all**; a build offers **Open in player**. Open in
  player saves the store, dataset folder and split and opens the original data at the first sequence that has facts. While a build of the same
  store runs, a check or a try offers no second build and names the running one; after it, the check says so and offers Open in player. A run
  started in a terminal has no saved options: its row knows the mode and the store from its command line, and the text says what to set in the form.
- **From the facts to the model**: a finished build also offers **Add a model**. It opens "Overnight" with the data folder, split, dataset
  name and version of that build, its store as **Sensor state, read-only** and `<store>_results` as
  the results folder (every run makes a folder of its own in it, named by date and time), set to Rehearse, and starts nothing: choose the config and the checkpoint, then Start. What an old run does not say is
  named above the form.
- **Checkpoint by training run id** (Overnight): type the **Training run id** and the form takes `last.ckpt` of that training, or another checkpoint of it that you
  choose. Not on this machine yet: **Download checkpoint** (only the checkpoint; "Another checkpoint ..." lists the others), with progress and Cancel; the form is
  filled when it is there. Start stays off until the file in the form is a checkpoint of that training. **Continue** and **Run the night** wait up to 15 s for that
  look (also after the page was loaded again) and say why when they do not start. Leave the id empty to use any local file, as before.
  Model Forensic missing or not confirmed: one sentence and **Open Model Forensic**; its confirmation and its limits are the same as on its own page
  (`features/mf_bridge.md`). The id and the file name are stored with the results: the line under the model picker, the picker, the player, the report and the
  exports read "training 3f9a12c0, last.ckpt (hash)". Another file with the same training and name (the training went on) is said by the check before the GPU
  starts, in the summary and in the results. Code: `training_run.js`, `training_run_logic.js`; tests: `tests/frontend/test_training_run.js`.
- **After "Overnight"**: a check reads "checked, nothing evaluated yet" and offers **Rehearse**. A rehearsal says what came out (sequences, frames, frames
  linked to the facts, kept and failed ones; a stopped one says how many parts are done) and offers **Show results** and **Run the night** (same options; it asks first, because it takes hours). A night offers
  **Show results**. That button sets the results store, dataset folder and split and opens Query & Cohorts at the weak spots of that model run.
  Beside it, **Report** makes the page about that run, as the button of the same name in Query & Cohorts does (it sets the same store first). A run
  that ended with problems or was stopped says so, names the first problem (a click shows its line in the log) and offers **Continue**; after a failed
  check there is nothing to continue, only the form to correct. The row of a night that ended with a warning still reads "failed" (exit code 1).
  When nothing was evaluated it says so with the reason, and **Evaluator log** opens the end of the log of the part that failed.
- **Tune** (What to do, in Overnight): tries speed settings on a few recordings, large values first, leaves out what the results before have answered, and says what holds the evaluation up; the form then asks for no results folder. The end of the log
  says the bottleneck and the fastest setting; the table is in the report `tuning.txt`. The number of loader processes is saved beside the settings of the workbench
  (`overnight_tuning.json`) and used by a rehearsal or night whose **Loader processes** is on auto. Code: `tools/sensor_state/tune.py`, `night_tuning.py`; tests: `tests/night/test_tune.py`.
- **One folder per model**: with "Sensor state, read-only" the scene facts are never written, and everything of the model is in its results folder: deleting the folder
  deletes the model. "Show results" opens that folder (setting `sensor_state.results_folder`; the scene facts still come from `sensor_state.store_folder`, never from
  the path in the folder's `link.json`). **Take over an earlier model run** copies a run out of a shared store into a folder of its own, without a GPU; when it was
  matched to other scene facts (exit code 1), the end of the log offers **Match again (CPU)** (`take_run_logic.js`).
- **One store, one run**: Start refuses a scene facts build or try and an overnight run when a live run writes to the same results store (they share work
  files), and names that run. Other stores can run side by side; a scene facts check writes nothing and is always allowed.
- **The end of the log** says what came out ("5 of 5 sequences · 5849 labelled objects") with the next step as a button beside it; the ▶ of the row in the
  Runs table does the same.
- **Progress of a night** stays under the log: sequences with results out of all (the running part counts live), the time to go for the step, the steps of the run, and where the running
  part is (start-up, read, inference, write) with its times. Point at the part for the shares of the whole run. The run writes `progress.json` in its run folder
  (`tools/sensor_state/night_progress.py`; the live count comes from `lean_run.py`), drawn by `night_progress.js`. A run started before an update has no bar.
- **Levels of the log**: *Debug*, *Info*, *Warnings*, *Errors* above the log, each with its number of lines, are switched on and off one by one, in any mix; *All* shows everything, a
  double-click only that level.
  A line that names its level keeps it (`DEBUG ...`), the others follow the rules of the colours; a traceback stays with its error. The search looks
  only at the lines shown; a click on the first problem shows all lines again when its line is hidden. Code `log_levels.js`, tests `tests/frontend/test_log_levels.js`.
- **Search the log**: the field in the head of the Log card marks the matches; Enter / Shift+Enter step through them, Esc clears, "only matches" hides the
  other lines. While a search is on, the log does not jump to its end. Only the loaded lines are searched (the newest of a long log).
- **Options are a form, not a command line.** Each command has a fixed set of options (config, split, sequences,
  frames, checkpoint, local data root, …), each checked by kind (number, split name, existing file, stage list, …).
  They reach the script as environment variables; values chosen in the form win over `commands/env.local.sh`
  (`GTWB_LAUNCH_VARS` in `commands/_common.sh`), and `env.local.sh` provides the defaults shown in the form.
  "Terminal command" shows the same run as a command to copy.
- **Source = Recording (.scene)** (W37-0, decision 0005): 'Evaluate a checkpoint' has a fourth Source that runs the
  model on a raw `.scene` recording (or a YAML list) without a Loomy dataset. Choosing it shows the Recording field
  (Browse… lists `.scene`, `.yaml`, `.yml` and folders) and, under More options, the reader options (first frame,
  every n-th frame, syscal JSON, odometry / radar source, mock CalStorage, camera time sync, camera context, raw radar
  fields); Split and Split SHA are hidden and never sent. Recording is required for this Source (checked in the form and
  by the backend), and a recording must exist on the model machine. A Recent setup of a recording remembers the
  Recording path (a missing file greys the row). The What-if model server has no Recording source.
  **Probe a recording** (Setup and checks) runs `18_scene_probe.sh`: no checkpoint, no GPU, answer line
  `GTDEBUG_SCENE_PROBE` in the log. A recording run has no ground truth: the Overview shows unmatched detections but no
  precision / recall (`features/model_capture.md`). Frontend part not run in a browser yet: open
  `/tests/frontend/index.html?base=/static/`.
- **Runs survive a workbench restart.** Each run gets its own process group and session; the list is rebuilt from the
  run folders. Stop sends Ctrl-C to the group (a validation still writes its report), SIGTERM after `STOP_GRACE_S`
  (default 20 s), then SIGKILL, and records `exit_code` 143 if the script did not.
- **Form memory and Recent setups** (2026-12-05, 2026-12-06): every Start is remembered on the workbench machine
  (`<command runs>/_launcher/form_memory.json`, so also after a restart and in every browser; it holds checkpoint and
  data paths, so the runs folder must stay git-ignored; `artifacts/command_runs` is). Three things come from it:
  - **Last values per command**: the form opens with the values of that command's last Start (ⓘ shows "Last run: ...").
    Paths, split SHAs, configs, runs and sequences offer their last 8 values in the dropdown, per field name.
    **Reset** goes back to the defaults (Settings / env.local.sh / built in).
  - **Recent setups** (owner request 2026-12-06: "store recent config / checkpoints / database path (local / azure) ..
    to load the last one"): a setup is the combination **config + checkpoint + source (Azure / local / mirror) + local
    data root**, with the split and split SHAs last used with it. Every successful Start (Evaluate, What-if model
    server, Validate, the sensor data commands, data checks, mirror, head-only re-run) records the one it used, from the
    checked values (absolute paths); a Validate with a preset records none. The closed line **Recent setups** above the fields
    says how old the newest one is and lists the newest 3 when opened (**Show all**); a click, **Load** or Enter fills what applies to this command into the form (a
    source the command does not offer, a split it does not list, and a file or folder that no longer exists are left
    out, and a toast says so; a chosen preset is switched back to Config). A setup made with the `env.local.sh` default
    checkpoint (field empty) clears the checkpoint field on Load; one made by a command without a checkpoint field
    (sensor data) leaves it alone. **☆** pins a setup to the top (at most 10),
    **×** forgets it; 20 unpinned setups are kept. The row equal to the form is marked; a greyed row says why it does
    not fit ("'Validate a checkpoint' has no Mirror source") or that the checkpoint no longer exists (checked on the
    model machine each time the list opens, within 1.5 s per request; "could not check" on a slow disk). The Evaluate,
    What-if and Validate checkpoints now share the checkpoints of the recent setups in their dropdown (they are three
    different variables: `EVAL_CHECKPOINT_PATH` for Evaluate / What-if, `VAL_CHECKPOINT_PATH` for Validate).
  - **Your last setup opens the form**: when you have not changed a form and the newest fitting setup is newer than
    that command's own last Start (or it never started), the form opens with it ("Loaded your last setup · Undo").
    Reset, any edit, and focus in the form stop this; it skips setups whose checkpoint no longer exists and never fills
    an advanced checkpoint whose empty value means something of its own (Head-only re-run: the full run's checkpoint).
  Keyboard: the list is one tab stop; Up / Down / Home / End move, Enter or Space loads, **P** pins, **Delete**
  forgets, Esc closes the list; after a load the focus is on its line. Two workbench processes on one runs folder: the last writer wins. A damaged
  file is kept as `form_memory.json.corrupt-<time>` (one copy, moved only when something is saved) and the memory starts
  empty; a file that cannot be read right now (permissions, a hung mount) is never overwritten. The list is available
  where the file browser is (loopback-bound workbench or `GTWB_ALLOW_LAUNCH=1`).
- **Layout** (2026-12-05): **Start a command** and its **Log** side by side at the top; **Runs** below shows the
  latest 5 (plus anything running and the selected run), **Show all** for the rest; a search or a status filter
  always searches every run.
- **Calm form** (2026-12-05): each command shows its title and one line; the rest is under **About this command**.
  Fields show a label and a control; ⓘ (on hover) explains the field and names its default; a blue dot marks a value
  that differs from the default; on / off options are switches; rarely needed options sit under **More options**.
- **Batch size and data workers, your defaults** (2026-12-05). The **Compute** box of Evaluate a checkpoint and of
  the sensor exports holds **Batch size** (auto or 1-32 sequences side by side, merged into one run) and **Data
  workers**; Validate a checkpoint has data workers only (its stages run one capture at a time). Try values on a run; **Save as my default** under a field stores it in
  **Settings > Compute**, and every form starts from it from then on (the default line says "(Settings)"). Form
  defaults: Settings (when you changed it) > `commands/env.local.sh` > the script's default. Settings > Compute
  also holds the GPU / RAM per capture that auto uses.
- **Validate a checkpoint: a config OR a preset** (2026-12-05). One command replaces the six trifocal / GT
  validation entries and the trifocal dry run. **Use: Config | Preset**: with Config you pick any config (the
  checkpoint follows it: GT configs use `GT_CHECKPOINT_PATH`), data and split; with Preset (Trifocal 1v5r remote /
  local, GT local test data, GT remote) those fields are locked ("set by the preset") and their values are dropped
  before the script starts, so a preset and a config never mix. **Check**: quick (S0-S2), full, chosen stages, dry
  run. The old entries are hidden but still known, so their runs keep their titles and **Re-run** works.
- **Every model config, not two.** The Config option lists all configs registered in the reference's
  `config_collection.py` (65 on 2026-12-04: release, sparse detection, sparse detection ground truth, lanesegnet,
  occupancy, other tasks, utility), grouped like the registry, with a filter box and, under the list, the builder
  function, its module and the override registry of the chosen config (as the Loomy browser's model-config menu).
  The file is read with the Python parser only (`integrations/gtwb_integ_ref/configs.py`): nothing is imported, no torch
  is needed, the reference is not changed; a new config in the registry appears without a workbench change. The
  file is `<reference>/xtorch_usecases/.../configs/config_collection.py` unless **Settings > Model configs > Config
  registry file** names another one (another checkout or branch). Deprecated configs are hidden unless
  `configs.show_deprecated` is on. A value the registry does not know (from `env.local.sh`) stays selectable and is
  marked "not registered". If the file cannot be read, the form falls back to a text field with the two script
  defaults and shows why. `GET /api/x/launcher/configs` returns the list.
- **Sequences and frames** are options of every command that reads data: the sensor exports (`SENSOR_SEQUENCES`,
  `SENSOR_FRAMES`) and the validations (`VAL_SEQUENCES`, `VAL_FRAMES`, per data capture). The runs list shows the
  capture's latest `frame k/N · sequence i/n` line, and the log header shows its plan.
- **Evaluate a checkpoint** (`25_eval_capture.sh`): config, checkpoint, remote / local data, split, sequences,
  frames, split SHAs and capture level. The result opens in Detections with the **Open** button.
- **The GPU is used like the reference's evaluation** (2026-12-04): "Parallel captures" defaults to **auto**. The
  reference evaluates GT configs with `batch_size_val = 8` (8 sequences side by side); the capture runs one frame per
  forward (its hooks need one temporal-memory slot), so auto starts that many captures, each on its own share of the
  recordings, lowered to the free GPU memory (3 GB per capture by default), the available RAM (6 GB each) and the
  number of sequences asked for. The log says what it chose and why. When all finish, the parts are merged into one
  run (sequences moved, not copied). A number instead of auto sets it; 1 = one capture. With one sequence there is
  nothing to share: use more sequences to fill the GPU.
- **Source** (2026-12-06, as loomy_browser's azure / local switch): Evaluate a checkpoint, the live server and the
  validation command pick their data under the config. Each source is a row that says where the data is for the
  chosen config and split: Azure (the config's `dataset_basepath`, dataset name and version), Local folder (the
  config's `local_dataset_basepath`, or the Local data root typed under it, and which splits it holds on this
  machine) and Mirror (the newest complete copy made by 'Mirror a split locally'). The rows come from the config
  itself (`commands/17_data_source.sh` -> `gtdebug_capture.data_source`: builds the config in the model environment,
  reads no index and downloads nothing; some seconds, kept 10 minutes, "Check again" asks again). Each config
  remembers the Source (and local data root) last used with it, on the workbench machine (any browser; a browser's older
  per-browser memory is moved there once). A relative local path is flagged: the capture runs in
  its own run folder, so it needs an absolute Local data root.
- **File browser** (2026-12-06, owner request "a file explorer view for the checkpoint selection so that I can pick
  the checkpoint fast"): the checkpoint, Python, folder and path fields have a **Browse...** button next to them. The
  dialog shows the model machine's folders (the backend's file system, over the SSH tunnel). Left: **Newest
  checkpoints** (a background search of the allowed folders, newest first, with run, step and metric read from the
  reference's file names such as `step=1000-min-val_total_loss_epoch=1.023.ckpt`; cached 2 minutes, **Rescan**
  searches again; it looks 6 folders deep, 4 under home, for at most 4 s and says when it is partial, and it reads
  `checkpoints` / `checkpoints_qat` folders even one level deeper, so Lightning's
  `lightning_logs/version_N/checkpoints` is found), the folder of the field's current value, and the allowed roots.
  Right: breadcrumb and the folder's files (newest first at the start; a click on a header sorts the rows that
  are loaded, 1000 per page, "Load more" fetches the next page), with "only checkpoints" (checkpoint fields only) and
  "hidden files" switches. The Python field shows hidden files at once (an interpreter is often in `.venv/bin`) and
  lists executables and files named `python*` after the folders, highlighted as "interpreter". Keyboard: Up / Down / Home / End / PageUp / PageDown move,
  **Enter** opens a folder or picks a file, **Backspace** goes up, typing filters the list (Enter in the filter opens
  or picks the selected match, else the first one, after applying what you typed), **Esc** clears the filter and then closes. A pick fills the field exactly like typing
  (marked as changed; kept as a recent value at the next Start), and each field remembers the folder last used (this one stays per browser, in localStorage).
  Folder fields choose with "Use this folder". Allowed folders: those of the `env.local.sh` path values and of the
  recent values (the folder of a checkpoint plus the experiments folder above a `checkpoints` folder), the setting
  **Settings > Model configs > Checkpoint folders** (`model.checkpoint_roots`, add your experiments folder there),
  your home folder and `artifacts/` (listed, not searched). Folders at the top of a file system (`/`, `C:\`, `/data`)
  are refused as too broad and listed as skipped. The roots cannot be widened from a request; they change only
  through those files and the setting (whose write routes need a JSON request from a loopback origin). Needs the
  backend (not mock mode).
- **Model batch** (2026-12-06): at levels minimal, standard, detailed and full the batch size is now the batch of
  the model itself, in ONE capture: one sequence per batch slot, as the reference's evaluation loader builds it (each
  slot is a stream of one recording, refilled with the next recording when it ends; the model keeps and resets its
  temporal memory per slot). The hooks capture every slot into its own frame; filters (sequences, frames) apply per
  slot; the loader pads the last batches with dummy frames instead of dropping recording tails. Explain, patches,
  the flight recorder and saved head inputs need one frame per forward, so for them the batch size still means
  captures side by side. "How to batch" (advanced) forces one way; `gtdebug_capture.compare_bundles` checks that
  a batched capture gives the same detections as one frame per forward (it matches frames by recording and source
  frame). The loader cuts a recording at frame-index gaps into pieces, and two pieces can run in two slots at the
  same time: the later piece is then written as its own sequence "R (part 2)". Data workers work with the model
  batch (the loader builds the batches across workers); a slot going back in its recording stops the capture.
- **Head-only re-run** (`27_head_replay.sh`): re-runs only the fusion head of a full evaluation that saved its head
  inputs, with fewer queries, a sensor dropped, ego motion off, top-k, … (features/head_only_rerun.md). The Change
  list follows the chosen run: presets of a sensor the run does not have (drop_lidar on a 1v5r run) are greyed out and
  refused at Start; `radar_off` (only runs with radar query slots; approximate, see features/head_only_rerun.md) switches off the radar features and the radar queries, `drop_radar` only the features (on a run without radar queries: the whole radar path).
- **Split SHA(s)** on every command that reads Loomy data: only the recordings of those split SHAs (`split_hash` of
  the dataset index, as in the Loomy browser); the config's own recording filters still apply first.
- **Validation captures**: a validation run's **open a capture** menu links a capture into `artifacts/runs` as
  `<validation id>.<capture>` (a symbolic link, nothing copied) and opens it in Detections.
- **One GPU run at a time** by default: starting a second GPU command asks first (two runs share the GPU memory).
- **Progress**: status, elapsed time, frames written and the last heartbeat or log line per run; the log follows new
  lines and colours errors, warnings and heartbeats.

## Managing runs
- The **Runs** table (full width at the top) lists every run folder, started here or in a terminal: search (command,
  run name, exported run, capture), status filters with counts (All, Running, Finished, Failed, Stopped), sortable
  columns, relative start time, duration, and a progress bar where the capture reports `frame k/N`.
- A command started here is a row at once (tag *starting…*), before its run folder exists; the Log follows it and
  switches to the run folder when the script has created it. A job that ended without a run folder stays as a row
  (tag *no run folder*) with its console output until **✕** removes it. **■** also stops such a job.
- **▸** unfolds a row: folder, command, start, time, exit code, process group, plan, frames written, exported run,
  captures, report files and the last lines; **Fold all** folds them again. The unfolded rows are kept while the tab is
  open.
- Per run: **▶** opens the exported run in its tab (Sensor Player or Detections), the capture menu opens a validation
  capture, **↻** runs it again with the same options (runs started from Run Control; the options are saved in
  `<runs root>/_launcher/<job>.json` and the run folder's `env.txt` names the job), **■** stops it, **🗑** deletes it.
- Delete (one run or the selected ones) first shows the backend's dry run: what is removed and its size. Optionally
  also what the run produced (the exported bundle, a validation's capture folder and its workbench links; a warning
  when another run reuses the same export). Running runs and the workbench's own run are never deleted; only paths
  inside `<workspace>/artifacts` are touched. Deleting works on any OS; it needs a loopback-bound workbench.
- Every command gets its own run folder: `commands/_common.sh` clears an inherited `RUN_DIR` (a run started from the
  workbench, itself started with `60_workbench.sh`, used to write into the workbench's run folder).

## Safety
- Starting and stopping need a **loopback-bound** workbench (`127.0.0.1`, the default; use an SSH tunnel from the
  laptop, `features/remote_access.md`). On a server bound to another address they are off unless
  `GTWB_ALLOW_LAUNCH=1` is set where the backend runs.
- Every request must use the loopback Host (blocks DNS rebinding); starting or stopping needs a JSON request from the
  workbench's own origin (blocks cross-site requests).
- Only the commands in the catalog can be started; there is no free command line and no shell between the form and
  the script. The workbench's own process group is never stopped.
- On Windows the tab lists runs and logs, but starting is off (POSIX process groups are needed).
- The options of a run (`run_values`, and the store and dataset paths in `facts` of a scene facts or overnight row) pass the gate of the Recent setups: only on
  a loopback-bound workbench (or `GTWB_ALLOW_LAUNCH=1`); `run_values` also refuses cross-origin requests. Elsewhere a row says only the mode.
- File browser (`browse_roots`, `browse`, `checkpoints`): reads names, sizes and times only, never file contents. A
  folder can be listed only when its real path is inside an allowed root (see File browser): `..`, absolute paths
  elsewhere and symlinks that leave the roots are refused (a link is shown but cannot be entered; a checkpoint link
  is found only when its target is inside the roots); credential folders (`.ssh`, `.gnupg`, `.aws`, `.azure`,
  `.kube`, `.docker`, `.password-store`, `.netrc`, `.pki`, `.git-credentials`) are never listed, even with hidden
  files on. The roots are computed on the server: no request parameter widens them, and `$VARS` in a request path are
  not expanded. It works on any OS but only on a loopback-bound workbench (or `GTWB_ALLOW_LAUNCH=1`), and these three
  routes also refuse a request with a cross-origin `Origin` header and a browser's `Sec-Fetch-Site: cross-site` /
  `same-site` (so a frontend served from another loopback port, the `?api=` client mode, is refused too) (the other GET routes are unchanged); the settings write routes (`PUT /api/settings`, `reset`, `auto`,
  `import`, `schema`, ...) need JSON (and, on a loopback-bound server, a loopback Origin, like the Run Control POSTs; features/settings.md). With `GTWB_ALLOW_LAUNCH=1` on
  a server that is not loopback-bound an Origin equal to the Host is accepted, which does not stop DNS rebinding:
  use that only on a trusted network. Work is bounded (20000 entries per listing; the search has a time, depth,
  folder and fan-out limit, runs in the background, and a search thread that hangs is reported as an error and never
  joined by a second one; the roots are remembered 5 seconds). A directory read on a hung network mount cannot be
  cancelled: it holds the request (or the search thread) that touched it, and the first roots lookup after a pause
  can wait on such a mount, but other requests are served by other threads.

## Tests
`tests/backend/test_launcher.py`:
- catalog
- defaults equal the scripts' `${VAR:-default}`
- parameter checks
- request guard
- on Linux: a real start through `_common.sh`, the log, a stop of the group, and protection of the own group

`tests/backend/test_launcher_browse.py`: allowed roots (derivation, too-broad folders, dedupe), listing (traversal,
outside paths, credential folders, hidden, sorts, paging, caps, symlinks), the checkpoint search (order, depth, fake
clock budget, folder cap, skipped folders, fan-out, symlinks), the cached background scanner, and the three routes
over HTTP with the Origin check.

`tests/frontend/test_launcher.js`: the pure logic and the API client.
`tests/frontend/test_launcher_calm.js`: the run card (which line holds which field, what a closed line says), the search, and the drawing of a line
and of the command list. `tests/frontend/test_scene_facts.js`: the next step after a scene facts run and Open in player. `tests/frontend/test_overnight_next.js`: Add a
model, the next step after a night, Show results, Report.
`tests/frontend/test_launcher_browse.js`: the file browser's logic (paths, breadcrumbs, start folders, checkpoint
names, which rows can be picked) and its API URLs.
