# GUI experience: Overview, header, navigation (design, 2026-12-23)

Non-functional review of the workbench as its user meets it, and an implementable design. No product code was written.
Looked at on an own test server (empty; results store with scene facts and one stand-in model; three captures), 1440x900 and 1024x768, dark and light.
The sample is tiny: this judges layout and meaning, never numbers.

**The user's path:** scene facts once -> a model over the whole dataset -> where is it weak, why, look at the scene -> compare with another model or data version.
**The page that must carry that path is the Overview, and today it knows only captures.**

Words used here: *results store* = the folder with scene facts, model boxes and matching; *capture* = a deep recording of one model on a few sequences (the "run" of the top bar); *model* = one evaluated model in the results store (a "match set" in the API).

---

## 2. Overview

### 2.1 What is wrong today (`frontend/js/tabs/overview.js`)
1. **It is blind to the results store.** It reads only `ctx.data.manifest / summary` of the capture chosen in the top bar (`overview.js:70-75`). With a store that holds scene facts and an evaluated model, the default page says "No run selected. Choose a run in the top bar." and the top bar says "no runs" (`overview.js:69`). The product's main result is not on its first page.
2. **Metadata before meaning.** The first screen is three cards of key / value: run_id, schema, capture code, slot groups, embed dim, feature maps, capabilities, model notes (`overview.js:119-171`). The first number (Totals) is below the fold at 1440x900 and two screens down at 1024x768.
3. **The charts do not answer a question.**
   - Per class: grouped bars of TP / FP / FN *counts* (`overview.js:212-220`). One frequent class sets the scale, the rare classes (the ones that matter) are a few pixels. The same numbers stand in the table above it.
   - Calibration: two y axes, precision left and detections per bin right (`overview.js:249-257`). The count line crosses the precision line and reads as a relation that is not there.
   - "FP hypothesis counts" is a chart of rule hits, labelled "hypothesis", with no next step.
4. **No identity for a screenshot.** The page title is "Run <id>"; the checkpoint and data version are rows somewhere in a card, the thresholds in a card title.
5. **No next step.** Only "Worst frames" leads somewhere, and it is the last card.
6. **Overlaps.** The camera dock (on by default) covers a third of the cards; at 1024 it covers the Model card.

### 2.2 New concept: one page, four questions, in this order
| # | Question | Answer on the page |
|---|---|---|
| 0 | What am I looking at? | identity line: model, checkpoint, config, data name + version, sequences, matching rule |
| 1 | How good is it? | five numbers with their range |
| 2 | Where is it weak? | the three most costly situations, each one click from its objects |
| 3 | Which class, and why missed? | per class table with a recall bar; one bar of the reasons |
| 4 | What next? | at most three buttons |

The id of the tab stays `overview` (default tab, layouts, deep links, tests keep working). The page has two **subjects**, chosen by a segmented control at the top right, shown only when both exist:
`Results store` (default when the store has scene facts) | `Capture` (today's content, re-ordered, see 2.6).

### 2.3 What is shown in each state
State is decided by a pure function `overviewState(input)` in a new `frontend/js/tabs/overview_logic.js` (no DOM):

```
input  = { status, catalogue, catalogueError, captures, live }
  status     GET /api/x/sensor_state                (null when the route is off)
  catalogue  GET /api/x/result_layers/catalogue     (null when it failed)
  captures   ctx.client.runs() without source_kind 'original' and without error
  live       launcher runs whose status is live
returns { state: 'nothing'|'facts'|'one'|'many'|'capture', subject: 'store'|'capture', both: boolean,
          models: Model[] (ready ones, newest first), a: id|null, b: id|null, running: Run|null }
example: overviewState({status:{enabled:true,store:{state:'ok'}}, catalogue:{store:{facts:{recordings:340}},models:[]}, captures:[], live:[]})
         -> {state:'facts', subject:'store', both:false, models:[], a:null, b:null, running:null}
```

| State | Condition | Shown |
|---|---|---|
| **nothing** | no scene facts in the store (or no store) and no capture | Title "Nothing to show yet". Three lines, each one sentence and one button (texts in WP2). Nothing else on the page. |
| **facts** | scene facts, no model | Line: "Scene facts are ready: {n} sequences, {m} frames · {dataset name}, version {id8}". If not complete: "Not complete: some sequences were left out" in the warning colour. Then "No model has been evaluated on them yet." Buttons: **Run a model over the dataset** (primary), Look at the scenes, Add results from a folder. |
| **one** | one ready model | identity line, questions 1 to 4. "compared with" is not drawn. |
| **many** | two or more ready models | as **one**, plus the select "compared with" (default: none). With a second model chosen: question 1 becomes the comparison table, question 2 the list "Better or worse". Models evaluated on another data version are listed in the select, disabled, with "other data version". |
| **capture** | no scene facts, at least one capture; or subject Capture chosen | the capture summary (2.6) |
| **run in progress** | any state, a launcher run is live | one strip above everything: "{command title} is running · started {HH:MM}" and the button **Open the log**. When it ends, the page loads again once. |

A model that is not ready (`state !== 'ready'` or `waiting > 0`) is never silently left out: a line "{name}: boxes are stored, labels not connected yet" with the button **Prepare now** (opens Storage, where the action exists).

### 2.4 Where every number comes from (nothing new on the backend)
| On the page | Request | Backend | Frontend that reads it today |
|---|---|---|---|
| store on / ok, dataset folder set | `GET /api/x/sensor_state` | `ext/sensor_state.py:118-120` | `sensor_state_api.js:53` |
| scene facts: sequences, frames, complete, dataset name; data version; models with name, config, checkpoint sha, date, ready, waiting, synthetic | `GET /api/x/result_layers/catalogue` | `ext/result_layers.py:112`, `result_layers/catalogue.py:264` | `storage_results.js:54-80` |
| matching rule per model (score limit, distances), its data version | `GET /api/x/sensor_state/metrics` | `ext/sensor_state.py:160-163`, `sensor_state_view/results.py:144` | `metrics_view.js:95-98` |
| question 1: recall, precision, F1 each `{value, low, high}`; false boxes and per 100 frames; AP; objects, sequences counted; question 3: rows per class (`by`), `why_missed` | `POST /api/x/sensor_state/metrics/run` with `{text:'', runs:[a], by:'class', client}` (two ids: also `comparison`) | `sensor_state_view/metrics.py:166` (fields `:26`) | `metrics_result.js:63-91` (tiles), `:179-196` (groups), `:198` (comparison); `metrics_logic.js:69` (`forKind`), `:110` (`whyParts`) |
| question 2: top three of "Missed", or of "Better or worse" with two models; the data line | `POST /api/x/sensor_state/metrics/weakspots` with `{runs:[a] or [a,b], kind:'both', top:3, client}` | `sensor_state_view/metrics_weak.py:74` | `metrics_weak_logic.js:8-17, 41-52, 86-92` |
| Report | `POST /api/x/sensor_state/metrics/report` | `sensor_state_view/metrics_report.py:76` | `metrics_report.js:14` (`createReportButton`) |
| run in progress | launcher `runs` | `ext/launcher.py` | `launcher_api.js:45`, live flag `launcher_logic.js:177-179` |
| capture summary | `ctx.data.manifest`, `ctx.data.summary` | unchanged | `overview.js:70-75` |

Rules that follow from the data:
- The module answers per kind of labels and never mixes them. The page shows the kind with the most objects (`forKind`) and says it in the identity line; a two-button switch "automatic | manual" appears only when both exist.
- One calculation at a time (the runner of `metrics.py`): the page asks for the numbers first and for the weak spots when the numbers are there. Both answers are cached by the backend; while calculating: "Calculating ..." and **Stop** (posts `metrics/cancel`), as the weak spot view does.
- A refusal of the backend is shown with its own plain message (`metrics_logic.js:196 refusal`).
- "Synthetic boxes" badge when `catalogue.models[i].synthetic`.

### 2.5 The pieces
**Identity line** (one line, selectable text, the first thing under the page title; it is what a screenshot needs):
`{model name} · checkpoint {sha, 12 characters} · {config name} · data {dataset name}, version {first 8 of dataset_version} · {n} sequences · {automatic|manual} labels · same class within {d} m, score >= {s}`
Missing parts are left out, never "unknown". With a comparison a second line starts with "compared with". The workbench version is in the header already.

**1. How good is it?** The five tiles of the Query view, reused, not rebuilt: Recall, Precision, F1, False boxes (per 100 frames), AP (`metrics_result.js:63-91`; needs `tiles` and `truth` exported or a small exported `headline(view)`). The range bar under each number stays: it is the honest part.
With a comparison: the existing comparison table (model A, model B, change, interval, verdict in words).

**2. Where is it weak?** Three rows. Each: rank, the situation in words, the cost bar, the cost in words ("41 misses more than similar objects"), the mark "confirmed / not confirmed / only a hint" as sign and word. A click opens the Weak spots view with that row's condition (same step as `metrics_weak_logic.js:67 clickStep`). Under the rows: "All weak spots" (link). When nothing qualifies: the module's sentence, unchanged.

**3. Which class, and why missed?** A table: class, objects, found, missed, false, recall with an inline bar, precision. Then one stacked bar "Why missed" with the four fixed reasons and their legend (`metrics_logic.js:10-15 WHY`), counts in the legend text.

**4. What next?** At most three buttons, left to right:
- one model: **Open the worst sequence in the player** (primary) · Report · Compare with another model (only in state many, focuses the select)
- comparison on: **Show what got worse** (primary, opens Weak spots, tab "Better or worse") · Report · Open the worst sequence in the player
"Worst sequence" = first row of `metrics/run` with `by:'recording_key'` sorted by missed; asked for only on the click.

### 2.6 Capture subject: what is moved, nothing is lost
Same cards as today, same data, other order (`overview.js render`):
1. identity line of the capture: `{run id} · {config} · checkpoint {sha 12 or name} · {n} sequences / {m} frames · score >= {s}, within {d} m` (+ badge "synthetic")
2. Totals (unchanged tiles, with the B delta)
3. Per class: the table gets an inline bar in the recall and precision cells; **the grouped TP / FP / FN bar chart is removed** (same numbers as the table)
4. Worst frames (click opens Detections) moves up beside Per class
5. Per FOV sector, Reference evaluator (unchanged)
6. Calibration: precision and ideal on one axis from 0 to 1; **the right axis is removed**, the number of detections per bin goes into a second small bar chart of 60 px under it with the same x positions
7. FP hypothesis counts (unchanged)
8. "About this capture": the cards Run, Model, Model notes in one closed `<details>`, at the end

Every existing metric stays reachable: Overview > Capture. The panel names of the layouts add-on (`PANELS`, `overview.js:19-22`) stay.

### 2.7 Chart forms, and why
| Data | Form | Why |
|---|---|---|
| five headline numbers with uncertainty | number tile + thin range bar | a single value needs no chart; the range is the message |
| ranked situations by cost | horizontal bars on one shared scale, sorted | ranking of a few named items; long labels read left to right |
| classes with very different counts | table; rate as an inline bar on a fixed 0 to 1 scale | rates are comparable across classes, counts are not; exact numbers are needed beside them |
| reasons of the misses (4 fixed parts of one total) | one stacked horizontal bar, legend with counts | parts of a whole, few and fixed; no pie |
| two models | table: A, B, change with interval, verdict word | the decision is the sign and whether it is confirmed, not a bar length |
| calibration | one line chart, one axis; counts as a separate small bar chart | two axes invite false readings |

Colour: the accent for the selected thing; the data colours only where they already mean something (the four reasons; TP / FP / FN in the capture subject). Better / worse is said in words and sign, never by colour alone. No decoration, no icons in cards.

### 2.8 Layout
Workspace at 1440 without the inspector (section 3, change 1): about 1190 px. Two columns 3 : 2 for questions 2 and 3; everything else full width.

```
1440
+--------------------------------------------------------------------------------------------+
| Overview                                                     [ Results store | Capture ]   |
| Model [ <model name>      v ]   compared with [ none v ]        [ automatic | manual ]   |
| <model name> · checkpoint <sha> · <config> · data <name>, version <id> · 340 sequences|
|   · automatic labels · same class within 2 m, score >= 0.30                                |
+--------------------------------------------------------------------------------------------+
| (only while running)  Run a model over the dataset is running · started 21:04  [Open the log]|
+--------------------------------------------------------------------------------------------+
| How good is it?                                                                            |
|  Recall        Precision      F1           False boxes        AP                           |
|  0.00          0.00           0.00         0                  0.00                         |
|  --|-----      ----|---       ---|----     0 per 100 frames   at 0.5 / 1 / 2 / 4 m         |
+------------------------------------------------------+-------------------------------------+
| Where is it weak?                                    | Which class?                        |
|  1  <situation in words>            ======== (v)     |  class     objects  recall     prec |
|     41 misses more than similar objects · confirmed  |  <class>     1605   0.00 ====  0.00 |
|  2  <situation in words>            =====    (?)     |  <class>      117   0.00 ==    0.00 |
|  3  <situation in words>            ===      (-)     |  ...                                |
|  All weak spots >                                    | Why missed                          |
|                                                      |  [score too low|wrong class|far|none]|
+------------------------------------------------------+-------------------------------------+
| [ Open the worst sequence in the player ]  [ Report ]  [ Compare with another model ]      |
+--------------------------------------------------------------------------------------------+

1024  (workspace about 950 px: one column, same order; tiles wrap 3 + 2)
+----------------------------------------------------------------+
| Overview                          [ Results store | Capture ]  |
| Model [ ... v ]  compared with [ none v ]                      |
| identity line (wraps to two lines)                             |
+----------------------------------------------------------------+
| How good is it?   Recall  Precision  F1                        |
|                   False boxes  AP                              |
+----------------------------------------------------------------+
| Where is it weak?   1 ...   2 ...   3 ...   All weak spots >   |
+----------------------------------------------------------------+
| Which class?   table            Why missed   bar               |
+----------------------------------------------------------------+
| [ Open the worst sequence in the player ] [ Report ] [ ... ]   |
+----------------------------------------------------------------+
```

### 2.9 What one click leads to
| Click | Goes to | How (exists today) |
|---|---|---|
| a weak spot row, "All weak spots", "Show what got worse" | Weak spots view of that model | `ctx.tabState('cohorts')`: `source='sensor_state'`, `metrics={a, b, mode:'weak', ...}`, then `ctx.navigate('cohorts')` (`overnight_open.js:97-106`) |
| a class row | Query view with `class = '<name>'` | same state with `mode:'query', text` |
| Open the worst sequence in the player | Sensor Player on that sequence, facts layer on | `ctx.tabState('player').sensorStateOpen = {recording_key}` + `runs-refresh` (`scene_facts_open.js:54-55`) |
| Report | Open / Save links | `createReportButton` (`metrics_report.js:14`) |
| Run a model over the dataset | Run Control, that command open | as the next-step bar does (`next_steps.js`, `overnight_logic.js NIGHT_COMMAND`) |
| Build scene facts | Run Control, scene facts form | `openFactsForm` (used in `metrics_view.js:455`) |
| Choose its folder | Settings > Paths & variables | `openPaths(ctx)` (`settings_paths_logic.js`) |
| Add results from a folder, Prepare now | Storage (results store card) | `ctx.navigate('storage')` |
| Open the log | Run Control | `ctx.navigate('launcher')` |

---

## 3. Cross-page changes worth doing now (five, no more)

| # | Change | Why | Files | Size |
|---|---|---|---|---|
| 1 | **Frame controls, inspector and timeline only on pages that have a frame.** New optional `frames: false` on a `TabDef`; `main.js` sets `data-no-frames` on `<html>` for such a tab; CSS hides run B, sequence, the sequence buttons, transport, layer, score, distance, the inspector column, the bottom timeline and the camera dock. With zero captures the same attribute is set on every tab. | At 1024 the top bar is four rows (about 140 px of 768); on Run Control, Storage, Settings, Overview and the queries none of its controls does anything, the inspector says "Nothing loaded" on 270 px and the timeline is an empty strip. | `tabs/registry.js`, `main.js` (updateNav / showTab), `css/layout.css`, `components/cameraDock.js` (one condition) | about 60 lines |
| 2 | **Navigation in user mode shows the daily path.** New optional `daily: true` on a `TabDef` for: Run Control, Overview, Detections, Sensor Player, the queries tab, Storage, Settings. In user mode the other tabs sit in one closed section "More tools" at the end of the sidebar; the open tab is always visible; developer mode shows everything as today. Same rule and words as the command list (`launcher_calm_logic.js:28`). It only decides what is shown. | 30 tabs for a path of six. | `tabs/registry.js`, `main.js` (nav build, `settings.on(DEVELOPER_KEY)`), `css/mac.css` | about 60 lines |
| 3 | **The results are one click from the sidebar and say what they are.** The tab "Query & Cohorts" is labelled "Weak spots & queries", sits in the section Results directly under Overview, and opens with the data source "Sensor state" when the store has a matched model and nothing was chosen before in this browser. The id `cohorts` stays. | Today: Data > Query & Cohorts > Sensor state > Weak spots; the default source "Evidence store" greets with a terminal command. | `tabs/registry.js`, `tabs/ext/cohorts.js` (default source, lines 37-47) | about 20 lines |
| 4 | **One identity line for a model, used everywhere a number is shown.** A pure function `identityText(model, facts, operatingPoint)` in a new `tabs/ext/identity.js`; used by the Overview, by the line above the tiles of the Query view and the Weak spots summary, and as the label in the model selects (instead of the bare run name, which today reads "night"). Step 4 of the plan ("run id always visible") adds run id and tags to this one function later. | A screenshot of the weak spots says "Run: night", not which model, checkpoint or data version. Storage names the same model by config and checkpoint: two names for one thing. | new `tabs/ext/identity.js`, `metrics_logic.js:258 runLabel`, `metrics_result.js:48 truth`, `metrics_weak.js` | about 70 lines + tests |
| 5 | **Empty states name the next step.** One helper `nextEmpty(ctx, what)` in `tabs/_shared.js` that returns the title, one sentence and one button depending on what is missing (no capture / no results store / no original data folder). Replaces "Pick a run in the top bar (or open with ?mock=1)." (`_shared.js:103`), "No run selected" on Compare, the bare filter bar of Compare, and the terminal command of the Evidence store. | Every one of these is a dead end today. | `tabs/_shared.js`, `tabs/compare.js`, `tabs/ext/cohorts.js`, `tabs/ext/player.js` (only its empty text) | about 50 lines |

---

## 4. Work packages (in this order; each ships alone)

General rules for every package: plain JS modules, `// @ts-check`, logic without DOM in a `*_logic.js` with a test in `tests/frontend/`; sentence case; no new colour, no new dependency, no backend change; no recording names, paths or hashes in code or tests; a look in the browser at 1440x900 and 1024x768, dark and light, before it is called done.

### WP1 Frame controls only where there is a frame (change 1)
**Do**
- `registry.js`: add `frames?: boolean` to the `TabDef` typedef; set `frames: false` on: `launcher`, `overview`, `cohorts`, `storage`, `settings`, `solution`, `resources`, `diagnostics`, `sessions`, `training`, `mf_bridge`. Export `usesFrames(id)`.
- `main.js`: in `updateNav` set `document.documentElement.toggleAttribute('data-no-frames', !usesFrames(s.tab) || runs.length === 0)`; call it also after `runs-refresh` and `reloadAll`.
- `main.js`: give the elements classes: field of run B, field of the sequence, `.seq-nav`, `.transport`, the layer / score / distance fields get the class `needs-frames` (keep `needs-model`). The run select itself stays visible unless there are zero runs: then the field gets `hidden`.
- `layout.css`: `[data-no-frames] .topbar .needs-frames, [data-no-frames] .inspector, [data-no-frames] .bottombar { display: none; }` and `[data-no-frames] .app { --inspector-w: 0px; }` plus the grid row of the bottom bar set to 0.
- `cameraDock.js`: not shown while `data-no-frames` is set (same place as its existing "tabs without a frame" rule).
- The load pill with "s · KB · bottleneck · read-ahead" (`ProgressBar`, `.pbar-info`): shown only in developer mode.

**Accept**
- Empty server, any tab: the top bar is one row at 1440 and at 1024 and holds only: mark and version, health, machine load, Developer mark (if on), API badge, reload, theme, help. No inspector, no timeline.
- A capture chosen, tab Detections: exactly as today.
- A capture chosen, tab Run Control or Settings: run select visible, no sequence / transport / layer / score / distance, no inspector, no timeline, no camera dock.
- Switching Detections -> Settings -> Detections keeps run, sequence, frame and selection.
- Keyboard shortcuts unchanged.

**Do not touch** `ui.single_tab` behaviour, the `data-no-model` rule, the store, the router.
**Tests** new: `usesFrames` in `test_plugins.js` or a new `test_registry.js`. Affected: `test_camera_dock.js` (add the new hidden case), `test_layouts.js` (none expected; run it).

### WP2 Overview: states and first contact (2.3; no metric numbers yet)
**Do**
- New `tabs/overview_logic.js`: `overviewState(input)` as in 2.3, `factsLine(catalogue)`, `runningLine(run)`.
- `tabs/overview.js`: `mount` first loads status, catalogue, captures and live launcher runs (each failure = that part null, never an error box for the whole page), then draws by state. Today's `render` moves unchanged into `tabs/overview_capture.js` (`export function renderCapture(...)`, with `PANELS` and `applyPanels`); state `capture` calls it. The subject switch is drawn when `both` is true; the choice is kept in `ctx.tabState('overview').subject`.
- States `one` and `many` show in this package: the identity line of 2.5 and the three buttons of question 4 that need no numbers (Report is left for WP3). Nothing else.
- Running strip as in 2.3; poll the launcher runs every 5 s only while the tab is mounted and the page visible; stop in `unmount`.

**Texts**
- nothing: title `Nothing to show yet`
  - `Scene facts are the labelled objects of your sequences. They are computed once.` button `Build scene facts` (primary)
  - `A results store exists already?` button `Choose its folder`
  - `Only a look inside a model on a few sequences?` button `Evaluate a checkpoint`
- facts: `Scene facts are ready: {n} sequences, {m} frames · {dataset}, version {id8}` / `No model has been evaluated on them yet.` buttons `Run a model over the dataset` (primary), `Look at the scenes`, `Add results from a folder`
- not complete: `Not complete: some sequences were left out`
- not ready: `{name}: boxes are stored, labels not connected yet` button `Prepare now`
- strip: `{command title} is running · started {HH:MM}` button `Open the log`
- switch: `Results store` | `Capture`

**Accept**
- Empty server: the three lines, each button lands on the page named in 2.9 with the right form open.
- Store with scene facts, no model: the facts line with real counts from the catalogue; primary button opens Run Control on the command that evaluates a model over the dataset.
- Store with one model, no capture: identity line with model name, checkpoint, config, data name and version, sequences; no "No run selected" anywhere.
- Only captures: the page is the capture summary, pixel-equal to today (WP4 changes it later).
- Store and captures: switch visible; Capture shows today's content; the choice survives a tab change.
- The sensor state plug-in switched off (404): state falls back to `capture` or `nothing`, no error box.

**Do not touch** `ctx.data`, the summary route, the layouts add-on API, the launcher.
**Tests** new `tests/frontend/test_overview_logic.js` (every state, both subjects, a failed catalogue, a model not ready). Affected: `test_chart_lifecycle.js` imports `js/tabs/overview.js` and mounts it with a fake ctx: its ctx has no store routes, so it must land in state `capture` and pass unchanged; if the import of chart code moved, point it at `overview_capture.js`. Do not loosen its assertions.

### WP3 Overview: the numbers (2.5)
**Do**
- `metrics_result.js`: export the existing headline (`truth` + `tiles`) as `headline(view)` and the comparison table as `comparisonTable(view)`; no change in what they draw.
- `overview.js` (store subject, states one / many): after the identity line, request `metrics/run` (`by:'class'`), draw question 1 and 3; then request `metrics/weakspots` (`top: 3`), draw question 2. `Calculating ...` + `Stop` while waiting; a refusal as plain text with `Try again`.
- Model select (label from `identityText`, WP6, or `runLabel` until then) and "compared with" (state many). Choice kept in `ctx.tabState('overview')`.
- Clicks as in 2.9. Report through `createReportButton`.
- `overview_logic.js`: `topWeak(doc, n)`, `classRows(answer)`, `worstSequence(answer)`.

**Texts** headings `How good is it?`, `Where is it weak?`, `Which class?`, `Why missed`; link `All weak spots`; buttons `Open the worst sequence in the player`, `Report`, `Compare with another model`, `Show what got worse`; select labels `Model`, `compared with`, option `none`; disabled option suffix ` (other data version)`; switch `automatic` | `manual`.

**Accept**
- One model: five tiles equal, digit for digit, to the Query view of the same model with an empty condition.
- The three weak spots equal the first three rows of the Weak spots view; a click opens that view on the same model with the row's condition filled in.
- Too few sequences: the module's "only a hint" sentence is shown as it is; no bar is drawn solid.
- Two models on the same data version: comparison table and "Better or worse"; on different versions the second is disabled with the suffix.
- Leaving the page while it calculates cancels the calculation (`metrics/cancel`).
- At 1024 everything is one column and nothing scrolls sideways.

**Do not touch** the backend, the statistics, the texts the module returns, `metrics_view.js` behaviour.
**Tests** new cases in `test_overview_logic.js`; affected: `test_metrics.js` (only if an import name changes).

### WP4 Navigation: daily path, and the results one click away (changes 2 and 3)
**Do**
- `registry.js`: `daily: true` on `launcher`, `overview`, `detections`, `player`, `cohorts`, `storage`, `settings`. `cohorts`: label `Weak spots & queries`, `section: 'results'`; `NAV_ORDER` results: `overview`, `cohorts`, `detections`, then the rest. Export `navSections(developer)`: in user mode the non-daily tabs of all sections are returned as one last section `{id:'more', label:'More tools'}`.
- `main.js`: build the sidebar from `navSections(developerMode())`; rebuild on `settings.on(DEVELOPER_KEY)`; section `more` starts closed; a section that holds the open tab is open (existing rule).
- `cohorts.js`: when nothing is stored under its source key and `GET /api/x/sensor_state/metrics` has at least one match set, start with the source `sensor_state`.

**Accept**
- User mode: the sidebar shows seven tabs and "More tools"; developer mode: as today plus the new order.
- A deep link to a non-daily tab opens it and shows it in the sidebar.
- Number keys still switch tabs.
- A fresh browser on a store with a model: the tab opens on Weak spots, not on the Evidence store.

**Do not touch** tab ids, plugin gating (`applyPlugins`, `probeTabs`), layouts' own hiding.
**Tests** affected: `test_plugins.js`, `test_layouts.js` (tab lists), any test that reads `navSections()` or the label "Query & Cohorts" (grep before starting). New: `navSections(false)` / `navSections(true)`.

### WP5 Empty states that lead on (change 5)
**Do** `nextEmpty(ctx, what)` in `_shared.js`, used in the four places of change 5.
**Texts**
- no capture (Detections, Compare and the other capture pages): `No capture yet` / `A capture is a deep recording of one model on a few sequences.` button `Evaluate a checkpoint`
- Sensor Player without anything to play: `Nothing to play yet` / `Set the folder of the original data, or build scene facts.` buttons `Set the folders`, `Build scene facts`
- Compare with one capture: `Choose a second capture` / `Compare shows two captures on the same frame.` (focus the B select)
- Evidence store: `No evidence dataset yet` / `It is made from captures.` button stays the existing form; the command line text moves behind "Terminal command" and is shown only in developer mode
**Accept** none of the four pages shows the words "top bar", "?mock=1" or a `py` command in user mode; every button lands where it says.
**Do not touch** the pages' loaded states.
**Tests** new: `nextEmpty` cases; affected: tests that assert the old strings (grep `No run / sequence selected`).

### WP6 One identity line (change 4)
**Do** `tabs/ext/identity.js`: `identityText(model, facts, op)` -> string, `identityParts(...)` -> `{label, value}[]` (for a later tooltip); use it in the Overview, in `truth` of `metrics_result.js` (prepended), in the Weak spots summary and as the option label of the model selects (`runLabel`).
**Accept** the same model reads the same in Overview, Weak spots, Query and Storage; two imports of one model are told apart by their date; nothing reads "night" alone.
**Do not touch** what is stored; names given by the user in Storage win.
**Tests** new `test_identity.js`; affected: `test_metrics.js` (`runLabel`), `test_storage_results.js` (none expected; run it).

### WP7 Capture summary re-ordered (2.6)
**Do** the order of 2.6 in `overview_capture.js`; inline bars in the Per class table; remove the grouped bar chart; calibration on one axis plus the small count chart; `About this capture` as closed `<details>`.
**Accept** every value of today's page is still on the page; first screen at 1440x900 shows identity line, Totals, Per class and Worst frames; the layout panel toggles still hide their cards.
**Do not touch** the summary route, `PANELS` names.
**Tests** affected: `test_chart_lifecycle.js` (one chart less in Per class, one more in Calibration: adjust the expected chart count, nothing else).

---
Later, on request: run id and tags in the identity line (plan step 4); a row per model when there are many; the terminal panel.
