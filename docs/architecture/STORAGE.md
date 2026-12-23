# Storage: how it is organised and shown

Status: adopted 2026-12-22. Steps 1 to 5 are built. Open: step 6 in part (the form of the night still says "Run name", three texts of the metrics say "match set") and step 7 (README after every command; until then `list --readme`).

## 1. Explanation in one minute (text for the tool and README.txt)

> Your original data stays where it is. It is only read, never copied.
> Beside it you have one **results store**. It contains no images, lidar or radar. It holds two things:
> **scene facts** – what is true in each sequence, including the labels, computed once from your data;
> **model boxes** – what each model produced when it ran on the same sequences.
> **Matching** connects the boxes of a model with the labels. After that the model is *ready to compare* with other models.
> All data files are together in one folder, `objects/`. The other folders only describe them. Keep or copy the whole store, never single folders.
> If something is lost: model boxes need a new GPU run. Everything else is computed again on the CPU while the original data is there.

```
 ORIGINAL DATA ──read──► SCENE FACTS (with labels) ──┐
 (yours, never copied)   made again: CPU             ├─► MATCHING ─► ready to compare
        └──model run (GPU)──► MODEL BOXES ───────────┘   made again: CPU
                              KEEP
```

## 2. The nouns

| Word on screen | Meaning | Replaces |
|---|---|---|
| Sequence | One continuous drive piece. Shown as `sequence 3fa91c20` (8 characters) plus road type, time of day, labelled time, labelled frames | seq, recording, split hash |
| Original data | The owner's dataset; read only | original dataset, virtual run |
| Split | Only TRAIN / TEST / TINY_VAL | "split" for one sequence |
| Results store | The one folder with scene facts, model boxes and matching | sensor state store, "Result folder (new)" |
| Scene facts | Per sequence, frame and object, with labels. Named by date and count | dataset version (hash), fact groups |
| Model | One checkpoint with one config. Owns name, role, colour, "about" | run, run family, recompute |
| Import | One set of saved boxes of a model, with its limits. A line under the model | run id, append chain |
| Model boxes | The saved boxes of an import | predictions, saver output |
| Ready to compare / not ready | State of an import: labels connected or not | match set, matched/unmatched |
| Evaluation output folder | The folder the GPU run wrote, before import | saver folder |
| Capture | Deep recording of one model on a few sequences, made by this tool | run, bundle |
| Run | Only one start of a command in Run Control | every other "run" |

Code, routes, columns and commands keep their names.

## 3. On disk

No format change and no migration. One new file, generated and read by no program: `README.txt` at the top of the store.

```
my_results/
  README.txt   start here
  objects/     ALL data files
  catalog/ datasets/ runs/ matches/   descriptions only (small)
  compact/ export/                    faster copy, tables for other tools
```

`names/` appears when a store from before December 2026 is used again: small notes that say under which older name a result is stored
(DR-39 of the module). A new dataset version adds a description in `datasets/` and only the data files of sequences that changed; the card
shows one line and "What changed" when versions differ in their data.

README rules:
- First the one-minute text, then three lists: scene facts, models with imports, matching.
- A folder name is never printed beside a size or a delete rule, because all data is in `objects/` (`modules/sensor_state/src/sensor_state/store/store.py:52,88`).
- Ids are 8 characters with the kind in front.
- No path, no sequence list, no import-step history.
- A generic name ("night") is printed as `config + checkpoint 8 characters`.
- Scene facts are marked `newest` and `newest complete (used by the tool)` when they differ.
- Work folders: "folders beside this one whose name starts with `<store name>.night`" (`tools/sensor_state/overnight.py:144-146`).

## 4. In the tool

Two places, one catalogue route.

**Player: sequence and model picker** (`LW/frontend/js/tabs/ext/result_layers_picker.js`). This is the owner's wish: pick a sequence, see the models, tick, compare. Added:
- Per model: date with year, config, checkpoint, lowest score, "about".
- Cell words: `full`, `312 of 400 labelled frames`, `not ready`, `-`.
- The search also matches road type, time of day and a pasted full key. Today it matches the key only (picker line 55).
- One line: "Captures made with this tool are not in this list yet."
- A "?" with the one-minute text. The player solution switches the Storage tab off (`solutions/player.toml:11-12`), so the picker must explain itself.

**Storage tab: card "Results store"**

```
┌ Results store: my_results (i) ─── 41 GB on disk (scan) · changed 2 h ago ┐
│ Original data → Scene facts (with labels) → Matching ← Model boxes        │
│ read only       350 sequences · 11.2 GB     1.4 GB     4.5 GB · KEEP      │
│ MODELS                                                                    │
│ ■ online_v3 [online] ✎  config_a · checkpoint a1b2c3d4                    │
│    import 23 Dec 2026 · lowest score 0.05 · boxes for 350 sequences,      │
│    325 ready to compare [Prepare the other 25] · 2.1 GB                   │
│    [Show sequences] [Scores] [Details]                                    │
│ ■ offline_v1 [offline] ✎  config_b · checkpoint 9f8e7d6c                  │
│    import 23 Dec 2026 · NOT READY: labels not connected [Prepare now]     │
│ Also here: fast copy 4 GB · export 0.3 GB · night work folders 9 GB (2)   │
│ · older versions and unused files 10.3 GB                                 │
│ Cleaning up is not possible from here yet.   [Add results…] [Change folder]│
└───────────────────────────────────────────────────────────────────────────┘
```

- The full path is shown only in the (i) tooltip, with a copy button. A name ending in `_rehearsal` is marked "rehearsal".
- No scene facts yet: the models are still listed, with "facts: none yet".
- Result-layers plugin off: one sentence on how to switch it on.
- "Prepare" asks first: "If a night run is still adding sequences, wait."
- Every button opens something that exists.

## 5. Metadata of a model

| Fact | Source | Travels with the store |
|---|---|---|
| Name, role, colour, "about" (300 characters) | display settings by model key (`LW/…/result_layers/store_provider.py:49-52`) | no |
| Config, checkpoint, family, "what changed", synthetic | run manifest (`…/runs/run_store.py:123-131`) | yes |
| Limits: lowest score, maximum boxes | run manifest | yes |
| Sequences imported | run manifest `recordings.n` | yes |
| Sequences ready, labelled frames evaluated | matching, tool only | yes |
| Date, size | run manifest, bytes per file | yes |

- A missing value reads "not recorded".
- Descriptive facts never go through the `model` argument of add-run: it is part of the identity (`run_store.py:27-31`).
- Free text stays local.

## 6. What may be deleted and what that costs

| Thing | Delete? | Cost |
|---|---|---|
| Original data | never by the tool | everything |
| Whole results store | only with a full copy elsewhere | GPU nights |
| Single folders in the store | never by hand | broken store; a later clean-up removes boxes that nothing names (`store/gc.py:55-73`) |
| `<store>.night*` folders | after the night is checked | boxes then exist only in the store; a loss means a new GPU run |
| `compact/`, `export/` | yes, whole folder | minutes of CPU |
| Old scene facts, matching of earlier imports | not from the tool yet | – |
| Captures | Storage tab, Trash | a new capture |

## 7. Build steps

| # | What | Files | Size | Who | Small test |
|---|---|---|---|---|---|
| 1 | **Today, free of both worktrees.** Stop the false "not matched yet". Read the catalog once per call. Keep a summary per run id for ever (ids are content addressed). Hide a run that a newer one reaches through `appended_from` (`runs/add_run.py:76`). | `backend/gtdebug_backend/sensor_state_view/results.py` and one new test file | 70 lines, 2 h | Sonnet, Opus reviews | 3 import steps with the last matched give 0 lines; a 4th gives 1; a separate import stays listed; 400 synthetic entries finish under a time limit |
| 2 | **Parallel to 1.** `describe.py`: `contents()` and `render_text()`; writes README through a unique temporary name. Run as a module until step 3. | new `modules/sensor_state/src/sensor_state/store/describe.py` and its test | 230 lines, under a day | Sonnet, Opus reviews wording | sizes equal manifest sums; no path in the text; a foreign README is kept; then once on the finished night store |
| 3 | Wire into `list` (`--readme`, `--item`, `--json` keys). After the why worktree is merged. | `app.py`, `cli.py`, module README | 40 lines | Sonnet | old JSON keys unchanged |
| 4 | Catalogue and picker. After the layers worktree is merged. One line per chain head. Model list without a reader. `save()` merges per model, so "about" survives a colour change. The tool's own scene-facts id is sent to `match`. Search and cell words. | `LW/…/result_layers/catalogue.py`, `settings.py`, `store_provider.py`, picker, `result_layers.js`; `sensor_state_view/metrics.py`; RESULT_LAYERS.md section 8 | 220 lines, 1 day | Opus (binding contract) | catalogue and `list --json` agree on heads, state, imported count and bytes; "about" survives; store without facts |
| 5 | Card "Results store"; "Runs" becomes "Captures"; one true sentence per artifacts folder; the store is scanned once with its own time share. Parallel to 4 after its route is fixed. | new `frontend/js/tabs/ext/storage_results.js`; `storage.js`; `storage/inventory.py:142-144`; `ext/storage.py:145-151`; `features/storage.md` | 280 lines, 1 day | Sonnet | logic test on a fixed answer (ready, not ready, no facts, plugin off); screenshot |
| 6 | Words and word list. "Run name" becomes "Model name" with the help text "Keep the same name to continue a stopped night". | labels; `integrations/gtwb_integ_ref/launch_commands.py:404`; `metrics_view.js:349-361`; `features/sensor_state.md` | half a day | Sonnet | no "match set" or "split SHA" in visible labels |
| 7 | Automatic README after each writing command. Only after the nights are finished. | `cli.py`, `docs/DECISIONS.md` | 30 lines | Sonnet, Opus reviews | a write error leaves the exit code unchanged |

The night passes `--change-note`; for a model that was imported without one, "what changed" reads "not recorded".

## 8. Not built

- Store format change, readable folder names, or a second index.
- A new tab or a second picker.
- Remove, restore, clean-up button, or rename command.
- An about-file inside the store (decide when stores really move between machines).
- A joint list of captures and store models (RESULT_LAYERS.md step 5, the next step for this wish).
- Scores in cells, or a GPU start from a cell.
- Several stores at once.
- Loomy export.

## 9. Objections

**Accepted (all checked in code)**
- Quadratic catalog reads: `results.py:30-32` re-reads the whole catalog per manifest. Fixed in step 1.
- README folder lines mislead. Section 3.
- Two meanings of "current scene facts": `sensor_state_view/catalog.py:216-218` against `metrics.py:208-213`. Step 4.
- Readers disagree on rows: `LW/…/catalogue.py:123-126` keeps one head per family. Step 4.
- "about" is erased: `LW/…/settings.py:26-37,100-105`. Step 4.
- Fixed temporary name: `store/location.py:64`. Step 2.
- Work folder name is wrong for named models.
- The generic-name rule cannot use `saved`: `LW/…/result_layers.js:115-116`. The name is computed at display time.
- The card breaks without facts or with the plugin off: `catalogue.py:192`.
- Labelled frames for "full": `core/spine/recording.py:71-72`.
- Model means checkpoint plus config.
- Store name on the card.
- The contradiction about deleting the night folder.
- Sizes that do not add up.
- "scene data", "labels", "matched" and "saver folder" as words.
- The missing state "newer sequences".
- Search in the picker.
- One code length.
- Import history off the screen.
- The double scan was not verified for the store location, but the guard is cheap.

**Rejected or reduced**
- *Fill the night model name from config and checkpoint.* Rejected for now. The name decides the work folder and the resume state (`overnight.py:144-146`). A new default before the nights would start new folders.
- *Show "also captured on this sequence".* Rejected for now. It needs the capture reader. One line of text is added instead.
- *Detect a running night from sibling folders.* Rejected. The workbench would read night internals. A confirm sentence is enough.
- *Merge only the change-note lines before the night.* Rejected. `overnight.py` stays frozen. "about" fills the gap.
- *Same list in four places.* Reduced. It is one description with two views; README and `list` are the same text. Size leaves the picker.
- *Row = import instead of model.* Reduced. The model is the row and each import is a line under it.
