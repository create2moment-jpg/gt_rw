# W63: one results folder per overnight run

**Goal (owner, 2026-12-29):** every start of the overnight job has its own folder with date and time; a stopped run goes on in its folder when model, data
and options are the same; "Start from the beginning" gives a new one; the scene facts are shared; folders of today can still be opened.
**Step that gets better:** evaluate another checkpoint, or the same again, without inventing folder names and without mixing results.

## Decision
The dated folder is a **results folder linked to the scene facts** (`link.json`, since v5.332, worklog/results_folders.md). No new store format. A small step
**before** today's driver picks the folder, builds the facts when it may, sets `store` = run folder and `base` = facts, and calls today's `NIGHT_BASE` path.
Rejected: a dated run name in one shared store (`add-run` refuses a second result of the same model and recording); a dated copy of everything (facts take
over an hour); symlinks (refused by `link_into`); an own rehearsal folder per run (its few recordings would become the newest version of the shared facts).

`NIGHT_RUNS`: `resume` (default of the form) | `new` ("Start from the beginning") | empty = exactly as today (terminal, old scripts). Rehearsals are as today.

## Folders. R = the chosen Results folder (NIGHT_STORE)
| Case | Scene facts F | Run folder |
|---|---|---|
| A: "Sensor state, read-only" is set | that store, only read, never built | `R/<stamp>` |
| B: R holds facts of its own (a folder of today) | R; missing facts are computed there | `R_results/<stamp>` |
| C: R is new, empty or holds only runs and `scene_facts` | `R/scene_facts`, built when missing | `R/<stamp>` |
| R is a results folder of one model (`link.json`) | as today | R itself, as today |
| today's work folder `R.night[_name]` has an unfinished run with the same settings | as today | R, as today |
| R holds something else, or runs linked to other facts | stop, and name the field to fill | |

## Which run goes on
* Same = data, config, recordings, batch, chunk, cameras, split, version, labels, **sha256 of the checkpoint (not its name)**, plus what was not noticed until
  now: the evaluator's overrides (`asked_key`), environment, input folder, box limit. A run of today knows `asked` from its chunks.
* Finished = `status.txt` says so and no chunk would run again (an incomplete chunk whose retry is done does not count as open).
* Newest unfinished one with the same settings goes on. A finished one only when another evaluation range is asked for (matched again, no GPU); also in a folder of today. Else new.
* Order: checks in a temporary work folder -> choose -> create folder and save `sig` -> facts -> link to the version **that build returned** -> today's code.
  Failed checks and `--check` leave nothing behind.
* The driver decides and says why. The form only forecasts ("Will go on in X, 7 of 15 parts done, if data and settings are unchanged"): it cannot see
  `env.local.sh`, the recordings or the content of the checkpoint.
* The driver writes `RUN_DIR/results_folder.json`; the Runs table opens that folder. The in-use guard covers R and `R/scene_facts`.

## Must be proven
Stop and start goes on in the same folder, also when stopped during the facts; `new` evaluates everything again; another checkpoint, box limit or override
never goes on; facts computed once and unchanged by a second model; a run made without `NIGHT_RUNS` goes on in the old way; empty `NIGHT_RUNS` = as today.

## Log
- 2026-12-30: plan written; independent review (Opus): 6 P1, 6 P2, 2 P3, all taken into this version (a run would never have matched its own settings
  because its name was part of them; rehearsals would have spoilt the shared facts). Cut: own rehearsal folders, run name in the stamp, facts beside the GPU in this mode.
  Left out: the version of the reference project is not compared (a run stopped, project updated, started again mixes two versions, as today).
