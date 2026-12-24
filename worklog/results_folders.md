# One results folder per model, sensor state shared read-only

**Goal (owner, 2026-12-23):** the sensor state is built once and then only read; every model evaluation has its own folder; runs are combined in one view by run id or tag; deleting a model = deleting its folder.

**Decision:** a results folder is a small store with a `link.json` to a base store. The base is identified by its `dataset_version` (already a content hash, equal in a copy), not by a path or a new store id.
Rejected: every reader takes two roots (800+ lines, 30 files); only copying (no separate folders); linked `objects/` by symlink (writes would reach the base); raising `LAYOUT_VERSION` (invalidates every compact copy).

## Interfaces
```
<sensor_state>/          base, read-only, today's format
<results>/<run name>/    link.json store.json catalog/ objects/ runs/ matches/ sets/ export/
```
link.json (first, temp file + rename): `{"link_version":1,"base":{"path":"../../sensor_state","dataset_version":"<id>","dataset_name":"..","label_set":"..","recordings":340},"created_utc":".."}`. The path is a hint, the id decides. No login or query string in it.

- `Location.links: tuple[Location, ...]`, `home(loc, manifest)`, `open_existing(store, *, base=None, results=())`; `read_unit(loc,"dataset",None)` gives the pinned version in a linked folder.
- `link --store RESULTS --base BASE [--dataset-version ID|latest]`; `take-run --from STORE --run RUN --store DEST [--base BASE]`; `label --store S --run RUN [--tag T].. [--training-run ID --checkpoint-name last.ckpt]`; `--base` on every command overrides the hint; `--results` (repeatable) only on reading commands; writes name one folder.
- `build`, `combine`, `compact` refuse a linked folder; `gc` deletes only in the folder it was given; `views` returns its text without writing.

| Case | Behaviour |
|---|---|
| Base not found | error with the path tried and the fix (`--base`, Settings) |
| Pinned version not in the base | refused, both ids named |
| Base has a newer version | no error; the pin stays, a note offers `link --dataset-version latest`, then match (CPU) |
| Runs on different versions | listed together, comparison refused as today, "Match again" |
| Same run in two places | shown once, the results folder wins |
| Unknown link_version | refused: update the workbench |

GUI: `sensor_state.store_folder` stays = the base; one new setting `sensor_state.results_root`; direct children with a valid link.json are found, a broken one is a row with its reason. The base always comes from the setting, never from link.json (a foreign folder must not widen what is read).
Tags, training run id, checkpoint name: append-only catalog entries of kind `label`, never part of the hashed model facts. The sha256 stays the identity; the same name with another sha256 is said.

## Taking over the owner's run on the copy
`take-run` copies the run and match manifests unchanged, their objects (hash checked) and the sensor set; same ids; the source is only read. Another dataset version: the run without its matches, match again on the CPU; no GPU.

## Steps
1. `link` + reading / writing in a linked folder + `take-run` (module). [in progress, worktree GT_results_wt]
2. The night: `NIGHT_BASE`; NIGHT_STORE = the results folder; no build or compact there; without NIGHT_BASE exactly as today.
3. Combined view in the GUI.
4. Labels: tags, training run id, checkpoint name; shown in picker, player, report, exports.

**Must be proven:** base checksums equal; base really not writable (Windows: ACL, the folder attribute does not block; Linux: chmod, not root) and any write below the base fails in the test; two processes on one base; deleting a results folder leaves the rest; radar and lidar runs keep their own sensor sets; a linked folder gives the same numbers as one combined store.
**Left out:** remote bases, chains of links, several bases in one view, moving old runs automatically, a delete button.
**Open:** radar and lidar evaluations need the same label set to be compared; check before step 3.

## Log
- 2026-12-23: step 1 built (893 module tests, 38 on Linux with a base that is really not writable). Review: 3 P1 (gc through a linked `objects/`, answers on another version than the pin, a second take-run can destroy a file), 5 P2, 8 P3; being fixed in GT_results_wt. Then main, then step 2 (night), then **checkpoint by run id** (owner's go given 2026-12-23), with step 4 (labels) as its store part.
- 2026-12-23: review points fixed; 917 module tests on Windows, results folder tests on Linux; step 1 on main. Next: step 2 and the checkpoint by run id, worktree GT_night_wt.

## Next action (ready to start; worktree GT_night_wt, branch night-run-id, base 8767103; the new GUI is merged, so identity.js is on main)
Owner's go is given for both. One developer (Opus), stage only, then independent review.

**A. The night writes into a results folder (step 2).**
- Form and `NIGHT_BASE` ("Sensor state, read-only"); with it, `NIGHT_STORE` is the results folder of this model: `link` first, no build and no compact in the base. Without `NIGHT_BASE` exactly as today.
- The base lacks sequences of the dataset: stop before the GPU with the count and "Build the scene facts first"; a newer version of the base that has them moves the pin and says so.
- Rehearsal: own folder `<results>_rehearsal`, linked to the same base.
- "Add a model" after a build proposes base = that store and results = `<store>_results/<run name>`; changing it stays possible. "Show results" opens the results folder (the GUI must read a linked folder; the base comes from the setting or the form, never from link.json alone).
- Take over an earlier run: a button on a combined store, `take-run`, no GPU.

**B. Checkpoint by run id.**
- Form: "Training run id" + "Checkpoint" (default `last.ckpt`, else a choice from the run's files) or a local file as today. Uses the MF bridge as it is: `resolve`, `downloads` (checkpoint_only), `list` / `download_files`. No guard is loosened, no new way to start MF, confirmation stays.
- Not downloaded yet: one button "Download checkpoint", progress, then the form is filled; Start stays off until the file is there. MF not set up: one sentence and a link to its card.
- Stored with the results as catalog entry `label` (module command `label`): training run id, checkpoint file name, tags; the sha256 is in the run already. Same run id and name with another sha256: said before the start and in the results.
- Shown as short run id + checkpoint in the identity line (GUI worktree: tabs/ext/identity.js), model picker, player, report, exports.

**Then step 3** (combined view of several results folders, `--results`), then lidar on the release data.
- 2026-12-23 18:35: GUI on main (v5.329); parts A and B started in GT_night_wt (Opus developer, stage only), then independent review.
- 2026-12-23 23:55: steps A and B on main (v5.332, 04b780b) after an independent review (2 P1, 4 P2, 5 P3 fixed): dataset version of the base compared, checkpoint compared before and after every chunk, fact groups complete (up to 5 % recordings that failed in the build are accepted and named). Linux tests/night 102 passed before the last small change. Full suites running: %TEMP%/full1224/result.txt. **Next: step 3, combined view of several results folders** (needed for radar against lidar), new worktree.
- 2026-12-24 02:00: full suites on a4ffce8: Linux module 939 passed, tests/night 104 passed; Windows backend 2491 passed, reader 103 passed, module 939 passed and 1 over its time: `test_a_copy_of_the_folder_alone...` has a limit of 900 s, the copied suite needs 928 s on this PC (run without the limit: 895 passed, 26 skipped). To do: make the suite faster (test_results_folder.py builds the same store several times), do not raise the limit. Step 3 waits for the weekly reset (2026-12-25 20:00); only owner feedback before.
