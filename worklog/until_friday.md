# Until Friday 2026-12-25: take the tool as far as it goes, within a token plan

Owner request 2026-12-23: improve over the next sessions, do not use up all tokens, plan the use until Friday. No questions needed for decisions inside this plan ("don't wait for my ok"). Later the same day: automatic sessions approved, up to 99 % of the weekly limit, "don't overload the Windows machine".

**Goal by Friday:** the owner evaluates the release model on 340 sequences on the A6000 and gets, without help: right numbers, the weak spots, the reasons, a page to send on, and a comparison with the next model or the next dataset version.

## Plan (changed 2026-12-23 11:00: value decides, not the budget)
Owner: "is this really valuable to burn 50 % of the weekly budget", "don't just do things because you can". The earlier plan of five sessions up to 99 % is dropped.

| What | When | Why |
|---|---|---|
| Dataset versions (topic 1) | running, main chat | saves an hour of computing per dataset version; the owner asked for it |
| Findings with the real model (topic 0) | as soon as there is feedback; Thu 13:00 by itself, ends at once without feedback | the only source that shows what is really missing |
| Topics 2 to 5 | **not started** until a real result asks for them | tracking needs right base numbers first; size is seen on the A6000 with 340 sequences; the guide is for when colleagues use the tool |

Before anything new: which decision or which step of the owner gets better by it, and how does he notice? No good answer: do not build it.
Read the usage before larger steps and stop at 75 % of the 5-hour limit. Fable only for a design question that would be expensive to get wrong; one builder and one independent reviewer are enough.

## Load on the Windows PC (16 GB memory, 4 cores; it must never hang or switch off)
- One heavy thing at a time: a full test run, a synthetic store, a WSL run or a building agent with tests. Never two together. At most 2 agents at once, and only one of them runs tests.
- Before every heavy step: at least 4 GB of memory and 20 GB of disk free, else wait or make it smaller. Stop it when free memory falls below 1.5 GB.
- Heavy commands run with low priority (`start /low`, `nice`) and with at most 2 worker processes. Linux tests in WSL only when nothing else runs.
- At the end of a session: own servers, headless browsers and test processes stopped by pid, own temp folders of that session removed where allowed. Never stop or restart anything else, never change power settings.

## Topics
**0. Always first: what the owner reported since the last session** (the chat of the main session, new photos are not visible to other sessions: look at "Owner feedback" below). A real failure on the A6000 beats every topic.

**1. Dataset versions.** (a) A new version number of the dataset recomputes everything today, because `reader_params` with `catalog_version` is part of the fingerprint base (app.py `_setup`). Unchanged sequences must be taken over, also from stores that exist already (324 to 340 sequences, 1.1 GB: they must NOT be computed again after the change; prove it with a store of the current version). (b) "What changed" between two dataset versions of a store: sequences new / gone / changed, labels per class new / gone / moved, in words; CLI and Storage > Results store. (c) Model results: say plainly which version a result belongs to; compare two models only on the same version, or on the unchanged sequences if that is sound.
**2. Tracking results.** Per labelled track: found how late, lost how often, number swapped; as columns, metrics for any selection, weak spots, player. Only from what is stored (model track numbers are not unique over a recording: see `ghost_speed_m_s` in why_config). Unknown stays unknown.
**3. Official project score.** The numbers the project's own evaluation reports (combined score, per class), read from the evaluator's output of a night, shown beside ours with the difference in rules explained. No re-implementation.
**4. Size.** A synthetic store of about 350 sequences / 20,000 frames / 500,000 objects with two models, in temp: time and memory of the Weak spots, Why, Query, player layer, picker, report. Fix what takes longer than a few seconds or grows without bound.
**5. Guide.** One page in the workbench for a colleague: from a dataset to a report in six steps, with pictures of synthetic data. Then the leftovers of STORAGE.md (steps 6 and 7).

Not planned: parameter tuning, pass / fail limits (the owner sets none yet), anything in the reference project, new big features outside this list.

## Rules for every session (binding)
- Workspace C:/Users/aneesh/work/projects/collection/GT_Research_Workspace, branch main, remote origin. Python `.venv/Scripts/python.exe -X utf8 -B`. Build in an own git worktree beside it, bring the result as a patch to main, commit there (the integrity baseline exists only there), `modules/` + `feature_development/` in a commit of their own. `git -c user.name=Jarvic -c user.email=jarvic@localhost commit`. Then `git push origin main`. Never force-push.
- Never commit untracked `integrity/` files. Leave alone the uncommitted edits of another chat: docs/ground_truth/11_findings.md, docs/model_improvement/*, docs/sensors/radar.md, roadmap/BACKLOG.md. Other worktrees (GT_camera_layout_wt, GT_modelbench_wt, GT_sensor_state_wt) and branches are not ours.
- Never skip or weaken the hook, the integrity guard, the launch gate, same-origin checks or a test. The reference project C:/Users/aneesh/work/projects/collection/project and all datasets are read only. No install, no download, nothing sent anywhere except git push.
- No recording names, hashes, places, paths or personal data in code, tests, docs or reports.
- A test server: 127.0.0.1, own GTWB_SETTINGS_FILE, APPDATA, LOCALAPPDATA, COMMAND_RUNS_ROOT in temp, stopped by its own pid. Never 8799. The owner's workbench is 127.0.0.1:8765: restart it after a push only if you started it, else say that it needs a restart.
- Small tests by day, full suites at night. Local data only proves that the code runs: no conclusions about the model.
- Long jobs survive a dropped SSH connection; everything can be done from the GUI; short plain English; calm look; modular, no feature creep.
- Release test data: <reference project>/xtorch_usecases/tests/xtorch_usecases_tests/test_data/multimodal/release_multitask, split TRAIN, version 1, 5 labelled sequences. A stand-in for the model: tests/night/fake_evaluator.py (for release data with "label_dyo", "dyo").
- Push only what is tested and reviewed. If the hook, a guard or a permission check says no: do not work around it, note it for the owner and go on with something else.
- One session at a time: write your start and end below; if another one is marked as running for less than 5 hours, end at once.

## Next steps (owner's vision, 2026-12-23 afternoon; start after the usage reset, in this order)
Goal: a team shares ONE sensor state read-only; every model evaluation has its own folder; runs are combined in one view by tag or run id; nobody types a checkpoint path.
0. **First the owner's result.** Look at the end of his rehearsal / full run log; a finding there goes before everything below.
1. **DONE 2026-12-23 (v5.322, v5.324).** Finish what is started (nothing new). a) Labels selector + "other recordings under the same run name go on": uncommitted in the main checkout; 2 tests fail because their expectations lack the new `labels` (test_launcher `test_a_scene_facts_run_says_its_mode_and_store`, test_scene_facts `test_the_same_settings_give_the_same_arguments`), the other 68 and the frontend pass. b) Dataset versions: staged in GT_versions_wt (base 8e8b40c), review points fixed; ask the builder for its last refused message, rebase, look at the card in the browser, independence test, then main.
1c. **DONE 2026-12-23** (terminal panel and the list of errors that still send people to a terminal are open). **Settings > Paths & variables** (owner, 2026-12-23; contains the "Model project folder" field from the feedback below). Top: the few paths that matter as plain fields (model project, model python / venv, Model Forensic, datasets, results), each with a check (found / missing / wrong), a suggested value and Browse. Below, folded: all variables the tool knows, with value, where it comes from (Settings, env.local.sh, shell) and which one wins; search; add / change / remove own variables. Rules: known variables come from one declared list, not from a scan; secrets are masked and never stored; variables that control guards (bind address, launch gate, MF strict guard, locked settings) are shown read-only; saving is loopback / same-origin only as for other settings; nothing is executed from a value. Extend the existing settings and the env.local.sh reader, no second store.
   **Standing rule (owner, 2026-12-23): once the workbench runs, nobody has to leave the GUI.** Every error that names a terminal command or a file to edit is a gap: list them and give each a button or field. A terminal panel for quick fixes comes after that, as an own switchable part: off by default, loopback and same-origin only, behind the launch gate, a session that survives a reload. Design and security review first, owner's go before building.
   **DONE:** **User mode / developer mode** (owner, 2026-12-23): user mode is the default and shows the daily path (sensor state read-only, add a model, player, compare, report, paths with checks); developer mode adds the terminal, all variables, building / changing the sensor state and rare commands. One switch in Settings, visible in the header while developer mode is on. The mode only decides what is SHOWN: it is no protection, the backend gates stay the same in both modes; for the team, what must not happen is blocked by the server start option and file rights (read-only sensor state).
2. (in progress: worklog/results_folders.md) **Results folder per model, sensor state read-only.** `<results>/<run>/` holds boxes, matches, exports, report and names its sensor state by id. A run refuses a sensor state with another id. Nothing is written to the base (test: checksums and a read-only folder). Needs a design first (architect): does matching/compact/query read two roots, or does each results folder be a small store with a `base` link? Prefer the smaller change. Must take over the results of the owner's first full run without evaluating again.
3. **Checkpoint by run id.** Form: training run id + checkpoint (`last.ckpt` by default, or an explicit one). The existing MF bridge downloads it into its own folder; guards stay as they are. The run id, checkpoint name and sha256 are stored with the results. A local file stays possible (run id then optional). `last.ckpt` changes while a training goes on: store the sha256 and say when the same name has other content.
4. **Run id always visible.** Model picker, player, report, compare view and exports show the short run id + checkpoint, so that a screenshot says which model it is. Tags on runs; the compare view takes run ids or a tag and combines only runs with the same sensor state.
5. **Lidar model on the same release data** (point 3 of the feedback below), then the radar / lidar comparison.
Later: sensor state as part of the Loomy dataset. Replaced by step 2: "delete one model from a store" (delete its folder).

## Owner feedback (newest first)
- 2026-12-23 rehearsal on the A6000 (version fa58d15, not yet updated): stopped at the check, before the GPU: the reference path is set but has no evaluate.py. GPU, torch and 340 labelled sequences were fine. He gets the terminal fix. To build: a "Model project folder" field in Settings that checks for evaluate.py, proposes the folder around gt_rw when it fits, and a link to it from this error; the message must show the path that was tried. Watch for: a store inside the project folder is refused by the next check.
- 2026-12-23 11:00: facts finished on the A6000; next is the rehearsal of the release model. Owner's needs from the same talk, in this order:
  1. Delete one model (boxes, matching, exports) from a store, never the scene facts: CLI and Results store card. Folders are separate already (runs/, matches/, export/); objects by gc.
  2. New sequences for a model that was evaluated before: only the new ones are evaluated (proven: 2 kept, 3 evaluated), but with the SAME run name the night stops ("belongs to another setting"). A grown set of recordings must simply continue.
  3. Later the lidar (GT) model on the SAME release data, to compare radar and lidar. The GT configs read label_dyo_ground_truth and another task mapping; the project defines RELEASE_MULTITASK_DATASET_CONFIG but no run config uses it. Needs overrides from our side and a check of the label kinds (GT config keeps manual labels only in TEST).
- 2026-12-23 10:20: Build again: the same 16 failed (the A6000 did not have 7f87487 yet), and no play button after a build with failures: button fixed, the log now names the version.
- 2026-12-23 09:40: build of 340 sequences: 324 done, 16 failed with a shared label id; fixed in 7f87487. Next on the A6000: update, Build again (16 left), then the rehearsal with the release checkpoint. Not reported yet.

## Log
| When | Session | Result | Weekly used |
|---|---|---|---|
| 2026-12-23 09:50 | main chat | plan written; Linux: launcher, session, report 216 passed, night driver 56 passed (version 9bffea8) | 44 % |
| 2026-12-23 10:00 | session 1, main chat | running: topic 1, worktree GT_versions_wt | |
- 2026-12-23 16:00: v5.328 on main (labels, dataset versions, Paths & variables, user / developer mode, results folders as commands). GUI review by Fable done; new Overview, calm header, short navigation staged in GT_gui_wt (design: worklog/gui_experience.md there), six corrections running (same "Why missed" numbers, header without another run's name, A = reference / B = selected, folded notices, 404 with an empty run list, version). Then: apply the patch to main, look at it in the browser, frontend suite, push. After the reset (18:30): "Next action" in worklog/results_folders.md. Tonight: full module copy test and full suites alone on the PC, full Linux run.
