# Until Friday 2026-12-25: take the tool as far as it goes, within a token plan

Owner request 2026-12-23: improve over the next sessions, do not use up all tokens, plan the use until Friday. No questions needed for decisions inside this plan ("don't wait for my ok"). Later the same day: automatic sessions approved, up to 99 % of the weekly limit, "don't overload the Windows machine".

**Goal by Friday:** the owner evaluates the release model on 340 sequences on the A6000 and gets, without help: right numbers, the weak spots, the reasons, a page to send on, and a comparison with the next model or the next dataset version.

## Token plan (weekly limit, resets Friday 20:00 local)
| Session (local time) | Topic | Stop at, weekly |
|---|---|---|
| 1. Wed 10:00, in the main chat | Dataset versions | 58 % |
| 2. Wed evening, in the main chat (the owner writes "session 2") | Tracking results; full Linux test run | 70 % |
| 3. Thu 13:00 | What the owner found with the real model; official project score | 80 % |
| 4. Thu 23:30 | Size: 340 sequences and more; full tests Windows and Linux | 90 % |
| 5. Fri 11:00 | Guide, loose ends, closing report | 98 % |

One session per 5-hour window: a full window is about 13 % of the weekly limit (measured in the night of 12-23: 63 % of a window = 8 % weekly), so five sessions of about 11 % fill the week without hitting the 5-hour limit. Starts lie more than 5 hours apart, so every session has a fresh window. Sessions 3 to 5 start by themselves (Scheduled in the app); 1 and 2 could not be scheduled (refused by the permission check).

Rules: read the usage first (get_usage). At the stop value, or at 90 % of the 5-hour limit: finish the step, test, commit, update this file, end. The 5-hour limit is shared with the owner's own chat: when he is active (new feedback, a running main chat), stop at 70 % of it. A session that finds the topic done takes the next one, within its own stop value.
Fable only for a design question that would be expensive to get wrong; Opus for hard code and review; Sonnet for the rest. One builder and one independent reviewer per topic are enough.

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

## Owner feedback (newest first)
- 2026-12-23 09:40: build of 340 sequences: 324 done, 16 failed with a shared label id; fixed in 7f87487. Next on the A6000: update, Build again (16 left), then the rehearsal with the release checkpoint. Not reported yet.

## Log
| When | Session | Result | Weekly used |
|---|---|---|---|
| 2026-12-23 09:50 | main chat | plan written; Linux: launcher, session, report 216 passed, night driver 56 passed (version 9bffea8) | 44 % |
| 2026-12-23 10:00 | session 1, main chat | running: topic 1, worktree GT_versions_wt | |
