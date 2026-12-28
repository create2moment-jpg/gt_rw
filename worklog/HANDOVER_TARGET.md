# Handover: sensor state and model evaluation, continued on the target machine

For Copilot (or any assistant) and the owner. State of 2026-12-28, version v5.340. Rules: `AGENTS.md` section 5. This file says where we are and what is next;
update "State" and "Log" after every finished step.

## Goal
Evaluate models over the same 340 TEST sequences on the A6000, see where and why they are weak, compare models (radar against lidar) and dataset versions.
The scene facts are built once and only read. Every model has its own results folder.

## State
| Part | State |
|---|---|
| Scene facts, night, results folder per model, checkpoint by training run id, Overview, player, report | built, on main |
| Tests | 2026-12-24: Linux module 939, night 104 passed; Windows backend 2491, frontend 1306 passed. One Windows test is over its time limit (see T4) |
| **Real model on the GPU, real Model Forensic download, 340 sequences through the new night** | **never done. Nothing below "Rehearse" is proven on the target** |
| Scene facts of the owner | first build 324 of 340; 16 failed on a shared label id, fixed in 7f87487. Whether "Build again" fixed them was not reported |
| Two models in separate results folders side by side in the GUI | not built (T3) |

## Order of work, now
1. Card **C1** (facts about the GT model) and card **C7** (unit test): need no night, can start today.
2. **T1 rehearsal**, then card C6.
3. **T2 the night.** The evaluation range and the model grid (SS-1) are in since v5.346: the end of the rehearsal log must say "judged within ... m" with the side limit. If it says "not known", stop and send the log.
4. Cards C3, C4, C2, C9, C10; then the owner and Claude choose at most two improvements from `export/budget.csv` (since v5.349 the night writes it; an older night: `python -m sensor_state budget --store $NIGHT_STORE --distance 1`) and the table of C4. C5 and C8 need one more night each.
AEB reports: corrected in v5.343. Run old reports again; they are marked "judged by the old rule", and their rates cannot be compared with new ones.

How to use a card: open it in `docs/improvement_plans/cards/`, copy the text block at its end into the chat as it is, one block at a time. The assistant stops and asks instead of guessing.

## First hour on the target
1. Update in the GUI, restart; the version top left is v5.340 or newer.
2. For commits, once per clone: `uv sync` (needs the owner's OK), then `git config core.hooksPath tools/git-hooks`. It is not set by a clone, and without it nothing checks a commit.
   Commit with the environment active (`. .venv/bin/activate`), because the hook calls `python`.
3. Settings > Paths & variables: Model project > Use suggested; every row green.
4. Run Control > Build scene facts > Build again, if sequences are missing. It repeats only those.
5. Run Control > Overnight: Sensor state, read-only = the scene facts; Results folder = a new folder; Training run id + `last.ckpt`; **Rehearse**.
6. Read the end of the log. Only then the night. Details: `docs/runbooks/OVERNIGHT_A6000.md`.

## Tasks
| | Task | Who | Done when |
|---|---|---|---|
| T1 | Rehearsal with the release model; fix what it finds | owner + Copilot | rehearsal ends with exit 0; frames link to facts by time; boxes, matches and report are there; bev layout and ranges equal the cloud run's config |
| T2 | The full night, then compare a few numbers with the project's own evaluation of the same checkpoint | owner + Copilot | same matching rule and score limit; a difference is explained, not tuned away |
| T3 | Combined view of several results folders (`worklog/results_folders.md`, step 3): design first | **stronger model + independent review**, not Copilot alone | two folders with the same scene facts version are compared; another version is refused with the reason; nothing is written in any folder |
| T4 | Module tests faster: measured, building stores is only about 9 % of the time, the queries are most of it (one `export` on a tiny store about 15 s), so the product queries are looked at first; the copied suite is over its 900 s limit on Windows and Linux (no test in it fails) | Claude | same results, same assertions, limit unchanged |
| T5 | Lidar model on the same release data: its configs read `label_dyo_ground_truth`, the release data is labelled `label_dyo` | stronger model for the design | both models are matched to the same labels, and the report says which |

The measurement cards C1 to C10: `docs/improvement_plans/cards/README.md`. Whole plan: `docs/improvement_plans/README.md`.
Labels beyond the evaluation range or the model grid count nowhere (SS-1, v5.346). **Still different from the project:** ignore regions are not honoured in the matching (SS-10), so false boxes and AP can differ when its config has that filter on.

## Do not change without a review by a person or a stronger model
- What decides whether a number is right: `pick_version`, `same_checkpoint`, `accepted_failures` in `tools/sensor_state/overnight.py`; matching, `store/link.py` and `gc` in `modules/sensor_state`.
- The danger zones of `AGENTS.md` (launcher, Model Forensic bridge, storage, capture hooks).
- If a check stops the night, find out why. Never loosen the check, a time limit or an assertion.
- No conclusions from a few sequences; no parameter tuning before T2.

## When something fails, give the assistant
version top left, command and run name, the last 40 lines of the log, `<results folder>/night/summary.txt`. No recording names, places or vehicle numbers.

First prompt: "Read AGENTS.md and worklog/HANDOVER_TARGET.md. Task T1. Here is the end of the log: ... Name the cause with file and line before you change anything."

## Log
- 2026-12-28: written; improvement plan and cards C1-C6 added.
- 2026-12-28: literature verdict, cards C1-C10 with prompts, order of work.
