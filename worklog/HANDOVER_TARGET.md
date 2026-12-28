# Handover: sensor state and model evaluation, continued on the target machine

For Copilot (or any assistant) and the owner. State of 2026-12-28, version v5.334. Rules: `AGENTS.md` section 5. This file says where we are and what is next;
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

## First hour on the target
1. Update in the GUI, restart; the version top left is v5.334 or newer.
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
| T4 | Module tests faster: `tests/test_results_folder.py` builds the same store several times; the copied suite needs 928 s of 900 s on Windows | Copilot | same assertions, limit unchanged |
| T5 | Lidar model on the same release data: its configs read `label_dyo_ground_truth`, the release data is labelled `label_dyo` | stronger model for the design | both models are matched to the same labels, and the report says which |

After T1 and T2: the measurement cards C1 to C6 in `docs/improvement_plans/cards/README.md` (C1 and C2 can run earlier). Whole plan: `docs/improvement_plans/README.md`.
**Until SS-1 (`docs/improvement_plans/topics/sensor_state.md`) is done, recall and AP of the workbench are not comparable with the project's:** labels beyond the evaluation range count as missed.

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
