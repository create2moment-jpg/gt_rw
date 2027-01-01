# Dataset checks

The full list of doubts, also about model and evaluation: [CONCERNS.md](../improvement_plans/CONCERNS.md).

Suspicions about the **data itself**, each with a finished check that runs over the full dataset. Claude finds the suspicion and builds the check on a small sample; the owner runs it on the A6000 and sees the real impact. No checkpoint, no GPU. The dataset is only read.

## Checks
| Check | Question | State | Result on the full data |
|---|---|---|---|
| [DC-1 Lidar point time](DC-1_lidar_point_time.md) | Do points and labels of moving objects belong to the same moment? | **ready to run** | open |
| DC-2 Near and far | Does a parked car keep its place in the world between near and far frames? ([prompt FP-04](../improvement_plans/gt_full_power/prompts/FP-04_pose_and_counts.md)) | prompt ready, not built | - |
| DC-3 Training and test apart | Does any test sequence share a drive with training? ([prompt FP-01](../improvement_plans/gt_full_power/prompts/FP-01_facts.md)) | prompt ready, not built | - |
| [DC-4 Label quality](DC-4_label_quality.md) | Which labels contradict themselves over time? | **ready to run** | open |
| [DC-5 Counts](DC-5_basic_counts.md) | What does training lose or misread: box limit, unknown classes, gaps, labels without points? | **ready to run** | open |
| [DC-6 Lidar in turns](DC-6_lidar_in_turns.md) | Do lidar points, labels and our position fit while we turn, and who is late? | **ready to run** | open |

## Run a check
Workbench: **GT quality > Training data > Try** (the result stands there too), or **Run Control > "Check the dataset"**. Choose the check, set the data folder and a report folder, start with *Try* (5 recordings, prints how long all take), then *Run*. Or in a terminal:
```sh
DCHECK_DATA=/data/loomy DCHECK_OUT=/data/checks sh commands/66_dataset_check.sh                    # try; DCHECK_NAME=basic_counts for the counts
DCHECK_MODE=run DCHECK_DATA=/data/loomy DCHECK_OUT=/data/checks sh commands/66_dataset_check.sh    # all, both kinds of labels
```
- Defaults = what the training reads: split TRAIN, dataset version 13, both kinds of labels (reported apart). A number of recordings means so many of **each** kind.
- Stop at any time; the same settings and folder continue. Another kind of labels later is added to what is already there.
- The log ends with a table and a verdict. `<report folder>/<check>/report.json` has the same numbers, without recording names, places or paths. Send that file (or the table) to Claude.
- `PARTIAL` in front of the verdict: some recordings are missing. Start it again.
- After a full run of DC-4: **GT quality > Data quality: what would we lose?** shows if leaving out splits would help ([GT quality](../../features/gt_quality.md)).
- The test split is refused: a check may lead to a design choice.

## From a suspicion to a decision
```mermaid
flowchart LR
  S["Suspicion<br/>page with the prediction,<br/>before the run"] --> C["Check<br/>built on a small sample"]
  C --> T["Try<br/>5 recordings"] --> R["Run<br/>1000 of each label kind,<br/>then all"]
  R --> J["report.json<br/>numbers and verdict"] --> D{"True on the<br/>full data?"}
  D -- yes --> F["Fix gets its prompt,<br/>then a training"]
  D -- no --> X["Concern cleared"]
```
1. **Suspicion:** a page here from [_template.md](_template.md), with the prediction and the meaning of each outcome written **before** the run.
2. **Check:** one file in `tools/dataset_checks/` with `TITLE`, `VERSION`, `measure(reader, key)`, `summary`, `lines`, `verdict`, and tests on made-up data whose answer is known. Add its name to the choice `DCHECK_NAME` in `integrations/gtwb_integ_ref/launch_commands.py`. Parallel work, stop and continue, and the report come from `run.py`.
3. **Run** on the full data (owner). A changed `VERSION` never mixes with older results.
4. **Result** into the page and the table above: date, workbench version, numbers, decision.

A check shows how often and how much something happens in the data. Whether a fix makes the **model** better needs a training or the error table; each page says which.
