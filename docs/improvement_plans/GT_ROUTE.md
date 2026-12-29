# Improve the GT model: from idea to trained model

**One page for the owner and for Copilot: what can be done, in which order, with which prompt.** The reasons are in the linked pages. State 2026-12-29: nothing trained yet, no gain measured; every effect is a hypothesis.

```mermaid
flowchart LR
  C["1 Check the data<br/>no GPU, start now"] --> T
  K(["GT checkpoint"]) --> M["2 Measure today's model"]
  M --> T["4 Train one change"]
  B["3 Build<br/>switch off, start now"] --> T
  T --> A{"5 Better beyond<br/>the interval,<br/>two seeds?"}
  A -- yes --> N["New baseline"]
  A -- no --> R["Switch stays off,<br/>result written down"]
  N --> T
```
Steps 1 and 3 can run side by side now. Step 2 needs a GT checkpoint. Step 4 needs step 2, else a gain cannot be seen.

**From data quality to training:** DC-1 and DC-4 measure the data, FP-23 turns bad sequences into a filter, FP-10 repairs the time. Validation and test are never filtered.

```mermaid
flowchart LR
  DC1["DC-1 lidar point time"] -- "TIME ERROR for both<br/>kinds of labels" --> FP10["FP-10 training<br/>with the true time"]
  FP04["FP-04 pose"] --> DC4["DC-4 label quality"] --> FP23["FP-23 fewer but<br/>better sequences"]
  DC5["DC-5 counts"] --> FIX["Fixes in the loader:<br/>box limit, unknown classes, speed"]
```

## 1 Check the data (no GPU, no checkpoint)
All doubts behind these checks, with the fix for each: [CONCERNS.md](CONCERNS.md).

| What | Prompt or tool | State |
|---|---|---|
| Is test really separate from training? Which data, checkpoint and tracker exist? | [FP-01](gt_full_power/prompts/FP-01_facts.md) P1, P2 | prompt ready |
| Which labels does training lose; gaps, rare classes, labels without points | [DC-5](../dataset_checks/DC-5_basic_counts.md) | **tool ready** |
| Do lidar points and labels belong to the same moment? | [DC-1](../dataset_checks/DC-1_lidar_point_time.md), both kinds of labels | **tool ready** |
| Do parked cars stay in place from near to far? | [FP-04](gt_full_power/prompts/FP-04_pose_and_counts.md) | prompt ready |
| Which labels contradict themselves? | [DC-4](../dataset_checks/DC-4_label_quality.md), after FP-04 | prompt ready |
| How good are people at the same task? | [FP-05](gt_full_power/prompts/FP-05_label_team.md) | questions for the label team |

## 2 Measure today's model
| What | Prompt or tool | State |
|---|---|---|
| Facts of the running setup (missing values, start weights, frame rate) | [C1](cards/C1_gt_runtime_checks.md) P1, P2 | prompt ready |
| Score of raw model, after tracker, final label; which error costs most | [G-2](configs/gt_lidar_camera/G-2_manual_labels_score.md), FP-07, FP-08 | waits for FP-01: checkpoint and tracker |

## 3 and 4 Build and train
| Change | Should improve | Prompt | Training | State |
|---|---|---|---|---|
| **True lidar point time** | position and speed of fast objects | [FP-10](gt_full_power/prompts/FP-10_point_time.md) P1, P2 build, P3 train | short fine-tune first | build now; train after DC-1 says TIME ERROR for both kinds of labels |
| **Repairs of the loss + averaged weights** | stable training, fewer wrong gradients | [G-6](configs/gt_lidar_camera/G-6_repairs_and_ema.md) P1 to P5, [R-5](configs/1v5r_release/R-5_weight_averaging.md) P1 | one | build now; train after step 2 |
| **Track clean-up**: one size, smooth path, checked gaps | false boxes, size, far misses | [G-3](configs/gt_lidar_camera/G-3_offline_tracking.md) P1, P2 | none | build now |
| **Label confidence** per box and track | which labels the release model may trust | [G-9](configs/gt_lidar_camera/G-9_label_confidence.md) P1 | small fit | build now |
| **Fewer but better training sequences** (owner's idea) | less wrong teaching; mostly the automatic labels, 95 % of what is drawn | [FP-23](gt_full_power/prompts/FP-23_cleaner_training_data.md) P1 list, P2 filter, P3 train | two or three | build P2 now; list after DC-4 |
| Single contradicting boxes to "ignore" | the same, when faults are spread over all sequences | decided by FP-23 P1 | one | after DC-4 |
| Better start point per decoder layer | position | [R-4](configs/1v5r_release/R-4_reference_refinement.md) P1 (same code) | one | after a gain on the release model or its check |
| Several lidar scans, past and future | far objects with few points | [G-5](configs/gt_lidar_camera/G-5_lidar_sweeps.md) | one, larger | no prompt: needs FP-01 (are all scans stored?) |
| Learned track refiner | position, size | [G-10](configs/gt_lidar_camera/G-10_learned_track_refiner.md), FP-16 | one | no prompt: needs step 2 |
| New system: whole recording, one query per object | everything, beyond the state of the art | [DESIGN](gt_full_power/DESIGN.md) | several | no prompt: needs steps 1 and 2 |

A plan without a prompt has none on purpose: the named result can still change what is built. Claude writes it as soon as the result is there.

## Training rules
They apply to every training prompt.
1. **One change per training.** Two arms, same data version, sequences, seed, steps and learning rate. The composed configs differ in exactly the lines of the change. What comes from outside the config (a list, a table, an environment variable) is logged with its sha256 and stored with the result.
2. **Off = today.** With the switch off, outputs and losses equal the unpatched code bit for bit. This test comes before any training.
3. **Data.** Train on training sequences only. Decide on manual sequences the model never saw, apart by drive; this list is fixed once, before the first comparison (concern [E7](CONCERNS.md#e7-there-is-no-fixed-set-to-decide-with)). TEST (about 1000 manual sequences) is read once, for a finalist, never to choose.
4. **Small first.** 200 steps as a smoke test, then the shortest training that can show a direction, then the full one.
5. **Prediction first.** Which number should move, and which must stay equal, is written before the start.
6. **Reading the result.** Difference with a 95 % interval over whole recordings. Inside the interval = "no effect". A gain needs a second seed.
7. **Report.** By class, distance and speed: recall, precision, F1 at 1 m, centre error, velocity error (true speed from the track, because manual labels may carry none). Result, config, checkpoint id and decision go into the plan's result table.
8. **The owner starts trainings.** Copilot prepares the command, the config diff and the smoke test.
9. Weights and data stay inside the company.

## 5 Accept or reject
Accepted: better beyond the interval with two seeds, and no class or distance band clearly worse. Then it becomes the new baseline and the next change is compared with it. Rejected: the switch stays off, the result is written down, so nobody tries it again without a new reason.
