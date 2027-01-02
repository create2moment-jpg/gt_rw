# Concerns: what could be wrong, one by one

**Every doubt about data, model and evaluation of the GT model in one list.** For each: why it matters, how to check it, what we do if it is true. Work through it from top to bottom of the next table; most checks answer several concerns at once.

35 concerns: 19 about data, 9 about model and training, 7 about evaluation. State 2026-12-29: **nothing here is confirmed on the full data.** "Read in code" means the mechanism exists; how often it happens is open.

## Where each concern bites
```mermaid
flowchart TD
  subgraph DATA["Data"]
    direction LR
    REC["Recording<br/>D1 lidar time, D12 gaps<br/>D13 no-return points<br/>D15 pose, D19 scan window"] --> LAB["Labels<br/>D5 to D8 wrong, missing, copied<br/>D9 rare, D16 other moment<br/>D17 no speed"]
    LAB --> SPLIT["Sequence lists<br/>D2 test in training<br/>D14 kinds mixed"]
    SPLIT --> LOAD["Loader<br/>D3 box limit, D4 classes<br/>D10 ghosts, D11 broken<br/>D18 scan cut, M1 time field"]
  end
  subgraph MODEL["Model and evaluation"]
    direction LR
    TRAIN["Training<br/>M2 start weights, M3 to M5 loss<br/>M6 by heart, M8 sensor off<br/>M9 10 frames"] --> USE["Whole sequence<br/>M7 crowded scenes"]
    USE --> EVAL["Evaluation<br/>E1 to E7"]
    EVAL --> DEC["Decision<br/>keep or reject"]
  end
  DATA --> MODEL
```

## Do these, in this order
| # | Action | Who | Answers | State |
|---|---|---|---|---|
| 1 | Run Control > *Check the dataset* > **Counts** ([DC-5](../dataset_checks/DC-5_basic_counts.md)) | owner | D3, D4, D6, D9, D12, D13, D17, D18, D19 | **ready to run** |
| 2 | The same form > **Lidar point time** ([DC-1](../dataset_checks/DC-1_lidar_point_time.md)) | owner | D1, D16 | **ready to run** |
| 2b | The same form > **Lidar, labels and our position in turns** ([DC-6](../dataset_checks/DC-6_lidar_in_turns.md)) | owner | D19, part of D15 | **ready to run** |
| 3 | [FP-01](gt_full_power/prompts/FP-01_facts.md) P1, P2 | Copilot | D2, D8, part of E2 | prompt ready |
| 4 | [C1](cards/C1_gt_runtime_checks.md) P1, P2 | Copilot | M1, M2 | prompt ready |
| 5 | [Facts of a training job](#prompt-facts-of-a-training-job) | Copilot | D10, D11, D14, M5 | prompt ready |
| 6 | [FP-04](gt_full_power/prompts/FP-04_pose_and_counts.md) | Copilot | D15 | prompt ready |
| 7 | [FP-05](gt_full_power/prompts/FP-05_label_team.md) | owner asks the label team | D7, E3 | questions ready |
| 8 | [DC-4](../dataset_checks/DC-4_label_quality.md), after 6: a wrong pose looks like a wrong label | owner | D5 | **ready to run** |
| 9 | Score table of today's model ([G-2](configs/gt_lidar_camera/G-2_manual_labels_score.md)) | after 3 and 4 | M6, M7, M9, E1, E2, E5, E6 | waits for a checkpoint |

**Settings for 1 and 2:** leave the defaults: split TRAIN, both kinds of labels, dataset version empty (the training reads version 13; validation and test are version 14). 1000 recordings of each kind are a good first run. Rows 1 to 4 do not wait for each other, but **3 and 4 must be finished before row 9 and before any training.**

Send each report to Claude. The result goes into this page, and the fix gets its prompt.

## Data
### D1 Lidar points and labels of moving objects are from different moments
- **State:** open
- **Why:** at 30 m/s this can be more than the 1 m the score allows; the model cannot know it.
- **Basis:** seen in one local recording; the loader fills the time field with a missing value.
- **Check:** [DC-1](../dataset_checks/DC-1_lidar_point_time.md)
- **If true:** [FP-10](gt_full_power/prompts/FP-10_point_time.md) gives the model the true time.

### D2 Test drives are also in training
- **State:** open
- **Why:** then every score is too good, and no comparison counts.
- **Basis:** no code compares the two sets (F-184). Only a doubt.
- **Check:** [FP-01](gt_full_power/prompts/FP-01_facts.md) P1, P2
- **If true:** stop everything else; take these drives out of training.

### D3 Crowded frames lose labels
- **State:** open
- **Why:** after 250 boxes the rest is dropped and trained as "nothing there". The ignore regions go first. A box whose centre is outside the grid is dropped too, even when it reaches in.
- **Basis:** read in code (F-98). How often: unknown.
- **Check:** [DC-5](../dataset_checks/DC-5_basic_counts.md)
- **If true:** surplus boxes become ignore, or a higher limit.

### D4 Objects of unknown classes are trained as background
- **State:** open
- **Why:** the model is punished for seeing a real object.
- **Basis:** read in code (F-121). How often: unknown. Seen by the owner on 2027-01-01 in the test data: a parked motorbike whose label is named "Motorbike" instead of "RidableVehicle". The loader takes only the four main names, because the ground truth config does not use the list that turns "Motorbike" into a ridable vehicle; such a label is neither trained nor counted.
- **Another way:** turn such names into their main class with the project's own list (`SOURCE_LABEL_TO_CLASS`, then the parent class). That gives more examples of a rare class, but changes the test numbers too, so count first.
- **Check:** [DC-5](../dataset_checks/DC-5_basic_counts.md)
- **If true:** turn them into ignore boxes, same change as D3.

### D5 Labels contradict themselves over time
- **State:** open
- **Why:** jumping, turning or growing boxes teach wrong positions, and also limit the score.
- **Basis:** doubt.
- **Check:** tab **GT quality** for the evaluated sequences (seconds), [DC-4](../dataset_checks/DC-4_label_quality.md) for the training data, best after FP-04
- **If true:** whole sequences out ([FP-23](gt_full_power/prompts/FP-23_cleaner_training_data.md)) or single boxes to ignore.

### D6 Labels that no sensor can see
- **State:** open
- **Why:** the model learns to invent boxes.
- **Basis:** no filter for hidden objects on this data path (F-166).
- **Check:** [DC-5](../dataset_checks/DC-5_basic_counts.md)
- **If true:** ignore or lower weight, by distance.

### D7 Real objects without a label
- **State:** open
- **Why:** correct detections count as errors, in training and in the score.
- **Basis:** doubt; no rule on the labels alone can find them.
- **Check:** tab **GT quality**, *Several models see it, no label*: needs the results of two configs, then judge 30 cases ([DQ-3](topics/designs/DQ-3_missing_labels.md)). It finds some, never all: what every model misses stays unseen. For that, clips labelled twice (FP-05).
- **If true:** correct the test labels first, then label confidence ([G-9](configs/gt_lidar_camera/G-9_label_confidence.md)).

### D8 Automatic labels repeat the errors of the model that made them
- **State:** open
- **Why:** they are 95 % of what training draws. A new model then learns the old mistakes.
- **Basis:** the draw rate is read in code; which model made them is only a comment in the config.
- **Check:** FP-01 P2, then DC-4 with manual and automatic apart.
- **If true:** FP-23, G-9, or a higher share of manual labels.

### D9 Too few rare or far objects
- **State:** open
- **Why:** the model does not learn them, and their score is noise.
- **Check:** [DC-5](../dataset_checks/DC-5_basic_counts.md)
- **If true:** draw such sequences more often; ask for manual labels exactly there.

### D10 Ghost labels are cleaned only partly
- **State:** open
- **Why:** a list removes known ghost objects, for listed sequences only, and also in the evaluation. Cleaned and not cleaned sequences are mixed.
- **Basis:** reported by an earlier reading (F-25, F-26), the matching rule is faulty; effect unknown.
- **Check:** [facts of a training job](#prompt-facts-of-a-training-job)
- **If true:** repair the rule, apply it to training only.

### D11 Broken samples train as if they were good
- **State:** open
- **Why:** a loader error is only logged; a missing camera image becomes a dummy marked valid; a missing calibration is replaced by a default.
- **Basis:** read in code (F-122, F-123). How often: unknown.
- **Check:** [facts of a training job](#prompt-facts-of-a-training-job)
- **If true:** mark them invalid, stop the training above a limit.

### D12 Gaps in time
- **State:** open
- **Why:** the tracker counts frames, not seconds. After a gap, speed and identity are wrong.
- **Check:** [DC-5](../dataset_checks/DC-5_basic_counts.md); evaluated sequences: tab **GT quality**
- **If true:** split or drop these sequences.

### D13 A large part of the lidar points lies at the sensor itself
- **State:** open
- **Why:** "no return" points flood one cell of the grid.
- **Basis:** 35 % in one local recording, 0.2 % in the other. Effect on the model unknown, maybe none.
- **Check:** [DC-5](../dataset_checks/DC-5_basic_counts.md)
- **If true:** remove them before the network, one training.

### D14 Manual and automatic labels are mixed up in some recordings
- **State:** open
- **Why:** the kind is taken from the first interval of a recording, not from the frame. Splits by label kind are then wrong.
- **Basis:** read in code (F-118).
- **Check:** [facts of a training job](#prompt-facts-of-a-training-job)
- **If true:** decide by frame, or leave mixed recordings out.

### D15 Parked objects move between near and far frames
- **State:** open
- **Why:** then the car's own position is wrong, and far labels cannot be better than that.
- **Basis:** some drift in the local sample, cause open.
- **Check:** [FP-04](gt_full_power/prompts/FP-04_pose_and_counts.md)
- **If true:** correct the poses before any far-range work.

### D16 Automatic and manual labels belong to different moments
- **State:** open
- **Why:** automatic labels come from a model that saw the shifted lidar points, so they may follow them; manual ones may not. Then 95 % of the training teaches another position than the test asks for, and giving the model the true time (FP-10) teaches it to ignore that time.
- **Basis:** mechanism only, not measured.
- **Check:** [DC-1](../dataset_checks/DC-1_lidar_point_time.md), manual and automatic labels apart
- **If true:** before FP-10, shift the automatic labels to the frame time, or compare on manual labels only.

### D17 Manual labels carry no speed
- **State:** open
- **Why:** the loader trains speed only for labels that have velocity, acceleration and yaw rate. Then speed is learned from automatic labels only, the manual-only fine-tune does not train it at all, and a speed error cannot be read from the manual labels.
- **Basis:** seen in the only local manual recording: none of 105 labels has a velocity; in the automatic one all have it.
- **Check:** [DC-5](../dataset_checks/DC-5_basic_counts.md)
- **If true:** compute the speed from the track (positions before and after), for the evaluation first, then for the training.

### D18 A large lidar scan loses its last part
- **State:** open
- **Why:** the loader keeps 460,800 points and cuts at the end of the file. The file is in firing order, so one sector goes blind.
- **Basis:** read in code. How often: unknown, never in the sample.
- **Check:** [DC-5](../dataset_checks/DC-5_basic_counts.md)
- **If true:** remove the "no return" points first, or thin evenly.

### D19 The lidar scan is not from the frame time
- **State:** open
- **Why:** up to 50 ms are accepted. At 30 m/s of our own speed that is 1.5 m, if the points are not corrected to the frame time. In a turn everything far away is off, also parked cars: at 40 degrees per second, 50 ms turn the scene by 2 degrees, 0.9 m at 25 m. Labels beside the points cost the model hits it deserves: a miss and a false box at once.
- **Basis:** the window is read in code; the correction is not verified. 0 and 4 ms in the sample. Seen by the owner on 2027-01-01 in one sequence of the test data: in a sharp turn the lidar points of parked cars lie inside the boxes of the model and beside the labels, by more with distance, and a car 25 m behind was counted as missed for one frame with its box next to it; after the turn they fit again. One look at a picture, cause open.
- **Check:** [DC-6](../dataset_checks/DC-6_lidar_in_turns.md): says who is late, lidar or labels. Offsets alone: [DC-5](../dataset_checks/DC-5_basic_counts.md)
- **Also look at:** the error of parked cars against our turning speed, over all sequences of a night: Scorecard, card **Error while we turn**, button *Check*. A straight line through zero is a time error, and its slope is the time. The card does not say which side is late: when models with different sensors show the same time, suspect the labels or the lidar time; when only one shows it, suspect that model.
- **If true:** a smaller window, or correct the points.

## Model and training
### M1 The lidar time field may remove points
- **State:** open
- **Why:** a missing value removes the whole point. It is probably saved by a number conversion, but that depends on the machine.
- **Basis:** read in code (F-58). It becomes 0 for unsigned and short whole numbers, a huge negative value for 32 and 64 bit ones, and stays missing for decimals. Which type the files have is checked in C1.
- **Check:** [C1](cards/C1_gt_runtime_checks.md) P1, P2
- **If true:** urgent; FP-10 replaces the value.

### M2 The cameras may start from random weights
- **State:** open
- **Why:** the start weights come from an environment variable; without it there are none, and no warning.
- **Basis:** read in code (F-94).
- **Check:** [C1](cards/C1_gt_runtime_checks.md) P1, P2
- **If true:** set it, train again. Large effect possible.

### M3 False boxes far away are not punished
- **State:** open
- **Why:** near an ignore box, 15 % of the distance is tolerated: 15 m at 100 m. Empty rows of the list act as an ignore box at our own car.
- **Basis:** read in code (F-85, F-24).
- **Fix:** [G-6](configs/gt_lidar_camera/G-6_repairs_and_ema.md) P4, P5. Can be built now.

### M4 The training loss has known faults
- **State:** open
- **Why:** background examples get a speed target; invalid frames still train.
- **Basis:** read in code (F-49, F-23).
- **Fix:** G-6 P1, P2. Can be built now.

### M5 Training steps are cut too often
- **State:** open
- **Why:** if the gradient limit acts in most steps, loss weights and learning rate do not mean what the config says.
- **Basis:** doubt (F-83 describes it for the release model).
- **Check:** [facts of a training job](#prompt-facts-of-a-training-job)
- **If true:** a review of loss scale and limit before any other training.

### M6 The model learns the training data by heart
- **State:** open
- **Why:** no augmentation is used (F-163).
- **Check:** the same score on training and on unseen manual sequences.
- **If true:** augmentation that is the same for a whole sequence, as its own plan.

### M7 Objects are lost in crowded scenes
- **State:** open
- **Why:** the memory keeps the 256 best; tracks below are forgotten (F-32).
- **Check:** misses by number of objects in the frame.
- **If true:** track clean-up ([G-3](configs/gt_lidar_camera/G-3_offline_tracking.md)) first, then the memory rule.

### M8 A tenth of the training runs without a sensor
- **State:** open
- **Why:** for about 10 % of the samples camera, lidar or radar is switched off, while all labels stay, also those only the missing sensor could see. The GT model always has all sensors, so this may teach it to invent boxes.
- **Basis:** read in code: probability 0.1, every sensor can be dropped, no exception in the GT config.
- **Check:** the composed config of the last training, then one training with 0.
- **If true:** set it to 0, one line in the config.

### M9 The model trains on 10 frames and is used on whole sequences
- **State:** open
- **Why:** what its memory does after 5 seconds was never trained. Errors may grow along the sequence.
- **Basis:** read in code (10 frames in training, the whole sequence in the evaluation).
- **Check:** the score by frame number, from the results of row 9.
- **If true:** a longer training sequence for a short fine-tune.

## Evaluation
### E1 The main number does not see what we want to improve
- **State:** open
- **Why:** it stops at 120 m and does not contain F1, position or size (F-131). Empty groups count as 0 (F-178).
- **Fix:** decide by our own table: class, distance, speed.

### E2 Thresholds were chosen on the test set
- **State:** open
- **Why:** precision and recall look better than they are (F-183), and they are not those of the exported labels.
- **Fix:** choose thresholds on unseen manual sequences outside the test set.

### E3 The error of the manual labels is unknown
- **State:** open
- **Why:** below it, no gain can be shown.
- **Fix:** 40 to 50 clips labelled twice, blind.

### E4 Different tools judge the same box differently
- **State:** open
- **Why:** match distances of 0.5 to 4 m, 1 m and 2 m; ignore regions sometimes count as errors ([scores](topics/scores.md)).
- **Fix:** one rule, frozen before comparing. The cards [C3](cards/C3_the_same_predictions_under_the_existing_rules.md) and [C6](cards/C6_project_evaluation_with_and_without_the_ignore_filter.md) show the size of the effect on the release model.

### E5 Some test frames are never scored
- **State:** open
- **Why:** incomplete batches are dropped in the evaluation too (F-134).
- **Check:** number of scored frames against number of labelled frames.
- **Fix:** keep the last batch.

### E6 The score is for the raw model, the product is the final label
- **State:** open
- **Why:** the tracker after the model can repair or damage the result.
- **Fix:** score raw model, after tracker, final label side by side (G-2).

### E7 There is no fixed set to decide with
- **State:** open
- **Why:** validation during training is switched off, and no page names the manual sequences the model never saw. Without them, choices drift to the test set.
- **Basis:** read in code (`limit_val_batches` is 0 for training).
- **Check:** FP-01 counts the manual validation sequences and how many share a drive with training.
- **If true:** fix this list once, before the first comparison.

## How the pipeline takes care of it
A finding is only safe when a gate catches it next time. **Today no gate runs by itself:** the checks are started by hand. A gate gets its limit after the first full run shows what is normal.

| Gate | Question | Covers | Tool today |
|---|---|---|---|
| **1 New dataset version** | complete, on time, consistent, test apart? | D1 to D6, D9, D12 to D19 | DC-1, DC-4, DC-5 and DC-6 are ready. **No tool yet:** D2 (FP-01), D14 (job facts), D15 (FP-04) |
| **2 Selection for training** | which sequences and boxes teach, with which weight? | D5, D6, D8, D9, D16 | [FP-23](gt_full_power/prompts/FP-23_cleaner_training_data.md), to be built |
| **3 Start of a training** | right start weights, data, one change only? | M1, M2, M8, D10 | C1, config diff in every training prompt |
| **4 During training** | errors, cut steps, loss balance? | D11, M4, M5 | Training & Loss tab; the job facts below |
| **5 Result** | better by class, distance, speed, beyond chance, on unseen data? | M3, M6, M7, M9, E1 to E7 | results store and Overview; G-2 for the GT model |
| **6 Labels go out** | which labels may the release model trust? | D7, D8, E6 | [G-9](configs/gt_lidar_camera/G-9_label_confidence.md), to be built |

**Next step for the gates** (after runs 1 and 2): one command that runs all finished checks on a new dataset version and compares them with the version before.

## Prompt: facts of a training job
```text
ROLE AND GOAL: Read the log, the composed config and the metrics of the newest finished ground-truth training (config sparse_detection_temporal_ground_truth)
and count events. Read only. No conclusions, no training.

READ FIRST: docs/improvement_plans/CONCERNS.md (D10, D11, D14, M5, M8) and docs/ground_truth/11_findings.md (F-25, F-26, F-83, F-118, F-122, F-123).

QUESTIONS (answer each with number, how checked, or "not logged"; never guess)
1. D11: how many samples failed in the loader? multimodal_processor (xtorch_common/src/xtorch_common/datasets/loomy/multimodal_dataset.py)
   logs them with an EMPTY text, so count the tracebacks that pass through this function, grouped by exception type.
2. D11: are dummy camera images and the calibration fallback logged at all
   (xtorch_common/src/xtorch_common/datasets/alliance/loader/multiview.py)? If not, write "not logged".
3. D10: how many boxes did the ghost filter remove (tasks/sparse_detection/gt_filter.py)? The counter boxes_removed is per process and logged only
   every 100 boxes, so count the lines "Removing box by" per usage (training, evaluation). Say how many processes wrote the log.
4. D14: in the recordings table, how many recordings of TRAIN, VAL and TEST have more than one interval for the ground-truth task, and how many of them
   mix manual and auto? Counts only.
5. M5: gradient_clip_val, and the share of steps whose gradient norm before clipping is above it, if the norm is logged.
6. M8: modality_dropout_params in the composed config: probability, and which sensors may be dropped.
7. The logged log-sigma (uncertainty weight) of each loss part at the start, the middle and the end.

ACCEPTANCE: one table: question, answer, how checked. No recording ids, places, names or paths.
DO NOT: change code or config; start a job; print ids; treat a missing counter as 0.
STOP AND ASK WHEN: no finished training of this config exists (then answer only question 4); more than 1 % of the samples failed to load.
```

## Adding a concern
Next free number of its letter, the same lines (state, why, basis, check, if true), and a row or an entry in the first table. A number is never used again. The line **State** of a concern is the one that counts: `open`, `confirmed` (it is true), `cleared` (it is not), `fixed`; after the word the date and a link to the result. A closed concern stays here. More detail on the code findings F-xx: [findings register](../ground_truth/11_findings.md). The release model (camera and radar) has its own open points in [configs/1v5r_release](configs/1v5r_release/README.md); it is not part of this list.

## Results
| Date | Concern | Result | Decision |
|---|---|---|---|
