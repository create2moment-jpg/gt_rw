# FP-23: train on fewer but better sequences

Status: **idea of the owner, 2026-12-29. P2 can be built now; P1 waits for the numbers of [DC-4](../../../dataset_checks/DC-4_label_quality.md); P3 (training) after P1 and a measured baseline.**

## Idea
Rank the training sequences by label quality, leave the worst out, train on the rest. If quality matters more than amount, the model gets better although it sees less.

## Facts [read in code]
- Training draws **5 % manual, 95 % automatic** (`manual_label_ratio = 0.05` in `get_run_config_loomy_temporal_gt`). There are about 100k automatic and 7.5k to 8k manual sequences. So the **automatic** part is where a filter can change most, and where there is enough to give away.
- The recordings are chosen by a filter function that the config names as text (`TaskIteratorConfig.recording_filter_module_name`, `recording_filter_function_name`). A new filter can live in its own module; no existing file is edited.
- Draws are random with fixed weights. With the same number of steps, a smaller selection means the same training length, each sequence seen more often.

## What can go wrong, and the rule against it
| Risk | Rule |
|---|---|
| The "worst" sequences are the **hard** ones: night, rain, far objects, rare classes. The model then gets worse exactly there | rank **inside groups** (label kind, day/night, road type), never over everything; compare the content before and after; protected classes keep at least 90 % of their tracks |
| A gain comes from the smaller amount or from chance | **control arm: a random selection of the same size** with the same groups |
| The rules miss objects that nobody labelled | the filter cannot find those; label confidence ([G-9](../../configs/gt_lidar_camera/G-9_label_confidence.md)) and labelling twice ([FP-05](FP-05_label_team.md)) can |
| The test gets easier | **never** filter validation or test |

**Cheaper alternative for single errors:** if DC-4 finds faults in single boxes and not whole sequences, set those boxes to "ignore" and keep the sequence. Filter sequences only when faults pile up in some of them. P1 answers which case we have.

## P1: how are the faults spread, and which sequences go
Waits for: DC-4 has run on all training sequences and its rules were confirmed by looking at 30 cases each.
```text
ROLE AND GOAL: Turn the results of the label quality check into a list of training sequences to keep. No training.

READ FIRST: this page; docs/dataset_checks/DC-4_label_quality.md; tools/dataset_checks/run.py (results.jsonl, tag()).

FACTS: results.jsonl has one line per sequence; "id" = tag(split_hash) = first 16 characters of sha256. Per rule: [checked, fired];
per sequence: tracks per class, share of moving tracks. Labels per class and distance: results.jsonl of DC-5 (basic_counts, field "classes", same ids).
Day/night and road type: reader.metadata(recording_key), fields time_of_day and road_type; tag(recording_key) gives the id.
All three from TRAIN, dataset version 13.

TASK: tools/dataset_checks/_keep_list.py
1. Fault score of a sequence = for each rule: (fired + 1) / (checked + 20), divided by the median of that value over all sequences of the same label
   kind; the score is the largest of these. The +1 and +20 keep short sequences from ranking first by chance. Use only rules DC-4 confirmed.
2. Report first: which share of all fired labels lies in the worst 5, 10, 20, 50 % of the sequences? Compare with chance: rare faults pile up
   in some sequences even when all are equally good. Draw 200 times (seed 0) fired ~ binomial(checked, common rate of the label kind and rule), rank the
   drawn data the same way, take the mean share of the worst 20 %. If the real share is less than 10 percentage points above it, the faults are spread
   evenly: STOP and report "use ignore for boxes, not a sequence filter". Report both numbers.
3. Groups: label kind x day/night x road type (scene facts, where known; else "unknown" is a group of its own). Rank inside each group.
4. Write two lists for the AUTOMATIC sequences, --keep 0.5 by default: keep_quality.txt (best half of each group) and keep_random.txt (a random half
   of each group, seed 0). Manual sequences are always kept. One id per line, sorted.
5. Content table for all / quality / random: sequences; tracks per class; labels per class and distance band; share of night; share of moving objects.
6. Guard: a class with fewer than 90 % x keep of its tracks left in keep_quality is "protected": add back the best sequences that contain it, and
   say how many were added. Then draw keep_random again with exactly the final number of keep_quality in every group: same size, group by group.

TESTS TO WRITE FIRST (made-up results): 100 sequences, 20 with many faults -> none of the 20 in keep_quality; a group with only faulty sequences
still keeps its half; a rare class that lives only in faulty sequences is protected; same seed -> same random list; same fault rate everywhere with 0.6 and with 3 faults per sequence
-> STOP text both times; after the guard both lists have the same length per group.

ACCEPTANCE: tests pass; the spread numbers and the content table are reported.
DO NOT: use validation or test sequences; put recording names into the lists or the report; change the keep share after seeing a training result.
STOP AND ASK WHEN: step 2 says spread evenly; quality and random differ in any class by more than 15 % after the guard.
```

## P2: the filter (own module, nothing edited)
```text
ROLE AND GOAL: A recording filter that keeps only the training sequences of a list. Off unless the config names it.

READ FIRST
- GT_Research_Workspace: AGENTS.md, PROJECT_RULES.md (section 4), integration_package/changesets/training_probe/* (an additive change set), this page.
- Reference (read-only), GTC = xtorch_usecases/src/xtorch_usecases/multimodal/configs/model/sparse_detection_temporal_ground_truth/ :
  GTC/data_filters.py (get_iterator_config_for_custom_split, filter_recordings_for_auto_labels_only), GTC/model.py (iterator_configs),
  and its test
  test_data_filters.py below xtorch_usecases/tests/xtorch_usecases_tests/ (search the name).

CHECK FIRST AND REPORT
C1 columns of the recordings table that reaches the filter. Is the sequence hash there ("split_hash")? Name and type.
C2 how the function is looked up by module and function name, and whether data loader workers can import a module from gt_workbench/.

TASK (additive change set integration_package/changesets/quality_filter/, new files below gt_workbench/)
1. quality_filter.py: filter_auto_by_list(recordings_subset, *, task_name, usage) -> DataFrame.
   Calls filter_recordings_for_auto_labels_only first. For usage TRAINING it then keeps rows whose sha256(split_hash)[:16] is in the list.
   For every other usage it returns the result of the first call unchanged.
2. The list path comes from the environment variable GTWB_KEEP_LIST. Not set, missing file or empty file: raise an error with a clear text.
   Never train silently on everything.
3. Log once: sha256 of the list file, rows before, rows after, ids of the list that were not found (a count). The composed configs of two lists are
   identical, so this line is the only proof of which list a training used.
4. Config: only the iterator "sparse_detection_auto" gets the new module and function name. The manual iterator and both weights stay.

TESTS TO WRITE FIRST: 4 made-up rows (auto in list, auto not in list, manual, other task): TRAINING -> only the first; VALIDATION and TEST -> same
as filter_recordings_for_auto_labels_only; no list -> error; the input table is not changed.

ACCEPTANCE: tests pass; on real data the counts of rows before and after match the list; the iterator weights are still 0.05 and 0.95, and of
2000 drawn sequences 3.5 to 6.5 % are manual (fewer draws say nothing).
DO NOT: edit data_filters.py or model.py; filter validation or test; write names into logs.
STOP AND ASK WHEN: C1 has no sequence hash; the row count differs from the list by more than 1 %.
```

## P3: training and comparison
Waits for: P1 lists, P2 reviewed, and a baseline measured on unseen manual sequences. The [training rules](../../GT_ROUTE.md#training-rules) apply.
```text
ROLE AND GOAL: Prepare three trainings that differ only in the automatic sequences they may draw from, and evaluate them.

ARMS (same config, seed, steps, learning rate, data version, 5 % manual):
  A0 all automatic sequences      A1 keep_quality.txt      A2 keep_random.txt (same size as A1)
Start from the same initial weights. Do not fine-tune from today's checkpoint: it has already seen the sequences that A1 leaves out.
If three full trainings cost too much: A1 and A2 first, both shortened to the same number of steps.

READING THE RESULT (by class, distance, day/night, speed; interval over whole recordings; unseen manual sequences, not TEST)
  A1 better than A2 and at least as good as A0  -> quality helps: A1 becomes the selection; next step a stricter list
  A1 better than A2, worse than A0              -> quality helps, but amount helps more: keep all, give bad sequences a lower weight instead
  A1 equal to A2, both equal to A0              -> we have more automatic data than the model needs: shorter trainings, no quality effect
  A1 worse than A2                              -> the filter removed useful hard cases: reject, look at the content table

ACCEPTANCE: A1 and A2 differ in one environment value only; the logged sha256 of each list is stored with its result; the table; one of the four sentences above.
DO NOT: choose the keep share by the result on TEST; compare arms with different numbers of steps; start the trainings yourself.
STOP AND ASK WHEN: a protected class is worse in A1 beyond its interval; losses differ strongly in the first 1000 steps (check the loader first).
```

## Later, one at a time
- **More manual:** 5 % manual is a setting, not a law. Raising it is one number in the config and a training of its own.
- **Weights instead of a cut:** bad sequences are drawn less often instead of never.
- **The existing manual-only fine-tune** (`get_run_config_loomy_temporal_gt_finetune`: 3 epochs, 100,000 frames each) is already "fewer but better" in its strongest form. Question for the owner: was today's model fine-tuned with it, and what did it bring?
