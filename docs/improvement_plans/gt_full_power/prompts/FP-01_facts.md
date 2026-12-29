# FP-01: facts on the target machine

Status: **ready**. Decides which parts of [../DESIGN.md](../DESIGN.md) are possible. Checks T1 to T10 with their background: [../studies/A_assets_and_data.md](../studies/A_assets_and_data.md) section 5.

| Fact | Decides |
|---|---|
| F1 test and training apart | everything: an overlap must be fixed before any number counts |
| F2 checkpoint, tracker, unseen manual sequences | whether the scorecard (FP-07, FP-08) can start or a new training comes first |
| F3 all lidar scans at the source | whether a data rebuild is worth discussing |
| F4 kind of compensation, frame spacing, sensors | the time fix, radar use |

## P1: prompt for Copilot (Terra), data set only
```text
ROLE AND GOAL: Answer factual questions about the ground-truth data set with one read-only script. Counts only, no conclusions.

READ FIRST: modules/sensor_state_loomy/src/sensor_state_loomy/reader.py and catalog.py (how recordings and samples are read).
The training code is read-only for you.

FACTS: Expected (owner): about 100k automatic and 7.5k to 8k manual sequences for training, about 1000 manual ones for test.
Versions the training config reads (DYO_OFFLINE_GROUND_TRUTH_DATASET_CONFIG): TRAIN 13, VAL 14, TEST 14. Open exactly these, never "the newest", and
print the versions read. If one is missing: STOP.
Every recording row has a "split_hash" (one sequence). A sequence is about 30 s at 2.14 frames per second. One drive can hold many sequences.

TASK: write tools/dataset_checks/_data_facts.py (a script of its own, not a check for run.py: it compares recordings with each other; argparse: --data, --out; standard library, numpy, pyarrow). It prints one table and writes JSON:
1. Sequences per split (train, val, test) and label kind (manual, auto).
2. F1: how many TEST sequences (manual) are also in TRAIN-manual, TRAIN-auto, VAL, compared by
   (a) split_hash; (b) drive, if a drive id column exists (check first: search the recording columns for "drive"); (c) same vehicle AND
   time ranges closer than 60 s, if both columns exist. Give each count as "x of N". If a column is missing write "not available", never 0.
3. VAL: number of manual sequences, and how many share a drive with TRAIN.
4. Frame spacing: histogram of the time between neighbouring frames in 200 sequences per split; share above 0.6 s.
5. Per split and label kind, for 200 sequences spread over the list: share with a radar stream, and share of frames that have a radar sample.
6. Manual labels: sequences, labelled frames, distinct tracks per class, median track length in frames.

TESTS TO WRITE FIRST: a made-up list of recordings with one shared split_hash, one shared drive, one neighbour 30 s apart -> 1, 1 (or 2 with the
hash), 1; a missing drive column -> "not available".

ACCEPTANCE: tests pass; the script runs twice with the same result; output has no ids, places, vehicle names or paths.

DO NOT: write into the data set; print hashes or vehicle names; open sensor files except where 4 and 5 need the sample tables.

STOP AND ASK WHEN: the number of test sequences is far from 1000; any count in 2 is above 0 (report it and stop: this comes before all other work);
a column named here does not exist and you cannot find what replaces it.
```

## P2: prompt for Copilot (Terra), checkpoint, tracker, source tables
```text
ROLE AND GOAL: Find out what exists. Read only. Report found / not found, with how you checked. Never guess.

QUESTIONS:
1. Is there a trained checkpoint of the ground-truth detection model (config sparse_detection_temporal_ground_truth or its lightweight variant)?
   Which config, training run id and date? Does it load?
2. Where is the tool that runs the forward and backward tracking after the model? Input and output format? Its thresholds?
   Were they ever chosen on the test sequences?
3. Which manual sequences did that checkpoint never see in training? (validation usage; count by class if possible)
4. Source tables compensated_pcds_v0 and lidar_frame_v1, if you have access: for 50 sequences, how many scans per second exist
   (2 = only the key frames, 10 = all scans)? Open one file per table to see that it is still stored.
5. Same tables: count the rows per compensation_type. What does the documentation or the config column say that "dynamic" does with moving objects?
6. Open 5 raw scans: how many different point times does one scan have?
7. Which model made the automatic labels in use, and was any test sequence in its training list?

ACCEPTANCE: one table: question, answer, how checked, "unknown" where it is unknown.

DO NOT: copy data out; start a training; change any config; paste recording ids, places, vehicle names or access data.

STOP AND ASK WHEN: you would need new access rights; a table does not exist under the name given.
```
