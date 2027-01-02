# Training recorder: what the detection head does while it learns

**For:** seeing early whether a training works, and why not. A short training is enough; the model does not have to be good at the end.

## Start one

1. Run Control > **Record a short training** > *Smoke test*. 20 steps, a few minutes. The log ends with sentences such as "Matching: recorded."
2. Then *Short fine-tune* (1000 steps from a checkpoint) or *One night* (ends by the clock).
3. Open the tab **Head in training**. It also works while the training runs: press *Read again*.

The page answers five questions, each with one sentence first. The buttons at the top jump between them.

| Section | What is there | Needs |
|---|---|---|
| 1 Can I trust this run? | start check (checkpoint, warm-up, broken-gradient protection, frozen parts, empty kinds of label, early epochs) and the signs of the pictures | the start check needs the ledger |
| 2 What did it see? | frames and recordings, manual against automatic, planned share, waiting time | ledger |
| 3 Does it learn, and from whom? | found, loss, distance, scores, learning rate; by kind of label and place in the clip; time lag; jumps; recordings worth a look | the split needs the ledger |
| 4 How does the head work? | the other pictures of the recorder | recorder |
| 5 Is a difference real? | the recorded settings that differ from the training chosen under *Compare with* | both with a ledger |

## The training ledger

A third callback writes one line per batch into `ledger/` beside `head/`. A training without it (older, or switched off) shows the reason in sections 1 and 2; nothing else changes.

- **Start check:** every line is a recorded fact, marked *Fault*, *Look*, *Info* or *Fine*. The last epoch of an ended run is judged for ending early only when neither the planned steps nor a time limit can have cut it. The warm-up is held against the steps done once the run has ended. The best answer is "No known fault found", never "the run is fine".
- **Kinds of label:** manual and automatic labels are compared only with at least 20 recordings of each. Manual labels are few, from other places and times: a difference can come from that.
- **Loss:** objects per label and background per query, so a batch with few labels does not look bad by itself.
- **Time lag (experimental):** how far the boxes lie behind the labels, from moving objects, with a range offset estimated beside it and an uncertainty from the spread between recordings. Under 500 labels or 20 recordings nothing is said; under 0.02 s or twice the uncertainty: no lag measurable. If two kinds differ, one of them may be off in time; which one is not known. The true offset is usually **larger** than the number: a planted 0.20 s showed as 0.12 s on a weak head, because the matching between boxes and labels hides part of it.
- **Jumps:** a batch far above the median of the 101 batches around it. "Goes with" names the first that fits: broken values, few labels, one recording, all frames, else not clear. It is what happened together, not a proven cause.
- **Recordings worth a look:** every frame is held against the middle objects loss of its own kind of label in the batches around it. Listed: at least 1.3 times the usual, far outside the spread of its kind, and at least 5 frames. Runs under 100 batches list none. Such a recording can be hard or wrongly labelled.
- Recordings appear as short ids; the full split hash is in the tooltip and on the *Copy* button. No names.
- One pair of trainings without a second seed proves nothing.
- Only the first GPU is seen when several train. A whole night (100 000 batches) takes about 10 s to open once on the development PC, then it is kept.

| Kind | Starts from | Good for |
|---|---|---|
| Smoke test | new weights or a checkpoint | does everything work on this machine? |
| Short fine-tune | a checkpoint | how a trained head behaves: matching, sensors, tracked queries |
| One night | new weights or a checkpoint | how the first stretch of a training goes; comparing two ideas |

The learning rate plan is made for the full training, so a short one sees only its rising start. Set *Learning rate* under the advanced options if you want more.

## The closer looks

| Where | What | Reads |
|---|---|---|
| 1 | broken time steps, impossible speeds, another recording without a fresh start, sensors with almost no signal; examples | ledger |
| 2 | classes in the labels, sensor signal per kind of label | ledger |
| 3, after "Does it find the objects?" | the check on unseen recordings ([how to run it](check_checkpoints.md)) | `heldout/result.json` |
| 3 | labels found by class and distance, or by length; per kind of label; with *Compare with* the other training's share beside it | `ledger/slices.jsonl` |
| 5 | same start and same data? and what unseen recordings said | both ledgers |

- A cell with under 200 labels says "few".
- A time step is broken when it is missing or not positive, or over 20 % off the middle of its recording **and** of the run. A real gap in a recording counts too: it is a thing to look at, not a fault.
- A sensor value of exactly 0 was switched off by the training on purpose. Under 5 % of the usual of that sensor in the batches around it (about 200) is "almost no signal". With several cameras each is judged on its own, when the recorder wrote them one by one.
- The pair compares the start weights, the seed of the training, the seed of the data order, and batch by batch which frames both saw and their loss. On a GPU the loss can drift even with the same seed and data.
- An older ledger says "not recorded (older training)" in these places.

## The pictures of the recorder

*Signs to look at* (section 1) lists clear faults in words: broken numbers, a rising loss, a part that is not trained, a sensor that changes nothing, a memory that stays empty. Each leads to its picture. No sign does not mean the training is good.

| Picture | Healthy | Suspicious |
|---|---|---|
| Does it find the objects? | all lines rise | "newly seen" stays at 0: only followed objects are found |
| Loss before any weight | falls; last layer below the first | rises, or the layers lie on top of each other late in the training |
| Distance to the label, layer by layer | each layer closer | last layer further away than the first |
| Who gets the labels? | newly seen objects go to learned queries | tracked queries win them only through the advantage in the matching |
| How far do the weights move? | 0.0001 to 0.01 per step | a part far below the others: hardly trained; above 0.01: step too large |
| Which sensor changes the query? | every sensor takes part | one stays near 0 |
| Does it look at the object? | rises | flat: the sampling points do not find the object |
| Denoising | last layer clearly below the noisy start | no better than the start |
| Scores | the two lines part | they stay together |
| Learned loss weights | go towards 1 | far from 1 for long: the weight lags behind its loss |
| Tracked queries | a good share wins a label | many slots in use, few win: left-overs |
| Start points | move, then settle | do not move |

With *Compare with* a second training lies dotted over the first. One training each proves little: another random start differs too.

## What it costs, and what it does not touch

- **The training stays the same.** In tests the weights with and without recorder are equal bit for bit, in full and mixed precision. The recorder only reads; it uses no random numbers.
- If a part of the recorder fails, only that part is switched off and named on the page. The training goes on.
- It looks at one batch every 5, 23 or 53 steps (by kind) and averages the losses over all steps. On a CPU with a small model it took 1 to 3 % of the time; the smoke test prints the share on your machine.
- The ledger works on every batch: about 8 ms per step, 4 to 5 % on that small model. Not measured on a GPU; `ledger_seconds` against `seconds` in `ledger/start.json` gives the share. Switch it off with *Write down every batch*.
- Nothing is sent anywhere: the upload of the training project is switched off for a recording and its tracking server settings are removed. No recording names and no sensor data are stored, only numbers.
- Checkpoints: weights only, at chosen steps and at the end; skipped with a message when the disk has less than 20 GB free.

Files: `artifacts/training_records/<name>/` with `head/` (numbers), `checkpoints/` and `project/` (what the training itself writes). Delete the folder to delete the training.

## Limits

- One GPU. Gradients can be read in full precision and bf16, not with a loss scaler (fp16).
- "Which sensor changes the query" measures the change in the cross attention, not the value of a sensor for the result.
- "Newly seen" means: no running track was within 2 m. Frames before the first track of a drive are left out of the pictures about tracks. With new weights that can be all of them: no score is high enough yet to start a track, and those pictures stay empty.
- Scores are those of the main classes; sub classes are not judged.
- Tested with made-up data on a CPU. Real data and a GPU: that is what the smoke test is for.

## For developers

`adapters/capture/gtdebug_capture/train_stats/`: `stats.py` (calculations, no hooks), `collect.py` (hooks), `lightning.py` (registers the callbacks), `ledger.py`, `ledger_math.py`, `ledger_data.py`, `start_check.py` (the ledger, format `gtdebug.train_ledger` version 1), `files.py` (format `gtdebug.head_stats` version 1). Started by `tools/training_recorder/run.py`, read by `backend/gtdebug_backend/headstats/` (`ledger.py` and `ledger_checks.py` for the ledger, route `GET /api/x/headstats/runs/<id>/ledger?bins=30`; `slices.py`, `frames_check.py`, `pair.py` and `heldout.py` with the routes `runs/<id>/heldout` and `runs/<a>/pair/<b>`), drawn by `frontend/js/tabs/ext/head_training*.js`. The start tool and the page work without torch. Tests: `tests/capture/test_train_stats.py` and `test_train_ledger.py` (need torch and Lightning, else skipped), `tests/backend/test_headstats.py`, `tests/backend/test_headstats_ledger.py`, `tests/backend/test_headstats_closer.py`, `tests/frontend/test_head_training.js`, `tests/frontend/test_head_training_ledger.js`, `tests/frontend/test_head_training_slices.js`.
