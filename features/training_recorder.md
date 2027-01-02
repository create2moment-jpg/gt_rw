# Training recorder: what the detection head does while it learns

**For:** seeing early whether a training works, and why not. A short training is enough; the model does not have to be good at the end.

## Start one

1. Run Control > **Record a short training** > *Smoke test*. 20 steps, a few minutes. The log ends with sentences such as "Matching: recorded."
2. Then *Short fine-tune* (1000 steps from a checkpoint) or *One night* (ends by the clock).
3. Open the tab **Head in training**. It also works while the training runs: press *Read again*.

| Kind | Starts from | Good for |
|---|---|---|
| Smoke test | new weights or a checkpoint | does everything work on this machine? |
| Short fine-tune | a checkpoint | how a trained head behaves: matching, sensors, tracked queries |
| One night | new weights or a checkpoint | how the first stretch of a training goes; comparing two ideas |

The learning rate plan is made for the full training, so a short one sees only its rising start. Set *Learning rate* under the advanced options if you want more.

## What you see

*Signs to look at* lists clear faults in words: broken numbers, a rising loss, a part that is not trained, a sensor that changes nothing, a memory that stays empty. Each leads to its picture. No sign does not mean the training is good.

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

`adapters/capture/gtdebug_capture/train_stats/`: `stats.py` (calculations, no hooks), `collect.py` (hooks), `lightning.py` (two callbacks: recorder, checkpoints), `files.py` (format `gtdebug.head_stats` version 1). Started by `tools/training_recorder/run.py`, read by `backend/gtdebug_backend/headstats/`, drawn by `frontend/js/tabs/ext/head_training*.js`. The start tool and the page work without torch. Tests: `tests/capture/test_train_stats.py` (needs torch and Lightning, else skipped), `tests/backend/test_headstats.py`, `tests/frontend/test_head_training.js`.
