# HR-2: Training recorder, statistics of the detection head during a training

Status: **design, not reviewed, nothing built**. Origin: the owner, 2027-01-02: "a comprehensive setup of debugging during training, or collecting training time statistics to give me insights about the transformer head". Moves *live values during the training* of [HR-1](HR-1_head_report.md) from later to now.

## 1. Idea
A callback beside the training reads what the head has **just calculated** in an ordinary training step, every N steps. No second pass through the model, no extra data, no file of the project changed. It answers "is this training healthy, and what does the head do?" after minutes, in a short fine-tune or one night.

| Tool | Costs | Answers |
|---|---|---|
| **Recorder (this plan)** | a few numbers every N steps | how the training runs: gradients, losses, matching, memory, denoising, attention |
| HR-1 | a capture per checkpoint | how the head behaves on the **same** frames |
| Training probe (exists, never run in a real training) | extra passes during the training | single objects over time |

## 2. What it records
| Group | Values | A bad sign, as a question |
|---|---|---|
| **Gradients** | size per part (points, each decoder layer, self and cross attention, box outputs), step size against weight size, share cut by clipping, steps that were skipped | a part that gets nothing; a part that moves far faster than the rest |
| **Losses** | each loss before and after its weight, per decoder layer, normal and denoising; learned weight | later layers not better than the first; a weight that runs away |
| **Reference points** | distance moved since the start, near the border, outside the range | points do not move at all: step size too small for them |
| **Matching** | share of labels won by learned, tracked and proposal queries; the same without the advantage of the memory; change of winner between layers; start distance | tracked ones win new objects too |
| **Memory** | share of used slots, age, share that wins a label again | memory full of things that are no objects |
| **Denoising** | error before and after, per layer; background recognised | denoised good, normal ones not |
| **Cross attention** | share of each sensor in the update, per layer; sampling point on the object; outside the sensor | one sensor fades during the training |
| **Self attention** | spread of the attention, share going to the memory; only every 10th recording | collapse to a few queries |
| **Scores** | of winners and of the rest, per class | everything sinks: too much background |

Values are averaged over the batch and written with their count. Batches differ, so the page shows a smoothed line with the raw values behind it, never a judgement from one step.

## 3. How it is built
- Package `adapters/capture/gtdebug_capture/recorder_train/`: `stats.py` (pure functions on tensors, each tested alone), `hooks.py` (finds the parts of the head by configurable names), `callback.py` (when, where, errors), `writer.py`.
- **Files:** one line of JSON per recording in `head_stats.jsonl`, a `meta.json` with config, switches and versions, and every 1000 steps a small `points_<step>.npz`. Readable while the training runs; a broken last line is skipped.
- **Checkpoints inside an epoch** (step 4 of HR-1) belong to the same callback: weights only, own folder, at chosen steps.
- **Never disturbs the training:** reads detached values, never uses the random generator, changes nothing. An error in a group switches off that group and is written into the file; after three, the whole recorder goes off and the training goes on.
- **Start:** command `72_record_training.sh` and its Run Control entry: config, start checkpoint, number of steps, recording every N (default 50), groups, checkpoint steps. It calls the normal `train.py` through the launcher that exists for the probe. Presets: **Smoke test** (20 steps), **Short fine-tune**, **One night from zero**.
- It never turns on logging or uploads to the cloud.

## 4. The page
*Training timeline* gets the view **Head, live**: one card per group of section 2 with one sentence, one plot over the steps, *Details*, and the question of the table when it applies. Refreshes while the training runs. A second training can be laid over it (with and without a change).

## 5. Proof before it is called done
1. Each function on made-up tensors with a known answer.
2. **The real head on the CPU of the development PC**, with made-up sensor features and labels: 200 steps, checkpoints written, every group filled.
3. Weights after the training with and without the recorder are **identical to the last bit**.
4. Faults put in on purpose are visible: points frozen, one sensor set to zero, memory off, step size far too large.
5. Time per recording measured; the target on the A6000 is under 1 % of the training at the default.
6. On the A6000: the smoke test, then a short fine-tune. Only this proves the way in through `train.py`, mixed precision and real data.

## 6. Order
1. Training of the real head on the CPU, recorder with gradients, losses, matching and points, test 3.
2. Denoising, memory, cross attention, scores.
3. Page, command, presets.
4. Smoke test on the A6000, then self attention and the overlay of two trainings.
