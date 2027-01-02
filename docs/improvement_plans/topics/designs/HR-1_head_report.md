# HR-1: Head report, how the detection head works and learns

Status: **plan, reviewed (15 findings, all accepted)**. Nothing built. Origin: the owner, 2027-01-02: study the real head, how reference points start and spread, denoising, loss weights, tracked against new queries, quality of the cross attention.
Words: a **query** is one place in the head that can become a box. **Learned** queries start at trained reference points, **tracked** ones come from the memory of the frame before. A **point** is the reference point of a query. The **winner** is the query the training gives a label to.

## 1. What the owner can decide with it
| Reading | Next step it suggests |
|---|---|
| Labels far from every learned point are missed more often | start the points differently, or more of them there |
| Learned queries find little in a first frame (empty memory), **and** tracked ones win new objects even without their advantage in the matching | test a smaller advantage for the memory |
| Tracked and learned queries both give a box for one object | suppression between them, not more training |
| Size and heading of denoised boxes are good, of normal ones not | finding the object is the problem, not the box |
| Learned queries start much farther away than the noise that is trained | a **question** only: other noise, tested as a pair (run B) |
| The sampling point is on the object, but one sensor adds little there | check time and pose of that sensor first |

A reading is a question with its next step, never a verdict of the tool.

**Most likely wrong conclusion: "the memory is too strong".** Tracked queries have an advantage in the matching by design, so they win often in a healthy head too. The page therefore never shows their share alone, but always with the two checks of row 2.

## 2. Which trainings (fixed by the owner: no run to the converged state)
| Run | Shows | Not |
|---|---|---|
| **A** a finished checkpoint, no training | the trained head | how it got there |
| **A+** the files of all epochs of a finished training, if they were kept: a handful | the rough development, without training | the start; what happens inside an epoch |
| **B** short fine-tune from A, always as a pair: with and without the change | the first effect of the change, as the difference of the pair | the final gain; "what still moves" from one run alone, because the optimizer starts fresh |
| **C** from zero, one night | start and early phase | final quality |

## 3. What exists and is used again
| Need | Exists |
|---|---|
| look into the head on chosen frames | the capture (`commands/25_eval_capture.sh`) with matching, denoising replay and contribution per sensor |
| several steps of one training on one slider | tab [Training timeline](../../../../features/training_timeline.md) |
| points, funnel, denoising, contribution in **one** run | [Ref points](../../../../features/refpoints.md), [Sparse Internals](../../../../features/sparse_internals.md) |
| losses and their weights over the training | [Training & Loss](../../../../features/training_and_loss.md) |
| live measuring during a training | the training probe; **never run in a real training** |

**Missing:** reading a checkpoint without a model, the measures of section 5, a fixed set of frames for several checkpoints, and files inside an epoch.

## 4. Steps, each useful alone
**Step 1: read a checkpoint. No GPU, no model code.**
- Backend package `backend/gtdebug_backend/head_report/`, reader `ckpt.py`: opens the archive and reads only the wanted entries. Own unpickler: it knows the few functions that rebuild a tensor; every other class becomes a stand-in that only records its plain data. The stand-in can be a key and take state and items, because a file may hold a whole configuration. **No code of the file ever runs**; neither torch nor the model project is needed.
- Takes step, epoch, learned points, range and learned loss weights, for **each head** in the file. Found by configurable name endings; what is missing is named, never guessed. All names can be listed for that case.
- Only the current archive layout; the old one gives a clear sentence.
- Shows: map of the points, share of labels per distance against share of points, points outside the range, effective weight per loss with a link to *Training & Loss*.

**Step 2: measures of one capture. GPU once, no training.**
- `measures.py` works on **one ordinary capture** and needs no training series.
- Command `71_head_report.sh` with its Run Control entry and a button on the page: checkpoint, config, size of the set. It starts the existing capture with exactly the flags it needs (scores, matching, denoising, contribution), without the costly attribution.

| Set | Sequences | For | Name on the page |
|---|---|---|---|
| first frames | first frame of 200 | points, learned queries without memory | trend |
| runs of frames | first 12 frames of 40 | tracked and new queries, denoising, attention | trend |
| large, one checkpoint, overnight | 350 or more | the same, for decisions | result |

- The numbers are settings. Sequences come from the **validation** split by a fixed rule (spread over the list), written once to `frames.json` (names and frame count) and used for every file that is compared. **Never the test split:** the readings lead to changes of the model.
- The first frames of a run count as warm-up for the measures of the memory; how many follows from the depth of the memory in the config.
- The time is measured on the first sequences and shown with an estimate of the rest.

**Then the owner runs it on one real checkpoint and looks. Steps 3 and 4 only if the readings help.**

**Step 3: the same over several checkpoints.** A list of files for the command. It writes the block `training = {training_run_id, step, epoch}` into each finished manifest, which *Training timeline* already looks for; the capture itself stays unchanged. A finished file is skipped on a restart, a failed one is named, the others go on.

**Step 4: files inside an epoch, for runs B and C.** A small callback in our change set, **off by default**, no file of the project is changed.
- Saves **weights only** at chosen steps (default 0, 100, 300, 1000, 3000 and the end) into **its own folder**, never into the checkpoint folder of the project. The form shows the sum of the sizes; below a limit of free disk it refuses.
- One process only: with more it refuses at the start and says so, because a failed save could stop the others.
- The training probe must ignore these files (today each save would trigger it).
- A failed save is logged and the training goes on; written under a temporary name first.
- First test on the A6000: is the callback registered at all. This way in has never run there.

## 5. Measures (step 2)
Labels: those the matching of the training used; labels that cannot be assigned to one of the frame are counted and shown. **Detected** = a box of the right class within 2 m, over the score limit of the run. A winner can be far away or weak, so every measure of winners is split into *won and detected* and *won only*. The winner is fixed at the **last** layer and the same query is followed back through the layers.

| Group | Measure | Definition |
|---|---|---|
| **Points** | spread | share of learned points per distance and sector, against even spread and against the labels |
| | reach | distance from a label to the **nearest learned point**, against detected yes or no |
| | silent, no chance | first frames only: learned points that never had a label within 5 m |
| | silent, with chance | first frames only: had one, and never gave a box over 0.05 |
| | moved | metres between the same point in two files of the **same** training (step 3) |
| **Who finds** | without memory | first frames: share of labels detected by learned queries |
| | winner | share of labels won by each kind of query, **new and known to the model apart**, as trained **and** without the advantage of the memory |
| | both | share of labels with a learned **and** a tracked box of the right class within 2 m over the limit |
| | start distance | from the point of the winner to the label, per kind. For tracked ones this is the error of carrying a place to the next frame |
| | score | of detected labels, per kind |
| **Denoising** | repaired | error before and after, by noise, per layer; same seed; without the ones meant as background |
| | gap | error of size and heading, denoised against normal winner of the same label. Not the centre: the denoised one starts beside the label |
| | trained noise | first frames, learned winners: share whose start lies inside the trained noise, relative to the box. A low share is normal |
| **Cross attention** | on the object | share of winners whose sampling point is inside the label box, widened by 0.5 m, per layer |
| | contribution | share of each sensor in the update, per layer, class, distance; point on the object against beside it |
| | outside | share of sampling points a sensor does not cover |
| **Loss** | weight | effective weight per loss in the file. Its course and its share of the loss stay in *Training & Loss* |

*New to the model:* no tracked query within 2 m of the label before the first layer. Whether the **label** is new says little: the model may have followed the object before.
*Contribution* is what a sensor adds to the query, not its use for the result; removing a sensor is the test for that (*What-if*).

**Certainty.** The unit is the sequence. Range by drawing sequences again (1000 draws); under 20 sequences or 50 labels the value is grey, without range. Two files: difference on the same labels, in pairs. This describes the head, not the quality of the model: that stays with the overnight evaluation.

## 6. The page
No new tab: *Training timeline* gets two views, **Results** (as today) and **Head**.
1. Top: checkpoint or training; with several files the slider, and a second training to compare (the pair of run B).
2. Cards in the order of section 5. Each has one sentence with its main number, one plot and *Details*. One file: value by distance. Several files: value over the steps.
3. Map of the learned points, with the labels as rings. Lines from the start to now only when a file of step 0 exists (runs B and C).
4. Under each card its line of section 1 as a question, with the number.
5. Click on a value: the frames behind it, opened in *Sparse Internals* or the player.

Empty states: only step 1 there (points, loss weights, button for step 2); points not found in the file (shows the names); no learned loss weights in this training.

## 7. Contracts
- `head_facts.json` (schema 1, under 200 KB): `{schema_version, file: {name, bytes, modified}, step, epoch, heads: [{prefix, points_norm: [[x, y, z]] | null, range_min_m: [3] | null, range_max_m: [3] | null, points_outside_range: int | null}], loss_weights: [{name, learned_weight}] | null, missing: [{what, reason}]}`. Points are kept as stored, 0 to 1 over the range; metres are derived. The path stays on the machine.
- `head_measures.json` per capture and version of the calculation: `{schema_version, step, set: "trend" | "result", frames, sequences, labels_unmapped, groups: {points, who, denoising, cross_attention}}`; each measure `{value, n, sequences, low, high, by: [...]}`, or null with a reason when a tensor is missing.
- Routes `GET /api/x/head_report/...`: files, one file, measures, compare. Switch `head_report.enabled`; failing or removed it breaks nothing else.

## 8. Tests before it is called done
1. Reader: files made by hand, **one with a large configuration object inside**; a file with a class that would run code: nothing runs; cut off, empty, old layout, foreign names, two heads: a clear sentence or the right result.
2. Measures on a made-up head with known faults: points that stay at their start, a memory that wins only through its advantage, sampling 2 m beside the object, a sensor that adds nothing. Each must be found, a healthy head must stay quiet.
3. Same capture twice: the same numbers. Order of files and a restart change nothing.
4. On the A6000: steps 1 and 2 on one real checkpoint. **Until then the status is "made-up data only".**
5. Step 4: registration first, then a training with and without the callback gives the same weights.

## 9. Later, and not wanted
- **Later:** share of each loss in the gradient; live values during the training (the probe must be proven first); self-attention over the steps; other kinds of noise as an experiment.
- **Rejected:** saving the full state to go on exactly (the normal start of a training loads weights only, and place in the data and memory would be lost anyway); comparing where each **sensor** samples (they share one point); measures at every step (slows the training); an overall score of the head (hides the reason); advice without the number.

## 10. Open questions for the owner
1. Are the files of every epoch of a large training still stored? Then A+ costs no training.
2. Which head first: the full GT model or the lightweight one?
