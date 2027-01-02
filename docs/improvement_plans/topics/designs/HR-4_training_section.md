# HR-4 The training section: as deep as the inference side

Status: **step 1 is built** (2027-01-02), tested on a CPU with made-up data, not yet on real data or a GPU. Steps 2 and 3 come after the first real run. The design was reviewed before building (four corrections are in). Guide: `features/training_recorder.md`. Owner, 2027-01-02: "We didn't spend enough time for training as we did with inference. So think deep and make the training section quite detailed."
Basis: the training recorder (HR-2). It says what the head does on average. It does not say whether the run is a valid test, what data it saw, or which recording caused a jump.

## The five questions, in this order
| # | Question | Today | After this |
|---|---|---|---|
| 1 | **Can I trust this run?** | gradients, a few signs | start check, silent zeros, dead model, early end |
| 2 | **What did it see?** | nothing | every batch: recording, place in the clip, labels, manual or automatic, waiting time |
| 3 | **Does it learn, and from whom?** | averages | split by manual and automatic labels, by place in the clip; jumps with their cause |
| 4 | **How does the head work?** | 13 pictures | unchanged, grouped below the others |
| 5 | **Is a difference real?** | two lines over each other | what the two runs differ in; later the noise band |

## Step 1: build now
A third, separate callback, the **training ledger**. Own errors, own folder `ledger/`, own switch. It never changes the training (bit-equality test as for the recorder).

**A. Start check** (once, `start.json`). Each line: fact, "fine" or "look at this", and what to do.
- Weights: how many of the weights in each part equal the checkpoint; which are new, missing or of another shape. Today that is one line in the log.
- Learning rate: how long the warm-up is and where this run ends. Example: warm-up of 5000 steps, run of 1000 steps: it never passes 28 % of the planned rate.
- Protection against broken gradients: on or off, and how many are tolerated per epoch. Broken losses are set to 0 by the training, so a quiet curve proves nothing.
- Kinds of label the sampler draws from, and the planned share. A kind without any recording ends the epoch early, and every later epoch repeats the same short data.
- Parts that are not trained, weight decay, precision, clip, seed, batch size, validation on or off.

**B. Ledger** (`steps.jsonl`, one line per batch). Per batch: step, loss, gradient, clip factor, broken values, seconds waiting for data, seconds in total.
Per frame in the batch: recording, frame, place in the clip, labels, class loss of the **objects** and of the **background** apart, box loss, labels found, distance in metres, and the sums for the **time lag**.
- *Objects and background apart:* the training divides everything by the labels of the whole batch, so a batch with few labels always looks bad. Loss of the objects per label and loss of the background per query can be compared between frames. Sums are stored, not ratios: the class loss of the frames adds up to the class loss of the batch, and that is a test. The box loss does not add up (its parts have their own counts).
- *Time lag (experimental):* a time offset moves every box by its speed **relative to us** times the offset; parked cars count too, because we drive. An offset in distance (for example from the lidar) is estimated together with it, so that it does not look like a lag. Result per kind of label: "boxes lie x s behind the labels". Two kinds that differ: one of them is off in time; which one is not known.
- *Recording* is the hash of the dataset, never the name. Manual or automatic comes from the dataset index; both or not known is shown as such.

**C. Jumps explained.** A jump is a batch far above the usual loss around it. What it goes together with, the first that fits: broken values; few labels in the batch; one recording carries it; all frames are high (the training itself, for example the learning rate). Otherwise: not clear.

**D. Page.** One tab, five sections as above with a jump bar; each starts with one sentence that answers its question, carefully: "no known fault found", never "the run is fine". Sections without data say why. New code in its own files; the 13 pictures stay as they are.

**E. Start form.** New: seed; ledger on/off.

## Step 2: after the first real run
- **The same recordings at every checkpoint:** whole manual validation recordings through the night evaluation, once per saved checkpoint. Error by frame: 1 to 10, 11 to 30, later. Training sees clips of 10 frames only.
- **Noise band:** the same training twice with another seed. A difference smaller than the band is no result. Two nights, once per setup.

## Step 3: then
- **Can it learn at all?** Train on few recordings, chosen from the ledger of an earlier run, with a constant learning rate. The same way repeats a batch that caused a jump. A pass says labels, loss and update work; a fail is ambiguous. Trap: if one kind of label has no recording in the list, the training ends early; the tool must set the share of that kind to 0.

## Not worth it now
| Idea | Why not |
|---|---|
| Conflict between the gradients of the losses | costly, ends in tuning of weights |
| Same frames looked at twice during the training | data loading is the limit on our machine; step 2 is cheaper |
| Denoising against the real error, matching between layers | small; possible later from what is recorded |

## How it could mislead
- 5 % manual labels are few frames, in other places and at other times than the automatic ones. The page shows the number of frames and says so; under 20 recordings per kind it compares nothing (labels of one recording resemble each other).
- A recording with a high loss can be hard or wrong. The page calls it "worth a look", never "bad".
- A training in the cloud has no ledger: only trainings started here.
- Rank 0 only with several GPUs: then the page says that it saw a part of the data.

## Acceptance
1. Weights identical with and without the ledger (same seed), and under 2 % extra time on a made-up training.
2. Planted faults are found and named rightly: a broken value, a batch without labels, one recording with shifted labels, labels shifted in time (arithmetic right to 0.05 s; real labels are another matter), a checkpoint with a missing part, an early end.
3. The class loss of the frames adds up to the class loss of the batch, also with empty frames and frames that are left out.
4. A broken ledger never stops a training or the recorder.
5. Old recordings without a ledger open as before.
