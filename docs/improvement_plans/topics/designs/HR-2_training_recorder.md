# HR-2: Training recorder, statistics of the detection head during a training

Status: **design reviewed, built, tested on a CPU with made-up data; the first run on the A6000 is open** ([guide](../../../../features/training_recorder.md)). Origin: the owner, 2027-01-02: "a comprehensive setup of debugging during training, or collecting training time statistics to give me insights about the transformer head". Moves *live values during the training* of [HR-1](HR-1_head_report.md) from later to now.

## 1. Idea
A callback beside the training reads what the head has **just calculated** in an ordinary training step, every N steps. No second pass through the model, no extra data, no file of the project changed. It answers "is this training healthy, and what does the head do?" after minutes, in a short fine-tune or one night.

| Tool | Costs | Answers |
|---|---|---|
| **Recorder (this plan)** | a few numbers every N steps | how the training runs: gradients, losses, matching, memory, denoising, attention |
| HR-1 | a capture per checkpoint | how the head behaves on the **same** frames |
| Training probe (exists, never run in a real training) | extra passes during the training | single objects over time |

## 2. What the review of this plan changed
- **Layers are compared on losses before any weight.** Learned weights differ per layer, so weighted losses say nothing about depth.
- **Learned weights are shown as a balance:** 1 = the weight fits the size of its loss. The raw weight alone is hard to read.
- **Health of a part = how far its weights really moved in one update,** compared with their size and without the weight decay. The size of a gradient says little under an adaptive optimiser.
- **Broken values are counted before the training replaces them by 0;** afterwards nobody sees them.
- **Two rhythms:** losses and clipping from every step, everything else from one batch every N steps. Shares are written as sum and count, so each label weighs the same and "no label" is a gap, not 0.
- **Matching is split** by newly seen and already followed objects, with and without the advantage of the memory, first frames apart.
- **Cut from version 1:** self attention, age of the memory, per class scores. Checkpoints are a part of their own, with their own errors.
- **The smoke test speaks in sentences:** what is recorded, what is not and why.

## 3. What was built
| Part | Where |
|---|---|
| Recorder and checkpoints | `adapters/capture/gtdebug_capture/train_stats/` |
| Start | `commands/72_record_training.sh`, Run Control "Record a short training" (smoke test, short fine-tune, one night) |
| Page | tab *Head in training*: signs in words, then twelve to fourteen pictures; a second training can be laid over |

## 4. Proof so far
| Check | Result |
|---|---|
| Real head, real loss, made-up drive, CPU | trains; all groups recorded |
| Weights and random state with and without recorder | identical to the last bit: full precision, bf16, an update every 2nd batch, automatic and manual updates |
| Start points frozen | named; moved 0.0 m |
| Lidar map empty | named; share under 5 % in every layer, normal training about 80 % at the end |
| Memory emptied every frame | named; no tracked query ever alive |
| Learning rate far too large | named; weights move more than 1 % per step, 92 % of the start points leave the area |
| Normal training | no sign |
| Time | 3 % on the CPU with a look every 7 steps; the A6000 is not measured |

These faults are extreme on purpose: they prove that the numbers react, not how small a fault can be and still be seen.

**Independent review of the code:** it found ten points, all fixed. The worst one would have stopped every start: the training project could not find the recorder by its name. That is now tested against the real registry and the real reader of the config. Others: memory slots without a track counted as "seen before", scores of sub classes counted, a wrong name for the dataset versions, a night over SSH was not detached, partial gradients counted with several batches per update.

**Open, only the A6000 can prove it:** the way in through the training script of the project, real data, a GPU, the time it takes there. That is the smoke test.

## 5. Later, if the first real recordings ask for it
Self attention, scores per class, several GPUs, the same frames at each checkpoint ([HR-1](HR-1_head_report.md)).
