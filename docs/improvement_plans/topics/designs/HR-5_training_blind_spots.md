# HR-5 Training: closing the blind spots

Status: **built** (2027-01-02), tested on a CPU with made-up data, not yet on real data or a GPU. Guides: `features/training_recorder.md`, `features/check_checkpoints.md`. Owner: "Do detailed fable review to see potential features that can help to debug training stage debugging and add those missing pieces."
Method: Fable listed the ways such a training really fails and checked for each one whether our tools show it, point to the cause and lead to the next step. Built on [HR-4](HR-4_training_section.md).

## What we could not see
| Failure | Before | Feature |
|---|---|---|
| A class, distance or size is not learned | totals only | **B** |
| The training gets better, unseen recordings get worse; a fine-tune forgets; which checkpoint is best | nothing held out | **A** |
| Frames of a clip not in order, wrong time step, memory carried into another recording | nothing | **C** |
| A sensor is empty in some frames | only at the batches looked at closely | **D** |
| Two trainings compared that are no fair pair | differing settings only | **E** |

## Build now
**A. Check on unseen recordings, for every saved checkpoint.** After the training, its own command. A fixed list of validation recordings (30 by default, drawn once by hash and stored) goes through the normal capture with every saved checkpoint. Measured: share of labels found **at the same number of false boxes per frame**, all / by class / far / first frames of a clip and later ones, with a range from drawing recordings again in pairs.
- Only validation data. The test split is refused, whatever the settings say. A recording that the training has seen (its ledger) is refused too.
- The page shows the line beside the training curve and says which steps differ by more than the range. It never chooses a checkpoint.
- Reuses the capture command and the table of "Is the tracking worth it?"; nothing new is calculated twice.

**B. Loss and hits by class, distance and size.** Per cell: labels, loss of the objects, found, distance, false boxes. Table class x distance, per kind of label. Grey under 200 labels or 20 recordings. Far and small objects are always worse: compare with the same cell of another training, not with the neighbour.

**C. Time and own motion.** Per frame: time step, distance and turning since the last frame, and the time since the last frame in the same place of the batch. Counted: no or a negative time step, a step that does not fit the recording, an impossible speed, a new recording without a fresh start. Healthy: 0. A real gap in a recording is a finding, "look", not a fault.

**D. Sensor signal per frame.** Spread of the feature map of each sensor. Exactly 0: switched off by the training on purpose. Far below the usual: no signal. Shares per sensor and kind of label, and as a reason beside jumps and recordings worth a look.

**E. Same start, same data?** A fingerprint of the start weights, and the first batch in which two trainings saw other recordings or had another loss. One sentence: fair pair, or not and why. On a GPU small differences grow even with the same seed: that is said, not reported as a fault.

## Rules
- The training stays bit for bit the same; each part has its own switch and its own failure.
- Additions to the format only: older ledgers stay readable and say what they do not have.
- No names, no sensor data, nothing sent. No parameter is tuned by the tool.

## Not now
| Idea | Why |
|---|---|
| Loss by first, second, third visit of a frame | a short run hardly sees a frame twice; A answers the question better |
| Check that labels and sensors are turned together | the training has no geometric augmentation |
| Extra test pass inside the training | could change it; A does it afterwards |
| Loading time per recording | read-ahead smears it |
| Learning rate search, automatic choice of a checkpoint | tuning by the tool |
| Statistics of raw images and points | close to storing sensor data; D is enough |
| Noise band (same training, another seed), overfit a few recordings | after the first real run; E comes first |

## Independent review (2027-01-02) and what changed

- Only the validation part can be checked; every other choice was removed, because one of them opened test data. A test part that is there but cannot be listed stops the check, and every test version is compared.
- The fixed list holds only recordings that the capture will keep (it applies the recording filter of the config itself).
- Settings of a training that choose data are no longer passed on to the capture.
- The random seed fixes the start weights **and** the order of the data. Trainings recorded with v5.500 or older have no seed of the data order: a pair of them is judged by the frames both saw.
- Each camera is judged on its own, and a signal is compared with nearby batches.

Not proven here: the filter of the real config (run a rehearsal on the target first), a real capture, a GPU, real data.
