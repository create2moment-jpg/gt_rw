# Speed: make use of the A6000

An overnight run of 340 sequences takes hours while the GPU mostly waits. This page says why, what to set, and what else would help. Nothing here was measured on the A6000 yet; every estimate says what it rests on.

## The short answer

The model is not the slow part. **The data probably does not arrive fast enough, and between the parts the GPU has nothing to do.** So more GPU memory in use is not the goal; more frames per second is.

How far away are we? One frame of the release model needs roughly 60 billion multiply-adds in its encoders and its detection head (a 25th to a 30th of the GT model, [budget, section 8.2](../../ground_truth/deep_dives/DD-05_compute_memory_budget.md)). 340 sequences of about 64 frames in 6 hours are about **one frame per second**. The GPU can do many times that. *Estimate: sequence length taken from the GT data; the other heads of the release model are not counted.*

## Where the time goes in an overnight run

```mermaid
flowchart LR
  A["Start the evaluator<br/>GPU idle"] --> B["Load and decode<br/>CPU, several processes"] --> C["Copy to the GPU<br/>one thread"] --> D["Model<br/>GPU"] --> E["Write and add the boxes<br/>GPU idle"]
  E -->|"next part"| A
  classDef gpu fill:#1f6feb,stroke:#1f6feb,color:#ffffff
  classDef cpu fill:#2da44e,stroke:#2da44e,color:#ffffff
  class D gpu
  class A,B,C,E cpu
```

| Read in the code | What it means | Where |
|---|---|---|
| Parts run strictly one after the other | start-up, writing and adding the boxes leave the GPU idle, once per part | `tools/sensor_state/overnight.py`, loop over `open_jobs` |
| Half of the CPU cores load data, at most 12 | on a machine with many cores, some stay free | `overnight.py`, `loader_workers` |
| During evaluation, a batch is copied to the GPU only when the model asks for it. Training copies ahead | the GPU waits for each copy | `xtorch_common/datasets/loomy/data_module.py:325` |
| Reduced precision (bf16) and tuned convolutions are on | nothing to gain here | `release_temporal/model.py` |

The A6000 machine has 10 cores (i9-10900X), 128 GB RAM and 48 GB GPU memory. The system shows 10 threads *(log of Tune, 2026-12-30)*, so Overnight starts 5 loader processes there. The dataset lies on a local hard disk. A spinning disk loses much time when ten processes read different places at once.

**First numbers from the A6000** *(read from one log, 2026-12-30)*: a part with batch 1 and one loader process went through the model at about 5 frames per second, 5 to 6 of its 29 minutes. The other 23 were the project's own metrics on the CPU, which nothing here reads. Versions from v5.375 on end a part as soon as its predictions are written, so most of the time of a night should be gone *(not measured yet)*. What limits the remaining part, Tune will show.

## What to do, in this order

| # | Step | State | Changes the results? |
|---|---|---|---|
| 1 | **Measure.** Run Control > *Overnight* > *What to do: Tune* tries the settings below on your machine, names the limit and saves the best number of loader processes. At most 90 minutes | ready, not yet run on the A6000 | no |
| 2 | **When the disk is the limit:** copy the test sequences to an SSD and choose that folder as the dataset folder | possible today, if there is space | no |
| 2b | **When the disk is the limit and there is no SSD:** read the files of the next part into the free memory while this part computes | built 2026-12-30 (`NIGHT_READ_AHEAD`, worklog/read_ahead.md): on by itself when Tune found that the disk is the limit; the gain is not measured yet | no |
| 3 | More loader processes; on a spinning disk this can be slower | Tune tries fewer, the most the machine has room for, and one between; *Loader processes* in the Overnight form | no; more ends of recordings are evaluated a second time |
| 4 | Copy batches to the GPU ahead of time (`loomy_data_config.transfer_to_gpu=true`) | Tune times it; *Copy to the GPU ahead* in the Overnight form | should not; compare the boxes of one part first |
| 5 | Two evaluators at once: one computes while the other starts or writes. Later: start the second one only while GPU, memory and processor have room | after step 1 shows a gain | should not; compare the boxes |
| 6 | Prepare the images once, read them in every later run | plan, when step 1 shows a full processor | no, when stored without loss |
| 7 | Decode images on the GPU | last: rebuilds the project's loader | slightly, pixel values can differ |

About 2b: the A6000 has about 120 GB of memory free and the split has 308 GB, so it fits part by part, not as a whole. Linux keeps files it has read in free memory by itself; 2b would only read them earlier, and one after the other. It
cannot make the disk itself faster: if the disk needs longer to read a part than the GPU to compute it, the GPU still waits, and only an SSD or smaller files help. Limits to build in: read one part ahead at most, leave 30 GB free, stop with the night.

A larger or automatic batch only helps when the GPU is the limit. Tune tries batch 24 once and shows its GPU memory and speed. A larger batch also cuts off the ends of more recordings.

Why 6 may bring much when the processor is the limit: the same 340 sequences are evaluated again and again, and each run decodes the same images again. The first run stays slow. It needs disk space: to be worked out before it is built.

Matching the boxes and writing the report stay on the CPU.

## Training the GT model: computing that nobody uses

Counted from the layers in the code ([budget, section 7](../../ground_truth/deep_dives/DD-05_compute_memory_budget.md)), not timed. These speed up evaluation of the GT model too.

| What | Computing per frame | Same results? | Evidence |
|---|---|---|---|
| The lidar encoder computes a level with 0.25 m cells and throws it away | 138 of 1853 billion (7 %), and about 1.5 GB per training sample | yes; old checkpoints then hold weights without a place | `lidar_encoder.py:77-86` |
| The camera necks compute levels that are not used | 25 billion (1.4 %) | yes, same remark | `BIFPN`, F-17 |
| An addition is computed as a large multiplication | 8.5 billion (0.5 %), more in training | yes, up to rounding | `reduce_conv.py:56-71`, F-48 |
| Most cells of the lidar grid are empty | unknown; the levels of 0.5 m and finer are 1070 billion | no, needs a new training | DD-05, section 7 |

**Memory on the A6000:** training with batch 6 is estimated at 60 to 80 GB, more than its 48 GB. Recomputing the lidar encoder stage by stage instead of in one piece would lower that peak without changing the results. *Estimate, the largest unknown of this page.*

Order: first look at how busy the GPU is **in training**. If it waits there too, the loader comes first and this table later.

## How to check any of these

1. The same sequences before and after, with a cold disk cache.
2. Frames per second from the `time:` line of the part, not the time of the whole run.
3. The same boxes: equal number per frame, equal places up to rounding. A faster run with other boxes is not a gain.

## The whole chain and a better design (2026-12-31)

Status: step 1 built 2026-12-31 (`NIGHT_LEAN`, `tools/sensor_state/lean_run.py`; on the development PC, CPU tensors, the project's saver went from 12.2 to 1.9 ms per 100 boxes with the same boxes); not measured on the A6000 yet. Numbers marked *est.* are calculated from Tune's table (worklog/speed_a6000.md), not measured.

**A night of 340 recordings (about 20400 frames) today:** predictions about 23 min (15 frames/s), start-ups about 24 min (14 x 1m45s), and on top the ends of recordings that the loader dropped, again with batch 1.

| Stage | Works on | Limit, est. | Basis |
|---|---|---|---|
| Disk | files, in parallel | about 60 frames/s at 140 MB/s | 35 MB/s at 15 frames/s; small scattered reads can be slower |
| Loaders | frames, in parallel | about 60 frames/s with 8 or 9 processes | about 2 threads busy at 15 frames/s |
| GPU | batches | about 55 frames/s | 27 % busy at 15 frames/s |
| **Main process** | **frame by frame** | **about 17 frames/s** | 59 ms per frame + 64 ms per batch |

The main process is alone at the bottom; the other three are level at three to four times that. So first relieve it, then the others matter, all at about the same time (then read-ahead, more loaders and a larger batch can count too).

**Box saver, measured on the development PC with tensors on the CPU:** 18 values per box one by one: 15.5 ms per 100 boxes. The same in one bulk copy: 0.05 ms, same values. With tensors on the GPU each value also waits for the GPU.

**Target design**
1. Main process only moves batches and starts the model. Boxes leave the GPU in one copy per batch; rows are built from that in bulk. The project's metrics are not updated when nobody reads them.
2. Fewer starts: parts of 100 (4 starts). Later one evaluator for the whole night that saves after every N recordings, so a crash costs little.
3. No second evaluation: the loader's dropped ends are filled up, or the longest recordings go first so that the lanes end together. Needs a check that fill frames never reach the results.
4. Then batch 24 to 32, 8 loaders, read-ahead if the disk is the limit by then: run Tune again.
5. Last, because it can change boxes: half precision, compiling.

**Estimated:** steps 1 and 2 at 40 frames/s: about 9 min predictions + 7 min starts, instead of about 47.
**Rules:** each step has a switch, is applied from our side without changing the project, and must give the same boxes as before on a rehearsal. One change, one measurement.

**See it yourself:** the page *Performance* of the workbench (built 2026-12-31) shows the stages, the functions behind them and the slowest part for every Tune, and compares two runs. It replaces the guesses below.

**What else the main process does per frame** (Fable read the code on 2026-12-31; sizes are guesses):

| What | Guess | State |
|---|---|---|
| Two `.npz` files per frame, for the project's metrics only (`NumpyBevBox3DSaver`) | 5 to 12 ms | left out with `NIGHT_LEAN` |
| Radar voxeliser: a loop per frame and radar with several waits for the GPU (`pypillars_voxelizer.py:463`, `radar_pypillars_voxelizer.py:161`) | 3 to 8 ms | open: part of the model, only after a measurement on the A6000, with a check that old and new mask are equal |
| Rest of the box saver (a dict per box) | 1 to 2 ms | open, small |

About 18 ms per frame are real work of the GPU, which no change here removes: about 55 frames/s at most.
