# FP-10: give today's GT model the true lidar point time

Status: **P1, P2 can be built now (switch off by default); P3 (training) only after [DC-1](../../../dataset_checks/DC-1_lidar_point_time.md) ran with both kinds of labels and says TIME ERROR CONFIRMED for both.** Design: [../DESIGN.md](../DESIGN.md) 3.2, variant T-a. Replaces the waiting plan [G-8](../../configs/gt_lidar_camera/G-8_lidar_time_of_moving_objects.md).

## Why this is cheap [read in code]
- The default GT lidar encoder (`UnetLidarEncoderParams`, `PointPillarsVoxelizer`) **already takes 5 values per point: x, y, z, intensity, delta_t** (`PointPillarsVoxelizerParams`). No new layer, no new shape, no export change.
- The Loomy loader fills `delta_t` with a missing value (`AllianceLidarPointCloudLoader.load_pointcloud_measurement`, comment "Add NaN's as delta_t values"). Intensity is stored as a whole number, so the missing value becomes a constant (0 for unsigned and 16 bit whole numbers; a huge negative number for 32 and 64 bit ones; P2 checks the type). If intensity were a decimal number, the voxelizer would delete **every** lidar point: P2 checks that first.
- So the input exists and has never carried information.

## What is expected (hypothesis, written before the test)
Centre error **along the driving direction** falls for objects above 10 m/s, and velocity error falls. Slow and parked objects do not change. If only slow objects or size improve, the lever missed its aim. F1 at 1 m can stay equal if the test labels carry their own time offset.

## P1: table of scan times (no training code touched)
```text
ROLE AND GOAL: Write a tool that stores, for every lidar scan of the training data, when the scan started and how long one turn took.
A later change in the data loader reads this table.

READ FIRST: docs/dataset_checks/DC-1_lidar_point_time.md; tools/dataset_checks/lidar_clock.py (scan_clock, start_times, measure);
tools/dataset_checks/run.py (how recordings are processed, stopped and continued);
modules/sensor_state_loomy/src/sensor_state_loomy/reader.py (points, _load, datum_path).

FACTS: scan_clock returns (place of the sensor origin at scan start in m, turn duration in s). start_times turns the places of one recording
into start times relative to their mean, plus the mean relative to the frame time (None when our speed hardly changes).
Time of point number i of a scan with N points, relative to the frame time: start_s + i / N * turn_s. The file keeps the firing order.
N counts ALL points of the file, also "no return" points.

TASK: tools/dataset_checks/_scan_times.py (a script, not a check: the name starts with "_")
1. Arguments: --data, --out (a .parquet file outside the dataset), --split (one or more of train, val, test), --workers. Reading the test split
   is allowed here only because the table holds input times, no labels: do not read any label in this script.
2. One row per scan: scan_key (hex text of hashlib.blake2b(file_bytes, digest_size=16); file_bytes = the .pcd file as stored),
   start_s (float32), turn_s (float32). Only scans whose start is known absolutely. No recording names, no paths.
3. Print per split: scans, scans with a time, share in percent, and the reasons for the rest. The same share per band of our own speed (0-3, 3-10,
   10-20, 20-30, above 30 m/s): scan_clock needs movement and start_times needs a CHANGE of speed, so steady motorway driving can be missing, and
   that is where the fast objects are.
   Frames come from the label timestamps (reader._load); the timestamps may be used, the annotation files are never opened.
4. Stop and continue: one part file per 500 recordings, merged at the end.

TESTS TO WRITE FIRST (tests/dataset_checks/test_scan_times.py, made-up scans as in test_lidar_clock.py):
(a) starts 7, 40, -27 ms and a turn of 100 ms -> start_s within 2 ms, turn_s within 1 ms; (b) constant own speed -> no row, reason counted;
(c) no "no return" points -> no row, reason counted; (d) the same file twice -> one row; (e) stop after the first part, start again -> same table.

ACCEPTANCE: tests pass; the shares per split are reported.
DO NOT: guess a time for scans without one; write into the dataset; open labels; store names or paths.
STOP AND ASK WHEN: fewer than 80 % of the training scans or of the test scans get a time, or fewer than 80 % in any speed band above 3 m/s (then Claude adds a second method first: a model
that knows the time for half of its data learns which half, not the motion); a test fails twice.
```

## P2: the loader fills the point time (change set, off by default)
```text
ROLE AND GOAL: The lidar loader puts a constant into the point time channel. Add a switch, off by default, that fills it with the true time from the
table of P1.

READ FIRST
- GT_Research_Workspace: AGENTS.md, PROJECT_RULES.md (section 4), integration_package/changesets/_template/*, this page.
- Reference (read-only):
  xtorch_common/src/xtorch_common/datasets/alliance/loader/lidar.py (AllianceLidarPointCloudLoaderConfig, AllianceLidarPointCloudLoader)
  xtorch_common/src/xtorch_common/datasets/loomy/config/input.py (lidar_loader_cfg)
  xtorch/src/xtorch/nn/encoders/voxelizers/pointpillars_voxelizer.py (forward, normalize_point_features_channels)
  xtorch_common/tests/xtorch_common_tests/datasets/alliance/loader/test_lidar.py (test_lidar_loader_loomy_uses_first_available_stream_bytes)

CHECK FIRST AND REPORT (before writing code)
C1 dtype of "intensity" in 20 real .pcd files. If any is a decimal type: STOP, that is a separate, much bigger finding (all lidar points are dropped).
C2 on this machine, with T = the type found in C1: numpy.full_like(numpy.zeros((3, 1), T), numpy.nan, dtype=T). Expected 0. Anything else: STOP and
   report (32 and 64 bit signed numbers give a huge negative value; then the time channel was never the constant 0).
C3 the composed config of the last real GT training: lidar encoder class and voxelizer type. This change is for UnetLidarEncoderParams with
   PointPillarsVoxelizer. The deep encoder normalises the time with -1..1 s instead of -0.1..0.1 s: report it, change nothing.

TASK (change set integration_package/changesets/lidar_point_time/, copies only, with the decision record the template asks for)
1. AllianceLidarPointCloudLoaderConfig and the loader: new last keyword  scan_time_table: str | None = None  (path to the parquet file).
2. The table is read once per process at first use into a dict scan_key -> (start_s, turn_s).
3. In load_pointcloud_measurement, Loomy branch, BEFORE the distance mask:
     n = point_cloud.shape[0]
     delta_t = numpy.zeros((n, 1), numpy.float32)
     row = table.get(blake2b(pointcloud_bytes, digest_size=16).hexdigest())
     if row is not None: delta_t[:, 0] = row.start_s + numpy.arange(n) / n * row.turn_s
     features = numpy.concatenate([intensity.astype(numpy.float32), delta_t], axis=1)
   With scan_time_table None the old lines run unchanged.
4. Count scans with and without a time; log both once per epoch and worker.
5. A way to set the path from the run config without editing input.py twice: find how other loader fields are overridden; propose, do not invent.

TESTS TO WRITE FIRST (new file next to test_lidar.py)
T1 switch None: output arrays equal the unpatched loader bit for bit (NaN equal NaN).
T2 made-up scan of 4 points, row (0.010, 0.100): delta_t = 0.010, 0.035, 0.060, 0.085.
T3 the second point lies beyond the distance limit: remaining times are 0.010, 0.060, 0.085 (time is given before points are removed).
T4 scan not in the table: all 0.0, no NaN, counted as "without time".
T5 through PointPillarsVoxelizer: the same number of filled cells with the switch on and off; the output differs.

ACCEPTANCE: T1 to T5 pass; existing tests of the loader and the lidar encoder pass unedited; one real batch with the switch on: share of scans
with a time, min and max of delta_t (expected about -0.05 to 0.16 s).
DO NOT: change the voxelizer, its normalisation or any default; train; put the table or its path into the repository.
STOP AND ASK WHEN: C1 or C2 fails; T1 fails; the bytes in the loader are not the bytes of the stored file (keys do not match).
```

## P3: training and comparison
Waits for: DC-1 with labels "both", P1 coverage of at least 80 %, P2 reviewed by Claude, and the split of the [training rules](../../GT_ROUTE.md#training-rules).

| DC-1, manual | DC-1, automatic | Then |
|---|---|---|
| TIME ERROR | TIME ERROR | go, as written below |
| TIME ERROR | LABELS FOLLOW THE POINTS | **stop.** 95 % of the targets would teach the model to ignore the time. The automatic labels are shifted to the frame time first; Claude writes that prompt. The manual-only fine-tune is no way out as long as manual labels carry no speed (concern D17) |
| anything else | | stop, report both verdicts |

```text
ROLE AND GOAL: Prepare and, after the owner starts it, evaluate one clean comparison: point time off against on.

FACTS: Until now the time channel was a constant 0, also after normalisation, so its weights hardly learned anything. A short fine-tune from today's
checkpoint can therefore already show a direction.

TASK
1. Read "Training rules" in docs/improvement_plans/GT_ROUTE.md. They apply to every step.
2. Arm A0: today's GT config, fine-tune from today's checkpoint. Arm A1: the same, only scan_time_table set. Same data version, sequences, seed, steps,
   learning rate. Write both start commands and the diff of the two composed configs. The diff must be exactly one line.
3. Smoke test: 200 steps of A1; losses finite, share of scans with a time as in P1. Then hand over to the owner for the start.
4. After training: run both on the same unseen manual sequences (not TEST), also today's checkpoint without fine-tune.
5. Table per speed band (0-1, 4-10, 10-20, 20-30, above 30 m/s) and per distance band: pairs, centre error along and across the driving direction
   (median, 90 %), velocity error, recall and precision at 1 m. 95 % interval of A1 minus A0 by drawing whole recordings.
   The true speed comes from the track (label positions of the frame before and after, in the world), as in lidar_clock.py, NOT from the velocity field:
   manual labels may have none. An object without both neighbours goes into the band "speed unknown".
6. If A1 is better beyond the interval: repeat both arms with a second seed before anyone calls it a gain.

ACCEPTANCE: one-line config diff; the table; the sentence "gain", "no effect" or "worse" follows from the interval, not from the mean.
DO NOT: tune anything between the arms; read TEST; stop one arm earlier; start the training yourself.
STOP AND ASK WHEN: the parked band (0-1 m/s) changes beyond its interval (then something other than time changed); a loss is not finite.
```
**Same rule for label production:** a model trained with point time needs the table for every recording it labels. Run P1 on those recordings first. P1 finds frames by their label timestamps, so recordings without labels need another source of frame times (the target stream of the export); name it before the model is used for labelling.
