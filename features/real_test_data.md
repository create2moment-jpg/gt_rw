# Real test data in the workbench (loomy_direct) 🟡 (real camera / lidar / radar / 3D labels; no model)

## What it answers
- Does the workbench work on **real** Loomy data (5 cameras, reference lidar, accumulated radar, 3D labels, odometry)
  and not only on synthetic bundles?
- What exactly does the DYO ground-truth test data contain, and how does the GT config see it (streams, frames,
  calibration, label classes, coordinate frames, units)?
- Frame-switching stability and latency with ~380k lidar points per frame.

## GT / lidar only
`loomy_direct` implements the **lidar GT config's** stream selection only (4 TV cameras + FC1, reference lidar, radar,
`label_dyo_ground_truth`). The default model setup is 1v5r (1 camera + 5 radars, no lidar; decision 0006), which this
reader cannot represent, so `--config-name` accepts only the GT config and refuses any other one (a 1v5r config would
silently yield GT data under another name). For 1v5r use the config-driven paths: `commands/51_sensors_local_config.sh`,
`52_sensors_remote_config.sh`, `16_mirror_split.sh` or the raw-recording source (`17_data_source.sh`). `loomy_direct`
stays the offline lidar smoke test on the reference's local test data.

## What it is (and is not)
`adapters/loomy_direct` reads the Loomy test data shipped in the reference project **directly** with a small stdlib
reader (Delta log replay, parquet, snappy, LZF, PCD) and writes a normal no-model bundle (schema 1.2 sensor points +
the 1.4 ego fields, like `run_capture --no-model`). `manifest.source.kind = "loomy_direct"`. It **bypasses the Loomy
runtime**: decision 0001 prefers Loomy; this is a read-only test-data path for a workstation without pyarrow / numpy /
torch, not the production path. Everything below is an interpretation of the reference code, cited file:line
(R = the read-only reference checkout).

## How to use
```powershell
# export (reads the reference in place; writes only artifacts/runs/<run>, git-ignored)
py -3.13 -I -B adapters\loomy_direct\run_export.py --split tiny_test            # -> artifacts/runs/real_dyo_gt_tiny_test
py -3.13 -I -B adapters\loomy_direct\run_export.py --split test                 # manual labels only (GT config TEST)
py -3.13 -I -B adapters\loomy_direct\run_export.py --split tiny_test --no-gt    # no-GT state
#   options: --all-boxes (keep boxes outside the GT BEV), --all-recordings, --max-frames N, --max-lidar-points N,
#            --data-root <dyo_ground_truth_loomy>, --overwrite
# numeric sanity checks of a bundle (boxes hold lidar points, radar Doppler, camera projection)
py -3.13 -I -B adapters\loomy_direct\run_checks.py artifacts\runs\real_dyo_gt_tiny_test
# tests (unit fixtures + integration over the reference, skipped when it is absent)
py -3.13 -I -B tests\loomy_direct\run_tests.py
# frame-switch probe (needs your own backend, never 8765)
.venv/bin/python -I -B tests/loomy_direct/perf_frame_switch.py --port 8801 --run real_dyo_gt_tiny_test  # Linux
.venv\Scripts\python.exe -I -B tests\loomy_direct\perf_frame_switch.py --port 8801 --run real_dyo_gt_tiny_test [--mode legacy]
```
Browser side: paste `tests/loomy_direct/browser_frame_switch.js` into the workbench page console and run
`await frameSwitchProbe({run: 'real_dyo_gt_tiny_test', seq: 'r0_Q807_20251007_121234'})`.

Good views: `#/player?run=real_dyo_gt_tiny_test&seq=r0_Q807_20251007_121234&frame=0` (Sensor Player, BEV + 3D +
5 cameras), `&seq=r1_FA602_20251127_082409&frame=0` (gen7 radar, auto labels with velocity, ignore regions),
`#/detections?...` (GT-only BEV + cameras), `#/overview?run=real_dyo_gt_tiny_test`.

## The data (observed)
- One physical dataset: every split folder (`test`, `tiny_test`, `val`, `calibration`, `quantization_check`, `visu`)
  is a git symlink to `train`, and every `dataset/dyo_ground_truth_<split>_v1` links to `..._train_v1`. The splits
  differ only by the GT config's recording filter (below).
- Tables (Delta, partitioned by `partition_id` = recording shard): recording V4 (2 rows), image streams (10 per
  recording), lidar / radar / label / odometry streams (1 each per recording), samples: 200 image, 20 lidar,
  20 radar, 20 DYO label, 20 odometry. `recording_AdaRecordingV3` and `sample_AdaDYOSampleV1` have no `_delta_log`
  (legacy; ignored). Delta logs have JSON commits 0 and 1 (+ a checkpoint at 1, not needed).
- 2 recordings × 10 frames, 0.467 s apart (`target_frame_interval` 14 of the 30 Hz FC1 camera):
  - r0 `Q807`, 2025-10-07, **manual** labels (ObjectDB variant, format 1.2.0, no velocity), radar `radar_combined_gen5`
    (13 fields, device roles 10, 11, 183-186), ego 7.5 → 12 m/s straight.
  - r1 `FA602`, 2025-11-27, **auto** labels (velocity / acceleration / yaw rate / score, ignore regions),
    radar `radar_combined_gen7` (15 fields, roles 180-182, ...), ego ~12.2 m/s.
- Lidar `lidar_motion_compensated_ref_center` (Velodyne, ego-motion compensated, undistorted): 352k-381k points,
  PCD `x y z intensity timestamp` (F4 F4 F4 U4 U8), binary_compressed (LZF). The per-point `timestamp` is one value per
  scan (+12.486 ms after the frame) — the cloud is compensated to that instant.
- Radar: 19k-31k (gen5) / 100k-119k (gen7, the loader keeps the first 100 000) accumulated points over ~0.6 s,
  ego-compensated positions in the current vehicle frame.
- Labels: 237 boxes in 20 files (PassengerCar 176 incl. 10 Van, LargeVehicle 41 Truck, Pedestrian 20); ignore
  regions 0-4 per frame (r1). With the GT BEV filter: 185 boxes + 11 ignore boxes kept, 52 outside the BEV dropped.
- Images: JPEG RGB q80, already rectified; TV 1536×1536 (deformed cylinder), FC1 l1 wide 2304×1280 (cylinder).

## Interpretation decisions (with references)
| Topic | Decision | Reference (R = reference checkout) |
|---|---|---|
| recording → stream | `streams_info[name]` = (stream_type, schema_hash, processor_hash) → row of `stream_<type>_<hash>` with that processor_hash | R/loomy/src/loomy/meta_data_indices/parquet_meta_data_index.py:312-331 |
| stream → samples | table `sample_<sample_type>_<sample_schema_hash>`, `processor_hash == stream.processor_hash`, sorted by timestamp | R/loomy/src/loomy/core/catalogs/query_types.py:35-44 |
| datum → file | `<split>/data_lake/<digest>.<ext>` (jpeg/png/pcd/json from `data_type`) | R/loomy/src/loomy/data_lakes/filesystem_data_lake.py:60,90 |
| stream selection (5v5r1l) | TV front/left/right/rear `image_tv_*_l0_label_v01_a`, FC1 `image_fc1_l1_wide_v03_a`, `lidar_motion_compensated_ref_center`, radar gen7 if present else gen5, `gt_odometry`, `label_dyo_ground_truth` | R/xtorch_common/src/xtorch_common/datasets/loomy/config/input.py:67-118,474-484; datasets/loomy/definitions.py:99-109; multimodal_dataset.py:660-688; GT definitions.py:46-53,128 |
| frames | target stream = first of FC1 l2 cnn wide / FC1 l1 wide / TV front that is requested → FC1 l1 wide; others: nearest sample within ±50 ms, ties → previous; all required streams present | multimodal_dataset.py:1322-1331; datasets/loomy/config/data_module.py:82; R/loomy/src/loomy/core/basic_elements/synchronization.py:215-226; multimodal_dataset.py:1107-1140 |
| split filter | test: manual only; train/val/calibration/visu/quantization_check: manual + auto; tiny_test (Usage.TINY_VAL) is not listed → manual + auto (our choice) | GT data_filters.py:26-33,323-354; datasets/loomy/definitions.py:95 |
| frame timestamp | target (FC1) sample time; odometry and radar samples are exactly at it; lidar and labels +12.5 ms, TV images −0.7 ms (recorded per frame in `loomy.stream_dt_ms`) | sample tables |
| quaternions | scalar-last (x, y, z, w), active rotation (scipy `from_quat`) | R/loomy_usecases/src/loomy_usecases/ada/schema/types/pose.py:15; ada/processors/lidar_processor.py:56-60 |
| vehicle frame | ISO (x fwd, y left, z up), origin rear axle on the ground; lidar / radar syscal identity → points already in the vehicle frame | lidar_processor.py:53-61; R/xtorch/src/xtorch/data/definitions/bev.py:1051-1074 |
| camera extrinsics | xcalib_rectified_* or rectified_* or syscal_*, iso_vehicle_T_iso_sensor; workbench R = R_iso · ISO_T_CV (CV axes x right, y down, z fwd) | ada/schema/streams/image.py:284-302; multimodal_dataset.py:1455-1480; common/multiview.py:204-220 |
| camera intrinsics | `rectified_intrinsics` JSON: fu, fv, u0, v0, size; deformed cylinder cut angle = radians(cut_angle_lower) = 20° | image.py:261-276; multimodal_dataset.py:1455-1459; R/xtorch/src/xtorch/camera_models/deformed_cylinder.py:87-279 |
| boxes | centre = translation of `iso_vehicle_T_iso_box` (box middle), size = abs(dimensions) [l,w,h] ≥ 0.05, yaw = atan2(R10, R00); dropped when the centre is outside x[-96,192] y[-48,48]; ≤ 250 | R/xtorch_common/src/xtorch_common/datasets/common/bev_box3d_loader.py:461-477,743-777,49 |
| classes | PassengerCar, LargeVehicle, RidableVehicle, Pedestrian (+ Animal last, order unverified: external label_set package); `label` (parent), not `source_label` | R/xtorch_usecases/.../multimodal/common/data/dyo_label_utils.py:16-32; combined/definitions.py:16,23-27 |
| ignore | `ignore_regions` → `ignore: true` (reference class −1; the workbench needs a class index → `cls 0`, `ignore_class −1`); boxes with a non-class label (e.g. `Label`) dropped | bev_box3d_loader.py:478-497 |
| motion GT | velocity only when velocity, acceleration and yaw rate exist (auto labels) | bev_box3d_loader.py:431-443 |
| track ids | `per_sequence_track_id` (int64, beyond JS precision) → small per-sequence ids; original kept as string `source_track_id` | bev_box3d_loader.py:551-569 (DD-01) |
| odometry | pose = vehicle → inertial [R(q) | t]; velocity m/s at the rear axle (vehicle axes); angular rates (roll, pitch, yaw); world = first frame of the sequence (as adapters/capture egomotion) | R/xtorch_common/src/xtorch_common/datasets/alliance/loader/odometry.py:181-227; relative_odometry_processor.py |
| lidar fields | x, y, z, intensity (uint32, 0..255), `delta_t` exported as the GT loader builds it: NaN (`np.full_like(nan)` on the uint32 intensity — with numpy's cast the runtime value is probably 0, F-58), plus `point_time_offset` from the PCD timestamp; loader cut \|x\|,\|y\| < 304 m, first 460 800 points | R/xtorch_common/src/xtorch_common/datasets/alliance/loader/lidar.py:229-252 |
| radar fields | every PCD field as stored (gen5 13, gen7 15; union in the bundle, missing → NaN); first 100 000 points | alliance/loader/radar.py:136-171; alliance/definitions.py:62-68 |
| radar devices | device_role → mount **inferred** (nominal slot from the circular-mean azimuth of the role's points; the real mapping lives in the external `data_formats`) | — |

Cross-checks (`run_checks.py`, tiny_test, first 3 frames per sequence; `tests/loomy_direct/test_dataset.py`):
- 59 of 61 GT boxes contain lidar points (median 1042 points at 0-30 m, 288 at 30-60 m, 10 beyond 60 m).
- Radar: |v_r_og| median **0.12 m/s** for points outside all boxes (static world after ego compensation),
  **12.1 m/s** inside boxes of moving (auto-labelled) objects. The compensation identity
  v_r_og − v_r = (v_ego + ω × r_mount) · u holds with a median residual of **0.065 m/s** using the inferred mounts —
  confirms the sign convention, the vehicle frame and the inferred device positions.
- Every GT box centre projects into at least one camera; visually (Sensor Player, FC1 and TV front enlarged) the
  projected GT boxes sit on the vehicles and the lidar points on trees / poles / cars.
- Ego pose advance per frame matches speed × 0.467 s (3.7 m at 7.5-8 m/s, 5.7 m at 12.2 m/s).
- Rerun cross-check: the reference Loomy browser (`R/xtorch_usecases/src/xtorch_usecases/multimodal/scripts/
  loomy_browser/actors.py:301-350,524-590`) does not interpret the tables itself — it visualises the batches of the
  GT config's data module through the xtorch publishers (timestamp from `InputDataId.FRAME_META`), so it inherits the
  same stream selection / calibration as above.

## Differences from the GT config's view (documented, not bugs)
- No voxelisation / BEV masking: the encoder later drops lidar outside x[-96,192] y[-48,48] z[-5,5]
  (pointpillars_voxelizer.py:208-226) and radar points with NaN / |v_og| > 50 / old scans (radar_pypillars_voxelizer.py:163-226).
- Labels are at the lidar time (+12.5 ms), the ego pose at the frame (target) time; ≤ 15 cm at 12 m/s.
- No 10-frame sequence windowing (the recordings have exactly 10 frames each).
- The view-occlusion PNG masks are not exported.

## Dashboard on real data (backend on :8801, 2026-11-29)
| Tab | State |
|---|---|
| Sensor Player | works: BEV, 3D, 5 cameras with projected lidar / radar and GT boxes (checked enlarged: FC1 boxes on the cars, TV front horizon / car aligned), point inspector, box statistics + hints, radar histogram / scatter with the static-Doppler curve, NaN lidar `delta_t` reported as "nan 377910 of 377910" (F-58 as exported) |
| Detections / Overview | work GT-only (TP 0, FN 185, 11 ignored; recall 0 % is the expected no-model value); ignore rows show class PassengerCar (cls 0 placeholder) with status IGNORED |
| Query & Cohorts | materialises GT-only (`evidence materialize --runs real_dyo_gt_tiny_test --dataset-version real_dyo_tiny_v1`, 10 s): 196 objects, 28 tracks, 185 evaluation records; SQL works |
| Insights | 670 studies: 111 ok, 559 skipped with reasons, 0 errors (34 s) |
| FP Backtrace / What-if / Flight Recorder | clean degraded / absent states ("no detections", "needs capture level standard", "no recorder data") |

Fixed (each with a test in `tests/backend/test_real_data_fixes.py` / `tests/frontend/test_geometry.js`):
1. Deformed-cylinder TV cameras: the manifest check rejected the run; projections beyond ±20° elevation would have
   been wrong (cylinder only) — `geometry.deformed_uv` / `cameraUV` (round trip against the reference inverse).
2. GT without motion labels (manual) was treated as speed 0: false "Box Doppler inconsistent" + "stationary object"
   hints on moving cars, speed 0 in the evidence store and the GT velocity study — now `velocity_known: false` →
   speed / Doppler residual not computed (player, evidence `speed_m_s` NULL, study skips the pair).
3. Backend memory: count-only caches held ~120 MB per real frame → RSS 3.4 GB after 60 switches; now cost-bounded
   (`CostLRU`, points / bytes) and float32 derived columns → RSS ≤ 0.9 GB.
4. Listen backlog 5 → 128 (refused connection, WinError 10061, under switching load).
5. `sd.point_counts` flagged every real lidar frame "at the 80000 cap" (`>=`); now exact-cap only.

Frame-switch numbers BEFORE the frame-buffer rework (tiny_test, seq r0; `perf_frame_switch.py` = backend incl. 5 JPEGs +
prefetch, Python client; `browser_frame_switch.js` = time until the tab's HUD shows the frame):
- backend switch p50 / p95: forward 3.5 / 5.5 s (cold), backward 1.1 / 4.1 s, random 1.2 / 5.2 s; lidar points route
  p50 117 ms cached, p95 4.5 s cold; 3.0 GB transferred in 63 switches (20 MB lidar per frame incl. derived columns).
- browser, Sensor Player: forward p50 2.0 s / p95 2.2 s, backward 0.7 / 1.9 s, random 0.24 / 2.9 s; held key
  (30 ms repeat): frames shown 0 → 1 → 9, no out-of-order render, final frame correct after 4.6 s; play mode: the
  player renders only the final frame (HUD stays at 0 while the URL advances to 9) — play steps every 120 ms after
  the frame JSON, not after the point clouds. Detections: ~33 ms per switch, all frames shown in play.
- JS heap ≤ 300 MB, no console errors, 12 aborted requests (superseded frames, expected).

AFTER (2026-11-30, Windows dev box, backend on .venv python with numpy; re-measure on Ubuntu, the target):
- What changed: numpy decoding (`np.frombuffer`, zero copy) and vectorised derived columns / grids / ground / box
  membership / statistics (`sensors/npkernels.py`, stdlib fallback in the same modules, equivalence-tested); derived
  columns computed lazily per field group; the points route sends only the requested columns (`fields=`, the player
  asks for x, y, z + colour / size / filter fields; header `available` lists the rest); single-flight caches (one
  computation per frame under concurrent requests); process-wide byte-bounded frame-context cache registered with the
  RAM ResourceRegistry; server read-ahead of frame +-1 (`sensors/warm.py`, waits while requests are served); camera
  JPEGs with ETag / `max-age`. Browser: client frame buffer with +-1 read-ahead (`core/frameBuffer.js`), WebGL2 point
  renderer for BEV / 3D / cameras (`components/ext/glPoints.js`, Canvas 2D fallback), camera images decoded once off
  the main thread (ImageBitmap LRU), synchronous draw on arrival, play mode at the recorded rate that renders every
  frame (`core/playback.js`).
- browser, Sensor Player (time to a complete render incl. 5 camera images; `data-rendered-at`): first visit p50 112 /
  p95 213 ms, revisit p50 92 / p95 101 ms, backward 80 / 96 ms, random 86 / 97 ms; held key: every frame shown in order,
  final frame correct; play at the recorded rate 2.06 Hz with all 10 frames, `max` 9.2 Hz all frames; JS heap <= 244 MB,
  no console errors, frame buffer 18 of 18 read-aheads used.
- backend probe (`--mode player`, Python client, fresh backend): forward p50 391 / p95 451 ms, backward 132 / 174 ms,
  random 120 / 147 ms; lidar points 5.9 MB per frame (was 18.8); `--mode legacy` (old requests) forward p95 597 ms
  (was 4.0 s). RSS max 615 MB after browsing all three real runs (legacy requests).
- Note: the browser pane used for these numbers was hidden; its timers are throttled at times, so the probe reads the
  page-clock render stamp instead of its own polling time.

Open (not fixed): the GT-only Overview shows recall 0 %; study speed bins (`breakdown`) still bin unknown speed as 0; "null" text in the Flight
Recorder run header and the Detections "follow" toggle on this run.

## Exporting a bundle to the reference Rerun writer (backlog W17, not implemented)
`R/xtorch_extensions/src/xtorch_extensions/visualization/writer_rerun.py` (`VisWriterRerun.write(topic, timestamp_ns,
data)`): per frame `timestamp_ns` →
`ImageTopic` + JPEG bytes (`rr.EncodedImage`, :220-232) for `cameras[].image`; `CameraInfoTopic` (HW + fu, fv, u0, v0;
written as a pinhole, :235-256 — the deformed cylinder is not representable there) and a `FrameTransformTopic` per
camera from R, t; `PointcloudTopic` with the `s0.<sensor>.points` rows (first 3 columns = xyz, `color_func` over a field,
:339-354); `Box3dMarkerTopic` cuboids (centre, dimension = size, quaternion wxyz from yaw, attributes class / track id /
ignore, :356-404); ego pose as a world `FrameTransform`. A converter needs the xtorch_extensions environment (rerun-sdk),
so it belongs on the model machine.
