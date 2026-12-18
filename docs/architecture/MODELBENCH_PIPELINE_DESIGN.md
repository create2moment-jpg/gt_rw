# Outside-model finetune pipeline: design

Status: **proposed, 2026-12-08. Nothing here is implemented.** Extends `MODELBENCH_DESIGN.md`.
Planned by the `architect` agent from a read-only study; the `path:line` citations have not been
re-checked by a second reader. "(memory)" marks outside knowledge that was not verified.

## 1. Owner decisions so far

- Offline ground-truth model only; the goal is the best ground-truth labels.
- For own decisions now and a management answer to "where do we stand"; maybe external later.
- Nothing leaves the company. nuScenes, if used, validation set only, run locally.
- Easy to maintain, current with our model (reference + Loomy) and with outside releases.
- Camera handling and head may be custom. Design first, then implement one increment at a time.

## 2. Recommendation

- Five stages connected by files: export, adapt, train, predict, evaluate.
- Export runs once per data version, in the model environment, through Loomy.
- One plugin and one pinned container per outside model, in a sibling repository. The workspace
  never imports plugin code.
- First model: CenterPoint, lidar only. Then multi-sweep, BEVFusion lidar only, BEVFusion with
  cameras. Later an offboard refiner (DetZero type), the most relevant comparison for offline labels.
- One maintained base instead of the original repositories: OpenPCDet (memory: Apache-2.0, geometric
  box centre, has CenterPoint and a BEVFusion port). **Verify before I7.**
- Score our own model first (phase P1); without it there is nothing to compare against.

| Variant | Where it runs |
|---|---|
| 1. Their model, minimal changes (the reported comparison) | plugin pipeline |
| 2. Their encoder + our head | reference stack, as a changeset in `integration_package/`; last priority |
| 3. Our model + their camera encoder (like `multimodal/foundation4d`) | reference stack |

Variants 2 and 3 need our code and its Python 3.12 stack, so they cannot run in a plugin container.

## 3. What the reference implies for the export

Path aliases as in `AGENTS.md`; `XC`, `LD`, `AL` are the architect's shorthands for the xtorch_common
Loomy dataset code, data module and loaders.

| Item | Finding | Consequence |
|---|---|---|
| Splits | Separate Loomy dataset per usage; TRAIN 13, VAL 14, TEST 14 (`GT/definitions.py:119-125`) | Export per split; prove no recording overlap |
| Labels' origin | TEST manual only; TRAIN/VAL manual + auto (`GT/data_filters.py:26-33`); TRAIN draws 5 % manual / 95 % auto | Store label source per frame |
| **Trap** | The predict path uses `Usage.TEST` (`xtorch_common/.../datasets/loomy/data_module.py:111-116`, `multimodal_dataset.py:447-451`), so `run_capture --split TRAINING` would silently drop auto recordings | Exporter installs its own filter; gate on manual/auto counts |
| Frame rate | About 2.14 Hz (F-99); labels matched to FC1 within 50 ms | Export frame and label timestamps |
| Lidar | One motion-compensated cloud per frame, vehicle ISO frame; raw intensity; `delta_t` unusable; NaN padding; per-point time dropped (F-157) | float32 `[N,4]` x,y,z,intensity; multi-sweep via ego pose |
| Ego motion | 4x4 float64 odometry to vehicle | Export `world_T_vehicle` |
| Cameras | 4 TV 1536x1536 deformed cylinder, FC1 1280x2304 cylinder; silent fallback calibration exists (F-123) | JPEGs unchanged; per camera model, intrinsics, extrinsics, mask, ray table, projection test vectors |
| Labels | 4 classes; x [-96,192), y [-48,48); cap 250; ignore regions; velocity only with motion mask | Export after the same loader and ghost filter as the capture's `extract_gt` |
| Scale | Our model: 600k frames x 8 epochs on H100/H200 (`GT/definitions.py:25-26`) | One A6000 cannot match it; state budgets |

Exporter: built on `run_capture --no-model` (`adapters/capture/gtdebug_capture/sensor_export.py`,
never run so far), keeps the capture's reference isolation, writes to `$GTBENCH_DATA_ROOT`, never
into the reference or git. The `loomy_direct` reader allows format work on Windows.

CUDA (memory): the A6000 needs CUDA 11.1+; torch 1.10.2 cu111/cu113 can run on it. The problem with
old stacks is upkeep (Python 3.8 end of life, ops compiled from source). Mirror images by digest.

## 4. Decisions

| # | Decision | Pick | Needs owner / legal |
|---|---|---|---|
| D1 | Rival starting weights | Two lanes. *Production-eligible*: scratch or cleared backbones. *Comparison-only*: nuScenes-trained start, flagged, never used to create ground truth | **yes** |
| D2 | Export format | Own `gtbench.trainset` plus an adapter per plugin (a nuScenes look-alike would misstate cameras and classes) | no |
| D3 | Framework | OpenPCDet, after verification | no |
| D4 | Order | CenterPoint, +multi-sweep, BEVFusion-L, BEVFusion-LC | confirm |
| D5 | Rival training labels | Our manual + auto recipe, plus one manual-only CenterPoint control to measure labeller bias | **yes** (budget) |
| D6 | Model selection | On VAL only; TEST once per final checkpoint | no |
| D7 | Fair budget | Upstream recipe adapted for range, classes, grid, plus at most 6 tuning runs; report GPU hours of both sides | **yes** (amount) |
| D8 | Uncertainty | Paired bootstrap over recordings; seed spread when 2+ seeds | no |
| D9 | Training hardware | Same image on A6000 and company cluster; cluster if a run needs over 3 GPU days | **yes** |
| D10 | Plugin home | Sibling repository `gtbench_plugins/` | **yes** |
| D11 | Container network | None for adapt, train, predict; network only at image build | no |
| D12 | Cylinder cameras | Ray lookup tables and test vectors, not rectification | no |
| D13 | IS-Fusion | Skip until its licence conflict is resolved | **yes** |

### GPU containers (owner requirement, 2026-12-08)

A Docker setup that has not run on a GPU is not production grade.

- Containers run on the model machine or cluster with GPU access (NVIDIA container toolkit,
  `--gpus`). `--network none` (D11) removes network access only, not the GPU.
- A plugin is accepted only after its image passes on real GPU hardware: GPU visible inside the
  container, torch build supports the card, compiled CUDA ops run, a short train and predict succeed,
  and the 50-frame overfit gate (G3a) passes.
- CPU checks on the Windows box (format, adapters, I7) are early checks only and never count as
  acceptance of a plugin.
- Also required: base image pinned by digest and held in an internal registry, non-root user, driver
  and toolkit versions recorded in `run.json`, training resumable from checkpoint.

## 5. Stage contracts

Geometry as `schemas/README.md`: current vehicle ISO frame (x forward, y left, z up), metres, yaw in
(-pi, pi], geometric centre, over-ground velocity in ego axes, timestamps in ns.

### S1 Export (model machine, CPU)
In: config, usage, dataset version, optional split shas. Out: `trainset/<export_id>/` with
`manifest.json` (`gtbench.trainset` 1.0.0, config, reference commit, dataset version, filter usage,
classes, range, exporter version, file shas), per sequence `frames.jsonl` (timestamps, pose, label
source, boxes with ignore, track id, velocity or null), `lidar/*.npy`, `cam/<name>/*.jpg`,
`calib.json`, ray table, `projvec.json` (1000 points to pixels via the reference projection), mask.

Gates: G1a frame and manual/auto counts match; G1b TEST export matches the contract's frame and GT
shas; **G1c labels fed back as predictions score AP 1.0**, ATE < 1 mm, AOE < 1e-4 rad; G1d lidar
sanity; **G1e lidar and boxes drawn on images, 20+ frames per camera, checked by a person**; G1f
previous cloud moved by ego pose aligns (static median < 0.15 m); G1g no recording overlap; G1h
re-export reproduces shas.

### S2 Adapt (plugin container, CPU)
In: trainset (read-only), `plugin.toml`. Gates: G2a GT through the plugin's dataset, encoder and
decoder scores AP 1.0; G2b its camera projection reproduces `projvec.json` within 0.5 px; G2c class
map complete and voxel grid divides the range.

### S3 Train (GPU)
Out: checkpoints, logs, `run.json` (image digest, upstream commit, patch and recipe shas, export id,
lane, GPU hours). Gates: G3a overfits 50 frames (AP > 0.9); G3b budget kept; G3c torch build supports
sm_86.

### S4 Predict
`gtbench.predictions` with producer fields; validation passes with full coverage.

### S5 Evaluate (standard library)
`contract check` clean; `ours-gt` on the same contract; no drift or partial flags; differences with
intervals and budgets.

## 6. Layout

```
GT_Research_Workspace/
  adapters/trainset_export/              S1
  schemas/gtbench_trainset_v1.md
  backend/gtdebug_backend/modelbench/    + bootstrap.py, tracks.py, trainset validator
  tools/modelbench/make_conformance_fixture.py
gtbench_plugins/                         sibling repository
  common/                                trainset reader, predictions writer, conformance tests
  plugins/<model_id>/                    plugin.toml, Dockerfile, adapter/, configs/, patches/, run.sh, tests/
$GTBENCH_DATA_ROOT/                      trainset/<export_id>/, runs/<model_id>/<run_id>/
```

## 7. Increments

Win = Windows dev box without GPU; MM = model machine.

| # | Increment | Where | Accept when |
|---|---|---|---|
| I0 | Owner answers; record decision 0005 | - | recorded |
| I1 | `gtbench.trainset` schema, validator, writer from a workbench bundle | Win | bad cases rejected; synthetic round trip AP 1.0; checks green |
| I2 | Paired recording bootstrap and seeds in `report` | Win | hand-checked; deterministic; identical models give difference 0 |
| I3 | P1: capture `ours-gt` on TEST, freeze contract | MM | within 0.005 mAP of the evaluate run, or explained |
| I4 | Loomy export, TEST | MM | G1a-d, G1h; equals `loomy_direct` output on test data |
| I5 | Camera and pose gates | MM | G1e signed off; G1f |
| I6 | TRAIN and VAL export | MM | counts right; G1g; size and speed measured |
| I7 | Plugin skeleton, CenterPoint adapter (after install approval) | Win | G2a, G2c on fixture |
| I8 | Image and GPU smoke test | MM | G3c, G2a real data, G3a |
| I9 | CenterPoint training, predict, evaluate | MM | first comparable row with interval and budget |
| I10 | Multi-sweep CenterPoint | MM | difference to I9 with interval |
| I11 | BEVFusion-L, then -LC | MM | G2b; one report row each |
| I12 | Track metrics (ID switches, fragmentation, size and yaw stability) | Win | synthetic tests |

## 8. Risks and stop conditions

Stop if: legal refuses both lanes; TRAIN and TEST recordings overlap; G1c or G2a cannot reach 1.0;
G3a keeps failing; P1 leaves an unexplained gap (quote no numbers); data governance forbids local
export. If a rival beats us beyond the interval, re-check our capture first, then treat it as real.

Also: export size (estimate 6 MB lidar + 3-5 MB images per frame, measure in I6); auto-label bias;
rival recipes assume 20 Hz sweeps; camera downscaling must be reported; plugin staleness.

## 9. Open questions

1. Docker and NVIDIA container toolkit on the model machine? Internal registry and package mirror?
2. May Loomy data be exported to the A6000 disk, and for how long?
3. Who approves licences (nuScenes, nuScenes weights, ImageNet backbones)?
4. Are there lidar sweeps between the 2.14 Hz frames? (measured in I4)
5. GPU budget per rival; cluster use allowed?
6. Is the manual-only control run wanted?
7. Real label-emission threshold (`operating_score` is a placeholder).
8. Pretraining weights and licence of our own backbones.
