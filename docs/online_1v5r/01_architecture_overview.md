# 01 Architecture overview: online 1v5r model

Models: `sparse_detection_temporal_1v5r_loomy` (monofocal FC1) and `sparse_detection_temporal_1v5r_loomy_trifocal` (trifocal FC1), builders `V5/model.py:244` `get_run_config_loomy` and `V5/model.py:266` `get_run_config_loomy_trifocal`. The multi-task release sibling `release_temporal_1v5r_trifocal` (`RT5/model.py:717`) carries the same sparse-detection head and is covered where it differs.

Status: written 2026-11-29 from read-only static reading of the reference project. Nothing was executed, trained, exported or converted. **(inference)** = reasoned from code but not traced end to end; **(derivation)** = arithmetic on verified values. GT counterpart: `../ground_truth/01_architecture_overview.md`. Design reasoning: `../design_study/1v5r/README.md` (DC-R-xx). Findings: `11_findings.md` (pointer to `../ground_truth/11_findings.md`).

Path aliases (relative to the reference root):

| Alias | Path |
|---|---|
| `MM/` | `xtorch_usecases/src/xtorch_usecases/multimodal/` |
| `SD/` | `MM/tasks/sparse_detection/` |
| `V5/` | `MM/configs/model/sparse_detection_temporal_1v5r/` |
| `RT5/` | `MM/configs/model/release_temporal_1v5r/` |
| `SDT/` | `MM/configs/model/sparse_detection_temporal/` |
| `TC/` | `SDT/task_config.py` |
| `QD/` | `SDT/definitions.py` (quantisation overrides) |
| `RT/` | `MM/configs/model/release_temporal/` |
| `PAR/` | `SD/sparse_detection_parameters.py` |
| `MME/` | `MM/components/multimodal_encoder.py` |
| `LNM/` | `MM/configs/model/layer_name_sub_mappings.py` |
| `INP/` | `xcontract/src/xcontract/data/definitions/inputs.py` |
| `RFT/` | `xtorch_common/src/xtorch_common/datasets/common/augmenter/radar_fov_transformation.py` |

The design study uses `S1/` for `V5/model.py` and `R1/` for `RT5/model.py`; the line numbers are the same.

## What the model does

An **online, causal, temporal 3D object detector and tracker** for the vehicle. The camera-radar input is one FC1 front camera plus the radar point clouds. It is exported as three QNN graphs for Qualcomm HTP targets. Builder docstring: "1 FC1 camera + 5 radars ... disables all TV cameras, keeping only the FC1 camera and all radars with temporal features" (`V5/model.py:247-250`). For every frame it emits up to 256 boxes (`TC/:454`) with class (11 parent + subclass logits, see below), score, centre, size, orientation, velocity, acceleration, yaw rate, track ID and an active-learning entropy. It also emits the tracking state, which is fed back as input on the next frame (`V5/model.py:74-79`; `SDT/model.py:106-111`).

It uses the same sparse-detection head (`SD/`) as the GT model, configured smaller and with different settings:

- C = 256, Q = 256, TR = 192 (`TC/:333,329`; `V5/model.py:387`).
- Radar heatmap queries are switched on (`V5/model.py:378`).
- The decoder sums a fixed 2 maps: 1 camera + 1 radar (`V5/model.py:395`; `TC/:335-338`).
- It is trained on the release multi-task Loomy catalog, not on `dyo_ground_truth` (`RT/model.py:958-970`).

Intended use (inference from the export and publish settings): on-target deployment as `dyo_sparse_query_{camera_encoder,radar_encoder,sparse_detection}` (`SDT/model.py:266-270`). No latency budget is written down in the code (DC-R-09).

## Sensors

| Sensor | What the code uses | Evidence |
|---|---|---|
| **FC1, monofocal** | One image `CAMERA_FC1` at slot 0 (`input_0`, `input_intrinsic_params_0`, `input_extrinsics_0`). Backbone `DEFAULT_CAMERA_BACKBONE_CONFIG` (relu6, no image downsampling) with encodings {16: 64, 32: 64}. The head samples stride 32. | `V5/model.py:118-126`; `RT/model.py:1674-1677`; `MM/configs/camera_backbone.py:45` |
| **FC1, trifocal** | Three views of the same FC1 imager, loaded as `CAMERA_FC1_TRIFOCAL_CNN_FAR/MID/WIDE` (`input_0/1/2`). FAR_CROP ("far", 640 x 1152 crop of the far view), WIDE_CROP ("mid", 512 x 1408 crop of the L1 wide view) and WIDE_L2 ("wide", 640 x 1152). Projection uses only the wide-view intrinsics and extrinsics (`input_*_2`). Backbone `FC1_TRIFOCAL_BACKBONE_PARAMETERS` {16: 64, 32: 64}, trifocal padding off. The head samples one stride-32 FC1 map (stride relative to FAR_CROP). | `V5/model.py:128-140,284-305`; `INP/:119-131,172-174`; `xtorch_common/src/xtorch_common/config/input_configs.py:25-32,100-119`; `RT/model.py:702-713`; `SDT/model.py:305`; `LNM/:162-164` |
| **Radar ("5r")** | Every radar point of the active sensor IDs is fused into **one** pillar BEV map (`RadarBevEncoder`, `DRO_RELEASE`, QAT). The head consumes `RADAR_HALF_RES` (1 m cells). | `MME/:762-776`; `RT/model.py:1383-1405`; `V5/model.py:238-239`; `INP/:157-162` |
| Ego motion | `REL_ODOM`: relative ego poses and timestamps, used for memory motion compensation | `V5/model.py:89-90`; `RT/definitions.py:95-98` |
| State | `MemoryState` from the previous frame: 192 tokens (embedding, reference points, velocities, track indices, misses, max track id) | `RT/definitions.py:100-109`; `V5/model.py:387` |
| Not used | TV cameras (removed from modalities, backbones, loader streams), lidar (`lidar_data_id=None`) | `V5/model.py:205-219,315-325`; `SDT/model.py:245,308` |

### Which radars (resolved as far as the repo allows)

- The 5-radar set is `RADAR_ID_IN_5R` from the external package `data_formats` (`RFT/:22,89`). That package is **not in the reference tree**: the only `data_formats` folder is the unrelated `MM/../ai3d/data_formats`. So the exact members cannot be verified here.
- The repo references these `RadarId` members: `LRR5_FRONT`, `LRR5_REAR`, `LRR_FRONT`, `LRR_REAR`, `MRR_FRONT`, `CR_FRONT_LEFT`, `CR_FRONT_RIGHT`, `CR_REAR_LEFT`, `CR_REAR_RIGHT` (`RFT/:45-106`; `RT5/model.py:898-906`).
- The per-generation FOV tables differ:
  - **Gen7** has exactly five sensors: `MRR_FRONT` (±70°) plus the four corners, front-left [-5°, 135°], front-right [-135°, 5°], rear-left [65°, -155°] and rear-right [155°, -65°] (`RFT/:100-106`).
  - **Gen5** has six sensors: `LRR5_FRONT` (±40°), `LRR5_REAR` ([140°, -140°]) and the four corners with narrower FOVs (`RFT/:91-98`).
- `LRR_FRONT` and `LRR_REAR` appear in the variant lists but in neither FOV table, so they never contribute to GT masking (`RFT/:188-190`).
- **What the data contains** (Loomy accumulation processors in `loomy_usecases`, in the repo):
  - Gen5 recordings combine 6 radars: 4 corners + `LRR5_FRONT` + `LRR5_REAR` (`loomy_usecases/src/loomy_usecases/ada/processors/radar_gen5_processor.py:23-33`).
  - Gen7 recordings combine up to 9: 4 corners + `MRR_FRONT` + optional `MRR_REAR_LEFT/RIGHT` + optional `SRR_SIDE_LEFT/RIGHT` (`.../radar_gen7_processor.py:24-40`; stream names `loomy_usecases/src/loomy_usecases/ada/definitions.py:98-108`).
  - This matches the RT5 comment "In the dataset there are more than 5 Radars, filter out the ones which are not in 1V5R" (`RT5/model.py:897`).
- Reading (inference): "5r" is **front radar (MRR on Gen7, LRR5 on Gen5) + four corner radars**. The Gen7 rear MRRs and the side SRRs are filtered out by the loader transform, since they are in no variant list or FOV table. Whether Gen5 `LRR5_REAR` is kept depends on the external `RADAR_ID_IN_5R`. The Gen5 FOV table includes it.
- The existing unit test `test_coverage_full_fovs` runs variant `FC1_CRF_CRR`, which lists 6 IDs, through `precompute_augmentation` (`xtorch_common/tests/.../test_radar_fov_transformation.py:291-320`). That function asserts `len(active_sensors) <= len(RADAR_ID_IN_5R)` (`RFT/:258-259`). If the test passes, `RADAR_ID_IN_5R` has at least 6 members and is a cross-generation union, not literally five IDs (inference).
- Generation detection: a frame is Gen7 if any point carries generation 7, otherwise Gen5. Each frame must have exactly one generation (`RFT/:319-338`).

## Inputs and outputs

| | Monofocal (`..._1v5r_loomy`) | Trifocal (`..._1v5r_loomy_trifocal`) |
|---|---|---|
| Camera input (QNN) | `input_0`, `input_intrinsic_params_0`, `input_extrinsics_0` (`V5/model.py:118-126`) | `input_0..2`, `input_intrinsic_params_2`, `input_extrinsics_2` (`V5/model.py:128-140`) |
| Radar input (QNN) | `radar_voxel_feat_enc` (NHWC), `radar_voxel_coords` (`RT/definitions.py:85-88`; `V5/model.py:363`) | same |
| Temporal input (QNN) | 6 memory-state tensors + rel. ego poses/timestamps (`RT/definitions.py:95-109`) | same |
| Radar map in head | `RADAR_HALF_RES`: 288 x 96 cells x 64 ch at 1.0 m (derivation from 0.5 m pillars on the 1 m layout, `INP/:157-162`; `MM/configs/geometry.py:49-56`; `FPN` out ch `MM/components/pointcloud/nn/encoders/lh5_fpn.py:218-227`) | same |
| Camera map in head | FC1 stride 32 (loss stride 32 relative to WIDE) | FC1 stride 32 relative to FAR_CROP = loss stride 16 relative to WIDE (derivation `TC/:226-233`; `INP/:203-210`) |
| Output per frame | top-256 boxes (`TC/:454`); box, motion, sum-hard-entropy and tracking-state tensors (`V5/model.py:74-79,236`); updated `MemoryState` | same |
| Range | x ∈ [-96, 192] m, y ∈ [-48, 48] m (1 m layout `FAR_RANGE_EXTENDED_BEV_LAYOUT`), z ∈ [-5, 5] m (`MM/configs/geometry.py:49-56`; `TC/:376-383`; `SDT/model.py:233`) | same |
| Classes | `predict_subclasses=True` gives K = `DyoLabelClasses.num_valid_classes()` = 11: 4 parents + 7 subclasses, 2 of them placeholders. This assumes `Label` has id 0 (inference) (`TC/:73,372`; `MM/common/data/dyo_label_utils.py:23-57`) | same |

## Architecture at a glance

```mermaid
flowchart LR
  subgraph CAMERA["CAMERA graph (DeployableGraphId.CAMERA)"]
    FC1["FC1 image(s)<br/>mono: 1 view / tri: far, mid, wide"] --> BB["YOLO-style backbone, relu6<br/>encodings {16, 32} x 64 ch<br/>(16 pruned at finalize, inference)"]
    BB --> F32["FC1 stride-32 map [B,64,h,w]"]
  end
  subgraph RADAR["RADAR graph (DeployableGraphId.RADAR)"]
    RP["radar points (5R sensor ids,<br/>after FixedRadarDropout)"] --> VOX["pillar voxeliser 0.5 m<br/>576 x 192 (convert/QNN: pre-voxelised)"]
    VOX --> FPN["LH5 ResNet + FPN (DRO_RELEASE, QAT)"]
    FPN --> HALF["RADAR_HALF_RES<br/>[B,64,288,96] at 1 m"]
  end
  subgraph SDG["SPARSE_DETECTION graph"]
    HALF --> MD["modality dropout<br/>(train only, radar only, p 0.1)"]
    MD --> REMB["radar embedder 1x1 64->64"]
    MD --> AUX["aux radar BEV head<br/>2 m grid 144 x 48, HeatmapNms 8 m"]
    AUX --> RQ["top-32 radar queries"]
    Q["256 learned ref points"] --> CAT
    MEM["192 memory tokens<br/>(ego-motion + const-vel)"] --> CAT
    RQ --> CAT["[DN | R=32 | Q=256 | TR=192]<br/>480 tokens at inference"]
    CAT --> DEC["decoder x4, C=256:<br/>self-attn -> 1-point sampling<br/>FC1 + radar, fixed sum -> FFN"]
    F32 --> DEC
    REMB --> DEC
    DEC --> PH["prediction head (each layer)"]
    PH --> TOPD["top-256 decode"]
    PH --> TOPM["top-192 -> new memory<br/>+ TrackIdManager"]
    TOPM -.next frame.-> MEM
    F32 --> FOC["FC1 focal head (train only)"]
  end
```

Token counts: the order `[DN | R | Q | TR]` is from `../design_study/1v5r/README.md` §4; the 480 total is a derivation. Radar path: `SD/head.py:169-176,439-485`; aux grid: `SD/task.py:543-555`, `TC/:289-295,396-405`. Partitions: `SDT/model.py:259-263,322-326`. The radar head output is suppressed at inference (`SD/head.py:487-490`).

## Module tree (as built for 1v5r)

```
MultiModalUseCaseTrainingModule (MM/modules/training.py)
└─ backbone: MultimodalEncoder (MME/)
   ├─ CameraMultiviewEncoder[CAMERA_FC1]   num_cams=1, split CAM (MME/:704-725; V5/model.py:322; SDT/model.py:203)
   └─ RadarBevEncoder[RADAR]               DRO_RELEASE, crop level 1, QAT (MME/:762-776; V5/model.py:239)
   (no camera BEV aggregator, no BEV temporal aggregator, no camera-radar BEV fusion:
    SDT/model.py:201,212; MME/:843-844)
└─ task head: SparseDetectionTask -> SparseDetectionHead (SD/task.py:591-607; SD/head.py:160-216)
   ├─ _fusion_head: FusionHead (C=256, Q=256, TR=192, R=32, 4 layers)
   ├─ _camera_heads: [FocalHead]            1 head for FC1 (TC/:374,385-394; TC/:460-484)
   ├─ _cam_embedder / _cam_calib_embedder   64->256 after sampling (SD/head.py:167-168)
   ├─ _radar_embedder 64->64 + _radar_sampled_feature_projector 64->256 (SD/head.py:169-176)
   ├─ _lidar_embedder 64->256               built although no lidar (SD/head.py:177; F-15)
   ├─ _radar_head: BevAuxiliaryHead         enabled (TC/:179,396-405; SD/head.py:180-182)
   ├─ _decoder: InferenceBoxDecoder         top-256, 192 memory tokens (SD/head.py:208-213)
   └─ _modality_dropout                     radar only (SD/head.py:215; V5/model.py:380-384)
```

## Training vs inference vs QNN

| Aspect | Training (torch) | Inference (torch / ONNX) | QNN (convert, evaluate_qnn, profile) |
|---|---|---|---|
| Queries | DN (10 groups x max GT) + R 32 + Q 256 + TR 192 | R 32 + Q 256 + TR 192 = 480 | same as inference, static shapes |
| Radar points | loader `FixedRadarDropout(FC1_MRR_CRF_CRR)`: keep 5R points, mask GT outside FC1 ∪ radar FOVs (`RT/model.py:1051`; `RFT/:298-314`) | same (eval variants of RT5 swap the subset, `RT5/model.py:981-985`) | `use_voxelizer=False`: radar pre-voxelised in the dataloader QNN converter (`RT/model.py:1386`; `MM/common/data/vision_multiview_transforms.py:383`) |
| Modality dropout | p 0.1, radar only, 11-step steady; GT filtered to camera FOV for dropped samples (`V5/model.py:380-384`; `TC/:443-445`) | off | off |
| Radar head | trained with its own focal loss; its proposals seed radar queries | proposals only, head output suppressed (`SD/head.py:487-490`) | 16-bit radar-head overrides (`QD/:106-129`) |
| Camera focal head | 1 FC1 head, loss weights cls 2, L1 5, GIoU 2, centre 10 (`TC/:502-511`) | not used for outputs | not exported as an output |
| Memory | top-192 by score, detached | same | memory state as explicit inputs and outputs (`RT/definitions.py:100-109`; `QD/:47-91`) |
| Output | all 4 layers (deep supervision) | last layer, top-256 (`TC/:454`); torch savers top-100 (`TC/:285`) | top-256, output names `V5/model.py:74-79` |
| Precision | bf16-mixed (`RT/model.py:1579`) | fp32 torch / ONNX | 8-bit default with 16-bit islands (`QD/:28-185`), radar encoder QAT (`RT/model.py:1387`) |
| Data | release Loomy catalog `release_multitask`, revision 6, train v136 (`RT/model.py:958-970`); sequences of 10, subsampling 3, FRAME shuffle over 40 recordings (`RT/model.py:983-1041`) | full sequences (`MAX_POSSIBLE_SEQUENCE_LENGTH`) | calibration: 665 samples (`SDT/model.py:256,319`), 5 frames per sequence (`RT/model.py:986-987`) |
| Targets | 3 graphs: SPARSE_DETECTION, RADAR, CAMERA (`SDT/model.py:259-263`) | | backends CPU and HTP; SOCs SOC8650_V73, SOC8797_V81, SOC8620_V75 (`RT/model.py:1770,1778-1782`; trifocal `:827,836-840`) |

## Key assumptions built into the design

1. **The camera sees only the front sector.** Metrics are split into `fc1` = [-55.8°, 55.8°] and `radar-only` = the 248.4° complement (`V5/model.py:397-403`; derivation). Outside the FC1 FOV every query gets the out-of-view camera constant. That is the F-10 mechanism, and here it covers most of the azimuth (DC-R-05).
2. **Radar alone must propose objects** outside the camera FOV. The top-32 heatmap peaks of the aux head become queries (`V5/model.py:378`; `PAR/:211-215`), in addition to 256 learned points: one per about 108 m² over 288 m x 96 m (derivation).
3. **All radars are one map.** Sensor identity is lost after voxelisation. Per-sensor outages are modelled only at the loader, by dropping points and masking GT (`RFT/:137-168,298-314`). In training the subset is always the full 5R set (`RT/model.py:1051`; `RT5/model.py:907`).
4. **One sample per map, fixed sum** (F-12). With 2 maps the camera term cannot be down-weighted where it is blind.
5. **Previous-frame top-192 carries all temporal context** (`memory_num_frames=1`, `TC/:418`; F-20). Decoding takes top-256 of 480 while memory keeps 192, so up to 64 decoded boxes per frame have no memory slot (CF-2 in `../design_study/queries_temporal/README.md`).
6. **Static shapes for QNN** everywhere: radar top-k with padding, fixed decode k, fixed batch (`SD/head.py:241-319`; DC-R-08).
7. **Quantisation overrides address ONNX node names by op counter** (e.g. `/_fusion_head/Mul_2_output_0`, `QD/:116-119`). Inserting ops can silently move them (inference; DC-R-08).
8. **Constant velocity and the ego frame** for memory propagation, the same as GT (`../ground_truth/01_architecture_overview.md`).

## Side-by-side with GT

| Aspect | GT `sparse_detection_temporal_ground_truth_loomy` | 1v5r S1 mono | 1v5r S1 trifocal | Evidence (1v5r) |
|---|---|---|---|---|
| Purpose | offline auto-labelling, no deployment | online, QNN-deployed | same | `SDT/model.py:259-270` |
| Builder chain | RT mono → SDT mono → GT builder → GT head overrides | RT mono (deprecated, `RT/model.py:1350-1351`) → SDT mono → V5 edits | RT trifocal → SDT trifocal → V5 edits | `V5/model.py:262,282` |
| Cameras | TV x4 (s16) + FC1 (s8), YOLOv4-tiny | FC1 x1, stride 32 | FC1 trifocal (3 views), stride 32 rel. FAR_CROP | `V5/model.py:322,386,395` |
| Lidar | REF_LIDAR PointPillars + UNet (4, 32) | none | none | `SDT/model.py:245,308` |
| Radar in head | none | `RADAR_HALF_RES`, 1 level | same | `V5/model.py:238` |
| BEV layout | `GROUND_TRUTH_BEV_LAYOUT` 0.125 m | `FAR_RANGE_EXTENDED_BEV_LAYOUT` 1 m (same extent) | same | `SDT/model.py:233,190` |
| C / Q / TR / R | 512 / 896 / 256 / 0 (inert) | 256 / 256 / 192 / 32 | same | `TC/:329,333`; `V5/model.py:378,387` |
| Tokens per frame (inference) | 1152 | 480 (derivation) | 480 | |
| Sampled maps per query | 7 | 2 | 2 | `V5/model.py:395`; `TC/:335-337` |
| Radar embedder | 64→512 on map (unused) | 64→64 on map, 64→256 after sampling | same | `V5/model.py:379`; `SD/head.py:169-176` |
| Aux heads | none | radar BEV head + 1 FC1 focal head | same | `TC/:179,374` |
| Subclasses | off (K = 4) | on (K = 11) | on | `TC/:73,372` |
| Modality dropout | p 0.1, any modality, GT kept | p 0.1, radar only, GT filtered to FC1 FOV | same | `V5/model.py:380-384` |
| Decode / torch saver top-k | 256 / 300 | 256 / 100 | 256 / 100 | `TC/:285,454` |
| Jumbo Hungarian | on (1152 > 1024) | off (dataclass default, not set in `TC/:497-501`) | off | `SD/definitions.py:650` |
| Dataset | `dyo_ground_truth` (5% manual / 95% auto) | `release_multitask` rev 6 (train v136) | same | `RT/model.py:958-970` |
| Epochs x frames | 8 x 600k, batch 6 | 5 x 678,296, batch 16 (H200 24) | same | `SDT/model.py:104,194-198`; `RT/model.py:1035` |
| LR warmup | frozen from release (F-04), about 0.76% of the run | frozen from release: 6,093 / W steps = 14.4% of one S1 epoch (derivation) | same | `RT/model.py:1600,1605` |
| Quantisation overrides | `{}` | base + FC1 + radar(empty) + radar queries | same, FC1 keys renamed to slot 2 | `V5/model.py:388-393,310` |
| Export | single graph, QNN skipped | 3 partitions, QNN on | same | `SDT/model.py:259-263` |
| evil | `ground_truth` | `alliance_sequential` + FOV sector metrics | same | `TC/:162`; `V5/model.py:400-403` |
| Override registry | GT (SHORT/MEDIUM release, LOCAL/KUBERNETES GT) | `override_registry_sparse_detection_temporal` (SHORT, LOCAL, DT_FLOW, KUBERNETES) | same | `MM/configs/config_collection.py:301-308`; `SDT/overrides/registry.py:24-31` |
| Integration test | GT tests | **none** | `test_integration_1v5r.py` (train, eval, export, convert, SHORT) | `xtorch_usecases/tests/.../sparse_detection_temporal/test_integration_1v5r.py:39-55` |

## Candidate findings

See `11_findings.md` (1V-C1 to 1V-C12).

## Where to go next
- Parameters: `02_configuration_reference.md`
- Navigation and how-to: `09_code_navigation.md`; glossary `10_glossary.md`; findings `11_findings.md`
- Planned in this set (see `00_DOCUMENTATION_PLAN.md`): 03 modules, 04 queries, 05 sampling, 06 training, 07 inference, 08 tensors, 12 export/quantisation/evaluation
- Shared-head behaviour: `../ground_truth/03`-`08`
