# 03 Module reference: online 1v5r model (FC1 + 5 radars, QNN)

Scope: every module that `sparse_detection_temporal_1v5r_loomy` (monofocal FC1) and `sparse_detection_temporal_1v5r_loomy_trifocal` build, from the raw FC1 image and the radar point cloud to decoded boxes and the next memory state. The release builder `release_temporal_1v5r_trifocal` (`RT5/`) applies the same head edits; differences are noted where they matter. Static analysis of the read-only reference project; nothing was executed. Every `path:line` is relative to the reference root. **(inference)** = not directly verified in code (runtime shapes, intent, numerical behaviour); **(derivation)** = arithmetic on verified values.

This file mirrors `../ground_truth/03_module_reference.md`. Shared-head mechanics that are identical to GT (hybrid attention internals, FFN layout, DN noise, tracker rules) are summarised and linked, not repeated. Design reasoning lives in `../design_study/1v5r/README.md` (DC-R-xx) and `../design_study/encoders/README.md` (DC-E-xx).

## Path aliases

| Alias | Path |
|---|---|
| `MM/` | `xtorch_usecases/src/xtorch_usecases/multimodal/` |
| `SD/` | `MM/tasks/sparse_detection/` |
| `V5/` | `MM/configs/model/sparse_detection_temporal_1v5r/` |
| `RT5/` | `MM/configs/model/release_temporal_1v5r/` |
| `SDT/` | `MM/configs/model/sparse_detection_temporal/model.py` |
| `TC/` | `MM/configs/model/sparse_detection_temporal/task_config.py` |
| `QD/` | `MM/configs/model/sparse_detection_temporal/definitions.py` |
| `RT/` | `MM/configs/model/release_temporal/model.py` |
| `FH` | `SD/fusion_head.py` |
| `DCA` | `SD/deformable_cross_attention.py` |
| `MME/` | `MM/components/multimodal_encoder.py` |
| `DRE/` | `MM/components/radar/deep_radar_encoder.py` |
| `RPV/` | `MM/components/radar/nn/voxelizers/radar_pypillars_voxelizer.py` |
| `PPV/` | `MM/components/pointcloud/nn/voxelizers/pypillars_voxelizer.py` (base class, not the xtorch one used by GT lidar) |
| `EPS/` | `MM/components/pointcloud/nn/encoders/efficient_pillar_scatter.py` |
| `DPE/` | `MM/components/pointcloud/nn/encoders/deep_pointcloud_encoder.py` |
| `LH5/` | `MM/components/pointcloud/nn/backbones/lh5_resnet.py` |
| `FPN/` | `MM/components/pointcloud/nn/encoders/lh5_fpn.py` |
| `CAMN/` | `MM/components/camera/vision_multiview_network.py` |
| `CAMB/` | `MM/components/camera/vision_multiview_camera_backbone.py` |
| `CBK/` | `MM/configs/camera_backbone.py` |
| `MFY/` | `xtorch_common/src/xtorch_common/training/multifocal_yolo_v4_tiny_network.py` |
| `ICFG/` | `xtorch_common/src/xtorch_common/config/input_configs.py` |
| `ADEF/` | `xtorch_common/src/xtorch_common/datasets/alliance/definitions.py` |
| `RFT/` | `xtorch_common/src/xtorch_common/datasets/common/augmenter/radar_fov_transformation.py` |
| `INP/` | `xcontract/src/xcontract/data/definitions/inputs.py` |
| `PAR/` | `SD/sparse_detection_parameters.py` |
| `XT/` | `xtorch/src/xtorch/` |

## 1v5r symbols

| Symbol | Value | Source |
|---|---|---|
| B | batch, 16 per GPU (H200: 24) in training | `../design_study/1v5r/README.md` §3.3 (`RT/` batch) |
| C | 256 embed dim (TC default, not overridden) | `TC:333,412,427` |
| R | 32 radar queries, slots [0, 32) | `PAR:211-213`; `V5/model.py:378`; `FH:931-943` |
| Q | 256 learned queries, slots [32, 288) | `TC:329,413` |
| TR | 192 memory tokens, slots [288, 480), 1 memory frame | `V5/model.py:387`; `TC:418` |
| N | R+Q+TR = 480 at eval/inference; N_t = P_dn + 480 in training | derivation; `FH:941-989` |
| P_dn | 10·max_i(num_gt_i), training only | `TC:436-442`; GT doc §20 |
| L_dec | 4 decoder layers, 8 heads (32-d each), FFN 2048 | `TC:424-433`; `PAR:45-60` |
| K | 11 classes (4 parents + 7 subclasses, `predict_subclasses=True`) (inference: assumes LABEL id 0, PassengerCar id 1) | `TC:73,372`; `MM/common/data/dyo_label_utils.py:18-57,182-192` |
| K_p | 4 parent classes, used for scores/tracking | `FH:681-683,1094`; `dyo_label_utils.py:59-63` |
| M | 2 sampled maps per query per layer: 1 FC1 camera level + 1 radar level | `V5/model.py:395`; `TC:335-337`; `DCA:529-531` |
| P | 1 sampling point per query per layer | `PAR:55` |
| BEV range | x [-96, 192] m, y [-48, 48] m, z [-5, 5] m (`FAR_RANGE_EXTENDED_BEV_LAYOUT`, 1 m cells) | `MM/configs/geometry.py:49-56`; `TC:376-383`; `SDT:233,285` |
| FC1 mono map | [B, 64, 40, 72], stride 32 of the 1280 x 2304 L1-wide image (derivation) | `TC:163-164`; `ICFG:23` |
| FC1 trifocal map | [B, 64, 80, 144], "stride 32" of L0 = stride 8 of the 640 x 1152 L2-wide view (derivation, inference on fused-map geometry) | `CAMN:68-75`; `ICFG:32`; `CAMB:176-188` |
| Radar map | `RADAR_HALF_RES` [B, 64, 288, 96], 1.0 m cells, axis 2 = x | `V5/model.py:238`; `INP:157-162`; `MME:336-341`; `DRE:170-172` |

---

## 0. Module and data-flow diagram

```mermaid
flowchart TD
  subgraph ENC["Encoders (exported as CAMERA and RADAR graphs, SDT:259-263)"]
    FCimg["FC1 image mono 1280x2304<br/>or trifocal far/mid/wide crops"] --> FCenc["CameraMultiviewEncoder FC1<br/>YOLOv4-tiny ReLU6 + BiFPN 192ch<br/>ConvBnAct 1x1 -> 64ch at STRIDE_32<br/>mono 40x72 / tri 80x144"]
    RADpts["5 radars, 6 scans/sensor<br/>x,y,z,v_r_og,rcs,dt,id,gen"] --> VOX["RadarPypillarsVoxelizer (host, not in QNN graph)<br/>0.5 m pillars 576x192<br/>10,000 voxels x 10 pts x 10 feats in [0,1]"]
    VOX --> SCAT["EfficientPillarsScatter<br/>MLP 10->32->32, max over points<br/>canvas [B,32,576,192]"]
    SCAT --> RES["LH5ResNet DRO_RELEASE (QAT)<br/>stem 32 + stages (4,5,4,3)"]
    RES --> FPNb["LH5NetFPNLike out (32,64,64,32,64)<br/>crop level 1 (FULL only)"]
    FPNb -->|"fpn_2 = RADAR_HALF_RES"| RMAP["[B,64,288,96] @1 m"]
  end
  FCenc --> HOOK["MultiModalDataHook (SD/head.py:704-745)"]
  RMAP --> HOOK
  HOOK --> MD["ModalityDropout: radar only, p 0.1, 11 steps<br/>+ GT filter to FC1 visibility"]
  MD --> CAMP["FC1: CylindricalCameraModel<br/>calib 14-d -> CalibEmbedder -> e_cam [B,256]"]
  MD --> RADP["radar: ConvBnAct2d 64->64 ReLU6 on full map"]
  MD --> RAUX["BevAuxiliaryHead: conv3x3 + resize 288x96 -> 144x48<br/>BevBox3dHead + HeatmapNms 9x9, top-32"]
  RAUX --> RQ["_extract_radar_queries: top-32 centres,<br/>score < 0.01 -> origin"]
  CAMP --> FOC["FocalHead (train/eval only)<br/>64->256, K=11"]
  subgraph FH["FusionHead C=256 (SD/fusion_head.py:662)"]
    RQ --> QI["query init: [R=32 radar | Q=256 learned]<br/>shared _query_embedder 3->256 + type embeds"]
    DN["QueryDenoising (train only)"] --> QI
    MEM["MemoryState t-1: 192 tokens"] --> TP["TemporalPrediction (ego + const. velocity)"]
    TP --> TA["_temporal_alignment: append 192 memory tokens -> 480"]
    QI --> TA
    TA --> DEC["TransformerDecoder x4<br/>hybrid self-attn 8x32 -> LN1 -><br/>deformable cross-attn (1 point, 2 maps, fixed sum) -><br/>LN2 -> FFN 256-2048-256 BN -> LN3"]
    DEC --> PH["PredictionHead (shared over layers)<br/>K=11 logits, pos = r + clip(delta, 10 m)"]
    PH --> SPLIT["split DN | 480"]
    SPLIT --> SC["scores = sigmoid(max of 4 parent logits) (16-bit)"]
    SC --> TIM["TrackIdManager 0.35 / 0.25 / 4"]
    SC --> MM2["MemoryManager top-192 of 480, detach"]
    TIM --> MM2
  end
  CAMP --> DEC
  RADP --> DEC
  MM2 --> MEMn["MemoryState t"]
  SPLIT --> IBD["InferenceBoxDecoder top-256 of 480<br/>parent score, subclass label"]
```

Execution order per frame (code order): `MultiModalDataHook.forward` (`SD/head.py:704-745`) -> `ModalityDropout` (`SD/head.py:558`) -> GT filter on radar dropout (`:561-566`) -> camera inputs and focal head (`:571-576`, `:354-421`) -> radar inputs, aux head, radar queries (`:582-585`, `:423-499`) -> `FusionHead.forward` (`:607-610`): learned query init (`FH:922-929`) -> radar queries prepended (`FH:931-943`) -> DN (`FH:950-976`) -> temporal alignment (`FH:979-989`) -> rescale (`FH:991`) -> decoder (`FH:994-1003`) -> prediction head (`FH:1009-1018`) -> DN split (`FH:1023-1080`) -> tracking + memory (`FH:1086-1125`) -> `InferenceBoxDecoder` in inference mode (`SD/head.py:635-660`).

---

## 1. FC1 camera encoder (`CameraMultiviewEncoder` -> `CameraBackbone` -> `MultiFocalYoloV4Tiny`)

| Item | Mono (`_1v5r_loomy`) | Trifocal (`_1v5r_loomy_trifocal`) |
|---|---|---|
| Purpose | 2D FC1 features for deformable sampling and the focal head; no camera BEV (`MultiviewSplit.CAM`, `SDT:203`) | same |
| Config source | `RT/:1674-1677`: `add_output_encodings(DEFAULT_CAMERA_BACKBONE_CONFIG, {16: 64, 32: 64})`; `DEFAULT_CAMERA_BACKBONE_CONFIG = CameraBackboneConfig(activation_function="relu6")` (`CBK:45`) | `RT/:702-713`: `get_trifocal_fc1_rgb_camera_config(..., {16: 64, 32: 64}, pad_trifocal_feature_maps=False)` -> `FC1_TRIFOCAL_BACKBONE_PARAMETERS`, ReLU6, RGB views (`CBK:84-94`) |
| TV removal | `V5/model.py:315-325` (modalities, `num_cams={FC1: 1}`, backbone dict filtered); streams `V5/model.py:206,215-219,406-413` | same, plus `num_cams` reset at `V5/model.py:284` |
| Inputs | one FC1 image 1280 x 2304 (`ICFG:23`), `input_0` + intrinsics/extrinsics at slot 0 (`V5/model.py:118-126`) | far crop 640 x 1152, mid crop 512 x 1408, wide L2 640 x 1152 (`ICFG:25-32,96-119`); `input_0..2`, calibration of the wide view only, slot 2 (`V5/model.py:128-140`) |
| Structure | YOLOv4-tiny + `ModifiedBiFPNWithAlignedInputs` (192 ch, default neck, `xtorch_common/.../camera_backbone_config.py:57-58`) -> per-stride `ConvBnAct2d(192 -> 64, 1x1, relu6)` (`CAMB:78-88`) | same, but three views fused inside the backbone at L0 strides 8, 16, 32 (`MFY:282-285`) with view offsets (`MFY:71-81`) |
| Stride used by the head | `OutputStride(32)` relative to the L1 WIDE view (`TC:163-164,234-237`; `INP:203-210`) | `OutputStride(32)` relative to FAR_CROP = L0 (`SDT:305`); "stride 32 with a trifocal backbone is effectively stride 8 with respect to the L2Wide view" (`CAMN:68-75`) |
| STRIDE_16 output | requested by the release config but not by the 1v5r tasks; pruned at finalize (`CBK:218-257`) (inference: SD requires only stride 32) | same; stride 8/16 trifocal maps cover only the far/mid crops because padding is off (`CAMB:165-188`; `RT/:706-712`) |
| Output | `CameraBackboneOutput(image_features={STRIDE_32: (T,)}, camera_model=CylindricalCameraModel)` (`CAMN:306-353`) | same |
| 1v5r shape | [B, 64, 40, 72] (derivation: 1280/32, 2304/32) | [B, 64, 80, 144] (derivation: 640/8, 1152/8; inference that the fused STRIDE_32 map has wide-L2 geometry, supported by `CAMN:69-75` and the pad comment `CAMB:177`) |
| Camera model | `CylindricalCameraModel`, `image_size` = network input size (`CAMN:287-292`) | same, built from the **reference view** (wide L2, `INP:119`; `CAMN:156,264-292`), `image_size` = 640 x 1152 |
| Value range | ReLU6 output [0, 6] (ONNX tensor is the `Clip` of `_net.2`, `MM/configs/model/layer_name_sub_mappings.py:149-153`) | same |
| Invalid samples | if the FC1 view is invalid, the sample's features are zeroed (`CAMN:355-367`) | if **any** of the three views is invalid, the whole sample is zeroed (`CAMN:361-364`) |
| Params | ~16-17 M (YOLOv4-tiny + BiFPN; `../design_study/encoders/README.md` §1.1, derivation there); final 1x1 conv 192·64 + 2·64 = 12,416 per kept stride | trifocal topology not counted |
| Cost | ~52 GMAC per image (encoders §1.1, derivation) | not derived |
| Order in head | `CameraOrder` (TV before FC1) is built for two cameras and then cut to FC1 by `restrict_to_single_camera` (`TC:460-484`; `V5/model.py:386`) | same |

Failure modes:
- Trifocal: the head normalises image coordinates with the wide-L2 image size (`DCA:287-288`). This is only consistent for a map that spans the whole wide view (STRIDE_32). Sampling a cropped stride-8/16 map (as DC-E-02 proposes) would sample the wrong region unless `pad_trifocal_feature_maps=True` (candidate **1V-C4**).
- Mono and trifocal see the FC1 at different angular resolutions: about 1.55° per cell (mono) vs 0.78° (trifocal) (derivation in `05` §1.1). Results do not transfer between the two variants.
- `CalibEmbedder` receives `[fu, fv]/1000` in L1 pixels (mono) or L2 pixels (trifocal), a factor 2 apart (inference from the reference views). Calibration embeddings are therefore not interchangeable between mono and trifocal checkpoints.

## 2. Radar point input and voxeliser (`RadarPypillarsVoxelizer`)

| Item | Value |
|---|---|
| Purpose | Turn the accumulated 5-radar point cloud into a fixed-size voxel tensor (static shapes for QNN) |
| Which encoder | **DeepRadarNet** (`DeepRadarNetEncoder`, `DRE:165-193`). The legacy `NvRadarNet` (`MM/components/radar/nvradarnet.py`) is not used by `RadarBevEncoder` (`MME:253-262`) |
| Loaded point features | `RADAR_FEATURES_TO_LOAD = (radial_velocity_over_ground, rcs, delta_t, device_role, device_model)` (`ADEF:62-68`); xyz in front. Loader keeps at most 100,000 points (`ADEF:35`; F-59) |
| Where it runs | Training/torch eval: inside the encoder (`DPE:170-174`). Convert/QNN: `use_voxelizer=False` (`RT/:1386`), the voxels are inputs `radar_voxel_feat_enc`, `radar_voxel_coords` (`V5/model.py:84`; `MM/configs/model/layer_name_sub_mappings.py:326-329`; `MM/configs/model/release_temporal/definitions.py:85-88`) |
| Grid | voxel = layout res x `RADAR_FULL_RES` scale 0.5 = 0.5 m (`DRE:138-141`; `INP:157-158`); grid = 2 x layout cells = 576 x 192 (`DRE:155`); in-grid test on xy only (`PPV:428-441`) |
| Scans kept (k) | `RADAR_ACCUMULATION_FRAMES_PER_SENSOR` = 6, held per instance in `_accumulation_num_frames`; the workbench capture can set it per run (`--radar-frames-per-sensor`, decision 0008) and records it in `manifest.source.radar_accumulation` |
| Point validity | not NaN; at most the 6 newest scans per sensor after a latency cut (`delta_t <= latency`, Gen5 -0.08 s, Gen7 -0.01 s); `|v_r_og| <= 50` m/s; `delta_t` in [-0.6, 0] s (`RPV:161-235`; `ADEF:78-79,93-96`) |
| Per-point features (10) | `x_rel, y_rel, x, y, z, r, n_points, v_r_og, rcs, delta_t` (`RPV:41-58`; `PPV:364-392`); `xy_rel = pillar_centre - point` (`PPV:374-375`), `r = ||(x, y)||` from the ego origin (`PPV:378`), `n_points` = all points in the pillar (`PPV:349-362`) |
| Normalisation | min-max to [0, 1] with clip, only for non-all-zero point slots (`RPV:258-296`); ranges in `05` §4.2 |
| Voxel selection | points ranked by `delta_t` (newest first, `RPV:154-158`); pillars ordered by their newest point; at most 10 points per pillar, 10,000 pillars (`DRE:81-82`; `RPV:38`; `PPV:42-149`) |
| Output | `VoxelizedPointCloud(voxel_features_enc [B, 100, 100, 100], voxel_coords [B, 10000, 2])` (`PPV:316-330,535-541`); coords are `[x_idx, y_idx]` |
| Params | 0 |

Failure modes:
- The sensor generation falls back to 7 whenever the cloud has 0 or more than 1 distinct generation, contrary to the comment "fall back to 0" (`RPV:183-189`). A mixed cloud with Gen5 points therefore gets the 10 ms instead of the 80 ms latency cut (candidate **1V-C2**).
- Unused voxel slots keep coordinates (0, 0) (`PPV:80-81`). See section 3 for the consequence.
- Every point is filtered in Python per sensor with `torch.unique`/`topk` (`RPV:206-220`). This is host-side work in torch evaluation; it is not part of the QNN graph.

## 3. Pillar scatter (`EfficientPillarsScatter` / `EfficientPillarEncoder`)

| Item | Value |
|---|---|
| Location | `EPS:220-479` (encoder), `EPS:483-508` (`scatter_3d`), `EPS:511-584`; built at `DPE:96-103` |
| Config | `EfficientPillarEncoderConfig(out_channels=32, num_layer=2, qat=True, mape=False)` (defaults `EPS:41-47`; `DRE:156-159`) |
| Math | per point $h = \mathrm{ReLU6}(\mathrm{BN}(W_2\,\mathrm{ReLU6}(\mathrm{BN}(W_1 p + b_1)) + b_2))$, $W_1\in\mathbb{R}^{32\times10}$, $W_2\in\mathbb{R}^{32\times32}$ (`EPS:270-281`); pillar feature $= \max_{j\le10} h_j$ by a pairwise tree (`EPS:297-334,472`) |
| Train vs eval | training reshapes all points into one conv; eval runs the MLP per point slot "to run efficiently on qualcomm htp" (`EPS:358-438,466-469`); QAT fake-quant on the input in training (`EPS:451-453`) |
| Output | canvas [B, 576, 192, 32] (`EPS:496-506`), permuted to [B, 32, 576, 192] (`DPE:182`); empty cells stay 0 |
| Params | 10·32+32 + 64 + 32·32+32 + 64 = **1,536** (derivation; BN as 2·32 each) |

Failure modes:
- Unused voxel slots have zero features and coordinates (0, 0). The MLP maps the zero vector to a generally non-zero $h_0$, and `scatter_3d` writes $h_0$ for every unused slot into cell (0, 0). That cell is the corner x = -96 m, y = -48 m. A real pillar in that cell can also be overwritten, because the scatter has duplicate indices (candidate **1V-C1**; low impact, the corner is far from typical objects).

## 4. Radar backbone (`LH5ResNet`, DRO_RELEASE)

| Item | Value |
|---|---|
| Location | `LH5:133-217`; config `LH5:84-95` |
| Config | stem 32 ch ReLU6; stages `(4, 5, 4, 3)` bottleneck blocks, bottleneck widths `(32, 32, 64, 128)`, expansion 4, ReLU6, maxpool downsampling, `qat=True` (`LH5:84-95,178-187`; `RT/:1387`) |
| Outputs | `[stem, stage2, stage3, stage4, stage5]` (`out_indices=(0,1,2,3)` `LH5:55,210-217`), channels (32, 128, 128, 256, 512) = FPN `in_channels` (`FPN:218-227`) |
| Shapes | [B,32,576,192], [B,128,288,96], [B,128,144,48], [B,256,72,24], [B,512,36,12] (derivation from FPN stride 2^(level-1), `FPN:27-38`, and the doubling assertion `FPN:414-426`) |
| Params / cost | ~1.4 M; ~5.6 GMAC per sample (derivation in `../design_study/encoders/README.md` §1.1) |

## 5. Radar neck (`LH5NetFPNLike`) and output selection

| Item | Value |
|---|---|
| Location | `FPN:261-457`; DRO_RELEASE config `FPN:218-227`; ID mapping `MME:323-341` |
| Structure | top-down FPN: lateral `1x1 Conv+BN+ReLU6` (`FPN:41-86`), top-down `bilinear x2 (align_corners=True) + 1x1 Conv+BN+ReLU6` (`FPN:89-168`), sum + ReLU6 (`FPN:374-390`) |
| Output channels | fpn_1..fpn_5 = (32, 64, 64, 32, 64); only fpn_1..fpn_4 are returned, keyed by stride 1, 2, 4, 8 (`FPN:332-334,448-449`) |
| ID mapping | stride 1 `RADAR_FULL_RES`, 2 `RADAR_HALF_RES`, 4 `RADAR_QUARTER_RES`, 8 `RADAR_EIGHTH_RES` (`MME:336-341`) |
| Crop | `crop_feature_map_from_level=1` (`V5/model.py:239`) against the occupancy mid-range layout (`RT/:1394-1405`): lateral crop only for fpn_1, top-down crop only after fpn_2 is stored (`FPN:337-356,439-455`). So `RADAR_HALF_RES` keeps the full 288 x 96 extent and only `RADAR_FULL_RES` is cropped. The release default level 2 (`RT/:1396`) would have cropped HALF to the occupancy window |
| Used by 1v5r head | `RADAR_HALF_RES` [B, 64, 288, 96] at 1 m (`V5/model.py:238`); exported as `radar_encoder_output` (`MM/configs/model/layer_name_sub_mappings.py:339-341`; `V5/model.py:85,96`) |
| Invalid radar sample | all output maps multiplied by the validity mask (`MME:343-362,385-392`) |
| Params | ~0.07 M (encoders §1.1, derivation) |

Failure modes:
- fpn_1 (`RADAR_FULL_RES`) and fpn_3/fpn_4 are computed in torch training although the SD-only 1v5r model consumes only HALF; the exported graph keeps only the mapped output (inference: dead nodes are pruned at export) (part of candidate **1V-C9**).
- A radar sample marked invalid gives all-zero maps, the same input as radar dropout, but without the GT filtering of section 10 (candidate **1V-C7**).

## 6. `CalibEmbedder` (C = 256)

| Item | Value |
|---|---|
| Location | `SD/head.py:748-770`; one instance (`SD/head.py:168`) |
| Input | `cone` [B, 14] = `[fu, fv]/1000` + flattened 3x4 camera-to-vehicle extrinsics (`SD/head.py:384-390`) |
| Math | $e = \mathrm{LN}(\mathrm{ReLU}(W_2\,\mathrm{ReLU}(W_1 c+b_1)+b_2))$, $W_1\in\mathbb{R}^{128\times14}$, $W_2\in\mathbb{R}^{256\times128}$ |
| Output | `e_cam` [B, 256] |
| Params | 14·128+128 + 128·256+256 + 2·256 = **35,456** |
| QNN | 16-bit (`regex:/model/sparse_detection/_cam_calib_embedder.*`, `QD:168`) |
| Failure modes | As GT (doc 03 §4): no principal point, unnormalised translation; with a fixed rig `e_cam` is nearly constant (inference) |

## 7. `CameraEmbedder`

| Item | Value |
|---|---|
| Location | `SD/head.py:773-792`; bound with `partial(..., calibration_embed=e_cam)` (`SD/head.py:398`) |
| Applied | after `grid_sample`, on [B, 64, 1, N_t] (`DCA:687-701`) |
| Math | $s_c = \mathrm{ReLU6}(W_c f + e_{cam})$, $W_c\in\mathbb{R}^{256\times64}$, no bias |
| Params | 64·256 = **16,384** |
| Failure modes | F-10: $f = 0$ gives $s_c = \mathrm{ReLU6}(e_{cam})$. For 1v5r this hits every query outside the ±55.8° FC1 sector, roughly 39% of the BEV area and 69% of the azimuth (derivation, `05` §6.1) |

## 8. Radar embedder (64) and post-sampling projector (64 -> 256)

| Item | Value |
|---|---|
| Location | `SD/head.py:169-176` (build), `SD/head.py:481-485` (use), `DCA:687-701` (projector applied after sampling) |
| Config | `radar_embed_dim=64` (`V5/model.py:379`; field `PAR:208`), `radar_in_channels=64` (`TC:331,410`) |
| Embedder | `ConvBnAct2d(64 -> 64, 1x1, ReLU6)` on the full map **before** sampling: $F' = \mathrm{ReLU6}(\mathrm{BN}(W_1F))$ |
| Projector | `nn.Conv2d(64 -> 256, 1x1, bias)` on the sampled [B, 64, 1, N_t] **after** sampling: $s_r = W_2\,\mathcal{B}(F', \bar y, \bar x) + b_2$ (`SD/head.py:172-176`) |
| Shapes | [B,64,288,96] -> [B,64,288,96]; sample [B,64,1,N_t] -> [B,256,1,N_t] |
| Params | embedder 4,096 + 128 BN = **4,224** (inference: `ConvBnAct2d` without conv bias, as in GT doc §6); projector 64·256+256 = **16,640** |
| Cost | map embed 288·96·64·64 = 113 MMAC; projector 480·64·256 = 7.9 MMAC per layer (derivation, DC-R-02) |
| Value range | $F'\in[0,6]$; $s_r$ unbounded (linear, may be negative) |
| Failure modes | Outside the detection range bilinear zero padding gives $s_r = b_2$, a constant bias rather than 0 (mild F-10 analogue; the BEV range equals the radar map extent, so this only happens for sampling points pushed outside the range by the offset predictor). A dropped radar map gives $F' = \mathrm{ReLU6}(\mathrm{BN}(0))$, a spatially constant map, so $s_r$ is a constant and not 0 (inference) |

## 9. Lidar embedder (dead in 1v5r)

`ConvBnAct2d(64 -> 256)` is built unconditionally (`SD/head.py:177`) but never called, because `lidar_data_id=None` (`SDT:245,308`). It holds 16,384 + 512 = 16,896 unused parameters (candidate **1V-C9**, F-15 analogue).

## 10. `ModalityDropout` (radar only) and GT filtering

| Item | Value |
|---|---|
| Location | `SD/head.py:829-1006`; called `SD/head.py:558`; GT filter `SD/head.py:560-566,795-826`; again in the loss `SD/loss.py:86-94` |
| Config | p = 0.1, `droppable_modality_indices=(1,)` (radar only), `filter_gt_to_camera_fov_on_radar_dropout=True` (`V5/model.py:380-384`); steady for 11 calls (`TC:443-445`) |
| Rule | every 11 calls: $u_b\sim U(0,1)$, drop radar for sample $b$ iff $u_b \ge 0.9$ and $u_b \ne \min u$ (`SD/head.py:927-946`) |
| Effect | `torch.where(radar_dropout, 0, radar_map)` before the radar embedder, the aux head and the radar queries (`SD/head.py:439-441`) |
| GT filter | for dropped samples keep only boxes with `camera_visibility_mask`, which is the FC1 visibility (with occlusion) computed in the data converter (`SD/data_converter.py:118-150`) |
| Guard | the radar head is skipped only if **all** samples are dropped (`SD/head.py:446,451`), which never happens for B ≥ 2 (F-56) |
| Inference | drops nothing (`drop_*_in_inference` all False, `PAR:138-140`) |
| Other dropout | `training_config.modality_dropout_params` (camera 0.1, radar 0.1) in the trifocal release config (`RT/:725-727`) feeds `CameraRadarBevAggregator` (`MME:192-221`), which is off for SD-only 1v5r (`SDT:201`); inert here (inference) |
| Params | 0 |
| Failure modes | F-56 (radar queries and aux loss from zeroed maps for dropped samples), F-57 (B = 1 never drops), the steady counter is per process (GT doc §7). The cached flags [B,1,1,1] are reused for 11 calls even if the batch size changes (candidate **1V-C8**, inference) |

## 11. Radar auxiliary head (`BevAuxiliaryHead`)

| Item | Value |
|---|---|
| Location | `SD/bev_auxiliary_head.py:29-106`; built `SD/head.py:180-182,217-239`; grid `SD/task.py:543-555`; loss `SD/task.py:657-663`, `SD/loss.py:146-152` |
| Config | `BevAuxiliaryHeadParams(enabled=True, in_channels=64, num_classes=11, num_proposals=32, min_l1_distance_meters=8.0)` (`TC:179,396-405`; `PAR:251-269`); `radar_head_grid_downsample_factor=2` (`TC:295`) |
| Grid | 1 m layout x 2 = 2 m cells: 144 x 48 (derivation, `SD/task.py:551-555`). The `TC:289-295` comment says "native 2 m quarter-res" and "~128x48"; 1v5r feeds the 1 m HALF map and the grid is 144 x 48 (CF-R-5) |
| Structure | `Conv2d(64,64,3x3)+ReLU` -> `nn.Upsample(size=(144,48), bilinear)` (`SD/bev_auxiliary_head.py:57-61`), i.e. a 2x bilinear **down**-sample for 1v5r; `BevBox3dHead`: `ConvBnAct2d(64,64,3x3,relu6)` + 1x1 heads objectness 1, Δcentre 2, Δfront 2, z 1, width 1, height 1, labels 11 (`MM/tasks/box3d/head.py:180-189`) |
| Decoding | sigmoid objectness -> `HeatmapNms` (MaxPool kernel 2·int(8/2)+1 = 9, `TC:400-404`) top-32 -> centre = cell top-left + Δcentre, normalised to [0,1] per axis and back for quantisation (`MM/tasks/box3d/head.py:94-113`) |
| Output (train/eval) | `SimpleBevBox3d` maps [B, ·, 144, 48]; decoded centres [B, 32, 3] m, objectness [B, 32, 1] |
| Inference | the head output is dropped to avoid extra ONNX outputs; the radar queries still flow (`SD/head.py:487-490`) |
| QNN | 16-bit for `_radar_head/.*`; Sigmoid and MaxPool pinned to [0, 1] at 16 bit so the NMS equality test compares equal encodings (`QD:106-115`) |
| Params | upsampler 36,928 + adapter 36,992 + heads 64·19+19 = 1,235 -> **~75.2 k** (derivation) |
| Failure modes | loss not masked for radar-dropped samples (CF-R-4, `SD/loss.py:147-152`); proposals on zeroed maps enter the query pool (F-56); the head runs at 2 m while the decoder samples 1 m |

## 12. Radar query extraction (`_extract_radar_queries`)

| Item | Value |
|---|---|
| Location | `SD/head.py:241-319`; called `SD/head.py:453-473` (train: decode under `no_grad`, `:459-460`) |
| Config | `use_radar_queries=True` (`V5/model.py:378`), `num_radar_queries=32`, `radar_query_score_threshold=0.01` (a buffer, 16-bit param override `QD:125-127`), `radar_query_roi_pooling=False` (`PAR:211-215`) |
| Math | $k=\min(32, 32)=32$; top-k by objectness (`:283-285`); no padding needed; proposals with score < 0.01 are moved to the origin (0, 0, 0) (`:299-304`) |
| Output | `RadarQueryProposals(ref_points [B,32,3] m, features [B,32,0], scores [B,32])` (`:316-319`) |
| Gradient | none (proposals only set positions, `:455-460`) |
| Params | 0 |
| Failure modes | Proposals below the threshold all collapse onto the ego origin. They become identical queries at normalised (1/3, 1/2, 1/2) (derivation), where the FC1 projection is invalid (camera leak) and the radar map holds the ego-vehicle region. F-56 for dropped samples |

## 13. Camera focal head (`FocalHead`)

| Item | Value |
|---|---|
| Location | `SD/camera_head.py:59-143`; built `SD/head.py:161-163`; run only when not in inference (`SD/head.py:403-419`) |
| Config | `FocalHeadParams(in_channels=64, embed_dim=256, num_classes=11, num_groups=32)` (`TC:386-394`); one head after `restrict_to_single_camera` (`TC:474-476`) |
| Structure | cls: `Conv3x3(64->256)` + `GroupDynamicTanh` + ReLU6 -> `cls 1x1 (11)`, `centerness 1x1 (1)`; reg: same trunk -> `ltrb 1x1 (4)`, `center2d 1x1 (2)`; prior bias 0.01 (`SD/camera_head.py:66-90`) |
| Input | FC1 STRIDE_32 map + grid-centre anchors (`SD/head.py:411-416`) |
| Output | class logits [B,1,H,W,11], centerness [B,1,H,W,1], boxes [B,1,H,W,4] (cxcywh, normalised), centres [B,1,H,W,2]; H x W = 40 x 72 (mono) or 80 x 144 (trifocal) |
| Loss stride | 32 (mono) / 16 (trifocal), relative to the L1 WIDE label view (`TC:226-233`; `QD:25`; derivation) |
| Params | 2·(64·9·256+256) + 256·11+11 + 257 + 4·256+4 + 2·256+2 + GroupDynamicTanh ≈ **0.30 M** (derivation; GroupDynamicTanh not counted exactly) |
| Failure modes | Training-only, not exported. It shapes the FC1 features directly (GT has no such head) |

## 14. `FusionHead` (container)

| Item | Value |
|---|---|
| Location | `FH:662-1166` |
| Differences to GT | C = 256, Q = 256, TR = 192, `use_radar_queries=True` creates `_radar_feature_projector` and `_query_type_embed_radar` (`FH:747-752`), `predict_subclasses=True` (`FH:680-683`) |
| Batch-size source | radar map first, since there is no lidar (`FH:913-919`) |
| Outputs | `FusionHeadOutput` 4-tuples of [B, 480, ·] (inference), `track_indices` [B, 480] |

## 15. Query initialisation: radar + learned

| Item | Value |
|---|---|
| Location | learned `FH:715-721,922-929`; radar `FH:754-816,931-943`; prepend `FH:818-845` |
| Learned | `_reference_points` [256, 3] U[0,1), unconstrained (F-14); pos = `_query_embedder(ref)` + `_query_type_embed_learned` (zero init); content zeros |
| Radar | ref normalised $(p - r_{min})\odot r_{range}^{-1}$ and **clamped** to [0, 1] (`FH:781-782`); pos = same `_query_embedder` + `_query_type_embed_radar` (init 1e-6·randn so the ONNX simplifier keeps the Add, `FH:749-752`); content zeros (no ROI pooling, `FH:787-791`) |
| Order | `[radar 32 | learned 256]` (`FH:841-845`), then DN in front (`FH:975-976`) and memory at the end (`FH:1327-1332`) |
| Params | query embedder 3·256+256 + 256·256+256 + 2·256 = **67,328**; refs 768; learned type 256; radar type 256; radar feature projector 64·256+256 = 16,640 (**dead**, ROI pooling off, candidate **1V-C9**) |
| QNN | `_query_embedder/.*` 16-bit float (`QD:68`); radar path Add/Clip/Mul/Sub 16-bit (`QD:116-119`) |

## 16. Temporal prediction and alignment (TR = 192)

As GT (doc 03 §10), with M = 192: memory refs [B,192,3] m are ego-compensated and propagated with constant velocity (`FH:1525-1588`), re-embedded **without clamp** and without a type embedding (`FH:1322-1323`), and appended after the radar + learned (+ DN) tokens (`FH:1327-1332`). `memory_num_frames=1`, so there is no separate K/V memory (`FH:1334-1339`). 16-bit: `_temp_prediction/.*` and the memory-state inputs (`QD:47-52`).

## 17. `TransformerDecoderLayer` and `TransformerDecoder`

| Item | Value |
|---|---|
| Location | `SD/transformer.py:38-228`, `:231-320` |
| Params source | C 256, 8 hybrid heads (32-d), dropouts 0.1, FFN 2048, 1 point, `compute_weights=False`, cameras 1, camera levels 1, radar levels 1, lidar levels 0 (`TC:424-433`; `V5/model.py:395`; `PAR:45-60`) |
| Order | post-norm, as GT (doc 03 §11) |
| Params per layer (trainable) | hybrid attention 3·8·256·32 + 256·256+256 = 262,400; PositionPredictor 771; output_proj 65,792; FFN 256·2048+2048 + 4,096 + 2048·256+256 = 1,054,976; 3 LN 1,536 -> **1.385 M**; x4 = **5.54 M** (derivation) |
| Frozen/dead per layer | `ReduceConv1x1` weight 256·512 = 131,072 (frozen); folded FFN params 526,336 (dead in training, as GT F-48) (derivation) |
| QNN | whole `_transformer_decoder/.*` at 16 bit (`QD:54`) |
| Failure modes | F-18 (FFN BatchNorm over DN and padded tokens), F-50 |

## 18. Hybrid self-attention

Same module as GT (doc 03 §12). Keys: [DN | R | Q | TR]. At inference there is no mask: full attention over 480 tokens. Head dimension 32 (GT 64). Params 262,400 per layer.

## 19. `MultiModalAndLevelDeformableAttention` (2 maps)

| Item | Value |
|---|---|
| Location | `DCA:469-614`; built `SD/transformer.py:65-77` (`bias=2.0`) |
| Sub-modules | `PositionPredictor` Linear(256 -> 3), bias U(-2, 2) m (`DCA:165-200`); `PositionProjector` (`DCA:298-361`); `ReduceConv1x1(256, 2)` (`DCA:529-532`); `output_proj` Linear 256 -> 256 (`DCA:534-536`) |
| Forward | `q+pos` -> point [B,1,N_t,3] -> FC1 grid + BEV grid [B,1,N_t,2] each -> FC1 sample [B,64,1,N_t] -> `CameraEmbedder` [B,256,1,N_t]; radar sample [B,64,1,N_t] -> projector [B,256,1,N_t] -> concat [B,512,1,N_t] -> fixed sum [B,256,1,N_t] -> [B,N_t,256] -> `output_proj`, dropout, + query (`DCA:579-613`) |
| Camera projection | cylindrical only, validity $z_c > 0.5$ m, out-of-range -> ±1.1 (`DCA:268-292`); details in `05` §5 |
| BEV projection | $\bar x = (x+96)/144 - 1$, $\bar y = (y+48)/48 - 1$, grid $(\bar y, \bar x)$ (`DCA:345-359`) |
| Params | PositionPredictor 771 + output_proj 65,792 per layer (in §17) |
| Failure modes | F-10 (large in 1v5r), F-12 (single point, unweighted sum of camera and radar), F-16 latent |

## 20. `ReduceConv1x1`

$\mathrm{out}_c = s_{c,c} + s_{r,c}$: a plain sum of the camera and radar contributions (`XT/nn/blocks/reduce_conv.py:59-71`). In [B, 512, 1, N_t], out [B, 256, 1, N_t]. 131,072 frozen weights. With F-10 the camera half of the sum is the constant $\mathrm{ReLU6}(e_{cam})$ for every out-of-FoV query.

## 21. `FFNN`

256 -> 2048 -> 256 with BatchNorm after the first linear and an internal residual, as GT (doc 03 §15). 1,054,976 trainable parameters per layer.

## 22. `PredictionHead` (K = 11)

| Item | Value |
|---|---|
| Location | `FH:1365-1485`; shared across layers |
| Outputs per layer | logits [B,N,11]; position $r + \mathrm{clip}(W h, \pm10)$ m [B,N,3] (`FH:1468`); log dims [B,N,3]; (sin, cos) [B,N,2]; lights [B,N,9]; velocity [B,N,2]; acceleration [B,N,2]; yaw rate [B,N,1] |
| Params | cls 2·(65,792 + 512) + 256·11+11 = 135,435; reg trunk 131,584; heads 257·22 = 5,654 -> **272,673** (derivation) |
| QNN | `_cls_head/.*` 16-bit; `_reg_branch/.*` and per-output MatMuls 16-bit float (`QD:55-66`) |
| Failure modes | F-13 (±10 m clip around the fixed anchor). For radar queries the anchor is data-dependent, which eases F-13 where radar sees the object |

## 23. Tracking scores and `TrackIdManager`

Scores = $\sigma(\max_{k<4}\ell_k)$ over the **parent** logits only, with 16-bit ReduceMax and Sigmoid via decorators (`FH:847-867,1091-1094`; `QD:82-83`). Init track ids are -1 for the R + Q = 288 new slots (`FH:1202-1214`). The tracker rules are the same as GT (0.35 / 0.25 / miss tolerance 4, `TC:421-423`; GT doc §19). `prioritise_tracks=False` (`TC:415`).

## 24. `MemoryManager`

Init zeros [B,192,256], [B,192,3], [B,192,2]; ids -1 (`SD/memory_manager.py:404-413`). Update: top-192 of 480 by parent score (`:462-463`), gather, detach (`:472-496`). TopK output 16-bit (`QD:84`). Failure modes: implicit eviction (F-32); decode top-256 vs memory top-192 (CF-2).

## 25. `InferenceBoxDecoder` with subclasses

| Item | Value |
|---|---|
| Location | `FH:545-604`; helpers `FH:126-272,411-486`; built `SD/head.py:208-213` |
| Config | `max_num_detections=256` (`TC:454`), `reorder_topk=False`, `num_memory_tokens=192` (unused without reorder), `predict_subclasses=True` |
| Score / label | score $\sigma(\max_{k<4}\ell_k)$; parent argmax, then for LargeVehicle and RidableVehicle replaced by the best child logit among their subclasses (`FH:148-158`); top-256 of 480 (`FH:161`) |
| Output | `TrackedBox3dInferenceDecoding` [B, 256, ·] (`FH:465-485`); labels offset reverted (`FH:258-259`) |
| AL output | logits sliced to the 4 parents (`FH:594-604`), entropy at `SD/head.py:640-642` |
| QNN | `_decoder/.*` 16-bit float; quaternion/dimension/centre/objectness/velocity outputs 16-bit (`QD:78-87`) |
| Failure modes | the task's torch savers keep 100 boxes (`TC:285`), the head emits 256 (CF-R-8); no NMS |

## 26. `QueryDenoising`

Same as GT (doc 03 §20): 10 groups, threshold 0.7, about 66% negatives (F-30). The DN refs are prepended before the radar block. The mask is built with `num_temporal_q=192` (`FH:733-743`). It treats the radar and learned tokens as one "query" block (inference; see `04`). For radar-dropped samples DN is built from the camera-filtered GT (`SD/head.py:561-566`).

---

## 27. Parameter summary (head side, trainable unless stated)

| Block | Params |
|---|---|
| CalibEmbedder | 35,456 |
| CameraEmbedder | 16,384 |
| Radar embedder (64) + projector (64 -> 256) | 4,224 + 16,640 |
| Lidar embedder (dead) | 16,896 |
| Query embedder + refs + 2 type embeds | 67,328 + 768 + 512 |
| Radar feature projector (dead) | 16,640 |
| 4 x decoder layer | ~5.54 M (+0.52 M frozen ReduceConv, +2.11 M dead folded FFN params) |
| PredictionHead (K = 11) | 272,673 |
| **Fusion side, live (exported)** | **~5.96 M** |
| Radar aux head (train/eval only) | ~75 k |
| FC1 focal head (train/eval only) | ~0.30 M |
| Radar encoder (scatter + ResNet + FPN) | ~1.5 M (encoders §1.1) |
| FC1 camera encoder | ~16-17 M (encoders §1.1) |

All head figures are derivations from layer shapes; nothing was read from a checkpoint.

## Candidate findings

Candidates awaiting central merge into `../ground_truth/11_findings.md` (not registered there). The numbering is provisional.

| ID | Category | Title | Evidence | Status |
|---|---|---|---|---|
| F-138 (1V-C1) | BUG (minor) | Unused voxel slots (coords (0,0), zero features) scatter the MLP response to the zero vector into BEV cell (0,0) (x = -96 m, y = -48 m) every frame; duplicate-index scatter can overwrite a real pillar there | `PPV:80-81`; `EPS:270-281,483-508` | Confirmed by reading; impact low (corner cell) |
| F-91 (1V-C2) | BUG (minor) | Radar generation falls back to 7 for empty or mixed-generation clouds although the comment says 0; a mixed Gen5 cloud gets the 10 ms instead of the 80 ms latency cut | `RPV:183-193`; `ADEF:93-96` | Confirmed by reading |
| F-139 (1V-C4) | CFG (latent) | Trifocal: only STRIDE_32 spans the full wide view; stride 8/16 maps are cropped (`pad_trifocal_feature_maps=False`), while the head normalises with the wide-L2 image size. Moving the head to stride 16 (DC-E-02) without enabling padding would sample the wrong image region | `RT/:706-712`; `CAMB:165-188`; `CAMN:68-75,287-292`; `DCA:287-288` | Mechanism by reading; fused-map geometry is an inference |
| F-62 (1V-C7) | CFG/ARCH | Invalid radar samples get all-zero radar maps (same input as radar dropout), but GT is not filtered to the camera FOV and the aux head still trains on them | `MME:343-362,385-392`; `SD/head.py:560-566`; `SD/loss.py:86-94,146-152` | Mechanism by reading; whether the loader ever marks radar invalid was not traced |
| Rejected (1V-C8) | BUG (latent) | Steady modality-dropout flags [B,1,1,1] are cached for 11 calls; a batch-size change inside the window breaks or misapplies `torch.where` | `SD/head.py:927-946,440-441` | Inference (depends on `drop_last`) |
| F-15 (1V-C9) | PERF | Dead or unused compute in 1v5r: `_lidar_embedder` (16.9 k params), `_radar_feature_projector` (16.6 k, ROI pooling off), and FPN levels FULL/QUARTER/EIGHTH computed in torch training although only HALF is consumed | `SD/head.py:177`; `FH:747-748`; `PAR:214`; `FPN:429-449`; `V5/model.py:85,238` | Confirmed (params); compute waste by reading |

## Corrections and refinements to earlier notes

| Earlier claim | Correction | Evidence |
|---|---|---|
| "1v5r FC1 sampled at stride 32 (40 x 72)" (encoders §1.1) | True for **mono**. Trifocal "stride 32" is relative to L0 and is effectively stride 8 of the 640 x 1152 wide-L2 view: an 80 x 144 map (derivation, inference on the fused-map geometry) | `CAMN:68-75`; `SDT:305`; `ICFG:32` |
| "How the trifocal views are combined into that map was not traced" (DC-R-05) | The views are fused inside the YOLO backbone at L0 strides 8, 16, 32 (`MFY:282-285`). STRIDE_32 has the wide-view geometry; only stride 8/16 would need padding | `MFY:71-81,282-285`; `CAMB:176-188` |
| Radar head grid "~128x48" (`TC:289-295` comment) | 144 x 48 for the 288 m x 96 m range at 2 m | `SD/task.py:551-555`; derivation |
| CF-R-10 "radar post-sampling projector outside the `_transformer_decoder/.*` regex" | The FC1 override set already relies on call-site scoping: `_cam_embedder` belongs to the head, yet its key sits under `_transformer_decoder/_layers../_cross_attn/`. By the same scoping the radar projector is most likely covered by `_transformer_decoder/.*`. The radar embedder and the radar map, which run in head scope, have no override and stay 8-bit (inference; verify on an exported graph) | `QD:54,155-158`; `SD/head.py:172-176,482`; `DCA:687-701` |
| Radar encoder "NVRadarNet or DeepRadarNet" | DeepRadarNet (`DeepRadarNetEncoder`); NvRadarNet is legacy and not reachable from `RadarBevEncoder` | `MME:253-262`; `DRE:165-193` |
