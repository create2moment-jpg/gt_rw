# Design study: sensor encoders (camera, lidar, radar) feeding the sparse head (DC-E-xx)

Part of the design study (`../README.md`). This file covers the **encoders that produce the feature maps the sparse detection and tracking head samples**: the camera backbones (TV, FC1), the lidar BEV encoders (PointPillars + UNet, and the DLE variant) and the radar BEV encoder (DRO + FPN). It compares what the two consumers use today with the encoders that suit each consumer best:

- **GT (offline, DYO ground truth):** best possible labels. No latency budget. Can use future frames, several sweeps, ensembles and TTA.
- **1v5r (online, FC1 + 5 radars):** QNN-quantised, latency-bound, static shapes.

Other records are linked, not repeated: head-side embedding and the out-of-view leak in `../fusion_decoder/README.md` (DC-F-02), BEV sampling levels (DC-F-07), radar representation and the radar embedder for 1v5r in `../1v5r/README.md` (DC-R-01, DC-R-02), and quantisation in DC-R-08. Descriptive references: `../../ground_truth/03_module_reference.md` §1-3 and `../../ground_truth/05_feature_extraction_and_sampling.md` §1-2. Bugs are in `../../ground_truth/11_findings.md` (F-xx). New candidate issues found here are listed in §5 without F-numbers.

**Status:** analysis only, written 2026-11-29 from read-only static reading of the reference project. Nothing was executed in the reference, trained, converted or profiled. Parameter and MAC counts are **(derivation)**: closed-form conv-weight arithmetic on the layer definitions cited, done outside the reference. "(inference)" marks reasoning that the code does not show directly, especially motivations. All expected effects are **hypotheses** until measured. `project/tmp/` is not a source of truth. The one exception is §4, which summarises the **owner's ongoing study** at `project/tmp/scripts_collection/_dev/_feature/foundation_model_camera_encoder_v2` and labels it as such.

## Path aliases

They follow the sibling files where they overlap.

| Alias | Path (relative to the reference root) |
|---|---|
| `MM/` | `xtorch_usecases/src/xtorch_usecases/multimodal/` |
| `SD/` | `MM/tasks/sparse_detection/` |
| `MME/` | `MM/components/multimodal_encoder.py` |
| `CAMB/` | `MM/components/camera/vision_multiview_camera_backbone.py` (`YoloEncoder`, `ResNetEncoder`, `CameraBackbone`) |
| `CAMN/` | `MM/components/camera/vision_multiview_network.py` (`VisionMultiviewEncoder`) |
| `CBC/` | `xtorch_common/src/xtorch_common/config/camera_backbone_config.py` |
| `CBK/` | `MM/configs/camera_backbone.py` |
| `YOLO/` | `xtorch/src/xtorch/nn/backbones/image/yolo_v4_tiny/yolo_v4_tiny.py` |
| `YBLK/` | `xtorch/src/xtorch/nn/backbones/image/yolo_v4_tiny/yolo_v4_tiny_block.py` |
| `MFY/` | `xtorch_common/src/xtorch_common/training/multifocal_yolo_v4_tiny_network.py` |
| `LDEF/` | `MM/components/lidar/definitions.py` |
| `LENC/` | `MM/components/lidar/lidar_encoder.py` |
| `LUNET/` | `MM/components/lidar/lidar_unet.py` |
| `DLE/` | `MM/components/lidar/deep_lidar_encoder.py` |
| `LPV/` | `MM/components/lidar/nn/voxelizers/lidar_pypillars_voxelizer.py` |
| `PPV/` | `xtorch/src/xtorch/nn/encoders/voxelizers/pointpillars_voxelizer.py` |
| `DRE/` | `MM/components/radar/deep_radar_encoder.py` |
| `RPV/` | `MM/components/radar/nn/voxelizers/radar_pypillars_voxelizer.py` |
| `DPE/` | `MM/components/pointcloud/nn/encoders/deep_pointcloud_encoder.py` |
| `EPS/` | `MM/components/pointcloud/nn/encoders/efficient_pillar_scatter.py` |
| `LH5/` | `MM/components/pointcloud/nn/backbones/lh5_resnet.py` |
| `FPN/` | `MM/components/pointcloud/nn/encoders/lh5_fpn.py` |
| `ADEF/` | `xtorch_common/src/xtorch_common/datasets/alliance/definitions.py` |
| `LCFG/` | `xtorch_common/src/xtorch_common/datasets/loomy/config/input.py` |
| `ICFG/` | `xtorch_common/src/xtorch_common/config/input_configs.py` |
| `RCFG/` | `xtorch_common/src/xtorch_common/config/radar/definitions.py` |
| `INP/` | `xcontract/src/xcontract/data/definitions/inputs.py` |
| `GT/` | `MM/configs/model/sparse_detection_temporal_ground_truth/model.py` |
| `RT/` | `MM/configs/model/release_temporal/model.py` |
| `SDT/` | `MM/configs/model/sparse_detection_temporal/model.py` |
| `TC/` | `MM/configs/model/sparse_detection_temporal/task_config.py` |
| `S1/` | `MM/configs/model/sparse_detection_temporal_1v5r/model.py` |
| `R1/` | `MM/configs/model/release_temporal_1v5r/model.py` |
| `TRC/` | `MM/configs/train.py` |
| `GEO/` | `MM/configs/geometry.py` |

---

## 0. Summary

- **Encoders the head consumes.**
  - GT: two YOLOv4-tiny + BiFPN camera encoders (one shared by the 4 TV cameras, one for FC1), cut to 64 channels at stride 16 (TV) and stride 8 (FC1).
  - GT: a dense PointPillars + 2D UNet lidar encoder on a **0.125 m** pillar grid (2304 x 768), returning strides 4 and 32 at 64 channels.
  - 1v5r: one YOLOv4-tiny FC1 encoder sampled at **stride 32**, plus a DRO pillar ResNet + FPN radar encoder (QAT) on 0.5 m pillars, sampled at 1 m.
  - Radar is only used in GT `_5v5r1l`.
  - DLE (FastPillars-style DeepLidarEncoder) is only used by the FC1 + Innoviz GT variant.
- **Where the compute goes (derivation).**
  - The GT lidar UNet is about **47 M parameters** and about **1.4 TMAC per sample and frame**. 0.2 TMAC of that is a 3-conv stem at full 0.125 m resolution, and about 0.14 TMAC is a stride-2 decoder level whose output is thrown away.
  - The GT cameras are about **33 M parameters** and about **0.22 TMAC** for 5 images.
  - Most of the lidar compute runs on empty cells (inference).
- **The weakest encoder links for GT (hypotheses).**
  - Camera: a light YOLOv4-tiny that receives no direct 2D supervision in GT (focal heads off).
  - Camera: possibly no pretrained initialisation at all. The init paths are `None` unless an AzureML environment variable is set (`TRC/:67-93`).
  - Lidar: **a single sweep**. `delta_t` is normalised to ±0.1 s and no accumulation was found in the loader.
  - Lidar: pillars with one z layer (height detail lost), dense convolution, no pretraining.
  - Radar (5v5r1l): the window is past-only and the freshest 80 ms are removed by an online latency rule.
- **Top recommendation for GT.** These five changes are the expected largest gains, as hypotheses and in this order:
  1. Multi-sweep lidar with past **and future** sweeps.
  2. A foundation camera backbone. The owner's DINOv3 ConvNeXt study is the vehicle for this. Use it with 2D auxiliary supervision and wider camera channels.
  3. A sparse voxel or point-transformer lidar backbone with real height resolution, if a new dependency is acceptable. Otherwise a multi-z pillar UNet.
  4. Self-supervised lidar and camera pretraining on the 95% unlabelled fleet data.
  5. TTA and model ensembling.
- **Top recommendation for 1v5r.** Keep YOLOv4-tiny (ReLU6, QNN-proven) and DRO radar, and change three things:
  1. Sample FC1 at **stride 16**, alone or together with stride 32. BiFPN already computes stride 16, and finalize prunes the 1x1 output conv.
  2. Distil from the GT foundation camera encoder.
  3. Enrich the radar pillar features (SNR if available, sensor or azimuth context), and measure half- vs quarter-resolution radar and two radar levels (DC-R-01).

---

## 1. Inventory

### 1.1 Encoders actually used

| | **TV camera (GT)** | **FC1 camera (GT)** | **FC1 camera (1v5r)** | **Lidar REF_LIDAR (GT default)** | **Lidar DLE (GT `_fc1_innoviz_dle`)** | **Radar (1v5r; GT `_5v5r1l`)** |
|---|---|---|---|---|---|---|
| Wrapper | `CameraMultiviewEncoder` (`MME/:78-125`, built `MME/:704-725`) | same, separate instance | same | `LidarBevEncoder` (`MME/:456-556`, built `MME/:778-784`) | `LidarBevEncoder` -> `DeepLidarEncoder` (`MME/:482-494`) | `RadarBevEncoder` (`MME/:229-453`, built `MME/:762-776`) |
| Architecture | `YoloEncoder` (`CAMB/:45-168`): `MultiFocalYoloV4Tiny` (`MFY/:43-207`) = YOLOv4-tiny (`YOLO/:204-412`) + `ModifiedBiFPNWithAlignedInputs` (5 levels, 192 ch, `MFY/:115-132`; `CBC/:57-58`) + 1x1 `ConvBnAct2d(192->64)` per requested stride (`CAMB/:78-88`) | same (MONOFOCAL topology, `CBC/:54`; `YOLO/:121-129`) | same; trifocal variant uses `FC1_TRIFOCAL_BACKBONE_PARAMETERS` (`YOLO/:159-167`; `CBK/:84-106`) | `PointPillarsVoxelizer` (VFE + MAPE, `PPV/:293-396`) -> `LidarUNet` (`LUNET/:26-163`), no bridge, no BiFPN (`LENC/:76-99`) | `LidarPypillarsVoxelizer` (`LPV/`) -> `EfficientPillarsScatter` with MAPE (`EPS/`) -> `LH5ResNet` (6,6,3,1) bottleneck blocks (64,128,256,384) x4 -> `LH5NetFPNLike` all 64 ch (`DLE/:128-154`), "config from FastPillars" (`DLE/:128`) | `DeepRadarNetEncoder` (`DRE/:165-193`) = `RadarPypillarsVoxelizer` (`RPV/`) -> `EfficientPillarsScatter` (32 ch) -> `LH5ResNet` DRO_RELEASE (4,5,4,3), bottleneck (32,32,64,128) x4 (`LH5/:84-95`) -> FPN out (32,64,64,32,64) (`FPN/:218-227`) |
| Input representation | YUV420 -> `space_to_depth` (Y x4, UV x2) = **24 ch at stride 4** directly (`YOLO/:380-386`, `:295`) | same | same | Points (x, y, z, intensity, delta_t), up to 460,800 points (`ADEF/:32`), Velodyne stream `LIDAR_VELODYNE_EMC` (`LCFG/:474-484`). 10-d point feature: xyz, i, dt, offset to pillar mean (3), offset to pillar centre (2), normalised to [-1, 1] (`PPV/:145-192,283`) | 9 pillar features per point: x_rel, y_rel, x, y, z, range, n_points, intensity, delta_t (`LPV/:36-52`), up to 10 points per pillar sorted by **intensity**, cap 80,000 pillars (`LPV/:33,63`; `DLE/:187-195`) | 10 features per point: x_rel, y_rel, x, y, z, range, n_points, v_r over ground, RCS, delta_t (`RPV/:41-58`), up to 10 points per pillar sorted by delta_t, cap 10,000 pillars (`DRE/:81-82`; `RPV/:38,158`). Loaded: v_r, RCS, delta_t, sensor id, generation (`ADEF/:62-68`). **No SNR** |
| Image / grid size | 1536 x 1536 (`ICFG/:34`; loader `LCFG/:72`) | 1280 x 2304 (`ICFG/:23`; `LCFG/:107`) | same (monofocal); trifocal crops 640x1152 / 512x1408 / 640x1152 (`ICFG/:25-32`) | 2304 x 768 pillars at 0.125 m, one z layer [-5, 5] m (`GEO/:124-131`; `LDEF/:61-62,102-122`) | Innoviz layout x [0, 296], y [-48, 48] at **0.25 m** = 1184 x 384 (`GT/:589-596`; `GEO/:133-140`) | 1v5r: 1 m layout -> 0.5 m pillars, 576 x 192 (`DRE/:138-155`; `GEO/:49-56`). 5v5r1l: 0.5 m layout -> 0.25 m pillars, 1152 x 384 (`GT/:421-430`) |
| Strides / map consumed | s16 -> **96 x 96** per camera (derivation) | s8 -> **160 x 288** (derivation) | s32 -> **40 x 72** (`TC/:163-164` default (32, 32); release FC1 encodes {16, 32} `RT/:1674-1676`, s16 pruned at finalize `CBK/:218-257`) | s4 (0.5 m, 576 x 192) + s32 (4 m, 72 x 24) (`GT/:406-419`) | s2 (0.5 m, 592 x 192) + s8 (2 m, 148 x 48) (`GT/:598-606`) (derivation) | 1v5r `RADAR_HALF_RES` = 1 m, 288 x 96 (`S1/:238`); 5v5r1l `RADAR_QUARTER_RES` = 1 m, 288 x 96 (`GT/:294`) |
| Channels to head | 64 (`GT/:273`) | 64 (`GT/:280`) | 64 | 64 (`GT/:407`) | 64 (`LDEF/:63`; FPN out 64) | 64 (FPN out of fpn_2/fpn_3) |
| Params (derivation) | YOLO backbone ~15.5 M + BiFPN ~0.5-1.5 M (rough) + 12 k head conv; **one instance shared by 4 TV views** | ~16-17 M, separate instance | ~16-17 M | **~46.8 M** (encoder 24.4 M, decoder 22.4 M, heads 0.08 M) + VFE/MAPE 1.3 k | ~9.9 M backbone + 0.23 M FPN + pillar MLP | ~1.4 M backbone + 0.07 M FPN + pillar MLP |
| MAC per image / sample (derivation) | ~42 GMAC backbone per TV image (x4 = 167) | ~52 GMAC | ~52 GMAC (monofocal) | ~0.98 TMAC encoder (stem at s1: 0.20 TMAC) + ~0.46 TMAC decoder | ~165 GMAC | ~5.6 GMAC (1v5r); ~22 GMAC (5v5r1l) |
| Pretraining / init | Single-camera MTL YOLO checkpoints (TV "relu6 version", FC1 "bifocal"), only when `AZUREML_DATAREFERENCE_ingest_init` is set; otherwise `None` (`TRC/:67-93`; `MM/train.py:253-258`) | same | same mechanism; usually init from the previous release (CCT) checkpoint (inference) | **None** in configs. `lidar_pointpillars.ckpt` (453 MB) exists only as test data, in a skipped test (`xtorch_usecases/tests/.../test_multimodal_encoder.py:795-840`) | None | None in configs. `radar_encoder_nvradarnet.ckpt` (22 MB) is test data for the legacy, unused `NvRadarNet` (`MM/components/radar/nvradarnet.py`) |
| Activation checkpointing | backbone only (`YOLO/:346-348`), on for H100, off for H200 (`GT/:257-259,274`) | same (`GT/:281`) | off (default `CBC/:70`) | whole encoder (`LENC/:113-115`), on for H100 (`GT/:418`) | **not wired** (`DeepLidarEncoderParams` has no field; `MME/:484-492`) | `DPE/:147-151`, on for H100 in 5v5r1l (`GT/:422`), off in 1v5r |
| Activation | ReLU (`GT/:270`) | ReLU (`GT/:277`) | ReLU6 (`CBK/:45`) | hard_swish (`GT/:415`) | hard_swish (`GT/:604`) | ReLU6 (`LH5/:87-92`; `FPN/:59,135`) |
| QAT / quantisation | none (GT is not converted) | none | PTQ through QNN with 16-bit overrides on calibration inputs and the camera concat (`SDT/definitions.py:162-170`); no camera QAT field exists (`CBC/:46-77`) | none | none (QAT flag exists but is not passed, `DLE/:92`) | **QAT** in 1v5r (`R1/:304`; `FPN/` fake-quant), off in GT; voxeliser outside the graph for convert/QNN (`R1/:303`) |
| What the head does with it | Samples 64-ch maps at projected points, then `CameraEmbedder` 64->C after sampling (`SD/head.py:167,398`; DC-F-02) | same | same, C = 256 | `ConvBnAct2d` 64->512 on the **full** maps before sampling (`SD/head.py:177,515-524`) | same | 1v5r: 64->64 before sampling, `Conv2d` 64->256 after (`SD/head.py:169-176`; DC-R-02). 5v5r1l: 64->512 before |
| Aux supervision | none (focal heads off, `GT/:299`) | none | **focal heads on** (`TC/:177`), aux radar BEV head on (`TC/:179`) | none | none | 1v5r: aux radar head and radar queries (DC-Q-03) |

Notes:
- The parameter arithmetic counts conv weights and BN affine parameters only. The BiFPN is estimated roughly: its alignment 1x1 convs alone are 0.34 M (derivation), and the node convs are group convs (`ModifiedBiFPN conv="group_conv"`). MACs are for batch 1 at the image or grid sizes above. They exclude the voxelisers, the scatter and the head embedders (the lidar s4 embedder alone is 3.6 GMAC, `../../ground_truth/05` §2).
- The GT `LOCAL` environment shrinks the images to FC1 128x256 and TV 256x256 and changes the BEV layout (F-33). Encoder behaviour seen in local runs is not representative.

### 1.2 Encoder graph (GT default and 1v5r)

```mermaid
flowchart LR
  subgraph GT["GT default (offline)"]
    TV["4 x TV YUV 1536^2"] --> Y1["YOLOv4-tiny + BiFPN (shared over 4 views)<br/>s16: 192->64 ch, 96x96"]
    FC["FC1 YUV 1280x2304"] --> Y2["YOLOv4-tiny + BiFPN<br/>s8: 192->64 ch, 160x288"]
    LP["Velodyne points (1 sweep)<br/>x,y,z,i,dt"] --> PP["PointPillars VFE+MAPE<br/>2304x768 @0.125 m, 64 ch"] --> UN["LidarUNet s1 stem ... s64<br/>decoder to s2 (s2/8/16 unused)"] --> L4["s4 64ch 576x192"] & L32["s32 64ch 72x24"]
  end
  subgraph ON["1v5r (online, QNN)"]
    FC2["FC1 YUV (mono or trifocal)"] --> Y3["YOLOv4-tiny ReLU6 + BiFPN<br/>s32: 64 ch, 40x72 (+ focal heads)"]
    RP["5 radars, 6 frames/sensor,<br/>v_r, RCS, dt"] --> DR["Pillars 0.5 m 576x192<br/>DRO LH5ResNet + FPN (QAT)"] --> RH["HALF_RES 1 m 64 ch 288x96<br/>(+ aux radar head, radar queries)"]
  end
```

### 1.3 Backbones and encoders available in the codebase but unused by GT and 1v5r

| Family | Where | Notes |
|---|---|---|
| Camera `EncoderBackboneType`: `YOLOV4TINY`, `RESNET50_TORCHPRETRAINED` (torchvision Mask R-CNN R50-FPN v2, COCO), `RESNET50`, `RESNET50_BIFPN`, `RESNET101`, `RESNET101_BIFPN`, `TEST_TORCHRESNET50` | `CBC/:34-43`; dispatch `CAMB/:495-523`; configs `CBK/:160+` | ResNet path: monofocal only (`CAMB/:510-512`), drops occlusion masks (`CAMB/:546-553`), torchvision variant freezes BN affine parameters (`CAMB/:285-293`). **No ConvNeXt, RegNet, ViT, DINOv2/v3, Swin or EfficientNet backbone exists in this snapshot** (repository search outside `tmp/`) |
| YOLO topologies | `YOLO/:121-167`; `CBK/:64-80` | MONOFOCAL (default), HALVED (`bifpn_channels=96`, "never actually used" `CBK/:68`), FOUR_BLOCKS (4-level neck), FC1_TRIFOCAL (3 views fused after the stem) |
| Camera necks | `CBC/:24-31` | NONE, ORIGINAL_BIFPN (unaligned / aligned), MODIFIED_BIFPN_WITH_ALIGNED_INPUTS (default), 4-level variant |
| Other image backbones in `xtorch` | `xtorch/src/xtorch/nn/backbones/image/`: `mobilenet_v4.py` (used by classification use cases), `resnet.py`, `vgg.py` | MobileNetV4 is a QNN-oriented candidate for 1v5r |
| ViT foundation backbone (other product) | `xtorch_usecases/src/xtorch_usecases/ics/multi_task/models/_vendor/lingbot_vision/vit.py:82-392` (ViT-S/B/L/so400m/H/g/7B, patch 16, storage tokens, RoPE; loader for Hugging Face weights `loader.py`) | Vendored DINOv3-like ViT for interior sensing. It shows a precedent for vendoring a foundation ViT, but it is not wired into the multimodal camera interface |
| Camera BEV lifting | `MM/components/camera/vision_bev_transformation.py` (`SimpleBEVTransformation`, `EfficientBEVTransformation` with a depth head) | Used by release occupancy BEV fusion; off in sparse detection (`MultiviewSplit.CAM`) |
| Camera 3D positional encoding | `MM/components/streampetr_positional_encoder.py:30` | StreamPETR-style; not used by the sparse head |
| Lidar voxelisers | `LDEF/:19-23` (`PixorVoxelizer`, `PointPillarsVoxelizer`) | Pixor = occupancy-style channels |
| Lidar neck | `LENC/:90-99` (`OriginalBiFPN`, strides 4, 8, 16 only) | Off in GT |
| Radar models | `RCFG/:20-38` (`DRO_DEFAULT`, `DRO_HPO_OPTIMIZED`, `DRO_RELEASE`, `DRO_RELEASE_FAST`, `DRO_UNITTEST`); `LH5/:71-130` | `DRO_HPO_OPTIMIZED` uses swish and different widths |
| Legacy radar | `MM/components/radar/nvradarnet.py`, `nvradarnet_unet.py` | Not used by `RadarBevEncoder` |
| Encoder-level BEV fusion | `MME/:148-227` (`CameraRadarBevAggregator`), BEV temporal aggregator `MME/:888+` | Release only |
| Sparse conv / point libraries | none (`spconv`, `torchsparse`, `MinkowskiEngine` absent); `flash-attn-3` in `xtorch/requirements.txt:4` | A sparse-voxel lidar backbone would add a dependency. Attention-based backbones (PTv3, DSVT, ViT) can use the existing flash attention |

---

## 2. Decision records

## DC-E-01: Camera backbone family (YOLOv4-tiny)

**Code:** `CAMB/:45-168,474-554`; `YOLO/:204-412`; `YBLK/:89-264`; `MFY/:43-207` · **Config:** `camera_backbone_configs[*].encoder_backbone_type` (GT `YOLOV4TINY` x2 `GT/:266-284` / 1v5r `YOLOV4TINY` via `DEFAULT_CAMERA_BACKBONE_CONFIG` `RT/:1674-1676` / default `YOLOV4TINY` `CBC/:63`)

### What is implemented
- **Topology.** A project-modified YOLOv4-tiny (`YOLO/:204-221`): ReLU instead of Mish, the max-pool moved to the start of each block, an extra 3x3 conv after each CSP concat (`YBLK/:210-223`), and a stride-4 entry through `space_to_depth` of the YUV420 planes (24 channels, `YOLO/:380-386`).
- **Widths.** Block widths (96, 160, 256, 320, 384) with extra-conv widths (128, 192, 384, 448, 640) give feature maps at strides 8-128 (`YOLO/:121-129`).
- **Neck.** One modified BiFPN layer over the 5 levels at 192 channels (`MFY/:115-132,187-207`). A 1x1 `ConvBnAct2d` then squeezes 192 to 64 at the requested strides (`CAMB/:78-88,148-161`).
- **Size and cost (derivation).** About 15.5 M backbone parameters. At 1280 x 2304 the backbone costs about 52 GMAC and outputs s8 = 128 ch x 160 x 288 and s16 = 192 ch x 80 x 144.
- **Supervision.** GT disables the camera focal heads (`GT/:299`), so the camera trains only through the fusion head's single-point bilinear samples (`../../ground_truth/03` §1).

### Options
| Option | Used by (papers/systems) | Pros | Cons |
|---|---|---|---|
| **Implemented:** YOLOv4-tiny + BiFPN (ReLU or ReLU6) | YOLOv4 (Bochkovskiy et al., arXiv 2020); Scaled-YOLOv4 (Wang et al., CVPR 2021, cited in `YOLO/:205`); BiFPN from EfficientDet (Tan et al., CVPR 2020) | Fast; proven on QNN/HTP; shared with the release and the single-camera MTL models (checkpoints exist) | Small capacity and receptive field; no large-scale pretraining; weak semantics for far or rare objects (inference) |
| ResNet-50/101 (+BiFPN), already in the code | DETR3D (Wang et al., CoRL 2021), PETR (Liu et al., ECCV 2022) baselines | Available; ImageNet/COCO weights | Monofocal only, masks dropped (`CAMB/:510-553`); BN with small batches |
| VoVNet-99 (DD3D depth-pretrained) | DD3D (Park et al., ICCV 2021); de facto nuScenes camera baseline (BEVFormer ECCV 2022, StreamPETR ICCV 2023, Sparse4D) | Strong 3D-aware pretraining | Not in the code; large |
| ConvNeXt-S/B (ImageNet-22k, or DINOv3 distilled ConvNeXt) | ConvNeXt (Liu et al., CVPR 2022); ConvNeXt V2 (Woo et al., CVPR 2023); DINOv3 (Siméoni et al., Meta AI technical report, 2025) | CNN inductive bias, hierarchical strides 4-32 that drop into the FPN interface, LayerNorm (no batch statistics), high-quality self-supervised features; **owner already prototyping** (§4) | ~50 M (S) / ~89 M (B) parameters per instance; GELU and LayerNorm are less friendly to HTP int8 (inference); memory at 1536^2 x 4 views |
| ViT-L/g with a simple feature pyramid (DINOv2 / DINOv3 / EVA) | DINOv2 (Oquab et al., TMLR 2024); ViTDet (Li et al., ECCV 2022); Far3D and StreamPETR large-backbone settings | Best transfer and semantics; dense features good for sparse sampling | Patch 14/16 gives a native stride of 14-16, so stride 8 needs a deconv or adapter (ViT-Adapter, Chen et al., ICLR 2023); quadratic attention at 1536^2 (window or flash attention needed); 300 M+ parameters |
| RegNet / MobileNetV4 / RepVGG-style CNN | RegNet (Radosavovic et al., CVPR 2020); MobileNetV4 (Qin et al., ECCV 2024); RepVGG (Ding et al., CVPR 2021) | Quantisation-friendly, BN + ReLU; MobileNetV4 already in `xtorch` | Smaller gain for GT; needs new integration |

### Likely motivation (inference)
The release model, the single-camera MTL encoders and the CCT pipeline all use this backbone with YUV input and QNN conversion. GT was derived from the release config with minimal changes (`GT/:243-252`). The backbone was kept so that existing camera checkpoints could be reused and the camera code path did not fork.

### Verdict
- **GT (offline):** **change.** GT has no latency constraint, and the camera is the main evidence beyond lidar range and for semantics (class, lights, VRU). A 15 M-parameter real-time backbone without 2D supervision is the weakest component in the stack (hypothesis, based on capacity and on the literature gap between light and large backbones on nuScenes camera detection).
- **1v5r (online):** **keep the family, revisit its use.** It is QNN-proven and its latency is known. The bigger online lever is the stride the head samples (DC-E-02) and distillation (§3.2).

### Improvement options
1. **GT: DINOv3 ConvNeXt-S (then B) camera backbone with an FPN at strides 8/16** (the owner's study, §4).
   - Hypothesis: higher far-range (>120 m) recall and better classification, and some gain in centre error for camera-dominated objects.
   - Cost: about 3x camera parameters and about 10x camera MACs (inference).
   - Risk: lidar dominates GT localisation, so gains may be masked in overall mAP. Evaluate by range and by lidar-sparsity strata (§3.3).
2. **GT: ViT-L (DINOv2/v3) with a ViTDet simple pyramid**, if ConvNeXt saturates.
   - Cost: large memory. Needs flash or window attention and activation checkpointing per block.
3. **GT: enable the focal (2D) camera heads** (`enabled_focal_heads=True`), or add a 2D/depth auxiliary loss, to give the camera direct supervision.
   - Cost: training only.
   - Hypothesis: faster convergence of a new backbone and better small or far objects.
4. **1v5r: MobileNetV4-conv or a RegNet ablation** at matched latency.
   - Only worthwhile if the stride and distillation changes (DC-E-02) saturate.

### How to observe it in the workbench
- **Sensors tab, encoder health** (`../../architecture/SENSOR_EXPLORER_DESIGN.md`): S2 per-channel statistics of the TV s16 and FC1 s8 maps (dead or saturated channels, frame-to-frame stability). Needs `full` capture for the maps; the statistics are always captured.
- **Sampling Microscope:** per-sensor contribution bars (`sensor_norm` per map), which show how much camera evidence a query receives compared with lidar.
- **FP/FN Investigation:** the `cams_visible` and `lidar_points` evidence fields separate "camera-only evidence" FNs, which a better backbone should fix.
- Not yet observable: 2D detection quality of the camera features (no focal heads in GT).

### Ask an assistant
- "Using `docs/design_study/encoders/README.md#dc-e-01` and `MM/components/camera/vision_multiview_camera_backbone.py:474-554`, list every place where `EncoderBackboneType` is dispatched or assumed to be YOLO (YUV adapter, masks, multifocal, checkpoint mapper) and draft the interface a ConvNeXt encoder must satisfy to return `CameraBackboneFeatures`."

---

## DC-E-02: Camera resolution, sampled strides, neck and the 64-channel bottleneck

**Code:** `CAMB/:78-88,99-102,148-161`; `MFY/:115-132`; `CBK/:218-257` (prune unused encodings) · **Config:** `output_encoding_channels` (GT TV `{16: 64}`, FC1 `{8: 64}` `GT/:273,280` / 1v5r FC1 `{16: 64, 32: 64}` with head stride 32 `RT/:1674-1676`, `TC/:163-164` / default `{}`), `camera_feature_map_strides` (GT (16, 8) `GT/:266` / 1v5r (32,) after `restrict_to_single_camera` `TC/:460-484`), `bifpn_channels` 192 (`CBC/:58`), `camera_in_channels` 64 (`TC/:330,409`)

### What is implemented
- **Resolution.** Full-resolution images: TV 1536^2 and FC1 1280 x 2304 (`ICFG/:23,34`).
- **GT strides.** GT samples **one level per camera**: TV at stride 16 and FC1 at stride 8. The cell footprints are 96 x 96 for TV and 160 x 288 for FC1.
- **1v5r stride.** 1v5r samples FC1 at **stride 32** (40 x 72).
- **FC1 angular footprint (derivation).** Assume the cylindrical FC1 covers about 111.6° across 2304 px (FOV ±55.8°, `S1/:397-403`).
  - 1v5r, stride 32: one cell is about 1.55°, which is 2.7 m at 100 m and 5.4 m at 200 m.
  - GT, stride 8: one cell is about 0.39°, which is 0.68 m at 100 m.
  - A pedestrian 0.6 m wide at 100 m covers about 0.2 of a 1v5r cell.
- **Neck output.** The BiFPN produces all 5 levels at 192 channels whether or not they are used (`MFY/:187-207`). Only the requested strides get the 192->64 1x1 conv, and finalize deletes encodings that no task requests (`CBK/:218-257`).
- **Bottleneck.** The head then lifts 64 to C = 512 (GT) or 256 (1v5r) **after** sampling (`SD/head.py:167,398`).

### Options
| Option | Used by | Pros | Cons |
|---|---|---|---|
| **Implemented:** one level per camera, 64 ch | release sparse head design | Cheap memory and bandwidth; 64-ch maps are QNN-friendly to export | 64 channels compress 192 BiFPN channels before any query sees them; no scale choice per query |
| Multi-level per camera (e.g. s8 + s16 + s32) | Deformable DETR (Zhu et al., ICLR 2021); Sparse4D (Lin et al., arXiv 2022/2023); StreamPETR | Scale-appropriate evidence; supported by `cross_attn_num_camera_levels` (`TC/:335`) | More samples; the fixed sum cannot weight levels (F-12, DC-F-06) |
| Wider camera maps (128-256 ch) | DETR3D/PETR use 256-ch FPN outputs | More information per sample. Cost is small because the camera embedder runs after sampling | Larger stored maps (memory); 1v5r export bandwidth |
| Stride 4 for FC1 far range | Far3D (Jiang et al., AAAI 2024) uses high resolution for long range | Far-object detail | YOLO s4 is the 96-ch stem output, never through the neck (`MFY/:203-206`) |

### Likely motivation (inference)
The 64-ch, one-level interface was inherited from the release sparse head (latency, the 16-bit and 8-bit export layout). GT moved to finer strides (16/8 instead of 32/32) to resolve smaller and farther objects while keeping the interface unchanged.

### Verdict
- **GT:** **revisit.** Use two levels per camera (TV 8 + 16, FC1 4/8 + 16) and widen to 128-256 channels.
  - The camera embedder cost scales with sampled tokens, not map size, so the head cost is small.
  - The map memory at 1536^2 x 4 TV views is the real cost: TV s8 at 256 channels = 4 x 256 x 192^2 x 2 B = 75 MB per sample in bf16 (derivation).
- **1v5r:** **change (test first).** Stride 32 is coarse for a camera that carries all classification and lateral evidence inside ±55.8°. Stride 16 is already computed by the neck, and the release config already requests it (`RT/:1674-1676`), so the added cost is one 1x1 conv on 80 x 144, one more bilinear sample and memory bandwidth.

### Improvement options
1. **1v5r: sample FC1 at stride 16, alone or together with stride 32.**
   - Config: `camera_feature_map_strides=(16,)` or levels 2; set `cross_attn_num_camera_levels` to match.
   - Hypothesis: better far-range recall and lateral error in the FC1 sector, and better small VRUs.
   - Cost: one 1x1 conv, plus 64 x 80 x 144 int8 in memory traffic; measure on HTP.
   - Risk: the quantisation override node names shift (DC-R-08).
2. **GT: two camera levels and `camera_in_channels=128`.**
   - Hypothesis: better far-range recall and better size and yaw for large vehicles.
3. **GT: FC1 stride 4 for far range.** This needs a neck level at stride 4 (the neck currently starts at stride 8).

### How to observe it in the workbench
- Sampling Microscope: the projected camera sample per layer, and its validity and contribution. Compare the norms of the camera contribution between runs (Compare tab).
- Detections tab: filter by distance > 120 m and class Pedestrian/RidableVehicle.
- 1v5r captures are not supported yet (DC-R-01, workbench note).

### Ask an assistant
- "Using `docs/design_study/encoders/README.md#dc-e-02`, `MM/configs/camera_backbone.py:218-257` and `MM/configs/model/sparse_detection_temporal/task_config.py:160-260`, write the config diff that makes 1v5r sample FC1 at strides (16, 32), and list every quantisation override and layer-name mapping that the change affects."

---

## DC-E-03: Multi-view weight sharing and camera identity

**Code:** `MME/:629,704-725` (one encoder per camera **type**); `CAMN/:244-250` (deploy: one call per image), `:299-301` (train: views flattened into the batch); `CAMB/:121-161` (`flatten(0, -4)`) · **Config:** `num_cams` (`{FC1: 1, TV: 4}` `RT/:1645-1648` / 1v5r `{FC1: 1}` `S1/:322`)

### What is implemented
- **TV weights.** The 4 TV cameras share one YOLO + BiFPN instance; in training they are processed as one flattened batch.
- **FC1 weights.** FC1 has its own instance, with different weights and a different initial checkpoint.
- **Camera identity.** The encoder never sees camera identity or calibration. Identity is added only in the head through `CalibEmbedder` after sampling (DC-F-03).
- **Invalid views.** If any view of a sample is flagged invalid, all that sample's camera features are zeroed (`CAMN/:361-367`).

### Options
| Option | Used by | Pros | Cons |
|---|---|---|---|
| **Implemented:** share per camera type | BEVFormer, StreamPETR (one backbone for all 6 cameras) | Fewer parameters; more data per weight | TV fisheye-like (deformed cylinder) and FC1 cylinder have different statistics; separate types handle that |
| One backbone for all cameras (+ camera embedding) | most nuScenes methods | Most data sharing | Domain gap TV vs FC1 |
| Camera-aware normalisation/adapters (FiLM, per-camera LN) | "camera-aware" BEV detectors (inference) | Cheap specialisation | More complexity |

### Verdict
- **GT:** **keep** sharing per type. For a large foundation backbone, consider **one backbone shared by TV and FC1** with light per-type adapters. This halves the parameters of a large model and gives the backbone more data (hypothesis).
- **1v5r:** **keep** (one camera).

### Improvement options
1. GT, with a foundation backbone: share the backbone, keep separate per-type necks. The owner's study keeps two camera branches (§4).

### How to observe it in the workbench
Encoder health statistics per TV view compared with FC1 (Sensors tab, S2). Not observable: per-view gradient share.

### Ask an assistant
- "Using `#dc-e-03` and `MM/components/multimodal_encoder.py:629-725`, sketch how a single camera backbone could be shared between `CameraTVEncoder` and `CameraFC1Encoder` while keeping separate BiFPN necks, and which checkpoint key renames that implies."

---

## DC-E-04: Camera pretraining and initialisation

**Code:** `CAMB/:90-95,190-252`; `TRC/:62-93`; `MM/train.py:225-258` · **Config:** `weight_init_fc1_experiment_or_path`, `weight_init_tv_experiment_or_path` (default: AzureML path if `AZUREML_DATAREFERENCE_ingest_init` is set, else `None`), `strict_loading=False` (`RT/:1651`), `activation_function` (GT `relu` / release `relu6`)

### What is implemented
- **Precedence.** Initialisation comes from (1) a CCT/pretrained run, (2) `--input_folder` checkpoints, (3) `train_checkpoint`, and only then (4) the single-camera MTL checkpoints (`MM/train.py:225-258`; F-31).
- **Checkpoint provenance.**
  - The TV checkpoint is "a relu6 version of mtl_tv_yolo_v4_tiny" (`TRC/:83`).
  - The FC1 checkpoint is "FC1 bifocal Weights" (`TRC/:69`). It is loaded as a pickled state dict with `strict=True` into the backbone and the neck (`CAMB/:234-252`).
  - A `.ckpt` path is instead loaded with `IGNORE_MISSING_OR_UNEXPECTED_NAMES | IGNORE_SHAPE_AND_DTYPE_MISMATCHES` (`CAMB/:218-232`).
- **Activation mismatch.** GT builds both cameras with **ReLU** (`GT/:270,277`), but the TV init was trained with ReLU6.
- **No large-scale pretraining.** No ImageNet-scale or self-supervised pretraining exists in the YOLO path.

### Options
| Option | Used by | Pros | Cons |
|---|---|---|---|
| **Implemented:** in-house multi-task 2D YOLO checkpoints (optional) | project CCT | Domain-matched (same cameras, YUV) | Small backbone; GT may start from scratch when the env var is unset; activation mismatch |
| ImageNet-22k / COCO supervised | ConvNeXt, Mask R-CNN | Standard | Domain gap (RGB, pinhole) |
| Self-supervised foundation (DINOv2/v3) | DINOv2 (TMLR 2024), DINOv3 (2025) | Best transfer, label-free | Large; RGB normalisation |
| Depth-pretrained (DD3D-style) or self-supervised on fleet video | DD3D (ICCV 2021); continued DINO pretraining on in-domain data | 3D-aware or domain-adapted features | Compute; pipeline effort |

### Likely motivation (inference)
Reuse of the CCT single-camera MTL encoders, which deployment already uses. The ReLU choice in GT may be deliberate (no quantisation, so no need for ReLU6), but the TV init checkpoint then sees a different non-linearity.

### Verdict
- **GT:** **change.** Confirm which init path real GT runs take. Use foundation pretraining (§4), and continue its self-supervised pretraining on fleet images (95% of the GT data is auto-labelled, `GT/:353-360`).
- **1v5r:** **keep** CCT init. Consider distillation from the GT camera encoder (§3.2).

### Improvement options
1. Log which encoder init was applied in GT runs (loaded, skipped and shape-mismatched keys).
   - Cost: none.
   - If no init was applied, this alone could explain weak camera evidence (hypothesis).
2. Align activations (`relu6` in GT) when initialising from ReLU6 checkpoints, or fine-tune with a warm-up.
3. Foundation backbone plus in-domain continued self-supervised pretraining (DINOv2-style) on GT camera frames.

### How to observe it in the workbench
Not observable in the workbench (no checkpoint provenance view). Read the run's composed config and training logs. Encoder-health channel statistics at step 0 compared with later steps (Sensors tab) would show a from-scratch start.

### Ask an assistant
- "Using `#dc-e-04`, `MM/train.py:209-258` and `MM/configs/train.py:62-93`, write a small check (no training) that builds the GT config with and without `AZUREML_DATAREFERENCE_ingest_init` and reports which camera encoders receive initial weights and which keys are applied, skipped or mismatched."

---

## DC-E-05: Camera-to-head interface: image-space sampling vs BEV lifting

**Code:** `SD/deformable_cross_attention.py:203-295,687-701` (project and `grid_sample`); `MM/components/camera/vision_bev_transformation.py` (available BEV lifting); `MM/components/streampetr_positional_encoder.py:30` · **Config:** `camera_encoder_split_config` (GT `CAM` `GT/:400`, `SDT/:203` / 1v5r `CAM` inherited / release `BEV`), `enable_multimodal_bev_fusion` (False for both)

### What is implemented
- **Projection.** Each query's 3D sampling point is projected into every camera with a cylindrical model and read with bilinear sampling (`../../ground_truth/05` §5-6).
- **No BEV lift.** No camera features are lifted to BEV, and the encoders know nothing about depth.
- **The alternative already exists.** The repository has LUT-based Simple-BEV and depth-based Efficient-BEV lifting for the release occupancy path.

### Options
| Option | Used by | Pros | Cons |
|---|---|---|---|
| **Implemented:** point projection + image sampling (DETR3D-style) | DETR3D (CoRL 2021); Sparse4D; FUTR3D (Chen et al., CVPR Workshops 2023) | No dense BEV; cost scales with queries; natural for a sparse head | One point per layer (F-12); depth ambiguity is resolved only by the query position; out-of-view leak (F-10) |
| Image tokens with 3D positional encoding (global attention) | PETR (ECCV 2022), StreamPETR (ICCV 2023), CMT (Yan et al., ICCV 2023) | Learns the association; no projection errors | Attention over all image tokens is costly at full resolution; export cost |
| BEV lifting (LSS / depth) then BEV sampling | LSS (Philion and Fidler, ECCV 2020); BEVDepth (Li et al., AAAI 2023); BEVFusion (Liu et al., ICRA 2023) | Dense BEV evidence; easy lidar-camera fusion; depth supervision from lidar in GT | Depth errors smear features at long range; memory at 288 x 96 m |
| Attention-based BEV (BEVFormer) or parameter-free BEV (Simple-BEV) | BEVFormer (ECCV 2022); Simple-BEV (Harley et al., ICRA 2023) | Existing Simple-BEV code | Fixed BEV grid resolution limits far range |

### Verdict
- **GT:** **keep sampling as the main path.** It suits the sparse head and long range. Fix F-10 and F-12 first (DC-F-02, DC-F-05). Optionally add a **lidar-depth-supervised camera BEV branch** as one extra BEV map for dense camera evidence at mid range; this is a lower priority than DC-E-01 and DC-E-06.
- **1v5r:** **keep.** The cost scales with queries, and no LUT or BEV subgraph is needed in the sparse model.

### Improvement options
1. GT: multi-point sampling with learned weights (DC-F-05, DC-F-06). This is a head change, but it decides how much of a better camera encoder reaches the queries.
2. GT: add depth supervision of the camera features from lidar, as an auxiliary depth head on the camera maps (BEVDepth-style).
   - Hypothesis: geometry-aware camera features and better camera-only far range.
   - Cost: training only.

### How to observe it in the workbench
Sampling Microscope (projected points and validity per camera). The out-of-view share in sensor contributions is an F-10 diagnostic.

### Ask an assistant
- "Using `#dc-e-05` and `MM/components/camera/vision_bev_transformation.py`, assess what it would take to add one Simple-BEV camera map as an extra BEV level for the GT sparse head (`cross_attn_num_lidar_levels`-like path), including memory at the GT layout."

---

## DC-E-06: Lidar representation (dense PointPillars at 0.125 m, one z layer)

**Code:** `PPV/:230-290,293-396`; `LDEF/:92-122`; `LENC/:41-161` · **Config:** `encoder_params_ref_lidar` (GT `UnetLidarEncoderParams(PointPillarsVoxelizer, GT layout, 64, (4, 32))` `GT/:406-419` / 1v5r none / default `None` `MM/configs/train.py:119`)

### What is implemented
- **Grid.** Points are binned into a 2304 x 768 pillar grid at 0.125 m with **one** z layer over [-5, 5] m (`PPV/:250` asserts `num_voxels_z == 1`).
- **Per-point features.** A Linear(10->64) VFE with ReLU, and a parallel Linear(10->64) "MAPE" attention (`PPV/:310-320`).
- **Pillar reduction.** Pillar features are the mean of a scatter-max of the VFE outputs and a scatter-sum of the attention-weighted outputs (`PPV/:363-386`). This gives a dense [B, 64, 2304, 768] tensor.
- **Height.** Height enters only through the normalised z, the offset of z to the pillar mean, and the max/sum over points. No vertical structure survives inside a pillar.

### Options
| Option | Used by | Pros | Cons |
|---|---|---|---|
| **Implemented:** dense pillars, 0.125 m | PointPillars (Lang et al., CVPR 2019); FastPillars MAPE (Zhou et al., arXiv 2023) | Simple; dense 2D convs; ONNX-friendly voxeliser path; fine xy | Height detail lost; dense convs on mostly empty cells; 0.125 m forces a stride-1 stem at 1.77 M cells (DC-E-08) |
| Pillars with multiple z bins / height channels | PillarNet (Shi et al., ECCV 2022); PillarNeXt (Li et al., CVPR 2023) | Keeps the 2D pipeline; better height | More input channels |
| Sparse 3D voxels + sparse conv (SECOND / CenterPoint / VoxelNeXt) | SECOND (Yan et al., Sensors 2018); CenterPoint (Yin et al., CVPR 2021); VoxelNeXt (Chen et al., CVPR 2023) | State of the art for lidar detection; compute only where points are; real 3D structure | Needs `spconv` (absent); export is harder (irrelevant for GT) |
| Sparse transformers (DSVT, SST, FSD) | DSVT (Wang et al., CVPR 2023); SST (Fan et al., CVPR 2022); FSD (Fan et al., NeurIPS 2022) | Long range, large receptive field, fully sparse (FSD scales to 200 m+) | Implementation effort |
| Point Transformer V3 | PTv3 (Wu et al., CVPR 2024); Sonata self-supervised (Wu et al., CVPR 2025) | Strong backbone; serialised attention uses flash attention (available) | New code path; detection head integration via BEV pooling |
| Point-based (PointNet++) / point-voxel | PointNet++ (Qi et al., NeurIPS 2017); PV-RCNN (Shi et al., CVPR 2020) | Exact geometry for refinement | Slow at 460 k points; mainly useful as a second-stage refiner |
| Range view | RangeDet (Fan et al., ICCV 2021); LaserNet (Meyer et al., CVPR 2019) | Compact for spinning lidar; small objects | Scale varies with range; needs fusion to BEV |

### Likely motivation (inference)
The PointPillars voxeliser and UNet already existed in the codebase and were QNN-compatible. The fine 0.125 m grid matches `GROUND_TRUTH_BEV_LAYOUT` (`GEO/:124-131`), which is also the task layout, so no separate lidar grid was needed.

### Verdict
- **GT:** **change.**
  - The best offline detectors use sparse voxel or sparse transformer backbones with real height structure; CenterPoint, VoxelNeXt, DSVT and offboard pipelines are the examples.
  - The current dense grid spends most of its 1.4 TMAC on empty cells (inference: pillar occupancy at 0.125 m is likely a few percent; measure in the Sensors tab S1).
  - If a new dependency is not acceptable, move to 0.1-0.2 m pillars with multiple z bins and a strided stem (DC-E-08).
- **1v5r:** not applicable (no lidar).

### Improvement options
1. **Sparse voxel backbone (VoxelNeXt or a CenterPoint-voxel/SECOND-style encoder)** at about 0.1 x 0.1 x 0.2 m voxels, densified to the BEV strides the head samples.
   - Hypothesis: better height-dependent classes (VRU, small objects), lower centre and size error, and far-range recall.
   - Cost: a new dependency, and the training pipeline must handle a variable number of voxels.
   - Experiment: same data and budget, per-range AP and centre error.
2. **PTv3 or DSVT** if flash attention is used. Pair it with self-supervised pretraining (DC-E-09 option 3).
3. **No-dependency fallback.** Multi-z pillars (for example 8 z bins x 16 ch) at 0.16-0.2 m and a stride-2 stem. Hypothesis: about 4x less compute and better height cues.

### How to observe it in the workbench
- Sensors tab S1 (pillar occupancy, points per pillar, z min/max/mean) and the points-in-box vs range curve.
- FN evidence card `lidar_points` vs `lidar_points_expected`.
- Encoder health S2 on lidar s4/s32.

### Ask an assistant
- "Using `#dc-e-06`, `xtorch/src/xtorch/nn/encoders/voxelizers/pointpillars_voxelizer.py:230-396` and `MM/components/lidar/lidar_encoder.py`, design a multi-z-bin pillar variant (no new dependency) that keeps the `LidarBevEncoder` output contract (`MultiStrideFeatures` stride 4/32, 64 ch), and estimate its MACs on the GT grid."

---

## DC-E-07: Pillar feature encoding (VFE + MAPE, channel softmax)

**Code:** `PPV/:310-320,363-386`; `EPS/:283-298,340-355` (DLE and radar MAPE) · **Config:** `PointPillarsVoxelizerParams` (10 input features, 64 out, `xtorch/src/xtorch/nn/encoders/voxelizers/definitions.py:165-185`); DLE `EfficientPillarEncoderConfig(out_channels=64, mape=True)` (`DLE/:151`); radar `mape=False` (default `EPS/:45`)

### What is implemented
For each point $p$ with normalised features $x_p \in \mathbb{R}^{10}$:

$$v_p=\mathrm{ReLU}(W_v x_p),\quad a_p=\mathrm{softmax}_{\text{channels}}(W_a x_p),\quad F_{\text{pillar}}=\tfrac12\Big(\max_{p\in\text{pillar}} v_p+\sum_{p\in\text{pillar}} v_p\odot a_p\Big)$$

- **Which dimension the softmax runs over.** The softmax is taken over the **64 channels** of each point (`dim=-1`, `PPV/:367`), not over the points in the pillar. The same holds for the DLE `EfficientPillarEncoder` (`dim=1` = channels on [B, C, N, M], `EPS/:353-354`).
- **Consequence.** Each $a_p$ sums to 1 across channels, so the attention term is a per-channel re-weighting of $v_p$ with an average weight of 1/64, summed over points. Its magnitude therefore grows with the point count, and is small relative to the max term for sparse pillars (derivation).

### Options
| Option | Used by | Pros | Cons |
|---|---|---|---|
| **Implemented:** max + channel-softmax-weighted sum | project interpretation of FastPillars MAPE | Cheap; static | Not attention pooling over points (inference); density-dependent scale |
| Attention pooling over points (softmax across the pillar's points) | FastPillars MAPE as described in the paper (Zhou et al., arXiv 2023) **(verify against the paper)**; attentive pooling in RandLA-Net (Hu et al., CVPR 2020) | Learns which points matter | Needs per-pillar softmax (scatter-softmax) |
| Max only (PointPillars) | PointPillars | Simplest | Loses distribution |
| Multi-layer PointNet with mean+max | PillarNeXt; CenterPoint-pillar | More capacity | Small extra cost |

### Verdict
- **GT:** **revisit.** Verify the intent against the paper. Test the variants "max only", "per-pillar softmax over points" and "two-layer PFN". The effect is probably small compared with DC-E-06 and DC-E-09 (hypothesis).
- **1v5r:** radar uses no MAPE (`mape=False`). Not affected.

### Improvement options
1. A/B test of channel-softmax vs point-softmax MAPE in the GT lidar voxeliser. Metric: small-object AP and centre error. Cost: negligible.

### How to observe it in the workbench
Sensors tab S1/S2: per-channel statistics of the voxeliser output against points per pillar (it should not scale with density if the pooling is normalised). Needs a hook on the voxeliser output (`full` capture).

### Ask an assistant
- "Using `#dc-e-07` and `xtorch/src/xtorch/nn/encoders/voxelizers/pointpillars_voxelizer.py:360-396`, implement a scatter-softmax over points per pillar as an optional mode and a unit test that checks the attention weights of each pillar sum to 1."

---

## DC-E-08: Lidar backbone (UNet, stride-1 stem, strides 4/32, no neck)

**Code:** `LUNET/:48-163`; `LENC/:76-99,151-160`; `xtorch/src/xtorch/nn/backbones/unet.py:61-126` · **Config:** `output_strides` (GT (4, 32) `GT/:408` / lightweight (4,) `GT/:725` / default (2,) `LDEF/:65`), `use_bifpn` False, `bridge` None, `activation_function` hard_swish

### What is implemented
- **Encoder.** A 3 x 3x3 conv stem with 64 channels at **stride 1** on 2304 x 768, then ResNet stages of 128 (3 blocks), 256 (2), 384 (2), 384 (2), 384 (2) and 384 (2) channels, down to stride 64 (`LUNET/:48-101`).
- **Decoder.** Nearest-neighbour upsampling + conv + 2 ResNet blocks per level, down to stride 2 (`LUNET/:103-125`; `unet_up_conv_2d.py`).
- **Heads.** 1x1 heads at strides 2, 4, 8, 16 and 32 (`LUNET/:134-144`). Only 4 and 32 are returned (`LENC/:156-160`).
- **Size and cost (derivation).** About 46.8 M parameters.
  - Encoder about 0.98 TMAC, of which 0.20 TMAC is the stride-1 stem.
  - Decoder about 0.46 TMAC, of which about 0.14 TMAC is the stride-2 level that only feeds the unused stride-2 head. This adds magnitude to F-17.
  - The stride-1 stem output is only the input of the stride-2 encoder stage; it is never used as a skip, because the decoder stops at stride 2.

### Options
| Option | Used by | Pros | Cons |
|---|---|---|---|
| **Implemented:** dense UNet, full-res stem | project | Large receptive field (s64); fine s4 output | ~1.4 TMAC on mostly empty cells; s2 level wasted; activation memory needs checkpointing on H100 |
| Strided stem (stride 2 or 4) + same UNet | PointPillars/CenterPoint-pillar (stride-2 or 4 first block) | 4-16x cheaper stem; frees budget for multi-sweep | Fine-detail risk at 0.125 m (inference: the pillar size already sets the detail) |
| ResNet + FPN / SECOND-FPN | SECOND, CenterPoint, DLE in this repository | Standard | Less context than UNet |
| BiFPN neck on the UNet (exists, `LENC/:90-99`) | EfficientDet | Multi-scale mixing | Loses strides 2 and 32 (`LENC/:91`), so GT (4, 32) would break |
| Large-kernel or sparse backbones | LargeKernel3D (Chen et al., CVPR 2023); VoxelNeXt | Receptive field without dense cost | New code |

### Verdict
- **GT:** **revisit.**
  - Stop the decoder at stride 4. This saves about 0.14 TMAC with no output change, because `output_strides` does not include 2.
  - Use a strided stem, or coarser pillars (0.16-0.2 m), to free compute for multi-sweep input and a stronger camera.
  - Add the middle stride 8 or 16 to the head (DC-F-07). It is already computed.
- **1v5r:** not applicable.

### Improvement options
1. Build the decoder only down to `min(output_strides)`. `LENC/:77` passes `backbone_strides=[2, 4, 8, 16, 32]`, and `LidarUNet` stops at `min(output_strides)` (`LUNET/:106-112`), so passing the configured strides instead would truncate it (code reading). Mind checkpoint compatibility.
2. Strided-stem ablation. Metric: per-range AP and small-object AP against GPU time per step.
3. Add a stride-8 lidar level to the head.

### How to observe it in the workbench
Encoder health of lidar s4/s32 (Sensors tab). Lidar level comparison in the Sampling Microscope. Not observable: compute or memory per stage (use a profiler outside the workbench).

### Ask an assistant
- "Using `#dc-e-08`, `MM/components/lidar/lidar_encoder.py:76-160` and `lidar_unet.py:103-144`, change the backbone construction so that the decoder and stride heads are only built for strides >= min(output_strides), keep the checkpoint key names for the remaining modules, and add a test that GT (4, 32) yields the same output shapes."

---

## DC-E-09: Lidar temporal input (single sweep), intensity handling and pretraining

**Code:** `LCFG/:474-484` (single Velodyne stream); `ADEF/:32,60`; `PPV/:21-31,145-192` (delta_t normalisation ±0.1 s, intensity 0-255); `LENC/:131-145`, `DLE/:226-242` (`zero_out_intensity`); `LPV/:26-30` (DLE delta_t ±1 s) · **Config:** `zero_out_intensity` (GT False / `_fc1_innoviz` True `GT/:822` / DLE False `GT/:601-606`, F-08)

### What is implemented
- **One sweep.** The lidar input is one `REF_LIDAR` sweep (a Velodyne stream) with per-point intensity and `delta_t`.
- **What delta_t means.** The normaliser assumes "the reference lidar has frame rate as 10Hz, thus the maximal delta_t should be 100ms" (`PPV/:26-31`). So `delta_t` is the intra-sweep time offset to the reference timestamp, not a multi-sweep age.
- **No accumulation found.** No multi-sweep accumulation was found in the loader configs or the `loomy` package (repository search; inference that none exists elsewhere).
- **Intensity.** Intensity is scaled from 0-255 to [-1, 1]. `fc1_innoviz` zeroes it (different sensor). DLE resets it to unzeroed (F-08).
- **Pretraining.** None for lidar.

### Options
| Option | Used by | Pros | Cons |
|---|---|---|---|
| **Implemented:** single sweep | online single-frame detectors | Simple, no motion smear | Sparse far range; no velocity cue in the input |
| Past multi-sweep (ego-motion compensated, + time channel) | nuScenes standard (10 sweeps, CenterPoint); LEF (He et al., IROS 2023) | Denser points, velocity cue | Smear of moving objects (mitigated by the time channel) |
| **Past + future sweeps (offline)** | Offboard 3D detection / 3DAL (Qi et al., CVPR 2021); CTRL (Fan et al., ICCV 2023); DetZero (Ma et al., ICCV 2023); MPPNet (Chen et al., ECCV 2022) | Largest offline gains reported (dense observation, symmetric context) | Loader work; memory |
| Object-centric multi-frame refinement (second stage) | 3DAL, CTRL, DetZero | Track-level box refinement | A separate stage outside the encoder |
| Self-supervised lidar pretraining | Occupancy-MAE (Min et al., IEEE T-IV 2023); GD-MAE (Yang et al., CVPR 2023); BEV-MAE (Lin et al., AAAI 2024); UniPAD (Yang et al., CVPR 2024) | Uses the 95% unlabelled fleet data | Pretraining compute |
| Intensity per-sensor calibration / dropout | common practice | Robust to sensor changes | - |

### Verdict
- **GT:** **change, top priority.**
  - Multi-sweep accumulation with **future** sweeps is the main thing an offline encoder can do that an online one cannot.
  - Widen the time normalisation (for example to ±0.6 s), add an explicit sweep index or age channel, and compensate ego motion.
  - Keep the intensity for the Velodyne lidar. Learn an intensity embedding per sensor instead of zeroing it.
- **1v5r:** not applicable.

### Improvement options
1. **5 past + 5 future sweeps (about ±0.5 s)**, ego-motion compensated, with per-point `delta_t` in seconds and a symmetric normalisation.
   - Hypothesis: the largest single gain in far-range recall and velocity, and better recall of occluded or sparse objects.
   - Cost: about 10x points, so the voxeliser cost and memory rise; the dense UNet cost does not change.
   - Risk: smear of fast objects; the `delta_t` channel and a sparse backbone mitigate it.
   - Experiment: sweep counts {1, 3+0, 5+0, 5+5}; per-range recall, velocity error, centre error.
2. Fix the `delta_t` normalisation ranges between the PointPillars (±0.1 s) and DLE (±1 s) paths before step 1.
3. Self-supervised pretraining of the lidar encoder (masked occupancy or BEV-MAE) on unlabelled GT recordings, then fine-tune.

### How to observe it in the workbench
- Sensors tab S0 (points with a `delta_t` histogram) and S1 (points per pillar).
- Points-in-box vs range curves for TP/FN, comparing runs A and B in the Compare tab.
- Velocity error in Detections or Tracking.
- Not observable: per-sweep origin of points. That needs `delta_t` in the S0 capture; planned in the schema 1.2.

### Ask an assistant
- "Using `#dc-e-09`, find where REF_LIDAR points are loaded (`xtorch_common/.../loomy/config/input.py:474-484` and the Alliance lidar loader) and propose how to add ego-motion-compensated past and future sweeps with a `delta_t` channel, including the normalisation change in `pointpillars_voxelizer.py:21-31`."

---

## DC-E-10: The DLE deep lidar encoder variant

**Code:** `DLE/:80-251`; `MME/:482-494`; `LPV/:26-63`; `DPE/:63-200` · **Config:** `get_run_config_loomy_temporal_fc1_innoviz_gt_dle` (`GT/:566-606`): Innoviz layout re-gridded to 0.25 m, `output_strides=(2, 8)`, hard_swish, `zero_out_intensity=False`

### What is implemented
- **Architecture.** A FastPillars-style encoder (`DLE/:128`):
  - Pillars at 0.25 m; up to 10 points per pillar, prioritised by **intensity**; at most 80,000 pillars.
  - A 64-ch MAPE pillar MLP.
  - A bottleneck ResNet with (6, 6, 3, 1) blocks and widths (64, 128, 256, 384) x4.
  - An FPN with all levels at 64 channels.
- **Outputs.** Strides 2 and 8 on the pillar grid, which are 0.5 m and 2 m (derivation). About 10 M parameters and about 165 GMAC (derivation).
- **Issues.**
  - The registry name is misleading (F-08).
  - `use_activation_checkpointing` and `qat` are not plumbed: `DeepLidarEncoderParams` lacks the fields and `MME/:484-492` does not pass them.
  - In the voxel path, `zero_out_intensity` indexes the flattened per-pillar feature vector (§5).

### Options
| Option | Used by | Pros | Cons |
|---|---|---|---|
| **Implemented:** FastPillars-like ResNet + FPN | FastPillars (Zhou et al., arXiv 2023); release DRO code | 8x fewer MACs than the UNet; deployable; multi-scale | Pillar cap and intensity priority (see issues); no pretrained weights |
| UNet (GT default) | - | Large context | Cost |
| Sparse voxel backbone | DC-E-06 | Best quality | Dependency |

### Verdict
- **GT:** **keep as the "efficient lidar" baseline.** Use it to A/B test against the UNet on the default GT layout. That comparison is not done today (DLE only exists for Innoviz).
  - Fix the voxel cap: 80,000 pillars out of 454,656 cells may truncate dense near-range data, and the intensity priority drops dark, low-reflectivity objects first (inference; measure the occupancy).
  - Fix the voxel-path intensity zeroing.
- **1v5r:** a candidate if lidar ever comes online. It is QAT-able.

### Improvement options
1. Build DLE on the default GT layout (0.25 m pillars) and compare with the UNet at matched epochs. Metric: AP and centre error by range, and GPU-hours.
2. Log the number of non-empty pillars per frame against the 80,000 cap. Switch the priority to `delta_t` or random sampling.
3. Plumb `use_activation_checkpointing` and `qat` through `DeepLidarEncoderParams`.

### How to observe it in the workbench
Sensors tab S1: pillar occupancy and truncation (needs a counter of dropped pillars, not captured yet).

### Ask an assistant
- "Using `#dc-e-10` and `MM/components/lidar/deep_lidar_encoder.py:205-251`, fix `zero_out_intensity` for the pre-voxelised path so it zeroes the intensity of every point slot (feature layout `[..., num_points_per_voxel * in_channels]`), and add a unit test with two points per pillar."

---

## DC-E-11: Radar representation and point features

**Code:** `RPV/:41-58,61-296`; `ADEF/:62-95`; `DRE/:48-162` · **Config:** `RadarEncoderParams` (`RCFG/:41-70`; 1v5r `R1/:300-326`; 5v5r1l `GT/:421-430`). See **DC-R-01** for the grid, level and crop analysis; this record covers the per-point features and the voxeliser.

### What is implemented
- **Per-point features (10 per point).**
  - Offsets to the pillar centre.
  - Absolute x, y, z. z is normalised over 3·[zmin, zmax] ("point cloud range seems to not fit well for z yet", `RPV/:126-128`).
  - Radial distance.
  - Number of points.
  - **Radial velocity over ground**, clipped to ±50 m/s (`RPV/:223-226`).
  - **RCS**, over [-41, 35.2].
  - **delta_t**, over [-0.6, 0].
- **Normalisation.** All features are scaled to [0, 1] (`RPV/:259-296`).
- **Pillar selection.** Up to 10 points per pillar, prioritised by most recent `delta_t`; at most 10,000 pillars.
- **Not encoded.**
  - SNR: not loaded (`ADEF/:62-68`).
  - Sensor id and generation: loaded but excluded from the features (`RPV/:150-152`).
  - Velocity direction (azimuth) and per-point elevation validity: no explicit features.

### Options
| Option | Used by | Pros | Cons |
|---|---|---|---|
| **Implemented:** pillar grid with Doppler, RCS, dt | DRO (project); PointPillars-style radar in CRN (Kim et al., ICCV 2023), RCBEVDet (Lin et al., CVPR 2024) | Static shapes, QNN-proven | Radial velocity only; no SNR; position quantisation |
| RCS-aware scattering / dual-stream radar encoder | RadarBEVNet in RCBEVDet (CVPR 2024) | Spreads sparse points by RCS (size cue) | Extra ops |
| Radar PillarNet / point-pillar radar nets | RadarPillarNet in RCFusion (Zheng et al., IEEE Trans. Instrum. Meas., 2023); RPFA-Net (Xu et al., ITSC 2021) | Radar-specific pillar features | Mostly evaluated on 4D radar |
| Point-set / transformer radar encoders | RadarNet (Yang et al., ECCV 2020); Radar Transformer (Bai et al., Sensors 2021); RaCFormer (CVPR 2025) | Keep exact Doppler and geometry; velocity attention | Variable size; HTP-unfriendly (DC-R-01) |
| Add SNR, sensor id embedding, azimuth (cos, sin) of the line of sight | common practice (inference) | Ghost suppression; per-sensor calibration | Loader change; 1v5r input layout and QNN buffers must match the "PACE mono repo" (`ADEF/:81-82`) |

### Verdict
- **GT (5v5r1l):** **revisit.** Radar mainly adds velocity and far-range evidence in GT. Add SNR and the line-of-sight direction. Remove the online latency rule (DC-E-13).
- **1v5r:** **revisit with care.** Feature changes alter the on-target buffer contract (`ADEF/:81-82`). Test offline first: SNR (if available), the line-of-sight unit vector, and a sensor-id embedding.

### Improvement options
1. Feature ablation (1v5r and 5v5r1l): +SNR, +line-of-sight (cos, sin), +sensor embedding. Metric: radar-only sector AP (outside ±55.8°), FP rate (ghosts), velocity error.
2. Replace the 3·z normalisation with the measured z statistics. This is cheap.

### How to observe it in the workbench
Sensors tab: RCS, v_r and delta_t histograms; Doppler vs azimuth scatter (ghost and mover identification); FP card "radar ghost candidate". This is planned for the GT layout. 1v5r capture is not supported yet (DC-R-01).

### Ask an assistant
- "Using `#dc-e-11` and `MM/components/radar/nn/voxelizers/radar_pypillars_voxelizer.py:41-296`, list what must change (loader features, `DroGridFeatureIndex`, normalisation, `in_channels`, QNN buffer contract) to add an SNR feature, and which tests cover each part."

---

## DC-E-12: Radar backbone (DRO LH5ResNet + FPN) and output level

**Code:** `LH5/:84-95,133-217`; `FPN/:211-221,281-457`; `DPE/:63-200`; `EPS/:26-47` · **Config:** `model_type=DRO_RELEASE`, `qat` (1v5r True `R1/:304` / GT False), `crop_feature_map_from_level` (1v5r 1 `S1/:239` / release 2 `RT/:1396`), `radar_data_id` (1v5r HALF / GT QUARTER)

### What is implemented
- **Backbone.** A 2-conv stem at stride 1 and 4 bottleneck stages with max-pool downsampling, widths (32, 32, 64, 128) x4 (`LH5/:84-95`; `residual_layer.py:65-67`).
- **Neck.** An FPN with ReLU6 adds and outputs (32, 64, 64, 32, 64) at strides 1, 2, 4, 8 (and 16, not exported) (`FPN/:218-227`). Crop behaviour is in DC-R-01.
- **Size (derivation).** About 1.5 M parameters; about 5.6 GMAC in 1v5r and about 22 GMAC in 5v5r1l.
- **Training.** QAT through fake-quant on adds and upsampling in 1v5r. No pretrained init.

### Options
| Option | Used by | Pros | Cons |
|---|---|---|---|
| **Implemented:** small pillar ResNet + FPN | DRO (project) | Cheap, QAT, shared with release occupancy | Small receptive field relative to 288 m at 0.5 m cells (inference); no temporal BEV |
| Larger / HPO model (`DRO_HPO_OPTIMIZED`) | `LH5/:120-129` | Existing variant | Swish (QNN cost) |
| Radar UNet (`NvRadarNet`, legacy) | NVRadarNet (Popov et al., ICRA 2023) | Exists in the repository | Unused, untested in this path |
| Temporal BEV radar memory | RCBEVDet temporal; BEV temporal aggregator in this repository (`MME/:888+`) | Accumulates evidence beyond 0.6 s | Extra state |

### Verdict
- **GT (5v5r1l):** **revisit.** The radar map is sampled at 1 m, but the voxels are 0.25 m. Use 0.5 m voxels (as in 1v5r) or sample a finer level (DC-R-01). A bigger radar backbone is cheap offline.
- **1v5r:** **keep.** Test two levels and HALF vs QUARTER (DC-R-01). A larger receptive field (one more stage) is a low-cost option.

### Improvement options
1. 1v5r: `DRO_HPO_OPTIMIZED` or a deeper last stage at matched latency.
2. GT 5v5r1l: 0.5 m voxels and a larger stem.

### How to observe it in the workbench
Not observable yet for 1v5r. For 5v5r1l the radar map statistics would be in the Sensors tab S2 once radar capture exists.

### Ask an assistant
- "Using `#dc-e-12` and `MM/components/pointcloud/nn/backbones/lh5_resnet.py`, estimate the parameters, MACs and receptive field of `DRO_RELEASE` vs `DRO_HPO_OPTIMIZED` on the 576 x 192 grid, and list the QNN-relevant op differences (swish, channel counts)."

---

## DC-E-13: Multi-sweep radar, time window and latency rule

**Code:** `RPV/:107-113,161-256`; `ADEF/:70-95` · **Config:** `accumulation_window` = `RADAR_ACCUMULATION_WINDOW_SECONDS` [-0.6, 0.0] s (`ADEF/:78`), `RADAR_ACCUMULATION_FRAMES_PER_SENSOR=6` (`ADEF/:79`), `RADAR_LATENCY_SECONDS` {Gen5: -0.08, Gen7: -0.01} (`ADEF/:92-95`)

### What is implemented
- **Frames kept.** For each sensor, only the **6 most recent distinct `delta_t` values** at or below the generation latency are kept: points with `delta_t <= -0.08 s` for Gen5 (`RPV/:206-220`).
- **Window.** All points must lie in [-0.6, 0] s.
- **One generation per cloud.** The code asserts a single generation, and a mixed generation falls back to Gen7 (`RPV/:180-193`).
- **Comment vs value.** The comment describes a shifted range of [-0.6, -0.08], but the value is [-0.6, 0.0]; the shift is implemented by the latency rule instead (`ADEF/:70-79`).

### Options
| Option | Used by | Pros | Cons |
|---|---|---|---|
| **Implemented:** past 6 frames, latency-shifted | in-vehicle timing emulation | Train/test parity for online use | In GT the freshest 80 ms (Gen5) and all future frames are discarded |
| Symmetric past + future window (offline) | offline auto-labelling practice | More points around the label time | Loader support for future radar |
| Longer window + temporal BEV | RCBEVDet; CRN | More evidence | Smear of movers |
| Velocity-compensated accumulation (using Doppler or track velocity) | offline refinement (inference) | Reduces smear | Requires associations |

### Verdict
- **GT (5v5r1l):** **change.** Drop the latency rule (latency 0) and use a symmetric window (for example ±0.3-0.6 s) with signed `delta_t`. This is purely beneficial offline (hypothesis).
- **1v5r:** **keep** (it emulates the in-vehicle latency). Verify that the latency values match the deployed timing.

### Improvement options
1. Add a consumer-specific `latency_seconds_lut` override and a future window for GT. Metric: velocity error and far-range recall in 5v5r1l.

### How to observe it in the workbench
Sensors tab: `delta_t` histogram per sensor (S0), which should show the kept frames.

### Ask an assistant
- "Using `#dc-e-13` and `radar_pypillars_voxelizer.py:161-256`, make the latency table and accumulation window configurable per run config (keeping the current defaults) so the GT 5v5r1l config can use a symmetric window without latency shift."

---

## DC-E-14: Radar-specific encoder alternatives

**Code:** as DC-E-11 and DC-E-12 · **Config:** n/a

### What is implemented
A generic pillar CNN (the same `DeepPointCloudEncoder` serves lidar DLE and radar, `DPE/:63-73`). No radar-specific operators.

### Options
| Option | Used by | Pros | Cons |
|---|---|---|---|
| **Implemented:** generic pillar CNN | DRO | Shared code, QNN | Ignores radar specifics (Doppler geometry, RCS spread, multipath) |
| RadarBEVNet (dual-stream point + transformer, RCS-aware scatter) | RCBEVDet (CVPR 2024) | Reported gains on nuScenes radar-camera | Attention ops; HTP cost |
| Radar-camera cross-attention at encoder level | CRN (ICCV 2023); RCM-Fusion (Kim et al., ICRA 2024) | Uses camera semantics to filter radar | Encoder-level fusion (DC-E-15) |
| Radar distillation from lidar | RadarDistill (Bang et al., CVPR 2024); CRKD (Zhao et al., CVPR 2024) | Better radar features at no runtime cost | Needs lidar teacher, which GT provides |

### Verdict
- **GT:** low priority (lidar dominates).
- **1v5r:** **revisit.** **Lidar-to-radar feature distillation** from the GT model is the most promising radar upgrade with no runtime cost (hypothesis, supported by RadarDistill and CRKD).

### Improvement options
1. Distil the GT lidar BEV s4 features (or the fused query features) into the 1v5r radar FPN output, during 1v5r training on recordings that have lidar. Metric: radar-only sector AP and velocity error. Cost: training only.

### How to observe it in the workbench
The Compare tab between 1v5r runs with and without distillation (once 1v5r capture exists).

### Ask an assistant
- "Using `#dc-e-14`, outline a training-only distillation loss between a frozen GT lidar encoder (`LidarBevEncoder`, stride 4) and the 1v5r radar `RADAR_HALF_RES` map, including the resampling between the 0.5 m and 1 m grids and the data requirement (REF_LIDAR in 1v5r training data)."

---

## DC-E-15: Encoder-level fusion vs late sampling fusion

**Code:** `MME/:148-227,818-887` (`CameraRadarBevAggregator`, BEV fusion setup); `SD/deformable_cross_attention.py:603-613` (fixed sum) · **Config:** `enable_multimodal_bev_fusion` (False in SDT `SDT/:201`, inherited by GT and 1v5r / release True `RT/:1682`), `camera_encoder_split_config` CAM

### What is implemented
- **Independent encoders.** Every sensor is encoded independently. Fusion happens only in the decoder: per-query samples are embedded and summed (DC-F-06).
- **Release alternative.** The release model fuses camera BEV and radar BEV in the encoder (concat + conv), but sparse detection turns this off.

### Options
| Option | Used by | Pros | Cons |
|---|---|---|---|
| **Implemented:** late, query-level sampling fusion | FUTR3D; DeformFusion-style; CMT | Modular; sensor dropout is easy; scales with queries | Each sensor is encoded without context from the others; no cross-sensor feature correction |
| BEV-level fusion (concat/conv) | BEVFusion (Liu et al., ICRA 2023; Liang et al., NeurIPS 2022) | Dense, simple, strong | Needs camera BEV lifting (DC-E-05); large memory at the GT layout |
| Lidar-guided camera features (depth from lidar, painting) | PointPainting (Vora et al., CVPR 2020); MVP (Yin et al., NeurIPS 2021) | Strong for small and far objects in offline GT | Coupled pipelines |
| Bidirectional encoder interaction | DeepInteraction (Yang et al., NeurIPS 2022); IS-Fusion (Yin et al., CVPR 2024) | Best reported fusion | Complex |

### Verdict
- **GT:** **keep late fusion; add targeted early fusion.**
  1. Lidar depth supervision of the camera features (DC-E-05).
  2. Optionally, virtual points: camera-detected far objects lifted with lidar depth (MVP-style) for far range.
- **1v5r:** **keep.** Late fusion avoids BEV lifting cost. Radar-camera encoder fusion (CRN-like) is an expensive option with an uncertain QNN cost.

### Improvement options
1. GT: depth-supervised camera features (training only).
2. GT: MVP-style virtual points for objects beyond the lidar range. This is a research item.

### How to observe it in the workbench
Sampling Microscope sensor contributions (which sensor dominates per query); FN cards with `lidar_points` ≈ 0 and `cams_visible` > 0 (the camera-only evidence class).

### Ask an assistant
- "Using `#dc-e-15`, compare the memory and compute of a BEVFusion-style camera BEV branch at the GT layout (288 x 96 m, 0.5 m) with the current late-fusion path, using the shapes in `docs/ground_truth/05_feature_extraction_and_sampling.md` §1."

---

## DC-E-16: Encoder training regime (checkpointing, freezing, BN, augmentation)

**Code:** `YOLO/:346-348`; `LENC/:113-115`; `DPE/:147-151`; `GT/:257-259`; `MME/:364-448` (static vs dynamic radar graph); `CAMB/:285-293` (BN affine freeze, ResNet) · **Config:** `use_activation_checkpointing` (GT H100 True / H200 False), `freeze_encoder_weights_patterns`, `trainable_module_name_patterns` (`TRC/`), `use_static_compute_graph` (`RCFG/:63-70`)

### What is implemented
- **Activation checkpointing.** Per encoder, on H100 only. It covers the YOLO backbone, not the BiFPN or the final convs. DLE cannot enable it.
- **Freezing.** Freeze and trainable patterns exist in the training config. GT does not use them (inference: not set in `GT/`).
- **Normalisation.** All encoders use BatchNorm with per-GPU batch 6 (H100). Under modality dropout, BN running statistics see zeroed or invalid samples, except in the experimental dynamic radar graph (`MME/:395-438`).

### Verdict
- **GT:** **revisit for a foundation backbone.** Use LayerNorm backbones (ConvNeXt, ViT), or freeze BN statistics. Use layer-wise LR decay. Use activation checkpointing per stage. Note the owner's warning that a gradient gate inside DDP does not save compute (§4).
- **1v5r:** keep.

### Improvement options
1. Set the BN freeze policy explicitly when fine-tuning pretrained encoders. `requires_grad=False` does not freeze running statistics (also noted by the owner's study).
2. Camera augmentations for GT: photometric, and image-space crop/scale with consistent intrinsics. Not analysed here; check the Loomy transforms.

### How to observe it in the workbench
Encoder health over training checkpoints (Compare tab across checkpoints).

### Ask an assistant
- "Using `#dc-e-16` and `MM/configs/train.py` (`freeze_encoder_weights_patterns`, `trainable_module_name_patterns`), write the config needed to freeze the camera backbone BN statistics and parameters for the first N steps without changing the DDP graph, and a test that checks buffers stay unchanged."

---

## 3. Recommendations

### 3.1 Best GT encoder stack (quality first)

| Rank | Change | Expected effect (hypothesis) | Cost | Risk |
|---|---|---|---|---|
| 1 | **Multi-sweep lidar, past + future** (for example 5+5 sweeps, ego-motion compensated, signed `delta_t`), DC-E-09 | Largest gain in far-range recall, occluded-object recall and velocity; offboard detectors report large multi-frame gains | Loader and voxeliser memory (~10x points) | Mover smear; label time alignment |
| 2 | **Foundation camera backbone** (DINOv3 ConvNeXt-S, then B; later ViT-L + simple pyramid), two levels per camera, 128-256 ch, **2D/depth auxiliary supervision**, DC-E-01/02/05 | Far-range (>120 m) and small-object recall, classification and light states; camera-only regions | ~3-10x camera compute; memory at 1536^2 x 4 | Gains masked by lidar in global mAP; needs strata |
| 3 | **Sparse lidar backbone with height** (VoxelNeXt/CenterPoint-voxel, or DSVT/PTv3 with flash attention); fallback: multi-z pillars + strided stem, DC-E-06/08 | Lower centre/size/yaw error, VRU AP; frees compute | New dependency or new code | Integration and debug time |
| 4 | **Self-supervised pretraining on fleet data**: lidar (BEV-MAE, Occupancy-MAE, Sonata for PTv3), camera (continued DINO), DC-E-04/09 | Better convergence and robustness | Pretraining compute | Engineering |
| 5 | **TTA and ensembles**: BEV flip and rotation TTA; 2-3 model ensemble (different seeds, sweeps or backbones) merged with Weighted Boxes Fusion (Solovyev et al., Image and Vision Computing 2021) or track-level fusion | +recall and calibration, the standard practice in offline labelling | Nx inference (acceptable offline) | Track ID consistency across ensemble members needs a merge step |
| 6 | Radar in GT for velocity (5v5r1l) with no latency rule and a symmetric window, DC-E-13 | Better velocity of far movers | Small | Radar ghosts |
| 7 | Clean-ups: stop the UNet at stride 4, add a stride-8 lidar level, fix the MAPE softmax intent, widen camera channels (DC-E-07/08) | Small gains, less compute | Low | Checkpoint compatibility |

### 3.2 Best online stack (1v5r, latency and QNN)

| Rank | Change | Expected effect (hypothesis) | Cost | Risk |
|---|---|---|---|---|
| 1 | **FC1 sampled at stride 16** (or 16+32), DC-E-02 | Lateral and far accuracy, small VRUs in the FC1 sector | One 1x1 conv + bandwidth; profile on HTP | Quantisation override node names (DC-R-08) |
| 2 | **Distillation from GT**: camera feature KD (GT foundation encoder to YOLO s16/s32) and lidar-to-radar BEV KD (DC-E-14); CRKD (CVPR 2024), RadarDistill (CVPR 2024), DistillBEV (Wang et al., ICCV 2023) | Better features at no runtime cost | Training only; needs lidar recordings | Teacher/student resolution alignment |
| 3 | Radar feature enrichment (SNR, line-of-sight, sensor embedding) + HALF vs QUARTER and two-level A/B (DC-E-11, DC-R-01) | Fewer ghosts, better radar-only sector | Loader + buffer contract | QNN buffer parity with the external repository (`ADEF/:81-82`) |
| 4 | QNN-friendly backbone search at matched latency (MobileNetV4 in `xtorch`, RegNet, YOLO width variants) | Modest | Integration | Low return if 1-2 succeed |
| 5 | Keep: YOLOv4-tiny ReLU6, DRO QAT, late sampling fusion, 6-frame radar with latency emulation | - | - | - |

### 3.3 Experiment plan

Common protocol:
- Fixed data splits.
- Evaluation on `alliance_manual_labels` (evil), plus the torch eval split.
- Same budget for the arm and its control.
- At least 2 seeds for decisions; report the variation.

Metrics are always broken down by **range bins** (the evil distance bins 0/40/80/120/160/200 m, `pr_auc[dist=...]`). They include:
- **Small-object classes** (Pedestrian, RidableVehicle, Animal).
- **Localisation**: centre-distance, size and yaw RMSE per class.
- **Velocity error**.
- **Tracking**: HOTA and ID switches.
- For 1v5r additionally: the **FC1 sector vs radar-only sector** split (`S1/:397-403`), **HTP latency** and the **QNN vs torch delta**.

| ID | Consumer | Arm vs control | Primary metric | Strata and workbench views that validate the hypothesis |
|---|---|---|---|---|
| X-E1 | GT | Lidar sweeps {1, 5+0, 5+5} | Recall at 120-200 m; velocity error | FN cards: `lidar_points` vs `lidar_points_expected` before/after; Sensors S0 `delta_t` histogram; points-in-box vs range curve (Compare) |
| X-E2 | GT | YOLO vs DINOv3 ConvNeXt-S (owner's study, matched budget) | AP at >120 m; classification confusion; centre error for camera-dominated objects | Sampling Microscope camera contribution share; FN cards with `lidar_points` < 5 and `cams_visible` >= 1; encoder health S2 on camera maps |
| X-E3 | GT | Focal heads off vs on (with each backbone) | Small-object AP | Same as X-E2; convergence speed |
| X-E4 | GT | Camera 1 level / 64 ch vs 2 levels / 128 ch | Far AP; size and yaw RMSE of LargeVehicle | Sampling Microscope per-level contributions |
| X-E5 | GT | UNet vs DLE vs sparse voxel (same layout) | Centre and size RMSE; VRU AP; GPU-hours | Sensors S1 occupancy; lidar level comparison |
| X-E6 | GT | MAPE channel-softmax vs point-softmax vs max-only | Small-object AP | S2 channel statistics vs points per pillar |
| X-E7 | GT | Lidar SSL pretraining vs scratch | AP after a fixed short fine-tune | Training curves; Compare |
| X-E8 | GT | Single model vs TTA vs 3-model ensemble (WBF) | Recall at fixed precision; ID switches | Compare tab: appeared/disappeared detections; Tracking tab |
| X-E9 | 1v5r | FC1 stride 32 vs 16 vs 16+32 | FC1-sector AP for Pedestrian/RidableVehicle at 40-120 m; latency | 1v5r capture needed (not supported yet); until then the torch eval metrics |
| X-E10 | 1v5r | No KD vs camera KD vs radar KD | Radar-only sector AP; velocity error | Same; QNN vs torch delta |
| X-E11 | 1v5r / 5v5r1l | Radar features +SNR/LOS/sensor | FP rate in radar-only sector | Sensors tab Doppler vs azimuth; FP card "radar ghost candidate" |
| X-E12 | 5v5r1l | Latency rule on vs off; past vs symmetric window | Velocity error of movers > 80 m | Sensors S0 radar `delta_t` histogram |

Gate: an arm is promoted only if it beats its control on the primary metric by a margin agreed in advance, without per-class or per-range regressions beyond an agreed limit. This aligns with the owner's gate design in §4.

---

## 4. Alignment with the owner's ongoing ConvNeXt study

**Source:** `project/tmp/scripts_collection/_dev/_feature/foundation_model_camera_encoder_v2/` (**the owner's ongoing study**, read-only; it does **not** describe the reference codebase snapshot). Files: `README.md`, `studies/staged_training_plan.md`, `studies/cw47_baseline_comparison.md`, `stage_expectations/README.md`, and two forensic dossiers in `stage_study/`.

### 4.1 What the study is and where it stands
- **Goal.** Replace both camera branches (TV and FC1) of the GT temporal model with **DINOv3 ConvNeXt-Small**, keeping the detector and lidar. The study uses a staged unfreezing:
  - Stage 0: frozen backbone; train the head, neck and projections.
  - Stage 1: release C3.
  - Stage 2: release C2-C3.
  - Stage 3: add lidar adaptation (in practice the whole lidar encoder at a 0.1x LR).
  - Stage 4 and an optional stage: joint fine-tuning.
- **Implementation (as described by the study).**
  - Config `sparse_detection_temporal_ground_truth_loomy_dinov3_convnext_small`, with a `DinoV3TrainingStage` enum in the GT model config.
  - Branch `feature/cam-encoder-investigations-squashed-rebased-25-11`, commit `e880695f9fc0` (from the Stage 0 dossier).
  - **None of this is in the reference snapshot.** A search outside `tmp/` finds no `dinov3` or `convnext`.
- **Results so far (owner's records).**
  - Stage 0 completed: mAP 0.7442, f1 0.7968 (P 0.8202 / R 0.7764), mean centre distance 0.399 m, mean yaw similarity 0.968.
  - The **same-protocol baseline evaluation of the input checkpoint is still missing**, so "≥ baseline" is unverified.
  - Stages 1 and 2 have been trained; their evaluations are pending or not recorded.
  - Stage 3 is pending.
- **Study's own caveats.**
  - The budget is a pilot: CW47 is about 0.55% of the baseline optimizer updates (the study's budget note; the later expectations file lists 2-3 epochs x 2,000 micro-batches per stage).
  - There is no matched YOLO baseline yet.
  - Checkpoint selection is blind (`limit_val_batches=0`), so promotion must come from offline evaluation.
  - Scheduler details: the cosine `T_0` covers the whole job, there is one scalar `eta_min` for all groups, and there is a warm-up plateau.
  - The gradient gate keeps frozen parameters in the DDP graph, so it saves no compute.
  - BN buffers need explicit freezing.
  - In Stage 0, the uncertainty-weighted loss term (`uloss`) dominates and rises (dossier E-P1..P5).

### 4.2 What it already covers that this study recommends
- DC-E-01 option 1 (a foundation ConvNeXt camera backbone for GT) and DC-E-04 (foundation pretraining) are exactly the study's subject.
- Controlled staged adaptation, parameter and buffer manifests, and promotion gates match the experiment protocol in §3.3.

### 4.3 Gaps relative to this encoder study (suggestions)
1. **Isolate the camera effect.** Lidar dominates GT localisation. Report AP and recall by range (>120 m), and on strata with few lidar points (`lidar_points` < 5) or camera-only evidence. Also run a **camera-only GT** evaluation (`_camera_only` variant exists, `GT/:557-561`). Otherwise a real camera gain may not show in global mAP (hypothesis).
2. **Interface width and levels.** If the study keeps the 64-ch, one-level interface (TV s16, FC1 s8), ConvNeXt features (C2 = 384 ch at s16, C1 = 192 ch at s8 for -S) are squeezed to 64. Test 128-256 ch and two levels (DC-E-02).
3. **2D supervision.** GT has focal heads off. A new backbone trained only through single-point sampling gets a sparse gradient (DC-E-01 option 3). Enabling the focal heads during Stage 0-2 is a cheap arm.
4. **Matched YOLO baseline and init audit.** Confirm what the YOLO baseline's cameras were initialised from (DC-E-04: the init may be `None` without the AzureML variable; ReLU vs ReLU6 mismatch).
5. **Input format.** The YOLO path takes YUV420 with `space_to_depth`. DINOv3 expects normalised RGB at stride 1. Record the YUV->RGB conversion and normalisation used, and its parity between train and eval.
6. **Compute and memory.** ConvNeXt-S at 1536^2 x 4 TV + 1280 x 2304 FC1 is of the order of 2 TMAC per frame. Inference: ~8.7 GFLOPs at 224^2 scaled by pixel count, so it is comparable to the lidar UNet. The A6000 tests in the study peak at 28-48 GiB at micro-batch 1-2.
7. **Stage 3 scope.** The study adapts the whole lidar encoder, because late lidar block names are unverified. DC-E-08 gives the UNet structure: encoder levels s1..s64 and decoder levels s32..s2, with heads at `_stride_heads.out_stride_{4,32}` (`LUNET/:48-144`), from which a "late lidar" split can be defined.
8. **Online transfer.** The study is GT-only. For 1v5r, ConvNeXt (GELU and LayerNorm) is a QNN risk. Use the GT ConvNeXt as the **teacher** for 1v5r distillation (§3.2, rank 2).

### 4.4 How a ConvNeXt encoder plugs into this codebase's camera interface (read-only analysis, no code changes)
1. **Enum and config.**
   - Add a value to `EncoderBackboneType` (`CBC/:34-43`).
   - `CameraBackboneConfig` fields that apply: `output_encoding_channels` (strides to export and their channels), `bifpn_channels` (neck width; also the `in_channels` of the final 1x1 convs), `neck`, `use_activation_checkpointing`, `compile_backbone`, `use_image_normalization`, `normalizer_scale` and `normalizer_offset` (`CBC/:46-77`).
   - The `yolo_topology_parameters` field is YOLO-specific and would be ignored.
2. **Dispatcher.**
   - Add a branch in `CameraBackbone.__init__` (`CAMB/:495-523`).
   - `ResNetEncoder` (`CAMB/:255-471`) is the template: it returns `CameraBackboneFeatures(image_features=MultiStrideFeatures, encoded_features=MultiStrideFeatures)` with `_to_final_encoding_convs` keyed by `OutputStride.name`.
   - It must implement `compile_backbone()` (`CAMB/:526-527`).
   - It must accept `(..., C, H, W)` and flatten the leading dimensions (`CAMB/:378-388`). That is how the 4 TV views share one backbone (DC-E-03).
3. **Neck.**
   - `ModifiedBiFPNWithAlignedInputs(in_channels=<ConvNeXt stage widths>, bifpn_channels, num_modules=len(levels))` is used exactly as in `ResNetEncoder` (`CAMB/:319-324`). The number of levels must equal `len(in_channels)` (`modified_bifpn.py:404-405`).
   - ConvNeXt gives strides 4-32 natively; the YOLO path feeds strides 8-128 (`MFY/:187-195`). For TV s16 and FC1 s8, levels s8/s16/s32 (+ an optional pooled s64) suffice.
4. **Inputs and masks.**
   - The YOLO path converts YUV with `Yuv420Adapter` and uses occlusion masks (`MFY/:63-64,165-182`).
   - The ResNet path drops masks (`CAMB/:546-553`) and casts to float32 (`CAMB/:385`). A ConvNeXt path needs YUV->RGB and ImageNet or DINOv3 normalisation, and must either drop or apply the masks.
   - `CameraBackboneConfig.is_yuv` (`CBC/:91-100`) tells which input format the loader provides.
5. **Multifocal.** The ResNet path rejects `multifocal_view_config` (`CAMB/:510-512`). This is fine for GT (monofocal) but blocks the 1v5r trifocal FC1.
6. **Head side.** `camera_in_channels` (`TC/:330,409`) must equal the exported channel count; the `CameraEmbedder` input is 64 today. `head_config.camera_strides` must be in `output_encoding_channels`, otherwise finalize raises (`CBK/:218-257`; `SD/task.py:260-268`).
7. **Weights.**
   - Pretrained backbone weights can come from a dedicated loader. Alternatively, keep loading the multimodal checkpoint with `pretrained_weights_exclude_patterns` for the backbone keys (`TRC/`, "dropped before the weights are applied"). The owner's Stage 0 does exactly this.
   - The `YoloEncoder` checkpoint mapper (`CAMB/:226-231`) and `IGNORE_SHAPE_AND_DTYPE_MISMATCHES` should not be relied on for cross-architecture merges, as the study also notes.
8. **BEV path.** Not used in GT (`MultiviewSplit.CAM`). If enabled, `BevTransformation(input_feature_channels=bifpn_channels)` (`CAMN/:184-196`) would consume the neck width.

---

## 5. Candidate code-level issues found in this study (no F-numbers; to triage into `11_findings.md`)

| # | Location | Observation | Possible impact | Confidence |
|---|---|---|---|---|
| 1 → F-86 | `PPV/:363-386`; `EPS/:353-354` | The MAPE "attention" softmax runs over **channels** (`dim=-1` / `dim=1`), not over the points in a pillar. The attention term then scales with the point count and is combined with the max as `(max + sum)/2` | Pillar features depend on density; MAPE likely does not do what the paper describes (verify against FastPillars) | Medium (code verified; the paper's intent should be checked) |
| 2 → F-17 | `LENC/:77`; `LUNET/:103-125` | `LidarEncoder` always builds the UNet decoder and heads down to **stride 2** (`backbone_strides=[2..32]`), even though GT consumes only 4 and 32 | About 0.14 TMAC per sample wasted at stride 2 (derivation), on top of F-17's unused heads | High (code), magnitude derived |
| 3 → F-87 | `DLE/:236-242` | `zero_out_intensity` on pre-voxelised input does `voxel_features_enc[..., INTENSITY] *= 0`. The last dimension is `num_points_per_voxel * in_channels` (asserted `DPE/:176`), so only the **first point slot's** intensity is zeroed | Intensity leaks when the voxeliser runs outside the graph (export or pre-voxelised data) | High (code); relevance depends on use |
| 4 → F-88 | `DLE/:187-195`; `LPV/:63` | DLE keeps at most **80,000 pillars**, prioritised by **highest intensity**, on a 1184 x 384 grid. With `zero_out_intensity` in the point path the sort key is constant | Possible truncation of dense near range; low-reflectivity objects dropped first | Medium (inference; needs occupancy statistics) |
| 5 → F-89 | `MME/:482-494`; `LDEF/:125-139` | `DeepLidarEncoderParams` has no `use_activation_checkpointing`/`qat`, and `get_deep_lidar_encoder_config(qat=...)` is never passed one | DLE ignores the H100 memory policy (`GT/:257-259`) | High |
| 6 → F-90 | `RCFG/:49-55`; `MME/:232-265` | `RadarEncoderParams.normalization_feature_statistics` and `resolution_scale` are never consumed: `RadarBevEncoder` and `get_deep_radar_net_encoder_config` use the module constants | Config edits have no effect (silent) | High (no consumer found by search) |
| 7 → F-91 | `RPV/:183-193` | Empty point cloud: `numel()==0` goes to the `else` branch, so the generation is 7, although the comment says "fall back to 0". Mixed generations also map to 7 | Latency for empty clouds is irrelevant; for mixed fleets the latency rule may be wrong | Low |
| 8 → F-92 | `RPV/:206-220`; `ADEF/:92-95` | The online latency rule (drop the freshest 80 ms for Gen5) and the past-only window also apply to the **offline** GT `_5v5r1l` | GT discards the freshest and all future radar evidence | High (code); impact is a hypothesis |
| 9 → F-80 | `ADEF/:70-79` | Comment says the window is shifted to [-0.6, -0.08] s, but the value is [-0.6, 0.0] (the shift happens through the latency table) | Documentation drift | High (doc only) |
| 10 → F-93 | `PPV/:21-31`; `LPV/:26-30` | Lidar `delta_t` normalised to ±0.1 s (PointPillars, no clamp) vs ±1.0 s (DLE) | Any multi-sweep input would leave [-1, 1] in the UNet path; inconsistent semantics between encoders | High (code) |
| 11 → F-94 | `TRC/:67-93`; `GT/:270,277` | Camera init is `None` unless `AZUREML_DATAREFERENCE_ingest_init` is set. The TV init is a ReLU6 model while GT uses ReLU. The FC1 init is described as "bifocal" but is loaded with `strict=True` into a monofocal topology via the pickle path (`CAMB/:245-252`) | GT cameras may start from scratch, or from weights with a different non-linearity; possible load failure or silent difference | Medium (depends on the runtime environment) |
| 12 → F-95 | `CAMB/:302-305,443-447`; `:285-293` | `ResNetEncoder` (torchvision path) uses **one** `conv_align_torchresnet_to_out` for all 5 strides. It freezes BN affine parameters via `requires_grad=False`, but the running statistics still update in train mode | Only relevant if ResNet is chosen as the camera backbone | High (code) |
| 13 → F-96 | `YOLO/:346-348` | Activation checkpointing covers the YOLO backbone only, not the BiFPN neck and output convs | Memory at 1536^2 x 4 TV on H100 | Low |
| 14 → F-97 | `RPV/:126-128` | Radar z normalised over 3·[zmin, zmax] with a TODO ("seems to not fit well") | Compressed z dynamic range | Low |
| 15 → F-80 | `LENC/:121`; `PPV/:282` | Docstrings say "Bx Nx4 (x,y,z,i)" and "feature is 9D", but the code uses 5 input and 10 point features | Documentation drift | High (doc only) |

---

## 6. Open questions
1. Real GT runs: which camera init is applied (DC-E-04, issue 11), and with which activation?
2. Lidar: is any multi-sweep accumulation applied upstream of the Loomy loader (in the dataset build)? This search found none.
3. Radar: are the accumulated radar points ego-motion compensated in the dataset? Is SNR available in the raw data?
4. Pillar occupancy at 0.125 m (GT) and at 0.25 m (DLE): what fraction of cells is non-empty, and how often is the 80,000 cap hit?
5. The owner's study: the result of the same-protocol baseline evaluation. Which interface width and strides does the ConvNeXt branch export to the head?

---

## 7. References (title, venue, year)
- Camera backbones and pretraining:
  - YOLOv4: Optimal Speed and Accuracy of Object Detection, arXiv 2020.
  - Scaled-YOLOv4, CVPR 2021.
  - EfficientDet: Scalable and Efficient Object Detection, CVPR 2020.
  - Feature Pyramid Networks for Object Detection, CVPR 2017.
  - A ConvNet for the 2020s (ConvNeXt), CVPR 2022.
  - ConvNeXt V2, CVPR 2023.
  - DINOv2: Learning Robust Visual Features without Supervision, TMLR 2024.
  - DINOv3, Meta AI technical report, 2025.
  - An Image is Worth 16x16 Words (ViT), ICLR 2021.
  - Exploring Plain Vision Transformer Backbones for Object Detection (ViTDet), ECCV 2022.
  - Vision Transformer Adapter for Dense Predictions, ICLR 2023.
  - Designing Network Design Spaces (RegNet), CVPR 2020.
  - MobileNetV4, ECCV 2024.
  - RepVGG, CVPR 2021.
  - Is Pseudo-Lidar needed for Monocular 3D Object Detection? (DD3D), ICCV 2021.
- Camera 3D detection and BEV:
  - DETR3D, CoRL 2021.
  - PETR, ECCV 2022.
  - StreamPETR (Exploring Object-Centric Temporal Modeling for Efficient Multi-View 3D Object Detection), ICCV 2023.
  - Sparse4D, arXiv 2022/2023.
  - Far3D, AAAI 2024.
  - Lift, Splat, Shoot, ECCV 2020.
  - BEVDepth, AAAI 2023.
  - BEVFormer, ECCV 2022.
  - Simple-BEV, ICRA 2023.
  - Deformable DETR, ICLR 2021.
- Fusion:
  - BEVFusion (Liu et al.), ICRA 2023.
  - BEVFusion (Liang et al.), NeurIPS 2022.
  - FUTR3D, CVPR Workshops 2023.
  - Cross Modal Transformer (CMT), ICCV 2023.
  - DeepInteraction, NeurIPS 2022.
  - IS-Fusion, CVPR 2024.
  - PointPainting, CVPR 2020.
  - Multimodal Virtual Point 3D Detection (MVP), NeurIPS 2021.
- Lidar:
  - PointPillars, CVPR 2019.
  - SECOND, Sensors 2018.
  - Center-based 3D Object Detection and Tracking (CenterPoint), CVPR 2021.
  - VoxelNeXt, CVPR 2023.
  - PillarNet, ECCV 2022.
  - PillarNeXt, CVPR 2023.
  - FastPillars, arXiv 2023.
  - DSVT, CVPR 2023.
  - Embracing Single Stride 3D Object Detector with Sparse Transformer (SST), CVPR 2022.
  - Fully Sparse 3D Object Detection (FSD), NeurIPS 2022.
  - Point Transformer V3, CVPR 2024.
  - Sonata, CVPR 2025.
  - PointNet++, NeurIPS 2017.
  - PV-RCNN, CVPR 2020.
  - RangeDet, ICCV 2021.
  - LaserNet, CVPR 2019.
  - LargeKernel3D, CVPR 2023.
  - RandLA-Net, CVPR 2020.
- Offline and multi-frame lidar:
  - Offboard 3D Object Detection from Point Cloud Sequences (3DAL), CVPR 2021.
  - Once Detected, Never Lost (CTRL), ICCV 2023.
  - DetZero, ICCV 2023.
  - MPPNet, ECCV 2022.
  - LEF: Late-to-Early Temporal Fusion for LiDAR 3D Object Detection, IROS 2023.
- Lidar self-supervision:
  - Occupancy-MAE, IEEE T-IV 2023.
  - GD-MAE, CVPR 2023.
  - BEV-MAE, AAAI 2024.
  - UniPAD, CVPR 2024.
- Radar:
  - RadarNet: Exploiting Radar for Robust Perception of Dynamic Objects, ECCV 2020.
  - NVRadarNet, ICRA 2023.
  - CenterFusion, WACV 2021.
  - CRN: Camera Radar Net, ICCV 2023.
  - RCBEVDet, CVPR 2024.
  - RCM-Fusion, ICRA 2024.
  - RCFusion (RadarPillarNet), IEEE Trans. Instrumentation and Measurement 2023.
  - RPFA-Net, ITSC 2021.
  - Radar Transformer, Sensors 2021.
  - RaCFormer, CVPR 2025.
  - RadarDistill, CVPR 2024.
  - CRKD, CVPR 2024.
- Distillation and ensembling:
  - DistillBEV, ICCV 2023.
  - Weighted Boxes Fusion, Image and Vision Computing 2021.
