# 10 Glossary: online 1v5r

This page lists the terms specific to the 1v5r model, or terms that mean something different there. For shared terms, see `../ground_truth/10_glossary.md`. That covers sparse detection, fusion head, learned queries, memory tokens / TR, reference and sampling point, hybrid attention, multimodal deformable cross-attention, calibration embedding, DN, TrackIdManager, eviction, MemoryState, temporal training, UW, modality dropout, sum hard entropy, REL_ODOM, BEV, Loomy, DYO, evil, run mode and the TRACE tracer.

Aliases as in `01_architecture_overview.md`.

## Model and variants

| Term | Meaning |
|---|---|
| **1v5r** | "1 vision sensor + 5 radars": the FC1 front camera plus the 5-radar set `RADAR_ID_IN_5R` (`V5/model.py:247-250`; `RFT/:89`). The online, QNN-deployed camera-radar detector/tracker |
| **S1** | Design-study alias for `V5/model.py`: the SD-only 1v5r builders `sparse_detection_temporal_1v5r_loomy[_trifocal]` |
| **R1 / RT5** | The multi-task release builders `RT5/model.py` (occupancy mid-range + SD, `model=RELEASE`) |
| **Monofocal / mono** | FC1 as one cylindrical image (`CAMERA_FC1`, slot 0) (`V5/model.py:118-126`) |
| **Trifocal** | FC1 as three CNN views of the same imager: far crop, mid (a crop of the L1 wide view) and wide L2. Projection uses only the wide-view calibration (`V5/model.py:128-140`; `INP/:172-174`) |
| **FAR_CROP / WIDE_CROP / WIDE_L2** | `InputImageView` values `"far"`, `"mid"`, `"wide"`: 640 x 1152, 512 x 1408, 640 x 1152 training crops (`INP/:172-174`; `XC/config/input_configs.py:25-32`). Scale factors relative to L2: 4 / 2 / 1 (`INP/:203-210`) |
| **FC1 crops (QNN)** | On target, uncropped far (640 x 2304) and wide (1280 x 2304) images are supplied. The QNN graph crops them (YUV input rewriter). For QC calibration and evaluation the training crops are padded back (`INP/:121-126`; `XC/config/input_configs.py:121-161`; `convert_config.target_shapes/target_crops`, `V5/model.py:287-291`) |
| **WIDE (L1 wide) / OUTPUT_REF_VIEW** | The label and prediction reference view (`QD/:25`). Focal-loss strides are expressed relative to it: mono 32, trifocal 16 (derivation `TC/:226-233`) |
| **CAMERA_TV / TV** | The four surround cameras. Removed in 1v5r (`V5/model.py:315-325,406-413`) |

## Radar

| Term | Meaning |
|---|---|
| **MRR** | Mid-range radar, `RadarId.MRR_FRONT`. Front radar on Gen7, FOV ±70° (`RFT/:105`) |
| **LRR / LRR5** | Long-range radar. `LRR5_FRONT` (±40°) and `LRR5_REAR` ([140°, -140°]) are in the Gen5 FOV table (`RFT/:92-93`). `LRR_FRONT` / `LRR_REAR` appear in the variant lists but in no FOV table (`RFT/:45-86`) |
| **CR / corner radar** | `CR_FRONT_LEFT`, `CR_FRONT_RIGHT`, `CR_REAR_LEFT`, `CR_REAR_RIGHT`. Wider FOVs on Gen7 than on Gen5 (`RFT/:94-104`) |
| **CRF / CRR** | Corner-radar-front pair / corner-radar-rear pair, as used in variant names (`RFT/:109-117`) |
| **SRR** | Short-range side radar. Present in Gen7 recordings as the optional streams `radar_srr_side_left/right` (`loomy_usecases/src/loomy_usecases/ada/definitions.py:107-108`; `.../processors/radar_gen7_processor.py:24-40`). **Not part of 1v5r**: it appears in no `RadarId` variant list or FOV table (`RFT/:45-106`), so the 5R filter removes its points (inference: `RADAR_ID_IN_5R` excludes it) |
| **MRR rear (left/right)** | Optional Gen7 rear mid-range radars (`radar_mrr_rear_left/right`, same files). Also not part of 1v5r (inference, as above) |
| **Combined radar stream** | Loomy accumulates all radars of a recording into `radar_combined_gen5` (4 CR + LRR5 front + LRR5 rear) or `radar_combined_gen7` (4 CR + MRR front + optional MRR rear L/R + SRR side L/R) (`loomy_usecases/.../processors/radar_gen5_processor.py:23-33`; `radar_gen7_processor.py:24-40`). The model filters this down to 5R |
| **5R / `RADAR_ID_IN_5R`** | The radar ID set the model is built for. Defined in the external `data_formats` package, so its contents cannot be verified here. Reading (inference): front MRR/LRR5 + four corners. An existing unit test implies at least 6 members (`01` §Sensors) |
| **Radar generation (Gen5 / Gen7)** | Hardware generation, detected per frame from point feature `SENSOR_GENERATION` (exactly one generation per frame, `RFT/:319-338`). It selects the FOV table used for GT masking |
| **ModelVariant** | A named radar subset: `fc1_mrr_crf_crr` (all 5R), `fc1_crf_crr`, `fc1_mrr_crr`, `fc1_mrr_crf`, `fc1_crr`, `fc1_mrr` (`RFT/:109-127`) |
| **FixedRadarDropout** | Loader transform. It keeps only the points of a variant's sensors (others become NaN), masks GT boxes whose centre azimuth is outside FOV_FC1 (±60°) ∪ the active radar FOVs, and attaches `RadarDropoutInfo` (`RFT/:137-168,256-314,404-440`). In training and default eval it always uses the full 5R set (`RT/model.py:1051`) |
| **RandomRadarDropout / RadarVariantDropout** | Per-sensor or per-variant random versions of the same transform. They exist but are not active in any 1v5r config (`RFT/:345-401`; `RT5/model.py:909-912`) |
| **RadarDropoutInfo** | Active radar IDs (padded with -1) + generation, passed as a model input so torch metrics can drop predictions outside the sensed FOV (`RFT/:256-269`; `SD/fusion_head.py:517-520`) |
| **DRO / DRO_RELEASE** | Deep radar encoder model type: LH5 ResNet + FPN-like neck, out channels (32, 64, 64, 32, 64) (`lh5_fpn.py:218-227`) |
| **Radar pillars / voxels** | Radar points scattered into 0.5 m pillars on the 1 m layout (576 x 192) (derivation; `qnn_input_converter.py:284-288`). On QNN the voxels are computed in the dataloader and fed as `radar_voxel_feat_enc`, `radar_voxel_coords` |
| **RADAR_FULL/HALF/QUARTER/EIGHTH_RES** | FPN outputs at stride 1/2/4/8 of the pillar grid = 0.5/1/2/4 m (`MME/:334-339`; `INP/:157-162`). The 1v5r head uses **HALF** (1 m, 288 x 96 x 64) |
| **`crop_feature_map_from_level`** | FPN levels ≤ this value are cropped to the occupancy layout (`lh5_fpn.py:348-356`). 1v5r uses 1, so only FULL is cropped and HALF stays full-range (`V5/model.py:239`) |
| **Radar embedder / post-sampling projector** | `ConvBnAct2d(64→64)` on the whole HALF map, then a 1x1 `Conv2d(64→256)` on the sampled points only (`SD/head.py:169-176`; `radar_embed_dim=64`) |
| **Radar aux head / radar BEV head** | `BevAuxiliaryHead`: a CenterPoint-style heatmap head on the radar map. Grid 2 m (144 x 48), HeatmapNms 9 x 9 (8 m), 32 proposals. It has its own training loss. Its output is suppressed at inference (`TC/:289-295,396-405`; `SD/head.py:439-499`) |
| **Radar queries** | The top-32 aux-head peaks used as dynamic query reference points. Below score 0.01 or padded, they are moved to the origin. Content is zero unless ROI pooling is enabled. Prepended before the learned queries (`PAR/:211-215`; `SD/head.py:241-319`; `SD/fusion_head.py:932-941`) |
| **Radar-only modality dropout** | The head zeroes the radar map for about 10% of samples (11-step steady), never the camera (`droppable_modality_indices=(1,)`). GT is then restricted to camera-visible boxes (`V5/model.py:380-384`) |

## Head, outputs, metrics

| Term | Meaning |
|---|---|
| **R / Q / TR (1v5r)** | 32 radar queries, 256 learned queries, 192 memory tokens. 480 tokens per frame at inference (derivation) |
| **Focal head (FC1)** | Auxiliary 2D detection head on the FC1 feature map, one per camera. Training-only supervision, loss weights cls 2 / L1 5 / GIoU 2 / centre 10 (`TC/:385-394,502-511`) |
| **Subclasses** | `predict_subclasses=True`: 4 parent classes + 7 subclasses (bus, truck, train, other large vehicle, bicycle, motorbike, other ridable), 2 of them placeholders. K = 11 (`MM/common/data/dyo_label_utils.py:23-57`) |
| **FOV sector metrics** | Extra detection metrics per azimuth sector: `fc1` [-55.8°, 55.8°] (FC1 wide FOV, cylindrical) and `radar-only` [55.8°, -55.8°] (the 248.4° complement). Sectors are swept counter-clockwise; box centre azimuth from the ego origin (`V5/model.py:397-403`; `SD/task.py:1380-1395`) |
| **alliance_sequential** | The evil config selection used by 1v5r (`TC/:162`). GT uses `ground_truth` |

## Deployment and quantisation

| Term | Meaning |
|---|---|
| **QNN** | Qualcomm AI Engine Direct toolchain. 1v5r is converted for CPU and HTP backends (`RT/model.py:1770`) |
| **HTP** | Hexagon Tensor Processor, the NPU backend targeted on device |
| **SOC8650_V73 / SOC8797_V81 / SOC8620_V75** | Target SoC models in the convert config (`RT/model.py:1778-1782`). Bazel keys use `soc8650` (`SDT/model.py:266-270`) |
| **Deployable graph / partition** | Separately exported subgraphs: `SPARSE_DETECTION`, `RADAR`, `CAMERA` (`SDT/model.py:259-263`). The release adds `OCCUPANCY_MID` |
| **Bazel mapping** | Publish names `dyo_sparse_query_{camera_encoder,radar_encoder,sparse_detection}` (`SDT/model.py:266-270`). The same names are used by the 5-camera SD model (1V-C8) |
| **Layer name mappings** | Rename ONNX inputs/outputs to the deployment contract, e.g. `input_0`, `masks_0`, `radar_encoder_output`, `vision_image_space_feats_2` (`V5/model.py:83-103`; `LNM/`) |
| **Quantisation overrides** | A JSON-like dict (`version 0.5.0`) of `activation_encodings` / `param_encodings` that forces bitwidth (16 instead of 8), dtype or min/max for named ONNX tensors or regexes (`QD/:28-185`). 1v5r uses base + FC1 + radar (empty) + radar-query overrides (`V5/model.py:388-393`) |
| **16-bit islands** | Subgraphs kept at 16 bit in an 8-bit model: odometry and memory state, transformer decoder, prediction head, query embedder, top-k scores, radar head, calibration inputs (`QD/:43-170`) |
| **Op-counter keys** | Override keys such as `/model/sparse_detection/_fusion_head/Mul_2_output_0`. They depend on the ONNX op order and are fragile under code edits (DC-R-08) |
| **Pinned encoding** | `min 0.0 / max 1.0` on the HeatmapNms Sigmoid and MaxPool outputs, so their quantised values compare equal (`QD/:109-115`) |
| **Quant-key rename (trifocal)** | `adapt_quantization_overrides_to_trifocal(fc1_idx=0)`: `input_intrinsic_params_0` / `input_extrinsics_0` → `_2`, because trifocal calibration comes from the wide view at slot 2 (`RT/model.py:1306-1320`; `V5/model.py:310`) |
| **QAT** | Quantisation-aware training. Enabled only in the radar encoder (`RT/model.py:1387`) |
| **Calibration samples** | Frames used for post-training quantisation ranges. 665 for S1 (`SDT/model.py:256`), 5 frames per sequence (`RT/model.py:986-987`) |
| **QNN input converter** | Dataloader transform that turns samples into QNN input tensors (YUV images, radar voxels). It can pre-quantise in worker processes (`MM/common/data/qnn_input_converter.py:124-223`). Its position in `common_transforms` matters (1V-C1) |
| **QNN embedded eval / profiling / sequence runner** | DT-flow jobs triggered after conversion: task-wise evaluation, BASIC profiling, replay of fixed DPM scenes. S1 clears the sequence runner (`SDT/model.py:218-219`; `RT/model.py:1707-1743`) |
| **`use_voxelizer`** | When False (convert, evaluate_qnn, profile_qnn), the radar encoder expects pre-voxelised inputs (`RT/model.py:1386`) |
