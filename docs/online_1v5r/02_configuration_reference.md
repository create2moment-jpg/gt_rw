# 02 Configuration reference: `sparse_detection_temporal_1v5r_loomy[_trifocal]`

Status: written 2026-11-29 from read-only static reading of the reference project. Every claim was re-read at the cited lines unless it is marked **(inference)** (reasoned, not traced end to end) or **(derivation)** (arithmetic on verified values). Values marked "per design study" come from `../design_study/1v5r/README.md` and were not re-read for this page. GT counterpart: `../ground_truth/02_configuration_reference.md`. This page **verifies and extends** the design-study chain and table (§2-3 there). The corrections are in [section 7](#7-corrections-to-the-design-study).

Aliases: as in `01_architecture_overview.md` (`MM/`, `SD/`, `V5/`, `RT5/`, `SDT/`, `TC/`, `QD/`, `RT/`, `PAR/`, `MME/`, `LNM/`, `INP/`, `RFT/`), plus `CC/` = `MM/configs/config_collection.py`, `XC/` = `xtorch_common/src/xtorch_common/`, `SDO/` = `SDT/overrides/`, `RTO/` = `RT/overrides/`.

Symbols with 1v5r values: B = 16 per GPU (H100; H200 24), C = 256, Q = 256 learned queries, R = 32 radar queries, TR = 192 memory tokens, L_dec = 4, G = 10 DN groups, K = 11 classes (inference, `dyo_label_utils.py:23-57`), N_maps = 2 sampled maps (FC1 + radar), W = world size.

---

## 1. How the configuration is built and overridden

### 1.1 Registration and entry

- `sparse_detection_temporal_1v5r_loomy` maps to `V5/model.py:244` and `..._1v5r_loomy_trifocal` to `V5/model.py:266`. Both use `override_registry_sparse_detection_temporal()` (`CC/:301-308`) and live in `_SPARSE_DETECTION_CONFIGS` (`CC/:295-337`).
- The RT5 configs live in `_RELEASE_CONFIGS` (`CC/:273-291`). They take the default release registry through `_make_config` (`CC/:230-231,250-258`).
- Loading is the same mechanism as GT: build → environment → run mode → CLI dotlist → `to_object` + `finalize()` (`XC/config/config_manager.py:273-327`; `../ground_truth/02_configuration_reference.md` §1.1).
- **No default protects you.** Without `--config_name` the entry scripts build `DEFAULT_MULTIMODAL_CONFIG = "release_temporal_loomy_trifocal"` (`CC/:440`; e.g. `MM/train.py:54`), not 1v5r.
- `pipeline_step` is fixed by the entry script. EXPORT falls back to the CONVERT setting where EXPORT is not named (`XC/helpers.py:227-228`).

### 1.2 Layer chain

| Layer | Mono (`V5/model.py:244`) | Trifocal (`V5/model.py:266`) | What survives |
|---|---|---|---|
| L0 release | `RT/model.py:1352` `get_run_config_loomy`. Comment: "not used by its own anymore and not integration tested, but it still contains some shared code for other configs (e.g. release_temporal_1v5r)" (`RT/model.py:1350-1351`) | `RT/model.py:355` `get_run_config_loomy_trifocal` | Trainer, LR schedule (frozen, F-04), UW loss, radar encoder params, loomy data config (dataset, batch, shuffle, `FixedRadarDropout`), convert config (backends, SOCs), eval config (QNN jobs), training-config flags |
| L1 SDT | `SDT/model.py:232-281` + `_adapt_train_and_eval_settings_to_sparse_detection_temporal` (`:173-229`) | `SDT/model.py:284-346` + the same helper | `model=SPARSE_DETECTION_TEMPORAL`; new `TaskConfigs(sparse_detection)`; BEV fusion, BEV temporal and near-range BEV off; `CAM` split; 678,296 frames/epoch; 5 epochs; partitions; Bazel mapping; calib 665 |
| L2 task config | `TC/:160-322` → `_get_head_config` `TC/:325-457`, `_get_loss_config` `TC/:491-514`, camera ids (FC1, TV), ref views (WIDE, WIDE), `RADAR_QUARTER_RES` | same with camera ids (TV, FC1), ref views (WIDE, FAR_CROP) (`SDT/model.py:305-307`) | All defaults that L3 does not touch (C, Q, layers, DN, tracker, radar head, focal heads, metrics) |
| L3 1v5r edits | `_apply_1v5r_modifications` (`V5/model.py:175-241`): `_apply_1v5r_common_training_config` (`:315-325`), `_apply_1v5r_convert_config` (`:328-363`), `_remove_topview_input_streams` (`:406-413`), `_apply_1v5r_sparse_detection_config` (`:366-403`), loader TV filter again (`:215-219`), optional loss group (`:221-228`), layer names (`:231-236`), `radar_data_id=RADAR_HALF_RES` and crop level 1 (`:238-239`) | first `num_cams={FC1:1}` (`:284`), trifocal target shapes/crops (`:287-291`), new loader streams (`:296-305`), then the same `_apply_1v5r_modifications(..., is_trifocal=True)` (`:307`), then quant-key rename to slot 2 (`:310`) | Yes |
| L4 variant | none registered for S1 | none | - |
| L5 environment | `SDO/registry.py:24-31`: LOCAL, DT_FLOW, KUBERNETES from release (`RTO/environment.py:39-212`); **AZURE has no entry** | same | Only in that environment |
| L6 run mode | SHORT only: release SHORT (`RTO/run_mode.py`) + SD sequence length ≤ 4, subsampling 1 (`SDO/run_mode.py:21-49`); **no MEDIUM, no LONG** | same | Only in SHORT |
| L7 CLI | `--overrides k=v` dotlist (`XC/config/config_manager.py:313-319`) | same | Highest precedence |
| L8 finalize | `MM/configs/run.py:674-679` → `update_requested_output_encodings` (`MM/configs/camera_backbone.py:218-257`) prunes camera encodings no task requests. FC1 stride 16 is pruned in S1 (inference: SD requests only stride 32) | same | Yes |

```mermaid
flowchart TD
  CLI["entry script: train / evaluate / onnx_evaluate / export / convert / qnn_evaluate / qnn_profile<br/>fixes PipelineStep; --config_name required (default is release!)"] --> LOAD["load_config_with_overrides<br/>XC/config/config_manager.py:273"]
  LOAD --> SEL{"config name"}
  SEL -->|"..._1v5r_loomy"| R0M["L0 RT get_run_config_loomy<br/>RT/model.py:1352 (deprecated, untested)"]
  SEL -->|"..._1v5r_loomy_trifocal"| R0T["L0 RT get_run_config_loomy_trifocal<br/>RT/model.py:355"]
  R0M --> S1M["L1 SDT get_run_config_loomy<br/>SDT/model.py:232"]
  R0T --> S1T["L1 SDT get_run_config_loomy_trifocal<br/>SDT/model.py:284"]
  S1M --> TCM["L2 TC task config<br/>cams (FC1,TV), refs (WIDE,WIDE), QUARTER radar"]
  S1T --> TCT["L2 TC task config<br/>cams (TV,FC1), refs (WIDE,FAR_CROP), QUARTER radar"]
  TCT --> TRI["V5/model.py:284-305<br/>num_cams FC1:1, trifocal crops/shapes, loader streams"]
  TCM --> MOD["L3 _apply_1v5r_modifications V5/model.py:175<br/>drop TV · FC1-only head · radar queries · radar_embed_dim 64<br/>TR 192 · radar-only dropout · FOV metrics · quant overrides<br/>layer names · RADAR_HALF_RES · crop level 1"]
  TRI --> MOD
  MOD --> REN["trifocal only: rename quant keys _0 -> _2<br/>V5/model.py:310"]
  MOD --> STRUCT["OmegaConf.structured"]
  REN --> STRUCT
  STRUCT --> ENV{"L5 environment<br/>LOCAL / DT_FLOW / KUBERNETES<br/>(AZURE: none)"}
  ENV --> RM{"L6 run mode<br/>SHORT (MEDIUM, LONG: none)"}
  RM --> DOT["L7 CLI --overrides"]
  DOT --> FIN["L8 to_object + finalize()<br/>prune unused camera encodings"]
  FIN --> BUILD["MultiModalUseCaseTrainingModule -> SparseDetectionTask -> SparseDetectionHead"]
```

**Build-time coupling.**
- L3 writes `radar_data_id` and `memory_num_tokens` *after* `TC` has derived everything else. Nothing in `TC` depends on either value. The radar head `in_channels=64` and `radar_in_channels=64` hold for both half and quarter maps (`TC/:331,398`). `MME/:178` uses 32 channels only for FULL_RES (verified).
- `restrict_to_single_camera` rewrites `camera_strides`, focal-head params and focal-loss strides in place (`TC/:460-484`).
- `cross_attn_num_cameras` is set separately (`V5/model.py:395`). These two edits must stay together.
- The LR warmup is computed in L0 from the **release** epoch, `int(0.15 · 650,000 // (16 W))` = 6,093 / W steps (`RT/model.py:239,1558-1560,1600,1605`; derivation). It is never rebuilt after `SDT/model.py:194-196` changes the epoch to 678,296 // (16 W) = 42,393 / W. The warmup is therefore 14.4% of one S1 epoch instead of 15% (F-04 mechanism, small effect here; derivation).

### 1.3 Environment and run-mode overrides in detail

| Override | Field | Effect on 1v5r S1 | Evidence |
|---|---|---|---|
| LOCAL | loomy `use_local_dataset=True`, loomy batch 1/1, workers 2/1/1, `devices=1`, compile off | Local test data `release_multitask` (`RT/model.py:973-981`) | `RTO/environment.py:56-68,91-104` |
| LOCAL | `train_epoch_length = int(650_000 / data_config.batch_size_train)` | `data_config` batch is the RT value 16 (`RT/model.py:1528`), so 40,625 steps at loomy batch 1, unrelated to the S1 frame budget (1V-C10; F-41 family) | `RTO/environment.py:104-106` |
| LOCAL | `limit_val_batches = int(800 / data_config.batch_size_val)` = 100 | Re-enables online validation locally; SHORT resets it (inference, as GT) | `RTO/environment.py:105` |
| LOCAL | SD task overrides | No-op (`return task_config`). **Unlike GT there is no layout shrink, so F-33 does not apply to 1v5r** | `RTO/environment.py:119-127` |
| KUBERNETES | dataset path rewrite only `if config.model is Model.RELEASE` | S1 has `model=SPARSE_DETECTION_TEMPORAL` (`SDT/model.py:238,298`), so the blob URL is kept (1V-C3; F-34 family). RT5 (`model=RELEASE`) is rewritten | `RTO/environment.py:152-158` |
| DT_FLOW | loomy `batch_size_val=1` when profiling is on | Applies to PROFILE_QNN | `RTO/environment.py:204-211` |
| SHORT | release SHORT (2 epochs x 10 steps, val off, warmup milestone 1, evil first subset) + SD iterators: `sequence_length=min(len, 4)`, `subsampling_factor=1` | `-1` (full sequence) stays -1 | `SDO/run_mode.py:21-49`; `../ground_truth/02_configuration_reference.md` §1.3 |

### 1.4 CLI override caveats (inference unless noted)

- These are raw-field merges. Batch or epoch changes do not recompute `train_epoch_length` or the warmup (same as GT §1.4).
- `embed_dim` exists twice (`fusion_head_params.embed_dim`, `decoder_params.layer_params.embed_dim`; `TC/:412,427`). Override both.
- `radar_data_id` and `training_config.radar_encoder_params.crop_feature_map_from_level` are coupled. HALF needs level ≤ 1 to stay full-range (verified crop rule: levels ≤ `crop_feature_map_from_level` are cropped laterally, `MM/components/pointcloud/nn/encoders/lh5_fpn.py:348-356`). The export layer name `radar_encoder_output` (`LNM/:339-347`) must also follow.
- `num_radar_queries` and `radar_head_params.num_proposals` must change together (1V-C5).
- `SparseDetectionHeadParams.__post_init__` checks `Q + TR + R ≥ max_detections` (`PAR/:307-319`). At L2 it ran with 256 + 64 + 32. After L3 the sum is 256 + 192 + 32 = 480 ≥ 256 (derivation). Whether `to_object` re-runs it is inference (as GT).

---

## 2. Parameter reference

Columns: **Def** = where set in the chain (or dataclass default). **Use** = consumer. **Default** = dataclass or base-layer default. **Mono / Tri** = effective S1 value for the TRAIN step on H100 ("=" means same as mono). Effects on quality are hypotheses.

### 2.1 Model, sensors and head structure

| Parameter | Def | Use | Default | Mono | Tri | Effect (architecture / quality / latency) | Interactions |
|---|---|---|---|---|---|---|---|
| `config.model` | `SDT/model.py:238,298` | data converter, `_build_1v5r_inputs_config` branch (`V5/model.py:349-361`), KUBERNETES rewrite | RELEASE (`RT/model.py:1826,904`) | `SPARSE_DETECTION_TEMPORAL` | = | Selects SD input lists in V5 | Gates the K8s path rewrite (1V-C3). V5 has a commented `# config.model = ...` (`V5/model.py:370`) |
| `training_config.enabled_input_modalities` | `RT/model.py:1630-1637` / `:658-665`; filtered `V5/model.py:317-321` | `MME/:704-776` | - | FC1, RADAR, REL_ODOM, TEMPORAL_STATE | = | Builds only the FC1 encoder and the radar encoder | Tuple filter lists `CAMERA_TV` twice (`V5/model.py:320`) |
| `training_config.num_cams` | `V5/model.py:322` (tri also `:284`) | `MME/:720`; `get_trifocal_fc1_target_crops_and_shapes` | `{FC1:1, TV:4}` (`RT/model.py:1645-1648`) | `{FC1: 1}` | = | One camera stream | Not linked to `cross_attn_num_cameras`, which is set separately (`V5/model.py:395`) |
| `training_config.camera_backbone_configs` | `RT/model.py:1674-1681` / `:702-717`; filtered `V5/model.py:323-325` | camera encoder | - | FC1: `DEFAULT_CAMERA_BACKBONE_CONFIG` relu6 + {16: 64, 32: 64} | FC1: trifocal RGB {16: 64, 32: 64}, `pad_trifocal_feature_maps=False`, compile in TRAIN | Head uses stride 32 only; 16 is pruned at finalize (inference) | `head_config.camera_strides` must be produced (finalize raises otherwise, `camera_backbone.py:248-257`) |
| `camera_data_ids` (task) | `TC/:310`; `TC/:484` (restrict) | `SD/task.py:594` | (TV, FC1) | (FC1,) | = | Single camera key for the data hook | Restrict uses `CameraOrder` (`SD/definitions.py:572-589`) |
| `camera_feature_map_strides` / `_ref_views` | `TC/:163-164`; `SDT/model.py:305` (tri) | `TC/:226-237` (loss strides, head strides) | (32, 32) / (WIDE, WIDE) | FC1 32, WIDE → loss stride 32 | FC1 32, FAR_CROP → loss stride 16 (derivation with `VIEW_SCALE_DICT`, `INP/:203-210`) | Mono samples a coarser FC1 map relative to labels | `OUTPUT_REF_VIEW = WIDE` (`QD/:25`) |
| `head_config.camera_strides`, `camera_head_params`, `num_camera_heads` | `TC/:374,385-394,448-451`; `TC/:473-476` | `SD/head.py:161-163` | 2 heads | 1 FC1 focal head | = | Aux 2D supervision of FC1 features | `enabled_focal_heads=True` (`TC/:177`) |
| `radar_data_id` | `TC/:166,311`; `SDT/model.py:244,307`; **`V5/model.py:238`** | `SD/task.py:595` (data hook) | RADAR_QUARTER_RES | **RADAR_HALF_RES** (288 x 96 x 64 at 1 m; derivation) | = | 4x more radar cells than quarter (DC-R-01) | Needs crop level ≤ 1; layer name `RADAR_BEV_ENCODER_SINGLE_HALF_RES_OUTPUT` (`V5/model.py:85,96`) |
| `lidar_data_id` | `SDT/model.py:245,308` | data hook | REF_LIDAR | None | = | No lidar | `_lidar_embedder` still built (`SD/head.py:177`; F-15) |
| `fusion_head_params.embed_dim` / `layer_params.embed_dim` | `TC/:333,412,427` | fusion head, decoder | 256 | 256 (not overridden) | = | Tokens [B, 480(+DN), 256]; 32-d per self-attn head | Duplicate fields (§1.4) |
| `num_queries` (Q) | `TC/:329,413` | `SD/fusion_head.py` | 256 | 256 | = | One learned point per about 108 m² (derivation) | Pool check (`PAR/:307-319`) |
| `num_classes`, `predict_subclasses` | `TC/:73,245,372,417` | heads, loss, loader `source_label_to_class_id` (`TC/:132`) | True | K = 11 (inference) | = | Parent + subclass logits | Same flag in task stream config (`TC/:315-319`) |
| `temporal_mode` | `TC/:414` | memory manager, tracker | - | True | = | Memory bank and tracking | - |
| `memory_num_tokens` (TR) | `TC/:419`; **`V5/model.py:387`** | `SD/memory_manager.py:463`; `SD/head.py:211` | 64 | **192** | = | +192 tokens per frame | Decode k = 256 > 192: decoded ≠ memory set (CF-2) |
| `memory_num_frames` | `TC/:418` | fusion head | - | 1 | = | Previous frame only (F-20) | ONNX limit (`SDT/model.py:399`) |
| `max_detections` (head) | `TC/:454` | `SD/head.py:208-209` | 300 (`PAR/:300`) | 256 | = | ONNX/QNN emits 256 boxes | ≠ task `max_num_detections` (F-01 family) |
| `max_num_detections` (task) | `TC/:285` | torch savers/publishers | - | **100** | = | Torch eval keeps top-100 | 100 vs 256 vs 224 (F-01; CF-R-8) |
| `reorder_topk`, `prioritise_tracks` | `TC/:415,420` | memory/top-k | - | False / False | = | Eviction by score (F-32) | TR 192 makes F-32 more likely than in GT (inference) |
| tracker high / low / miss | `TC/:421-423` | `TrackIdManager` | 0.7 / 0.6 / 4 | 0.35 / 0.25 / 4 | = | Same as GT | - |
| `uw_fusion_head_loss_weight` | `TC/:456` | `SD/task.py` UW registry | 1.0 | 1.5 | = | Largely cancelled by post-UW normalisation (F-36) | The denominator now includes **active** radar-head and focal sublosses (inference; not re-derived) |
| `quantization_overrides` | `TC/:296-302`; **`V5/model.py:388-393`**; tri `:310` | convert (merged per task, inference) | base + FC1/TV + radar + RQ | base + FC1 + radar (empty) + RQ | = with `input_*_0` → `input_*_2` | 16-bit islands (§2.6) | `QUANT_OVERRIDES_CAMERA_FC1` lacks the `_cam_embedder` regex present in the FC1/TV set (`QD/:155-158` vs `:162-170`; CF-R-10) |
| `image_writer_callback_config` | `TC/:255-263`; `V5/model.py:394` | `SD/task.py` callbacks | params (focal heads on) | None | = | No image writer | Makes `visualization_score_threshold=0.35` unused (F-39) |

### 2.2 Decoder and cross-attention

| Parameter | Def | Use | Default | Mono | Tri | Effect | Interactions |
|---|---|---|---|---|---|---|---|
| `decoder_params.num_layers` | `TC/:425` | `SD/transformer.py` | 6 | 4 | = | 4x deep supervision | - |
| `cross_attn_num_cameras` | `TC/:174,432` (`num_cameras=5`); **`V5/model.py:395`** | `SD/deformable_cross_attention.py:529-532` | 5 | **1** | = | Fixed sum over 1 camera + 1 radar map | Must match `num_cams`; set by a separate line |
| `cross_attn_num_camera_levels` | `TC/:335,428` | same | 1 | 1 | = | One FC1 stride | - |
| `cross_attn_num_radar_levels` | `TC/:337,430` | same | 1 | 1 | = | One radar map | 2 levels need a second export output (DC-R-01) |
| `cross_attn_num_lidar_levels` | `TC/:336,429` | same | 0 | 0 | = | - | - |
| `cross_attn_compute_weights` | `TC/:338,431` | `SD/deformable_cross_attention.py:540-550,603-610` | True (`PAR/:56`) | **False** | = | Unweighted sum (F-12) | Makes `cross_attn_num_heads`, `avoid_softmax` dead (F-12) |
| `cross_attn_num_points` | default | offsets | 1 | 1 | = | One sample per map per layer (F-12) | F-16 latent if weights on and P > 1 |
| `hybrid_attn_num_heads`, FFN dims, dropouts, `use_checkpoint` | defaults | `SD/transformer.py` | 8, 2048, 0.1, True | = | = | 32-d heads at C = 256 (derivation) | F-18 (BN over DN/padding), F-40/F-50 (checkpointing) |

### 2.3 Radar path

| Parameter | Def | Use | Default | Mono | Tri | Effect | Interactions |
|---|---|---|---|---|---|---|---|
| `radar_encoder_params.model_type` | `RT/model.py:1385` / `:394` | `MME/:770`; FPN config `lh5_fpn.py:218-227` | - | `DRO_RELEASE` (FPN out ch 32, 64, 64, 32, 64) | = | Shared release radar subgraph | - |
| `radar_encoder_params.bev_layout` | `RT/model.py:1384` / `:393` | `MME/:766`; QNN voxeliser (`qnn_input_converter.py:274-288`) | - | `FAR_RANGE_EXTENDED_BEV_LAYOUT` (1 m) → 0.5 m pillars, 576 x 192 (derivation) | = | Radar extent = head `detection_range` (consistent) | Must equal `detection_range` xy (F-33 mechanism, but no LOCAL change for 1v5r) |
| `radar_encoder_params.use_voxelizer` | `RT/model.py:1386` / `:395` | `MME/:771`; QNN converter `qnn_input_converter.py:276` | - | True; False for convert / evaluate_qnn / profile_qnn | = | QNN graph takes voxels as inputs | Pre-voxelisation happens in the dataloader (`vision_multiview_transforms.py:383`), so transform order matters (1V-C1) |
| `radar_encoder_params.qat` | `RT/model.py:1387` / `:396` | `MME/:772` | - | True | = | Fake-quant in the radar encoder | Decoder not QAT (inference) |
| `radar_encoder_params.compile_backbone` | `RT/model.py:1388` / `:397` | `MME/:775` | - | True in TRAIN | = | Speed | LOCAL sets False (`RTO/environment.py:91`) |
| `radar_encoder_params.crop_feature_map_from_level` / `crop_layout` | `RT/model.py:1394-1405` (level 2, occupancy mid-range layout); **`V5/model.py:239`** (level 1) | `lh5_fpn.py:345-356` | 2 | **1**: only FULL is cropped, HALF stays full-range | = | Required for HALF + `detection_range` normalisation | The crop layout itself is only used by the occupancy BEV fusion, which is off in S1 (`MME/:843-866`) |
| `radar_embed_dim` | `PAR/:208`; **`V5/model.py:379`** | `SD/head.py:169-176` | None (= C) | **64** (map embed 64→64, post-sample 1x1 64→256) | = | About 4x cheaper map embed (DC-R-02) | Projector has no explicit quant override (CF-R-10) |
| `radar_in_channels` / radar head `in_channels` | `TC/:331,398,410` | `SD/head.py:170`; aux head | 64 / 256 | 64 / 64 | = | Matches HALF channels (`MME/:178`; FPN out ch) | Switching to FULL needs 32 |
| `enabled_radar_head` / `radar_head_loss_enabled` | `TC/:179,396-397,512` | `SD/head.py:180-182`; loss | True (TC arg) | True / True | = | Aux radar heatmap head + loss | Loss not masked on radar dropout (CF-R-4) |
| `radar_head_params.min_l1_distance_meters` | `TC/:404` | HeatmapNms | 7.0 (`PAR/:269`) | 8.0 → `int(8/2)` = 4 cells = 9 x 9 MaxPool on the 2 m grid (`TC/:400-403`) | = | Peak suppression radius | Depends on the grid factor |
| `radar_head_params.num_proposals` | default | `bev_auxiliary_head.py:68` | 32 (`PAR/:268`) | 32 | = | Peaks extracted | Must stay ≥ `num_radar_queries` (1V-C5) |
| `radar_head_grid_downsample_factor` | `TC/:295` | `SD/task.py:547-555` | 1 (`SD/task.py:209`) | 2 → 2 m, 144 x 48 (derivation) | = | 4x fewer heatmap cells | The comment assumes a quarter-res input ("identity, no Resize op"); with HALF it is a 2x resize (CF-R-5) |
| `use_radar_queries` | `PAR/:212`; **`V5/model.py:378`** | `SD/head.py:185,453`; `SD/fusion_head.py:933-941` | True | True (explicit) | = | 32 data-dependent queries | Selects `QUANT_OVERRIDES_RADAR_QUERIES` (`V5/model.py:392`) |
| `num_radar_queries` | `PAR/:211` | `SD/head.py:184,283-290` | 32 | 32 | = | Fixed `[B, 32]` proposals, zero-padded | 1V-C5 |
| `radar_query_score_threshold` | `PAR/:213` | `SD/head.py:186-188,299-300` | 0.01 | 0.01 | = | Low-score proposals moved to the origin | 16-bit param override (`QD/:125-127`) |
| `radar_query_roi_pooling` | `PAR/:214` | `SD/head.py:189` | False | False | = | Content = 0 (per design study) | - |
| `radar_fov_transformation_parameter` | `PAR/:231` | **none** (repo grep: only `RT5/model.py:986-992`) | None | None | = | Dead | CF-R-2 |
| loader `common_transforms` | `RT/model.py:1051` (`get_loomy_data_config`) | Loomy data module, applied in list order (`XC/datasets/loomy/data_module.py:339-347`) | - | `[FixedRadarDropoutConfig(FC1_MRR_CRF_CRR)]` (+ QNN converter for EVALUATE_QNN, `RT/model.py:1688-1696,1290-1303`) | = | Keeps 5R points; masks GT outside FOV_FC1 (±60°) ∪ active radar FOVs | ±60° vs ±55.8° metric (CF-R-9); variant lists (CF-R-1) |

### 2.4 Modality dropout

| Parameter | Def | Use | Default | Mono | Tri | Effect | Interactions |
|---|---|---|---|---|---|---|---|
| head `modality_dropout_params.probability` | `TC/:173,443`; `V5/model.py:380` (no-op 0.1) | `SD/head.py:215,558,910-946` | required | 0.1 | = | Zeroes radar for about 10% of samples, never all (min draw kept, per F-56/F-57) | F-56 guard never fires for B ≥ 2; F-57 no dropout at B = 1 |
| `steady_dropout_iterations` | `TC/:444` | `SD/head.py:927-945` | 1 | 11 | = | Pattern held 11 steps | CF-6 (`../design_study/queries_temporal`) |
| `droppable_modality_indices` | `PAR/:141`; **`V5/model.py:381`** | `SD/head.py:916-936` | None (all) | (1,) = radar (index order camera, radar, lidar, `PAR/:130`) | = | Camera never dropped | - |
| `filter_gt_to_camera_fov_on_radar_dropout` | `PAR/:142`; **`V5/model.py:382-384`** | `SD/head.py:561-566,621` | False | True | = | GT restricted to camera-visible boxes on dropped samples | Only when DN is on and training (`SD/head.py:552-555`); the loss re-filters (per design study) |
| `training_config.modality_dropout_params` (encoder level) | `MM/configs/train.py:60`; `RT/model.py:725-727` (tri only) | `MM/modules/training.py:162` → `CameraRadarBevAggregator` only (`MME/:192-196,862-885`) | None | None | `probability_camera=0.1, probability_radar=0.1, steady 1` | **Inert**: the aggregator is not built with BEV fusion off (`MME/:843-844`; `SDT/model.py:201`) | Misleading in `composed_config.yaml` (1V-C6) |

### 2.5 Loss, matching, DN

All values are the TC defaults, unchanged by V5. Behaviour is shared with GT (see `../ground_truth/06_training_and_losses.md`).

| Parameter | Def | Mono = Tri | Notes |
|---|---|---|---|
| `dn_class_average_factor` | `TC/:499` | 0.22 configured, **1.0 effective** | F-02 |
| `memory_query_cost_bias` | `TC/:500` | -1.25 | Applied to the last TR = 192 slots (F-29) |
| focal α/γ (loss vs matching) | `SD/definitions.py` (per GT doc) | 0.4/1.0 vs 0.25/2.0 | F-21 |
| `use_jumbo_hungarian` | `SD/definitions.py:650` | False | 480 + DN predictions (inference: fine below 1024 without DN; with DN the matcher input is not the DN set) |
| `camera_head_loss` | `TC/:502-511`; strides restricted `TC/:479-482` | enabled, cls 2, L1 5, GIoU 2, centre 10, costs L1 0 / centre 0 | 1 loss (`num_camera_losses=1`) |
| `radar_head_loss_enabled` | `TC/:512` | True | CF-R-4 |
| DN groups / scale / trans / threshold | `TC/:436-442` | 10 / 1.0 / 0.0 / 0.7 | F-30, F-49 |
| task `loss_weight` | `TC/:269` | 1.0 (RT5: 42.0, `RT5/model.py:349`) | Single task, so only the absolute scale matters (inference) |
| `loss_aggregation` / `normalize_post_uw_subloss_weights` | `RT/model.py:1610-1611` / `:637-638` | uncertainty_weighted / True | F-36, F-27 |
| `gt_filter_path` | `TC/:321` | `sign_bridge_ghosts_in_training.json` | F-25, F-26 |
| `training_config.weight_loss_groups` | `V5/model.py:221-228` | only with `use_weighted_loss=True`: `fence_scenes` weight 2.0 with **empty `split_hashes`** | Not reachable from the registry (builders called with default False); no effect even if enabled (CF-R-6) |

### 2.6 Quantisation (QNN)

| Key group | Def | Bitwidth | Applies to | Notes |
|---|---|---|---|---|
| `QUANT_OVERRIDES_BASE` | `QD/:28-103` | 16 | odometry and memory-state inputs/outputs, `_temp_prediction`, `_position_rescaler`, whole `_transformer_decoder`, prediction-head branches, `_query_embedder`, `_decoder`, top-k score path, det-range params | Many keys are op-counter names (`Slice_1`, `Concat_3`, `Mul_1`, ...), which are fragile (DC-R-08) |
| `QUANT_OVERRIDES_CAMERA_FC1` | `QD/:162-170` | 16 | `input_intrinsic_params_0`, `input_extrinsics_0`, FC1 encoder `Concat`, `/model/sparse_detection/Div_output_0`, `_cam_calib_embedder.*` | Trifocal renames `_0` → `_2` (`RT/model.py:1306-1320` with `fc1_idx=0`, `V5/model.py:310`) |
| `QUANT_OVERRIDES_RADAR` | `QD/:172-185` | - | empty (all commented out) | Radar encoder relies on QAT |
| `QUANT_OVERRIDES_RADAR_QUERIES` | `QD/:106-129` | 16 (Sigmoid/MaxPool pinned to [0, 1]) | `_radar_head/.*`, HeatmapNms Sigmoid/MaxPool, fusion-head `Add_1`, `Clip`, `Mul_2`, `Sub_1`, `_query_type_embed_radar`, `_radar_query_score_threshold` | Pinning keeps the NMS equality check exact |
| `convert_config.num_calib_samples` | `SDT/model.py:256,319` | - | 665 (RT: 500) | - |
| `convert_config.skip_quantization_check` | `SDT/model.py:257,320` | - | False | May catch some stale keys (inference) |
| `convert_config.qnn_backends` / `soc_models` | `RT/model.py:1770,1778-1782` / `:827,836-840` | - | CPU + HTP; SOC8650_V73, SOC8797_V81, SOC8620_V75 | Inherited, not set by SDT/V5 |
| `convert_config.skip_inference` | `RT/model.py:1776` / `:834` | - | mono False / tri True ("uncropped image stream is not available for the validation split") | Mono/tri asymmetry (1V-C4) |
| `convert_config.target_shapes` / `target_crops` | tri `V5/model.py:287-291` | - | mono: unset (RT mono has none) / tri: FC1-only YUV444 trifocal shapes and crops (`camera_backbone.py:110-147`) | Recomputed with `num_cams={FC1:1}`, dropping the RT TV entries |
| `convert_config.camera_encoder_integrated_task_ids` | `RT/model.py:841` (tri) | - | tri: `[blockage]` inherited although S1 has no blockage task | Inert (inference) |
| `convert_config.inputs_config` | `V5/model.py:335-363` | - | mono `IMAGE_INPUTS_FC1_SPARSE_DETECTION + RADAR_INPUTS`; tri `IMAGE_INPUTS_TRIFOCAL_SPARSE_DETECTION + RADAR_INPUTS` | Masks are not QNN inputs, but they are in the ONNX name mapping |

### 2.7 Data, trainer, schedule

| Parameter | Def | Use | Mono | Tri | Notes |
|---|---|---|---|---|---|
| dataset | `RT/model.py:958-970` | Loomy | `release_multitask`, revision 6, train 136 / val 152 / test 153 / calib 149 / vis 146 / quant-check 73 | = | Same catalog as release |
| `input_stream_configs` | mono: `RT/model.py:950-956,1549` filtered `V5/model.py:215-219,406-413`; tri: `V5/model.py:296-305` | loader | FC1, RADAR, REL_ODOM | FC1, 3 trifocal CNN views, RADAR, REL_ODOM, RECORDING_META, TEMPORAL_STATE | Mono has no RECORDING_META or TEMPORAL_STATE streams; effect not traced (1V-C4) |
| `task_stream_configs` | `SDT/model.py:190`; `TC/:113-157` | labels | `LABEL_DYO`, 1 m layout, subclass ids, max 250 boxes | = | - |
| `iterator_configs` | `SDT/model.py:187-189`; `RT/model.py:991-1005` | Loomy generator | only `sparse_detection_default`: weight 0.68, seq 10, subsampling 3 (eval: full sequence, no subsampling; convert: 5 frames) | = | Single iterator, so the weight is irrelevant (inference) |
| `alliance_dataset_names` | `SDT/model.py:191` | legacy CSV module only (inference, F-05 family) | `dynamic_objects_bev_multimodal_2Hz:5` | = | Not used by the Loomy path (inference) |
| batch train / val | `RT/model.py:1035-1036` | data module | 16 (H200 24) / 8 (evaluate_qnn 6, profile 1) | = | `data_config` mirror at `RT/model.py:1528-1529` (used only by LOCAL, 1V-C10) |
| shuffle | `RT/model.py:1040-1041` | Loomy | FRAME over 40 recordings (TRAIN) | = | - |
| `trainer.train_epoch_length` | `SDT/model.py:194-196` | Lightning | 678,296 // (16 x GPUs x nodes) | = | Warmup not rebuilt (F-04) |
| `trainer.max_epochs` | `SDT/model.py:198` | Lightning | 5 | = | SHORT 2 |
| LR / wd / schedule | `RT/model.py:1592-1608` / `:619-635` | `MM/modules/training.py:336-341` | 1e-3, 0.01, linear 0.1→1 over 6,093 / W steps, cosine to 0.001 | = | F-04, F-27, F-38 |
| `limit_val_batches` | `RT/model.py:1566` / `:593` | Lightning | TRAIN 0 ("OOM issues"), else 800 // (8 W) | = | - |
| `gradient_clip_val` / precision | `RT/model.py:1568,1579` | Lightning | 1.0 / bf16-mixed | = | - |
| temporal training flags | `RT/model.py:1670-1673` / `:698-701` | `temporal_training_module.py` | True / 1 / 1 / automatic | = | F-28 |
| `skip_input_validation_for_modalities` | `SDT/model.py:209` | encoder | None (validation on) | = | Opposite of GT |
| `strict_loading` | `RT/model.py:1651` / `:679` | checkpoint load | False (train), True (eval/vis) | = | - |
| `max_num_visualized_frames_per_sequence` | `SDT/model.py:279,344` | visualisation | 0 | = | No videos by default |
| `enable_csv_logging` | `SDT/model.py:227` | logger | evaluate only | = | - |
| `enable_debug_data_logging` | `RT/model.py:903` (tri) | - | default | True | Inherited, tri only |

### 2.8 Evaluation, export, publish

| Parameter | Def | Mono | Tri | Notes |
|---|---|---|---|---|
| `evil_config_selection_name` | `TC/:162,270-281` | `alliance_sequential` | = | online YAML for TRAIN, offline otherwise |
| `metric_configs` | `TC/:77-107,218-219` | range 192 m, 5 m bins x [-97.5, 192.5], y [-47.5, 47.5] (derivation), working point 0.3 | = | Same extent as GT |
| `fov_metric_ranges_deg` | `V5/model.py:400-403` | `fc1` [-55.8, 55.8], `radar-only` [55.8, -55.8] | = | One extra detection metric per sector, suffix `_fov_<name>` (`SD/task.py:1380-1395`) |
| `eval_objectness_threshold` | `TC/:282` | 5e-5 | = | - |
| `eval_config.qnn_embedded_eval_configs` | built in `RT/model.py:1711-1724` / `:762-775` (5 groups); `SDT/model.py:218` pops the last | 4 jobs left: occupancy, sparse_detection, gmd, sparse_detection_camera_only | = | The comment says the popped entry is "occupancy"; it is Lane3d. Three of the remaining jobs target tasks that S1 does not have (1V-C2) |
| `qnn_embedded_sequence_runner_configs` | `SDT/model.py:219` | cleared | = | - |
| `qnn_embedded_profiling_configs` | `RT/model.py:1725-1735` | PROFILE_QNN, BASIC | = | - |
| `eval_config.run_environment` | `SDT/model.py:216` | `get_evaluation_run_environment(step, divisor 2)` | = | - |
| `export_config.layer_name_mappings` | `V5/model.py:231-234` | `LAYER_NAME_MAPPINGS_MONOFOCAL` (`V5/model.py:83-91`) | `LAYER_NAME_MAPPINGS_TRIFOCAL` (`V5/model.py:94-103`) | Mono maps FC1 features to `vision_image_space_feats_4` although FC1 is slot 0 (1V-C7) |
| `export_config.overwrite_output_names` | `V5/model.py:236` | box + motion + sum-hard-entropy + tracking state (`V5/model.py:74-79`) | = | - |
| `export_config.model_partition` | `SDT/model.py:259-263,322-326` | SPARSE_DETECTION, RADAR, CAMERA | = | - |
| `publish_config.deployment_to_bazel_mapping` | `SDT/model.py:266-270,331-335` | `dyo_sparse_query_{camera_encoder,radar_encoder,sparse_detection}` (soc8650 keys) | = | Same targets as the 5-camera SD model (1V-C8) |
| `onnx_export_dynamic_batch_axis` | `RT/model.py:1790` | convert default (fixed) | = | Static batch |
| `seq_runner_data_config` | `RT/model.py:1829` / `:898-900` | Cassandra default | trifocal sequence-runner config | Runner jobs cleared by SDT |

---

## 3. Problematic parameters

Severity as in GT §3: **High** = changes what is trained or evaluated; **Medium** = wrong under some conditions or misleading for experiments; **Low** = dead or cosmetic. `1V-C<k>` are new candidates (`11_findings.md`). `CF-R-n` are design-study candidates that were re-checked here unless marked.

### 3.1 Not forwarded, unused or dead

| ID | Parameter | Evidence | Effect | Severity |
|---|---|---|---|---|
| CF-R-2 | `fusion_head_params.radar_fov_transformation_parameter` | written `RT5/model.py:986-992`; declared `PAR/:231`; no reader (repo grep) | None | Low |
| CF-R-6 | `use_weighted_loss` / `fence_scenes` group | `V5/model.py:221-228`, `split_hashes=[]`; registry builders use the default `False` (`CC/:301-308`) | None | Low |
| 1V-C6 | `training_config.modality_dropout_params` (tri) | `RT/model.py:725-727`; consumer only in the BEV fusion aggregator (`MME/:862-885`), not built (`MME/:843-844`; `SDT/model.py:201`) | Shows camera dropout 0.1 in the composed config; nothing happens | Low (misleading) |
| F-12 | `cross_attn_num_heads`, `avoid_softmax` | `TC/:338` | Unused with the fixed sum | Medium (misleading) |
| F-15 | `_lidar_embedder` (64→256) | `SD/head.py:177` | Dead params | Low |
| F-39 | `visualization_score_threshold=0.35` | `TC/:266`; writer None `V5/model.py:394` | None | Low |
| F-07 | `training_config.background_id` from the 4-class set | `SDT/model.py:207` | None today | Low |
| - | `bev_config` / `bev_config_near_range` | `SDT/model.py:202` (near range None); `bev_config` kept from RT | Unused with split CAM (inference) | Low |
| 1V-C12 | V5 module-level lists for OCCUPANCY / RELEASE | `V5/model.py:106-116,142-172,351-361` | Unreachable for S1 (`model` is SD); `IMAGE_INPUTS_FC1_RELEASE` defined twice | Low |

### 3.2 Duplicated or overridden elsewhere

| ID | Item | Evidence | Effect | Severity |
|---|---|---|---|---|
| DC-R-10 | 1v5r head edits exist twice | `V5/model.py:366-403` vs `RT5/model.py:351-375` (identical today, re-verified) | Drift risk between S1 and RT5 | Medium |
| 1V-C12 / CF-R-7 | TV stream filter run twice; `(CAMERA_TV, CAMERA_TV)` tuple | `V5/model.py:205-206,215-219,406-413,318-321` | None | Low |
| - | `num_cams = {FC1: 1}` set twice (tri) | `V5/model.py:284,322` | None | Low |
| - | `modality_dropout_params.probability = 0.1` | `V5/model.py:380` writes the TC default (`TC/:173`) | No-op | Low |
| 1V-C5 | radar proposal count | `num_radar_queries` (`PAR/:211`) and `radar_head_params.num_proposals` (`PAR/:268`) | Raising only `num_radar_queries` gives zero-padded queries at the origin (`SD/head.py:283-290`); raising only `num_proposals` is ignored beyond k | Medium (experiments) |
| F-01 / CF-R-8 | three top-k sizes | head 256 (`TC/:454`), task 100 (`TC/:285`), publishers 224 | Torch vs ONNX/QNN not comparable | High (eval) |
| F-04 | warmup | `RT/model.py:1600,1605` vs `SDT/model.py:194-196` | 14.4% instead of 15% of an epoch (derivation) | Low for 1v5r |

### 3.3 Misleading names, comments or docs

| ID | Item | Evidence | Reality |
|---|---|---|---|
| CF-R-7 | "Start from monofocal 1V5R config (not the 2-camera trifocal)" | `V5/model.py:281` | Calls the trifocal SDT builder (`:282`) |
| CF-R-7 | `**kwargs` documented as "passed to the base configuration" | `V5/model.py:275,282` | Dropped for trifocal; mono forwards them (`:262`) |
| 1V-C2 | "remove last config which corresponds to the occupancy task" | `SDT/model.py:218` | The last group is Lane3d (`RT/model.py:1719` / `:770`); occupancy stays |
| CF-R-5 | "native 2 m quarter-res feature map ... upsampler is an identity" | `TC/:289-295` | 1v5r feeds HALF (1 m), so a 2x resize happens |
| 1V-C11 | "~128x48 grid" | `TC/:289,403` | 288 m / 2 m = 144, so 144 x 48 (derivation) |
| 1V-C7 | `vision_image_space_feats_4` in the mono mapping | `V5/model.py:88`; `LNM/:149-154` | FC1 is slot 0 in mono |
| - | "remove ... TV cameras" via `CAMERA_TV` only | `V5/model.py:218,412` | `CAMERA_TV_REDUCED_RES` loader IDs would not match `CAMERA_TV`. Not relevant today: the mono RT streams use `CAMERA_TV` and tri replaces the list (inference) |
| CF-R-9 | FOV ±60° (loader GT mask) vs ±55.8° (metric) | `RFT/:129-131`; `V5/model.py:400-403` | Boxes at 55.8-60° are camera-visible for GT masking but "radar-only" for metrics |

### 3.4 Potentially dangerous

| ID | Item | Evidence | Risk | Severity |
|---|---|---|---|---|
| 1V-C1 | RT5 EVALUATE_QNN: the radar FOV transform runs **after** the QNN input converter | `RT5/model.py:885-895` (clear + re-add converter), `:913-915` and `:981-985` (radar transform appended at the end, `:950-961`); converter voxelises raw radar points (`vision_multiview_transforms.py:383`; `qnn_input_converter.py:157-172,442-447`); order preserved (`XC/datasets/loomy/data_module.py:339-347`) | QNN inputs contain voxels of **all** radars in the recording (up to 9 on Gen7: + rear MRRs and side SRRs, `loomy_usecases/.../radar_gen7_processor.py:24-40`; "more than 5 Radars", `RT5/model.py:897`), while GT is masked to the configured subset. RT5 QNN KPIs (and all five `_eval_fc1_*` variants under QNN) do not measure the configured sensor set. S1 is not affected: there the 5R transform precedes the converter (`RT/model.py:1051,1290-1303`) | High (eval, mechanism confirmed) |
| 1V-C3 | KUBERNETES path rewrite skipped for S1 | `RTO/environment.py:152-158`; `SDT/model.py:238,298` | S1 reads from blob on Kubernetes or fails (inference) | Medium |
| 1V-C4 | Mono S1 rests on a deprecated, untested base | `RT/model.py:1350-1351`; only tri has an integration test (`.../sparse_detection_temporal/test_integration_1v5r.py:39-55`) | Silent breakage of the mono path; stream and convert differences vs tri (§2.6-2.7) | Medium |
| 1V-C8 | Same Bazel targets as the 5-camera SD model | `SDT/model.py:266-270,331-335` | Publishing a 1v5r model can collide with or be confused with the 5v model artifacts (inference) | Medium |
| 1V-C9 | S1 EVALUATE_QNN uses the release-layer converter config | `RT/model.py:1688-1696` / `:738-746` add it first; `SDT/model.py:273-276,338-341` return early (`RT/model.py:1285-1289`) | The converter keeps RT-time `task_configs`, `camera_backbone_configs` (incl. TV) and `bev_config_near_range`. Temporal conversion is off in the dataloader (`qnn_input_converter.py:167-172`), so the impact is probably small (inference) | Low |
| CF-R-1 | `RADARS_IN_FC1_MRR_CRR` lacks `MRR_FRONT` | `RFT/:54-62` vs `:64-71,81-86` | On Gen7, `fc1_mrr_crr` drops the front radar too | Medium (eval) |
| CF-R-3 | QNN predictions get no `dropout_info` | per design study (`SD/metrics/access_functions.py:71-76,111`); not re-read | Torch vs QNN subset KPIs not comparable | Medium |
| CF-R-4 / F-56 | radar head loss and radar queries on dropped samples | `SD/head.py:446`; loss per design study | Trains "objects from zero features" on about 10% of samples | Medium |
| F-10 | out-of-view camera constant | `../ground_truth/11_findings.md#f-10-camera-out-of-view-leak` | Affects about 69% of the azimuth (248.4°/360°, derivation) | High (to verify) |

---

## 4. Effective 1v5r parameter summary (quick reference)

| Area | Effective value (S1 mono = tri unless noted) | Evidence |
|---|---|---|
| Sensors | FC1 x1 (mono: single view, stride 32; tri: 3 views, stride 32 rel. FAR_CROP) + 5R radar as one 1 m HALF map (64 ch) | `V5/model.py:238,322,386`; `SDT/model.py:305` |
| Geometry | x [-96, 192], y [-48, 48], z [-5, 5] m; radar pillars 0.5 m | `MM/configs/geometry.py:49-56`; `TC/:376-383` |
| Queries | R 32 + Q 256 + TR 192 (+ DN in train) | `PAR/:211`; `TC/:329`; `V5/model.py:387` |
| Decoder | 4 layers, C 256, 8 heads, FFN 2048, 1 point, 2 maps, fixed sum | `TC/:333,425-433` |
| Aux heads | radar BEV head (2 m, 8 m NMS, 32 proposals) + 1 FC1 focal head | `TC/:289-295,374,396-405` |
| Dropout | radar only, p 0.1, 11 steps, GT filtered to camera FOV | `V5/model.py:380-384`; `TC/:444` |
| Outputs | ONNX/QNN top-256; torch saver top-100 | `TC/:285,454` |
| Training | 5 epochs x 678,296 frames, batch 16, AdamW 1e-3 / 0.01, warmup 6,093 / W, cosine to 0.001, bf16, clip 1.0, UW | `SDT/model.py:104,194-198`; `RT/model.py:1035,1568-1611` |
| QNN | 3 partitions, CPU + HTP, 3 SOCs, 665 calib samples, 16-bit islands, radar QAT | `SDT/model.py:256-263`; `RT/model.py:1770-1782`; `QD/` |

---

## 5. Variant table (all registered 1v5r configs)

| Registered name (`CC/`) | Builder | Base | Camera | Tasks / `model` | Radar set (train / eval) | Registry | Notes |
|---|---|---|---|---|---|---|---|
| `sparse_detection_temporal_1v5r_loomy` | `V5/model.py:244` | RT mono → SDT mono | FC1 mono | SD / `SPARSE_DETECTION_TEMPORAL` | 5R / 5R | SD (`CC/:301-304`) | No integration test; deprecated base (1V-C4) |
| `sparse_detection_temporal_1v5r_loomy_trifocal` | `V5/model.py:266` | RT tri → SDT tri | FC1 trifocal | SD / `SPARSE_DETECTION_TEMPORAL` | 5R / 5R | SD (`CC/:305-308`) | Integration-tested (SHORT) |
| `release_temporal_1v5r_trifocal` | `RT5/model.py:717` | own builders | FC1 trifocal | occupancy (mid only) + SD / `RELEASE` | 5R / 5R | release default (`CC/:273`) | 8 epochs x 610,466 frames, SD loss weight 42, iterators SD 9 : occ 1 (`RT5/model.py:185,349,466,874-879`); QNN radar-order issue 1V-C1 |
| `release_temporal_1v5r_trifocal_latest_dataset` | `RT5/model.py:920` | RT5 | = | = | = | release default (`CC/:274-276`) | TRAIN only: `loomy-catalogs/ada/<latest>`, all versions None, `infer_latest_version_int=True` (`RT5/model.py:929-946`) |
| `release_temporal_loomy_trifocal_1v5r_eval_fc1_crf_crr` | `RT5/model.py:997` | RT5 | = | = | 5R / no front radar | release default (`CC/:277-279`) | Eval steps only swap the loader transform (`RT5/model.py:976-985`) |
| `..._eval_fc1_mrr_crr` | `RT5/model.py:1029` | RT5 | = | = | 5R / no corner-front (CF-R-1) | `CC/:280-282` | - |
| `..._eval_fc1_mrr_crf` | `RT5/model.py:1021` | RT5 | = | = | 5R / no corner-rear | `CC/:283-285` | - |
| `..._eval_fc1_crr` | `RT5/model.py:1005` | RT5 | = | = | 5R / rear corners (+ rear LRR) only | `CC/:286-288` | - |
| `..._eval_fc1_mrr` | `RT5/model.py:1013` | RT5 | = | = | 5R / front radar only | `CC/:289-291` | - |

Related but out of scope:
- `sparse_detection_temporal_1v_loomy[_trifocal]`: camera-only FC1 (`CC/:309-316`).
- `occupancy_1v5r_loomy_trifocal` (`CC/:400`).
- `release_temporal_1v3r/`: only `__pycache__`, not registered.

Mono vs trifocal deltas (S1):

| Field | Mono | Trifocal | Evidence |
|---|---|---|---|
| L0 base | `RT/model.py:1352` (deprecated) | `RT/model.py:355` | `V5/model.py:262,282` |
| Camera ids / ref views at L2 | (FC1, TV) / (WIDE, WIDE) | (TV, FC1) / (WIDE, FAR_CROP) | `SDT/model.py:243,305-306` |
| FC1 loss stride rel. WIDE | 32 | 16 | derivation `TC/:226-233` |
| FC1 backbone | `DEFAULT_CAMERA_BACKBONE_CONFIG` | `FC1_TRIFOCAL_BACKBONE_PARAMETERS`, no padding, compile in TRAIN | `RT/model.py:1675-1677,702-713,733-736` |
| Loader streams | FC1, RADAR, REL_ODOM | + 3 trifocal views, RECORDING_META, TEMPORAL_STATE | `V5/model.py:296-305` |
| Convert shapes/crops | none | FC1-only trifocal | `V5/model.py:287-291` |
| `skip_inference` (convert) | False | True | `RT/model.py:1776,834` |
| Quant keys | `input_*_0` | `input_*_2` | `V5/model.py:310` |
| ONNX mapping | `LAYER_NAME_MAPPINGS_MONOFOCAL` | `LAYER_NAME_MAPPINGS_TRIFOCAL` | `V5/model.py:83-103` |
| Encoder-level modality dropout | None | camera 0.1, radar 0.1 (inert) | `RT/model.py:725-727` |
| `**kwargs` | forwarded | dropped | `V5/model.py:262,282` |

---

## 6. Configuration dependency diagram

Edges read "parameter → module or derived value it shapes". Dashed edges are couplings that the code does not enforce and that break silently.

```mermaid
flowchart LR
  NC["training_config.num_cams {FC1:1}<br/>V5:322"] --> ENC["CameraMultiviewEncoder FC1"]
  NC -.-> XC["cross_attn_num_cameras=1<br/>V5:395"]
  CBC["camera_backbone_configs[FC1]<br/>{16,32}"] --> ENC
  CS["camera_feature_map_strides/ref_views<br/>TC:163-164, SDT:305"] --> HS["head camera_strides (32)"]
  CS --> LS["focal loss stride (32 mono / 16 tri)"]
  HS --> FIN["finalize: prune stride 16"]
  RCT["restrict_to_single_camera<br/>TC:460-484"] --> HS
  RCT --> FH["1 FocalHead"]
  RDI["radar_data_id=HALF<br/>V5:238"] --> HOOK["data hook radar key"]
  CROP["crop_feature_map_from_level=1<br/>V5:239"] -.-> RDI
  RDI -.-> LNMAP["layer name radar_encoder_output=HALF<br/>V5:85,96"]
  BEV["FAR_RANGE_EXTENDED 1 m<br/>SDT:233"] --> DR["detection_range TC:376-383"]
  BEV --> RENC["radar pillars 0.5 m, 576 x 192"]
  DR -.-> RENC
  BEV --> GRID["aux grid x2 = 144 x 48<br/>SD/task.py:551"]
  GF["radar_head_grid_downsample_factor=2"] --> GRID
  NMS["min_l1_distance_meters=8"] --> K9["9x9 MaxPool"]
  GRID --> K9
  NP["radar_head num_proposals=32"] -.-> NRQ["num_radar_queries=32"]
  NRQ --> POOL["pool check Q+TR+R >= 256<br/>PAR:307-319"]
  Q["num_queries=256"] --> POOL
  TR["memory_num_tokens=192<br/>V5:387"] --> POOL
  MD["max_detections=256 TC:454"] --> POOL
  TR -.-> MD
  URQ["use_radar_queries"] --> QO["QUANT_OVERRIDES_RADAR_QUERIES"]
  RED["radar_embed_dim=64"] --> PROJ["post-sample 64->256 projector"]
  TRI["is_trifocal"] --> REN["quant key rename _0 -> _2"]
  TRI --> INPUTS["convert inputs_config"]
  TRI --> LNMAP2["layer_name_mappings mono/tri"]
  MODEL["config.model=SD"] --> INPUTS
  MODEL -.-> K8S["KUBERNETES dataset rewrite (skipped)"]
  EPOCH["SDT epoch 678,296"] -.-> WARM["warmup frozen from RT 650,000"]
```

---

## 7. Corrections to the design study

Items in `../design_study/1v5r/README.md` §2-3 that this pass corrected or refined:

1. **Mono base.** §2 lists `RT/:1352` as the mono L0 without a caveat. It is the release builder explicitly marked deprecated and not integration-tested (`RT/model.py:1342-1351`). The trifocal S1 is the only 1v5r SD config with an integration test.
2. **Override registry.** §2 lists "SHORT, LOCAL, DT_FLOW, KUBERNETES". That is correct. Additions: there is no MEDIUM and no AZURE entry (`SDO/registry.py:24-31`); LOCAL has no SD-specific effect for 1v5r (`RTO/environment.py:119-127`); KUBERNETES does not rewrite the S1 dataset path (1V-C3).
3. **Camera backbone.** §3.1 "mono: ... strides {16, 32}" is correct for the backbone. The head uses only 32, and 16 is pruned at finalize (inference).
4. **QNN target list for S1.** §7 said "S1 convert/SOC settings (inherited from the RT builders; only R1's list was read)". Verified: S1 inherits CPU + HTP and SOC8650_V73 / SOC8797_V81 / SOC8620_V75 (`RT/model.py:1770,1778-1782` / `:827,836-840`), with calibration overridden to 665.
5. **"QNN embedded eval split per task" (§3.3).** This belongs to R1. For S1 the inherited job list is stale (1V-C2).
6. **Trifocal views.** "far/mid/wide" are `FAR_CROP` (640 x 1152), `WIDE_CROP` (crop of the L1 wide view, 512 x 1408) and `WIDE_L2` (640 x 1152) (`INP/:172-174`; `input_configs.py:25-32`). "mid" is a crop of the wide imager, not a separate focal length.
7. **Radar ID resolution.** Refined (see `01` §Sensors). The Gen7 FOV table has exactly 5 sensors. The Gen5 table has 6 (includes `LRR5_REAR`). The existing unit test implies `RADAR_ID_IN_5R` has at least 6 members (inference).
8. **New issue not in the design study.** RT5 EVALUATE_QNN applies the radar subset after QNN input conversion (1V-C1).
