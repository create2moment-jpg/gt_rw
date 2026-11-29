# 02 Configuration reference: `sparse_detection_temporal_ground_truth_loomy`

Status: written 2026-11-29 from read-only static analysis of the reference project. Every claim was re-read at the cited lines unless it is marked **(inference)** (reasoned from code but not executed or not traced end to end) or **(derivation)** (arithmetic on verified values). Discovery-note claims that turned out wrong or incomplete are listed in [section 7](#7-corrections-to-discovery-notes).

Path aliases (all relative to the reference root):

| Alias | Path |
|---|---|
| `MM/` | `xtorch_usecases/src/xtorch_usecases/multimodal/` |
| `GT/` | `MM/configs/model/sparse_detection_temporal_ground_truth/` (`GT/model.py` unless another file is named) |
| `SDT/` | `MM/configs/model/sparse_detection_temporal/` (`SDT/model.py`) |
| `TC/` | `SDT/task_config.py` |
| `RT/` | `MM/configs/model/release_temporal/` (`RT/model.py`) |
| `SD/` | `MM/tasks/sparse_detection/` |
| `PAR/` | `SD/sparse_detection_parameters.py` |
| `XC/` | `xtorch_common/src/xtorch_common/` |
| `XT/` | `xtorch/src/xtorch/` |
| `XE/` | `xtorch_extensions/src/xtorch_extensions/` |

Symbols with GT values: B = 6 (train, H100), Q = 896 learned queries, TR = 256 memory/track tokens, C = 512, L_dec = 4 decoder layers, G = 10 DN groups, P = G * max_gt (DN queries, train only, max_gt <= 250), K = 4 foreground classes **(inference: label set `..._5class` incl. background, class list is loaded at runtime, `XC/datasets/common/bev_box3d_loader.py`)**, N_cam = 5 (TV x4 + FC1), N_maps = 7 sampled feature maps (5 camera + 2 lidar).

---

## 1. How the configuration is built and overridden

### 1.1 Registration and entry

- Name `sparse_detection_temporal_ground_truth_loomy` maps to `get_run_config_loomy_temporal_gt` with the GT override registry (`MM/configs/config_collection.py:191-193,339-343`). All ten GT names share the same registry (`config_collection.py:339-380`).
- `load_config_with_overrides` (`XC/config/config_manager.py:273-327`) runs: build (`:299`, `load_raw_config` calls the builder then `OmegaConf.structured`, `:267-270`) -> environment override (`:302-305`) -> run-mode override (`:307-310`) -> CLI dotlist merge (`:313-319`) -> `OmegaConf.to_object` + `finalize()` (`:321-322`) -> `outputs/composed_config.yaml` (`:325,333`).
- CLI flags: `--config_name`, `--run_mode` (default SHORT locally, LONG remotely, `:104-110`), `--environment` (auto-detected: Kubernetes > Azure > DT-flow > Local, `:157-180`), `--input_folder`, `--output_folder`, `--overrides k=v` (`:89-152`).
- GT override registry: SHORT/MEDIUM from release, LOCAL and KUBERNETES from GT (`GT/overrides/registry.py:25-32`). AZURE has no entry, so remote AML runs get **no environment override**; DT_FLOW has none either.
- `pipeline_step` is fixed by the entry script, and builders branch on it through `get_pipeline_step_specific_setting` (`XC/helpers.py:177-230`). EXPORT falls back to the CONVERT value when EXPORT is not named (`XC/helpers.py:227-228`), so GT export uses `batch_size_train = 1`.

### 1.2 Layer chain

| Layer | Function | What it contributes to GT | Survives into GT? |
|---|---|---|---|
| L0 release | `RT/model.py:1352-1852` `get_run_config_loomy` | Trainer (bf16-mixed `:1579`, grad clip 1.0 `:1568`, `num_sanity_val_steps=0` `:1571`), optimizer/LR schedule (`:1592-1608`), `loss_aggregation="uncertainty_weighted"` + `normalize_post_uw_subloss_weights=True` (`:1610-1611`), `num_cams={FC1:1, TV:4}` (`:1645-1648`), radar encoder params + crop layout (`:1383-1405`), `strict_loading` (`:1651`), loomy loader defaults incl. `FixedRadarDropoutConfig` (`:1034-1055`), FRAME shuffle over 40 recordings in TRAIN (`:1040-1041`) | LR schedule, trainer, UW, num_cams, radar crop, loader defaults survive |
| L1 SDT | `SDT/model.py:232-281` + `_adapt_train_and_eval_settings_to_sparse_detection_temporal` (`:173-229`) | `model = SPARSE_DETECTION_TEMPORAL` (`:238`), BEV fusion off (`:201`), BEV temporal aggregation off (`:212`), camera split CAM (`:203`), `background_id` of the *release* label set (`:207`), `max_num_visualized_frames_per_sequence = 0` (`:279`), `num_calib_samples = 665` (`:256`) | Task config, iterators, epochs, export settings are replaced by L2 |
| L2 GT builder | `GT/model.py:235-469` | Camera backbones (`:266-284`), new `TaskConfigs` (`:287-303`), streams/labels/dataset (`:305-371`), batch/epochs (`:329-393`), temporal flags (`:396-404`), lidar UNet (`:406-419`), radar layout (`:421-430`), eval/convert/export (`:435-463`), online val off for TRAIN (`:465-467`) | Yes |
| L2a task config | `TC/:160-322`, `_get_head_config` `TC/:325-457`, `_get_loss_config` `TC/:491-514` | Head/loss/eval defaults (256 queries, embed 256, DN, tracker, `max_detections=256`, DN factor 0.22, memory bias -1.25) | Partly overwritten by L3 |
| L3 GT head overrides | `_sparse_task_head_gt_overrides` `GT/model.py:187-232` (called at `:432`) | Cross-attn sensor counts, embed 512, Q 896, TR 256, `max_num_detections=300`, jumbo Hungarian, no quant overrides | Yes |
| L4 variant builder | e.g. `GT/model.py:472-909` | See [section 5](#5-variant-delta-table) | Per variant |
| L5 environment | `GT/overrides/environment.py:36-137` on top of `RT/overrides/environment.py:39-184` | LOCAL: local dataset, loomy batch 1, workers, BEV layout shrink, image resize; KUBERNETES: dataset path rewrite | Only in that environment |
| L6 run mode | `RT/overrides/run_mode.py:60-173` | SHORT: 2 epochs x 10 steps, val off, warmup milestone 1, evil subsets 1; MEDIUM: <= 4 epochs x <= 2500 steps | Only in that run mode |
| L7 CLI | `config_manager.py:313-319` | Arbitrary dotlist merge | Highest precedence |
| L8 finalize | `MM/configs/run.py:673-679` -> `MM/configs/camera_backbone.py:218-257` | Deletes camera output encodings no task requests; raises if a requested stride is missing | Yes |

Build-time coupling: derived values (epoch length, LR warmup, cross-attn level counts, `detection_range`, metric bins) are computed once inside the builders from the values present at that moment. L5 to L7 change raw fields only and never recompute derived ones. Consequences: [F-04](#f-04), [F-33](#f-33), [F-41](#f-41), and the CLI caveats in 1.4.

```mermaid
flowchart TD
  CLI["entry script: train / evaluate / onnx_evaluate / export<br/>fixes PipelineStep"] --> LOAD["load_config_with_overrides<br/>XC/config/config_manager.py:273"]
  LOAD --> L0["L0 release get_run_config_loomy<br/>RT/model.py:1352<br/>trainer, LR schedule, UW loss, num_cams, radar crop"]
  L0 --> L1["L1 SDT get_run_config_loomy<br/>SDT/model.py:232<br/>model=SPARSE_DETECTION_TEMPORAL, BEV fusion off"]
  L1 --> L2["L2 GT builder<br/>GT/model.py:235<br/>cameras, lidar UNet, data, epochs, eval/export"]
  L2 --> TC["L2a task config<br/>TC:160 / _get_head_config TC:325 / _get_loss_config TC:491"]
  TC --> L3["L3 _sparse_task_head_gt_overrides<br/>GT/model.py:187<br/>C=512, Q=896, TR=256, top-k 300, jumbo"]
  L3 --> L4["L4 variant builder (optional)<br/>GT/model.py:472-909"]
  L4 --> STRUCT["OmegaConf.structured<br/>config_manager.py:269"]
  STRUCT --> L5{"L5 environment<br/>LOCAL / KUBERNETES<br/>(AZURE: none)"}
  L5 --> L6{"L6 run mode<br/>SHORT / MEDIUM<br/>(LONG: none)"}
  L6 --> L7["L7 CLI --overrides k=v<br/>OmegaConf.merge"]
  L7 --> OBJ["OmegaConf.to_object"]
  OBJ --> FIN["L8 finalize()<br/>run.py:674: prune unused camera encodings"]
  FIN --> SAVE["outputs/composed_config.yaml"]
  FIN --> BUILD["MultiModalUseCaseTrainingModule<br/>-> SparseDetectionTask -> SparseDetectionHead / FusionHeadLoss"]
```

### 1.3 Environment and run-mode overrides in detail

| Override | Field | Effect on GT | Evidence |
|---|---|---|---|
| LOCAL (release part) | `loomy_data_config.use_local_dataset=True`, loomy batch train/val 1, workers 2/1/1 | Local data at `GT/definitions.py:131` (`dyo_ground_truth_loomy` test data) | `RT/overrides/environment.py:59-68` |
| LOCAL (release part) | `trainer.train_epoch_length = int(650_000 / data_config.batch_size_train)` | Uses the **release** frame count and the GT `data_config` batch (6, not reset to 1): 108,333 steps. Masked by SHORT (10 steps), active with `--run_mode long` locally ([F-41](#f-41)) | `RT/overrides/environment.py:104-106`; `RT/model.py:239` |
| LOCAL (release part) | `limit_val_batches = int(800 / data_config.batch_size_val)` = 100 | Re-enables online validation locally even for TRAIN, unless SHORT sets it back to 0 | `RT/overrides/environment.py:105`; `RT/overrides/run_mode.py:84` |
| LOCAL (GT part) | BEV layout -> x [-32, 96], y [-64, 64] at 1.0 m (front-lidar layouts: x [0, 128]) for task `bev_layout`, all data `bev_layouts`, loader `bev_layout`, lidar and radar encoder layouts | **Does not** update `head_config.detection_range`, `fusion_head_params.detection_range` or `metric_configs`, which were computed from the GT layout at build time ([F-33](#f-33)) | `GT/overrides/environment.py:100-137`; `TC/:376-383` |
| LOCAL (GT part) | FC1 resized to 128x256, TV to 256x256 | Lower camera resolution locally | `GT/overrides/environment.py:84-96` |
| KUBERNETES (release part) | No-op for GT (`model is Model.RELEASE` is False; the `else` belongs to `loomy_data_config is None`) | - | `RT/overrides/environment.py:152-158` |
| KUBERNETES (GT part) | Rewrites `dataset_basepath` if it matches `/loomy-catalogs/(.+)` | The default GT path `.../loomy-catalogs-ada-migrated/ada_dyo_ground_truth/6` does **not** match (no `/` after `loomy-catalogs`), so the blob URL is kept ([F-34](#f-34)) | `GT/overrides/environment.py:44-51`; `GT/definitions.py:126` |
| SHORT | `max_epochs = min(8, 2)`, `train_epoch_length = 10`, `limit_val_batches = 0`, `limit_predict_batches = 2`, `limit_test_batches = 10` | Smoke-test size | `RT/overrides/run_mode.py:79-86` |
| SHORT | `SequentialLR.milestones = [1]` | Warmup effectively removed (switch to cosine after step 1) | `RT/overrides/run_mode.py:104-108` |
| SHORT | evil configs reduced to first subset | Faster eval | `RT/overrides/run_mode.py:32-57,141-145` |
| SHORT | `compile_backbone=False`, `image_logging_frequency=250` | - | `RT/overrides/run_mode.py:92-102,119` |
| MEDIUM | `max_epochs = min(8, 4)`, `train_epoch_length = min(len, 2500)` | LR schedule not rebuilt (warmup unchanged) | `RT/overrides/run_mode.py:166-171` |

### 1.4 CLI override caveats (inference unless noted)

- Merge happens on raw fields (`config_manager.py:318-319`). Changing `data_config.batch_size_train` or `loomy_data_config.batch_size_train` does not recompute `train_epoch_length` (`GT/model.py:375-378`) or the warmup (`RT/model.py:1600,1605`).
- `embed_dim` exists twice (`fusion_head_params.embed_dim` and `decoder_params.layer_params.embed_dim`, both set at `GT/model.py:218-219`). Overriding one only gives mismatched layer shapes (inference: shape error at the first decoder layer).
- `training_config.encoder_params_ref_lidar.output_strides` does not update `cross_attn_num_lidar_levels` (set from it at `GT/model.py:197-199`). A mismatch breaks the `zip(..., strict=True)` in `SD/deformable_cross_attention.py:697-699` (verified the strict zip; failure mode inference).
- `SparseDetectionHeadParams.__post_init__` (`PAR/:307-319`) checks `num_queries + memory_num_tokens + num_radar_queries >= max_detections`. It ran at L2a with base values (256 + 64 + 32 >= 256). Whether `OmegaConf.to_object` re-runs it with final values is inference.

---

## 2. Parameter reference

Column legend: **Def** = where the value is defined in the config chain (or the dataclass default). **Use** = where it is consumed. **Default** = dataclass default (or base-layer value when no dataclass default). **GT** = effective value in `sparse_detection_temporal_ground_truth_loomy`, TRAIN step, H100. Quality notes are hypotheses unless stated otherwise. "No-op" = the GT override writes the value that was already there.

### 2.1 Model and fusion head

| Parameter | Controls | Def | Use | Default | GT | Architecture | Quality (hypothesis) | Cost | Interactions |
|---|---|---|---|---|---|---|---|---|---|
| `config.model` | Data converter, convert/ONNX routing | `SDT/:238`, `GT/:263` (duplicate) | `MM/modules/data.py:46-52,96-98` | RELEASE (`RT/:1826`) | `SPARSE_DETECTION_TEMPORAL` | Selects `ada_data_to_sparse_detection_converter` + GT ghost filter | - | - | Does not select the architecture; that comes from `TaskConfigs` |
| `fusion_head_params.embed_dim` | Query/feature width in fusion head, embedders, heads, DN, memory | `TC/:333,412`; `GT/:219` | `SD/fusion_head.py:671,690,707,715-719`; `SD/head.py:167-177` | 256 | **512** | All query tokens [B, L, 512]; camera/lidar/radar embedders project 64 -> 512 | More capacity per query | Self-attn, FFN, cross-attn projections scale ~C^2 (FFN 512x2048 per token); 2x vs base | Must equal `layer_params.embed_dim`; head count must divide it (`SD/deformable_cross_attention.py:522`) |
| `layer_params.embed_dim` | Decoder layer width | `TC/:427`; `GT/:218` | `SD/transformer.py:54,65,79-94` | 256 | **512** | Same | - | - | Duplicate of the above |
| `num_queries` | Number of learned 3D reference points | `TC/:329,413`; `GT/:222` | `SD/fusion_head.py:672,721` | 256 | **896** | `nn.Parameter(torch.rand(896, 3))`, normalized [0,1]^3, content zero | More coverage of the 288 m x 96 m area (one point per ~31 m^2, derivation) | Attention O((P+Q+TR)^2 C); matcher size Q+TR = 1152 > 1024 forces jumbo Hungarian | With TR must exceed `max_detections` (`PAR/:307-319`) |
| `num_classes` | Classification outputs | `TC/:245,372` | `SD/fusion_head.py:681-683,706-710,739` | - | K = 4 (inference) | Logits [B, L, K]; DN background id = K | - | - | `predict_subclasses=False` (`GT/:300`) selects parent classes |
| `predict_subclasses` | Subclass multi-label targets | `GT/:300,317` | `TC/:132,372`; `SD/fusion_head_loss.py:1167-1175` | True (`TC/:73`) | **False** | One-hot parent targets | - | - | Also affects loader `source_label_to_class_id` (`TC/:132`) |
| `temporal_mode` | Memory bank + tracking | `TC/:414` | `SD/fusion_head.py:676-699`; `SD/head.py:211` | - | True | Builds `MemoryManager`, `TrackIdManager` | Temporal context | +256 tokens per frame | `initial_temporal_state` asserts it (`SD/task.py:674`) |
| `reorder_topk` | Keep tracked objects in fixed slots | `TC/:420` | `SD/memory_manager.py:465-469`; `SD/fusion_head.py:167`; savers `SD/task.py:733` | - | False | Top-k order is by score | - | - | - |
| `prioritise_tracks` | Score boost for tracks | `TC/:415` | `SD/fusion_head.py:679` | False | False | - | - | - | - |
| `num_head_internal_layers` | Hidden layers in cls/reg MLPs | default | `SD/fusion_head.py:708` | 2 | 2 | - | - | - | - |
| `has_latent_output` | Extra latent output | default | `SD/fusion_head.py:1156-1159`; `SD/head.py:644` | False | False | - | - | - | - |
| `predict_quality` | Centerness/yawness head | default | `SD/fusion_head.py:712` | False | False | No quality head | - | - | Enabling it adds sublosses with no `SublossConfig` (F-22) |
| `detection_range` (head and fusion head) | Box normalization, position rescaling, lidar/radar BEV sampling normalization, GT filtering | `TC/:376-383,446,452` | `SD/fusion_head.py:723-730`; `SD/head.py:164,483,522`; `SD/deformable_cross_attention.py:346-359` | (-51.2, -51.2, -5, 51.2, 51.2, 3) (`PAR/:228`) | x [-96, 192], y [-48, 48], z [-5, 5] | Lidar/radar BEV maps are sampled with coordinates normalized to this range, so it must equal the encoder BEV extent | Silent misalignment if it diverges from the encoder layout ([F-33](#f-33)) | - | Copied from `bev_layout` at task-config build time only |
| `max_detections` (head) | k of `InferenceBoxDecoder` top-k (inference/ONNX output size) | `TC/:454` | `SD/head.py:208-213`; `SD/fusion_head.py:161` | 300 (`PAR/:300`) | **256** (never overridden) | ONNX/inference emits 256 boxes | Recall cap at 256 per frame for ONNX eval ([F-01](#f-01)) | - | Differs from task `max_num_detections` = 300 |
| `max_num_detections` (task) | Top-k in torch savers/publishers | `TC/:285`; `GT/:225` | `SD/task.py:310,732,952,963,975,1032`; `SD/callbacks.py:199-207` | 100 | **300** | Torch eval decodes top-300 of 1152 | See F-01 | - | Several publishers use `DEFAULT_MAX_NUM_DETECTIONS = 224` instead (`SD/fusion_head.py:66`; `SD/task.py:982-1023,797-801`) |
| `camera_in_channels` / `lidar_in_channels` / `radar_in_channels` | Embedder input widths | `TC/:330-332,409-411`; `GT/:196` (lidar, no-op 64) | `SD/head.py:167,170,177` | - | 64 / 64 / 64 | `CameraEmbedder(64,512)`, `ConvBnAct2d(64,512)` for lidar and radar | - | Lidar 1x1 conv on full stride-4 map: 576x192x64x512 = 3.6 GMAC/sample (derivation) | Radar and lidar embedders are built unconditionally (`SD/head.py:170,177`) |
| `radar_embed_dim` | Radar embedder width | default | `SD/head.py:169-176` | None (= C) | None | Identity projector | - | - | Only relevant for 5v5r1l |
| `use_radar_queries` / `num_radar_queries` / `radar_query_*` | Dynamic radar proposals | defaults | `SD/fusion_head.py:673,747-752,933`; `SD/head.py:184-189,453` | True / 32 | True / 32, but **inactive** (radar head disabled, `GT/:301`) | Builds `_radar_feature_projector` and `_query_type_embed_radar` (dead params) | - | Small dead params | Counted in the `__post_init__` pool check (`PAR/:312`) although never used |
| `memory_state_type` | Memory state class | default | `SD/fusion_head.py:692`; `SD/task.py:272` | DEFAULT | DEFAULT | - | - | - | Output name prefix for ONNX state |
| `uw_fusion_head_loss_weight` | Post-UW weight of every fusion subloss | `TC/:456` | `SD/task.py:844-870` | 1.0 | 1.5 | - | Largely neutralized by per-task normalization ([F-36](#f-36)) | - | `normalize_post_uw_subloss_weights=True` (`RT/:1611`) |
| `quantization_overrides` | QNN quantization ranges | `TC/:296-302`; `GT/:230` | convert stage (inference) | merged base/camera/radar dicts | `{}` | - | - | - | QNN conversion skipped (`GT/:453`) |
| `return_input_feature_maps` | Return encoder maps | `TC/:339,455` | `SD/head.py` (inference) | None | None | - | - | - | - |

### 2.2 Transformer decoder

| Parameter | Controls | Def | Use | Default | GT | Architecture | Quality (hypothesis) | Cost | Interactions |
|---|---|---|---|---|---|---|---|---|---|
| `decoder_params.num_layers` | Decoder depth | `TC/:425`; `GT/:223` (no-op) | `SD/transformer.py:245-258`; `SD/task.py:843` | 6 (`PAR/:80`) | 4 | 4 layers, shared `PredictionHead`, 4x deep supervision | - | Linear in layers | Also sizes subloss registry (`SD/task.py:846-870`) and `_alphas` (`SD/transformer.py:259`) |
| `drop_last_decoder_layers` | Truncate decoder at run time | `GT/:224` (no-op) | `SD/transformer.py:262,300-301` | 0 | 0 | - | - | - | `< num_layers` asserted (`PAR/:91-93`) |
| `use_unet_skip_connections` | Skip blending between layers | `TC/:434` | `SD/transformer.py:259-260,306-308` | False | False | `_alphas` parameter created but unused (F-15) | - | - | - |
| `use_norm_layer` | LayerNorm after each layer | default | `SD/transformer.py:237,313` | False | False | Identity | - | - | - |
| `num_surviving_queries_per_layer` / `num_surviving_queries` | Token halting | default | `SD/transformer.py:59-61,238-261` | None | None | Off | - | - | Enabling it with temporal memory raises (`SD/transformer.py:289-292`) |
| `hybrid_attn_num_heads` | Self-attention heads | default | `SD/transformer.py:55`; `SD/fusion_head.py:700,740` | 8 | 8 | 64-d per head at C=512 | - | - | Also sizes the DN mask batch dim (B*8) |
| `hybrid_attn_num_group` | Sliced MHA groups | default | `SD/transformer.py:56` | 0 | 0 | - | - | - | - |
| `hybrid_attn_dropout` | Self-attn dropout | default | `SD/transformer.py:57` | 0.1 | 0.1 | - | - | - | - |
| `ffnn_intermediate_dims` | FFN hidden width | default | `SD/transformer.py:79-86` | 2048 | 2048 | Linear-BatchNorm-ReLU6 512->2048->512 (`norm="bn"`) | BN over DN + padded tokens (F-18) | 2 x 512 x 2048 MAC/token/layer = 2.1 M; 9.7 GMAC/sample at L=1152 x 4 layers (derivation) | - |
| `ffnn_dropout` | FFN dropout | default | `SD/transformer.py:85` | 0.1 | 0.1 | - | - | - | - |
| `dynamic_tanh_init_alpha` | DyT instead of LayerNorm | default | `SD/transformer.py:87-94` | None | None | LayerNorm x3, post-norm order: attn -> norm1 -> cross-attn -> norm2 -> FFN -> norm3 (`:188,202`) | - | - | - |
| `use_checkpoint` | Activation checkpointing per decoder layer in training | default | `SD/transformer.py:98,223-227` | True | True | Recompute in backward | - | Saves activations, adds ~1 extra forward per layer | Independent of the H200 switch `use_activation_ckpt` (`GT/:257-259`) ([F-40](#f-40)) |
| `batch_first` | Tensor layout | default | `SD/transformer.py:96-97` | True | True | - | - | - | - |

### 2.3 Deformable cross-attention

| Parameter | Controls | Def | Use | Default | GT | Architecture | Quality (hypothesis) | Cost | Interactions |
|---|---|---|---|---|---|---|---|---|---|
| `cross_attn_num_cameras` | Number of camera feature maps in the reduction | `TC/:432` (`num_cameras=5`); `GT/:204-206` = `sum(num_cams)` | `SD/transformer.py:69`; `SD/deformable_cross_attention.py:529-532` | 5 | 5 (TV 4 + FC1 1) | Sizes `ReduceConv1x1(512, 7)` | - | - | Must equal the number of camera inputs; derived from `training_config.num_cams` (`RT/:1645-1648`) |
| `cross_attn_num_camera_levels` | Feature levels per camera | `TC/:335`; `GT/:207-209` | `SD/deformable_cross_attention.py:514,529-531` | 1 | 1 | One stride per camera (TV 16, FC1 8) | - | - | 0 disables camera input (asserted against inputs `:576`) |
| `cross_attn_num_lidar_levels` | Lidar BEV levels | `TC/:336`; `GT/:197-201` = `len(output_strides)` | `SD/deformable_cross_attention.py:516,529-531` | 0 | **2** (strides 4, 32) | Two lidar maps sampled at the same xy | - | Two bilinear samples per query | Must match encoder `output_strides` |
| `cross_attn_num_radar_levels` | Radar BEV levels | `TC/:337`; `GT/:212-215` | `SD/deformable_cross_attention.py:515` | 1 | **0** | Radar branch off | - | - | 1 only when `radar_data_id` set (5v5r1l) |
| `cross_attn_num_points` | Sampling points per query | default | `SD/transformer.py:73`; `SD/deformable_cross_attention.py:171-200` | 1 | 1 | One metric 3D point per query = ref + Linear(q+pos) offset, bias init U(-2, 2) m (`bias=2.0`, `SD/transformer.py:74`) | Single point per sensor is a strong bottleneck (F-12) | Minimal | With `compute_weights=True` and P > 1 a latent layout mismatch exists (F-16) |
| `cross_attn_compute_weights` | Learned per-sample attention weights | `TC/:338,431` | `SD/deformable_cross_attention.py:540-550,603-610` | True (`PAR/:56`) | **False** | Fixed, non-trainable sum `ReduceConv1x1` over the 7 sampled maps (`XT/nn/blocks/reduce_conv.py:59-71`), then `output_proj`, dropout, residual (`SD/deformable_cross_attention.py:612-613`) | No sensor gating: out-of-view cameras still add a vector (F-10) | No `AttentionPredictor` | Makes `cross_attn_num_heads` and `avoid_softmax` irrelevant |
| `cross_attn_num_heads` | Heads for weighted sum | default | `SD/transformer.py:67`; used only in `_weight_and_sum_up_features` / `AttentionPredictor` (`SD/deformable_cross_attention.py:616-649,383-466`) | 8 | 8, **unused** | - | - | - | Only active with `compute_weights=True`; still asserted to divide C (`:522`) |
| `avoid_softmax` | ReLU6/count instead of softmax for weights | default | `SD/deformable_cross_attention.py:416-421` | True | True, **unused** | - | - | - | Same as above |
| `cross_attn_dropout` | Dropout on cross-attn output | default | `SD/deformable_cross_attention.py:538,613` | 0.1 | 0.1 | - | - | - | - |
| TV deformed-cylinder mapping | Projection model for TV | hard-coded `_map_deformed_cylinder_to_cylinder = True` | `SD/head.py:214,374-375` | - | True | TV sampled with plain cylindrical model | Systematic TV projection error if TV is deformed-cylindrical (F-11, inference) | - | Not a config field |
| Camera invalid-point handling | Behind-camera points | hard-coded `min_valid_z = 0.5` | `SD/deformable_cross_attention.py:273-289` | - | - | u = 1.1 (outside) -> zero padding sample -> embedder after sampling | F-10 (embedder adds calibration term) | - | - |

### 2.4 Memory and tracking

| Parameter | Controls | Def | Use | Default | GT | Architecture | Quality (hypothesis) | Cost | Interactions |
|---|---|---|---|---|---|---|---|---|---|
| `memory_num_frames` | Past frames kept as separate K/V | `TC/:418`; `GT/:220` (no-op, "breaks onnx") | `SD/fusion_head.py:675,688,742`; `SD/memory_manager.py:481-487` | - | 1 | No separate temporal K/V; tracks enter as appended queries | - | - | F-20 |
| `memory_num_tokens` (TR) | Tracked tokens carried to the next frame | `TC/:419`; `GT/:221` | `SD/fusion_head.py:676`; `SD/memory_manager.py:462-463`; `SD/head.py:211`; `SD/task.py:632,734,921-925` | 64 | **256** | Top-256 of all 1152 slots by max sigmoid score, `.detach()` (`SD/memory_manager.py:462-496`) | Track continuity limited to 256 objects; tracks outside top-256 are implicitly dropped (F-32) | +256 tokens in every attention/FFN/cross-attn | Loss cost bias applies to the last 256 slots (`SD/fusion_head_loss.py:387`); DN mask sizes (`SD/fusion_head.py:741-742`) |
| `tracker_high_threshold` | Birth / miss reset | `TC/:421` | `XT/nn/heads/object_detection/track_id_manager.py:76,82,85` | 0.7 (`PAR/:218`) | **0.35** | New track ID when an inactive slot scores >= 0.35 | Lower than default: earlier birth, more ID churn on FPs (hypothesis) | - | Equals `visualization_score_threshold` (unused in GT) |
| `tracker_low_threshold` | Miss count | `TC/:422` | `track_id_manager.py:77,83` | 0.6 | **0.25** | Score < 0.25 increments misses; [0.25, 0.35) neither resets nor increments (hysteresis) | - | - | - |
| `tracker_miss_tolerance` | Death | `TC/:423` | `track_id_manager.py:96` | 4 | 4 | Track deactivated when `num_misses > 4`, i.e. on the 5th consecutive low-score frame | - | - | Independent from memory top-k eviction |
| `memory_query_cost_bias` | Matching preference for memory slots | `TC/:500` | `SD/task.py:631`; `SD/fusion_head_loss.py:366-388,443` | 0.0 | **-1.25** | Added to cost of last TR slots when `max_track_id != -1` | Encourages tracks to keep their objects; applied to every memory slot, active or not (F-29) | - | `is_first_frame` = `max_track_id == -1` (`SD/memory_manager.py:158-165`) |
| `enable_temporal_training` / `update_every_n_steps` / `backprop_for_n_states` / `automatic_optimization` | Temporal training loop | `RT/:1670-1673`; `GT/:396-399` (duplicate) | `XT/training/temporal_training_module.py:78-108,179-200` | True / 2 / 2 / None (`:46-49`) | True / 1 / 1 / True | One optimizer step per frame | No BPTT (memory detached) | - | Automatic optimization *requires* 1/1 (`:84-92`), so `backprop_for_n_states` cannot be raised without manual optimization (F-28) |

### 2.5 Query denoising

| Parameter | Controls | Def | Use | Default | GT | Architecture | Quality (hypothesis) | Cost | Interactions |
|---|---|---|---|---|---|---|---|---|---|
| `denoising_params.enabled` | DN on/off | `TC/:437` | `SD/head.py:553-555` | (required) | True | DN queries prepended in training only | Faster matching convergence | +P tokens | - |
| `num_noise_groups` (G) | DN groups | `TC/:438` | `SD/fusion_head.py:734`; `SD/denoising.py:238-242,343` | (required) | 10 | P = 10 x max_gt in batch (`SD/denoising.py:343`); up to 2500 tokens with `MAX_BOX_COUNT=250` (`SD/definitions.py:30`) | - | Self-attn grows as (P+1152)^2: at max_gt = 100, L = 2152, ~3.5x the inference self-attn cost (derivation) | DN mask [B*8, L, L] |
| `noise_scale` | Centre noise vs half-extent | `TC/:439` | `SD/fusion_head.py:735` | - | 1.0 | Centre-only uniform noise | - | - | With threshold 0.7: ~66% negatives (F-30, from note 03) |
| `noise_trans` | Additive slack (m) | `TC/:440` | `SD/fusion_head.py:736` | - | 0.0 | - | Tiny objects get tiny noise | - | - |
| `large_displacement_threshold` | Relabel as background | `TC/:441` | `SD/fusion_head.py:737` | - | 0.7 | Per-axis threshold | - | - | F-30 |
| `dn_loss_weight` | DN loss scale | default | `SD/task.py:626`; `SD/fusion_head_loss.py:1195-1196` | 1.0 | 1.0 | - | - | - | - |
| `dn_class_average_factor` | DN cls normalizer | `TC/:499` | **not forwarded** (`SD/task.py:621-637`); constructor default used (`SD/fusion_head_loss.py:191,246,1190,747`) | 1.0 | config 0.22, **effective 1.0** | - | DN cls loss 4.5x smaller than configured ([F-02](#f-02)) | - | - |

### 2.6 Encoders

#### Camera

| Parameter | Controls | Def | Use | Default | GT | Architecture | Quality (hypothesis) | Cost | Interactions |
|---|---|---|---|---|---|---|---|---|---|
| `camera_backbone_configs[TV/FC1].encoder_backbone_type` | Backbone | `GT/:268-283` | camera encoder build (inference: `MM/components/multimodal_encoder.py`) | release configs (`RT/:1674-1681`) | YOLOv4-tiny for both | - | - | Light backbone | - |
| `output_encoding_channels` | Strides and channels returned | `GT/:273,280` | `MM/configs/camera_backbone.py:218-257` (pruned at finalize) | release: FC1 {16, 32}, TV {32} | TV {16: 64}, FC1 {8: 64} | TV at stride 16, FC1 at stride 8 | Higher resolution than release | - | Must contain `head_config.camera_strides` (`SD/task.py:260-268`; `camera_backbone.py:248-257`) |
| `camera_feature_map_strides` / `_ref_views` | Head camera strides | `GT/:266-267,292-293` | `TC/:226-237`; `SD/head.py:365,370` | (32, 32) | (16, 8), WIDE/WIDE | - | - | - | Order of `camera_data_ids` = dict key order (TV, FC1) (`GT/:291`) |
| `activation_function` | Backbone activation | `GT/:270,277` | (inference) | - | relu | - | - | - | - |
| `image_downsampling_factor` | Input downsampling | `GT/:271,278` | (inference) | - | None | - | - | - | LOCAL resizes images instead (`GT/overrides/environment.py:84-96`) |
| `use_activation_checkpointing` | Encoder checkpointing | `GT/:257-259,274,281` | (inference) | - | True (H100), False (H200) | - | - | Trades compute for memory | Decoder checkpointing is separate (2.2) |
| `num_cams` | Views per camera stream | `RT/:1645-1648` | `GT/:204-206` -> cross-attn | - | FC1 1, TV 4 | 5 camera maps | - | - | - |
| `camera_encoder_split_config` | Camera output split | `SDT/:203`; `GT/:400` (duplicate) | (inference) | BEV | CAM | No camera BEV projection | - | Saves BEV projection | `enable_multimodal_bev_fusion=False` (`SDT/:201`) |
| `CameraEmbedder` / `CalibEmbedder` | Post-sampling projection 64 -> 512 plus calibration embedding | not configurable | `SD/head.py:167-168,384-399` | - | - | Calibration vector 14-d -> C | F-10 | Cheap (only sampled points) | - |

#### Lidar (REF_LIDAR)

| Parameter | Controls | Def | Use | Default | GT | Architecture | Quality (hypothesis) | Cost | Interactions |
|---|---|---|---|---|---|---|---|---|---|
| `encoder_params_ref_lidar` type | Encoder family | `GT/:409-419` | `MM/components/lidar/lidar_encoder.py:58-108` | None (`MM/configs/train.py:119`) | `UnetLidarEncoderParams` | PointPillars + LidarUNet | - | - | Replaced by `DeepLidarEncoderParams` in DLE |
| `voxelizer_type` | Voxelizer | `GT/:410` | `MM/components/lidar/definitions.py:92-122` | PointPillars | PointPillars | Pillar grid = BEV layout cells: 2304 x 768 at 0.125 m (derivation from `MM/configs/geometry.py:124-131`) | Fine grid | Large pillar grid | `grid_resolution_increase_factor` = 1 |
| `bev_layout` | Lidar extent/resolution | `GT/:411` (= `GROUND_TRUTH_BEV_LAYOUT`) | `definitions.py:102-109` | - | x [-96, 192], y [-48, 48], 0.125 m | - | - | - | Must equal head `detection_range` xy (F-33) |
| `min_z` / `max_z` | Pillar z range | default | `definitions.py:103-104` | -5 / 5 | -5 / 5 | - | - | - | Matches head z range (`TC/:379-382`) |
| `num_output_features` | Lidar channels | `GT/:407,412` | `lidar_encoder.py:81`; `GT/:196` -> `lidar_in_channels` | 64 | 64 | - | - | - | - |
| `output_strides` | Returned strides | `GT/:408,413` | `lidar_encoder.py:67,101-106,156-160`; `GT/:197-199` | (2,) | **(4, 32)** | UNet decoder computed down to stride 2 with heads for 2, 4, 8, 16, 32; only 4 and 32 returned (`lidar_encoder.py:77-86`; `MM/components/lidar/lidar_unet.py:106-144`) | Stride 4 (0.5 m, 576 x 192) and 32 (4 m, 72 x 24) (derivation) | Unused heads 2/8/16 computed (F-17) | Sets `cross_attn_num_lidar_levels` |
| `activation_function` | UNet activation | `GT/:415` | `lidar_encoder.py:85` | hard_swish | hard_swish | - | - | - | - |
| `bridge` / `use_bifpn` | Bridge / neck | `GT/:416-417` | `lidar_encoder.py:84,90-99` | None / False | None / False | No neck | - | - | - |
| `use_activation_checkpointing` | Lidar checkpointing | `GT/:418` | `lidar_encoder.py:108,113-115` | False | True (H100), False (H200) | - | - | - | - |
| `zero_out_intensity` | Drop intensity feature | default | `lidar_encoder.py:107,138-141` | False | False | - | - | - | True in fc1_innoviz, reset to False in DLE (F-08) |

#### Radar (inactive in GT default)

| Parameter | Controls | Def | Use | Default | GT | Architecture | Quality (hypothesis) | Cost | Interactions |
|---|---|---|---|---|---|---|---|---|---|
| `radar_data_id` | Radar enable | `GT/:294` | `SD/task.py:595`; `GT/:212-215` | RADAR_QUARTER_RES (`TC/:166`) | **None** (RADAR not in `LIDAR_FC1_TV_INPUT_MODALITIES`, `GT/definitions.py:56-62`) | No radar branch | - | - | 5v5r1l enables |
| `radar_encoder_params.bev_layout` | Radar grid | `GT/:423-430` | radar encoder (inference) | `FAR_RANGE_EXTENDED_BEV_LAYOUT` (`RT/:1384`) | GT extent at 0.5 m | Unused in default | - | - | LOCAL resets it to the lidar layout (F-06); crop layout stays release (`RT/:1394-1405`) |
| `radar_encoder_params.use_activation_checkpointing` | - | `GT/:422` | (inference) | - | True (H100) | - | - | - | - |
| `enabled_radar_head` / `radar_head_params` | Aux radar BEV head | `GT/:301`; `TC/:396-405` | `SD/head.py:180-182,218-239` | - | disabled | No radar head, no radar queries | - | - | `radar_head_loss_enabled=False` (`TC/:512`) |
| `FixedRadarDropoutConfig` | Radar FOV dropout transform | `RT/:1051` | loader (inference) | - | inherited | - | - | - | Only matters in 5v5r1l (inference) |

#### Fusion-level modality dropout

| Parameter | Controls | Def | Use | Default | GT | Architecture | Quality (hypothesis) | Cost | Interactions |
|---|---|---|---|---|---|---|---|---|---|
| `modality_dropout_params.probability` | Per-sample chance of dropping one modality group | `TC/:173,443-445` | `SD/head.py:215,558,910-946` | (required) | 0.1 | Features zeroed for camera group or lidar; at least one sample keeps all (`:930`) | Robustness to sensor loss; camera calib embedding still added (F-10) | - | Disabled automatically when only one modality is active (`:924-925`) |
| `steady_dropout_iterations` | Frames a dropout pattern is held | `TC/:444` | `SD/head.py:843,927-945` | 1 | 11 | Roughly one 10-frame sequence (inference) | - | - | Batch slots are sequences |
| `training_config.modality_dropout_params` | Encoder-level dropout | default | `MM/modules/training.py:162` | None | None | - | - | - | Distinct from the head-level field (two fields with the same name) |

### 2.7 Loss and matching

| Parameter | Controls | Def | Use | Default | GT | Architecture | Quality (hypothesis) | Cost | Interactions |
|---|---|---|---|---|---|---|---|---|---|
| `fusion_head_loss.class_loss_weight` | Cls loss weight and focal-cost weight in matching | `SD/definitions.py:627` | `SD/task.py:622`; `SD/fusion_head_loss.py:244,252-253` | 2.0 | 2.0 | - | - | - | Same value doubles as matching cost weight |
| `bbox_loss_weights` | Per-coordinate L1 weights (16) and box cost weights | `SD/definitions.py:628-645` | `SD/task.py:623`; `SD/fusion_head_loss.py:243,249` | xy 0.5, z/lwh/sin/cos 0.25, lights 0, motion 0.25 | same | - | Motion in loss but not in matching cost (note 03) | - | - |
| `sigmoid_focal_loss_alpha` / `_gamma` | Focal loss | `SD/definitions.py:648-649` | `SD/task.py:627-628`; `SD/fusion_head_loss.py:261-262` | 0.4 / 1.0 (config), 0.25 / 2.0 (constructor) | 0.4 / 1.0 | - | Matching focal cost uses alpha 0.25, gamma 2 (F-21) | - | - |
| `use_jumbo_hungarian` (fusion) | CUDA Hungarian variant | `GT/:227` | `SD/task.py:629`; `XE/matching/hungarian_matcher.py:60-61,223-229` | False | True | Supports up to 2880 workers vs 1024 | - | 10-15% slower matcher | Needed because Q+TR = 1152 > 1024 (inference: workers ~ predictions) |
| `use_jumbo_hungarian` (camera) | Same for focal heads | `GT/:228` | `SD/task.py:640,652` | False | True, **no effect** | Camera loss disabled (`TC/:503`) | - | - | F-03 |
| `image_cost_weight` / `num_cameras` | 2D projection cost and loss | `SD/definitions.py:651-652` | `SD/fusion_head_loss.py:240-241,249` | 0.0 / 0 | 0.0 / 0 | Off | - | - | `d*_loss_proj` subloss configs still registered (`SD/task.py:857-860`) (F-36) |
| `centerness_*`, `yawness_loss_weight` | Quality losses | `SD/definitions.py:654-657` | `SD/task.py:633-636` | 1.0 / 1.0 / 1.0 / 0.05 | same, inactive | - | - | - | Only with `predict_quality` |
| ignore tolerances | Ignore-region matching | constructor defaults | `SD/fusion_head_loss.py:192-193,257-258` | 0.15 relative r, 1.0 m transverse | same | - | - | - | Not exposed in `FusionHeadLossConfig` |
| `camera_head_loss.*` | Focal head losses | `TC/:502-511` | `SD/task.py:639-655` | - | enabled=False | No camera heads (`TC/:374,385-394`) | - | - | `enabled_focal_heads=False` (`GT/:299`) |
| `num_camera_losses` | Number of focal losses | `TC/:513` | `SD/task.py:654` | 1 | 0 | - | - | - | - |
| `loss_aggregation` | Multi-task loss combination | `RT/:1610` | UW loss (`XT/losses/multi_task/uncertainty_weighted_task_loss.py:186-200`) | "average" (`MM/configs/train.py:101`) | "uncertainty_weighted" | Per subloss `w * (L / (c e^{2s}) + s)` | - | - | Learnable `log_sigmas` are optimized (`MM/modules/training.py:334`) |
| `normalize_post_uw_subloss_weights` | Normalize post-UW weights per task | `RT/:1611` | `uncertainty_weighted_task_loss.py:119,188-189,280-306` | True | True | Fusion subloss weight = 1.5 / 37 | F-36 | - | Denominator includes 7 radar and 4 proj entries that never produce a loss |
| `task loss_weight` | Task weight | `TC/:269` | `SD/task.py:581-583` | - | 1.0 | - | - | - | - |
| `gt_filter_path` | Ghost-box JSON | `TC/:321` | `MM/modules/data.py:76-98` | None | `sign_bridge_ghosts_in_training.json` | GT boxes removed in the data converter | Applies to every stage that uses the converter (inference: eval too, F-26) | - | Inherited, not GT-specific (F-09) |

### 2.8 Data and iterators

| Parameter | Controls | Def | Use | Default | GT | Architecture | Quality (hypothesis) | Cost | Interactions |
|---|---|---|---|---|---|---|---|---|---|
| `enabled_modalities` | Loaded streams and enabled encoders | `GT/:240,307,401-404` | `XC/datasets/loomy/config/input.py` (inference); training module | `LIDAR_FC1_TV_INPUT_MODALITIES` | TV, FC1, REF_LIDAR, TEMPORAL_STATE, REL_ODOM | No radar | - | - | Drives `radar_data_id`/`lidar_data_id` (`GT/:294-295`) |
| `skip_input_validation_for_modalities` | Strict input validation | `SDT/:209` (None); `GT/:404` | training module (inference) | - | all enabled modalities | Validation skipped for every input | Hides missing-sensor issues (hypothesis) | - | - |
| `dataset_config` | Dataset name/version/path/label stream | `GT/:241,340-343,369-371`; `GT/definitions.py:117-132` | Loomy data module | - | `dyo_ground_truth`, train v13, val/test v14, label stream `LABEL_DYO_GROUND_TRUTH` | - | - | - | KUBERNETES path rewrite does not match (F-34) |
| `label_definition` | Label set and classes | `GT/:239,297,322-324` | loader (`TC/:141-145`), metrics (`TC/:87-93`) | `boxes_generic_4class` 2.5.1 | `boxes_generic_extended_vru_veh_only_5class` 1.0.2, background "Label" (`XC/datasets/combined/definitions.py:16,23-27`) | K = 4 (inference) | - | - | `training_config.background_id` still from the 4-class set (`SDT/:207`), unused (F-07) |
| `bev_layout` | Task/data/lidar/metrics geometry | `GT/:238,296,311,326,411` | many | `FAR_RANGE_BEV_LAYOUT` | `GROUND_TRUTH_BEV_LAYOUT` x [-96, 192], y [-48, 48], 0.125 m (`MM/configs/geometry.py:124-131`) | - | Rear 96 m and front 192 m coverage | Large lidar grid | `fusion_bev_layout` None -> same layout for head |
| `MAX_BOX_COUNT` | Max GT boxes per frame | `SD/definitions.py:30` | `TC/:147` | 250 | 250 | DN size bound | - | - | - |
| `batch_size_train` | Per-GPU batch | `GT/:329-336` | data module; `GT/:376` epoch length | release 16 (`RT/:1035`) | **6** (H200 10); 1 for convert/export/ONNX eval/ONNX viz | B=6 sequences in parallel | - | Memory driver | Written to both `data_config` and `loomy_data_config` |
| `batch_size_val` | Val batch | `GT/:332-336` | data module; `GT/:381` | 8 | 8 (1 for convert/ONNX) | - | - | - | - |
| `iterator_configs` (TRAIN) | Recording sampling | `GT/:353-360`; `GT/data_filters.py:141-206` | Loomy generator | SDT keeps only `sparse_detection_default` (`SDT/:187-189`) | two iterators: manual weight 0.05, auto weight 0.95 | ~5% of frames from manual-label recordings (sampling probability, `data_filters.py:152-160`) | Auto-label quality dominates (hypothesis) | - | Val/calib weights are reset to 1/N (`data_filters.py:159-160`); a recording with both label types can be drawn by both iterators (inference) |
| `iterator_configs` (other steps) | Recording sampling | `GT/:361-366`; `data_filters.py:63-97` | - | - | `filter_recordings_for_training`: test = manual only (`data_filters.py:26-33`) | - | Test metrics on manual labels only | - | - |
| `iterator_sequence_length` | Frames per sequence | `GT/:349-351` | `TaskIteratorConfig.sequence_length` | - | 10 (train), -1 = full sequence for eval (`XE/datasets/loomy/iterator.py:36`), 5 for convert (`RT/:236`) | - | - | - | - |
| `data_config.sequence_length`, `sampling_step_size` | Legacy CSV data module | `GT/:337-338` | Only legacy `XC/datasets/combined/data_module.py` | - | 10 / 20 | None (Loomy module always used, `MM/modules/data.py:55-73`) | - | - | Dead (F-05) |
| shuffle | Frame shuffling | `RT/:1040-1041` | Loomy module | - | FRAME over 40 recordings in TRAIN | - | - | - | - |
| `loomy_loader_config` (task) | Mirror of task stream config | `TC/:315-319`; `GT/:320` | Only at release build (`RT/:1058-1067`); no runtime consumer found in `xtorch_usecases/src` | - | = `loomy_data_config.task_stream_configs` | - | - | - | Stale in lidar_only (F-09), no runtime effect found |

### 2.9 Trainer, optimizer and scheduler

| Parameter | Controls | Def | Use | Default | GT | Architecture | Quality (hypothesis) | Cost | Interactions |
|---|---|---|---|---|---|---|---|---|---|
| `trainer.max_epochs` | Epochs | `RT/:1563`; `SDT/:198`; `GT/:374` | Lightning | 5 | **8** (`GT/definitions.py:26`) | - | - | Wall clock | SHORT 2, MEDIUM 4 |
| `trainer.train_epoch_length` | Steps per epoch | `SDT/:194-196`; `GT/:375-378` | Lightning; `estimated_stepping_batches` | - | 600,000 // (6 x world size) = 100,000 / W (`MM/configs/model/common.py:40-42`) | - | - | - | Not used by warmup (F-04) |
| `lr_scheduler_config.learning_rate` | Peak LR | `RT/:1593` | `MM/modules/training.py:336-341` | - | 1e-3 | - | - | - | Not rebuilt by GT |
| `weight_decay` | AdamW decay | `RT/:1594` | `training.py:339` | - | 0.01 on all params incl. norms, biases, log-sigmas | - | F-27 | - | - |
| AdamW `eps` | Optimizer epsilon | hard-coded | `training.py:340` | `optimizer_epsilon=1e-5` (`MM/configs/train.py:53`) | 1e-5 | - | - | - | `optimizer_epsilon` only read on the Muon path (`training.py:378`) ([F-38](#f-38)) |
| warmup `LinearSchedulerConfig` | Linear 0.1 -> 1.0 | `RT/:1597-1601,1604-1606` | `XC/config/learning_rate_scheduler.py:58-66,141-147` | - | total_iters = milestone = int(0.15 x 650,000 // (16 W)) ~ 6,093 / W steps | ~0.76% of the 800,000 / W GT steps (derivation) | Very short warmup at 2.67x smaller batch than intended (hypothesis) | - | F-04 |
| `CosineAnnealingSchedulerConfig` | Decay after warmup | `RT/:1602` | `learning_rate_scheduler.py:80-90` | min ratio 0.01 | min ratio 0.001, `T_0` = total steps, `T_mult` 4 | - | Ends at ~1.4e-4 of the peak-min span above min (derivation), effectively min | - | Finetune ends at ~2.4% of peak (2.10) |
| scheduler interval | Step-wise | `training.py:395-398` | - | - | per step | - | - | - | - |
| `gradient_clip_val` | Grad clipping | `RT/:1568` | Lightning | - | 1.0 | - | - | - | - |
| `precision` | Mixed precision | `RT/:1579` | Lightning | - | bf16-mixed | - | - | - | - |
| `tolerated_nan_gradients_per_epoch` | NaN tolerance | `RT/:1609` | training module (note 03) | -1 | 10 | - | - | Gradient check overhead (`MM/configs/train.py:103`) | - |
| `log_every_n_steps` | Logging | `RT/:1572`; `SDT/:197`; `GT/:379` | Lightning | 1000 | 250 | - | - | - | - |
| `limit_val_batches` / `check_val_every_n_epoch` | Online validation | `GT/:391,393` then `GT/:466-467` | Lightning | - | TRAIN: 0 / None; other steps: 800 // (8 W) / 1 | No online val in TRAIN | - | - | Set twice (F-07); LOCAL re-enables (1.3) |
| `limit_predict_batches` | Predict limit | `GT/:384,392` | Lightning | - | None | - | - | - | SHORT 2 |
| `strict_loading` | Checkpoint strictness | `RT/:1651` | checkpoint loading | False | False (train), True (eval/viz) | - | Partial loads silently allowed in train | - | - |
| `train_checkpoint` | Init checkpoint | `MM/configs/run.py:232` | `MM/train.py:209-258` | None | None -> single-camera encoder init (`MM/train.py:253-258`; `MM/configs/train.py:67-93`) | - | - | - | `checkpoints_pretrained` from `--input_folder` wins over it (F-31) |

### 2.10 Finetune-specific (variant `sparse_detection_temporal_finetune_ground_truth_loomy`)

| Parameter | Def | GT finetune value | Notes |
|---|---|---|---|
| `max_epochs` | `GT/:637,674` | 3 | - |
| frames per epoch | `GT/:638,670-675` | 100,000 -> 100,000 // (6 W) steps | Computed with the batch in place at that time |
| LR | `GT/:639,676-690` | 1e-4, wd 0.01, warmup 30% of one epoch (`:684,688`), cosine min ratio 0.001 | Cosine `T_0` = total steps (3 epochs, `learning_rate_scheduler.py:87`) but it starts after 0.3 epoch, so it ends at elapsed/T_0 = 2.7/3 = 0.9 of its period: LR ~ 0.5 (1 + cos(0.9 pi)) ~ 2.4% of peak, not the 0.1% floor (derivation, assumes `estimated_stepping_batches` = epochs x epoch length) |
| iterators | `GT/:657-666`; `data_filters.py:100-138,237-262` | manual labels only for train/val/test, **for every pipeline step** | Not gated by pipeline step, unlike the base (`GT/:353`) |
| checkpoint | `GT/:693-705` | arg > `config.train_checkpoint` > `input_folder/checkpoints` | `str(None)` written before the assert (`:703-704`); `checkpoints_pretrained` precedence in `MM/train.py:231-238` (F-31) |
| online eval | `GT/:707-710` | off (`limit_val_batches=0`, `num_sanity_val_steps=0`, `check_val_every_n_epoch=None`) for every pipeline step | [F-42](#f-42) |

### 2.11 Evaluation, export, publish

| Parameter | Controls | Def | Use | Default | GT | Notes |
|---|---|---|---|---|---|---|
| `evil_config_selection_name` | evil YAML set | `GT/:290` | `TC/:270-281` | "alliance_sequential" | "ground_truth" | VALIDATE uses online config, PREDICT offline; combined metrics YAML "online" only for TRAIN |
| `eval_objectness_threshold` | Saver score floor | `TC/:282` | `SD/task.py:729,1253,1476` | - | 5e-5 | Effectively keeps all top-k boxes |
| `metric_configs` | Detection/tracking KPI config | `GT/:298`; `TC/:77-107` | `SD/task.py:942-943` | - | per-class range 192 m, 5 m bins x [-97.5, 192.5], y [-47.5, 47.5] (derivation from `TC/:90-100`), working point 0.3, tracking min score 0.3, ignore-region filtering on for tracking only | Bins computed from the GT layout at build time |
| `visualization_score_threshold` | Image writer score | `TC/:266` | `SD/task.py:805-815` only | 0.5 | 0.35, **unused** | Image writer is None when focal heads are off (`TC/:255-263`) ([F-39](#f-39)) |
| `prediction_saver_callback_config` | Extra saver | `TC/:304-309` | `SD/task.py:779-803` | - | disabled | Its extractor would use top-224 (`SD/task.py:797-801`) |
| `enable_worst_case_frames_visualization` | Worst-frame PNGs | default | `SD/task.py:766-776` | True | True (eval steps) | - |
| `eval_config.eval_onnx_model_file` | ONNX eval model | `GT/:436-442` | `MM/evaluate.py:85`; `MM/modules/training.py:698-702,753` | - | export ONNX for `evaluate_onnx`/`visualization_onnx`, else None | ONNX output top-256 (F-01) |
| `eval_config.eval_full_model` | Full-model eval | `GT/:446` | eval pipeline (inference) | False (`RT/:1701`) | True | - |
| `eval_config.run_environment` | evil processes | `GT/:447-450` | evil | - | all CPUs, compute type from step | Overrides SDT (`SDT/:216`) |
| `qnn_embedded_*_configs`, `convert_config.qnn_backends`, `skip_qnn_conversion`, `skip_subgraph_preparation`, `skip_quantization_check` | QNN flow | `GT/:444-455` | convert/eval (inference) | release QNN on | all off | - |
| `convert_config.skip_inference` | ONNX inference in convert | `GT/:443` | convert (inference) | False | False | Contradicts docstring `GT/:251` (F-08) |
| `convert_config.num_calib_samples` | Calibration samples | `SDT/:256` | convert (inference) | 500 | 665 | Kept although QNN off |
| `convert_config.inputs_config` | QNN inputs | `SDT/:253-254`; `GT/:452` | convert | - | [] | - |
| `onnx_export_dynamic_batch_axis` | Dynamic batch | `GT/:456` | convert/export | False | False | ONNX batch fixed (batch 1 at export via CONVERT fallback) |
| `export_config.layer_name_mappings` | ONNX input/output names | `GT/:457` (per variant 489, 533, 561, 580, 862) | export | - | `LAYER_NAME_MAPPINGS` (`GT/:116-125`) | Default mapping has no lidar output names; lidar_only/5v5r1l add `LIDAR_ENCODER_DUAL_OUTPUTS` |
| `export_config.model_partition` | Deployable subgraphs | `SDT/:259-263`; `GT/:458` | export | - | [] (single graph) | - |
| `export_config.overwrite_output_names` | Output names | `GT/:179-184,459` | export | - | box, motion, sum-hard-entropy, tracking-state outputs | Tracking state is fed back as ONNX inputs (note 04, not re-verified) |
| `publish_config` | Publish | `GT/:460` | `MM/publish.py:405` | - | new `MultiModalPublishConfig(trigger_dyo_offline_model_export=True)` | Drops SDT `deployment_to_bazel_mapping` (`SDT/:266-270`) |
| `enable_csv_logging` | CSV logger | `SDT/:227`; `GT/:390` | `XT/training/runner.py:448,462` | eval only | True for all steps | Justified by online eval, which is off in TRAIN (F-07) |
| `callback_config.image_logging_frequency` | Image logging | `SDT/:182`; `GT/:462` | callbacks | 1000 | 500 | SHORT resets to 250 |
| `dataset_inspect_config` | Dataset inspection | `GT/:463` | - | None | `DatasetInspectionConfig()` | - |

---

## 3. Problematic parameters

Severity: **High** = changes what is trained or evaluated; **Medium** = wrong under some run conditions or misleading for experiments; **Low** = dead or cosmetic. F-01 to F-32 are the discovery-note IDs (re-verified here); F-33 to F-43 are new.

### 3.1 Not forwarded, unused or dead

| ID | Parameter | Evidence | Effect | Severity |
|---|---|---|---|---|
| <a id="f-02"></a>F-02 | `fusion_head_loss.dn_class_average_factor = 0.22` | Set `TC/:499`; `FusionHeadLoss(...)` call lists every other field but not this one (`SD/task.py:621-637`); constructor default 1.0 (`SD/fusion_head_loss.py:191,246`) used at `:1190` in `/(class_average_factor * weighted_num_matches)` (`:747`) | DN classification loss is 1/0.22 = 4.5x smaller than configured, on all 4 layers | High (confirmed) |
| F-03 | `camera_head_loss.use_jumbo_hungarian = True` | `GT/:228`; camera loss built only if `enabled` (`SD/task.py:640`), which is False (`TC/:503`, `GT/:299`) | None | Low |
| F-05 | `data_config.sequence_length`, `data_config.sampling_step_size` | `GT/:337-338`; only the legacy combined data module reads them; GT always uses `LoomyDataModule` (`MM/modules/data.py:55-73`) | None; the real sequence length is `iterator_sequence_length` (`GT/:349-351`) | Low |
| F-12 | `cross_attn_num_heads = 8`, `avoid_softmax = True` | Only used by `AttentionPredictor`/`_weight_and_sum_up_features`, built only when `compute_weights` (`SD/deformable_cross_attention.py:540-550,603-605`); GT `compute_weights=False` (`TC/:338`) | Names suggest multi-head deformable attention; actual aggregation is an unweighted sum | Medium (misleading) |
| F-15 | `use_radar_queries=True`, `num_radar_queries=32`, `use_unet_skip_connections` | `_radar_feature_projector`, `_query_type_embed_radar` built (`SD/fusion_head.py:747-752`) but used only with radar queries (`:933-939`), which need the disabled radar head (`SD/head.py:451-473`); `_alphas` always built (`SD/transformer.py:259`); `_radar_embedder`, `_lidar_embedder` built unconditionally (`SD/head.py:170,177`) | Dead parameters (no grad); +32 phantom queries in the pool assertion (`PAR/:312`) | Low |
| F-20 | `memory_num_frames = 1` | `GT/:220` writes the base value (`TC/:418`) | No-op; comment documents an ONNX limitation | Low |
| <a id="f-38"></a>F-38 | `training_config.optimizer_epsilon` | Field `MM/configs/train.py:53`; AdamW path hard-codes `eps=1e-5` (`MM/modules/training.py:340`); field read only on the Muon path (`:378`) | CLI override of `optimizer_epsilon` has no effect for GT | Low |
| <a id="f-39"></a>F-39 | `visualization_score_threshold = 0.35` | `TC/:266`; read only by the image writer (`SD/task.py:805-815`), which is None without focal heads (`TC/:255-263`) | None | Low |
| F-43 | `DYO_OFFLINE_CHECK_VAL_EVERY_N_EPOCH = 1` | Defined `GT/definitions.py:28`, no reference anywhere in `xtorch_usecases/src`; builder uses literal 1 (`GT/:393,467`) | None | Low |
| <a id="f-37"></a>F-37 | `use_jumbo_hungarian` in lightweight | `GT/:227` inherited; lightweight Q+TR = 512 + 128 = 640 (`GT/:735-736`) < 1024 | Pays the 10-15% jumbo slowdown (`XE/matching/hungarian_matcher.py:60-61`) without need (inference: worker count follows prediction count) | Low |
| - | `training_config.background_id` | `SDT/:207` (4-class set); no consumer found in `xtorch_usecases/src/xtorch_usecases/multimodal` beyond config builders; release comment "seems to be unused" (`RT/:1591`) | None today; wrong value if ever consumed | Low (F-07) |

### 3.2 Duplicated or overridden elsewhere

| ID | Parameter | Evidence | Effect | Severity |
|---|---|---|---|---|
| F-07 | `trainer.limit_val_batches`, `check_val_every_n_epoch` | `GT/:391,393` then overwritten `GT/:466-467` | Readers of the first block get the wrong idea (online val is off in TRAIN) | Low |
| F-07 | temporal flags | `RT/:1670-1673` and `GT/:396-399` (same values) | None | Low |
| F-07 | `camera_encoder_split_config`, `bev_config_near_range`, `log_every_n_steps`, `config.model` | `SDT/:203,202,197,238` and `GT/:400,327,379,263` | None | Low |
| F-07 | `enable_csv_logging = True` | `GT/:385-390` justifies it with online evaluation, which `GT/:465-467` disables for TRAIN; SDT deliberately disabled it for training because of flaky CSV I/O (`SDT/:221-227`) | Re-enables the CSV logging that was disabled to avoid crashes in training (inference: risk returns) | Medium |
| - | Two `embed_dim` fields | `GT/:218-219` | Must be overridden together (1.4) | Medium |
| - | Two `modality_dropout_params` fields | head `TC/:443-445` vs `training_config.modality_dropout_params` (`MM/configs/train.py:60`, used `MM/modules/training.py:162`) | Easy to override the wrong one | Low |
| <a id="f-01"></a>F-01 | Three top-k sizes | head `max_detections=256` (`TC/:454` -> `SD/head.py:208-209`) never overridden; task `max_num_detections=300` (`GT/:225`) used by torch saver (`SD/callbacks.py:199-207`) and publishers (`SD/task.py:952,963,975,1032`); trifocal projection publishers and the prediction-saver extractor omit it and use `DEFAULT_MAX_NUM_DETECTIONS=224` (`SD/fusion_head.py:66`; `SD/task.py:982-1023,797-801`) | Torch eval scores up to 300 boxes, ONNX eval at most 256, some visualizations 224. Torch vs ONNX metrics are not comparable at low score thresholds; memory carries only 256 tracks, so detections ranked 257-300 cannot be continued (inference) | High |
| F-04 | LR warmup length | Warmup = int(0.15 x release epoch length) (`RT/:1600,1605`) computed with release frames 650,000 (`RT/:239`) and release batch 16 (`RT/:1035`); GT replaces epoch length and batch (`GT/:333-336,375-378`) but never rebuilds `lr_scheduler_config` | ~6,093 / W warmup steps vs 800,000 / W total: 0.76% instead of 15% of one epoch (= 1.9% of the run) | Medium |
| F-04b | finetune_lightweight epoch length | Finetune computes steps with batch 6 (`GT/:670-675`) and the schedule (`:676-690`); lightweight then sets batch 8 (`GT/:739-742`) without recomputing | Each "epoch" is 100,000 / 6 x 8 ~ 133,000 frames (H100; derivation) | Medium |
| F-06 | Radar layout | x4-coarser radar layout (`GT/:421-430`) unused without RADAR; LOCAL sets radar = local lidar layout (`GT/overrides/environment.py:133-135`); crop layout stays release (`RT/:1394-1405`) | Inconsistent radar geometry across environments (5v5r1l) | Low (default) / Medium (5v5r1l) |
| <a id="f-41"></a>F-41 | Local `train_epoch_length` | Release LOCAL override `int(650_000 / data_config.batch_size_train)` (`RT/overrides/environment.py:106`) with `data_config.batch_size_train = 6` (GT sets both data configs, `GT/:333-336`; LOCAL only resets the loomy one, `RT/overrides/environment.py:64`) | Local long runs: 108,333 steps at batch 1 with a warmup of ~6,093 / W steps; unrelated to the GT frame budget | Low |

### 3.3 Misleading names or inconsistent with docs

| ID | Item | Evidence | Reality |
|---|---|---|---|
| F-08 | Module docstring "cameras + lidar + radar" | `GT/:1`, `:246`, comment `:305` | Default has no radar (`GT/definitions.py:56-62`) |
| F-08 | "BEV layout ... with simplified depth configs" | `GT/:248` | No depth config is set |
| F-08 | "Lidar encoder params reused from GT sparse setup (stride-4)" | `GT/:249` | Strides (4, 32) (`GT/:408`) |
| F-08 | "QNN/quantization/ONNX conversion disabled; PyTorch-only training/eval" | `GT/:251` | ONNX inference in convert (`GT/:443`) and ONNX eval (`GT/:436-442`) are active |
| F-08 | `get_iterator_config_for_finetuning` / `_custom_split` docstrings "not used in the default configuration" | `GT/data_filters.py:113-115,162-165` | Used at `GT/:355-360` (TRAIN) and `GT/:657-666` |
| F-08 | Registry name `sparse_detection_temporal_ground_truth_loomy_dle` | `config_collection.py:360-363` -> `get_run_config_loomy_temporal_fc1_innoviz_gt_dle` (`GT/:566`) | FC1 + Innoviz + DeepLidarEncoder, not a DLE variant of the default sensor set |
| F-08 | DLE resets Innoviz `zero_out_intensity` | Innoviz sets True (`GT/:822`); DLE builds new params with False (`GT/:601-606`) | DLE uses intensity although its parent variant zeroes it |
| F-08 | Lightweight docstring "`_lightweightweight`" | `GT/:794` | Typo |
| - | `uw_fusion_head_loss_weight` comment "Compensate for using 4 layers instead of the original 6" | `TC/:456` | See F-36: normalization removes most of the intended effect |
| - | `sparse_detection_parameters` field `max_detections` docstring "Maximum number of detections to emit" | `PAR/:284,300` | It is also the inference top-k that bounds recall; the task-level `max_num_detections` with a different value exists |
| F-09 | `lidar_only` keeps the task-level default `loomy_loader_config` (stream `LABEL_DYO`) | Rebuilt `TaskConfigs` (`GT/:515-531`) without `GT/:320`-style sync | `loomy_data_config.task_stream_configs` (the runtime source, `MM/modules/data.py:59-60`) is still the GT stream; only `composed_config.yaml` shows a stale value (no runtime consumer found) |

### 3.4 Potentially dangerous

| ID | Item | Evidence | Risk | Severity |
|---|---|---|---|---|
| <a id="f-33"></a>F-33 | LOCAL BEV override vs head geometry | LOCAL rewrites task `bev_layout`, loader layouts and lidar/radar encoder layouts to x [-32, 96] / [0, 128], y [-64, 64] at 1 m (`GT/overrides/environment.py:100-135`); head `detection_range` and fusion `detection_range` were built from the GT layout (`TC/:376-383,446,452`); lidar/radar sampling normalizes with `detection_range` (`SD/head.py:520-523`; `SD/deformable_cross_attention.py:346-359`); metric bins were also built from the GT layout (`GT/:298`; `TC/:90-101`) | Locally, lidar features are sampled at wrong positions (x scale 288 m vs 128 m, y 96 m vs 128 m) and box targets/predictions are normalized over a different range than the lidar map. Any local debugging of lidar sampling, F-10 or attention will show artefacts that do not exist in remote runs (inference on magnitude) | High for local debugging |
| <a id="f-34"></a>F-34 | KUBERNETES dataset path | Regex `/loomy-catalogs/(.+)` (`GT/overrides/environment.py:47`) vs default path `.../loomy-catalogs-ada-migrated/ada_dyo_ground_truth/6` (`GT/definitions.py:126`) | No rewrite to `/mnt/ada/data/...`; the job reads from blob storage, or fails if blob access is not available on the cluster (inference) | Medium |
| <a id="f-36"></a>F-36 | Uncertainty-weight normalization | Subloss registry: 4 layers x 5 fusion entries x 1.5 = 30, plus 7 radar entries x 1.0 (`SD/task.py:842-911`; `SublossConfig.post_uw_weight=1.0` `uncertainty_weighted_task_loss.py:53`); normalization divides by the sum (`:291-304`) | Each fusion subloss gets 1.5/37 = 0.0405 instead of 1/27 = 0.037 with weight 1.0, so `uw_fusion_head_loss_weight` changes fusion weights by only ~9.5% (derivation); 4 `d*_loss_proj` and 7 radar entries never produce a loss in GT (image cost 0 `SD/definitions.py:651`; radar head off) and only dilute the denominator (inference: no loss emitted for them) | Medium |
| F-10 | Camera out-of-view contribution | `CameraEmbedder` applied after `grid_sample` with zero padding (`SD/deformable_cross_attention.py:687-701`; `SD/head.py:398`); fixed sum (`:606-610`) | Cameras that cannot see a query add a calibration-dependent constant vector (note 02; magnitude to test) | High (to verify) |
| F-22 | `predict_quality`, token halting, sparsity loss | Sublosses without `SublossConfig` (`SD/task.py:846-870`) | KeyError in UW aggregation when enabled (note 03) | Medium |
| F-31 | Finetune checkpoint precedence | `MM/train.py:231-251` | `--input_folder` checkpoints override an explicitly configured `train_checkpoint` | Medium |
| <a id="f-40"></a>F-40 | Decoder checkpointing always on | `PAR/:60`; `SD/transformer.py:223-227` | On H200 (where encoders disable checkpointing to save time, `GT/:257-259`) the decoder still recomputes; not a correctness issue | Low |
| <a id="f-42"></a>F-42 | Finetune `perform_online_eval=False` is not step-gated | `GT/:707-710` | Also sets `limit_val_batches=0` / `num_sanity_val_steps=0` for EVALUATE steps of the finetune config; effect depends on whether evaluate uses the val loop (inference) | Low |
| - | `skip_input_validation_for_modalities` = all inputs | `GT/:404` | Missing or corrupt sensor data is not caught by validation (inference) | Low |
| - | `strict_loading=False` in TRAIN | `RT/:1651` | A checkpoint with mismatched keys (for example lightweight vs default) loads partially without error (inference) | Medium for finetune variants |

---

## 4. Effective GT parameter summary (quick reference)

| Area | Effective value | Evidence |
|---|---|---|
| Sensors | TV x4 (stride 16, 64 ch), FC1 x1 (stride 8, 64 ch), REF_LIDAR PointPillars + UNet (strides 4, 32, 64 ch), no radar | `GT/:266-283,406-419`; `RT/:1645-1648`; `GT/definitions.py:56-62` |
| Geometry | x [-96, 192] m, y [-48, 48] m, z [-5, 5] m, lidar 0.125 m pillars | `MM/configs/geometry.py:124-131`; `TC/:376-383` |
| Queries | Q 896 learned + TR 256 memory (+ P DN in train) | `GT/:221-222`; `SD/denoising.py:343` |
| Decoder | 4 layers, C 512, 8 self-attn heads, FFN 2048 (BN), cross-attn 1 point, 7 maps, unweighted sum | `GT/:218-223`; `PAR/:45-64`; `TC/:338` |
| Tracking | birth >= 0.35, miss < 0.25, death on 5th miss, memory top-256 | `TC/:421-423`; `track_id_manager.py:76-96`; `SD/memory_manager.py:462-463` |
| DN | 10 groups, scale 1.0, trans 0, threshold 0.7, cls factor effectively 1.0 | `TC/:436-442,499`; `SD/task.py:621-637` |
| Loss | focal (0.4, 1.0) x 2.0, L1/SmoothL1 box, jumbo Hungarian, memory bias -1.25, UW normalized | `SD/definitions.py:627-653`; `GT/:227`; `TC/:500`; `RT/:1610-1611` |
| Outputs | ONNX top-256, torch saver top-300 | `TC/:454`; `GT/:225` |
| Training | 8 epochs x 600k frames, batch 6/GPU, AdamW lr 1e-3 wd 0.01, warmup ~0.76% of run, cosine to 0.001, bf16, clip 1.0, 5% manual / 95% auto | `GT/:329-378`; `RT/:1568,1579,1592-1608`; `GT/:353-360` |

---

## 5. Variant delta table

Values are differences from the default GT config after the variant builder runs. "=" means unchanged. W = world size.

| Field | default `..._loomy` | `_5v5r1l` | `_lidar_only` | `_camera_only` | `_lightweight` | `finetune_..._loomy` | `finetune_..._lightweight` | `_fc1_innoviz` | `_loomy_dle` |
|---|---|---|---|---|---|---|---|---|---|
| Builder | `GT/:235` | `GT/:472-491` | `GT/:494-535` | `GT/:538-563` | `GT/:747-777` + `:715-744` | `GT/:611-712` | `GT/:780-806` | `GT/:867-884` + `:812-864` | `GT/:566-608` (on fc1_innoviz) |
| Modalities | TV, FC1, REF_LIDAR, TS, REL_ODOM | + RADAR (`GT/definitions.py:46-53`) | REF_LIDAR, TS, REL_ODOM (`:72-76`) | TV, FC1, TS, REL_ODOM (`:78-83`) | = | = | = | FC1, REF_LIDAR, TS, REL_ODOM (`:65-70`) | = fc1_innoviz |
| BEV layout | GT (-96..192 x -48..48 @ 0.125) | = | = | = | = | = | = | Innoviz x [0, 296] (`MM/configs/geometry.py:133-140`) | Innoviz (task); lidar voxels 0.25 m (`GT/:589-596`) |
| `num_cams` -> cross-attn cameras | 5 | 5 | 0 (`GT/:513`) | 5 | 5 | 5 | 5 | 1 (`GT/:829`) | 1 |
| Camera strides | TV 16, FC1 8 | = | none | = | = | = | = | FC1 8 (`GT/:825`) | FC1 8 |
| Lidar encoder | UNet PP (4, 32) x 64 | = | = | none (`GT/:557-558`) | UNet (4,) (`GT/:725,730`) | = | UNet (4,) | UNet (4, 32), `zero_out_intensity=True` (`GT/:822`) | DeepLidarEncoder (2, 8), 0.25 m, hard_swish, `zero_out_intensity=False` (`GT/:598-606`) |
| Radar | none | RADAR_QUARTER_RES, 1 level, layout 0.5 m (`GT/:294,213,423-430`) | none | none | none | none | none | none | none |
| Sampled maps per query | 7 | 8 | 2 | 5 | 6 | 7 | 6 | 3 | 3 |
| Q / TR (Q+TR) | 896 / 256 (1152) | = | = | = | 512 / 128 (640) (`GT/:735-736`) | = | 512 / 128 | = | = |
| Jumbo Hungarian | on (needed) | = | = | = | on (not needed, F-37) | = | on (not needed) | = | = |
| Batch train (H100 / H200) | 6 / 10 | = | = | = | 8 / 8 (`GT/:739-742`) | 6 / 10 | 8 / 8 | 6 / 10 | 6 / 10 |
| Epochs x frames/epoch | 8 x 600k | = | = | = | 6 x 350k (`GT/:770-775`) | 3 x 100k (`GT/:637-675`) | 3 x ~133k (F-04b) | = | = |
| LR schedule | release (1e-3, warmup ~6,093 / W) | = | = | = | = (not rebuilt) | 1e-4, warmup 30% of 1 epoch (`GT/:676-690`) | finetune schedule computed at batch 6 | = | = |
| TRAIN iterators | 5% manual / 95% auto | = | = | = | = | manual only, all steps (`GT/:657-666`) | manual only | = | = |
| Online val in TRAIN | off | = | = | = | = | off for all steps (`GT/:707-710`) | off | = | = |
| Init checkpoint | single-camera encoder init | = | = | = | = | arg / `train_checkpoint` / `input_folder/checkpoints` (`GT/:693-705`) | same; must be lightweight-shaped (`GT/:794`) | = | = |
| Export name mapping | `LAYER_NAME_MAPPINGS` | `_5V5R1L` (`GT/:489`) | `_LIDAR_ONLY` (`GT/:533`) | `_CAMERA_ONLY` (`GT/:561`) | = | = | = | `_FC1_INNOVIZ` (`GT/:862`) | `_DLE` (`GT/:580`) |
| Variant-specific issues | - | F-06 radar crop; radar dead params now live; radar dropout transform active (inference) | F-09 stale loader mirror; modality dropout auto-off (single modality) | lidar embedder still built (`SD/head.py:177`); modality dropout auto-off | F-37 | F-31, F-42 | F-04b, F-31 | TV backbone config kept, its encodings pruned at finalize (`MM/configs/camera_backbone.py:239-246`) | F-08 intensity reset; misleading registry name |

Also registered but not tabulated: `sparse_detection_temporal_finetune_ground_truth_loomy_fc1_innoviz` = finetune + fc1_innoviz overrides (`GT/:887-909`; `config_collection.py:368-371`).

Notes on the table:
- lidar_only and fc1_innoviz rebuild `TaskConfigs` and re-run `_sparse_task_head_gt_overrides` (`GT/:515-532,841-861`), so cross-attn counts follow the new `num_cams`/strides.
- lightweight changes `output_strides` and `cross_attn_num_lidar_levels` together (`GT/:730-732`), keeping them consistent.
- DLE replaces the encoder after the head overrides ran in the fc1_innoviz builder; the lidar level count stays 2 (from (4, 32)) and matches (2, 8) by coincidence, and `num_output_features` stays 64 (`MM/components/lidar/definitions.py:63`). The 0.25 m voxel layout keeps the Innoviz extent, so lidar sampling remains consistent with `detection_range`.

---

## 6. Configuration dependency diagram

Edges read "parameter -> module or derived value it shapes". Dashed edges are couplings that are not enforced by code and break silently when only one side is changed.

```mermaid
flowchart LR
  subgraph CFG["Config parameters"]
    MOD["enabled_modalities<br/>GT:240"]
    NCAM["training_config.num_cams<br/>RT:1645"]
    CAMS["camera strides TV16 / FC1 8<br/>GT:266"]
    LSTR["lidar output_strides (4,32)<br/>GT:408"]
    LCH["lidar num_output_features 64<br/>GT:407"]
    BEV["bev_layout GT layout<br/>GT:238"]
    EMB["embed_dim 512 (x2)<br/>GT:218-219"]
    NQ["num_queries 896<br/>GT:222"]
    TR["memory_num_tokens 256<br/>GT:221"]
    NL["num_layers 4<br/>GT:223"]
    CW["cross_attn_compute_weights False<br/>TC:338"]
    DN["denoising G=10, 0.7<br/>TC:436"]
    TRK["tracker 0.35 / 0.25 / 4<br/>TC:421"]
    MDH["head max_detections 256<br/>TC:454"]
    MDT["task max_num_detections 300<br/>GT:225"]
    JUMBO["use_jumbo_hungarian<br/>GT:227"]
    MQB["memory_query_cost_bias -1.25<br/>TC:500"]
    DNF["dn_class_average_factor 0.22<br/>TC:499 (dropped)"]
    UWW["uw_fusion_head_loss_weight 1.5<br/>TC:456"]
    BS["batch_size_train 6<br/>GT:329"]
    EP["epochs 8 x 600k frames<br/>GT:374-378"]
    LR["lr_scheduler_config (release)<br/>RT:1592"]
    MDP["modality_dropout 0.1 / 11<br/>TC:443"]
  end

  subgraph MODS["Modules / derived values"]
    RAD["radar_data_id / lidar_data_id<br/>GT:294-295"]
    XA["MultiModalAndLevelDeformableAttention<br/>7 maps, ReduceConv1x1"]
    LENC["LidarBevEncoder (UNet)"]
    LEMB["lidar embedder 64->512"]
    CEMB["CameraEmbedder 64->512"]
    DR["detection_range<br/>TC:376"]
    MET["metric bins / ranges<br/>TC:90"]
    FH["FusionHead: queries, embedder, DN, PredictionHead"]
    DEC["TransformerDecoder x4"]
    MEM["MemoryManager top-TR"]
    TIM["TrackIdManager"]
    LOSS["FusionHeadLoss + Hungarian"]
    UW["UW aggregation<br/>sublosses x num_layers"]
    IBD["InferenceBoxDecoder / ONNX top-k"]
    SAV["NumpyBevBox3DSaver / publishers"]
    EPL["train_epoch_length"]
    WARM["warmup steps"]
    ENCS["camera encodings (finalize)"]
    HMD["ModalityDropout"]
  end

  MOD --> RAD
  RAD --> XA
  NCAM --> XA
  CAMS --> ENCS
  CAMS --> XA
  LSTR --> LENC
  LSTR --> XA
  LCH --> LEMB
  BEV --> LENC
  BEV --> DR
  BEV --> MET
  DR --> XA
  DR --> FH
  EMB --> FH
  EMB --> DEC
  EMB --> CEMB
  EMB --> LEMB
  NQ --> FH
  NQ --> LOSS
  TR --> MEM
  TR --> FH
  TR --> LOSS
  TR --> IBD
  NL --> DEC
  NL --> UW
  CW --> XA
  DN --> FH
  DN --> DEC
  TRK --> TIM
  MDH --> IBD
  MDT --> SAV
  JUMBO --> LOSS
  MQB --> LOSS
  DNF -. "not forwarded (F-02)" .-> LOSS
  UWW --> UW
  BS --> EPL
  EP --> EPL
  LR --> WARM
  MDP --> HMD
  HMD --> XA

  BEV -. "LOCAL override breaks (F-33)" .-> DR
  BS -. "not propagated (F-04)" .-> WARM
  LSTR -. "must equal lidar levels" .-> XA
  EMB -. "two copies must match" .-> DEC
  MDH -. "differs from 300 (F-01)" .-> MDT
  NQ -. "Q+TR > 1024 needs jumbo" .-> JUMBO
```

---

## 7. Corrections to discovery notes

| Note claim | Source | Correction | Evidence |
|---|---|---|---|
| "Activation checkpointing on encoders only" | note 03 section 5 | Decoder layers are also checkpointed in training (`use_checkpoint=True` default, never overridden), independent of the H200 switch | `PAR/:60`; `SD/transformer.py:98,223-227` |
| Tracking "death after 4 misses" | Phase 1 report section 4, note 02 | Deactivation when `num_misses > 4`, i.e. on the 5th consecutive frame with score < 0.25; scores in [0.25, 0.35) neither increment nor reset the counter | `XT/nn/heads/object_detection/track_id_manager.py:76-96` |
| F-01 lists two top-k values (256 vs 300) | note 01 section 5, note 02 | There is a third: publishers/extractors that omit `max_num_detections` use `DEFAULT_MAX_NUM_DETECTIONS = 224` | `SD/fusion_head.py:66`; `SD/task.py:797-801,982-1023` |
| F-04 "cosine never reaches min" | note 03 section 9 | True in principle (`T_0` = total steps but the cosine starts after the warmup milestone), but for the 8-epoch run the residual is ~1.4e-4 of the LR span (negligible); it matters for finetune, which ends near 2.4% of peak | `XC/config/learning_rate_scheduler.py:80-90,141-147`; `RT/:1604-1606`; `GT/:684-688` (derivation) |
| F-06 only notes the LOCAL radar layout | note 01 F-06 | LOCAL also changes the lidar encoder layout without updating head `detection_range` or metric bins; lidar BEV sampling is normalized by `detection_range`, so local runs sample lidar at wrong positions (new F-33) | `GT/overrides/environment.py:100-137`; `TC/:376-383`; `SD/deformable_cross_attention.py:346-359` |
| Override registry described without noting AZURE/KUBERNETES behaviour | note 01 section 1 | AZURE has no override; KUBERNETES GT path rewrite does not match the default GT dataset URL (new F-34) | `GT/overrides/registry.py:27-32`; `GT/overrides/environment.py:47-51`; `GT/definitions.py:126` |
| F-09 "low impact" for lidar_only `loomy_loader_config` | note 01 F-09 | No runtime consumer of the task-level field was found; the data module uses `loomy_data_config.task_stream_configs`, which is correct. Impact is limited to the saved config | `MM/modules/data.py:55-73`; `RT/:1058-1067` |
| `lidar_in_channels` "lidar embedder built even when lidar is off (inference)" | note 01 section 5 | Verified: built unconditionally, also the radar embedder | `SD/head.py:170,177` |
| `uw_fusion_head_loss_weight` 1.5 described as compensating for 4 layers | note 01 section 3 | With per-task normalization the absolute weight cancels except against the 7 radar entries; effective change is ~9.5% (new F-36). The `w = 1.5/37` in note 03 is correct | `SD/task.py:842-911`; `uncertainty_weighted_task_loss.py:280-306` |
| F-28 "`backprop_for_n_states` no effect" | note 03 | It cannot be changed in GT: automatic optimization requires `update_every_n_steps = backprop_for_n_states = 1` (raises otherwise); the GT values are mandated, not merely ineffective | `XT/training/temporal_training_module.py:78-92` |
| Release LOCAL override effects not mentioned | note 01 | Release LOCAL sets `train_epoch_length` from release frames and the un-reset `data_config` batch, and re-enables online validation (`limit_val_batches=100`) unless SHORT is active (new F-41) | `RT/overrides/environment.py:104-106` |
| "Cross-attention head count unused" stated without `avoid_softmax` | note 02 | `avoid_softmax` is equally unused in GT; both are only read when `compute_weights=True` | `SD/deformable_cross_attention.py:540-550` |
| Lightweight described only as smaller | note 01 section 2 | Keeps jumbo Hungarian although Q+TR = 640 < 1024 (new F-37) | `GT/:227,735-736`; `XE/matching/hungarian_matcher.py:223-229` |

Claims in this document that rely on discovery notes without re-reading here: F-10, F-11, F-16, F-18, F-21, F-22, F-25, F-26, F-29 magnitude, F-30 (66% negatives), the radar crop not affecting the stride-4 map (note 02), and the ONNX state feedback (note 04). They are cited by finding ID and should be verified in `11_findings.md`.
