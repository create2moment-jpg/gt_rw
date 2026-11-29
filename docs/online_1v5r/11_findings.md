# 11 Findings (pointer page): online 1v5r

**The single findings register is `../ground_truth/11_findings.md`.** This page is not edited there. It lists:
1. the registered F-ids that matter for 1v5r, with one line each on how they apply;
2. the design-study candidates `CF-R-n` (`../design_study/1v5r/README.md` §6) and `CF-n` (`../design_study/queries_temporal/README.md`) that concern 1v5r, with their re-check status;
3. the **new candidates `1V-C<k>`** from this documentation pass, waiting for central merge (next free F-id per the register's rule).

Aliases as in `01_architecture_overview.md`. Status vocabulary as in the register: **Confirmed** (hand-verified at the cited lines), **Reported** (not re-verified here), **Hypothesis** (the mechanism is confirmed, the effect needs an experiment).

## 1. Registered F-ids relevant to 1v5r

| F-id | Applies to 1v5r? | One line |
|---|---|---|
| F-01 | Yes, different numbers | Head decodes top-256 (`TC/:454`), task savers top-100 (`TC/:285`), some publishers 224: torch vs ONNX/QNN not comparable (also CF-R-8) |
| F-02 | Yes (shared loss) | `dn_class_average_factor=0.22` not forwarded; the TC default is used unchanged by V5 |
| F-04 | Yes, small | Warmup frozen from the release epoch: 6,093 / W steps = 14.4% instead of 15% of one S1 epoch (derivation, `02` §1.2) |
| F-05 | Family | `data_config.alliance_dataset_names` (`SDT/model.py:191`) is likely unused by the Loomy path (inference) |
| F-07 | Yes | `training_config.background_id` from the 4-class set (`SDT/model.py:207`); redundant settings (see 1V-C12) |
| F-10 | **Yes, more severe** | Out-of-view camera samples add `ReLU6(calib_embed)`. With one FC1 camera this hits about 69% of the azimuth (derivation; DC-R-05) |
| F-12 | Yes | One point per map, unweighted sum over 2 maps (`TC/:338`) |
| F-13 | Yes | No iterative reference refinement (shared head) |
| F-14 | Yes | Learned reference points unconstrained (shared head) |
| F-15 | Partly | Radar params are live in 1v5r; `_lidar_embedder` (64→256) and `_alphas` are still dead (`SD/head.py:177`) |
| F-16 | Latent | Only if `cross_attn_compute_weights=True` and P > 1 |
| F-17 | Partly | Generic perf items (per-subloss `.item()`, matcher sync); the lidar items do not apply |
| F-18 | Yes | FFN BatchNorm over DN + padded tokens (shared decoder) |
| F-20 | Yes | `memory_num_frames=1` forced by ONNX (`TC/:418`) |
| F-21 | Yes | Focal α/γ differ between matching and loss |
| F-22 | Latent | Quality/token-halting losses would KeyError in UW |
| F-23, F-24 | Yes (shared loss) | DN loss ignores masks/weights; zero-padded ignore boxes |
| F-25, F-26 | Yes | Ghost filter `sign_bridge_ghosts_in_training.json` (`TC/:321`) and its eval-time side effects |
| F-27 | Yes | Weight decay on log-sigmas, norms, biases (`RT/model.py:1594`) |
| F-28 | Yes | `backprop_for_n_states` has no effect (memory detached) |
| F-29 | Yes | Memory cost bias on all 192 memory slots |
| F-30 | Yes | About 66% DN negatives |
| F-32 | **Yes, more likely** | Eviction from the top-192 memory; decode k = 256 > TR (CF-2) |
| F-33 | **No** | The release LOCAL override does not change SD layouts (`RT/overrides/environment.py:119-127`) |
| F-34 | Family → 1V-C3 | The 1v5r SD configs are also not rewritten on Kubernetes, by a different mechanism |
| F-36 | Yes, different composition | Post-UW normalisation; radar-head and focal sublosses are active in 1v5r (not re-derived) |
| F-38 | Yes | `optimizer_epsilon` ignored on AdamW |
| F-39 | Yes | `visualization_score_threshold` unused (`V5/model.py:394` sets the image writer to None) |
| F-40, F-50 | Yes | Decoder checkpointing always on; possible double BN update |
| F-41 | Family → 1V-C10 | The local epoch length comes from the release frame count |
| F-45, F-46, F-47, F-48, F-49 | Yes (shared head/loss) | Track-id aliasing; no type embedding for memory queries; 3x2 pose block; frozen `ReduceConv1x1`; motion loss on negative DN queries |
| F-54, F-55 | Yes | Different matching distances across tools; no persisted per-detection TP/FP |
| F-56 | **Yes, core 1v5r** | `radar_dropout.all()` never true for B ≥ 2: the radar head and queries run on zeroed radar (`SD/head.py:446`) |
| F-57 | Yes | No modality dropout at B = 1 (local runs use loomy batch 1, `RT/overrides/environment.py:64`) |
| F-59 | **Yes** | Radar loader keeps the first 100k points |
| F-60 | **Yes** | Most radar fields are never loaded (SNR, quality flags, raw radial velocity, ambiguity) |
| F-03, F-06, F-08, F-11, F-31, F-37, F-42, F-43, F-58 | No | GT-specific (jumbo / camera head, GT radar layout, GT docstrings, TV cameras, finetune, lightweight, GT constants, lidar `delta_t`) |

## 2. Design-study candidates concerning 1v5r (not yet F-ids)

| ID | Title (short) | Re-check in this pass |
|---|---|---|
| CF-R-1 | `RADARS_IN_FC1_MRR_CRR` lacks `MRR_FRONT` | Confirmed (`RFT/:54-62`) |
| CF-R-2 | `radar_fov_transformation_parameter` is dead | Confirmed (repo grep: only `RT5/model.py:986-992`, `PAR/:231`) |
| CF-R-3 | QNN predictions are not FOV-filtered (no `dropout_info`) | Not re-read (Reported) |
| CF-R-4 | Radar-head loss ignores radar dropout and `valid_frame` | Not re-read (Reported); related to F-56 |
| CF-R-5 | Aux-grid comment assumes a quarter-res input; 1v5r feeds HALF | Confirmed (`TC/:289-295`; `V5/model.py:238`) |
| CF-R-6 | `fence_scenes` loss group has empty hashes | Confirmed (`V5/model.py:221-228`) |
| CF-R-7 | Misleading trifocal comment, duplicate TV filter, dropped kwargs, unused `probabilities` | Confirmed; extended by 1V-C12 |
| CF-R-8 | Task top-100 vs head top-256 | Confirmed (`TC/:285,454`) |
| CF-R-9 | FOV ±60° (GT mask) vs ±55.8° (metric) | Confirmed (`RFT/:129-131`; `V5/model.py:400-403`) |
| CF-R-10 | FC1 quant set lacks the `_cam_embedder` regex; radar projector not covered | Confirmed that the regex is absent (`QD/:155-158` vs `:162-170`); QNN effect unverified |
| CF-1, CF-2, CF-6 (`queries_temporal`) | Radar-dropout guard; decode 256 vs memory 192; steady dropout vs sequences | Not re-read; listed for completeness |

## 3. New candidates (`1V-C<k>`)

**Numbering scope.** The IDs below are defined here and used in `01`, `02`, `09` and `10`. Docs `03`-`08` were written in parallel and number their own "Candidate findings" `1V-C1...` **per file**, so the same number means different things in different files. Until a consolidation pass merges them into this table, qualify an ID with its file when citing: `11:1V-C1` vs `03:1V-C1`.

| ID | Cat | Title | Evidence | Status | Impact (hypothesis) |
|---|---|---|---|---|---|
| **F-145** (1V-C1) | BUG (eval) | **RT5 EVALUATE_QNN applies the radar sensor filter after QNN input conversion**, so the QNN model sees all recorded radars while GT is masked to the configured set | `RT5/model.py:885-895` (common transforms cleared, converter re-added), `:907,913-915` and eval variants `:981-985` (radar transform appended **after** the converter, `:950-961`); converter voxelises raw radar (`MM/common/data/vision_multiview_transforms.py:354-383`; `MM/common/data/qnn_input_converter.py:157-172,442-447`); transforms run in list order (`XC/datasets/loomy/data_module.py:339-347`); Gen7 data has up to 9 radars (`loomy_usecases/src/loomy_usecases/ada/processors/radar_gen7_processor.py:24-40`). S1 is not affected (5R filter before the converter, `RT/model.py:1051,1290-1303`) | Hypothesis (mechanism confirmed by reading) | RT5 QNN KPIs include radars the model never trained with (rear MRRs, side SRRs); the five `_eval_fc1_*` QNN evaluations do not measure the subset at all. Torch and QNN KPIs diverge |
| **F-146** (1V-C2) | CFG (eval) | **Stale QNN embedded-eval job list in S1.** SDT pops the last release group with the comment "occupancy", but the last group is Lane3d. The occupancy, GMD and SD-camera-only jobs remain. Each targets a task S1 does not have and sets `task_configs.sparse_detection=null` | `SDT/model.py:218`; `RT/model.py:1711-1724` / `:762-775`; job args `MM/configs/evaluate.py:331-342` | Confirmed (config); runtime effect inference | 3 of 4 DT-flow QNN eval jobs evaluate nothing or fail; wasted compute or misleading job status |
| **F-147** (1V-C3) | CFG | **KUBERNETES does not rewrite the S1 dataset path**: the rewrite runs only `if config.model is Model.RELEASE` | `RT/overrides/environment.py:152-158`; `SDT/model.py:238,298`; registry `SDT/overrides/registry.py:24-31` | Confirmed (config) | S1 on Kubernetes reads from blob storage or fails (F-34 family) |
| **F-148** (1V-C4) | CFG / TEST | **Mono S1 rests on a deprecated, non-integration-tested release builder** and differs from trifocal in more than the camera | `RT/model.py:1342-1351`; only the trifocal integration test (`xtorch_usecases/tests/.../sparse_detection_temporal/test_integration_1v5r.py:39-55`); differences: loader streams (`RT/model.py:950-956,1549` vs `V5/model.py:296-305`), convert `skip_inference` (`RT/model.py:1776` vs `:834`), no target shapes/crops | Confirmed (config); runtime impact unknown | The mono path can break silently; mono vs trifocal comparisons are confounded |
| **F-140** (1V-C5) | CFG | **Radar proposal count lives in two fields** (`num_radar_queries`, `radar_head_params.num_proposals`) | `PAR/:211,268`; `SD/head.py:283-290`; `SD/bev_auxiliary_head.py:68` | Confirmed | Raising only `num_radar_queries` adds zero-padded queries at the origin; experiments mis-sized |
| **F-149** (1V-C6) | CFG (misleading) | **Trifocal S1 inherits encoder-level modality dropout** (camera 0.1, radar 0.1) that is inert because BEV fusion is off | `RT/model.py:725-727`; `MM/modules/training.py:162`; `MME/:192-196,843-885`; `SDT/model.py:201` | Confirmed | `composed_config.yaml` suggests camera dropout that does not happen |
| **F-150** (1V-C7) | DOC / QNN naming | **Mono ONNX mapping names the FC1 feature output `vision_image_space_feats_4`** although FC1 is input slot 0 (trifocal uses `_2`) | `V5/model.py:83-91`; `LNM/:149-154,162-164` | Confirmed (naming); downstream effect inference | Deployment consumers keyed by slot index may mis-route; confusing |
| **F-151** (1V-C8) | CFG (deploy) | **S1 publishes to the same Bazel targets as the 5-camera SD model** (`dyo_sparse_query_*`) | `SDT/model.py:266-270,331-335` (not overridden in V5) | Confirmed (config); risk inference | Artifact collision or confusion between 1v5r and 5v SD deployments |
| **F-152** (1V-C9) | CFG (QNN eval) | **S1 EVALUATE_QNN reuses the release-layer QNN input-converter config.** SDT's own call returns early, so the converter keeps RT-time `task_configs`, `camera_backbone_configs` (incl. TV) and `bev_config_near_range` | `RT/model.py:1688-1696` / `:738-746`; `RT/model.py:1285-1289`; `SDT/model.py:273-276,338-341`; `MM/common/data/qnn_input_converter.py:157-172` | Hypothesis | Probably small (temporal conversion off in workers), but fragile: future converter logic keyed on task configs would see the release task set |
| **F-41** (1V-C10) | CFG (local) | **The local epoch length comes from the release frame count and the RT `data_config` batch**: `int(650,000 / 16)` = 40,625 steps at loomy batch 1 | `RT/overrides/environment.py:106`; `RT/model.py:1528` | Confirmed | Local long runs unrelated to the S1 budget (F-41 family); low |
| **F-74** (1V-C11) | DOC | **The aux-grid comment says "~128x48"**; the 1 m extended layout with factor 2 gives 144 x 48 | `TC/:289-295,400-403`; `MM/configs/geometry.py:49-56` | Confirmed (derivation) | Doc only; extends CF-R-5 |
| **F-72** (1V-C12) | CFG / DOC | **Dead or duplicate code in V5**: `IMAGE_INPUTS_FC1_RELEASE` defined twice; OCCUPANCY/RELEASE input lists unreachable for S1; commented `config.model`; double TV filter with a `(CAMERA_TV, CAMERA_TV)` tuple | `V5/model.py:106-116,142-152,154-172,205-219,318-321,351-361,370,406-413` | Confirmed | Maintainability; extends CF-R-7 |

Merge note for the register owner: propose 1V-C1 as the highest priority. A torch-vs-QNN comparison of one RT5 eval variant on Gen7 data would confirm it (expected: identical QNN radar inputs across variants).
