# Discovery notes 05: Prior owner work under `project/tmp/`

Read-only survey, 2026-11-29. Only Read, Grep and Glob were used inside `project/tmp/`. No git was run, and in particular no git inside the nested repositories `tmp/scripts_collection` and `tmp/documentation`. Large binary and data files were skipped: images, parquet, npz, h5, ckpt, csv and HTML `_site` mirrors.

Paths are relative to `project/`. "(inference)" marks a statement that was not verified against code.

Abbreviations:
- `SC/` = `tmp/scripts_collection/`
- `BOOK/` = `SC/_docu/book/`
- Other aliases (`SD/`, `GT/`, `SDT/`, `INTRO/`) as in `docs/ground_truth/12_evaluation_and_visualization_infra.md`

## 1. Inventory

### 1.1 Size

Most Glob hits under `tmp/` are noise:
- `.venv` of the forensic tool (about 6.3k `.py`)
- `.git` folders
- `_site` HTML mirrors that copy source trees (about 11.7k yml/json/txt)

The authored material is roughly:
- about 46 book chapters
- about 80 Markdown files in the 1V5R feature study
- about 50 study and reference notes
- a handful of scripts per issue folder

### 1.2 `SC/`: docs hub and personal repository

| Path | Purpose | Key content |
|---|---|---|
| `SC/README.md` | Navigation hub ("not another book") | Question → entry-point table (:7-16). Trust rules: code and run artifacts beat summaries; launch scripts do not prove a run happened; studies are point-in-time (:33-38) |
| `SC/reference/system.md` | Map into the system book | Topic table (:9-17). Flags the older sparse-head guide as needing a terminology check (:20-22) |
| `SC/reference/{operations,experiments,studies,maintenance}.md` | Runbook map, experiment ledger map, study index, build/maintenance rules | The finetuning guide is historical. The ledger is a script index, not proof of runs. Book builders recreate `_site`. Line numbers drift (maintenance :15-16, :37-43) |
| `BOOK/01..39-*.md` | **System book** (GT sparse-detection workflow) | Data (04-07, 17, 19-22, 34), encoders (08, 25), temporal (09), task lifecycle (10), fusion head (11, 28-30), supervision (12, 31), evaluation (13, 33, 33a-f, 35, 36, 39), config (14, 15), jobs (16), memory/tracking/serving (32), eval-log forensics (37), performance hypotheses (38), DDP/BatchNorm (23, 24, 26, 27) |
| `SC/_docu/{PLAN.md,CHANGELOG.md,prompts/}` | Book authoring plan and prompts | Cited internally as "PLAN §7.x" |
| `SC/_experiment_study/` | Experiment book and ledger | `ATLAS.md`, `experiments.csv`, `gen_ledger.py`, campaign chapters |
| `SC/replay_evil_standalone.py` | Replays evil `preset` on persisted manifests without inference | Docstring and purpose :1-11. Strips the databricks and summary_logger views and the `torch_metric_evaluation` component (:28-46). Needs `rank0.predictions.dataset` and `offline_ground_truth_cloned.yml` in the folder (:49-63). Runs with `chdir` into the folder (:68-78) |
| `SC/large_veh_issue/` | LargeVehicle length/extent investigation | `test_filter.ipynb`, `latest/evaluate_filter_metrics.ipynb`, `generate_dimension_estimation_statistics.py`, `download/` (§3.1) |
| `SC/extend_issue/` | Batch versions of the extent analysis | `1_generate_statistics.ipynb`, scripts `2_`, `3_`, `4_` (4 adds distance buckets), trigger `.sh` files |
| `SC/evals/` | Relaunch evaluations for visual inspection | `1_trigger_custom_evals.sh` (7 train-run GUIDs, `--config_name sparse_detection_temporal_ground_truth_loomy`, :7-71); `2_baseline_v2_pretrain.sh` (config `..._loomy_visual_inspection`, :4,:11) |
| `SC/dump_analysis/rolf_dump/light_focal_head.txt` | File listing only | Occupancy evil outputs and archived branch patch names (lights aux loss, corner uncertainty, TQD temporal DN, QAT). **No analysis** |
| `SC/explorer/` | CVPR-2026 paper explorer and workshop pack | `cvpr_2026_detections.py`, csv/json, `preparation_files/00-08`. Strategic, not model facts |
| `SC/_tooling/model_forensic_pipline_v1/` | "Model Forensics" Streamlit GUI | Real source in `src/` (app, `study_cli`), README. The rest is `.venv` (§4) |
| `SC/_tooling/{azure,activities,training_metrics}/` | Azure ML metric/log/artifact download libraries | Have tests |
| `SC/_dev/_feature/offline_1v_5r_model/` (about 80 md) | Two books on a GT 1V5R variant | Radar audit; training forensics vs online models (§5) |
| `SC/_dev/_bugfix/fix_eval_issue/` | Empty EVIL GT metrics: root cause | §3.2 |
| `SC/_dev/study/eval_forensics_gifted_cheetah/` | Log excerpts behind BOOK ch37 | §3.3 |
| `SC/_dev/{ddp_training,study/distributed_training_dyo_gt}/` | DDP/BatchNorm root cause and decision record | Behind BOOK ch23-24 |
| `SC/_dev/_feature/foundation_model_camera_encoder*/` | ConvNeXt/DINOv3 camera-encoder study | `STATUS_AND_STUDIES.md` |
| `SC/documentation/tasks/sparse_head/0..15_*.md` | Older sparse-head guide (16 files) | Background. The hub itself says to check terminology |
| `SC/documentation/{finetuning,pytorch,backbone}/` | Historical finetuning guide; general PyTorch and camera references | |
| `SC/studies/head/{collection,sparse_detection_through_diagrams,denoising,uncetrainity_weighting}/` | Head prior-art notes, diagrams, DN and UW studies | The book flags `collection/` as wrong on IoU tracking and on DNQueryGenerator |
| `SC/studies/release_v4/candidate_evaluation/reports/` | Release-v4 candidate reports | Baseline vs Memory Bank vs Memory + Yaw Loss, incl. `large_vehicle_orientation_analysis.md` |
| `SC/studies/features/update_memory_bank_to_include_ego_rotation/` | PR analysis: orientation/yaw-rate memory, perpendicular large-object filters | `pr_understanding.md`, `define_next_steps.md` |
| `SC/studies/model_progress/` | DN analyzers; Aug→Oct CT metric deltas | |

### 1.3 `tmp/documentation/documentation/` (separate git repository)

| Path | Purpose |
|---|---|
| `autolabel_generation/autolabel_documentation/` (book, about 30 chapters) | How DYO GT **autolabels** are produced: dataloop DSP services, inference, Databricks GT tables and lineage, QA, exclusion lists. Upstream of the model's 95% auto labels. No model architecture |
| `autolabel_generation/interface_documentation*/` | Service interface docs |
| `development_activities/documentation/` | DYO 2D missing-detections run; manual-label statistics by distance |
| `databricks_understanding/` | Notes |

## 2. What already documents the GT model

The main sources are BOOK ch11 (fusion head), ch12/31 (supervision), ch15 (GT config family), ch29 (queries/reference points), ch32 (memory, tracking, serving), and ch13/33/35/39 (evaluation).

On semantics they are accurate. On **line numbers** they drift by about 2-25 lines against the current checkout, which the owner anticipated in `SC/reference/maintenance.md:15-16`.

### 2.1 Claims checked against current code

| Claim (doc) | Code | Verdict |
|---|---|---|
| embed 512, Q 896, 4 layers, `memory_num_frames=1` ("breaks onnx"), memory tokens 256, `max_num_detections=300` (BOOK ch11 :206-210, :199) | `GT/model.py:218-225` (read) | Agrees. **ch32 cites wrong lines** for these, e.g. :225-230 and :416-418 (per subagent survey) |
| Tracker thresholds 0.35/0.25/miss 4, `prioritise_tracks=False`, `reorder_topk=False` (ch32 :153, :181, :524, :274) | `SDT/task_config.py:415-423` (read) | Agrees |
| `manual_label_ratio = 0.05` in TRAIN/PRETRAIN (ch15 :86) | `GT/model.py:353-354` (read) | Agrees |
| Tracking evaluates only active tracks (ch32) | `SD/metrics/access_functions.py:110` (read) | Agrees |
| Tracking-tagged TRACE calls at `fusion_head.py:1065-1066, 1089-1090, 1284-1295` (`BOOK/32-memory-tracking-serving.md:492-497`) | Actual `SD/fusion_head.py:1082-1083, 1106-1107, 1306-1319` | **Line drift of about 17-22 lines.** Content agrees. ch32 lists only the tracking-tagged calls; it omits the self-attention traces and the untagged frame delimiter (`SD/transformer.py:181-199`, `SD/head.py:721`) |
| `bbox_loss_weights` at `fusion_head_loss.py:164` (ch12 :185) | Defined in `SD/definitions.py:628-645` (per subagent survey) | **Wrong file** |
| Eval matcher is nuScenes centre-L2, greedy by confidence, 0.5/1/2/4 m, errors at 2 m (ch32 §32.6, ch35 :138-163) | `SD/metrics/detection_matcher.py:241-294,417-499`; `detection_metric.py:380-404,775-779` (read) | Agrees. ch35 §6 (:191-205) is a correct sink table and overlaps our doc 12 §3-4 |
| GT evaluator config: ranges 192 m, ignore filters off, working point 0.3, tracking min 0.3, `dump_matching` True, objectness 5e-5 (ch35 :207-219) | `SDT/task_config.py:87-107,282` (read) | Agrees. Nuance: tracking **does** filter predictions in ignore regions (`filter_predictions_in_ignore_regions=True`, `SDT/task_config.py:106`), while ch35's row says ignore regions are "ignored entirely". That is true for detection only |
| `_selectors_to_air_classes` `str()` bug drops all boxes (`SC/replay_evil_standalone.py:3-6`) | `evil/src/evil/components/datasets/loaders/airBox3DLoader.py:203-219` has no `str()` (read) | **Fixed in the current checkout.** The replay script's purpose is historical |
| Old sparse-head guide: embed 256, `memory_num_frames=3`, `memory_num_tokens=300` (`SC/documentation/tasks/sparse_head/4_configuration_surfaces.md:24-44`) | These sit inside illustrative "minimal viable" recipes, not GT values | Not a conflict, but **must not be read as GT config** (GT: 512 / 1 / 256) |
| "Lidar-only" GT run `gifted_cheetah` config dump shows `camera_data_ids=[CAMERA_TV, CAMERA_FC1]` (`SC/_dev/study/eval_forensics_gifted_cheetah/README.md:12,33`) | The current lidar-only builder sets `camera_data_ids=()` (`GT/model.py:515-531`, read) | **Conflict.** The run was either not built by the current lidar-only builder (another branch or config) or mislabelled. Camera *filtering* ids would be the separate field `camera_filtering_data_ids` (`SD/task.py:210-212`), so they do not explain the dump (inference) |
| GT 1V5R configs `..._loomy_1v5r`, `_1v5r_gen7` (`SC/_dev/_feature/offline_1v_5r_model/...`) | Not registered. The registered GT keys are `_loomy`, `_lightweight`, `_5v5r1l`, `_dle`, `_fc1_innoviz`, `_lidar_only`, `_camera_only` and others (`MM/configs/config_collection.py:340-379`, read). Only a **non-GT** `sparse_detection_temporal_1v5r` exists (`config_collection.py:169-173`) | Confirms the 1V5R GT work lives on another branch (`feature/enable-dyo-gt-1v5r-config` per the owner) |
| 1V5R study: GT trains with "90% autolabels / 10% manual" | Code: 5% manual (`GT/model.py:354`) | **Conflict**, or a branch difference (unverified) |
| Orientation/yaw-rate memory PR (MemoryState with orientations and yaw rates; yawness loss 0.2) | Current `SD/memory_manager.py` has no orientation fields (per subagent grep) | Not merged in this checkout |

### 2.2 Stale or misleading material (do not cite as current)

- `SC/studies/head/collection/temporal_memory_and_tracking.md` describes IoU-based track association. Code is score-only (`xtorch/.../track_id_manager.py:60-101`). The book flags this at ch32 :170-183.
- `SC/studies/head/collection/query_denoising_strategy.md` describes a `DNQueryGenerator` that does not exist (book ch11 :177-180).
- The ch15 dataset section misses newer dataset configs (`MM/.../definitions.py:158,178` per subagent survey).
- `SC/documentation/finetuning/` is labelled historical by the hub itself.
- `MM/scripts/loomy_browser/README.md:103-120` is the component tree in the reference code, not in tmp. It is also stale; see doc 12 §7.

## 3. Known issues the owner investigated

### 3.1 LargeVehicle "excessive extent" (`SC/large_veh_issue/`, `SC/extend_issue/`)

**Problem.** "Large vehicles are predicted too long and protrude into ego-lane space" (`SC/studies/features/update_memory_bank_to_include_ego_rotation/yaw_orientation/pr_understanding.md:142`). The note states this is evaluation-only and changes no training (:144).

**Method:**
- Take `tracking_matching_results.parquet` (MATCH/SWITCH rows only, so FPs are invisible).
- Select LargeVehicle.
- Split by subset (`alliance_manual_labels` vs `alliance`) and by GT length above or below 10 m.
- Plot GT vs predicted `dimensions_x` as histograms and heatmaps.
- Apply the named filters `automatic_/manual_perpendicular_large_objects` (`large_veh_issue/test_filter.ipynb`; `generate_dimension_estimation_statistics.py:197-256`).

**Evidence runs (Azure ids):**
- `e568d281-ea35-4465-aa3a-ef305bcc4826` (`test_filter.ipynb`, `extend_issue/1_generate_statistics.ipynb`)
- `09b8566c-...`, `20bb5a32-...` (`latest/evaluate_filter_metrics.ipynb:11-12`)

**Numbers** (from the notebook outputs, as reported by the survey; `extend_issue/1_generate_statistics.ipynb:437-448`):

| Selection | Frames / tracks / sequences | Avg GT vs pred length | Error |
|---|---|---|---|
| Short LV (<10 m), manual subset | not given | not given | mean(gt − pred) = −0.18 m (slightly too long) |
| Perpendicular-by-query filter | 293 / 90 / 69 | 14.27 m vs 14.23 m | mean error 0.18 m, p5/p95 −1.58/+2.12 m |
| Manually selected by track id | 301 / 20 / 14 | 12.79 m vs 13.92 m (**+1.13 m too long**) | median 0.42 m, p95 2.06 m |

**Status:**
- **No written conclusion or root cause** exists.
- The filter registry `xtorch_extensions.metrics.tracking.filter.registry` existed only on branch `feature/release_v4_vanila_sampling_5_w_orientation_yawrate_memory` (`pr_understanding.md:132-138`). The notebook failed with `ModuleNotFoundError` (`latest/evaluate_filter_metrics.ipynb:176-182`).
- The "towards ego" filter actually accepts ±90° headings (`pr_understanding.md:227-240`, per survey).

**Which model.** The extend-issue trigger scripts read from `tmp/release_v3_x/extend_issues/...` (`extend_issue/trigger_distance_stats_plot.sh:9`, `trigger_extend_plots_no_distance.sh:9`). The investigation may therefore concern a **release** model rather than the GT model (inference). The notebooks only say `sparse_detection`.

**Related release-v4 orientation study** (`SC/studies/release_v4/candidate_evaluation/reports/large_vehicle_orientation_analysis.md`, dated Aug 2 2026). This is a release candidate comparison, not explicitly the GT model. Memory + Yaw Loss vs Baseline for LargeVehicle:

| Metric | Baseline | Memory + Yaw Loss | Change | Line |
|---|---|---|---|---|
| ID switches | 1037 | 469 | −54.8% | :88 |
| MOTA | 0.4047 | 0.4176 | +3.2% | :86 |
| AP | 0.4911 | 0.4833 | −1.6% | :103 |

Verdict: approved for v4 (:174-184).

Implications for our model analysis:
1. Length over-estimation of LargeVehicle is a known, unexplained symptom. Our F-13 (no iterative refinement; refs fixed) and the single-point sampling per map are plausible mechanisms for extent errors on long objects (inference). This is a good first debugger use case.
2. The owner's tooling saw only matched pairs. A workbench that also exposes FPs and query slots adds new information.

### 3.2 Empty EVIL GT metrics (`SC/_dev/_bugfix/fix_eval_issue/analysis/root-cause-and-fix.md`)

- **Cause.** A stale cloned evil prototype evaluated manual samples under subset `alliance`, while the torch CSV keyed them as `alliance_manual_labels`. The result was `num_samples: 0` and NaNs (:5).
- **Selector pitfall.** The regex `dyo_ground_truth` also matches `dyo_ground_truth_manual` (:13). This matters for the online config, whose only subset is `alliance` (doc 12 §2.3).
- **Fix.** Force `alliance_manual_labels` through a config-update function, with a regression test (:18-20). A full evaluation was not re-run (:26).

### 3.3 Eval forensics `gifted_cheetah_0qv2p7kfnp` (BOOK ch37, ch38; `SC/_dev/study/eval_forensics_gifted_cheetah/README.md`)

The run is `evaluate_torch`, labelled lidar-only GT, subset `alliance_manual_labels`, at `epoch=0-step=10000`.

Results (ch37 :83-109):

| Metric | Value |
|---|---|
| mAP | 0.3167 |
| mAVE | 2.49 |
| PassengerCar AP | 0.636 |
| LargeVehicle AP | 0.257 (ATE 0.741, AVE 4.14) |
| RidableVehicle AP | 0.254 |
| Pedestrian AP | 0.436 (AOE 0.952) |
| Animal AP | 0.000 (no GT; a sentinel) |
| 4-class mean | 0.396 |
| Predictions vs GT boxes | 6.35M vs 1.05M (:76) |

- See §2.1 for the camera-ids conflict in its config dump.
- Ch38 turns these numbers into hypotheses H-D1..H-E2. Only the evaluation-bookkeeping hypotheses H-E1/H-E2 are supported; all model hypotheses remain open (ch38 :47-144).

### 3.4 GT vs online on a shared ruler (`SC/_dev/_feature/offline_1v_5r_model/`)

- The apparent GT 0.40 vs online 0.55 gap is a **ruler artifact**: `box3d_ground_truth.yml` is detection-only.
- On the shared `torch_metric_evaluation.json` ruler, GT beats online on AP, MOTA, ATE and AVE.
- GT training plateaus around epoch 2.
- Gen7 voxelizer caps overflow `num_voxels` in 77% of samples.
- Source: `deep-loss-forensics-gt-vs-online-2026-11-20.md`, `book/09-parameter-table.md`, as summarised by the survey (not re-read line by line).

### 3.5 Owner-listed open questions relevant to us

| Question | Status | Source |
|---|---|---|
| Top-256 (deployed) vs top-300 (offline decode) funnel: does it inflate offline KPIs? | Not measured | ch32 :232-234, :579-580; our F-01 |
| Where does multi-frame ONNX export fail? | Open | ch15 :378-381 |
| Online validation crash workaround | Validation disabled in TRAIN/PRETRAIN | ch15 :135-137 |

## 4. Tools worth reusing

| Tool | What it does | Inputs → outputs | Dependencies / caveats | Reuse |
|---|---|---|---|---|
| `SC/replay_evil_standalone.py <iter_eval_folder> [--config]` | Replays evil offline evaluation on persisted manifests | `rank*.dataset` + NPZ + cloned YAML → evil JSON | `evil` importable. Predictions must be kept (`delete_predictions_afterwards=False`, see ch37 :63-66). `chdir` into the folder | Template for the workbench's "evil on captured predictions" step. Run it on workspace copies, never inside `project/` |
| Model Forensics GUI (`SC/_tooling/model_forensic_pipline_v1/src`) | Streamlit app on 127.0.0.1, read-only Azure ML job search, artifact download with provenance manifest, metric charts, run comparison, eval-parquet summaries. `study_cli {catalog, inventory, ruler-check, shared-ruler}` | AML run ids → `outputs/_azure_artefacts` | `uv` install; `az login`; workspace defaults `viper_vehicles` / `vdeep-ct-weu-prod`. An optional LLM step sends evidence to an external endpoint after approval, so keep it off | Fetching checkpoints, eval parquets and logs for real GT runs (answers Phase 1 Q2). The `shared-ruler` comparison avoids the ruler artifact of §3.4 |
| `SC/large_veh_issue/generate_dimension_estimation_statistics.py` | GT vs predicted extent statistics from tracking parquets | `--input-folder`, `--subsets`, `--length-threshold 10`, `--plots`, `--metric-filters` → PNG + `summary.json` | pandas/matplotlib. Filters need the missing registry and are skipped if it is absent (:321-325) | Port the statistics into a workbench "extent error" panel, computed over all matched **and** unmatched boxes |
| `SC/extend_issue/4_generate_extend_plots_with_distance_set.py` | Same with GT-distance buckets 0-40/40-80 m | | Default subset `unknown_identifier`. Trigger scripts hardcode `tmp/release_v3_x/...` | Same |
| `SC/_dev/_feature/offline_1v_5r_model/scripts/{radar_audit.py, study/deep_loss_analysis.py}` | Radar cascade audit; per-loss tables | Run logs → tables | Branch-specific | Loss-tracking ideas |
| `SC/_tooling/azure/*` | Tested AML metric/log/artifact downloaders | | Azure credentials | Data access for real runs |
| `SC/evals/1_trigger_custom_evals.sh` | GT train-run GUIDs (e.g. baseline_v2 pretrain `a6f37fa8-c1c8-4d67-a94c-f8ba47acbfee`) | | Submits AML jobs: do not run without the owner | **Checkpoint candidates** for the debugger |

## 5. What changes our understanding

1. **Variants.**
   - Base GT has no radar, which matches our Phase 1 finding.
   - The owner's newer work targets a **GT 1V5R** variant (radar, uncertainty weighting, a "muted" radar aux head; per survey of `SC/_dev/_feature/offline_1v_5r_model/`, not re-read line by line) on an unmerged branch.
   - The production or next GT model may therefore differ from the checkout we document. Phase 1 Q5 remains open; ask the owner.
2. **The evaluation ruler matters.**
   - The GT combined metric `box3d_ground_truth.yml` is detection-only. GT vs online comparisons need the shared torch ruler (§3.4).
   - The offline evil config scores `alliance_manual_labels` only (doc 12 §2.2), about 5% of the data.
3. **Known symptom.** LargeVehicle length over-estimation, with ATE 0.74 and AVE 4.1 in one run. This is the most concrete model problem on record and has no root cause yet.
4. **Detection funnel.** The deployed model emits the top 256 while offline evaluation decodes the top 300 (owner ch32; our F-01). This is consistent with `GT/model.py:225`.
5. **Run evidence.**
   - The `gifted_cheetah` "lidar-only" label conflicts with current code (§2.1).
   - 6.35M predictions vs 1.05M GT at objectness 5e-5 indicates that offline metrics integrate over a very low-score tail.
6. **Camera resolution.** Still unknown. The book has only an illustrative 1920×1080 (ch29 :273, per survey).

## 6. Recommendations so the new docs do not duplicate

| Topic | Existing owner material | Our docs should |
|---|---|---|
| Metric formulas, sinks, evaluator config | BOOK ch33a-f, ch35, ch39 | Link to them. Doc 12 keeps only persistence, loss of per-detection data and reuse (done) |
| Memory/tracking state machine, failure catalogue | BOOK ch32 | Link to it. Our 04 query lifecycle should cite ch32 §32.2/§32.7 and add only verified line numbers and F-32 (implicit death) |
| Config family, run commands | BOOK ch14-16 | Doc 02 should link and add only the verified layering and overrides |
| Dataset generation, Loomy, autolabels | BOOK ch04-07, 17, 19-22, 34; `tmp/documentation/.../autolabel_documentation` | Out of scope; link only |
| DDP/BatchNorm, camera foundation encoders | BOOK ch23-27; `_dev/_feature/foundation_model_camera_encoder*` | Out of scope; link only |
| Introspection tracer | BOOK ch32 :491-497 (tracking calls only, stale lines) | Doc 12 §9 is the authoritative capture reference (shapes, tags, gaps) |
| Large-vehicle extent | `SC/large_veh_issue`, release-v4 reports | Research roadmap: register it as a hypothesis-driven debugger use case; do not re-derive the numbers |

Process recommendations:
- Use the owner's book for *meaning* and current code for *locations*.
- Never copy owner line numbers without re-grepping.
- Ask the owner three things:
  1. Which variant is production: base GT, `_5v5r1l`, 1V5R, or orientation memory?
  2. Which run ids and checkpoints should the debugger target? `SC/evals/1_trigger_custom_evals.sh` lists candidates.
  3. Was the large-vehicle extent issue on the GT model or a release model?
