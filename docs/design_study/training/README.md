# Design study: targets, matching, losses, denoising, loss weighting, decoding (DC-T)

Part of `../README.md` (template and rules). This file covers the **training-side** design of the sparse detection + tracking head (`SD/`): how targets are built, how predictions are assigned to them, which losses are applied, how the losses are weighted, how the optimiser is driven, and how outputs are decoded for evaluation and export.

Descriptive detail lives in `../../ground_truth/06_training_and_losses.md` and `../../ground_truth/07_inference_and_tracking.md`; bugs live in `../../ground_truth/11_findings.md` (F-xx). This document adds the **design reasoning**: options, likely motivation, per-consumer verdict, and experiments. Every code claim was re-read for this document; "(inference)" marks reasoning that was not executed, "(derivation)" marks arithmetic on verified values.

## Path aliases

| Alias | Path (relative to the reference root) |
|---|---|
| `MM/` | `xtorch_usecases/src/xtorch_usecases/multimodal/` |
| `SD/` | `MM/tasks/sparse_detection/` |
| `TC/` | `MM/configs/model/sparse_detection_temporal/task_config.py` |
| `SDT/` | `MM/configs/model/sparse_detection_temporal/model.py` |
| `GT/` | `MM/configs/model/sparse_detection_temporal_ground_truth/` |
| `RT/` | `MM/configs/model/release_temporal/model.py` |
| `R1/` | `MM/configs/model/release_temporal_1v5r/model.py` (deployed multi-task 1v5r: SD + occupancy) |
| `S1/` | `MM/configs/model/sparse_detection_temporal_1v5r/model.py` (SD-only 1v5r variant) |
| `HM/` | `xtorch_extensions/src/xtorch_extensions/matching/hungarian_matcher.py` |
| `UW/` | `xtorch/src/xtorch/losses/multi_task/uncertainty_weighted_task_loss.py` |
| `TR/` | `MM/modules/training.py` |
| `LRS/` | `xtorch_common/src/xtorch_common/config/learning_rate_scheduler.py` |
| `DLU/` | `MM/common/data/dyo_label_utils.py` |
| `B3L/` | `MM/tasks/box3d/loss.py` |

## The two consumers, as configured for training

"1v5r" below means the head settings shared by `R1/` and `S1/` (both apply the same block: `R1/:351-375`, `S1/:366-403`). Where the two 1v5r builders differ, both values are given as `R1 / S1`.

| Quantity | GT (offline, lidar + 5 cameras) | 1v5r (online, FC1 trifocal + 5 radars) | Evidence |
|---|---|---|---|
| Learned queries `Q` | 896 | 256 (TC default) | `GT/model.py:222`; `TC/:329` |
| Radar proposal queries `R` | 0 (no radar, no radar head) | 32 (`use_radar_queries=True`) | `GT/definitions.py:56-62`; `R1/:353`; `SD/sparse_detection_parameters.py` (`num_radar_queries=32`) |
| Memory tokens `M` | 256 | 192 | `GT/model.py:221`; `R1/:359`, `S1/:387` |
| Main token pool `R+Q+M` | 1152 | 480 | (derivation) |
| Decoder layers `L` | 4 | 4 | `GT/model.py:223`; `TC/:425` |
| `embed_dim` | 512 | 256 | `GT/model.py:218-219`; `TC/:333` |
| Classes `K` | parent classes of `boxes_generic_extended_vru_veh_only_5class` (`predict_subclasses=False`) | 11 = 4 parents + 7 subclasses, multi-label (`predict_subclasses=True`) | `GT/model.py:300`; `TC/:73,372`; `DLU/:23-63,182-191` |
| DN | G=10, centre noise 1.0 x half-extent, threshold 0.7 | same | `TC/:436-442` |
| Aux camera focal heads | off | on, 1 head (FC1) | `GT/model.py:299`; `TC/:177,385-394`; `TC/:474-476` (`restrict_to_single_camera`) |
| Aux radar BEV head | off | on (2 m grid, NMS radius 8 m) | `GT/model.py:301`; `TC/:179,295,396-405` |
| Modality dropout | p=0.1, any of {camera, lidar}, held 11 steps | p=0.1, radar only, held 11 steps, GT restricted to camera FOV on drop | `TC/:443-444`; `R1/:355-357`; `S1/:380-384` |
| Jumbo Hungarian | on | off (default) | `GT/model.py:227-228`; `SD/definitions.py` (`use_jumbo_hungarian=False`) |
| Head decode `max_detections` | 256 | 256 | `TC/:454` |
| Task `max_num_detections` (savers, publishers) | 300 | 100 | `GT/model.py:225`; `TC/:285` |
| Task loss weight (UW `w_task`) | 1.0 | 42.0 / 1.0 (occupancy 12.2 in R1) | `TC/:269`; `R1/:349,382` |
| Batch per GPU | 6 (H200: 10) | 16 (H200: 24) | `GT/model.py:329-331`; `R1/:434` |
| Epochs | 8 x 600k frames | 8 / 5 | `GT/definitions.py:25-26`; `R1/:466`; `SDT/:198` |
| Training data | 5% manual / 95% auto recordings | `dynamic_objects_bev_multimodal_0_25Hz:18` (manual sets only for evaluation) / `dynamic_objects_bev_multimodal_2Hz:5` | `GT/model.py:352-366`; `R1/:417-421`; `SDT/:191` |
| Export | ONNX (torch-only evaluation path also used) | QNN (HTP), quantisation overrides | `GT/model.py:433-458`; `R1/:360-365` |

## Decision index

| ID | Decision | GT verdict | 1v5r verdict |
|---|---|---|---|
| [DC-T-01](#dc-t-01-target-construction) | Target construction (16-d box, ignore boxes, ghost filter, range filter, camera GT) | keep, fix F-25/F-26 | keep, revisit FOV filter |
| [DC-T-02](#dc-t-02-ignore-region-strategy) | Ignore regions: classification-only masking, r-phi + containment | revisit | revisit |
| [DC-T-03](#dc-t-03-one-to-one-hungarian-per-layer) | One-to-one Hungarian per layer | keep + add one-to-many aux | keep + add one-to-many aux |
| [DC-T-04](#dc-t-04-matching-cost-composition) | Cost composition (focal cost, L1 box, no motion, memory bias) | change (align F-21, add ID term) | change (align F-21) |
| [DC-T-05](#dc-t-05-jumbo-hungarian-cuda-kernel) | Jumbo CUDA Hungarian | keep | keep standard kernel |
| [DC-T-06](#dc-t-06-classification-loss) | Sigmoid focal (alpha 0.4, gamma 1), hard one-hot targets | change (quality-aware) | change (quality-aware, calibration) |
| [DC-T-07](#dc-t-07-regression-losses) | SmoothL1 xyz, L1 log-size and sin/cos, L1 motion, no IoU loss | revisit (add range-aware, IoU aux) | revisit |
| [DC-T-08](#dc-t-08-deep-supervision-with-a-shared-head) | Deep supervision, shared head, per-layer UW | keep | keep |
| [DC-T-09](#dc-t-09-denoising-design) | DN: centre-only noise, 10 groups, 0.7 per-axis threshold | change | change |
| [DC-T-10](#dc-t-10-uncertainty-weighted-multi-task-loss) | Kendall UW per subloss, post-UW normalisation | revisit | revisit |
| [DC-T-11](#dc-t-11-auxiliary-camera-focal-heads) | Aux 2D focal head on camera features | revisit (cheap win offline) | keep |
| [DC-T-12](#dc-t-12-auxiliary-radar-bev-head-and-radar-queries) | Aux radar BEV head feeding radar queries | n/a | keep, fix dropout interaction |
| [DC-T-13](#dc-t-13-modality-dropout) | Whole-modality dropout, steady for 11 steps | keep, extend | keep, fix GT handling |
| [DC-T-14](#dc-t-14-temporal-training-without-bptt) | 1 frame per step, detached memory | change (offline can afford BPTT) | revisit |
| [DC-T-15](#dc-t-15-label-sources-manual-vs-auto-and-label-noise) | 5/95 manual/auto sampling, no noise model | change | revisit |
| [DC-T-16](#dc-t-16-optimiser-schedule-and-warmup) | AdamW 1e-3, wd 0.01 on all params, linear warmup + cosine | change (F-04, F-27) | revisit (param groups) |
| [DC-T-17](#dc-t-17-precision-gradient-clipping-and-nan-tolerance) | bf16-mixed, clip 1.0, NaN-grad tolerance 10/epoch | keep, add monitoring | keep, add monitoring |
| [DC-T-18](#dc-t-18-decoding-and-export-top-k-without-nms) | Top-k without NMS, downstream thresholds, 256 vs 300/100 | change (consistency, larger k) | keep top-k, fix consistency |

---

## DC-T-01: Target construction

**Code:** `SD/data_converter.py:55-183` (`convert_ada_box3d_gt_to_sparse_detection_gt`), `SD/gt_builder.py:80-128,129-166,249-271` (`GroundTruthBuilder`), `SD/gt_filter.py:180-252` (`GroundTruthBoxFilter`), `MM/utils/bbox.py:312-398` (`build_gt_boxes_per_frame`), `SD/head.py:795-826` (`filter_fusion_gt_to_camera_fov`) · **Config:** `gt_filter_path` (`"sign_bridge_ghosts_in_training.json"` both / default None), `max_box_count` (250 both), `filter_gt_to_camera_fov_on_radar_dropout` (GT False / 1v5r True / default False), `supervision_bev_layouts` (GT commented out / 1v5r None)

### What is implemented
Pipeline per frame (all consumers):

1. **Ghost filter** (`SD/data_converter.py:102-104`): boxes listed by `(sequence, track_id)` or by `(sequence, timestamp, centre)` are zeroed in every per-box field (`SD/gt_filter.py:180-221,236-252`). A zeroed box has zero size, so it becomes **padding**, i.e. background, not an ignore box (`MM/utils/bbox.py:363`). Centre matching uses `|sum(c - c*)| <= 1e-5` (F-25). Mutation is in place (F-26).
2. **Builder** (`SD/gt_builder.py:96-128`): class IDs shifted so `PassengerCar = 0` (`:97`); velocity, acceleration and yaw rate set to 0 where `box_motion_mask` is false, in place (`:105-110`, F-26); optional range filter `box_mask &= is_in_bev_grid(bev_layout)` (`:112-113`), not used by the default converter (`SD/data_converter.py:203-208`, `bev_layout=None`).
3. **Camera GT** for every camera present (`SD/data_converter.py:118-130`), with occlusion handling `FILTER` (only GT boxes occlude each other; occluded boxes become 2D ignore boxes) (`SD/gt_builder.py:209-217,239-243`). Built for GT although its focal heads are off (F-17b). In 1v5r it feeds the FC1 focal head and the per-box `camera_visibility_mask` (`SD/data_converter.py:146`).
4. **BEV GT** only when radar is in the sample (`SD/data_converter.py:133-136`). Its mask is `self._mask.clone()` (`SD/gt_builder.py:268`), so the AND at `SD/data_converter.py:141-142` is a no-op for the fusion GT (inference: kept as a hook for future radar-visibility filtering).
5. **Fusion GT** (`MM/utils/bbox.py:312-398`): 16-d target per box

$$ g = [x, y, z,\ \log l, \log w, \log h,\ \sin\psi, \cos\psi,\ \ell_{left}, \ell_{right}, \ell_{brake},\ v_x, v_y, a_x, a_y, \dot\psi],\quad \psi = \operatorname{atan2}(R_{10}, R_{00}) $$

valid boxes left-packed with `valid_mask`; **ignore boxes** = `~mask & any(dims != 0)` packed separately with `ignore_valid_mask` (`MM/utils/bbox.py:362-363,384-388`).
6. **1v5r only, at training time:** if radar was dropped for a sample, `fusion_gt.filter(camera_visibility_mask | ~dropped)` removes every box outside the FC1 FOV (with occlusion) **entirely**, "not converted to ignore boxes" (`SD/head.py:795-826`). Applied to the DN GT (`SD/head.py:561-566`) and to the matching GT (`SD/loss.py:86-94`).

Shapes: up to 250 boxes per frame (`SD/definitions.py:30`); GT batch `[6, 250]` before packing, 1v5r `[16, 250]`.

### Options
| Option | Used by (papers/systems) | Pros | Cons |
|---|---|---|---|
| **Implemented:** centre/log-size/sin-cos/motion target, mask-false-with-size = ignore, ghosts = background | StreamPETR (Wang et al., ICCV 2023) box format; ignore-as-"don't care" as in KITTI DontCare | Cheap; same format for both consumers; log-size keeps sizes positive | Ignore semantics overloaded on `mask` (range, label rejection, supervision layouts all look the same); in-place mutation (F-26) |
| Explicit per-box `weight` / `state` field (valid, ignore, ghost, out-of-range) | Waymo Open Dataset "no label zone" and difficulty levels (Sun et al., CVPR 2020) | Each reason can get its own loss treatment | Loader and converter change |
| Ghosts as ignore instead of background | - | No penalty if the ghost list is wrong | Loses the intended "do not fire at sign bridges" negative signal |
| Radar-dropout FOV filter producing ignore boxes instead of deletion | - | Memory tracks of radar-only objects are not punished while radar is out | Slightly weaker "do not hallucinate outside FOV" signal |
| Soft, quality-weighted targets for auto labels | Soft Teacher (Xu et al., ICCV 2021) | Downweights uncertain auto labels | Needs a per-box confidence from the labeller |

### Likely motivation (inference)
- The box format is inherited from StreamPETR (`SD/definitions.py` docstrings: "StreamPETR format"), which also regresses log sizes and sin/cos.
- Ghost removal targets a known autolabel artefact (file name `sign_bridge_ghosts_in_training.json`, `TC/:321`): zeroing makes the artefact a negative, which is what one wants if the list is precise.
- The radar-dropout FOV filter (docstring `SD/head.py:806-808`: "a camera-radar model temporarily becomes camera-only, so GT should only include what its cameras can see, to reduce training noise") is designed for a **single-frame** view of the problem.

### Verdict
- **GT (offline):** keep the format. Fix F-25 (norm-based centre match, no `.item()` on multiple matches) and F-26 (copy before mutating), because the GT model is also evaluated on these tensors. Stop building camera GT when no camera head consumes it (F-17b; it runs a CPU visibility pass per frame and camera, `SD/gt_builder.py:209-216`).
- **1v5r (online):** keep the format; **revisit the FOV filter**. With `steady_dropout_iterations = 11` (`TC/:444`) and temporal training, a radar-only object that was tracked before the drop is carried by a memory query, and for up to 11 consecutive steps that query has no GT to match, so it is pushed to background (candidate finding C2 below). The intent ("reduce noise") is better served by converting removed boxes to ignore boxes.

### Improvement options
1. **Radar-dropout boxes outside FOV become ignore boxes** (1v5r). Hypothesis: fewer track deaths during radar outages, unchanged FP rate. Cost: a few lines in `filter_fusion_gt_to_camera_fov` (move removed boxes into `ignore_boxes`). Risk: low. Experiment: retrain S1; metric: ID switches and track fragmentation on the radar-dropout evaluation variants (`R1/:964-1034`), detection F1 inside and outside FOV (`fov_metric_ranges_deg`, `R1/:372-375`).
2. **Explicit box-state channel** (both). Hypothesis: lets DC-T-02 treat range ignores, rejected autolabels and parking-lot regions differently. Cost: loader + converter. Risk: medium (data contract). Experiment: none alone; enabler for DC-T-02 and DC-T-15.
3. **F-25/F-26 fixes** (both). Effect: correct eval GT. Cost: small. Experiment: count boxes removed by the ghost filter per epoch before/after (`SD/gt_filter.py:237-238` already logs a counter).

### How to observe it in the workbench
GT boxes, ignore boxes and their validity masks are visible in the GT overlay if the capture includes the `SparseDetectionGT` object (loss-level capture). Not observable yet: which boxes the ghost filter removed (only a counter is logged) and which boxes the radar-dropout filter removed (the dropout mask is in `SparseDetectionAuxiliaryOutput.radar_dropout_mask_for_camera_fov`, `SD/head.py:617-625`, but is not traced).

### Ask an assistant
- "Using docs/design_study/training/README.md#dc-t-01-target-construction and SD/head.py:795-826, write a variant of `filter_fusion_gt_to_camera_fov` that moves the removed boxes into `ignore_boxes`/`ignore_valid_mask` instead of deleting them, plus a unit test with one in-FOV and one out-of-FOV box."
- "Using DC-T-01 and SD/gt_filter.py:180-252, rewrite the centre match with an L2 tolerance and multi-match handling without host syncs; list the behaviour changes."

---

## DC-T-02: Ignore-region strategy

**Code:** `SD/fusion_head_loss.py:553-671` (`_calculate_ignore_mask`), `:741-742` (application), `:1100-1105` (call site, padded tensor without validity) · **Config:** `relative_r_ignore_tolerance` (0.15 both, constructor default), `transverse_ignore_tolerance_m` (1.0 both), `image_overlap_ignore_threshold` (0.5, only with image cost, off in both)

### What is implemented
Per decoder layer, on **predicted** centres (not reference points), a prediction `i` is "ignored" if for any ignore box `j`:

$$ \underbrace{|r_j - r_i| < \max(0.15\,r_j,\ 1\,\mathrm{m}) \ \wedge\ |\Delta\phi_{ij}| < \frac{1\,\mathrm{m}}{\max(r_j, 1\,\mathrm{m})}}_{\text{r-phi}} \quad\lor\quad \underbrace{c_i \in \mathrm{BEVrect}_j}_{\text{containment}} $$

(`SD/fusion_head_loss.py:604-622,627-648`). Effect: the focal loss of an **unmatched** ignored prediction is multiplied by 0 (`:742`); matched predictions are never ignored; regression is unaffected (only matched predictions have regression anyway). DN uses no ignore mask (`:1191`). Padded ignore entries are not masked out (F-24): a zero entry acts as a 1 m box at the origin.

Window size (derivation), both consumers share the range `x in [-96, 192]`, `y in [-48, 48]` (`MM/configs/geometry.py:49-56,124-131`):

| Ignore box range `r_j` | Radial window | Lateral window |
|---|---|---|
| 10 m | +-1.5 m | +-1 m |
| 50 m | +-7.5 m | +-1 m |
| 192 m | +-28.8 m | +-1 m |

So a rejected autolabel at 150 m silences unmatched predictions in a 45 m long radial strip.

### Options
| Option | Used by (papers/systems) | Pros | Cons |
|---|---|---|---|
| **Implemented:** classification-only masking of unmatched predictions, r-phi + containment | Similar to "don't care" handling in KITTI-style training; range-proportional radial tolerance mirrors camera depth uncertainty | Robust to camera depth errors; cheap; no cost-matrix change | Range-proportional window is very large for lidar GT; does not prevent matching to a real object inside an ignore region; padding bug F-24 |
| Ignore boxes as "virtual GT" in matching (matched predictions get no loss) | Crowd handling in CrowdDet (Chu et al., CVPR 2020) uses set prediction for crowds; COCO `iscrowd` handling in DETR-style training | Prediction that "explains" the ignore box is removed from the negative pool deterministically | Extra columns in the cost matrix |
| Sensor-aware tolerance (lidar: fixed metres; camera-only: range-proportional) | - | Fits GT (lidar-accurate) and 1v5r (camera depth) differently | Needs modality knowledge per prediction |
| Down-weight instead of zero (soft ignore) | Soft Teacher (Xu et al., ICCV 2021) for pseudo boxes | Keeps some signal | One more hyper-parameter |

### Likely motivation (inference)
The code comment says the r-phi rule exists "to be more robust against bad distance estimates - particularly in video-only predictions" (`SD/fusion_head_loss.py:565-567`). That is a camera-only argument, inherited by the lidar GT model.

### Verdict
- **GT (offline):** **revisit.** GT predictions are lidar-anchored, so a 15% radial tolerance is far looser than needed; at long range it can mask genuine false positives near rejected autolabels. Use a metric radial tolerance (for example `max(1 m, 0.03 r)`) or containment only. Fix F-24 by passing `ignore_valid_mask`.
- **1v5r (online):** **revisit** but keep r-phi. The camera-depth argument applies; radar gives range, so 15% is still generous. Fix F-24.

### Improvement options
1. **Pass `ignore_valid_mask` into `_calculate_ignore_mask`** (both). Effect: removes spurious ignores within 1 m of the ego origin, where FP-4 (first-frame stacked tokens at the origin, `07` §6.1) lives; hypothesis: a slightly cleaner first frame. Cost: 1 line. Risk: none.
2. **Consumer-specific tolerance** (GT: `0.03 r`; 1v5r: `0.10 r`). Hypothesis: fewer long-range FPs in GT. Cost: config. Experiment: FP rate per 25 m range bin on `alliance_manual_labels`, before/after; also log the fraction of unmatched predictions that are ignored per layer.
3. **Ignore columns in the matcher** (both). Hypothesis: cleaner negatives in crowded parking lots. Cost: medium. Risk: interacts with the memory bias.

### How to observe it in the workbench
Requires the per-layer ignore mask (`ignore_mask_per_layer`, `SD/fusion_head_loss.py:1085-1109`), which is not traced today. Observable proxy: predictions near ignore boxes in the frame view. Not observable yet: the per-prediction "ignored" flag and the loss it would have received.

### Ask an assistant
- "Using docs/design_study/training/README.md#dc-t-02-ignore-region-strategy and SD/fusion_head_loss.py:553-671, add an `ignore_valid_mask` argument, make the radial tolerance configurable per consumer, and write a test with a zero-padded ignore entry and a prediction at (0.5, 0, 0)."

---

## DC-T-03: One-to-one Hungarian per layer

**Code:** `SD/fusion_head_loss.py:390-483` (`_project_and_match_decoder_layers`, `_match_decoder_layers`), `HM/:150-256` (`forward_parallel_dense`) · **Config:** none (structural)

### What is implemented
For each decoder layer `l` independently, one optimal one-to-one assignment between the `R+Q+M` main predictions and the `N_b` valid GT boxes of each frame:

$$ \sigma_l^{*} = \arg\min_{\sigma \in \mathfrak{S}} \sum_{j=1}^{N_b} C^{l}_{\sigma(j), j} $$

All layers are stacked into one `(T=1, L, B, Q, N)` cost tensor and solved in one CUDA call (`SD/fusion_head_loss.py:473-483`). DN queries are excluded from matching (fixed assignment, DC-T-09). Unmatched predictions get all-zero class targets (background). Matching sizes: GT `1152 x <=250`, 1v5r `480 x <=250`.

### Options
| Option | Used by (papers/systems) | Pros | Cons |
|---|---|---|---|
| **Implemented:** one-to-one per layer | DETR (Carion et al., ECCV 2020); Deformable DETR (Zhu et al., ICLR 2021); StreamPETR (ICCV 2023) | NMS-free output (DC-T-18); simple | Few positives per step (slow convergence, weak recall training); per-layer instability (different layers may pick different queries for the same GT) |
| Hybrid one-to-many auxiliary branch | H-DETR "DETRs with Hybrid Matching" (Jia et al., CVPR 2023) | More positives, faster convergence; branch dropped at inference | Extra queries in training |
| Group-wise one-to-one | Group DETR (Chen et al., ICCV 2023) | Many positives, no NMS; implementation close to DN groups already present | Training memory x groups |
| Collaborative auxiliary heads | Co-DETR (Zong et al., ICCV 2023) | Strong gains in 2D | Needs dense auxiliary heads (camera/radar aux heads exist in 1v5r) |
| Mixed supervision inside the decoder | MS-DETR (Zhao et al., CVPR 2024) | One-to-many on the same queries | More complex losses |
| Stable / position-supervised matching | Stable-DINO "Detection Transformer with Stable Matching" (Liu et al., ICCV 2023) | Reduces layer-to-layer assignment flips | Changes cost/loss coupling |
| Optimal-transport assignment | OTA (Ge et al., CVPR 2021) | Global, one-to-many | Needs NMS or a one-to-one head at test time |

### Likely motivation (inference)
DETR-family default, plus the requirement that the deployed graph outputs a fixed-size set without NMS (QNN, DC-T-18). The temporal/tracking design (memory queries keep their identity across frames, `07` §4) needs a one-to-one relation between a query and an object.

### Verdict
- **GT (offline):** **keep** one-to-one as the final objective, **add a training-only one-to-many branch** (Group DETR style). GT has no latency budget for training memory beyond the GPU, and recall is the GT model's main quality lever (ROADMAP P2-4).
- **1v5r (online):** **keep**, and add the same branch only if training memory allows; inference graph is unchanged, so QNN export is unaffected.

### Improvement options
1. **Group-wise one-to-one learned-query groups (training only)** (both). Hypothesis: faster convergence and +recall at the same inference cost. Cost: Kx learned queries in training (GT: 896 x K tokens; self-attention cost grows quadratically, so K=2-3), group attention mask analogous to the DN mask (`SD/denoising.py:365-459`). Risk: interaction with memory bias (memory queries belong to group 0 only). Experiment: K in {1, 2, 3}; metric: recall at the working point by range bin, epochs-to-plateau.
2. **Match once on the last layer and reuse for earlier layers** (cheap ablation). Hypothesis: more consistent supervision of the shared head; known to slightly hurt in 2D DETR, so measure. Cost: config. Experiment: per-layer mATE.

### How to observe it in the workbench
Requires the matcher output `matches["pred"/"target"]` per layer (`SD/fusion_head_loss.py:1076-1098`), not captured today. Observable proxy: decoder-evolution view of per-layer boxes; assignment flips across layers are not observable yet.

### Ask an assistant
- "Using docs/design_study/training/README.md#dc-t-03-one-to-one-hungarian-per-layer and SD/denoising.py:365-459, sketch a training-only Group-DETR branch with K groups of learned queries, its attention mask, and how `FusionHeadLoss.forward` would match each group."

---

## DC-T-04: Matching cost composition

**Code:** `SD/fusion_head_loss.py:59-139` (`BoxCost`), `:247-255` (matcher construction), `:366-388` (`_build_memory_query_cost_bias`), `HM/:172-188` (cost sum + bias), `HM/:317-345` (`focal_loss_cost`) · **Config:** `class_loss_weight` (2.0 both), `bbox_loss_weights[:8]` (both), `memory_query_cost_bias` (-1.25 both, `TC/:500`), `image_cost_weight` (0 both)

### What is implemented

$$ C_{ij} = 2.0\,[\mathrm{FC}^{+}_{ij} - \mathrm{FC}^{-}_{ij}] + \sum_{k=0}^{7} w_k\,|b_{ik} - g_{jk}| + \beta\,\mathbb{1}[i \in \text{memory}]\,\mathbb{1}[\neg\mathrm{first}_b] $$

with `FC` the focal cost at `alpha_m = 0.25, gamma_m = 2` (matcher defaults, `HM/:317-318`, called without arguments at `SD/fusion_head_loss.py:252`), `w = (0.5, 0.5, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25)` over `(x, y, z, log l, log w, log h, sin, cos)` (`SD/fusion_head_loss.py:84,110-117`), `beta = -1.25` on the last `M` slots (GT 256, 1v5r 192) once a track exists in the sequence (`:384-388`; first-frame semantics F-29). Motion terms are not in the cost (`num_coords = 8`). Under `predict_subclasses` (1v5r) the class cost uses the **parent** label (`:305-310`).

Scale of the terms (derivation, `lambda = 2`):

| Predicted prob. of GT class `p` | `2 (FC+ - FC-)` |
|---|---|
| 0.1 | +0.93 |
| 0.5 | -0.17 |
| 0.9 | -2.80 |

Box term: 1 m error in x and y costs 1.0; a 20% size error costs about `3 x 0.25 x 0.18 = 0.14`. So the memory bias of -1.25 is worth about 1.25 m of BEV error, or the class-confidence difference between `p = 0.1` and `p ~ 0.55`.

The loss uses `alpha = 0.4, gamma = 1` (`SD/definitions.py:648-649`): the matcher ranks candidates by a different confidence criterion than the one optimised (F-21).

### Options
| Option | Used by (papers/systems) | Pros | Cons |
|---|---|---|---|
| **Implemented:** focal cost + weighted L1 on 8 box coords + memory bias | Deformable DETR cost (Zhu et al., ICLR 2021); StreamPETR (ICCV 2023) | Proven; cheap; bias stabilises track continuity | F-21 misalignment; no identity term; raw sin/cos and log-size mixed with metres |
| Cost aligned with loss (same alpha, gamma) | - | Matching consistent with optimisation | Small behaviour shift |
| Add an IoU / GIoU-BEV term | DETR (Carion et al., ECCV 2020) uses GIoU in the cost; DETR3D (Wang et al., CoRL 2021) uses L1 only | Scale-invariant; prefers well-overlapping boxes for large vehicles | Rotated BEV IoU cost is more expensive |
| Track-ID-consistent pre-assignment for memory queries | MOTR (Zeng et al., ECCV 2022); MUTR3D (Zhang et al., CVPR Workshops 2022) | Directly supervises identity persistence (ROADMAP P1-5) | Needs consistent GT track IDs; auto-label ID noise |
| Motion term in the cost | Sparse4D v3 (Lin et al., arXiv 2023) uses velocity in temporal instance denoising | Disambiguates crossing objects | Motion GT missing for many boxes (motion mask) |
| Range-normalised position cost | - | Far objects not systematically "expensive" | Changes balance with class cost |

### Likely motivation (inference)
The memory bias replaces explicit track-ID assignment: a cheap way to make an existing track query the preferred positive without carrying GT IDs into the loss (`TC/:500` comment "decrease matching costs of memory queries after the first frame"). Leaving motion out of the cost avoids depending on the motion mask. The focal-cost defaults come from the HuggingFace Deformable-DETR implementation referenced in the docstring (`HM/:327-330`).

### Verdict
- **GT (offline):** **change.** Align matcher focal parameters with the loss (F-21, ROADMAP P0-8). Add an identity term for memory queries (P1-5) once GT track IDs are trusted for the 5% manual data; for auto labels gate it on `per_sequence_track_id` consistency. Consider a range-normalised position cost because the GT range reaches 192 m.
- **1v5r (online):** **change** F-21. Keep the bias (cheap and export-neutral). Identity pre-assignment is a training-only change and would also help 1v5r tracking, but it carries the label-ID noise risk.

### Improvement options
1. **Pass `alpha=0.4, gamma=1` to `focal_loss_cost`** (both). Hypothesis: small but consistent gain in classification calibration; matches chosen by the optimised criterion. Cost: one `functools.partial` at `SD/fusion_head_loss.py:252`. Risk: low. Experiment: P0 bundle; also log the mean matched-query score per layer.
2. **Memory bias only on active memory slots** (both; F-29). Hypothesis: empty memory slots (track ID -1) stop being preferred positives for new objects. Cost: small (needs `track_indices` in the loss). Experiment: births per frame vs GT appearances; ID switches.
3. **ID-consistent pre-assignment** (GT first). Hypothesis: fewer ID switches (`07` §6, "ID switches without any birth/death event"). Cost: medium. Risk: auto-label ID noise (DC-T-15). Experiment: AssA, IDF1 on manual subset.

### How to observe it in the workbench
Cost matrices are not captured. Observable now: matched/unmatched state is not traced either; only final boxes and track IDs. Needed: a loss-level capture of `cost_matrix` for one layer of a few frames (would be large: GT `1152 x N` floats per frame and layer).

### Ask an assistant
- "Using docs/design_study/training/README.md#dc-t-04-matching-cost-composition, SD/fusion_head_loss.py:247-255,366-388 and XE/matching/hungarian_matcher.py:317-345, make the matcher focal parameters follow `sigmoid_focal_loss_alpha/gamma` and restrict the memory bias to slots with `track_indices >= 0`; list which tensors must be threaded into the loss."

---

## DC-T-05: Jumbo Hungarian CUDA kernel

**Code:** `HM/:189-256` (`forward_parallel_dense`), `HM/:223-227` (jumbo branch), `HM/:255` (`torch.cuda.current_stream().synchronize()`), `SD/fusion_head_loss.py:335` (`box_sizes = num_valid_per_frame.tolist()`) · **Config:** `use_jumbo_hungarian` (GT True / 1v5r False / default False)

### What is implemented
The cost tensor `(T*L*B, N, Q)` (queries on the column axis after `swapaxes`, `HM/:221`) is solved by a CUDA Hungarian kernel with per-matrix `end_indices = (N_b, Q)`. The standard kernel supports up to 1024 workers, the jumbo kernel up to 2880 "at the cost of being 10-15% slower" (`SD/definitions.py` docstring of `use_jumbo_hungarian`). GT needs it because `Q_total = 1152 > 1024` (`GT/model.py:226` comment). 1v5r (`480`) fits the standard kernel. A CPU `scipy.linear_sum_assignment` fallback exists in `forward` (`HM/:258-306`). Host syncs per step: `box_sizes.tolist()` (`SD/fusion_head_loss.py:335`), `end_indices` built on CPU (`HM/:213-216`), and the explicit stream synchronisation (`HM/:255`).

Batched instances per step: GT `L x B = 4 x 6 = 24` matrices of `1152 x <=250`; 1v5r `4 x 16 = 64` matrices of `480 x <=250` (derivation).

### Options
| Option | Used by (papers/systems) | Pros | Cons |
|---|---|---|---|
| **Implemented:** batched CUDA Hungarian, jumbo variant for > 1024 | In-house | Exact; one launch for all layers | Hard ceiling at 2880 queries; host syncs; custom kernel maintenance |
| CPU `scipy` per frame | DETR reference code (Carion et al., ECCV 2020) | Exact, no limit | Slow, transfers |
| Auction algorithm on GPU | Bertsekas, "The auction algorithm: a distributed relaxation method for the assignment problem" (Annals of OR, 1988) | Parallel, scalable | Approximate (epsilon-optimal) |
| Sinkhorn / entropic OT | OTA (Ge et al., CVPR 2021) | Differentiable, batched | Not exactly one-to-one; needs rounding |
| Pre-filter candidates (top-k per GT by cost) then exact matching | Common engineering pattern (inference) | Smaller matrices | Possible sub-optimality |

### Likely motivation (inference)
Exact assignment with minimal Python overhead; jumbo was added when GT grew to 896 learned + 256 memory queries (`GT/model.py:226` "the higher head params require using the jumbo hungarian cuda kernel implementation").

### Verdict
- **GT (offline):** **keep.** The 10-15% matcher slowdown is small against the rest of the step; the ceiling (2880) blocks Group-DETR-style scaling (DC-T-03) only if groups are matched jointly; match each group separately.
- **1v5r (online):** **keep the standard kernel** (F-37 concerns a lightweight variant that still enables jumbo; not the 1v5r path).

### Improvement options
1. **Remove the explicit stream sync and the `.tolist()`** (both, PERF). Hypothesis: a few percent step time. Cost: small (keep `box_sizes` on device; the kernel already takes `end_indices`). Risk: ordering bugs if indices are read before the kernel completes; keep the sync behind a debug flag. Experiment: step-time profile.
2. **Per-group matching calls** to stay below the worker limit when adding one-to-many groups. Cost: none extra.

### How to observe it in the workbench
Not a model-behaviour decision; observable only through training step-time profiles. The workbench does not cover training throughput.

### Ask an assistant
- "Using docs/design_study/training/README.md#dc-t-05-jumbo-hungarian-cuda-kernel and XE/matching/hungarian_matcher.py:189-256, identify every host-device sync in `forward_parallel_dense` and propose a version that keeps `box_sizes` on device; include a test comparing assignments with the current version."

---

## DC-T-06: Classification loss

**Code:** `SD/fusion_head_loss.py:728-749` (`_compute_losses`, classification part), `SD/task.py:627-628` (alpha/gamma forwarded), `DLU/:109-164` (multi-label targets and mask), `SD/fusion_head_loss.py:842-917` (optional quality losses) · **Config:** `sigmoid_focal_loss_alpha` (0.4 both), `sigmoid_focal_loss_gamma` (1.0 both), `class_loss_weight` (2.0 both), `class_average_factor` (1 main; DN intended 0.22, actual 1.0, F-02), `predict_subclasses` (GT False / 1v5r True), `predict_quality` (False both)

### What is implemented
Torchvision sigmoid focal loss (Lin et al., ICCV 2017) over all main predictions and classes:

$$ \mathrm{FL}(z, t) = -\alpha_t (1 - p_t)^{\gamma} \log p_t,\quad \alpha_t = 0.4\,t + 0.6\,(1 - t),\quad \gamma = 1 $$

$$ \mathcal{L}^{l}_{cls} = \frac{2.0}{c\,\max(1, \sum_{b} s_b M^{l}_b)} \sum_{b} s_b \sum_{i,k} m_{bik}\,\mathrm{FL}(z^{l}_{bik}, t^{l}_{bik}) $$

- `t` is hard one-hot (GT) or multi-hot parent + subclass (1v5r, `DLU/:109-132`), not IoU-aware.
- `m` combines the ignore mask (DC-T-02) and, for 1v5r, the subclass mask: parent columns always, subclass columns only for rows whose target has an active subclass (`DLU/:135-164`). Unmatched queries are therefore never pushed down on subclass logits; scoring uses parent logits only (`SD/fusion_head.py:148-158`), so this does not inflate scores.
- `M^l_b` = matched predictions in frame `b` (local GPU, no all-reduce); `s_b` = sample weight (DC-T-15); `c = 1`.
- Negatives per frame: GT about `1152 x K`, 1v5r about `480 x 11`, versus `N_b` positives (derivation).

Effective weighting: at `gamma = 1` the easy-negative suppression is mild compared with RetinaNet's `gamma = 2`; `alpha = 0.4` puts 0.6 on negatives. Optional quality head (Sparse4D v3 style centerness and yawness, `:842-917`) is implemented but off, and enabling it would hit F-22 (sublosses missing from the UW config, `SD/task.py:833-913`).

### Options
| Option | Used by (papers/systems) | Pros | Cons |
|---|---|---|---|
| **Implemented:** sigmoid focal, alpha 0.4, gamma 1, one-hot targets | Focal loss (Lin et al., ICCV 2017); Deformable DETR (alpha 0.25, gamma 2) | Simple; stable | Score not tied to localisation quality; tracker thresholds (0.35/0.25) and GT acceptance thresholds act on an uncalibrated score |
| Varifocal loss (IoU-aware target for positives) | VarifocalNet (Zhang et al., CVPR 2021); used in RT-DETR (Zhao et al., CVPR 2024) | Score ranks by box quality; better AP at NMS-free top-k | Needs an IoU (3D/BEV) per matched pair |
| Quality focal loss (soft target = IoU, joint score) | Generalized Focal Loss (Li et al., NeurIPS 2020) | Same, continuous target for negatives too | Same |
| Separate quality branch multiplied at inference | Sparse4D v3 (Lin et al., arXiv 2023) centerness/yawness; IoU-Net (Jiang et al., ECCV 2018) | Already implemented here (`predict_quality`) | Extra QNN output and product at decode |
| Rank-oriented / position-supervised class loss | Rank-DETR (Pu et al., NeurIPS 2023); Stable-DINO (Liu et al., ICCV 2023) | Aligns score with localisation in DETR | More complex |
| Softmax CE with background class | DETR (Carion et al., ECCV 2020) | Calibrated over classes | Worse with many queries and class imbalance |

### Likely motivation (inference)
`alpha 0.4, gamma 1` look like tuned values that soften focal behaviour (with only ~1000 queries, the extreme imbalance that motivated `gamma = 2` in dense detectors is smaller). `class_loss_weight = 2.0` is the Deformable-DETR value. The subclass mask avoids penalising subclass logits when the label only gives a parent class (labels "often" lack subclasses; `DLU/:135-164`).

### Verdict
- **GT (offline):** **change** to a quality-aware target. The GT model's score is used to accept labels (ROADMAP evaluation protocol: label-acceptance rate, ECE). With one-hot targets the score measures "is there an object", not "is this box accurate". Fix F-02 (DN factor) as part of the same run.
- **1v5r (online):** **change** too, but prefer a variant that keeps the decode graph unchanged (varifocal targets change only the loss; the separate quality branch adds a QNN output and a multiply).

### Improvement options
1. **Varifocal / QFL with a BEV-IoU or `exp(-d/sigma(r))` target** (both). The quality-target code already exists: `centerness_targets = exp(-||c_pred - c_gt|| / (1 + 0.05 r))` (`SD/fusion_head_loss.py:893-898`). Hypothesis: better ranking at the fixed top-k and better calibration (ECE), more stable track births at 0.35. Cost: small (replace `class_targets` for matched rows by `q * one_hot`); training only. Risk: early-training targets near 0 slow convergence; use `max(q, 0.1)` warm start. Experiment: ECE of objectness vs TP rate, PR-AUC per range bin, births per GT appearance.
2. **Enable `predict_quality` after fixing F-22** (GT first). Hypothesis: a per-box quality output usable for label triage. Cost: one subloss config entry per layer and quality loss. Experiment: correlation of quality with manual-label agreement.
3. **All-reduce `M` across GPUs** (both). Hypothesis: lower loss-scale variance at small per-GPU batch (GT: 6). Cost: one `all_reduce` per step. Risk: none.

### How to observe it in the workbench
Final per-box scores are observable in the frame view; calibration plots need TP/FP labels per detection (F-55; the workbench's matcher adapter, `12` §10). Not observable yet: per-query classification loss and the ignore/subclass masks.

### Ask an assistant
- "Using docs/design_study/training/README.md#dc-t-06-classification-loss and SD/fusion_head_loss.py:728-749,893-898, implement a varifocal target for matched predictions using the existing range-aware centerness target, keep negatives as in torchvision focal loss, and add a test that the loss reduces to the current one when q = 1."

---

## DC-T-07: Regression losses

**Code:** `SD/fusion_head_loss.py:276` (SmoothL1, beta 0.3), `:755-836` (position, size, yaw, lights, motion), `SD/fusion_head.py:1464-1470` (box parameterisation; see `../fusion_decoder/` for the head) · **Config:** `bbox_loss_weights` (both: xy 0.5, z 0.25, log-dims 0.25, sin/cos 0.25, lights 0, motion 0.25)

### What is implemented
For matched predictions only (normaliser `M`, same as DC-T-06), and motion only where the GT motion mask is valid (normaliser `M^mot`):

$$ \mathcal{L}^{l}_{box} = \sum_{d\in\{x,y,z\}} w_d\,\overline{\mathrm{SL1}_{0.3}(\hat b_d - g_d)} + \sum_{d\in\{\log l,\log w,\log h,\sin,\cos\}} w_d\,\overline{|\hat b_d - g_d|} + \sum_{d\in\{v_x,v_y,a_x,a_y,\dot\psi\}} w_d\,\overline{|\hat b_d - g_d|}^{\,mot} + 0\cdot\mathcal{L}_{lights} $$

- SmoothL1 with `beta = 0.3 m` on the centre: quadratic within 30 cm, linear outside. Code comment: "more stable position estimates than straight L1 in nondynamic scenes. The beta parameter is based on an expert guess; strictly speaking it should probably be varying based on the distance to the object" (`:271-276`).
- Size in log space, so the L1 is a relative error: `|log(l_hat/l)|` ~ relative length error.
- Yaw by independent, unnormalised `(sin, cos)` L1; no unit-norm constraint, no direct angle loss; 180-degree ambiguity is not special-cased.
- Light losses are computed (cross entropy with label smoothing 0.03 and status weights 25/2/0.3, `:770-814`) but weighted 0.
- No IoU / GIoU / rotated-IoU term; projection loss (camera corner reprojection) only with image cost (off in both).

Unit mix (derivation): a 1 m x-error contributes `0.5 x (1 - 0.15) = 0.43`; a 10% length error contributes `0.25 x 0.095 = 0.024`; a 10-degree yaw error contributes about `0.25 x (0.17 + 0.015) = 0.046`. Position dominates by an order of magnitude.

### Options
| Option | Used by (papers/systems) | Pros | Cons |
|---|---|---|---|
| **Implemented:** SL1 centre, L1 log-size and sin/cos, L1 motion | DETR3D (Wang et al., CoRL 2021), PETR (Liu et al., ECCV 2022), StreamPETR (ICCV 2023): L1 on all coordinates | Simple; export-neutral | Range-independent beta; position dominates; no overlap-aware term; size/yaw weakly supervised for large vehicles (owner observation: large vehicles ~1.1 m too long, `11` prior work) |
| Rotated 3D / BEV IoU loss (aux) | "IoU Loss for 2D/3D Object Detection" (Zhou et al., 3DV 2019); RDIoU, "Rethinking IoU-based Optimization for Single-stage 3D Object Detection" (Sheng et al., ECCV 2022) | Couples centre, size, yaw; scale-invariant | Rotated IoU gradients are unstable for small overlap; GIoU/DIoU variants needed |
| Corner loss | Frustum PointNets (Qi et al., CVPR 2018) | Joint centre/size/yaw supervision in metres | Sign ambiguity of yaw needs min over flipped box |
| Range-aware weighting / beta | "strictly speaking ... varying based on the distance" (code comment) | Matches lidar/camera error growth with range | One more design choice |
| Laplace / Gaussian NLL with predicted uncertainty | KL-Loss (He et al., CVPR 2019) | Per-box uncertainty for GT triage (ROADMAP P2-2) | Extra outputs; calibration needed |
| Direct angle loss with bin + residual | PointRCNN (Shi et al., CVPR 2019) | Handles multimodality | More outputs |

### Likely motivation (inference)
StreamPETR inheritance with one deliberate deviation (SmoothL1 on the centre for static-scene stability). Lights disabled at weight 0 but kept in the graph to retain the QNN output layout (`SPARSE_DETECTION_BOX_OUTPUTS` is shared by both consumers, `S1/:74-79`).

### Verdict
- **GT (offline):** **revisit.** For a labeller, size and yaw accuracy per track matter as much as centre accuracy (label-acceptance criteria: centre < 0.5 m, size < 10%, yaw < 5 deg, ROADMAP). Current weights make size/yaw an order of magnitude weaker than position. Add an aux BEV-DIoU or corner loss and raise size/yaw weights; offline track-level size smoothing (ROADMAP P1-4A) is complementary.
- **1v5r (online):** **revisit.** Range-aware centre weighting is the main lever (camera+radar error grows with range; far objects currently dominate the position loss). IoU aux losses are training-only and export-neutral.

### Improvement options
1. **Aux corner loss in metres (min over yaw-flip)** (both). Hypothesis: better size/yaw for large vehicles; no inference change. Cost: small. Risk: low. Experiment: mASE and mAOE per class, large-vehicle length bias on manual labels.
2. **Range-normalised position term** `SL1(Delta / (1 + 0.02 r))` (1v5r first). Hypothesis: near-range accuracy up, far range unchanged. Cost: small. Experiment: mATE per 25 m bin.
3. **Unit-norm penalty or normalisation of (sin, cos)** (both). Hypothesis: fewer degenerate yaw outputs; cost negligible.

### How to observe it in the workbench
Per-box errors against GT need the TP matching adapter (F-55). Size/yaw errors per class and range are then directly plottable. Not observable yet: the per-term regression loss per query.

### Ask an assistant
- "Using docs/design_study/training/README.md#dc-t-07-regression-losses and SD/fusion_head_loss.py:755-836, add an optional corner loss in metres that takes the minimum over a 180-degree yaw flip, with a weight in `bbox_loss_weights`-style config, and a test with a perfectly flipped box giving zero loss."

---

## DC-T-08: Deep supervision with a shared head

**Code:** `SD/fusion_head.py:1365-1369,1018` (one `PredictionHead` for all layers), `SD/fusion_head_loss.py:1138-1150` (per-layer sublosses), `SD/task.py:843-871` (per-layer UW configs) · **Config:** `num_layers` (4 both), `drop_last_decoder_layers` (0 both), `uw_fusion_head_loss_weight` (1.5 both)

### What is implemented
Every decoder layer `l in {0..3}` produces predictions through the **same** prediction head and gets its own Hungarian assignment (DC-T-03) and its own `d{l}_loss_cls`, `d{l}_loss_bbox`, `d{l}_dn_loss_cls`, `d{l}_dn_loss_bbox` (16 emitted sublosses per consumer). Each subloss has its own learned log-sigma (DC-T-10). All layers share the same reference points (no iterative refinement, F-13), so deeper layers only change the content vector.

At UW equilibrium (DC-T-10) the gradient weight of layer `l` is proportional to `1 / (2 L_l)`: layers with lower loss (usually deeper ones) get **larger** effective weight (derivation).

### Options
| Option | Used by (papers/systems) | Pros | Cons |
|---|---|---|---|
| **Implemented:** per-layer losses, shared head, per-layer UW | DETR (ECCV 2020) auxiliary decoding losses; Deeply-Supervised Nets (Lee et al., AISTATS 2015) | Faster convergence; any layer can be the output (`drop_last_decoder_layers`) | Shared head forces all layers into one output space; UW re-weights layers implicitly |
| Per-layer heads | Deformable DETR (two-stage/refine variants use per-layer heads) | Specialisation per layer | More parameters; layer drop less clean |
| Fixed layer weights (e.g. increasing with depth) | Common in DETR variants | Predictable | Hand-tuned |
| Iterative refinement with detached boxes | Deformable DETR; DINO "look forward twice" (Zhang et al., ICLR 2023) | Deeper layers sample at better positions | Architectural (see `../fusion_decoder/`, F-13) |

### Likely motivation (inference)
Standard DETR practice; the shared head and `drop_last_decoder_layers` support cutting layers for latency on device without retraining heads.

### Verdict
- **GT (offline):** **keep**, but re-examine together with iterative refinement (F-13): with refinement, deep supervision becomes more valuable because each layer's box changes the next layer's sampling.
- **1v5r (online):** **keep.** The shared head is what makes layer dropping export-friendly.

### Improvement options
1. **Log per-layer effective UW weights** (both): `w_tilde / (c e^{2s})` per layer. Cost: none (log-sigmas are already logged, `UW/:206`). Hypothesis check: whether layer 0 is effectively down-weighted.
2. **Ablate per-layer UW vs one shared log-sigma across layers** (both). Hypothesis: shared sigma keeps the DETR intent "every layer counts equally". Cost: subloss config change. Experiment: final-layer mAP and per-layer error curve.

### How to observe it in the workbench
The decoder-evolution view (per-layer boxes) shows what each layer predicts; the per-layer loss values are in training logs, not in the workbench.

### Ask an assistant
- "Using docs/design_study/training/README.md#dc-t-08-deep-supervision-with-a-shared-head and XT/losses/multi_task/uncertainty_weighted_task_loss.py:176-200, add a logged metric 'effective weight' per subloss and write a short analysis script for the training log that plots it per decoder layer."

---

## DC-T-09: Denoising design

**Code:** `SD/denoising.py:200-304` (targets and noise), `:320-363` (padding), `:365-459` (attention mask), `SD/fusion_head_loss.py:1162-1196` (DN loss), `SD/task.py:617-637` (F-02) · **Config:** `DenoisingParams` (both: `enabled=True, num_noise_groups=10, noise_scale=1.0, noise_trans=0.0, large_displacement_threshold=0.7`, `TC/:436-442`), `dn_class_average_factor` (configured 0.22, `TC/:499`; not forwarded, actual 1.0, F-02), `dn_loss_weight` (1.0)

### What is implemented
For each GT box, `G = 10` copies. Only the centre is noised, inside the axis-aligned hull of the rotated box:

$$ u \sim \mathcal{U}[-1,1]^3,\quad c' = c + u \odot \tfrac{1}{2}[e_x, e_y, h],\quad \text{label} = \begin{cases}\text{GT class} & \max_d |u_d| \le 0.7 \\ \text{background} & \text{otherwise}\end{cases} $$

$$ P(\text{positive}) = 0.7^3 = 0.343 \quad (\text{F-30, derivation}) $$

- DN query content is zero; it only knows its noisy position. Dimensions, yaw and class are not injected.
- Positive DN queries get class + full regression (target: the source GT box); negative DN queries get an all-zero class target, no position/size/yaw loss, but **motion L1** towards the source GT's motion (F-49).
- Normaliser: `max(1, #positive DN)` while the class sum runs over all valid DN queries (positives and ~1.9x as many negatives).
- Attention: DN groups see themselves, all clean queries and memory; clean queries cannot see DN (`SD/denoising.py:415-438`). Padded DN rows are fully masked, so their softmax is NaN and later hidden by `nan_to_num` (F-18).
- DN loss ignores `batch_mask` and `sample_weights` (F-23).
- 1v5r: DN GT is the radar-dropout-filtered GT (`SD/head.py:561-566`).

DN block size (derivation): `P = 10 x max_b N_b`; for a frame with 100 objects that is 1000 DN tokens, comparable to GT's 1152 main tokens and twice 1v5r's 480.

### Options
| Option | Used by (papers/systems) | Pros | Cons |
|---|---|---|---|
| **Implemented:** centre-only noise, per-axis threshold incl. z, many groups | DN-DETR (Li et al., CVPR 2022) idea; group count from DINO-style setups | Stabilises matching early; trains rejection of off-centre queries | 66% negatives; negatives are inside the object (all `|u| <= 1`); z counts equally (F-30); no size/yaw/class noise |
| Box + label noise (positives only) | DN-DETR (CVPR 2022): box scale noise and label flipping | Trains refinement of size and class | Needs content injection (label embedding) |
| Contrastive DN with two noise scales (positive inner, negative outer ring) | DINO (Zhang et al., ICLR 2023) | Negatives are genuinely "near but wrong", teaching duplicate rejection | Slightly more queries |
| Temporal instance denoising | Sparse4D v3 (Lin et al., arXiv 2023) | Trains temporal propagation of noisy instances | Interacts with memory design |
| BEV-only threshold (exclude z) | - | Restores ~49% positives (`0.7^2`) | Ignores vertical errors |

### Likely motivation (inference)
A DN-DETR-style auxiliary for faster, more stable convergence with a large query set, implemented position-only because the decoder's query content is initialised to zero (`SD/fusion_head.py:976`), so there was no natural slot for label or size noise. The 0.22 class average factor was evidently meant to boost the DN classification term about 4.5x relative to the number of positives; it is not applied (F-02), but UW absorbs constant factors at equilibrium (DC-T-10), so the practical effect is mostly transient.

### Verdict
- **GT (offline):** **change.** Move to a DINO-style contrastive scheme: positives with `max |u| <= lambda_1` on x/y, negatives sampled in a ring `lambda_1 < |u| <= lambda_2` with `lambda_2 > 1` so negatives lie *outside* the object (near-duplicates of neighbours), noise sizes and yaw for positives, and drop z from the threshold. Fix F-49 (mask motion by positives) and F-23.
- **1v5r (online):** **change** in the same direction; DN is training-only, so export is unaffected. Because 1v5r has only 480 main tokens, consider G = 5 to keep the DN block from dominating self-attention cost and BN statistics (F-18).

### Improvement options
1. **F-49 fix: `motion_masks &= positive`** (both). Hypothesis: motion heads no longer pulled towards the GT motion by background queries; small mAVE gain. Cost: 1 line at `SD/fusion_head_loss.py:1187-1189`. Risk: none.
2. **Contrastive DN with ring negatives, BEV-only threshold, size/yaw noise** (both). Hypothesis: better duplicate suppression (D-1, D-2 in `07` §6.3) and better size/yaw refinement. Cost: small to medium in `SD/denoising.py:276-304`. Experiment: duplicate rate (pairs of decoded boxes with BEV centre distance < 1 m and same class), mASE/mAOE, with G in {5, 10}.
3. **F-02 + F-23 fixes** (both). Cost: 1 line + masking. Effect hypothesis: small after UW adaptation; measure the DN cls log-sigma trajectory.

### How to observe it in the workbench
DN queries exist only in training forward passes; the inference-oriented capture does not see them. Not observable yet: DN predictions, labels, and losses. A training-step capture of `DenoisingOutputs` (`SD/head.py:607-610`) would be needed.

### Ask an assistant
- "Using docs/design_study/training/README.md#dc-t-09-denoising-design and SD/denoising.py:250-304, implement DINO-style contrastive noise with parameters (lambda_1, lambda_2) for x/y only, optional size/yaw noise for positives, and a statistical test that checks the positive fraction."

---

## DC-T-10: Uncertainty-weighted multi-task loss

**Code:** `UW/:69-306` (`UncertaintyWeightedTaskLoss`), `UW/:196-200` (formula), `UW/:280-306` (normalisation), `SD/task.py:833-913` (`subloss_configs`), `TR/:283-296` (construction), `TR/:326-341` (log-sigmas in the optimiser) · **Config:** `loss_aggregation="uncertainty_weighted"`, `normalize_post_uw_subloss_weights=True` (both, `RT/:1610-1611`, `R1/:520-521`), `uw_fusion_head_loss_weight` (1.5 both), `uw_camera_head_loss_weight` (0.5 default), task `loss_weight` (GT 1.0 / 1v5r 42.0 (R1), 1.0 (S1))

### What is implemented
For each emitted subloss `L_i` (scalar, non-negative):

$$ \mathcal{L} = \sum_i w_{task}\,\tilde w_i \left( \frac{L_i}{c_i\,e^{2 s_i} + 10^{-10}} + s_i \right),\qquad c_i = \begin{cases}1 & \text{classification}\\ 2 & \text{regression}\end{cases},\qquad \tilde w_i = \frac{\omega_i}{\sum_{j \in \text{configured}} \omega_j} $$

(Kendall et al., "Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics", CVPR 2018.) Log-sigmas `s_i` are learnable scalars initialised at 0 and optimised by the same AdamW with weight decay 0.01 (F-27).

Equilibrium (derivation): `dL/ds_i = 0` at `e^{2 s_i} = 2 L_i / c_i`, where

$$ \frac{\partial \mathcal{L}}{\partial \theta} = \sum_i \frac{w_{task}\tilde w_i}{2 L_i} \frac{\partial L_i}{\partial \theta} = \sum_i \frac{w_{task}\tilde w_i}{2}\,\frac{\partial \log L_i}{\partial \theta}, $$

i.e. at equilibrium UW optimises a weighted **sum of log-losses**. Consequences:
- Constant factors **inside** a subloss (the 2.0 class weight, the missing 0.22 of F-02, `dn_loss_weight`) cancel at equilibrium; only the relative weights of terms inside one subloss survive (e.g. x vs size vs motion inside `loss_bbox`).
- A subloss whose value is often 0 (no matches; clamp-at-1 normalisers) has `dL/ds = w(1 - 0) > 0` pushing `s` down without bound while it is zero (derivation; mitigated by weight decay, F-27).

UW mass per consumer (derivation from `SD/task.py:833-913`):

| | GT | 1v5r |
|---|---|---|
| Configured | fusion `4 x 5 x 1.5 = 30` + radar `7 x 1 = 7` = 37 | fusion 30 + camera `1 x 5 x 0.5 = 2.5` + radar 7 = 39.5 |
| `tilde w` fusion / camera / radar | 0.0405 / - / 0.027 | 0.038 / 0.0127 / 0.0253 |
| Emitted | 16 fusion (no `loss_proj`, no radar) | 16 fusion + 5 camera + 7 radar |
| Realised mass | `16 x 0.0405 = 0.649` | `0.608 + 0.063 + 0.177 = 0.848` |
| x task weight | 1.0 | 42.0 (R1), 1.0 (S1); occupancy 12.2 in R1 |

Normalisation is per task, so it does **not** change the ratios between sublosses of the same task; it only fixes the absolute task mass. In GT, where only fusion sublosses are emitted, `uw_fusion_head_loss_weight = 1.5` is a pure global scale (F-36). With AdamW a global scale is almost irrelevant, except through gradient clipping (DC-T-17) and Adam's `eps = 1e-5`.

Weight decay on `s_i` (F-27), magnitude (derivation): decoupled decay moves `s` by `lr * wd * s = 1e-5 * s` per step at peak LR, while Adam moves `s` by up to about `lr = 1e-3` per step. The decay is a weak pull towards `sigma = 1`; its practical effect is small except for sublosses that are rarely emitted.

### Options
| Option | Used by (papers/systems) | Pros | Cons |
|---|---|---|---|
| **Implemented:** Kendall UW per subloss + per-task normalisation | Kendall et al. (CVPR 2018) | No manual tuning across ~30 sublosses; adapts over training | Optimises log-losses at equilibrium (small losses get large weight); per-layer sigma re-weights deep supervision; host sync per subloss (`UW/:181`) |
| Fixed hand weights | DETR family | Transparent, reproducible | Tuning effort per consumer |
| GradNorm | Chen et al., ICML 2018 | Balances gradient magnitudes on shared layers | Extra backward on a shared layer |
| Dynamic Weight Average | Liu et al., "End-to-End Multi-Task Learning with Attention", CVPR 2019 | Cheap, loss-rate based | Heuristic |
| Gradient surgery (PCGrad) | Yu et al., NeurIPS 2020 | Handles conflicting gradients (e.g. SD vs occupancy in R1) | Per-task backward passes |
| UW per task (not per subloss), fixed intra-task weights | Kendall et al. used per task | Intra-task balance stays as designed (class 2.0, DN 0.22) | Loses automatic intra-task balancing |

### Likely motivation (inference)
The release multi-task model (`R1/`, SD + occupancy) needs cross-task balancing; UW per subloss avoids tuning dozens of weights. Normalisation prevents tasks with many sublosses (SD has ~30) from dominating tasks with few ("so that tasks with many sublosses do not dominate", `UW/:117`). The GT model inherited the mechanism through the release config chain (`GT/model.py:241` -> `SDT/:232` -> `RT/`).

### Verdict
- **GT (offline):** **revisit.** GT is single-task; per-subloss UW mainly turns the design's intra-loss weights into log-loss weighting and makes F-02 and the 2.0 class weight nearly irrelevant. Try **fixed weights** (or UW with one sigma per loss type shared across layers) and judge on manual-label metrics. Exclude log-sigmas from weight decay (F-27). Remove the dead radar mass (7 of 37) so that `tilde w` reflects emitted sublosses.
- **1v5r (online):** **revisit.** UW is reasonable for SD vs occupancy, but per-layer, per-subloss sigmas inside SD have the same side effects. Prefer UW per task (or per head) with fixed intra-task weights; check whether the 42/12.2 task weights act as intended given clipping (DC-T-17).

### Improvement options
1. **No weight decay for log-sigmas, norms, biases** (both; F-27). Cost: param groups in `TR/:326-341`. Risk: low. Experiment: log-sigma trajectories; final metrics.
2. **One sigma per loss type (cls, bbox, dn_cls, dn_bbox), shared across layers** (both). Hypothesis: deep supervision weighting back to "equal per layer", intra-loss design factors restored in relative terms. Cost: subloss naming change in `SD/task.py:833-913` and loss emission. Experiment: per-layer error curve, final mAP.
3. **Batch the non-negativity check** (both, PERF): one `torch.stack(sublosses).min()` check every N steps instead of `.item()` per subloss (`UW/:181`). Cost: trivial.
4. **Fix F-22** so quality/halting losses can be enabled (enabler for DC-T-06 option 2).

### How to observe it in the workbench
Not in the workbench; log-sigmas and `weighted_loss_no_reg` per subloss are logged by the training loop (`UW/:202-206,231-240`). Recommended: export these logs next to captured checkpoints so experiments can be compared on loss balance.

### Ask an assistant
- "Using docs/design_study/training/README.md#dc-t-10-uncertainty-weighted-multi-task-loss and XT/losses/multi_task/uncertainty_weighted_task_loss.py, derive the equilibrium effective weights for the GT subloss set from a training log and report which sublosses dominate the gradient; then propose a fixed-weight configuration that reproduces the same relative weights at step 0."

---

## DC-T-11: Auxiliary camera focal heads

**Code:** `SD/head.py:402-420` (heads run on backbone features, not in inference), `SD/camera_head_loss.py:38-77` (cost), `:162-261` (forward), `:378-450` (`_compute_losses`), `SD/loss.py:128-144` · **Config:** `enabled_focal_heads` (GT False / 1v5r True), `FocalHeadLossConfig` (1v5r: `class_loss_weight=2, bbox_l1_loss_weight=5, bbox_giou_loss_weight=2, center_loss_weight=10, bbox_l1_cost_weight=0, center_cost_weight=0`, `TC/:502-511`), `uw_camera_head_loss_weight` (0.5)

### What is implemented
A StreamPETR-style 2D focal head per camera on the backbone feature map (1v5r: one FC1 head). Each feature-map location predicts class logits, a 2D box `(cx, cy, w, h)`, a 2D centre and a centerness logit. Hungarian matching per image with cost `2 x focal + 2 x (-GIoU)` (L1 and centre cost weights set to 0). Losses: focal (`alpha 0.5, gamma 2`, hard-coded at `SD/camera_head_loss.py:429`), L1 x5, GIoU x2, centre L1 x10, Gaussian-focal centerness; 2D ignore boxes from occluded/invalid 3D boxes (DC-T-01) relax the loss. Five sublosses with `post_uw_weight 0.5` each. The heads run only outside `ModuleState.INFERENCE` (`SD/head.py:403`) and do not feed the fusion decoder: purely auxiliary supervision of the camera encoder.

### Options
| Option | Used by (papers/systems) | Pros | Cons |
|---|---|---|---|
| **Implemented:** 2D focal aux head, training only | StreamPETR (ICCV 2023), Focal-PETR (Wang et al., arXiv 2022) | Dense 2D signal for the camera backbone; zero inference cost | Encoder learns 2D, not depth; extra matching per camera |
| 2D proposals initialise 3D queries | Far3D (Jiang et al., AAAI 2024); MV2D (Wang et al., ICCV 2023) | Recall for far objects | Inference cost; QNN graph change |
| Perspective (3D-in-image) supervision | BEVFormer v2 (Yang et al., CVPR 2023) | Supervises depth in the image branch | More complex heads |
| Depth supervision from lidar | BEVDepth (Li et al., AAAI 2023) | Direct geometric signal for camera features | Needs lidar at training (available for GT) |

### Likely motivation (inference)
The small camera backbone (YOLOv4-tiny-class) benefits from dense 2D supervision; StreamPETR reported gains from this auxiliary. For 1v5r the camera is the only semantic sensor, so a strong camera encoder matters most.

### Verdict
- **GT (offline):** **revisit.** The heads are off in GT while the camera GT is built anyway (F-17b). GT has lidar, so the better aux for its camera branch is lidar-projected **depth** supervision (BEVDepth-style) or the 2D focal head; both are training-only. Worth one ablation, since camera evidence matters for far range and classification.
- **1v5r (online):** **keep.** Zero inference cost; consider adding lidar-depth supervision where lidar exists in the training data (inference: the 1v5r datasets may not carry lidar; not traced).

### Improvement options
1. **Enable the focal heads in GT** (config only, `GT/model.py:299`). Hypothesis: better camera features, small gain for far-range classes. Cost: training compute (5 cameras). Experiment: per-class PR-AUC beyond 80 m.
2. **Make focal alpha/gamma configurable** (`SD/camera_head_loss.py:429`). Cost: trivial.

### How to observe it in the workbench
Camera head outputs are not produced in inference mode, so not observable in inference captures. Training-time image writer exists (`TC/:255-263`, frequency 20,000) but is disabled for 1v5r (`R1/:366`).

### Ask an assistant
- "Using docs/design_study/training/README.md#dc-t-11-auxiliary-camera-focal-heads and SD/camera_head_loss.py, list what would be needed to add lidar-projected depth supervision to the camera branch of the GT model as a training-only loss, including where the projection code already exists."

---

## DC-T-12: Auxiliary radar BEV head and radar queries

**Code:** `SD/head.py:218-239` (build), `:241-320` (`_extract_radar_queries`), `:423-498` (`_process_radar_inputs`), `SD/loss.py:146-152` (loss), `B3L/:42-200` (`BevBox3dLoss`) · **Config:** `enabled_radar_head` (GT False / 1v5r True), `radar_head_grid_downsample_factor=2` (`TC/:295`), `min_l1_distance_meters=8.0` (`TC/:404`), `num_radar_queries=32`, `radar_query_score_threshold=0.01`, radar UW weights 1.0 x 7

### What is implemented
A CenterPoint-style dense BEV head on the radar feature map (2 m cells, about `128 x 48`) with focal objectness, class CE, centre/front-point offsets, z, width, height (7 sublosses, `B3L/:29-40`). Its decoded peaks (heatmap NMS, 9x9 kernel = 8 m) give up to 32 radar proposals whose centres become **reference points of 32 extra queries** (no gradient through the proposals, `SD/head.py:459-460`), prepended before the learned queries; below-threshold proposals are set to the origin (`:297-300`). At inference the head output is suppressed and only the proposals are forwarded (`:487-490`).

Dropout interaction: the guard `radar_is_dropped = radar_dropout.all()` (`SD/head.py:446`) skips the head only when **every** sample dropped radar. In training, `ModalityDropout` always keeps at least one sample (`values != values.min()`, `SD/head.py:930`), so the guard never fires; the head runs on zeroed features for the dropped samples, and `BevBox3dLoss` is computed against the full BEV GT for them, with no dropout or sample-weight mask (`SD/loss.py:146-152`; `B3L/:100-160`) (candidate finding C1).

### Options
| Option | Used by (papers/systems) | Pros | Cons |
|---|---|---|---|
| **Implemented:** dense radar BEV aux head feeding top-k query proposals | CenterPoint (Yin et al., CVPR 2021) head; proposal-initialised queries as in TransFusion (Bai et al., CVPR 2022) and Far3D (AAAI 2024) | Data-dependent queries where radar sees objects; dense aux signal for the radar encoder | Extra HTP cost (MaxPool/compare; the 2 m grid was chosen to reduce it, `TC/:289-294`); zero-feature supervision on dropout |
| Learned queries only | StreamPETR | Simplest graph | Recall depends on static query coverage |
| Proposals from fused BEV | TransFusion (CVPR 2022) | Better proposals | Needs a dense fused BEV (expensive on device) |
| ROI-pooled radar content for proposals | `radar_query_roi_pooling` option (off) | Queries start with evidence, not zero content | More ops |

### Likely motivation (inference)
On-device, the decoder query budget is small (256 learned); radar proposals give a cheap, data-dependent prior for far and fast objects. The grid factor and NMS radius are explicit HTP-cost choices (`TC/:289-294,400-404`).

### Verdict
- **GT (offline):** **n/a** (no radar). For radar-augmented GT variants (`get_run_config_loomy_temporal_5v5r1l_gt`, `GT/model.py:470-488`) the lidar BEV is the natural proposal source (ROADMAP P1-1).
- **1v5r (online):** **keep**, **fix the dropout interaction**: mask the radar-head loss per sample with `~radar_dropout` and zero (or mark invalid) the proposals of dropped samples. Otherwise the radar head is trained to output dataset priors from zero input, and dropped samples receive 32 queries placed at those prior peaks.

### Improvement options
1. **Per-sample radar-head loss mask on dropout** (1v5r). Hypothesis: cleaner radar head, less confusion between "radar absent" and "radar sees nothing". Cost: pass `radar_dropout` into the loss; mask `trainable_region_mask` per sample. Risk: low. Experiment: radar-head objectness AP on non-dropped frames; fused detection on the radar-dropout evaluation variants (`R1/:964-1034`).
2. **ROI-pooled radar content** for proposals (1v5r). Hypothesis: faster convergence of radar queries. Cost: QNN ops; latency measurement required.

### How to observe it in the workbench
Radar proposals (reference points of the first 32 queries) are visible as query positions if the capture includes the reference points (tracer covers sampling locations, `12` §9.2). The radar head heatmap is not captured in inference mode (suppressed, `SD/head.py:489-490`).

### Ask an assistant
- "Using docs/design_study/training/README.md#dc-t-12-auxiliary-radar-bev-head-and-radar-queries, SD/head.py:423-498 and SD/loss.py:146-152, implement a per-sample radar-dropout mask for `BevBox3dLoss` and invalidate radar proposals for dropped samples; add a test with batch size 2 where one sample drops radar."

---

## DC-T-13: Modality dropout

**Code:** `SD/head.py:829-946` (`ModalityDropout`), `:558-566` (call and FOV GT filter), `SD/loss.py:86-94` · **Config:** `probability` (0.1 both), `steady_dropout_iterations` (11 both, `TC/:444`), `droppable_modality_indices` (GT None = camera or lidar / 1v5r `(1,)` = radar only), `filter_gt_to_camera_fov_on_radar_dropout` (GT False / 1v5r True)

### What is implemented
Every `steady_dropout_iterations = 11` steps a new pattern is drawn: each sample drops with probability 0.1, except the sample with the minimum random value, which always keeps all modalities (`SD/head.py:929-930`); one droppable modality is chosen at random for all dropping samples (`:934-937`). The pattern is then held for 11 steps. Dropped features are replaced by zeros (`SD/head.py:440-441` for radar). Expected fraction of dropped samples per step (derivation): `0.1 x (B-1)/B`, i.e. 8.3% for GT (B=6), 9.4% for 1v5r (B=16).

Holding for 11 steps (with 10-frame training sequences, DC-T-14) means a dropped sample stays dropped through roughly one whole training sequence (inference: intended to emulate a sensor outage that persists over time, so the temporal memory learns to cope).

### Options
| Option | Used by (papers/systems) | Pros | Cons |
|---|---|---|---|
| **Implemented:** whole-modality zeroing, per-sample, held for 11 steps | ModDrop (Neverova et al., TPAMI 2016); robustness studies for fusion (Yu et al., "Benchmarking the Robustness of LiDAR-Camera Fusion for 3D Object Detection", NeurIPS 2022 Datasets and Benchmarks) | Robust to sensor outage; cheap | "Zero" is ambiguous with "nothing there"; per-camera and partial-FOV failures not covered |
| Per-sensor / per-camera dropout | MetaBEV (Ge et al., ICCV 2023) sensor-failure training | Matches real failures (one radar, one camera) | More combinations |
| Learned "missing" token instead of zeros | - | Unambiguous absence signal | Export: extra constant per sensor |
| Fixed radar variants (subset of radars) | `FixedRadarDropoutConfig(FC1_MRR_CRF_CRR)` in R1 (`R1/:897-915`), `RandomRadarDropoutConfig` prepared but commented out | Matches deployed sensor sets | Not random in training today |

### Likely motivation (inference)
Graceful degradation under sensor loss is a deployment requirement for 1v5r (radar-only droppable, so the camera path is never removed); for GT it regularises reliance on lidar.

### Verdict
- **GT (offline):** **keep**, extend to per-camera dropout (an offline labeller should not collapse when one camera is missing in a recording).
- **1v5r (online):** **keep**, but fix the GT handling (DC-T-01: ignore instead of delete) and the radar-head loss (DC-T-12). Consider enabling the prepared `RandomRadarDropoutConfig` per radar (`R1/:909-912`) so partial radar loss is trained, not only total radar loss.

### Improvement options
1. **Ignore-instead-of-delete on radar dropout** (1v5r; DC-T-01 option 1).
2. **Per-radar random dropout** (1v5r). Hypothesis: better robustness on the evaluation variants `FC1_CRR`, `FC1_MRR` etc. (`R1/:997-1034`). Cost: config. Experiment: metrics on each variant.
3. **Per-camera dropout** (GT). Cost: small (dropout flag per camera feature map).

### How to observe it in the workbench
Dropout is training-only, except permanent drops in inference (`drop_*_in_inference`). Evaluation variants with fixed radar dropout can be compared run-to-run in the experiment-comparison view.

### Ask an assistant
- "Using docs/design_study/training/README.md#dc-t-13-modality-dropout and SD/head.py:892-946, extend `ModalityDropout` with per-camera flags that keep the steady-iteration behaviour, and write a test checking that at least one sample keeps all sensors."

---

## DC-T-14: Temporal training without BPTT

**Code:** `SD/memory_manager.py:489-496` (detach on write), `XT/training/temporal_training_module.py:186-193,244-269`, `TR/:466-490` (masked reset) · **Config:** `enable_temporal_training=True`, `update_every_n_steps=1`, `backprop_for_n_states=1` (both: `GT/model.py:396-399`, `R1/:569-571`), sequence length 10 (GT `GT/model.py:337`; release base `RT/:983-999`)

### What is implemented
Streaming training: each batch slot holds one sequence; each optimiser step processes the next frame of every slot and carries the memory state. The memory is detached when written, so no gradient flows through time, independent of `backprop_for_n_states` (F-28). Memory tokens at step `t` were produced by weights of step `t-1`, in training mode (dropout on). Sequences are 10 frames in training and full recordings in evaluation, so track ages above 10 are out of distribution (`06` §7). The first frame of each sequence starts from 256 (GT) / 192 (1v5r) identical zero tokens at the origin.

### Options
| Option | Used by (papers/systems) | Pros | Cons |
|---|---|---|---|
| **Implemented:** streaming, 1 frame per step, detached memory | StreamPETR (Wang et al., ICCV 2023): streaming video training with stop-gradient | Constant memory; matches online inference exactly | Model never learns to *write* good memory; short sequences; stale-weight memory |
| Truncated BPTT over k frames | Williams & Peng, Neural Computation 1990; MOTR (Zeng et al., ECCV 2022) trains clips with gradient through track queries | Learns propagation and identity | Memory x k; checkpointing needed |
| Clip-level training with longer sequences and curriculum | MOTR (ECCV 2022) increases clip length during training | Longer track ages seen in training | Data pipeline changes |
| Offline bidirectional / track-level refinement | Offboard 3D detection (Qi et al., CVPR 2021); DetZero (Ma et al., ICCV 2023) | Uses future frames (GT only) | Second stage |

### Likely motivation (inference)
Same training/inference state machine as on device; memory-light (GT already needs activation checkpointing, `GT/model.py:257-259`).

### Verdict
- **GT (offline):** **change.** GT has no causality constraint and is the main beneficiary of better temporal modelling. Enable real k-frame BPTT (k = 2-3) by not detaching inside the window, and train on longer sequences (20-30 frames) at least in a finetune stage. Combine with offline refinement (ROADMAP P1-4).
- **1v5r (online):** **revisit.** k = 2 BPTT is training-only and export-neutral; worth one experiment for identity persistence (FN-6, D-2 in `07`).

### Improvement options
1. **Make `backprop_for_n_states` effective** (both; F-28): detach only every k steps. Hypothesis: fewer ID switches and better coasting. Cost: memory x k; Lightning manual optimisation may be needed. Risk: training instability. Experiment: k in {1, 2, 3}; IDF1, AssA, fragmentation.
2. **Longer training sequences in a finetune stage** (both). Cost: config of the iterator. Experiment: track termination breakdown (explicit death vs eviction, F-32) by track age.

### How to observe it in the workbench
Memory state per frame can be dumped (`save_temporal_data`, `07` §1.3); track ages and ID continuity are observable in the tracking view. Not observable: gradient flow (training-only).

### Ask an assistant
- "Using docs/design_study/training/README.md#dc-t-14-temporal-training-without-bptt, SD/memory_manager.py:489-496 and XT/training/temporal_training_module.py:186-269, describe the minimal change that makes `backprop_for_n_states=k` keep the graph for k steps, and the memory cost for the GT configuration."

---

## DC-T-15: Label sources (manual vs auto) and label noise

**Code:** `GT/model.py:352-366` (custom split), `GT/data_filters.py:144-200` (`get_iterator_config_for_custom_split`), `MM/utils/sample_weights.py:57-93` (`inject_sample_weights`), `SD/fusion_head_loss.py:722-748` (sample-weight normalisation), `S1/:221-228` · **Config:** GT `manual_ratio=0.05` (train/pretrain only); 1v5r: single training dataset (R1 `0_25Hz:18`), `weight_loss_groups` (S1 `fence_scenes`, `split_hashes=[]`, weight 2.0, only with `use_weighted_loss=True`)

### What is implemented
- GT draws about 5% of training frames from manually labelled recordings and 95% from auto-labelled ones, by sampling probability (`GT/data_filters.py:150-160`); all frames get the same loss treatment (no sample weights, no noise model).
- Per-sample loss weights exist (`inject_sample_weights`), keyed by sequence-name groups. In S1 the only group (`fence_scenes`) has an empty hash list, so it is a no-op (candidate finding C4).
- Sample weights enter both the numerator and the normaliser (`weighted_num_matches = sum(s_b M_b)`, `SD/fusion_head_loss.py:729-730`), so only **relative** weights within a batch matter; a batch where every sample has weight 2 is unchanged (derivation). They are not applied to DN (F-23) nor to the radar head (`SD/loss.py:149`).

### Options
| Option | Used by (papers/systems) | Pros | Cons |
|---|---|---|---|
| **Implemented:** sampling ratio 5/95, equal loss treatment | - | Simple | Auto-label errors trained as truth; manual data under-used |
| Loss up-weighting of manual data (absolute, not batch-normalised) | Common in semi-supervised detection | Uses scarce trustworthy labels more | Overfitting to a small manual set |
| Soft / confidence-weighted pseudo labels | Soft Teacher (Xu et al., ICCV 2021); Unbiased Teacher (Liu et al., ICLR 2021) | Down-weights uncertain auto boxes | Needs per-box confidence |
| Small-loss selection / co-teaching | Co-teaching (Han et al., NeurIPS 2018) | Robust to label noise without metadata | Can drop hard true positives |
| Two-stage: pretrain on auto, finetune on manual | Offboard detection practice (Qi et al., CVPR 2021) | Clean final objective | Small manual set limits finetune |

### Likely motivation (inference)
Manual labels are scarce and are also the evaluation reference (`alliance_manual_labels`); 5% keeps the manual signal present without overfitting. The batch-normalised sample weights are designed as **relative** emphasis (scene groups), which is consistent with `LossWeightGroup` usage.

### Verdict
- **GT (offline):** **change.** The GT model *is* the auto-labeller of the next generation; training it 95% on its predecessors' labels without any noise handling risks propagating systematic errors (for example the large-vehicle length bias). Use per-box confidence weighting for auto labels where the labeller exports a score, and a manual-only finetune stage; evaluate both on manual labels.
- **1v5r (online):** **revisit.** Fix or remove the empty `fence_scenes` group; if scene emphasis is wanted, note that batch-normalisation makes it relative.

### Improvement options
1. **Manual-only finetune (1 epoch, low LR)** (GT). Hypothesis: better agreement with manual labels on the test split. Cost: config. Risk: overfit; use the evaluation protocol in ROADMAP with 3 seeds.
2. **Per-box auto-label confidence weights** (GT). Cost: data contract (needs score in the label stream) + loss weight per GT (extend `sample_weights` from per-sample to per-box). Experiment: label-acceptance rate.
3. **Unnormalised sample weights option** (both). Cost: small. Use only if absolute emphasis is intended.

### How to observe it in the workbench
Per-frame label source (manual vs auto) is in the sequence metadata; the workbench can split metrics by source if it reads it. Not observable yet: per-box label confidence.

### Ask an assistant
- "Using docs/design_study/training/README.md#dc-t-15-label-sources-manual-vs-auto-and-label-noise, SD/fusion_head_loss.py:722-748 and MM/utils/sample_weights.py, extend sample weights to per-box weights for matched GT and explain how the normalisers must change so that weights are absolute rather than batch-relative."

---

## DC-T-16: Optimiser, schedule and warmup

**Code:** `TR/:316-341` (`build_optimizer`), `TR/:386-398` (`build_lr_scheduler`, `interval="step"`), `LRS/:51-90` (linear + `CosineAnnealingWarmRestarts(T_0 = estimated_stepping_batches, T_mult = 4)`), `RT/:1557-1611`, `R1/:491-521` · **Config:** `learning_rate=1e-3`, `weight_decay=0.01`, warmup `start_factor=0.1` over `int(0.15 x train_epoch_length)` steps, cosine `min_lr_ratio=0.001` (all consumers); AdamW `eps=1e-5` (hard-coded; `optimizer_epsilon` ignored, F-38)

### What is implemented
AdamW (Loshchilov & Hutter, ICLR 2019) on all model parameters plus the UW log-sigmas in one group, so weight decay 0.01 applies to norms, biases, reference points, embeddings and log-sigmas (F-27). Schedule per optimiser step:

$$ \eta(t) = \begin{cases} \eta_0\left(0.1 + 0.9\,\frac{t}{w}\right) & t < w \\ \eta_{min} + \tfrac12(\eta_0 - \eta_{min})\left(1 + \cos\frac{\pi (t - w)}{S}\right) & t \ge w \end{cases},\quad \eta_{min} = 10^{-3}\eta_0,\ S = \text{estimated stepping batches} $$

Because the cosine period `S` spans all steps but starts at `w`, the final LR is slightly above `eta_min` (derivation; assumes `S = epochs x epoch_length`):

| Consumer | `w` | `w / S` | `eta(S) / eta_min` |
|---|---|---|---|
| GT | `0.15 x 650,000 / (16 W)` from the release config (F-04), vs GT epoch `600,000 / (6 W)` | about `0.0076` | about 1.1 |
| R1 (1v5r) | `0.15 x 610,466 / (16 W)` (consistent, `R1/:461-516`) | `0.15 / 8 = 0.019` | about 1.9 |
| S1 (1v5r) | `0.15 x 650,000 / (16 W)` from RT, vs S1 epoch `678,296 / (16 W)` (`SDT/:194-196`) | `0.144 / 5 = 0.029` | about 3.1 |

So F-04 matters mainly for GT: warmup is about 6% of one epoch (0.8% of training) instead of 15% of one epoch, at a per-GPU batch of 6 and LR 1e-3. For S1 the same pattern gives a negligible 4% mismatch (candidate note, not a finding). An optional Muon path exists (`TR/:345-384`) and is off.

### Options
| Option | Used by (papers/systems) | Pros | Cons |
|---|---|---|---|
| **Implemented:** AdamW, single group, linear warmup + cosine | AdamW (ICLR 2019); SGDR (Loshchilov & Hutter, ICLR 2017); warmup (Goyal et al., "Accurate, Large Minibatch SGD", 2017 technical report) | Standard; robust | Decay on norms/biases/log-sigmas/reference points; GT warmup mis-sized (F-04); one LR for backbone and head |
| Param groups: no decay for norms/biases/embeddings/log-sigmas | "Bag of Tricks for Image Classification" (He et al., CVPR 2019); DETR codebases | Removes F-27 side effects (reference points pulled to the range corner, `06` §10) | Slight config complexity |
| Lower backbone LR (x0.1) | DETR, Deformable DETR, PETR | Protects pretrained encoders | Needs per-module groups |
| EMA of weights | Mean Teacher (Tarvainen & Valpola, NeurIPS 2017); YOLO-family practice | Smoother final model; good for an offline labeller | Memory for a weight copy |
| Muon for matrices | Muon (Jordan et al., 2024, technical report) | Faster convergence reported for transformers | New; interaction with UW unknown |

### Likely motivation (inference)
One shared release recipe for all models in the family (`RT/:1590-1611`), copied into R1. The GT and S1 builders override the epoch length after the schedule is frozen, which caused F-04.

### Verdict
- **GT (offline):** **change.** Rebuild the scheduler from the GT epoch length (F-04, ROADMAP P0-4); add parameter groups without decay for norms, biases, reference points, embeddings and log-sigmas (F-27); consider a lower LR for the camera backbones and an EMA model for the final labeller.
- **1v5r (online):** **revisit.** Schedule is consistent in R1. Param groups and EMA are training-only; EMA weights must go through the same QAT/calibration path as today (inference).

### Improvement options
1. **Recompute `lr_scheduler_config` after epoch-length overrides** (GT, S1). Cost: config refactor (compute `total_iters` lazily from `trainer.train_epoch_length`). Risk: low. Experiment: P0 bundle; also log the LR curve.
2. **No-decay param groups** (both). Experiment: reference point spread (min distance between learned points, coverage of the BEV range) and final metrics.
3. **EMA (decay 0.9998) for evaluation and export** (GT first). Hypothesis: +stability of label quality across checkpoints. Cost: memory for one weight copy.

### How to observe it in the workbench
Learned reference points (`_reference_points`) are part of the checkpoint; the workbench can plot their BEV distribution per checkpoint (useful for F-27). LR curves are in training logs.

### Ask an assistant
- "Using docs/design_study/training/README.md#dc-t-16-optimiser-schedule-and-warmup and MM/modules/training.py:316-398, implement AdamW parameter groups that exclude norms, biases, `_reference_points`, embeddings and UW log-sigmas from weight decay, and print the group sizes for the GT model."

---

## DC-T-17: Precision, gradient clipping and NaN tolerance

**Code:** `RT/:1568,1579`, `R1/:471,482` (clip 1.0, `bf16-mixed`), `SD/fusion_head_loss.py:1049-1050` (loss in float32), `TR/:227` (TF32 matmul), `TR/:248-271` (NaN-gradient guard), `SD/fusion_head.py:1005-1006` and `SD/fusion_head_loss.py:749,836` (`nan_to_num`) · **Config:** `gradient_clip_val=1.0` (all; 0.5 only in the lidar-only SDT schedule, `SDT/:366`), `tolerated_nan_gradients_per_epoch=10` (all)

### What is implemented
- bf16 autocast for the network; predictions are cast to float32 before matching and losses.
- Gradient-norm clipping at 1.0 over all optimiser parameters, which includes the UW log-sigmas.
- After every backward, all gradients are concatenated and checked for non-finite values; parameters with non-finite gradients get `grad = None` (skipped by AdamW, including their decay); more than 10 such steps per epoch abort training (`TR/:255-268`). The check concatenates a copy of all gradients and synchronises once per step (PERF).
- `nan_to_num` on decoder outputs (training only) and on loss values hides NaNs from padded DN rows (F-18) and degenerate cases.

Clipping and task weights (inference, needs logs): the gradient of every SD subloss is scaled by `w_task x tilde w_i / (c e^{2s})`. With `w_task = 42` in R1, the total gradient norm is likely well above 1.0 for most steps, so clipping would be active nearly always. Then the absolute task weights (42 vs 12.2 for occupancy) still set the **direction** (relative shares) but not the step size, and the effective LR is governed by Adam's normalisation plus the clip factor (candidate C5).

### Options
| Option | Used by (papers/systems) | Pros | Cons |
|---|---|---|---|
| **Implemented:** bf16 + fp32 losses, clip 1.0, NaN skip, `nan_to_num` | Gradient clipping (Pascanu et al., ICML 2013); bf16 training (Kalamkar et al., "A Study of BFLOAT16 for Deep Learning Training", 2019) | Robust long runs; bf16 needs no loss scaling | NaNs masked rather than fixed; clip threshold not tied to loss scale |
| Adaptive clipping (per-parameter, AGC) | NFNets (Brock et al., ICML 2021) | Scale-free | Less common in detection |
| Fix NaN sources (no fully masked rows) instead of `nan_to_num` | - | Honest numerics; no hidden BN pollution | Requires DN padding change (keep a dummy key) |
| Log clip ratio and NaN-step counters | - | Makes the regime visible | None |

### Likely motivation (inference)
Robustness of long multi-node runs (a single NaN batch should not kill a 8-epoch job); the masked DN padding rows are a known NaN source that `nan_to_num` papers over.

### Verdict
- **GT (offline):** **keep**, **add monitoring**: log the pre-clip gradient norm and the number of NaN-skipped steps; fix the DN padding rows (let each padded row attend to itself) so `nan_to_num` can be removed from the training path (F-18).
- **1v5r (online):** **keep**, **add monitoring** of the clip ratio; if clipping is always active, the 42/12.2 task weights should be re-derived from gradient shares rather than loss magnitudes.

### Improvement options
1. **Log `grad_norm_before_clip` and `nan_skip_count`** (both). Cost: trivial. Required to evaluate C5.
2. **Remove NaN sources in DN masks** (both). Cost: small change in `SD/denoising.py:443-457` (unmask the diagonal for padded rows). Experiment: count of non-finite values before `nan_to_num` per step (should become 0).
3. **Cheaper NaN check** (both, PERF): `torch._foreach_norm` of grads and one `isfinite` on the stacked norms instead of a full concatenation.

### How to observe it in the workbench
Not observable in the workbench (training-only); requires training-log metrics.

### Ask an assistant
- "Using docs/design_study/training/README.md#dc-t-17-precision-gradient-clipping-and-nan-tolerance and SD/denoising.py:365-459, change the DN attention mask so padded rows attend only to themselves, and write a test that the decoder self-attention output contains no NaN for a batch with unequal GT counts."

---

## DC-T-18: Decoding and export: top-k without NMS

**Code:** `SD/fusion_head.py:127-178` (scores, `topk`), `:548-660` (`InferenceBoxDecoder`, `get_filtered_boxes`), `SD/head.py:208-213` (decoder from head params), `SD/metrics/access_functions.py:203-237` (detection metric uses `head.decoder`), `SD/task.py:303-313,940-980` (savers/publishers use task `max_num_detections`), `SD/sparse_detection_parameters.py` (`SparseDetectionHeadParams.__post_init__`, pool >= k) · **Config:** head `max_detections` (256 both, `TC/:454`), task `max_num_detections` (GT 300 / 1v5r 100), `eval_objectness_threshold` (5e-5), tracking `min_threshold` (0.3), tracker birth/low (0.35/0.25), `reorder_topk` (False)

### What is implemented
Score per token = `sigmoid(max_k z_k)` over all classes (GT) or over parent classes only (1v5r subclass mode, `SD/fusion_head.py:148-158`); `topk(256)` over all main tokens (learned, radar and memory mixed); no NMS, no score threshold in the graph (`:559-560`). Filtering by score and BEV range happens only downstream (`get_filtered_boxes`). The same ranking selects the memory tokens for the next frame (`SD/memory_manager.py:462-463`), so in GT the decoded set equals the propagated set (`07` §3).

Three decode sizes coexist:

| Path | GT | 1v5r | Evidence |
|---|---|---|---|
| Head / ONNX / QNN output (`SparseDetectionInferenceOutput`) | 256 | 256 | `SD/head.py:208-213,635-661` |
| Detection and tracking metrics (re-decode via `head.decoder`) | 256 | 256 | `SD/metrics/access_functions.py:228` |
| Savers and publishers re-decoding a full head output | 300 | 100 | `SD/task.py:309-310,952,963,975`; `GT/model.py:225`; `TC/:285` |

For GT the saver shows 44 boxes that are not propagated (F-01); for 1v5r the savers and visualisation publishers see only the top-100 of the 256 boxes the device emits (candidate C3). In 1v5r the pool is 480 tokens and `k = 256` exceeds the memory size 192, so the memory selection (top-192) and the decoded set differ: 64 decoded boxes per frame are not propagated (derivation; `SD/memory_manager.py:462-463` selects the top-`M` scores when no selection indices are passed). A track ID born on a token ranked 193-256 is visible in that frame's output and gone in the next (candidate C9).

### Options
| Option | Used by (papers/systems) | Pros | Cons |
|---|---|---|---|
| **Implemented:** fixed top-k, no NMS, thresholds downstream | DETR (ECCV 2020); StreamPETR (ICCV 2023) | Static shapes for QNN; no NMS op on HTP; same tensor for decode and memory | Duplicates must be suppressed by learning (`07` D-1..D-5); k caps recall (FN-1) |
| Top-k + light NMS / class-aware BEV NMS downstream (offline only) | CenterPoint (CVPR 2021) uses NMS; DeFCN (Wang et al., CVPR 2021) shows NMS-free can match | Removes residual duplicates for GT | Extra hyper-parameter; can remove true neighbours |
| Weighted boxes fusion over TTA / checkpoints (offline) | WBF (Solovyev et al., Image and Vision Computing 2021) | Better boxes for the labeller | Offline compute |
| In-graph score threshold | - | Fewer outputs to transmit | Dynamic shapes, not QNN-friendly |
| `reorder_topk` slot keeping | Implemented option | Stable slots for visualisation | No metric effect |

### Likely motivation (inference)
QNN/HTP needs static shapes and avoids data-dependent ops (comments at `SD/head.py:248-252` for the same reason in radar proposals; the `Gather` workaround at `SD/fusion_head.py:170-174`); thresholds stay outside the graph so that evaluation and tracking can choose them. 300 and 100 are separate task-level knobs that predate or bypass the head's 256 (inference).

### Verdict
- **GT (offline):** **change**: make all paths use one k (P0-2), measure saturation (frames with >= 256 GT in range), and consider k = 300-400 together with `M`, since GT is not export-bound (ONNX only). Add an offline duplicate filter (BEV NMS at a small radius) or WBF over TTA as a post-processing stage (ROADMAP P2-8), evaluated against manual labels.
- **1v5r (online):** **keep** NMS-free top-k (export constraint). **Fix consistency**: set task `max_num_detections = 256` so savers and visualisation show what the device emits, or document the 100-box view as intentional.

### Improvement options
1. **Single source of truth for k** (both). Cost: config (derive task `max_num_detections` from head `max_detections`). Risk: changes saved prediction files. Experiment: none needed; check equality of torch metric and saver outputs.
2. **Offline duplicate suppression for GT** (GT). Hypothesis: fewer duplicate labels (D-2) at negligible recall loss. Cost: post-processing in the workspace. Experiment: duplicate rate and F1 on manual labels.
3. **Saturation study** (both). Count frames where the 256th score exceeds the tracking threshold 0.3; if rare, k is not binding.

### How to observe it in the workbench
Fully observable: the 256 decoded boxes per frame, scores and track IDs. The workbench can re-decode raw outputs with any k to compare 100/256/300 on the same frames (`11` F-01 test).

### Ask an assistant
- "Using docs/design_study/training/README.md#dc-t-18-decoding-and-export-top-k-without-nms, SD/task.py:303-313,940-980 and SD/head.py:208-213, list every place where a decode size is set for the 1v5r and GT configs and propose a single config field that drives all of them."

---

## Candidate findings (new, not yet in `11_findings.md`)

No F-numbers assigned; take the next free IDs from `11_findings.md` when confirming.

| # | Cat | Finding | Evidence | Status |
|---|---|---|---|---|
| C1 → F-56, F-62 | BUG | In training the radar BEV head runs on zeroed features for radar-dropped samples and its loss is computed against full BEV GT for them. The guard `radar_dropout.all()` never fires in training because `ModalityDropout` always keeps one sample. Radar proposals for dropped samples are derived from zero features. 1v5r only | `SD/head.py:440-451,929-930`; `SD/loss.py:146-152`; `B3L/:100-160` | Confirmed (code); impact hypothesis |
| C2 → F-64 | ARCH | Radar-dropout FOV filtering deletes out-of-FOV GT (not ignore). Held for 11 steps with temporal memory, so tracks of radar-only objects become hard negatives during simulated outages. 1v5r only | `SD/head.py:795-826,561-566`; `SD/loss.py:86-94`; `TC/:444` | Confirmed (code); impact hypothesis |
| C3 → F-67 | CFG | 1v5r analogue of F-01: head/QNN emits 256 boxes, while task-level savers/publishers re-decode top-100 (`TC/:285`). Also corrects `12` §3.1: the detection metric uses `head.decoder` (256), not the task-level 300 | `SD/task.py:309-310,952-975`; `SD/metrics/access_functions.py:228`; `SD/head.py:208-213` | Confirmed (code) |
| C4 → F-71 | CFG | `use_weighted_loss=True` in S1 adds a `fence_scenes` group with `split_hashes=[]`: a no-op. Sample weights are batch-normalised, so uniform emphasis cancels | `S1/:221-228`; `MM/utils/sample_weights.py:76-93`; `SD/fusion_head_loss.py:729-748` | Confirmed (code) |
| C5 → F-83 | CFG | R1 task weight 42 scales every SD gradient (and the UW regulariser); with `gradient_clip_val=1.0` over all params (incl. log-sigmas), clipping is likely active most steps, making absolute task weights act only through relative gradient shares | `R1/:349,382,471`; `UW/:196-200` | Hypothesis (needs grad-norm logs) |
| C6 → F-84 | PERF | Extra host syncs per step beyond F-17b: `box_sizes = ...tolist()` and CPU `end_indices` in matching; NaN guard concatenates all gradients every step | `SD/fusion_head_loss.py:335`; `HM/:213-216`; `TR/:255-256` | Confirmed (code) |
| C7 → F-85 | CFG | Ignore r-tolerance is 15% of range in both consumers: at 192 m an ignore box silences unmatched predictions over a 57.6 m radial strip; designed for camera-only depth, applied to the lidar GT model | `SD/fusion_head_loss.py:192,604-607` | Confirmed (code); impact hypothesis |
| C8 → F-04 | CFG | S1 freezes its warmup from the release epoch length (650k frames) before overriding its own (678,296); about 4% mismatch, negligible but the same pattern as F-04 | `RT/:1557-1607`; `SDT/:194-196` | Confirmed (code), low impact |
| C9 → F-61 | ARCH | 1v5r decodes top-256 but propagates only the top-192 tokens (`M=192`), so up to 64 decoded boxes per frame are never propagated; IDs born on them flicker for one frame. In GT `k = M = 256`, so this does not occur | `TC/:454`; `R1/:359`; `SD/memory_manager.py:462-463` | Confirmed (code); impact hypothesis |

## Corrections to existing docs

| Doc | Claim | Correction | Evidence |
|---|---|---|---|
| `12` §3.1 | Detection metric "pool is the task-level `max_num_detections=300`" | The detection metric re-decodes through `head.decoder`, built with head `max_detections=256`; 300 applies only to savers/publishers | `SD/metrics/access_functions.py:228`; `SD/head.py:208-213`; `SD/task.py:303-313` |
| `06` §1.1 | Converter called "with only the ghost-box filter" | Still true, but the converter now also builds a supervision ignore mask from source labels (`SD/data_converter.py:108-111`) and, when radar is present, a BEV GT whose mask is a no-op for the fusion GT (`SD/gt_builder.py:268`) | `SD/data_converter.py:102-150` |
| `06` §6 | Realised fusion mass 0.649 implies weight loss | Normalisation is per task, so intra-task ratios are unchanged; in GT the 0.649 is a global scale, which AdamW largely ignores except through clipping and `eps` | `UW/:280-306` |

## Ranked improvement opportunities (training area)

| Rank | Opportunity | Consumers | Decisions | Cost | Expected effect (hypothesis) |
|---|---|---|---|---|---|
| 1 | Quality-aware classification (varifocal with the existing range-aware centerness target) | both | DC-T-06 | small, training only | Better ranking at fixed top-k, calibrated scores for track birth and GT acceptance |
| 2 | Contrastive DN (ring negatives outside the box, BEV-only threshold, size/yaw noise) + F-49/F-02/F-23 fixes | both | DC-T-09 | small | Fewer duplicates, better size/yaw, correct motion supervision |
| 3 | Training-only one-to-many / group assignment | both | DC-T-03 | medium (training memory) | More positives, faster convergence, higher recall at unchanged inference |
| 4 | Real k-frame BPTT and longer sequences (GT first) | GT, then 1v5r | DC-T-14 | medium | Fewer ID switches, better coasting and identity persistence |
| 5 | Radar-dropout handling: ignore-not-delete GT, mask radar-head loss and proposals | 1v5r | DC-T-01, DC-T-12, DC-T-13 | small | Fewer track deaths and a cleaner radar head under sensor outage |
| 6 | Optimiser hygiene: rebuilt schedule (F-04), no-decay groups (F-27), EMA | GT, then both | DC-T-16 | small | Stability; reference-point coverage |
| 7 | Loss weighting: shared sigma per loss type, fixed weights for GT | both | DC-T-10, DC-T-08 | small | Restores designed intra-loss and per-layer weighting |
| 8 | Consumer-specific ignore tolerance, F-24 fix | both | DC-T-02 | small | Fewer long-range FPs in GT |
| 9 | Corner / BEV-IoU aux loss, range-aware position term | both | DC-T-07 | small | Better size/yaw for large vehicles, near-range accuracy |
| 10 | Single decode size, offline duplicate filter for GT | both | DC-T-18 | config / post-processing | Consistent evaluation; fewer duplicate labels |

## References (title, venue, year)

- Carion et al., "End-to-End Object Detection with Transformers", ECCV 2020.
- Zhu et al., "Deformable DETR: Deformable Transformers for End-to-End Object Detection", ICLR 2021.
- Li et al., "DN-DETR: Accelerate DETR Training by Introducing Query DeNoising", CVPR 2022.
- Zhang et al., "DINO: DETR with Improved DeNoising Anchor Boxes for End-to-End Object Detection", ICLR 2023.
- Jia et al., "DETRs with Hybrid Matching", CVPR 2023.
- Chen et al., "Group DETR: Fast DETR Training with Group-Wise One-to-Many Assignment", ICCV 2023.
- Zong et al., "DETRs with Collaborative Hybrid Assignments Training", ICCV 2023.
- Zhao et al., "MS-DETR: Efficient DETR Training with Mixed Supervision", CVPR 2024.
- Liu et al., "Detection Transformer with Stable Matching", ICCV 2023.
- Pu et al., "Rank-DETR for High Quality Object Detection", NeurIPS 2023.
- Zhao et al., "DETRs Beat YOLOs on Real-time Object Detection" (RT-DETR), CVPR 2024.
- Ge et al., "OTA: Optimal Transport Assignment for Object Detection", CVPR 2021.
- Bertsekas, "The auction algorithm: A distributed relaxation method for the assignment problem", Annals of Operations Research, 1988.
- Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017.
- Zhang et al., "VarifocalNet: An IoU-aware Dense Object Detector", CVPR 2021.
- Li et al., "Generalized Focal Loss: Learning Qualified and Distributed Bounding Boxes for Dense Object Detection", NeurIPS 2020.
- Jiang et al., "Acquisition of Localization Confidence for Accurate Object Detection" (IoU-Net), ECCV 2018.
- He et al., "Bounding Box Regression with Uncertainty for Accurate Object Detection", CVPR 2019.
- Zhou et al., "IoU Loss for 2D/3D Object Detection", 3DV 2019.
- Sheng et al., "Rethinking IoU-based Optimization for Single-stage 3D Object Detection", ECCV 2022.
- Qi et al., "Frustum PointNets for 3D Object Detection from RGB-D Data", CVPR 2018.
- Shi et al., "PointRCNN: 3D Object Proposal Generation and Detection from Point Cloud", CVPR 2019.
- Wang et al., "DETR3D: 3D Object Detection from Multi-view Images via 3D-to-2D Queries", CoRL 2021.
- Liu et al., "PETR: Position Embedding Transformation for Multi-View 3D Object Detection", ECCV 2022.
- Wang et al., "Exploring Object-Centric Temporal Modeling for Efficient Multi-View 3D Object Detection" (StreamPETR), ICCV 2023.
- Lin et al., "Sparse4D v3: Advancing End-to-End 3D Detection and Tracking", arXiv 2023.
- Jiang et al., "Far3D: Expanding the Horizon for Surround-view 3D Object Detection", AAAI 2024.
- Wang et al., "Object as Query: Lifting any 2D Object Detector to 3D Detection" (MV2D), ICCV 2023.
- Yang et al., "BEVFormer v2: Adapting Modern Image Backbones to Bird's-Eye-View Recognition via Perspective Supervision", CVPR 2023.
- Li et al., "BEVDepth: Acquisition of Reliable Depth for Multi-view 3D Object Detection", AAAI 2023.
- Yin et al., "Center-based 3D Object Detection and Tracking" (CenterPoint), CVPR 2021.
- Bai et al., "TransFusion: Robust LiDAR-Camera Fusion for 3D Object Detection with Transformers", CVPR 2022.
- Zeng et al., "MOTR: End-to-End Multiple-Object Tracking with Transformer", ECCV 2022.
- Zhang et al., "MUTR3D: A Multi-camera Tracking Framework via 3D-to-2D Queries", CVPR Workshops 2022.
- Qi et al., "Offboard 3D Object Detection from Point Cloud Sequences", CVPR 2021.
- Ma et al., "DetZero: Rethinking Offboard 3D Object Detection with Long-term Sequential Point Clouds", ICCV 2023.
- Chu et al., "Detection in Crowded Scenes: One Proposal, Multiple Predictions" (CrowdDet), CVPR 2020.
- Sun et al., "Scalability in Perception for Autonomous Driving: Waymo Open Dataset", CVPR 2020.
- Kendall et al., "Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics", CVPR 2018.
- Chen et al., "GradNorm: Gradient Normalization for Adaptive Loss Balancing in Deep Multitask Networks", ICML 2018.
- Liu et al., "End-to-End Multi-Task Learning with Attention", CVPR 2019.
- Yu et al., "Gradient Surgery for Multi-Task Learning", NeurIPS 2020.
- Lee et al., "Deeply-Supervised Nets", AISTATS 2015.
- Neverova et al., "ModDrop: Adaptive Multi-Modal Gesture Recognition", IEEE TPAMI 2016.
- Yu et al., "Benchmarking the Robustness of LiDAR-Camera Fusion for 3D Object Detection", NeurIPS 2022 (Datasets and Benchmarks).
- Ge et al., "MetaBEV: Solving Sensor Failures for 3D Detection and Map Segmentation", ICCV 2023.
- Williams and Peng, "An Efficient Gradient-Based Algorithm for On-Line Training of Recurrent Network Trajectories", Neural Computation 1990.
- Xu et al., "End-to-End Semi-Supervised Object Detection with Soft Teacher", ICCV 2021.
- Liu et al., "Unbiased Teacher for Semi-Supervised Object Detection", ICLR 2021.
- Han et al., "Co-teaching: Robust Training of Deep Neural Networks with Extremely Noisy Labels", NeurIPS 2018.
- Loshchilov and Hutter, "Decoupled Weight Decay Regularization", ICLR 2019.
- Loshchilov and Hutter, "SGDR: Stochastic Gradient Descent with Warm Restarts", ICLR 2017.
- Goyal et al., "Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour", technical report 2017.
- He et al., "Bag of Tricks for Image Classification with Convolutional Neural Networks", CVPR 2019.
- Tarvainen and Valpola, "Mean teachers are better role models", NeurIPS 2017.
- Pascanu et al., "On the difficulty of training recurrent neural networks", ICML 2013.
- Brock et al., "High-Performance Large-Scale Image Recognition Without Normalization" (NFNets), ICML 2021.
- Kalamkar et al., "A Study of BFLOAT16 for Deep Learning Training", arXiv 2019.
- Wang et al., "End-to-End Object Detection with Fully Convolutional Network" (DeFCN), CVPR 2021.
- Solovyev et al., "Weighted boxes fusion: Ensembling boxes from different object detection models", Image and Vision Computing 2021.
- Wang et al., "Focal-PETR: Embracing Foreground for Efficient Multi-Camera 3D Object Detection", arXiv 2022.
