# GT model research roadmap (P0 to P4)

Status: proposal. Nothing here has been applied to the reference project. Every item starts from a verified or reported finding (`docs/ground_truth/11_findings.md`) or from the documented architecture. Expected improvements are **hypotheses** until an experiment shows them. Paths as in the docs (`SD/` = `xtorch_usecases/src/xtorch_usecases/multimodal/tasks/sparse_detection/`).

## The central observation

The GT model is an **offline** labeller, but it is built and constrained like an **online, deployable** detector:
- **Causal context:** it sees only past frames, and only through 256 tokens of the previous frame (`memory_num_frames=1`, "higher value breaks onnx", `GT/model.py:220`).
- **Edge-friendly cross-attention:** 1 sampling point per query, a fixed sum with no learned weights, no iterative refinement, and a YOLOv4-tiny camera backbone.
- **Export-shaped training:** jumbo-Hungarian, ONNX-friendly memory, and top-k caps.

Ground-truth generation has no latency budget and no causality constraint. The largest quality levers therefore come from **using compute and the future**, not from fixing small bugs. The ordering below still puts correctness first: architectural experiments are only interpretable on a sound baseline.

Source of the analogies (from the architecture, not the code): the memory/propagation design matches StreamPETR (Wang et al., ICCV 2023, "Exploring Object-Centric Temporal Modeling for Efficient Multi-View 3D Object Detection"); the sampling design is a reduced Sparse4D (Lin et al., 2022/2023); the track-ID management is MOTR-style (Zeng et al., ECCV 2022); DN follows DN-DETR (Li et al., CVPR 2022) and DINO (Zhang et al., ICLR 2023).

## Evaluation protocol (used by every item)

- **Data:** `dyo_ground_truth` test v14, `alliance_manual_labels` subset (manual labels are the only trustworthy reference, `evil/.../offline_ground_truth.yml:241`).
- **Detection:** evil F1 at the working point, PR-AUC per class and per distance bin (0-300 m, 5 m bins), nuScenes-style mAP at 0.5/1/2/4 m, mATE/mASE/mAOE/mAVE.
- **Tracking:** HOTA, DetA, AssA, IDF1, ID switches, fragmentation; plus our own track-termination breakdown (explicit death vs memory eviction, F-32).
- **GT-specific:** label-acceptance rate (fraction of boxes within tolerance of manual labels: centre < 0.5 m, size < 10%, yaw < 5 deg), and calibration (ECE of objectness vs TP-rate).
- **Procedure:** fixed seed; three seeds for anything claimed at < 1 point; same checkpoint budget; compare on identical frames (the debugger's experiment-comparison view is built for this).

## P0: Correctness and reliability (cheap; do first)

| ID | Problem (evidence) | Proposal | Expected effect | Cost | Risk |
|---|---|---|---|---|---|
| P0-1 | DN cls factor 0.22 never applied (F-02, `SD/task.py:621-637`) | Forward `dn_class_average_factor` | DN cls loss ×4.5 as designed; better duplicate rejection (hypothesis) | 1 line + retrain | Low; the UW loss may partly compensate already, so measure |
| P0-2 | Decode cap 256 vs intended 300 (F-01) | Set head `max_detections=300`, or make the two consistent; measure saturation first | Recall in dense scenes; consistent torch/ONNX eval | Config | ONNX output shape change |
| P0-3 | Out-of-view camera samples add `ReLU6(calib_embed)` (F-10) | Multiply each sampled camera feature by its validity mask (z > 0.5 and inside image) **after** the embedder | Cleaner evidence at FOV borders; fewer border FPs (hypothesis) | Small code change + retrain | Changes learned constant; needs retraining |
| P0-4 | Warmup frozen from release schedule (F-04) | Rebuild `lr_scheduler_config` from the GT epoch length; check that cosine reaches its minimum | Training stability at lr 1e-3 with batch 6 | Config | Low |
| P0-5 | Track eviction from top-256 memory (F-32) | Run with `prioritise_tracks=True` (exists, `SD/fusion_head.py:1226-1230`) | Fewer ID switches and fragments | **Config only**, inference-time | May keep stale tracks; check FP |
| P0-6 | GT filter centre match and in-place GT mutation (F-25, F-26) | Norm-based match, no `.item()`, copy before mutating, do not apply the training ghost filter at eval | Correct eval GT | Small | Eval numbers shift (they become correct) |
| P0-7 | DN loss ignores `batch_mask` and `sample_weights` (F-23) | Apply the masks | No supervision from invalid frames | Small | Low |
| P0-8 | Matching and loss focal parameters differ (F-21) | Align (α 0.4, γ 1 in both) or justify | Matching consistent with optimised objective | Config | Small shift |

**P0 experiment design:** P0-5 first (zero retraining, just inference). Then one retrain with P0-1, P0-3, P0-4, P0-7 and P0-8 together against the baseline, followed by ablations of P0-1 and P0-3 alone if the combined run moves metrics.

## P1: High-impact architectural improvements

### P1-1 Data-dependent query initialisation from lidar BEV
- **Now:** 896 learned static points (`SD/fusion_head.py:721`), so recall depends on point coverage and the ±10 m residual (`:1468`).
- **Proposal:** add a lightweight BEV heatmap head on the stride-4 lidar map and initialise K queries at the top-K peaks (TransFusion, Bai et al., CVPR 2022; CenterPoint, Yin et al., CVPR 2021), with content initialised from the BEV feature. Keep some learned queries for robustness.
- **Why:** the lidar BEV already exists at 0.5 m; peak queries start within a cell of the object, which helps small and far objects most.
- **Cost:** medium. A heatmap head with focal loss, plus a top-K in the forward pass.
- **Risk:** behaviour under lidar dropout; keep the learned queries for that case.
- **Metrics:** recall by distance bin, small classes (VRU), number of queries needed for the same recall.

### P1-2 Iterative reference refinement
- **Now:** every layer samples at the initial point (F-13).
- **Proposal:** use layer l's predicted centre (detached, as in Deformable DETR, Zhu et al., ICLR 2021; "look forward twice", DINO) as layer l+1's reference.
- **Why:** sampling moves onto the object; localisation improves per layer. The current per-layer outputs already exist, so the change is local.
- **Cost:** small to medium.
- **Metrics:** mATE, per-layer error curve (debugger "decoder evolution" view).

### P1-3 Multi-point sampling with learned weights
- **Now:** P=1 and a fixed sum (F-12). The weighted path exists but has a latent layout bug (F-16).
- **Proposal:**
  1. Fix F-16.
  2. Enable `compute_weights=True` with P=4-8 keypoints, Sparse4D-style: fixed keypoints at box corners/faces plus learned ones, softmax over points × maps × levels.
- **Why:** learned weights can down-weight occluded or out-of-view sensors (this addresses F-10 structurally) and cover large objects.
- **Cost:** medium. Memory grows linearly with P × maps.
- **Metrics:** mATE/mASE for large vehicles (owner has a `large_veh_issue` investigation in `tmp/`), FP at FOV borders.

### P1-4 Use the offline setting: bidirectional and longer temporal context
- **Proposal A (cheap):** offline track-level refinement as a second stage: per-track smoothing of size (constant), yaw and position (RTS smoother or a small temporal transformer over the track). See "Offboard 3D Object Detection from Point Cloud Sequences" (Qi et al., CVPR 2021), DetZero (Ma et al., ICCV 2023), CTRL "Once Detected, Never Lost" (Fan et al., ICCV 2023).
- **Proposal B:** run the model forward and backward in time and fuse.
- **Proposal C:** `memory_num_frames > 1` for the torch-only GT path. The ONNX limit (`GT/model.py:220`) need not bind an offline labeller.
- **Why:** auto-labelling literature shows large gains from future context and track-level reasoning, particularly in size consistency and recall of briefly occluded objects.
- **Cost:** A is low (post-processing on outputs, can live entirely in the workspace); B is low to medium; C is medium.
- **Metrics:** size consistency per track, yaw flips, ID switches, label-acceptance rate.

### P1-5 Identity-consistent supervision for tracked queries
- **Now:** memory queries re-enter Hungarian with a −1.25 bias, with no ID constraint (`SD/fusion_head_loss.py:366-388`).
- **Proposal:** MOTR/MUTR3D-style assignment. A memory query carrying track ID k is assigned to the GT that matched track k last frame (if still present); only the remaining queries go through Hungarian.
- **Why:** this directly optimises identity persistence.
- **Cost:** medium (needs GT track IDs in the targets; `per_sequence_track_id` exists in the data).
- **Risk:** label-ID noise in auto labels (95% of the data).

## P2: Significant quality improvements

| ID | Proposal | Why | Notes |
|---|---|---|---|
| P2-1 | Quality-aware classification (varifocal/IoU-aware targets, Zhang et al. CVPR 2021) | Objectness currently trained on one-hot targets, so calibration is not tied to localisation | Calibration is central for GT acceptance thresholds |
| P2-2 | Box uncertainty head (Laplace NLL on centre/size/yaw) | Per-box uncertainty for human review triage | Pairs with active learning outputs |
| P2-3 | DINO contrastive DN with two noise scales; noise size and yaw too; reconsider the z-axis in the background rule (F-30) | Currently 66% negatives and centre-only noise | Cheap |
| P2-4 | One-to-many auxiliary assignment (Group DETR, Chen et al. ICCV 2023; H-DETR, Jia et al. CVPR 2023) | Faster convergence, better recall | Training-only cost |
| P2-5 | Replace FFN BatchNorm with LayerNorm or exclude padded/DN tokens (F-18) | Train/inference statistics mismatch | Small |
| P2-6 | Deformed-cylinder projection for TV (F-11) | Systematic sampling offsets | Verify F-11 first |
| P2-7 | Manual vs auto label weighting in the loss (not only 5/95 sampling) | Auto labels are noisy | Use the existing sample-weight path (`MM/utils/sample_weights.py`) |
| P2-8 | Test-time augmentation and checkpoint ensembling (WBF over boxes) | Offline: compute is cheap relative to label quality | No retraining |

## P3: Advanced research directions

- **Stronger camera encoder:** replace YOLOv4-tiny with a pretrained ViT/ConvNeXt (for example DINOv2, Oquab et al. 2023) at stride 8-16 for all views. Offline GT can afford it.
- **Camera-lidar BEV fusion stream** next to sparse sampling (BEVFusion, Liu et al. ICRA 2023) for dense context.
- **Learned temporal memory beyond top-k:** a per-track latent with gated updates; an explicit occlusion state.
- **Counterfactual robustness training:** sensor dropout per camera and per region, beyond whole-modality dropout.

## P4: Long-term foundation-model capabilities

- **Open-vocabulary camera grounding** (Grounding DINO, Liu et al. 2023) to propose rare classes for review.
- **Self-supervised pretraining** of the lidar and camera encoders on unlabeled fleet data (masked occupancy or point prediction).
- **Label-quality loop:** uncertainty + disagreement between model variants select frames for manual labelling; the debugger's dataset-level error discovery feeds it.
- **Multi-model consensus labelling:** combine several architectures and checkpoints with track-level voting.

## Suggested sequence

1. P0-5 (inference-only) and baseline capture with the debugger.
2. P0 bundle retrain.
3. P1-4A (offline track refinement). It can be built entirely in this workspace on captured outputs, with no model change.
4. P1-2, then P1-3, then P1-1, each a separate ablation.
5. P1-5 and P2 items by measured error mode, as found with the debugger.

## Required approvals

Every P0-P4 code change touches the reference project and therefore needs a written proposal in `docs/decisions/` and explicit approval (PROJECT_RULES section 4). The exceptions are items that only change inference config (P0-5) or post-process outputs (P1-4A, P2-8); these can be prototyped in `experiments/` against captured artifacts.
