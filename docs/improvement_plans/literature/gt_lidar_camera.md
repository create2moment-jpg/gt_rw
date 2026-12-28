# Literature study: the offline lidar + camera ground-truth (GT) model

Date: 2026-12-28. Scope: one model, the sparse query-based lidar + camera detector and tracker that produces auto labels. No code was changed or run.

## 0. How to read this

**Evidence marks**

| Mark | Meaning |
|---|---|
| [V] | I read this line in the reference code |
| [D] | Taken from the workspace documentation or the pipeline documentation, not re-checked in code |
| [R] | Read in the paper. For most papers this means the arXiv HTML page through a page-reading tool, which answers questions about the page. 3DAL, CTRL, LabelFormer, MotionSync and Sparse4D v3 were also read as raw text |
| [S] | Seen only in a search result. Treat as not verified |
| [I] | My inference |
| [NV] | Not verified |

Numbers from different papers must not be compared with each other: the datasets, ranges and metrics differ. A gain on nuScenes or Waymo is a direction, not a forecast for our data.

**Path aliases**

- `MM/` = `xtorch_usecases/src/xtorch_usecases/multimodal/`
- `SD/` = `MM/tasks/sparse_detection/`
- `GT/` = `MM/configs/model/sparse_detection_temporal_ground_truth/`
- `TC` = `MM/configs/model/sparse_detection_temporal/task_config.py`
- `RT` = `MM/configs/model/release_temporal/model.py`
- `PPV` = `xtorch/src/xtorch/nn/encoders/voxelizers/pointpillars_voxelizer.py`
- `DCA` = `SD/deformable_cross_attention.py`
- WOD = Waymo Open Dataset, AV2 = Argoverse 2.

**Five findings that change the plan**

1. **The label pipeline around the model already has an offline stage.** The pipeline documentation describes a tracker with a backward pass followed by a forward pass, then track filtering, interpolation and occlusion flags [D]. G-3 does not mention it. What I did not find there: one rigid size per track, real smoothing, and learned refinement from points. Whether the backward pass is enabled for the current label version is [NV].
2. **Training and label production seem to run at different frame rates.** Training frames are about 0.467 s apart (F-99, strong static evidence, not confirmed at runtime) [D]. Production is documented at 15 Hz [D]. The temporal memory and the "4 misses" track rule are therefore used about 7 times faster than they were trained. This can be tested without training.
3. **"No export" is not fully true.** An offline ONNX export exists (`MM/tasks/ground_truth/dyo_offline_export.py` [V]), and the one-frame memory is an ONNX limit, stated in a comment (`GT/model.py:220` [V]). Ideas that need a longer memory must settle this first.
4. **There is no geometric or photometric augmentation and no GT pasting.** I found none in the multimodal code [V, by search]. Most of the published lidar and fusion detectors below train with it.
5. **Fast objects may have a time error in the labels themselves.** The loader discards per-point lidar time (F-157) [D]. A 2026 paper measures errors of metres from this cause on moving objects [R]. If our manual labels share the error, our ruler is bent too.

---

# PART A. What is used today

Links marked † are attributions from general knowledge. I did not open those papers for this study.

| Component | What the code does | Descends from | Deviation that matters |
|---|---|---|---|
| **Lidar voxels** | Pillars of 0.125 m, 2304 x 768 cells, x -96..192 m, y -48..48 m, one height layer (`MM/configs/geometry.py:124-131` [V]) | [PointPillars](https://arxiv.org/abs/1812.05784)† | Height structure is lost at the first step. All later layers are 2D |
| **Pillar features** | Softmax over **channels**, not over points (`PPV:366-367` [V]). Max plus sum, divided by 2 (`PPV:383-386` [V]) | Claimed: [FastPillars](https://arxiv.org/abs/2302.02367)† (max-and-attention pooling) | Softmax over channels is not attention over points; whether FastPillars does it differently is [NV]. The sum grows with point count, so features depend on density and range (F-86) |
| **Lidar backbone** | 2D U-Net, 64 output channels, strides 4 and 32 used (`GT/model.py:407-419` [V]). All strides are always built (`MM/components/lidar/lidar_encoder.py:77` [V], F-17) | [U-Net](https://arxiv.org/abs/1505.04597)† | No sparse 3D convolution. Computed but unused levels |
| **Long-range lidar variant** | Separate deep encoder, 0.25 m, strides 2 and 8, x 0..296 m (`GT/model.py:566-608` [V]) | Own design | A second model with its own errors; labels are merged later |
| **Sweeps and time** | One sweep. Channels x, y, z, intensity, delta_t. delta_t is normalised with +-0.1 s and the clamp is not implemented (`PPV:26-31` [V], F-93). Points with any NaN channel are dropped (`PPV:131,359` [V], F-58) | Single-sweep detectors | Real per-point time is discarded by the loader (F-157 [D]), so delta_t probably carries no information. F-58 is judged "probably does not fire", still unconfirmed [D] |
| **Motion compensation** | Ego motion only; moving objects are not compensated [D] | Common practice | Fast objects are smeared (section B2.2) |
| **Cameras** | Four surround images at stride 16, front image at stride 8, one level each, YOLOv4-tiny, 64 channels (`GT/model.py:266-284` [V]) | [YOLOv4](https://arxiv.org/abs/2004.10934)† | Very small for an offline model. No 2D loss (`GT/model.py:299` [V]) |
| **Camera start weights** | None unless an environment variable is set; evaluated at import (`MM/configs/train.py:66-93` [V], F-94) | - | The cameras may start from random weights without any warning |
| **Camera projection** | Cylinder projection, points nearer than 0.5 m rejected, clamp +-1.1 (`DCA:268-292` [V]) | [DETR3D](https://arxiv.org/abs/2110.06922)† (project a 3D reference point into images) | Surround images are deformed cylinders but are sampled as plain cylinders (F-11). A camera that does not see the point still adds a constant (F-10) |
| **Query sources** | 896 learned static points (`SD/fusion_head.py:721`, `GT/model.py:222` [V]), zero content (`:926` [V]), plus 256 memory queries. Radar queries off (`GT/model.py:301` [V]) | DETR3D†, [PETR](https://arxiv.org/abs/2203.05625)† | No query comes from the sensor data. About one query per 31 m2 |
| **Fusion sampling** | One point per layer and map, linear metric offset (`DCA:171-200` [V]). Fixed sum over 7 maps, no weights (`compute_weights=False`, `TC:338`; `DCA:606-609` [V]) | [Deformable DETR](https://arxiv.org/abs/2010.04159)† | The original samples several points with learned weights. Here a query cannot down-weight a bad camera or an empty lidar cell (F-12) |
| **Decoder** | 4 layers, width 512, full self-attention. Same reference point in all layers (F-13). Position = reference +- 10 m (`SD/fusion_head.py:1468` [V]) | DETR family | No iterative refinement. Later layers sample at the first guess. BatchNorm in the feed-forward part (F-18) |
| **Temporal memory** | Top 256 queries carried over, one memory frame (`GT/model.py:220` [V]), ego motion plus constant velocity (`SD/fusion_head.py:1554-1565` [V]), no gradient through time (`GT/model.py:398` [V]) | [StreamPETR](https://arxiv.org/abs/2303.11926) [R] | StreamPETR conditions the memory on ego pose, time and velocity with a special layer norm. We have none. It ends with 4 memory frames; we have 1 |
| **Box parameters** | x, y, z, log sizes, sin/cos yaw, velocity, acceleration, yaw rate, lights (`SD/definitions.py:627-657` [V]) | [CenterPoint](https://arxiv.org/abs/2006.11275)†, DETR3D† | Size is predicted again in every frame, so it can change for a rigid object |
| **Heads** | Class, box, motion. A quality head (centre and yaw quality) exists but is off (`fusion_head_loss.py:842-875`, `sparse_detection_parameters.py:207` [V]) | [Sparse4D v3](https://arxiv.org/abs/2311.11722) [R] | The score says "what class", not "how good is this box". Turning the head on with uncertainty weighting fails (F-22/F-78 [D]) |
| **Assignment** | One-to-one Hungarian in every layer. Memory queries get a bonus of 1.25 (`TC:500`, `fusion_head_loss.py:366-388` [V]) | [DETR](https://arxiv.org/abs/2005.12872)† | Few positive queries per object; the bonus can keep an old, worse query alive |
| **Losses** | Focal loss, alpha 0.4, gamma 1.0, weight 2 (`definitions.py:648-649` [V]). Smooth L1 for the centre (beta 0.3 m), L1 for the rest. Learned task weights | [Focal loss](https://arxiv.org/abs/1708.02002)†, [uncertainty weighting](https://arxiv.org/abs/1705.07115)† | No overlap (IoU) loss. Auto-label errors are treated as truth |
| **Denoising** | 10 groups, centre noise only, about 34 % positives (`SD/denoising.py:276-306`, `TC:436-442` [V]) | [DN-DETR](https://arxiv.org/abs/2203.01305)†, [DINO](https://arxiv.org/abs/2203.03605) [R] | No size, yaw or class noise; not the near/far pairs of DINO. Negatives still get a motion loss (F-49). Ignore masks are not used (F-23) |
| **Augmentation** | Only modality dropout, p = 0.1, held for 11 steps (`TC:443-445`, `SD/head.py:910-946` [V]) | [CMT](https://arxiv.org/abs/2301.01283) [R] (masked-modal training) | No flip, rotation, scale, point dropout, colour change or GT pasting. The 11-step window drifts against 10-frame sequences (F-65 [D]) |
| **Class balance** | Only label source: 5 % manual, 95 % auto (`GT/model.py:353-360` [V]) | [CBGS](https://arxiv.org/abs/1908.09492) [R] is the usual remedy | Rare classes get no extra weight |
| **Schedule** | AdamW 1e-3, 8 epochs of 600k frames (`GT/definitions.py:25-26` [V]), batch 6. Warm-up is computed from the wrong epoch length (`RT:1592-1608` [V], F-04). No averaged weights | Standard | Averaged weights (EMA) are missing. A manual-only fine-tune stage exists: 3 x 100k frames, lr 1e-4 (`GT/model.py:611-707` [V]) |
| **Tracking** | Identity stays with the query. Birth at 0.35, low below 0.25, 4 misses (`TC:421-423`, `track_id_manager.py:76-101` [V]) | [MOTR](https://arxiv.org/abs/2105.03247)†, Sparse4D v3 [R] | A track also dies silently when it leaves the top 256 (`memory_manager.py:462-478` [V], F-32). No loss on identity |
| **Label source** | Dataset built from label generation v3 and used to create v4 (comment near `GT/definitions.py:98-101` [V]) | Self-training | A teacher-student loop: errors can be inherited and confirmed |
| **Ignore regions** | Tolerance 0.15 x range, 1 m across (`fusion_head_loss.py:192-193, 600-648` [V]) | Own design | +-28.8 m at 192 m, so real errors are hidden (F-85). The metric does not filter ignore regions (`TC:104` [V]) |
| **After the model** | No suppression, no threshold in the forward pass. Per-class thresholds and error tables are exported (`dyo_offline_export.py` [V]) | DETR family | - |
| **After the export** | Tracker backward then forward, long-range lidar boxes merged, filtering, interpolation, occlusion flags; image cross-checks; worst ~8 % of clips removed [D] | Close to [CTRL](https://arxiv.org/abs/2304.12315) and [DetZero](https://arxiv.org/abs/2306.06023) in shape [I] | No evidence of rigid size per track, true smoothing, learned refinement, test-time augmentation or ensembling. The image check cannot see depth, yaw or height errors [D] |

**Summary of Part A [I].** The model is an *online* design (single sweep, causal, one memory frame, small cameras, light pillars) used for an *offline* job. The offline value sits in the tracker behind it, which only sees boxes. Nothing in the chain looks at the points of one object over its whole life. That is where the offboard literature gets its box quality.

---

# PART B. What the literature offers

Cost classes: **E** = evaluation only, **1T** = one training, **nT** = several trainings. "Student" = the online camera + radar model that learns from these labels.

## B1. Offboard labelling pipelines

### What the papers show [R]

| Paper | Setting | Result |
|---|---|---|
| [3DAL](https://arxiv.org/abs/2103.05073) | WOD val, vehicle 3D AP at IoU .7 / .8 | single frame 74.64 / 43.30; 5 frames + test-time augmentation 79.73 / 49.43; full pipeline 84.50 / 57.82 |
| [CTRL](https://arxiv.org/abs/2304.12315) | WOD val, L2 mean AP / APH | single frame 72.9 / 70.8; past + future frames 78.8 / 77.5; + track refinement 81.7 / 80.3; + backward tracking 83.6 / 82.1; + track augmentation 83.9 / 82.3 |
| [DetZero](https://arxiv.org/abs/2306.06023) | WOD, vehicle APH L2 | size refinement +2.08, position +3.46, both +5.92, score update +1.91 |
| [LabelFormer](https://arxiv.org/abs/2311.01444) | AV2, mean IoU | start 65.70 → 70.18 (3DAL 67.12, Auto4D 67.92). Private highway set 65.90 → 72.38 |
| [Auto4D](https://arxiv.org/abs/2101.06586) | Private set, share of boxes at BEV IoU ≥ .9 | start 40.6 % → size branch 49.0 % → + path 55.3 % |
| [MotionSync](https://arxiv.org/abs/2608.29567) (2026) | KITTI, HOTA | causal 81.3 → smoothing 82.0 → gap filling 82.6 → point semantics 82.9 → full 83.1; identity switches 68 → 15 |
| [BiTrack](https://arxiv.org/abs/2406.18414) | KITTI car, HOTA | bidirectional fusion 83.55 → 83.59; + one size per track 84.23; + interpolation 84.43; + regression 84.54 |
| [Offline-Poly](https://arxiv.org/abs/2602.13772) (2026) | nuScenes val, AMOTA | base 73.7; forward input 74.8; backward 75.5; both 76.2 |

[Fusion4DAL](https://dblp.org/rec/journals/ijcv/YangWZTLWDZ25.html) (IJCV 2025) is the closest title to our case, offline lidar + camera labelling. I could not read it; its numbers are [NV].

### B1.1 Offline association on top of the existing backward-forward tracker

- **Idea.** Use the future to start tracks earlier, join fragments and fill gaps. Offline-Poly takes finished tracks from one or more trackers and needs no training.
- **Transfer.** Good, but part of the gain may already be taken. In CTRL, backward tracking lowered missed vehicles from 0.87 % to 0.48 %. In BiTrack the merge alone gave only +0.04 HOTA. [I]
- **Changes.** The stage after the model, not the model. **Training:** no. **Cost:** E.
- **Kill test.** On manual labels, score three outputs for the same clips: raw model, after the tracker, final label. Repeat with the backward pass off. If "tracker minus raw" is already most of what an oracle association gives, stop.
- **IDs:** G-3, OPP-05. **Student:** yes, fewer missing and broken objects.

### B1.2 One rigid size per track

- **Idea.** A vehicle does not change size. Estimate one size from the best-seen frames and re-place every box, anchored at the corner nearest to the sensor.
- **Gain [R].** BiTrack: +0.64 HOTA, its largest offline step. Auto4D validation: corner anchoring +9.5 % at IoU .9 against +3.5 % for centre anchoring. Offline-Poly: +3.4 MOTA for the bus class.
- **Transfer.** Good for rigid classes. Not for pedestrians or articulated vehicles. Needs clean tracks: one identity mix-up damages the whole track. Changing the size without moving the centre can make the 1 m score worse. [I]
- **Changes.** New step after tracking. **Training:** no. **Cost:** E.
- **Kill test.** Size spread within tracks on parked cars. If it is already below the manual labelling noise, skip.
- **IDs:** part of G-3. **Student:** yes, stable size and centre targets.

### B1.3 Smoothing per attribute

- **Idea.** A forward-backward (RTS) smoother applied separately to position, size and yaw.
- **Gain [R].** MotionSync: 81.3 → 82.0 HOTA with separate smoothers; a joint smoother was worse (81.6).
- **Transfer.** Improves velocity and yaw more than detection scores. Risk: hard braking gets smoothed away, and those are exactly the safety-relevant moments. [I]
- **Training:** no. **Cost:** E. **Kill test:** velocity error against manual labels, reported separately for braking and turning tracks. Stop if those get worse.
- **IDs:** G-3. **Student:** strongly for velocity; radar gives it a direct input to match.

### B1.4 Learned track refiner

- **Idea.** Cut out the lidar points of one track over its whole life, move them into the object frame, and let a small network correct all boxes together. LabelFormer does this with one transformer for parked and moving objects.
- **Gain [R].** See table. LabelFormer's student gained 82.98 → 84.81 mean AP and 55.97 → 59.00 at IoU .8. 3DAL: points only 83.79 / 61.95, boxes only 83.13 / 58.96, both 85.67 / 65.77.
- **Transfer.** Good: it needs only boxes and points, so it is independent of our detector. Limits stated by the paper: it does not repair missed, false or swapped objects, and can harm short, sparse tracks. It needs manual boxes on *tracks*; our manual frames are few per sequence, so the training set is the open question. [I]
- **Changes.** New, separate module; no change in `SD/`. **Training:** yes, but small. **Cost:** 1T (small).
- **Kill test.** Replace the size and centre of matched boxes by manual values and re-score. If this "perfect box" oracle gives little, the refiner cannot help.
- **IDs:** extends G-3; as a learned module it is **new**. **Student:** yes, best evidence of all candidates.

### B1.5 Separate models for parked and moving objects

3DAL uses two models. CTRL tested it and found no gain (79.8 against 80.1) [R]. LabelFormer uses one model for both [R]. **Do not split the model.** Do split the *report*.

### B1.6 Training-free point registration

[A 2026 preprint](https://arxiv.org/abs/2609.34103) optimises all boxes of a track against the points. It is tested only on synthetic data, and with realistic ray casting it was about level with plain smoothing [R]. Not worth time now.

## B2. Time

### B2.1 Past and future sweeps as input (few)

- **Idea.** Stack a few neighbouring sweeps, each point with its time offset. Offline, the future sweeps are free.
- **Gain [R].** 3DAL: 74.64 → 76.96 from 1 to 10 frames. CTRL: +5.9 AP from single-frame to its offline base detector, which also differs in setup. [STELLAR](https://arxiv.org/abs/2605.20390) (2026): 73.3 / 75.7 / 76.1 / 76.4 for 2 / 4 / 6 / 8 frames, cyclists drop at 8. [MPPNet](https://arxiv.org/abs/2205.05979) reports simple stacking peaking at 4 frames (65.77) and falling to 64.69 at 16. [Co-Fusion4D](https://arxiv.org/abs/2605.20301) (2026): unaligned past clouds added nothing; the gain came with alignment and flattened after 3 frames.
- **Transfer.** Likely good at long range. Fast objects smear, and our pillar "sum" makes features depend on point count (F-86), so the encoder must be fixed or retrained with it. [I]
- **Changes.** Lidar loader, the time channel and normaliser in `PPV`, point buffer size. **Training:** yes. **Cost:** 1T, plus data-loading cost.
- **Kill test.** Count manual objects with fewer than 5 points in one sweep, and how many pass 5 with 3 and 5 sweeps, by range and speed.
- **IDs:** G-5, OPP-10. **Student:** yes at range.

### B2.2 Per-point time and moving-object compensation

- **Idea.** A lidar turn takes time. The points of a moving car are captured at different moments, so a box fitted to them is shifted. Use each point's own time to correct this.
- **Evidence [R].** [Study of box errors](https://arxiv.org/abs/2601.14038) (2026): errors up to 2.5 m; mean lengthwise error 1.36 m (AV2) and 2.54 m (TruckScenes). They grow with speed, not distance. Adding such errors to training labels lowered a detector from 30.5 to 26.0 AP. Limit: 30 sequences.
- **Transfer.** Direct. We discard per-point time, and F-157 estimates up to +-1.5 m at 30 m/s for our case. That is larger than the 1 m matching radius. Manual labels are also made without this compensation [D].
- **Changes.** The lidar loader (keep point time), then the fit in B1.4. **Training:** the check no; the fix yes. **Cost:** E, then 1T.
- **Kill test.** For fast objects, plot lengthwise error against azimuth and speed. No speed trend means no problem.
- **IDs:** F-157, F-58, F-93, G-1; as a work item **new**. **Student:** yes. Camera and radar see the object at a different time, so label shift becomes direct regression noise.

### B2.3 Frame rate of the memory

- **Idea.** Not from a paper; it follows from F-99. The memory is trained at about 2.1 Hz and used at 15 Hz. Run production as 7 interleaved streams, each at the training interval, and merge them.
- **Transfer.** Unknown. StreamPETR [R] shows that time and pose conditioning of the memory matters (+2.0 mAP from pose, +0.4 each from time and velocity). We have no such conditioning, so a rate change is not signalled to the network. [I]
- **Training:** no. **Cost:** E. **Kill test:** the test itself: 15 Hz against 7 interleaved streams on the same manual frames. First confirm both rates (card C1).
- **IDs:** F-99, OPP-33; the interleaved run is **new**. **Student:** indirectly.

### B2.4 Bidirectional or long memory inside the model

- **Evidence [R].** Sparse4D v3, nuScenes test, camera only: 8 future frames at 2 Hz: .570 → .613 mAP, velocity error .202 → .144. [BEVFormer v2](https://arxiv.org/abs/2211.10439), camera only: bidirectional encoder +3.5 mAP. [Lidar video detection](https://arxiv.org/abs/2207.12659): only +0.59 mAP offline over online.
- **Reading.** Cameras gain much, because future frames give depth. Lidar already has depth, so expect less. [I]
- **Memory length [R].** StreamPETR: 0 → 1 → 2 → 4 frames gives .317 → .394 → .401 → .402. One frame captures most of it, so the ONNX limit costs less than feared.
- **Time-reversed run of today's model.** Needs no training, but cars then drive backwards, which the model never saw. [I] A weak result would not disprove the idea.
- **Cost:** E for the reversed run, nT for a bidirectional model. **IDs:** OPP-23, G-3. **Student:** yes; see also [future-frame distillation](https://arxiv.org/abs/2512.08247), +1.3 mAP for a camera student [R].

### B2.5 Object-level long context

[MoDAR](https://arxiv.org/abs/2306.03206) adds predicted boxes from many past and future frames as extra "points": CenterPoint L2 mAPH 58.1 → 65.3 (past) → 69.2 (past + future), with the largest gain beyond 50 m (vehicles 45.6 → 58.5) [R]. This fits our long range and avoids smearing. It needs a second training on the first model's output, so it repeats the self-training loop. Cost nT. **New.** Later.

## B3. Lidar encoder

| Option | Evidence [R] | Fit for us [I] |
|---|---|---|
| Sparse voxels, [VoxelNeXt](https://arxiv.org/abs/2303.11301) | AV2 (200 m): 30.0 against CenterPoint 22.0 | Good at range, but our decoder samples dense maps |
| Fully sparse, [FSD](https://arxiv.org/abs/2207.10035) / [FSDv2](https://arxiv.org/abs/2308.03755) | FSD on WOD, vehicles 8-12 m long: 33.7 → 51.3 against a dense centre head. FSDv2 on AV2: 37.6 against 28.2 for FSD | Shows the "empty centre" problem of long vehicles. Check trucks first |
| State-space, [LION](https://arxiv.org/abs/2407.18232) | WOD L2 mAPH 73.2 against 65.8 for sparse convolution; AV2 41.5 | Strong, but a full rewrite and an export risk |
| Finer cells for small objects, [crowd study](https://arxiv.org/abs/2505.16029) | Finer features: pedestrian MOTA .172 → .325 | We use strides 4 and 32 from 0.125 m, i.e. 0.5 m and 4 m. The unused stride-2 map (0.25 m) is already computed |

- **Changes.** Cheapest: feed the stride-2 map to the decoder and fix the channel softmax and sum in `PPV`. Larger: several height layers, then sparse 3D.
- **Training:** yes. **Cost:** 1T for the cheap step, nT for a new backbone.
- **Kill test.** Lidar-only error split by class, length and range. If misses are dominated by objects with almost no points, a better backbone cannot help.
- **IDs:** OPP-25, F-17, F-86. **Student:** only through better labels.

## B4. Lidar-camera fusion

**Evidence [R]** (nuScenes val mAP unless noted)

- [TransFusion](https://arxiv.org/abs/2203.11496): images lift 60.0 → 65.6; by range +5.1 (<15 m), +7.4 (15-30 m), +8.4 (>30 m).
- [BEVFusion](https://arxiv.org/abs/2205.13542): 68.5. Gains largest for small and distant objects.
- [SparseFusion](https://arxiv.org/abs/2304.14340): 70.4. Self-attention over lidar and camera candidates (66.4) beat cross-attention (65.8), measured on a 1/5 training split.
- [UniTR](https://arxiv.org/abs/2308.07732): lidar only 65.9 → fused 70.0.
- [DeepInteraction](https://arxiv.org/abs/2208.11112): 69.9. Two decoder layers 69.5, five 69.9, so depth adds little.
- [CMT](https://arxiv.org/abs/2301.01283): 70.3. Training with a missing sensor: full .691 → .703, lidar-only .487 → .617.
- [IS-Fusion](https://arxiv.org/abs/2403.15241): 72.8. [Co-Fusion4D](https://arxiv.org/abs/2605.20301): 73.9.
- [MV2DFusion](https://arxiv.org/abs/2408.05945): 72.8. Each sensor proposes its own queries. On long-range AV2: 48.6 mAP, +10.6 over a lidar-only detector.
- [DAL](https://arxiv.org/abs/2311.07152): do not regress boxes from image features; use images for the class. With large resize augmentation 64.16 → 68.07.
- [Far3Det](https://arxiv.org/abs/2211.13858): almost half of nuScenes objects beyond 50 m have no lidar point. That is a 32-beam sensor; ours must be counted.

**What to take from it**

| Step | Changes | Cost | IDs |
|---|---|---|---|
| Learned weights per map; mask cameras that do not see the point | `DCA`, `compute_weights` in `TC:338`; fix the weight-order bug first (F-16) | 1T | OPP-08, F-10, F-12 |
| Correct surround projection | `SD/head.py:214,374-375` | E to size it, 1T to fix | F-11 |
| More sample points per query | `DCA`, `sparse_detection_parameters.py:55` | 1T | OPP-14 |
| Camera proposals for far objects | new query source in `SD/fusion_head.py` | nT | new, after B5 |

- **Kill test for all.** Run the current model with cameras removed, by class and range. If camera removal changes little, the cameras are not contributing today. Then fix start weights and projection before any new fusion design.
- **Student:** yes. It shares the camera projection code, so F-10 and F-11 repairs may carry over [I].

## B5. Queries from the data

- **Idea.** Find peaks in a lidar heatmap and start queries there instead of at fixed learned points.
- **Gain [R].** TransFusion, lidar only: one decoder layer with learned queries 24.0 mAP, three layers and a long schedule 46.9, heatmap start 60.0. [FocalFormer3D](https://arxiv.org/abs/2308.04556): searching again for missed objects 65.3 → 66.5 mAP and higher recall. DINO (2D): mixing data-based positions with learned content +0.5 AP.
- **Transfer.** Strong reason to try. The large TransFusion gap comes from a short schedule; with 8 long epochs and memory queries ours will be much smaller. Newborn and far objects should gain most. [I]
- **Changes.** A heatmap head on the stride-4 lidar map; a third query group in `SD/fusion_head.py`. Memory still needs a duplicate rule. **Training:** yes. **Cost:** 1T.
- **Kill test.** Distance from each missed manual object to the nearest query at frame 0. If misses do not have larger distances than hits, queries are not the limit.
- **IDs:** G-7, OPP-11. **Student:** the design may carry over with radar or camera proposals.

**Iterative refinement** (OPP-09, F-13) belongs in the same training: each layer samples at the improved position. "Look forward twice" gave +0.4 AP in DINO [R]; the basic refinement is standard in this model family [NV].

## B6. More positives, better denoising

- **One-to-many.** [H-DETR](https://arxiv.org/abs/2207.13080): an extra training-only query group. nuScenes camera 3D: 41.07 → 42.59 mAP; memory 7.2 → 11.2 GB [R]. Our 10 denoising groups already add positives, so expect less [I]. OPP-24, 1T.
- **Denoising.** CMT: +5.7 mAP from point denoising against none [R]. DINO: near/far pairs +0.5 AP over plain denoising [R]. We already have the large part. Repair F-49 and F-23 first; add size and yaw noise. OPP-06, OPP-16, 1T.
- **Kill test.** Share of objects with a second query within 1 m in the last layer. If many exist, more positives raise duplicates.
- **Student:** yes, same head code.

## B7. Augmentation and class balance

- **Global flip, rotation, scale and image resize.** Not isolated for our kind of model. DAL: resize +3.9 mAP. CMT and TransFusion both train with GT pasting and switch it off at the end [R].
- **GT pasting.** CBGS: +2.0 mAP, +8.5 NDS. [MoCa](https://arxiv.org/abs/2012.12741) pastes points and image patches together: KITTI +9.7, but nuScenes only +1.2 mAP [R].
- **Sampling of rare classes.** CBGS: +4.95 mAP [R].
- **Transfer.** With 600k frames per epoch, classic augmentation helps less than on small sets. Pasting in time is hard: the object must move consistently for 10 frames and in all images. [I]
- **Order.** (1) Left-right flip and small rotation, same for the whole sequence, with ego motion, velocity, yaw rate and calibration transformed. (2) Rare-class sampling. (3) Pasting only for rare classes, later.
- **Watch out.** Our range is not symmetric in x (-96..192), so only small rotations are safe. Cameras are not mirror symmetric, so a flip needs mirrored calibration.
- **Changes.** The dataset pipeline in `MM/`, before the target builder. **Training:** yes. **Cost:** 1T.
- **Kill test.** Train/validation gap on manual labels. No gap means little to win. A label-box overlay test must pass before any run.
- **IDs:** **new** (no OPP covers it for this model). **Student:** yes, if built as a shared part.

## B8. Test-time augmentation and ensembles

- **Gain [R].** 3DAL: test-time augmentation +3.39 AP at .7. [AFDet entry](https://arxiv.org/abs/2006.15505): three models merged +2.17 mAP over the best single one, augmentation another +2.57. FocalFormer3D lidar: 68.7 → 70.5 with flip. The AFDet paper also shows that some pairs do not help (67.97 against 68.03).
- **Transfer.** Those models trained with the same flips and rotations. Ours did not. A flipped input is new to it and can lower quality. Checkpoint or seed ensembles do not have this problem. A stateful tracker also needs merging *before* tracking, or IDs will conflict. [I]
- **Cost:** E, but compute grows with each member. **Kill test:** y-flip, lidar-only, on 50 manual frames. If the flipped run alone is clearly worse, stop until B7 is trained.
- **IDs:** G-4, OPP-21. **Student:** yes, through better scores and recall.

## B9. Label noise and learning from auto labels

**Evidence [R]**

- 3DAL: student with 10 % human + 90 % auto labels 70.0, full human 71.2, only 10 % human 64.3.
- DetZero: same mix 73.91 against 74.88 for vehicles; pedestrians 72.02 against 71.16.
- MotionSync: refined labels recover about 73 % of the benefit of human labels. Refitting on its own *unrefined* output was worse than not refitting.
- STELLAR: auto labels for pre-training only, positives above 0.3; then human labels. 66.8 → 71.5 → 75.7 with the later stages.
- [Reliable Student](https://arxiv.org/abs/2404.17910): weighting uncertain boxes 54.6 → 57.8 mAP, with 1-2 % of KITTI labelled.
- [ST3D++](https://arxiv.org/abs/2108.06682): ignore band for uncertain boxes +1.5 for cars; joining rounds helps. Setting: domain change.

**What to take from it [I]**

1. **A loop needs new information each round.** v3 → v4 is only safe if the offline stage adds something (future, points, humans).
2. **Three bands instead of two:** trust, ignore, background. Uncertain objects go to "ignore", not to "background".
3. **Finish on manual labels.** The config exists; test it before inventing a new loss.
4. **Weight by track quality**, not by single-frame score.

- **Changes.** `GT/data_filters.py`, target builder, a weight in `fusion_head_loss.py`. **Cost:** 1T each. **Kill test:** compare auto labels with manual ones on the overlap; sort by score. If the score does not separate good from bad boxes, build B10 first.
- **IDs:** OPP-20, OPP-15, G-6. **Student:** directly, it reads the same labels.

## B10. Quality and uncertainty of a label

- **Quality head.** Sparse4D v3: centre quality .462 → .463, yaw quality → .469 mAP; tracking .457 → .490 [R]. Small for detection, larger for tracking. The code exists; repair F-78 first. 1T.
- **Quality after the fact.** [LMD](https://arxiv.org/abs/2306.07835) trains a small tree model on box features, point counts and overlaps. Separating true from false boxes on nuScenes: AUROC .862 → .963 for CenterPoint. About five features are nearly enough. In the top 100 suspects it found 43 real annotation errors, against 6 by score and 3 at random; for PointPillars only 28 against 27 [R].
- **Transfer.** Very good: no change to the detector, trained on the manual overlap, and gives one calibrated number per box and track. Note that half of the manual sets overlap training data [D]; fit it only on data the detector has not seen.
- **Cost:** E (small fit). **Kill test:** AUROC of the raw score against the small model, by class and range.
- **IDs:** OPP-26; as a post-hoc label confidence **new**. **Student:** yes, as a loss weight or ignore band.

## B11. Label checking and active learning

- **Today [D].** Image cross-checks, an open-vocabulary detector, removal of the worst ~8 % of clips, and a manual correction loop.
- **Gap.** Image checks cannot see depth, yaw or height errors. Removing whole clips may also remove the hardest scenes, i.e. the ones the model needs. [I]
- **One human box per track.** CTRL: one human box per track, carried along the whole track, lifted vehicle AP at .8 from 64.9 to 76.5 [R]. A strong use of scarce labelling time.
- **Active learning.** [CRB](https://arxiv.org/abs/2301.09249) reports that plain uncertainty or diversity is not effective for lidar boxes [S]. Disagreement between raw model, backward pass, forward pass and images costs nothing extra [I].
- **Cost:** E plus human time. **Kill test:** review 100 boxes picked by disagreement and 100 at random; count real errors. Under 2x more: stop.
- **Rule.** The 340 test sequences stay out of mining, training and pseudo labels.
- **IDs:** OPP-20; one box per track is **new**. **Student:** yes.

## B12. Foundation models

- **As camera backbone.** Evidence for gains in fusion is indirect: the camera-only [Sparse4D v3](https://arxiv.org/abs/2311.11722) reaches .668 mAP with a large backbone against .613 with a ResNet-101, both with future frames [R]. I found no test of large against small camera backbones in fusion split by range. A [2025 paper](https://arxiv.org/abs/2508.15353) reports +0.7 mAP for radar-camera [S].
- **Transfer.** No latency limit, so allowed. First check that today's start weights load at all (F-94) and that projection is right (F-11): a strong backbone sampled at the wrong pixel is wasted. [I] Cost 1T-nT. OPP-12.
- **As labeller.** [VESPA](https://arxiv.org/abs/2507.20397) (2026): about 53 % discovery AP on nuScenes [S]. [UniLiPs](https://arxiv.org/abs/2601.05105) (2026), without human labels: 31.0 mAP on a highway set [R]. [Find n' Propagate](https://arxiv.org/abs/2403.13556): most failures come from yaw and depth [S]. Far below a supervised model.
- **Use.** As a second opinion for rare objects and in B11, not as the label source.

## B13. How good are auto labels compared with humans?

- **[R]** 3DAL compared relabelling by humans with its pipeline on 5 WOD sequences: humans 86.45 / 60.49, 3DAL 85.37 / 56.93 (vehicle 3D AP .7 / .8). In BEV at .8, 3DAL was *better* (87.55 against 86.27), so its gap is mainly height. CTRL reports 90.19 / 66.28 and DetZero 90.24 / 67.61 against the same human result.
- **Careful.** Five sequences, vehicles, up to about 75 m, dense lidar. "Better than humans" does not carry over to our range, classes or occlusions. [I]
- **For us.** Label a few clips twice, independently. The difference between two people is the ceiling of any score. Without it we cannot say whether 1 m F1 of 0.9 is good or finished. Cost: E plus human time. **New**, belongs to G-2.

---

# PART C. Judgement

## C1. Top 8, ranked by value, cost and certainty

| # | Do this | Why here | Cost | First gate | IDs |
|---|---|---|---|---|---|
| 1 | **Measure the whole chain on manual labels:** raw model, after tracker, final label. By class, range, speed, point count. Add double-labelled clips and the 15 Hz / training-rate test | Decides everything below. Costs no training | E | None | G-1, G-2, F-99 |
| 2 | **Rigid size per track, per-attribute smoothing, checked gap filling** behind the existing tracker | Most repeated result in the offboard papers; no training | E | Perfect-size and perfect-centre oracle shows room | G-3, OPP-05 |
| 3 | **Check, then fix lidar time for moving objects** | A possible error of metres that bends labels, model and ruler together | E, then 1T | Lengthwise error grows with speed | F-157, F-58, F-93 |
| 4 | **Repairs + averaged weights + basic augmentation** in one bundle, with the bundle and "bundle without augmentation" as arms | Known defects, missing standard practice, and needed before test-time augmentation | 1-2T | Overlay tests pass | G-6, new |
| 5 | **Lidar heatmap queries + refinement in each layer** | Best-supported model change for recall and new objects | 1T | Misses lie far from queries | G-7 |
| 6 | **3 to 5 sweeps, past and future, with point time** | Uses the offline advantage in the model; clear saturation tells us to stay small | 1T | Enough objects gain points | G-5 |
| 7 | **Post-hoc quality per box and track**, used for ignore bands, loss weights and choosing what humans see; one human box per track | Cheap; improves the student and the next label round | E, then 1T | Beats the raw score in AUROC | OPP-26, OPP-20, new |
| 8 | **Learned track refiner** from points and boxes | Best proven gain in box quality and for the student, but needs clean tracks and enough manual tracks | 1T (small) | Room left after step 2 | new |

Just below the line: checkpoint ensemble (G-4), stride-2 lidar map and pillar fix (OPP-25), learned fusion weights (OPP-08), foundation camera backbone (OPP-12).

The ranking is my judgement. The order of 4 to 8 should change with the result of step 1. If misses dominate, 5 and 6 go first. If box error dominates, 2, 3 and 8 go first.

## C2. Target picture in three stages

```
 sensors ──> detector ──> backward + forward tracker ──> track refinement ──> quality ──> labels
 (point       (stage 2)     (exists today)                (stage 1: rules     (stage 1)     │
  time kept)                                               stage 3: learned)               │
     ▲                                                                                     ▼
     └──────── next training round <── human check of the most doubtful tracks <───────────┘
```

**Stage 1: get more from what exists. No training.**
- Runtime facts settled: lidar NaN, camera start weights, frame rates.
- One report on manual labels for each stage of the chain.
- Rigid size, smoothing, gap filling; quality model per box.
- *Useful alone:* better labels from the current checkpoint, and a trusted score.
- *Done when:* the final label beats the raw model on manual labels in every main class, and no added false objects outweigh recovered ones.

**Stage 2: a detector built for offline use. Two to four trainings.**
- Repairs, averaged weights, augmentation. Then heatmap queries with refinement. Then few sweeps in both directions with real point time.
- Finish on manual labels. Uncertain labels go to an ignore band.
- *Useful alone:* a better detector even with the old tracker.
- *Done when:* each step wins on manual labels with a second seed.

**Stage 3: a labelling system that learns.**
- Learned track refiner. Ensemble of the best checkpoints. Larger camera backbone if stage 1 shows far misses that lidar cannot see.
- Humans correct one box per doubtful track; the correction feeds refiner and detector.
- *Useful alone:* the refiner also works on the old detector's boxes.
- *Done when:* the student improves with the new labels, all else equal. That is the real goal.

Keep each part separate: the refiner, quality model and smoother read boxes and points and write boxes. None of them should import the detector. The ONNX limit then concerns only the detector.

## C3. Five popular ideas that do not fit now

1. **Rewrite to dense BEV fusion** (BEVFusion family). Sparse designs reach similar or better results in the papers above, a dense camera BEV over 288 x 96 m is heavy, and temporal memory and tracking would be rebuilt.
2. **Swap the lidar backbone for a transformer or state-space model first.** Good papers, but nT, an export risk, and blind to our known defects. The pillar pooling and the unused fine map are cheaper to test.
3. **Vision-language or open-vocabulary models as the main labeller.** Far below supervised quality, weakest in depth and yaw, which is exactly what our image checks also cannot see.
4. **Separate models for parked and moving objects.** CTRL measured no gain. It adds a classifier that can be wrong.
5. **Learned end-to-end identity (more MOTR-style tracking loss).** Offline, association with the future is easier and can be debugged. [Immortal Tracker](https://arxiv.org/abs/2111.13672) traced nearly all vehicle ID switches of one tracker to tracks that were ended too early [R]: that is a rule, not a learning problem.

## C4. Does the literature support G-1 to G-7?

| Plan | Verdict | Comment |
|---|---|---|
| G-1 runtime checks | **Supported, extend** | Add: is per-point time available at the source; production frame rate; is the backward pass on in the current label version |
| G-2 score on manual labels | **Strongly supported, extend** | Self-training papers show why auto labels cannot be the ruler. But manual labels may carry the time error too, and about half overlap training data [D]. Add double labelling and a speed split |
| G-3 offline association | **Supported, but the premise is incomplete** | Backward + forward already exists behind the model. Reframe: measure it, then add rigid size, smoothing and refinement. The merge alone may give little (BiTrack) |
| G-4 augmentation at test time and ensemble | **Partly contradicted** | The gains come from models trained with those augmentations. Do the checkpoint ensemble now, flips after B7. Merge before tracking |
| G-5 multi-sweep | **Supported with a limit** | 3 to 5 sweeps. More smears or saturates. Fix density-dependent pooling and point time in the same step |
| G-6 repairs | **Supported, too narrow** | Add basic augmentation and rare-class sampling. Expect small gains from near/far denoising alone |
| G-7 queries and refinement | **Supported, move up** | Ahead of G-5 if step 1 shows recall as the main loss |
| "Not now": camera backbone | **Agree** | After F-94 and F-11 |
| "Not now": height-aware lidar | **Agree, one exception** | Test the stride-2 map early |
| "Not now": identity-aware assignment | **Agree** | See C3, point 5 |

## C5. What I could not settle

**About our system**
- Is the backward pass active for the current labels? Which part of the final quality comes from it?
- Do training and production really run at 0.467 s and 15 Hz? Does production skip frames for the memory?
- Is per-point time still in the raw data, or lost earlier?
- Did the last real training load camera start weights?
- How many manual *tracks* (not frames) exist to train a refiner?
- Do the manual labels share the time error of fast objects?

**About the literature**
- Fusion4DAL: not readable, no numbers.
- No paper found with our mix: lidar + cameras, 200 m range, query memory, trained mostly on its own auto labels.
- No range split for large against small camera backbones in fusion.
- Most offboard results are lidar only, about 75 m, few classes.
- Very recent papers (2602, 2605, 2608, 2609) are preprints and partly inconsistent. Co-Fusion4D's text and table disagree on its own gain.
- How FastPillars defines its pooling was not checked; I only state that our softmax runs over channels.
- Items marked [S] and † need a proper read before anyone builds on them.
