# Literature study: online 1-camera + 5-radar sparse detector (S1, R1)

Date 2026-12-28. Nothing was trained or run. The code was only read.

## 0. How to read this

**Evidence tags**
- **[read]** number or statement taken from the paper page or PDF. Most HTML pages were read through an extraction tool, so check a number in the paper before quoting it outside the team.
- **[pdf]** read directly in the PDF text.
- **[snippet]** seen only in a search result. Not verified.
- **[code]** I read the code. **[doc]** taken from our own design docs, not re-read in code.
- **[inf]** my inference. **[not verified]** no source read.

**Default setting of quoted gains:** nuScenes val, 6 cameras, ResNet-50, 256x704 image, about 50 m range. "a/b" means mAP/NDS in points. Other settings are named.

**Three reasons to discount every gain below**
1. Our rig has one front camera and five radars. Papers have six cameras and sparse radars.
2. Published baselines are often weak or trained briefly. Single-run differences below about 0.5 points are weak evidence.
3. Our labels are mostly automatic. No paper here has the same label errors.

**Path aliases**
`MM/` = `xtorch_usecases/src/xtorch_usecases/multimodal/`, `SD/` = `MM/tasks/sparse_detection/`, `TC/` = `MM/configs/model/sparse_detection_temporal/task_config.py`, `S1/` = `MM/configs/model/sparse_detection_temporal_1v5r/model.py`, `R1/` = `MM/configs/model/release_temporal_1v5r/model.py`, `RT/` = `MM/configs/model/release_temporal/model.py`, `PAR/` = `SD/sparse_detection_parameters.py`, `RPV/` = `MM/components/radar/nn/voxelizers/radar_pypillars_voxelizer.py`, `ADEF/` = `xtorch_common/src/xtorch_common/datasets/alliance/definitions.py`.

---

## PART A. What is used today

| Component | What the code does | Published relative | Deviation that matters |
|---|---|---|---|
| Camera backbone, neck | YOLOv4-tiny-style CNN with ReLU6, modified BiFPN; trifocal variant outputs strides 16 and 32, 64 channels (`RT/` ~702-713) [code/doc] | YOLOv4-tiny, BiFPN (EfficientDet) [not verified] | The head samples **only one stride-32 map**. Papers use ResNet-50 or larger. Our stride-32 cell is 0.78 deg (trifocal) or 1.55 deg (mono) [doc]: at 100 m that is 1.4 m or 2.7 m across [inf, arithmetic] |
| Radar input | 10 values per point: x_rel, y_rel, x, y, z, range from **ego** origin, point count, radial velocity over ground, RCS, delta_t (`RPV/`, `ADEF/`:62-68). 6 scans per sensor, 0.6 s window [code] | PointPillars-style input; [RCBEVDet](https://arxiv.org/html/2403.16440), [CRN](https://ar5iv.labs.arxiv.org/html/2304.00670) also accumulate scans | Doppler is a scalar with **no line-of-sight direction**. Sensor id is loaded but used only for filtering. No SNR or quality field. Old scans are not corrected for object motion: 20 m/s over 0.5 s is a 10 m smear |
| Radar encoder | Pillars 0.5 m, max 10 points each, 10,000 pillars; point MLP and scatter, ResNet + FPN; 288x96x64 map at 1 m; QAT here only [code/doc] | PointPillars | Plain dense 2D CNN: good for the NPU. No RCS-aware scatter |
| Learned queries | 256 free reference points, zero content (`SD/fusion_head.py`:721, 922-926) [code] | DETR3D, [StreamPETR](https://arxiv.org/pdf/2303.11926) | Content is zero, so all start-up information is position |
| Radar queries | 32 peaks of an auxiliary heatmap, 2 m grid, 9x9 max pool (8 m spacing), score >= 0.01, else parked at the origin (`SD/head.py`:241-319) [code] | CenterPoint-style heatmap; image proposals in [Far3D](https://arxiv.org/html/2308.09616v2); [ConFusion](https://arxiv.org/html/2604.25574v1) | **Position only, zero content.** 8 m spacing merges neighbours in dense traffic. Weak peaks collapse onto the ego origin |
| Camera queries | None. An image focal head exists for training only (`SD/head.py`:403) [code] | Focal-PETR head; Far3D uses such boxes as queries | The 2D result is computed in training and then thrown away |
| Fusion sampling | One learned 3D offset point per query per layer; bilinear from camera and radar map; **fixed sum** (`SD/deformable_cross_attention.py`) [code] | DETR3D, [Deformable DETR](https://ar5iv.labs.arxiv.org/html/2010.04159), [Sparse4D](https://ar5iv.labs.arxiv.org/html/2211.10581) | Papers use 4 points (Deformable DETR) or 13 keypoints (Sparse4D). No per-query sensor weight. Out-of-view camera adds a constant, not zero |
| Decoder | 4 layers, C=256, FFN 2048 with BatchNorm and ReLU6, shared prediction head [code] | DETR family; papers use 6 layers | **No reference refinement**: every layer gets the same reference point, output is ref + clip(delta, 10 m). Memory enters from layer 1 |
| Temporal memory | Last frame's top 192 tokens, moved by ego pose and v*dt, detached [code] | StreamPETR; [Sparse4Dv2](https://arxiv.org/pdf/2305.14018) | One frame instead of a queue. **dt and ego motion move the position but are never given to the network** (no MLN). No type embedding for memory |
| Box | x, y, z, log size, sin/cos yaw, vx, vy, ax, ay, yaw rate, lights [code] | Sparse4D / CenterPoint style | Extra motion terms. Lights have weight 0 |
| Class head | 4 parent classes plus 7 subclasses, sigmoid [code] | Focal-loss DETR | Score is class confidence only |
| Quality head | Centerness and yawness head **exists** (`SD/fusion_head.py`:1489-1522; losses `SD/fusion_head_loss.py`:842-914) but is off (`PAR/`:207) [code] | [Sparse4Dv3](https://arxiv.org/pdf/2311.11722) | Off. Its losses are not in the list used for uncertainty weighting (`SD/task.py`:833 on), and decode does not multiply the score by it (`SD/fusion_head.py`:127-180) |
| Assignment | Hungarian one-to-one per layer; focal cost + L1; bias -1.25 for the 192 memory slots (`TC/`:500) [code] | DETR | The memory bias is our own. No one-to-many branch |
| Ignore handling | Unmatched predictions near an ignore box get no class loss: polar tolerance, containment, or 2D overlap (`SD/fusion_head_loss.py`:554-676, 741-742) [code] | KITTI-style "do not care" | Good tool, and just what R-2 needs. It is not applied in DN (`:1191`) |
| Losses | Focal alpha 0.4 gamma 1, class 2.0; Smooth-L1 on xyz; L1 rest; uncertainty weighting; image head 2/5/2/10 [code] | StreamPETR, Focal-PETR, Kendall weighting | Sum of many terms on different normalisation, so effective weights are hard to read |
| Denoising | 10 groups, centre noise inside the box, background if an axis exceeds 0.7 (about 66 % negatives) [code/doc] | DN-DETR, DINO [not verified] | Negatives lie **inside** the object. For a pedestrian this is 0.2-0.3 m from the centre (F-124). No range scaling, no temporal DN. Motion loss also on negatives (F-49) |
| Sensor dropout | p=0.1, radar only, held for 11 calls [code] | [CRN](https://ar5iv.labs.arxiv.org/html/2304.00670), [CramNet](https://ar5iv.labs.arxiv.org/html/2210.09267) | Camera is never dropped. The guard does not fire at batch >= 2 (F-56). Boxes outside the camera are removed, not ignored (F-64) |
| Augmentation | **None.** The only entry is commented out: `train_transforms=[]` (`RT/`:556, 1538; `R1/`:444) [code] | StreamPETR and Sparse4D use image and BEV augmentation [not re-checked in this session] | Largest plain gap to standard practice |
| Schedule | AdamW 1e-3, cosine; S1 5 epochs, R1 8; 10-frame sequences; batch 16 [code/doc] | StreamPETR 24 epochs on far fewer frames | Fixed frame gap. StreamPETR randomly skips one frame |
| Tracking | Id inherited by the propagated query; birth 0.35, keep 0.25, 4 misses [code] | Sparse4Dv3 (birth threshold 0.25, decay 0.6) | No confidence decay. Miss count is in **frames**, so its time changes with the rate |
| Weight averaging | None in this use case [code, grep] | EMA is common in DETR work | R-5 |
| Occupancy (R1) | Joint occupancy head; loss weight 42 detection, 12.2 occupancy [code] | [Doracamom](https://arxiv.org/html/2501.15394v3) | Separate BEV range and camera variant |
| Quantisation | Post-training 8 bit with hand-set 16-bit islands; QAT only in the radar encoder [doc] | [FQ-PETR](https://arxiv.org/html/2502.15488v3), [PTQAT](https://arxiv.org/html/2508.10557v1) | Override keys move when operators are added |

### A.1 New defect found while reading (not in the register as far as I found)

**Radar query content would be read from the wrong place.** In `SD/head.py`:307-316 the sampling grid is built in (x, y) order. The decoder samples radar maps in (y, x) order (`SD/deformable_cross_attention.py`:358, `keypoints_yx`). `grid_sample` takes the last map axis first, and the map is [B, C, X, Y] (`MM/components/radar/deep_radar_encoder.py`, class docstring). So the pooling would swap the axes.

- Effect today: none. `radar_query_roi_pooling` is False (`PAR/`:214).
- Effect in R-4 step 2 ("radar-query content"): the test would fail for a wrong reason and kill a good idea.
- The same map goes to the decoder (`SD/head.py`:473, 482), so both readers should use one order.
- Existing tests (`test_fusion_head_radar_queries.py`) check shapes, zero content and projection, not the sampled position.
- Check too: the grid is scaled by the **detection range** (`SD/head.py`:193-194), not by the radar map extent. If the two differ in a config, positions are also shifted or stretched. Not checked.
- Status: static reading, high confidence, not executed. **First action:** a unit test with one hot cell at a non-symmetric position.

---

## PART B. What the literature offers

Each entry: **Idea / Gain / Transfer / Code / Training / Export / Kill test / ID.**
A kill test is the cheapest check that can stop the idea.

### B1. Localisation and decoder

**B1.1 Reference refinement per layer**
- Idea: each decoder layer moves the reference point, and the next layer samples at the new place. Later layers then read evidence at the object, not at the first guess.
- Gain: [RCTrans](https://arxiv.org/html/2412.12799v1) 48.2/56.4 to 49.7/57.2 [read], camera + radar, the closest published match. [Deformable DETR](https://ar5iv.labs.arxiv.org/html/2010.04159) COCO 43.8 to 45.4 AP [read].
- Transfer: likely. We sample one point per layer, so a wrong place costs more than in the papers [inf]. The learned offset can already follow the object in part, which lowers the gain [inf].
- Code: `SD/transformer.py` layer loop, `SD/fusion_head.py` `PredictionHead.forward`.
- Training: one full run. Export: small additions, static. Quantised position is passed on 3 times, so keep it 16 bit; check the override keys.
- Kill test: on saved outputs, measure position error per layer and the distance from sampling point to final centre. If the point is already on the object, stop.
- ID: **R-4, OPP-09.**

**B1.2 More sampling points**
- Idea: sample several points per object, some fixed on the box, some learned.
- Gain: Deformable DETR K=1 to 4: 41.4 to 42.3 AP [read]. Sparse4D learned keypoints: mAP unchanged 43.2, NDS 53.3 to 53.7, mostly yaw [read].
- Transfer: helps long vehicles and yaw more than the 1 m F1 [inf].
- Code: `SD/deformable_cross_attention.py` `PositionPredictor`. Export: linear cost in sampling. Training: one run.
- Kill test: share of the loss that is yaw or large-vehicle centre error. If small, stop.
- ID: **OPP-14**, after R-4.

**B1.3 Range-aware radar gathering**
- Idea: each query gathers radar over an area, weighted by distance, because camera depth error grows with range.
- Gain: [SpaRC](https://arxiv.org/html/2411.19860v2) 40.7/51.4 to 43.8/53.5 [read]; range term about 41.9 to 44.8 mAP [read, table layout unclear]. On truck data to 150 m, the full method raises mAP 10.7 to 22.5 [read].
- Transfer: the problem is ours exactly. The operator (query to raw points) is not NPU friendly. A static version is possible: 4 to 8 radar samples along the camera ray, spacing proportional to range [inf].
- Code: `SD/deformable_cross_attention.py`, radar branch only. Training: one run. Export: a few more bilinear samples.
- Kill test: for missed far objects, is there a radar peak on the same ray within 10 % of range? If rarely, stop.
- ID: **new**, near OPP-14.

**B1.4 First layer without memory**
- Idea: layer 1 sees only current-frame queries, later layers add memory, so new objects are not suppressed.
- Gain: [Sparse4Dv2](https://arxiv.org/pdf/2305.14018) 38.4 to 41.9 mAP [pdf].
- Transfer: uncertain; part of their gain comes from how many anchors survive layer 1 [inf].
- Code: attention mask in `SD/transformer.py`. Export: fewer tokens in layer 1. Training: one run.
- Kill test: compare recall on an object's first frames with later frames, and with memory cleared. No gap, stop.
- ID: **new**, near OPP-18.

**B1.5 Train deep, deploy shallow**
- Idea: train six layers and drop the last ones on the device.
- Gain: RCTrans, 3 layers at inference: 50.9/58.6 when trained with 6, 49.2/56.8 when trained with 3 [read].
- Transfer: good. Code **already exists** (`drop_last_decoder_layers`, `SD/transformer.py`:262, 300).
- Training: one longer run. Export: none, or a latency gain.
- Kill test, free: evaluate layer 3 output of today's model. If layer 3 is close to layer 4, a layer can go and pay for B1.2 or B2.1.
- ID: **new**.

**B1.6 Decoupled attention**
- Idea: concatenate content and position in attention instead of adding them.
- Gain: Sparse4Dv3 44.7/54.8 to 45.8/55.1, AMOTA .445 to .472 [pdf].
- Transfer: plausible. Export: attention width doubles; this is the costly part of our decoder [inf]. Code: `SD/transformer.py`.
- Kill test: device latency of an untrained wide layer.
- ID: **new**, later.

### B2. Query sources

**B2.1 Camera proposals as queries**
- Idea: turn 2D detections plus a depth guess into 3D queries. Far objects are easy in 2D and hard to hit with fixed 3D queries.
- Gain: [Far3D](https://arxiv.org/html/2308.09616v2) (Argoverse 2, 150 m) 20.3 to 22.4 mAP; adding 92 plain queries instead was 1.5 worse [read].
- Transfer: strong at range. We have one camera, so a small fixed top-K is enough. Depth is the weak point. With radar, place the query at the radar peak on the ray, else at 2 depths [inf].
- Code: `SD/head.py` (keep the focal head at inference), query builder in `SD/fusion_head.py`.
- Training: one run. Export: focal head and a second top-k on the device; medium risk.
- Kill test, no training: count missed objects that have a 2D focal-head hit but no query within 4 m. Below about 10 % of misses, stop.
- ID: **new**.

**B2.2 Content for radar queries**
- Idea: start a radar query with the radar feature at its peak, not with zero.
- Gain: [ConFusion](https://arxiv.org/html/2604.25574v1) mixed query sources with content 54.14/61.33 to 54.88/61.66 [read]. Content alone was not isolated.
- Transfer: good, but the query can sample the same feature in layer 1, so the gain is probably small [inf].
- Code: `SD/head.py`:307-316. **Fix A.1 first.** Training: ride with R-4 only as its own arm. Export: one more sample.
- Kill test: how often is a radar query the matched one? If learned queries win nearly always, look at why first.
- ID: **R-4 step 2, OPP-31**.

**B2.3 Better query layout**
- Idea: place start points by range and angle, not freely.
- Gain: [RaCFormer](https://arxiv.org/html/2412.12725v2) 42.4/52.4 to 44.7/53.8 [read, table partly unclear].
- Transfer: good for a front sector. Our points are learned from random start values. Code: init at `SD/fusion_head.py`:721. Export: none.
- Kill test: plot the trained 256 points. If they already follow the field of view, stop.
- ID: **new**, cheap ride-along.

### B3. Radar input

**B3.1 Doppler with direction**
- Idea: split radial velocity into x and y parts using the line of sight, so the network knows which way it points.
- Gain: [RadarPillars](https://arxiv.org/html/2408.05020v1) (View-of-Delft, one radar) 39.5 to 43.3 mAP; without ego-compensated velocity 7.2 lower [read].
- Transfer: likely stronger for five radars, since one cell can mix lines of sight from two sensors [inf]. Two steps: (a) angle from the ego origin, no new input signal; (b) angle from the true sensor position, needs mounting poses. Step (a) is wrong mostly near the car.
- Code: `RPV/` feature list and `ADEF/` statistics; the device-side voxeliser must match. Training: encoder and head. Export: input channels change, so it is an interface change.
- Kill test: radar-only head on a small subset, with and without. Offline: fit velocity per labelled object from its points, with and without direction.
- ID: **OPP-31, W47-R**. Step (a) does not need gate R0.

**B3.2 RCS-aware spreading**
- Idea: strong reflections come from large objects, so spread their feature over more cells.
- Gain: [RCBEVDet](https://arxiv.org/html/2403.16440) 42.6/54.3 to 44.5/55.7 [read]. [RobuRCDet](https://arxiv.org/html/2502.13071v1) learned spreading 42.4/54.3 to 46.1/54.9 clean and 23.9/28.5 to 29.4/33.6 corrupted (ResNet-18) [read].
- Transfer: weaker. nuScenes radar is very sparse; five denser radars and a CNN already spread [inf]. Export: data-dependent radius is bad; three fixed kernels chosen by RCS bin are fine.
- Code: radar pillar encoder. Training: one run.
- Kill test: share of labelled far vehicles covering fewer than 2 pillars. ID: **new**, low.

**B3.3 Quality fields; ghosts and clutter**
- Idea: give the network SNR or ambiguity information, or a ghost score.
- Gain: [Radar Ghost Dataset](https://arxiv.org/html/2404.01437v1): 40-60 % of false positives linked to ghosts; without Doppler the F1 for one ghost type is under 5 % [read]. [Doracamom](https://arxiv.org/html/2501.15394v3) uses SNR and power as input, not isolated [read].
- Transfer: true problem, sensor specific. Give it as a **feature, not a filter**: our earlier notes cite [Simple-BEV](https://arxiv.org/html/2206.07959), 53.7 to 55.7 IoU with the outlier filter off [doc].
- Code: `ADEF/`:62, `RPV/`. Export: interface change.
- Kill test: gate R0 (does the vehicle interface deliver the fields). Then the share of confident false positives that sit on radar returns with no lidar support.
- ID: **W47-R**.

**B3.4 Motion smear of old scans**
- Idea: move old points by the object's motion, or use fewer scans.
- Gain: RadarPillars 1/3/5 frames 46.0/50.4/50.7 mAP [read]: most of the gain comes by 3. [4DR360](https://arxiv.org/html/2607.09629) (truck data) Doppler on top of state memory 49.06/52.28 to 49.57/52.97 [read].
- Transfer: radial velocity corrects only the radial part. Good for traffic ahead, poor for crossing traffic [inf].
- Code: `RPV/`. Export: preprocessing only.
- Kill test, no training: does position error grow with object speed? If flat, the network already handles it. ID: **OPP-31**.

### B4. Score quality, supervision, denoising

**B4.1 Turn on the quality head**
- Idea: predict how well the box is placed and multiply it into the score, so well-placed boxes rank first.
- Gain: Sparse4Dv3 centerness 46.2/55.7 to 46.3/55.4, mATE .581 to .563; with yawness 46.9/56.1, mATE .553 [pdf]. Centerness alone made yaw worse (.454 to .517).
- Transfer: good for mAP and for a 1 m F1. mAP gain is modest in the source. Label position noise limits it: the target is the error to an automatic label.
- Code: `PAR/`:207; add the losses to `SD/task.py`:833 on (else F-22); multiply in `SD/fusion_head.py`:127-180. Thresholds 0.35 and 0.25 must be tuned again, since the score scale drops.
- Training: head only first, frozen model [inf]. Export: one small MLP.
- Kill test, no training: **oracle re-ranking.** Multiply each saved score by exp(-error to label) and recompute mAP and F1. This is an upper bound. Small bound, stop.
- ID: **OPP-15, F-22**; feeds R-6.

**B4.2 One-to-many supervision**
- Idea: extra training-only queries match each label several times. More positives, better features.
- Gain: [OM study](https://arxiv.org/html/2407.16955) alone 41.8/51.7 to 42.8/52.1, and +0.9/+0.5 on its full model; no benefit seen together with its temporal module [read]. [H-DETR](https://arxiv.org/pdf/2207.13080) on PETRv2, 50.68 to 52.38 NDS at 36 epochs, memory 7.2 to 11.2 GB [pdf].
- Transfer: training only. Several auxiliary losses already exist here, so expect the lower end [inf]. More positives on wrong labels also repeat the label error: do R-2 first.
- Code: extra group in `SD/fusion_head.py`, masks in `SD/transformer.py`. Export: none.
- Kill test: 1-epoch arm from a checkpoint. ID: **OPP-24**.

**B4.3 Range-aware and contrastive denoising**
- Idea: scale noise with range and put negatives in a ring outside the object.
- Gain: Far3D 23.4 to 24.4 mAP; log-range offsets beat fixed ones, 24.4 against 23.7 [read].
- Transfer: good, and our negatives inside the object are a clear mismatch (F-124). Code: `SD/denoising.py`. Export: none. After F-23 and F-49.
- Kill test: on saved outputs, count false positives by distance to the nearest label. No ring at 1-5 m, stop.
- ID: **OPP-06, OPP-16**.

**B4.4 Temporal denoising**
- Idea: carry noisy label queries from frame to frame, so the network learns to keep identities.
- Gain: [TQD-Track](https://arxiv.org/html/2504.03258v2) AMOTA .493, static DN .496, temporal .515 [read]. Sparse4Dv3 45.8/55.1 to 46.2/55.7, but AMOTA .472 to .457 [pdf].
- Transfer: evidence on tracking is **mixed**. Code: `SD/denoising.py`, memory. Export: none.
- Kill test: share of lost F1 from track breaks. ID: **OPP-22**.

**B4.5 Uncertainty output**
- Idea: predict a variance for depth and train with a likelihood loss.
- Gain: [CRAFT](https://arxiv.org/pdf/2209.06535) uses depth variance to rescale confidence [snippet]. [Query2Uncertainty](https://arxiv.org/pdf/2605.05328) does it for queries [snippet]. No gain read.
- Transfer: useful for AEB-type consumers more than for mAP [inf]. It overlaps B4.1; do that first. Code: prediction head. Export: more outputs.
- Kill test: bin saved errors by score and range. If range alone explains the error, use a table. ID: **OPP-26**.

### B5. Labels and teachers

**B5.1 Labels the sensors cannot see**
- Idea: do not punish or teach the model on objects with no camera or radar evidence.
- Gain: **no controlled study found** after four searches. Closest: K-Radar documentation says marking radar-invisible labels helps ([repository](https://github.com/kaist-avelab/k-radar)) [snippet], and the published RTNH+ gain mixes it with two other changes [snippet]. nuScenes evaluation removes labels without any lidar or radar point ([rules](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/detection/README.md)) [read].
- Transfer: the mechanism is sound, the size is unknown. Danger: "no radar point" is not "invisible"; the camera may see it.
- Code: ignore path exists (`SD/fusion_head_loss.py`:554). Export: none.
- Kill test: the R-2 measurement itself. ID: **R-2, F-64**.

**B5.2 Dense labels from the lidar teacher**
- Idea: a strong lidar model labels frames that have no labels.
- Gain: [LiDAR pseudo labels](https://ar5iv.labs.arxiv.org/html/2208.07137) (KITTI, one camera, car, IoU 0.7): 19.07 to 26.00 AP with 25k more frames; same frames, teacher labels 18.10 against human 15.80 [read]. They delete boxes under 0.7.
- Transfer: good principle. Their extra frames add new scenes; ours are mostly neighbours of labelled frames, so expect less [inf]. Low-score boxes should become **ignore**, not deleted [inf].
- Code: data side. Export: none.
- Kill test: same number of training frames, half dense neighbours against half new recordings. ID: **R-7, OPP-29**.

**B5.3 Distillation**
- Idea: the student copies the teacher's features or soft outputs.
- Gain: [RCTDistill](https://arxiv.org/html/2509.17712v1) 47.1/55.0 to 51.0/58.4 [read]. [CRKD](https://arxiv.org/html/2403.19104v1) response only 44.9/55.9 to 45.7/56.7; all 46.7/57.3; by range +3.05 at 0-20 m, +0.40 at 20-30 m, +1.03 at 30-50 m [read]. [IMKD](https://arxiv.org/html/2512.15581) response only 46.5/55.3 to 47.68/57.31 [read]. [Future-frame teacher](https://arxiv.org/html/2512.08247) on StreamPETR 45.0/55.0 to 46.3/56.3 [read].
- Transfer: the large gains are for dense BEV students. Ours is sparse; the 1.3 point case fits best. Far gains are small.
- Code: new loss, teacher outputs stored per frame. Export: none.
- Kill test: teacher against student recall on the student's misses, by range and by visibility. ID: **OPP-29**, after R-7.

### B6. Time and rate

**B6.1 Train at 2 Hz, run faster**
- Idea: a temporal model learns the frame gap it was trained on.
- Gain or loss: [ASAP](https://arxiv.org/html/2212.08914): BEVFormer .415 mAP at 2 Hz input, .341 at 12 Hz with a short gap, .410 at 12 Hz when the gap stays 0.5 s; velocity error .397 to .699 [read]. Against that, StreamPETR reports only slight loss when its interval changes from 5 to 1 on Waymo [pdf].
- Transfer: open. Both are camera-only. Our motion step uses real dt, which helps. Miss tolerance in frames and memory statistics do change [code].
- Code: `S1/` sampling, memory, track rules. Export: interleaved memory states cost state size only.
- Kill test, no training: run the same checkpoint at 2 Hz and at the vehicle rate, score on the same time stamps. ID: **OPP-33, W37**.

**B6.2 Condition memory on dt and ego motion (MLN)**
- Idea: a small layer scales the memory feature using pose, speed and dt.
- Gain: StreamPETR ego pose +2.0/+1.8, dt and speed +0.4/+0.4 [pdf]. [LASP](https://arxiv.org/html/2504.19115v1), streaming mAP: no alignment .327, MLN .343, dt-based form .353 [read].
- Transfer: smaller for us. We already move positions, and StreamPETR's own explicit version gave no gain, so content conditioning is the missing part [inf]. dt is constant in training, so **it is useless without varied gaps**.
- Code: memory path in `SD/fusion_head.py`. Export: a few linear layers. Training: with frame skipping.
- Kill test: B6.1. No rate loss, drop the dt part. ID: **OPP-18**.

### B7. Robustness, training, deployment

**B7.1 Sensor dropout**
- Idea: drop a sensor in training so the model does not depend on it.
- Gain: CramNet (RADIATE, p=0.2) 60.20 to 62.07 AP [read, table marks unclear]. RCTrans car mAP with 0/1/3/6 cameras dropped: 73.4/71.9/68.8/20.3; radar dropped 0/1/3: 72.2/71.6/62.5 [read].
- Transfer: losing our only camera is their "6 dropped" case: a collapse to about a quarter. Radar cannot replace it. Report that case, do not promise it.
- Code: dropout class; per-radar dropout exists but is unused [doc]. Export: none.
- Kill test: evaluate today's model with each radar off. ID: **R-3, OPP-33**.

**B7.2 Camera-confidence weighting**
- Idea: trust radar more when the image is poor.
- Gain: RobuRCDet weather module in CRN: rain 47.3/56.1 to 48.0/57.5; night 25.2/33.3 to 25.9/33.6 [read].
- Transfer: our fixed sum cannot do this. A learned two-way gate per query is small. Code: `cross_attn_compute_weights` in the fusion module. Export: small.
- Kill test: day/night score gap by range. ID: **new**, near OPP-33.

**B7.3 Weight averaging (EMA)**
- Idea: evaluate a running average of weights, which smooths late training noise.
- Gain: [OD-DETR](https://ar5iv.labs.arxiv.org/html/2406.05791), COCO, 24 epochs: DINO 50.4, its EMA 50.7 [read]. **Only +0.3 AP.**
- Transfer: expect small. It may also cut run-to-run noise, which helps every other test [inf]. BatchNorm buffers and quantiser state need care.
- Code: training loop callback. Export: none.
- Kill test, no training: average the last few saved checkpoints. ID: **R-5**.

**B7.4 Quantisation**
- Idea: find the layers that break in 8 bit and fix or fine-tune only those.
- Gain: FQ-PETR: 8-bit StreamPETR 49.51 to 18.72 mAP, fixed 49.44 [read]. PTQAT: SparseBEV at 4-bit weights float 45.4, PTQ 30.5, full QAT 43.6, partial 44.6 [read].
- Transfer: their main cause, a camera-ray position code with a large range, does not exist here. Our 16-bit islands cover the decoder. The 4-bit result says little about our 8/16-bit case.
- Code: quantiser config. Kill test: float against device score, same frames, per output. Under 0.5 points, stop. ID: existing quantisation work.

**B7.5 Augmentation**
- Idea: flip and scale the scene and image in training.
- Gain: [PQR3D](https://arxiv.org/html/2609.32163v1) BEV flip 48.2/57.7 to 48.6/58.2 as its last step [read].
- Transfer: with one camera, a flip must mirror image, calibration, radar, Doppler and labels together. Our data set is much larger, so gains shrink [inf]. Traffic side and lane rules also flip.
- Code: `train_transforms` is empty; mirroring and affine classes exist in `xtorch_common/.../augmenter/`. Export: none.
- Kill test: train/val gap. No overfitting, low priority. ID: **new**.

**B7.6 Detection with occupancy (R1)**
- Idea: one shared network for both tasks.
- Gain: Doracamom (6 cameras, 6 radars) detection 37.16 to 37.84 mAP when occupancy loss is added [read]. [CTAB](https://arxiv.org/html/2604.12918v1) 45.3/56.8 detection only, 44.4/55.7 joint, but not a controlled pair [read].
- Transfer: sign not settled. Code: loss weights in `R1/`.
- Kill test: gradient angle between tasks on the shared layers over a few hundred steps. ID: **new**.

### B8. What fusion papers say about range

- [CRN](https://ar5iv.labs.arxiv.org/html/2304.00670) car mAP at 0-30 / 30-60 / 60-100 m: camera 65.4/13.7/0.2, radar 36.6/11.6/2.9, lidar 84.3/35.8/4.8, camera + radar 82.6/42.6/7.0 [read]. Far away, radar carries the position.
- [HyDRa](https://ar5iv.labs.arxiv.org/html/2403.07746) with **front cameras only** (3): 32.1/44.4 to 41.2/53.6, mATE .737 to .493 [read]. The nearest rig to ours, but a dense depth-lifting design.
- [CRT-Fusion](https://arxiv.org/html/2411.03013): motion-guided time fusion 48.9/56.1 to 50.0/57.2, and it hurts a camera-only model (37.8 to 37.3 mAP) [read]. Time tricks need radar speed.
- RaCFormer radar gain by object speed: standing 45.5 to 49.4, over 5 m/s 29.3 to 43.4 mAP [read]. Expect radar work to show in moving objects; split the score that way.
- [RadarDistill](https://arxiv.org/html/2403.05061v3): radar only 8.6 to 20.5 mAP (test), camera + radar 38.3 to 39.6 (val) [read]. Better radar features fade once the camera is there.
- [LET-3D-AP](https://ar5iv.labs.arxiv.org/html/2206.07705): camera-only vehicle AP at IoU 0.5 rises from 20.5 to 43.3 when 10 % depth error is allowed [read]. Much of a camera "miss" is depth error.

**Named in the brief but not read:** RCFusion, SparseFusion3D, DETR4D, and CRAFT beyond a snippet. SparseBEV was seen only as a baseline in other papers. No claim is made about them.

---

## PART C. Judgement

### C1. Top 8 for this model

Order = expected value / cost / certainty. This is judgement, not measurement. Every item starts with a test that needs no training.

| # | Item | Why here | Value | Cost | Certainty | First step |
|---|---|---|---|---|---|---|
| 1 | **Reference refinement** (B1.1, R-4) | Best matching evidence, camera + radar decoder, +1.5/+0.8 | High | 1 run | Medium-high | Error per layer on saved outputs |
| 2 | **Quality head on** (B4.1) | Code exists; acts on ranking, which mAP and F1 use | Medium | Small | Medium | Oracle re-ranking |
| 3 | **Sensor-visibility ignore** (B5.1, R-2) | Mechanism strong, tool exists, helps items 4, 6 and 8 | Unknown, maybe high | Small | Low: no paper | The R-2 count |
| 4 | **Doppler direction** (B3.1) | Large gain on denser radar; step (a) needs no new signal | Medium-high | Interface change | Medium | Radar-only subset test |
| 5 | **Rate check, then frame skipping and MLN** (B6.1, B6.2) | Can lose more than all others gain, and today's 2 Hz score hides it | High in the car, zero on the 2 Hz score | Test cheap | Medium, evidence conflicts | Same checkpoint, two rates |
| 6 | **Range-aware denoising** (B4.3) | Training only, fixes a known mismatch | Medium | Small | Medium | False-positive ring count |
| 7 | **Camera proposals placed by radar** (B2.1) | Best fit to far misses | Medium-high at range | Export work | Medium | Miss count with a 2D hit |
| 8 | **Dense teacher labels** (B5.2, R-7) | Strong principle, less new variety for us | Medium | Data work | Medium | Neighbours against new recordings |

Ride along at almost no cost: EMA (B7.3), layer-3 readout (B1.5), query layout plot (B2.3).

**Suggested order.** Week 0: all no-training tests from saved outputs, plus the unit test for A.1. Then R-3 repair. Then item 1 alone. Then items 2 and 6. Do not put items 1, 2 and 6 in one run: nobody could tell which one worked.

### C2. Popular ideas that do not fit

1. **Point transformers for radar (SpaRC encoder).** Sorting and point attention are data dependent; the NPU needs static shapes. Take the range idea, not the operator (B1.3).
2. **Dense depth lifting and BEV time stacks (CRN, HyDRa, RCBEVDet).** Good numbers, but a second heavy feature map and a different network. Their radar-guided depth idea survives in B2.1.
3. **Long memory queues.** StreamPETR: 0/1/2/4 memory frames give .317/.394/.401/.402 mAP [pdf]. One frame already gets most of it; more state costs export work.
4. **Very large image backbones.** The best published scores use them. They do not meet the latency limit. Use them only in the teacher.
5. **Hard ghost or clutter filters before the network.** They delete true weak returns, and the evidence we have favours keeping points and adding a feature (B3.3).

### C3. Plan R-1 to R-7 against the evidence

| Plan | Verdict | Reason |
|---|---|---|
| R-1 score gap | **Supported** | LET-3D-AP shows that the matching rule alone can double a camera score. Add splits by speed and range |
| R-2 invisible labels | **Not proven, not contradicted** | No controlled study found. Keep it, but call it a hypothesis. Use both sensors to decide visibility |
| R-3 dropout repair | **Supported as repair** | Correctness is reason enough. Expect the gain under sensor loss, not in the normal score. Losing the camera stays unsolved |
| R-4 refinement, then content | **Supported; second step at risk** | Refinement has direct evidence. The content step has none in isolation and **would hit defect A.1** |
| R-5 EMA | **Weakly supported** | The one clean pair found is +0.3 AP on COCO. The plan already compares EMA and raw weights of one run, which is right: keep it as a ride-along and expect a small effect |
| R-6 duplicates, wrong class, inference only | **Partly contradicted** | Papers fix this in training: quality score and contrastive DN. Inference rules are a fair first step, not the end |
| R-7 dense labels | **Supported, size uncertain** | KITTI gain is large but from new scenes. Distillation gains are small beyond 20 m |
| "Rate is not an F1 lever" | **True for the 2 Hz score, risky as a product view** | ASAP shows a clear loss at a new rate for BEV models; StreamPETR shows little. Only our own test can settle it |

### C4. What I could not settle

1. How much sensor-invisible labels hurt training. No study found.
2. Whether a query model with one memory frame suffers at a new rate. Sources disagree, and no multi-rate training paper was found.
3. EMA gain for a 3D temporal detector. Only a 2D COCO pair.
4. Gain of radar-query content alone. Never isolated.
5. Gains for **one** camera. Nearest is HyDRa with three front cameras.
6. Any gain with our automatic label noise.
7. Defect A.1 was found by reading only. I did not run the code. In the use-case tests only `test_fusion_head_radar_queries.py` mentions this path.
8. Device cost of each change. All export remarks are inference.
