# GT at full power: design

Date 2026-12-29, revised after the independent review ([REVIEW.md](REVIEW.md)). Designer: Fable. Thread: [BRIEF.md](BRIEF.md). Inputs: studies [A](studies/A_assets_and_data.md), [B](studies/B_architectures_and_pipelines.md), [C](studies/C_foundation_radar_data.md), [verdict](../literature/verdict.md), [existing GT thread](../configs/gt_lidar_camera/README.md) (stays).
Nothing was trained. Code was read in the reference (`project/`, read-only); six papers were re-opened.
**Marks:** **[checked]** = read by me in the code (`path:line`) or in the paper. **[sample]** = measured by the reviewer and repeated by the main session on the local sample: two moving recordings (a third is parked). It shows a mechanism, **not** a fact about the data set. **[review]** = read by the reviewer, not by me. **[study]** = from a study, not re-read. **[hypothesis]** = inference or guess. Every gain is a hypothesis until measured on our data.
**Paths** as in study A: `GT/` = `xtorch_usecases/.../configs/model/sparse_detection_temporal_ground_truth/`, `XC/` = `xtorch_common/src/xtorch_common/`, `XE/` = `xtorch_extensions/src/xtorch_extensions/`, `SG/` = `loomy_usecases/.../master_table/stream_generators/`, `SEL` = the selection table generator.
**Words:** *life* = one object over the whole recording (class, one size, path, birth, death). *TEST* = the about 1000 manual test sequences: read once per finalist; nothing is trained, chosen, tuned or mined on them. *Unseen set* = manual sequences that the model under test never trained on; it is cut by drive into **FIT** (fit small models), **CAL** (thresholds, calibration) and **GATE** (stop rules and choices; every read is logged). Section 3.7.

---

## 1. Answer in half a page

**How far can we go?** To the point where three things, not the model, decide the score: the noise of the manual labels, objects that no sensor sees in any frame, and time. Published offline chains agree with the official labels of one public data set better than human relabellers do, but only for vehicles, on five sequences, up to 75 m, at 10 Hz, and with the humans ranked by point count [checked; meaning narrowed by the review]. For 100 to 200 m, for camera + lidar + radar, and for velocity error of an offline chain, I found no published bar at all.

**What limits it?** My order [hypothesis], to be replaced by counts:
1. *The ruler.* The error of our manual labels is unmeasured.
2. *Time, now with evidence.* In the sample the lidar points of a moving car sit where the car was when the beam hit it, up to about 0.1 s away from the label time, and the offset **changes from key frame to key frame**. The labels do not follow [sample]. At 30 m/s that is 1.4 to 3.5 m, more than the 1 m ruler.
3. *Decisions at distance.* Does a far object exist, which detections belong to it. Refiners do not repair this [checked].
4. *Fine box fit* matters least on a "within about 1 m" ruler [hypothesis; the ladder of stage 2 decides].

**What I would build.** One small core, two systems on top:
- **SAFE:** the proven chain (detectors, linking in both time directions, whole-track refinement, learned label confidence) for 200 m, with correct time and with camera and radar evidence in the track stage.
- **BOLD:** a *life model*: one query is one object for the whole recording, decided from all detections plus the sensor evidence no detector explained, and ranked by a *self-check* against sensors that were truly hidden. It replaces only SAFE's decision stages.
- **The time fix as its own lever,** also for today's model (section 3.2). It may be the cheapest gain of the whole plan [hypothesis].

**On what does "beyond the state of the art" rest?** Today on nothing measured. Two of my novelty claims fell in the review: the radar bridge (published) and near-teaches-far as training labels (published). What is left is this, and each item is "not found in a short search", never "first":
1. **A first bar where none exists:** offline labels at 100 to 200 m with three sensor types, and a reported velocity error. Being first to measure is not the same as beating someone.
2. **The combination, measured against rebuilt published methods** on our data: a published-style chain, a published-style radar bridge, the published box-time correction.
3. **Three candidates:** the scan clock recovered from the stored points and given to the detector as a point feature; the life model with a held-out-sensor likelihood; the near box as a *measuring* reference with an error budget.
If none of the three shows a gain on GATE, the honest result is "state of the art reached in a new setting", not "beyond".

**First steps:** (1) facts on the target; (2) time, pose and counts on about 50 sequences, **no detector needed**; (3) one new inference run with scorecard and ladder; (4) the chain with corrected time. Only step 2 runs on data alone. Steps 3 and 4 need a checkpoint, a new inference run, the owner's tracker and unseen manual sequences (section 6).

---

## 2. The ceiling

No percentage is given: no source supports one for 200 m at 2 Hz. Each limit has a measurement that gives our own number.

| # | Limit | What is known | How it is measured on our data | Today's model can close | Offline chain (SAFE) | Only a new system (BOLD) | Only a data rebuild |
|---|---|---|---|---|---|---|---|
| C1 | **Human agreement** (the ruler) | Humans against official labels, vehicles, 5 sequences: 3D AP 86.45 at IoU 0.7, 60.49 at 0.8 [checked]. Nothing beyond 75 m. In the sample, manual labels of static objects keep exactly one size per track and drift 0.22 to 0.32 m in the world frame within 5 s [sample, 3 tracks] | (a) 40 to 50 clips labelled twice, blind. (b) Far frames labelled by someone who cannot see the near frames. (c) Near box as reference, 3.5. (d) Three witnesses, velocity only, 3.4. Ask the label team how boxes are drawn (copied, interpolated, smoothed, pre-filled) | nothing | finds wrong manual labels | same | no |
| C2 | **Sensor evidence** | Half of the objects the best chain still misses have under 5 points [checked, CTRL]. About 35 % of the stored points in one sample recording are "no return" points at the sensor origin [sample]: filter them before any count | Lidar points per manual box in the key frame, and summed over the manual track in object coordinates. Same for radar and camera | a little | **most** | evidence no detector turned into a box | more points per object |
| C3 | **Recall at 100 to 200 m** | Offline gain is largest far away: 51.32 to 65.70 beyond 50 m against 93.35 to 95.52 near [checked, DetZero]. "Far" there is 50 to 75 m, 10 Hz | Missed manual objects that have (a) a low-score box within 2 m in any frame, (b) points or pixels but no box, (c) nothing; by range band | (a) partly | (a) fully | (b) | part of (c) |
| C4 | **Lidar clock** | A scan lasts about 100 ms; key frames are 466.7 ms = 4 2/3 turns apart, so the scan starts +7, +40, -27 ms from the image centre, in a cycle of three key frames. Ego motion is compensated, object motion is not: points of moving cars shift by 0.8 to 1.0 x speed x firing time; the labels follow with factor 0.01 and 0.00 [sample]. Public sets: boxes off by up to 2.5 m [checked, abstract] | Stage 1: scan start per scan from the stored points; point shift inside the label box against speed x firing time, by compensation type. A *constant* label offset is invisible to this and is tested apart, against radar range at the radar's own time | **partly: firing time as point feature** | **yes**: points corrected per object | same | exact time, all scans |
| C5 | **2.14 Hz** | `SEL:365-366` [checked]. About 14 m between frames at 30 m/s | Linking errors by object speed; bridge on against off | no | partly: motion model, radar bridge to about 150 m | learned linking | **yes** |
| C6 | **Missing sweeps** | Scans are thinned to key frames at build (`SG/sensor.py:1128-1137, 1235-1241`) [checked]. A raw scan in the test data has 7,296 distinct times [sample]; whether our source files still exist is open | T1; count recordings that already carry the optional raw stream; then 3.6 | no | no | no | **yes** |
| C7 | **Inherited label errors** | 5 % manual in training (`GT/model.py:354`); the current automatic labels come from a model trained on this data set (`GT/definitions.py:114-116`) [checked] | Automatic against manual labels where both exist | no | new labels with bands | label-free signal | no |
| C8 | **Pose** | Label time is 8 to 12.5 ms after the pose sample [sample]: 0.25 to 0.37 m at 30 m/s if not interpolated | Stage 1: pose interpolated to the label time; drift on long walls between near and far frames | no | registration of far scans to the near map | same | no |

![The rear of a car at 50, 100 and 200 m with 64, 16 and 4 lidar points](../../figures/evidence_by_distance.svg)

*C2 as a picture: the same car at three distances. The limits of the scores do not grow with distance, the evidence shrinks with its square.*

**Reading.** C1 limits what can be *shown*. C4 is the one limit that today's model, the chain and the test labels share, and it can exceed the ruler; so it goes first. C2 and C3 limit recall and need the chain. A new system is needed only for what survives the chain. The rebuild is the only cure for C6 and the clean cure for C4 and C5.

---

## 3. Two target systems

```mermaid
flowchart LR
  RAW["Recording<br/>lidar, cameras, radar, poses"] --> S0["S0 clock and pose<br/>true time of every point"]
  S0 --> DET["Detectors<br/>today's model and others"]
  S0 --> EV["Evidence store<br/>points, image, radar per box"]
  DET --> SAFE["SAFE: proven chain<br/>link in both directions,<br/>refine the whole track"]
  DET --> BOLD["BOLD: life model<br/>one query = one object<br/>for the whole recording"]
  EV --> SAFE
  EV --> BOLD
  SAFE --> S5["S5 judge<br/>exists? class? how sure?"]
  BOLD --> S5
  S5 --> OUT["Labels with confidence"] --> S6["S6 scorecard<br/>class, distance, speed"]
```

### 3.1 Shared base

| Module | Input | Output | Notes |
|---|---|---|---|
| **S0 clock and pose** | stored scans, poses | `scan_start_s` per scan; firing time per point; pose at the label time | Lidar: `t = scan_start_k + ((-90 deg - azimuth) mod 360) / 360 x T`, T about 0.1 s, **one start per scan**; points run from about -27 to +140 ms around the image centre [sample]. The start is read from points that ego compensation has shifted by their own firing time: no-return points, returns from the own vehicle, the beam pattern. No fast objects and no radar needed. It needs a moving ego vehicle; where it cannot be found the scan is flagged, not guessed. Camera: time per image row. Radar: stored time per point |
| **Evidence store** (from stage 4) | any box at any time, raw sensors | one row per box and frame | No training. Points in the box *after time correction and without no-return points*, expected points, rays passing through the box, image support, radar support. Extends plan SS-3 |
| **S5 judge** | life + evidence + scores | P(exists), class, band | Grows from G-9. One simple model first; larger ones and error bars per value only when stage 2 shows the need |
| **S6 scorecard** | labels, manual labels | score by class, range, speed, points; intervals by drive | The existing workbench (`modules/sensor_state`) |

### 3.2 The time fix as its own lever

**Why a detector cannot know the time today.** The loader gives every lidar point of a frame the same time: the field is filled with a missing value (`XC/datasets/alliance/loader/lidar.py:234-235`) [checked]. The static world is fine, because ego motion was compensated. A moving car is not: its points lie where it was when the beam passed, and because 466.7 ms is not a whole number of turns, that moment jumps by tens of milliseconds from one key frame to the next. The label stays on the image time. So the model sees the same car, at the same speed, with its points shifted against the label by an amount that changes every frame and that no input tells it. It can only learn the average, and the rest is position noise that grows with speed. The model's own memory of the last frame sees the same jump.

| Variant | What changes | Cost | Works for |
|---|---|---|---|
| **T-a** firing time as point feature | fill the existing time channel with `t - t_label` from S0; the network can learn "shift by my velocity x this time" | one training of today's model, one change | today's model, E1, E2 |
| **T-b** points corrected per object | in S3, S4 and the evidence store, move the points of each life by `velocity x (t_label - t)` | no training | chain and BOLD |
| **T-c** baseline | the published box correction (MIT code [review]); it needs point time, which S0 now supplies | no training | comparison in stage 3 |

**Honest status.** That the shift exists is [sample]. That removing it improves the 1 m score or velocity is a **hypothesis**: the test labels may carry an offset of their own, and a correct model can then score lower. The ladder step "perfect time" (stage 2) shows the room before any training; T-a is trained only if that room is there. If labels need a corrected second version, it is frozen before finalists are scored.

### 3.3 SAFE: the proven chain for 200 m

```
key frames 2.14 Hz:  5 cameras | lidar scan | radar cloud (optional) | poses
        │
  [S0 clock + pose]
        │
  [S1 experts]   E1 today's detector (later with T-a) · E2 second lidar detector · E3 camera far proposals
        │            all at a LOW score threshold
  [S2 merge + link]   merge per frame → linking forward + backward in the world frame (radar bridge, optional)
        │
  [S3 life fit, no training]   one size · path in continuous time · points moved to the label time (T-b)
        │                      · propagation into frames without a detection, only with evidence
  [S4 track refiner, learned]  whole life in → one size, all poses, velocity; short or sparse lives pass through
        │
  [S5 judge]  →  labels with confidence  →  [S6 scorecard, manual labels only]
```

| Module | Input (shape, unit) | Output | Size and training on one A6000 |
|---|---|---|---|
| **E1** today's model | as today | boxes, velocity, class score | Exists: 896 queries, 256 memory tokens, width 512, 4 layers, grid -96..192 x +-48 m (`GT/model.py:218-223`, `configs/geometry.py:124-131`) [checked]. For GT use a **new inference run** with the saver at 0.05; it drops everything under 0.3 today (`XE/callbacks/savers/bbox3d_prediction_saver.py:70`) [checked] |
| **E2** second lidar detector | (N, 5): x, y, z m, intensity, firing time s | boxes | Another representation, so that errors differ: first the dense centre head in the code (`MM/tasks/box3d/head.py` [study]). One full training: 8 x 600k frames (`GT/definitions.py:25-26`) [checked], estimated at 60 to 80 GB for batch 6 [study], so smaller batch on 48 GB; duration to be measured |
| **E3** camera far proposals | tele and wide images; points in the viewing cone | ray + depth interval (m) + class + score | Frozen open-vocabulary 2D detector, Apache-2.0 weights [review]; no training at first; manual and selected automatic sequences only |
| **S2** merge + link | `detections` | lives, first version | No training. Motion model in the world frame, both directions, re-joining across gaps |
| **S3** life fit | lives, points | one size, smooth path, boxes for gap frames | No training. Grows from G-3. Rigid size only for rigid vehicles: never pedestrians or articulated trucks |
| **S4** track refiner | per life: up to 64 frames x 128 points (box frame, m; intensity; time s; 16 image-feature values) + box and evidence numbers | size (m); per frame dx, dy, dz (m), dyaw (rad); velocity (m/s) | Transformer, about 5 to 10 M parameters [hypothesis]. Fitted on FIT lives made by a detector that never saw them. Published refiners can make short, sparse tracks *worse* and were scored after false tracks were removed [review]: our far lives are short and sparse, so those pass through unchanged until S4 proves itself on them |

- **Radar bridge (published idea, used as is).** The stored radar cloud holds the 0.6 s before each key frame (`XC/datasets/alliance/definitions.py:78`) [checked] with a real time per point; the largest gap in the sample is 22 ms, so radar measures between key frames without a hole [sample]. A moving object leaves a chain of returns with radial speed; S2 uses it as a gate when it links frame k to k+1. This is RadarMOT ([2604.13571](https://arxiv.org/abs/2604.13571)): 2 Hz key frames, radar at its own times, Doppler gate; tracking score 26.6 to 33.3, at 100 to 150 m 20.1 to 32.8 [review]. It is our baseline and the best outside evidence. What we add: both time directions and the whole recording. **Limits:** radial only, so it gates and adds a range-rate term and says almost nothing for crossing traffic; report by view angle. In the sample, moving boxes had Doppler-consistent points in 23 of 24 cases at 100 to 150 m and in 0 of 6 beyond 150 m [sample, few objects]: **to about 150 m, beyond unknown.** Test: bridge on against off, same detections.
- **Radar rules (study C).** Radar never creates a label alone, never moves position, size or yaw across the line of sight, never deletes by silence. Both velocities are stored. Each label carries `radar_state`.
- **100 to 200 m.** Recall comes from E3, from propagating a life from its clear frames into its weak frames (CTRL: fully missed vehicles 2.05 % to 0.48 % [checked]), and from near-teaches-far labels for parked objects. The last is published as training labels (SOAP [review]) and is used here under two rules: a far frame becomes a positive only where the evidence store shows support, otherwise it is an ignore region, because a hidden car at 190 m would teach the model to invent; and a model trained on such labels is marked and never judged by the near-box ruler alone.
- **Velocity.** Derivative of the fitted path at the label time. With radar: the radial part is compared and both values are kept.
- **Confidence.** P(exists) and class from the judge, calibrated on CAL by class and range. Error bars per value come later, from the spread of the S3 fit.
- **Data use.** Experts: pretrain on the 100k automatic sequences, finish on manual ones. Small models learn only on the unseen set (3.7). The 100k are relabelled by the finished chain in three bands: trust, ignore, review.

### 3.4 BOLD: the life model with a self-check

```
same inputs, S0, S1 (frozen)
        │
  [B1 token store]   per key frame:  detection tokens of the experts
        │                           + UNEXPLAINED evidence: lidar clusters, camera rays, moving radar clusters
        │                           each token: place (m) or ray, firing time (s), sensor, feature
  [B2 life decoder]  life queries, seeded by S3 lives plus free ones; each layer reads tokens near the current
        │            path at every time, reads the other lives, refines the WHOLE path
        ▼
  lives: class · one size · birth, death · path in continuous time
        │
  [B3 self-check]    score each life against a sensor that NOTHING upstream has seen
        │
  [S5 judge, same module, more features]  →  labels
```

| Module | Input | Output | Size and training |
|---|---|---|---|
| **B1** token store | S1 outputs, clusters, frozen image features (Apache-2.0 backbone) | `pos_m (3)` or `ray (3)` + `depth_lo_m, depth_hi_m`; `t_s`; `sensor`; `feat float16 (256)`; up to 64 frames x 700 tokens | Built once, cached. About 20 MB per recording [hypothesis] |
| **B2** life decoder | tokens, queries | per life: `p_exist`, `class (5)`, `size_m (3)`, knots at key-frame times `(K, 4)`: x, y, z m, yaw rad; `alive (K)` | 8 layers, width 384, about 30 to 50 M parameters [hypothesis]; fits one A6000 because encoders are frozen; not measured |
| **B3** self-check | life, hidden sensor | one number per life | No training in the first version |

- **Training objective.** (1) *Set loss on manual lives:* matching per life, then losses on existence, class, one size, path along and across the object's axis, velocity as the difference of knots, alive per frame. (2) *Life denoising:* manual lives are cut, shifted, swapped or merged and must be restored. Both are well defined. (3) The self-check is used **for ranking first**; it becomes a loss only after it has passed its test below.
- **Self-check, defined.**
  - *Truly hidden.* A sensor counts as hidden only if detections, linking and fit were made without it. Today's boxes come from a camera + lidar model, and manual boxes were drawn on the lidar, so for both the **radar is the only clean witness**. Hiding the cameras needs the lidar-only variant of the model (a config exists, `GT/model.py:495`) [checked]; hiding the lidar needs a camera-only expert. Each result states what the box has seen.
  - *Score.* `log p(measurements of the hidden sensor | life) - log p(the same measurements | no object here) - price`. "No object" is the background model: clutter rate, free space, static scene. Whether a point of the life is visible is computed from geometry (rays, other objects), never predicted by the life. The size is taken from the other sensors, so a larger box cannot collect more hits. The price per life is a constant, so an extra life must earn its place; a parked guess in a place no sensor looks at earns zero and loses the price.
  - *Test.* Positives: matched lives. Negatives: **real** ones from GATE: false detections of a model that never saw the sequence, wrong links, reviewed label errors. Not shifted boxes; they lose their points and are too easy. By range and by number of sensors that can see the object. Pass: better ranking than score + point count, with the lower end of the interval by drive above the minimum effect written down before the run.
- **Why it could beat SAFE.** SAFE decides in stages; an early miss or a swapped link cannot be undone, and published refiners do not correct false, missed or swapped objects [checked, LabelFormer]. The life model decides existence, linking and geometry together, with unexplained evidence on the table.
- **Closest published work.** One query per object over 2 scans, segmentation (Mask4Former [study]); set models over detections for 15 frames or past only (smoother, MAD [study]); whole-life refiners that need a finished track (LabelFormer, CTRL [checked], Auto4D, BiTrack [study]); offline trackers on 2 Hz labels (Offline-Poly, the lidar smoother [review]). **Not found** in my search and five by the reviewer: whole-recording life queries with metric boxes, several sensors and a held-out-sensor test. That is weak evidence. Origin: life queries and truth test from study B, judge from study C; tokens from *unexplained* evidence, denoising of lives and the likelihood-ratio form are the designer's.
- **100 to 200 m.** Three lidar points and a tele-camera ray that no expert turned into a box can be claimed by a life that is clear ten seconds later. Beyond about 150 m the radar witness may be missing [sample], so far lives may be untestable by the self-check.
- **Failure modes.** Query models learn slowly; a smooth path can hide hard braking (reported apart); between key frames the path is a guess without radar; the self-check has one clean witness today; it may end level with SAFE. Then SAFE ships and the self-check stays a judge feature.
- **More than one A6000:** training encoders together with B2, or tokens from raw sensor features. Only after the small version has won.

**Ruler check with three witnesses [not found in a search].** If three witnesses measure the same quantity with independent errors, the pairwise spreads give each one's noise: `var(human) = (var(H-A) + var(H-B) - var(A-B)) / 2`. Used for **velocity only**, with radar as one of the three: label positions look smoothed and the lidar path shares its points with the label [review], so position errors are not independent.

### 3.5 Near box as a secondary ruler (owner's choice): to about 100 to 150 m until counted

![A parked car seen from far and from near, with two boxes that do not lie on each other](../../figures/parked_car_near_far.svg)

*Seen twice, the same parked car should give the same box. In our sample it does not always, and the cause is not separated yet.*

**Idea.** A parked object passed at close range has one well-measured box in the world frame. It is the reference for the same object far away, in other frames. **Its strength:** parked objects are already correct after ego compensation, so the lidar clock (C4) does not disturb it [review].
**Not new as training labels** (SOAP, parked vehicles; Playbacks, future frames [review]). **As a measuring reference:** three searches by the reviewer found no paper; offline references from own sensors are an established testing topic ([review](https://arxiv.org/abs/2102.08460)) and a patent family on perception validation could not be read and may cover it. So: not found, no claim.

**Rules**
1. *Object:* parked for its whole visible time, tested on lidar points, not on label speed. Candidates come **from manual tracks only**, never from the chain's own output, which would hide what it never found.
2. *Reference:* frames within 30 m (start value, written down, not tuned). Only the dimensions actually seen are used: one visible side leaves length or width open.
3. *Error budget per far frame,* as a function of range **and** of the time and distance between near and far frame: `sigma_ref^2 = sigma_near^2 + sigma_pose_xy^2 + (range x sigma_yaw_pose)^2 + (range x sigma_yaw_calib)^2 + (ego_speed x sigma_t_pose)^2`. Poses are interpolated to the label time first. These errors are systematic: averaging frames does not shrink them, so **bias and spread are reported apart**. A far frame counts only if the budget is at most a third of the tolerance (0.33 m); the hit rate is shown again with the reference shifted by its sigma.
4. *Pose first.* In the sample, labelled static objects drift 0.02 to 0.89 m in the world frame within about 5 s; cause not separated [sample]. So pose drift is measured before any ruler code: on long walls and many structures, not single poles (few points far away), with the floor of the check stated. Better: register the far scan to the near map and correct the pose.
5. *Evidence:* every far frame carries its point count. Frames without any are counted apart, never as a miss.
6. **No circle.** The reference may judge only what did not see the near frames:
   - detectors that never trained on this drive **or on another drive at the same place**;
   - the offline chain and the life model only in a run where the recording is cut **by time**, once per range band, so that all frames nearer than the band, before and after passing, are gone;
   - manual far labels only if the annotator **had no access to the near frames**; a spread above zero in the world frame is no proof of that. Otherwise: blind labelling of far frames;
   - models trained on near-teaches-far labels share the method's bias: marked, and not judged by this ruler alone.
7. *Reporting:* next to the normal score, never instead. Group named: parked, near the own path, passed closely, mostly cars. Per 25 m band, class **and road type**, with the number of objects lost by each rule.

**What it cannot give:** moving objects, false boxes, trucks in motion, crossing traffic. **Expectation [review]:** from 190 m to under 30 m needs about 160 m of driving inside 30 s; parked rows are in slow traffic and hidden at distance; so the ruler probably ends at 100 to 150 m.
**Kill test (stage 1, no detector):** count eligible objects per band and road type and measure the pose budget. Budget not met in a band, or fewer than 20 drives in it: no ruler there.

### 3.6 Data as it is, and what a rebuild would add
- **As it is:** key frames at 2.14 Hz. S0 recovers the firing time per point, so the published box correction no longer waits for a rebuild [review]. The radar bridge covers moving objects to about 150 m.
- **A rebuild with all sweeps adds:** about five times more views per object, easy linking, points of far objects summed over neighbouring scans, exact times. All published track-stage gains were measured at 10 Hz and 75 m [checked, review].
- **How to decide.** T1: do the scans still exist; how many recordings already carry the raw stream? No: closed. Yes: rebuild a few hundred sequences of the unseen set, run the same no-training chain on key frames and on all scans, same detector. Rebuild more only if recall at 100 to 200 m or errors of fast objects improve beyond the interval by drive. The output rate stays 2 Hz.

### 3.7 Splits
- **Unseen set.** Today only the manual part of the *validation* usage is unseen by today's checkpoint (`GT/data_filters.py:26-33`; validation during training is off, `GT/model.py:465-467`) [checked]. Its size by class and range is unknown. Too small: the fold comes first.
- **Fold.** About 1.5k manual sequences held out by drive (`drive_hash` is read but never compared, `SEL:698, 959` [checked]); automatic sequences of the same drives leave that model's training.
- **Inside the unseen set, by drive:** FIT (S4, judge), CAL (thresholds, calibration, and S5 fitted on S4 outputs that S4 did not train on), GATE (stop rules, choice of finalists). GATE reads are logged.
- **Known leak, reported:** the automatic labels come from a model that saw the manual training data, so a fold model has seen its fold indirectly. Test on one fold with labels from a teacher without the fold; if the difference is inside the noise, accept and say so.
- **TEST.** Nothing chosen on it. The thresholds of today's chain were tuned on TEST [study], so for a fair baseline they are **re-tuned on CAL**; both versions are reported.

---

## 4. Interfaces and packages

**To start (stages 0 to 3): two tables and one package.** One world frame per recording, metres, radians, seconds as float64 plus the original nanoseconds. Each file carries `schema_version`.

**`frames`**: `sequence_id str`, `drive_id str`, `frame_idx int32`, `t_label_ns int64`, `t_s float64`, `T_world_ego float64[16]` (pose at the label time), `scan_start_s float64` (NaN if not found), `has_lidar bool`, `has_radar bool`, `split {fit, cal, gate, train, test}`.

**`detections`** (also holds manual and automatic labels, by `source`): `sequence_id`, `frame_idx`, `source str` (expert + checkpoint hash, `manual`, `auto`, `tracker`), `track_id int64` (-1 none), `x_m, y_m, z_m`, `yaw_rad`, `l_m, w_m, h_m`, `vx_mps, vy_mps`, `class_id int8`, `score float32`, `unseen bool`.

```
modules/
  gt_core/              tables, validation, clock (S0), ladder, linking and path fit       numpy, pyarrow   CORE
  gt_adapter_project/   the ONLY code that knows the project: reads its data set and prediction files,
                        writes the two tables                                              THIN ADAPTER
  sensor_state/         scorecard (exists)      track_refine/, label_confidence/  (plans G-3, G-9, exist as plans)
```
Example: `shift_m = clock.point_shift(points_xyz, azimuth_rad, scan_start_s, t_label_s, velocity_mps)` returns `(N, 3)` metres to add to each point; `ValueError` if `scan_start_s` is NaN.
The core imports neither the project nor the workbench and is tested on a small synthetic recording. Detectors stay in the project and change by change sets.

**Later, fixed only when their stage starts:**

| Table / package | Stage | Content (draft) |
|---|---|---|
| `evidence` | 4 | per box and frame: `lidar_pts`, `lidar_expected`, `rays_through`, `occluded_frac`, `cam_support`, `radar_pts`, `radar_vr_resid_mps`, `radar_state {supported, expected_but_missing, not_expected, no_radar}` |
| `lives` | 3 | `life_id`, class, `l_m, w_m, h_m`, `rigid`, birth and death (s), knots (time s, x, y, z m, yaw rad), `p_exist`; call `lives.at(life_id, t_s)` gives pose and velocity at any time |
| `labels` | 5 | box at the label time, velocity, radar radial speed, `p_exist`, class, `support {detected, propagated, near_box, human}`, `band {trust, ignore, review}` |
| `gt_refiner` (S4), `gt_life` (B1 to B3) | 5 | torch, optional, each can be switched off; the chain then passes its input through and says so in the run manifest |

**If BOLD fails,** everything except `gt_life` remains: clock, experts, chain, refiner, judge, splits, scorecard.

---

## 5. State of the art per part

| Part | Best published (data, number) | SAFE | BOLD | What we add; status of the claim |
|---|---|---|---|---|
| Offline chain | [DetZero](https://arxiv.org/abs/2306.06023): 85.15 mAPH L2, ensemble; stages 75.09 → 75.24 → 81.01 → 82.92 [checked]. 75 m, 10 Hz | match in method; numbers not comparable | aims beyond | 200 m, three sensors: first bar, not a win |
| Whole-track refinement | [CTRL](https://arxiv.org/abs/2304.12315): 77.5 → 80.3 → 82.1; longer tracks help [checked]. [LabelFormer](https://arxiv.org/abs/2311.01444): mean IoU 65.70 → 70.18 to 200 m, 10 Hz [checked]; false tracks removed before scoring, short sparse tracks can get worse [review]. Also Auto4D, BiTrack [study] | match; image and radar evidence per life | replaces it | camera evidence may exist already (Fusion4DAL, not readable): no claim |
| Decisions over detections | MAD +2.3, past only [study, not verifiable by the reviewer]; smoother over 15 frames 66.4 → 68.3 on a strong detector [review] | rules, then a small model | whole recording, future, unexplained evidence | life as unit: not found in a short search |
| Offline tracking at 2 Hz | Offline-Poly 77.6 AMOTA; lidar smoother; both on 2 Hz labels, about 50 m [study, review] | baselines; match | - | none claimed |
| Radar between key frames | [RadarMOT](https://arxiv.org/abs/2604.13571): 26.6 → 33.3; 100 to 150 m 20.1 → 32.8 [review]. Doppler prior on a spinning radar: +13.68 MOTA against a zero-velocity start [checked, abstract] | match; both directions, whole recording | same | **no novelty claim** |
| Recall at distance | none offline beyond 75 m; online lidar + camera 48.6 mAP to 200 m (2024, maybe overtaken) [study] | first offline bar | plus unexplained evidence | first bar, not a win |
| Near objects teach far ones | SOAP: parked vehicles, aggregated pseudo labels, to about 50 m [review] | used, with evidence rule | used | **no novelty claim** for training; as measuring reference: not found, patents unread |
| Human comparison | humans 86.45 / 60.49, chains about 90.2 / 66 to 68; 5 sequences, vehicles, 75 m, one label style [checked] | to be measured | to be measured | double and blind far labelling to 200 m |
| Velocity | 0.144 m/s with future frames, cameras, short range (0.202 without) [review]; no offline lidar chain reports velocity error [study] | first reported number | same | first bar, not a win |
| Time error | [Box errors](https://arxiv.org/abs/2601.14038): up to 2.5 m; correction improves quality by over 17 % [checked, abstract]; needs point time | match, as baseline T-c | same | scan clock from stored points; firing time as detector feature: not found in one search, and standard practice wherever point time is stored |
| Label confidence | small model on box features: AUROC .862 → .963 [study, not in the abstract] | match | held-out-sensor likelihood ratio | not found in a short search |

A "beyond" claim needs: the rebuilt published-style method as opponent, the same GATE sequences, a margin written before, then one read of TEST. An outside claim on a public benchmark needs a licence decision (most are non-commercial [study]). Open weights do not clear their pretraining data [review].

---

## 6. Roadmap

Cost: **S** = days, no training. **M** = one training on one A6000. **L** = several trainings or more hardware.

| Stage | Needs | Deliverable | Cost | Stop rule | Cheapest experiment that could kill it |
|---|---|---|---|---|---|
| **0 Facts** | target machine | T1, T3, T7 and the other checks of study A; a usable checkpoint; the owner's tracker and its settings; unseen manual sequences by class and range; how labels are drawn | S | TEST overlaps training by drive: stop, fix the split | - |
| **1 Time, pose, counts** | data and manual labels of about 50 sequences; **no detector, no checkpoint** | scan start per scan; point shift against labels by compensation type; constant-offset test; pose drift; share of no-return points; near-box objects per band; moving boxes with at least 3 radar times by range and view angle | S | - | Shift factor near 0 on the data set (objects already corrected): the time lever is closed. Pose budget not met: no near-box ruler |
| **2 Scorecard + ladder** | checkpoint; **one new inference run at 0.05** on the unseen set; tracker output for the row "after tracker"; thresholds re-tuned on CAL | score of raw model / after tracker / final label; ladder: perfect **time**, size, centre, yaw, linking, false removed, misses filled; counts for C2, C3 | S plus GPU hours for inference | unseen set too small for intervals: stage 5 (fold) first | Perfect size + centre + yaw change nothing: **S4 dropped**. Perfect time changes nothing: **T-a not trained** |
| **3 Chain with corrected time** | 2 | S2, S3 with T-b; bridge on / off on the same detections; baselines: published box correction, published-style bridge and tracker | S | added false boxes >= recovered objects: stop propagation | Chain no better than the owner's tracker re-tuned on CAL |
| **4 Judge and self-check** | 3; evidence store | judge with real negatives; self-check with radar hidden | S | judge does not beat the raw score beyond the interval: keep the score | Self-check does not beat score + point count: BOLD loses its ranking signal and continues only as a set model |
| **T Time lever for today's model** | 1 confirmed on the data set; 2 shows room | T-a: one training, firing time as point feature, nothing else changed | M | no gain beyond the seed interval: closed | the ladder step "perfect time" |
| **5 Fold, S4, fair small life model** | 0 to 4; owner's go | fold detector; S4; life model **with unexplained lidar clusters and camera rays** and self-check ranking, vehicles first | M + small | S4: no gain over S3 on GATE. Life model against **SAFE with S4**, same inputs, two seeds, margin written before: no gain beyond 100 m stops BOLD in this form | Count first: share of remaining errors with evidence in another frame or sensor |
| **6 Recall at distance** | 2 shows far misses of kind (b) or (c) | E3; near-teaches-far labels with the evidence rule; far expert | S, then M | no recall gain on GATE manual labels (near box as a second view only) | 200 far misses looked at: could a camera or a later frame have seen them? |
| **7 Rebuild decision** | T1 positive | 3.6 | S + data team | no gain: no rebuild | T1 negative |
| **8 BOLD in full** | 5 passed | all classes, self-check as loss, selected automatic sequences | L | no gain over the stage 5 version | - |
| **9 Proof** | finalists and label version frozen | one read of TEST: today's chain (original and CAL thresholds), published-style chain, SAFE, BOLD. Audit by a blind human with the whole sequence: disagreements **and a random sample**. Release model trained on old and on new labels, scored on manual labels | S + M | - | - |

A small version of stage 5 that lacked the unexplained evidence would prove nothing either way; that is why it is in. If it fails, what is refuted is "a life model on expert tokens and clusters beats the chain", not every life model.

**The owner decides:** (1) checkpoint, tracker and its settings for stage 2; (2) questions to the label team and double plus blind far labelling of 40 to 50 clips; (3) T1 with the data team; (4) the budget for T-a and the fold, and which comes first; (5) whether labels, also TEST, may get a time-corrected second version, frozen before finalists are scored; (6) the radar rules; (7) legal check of weights and their pretraining data; (8) more hardware for stage 8.

---

## 7. Work packages

| ID | Goal | Size | Who | Needs | Prompt |
|---|---|---|---|---|---|
| **FP-01** | Facts on the target (stage 0), incl. list of about 50 sequences for stage 1 | S | Copilot on the target | - | **now** |
| **FP-02** | `gt_core` start: tables `frames`, `detections`, validation, synthetic recording | S | Claude | - | **now** |
| **FP-03** | Scan clock per scan and point shift against labels, by compensation type; no-return share; constant-offset test | S | Claude writes (critical), Copilot runs | FP-02 | **now** |
| **FP-04** | Pose at label time, pose drift on walls, near-box count per band and road type, radar-time count by range and angle | S | Claude designs, Copilot runs | FP-02 | **now** |
| **FP-05** | Questions to the label team; selection rule for double labelling and blind far labelling | S | Claude writes, owner and label team | - | **now** |
| **FP-06** | Split rule FIT / CAL / GATE by drive; read log for GATE | S | Claude | FP-01 | after FP-01 (drive counts) |
| **FP-07** | Adapter and one inference run at 0.05 on the unseen set; tracker output into `detections` | S + GPU hours | Copilot; Claude designs the world-frame transform | FP-01, FP-02 | after FP-01 (checkpoint and tracker known) |
| **FP-08** | Scorecard and ladder with "perfect time"; baseline thresholds re-tuned on CAL | S | Claude writes the ladder, Copilot runs | FP-06, FP-07 | ladder code on synthetic tables **now**; run after FP-07 |
| **FP-09** | Chain: linking both ways, path fit, one size (G-3 P1, P2 exist), T-b, propagation, bridge on / off, baselines | M (engineering) | Claude writes linking and path fit | FP-03, FP-07 | linking and path fit **now**; T-b after FP-03; propagation and bridge after FP-08 and FP-04 |
| **FP-10** | T-a: firing time as point feature in today's model, one training | M | Claude writes the change set, owner trains | FP-03 on the data set, FP-08 shows room | **P1 to P3 written**; train after DC-1 |
| **FP-11** | Evidence store v1 (time-corrected points, expected points, rays through, radar support) | S to M | Claude designs, Copilot builds | FP-03; extends SS-3 | after FP-03 |
| **FP-12** | Judge with real negatives (G-9 P1 exists) | S | Copilot builds, Claude reviews statistics | FP-08, FP-11 | after FP-11 |
| **FP-13** | Self-check test, radar hidden; minimum effect written first | S | Claude | FP-11, FP-04 (radar count) | after FP-11 |
| **FP-14** | Near-box ruler (3.5) | S | Claude | FP-04 passes its kill test | after FP-04 |
| **FP-15** | One fold: detector without the fold, new inference run; teacher-leak check | M | owner trains, Claude writes the split | FP-06 | after FP-06; earlier if FP-01 shows too few unseen sequences |
| **FP-16** | Track refiner S4 (G-10) with pass-through for short or sparse lives | M | Claude designs, owner trains | ladder shows room, FP-15 | after FP-08 |
| **FP-17** | Fair small life model against SAFE with S4 | M | Claude designs and writes, owner trains | FP-13, FP-15, FP-16 | after FP-13 |
| **FP-18** | Recall at distance: E3, near-teaches-far labels with evidence rule, far expert | M | Claude designs, owner trains | FP-08, FP-11 | after FP-08 |
| **FP-19** | Rebuild experiment (3.6) | S + data team | owner, Copilot | T1, FP-09 | after T1 |
| **FP-20** | Radar on / off protocol (study C, R0 to R2); remove the inherited radar transform for GT. Correction: it does not mask GT boxes in the all-radar variant, it deletes points of other radars [review] | S | Copilot | FP-11 | after FP-11 |
| **FP-21, FP-22** | BOLD in full; proof on TEST and on the release model | L, S + M | owner | FP-17 passed; finalists frozen | none yet |

---

## 8. Decisions and honesty

**Chosen:** time first; a small core; SAFE in stages that each stand alone; BOLD as a replacement of the decision stages, behind a fair test.

| Rejected | Why |
|---|---|
| One big network over raw sensors, scale first | About two weeks per pass on one card [study]; pays mostly for what the automatic labels already contain |
| Life model straight from raw sensor features | Cannot be trained on one A6000 with encoders; no fallback |
| Rendering or reconstruction as the engine | Needs boxes first; fails with few points [study] |
| Foundation or language model as the source of boxes | Far below supervised fusion with lidar [study]. Kept: frozen image features, far proposals |
| Radar as detector input first | Near zero gain in good weather, risk of teaching radar errors to the release model [study] |
| More seeds of one detector as "ensemble" | Shared blind spots |
| Self-check with shifted boxes, or with sensors the box has already seen | Too easy, and not held out (review R-03, R-04) |
| Five tables and seven packages before the first number | Overbuilt (review); two tables and one package to start |
| Waiting for the rebuild | Stages 0 to 5 are valid either way |

**Relation to G-1 to G-10.**

| Plan | Status in this thread |
|---|---|
| G-1 runtime facts | **unchanged**, part of stage 0 |
| G-2 chain on manual labels | **absorbed**: stage 2, with the ladder; needs the new inference run |
| G-3 behind the tracker | **absorbed**: S3, plus linking, path fit and time correction |
| G-4 checkpoint ensemble | **unchanged**; cheapest second source for S2 |
| G-5 lidar sweeps | **superseded in form**: no sweeps in the stored data; stage 7 decides |
| G-6 repairs + EMA | **unchanged**; not in the same training as T-a |
| G-7 refinement, heatmap queries | **unchanged** for today's model |
| G-8 lidar time | **absorbed and moved to the front**: its gate "no point time, so stop" is lifted by the scan clock; stage 1, T-a, T-b |
| G-9 label confidence | **absorbed**: judge |
| G-10 learned refiner | **absorbed**: S4, same gate, plus pass-through |

**Review and answer.** No finding is rejected.

| ID | Sev. | Answer |
|---|---|---|
| R-01 | P1 | accepted: one start per scan from the stored points (S0). Added: flag scans where it cannot be found |
| R-02 | P1 | accepted: stage 1 first; T-a, T-b; constant offset tested apart. Status [sample] for two recordings |
| R-03 | P1 | accepted: truly hidden sensors only; radar is the one clean witness today (3.4) |
| R-04 | P1 | accepted: real negatives, margin written before |
| R-05 | P1 | accepted: stage 2 names checkpoint, new inference run, tracker, unseen set; "existing predictions" removed |
| R-06 | P1 | accepted: small version with unexplained evidence, against SAFE with S4 |
| R-07, R-08 | P2 | accepted: FIT / CAL / GATE by drive, leak test (3.7) |
| R-09 | P2 | accepted: baseline re-tuned on CAL, random audit sample, label version frozen first |
| R-10 to R-13 | P2 | accepted: no novelty claim for the bridge; baseline; to about 150 m; radial gate only; on against off |
| R-14 | P2 | accepted: evidence rule, never the only gate |
| R-15 | P2 | accepted: likelihood ratio, geometric visibility, price per life, ranking first |
| R-16 to R-18 | P2 | accepted: sections 1 and 5 narrowed; S4 pass-through; 2 Hz baselines added |
| R-19 | P2 | accepted: reason corrected in FP-20 |
| R-20, R-21 | P2 | accepted: no-return filter (C2, evidence store); T1 first, raw-stream count (C6) |
| R-22 to R-25 | P3 | accepted: "not found"; "perfect time" in the ladder; three witnesses for velocity only; box correction as baseline T-c |
| N-01 to N-07 | P2 | accepted: section 3.5 rewritten as a secondary measure |
| N-08, N-09 | P3 | accepted: "well-measured box", seen dimensions only, shifted-reference hit rate |
| Missing | - | accepted: time lever for today's model (3.2); label-tool questions (FP-05); non-rigid classes (S3); release-model proof (stage 9) |

**What I verified myself.**
- Code: 2.14 Hz (`SEL:365-366`); scans thinned at build, about 100 ms per scan, compensation to the image centre (`SG/sensor.py:1128-1137, 1232-1241`); lidar time channel filled with a missing value (`XC/.../loader/lidar.py:234-235`); 5 % manual, one memory frame, 896 queries (`GT/model.py:218-223, 354`); camera + lidar + radar and lidar-only configs exist (`GT/model.py:472-495`); grid to 192 m; radar window 0.6 s, cap 100,000 (`XC/datasets/alliance/definitions.py:35, 78`); saver threshold 0.3, manual track ids in the dump (`bbox3d_prediction_saver.py:70, 314`); test manual only, validation separate (`GT/data_filters.py:26-33`); automatic labels from a model trained on this data set (`GT/definitions.py:114-116`); `drive_hash` never compared; no tracker, smoother or box fusion in the checkout.
- Papers: DetZero tables 1, 3, 5, 16; CTRL roadmap, remaining errors, track length, human table; LabelFormer region, numbers, limitation, 10 Hz; abstracts of the box-error and the spinning-radar paper.

**Not verified by me:** everything [sample] and [review] (above all the scan clock, the point shift, RadarMOT, SOAP, the licences), and everything [study] (MAD, Mask4Former, radar and foundation-model numbers, memory of today's training).

**Guesses:** the order of the limits; every model size and duration; that the sample's clock pattern and uncorrected objects hold for the data set and for every compensation type; that correct time raises the score on labels that do not follow it; that radar bridges beyond 150 m; that the near-box ruler reaches past 100 m; that a life model on expert tokens and clusters can show the idea.

**Biggest risk.** The ruler. The manual labels do not follow the point shift in the sample, their far error is unknown, and the test labels are of the same kind. A system that is more correct in time or at distance can then score lower. So stage 1 and FP-05 come before any training, and any corrected label version is frozen before finalists are scored. Second: all evidence for the chain is 10 Hz and 75 m; stage 3 runs before the fold for that reason.
