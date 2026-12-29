# Study B: architectures and offline pipelines for GT at full power

Date 2026-12-29. Question: with no latency, device or export limit and the whole recording available, what gives the best 3D boxes, tracks and velocity? Papers up to December 2026. Nothing was run, downloaded as code, or trained.

**Marks.** [read] = I read the number in the paper (PDF text, or the arXiv page through a page-reading tool). [snippet] = search result or abstract only. [memory] = general knowledge, not checked. [prior] = read for our study of 2026-12-28 (`../../literature/gt_lidar_camera.md`), not re-read. [own] = my inference or arithmetic.
**Data sets.** WOD = Waymo Open (evaluated to about 75 m, 10 Hz). AV2 = Argoverse 2. nuScenes = 2 Hz labels, about 50 m. Numbers from different rows must not be compared unless the table says so.

---

## 1. One-page answer

1. **The best proven system is still a chain**: strong detector, association in both time directions, then a learned model that looks at each whole object track. I found no published single network that takes a whole recording and beats this chain.
2. **The chain gains most where we need it, at distance.** DetZero, vehicles, WOD: multi-frame detector 51.3, full pipeline 65.7 APH L2 beyond 50 m (+14.4), but only +2.2 within 30 m [read]. MoDAR shows the same pattern (45.6 to 58.5 beyond 50 m) [read]. "Beyond 50 m" there means 50 to 75 m. **Nobody has published this for 100 to 200 m.**
3. **The gap in published work is the repair of decisions.** Track refiners improve boxes and scores but, in LabelFormer's own words, not misses, false objects or swapped identities [read]. Two recent models work on the full set of detections over time instead: MAD (memory of 144 frames, +2.3 APH L2 on a strong detector) and the LiDAR MOT-DETR smoother (15-frame window, CenterPoint 56.4 to 67.1 mAP with future frames) [read]. Neither covers a whole recording with several sensors. This is our best opening for "beyond".
4. **Our labelled data is unusually large.** About 7.5k manual sequences against 798 (WOD), 700 (AV2) and 700 (nuScenes) training sequences. Published refiners were trained on 150 to 798. See 2.0.
5. **"Better than humans" is true only in a narrow sense**: five WOD sequences, vehicles, to 75 m, measured as agreement with the official labels. See section 1b.
6. **Our metric changes the priorities.** Large published gains are at IoU 0.8, i.e. decimetres. With "right within about 1 m", misses, false objects, velocity and time offset probably matter more than fine box fit [own]. This must be measured before a refiner is built.

**Recommendation.** Build blueprint **B1** (the proven chain, rebuilt with today's best parts) as baseline and product. Put **B2** (a scene editor over all detections of the recording) in the place where B1 uses hand-written merging. Run **B5** (one query per object life, the ground-breaking one) as a gated bet that starts from B1/B2 outputs. Take only the time correction from **B4** now. Do not start with **B3** (scale).

---

## 1b. The ceiling

### What limits quality in the end

| Limit | Best evidence | Setting | Reading for us |
|---|---|---|---|
| **People disagree with each other** | Mean IoU between relabelled boxes and the official ones: 3D 80.9, BEV 88.0. By range 3D: 85.8 (0-30 m), 80.3 (30-50), 72.6 (50+) [read, 3DAL Table 13] | WOD, vehicles, 5 sequences, 3 relabellings, 12 labellers | No system can be shown to be better than the ruler's own noise. At 200 m the ruler is unmeasured |
| **People against a physically measured car** | Manual labels: centre error 0.24 m, yaw 1.2 deg, BEV AP 87.9 at 0.7, 3D AP 67.6 at 0.7 [read, [Drones as Annotators](https://arxiv.org/abs/2609.06819)] | One reference vehicle, 447 frames | The only absolute check found. Label noise is well inside our 1 m, on average |
| **Time offset on moving objects** | Boxes misplaced by up to 2.5 m; spread (3 standard deviations) along travel 1.36 m (AV2), 2.54 m (TruckScenes); grows with speed, not with distance [read, [box errors](https://arxiv.org/abs/2601.14038)] | 10 sequences per data set, speed >= 3 m/s | Can exceed 1 m. Limits labels, model **and** test set together |
| **No sensor evidence** | Of the objects CTRL still misses, 50 % have fewer than 5 points and 90 % fewer than 24; most belong to tracks shorter than 2.5 s [read] | WOD, to 75 m | Physical limit per frame, partly lifted by other frames, cameras or radar |

### How close systems get

Same five WOD sequences, vehicles, average precision (L1) [read in all three papers]:

| | 3D 0.7 | 3D 0.8 | BEV 0.7 | BEV 0.8 |
|---|---|---|---|---|
| Human relabelling | 86.45 | 60.49 | 93.86 | 86.27 |
| 3DAL (2021) | 85.37 | 56.93 | 92.80 | 87.55 |
| CTRL (2023) | 90.19 | 66.28 | 94.26 | 89.66 |
| DetZero (2023) | 90.24 | 67.61 | 95.15 | 90.04 |

**Read with care.** The systems were trained on labels in the same official style; the relabellers were not. Human boxes were scored by point count, not by a real confidence. So "above human" means "agrees more with the official labels", not "closer to the truth" [own]. One independent sign in favour: on about 1000 hard vehicles CTRL's boxes agreed better with careful new labels than the official labels did (shown as a curve, no number) [read]. That sample was picked where CTRL and the official labels disagree.

### Best online against best offline, same benchmark

| Benchmark | Best online found | Best offline found | Gap |
|---|---|---|---|
| WOD **test**, L2 APH | [STELLAR](https://arxiv.org/abs/2605.20390) (2026), lidar + camera + map prior, no ensemble: **81.8** [read]; LoGoNet ensemble (2023): 81.96 [read in DetZero] | DetZero ensemble (2023), lidar only: **85.15** [read] | about 3.2 to 3.4 |
| WOD **val**, L2 APH | STELLAR 80.2; MAD 79.4 [read] | CTRL with track augmentation 82.3 [read] | 2.1 |
| nuScenes val tracking, same detector (MV2DFusion) | not isolated; bidirectional rule tracker 79.9 AMOTA | [Offline-Poly](https://arxiv.org/abs/2602.13772) 81.3 [read] | at most 1.4, offline against offline |

**Two conclusions.** (a) The best online detector of 2026 has nearly caught the offline systems of 2023. (b) I found no public result that puts an offline chain on top of a 2026 detector. That combination is open, and it is the cheapest route to a state-of-the-art claim [own].

### What error remains after the best offline system

CTRL on WOD val, vehicles, one million objects [read]:
- fully missed: 2.05 % before, **0.48 %** after bidirectional extension;
- confident false objects: 1.25 % before, 0.77 % after, and *not* changed by the extension;
- BEV IoU of at least 0.9: 46.4 % before, **56.6 %** after. So over 40 % of the boxes are not "tight" even there.

DetZero beyond 50 m: 65.7 against 95.5 within 30 m [read]. **Distance is the largest open error, even inside 75 m.**

### Which part of the way needs a new system?

CTRL's own roadmap, L2 APH, WOD val [read]: single frame 70.8, multi-frame 75.5, offline detector with future 77.5, whole-track refiner 80.3, bidirectional extension 82.1, augmentation 82.3. So 6.7 points come from more frames **inside the detector** and 4.8 from the **track stage**.
- Improving today's model can reach the first part (several sweeps, future, better queries).
- The second part needs new modules behind it, but not a new detector.
- Decision errors that survive both (far misses, false objects seen by every model) need something new: B2 or B5.

**Our own ceiling is measurable:** two people label about 50 clips independently, stratified by range and speed, taken outside the test set. Their mutual 1 m score, by class and range, is the ceiling for every number we report.

---

## 1c. The bar: best published offline result per sub-task

| Sub-task | System, date | Number and setting | Status of the claim |
|---|---|---|---|
| **3D detection** | [DetZero](https://arxiv.org/abs/2306.06023), June 2023 | 85.15 mAPH L2, WOD test, lidar, ensemble, up to 200 frames [read] | Best **published paper** I found. The live leaderboard was not checked |
| **3D detection, single system** | [CTRL](https://arxiv.org/abs/2304.12315), April 2023 | 82.3 mAPH L2, WOD val, no ensemble in the base detector [read] | [MoDAR](https://arxiv.org/abs/2306.03206) 78.5 for vehicles + pedestrians is not the same average |
| **Long range** | none offline. Online: [MV2DFusion](https://arxiv.org/abs/2408.05945), Aug 2024 | 48.6 mAP, AV2 val, lidar + camera, history only [read] | **No offline bar exists.** A clear chance to set one |
| **Tracking, nuScenes** | [Offline-Poly](https://arxiv.org/abs/2602.13772), Feb 2026 | 77.6 AMOTA test; best online in its table 76.3 [read] | "Best" is stated for methods using box information only |
| **Tracking, KITTI** | Offline-Poly, Feb 2026 | 83.00 HOTA, cars [read] | Small data set |
| **Box refinement** | [LabelFormer](https://arxiv.org/abs/2311.01444), Nov 2023 | AV2 mean IoU 65.70 to 70.18; highway set 65.90 to 72.38 (VoxelNeXt start); region -125 to 200 m [read] | Closest to our geometry. DetZero reports APH, not IoU |
| **Velocity** | [Sparse4D v3](https://arxiv.org/abs/2311.11722) with 8 future frames, Nov 2023 | mAVE **0.144 m/s** (0.142 with large backbone), nuScenes test, cameras only, 2 Hz; 0.202 without future [read] | Lidar + camera ensemble MV2DFusion-E, history only: 0.192 [read]. **No lidar offline paper found that reports velocity error** |

A claim of "state of the art" therefore needs: the WOD or AV2 benchmark for the public proof, and a rebuilt chain (B1) as opponent on our ~1000 sequences. Check data set terms first: WOD, nuScenes and HESTIA's labels are non-commercial [read in [HESTIA](https://arxiv.org/abs/2611.35146)].

---

## 2. Landscape by family

### 2.0 Our data against the public sets

| Set | Training sequences | Labelled rate | Note |
|---|---|---|---|
| WOD | 798 of 20 s | 10 Hz | about 158k training frames [read in STELLAR] |
| AV2 | 700 of 15 s | 10 Hz | 65.7k vehicle tracks in train + val [read in LabelFormer] |
| nuScenes | 700 of 20 s [memory] | 2 Hz | about 28k frames [memory] |
| LabelFormer highway set | 150 of 20 s | 10 Hz | 5.8k vehicle tracks in 188 clips [read] |
| [TruckDrive](https://arxiv.org/abs/2603.02413) (2026) | 3,828 in total, 15-25 s | - | 165k labelled frames, to 400 m [read] |
| **Ours, manual** | **about 7,500 of 30 s** | 2 Hz | about 0.45 M frames |
| **Ours, automatic** | **about 100,000 of 30 s** | 2 Hz | about 6 M frames |

- That is about 9 times WOD and 11 times AV2 in manual sequences. 3DAL trained its moving-vehicle refiner on 15.7k tracks in 1-2 days on one V100 [read]. **Amount of data is not our obstacle for learned refiners.**
- If our track density were between the two LabelFormer sets (31 to 77 vehicles per clip), 7.5k clips would hold roughly 230k to 580k vehicle tracks [own; to be counted].
- What can still block it: tracks may lack stable identities, or be labelled only in part of the frames. Study A must confirm.
- **We have fewer views per object.** 60 frames per clip at 2 Hz against 200 at 10 Hz. A car passing at a relative 50 m/s moves 25 m between frames. Published track-stage gains come from 10 Hz lidar; the gain at 2 Hz is unknown. The sweeps in between (Q-11) matter more for us than for any paper cited here.

### 2.1 Offboard labelling chains

| System | What each stage gives |
|---|---|
| 3DAL (2021) | vehicles AP 0.7/0.8: 1 frame 74.6/43.3, 10 frames 77.0/46.2, 5 frames + augmentation 79.7/49.4, + object stage 84.5/57.8 [read] |
| CTRL (2023) | see roadmap in 1b. Track length matters: cutting to 50 frames gives 77.1, unlimited 80.1 [read] |
| DetZero (2023) | vehicles L2 APH, Table 5: detector 75.09, + offline tracker 75.24, + geometry 77.17, + position 81.01, + score 82.92 [read]. **The tracker alone adds almost nothing to detection**; it makes the next stages possible. In the full chain a better tracker gives 78.1 to 82.9 |
| MoDAR (2023) | forecasts from other frames, past and future, enter the detector as points: 58.1 to 69.2 mAPH (CenterPoint), 69.9 to 76.4 (SWFormer, 3 frames) [read]. Learned fusion inside the detector beats box fusion afterwards (70.5 against 66.8, MoDAR points only) [read]. Used, with more sensors, to label STELLAR's 50 M examples [read] |
| Offline-Poly (2026) | needs no training: filter +0.3 AMOTA, full single-tracker chain 73.7 to 76.2, several trackers a bit more [read] |
| [Object permanence](https://arxiv.org/abs/2310.01288) (2023) | re-joins tracks across occlusion and fills the gap: AMOTA +0.6 to +2.2, identity switches 254 to 183 [read] |
| MotionSync (2026) | smoothing and gap filling, 81.3 to 83.1 HOTA [prior] |
| Foundation4D (2026) | cameras only. Window 2 / 8 / 32 / **48** time steps: 37.0 / 42.1 / 47.0 / **47.6** mAP; tracking score already falls at 48 (43.6 to 43.3). Backward smoothing 42.1 to 43.6 HOTA. Training on 64 H100 [read] |
| [HESTIA](https://arxiv.org/abs/2611.35146) (2026) | no human labels in the target domain: 0.337 mAP on nuScenes train. Student 0.664 against 0.820 for human labels [read] |

**Corrections to the earlier notes.** (1) The literature map says window length keeps paying; it saturates at about 2-3 s for cameras. (2) The study of 28 December calls 1.36 m / 2.54 m a "mean lengthwise error". It is **three standard deviations**; the typical error is about a third of it. The problem is real but smaller for the average moving object, and the 1 m limit is crossed mainly by the fastest ones. (3) DetZero's stage gains there (+2.08 / +3.46 / +5.92) differ slightly from Table 5 as I read it (+1.93 / +3.31 / +5.77). (4) MV2DFusion's "+10.6 over a lidar detector" compares with FSDv2 (its own table gives 37.6, so +11.0); against the stronger lidar-only LION it is +7.1.

### 2.2 Detectors without compute limits

**Lidar only.** AV2 val mAP [read in LION and MV2DFusion]: CenterPoint 22.0, FSD 28.2, VoxelNeXt 30.7, HEDNet 37.1, FSDv2 37.6, SAFDNet 39.7, **LION-Mamba 41.5**; voxel densification [VDM](https://arxiv.org/abs/2508.16069) 42.6 [snippet]. The step from dense to fully sparse is large, the steps after it are small. [RayMamba](https://arxiv.org/abs/2604.02903) adds +0.9 [snippet].

**Lidar + camera.**
- AV2: FSF 33.2, CMT 36.1, BEVFusion 38.8, SparseFusion 39.8, **MV2DFusion 48.6** [read]. Image queries as a depth *distribution* instead of a point give 46.4 to 48.6 there [read].
- nuScenes val: UniLION 72.2, with 4 frames 73.2 [read]; MV2DFusion 73.9 with a large image backbone [read]; Co-Fusion4D and [MambaFusion](https://arxiv.org/abs/2602.08126) about 74.9 [snippet, split not checked]. This benchmark is nearly saturated and short-range. **Do not choose by it.**
- [LRS4Fusion](https://arxiv.org/abs/2508.13995): sparse voxels to 250 m, 5 cameras + lidar on a truck: 41.6 (best other) to 52.6 mAP; future-prediction pretraining gives +3.0 of it, though its NDS falls (59.1 to 58.1) [read]. **The nearest published match to our setting.** No code found.
- **Late against mid fusion.** On 18 long-tail classes, combining a lidar detector with a separately trained 2D detector (57.0) beat end-to-end fusion (CMT 44.4, BEVFusion 45.5); AV2 at 50 m: 58.6 against 44.0 for lidar alone [read, [LT3D](https://arxiv.org/abs/2312.10986)]. Part of the gain is extra 2D training data (+4.5) and score calibration (+2.3). For rare classes late fusion is the stronger, simpler choice.

**Scale.** STELLAR [read]: up to 483 M parameters, 50 M automatic examples, then 600k human-labelled segments. From scratch 66.8, all stages 75.7 L2 APH (96 M model). Camera adds 0.8, map prior 0.4, 8 instead of 4 frames 0.7. Compute above 10 zettaFLOP. **Data and model size gave more than any architecture detail**, but our current model already trains on 95 % automatic labels, so part of this gain is already used [own].

**Beyond 150 m models break.** TruckDrive: TransFusion-L 30.1 / 22.3 / 22.3 mAP and BEVFusion 32.3 / 22.8 / 22.7 at 0-50 / 50-150 / 150-250 m; the camera model Far3D falls from 35.5 to 0.3 [read; the equal TransFusion values may be a typing error in the paper]. 2D detection at 150-250 m stays usable (DINO 43.2 mAP) [read]. So far cameras know *what* and *in which direction*, not *how far*.

### 2.3 Whole-sequence models

| Model | Idea | Evidence |
|---|---|---|
| [MAD](https://openaccess.thecvf.com/content/CVPR2025/papers/Agro_MAD_Memory-Augmented_Detection_of_3D_Objects_CVPR_2025_paper.pdf) (2025) | detector stays frozen; a small transformer (3.8 M parameters) merges detections with forecasts of remembered objects | WOD val SAFDNet 77.1 to 79.4; simply uniting both sets gives 16.4, so **learned re-scoring is the key**. AV2 cameras, vehicles 80-120 m: 4.7 to 8.1 and 13.9 to 17.2 [read]. Past only |
| [LiDAR MOT-DETR](https://arxiv.org/abs/2505.12753) (2025) | a transformer reads *all* boxes in a window and outputs cleaned boxes | CenterPoint 56.4 to 63.7 (past) to 67.1 (with future); stronger FocalFormer 66.4 to 67.2 to 68.3, where NDS does **not** profit from the future (72.5 to 71.7). 8 / 15 frames: 68.2 / 73.5 AMOTA, not yet flat [read] |
| [FASTer](https://arxiv.org/abs/2503.01899) (2025) | keeps few important points per object over 32 frames | L2 APH 74.98 at 4 frames, 76.06 at 32; +0.14 from 16 to 32 [read] |
| LabelFormer, CTRL | transformer or point network over one object's whole life | see 2.1. The input is one track; other objects are not seen |
| [Mask4Former](https://arxiv.org/abs/2309.16133) (2023) | **one query = one object in space and time**, on stacked scans, with a box as side task | 4D lidar segmentation 68.4 LSTQ; box side task +3.5 association; only 2 scans at once, then stitched [read] |
| [GTR](https://arxiv.org/abs/2203.13250) (2022) | trajectory queries group given 2D detections of a clip | cameras, association only [snippet] |
| [Le3DE2E](https://arxiv.org/abs/2311.15615) (2023) against [Valeo4Cast](https://arxiv.org/abs/2406.08113) (2024) | end-to-end track queries won AV2's challenge in 2023; a *modular* chain won in 2024 | [snippet]. End-to-end is not automatically better |

**Reading.** Point-level or feature-level history saturates early (about 1-3 s). Object-level context keeps paying up to the full 20 s (CTRL, MoDAR, MAD). So: **short window for raw data, whole recording for objects.**

### 2.4 Scene-level representations

- **Static world.** [MPA3D](https://arxiv.org/abs/2605.22997) (2026) feeds a reconstructed background (surface patches and Gaussians) to the detector: 80.1 to 81.7 L2 APH on a WOD subset [read]. The patches come from *several drives* through the same place. We have one drive, but the whole recording; the transfer is a hypothesis. Direct use: what stays empty or static over 30 s refutes false objects.
- **Moving objects by registration.** [SMORE](https://arxiv.org/abs/2406.13896): alternating surface reconstruction and pose fitting, with sensor timing. Centre error between key frames: 0.29 to 0.20 m at 1 Hz input, 0.40 to 0.22 m at 0.5 Hz (nuScenes) [read]. Objects under 50 points are dropped, so this is a near-range tool.
- **Rendering.** [HUGSIM](https://arxiv.org/abs/2412.01718): correcting noisy boxes through Gaussian rendering. Frame by frame it made positions *worse* (0.106 to 0.130); with a vehicle motion model it improved them (to 0.035); KITTI, artificial noise, units not given [read]. **The motion model does the work, not the renderer.**
- **Counter-evidence.** Joint registration of whole tracks beat smoothing only with idealised points; with realistic ray casting it was 0.006 IoU worse [read, [2609.34103](https://arxiv.org/abs/2609.34103)].
- **Scene flow.** [HiMo](https://arxiv.org/abs/2503.00803) repairs smeared fast objects: shape error down 79 % (AV2) and 81 % (highway trucks) [read]. [EulerFlow](https://arxiv.org/abs/2410.02031) fits one motion field to a full sequence without labels [snippet]. Both need dense sweeps and probably fail between 2 Hz frames [own].

### 2.5 Combining detectors

- 3DAL: augmentation +3.4 AP. DetZero and LoGoNet use ensembles for their top entries [read]. MV2DFusion with ensemble and augmentation 74.5 to 77.9 mAP [read]. AFDet: three models +2.2 mAP [prior].
- **Range experts.** Small cells near, large cells far: +3.2 CDS on AV2; train the expert on the *full* range, not only on its band [read, [range study](https://arxiv.org/abs/2308.04054)]. We already merge a separate long-range lidar model, by rules.
- **Learned merging** has the better evidence: MAD (above) and MoDAR (early 70.5 against late 66.8).
- Members must differ in sensor or representation. Five seeds of one model share their blind spots, and members trained on the same automatic labels share the same inherited errors [own].

### 2.6 Generative refiners and promptable detection

- [DiffuBox](https://arxiv.org/abs/2405.16034): diffusion over points around a box. Large gains when the *domain changes* (KITTI to Lyft 12.1 to 35.6 AP), none reported within one domain; best near, weak when points are few [read]. No diffusion model over whole tracks with measured label quality found.
- **Promptable 3D.** [WildDet3D](https://arxiv.org/abs/2604.08626): text, point or box prompt, optional depth input, zero-shot 40.3 ODS on AV2; depth input adds only 0.1 there; training data to 81 m [read]. One human box per track, spread by registration, lifts CTRL from 64.9 to 76.5 AP at 0.8 [read]. **The second is the useful form for us**: the prompt is a corrected box, and the refiner spreads it.
- Interactive4D segments several objects over stacked scans by clicks [snippet].

### 2.7 Radar, only as far as architecture is concerned (details: study C)

- Lidar with velocity per point doubled moving-vehicle AP at 200-400 m (CenterPoint 0.33 to 0.67) [read, [AevaScenes](https://arxiv.org/abs/2609.33230)]. Radar also measures radial speed, but far more coarsely, so this is a motive, not proof.
- Radar in camera-lidar re-scoring: gains beyond 50 m within noise [snippet, [CLOCs-R](https://arxiv.org/abs/2611.04300)]. On TruckScenes about 43 % of objects have no radar return in the current frame [read, [EviScope](https://arxiv.org/abs/2611.24451)].
- **Rule for all blueprints:** radar is an optional token source with training-time dropout. A recording without radar must work. The gain is measured on the same sequences with radar on and off.

---

## 3. Comparison table

Fit: judged for 5 cameras + lidar (+ radar), 200 m, 2 Hz, 30 s. Memory is given only if published. Licences are those shown on GitHub on 2026-12-29 for the **code**; weights trained on WOD, nuScenes or AV2 carry the data terms as well, so plan to train on our own data.

| Candidate | Best number | Range tested | Fit | Published cost | Code, licence | Main risk |
|---|---|---|---|---|---|---|
| CTRL | 82.3 L2 APH, WOD val | 75 m | High: whole-track refiner, simple | 8 x RTX 3090 for the refiner | [SST](https://github.com/tusen-ai/SST), Apache-2.0 | 10 Hz evidence |
| DetZero | 85.15 test | 75 m | High: size, position, score separate | not given | [repo](https://github.com/PJLab-ADG/DetZero), Apache-2.0 | complex, 3 models |
| LabelFormer | +4.5 to +10.4 mean IoU, more when the start is worse | -125 to 200 m | High: our geometry | fast on one RTX 2080 | none found | does not fix misses |
| MoDAR | +6.5 to +11.1 mAPH | 75 m | High for far objects | about 3 min per 20 s clip | none found | second training, self-confirmation |
| MAD | +2.3 L2 APH | 75 m; cameras to 120 m | High: detector stays frozen | 3.8 M parameters | none found | past only as published |
| MOT-DETR smoother | +10.7 / +1.9 mAP | about 50 m | High: boxes only, uses future | not given | none found | small gain on strong detector |
| Offline-Poly | 77.6 AMOTA | about 50 m | Good as baseline | CPU | announced, not found | tuned on validation set |
| MV2DFusion | 48.6 mAP AV2 | 200 m | **Best detector fit** | 8 x RTX 3090, 6 epochs AV2 | none found under the expected name | own rebuild needed |
| FSDv2 / SAFDNet | 37.6 / 39.7 | 200 m | Good lidar expert | - | SST, [HEDNet](https://github.com/zhanggang001/HEDNet), Apache-2.0 | small objects far away |
| LION | 41.5 | 200 m | Good lidar expert | 8 x V100 (WOD) | [repo](https://github.com/happinesslz/LION), Apache-2.0 | custom operators |
| UniLION | 73.2 nuScenes | 50 m | Medium | not given | public, **no licence** | not usable as is |
| FSF | 33.2 | 200 m | Medium | - | [repo](https://github.com/BraveGroup/FullySparseFusion), MIT | overtaken |
| LRS4Fusion | 52.6 own set | 250 m | High as design | not given | none found | not reproducible |
| STELLAR | 81.8 test | 75 m | Recipe yes, size no | > 10 zettaFLOP | none found | compute |
| Late 2D + 3D fusion | 57.0 long tail | 50 m | High for rare classes | 8.5-12.5 GB at inference | MIT [read] | drops objects seen only in 2D |
| Mask4Former | 68.4 LSTQ | - | Idea for B5 | batch 4, 30 epochs | not checked | 2 scans only |
| SMORE | 0.29 to 0.20 m | needs >= 50 points | Near range only | not given | none found | far objects dropped |
| Box time correction | errors to 2.5 m found | - | **High, no training** | CPU optimiser | [repo](https://github.com/alexandre-justo-miro/annotation-correction-3D-boxes), MIT | needs point time |
| HiMo | shape error -79 % | - | Good if sweeps exist | - | [repo](https://github.com/KTH-RPL/HiMo), Apache-2.0 | needs 10 Hz |
| DiffuBox | domain change only | 80 m | Low | ran on an A6000 | licence unclear | no in-domain gain shown |
| WildDet3D | 40.3 ODS zero-shot | to 81 m | Helper for rare classes | - | custom licence, check | weak depth |

---

## 4. Blueprints

Rules for all: the ~1000 test sequences are read once per finalist. Every kill test and threshold uses a **development split cut from the 7.5k manual training sequences, by recording**. Scores are split by class, range, speed and point count. "Kill" means stop or drop to a later stage.

### B1. The proven chain, rebuilt with 2026 parts (safest)

```
 lidar(+-sweeps), cameras, (radar)
   ├─ expert 1: sparse lidar detector, near cells ─┐
   ├─ expert 2: sparse lidar detector, far cells ──┤
   ├─ expert 3: lidar+camera queries (200 m) ──────┼─> calibrated merge ─> forward+backward
   └─ expert 4: 2D detector lifted by lidar/radar ─┘    association, gaps, re-joining
                                                                   │
     labels + quality <── score model <── whole-track refiner <────┘
                                          (points, image crops, radar hits, boxes of ALL frames)
```

- **New against a one-frame detector + tracker:** past and future sweeps in each detector; experts that differ by sensor and cell size; a network that sees one object's entire life and outputs one rigid size, all poses, velocity and a score.
- **State of the art it copies:** MV2DFusion (detector), CTRL/DetZero (track stage), LabelFormer (one model, long range), LT3D (rare classes). **What is new:** the combination at 200 m, with camera and radar evidence *in the track stage*. All refiners above use lidar only; [Fusion4DAL](https://dblp.org/rec/journals/ijcv/YangWZTLWDZ25.html) (IJCV 2025) is a lidar-camera offline detector but not readable to me.
- **Training order:** automatic labels first, then finish on the 7.5k manual sequences (STELLAR's recipe). Refiners on **out-of-fold** detections only, otherwise they learn from errors that are too small.
- **Cost.** Refiner: small; 3DAL's took 1-2 days on one V100, ours has more tracks, so days on one A6000 [own]. Detectors: each a full training. MV2DFusion was trained on 8 x 24 GB cards; on one A6000 one expert at a time, over weeks for 6 M frames [own, to be measured]. Start with today's detector as expert 3.
- **Risk.** Experts share label errors. Error chains: a swapped identity spoils a whole track.
- **Cheapest kill test (days, no training).** On the development split, feed perfect values into the *existing* output, one at a time: perfect size, perfect centre, perfect yaw, perfect association, false objects removed, misses filled if any frame detected the object. If perfect size + centre + yaw gives almost nothing in the 1 m score *and* in velocity error, **drop the learned refiner** and spend everything on decisions (B2).

### B2. Scene editor: a set model over all detections of the recording

```
 all boxes of all experts, all 60 frames, low threshold (+ appearance vector, point count,
 radar speed, "was this place visible / empty?")
        ──> transformer over space, time and source ──> keep / delete / move / join / ADD
        ──> object tracks with confidence
```

- **Idea.** Treat labels as a noisy text and train an editor. It sees every detector's opinion before and after each moment, plus the neighbours. It replaces hand-written merging, thresholds, birth and death rules.
- **New against detector + tracker:** decisions use the full 30 s and all sources at once, and are learned from 7.5k manual sequences. New against MAD: future as well as past, whole recording, several detectors. New against the MOT-DETR smoother: 60 frames, sensor evidence and visibility, an explicit "add" action.
- **Evidence.** MAD +2.3 on a strong detector, naive union collapses; MOT-DETR +7.2 mAP past and +10.7 with future on a weak detector, but only +0.8 and +1.9 on a stronger one [read]. **Expect the small end** if the base is strong.
- **Cost.** Small. MAD has 3.8 M parameters. Input: for example 60 frames x 300 boxes = 18,000 tokens, fine on 48 GB with local or factorised attention [own]. The expensive part is one inference pass over the 7.5k sequences with out-of-fold models.
- **Risk.** It learns the habits of one detector version and must be retrained with each. It can invent plausible objects: measure false objects separately.
- **Cheapest kill test (1-2 weeks).** Dump today's detections at a low threshold for about 1000 manual training sequences that the detector did not train on. Train (a) gradient-boosted trees on track features, (b) a small transformer. Compare with today's tracker, retuned on the same data. **Kill if (b) does not beat (a)**, or if neither beats the retuned tracker beyond seed noise at equal false-object rate.
- **Second gate:** share of missed manual objects with *any* low-score box within 2 m in *any* frame. If small, no editor can help; recall must come from detectors or B5.

### B3. One big offline network, scale first

```
 7-9 key frames, past AND future, all sensors ──> sparse window transformer (100-500 M parameters)
     pretrain: automatic labels + predict missing sweeps ──> finish: 7.5k manual ──> centre frame
```

- **New:** the future window plus size; no expert zoo. Follows STELLAR and LRS4Fusion.
- **Evidence.** 66.8 to 75.7 through pretraining stages; 25 M / 96 M / 483 M parameters: 47.8 / 71.5 / 78.3 without the middle stage [read; the first value looks oddly low]. LRS4Fusion: +3.0 mAP from label-free pretraining at 250 m.
- **Cost.** 6 M frames at 5 samples per second = 14 days for *one* pass on one card [own arithmetic, the rate is an assumption]. Needs a cluster of 8 or more large cards. STELLAR's volume is out of reach.
- **Risk.** Pays mostly for what the automatic labels already contain; copies their errors with more conviction. STELLAR's authors name label quality as a limit.
- **Cheapest kill test.** Train the same detector on 10 %, 30 % and 100 % of the data, and once at double width, each finished on manual labels. If the manual score is flat from 30 % to 100 % and at double width, scale is not our limit. Two seeds for the end points.
- **Verdict:** later, with better labels from B1/B2 as fuel.

### B4. Explain the recording: optimisation with physics and sensor timing

```
 tracks from B1 ──> static world (30 s of points) + rigid object shapes + vehicle motion model
                    + firing time of every point ──> adjust all poses, sizes, velocities together
                    ──> residual = quality of each box
```

- **New:** no box is accepted because a network said so; it must explain points, pixels, radar speed and the *empty* space, at the exact time each was measured.
- **Evidence for:** SMORE; HUGSIM with motion model; time correction raises the fit of points inside boxes by 17 to 30 % [read]. **Against:** the 2609.34103 test with realistic views.
- **Cost.** No training for the basic form; minutes to hours per recording if surfaces are rendered [own guess]. For 100k recordings only the light form (motion model + point time) is realistic.
- **Risk.** Far objects have too few points; pedestrians and articulated trucks are not rigid; needs per-point time.
- **Cheapest kill test (one week).** 200 fast tracks from the development split. Plot lengthwise residual against speed and lidar azimuth. **No trend: no time problem, stop.** Otherwise compare light optimisation with plain backward smoothing. If smoothing is as good, keep only the time correction.
- **Verdict:** the time correction belongs in B1 at once. The rendering part is a near-range quality check, not the engine.

### B5. The ground-breaking one: object-life model with a cross-sensor truth test

```
 every frame, each sensor ──> frozen or light encoders ──> only the interesting tokens kept,
                              each with 3D position (or viewing ray), exact time, sensor type
                                          │  60 frames x ~2000 tokens
                                          ▼
      one query = ONE OBJECT FOR ITS WHOLE LIFE
        output: class, one rigid size (or two parts for articulated trucks), birth, death,
                smooth path in continuous time (velocity = its derivative), visibility per frame
                                          │
                                          ▼
      TRUTH TEST: hide one sensor or some frames; does the life predict what they saw?
        lidar: hits and free space   camera: object in this crop?   radar: return and radial speed?
                 passes ──> label        fails ──> drop, or send to a human
```

**What is new**
1. **The unit of prediction.** Not a box per frame that is linked later, but one object with one size and one continuous path. Identity switches, flickering size and velocity that contradicts position cannot occur *inside* a prediction. Two lives can still split or merge wrongly.
2. **Whole recording at once:** a truck clear at 60 m in second 20 is the reason why three points at 190 m in second 3 are labelled.
3. **Sensors at their own times.** Output is continuous in time, so camera, lidar and radar need no common frame. This also absorbs the lidar time offset, *if* point time is available.
4. **The truth test.** Hidden measurements give a quality signal **without human labels**, on all 100k sequences. It can train the model there without copying the old labels, and rank what people check.

**Closest published work, and the difference**

| Work | Shares | Lacks |
|---|---|---|
| Mask4Former | one query per object in space-time | 2 scans, segmentation, lidar only, no path |
| GTR | trajectory queries over a clip | needs given detections, 2D |
| LiDAR MOT-DETR smoother | all boxes of a window, future | output per frame, no raw sensor data in the smoother, 15 frames |
| LabelFormer / CTRL | whole life of one object | needs a finished track, no birth or death |
| Track-query networks (MOTR, Le3DE2E) | identity in the query | causal, box per frame |
| LRS4Fusion, TREND | hidden future as teacher | used for pretraining, not to judge a label |
| SMORE, HUGSIM | explain sensors by objects | need initial tracks, no detection |

In about five targeted searches I found no paper that combines whole-recording life queries, metric boxes, several sensors and a held-out-sensor test. That is weak evidence of novelty, not proof. The search should be repeated before any public claim.

**Which of our advantages makes it possible**
- **7.5k manual sequences**: whole-life supervision is rare (one example per object, not per frame). 700 public sequences may be too few; ours are about ten times as many.
- **100k automatic sequences**: start lives from existing tracks, then learn from the truth test.
- **Three sensor types**: a hidden-sensor test needs independent sensors. Radar speed is an independent witness for velocity. Where radar is missing, the test runs with lidar and cameras.
- **Whole 30 s recordings** and no latency duty.

**Evidence that it could work (indirect only):** longer object context keeps paying (CTRL 77.1 to 80.1 from 50 to 200 frames); space-time queries work in segmentation; the box side task improved association by 3.5; motion models make optimisation stable (HUGSIM). **There is no direct evidence for 3D boxes over 30 s.**

**Cost.** About 120,000 tokens per recording and 500 life queries. Cross-attention is feasible on 48 GB with memory-efficient attention and cached encoder features; encoder and decoder cannot be trained together on one A6000 [own]. A first version trains only the decoder. Full training needs several cards.

**Risks.** (a) DETR-type models learn slowly; a whole life is a harder target than a box. (b) Averaging can smooth away hard braking. (c) At 2 Hz the path between frames is guesswork. (d) The truth test cannot judge an object no other sensor sees, and can reward "parked" guesses in empty regions; far objects may be untestable. (e) The effort may end level with B1 + B2.

**Kill tests, cheapest first**
1. **Truth test alone (1-2 weeks, no training).** Take manual boxes, automatic boxes, and manual boxes shifted by 0.5, 1 and 2 m or placed at random. Score each with hidden lidar frames, cameras and radar. **Kill the truth test if it does not separate good from bad better than detector score plus point count**, by range. Useful even if B5 dies, as label quality.
2. **Room check (days).** After B2: which share of remaining errors is "evidence exists in another frame or sensor"? If small, there is nothing for a life model to win.
3. **Small life decoder (3-4 weeks).** Frozen features of today's detector, 1000 to 2000 manual sequences, vehicles only, seeded by B1/B2 tracks plus free queries. **Kill if it does not beat B2 on the same inputs** in 1 m score or velocity error, two seeds, especially beyond 100 m.
4. Only then full training with all classes and the 100k sequences.

**If it works,** the claim would be: first offline system that predicts object lives directly from three sensor types and checks itself against hidden measurements, better than a rebuilt B1. That needs our ~1000 test sequences plus one public set.

### Ranking

| Rank | Blueprint | Value if it works | Probability (my judgement) | Effort | Role |
|---|---|---|---|---|---|
| 1 | **B1** chain | high | high | medium to high, in steps | product and strong baseline |
| 2 | **B2** scene editor | medium to high | medium to high | low | goes into B1 as the merge stage |
| 3 | **B5** object lives | highest | low to medium | high | gated bet; kill test 1 can start now |
| 4 | **B4** explain | medium, near range | medium | medium | time correction now, rest later |
| 5 | **B3** scale | medium to high | medium | very high | after labels improve |

**Weakest link of B1:** recall of the first stage beyond about 100 m. No later stage can refine an object that was never detected in any frame, and *all* evidence for the chain ends at 75 m with 10 Hz lidar.

**Order of the first experiments:** (1) oracle test of B1 and the "any frame, any low score" count; (2) time-trend plot of B4; (3) truth test of B5 on existing labels; (4) scene editor on dumped detections. Only the last one trains anything, and it is small. Together they decide where the large training budget goes.

---

## 5. Hype, or does not transfer

1. **"Surpasses human annotators".** Five sequences, vehicles, 75 m, agreement with one label style. Never quote it for our range.
2. **nuScenes leaderboards as guide.** 50 m, 32-beam lidar; the top is within a few points. Use AV2, TruckDrive, WOD beyond 50 m.
3. **Gaussian splatting or neural fields as box source.** They need boxes as input; the motion model brings the gain. Good for simulation and near-range checks.
4. **Diffusion over boxes.** Proven for a change of domain, not inside one domain.
5. **Open-vocabulary and foundation labelers as main source.** Student 0.664 against 0.820. Useful for rare classes and as an independent vote.
6. **Monocular promptable 3D with lidar hint.** The hint added 0.1 ODS on AV2.
7. **State-space against transformer backbones.** LION 41.5 against SAFDNet 39.7: real but small beside camera fusion (+7 to +11).
8. **Longer raw-point windows.** FASTer gains 0.14 from 16 to 32 frames; Foundation4D's tracking score falls at 48.
9. **End-to-end because it is modern.** The modular entry won the AV2 challenge the year after.
10. **"Unlimited" ensembles.** More copies of the same training data do not remove shared label errors.
11. **Object registration for far objects.** SMORE drops objects with fewer than 50 points; that is most of our problem zone [own, to be counted].

---

## 6. Open points

**About our data (study A or the target machine)**
- Do sweeps between the 2 Hz frames exist (Q-11), and per-point time? Decides B4, HiMo and half of B1's detector gain.
- Do manual labels have stable identities over all 60 frames? Decides B1's refiner, B2 and B5.
- Can we get out-of-fold detections, i.e. was any part of the 7.5k held out from the current model? If not, one fold model must be trained first.
- How many manual objects beyond 100 m have fewer than 5 points in one frame, and in all frames together?
- One count to confirm that the ~1000 test sequences are separate from all training sequences by *recording* (the owner says they were never mixed).

**About the literature**
- Fusion4DAL: still not readable. It should be bought or requested before B1 is called new.
- The live WOD and AV2 leaderboards were not checked; there may be stronger entries without a paper.
- No offline result beyond 75 m in lidar metrics except LabelFormer (vehicles, IoU only). No offline chain at 2 Hz lidar found.
- No code found for MV2DFusion, MAD, MOT-DETR, LabelFormer, MoDAR; I tried only the obvious repository names for some of them. Plan rebuilds.
- Papers of 2026 are mostly preprints. STELLAR, MPA3D and TruckDrive contain small internal contradictions.
- Many pages were read through a page-reading tool. Before a design rests on one number, open the table once, above all STELLAR Tables 5 and 6 and the reference-vehicle table of Drones as Annotators. DetZero's range table, LabelFormer, CTRL, MAD, MoDAR, MV2DFusion and MOT-DETR were checked in the raw text.

---

## 7. Sources

**Read (whole or in the relevant part)**
[3DAL](https://arxiv.org/abs/2103.05073) ·
[CTRL](https://arxiv.org/abs/2304.12315) ·
[DetZero](https://arxiv.org/abs/2306.06023) ·
[LabelFormer](https://arxiv.org/abs/2311.01444) ·
[MoDAR](https://arxiv.org/abs/2306.03206) ·
[Offline-Poly](https://arxiv.org/abs/2602.13772) ·
[Offline tracking with object permanence](https://arxiv.org/abs/2310.01288) ·
[STELLAR](https://arxiv.org/abs/2605.20390) ·
[MAD](https://openaccess.thecvf.com/content/CVPR2025/papers/Agro_MAD_Memory-Augmented_Detection_of_3D_Objects_CVPR_2025_paper.pdf) ·
[LiDAR MOT-DETR](https://arxiv.org/abs/2505.12753) ·
[FASTer](https://arxiv.org/abs/2503.01899) ·
[MV2DFusion](https://arxiv.org/abs/2408.05945) ·
[LION](https://arxiv.org/abs/2407.18232) ·
[UniLION](https://arxiv.org/abs/2511.01768) ·
[LRS4Fusion](https://arxiv.org/abs/2508.13995) ·
[Long-tailed 3D detection](https://arxiv.org/abs/2312.10986) ·
[Range study](https://arxiv.org/abs/2308.04054) ·
[Sparse4D v3](https://arxiv.org/abs/2311.11722) ·
[Foundation4D](https://arxiv.org/abs/2610.30340) ·
[Mask4Former](https://arxiv.org/abs/2309.16133) ·
[MPA3D, reconstruction as map prior](https://arxiv.org/abs/2605.22997) ·
[SMORE](https://arxiv.org/abs/2406.13896) ·
[HUGSIM](https://arxiv.org/abs/2412.01718) ·
[HiMo](https://arxiv.org/abs/2503.00803) ·
[Box annotation errors](https://arxiv.org/abs/2601.14038) ·
[Drones as Annotators](https://arxiv.org/abs/2609.06819) ·
[Differentiable box registration](https://arxiv.org/abs/2609.34103) ·
[DiffuBox](https://arxiv.org/abs/2405.16034) ·
[WildDet3D](https://arxiv.org/abs/2604.08626) ·
[HESTIA](https://arxiv.org/abs/2611.35146) ·
[AevaScenes](https://arxiv.org/abs/2609.33230) ·
[TruckDrive](https://arxiv.org/abs/2603.02413) ·
[EviScope](https://arxiv.org/abs/2611.24451)

**Snippet or abstract only**
[RayMamba](https://arxiv.org/abs/2604.02903) ·
[VDM](https://arxiv.org/abs/2508.16069) ·
[MambaFusion](https://arxiv.org/abs/2602.08126) ·
[Co-Fusion4D](https://arxiv.org/abs/2605.20301) ·
[GTR](https://arxiv.org/abs/2203.13250) ·
[Le3DE2E](https://arxiv.org/abs/2311.15615) ·
[Valeo4Cast](https://arxiv.org/abs/2406.08113) ·
[EulerFlow](https://arxiv.org/abs/2410.02031) ·
[TREND](https://arxiv.org/abs/2412.03054) ·
[Interactive4D](https://arxiv.org/abs/2410.08206) ·
[CLOCs-R](https://arxiv.org/abs/2611.04300) ·
[Fusion4DAL](https://dblp.org/rec/journals/ijcv/YangWZTLWDZ25.html)

**From our earlier study, not re-read:** MotionSync, AFDet.
