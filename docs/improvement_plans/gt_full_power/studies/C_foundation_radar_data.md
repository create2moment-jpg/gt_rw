# Study C: foundation models, radar and the data engine

Date 2026-12-29. Thread "GT at full power" (`../BRIEF.md`). Literature study, nothing was run; no code, weights or data downloaded.
Builds on `../../literature/gt_lidar_camera.md` B9 to B13 and does not repeat it. Corrections to earlier notes: section 5.3.

**Marks.** [read] = read in the paper or on the official page. Most pages were read through a page-reading tool; P10 and P14 as raw text. [snippet] = search result only. [memory] = not checked. [W] = from our workspace notes. [I] = my inference or arithmetic. Source keys (P1 ...) are in section 7.
Numbers from different papers use different data, ranges and metrics. They show a direction, not our gain.

---

## 1. One-page answer

**Build these three, in this order.**

1. **Held-out folds of the 7.5k manual sequences, and a learned "label judge" on top.** Fold sequences get predictions from models that never trained on them. This gives, without touching the ~1000 test sequences: the true error of our labels by class, range and speed; a list of wrong *manual* labels; realistic training data for a refiner and a judge; and an ensemble as a by-product. Everything else in this study plugs into it.
2. **A strong image branch and an open-vocabulary "second look" for far, rare and unusual objects.** Here cameras add facts that the lidar does not have. Evidence is good for rare classes and far range, weak for a plain backbone swap.
3. **Radar as an optional witness at track level.** It checks and explains labels, refines velocity where tracks are short or far, and stores "can the radar see this object?" as an attribute. Radar as *detector input* is a second experiment, worth it mainly if bad weather or far moving objects turn out to be a large error group.

**Leave out:** open-vocabulary or vision-language models as the *source* of boxes, camera-only 4D foundation models as the labeller, any label that only the radar supports, generative simulation as a first step, public lidar foundation weights (the ones checked are non-commercial).

### 1.1 How far can each area move the limit?

"Moves the limit" = supplies information or removes an error that more of the same training would not. "Makes cheaper" = same end point with fewer labels or less work.

| Area | Moves the limit | Published size and setting | Only makes cheaper |
|---|---|---|---|
| Camera added to lidar at far range (ordinary backbone) | **Yes** | Car AP 48.3 → 64.3 at 140-200 m and 16.4 → 29.5 at 200-225 m; one private data set, trained to 140 m [read, P10] | |
| Foundation models for rare classes | **Yes** | nuScenes long-tail set-up, "Few" group: 10.6 (own lidar-only) → 27.6; best earlier fusion 20.0. All classes 51.4 → 54.6 [read, P1] | |
| Larger image backbone inside a good fusion model | A little | R50 → ConvNeXt-L: 72.8 → 73.9 mAP, nuScenes [read, P2] | |
| Self-supervised lidar pretraining | A little at full labels | +3.7 mAP nuScenes, +2.2 Waymo at 100 % labels; +5.6 at 10 %, nuScenes [read, P3]. Equal training length not stated | **Mostly this.** We already have 100k labelled recordings for pretraining |
| Vision-language models | Class and size of vehicles, not position | Length error 0.26 m, width 0.08 m against human labels, private data [read, P4] | **Mostly this** (review time; not measured in P4) |
| Radar as detector input, good weather | Hardly | +0.4 mAP car on top of lidar + camera, up to 140 m [read, P10]; +0.5 AP "normal" weather, K-Radar [read, P11] | |
| Radar as detector input, snow and sleet | **Yes** | Lidar + camera → all three, K-Radar: heavy snow 57.1 → 65.8 cars, 39.6 → 68.9 bus/truck [read, P11] | |
| Radar for velocity | Only for short tracks, far objects, manoeuvres [I] | mAVE 0.303 → 0.250 m/s, nuScenes, lidar only, without offline tracking [read, P12]. After offline smoothing: **no published number found** | |
| Human labels: fixing time error of moving objects | **Yes, possibly the largest** [I] | Human boxes of objects ≥ 3 m/s off by up to 2.5 m [read, P5] | |
| Human labels: finding missing or wrong ones | **Yes** (cleaner ruler and training) | Missing labels in 32 of 46 scenes of a public set [read, P6] | |
| Auto labels for a *small* student | Yes for the student | Vehicles +5.8, pedestrians +1.5 AP with 100 % human labels plus ~75k auto-labelled segments, Waymo [read, P7] | |
| Auto labels for the *same strong* model | Not shown | At full labels a 1x-width student did not beat a 4x-width teacher [read, P7] | |

**What this means for the ceiling [I].** In good weather and near range the ceiling is set by our manual labels, not by the model (section 4.1). Room remains in four places: moving objects (time), far range (camera), rare classes (camera + mining), bad weather (radar). The share of each must be measured on the folds. I give no total percentage because no source supports one for our setting.

### 1.2 Boldest idea
A **label judge with independent witnesses**: several detectors that do not share sensors, and one small track-level model that decides existence, class, box error and velocity from all evidence. Details and kill test: section 4.5.

---

## 2. Foundation models

### 2.1 What they add when a good lidar is present

| Need | Verdict | Evidence |
|---|---|---|
| **Position, size, yaw of near objects** | Nothing | SAM 3 masks + one lidar sweep + rule-based box fit: 29.8 mAP, centre error 0.63 m [read, P8]. Supervised fusion is above 70 mAP on the same set [read, P2] |
| **Far range** | Camera yes, "foundation" part unproven | P10 used an ordinary backbone. P1 claims its largest gains far away, but shows range only as a figure |
| **Class** | Yes | Replacing a supervised 2D detector by an open-vocabulary one lifts "Few" from 12.2 to 27.6 in the same architecture [read, P1] |
| **Small objects** | Likely | Highway person AP 58.4 → 68.7, cones 82.6 → 88.9, vehicles only 86.7 → 87.2 against the same model without camera [read, P1] |
| **Unusual objects** | Yes, as candidates | SAM 3 finds 84 % of in-range objects with the right name on nuScenes; box-level coverage 96 % near and visible, 33 % far and heavily hidden [read, P8] |
| **Missed objects** | As a pointer for review | Objects the lidar misses (far, hidden) are also where SAM 3 is weakest. A second opinion, not a safety net |

**Lesson from P1 on design.** Most of the gain comes from letting lidar proposals *look at* image features (42.3 → 53.4 mAP). Extra camera proposals add 1.2. So give the image features to the detector and the refiner first; add camera proposals second. Also: dense monocular depth was better than lidar depth for lifting camera proposals (54.6 against 53.0). Likely reason: lidar is thin exactly there [I].

**Lesson from P9.** Lidar points painted with *frozen* DINOv2 features and accumulated over the whole sequence: 69.0 → 76.1 mAP. The setting used **true tracks** for accumulation, so it is an upper bound, not a result. But it is close to what an offline system can do with good tracks. It supports a second-stage refiner that reads painted, accumulated points.

### 2.2 Verdict table

Cost: E = evaluation only, 1T = one training, nT = several. "Gain" = my judgement beyond a good lidar + camera model.

| Model / family | Use in our system | Gain given lidar | Cost | Licence for company use | Risk |
|---|---|---|---|---|---|
| **DINOv2** ViT-L/g | Frozen image features for detector, refiner, judge | Medium for class and rare | 1T | **Yes**, Apache 2.0 code and weights [read] | Low |
| **DINOv3** | Same; better dense features [memory] | Unknown: I found no lidar-fusion test | 1T | **Unclear, legal check.** Own licence, no ban on commercial use found; bans military and ITAR use; notice "Built with DINOv3" on redistribution [read] | Take DINOv2 as baseline, swap only if it wins |
| **SAM 2 / 2.1** | Video masks, prompted by our projected boxes: visible share, points per object | Small, useful for checks | E | **Yes**, Apache 2.0 [read] | Mask swaps in crowds |
| **SAM 3 / 3.1** (848M) | Text-prompted video tracks: candidates for missed and rare objects | Medium for discovery | E | **Unclear, legal check.** Own licence, royalty-free; bans military use; terms may change; gated download [read] | Freeze a version and its licence text |
| **OWLv2**-L | Open-vocabulary 2D boxes (the choice of P1) | Medium for rare classes | E | **Yes**, Apache 2.0 [read] | Many false hits; needs lidar or time support |
| **Depth Anything 3** | Dense depth, scaled by lidar, for far camera proposals | Small to medium far away | E | **Per file:** metric-large, mono-large, base, small are Apache 2.0; large, giant and nested are non-commercial [read] | Far depth error in metres: never a box position |
| **MapAnything** | Multi-view geometry with known calibration | Small | E | Use the `-apache` weights; the main ones are non-commercial [read]. Sparse lidar input not documented | Moving objects |
| **VGGT** | Cross-camera geometry features | Small; lidar gives better geometry | 1T | Only the "Commercial" checkpoint, by form, no military use [read] | It estimates what our lidar and calibration already give |
| **MoGe-2; Concerto, Utonia** | Depth; lidar encoders | - | - | **No**: weights are non-commercial [read] | A search result said Apache for Utonia and Concerto; the official pages say CC BY-NC 4.0 |
| **Metric3D v2** | Depth used in P1 | as P1 | E | **Unclear**: code BSD-2, page asks commercial users to make contact [read] | Use Depth Anything 3 metric instead |
| **Foundation4D (the published one)** | Camera-only labeller | None as a labeller; 60.9 mAP camera-only [read, P13] | - | **No weights, code or licence found** [read] | Its *offline window* idea is useful, the model is not available |
| **Our in-repo `foundation4d` branch** | Test bed: frozen DINOv2 + cross-view + lidar prior | Unknown, never trained [W] | 1T | As DINOv2 / VGGT weights | A null result after one epoch means little [W] |
| **Self-supervised lidar pretraining** (masked occupancy, self-distillation) | Start weights for the lidar encoder | Small at full labels | 1T + pretraining | Own weights on own recordings: **yes**. P3 mentions no code release | Competes with plain pretraining on 100k auto labels |
| **Vision-language model** (e.g. Qwen3-VL) | Reviewer: class, vehicle type, "is there an object?" | Small to medium | E | **Yes**, Apache 2.0 for the 32B [read] | 32B needs about 66 GB in 16 bit [I]; on 48 GB use a smaller or compressed one |
| **FOMO-3D** (P1) | Recipe, not a download | See above | nT | No code release mentioned; parts differ in licence | Rebuild the idea in our detector |

**Pretraining data.** An open licence on weights does not clear the data behind them. Research driving sets are often non-commercial (P14 and P19 are CC BY-NC-SA). Legal should see one list: weights, licence text, version, training data.

### 2.3 Vision-language models as label checker
- **For it.** A small fine-tuned model found injected label errors in 2D with recall 0.96, precision 0.94. On the untouched KITTI set the system flagged 71 labels, of which 39 were real errors [read, P15].
- **Against it.** *Without* fine-tuning, the same model found 14 % and another one 1 % of the localisation errors [read, P15]. This is 2D; depth and yaw are harder.
- **Best use: vehicle size.** Make and model give factory dimensions. A hosted model reached length error 0.26 m and top-view overlap 0.88 against human labels, and suggested a longer box where the lidar missed part of a car (one case 0.62 m) [read, P4]. Hosted models are not allowed for us, so this must be repeated with a local one. The public-data test stopped at 55 m; failures were seen near 90 m.
- **Rule.** Fine-tune on *our* out-of-fold errors, ask closed questions, show several frames of the track, allow "cannot tell". Never ask for a distance or an angle.

### 2.4 Cheapest tests
| Test | Data | Stop if |
|---|---|---|
| F1: painted lidar. Small track classifier on out-of-fold boxes, with and without DINOv2 features per object | 1 fold | No gain in class errors, neither for objects with few nor with many lidar points |
| F2: discovery. SAM 3 or OWLv2 on 200 fold sequences; objects with image + lidar support but no manual label and no detection; humans check 200 | 1 fold + review time | Fewer real objects per 100 checks than a list from detector disagreement |
| F3: backbone. Same detector, same schedule, current backbone against frozen DINOv2-L | Fold split, 2 trainings, then second seed | Gain at > 80 m and in rare classes within seed noise |
| F4: self-supervised pretraining on 100k recordings against pretraining on their auto labels, same GPU hours | Fold split | Self-supervised start is not better |

**Compute note [I].** 100k sequences x 60 frames x 5 cameras = 30 M images. At an assumed 10 images per second that is about 35 days on one GPU. Run foundation models on the manual sequences and on *selected* auto sequences, not on all.

---

## 3. Radar

### 3.1 When does radar add something to lidar + camera?

| Situation | Verdict | Evidence |
|---|---|---|
| Good weather, dense lidar | Almost nothing | Lidar + camera → all: 77.1 → 77.5 mAP for cars, recall +1 %, up to 140 m [read, P10]. "Normal" weather 78.3 → 78.8 [read, P11] |
| Sparse lidar (32 beams, ±54 m) | Some, mostly two-wheelers | Lidar → lidar + radar: 59.3 → 62.0 mAP; bicycle 34.9 → 42.0, pedestrian 83.9 → 84.4 [read, P12]. No camera in this test |
| Rain | A little | Relative loss through rain: lidar + camera -4.0 %, all three -2.7 % [read, P10]. K-Radar rain 69.4 → 72.9 [read, P11] |
| Sleet, heavy snow | **Clear** | Cars: sleet 64.2 → 74.2, heavy snow 57.1 → 65.8. Bus/truck in heavy snow 39.6 → 68.9 [read, P11] |
| Fog | Not clear | Cars 93.4 → 93.7 [read, P11]. Large gains reported elsewhere are for *simulated* fog, against lidar alone [snippet, P16] |
| Spray | Not found | No test that isolates it |
| 120 to 200 m | Possible, unstable | Lidar 0.249 → lidar + radar 0.279 AP; in rain 0.316 → 0.402. **But lidar + camera + radar only 0.187** [read, P14]. Simple baselines, short training: naive three-sensor fusion can lose |
| Velocity in one frame | **Clear** | mAVE 0.303 → 0.250 m/s [read, P12] |
| Hidden objects by multipath | Research only | Pedestrians and cyclists around corners, reflected by walls or parked cars: AP 0.68 / 0.62 at overlap 0.1, tracking score 0.58 [read, P17]. No false-alarm rate, no maximum range reported |
| Hidden vehicle ahead (path under a car) | Plausible | I found no measured rate. Offline, lidar often sees the object earlier or later in the track [I] |
| Confirming real objects | Yes when present, no when absent | Many real objects have no radar point (section 3.5) |

**Doppler at far range.** With an FMCW *lidar*, Doppler lifts AP of moving vehicles at 200-400 m from 0.33 to 0.67 (CenterPoint, single frame) and cuts the speed error from 13.0 to 3.4 m/s [read, P18]. That proves the value of the *signal*, not of our radar: such a lidar has far better angles.

**MAN TruckScenes** has lidar + 4D radar and labels to about 230 m, but the paper gives only single-sensor baselines: lidar 0.27 mAP, radar 0.07 [read, P19]. **View-of-Delft**: lidar + radar over a simple lidar-only model, pedestrian 55.6 → 66.2, car 66.0 → 69.1 [read, P16]. No strong camera in either.

### 3.2 How much can Doppler help *after* offline tracking? [I]
Assume a centre error of 0.15 m per frame, independent, 2 Hz, five frames (±1 s), steady motion. The velocity error of a line fit is 0.15 / √2.5 = **0.09 m/s**. Radar velocity resolution is about 0.1 m/s [W] and covers only the radial part. So for a long, clean track Doppler adds little. With 0.5 m centre error (far objects) the fit gives 0.32 m/s, and Doppler helps. It also helps at the first and last frames, for tracks of 1 to 3 frames, and when braking within the window.
Frame errors are not truly independent, so the real error is larger. Test R1 measures it.

**A second use may be worth more: finding time errors.** Boxes of moving objects are shifted along the direction of travel when the scan time is ignored (P5; our suspicion F-157 [W]). Doppler gives a speed that does not depend on box positions. If track speed and Doppler agree, but the box is shifted against the camera, and the shift grows with speed, then the clock is wrong, not the object.

### 3.3 Verdict on the three roles

| Role | Verdict | Why |
|---|---|---|
| **(a) Input of the detector** | **Later, only with proof** | Gain near zero in good weather, clear in snow. Naive fusion can lose. Highest danger of copied radar errors |
| **(b) Refinement and velocity** | **Yes, small module** | Clear physics, works per track, easy to switch off |
| **(c) Independent checker + visibility attribute** | **Yes, first** | No influence on box position. Gives new information that the release model needs |

Order: (c), (b), then (a) if the error table asks for it.

### 3.4 If role (a) is tried: which form
- **One model, trained on all sensor subsets, attention weights per sensor** (ASF, P11). One set of weights, tested on every subset: L 73.0, L+R 77.3, C+L 76.4, all 79.3 (cars). Training on subsets also *raised* the full result by 1.7 to 1.8 [read]. So the same checkpoint gives the on/off test.
- **Modality dropout** (UniBEV, P20) works for lidar and camera. Without camera-only training, camera-only falls to 3.0 mAP. The paper does not test whether dropout costs anything with all sensors present [read]. Use an explicit "radar absent" token, not a zero map [I].
- **Not** plain concatenation of three bird's-eye maps: see the 0.187 of P14.

**Workspace facts to settle first [W].** An offline radar variant of GT exists (`_5v5r1l`). It uses only past radar and drops the freshest points by an online latency rule (F-92, hypothesis). Raw radial velocity, signal-to-noise, quality flags and the ambiguity interval are not loaded (F-60). Offline work needs a window centred on the label time and all these fields.

### 3.5 The danger of copied radar errors, and the value of visibility
The release model learns camera + radar. If its labels contain radar mistakes, three things go wrong [I]:
1. **Ghosts become truth.** Mirror objects, wrong angles and velocity wraps are taught. On automatically labelled validation data the model would even look better.
2. **Radar becomes the gatekeeper.** If objects without radar support are removed, the model learns "no radar, no object". That is wrong for pedestrians and parked cars.
3. **Shared bias.** A label pulled towards radar points moves to the near, strongly reflecting edge.

**Objects the radar cannot see are common.** On nuScenes 84 % of cars, 64 % of pedestrians and 53 % of cones have at least one radar point [read, P21; the high point counts suggest several sweeps are added up]. In K-Radar, 25.6 % of the lidar-based labels were judged invisible to the radar. With revised labels a radar-only detector gained 1.9 to 2.8 AP [read, P22]. The criterion is not described, and it is not clear whether test labels changed too, so the gain is not clean.

**Rules**
- Radar never creates a label alone. A radar-only track becomes a *question* for review.
- Radar never moves position, size or yaw.
- Radar may change velocity only if lidar track and Doppler agree within their errors, and only the radial part. Keep both values.
- Radar silence never deletes a label.
- Each label carries `radar_evidence`: `supported`, `expected_but_missing`, `not_expected` (hidden, too far, weak reflector), `no_radar` (outside view or not recorded), plus the number of points.

**What the attribute buys**
- *Training:* ignore band or low weight for `not_expected` objects in the **radar-only** auxiliary loss. In the fused loss they stay: the camera must learn them.
- *Evaluation:* split misses into "a sensor had evidence, the model failed" and "no sensor had evidence". Only the first can be fixed by training. This gives the release model its own ceiling.
- *Label check:* `expected_but_missing` on a moving truck at 60 m is suspicious.

**How to get it.** Train a small model on manual tracks: from class, range, angle, size, speed, visible share and weather, predict whether radar points fall in the box. Use *lidar-based* boxes only.

### 3.6 Cheapest test for each role

| Test | What | Stop if |
|---|---|---|
| **R0** (c) | On manual fold sequences: share of tracks with radar support by class and range. Fit the visibility model | Not better than a table by class and range. Then use the table |
| **R1** (b) | Speed from the smoothed lidar track against Doppler along the same line of sight, by track length, range, acceleration. For truth use long clean tracks and **hide** frames to make them short | Doppler does not improve short or far tracks beyond the bootstrap interval |
| **R2** (c) | 200 suspicious labels chosen by radar, 200 by detector disagreement, 200 at random; same reviewers, blind to the source | Radar finds under 1.5x the errors of random, or none that disagreement misses |
| **R3** (a) | Form of 3.4 with radar on and off | See below |

**Fair test for R3**
1. One checkpoint, trained with radar dropped at random. Judge the **same sequences** with radar on and off. Report the difference per sequence, with a bootstrap over recordings.
2. Also train a model that never saw radar. "On against off" alone is unfair: the dropout model may be weaker without radar than a pure lidar + camera model. The honest gain is *radar on against pure lidar + camera*.
3. A placebo: radar from another recording. If the score does not fall, the model ignores radar.
4. Split by weather, range (0-50, 50-100, 100-150, > 150 m), moving/parked.
5. Do all choices on folds of the 7.5k. The ~1000 test sequences are used once, as one set, at the end.
6. Then the real question: train the release model on labels made with and without radar, score on manual labels. If (a) copies radar errors, it shows here.

---

## 4. The data engine

**Data (owner):** ~7.5k manual and ~100k automatic training sequences, 30 s at 2 Hz; ~1000 manual test sequences. That is about 0.45 M manual and 6 M automatic frames, ratio 1 to 13.

### 4.1 How good are humans? (the ruler)

| Study | Setting | Result |
|---|---|---|
| Waymo offboard study [read, P23] | 5 sequences, vehicles, 12 people, each sequence labelled again by 3 | Overlap with the released labels: 3D **80.9 %**, top view **88.0 %** |
| Same, by range | 0-30 / 30-50 / > 50 m | 3D 85.8 / 80.3 / **72.6**; top view 91.3 / 87.3 / **82.7** |
| Same, automatic labels | | 3D 80.3; above 50 m **76.3**, higher than the humans. Object sets differ, so only a hint |
| Same, as detection score | AP at overlap 0.7 / 0.8 | Humans 86.5 / 60.5; automatic 85.4 / 56.9 |
| Annotation tool study | Volunteers, same objects | Pairwise overlap about 78 to 94 % [snippet, P24] |
| Industry note | Fully visible objects, careful work | Rarely below 90 % [snippet, P25] |
| Moving objects ≥ 3 m/s [read, P5] | Original boxes of three sets | Off by up to **2.5 m**. Three-sigma spread along the travel direction 1.36 m (Argoverse 2), 2.54 m (TruckScenes), 2.17 m (private) |
| Missing objects [read, P6] | Lyft validation set | 32 of 46 scenes had missing labels |

**Not found:** human agreement on velocity, on existence beyond 75 m, for trucks and trailers, or for pedestrians.

**Reading for a 1 m criterion [I].** For a 4.7 m car, a top-view overlap of 88 % equals a pure lengthwise shift of about 0.30 m, 82.7 % one of about 0.45 m. So for *average* cars up to about 75 m, people agree well within 1 m, and position noise does not block a good score. What limits the score is: does the object exist, which class, is it hidden, and **time error of fast objects**, which alone can pass 1 m. A score of 1.0 is not reachable on a ruler with such errors, and a model that is *more* correct in time can even be punished. The size of this effect: one unchanged detector fell from 30.5 to 26.0 AP when only the validation labels were corrected (P5).

**Do this once:** 40 fold sequences labelled by two more people, independently, chosen by range, speed and class. Result: our own human-to-human F1 at 1 m. That is the ceiling line for every later report.

### 4.2 Folds: the backbone of the engine

**Set-up.** Split the 7.5k into 5 folds of ~1500 sequences (~90k frames each), by **recording and place**, not by sequence. Balance country, weather, road type. For each k: train on 4 folds + automatic labels, predict on fold k.

**Leaks to close**
- The current automatic labels presumably come from a model that has seen the 7.5k. A model pretrained on them has then seen fold k *indirectly*. Clean fix: automatic labels for model k come from a teacher without fold k. Cheap first step: do it for one fold and compare with the leaky version. If the difference is within noise, accept the leak and say so.
- Automatic sequences from the same recording as fold k are taken out of training for model k.
- Confirm by one count that the ~1000 are absent from both training sets, by recording.

**What the folds give**
1. **Honest error table** of the whole chain, on up to 7.5k sequences instead of 1000.
2. **Label errors in the manual set.** Confident out-of-fold detection without manual label, and the reverse. The method is known in 2D (5-fold, any detector) [snippet, P26]; a related 3D method had 69 % real errors in its top 10 per scene [read, P6].
3. **Training data for refiner and judge.** They must see boxes with realistic errors. In-sample boxes are too good, and a refiner trained on them learns to do nothing.
4. **Noise model** for automatic labels: chance of a missing, invented or shifted box by class, range, speed, points.
5. **An ensemble** of 5 to label the 100k, without extra training.

**Cost.** Five trainings on one A6000 is a lot. Start with **one** fold held out (6k / 1.5k). It gives 1 to 4 on a fifth of the data. Go to five only when the judge has shown value.

### 4.3 Using 7.5k clean against 100k noisy

| Question | Recommendation | Basis |
|---|---|---|
| Order | Pretrain on automatic, then finish on manual | Best-supported order in the earlier study (B9). In P7 mixing also works |
| Should automatic labels reach the final stage? | Only as a filtered share, per class. Test 0 %, 25 %, 50 % of each batch | P7: the best mix differs between vehicles and pedestrians |
| All 100k? | No. Drop near-duplicates and easy motorway hours; keep rare classes, far range, bad weather | [I]. P7 still gained at ~75k segments for vehicles, little for pedestrians |
| Uncertain labels | Ignore band, never background | Earlier study B9 |
| Which threshold? | Per class and range, from the fold error table | A learned, context-dependent threshold gained about 4 mAP over a hand-made one at **1 %** KITTI labels; the lead over the next best method shrinks from 4.2 to 0.7 at 2 % [read, P27]. Expect less for us |
| New round of labels | Only if the labeller got new information: a better refiner, a new sensor, future frames, human corrections | P7: no gain over a clearly stronger teacher |

### 4.4 The loop, step by step

| Step | Action | Output | Go on if |
|---|---|---|---|
| 0 | **Fix the clock.** Per-point time, moving-object correction for manual and automatic labels | Corrected ruler, old one kept | Lengthwise error no longer grows with speed |
| 1 | Hold out one fold; train; out-of-fold error table | Errors by class, range, speed, points, weather | - |
| 2 | Rule checks on all labels: size limits, jumps, speed against track, overlap, box under ground | Defect list | Cheap. Such rules reached 96 to 100 % precision in a rail data set, recall not measured [read, P28] |
| 3 | Correct the manual labels: top suspects from step 1, reviewed by people | Cleaner 7.5k | Suspects contain clearly more errors than random labels (start value: 30 % real errors) |
| 4 | Train the judge (4.5) on the fold | Calibrated number per track and attribute | Beats the raw score (4.5) |
| 5 | Relabel the 100k with detector or ensemble + refiner + judge | Labels with three bands: trust, ignore, review | - |
| 6 | Spend human time (4.6) | Corrected tracks from the 100k | - |
| 7 | Retrain GT and the release model; score on the held-out fold | Gain of the round | See the stop rule |
| 8 | At a milestone only: score on the ~1000 test sequences, once | Official number | - |

If the manual labels of the ~1000 share the time error, they need the same step 0 correction. That changes the ruler, not the training, and must be reported with both versions.

**Stop rule.** Stop the loop when, for two rounds in a row, *both* hold:
(a) the gain of the **release model** on the held-out fold is inside the spread of two seeds, and
(b) the remaining errors, reviewed by people, are mostly cases where the extra annotators of 4.1 also disagree.
(b) without (a): the labels are done, work on the release model. (a) without (b): the loop brings no new information; change the system, not the round.

**A small random audit runs alongside.** Suspect lists tell what is wrong, not how much. To know the share of wrong automatic tracks to ±1 point at 10 % errors needs about 3,500 random tracks with yes/no answers [I: binomial, more if tracks of one recording are alike]. ±2 points needs about 860. Statistical methods combine few human with many machine labels without bias (prediction-powered inference [snippet, P29]); I found no use for detection.

### 4.5 Boldest idea: a label judge with independent witnesses

**Idea.** Today one model decides, and its own score says how sure it is. Replace this by a court:
- **Witnesses** that share as little as possible: (1) lidar-only, whole recording, forward and backward; (2) camera-only with frozen foundation features and future frames; (3) open-vocabulary video tracks; (4) radar-only moving tracks; (5) the best joint detector.
- **Judge:** a small transformer over *one track candidate*. Inputs: the boxes of all witnesses over time, accumulated lidar points painted with image features, best image crops, Doppler residuals, visibility per sensor, "sensor absent" tokens. Outputs: exists (probability), class, error range of position, size, yaw and velocity, and "ask a human".
- It is trained only on out-of-fold candidates with manual truth. It never creates objects; it accepts, corrects, bands or asks.

**Why it could move the limit.** An error survives only if independent sensors make it together. The judge can *learn* where each witness is reliable, instead of fixed rules. New models can join without retraining the detector.
**Why it is risky.** All witnesses learn from the same manual labels and fail on the same hard objects. If their errors are strongly linked, the judge has nothing to add. I found no paper that builds this complete system for driving; the parts are known.

**Kill test (one held-out fold).**
1. Witnesses: today's GT retrained without the fold; the same model with camera off; the same with lidar off; OWLv2 or SAM 3 on a subset. If the model was not trained with sensors missing, the single-sensor outputs are weak; then add one small lidar-only training.
2. Measure how often witnesses are wrong *together* against chance, by class and range.
3. Fit a **small tree model** first, on simple features (scores, agreement, points, track length). Then the transformer.
4. Compare at equal precision: how many real objects does each keep? Fit on half of the fold and score on the other half, split by recording.

**Stop** if the tree model does not beat the calibrated raw track score in both ranking quality and recall at the working precision, by more than the bootstrap interval. **Do not build the transformer** if a first version does not beat the tree. The main cost is the one fold training; the judge itself is small.

### 4.6 Where to spend human time

| Rank | Task | Why |
|---|---|---|
| 1 | Correct suspects in the **7.5k manual** set | They train, tune and judge everything else |
| 2 | Double labelling of 40 sequences | Gives the ceiling |
| 3 | Tracks from the 100k where witnesses disagree, **whole track at once**, one good box carried along | One box per track lifted vehicle AP at .8 from 64.9 to 76.5 (earlier study, B11) |
| 4 | Rare classes found by image search over the 100k | New information, not more of the same |
| 5 | Random audit | Honest rate |

**Active selection.** Clever formulas are probably over-sold for our case: the published tests I saw use small label budgets [snippet]. With 7.5k labelled sequences, the main value is choosing *classes and conditions that are missing*, plus disagreement. Always run a random arm.

**Confidence for each label.** Not one number. Store per track: P(exists), class probabilities, expected error of position, yaw and velocity, supporting sensors, band, version of the labeller. Check calibration by class and range on the fold. The release model can then weight each attribute alone: a good position with unsure velocity still teaches position.

### 4.7 Long tail, simulation, synthetic data
- **First mining, then pasting, then generation.** The 100k real recordings surely hold more rare objects than we have used [I].
- **Verified synthetic objects:** image inpainting + depth + a vision-language check gave +0.4 to +0.7 mAP over normal object pasting on nuScenes, rare classes +0.7 to +2.9 [read, P30]. Real, but small. One of its two depth models (MoGe-2) has non-commercial weights.
- **Simulated lidar:** clear domain gap; about +2 to 3 % in segmentation [snippet, P31].
- **Good use of simulation:** testing the refiner and the clock correction, because the truth is exact. Not as training data for the first version.

---

## 5. Hype and traps

### 5.1 Hype
1. **"A foundation model replaces the detector."** The training-free result with lidar is 29.8 mAP (P8).
2. **"Auto labels are better than humans."** Five sequences, vehicles, up to 75 m (P23). And both may share the same time error.
3. **"Radar makes three-sensor fusion better."** In good weather +0.4 to +0.5 points (P10, P11). In one data set three sensors were *worse* than lidar alone beyond 120 m (P14).
4. **"Doppler solves velocity."** Only the radial part, and tracks already do most of it.
5. **"Self-training keeps improving."** Only with new information.

### 5.2 Traps
- **Weak baselines.** The headline gains of 9.7 and 20.1 points in P11 are against other fusion methods, not against its own lidar + camera.
- **Oracle settings.** The +7.1 mAP of P9 uses true tracks.
- **Licence by hearsay.** A search result named the wrong licence for two lidar models. Always open the model page and store the text.
- **Same teacher, two witnesses.** Two models trained on the same automatic labels are not independent.
- **The clock.** Correcting time in the training labels but not in the test labels can make a better model look worse.
- **Radar-visible scoring only.** Leaving out objects the radar cannot see makes any score better without a better model.

### 5.3 Corrections to earlier notes
| Note | Correction |
|---|---|
| Earlier study B12: evidence for the image backbone in fusion only indirect | There is direct evidence: +1.1 mAP from R50 to ConvNeXt-L (P2). Still nothing by range |
| Same: foundation models only "as second opinion for rare objects" | Too narrow. In P1 image features on *lidar proposals* gave the largest step (+11 mAP all classes, long-tail set-up) |
| Same, B9: automatic labels help the student | True for smaller students. For an equally strong model the gain is not shown (P7) |
| B13: humans 86.5 / 60.5 AP | Add the range split: human overlap falls to 72.6 % above 50 m (P23) |
| Literature map: Foundation4D as evidence for future context | Still fair, but camera-only; no weights or code found |

---

## 6. Open points
1. Does per-point lidar time survive, and do sweeps between the 2 Hz frames exist? Decides step 0 and test R1.
2. Which model made the automatic labels, trained on which manual sequences? Needed for the leak check.
3. Share of snow, sleet and heavy rain in our data. Decides whether role (a) is worth a training.
4. Does the manual velocity come from people, or is it computed from positions? If computed, it inherits every time and position error.
5. Legal: DINOv3 and SAM 3 licences, training data of Apache weights, military-use clauses.
6. Not settled by literature: radar gain *after* offline tracking; DINOv3 in lidar fusion; human agreement beyond 75 m; radar in spray.
7. Weakly read: the fog claim of P16, P24 to P26, P29 and P31 are snippets. P1 gives far-range gains only as a figure.

---

## 7. Sources

**Papers**
- P1 FOMO-3D, rare classes with foundation models: https://arxiv.org/abs/2603.08611
- P2 MV2DFusion: https://arxiv.org/abs/2408.05945
- P3 GhostPoint, lidar pretraining: https://arxiv.org/abs/2608.14428
- P4 Vehicle size from vision-language models: https://arxiv.org/abs/2605.21747
- P5 Systematic errors in 3D box annotations: https://arxiv.org/abs/2601.14038
- P6 Fixy, learned observation assertions: https://arxiv.org/abs/2201.05797
- P7 Pseudo-labeling for scalable 3D detection: https://arxiv.org/abs/2103.02093
- P8 Training-free open-vocabulary 3D detection with SAM 3: https://arxiv.org/abs/2609.19358
- P9 DualViewDistill (lidar + DINOv2 upper bound): https://arxiv.org/abs/2510.10287
- P10 DeepFusion, lidar + camera + radar to 225 m: https://arxiv.org/abs/2209.12729
- P11 ASF, availability-aware fusion, K-Radar (AP3D at overlap 0.3 quoted here): https://arxiv.org/abs/2503.07029
- P12 Bi-LRFusion: https://arxiv.org/abs/2306.01438
- P13 Foundation4D: https://research.nvidia.com/labs/sil/projects/foundation4d/
- P14 aiMotive data set (CC BY-NC-SA 4.0), Tables 24 and 27: https://arxiv.org/abs/2211.09445
- P15 AutoVDC, label checking with vision-language models: https://arxiv.org/abs/2507.12414
- P16 L4DR (tables read, fog claim snippet): https://arxiv.org/abs/2408.03677
- P17 Radar around street corners: https://arxiv.org/abs/1912.06613
- P18 AevaScenes, FMCW lidar: https://arxiv.org/abs/2609.33230
- P19 MAN TruckScenes (CC BY-NC-SA 4.0): https://arxiv.org/abs/2407.07462
- P20 UniBEV: https://arxiv.org/abs/2309.14516
- P21 CRAFT, radar points per class: https://arxiv.org/abs/2209.06535
- P22 RTNH+, radar-invisible labels: https://arxiv.org/abs/2310.17659
- P23 Offboard 3D detection (Table 13: human agreement): https://arxiv.org/abs/2103.05073
- P24 LATTE: https://arxiv.org/abs/1904.09085
- P25 Annotation expectations: https://kognic.com/articles/annotation-expectations
- P26 ObjectLab: https://arxiv.org/abs/2309.00832
- P27 Learned pseudo-label selection: https://arxiv.org/abs/2509.23880
- P28 Automated quality check of annotations: https://arxiv.org/abs/2603.00114
- P29 Prediction-powered inference: https://arxiv.org/abs/2301.09633
- P30 VERIA: https://arxiv.org/abs/2603.24294
- P31 RareBoost3D: https://arxiv.org/abs/2510.10876
- Also read, not used for a claim: SAMFusion https://arxiv.org/abs/2508.16408 (radar changed together with the proposal source), TruckDrive https://arxiv.org/abs/2603.02413 (no radar result), Utonia https://arxiv.org/abs/2603.03283 (no 3D detection result)

**Licence pages read on 2026-12-29**
- DINOv2 https://github.com/facebookresearch/dinov2 ; DINOv3 https://ai.meta.com/resources/models-and-libraries/dinov3-license
- SAM 2 https://github.com/facebookresearch/sam2 ; SAM 3 https://raw.githubusercontent.com/facebookresearch/sam3/main/LICENSE
- Depth Anything 3 https://github.com/ByteDance-Seed/Depth-Anything-3 ; MapAnything https://github.com/facebookresearch/map-anything ; VGGT https://github.com/facebookresearch/vggt
- MoGe https://github.com/microsoft/MoGe ; Metric3D https://github.com/YvanYin/Metric3D
- Utonia https://github.com/Pointcept/Utonia ; Concerto https://huggingface.co/Pointcept/Concerto
- OWLv2 https://huggingface.co/google/owlv2-large-patch14-ensemble ; Qwen3-VL https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct
