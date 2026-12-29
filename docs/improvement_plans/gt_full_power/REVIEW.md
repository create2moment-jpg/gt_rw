# Independent review of DESIGN.md

Date 2026-12-29. Reviewer: Opus, not an author. Version reviewed: DESIGN.md of 08:05, with the new section 3.5 (near box as ruler). No existing file was changed. No training, no project test.
**How checked:** [code] read in the reference; [sample] measured by me on the local GT test sample (three short recordings, 10 key frames each, one parked and without label files); [paper] text or page read; [page] licence field read at the source; [reasoning] my argument.
**The sample proves mechanisms and formats, not statistics.** Paths as in DESIGN.md.

## Verdict

**The direction is sound:** chain first, life model as a gated bet, scorecard before training. Three things must change before stages 0 to 3 start:
1. **Lidar clock:** right idea, wrong formula. The sample shows a better way to get the time, and that the effect is real. Move it to the front.
2. **Self-check of BOLD:** not held out as designed. The hidden sensor has already shaped boxes and tokens.
3. **Entry conditions:** stages 1 to 3 do not run on "existing predictions", and DEV is defined in two ways that contradict each other.

The near-box ruler is a good addition, but only as a secondary measure (section "Near box as ruler").

## Findings

| ID | Sev. | Claim | Evidence | Required change |
|---|---|---|---|---|
| R-01 | **P1** | S0: `t = t_ref + wrap(azimuth - azimuth_ref)/2pi x T`, **two constants per vehicle set-up** | **Wrong in form, right in idea** [sample]. Every stored scan starts near azimuth -90 deg, turns clockwise, and the file keeps firing order. But the scan start moves against the image time. In one moving recording about 35 % of the points are "no return" points at the sensor origin. Ego compensation shifted each by its own firing time, so they show the clock. Scan start relative to the image centre: **+7, +40, -27 ms, repeating every 3 key frames** (fit residual 1.7 mm; a constant start leaves 258 mm). Reason: 466.7 ms = 4.67 turns of 100 ms. A second moving recording shows the same 3-step pattern | `t = scan_start_k + ((-90 deg - azimuth) mod 360)/360 x T`, **one start per scan**, no wrap around `t_ref` (points run from about -27 to +140 ms). Get `scan_start_k` from ego-compensated points: no-return points, ego-body returns, beam pattern. No fast objects, no radar. Needs a moving ego vehicle |
| R-02 | **P1** | "If compensation already corrects objects, the fit shows a flat line"; S0 is one of several stage 2 items | In the sample moving objects are **not** corrected. For four moving cars the points shift inside the label box by 0.8 to 1.0 x speed x firing time (7 of 8 face fits; the eighth, 1.30, is noisy). The **labels do not follow** (7 tracks, pooled factor 0.01 and 0.00). Points of an object straight ahead lie about 48, 82 or 115 ms after the image centre: **1.4 to 3.5 m at 30 m/s**, changing by up to 2 m between key frames | First experiment, before the ladder. The detector must give a smooth box from points that jump by an amount it is not told. (a) Repeat on DEV, by compensation type. (b) Correct points per object in S3, S4, evidence store. (c) New cheap candidate for E1: true firing time as point feature. A *constant* label offset is invisible to this test; test it separately |
| R-03 | **P1** | B3 and stage 3: hide a sensor, the life must predict it | **Not held out** [reasoning]. Queries are seeded by S3 lives, tokens are detections of all experts, E1 fuses lidar and cameras. Manual boxes were drawn on the same lidar | Rebuild detections, linking and fit **without** the hidden sensor or frames. Radar is the only clean witness for today's camera + lidar boxes. State per test what the box has seen |
| R-04 | **P1** | Stage 3 kill test with "deliberately shifted" boxes | Too easy: a box shifted by 1 to 2 m loses its points. No margin named | Real negatives: out-of-fold false detections, wrong links, reviewed label errors. By range and number of sensors. Fix the margin before the run |
| R-05 | **P1** | Stages 1 to 3 "use existing predictions", cost "days" | (a) The saver drops scores under 0.3 (`bbox3d_prediction_saver.py:70`), so a **new inference run** is needed. (b) No usable checkpoint confirmed. (c) "After tracker" needs the owner's tracker, **not in the checkout** (study A 9.7). (d) DEV is cut from *training* data (line 7), which today's model has seen; only the manual part of the validation usage is unseen, size unknown | Entry: checkpoint, one inference run at 0.05, tracker output, count of unseen manual sequences by class and range. If too few, train the fold first |
| R-06 | **P1** | Stage 4 stops BOLD if the small life decoder does not win | The small version lacks unexplained evidence, self-check and hindsight, the parts called new. Failure would **not** refute BOLD. The opponent lacks S4, so a pass would not show BOLD beats SAFE | Add unexplained lidar clusters and camera rays to the small version. Opponent: SAFE **with** S4. Margin fixed before |
| R-07 | P2 | Folds: S4 and S5 learn only from out-of-fold lives | With one fold both use the same 1.5k sequences, so the judge sees S4 on S4's own training data. The automatic labels come from a model trained on this data set (`GT/definitions.py:114-116`), so the fold leaks in indirectly. Study C 4.2 says so, DESIGN drops it | Split the fold by drive: fit S4, fit and calibrate S5, gate. Test or report the teacher leak |
| R-08 | P2 | DEV serves thresholds, judge, calibration, stop rules, finalist choice | Repeated use makes DEV optimistic | FIT, CAL, GATE sets by drive; log every read of GATE |
| R-09 | P2 | Stage 8 compares today's chain on TEST | Its thresholds were tuned on TEST (study A 4.5 no. 5). The audit looks only at disagreements | Re-tune the baseline on CAL. Add a random sample. Freeze any clock-corrected TEST version before finalists are scored |
| R-10 | P2 | Radar bridge **[own]**, no prior use found | **Prior work:** RadarMOT ([2604.13571](https://arxiv.org/abs/2604.13571)) [paper]: 2 Hz key frames, radar sweeps at their own times, Doppler gate. AMOTA 26.6 to 33.3; at 100 to 150 m 20.1 to 32.8; ID switches 5325 to 3716 | Drop the novelty claim, use it as baseline and as the best outside evidence. Left to claim: both directions, whole recording |
| R-11 | P2 | Bridge works at 100 to 200 m | Coverage holds [sample]: radar times -0.59 to -0.01 s, 54 to 62 distinct, largest gap 22 ms. Moving labelled boxes with Doppler-consistent points at 100 to 150 m: 23 of 24. **Beyond 150 m: 0 of 6.** At 50 to 100 m: 0 of 10 and 10 of 10. Few objects | Say "to about 150 m, beyond unknown". Count on DEV first: moving boxes with at least 3 radar times, by range and view angle |
| R-12 | P2 | Radial Doppler suffices for the path | Only along the line of sight; almost nothing for crossing traffic | Gate and range-rate term only; report by angle |
| R-13 | P2 | Bridge is dropped if linking errors do not differ by speed | Does not test radar | Bridge on against off, same detections |
| R-14 | P2 | Hindsight labels as training targets and as gate of the far expert (stage 5, "anchored truth") | Circular if the chain makes them. A hidden object at 190 m would become a positive **without evidence** and teach invention | Train only where the evidence store shows support, else ignore. Never the only gate |
| R-15 | P2 | BOLD objective | Set loss and denoising are well defined. The self-check loss is not: no noise model, no scale between sensors, no price for extra lives. **Gameable:** larger boxes catch more hits, "not visible" excuses misses, parked guesses in unseen places are free | Likelihood ratio against "no object here", with free space, visibility from geometry (not learned by the life), a price per life. Use for ranking first |
| R-16 | P2 | "Offline chains already reach careful human relabelling" (section 1) | Numbers right, meaning narrower: 5 sequences, vehicles, agreement with one label style, people ranked by point count | Say that in section 1 |
| R-17 | P2 | Chain evidence carries over | DetZero, CTRL: 75 m, 10 Hz. LabelFormer: 10 Hz, false tracks **removed before scoring**, and it can make **short, sparse tracks worse** [paper]. That is our case | Add to section 5. S4 passes short or sparse tracks through |
| R-18 | P2 | "Nobody has published this for 2 Hz" | Too wide: the offline lidar smoother and Offline-Poly work on 2 Hz nuScenes labels (size averaging, window fit, gap filling) [paper] | Narrow the claim; use both as baselines |
| R-19 | P2 | Study A / FP-16: inherited radar transform masks GT boxes | **Mechanism true, effect practically none** [code]. The all-five-radars variant (`release_temporal/model.py:1051`) covers the full circle in the view tables of `radar_fov_transformation.py`; without radar input boxes pass untouched. Real effect: points of other radars are deleted. Rests on a sensor list in an external package | Correct the reason. Still remove it for GT |
| R-20 | P2 | Lidar point counts (C2, evidence store) | About 35 % "no return" points in one of three recordings | Filter before counting; keep them for R-01 |
| R-21 | P2 | T2 "time per point in raw scans" open | A raw scan of a spinning lidar in the test data has **7,296 distinct times**, one turn about 100 ms. Whether our files still exist (T1) is open. An optional raw lidar stream is defined | T1 first; count recordings that already carry the raw stream |
| R-22 | P3 | Novelty of BOLD | Five more searches found no whole-recording life queries with metric boxes, several sensors and a held-out test. Weak evidence | "Not found", never "first". Add Auto4D, BiTrack |
| R-23 | P3 | Ladder | Can really kill S4. "Perfect centre" mixes box fit and time | Add a step "perfect time" |
| R-24 | P3 | Three witnesses give human noise | Labels look smoothed; lidar path and label share points | Radar as one of the three; velocity only |
| R-25 | P3 | Box-error correction needs a rebuild (3.6) | It needs point time; R-01 gives it | Baseline in stage 2 (MIT code) |

## Near box as ruler (new section 3.5)

**Result: sound idea, useful, but as a secondary measure.** It has one strength DESIGN does not mention: parked objects are already correct after ego compensation, so the lidar clock (R-02) does not disturb it.

| ID | Sev. | Point | Evidence | Required change |
|---|---|---|---|---|
| N-01 | P2 | **Error budget incomplete** | The formula and the 0.1 deg = 0.33 m at 190 m are right. Missing: (a) **time of the pose**: label time is 12.5 ms (one recording) and 8.2 ms (another) after the pose sample [sample]; at 30 m/s this is 0.37 or 0.25 m along the road, the whole budget. (b) **Lidar-to-vehicle yaw error**: grows with range like pose yaw. (c) Pose drift grows with time and distance between near and far frame; it is not one number. (d) These are **systematic**, so averaging over frames does not reduce them | Interpolate the pose to the label time. Add calibration yaw. Give the budget as a function of range *and* time gap. Report bias and spread apart |
| N-02 | P2 | **Budget may fail well before 190 m** | Labelled static objects drift in the world frame within about 5 s: manual 0.22 to 0.32 m (3 tracks, 18 to 82 m), automatic 0.02 to 0.89 m (8 tracks) [sample, after time correction]. Cause not separated: pose, or label following the visible side | Measure pose first, on DEV, before any ruler code |
| N-03 | P2 | Pose measured on poles and walls seen near and far | At 190 m neighbouring beams are decimetres apart, so a pole has few points. The check has its own floor, near the 0.33 m limit | Use long walls and many structures; report the floor. Better: register the far scan to the near map and *correct* the pose |
| N-04 | P2 | **No-circle rule incomplete** | Missing cases: (a) the detector was trained on this recording or on another drive at the same place; (b) candidate objects chosen from the chain's own output, which hides objects it never found; (c) a far expert trained on hindsight labels shares the method's bias even with other recordings; (d) "hide nearer frames" must be done by time for the whole recording and once per band, and also removes the frames after passing | Add: unseen by drive and place; candidates from manual tracks only; mark hindsight-trained models; one run per band |
| N-05 | P2 | **"Manual far labels" are probably rarely usable** | In the sample every manual static track has exactly constant size: size is copied along the track. Positions vary by 0.05 to 0.1 m, so they are not plain copies. An annotator with the whole sequence has also **seen the near frames** | Rule 5 needs "annotator had no access to near frames". A spread above zero is not proof. Ask the label team; else use blind labelling of far frames (add to FP-10) |
| N-06 | P2 | **Eligibility on this data** | 30 s and 2.14 Hz: from 190 m to under 30 m needs at least about 160 m of driving. Parked rows are mostly in slow city traffic and hidden at distance; on fast roads parked cars are rare. "Points on two sides" fails for many cars in a row | Count first (the kill test does this). Expect a ruler to about 100 or 150 m, not 200 m. Report by band *and* road type |
| N-07 | P2 | **Remaining biases** | Only parked, near the own path, seen well close by, mostly cars; no trucks in motion, no crossing traffic; requiring that manual label and lidar fit agree removes hard objects. Recall is conditional on "passed closely" | Publish next to the normal score with the group named; count how many are lost by each rule |
| N-08 | P3 | "One exact box" | It is exact only to `sigma_near`; one visible side leaves length or width open | Write "well-measured box"; use only the dimensions actually seen |
| N-09 | P3 | One third of the tolerance | Reasonable: adds about 5 % to the measured spread. But bias of 0.33 m moves the 1 m hit rate | Show the hit rate with the reference shifted by its sigma |

**Prior work for the measuring use.** Three searches: **no paper found** that uses a near or aggregated box as evaluation reference for far range. Close: offline references from own sensors are an established testing topic (review [2102.08460](https://arxiv.org/abs/2102.08460)), with a patent family "Perception validation for autonomous vehicles" (US 12202512, 12728891). **I could not read the patents; they may cover this.** Far3Det treats missing far labels, not a near reference. Training use is confirmed as known: SOAP (parked vehicles, aggregated pseudo-labels), Playbacks (uses future frames). The cited ALTER link ([2306.15226](https://arxiv.org/abs/2306.15226)) is about **off-road traversability cost, no boxes**; keep it only as the general idea of late observation labelling far range. Line 24 of DESIGN still lists near-teaches-far under "[own]": correct it.

## Answers to the twelve questions

1. Radar bridge: times real, gap covered, radial only, not new (R-10 to R-13). 2. Firing time: recoverable, but per scan; ego motion compensated, object motion not, in the sample (R-01, R-02). 3. Sweeps removed and one time per scan: true (`SG/sensor.py:1128-1137, 1235-1241`; all 30 sample scans). 4. Hindsight: R-14, N-01 to N-07. 5. Chain: numbers right, transfer unproven (R-17). 6. BOLD: R-03, R-15; the decoder on one A6000 is plausible, not measured. 7. Table: lists below. 8. Separation: no direct use of TEST in training found; R-07 to R-09; `drive_hash` never compared (`SEL:698, 959`). 9. Licences: C11. 10. Kill tests: ladder and propagation rule can kill; stages 3 and 4 not in this form. 11. Next section. 12. Masking: practically not true (R-19).

## Missing and overbuilt

- **Missing:** the time fix as a lever for *today's* model, maybe the cheapest gain of the plan [hypothesis]. Whether the label tool smooths or interpolates (ask the label team). Pedestrians and articulated trucks (rigid size does not fit). Proof that better labels help the release model, which the brief asks for.
- **Overbuilt:** five table contracts and seven packages before the first number. Stages 0 to 2 need `frames`, `detections` and one package. Three judge sizes and error bars for every value can wait for stage 1.

## Confirmed

- **C1** 2.14 Hz (`SEL:365-366`); 466.7 ms in all three recordings. **C2** Lidar time = camera time + 12.49 ms, fits "image centre".
- **C3** 5 % manual, 896 queries, 256 tokens, width 512, 4 layers (`GT/model.py:218-223, 354`); grid (`configs/geometry.py:124-131`).
- **C4** Test manual only, validation mixed (`GT/data_filters.py:26-33`); validation during training is off (`GT/model.py:465-467`).
- **C5** Radar window 0.6 s; cap 100,000 in file order; one sample cloud has 118,862 points.
- **C6** DetZero: 85.15 (ensemble); 75.09, 75.24, 81.01, 82.92; beyond 50 m 51.32 to 65.70; near 93.35 to 95.52; human 86.45 / 60.49.
- **C7** CTRL: 77.5, 80.3, 82.1; missed 2.05 to 0.48 %; half of the missed under 5 points; 77.1 to 80.1 with track length.
- **C8** LabelFormer: 65.70 to 70.18; region; 10 Hz; does not correct discrete errors.
- **C9** Box errors up to 2.5 m, over 17 % (abstract). Spinning-radar paper: +13.68 MOTA, but against a **zero-velocity start**; say so.
- **C10** Sparse4D v3 0.144 m/s (0.202 without future). MV2DFusion 48.6. Mask4Former 68.4, 2 scans. Smoother 66.4 to 68.3 mAP on the strong detector; velocity error not reported.
- **C11** Licences [page]. Apache-2.0: DINOv2, OWLv2 large, SAM 2, SST, DetZero, HEDNet, LION, HiMo, Qwen3-VL 32B, Depth Anything 3 code and metric-large. MIT: box correction, FullySparseFusion. **Restricted or own terms:** Depth Anything 3 large (CC BY-NC), DINOv3, SAM 3, VGGT. DESIGN relies on the free ones; pretraining data is not cleared by them.

## Could not be verified

- MAD (+2.3): access refused. AUROC .862 to .963: not in the abstract. Fusion4DAL: exists (IJCV 2025), not readable, so "first refiner with camera evidence" stays open.
- Live leaderboards; whether 48.6 (2024) is still the best online value; whether it uses history.
- Human overlap by range, radar gains of study C, SOAP's 50 m limit: not re-read. Licences of models named only in the studies (MapAnything, MoGe, Metric3D, Concerto, Utonia, WildDet3D).
- Memory of today's training, all model sizes and durations.
- Checkpoint, tracker, unseen manual sequences, raw scans at the source, TEST overlap by drive: target machine only.
- Whether R-01, R-02, R-20, N-02 and N-05 hold for the whole data set.

## Recommended order

1. Facts: T1, T3, T7, checkpoint, tracker, unseen manual sequences, how labels were drawn.
2. Clock per scan (R-01), point shift against labels (R-02), pose drift (N-02), count of near-box objects (N-06). About 50 DEV sequences, no detector needed.
3. One inference run at 0.05; scorecard and ladder with "perfect time".
4. S2 and S3 with corrected time; bridge on and off.
5. Judge with real negatives; self-check only with truly hidden sensors. Then decide on the fold.
