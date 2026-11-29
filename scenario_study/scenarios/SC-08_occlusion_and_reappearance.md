# SC-08: Occlusion and reappearance (track continuity, ID persistence)

**Levels:** L2 (lead vehicle hidden for a moment by a cut-in or truck; Euro NCAP CPNC "obstructed child" stepping out between parked cars), L2+/L3 (vehicles in adjacent lanes hidden by trucks during lane change; R157 requires stable tracking of surrounding traffic), L4/L5 (urban: pedestrians behind parked cars and buses, crossing traffic hidden by turning vehicles, long jams). GT: occlusion gaps must be filled with consistent IDs and flagged states · **Capabilities:** CAP-08, CAP-19, CAP-20, CAP-21, CAP-22, CAP-29, CAP-37, CAP-39 · **Setups:** GT, 1v5r

Path aliases as in `docs/ground_truth/09_code_navigation.md` and `../02_operating_conditions.md` (`TIM/`, `IT/`, `ROP/`, `R1/`, `S1/`, `RT/`, `ADEF/`), plus `BBL/` = `xtorch_common/src/xtorch_common/datasets/common/bev_box3d_loader.py`.

Evidence labels: **(code)**, **(derivation)**, **(hypothesis)**, **(assumption)** as in `../02_operating_conditions.md`.

**Frame spacing used here.** Training spacing is a property of the dataset (`../02_operating_conditions.md` §1). The sibling deep dive gives strong static evidence for `target_frame_interval = 14` on a 30 Hz camera, i.e. **Δt = 0.467 s (2.14 Hz)** (`docs/ground_truth/deep_dives/DD-06_temporal_dynamics.md` §1, DD06-C1). The 1v5r deployment rate of ~15 Hz (Δt = 0.067 s) is an owner statement. Runtime confirmation is still pending (`02` §1.4).

---

## 1. Scenario and requirements

**What happens.** An object becomes partly or fully invisible to one or more sensors for some time because something is in front of it. Then it reappears, often displaced, sometimes with changed speed. Typical cases and durations (assumption, typical driving geometry):

| Case | Occluder | Typical full-occlusion duration | Who suffers |
|---|---|---|---|
| Adjacent-lane car hidden by an overtaking truck | truck, 15-18 m long, Δv 3-5 m/s | 3-6 s | L2+/L3 lane change, rear/side radar |
| Lead-lead vehicle behind the lead vehicle | lead car/truck | continuous (only partly visible) | L2 ACC/AEB (anticipation), L3 |
| Pedestrian stepping out between parked cars | parked car/van | 0.5-2 s before reappearance | L2 AEB-VRU, L4 |
| Crossing vehicle hidden by a turning vehicle at a junction | turning car/bus | 0.5-2 s | L4 |
| Object leaves and re-enters the FC1 FOV (1v5r) | FOV border, not an occluder | 0.3-3 s in the radar-only sector | 1v5r only |
| Stop-and-go jam, mutual occlusion of rows | many vehicles | continuous, partial | L3 jam pilot, L4 |

**Requirements** (from `../01_levels_and_capabilities.md` §3.3):
- **CAP-20 coasting:** 0.5-1 s (L2), 1-2 s (L2+), 2-3 s with growing uncertainty and re-association (L3), 2-5 s plus re-identification (L4).
- **CAP-19 ID persistence:** IDSW ≤ 1 per 100 track-minutes (L2+), HOTA ≥ 0.6-0.7 (L3), AMOTA ≥ 0.7 (L4). GT: ~0 IDSW on confirmed tracks over the whole sequence.
- **CAP-21 birth latency on reappearance:** ≤ 300 ms (L2/L3), 100-200 ms near field (L4). An occluded pedestrian stepping out must be confirmed fast, even if no track existed before.
- **CAP-22 no ghost while coasting:** a coasted track must not become a confident FP at a wrong position. Uncertainty must grow during the coast.
- **GT (CAP-37/39):** fill gaps by interpolation with future context, flag interpolated states, keep one ID.

---

## 2. Physics and sensors

| Sensor | During occlusion | Partial occlusion | Notes |
|---|---|---|---|
| Lidar (GT reference, 10 Hz) | Strict line of sight: zero points on a fully occluded object | Point count drops, visible extent is truncated (box centre biased toward the visible part) | Occlusion is geometric and computable from the point cloud (free-space ray casting); the best source of an occlusion mask |
| Camera (GT 5 cams; 1v5r FC1 only) | Invisible | Truncated appearance; depth from monocular cues degrades; 2D box shrinks | Single FC1 in 1v5r: no second viewpoint to see around occluders |
| Radar (1v5r 5 radars) | **Can partly see through:** multipath under the lead vehicle (classic "look-through" to the lead-lead vehicle), diffraction around edges; Doppler separates the hidden mover from the occluder if their speeds differ | Fewer detections, RCS shift | Gives evidence during camera occlusion, but at low angular resolution and with multipath ghosts (SC-04) that look like a hidden object |
| Ego motion | Changes the occlusion geometry; parallax ends short occlusions earlier for near objects | - | - |

Occlusion is not an absence of information. The occluder tells the tracker where the object *cannot* be seen, so "not seen" there is no evidence of absence. A classic tracker handles this with an occlusion-aware detection probability P_D(x) < 1 in the existence update (JIPDA / Bernoulli filters, e.g. Mahler, *Statistical Multisource-Multitarget Information Fusion*, Artech 2007; Musicki and Evans, IEEE TAES 2004). Our models have no explicit P_D. Whatever they learned about occlusion sits in the decoder weights.

---

## 3. How the current models handle it (code-grounded)

Common mechanics (both setups share `SD/`):

| Step | Mechanism | Evidence |
|---|---|---|
| Carry | The memory token keeps its last-layer embedding (unchanged content), its reference = last-layer predicted centre, and its velocity = last-layer predicted velocity | `SD/fusion_head.py:1089-1096,1114-1116`; `SD/memory_manager.py:472-496` |
| Propagate | Ego-motion + CV with the real Δt | `SD/fusion_head.py:1555-1563` |
| Coast | No Kalman state and no uncertainty: during occlusion the next reference is whatever the network predicts from a token without evidence | `07_inference_and_tracking.md` §5 |
| Score / ID | Birth ≥ 0.35; coast band [0.25, 0.35) without misses; miss < 0.25; death on misses > 4 (5th low frame) | `TIM/:76-100`; `TC/:421-423` |
| Eviction | Any token outside the top-k by score is dropped with its ID, whatever its miss count (F-32) | `SD/memory_manager.py:462-478` |
| No re-identification | A dead or evicted ID never returns; a reappearing object gets a new ID from `max_track_id + 1` | `TIM/:85-94`; no ID memory beyond the token |
| No state inputs | `num_misses`, track age and Δt are not network inputs (F-46-like, OC-C1); the decoder cannot tell 1 coasting frame from 4 | `SD/fusion_head.py:1320-1324` |
| Training horizon | 10-frame sequences, memory detached (no BPTT, F-28) | `GT/model.py:337`; `RT/:983-988`; DC-T-14 |
| Occluded boxes in training | No occlusion-based filter on training boxes was found in the Loomy/JBF box path; the only occlusion filter (`_OCCLUSION_UPPER_LIMIT = inf`) is in the JLF path and is a no-op | `BBL/:48,919-921`; `XC/datasets/alliance/loader/bev_box3d.py:340-361` |

### GT (5 cameras + reference lidar, offline)
- **Wall-clock tolerance at 2.14 Hz** (derivation, Δt = 0.467 s):

  | Occlusion duration | Frames | Outcome if score < 0.25 throughout | Outcome if score in [0.25, 0.35) |
  |---|---|---|---|
  | 0.5 s | 1 | ID kept | ID kept |
  | 1.0 s | 2 | ID kept | ID kept |
  | 2.0 s | 4 | ID kept (misses = 4) | ID kept |
  | 2.33 s | 5 | **ID dies** (5th low frame) | ID kept |
  | 4 s (truck overtake) | 8-9 | dead, new ID on reappearance | kept, with coasting position error |

- **Coasting position error** dominates: CV with the last velocity, plus any per-step learned offset (`02` §2.2). Over a 4-frame occlusion of a braking (a = 3 m/s²) car: ½a(4Δt)² ≈ 5.2 m (derivation). This is beyond the 2.0 m tracking gate (`XE/metrics/tracking/tracking.py:108`) and the 2.5 m memory-bias equivalent (`TC/:500`), so the old token loses ownership on reappearance. The result is a duplicate (D-2/OC-FP4) or a fragment (DD-06 §5).
- **Training/eval mismatch.** The longest occlusion seen in training is < 10 frames (4.2 s), and the model never sees an occluded track older than that (`07` §5). Evaluation runs whole recordings.
- **Strengths offline.** Lidar gives exact occlusion geometry, and future frames exist. Neither is used today: GT runs causally, one memory frame (F-20), forward only.
- Relevant findings: F-32, F-20, F-28, F-29, F-46, F-77, DD06-C2 (birth velocity gap).

### 1v5r (1 camera + 5 radars, online)
- Memory 192 (`R1/:359`, `S1/:387`); decode 256, so ranks 193-256 are output once and never propagated (F-61). A partly occluded object with a mid score is exactly the kind of token that lands in ranks 193-256 and loses its memory.
- **Rate.** At 15 Hz, death on the 5th low frame comes after **0.33 s** (`02` §2.6). A pedestrian behind a parked car for 1 s, or a car behind a truck for 4 s, loses its ID unless its score stays in the coast band. Trained at 2.14 Hz, the same rule tolerates 2.33 s. The learned coasting behaviour (how fast the score decays without evidence, how far the position drifts) was learned per 0.467 s step and runs ~7x faster per second (`02` §2.2-2.4).
- **Radar look-through** keeps some evidence during camera occlusion. At 15 Hz that evidence is 83-89% identical frame to frame (`02` §1.3), so a multipath return "behind" the lead vehicle can keep a coasting token confident even when the hidden object has gone. This is OC-FP1 applied to occlusion: a confident ghost exactly where a hidden vehicle is plausible.
- **FOV exit/re-entry.** Outside ±55.8° (`S1/:397-403`) only radar remains. On radar dropout in training, out-of-camera-FOV GT is **deleted** for 11 steps while memory carries the track (F-64, F-65). The model is taught that radar-only tracks can be negatives, which works against coasting through the radar-only sector.
- Relevant findings: F-61, F-64, F-65, F-32, F-56 (polluted radar queries), OC-C1/C4/C7.

---

## 4. Expected behaviour today (hypotheses)

| Symptom | Mechanism | GT | 1v5r @15 Hz | Severity | Confidence |
|---|---|---|---|---|---|
| ID fragmentation after occlusions > 2.33 s (GT) / > 0.33 s (1v5r) | frame-counted death (`TIM/:96`), no re-ID | moderate | **high** | L2+ to L4: IDSW KPIs missed | high |
| ID switch to a neighbour after reappearance | coasting drift beyond the gate; token-bound identity, no ID term in matching (`SD/fusion_head_loss.py:449-483`) | moderate (jams, lane change) | moderate | L3 lane assignment | medium |
| Duplicate on reappearance (old coasting token + new learned-query birth) | ownership lost beyond ~2.5 m; birth has no spatial de-dup (D-2) | moderate | moderate-high | L3/L4 | medium |
| Ghost during/after occlusion (confident box where nothing is) | unchanged content + per-step drift; radar multipath (1v5r); coast band unbounded | low-moderate | **high** | L2 phantom braking (lead-lead ghost) | medium |
| Late birth of an occluded pedestrian stepping out | no prior track; learned query must reach 0.35; possible over-wide suppression near the occluding parked car's track (OC-FN1) | low (lidar sees the first leg) | moderate | L2 AEB-VRU, L4: critical | medium |
| Eviction of the coasting track in busy scenes | low score while hidden → falls out of top-k (F-32, F-61) | moderate | high (192 slots) | all | high |
| Hallucinated coasting (good or bad) | training keeps occluded boxes as positives (no occlusion filter, `BBL/:48`), so the model is pushed to "see" invisible objects; this works for short gaps but may produce FPs where labels contain interpolated boxes | ? | ? | GT label quality, 1v5r FPs | low (label content not inspected) |

Severity per level: L2 is most affected by ghosts (phantom braking) and late VRU births. L3 by fragmentation and duplicates in adjacent lanes. L4 by all of them, including long occlusions and re-identification.

---

## 5. Observing it in the workbench

- **Tracking** tab: tracks × frames timeline with births, deaths, evictions (explicit death `misses > 4` vs eviction `misses ≤ 4`, F-32). Select a GT track with a visibility gap and see whether the predicted ID survives.
- **FP / FN Investigation:** "temporal carry-over" badge (memory slot, active track, no GT for ≥ n frames) for ghosts during coasting. "Duplicate" badge on reappearance.
- **Learned vs Tracked:** which slot type re-detected the object after the gap (memory token or a new learned query).
- **Tensors:** `track_indices`, `num_misses` per slot (MemoryState). Memory reference before/after motion compensation (TRACE `tracking`, `SD/fusion_head.py:1306-1319`) gives the coasting path.
- **Missing:**
  - a per-GT-box visibility/occlusion attribute (from lidar ray casting or label attributes) to select occlusion events automatically;
  - a per-track "time since last confirmation" in seconds;
  - capture at 15 Hz (needs full-rate data, `02` R1);
  - an occlusion-event view: GT gap interval, predicted coast path, reacquisition frame.
  The planned sensor explorer could provide lidar point count per GT box over time, which is the simplest occlusion proxy.

---

## 6. Improvements

| Improvement | GT (offline) | 1v5r (online) | Effort | Expected effect | Links |
|---|---|---|---|---|---|
| **Track management in seconds** (time since confirm += Δt; death after T_d per class, e.g. 1.5 s vehicles / 0.7 s VRU; time-bounded coast band) | yes | **yes (P0)** | S | Rate-free coasting; CAP-20 targets reachable at 15 Hz | `02` R9, OC-C4 |
| **Reserved memory for active and coasting tracks** (`prioritise_tracks`, with the F-66 decode/memory consistency fixed) and decode K = memory M (F-61) | yes | yes | S-M | No implicit death of hidden tracks | F-32, F-61, F-66 |
| **State-conditioned memory**: embed track age, time since confirm (s), Δt; MLN on content | yes | yes (small ops, quantise) | M | The network can learn occlusion-aware decay and uncertainty | `02` R3, DC-Q-07 |
| **Coasting with stored velocity** when the token's score is low (do not let a token without evidence re-predict its own velocity) | yes | yes | S | Less drift and runaway ghosts | DC-Q-06 option 3, `02` §2.2 |
| **ID memory / re-identification**: keep dead/evicted IDs with last state for T_r seconds; on a birth within a gated distance of a predicted dead track, reuse the ID (appearance embedding from the token as a tie-breaker) | yes | yes (cheap, host side) | M | Fewer fragments after long occlusions | MeMOTR (ICCV 2023), ByteTrack (ECCV 2022) low-score association |
| **Occlusion-aware supervision**: occlusion attribute per GT box (lidar ray casting); for fully occluded boxes, supervise position but down-weight classification, or mark "coast" targets | yes | yes | M | Teaches coasting without hallucination | DC-T-01 |
| **Longer sequences + BPTT** (20-60 frames; k = 2-4) and sequences mined around occlusion events | yes | yes | M | Occlusions up to 5 s inside the training horizon | DC-T-14, F-28, `02` R5 |
| **Multi-rate training** (stride sampling at 15 Hz data) | for 10 Hz labelling | **yes** | M | Learned decay/drift per second, not per step | `02` R1-R2 |
| **Bidirectional / offline smoothing**: forward + backward pass, track fusion, gap interpolation with future evidence, flagged states | **yes (P1)** | no | M | GT IDs consistent over occlusions; gaps filled (CAP-37/39) | DC-Q-04, `02` §6.4 |
| **Radar look-through used deliberately**: Doppler-gated radar evidence for occluded lead-lead vehicle; separate radar-only existence | - | yes | M | Coasting supported by real evidence; fewer ghosts if Doppler-consistent | `docs/sensors/radar.md`; SC-04 |
| **Fix F-64**: on radar dropout, turn out-of-FOV GT into ignore regions instead of deleting it | - | yes | S | No hard negatives on radar-only coasting tracks | F-64 |

---

## 7. Experiments

**Data selection.**
- From GT (or manual labels): tracks with a visibility gap. Proxy: lidar points in box drop below 5 for ≥ 1 frame and come back; or the label occlusion attribute.
- Bucket by gap duration: < 0.5 s, 0.5-1, 1-2.5, 2.5-5, > 5 s.
- Bucket by occluder class (car, truck, bus, parked vehicle) and target class (car, VRU).
- 1v5r extra: FOV exit/re-entry events (azimuth crosses ±55.8°).

**Metrics** (per bucket, at 2.14 Hz and at 15 Hz on full-rate data, `02` §5):
- ID kept after the gap (%), IDSW and fragmentation per event, HOTA/AssA;
- reacquisition latency (ms from first re-visibility to a matched box with an active ID);
- coast error (predicted vs GT centre during the gap, by elapsed time);
- ghost rate (confident box ≥ working point with no GT within 2 m during or after the gap);
- duplicate rate at reappearance.

**Ablations.**
- Tracker in frames vs seconds (post-processing only, no retraining).
- `prioritise_tracks` on/off (with the F-66 fix).
- Stored-velocity coasting.
- Ring-buffer 2 Hz streams at 15 Hz (`02` S1) to separate rate from architecture.
- Retrained with longer sequences / state embedding.

**Acceptance (proposal).**
- 1v5r at 15 Hz: ID kept for ≥ 95% of gaps < 1 s and ≥ 80% of gaps 1-2.5 s (L2+/L3);
- reacquisition ≤ 300 ms;
- ghost rate during gaps ≤ 2x the background FP rate;
- GT: ID kept for ≥ 99% of gaps < 5 s after offline smoothing.

---

## Candidate findings

| ID | Cat | Finding | Evidence | Status |
|---|---|---|---|---|
| F-102 (SC08-C1) | ARCH | No ID resurrection: a dead (`misses > 4`) or evicted token's ID is never recovered; a reappearing object always gets a new ID. With frame-counted death this means any occlusion > 2.33 s (GT, 2.14 Hz) or > 0.33 s (1v5r, 15 Hz) with low score fragments the track | `TIM/:85-100`; `SD/memory_manager.py:462-478` | Confirmed (mechanism) |
| F-165 (SC08-C2) | ARCH | During coasting the next reference and velocity are re-predicted by the token itself without evidence (no stored-state fallback). Per-step learned offsets integrate at the run rate (~7x faster per second at 15 Hz than at 2.14 Hz) | `SD/fusion_head.py:1096,1115-1116`; `SD/memory_manager.py:476,489-492` | Hypothesis (effect) |
| F-166 (SC08-C3) | DATA | No occlusion-based filtering or weighting of training boxes in the Loomy/JBF path. Fully occluded (possibly interpolated) labelled boxes are positives, and the JLF-path filter `_OCCLUSION_UPPER_LIMIT = inf` is a no-op. The model is trained to output invisible objects, with no signal for how long | `BBL/:48,919-921`; `XC/datasets/alliance/loader/bev_box3d.py:340-361` | Confirmed (code); label content not inspected |
| F-100 (SC08-C4) | ARCH | Track state (age, misses, time since confirmation) is not a network input, so occlusion-aware score decay can only be learned from content and is tied to the training step | `SD/fusion_head.py:1320-1324` (see OC-C1, F-46) | Confirmed (code) |
