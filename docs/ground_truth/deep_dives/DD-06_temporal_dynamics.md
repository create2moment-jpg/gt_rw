# DD-06 Temporal dynamics of the GT model

Scope: how the GT model (`sparse_detection_temporal_ground_truth_loomy`) behaves **over a sequence**, frame by frame: what the memory holds at frame 0, how it fills, what steady state looks like, when tracks are born, kept, missed, killed and evicted, how large the propagation error becomes, how sequences are reset, how training (one frame per step) differs from evaluation (whole recordings), and how the state round-trips through ONNX. The mechanics of each component are in `../04_query_lifecycle.md` and `../07_inference_and_tracking.md`. This document adds the time axis, the numbers and worked scenarios.

Status: analysis only. Nothing in the reference was executed. "(inference)" = derived from code, not observed; "(derivation)" = arithmetic from verified values. Line references were read for this document.

Path aliases (as in `../09_code_navigation.md`, plus three local ones):

| Alias | Path (relative to the reference root) |
|---|---|
| `MM/` | `xtorch_usecases/src/xtorch_usecases/multimodal/` |
| `SD/` | `MM/tasks/sparse_detection/` |
| `GT/` | `MM/configs/model/sparse_detection_temporal_ground_truth/` |
| `TC/` | `MM/configs/model/sparse_detection_temporal/task_config.py` |
| `XT/` | `xtorch/src/xtorch/` |
| `XE/` | `xtorch_extensions/src/xtorch_extensions/` |
| `XC/` | `xtorch_common/src/xtorch_common/` |
| `TIM` | `XT/nn/heads/object_detection/track_id_manager.py` |
| `TTM` | `XT/training/temporal_training_module.py` |
| `TD/` | `xtorch_usecases/tests/xtorch_usecases_tests/test_data/multimodal/dyo_ground_truth_loomy/` |

---

## 1. The clock: frame spacing Δt

Everything temporal in this model scales with `Δt` (propagation error, death time, coasting time, training horizon). The design study assumed 10-20 Hz ("Δt at 10-20 Hz is small (0.05-0.1 s)", `../../design_study/queries_temporal/README.md` DC-Q-06). **The evidence in the reference says the GT dataset runs at about 2.14 Hz, i.e. Δt ≈ 0.467 s.**

| Evidence | What it shows |
|---|---|
| `TD/train/dataset/dyo_ground_truth_train_v1/recording_AdaRecordingV4_3fb267d3.../_delta_log/00000000000000000000.json` line 4 (Delta-table stats of the recording table) | The local GT test recording has `target_stream = image_fc1_a`, `target_frame_interval = 14`, `interval_mode = interval`, and `start_timestamp`/`end_timestamp` 30 s apart (`1759839154e9` to `1759839184e9` ns) |
| `MM/tasks/hydra_mdp_planner/loomy_helpers/fps_inference.py:32,155-159` | "every `target_frame_interval`-th frame is selected" from a 30 Hz ADA camera: interval 14 gives "FPS ≈ 2.14" |
| `MM/scripts/dataset_selection/dyo_offline_team_selection_table_generator.py:353-369,1247-1252` | The DYO offline dataset selection uses interval 14 for auto labels and for manual sequence labels ("this mean ~2.0hz"); interval 14 maps to 2.14 Hz |
| `GT/definitions.py:114-128` | The GT dataset is `dyo_ground_truth`, "migrated dataset from ada ... generated using v3 autolabels" |
| `XC/datasets/alliance/relative_odometry_processor.py:127-136` | `Δt = t_curr - t_prev` from the ego-pose timestamps, in seconds; this is what `TemporalPrediction` uses (`SD/fusion_head.py:1558`) |

**Working values used below:** `Δt = 14/30 s = 0.467 s`, 2.14 frames/s (derivation). The full training/validation dataset (versions 13/14, `GT/definitions.py:119-125`) was not inspected; the local test data and the selection tooling agree, so this is strong but not runtime-confirmed evidence (candidate **DD06-C1**). **Confirm on the model machine:** histogram of `relative_ego_pose_timestamps_s` over a few hundred training batches (a workbench capture stores frame timestamps too).

Consequences (derivation from Δt = 0.467 s):

| Quantity | Frames | Seconds |
|---|---|---|
| Training sequence (`GT/model.py:337,349-351`) | 10 | 9 intervals = 4.2 s |
| Eval sequence = one 30 s split (local test data) | ≈ 64 | 30 s |
| Track death after `num_misses > 4` | 5 low frames | 2.33 s |
| Longest occlusion that keeps the ID (4 low frames) | 4 | 1.87 s |
| Ego displacement per frame at 30 m/s | 1 | 14.0 m |
| Ego yaw per frame at 0.3 rad/s (urban turn) | 1 | 8.0° |
| Modality-dropout window (`TC/:444`, 11 steps) | 11 steps | spans > 1 training sequence |

The 14 m ego displacement per frame is larger than the ±10 m residual reach of a query (`SD/fusion_head.py:1468`). Ego-motion compensation is therefore essential, not a refinement: a memory query that was not compensated would never reach its object (derivation).

---

## 2. Frame 0: the initial state

### 2.1 What triggers frame 0
Per batch slot, the Loomy iterator marks `start_of_sequence` on the first frame of every sequence (`XE/datasets/loomy/iterator.py:177-180`); `NewSequenceCheck` turns the `first_frame_in_sequence` flag into `is_new_sequence` (`XC/datasets/alliance/new_sequence_check.py:71-85,154-157`). Then, **for that slot only**:

| Component | Reset | Evidence |
|---|---|---|
| Memory state | masked in-place copy of the initial state: `current[mask] = initial[mask]` for all 6 fields | `SD/memory_manager.py:167-195`; training `TTM:259-265` (via `MM/modules/training.py:466-490`); inference `XT/inference/backend.py:102-110` |
| Relative odometry | previous pose and timestamp := current, so `relative_ego_poses = I` and `Δt = 0` | `XC/datasets/alliance/relative_odometry_processor.py:59-87,127-136` |
| Sequence index (training) | set to 0 | `TTM:263-264` |

### 2.2 What `MemoryState` holds at frame 0

| Field | Value | Evidence |
|---|---|---|
| `token_embedding [B,256,512]` | 0 | `SD/memory_manager.py:404-413` |
| `reference_points [B,256,3]` | (0,0,0) m = ego origin | same |
| `velocities [B,256,2]` | 0 | same |
| `track_indices [B,256]` | -1 | same |
| `num_misses [B,256]` | 0 | same |
| `max_track_id [B]` | -1 | same |

Propagation leaves the tokens at the origin: zero points are not transformed (`SD/fusion_head.py:1581-1587`) and `v = 0`, `Δt = 0`. Normalised position `(0.333, 0.5, 0.5)`, positional embedding `MLP(0.333, 0.5, 0.5)` with no type embedding (`SD/fusion_head.py:1322-1323`, F-46), content 0. **All 256 memory tokens are identical** (`../04_query_lifecycle.md` §4.4).

### 2.3 What happens inside frame 0

1. **Self-attention dilution (derivation).** For any query, the 256 identical memory keys have identical logits `ℓ`. Their combined softmax weight equals that of one key with logit `ℓ + ln 256 = ℓ + 5.55`. Unless the network has learned to give the origin token a very low logit, frame-0 self-attention of the 896 learned queries is dominated by one repeated "empty" value (candidate **DD06-C8**, quantifies the "attention dilution" con of DC-Q-12).
2. **Identical predictions.** The 256 memory tokens produce one box, 256 times (identical inputs into permutation-equivariant layers; inference).
3. **Births.** `TrackIdManager` sees 1152 inactive slots (`SD/fusion_head.py:1205-1213`). Every slot with `s ≥ 0.35` is born, with consecutive IDs **in slot order**: learned slots `[0, 896)` first, memory slots `[896, 1152)` last (`TIM:85-94`). If the shared origin-token score is `≥ 0.35`, **256 identical tracks are born at once** at the end of the ID range (FP-4/D-4 in `../07_inference_and_tracking.md`, seen as a birth burst).
4. **Loss (training).** `is_first_frame = (max_track_id == -1)` of the *incoming* state, captured before the forward (`SD/memory_manager.py:158-165`; `SD/head.py:605`), so the memory cost bias is off in frame 0 (`SD/fusion_head_loss.py:366-388`; F-29).
5. **Selection.** `topk(256)` over the 1152 last-layer scores (`SD/memory_manager.py:462-463`). The 256 identical origin tokens have one score, so they enter memory together or not at all, apart from ties at the boundary (inference).

### 2.4 The first-frame rule is not "frame 0"
`is_first_frame` stays true until the first birth in that slot's sequence. Cases where it lasts longer than one frame (derivation):
- early in training, when all scores are near the 0.01 prior (`../04_query_lifecycle.md` §9), no token reaches 0.35, so **the memory bias is off for every frame of every sequence** until the classifier has learned to fire;
- empty scenes (no object above 0.35 for several frames).

Conversely, a birth on a token that is **not** kept in the top-256 still advances `max_track_id` (`TIM:94`), switches the bias on, and leaves a gap in the visible ID sequence (candidate **DD06-C9**, minor).

---

## 3. How memory fills (frames 1-3) and steady state

```mermaid
sequenceDiagram
  autonumber
  participant D as Data (one batch slot)
  participant M as MemoryState
  participant H as FusionHead (896 Q + 256 TR)
  participant T as TrackIdManager + top-256
  D->>M: frame 0, is_new_sequence: reset (zeros, ids -1, max_id -1), pose I, dt 0
  M->>H: 256 identical origin tokens (content 0)
  H->>T: 1152 scores; learned slots carry the evidence
  T->>M: top-256 of frame 0 (objects + next-best background, maybe the origin stack)
  D->>M: frame 1, dt ~0.47 s, real ego pose
  M->>H: 256 tokens with frame-0 content, propagated centres
  Note over H: bias on in loss if any birth happened in frame 0
  T->>M: tracks now on memory slots; learned copies must lose matching
  D->>M: frames 2..n: steady state
  Note over M: active tracks + inactive tentative tokens + background fill = 256
```

| Frame | Memory content (inference) | Typical events |
|---|---|---|
| 0 | 256 identical zero tokens at the ego origin | births only from learned slots (and possibly the origin stack) |
| 1 | top-256 of frame 0: tokens on objects (born or tentative), then the best background tokens | first keeps; learned copies of tracked objects should drop; propagation uses a velocity predicted from a single frame (§5.3) |
| 2 | mostly frame-1 memory tokens re-selected; slots reorder by score (slot index is not stable, `../04_query_lifecycle.md` §4.5) | first velocity estimates informed by two frames |
| ≥ 3 | steady state | births at scene entry, misses during occlusion, deaths, evictions |

**Steady-state composition (inference).** Memory always holds exactly 256 tokens, ranked by score. With `N_obj` objects in range:
- `N_obj ≤ ~100` (most scenes, DC-Q-05): roughly `N_obj` active tracks, plus inactive tokens (tentative objects in `[0.25, 0.35)` or dead tracks still ranking), plus background fill. The 256th score `s_(256)` is at background level, so **the miss rule governs track death**.
- `N_obj` approaching 256, or many duplicates: `s_(256)` rises; **eviction replaces the miss rule** (§4.4).

**Inactive memory tokens act as tentative tracks (inference).** An inactive token that ranks in the top-256 keeps its content and is propagated like a track. It can be born later from the memory block when its score crosses 0.35 (`TIM:85` does not distinguish learned from memory slots). This is the only "track initiation over several frames" mechanism in the model; it requires the token to stay in the top-256 while below 0.35.

**Workbench:** Learned vs Tracked tab (fraction of memory slots that are background, score < 0.1); Tracking tab (birth slot = learned or memory).

---

## 4. Track lifecycle timelines

Rules from `TIM:76-101`, thresholds `TC/:421-423`, outputs carry the post-update ID (`SD/fusion_head.py:1154`; decoder gather `SD/fusion_head.py:465-486`).

### 4.1 Per-frame rule (order matters)
1. `misses := 0` if `s ≥ 0.35`.
2. `misses += 1` if active and `s < 0.25`.
3. birth (new ID) if inactive and `s ≥ 0.35`.
4. `id := -1` if `misses > 4`.
5. top-256 selection; tokens outside are discarded with ID and counter (`SD/memory_manager.py:462-478`).

### 4.2 Event timings at Δt = 0.467 s

| Event | Condition | Frames after cause | Seconds | ID visible in output? |
|---|---|---|---|---|
| Birth | first frame with `s ≥ 0.35` | 0 | 0 | yes, in the birth frame |
| Keep | `s ≥ 0.35` | - | - | yes |
| Coast | `0.25 ≤ s < 0.35` | unlimited | unlimited | yes, but below the tracking-metric threshold 0.3 only when `s < 0.3` (`TC/:106`) |
| Miss k | k-th consecutive `s < 0.25` | k-1 | (k-1)·0.467 | yes (k ≤ 4) |
| Death | 5th consecutive low frame | 4 frames after the first low frame | 1.87 s after the first low frame, 2.33 s of low evidence | **no**: the 5th low frame already outputs `-1` |
| Eviction | `s < s_(256)` | immediate | 0 | yes in that frame (decoded set = memory set, so an evicted token is also not decoded, `../07_inference_and_tracking.md` §3) |
| Reset | new sequence | immediate | - | IDs restart at 0 |

Note on the band: a run of coasting frames **does not reset** the counter. A pattern low, low, band, band, low, low, low dies on the 5th *low* frame although 7 frames passed (derivation from `TIM:82-83`).

### 4.3 Timeline: lifecycle of one track

```mermaid
gantt
  title One track (frame index; 1 frame = 0.467 s)
  dateFormat X
  axisFormat %s
  section Score regime
  s >= 0.35 (keep)              :a1, 0, 6
  0.25 <= s < 0.35 (coast)      :a2, 6, 9
  s >= 0.35                     :a3, 9, 12
  s < 0.25 (misses 1..5)        :crit, a4, 12, 17
  section Track state
  active, misses 0              :b1, 0, 6
  active, misses unchanged      :b2, 6, 9
  active                        :b3, 9, 12
  active, misses 1-4            :b4, 12, 16
  dead (id -1) at frame 16      :crit, b5, 16, 17
```

### 4.4 Eviction versus the miss rule
A track survives selection iff its score ranks in the top 256 of 1152 (`prioritise_tracks = False`, `TC/:415`; F-32). Three regimes (derivation):

| Regime | `s_(256)` | Death mechanism | Typical scene |
|---|---|---|---|
| Sparse | well below 0.25 | miss rule only; occlusions ≤ 4 frames survive | most frames |
| Medium | between 0.25 and 0.35 | coasting tracks evicted immediately; missing tracks evicted on their first low frame | dense traffic, many duplicates |
| Saturated | above 0.35 | even keeping tracks are evicted; > 256 tokens score ≥ 0.35 | jams, parking lots, crowds |

The Tracking tab separates these: "evicted with misses ≤ tolerance" counts regime 2 and 3 terminations (`../../../features/tracking_analysis.md`).

---

## 5. Propagation error: ego motion and constant velocity

### 5.1 The model
`p_pred = R p + t + R[:, 0:2] v Δt` (`SD/fusion_head.py:1554-1565`), with `p` the previous last-layer predicted centre and `v` the previous last-layer predicted velocity (`SD/memory_manager.py:472-478`). There is no covariance, no acceleration and no yaw-rate term (CF-5, I-04). The propagated point becomes the **fixed** sampling anchor for all four layers (no refinement, F-13), and the predicted centre may move at most ±10 m from it (`SD/fusion_head.py:1468`).

Two error regimes (inference):
- **Re-observed every frame.** The anchor error at t is the one-step prediction error; the network can correct it inside the frame if it samples the object at the anchor.
- **Coasting (occlusion or low evidence).** The token's prediction comes from a token without evidence. In the worst case the velocity stays frozen and the error accumulates over `T = nΔt`.

Assumption checked by experiment, not code: `v` is an over-ground velocity in ego axes, so ego translation is compensated by `t` and object motion by `vΔt` (`../04_query_lifecycle.md` §4.2, inference). If labels carried ego-relative velocity, ego motion would be counted twice (14 m per frame at 30 m/s). **Check:** for parked cars, the propagated anchor should land within decimetres of the next-frame matched GT.

### 5.2 One-step error (object observed every frame)

CV error over one interval (derivation): longitudinal `½ a Δt²`, turning `≈ ½ v ω Δt²` (small-angle CTRV), velocity error `δv Δt`.

| Cause | Value | Error at Δt = 0.467 s | Error at Δt = 0.1 s (10 Hz) |
|---|---|---|---|
| Acceleration / braking | 1 m/s² | 0.11 m | 0.005 m |
| | 2 m/s² (normal braking) | 0.22 m | 0.01 m |
| | 4 m/s² (hard braking) | 0.44 m | 0.02 m |
| | 8 m/s² (emergency) | 0.87 m | 0.04 m |
| Turning | v = 30 m/s, ω = 0.05 rad/s (highway curve) | 0.16 m | 0.008 m |
| | v = 10 m/s, ω = 0.3 rad/s (urban turn, R = 33 m) | 0.33 m | 0.015 m |
| | v = 15 m/s, ω = 0.5 rad/s (roundabout) | 0.82 m | 0.04 m |
| Velocity error | δv = 1 m/s | 0.47 m | 0.1 m |
| | δv = 5 m/s | 2.33 m | 0.5 m |
| | δv = 30 m/s (newborn highway car predicted static) | **14.0 m** | 3.0 m |

The `Δt²` terms are 21.8 times larger than at 10 Hz (derivation). Kinematic one-step errors stay below 1 m; the dominant term is the **velocity error**, which is largest for newborn tracks (§5.3).

### 5.3 The birth-velocity gap (candidate DD06-C2)
At birth the model has one frame of evidence: one lidar sweep without `delta_t` (NaN, F-58, see DC-E-09), one image per camera, no radar in GT. Velocity at birth is therefore predicted from appearance and context only (inference). The first propagation (birth frame → next frame) uses that velocity. With 0.467 s spacing, a velocity error of 5 m/s is a 2.3 m anchor error; a moving object predicted as static is off by `v·Δt` (14 m at 30 m/s). Beyond about 10 m the memory query cannot reach its object at all (`SD/fusion_head.py:1468`), and beyond 2.5 m (the memory bias, `TC/:500`) the learned query re-detecting the object wins training matching (derivation). Expected symptoms: duplicate or fragmented tracks in the first 1-2 frames after birth of fast objects, especially oncoming and crossing traffic. **Check:** velocity error vs track age (age 0, 1, 2, ≥ 3) and distance from the propagated anchor to the matched GT at age 1, by speed bin.

### 5.4 Coasting error (no evidence, velocity frozen)

`T = nΔt`; longitudinal `½ a T²`; turning: exact CTRV-vs-CV offset with `R = v/ω` (derivation).

| Coast length n (frames) | T (s) | a = 2 m/s² | a = 4 m/s² | v = 10 m/s, ω = 0.3 rad/s | ID after n low frames |
|---|---|---|---|---|---|
| 1 | 0.47 | 0.22 m | 0.44 m | 0.33 m | kept |
| 3 | 1.40 | 1.96 m | 3.92 m | 2.93 m | kept |
| 4 | 1.87 | 3.48 m | 6.97 m | ≈ 5.2 m | kept (last frame before death) |
| 5 | 2.33 | 5.44 m | 10.9 m | 8.06 m | dead on the 5th frame |
| 6 | 2.80 | 7.84 m | 15.7 m | 11.5 m | dead |

Reference distances (derivation): 2.0 m tracking-metric gate (`XE/metrics/tracking/tracking.py:108`, `../07_inference_and_tracking.md` §7), 2.5 m memory-bias equivalent, 3.5 m lane width, 10 m residual reach. **A 3-frame occlusion of a braking or turning vehicle already exceeds the tracking gate**; a 4-frame occlusion can exceed half a lane, so a recovered track may be matched to the neighbour (§6.2). At 10 Hz the same errors would need 4.7 times more frames (same T).

### 5.5 Ego-motion errors
Ego compensation is exact up to odometry error (derivation):
- yaw error `δψ` at range `r`: `r·δψ`; 0.1° at 150 m = 0.26 m, 0.5° at 150 m = 1.3 m;
- translation scale error 1% at 30 m/s: 0.14 m per frame.

Two side effects:
- **z leak (F-47):** velocity is rotated by the 3x2 block, so `z` moves by `(R₂₀vₓ + R₂₁v_y)Δt`. With 1° ego pitch change and v = 20 m/s: 0.16 m per frame at 0.467 s (derivation; 0.035 m at 10 Hz).
- **Stale content (DC-Q-07):** the memory embedding is not rotated. At 0.3 rad/s ego yaw the token's yaw-related content is stale by 8° per frame (derivation; 1.7° at 10 Hz). This is a candidate yaw-error source for tracked objects during ego turns (DD08 catalogue).

### 5.6 Out-of-range tracks
Memory positions are normalised without clamp (`SD/fusion_head.py:1322`). An object leaving the range at 15 m/s relative speed is 7 m outside after one frame; the token gets an out-of-distribution positional input until it is evicted or dies (inference; F-14, DC-Q-02). Metrics drop it by BEV filtering (`SD/fusion_head.py:505-510`).

---

## 6. Worked scenarios

All scenarios: one batch slot, Δt = 0.467 s, sparse scene unless stated, inference from the rules above (no runtime data).

### 6.1 Scenario A: object enters, is occluded for 3 frames, then 6 frames, then leaves

Car C enters the lidar/camera coverage at frame 3, is hidden behind a truck at frames 10-12 (3 frames) and 21-26 (6 frames), and leaves the range at frame 31.

```mermaid
gantt
  title Scenario A (frame index; 1 frame = 0.467 s)
  dateFormat X
  axisFormat %s
  section GT car C
  visible                         :g1, 3, 10
  occluded 3 frames               :crit, g2, 10, 13
  visible                         :g3, 13, 21
  occluded 6 frames               :crit, g4, 21, 27
  visible                         :g5, 27, 31
  section Token / ID (expected)
  tentative (memory, s < 0.35)    :t0, 3, 4
  ID 7 keep                       :t1, 4, 10
  ID 7 misses 1-3                 :t2, 10, 13
  ID 7 keep (same ID)             :t3, 13, 21
  ID 7 misses 1-4                 :t4, 21, 25
  ID 7 dead (5th low frame)       :crit, t5, 25, 27
  new ID 15 (learned re-birth)    :t6, 27, 31
  ghost coast or decay            :t7, 31, 36
```

| Frame | Event | Mechanism / risk |
|---|---|---|
| 3 | Partial view at entry: best learned token scores 0.3 → no ID; it ranks in the top-256 and enters memory as a tentative token | `TIM:85`; §3 |
| 4 | Memory token (content from frame 3) rises to 0.45 → born, ID 7, from a memory slot | birth on memory slot |
| 5 | First propagation with a velocity learned from 1-2 frames | §5.3 birth-velocity gap |
| 10-12 | Occluded: `s < 0.25`, misses 1, 2, 3; anchor coasts. Braking at 2 m/s² gives 1.96 m anchor error by frame 13 | §5.4 |
| 13 | Reappears: if the memory token samples the car within reach, `s ≥ 0.35`, misses 0, **ID 7 kept**. Risk 1: a learned query also fires, giving a duplicate newborn (D-2). Risk 2 (dense scene): eviction during 10-12 | `TIM:82`; F-32 |
| 21-24 | Occluded: misses 1-4 | |
| 25 | 5th low frame: ID 7 → -1 (output already shows -1) | `TIM:96-100` |
| 27 | Car visible again. The dead token, if still in memory, would get a **new** ID; more likely a learned query re-detects it: **ID 15**. GT track now has two IDs: one fragmentation | no resurrection (DC-Q-09) |
| 31 | Car leaves range: GT disappears; token is unclamped and outside `[0,1]` (§5.6). If its score stays in `[0.25, 0.35)` it coasts indefinitely; if it stays `≥ 0.3` inside the BEV filter it is an FP (FP-2) | `SD/fusion_head.py:1322` |

Expected counts: 2 track IDs for one GT track, 1 fragmentation; MOT "ID switch" depends on the metric definition. Time to death in the 6-frame occlusion: 1.87 s after the first low frame.

### 6.2 Scenario B: two nearby objects (duplicate and swap risk)

Cars A and B drive in adjacent lanes, 3.5 m apart laterally, both tracked (IDs 3 and 4). At frame 10 B brakes at 4 m/s².

```mermaid
sequenceDiagram
  autonumber
  participant A as Track ID 3 (car A)
  participant B as Track ID 4 (car B)
  participant L as Learned queries
  participant TIM as TrackIdManager
  Note over A,B: frames 0-9 steady, 3.5 m apart
  B->>B: frame 10 brakes 4 m/s^2; one-step anchor error 0.44 m
  L->>TIM: learned query near B scores 0.36 (self-attention did not suppress it)
  TIM->>TIM: born ID 9 (no spatial gate) -> duplicate of B (D-2)
  Note over B,L: both ID 4 and ID 9 enter top-256 and persist as two tracks
  A->>A: frames 12-14 A occluded by B; anchor coasts
  A->>B: coasting error > 1.75 m toward B
  Note over A,B: training matching would assign token 3 to the nearer GT (B): ID swap without birth/death
```

Mechanisms and thresholds (derivation unless cited):
- **Duplicate at birth (D-2).** `TIM` has no distance check (`TIM:85-94`); suppression of the learned copy relies on self-attention (no NMS, `SD/fusion_head.py:559-560`) and on the memory bias having taught learned queries to stay silent near tracks (`SD/fusion_head_loss.py:366-388`). Both copies then enter memory and persist (`SD/memory_manager.py:462-478`).
- **Swap threshold = half the separation.** The matching cost has no identity term (`SD/fusion_head_loss.py:247-255`); with equal L1 weights on x and y and the same memory bias on both candidates, a memory token is matched to whichever GT is nearer. For objects 3.5 m apart, an anchor error above **1.75 m** toward the neighbour makes the neighbour the training target. §5.4 shows that 3 coasting frames of a braking car reach 2-4 m (candidate **DD08-C3** in `DD-08_failure_mode_catalogue.md`).
- **Convergence (D-3).** Once both tokens sample the same object, both keep their IDs; one of them should decay, which takes 5 low frames or an eviction.

### 6.3 Scenario C: dense scene exceeding 256

Traffic jam plus parking lot: 220 GT objects in range (the label cap is 250 per frame, `SD/definitions.py:30`).

| Quantity | Value (derivation, assumptions stated) |
|---|---|
| Tokens with object evidence | ≥ 220 memory tokens + learned copies that are not fully suppressed; with 20% duplicates about 264 tokens with `s ≥ 0.35` |
| `s_(256)` | above 0.35 (saturated regime, §4.4) |
| Consequence per frame | the lowest-scoring ~8+ tokens with object evidence are evicted, typically occluded or far objects |
| Decoded output | exactly 256 boxes (`TC/:454`), equal to the memory set, so those objects are also **FN** in that frame (F-01, FN-1) |
| Next frame | an evicted object is re-detected by a learned query only if it crosses 0.35 against the training pressure to stay silent near tracks (FN-6), then gets a **new ID** |

```mermaid
gantt
  title Dense scene: one occluded car near the eviction boundary
  dateFormat X
  axisFormat %s
  section Score vs top-256 boundary
  rank <= 256 (kept)            :k1, 0, 4
  rank > 256 (evicted, FN)      :crit, k2, 4, 5
  not tracked, no detection     :crit, k3, 5, 7
  re-born by learned query      :k4, 7, 10
  section IDs
  ID 41                         :i1, 0, 4
  ID 233 (new)                  :i2, 7, 10
```

Churn signature: many terminations with `num_misses ≤ 4`, short gaps, new IDs at the same GT; ID gaps from born-but-not-kept tokens (§2.4). Mitigation candidates: `prioritise_tracks` (P0-5, config only, CF-3 caveat), larger `TR` offline (DC-Q-05).

---

## 7. Sequence resets and batch slots

- **Per slot, not per batch.** Each batch element carries its own sequence; reset masks are per slot (`SD/memory_manager.py:167-195`; `XC/datasets/alliance/relative_odometry_processor.py:59-87`). IDs are unique only per (sequence, slot) (`../07_inference_and_tracking.md` §2).
- **Gaps split sequences.** A frame-index gap ends a sequence (`XE/datasets/loomy/iterator.py:166`). In training the partial sequence is dropped; in evaluation it is emitted as its own sequence (`:166-175`). A duplicated/missing frame upstream of the Loomy index would instead show up as a doubled `Δt` inside a sequence (inference).
- **Training drops trailing frames.** Training sequences are emitted only at exactly 10 frames (`:182-184`) and the remainder is discarded (`:187`). A 64-frame split gives 6 sequences and drops 4 frames (≈ 6%), and sequence starts are always at offsets 0, 10, 20, ... of the frame list (derivation; candidate **DD06-C5**).
- **In-place reset.** `MemoryState.reset` writes into the existing tensors (`SD/memory_manager.py:190-192`), and `TrackIdManager` writes `max_track_id` in place (F-45). Any reference kept to a previous state (capture adapter, debugger replay) changes under it. Capture code must `clone()` before storing (candidate **DD06-C10**).
- **Batch-size change re-initialises.** Switching train (6) to val (8) re-initialises the whole state (`TTM:259-262`).
- **Dummy frames.** At the end of an evaluation epoch, batches are filled with dummy frames that carry `start_of_sequence=True` (`XE/datasets/loomy/generator.py:513-519`), so each dummy frame is a reset (inference: their outputs are excluded downstream).
- **Disabled reset.** `disable_state_reset` returns an all-false mask (`MM/modules/training.py:635,764-778`). Memory then leaks across sequences: first-frame ghosts from the previous recording, ego pose jumps with a large `Δt` (inference).

---

## 8. Training versus evaluation

| Aspect | Training | Evaluation (torch) | Evaluation (ONNX) | Evidence |
|---|---|---|---|---|
| Frames per step | 1 frame of each of B = 6 slots | 1 frame of each of B = 8 slots | B = 1 | `GT/model.py:328-332` |
| Sequence length | 10 frames = 4.2 s | whole run of consecutive frames (≈ 64 for a 30 s split) | same | `GT/model.py:337,349-351` |
| Max track age seen | 9 frames | ≈ 63 frames | same | derivation |
| Gradient through time | none (state detached when written, F-28) | n/a | n/a | `SD/memory_manager.py:489-496`; `TTM:186-193` |
| Who wrote the memory | weights of the previous optimiser step, train mode (dropout 0.1, FFN BatchNorm with batch statistics over DN + padded tokens, F-18) | same weights, eval mode | same | `TTM:167-200`; `SD/transformer.py` (F-18) |
| DN queries | yes, see memory | no | no | `SD/head.py:552-555` |
| Modality dropout | per sample p = 0.1, held for 11 steps; min-draw sample always kept | off (inference mode) | off | `SD/head.py:927-945`; `TC/:444` |
| First-frame share | 10% of frames | ≈ 1.6% | ≈ 1.6% | derivation |
| Matching bias | on after first birth | n/a | n/a | `SD/fusion_head_loss.py:366-388` |

### 8.1 Distribution shift over track age
85% of evaluation frames of a 64-frame sequence lie beyond the longest training horizon (frames 10-63 of 64; derivation). Memory embeddings at age > 9 are produced by a recurrence never trained at that depth (no BPTT, no long sequences). Expected signature if this matters: per-track score, size or velocity quality degrading with track age at evaluation. **Check:** metrics by track-age bin (≤ 9 vs > 9 frames) in the Tracking tab.

### 8.2 Train-mode memory (candidate DD06-C6)
In training the memory consumed at step t was written at step t-1 in train mode (dropout active, BatchNorm statistics of a batch that also contains up to 2500 DN tokens and padding), by weights one optimiser step older. At evaluation the memory is written in eval mode by the same weights. The network is therefore trained to read slightly noisier, differently normalised memory than it reads at evaluation (inference). The effect size is unknown; it is a candidate explanation if memory slots behave systematically differently (score scale, Learned vs Tracked tab) between a validation run in train mode and in eval mode.

### 8.3 Modality dropout vs 10-frame sequences (candidate DD06-C4)
The dropout counter starts at 11 so the first step draws a pattern (`SD/head.py:843,927-945`); each pattern holds for 11 steps. With all slots advancing in lockstep through 10-frame sequences, the pattern boundary moves one frame later in every cycle (derivation; period LCM(10, 11) = 110 steps):

| Cycle k (steps 11k ... 11k+10) | Dropout starts at frame | Dropout ends after frame |
|---|---|---|
| 0 | 0 of sequence 0 | 0 of sequence 1 |
| 1 | 1 of sequence 1 | 1 of sequence 2 |
| k | k mod 10 | (k mod 10) of the next sequence |

So in 9 of 10 cycles a dropped sample **loses a sensor mid-sequence** (memory built with all sensors, then camera or lidar zeroed) and in every cycle **regains it mid-sequence in the next sequence**. GT droppable modalities are camera or lidar (`droppable_modality_indices = None`, DC-T-13). This trains outage onset and recovery, which may be desirable, but it is undocumented and differs from the "one outage per sequence" reading in DC-T-13 (CF-6 covers the 1v5r radar case). Expected fraction of dropped samples: `0.1·(B-1)/B = 8.3%` for B = 6; at B = 1 nothing is ever dropped (F-57).

---

## 9. ONNX state round-trip

| Step | Detail | Evidence |
|---|---|---|
| Export | the state sample is a second graph input; static batch | `MM/export.py:209-220`; `GT/model.py:456` |
| Inputs | `temporal_state_sparse_detection_<field>` for the 6 fields | `SD/memory_manager.py:28,90-93,115-129` |
| Outputs | bare field names (`token_embedding`, ..., `max_track_id`) | `SD/memory_manager.py:95-98,122-125` |
| Read-back | `torch.as_tensor(..., dtype)` with fp32 / int32, output entries deleted from the dict | `SD/memory_manager.py:100-110,135-141` |
| Backend loop | flatten state → run session → extract state | `XE/onnx/inference_backend.py:218-232` |
| Reset | outside the graph, per slot, before the forward | `XT/inference/backend.py:102-110` |
| Graph-internal temporal ops | `== 0.0` zero-point test, TrackIdManager batch loop unrolled for B = 1, top-256 | `SD/fusion_head.py:1585`; `TIM:86-94` |

Properties (derivation / inference):
- **Lossless.** fp32 and int32 survive the round trip exactly; there is no quantisation in GT (overrides cleared, `GT/model.py:230`).
- **Static B = 1.** ONNX evaluation runs one sequence at a time (`GT/model.py:332`); the per-slot reset logic is trivial.
- **256 outputs.** ONNX emits the head's 256 boxes, the torch saver path can emit 300 (F-01).

**ID sequences are numerically fragile (candidate DD06-C3).** IDs are consecutive in slot order and depend on hard thresholds (`TIM:76-94`). A score difference of 1e-6 across 0.35 or 0.25 between torch and ONNX (or between two GPUs) changes one birth, which shifts every later ID number in that sequence and can change a death. Boxes stay nearly identical while raw IDs diverge permanently. Torch-vs-ONNX comparisons must therefore compare tracks by association (box overlap per frame), not by raw ID, and report threshold-crossing flips separately. The capture equivalence check (hooks on vs off, `../../../features/model_capture.md`) is unaffected because it expects bit-identical runs.

---

## 10. What the workbench shows over time

| Question | Where | Capture level |
|---|---|---|
| Births, explicit deaths, evictions, sequence ends, ID switches, fragmentation | Tracking tab tiles and lanes | `standard` |
| Score and misses per frame with the 0.25 / 0.35 band | Tracking tab, selected track | `standard` |
| Slot per frame (learned at birth, memory afterwards) | Tracking tab; FP/FN "query origin and lineage" | `standard` |
| Frame-0 stack near the ego | Detections tab at frame 0, slot-type filter "memory" | `minimal` |
| Memory slots holding background | Learned vs Tracked tab | `standard` |
| Propagated anchors before/after motion compensation | TRACE `memory_ref_points3d_before/after_motion_compensation` (`SD/fusion_head.py:1309-1319`) via `--attention trace` with tag filter `+no_tags,tracking,attention` (F-52) | trace |
| Stored velocities and embeddings | state dump `save_temporal_data` (`MM/modules/training.py:667-691`) or `full` capture | `full` |
| Δt per frame | frame timestamps in the bundle | `minimal` |

Not observable today: anything training-time (bias, first-frame semantics, dropout phase), and 1v5r layouts.

---

## Candidate findings

| ID | Cat | Title | Evidence | Status |
|---|---|---|---|---|
| F-99 (DD06-C1) | DOC/ARCH | **GT frames are spaced ≈ 0.467 s (2.14 Hz), not 0.05-0.1 s.** The local GT test recording has `target_frame_interval = 14` on `image_fc1_a` over a 30 s split; the DYO selection tooling maps interval 14 to 2.14 Hz from a 30 Hz camera. Consequences: CV propagation error terms 22x larger than assumed in DC-Q-06/07, death after 2.33 s, training horizon 4.2 s, 14 m ego displacement per frame at 30 m/s | `TD/.../recording_AdaRecordingV4_3fb267d3.../_delta_log/00000000000000000000.json` line 4; `MM/tasks/hydra_mdp_planner/loomy_helpers/fps_inference.py:32,155-159`; `MM/scripts/dataset_selection/dyo_offline_team_selection_table_generator.py:353-369,1247-1252` | Strong static evidence; confirm with a histogram of `relative_ego_pose_timestamps_s` |
| F-107 (DD06-C2) | ARCH | **Birth-velocity gap.** Newborn tracks have one frame of evidence (single sweep, NaN `delta_t`, no radar), so their first propagation uses a guessed velocity; at 0.467 s a 5 m/s error is 2.3 m (beyond the 2.5 m-equivalent bias only slightly) and a static guess for a 30 m/s car is 14 m (beyond the ±10 m reach). Predicts duplicates/fragments 1-2 frames after birth of fast objects | `SD/fusion_head.py:1554-1565,1468`; `TC/:500`; F-58 | Hypothesis (mechanism from code + derivation) |
| F-108 (DD06-C3) | EVAL/DEBUG | Raw track IDs diverge permanently under tiny numeric differences (consecutive IDs in slot order, hard thresholds). Torch vs ONNX or cross-GPU comparisons must associate tracks by boxes, not IDs | `TIM:76-94` | Derivation |
| F-65 (DD06-C4) | CFG | GT modality-dropout window (11 steps) drifts against 10-frame sequences: in 9 of 10 cycles the outage starts mid-sequence, and it always ends mid-sequence in the next sequence; undocumented for GT (CF-6 covers 1v5r) | `SD/head.py:843,927-945`; `TC/:444`; `GT/model.py:337` | Confirmed by reading; intent unknown |
| F-109 (DD06-C5) | CFG (minor) | Training discards the trailing partial sequence of every split (≈ 4 of 64 frames) and always starts sequences at offsets that are multiples of 10 | `XE/datasets/loomy/iterator.py:166-187` | Confirmed by reading; frame count per split from test data only |
| F-110 (DD06-C6) | ARCH | Training memory is written in train mode (dropout, BatchNorm over DN + padding, F-18) by weights one step older; evaluation memory is written in eval mode. Possible train/eval shift in memory-token statistics | `TTM:167-200`; `SD/memory_manager.py:489-496` | Hypothesis |
| F-112 (DD06-C8) | ARCH | Frame-0 attention dilution quantified: 256 identical memory keys act like one key with logit + ln 256 = +5.55, so learned queries' frame-0 self-attention is dominated by the empty memory value unless suppressed by learned logits | `SD/memory_manager.py:404-413`; `SD/fusion_head.py:1322-1332` | Derivation |
| F-111 (DD06-C9) | BUG (minor) | A birth on a token outside the top-256 consumes an ID (gaps in visible IDs) and flips `is_first_frame` (bias on) although no track exists in memory | `TIM:85-94`; `SD/memory_manager.py:158-165,462-478` | Confirmed by reading |
| F-45 (DD06-C10) | DEBUG | `MemoryState.reset` and `TrackIdManager` mutate state tensors in place; captured or replayed states must be cloned before storing | `SD/memory_manager.py:190-192`; F-45 | Confirmed by reading |

(DD06-C7 intentionally unused: the track-age distribution shift in §8.1 is already stated in `../06_training_and_losses.md` and `../07_inference_and_tracking.md` §5; this document only quantifies it.)
