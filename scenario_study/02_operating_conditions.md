# 02 Operating conditions: frame rate, Δt, latency, sync, sequence handling

Cross-cutting conditions that are not driving scenarios but shape the behaviour of both setups in every scenario, above all their **false positives**. The centrepiece is the owner's concern that the online 1v5r model is **trained at ~2 Hz and run at ~15 Hz**. Section 1 checks this against the code. Sections 2-3 explain why it matters for a recurrent query tracker. Sections 4-5 give training and evaluation remedies.

Status: static reading of the reference project, 2026-11-29. Nothing was executed. `project/tmp/` was not used.

Evidence labels:
- **(code)**: read at the cited line.
- **(derivation)**: arithmetic on code values.
- **(hypothesis)**: mechanism plausible from code, effect not measured.
- **(assumption)**: a number that is not in the repository (owner statement, typical sensor value).

## Path aliases

As in `docs/ground_truth/09_code_navigation.md` (`MM/`, `SD/`, `TC/`, `GT/`, `XT/`, `XE/`), plus:

| Alias | Path (relative to the reference root) |
|---|---|
| `XC/` | `xtorch_common/src/xtorch_common/` |
| `RT/` | `MM/configs/model/release_temporal/model.py` |
| `R1/` | `MM/configs/model/release_temporal_1v5r/model.py` |
| `S1/` | `MM/configs/model/sparse_detection_temporal_1v5r/model.py` |
| `SDT/` | `MM/configs/model/sparse_detection_temporal/model.py` |
| `IT/` | `XE/datasets/loomy/iterator.py` |
| `SYN/` | `loomy/src/loomy/core/basic_elements/synchronization.py` |
| `MMD/` | `XC/datasets/loomy/multimodal_dataset.py` |
| `LDM/` | `XC/datasets/loomy/config/data_module.py` |
| `SEN/` | `loomy_usecases/src/loomy_usecases/ada/datasources/master_table/stream_generators/sensor.py` |
| `ROP/` | `XC/datasets/alliance/relative_odometry_processor.py` |
| `ODL/` | `XC/datasets/alliance/loader/odometry.py` |
| `TIM/` | `XT/nn/heads/object_detection/track_id_manager.py` |
| `TTM/` | `XT/training/temporal_training_module.py` |
| `CDM/` | `XC/sequence_reader/cassandra_datamodule_config.py` |
| `ADEF/` | `XC/datasets/alliance/definitions.py` |
| `RPV/` | `MM/components/radar/nn/voxelizers/radar_pypillars_voxelizer.py` |

---

## 0. Short answers

| Question | Answer | Evidence |
|---|---|---|
| Is 1v5r trained at ~2 Hz? | **Consistent with the code, but the number is a property of the dataset, not of any config.** A training frame is one sample of the FC1 camera stream stored in the Loomy dataset. The ingest step thins the camera stream with a per-recording `target_frame_interval` taken from the master table (data). The xtorch iterator then takes **consecutive** dataset frames, with no further temporal stride. Δt is whatever spacing the dataset has. All dataset names (`..._2Hz:5`, `..._0_25Hz:18`) and label-processor tests ("2 Hz sampling") point to ~2 Hz | `SEN/:938-950,1380-1402`; `IT/:166-184`; `SDT/:191`; `R1/:188,418` |
| Is `subsampling_factor=3` the frame stride? | **No.** It keeps every 3rd **sequence** of 10 frames (to see more recordings per run). It is not a temporal stride. The note in `01_levels_and_capabilities.md` (CAP-29 row, "subsampling 3") should be corrected | `RT/:1000-1004`; `IT/:93,215-219` |
| Is 1v5r run at ~15 Hz? | The deployment rate is not in the repository (`docs/design_study/1v5r/README.md` DC-R-09). The only full-rate path in the code is the QNN sequence runner on raw recordings, which uses **every frame** (`every_n_frames = 1`). The raw DYO prediction scenes are documented as 15 Hz, and camera frames run at up to 30 Hz | `CDM/:33`; `R1/:614,638-644`; `XC/datasets/alliance/loader/trajectory_prediction.py:168`; `SEN/:941-942` |
| Is Δt an input to the network? | **No.** Δt (`relative_ego_pose_timestamps_s`) only multiplies the velocity in constant-velocity propagation. No embedding, MLN or positional term sees Δt, track age or miss count | `SD/fusion_head.py:1555-1563,1320-1324`; `rel_odometry` consumers in `SD/`: only `:988,1087,1314` |
| Is Δt correct at both rates? | Yes, physically: it is the difference of the matched odometry timestamps of the current and previous frame of the same batch slot. Geometry (ego motion and CV) is therefore rate-correct. Everything learned is not | `ROP/:121-136` |
| Is the model evaluated at the deployment rate anywhere? | **Not in a configured KPI path** (inference). Evaluate steps use the same labelled Loomy frames as training, as whole recordings (`MAX_POSSIBLE_SEQUENCE_LENGTH`). All reported detection and tracking KPIs are therefore at the training rate | `RT/:983-988`; `GT/model.py:337,349-351`; `IT/:167-189` |
| Biggest risk | **Confident false positives from over-counted, correlated evidence.** The model learned at 0.5 s spacing that consecutive observations are nearly independent. At 15 Hz they are 83-89% the same radar points and nearly the same image. A ghost that persists a few hundred ms is "confirmed" 5-10 times by the recurrent memory instead of 0-1 times (section 3) | derivation from `ADEF/:78-79,94-95` |
| Top remedies | (1) Run and evaluate at the deployment rate on full-rate data, with loss only on labelled frames. (2) Multi-rate / random-stride training. (3) Δt- and age-conditioned memory (MLN). (4) Tracker in seconds, not frames. (5) Per-rate calibration and an FP/h KPI at 15 Hz | section 4 |

---

## 1. Verified rates and sequence handling

### 1.1 How a training frame is made (code chain)

1. **Dataset ingest (loomy_usecases, offline).** The camera stream is thinned per recording to frames with `frame_number % target_frame_interval == offset` (`SEN/:1380-1402`). `target_frame_interval` is a nullable per-recording field from the master table (`loomy_usecases/src/loomy_usecases/ada/schema/recording.py:251-259,271-283`), i.e. **data**. If the target stream already exists, the other camera streams are matched to its timestamps within ±11 ms (`SEN/:938-950`; comment: camera frames run at up to 30 Hz).
2. **Synchronisation at training time.** The target stream is the FC1 image stream (`MMD/:1322-1330`). Every other stream (labels, radar, odometry) is matched to its nearest sample within ±50 ms (`LDM/:82`; `MMD/:1386-1407`; `SYN/:356-378`). `allow_incomplete_frames` defaults to True (`SYN/:93`), so the frame index enumerates every target-stream sample in the dataset (`SYN/:320-321`).
3. **Frame acceptor and sequences.** Frames without required data are rejected (`IT/:151-155`). A sequence is a run of frames with **consecutive frame index** (`IT/:166-184`). An index gap resets the run (training) or closes the sequence (evaluation, `MAX_POSSIBLE_SEQUENCE_LENGTH = -1`, `IT/:36,167-168,186-189`).
4. **Sequence-level subsampling.** `subsampling` = "every n-th **sequence**" (`IT/:93,215-219`). 1v5r/release uses 3 for training and 1 for evaluation (`RT/:1000-1004`). GT does not set it.
5. **Streaming training.** Each batch slot runs one sequence; one frame per optimiser step, memory detached (`TTM/:182-193`; `SD/memory_manager.py:489-496`; DC-T-14 in `docs/design_study/training/README.md`).
6. **Δt.** `RelativeOdometryProcessor` takes the ego pose and timestamp of the current and previous frame of the same slot. Δt = `t_curr − t_prev` of the **odometry** samples, in seconds, float32 (`ROP/:121-136`). At a new sequence, the previous pose is reset to the current one, so Δt = 0 and the relative pose is identity (`ROP/:59-87,104-107`).

So the training Δt equals the dataset spacing of labelled FC1 frames. The code never fixes or checks that number.

### 1.2 Rate table

| Item | GT (`sparse_detection_temporal_ground_truth_loomy`) | 1v5r (`release_temporal_1v5r_trifocal`, `sparse_detection_temporal_1v5r_loomy`) | Status |
|---|---|---|---|
| Raw sensors | Reference lidar 10 Hz (`XT/nn/encoders/voxelizers/pointpillars_voxelizer.py:26`); cameras ≤ 30 Hz (`SEN/:941-942`) | FC1 camera ≤ 30 Hz; raw DYO scenes 15 Hz (`trajectory_prediction.py:168`); radar: 6 cycles per sensor inside a 0.6 s window (`ADEF/:78-79`) | code comments; 15 Hz online is an owner statement |
| Training frame spacing | Dataset `dyo_ground_truth` rev. 6 (`GT/definitions.py:114-126`); spacing set at ingest | Loomy `ada` catalog; legacy names `dynamic_objects_bev_multimodal_2Hz:5` (`SDT/:191`), `..._0_25Hz:18` (`R1/:188,418`) | **~2 Hz consistent, not provable in the repo** (section 1.4) |
| Iterator temporal stride | none (consecutive dataset frames) | none | code (`IT/:166`) |
| Training sequence length | 10 frames (`GT/model.py:337,349-351`) | 10 frames (`RT/:983-988`) | code |
| Wall-clock span of a training sequence | 4.5 s at 2 Hz (9 intervals) | 4.5 s at 2 Hz; it would be **0.6 s** at 15 Hz | derivation |
| Sequence subsampling (train) | 1 | 3 (every 3rd sequence) | code (`RT/:1004`) |
| `sampling_step_size = 20` | dead for Loomy (F-05). In the CSV path it is the window **slide** step, not a temporal stride (`XE/datasets/csv_dataset_sequential.py:71,154`) | - | code |
| Evaluation | whole recordings, same labelled frames, batch 8 torch / 1 ONNX (`GT/model.py:332,337`) | whole recordings, same labelled frames (`RT/:983-988`) | code |
| QNN calibration | - | 5 consecutive frames per sequence (`RT/:236,983-988`), dataset rate | code |
| Full-rate path | none found | QNN sequence runner on raw (Cassandra) recordings, `every_n_frames = 1` (`CDM/:33`; `R1/:614,638-644,839`) | code; KPIs of this path not traced |
| Δt input to the network | none | none | code |
| Track management | frames (`TIM/:76-100`; `TC/:421-423`) | frames | code |

### 1.3 What the rates mean in numbers (derivation)

| Quantity | 2 Hz (Δt = 0.5 s) | 10 Hz (GT lidar) | 15 Hz (Δt = 0.067 s) | Ratio 2→15 Hz |
|---|---|---|---|---|
| Ego/target displacement at 30 m/s per step | 15 m | 3 m | 2 m | 7.5 |
| CV error from acceleration ½aΔt² at a = 3 / 8 m/s² | 0.38 / 1.0 m | 0.015 / 0.04 m | 0.007 / 0.018 m | 56 |
| CV error from a 2 m/s velocity error | 1.0 m | 0.2 m | 0.13 m | 7.5 |
| Turning target (v = 10 m/s, ψ̇ = 0.5 rad/s), lateral CV error ≈ ½vψ̇Δt² | 0.63 m | 0.025 m | 0.011 m | 56 |
| Explicit track death (`num_misses > 4`, 5 low frames) | 2.5 s | 0.5 s | **0.33 s** | 1/7.5 |
| Recurrent memory updates for a 3 s old track | 6 | 30 | **45** | 7.5 |
| Max updates seen in training (10-frame sequences) | 9 | - | 9 | - |
| Memory-query cost bias −1.25 in metres of x/y error (`TC/:500`; `SD/definitions.py:628-636`) | 2.5 m | 2.5 m | 2.5 m | rate-free, but compare with the displacement rows |
| Radar point overlap between consecutive frames, window 0.6 s / Gen5 effective 0.52 s (`ADEF/:78,94`; F-92) | 17% / 4% | - | 89% / 87% | ≈ 5-20x |

The geometry rows shrink with Δt, so propagation **gets easier** at 15 Hz. The learned rows (recurrence depth, input correlation, frame-counted thresholds) move **out of the training distribution**.

### 1.4 What is not verified, and a one-minute check

- **Not verified:** the actual `target_frame_interval` of the training recordings, and the deployed 1v5r rate. A legacy dataset is named `0_25Hz`. If the Loomy training data were at 0.25 Hz (Δt = 4 s), CV propagation would move a 30 m/s target 120 m per step, which a temporal model could barely use. This needs to be ruled out.
- **Check (no checkpoint, no GPU):** iterate 200 training batches and log a histogram of `batch[InputDataId.REL_ODOM].relative_ego_pose_timestamps_s` per pipeline step (`ROP/:135-146`). Expected: a mode near 0.5 s, zeros at sequence starts, and maybe a tail at 1.0 s (hidden gaps, section 6.2). Do the same for the sequence runner input to confirm 0.067 s.

---

## 2. How the temporal model depends on frame rate

### 2.1 Inventory

| # | Mechanism | Where | Kind of rate dependence |
|---|---|---|---|
| T1 | Ego-motion compensation `p' = R p + t` | `SD/fusion_head.py:1561,1568-1587` | **explicit, correct** (uses the real relative pose) |
| T2 | Constant-velocity term `+ R[:, :2] v Δt` | `SD/fusion_head.py:1562-1563` | **explicit, correct**, if v is correct |
| T3 | Velocity `v` itself: re-predicted every frame by the head from memory content + current evidence | `SD/fusion_head.py:1116` (via memory manager), `SD/memory_manager.py:476,489-492` | **implicit**: learned at Δt = 0.5 s (section 2.3) |
| T4 | Memory content = raw last-layer embedding, not transformed | `SD/fusion_head.py:1324`; F-77 | **implicit**: staleness prior, per-step learned corrections (section 2.2) |
| T5 | Score/existence dynamics of memory tokens across frames | decoder + head, no explicit filter | **implicit**: evidence accumulation per step (section 2.4) |
| T6 | Self-attention between memory and learned queries (duplicate suppression) | `SD/transformer.py:153-179`; no mask at inference `SD/fusion_head.py:946` | **implicit**: suppression learned under 2 Hz propagation errors (section 2.5) |
| T7 | Memory-query cost bias −1.25 (training only) | `SD/fusion_head_loss.py:366-388`; `TC/:500` | **training-time**: defines which query "owns" an object under 2 Hz alignment errors |
| T8 | TrackIdManager birth/coast/miss/death | `TIM/:76-100`; `TC/:421-423` | **counted in frames** (section 2.6) |
| T9 | Memory selection top-k by score | `SD/memory_manager.py:462-478` | per frame; eviction events per second scale with rate |
| T10 | Radar accumulation window 0.6 s, 6 cycles per sensor, Gen5 latency −80 ms | `ADEF/:78-79,94-95`; `RPV/:206-235` | **input statistics**: inter-frame overlap 4-17% at 2 Hz vs 83-89% at 15 Hz |
| T11 | First-frame state (identical zero tokens at origin) | `SD/memory_manager.py:404-413`; `SD/fusion_head.py:1586-1587` | frequency of first frames: 10% of training frames, about 0 online |
| T12 | QNN calibration statistics | `RT/:236,983-988` | activations calibrated on dataset-rate memory content |

### 2.2 Memory content learned at 0.5 s, applied at 0.067 s

The memory token entering frame t is the last-layer embedding of frame t−1 (`SD/fusion_head.py:1089,1114,1324`). Only its positional term is updated (T1+T2). The decoder must turn "embedding of an object Δt ago" into "the object now". It was only ever trained with Δt ≈ 0.5 s (plus Δt = 0 at the first frame, where memory is empty anyway). Three consequences (hypotheses):

1. **Staleness prior.** Any implicit correction tied to the expected change in 0.5 s is wrong at 0.067 s. Examples: yaw change under ego rotation (2-4° per frame at 15 Hz vs 15-30° in training at 30-60 °/s, SC-01 §3.3), braking or turning residuals (table 1.3: 0.4-1 m at 2 Hz, centimetres at 15 Hz).
2. **Per-step learned corrections integrate at frame rate.** The next reference is the last-layer predicted centre (`SD/fusion_head.py:1096,1115`), so any systematic per-step offset δ the decoder applies is re-applied every frame. With evidence present, each frame re-localises the box and the error stays per-frame. Without evidence (occlusion, ghost coasting), it integrates: δ = 0.4 m per step drifts by 0.8 m/s at 2 Hz but **6 m/s at 15 Hz** (derivation). A coasting token then runs away from the true object: one FP at the drifted position, one FN (or a new ID) at the true one.
3. **Recurrence depth out of distribution.** Training never applies the recurrent map more than 9 times (`GT/model.py:337`, `RT/:983-988`). At 15 Hz that depth is reached after 0.6 s. Every track older than 0.6 s runs on an untrained recurrence depth. Fixed points of the score/embedding map that are harmless over 9 steps (slow drift towards "confident") can dominate after 45 steps.

### 2.3 Velocity estimation from memory (surrogate derivation)

Radar Doppler gives the radial velocity of radar-supported objects directly, which is rate-independent. The **tangential** component and camera-only objects need temporal reasoning. The network has no Δt input, so any "velocity from displacement" it learned uses the training spacing τ = 0.5 s implicitly.

Two surrogate models bracket the behaviour (both **derivations under an assumption about what the network learned**):

- **Pure differencing** (velocity ≈ residual between the propagated reference and the evidence, divided by τ): at 15 Hz the displacement per frame is 7.5x smaller, so v̂ ≈ v/7.5. This is a large underestimate of tangential velocity. CV propagation then undershoots, and coasting tokens lag behind moving objects.
- **α-β-like correction** `v̂ ← v̂ + β·r/τ`, residual `r = δv·Δt + n`, position noise σ: the velocity error decays by `(1 − βΔt/τ)` per frame and noise enters with `βσ/τ` per frame. For β = 0.5 the time constant is similar (0.72 s at 2 Hz, 0.97 s at 15 Hz), but the steady-state velocity noise variance is `(βσ/τ)² / (1 − (1 − βΔt/τ)²)`, which is **5.8x larger (2.4x in std) at 15 Hz** for independent position noise. Correlated noise at 15 Hz lowers the jitter but turns it into bias that does not average out.

Either way, the 1v5r velocity KPI (CAP-15) and the CV propagation at 15 Hz are not what the 2 Hz evaluation shows. Separate measurement is needed for radar-supported vs camera-only objects and for radial vs tangential components (SC-02).

### 2.4 Existence dynamics: evidence counted per step

Think of the memory token's score as a learned log-odds filter (surrogate model): each frame adds an evidence increment `ℓ = log Λ` when the inputs support the object, and applies a learned decay when they do not. At 2 Hz, consecutive inputs are nearly independent: radar shares 4-17% of its points between frames (table 1.3), and the scene has changed by 0.5 s of motion. The learned `ℓ` is therefore the value of one roughly independent look.

At 15 Hz, consecutive inputs are 83-89% the same radar points and nearly the same image. In 0.5 s there are about `1 + 6.5·(1 − ρ)` independent looks (ρ = inter-frame correlation), but the network adds `7.5·ℓ` (derivation).

Example (illustrative, assumed numbers): prior log-odds −2 (p = 0.12), ℓ = 1, ρ = 0.9.
- 2 Hz: after one frame, −1 (p = 0.27, below the 0.35 birth threshold).
- 15 Hz: after 7.5 frames, **+5.5 (p = 0.996)**. The correct count of about 1.65 looks would give about −0.35 (p = 0.41).

This **double counting of correlated evidence** is the classic failure mode of recursive fusion with dependent measurements. Track-to-track fusion literature calls it "data incest", e.g. Bar-Shalom, Willett and Tian, *Tracking and Data Fusion*, YBS 2011.

The flip side is useful to keep in mind: a learned per-step **decay** without evidence also runs 7.5x faster per second. Ghosts with **no** sensor support therefore die faster at 15 Hz. The dangerous class is clutter **with persistent, correlated support**: radar multipath on guardrails or bridges, parked-car reflections, camera reflections and posters (SC-04).

### 2.5 Duplicate suppression and the cost bias, learned under 2 Hz alignment

- Training: memory and learned queries see each other in self-attention (`SD/denoising.py:424,432-441`). The memory query wins the Hungarian tie by up to 1.25 cost units, i.e. 2.5 m of x/y error (`SD/fusion_head_loss.py:366-388`). At 2 Hz the propagated memory reference is often metres off for fast or turning targets (table 1.3). So the network learned two things (hypothesis):
  - (a) suppress learned queries within a **wide** radius around memory tokens;
  - (b) hand over to a learned query when the memory token is far off.
- At 15 Hz memory tokens sit almost exactly on their objects, so (b) rarely triggers. This is good for duplicates of the same object.
- But the wide suppression radius from (a) may now silence **real neighbours**: a cut-in vehicle next to a tracked one, pedestrians in groups, vehicles in a jam. These are **missed births** (hypothesis; experiment E4).
- The cost bias also applies to every memory slot, active or not (F-29). The model is taught that memory slots are privileged, including inactive and background ones. At 15 Hz such slots are re-presented 7.5x more often per second.

### 2.6 Track management counted in frames

`TrackIdManager` (`TIM/:76-100`, thresholds `TC/:421-423`):
- birth: one frame with score ≥ 0.35;
- coast: score in [0.25, 0.35), misses unchanged, **unbounded in time**;
- miss: score < 0.25, +1;
- death: misses > 4.

It is `@torch.no_grad()`, and its outputs (IDs, misses) are **not inputs to the network**: they only gate the output `track_id` and the tracking metric (`SD/metrics/access_functions.py:110`). They would also gate memory boosting with `prioritise_tracks`, which is off (`TC/:415`).

| Event | 2 Hz | 15 Hz | Consequence at 15 Hz |
|---|---|---|---|
| Birth confirmation | one frame = up to 0.5 s of evidence | one frame = 67 ms | single-frame spikes become IDs; spurious births per hour scale with rate (2.7) |
| Explicit death after the 5th low frame | 2.5 s | 0.33 s | occlusions > 0.33 s fragment IDs (SC-08); CAP-20 L2 coasting target 0.5-1 s is missed |
| Coast band | unbounded | unbounded | a ghost with score 0.25-0.35 keeps its ID forever at both rates |
| Death of an FP with score ≥ 0.35 | never by the tracker | never by the tracker | only the network's score dynamics (2.4) remove it |

Detection outputs (top-256 boxes, `SD/fusion_head.py:160-161`) are **not filtered by the tracker at all**. A confident FP box stays a confident FP box whatever the miss counter says. The tracker only decides whether it carries an active ID.

### 2.7 Per-frame events become per-second rates

Any event with a per-frame probability p occurs `3600·f·p` times per hour: a spurious birth, a duplicate birth (D-2 in `07_inference_and_tracking.md`), an eviction (F-32), an ID switch. For the same per-frame quality, 15 Hz produces **7.5x more events per hour** than 2 Hz. Example (illustrative): p = 0.01 spurious births per frame gives 72/h at 2 Hz and 540/h at 15 Hz. FP/h (CAP-32) is the KPI that captures this. A per-frame metric at 2 Hz cannot.

---

## 3. How this creates confident false positives and missed births at 15 Hz

All items are **hypotheses** with a code-grounded mechanism. "Confidence" is our confidence that the mechanism is real and material.

### 3.1 Confident false positives

| ID | Chain | Symptom | Levels most affected | Confidence |
|---|---|---|---|---|
| OC-FP1 | **Self-confirmation of correlated clutter.** A radar multipath/guardrail ghost or a camera reflection persists for 0.2-1 s. At 15 Hz it is present in 3-15 consecutive frames with 83-89% shared radar points. The memory token adds the learned per-look evidence each frame (2.4) and saturates | High-score FP track (0.9+) lasting as long as the clutter, often longer | L2 phantom braking, L3 FP/h | **high** |
| OC-FP2 | **Memory tokens re-confirming themselves.** Once born, a token's content carries its own past confidence. Over 45 recurrent steps (3 s) the score map runs far beyond the 9 steps seen in training (2.2). It may converge to a confident fixed point that the 2 Hz evaluation never exercises | Ghost persistence after the object or clutter is gone; score does not decay | all | medium |
| OC-FP3 | **Runaway coasting.** Without evidence, per-step learned offsets integrate 7.5x faster (2.2, 6 m/s drift for 0.4 m/step). The token stays confident because its content is unchanged while its position slides | FP at a drifting location next to the true object; then a duplicate when the object is re-detected by a learned query | L3/L4 lane assignment | medium |
| OC-FP4 | **Duplicates from propagation mismatch.** If velocity is underestimated (2.3, pure differencing), coasting tokens lag. A learned query fires at the true position more than ~2.5 m away (outside the learned ownership radius) and is born with a new ID. Both enter memory and both self-confirm (OC-FP2) | Two tracks per object, both confident | L3/L4 | medium |
| OC-FP5 | **Spurious births per hour.** Birth needs one frame at ≥ 0.35 (2.6); per-hour counts scale 7.5x (2.7) | Short-lived but confident FPs, high FP/h | L2/L3 | high (certain in count; size depends on p) |
| OC-FP6 | **Over-confidence everywhere (calibration shift).** If scores accumulate per step, the existence probability at 15 Hz saturates within ~0.2 s instead of ~1.5 s. Thresholds and calibration fitted at 2 Hz (evil's F1-optimal threshold; `offline_ground_truth.yml:143-160`) are wrong at 15 Hz | ECE much worse at 15 Hz; fixed thresholds give more FPs | all consumers using a threshold | medium |
| OC-FP7 | **Radar-only sector.** Outside the FC1 FOV (±55.8°, `S1/:397-403`) 1v5r relies on radar alone, where the correlation of radar input across frames is highest. Training also deletes out-of-FOV GT on radar dropout (F-64), so radar-only memory tokens get mixed supervision | FP tracks in the radar-only sector | L2+ lane change, L3 | medium |

### 3.2 Missed births and lost tracks

| ID | Chain | Symptom | Confidence |
|---|---|---|---|
| OC-FN1 | **Over-wide duplicate suppression** learned under 2 Hz alignment errors (2.5) silences learned queries next to tracked objects | Late or missing births of cut-ins, adjacent pedestrians, jam neighbours | medium |
| OC-FN2 | **Ghosts occupy capacity.** Self-confirmed ghosts (OC-FP1/2) keep top-k memory slots (192 in 1v5r) and decode slots. In dense scenes real objects are evicted (F-32, SC-09) | Recall drop in dense scenes, worse at 15 Hz | medium |
| OC-FN3 | **Fast ID death.** Death after 0.33 s at 15 Hz, then reacquisition needs a learned query to beat suppression (FN-6 in `07`). It also creates new IDs (fragmentation) | IDSW/fragmentation after short occlusions (SC-08) | high |
| OC-FN4 | **Slow-emerging objects.** At 2 Hz an object entering the FOV or emerging from occlusion is usually well visible at the next frame. At 15 Hz it emerges gradually over many frames, and the score can stay in the coast band without birth. This matters mostly for the tracking KPI (`min_threshold = 0.3`, active IDs only, `TC/:106`) | Birth latency longer than the detection latency | low-medium |
| OC-FN5 | **Velocity underestimation** (2.3) lets fast crossing targets fall outside the ±10 m residual of their memory reference during coasting (`SD/fusion_head.py:1468`). Ownership is lost | Track loss for crossing traffic (SC-02) | low at 15 Hz (2 m/frame), high at 2 Hz |

### 3.3 What gets better at 15 Hz

- CV propagation error drops by 7.5-56x (table 1.3). The ±10 m residual reach (`SD/fusion_head.py:1468`) is no longer binding for fast targets (SC-02: 15 m per step at 2 Hz).
- Ghosts **without** persistent sensor support decay faster per second (2.4).
- The memory reference matches the evidence closely, so the learned-vs-memory ownership for a single object is less ambiguous.

The net effect is an empirical question; it is **not** answered by any KPI currently configured (section 5).

---

## 4. Training remedies

Ranked by expected value for 1v5r. "Code knob" names the existing mechanism to start from.

| # | Remedy | What exactly | Code knob / change | Online cost | Expected effect | Effort |
|---|---|---|---|---|---|---|
| R1 | **Full-rate data with sparse supervision** | Ingest training recordings at full camera rate (`target_frame_interval` = 1 or 2). Run the network on every frame. Apply the loss only on frames with labels, so the memory sees deployment-rate dynamics while labels stay at 2 Hz | `SEN/:1380-1402` (data); `required_inputs_per_task` allows frames without labels (`MMD/:311-316`); the box loader returns `valid=False` (`XC/datasets/alliance/loader/bev_box3d.py:365-373`); the main loss uses `batch_mask`, but DN does not (F-23, must be fixed) | none | Removes the train/run mismatch at the root; enables everything below | M (data + F-23) |
| R2 | **Multi-rate / random-stride sampling** | Per sequence, draw a stride k ∈ {1, 2, 3, 7} on 15 Hz data (15, 7.5, 5, ~2 Hz), plus within-sequence frame drops (Δt doubling) | New `TaskIteratorConfig` option; `FrameGrabber.create_sequences` (`IT/:126-193`) builds runs of consecutive indices today; add a stride/drop sampler there | none | Rate-robust memory, velocity and existence dynamics; robustness to dropped frames (CAP-29) | S-M |
| R3 | **Δt- and state-conditioned memory** | Motion-aware LayerNorm (MLN) on memory content, conditioned on [relative pose, rotated velocity, Δt] (StreamPETR, Wang et al., ICCV 2023), plus an embedding of **track age and time since last confirmation in seconds** added to the memory positional term | `SD/fusion_head.py:1314-1324` (`_temporal_alignment`); Δt already reaches the head (`:1558`); age/misses exist in `MemoryState` but are not network inputs (F-46) | a few Linear ops on 192 tokens; 16-bit quantisation of Δt (range 0-0.6 s) | The network can tell 0.067 s from 0.5 s, and 1 from 15 coasting frames; required for R2 to generalise | M |
| R4 | **Temporal augmentation** | Random frame dropping (Δt × 2-3), timestamp jitter ±5-10 ms, occasional repeated frames (Δt ≈ 0), and simulated sensor latency offsets (radar −10/−80 ms) | sampler (R2) + `ROP` Δt; radar latency LUT (`ADEF/:93-96`) | none | Robustness to jitter and drops, plus a Δt-to-correlation lesson | S |
| R5 | **Longer sequences and BPTT at high rate** | 30-60 frames at 15 Hz (2-4 s), so recurrence depth covers typical track ages. Truncated BPTT over k = 2-4 frames (make `backprop_for_n_states` effective, F-28; `TTM/:182-193`) | `RT/:983-988` sequence length; TTM detach logic | none | Trains the recurrent score map at deployment depth (OC-FP2) and teaches memory writing | M (memory ×k) |
| R6 | **Cross-rate consistency loss** | Run the same clip at stride 1 and stride k in one batch. Penalise disagreement of score (BCE/KL) and box/velocity (L1) at the shared timestamps, stop-gradient on the lower-rate branch or EMA teacher | new loss term in `FusionHeadLoss` | none | Directly penalises rate-dependent confidence (OC-FP1/6) | M |
| R7 | **Evidence-independence negatives** | Mine sequences with persistent clutter (guardrails, bridges, parked-car reflections; SC-04) and oversample them at 15 Hz. Hard-negative memory tokens: inject the previous frame's FP tokens into memory and supervise them as background | sample weights (`MM/utils/sample_weights.py:57-93`; F-71 shows the hook is a no-op today) | none | Teaches the model that "seen again 67 ms later" is not confirmation | M |
| R8 | **Calibration under rate shift** | Fit temperature or isotonic calibration at 15 Hz, per class and range bin, on full-rate validation data. Re-pick thresholds (evil F1-optimal) at 15 Hz | evil config; export a calibrated score | none | Calibrated existence (CAP-31); thresholds valid online | S |
| R9 | **Track management in seconds** | Replace the miss counter by `time_since_confirm += Δt` (float32 in `MemoryState`). Death when it exceeds T_d (e.g. 1.0 s for vehicles, 0.5 s for VRUs); birth when M-of-N confirmed in a time window (e.g. ≥ 0.35 for ≥ 100 ms). Make the coast band time-bounded | `TIM/:76-100`; `num_misses` int32 → float seconds (`SD/memory_manager.py:100-110`); ONNX/QNN unchanged in structure | negligible | Rate-free ID behaviour; kills coast-band ghosts; CAP-20/22 targets reachable | S |
| R10 | **Re-calibrate QNN on full-rate sequences** | Calibration samples drawn from 15 Hz sequences with mature memory (not 5 frames from a sequence start) | `RT/:236,983-988` | none | Quantisation ranges match deployed memory statistics (T12) | S |

**Inference-side stopgaps (no retraining)**
- **S1: Interleaved 2 Hz memory streams (diagnostic and stopgap).** Keep a ring buffer of 7-8 memory states. Frame t reads the state written at t−7 (Δt ≈ 0.47 s) and writes its own. Each of the 7-8 interleaved streams then runs at the training rate. The output IDs of the streams must be merged by association (centre distance, class).
  - Cost: 7-8 x 192 x 256 floats of state memory (about 1.5 MB in fp32).
  - Value: if FP/h at 15 Hz drops to the 2 Hz level with S1, the rate mismatch is confirmed as the cause (experiment E2).
- **S2: Seconds-based tracker** (R9) is pure post-processing and can ship first.
- **S3: Score smoothing in time** with a Δt-aware time constant (e.g. EMA over 0.5 s) before thresholding, as a cheap guard against OC-FP5.

**What not to do:** simply lowering the frame rate of the deployed model to 2 Hz. It matches training, but violates CAP-21/28 (birth latency 100-300 ms, latency ≤ 100 ms) and loses the CV benefits in section 3.3.

---

## 5. Evaluation protocol at the deployment rate

1. **Data.** Full-rate recordings (15 Hz) with labels on the 2 Hz keyframes. Evaluate on keyframes only, but run the model on every frame. This needs only the R1 dataset, not new labels. For velocity and ID metrics between keyframes, use GT-model labels at 10-15 Hz (6.4) or interpolated manual labels (CV/CA interpolation between keyframes, flagged).
2. **Runs.** Each checkpoint at 15 Hz, at 2 Hz (stride 7-8 on the same recordings), at 7.5 Hz, and at 15 Hz with every 2nd frame dropped (Δt jitter).
3. **Metrics per rate.**
   - **FP/h** of confident (≥ working-point) tracks, in and near the ego path (CAP-32).
   - Precision at a fixed recall; **ECE** of objectness (CAP-31).
   - Track-level: IDSW/h, fragmentation, track birth latency in ms (CAP-21), lingering after leave/FP in ms (CAP-22).
   - Velocity error split radial/tangential, radar-supported vs camera-only (CAP-15).
   - Score trajectory of FP tracks (does it rise over frames?).
4. **Acceptance (proposal).** At 15 Hz vs 2 Hz:
   - FP/h ≤ 1.2x;
   - ECE ≤ 1.2x;
   - IDSW/h not worse when normalised by track-hours;
   - birth latency ≤ 300 ms in the critical zone;
   - no regression in recall on keyframes.
5. **Torch vs QNN.** Run both on the same 15 Hz sequences (F-68 notes their FOV filtering differs).

---

## 6. Other operating conditions

### 6.1 Latency and sensor synchronisation

| Item | Code | Effect | Status |
|---|---|---|---|
| Frame time = FC1 image timestamp; other streams nearest within ±50 ms, no interpolation | `MMD/:1322-1330`; `LDM/:82`; `SYN/:356-378` | Up to 50 ms offset between image and radar/odometry/label. At 30 m/s relative speed, 1.5 m. Label offset is training noise | code; size depends on stream rates (assumption) |
| Δt and relative pose from **odometry** timestamps, not image timestamps | `ROP/:121-131`; `ODL/:219-224` (one sample per frame, no interpolation) | The CV step uses the odometry spacing while the images are at camera spacing. At 15 Hz (67 ms) an odometry offset of ±10 ms is a 15% Δt error. Harmless at 0.5 s | hypothesis (odometry rate not in the repo) |
| Radar latency rule: drop points newer than −80 ms (Gen5) / −10 ms (Gen7); window [−0.6, 0] s | `ADEF/:78-79,93-96`; `RPV/:206-235` | At 15 Hz the freshest Gen5 radar data is older than one frame; radar and camera disagree by 80+ ms for moving targets (2.4 m at 30 m/s). Same rule offline (F-92) | code |
| Radar points carry `delta_t`, normalised to the window | `ADEF/:62-67,86` | Within-frame motion compensation is learned per point, rate-independent | code |
| Sequence runner camera time sync via radar PTP (optional) | `CDM/:49-50` | Deployment-like path has a sync correction the training data path does not | code; effect unknown |
| Lidar `delta_t` NaN (GT) | F-58 | Not a rate issue, but blocks within-sweep motion compensation | see F-58 |

**Latency budget (CAP-28):** no numeric budget is in the code (DC-R-09). Track-level latency = sensor latency + compute + birth confirmation. With the current tracker, confirmation is one frame. With R9 it is a configurable time window, which makes the latency explicit.

### 6.2 Variable frame spacing and hidden gaps

- Sequence continuity is defined by **frame index**, not time (`IT/:166`). The index enumerates the samples of the (thinned) target stream that exist in the dataset (`SYN/:320-321`). If a sample is missing at ingest (camera frame drop, thinning offset change), the next frame is still "consecutive". Δt silently doubles with no reset (code; frequency unknown).
- Frames rejected by the acceptor (missing labels or sensors) create index gaps. These **reset** the training sequence or **close** the evaluation sequence (`IT/:166-189`). Online there is no such gap logic: a dropped frame simply gives a larger Δt.
- Nothing checks Δt against an expected range (`ROP/:131-136` has no assertion). A Δt of 0 (repeated timestamp) or several seconds (resume after a stall) goes straight into CV propagation.
- **Remedy:** log Δt per frame (1.4). Clip or reset on Δt outside [0.03, 1.0] s (online). Train with drops (R4). Add a Δt sanity assertion in `ROP`.

### 6.3 Sequence start and reset

- **Training:** every 10th frame is a sequence start: state reset, 192/256 identical zero tokens at the ego origin (`SD/memory_manager.py:404-413`), Δt = 0, identity pose (`ROP/:59-87`), no cost bias while `max_track_id == -1` (F-29). So 10% of training frames are first frames and 20% have at most one step of memory (derivation). FP-4/D-4 in `07` describe the origin stacking.
- **Online:** a start happens at boot and wherever the runner flags a new sequence. After that the memory runs indefinitely. The model therefore spends almost all deployment time in a regime (mature memory, deep recurrence) that is a minority of training frames.
- **Remedy:** longer sequences (R5). Random "warm" starts from a cached memory state of the same recording. A first-frame suppression rule: no output from inactive memory slots at the origin.

### 6.4 GT offline: rate freedom and bidirectional context

- GT shares the head, memory and tracker (`04`, `07`), so every mechanism in section 2 applies to GT whenever its run rate differs from its training rate. Its training spacing is also set by the dataset (`GT/definitions.py:114-126`). The reference lidar runs at 10 Hz (`pointpillars_voxelizer.py:26`).
- GT has no causality or latency constraint. Options that online cannot use:
  1. **Run at the label rate it was trained at**, then densify by **interpolation with future context** (CAP-39). Gaps are filled with smoothed states flagged as interpolated.
  2. **Bidirectional passes:** forward + time-reversed inference with track fusion (DC-Q-04, P1-4B). The reversed pass needs reversed poses and Δt (Δt is positive by contract, `SD/fusion_head.py:1544`).
  3. **Multi-sweep and multi-frame inputs** (lidar `delta_t`, after F-58) instead of recurrence. This removes most of the recurrent-rate dependence.
  4. Train GT itself multi-rate (R2) if it must produce **10-15 Hz labels** for the online model's evaluation (section 5). Label rate ≥ online rate is a GT requirement (CAP-29 in `01`).
- GT offline evaluation is also at the dataset rate (`GT/model.py:337`). Long-horizon effects (OC-FP2) appear only over whole recordings and are not separated from rate effects.

---

## 7. Observing it in the workbench

| What | Where | Status |
|---|---|---|
| Δt per frame and sequence starts | frame meta, ego pose, timestamps (capture "minimal", `SD/head.py:721` TRACE) | capturable; needs a Δt histogram card |
| Score trajectory of a track over frames | **Tracking** tab (tracks × frames), per-track history | available; add a per-track score sparkline |
| Memory position before/after motion compensation | TRACE `memory_ref_points3d_before/after_motion_compensation` (`SD/fusion_head.py:1306-1319`) | capturable |
| FP triage "temporal carry-over" | FP/FN Investigation: hypothesis badge | available |
| Rate comparison | **Compare** tab, run A at 15 Hz vs run B at 2 Hz on the same keyframes | needs full-rate capture (R1 data) |
| Missing | Δt and track-age fields per memory slot; FP/h and ECE per rate on the Overview; radar inter-frame overlap per frame (planned sensor explorer) | to add |

---

## 8. Experiments (prioritised)

| # | Question | Setup | Metric | Acceptance / decision |
|---|---|---|---|---|
| E0 | What is the training Δt? | Histogram of `relative_ego_pose_timestamps_s` (1.4) for train, eval, calibration and sequence runner | modes, tail | Confirms 2 Hz (or reveals 0.25 Hz) and the hidden-gap rate |
| E1 | How large is the rate effect on FPs? | Same checkpoint, same recordings at 15 / 7.5 / 2 Hz; keyframe scoring (section 5) | FP/h, ECE, score-vs-age curve of FP tracks | Decide whether R1-R3 are P0 |
| E2 | Is it the recurrent memory? | 15 Hz with stopgap S1 (interleaved 2 Hz streams) vs plain 15 Hz | FP/h, IDSW/h | Same FP/h as 2 Hz → memory dynamics are the cause |
| E3 | Is it correlated radar input? | 15 Hz with radar accumulation window shrunk to the frame spacing vs default | FP/h in the radar-only sector | Large drop → OC-FP1 confirmed |
| E4 | Over-wide suppression? | Pairs of adjacent GT objects (< 5 m) where one is tracked; birth latency of the second | latency, miss rate at 2 vs 15 Hz | Longer at 15 Hz → OC-FN1 |
| E5 | Velocity at rate | Velocity error by rate, radar-supported vs camera-only, radial vs tangential | bias and std | Bias ≈ v(1 − 1/7.5) → pure differencing; std ×~2.4 → α-β surrogate |
| E6 | Remedies | Train R1+R2 (+R3) and compare at 15 Hz | all of section 5 | Section 5 acceptance |

---

## Corrections to other documents

| Document | Claim | Correction | Evidence |
|---|---|---|---|
| `01_levels_and_capabilities.md`, CAP-29 row | "Trained at ~2 Hz (subsampling 3)" | `subsampling_factor = 3` keeps every 3rd **sequence**; the ~2 Hz spacing comes from the dataset ingest (`target_frame_interval`), not from the iterator | `RT/:1000-1004`; `IT/:93,215-219`; `SEN/:1380-1402` |
| `docs/design_study/1v5r/README.md` §3.3 | "Sequence length / subsampling (train) 10 / 3" | Correct values, but "subsampling" is sequence-level; add that the frame spacing is not set in the config | same |
| `docs/design_study/queries_temporal/README.md` DC-Q-07 | "With Δt nearly constant at a fixed frame rate, conditioning on Δt brings little" | Holds only if training rate = run rate. With 2 Hz training and 15 Hz deployment, Δt conditioning (or rate-matched training) is a primary remedy | this document §2-4 |

## Candidate findings

IDs `OC-C<k>`, to be merged centrally into `docs/ground_truth/11_findings.md`.

| ID | Cat | Finding | Evidence | Status |
|---|---|---|---|---|
| F-100 (OC-C1) | ARCH | The network has no Δt, timestamp, track-age or miss-count input. Δt only multiplies the velocity in CV propagation, so every learned temporal prior implicitly assumes the training frame spacing | `SD/fusion_head.py:1555-1563,1320-1324`; `rel_odometry` used only at `:988,1087,1314` | Confirmed (code) |
| F-99 (OC-C2) | CFG/DOC | The training frame spacing is a dataset property (`target_frame_interval` at ingest) and is never set or checked in the training config. `subsampling_factor=3` is sequence-level, not a temporal stride | `SEN/:1380-1402`; `IT/:93,166,215-219`; `RT/:1004` | Confirmed (code) |
| F-101 (OC-C3) | EVAL | No configured KPI at the deployment rate: evaluation uses the same labelled frames as training. The only full-rate path is the QNN sequence runner (`every_n_frames=1`), whose metrics were not traced | `RT/:983-988`; `GT/model.py:337`; `CDM/:33`; `R1/:614,638-644` | Confirmed (config); runner KPIs unknown |
| F-102 (OC-C4) | ARCH/CFG | TrackIdManager counts misses in frames: `miss_tolerance=4` is 2.5 s at 2 Hz and 0.33 s at 15 Hz. The coast band [0.25, 0.35) is unbounded in time | `TIM/:76-100`; `TC/:421-423` | Confirmed (code) |
| F-103 (OC-C5) | ARCH | Sequence continuity is by frame index of the synchronised dataset stream, not by time. A sample missing at ingest doubles Δt without a reset, and nothing checks Δt | `IT/:166`; `SYN/:320-321`; `ROP/:131-136` | Confirmed mechanism; frequency unknown |
| F-104 (OC-C6) | ARCH | Δt and the relative pose use the matched **odometry** timestamps (nearest within ±50 ms, no interpolation), not the image timestamps. At 15 Hz the relative Δt error can be significant | `ROP/:121-131`; `ODL/:219-224`; `LDM/:82` | Hypothesis (odometry rate not in repo) |
| F-101 (OC-C7) | ARCH | Training covers at most 9 recurrent memory updates (10-frame sequences) and 10% first frames. At 15 Hz deployment every track older than 0.6 s runs at an untrained recurrence depth | `GT/model.py:337`; `RT/:983-988`; DC-T-14 | Confirmed (derivation) |
| F-105 (OC-C8) | ARCH | Consecutive-frame radar input overlap is 4-17% at 2 Hz and 83-89% at 15 Hz (0.6 s window, 6 cycles per sensor, Gen5 −80 ms). The independence the model learned at 2 Hz does not hold online → evidence over-counting | `ADEF/:78-79,94-95`; `RPV/:206-235` | Hypothesis (effect) |
| F-106 (OC-C9) | QNN | QNN calibration uses 5 consecutive frames per sequence from the training-rate dataset, i.e. memory statistics of young memory at 2 Hz, not of mature memory at 15 Hz | `RT/:236,983-988` | Hypothesis |
