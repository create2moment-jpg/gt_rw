# Design study summary: ranked opportunities for GT and 1v5r

**Scope.** This summary synthesises:
- the five design studies: `queries_temporal/` (DC-Q-01..13), `fusion_decoder/` (DC-F-01..17), `training/` (DC-T-01..18), `encoders/` (DC-E-01..16) and `1v5r/` (DC-R-01..11)
- the findings register `../ground_truth/11_findings.md` (F-01..F-97 with its Triage)
- the research roadmap `../research/ROADMAP.md` (P0-P4)
- the sensor ideas `../sensors/IDEAS.md` (I-01..I-32)
- the GT deep dives `../ground_truth/deep_dives/` (DD-04 maths, DD-06 temporal dynamics)

**How to read it.**
- **Every expected effect is a hypothesis.** No experiment has been run; there is no trained GT checkpoint in the workspace (roadmap blocker B2) and no real capture yet (B1). Rankings are judgements on the mechanism, in the same sense as the Triage in `11_findings.md`.
- **Order of rows:** the north star is the best possible ground truth (`../../roadmap/README.md`). Rows are ranked by expected GT value per unit effort, with "verify first" items on top. 1v5r applicability is the secondary column; §3.2 gives the 1v5r order.
- **Descriptions** live behind the DC/F/P/I ids; this page adds only the cross-study view.

**Aliases** as in `../../AGENTS.md`: `SD/`, `GT/`, `TC/`, `S1/` (= `MM/configs/model/sparse_detection_temporal_1v5r/model.py`), `R1/` (= `MM/configs/model/release_temporal_1v5r/model.py`).

**Evidence added after the first draft (2026-11-29):**
- **GT frame spacing is likely ≈0.467 s (2.14 Hz).** The evidence is `target_frame_interval=14` on a 30 Hz camera in the local test recording (DD-06 candidate DD06-C1), so every temporal number at 0.05-0.1 s in the studies must be read at ~0.5 s. The 1v5r training rate is also ~2 Hz, set by the dataset rather than any config (`../../scenario_study/02_operating_conditions.md` §1). One-minute check: a histogram of `relative_ego_pose_timestamps_s`.
- **Uncertainty weighting cancels constant factors on a subloss once its log-sigma adapts** (DD-04 candidate DD04-C2). So F-02 (DN class factor) and F-36 (post-UW weight normalisation) probably matter mainly early in training (about the first 760 steps for F-02) and through gradient clipping. They matter less than their write-ups suggest; OPP-06 has been re-ranked accordingly.

---

## 1. Executive summary

### 1.1 GT (offline, lidar + 5 cameras): five insights

1. **Two runtime checks can invalidate everything else.** Both take minutes on the model machine. If either holds, today's GT metrics describe a crippled model and this ranking must be redone after the fix.
   - **F-58:** Loomy lidar `delta_t` is NaN, and both voxelizers drop points with any NaN channel. If this holds at runtime, the GT lidar branch is empty. Check: `gtdebug_capture.check_lidar_nan`.
   - **F-94:** the camera initialisation is `None` unless an AzureML environment variable is set. GT cameras may then train from scratch, or from a ReLU6 checkpoint loaded into a ReLU network. Check: print `weight_init_*` in the job environment.
2. **GT is built like an online detector and does not use its offline freedom.**
   - **How it is built:** causal, one frame of memory (`memory_num_frames=1` for ONNX, DC-Q-08), one sampling point (DC-F-05), top-256 memory (DC-Q-05), single-sweep lidar (DC-E-09) and YOLOv4-tiny cameras (DC-E-01).
   - **Largest levers: future context and compute.** Offline association and track-level smoothing (P1-4A, I-12, DC-Q-04/09); past + future multi-sweep lidar (DC-E-09, I-10); a foundation camera backbone (DC-E-01/04); TTA and ensembling (P2-8). The first and last need no retraining.
3. **The head's localisation path is weak by construction, and the weaknesses compound.**
   - **The four weaknesses:** static learned anchors with a ±10 m residual (DC-Q-01); every layer samples at the initial point (F-13, DC-F-12); one unweighted sample per map (F-12, DC-F-05/06); cameras that cannot see the point still add `ReLU6(calib_embed)` (F-10, DC-F-02).
   - **Fix order:** validity mask → iterative refinement → multi-point weighted sampling (after F-16/F-79) → lidar heatmap queries. Most of this transfers to 1v5r.
4. **Encoder compute is misallocated.**
   - **Lidar:** the UNet costs about 1.4 TMAC per frame. About 1.07 TMAC of that sits in strides 1-4 over mostly empty 0.125 m cells, and about 0.14 TMAC in a stride-2 level that nothing reads (F-17; DD-05).
   - **Cameras:** about 0.37 TMAC including the BiFPN, with a light backbone, no 2D supervision (focal heads off, DC-T-11) and a 64-channel bottleneck at one level (DC-E-02).
   - **Recommendation:** move compute from empty lidar cells to multi-sweep input and the camera branch (DC-E-06/08).
5. **Supervision and tracking carry many small, silent miscalibrations.**
   - **The list:** F-02, F-49, F-23, F-21, F-04, F-27, F-85 on the supervision side; implicit track death when a track leaves the top-256 (F-32); identity is never supervised (DC-Q-10, P1-5).
   - **Combined effect:** unknown. UW absorbs constant factors (DD04-C2), so the *structural* bugs (F-49 wrong targets, F-23 missing masks, F-85 hidden FPs, F-32 eviction) matter more than the *scale* bugs (F-02, F-36).
   - **Cheapest way to learn how much they matter:** one "correctness bundle" retrain, with UW log-sigma and grad-norm logging.

### 1.2 1v5r (online, FC1 + 5 radars, QNN): five insights

1. **The radar-dropout training path is broken in coupled ways.**
   - **F-56:** the skip guard never fires at B ≥ 2.
   - **F-62:** the radar-head loss is unmasked on dropped samples. (It respects `valid_frame`; only the dropout mask is missing.)
   - **F-64:** out-of-FOV GT is deleted, not ignored, while memory still carries those tracks.
   - **F-65:** the 11-step steady dropout is misaligned with 10-frame sequences.

   The fixes are small, training-only and export-neutral.
2. **The outputs are not one consistent set.**
   - **Box counts:** decode 256 but memory 192, so up to 64 IDs per frame flicker (F-61). Savers and publishers keep 100 while QNN and the metric see 256 (F-67).
   - **Evaluation:** masks differ between torch and QNN (F-68). A radar list omits `MRR_FRONT` (F-69). The FOV constants disagree (F-73).
   - **Order:** fix the measurement first, then align decode k with the memory size (DC-R-04).
3. **With one camera the out-of-view leak is systematic.**
   - **The leak:** every rear or side query receives `ReLU6(calib_embed)` from FC1 (F-10, DC-R-05). That covers about 69% of the azimuth and about 39% of the BEV area.
   - **Radar constants:** dropped or out-of-range radar becomes a learned constant (F-63).
   - **Fix:** a validity mask costs one Mul per layer, is QNN-friendly, and is the cheapest form of sensor weighting.
4. **The 2 Hz training vs 15 Hz inference mismatch is the largest unmeasured risk** (`../../scenario_study/02_operating_conditions.md`).
   - **No time input:** Δt is not a network input.
   - **Per-frame tracking:** track management counts frames.
   - **Over-counted evidence:** consecutive 15 Hz frames share 83-89% of their radar points, so evidence is over-counted and confident FPs become likely.
   - **Measured at the wrong rate:** all configured KPIs are at the training rate.
   - **Remedies:** multi-rate training, Δt/age-conditioned memory, a tracker in seconds, and evaluation at the deployment rate.
5. **The largest runtime-free lever is distillation from GT** (DC-R §5.2 O1, DC-E-14). It needs a good GT teacher, preferably with radar (`_5v5r1l`, O6), so every GT improvement pays twice. Next come radar input hygiene (100k truncation F-59, z normalisation F-97, unloaded SNR/quality F-60) and the latency budget (the FFN is 2048 = 8×C, about 63% of decoder MACs, F-81; FC1 is sampled at stride 32 although the neck computes stride 16).

---

## 2. Ranked opportunity table

**Column key:**
- **Affects:** GT, 1v5r or both.
- **GT impact:** High / Med / Low; always a hypothesis.
- **1v5r:** exportable or not, and the latency cost.
- **Effort:** S ≤ 1 week, M 1-4 weeks, L > 1 month, including one retrain where needed.

A real-model capture (B1) and a GT checkpoint (B2) are prerequisites for every measured experiment.

| Rank | ID | Opportunity | Sources | Affects | GT impact (hypothesis) | 1v5r applicability | Effort | Prerequisites | First experiment |
|---|---|---|---|---|---|---|---|---|---|
| 1 | OPP-01 | **Confirm and fix lidar NaN `delta_t`**: fill 0.0 in the Loomy loader, or build the validity mask on xyz + intensity | F-58, F-93, I-01, DC-E-09 | GT | **High if confirmed**: lidar would contribute nothing today | n/a | S (+ retrain) | none | `gtdebug_capture.check_lidar_nan --frames 5` |
| 2 | OPP-02 | **Camera init audit**: explicit `weight_init_*`; match the activation (ReLU vs ReLU6) or re-init | F-94, DC-E-04 | GT | **High if GT trains from scratch** | Check that the 1v5r init is the intended one | S | none | Print `weight_init_*` in the job env; composed config |
| 3 | OPP-03 | **Measurement correctness**: GT filter (P0-6), one matching distance (F-54), per-detection TP/FP via the workbench (F-55), never judge on LOCAL runs (F-33), **frame-rate check** (DD06-C1) | F-25, F-26, F-54, F-55, F-33, P0-6 | both | **Med (enabler)** | Same code; 1v5r adds OPP-27 | S | none | Ghost-filter count at eval; re-score with both distances; Δt histogram |
| 4 | OPP-04 | **Stop implicit track death**: `prioritise_tracks=True` at inference first, then trained; for GT, sweep TR 256 → 384/512 | F-32, F-66, P0-5, DC-Q-05, I-06, H-10 | both | **High for tracking** | Config; prioritisation is free; larger TR costs N² attention | S / M | Handle F-66 (decoded ≠ memory) | Termination breakdown on a captured sequence; HOTA/AssA with the flag |
| 5 | OPP-05 | **Offline association and track refinement**: Hungarian with token-ID prior, long coasting, RTS smoother, rigid size per track, duplicate filter | P1-4A, DC-Q-04, DC-Q-09, DC-T-18, I-12, H-7 | GT | **High**: size and yaw consistency, recall through occlusions; no retraining. Especially valuable at ~2 Hz spacing (DD-06) | Not exportable; feeds OPP-29 | M | OPP-03 | Size std per track, yaw flips, IDF1, label acceptance on `alliance_manual_labels` |
| 6 | OPP-06 | **DN and loss correctness bundle**: F-49 (`motion_masks &= positive`), F-23 (DN masks), F-21 (focal params), F-24 (ignore-mask padding), F-02 (DN factor) | F-49, F-23, F-21, F-24, F-02, P0-1, P0-7, P0-8, DC-T-04, DC-T-09 | both | **Med**: F-49/F-23 fix wrong or unmasked targets. The F-02 scale fix matters mostly early, because UW absorbs constant factors (DD04-C2) | Training-only, export-neutral | S (1 retrain) | Log UW log-sigmas | Bundle retrain vs baseline; ablate F-49 alone |
| 7 | OPP-07 | **Optimiser hygiene**: rebuild LR schedule (F-04); no-decay groups (F-27); EMA; log grad norm before clip | F-04, F-27, F-83, P0-4, DC-T-16, DC-T-17 | GT | **Med-Low** | Training-only; logs settle F-83 | S | none | Bundle with OPP-06 |
| 8 | OPP-08 | **Validity-mask sensor samples after embedding** (camera invalid/out of image; dropped or out-of-range radar) | F-10, F-63, P0-3, DC-F-02, DC-F-17, DC-R-05, DC-R-08, I-22 | both | **Med**: removes a constant bias at FOV borders and in degraded modes | **Exportable, one Mul per layer**; 1v5r benefits more | S + retrain | none | FP/FN vs number of cameras seeing the box; Sampling Microscope |
| 9 | OPP-09 | **Iterative reference refinement** (detached centre of layer l becomes the reference of layer l+1); revisit the ±10 m clip | F-13, P1-2, DC-F-12 | both | **Med-High**: lower mATE, especially for objects far from any learned anchor | Exportable, small latency | S-M | OPP-08 first, for attribution | Per-layer error curve; mATE per range bin |
| 10 | OPP-10 | **Multi-sweep lidar, past + future** (signed `delta_t`), plus deskew if not done upstream | DC-E-09, I-10, I-24, F-93, P1-4 | GT | **High**: far and occluded recall, velocity; also fixes cross-traffic smear (SC-02) | n/a | M | OPP-01; widen the F-93 normalisation; raise the point cap | X-E1: sweeps {1, 5+0, 5+5}; recall at 120-200 m |
| 11 | OPP-11 | **Data-dependent lidar queries** (BEV heatmap top-K) | P1-1, DC-Q-01, DC-Q-03, DC-R §5.1 G2, I-32 | GT | **High**: recall of far and small objects | 1v5r already has radar queries | M | OPP-01 | Recall by distance; VRU AP vs query count |
| 12 | OPP-12 | **Foundation camera backbone** (DINOv3 ConvNeXt), two levels per camera at 128-256 ch | DC-E-01..04, DC-E-16, P3, owner's ConvNeXt study | GT (1v5r teacher) | **High where cameras dominate** (> 120 m, few lidar points) | QNN risk; use as **teacher** (OPP-29) | L | OPP-02 (fair baseline) | X-E2 strata: AP > 120 m, FN with few lidar points |
| 13 | OPP-13 | **Enable camera focal heads in GT** | DC-T-11 | GT | **Med**: dense gradient for the camera backbone | Already on in 1v5r | S | OPP-02 | X-E3: per-class PR-AUC > 80 m |
| 14 | OPP-14 | **Multi-point keypoint sampling with learned weights** (P = 4-8) | F-12, F-16, F-79, P1-3, DC-F-05, DC-F-06, I-22 | both | **Med-High**: size and yaw for large vehicles; sensor reliability | 1v5r: P = 2 with ReLU6 gating, paid for by FFN 1024 (F-81) | M | Fix F-16, F-79; OPP-08/09 first | mASE/mAOE per class; large-vehicle length bias |
| 15 | OPP-15 | **Quality-aware classification** (varifocal with the existing centerness target) | DC-T-06, DC-F-15, P2-1, F-22, F-78 | both | **Med**: calibrated scores for GT acceptance and track birth | Training-only | S | — | ECE; F1 at the working point; HOTA |
| 16 | OPP-16 | **Contrastive DN**: ring negatives, BEV-only threshold, size/yaw noise, two scales; adapt the negative ring for pedestrians (DD04-C4) | DC-T-09, F-30, P2-3, DC-Q-13 | both | **Med** | Training-only | S-M | OPP-06 | Duplicate rate; mASE/mAOE; VRU recall |
| 17 | OPP-17 | **Track rule tuning and hygiene**: replayed threshold sweep, duplicate gating at birth, ID handover from eviction, `is_first_frame` from the sequence index, learned empty-slot state | DC-Q-09, DC-Q-12, I-05, I-11, H-8, H-9, F-29, F-45 | both | **Med** | Mostly post-processing, exportable | S | Captured scores; OPP-04 | Grid search on HOTA; duplicate-ID events; frame-0 FPs near ego |
| 18 | OPP-18 | **Memory propagation and memory-query hygiene**: CTRA with the predicted acceleration/yaw rate; clamp memory positions (F-14); memory type embedding (F-46); MLN conditioned on ego motion and **Δt** | F-77, F-46, F-14, I-04, H-1, DC-Q-02, DC-Q-06, DC-Q-07, SC-01, SC-03 | both | **Med**: matters more at ~2 Hz spacing (DD-06) | **Exportable**, negligible latency; the Δt input addresses the rate mismatch (OC §4) | S-M | — | Propagated-anchor error by \|ω\| and \|a\| bins; AssA in turns |
| 19 | OPP-19 | **Consumer-specific ignore tolerance** (GT ≈ 0.03 r) | F-85, DC-T-02 | GT | **Med**: far-range FPs are hidden from the loss today (±28.8 m at 192 m) | Config | S | — | FP rate > 100 m inside vs outside ignore windows |
| 20 | OPP-20 | **Label-noise handling**: manual-only finetune, per-box auto-label confidence, observability strata; **remove or ignore low-support static auto-labels** (SC-04: ghost list mostly static cars at ~87 m with ~2.6 lidar points) | DC-T-15, P2-7, I-21, SC-04 | GT | **Med** | Strata help 1v5r eval | S-M | OPP-03 | Label acceptance on manual labels, 3 seeds |
| 21 | OPP-21 | **TTA and checkpoint/model ensembling** | P2-8, P4 | GT | **Med** | Not exportable | S-M | Merge step with OPP-05 | Recall at fixed precision |
| 22 | OPP-22 | **Identity-aware assignment** (bias only on active slots, TALA, temporal DN) | P1-5, DC-Q-10, DC-T-04, DC-Q-13 | both | **Med** | Training-only | M | GT IDs threaded to the loss | ID switches; AssA/IDF1 |
| 23 | OPP-23 | **Temporal training depth** (k-frame TBPTT; torch-only `memory_num_frames > 1` for GT) | DC-T-14, DC-Q-11, DC-Q-08, F-28, F-20, P1-4C | GT first | **Med** | `memory_num_frames > 1` breaks ONNX today | M | OPP-04/05 first | AssA, recovery after occlusion |
| 24 | OPP-24 | **One-to-many / group assignment** (training only) | DC-T-03, P2-4 | both | **Med** | Training-only | M | — | Recall and convergence at matched budget |
| 25 | OPP-25 | **Lidar encoder restructuring**: stop the UNet at stride 4, narrow embedder, fix MAPE (F-86), then a height-aware or sparse backbone; split checkpoint segments (DD05-C4) | F-17, F-86, F-88, DC-E-06..08, DC-E-10, DC-F-07, DC-R-02 | GT | **Low** (cleanups) / **Med-High** (height-aware backbone) | — | S / L | Pillar occupancy (Sensors S1) | X-E5, X-E6; step time and memory |
| 26 | OPP-26 | **Uncertainty and existence** (covariance head with NIS calibration; P_D-aware existence instead of 0.35/0.25/4) | P2-2, I-26, I-11, H-2, H-4, DC-F-14 | GT (1v5r downstream) | **Med** | Covariance head is exportable | M-L | OPP-15 | Reliability diagram; NIS histogram |
| 27 | OPP-27 | **1v5r output and eval consistency**: decode k = TR (192); one k everywhere; `MRR_FRONT`; `RadarDropoutInfo` on the QNN metric path; one FOV constant; camera visibility defined once | F-61, F-67, F-01, F-68, F-69, F-73, F-70, F-71, DC-R-04, DC-R-07, DC-R-11, DC-T-18, P0-2 | 1v5r (GT F-01) | **Low-Med for GT**: run a saturation study before 256 → 300 | **Config, exportable** | S | Gen7 IDs in `data_formats` | Decoded-not-in-memory count; frames where the 256th score is > 0.3 |
| 28 | OPP-28 | **1v5r radar-dropout bundle**: F-56, F-62 (dropout mask), F-64 (ignore not delete), F-65, F-57; make dropout realistic (real outages remove points before the encoder) | F-56, F-62, F-64, F-65, F-57, DC-Q-03, DC-T-01, DC-T-12, DC-T-13, DC-R-03, DC-R-06, DC-F-17, SC-07 | 1v5r (F-65/F-57 also GT) | **Low for GT default** | **Training-only, export-neutral** | S | none | Out-of-FOV track survival in a simulated outage; aux AP; FP rate |
| 29 | OPP-29 | **Distil GT into 1v5r** (boxes and scores at a higher rate, camera feature KD, lidar-to-radar BEV KD) | DC-R §5.2 O1/O6, DC-E-14, DC-R-04 | 1v5r | n/a (each GT gain pays twice) | **No runtime cost** | M-L | Strong GT teacher, preferably `_5v5r1l`; OPP-05 | X-E10 |
| 30 | OPP-30 | **1v5r camera stride 16**, paid for with FFN 2048 → 1024 | DC-E-02, F-81, DC-F-09 | 1v5r | n/a | Exportable | S-M | HTP profile; F-75 | X-E9: FC1-sector AP for VRU 40-120 m vs latency |
| 31 | OPP-31 | **Radar input hygiene and enrichment** (truncation, z normalisation, ego-Doppler audit, SNR/quality, line-of-sight/sensor-id, de-smearing; > 50 m/s drop SC02-C1) | F-59, F-97, F-60, F-90, F-91, I-02, I-03, I-07, I-08, I-09, I-17, I-18, DC-E-11, DC-R-01 | 1v5r (GT `_5v5r1l`) | **Low for GT default** | Feature changes alter the QNN buffer contract | S-M | SNR in the product interface? | Frames over the cap; z histograms; X-E11 |
| 32 | OPP-32 | **Offline radar window for GT `_5v5r1l`** (latency 0, symmetric window, radar head on) | F-92, DC-E-13, DC-E-12, DC-R §5.1 | GT `_5v5r1l` | **Low-Med** | Not for 1v5r | S | OPP-01; teacher decision | X-E12 |
| 33 | OPP-33 | **Robustness and rate augmentation**: per-radar/per-camera dropout, calibration and time-offset perturbation, weather simulation; **multi-rate / random-stride sequence sampling** (OC §4) | I-16, I-27, I-29, I-19, DC-T-13, DC-R-07, P3, `scenario_study/02` | both | **Low-Med for GT** | Training-only; **multi-rate is the main remedy for the 15 Hz FP risk** | S-M | OPP-28 | Sensor-subset eval variants; FP/h at 15 Hz |
| 34 | OPP-34 | **Training efficiency and normalisation hygiene**: FFN BN → LN or masked (F-18); configurable checkpointing (F-40, F-50); broadcast the mask (F-76); remove host syncs (F-84); sparse ReduceConv (DD05-C1) | F-18, F-40, F-50, F-76, F-84, F-17, F-48, DC-F-09, DC-F-10, P2-5 | both | **Low directly**; frees memory and time for OPP-10/12/23 | 1v5r: keep BN but mask its stats | S | none | Step time and peak memory |

### 2.1 Tracked but not ranked

| Item | Sources | Why not ranked |
|---|---|---|
| Exact deformed-cylinder TV projection; the z > 0.5 validity cone on wide TV views | F-11, DC-F-04, P2-6, DD02-C2, DD03-C7 | Measure the pixel error first (B4: TV calibration) |
| Rolling-shutter row timing; time-aligned per-sensor sampling (OOSM); radar evidence ≥ 80 ms old, never predicted forward | I-31, I-15, H-3, SC02-C3 | Needs timing data; 1v5r priority may rise after OPP-28/31 |
| Ghost tag features, synthetic mirror ghosts, Doppler-consistency loss | I-25, I-14, SC-04 | 1v5r research bets after OPP-31 |
| Camera-lidar BEV fusion stream; lidar-depth camera BEV | P3, DC-F-01, DC-E-05, DC-E-15 | Lower priority than OPP-12/25 |
| More decoder layers; DyT; decoupled attention | DC-F-11, DC-F-08, DC-Q-13 | Ablate after OPP-09 |
| Token halting | DC-F-16, F-82 | Saves no compute as implemented |
| Open-vocabulary, SSL pretraining, active-learning loop | P4, DC-E-04, DC-E-09 | Long term |
| Ego crop, height-above-ground, visibility ray casting, L-shape QA | I-20, I-23, I-28, I-30 | After OPP-01/10; I-30 pairs with OPP-05 |

---

## 3. Recommended sequence

### 3.1 GT (offline)

**Week 1 checks.** These are runtime confirmations with no retraining; each can reorder the list.

| Check | Settles | How |
|---|---|---|
| F-58 lidar NaN | OPP-01 and every lidar-based ranking | `gtdebug_capture.check_lidar_nan` (no checkpoint or GPU) |
| F-94 camera init | OPP-02, OPP-12 baseline | `weight_init_*` in the job env / composed config |
| Frame spacing (DD06-C1) | All temporal numbers | Histogram of `relative_ego_pose_timestamps_s` over 200 batches |
| Capture validation V1-V3, V5 | Trust in workbench numbers | `DEBUGGER_DESIGN.md` §10 (B1) |
| F-32 eviction share | OPP-04 | Track terminations: explicit vs eviction |
| Top-k saturation (F-01) | OPP-27 | Frames where the 256th score is > 0.3 |
| F-85 ignore windows | OPP-19 | FP > 100 m inside vs outside ignore windows |
| UW log-sigmas, grad norm | How much OPP-06/07 can give (DD04-C2) | Existing logs |
| Pillar occupancy; DLE 80k cap | OPP-25 | Sensors explorer S1 |
| First-frame stacks; duplicate rate | OPP-17 | Frame-0 FPs within 10 m; duplicate pairs |
| Same-protocol baseline for the owner's ConvNeXt Stage 0 | OPP-12 | Owner's eval |

**Quick wins:**
1. Fix OPP-01 and OPP-02 if they are confirmed.
2. OPP-04 at inference, plus the OPP-17 replay sweep.
3. OPP-05 offline association and RTS smoothing, in `experiments/` (no reference change).
4. OPP-13 and OPP-19 (config only).
5. One correctness-bundle retrain: OPP-06 + OPP-07 + OPP-03 + OPP-34.

**Core improvements**, one ablation each and in this order:
1. OPP-08
2. OPP-09
3. OPP-10
4. OPP-11
5. OPP-15 + OPP-16
6. OPP-14
7. OPP-18
8. OPP-21
9. OPP-20

**Research bets:**
- OPP-12 (foundation camera)
- OPP-25 (height-aware lidar)
- SSL pretraining
- bidirectional inference (P1-4B)
- OPP-23, OPP-22, OPP-24, OPP-26
- consensus labelling (P4)

### 3.2 1v5r (online)

**Week 1 checks:**

| Check | Settles | How |
|---|---|---|
| Training and deployment frame rate | Size of the 15 Hz FP risk | Δt histogram (train); sequence runner (deployment) |
| Gen7 radar IDs | F-69 | External `data_formats` |
| Quantisation override matching | F-75, DC-R-08 | Convert step with key validation |
| HTP profile | OPP-30, OPP-14 (P = 2) | QNN profile |
| One-frame IDs (F-61) | OPP-27 | Decoded-not-in-memory count |
| Radar frames > 100k; SNR availability | OPP-31 | Raw counts; interface spec |
| Grad norm under weight 42 | F-83 | Training logs |

**Quick wins:**
1. OPP-27 (decode k = 192, one k, F-69, F-68, F-73).
2. OPP-28 radar-dropout bundle.
3. OPP-08 validity mask.
4. Low-probability random radar dropout (OPP-33).
5. Radar truncation and z normalisation (OPP-31 hygiene).

**Core improvements:**
1. **Evaluate at the deployment rate and add multi-rate training** (OPP-33 rate part, OC §4-5).
2. OPP-18 Δt-conditioned MLN and CTRA.
3. OPP-30 FC1 stride 16 with FFN 1024.
4. OPP-15 + OPP-16.
5. OPP-17 duplicate guard.
6. Anchor-grid initialisation, plus radar queries K 32 → 64 with ROI content.
7. OPP-09.

**Research bets:**
- OPP-29 distillation
- OPP-31 enrichment
- OPP-14 weighted aggregation with `avoid_softmax`
- Doppler-consistency loss and ghost features
- time-aligned sampling
- QNN-friendly backbone search

---

## 4. Conflicts between studies and resolutions

| # | Topic | Recommendation A | Recommendation B | Resolution |
|---|---|---|---|---|
| C-1 | Implicit track death | `prioritise_tracks=True` (P0-5, DC-Q-05, I-06) | F-66: it breaks decoded = memory and bypasses `reorder_topk`; ghosts may persist | **GT:** grow TR first and associate offline (OPP-05); use the flag only as a measured arm. **1v5r:** prioritisation is the tool |
| C-2 | 1v5r decode k vs memory | TR = k = 256 | k = 192 for latency | **k = 192** unless the saturation count shows ranks 193-256 carry real TPs |
| C-3 | Out-of-view leak | Hard validity mask | Learned per-sensor weights | Mask first; weighted path later (after F-16/F-79). The mask stays as a prior |
| C-4 | 1v5r budget | P = 2 sampling (paid for by FFN 1024) | FC1 stride 16 | HTP profile first, then **stride 16**, then P = 2 |
| C-5 | Dropout GT handling | Filter GT to the visible FOV (DC-R-06) | Deleting creates hard negatives (F-64) | Filter in **ignore form** in both consumers |
| C-6 | F-02 DN factor | Forward the factor | UW may absorb it (DC-T-10, **DD04-C2 derivation**) | Log the sigmas; fix inside the bundle; treat a UW restructure as a separate ablation |
| C-7 | Source of temporal gains | BPTT, more memory frames | Offline association, smoothing | **Post-processing first** |
| C-8 | Lidar resolution | Coarser pillars to save compute | Small-object resolution | Decide from VRU AP vs pillar size; do no-output-change cleanups first |
| C-9 | Calibration route | Quality head | Varifocal | **Varifocal first** |
| C-10 | FFN normalisation | LN (GT) | Keep BN for QNN folding (1v5r) | Per consumer; mask BN statistics in 1v5r |
| C-11 | GT radar | Enable radar head in `_5v5r1l` | Low value for GT (lidar dominates) | Tie the decision to OPP-29 (teacher) |
| C-12 | GT decode size | Raise to 300 | Saturation study first | Study first; if raised, raise TR with it |
| C-13 | Camera upgrade | Foundation backbone | Init may be wrong (F-94) | **OPP-02 before OPP-12**; compare against a correctly initialised YOLO with focal heads |
| C-14 | Δt in propagation (new) | Geometry is rate-correct (Δt multiplies velocity) | Learned behaviour is not rate-correct (OC §2) | Keep geometric propagation; add a Δt input (MLN) and multi-rate training; evaluate at the deployment rate |

---

## 5. What cannot be decided without data or experiments

| Question | Why it matters | What decides it |
|---|---|---|
| Does F-58 hold at runtime? | The whole GT ranking | Check script; a good lidar-only run would be counter-evidence |
| Which camera init do GT jobs use (F-94)? | OPP-12/13 baseline | Job env and logs |
| **Actual frame spacing of the training data** (GT ~0.467 s? 1v5r ~0.5 s? any 0.25 Hz data?) | All temporal reasoning; the 15 Hz FP risk | Δt histogram over training batches |
| Deployment rate of 1v5r and its FP/h | OPP-33/18 priority | Sequence runner on full-rate recordings |
| Eviction frequency (F-32), top-256 saturation (F-01) | OPP-04, OPP-27 | Captured dense sequences |
| Whether UW absorbs F-02/F-36 | OPP-06 size | Log-sigma trajectories (DD04-C2 predicts yes) |
| Size of the F-10/F-63 bias and its link to FOV-border FPs | OPP-08 | Sampled-feature norms vs visibility |
| Far-range FP effect of F-85 | OPP-19 | FP inside vs outside ignore windows |
| Pillar occupancy; DLE 80k and radar 100k caps | OPP-25, OPP-31 | Sensors explorer |
| Upstream multi-sweep or deskew? | OPP-10 scope | Dataset build code |
| MAPE intent (F-86) | OPP-25 | FastPillars paper; X-E6 |
| TV image calibration (B4) | F-11, OPP-12 memory | Data inspection |
| QNN latency (grid_sample vs MatMul) and budget (DC-R-09) | OPP-14/30 | HTP profile |
| Quantisation override matching (F-75); Resize (F-74) | 1v5r accuracy and latency | Exported graph |
| SNR/quality in the product radar interface | OPP-31 | Interface spec |
| Gen7 radar IDs | F-69 | `data_formats` |
| Auto-label ID noise | OPP-22 | ID consistency, auto vs manual |
| Owner's ConvNeXt baseline, exported width and levels | OPP-12 | Owner's eval |
| Every expected effect in §2 | All rankings | Protocol in `../research/ROADMAP.md` |

---

## 6. Links
- **Decision records:** [`queries_temporal/`](queries_temporal/README.md), [`fusion_decoder/`](fusion_decoder/README.md), [`training/`](training/README.md), [`encoders/`](encoders/README.md), [`1v5r/`](1v5r/README.md)
- **Findings and triage:** [`../ground_truth/11_findings.md`](../ground_truth/11_findings.md)
- **Deep dives:** [`../ground_truth/deep_dives/`](../ground_truth/deep_dives/README.md). DD-08 maps every mechanism to a workbench signature.
- **Online 1v5r docs:** [`../online_1v5r/`](../online_1v5r/00_DOCUMENTATION_PLAN.md)
- **Scenario study:** [`../../scenario_study/`](../../scenario_study/README.md), in particular `02_operating_conditions.md`
- **Roadmap and ideas:** [`../research/ROADMAP.md`](../research/ROADMAP.md), [`../sensors/IDEAS.md`](../sensors/IDEAS.md)
- **Index:** [`../KNOWLEDGE_INDEX.md`](../KNOWLEDGE_INDEX.md)
