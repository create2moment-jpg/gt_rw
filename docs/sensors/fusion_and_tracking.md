# Fusion and tracking: classical methods vs the model's query tracking, and hybrid ideas

Aliases: see `README.md`. Model facts come from `../ground_truth/04_query_lifecycle.md` and `../ground_truth/07_inference_and_tracking.md` (both code-cited); new code reads are cited inline. **(inference)** = not verified.

---

## 1. Classical sensor fusion

### 1.1 Fusion levels

| Level | Classical form | Strengths | Weaknesses | In this model |
|---|---|---|---|---|
| **Early (raw/low-level)** | Fuse raw or detection-level data before object formation: projected point clouds, occupancy grids from all sensors, measurement-level fusion in one tracker (Munz et al. 2010) | Uses all information; weak evidence from several sensors adds up | Needs precise calibration and synchronisation; sensor-specific noise models; high bandwidth | Partly: radar/lidar points become BEV maps per sensor, so no cross-sensor raw fusion |
| **Mid (feature)** | Fuse features in a common frame (BEV) or per object (ROI) | Learnable, robust to small misalignment | Hard to interpret; the reliability of each sensor is implicit | **Yes:** each query samples one 3-D point in all maps, and the samples are **summed with fixed weights** (`compute_weights=False`, `../ground_truth/05_feature_extraction_and_sampling.md` §6) |
| **Late (object / track-to-track)** | Each sensor has its own tracker; object lists are fused (Aeberhard 2017) | Modular, supplier-friendly, explicit uncertainty | Information loss; correlated errors (common process noise) | No (only through the radar-query proposals in 1v5r, which inject radar heatmap detections as queries, `SD/head.py:241-305`) |

The model is a **centralised mid-level fusion with an integrated tracker**: the decoder is both the fusion and the measurement update, and memory queries are the tracks.

### 1.2 Track-to-track fusion and correlated errors
If two sensor-level tracks share process noise, their errors are correlated, and naive fusion (as if they were independent) is overconfident. Classical remedies:
- the Bar-Shalom-Campo fusion with cross-covariance (Bar-Shalom and Campo 1986);
- information-matrix fusion;
- **covariance intersection** when the correlation is unknown (Julier and Uhlmann 1997): $P^{-1} = \omega P_1^{-1} + (1-\omega) P_2^{-1}$.

**Relevance here.**
- When combining model outputs with other sources (classical radar tracker objects, map priors, or several models in GT ensembling), use CI or learned weights, not plain averaging of confident outputs.
- The fixed sum of sensor samples is the opposite of CI: it ignores reliability. Learned per-map weights (`compute_weights=True`, currently unused) are the analogue of reliability weighting.

### 1.3 Sensor reliability and existence fusion
Classical fusion keeps **per-sensor detection probabilities** P_D(x) (FOV, range, occlusion, weather) and **existence probabilities**, and combines evidence with Dempster-Shafer or Bayesian existence updates (Munz et al. 2010; Aeberhard 2017). A missing detection reduces existence only if the sensor *should* have seen the object (P_D high).

**Relevance.** The model has no explicit P_D. Out-of-view camera samples even inject a bias (F-10). Hybrid idea H-6 (section 4).

### 1.4 Time alignment and out-of-sequence measurements (OOSM)
- **Classical rule:** predict every track to the measurement time before the update.
- Measurements that arrive late (radar latency, slow pipelines) are OOSM. The exact solutions retrodict the track to the measurement time and update (Bar-Shalom 2002, the "A1" algorithm); approximations re-process a buffer.
- Every sensor has a different time: lidar points over 100 ms, radar scans at delta_t ∈ [-0.6, -0.08] s (Gen5), and camera exposure.

**In the model.**
- All sensors are sampled at **one** 3-D point per query, so the model implicitly assumes all evidence describes the object at the same instant.
- Radar `delta_t` is a point feature, so the network can learn the relationship, but sampling happens at the current position. The trail of older radar points lies behind it.

Hybrid idea H-3: time-aligned sampling, x_s = x - v·Δt_s per sensor or per radar scan.

---

## 2. Classical tracking

### 2.1 Filters
| Filter | Idea | Use |
|---|---|---|
| Kalman filter (Kalman 1960) | Linear-Gaussian prediction/update with covariance P | CV/CA models in Cartesian space |
| EKF | Linearised measurement/motion (radar polar measurements, CTRV) | Standard automotive tracker |
| UKF (Julier and Uhlmann 2004) | Sigma points, better for strong nonlinearity (polar → Cartesian at long range, CTRV) | Radar trackers |
| Particle filter | Non-Gaussian, multimodal | Rarely in production for objects |
| RTS smoother (Rauch, Tung, Striebel 1965) | Forward-backward smoothing using future data | **Offline labelling** |
| IMM (Blom and Bar-Shalom 1988) | Bank of motion models with Markov switching probabilities | Manoeuvring targets: stop-and-go, turning |

### 2.2 Motion models (Schubert et al. 2008)
- **CV** (constant velocity): state [x, y, v_x, v_y].
- **CA** (constant acceleration).
- **CTRV** (constant turn rate and velocity): state [x, y, ψ, v, ω], the most common for cars.
- **CTRA** (CTRV + acceleration).
- Bicycle/kinematic models with a steering angle.
- Process noise Q encodes unmodelled acceleration and yaw acceleration. Its magnitude per class (pedestrian vs truck) is a key tuning parameter.

**In the model.**
- Memory propagation is **constant velocity plus ego-motion compensation** (`SD/fusion_head.py:1558-1563`; `../ground_truth/04_query_lifecycle.md` §4.2).
- The head already predicts **acceleration and yaw rate** (`SD/fusion_head.py:1418,1464-1474`, per `04` §7), but they are not used for propagation.
- There is no covariance: propagation is deterministic.

### 2.3 Gating
Classical association first gates candidates with the normalised innovation squared (NIS):

$$d^2 = (z - H\hat x)^\top S^{-1} (z - H\hat x) \le \gamma,\qquad S = HPH^\top + R$$

where γ is from χ² (e.g. 9.21 for 2-D at 99%).
- Radar adds a **Doppler gate**: $|v_{r,og} - \hat v\cdot u| \le k\sqrt{\sigma_{v_r}^2 + u^\top P_v u}$.
- Gates grow with prediction time (coasting), so long-occluded tracks reacquire more easily but also capture clutter.

**In the model.** There is no explicit gate. Association is implicit through attention (memory query content and position) and through training: Hungarian matching with a memory bias of -1.25 (≈ 2.5 m) teaches tracks to own their objects.

### 2.4 Data association
| Method | Principle | Notes |
|---|---|---|
| Nearest neighbour / **GNN** | One global best assignment (Hungarian, Kuhn 1955; Munkres 1957) | Simple; fails in dense clutter |
| **JPDA** (Fortmann, Bar-Shalom, Scheffe 1983) | Soft association, weighted by joint association probabilities | Good in clutter; track coalescence for close targets |
| **JIPDA / IPDA** (Mušicki et al. 1994) | JPDA + **existence probability** per track | Automotive standard in many stacks |
| **MHT** (Reid 1979; Blackman 2004) | Keeps multiple association hypotheses, pruned with k-best assignments (Murty 1968) | Best in ambiguity; expensive |
| **RFS** filters (Mahler 2007): PHD/CPHD, **PMBM** (Williams 2015; García-Fernández et al. 2018), **GLMB / δ-GLMB** (Vo and Vo 2013) | Multi-object Bayes on sets; PMBM: Poisson for undetected objects + multi-Bernoulli mixture for detected ones, each Bernoulli with existence r | State of the art in principled tracking; native birth/death and existence |

**In the model.** Association is learned (MOTR-style, Zeng et al. 2022). Identity is **token-bound**: a track is a memory slot. No hypothesis alternatives are kept (closest to GNN with learned affinity). There is no spatial de-duplication between learned and memory queries (duplicate D-2 in `07`).

### 2.5 Track management
- **M-of-N confirmation:** e.g. confirm after 3 of 5 hits; delete after k misses.
- **Track score (LLR, sequential probability ratio test)** (Sittler 1964; Blackman and Popoli 1999): accumulate the log-likelihood ratio of target vs clutter per update, with gains from hits (weighted by measurement likelihood vs clutter density) and losses from misses (log(1 - P_D)). Confirm above threshold T_1 and delete below T_2. Crucially, a miss counts as evidence only in proportion to P_D: no penalty when occluded or out of FOV.
- **Existence probability** (IPDA/JIPDA, Bernoulli r in PMBM): Bayesian update with P_D and clutter density, and a survival probability P_S during prediction.

**In the model.**

| Classical concept | Model equivalent | Values | Source |
|---|---|---|---|
| Confirmation | birth when a token's score ≥ 0.35 | 1-of-1 | `07` table |
| Hit | score ≥ 0.35 → misses = 0 | | |
| Coast | 0.25 ≤ score < 0.35 → misses unchanged | unlimited coasting in the band | |
| Miss | score < 0.25 → misses + 1 | | |
| Deletion | misses > 4 | 5 consecutive misses, independent of P_D | |
| Capacity deletion | token not in the top-K (GT 256 of 1152; 1v5r memory 192, `R1/:359`) | immediate | F-32 |
| Existence | learned objectness (sigmoid), no recursion | | |
| Covariance | none | | |
| Motion model | CV + ego compensation | | `SD/fusion_head.py:1558-1563` |

What this means in classical terms:
- The **score is a single-frame posterior-like quantity** learned with focal loss. The track state only memorises a counter.
- Hysteresis (0.25/0.35) is a crude form of an SPRT with two thresholds, but without accumulating evidence and without P_D. Occlusion and out-of-FOV misses count the same as real absence. Coasting in [0.25, 0.35) never accumulates misses, so ghost continuations can persist (FP-2 in `07`).

---

## 3. Classical vs MOTR-style query tracking: summary

| Aspect | Classical (JIPDA / PMBM, EKF/IMM) | This model |
|---|---|---|
| State | x, P (covariance), existence r, class probabilities | 512-d (GT) embedding + position + velocity + ID + misses |
| Prediction | motion model + process noise; P grows | CV + ego motion; no uncertainty |
| Association | gating + GNN/JPDA/MHT | learned, inside the decoder (implicit) |
| Update | Kalman gain weighted by R and P | decoder layers rewrite the query |
| Birth | birth model (adaptive, measurement-driven) | learned anchors + radar proposals (1v5r), score ≥ 0.35 |
| Death | existence < threshold or score test with P_D | 5 low frames or capacity eviction |
| Sensor reliability | P_D(x), R per sensor | none explicit (fixed sum) |
| Offline use | RTS / fixed-lag smoothing, batch MHT | forward-only (no backward pass for GT) |
| Strengths | interpretable, calibrated uncertainty, principled with missing data | learns appearance, association and fusion jointly; handles complex scenes |

---

## 4. Hybrid ideas (classical structure inside or around the learned tracker)

IDs H-x are referenced in `IDEAS.md`.

### H-1: Use the predicted acceleration and yaw rate in propagation (CTRA)
Replace p_pred = p + v·dt by CTRA propagation with the already predicted a and ω. It is cheap, ONNX/QNN friendly (sin/cos), and reduces the reference-point error for turning or braking objects. **Measure:** distance between propagated memory reference points and the matched GT centre at t+1, split by |ω| and |a|; ID switches in turns.

### H-2: Motion uncertainty in memory propagation (KF-style)
- Predict a **position covariance** per memory token: either from a small head (aleatoric, Kendall and Gal 2017), or analytically, P_pred = F P F^T + Q(class, dt).
- Feed it into the positional embedding (e.g. as an extra input to the query embedder), or use it to spread the sampling points (with P > 1 points, offsets scaled by sqrt(P)).
- Coasting tracks would then widen their search region, exactly as classical gates grow.

**Measure:** reacquisition rate after occlusion, ID switches, and the NIS calibration of predicted covariances (the fraction of GT inside the 95% ellipse).

### H-3: Time-aligned sensor sampling (OOSM analogue)
Sample sensor s at x_s = x_query - v_query·Δt_s, where Δt_s is the sensor time offset:
- radar: per scan via delta_t, or one median offset per sensor;
- lidar: per azimuth (if delta_t is filled);
- camera: exposure time.

**Measure:** the centre/velocity error of fast objects, and the gain on the radar-only FOV region (1v5r "radar-only" metric, `R1/:372-375`).

### H-4: Existence probability instead of hard thresholds
Keep a recursive existence r_t per token:

$$r_{t|t-1} = P_S\, r_{t-1},\qquad r_t = \frac{r_{t|t-1}\,L}{r_{t|t-1}\,L + (1 - r_{t|t-1})}$$

where the likelihood ratio L comes from the calibrated score s_t (L = s_t/(1-s_t) / prior odds) and, on a miss, L = 1 - P_D(x).
- P_D(x) is derived from sensor coverage (camera FOV, radar FOV of the active sensors, `radar_fov_transformation.py:91-131`; range; occlusion by other tracks).
- Birth and death use thresholds on r. Output confidence = r (or s·r).
- This replaces the counter and the 0.25/0.35 band: misses out of FOV or under occlusion barely reduce existence, while ghosts that are consistently weak die quickly.

**Measure:** HOTA/AssA, fragmentation, FP-2 ghost persistence, FN-5 (tracks counted only when active).

### H-5: Doppler-gated association and Doppler-consistency confidence (radar, 1v5r)
- For each memory token, compute the Doppler residual of radar points inside its predicted box (`radar.md` §3.11), given LoS features (R-2).
- Use it as (a) an extra input to the score head, (b) a post-hoc confidence penalty for ghost suppression, and (c) a training-time auxiliary loss on velocity.

**Measure:** FP rate in the radar-only FOV; velocity error vs Doppler.

### H-6: Sensor P_D-aware fusion weights
- Provide per-query, per-sensor visibility/P_D (camera z_c > 0.5 and in image; radar in the FOV of an active sensor; lidar not in shadow) as attention-weight inputs. Or at least mask invalid samples (fixes F-10).
- This is the learned analogue of classical P_D-weighted fusion and missing-detection reasoning.

**Measure:** FP/FN near FOV borders, and robustness under radar dropout variants (`R1/:1002-1034`).

### H-7: Offline RTS / fixed-interval smoothing for GT
The GT model runs forward only. Classical offline labelling smooths tracks with RTS (Rauch et al. 1965) or batch optimisation.

- **Post-hoc:** run a per-track EKF/UKF-RTS on the model's per-frame boxes (centre, yaw, size, velocity) with class-specific CTRV/CTRA, and use the model's per-frame uncertainty (H-2) as R. Enforce a constant size per track (rigid body).
- **Learned:** run the model backward in time (reverse sequence) and fuse forward and backward tracks with CI.
- **Offboard-style:** a second-stage refiner on the whole track (Qi et al. 2021).

**Measure:** box IoU / centre / yaw error vs manual labels (`evil`, `alliance_manual_labels`), velocity error, size std within a track, ID consistency.

### H-8: Duplicate suppression between learned and memory queries (track-to-detection gating)
Before birth, gate new detections against existing tracks: if a new token is within the classical gate (Mahalanobis or BEV IoU) of an active track of the same class, do not give it a new ID. Either merge it or suppress the lower-scored one. This fixes D-2 in `07`.

**Measure:** duplicate rate (two IDs on one GT), IDF1.

### H-9: Score-based (LLR-like) track confirmation
Accumulate $\ell_t = \ell_{t-1} + \log\frac{s_t}{1-s_t} - \log\frac{\pi}{1-\pi}$ (hit) or $+\log(1 - P_D)$ (miss), clipped. Confirm or delete by thresholds (an SPRT, Blackman and Popoli 1999). This is simpler than H-4 and keeps the hard ID logic.

**Measure:** as H-4.

### H-10: Memory capacity: classical track management for evictions
Implicit death by top-K rank (F-32) has no classical equivalent: trackers never delete a confirmed track only because others are more confident. Options:
- reserve slots for active tracks (priority to tracks over new learned queries; `prioritise_tracks` exists and is False, `07`);
- evict by existence, not by score;
- increase K offline (GT has no latency budget).

**Measure:** the rate of active-track evictions per frame in dense scenes, and ID switches in traffic jams.

### H-11: IMM-style motion-mode embedding
Predict mode probabilities (stationary, CV, turning, stop-and-go) as part of the query and propagate with a mode mixture (positions as a probability-weighted mixture, or sampled points per mode). Parked vs slow-moving disambiguation benefits from radar v_r_og.

**Measure:** propagation error by mode, and reacquisition after occlusion.

---

## 5. Evaluation metrics (classical and learned)

- CLEAR MOT (MOTA, MOTP), Bernardin and Stiefelhagen 2008.
- IDF1, Ristani et al. 2016.
- **HOTA** (DetA / AssA / LocA), Luiten et al. 2021. Already used, see `../ground_truth/12_evaluation_and_visualization_infra.md`.
- OSPA (Schuhmacher et al. 2008) and **GOSPA** (Rahmathullah et al. 2017). GOSPA decomposes into localisation, missed and false costs, which is convenient for comparing a classical tracker and the model on the same data.
- **NIS/NEES consistency** (Bar-Shalom et al. 2001) for any covariance-producing variant (H-2, H-7).

## 6. Workbench needs (tracking)

- Per track: score trajectory with 0.25/0.35 bands, miss counter, top-K rank, age, birth and death reason (threshold, miss count, eviction).
- Propagation residual: memory reference point at t (after propagation) vs matched GT centre at t, by class, speed, |ω| and |a| (for H-1, H-2).
- NIS histogram if covariances exist.
- Duplicate-ID events (two active IDs within a gate).
- Doppler residual per track over time (H-5).
- P_D map per frame (sensor coverage), and misses classified as "in coverage" vs "out of coverage" (H-4, H-6).

## References

- Kalman, R. E. "A new approach to linear filtering and prediction problems." Journal of Basic Engineering, 1960.
- Sittler, R. W. "An optimal data association problem in surveillance theory." IEEE Transactions on Military Electronics, 1964.
- Rauch, H. E., Tung, F., Striebel, C. T. "Maximum likelihood estimates of linear dynamic systems." AIAA Journal, 1965.
- Kuhn, H. W. "The Hungarian method for the assignment problem." Naval Research Logistics Quarterly, 1955; Munkres, J. "Algorithms for the assignment and transportation problems." J. SIAM, 1957.
- Murty, K. G. "An algorithm for ranking all the assignments in order of increasing cost." Operations Research, 1968.
- Reid, D. B. "An algorithm for tracking multiple targets." IEEE Transactions on Automatic Control, 1979.
- Fortmann, T. E., Bar-Shalom, Y., Scheffe, M. "Sonar tracking of multiple targets using joint probabilistic data association." IEEE Journal of Oceanic Engineering, 1983.
- Bar-Shalom, Y., Campo, L. "The effect of the common process noise on the two-sensor fused-track covariance." IEEE Transactions on Aerospace and Electronic Systems, 1986.
- Blom, H. A. P., Bar-Shalom, Y. "The interacting multiple model algorithm for systems with Markovian switching coefficients." IEEE Transactions on Automatic Control, 1988.
- Mušicki, D., Evans, R., Stanković, S. "Integrated probabilistic data association." IEEE Transactions on Automatic Control, 1994.
- Julier, S. J., Uhlmann, J. K. "A non-divergent estimation algorithm in the presence of unknown correlations." American Control Conference, 1997.
- Blackman, S., Popoli, R. "Design and Analysis of Modern Tracking Systems." Artech House, 1999.
- Bar-Shalom, Y., Li, X.-R., Kirubarajan, T. "Estimation with Applications to Tracking and Navigation." Wiley, 2001.
- Bar-Shalom, Y. "Update with out-of-sequence measurements in tracking: exact solution." IEEE Transactions on Aerospace and Electronic Systems, 2002.
- Blackman, S. S. "Multiple hypothesis tracking for multiple target tracking." IEEE Aerospace and Electronic Systems Magazine, 2004.
- Julier, S. J., Uhlmann, J. K. "Unscented filtering and nonlinear estimation." Proceedings of the IEEE, 2004.
- Mahler, R. P. S. "Statistical Multisource-Multitarget Information Fusion." Artech House, 2007.
- Bernardin, K., Stiefelhagen, R. "Evaluating multiple object tracking performance: the CLEAR MOT metrics." EURASIP Journal on Image and Video Processing, 2008.
- Schuhmacher, D., Vo, B.-T., Vo, B.-N. "A consistent metric for performance evaluation of multi-object filters." IEEE Transactions on Signal Processing, 2008.
- Schubert, R., Richter, E., Wanielik, G. "Comparison and evaluation of advanced motion models for vehicle tracking." International Conference on Information Fusion (FUSION), 2008.
- Munz, M., Mählisch, M., Dietmayer, K. "Generic centralized multi sensor data fusion based on probabilistic sensor and environment models for driver assistance systems." IEEE Intelligent Transportation Systems Magazine, 2010.
- Bar-Shalom, Y., Willett, P., Tian, X. "Tracking and Data Fusion: A Handbook of Algorithms." YBS Publishing, 2011.
- Vo, B.-T., Vo, B.-N. "Labeled random finite sets and multi-object conjugate priors." IEEE Transactions on Signal Processing, 2013.
- Williams, J. L. "Marginal multi-Bernoulli filters: RFS derivation of MHT, JIPDA, and association-based MeMBer." IEEE Transactions on Aerospace and Electronic Systems, 2015.
- Ristani, E. et al. "Performance measures and a data set for multi-target, multi-camera tracking." ECCV Workshops, 2016.
- Aeberhard, M. "Object-level fusion for surround environment perception in automated driving applications." PhD thesis, TU Dortmund, 2017.
- Granström, K., Baum, M., Reuter, S. "Extended object tracking: Introduction, overview and applications." Journal of Advances in Information Fusion, 2017.
- Kendall, A., Gal, Y. "What uncertainties do we need in Bayesian deep learning for computer vision?" NeurIPS 2017.
- Rahmathullah, A. S., García-Fernández, Á. F., Svensson, L. "Generalized optimal sub-pattern assignment metric." FUSION 2017.
- García-Fernández, Á. F., Williams, J. L., Granström, K., Svensson, L. "Poisson multi-Bernoulli mixture filter: direct derivation and implementation." IEEE Transactions on Aerospace and Electronic Systems, 2018.
- Weng, X., Wang, J., Held, D., Kitani, K. "3D multi-object tracking: A baseline and new evaluation metrics" (AB3DMOT). IROS 2020.
- Qi, C. R. et al. "Offboard 3D object detection from point cloud sequences." CVPR 2021.
- Luiten, J. et al. "HOTA: A higher order metric for evaluating multi-object tracking." IJCV, 2021.
- Zeng, F. et al. "MOTR: End-to-end multiple-object tracking with transformer." ECCV 2022.
- Zhang, T. et al. "MUTR3D: A multi-camera tracking framework via 3D-to-2D queries." CVPR Workshops, 2022.
- Pang, Z. et al. "Standing between past and future: Spatio-temporal modeling for multi-camera 3D multi-object tracking" (PF-Track). CVPR 2023.
