# DD-04 Math appendix: every equation in the sparse-detection head

This appendix derives and sanity-checks each equation in the GT head, from query construction through sampling, prediction, decoding, matching, the losses, DN, uncertainty weighting and the LR schedule. Each section gives:
- **Eq.**: the equation as implemented
- **Code**: where it is implemented
- **Units**: units and ranges
- **Check**: a small numeric check computed by hand
- **Pitfalls**

Path aliases and GT values follow `DD-03_code_walkthrough.md` (B = 6, Q = 896, TR = 256, C = 512, L = 4, K = 4, 5 cameras, 2 lidar levels, P = 1).

**Detection range (GT):**
- min m₀ = (−96, −48, −5) m
- max m₁ = (192, 48, 5) m
- extent Δ = m₁ − m₀ = (288, 96, 10) m

Source: `TC/:376-383`, `GROUND_TRUTH_BEV_LAYOUT`.

**Notation:**
- σ(z) = 1/(1+e^{−z})
- ⊙ = element-wise product
- metres for positions, m/s for velocity, rad for angles, seconds for Δt
- "(inference)" marks a statement that is not directly verified

---

## 1. Reference point normalisation and denormalisation

**Eq.**
- Learned queries live in normalised space r ∈ ℝ³, initialised as r ~ U[0,1]³.
- Metric reference: p = r ⊙ Δ + m₀.
- Inverse: r = (p − m₀) ⊙ Δ⁻¹.

**Code:**
- init `SD/fusion_head.py:721`
- buffers :724-730
- `PositionRescaler.forward` :98-100, used at :991
- memory inverse :1322
- radar inverse with clamp :781-782
- DN: `SD/denoising.py:295-296`

**Units.** r is dimensionless. Only DN and radar r are clamped to [0, 1]; learned r (F-14) and memory r (DD03-C3) are unconstrained.

**Check.**
- r = (0.5, 0.5, 0.5) → p = (144−96, 48−48, 5−5) = (48, 0, 0) m.
- Inverse of the ego origin: (96/288, 48/96, 5/10) = (0.333, 0.5, 0.5).
- Query density at init: 896 queries over 288 × 96 m = 27,648 m² → one per 30.9 m², mean spacing ≈ 5.6 m.
- The z coordinate is uniform over ±5 m, while objects sit at roughly 0 to 2 m.

**Pitfalls.**
- The initial z spread is wasted. Learned z can drift, and nothing projects it back into range.
- Empty memory slots (zero points) map to (0.333, 0.5, 0.5), i.e. the ego origin (DD03-C4).

## 2. Positional embedding MLP

**Eq.** pos(r) = LN(W₂ · ReLU6(W₁ r + b₁) + b₂), with W₁ ∈ ℝ^{512×3} and W₂ ∈ ℝ^{512×512}.

**Code:** `SD/fusion_head.py:715-720`. It is applied to:
- learned queries :924
- DN queries :971
- memory :1323
- radar :785

**Units.** r ∈ [0,1]³ (memory r can lie outside). The output has zero mean and unit variance per token, so ‖pos‖ ≈ √512 ≈ 22.6 at init (γ = 1, β = 0).

**Check.**
- Default `nn.Linear` init: |W₁| ≤ 1/√3 = 0.577 and |b₁| ≤ 0.577.
- Pre-activation bound: |W₁ r + b₁| ≤ 3·0.577 + 0.577 = 2.31 < 6.
- So at init ReLU6 acts as ReLU on the whole input domain.

**Pitfalls.**
- The embedding is a learned smooth function of a 3-vector with no Fourier features. Neighbouring queries (5.6 m apart, Δr ≈ 0.02 in x) get similar embeddings unless the MLP learns high frequencies (DC-Q-02).
- The comment `(B,Q,3) -> (B,Q,3*C//2)` at :925 is stale (DD03-C9).

## 3. Query-type embeddings

**Eq.**
- Learned and DN queries: pos ← pos + e_learned, with e_learned ∈ ℝ⁵¹², init 0.
- Radar queries: pos ← pos + e_radar, init 10⁻⁶·N(0,1).
- Memory queries get no type term.

**Code:** `SD/fusion_head.py:746,752,929,939,974`. The memory path is :1323-1328 (F-46).

**Check.** At init the term is identically 0, so learned and memory tokens differ only in content (zero for learned, last-layer embedding for memory) and position.

**Pitfalls.** In GT, e_radar is dead (F-15). The self-attention must infer slot type from content (F-46).

## 4. Ego-motion and constant-velocity propagation

**Eq.** Let ᶜT_ℓ = [R | t] be the relative pose from last to current frame (`relative_ego_poses[:, :3, :]`):
- p′ = R p + t
- v′ = R_{:, 0:2} v, with v = (v_x, v_y)
- p̂ = p′ + v′ Δt

v′ is a 3-vector; its z-component is R₂₀v_x + R₂₁v_y.

**Code:**
- `SD/fusion_head.py:1555-1565`
- `points_to_current_frame` :1568-1588 (exact-zero rows are kept at 0)
- the returned velocity is truncated to xy at :1565 but is unused for `memory_num_frames = 1`

**Units.** p in metres, v in m/s, Δt in s (`relative_ego_pose_timestamps_s`).

**Check (straight driving).** Ego moves +1.5 m (15 m/s, Δt = 0.1 s), so t = (−1.5, 0, 0) and R = I. A track at p = (30, 3.5, 0.5) with v = (10, 0) gives:
- p′ = (28.5, 3.5, 0.5)
- p̂ = (29.5, 3.5, 0.5)

Relative motion is 1.0 − 1.5 = −0.5 m, so p̂ is correct.

**Check (F-47 z shift).** v′_z = R₂₀v_x + R₂₁v_y. For a relative pitch change θ between frames, R₂₀ ≈ −sin θ.
- θ = 0.5° (0.0087 rad), v_x = 20 m/s, Δt = 0.1 s → Δz = −0.017 m.
- θ = 2° → −0.07 m.

**Interpretation.** R_{:,0:2}v is exactly the rotation of the horizontal last-frame velocity vector (v_x, v_y, 0). The z-component is therefore geometrically consistent with a rigid change of frame, not an error. Its size is millimetres to centimetres for realistic frame-to-frame pitch. F-47 is better described as "consistent but irrelevant" (DD04-C1).

**Pitfalls.**
- The propagation is only correct if the predicted velocity is **over ground in the current ego frame**. If GT velocities were relative to the ego vehicle, ego motion would be counted twice (inference: target velocities are assumed over-ground; to verify in DD-01).
- There is no yaw-rate or acceleration term, although both are predicted (DC-Q-06).
- The zero-point exemption only fires on the initial state.

## 5. Hybrid self-attention with the DN mask

**Eq.** Token sequence X = [DN (P) | learned (Q) | memory (TR)], T = P + Q + TR. For head h (H = 8, d_h = 64):
- Q_h = (X + Pos) W_q^h
- K_h = (X + Pos) W_k^h
- V_h = X W_v^h
- A_h = softmax(Q_h K_hᵀ / √d_h + M), with M_ij = −∞ if blocked
- Y = LN(X + Dropout(W_o [A₁V₁ ‖ … ‖ A₈V₈] + b_o))

**Code:**
- `XT/nn/blocks/skip_attention.py:113-183` (pos on q and k only)
- `XT/nn/blocks/sliced_multihead_attention.py:309-372` (SDPA, scale 1/8), :233-258 (mask inversion)
- `SD/transformer.py:163-188`

**Mask (True = blocked).** `SD/denoising.py:364-459`. With m = max_b N_gt,b and group g occupying rows and columns [g·m, (g+1)·m):

| rows \ cols | own DN group | other DN groups | learned | memory |
|---|---|---|---|---|
| DN | allowed | blocked | allowed | allowed |
| learned | blocked | blocked | allowed | allowed |
| memory | blocked | blocked | allowed | allowed |

Padded DN slots (index ≥ N_gt,b within a group) are blocked as rows **and** columns for that frame. The mask is then `repeat_interleave(H)`, so its first dimension is b·H + h.

**Check.**
- m = 3, G = 10, frame b with 2 GT: P = 30. Valid DN slots are {0,1,3,4,…,27,28}; rows and columns {2,5,…,29} are blocked, which gives 10 fully blocked rows.
- Memory: with m = 100, T = 1000 + 896 + 256 = 2152, and the boolean mask is B·H·T² = 48·2152² ≈ 222 MB. It is built once per step, and inverted and broadcast per layer inside SDPA.

**Pitfalls.**
- Fully blocked rows give 0/0 in an exact softmax. Training stays finite, so the SDPA kernel must return finite rows here (inference). The rows still enter FFN BatchNorm (DD03-C1, F-18).
- Clean queries cannot see DN, but DN can see clean and memory queries. This is the intended leak direction.

## 6. PositionPredictor offsets

**Eq.** s = p_ref + W_o (x + pos) + b_o, with W_o ∈ ℝ^{3×512}, b_o ~ U(−2, 2) m at init, and P = 1.

**Code:** `SD/deformable_cross_attention.py:171-200`; bias = 2.0 is set at `SD/transformer.py:74`. The reference p_ref is the same metric reference in every layer (F-13).

**Units.** metres, with no clip.

**Check.**
- W_o ~ U(±1/√512 = ±0.0442), so std(W_o) = 0.0442/√3 = 0.0255.
- At layer 1, x = 0, so x + pos = pos with ‖pos‖ ≈ 22.6.
- Therefore std(W_o · pos) ≈ 0.0255 · 22.6 ≈ 0.58 m per axis.
- The initial offset per axis is U(−2, 2) + N(0, 0.58²) m.

**Pitfalls.**
- The z offset has no effect on BEV sampling, only on camera v.
- A single point gives no extent sampling for large objects (F-12, DC-F-05).

## 7. Vehicle → camera transform and cylindrical projection

**Eq.** The extrinsics [R | t] map camera to vehicle, so:

p_c = Rᵀ (p_v − t), i.e. x_c = R_{:,0}·d, y_c = R_{:,1}·d, z_c = R_{:,2}·d, with d = p_v − t.

Cylindrical model with valid = z_c > 0.5 and z_c ← max(z_c, 0.5):
- u = u₀ + f_u · atan(x_c / z_c)
- v = v₀ + f_v · y_c / √(x_c² + z_c²)

Normalisation for `grid_sample` with `align_corners=False`:
- ũ = 2u/W − 1
- ṽ = 2v/H − 1
- ũ ← valid ? clamp(ũ, ±1.1) : 1.1
- ṽ ← clamp(ṽ, ±1.1)

The sampled feature index is i_f = ((ũ+1)W_f − 1)/2 = u/s − 0.5, where s = W/W_f is the stride.

**Code:** `SD/deformable_cross_attention.py:207-230,268-292,687-695`. The calibration vector [f_u/1000, f_v/1000, R, t] is built at `SD/head.py:384-390`.

**Units.** u and v in pixels of the reference image; ũ, ṽ ∈ [−1.1, 1.1].

**Check (transform).** Forward camera: R columns cam-x = (0,−1,0), cam-y = (0,0,−1), cam-z = (1,0,0), t = (2, 0, 1.5).
- p_v = (20, −2, 1.5) → d = (18, −2, 0) → p_c = (2, 0, 18).
- The camera-x axis points to vehicle −y (right), so a point 2 m to the right has x_c = +2. Correct.

**Check (projection).** Assumed f_u = f_v = 1000 px, u₀ = 960, v₀ = 640, W × H = 1920 × 1280, stride 8. Point p_c = (2, 0.5, 20):
- u = 960 + 1000·atan(0.1) = 1059.67
- ũ = 1059.67/960 − 1 = 0.1038
- v = 640 + 1000·0.5/20.10 = 664.9
- ṽ = 0.0389
- Feature index: i_f = ((1.1038)·240 − 1)/2 = 131.96 = 1059.67/8 − 0.5

**Pitfalls.**
1. **Pixel convention.** The mapping is exact if u₀ uses the pixel-edge convention (pixel i spans [i, i+1)). With the OpenCV centre convention, the sample is 0.5 image px (0.5/s feature px) off. This is negligible (see also `../05_feature_extraction_and_sampling.md`).
2. **Invalid points.** ũ = 1.1 gives i_f = 1.05W_f − 0.5 ≥ W_f for W_f ≥ 10, so the sample is fully zero-padded. The embedder then outputs ReLU6(calib) (F-10).
3. **Half-space limit.** `valid` requires z_c > 0.5 m, so horizontal coverage is below ±90°. Wide TV views (deformed cylinder treated as cylinder, F-11) lose their periphery beyond that (DD03-C7, inference).
4. **Partial edges.** ṽ is clamped, not invalidated. Points above or below the image still sample zero padding, except within 1/H_f of the border, where bilinear weights are partial.

## 8. BEV sampling transform with axis swap

**Eq.**
- k = 2(p_xy − m₀,xy)/Δ_xy − 1
- grid = (k_y, k_x), i.e. grid_sample's x axis = vehicle y = map width, and its y axis = vehicle x = map height

**Code:** `SD/deformable_cross_attention.py:346-359` (folded as k = p·(2/Δ) + (−2m₀/Δ − 1)). The lidar map layout [B, C, X, Y] is verified in `../05_feature_extraction_and_sampling.md` (row "Lidar map orientation").

**Check.** p = (48, 12) → k_x = 2·144/288 − 1 = 0, k_y = 2·60/96 − 1 = 0.25.
- On LID_s4 [576 × 192] with 0.5 m cells: row = ((0+1)·576 − 1)/2 = 287.5, so x = −96 + (287.5+0.5)·0.5 = 48.
- Column = (1.25·192 − 1)/2 = 119.5, so y = −48 + 120·0.5 = 12.

**Pitfalls.**
- z is ignored.
- Out-of-range points sample **0** (the lidar embedder runs before sampling, `SD/head.py:521`).
- In-range empty cells sample the constant ReLU6(BN(conv(0))) (DD03-C6). The asymmetry with cameras is that the camera "outside" value is ReLU6(calib) ≠ 0, whereas the lidar "outside" value is 0.

## 9. Feature aggregation: fixed-sum ReduceConv vs weighted path (F-16)

**Eq (GT, `compute_weights=False`).** With M = 7 maps (5 cameras + lidar s4 + s32) and embedded samples φ_m ∈ ℝ⁵¹²:
- f = Σ_{m=1}^{7} φ_m
- out = x + Dropout(W_o f + b_o)

ReduceConv1x1 is a frozen 1×1 conv with W[c, j·C + c] = 1, so it computes exactly this sum.

**Code:**
- `SD/deformable_cross_attention.py:529-532,601-613`
- `XT/nn/blocks/reduce_conv.py:56-71`

**Units.** φ_m ∈ [0, 6] per channel (ReLU6), so f ∈ [0, 42].

**Check.** A query seen by one camera and lidar gives:

f = φ_cam + φ_s4 + φ_s32 + 4·ReLU6(calib_n)

where each of the 4 non-seeing cameras contributes its own constant ReLU6(calib_n). Up to 4 of the 7 terms are constant per camera (F-10, F-12).

**Eq (weighted path, dead for GT).**
- Feature slot index after `reshape(B, L, -1, C)`: j = p·M + m.
- Weight index (camera block): j′ = n·(P·Lc) + k; lidar block appended.
- For P = 1, j = j′ = m. For P > 1 they disagree.
- Example P = 2, M = 7: feature slot 1 = (p = 0, camera 1), but weight slot 1 = (camera 0, point 1). This is F-16, confirmed by index derivation (`:604,455-465`).
- Heads take channels with c mod H = h (interleaved), consistently for features and weights (`:647-649`).

## 10. Prediction parameterisation

**Eq.** For each layer ℓ and query q, with features z from the shared head (DC-F-13):
- centre: c = p_ref + clip(W_c z, −10, 10) m
- size: (l, w, h) = exp(d), with d = (log l, log w, log h)
- yaw vector: (s, c) unnormalised, decoded at inference to a quaternion:
  - ĉ = c/√(s² + c²)
  - q = (0, 0, sgn(s)·√((1−ĉ)/2), √((1+ĉ)/2)), with sgn(0) = +1
- motion (v_x, v_y) m/s, (a_x, a_y) m/s², ω rad/s, all raw linear outputs
- lights: 3 × 3 logits, softmax per light at decode
- classification initial bias: b = −log((1−0.01)/0.01) = −4.595, so σ(b) = 0.01

**Code:**
- `SD/fusion_head.py:1406-1418,1464-1474,467-468,244-247`
- `XT/geometry/transformation/quaternion.py:72-102`

**Check.**
- **Size.** A car with l = 4.5 has log l = 1.504; a pedestrian with h = 1.7 has log h = 0.531. A log error of 0.1 is a 10.5% relative size error.
- **Yaw 60°.** (s, c) = (0.866, 0.5) → q_z = √0.25 = 0.5 = sin 30° and q_w = √0.75 = 0.866 = cos 30°. Scaled (1.732, 1.0) gives the same result.
- **Yaw −120°.** (−0.866, −0.5) → q = (0, 0, −0.866, 0.5), and 2·atan2(−0.866, 0.5) = −120°.

**Pitfalls.**
- The ±10 m clip bounds any correction around a static reference (F-13).
- The (s, c) magnitude is free. The L1 loss on (s, c) still penalises it, but decoding ignores it.
- The `PredictionHead` docstring lists the dims in the wrong order (DD03-C9).

## 11. Inference decoding

**Eq.**
- ŝ_q = max_k z_qk
- I = top-256(ŝ)
- score_q = σ(ŝ_q)
- label_q = argmax_k z_qk + 1 (offset reverted)

Box fields are gathered at I; tracking uses the same σ(max z).

**Code:**
- `SD/fusion_head.py:126-178,215-272,1094`
- K = 256 at `SD/head.py:208-213`

**Check.** Logits (−2, 1.2, 0.3, −5) → ŝ = 1.2, score = 0.769, label index 1 → class id 2. Since σ is monotone, top-k on logits and top-k on scores give the same set.

**Pitfalls.**
- Per-class sigmoids are independent: Σ_k σ(z_k) can exceed 1, and only the max is used.
- Of the 1152 queries, 256 are kept (F-01).
- Tracker thresholds 0.35 / 0.25 apply to σ(max z) (DC-Q-09).

## 12. Hungarian matching cost

**Eq.** For prediction q and GT n with class c_n:
- C_qn = 2.0 · FC(z_{q,c_n}) + Σ_{d=1}^{8} w_d · |p_qd − g_nd| + b_q
- FC(z) = α(1−p)^γ · (−log(p + ε)) − (1−α) p^γ · (−log(1 − p + ε)), with p = σ(z), α = 0.25, γ = 2, ε = 1.19·10⁻⁷ (float32 eps)
- w = (0.5, 0.5, 0.25 | 0.25, 0.25, 0.25 | 0.25, 0.25) over (x, y, z | log l, log w, log h | sin, cos); velocity is not used
- b_q = −1.25 for the last TR = 256 columns (memory queries) when the frame is not a first frame, else 0

The costs for all L = 4 layers are solved in one batched CUDA call.

**Code:**
- `SD/fusion_head_loss.py:84,110-117,247-255,366-388,476-483`
- `XE/matching/hungarian_matcher.py:173-191,317-345`

**Check (class term 2·FC).**

| p | positive term | negative term | 2·FC |
|---|---|---|---|
| 0.01 | 1.128 | 7.5·10⁻⁷ | +2.26 |
| 0.1 | 0.466 | 0.0008 | +0.93 |
| 0.5 | 0.0433 | 0.130 | −0.17 |
| 0.9 | 0.00026 | 1.399 | −2.80 |

**Check (box term).**
- 1 m error in x (or y) = 0.5; 1 m error in z = 0.25.
- A 180° yaw flip costs 0.25·(0 + 2) = 0.5, the same as 1 m in x.
- The memory bias of −1.25 is equivalent to 2.5 m of x error.
- Example: p = 0.5, Δx = 1, Δy = 0.5, otherwise perfect → C = −0.17 + 0.5 + 0.25 = 0.58.

**Pitfalls.**
- Matching focal parameters (0.25, 2) differ from the loss parameters (0.4, 1) (F-21).
- The bias also applies to empty memory slots after the "first frame" (F-29, DC-Q-10).
- Costs are not normalised by object size: a 1 m error on a pedestrian costs the same as on a truck.

## 13. Losses and normalisations

**Focal loss** (torchvision): with p_t = p·t + (1−p)(1−t) and α_t = α·t + (1−α)(1−t),

FL(z, t) = α_t (1 − p_t)^γ · BCE(z, t), with α = 0.4, γ = 1.

Classification per layer:

ℓ_cls = 2.0 · Σ_b ω_b Σ_{q,k} FL_bqk · keep_bq / (f · max(Σ_{b,q} ω_b·matched_bq, 1))

where:
- keep = ignore_keep ∨ matched
- f = class_average_factor (1 for the main loss; 1.0 effective for DN instead of the configured 0.22, F-02)
- ω_b = sample weights (all 1 by default)

**Regression.** Smooth L1 with β = 0.3 m:
- ℓ_β(x) = 0.5x²/β if |x| < β
- ℓ_β(x) = |x| − 0.5β otherwise

Per layer:

ℓ_bbox = Σ_d w_d · mean_matched(e_d)

where:
- e_d = ℓ_β for x, y, z
- e_d = |Δ| for log-dims and sin/cos, normalised by the matched count
- lights use weighted CE with w_d = 0, so they are computed but do not contribute
- motion (v_x, v_y, a_x, a_y, ω) uses |Δ| normalised by the **motion-mask** count, with w = 0.25 each
- position weights are (0.5, 0.5, 0.25); all other non-zero weights are 0.25

**Ignore mask.** A prediction is ignored (removed from the negatives) if, for some ignore box i, either condition holds:
- |r_p − r_i| < max(0.15·r_i, 1) and |Δφ| < 1/max(r_i, 1)
- its BEV centre lies inside box i

**Code:**
- `SD/fusion_head_loss.py:712-840` (losses)
- :604-651 (ignore)
- :276 (β)
- :280 (light CE)
- DN call :1180-1193

**Check (classification at init).** 50 GT and 1152 × 4 = 4608 entries, all at p = 0.01:
- positives: 50 · 0.4·0.99·4.605 = 91.2
- negatives: 4558 · 0.6·0.01·0.01005 = 0.275
- ℓ_cls = 2·91.5/50 = 3.66
- With α = 0.4 and γ = 1, positives dominate at init, and negatives contribute only as their scores grow.

**Check (regression).** Δc = (0.4, −0.2, 0.1) m, Δlog = (0.05, 0.02, 0.03), Δsin = 0.05, Δcos = 0.01, Δv = (0.5, 0.3), Δa = (0.2, 0.1), Δω = 0.05:
- ℓ_β = (0.25, 0.0667, 0.0167) → position 0.125 + 0.0333 + 0.0042 = 0.163
- non-motion: 0.25·0.16 = 0.04
- motion: 0.25·1.15 = 0.288
- ℓ_bbox ≈ 0.49

Motion terms dominate for well-localised objects.

**Check (ignore mask).**
- r_i = 100 m: radial tolerance 15 m, angular tolerance 0.01 rad (1 m).
- r_i = 5 m: 1 m and 0.2 rad.

**Pitfalls.**
- DN negatives still get motion L1 (F-49).
- DN ignores `batch_mask` and `sample_weights` (F-23).
- Zero-padded ignore boxes form a 1 × 1 m box at the origin and a 1 m / 1 rad cone (F-24).
- The long-range ignore window is wide (DD03-C2).

## 14. DN noise distribution and P(positive) = 0.7³

**Eq.** For each GT (repeated over G = 10 groups):
- BEV extent:
  - e_x = √((l cosψ)² + (w sinψ)²)
  - e_y = √((l sinψ)² + (w cosψ)²)
  - e_z = h
- u ~ U[−1, 1]³
- noisy centre c̃ = c + λ·u ⊙ (e/2 + τ), with λ = 1, τ = 0
- reference r̃ = clamp((c̃ − m₀)/Δ, 0, 1)
- label = background if max_i |u_i| > 0.7

**Code:** `SD/denoising.py:276-304`

**Derivation.** The u_i are independent and uniform, so P(|u_i| ≤ 0.7) = 0.7, and

P(positive) = Π_i P(|u_i| ≤ 0.7) = 0.7³ = 0.343,

so 65.7% of DN queries are negatives (F-30). Per frame there are G·N_gt DN queries, padded to G·max_b N_gt.

**Check.**

| Object (ψ = 0) | Max noise | Positive iff |
|---|---|---|
| Car 4.5 × 1.8 × 1.6 | ±2.25, ±0.9, ±0.8 m | \|Δx\| ≤ 1.575, \|Δy\| ≤ 0.63, \|Δz\| ≤ 0.56 |
| Pedestrian 0.6 × 0.6 × 1.7 | ±0.3 m in xy | ≤ 0.21 m in xy |

- Pedestrian: a query 0.25 m off is a **negative**.
- Extent check, car at ψ = 45°: the code gives e_x = √(3.18² + 1.27²) = 3.43 m, while the axis-aligned box extent is (4.5 + 1.8)·0.707 = 4.45 m.

**Pitfalls.**
- Noise scales with object size. Small-object DN negatives lie within half a lidar s4 cell (0.5 m) of the object and inside the usual localisation error. DN therefore trains the model to reject near-perfect queries on pedestrians, which conflicts with the main matching (DD04-C4).
- The extent formula is an L2 combination, not the axis-aligned bounding box. It under-estimates oblique extent by up to ~23% for cars (DD04-C5, minor).
- Clamping biases DN references at the range border.

## 15. Uncertainty weighting and normalisation (F-36)

**Eq.** For each subloss i with log-sigma s_i (init 0), type constant c_i (1 = classification, 2 = regression) and normalised weight w̄_i:
- L^uw_i = w̄_i · (L_i / (c_i e^{2s_i} + 10⁻¹⁰) + s_i)
- total = Σ over **emitted** i

w̄_i = w_i / Σ_{j ∈ registered} w_j, where the sum runs over the registered configs, not the emitted ones.

**Code:**
- `XT/losses/multi_task/uncertainty_weighted_task_loss.py:35-38,186-200,280-306`
- configs `SD/task.py:833-913`

**Check (normalisation).** Registered weights: 4 layers × 5 × 1.5 + 7 radar × 1.0 = 37, so w̄ = 1.5/37 = 0.0405.
- Emitted: 16 sublosses, summing to 0.649.
- With 1.0 instead of 1.5: 1/27 = 0.0370, a ratio of 1.095. "1.5×" becomes about +9.5% (F-36).

**Derivation (equilibrium).**
- ∂L^uw/∂s = w̄(−2L e^{−2s}/c + 1) = 0 ⇒ e^{2s*} = 2L/c, i.e. s* = ½ ln(2L/c).
- The effective weight on ∇_θ L at equilibrium is w̄/(c e^{2s*}) = w̄/(2L).
- Scale L by a constant k: s* shifts by ½ ln k, and the gradient w̄·k∇L/(2kL) is unchanged.
- Hence class_loss_weight 2.0, dn_loss_weight, the DN class_average_factor (F-02), and any uniform post-UW weight are neutralised once s has adapted. Only relative weights **inside** a subloss (e.g. x vs z, focal α) and the regulariser shape survive.
- AdamW is invariant to the global loss scale (apart from ε = 10⁻⁸ and gradient clipping at 1.0, `RT/:1568`). So a uniform w̄ mostly changes how often clipping engages.

**Check (adaptation).**
- L_cls = 1.8 → s* = ½ ln 3.6 = 0.640 and effective multiplier w̄/3.6.
- Fixing F-02 multiplies L_dn_cls by 1/0.22 = 4.55 → Δs* = ½ ln 4.55 = 0.757.
- With Adam at lr ≤ 10⁻³, s moves by at most ~10⁻³ per step, so it needs ≥ 757 steps, about the warmup length.
- AdamW decay on s (F-27) changes s by lr·wd·s ≈ 10⁻⁵·s per step, which is negligible against that.

**Pitfalls.**
- F-02 and F-36 matter mostly in the transient phase and through clipping, not at equilibrium (DD04-C2, DD04-C3).
- At init, regression losses are halved (c = 2).
- Each subloss is forced to contribute ~w̄/2 of "effective loss", whatever its usefulness.

## 16. LR schedule with GT numbers (F-04)

**Eq.** Here t is the optimiser step.

Warmup, for t < T_w:
- lr(t) = 10⁻³ · (0.1 + 0.9·t/T_w)
- T_w = ⌊0.15·E_rel⌋, E_rel = ⌊650,000 / (16·W·N)⌋, fixed when the release config is built

Cosine, for t ≥ T_w with t′ = t − T_w:
- lr = η_min + (10⁻³ − η_min)·(1 + cos(π t′/T₀))/2
- η_min = 10⁻³ · 0.001 = 10⁻⁶
- T₀ = estimated stepping batches = 8·E_GT, with E_GT = ⌊600,000 / (6·W·N)⌋
- T_mult = 4 (never reached)

**Code:**
- `RT/:1592-1608`
- `XC/config/learning_rate_scheduler.py:51-90,141-147`
- GT epoch length `GT/:374-378`

**Check (W = 8 GPUs, N = 1 node; example).**

| Quantity | Value |
|---|---|
| E_rel | ⌊650,000/128⌋ = 5078 |
| T_w | 761 |
| E_GT | ⌊600,000/48⌋ = 12,500 |
| Total steps | 100,000 |
| Warmup | 761 steps = 6.1% of a GT epoch, 0.76% of the run (intended 0.15·12,500 = 1875) |
| lr at t = 761 | 10⁻³ (continuous across the milestone) |
| lr at t′ = 50,000 | 5.0·10⁻⁴ |
| lr at the end (t′ = 99,239 of T₀ = 100,000) | cos(π·0.99239) = −0.999714 → lr = 10⁻⁶ + 0.999·10⁻³·1.43·10⁻⁴ ≈ 1.14·10⁻⁶ |

The warmup ratio is independent of W and N: (0.15·650/16)/(600/6) = 6.1%.

**Pitfalls.**
- T₀ ignores the warmup offset, so the cosine ends slightly above η_min (negligible).
- `optimizer_epsilon` is ignored (F-38).
- The GT finetune variant uses a different schedule (`GT/:676-690`).

---

## Candidate findings

| ID | Cat | Title | Evidence | Status |
|---|---|---|---|---|
| F-47 (rejected as bug) (DD04-C1) | DOC / ARCH | F-47 reassessment. R_{:,0:2}v is the exact rotation of the horizontal last-frame velocity, so the z-shift is geometrically consistent. Its size is \|Δpitch\|·\|v\|·Δt ≈ 2-7 cm at 0.5-2°, 20 m/s, 0.1 s. Suggest downgrading F-47 to "consistent, negligible" | §4; `SD/fusion_head.py:1562-1563` | Derived |
| F-02, F-36 (DD04-C2) | ARCH | Under UW equilibrium (e^{2s*} = 2L/c), any constant factor on a subloss is cancelled: class_loss_weight, dn_loss_weight, the DN class_average_factor (F-02) and uniform post-UW weights (F-36). F-02's "4.5× weaker" therefore holds only until s adapts (≥ ~760 Adam steps). The fix is still right but unlikely to move metrics on its own | §15 | Derived; experiment: log s_i per subloss |
| F-36 (DD04-C3) | CFG | With all 16 emitted fusion sublosses equally weighted and AdamW scale-invariant, `uw_fusion_head_loss_weight` affects training mainly through gradient clipping (`gradient_clip_val=1.0`) and ε, not loss balance | §15; `RT/:1568` | Derived |
| F-124 (DD04-C4) | ARCH | DN noise scales with object size, so for pedestrians (0.6 m) DN negatives are only 0.21-0.30 m from the GT centre, within half a lidar s4 cell and typical localisation error. DN trains rejection of near-perfect small-object queries, which conflicts with the main loss. Hypothesis: lower small-object recall or score. Fix options: floor the noise extent (`noise_trans > 0`), or exclude z / use relative thresholds | §14; `SD/denoising.py:282-304`; `TC/:436-442` | Hypothesis |
| F-124 (DD04-C5) | DOC | DN "effective extent" uses √((l cosψ)² + (w sinψ)²), not the axis-aligned extent l\|cosψ\| + w\|sinψ\|. It under-estimates by up to ~23% for cars at 45° | §14; `SD/denoising.py:282-283` | Code confirmed |
| F-125 (DD04-C6) | ARCH | The Hungarian cost is not normalised by object size or range. 1 m of centre error costs 0.5 for any object, and the −1.25 memory bias equals 2.5 m of x error, which makes memory slots win matches against much better learned queries for small objects | §12 | Derived |
| F-76 (DD04-C7) | PERF | The hybrid mask is B·H·T² booleans, ≈ 222 MB at max 100 GT per frame (T = 2152), with a further per-layer inverted copy inside SDPA | §5 | Derived (memory not measured) |
