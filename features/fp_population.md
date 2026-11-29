# FP population search by trace signature ✅ (W20; FP Backtrace "Similar FPs", Sparse Internals "FP clusters")

## What it answers
One explained FP becomes actionable when you know it is one of 300 of the same kind. **Which other FPs of the run look
like this one in the evidence chain, and what are the FP populations of the run, how big are they and where do they
concentrate (class, distance, ego motion, slot group)?**

## How it works
1. **Signature** (`backend/gtdebug_backend/explain/signature.py`, `SIGNATURE_VERSION = fp-signature-1.0.0`): the FP
   backtrace (light trace + sensor evidence) of each FP is reduced to
   - ranked factor codes with weights, weight normalised by the strongest factor, kind (measured / hypothesis) and basis;
   - dominant sensor group and the share per group (ablation drops > exact contribution shares > norm excess, the source
     is recorded), ablation Δscore per sensor group;
   - Hungarian margin to the winner of the nearest GT and the deciding term group (box / label / bias; NULL beyond 8 m);
   - rank, rank margin to k, logit margin to the score threshold, class margin;
   - slot group, memory, kept-by-boost (now and along the lineage), lineage lost its GT;
   - layer where the score crossed the threshold, self-attention share there;
   - sensor points in the box per sensor; context: class, distance, nearest same-class GT, ego speed / yaw rate
     (central differences of the ego poses), predicted-track lifetime.
   Batch mode traces every FP once and caches the result in memory by content key (run file signature + analysis
   parameters + signature version).
2. **Distance** (`explain/similarity.py`, documented in its docstring): weighted mean of `factors` (1 − cosine of the
   normalised factor-weight vectors), `top` (top factor differs), `sensor` (½ L1 of the sensor shares), `values` (mean of
   clipped key-value terms: logit margin /1, Hungarian margin /2, crossing layer /(L−1), self-attention share, GT distance
   /4 m, slot group / class / kept-by-boost / never-assigned / deciding term equality, log points per sensor). Default
   weights `factors 0.40, top 0.20, sensor 0.15, values 0.25`; override per request with `w=factors:0.5,top:0.3,...`.
   Parts missing on either side are skipped and the weights renormalised.
3. **Find similar**: all other FPs of the run ranked by distance; top-N with the distance parts, shared factors (top-3 of
   both) and deep links; `n_within` counts those below the threshold (default 0.30).
4. **Clusters** (deterministic, stdlib): group by (top factor, dominant sensor, slot group, near-GT bucket), then merge
   groups greedily by average linkage (≤ 40 highest-score members per group) while the closest pair is below the
   threshold. Cluster ids hash the founding group key. Per cluster: count, share of all FPs, measured share, top factors,
   sensors, slot groups, classes, distance median and bins, ego speed median and turning share (|yaw rate| > 3°/s),
   median key values, cohesion, and examples (highest score, longest-lived track, median score, typical = medoid).
   Synthetic runs add the planted-cause purity (share of the cause's dominant cluster's planted FPs with that cause) and
   completeness.
5. **Evidence store**: `materialize --signatures` adds the `sig:<model>:<match_config>` stage and the `fp_signature`
   table (one row per FP evaluation record; signature columns + cluster id/label/rank/size + `signature_json`), joinable
   via `eval_key` (evaluation_record, fp_forensics), `pred_key` (prediction) and `(seq_id, frame_index)` (frame_state).
   Thresholds come from the match config. Schema: `schemas/evidence_v1.md`.

## How to use
- **FP Backtrace → "Similar FPs" card** (under the verdict): how many FPs of the run are within the threshold, the
  target's cluster, the closest 12 (click → explain that FP), and **Open as cohort**: saves the FP + its similar FPs as a
  cohort in the first evidence dataset version that contains the run (`where` = their frames, `fp_where` = exactly those
  predictions, `fp_mode = predicate`) and opens Query & Cohorts → Cohort metrics. **FP clusters →** jumps to the table.
- **Sparse Internals → run aggregates → "FP clusters by trace signature"**: the cluster table with context, example
  links (open in FP Backtrace) and a `cohort` button per cluster.
- **SQL** (Query & Cohorts, examples `fp_clusters`, `fp_signature_factors`, `fp_signature_radar_far`):
  ```powershell
  py -3.13 -I -B backend\gtdebug_backend\evidence\__main__.py materialize --runs synthetic_explain synthetic_explain_a --dataset-version synthetic_explain_v1 --signatures
  py -3.13 -I -B backend\gtdebug_backend\evidence\__main__.py query --dataset-version synthetic_explain_v1 --sql "SELECT model_id, cluster_rank, cluster_label, COUNT(*) FROM fp_signature GROUP BY model_id, cluster_id ORDER BY 1, 2"
  ```
- Routes (`/api/x/explain/runs/{run}/`): `signatures`, `fp-clusters[?thr&w]`, `frames/{seq}/{i}/signature?det=`,
  `frames/{seq}/{i}/similar?det=&n=&thr=&w=`.

## Verified on synthetic data
`synthetic_explain` (185 FPs, 99 planted): 13 clusters; every planted cause lands in one cluster with purity 100 % and
completeness 100 % (radar ghost → `radar_driven · radar-dominant · radar slots`, camera-only → `camera_driven`,
duplicate, late self-attention, localisation, memory carry-over, top-k edge). `synthetic_explain_a` (variant a, 378 FPs)
also 100 %. Test: `tests/backend/test_explain_population.py` asserts purity ≥ 0.9 per planted cause, ≥ 90 % of the planted
neighbours among the 5 nearest share the cause, and the same purity in the materialised `fp_signature` table.

## Without explain tensors
Signatures are **hypothesis-only** (`explain_captured = false`; rule-based factors, norm-excess sensor shares, no
ablation / matching values) and the UI says so (dashed verdict box, label). Similarity and clusters still work, on
weaker evidence.

## Limits
- Factor weights are heuristics; the distance is a reading aid for "looks alike in the evidence chain", not a metric of
  causal identity. Weights and threshold are configurable; results change with them.
- Signatures use light traces (lineage limited to 4 ancestors, so `lineage_gt_lost` only sees the recent past).
- The in-memory cache holds 8 runs × parameter sets; the first call on a run traces every FP (~25 ms per FP).
- Batch signatures stop at 5000 FPs per run (`truncated`); clustering is quadratic in the number of initial groups.
- "Open as cohort" encodes explicit FP keys in the predicate (≤ 3800 characters, truncated beyond, flagged) and needs
  the run in a materialised dataset version. FP keys are model-specific: in a two-model cohort evaluation model B's
  FPs are selected by the same `(seq, frame, det_id)` keys, which do not denote the same objects.

## Related
`features/fp_backtrace.md`, `features/trace_diff.md`, `features/query_and_cohorts.md`, `features/sparse_internals.md`
