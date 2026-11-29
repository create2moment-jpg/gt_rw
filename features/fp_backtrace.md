# FP backtrace ✅ (ext tab "FP Backtrace")

## What it answers
For one detection (usually a false positive): **why did it happen and what contributed?** It walks back from the outcome to
the output cut, the query's origin and memory lineage, the per-layer evolution, where the query sampled, what each sensor
contributed (exact shares and ablations), who it attended to, how Hungarian matching treated it, what it did to the next
frame's memory, and what the sensor data in the box says. The verdict ranks contributing factors with weights and says
which are measured and which are hypotheses.

## How to use
1. Open **FP Backtrace**. By default it explains the highest-score FP of the frame. It also follows the store's
   selection: pick a detection anywhere (BEV, tables), use the picker / `◀ FP` / `FP ▶` / `top FP`, or click
   **"Explain this detection →"** in the FP / FN Investigation detection card. Selecting a query slot that is not decoded
   explains the slot (status `NOT_DECODED`, e.g. an FN near-miss).
2. Read the **verdict** first: ranked factors (bar = weight relative to the strongest, solid = measured, hatched =
   hypothesis), the next checks, and related findings (F-ids, context only).
3. Follow the **timeline** (links 1-11 of `docs/architecture/EXPLAIN_DESIGN.md` §3). Each card is tagged
   `measured` (solid border), `hypothesis` (dashed) or `missing` (dotted, with the capture flag that would provide it),
   and has deep links into the Sampling Microscope, Self-attention, Tracking, Queries, Sensor Player and Sparse Internals.
   - 2 Output stage: position against the score threshold (logit margin) and the top-k cut, class margin (top-2 logits).
   - 3 Query origin: slot group, reference point; for memory slots the clickable lineage (status colour per frame,
     `⇡boost` = kept in memory only by the active-track boost). Clicking a node jumps to that frame and slot.
   - 4 Layer evolution: score sparkline with the threshold, cross- vs self-attention update size per layer, the layer
     where the score crossed the threshold and which update drove it.
   - 8 Matching: this slot vs the slot that won the nearest GT, cost terms side by side with the margin per term.
   - 10 Sensor evidence: points per sensor in the box, expected lidar count, Doppler consistency, player hints.
4. **Similar FPs** card (under the verdict, W20): FPs of the run ranked by trace-signature distance, the FP cluster of
   this one, "Open as cohort" (saved cohort in Query & Cohorts) — `features/fp_population.md`.
5. **diff vs run B** (toolbar, W21; also the "diff" link on Compare's improved / regressed rows): the same object aligned
   in the global run B, the evidence chains diffed link by link and ranked by magnitude — `features/trace_diff.md`.
6. Side views: **contribution waterfall** (per layer and map, signed, running total; gradient × input in logit units
   when attributions exist, else contribution share × update size, else sensor norms as a hypothesis), **ablation bars**
   (Δscore per ablation), **BEV mini-map + camera thumbnails** with the sample points per layer, the box, nearby GTs and
   the Hungarian winner.

## Factors
| Code | Measured basis | Fallback (hypothesis) |
|---|---|---|
| `radar_driven` / `camera_driven` / `lidar_driven` | ablation drop × dominance among sensor ablations; else exact contribution shares | sampled-norm excess over the frame median (in-view cameras only) |
| `memory_carryover` | `no_prev_query` ablation drop; lineage: GT lost, kept by boost | memory slot whose lineage lost its GT |
| `duplicate` | same-class GT within the match distance was won by another slot in Hungarian (margin) | another detection took the GT in the metric matching |
| `localization` | GT within (dist_thr, loc_max]; Hungarian winner decided by the box terms (box share of the margin) | rule on the distance |
| `late_selfattn` / `late_crossattn` | crossing layer > 0, self-attention share of the update there, `no_self_attn` ablation | `late_layer_rise` from per-layer scores only |
| `topk_edge` | logit margin to the score threshold or rank margin to k | — |
| `class_confusion`, `ignore_region`, `background`, `fov_border` | — | existing hypothesis rules (weights ≤ 0.5) |

Rule weights are capped at 0.5 so measured evidence ranks first when it exists. Weights compare factors within one trace.

## What it needs
- Always: detections; GT for TP/FP (without GT the outcome link is `missing`, GT rules are dropped).
- `standard`/`detailed` capture: per-layer scores, sample points, sensor norms, self-attention top-K.
- Schema 1.3 explain capture (`run_capture --level explain` or `--explain-logits`, `--explain-matching`,
  `--explain-contrib`, `--explain-dn`, `--explain-attrib`, `--explain-top K`): logits, top-k funnel, memory boost,
  Hungarian costs, exact contributions, ablations. Contract: `docs/architecture/EXPLAIN_DESIGN.md` §2, `schemas/README.md`.
- Sensor points (schema 1.2) for link 10.
- Backend: `GET /api/x/explain/runs/{run}/frames/{seq}/{i}/trace?det=<id>|slot=<n>` (`backend/gtdebug_backend/explain/`).

## Verified on synthetic data
`tools/synth/make_synthetic_run.py --profile explain --explain --sensors` plants FPs with known causes
(`manifest.synthetic.planted_causes`: radar ghost, camera-only hallucination, memory carry-over kept by boost,
duplicate, late rise via self-attention, localisation lost on the box terms, threshold edge). On
`artifacts/runs/synthetic_explain` the trace's top factor equals the planted cause for 99 of 99 planted FPs; the backend
test asserts ≥ 90 % (`tests/backend/test_explain.py`). The run passes the capture's bundle checker
(`adapters/capture/gtdebug_capture/explain/report.py`).

## Limits
- The synthetic explain tensors come from a simple additive logit model, so ablations, shares and gradients agree by
  construction. On real captures they can disagree (non-linear head); the trace shows all of them side by side.
- Factor weights are heuristics over measured numbers, not probabilities, and factors are not exclusive.
- Ablations exist only for the attributed slots (`x.slots`: FPs ≤ 64 + 16 TPs per frame); other slots fall back to
  contribution shares.
- Hungarian costs are stored only for the GT rows of `m.cost` (dense, or the 8 cheapest per slot); a margin needs both
  slots to store the GT.
- The synthetic top-k edge is planted at the score-threshold cut: with k = 256 and few objects the rank cut is never
  reached by real FPs.
- Findings are linked by a curated map (`knowledge/explain_factors.json`) and title keywords: context, not proof.

## Related
- `features/fp_population.md` (signatures, similar FPs, clusters), `features/trace_diff.md` (run A vs B)
- `features/sparse_internals.md`, `features/fp_fn_investigation.md`, `features/sampling_microscope.md`
- `docs/architecture/EXPLAIN_DESIGN.md`
