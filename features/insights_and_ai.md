# Insights & AI: automated studies and the local AI assistant

Status: 🟡 available on synthetic runs (all suites green); not yet validated on a real capture or with the real local model.

## What it answers
- **Studies (no AI):** "What is unusual in this run, how sure is it, and where do I look?" 675 deterministic studies run over a run (or two runs) and return ranked findings with evidence and deep links.
- **AI assistant:** "Explain this finding / FP / track with the evidence and the docs", answered by the owner's **local** OpenAI-compatible model, with the exact context shown and editable before sending.

## How to use
1. Open the **Insights & AI** tab (pick a run; optionally a run B for comparison studies).
2. **Studies:** filter the catalogue by category, requirement (`needs gt`, `needs temporal`, …), hand-written vs template, or text. Non-applicable studies are greyed out with the reason. *Run all* (≈2-6 s per synthetic run), *Run category* or *Run selected*.
3. **Findings:** ranked by severity (high → info), then magnitude, then evidence level (hypothesis, correlation, observation). Each finding shows metrics, an evidence JSON and example links (`#/investigation?…&det=…`, `#/tracking?…&trk=…`, `#/microscope?…`, `#/compare?…`, `#/player?…`) that open the frame and selection in the other tabs. *Export JSON* downloads the whole result document.
4. **Label review:** the suspicious GT boxes of the run in one table (double labels, class flips, size jumps, track breaks and gaps, outlier sizes, velocity, outside the BEV, no sensor point inside), scored by reason weights. Filter by reason chip (with counts) and minimum score, click a row for the reasons, double-click or Enter to open the box in the workbench, *Download CSV* for the filtered rows. Details: `label_quality.md`.
5. **Prompts:** 371 prompt templates in 11 categories. Placeholders (`{run}`, `{seq}`, `{frame}`, `{det_id}`, `{slot}`, `{slot_kind}`, `{track_id}`, `{gt_id}`, `{cls}`, `{layer}`, `{study_id}`, `{finding_title}`, …) are filled from the current run and selection; edit them, then *Use in chat*.
6. **Chat:** *Build context* assembles the run profile, run summary, ranked study findings, the current selection evidence JSON (detection + analysis, query record with layers and lineage, GT, track) and doc excerpts found by keyword search over `docs/`, `features/`, `scenario_study/` and `AGENTS.md`. Edit the context if needed; *Send to local AI* sends it verbatim. Every answer shows the context that was used. The header badge shows the endpoint status (online / offline / refused).

CLI (from `backend/`): `py -3.13 -B -m gtdebug_backend.studies --runs-dir ../artifacts/runs --run synthetic_baseline [--run-b synthetic_improved] [--category temporal] [--out result.json]`, or `--list` for the catalogue.

## The study catalogue (675 concrete studies)

| Category | Count | Examples |
|---|---|---|
| Query / slot statistics | 12 | slot-kind share and precision, productive slots, persistent FP slots, FNs without a learned anchor in reach (F-13/F-14), reference points outside the BEV (FM-Q06), memory occupancy, decoded top-K saturation (F-01), frame-0 memory stack (FM-T04) |
| Scores and calibration | 11 | ECE (overall / per class / per slot kind), AUROC TP vs FP, F1-optimal threshold sweep, birth-gap band [0.30, 0.35) (FM-T13), score vs IoU (FM-L10) |
| Decoder-layer dynamics | 28 | late layer rise, non-monotonic scores, centre displacement vs the ±10 m clip (F-13), per-layer localisation error, class/yaw flips; template: 5 quantities × 4 slot kinds |
| Sampling and sensor contributions | 36 | **out-of-view leak (F-10 signature: constant non-zero norm floor of invalid cameras)**, leak FP vs TP, FOV border precision, BEV/lidar share, map shares TP vs FP, sample point inside own box, xattn entropy, multi-point spread; template: map group × norm/share × slot kind |
| Self-attention | 6 | mutual attention in duplicate pairs (FM-Q05), self weight, locality per layer, kind mix, FP→TP attention |
| Temporal / memory / tracking | 20 | end reasons and live evictions (F-32), fragmentation, ID switches, birth latency, coasting, ghost tracks, carry-over after GT end (FM-T03), two IDs on one object (FM-T05/06), re-birth gaps (FM-T14), frame spacing (F-99), score vs track age (FM-T12), ego-turn yaw error (FM-T10) |
| Detection errors (GT) | 17 | FP hypothesis mix, unexplained FPs, FN causes, confusion pairs, lateral/longitudinal bias, size bias, yaw flips, velocity error, match-distance sensitivity (F-54), FPs near ego / ignore boxes, world-fixed FP clusters, moving FPs near moving GT (F-49) |
| Duplicates | 7 | rate, slot-kind pairs, score gap, distance sweep, both-tracked pairs, cross-class overlaps |
| Breakdowns (templates) | 467 | `bd.<metric>.by_<dim>[.per_class|.near|.far]`: 27 metrics (recall, FN without candidate / below threshold, precision, 8 FP-hypothesis shares, unexplained, loc/IoU/size/yaw/flip/velocity errors, TP/FP scores, duplicate share, mean score, below-threshold share, no-track share, FOV-single share, out-of-view leak, late rise, centre shift) × 14 dimensions (range, azimuth, side, class, slot kind, score bin, object speed, length, sequence position, ego speed, GT density, output crowding, cameras seeing the box, track age) × filters |
| Sensor data | 10 | point counts / cap hits (F-59), non-finite fields (F-58), constant fields (F-60), field ranges, points inside GT boxes TP vs FN, ego returns, z out of range, empty frames, radar Doppler, sensor support of FPs (needs schema 1.2 `s0.<sensor>.points`) |
| Run comparison | 38 | comparability, totals / per-class / hypothesis / calibration / duplicates / end-reason deltas, frame-by-frame changes; template: 5 metrics × 6 dimensions with disjoint-interval flags |
| Data and label sanity | 23 | 250-box cap (F-98), ignore boxes and origin rows (F-24), GT outside BEV (F-171), z bounds (F-174/175), size outliers, double labels, track gaps, timestamps, poses, GT speed consistency, schema sanity, memory selection, class ids; label review: class flips in a track, size jumps, track breaks, GT without a sensor point inside, the combined suspicious-labels table (see `label_quality.md`) |

135 studies are hand-written, 540 come from templates (breakdown 467, comparison breakdown 29, layer 20, sampling 24). Each study has `id, title, category, description, requires, params, how_to_read, next_steps, refs` (F-/FM-/DC-/OPP-/SC- ids). Findings are `{severity, title, level, metrics, evidence, examples[{label, link}], score}`.

**Breakdown statistics:** rates use Wilson 95 % intervals, means a normal interval; a bin is flagged only when its interval lies on the bad side of the run-wide value and it has at least `min_n` (8) samples. Severity is capped by bin size (n < 20 → low, n < 50 → at most medium). With hundreds of comparisons some flags are expected by chance: read *n* and the interval.

## What it needs
- **Requirements** (each study declares them; unsupported → `skipped (reason)`): `gt`, `tensors`, `layer_tensors`, `sampling_tensors` (capture level detailed), `self_attention`, `temporal`, `tracks`, `xattn`, `multi_point`, `radar_slots`, `ego_pose`, `multi_frame`, `cameras`, `sensors` (schema 1.2), `run_b`, `ignore_boxes`.
- Verified without exceptions on: synthetic baseline / improved (GT profile), release (P = 4, radar slots, xattn), nontemporal, a no-GT run, crafted sensor / tensor-less / schema-1.0 bundles, and `synthetic_sensors(_nogt)` when present.
- **AI:** `config/ai.toml` — `base_url = "http://127.0.0.1:8081/v1"`, `model`, `timeout_s`, `health_timeout_s`, `max_context_chars`, `temperature`, `max_tokens`, `allow_remote = false`, plus `[retrieval]` roots and excerpt sizes.

## API (`/api/x/insights/…`)
| Method & path | Returns |
|---|---|
| `GET studies`, `GET studies/{id}` | catalogue / one study |
| `GET applicable/{run}[?run_b=]` | per study: applicable or skip reason (no computation) |
| `POST run` `{run, run_b?, ids?, categories?, query?, params?{score_thr, dist_thr…}, study_params?, force?}` | result document `{content_key, summary, results[], ranked_findings[], seconds, cached}` |
| `GET results/{run}`, `GET export/{run}` `[?run_b=&score_thr=&dist_thr=]` | cached result document (merged over runs with the same content key) / as JSON download |
| `GET labels/{run}[?limit=500&min_score=1&format=csv]` | label review table `{n_gt, n_flagged, share, frames_affected, by_reason, unavailable, rows[…]}` or a CSV download (see `label_quality.md`) |
| `GET prompts`, `POST prompts/render {prompt_id, values}` | library / `{text, missing}` |
| `GET docs/search?q=&k=` | keyword retrieval (debug) |
| `GET config`, `GET health` | sanitised AI config; endpoint status (never raises) |
| `POST context` | `{context, parts[{name, chars, truncated}], chars, max_context_chars, question, system_prompt}` |
| `POST chat {question | messages, context?, run?, selection?, study_ids?, prompt_id?, values?, include?}` | `{answer, context_used, messages_sent, model, base_url, usage, ms}`; 503 `ai_unavailable` (details carry the context) when the endpoint is down; 403 `ai_refused` for a non-local base_url |

**Caching:** results are cached in memory per *content key* = SHA-256 of (registry version, manifest hash, file count/size/mtime of `frames/` and `tensors/`, thresholds, run B signature, study params). Shared tables (detections, GT, frames, tensors per detection slot, tracks) are built once per key.

## Privacy and safety
- The backend refuses any `base_url` whose host is not loopback (`localhost`, `127.x.x.x`, `::1`) unless `allow_remote = true` is set in `config/ai.toml` by the owner. URLs with credentials are refused.
- Requests use a proxy-less opener (environment proxies are ignored) and **refuse redirects**, so a local server cannot bounce data to another host.
- Tests use a mock OpenAI-compatible server on a free local port; they never call the real endpoint.

## Limits
- Studies are rule-based: findings are observations, correlations or hypotheses, never causes. Breakdown flags are not corrected for multiple comparisons.
- Synthetic runs exaggerate some effects (e.g. many short FP tracks make "evicted" counts large; `tt.end_reasons` therefore counts GT-matched tracks only when GT exists).
- Sensor studies sample at most 40 frames per run (parameter `max_frames`); `sd.fp_sensor_support` checks at most 200 FPs per sensor.
- The evidence store (`backend/gtdebug_backend/evidence`) is not used yet; cohort studies live in the Query & Cohorts tab.
- Retrieval is keyword (BM25-like) over markdown sections, not semantic; the context is truncated to `max_context_chars` by fixed shares per part.
- The real local model was not exercised; answer quality depends on it.
- Without the backend (mock mode) the tab shows a notice only.

## Related
`docs/architecture/EVIDENCE_PLATFORM_DESIGN.md` §4 · `docs/ground_truth/deep_dives/DD-08_failure_mode_catalogue.md` (mechanisms → signatures) · `docs/ground_truth/11_findings.md` · `docs/design_study/SUMMARY.md` · `knowledge/prompts/` · `backend/gtdebug_backend/studies/` · `backend/gtdebug_backend/ext/insights.py` · `frontend/js/tabs/ext/insights*.js` · tests `tests/backend/test_studies.py`, `tests/backend/test_insights.py`, `tests/frontend/test_insights.js`.
