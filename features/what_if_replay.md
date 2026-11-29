# What-if replay (live interventions) — W19

**Tab:** What-if (`#/whatif`) · **Backend:** `/api/x/live/` (`backend/gtdebug_backend/ext/live.py`) ·
**Model server:** `adapters/live/` · **API:** `gtdebug.live/1`

The FP backtrace says "lidar drove it" or "it lost matching on the box term". The next question is always
"what if…". This feature answers it without a new capture run: the fusion head is re-run on cached head inputs with
one or more interventions, and you get the new head output plus a diff against the baseline.

## Two engines, one API

| Engine | Where | What it is |
|---|---|---|
| `synthetic` (default) | in the workbench backend, any run with per-layer scores | additive logit model per slot, reconstructed from the bundle (`x.ablate_score`, `q.layer.contrib`, update deltas) as in `tools/synth/explain_synth.py`. Effects are plausible and consistent with the captured evidence, but they are **not measurements** (results are tagged *hypothesis*). |
| `model` | the model machine, `adapters/live` (`run_live_server`) | the real model: head-only replay from cached `FusionHeadInput` (encoders run once), reusing the capture's attribution replay. Results are measurements. The backend proxies to it (`config/live.toml`, localhost only). |

## Using the tab

1. Pick a run and frame as usual; the tab follows the global selection. Coming from **FP Backtrace**, the selected
   detection is the target slot (toolbar badge `slot N · kind`).
2. **Pre-roll** (toolbar) opens a session over `[frame − k, frame]`. Temporal effects need it: memory size / boost,
   stride, global sensor drops on earlier frames.
3. Build interventions:
   - presets: **Drop each sensor for this detection** (one replay per sensor group, shown as a table, not stored);
     **Clear memory**; **Inject query here** and **Move this slot** (then click the BEV);
   - sliders and fields: sensor or map scale (this slot / all slots), score threshold, top-k, memory size and boost,
     stride, ego pose, calibration, block self-attention with a partner slot.
4. **Run**. The result shows:
   - the BEV: baseline dashed, intervened solid, `+` appeared, `×` vanished, arrows for moved boxes;
   - the diff vs baseline: TP/FP/FN counts, appeared / vanished / moved / score Δ / matching changes, GT status
     changes, memory-keep changes;
   - the per-layer score chart of the selected slot;
   - records (which slot an injection replaced, what evidence it found, duplicate suppression) and notes.
5. **History:** click an entry to show it again, **Undo last**, tick two entries to compare them.
   **Export JSON** downloads the whole session.

## Interventions (`op`)

| op | fields | scope | synthetic | model server |
|---|---|---|---|---|
| `drop_input` / `scale_input` | `target` (map id, `camera_all`, `lidar`, `radar`), `scale` (0 = drop), `slots` (null = all) | all frames, or focus frame when `slots` is given | yes | yes (exact per-map contributions removed in every layer; one drop on one slot or globally goes through the attribution replay itself) |
| `clear_memory` | — | focus | yes | yes (memory content zeroed = a fresh learned query) |
| `reset_memory_slot` | `slots` (memory slots) | focus | yes | yes |
| `move_ref` | `slot`, `xyz` | focus | yes (location model) | yes (sampling location + box anchor; positional encoding too for learned slots) |
| `inject_query` | `xyz`, `cls?` | focus | yes | yes (replaces the lowest-score learned slot; recorded) |
| `score_threshold` / `top_k` | `value` | post-processing | yes | yes |
| `memory` | `size` (≤ the model's), `boost` | all frames | yes (keep, then the next frames' memory) | keep recomputed post-hoc; the model's own memory manager is static |
| `stride` | `value` (1-30) | all frames, needs a range | yes (memory decay and lag) | yes, if the memory-chain check holds (sequential head replay with composed ego poses) |
| `ego_perturb` | `translation` [m], `yaw_deg` | focus | yes (memory slots relocated) | yes (`rel_odometry` of the focus frame) |
| `calib_perturb` | `target`, `translation`, `rotation_deg` | all frames | yes (misalignment falloff) | **no**: the encoders would have to re-run (clear 422 error) |
| `block_attention` | `pairs` [[a, b]], `symmetric` | focus | yes (needs self-attention top-K in the bundle) | yes (attention mask) |

An intervention the model cannot do returns HTTP 422 `unsupported_intervention` with `details.op` and
`details.reason`, for example "the model has no temporal memory" or "this model has no radar feature map". The tab
disables those buttons and shows the reason as a tooltip.

## Planted-cause checks (synthetic explain runs)

These are tested in `tests/backend/test_live.py`:

- dropping radar (this slot or all slots) kills every planted `radar_ghost` FP; dropping lidar does not;
- dropping the cameras kills `camera_only`;
- clearing memory kills `memory_carryover`; so does turning off the track boost on the previous frame
  (range session);
- moving a `localization` FP's query onto its GT makes it a TP, and the GT goes FN → TP; injecting a query there
  does the same;
- blocking the partner kills most `late_selfattn` FPs, with the change in the last layer.

## API

See `adapters/live/README.md` (API section) for routes, request and response shapes. Response essentials:
`detections` (top-k ∩ threshold, with `status` TP/FP and `gt_id`), `gt`, `counts`, `funnel`, `memory`, `baseline`,
`diff`, `slots` (per-layer score and centre of watched slots), `records`, `params`, `sequence`, `notes`, `guard`
(model server: weights unchanged) and `timing_ms`.

## Safety

- The model server binds 127.0.0.1 only; another host needs `allow_remote_bind`.
- It answers only loopback `Host` headers.
- It writes only below its output root, never in the reference.
- After every replay it checks the model weights (parameter/buffer fingerprint, no gradients) and refuses further
  work if anything changed.
- The backend proxy accepts only a loopback URL unless `allow_remote = true`. It uses no proxies, refuses redirects
  and rejects credentials in the URL.
