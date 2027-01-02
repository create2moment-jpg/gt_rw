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

## Starting the model server (A6000)

1. Evaluate a checkpoint (`sh commands/25_eval_capture.sh`, or Run Control **Evaluate a checkpoint**) on the
   sequences / frames you want to question.
2. Start the server with the same settings: `sh commands/26_live_server.sh` (Run Control **What-if model server**;
   the `EVAL_*` / `SPLIT_SHA` variables are shared). It runs until stopped.
3. In the workbench pick the eval run, open the **What-if** tab and choose **engine: model server**. Opening a
   session runs the encoders once for its frames; every intervention after that re-runs only the head.

## Using the tab

1. Pick a run and frame as usual; the tab follows the global selection. Coming from **FP Backtrace**, the selected
   detection is the target slot (toolbar badge `slot N · kind`).
2. **Pre-roll** (toolbar) opens a session over `[frame − k, frame]`. Temporal effects need it: memory size / boost,
   stride, global sensor drops on earlier frames.
3. **Recorded ego motion** (card at the top, automatic): the ego motion of the focus frame taken from the data,
   never typed in — the ego's own motion prev→curr (forward / left / yaw), the relative transform curr←prev the model
   receives (Δx, Δy, Δyaw), Δt (and Hz), speed and yaw rate, each with its source. Below it the **ego strip** (speed and
   yaw rate over the sequence, line = this frame), the frames with the fastest rotation and Δt gaps as links.
4. Build interventions:
   - presets: **Drop each sensor for this detection** (one replay per sensor group, shown as a table, not stored);
     **Clear memory**; **Inject query here** and **Move this slot** (then click the BEV);
   - **Ego motion** presets, all relative to the recorded motion and all off by default: **No ego compensation**,
     **Ego motion ×0.5 / ×2**, **Drop yaw**, **Δt = 1/15 s**, **Δt = 1/2 s**; with a pre-roll, a scope selector
     (focus frame / all replayed frames); **advanced delta** (disclosure) adds extra motion (dx, dy, Δyaw) on top;
   - sliders and fields: sensor or map scale (this slot / all slots), score threshold, top-k, memory size and boost,
     stride, calibration, block self-attention with a partner slot.
5. **Run**. The result shows:
   - the BEV: baseline dashed, intervened solid, `+` appeared, `×` vanished, arrows for moved boxes, dotted arrows for
     memory reference points moved by an ego / Δt intervention;
   - for ego / Δt interventions: the intervened rel_odometry next to the recorded one, and the **memory reference
     points moved** table (slot, baseline score, propagated reference point before → after, shift);
   - the diff vs baseline: TP/FP/FN counts, appeared / vanished / moved / score Δ / matching changes, GT status
     changes, memory-keep changes;
   - the per-layer score chart of the selected slot;
   - records (which slot an injection replaced, what evidence it found, duplicate suppression) and notes.
6. **History:** click an entry to show it again, **Undo last**, tick two entries to compare them.
   **Export JSON** downloads the whole session.
7. **Leaving the tab does not stop anything** (2026-12-04). The session stays open on the server and a session that
   is still being opened (the model recompute over the pre-roll window) keeps computing; coming back to What-if shows
   the same session, history and result without a recompute. After a page reload the tab picks the server session up
   again (session id kept in the browser's sessionStorage) with its history. Opening another run / sequence / window
   closes the old session (one kept session per page). A model-server restart still loses its sessions.

For the same changes on **every frame of a whole run** (a new run to compare), see the head-only re-run
(features/head_only_rerun.md).

## Fewer queries (head recompute with a changed query count)

Intervention builder → **Fewer queries**: choose a slot group (learned, memory, radar) and how many of its slots stay
on (the first N), **Add**, **Run**. Example: `learned` keep 128 of 256 = the head with half the learned object
queries, every replayed frame (with a pre-roll the memory builds up with fewer queries too). The diff shows TP / FP / FN
before → after, which detections vanished, and the score changes of the remaining ones. Combine with **Top-k** and
**Memory** (size) for the other "smaller model" knobs. Engine *model server* gives measurements on the real model
(`commands/26_live_server.sh`); *synthetic* gives a labelled approximation.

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
| `ego_motion` | `mode` (below), `k` (scale), `translation` / `yaw_deg` (delta), `scope?` | focus (or `all`) | yes (memory reference points moved, location model) | yes (only `rel_odometry` of the head input) |
| `dt_override` | `dt_s` or `hz`, `scope?` | focus (or `all`) | yes | yes (`relative_ego_pose_timestamps_s`) |
| `ego_perturb` | alias of `ego_motion` mode `delta` | focus | yes | yes |
| `calib_perturb` | `target`, `translation`, `rotation_deg` | all frames | yes (misalignment falloff) | **no**: the encoders would have to re-run (clear 422 error) |
| `block_attention` | `pairs` [[a, b]], `symmetric` | focus | yes (needs self-attention top-K in the bundle) | yes (attention mask) |
| `disable_slots` (UI: **Fewer queries**) | `group` + `keep` (the first `keep` slots of the group stay on), and / or `slots` | all frames (or `scope: focus`) | approximation: the switched-off slots leave the output; the others lose the self-attention input they read from them (hypothesis; duplicate suppression is not modelled) | yes: the slots are masked out of self-attention in every decoder layer (no slot attends to them, they attend only to themselves) and removed before top-k / memory keep, i.e. the head run as if those queries did not exist. They still sample features (no effect on the others). They are not carried to the next frame as long as enough other queries stay on |

### Ego motion

The model propagates its memory with the relative odometry `rel = curr_T_prev = inv(T_curr)·T_prev` and
`dt = t_curr − t_prev` (`RelativeEgoMotionData`): `points_curr = rel·p_last`, `v_curr = rel[:2,:2]·v_last`,
`predicted = points_curr + v_curr·dt` (`fusion_head.py` `TemporalPrediction`; zero points are fresh memory and stay
zero). The recorded motion is read from the data:

- synthetic engine: `inv(T_curr)·T_prev` from the frames' `ego_pose` (a captured bundle's poses are chained from the
  model's rel_odometry, so this is what the model received); if the poses are identity, `frame.ego_motion`
  (velocity, yaw rate) integrated over Δt as a constant turn; otherwise the run has **no ego motion** (reported in the
  session notes; the relative modes then change nothing and only `delta` / `dt_override` act). Speed / yaw rate come
  from `frame.ego_motion` when present, else from the pose pair. Δt from the timestamps.
- model server: the `rel_odometry` of each frame's cached head input (recorded during the caching pass).

Interventions, with `rel` = rotation `Rot` and translation `t`, θ its yaw (`adapters/live/gtdebug_live/ego.py`):

| mode | rel' |
|---|---|
| `as_recorded` (default) | rel (no-op: bit-identical to the baseline) |
| `no_compensation` | identity: the memory is not ego-compensated |
| `scale` (`k` 0-4) | rotation `Rz((k−1)θ)·Rot`, translation `k·t` (k = 1 exactly the recording, 0 = no compensation; roll / pitch kept) |
| `zero_yaw` | rotation `Rz(−θ)·Rot`, translation `t` |
| `zero_translation` | rotation `Rot`, translation 0 |
| `delta` (dx, dy, dz ≤ 5 m, Δyaw ≤ 15°) | `P(dx, dy, dz, Δyaw)·rel` (the former `ego_perturb`) |
| `dt_override` (`dt_s` 0.005-5 or `hz` 0.2-200) | dt' = dt_s: the Δt of target-motion prediction (e.g. 1/15 s at 15 Hz inference vs the recorded ~0.467 s of 2 Hz training data) without changing the stride |

At most one `ego_motion` and one `dt_override` per request. `scope: "all"` (needs a range session) applies them on
every replayed frame. Results carry `ego: {frame, recorded, applied}` (readouts) and `memory_shift: {n, max_m,
mean_m, slots: [{slot, ref_base, ref_new, shift_m, score_base}]}`. In the synthetic engine a moved memory slot keeps
its own object's evidence × falloff(shift), its box is pulled back towards its object by the same falloff, and another
object at the new place can take it over (association switch): small shifts change scores smoothly, a shift beyond
~2 m (no compensation in a fast-yaw frame, Δt = 1/2 s on moving targets) loses carried tracks (FN) and can create
FPs. The model server replaces only `rel_odometry` (`relative_ego_poses`, `relative_ego_pose_timestamps_s`,
`relative_ego_poses_curr_to_prev`); the encoders never re-run and the weight guard runs after every replay. Both
engines refuse ego interventions on non-temporal models (422, "no temporal memory").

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

**Batched sweep (W31).** On the model engine, `POST sessions/{sid}/sweep` replays every variant that is one
attribution row (one dropped feature map / sensor group on one slot, or focus-only; no sequence replay) as the rows
of batched head forwards (`ModelEngine.evaluate_many`): `replay_batch` rows per forward (hardware plan, lowered by
the guard cap), inputs expanded along the batch axis, memory state copied per row; CUDA OOM halves the batch. The
engine's first batched replay carries an un-ablated probe row that must reproduce the B = 1 base scores (≤ 1e-3),
else batching switches off for that engine (`GET /v1/guard`: `batched_probe_max_abs`, `batched_fallback`,
`batched_replays`). Per-row outputs come from the same `CaptureHooks` methods called once per row
(`_RowCapture`). Other variants and the synthetic engine evaluate one by one as before. Equivalence vs the
sequential path is tested with fakes (`tests/live/test_batched_replay.py`); the real-model check needs the GPU box.
Both the model server and the backend proxy send `Server-Timing` (`gpu_h2d` / `gpu_compute` / `gpu_d2h` from CUDA
events, `encode`); the backend forwards the model server's stages into its own header (desc "model server: ...").

## Safety

- The model server binds 127.0.0.1 only; another host needs `allow_remote_bind`.
- It answers only loopback `Host` headers.
- It writes only below its output root, never in the reference.
- After every replay it checks the model weights (parameter/buffer fingerprint, no gradients) and refuses further
  work if anything changed.
- The backend proxy accepts only a loopback URL unless `allow_remote = true`. It uses no proxies, refuses redirects
  and rejects credentials in the URL.
