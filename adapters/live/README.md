# gtdebug live what-if server (W19)

Runs on the model machine next to the capture adapter. It holds the model and the cached head inputs of selected
frames (the encoders run once), and answers interventions with the re-run head output plus a diff against the
baseline. The workbench backend proxies to it (`config/live.toml`; engine `model` in the What-if tab). The same
protocol, session store and routes back the workbench's synthetic engine (`backend/gtdebug_backend/live`).
User guide: `features/what_if_replay.md`. GPU validation: `VALIDATION.md`.

| Module | Role | Torch |
|---|---|---|
| `gtdebug_live/protocol.py` | API version, intervention validation, post-processing (top-k, threshold, memory keep), matching vs GT, diff | no |
| `gtdebug_live/ego.py` | recorded relative ego motion (readout, strip) and the ego interventions (`ego_motion` modes, `dt_override`), memory propagation math | no |
| `gtdebug_live/sessions.py` | sessions, baseline cache, history, undo, compare, sweep, export | no |
| `gtdebug_live/routes.py` | route table shared with the backend | no |
| `gtdebug_live/server.py` | stdlib `http.server`, `/v1/...`, loopback-only Host guard | no |
| `gtdebug_live/safety.py` | bind-host check, output root, weights-unchanged guard | lazily |
| `gtdebug_live/model_engine.py` | model load (as `run_capture`), head-input cache, replay hooks | lazily |
| `gtdebug_live/run_live_server.py` | CLI | lazily |

Reuse, not forks:
- model build, data and GT come from `gtdebug_capture.run_capture` (`build_config`, `build_inference_module`,
  `load_weights`, `iterate_batches`, `transfer`, `extract_gt`, `model_fields`);
- per-layer outputs come from `CaptureHooks` (level standard);
- the exact per-map contributions come from `explain/contrib.py`;
- the replay helpers come from `explain/attrib.py`: `_Interventions` for single drops, `param_fingerprint`,
  `assert_unchanged`;
- `tree_clone` comes from `explain/dn.py`, and the state fingerprint from `explain/runtime.py`.

## Run

```
# on the GPU machine, from the workspace root (never inside the reference)
PYTHONPATH=adapters/capture:adapters/live python -B -m gtdebug_live.run_live_server \
    --checkpoint /path/model.ckpt --sequences <seq name> --max_frames 40 [--port 8790] [--cache-device cpu]
# on the workstation
ssh -L 8790:127.0.0.1:8790 gpu-host      # config/live.toml: model_server_url = "http://127.0.0.1:8790"
```

All `run_capture` options apply: config, data, device, precision, `--task`. Live options:

| Option | Default | Meaning |
|---|---|---|
| `--host` | `127.0.0.1` | bind host |
| `--port` | `8790` | bind port |
| `--allow-remote-bind` | off | explicit override for a non-loopback bind host |
| `--output-root` | `artifacts/live` | session exports; must be inside the workspace |
| `--cache-device` | `cpu` | where cached head inputs live between replays |
| `--live-config` | `config/live.toml` | defaults for the options above (`[server]` section) |

The run id of the sessions is `--run_id`, or `--config_name` when not given. Sequence ids are the capture's
sanitized sequence names, and frame indices count from the sequence start, as in the bundle. So a session on a
captured bundle's frame points to the same frame.

## API (`gtdebug.live/1`)

The model server serves the API under `/v1/`; the backend serves it under `/api/x/live/`. Errors use the envelope
`{"error": {"status", "code", "message", "details"}}`:

| Status | Code | Meaning |
|---|---|---|
| 400 | `bad_intervention` / `bad_request` | malformed request |
| 404 | `not_found` | unknown session, run, sequence or frame |
| 409 | `conflict` | e.g. undo on an empty history |
| 422 | `unsupported_intervention` | `details: {op, reason}` |
| 403 | `forbidden` | Host header or output path refused |
| 500 | `weights_changed` | the weight guard tripped; restart the server |

Proxy-specific errors from the backend: `live_refused` (403), `live_unavailable` (503).

| Method | Path | Body / query | Returns |
|---|---|---|---|
| GET | `info` (or the root) | | `api_version`, engines, ops with default scope, limits, routes |
| GET | `health` | | `{ok, api_version}` |
| POST | `sessions` | `{run, seq, frame}` or `{run, seq, frames: [a, b], focus?}`; backend also takes `engine` (`synthetic` or `model`) | the session: `id`, `frames`, `focus`, `model` (normalised model info), `unsupported` ({op: reason}), `notes` |
| GET / DELETE | `sessions/{sid}` | | the session / `{deleted}` |
| GET / POST | `sessions/{sid}/baseline` | `frame?`, `dist_thr?`, `watch?` | a result without interventions |
| POST | `sessions/{sid}/intervene` | `{interventions: [...], frame?, label?, watch?: [slots], dist_thr?}` | a result, stored in the history (`history_id`) |
| POST | `sessions/{sid}/sweep` | `{variants: [{label, interventions}], slot?, frame?}` | `rows` (counts, diff sizes, the slot's score and status), not stored |
| GET | `sessions/{sid}/history` | | history rows |
| GET | `sessions/{sid}/history/{hid}` | | one stored result |
| POST | `sessions/{sid}/undo` | | the remaining history |
| GET | `sessions/{sid}/compare` | `?a=h1&b=h2` | diff of entry b vs entry a (same frame) |
| GET | `sessions/{sid}/export` | | `{api_version, kind: "gtdebug.live.session", session, history: [full results]}` |
| POST | `sessions/{sid}/export/save` | | model server only: writes the export into `<output root>/exports/` |

### Interventions

Each intervention is a JSON object `{"op": ..., ...}`; at most 32 per request. `scope` is set during
normalisation:
- `focus`: the focus frame only;
- `all`: every replayed frame of a range session;
- `post`: post-processing only, no replay.

An optional `"scope"` (or the older `"frames"`): `"focus" | "all"` overrides the scope. `ego_motion` and
`dt_override` may each appear once per request; both need a temporal model (422 otherwise).

| op | Fields |
|---|---|
| `drop_input` | `target`, `slots?` |
| `scale_input` | `target`, `scale` (0-4), `slots?` (null = every slot) |
| `clear_memory` | — |
| `reset_memory_slot` | `slots` (memory slots only) |
| `move_ref` | `slot`, `xyz` (ego metres, inside the BEV range) |
| `inject_query` | `xyz`, `cls?`. Replaces the lowest-score learned slot; the replaced slot is in `records` |
| `score_threshold` | `value` (0-1) |
| `top_k` | `value` (1..N) |
| `memory` | `size?` (≤ the model's memory size, static shapes), `boost?` (bool) |
| `stride` | `value` (1-30); > 1 needs a range session |
| `ego_motion` | `mode`: `as_recorded` (default, no-op) \| `no_compensation` \| `scale` (`k` 0-4) \| `zero_yaw` \| `zero_translation` \| `delta` (`translation` [m, ≤ 5], `yaw_deg` ≤ 15); relative to the recorded rel_odometry, formulas in `gtdebug_live/ego.py` |
| `dt_override` | `dt_s` (0.005-5) or `hz` (0.2-200): the Δt the head uses for target-motion prediction |
| `ego_perturb` | alias of `ego_motion` mode `delta` (`translation`, `yaw_deg`) |
| `calib_perturb` | `target`, `translation` [m, ≤ 1], `rotation_deg` [roll, pitch, yaw] (≤ 5) |
| `block_attention` | `pairs` [[a, b], ...], `symmetric` (default true) |

`target` is a feature-map id or one of `camera_all`, `lidar`, `radar`. A group that does not exist in the model
returns 422 with the reason.

### Result

```
{api_version, engine, session, history_id?, frame: {seq, index}, interventions (normalised), described, records,
 params: {score_threshold, top_k, memory_size, memory_boost, stride, dist_thr},
 detections: [{slot, rank, score, cls, center, size, yaw, kind, det_id, status: TP|FP, gt_id}],
 gt: [{id, cls, status: TP|FN|IGNORED, slot}], counts: {tp, fp, fn, detections},
 funnel: {slots, top_k, above_threshold, score_threshold, by_group, topk_min_score},
 memory: {size, boost, kept, kept_by_boost, kept_by_boost_slots} | null,
 baseline: {detections, counts, funnel, memory},
 diff: {appeared, vanished, moved, score_changed, matching_changed: [entry], gt_changes, memory: {added, removed},
        counts: {tp|fp|fn|detections: {base, new, delta}}, n: {...}},
 slots: {"<slot>": {slot, kind, base: [{layer, score, center}], new: [...], kept_base, kept_new}},
 sequence: [replayed earlier frames], notes, guard: {weights_unchanged, checks} | null, timing_ms,
 ego: {frame, recorded: readout, applied: readout | null} | null,
 memory_shift: {frame, n, max_m, mean_m, slots: [{slot, ref_base, ref_new, shift_m, score_base}], order} | null}
```

A session also carries `ego: {focus: readout, strip: [{index, dt_s, speed_mps, yaw_rate_dps, dyaw_deg,
displacement_m, identity, first}], has_motion, window, engine_source}`. A readout (`ego.readout`) is
`{rel (curr<-prev 4x4), dt_s, hz, dx, dy, dz, dyaw_deg (curr<-prev), ego_dx, ego_dy, ego_dyaw_deg (the ego's motion
prev->curr), displacement_m, speed_mps, yaw_rate_dps, identity, first, source, rates_source}`. The model server's
recorded ego motion is the rel_odometry of the cached head inputs (`source`: "rel_odometry of the head input").

Detections are the top-k slots whose score is at least the threshold. Matching is greedy same-class centre
distance (< `dist_thr`, default 2 m), the same rule as the backend metrics. A diff entry is keyed by slot:

```
{slot, cls, kind, det_id, score_base, score_new, delta, shift_m, center_base, center_new, status_base, status_new,
 gt_base, gt_new}
```

`slots` holds the requested `watch` slots, the moved and injected slots and the slots in the diff (at most 48).

## Safety

- **Bind:** `127.0.0.1` / `localhost` / `::1` only (`safety.check_bind_host`). `0.0.0.0` or a LAN address is
  refused before the model loads. Requests with a non-loopback `Host` header get 403, which guards against
  DNS rebinding.
- **Writes:** only through `OutputRoot`. Paths are resolved and must stay inside the root. The root must be inside
  the workspace and outside the reference project. Isolation (redirected caches, no bytecode) is `run_capture`'s.
- **Weights:** `WeightGuard` fingerprints all parameters and buffers at start and checks them after every replay,
  and also checks that no gradients were written. A change raises `weights_changed` and the server refuses all
  later work. Replays run under `no_grad`, eval mode, with temporary hooks removed in `finally`. Nothing calls
  `.backward()` or creates an optimizer.

Tests: `py -3.13 -I -B tests\live\run_tests.py` (fakes, no torch) and `tests/backend/test_live.py` (API contract,
synthetic engine, proxy).
