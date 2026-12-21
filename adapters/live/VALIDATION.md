# Live what-if server: GPU validation (model machine)

Everything here needs torch, the reference stack and a checkpoint. None of it can run on the workstation: no torch,
and only fakes in `tests/live`. Run the steps in order. Record the outputs in `integration_package/docs/` and the
verdict in `roadmap/BACKLOG.md` (W19).

Before and after: `py -I -B tools/integrity/integrity.py verify` (reference unchanged).

## L0 Start and safety (no model call needed beyond loading)

1. Run `--host 0.0.0.0`. It must fail with "refusing to bind" before the model loads.
2. Start normally (`--host 127.0.0.1 --port 8790 --sequences <one> --max_frames 20`).
3. `curl -H "Host: other.example" 127.0.0.1:8790/v1/health` must return 403. Without the header it must return
   200.
4. `--output-root` pointing into the reference must fail with SafetyError. So must a path outside the workspace.
5. The start log prints the bind address. `ss -ltnp | grep 8790` must show `127.0.0.1:8790` only.

## L1 Baseline replay equals the capture

1. Capture the same sequence with
   `run_capture --level explain --sequences <same> --max_frames 20` (same config, checkpoint, precision).
2. Open a session (`POST /v1/sessions {run, seq, frame: 10}`) and get `GET .../baseline`.
3. The detections above threshold must equal the bundle's detections of frame 10:
   - same slots;
   - `|Δscore| ≤ 1e-3` (bf16 autocast: ≤ 5e-3, as the capture's attribution base check);
   - centres within 1 cm.
4. Note the replay time per frame. It is in `notes`.

## L2 Interventions reproduce the capture's ablations

For 5 FPs with `x.ablate_score` in the bundle:

1. `drop_input {target: <map>, slots: [s]}` must equal `x.ablate_score[s, drop:<map>]` (≤ 1e-3). This goes through
   `attrib._Interventions`.
2. Scale-0 path through `LiveHooks`: send the same drop together with a no-op `scale_input {target: lidar,
   scale: 1}`. Two scale items force the `LiveHooks` path. It must equal step 1 (≤ 1e-3).
3. `reset_memory_slot [s]` must equal `x.ablate_score[s, no_prev_query]` for memory slots.
4. `drop_input {target: radar}` with `slots: null` must equal `drop:radar_global` when the capture has it.

## L3 Reference points, injection, attention mask

1. `move_ref {slot: s, xyz: <its own ref_point>}`: unchanged within 1e-3. This proves the normalisation
   (`PositionRescaler` inverse) and the hook indices (radar prefix, `_query_embedder` learned index) are right.
2. Move a learned slot by 2 m. `slots[s].new[0].center` must move by about 2 m. Other slots change only through
   self-attention: their max |Δscore| is small and reported.
3. `inject_query` at a GT that the model misses (FN):
   - `records[0].slot` is the lowest-score learned slot of the baseline;
   - record whether it detects the GT (measured).
4. `block_attention [[a, b]]` on a duplicate pair:
   - check the boolean mask semantics: True = blocked, the same as `_Interventions._sattn_pre`;
   - `block_attention [[a, a]]` is refused by the protocol;
   - blocking every pair of a slot must equal the `no_self_attn`-like effect qualitatively.

## L4 Temporal: memory chain, stride, ego pose

1. Open a session on a range `[0, 10]`. The server records `cache.chain_ok[seq]`: the head's output memory at t
   equals its input memory at t+1. If it is false, `stride` is listed as unsupported with the reason. Document
   which models fail. In that case memory propagation happens outside the fusion head; extend `fill` to cache what
   happens between the two.
2. `stride 1` over the range must equal the per-frame baseline (sequential replay is exact).
3. `stride 2`:
   - composed `rel_odometry`: check `compose_rel_poses` against the dataset's absolute poses;
   - `relative_ego_pose_timestamps_s` is the sum over the skipped steps;
   - compare detections with a capture of the same data subsampled at stride 2, if the data module allows it.
4. `ego_perturb {translation: [0,0,0], yaw_deg: 0}` must be unchanged. With 1 m only memory-slot centres move at
   layer 0.
5. `clear_memory` on frame t: memory slots behave like a first frame (compare with frame 0 of a sequence).

## L5 Guard and isolation

1. After 100 mixed interventions, `guard.checks` = number of replays and `weights_unchanged` = true. Run
   `param_sha256(head)` at start and end; the two must be equal (add a one-off call in a Python shell).
2. Mutation test (shell only, not committed): register a forward hook that does `p.data.add_(1e-3)` on one
   parameter. The next intervene must return 500 `weights_changed`, and every later request must also fail.
3. `nvidia-smi` memory: with `--cache-device cpu` the GPU memory must not grow with the number of cached frames.
   With `cuda`, note the bytes per frame.
4. Nothing written outside `--output-root` and the run's `_env`: `find / -newer <stamp> -path <reference>` is
   empty, and the integrity check passes.

## L6 Latency

The target is well under a second per intervention. Measure `timing_ms` for:
- a single drop (attribution path);
- a combined plan (LiveHooks);
- `stride 2` over 10 frames;
- a sweep of 4 variants.

If the cross-attention contribution hook dominates, cache `sample_maps` per layer for the session. The inputs are
fixed, so this is safe; validate it against L2.

## Known limits (accepted, documented in the API)

- `calib_perturb` is refused: it needs the encoders re-run.
- The `memory` size and boost change the post-hoc keep only; the model's memory manager is static.
- `move_ref` on memory and radar slots keeps their positional encoding (memory or proposal).
- Detection ids of the bundle are not known to the model server: `det_id` is null and slots are the key.
