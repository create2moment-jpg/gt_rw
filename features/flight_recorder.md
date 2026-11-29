# Flight recorder ✅ (ext tab "Flight Recorder", W22)

## What it answers
For a long run, or a GT-less online run (1v5r at 15 Hz), **where did something suspicious happen, and what did the
model do around it?** The capture keeps a ring buffer of the last `pre` frames, evaluates cheap triggers on every frame
and writes the frames around a firing trigger at full level (other frames at `standard` level, or dropped). The tab
shows every trigger event of the run on one timeline, the persisted windows, per-trigger statistics, and can follow a
run that is still being written.

## How to use
1. Open **Flight Recorder** (nav "FR") with the run selected in the header.
2. **Event timeline** (all sequences, one lane per trigger): shaded spans are windows; the strip below shows which
   frames were written at full level (bright) or background level (dim). Hover for the event summary.
   - Toggle triggers with the chips (counts per trigger), `all` / `none`.
   - Click a tick: jumps to the event's frame and selects its slot / track in every tab (the shell fills in the
     detection). Click elsewhere: jumps to that frame. The selected event bar offers **FP Backtrace →**,
     **Microscope →**, **Tracking →**, **Detections →**.
3. **Windows** and **Events** tables: click a row to jump. Events show value / threshold and the summary; synthetic
   runs mark planted anomalies.
4. **Per-trigger statistics**: count, frames, windows, rate per 1000 frames, value min / median / max, threshold,
   configured parameters; click a row to show only that trigger.
5. **follow live** (toolbar): polls the tail every 1 / 2 / 5 s and appends new frames and events (the capture state
   from `progress.json` is shown as a badge). **jump to newest** moves the global frame to the newest written frame.

## Triggers
| id | fires when |
|---|---|
| `unsupported_birth` | a track is born with < N sensor points in its box and score ≥ thr |
| `score_spike` | a slot's score rises by ≥ Δ within one frame without a matching GT (or without GT) |
| `sensor_disagreement` | one sensor carries ≥ share of the sampled evidence while the other modalities see < N points |
| `kept_by_boost_fp` | a slot kept in memory only by the active-track boost, below thr for ≥ k frames |
| `ego_yaw_spike` | \|ego yaw rate\| ≥ thr deg/s |
| `track_flicker` | the same track toggles ≥ n times within w frames |
| `fp_burst` | FP count (GT) or new-track count (no GT) in a frame ≥ thr |
| `custom` | a Python predicate given by import path |

## What it needs
Schema 1.4 (`docs/architecture/RECORDER_PATCHES_DESIGN.md` §1): `manifest.source.recorder`, `events.jsonl` in the run
root, frame JSON `recorder: {level, events}`; for following a running capture also `frames.jsonl` + `progress.json`
(written by the capture with `--recorder`). Without any of them the tab says "no recorder data"; follow live still
tails new frames of any run.

Backend `/api/x/recorder/` (`backend/gtdebug_backend/ext/recorder.py`, logic in `recorder/`):
`runs` (mtime / counts for change detection), `runs/{run}`, `runs/{run}/events?trigger=&seq=&from=&to=&limit=&offset=`,
`runs/{run}/windows`, `runs/{run}/stats`, `runs/{run}/levels`, `runs/{run}/tail?since=&events_since=`.
The tail picks up frame files written after the last manifest flush (`Run.refresh_frames`), so every route can read
them; windows are derived from the events (pre / post, merged) until the final manifest lists them.
`/api/runs` reflects new runs and manifest flushes without a backend restart.

## Synthetic data
`artifacts/runs/synthetic_recorder`: 1v5r-like profile `online` (1 front camera + 5 radars, no lidar, 15 Hz, no GT,
active-track boost), 2 × 400 simulated frames, pre = post = 10, background `standard`, feature patches in full frames.
Every trigger type fires; planted anomalies (FP burst, flickering track, camera-only hallucination) are listed in
`manifest.synthetic.recorder.planted`.

```powershell
py -3.13 -I -B tools\synth\make_synthetic_run.py --out artifacts/runs/synthetic_recorder --seed 31 --variant c --profile online --sequences 2 --frames 400 --sensors --no-gt --recorder --recorder-pre 10 --recorder-post 10 --patches --patch-max-slots 6
# replay it as a run that is still being written (then open it with "follow live")
py -3.13 -I -B tools\synth\append_live.py --src artifacts/runs/synthetic_recorder --out artifacts/runs/synthetic_recorder_live --interval 0.5
```

## Limits
- The header's frame slider and the bottom timeline read the manifest once per run / sequence switch: while following,
  newly arrived frames are reachable from the Recorder tab (and every tab renders them), and the slider catches up on
  the next run / sequence switch or reload.
- Synthetic triggers (`tools/synth/recorder_synth.py`) are a simulation of the capture's triggers, with the same ids
  and the same event / window layout; thresholds are illustrative.

## Related
`docs/architecture/RECORDER_PATCHES_DESIGN.md`, `adapters/capture/` (recorder), `features/feature_patches.md`,
`features/fp_backtrace.md`, `features/synthetic_runs.md`.
