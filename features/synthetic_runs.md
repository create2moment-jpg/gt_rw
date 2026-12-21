# Synthetic runs ✅

## What it answers
Can I try, demo or develop the workbench without any model, GPU or dataset — and test the tools at production-like
data scale (5 native-resolution cameras, ~400k-point lidar, 30k / 100k-point radar, thousands of frames)?

## How to use
```powershell
py -3.13 -I -B tools\synth\make_synthetic_run.py --help
```
The generator writes deterministic, schema-valid bundles to `artifacts/runs/` (for example `synthetic_baseline`, plus an "improved" variant `synthetic_improved` for comparison). They contain injected error modes so every view has something to show:
- duplicates, localisation errors, class confusion, background FPs
- temporal carry-over, FOV-border FPs, late-layer rises
- misses, ID switches, memory evictions

`--label-defects` additionally plants label defects into the written `gt` (class flip, size jump, double label, ghost box, track break; one of each per sequence, listed in `manifest.synthetic.label_defects`). It changes nothing but `gt`; without the flag the output is byte-identical. It is the ground truth for the label review (`label_quality.md`) and is not available with `--scale`.

Model profiles (`--profile`, or `model` in a scale profile): `gt`, `release`, `nontemporal`, `explain`, `online`,
`online_1v5r` (the documented 1v5r slots: 32 radar | 256 learned | 192 memory, C = 256).

## Scale profiles (`--scale`)
```powershell
.venv\Scripts\python.exe -I -B tools\synth\make_synthetic_run.py --out artifacts\runs\synth_real --scale real
.venv\Scripts\python.exe -I -B tools\synth\make_synthetic_run.py --out artifacts\runs\synth_dev --scale dev --set frames=100
.venv\Scripts\python.exe -I -B tools\synth\make_synthetic_run.py --out artifacts\runs\synth_x --scale real --set lidar.points=400000 --workers 4
.venv\Scripts\python.exe -I -B tools\synth\compare_to_real.py artifacts\runs\synth_real artifacts\runs\real_dyo_gt_tiny_test
.venv\Scripts\python.exe -I -B tests\synth\run_tests.py
```
Profiles live in `config/synth_profiles.toml` (`[base]` + `[profiles.<name>]`, `inherits`); `--set key=value`
overrides any key (dotted, TOML values; unknown keys and wrong types are rejected). `--workers N` (default
`os.cpu_count() - 1`, capped by free RAM / an estimated memory per worker), `--stats-json` writes timings and sizes.
Without `--scale` the generator behaves exactly as before (byte-identical output).

| Profile | Content | Per frame | Measured here (Windows mini PC, 4 cores) |
|---|---|---|---|
| `tiny` | original stdlib generator (byte-identical to no `--scale`), 2 × 40 frames, 480×270 images, 30-ring lidar ~20k points | 1.2 MB | 1.5 frames/s (one process) |
| `dev` | 2 × 30 frames, half-resolution cameras, 64-ring lidar ~85k points, radar gen5 / gen7 at ~1/4 | 3.9 MB | 1.7 frames/s |
| `real` | one GT sequence: 60 frames at 0.467 s; 4 TV deformed cylinder 1536² + FC1 cylinder 2304×1280; 128-ring lidar ~370-430k points (`x y z intensity delta_t point_time_offset`); radar gen5 (13 fields, 6 radars, ~29k) / gen7 (15 fields, 9 radars, loader cap 100k) cycled per sequence; ~10-14 boxes / frame incl. moving ignore regions; GT model 896 + 256 slots | 12.6 MB (gen5) / 17 MB (gen7) | 1.6-1.9 frames/s, 21-24 MB/s |
| `stress` | 10 real sequences, 2× lidar points (~740k) | ~23 MB | target machine only |
| `tiny_1v5r` | original online profile (FC1 480×270 + 5 radars, 15 Hz, no GT) | 0.15 MB | 7 frames/s |
| `dev_1v5r` | 150 frames at 15 Hz, FC1 1152×640, 5 gen7 radars, 1v5r slots | 0.7 MB | 6 frames/s |
| `real_1v5r` | one online sequence: 450 frames at 15 Hz, FC1 2304×1280, 5 gen7 radars ~65k points, no GT | 4 MB | 4.8 frames/s |

How it works (`tools/synth/scale_synth.py`): a road-following world (`scale_scene.py`: straights, curves and
90-degree intersection turns with curvature-limited ego speed, so yaw rates up to ~0.45 rad/s; traffic, parked cars,
pedestrians, cyclists, moving ignore regions; buildings, trees, poles, retro-reflective signs, curbs, guard rails),
the existing model simulation with the profile's slot layout and native cameras, and numpy sensor kernels
(`synth_np.py`): ray-cast lidar (vertical prisms + ground, porous vegetation, range / reflectivity-dependent
detection, lane markings, licence plates and blooming, ego-roof occlusion), accumulated radar per device and scan
(object returns on the visible faces at the scan time, static returns from a per-device BEV first-hit map,
detection-limited clutter, coarse elevation, Doppler over ground and raw Doppler with gen7 ambiguity intervals,
quality flags), and flat-shaded camera images. Streaming with bounded memory: the model keeps only the previous
frame, every frame is written when done (peak ~260 MB in one process for `real`, ~380 MB for `stress`). Every frame's
random streams are seeded by (seed, sequence, frame), so the bytes do not depend on the worker count or the
parallel mode (`frames`: model in the main process, frames in workers; `sequences`: one sequence per worker).

## Limits
- The data is simulated. Numbers say nothing about the real model or the real sensors. The scale parameters are
  nominal values tuned until `compare_to_real.py` looks similar (lidar intensity and points per frame, radar range /
  RCS / SNR / Doppler medians), not measurements. Known gaps: lidar range tail too short (p95 ~53 m), too many
  lidar points on near boxes, gen7 radar points per box too low, flat images.
- Images are PNG: the real data is JPEG q80 and the stdlib has no JPEG encoder. The flat-shaded PNGs are ~40-50 kB vs
  ~180-360 kB for the real JPEGs; `--set cameras.noise=8` makes them larger (and slower).
- `--explain`, `--recorder` and `--patches` work with the legacy profiles only. `--format dataset` (a synthetic reference
  layout for the direct-loader adapter) is not implemented.
- The scale pipeline needs numpy (`.venv`); the legacy profiles (`tiny`, `tiny_1v5r`) run on the stdlib.
- Frames list their injected errors in `synthetic_injections`, which the tests use. Planted label defects are listed in the manifest, not in the frames.

## Related
- `tools/synth/make_synthetic_run.py`, `tools/synth/scale_synth.py`, `config/synth_profiles.toml`
- `tools/synth/compare_to_real.py` (prints to stdout only; real-data statistics never go into files or git)
- `backend/README.md`, `features/real_test_data.md`
