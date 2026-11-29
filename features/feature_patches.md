# Feature patches ✅ (FP Backtrace "What it saw", Sampling Microscope panel, W23)

## What it answers
**What did a query actually see at its sampling point?** Not only the norm of the sampled vector, but the camera image
around the projected point, the neighbourhood of every feature map, the lidar points and the radar returns in a small
BEV window. A radar-ghost FP then shows radar points (tagged ghosts in synthetic runs) but an empty lidar window and a
featureless camera crop; a camera-only hallucination shows camera features firing on an empty image with no lidar or
radar point near it.

## How to use
- **FP Backtrace** → side card **"What it saw: feature patches per layer"**: rows = decoder layers, columns = the
  cameras that see the sample in at least one layer (crop with the sample point marked, its feature-map patch below),
  lidar (BEV point-count window + lidar map patches), radar (points in the window + radar map patch). All norm patches
  of the slot share one colour scale; the number under a patch is the value at the sample. A one-line hint names a
  sensor-dominant sample whose other sensors saw nothing.
- **Sampling Microscope** → card **"Feature patches at the sample point · L*n*"**: the selected slot at the header's
  layer (`[` `]`), larger crops, windows and one patch per feature map.
- Orientation: camera crops / camera-map patches in image orientation; BEV maps and windows x up, y left (as the BEV).

## What it needs
Schema 1.4 p.* tensors (`docs/architecture/RECORDER_PATCHES_DESIGN.md` §2), capture with `--patches`:
`p.slots`, `p.cam.rgb / valid / box`, `p.fm.norm / scale / center_val / valid`, `p.bev.lidar`, `p.bev.radar / radar_n`,
`manifest.model.patches`, `capabilities.feature_patches`. Any subset works (e.g. no lidar in the 1v5r-like profile).
Runs without patches show no card; a run with patches shows "no patches" with the reason when a frame or slot has
none (recorder background frame, slot not selected).

Backend `/api/x/patches/` (`backend/gtdebug_backend/ext/patches.py`, logic in `patches/`):
`runs/{run}/capabilities`, `runs/{run}/frames/{seq}/{i}` (slots with patches),
`runs/{run}/frames/{seq}/{i}/slot/{n}?layers=&crops=0` (per layer: crops as PNG data URLs + marker, norm patches in
norm units, lidar window, radar points with dx / dy and synthetic tags), `.../slot/{n}/crop/{l}/{c}` (one crop,
`image/png`). PNGs are encoded with the stdlib (`writer.encode_png_rgb`).

## Synthetic data
`artifacts/runs/synthetic_explain` carries patches (regenerated with `--patches`; additive: frames, images and every
existing tensor are byte-identical, the p.* tensors are appended to each bundle). `artifacts/runs/synthetic_recorder`
carries patches in its full-level frames.

```powershell
py -3.13 -I -B tools\synth\make_synthetic_run.py --out artifacts/runs/synthetic_explain --seed 21 --variant b --profile explain --sequences 2 --frames 20 --sensors --explain --patches
```
Generator: `tools/synth/patches_synth.py` (planted slots first, then detections ≥ 0.3, capped by `--patch-max-slots`;
R = 32 px crops of 96 px, r = 9, 8 m windows, 24 radar points).

## Limits
- Synthetic feature-map patches are the stored `fm.*` maps (camera / lidar) or a radar-point density, bumped so the
  centre equals the sampled norm; they illustrate the views, they are not model features.
- One sampling point per layer (point 0) when the model samples several.

## Related
`features/fp_backtrace.md`, `features/sampling_microscope.md`, `features/flight_recorder.md`.
