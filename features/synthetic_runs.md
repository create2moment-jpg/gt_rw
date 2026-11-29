# Synthetic runs ✅

## What it answers
Can I try, demo or develop the workbench without any model, GPU or dataset?

## How to use
```powershell
py -3.13 -I -B tools\synth\make_synthetic_run.py --help
```
The generator writes deterministic, schema-valid bundles to `artifacts/runs/` (for example `synthetic_baseline`, plus an "improved" variant `synthetic_improved` for comparison). They contain injected error modes so every view has something to show:
- duplicates, localisation errors, class confusion, background FPs
- temporal carry-over, FOV-border FPs, late-layer rises
- misses, ID switches, memory evictions

Profiles for other model configs (`release`, `nontemporal`) are being added (W6).

## Limits
- The data is simulated. Numbers say nothing about the real model.
- Frames list their injected errors in `synthetic_injections`, which the tests use.

## Related
- `tools/synth/make_synthetic_run.py`
- `backend/README.md`
