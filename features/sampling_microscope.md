# Sampling microscope ✅ (tab 6)

## What it answers
For one query, where exactly did the model gather evidence at each decoder layer, in which sensors, and how much did each sensor contribute?

## How to use
1. Select a query: type a slot, or select a detection elsewhere.
2. Choose the layer (`[` `]`), or "all layers".
3. The views show:
   - **BEV:** reference point (cross), 3D sampling point per layer (squares; all P points when the model samples several), predicted centre per layer (circles).
   - **Validity table:** which cameras the sample projects into at each layer.
   - **Camera views:** for every camera, the projected sample with "in view" or "out of view".
   - **Contribution bars:** the per-sensor share of the aggregated feature, or the model's cross-attention weights when it computes them.

## What it needs
`detailed` capture: `q.layer.sample_point`, `cam_uv`, `cam_valid`, `sensor_norm`, and `xattn_w` when available.

## Limits
- Without learned weights (the GT config), contributions are **norm shares**: an observation about what enters the fixed sum, not an attribution.
- Out-of-view cameras still add a constant vector in the GT model (finding F-10). The microscope shows it but cannot quantify its effect on its own.
- Projection mirrors the model's cylindrical camera model.

## Related
- `docs/ground_truth/05_feature_extraction_and_sampling.md`
- `docs/design_study/fusion_decoder/`
- `adapters/capture/gtdebug_capture/geometry.py`
