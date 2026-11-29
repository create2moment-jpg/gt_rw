# GT-only capture ⬜ (planned)

## What it will answer
Can I look at real scenes (camera images, GT boxes, calibration, ego motion, sensor points) in the workbench **without a checkpoint or GPU**? Do the box overlays line up with the images (validation V4), and which TV camera is front, rear, left or right?

## Planned design
`run_capture --no-model` uses the config's Loomy data module and the same conversion as model captures. It writes bundles with real data and no detections. It runs in the model environment (CPU is enough).

## Related
- `docs/decisions/0001-data-loading-via-loomy.md`
- `docs/architecture/SENSOR_EXPLORER_DESIGN.md` (implementation step 2)
- [model_capture.md](model_capture.md)
