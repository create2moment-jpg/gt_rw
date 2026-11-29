# Detection explorer ✅ (tab 2)

## What it answers
What did the model detect in this frame, which detections are TP, FP, FN or below threshold, and where are they in BEV and in each camera?

## How to use
Open **Detections**.
- **Filters:** class, status (TP/FP/FN/below/ignored), minimum score, slot type (learned/memory/radar), free-text search such as `class:car score>0.5 hyp:dup dist<20`.
- **BEV view:** GT vs predictions coloured by status; optional duplicate-pair links; optional feature-map overlay.
- **Camera views:** images with projected 3D boxes.
- **Table:** sortable and searchable, with slot, slot type, track, IoU, distance to GT and hypotheses. Click a row or box to select it everywhere.

## What it needs
Any bundle. Camera views need images in the bundle and camera calibration in the frame.

## Limits
- Camera projection uses the cylindrical model as in the GT config. Other camera models are not supported, and neither is the model's own pinhole path.
- Ignore regions are shown as GT with status `IGNORED`.

## Related
- [fp_fn_investigation.md](fp_fn_investigation.md)
- `frontend/js/tabs/detections.js`
- `frontend/js/components/BevCanvas.js`, `CameraView.js`
