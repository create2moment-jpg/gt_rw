# Sensor data explorer ⬜ (planned)

## What it will answer
- What did the sensors actually deliver: raw lidar/radar points and images, pillar occupancy, encoder feature maps, head inputs?
- Was a missed object observable at all, e.g. "2 lidar points where ~40 are expected"?
- Is an FP supported only by a radar ghost?
- Are encoder channels dead or saturated?
- How do sensor statistics differ between recordings or datasets?

## Planned design
- **Stages S0-S4:** raw inputs → model-ready inputs → encoder outputs → head inputs → sampled evidence. The encoder-output stage has its own viewer: `feature_maps.md` (Feature maps tab).
- **Per-object sensor evidence:** lidar points in box vs expected; radar returns, RCS, SNR and Doppler consistency; camera visibility.
- **Sensors tab:** density maps, histograms (intensity, z, RCS, SNR, radial velocity), Doppler-vs-azimuth with the ego-motion curve, points-in-box vs range, encoder channel health, run and dataset comparisons.

## What it will need
Data through the reference loader (decision 0001). Schema 1.2 additions. The [GT-only capture](gt_only_capture.md) mode provides S0 and evidence without a model.

## Related
- `docs/architecture/SENSOR_EXPLORER_DESIGN.md`
- `docs/sensors/` (which statistics matter and why)
- Roadmap W5
