# 04 Deep dive: vegetation detected as a pedestrian (MI-03)

Owner observation (2026-12-18): the vegetation false positives are **mostly classified as Pedestrian**.

## Why vegetation looks like a pedestrian

What radar sees on vegetation:
- **Many weak scatterers:** a bush or tree gives many points of moderate RCS, so `num_points` and summed RCS per pillar can look like an object.
- **Doppler close to zero but not exactly zero:** static, so v_r_og ≈ 0; leaves in the wind add a small random spread (about ±0.5 m/s, sometimes more).
- **Poor angle and height:** a spread-out target gives a poor direction estimate; overhanging branches can appear at road height (coarse elevation, z normalised over ±15 m).
- **Flicker:** single scatterers appear and disappear between scans.

Why the class is Pedestrian rather than a vehicle:

| Cue | Pedestrian | Small vegetation (bush, shrub, post with foliage, tall grass) | Separates them? (expected) |
|---|---|---|---|
| RCS | low, about −15 to −5 dBsm | low, similar | ❌ |
| Size | about 0.5-0.8 m, upright | often similar | ❌ mostly |
| Doppler mean | standing ≈ 0; walking = body speed | ≈ 0 | only for walking pedestrians |
| Doppler spread | walking: limb motion, periodic (gait 1-2 Hz); standing: tiny | wind: random, can be sizeable | 🟡 standing pedestrian vs bush is hard |
| Scatterer persistence | torso fairly stable | flickers | 🟡 likely useful |
| SNR / angle quality | point-like, better angle | spread-out, poorer angle | 🟡 likely useful (not loaded today) |
| Camera | upright thin shape | upright thin shape, worse at range and at night | ❌ the camera is fooled too |
| Context | sidewalk, road edge | vegetation strip; a row of "pedestrians" about every 8 m (radar query NMS spacing) | 🟡 |
| Motion over 1-2 s | consistent heading and speed | random velocity, heading flips | ✅ strong |

Radar alone has no clean single feature for a standing pedestrian vs a bush, and the camera makes the same mistake.
**Behaviour over time** is the strongest separator.

## How a bush becomes a confident pedestrian in the 1v5r model

1. Dense weak clutter → peak in the radar heatmap → one of the top-32 radar queries (threshold 0.01). Clutter decides where the decoder looks and uses up query slots (`../online_1v5r/07_inference_and_tracking.md` R-FP1).
2. Camera features of an upright shape add pedestrian evidence; the fixed sum cannot cancel the radar part.
3. Born at score ≥ 0.35; memory carries it with constant velocity; about 5 weak frames to die.
4. Velocity and yaw are not anchored by any real motion, so they drift and flip: **this is the MI-04 symptom.**

## MI-03 and MI-04 are probably one problem

Hypothesis H-VEG-1: most MI-04 events (pedestrian near the road with velocity towards ego and orientation jumps) are
**not matched to a GT pedestrian**. Test: match status of the MI-04 boxes on the owner's clips. If confirmed, both
issues share one fix.

## The cheapest lever: gate the path, not the box (L-POST)

A false pedestrian triggers AEB only through its predicted crossing path. So before AEB:
1. **Motion plausibility:** "crossing" only with a consistent heading and speed over 0.5-1 s, and a position change that agrees with the predicted velocity. Below about 0.5 m/s: static, yaw undefined, no predicted path.
2. **Doppler consistency where the geometry allows it:** the predicted velocity on the line of sight against v_r_og of the box points. Works for "coming towards ego"; it cannot confirm sideways crossing at range (radial component about sin(atan(y/x)) of the speed).

Expected effect: AEB activations from vegetation drop sharply even while the false boxes still exist. Risk: a real pedestrian who starts walking suddenly is accepted 0.5-1 s later, which must be measured.

## Longer-term levers

- L-FILT: do not let clusters with the vegetation signature seed radar queries (least invasive point filter).
- L-ENR: SNR, angle quality, scan persistence, Doppler spread and line of sight as features in a new loomy dataset.
- L-DATA: mine the false-positive frames as hard negatives; review whether some are real unlabelled pedestrians first.
- L-MODEL: Doppler content in radar queries (`../../scenario_study/04_improvement_plan.md` SCN-06).

## The trap to avoid

"Remove static, weak points" also removes **standing pedestrians next to hedges and children**. Those are exactly the
targets AEB must keep. Any filter is judged on pedestrian recall at the road edge first (`05_study_protocol.md` Phase E).
