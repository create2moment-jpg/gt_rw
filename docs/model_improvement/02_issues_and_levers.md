# 02 The four issues and their levers

Lever classes (L-POST, L-FILT, L-ENR, L-DATA, L-MODEL) are defined in `README.md`. Every mechanism below is a
**hypothesis** until the diagnostics in `05_study_protocol.md` Phase B confirm it.

## Summary

| Issue | Likely root cause | L-FILT | L-ENR | Main fix |
|---|---|---|---|---|
| MI-01 truck yaw | per-frame yaw, scattered side returns, Doppler ≈ 0 near abeam, often outside the camera field | ❌ little | 🟡 line of sight, angle quality | L-POST yaw smoothing / yaw from heading; L-MODEL yaw in memory |
| MI-02 spray | camera false positive; 77 GHz radar mostly sees through spray | ❌ evidence is not in radar | 🟡 SNR / quality to tell noise from solid targets | L-POST radar-support veto; L-DATA spray negatives |
| MI-03 vegetation (as Pedestrian) | weak, flickering, near-static clutter that looks like a pedestrian to both sensors | ✅ query placement / masking | ✅ SNR, quality, persistence, Doppler spread | L-POST motion plausibility; L-ENR + L-DATA |
| MI-04 pedestrian velocity / yaw | possibly the same boxes as MI-03 (unmatched); otherwise leaked points, compensation error, standing pedestrians | 🟡 radial de-smearing | ✅ raw v_r, line of sight, velocity quality | L-POST Doppler consistency and motion plausibility |

## MI-01 Large vehicle in the neighbouring lane: unstable orientation

- **Mechanism:**
  - yaw is not in memory, so every frame estimates it again;
  - a long side surface returns from wheels, edges and arches, and the dominant scatterer jumps between scans;
  - near abeam the line of sight is perpendicular to the motion, so v_r_og ≈ 0 and Doppler gives no heading cue;
  - the truck is often partly outside the FC1 field (±55.8°), where only radar decides.
- **Why AEB cares:** a yaw flip turns the predicted path of a neighbour into the ego corridor.
- **Levers:**
  - L-POST: tracker-level yaw filter; above about 2 m/s tie yaw to the velocity heading; reject flips > 30° that the velocity does not support.
  - L-ENR: per-point line of sight (sensor id + mounting) so v_r_og has a direction; angle quality to weight scattered points down.
  - L-MODEL: store yaw (and size) in memory (`../../scenario_study/04_improvement_plan.md` SCN-02).
- **Related:** SC-13 (large vehicles), SC-01, SCN-02.

## MI-02 Water spray in front of ego

- **Mechanism:**
  - the camera sees a bright blob of spray;
  - 77 GHz radar is weakly affected by droplets and gives at most weak, diffuse returns;
  - radar dropout in training (p = 0.1) teaches the model to fire on the camera alone;
  - the fixed sum lets the camera add evidence that radar cannot cancel.
- **Levers:**
  - L-POST: for AEB-relevant objects in the corridor, require radar support: points in the box with Doppler matching the predicted velocity and plausible RCS / SNR.
  - L-DATA: spray hard negatives.
  - L-ENR: SNR / quality help the model tell weak noise from a solid target.
- **First check:** the radar point count inside the false boxes (expected about 0) and `drop_radar` (expected: the box survives, so it is camera-driven).
- **Related:** SC-04, SC-06.

## MI-03 Vegetation false positives (mostly Pedestrian)

Deep dive: `04_vegetation_as_pedestrian.md`.

## MI-04 Pedestrian near the road: velocity towards ego, orientation jumps

- **Check first:** are these boxes matched to a GT pedestrian? If most are unmatched, MI-04 is MI-03 (a pedestrian false positive on vegetation has no real heading, so velocity and yaw are noise).
- **Mechanisms for real pedestrians:**
  - a standing pedestrian has no defined heading;
  - radar points of nearby cars leak into the pedestrian query;
  - ego-motion compensation errors create fake v_r_og on static points (turning, pitching);
  - constant-velocity memory carries a wrong velocity forward;
  - **(hypothesis)** GT pedestrians without valid motion attributes (`motion_masks` false) never train velocity, so "zero velocity" may be under-taught. Measure the share of GT pedestrians with `box_motion_mask = False`.
- **Levers:**
  - L-POST: Doppler consistency (predicted velocity projected on the line of sight vs v_r_og of the points in the box); speed below about 0.5 m/s → static, yaw held, no predicted path.
  - L-ENR: raw `radial_velocity` (checks ego compensation per point), line of sight, velocity quality, ambiguity interval.
  - L-FILT: radial de-smearing by v_r_og · delta_t (`../sensors/radar.md` R-3).
- **Limitation of Doppler:** it checks motion along the line of sight only. A pedestrian at x = 30 m, y = 4 m walking sideways into the road has almost no radial component; only the position change over time can confirm that.
- **Related:** SC-11 (VRU), SC-02.
