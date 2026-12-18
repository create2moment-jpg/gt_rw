# 03 Information needed to suppress false AEB activations

AEB brakes when an object is **in the predicted ego corridor**, its **time to collision (TTC)** is below a threshold,
and it is **trusted enough for long enough**. A false box alone does not brake; its predicted path does. So the
information to log, and later to gate on, is per object:

| # | Information | Why | Available today? |
|---|---|---|---|
| 1 | Calibrated existence score, track age, frames in a row | persistence gate | score yes; age / persistence from the tracker |
| 2 | Position, velocity and yaw **with uncertainty** | corridor entry and TTC; unstable yaw of a neighbour creates a false path (MI-01) | values yes; uncertainty no (quality head off, `predict_quality=False`) |
| 3 | **Radar support**: points in the box, mean SNR / RCS, share of static points | separates camera-only false positives (spray) from radar-backed objects | points and RCS yes; SNR no (not loaded) |
| 4 | **Doppler agreement**: predicted velocity projected on the line of sight vs v_r_og of the box points | rejects invented velocity (MI-04); limited to radial motion | needs the line of sight (sensor mounting), computable |
| 5 | **Motion plausibility**: position change over 0.5-1 s vs predicted velocity; heading stability | the only check for sideways crossing pedestrians | computable from tracks |
| 6 | **Camera support**: score with radar dropped, camera auxiliary head output | camera-driven vs radar-driven | head-only re-run `drop_radar`; `aux_detections` |
| 7 | Origin of the query: radar / learned / memory slot | clutter-placed radar queries (MI-03) | yes (`slot_type` in captures) |
| 8 | Context: class, FOV sector (camera / radar-only), range, in corridor, lead vehicle | stratification and gates | sector and range yes; corridor / lead flags computed per GT box but unused (F-161) |

How the issues show up in this table:
- spray: 6 high, 3 low;
- vegetation: 3 high but poor quality (low SNR, flicker), 5 fails, 6 often high too;
- real obstacle: 3, 5 and 6 agree.

## Proposed AEB-side gate (L-POST, to evaluate, not a decision)

An object may trigger AEB only if:
1. score ≥ operating threshold for ≥ N frames (N to tune; start with 3);
2. its velocity is supported: Doppler agreement where the geometry allows it (radial component ≥ about 0.5 m/s), otherwise motion plausibility over the last 0.5-1 s;
3. for pedestrians below about 0.5 m/s: treated as static, with no predicted path into the corridor;
4. inside the camera field, for objects beyond a range to tune: radar support ≥ k points (spray veto).

The cost is a delay for real objects that start moving suddenly. The study protocol measures it (`05_study_protocol.md` Phase E).
