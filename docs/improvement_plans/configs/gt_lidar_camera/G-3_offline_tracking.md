# G-3 Behind the existing tracker: one size per track, smoothing, checked gap filling

Status and result: [README.md](README.md) of this folder. Class: inference-only, own module; S-M engineering, no training; certainty medium. **Full replacement of 2026-12-28 (verdict).**
Changed against the first version: the pipeline documentation says a backward + forward tracker already runs behind the model (not verifiable in the reference; fact 6 of G-1). So "add offline association" is no longer the plan. The plan is: measure what the chain already gives (G-2), then add what the documentation does not show: a rigid size, smoothing, gaps.

## Plan
- **Problem and mechanism (code).** The model predicts the size again in every frame (box parameters in `SD/definitions.py:627-657`; no constraint over time). The memory is one frame of 256 tokens (`GT/model.py:220-221`). Nothing in the chain looks at one object over its whole life. A parked or passing vehicle is seen best in a few frames; its size from those frames is better than the per-frame size, and the box of the other frames should be re-placed from the side the sensor sees.
- **Evidence.** [read in a paper by the study] one size per track was the largest offline step, 83.59 to 84.23 HOTA ([BiTrack](https://arxiv.org/abs/2406.18414)); anchoring at the corner the sensor sees gave +9.5 % of boxes at IoU .9 against +3.5 % for centre anchoring ([Auto4D](https://arxiv.org/abs/2101.06586)); separate smoothers per attribute 81.3 to 82.0 HOTA, a joint one was worse ([MotionSync](https://arxiv.org/abs/2608.29567)); the merge of backward and forward alone gave +0.04 (BiTrack). Lidar-only, to about 75 m: direction only.
- **Change.** A new, independent package `modules/track_refine/` (numpy only; imports neither the detector nor `sensor_state`). It reads the boxes of one track and writes boxes. Steps, each switchable: (1) rigid size with nearest-face anchoring, (2) smoothing of position and heading per attribute, (3) gap filling by interpolation, accepted only if lidar points lie in the filled box. A thin adapter turns stored predictions into tracks and writes a derived run into its own results folder (so the regression view lists FIXED / BROKEN).
- **Interface.** One track = arrays of length N (frames, sorted by time): `time_s`, `x_m`, `y_m` (box centre in ONE fixed frame for the whole track, not the moving vehicle frame), `yaw_rad`, `length_m`, `width_m`, `height_m`, `score`, `n_points` (lidar points in the box, -1 unknown), `sensor_x_m`, `sensor_y_m` (lidar position in the same frame). Example: `apply_size(track, rigid_size(track), anchor="nearest_face")`.
- **Classes.** Rigid size only for vehicle classes. Never for pedestrians, never for articulated vehicles (one box cannot be rigid). A track whose best frames disagree in size is left alone and reported (sign of an identity mix-up).
- **Effect on 1v5r:** none directly; it makes the teacher of topics/gt_to_release.md better, above all velocity and stable size. **Export:** none; the detector is untouched.
- **Cheapest test that can kill it (no training).** On stored GT-model predictions of the manual subset: (a) spread of the predicted length inside a track for slow, well-seen vehicles; if it is below the difference between two human labellers (unknown today; G-2), size has no room. (b) "Perfect size" oracle: give paired boxes the manual size, keep the centre: the change in BEV overlap is the upper bound of step 1.
- **Experiment.** Same stored predictions, manual subset, never the 340 TEST sequences for choosing a parameter. Arms: raw / size with centre anchoring / size with nearest-face anchoring / + smoothing. Metrics: F1 at 1 m, centre error along and across the vehicle, length and width error, BEV overlap of paired boxes, velocity error apart for braking and turning tracks, FIXED and BROKEN lists.
- **Failure signs.** F1 at 1 m falls after the size step (centre moved the wrong way: frame or heading convention wrong); velocity error in braking tracks rises after smoothing; many tracks rejected for size disagreement (identity switches: look at association first).

## Prediction (write before the test)
Length error falls for vehicles; centre error along the vehicle falls with nearest-face anchoring and does not fall with centre anchoring; F1 at 1 m does not fall. Smoothing lowers the velocity error of steady tracks and does not raise it for braking tracks. Recall changes only in step 3.

## Results
| Date | Config, checkpoint | Score, distance, range | Result with interval | Decision |
|---|---|---|---|---|

## Prompt for Copilot (Terra)
P1 = the package with the rigid size. P2 = smoothing. P3 (adapter to stored predictions and the derived run) and P4 (gap filling with point check): prompts follow after P1 and P2 are reviewed; P3 needs the fixed-frame transform, which Claude designs. **Review by Claude: P1 and P2 before use on real predictions.**

```text
P1  ROLE AND GOAL
You build a small, independent Python package that estimates one rigid size for a tracked vehicle and re-places its boxes.
It matters because an offline labeller may use the best-seen frames of an object to correct all its other frames; the
labels train the release model.

READ FIRST
- GT_Research_Workspace: AGENTS.md, PROJECT_RULES.md, docs/improvement_plans/configs/gt_lidar_camera/G-3_offline_tracking.md,
  modules/sensor_state_project_match/ (pyproject.toml, src/, tests/: copy this package layout; CHECK FIRST how the root
  pyproject.toml and the test runner pick up a module).

FACTS
- No code for this exists. The package must import only the standard library and numpy (numpy is a declared dependency).
- Units: metres, seconds, radians. Axes of the fixed frame: x and y in the ground plane; yaw_rad is the angle of the box
  LENGTH axis from +x, counter-clockwise. Rotation R(a) = [[cos a, -sin a], [sin a, cos a]].

TASK
1. modules/track_refine/pyproject.toml (name "track-refine", dependency numpy only), src/track_refine/__init__.py
   exporting Track, SizeEstimate, rigid_size, apply_size and __version__ = "0.1.0".
2. src/track_refine/model.py
       @dataclass(frozen=True)
       class Track:
           time_s: np.ndarray        # (N,) float64, strictly increasing
           x_m: np.ndarray; y_m: np.ndarray            # (N,) float64, box centre, one fixed frame for the whole track
           yaw_rad: np.ndarray       # (N,) float64
           length_m: np.ndarray; width_m: np.ndarray; height_m: np.ndarray   # (N,) float64, > 0
           score: np.ndarray         # (N,) float64 in [0, 1]
           n_points: np.ndarray      # (N,) int64, lidar points in the box, -1 = unknown
           sensor_x_m: np.ndarray; sensor_y_m: np.ndarray   # (N,) float64, lidar position, same frame
           def __post_init__: ValueError (naming the field) if lengths differ, time is not strictly increasing,
                              a size is <= 0 or any value is not finite.
       @dataclass(frozen=True)
       class SizeEstimate: length_m: float; width_m: float; height_m: float; n_used: int; rel_spread: float
3. src/track_refine/size.py
       def rigid_size(track: Track, *, top_fraction: float = 0.3, min_frames: int = 3) -> SizeEstimate | None
           # None if N < min_frames.
           # quality q = n_points if every n_points >= 0 else score.
           # k = max(min_frames, ceil(top_fraction * N)); take the k frames with the highest q; ties: earlier frame first
           #   (use a stable sort on -q).
           # size = per-dimension median over these k frames.
           # rel_spread = (max length - min length) / median length over these k frames.
       def apply_size(track: Track, size: SizeEstimate, *, anchor: str = "nearest_face") -> Track
           # anchor "centre": only the three size arrays change.
           # anchor "nearest_face", per frame i:
           #   d = (sensor - centre);  s = R(-yaw) @ d            -> (s_l, s_w): sensor in the box frame
           #   shift_l = +(L_new - L_old)/2 if s_l < -L_old/2 ; -(L_new - L_old)/2 if s_l > +L_old/2 ; else 0.0
           #   shift_w likewise with the widths and s_w
           #   centre_new = centre + R(yaw) @ (shift_l, shift_w)
           # So the face that looks at the sensor stays where it was. Any other anchor string: ValueError listing the two names.
           # Returns a new Track; the input is not changed.

TESTS TO WRITE FIRST (modules/track_refine/tests/test_size.py; all tracks made by hand, tolerance 1e-9)
T1 best frames by points: N=10, length 4.0 for frames 0-6 and 4.6 for frames 7-9, width 1.8 / 2.0 likewise, height 1.5,
   n_points [5]*7 + [200, 150, 100]. rigid_size -> length 4.6, width 2.0, height 1.5, n_used 3, rel_spread 0.0.
T2 no point counts: same track, n_points all -1, score [0.9]*7 + [0.3]*3 -> length 4.0 (frames 0, 1, 2 win the tie).
T3 too short: N=2 -> None.
T4 nearest face, object ahead: one frame, centre (10, 0), yaw 0, L 4, W 2, sensor (0, 0), new size L 5, W 2
   -> centre (10.5, 0.0); the rear face stays at x = 8.0.
T5 rotated: centre (0, 10), yaw pi/2, L 4, W 2, sensor (0, 0), new L 5 -> centre (0.0, 10.5).
T6 object beside: centre (0, 0), yaw 0, L 4, W 2, sensor (0, 5), new L 4, W 2.4 -> centre (0.0, -0.2); the face at y = +1.0 stays.
T7 sensor inside the extent on both axes (sensor at the centre): centre unchanged.
T8 anchor "centre": centre unchanged, sizes replaced. Unknown anchor: ValueError.
T9 input untouched: the arrays of the input Track are equal before and after.
T10 validation: unequal lengths, a non-increasing time, a zero width, a NaN each raise ValueError naming the field.

ACCEPTANCE
- Run the package tests with the workspace's test command (CHECK FIRST in AGENTS.md); all pass. Ruff with the repo config: clean.
- python -c "import track_refine, sys; assert 'torch' not in sys.modules and 'sensor_state' not in sys.modules"
- Report: tree of the package, test output.

DO NOT
- No reading of files or stores, no adapter, no smoothing, no gap filling, no class rules in this prompt. No new dependency.
- No real data, recording names or places in tests. No change outside modules/track_refine/ (plus the one line that
  registers the module, if the layout needs it).

STOP AND ASK WHEN
- the module layout of sensor_state_project_match cannot be copied as it is; a test value above looks wrong to you
  (do not change the expected value; send your calculation); a test fails twice.
```

```text
P2  ROLE AND GOAL
You add a forward-backward smoother to the track_refine package, applied separately to x and y (heading follows later).
It matters for the velocity of labels; it must never move a box far (hard braking) without saying so.

READ FIRST
- modules/track_refine/ (after P1 is merged), docs/improvement_plans/configs/gt_lidar_camera/G-3_offline_tracking.md.

FACTS
- Track from P1. Frames are not equally spaced; use time_s differences.

TASK
1. src/track_refine/smooth.py
       @dataclass(frozen=True)
       class SmoothConfig: sigma_meas_m: float; sigma_accel_m_s2: float; max_shift_m: float
           # no defaults: the caller must give all three (domain values, decided by the owner)
       def smooth_axis(time_s, value, sigma_meas, sigma_accel) -> tuple[np.ndarray, np.ndarray]   # smoothed value, velocity
           # Kalman filter with state (position, velocity), constant-velocity model, white acceleration noise
           # Q(dt) = sigma_accel^2 * [[dt^4/4, dt^3/2], [dt^3/2, dt^2]], R = sigma_meas^2; start: position = first value,
           # velocity = (value[1]-value[0])/(t[1]-t[0]), P = diag(sigma_meas^2, (2*sigma_meas/dt0)^2);
           # then the Rauch-Tung-Striebel backward pass.
       def smooth_track(track: Track, cfg: SmoothConfig) -> tuple[Track, np.ndarray]
           # x and y each with smooth_axis. Heading is left unchanged in this prompt (it needs its own noise values).
           # Guard: where hypot(x_s - x, y_s - y) > cfg.max_shift_m keep the ORIGINAL position of that frame.
           # Return the new Track and a bool array (N,) "kept_original".
       N < 3: return the track unchanged and all False.

TESTS TO WRITE FIRST (tests/test_smooth.py)
T1 exact line: 11 frames at t = 0, 0.5, ..., 5.0, x = 2*t, y = 0; any positive sigmas, max_shift 10: output x equals input
   within 1e-6; returned velocity along x within 1e-6 of 2.0.
T2 uneven times: t = [0, 0.4, 1.0, 1.1, 2.0], x = 3*t: same result as T1 (within 1e-6).
T3 noise shrinks: x = 2*t + [+0.3, -0.3, +0.3, ...] for 21 frames, sigma_meas 0.3, sigma_accel 0.5, max_shift 10:
   root mean square error against 2*t is smaller after smoothing than before.
T4 guard: line of T1 with x[5] += 5.0 and max_shift 1.0: kept_original is True only at index 5 and x[5] is unchanged.
T5 braking is reported, not hidden: x from constant speed 20 m/s for 2 s then constant deceleration 8 m/s^2 for 2 s,
   dt 0.5, sigma_meas 0.2, sigma_accel 1.0, max_shift 0.5: the test only asserts that every frame either moved by at
   most 0.5 m or has kept_original True (no frame moved further).
T6 N=2: unchanged.

ACCEPTANCE: as in P1. Report the largest shift seen in T5.
DO NOT: no defaults for the three config values, no tuning to make T3 or T5 "look good", no heading smoothing, no adapter.
STOP AND ASK WHEN: T1 or T2 cannot be met within 1e-6 (the filter start is wrong: do not loosen the tolerance).
```
