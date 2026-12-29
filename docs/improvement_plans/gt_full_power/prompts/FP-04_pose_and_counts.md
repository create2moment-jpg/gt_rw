# FP-04: position error and counts for the far-range ruler

Status: **ready, after FP-03**. Design: [../DESIGN.md](../DESIGN.md) section 3.5. Decides whether a parked car seen up close can serve as the reference for the same car far away, and up to which distance. No detector, no GPU.

**Prediction:** enough objects up to 100 m, few beyond 150 m; yaw error between near and far frames below 0.1 degrees is not certain. **Kill rule per 25 m band:** fewer than 20 recordings, or a reference error above 0.33 m: no ruler in that band.

![A parked car seen from far and from near, with two boxes that do not lie on each other](../../../figures/parked_car_near_far.svg)

*What this prompt measures: how far the two boxes of a parked car lie apart, and how much of it comes from our own position.*

## Prompt for Copilot (Terra)
```text
ROLE AND GOAL: Write one new dataset check and run it on 100 manual TRAIN recordings, later on all. It counts parked objects seen both near and far
and measures how well their manual labels stay in place in the world.

READ FIRST: docs/dataset_checks/README.md (how a check is built); tools/dataset_checks/lidar_clock.py (copy its structure: TITLE, VERSION, measure,
summary, lines, verdict; run.py does the rest);
modules/sensor_state/src/sensor_state/core/model.py (FrameInfo, EgoState, LabelBox).

FACTS: LabelBox.center is in metres in the car frame (x forward, y left, z up). EgoState.rotation (3x3) and .translation (3) take car to world.
The label time can be about 10 ms away from the pose time: FrameInfo.frame_time_ns is the frame time, FrameInfo.offsets_ms["ego"] is
pose time minus frame time in ms. At 30 m/s 10 ms are 0.3 m.

TASK: tools/dataset_checks/near_far.py, its name in DCHECK_NAME (launch_commands.py), and the page docs/dataset_checks/DC-2_near_and_far.md from _template.md
1. pose_at(frames, k): move the pose to the frame time: translation - velocity x offset_s and yaw - yaw_rate x offset_s, where velocity (m/s, world)
   is the difference of neighbouring translations over their time. Skip frames without a pose.
2. For every labelled track (kind "object") put the box centre into the world frame.
3. parked = the distance between the median position of the first quarter and of the last quarter of the track is below 1.0 m,
   AND the track has at least 6 frames. Moving otherwise.
4. near frame = distance to our car below 30 m. Reference = median world position (x, y) of the near frames; at least 3 are needed.
5. Per 25 m band from 50 to 200 m: number of parked tracks with a reference and at least one frame in that band; number of recordings;
   offset of the far label from the reference split into "along" and "across" the line of sight: median (bias) and 1.48 x MAD (spread), in metres.
   Bias and spread are always reported apart.
6. The same offsets against the time between the near frames and the far frame (0-5, 5-10, 10-20, above 20 s).
7. copied = tracks whose world position differs by less than 0.01 m in all frames; count them and leave them out of 5 and 6.
8. Per track: does the size (length) change at all? Share of tracks with exactly one size.

TESTS TO WRITE FIRST (made-up reader like in tests/dataset_checks/test_lidar_clock.py): (a) perfect pose, parked car -> offsets 0; (b) yaw error of
0.1 degrees in the far frames only -> about 0.33 m "across" at 190 m, 0 "along"; (c) pose 10 ms late at 30 m/s -> 0 after step 1, 0.3 m without it;
(d) moving car -> not counted; (e) copied track -> counted as copied only; (f) no near frame -> not counted.

ACCEPTANCE: tests pass; table with bands, tracks, recordings, bias and spread; bands under 20 recordings are marked "too few".

DO NOT: use the test split; call the result "label error" (it is label error and pose error together); average bias away; print ids or places.

STOP AND ASK WHEN: offsets_ms has no "ego" entry; test (b) or (c) fails twice; fewer than 20 recordings have any parked track.
```
