# 2026-12-29: ground truth at full power

**Question (owner):** how far can the GT model go with no restriction, at the state of the art or beyond, also with a completely new architecture and radar?
**With:** Opus (three studies, one review), Fable (design and revision), Claude main session (clock measured a second time, tool, prompts).

| Idea | Where it went |
|---|---|
| Proven chain rebuilt for 200 m; life model with a self-check | [DESIGN](../gt_full_power/DESIGN.md) 3.3, 3.4 |
| **Lidar points of moving objects have no true time; the scan start jumps between frames** | found in review; [FP-03](../gt_full_power/prompts/FP-03_lidar_clock.md), tool built |
| Parked car seen close as the ruler for the same car far away (owner's choice) | DESIGN 3.5, [FP-04](../gt_full_power/prompts/FP-04_pose_and_counts.md) |
| Near teaches far as training labels | known (SOAP, Playbacks); kept with the rule "only with sensor evidence" |
| Radar as bridge between 2 Hz frames | known (RadarMOT); kept as an optional part and as a baseline |
| **Filter out bad sequences, train on fewer but better ones** (owner) | [FP-23](../gt_full_power/prompts/FP-23_cleaner_training_data.md), with a random selection of the same size as control |
| Radar generations, release test subset | not a topic of this thread (owner) |

**Lifted for this thread:** "detector only" (DEC-004 of 2026-12-10).
