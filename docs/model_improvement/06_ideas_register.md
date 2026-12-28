# 06 Ideas register

One row per idea from the model-improvement thread. Update the status and evidence columns as results come in.

- Next free IDs: **MI-I-20** (ideas), **MI-T-08** (tools), **H-VEG-4** (hypotheses).
- Status: ⬜ open · 🔵 in progress · 🟡 directional result (inference only) · ✅ confirmed · ❌ rejected.
- Lever classes: `README.md`.

## Hypotheses to test first

| ID | Hypothesis | Test | Status | Evidence |
|---|---|---|---|---|
| H-VEG-1 | Most MI-04 events (pedestrian velocity towards ego, yaw jumps) are unmatched boxes, i.e. MI-03 | match status of the MI-04 boxes on the owner's clips | ⬜ | |
| H-VEG-2 | Vegetation-pedestrian false positives are mainly radar-placed (radar query slots) | `drop_radar` and `radar_off` re-runs side by side + `slot_type` on the tagged cases | ⬜ | |
| H-VEG-3 | Vegetation false pedestrians sit on radar points with low azimuth quality, whose wrong angle gives standing things a false walking speed | azimuth quality of the points in false-positive boxes vs real pedestrians, same range | ⬜ | mechanism seen on points only, not on model output: `07_radar_field_check.md` |
| H-SPRAY-1 | Spray false positives are camera-driven (about 0 radar points, survive `drop_radar` and `radar_off`) | Phase B attribution | ⬜ | |
| H-PED-1 | Many GT pedestrians have `box_motion_mask = False`, so zero velocity is under-taught | share per class in the training labels | ⬜ | |

## Ideas

| ID | Idea | Issue | Lever | Cost | Status | Evidence / link |
|---|---|---|---|---|---|---|
| MI-I-01 | Motion plausibility before AEB: crossing only with consistent heading / speed over 0.5-1 s; < 0.5 m/s → static, no path | MI-03, MI-04 | L-POST | low | ⬜ | `04_vegetation_as_pedestrian.md` |
| MI-I-02 | Doppler consistency veto on velocity (line of sight; radial motion only) | MI-04 | L-POST | low | ⬜ | `03_aeb_information.md` |
| MI-I-03 | Radar-support veto for in-corridor objects inside the camera field | MI-02 | L-POST | low | ⬜ | |
| MI-I-04 | Tracker-level yaw smoothing; yaw tied to velocity heading above about 2 m/s; reject unsupported flips > 30° | MI-01, MI-04 | L-POST | low | ⬜ | |
| MI-I-05 | Persistence gate: AEB only after N frames in a row | all | L-POST | low | ⬜ | |
| MI-I-06 | Do not seed radar queries from clusters with the vegetation signature | MI-03 | L-FILT | medium | ⬜ | SCN-06 |
| MI-I-07 | Range-dependent SNR / quality mask at the voxelizer input | MI-03 | L-FILT | medium | ⬜ | |
| MI-I-08 | Radial de-smearing of points by v_r_og · delta_t | MI-04 | L-FILT | medium | ⬜ | `../sensors/radar.md` R-3 |
| MI-I-09 | Load SNR and the three quality fields as features | MI-01, MI-03 | L-ENR | high | ⬜ | `../sensors/radar.md` R-1; of these, azimuth quality first; direction from the radar (MI-I-10) before it (`07_radar_field_check.md`) |
| MI-I-10 | Per-point line of sight (sensor id + mounting azimuth) | MI-01, MI-04 | L-ENR | high | ⬜ | `../sensors/radar.md` R-2 |
| MI-I-11 | Raw `radial_velocity` (per-point ego-compensation check) and the ambiguity interval | MI-04 | L-ENR | high | ⬜ | |
| MI-I-12 | Ghost / multipath tags (mirror, double range, same range-Doppler at another angle) | MI-03, ghosts | L-ENR | high | ⬜ | `../sensors/radar.md` R-5 |
| MI-I-13 | Static flag and Doppler spread / scan persistence per point or pillar | MI-03 | L-ENR | high | ⬜ | |
| MI-I-14 | Hard negatives: vegetation and spray frames mined from false positives (after label review) | MI-02, MI-03 | L-DATA | high | ⬜ | |
| MI-I-15 | Yaw and size in memory, rotated with ego and target motion | MI-01 | L-MODEL | high | ⬜ | SCN-02 |
| MI-I-16 | Doppler content in radar queries (ROI pooling exists, off) | MI-03, MI-04 | L-MODEL | high | ⬜ | SCN-06 |
| MI-I-17 | Train closer to the 15 Hz deployment rate | MI-01, MI-04 | L-MODEL | high | ⬜ | SCN-14 |
| MI-I-18 | Require radar support in the corridor while keeping radar dropout in training | MI-02 | L-POST / L-DATA | medium | ⬜ | |
| MI-I-19 | Filter radar points to the 5R set before the 100k cap | F-59 | L-FILT | low | ⬜ | no loss seen for 5R in the sample (`07_radar_field_check.md`) |

## Tools needed in the workbench

| ID | Tool | For | Status |
|---|---|---|---|
| MI-T-01 | Debug-only radar fields in model captures (sidecar PCD read; bit-identical predictions test) | Phase B | 🟡 scene path built (`--source scene --radar-debug-fields`, tensor `s0.radar.debug`, bit-identity test); Player colouring / inspector done (W40); Loomy path open |
| MI-T-02 | False-positive miner: unmatched predictions by class with tags, persistence and query origin | Phase A | ⬜ |
| MI-T-03 | Per-cluster radar feature statistics over about 100 sequences, grouped, with bootstrap by sequence and ROC AUC | Phase C | 🟡 in progress: the Radar attributes tab (W40, `features/radar_attributes.md`) ranks attributes by AUROC with a sequence bootstrap on synthetic data; real runs pending |
| MI-T-04 | Radar filter knobs for a full recompute (query placement, voxelizer mask), off by default | Phase D | ⬜ hook designed: `RadarInputFilter` in the scene dataset subclass, off by default, variant in `source.data.variant`; needs Loomy-vs-scene parity and MI-T-06 first |
| MI-T-05 | AEB-side gate prototype (MI-I-01..05) run offline on tracks, with the delay KPI | Phase D / E | ⬜ |
| MI-T-07 | AEB screening: surrogate AEB on predictions without GT, known-negative false-activation report with evidence cards, counterfactuals and MI hints (`features/aeb_simulator.md`, decision 0007) | Phase A / E | 🟡 core + report + CLI built (synthetic); screening job and UI pending (W39) |
| MI-T-06 | Negative-effect report: recall table per class × range × static / moving × sector with intervals, first-detection delay | Phase E | 🟡 built (2026-12-20): Regression check tab, recall table with paired sequence bootstrap, new misses with a control-set rule, first detection, FP per class, verdict (`features/negative_effects.md`); synthetic runs only, real runs pending; mATE / mAVE, ID switches, gate acceptance delay and point-level filter stats not built |
