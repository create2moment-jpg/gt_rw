# Model improvement: 1v5r false AEB activations

Working folder for the owner thread of 2026-12-18: four field issues of the online camera + radar sparse detector
(1v5r: FC1 + 5 radars), what causes them, which ones radar data (filtering or new attributes) can fix, and how to
prove a fix with expectations written down before each experiment.

Status: **analysis and plan**. No experiment has been run. Every expected effect is a hypothesis until a recompute
says otherwise. The reference project stays read-only: every change here is an experiment variant, a new loomy
dataset, or a workbench tool, never an edit of the reference.

Code aliases as in `../KNOWLEDGE_INDEX.md`: `MM/`, `SD/`, `TC/`, `S1/`; plus `XC/` = `xtorch_common/src/xtorch_common/`.

## Files

| File | Content |
|---|---|
| [01_radar_input_today.md](01_radar_input_today.md) | What radar the model sees today: fields loaded and not loaded, filters, encoding, memory, heads (code references) |
| [02_issues_and_levers.md](02_issues_and_levers.md) | The four issues MI-01..04: likely mechanism, and which lever class can fix each |
| [03_aeb_information.md](03_aeb_information.md) | What information is needed per object to suppress false AEB activations |
| [04_vegetation_as_pedestrian.md](04_vegetation_as_pedestrian.md) | Deep dive: vegetation detected as a pedestrian (MI-03), its link to MI-04, the cheapest lever |
| [05_study_protocol.md](05_study_protocol.md) | Experiment protocol: case collection, debug visualisation, 100-sequence statistics, negative-effect study, acceptance |
| [07_radar_field_check.md](07_radar_field_check.md) | First real-data check of the radar fields the model does not load: azimuth quality predicts the angle error, velocity origin, point cap |
| [06_ideas_register.md](06_ideas_register.md) | Every idea from the thread with an ID, lever class, cost, status and link. **Keep this up to date.** |

Backlog item: `../../roadmap/BACKLOG.md` **W37**. AEB screening tool (MI-T-07, surrogate AEB on predictions without GT): `../../features/aeb_simulator.md`, **W39**.

## Issues

| ID | Issue (owner wording) | Main lever (hypothesis) | Radar data helps? |
|---|---|---|---|
| MI-01 | Orientation of a large vehicle in the neighbouring lane is not stable | Tracking / temporal: yaw smoothing, yaw tied to heading, yaw in memory | partly (line of sight, angle quality) |
| MI-02 | Water spray in front of ego gives a false positive | Radar as a veto (radar support for in-corridor objects), hard negatives | as a veto only; the evidence is camera |
| MI-03 | False positives on vegetation, **mostly classified as Pedestrian** | Motion plausibility before AEB; radar enrichment; hard negatives | yes (SNR, quality, persistence, Doppler spread) |
| MI-04 | Pedestrian near the road shows velocity towards ego and sudden orientation changes | Same as MI-03 if the boxes are unmatched (to check first); Doppler consistency check | yes (raw v_r, line of sight, velocity quality) |

## Lever classes (used in every file)

| Class | What changes | Needs retraining? | Cost to test |
|---|---|---|---|
| **L-POST** | Post-processing before AEB: gates, consistency checks, smoothing | no | low: recompute plus a script |
| **L-FILT** | Filter or mask radar points (voxelizer input or radar-query placement only) | no for a directional test, yes for final numbers | medium: full rerun with a knob |
| **L-ENR** | New radar attributes as features (new loomy dataset) | yes | high |
| **L-DATA** | Training data: hard negatives, label fixes, sampling | yes | high |
| **L-MODEL** | Model change: yaw in memory, Doppler in radar queries, losses, rate | yes | high |

## How to maintain this folder

- A new idea goes into `06_ideas_register.md` first (next free ID at the top of that file), with lever class and status.
- A result goes into the idea's row (status, date, run id) and, when it changes a conclusion, into the issue file.
- Use the status words of the knowledge index: observation / correlation / hypothesis, Confirmed / Rejected.
- Never write real data (clip names, positions, images) into this folder; refer to run ids and sequence hashes.
