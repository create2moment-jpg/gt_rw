# GT at full power: brief

Date 2026-12-29. Own thread, separate from `../configs/gt_lidar_camera/` (which improves the model we have). Status: **done, see README.md**.

## Question
If nothing about today's GT model had to stay, what would give the best possible 3D labels (boxes, tracks, velocity, class) for driving recordings?
A completely new architecture, several models, or a pipeline without one single detector are all allowed.

## Goal in the owner's words (2026-12-29)
"See how far we can improve the ground truth model if you were given the flexibility to do even ground breaking changes / no restrictions."
So the answer needs a **ceiling**, not only a ranking:
1. What limits the quality in the end (sensor evidence, label noise, human agreement, time offsets), and how close to it can a system get?
2. Which part of the distance can improving today's model close, and which part needs a new system?
3. The boldest design worth trying, even if risky, beside the safest one. "No restriction" covers architecture, sensors and compute; licences, data protection and the TEST rule stay.
**Ambition (owner, 2026-12-29): state of the art or beyond.** The design therefore says for each part: what the best published system does, whether we match it or go past it, and what exactly is new. "Beyond" is a claim only after a measurement: on our ~1000 manual test sequences against a rebuilt strong published baseline, and where possible on a public data set. New ideas get a short check that nobody has published them already.
No invented percentages: a range only with its source and setting, else say how to measure it on our data.

## Freedom (owner, 2026-12-29)
- No limits on the GT model: no latency, no device, no export duty, any architecture, also one that is not in our code base.
- All sensors: 5 cameras, reference lidar, and **radar if it brings value** (camera + lidar + radar).
- The whole recording may be used, past and future.
- This lifts DEC-004 of 2026-12-10 ("detector only, tracking is a separate step") for this thread only.

## What stays
- Judged on manual labels only: about **1000 manually labelled test sequences** (owner, 2026-12-29). None of them is used for training, mining, thresholds or pseudo labels.
- Recordings and weights stay inside the company: no design may need an outside service at run time. Licences of weights, code and pretraining data are part of every recommendation.
- The reference `project/` is read-only; changes are delivered as change sets or as an own package.
- Every gain is a hypothesis until measured on our data. Paper numbers show a direction only.
- Real budget: development on one A6000 (48 GB); what larger training needs must be stated, not assumed away.
- Labels feed the release model (1 front camera + 5 radars). A label is good if it is right **and** useful there: position within about 1 m, velocity, no invented objects.

## Known facts to start from (check before relying on them)
- **Training data (owner, 2026-12-29): about 100k automatically and 7.5k to 8k manually labelled sequences.** With 30 s at 2 Hz (owner, 2026-12-11) that is about 6 M and 0.45 M frames. The 8.5k manual sequences in older notes are probably 7.5k training + 1k test (inference, to confirm). A classical forward + backward tracker runs behind the model.
- Test set for GT: about 1000 manual sequences, used as one set. **Radar generations and the smaller release test set are not a topic of this thread (owner, 2026-12-29).** Radar is simply one more sensor that may be used if it brings value; its gain is measured with radar on and off on the same sequences.
- Owner, 2026-12-29: "I never mixed both" (read as: training and test sequences were kept apart). One count on the target confirms it for the automatic labels and by recording: that the ~1000 test sequences are really excluded from the 7.5k manual **and** the 100k automatic training sequences (by recording, not only by sequence).
- Unknown: whether lidar sweeps between the 2 Hz frames exist in the data set (Q-11), whether per-point time survives, which GT checkpoint exists.

## Earlier research by the owner to build on, not repeat
| Source | Content |
|---|---|
| `../../../../Ground truth Model Improvements/` | 30 ideas (GTI-xx), literature map, decisions, open questions, run queue |
| `../../../../ResearchDirections/chapters/` | 12 research chapters (distillation, label noise, offboard refinement, bidirectional time, ensembles, label quality ...) |
| Survey "3D object detection and tracking for driving: 2017 to 2026" | private page of the owner |
| `../literature/gt_lidar_camera.md`, `../literature/verdict.md` | our study of 2026-12-28 |
| `../../design_study/`, `../../ground_truth/11_findings.md` | design study and findings |

## Steps
1. Three studies (Opus) in `studies/`: A what we have and what the data allows; B architectures and offline pipelines; C foundation models, radar, data engine.
2. Target designs and ranking (Fable) in `DESIGN.md`.
3. Independent check (Opus) of the claims the ranking rests on.
4. Plans with prompts, README, entry in `../brainstorms/`.
