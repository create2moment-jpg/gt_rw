# Brainstorm 2026-12-28: literature, functions, team standard

**Question of the owner:** What does our code use today, what does the literature offer to improve the GT model and 1v5r? Is the AEB design clean? The sensor state could become the evaluation strategy of the whole team.
**With:** Opus (two literature studies, one design review), Fable (verdict), Claude main session (spot checks in the code).

## Ideas
| Idea | Goes to page | Now / later / no | Reason |
|---|---|---|---|
| Refinement per decoder layer | R-4, G-7 | now, trained only if C8 and C9 pass | aims at the centre error; smaller than the studies say, memory queries already start at the last predicted box |
| Quality head into the score | R-8 | now, fine-tuned only if C10 is material | code exists but is not wired |
| EMA saved beside the raw weights | R-5 | now, as part of every training | free, small effect expected |
| Size and smoothing per track | G-3 | now | needs no training |
| Label confidence | G-9 | now | needs no training; gate for teacher labels |
| Radar query content | R-9 | later | swapped axes must be fixed first (C7) |
| Frame rate, ring denoising, camera proposals, Doppler direction | R-10 to R-13 | later | wait for the error table |
| Lidar time of moving objects, learned track refiner | G-8, G-10 | later | facts missing |
| Test-time flips | G-4 | no | the model never saw a flipped scene in training |
| Augmentation | none yet | later | the team switched an existing transform off: ask why first |
| Generic function contract | [topics/functions.md](../topics/functions.md) | later | one user only; build one concrete table first |
| Critical object check per frame | [topics/functions.md](../topics/functions.md) | after the first real night | valid at 2 Hz, thousands of cases instead of a handful |

## Decided
Fix the wrong AEB verdicts first. One change per training. No training before the error table, except a repeat of the baseline.

## What the team still needs to trust the evaluation (ranked)
1. One real, repeated result. 2. Official scores beside ours. 3. A frozen, named score definition. 4. Comparing separate results folders. 5. A report by id. 6. Every number explained, with its trust level. 7. A good first hour for a colleague. 8. A second owner and rules for changes.

## Checked in the code by the main session
- Radar query pooling samples in (x, y), the decoder in (y, x): `SD/head.py`, `SD/deformable_cross_attention.py`. The option is off today.
- The target of the quality head becomes looser with range (`SD/fusion_head_loss.py`), and its input is not detached (`SD/fusion_head.py`).
- `train_transforms` is empty with a transform commented out: `configs/model/release_temporal/model.py`.
- AEB: a late reaction to a closing object was counted as false and missed (reproduced with made-up objects).

## Open questions for the owner
1. Is the backward tracking pass on for the current labels, and at which frame rates do training and label production run?
2. Does the raw lidar data still hold a time per point? 3. Why is the augmentation switched off?
4. Are the real AEB rules or a recorded AEB signal available? 5. Who is the first colleague to test the evaluation?
