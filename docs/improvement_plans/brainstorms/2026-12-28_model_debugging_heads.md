# Brainstorm 2026-12-28: better models, debugging, other heads

**Question of the owner:** where can the set-up improve, how to debug better, how to serve other task heads, how to raise F1 and mAP of the GT and the release model; did the sensor state
cover everything?
**With:** Fable (models, debugging, heads), Opus (audit of the sensor state). Main claims read a second time in the code.

## Result
| Topic | Page |
|---|---|
| 1v5r, R-1 to R-7 | `../configs/1v5r_release/README.md` |
| GT, G-1 to G-7 | `../configs/gt_lidar_camera/README.md` |
| Scores, error budget | `../topics/scores.md`, `../topics/error_budget.md` |
| GT helps release | `../topics/gt_to_release.md` |
| Debugging, other heads, sensor state | `../topics/debugging.md`, `../topics/task_heads.md`, `../topics/sensor_state.md` |
| Sequence, cards | `../topics/four_week_sequence.md`, `../cards/README.md` |

**Decided:** first one table of errors from the 340 sequences, then at most two levers. SS-1 is built now. **Not decided:** the questions in `../README.md`.
**Corrected afterwards:** card C3 needs no new match rules, the command `metrics` has the options.

## The judgement in ten lines
1. The workspace holds about 34 OPPs, 150 findings, 23 SCNs, 32 sensor ideas and **zero measurements on a real model**. The next unit of value is a
   number from the 340 sequences, not another idea and not another tool feature.
2. **Three rulers are in use and they disagree by construction.** Project mAP (class-aware, centre distance 0.5/1/2/4 m, predictions in ignore regions
   count as false), evil F1 (working point picked by precision x recall, match at 1.0 m **absolute** centre distance out to 200 m), and the workbench
   (2.0 m, no ignore regions). Until the gap between them is decomposed, a "gain" can be a ruler effect.
3. For 1v5r, F1 at 1 m absolute is mostly a **range-localisation** metric beyond mid range. A detected object 1.5 m off is one miss plus one false box.
   Levers that improve "existence" will not move this number much; levers that improve the centre will.
4. The 1v5r model is trained on lidar-derived labels with **no test whether its own sensors could see the object** (grep-level check of
   `SD/gt_builder.py`, `SD/gt_filter.py`: only a camera occlusion mode and one ghost list). This is at once a label problem, a metric artefact and
   the main risk of any GT -> release pseudo-label loop. The sensor state already holds the facts to measure it.
5. Two items the docs rank high are, in my reading, **overrated**: the validity mask OPP-08 (a constant is the same information as a zero) and
   the decode-256 / memory-192 mismatch F-61 (ranks 193-256 are almost always below any working threshold). Both need one count, not a retrain.
6. Two items the docs rank low or not at all deserve promotion: **ignore regions in the detection metric** and **EMA of the weights** (absent in the
   multimodal training code).
7. For the GT model, two "minutes on the target" checks (F-58 lidar `delta_t` NaN, F-94 camera init) are still hypotheses a month after they were
   written down. They can invalidate the whole GT ranking. Do them before any GT idea.
8. The 2 Hz training vs deployment rate risk is real by mechanism, **but it cannot show in F1 / mAP if the 340 sequences are scored at 2 Hz.**
   It is a field-behaviour risk (false AEB), not an F1 lever, unless the ruler changes. Owner question 1.
9. The best GT -> release link is not distillation. It is (a) label QA, (b) visibility-aware labels, (c) dense pseudo labels on the unlabelled
   frames between the 2 Hz key frames. Feature distillation comes last.
10. Hand to Copilot only **measurement cards** until the ruler is frozen. A weak assistant that "fixes" a metric mismatch will tune it away.

## What was checked in the code, and where older docs are wrong
| Claim (source) | Verdict | Evidence |
|---|---|---|
| F-56: the radar-dropped guard never fires at batch >= 2 | **Confirmed** | `SD/head.py:446` uses `radar_dropout.all()`; the sampler keeps at least one sample: `values != values.min()` at `SD/head.py:929`. So the radar head and radar queries run on zeroed features for dropped samples |
| F-57: no dropout at batch 1 | Confirmed | same line: with one sample, it is always the minimum |
| F-63: dropped radar becomes a constant | Confirmed | zeroing at `SD/head.py:441` happens before `_radar_embedder` (Conv-BN-ReLU6) at `:482` |
| F-64: out-of-FOV labels are deleted, not ignored | Confirmed | `SD/head.py:825-826` (`fusion_gt.filter(keep_mask)`) |
| F-10: out-of-view camera samples add a constant | Confirmed as mechanism, **impact doubted** | invalid points are sent to u = 1.1 (`SD/deformable_cross_attention.py:289`), `grid_sample(padding_mode="zeros")` (`:689-695`), then `conv + calib_embed -> ReLU6` (`SD/head.py:790-791`). See 1.1 |
| F-13: no iterative reference refinement | Confirmed | one `reference_points` tensor for all layers: `SD/fusion_head.py:1001`, used unchanged in `SD/transformer.py:192-196`; residual clip +-10 m at `SD/fusion_head.py:1468` |
| F-12: one sampling point, unweighted | Confirmed | `cross_attn_num_points: int = 1` (`SD/sparse_detection_parameters.py:55`), `cross_attn_compute_weights=False` (`TC/:338`) |
| F-23: DN loss without batch mask and sample weights | Confirmed | `SD/fusion_head_loss.py:1180-1193` passes neither |
| F-85: ignore tolerance 15 % of range | Confirmed | `SD/fusion_head_loss.py:192-193,604-622` |
| F-61: decode 256, memory 192 | Confirmed, **impact doubted** | `TC/:454`, `S1/:387`. See 1.2 |
| F-67: savers keep 100, metric sees 256 | Partly stale | task `max_num_detections=100` (`TC/:285`) feeds the publishers; the Parquet saver's extractor is built **without** it (`SD/task.py:797-801`), so it uses the head default (224 per the workbench reader note). Three different caps: 100, 224, 256 |
| "Quality head is latent / would KeyError" (F-22) | Stale wording | a Sparse4D-v3 style quality head and its losses exist (`SD/fusion_head.py:1488-1522`, `SD/fusion_head_loss.py:842-917`), off by default (`FusionHeadParams.predict_quality = False`). OPP-15 should start from this code, not from varifocal |
| 2 Hz training | Confirmed for the data set name | `SDT/model.py:191` (`dynamic_objects_bev_multimodal_2Hz:5`) |
| 15 Hz deployment | **Not verifiable in the reference** | I found no rate in the configs. It rests on `scenario_study/02`. Owner question 1 |
| OPP-07 mentions EMA as an option | Understated | there is **no** weight EMA anywhere in the multimodal training path (grep of `xtorch`, `xtorch_common`, `xtorch_usecases/src`: the only hit is `ics/hod/training_ssl.py`) |
| The release model is "the 1v5r sparse detector" | Imprecise | `R1/` is a **two-task** model: sparse detection (loss weight 42, `R1/:349`) + occupancy (12.2, `R1/:382`), iterators 9:1 (`R1/:878-879`), uncertainty weighting with post-normalisation (`R1/:520-521`). `S1/` is the single-task variant. Findings on one are not findings on the other |


## Doubts
**Weak evidence**
- Everything about magnitude. Not one effect here or in the docs has been measured. The ranking is a ranking of mechanisms.
- The radar quality thread (W47-R): two recordings, ten frames each, points only. The mechanism is neat; that the *model's* errors sit on those
  points is unshown, and whether the product interface delivers the fields is unknown.
- The 15 Hz deployment claim: I could not find it in the reference.
- My own demotion of OPP-08 and F-61 is reasoning, not measurement. configs/1v5r_release/demoted.md give the counts that settle both.
- My claim that fusion labels carry no sensor-support test rests on a grep of two files, not on a full read of the loader.

**Where the present direction may be wrong**
- **Tool before finding.** The workbench has thousands of tests and no real result. Each new tab moves the first measurement further away. I would
  freeze features until T2 has produced one table the owner acts on.
- **Radar features before the ruler.** W47-R is the most developed model idea and the least gated. It should wait for R0 and for topics/error_budget.md.
- **F1 at 1 m as the target for a camera + radar model at long range.** If the product needs existence and lane assignment at 150 m, not 1 m
  centre accuracy, then optimising this F1 optimises the wrong thing. The elliptic metric already in the code shows that someone in the project thought so.
- **Handing the work to a weaker assistant now.** Measurement cards are safe to hand over. Design of the matcher, the oracle table, the tracker and
  every change set to the reference is not. The handover file already draws this line; keep it.
- **Treating S1 and R1 as one model.**
