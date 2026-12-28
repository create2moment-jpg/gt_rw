# Verdict on the two literature studies and the function review

Date 2026-12-28. Judge: Fable. Nothing was trained or run; code was read in the reference (`project`, read-only).
Marks: **[H]** hypothesis, **[P]** read in a paper by the study (link; not re-read by me), **[M]** measured (none yet), **[C]** read by me in the code.
Aliases as in `docs/improvement_plans/README.md` (`SD/`, `TC/`, `GT/`, `MM/` = `xtorch_usecases/src/xtorch_usecases/multimodal/`).

## 1. What I checked in the code, and what it changes
| Claim a top item rests on | Verdict | Evidence [C] |
|---|---|---|
| One reference point for all decoder layers | true | `SD/fusion_head.py:991,1001` (one `rescaled_positions`), `SD/transformer.py:305-312` (same kwargs to every layer), `SD/fusion_head.py:1468` |
| ... so "all layers look at the wrong place" | **only half true** | sampling point = reference + offset predicted from the query (`SD/deformable_cross_attention.py:196-199`, class `PositionPredictor`), so layers 2-4 can already move. And a memory query starts at last frame's *predicted box* (`SD/fusion_head.py:1096,1115`). The room is in new objects and in layer 1 |
| "Measure the error per layer on saved outputs" | **not possible** | the saver writes final boxes only (`xtorch_extensions/.../savers/bbox3d_prediction_saver.py`, `_decode_tracked_box3d_decoding`). Possible instead: evaluate with `drop_last_decoder_layers` (`SD/transformer.py:300-301`; head is shared by all layers) |
| Quality head exists, is off, not in the loss list, not in the score | true | `SD/sparse_detection_parameters.py:207`; `SD/task.py` `subloss_configs` has no centerness key; `_compute_scores_indices_labels_keep_slot` (`SD/fusion_head.py:126-178`) uses class logits only |
| "Quality losses train only the quality head" (loss docstring, taken over by the study as "head only first") | **false as written** | targets are detached, but the head reads `output_queries` without detach (`SD/fusion_head.py:1019`), so the loss also trains the decoder. Head-only needs an explicit freeze and BatchNorm in eval mode |
| Centerness target fits our ruler | **no** | target = exp(-error / (1.0 m + 0.05 x range)) (`SD/fusion_head_loss.py:897-898`, `SD/definitions.py:654-656`): at 100 m a 1.5 m error still gets 0.78. evil judges 1.0 m absolute |
| No EMA | true | grep of `xtorch`, `xtorch_common`, `xtorch_usecases`: only `ics/hod/training_ssl.py:208` |
| "Kill EMA by averaging the last saved checkpoints" | **wrong test** | checkpoints are one per epoch (`MM/configs/run.py:626-636`, `save_top_k=-1`). Weights one epoch apart on a cosine schedule are not an EMA; a bad result would kill nothing |
| Radar pooling axis order | true (main session) | plus: pooling reads the raw map, the decoder the embedded one (`SD/head.py:473` against `:482`), projected by its own `nn.Linear(64, C)` (`SD/fusion_head.py:748`) |
| GT: "no export" | **our README is wrong** | `GT/model.py:220` ("higher value breaks onnx"), ONNX evaluation at `:435-443`. Every GT model change must still export to ONNX (not QNN) |
| GT: epoch checkpoints exist | true | same `ModelCheckpoint`; a checkpoint ensemble needs no training |
| Augmentation absent | true, **and it was switched off by someone** | `train_transforms=[]  # [GlobalAffineTransformationConfig(...)]` (`MM/configs/model/release_temporal/model.py:556,1538`, `release_temporal_1v5r/model.py:444`). Ask why before building it again |
| GT pipeline already tracks backward + forward | **not verifiable in the reference** | documentation only. Fact to fetch (addition to card C1) |

## 2. Final ranking, 1v5r (S1 / R1)
| # | ID | What | Reason | Certainty | Cost | First no-training check |
|---|---|---|---|---|---|---|
| 1 | R-1 + error table | freeze the ruler, count the errors | decides all below; a ruler effect can be larger than any lever [P: [LET-3D-AP](https://ar5iv.labs.arxiv.org/html/2206.07705)] | high | S | cards C3, C4, C6 |
| 2 | R-5 | EMA saved beside the raw weights in **every** training | free, attributed inside one run; size small [P: +0.3 AP, [OD-DETR](https://ar5iv.labs.arxiv.org/html/2406.05791), 2D only] | mechanism high, size low | S (one callback) | score of each epoch checkpoint (`MM/evaluate_multi_ckpt.py`): swing between the last epochs |
| 3 | R-4 | reference refinement per layer (same code as G-7) | aims at centre error, which F1 at 1 m measures [P: +1.5 mAP [RCTrans](https://arxiv.org/html/2412.12799v1), +1.6 AP [Deformable DETR](https://ar5iv.labs.arxiv.org/html/2010.04159)]; smaller here, see section 1 [H] | medium | M | C8 (layer readout) and C9 (centre error by track age) |
| 4 | R-8 (new) | quality head into the score | code exists; cheap head-only fine-tune; precision only [P: +0.1 to +0.7 mAP, [Sparse4Dv3](https://arxiv.org/pdf/2311.11722)] | medium-low | S-M | C10 (bounded oracle) |
| 5 | R-2 | labels the sensors cannot see become ignore | mechanism sound, no controlled paper [H]; evaluation precedent [P: [nuScenes rules](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/detection/README.md)] | low for size | S / M | cause "sensor" in C4 |
| 6 | R-3 | radar dropout repair | correctness; nominal score probably inside noise [H] | bug high, gain low | M | C5 |
| 7 | R-10 (new) | frame-rate sensitivity | can cost more in the car than the rest gains [P: [ASAP](https://arxiv.org/html/2212.08914), conflicting with StreamPETR]; invisible on a 2 Hz ruler | open | S if full-rate labelled data exist | owner question 1 first |
**Now (max two levers): R-4 and R-8** are designed and built with off switches here; each is trained only if its check passes. R-5 is not counted as a lever: it changes no training, only what is saved.
**Wait for the error table:** R-2 fix, R-3, R-6, R-7, R-9 (radar query content, after the axis fix), R-11 (ring denoising), R-12 (camera proposals), R-13 (Doppler direction).

## 3. Final ranking, GT
| # | ID | What | Reason | Certainty | Cost | First no-training check |
|---|---|---|---|---|---|---|
| 1 | G-1 | runtime facts, now six | a wrong fact voids every GT number | high | minutes | card C1 + its addition |
| 2 | G-2 | the whole chain on manual labels: raw model, after tracker, final label | shows where quality is made or lost; no paper needed | high | S | is itself the check |
| 3 | G-3 | behind the existing tracker: one size per track, smoothing, checked gap filling | most repeated offboard result [P: +0.64 HOTA [BiTrack](https://arxiv.org/abs/2406.18414); corner anchoring [Auto4D](https://arxiv.org/abs/2101.06586)] | medium | S-M, no training | size spread inside tracks; "perfect size" oracle |
| 4 | G-9 (new) | label confidence per box and track from a small model after the fact | no detector change; needed for the teacher gate L3 [P: AUROC .862 to .963, [LMD](https://arxiv.org/abs/2306.07835)] | medium | S | AUROC of the raw score on the manual overlap |
| 5 | G-6 | repairs + EMA, one training | sound baseline for GT | bug high, gain low | M | G-1 done |
| 6 | G-7 | refinement (code of R-4); lidar heatmap queries as a second, separate arm | [P: heatmap start 60.0 against 46.9 in [TransFusion](https://arxiv.org/abs/2203.11496), short schedule]; much smaller with our memory and 8 long epochs [H] | medium-low | M each | distance from missed manual objects to the nearest start point; C8 on GT |
| 7 | G-5 | 3 to 5 sweeps, not more | [P: saturation, [3DAL](https://arxiv.org/abs/2103.05073), [MPPNet](https://arxiv.org/abs/2205.05979)] | medium | M-L | objects that pass 5 points with 3 sweeps |
**Now (max two levers): G-3 and G-9.** Both read boxes and points, write boxes or a number, import no detector, need no training.
**Wait:** G-4 (ensemble of epoch checkpoints only), G-8 (lidar time of moving objects), G-10 (learned track refiner), augmentation, camera backbone.

## 4. What the studies got wrong or oversold
1. **R-4 as a clear number one, "High".** See section 1: memory queries are already refined from frame to frame, and the learned offset moves the sample. [H] the gain sits in the first frames of a track. C9 measures exactly that share before any training.
2. **Kill tests that cannot be run or cannot kill:** per-layer error "on saved outputs"; EMA by checkpoint averaging; the lidar-time test "no speed trend against manual labels = no problem", although the same study says the manual labels probably share the error (then model and label shift together and the trend is flat).
3. **Quality head "Medium value, small cost".** The source gain is +0.1 mAP for centerness alone. The proposed oracle (score x exp(-error to label)) deletes every false box and is always huge; it must be limited to boxes that have a label within 4 m. The target scale does not fit a 1 m ruler. Head-only training needs a real freeze.
4. **Doppler direction at rank 4.** Evidence is one radar, radar-only ([RadarPillars](https://arxiv.org/html/2408.05020v1)); the study's own section B8 says radar feature gains fade once the camera is there. It is an input interface change on the device. Not before the error table shows velocity or moving-object errors.
5. **GT bundle "repairs + EMA + augmentation".** Three changes in one run. Sequence-consistent flips with five cameras, ego motion and velocity are a bug source, and the existing transform was commented out by the team.
6. **"Lidar time error" at GT rank 3.** One preprint on 30 sequences; our own number (F-157) is an estimate; whether per-point time still exists is unknown. A fact to fetch, not a work item yet.
7. **The 1v5r order "repair, then item 1, then items 2 and 6"** is three to four trainings without the error table. It ignores the rule of this folder.
8. **Not wrong, but thin:** most gains are nuScenes, 6 cameras, 50 m. The study says so; the ranking then uses them anyway.

## 5. Contradictions with our plans, and who is right
| Plan | Study says | Right | Consequence |
|---|---|---|---|
| R-4 "refinement, then radar-query content" | content step hits the axis defect | **study** | content leaves R-4 and becomes R-9; card C7 first |
| R-4 kill test needs query origin per prediction | error per layer | **neither as written** | C8 + C9 need no saver change |
| R-5 "certainty medium" | +0.3 AP in the one clean pair | **study** on size, **plan** on method | keep as ride-along, expect little, new check |
| R-6 inference only | "partly contradicted" | **plan** (it already names the training fix as step 2) | link to R-8 and R-11, no other change |
| R-7 dense labels | neighbours of labelled frames add less than new scenes | **study** | add the control arm "same frame count, new recordings" |
| G-3 "the model is causal, add offline tracking" | a backward + forward tracker already exists behind the model | **study, if the fact holds** | G-3 rewritten: measure the chain, then size, smoothing, gaps |
| G-4 test-time flips | model never saw a flip | **study** | flips removed; ensemble of epoch checkpoints, merged before tracking |
| G-5 "multi-sweep as written" | 3 to 5, with real point time | **study** | limit added |
| G-6 | "too narrow, add augmentation" | **plan** | one change per training stays |
| G-7 "after G-1..G-6" | "move up" | **plan**, until G-2 shows misses dominate | gate added |
| GT README "no export" | ONNX export exists | **study** | README line corrected, export note in G-7 |
| "Rate is not an F1 lever" | true on 2 Hz, risky in the car | **both** | R-10, behind owner question 1 |

## 6. Order of experiments over both models (small training budget)
**Step 0, no training:** C1 (+ addition), C2 to C6, then C7 to C10, then the error table and the decision meeting.
| # | Training | Model | The one change | Decides | Shared |
|---|---|---|---|---|---|
| T-A | baseline repeat, new seed | 1v5r | none; EMA weights saved beside the raw ones | seed noise (against the existing checkpoint), R-5 | EMA callback serves GT too |
| T-B | head-only fine-tune on the frozen T-A model (a fraction of a training) | 1v5r | quality head, score x centerness | R-8; only if C10 is material | wiring serves GT (label confidence) |
| T-C | full training | 1v5r | the lever the table picks. Default candidate R-4 if C8 and C9 pass; R-2 if "no sensor support" is the largest bucket; R-3 if C5 shows a broken radar-off path | that lever | R-4 code = G-7 code |
| T-D | full training | GT | G-6 repairs, EMA saved beside | GT baseline, EMA on GT | F-23 / F-49 repairs are the same code as for 1v5r |
| T-E | full training | GT | refinement, **only if T-C showed a gain on 1v5r** or the G-7 gate passes | G-7 | - |
1v5r goes first for shared code: its training is the cheaper one (5 epochs, `SDT/model.py:198`, against 8 x 600k frames, `GT/definitions.py:25-26`).
If the budget is two trainings in total: T-A and T-C. T-B is cheap and can ride on T-A's checkpoint. GT then gets only the no-training work (G-1, G-2, G-3, G-9).

## 7. Stop rules
1. A no-training check fails: the lever is not trained. No second, softer check.
2. A gain inside the interval (seed pair from T-A, bootstrap by sequence) is "no effect". The lever is closed, not tuned.
3. Loss or metric leaves the baseline curve in the first epoch: stop the run, inspect, do not adjust weights to save it.
4. Two levers without effect: stop model changes, move to the data side (R-2, label QA L1).
5. Two numbers that should agree do not (parity, off-switch identity): stop and send the log; never tune.
6. G-3: added false boxes >= recovered boxes, or F1 at 1 m falls after the size step: stop that step.
7. Any change that needs TEST sequences for training, mining, thresholds or pseudo labels: refused.

## 8. Not to be done
- No training before the error table, except T-A.
- No bundle of two levers in one run. No sweep of a hyper-parameter (one value, written down first).
- No Doppler or radar quality features before gate R0 and the error table. No point transformer for radar, no dense BEV rewrite, no larger backbone in the release model, no longer memory queue.
- No test-time flips on a model trained without them. No separate parked / moving models. No vision-language labeller as label source.
- No augmentation build before the owner has said why the existing transform is off.
- No radar-query content training before C7 is green.
- No learned track refiner before G-3 has shown what rules leave over, and before the number of manual *tracks* is known.
- No quality-head oracle without the 4 m limit; no claim "kills EMA" from averaged epoch checkpoints.
- Nothing from a paper is quoted as an expected gain for our data. All sizes stay [H] until a row says measured.

## 9. Open facts I could not settle
Lightning version (decides whether a built-in weight-averaging callback exists); whether a freeze mechanism exists in the training config; whether the composed config accepts the `drop_last_decoder_layers` override at evaluation; whether the backward tracker is on; whether full-rate labelled data exist; why `train_transforms` was emptied.
