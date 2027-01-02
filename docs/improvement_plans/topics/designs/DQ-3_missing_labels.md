# DQ-3: probably missing labels

Status: plan reviewed (build with changes), **built on made-up data, real data open**. **"Changes after the review" at the end wins over the text before it.** Second source of the review queue ([DQ-2](DQ-2_review_queue.md)).

**[R]** = read in code, **[A]** = assumption. Nothing was run or changed. `SS/` = modules/sensor_state/src/sensor_state, `BE/` = backend/gtdebug_backend, `FE/` = frontend/js/tabs/ext.

## Register
| Step | Status |
|---|---|
| Plan and its review | done |
| Steps 1 to 3: geometry, command, source of the queue | done, reviewed, findings fixed: a neighbour counts as missed only when all models missed it; pieces of one object are joined; a run without a config name is left out. Demo: 47 of 47 planted objects in 40 of 40 drives |
| Known limits | after two missing frames the joining distance is about 12 m, so two unlabelled cars can become one case; the 45 degrees for "in front of us" is a choice, not a stored camera angle; two models that share a config name count as one |
| Step 4: player, a case without a label | done: boxes of all models in three views, following the arrow keys; path from above |
| Step 5: group "Missing" on GT quality, words, docs, D7 | done, every state looked at on made-up data |
| Time and memory with 1000 sequences; share of real missing labels | open, only on the real machine: GT quality > *Find them*, then judge 30 cases |

## 0. In short
- New read-only command `sensor_state missing-labels`, built like `gt-quality`. It reuses the causes of `why` and returns suspicions. The existing queue draws, asks and stores.
- **Suspicion = at least 2 different models, in at least 3 labelled frames in a row, at a place where no label explains the box.**
- Needs one extension of the queue core: a case without a track number is recognised again by place and time.
- **Rejected:** (a) SQL in the backend beside `sequence_errors.py`: fast, but repeats the cause rules. (b) A step of matching: it belongs to one run, this question to several. (c) Simplest: a list from the player filter. It works per sequence and per frame only, with no chain over time and no fair draw.

## 1. Definition
**Box of one model.** All must hold:
| Condition | Source |
|---|---|
| Result of the strict rule (2 m, same class), score at or above **this model's own limit**, per class if set. Scores of two models are never compared | `limit_spec` SS/metrics/rows.py:112; `_pairs` weakspots.py:202 [R] |
| Cause is `unexplained`, `real_unlabelled` or `flicker` | order in why_causes.py:323 [R] |
| Within the evaluation range **and grid** of that match set, and within 100 m | why_config.py:39; core/eval_range.py [R] |
| No **uncounted** label (out of range, unsupported class) within 2 m | new check, see below |

**Left out, and why**
| Cause | Reason |
|---|---|
| duplicate (1.5 m), other class on a label (2 m), wrong place (4 m from a missed label) | the object has a label |
| outside the labelled area, ignore area | nobody promised a label there |
| ghost (same model track was right up to 3 s ago) | the object left or is hidden |
| nothing there | known to have no lidar or radar point |

Three traps:
- **`flicker` must stay in.** It means "model track with one stored frame". A model without lasting track numbers would lose every box. The chain over 3 frames replaces this check.
- **The grid cuts labels, not boxes** (eval_range.py:5 [R]), and `classify_false` ignores labels that count nowhere (why_causes.py:283 [R]). Without the new check, a correct box on such a label looks like a missing label.
- **Points inside predicted boxes are not stored** (why_causes.py:77 [R]). "Something real is there" cannot be calculated today; the person decides.

**Two models, one object (per frame):** same class, closer than 2 m, each model at most once, highest score first. This is the rule of BE/result_layers/merge.py:14 [R]. The module must not import the backend, so it gets a small copy, and a test requires equal results. If two models name different classes, they are not joined (limit of version 1).

**One chain over time (world frame):** box centre plus our pose (`ego_x_m, ego_y_m, ego_yaw_deg`).
- Only neighbouring labelled frames less than 0.7 s apart (`STEP_MAX_S`, label_rules.py:19 [R]).
- Expected place = last place + speed * dt. Speed comes from the last two places; for the first step from the model (`pred_vx/vy`, absolute, in car axes); if missing, standing.
- Gate = 2 m (match distance) + 0.5 * 10 m/s² * dt² (`JUMP_M_S2`), about 3.1 m at 0.47 s. Nearest pair first, each used once.
- **Suspicion:** at least 3 frames in a row (`MIN_TRACK`, label_rules.py:23), each with at least 2 models.
- **Chain touching a label** (a ghost box in it, or a label of its class within the gate just before or after): counted as "continues a labelled object", **not drawn**. Often it is just hidden; *Track has a hole* covers part of it.

**"Different models":** different checkpoint hash; without one, different run family (as `model_key`, store_provider.py:51 [R]). Two score limits of one checkpoint are one model. The same config with two checkpoints counts as two, but the page says "same config: weaker".

**One night, one model:** own rule `one_model`, only when the store has a single model. The chain must last **at least 3 s** (the existing ghost window), so a short memory error is not enough. It is weaker because a temporal model repeats its own mistake: many frames are one opinion, not many. It has its own rate, never mixed.

## 2. Honest limits (on the page, short)
- **Shared mistakes:** models trained on the same labels may agree on the same ghost, and all miss what was never labelled. The list finds some missing labels, never all. An empty list does not prove complete labels.
- **Test data:** may correct test labels. Never a source of training data, a limit or a filter. `usage` comes from the server as today (gt_quality.py:151 [R]).
- **Correcting only where these models agree favours these models.** After a correction, make a new dataset version, score *all* models on it again and never compare across versions.
- **Each model has its own range and classes.** A model that could not see the place is not counted as "did not see it". Shown as "3 of 4 models that could see it".
- Evaluation range not stored: 100 m applies, and the page says so.

## 3. Ranking and the number
- **Largest first:** more models, then more frames, then nearer. No score. At most 2 per sequence, 20 in total (as gt_quality.py:28).
- **Random:** as today, one per sequence, sequences by hash, first 60, blocks of 30.
- **Result text:** "Judged 30: a label is really missing in x to y % **of the sequences with such a suspicion**". Not the share of missing labels in the data, and not to be multiplied.
- The rate belongs to **this set of models**. Their names stand beside it and are stored with each answer.

## 4. Identity without a track number
- Each answer stores the chain as `points: [[frame_time_ns, x_m, y_m], ...]` (car axes) inside `seen`.
- **Same case:** same source, label stream and recording, and at a **common frame time** the places are less than 2 m apart. Nearest first, each answer used once. Class and rule do not matter: the question was about the object.
- If an old answer matches, the case takes over its `case_id`. Otherwise the id is a hash of source, stream, recording, first frame time and place (0.1 m).
- **Therefore the draw must happen after this recognition, in the backend.** If the module drew, a chain that starts one frame earlier would have a new hash and most of the 30 answers would fall out of the rate.
- Survives: new match set, other night, new dataset version, as long as frame times and split hash stay [A].
- **"Changed since"** does not apply: model boxes move with every run. Today's check (5 cm, core.py:31) would reopen every case, so it is switched off per case.
- Label added later: the case disappears; the export says "not in the cases shown now", as today.

## 5. Calculation and storage
- **On request**, by a button. Not when the page opens, not during matching. Newest match set per model on the current dataset version (rule as `plan`, sequence_errors.py:107), at most the 5 newest models.
- One model after the other: `open_run`, `_pairs`, `classify_false(selection=False)`, keep only the remaining boxes, close. Then join and chain per recording in numpy.
- Kept in the cache of the metrics like gt-quality (metrics_gt_quality.py:22 [R]). Nothing new is written except answers. After a restart it is calculated again.
- **Estimate [A], not measured:** 10 to 60 s per model for 1000 sequences, so 1 to 5 min for 5 models; 2 to 4 GB, one model at a time; result of a few MB.
- The default time limit is 120 s (settings.py:59), so this command gets its own of 900 s. The runner does **one calculation at a time** (metrics_run.py:88 [R]): other numbers wait, and the page says so before the start.
- At most 20,000 suspicions go out, whole sequences in hash order, so the draw stays fair. A cut is reported.

```
sensor_state missing-labels --store S --json
{"schema_version":"1","kind":"missing_labels","dataset_version":"..","usage":"test","label_stream":"..","label_kinds":["manual"],
 "models":[{"id":"m0","name":"..","score_limit":0.3,"range_m":100,"same_config_as":null}],
 "rule":"several_models","recordings_checked":0,"continues_label":0,"cut":false,
 "suspicions":[{"recording_key":"..","label_kind":"manual","class":"PassengerCar","frame_index":12,"frame_time_ns":0,
   "x_m":31.2,"y_m":-3.1,"z_m":0.8,"length_m":4.5,"width_m":1.9,"height_m":1.6,"yaw_deg":2.0,"distance_m":31.4,
   "frames":9,"first_frame_index":8,"last_frame_index":16,"seen_by":["m0","m1"],"could_see":["m0","m1","m2"],
   "points":[[0,31.2,-3.1]],"boxes":[["m0",12,31.2,-3.1,0.8,4.5,1.9,1.6,2.0,0.71]]}]}
```
Frame shown: the one with most models, then the nearest. Errors: no match set, or only match sets on older scene facts, as `UsageError` with the fix in the text.

## 6. Queue and player
| Part | Change |
|---|---|
| `core.py` | `Case` gets `compare: bool = True` (False: never "changed"), `boxes`, `id_override`. New pure functions `recognise(cases, answers)` and `draw(cases)` |
| `sources.py` | entry `missing_labels` with rules `several_models`, `one_model`; loading gets the answers for the recognition |
| Stored answer | unchanged: `label_wrong` = label missing, `label_fine` = no label needed. Only the words differ per source, so the file format stays |
| Words, keys | **Label missing** `w`, **No label needed** `r`, **Unsure** `u`. Same keys, no relearning (`n` is taken). Hint: "No label needed: nothing is there, or your labelling rules leave it out" |
| Bar | "3 of 4 models see a PassengerCar at 31 m in 9 frames, no label" |
| `player_case.js` | a case without `object_key` skips `boxOf` and `selectObject` (lines 49 to 52) and centres on the box of the case; same three views |
| Models' boxes | `shown` in sensor_state_layer.js:104, 587 draws **one** box in one frame today [R]. It becomes a list per frame, labelled with model name and score, and follows the arrow keys |
| Export | **today it loads every source (ext/label_review.py:104 [R]) and would calculate for minutes.** Change: only sources with a "wrong" answer, and only what is already loaded; otherwise state "not checked now" |

**Label team table:** same file, new columns at the end: `z_m, length_m, width_m, height_m, yaw_deg, frames, first_frame_index, last_frame_index, models`. `track_id` is empty. Place and size are a **hint where to label, never a finished label**.

DQ-2 left models out while judging because they influence the answer. Here the suspicion is the models' box, so it must be visible. The bar says: "Look at camera and lidar first."

## 7. Where the owner starts
GT quality, new group **Missing** below *Boxes*, row "Several models see it, no label". It has its own request, so the page stays as fast as today.
| State | Text and action |
|---|---|
| not calculated | **Find them** · "Takes a few minutes the first time; other numbers wait meanwhile" |
| no model | "No model result in this folder" · link to import |
| one model | row "One model sees it for 3 s or longer": "Weaker: one opinion. Add a second night" |
| several | **Judge 30 random cases**, **Largest first**, names of the models |
| different ranges | "Model B counts up to 60 m only: beyond that the others decide" |
| too few sequences covered by 2 models | "2 models overlap in 12 of 1000 sequences; only these were searched" |
| none found | "No suspicion in 800 sequences. That does not prove the labels are complete" |
| match set too old | "Match again" with its button |

D7 then leaves the list "Doubts without a check" and gets its check in CONCERNS.md.

## 8. Version 1 and steps
**Left out:** draws by distance, joining different classes, "label ends too early" as its own rule, points in predicted boxes, result kept on disk, training sequences, automatic labels from model boxes.

| # | Step | Tests on made-up data |
|---|---|---|
| 1 | `SS/metrics/missing_labels.py`: pure `join`, `chains`, `suspicions` on arrays | equal to `merge.clusters`; standing, 30 m/s and turning car stay one chain; two parked cars 2.5 m apart stay two; 2 frames do not fire; a gap ends it; missing pose gives no chain |
| 2 | Reading, command, schema, `--json` | label removed from a made-up drive: found. Duplicate, wrong place, ghost, ignore area, label outside the grid: not found. Own limit per class; same checkpoint twice = one model; different ranges |
| 3 | `recognise`, `draw`, source, export, own time limit | chain one frame longer, or boxes 0.5 m off: same answer, rate unchanged; two near objects do not swap; gt_quality ids, draw and CSV columns unchanged; export starts no calculation |
| 4 | Player: case without a label, several boxes | drawn in all three views; arrow keys; late answer of an old case ignored; label cases as before |
| 5 | GT quality group with all states, words, docs, D7 | every state above; plug-in off = page as today; look at light, dark and 40 % scale |

Usable after step 5. Steps 1 and 2 already give a list on the command line. **Do not touch:** `label_rules.py` (its digest is stored with records), `why_causes.py`, matching, the answer file format.

**Accepted when:** a removed label in the demo data is found, judged with one key and is in the CSV; a second made-up night keeps all answers; no file in store, dataset or repo changes.

## 9. Risks
| Risk | Answer |
|---|---|
| Most suspicions are shared ghosts | that is exactly what the 30 cases measure; if the range is low, stop here |
| Labelling rules unknown (distance, hidden, parked) | "No label needed" covers it; ask the label team (FP-05) |
| Fast object without model speed breaks at the first step | gate reaches about 6.6 m/s then; it is missed, never invented |
| Calculation blocks other numbers | started by hand, can be cancelled, text before the start |
| Seeing the box pulls towards "missing" | hint in the bar; `u` costs nothing |

**Only the real machine proves:** time and memory with 1000 sequences; whether two nights cover the same sequences; whether 30 sequences have a suspicion; whether the models deliver speed and lasting track numbers; whether frame times survive a new dataset version; whether the camera picture is good enough to decide.

**Open, blocks nothing:** does the label team want one line per object (assumed) or per frame?

**For the reviewer, check first:** recognition before the draw (section 4), uncounted labels near a box (section 1), export without calculation (section 6).

## Changes after the review

Reviewed against the code by a second model. Verdict: build with changes. Decisions:

1. **Geometry against the labels, no causes.** `classify_false` is not used: it lets boxes on labelled objects through (found labels are skipped, duplicates need the same class), and `ghost` trusts track numbers that a model may reuse. A false box stays a candidate only when, in that frame, against labels of **any class, found or not, counted or not**:
   - its footprint overlaps no label footprint,
   - no label centre is within 1.5 m (the duplicate distance of today),
   - no label that this model missed is within 4 m (the wrong place distance of today).

   The review proposed one radius of 4 m. Rejected: it would hide an unlabelled car in a row of parked ones (about 2.5 m apart), the case we want most. Ignore areas and the labelled area stay excluded as before.
2. **A chain is "continues a labelled object" only** when a label track near its start or end (same gate) has **no label during the frames of the chain**. A neighbour that is labelled all the time does not count. Such chains are left out.
3. **Stable draw.** Sequences in the order of the recording hash only. Inside a sequence: the chain that is recognised with an answer of the random order, otherwise the smallest hash. A digest of the set of models is stored with each answer; the range uses answers of the current set only, the others are shown as a count. Test: every box 0.3 m off in a second night gives the same 30 cases.
4. **Recognised by the mean distance over all common frames**, under 2 m. A second candidate also under 2 m: identity unclear, out of the draw and counted.
5. **Nothing calculates by itself.** A source can say "only on request"; then `summary` and `export` use what is loaded, otherwise they answer "not calculated". Opening GT quality never starts it.
6. **Small answer.** The module returns the chains of the first 60 sequences by hash, the 20 largest and the counts. No cut at 20,000. Own job name, so that another question of the same tab does not stop it, own time limit with its own name in the error text, state "still calculating".
7. **Two models = two different configs.** Two checkpoints of one config are one opinion.
8. **The backend chooses** the match sets and model names and passes them; the module copies only the joining rule, with a test for equality.
9. Small: `points` do not go to the browser (times above 2^53); the bar and its path drawing get their own branch for a case without a label.

**Cut from version 1:** the rule for a single model (the page says "needs two models"), "could see" per model (search only where all chosen models count: `eval_range.common`), `same_config_as`, new CSV columns except `models`.

**Order:** pure geometry and chains, command, source, player, GT quality group. Time and memory are measured on the real machine before the page promises minutes.
