# DQ-4: compare two dataset versions

Status: **step 1 is built (2027-01-02), not reviewed yet**: F1 to F4 were all real, each has a test that failed before (`modules/sensor_state/tests/test_dataset_versions.py`, `tests/backend/test_result_layers_versions.py`); decision DR-51, contract 1.16. Only synthetic data so far. The rest is a plan, not reviewed by a second model. Steps 2 to 6 wait until there are judged cases and a corrected dataset version; before that nobody can use them. Review the plan again before step 2.

**[R]** = read in code, **[A]** = assumed, **[E]** = estimate. Nothing was run or changed.
`SS/` = modules/sensor_state/src/sensor_state, `BE/` = backend/gtdebug_backend, `FE/` = frontend/js/tabs/ext, `LO/` = modules/sensor_state_loomy/src/sensor_state_loomy.

## 0. Verdict
**Most of idea 3 is already built.** `sensor_state versions --changes` and the button *What changed* (card *Results store*) already count sequences new / gone / changed and, per class, labels new, gone, moved, other class, other track number [R: SS/store/versions.py:172-229, FE/storage_results.js:151-161]. **Do not build a second comparison.** Build the three missing things:
1. **Did our corrections arrive?** Nothing answers this. The CSV can only say "not in the cases shown now", which may mean corrected, another store, or pushed out of the list [R: BE/label_review/export.py:18].
2. **Where to look:** the answer deliberately names no sequence [R: versions.py:6, DR-40 (5)].
3. **Four faults that can make today's answer missing or misleading** (section 2).

## 1. Questions and decisions
| Question | Today | Afterwards |
|---|---|---|
| Did the label team's corrections arrive? | open each case by hand | "18 of 21 arrived"; send the other 3 back |
| Did anything else change silently? | totals per class | the changed sequences without an answer of ours, one click each |
| Are scores still comparable? | tools refuse two versions | the same, plus a reason: how many labels changed |

**What the owner does differently:** after each new version, open GT quality, read one sentence, return the open corrections, look at the unexpected changes, then match all models again.
**Value is thin** while no corrected version exists. Without judged cases, only the second row helps.

## 2. What exists
| Fact | Evidence |
|---|---|
| "Dataset version" means two things: the **number** in the Loomy folder name, and the **id** of a facts build (content hash). `versions` groups builds with the same data | LO/catalog.py:163-171; versions.py:3-7, 69-73 |
| Only the same dataset name **and split** are compared | versions.py:182-183 |
| Shared keys: `recording_key` (split hash), `frame_key` (recording, clock, exact ns), raw `track_id` | LO/reader.py:183, 255; SS/core/keys.py:17 |
| **Not shared** when the label processor changes: `track_key`, `object_key` (they contain `label_set`) | keys.py:21-26; reader.py:202-206 |
| Different labels are read one sequence at a time, two threads | versions.py:198-209 |
| An answer stores recording, track number, frame time, dataset version id, and the label as seen (class, x, y, length, heading, rule value) | BE/label_review/core.py:113-117; sources.py:71 |
| Two models on different versions: refused in metrics, weak spots, why and questions; not selectable in Scorecard; older imports say so | metrics/engine.py:505; weakspots.py:714; why.py:168; questions/ask.py:494; scorecard_store.js:116; dataset_versions_logic.js:25 |

**Faults found by reading; each needs a failing test first**
- **F1. Hidden in results folders.** A per-model folder lists only its pinned version, so the wrapper returns "no versions" although the base store has two [R: BE/sensor_state_view/catalog.py:124-130; BE/result_layers/versions.py:52-53].
- **F2. Frames are not separated.** Labels of a dropped frame count as "gone" labels. If all frame times shift by 1 ns, every label is "gone" and "new" [R: the join needs an equal `frame_key`, versions.py:42, 47].
- **F3. Order is by build time, not number.** Building 13 after 14 reports the change backwards [R: versions.py:116, 176-179]. The workbench would then also show 13 by default, as the newest complete build [R: catalog.py:223-225].
- **F4. Sensor changes can go unseen.** If `label_set` changes, no fact group counts as made the same way. Sequences with equal boxes then count as "the same"; only a line "not compared" hints at it [R: versions.py:79-85, 201-217].

**Needs the original files:** anything for versions without scene facts (so all large training sets), label fields the facts do not keep, and why a sequence is gone (left out, failed batch, moved to another split).

**13 against 14:** training on 13 and testing on 14 does not make scores incomparable. What counts is that all models are scored on the same test version. Test drives inside the training set are concern D2, a separate check.

## 3. Matching labels
| Step | Rule | Source |
|---|---|---|
| Sequence | equal split hash; none in common: "identity changed, cannot compare" | exists; message new |
| Frame | equal time in ns, **no tolerance**; a common sequence without a common frame: "not compared, other frame times", never gone + new | new (F2) |
| Same label | same frame, kind and track number | exists |
| Renumbered | gone + new, same class, each other's nearest, under 0.1 m | exists |
| Moved | centre 0.1 m, size 0.1 m or heading 2 degrees; less is "slightly" | exists, DR-40 |
| New / gone | the rest, **only in frames both versions have**; labels of new or gone frames counted apart | new (F2) |

**Limit:** a label renumbered *and* moved by over 0.1 m counts as gone + new. Two labels with one number in a frame get `#2` by file order [R: reader.py:73-91], so a changed order can look like a move.

**Did a correction arrive?** For every `label_wrong` answer of this usage and label stream. The tolerance is the one of the judging bar: 0.05 m, 1 degree (core.py:22).

| State | When |
|---|---|
| **changed** | class, place, length or heading differs from what was judged |
| **removed** | no label with this number, and none of its class within 0.1 m |
| **fixed beside it** | label unchanged, but the rule no longer fires (a neighbour frame, the second box or the hole was repaired). Only if the rule file is the same |
| **as judged** | label unchanged and the rule still fires: **not arrived** |
| **cannot tell** | sequence or frame missing, other rule file with an unchanged label, or other label stream |

- *changed* and *removed* say **something was done, not that it is right**. If the rule still fires on a changed label: "changed, still suspicious".
- **Missing labels:** arrived in k of n judged frames when the new version has a label within 2 m (`SAME_PLACE_M`) **that the old one did not have**. Without that condition, a neighbour in a group of pedestrians would count. Needs the old version in the store.
- Answers given on the new version itself are left out: nobody could have corrected them yet.
- **Judged fine, but changed** is listed too: the cheapest sign of a silent change.

## 4. Where it is calculated
| Option | For | Against |
|---|---|---|
| **A. Extend `versions --changes` (recommended)** | engine, tests and page exist; test data allowed; read-only | needs facts of both versions |
| B. Dataset check over original files | works for training | `run.py` refuses test (keep that), and test is the main case |
| C. Compare label file digests in the two sample tables, open only files that differ | the only realistic way for training | new reader code; a rewritten file looks changed |

**Decision: A now, C later as a TRAIN / VAL check, never for test.** Rejected: B for everything.

| Cost [E] | 1000 test sequences | Large training set (100,000) |
|---|---|---|
| Facts of the new version | DR-39 implies about 10 s per sequence, so up to 3 h if all are new. Unchanged ones are reused, **but a new label processor recomputes all** (`label_set` is in every fingerprint [R: app.py:203-211, planner.py:101-110]) | over 10 days: not an option |
| Comparison | seconds if few changed, 1 to 2 min if all did. Measured: 7 s for 350 sequences, but with only 40 labels each (DR-40) | C: two table reads, minutes; plus about 0.4 s per changed sequence (40 frames [A], 10 ms per seek) |
| Memory | under 1 GB, one sequence at a time | C: about 0.6 GB per version in Arrow, several times that as Python lists |

The wrapper stops after 120 s [R: BE/result_layers/versions.py:23]; use the setting `sensor_state.metrics_timeout_s` instead.

**Interface (additive, contract 1.19, because step 1 took 1.16, `versions --use` took 1.17, three or four runs (UI-2) took 1.18 and already gives `changes.frames`; default output unchanged)**
```
python -m sensor_state versions --store S --changes [OLD NEW] --detail [--labels asked.json] --json
```
- `changes.frames`: `{new, gone, labels_in_new, labels_in_gone}` (counts).
- `changes.detail`: at most 50 sequences, most changes first: `{recording_key, new, gone, moved, class_changed, renumbered, frames_new, frames_gone, cases[<=3]}`. Case: `{what, frame_index, object_key | null, track_id, class_before, class_after, moved_m, size_m, turned_deg}`.
- `asked.json`, schema `label_lookup/1`: `[{id, rule, rules_sha256, recording_key, track_id, frame_time_ns, seen, points?}]`. Answer `changes.asked`: `[{id, state, why, rule_fires: bool | null, frames_found?, frames_asked?}]`. Unknown schema or bad row: usage error, exit 2.
- The module knows nothing about reviews: it only looks up labels. The workbench writes the file to a private temp folder and deletes it.

## 5. The page
**GT quality, card *Evaluated sequences*, a block at the top; no new tab.** Shown only when the store has two versions of the data. *What changed* in the Results store then opens this block, so there is one place.

> **Version 15 against 14:** 18 of 21 corrections arrived, 3 are as you judged them. 6 more sequences changed without an answer of yours.

| | Labels | Sequences | |
|---|---|---|---|
| Corrections not arrived | 3 | 3 | open |
| Judged fine, but changed | 1 | 1 | open |
| Changed without an answer | 212 | 6 | open |
| Frames new / gone | 0 / 12 | 1 | open |
| Sequences new / gone | | 4 / 1 | |

- Opening a line shows at most 20 cases as buttons, as the rules do. A click opens the player through `showRecording` (FE/scene_facts_open.js:67). A gone label has nothing to select, so the button says "label gone here" and opens the frame.
- The counts per class (today's words) fold out below.
- **Scores:** one sentence, no new lock: "Labels changed, so scores of 14 and 15 cannot be compared. Match all models again, no GPU; if sensor data changed, run them again."
- **States:** no answers yet ("no label was judged wrong, so there is nothing to look for"); old version missing (how to build it); comparing (seconds); failed (reason, *Try again*); nothing changed ("the labels are the same"). Plug-in `label_review` off: the block without the correction lines.

## 6. Honest limits and test rules
- It shows **that** labels changed, never that they are better. An error in both versions stays invisible.
- The judging answer has no width, height or z: a correction of only these reads "as judged" if the rule still fires.
- "Without an answer of yours" is not an error: the label team may have repaired more. It is counted per sequence, not per label.
- **Test labels may be compared and corrected.** Nothing here goes to `split_quality`, sets a limit or chooses training data. The answer carries `usage`, and the sentence from the review stands beside it.
- Missing-label places come from models, so those corrections favour these models: score **all** models again.

## 7. Version 1
| # | Step, files | Test with synthetic data | Do not touch |
|---|---|---|---|
| 1 | **Repair F1 to F4**: SS/store/versions.py, BE/result_layers/versions.py. Order by number when both have one; count frames apart; say "sensor data not compared" | results folder shows both versions; 13 built after 14 is still "before"; dropped frame: no gone labels; shifted times: "not compared"; new `label_set` with equal boxes | limits of DR-40, keys, layout |
| 2 | **`--detail`**, schema, new DR (names only on request) | default output has no names (existing test stays); caps 50 and 3; store hashes equal before and after | `label_rules.py` |
| 3 | **`--labels`**: new SS/store/label_lookup.py; rules run only on the asked sequences | one case per state; repaired neighbour; renumbered; pedestrian beside a missing label; other rule digest; same rule result as on the full store | `BE/label_review/core.py` |
| 4 | **Routes**: `metrics/versions` in sensor_state_view, `POST arrived` in ext/label_review.py | guards; plug-in off = 404; answers made on the new version left out; train and test never mixed | answer file format |
| 5 | **Block**: FE/version_block.js + logic, one call in gt_quality.js | all states; 0 / 1 / many; keyboard; light and dark | other cards |
| 6 | Docs: gt_quality, label_review, storage; CONCERNS gate 1; demo with a second, partly corrected version | the owner's path in the demo | |

Step 1 is useful alone. Steps 1 to 3 already work in a terminal.
**Left out:** training data (option C), old box drawn beside the new one, free choice of two versions on the page, sequences moved between splits, scores by changed label, export of the differences.
**Acceptance:** in the demo with 5 planted corrections (4 done, 1 not) and 2 silent changes, the page says 4 of 5, lists the one and both sequences, and each opens with one click.

**Risks**
| Risk | Answer |
|---|---|
| New version rewrites track numbers or split hashes | renumbering counted; no common sequence or frame is said plainly, never guessed |
| `contract/schemas/` is a danger zone (module AGENTS.md) | additive only, new DR, reviewer before merge |
| Two tolerances (0.05 m for answers, 0.1 m for changes) confuse | each keeps its existing meaning; the page names both in the fold-out |
| Player shows labels of another version than the block [A] | step 5 checks this; if they differ, no case buttons and the reason |

**Only the real machine proves:** whether split hash, frame times and track numbers survive a new version; whether corrections change the label processor (full rebuild); the time with 1000 real sequences; how many labels only differ by rounding.

**Questions for the owner**
1. Are corrections delivered as a **new version number** in the same dataset, or under another name? Another name is refused today. *Assumed: same name.*
2. Do you need 13 against 14 for **test**, or does this start with the next version? 13 would need its own facts build, and because of F3 it would become the default view. *Assumed: start with the next version.*
3. Is the old dataset folder still there when the new one arrives? It is needed for the first build, so that unchanged sequences are reused (features/storage.md, "A new version of the dataset").
4. Which comes first after version 1: training data (option C), or the old box drawn beside the new one?
