# DQ-2: review queue for label suspicions

Status: **plan reviewed 2027-01-01 (Fable): build with changes; being built**. Owner: "Please proceed with your most valuable suggestions" ([brainstorm](../../brainstorms/2027-01-01_data_loop_features.md), no. 1).

## Register
| Step | Status |
|---|---|
| Plan | done |
| Review of the plan | done, see "Changes after the review" |
| Steps 1 to 3: draw, store, routes | done |
| Step 5: bar and player hooks | done. A key press to the next case drawn: 4.2 s typical without, 0.6 to 0.8 s with the next case read ahead (made-up drives, 380,000 points, 1.2 s of disk per frame, 3 s of looking per case). Answering after 1.5 s: 2.7 s |
| Step 6: line and buttons on GT quality | done |
| Docs ([features/label_review.md](../../../../features/label_review.md)) and a look in the browser: 1700 and 1100 px, dark and light, scaled to 40 % | done |
| Code review, push: **usable here** | open |
| Real recordings on the target machine: time per case, and whether the camera picture is sharp enough at 4x zoom | open |
| Step 4: path view | built. SVG instead of a canvas (follows the theme, readable by a screen reader); turned so that the object drives to the right, so a low picture is enough. Data: three more columns in the request of the facts, only while judging. Time per case as before (two runs each, 14 cases, 3 s of looking, PC busy: median 2.4 and 2.2 s without, 1.8 and 2.5 s with) |
| *Turns around* fired twice for one wrong label, and the draw could choose the correct box after it. Now once per wrong stretch, at the label that is turned against most labels of its track | done (rule change, before anyone judged) |
| Training sample (7) | open |

## Changes after the review: these win over the plan below
1. **Draw by sequence:** order the sequences by `sha256("draw/1|rule|recording_key")`, take inside each the case with the smallest row hash. First 60. The result reads "label wrong in 42 to 86 % **of the sequences with this suspicion**", and is never multiplied with the number of cases.
2. **New data in between:** the summary says "30 judged, 5 new cases before this point". *Continue* goes to gaps first. A skip is stored (`skipped`), so a gap is known from a new case.
3. **`queue` keeps its case list in the plug-in** (few, bounded, keyed by the state of the store). `judge` reads only that; when it is gone: 409, and the page loads the queue again. An answer never waits for a calculation.
4. **Next case ahead:** measure opening in step 5; loading the next recording ahead belongs to version 1 if the next case takes over 1 s here.
5. **`openCase` resolves `drawn`, `no_box` or `no_recording`**, each with its own state in the bar. The layer of the models stays as the user has it.
6. **Words:** buttons *Label wrong* (`w`), *Label fine* (`r`), *Unsure* (`u`). After each answer one line: "Case 7: label wrong. z to undo". The stored verdict is `label_fine`.
7. **Unclear identity:** rows whose (recording, track number, time) is not unique stay out of the draw and are counted on the page. The tolerance for "label changed" depends on the unit: 0.05 m, 1 degree, 0 frames.
8. **Cut from version 1:** reviewer setting and disagreement (the field stays, "A"), distance bands, `rates_for_limits` and `rule_evidence` (built with their first user), `GET all`.
9. **`usage` is `train` only for an exact match without regard to case;** everything else counts as test. Rates are never summed over usages. The sentence beside the rate stays.
10. **Range only at the end of a block of 30**, or at the end of the draw; before that "12 of 30 judged".
11. **Path view and training sample follow** after the first usable version.

## Plan
**[R]** = read in code, **[A]** = assumption. Nothing was run or changed. `SS/` = modules/sensor_state/src/sensor_state, `BE/` = backend/gtdebug_backend, `FE/` = frontend/js/tabs/ext.

### 0. Decisions in short
1. **New switchable plug-in `task.label_review`**: a small store plus a judging bar in the Sensor Player. GT quality only starts it and shows the result.
2. **Two orders.** *Random* is the only one a rate comes from. *Largest first* finds errors for the label team.
3. **The random draw takes at most one case per sequence.** So cases are independent and a normal range for few cases is honest.
4. **Judgements are an append-only file in the user's settings folder**, not in the repo and not in `artifacts/`.
5. **Version 1 covers the 8 label rules.** The 4 frame rules (gap, all tracks jump, lidar / position moment) stay as links: an eye on one box cannot judge them.
6. **Training cases** work with the same page once scene facts of training sequences exist. The dataset checks cannot feed the queue: they store counts, no cases.

### 1. What I found
| Fact | Evidence |
|---|---|
| Cases = largest 20, at most two per sequence | SS/metrics/gt_quality.py:22, 66-80 |
| **A case opens at the frame, but its object is not selected.** Cases carry `track_key`, no `object_key`; the page passes only recording and frame | gt_quality.py:76-78; HEAD FE/gt_quality.js, `play`; scene_facts_open.js:80 |
| The player can already open a recording + frame + object | `openElsewhere`, `takePending`: FE/sensor_state_layer.js:586, 292 |
| Opening from a page drops all caches and rebuilds the player if it is open: too slow for "next" | scene_facts_open.js `findSequence`; main.js:990-1008 |
| With the sensor state on, the views do not zoom to a selected object | player.js:195 (`autoFocus: !ss.ownsViews()`) |
| The best camera for the selected object is chosen, but without a crop | sensor_state_layer.js:528-539 |
| The track strip shows visibility, radar and lidar counts over time, not the place | sensor_state_card.js:225-290 |
| `track_key` contains the processor version of the labels, so it changes with a new one. Raw `track_id` and frame time are stored too | SS/core/keys.py:20; sensor_state_loomy/reader.py:202-206; SS/core/spine/object.py:36-43 |
| `sessions/` is **not** git-ignored (`git check-ignore`) | .gitignore |
| Closest precedent: AEB review (real / false / unsure, note, CSV, stale rows). Its table is built from AEB columns | BE/aeb/review_store.py:25-52 |
| A Wilson range exists, in the evidence package | BE/evidence/analysis.py:36 |
| The store manifest knows its split (`reader.params.split`); the gt-quality answer does not pass it on | SS/app.py:455-464; gt_quality.py:117 |
| Dataset checks refuse the test split; results are counts per recording | tools/dataset_checks/run.py, label_quality.py `measure` (HEAD) |
| Scene facts can be built for TRAIN, but "number of sequences" takes the **first N by time** | 64_scene_facts.sh:14; tools/sensor_state/scene_facts.py:143-150, 279 |
| `split_quality` records carry the digest of the whole rule file | tools/dataset_checks/_to_records.py (HEAD), `rules_digest` |

**Consequence of the last row:** do not edit `label_rules.py` for this feature. Every edit changes the digest and separates new records from old ones.

**Reuse of bookmarks and FP/FN verdicts: no.** A session is one JSON document the browser sends whole (BE/sessions.py:58-74): no history, no stable case identity, one reviewer, and a folder git can pick up. Reused instead: AEB's three answers and key handling, the guards, the player link.

### 2. The owner's path
1. **GT quality**, click a rule. Above the list: **Judge 30 random cases** (primary), **Largest first** (secondary), and the result so far.
2. The player opens at case 1: object selected, views zoomed, a judging bar at the bottom.
3. One key per case; the next opens by itself. After 30: "30 judged. Label wrong in 42 to 86 %", with **Back to GT quality**, **Judge 30 more**, **Download for the label team**.
4. Closing midway loses nothing; the button then says **Continue, 12 of 30**.

| Key | Action | |
|---|---|---|
| `w` / `r` / `u` | label **w**rong / label **r**ight / **u**nsure, then next | free [R] |
| `s` | skip; stays open and is counted as skipped | free |
| `z` | undo the last answer and show that case again | free |
| `e` | note (Enter saves, Esc leaves) | free |
| `x` | leave the queue | free |
| arrows, Space | frame before / after, play: unchanged | taken |

Taken [R]: arrows, Home, End, Space, `[ ] / Esc b R t c ?`, digits (core/keyboard.js:53-74); `o v , . i` (sensor_state_layer.js:811-817); `d n N`, Alt+digits (result_layers.js:439-446); `+ - 0` in views. Keys act only while the queue is open, never while typing, and ignore key repeat (a held `w` must not judge five cases). **An answer is accepted only once the case is drawn.**

**On screen without searching**
| Needed | Today | To add |
|---|---|---|
| rule in plain words, size, class, distance, case 7 of 30 | no | judging bar |
| the track before and after, and the point that made the rule fire | no | **path view** |
| lidar points around the box | yes, far out | zoom bird's-eye and 3D to the object |
| camera picture of it | whole picture | zoom the camera to the box (`setZoom`, SensorCamera.js:315) |

**Path view** (one canvas, about 320 x 200 px, in the bar): seen from above, fixed in the world, up to 5 frames before and after. Firing frame strong, others thin, labels of other tracks grey. Per rule: *jump* the line between the neighbours and the offset in m; *turns around* heading arrows; *length* and *class* the differing box with its value; *hole* the gap dotted; *new track goes on* and *two boxes* both tracks in two line styles. Other tracks are always drawn, so the second object needs no change in the rules. Data: route `bundle` with `length_m, width_m, yaw_deg` added (not in `CORE_COLUMNS`, sensor_state_model.js:81) and the poses of route `link`.

**Small remote view:** the desktop is scaled down there, not narrow, so size counts and not responsive layout. Case line at least 20 px, three answer buttons at least 56 px high with their key on them, bar over the full width and always visible. Below 1100 px page width the path view goes above the buttons. Answers are not coloured red / green; the chosen one is filled and named in text.

**States:** loading ("Opening case 7"); cannot be opened (reason, *Skip*, *Player settings*); no cases; fewer than 30 sequences ("only 11 sequences have this case: 11 is all there is"); save failed (**case stays open, answer not lost**, *Try again*).

### 3. Which cases, and the number
**Draw.** Per rule, kind of labels and split: sort all fired rows by `sha256("draw/1|rule|recording|track_id|frame_time_ns")`, walk the list, skip a sequence already used, keep the first 60.
- *Stable:* same data, same order on every machine. New data slots in between; judged cases keep their answer.
- *Fair:* a sequence with many cases comes early but counts once, so a class change over 20 frames is one case, not 20.
- *Limit, shown:* if one sequence holds over 20 % of the cases, say "one sequence has 35 % of all cases; it counts once here".
- *Manual and automatic* labels are never mixed.
- *Distance:* not forced into the draw, as that would bend the overall rate. Shown as counts (0-50, 50-100, above 100 m). A band gets a range from 10 judged cases on. A draw inside one band comes later and must be weighted by the band's share of fired cases before it joins an overall rate.

**Rate = share of cases where the label is wrong** (the rule was right).
- Only from the random order. Cases judged under *Largest first* count if they are also in the draw **and** every case before them is judged.
- So the rate uses the first *m* cases of the draw without a gap. A skipped case stops it there: "3 skipped cases before this point: answer them, `u` is fine". Otherwise hard cases vanish silently.
- **Range:** lower end = Wilson 95 % with *unsure* as right labels, upper end = with *unsure* as wrong. Example: 18 wrong, 8 right, 4 unsure of 30 -> **42 to 86 %**; without unsure (18 of 30) 42 to 75 %.
- Under 10 cases: "4 judged, too few for a range". Never a bare percentage.
- *Largest first* shows "found 14 wrong labels", never a share.

### 4. What is stored
One line per answer, `label_judgement/1`, append-only JSON lines:
```json
{"schema":"label_judgement/1","id":"<uuid>","at":"2027-01-01T10:00:00Z","reviewer":"A","case_id":"<32 hex>",
 "source":"gt_quality","rule":"jump","label_kind":"manual","usage":"test","verdict":"label_wrong","note":"",
 "recording_key":"...","label_stream":"...","track_id":"17","frame_time_ns":0,"frame_index":12,
 "seen":{"class":"PassengerCar","x_m":31.2,"y_m":-3.1,"length_m":4.5,"yaw_deg":2.0,"value":1.8},
 "dataset_version":"...","rules_sha256":"...","order":"random"}
```
- `verdict`: `label_wrong | label_right | unsure | withdrawn`. The last line per case and reviewer counts. Changing one's mind adds a line; undo adds `withdrawn`, or the earlier answer again.
- **Identity:** `case_id = sha256("case/1|source|rule|label_stream|recording_key|track_id|frame_time_ns")[:32]`. Not `track_key`, `object_key` or `frame_index`. [A] split hash, track number and label time survive a new dataset version. If not, old answers become "no longer found"; they are never matched by guess.
- **Label changed since:** class differs, or x, y, length or `value` by more than 0.05, or yaw by more than 1 degree -> "label changed, judge again"; the old answer does not count. `value` contains the neighbour frames, so a corrected neighbour is noticed too.
- **Rule changed since:** a case that no longer fires leaves the draw and the rate. One that still fires with the same values keeps its answer, because the question was "is this label wrong", not "is the limit good". The digest is stored for information.
- **Several reviewers:** setting `label_review.reviewer`, a short code, default `A`, no name needed. Same answer counts once; different answers count as *unsure* and are listed as "disagree". Merging two files = joining the lines; the same `id` counts once.
- **Place:** `<folder of the settings file>/label_review/judgements.jsonl`, found through `userfile.user_file_path()` (BE/settings/userfile.py:39). Outside the repo, so updates and a fresh clone do not touch it. A test server with its own `GTWB_SETTINGS_FILE` automatically has its own judgements. The page shows the path and has *Download all* as backup.
- **Writing:** under a lock: end a cut-off last line first, append one full line, flush, fsync. A damaged line is skipped and its number shown; a newer schema is refused, not overwritten.
- **Labels and datasets are never written:** the package has one write path, this file. A test hashes the store before and after.

### 5. Test and training data
| `usage` (from the manifest split) | Judge | Label team list | May support a limit or a training choice |
|---|---|---|---|
| test, tiny_test, unknown | yes | yes | **no** |
| val | yes | yes | no, reported only (as in DQ-1) |
| train | yes | yes | yes |

**How it is enforced:** the server sets `usage`, never the browser. Rates are never added up over usages. The function for other tools, `rates_for_limits()`, reads train records only, has no switch for more, and raises `NoTrainJudgements` if there are none. The test page says beside the rate: "Test data: good for finding and correcting labels, not for choosing a limit." This marks and blocks our own path; it cannot stop a person from using a number they saw.

**Training sequences in the player: possible today.** Build scene facts with split TRAIN, then *Open in player*: it sets store, dataset folder and split (scene_facts_logic.js:55-60). GT quality then shows that store, one at a time. **Gap:** "first N" means the oldest recordings, so a rate from them says nothing about the whole. Step 7 adds "N spread over all", using the existing `choose.limit` (SS/core/choose.py:51: hash order, mixed by road type and time of day).

### 6. Export for the label team
`label_errors.csv`, UTF-8 with BOM, comma separated, one line per wrong label of the chosen usage: `recording_key, label_stream, label_kind, usage, dataset_version, track_id, class, frame_index, frame_time_ns, x_m, y_m, distance_m, rule, what (plain words), value, unit, note, reviewer, judged_at, state (still there | changed | no longer found)`.
- Header lines are not put in the file; the download button's text explains axes (x forward, y left, m).
- A text cell that starts with `= + - @` gets a leading `'`, so a spreadsheet cannot run it as a formula.
- It contains recording keys: the button says "stays on this machine until you send it". No assumption about their tool; the format question (FP-05) stays open.

### 7. Back into the product
- **GT quality**, rule line: `judged 30: label wrong in 42 to 86 %`, `judged 12 of 30`, or `not judged`. Plug-in off: the page looks as today.
- **`split_quality`, later:** optional file `rule_evidence/1` from `rates_for_limits()` with `{rule, label_kind, judged, wrong, unsure, low, high, dataset_version}`. `decide` first only warns "rule jump: nobody judged it on training data"; refusing in mode `select` is a later owner decision. The library keeps reading a file and imports nothing.

### 8. Options
| | A. Simplest: answer buttons beside each case on GT quality | **B. Own plug-in, bar in the player** | C. General review platform for AEB, FP/FN and labels |
|---|---|---|---|
| Value | records answers, but back and forth per case; no view of the track | 30 cases by keyboard, next opens by itself | same as B at first |
| Work and risk | small; most of it thrown away later | medium; two small hooks in the player | large; migrates working AEB data |
| Room to grow | poor | second source = one function | high, but need unproven |

**Decision: B.** Rejected: A, because the time goes into opening and understanding a case, which it does not improve. C, because AEB events and labels share only the three answers.

**Left out of version 1:** the 4 frame rules, source no. 2, draws per distance band, loading the next case ahead, sharing between machines, showing models during judging (they would influence the answer), `split_quality` reading the evidence.

### 9. Interfaces
**Module (additive, schema stays "1"):** `gt_quality` answer gets `usage`, `label_stream`, `rules_sha256`; each label rule gets `draw: Case[]` (at most 60) and `largest_sequence_share`. `cases` and `draw` rows get `object_key, track_id, frame_time_ns, length_m, yaw_deg`. Keys are aligned with `np.lexsort((frame, track, recording))`, the stable order `label_rules.order` uses.

**Backend `BE/label_review/`**
```python
# core.py: stdlib only, no backend import
@dataclass(frozen=True)
class Case:
    source: str; rule: str; label_kind: str | None; usage: str; recording_key: str; label_stream: str
    track_id: str; frame_time_ns: int; frame_index: int; object_key: str | None
    seen: Mapping[str, float | str | None]; note: str
    @property
    def case_id(self) -> str: ...
@dataclass(frozen=True)
class CaseList:
    draw: tuple[Case, ...]; largest: tuple[Case, ...]; fired: int; sequences: int; largest_sequence_share: float
def summarise(draw: Sequence[Case], judged: Mapping[str, Answer]) -> Summary   # judged, wrong, right, unsure, skipped_before, low, high, by_distance
# store.py
class Judgements:                          # Judgements(path: Path)
    def append(self, j: Judgement) -> None     # raises StoreProblem (disk full, newer schema)
    def current(self) -> dict[str, Answer]
# sources.py: the plug-in point
Source = Callable[[App, str, str | None], CaseList]      # (app, rule, label_kind)
SOURCES: dict[str, Source] = {"gt_quality": from_gt_quality}
# export.py: label_errors_csv(...) -> bytes; rates_for_limits(...) -> dict
```
Source no. 2 later adds `"missing_labels": from_missing`. It has no `track_id`, so its identity needs place and time; `case_id` starts with the source and may then use other parts. Its question is "label missing?", so the words come from the source's rule entry.

**Routes `/api/x/label_review/`** (`strict_guard` on all; POST also `require_json` and `launch_gate`, as in ext/sensor_state.py)
| Route | In -> out |
|---|---|
| `POST queue` | `{source, rule, label_kind, order: "random" \| "largest", client}` -> `{cases, answers, summary, usage}` |
| `POST judge` | `{source, rule, label_kind, order, case_id, verdict, note, client}` -> `{answer, summary}`; the server looks the case up. 409 `list_changed` when it is gone: the page reloads the queue |
| `POST summary` | `{source, client}` -> summaries of all rules, for GT quality |
| `GET export?usage=test` / `GET all` | CSV / the raw file |

Example: `POST judge {"source":"gt_quality","rule":"jump","label_kind":"manual","order":"random","case_id":"ab..","verdict":"label_wrong","note":"","client":"c1"}`

**Player hooks (the only changes there):** `ss.openCase({recording_key, frame_index, object_key}): Promise<boolean>` = `openElsewhere` with a result, without dropping caches; `player.focusObject()` zooms bird's-eye (`bevFocusView`, player_fp_logic.js:29), 3D and camera. Start through `ctx.tabState('player').labelReview = {source, rule, label_kind, order}`.

**Frontend:** `label_review.js` (bar, keys), `label_review_logic.js` (pure: words, next case, state), `label_review_path.js` (pure geometry + drawing), `label_review_api.js`, `label_review_line.js` (the line on GT quality).

### 10. Steps (each ends green and can be committed)
| # | Step, files | Test with made-up data | Do not touch |
|---|---|---|---|
| 1 | **Fair draw** in SS/metrics/gt_quality.py, its schema | same order twice and with shuffled rows; one per sequence; adding a sequence keeps the order of the others; keys belong to the right row; old `cases` unchanged | `label_rules.py` |
| 2 | **Core and file**: core, store, export | 18 / 8 / 4 gives 42 to 86 %; a skipped case stops the count; undo, change of mind, two reviewers; cut-off last line; newer schema refused; changed label; formula cells; test records never in `rates_for_limits` | rest of the backend |
| 3 | **Plug-in**: routes, manifest, settings; `LAYER`, `GROUP`, `GROUP_REQUIRES` in test_layers.py (`label_review` requires `sensor_state`); a public accessor for `_metrics` in ext/sensor_state.py | guards refuse other origins; unknown case 409; plug-in off = 404; store hashes equal before and after; file lies beside the test's own settings file | `sessions.py`, `aeb/` |
| 4 | **Path view**, pure part and drawing | offset drawn = `value` of the rule; missing pose says so; hole; two tracks | |
| 5 | **Judging bar + player hooks** | keys inactive while typing, on repeat and before the case is drawn; failed save keeps the case; late answer of an old case ignored; leaving removes all listeners; screenshots light / dark and at 40 % scale | result layers |
| 6 | **GT quality**: the line, two buttons; plain case buttons now select the object too. **After the other agent has finished gt_quality.js** | plug-in off = page as before; wording for 0, 4, 12, 30, 11 of 11 | training block |
| 7 | **Training sample**: "spread over all" in scene_facts.py, 64_scene_facts.sh, form | same choice twice; "first N" still the default | other commands |
| 8 | Docs: features/label_review.md, README rows, CONCERNS D5, brainstorm table | link check | |

After step 6 the feature is usable on the test sequences. Step 7 is needed before any number may support a training decision.

**Acceptance:** from GT quality to the first judged case with one click and one key; 30 cases without the mouse; restart and continue at the same case; no rate from *Largest first* anywhere; no file under the store, dataset or repo changes.

### 11. Risks and what only the target machine proves
| Risk | Answer |
|---|---|
| Next case takes seconds (1.1 to 2.1 s first frame on the busy development PC, features/sensor_state.md; the target reads from a spinning disk) | measure first; if over 2 s, load the next case ahead through the existing `frameBuffer.prefetch` |
| Anchoring: the bar says what the rule claims, which pulls towards "wrong" | words say "suspicion"; `u` costs nothing; a second reviewer on 10 cases shows it |
| *Hole* and *empty*: a hidden object is correct without a label or points | the bar states this; facts card and strip show visibility |
| A wrong pose makes every label of a frame look wrong | frame faults are already taken out of *jump*; other labels in the path view show it |
| One more panel in a full player | visible only during a queue; the models layer is off then and comes back after |
| Two workbenches write at once | lock within one server only; each answer is one small append; a broken line is reported |

**Target only:** time per case, time of gt-quality with all sequences (limit 120 s, setting exists), whether track numbers and split hashes survive a new dataset version, whether 30 sequences per rule exist, legibility over the owner's remote view.

### 12. Open questions (none blocks steps 1 to 6)
1. Does the label team want one line per case, or per track? Assumed: per case.
2. Who judges besides the owner? If nobody, the reviewer setting stays hidden under "advanced".
3. Is "label wrong" enough, or does the label team need *what* is wrong (place, size, class, should not exist)? Assumed: rule + note is enough; a second key per case would slow judging.
