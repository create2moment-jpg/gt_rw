# C2 Saturation and cap counts (decides F-61 / OPP-27)

Rules for every card and status: [README.md](README.md).

- Goal: know whether any frame comes near the memory or decode size.
- Files: a saved question under the module's question files; no code change.
- Steps: on the night's predictions, per frame count boxes with score >= 0.25 and >= 0.35; report the maximum, the 99th percentile and the number of
  frames with count >= 192, >= 100; report the largest number of boxes per frame in the file (shows the real cap).
- Acceptance: one table; the numbers are reproducible by re-running the question.
- Escalate: if the largest count equals a round cap (100, 224, 256) in many frames: the saver is cutting, tell Opus.

## Result

## Prompt for Copilot (Terra)
```text
ROLE AND GOAL
You count how many boxes the model gives per frame, to see whether a frame comes near a size limit of the model or of the saver.
One SQL file, one table. No GPU. About one hour. It needs the boxes of a night. A rehearsal is enough to test the query, not to answer.

COMMON RULES (they win over everything below)
- The reference project, the data sets and the scene facts store are read-only. Never edit, format or commit in the reference.
- The 340 TEST sequences are only measured, never used for training, mining, thresholds or pseudo labels.
- All output goes to $OUT, a new folder outside every repo. Nothing from real data goes into git.
- What you paste into a chat or a card has no recording name, sequence key, place, vehicle number or machine path.
- Numbers with the interval by sequence where one exists. Report numbers, write no conclusion, tune nothing.
- "CHECK FIRST" = not verified on this machine. Do the named check before you rely on it.

READ FIRST
- GT_Research_Workspace: AGENTS.md, worklog/HANDOVER_TARGET.md, commands/queries/worst_recordings.sql (form of a complete SELECT),
  docs/ground_truth/11_findings.md (row F-61), docs/runbooks/OVERNIGHT_A6000.md.
- Reference (read-only), SD = xtorch_usecases/src/xtorch_usecases/multimodal/tasks/sparse_detection/ : SD/fusion_head.py
  (DEFAULT_MAX_NUM_DETECTIONS), SD/task.py (class SparseDetectionPredictionsPublisherExtractor and where
  BBox3DPredictionAndGroundtruthSaver is built).

FACTS (from reading the code)
- Sizes in the 1v5r configs: 256 = boxes decoded by the head (head_config.max_detections), 224 = boxes the SAVER gets (default of
  its extractor, DEFAULT_MAX_NUM_DETECTIONS), 192 = objects kept in the memory for the next frame
  (fusion_head_params.memory_num_tokens), 100 = max_num_detections of the task config.
- So 224 is the most a stored frame can have. A frame with 224 stored boxes was probably cut.
- The night stores only boxes with score >= 0.05 (NIGHT_SCORE_MIN). "All stored" means these. NIGHT_MAX_BOXES=224 is only a note.
- Tables of the results folder: prediction_frame (one row per frame the model ran on, also frames without a box) and prediction
  (one row per box: prediction_key, recording_key, prediction_time_ns, score). Start from prediction_frame, or empty frames are lost.
- 0.35 and 0.25 are the high and low score limits of the tracker.

SHELL SETUP (bash, from the root of GT_Research_Workspace)
  export OUT="$HOME/gt_results/C2"; mkdir -p "$OUT"        # any folder outside the repos
  ss() { PYTHONPATH="$PWD/modules/sensor_state/src" .venv/bin/python -B "$@"; }
  export NIGHT_STORE=<results folder of the night>; RUN=<run name>        # names: ss -m sensor_state list --store "$NIGHT_STORE"

TASK
1. Write the two files below. Run the self-check:  ss "$OUT/selfcheck.py" "$OUT/cap.sql"     It must end without an error.
----- file $OUT/cap.sql -----
-- title: Boxes per frame
-- purpose: How many boxes one frame holds, against the caps 100, 192, 224 and 256. Complete SELECT.
WITH f AS (
  SELECT pf.recording_key, pf.prediction_time_ns,
         count(p.prediction_key)                                AS n_all,
         count(p.prediction_key) FILTER (WHERE p.score >= 0.25) AS n25,
         count(p.prediction_key) FILTER (WHERE p.score >= 0.35) AS n35
  FROM prediction_frame pf
  LEFT JOIN prediction p USING (recording_key, prediction_time_ns)
  GROUP BY pf.recording_key, pf.prediction_time_ns
), l AS (
  SELECT recording_key, 'all stored' AS counted, n_all AS n FROM f
  UNION ALL SELECT recording_key, 'score >= 0.25', n25 FROM f
  UNION ALL SELECT recording_key, 'score >= 0.35', n35 FROM f
)
SELECT counted, count(*) AS frames, count(DISTINCT recording_key) AS sequences, max(n) AS largest,
       quantile_disc(n, 0.99) AS p99,
       count(*) FILTER (WHERE n >= 100) AS frames_ge_100,
       count(*) FILTER (WHERE n >= 192) AS frames_ge_192,
       count(DISTINCT recording_key) FILTER (WHERE n >= 100) AS sequences_ge_100,
       count(DISTINCT recording_key) FILTER (WHERE n >= 192) AS sequences_ge_192,
       count(*) FILTER (WHERE n IN (100, 192, 224, 256)) AS frames_exactly_at_a_cap
FROM l GROUP BY counted ORDER BY counted
----- end of cap.sql -----
----- file $OUT/selfcheck.py -----
import duckdb, sys
con = duckdb.connect()
con.execute("CREATE TABLE prediction_frame(recording_key VARCHAR, prediction_time_ns BIGINT)")
con.execute("CREATE TABLE prediction(prediction_key VARCHAR, recording_key VARCHAR, prediction_time_ns BIGINT, score DOUBLE)")
con.executemany("INSERT INTO prediction_frame VALUES (?, ?)", [("a", 1), ("a", 2), ("b", 1)])
rows = [(f"a1_{i}", "a", 1, 0.9 if i < 192 else 0.3) for i in range(200)] + [(f"a2_{i}", "a", 2, 0.1) for i in range(100)]
con.executemany("INSERT INTO prediction VALUES (?, ?, ?, ?)", rows)
got = con.execute(open(sys.argv[1], encoding="utf-8").read()).fetchall()
want = [("all stored", 3, 2, 200, 200, 2, 1, 1, 1, 1), ("score >= 0.25", 3, 2, 200, 200, 1, 1, 1, 1, 0),
        ("score >= 0.35", 3, 2, 192, 192, 1, 1, 1, 1, 1)]
print(got); assert got == want
----- end of selfcheck.py -----
2. Run it on the night:
     ss -m sensor_state metrics --store "$NIGHT_STORE" --run "$RUN" --file "$OUT/cap.sql" --json --result-file "$OUT/caps.json"
   The table is result.table (columns, rows).
3. Only if largest is 224 or more, or frames_exactly_at_a_cap is above 0: count the frames per size. Second SQL file, same first part f:
     SELECT n_all, count(*) AS frames FROM f WHERE n_all >= 95 GROUP BY n_all ORDER BY n_all
   A jump at exactly one number (many frames at 224, none above) shows a cut. A smooth fall does not.
4. Print the real sizes of this run from the night's composed config (shell, no Python):
     find "$NIGHT_STORE/night/chunks" -name composed_config.yaml | head -1 | xargs grep -nE "max_detections|max_num_detections|memory_num_tokens"
   CHECK FIRST: without NIGHT_BASE the work folder is "$NIGHT_STORE.night" instead of "$NIGHT_STORE/night".

SELF-CHECKS
- Made-up input of selfcheck.py: sequence a, frame 1: 200 boxes (192 with 0.9, 8 with 0.3); frame 2: 100 boxes with 0.1; sequence b:
  one frame without a box. By hand: all stored largest 200, 2 frames >= 100, 1 frame >= 192; score >= 0.35 largest 192; 3 frames each.
- frames in the table == rows of prediction_frame == the frames the night reports. Counts fall from "all stored" to 0.25 to 0.35.

ACCEPTANCE
- One table, copied from result.table:
  | counted | frames | sequences | largest | p99 | frames >= 100 | frames >= 192 | sequences >= 100 | sequences >= 192 | exactly at a cap |
  with three rows (all stored, score >= 0.25, score >= 0.35), and one line: run name, config, checkpoint file name, score limit, date.
- A maximum has no interval; the number of sequences beside it says how widely it occurs. Running the command again gives the same table.

DO NOT
- Do not change a cap, the saver or a config. Do not answer from a rehearsal. Do not add the SQL to the repo: the owner decides that.

STOP AND ASK WHEN
- many frames have exactly 100, 192, 224 or 256 boxes: something cuts. Report the table and ask for a stronger model.
- largest is above 224 (then the fact above is wrong); frames differs from the night's number; the self-check fails.
```
