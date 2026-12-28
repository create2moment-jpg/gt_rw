# C9 Centre error by track age and by speed

- Goal: are boxes in the first frames of a track placed worse than later ones (decides R-4), how late is an object picked up (R-10), does the centre error grow with object speed (hint for G-8, not a proof).
- Files: a saved question (SQL) under the module's question files or `experiments/c9_error_by_track_age/`; no code change in the module.
- Steps: see the prompt.
- Acceptance: the pair count of the table equals the pair count of card C3 at the same rule.
- Must not: change the matcher or a limit.

## Result

## Prompt for Copilot (Terra)
```text
ROLE AND GOAL
You compute, from the stored predictions of the night, how far paired boxes are from their labels depending on how long
the model has been tracking the object. It decides whether "the first guess of a new object is badly placed" is true.

READ FIRST
- GT_Research_Workspace: AGENTS.md, worklog/HANDOVER_TARGET.md, modules/sensor_state/src/sensor_state/cli.py (commands
  export, metrics), the README that `sensor-state export` writes (column names and meanings),
  modules/sensor_state/src/sensor_state/runs/tables.py (pred_track_id: "number given by the model, not unique over the recording").

FACTS (verify)
- `sensor-state export --store RESULTS --run NAME --distance 4` writes Parquet tables with the match columns at 4 m.
  CHECK FIRST the exact table and column names for: recording key, frame key and frame time, prediction score, class,
  pred_track_id, paired label key, pair distance in m, label range, label speed (from object_motion), sector.
- The match rule to use: 4 m, any class (so boxes that are far off are still pairs). Score limit: the release rule of the match set.

RULES NEEDED FIRST (corrects the text below where it differs)
The packaged match rules know "any class" only at 2 m. Before any step with "4 m, any class" or "--any-class" at another
distance: do step 2 of card C3 (rules file with any-class rules at 0.5, 1 and 4 m, then `match --rules`) for EVERY run used
here, with the same rules file. `export` without a switch writes the SAME-class pairs.
CHECK FIRST: `python -m sensor_state export --help | grep any-class`. Present: use `export --distance 4 --any-class` wherever the
text says "4 m, any class". Missing: STOP, update the workbench first (it comes together with the evaluation range, SS-1). Use the shell set-up, common rules and the range check (SS-1) of card C3 as well.

TASK
1. Export the baseline night at 4 m.
2. Track age of a prediction: order the frames of a recording by time and number them 0, 1, 2, ...; for a prediction with
   pred_track_id T in frame f, age = the number of directly preceding frames f-1, f-2, ... that also contain T
   (stop at the first frame without T). Cap at 5 ("5+"). Predictions without a track id: age "none", reported apart.
   Write it as one DuckDB SQL file (window functions), saved beside the result.
3. Table A: rows = age 0, 1, 2, 3, 4, 5+, none; split by range band and by sector; values = number of pairs, median and
   90th percentile of the pair distance, share of pairs with distance > 1.0 m; interval by sequence (use the bootstrap
   by recording that the module already has; CHECK FIRST how `ask` or `metrics` expose it; if it cannot be reused,
   report the plain numbers and say so).
4. Table B (pick-up delay): for every label track, the number of labelled frames before its first paired frame; share of
   label tracks with delay 0, 1, 2, 3+, by range band. Only labels the module marks as supported by the sensors.
5. Table C: median pair distance by label speed band (0-1, 1-5, 5-15, 15-30, >30 m/s) and range band.

ACCEPTANCE
- Sum of pairs in Table A == pair count of `metrics --distance 4 --any-class` for the same run and score limit.
- The SQL file runs again and gives the same numbers. Tables only; no conclusion.

DO NOT
- No change in matching/, no new matcher, no change of a limit, no recording names or places in the output.

STOP AND ASK WHEN
- pred_track_id is empty for the run; frame order by time is not available; the pair counts do not agree.
```
