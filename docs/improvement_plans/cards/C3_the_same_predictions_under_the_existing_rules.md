# C3 The same predictions under the existing rules

Rules for every card and status: [README.md](README.md).

- Goal: F1, precision, recall and the project-style AP for distance 0.5 / 1 / 2 / 4 m, each class-aware and class-agnostic, split by FC1 sector /
  radar-only sector (+-55.8 deg, `S1/:400-403`), range band, manual / auto labels.
- Files: none to change in the repo. *(Corrected again 2026-12-28: `--any-class` exists only at 2 m in the packaged rules. For 0.5, 1 and 4 m a rules file outside the repo and one new `match` are needed, no code change.)*
- Steps: the module command `metrics` with `--distance 0.5|1|2|4`, with and without `--any-class`, and `--by` / `--where` for the splits (intervals per split: see the prompt); export one long table (rule, split, metric, value, low, high).
- Acceptance: the 2 m class-aware row equals the number the Metrics view shows today.
- Must not: add ignore-region handling (that is a new matcher version, designed here).

## Result

## Prompt for Copilot (Terra)
```text
ROLE AND GOAL
You judge the boxes of ONE night with four match distances (0.5, 1, 2, 4 m), with and without the class, split by camera sector,
range band and label kind. Result: one long table with intervals. No GPU. About half a day. It needs a full night (task T2).

COMMON RULES (they win over everything below)
- The reference project, the data sets and the scene facts store are read-only. Never edit, format or commit in the reference.
- The 340 TEST sequences are only measured, never used for training, mining, thresholds or pseudo labels.
- All output goes to $OUT, a new folder outside every repo. Nothing from real data goes into git.
- What you paste into a chat or a card has no recording name, sequence key, place, vehicle number or machine path.
- Numbers with the interval by sequence where one exists. Report numbers, write no conclusion, tune nothing.
- "CHECK FIRST" = not verified on this machine. Do the named check before you rely on it.

READ FIRST
- GT_Research_Workspace: AGENTS.md, worklog/HANDOVER_TARGET.md, docs/improvement_plans/topics/sensor_state.md (SS-1),
  modules/sensor_state/src/sensor_state/matching/rules.py (DEFAULT_RULES_TOML),
  modules/sensor_state/src/sensor_state/metrics/engine.py (function compute).

FACTS (from the code; the scripts below ran on a small synthetic store)
- The packaged rules have same-class rules at 0.5, 1, 2 and 4 m, but an any-class rule ONLY at 2 m. "metrics --distance 4 --any-class"
  therefore ends with "this match set has no rule with 4 m and any class". The repair is a rules FILE for the command match,
  not a code change. Matching again is CPU only and adds a second match set; the old one stays. The newest one is then used.
- Score limit of all rules: 0.3. Boxes under 0.05 were never stored.
- Sector: bearing_deg, 0 = straight ahead, left positive. FC1 sector: abs(bearing_deg) <= 55.8; radar-only: the rest (value of
  fov_metric_ranges_deg in the 1v5r configs). There is no column "sector". Labels and boxes both have bearing_deg, distance_m, class.
- Manual and automatic labels are never mixed: compute gives one answer per label kind (answers[i].label_kind).
- Intervals: 95 %, by sequence, and only from 20 sequences on. The COMMAND metrics --by gives no interval per group; the function
  compute(..., by="distance", detail=True) does. AP has no interval at all, and no AP exists with any class.
- The AP here starts at score 0.05 and is NOT the project's mAP. Name it ap_workbench.
- "f1" is F1 at score 0.3, not the best F1 over all limits.

CHECK FIRST: THE EVALUATION RANGE (SS-1)
     ss -m sensor_state match --help | grep evaluation-range
- Option missing: labels beyond the model's range count as missed. Recall and AP are then too low, most of all in band 80-inf. Do the
  card, but write "without SS-1" in the title line of the table, and do not compare with the project's numbers.
- Option present: the night's log says "judged within ... m of the car". Give the SAME range to the match command in step 2.

SHELL SETUP (bash, from the root of GT_Research_Workspace)
  export OUT="$HOME/gt_results/C3"; mkdir -p "$OUT"        # any folder outside the repos
  ss() { PYTHONPATH="$PWD/modules/sensor_state/src" .venv/bin/python -B "$@"; }
  export NIGHT_STORE=<results folder of the night>; RUN=<run name>; RUN_ID=<run id>   # ss -m sensor_state list --store "$NIGHT_STORE"

TASK
1. Before matching again, keep today's number:
     ss -m sensor_state metrics --store "$NIGHT_STORE" --run "$RUN" --distance 2 --json --result-file "$OUT/before.json"
2. Rules file = the packaged rules plus three. Then match again:
     ss -c 'from sensor_state.matching.rules import DEFAULT_RULES_TOML as t; print(t)' > "$OUT/rules.toml"
     for x in "05m 0.5" "1m 1.0" "4m 4.0"; do set -- $x
       printf '\n[rule.any_class%s]\ndistance_m = %s\nsame_class = false\nscore_min = 0.3\n' "$1" "$2" >> "$OUT/rules.toml"; done
     ss -m sensor_state match --store "$NIGHT_STORE" --run "$RUN_ID" --rules "$OUT/rules.toml" --workers auto --json --result-file "$OUT/match.json"
   exit_code must be 0 and result.results must have 9 rules. match takes the run id, not the name.
3. Write and run the table script:  ss "$OUT/c3_table.py" "$NIGHT_STORE" "$RUN" "$OUT/c3.csv"
----- file $OUT/c3_table.py -----
import csv, sys
from sensor_state.metrics.engine import compute
store, run, out = sys.argv[1:4]
SECTORS = {"all": [], "fc1": ["abs(bearing_deg) <= 55.8"], "radar_only": ["abs(bearing_deg) > 55.8"]}
rows = []
def add(key, group, block):
    iv = block["interval"]
    for m in ("recall", "precision", "f1"):
        v = block[m]["value"] if isinstance(block[m], dict) else block[m]
        lo, hi = (iv["interval"] or {}).get(m) or (None, None)
        rows.append([*key, group, m, v, lo, hi, iv["recordings"]])
for dist in (0.5, 1.0, 2.0, 4.0):
    for any_class in (False, True):
        for sector, where in SECTORS.items():
            res = compute(store, runs=[run], distance=dist, any_class=any_class, where=where,
                          by="distance", detail=True, timeout_s=1800)
            for a in res["answers"]:                      # one answer per label kind
                key = [a["rule"], dist, any_class, a["label_kind"], sector]
                add(key, "all", a)
                for g in a["by"]:                         # range bands 0-20, 20-40, 40-60, 60-80, 80-inf m
                    add(key, g["group"], g)
                if a["ap"]["available"]:                  # same class only; no interval exists for AP
                    ap = a["ap"]["map_by_distance"][f"{dist:g}"]
                    rows.append([*key, "all", "ap_workbench", ap, None, None, a["counts"]["recordings"]])
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow("rule distance_m any_class label_kind sector band metric value low high sequences".split())
    w.writerows(rows)
print(len(rows), "rows")
----- end of c3_table.py -----
4. Per class (same class only, command, no interval): for D in 0.5 1 2 4:
     ss -m sensor_state metrics --store "$NIGHT_STORE" --run "$RUN" --distance $D --by class --json --result-file "$OUT/class_$D.json"

SELF-CHECKS
- strict row (2 m, same class, sector all, band all): recall, precision and f1 equal before.json exactly, per label kind, and equal the
  Metrics view of the workbench. tp, fn, fp too.
- At one distance, recall with any class >= recall with the same class; recall does not fall from 0.5 to 1 to 2 to 4 m.
- fc1 + radar_only: the tp, fn and fp add up to "all" (only objects without a bearing may be missing: report how many).
- Example of a hand check: tp 89, fn 7, fp 7 gives recall 89/96 = 0.927, precision 0.927, F1 = 2*89/(2*89+7+7) = 0.927.

ACCEPTANCE
- $OUT/c3.csv with the columns: rule, distance_m, any_class, label_kind, sector, band, metric, value, low, high, sequences.
- In the report the part "band = all" as a table, one row per rule x label kind x sector:
  | rule | labels | sector | recall [low, high] | precision [low, high] | F1 [low, high] | ap_workbench | sequences |
- Title line: run name, config, checkpoint file name, sequences, score 0.3, with or without SS-1, date.

DO NOT
- Do not edit matching/ or the packaged rules. No ignore-region handling (that is a new matcher version). Do not run gc.
- Do not write into the scene facts store, only into the results folder and $OUT.

STOP AND ASK WHEN
- the 2 m same-class numbers differ before and after step 2; match does not end with 0; a sum check fails twice.
```
