# C4 Error budget tables

Rules for every card and status: [README.md](README.md).

- Goal: one cause per miss and per false box, counted.
- Steps: run `why` and `weakspots` on the full run with default limits; export cause x class x sector x range band x label kind; add ten example
  scene links per cause (links by `split_hash` only, inside the company).
- Acceptance: every miss and every false box has exactly one cause; the totals equal the miss and false counts of C3 at the same rule.
- Must not: change a limit in `why_config.py`. Limits are domain values; a change is an owner decision.

- Since v5.349 the night itself writes `export/budget.csv` (command `budget`): what each perfect repair would gain. Read it first. This card adds the
  counts by sector and the example scenes.

## Result

## Prompt for Copilot (Terra)
```text
ROLE AND GOAL
You give every missed label and every false box of ONE night exactly one cause, and count the causes by class, sector, range band and label
kind. No GPU. P1 = tables, P2 = ten examples per cause. About half a day each. Needs a full night (T2) and card C3 done.

COMMON RULES (they win over everything below)
- The reference project, the data sets and the scene facts store are read-only. Never edit, format or commit in the reference.
- The 340 TEST sequences are only measured, never used for training, mining, thresholds or pseudo labels.
- All output goes to $OUT, a new folder outside every repo. Nothing from real data goes into git.
- What you paste into a chat or a card has no recording name, sequence key, place, vehicle number or machine path.
- Numbers with the interval by sequence where one exists. Report numbers, write no conclusion, tune nothing.
- "CHECK FIRST" = not verified on this machine. Do the named check before you rely on it.

READ FIRST
- GT_Research_Workspace: AGENTS.md, worklog/HANDOVER_TARGET.md, docs/improvement_plans/topics/sensor_state.md (SS-1 to SS-4),
  modules/sensor_state/src/sensor_state/metrics/why.py, why_causes.py, why_config.py (read, never change).

WHAT THE STORE HAS TODAY (use only these; invent no column)
- Labels: class, distance_m, bearing_deg, lidar_points, lidar_blocked_share, radar_points, radar_points_moved, radar_scans,
  camera_visibility (visible, partly_visible, hidden_by_traffic, outside_view), hidden_by_traffic_share, track_age_s, seen_by, speed_m_s,
  label_occlusion, label_truncation; per sequence label_kind.
- Boxes: score, class, distance_m, bearing_deg, track id, size, speed. NO lidar or radar points in the box (gap SS-3), NO camera visibility,
  NO nearest label.
- There is no column "sector" and no column "cause": sector is a condition on bearing_deg, the cause comes from the command why.

GAPS: WHAT MUST BE THERE FIRST
- SS-1 evaluation range: REQUIRED. Check: ss -m sensor_state match --help | grep evaluation-range. Missing = STOP: labels that the
  model is never asked for would get a cause such as "never found", and the far band would be wrong.
- SS-2 causes know only camera and radar. No problem for 1v5r. For a model with lidar (GT) the causes are wrong: STOP for such a run.
- SS-3 boxes have no sensor points: the causes real_unlabelled and nothing_there can never appear. Such boxes end as "unexplained". Report
  them under this name; do not read "unexplained" as "the model invented it".
- SS-4 (what the score would be if one error were repaired) is not built and not part of this card. Do not build it here.

FACTS
- why uses the same-class rule at 2 m and score 0.3, like the row "strict" of C3. It answers for ONE label kind per call.
- Miss causes, first match wins: label_doubtful, just_appeared, score_low, wrong_class, merged_with_neighbour, wrong_place_along,
  wrong_place_across, outside_camera, hidden_from_camera, lost_hidden, lost_in_view, lost_unknown_view, never_found_camera,
  never_found_radar, never_found_both, unknown_inputs.
- False box causes: duplicate, neighbour_other_class, outside_labelled_area, wrong_place, ghost, real_unlabelled, flicker, nothing_there,
  unexplained.
- why has no intervals. The script asks once per sequence (slices from one calculation) and computes them from these counts.

SHELL SETUP (bash, from the root of GT_Research_Workspace)
  export OUT="$HOME/gt_results/C4"; mkdir -p "$OUT"        # any folder outside the repos
  ss() { PYTHONPATH="$PWD/modules/sensor_state/src" .venv/bin/python -B "$@"; }
  export NIGHT_STORE=<results folder of the night>; RUN=<run name>

P1: TABLES
1. Which label kinds exist: the label_kind values in $OUT of card C3 (c3.csv). Do steps 3 and 4 for each (manual, auto).
2. Slices (class x sector x band, and one per sequence):  ss "$OUT/c4_slices.py" "$NIGHT_STORE" "$RUN" "$OUT/slices.json"
----- file $OUT/c4_slices.py -----
import json, sys
from sensor_state.metrics.engine import compute
store, run, out = sys.argv[1:4]
SECTORS = {"fc1": "abs(bearing_deg) <= 55.8", "radar_only": "abs(bearing_deg) > 55.8", "sector_unknown": "bearing_deg IS NULL"}
BANDS = [(0, 20), (20, 40), (40, 60), (60, 80), (80, None)]
res = compute(store, files=[], runs=[run], by="class", with_ap=False, timeout_s=1800)
classes = sorted({g["group"] for a in res["answers"] for g in a["by"]})
sl = []
for c in classes:
    for s, sc in SECTORS.items():
        for lo, hi in BANDS:
            band = f"distance_m >= {lo}" + (f" AND distance_m < {hi}" if hi else "")
            sl.append({"name": f"cell|{c}|{s}|{lo}-{hi or 'inf'}", "condition": f"class = '{c}' AND {sc} AND {band}"})
res = compute(store, runs=[run], by="recording_key", with_ap=False, timeout_s=1800)
recs = sorted({g["group"] for a in res["answers"] for g in a["by"]})
print(recs[:3])
sl += [{"name": f"rec|{r}", "condition": f"recording_key = '{r}'"} for r in recs]
json.dump(sl, open(out, "w", encoding="utf-8"))
print(len(classes), "classes", len(recs), "sequences", len(sl), "slices")
----- end of c4_slices.py -----
3. Causes. Many slices take time (about one second each on a small test store; CHECK FIRST on a rehearsal store), so run it detached:
     K=manual
     PYTHONPATH="$PWD/modules/sensor_state/src" nohup .venv/bin/python -B -m sensor_state why --store "$NIGHT_STORE" --run "$RUN" \
       --label-kind $K --slices-file "$OUT/slices.json" --json --result-file "$OUT/why_$K.json" > "$OUT/why_$K.log" 2>&1 &
4. Table:  ss "$OUT/c4_table.py" "$OUT/why_$K.json" "$OUT/c4_$K.csv"
----- file $OUT/c4_table.py -----
import csv, json, sys
import numpy as np
from sensor_state.questions import stats
doc = json.load(open(sys.argv[1], encoding="utf-8"))["result"]
label_kind = doc["settings"]["label_kind"]
whole, slices = doc["answers"][0], doc["slices"]
recs = [s for s in slices if s["name"].startswith("rec|")]
cells = [s for s in slices if s["name"].startswith("cell|")]
draws = stats.draw_matrix(len(recs)) if len(recs) >= 20 else None
rows = []
for kind in ("misses", "false"):
    total = whole[kind]["total"]
    for name, part in (("whole", [whole]), ("sequences", recs), ("cells", cells)):      # the three sums must agree
        n_total, n_cause = sum(p[kind]["total"] for p in part), sum(c["n"] for p in part for c in p[kind]["causes"])
        print(label_kind, kind, name, n_total, n_cause)
        assert n_total == n_cause == total, "STOP: totals differ"
    per_total = np.array([r[kind]["total"] for r in recs], dtype=float)
    for c in whole[kind]["causes"]:
        n = np.array([sum(x["n"] for x in r[kind]["causes"] if x["id"] == c["id"]) for r in recs], dtype=float)
        iv = stats.interval(stats.ratio(draws @ n, draws @ per_total)) if draws is not None else None
        rows.append([label_kind, kind, c["id"], "all", "all", "all", c["n"], total, c["n"] / total, *(iv or (None, None)), c["recordings"]])
    for s in cells:
        _, cls, sector, band = s["name"].split("|")
        for c in s[kind]["causes"]:
            t = s[kind]["total"]
            rows.append([label_kind, kind, c["id"], cls, sector, band, c["n"], t, c["n"] / t, None, None, c["recordings"]])
with open(sys.argv[2], "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow("label_kind kind cause class sector band n total share low high sequences".split())
    w.writerows(rows)
print(len(rows), "rows")
----- end of c4_table.py -----
5. Weak spots: ss -m sensor_state weakspots --store "$NIGHT_STORE" --run "$RUN" --label-kind $K --json --result-file "$OUT/weak_$K.json"

P2: TEN EXAMPLES PER CAUSE (stay inside the company)
6. For each cause with n > 0:
     ss -m sensor_state why --store "$NIGHT_STORE" --run "$RUN" --label-kind $K --list CAUSE --json --result-file "$OUT/list_${K}_CAUSE.json"
   result.list.rows has at most 200 rows: recording_key (the split_hash), frame_index, object_key or prediction_key, class, distance_m, score,
   detail. Take ten rows from ten different sequences where possible; fixed choice: sort by recording_key, first row of each sequence.
7. Write $OUT/examples_$K.csv: cause, split_hash, frame_index, key, class, distance_m, score, detail. This file is never pasted into a
   chat, card or repo. CHECK FIRST how the workbench opens a scene by split_hash; if you find no link form, these columns are the link.

SELF-CHECKS
- c4_table.py stops when the sums differ: whole == all sequences == all cells, for misses and for false boxes, and n of the causes == total.
- total of misses == fn, and total of false boxes == fp, of the C3 row strict / sector all / band all for the same label kind.
- Tested on a made-up store: 148 misses in 22 sequences, 111 + 33 + 3 + 1 = 148 by cause; share of the first 111/148 = 0.75.

ACCEPTANCE
- c4_manual.csv and c4_auto.csv: label_kind, kind, cause, class, sector, band, n, total, share, low, high, sequences.
- In the report, per label kind, for misses and for false boxes:
  | cause | n | share [low, high] | sequences |      and the ten largest cells: | cause | class | sector | band | n | total of the cell | sequences |
- Cells have no interval: give n and sequences, and mark cells with fewer than 20 sequences "few sequences".

DO NOT
- No --limits, no edit of why_config.py: the limits are an owner decision. No new cause, no new column, no merging of causes.

STOP AND ASK WHEN
- SS-1 is missing; the run is a lidar model; a sum check fails; more than 10 % of the misses are unknown_inputs (facts are missing).
```
