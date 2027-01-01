# C6 Project evaluation with and without the ignore filter

Rules for every card and status: [README.md](README.md).

- Goal: the size of the ignore-region artefact in the project's own mAP.
- Steps: two runs of the project's evaluation of the same checkpoint on the same 340 sequences, the second with
  `task_configs.sparse_detection.metric_configs.detection_kpis.filter_predictions_in_ignore_regions=true`; copy the per-class AP and the mAP of both.
- Acceptance: the first run reproduces the known number of this checkpoint (or T2's number).
- Must not: change the default in any config. Escalate if the override path does not exist in the composed config (print it first).

## Result

Not run. A cheaper first look: Run Control, **Compare our AP with the project's mAP** (24 recordings) shows whether our AP equals the project's with the ignore setting of the config.

## Prompt for Copilot (Terra)
```text
ROLE AND GOAL
You run the project's OWN evaluation of one checkpoint twice on the same 340 sequences: as it is, and with boxes in ignore regions left out.
The difference of the project's mAP is the size of the ignore-region effect. P1 = check and rehearsal (half a day). P2 = two long
GPU runs (one per night) and the table. The scene facts must exist; the normal night (T2) is not needed.

COMMON RULES (they win over everything below)
- The reference project, the data sets and the scene facts store are read-only. Never edit, format or commit in the reference.
- The 340 TEST sequences are only measured, never used for training, mining, thresholds or pseudo labels.
- All output goes to $OUT, a new folder outside every repo. Nothing from real data goes into git.
- What you paste into a chat or a card has no recording name, sequence key, place, vehicle number or machine path.
- Numbers with the interval by sequence where one exists. Report numbers, write no conclusion, tune nothing.
- "CHECK FIRST" = not verified on this machine. Do the named check before you rely on it.

READ FIRST
- GT_Research_Workspace: AGENTS.md, worklog/HANDOVER_TARGET.md, docs/runbooks/OVERNIGHT_A6000.md (section "What the evaluator is asked"),
  commands/63_overnight.sh (settings at the top), docs/improvement_plans/configs/1v5r_release/R-1_score_gap.md.
- Reference (read-only), SD = xtorch_usecases/src/xtorch_usecases/multimodal/tasks/sparse_detection/ : SD/task.py
  (_build_detection_metric_registry), SD/metrics/detection_metric.py (class DetectionMetric).

FACTS (from reading the code)
- The switch: task_configs.sparse_detection.metric_configs.detection_kpis.filter_predictions_in_ignore_regions, default false in the 1v5r
  configs. The tracking metric has its own switch, already true. Leave it alone.
- The project computes its mAP once per evaluator run. A normal night has many runs of 25 sequences, so it has many partial mAPs and NO
  overall one. An average of them is not the mAP. This card therefore needs ONE evaluator run over all 340 sequences.
- NIGHT_CHUNK sets the sequences per evaluator run, rounded to a multiple of NIGHT_BATCH. With 400 and batch 8 all 340 are in one run.
- NIGHT_CHUNK_TIMEOUT_S (default 7200) is a setting per run and must fit the longer run. This is not a test limit.
- mAP: mean over classes and the distances 0.5, 1, 2, 4 m, scores from 0.00005 on, up to 256 boxes per frame, each class up to its range. It is computed
  separately per label subset (alliance = automatic labels, alliance_manual_labels) and again for the sectors fc1 and radar-only.
- The log has, per subset and sector: "Perform evaluation for ... for <subset>", "Detection metrics calculated:", "mAP: ...", a table
  "Per-class results:". Files: per_sequence_detection_metrics.parquet in folders named parquets, one per sector.
- mAP of all sequences cannot be rebuilt from per-sequence values. So the mAP difference has no interval. The mean per-sequence AP
  difference has one, but it is another number: never mix the two in a sentence.

CHECK FIRST
- The metric is registered for the validation stage and the backend torch. Whether evaluate.py prints it with these settings shows
  only the rehearsal: grep "Detection metrics calculated" in the chunk log. Not there = STOP.
- Memory: one run keeps the boxes of all sequences until the end. Watch RAM in the first run (free -g once an hour).

P1: CHECK AND REHEARSAL
1. Settings of the release night (see the runbook), with NIGHT_BASE = the scene facts, and:
     export NIGHT_STORE=<parent of the results folders>/project_eval_filter_off      # a NEW folder
     export NIGHT_CHUNK=400 NIGHT_BATCH=8 NIGHT_OVERRIDES=""
     export NIGHT_PROJECT_METRICS=1      # without it a run ends before the project's own mAP
   CHECK FIRST that commands/env.local.sh does not overwrite these names.
2. sh commands/63_overnight.sh --rehearse ; then
     W="${NIGHT_STORE}_rehearsal/night/chunks"
     find "$W" -name composed_config.yaml | head -1 | xargs grep -n -A3 "filter_predictions_in_ignore_regions"
     grep -rn "Detection metrics calculated\|mAP:" --include=log.txt "$W"
     find "$W" -name per_sequence_detection_metrics.parquet
   The switch must be in the composed config below detection_kpis (false now). Missing = STOP, do not guess another path.
3. Rehearse again into <...>/project_eval_filter_on with
     export NIGHT_OVERRIDES="task_configs.sparse_detection.metric_configs.detection_kpis.filter_predictions_in_ignore_regions=true"
   and check that detection_kpis now shows true and nothing else in the composed config differs (diff the two files; paths may differ).
4. Time limit: a chunk record in night/state.json has "seconds". Estimate = seconds per sequence of a normal chunk x 340. Without a normal
   night use the rehearsal; it is too high, because the start counts fully. Set NIGHT_CHUNK_TIMEOUT_S to twice the estimate.

P2: TWO RUNS AND THE TABLE
5. sh commands/63_overnight.sh for filter_off, and the next night for filter_on. Same checkpoint, batch, data, everything else.
6. Check that state.json has ONE chunk with 340 sequences for each. More than one chunk, or missing sequences = the mAP is not usable.
7. From each chunk log copy, per subset and sector: number of label boxes, mAP, and the per-class AP table. The log lines have no title for the
   sector: use the order of the parquets folders in "Stored per-sequence metrics in ..." right after each block. Unclear = say so.
8. Paired per-sequence difference, for each subset and sector (same relative parquet path in both runs):
     .venv/bin/python -B "$OUT/c6_pairs.py" FILE_OFF FILE_ON         (export OUT="$HOME/gt_results/C6"; mkdir -p "$OUT")
----- file $OUT/c6_pairs.py -----
import math, sys
import numpy as np
import pyarrow as pa, pyarrow.parquet as pq
def load(table):
    d = table.select(["subset_name", "class_name", "sequence_hash", "AP"]).to_pydict()
    rows = zip(d["subset_name"], d["class_name"], d["sequence_hash"], d["AP"])
    return {(s, c, q): ap for s, c, q, ap in rows if ap is not None and not math.isnan(ap)}
def pairs(off, on):
    groups = {}
    for key in off.keys() & on.keys():                   # sequences that have an AP in both runs
        groups.setdefault(key[:2], []).append(on[key] - off[key])
    out = []
    for (subset, cls), values in sorted(groups.items()):
        d, lo, hi = np.sort(np.array(values)), None, None
        if d.size >= 20:                                 # below 20 sequences no interval is given
            pick = np.random.default_rng(20260101).integers(0, d.size, (2000, d.size))
            lo, hi = np.quantile(d[pick].mean(axis=1), [0.025, 0.975])
        out.append((subset, cls, d.size, float(d.mean()), lo, hi))
    return out
def made_up(ap, n):
    return pa.table({"subset_name": ["s"] * n, "class_name": ["Car"] * n, "sequence_hash": [str(i) for i in range(n)], "AP": [ap] * n})
got = pairs(load(made_up(0.5, 20)), load(made_up(0.6, 20)))[0]
assert got[:3] == ("s", "Car", 20) and all(abs(x - 0.1) < 1e-9 for x in got[3:])
assert pairs(load(made_up(0.5, 19)), load(made_up(0.6, 19)))[0][4] is None
if len(sys.argv) == 3:
    print("subset | class | sequences | mean AP difference (filter on minus off) | low | high")
    for row in pairs(load(pq.read_table(sys.argv[1])), load(pq.read_table(sys.argv[2]))):
        print(*row, sep=" | ")
----- end of c6_pairs.py -----
   CHECK FIRST that the file has the columns subset_name, class_name, sequence_hash and AP.

SELF-CHECKS
- c6_pairs.py checks itself: 20 made-up sequences with AP 0.5 and 0.6 give a mean difference of 0.1 and the interval [0.1, 0.1];
  19 sequences give no interval. A file compared with itself gives 0.
- Label boxes per subset are the same in both runs (only predictions are filtered). Predictions with the filter <= without.
- filter_off gives the known number of this checkpoint (ask the owner for it) to 3 decimals. If not, compare config, data version, checkpoint.

ACCEPTANCE
- | subset | sector | class | AP filter off | AP filter on | difference |     with a first row "all classes (mAP)" per subset and sector.
- | subset | sector | class | sequences | mean per-sequence AP difference [low, high] |
- One line: config, checkpoint file name, data set version, 340 sequences in one run, both override texts, date.

DO NOT
- Do not change a default in any config, do not change the ground-truth filter or the tracking switch, do not average partial mAPs.

STOP AND ASK WHEN
- the switch is not in the composed config; filter_off does not give the known number; the run fails for memory (do not split it:
  ask); the label boxes of the two runs differ.
```
