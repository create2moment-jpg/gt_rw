# C5 Radar-off evaluation (card R4 of W47-R, first half)

Rules for every card and status: [README.md](README.md).

- Goal: how much of the result the radar carries, per sector.
- Steps: second night into a **new results folder** with one extra override:
  `task_configs.sparse_detection.head_config.fusion_head_params.modality_dropout_params.drop_radar_in_inference=true`. Rehearse first. Then C3 for
  this run.
- Acceptance: both folders use the same scene facts version; the report names the override.
- Escalate: if the model fails to build with the override (the dropped-radar path changes the query count), stop; do not patch the reference.

## Result

## Prompt for Copilot (Terra)
```text
ROLE AND GOAL
You run the same 1v5r checkpoint once more with the radar switched off inside the model, and compare it with the normal night on the same
sequences. P1 = rehearsal and second night (GPU, one night, about one hour of your work). P2 = comparison (no GPU, half a day).
Needs the normal night (T2) and card C3.

COMMON RULES (they win over everything below)
- The reference project, the data sets and the scene facts store are read-only. Never edit, format or commit in the reference.
- The 340 TEST sequences are only measured, never used for training, mining, thresholds or pseudo labels.
- All output goes to $OUT, a new folder outside every repo. Nothing from real data goes into git.
- What you paste into a chat or a card has no recording name, sequence key, place, vehicle number or machine path.
- Numbers with the interval by sequence where one exists. Report numbers, write no conclusion, tune nothing.
- "CHECK FIRST" = not verified on this machine. Do the named check before you rely on it.

READ FIRST
- GT_Research_Workspace: AGENTS.md, worklog/HANDOVER_TARGET.md, docs/runbooks/OVERNIGHT_A6000.md, commands/63_overnight.sh (settings at the top),
  docs/improvement_plans/configs/1v5r_release/R-3_radar_dropout_path.md, card C3.
- Reference (read-only), SD = xtorch_usecases/src/xtorch_usecases/multimodal/tasks/sparse_detection/ : SD/sparse_detection_parameters.py
  (class ModalityDropoutParams), SD/head.py (_get_modality_dropout_flags_for_inference, _process_radar_inputs).

FACTS (from reading the code)
- The switch: task_configs.sparse_detection.head_config.fusion_head_params.modality_dropout_params.drop_radar_in_inference, default false.
- With it on, the radar features become 0 before the fusion, the radar head is skipped and there are no radar queries. The number of
  start queries of a frame falls (num_radar_queries fewer). The code handles this case; no run has shown it yet.
- The model was trained with radar dropout 0.1, and in these training steps the labels were limited to the camera view. So with
  the radar off, few boxes in the radar-only sector are expected by design. Report the number, do not call it a defect.
- There is a second class with the same name ModalityDropoutParams in multimodal/common/modality_dropout.py. It is not this one.
- NIGHT_OVERRIDES="key=value;key=value" is added last and wins. With NIGHT_BASE the name of the results folder is the run name.

P1: SECOND NIGHT
1. Take the settings of the normal night unchanged (same NIGHT_DATA, NIGHT_BASE, NIGHT_CHECKPOINT, NIGHT_CONFIG, NIGHT_DATASET_NAME,
   NIGHT_DATASET_VERSION, NIGHT_SPLIT, NIGHT_LABELS, NIGHT_BATCH, NIGHT_SCORE_MIN, NIGHT_ENVIRONMENT, and NIGHT_EVAL_RANGE if it exists).
   commands/env.local.sh is read by the script and can overwrite an export: CHECK FIRST that it does not set the two names below. Then:
     export NIGHT_STORE=<parent of the results folders>/radar_off            # a NEW folder
     export NIGHT_OVERRIDES="task_configs.sparse_detection.head_config.fusion_head_params.modality_dropout_params.drop_radar_in_inference=true"
   If the normal night already had overrides, keep them: "old;new".
2. sh commands/63_overnight.sh --rehearse      then check that the switch arrived:
     find "${NIGHT_STORE}_rehearsal/night/chunks" -name composed_config.yaml | head -1 | xargs grep -n drop_radar_in_inference
   It must show true for sparse_detection. Exit code 0, frames link to the facts, and there are boxes.
3. sh commands/63_overnight.sh                 (same command continues after a stop; --status shows the state)

P2: COMPARISON
SHELL SETUP (bash, from the root of GT_Research_Workspace)
  export OUT="$HOME/gt_results/C5"; mkdir -p "$OUT"        # any folder outside the repos
  ss() { PYTHONPATH="$PWD/modules/sensor_state/src" .venv/bin/python -B "$@"; }
  A_STORE=<results folder of the normal night>; B_STORE=$NIGHT_STORE; A=<run name of A>; B=radar_off
4. Run steps 2 and 3 of card C3 for B_STORE, with the same rules file as for A. Result: $OUT/c3_radar_off.csv.
5. Two results folders cannot be compared directly. Copy both runs into a third, small folder (the sources are only read):
     mkdir -p "$OUT"; ss -m sensor_state link --store "$OUT/pair" --base "$NIGHT_BASE" --json
     ss -m sensor_state take-run --from "$A_STORE" --run "$A" --store "$OUT/pair" --json
     ss -m sensor_state take-run --from "$B_STORE" --run "$B" --store "$OUT/pair" --json
   Both must end with exit_code 0 and name the same dataset version. Copy only; do not delete the sources.
6. Paired comparison, difference = B minus A = radar off minus radar on, once per sector:
     i=0; for W in "true" "abs(bearing_deg) <= 55.8" "abs(bearing_deg) > 55.8"; do i=$((i+1))
       ss -m sensor_state metrics --store "$OUT/pair" --run "$A" --run "$B" --distance 2 --where "$W" --json --result-file "$OUT/pair_$i.json"; done
   Read result.comparison.rows[0]: a, b, difference, interval (paired by sequence; empty under 20 sequences). CHECK FIRST with file 1 that
   a equals the C3 row strict of A, and look at result.comparison.label_kind: when both kinds exist, make one call per kind
   with the extra condition label_kind = 'manual' or label_kind = 'auto'.

SELF-CHECKS
- A compared with A (same command with --run "$A" twice) gives difference 0 everywhere.
- Both runs have the same sequences, frames and labels (tp + fn equal in a and b).
- Boxes per frame of B (card C2) is not 0. If A and B are identical in every number, the switch did not work.

ACCEPTANCE
- | sector | metric | radar on | radar off | difference [low, high] | sequences |   for recall, precision, F1; sectors all, FC1, radar-only.
- One line: both folders use scene facts version <id>, the override in full, config, checkpoint file name, with or without SS-1, date.

DO NOT
- Do not patch the reference, do not train, do not change the radar data on disk, do not reuse the results folder of the normal night.

STOP AND ASK WHEN
- the model does not build or run with the switch (send the last 40 log lines without names); the switch is not true in the composed config;
  the two dataset versions differ; the labels of A and B differ.
```
