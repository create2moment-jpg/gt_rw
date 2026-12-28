# C10 Bounded oracle for the quality score

- Goal: the most that a perfect "how well is this box placed" score could add (decides R-8).
- Files: `experiments/c10_quality_oracle/` (script + result); no change in the module or the reference.
- Steps: see the prompt.
- Acceptance: with the score unchanged the derived run reproduces the baseline numbers exactly.
- Must not: touch boxes that have no label within 4 m (an oracle that knows they are false is no bound for this lever).

## Result

## Prompt for Copilot (Terra)
```text
ROLE AND GOAL
You compute an upper bound: how much would F1 and AP rise if every box score were multiplied by a perfect measure of how
close the box centre is to its label. It decides whether training a "quality head" is worth one fine-tune.

READ FIRST
- GT_Research_Workspace: AGENTS.md, worklog/HANDOVER_TARGET.md, docs/improvement_plans/configs/1v5r_release/R-8_quality_head_in_score.md,
  modules/sensor_state/src/sensor_state/cli.py (add-run with the default reader project_parquet, match, metrics, export).

FACTS (verify)
- The night stores the predictions as Parquet in the project format; `add-run` imports such a folder as a run.
- The training target of the existing quality head is exp(-centre_error / (1.0 + 0.05 * range_m)).

RULES NEEDED FIRST (corrects the text below where it differs)
The packaged match rules know "any class" only at 2 m. Before any step with "4 m, any class" or "--any-class" at another
distance: do step 2 of card C3 (rules file with any-class rules at 0.5, 1 and 4 m, then `match --rules`) for EVERY run used
here, with the same rules file. `export` without a switch writes the SAME-class pairs.
CHECK FIRST: `python -m sensor_state export --help | grep any-class`. Present: use `export --distance 4 --any-class` wherever the
text says "4 m, any class". Missing: STOP, update the workbench first (it comes together with the evaluation range, SS-1). Use the shell set-up, common rules and the range check (SS-1) of card C3 as well.

TASK
1. Export the baseline night at 4 m, any class. For each prediction take: its paired label (if any), the pair distance e (m)
   and the label range r (m).
2. Make three copies of the stored prediction files, changing ONLY the score column:
     run "oracle_none": score unchanged (control)
     run "oracle_rel":  score * exp(-e / (1.0 + 0.05 * r)) for paired predictions; unpaired: unchanged
     run "oracle_abs":  score * exp(-e / 1.0)              for paired predictions; unpaired: unchanged
   CHECK FIRST which file and column hold the score and how a prediction row is identified so the export can be joined back.
3. add-run each copy into its own NEW results folder, then match with the same rules and dataset version as the baseline.
4. For each of the three runs and the baseline: `metrics` at 0.5 / 1 / 2 / 4 m, class-aware; F1 at the best score limit
   (scan the limits the command offers; CHECK FIRST whether it reports the best one), precision and recall at that limit,
   and AP. Split by range band.
5. One table: baseline, oracle_none, oracle_rel, oracle_abs; plus the differences to baseline with the interval by sequence.

ACCEPTANCE
- oracle_none equals the baseline in every cell. The three folders are listed with their run ids.
- Under the table print: "upper bound for a perfect centerness score; boxes without a label within 4 m unchanged;
  scores below the saver's floor are not in the data". No conclusion.

DO NOT
- No second matcher or metric code: use the module's commands. No change of boxes, classes or labels. No tuning.
  No recording names. Never use these runs for anything but this table.

STOP AND ASK WHEN
- the prediction rows cannot be joined back to the stored files; add-run refuses the copies; oracle_none differs
  from the baseline.
```
