# C8 Score with decoder layers dropped

- Goal: what each decoder layer adds to the score and to the centre error (decides R-4 and G-7; shows whether a layer is spare).
- Steps: two more nights of the same checkpoint into **new results folders**, with the override `...decoder_params.drop_last_decoder_layers=1` and `=2`; then card C3 for each. Rehearse on a few recordings first.
- Acceptance: the run with 0 dropped layers reproduces the baseline night; the report names the override.
- Caution to print in the result: with dropped layers the memory of the next frame also comes from the shortened decoder, so this is not exactly "the output of layer 3 of the normal model".
- Must not: change a config default. Escalate if the model does not build or the checkpoint does not load with the override.

## Result

## Prompt for Copilot (Terra)
```text
ROLE AND GOAL
You measure how the detection score changes when the last one or two decoder layers of the trained model are not run.
It tells us whether later layers improve the box centre, which decides a planned model change.

READ FIRST
- GT_Research_Workspace: AGENTS.md, worklog/HANDOVER_TARGET.md (how the night is run: T1, T2),
  docs/improvement_plans/cards/C3_*.md and C5_*.md (same pattern: second night with one override, then the C3 table).

FACTS (verify)
- Reference, xtorch_usecases/src/xtorch_usecases/multimodal/tasks/sparse_detection/sparse_detection_parameters.py:
  TransformerDecoderParams.drop_last_decoder_layers: int = 0 (must be < num_layers; the release config has num_layers=4).
  transformer.py, TransformerDecoder.forward runs only the first num_layers - drop_last_decoder_layers layers. The
  prediction head is shared by all layers, so the model still gives boxes.
- Override path to CHECK FIRST by printing the composed config (same prefix as in card C5):
  task_configs.sparse_detection.head_config.fusion_head_params.decoder_params.drop_last_decoder_layers=1

RULES NEEDED FIRST (corrects the text below where it differs)
The packaged match rules know "any class" only at 2 m. Before any step with "4 m, any class" or "--any-class" at another
distance: do step 2 of card C3 (rules file with any-class rules at 0.5, 1 and 4 m, then `match --rules`) for EVERY run used
here, with the same rules file. Use the shell set-up, common rules and the range check (SS-1) of card C3 as well.

TASK
1. Print the composed config with the override; confirm the value arrives. If not, stop.
2. Rehearsal on the rehearsal subset of the handover with drop=1: the run finishes and boxes are saved.
3. Two nights of the SAME checkpoint and the SAME scene facts version into two NEW results folders: drop=1, drop=2.
4. For each folder run the commands of card C3 (metrics at 0.5 / 1 / 2 / 4 m, class-aware and --any-class, --by range band).
5. One table: rows = drop 0 (baseline night), 1, 2; columns = F1, precision, recall at 1 m and 2 m, and the median
   centre distance of paired boxes (pairs at 4 m, --any-class), each with the interval by sequence, overall and per range band.

ACCEPTANCE
- The drop=0 row equals the baseline night's numbers. Each result file names the override and the checkpoint hash.
- The caution about the memory (see the card) is printed under the table. No conclusion is written.

DO NOT
- No config default changed, no edit in the reference, no retraining, no tuning of a score limit, no recording names.

STOP AND ASK WHEN
- the override path does not exist; the model fails to build or load; the saved box count per frame differs between
  drop=0 and drop=1 (a cap changed); two numbers that should agree do not.
```
