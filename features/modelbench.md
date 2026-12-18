# Model benchmark (GT model vs outside models) 🟡 (command line)

## What it answers
How good are our offline GT labels compared with another model on exactly the same frames, labels and rules: AP and
errors, and precision / recall / F1 / errors at the score threshold used to emit labels, per class and range. And is
that comparison still valid after the reference code or the data changed, and is the list of outside models current?

## How to use
All commands: `python -I -B backend/gtdebug_backend/modelbench/__main__.py <command>` (the workspace venv, from the
workspace root). Runs are run ids under `artifacts/runs`, or bundle directories.

```sh
M="python -I -B backend/gtdebug_backend/modelbench/__main__.py"
# 1. once: freeze what "comparable" means, from a capture with ground truth (then commit the contract file)
$M contract freeze --gt-run <run> --name gt_test_v1
# 2. any time: did anything that defines the comparison change?
$M contract check --name gt_test_v1 --gt-run <run>
# 3. score our model (a capture of the new checkpoint on the same frames) ...
$M eval --contract gt_test_v1 --model ours-gt --run <run>
#    ... or an outside model from its predictions file
$M eval --contract gt_test_v1 --model <id> --predictions preds.jsonl --gt-run <run>
# 4. compare
$M report --contract gt_test_v1 --out artifacts/modelbench/gt_test_v1.md
# 5. outside world: which entries need a look upstream?
$M registry check [--max-age-days 90] [--strict]
```

Exit codes: 0 ok, 1 error, 2 usage, 3 drift or conflict, 4 stale registry with `--strict`.

## Keeping it current

| What happened | What to do |
|---|---|
| New checkpoint of our model | Capture the same split, `eval --run`. Nothing else |
| A variant of our model (another config, e.g. an `f4d_*` arm) | Add it to the registry as `ours`, capture the same split, `eval --run`. The config name is recorded, not compared |
| `check` reports a watched reference file | Read the change. Harmless: `contract acknowledge --name N --file F --reason "..."` and commit. Otherwise freeze a new contract |
| Labels, frames, classes or range changed | `contract freeze --name N2 --supersede N`, re-evaluate the models you still compare |
| Metric rule or threshold changed | Edit `config/modelbench/protocol_*.toml`, freeze a new contract |
| New outside model, release or licence | Add or update `config/modelbench/models.toml`, set `last_checked` |
| A reference file that defines comparability moved or appeared | Update `config/modelbench/watch.toml` (applies to contracts frozen afterwards) |

`report` compares only results with the current contract sha, evaluator version and evaluator source; others are
listed as excluded (run `eval` again). Results with drift or partial coverage are shown apart and never ranked.
Models are grouped into leagues by sensor set and causality. Published numbers are shown apart, labelled "other
dataset, not comparable".

## Foundation4D ablation arms
`f4d-a0` ... `f4d-b2` are in the registry (untrained / unmeasured). The reference README asks to evaluate the
baseline weights with the `f4d_poc_baseline_ft` config so that the test selection matches the other arms: freeze the
contract from such a capture, not from a capture of the plain GT config. Compare B1 / B2 with B0 only.

`eval --run` checks the capture's config name against the registry entry. That cannot separate **A0 from A1** (both
use `f4d_poc_baseline_ft`) or **B1 from B2** (both `f4d_full`): they differ only in weights. A0 is the baseline
checkpoint C0 itself, A1 is C0 after the 1-epoch finetune. Capture with `--checkpoint` so that the result records the
checkpoint sha, and read the report's `checkpoint` column: A0's must be the sha of C0.

## What it needs
- A workbench bundle with ground truth and `model.bev_range` (a model capture, or a synthetic run for trying it).
- The reference path (`config/reference_project.local.toml` or `$GTDEBUG_REFERENCE_PATH`); it is only read.
- No GPU, no extra packages.

## Limits
- Not yet run against a model capture or the reference's own metric output (phase P1: `--protocol
  protocol_m0.toml`, expect mAP within 0.005 of the evaluate run).
- A capture holds the head decoder's top-256, so `protocol_v1` uses `top_k = 256` for every model.
- A capture of an `f4d_*` config has never been made: whether the capture adapter's hooks work with those models is
  untested.
- `operating_score = 0.3` is a placeholder for the label-emission threshold; one threshold for all classes.
- No tracking metrics (identity switches, fragmentation, size stability): a later phase.
- No external model plugins yet; they live in a separate repository and only hand over predictions files.
- Scoring is single process (about 25 ms per frame at 60 labels and 300 detections on the development machine).

## Related
- Schemas and metric rules: `schemas/modelbench_v1.md`
- Design: `docs/architecture/MODELBENCH_DESIGN.md`; decision `docs/decisions/0004-model-benchmarking.md`
- Why the project's evaluators disagree: `docs/ground_truth/deep_dives/DD-07_evaluation_pipeline.md`
