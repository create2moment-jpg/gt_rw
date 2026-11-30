# commands/: ready-to-run validation commands

Small POSIX `sh` scripts that call `tools/validate/run_validation.sh` with the right options.
- **Machine-specific values** (checkpoints, model-environment python, split) live in `commands/env.local.sh`, which is
  git-ignored. Copy `commands/env.example.sh` and edit it once.
- **Extra arguments** are passed through (`"$@"`), e.g. `--quick`.
- **Run them with `sh`** (or directly), never with `python`.

| Script | Needs GPU? | What it does |
|---|---|---|
| `00_dry_run.sh` | no | Environment check, plus what every stage would run (~2 min); works on any machine |
| `01_dry_run_trifocal.sh` | no | The same for the 1v5r trifocal config with remote data (lidar checks SKIP) |
| `90_list_stages.sh` | no | Stages, checks and time estimates |
| `10_prepare_local_testdata.sh` | no | Copies the reference's 20-frame test data into `artifacts/data/` |
| `20_quick_trifocal_remote.sh` | yes | S0-S2 in minutes: the checkpoint loads, remote frames stream, capture works |
| `21_full_trifocal_remote.sh` | yes | Full validation: 1v5r trifocal, remote data, report zip |
| `30_quick_gt_local_testdata.sh` | yes | S0-S2 with the GT model on the local test data |
| `31_full_gt_remote.sh` | yes | Full validation: GT model, remote data, report zip |
| `40_stage_rerun.sh S3` | yes | Re-run single stages after a fix (trifocal, remote) |

Typical order on the A6000:
```sh
cp commands/env.example.sh commands/env.local.sh   # then edit it
sh commands/00_dry_run.sh
sh commands/20_quick_trifocal_remote.sh
sh commands/21_full_trifocal_remote.sh
```

**Remote data** means `loomy_data_config.use_local_dataset=False`: Loomy reads the config's Azure base path, so it
needs Azure access on that machine.

**The report zip location** is printed at the end of each full run.
