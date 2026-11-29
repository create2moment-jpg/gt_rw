# gt_workbench: debug capture for the GT model

`gtdebug_capture` runs the GT model as `multimodal/evaluate.py` does and adds read-only forward hooks. It writes
schema-v1 debug bundles that the GT Research Workbench (backend + frontend, kept outside this project) opens.

It is self-contained:
- it changes no existing file of this project;
- it uses no monkeypatching, only forward hooks that return `None` and are removed afterwards;
- it never writes inside this project. Every output, cache and temp folder goes below the output root set in
  `gtdebug.toml` (default `~/gtdebug_workspace`).

Delete this folder and the project is back to its original state.

## Setup (GPU machine, model environment)

```bash
REF=/path/to/this/project
export PYTHONPATH=$REF/xtorch_usecases/src:$REF/xtorch/src:$REF/xtorch_common/src:$REF/xtorch_extensions/src:$REF/xcontract/src:$REF/xusecases/src:$REF/loomy/src:$REF/loomy_usecases/src:$REF/evil/src:$REF/gt_workbench
export PYTHONDONTWRITEBYTECODE=1
export GTDEBUG_OUTPUT_ROOT=~/gtdebug_workspace     # optional; overrides gtdebug.toml
mkdir -p $GTDEBUG_OUTPUT_ROOT && cd $GTDEBUG_OUTPUT_ROOT   # run from outside the project
```

## Use

```bash
# bundle: standard level, first 20 frames of every tiny_test sequence
python -B -m gtdebug_capture.run_capture --checkpoint /ckpts/gt.ckpt \
    --data_root ~/gtdebug_workspace/data/dyo_ground_truth_loomy --split TINY_VAL --level standard --max_frames 20

# check that the hooks change nothing (V1), shapes (V2), projections (V3)
python -B -m gtdebug_capture.equivalence --checkpoint /ckpts/gt.ckpt --data_root ... --level detailed \
    --frames 8 --deterministic --dump
```

Bundles land in `~/gtdebug_workspace/artifacts/runs/<run_id>/`. Copy them to the workstation and open them in the
workbench. Main options: `--config_name` (default `sparse_detection_temporal_ground_truth_loomy`), `--level`
(minimal | standard | detailed | full), `--sequences`, `--max_frames`, `--out`, `--device`, `--attention`.

Copy the test data out of the project first (the Loomy loader may write index files next to the data):
`cp -r $REF/xtorch_usecases/tests/xtorch_usecases_tests/test_data/multimodal/dyo_ground_truth_loomy ~/gtdebug_workspace/data/`.

## Source

Maintained in the GT Research Workspace (`adapters/capture/`) and delivered here as the `capture_adapter`
integration patch. Make changes there and deliver a new patch; do not edit this copy.
