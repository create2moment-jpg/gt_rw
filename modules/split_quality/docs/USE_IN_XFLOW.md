# Use a list of splits in xflow

You have a decision folder with `selection.txt` (exit code 0). Three uses: **1** a training now, **2** a new dataset later, **3** the library itself in xflow.

Every `path:line` was read in the xflow copy we have; lines move, so search for the name. Nothing here has run in xflow. **[xflow]** marks what only the real project can prove.

Short paths: `DS/` = `xtorch_common/src/xtorch_common/datasets/loomy/`, `GT/` = `xtorch_usecases/src/xtorch_usecases/multimodal/configs/model/sparse_detection_temporal_ground_truth/`, `ADA/` = `loomy_usecases/src/loomy_usecases/ada/`.

## 1. In a training now

The data module already takes a list of split hashes per usage: `recordings` (`DS/config/data_module.py:99-100`). It is applied before all iterators (`DS/multimodal_dataset.py:392-394`), so one list serves manual and automatic labels. No xflow file changes: call this on the finished run config, in your own config function.

```python
import logging
from pathlib import Path
from typing import Any

from split_quality import read_decision
from xcontract.data.definitions.usage import Usage


def use_split_list(config: Any, folder: Path) -> None:
    """Train only on the splits of a decision. `config` is the loomy_data_config of the run."""
    decision = read_decision(folder)          # refuses a changed or damaged folder
    ids = decision.selected("train")          # refuses a decision without a list; each id once
    if config.dataset_split not in (None, Usage.TRAINING):
        raise ValueError("dataset_split is set: the list would be applied to other data")
    read = (config.get_effective_dataset_name(), config.get_effective_dataset_version()[Usage.TRAINING])
    if read != (decision.source.dataset, decision.source.version):
        raise ValueError(f"the list is for {decision.source}, the training reads {read}")
    config.recordings = {**(config.recordings or {}), Usage.TRAINING: ids}
    logging.getLogger(__name__).info("split list %s: %d of %d splits", decision.digest, decision.n_used, decision.n_expected)
```

Until step 3 is done, Python finds the library with `PYTHONPATH=<this repository>/modules/split_quality/src`.

| Trap | Why | Rule |
|---|---|---|
| Unknown ids vanish without a message | inner join, `DS/multimodal_dataset.py:394` | same dataset name and version, checked above. Version `None` is refused: set the number |
| An id given twice trains twice | the same join | only use `selected("train")` |
| The list hits other data | it is chosen by usage (`DS/data_module.py:298`), the data by `dataset_split or usage` (`:315`) | refuse when `dataset_split` is something else |
| Lists of other usages get lost | `xtorch_usecases/src/xtorch_usecases/multimodal/tasks/hydra_mdp_planner/loomy_helpers/inputs_and_label_visualization/run.py:237` replaces the whole dictionary | set the one key |
| Validation changes | a usage without an entry is not filtered (`DS/data_module.py:298`) | never add validation or test |

An epoch has a fixed number of frames (`GT/model.py:375-378`): with a list the training is as long as before and sees each remaining split more often. To know if quality helps, compare with a random list of the same size (FP-23).

**Did it work? [xflow]** Start twice for a few steps, with and without the list. The log has `Before filtering: N recordings` per iterator (`DS/multimodal_dataset.py:460`), after the join. Each process logs only its own share: use one process, or add N over all ranks. N falls by **at most** M (`LIST WRITTEN: ... M left out`): splits without the needed labels or sensors are already out before this line (`:405-429`). The same N although M is large: the list was not used. N near 0: wrong ids. Keep the digest from the log with the result.

**Undo:** remove the call. Nothing was written.

```text
ROLE AND GOAL: Let one training read only the splits of a split_quality decision. Change no existing behaviour.
READ FIRST: modules/split_quality/docs/USE_IN_XFLOW.md section 1 (or the copy I paste); datasets/loomy/config/data_module.py (recordings, dataset_split, get_effective_*);
datasets/loomy/data_module.py (_build_dataset, get_frame_generator); datasets/loomy/multimodal_dataset.py (the merge on split_hash).
CHECK FIRST AND REPORT: is the merge still before all iterators? Is the list still chosen by usage and the data by dataset_split or usage? Is get_effective_dataset_version() a number for TRAINING?
TASK: put use_split_list into a new module. Call it in a new run config function that first calls get_run_config_loomy_temporal_gt. The folder is an argument; without it, raise. Never train silently on everything.
TESTS FIRST (made-up decision, stub config): only the key TRAINING is set and another key stays; wrong name, wrong version, version None, dataset_split VALIDATION and a decision without a list each raise.
ACCEPTANCE: tests pass; the log line with the digest; N of "Before filtering" with and without the list, from one process or added over all ranks, and the difference explained.
DO NOT: edit the data module; filter validation or test; print split ids. STOP AND ASK WHEN: a check above fails, or N (one process, or the sum over all ranks) does not fall, falls by more than the number left out, or is near 0.
```

## 2. In the dataset generation, later

Do this only after a training has shown that the list helps. The library stays outside the pipeline: it decides before the build and compares after it.

1. **Select by table.** Copy the rows of the selection table under a dataset name of its own, without the train splits that were left out. Columns: `ADA/README.md:126-146`. The column `dataset_name` must be requested from the loomy team (`:146`) **[xflow]**. Left out: `[v.split_id for v in decision.verdicts if v.usage == "train" and not v.use]`. Validation and test rows stay as they are.
2. `filter_splits` (`ADA/datasources/master_table/config.py:52`) is the way for a small trial: it writes every id into the SQL text (`ADA/datasources/master_table/master_table_datasource.py:639-654`). If 100,000 ids fit is unknown **[xflow]**. A build is for one usage (`launch.usage`, `ADA/README.md:306`); use the list only for `train`.
3. **Full build, no append.** With `append_existing_dataset` only splits changed since the last build are added (`master_table_datasource.py:276-283`) and only changed or deleted ones removed (`:364-391`). A new list alone would change nothing. A full build is not a full calculation: streams with the same processor version and input come from the cache (`loomy/src/loomy/orchestration/data_lake_manager.py:141-154`, `loomy/src/loomy/processors/interface.py:106-121`).
4. **Compare.** A failed batch is only logged (`master_table_datasource.py:356-361`), so splits can be missing. Write the column `split_hash` of the finished train dataset to a file, one id per line:
   `python -m split_quality verify --decision <folder> --actual ids.txt` (exit 0 = the same, 4 = a difference).
5. The same content gives the same version (`loomy/src/loomy/datasets/partitioned_dataset.py:65-77`, `loomy/src/loomy/orchestration/dataset_manager.py:48-55`): two policies with the same list end in one version. Note the digest of the decision beside the version.

**Undo:** train on the old version. It is not changed.

```text
ROLE AND GOAL: Plan a new train dataset without the splits that a split_quality decision left out. Plan and checks only; I start the build.
READ FIRST: USE_IN_XFLOW.md section 2; ada/README.md (Selection tables); master_table_datasource.py (common filter, membership filter, delta update, failed batch); master_table_pipeline.py.
CHECK FIRST AND REPORT: is the dataset_name feature active for us? What does the column data_quality_findings hold, and does it already say what we want? Is append_existing_dataset off in the config we use?
TASK: 1. a query that copies our selection rows under a new dataset_name without the given train ids (ids in a table, not in the text). 2. a small trial with launch.usage=train, environment=debug and 20 ids. 3. a script that writes split_hash of the finished train dataset, one per line. 4. the verify call.
ACCEPTANCE: the trial dataset has exactly the kept ids of the 20; verify ends with 0; row counts of val and test are the same as before.
DO NOT: change the old rows or the old dataset; use append mode; filter val or test; start the full build. STOP AND ASK WHEN: a split has several usages, or verify finds missing splits.
```

## 3. Move the library into xflow

1. Copy `modules/split_quality` to `split_quality/`, beside `xcontract/`. It needs only the Python standard library.
2. `pyproject.toml`: name `xflow-split-quality` and the `authors` block, as in `xcontract/pyproject.toml:6-11`. The hook `../hatch_build.py` (`:24`) is xflow's own and not in our copy. **Building a wheel is not proven here [xflow].**
3. Put the `__copyright__` block (as in `xcontract/src/xcontract/data/definitions/usage.py:3-10`) into every source file.
4. Add `xflow-split-quality` to `xtorch_usecases/requirements_internal.txt`. Not to `loomy_usecases`: it may depend only on loomy, data_formats and xcontract (`loomy_usecases/README.md:14`), and it does not need the library.
5. Add the package where the workspace and the CI list their packages. These files are not in our copy **[xflow]**.
6. Run its tests, build the wheel. Then one home only: xflow. Our workbench runs Python 3.13, the package asks for 3.12, so how we take it back from there is still open.

**Undo:** delete the folder and the line in the requirements.

```text
ROLE AND GOAL: Add the library split_quality to this repository as a package of its own. No change of behaviour.
READ FIRST: split_quality/README.md; USE_IN_XFLOW.md section 3; xcontract/pyproject.toml, its requirements files and the build hook; where the workspace and the CI list xcontract (search for the name).
TASK: the steps 1 to 5 of section 3. Copy the style of xcontract, invent nothing. Keep the public names in split_quality/__init__.py and the stored formats split_quality.*/1.
ACCEPTANCE: its tests pass; the wheel builds; in a fresh environment "python -m split_quality --version" works; lint and type check of the repository pass without new exceptions.
DO NOT: add a dependency; import xtorch or loomy into it; loosen a check. STOP AND ASK WHEN: the build hook expects a file the package does not have, or a check fails on the code itself.
```
