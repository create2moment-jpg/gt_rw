# DQ-1: a quality check for splits, usable by the dataset generation and by our tools

Status: **version 1 built** (2027-01-01), not run on real data. Register of the work: the last section.

## Request of the owner
A new module for the Loomy dataset generation, so that a new dataset only takes splits that meet quality criteria. A folder in this repo, modular and multipurpose, with an external interface that our own tools use too.

Widened the same day: a folder structure for **several such libraries**; think big in the map. Split quality is the first new member. Built now: the structure, the common shape, split quality. No empty packages.

**Bigger picture (owner: "take two steps back"):** the loop recordings -> labels -> dataset version -> training -> evaluation -> what to record, relabel, repair or leave out next. One record of measurements travels through all steps; leaving a split out is only one action beside lower weight, relabel, repair. Each library serves one step.

## Decisions before the plan
1. **Own package** under `modules/`, by the rules of `modules/README.md` (no imports across the border, copy test, no real data). Core without Loomy, without the workbench.
2. **Measure and decide are separate.** Measuring gives numbers per split and is stored. A policy file (limits, versioned) turns numbers into a verdict. Changing a limit never measures again.
3. **Three verdicts:** keep, reject, cannot judge. "Cannot judge" is never silently keep or reject: the policy says what happens with it. Every reject names its reasons.
4. **The default policy rejects nothing** (report only). No limits are agreed yet, and limits are never tuned on the small sample.
5. **Validation and test are never filtered**, only reported. The ~1000 manual test sequences are never used to choose a limit.
6. **Hard is not bad.** Before anything is left out: what would be lost per group (label kind, day / night, rain, road, class). A policy can protect groups. Background: `gt_full_power/prompts/FP-23_cleaner_training_data.md`.
7. Reuse the measurements we have (`tools/dataset_checks/`, label rules of `modules/sensor_state`): one source of truth, no second copy of a rule.
8. **Hard requirement: a library moves to xflow by copying its folder** (owner: "move the libs to the xflow project with minimal effort"). Same package shape as there, only dependencies that project already has, one home at a time, proven by a copy-and-install test.

Areas the owner wants in the map: data quality, performance evaluation, sensor state, visualization.

## Register
| Step | Status |
|---|---|
| Read how the generation chooses splits | done, plan sections 2 and 3 |
| Map of the libraries, folder structure, dependency rules | done, plan sections 4 to 6 |
| Plan with interface, then review by another model (Fable) | done: build with changes, see "Changes after the review". Next: build steps 1, 2, 4, then 5, then 6 |
| Package with tests | built; the fixes of its code review are in work |
| Workbench: form in Run Control, result on GT quality | built: `commands/68_data_quality.sh`, `tools/dataset_checks/_data_quality.py`, `frontend/js/tabs/ext/data_quality_block.js`; tested with made-up data only |
| Guide and prompts for xflow: training, generation, moving the library | written: [USE_IN_XFLOW.md](../../../../modules/split_quality/docs/USE_IN_XFLOW.md); nothing in it has run in xflow |
| First real answer: label check over all training recordings, then the form | open, owner |
| Commit and push | pushed 2027-01-01. Open: first run on the target with real data; the list in xflow |

## Changes after the review (Fable, 2027-01-01): these win over the plan below
1. **Name: `split_quality`** (the owner's word). `data_quality` is used three times in xflow for other things. Folder `modules/split_quality`, schemas `split_quality.*/1`, later `xflow-split-quality`. Read `data_quality` below as `split_quality`. The curation table already has a column `data_quality_findings`: ask the generation team what it holds.
2. **Version 1 = steps 1, 2, 4, 5, 6. Step 3 (moving the label rules) is a later change of its own**, when a host without `sensor_state` must measure. So version 1 has no `rules.py`, `SplitData`, `Check`, `measure_split`; the core needs only the standard library. README rule 1 stays; `ALLOWED_LIBRARY_IMPORTS = {"split_quality": set()}`, plug-ins as today.
3. **Status `not_applicable`**: the check does not concern the split (no label stream of this task). Always used, counted on its own. The list = all train ids of the dataset version minus `leave_out`; it never drops a split of another task.
4. **No list from a part.** Mode `select` needs `min_measured` (share of the applicable train splits with status ok). Below it: exit 3, no list. The converter refuses a *Try* folder.
5. **A retried split is not a duplicate.** The converter reads like the runner: the last line per id counts. Different records for one split and check from different record files are an error.
6. **A rule with fewer than `min_checked` cases abstains.** A split is `cannot_judge` only when every rule abstains, or the record is missing or failed.
7. **Protection:** `min_known` (share of splits whose group is known); below it the protection cannot be checked: exit 3, no list. "Unknown" is its own row in the loss table. `label_kind` is a built-in group, and a rule can be limited to `label_kind = "auto"`.
8. **Exit codes:** 0 done (the headline says PARTIAL when splits are missing or failed), 2 wrong input, 3 a list was asked for but not written, 4 `verify` found a difference. A list exists only after exit 0.
9. **Source:** records carry the digest of the rule file that made them. Dataset version 0 ("newest") is refused; `decide` refuses mixed sources.
10. **Training guide (step 6):** the hook filters `dataset_split or usage`, so it refuses when `dataset_split` is set to something else; ids must be unique (a duplicate trains twice); set the one key, never replace the dictionary. Cached streams are reused only while processor version and inputs are the same.
11. **Python:** the package declares 3.12 like xflow; our workbench runs 3.13 and uses it by path. Tests run by path on ours; the wheel proof needs a 3.12 environment with build tools and says "not proven" without one. How the workbench takes a moved package on 3.13 is an open question.

## Plan DQ-1: a family of libraries, `data_quality` first

**[R]** = read in code. **[A]** = assumption. Nothing was run or changed. Path roots: `L/` = loomy/src/loomy, `LU/` = loomy_usecases/src/loomy_usecases/ada, `XC/` = xtorch_common/src/xtorch_common/datasets/loomy, all in the reference project.

### 0. Decisions in short
1. **The product is a record, not a filter.** Measurements per split are stored once; a policy turns them into a decision file.
2. **The gate is a selection made before a run**, by a list in training first and by the curation table in generation later. No check runs inside a Ray worker.
3. **Folder:** keep `modules/` flat. xflow is flat too, so a copied folder fits.
4. **First member: `data_quality`** (a better name than "split quality": its rules also judge objects and frames). Numpy only. It takes over `label_rules.py`.
5. **No contract package now.**
6. **Version 1** turns finished check results into a records file, a loss table and, only if a policy asks for it, a list.

### 1. The big picture

| Step | Who decides today, on what | Missing |
|---|---|---|
| Recordings -> candidates | feature team, curation table (LU/README.md, "Selection tables") [R] | quality as a criterion |
| Labels | label team / automatic chain [A] | a list of suspect tracks coming back |
| Dataset version | pipeline: required streams present, yes or no [R] | content is never judged; what was left out is only logged |
| Training | label kind and iterator weight (`data_filters.py:150-206`) [R] | quality |
| Evaluation | owner, scores and error split | results by data quality |
| What next | owner, by looking | one list with reasons |

**One record, several actions.** Every record carries `split_hash`, so all steps can join on it. "Verdict = action" holds only partly. A split needs exactly one answer to "use it?", but can have several to-dos:

| Finding | Action | When |
|---|---|---|
| faults pile up in a few splits | leave out | v1, only if a policy says so |
| same, but the content is rare | `review` list for the label team | v1 (list only) |
| single bad boxes in good splits | set these boxes to ignore | later; needs object records |
| the same fault in most splits (e.g. lidar time) | **repair the generator**; leaving out is wrong | owner decision from the report |
| quality helps, but amount helps more | separate pool with lower weight: a third iterator config, the mechanism exists [R] | after training arm A1/A2 of FP-23 |

**Feedback from evaluation (later, TRAIN only):**
- *Unlabelled objects:* seen by at least two models over several frames, with no label. The models must not have trained on that split (hold out a fold). They must also be independent of the chain that made the automatic labels, or they repeat its errors.
- *Model errors on suspicious splits:* join match results with records on held-out splits. This shows whether the score or the label is wrong.
- Test splits are never measured for selection. Validation is reported only.

**Not worth building:** one overall quality score, automatic limit search, a dashboard for the loop, our own evaluation framework.
**One full run must first show:** whether faults pile up in few splits or are spread evenly, whether fired rules are real errors (30 cases each), and what a limit would cost at night, in rain and in rare classes. If faults are spread evenly, a split filter is the wrong tool.

### 2. What the generation does today [R]

**The word.** A *split* is one piece of a drive: `split_hash` identifies the recording (LU/schema/recording.py:479-483). Train/val/test is called **usage** (:484). Our `DCHECK_SPLIT=TRAIN` means usage. The library uses `split_id` and `usage`. "About 30 s" is [A].

**How splits are chosen.** SQL on the `recordings` table: tasks, usage, optional `filter_splits`, `dataset_name` (LU/datasources/master_table/master_table_datasource.py:576-592). `whitelist.yaml` and `validate_whitelist.py` only check config + dataset name + tasks, never splits (validate_whitelist.py:25-31).

| Hook | Evidence | Data there | Can refuse? |
|---|---|---|---|
| H1 selection query | same file :587-591 | metadata (time of day, weather, map) | yes, cheapest |
| H2 before processing | L/data_sources/interface.py:138-162 | raw label rows, file links for pose and lidar | by stream names only; labels are not in final form, the processor still fuses and remaps them (LU/processors/label_processor_dyo.py:459-515) |
| H3 after processing | L/orchestration/data_lake_manager.py:173-175; Ray: ray_data_lake_manager.py:310-312 | final streams exist, but the validator gets only the original recording and stream **names** | yes, but the streams are already stored (:311); only membership is refused |
| H4 data listener | data_lake_manager.py:193-194 | everything | no, called after the recording was added |
| H5 dataset registered | L/orchestration/pipeline.py:174-178 | finished version | no; can write a side file. `master_table_pipeline.py:73,76` passes no listeners |

- **`recording_validation` already rejects**, but only for missing streams (recording_validation.py:152-168). A rejection is a log line plus counters (interface.py:151-162, data_lake_manager.py:216-236).
- **The dataset does not store what was left out.** `DatasetTrace` has commit, times, data cutoff and cluster name (L/datasets/metadata.py:44-62).
- **Silent loss:** a failed batch is logged and skipped (master_table_datasource.py:356-361; default batch 100). Comparing expected with actual splits is useful even without any policy.
- **Same content = same version:** the hash is name + partition count + recordings (L/datasets/partitioned_dataset.py:65-75); a known hash returns the old version (dataset_manager.py:48-55). Two policies can therefore end in one version.
- **Delta-update trap:** append mode removes only splits deleted or modified in the master table (:364-391) and adds only changed ones (:276-283). A new list alone would neither remove nor bring back a split. **Use a full build;** known streams come from the cache (data_lake_manager.py:141-154).

**Training has the needed hook already.** `recordings: dict[Usage, list[str]]` (XC/config/data_module.py:99-100) is an inner join on `split_hash` before all iterators (XC/multimodal_dataset.py:392-394). A usage without an entry is not filtered (data_module.py:298). Consequences:
- The list must contain the **manual** splits too.
- Unknown ids vanish without a message.
- FP-23 P2 (own filter function) is probably not needed. Check this first.

**Cost of checks.** Label rules need labels + poses: small files. Lidar checks read point clouds: slow on a spinning disk, so they stay sampled (3 or up to 12 frames per split today). H1 costs nothing.

**Dependencies.** `loomy_usecases` may depend only on loomy, data_formats and xcontract (loomy_usecases/README.md:14); its requirements also list `xflow-azure-tools`. A plain list needs no dependency at all. Importing our library there needs that team's agreement.

### 3. Where the gate goes

| Option | For | Against |
|---|---|---|
| **A. List applied in training** (simplest) | no generation, reversible in one setting, hook exists | bad splits still cost storage; about 100k ids in a config is large, so read them from a file |
| **B. List applied at H1** | dataset is clean for everyone; nothing processed for nothing | needs the curation table or `filter_splits`; full build |
| **C. Check inside the worker (H3)** | catches new data at once | sees one split, no groups; needs changes in loomy; slows generation |

**Decision: A now, B when A has shown a gain, C not planned.** The same decision file feeds A and B.
- For B at full size use the **curation table with its own `dataset_name`** (the README says this feature must be requested). `filter_splits` writes all ids into the SQL text (:639-654): about 7 MB for 100k ids, in every shard and batch. Good for small trials only.
- New data: generate a candidate version, measure it, decide, build the selected version. The second build reuses the stored streams.

**Sharding.** Measuring is *map*: one split at a time, any number of workers, each writing its own file. Deciding is *reduce*: one process reads all records plus the **expected population**, then applies groups and protection. About 108k small records should fit in memory [A, measure in step 2]. Workers may only *look up* a finished decision. An expected split without a record is `cannot_judge: not_measured`. A group rule can therefore never run on a part.

### 4. Map of the libraries

| Area / part | Exists (lines) | Ties | Verdict | Effort |
|---|---|---|---|---|
| **Data quality**: label rules | `label_rules.py` 285 | numpy only; used by `gt_quality.py`, `label_time.py`, one test, `tools/dataset_checks/_labels.py` | **now**, into `data_quality` | S |
| counts, lidar checks | `tools/dataset_checks` 1,106 incl. runner | reader object; `lidar_turn` needs `label_time` + `turning` | **later**: one by one into `data_quality`, when its full run found something worth a policy | M |
| label time | `label_time.py` 90 + `turning.py` 242 | `turning` imports the store and engine | **later**, with `lidar_turn`; split the pure fit out first | M |
| selection / policy | none | - | **now**, inside `data_quality`; no package of its own | S |
| label confidence | plan G-9 | numpy | **later**: after SS-3 | M |
| **Evaluation**: matching, P/R/AP | `matching` 576 + part of `metrics` 6,086; `sensor_state_project_match` (small) | `metrics` imports store, sets, questions | **not worth it** as a library: xflow has `evil` for matching and KPIs | - |
| error split, two-model comparison | in `metrics` | same | **later**: when someone outside the workbench asks for it; ship it with `sensor_state` | L to separate |
| **Run-time profiling** | `adapters/perfkit` (stdlib, a leaf by its own docstring); capture hooks about 450; night tuning in `tools/sensor_state` | perfkit: none; the rest is tied to our runs | **later**: move perfkit when an xflow user wants profile reports; tuning stays | S |
| **Sensor state** | about 20,000 + `sensor_state_loomy` (1,366 together with project_match) | own package, runs alone | **stays as it is**. Facts / metrics split: not now, the CLI, app and report use metrics | L |
| **Visualization**: player | `frontend/js` about 62,000 | our stores and API | **not worth it**: xflow users work in Python, and xflow already writes Rerun and Foxglove (xtorch_extensions/visualization) | - |
| reports | `sensor_state/report` 1,123; perfkit `render.py` 178 | each fits its data | no shared library; **standalone HTML** per library. Rerun export of single cases: later, when label reviewers need it | S |
| contract package | - | - | **later**: when a third library needs the same `Labels` / `Frames` | S |
| scene tags | reader metadata | - | not worth it: passed as `groups` | - |
| source adapters | `sensor_state_loomy` | - | exists; a second one when a second source exists | - |

**Order:** 1 `data_quality`; 2 the check whose full run matters most; 3 perfkit if asked; 4 label confidence after SS-3; 5 error split.

### 5. Folder structure

| Option | Judgement |
|---|---|
| **`modules/` flat** | **chosen.** No move; same depth as xflow, where every package lies beside `hatch_build.py` |
| `modules/<area>/<lib>` | nicer to read with 15 libraries; breaks the relative build path and existing paths |
| new `libs/` + uv workspace | clean start, but two homes or a big move |

Moving would touch about 30 code and config files (`metrics_cli.py:34`, `62_metrics.sh:46`, `test_layers.py:407`, `pyrefly.toml`, `product_export.toml`, night tests, tools) and about 95 markdown files, for no user value. The three existing modules stay, also with setuptools; each gets the new shape only when it is about to move.

**Dependency directions**
```
data_quality, perfkit*, label_confidence*   leaves: stdlib + numpy, import no library of ours
        ^
sensor_state                                may import leaves
        ^
sensor_state_loomy, _project_match          plug-ins: import only their core
hosts (tools/, backend, xflow)              call libraries; never imported by them
```
(* = later.) This replaces README rule 1 ("imports nothing from another module"), which the plug-ins already break. The workbench backend still imports none of them.
**Test:** in `tests/backend/test_layers.py` a table `ALLOWED_LIBRARY_IMPORTS = {"data_quality": set(), "sensor_state": {"data_quality"}, ...}`; imports found by AST must be inside it and declared in the package's requirements. A new module without an entry fails.

### 6. The common shape = the xflow shape

**xflow conventions [R]:**
- hatchling + `hatch-requirements-txt`; version and dependencies dynamic; `requires-python = "==3.12.*"`; wheel from `src/<pkg>`; custom hook `../hatch_build.py` (loomy/pyproject.toml:1-24).
- Always `requirements.txt`, `_internal.txt`, `_test.txt`, even when empty (xcontract).
- Tests in `tests/<pkg>_tests/`. README starts with "Package status" and "Description". Sources carry a `__copyright__` block. `.owners` exists only in loomy and loomy_usecases.
- numpy without a pin in most packages.

**Not in this checkout:** `hatch_build.py`, root pyproject, lock file, CI, `manifest.md`, ruff / ty settings, any list of packages. So the resolved numpy version, the lint rules and the place of registration are **unknown**.

```
modules/hatch_build.py            ours: reads the version from src/<pkg>/_version.py
modules/data_quality/
  pyproject.toml  README.md  CHANGELOG.md
  requirements.txt (numpy)  requirements_internal.txt (empty)  requirements_test.txt (pytest)
  src/data_quality/  __init__.py (public API)  _version.py  py.typed  __main__.py
                     rules.py  records.py  checks.py  policy.py  decide.py  report.py  policies/report_only.toml
  tests/data_quality_tests/
```

- **Where conventions differ, xflow wins for shape** (build, Python version, test folder), because that makes the move a copy. **Our README wins for content** (no real data, copy test, no host imports), because it is stricter.
- **Rules for all:** public API only from `__init__.py`; every stored file has `schema: name/N`; readers reject a higher N; a check has its own version; new checks by entry point only when a second package offers one (v1: a plain list).
- **New library:** copy `data_quality` and follow a 10-line list in `modules/README.md`. No template folder, no scaffold command.

**What changes on a move to xflow:**
1. `name` -> `xflow-data-quality`, and authors.
2. Copyright blocks and, if wanted, `.owners`.
3. Registration at the root, and the name in the user's `requirements_internal.txt`.

Imports, tests and source stay. A wheel, or copying the folder, also serves any other host.

**One home.** After a move, delete our folder in the same change and install the package in the workbench Python. `metrics_cli.py:33-34` already knows "folder next to us, else installed". Having both is an error that names both paths. `--version` prints package version, schema numbers and location; every decision stores them.

**Proof.** (a) Always: copy the folder to an empty place, run tests and CLI. (b) Lay it out like xflow with our `hatch_build.py`, build a wheel, install it into a fresh environment, run tests and CLI from there. (b) needs `hatchling` and `hatch-requirements-txt`, which the workspace does not declare: add them to the dev group. If they are missing, (b) reports "not proven", not green. **Only xflow can prove:** its real hook, its lock, its lint, its CI.

### 7. Interfaces of `data_quality`

```python
# rules.py: label_rules.py moved unchanged: Labels (14 arrays of shape (N,)), Frames (6 arrays of shape (F,)), judge(); m, s, deg, ms
@dataclass(frozen=True)
class SplitData:
    split_id: str
    usage: Literal["train", "val"]
    label_kind: str | None                    # "manual" | "auto"
    labels: Labels
    frames: Frames
    groups: Mapping[str, tuple[str, ...]]     # {"time_of_day": ("night",)}; empty = not known
    # added with the first lidar check: lidar: Callable[[int], NDArray | None]  # (P,3) float32, m, car axes

class Check(Protocol):
    name: str; version: int
    def measure(self, split: SplitData) -> Mapping[str, Count]: ...   # Count(checked: int, fired: int)
    # raises NotMeasurable("no labelled frames")

def measure_split(split: SplitData, checks: Sequence[Check]) -> list[Measurement]   # one per check; a crash becomes status "failed"
def decide(records: Iterable[Measurement], population: Sequence[Expected], policy: Policy) -> Decision
def read_decision(folder: Path) -> Decision         # checks schema and digests; raises DecisionError
```
`Expected` = split_id, usage, label_kind, groups. Two *different* records for the same split and check are an error, never "last one wins".

**Measurement**, one JSON line:
```json
{"schema":"data_quality.measurement/1","split_id":"<hash>","usage":"train","label_kind":"auto",
 "check":"label_consistency","check_version":1,"status":"ok","why":null,
 "counts":{"jump":{"checked":812,"fired":3}},
 "source":{"dataset":"<name>","version":13,"label_stream":"label_dyo_ground_truth"}}
```
`status`: `ok`, `not_measurable`, `failed`.

**Policy** (the numbers only show the form, they are not proposals):
```toml
schema = "data_quality.policy/1"
name = "example"
mode = "select"            # "report" (default): never writes a list
cannot_judge = "keep"      # or "leave_out"; required in mode "select"

[[rule]]
check = "label_consistency"
count = "jump"
max_share = 0.05
min_checked = 200          # fewer: this rule cannot judge
action = "leave_out"       # or "review"

[[protect]]                # broken: no list is written
group = "time_of_day"
value = "night"
max_left_out = 0.10
```
The library applies rules to `train` only; a policy cannot change that. The shipped `report_only.toml` has no rules.

**Decision folder:**
- `decision.json`: tool and schema versions, check versions, source, full policy text, sha256 of policy / records / population / list, counts.
- `verdicts.jsonl`: `{"split_id", "verdict": "keep|leave_out|cannot_judge", "use": true, "reasons": [{"check","count","share","limit","checked","action"}]}`. Order: a fired `leave_out` beats `cannot_judge` beats `keep`.
- `selection.txt`: only in mode `select`; sorted ids to use, manual ones included.
- `report.json` / `report.txt`: totals without ids.

**Host example** (training, later generation):
```python
d = data_quality.read_decision(folder)
config.recordings = {Usage.TRAINING: d.selected("train")}   # raises in mode "report" and on an empty list
log.info("data quality %s: %d of %d", d.digest, d.n_used, d.n_expected)
```
**Command line:**
```
python -m data_quality decide --records R --population P.jsonl --policy P.toml --out D
python -m data_quality verify --decision D --actual ids.txt
```

| Exit | Meaning |
|---|---|
| 0 | done |
| 1 | done but PARTIAL (failed or missing records), or `verify` found a difference |
| 2 | wrong input; nothing written |
| 3 | a protection is broken or the list would be empty; report written, **no list** |

**Errors.** A crashing check is caught per split, counted, and is never "good". More than 1 % failed in mode `select`: no list, exit 3; otherwise a disk error would look like a policy. Files are written beside the target and renamed.

**Proof of a dataset version.** The decision digest covers policy, versions and records. `verify` compares the list with the ids really in the version and reports missing and extra ones. The result is stored beside the decision with dataset name, version and hash. Writing the digest into `DatasetTrace` would be cleaner, and it is stored as JSON text (metadata.py:149-156), but that is a change for the loomy team. **Undo:** remove the list from the config, or use the previous dataset version.

### 8. Which files move, stay, are called
- **Move:** `label_rules.py` -> `data_quality/rules.py`, no copy, no alias. `_runs` and `_per_group` become public names, because `label_time.py` uses them.
- **Change:** imports in `gt_quality.py`, `label_time.py`, `test_gt_quality.py`, `_labels.py`; `sensor_state` pyproject, architecture and copy tests; plug-in copy tests where they run `gt-quality`; the path in `metrics_cli.py` and `62_metrics.sh`; `pyrefly.toml`; `product_export.toml`. `gt_quality` is imported only when called (`app.py:1108`), so other commands keep working without the new path.
- **Stay:** `run.py` (parallel, resumable) is the host. The counting in `label_quality.measure` becomes the check `label_consistency`; the tool calls it and keeps its distance table.
- **Smallest step that is not a dead end:** steps 1 + 2 below. Results of a finished label run are converted and nothing is measured again: `results.jsonl` has checked / fired per rule. Its ids are shortened hashes (`run.py:76`), so the host maps them back through the reader's list and stops on a collision.

### 9. Version 1
**The owner, the day after:** Run Control > "Check the dataset" > *Labels that contradict themselves* > Run, as today. Then a new form **"Data quality: what would we lose?"** with report folder, data folder and policy (default: report only). Result on *GT quality > Training data*:
- per rule: how faults are spread, and the share of all faults in the worst 5 / 10 / 20 % of splits **beside the share expected by chance** (method: FP-23 P1 step 2);
- "a limit here leaves out so many splits", by label kind, day / night, rain, road type;
- cannot judge, with reasons.

**Left out on purpose:** lidar checks, class protection (needs class counts from DC-5), ranking inside groups, weights, object records, HTML report, entry points, any change in xflow, any proposed limit.

### 10. Steps

| # | Step (files) | Proof, synthetic data | Do not touch |
|---|---|---|---|
| 1 | Package: records, policy, decide, CLI; `modules/hatch_build.py`; `modules/README.md` | rule on / below / above its limit; too few checked -> cannot judge; crash -> failed, not kept as good; val never left out; protection broken -> exit 3, no list; missing split -> PARTIAL; shards in any order -> same digest; changed policy -> new digest without measuring; damaged file -> error | sensor_state |
| 2 | Host `tools/dataset_checks/_to_records.py` (starts with `_`, so it is not listed as a check) | made-up results -> records with right ids and sums; collision, half line, failed row; 108k records: time and memory printed | run.py behaviour |
| 3 | Move the label rules (section 8) | all existing rule tests unchanged and green; `gt-quality` output identical before / after; only one definition of `judge` | limits of the rules |
| 4 | Import table in `test_layers.py`; copy and install tests | a forbidden import planted in a temporary copy is found; proof (a) and (b) | - |
| 5 | Run Control form + script `commands/68_data_quality.sh` (number free today), result on GT quality | form starts without env vars; empty, PARTIAL and "no list" states say why and what to do; screenshot light / dark | other forms |
| 6 | Guide for training (option A) as change set in `integration_package/`; update FP-23 P2 | stub loader: list applied to training only; unknown ids reported before the start | reference project |

Each step is one commit. If time gets short, stop after step 2: with the CLI that is already useful. Push after the review, as the owner asked.

**Only the target machine can prove:** real ids and metadata match; how many splits lack day / night or road type; run time on the spinning disk; the real spread of faults; that the training accepts a list of this size.

### 11. Risks

| Risk | Answer |
|---|---|
| fewer hard scenes | loss table, protection, random control arm of the same size (FP-23) |
| wrong pose looks like wrong labels | FP-04 before any `leave_out` rule on `jump` |
| labels in a track are not independent, so the chance comparison is too optimistic | say so in the report; treat a small gap as "spread evenly" |
| split ids leave the machine | records, verdicts and lists stay in the report folder outside git; the report has no ids |
| sensor_state now needs a second folder | declared dependency; clear error naming it |

### 12. Acceptance
- Change a limit: new decision without reading the dataset.
- Every split of the population has exactly one verdict; the sums match.
- No path leads from a failed check to "good", or from mode `report` to a list.
- The core imports only stdlib + numpy; the folder passes its tests as a copy and as an installed wheel.
- The form can be used without a terminal and names the next step.

### 13. Challenges to the decisions taken
- **No. 1** (no imports across the border) contradicts no. 7 (one rule, no copy). Solution: leaves may be imported.
- **No. 3** (three verdicts): kept, plus a separate `use` and the action `review`, because "cannot judge" is not an answer to "use it?".
- **No. 5** (validation never filtered): enforced in code, not in the policy.

### 14. Open questions
1. Generation team: can a separate `dataset_name` in the curation table be activated for us, and may loomy_usecases later depend on our package?
2. xflow: what does `hatch_build.py` do, where are packages registered, which numpy version is locked?
3. Owner: which copyright block should a moved library carry?
4. Does a training config with about 100k ids stay usable, or must the loader read a file? Test before step 6.

None of these blocks steps 1 to 5.
