# Model benchmarking (modelbench): design

Status: 2026-12-07. Phase 0 implemented and reviewed (not yet run on a real model). For current
behaviour see `schemas/modelbench_v1.md` and `features/modelbench.md`, which supersede section 3.
Planned by the `architect` agent.
External figures and baseline names below are **unverified** unless a source is cited.

## 0. Scope (owner, 2026-12-07)

Offline GT model only, with the aim of state-of-the-art ground-truth labels. For the owner's own
decisions now; may be shown externally later. This overrides any 1v5r item below:

- No `ours-1v5r` registry entry, and the 1v5r model config is not watched.
- Non-causal comparators are fair. Offboard auto-labelling methods (3DAL, DetZero, CTRL; unverified)
  are the most relevant baselines.
- Label quality matters at the score threshold used to emit labels, so Phase 0 also reports per-class
  and per-range precision, recall, F1 and TP errors at a configurable operating threshold.
- Later phase: track quality (identity switches, fragmentation, box size stability), not in Phase 0.

Owner (2026-12-08): nothing leaves the company. Any nuScenes evaluation uses the validation set with
the official tool, run locally; no test-server submission.

## 1. Decision

Benchmark through one framework-neutral evaluator that we own. Do not build an mm* monorepo,
and do not compare our numbers with published leaderboard numbers.

| Option | Verdict |
|---|---|
| D. Own evaluator + prediction exchange format + frozen comparability contract + model registry | **Build now**, inside this workspace |
| C. One or two external baselines retrained on our Loomy data, one isolated container each | The actual benchmark (phase 3) |
| A. External model on nuScenes | Only to check our evaluator against the official devkit; licence question open |
| B. Our model trained on nuScenes | Defer (conflicts with decision 0001, expensive) |

### Why leaderboard comparison does not work

| | Sensors | Causal | Range | Classes |
|---|---|---|---|---|
| Ours, GT (`docs/ground_truth/01_architecture_overview.md`) | lidar + 4 cylindrical TV cameras + FC1 | no (offline) | x -96..192 m, y +-48 m | ours |
| Ours, 1v5r (`docs/online_1v5r/01_architecture_overview.md`) | 1 camera + 5 radars | yes | see doc | 11 |
| nuScenes protocol | 6 pinhole cameras, 32-beam lidar, 5 radars | per model | about 50 m | 10 |
| Sparse4D v3 | 6 cameras | yes (variant dependent) | nuScenes | 10 |
| Foundation4D | 6 cameras | no | nuScenes | 10 |

- Our own tools already disagree (top-256 vs top-300, BEV vs 3D matching, ignore handling):
  `docs/ground_truth/deep_dives/DD-07_evaluation_pipeline.md`. One versioned evaluator comes first.
- Model repositories pin incompatible stacks (Sparse4D: python 3.8, torch 1.13, mmcv-full 1.7.1,
  mmdet 2.28.2), so each external model gets its own container.
- Foundation4D (arXiv 2610.30340): no released code or weights were found (paper only partly read).
  Register as `paper_only`.

### Baselines worth checking (from model memory, verify before use)

- 1v5r (camera + radar): CRN, RCBEVDet, HyDRa, RaCFormer.
- GT (lidar + camera): BEVFusion, TransFusion, SparseLIF, IS-Fusion; CenterPoint as a floor.
- Offboard auto-labelling: 3DAL, DetZero, CTRL.
- Long-range public data: Argoverse 2, aiMotive (licences to check).

### Where it lives

Evaluator, contract, registry and reports: this workspace. External model plugins: a separate
sibling repository (one Dockerfile per model, pinned upstream commit, weights sha256). The
workspace never imports plugin code.

## 2. Phases

| Phase | Content | Acceptance |
|---|---|---|
| P0 | Section 3 below; no downloads, no GPU | `tools/dev/check.py` green with the new suite; no new lint/type findings; contract frozen and checked on a synthetic bundle; docs written |
| P1 | On the model machine: freeze contract on POP-M, capture and evaluate GT and 1v5r | "m0" mode (radial 192 m, ignore = FP, K=256, BEV greedy) within 0.005 mAP of the reference evaluate run, or the gap explained |
| P2 | Sparse4D v3 on nuScenes val in a container (needs download approval and licence answer) | mAP within 0.002 of the official devkit on identical predictions |
| P3 | One retrained baseline per product on our data via a Loomy-run neutral export | Same contract; paired per-object comparison; training budget stated in the report |
| P4 | Optional: our model on nuScenes | Only if external credibility is needed |

P1 also imports external predictions into the evidence platform as derived bundles. That needs a
check that readers tolerate `source.kind="external"`.

## 3. Phase 0 specification

Package `backend/gtdebug_backend/modelbench/`, standard library only (the name avoids a clash with
`tools/bench/`). Entry point `python -I -B backend/gtdebug_backend/modelbench/__main__.py <cmd>`,
mirroring `evidence/cli.py`. Exit codes: 0 ok, 1 error, 2 usage, 3 drift/conflict, 4 stale under
`--strict`.

| File | Responsibility | Reuse, do not duplicate |
|---|---|---|
| `__init__.py` | `EVALUATOR_VERSION="1.0.0"`, `FORMAT_VERSION` | |
| `exchange.py` | read / validate / write prediction JSONL | `evidence/domain.canonical_json`, `sha256_text` |
| `curves.py` | AP and true-positive errors | `matching.match_frame`, `evidence/evaluation.aligned_iou_3d`, `geometry.wrap_angle`, `geometry.point_in_box_bev` |
| `evaluate.py` | contract + source to result JSON | `evidence/dataset.RunBundle` (`scene_hash`, `content_hash`), `codeversion.git_commit` |
| `contract.py` | freeze / check / acknowledge | `tools/integrity/integrity.py` (`load_config`, `sha256`, `assert_outside_reference`); refuse if the reference path is not configured |
| `registry.py` | load / validate registry, staleness | `tomllib` |
| `report.py` | markdown / JSON comparison | |
| `cli.py`, `__main__.py` | commands | |

Files: `config/modelbench/{protocol_v1,watch,models}.toml`; frozen contracts in
`config/modelbench/contracts/<name>.json` (committed, no real data); results in
`artifacts/modelbench/results/<contract>/<model>/<id>.json` (git-ignored).

### 3.1 Exchange format `gtbench.predictions` 1.0.0 (JSONL)

- Line 1: `{schema, version, model_id, contract, frame:"ego_current", producer:{repo, commit, checkpoint_sha256, env_digest}}`.
- Then one line per frame: `{seq_id, index, timestamp_ns, detections:[{cls_name, score, center[3], size[l,w,h], yaw, velocity?[vx,vy], track_id?}]}`.
- Bundle convention (`schemas/README.md`): ego frame, x forward, y left, z up, metres; yaw about +z
  in (-pi, pi]; box centre is the geometric centre. Class names, not indices; plugins map classes
  with the registry `class_map`.
- Errors: unknown class, non-finite value, size <= 0, score outside [0,1], frame not in the
  contract, `timestamp_ns` differs from GT, duplicate frame. Missing frames are an error unless
  `--allow-partial` (sets flag `partial_coverage`).
- Our own model is read straight from the bundle `detections`; a test proves it equals the JSONL path.

### 3.2 Metrics (`protocol_v1.toml`; every value is part of the protocol sha)

- Pool: top-K by score per frame (default 300), score >= `score_floor` (5e-5). Record truncated count.
- Range: `mode="bev_box"` (contract `bev_range`) or `"radial"` (`r_max`), by centre, applied to GT
  and predictions. Radial bins [0,20,40,60,80,100,120,150,192]; each bin filters both sides before
  matching (edge effect documented).
- Ignore: ignore GT is never matched. `ignore_policy="neutral"` drops an unmatched prediction whose
  centre lies in an ignore box; `"fp"` counts it as false positive.
- Matching: per class, `match_frame` at BEV centre distance thresholds {0.5, 1, 2, 4} m, strict `<`,
  greedy by descending score.
- Curve: pool a class over frames, sort by (-score, seq, index, det id), cumulative TP/FP,
  linear interpolation of precision on 101 recall points, 0 beyond maximum recall.
- AP: mean over recall indices 11..100 of max(P - 0.1, 0) / 0.9. No GT: null, excluded from mAP.
  No predictions: 0.
- TP errors at 2 m: ATE (BEV L2, m), ASE (1 - aligned 3D IoU), AOE (|wrap(dyaw)|, rad), AVE (L2 of
  velocity, m/s; null if either side lacks it). Cumulative mean over TPs in score order, interpolated
  on the recall grid, averaged from index 11 to the max-recall index; 1.0 if max recall < 0.1.
- **Confirm the AP and TP-error details read-only against the reference metric code**
  (`detection_matcher.py`, `detection_metric.py`) before relying on them; where they differ, follow
  the reference and record the difference.
- Composite `nds_ws = (5*mAP + sum over the 4 errors of (1 - min(1, e))) / 9`. Not nuScenes NDS.
  A null error is left out of the sum and of the denominator.

### 3.3 Contract: keeping our side current

- `contract freeze --gt-run R --name N [--supersede OLD]` records: `gt_source` (run_id,
  config_name, task_id, split, split_shas, schema_version, content_sha256) from the bundle manifest;
  `classes` and `bev_range` as read by the capture from the model, never typed (decision 0002);
  frame convention; `frames_sha256` and count over sorted (seq, index, timestamp_ns); `gt_sha256`
  over per-frame scene hashes; protocol and its sha; `reference.commit` (plain file read of the
  reference `.git`, no git command); `reference.watched` {relpath: sha256} from `watch.toml`.
- `watch.toml` lists the reference files that define comparability: label utils, geometry and task
  configs, GT model / definitions / data filters, data converter, detection metric files, the
  evaluation metric ymls and the 1v5r model config. Every path must be verified to exist.
- `contract check --name N [--gt-run R]`: re-hash watched files; with a bundle also compare classes,
  range, config/task, split shas, schema major, frames and GT. Any difference or missing watched file:
  exit 3 with a per-item diff.
- `contract acknowledge --name N --file F --reason "..."` accepts a reviewed, non-breaking file
  change (appended with date and new sha). Changes to classes, range, frames, GT or protocol need a
  new contract. Reports never mix contract shas.
- `eval` runs the check first and refuses on drift unless `--allow-drift` (sets flag `drift`).

### 3.4 Registry: keeping the outside world current

Fields per `[[model]]`: id, kind (ours | external | paper_only), source_url, commit (40 hex or
"unpinned"), licence, licence_checked, weights {url, sha256, licence}, sensors, causal,
uses_future_frames, train_data, class_map, plugin {repo, image_digest}, published [{dataset, split,
metric, value, source, retrieved, verified}], last_checked.

Seed: `ours-gt`, `ours-1v5r`; `sparse4d-v3` (MIT; R50 256x704 val mAP 0.4646, NDS 0.5637, from
https://github.com/HorizonRobotics/Sparse4D, unpinned); `foundation4d` (paper_only, nuScenes val
60.9 mAP / 66.5 NDS with benchmark-specific fine-tuning, arXiv 2610.30340, unverified).

`registry check [--max-age-days 90] [--strict] [--today D]` warns on age, unpinned commit, unknown
licence, missing weights sha. Checking upstream needs the network, so a person or agent does it and
updates `last_checked`.

### 3.5 Result and report

Result JSON: contract name/sha, protocol sha, evaluator version, registry entry sha, input sha
(predictions file, or bundle content sha plus checkpoint / reference-baseline / capture-code
fingerprints), workspace commit, coverage, flags, metrics per class x threshold x bin.

`report --contract N` groups models into leagues by (sensor set, causal). Published numbers go in a
separate table labelled "other dataset, not comparable".

### 3.6 Tests (`tests/modelbench/`, added to `SUITES` in `tools/dev/check.py`)

Perfect predictions give AP 1; a hand-computed AP case; empty predictions and class without GT;
distance exactly at threshold is FP; ignore neutral vs fp; range filter and bins; top-K; every
exchange error; bundle path equals JSONL round trip; permutation invariance (hypothesis); contract
drift / acknowledge / changed classes against a temporary fake reference; unconfigured reference
refused; nothing written under the reference; registry validation and staleness with injected date.

Docs: `schemas/modelbench_v1.md`, `features/modelbench.md`, draft decision 0004, roadmap row.

## 4. Risks

- Our TV cameras are cylindrical; external camera models assume pinhole, and rectifying loses field
  of view.
- Box centre convention (geometric vs bottom): each plugin needs a conformance test where GT pushed
  through its converter scores AP 1.
- GT is filtered and capped in ways shared by all models; it affects absolute numbers.
- Temporal models need every frame while labels arrive at about 2 Hz.
- Under-tuned retrained baselines flatter our model; always report the training budget.

## 5. Open questions for the owner

1. Purpose: internal architecture decisions, or external credibility?
2. Which product first: GT or 1v5r?
3. Does internal company benchmarking count as commercial use for nuScenes (and other datasets / weights)?
4. Approval for downloads and containers; how much A6000 time for baselines?
5. Is a separate sibling repository for plugins acceptable?
6. Is POP-M (manual TEST) the frozen population, and who signs off a superseding contract?
7. Is a Loomy-run export of training data to a neutral format consistent with decision 0001?
