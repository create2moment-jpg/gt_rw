# C1 GT runtime checks (F-58, F-94, frame spacing)

Rules for every card and status: [README.md](README.md).

- Goal: three facts, each a yes / no with the evidence.
- Files: `adapters/capture/gtdebug_capture/` (existing `check_lidar_nan`); read-only use of the reference configs.
- Steps: (1) run `python -m gtdebug_capture.check_lidar_nan --frames 5` in the model environment on the GT data; (2) compose the GT training config
  as a real job would and print `weight_init_fc1_experiment_or_path` and `weight_init_tv_experiment_or_path`, and whether
  `AZUREML_DATAREFERENCE_ingest_init` is set in the job environment (ask the owner for one real job's environment if it cannot be read);
  (3) histogram of `relative_ego_pose_timestamps_s` over 200 batches for the GT and for the 1v5r evaluation data.
- Acceptance: a table with three rows (check, result, evidence line) appended to `worklog/HANDOVER_TARGET.md` Log.
- Must not: fix anything. Escalate if the lidar check reports dropped points.

## Result

## Addition of 2026-12-28: facts 4 to 6 of G-1
- Steps added: (4) in the raw lidar data of the GT data set, list the per-point fields and say whether a per-point time exists before the loader (read the PCD file itself: the Loomy loader `loader/lidar.py` does not load a time, it fills `delta_t` with NaN; report the fields and the number of distinct `timestamp` values in one sweep) *(corrected 2026-12-28)*; (5) ask the owner or read the label-production job: is the GT model run from the ONNX file; (6) ask the owner or read the label-production configuration: is the backward tracking pass on for the current label version, and which stages follow the model.
- Acceptance: three more rows in the same table. Must not: fix anything.

## Prompt for Copilot (Terra)
```text
ROLE AND GOAL
You find out six facts about the lidar ground-truth model (GT) and its data. Each fact is an answer with an evidence line.
You repair nothing. Two parts: P1 is measured on this machine (about half a day), P2 is asked or read (about one hour).

COMMON RULES (they win over everything below)
- The reference project, the data sets and the scene facts store are read-only. Never edit, format or commit in the reference.
- The 340 TEST sequences are only measured, never used for training, mining, thresholds or pseudo labels.
- All output goes to $OUT, a new folder outside every repo. Nothing from real data goes into git.
- What you paste into a chat or a card has no recording name, sequence key, place, vehicle number or machine path.
- Numbers with the interval by sequence where one exists. Report numbers, write no conclusion, tune nothing.
- "CHECK FIRST" = not verified on this machine. Do the named check before you rely on it.

READ FIRST
- GT_Research_Workspace: AGENTS.md, worklog/HANDOVER_TARGET.md, adapters/capture/README.md (section "Runtime check for F-58"),
  docs/improvement_plans/configs/gt_lidar_camera/G-1_runtime_checks.md, docs/ground_truth/11_findings.md (rows F-58, F-94, F-99, F-157),
  adapters/capture/gtdebug_capture/check_lidar_nan.py, tools/validate/gpuval/probes/data_probe.py.
- Reference (read-only): xtorch_common/src/xtorch_common/datasets/alliance/loader/lidar.py (load_pointcloud_measurement),
  xtorch_usecases/src/xtorch_usecases/multimodal/configs/train.py (class MultiModalTrainingConfig),
  xtorch_usecases/src/xtorch_usecases/multimodal/configs/model/sparse_detection_temporal_ground_truth/model.py.

FACTS (from reading the code; line numbers move)
- The Loomy lidar loader reads x, y, z, intensity from the PCD file and FILLS delta_t with NaN. So delta_t after the loader says
  nothing about the raw data. Fact 4 must be read from the PCD file itself.
- check_lidar_nan needs no checkpoint and no GPU. Exit code: 0 NOT_REPRODUCED, 2 CONFIRMED, 3 LIKELY or PARTIAL, 4 INCONCLUSIVE,
  5 ANOMALOUS. A code of 2 or 3 is a finding, not a tool failure.
- MultiModalTrainingConfig sets weight_init_fc1_experiment_or_path and weight_init_tv_experiment_or_path from the environment variable
  AZUREML_DATAREFERENCE_ingest_init when the module is imported; without the variable they are None. So only the environment or
  the composed config of a REAL training job answers fact 2. The value on this machine proves nothing.
- data_probe.py reads N batches (batch size 1) of the evaluation loader and writes "dts": the difference of the ego pose times of
  consecutive frames of one sequence, in seconds. The model input relative_ego_pose_timestamps_s (InputDataId.REL_ODOM, shape
  (B, 1)) is computed from the same two times; at the first frame of a sequence it has no earlier frame, so that frame is left out.
- Expected from the documents, to be measured: about 0.467 s between GT frames (14 steps of a 30 Hz camera).
- In one small test recording the PCD fields are x y z intensity timestamp, and timestamp has ONE value for all points of the sweep.
  A field with that name is therefore not yet a per-point time: count the distinct values.

SHELL SETUP (bash, from the root of GT_Research_Workspace, model environment active)
  export OUT="$HOME/gt_results/C1"; mkdir -p "$OUT"
  export GTDEBUG_REFERENCE_PATH=<the reference checkout>   PYTHONDONTWRITEBYTECODE=1
  PP=""; for s in xtorch_usecases xtorch xtorch_common xtorch_extensions xcontract xusecases loomy loomy_usecases evil; do
    PP="$PP$GTDEBUG_REFERENCE_PATH/$s/src:"; done
  export PYTHONPATH="$PP$PWD/adapters/capture:$PWD/adapters/live:$PWD/adapters/perfkit"
  GT_DATA=<local Loomy folder with GT labels>      GT_CONFIG=sparse_detection_temporal_ground_truth_loomy
  R_DATA=<local Loomy folder of the release data>  R_CONFIG=release_temporal_1v5r_trifocal
CHECK FIRST
- Is there a GT data set here? The GT config reads the labels label_dyo_ground_truth; the release data has label_dyo (task T5).
  If GT_DATA does not exist, ask the owner for its folder. Do not use the release data for facts 1, 3a and 4.
- Data set name and version: add --dataset_name NAME, and --overrides "loomy_data_config.local_dataset_version={Usage.TEST: N}"
  if the default version is not on disk. The exact text of a working override is in the first line of a night's chunk log
  (<results folder>/night/chunks/<id>/log.txt).
- Split: use TEST for reading only (TINY_VAL is the small local test split).

P1: FACTS 1 TO 4
1. Fact 1, does delta_t = NaN drop lidar points:
     python -B -m gtdebug_capture.check_lidar_nan --config_name $GT_CONFIG --data_root "$GT_DATA" --split TEST --frames 5 --out "$OUT/f58"
     echo "exit $?"
   From $OUT/f58/report.json take the verdict and the totals: real_points, nan_fraction_per_channel, valid_points_as_is, valid_points_filled.
2. Fact 2, camera start weights: ask the owner for ONE finished GT training job. In its composed config read
     training_config.weight_init_fc1_experiment_or_path and training_config.weight_init_tv_experiment_or_path
   and in its environment, whether AZUREML_DATAREFERENCE_ingest_init is set. Report only "None" or "set", never the value.
   No job available: result "not known", with the name of what is missing. Do not guess from this machine.
3. Fact 3, frame spacing, 200 batches each (a for GT, b for the 1v5r evaluation data):
     python -B tools/validate/gpuval/probes/data_probe.py --json_out "$OUT/gt.json" --run_dir "$OUT/run_gt" \
       --config_name $GT_CONFIG --data_root "$GT_DATA" --split TEST --frames 200 > "$OUT/gt.log" 2>&1
     python -B tools/validate/gpuval/probes/data_probe.py --json_out "$OUT/r.json" --run_dir "$OUT/run_r" \
       --config_name $R_CONFIG --data_root "$R_DATA" --split TEST --frames 200 > "$OUT/r.log" 2>&1
   The two json and log files hold sequence names: they stay in $OUT. Then: python -B "$OUT/spacing.py" "$OUT/gt.json" "$OUT/r.json"
----- file $OUT/spacing.py -----
import json, statistics, sys
from collections import Counter
def summary(dts):
    dts = [d for d in dts if d > 0]                      # 0 = first frame of a sequence or a repeated frame
    if not dts:
        return {"n": 0}
    hist = Counter(round(d * 30) for d in dts)           # in steps of a 30 Hz camera: 14 = 0.467 s, 2 = 0.067 s
    return {"n": len(dts), "median_s": round(statistics.median(dts), 4), "min_s": round(min(dts), 4),
            "max_s": round(max(dts), 4), "steps_of_1_30_s": dict(sorted(hist.items()))}
assert summary([0.0, 0.4667, 0.4667, 0.0667]) == {"n": 3, "median_s": 0.4667, "min_s": 0.0667, "max_s": 0.4667,
                                                   "steps_of_1_30_s": {2: 1, 14: 2}}
for path in sys.argv[1:]:
    doc = json.load(open(path, encoding="utf-8"))
    print(doc.get("ok"), doc.get("frames"), "frames", doc.get("sequences"), "sequences", summary(doc.get("dts") or []))
----- end of spacing.py -----
4. Fact 4, per-point time in the raw lidar files (one sweep of each of 5 sequences, workspace Python, no torch). The first argument
   is the folder that holds the split folders, the second the name of the split FOLDER (test), not of the Usage:
     PYTHONPATH="$PWD/adapters/loomy_direct" .venv/bin/python -B "$OUT/pcd_fields.py" "$GT_DATA" test 5
----- file $OUT/pcd_fields.py -----
import sys
from gtdebug_loomy_direct import dataset as ds
root, split, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
cat = ds.Catalog(ds.SplitLayout.resolve(root, split))
done = 0
for rec in cat.recordings():
    st = cat.stream(rec, ds.LIDAR_STREAM)
    for sample in (cat.samples(st)[:1] if st else []):
        pc = ds.load_points(cat, sample)
        t = pc.columns.get("timestamp") or pc.columns.get("delta_t")
        span = f"span {max(t) - min(t)} (raw units), {len(set(t))} distinct" if t else "NO per-point time"
        print(f"sweep {done}: fields {pc.fields} types {pc.types} points {pc.num_points} time: {span}")
        done += 1
    if done >= n:
        break
----- end of pcd_fields.py -----
   Answer "yes" only if timestamp or delta_t has many distinct values in one sweep (hundreds or more). One value = time of the sweep.

P2: FACTS 5 AND 6 (nothing to run; the reference alone cannot answer them)
5. Ask the owner, or read the label-production job: does label production run the exported ONNX file or the PyTorch model?
   Known from the code: the GT config sets eval_config.eval_onnx_model_file only for the ONNX evaluation step, publish_config has
   trigger_dyo_offline_model_export=True, and fusion_head_params.memory_num_frames is 1 with the note that more breaks ONNX.
   This shows that an export exists, not that production uses it.
6. Ask the owner, or read the label-production configuration: is the backward tracking pass on for the current label version, and which
   stages follow the model (in order)? If only a person says it, write "said by the owner, date".

SELF-CHECKS
- spacing.py checks itself at start: input 0, 0.4667, 0.4667, 0.0667 s gives n 3, median 0.4667, histogram {2: 1, 14: 2}.
- Both probe files have "ok": true and 200 frames. Fewer frames: report the number, do not fill up from another split.
- Report how many sequences the 200 batches came from. With one or two sequences write "seen in N sequences only".

ACCEPTANCE
- Append this table to the section "Log" of worklog/HANDOVER_TARGET.md (that is the only repo file you change):
  | Fact | Check | Result | Evidence line (version, date, frames, sequences) |
  1 lidar points dropped by NaN | 2 camera start weights | 3 frame spacing GT / 1v5r (median, min, max, histogram) |
  4 per-point time in the raw data | 5 ONNX in label production | 6 backward pass and later stages
- Every row is "yes", "no", a number, or "not known: <what is missing>".

DO NOT
- Do not repair the NaN, change a config, fill delta_t, or start a training. Do not print paths or ids of a training job.

STOP AND ASK WHEN
- check_lidar_nan ends with 2, 3 or 5 (points are dropped, or something unexpected): finish the table, then tell the owner first.
- the same command fails twice (send the last 40 log lines without names); a named file, class or option does not exist.
```
