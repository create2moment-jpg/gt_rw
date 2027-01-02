"""The Run Control command table of the reference integration (read by ``launcher`` as ``[provides.data] launch``).

Data only: the scripts in ``commands/`` the form may start, their parameters (``Param`` lists), the config names and
the test-data folder the forms default to, which commands fix their Source, and the names of the validation bundles.
The mechanism that checks and starts them (gates, process runner, form memory) stays in ``launcher.py``.

Contract read by the launcher: ``CATALOG``, ``BY_ID``, ``FIXED_SOURCE``, ``SOURCE_NAMES``, ``VALIDATION_CAPTURES``,
``CAPTURE_PREFERENCE``, ``DATA_SOURCE_SCRIPT``, ``DATA_SOURCE_TAG``, ``PARAM_SETTINGS``, ``VALUE_CHECKS`` (kind ->
check of a value: raises ``ValueError``, returns the cleaned text), ``LIVE_CHOICES`` (field -> the runs it offers) and ``RUN_FACTS``, ``RUN_FACTS_LINE``, ``written_store``, ``results_folder``, ``speeds`` (optional).
"""
from __future__ import annotations

import functools
import importlib.util
import json
import re
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from gtdebug_backend.launcher import PARALLEL_CHOICES, Command, Param
from gtdebug_backend.radar_scans import point_filter as PF

# The bundles a validation (24_validate.sh) writes while it tests the capture tool on a few frames, in words (owner
# 2026-12-05: "don't know what multiple captures mean"): name -> (label, what it is, the tab it opens in). They are
# test bundles of the check, not results; CAPTURE_PREFERENCE picks the one the Open button opens.
VALIDATION_CAPTURES = {
    "cap_detailed": ("Detailed", "detections, tracks and GT with per-query scores and memory: the richest everyday "
                     "capture", "detections"),
    "cap_standard": ("Standard", "detections, tracks and GT per frame (the everyday capture level)", "detections"),
    "r0_standard": ("Standard (recorder baseline)", "standard capture the recorder checks compare against",
                    "detections"),
    "explain_bf16": ("Explain", "why each detection was made (attribution), at the config's precision", "detections"),
    "explain_fp32": ("Explain, fp32", "explain level in full precision, deterministic: the reference of the precision "
                     "check", "detections"),
    "explain_1v5r": ("Explain, 1v5r config", "explain level on the second (1v5r) config, one sequence", "detections"),
    "recorder": ("Flight recorder", "explain level, only the frames around trigger events", "detections"),
    "recorder_1v5r": ("Flight recorder, 1v5r", "recorder on the 1v5r config, without GT", "detections"),
    "recorder_cap": ("Recorder memory test", "full level with a 50 MB ring buffer, one sequence", "detections"),
    "patches": ("Camera patches", "detailed level plus image patches around the detections, 5 frames", "detections"),
    "r1_nomodel": ("Sensor data only", "no model: frames, ego pose and GT", "player"),
    "r5_killed": ("Interrupted on purpose", "stopped with Ctrl-C after 2 frames to test that a broken capture stays "
                  "readable", "detections"),
}
CAPTURE_PREFERENCE = ("cap_detailed", "cap_standard", "r0_standard", "explain_bf16", "explain_fp32", "recorder",
                      "patches")

# The first entry is the default of every form: the online 1v5r trifocal config. The mono 1v5r and the lidar GT
# configs stay selectable.
CONFIGS = ("sparse_detection_temporal_1v5r_loomy_trifocal", "sparse_detection_temporal_1v5r_loomy",
           "sparse_detection_temporal_ground_truth_loomy")

# commands whose script fixes the Source (no Source choice in the form)
FIXED_SOURCE = {"sensors_remote": "remote", "sensors_local": "local", "data_checks": "remote"}
SOURCE_NAMES = {"remote": "Azure (remote)", "local": "Local folder", "mirror": "Mirror", "scene": "Recording (.scene)"}
MAX_SEED = 2 ** 32 - 1
# form parameter -> the Settings key that holds its default
PARAM_SETTINGS = {"EVAL_PARALLEL": "compute.batch", "SENSOR_PARALLEL": "compute.batch", "EVAL_WORKERS": "compute.workers", "VAL_WORKERS": "compute.workers",
                  "SENSOR_WORKERS": "compute.workers", "EVAL_VRAM_PER_CAPTURE_MB": "compute.vram_per_capture_mb",
                  "EVAL_RAM_PER_CAPTURE_MB": "compute.ram_per_capture_mb"}

SPLITS = ("TEST", "VAL", "TRAIN", "TINY_VAL", "TINY_TEST")

def _query_files() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The examples of commands/queries (name, title): the folder is the list, so a file you add shows up here."""
    folder = Path(__file__).resolve().parents[2] / "commands" / "queries"
    names, labels = [""], ["everything (no selection)"]
    for f in sorted(folder.glob("*.sql")):
        title = next((ln.split(":", 1)[1].strip() for ln in f.read_text(encoding="utf-8").splitlines() if ln.startswith("-- title:")), "")
        names.append(f.stem)
        labels.append(f"{f.stem}: {title}" if title else f.stem)
    return tuple(names), tuple(labels)


QUERY_CHOICES, QUERY_LABELS = _query_files()
_P_CONFIG = Param("SENSOR_CONFIG", "Config", "config", CONFIGS[0], choices=CONFIGS,
                  help="model config; decides where Loomy reads from (its definitions.py)", role="config")
_P_RSPLIT = Param("REMOTE_SPLIT", "Split", "split", "TEST", choices=SPLITS, role="split")
_P_LSPLIT = Param("LOCAL_SPLIT", "Split", "split", "TINY_VAL", choices=SPLITS, role="split")
_P_SEQ = Param("SENSOR_SEQUENCES", "Sequences", "sequences", "",
               help="a number (the first N sequences) or comma-separated names; empty = all sequences of the split")
_P_FRAMES = Param("SENSOR_FRAMES", "Frames per sequence", "int", "20")
_P_SURR = Param("SENSOR_SURROUND", "Surround cameras (360)", "bool", "0", advanced=True,
                help="1v5r: also load the 4 surround (TV) cameras and save them as views tv_front / tv_left / tv_right / "
                     "tv_rear (4 more images per frame; a dataset without TV streams gives none and a warning)")
_P_LIDAR = Param("SENSOR_LIDAR", "Load reference lidar", "bool", "0",
                 help="off (default): the lidar is not loaded, which is much faster and has no effect on 1v5r (it has none); "
                      "a ground-truth config's export then has no lidar points and its frame set can differ. On: load and "
                      "store the lidar (up to 460k points per frame)")
_SHUFFLE_CHOICES = ("none", "recording")
_P_SHUF = Param("SENSOR_SHUFFLE", "Loomy shuffle", "choice", "none", choices=_SHUFFLE_CHOICES, advanced=True,
                help="none (default): the config's order. recording: random recordings (Sequences = N gives N random "
                     "recordings of the seed, each in order)")
_P_SEED = Param("SENSOR_SEED", "Loomy seed", "int", "", advanced=True, max_value=MAX_SEED,
                help="whole number: the same seed gives the same selection. Empty = a new seed each time when a shuffle is "
                     "chosen (it is printed and stored in the run's manifest)")
_P_FORCE = Param("FORCE_EXPORT", "Export again (ignore an identical earlier export)", "bool", "")
_P_LROOT = Param("LOCAL_DATA_ROOT", "Local data root", "dir", "",
                 help="optional: replaces the config's local_dataset_basepath", role="data_root")
LABELS = ("auto", "label_dyo", "label_dyo_ground_truth")
LABEL_NAMES = ("Automatic", "Release labels (label_dyo)", "Ground truth labels (label_dyo_ground_truth)")
_TESTDATA = "artifacts/data/dyo_ground_truth_loomy"
_P_TESTDATA = Param("LOCAL_DATA_ROOT", "Test data folder", "dir", _TESTDATA,
                    help="the copy made by 'Prepare local test data'")
_P_TRI = Param("TRIFOCAL_CHECKPOINT_PATH", "Trifocal checkpoint", "file", "", required=True)
_P_GT = Param("GT_CHECKPOINT_PATH", "GT checkpoint", "file", "", required=True)
_P_PY = Param("GTVAL_PYTHON", "Model Python", "python", "", advanced=True,
              help="python of the model environment (torch + reference requirements); empty = the active one")
_P_LOG = Param("RUN_LOG_LEVEL", "Log level", "choice", "debug", choices=("debug", "info"),
               labels=("Debug: also what the evaluator and the facts build say", "Info: only the steps, warnings and errors"),
               help="what is written into the log. The buttons above the log choose what of it is shown")
_P_HB = Param("HEARTBEAT_S", "Heartbeat seconds (0 = off)", "int", "30", advanced=True)
# in sight where a run is long, under the advanced options of the short ones; not where no Python program is measured (tests/profiling/test_form.py)
_P_PROF = Param("RUN_PROFILER", "Run time profiler", "bool", "0", role="profile",
                help="shows where the time goes: which functions work and what they wait for. The report is in the run's report files (list above the log); "
                     "the run gets a little slower")
_P_PROF_ADV = replace(_P_PROF, advanced=True)
_P_PROF_NIGHT = replace(_P_PROF, label="Profiling", kind="choice", default="basic", when="NIGHT_MODE!=tune", choices=("basic", "short", "full"), was=(("0", "basic"), ("1", "full")),
                        labels=("Basic: speed, GPU use, start-up times", "Short: also which code takes the time (2 minutes)", "Full: the whole first part, and the build of the scene facts"),
                        help="every run writes a report for the page Performance; this sets how much is in it. Basic costs no time. Short and Full look into the evaluator during the "
                             "first part of this start; it is a little slower while they look. The predictions stay the same")

_P_VSEQ = Param("VAL_SEQUENCES", "Sequences", "sequences", "1",
                help="per data capture: a number (the first N sequences) or comma-separated names; time grows with "
                     "sequences x frames (the stage time boxes still apply)")
_P_VFRAMES = Param("VAL_FRAMES", "Frames per capture", "int", "20",
                   help="frames of each sequence per capture (from the sequence start); --quick lowers it per stage")
_P_SHA = Param("SPLIT_SHA", "Split SHA(s)", "sha", "",
               help="optional: only recordings of these Loomy split SHAs (split_hash, as in the Loomy browser); "
                    "comma-separated, full SHA or a unique prefix of >= 7 characters; empty = the whole split",
               role="split_sha")
LEVELS = ("explain", "detailed", "standard", "minimal", "full")
_SCENE = "EVAL_DATA=scene"
# the fields of Source = Recording (.scene) of 'Evaluate a checkpoint' (commands/25_eval_capture.sh); the same names are
# read by commands/18_scene_probe.sh. EVAL_SCENE is required for scene: build() checks it (a hidden field is never required).
_SCENE_PARAMS = (
    Param("EVAL_SCENE", "Recording", "file", "", when=_SCENE, browse="scene", role="scene_file",
          help="required: ABSOLUTE path of one .scene file, or of a YAML scene list (scene id -> start_frame_id / "
               "num_frames / every_n_frames); on the model machine"),
    Param("EVAL_SCENE_ROOT", "Recording folder (YAML only)", "dir", "", when=_SCENE, advanced=True,
          help="folder the scene ids of a YAML list are resolved in; empty = the YAML's parent's parent (our default; set it to be explicit)"),
    Param("EVAL_SCENE_START", "First frame (start_frame_id)", "int", "", when=_SCENE, advanced=True,
          help="reader window start; empty = the reader's default (a YAML scene's own value wins)"),
    Param("EVAL_SCENE_EVERY_N", "Every n-th frame", "int", "", when=_SCENE, advanced=True, help="empty = 1"),
    Param("EVAL_SYSCAL", "Syscal JSON", "file", "", when=_SCENE, advanced=True,
          help="camera calibration file; empty = the calibration in the recording"),
    Param("EVAL_ODOM_SOURCE", "Odometry source", "choice", "", when=_SCENE, advanced=True,
          choices=("", "auto", "autobox", "imu_gt_trajectory", "flexray", "getk"),
          labels=("(default)", "auto", "autobox", "imu_gt_trajectory", "flexray", "getk"),
          help="CAS recordings: getk"),
    Param("EVAL_RADAR_SOURCE", "Radar source", "choice", "", when=_SCENE, advanced=True,
          choices=("", "hdf5", "getk"), labels=("(default: hdf5)", "hdf5", "getk"),
          help="hdf5 radar data exists in recordings from 2024-12-03; CAS recordings: getk"),
    Param("EVAL_MOCK_CALSTORAGE", "Mock CalStorage", "bool", "0", when=_SCENE, advanced=True,
          help="calibration from the syscal JSON instead of CalStorage (CAS recordings, with radar source getk)"),
    Param("EVAL_CAMERA_TIMESYNC", "Camera time sync", "bool", "0", when=_SCENE, advanced=True,
          help="correct camera timestamps with the radar PTP sync messages (CAS CL061)"),
    Param("EVAL_CAMERA_CONTEXT", "Camera context", "choice", "", when=_SCENE, advanced=True,
          choices=("", "A", "B", "none"), labels=("(default: A)", "A", "B", "none"),
          help="the reference's camera context of the trifocal cameras"),
    Param("EVAL_RADAR_DEBUG", "Raw radar fields (MI-T-01)", "bool", "1", when=_SCENE, advanced=True,
          help="also store the raw radar fields the model does not use, beside the point cloud (turns on Keep point "
               "clouds; about 1.8 MB per frame); the Sensor Player and the Radar attributes tab show them. A field list "
               "needs the script's EVAL_RADAR_DEBUG=a,b"),
)
_P_SPAR = Param("SENSOR_PARALLEL", "Batch size", "parallel", "auto", choices=PARALLEL_CHOICES,
                help="exports that run side by side, each on its own share of the recordings, merged into one run; "
                     "auto = the config's eval batch size within free RAM / GPU memory and the sequences asked for")
_P_SWORK = Param("SENSOR_WORKERS", "Data workers", "int", "0",
                 help="DataLoader workers (W33): frames are kept in sequence order; try 8 on the A6000 for remote data")
_P_VWORK = Param("VAL_WORKERS", "Data workers", "int", "0",
                 help="DataLoader workers of every capture (W33); 0 and 8 must give identical bundles (S2 equivalence)")
_MODEL = ("model_env",)
_GPU = ("gpu", "model_env", "checkpoint")

CATALOG: tuple[Command, ...] = (
    Command("sensors_remote", "52_sensors_remote_config.sh", "Sensor data, remote", "Sensor data (no checkpoint)",
            "Export real sensor data (cameras, lidar, radar, labels, ego motion) through the config's data pipeline "
            "from the remote dataset (use_local_dataset=False). An identical earlier export is reused.",
            (_P_CONFIG, _P_RSPLIT, _P_SEQ, _P_FRAMES, _P_SHA, _P_LIDAR, _P_SURR, _P_SHUF, _P_SEED, _P_FORCE, _P_SPAR, _P_SWORK, _P_PY, _P_PROF_ADV, _P_HB),
            _MODEL, "minutes", "player",
            daily=True,
            goal="Sensor data of recordings on Azure, without a model, to look at in the Sensor Player",
            keywords="play player view export cameras lidar radar labels azure cloud download"),
    Command("sensors_local", "51_sensors_local_config.sh", "Sensor data, local", "Sensor data (no checkpoint)",
            "The same from the config's local dataset (use_local_dataset=True) or another local root.",
            (_P_CONFIG, _P_LSPLIT, _P_LROOT, _P_SEQ, _P_FRAMES, _P_SHA, _P_LIDAR, _P_SURR, _P_SHUF, _P_SEED, _P_FORCE, _P_SPAR, _P_SWORK, _P_PY,
             _P_PROF_ADV, _P_HB), _MODEL, "minutes", "player",
            daily=True,
            goal="Sensor data of recordings on this machine, without a model, to look at in the Sensor Player",
            keywords="play player view export cameras lidar radar labels disk folder"),
    Command("sensors_stdlib", "50_sensors_local_stdlib.sh", "Sensor data, test data (no torch)",
            "Sensor data (no checkpoint)",
            "Export the reference's local Loomy test data with the stdlib reader; works on any machine.",
            (Param("STDLIB_SPLIT", "Split", "split", "tiny_test", choices=("tiny_test", "test", "val", "train"),
                   help="folder name in the local test data (lower case)"), _P_LROOT,
             Param("STDLIB_LIDAR", "Load reference lidar", "bool", "0",
                   help="off (default): the lidar points are not read (the frames are the same, a frame still needs a lidar "
                        "sample); on: read and store them (slow)"), _P_PROF_ADV, _P_HB), (), "seconds",
            "player",
            goal="The small test data as a run to look at in the Sensor Player, on any machine",
            keywords="play player view export example sample demo"),
    Command("mirror_split", "16_mirror_split.sh", "Mirror a split locally", "Sensor data (no checkpoint)",
            "Copy a remote split, or only its split SHAs, to a local folder once (catalog + raw data, Loomy's own "
            "downloader); later runs read it with Data = mirror. Without 'Download' it is a dry run that shows what "
            "would be copied. W33 step 4: verify the first run on the A6000.",
            (Param("MIRROR_CONFIG", "Config", "config", CONFIGS[0], choices=CONFIGS, role="config"), _P_RSPLIT, _P_SHA,
             Param("MIRROR_RUN", "Download (else dry run)", "bool", "0"),
             Param("MIRROR_ALL", "Whole split (no split SHA; can be terabytes)", "bool", "0", advanced=True),
             Param("MIRROR_ROOT", "Mirror root folder", "path", "", advanced=True,
                   help="default artifacts/data_mirror (git-ignored); a fast local NVMe disk is the point"),
             _P_PY, _P_PROF_ADV, _P_HB), _MODEL, "minutes to hours",
            goal="A copy of a remote split on this machine, so later runs read it from disk",
            keywords="download copy azure offline cache data"),
    Command("data_checks", "53_data_checks_remote.sh", "Data checks, remote", "Sensor data (no checkpoint)",
            "Validator stages S0 + S1: environment, Loomy data, frame spacing, ego motion, label cap.",
            (_P_CONFIG, _P_RSPLIT, _P_SHA, _P_PY, _P_PROF_ADV, _P_HB), _MODEL, "minutes",
            goal="A check that the remote data can be read and is consistent",
            keywords="test verify azure data environment labels ego motion"),
    Command("metrics", "62_metrics.sh", "Metrics of a selection (sensor state)", "Sensor data (no checkpoint)",
            "Precision, recall, F1, false boxes and AP of the objects and boxes a plain SQL query selects (my lane on the "
            "highway, near a roundabout, trucks beside us ...), from a sensor state store: no GPU, no model. Choose an example "
            "of commands/queries (your own .sql files in that folder are listed too), the match distance and the score limit; "
            "'Show how the match distance changes the numbers' prints the table over 0.5, 1, 2 and 4 m. Two runs are compared "
            "(B minus A) when Run B is given. The store needs a dataset version, a run and a match set "
            "(python -m sensor_state build / add-run / match).",
            (Param("SENSOR_STATE_STORE", "Sensor state store", "dir", "", required=True,
                   help="the folder the build wrote (also SENSOR_STATE_STORE in env.local.sh)"),
             Param("METRICS_QUERY", "Query", "choice", "", choices=QUERY_CHOICES, labels=QUERY_LABELS,
                   help="an example of commands/queries (a plain SQL file with a title and a purpose); empty = everything"),
             Param("METRICS_DISTANCE", "Match distance (m)", "choice", "2", choices=("0.5", "1", "2", "4"),
                   help="how close a box must be to its object to count as found"),
             Param("METRICS_SCORE", "Score limit", "choice", "", choices=("", "0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9"),
                   labels=("the release rule of the match set", "0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9"),
                   help="empty = the release score of the rule; a score under the lowest the run stored is refused"),
             Param("METRICS_RELAX", "Show how the match distance changes the numbers", "bool", "0"),
             Param("METRICS_BY", "Split by", "choice", "", choices=("", "class", "distance", "recording"),
                   labels=("no split", "class", "distance band", "recording")),
             Param("METRICS_LIST", "List the objects behind a number", "choice", "", choices=("", "misses", "false", "hits", "edge"),
                   labels=("no list", "missed objects", "false boxes", "found objects", "found, but across the edge of the selection")),
             Param("METRICS_RUN", "Run (A)", "name", "", help="run name or id; empty = the newest match set"),
             Param("METRICS_RUN_B", "Run B (compare)", "name", "", advanced=True, help="a second run: the answer is the comparison, B minus A"),
             Param("METRICS_ANY_CLASS", "Any class counts as found", "bool", "0", advanced=True), _P_PY, _P_PROF_ADV, _P_HB),
            (), "seconds",
            goal="Precision, recall and false boxes for the objects you choose, from stored results, no model run",
            keywords="precision recall f1 ap score numbers sql query compare statistics"),
    Command("scene_facts", "64_scene_facts.sh", "Build scene facts (no model)", "Sensor data (no checkpoint)",
            "Builds the scene facts of your original data into a results store: per sequence, frame and object, with labels (road "
            "type, motion, path, radar, lidar and camera facts). They depend on the data only: no checkpoint, no GPU, no torch. "
            "Check reads the data and prints the plan and what is already in the store, and writes nothing. Try builds a few "
            "sequences into <folder>_rehearsal and prints size, time and the share of unknown values. Build does all (or the first "
            "N); starting it again continues and computes only what is missing, and stopping it is safe. A later model run "
            "(Overnight) finds these facts and does not compute them again. Until the sensor set of a model is chosen when asking, "
            "'the camera sees it' means the front camera.",
            (Param("FACTS_MODE", "What to do", "choice", "check", role="mode", choices=("check", "try", "build"),
                   labels=("Check (writes nothing)", "Try (a few sequences)", "Build (all sequences)"),
                   help="start with Check, then Try, then Build"),
             Param("FACTS_DATA", "Original data folder", "dir", "", required=True, role="data_root",
                   help="the local Loomy folder (the one with the split folders, or one split folder); read only"),
             Param("FACTS_STORE", "Results store folder", "path", "", required=True, browse="dirs", role="store",
                   help="a new folder, or the one of an earlier build (it then continues); Try uses <folder>_rehearsal"),
             Param("FACTS_SPLIT", "Split", "split", "TEST", choices=SPLITS, role="split"),
             Param("FACTS_SEQUENCES", "Number of sequences", "int", "",
                   help="build only the first N sequences; empty = all of the split (Try: 3)"),
             Param("FACTS_WORKERS", "Workers", "parallel", "auto", choices=PARALLEL_CHOICES, advanced=True,
                   help="processes that compute sequences side by side; auto = the cores and the free memory"),
             Param("FACTS_GROUPS", "Fact groups", "names", "", advanced=True,
                   help="empty = all (the default). Names with commas, e.g. object_radar,object_lidar. A store without all groups "
                        "must be completed later: run again with this field empty"),
             Param("FACTS_LABELS", "Labels", "choice", "auto", choices=LABELS, labels=LABEL_NAMES,
                   help="which labels count as the truth. Automatic takes what the dataset has (the log says which); with both, the ground truth labels"),
             Param("FACTS_DATASET_NAME", "Dataset name", "name", "dyo_ground_truth", advanced=True),
             Param("FACTS_DATASET_VERSION", "Dataset version (a number)", "int", "14", advanced=True), _P_LOG, _P_PY, _P_PROF, _P_HB),
            (), "minutes to days",
            daily=True,
            goal="Facts of every object from your data, no model",
            keywords="build store sensor state road motion path radar lidar camera visibility objects database"),
    Command("dataset_check", "66_dataset_check.sh", "Check the dataset", "Sensor data (no checkpoint)",
            "Runs one check of the data itself over a few or all recordings and writes a report without recording names: no checkpoint, no GPU. "
            "'Lidar point time' measures whether the points and the labels of moving objects belong to the same moment. 'Counts' shows "
            "labels lost at the box limit, unknown classes, gaps in time and labels without lidar points. The dataset is only "
            "read. Starting it again continues; stopping it is safe. What each check means and decides: docs/dataset_checks/README.md.",
            (Param("DCHECK_MODE", "What to do", "choice", "try", role="mode", choices=("try", "run"),
                   labels=("Try (5 recordings, with a time estimate)", "Run (all, or the number below)")),
             Param("DCHECK_NAME", "Check", "choice", "lidar_clock", choices=("lidar_turn", "label_quality", "lidar_clock", "basic_counts"), labels=("Lidar, labels and our position in turns", "Labels that contradict themselves", "Lidar point time of moving objects", "Counts: lost labels, gaps, empty boxes")),
             Param("DCHECK_DATA", "Original data folder", "dir", "", required=True, role="data_root",
                   help="the local Loomy folder (the one with the split folders); read only"),
             Param("DCHECK_OUT", "Report folder", "path", "", required=True, browse="dirs",
                   help="a folder outside the dataset; the same folder again = continue"),
             Param("DCHECK_SPLIT", "Split", "choice", "TRAIN", choices=("TRAIN", "VAL"), help="never the test split: a check can lead to design choices"),
             Param("DCHECK_LABELS", "Recordings with", "choice", "all", choices=("manual", "auto", "all"),
                   labels=("manual labels", "automatic labels", "both (reported apart)")),
             Param("DCHECK_RECORDINGS", "Number of recordings", "int", "", help="empty = all; else so many of each kind of label, spread over the list. 1000 is a good first run. 'Data quality: what would we lose?' needs all"),
             Param("DCHECK_WORKERS", "Workers", "parallel", "auto", choices=PARALLEL_CHOICES, advanced=True,
                   help="recordings computed side by side; auto = by cores and free memory"),
             Param("DCHECK_LABEL_STREAM", "Labels", "choice", "label_dyo_ground_truth", choices=("label_dyo_ground_truth", "label_dyo"), advanced=True),
             Param("DCHECK_DATASET_NAME", "Dataset name", "name", "dyo_ground_truth", advanced=True),
             Param("DCHECK_DATASET_VERSION", "Dataset version (a number)", "int", "", advanced=True, help="empty = what the GT training reads: TRAIN 13, VAL 14"), _P_PY, _P_PROF, _P_HB),
            (), "minutes to hours",
            goal="Is something wrong in the data itself, and how much?",
            keywords="lidar time sync clock moving objects dataset quality labels impact"),
    Command("data_quality", "68_data_quality.sh", "Data quality: what would we lose?", "Sensor data (no checkpoint)",
            "Takes a finished run of the check 'Labels that contradict themselves' and shows whether the faults pile up in a few splits (pieces of a drive) or are spread evenly, and what a "
            "limit would leave out at night, in rain and by road type. Only the CPU works, nothing is measured again, and the dataset is only read. Without a policy file nothing is left "
            "out. The result stands on the page GT quality > Training data.",
            (Param("DQ_RESULTS", "Finished label check", "choice", "", required=True, choices=("",),
                   labels=("None yet. Start 'Check the dataset' with the check 'Labels that contradict themselves', 'Run', both kinds of labels and no number of recordings",),
                   help="the newest finished run is chosen. Only runs over both kinds of labels and all recordings are offered: a Try or a selection cannot say what would be lost"),
             Param("DQ_POLICY", "Policy file", "file", "", browse="policy",
                   help="empty = report only, nothing is left out. A policy is a small text file with your limits; how to write one: Docs > features > GT quality"),
             Param("DQ_DATA", "Original data folder", "dir", "", advanced=True, role="data_root", help="only needed when the dataset has moved. Empty = the folder the check has read"),
             Param("DQ_DATASET_NAME", "Dataset name", "name", "", advanced=True, help="empty = the one the check has read; another one is refused"),
             Param("DQ_DATASET_VERSION", "Dataset version (a number)", "int", "", advanced=True, help="empty = the one the check has read; another one is refused"),
             _P_PY, _P_PROF_ADV, _P_HB),
            (), "a few minutes",
            goal="Would leaving out bad training data help, and what would we lose?",
            keywords="split quality policy limit filter leave out select list training faults spread worst labels"),
    Command("record_training", "72_record_training.sh", "Record a short training", "Training",
            "Trains the model of the project for a short time and records what the detection head does while it learns: who wins the labels, "
            "how far the weights move, denoising, sensors, start points. The project is not changed, only the split TRAIN is read and nothing is "
            "sent anywhere. Begin with the smoke test: it says in sentences what works. Result: the tab Head in training.",
            (Param("TRAIN_MODE", "What to do", "choice", "smoke", role="mode", choices=("smoke", "finetune", "night"),
                   labels=("Smoke test (20 steps: does everything work?)", "Short fine-tune (1000 steps from a checkpoint)", "One night")),
             Param("TRAIN_CONFIG", "Config", "config", CONFIGS[0], choices=CONFIGS, role="config",
                   help="which model to train; for the ground-truth model pick its config here"),
             Param("TRAIN_CHECKPOINT", "Start from checkpoint", "file", "", role="checkpoint", labels=("None: new weights",),
                   help="needed for the short fine-tune. Empty = new weights; encoders as the config loads them"),
             Param("TRAIN_DATA", "Dataset folder", "dir", "", role="data_root", help="local Loomy folder with the split TRAIN, read only; empty = where the config reads from"),
             Param("TRAIN_HOURS", "Hours", "name", "8", when="TRAIN_MODE=night", help="the training ends by itself after this time"),
             Param("TRAIN_STEPS", "Steps", "int", "", when="TRAIN_MODE!=smoke", help="empty = 1000 for the fine-tune, no limit for the night"),
             Param("TRAIN_NAME", "Name", "name", "", help="empty = date and kind"),
             Param("TRAIN_BATCH", "Batch size", "int", "", advanced=True, min_value=1, help="empty = the config's. Smaller when the GPU memory is not enough"),
             Param("TRAIN_WORKERS", "Data workers", "int", "", advanced=True, help="empty = the config's"),
             Param("TRAIN_LR", "Learning rate", "name", "", advanced=True,
                   help="empty = the config's. Its plan is made for the full training: a short run stays in the warm-up"),
             Param("TRAIN_EVERY", "Look at one batch every ... steps", "int", "", advanced=True, min_value=1, help="empty = 5, 23 or 53 by kind"),
             Param("TRAIN_SAVE_STEPS", "Checkpoints at steps", "sequences", "", advanced=True, help="numbers with commas; empty = 0, 100, 300, 1000 and so on. The end is always kept"),
             Param("TRAIN_DATASET_NAME", "Dataset name", "name", "", advanced=True, help="with a dataset folder; empty = the config's"),
             Param("TRAIN_DATASET_VERSIONS", "Dataset versions", "sequences", "", advanced=True, help="with a dataset folder: TRAIN and VAL, e.g. 13,14; empty = the config's"),
             Param("TRAIN_SEED", "Random seed", "int", "", advanced=True, help="fixes the start weights and the order of the data; empty = the config's"),
             Param("TRAIN_LEDGER", "Write down every batch", "bool", "1", advanced=True, help="start check, recordings and losses per frame of every batch"),
             Param("TRAIN_DRY_RUN", "Only show the command", "bool", "", advanced=True), _P_PY, _P_HB),
            ("gpu", "model_env"), "minutes to one night",
            goal="See what the detection head does while it learns",
            keywords="train training record recorder head transformer debug statistics gradient denoising attention checkpoint fine-tune epoch smoke"),
    Command("fix_classes", "55_fix_bundle_classes.sh", "Repair GT classes of a run", "Sensor data (no checkpoint)",
            "Repairs class ids in an already exported run or capture (the '422 schema_error gt[i].cls' or "
            "'detections[i].cls: expected integer in [0, n)' message): subclass ids get class names.",
            (Param("ARG:1", "Run", "run", "", required=True, help="exported run (folder in artifacts/runs)"), _P_HB),
            (), "seconds", "player",
            goal="An exported run with wrong class ids repaired, so that it opens again",
            keywords="fix repair labels schema error 422 class"),
    Command("bundle_check", "56_bundle_check.sh", "Check bundle schema", "Sensor data (no checkpoint)",
            "Checks every frame of capture bundles with the workbench's schema rules (the 'SchemaError' message, "
            "validation S2 open_cap_*): one line per broken rule with frame count and an example. Empty = the "
            "captures of the newest validation. The run folder keeps bundle_check.json and the start of the first "
            "failing frame.",
            (Param("ARG:1", "Bundle or validation folder", "run", "",
                   help="folder in artifacts/runs: a bundle, or a validation work folder (gpuval_...: all its "
                        "captures); empty = the newest validation"), _P_PROF_ADV, _P_HB),
            (), "seconds",
            goal="A list of the frames of a run that break the file rules, with the reason",
            keywords="check schema error broken invalid frames verify"),
    Command("aeb_report", "57_aeb_report.sh", "AEB simulation report (surrogate)", "Sensor data (no checkpoint)",
            "Simulates an AEB function on the model's predictions of an exported run and reports whether it activates "
            "and why, WITHOUT ground truth (a raw recording or a run without labels). The simulator is a SURROGATE, "
            "not the production AEB (labelled so in every output). For a normal labelling drive choose Expectation = "
            "none: every activation is then a false activation, traced to the responsible prediction (evidence card, "
            "triage category, counterfactuals, minimal suppressor). Reads the run, writes "
            "artifacts/aeb/<run>/<profile>_<key>/ (report.md, report.json, events.csv). With a Folder of runs it screens all of "
            "them at once (false activations per hour / km, review queue). Also in the AEB tab of the workbench.",
            (Param("ARG:1", "Run", "run", "", help="exported run (folder in artifacts/runs); empty with a Folder = "
                                                   "screening of every run in the folder"),
             Param("AEB_FOLDER", "Folder of runs (screening)", "dir", "",
                   help="screen every run in this folder: one aggregate (hours, km, false activations per hour / km with an "
                        "interval, cause breakdown, review queue as CSV and as a workbench session) in "
                        "artifacts/aeb/_screen/; the Run field is then optional"),
             Param("AEB_PROFILE", "Profile", "choice", "default", choices=("default", "gated", "evaluator_corridor"),
                   labels=("default (gates observed)", "gated (plausibility gates enforced)",
                           "evaluator corridor (3.75 m, 45 deg)"),
                   help="config/aeb/<profile>.toml; all thresholds are provisional"),
             Param("AEB_EXPECT", "Expectation", "choice", "", choices=("", "none", "unknown"),
                   labels=("unknown (just report)", "none (known-negative drive: every activation is false)",
                           "unknown (explicit)"),
                   help="what the sequences are expected to do; a per-sequence sidecar CSV is a terminal option "
                        "(AEB_SIDECAR in features/aeb_simulator.md)"),
             Param("AEB_SANITY_CLIPS", "Sanity clips of sequences without activation", "bool", "0",
                   help="sanity check, off by default (one run, not a folder): also a clip (BEV, TTC / stage plot, camera where "
                        "the capture kept images) of every sequence the surrogate did NOT activate on, around its lowest TTC, in "
                        "artifacts/aeb/clips/<run>/<profile key>_sanity_<sequence>/clip.html"), _P_PROF_ADV, _P_HB),
            (), "seconds to minutes",
            goal="When and why a simulated emergency brake would react to the model's boxes of a run",
            keywords="aeb emergency brake braking activation false report simulation"),
    Command("aeb_overnight", "58_aeb_overnight.sh", "AEB overnight screening (surrogate)", "Model evaluation (checkpoint)",
            "Overnight: captures a LIST of recordings (raw recordings at 15 Hz are the primary source; Loomy 2 Hz runs are flagged coarse) (a folder of .scene files, a .scene file, a YAML scene list or a text list "
            "with Loomy runs) with the AEB flight-recorder trigger, runs the AEB SURROGATE report on each, builds a short review "
            "clip (camera, boxes, ego path, signals) per activation and collects the events in the review store. Resumable "
            "(finished recordings are skipped on a second start); one failing recording never stops the others; the run time is "
            "estimated up front. Morning: workbench, tab AEB, view Review (events across nights, play a clip, set a verdict) and "
            "the batch report artifacts/aeb/batches/<batch>/batch.html. The simulator is not the production AEB.",
            (Param("ARG:1", "Recordings (list)", "path", "", required=True,
                   help="folder of .scene files, one .scene file, a YAML scene list, or a text file with one entry per line "
                        "(a path, or env:EVAL_DATA=local,EVAL_SPLIT=TEST,EVAL_SEQUENCES=5,name=<label> for a Loomy run); on the model machine"),
             Param("EVAL_CHECKPOINT_PATH", "Checkpoint", "file", "", role="checkpoint",
                   help="empty = TRIFOCAL_CHECKPOINT_PATH from env.local.sh"),
             Param("AEB_BATCH", "Batch name", "name", "", help="empty = night_<date>; the same name resumes a night"),
             Param("AEB_EXPECT", "Expectation", "choice", "none", choices=("none", "unknown"),
                   labels=("none (normal drive: every activation is a false-activation candidate)", "unknown (just report)")),
             Param("AEB_PROFILE", "Profile", "choice", "default", choices=("default", "gated", "evaluator_corridor"),
                   labels=("default (gates observed)", "gated (plausibility gates enforced)", "evaluator corridor (3.75 m, 45 deg)")),
             Param("AEB_STAGE", "Camera window opens at", "choice", "fcw", choices=("fcw", "partial", "full"),
                   labels=("fcw (wide net)", "partial", "full"), help="the lowest stage that keeps the camera images around it"),
             Param("AEB_PRE_S", "Seconds before", "choice", "4.0", choices=("2.0", "4.0", "6.0", "8.0")),
             Param("AEB_POST_S", "Seconds after", "choice", "1.5", choices=("1.0", "1.5", "2.0", "3.0")),
             Param("AEB_FRAMES", "Max frames per recording", "int", "3000", help="also the basis of the run-time estimate"),
             Param("AEB_TIMEOUT_MIN", "Time limit per recording (min)", "int", "", advanced=True,
                   help="empty = 3 x the estimate of a recording, at least 30 minutes; 0 = no limit; the whole process tree is killed"),
             Param("AEB_REDO", "Redo finished recordings", "bool", "0", advanced=True),
             Param("AEB_DRY_RUN", "Only list and estimate", "bool", "0", help="runs nothing, prints the recordings and the estimated run time"),
             _P_PROF, _P_HB),
            ("gpu", "model_env", "checkpoint"), "hours",
            goal="Many recordings screened for simulated emergency brake events, with clips to review",
            keywords="aeb emergency brake braking night screening clips batch review"),
    Command("eval_capture", "25_eval_capture.sh", "Evaluate a checkpoint", "Model evaluation (checkpoint)",
            "Run the model with a checkpoint on chosen sequences / frames / split SHAs and open the result in the "
            "workbench (Detections, FP / FN Investigation, FP Backtrace, Sparse Internals, ...). One capture, no "
            "validation stages. Level explain records everything the FP Backtrace needs.",
            (Param("EVAL_CONFIG", "Config", "config", CONFIGS[0], choices=CONFIGS, role="config",
                   help="ground-truth configs default to GT_CHECKPOINT_PATH, others to TRIFOCAL_CHECKPOINT_PATH"),
             Param("EVAL_CHECKPOINT_PATH", "Checkpoint", "file", "", role="checkpoint",
                   help="empty = TRIFOCAL_CHECKPOINT_PATH / GT_CHECKPOINT_PATH from env.local.sh, by config"),
             Param("EVAL_DATA", "Source", "choice", "remote", choices=("remote", "local", "mirror", "scene"), role="source",
                   labels=("Azure (remote)", "Local folder", "Mirror (downloaded copy)", "Recording (.scene)"),
                   help="remote = the config's dataset_basepath; local = its local_dataset_basepath (or Local data "
                        "root); mirror = the local copy made by 'Mirror a split locally' (same config / split / "
                        "split SHA); scene = a raw .scene recording read by the reference's sequence reader, no "
                        "Loomy dataset and no ground truth (ground-truth views and the matching / FP / FN numbers "
                        "are then unavailable)"),
             *_SCENE_PARAMS,
             Param("EVAL_SPLIT", "Split", "split", "TEST", choices=SPLITS, role="split", help="local test data: TINY_VAL",
                   when="EVAL_DATA!=scene"),
             Param("EVAL_SEQUENCES", "Sequences", "sequences", "1",
                   help="a number (the first N sequences) or comma-separated names; with Recording: 1 = the first "
                        "scene, empty = every scene of a YAML list, or scene ids"),
             Param("EVAL_FRAMES", "Frames per sequence", "int", "20", minus_one=True,
                   help="-1 = all frames (no limit per sequence): every selected sequence is read to its end, then the "
                        "run stops; bigger and slower, so try a number first; needs data workers 0"),
             replace(_P_SHA, when="EVAL_DATA!=scene"),
             Param("EVAL_LEVEL", "Capture level", "choice", "explain", choices=LEVELS,
                   help="explain: everything the FP Backtrace and Sparse Internals need; detailed / standard: "
                        "smaller and faster"),
             Param("EVAL_WORKERS", "Data workers", "int", "0",
                   help="DataLoader workers (W33): frames are kept in sequence order; try 8 on the A6000 for remote "
                        "data (the timing lines in the log show whether the GPU waits for data)"),
             Param("EVAL_PARALLEL", "Batch size", "parallel", "auto", choices=PARALLEL_CHOICES,
                   help="sequences at once. Levels minimal to full run them in one model forward, one sequence per "
                        "batch slot, as the reference evaluates. Explain, patches and head inputs need one frame per "
                        "forward: they run that many captures side by side instead, merged into one run. auto = the "
                        "config's eval batch_size_val (8 for these configs), never more than the sequences asked "
                        "for; 1 = one frame per forward"),
             Param("EVAL_BATCH_MODE", "How to batch", "choice", "auto", choices=("auto", "model", "processes"),
                   advanced=True, labels=("Model batch when the level allows it", "Model batch only",
                                          "Captures side by side"),
                   help="auto = the model batch for minimal..full, captures side by side for explain; for comparing "
                        "the two ways"),
             Param("EVAL_HEAD_INPUTS", "Save head inputs (for head-only re-runs)", "bool", "0",
                   help="also save the fusion-head inputs of every frame, so 'Head-only re-run' can replay only the "
                        "head with changed settings (minutes instead of a full run). Large: several MB per frame"),
             Param("EVAL_RADAR_FRAMES", "Radar scans per sensor", "choice", "",
                   choices=("", *(str(n) for n in range(1, 13))),
                   labels=("model default (6)", *(str(n) for n in range(1, 13))),
                   help="how many of the newest radar scans per sensor the model's voxelizer keeps (set in process, the "
                        "reference is not changed). 6 = training. More than 6 is outside training; fewer is a sensitivity "
                        "probe; more than the scans left after the latency cut changes nothing. The run is a what-if, "
                        "recorded in the manifest; a head-only re-run cannot change it. The data loader's 0.6 s window "
                        "holds about 12 scans per sensor, so 12 is the most that can arrive"),
             Param("EVAL_RADAR_FILTER", "Radar point filter (experimental)", "radar_filter", "",
                   choices=tuple(PF.PRESETS),   # offered as suggestions; any rule text is accepted
                   help="drop radar points before the model sees them, e.g. 'is_static == 1 & z < -0.3 ; rcs < -20' "
                        "(conditions joined by &, rules by ;, a point is dropped when any rule matches). " + PF.help_text()
                        + " Empty = off. The run is a what-if; the Sensor Player then shows the dropped points as not "
                        "used by the model. A head-only re-run cannot change it"),
             Param("EVAL_IDLE_STOP_BATCHES", "Idle stop (batches)", "int", "", advanced=True,
                   help="stop reading data after this many batches in a row without a kept frame, once every selected "
                        "recording was read and none is running (empty = 64, 0 = off). Ends a run whose selected "
                        "recording is shorter than the frames asked for, instead of reading the rest of the split"),
             Param("EVAL_REFERENCE_METRICS", "Reference evaluator (nuScenes metrics)", "bool", "0", advanced=True,
                   when="EVAL_DATA!=scene",
                   help="also run the task's own DetectionMetric on the captured frames (mAP / NDS per class and per FOV "
                        "sector); the Overview shows them as 'reference evaluator' next to the workbench's own numbers. "
                        "Needs ground truth; runs one capture at a time (no parallel split); a recording has no labels"),
             Param("EVAL_VRAM_PER_CAPTURE_MB", "GPU memory per capture (MB, for auto)", "int", "", advanced=True,
                   help="empty = 3000; lower it to run more captures at once"),
             Param("EVAL_RAM_PER_CAPTURE_MB", "RAM per capture (MB, for auto)", "int", "", advanced=True,
                   help="empty = 6000"),
             Param("EVAL_POINTS", "Keep point clouds", "bool", "0",
                   help="also store the lidar / radar points of every frame: the Sensor Player then shows queries "
                        "and detections on the real points (bundle grows by the clouds)"),
             Param("EVAL_SURROUND", "Surround cameras (360)", "bool", "0", when="EVAL_DATA!=scene",
                   help="1v5r: also save the 4 surround (TV) cameras as views next to FC1 (Detections tab: layout "
                        "'surround'). Display only: the model input is unchanged and the kept frames are those of a run "
                        "without it. 4 more images per frame (use few frames first); a dataset without TV streams gives "
                        "none and a warning"),
             Param("EVAL_SHUFFLE", "Shuffle recordings (variety)", "choice", "none", choices=_SHUFFLE_CHOICES,
                   labels=("none: the same recordings every time (default)", "recording: random recordings of the seed"),
                   help="none (default): the config's / scene list's order, so a recompute repeats the same scenes. recording: "
                        "random recordings (Sequences = N gives N random recordings of the seed, each read in order). Loomy data "
                        "and .scene YAML lists; one .scene file has nothing to shuffle"),
             Param("EVAL_SEED", "Seed", "int", "", max_value=MAX_SEED,
                   help="whole number: the same seed gives the same recordings again. Empty with a shuffle = a new seed each "
                        "time (printed, stored in the run's manifest)"),
             Param("EVAL_AEB_REPORT", "AEB report after the capture", "bool", "1",
                   help="on (default): after a successful capture print the surrogate AEB report of the run (no GPU, "
                        "about 11 s per 60 frames, stopped after 5 minutes; written to artifacts/aeb/, never into the run; a failure never fails the eval; skipped "
                        "without detections or ego motion). Not the review clips (EVAL_AEB_CLIPS)"),
             Param("EVAL_PATCHES", "Feature patches", "bool", "0",
                   help="camera crops, lidar / radar windows and feature-map patches at the sample points of the "
                        "selected slots (FP Backtrace 'What it saw', Sampling Microscope)"),
             Param("EVAL_MAX_LIDAR_POINTS", "Max lidar points per frame", "int", "120000", advanced=True,
                   help="with Keep point clouds: stride-subsample lidar to at most this many points (0 = all)"),
             Param("LOCAL_DATA_ROOT", "Local data root", "dir", "", advanced=True, role="data_root",
                   help="with Data = local: replaces the config's local_dataset_basepath"),
             _P_PY, _P_PROF, _P_HB), _GPU, "minutes", "detections",
            daily=True,
            goal="Recompute: run a model on your data and look at the result",
            keywords="recompute run model inference checkpoint predictions detections explain capture evaluate"),
    Command("overnight", "63_overnight.sh", "Overnight: facts, model, matches, tables", "Model evaluation (checkpoint)",
            "One job for a local Loomy test set: facts of every recording (CPU), the model's predictions chunk by chunk (GPU), "
            "run import, matching, compact store and Parquet tables for analysis. Choose Rehearse first (a few recordings, "
            "10-15 minutes, prints the settings the evaluator resolved and the peak GPU memory), then Night. Tune finds the fastest settings for this machine. Starting it again "
            "continues; finished chunks are not repeated. Guide: docs/runbooks/OVERNIGHT_A6000.md.",
            (Param("NIGHT_MODE", "What to do", "choice", "rehearse", role="mode", choices=("rehearse", "night", "tune", "check"),
                   labels=("Rehearse (a few recordings, own folders)", "Night (all recordings)", "Tune: find the fastest settings for this machine", "Only the checks and the estimate"),
                   help="Tune tries speed settings on a few recordings, each result decides what is tried next. It says what holds the evaluation up (disk, processor, GPU) and saves the best batch and number of loader processes: "
                        "every new night uses them while these are on Automatic. At the end it looks inside the evaluator: the page Performance shows which code takes the time. It never changes the model or its thresholds. 40 to 90 minutes, nothing to fill in but data, config and checkpoint"),
             Param("NIGHT_DATA", "Dataset folder", "dir", "", required=True, role="data_root",
                   help="the local Loomy folder (read only)"),
             Param("NIGHT_STORE", "Results folder", "path", "", required=True, when="NIGHT_MODE!=tune", browse="dirs", role="store",
                   help="Every run makes a folder in it, named by date and time; delete that folder to delete the run. The scene facts are computed once, in its folder scene_facts, "
                        "and shared by all runs. Is it the store of your scene facts: they are used, and the runs go to <folder>_results. The rehearsal uses <folder>_rehearsal"),
             Param("NIGHT_RUNS", "Earlier runs", "choice", "resume", when="NIGHT_MODE!=tune", role="runs", choices=("resume", "new"),
                   labels=("Go on with a stopped run of the same settings", "Start from the beginning"),
                   help="Go on: the newest run that was not finished, when model, data and options are the same; else a new folder. From the beginning: always a new folder, everything is evaluated "
                        "again. The scene facts stay in both cases"),
             Param("NIGHT_BASE", "Sensor state, read-only", "dir", "", when="NIGHT_MODE!=tune",
                   help="the store of a finished 'Build scene facts'. It is only read. Empty = the facts belong to the results folder and are computed there when they are missing"),
             Param("NIGHT_CONFIG", "Config", "config", CONFIGS[0], choices=CONFIGS, role="config"),
             Param("NIGHT_RUN_NAME", "Run name", "name", "night", when="NIGHT_MODE!=tune", role="run_name",
                   help="the type of the run (rehearse or nightly), the name of the config, and your addition when you give one. The results carry it: in the player, in comparisons and in the tables"),
             Param("NIGHT_SPLIT", "Split", "split", "TEST", choices=SPLITS, role="split"),
             Param("NIGHT_CHECKPOINT", "Checkpoint", "file", "", role="checkpoint",
                   help="empty = TRIFOCAL_CHECKPOINT_PATH / GT_CHECKPOINT_PATH from env.local.sh, by config"),
             Param("NIGHT_TRAINING_RUN", "Training run id", "training_run", "", role="training_run",
                   help="the training the checkpoint is from (Azure ML job name). It is noted with the results. Empty = a file of your own, below"),
             Param("NIGHT_BATCH", "Batch (recordings at once)", "parallel", "auto", choices=PARALLEL_CHOICES,
                   help="auto = the best that Tune found for this machine, config and dataset; without a tuning 8. A night that goes on keeps the batch it began with; another number starts a new one"),
             Param("NIGHT_CHUNK", "Recordings per evaluator run", "choice", "auto", choices=("auto", "10", "25", "50", "100", "200"), when="NIGHT_MODE!=tune",
                   labels=("Automatic: 100, a night that goes on keeps its number", "10", "25", "50", "100", "200"),
                   help="each run starts the evaluator again (1 to 2 minutes), so more recordings per run are faster; a crash costs up to that many. Another number than a stopped night has starts a new one. "
                        "Rounded to a multiple of the batch"),
             Param("NIGHT_LABELS", "Labels", "choice", "auto", choices=LABELS, labels=LABEL_NAMES,
                   help="which labels count as the truth. Automatic takes what the dataset has (the log says which); with both, the ground truth labels"),
             Param("NIGHT_DATASET_NAME", "Dataset name", "name", "dyo_ground_truth",
                   help="as in the dataset folder: <name>_<split>_v<version>, e.g. release_multitask"),
             Param("NIGHT_DATASET_VERSION", "Dataset version (a number)", "int", "14"),
             Param("NIGHT_EVAL_RANGE", "Evaluation range (m)", "int", "", advanced=True, when="NIGHT_MODE!=tune", min_value=1, max_value=1000,
                   help="how far away labels and boxes count. Empty = as the evaluator's own settings say (the check and the log show it). Only when it is unknown: fill it in; "
                        "on a finished night, starting again then only matches again, without the GPU"),
             Param("NIGHT_TUNE_MINUTES", "Longest time (minutes)", "int", "90", when="NIGHT_MODE=tune", min_value=1,
                   help="for all trials together. When it gets short, the less important trials are left out and named. 40 is enough for the most important ones"),
             Param("NIGHT_TUNE_LOOK", "Profiling", "choice", "1", when="NIGHT_MODE=tune", role="profile", choices=("1",), labels=("Always on for Tune: its last step, about 2 minutes",),
                   help="the last step looks inside the evaluator with the best setting, and the page Performance shows which code takes the time. The trials before it "
                        "run without the profiler, so their speeds stay true."),
             Param("NIGHT_WORKERS", "Loader processes", "parallel", "auto", choices=PARALLEL_CHOICES, advanced=True,
                   help="they read and decode the data for the GPU. auto = as Tune found for this machine, config and dataset; without a tuning half of the processor threads, at most 12. "
                        "A number also counts for the build of the scene facts"),
             Param("NIGHT_LEAN", "Lighter main process", "bool", "1", advanced=True,
                   help="on (default): the boxes of a batch are copied from the GPU at once instead of value by value, and metrics nobody reads are not updated. The boxes stay the same. "
                        "Off: the evaluator exactly as the project has it, to compare"),
             Param("NIGHT_READ_AHEAD", "Read ahead into RAM", "choice", "auto", choices=("auto", "1", "0"), advanced=True, when="NIGHT_MODE!=tune",
                   labels=("Automatic: when Tune found that the disk is the limit", "On", "Off"),
                   help="while the GPU computes one part, the files of the next one are read into free memory (30 GB stay free). The results stay the same. The log says how much was ready in time"),
             Param("NIGHT_COPY_AHEAD", "Copy to the GPU ahead", "choice", "auto", choices=("auto", "1", "0"), advanced=True, labels=("Automatic: as the project does it", "On", "Off"),
                   help="the next batch is copied to the GPU while the one before is worked on. Tune says if it is faster here. Compare the results of one rehearsal with and without it first"),
             Param("NIGHT_PARALLEL", "Facts beside the GPU run", "bool", "0", advanced=True, when="NIGHT_MODE!=tune",
                   help="off (default): facts first, then the GPU. On: both at once (more CPU and disk load)"),
             Param("NIGHT_PROJECT_METRICS", "The project's own metrics too", "bool", "0", advanced=True, when="NIGHT_MODE!=tune",
                   help="off (default): the evaluator ends when its predictions are written. On: it also calculates the project's metrics, often 10 minutes and more on the CPU "
                        "for every part. The workbench calculates its own from the predictions and does not read them"),
             _P_LOG, _P_PY,
             _P_PROF_NIGHT, _P_HB),
            _GPU, "hours",
            daily=True,
            goal="The whole test set in one job: facts, model results, matches and tables",
            keywords="night batch all predictions matching export parquet tables a6000 tune fast speed slow bottleneck workers"),
    Command("compare_ap", "67_compare_ap.sh", "Compare our AP with the project's mAP", "Model evaluation (checkpoint)",
            "Evaluates a few recordings once, lets the project calculate its own metrics, calculates ours from the same boxes, and prints both per class and distance. "
            "It tells if the numbers of the workbench can be trusted. The table is at the end of the log and in the report. A night and its results are not touched.",
            (Param("NIGHT_DATA", "Dataset folder", "dir", "", required=True, role="data_root", help="the local Loomy folder (read only)"),
             Param("NIGHT_STORE", "Results folder", "path", "", required=True, browse="dirs", role="store",
                   help="the one of your nights: its scene facts are used when they are there. The comparison itself goes to <folder>_ap_check_rehearsal"),
             Param("NIGHT_COUNT", "Recordings", "int", "24", min_value=1, max_value=100,
                   help="more recordings make the comparison firmer and longer: the project's own metrics need about 10 minutes on the CPU"),
             Param("NIGHT_CONFIG", "Config", "config", CONFIGS[0], choices=CONFIGS, role="config"),
             Param("NIGHT_SPLIT", "Split", "split", "TEST", choices=SPLITS, role="split"),
             Param("NIGHT_CHECKPOINT", "Checkpoint", "file", "", role="checkpoint",
                   help="empty = TRIFOCAL_CHECKPOINT_PATH / GT_CHECKPOINT_PATH from env.local.sh, by config"),
             Param("NIGHT_DATASET_NAME", "Dataset name", "name", "dyo_ground_truth",
                   help="as in the dataset folder: <name>_<split>_v<version>, e.g. release_multitask"),
             Param("NIGHT_DATASET_VERSION", "Dataset version (a number)", "int", "14"),
             Param("NIGHT_LABELS", "Labels", "choice", "auto", choices=LABELS, labels=LABEL_NAMES, help="which labels count as the truth, as in your nights"),
             Param("NIGHT_BASE", "Sensor state, read-only", "dir", "", advanced=True,
                   help="the store with the scene facts. Empty = the folder scene_facts in the results folder; not there either: they are computed for these recordings"),
             _P_LOG, _P_PY, _P_HB),
            _GPU, "15 to 30 min",
            goal="Is our AP the same as the project's mAP?",
            keywords="compare check ap map project metrics nuscenes same numbers trust score verify"),
    Command("take_run", "65_take_run.sh", "Take over an earlier model run", "Model evaluation (checkpoint)",
            "Gives a model run that is in a shared results store a results folder of its own: its boxes, matches and sensor set are copied, "
            "and the scene facts are only read from their store. No GPU, the model does not run again, and the store it comes from stays as it "
            "is. A run that was matched to other scene facts is taken over too; then 'Match again' compares its boxes with these (CPU).",
            (Param("TAKE_MODE", "What to do", "choice", "take", role="mode", choices=("take", "match"),
                   labels=("Take the run over", "Match again (CPU, the run is in its folder)")),
             Param("TAKE_FROM", "Store that has the run", "dir", "", required=True, when="TAKE_MODE=take", help="only read"),
             Param("TAKE_RUN", "Run", "name", "", required=True, help="its run name or run id ('Own folder' in Storage fills it)"),
             Param("TAKE_STORE", "Results folder of this run", "path", "", required=True, browse="dirs", role="store",
                   help="a new folder beside the store, for example <store>_results/<run name>; delete it to delete the model"),
             Param("TAKE_BASE", "Sensor state, read-only", "dir", "", required=True,
                   help="the store with the scene facts; often the store that has the run"), _P_PY, _P_PROF_ADV, _P_HB),
            (), "minutes",
            goal="An earlier model run in a folder of its own, no GPU",
            keywords="take over run results folder copy separate model match again"),
    Command("live_server", "26_live_server.sh", "What-if model server", "Model evaluation (checkpoint)",
            "Head-only recompute with the real model (W19): caches the head inputs of the chosen sequences / frames "
            "(the encoders run once), then the What-if tab (engine: model server) re-runs only the fusion head per "
            "intervention. Use the same settings as an 'Evaluate a checkpoint' run and open that run in What-if. "
            "Runs until stopped.",
            (Param("EVAL_CONFIG", "Config", "config", CONFIGS[0], choices=CONFIGS, role="config",
                   help="ground-truth configs default to GT_CHECKPOINT_PATH, others to TRIFOCAL_CHECKPOINT_PATH"),
             Param("EVAL_CHECKPOINT_PATH", "Checkpoint", "file", "", role="checkpoint",
                   help="empty = TRIFOCAL_CHECKPOINT_PATH / GT_CHECKPOINT_PATH from env.local.sh, by config"),
             Param("EVAL_DATA", "Source", "choice", "remote", choices=("remote", "local", "mirror"), role="source",
                   labels=("Azure (remote)", "Local folder", "Mirror (downloaded copy)"),
                   help="as in 'Evaluate a checkpoint'"),
             Param("EVAL_SPLIT", "Split", "split", "TEST", choices=SPLITS, role="split", help="local test data: TINY_VAL"),
             Param("EVAL_SEQUENCES", "Sequences", "sequences", "1",
                   help="a number (the first N sequences) or comma-separated names; the same as the eval run"),
             Param("EVAL_FRAMES", "Frames per sequence", "int", "20", min_value=1,
                   help="frames whose head inputs are cached (the encoders run once per frame on first use)"),
             _P_SHA,
             Param("LIVE_PORT", "Port", "int", "8790", advanced=True,
                   help="must match config/live.toml [live] model_server_url"),
             Param("LIVE_CACHE_DEVICE", "Cache device", "choice", "auto", choices=("auto", "cpu", "cuda"),
                   advanced=True, help="where cached head inputs stay between replays"),
             Param("LIVE_PRECISION", "Precision", "choice", "auto", choices=("auto", "config", "bf16", "fp16", "fp32"),
                   advanced=True),
             Param("LOCAL_DATA_ROOT", "Local data root", "dir", "", advanced=True, role="data_root",
                   help="with Data = local: replaces the config's local_dataset_basepath"),
             _P_PY, _P_PROF, _P_HB), _GPU, "until stopped",
            goal="A running model that answers the questions of the What-if tab",
            keywords="what if whatif live server interactive replay intervention"),
    Command("head_replay", "27_head_replay.sh", "Head-only re-run", "Model evaluation (checkpoint)",
            "Re-run only the fusion head of a full evaluation with changed settings (W28): fewer queries, a sensor "
            "dropped, ego motion off, top-k, ... The full run must have saved its head inputs ('Evaluate a "
            "checkpoint' with 'Save head inputs'). Encoders and data are not run again, so it takes minutes. The "
            "result is a new run: open it in Compare against the full run. Preset 'none' is the parity check (must "
            "reproduce the full run).",
            (Param("HR_FROM_RUN", "Full run (with saved head inputs)", "run", "", required=True),
             Param("HR_PRESET", "Change", "choice", "none", choices=(
                 "none", "fewer_queries", "drop_camera", "drop_lidar", "drop_radar", "radar_off", "ego_off",
                 "ego_no_yaw", "ego_no_translation", "no_memory", "fewer_tracked"), by_run="HR_FROM_RUN",
                   labels=("none (parity check)", "fewer_queries", "drop_camera", "drop_lidar",
                           "drop_radar (radar features only, radar queries kept)",
                           "radar_off (approximate: radar features and the radar queries off)", "ego_off", "ego_no_yaw",
                           "ego_no_translation", "no_memory (no tracked queries)", "fewer_tracked"),
                   help="none = parity check; fewer_queries keeps the first N learned queries (N below); ego_off = "
                        "no ego-motion compensation of the memory; no_memory = no query is carried to the next frame; fewer_tracked = only the N best are; drop_radar zeroes "
                        "the sampled radar features only (the radar query positions stay; on a run without radar queries it is the whole "
                        "radar path), radar_off also switches the radar queries off (approximate: the slots still cross-attend "
                        "camera features; the reference's dropped-radar path has 256 queries, see "
                        "features/head_only_rerun.md); presets of a sensor the run does not have are not offered"),
             Param("HR_KEEP_QUERIES", "Queries kept (fewer_queries, fewer_tracked)", "int", ""),
             Param("HR_CHANGES", "More changes (JSON list of What-if interventions)", "json", "",
                   help='added after the preset, e.g. [{"op":"top_k","value":100}] or '
                        '[{"op":"scale_input","target":"lidar","scale":0.5}]'),
             Param("HR_SEQUENCES", "Sequences", "sequences", "",
                   help="comma-separated sequence ids; empty = every saved sequence"),
             Param("HR_RUN_ID", "Name of the new run", "name", "",
                   help="empty = <full run>__hr_<time>"),
             Param("EVAL_CHECKPOINT_PATH", "Checkpoint", "file", "", advanced=True, role="checkpoint",
                   help="empty = the checkpoint of the full run (its sha256 must match)"),
             _P_PY, _P_PROF, _P_HB), _GPU, "minutes", "detections",
            goal="A full run again with one change in the model head, in minutes",
            keywords="recompute replay ablation drop sensor queries ego memory change what if"),
    Command("head_choices", "73_head_choices.sh", "Is the tracking worth it?", "Model evaluation (checkpoint)",
            "Runs the detection head of one evaluated run again: without tracked queries, with fewer of them, and without the own motion of the "
            "car. One table says what each change costs, at the same number of false boxes. Encoders and data are not run again. The run must "
            "have saved its head inputs ('Evaluate a checkpoint' with 'Save head inputs'). Starting again goes on where it stopped.",
            (Param("HC_FROM_RUN", "Run with saved head inputs", "run", "", required=True,
                   help="use validation recordings, 20 or more, when a setting is to be chosen"),
             Param("HC_KEEP", "Numbers of tracked queries to try", "sequences", "", help="with commas, e.g. 128,64,32; empty = half, a quarter, an eighth"),
             Param("HC_SEQUENCES", "Sequences", "sequences", "", help="comma-separated sequence ids; empty = every saved sequence"),
             Param("EVAL_CHECKPOINT_PATH", "Checkpoint", "file", "", advanced=True, role="checkpoint",
                   help="empty = the checkpoint of the run (its sha256 must match)"),
             _P_PY, _P_HB), _GPU, "minutes to an hour",
            goal="Does the model need its tracked queries, are there enough, and what does the own motion bring?",
            keywords="tracking tracked queries memory count enough ego motion compensation off ablation choices validate"),
    Command("check_checkpoints", "74_check_checkpoints.sh", "Check checkpoints on unseen recordings", "Training",
            "Every saved checkpoint of a recorded training looks at the same unseen validation recordings. One table says what each step finds, "
            "at the same number of false boxes, and which differences are larger than chance. Only validation data is read: the test split and "
            "recordings the training has seen are refused. Each capture stays as a run for Compare. Starting again goes on where it stopped.",
            (Param("HO_MODE", "What to do", "choice", "rehearse", role="mode", choices=("rehearse", "all"),
                   labels=("Rehearsal (2 recordings, first and last checkpoint: does it work?)", "All (every saved checkpoint)")),
             Param("HO_TRAINING", "Recorded training", "name", "", required=True, help="its name as shown in the tab Head in training"),
             Param("HO_DATA", "Dataset folder", "dir", "", required=True, role="data_root",
                   help="local Loomy folder with the validation part, read only"),
             Param("HO_DATASET_NAME", "Dataset name", "name", "dyo_ground_truth", help="used only when the training was given none"),
             Param("HO_DATASET_VERSION", "Dataset version", "int", "14", min_value=1, help="used only when the training was given none"),
             Param("HO_RECORDINGS", "Recordings", "int", "30", when="HO_MODE=all", min_value=1,
                   help="under 20 no conclusion. The list is drawn once and kept for every training"),
             Param("HO_FRAMES", "Frames per recording", "int", "40", when="HO_MODE=all", min_value=1),
             Param("HO_STEPS", "Steps to check", "sequences", "", advanced=True, help="numbers with commas; empty = every saved checkpoint"),
             Param("HO_FALSE_PER_FRAME", "False boxes per frame", "name", "", advanced=True,
                   help="the number every step is compared at; empty = as the first step with enough boxes has"),
             Param("HO_CONFIG", "Config", "config", CONFIGS[0], choices=CONFIGS, role="config", advanced=True,
                   help="used only when the training did not write its config down"),
             Param("HO_PARALLEL", "Recordings side by side", "parallel", "auto", advanced=True,
                   help="auto = as the config evaluates; a smaller number when the GPU memory is not enough"),
             _P_PY, _P_HB),
            ("gpu", "model_env"), "about a minute; all: one to several hours",
            goal="Which saved checkpoint finds more on recordings the training has not seen?",
            keywords="checkpoint held out unseen validation generalisation overfit forget compare steps training"),
    Command("capture_bench", "28_capture_bench.sh", "Batch-size bench", "Model evaluation (checkpoint)",
            "Runs the capture at several batch sizes and data-worker counts (a few repeats each), reads the L0 profile of "
            "every run and writes one table: frames per second, time per frame and per forward, the cost per frame by "
            "stage, and a recommendation (artifacts/bench/<tag>/bench.md and bench.html). Use local data on a quiet GPU. "
            "Cells the capture cannot batch are skipped with the reason.",
            (Param("BENCH_CONFIG", "Config", "config", CONFIGS[0], choices=CONFIGS, role="config",
                   help="ground-truth configs default to GT_CHECKPOINT_PATH, others to TRIFOCAL_CHECKPOINT_PATH"),
             Param("BENCH_CHECKPOINT_PATH", "Checkpoint", "file", "", role="checkpoint",
                   help="empty = TRIFOCAL_CHECKPOINT_PATH / GT_CHECKPOINT_PATH from env.local.sh, by config"),
             Param("BENCH_BATCH", "Batch sizes", "sequences", "1,2,4,8", help="frames per model forward, comma-separated"),
             Param("BENCH_WORKERS", "Data workers", "sequences", "0,6", help="DataLoader workers, comma-separated"),
             Param("BENCH_FRAMES", "Frames per sequence", "int", "40",
                   help="per sequence: a run reads sequences x frames. Too few leave too few steady forwards (cells with "
                        "fewer than 5 are not recommended)"),
             Param("BENCH_REPEATS", "Repeats per cell", "int", "3", help="3 or more: the spread and the noise band need them"),
             Param("BENCH_SEQUENCES", "Sequences", "sequences", "",
                   help="a number (the first N) or comma-separated names; each batch slot is one sequence, so use at least "
                        "the largest batch. Empty = as many as the largest batch"),
             Param("BENCH_SPLIT", "Split", "split", "TEST", choices=SPLITS, help="local test data: TINY_VAL"),
             Param("BENCH_LEVEL", "Capture level", "choice", "minimal", choices=("minimal", "standard", "detailed"),
                   advanced=True, help="explain, recorder and patches cannot batch"),
             Param("BENCH_PROFILE", "Profile", "choice", "L0", choices=("L0", "off", "off,L0"), advanced=True,
                   help="off,L0 also measures the profiler's own cost (process time)"),
             Param("BENCH_RANDOM_WEIGHTS", "Random weights (no checkpoint)", "bool", "0", advanced=True,
                   help="plumbing only"),
             Param("BENCH_DEVICE", "Device", "choice", "cuda", choices=("cuda", "cpu"), advanced=True),
             Param("BENCH_TIMEOUT_S", "Timeout per run (seconds)", "int", "", advanced=True,
                   help="a run that takes longer is killed and the cell is recorded as failed; empty = 60 + 15 x "
                        "sequences x frames (at least 1800)"),
             Param("BENCH_TAG", "Name of the bench", "name", "", advanced=True, help="empty = bench_<time>"),
             Param("BENCH_KEEP_BUNDLES", "Keep the bundles' data", "bool", "0", advanced=True,
                   help="default: only profile/ and manifest.json of each run stay"),
             Param("LOCAL_DATA_ROOT", "Local data root", "dir", "", advanced=True, role="data_root",
                   help="replaces the config's local_dataset_basepath"),
             _P_PY, _P_HB), _GPU, "cells x repeats x (sequences x frames x seconds per frame)",
            goal="A table that says which batch size and data workers are fastest here",
            keywords="speed benchmark performance fast batch workers timing gpu"),
    Command("validate", "24_validate.sh", "Validate a checkpoint", "Model validation (checkpoint)",
            "Validation stages with EITHER a config (any config of config_collection.py, its data and split) OR a "
            "preset (a fixed set-up: trifocal / GT, remote / local). A preset sets config, data and split itself, "
            "so the two never conflict. Check: quick = S0-S2 (minutes), full = every stage + report (1-2 h on an "
            "A6000), stages = the ones you list, dry run = what would run (no GPU).",
            (Param("VAL_PRESET", "Preset (instead of a config)", "preset", "",
                   choices=("", "trifocal_remote", "trifocal_local", "gt_local_testdata", "gt_remote"),
                   labels=("None: use the config below", "Trifocal 1v5r, remote data", "Trifocal 1v5r, local data",
                           "GT, local test data", "GT, remote data"),
                   replaces=("VAL_CONFIG", "VAL_DATA", "VAL_SPLIT"),
                   help="a preset decides config, data and split (and the checkpoint variable); the fields below "
                        "are then not used"),
             Param("VAL_CONFIG", "Config", "config", CONFIGS[0], choices=CONFIGS, role="config",
                   help="ground-truth configs use GT_CHECKPOINT_PATH, others TRIFOCAL_CHECKPOINT_PATH"),
             Param("VAL_DATA", "Source", "choice", "remote", choices=("remote", "local"), role="source",
                   labels=("Azure (remote)", "Local folder"),
                   help="remote = the config's dataset; local = LOCAL_DATA_ROOT or the config's local path"),
             Param("VAL_SPLIT", "Split", "split", "TEST", choices=SPLITS, role="split", help="local test data: TINY_VAL"),
             Param("VAL_CHECK", "Check", "choice", "quick", choices=("quick", "full", "stages", "dry_run"),
                   help="quick = S0-S2; full = every stage + report zip; stages = the ones below; dry_run = what "
                        "would run (no GPU, no checkpoint)"),
             Param("VAL_STAGES", "Stages (Check = stages)", "stages", "", help="e.g. S3 or S3,S5"),
             Param("VAL_CHECKPOINT_PATH", "Checkpoint", "file", "", role="checkpoint",
                   help="empty = GT_CHECKPOINT_PATH / TRIFOCAL_CHECKPOINT_PATH from env.local.sh, by config"),
             _P_VSEQ, _P_VFRAMES, _P_SHA,
             Param("LOCAL_DATA_ROOT", "Local data root", "dir", "", advanced=True, role="data_root",
                   help="with Data = local: replaces the config's local_dataset_basepath"),
             _P_VWORK, _P_PY, replace(_P_PROF, when="VAL_CHECK!=dry_run"), _P_HB), _GPU, "minutes to 2 h",
            goal="A report whether a checkpoint and the capture tool work on this machine",
            keywords="test check verify checkpoint report stages quick full"),
    Command("quick_trifocal_remote", "20_quick_trifocal_remote.sh", "Quick validation, trifocal, remote",
            "Model validation (checkpoint)", "S0-S2: the checkpoint loads, remote frames iterate, capture works.",
            (_P_TRI, _P_RSPLIT, _P_VSEQ, _P_VFRAMES, _P_SHA, _P_VWORK, _P_PY, _P_HB), _GPU, "minutes", hidden=True),
    Command("quick_trifocal_local", "22_quick_trifocal_local.sh", "Quick validation, trifocal, local",
            "Model validation (checkpoint)", "S0-S2 on the config's local data.",
            (_P_TRI, _P_LSPLIT, Param("LOCAL_DATA_ROOT_TRIFOCAL", "Local data root", "dir", "",
                                      help="optional: replaces the config's local path"), _P_VSEQ, _P_VFRAMES,
             _P_SHA, _P_VWORK, _P_PY, _P_HB),
            _GPU, "minutes", hidden=True),
    Command("full_trifocal_remote", "21_full_trifocal_remote.sh", "Full validation, trifocal, remote",
            "Model validation (checkpoint)", "All stages on remote data plus the report zip.",
            (_P_TRI, _P_RSPLIT, _P_VSEQ, _P_VFRAMES, _P_SHA, _P_VWORK, _P_PY, _P_HB), _GPU, "1-2 h on an A6000",
            hidden=True),
    Command("stage_rerun", "40_stage_rerun.sh", "Re-run stages, trifocal, remote", "Model validation (checkpoint)",
            "Re-run single validation stages after a fix.",
            (Param("ARG:1", "Stages", "stages", "S3", required=True, help="e.g. S3 or S3,S5"), _P_TRI, _P_RSPLIT,
             _P_VSEQ, _P_VFRAMES, _P_SHA, _P_VWORK, _P_PY, _P_HB), _GPU, "minutes", hidden=True),
    Command("quick_gt_testdata", "30_quick_gt_local_testdata.sh", "Quick validation, GT, local test data",
            "Model validation (checkpoint)", "S0-S2 with the GT model on the 20-frame test data (prepare it first).",
            (_P_GT, _P_TESTDATA, _P_VSEQ, _P_VFRAMES, _P_SHA, _P_VWORK, _P_PY, _P_HB), _GPU, "minutes", hidden=True),
    Command("full_gt_remote", "31_full_gt_remote.sh", "Full validation, GT, remote", "Model validation (checkpoint)",
            "All stages with the GT model on remote data plus the report zip.",
            (_P_GT, _P_RSPLIT, _P_VSEQ, _P_VFRAMES, _P_SHA, _P_VWORK, _P_PY, _P_HB), _GPU, "~2 h on an A6000",
            hidden=True),
    Command("scene_probe", "18_scene_probe.sh", "Probe a recording (.scene)", "Setup and checks",
            "What the reference's sequence reader finds in a raw recording: cameras, radars, lidars, the odometry "
            "source, the number of frames and the raw radar field names of the first frames. No checkpoint, no GPU, "
            "no output bundle: run it on a new recording before 'Evaluate a checkpoint' with Source = Recording. "
            "The answer is the line GTDEBUG_SCENE_PROBE in the log.",
            (replace(_SCENE_PARAMS[0], when="", required=True),
             *(replace(q, when="", advanced=True) for q in _SCENE_PARAMS[1:-1]),
             Param("PROBE_FRAMES", "Frames to list radar fields of", "int", "1", advanced=True),
             Param("PROBE_STREAMS", "List every stream (CAN / FlexRay ids)", "bool", "0",
                   help="also lists every stream of the recording and, for .recbin files, the raw CAN / FlexRay message "
                        "ids with counts, rates and payload samples: is there a vehicle-bus AEB / brake signal?"),
             Param("PROBE_AROUND", "Streams: payload changes around t (s)", "int", "", advanced=True,
                   help="seconds from the first message: which message ids change within +-1 s (the terminal accepts "
                        "decimals: --around 12.5)"), _P_PY, _P_HB),
            _MODEL, "seconds",
            goal="What a raw recording holds: cameras, radars, lidars, frames",
            keywords="scene recording inspect look streams can flexray sensors"),
    Command("dry_run", "00_dry_run.sh", "Dry run", "Setup and checks",
            "Checks the environment and prints what every stage would run (no GPU).", (_P_HB,), (), "~2 min",
            goal="A check of the set-up, and what a validation would run",
            keywords="test check setup environment install"),
    Command("dry_run_trifocal", "01_dry_run_trifocal.sh", "Dry run, trifocal, remote", "Setup and checks",
            "Dry run with the 1v5r trifocal config and remote data.", (_P_RSPLIT, _P_HB), (), "~2 min", hidden=True),
    Command("prepare_testdata", "10_prepare_local_testdata.sh", "Prepare local test data", "Setup and checks",
            "Copies the reference's 20-frame Loomy test data into the workspace (the source is only read).",
            (Param("LOCAL_DATA_ROOT", "Copy to", "path", _TESTDATA, help="destination folder (created)"), _P_HB),
            (), "seconds",
            goal="The small test data copied into the workspace",
            keywords="copy example sample demo test data setup"),
    Command("update", "05_update.sh", "Update the workbench", "Setup and checks",
            "git pull, clean caches, uv sync (Settings > Software Update starts it and then restarts the workbench).",
            (Param("UPDATE_STASH", "Put local edits aside during the pull (--autostash)", "bool", "0"),),
            (), "seconds to minutes", hidden=True),
    Command("debug_why_failed", "debug/01_why_did_it_fail.sh", "Why did it fail? (overnight)", "Debug",
            "Shows the reason of the newest overnight run or rehearsal that failed, from the evaluator's own logs: the error lines, counted, "
            "and the end of one log. It only reads, so it is safe at any time. Press Start without filling in anything.",
            (Param("DEBUG_FOLDER", "Results folder", "dir", "", advanced=True, help="empty = the one of the newest overnight run"),
             Param("DEBUG_LINES", "Lines of the log", "int", "40", advanced=True)),
            (), "seconds", daily=True,
            goal="The reason why the last overnight run failed, in seconds",
            keywords="debug error exit code log failed problem why overnight rehearsal"),
    Command("debug_what_now", "debug/02_what_is_it_doing.sh", "What is it doing now? (overnight)", "Debug",
            "Looks into the overnight run or rehearsal that is running: load of the processor and the GPU, when its log and its predictions were last "
            "written, a verdict (working, busy but silent, probably hanging) and the end of the evaluator's own log. It only reads; the run goes on. "
            "Press Start without filling in anything.",
            (Param("DEBUG_LINES", "Lines of the log", "int", "40", advanced=True),),
            (), "seconds", daily=True,
            goal="Is the running overnight job working or hanging?",
            keywords="debug progress stuck hang silent log running overnight rehearsal status"),
    Command("debug_left_out", "debug/03_why_left_out.sh", "Why were recordings left out? (overnight)", "Debug",
            "Names the reason for every recording of the newest overnight run that has no result: not labelled for the task, a missing sensor, no moment with "
            "all sensors, or not explained. It reads the index of the dataset, not the sensor files. Press Start without filling in anything.",
            (Param("DEBUG_FOLDER", "Results folder", "dir", "", advanced=True, help="empty = the one of the newest overnight run"),),
            (), "1 to 3 min", daily=True,
            goal="The reason for each recording without a result",
            keywords="debug missing recordings left out skipped no result why overnight incomplete problems"),
    Command("list_stages", "90_list_stages.sh", "List validation stages", "Setup and checks",
            "The validation stages, their checks and time estimates.", (_P_HB,), (), "seconds",
            goal="The list of validation stages with their checks and times",
            keywords="help validation stages overview duration"),
)
BY_ID = {c.id: c for c in CATALOG}
# command -> what its row in the Runs table says about the run's options (name on the row -> parameter): the next step after
# a run (check, try or build; which store) without reading its log. Only what the launch record holds, never a secret.
RUN_FACTS = {"scene_facts": {"mode": "FACTS_MODE", "store": "FACTS_STORE", "data": "FACTS_DATA", "split": "FACTS_SPLIT",
                             "sequences": "FACTS_SEQUENCES", "name": "FACTS_DATASET_NAME", "version": "FACTS_DATASET_VERSION", "labels": "FACTS_LABELS"},
             "overnight": {"mode": "NIGHT_MODE", "store": "NIGHT_STORE", "data": "NIGHT_DATA", "split": "NIGHT_SPLIT",
                           "name": "NIGHT_DATASET_NAME", "version": "NIGHT_DATASET_VERSION", "labels": "NIGHT_LABELS", "run": "NIGHT_RUN_NAME", "base": "NIGHT_BASE", "runs": "NIGHT_RUNS", "config": "NIGHT_CONFIG"},
             "dataset_check": {"mode": "DCHECK_MODE", "check": "DCHECK_NAME", "split": "DCHECK_SPLIT", "out": "DCHECK_OUT", "labels": "DCHECK_LABELS", "recordings": "DCHECK_RECORDINGS"},
             "data_quality": {"results": "DQ_RESULTS", "policy": "DQ_POLICY"},
             "take_run": {"mode": "TAKE_MODE", "from": "TAKE_FROM", "store": "TAKE_STORE", "run": "TAKE_RUN", "base": "TAKE_BASE"}}
# the same names from command.txt of a run started in a terminal: the command line of 64_scene_facts.sh (in its order), and the
# "# NIGHT_..." lines 63_overnight.sh writes there (its settings are environment variables, not arguments)
RUN_FACTS_LINE = {
    "scene_facts": re.compile(
        r"scene_facts\.py --mode (?P<mode>check|try|build) --data (?P<data>.+?) --store (?P<store>.+?) --split (?P<split>\S+) "
        r"--dataset-name (?P<name>.*?) --dataset-version (?P<version>.*?) (?:--labels (?P<labels>\S+) )?--sequences (?P<sequences>.*?) ?--groups "),
    "overnight": re.compile("".join(rf"(?:^# {n}=(?P<{g}>.*)\n)?" if g in ("labels", "base", "runs", "config") else rf"^# {n}=(?P<{g}>.*)\n" for g, n in RUN_FACTS["overnight"].items()), re.M),
    "dataset_check": re.compile(r"dataset_checks/run\.py --check (?P<check>\S+) --mode (?P<mode>\S+) --data .+? --out (?P<out>.+?) --split (?P<split>\S+) --labels (?P<labels>\S+)(?: --recordings (?P<recordings>\d*) ?--workers)?"),
    "data_quality": re.compile(r"_data_quality\.py --results (?P<results>.+?) --policy (?P<policy>.*?) ?--data "),
    "take_run": re.compile(r"take_run\.py --mode (?P<mode>take|match) --run (?P<run>\S+) --store (?P<store>.+?) --base (?P<base>.+?) --from (?P<from>.*?) ?--python "),
}


@functools.lru_cache(maxsize=256)
def _amount(report: Path) -> str:
    """How much a finished check has read, in words; its report no longer changes, so it is read once."""
    doc = json.loads(report.read_text(encoding="utf-8"))
    return f", {doc['recordings_done']:,} of {doc['recordings_chosen']:,} recordings"


def label_results(rows: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """The finished label checks for the field DQ_RESULTS, (folder, words): the training data first, then the newest. A Try, a stopped run, a selection of recordings and a folder that is gone are not offered: they cannot answer the question."""
    found: dict[str, tuple[str, str]] = {}
    ws = Path(__file__).resolve().parents[2]
    for r in rows:
        facts = r.get("facts") or {}
        if facts.get("check") != "label_quality" or facts.get("mode") != "run" or r.get("status") != "ok" or not facts.get("out") \
                or facts.get("labels") != "all" or facts.get("recordings", "") not in ("", "0"):
            continue
        folder = ws / facts["out"] / "label_quality"
        if str(folder) in found or not (folder / "report.json").is_file():
            continue
        try:
            amount = _amount(Path(r["path"]) / "report" / "dataset_check.json")
        except (OSError, ValueError, KeyError, TypeError):   # a damaged report: the results can still be read
            amount = ""
        day = time.strftime("%Y-%m-%d %H:%M", time.localtime(r["started"])) if r.get("started") else r["name"]
        found[str(folder)] = (facts.get("split", ""), f"{day}, {facts.get('split') or 'split not known'}{amount} ({Path(facts['out']).name})")
    return [(folder, words) for folder, (split, words) in sorted(found.items(), key=lambda x: x[1][0].upper() != "TRAIN")]


def trainings_with_checkpoints(_rows: list[dict]) -> list[tuple[str, str]]:
    """The recorded trainings that have a saved checkpoint, the newest first (read from their folder, also those of a terminal)."""
    root = Path(__file__).resolve().parents[2] / "artifacts" / "training_records"
    found = []
    for d in root.iterdir() if root.is_dir() else ():
        saved = list((d / "checkpoints").glob("step_*.ckpt"))
        if saved:
            found.append((max(f.stat().st_mtime for f in saved), d.name, len(saved)))
    return [(name, f"{name} ({n} checkpoints)") for _, name, n in sorted(found, reverse=True)[:20]]


# field -> (command whose runs it offers, rows of its finished runs, newest first -> (value, words)). The first one is the default, whatever the last Start used.
LIVE_CHOICES = {"DQ_RESULTS": ("dataset_check", label_results), "HO_TRAINING": ("record_training", trainings_with_checkpoints)}


def results_folder(command: str, env: dict[str, str]) -> dict[str, str]:
    """Which folder a run with these options would write to, in words ({} = nothing to say): the forecast of tools/sensor_state/run_folder.py."""
    if command != "overnight":
        return {}
    mod = _tool("run_folder")
    return mod.forecast(env) if mod else {}


def speeds() -> dict[str, Any]:
    """The best speed known of every config on this machine, fastest first: ``board`` of tools/sensor_state/night_tuning.py."""
    mod = _tool("night_tuning")
    return mod.board() if mod else {"rows": [], "problem": ""}


def _tool(stem: str) -> Any:
    """A module of tools/sensor_state that needs only the standard library; None = it is not there."""
    path = Path(__file__).resolve().parents[2] / "tools" / "sensor_state" / f"{stem}.py"
    name = f"gtwb_{stem}"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None or not path.is_file():
            return None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def written_store(command: str, facts: dict[str, str]) -> str:
    """The results store a run writes to ("" = none), from its ``RUN_FACTS`` values. Two live runs on one store share its work files, so
    the launcher refuses the second one. A scene facts check writes nothing; a try and a rehearsal have a store of their own."""
    store, mode = facts.get("store", "").strip(), facts.get("mode", "")
    if not store or command not in RUN_FACTS or mode in ("status", "tune") or (command == "scene_facts" and mode not in ("try", "build")):
        return ""
    if command == "scene_facts":
        bare = store.rstrip("/\\")
        if mode == "build" and re.search(r"[/\\]scene_facts$", bare):   # the shared facts of a results folder: a night on that folder may write them too
            return bare[:-len("/scene_facts")] or "/"
        return store + ("_rehearsal" if mode == "try" else "")
    if command == "take_run":
        return store.rstrip("/\\") or "/"
    store = store.rstrip("/\\") or "/"   # the driver's Path() drops a slash at the end; scene_facts.py appends to the text as it is
    if facts.get("base", "").strip():   # a results folder belongs to one model: its rehearsal has no run name
        return store + ("_rehearsal" if mode == "rehearse" else "")
    named = facts.get("run", "").strip("._")   # as in tools/sensor_state/overnight.py (settings_from_env): the rehearsal of a named run has its own folder
    return store + ((f"_{named}" if named not in ("", "night") else "") + "_rehearsal" if mode == "rehearse" else "")

DATA_SOURCE_SCRIPT = "17_data_source.sh"
DATA_SOURCE_TAG = "GTDEBUG_DATA_SOURCE "


def _radar_filter(text: str) -> str:
    """Kind ``radar_filter``: the point-filter rules of the capture, normalised (ValueError names the problem)."""
    return PF.to_text(PF.parse(text))


def _names(text: str) -> str:
    """Kind ``names``: words joined by commas (fact groups); ValueError names the problem."""
    items = [x for x in text.replace(";", ",").replace(" ", ",").split(",") if x]
    if not items or not all(re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", x) for x in items):
        raise ValueError("names with letters, digits and _, separated by commas")
    return ",".join(items)


TRAINING_RUN_RE = re.compile(r"(?:[A-Za-z0-9][A-Za-z0-9_.-]{0,63}:)?[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")


def _training_run(text: str) -> str:
    """Kind ``training_run``: a run id as Model Forensic takes it. The same rule as the bridge's ``RUN_ID_RE``, which is optional and is
    not imported here (tests/backend/test_launcher.py compares the two); ValueError names the problem."""
    if not TRAINING_RUN_RE.fullmatch(text):
        raise ValueError("letters, digits, _ . - only (optionally <workspace>:<run id>), at most 128 characters")
    return text


VALUE_CHECKS = {"radar_filter": _radar_filter, "names": _names, "training_run": _training_run}
