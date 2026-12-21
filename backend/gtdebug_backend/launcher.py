"""Run Control: start the commands/ scripts from the workbench, follow their logs, stop them (W34).

Only the scripts in CATALOG can be started, with parameters checked against their kind (no free command line,
no shell: the script gets its parameters as environment variables and checked positional arguments). The scripts
are the same ones the terminal uses, so a run started here also writes <command runs>/<date_time>_<script>/
(log.txt, command.txt, env.txt, pid, exit_code) and appears in the terminal tools (95_processes.sh) and vice
versa: the runs list shows every run folder, whoever started it.

Values chosen here win over commands/env.local.sh (GTWB_LAUNCH_VARS, see commands/_common.sh); the form shows
env.local.sh's values as defaults. Started runs live in their own process group / session, so they keep running
when the workbench is restarted; stop sends Ctrl-C to the group, then SIGTERM, then SIGKILL.

Safety: launching needs a POSIX system and a server bound to loopback (127.0.0.1 / ::1, the SSH-forward set-up),
unless GTWB_ALLOW_LAUNCH=1; mutating requests must be same-origin JSON (request_guard in ext/launcher.py). The
workbench's own process group is never stopped. Python stdlib only.
"""
from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from typing import Any

from . import launcher_browse as B
from . import launcher_memory as M
from . import replay_presets as RP
from .radar_scans import point_filter as PF
from .store import BadRequest, Forbidden, NotFound

log = logging.getLogger(__name__)

LOOPBACK_HOSTS = ("127.0.0.1", "::1", "localhost")
RUN_NAME_RE = re.compile(r"^(\d{8})_(\d{6})_([A-Za-z0-9_.-]{1,80})$")
VAR_RE = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")
_EXPORT_RE = re.compile(r"""^\s*export\s+([A-Z][A-Z0-9_]*)=(?:"([^"]*)"|'([^']*)'|([^\s#]*))""")
MAX_LOG_CHUNK = 256 * 1024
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
# POSIX-only APIs, looked up so the module imports (and type-checks) on Windows too, where launching is off
_killpg = getattr(os, "killpg", None)
_getpgid = getattr(os, "getpgid", None)
_SIGKILL = getattr(signal, "SIGKILL", signal.SIGTERM)


@dataclass(frozen=True)
class Param:
    name: str            # environment variable (or ARG:<n> for a positional argument)
    label: str
    kind: str            # config | split | int | preset (one of choices or empty; replaces others) | parallel (auto | 1-32) | json (a JSON list) | name (run name) | sequences | file | dir | path | bool | stages | run | python |
                         # choice (one of choices) | sha (Loomy split SHAs, comma-separated) | radar_filter (point_filter rules)
    default: str = ""
    required: bool = False
    help: str = ""
    choices: tuple[str, ...] = ()
    advanced: bool = False
    labels: tuple[str, ...] = ()      # readable text per choice (same order); empty = the choice itself
    replaces: tuple[str, ...] = ()    # kind preset: these parameters are set by a chosen preset (either / or)
    role: str = ""                    # what the value is in a Recent setup: config | checkpoint | source | split |
                                      # data_root | split_sha | scene_file (see SETUP_ROLES); empty = not part of a setup
    when: str = ""                    # shown / used only when "NAME=a|b" (or "NAME!=a|b") holds for the form's value of
                                      # NAME (a parameter named earlier); otherwise the value is not sent to the script
    browse: str = ""                  # file browser filter for a file field (launcher_browse.ONLY, e.g. "scene")
    by_run: str = ""                  # kind choice: the choices are filtered by the sensors of the run chosen in this
                                      # (kind run) parameter (replay_presets); a choice the run cannot do is refused
    minus_one: bool = False           # kind int: -1 is accepted too (meaning "no limit": EVAL_FRAMES of the eval capture only)
    min_value: int = 0                # kind int: numeric lower bound (the live server's EVAL_FRAMES: 1, it caches that many frames)
    max_value: int = 0                # kind int: numeric upper bound (0 = up to 6 digits; the seeds: 2**32 - 1)


@dataclass(frozen=True)
class Command:
    id: str
    script: str
    title: str
    group: str
    description: str
    params: tuple[Param, ...] = ()
    needs: tuple[str, ...] = ()        # gpu | model_env | checkpoint
    duration: str = ""
    opens: str = ""                    # "player" when the result is an exported run for the Sensor Player
    hidden: bool = False               # not offered in the form any more (a preset of another command); kept so
                                       # its runs keep their title and can be re-run


# The first entry is the default of every form: the online 1v5r trifocal config. The mono 1v5r and the lidar GT
# configs stay selectable.
CONFIGS = ("sparse_detection_temporal_1v5r_loomy_trifocal", "sparse_detection_temporal_1v5r_loomy",
           "sparse_detection_temporal_ground_truth_loomy")
PARALLEL_CHOICES = ("auto", "1", "2", "3", "4", "5", "6", "8", "10", "12", "16", "24", "32")

# Compute defaults (owner request 2026-12-05): set once in Settings > Compute (or with "Save as my default" in a
# Run Control form) and used by every form from then on. Precedence for a form's default:
# Settings (when you changed it) > commands/env.local.sh > the script's own default.
_OWNER = "backend/gtdebug_backend/launcher.py (Run Control form defaults)"
SETTINGS: list[dict] = [   # W25 declarations (named in builtin_plugins/integ.launcher.toml)
    {"key": "compute.batch", "type": "enum", "default": "auto", "choices": list(PARALLEL_CHOICES), "group": "compute",
     "label": "Batch size (sequences at once)",
     "description": "Sequences processed at once: in one model forward, one sequence per batch slot (the reference's "
                    "eval batch_size_val), or for explain-level captures that many captures side by side. auto = "
                    "the config's eval batch size.",
     "owner": _OWNER},
    {"key": "compute.workers", "type": "int", "default": 0, "min": 0, "max": 64, "group": "compute",
     "label": "Data workers per capture",
     "description": "DataLoader worker processes that read and decode frames for each capture (0 = in the capture "
                    "itself). More workers help when the GPU waits for data (remote data); frames stay in order.",
     "owner": _OWNER},
    {"key": "compute.vram_per_capture_mb", "type": "int", "default": 3000, "min": 256, "max": 98304, "unit": "MB",
     "group": "compute", "label": "GPU memory per capture (auto)",
     "description": "What auto reckons one capture needs on the GPU; lower it to let auto run more captures at once.",
     "owner": _OWNER},
    {"key": "compute.ram_per_capture_mb", "type": "int", "default": 6000, "min": 256, "max": 524288, "unit": "MB",
     "group": "compute", "label": "RAM per capture (auto)",
     "description": "What auto reckons one capture needs in main memory (model + data pipeline).", "owner": _OWNER},
    {"key": "model.checkpoint_roots", "locked": True, "type": "list", "items": "str", "default": [], "group": "model",
     "label": "Checkpoint folders (file browser)",
     "description": "Folders the Run Control file browser may show and scan for checkpoints (one absolute path per "
                    "entry), besides your home folder, artifacts/ and the folders of env.local.sh and recent values. "
                    "Add the folder that holds your experiments here.",
     "owner": _OWNER},
]
# Form memory (owner request 2026-12-05: "keep the checkpoint path so I don't paste it again"): the values used
# at the last Start, per command, are the form's starting values next time (also after a restart / in another
# browser); paths, SHAs and runs keep a short list of recent values per field name, shared by every command.
FORM_MEMORY = "form_memory.json"
RECENT_KINDS = ("file", "dir", "path", "sha", "run", "config", "sequences")
RECENT_MAX = M.RECENT_MAX
# Recent setups (owner request 2026-12-06: "store recent config / checkpoints / database path (local / azure) .. to load
# the last one"): a setup is the combination of these roles of a command's parameters, recorded at every Start.
SETUP_ROLES = ("config", "checkpoint", "source", "split", "data_root", "split_sha", "scene_file")
# commands whose script fixes the Source (no Source choice in the form)
FIXED_SOURCE = {"sensors_remote": "remote", "sensors_local": "local", "data_checks": "remote"}
SOURCE_NAMES = {"remote": "Azure (remote)", "local": "Local folder", "mirror": "Mirror", "scene": "Recording (.scene)"}

MAX_SEED = 2 ** 32 - 1
PARAM_SETTINGS = {"EVAL_PARALLEL": "compute.batch", "SENSOR_PARALLEL": "compute.batch", "EVAL_WORKERS": "compute.workers", "VAL_WORKERS": "compute.workers",
                  "SENSOR_WORKERS": "compute.workers", "EVAL_VRAM_PER_CAPTURE_MB": "compute.vram_per_capture_mb",
                  "EVAL_RAM_PER_CAPTURE_MB": "compute.ram_per_capture_mb"}


def setting_default(name: str) -> str | None:
    """The Settings value for a form parameter, only when you changed it (not the built-in default)."""
    key = PARAM_SETTINGS.get(name)
    if key is None:
        return None
    try:
        from .settings.registry import registry

        row = registry().resolve(None).get(key)
    except Exception:   # settings not available (scripts, tests): fall back to env.local.sh / the script
        return None
    if not row or row.get("source") in (None, "default"):
        return None
    v = row.get("value")
    return None if v is None else str(v)


def perf_launch_env(environ: dict[str, str]) -> dict[str, str]:
    """GTDEBUG_PROFILE (+ origin) for a started command when the setting perf.mode is not off (perf package); never
    fails a start: settings not available (scripts, tests) = nothing exported."""
    try:
        from . import perf
        from .settings.registry import registry

        row = registry().resolve(None).get("perf.mode")
        return perf.launch_env(row.get("value") if row else None, environ)
    except Exception:
        return {}


def config_launch_env(path: str) -> dict[str, str]:
    """Write the effective configuration of the workbench to ``path`` and name it for the capture, which records it with the
    run (solutions/snapshot.py). Never fails a start: without it the run only lacks that record."""
    try:
        from .plugins import registry as plugin_registry
        from .settings.registry import registry
        from .solutions import snapshot

        doc = snapshot.build(registry(), plugin_registry())
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=1)
        return {snapshot.ENV: os.path.abspath(path)}
    except Exception:
        log.exception("the configuration snapshot was not written")
        return {}


def setting_list(key: str) -> list[str]:
    """A list setting (strings), empty when settings are not available (scripts, tests)."""
    try:
        from .settings.registry import registry

        row = registry().resolve(None).get(key)
    except Exception:
        return []
    v = row.get("value") if row else None
    return [str(x) for x in v] if isinstance(v, list) else []


def setting_text(key: str) -> str:
    """A text setting, '' when it is empty or settings are not available."""
    try:
        from .settings.registry import registry

        row = registry().resolve(None).get(key)
    except Exception:
        return ""
    v = row.get("value") if row else None
    return v.strip() if isinstance(v, str) else ""


SPLITS = ("TEST", "VAL", "TRAIN", "TINY_VAL", "TINY_TEST")
BROWSE_ROOTS_TTL_S = 5.0
BROWSE_KINDS = ("file", "python", "dir", "path")   # Param kinds the file browser can fill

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
_TESTDATA = "artifacts/data/dyo_ground_truth_loomy"
_P_TESTDATA = Param("LOCAL_DATA_ROOT", "Test data folder", "dir", _TESTDATA,
                    help="the copy made by 'Prepare local test data'")
_P_TRI = Param("TRIFOCAL_CHECKPOINT_PATH", "Trifocal checkpoint", "file", "", required=True)
_P_GT = Param("GT_CHECKPOINT_PATH", "GT checkpoint", "file", "", required=True)
_P_PY = Param("GTVAL_PYTHON", "Model Python", "python", "", advanced=True,
              help="python of the model environment (torch + reference requirements); empty = the active one")
_P_HB = Param("HEARTBEAT_S", "Heartbeat seconds (0 = off)", "int", "30", advanced=True)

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
            (_P_CONFIG, _P_RSPLIT, _P_SEQ, _P_FRAMES, _P_SHA, _P_LIDAR, _P_SURR, _P_SHUF, _P_SEED, _P_FORCE, _P_SPAR, _P_SWORK, _P_PY, _P_HB),
            _MODEL, "minutes", "player"),
    Command("sensors_local", "51_sensors_local_config.sh", "Sensor data, local", "Sensor data (no checkpoint)",
            "The same from the config's local dataset (use_local_dataset=True) or another local root.",
            (_P_CONFIG, _P_LSPLIT, _P_LROOT, _P_SEQ, _P_FRAMES, _P_SHA, _P_LIDAR, _P_SURR, _P_SHUF, _P_SEED, _P_FORCE, _P_SPAR, _P_SWORK, _P_PY,
             _P_HB), _MODEL, "minutes", "player"),
    Command("sensors_stdlib", "50_sensors_local_stdlib.sh", "Sensor data, test data (no torch)",
            "Sensor data (no checkpoint)",
            "Export the reference's local Loomy test data with the stdlib reader; works on any machine.",
            (Param("STDLIB_SPLIT", "Split", "split", "tiny_test", choices=("tiny_test", "test", "val", "train"),
                   help="folder name in the local test data (lower case)"), _P_LROOT,
             Param("STDLIB_LIDAR", "Load reference lidar", "bool", "0",
                   help="off (default): the lidar points are not read (the frames are the same, a frame still needs a lidar "
                        "sample); on: read and store them (slow)"), _P_HB), (), "seconds",
            "player"),
    Command("mirror_split", "16_mirror_split.sh", "Mirror a split locally", "Sensor data (no checkpoint)",
            "Copy a remote split, or only its split SHAs, to a local folder once (catalog + raw data, Loomy's own "
            "downloader); later runs read it with Data = mirror. Without 'Download' it is a dry run that shows what "
            "would be copied. W33 step 4: verify the first run on the A6000.",
            (Param("MIRROR_CONFIG", "Config", "config", CONFIGS[0], choices=CONFIGS, role="config"), _P_RSPLIT, _P_SHA,
             Param("MIRROR_RUN", "Download (else dry run)", "bool", "0"),
             Param("MIRROR_ALL", "Whole split (no split SHA; can be terabytes)", "bool", "0", advanced=True),
             Param("MIRROR_ROOT", "Mirror root folder", "path", "", advanced=True,
                   help="default artifacts/data_mirror (git-ignored); a fast local NVMe disk is the point"),
             _P_PY, _P_HB), _MODEL, "minutes to hours"),
    Command("data_checks", "53_data_checks_remote.sh", "Data checks, remote", "Sensor data (no checkpoint)",
            "Validator stages S0 + S1: environment, Loomy data, frame spacing, ego motion, label cap.",
            (_P_CONFIG, _P_RSPLIT, _P_SHA, _P_PY, _P_HB), _MODEL, "minutes"),
    Command("fix_classes", "55_fix_bundle_classes.sh", "Repair GT classes of a run", "Sensor data (no checkpoint)",
            "Repairs class ids in an already exported run or capture (the '422 schema_error gt[i].cls' or "
            "'detections[i].cls: expected integer in [0, n)' message): subclass ids get class names.",
            (Param("ARG:1", "Run", "run", "", required=True, help="exported run (folder in artifacts/runs)"), _P_HB),
            (), "seconds", "player"),
    Command("bundle_check", "56_bundle_check.sh", "Check bundle schema", "Sensor data (no checkpoint)",
            "Checks every frame of capture bundles with the workbench's schema rules (the 'SchemaError' message, "
            "validation S2 open_cap_*): one line per broken rule with frame count and an example. Empty = the "
            "captures of the newest validation. The run folder keeps bundle_check.json and the start of the first "
            "failing frame.",
            (Param("ARG:1", "Bundle or validation folder", "run", "",
                   help="folder in artifacts/runs: a bundle, or a validation work folder (gpuval_...: all its "
                        "captures); empty = the newest validation"), _P_HB),
            (), "seconds"),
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
                        "artifacts/aeb/clips/<run>/<profile key>_sanity_<sequence>/clip.html"), _P_HB),
            (), "seconds to minutes"),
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
             _P_HB),
            ("gpu", "model_env", "checkpoint"), "hours"),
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
             _P_PY, _P_HB), _GPU, "minutes", "detections"),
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
             _P_PY, _P_HB), _GPU, "until stopped"),
    Command("head_replay", "27_head_replay.sh", "Head-only re-run", "Model evaluation (checkpoint)",
            "Re-run only the fusion head of a full evaluation with changed settings (W28): fewer queries, a sensor "
            "dropped, ego motion off, top-k, ... The full run must have saved its head inputs ('Evaluate a "
            "checkpoint' with 'Save head inputs'). Encoders and data are not run again, so it takes minutes. The "
            "result is a new run: open it in Compare against the full run. Preset 'none' is the parity check (must "
            "reproduce the full run).",
            (Param("HR_FROM_RUN", "Full run (with saved head inputs)", "run", "", required=True),
             Param("HR_PRESET", "Change", "choice", "none", choices=(
                 "none", "fewer_queries", "drop_camera", "drop_lidar", "drop_radar", "radar_off", "ego_off",
                 "ego_no_yaw", "ego_no_translation", "no_memory"), by_run="HR_FROM_RUN",
                   labels=("none (parity check)", "fewer_queries", "drop_camera", "drop_lidar",
                           "drop_radar (radar features only, radar queries kept)",
                           "radar_off (approximate: radar features and the radar queries off)", "ego_off", "ego_no_yaw",
                           "ego_no_translation", "no_memory"),
                   help="none = parity check; fewer_queries keeps the first N learned queries (N below); ego_off = "
                        "no ego-motion compensation of the memory; no_memory = memory cleared on every frame; drop_radar zeroes "
                        "the sampled radar features only (the radar query positions stay; on a run without radar queries it is the whole "
                        "radar path), radar_off also switches the radar queries off (approximate: the slots still cross-attend "
                        "camera features and may enter memory; the reference's dropped-radar path has 256 queries, see "
                        "features/head_only_rerun.md); presets of a sensor the run does not have are not offered"),
             Param("HR_KEEP_QUERIES", "Learned queries kept (fewer_queries)", "int", ""),
             Param("HR_CHANGES", "More changes (JSON list of What-if interventions)", "json", "",
                   help='added after the preset, e.g. [{"op":"top_k","value":100}] or '
                        '[{"op":"scale_input","target":"lidar","scale":0.5}]'),
             Param("HR_SEQUENCES", "Sequences", "sequences", "",
                   help="comma-separated sequence ids; empty = every saved sequence"),
             Param("HR_RUN_ID", "Name of the new run", "name", "",
                   help="empty = <full run>__hr_<time>"),
             Param("EVAL_CHECKPOINT_PATH", "Checkpoint", "file", "", advanced=True, role="checkpoint",
                   help="empty = the checkpoint of the full run (its sha256 must match)"),
             _P_PY, _P_HB), _GPU, "minutes", "detections"),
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
             _P_PY, _P_HB), _GPU, "cells x repeats x (sequences x frames x seconds per frame)"),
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
             _P_VWORK, _P_PY, _P_HB), _GPU, "minutes to 2 h"),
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
            _MODEL, "seconds"),
    Command("dry_run", "00_dry_run.sh", "Dry run", "Setup and checks",
            "Checks the environment and prints what every stage would run (no GPU).", (_P_HB,), (), "~2 min"),
    Command("dry_run_trifocal", "01_dry_run_trifocal.sh", "Dry run, trifocal, remote", "Setup and checks",
            "Dry run with the 1v5r trifocal config and remote data.", (_P_RSPLIT, _P_HB), (), "~2 min", hidden=True),
    Command("prepare_testdata", "10_prepare_local_testdata.sh", "Prepare local test data", "Setup and checks",
            "Copies the reference's 20-frame Loomy test data into the workspace (the source is only read).",
            (Param("LOCAL_DATA_ROOT", "Copy to", "path", _TESTDATA, help="destination folder (created)"), _P_HB),
            (), "seconds"),
    Command("update", "05_update.sh", "Update the workbench", "Setup and checks",
            "git pull, clean caches, uv sync (Settings > Software Update starts it and then restarts the workbench).",
            (Param("UPDATE_STASH", "Put local edits aside during the pull (--autostash)", "bool", "0"),),
            (), "seconds to minutes", hidden=True),
    Command("list_stages", "90_list_stages.sh", "List validation stages", "Setup and checks",
            "The validation stages, their checks and time estimates.", (_P_HB,), (), "seconds"),
)
_BY_ID = {c.id: c for c in CATALOG}


DATA_SOURCE_SCRIPT = "17_data_source.sh"
DATA_SOURCE_TAG = "GTDEBUG_DATA_SOURCE "
DATA_SOURCE_TTL_S = 600        # a lookup is kept this long (the local folder may change); Refresh asks again
DATA_SOURCE_TIMEOUT_S = 300
_CONFIG_NAME_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,200}$")
_SHA_LIST_RE = re.compile(r"^[A-Za-z0-9_\-]{1,128}(,\s*[A-Za-z0-9_\-]{1,128}){0,63}$")
_DATA_SOURCE_SLOTS = threading.BoundedSemaphore(2)


def parse_data_source(stdout: str, stderr: str, code: int) -> dict:
    """The answer line of 17_data_source.sh -> {"state": "ready", "result": {...}} or {"state": "error", ...}."""
    for line in reversed(stdout.splitlines()):
        if line.startswith(DATA_SOURCE_TAG):
            try:
                data = json.loads(line[len(DATA_SOURCE_TAG):])
            except ValueError:
                break
            if not isinstance(data, dict):
                break
            if data.get("error"):
                return {"state": "error", "error": str(data["error"])}
            return {"state": "ready", "result": data}
    tail = " | ".join((stdout + "\n" + stderr).strip().splitlines()[-3:])
    return {"state": "error", "error": f"no answer from {DATA_SOURCE_SCRIPT} (exit {code}): {tail}"[:600]}


MIGRATED_SOURCES = "source_by_config_local"   # flag in the memory file: the browser's Source memory was imported


def _record_setup(mem: M.FormMemory, c: Command, env: dict[str, str], now: float) -> None:
    """The Recent setup of a Start, from the checked values ``env``. Nothing is recorded for a preset (a fixed set-up
    that has no config / checkpoint of its own) or when the command has neither a config nor a checkpoint, or both
    are empty."""
    roles = {p.role: env.get(p.name, "").strip() for p in c.params if p.role}
    if "config" not in roles and "checkpoint" not in roles:
        return
    if any(p.kind == "preset" and env.get(p.name, "").strip() for p in c.params):
        return
    config, checkpoint = roles.get("config", ""), roles.get("checkpoint", "")
    if not config and not checkpoint:
        return
    source = roles.get("source") or FIXED_SOURCE.get(c.id, "")
    if source not in M.SOURCES:
        source = ""
    data_root = roles.get("data_root", "") if source == "local" else ""
    scene = roles.get("scene_file", "") if source == "scene" else ""
    M.record_setup(mem, config=config, checkpoint=checkpoint, source=source, data_root=data_root,
                   split=roles.get("split", ""), split_sha=roles.get("split_sha"),
                   command_id=c.id, now=now, checkpoint_role="checkpoint" in roles, scene=scene)
    if config and source:
        M.record_source(mem, config, source, data_root, now)


def setup_fit(c: Command, s: M.Setup) -> tuple[bool, str, list[str]]:
    """Does a setup fit a command: (fits, why not, the roles Load would fill)."""
    roles = {p.role: p for p in c.params if p.role}
    if "config" not in roles and "checkpoint" not in roles:
        return False, f"'{c.title}' takes no config or checkpoint", []
    src_p = roles.get("source")
    fixed = FIXED_SOURCE.get(c.id)
    src = s["source"]
    why = ""
    if src and src_p is not None and src not in src_p.choices:
        why = f"'{c.title}' has no {SOURCE_NAMES.get(src, src)} source"
    elif src and src_p is None and fixed and src != fixed:
        why = f"'{c.title}' always reads {SOURCE_NAMES.get(fixed, fixed)} data"
    applies: list[str] = []
    if "config" in roles and s["config"]:
        applies.append("config")
    if "checkpoint" in roles and (s["checkpoint"] or s["checkpoint_role"]):   # "" = the env.local.sh default
        applies.append("checkpoint")
    if src_p is not None and src in src_p.choices:
        applies.append("source")
    if "data_root" in roles and src == "local" and not why:
        applies.append("data_root")
    if "scene_file" in roles and src == "scene" and s["scene"] and not why:
        applies.append("scene_file")
    if "split" in roles and s["split"]:
        applies.append("split")
    if "split_sha" in roles:
        applies.append("split_sha")
    if not why and not any(r in applies for r in ("config", "checkpoint")):
        why = f"nothing in this setup applies to '{c.title}'"
    return not why, why, applies


def when_holds(when: str, env: dict[str, str]) -> bool:
    """Does a Param's ``when`` ("NAME=a|b" or "NAME!=a|b") hold for the checked values ``env``? An empty ``when`` always."""
    if not when:
        return True
    name, neg, rest = when.partition("!=")
    if not neg:
        name, _eq, rest = when.partition("=")
    return (env.get(name, "").strip() in rest.split("|")) != bool(neg)


# ------------------------------------------------------------------ environment / paths
def posix_ok() -> tuple[bool, str]:
    if os.name != "posix" or _killpg is None:
        return False, "starting commands needs Linux (POSIX process groups); this backend runs on " + os.name
    return True, ""


def read_env_local(path: str) -> dict[str, str]:
    """`export NAME=value` lines of commands/env.local.sh, parsed (never executed)."""
    out: dict[str, str] = {}
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                m = _EXPORT_RE.match(line)
                if m:
                    out[m.group(1)] = next((g for g in m.groups()[1:] if g is not None), "")
    except OSError:
        pass
    return out


def _expand(v: str, ws: str) -> str:
    v = os.path.expandvars(os.path.expanduser(v)) if v else v
    return v if not v or os.path.isabs(v) else os.path.join(ws, v)


def _alive_group(pgid: int) -> bool:
    if _killpg is None:
        return False
    try:
        _killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:   # exists, someone else's
        return True
    except OSError:
        return False


def _alive_pid(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except OSError:
        return True


def _tail(path: str, n_bytes: int = 4096) -> str:
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - n_bytes))
            return f.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


@dataclass
class Job:
    id: str
    command: str
    script: str
    params: dict
    pid: int
    started: float
    out_path: str
    proc: subprocess.Popen | None = field(default=None, repr=False)
    run_dir: str = ""
    stopping: bool = False


class Launcher:
    def __init__(self, workspace_root: str, own_pgid: int | None = None):
        self.ws = workspace_root
        self.commands_dir = os.path.join(workspace_root, "commands")
        self.own_pgid = own_pgid if own_pgid is not None else (_getpgid(0) if _getpgid is not None else -1)
        self.jobs: dict[str, Job] = {}
        self.stopping: set[str] = set()
        self._lock = threading.Lock()
        self._capinfo: dict[str, tuple[float, dict]] = {}   # capture folder -> (manifest mtime, frames / state)
        self._ds: dict[str, dict] = {}   # "config\ndata_root" -> data source lookup (data_source)
        self._ckscan = B.CheckpointScanner()   # newest checkpoints (checkpoints)
        self._roots_memo: tuple[float, B.BrowseRoots] | None = None   # browse_roots(), a few seconds
        self._mem = M.MemoryStore(self._memory_path)   # form_memory.json: every change under its own lock
        self._path_status = M.PathStatus()             # do the files of the setups still exist (setups)
        self.grace_s = float(os.environ.get("STOP_GRACE_S") or self.env_local().get("STOP_GRACE_S") or 20)

    # ------------------------------------------------------------ paths
    def env_local(self) -> dict[str, str]:
        return read_env_local(os.path.join(self.commands_dir, "env.local.sh"))

    def runs_root(self) -> str:
        v = os.environ.get("COMMAND_RUNS_ROOT") or self.env_local().get("COMMAND_RUNS_ROOT") or ""
        return _expand(v, self.ws) if v else os.path.join(self.ws, "artifacts", "command_runs")

    def export_runs_dir(self) -> str:
        return os.path.join(self.ws, "artifacts", "runs")

    # ------------------------------------------------------------ catalog
    # ------------------------------------------------------------ file browser (launcher_browse.py)
    def browse_roots(self) -> B.BrowseRoots:
        """The folders the file browser may show: those of env.local.sh and recent path values, the
        ``model.checkpoint_roots`` setting, home and artifacts/."""
        now = time.monotonic()
        memo = self._roots_memo
        if memo is not None and now - memo[0] < BROWSE_ROOTS_TTL_S:   # a hung mount among the roots slows one request, not all
            return memo[1]
        env = self.env_local()
        memory = self.form_memory()
        recent = memory["recent"]
        params = {(p.name, p.kind) for c in CATALOG for p in c.params if p.kind in BROWSE_KINDS}
        params |= {("COMMAND_RUNS_ROOT", "dir")}
        order = sorted(params)
        cands: list[tuple[str, str, str]] = []
        for name, kind in order:
            v = env.get(name, "")
            if v:
                cands.append((f"env.local.sh:{name}", _expand(v, self.ws), kind))
        for name, kind in order:
            for v in recent.get(name) or []:
                if isinstance(v, str) and v.strip():
                    cands.append((f"recent:{name}", _expand(v.strip(), self.ws), kind))
        for st in memory["setups"]:   # the checkpoints / data folders of recent setups (also shared by other commands)
            if st["checkpoint"]:
                cands.append(("recent:setup", st["checkpoint"], "file"))
            if st["data_root"]:
                cands.append(("recent:setup", st["data_root"], "dir"))
            if st["scene"]:
                cands.append(("recent:setup", st["scene"], "file"))
        extra = setting_list("model.checkpoint_roots")
        ckpt_dir = setting_text("mf.checkpoint_dir")      # the Model Forensic tab's checkpoint folder is a quick place of the file browser too
        if ckpt_dir and ckpt_dir not in extra:
            extra = [*extra, ckpt_dir]
        info = B.browse_roots(self.ws, cands, extra, os.path.expanduser("~"))
        self._roots_memo = (time.monotonic(), info)
        return info

    def browse(self, path: str, **opts: Any) -> dict[str, Any]:
        """One folder of the file browser (``opts``: see launcher_browse.list_dir)."""
        roots = [r["path"] for r in self.browse_roots()["roots"] if r["exists"]]
        return B.list_dir(B.expand_user_path(path, self.ws) if path.strip() else "", roots, **opts)

    def checkpoints(self, refresh: bool = False) -> dict[str, Any]:
        """The newest checkpoints under the browse roots (background scan, cached)."""
        info = self.browse_roots()
        return self._ckscan.get([r for r in info["roots"] if r["exists"]], info["seeds"], refresh)

    # ------------------------------------------------------------ form memory
    def _memory_path(self) -> str:
        return os.path.join(self.runs_root(), "_launcher", FORM_MEMORY)

    def form_memory(self) -> M.FormMemory:
        """The memory file (launcher_memory.py), validated; empty when missing, a damaged file is set aside."""
        return self._mem.read()

    def remember(self, command_id: str, values: dict[str, Any], env: dict[str, str] | None = None) -> None:
        """Keep a Start: the form's starting values next time, the recent values per field and, with ``env`` (the
        checked values ``build`` returned: absolute paths), the Recent setup the Start used."""
        c = _BY_ID.get(command_id)
        if c is None or c.hidden or not isinstance(values, dict):
            return
        now = time.time()

        def apply(mem: M.FormMemory) -> None:
            last: dict[str, str] = {}
            for p in c.params:
                v = values.get(p.name)
                if not isinstance(v, str) or any(ch in v for ch in "\0\n\r"):
                    continue
                last[p.name] = v
                v = v.strip()
                if v and p.kind in RECENT_KINDS:
                    rec = [x for x in mem["recent"].get(p.name, []) if x != v]
                    mem["recent"][p.name] = [v, *rec][:RECENT_MAX]
            mem["last"][command_id] = last
            mem["last_at"][command_id] = now
            if env is not None:
                _record_setup(mem, c, env, now)

        try:
            self._mem.update(apply, quiet=True)
        except OSError as e:   # unreadable memory: it is left as it is (never overwritten), the Start goes on
            log.warning("form memory not updated: %s", e)
        self._roots_memo = None   # recent values are browse roots

    # ------------------------------------------------------------ recent setups
    def setups(self, command_id: str) -> dict[str, Any]:
        """The Recent setups for the form of one command: pinned first, then newest first, each with whether its
        files still exist (checked here, within a time budget, never in the catalog) and whether it fits the command."""
        c = _BY_ID.get(command_id)
        if c is None or c.hidden:
            raise NotFound(f"unknown command {command_id!r}")
        mem = self._mem.read()
        rows = sorted(mem["setups"], key=lambda s: not s["pinned"])   # pinned first; the list is newest first
        checks: list[tuple[str, str]] = []
        for s in rows:
            if s["checkpoint"]:
                checks.append(("file", s["checkpoint"]))
            if s["data_root"]:
                checks.append(("dir", s["data_root"]))
            if s["scene"]:
                checks.append(("file", s["scene"]))
        found = self._path_status.check(checks)
        items: list[dict[str, Any]] = []
        for s in rows:
            fits, why, applies = setup_fit(c, s)
            items.append({**s, "fits": fits, "why": why, "applies": applies, "status": {
                "checkpoint": found[("file", s["checkpoint"])] if s["checkpoint"] else "default",
                "data_root": found[("dir", s["data_root"])] if s["data_root"] else "n/a",
                "scene": found[("file", s["scene"])] if s["scene"] else "n/a"}})
        return {"items": items, "max": M.SETUPS_MAX, "pin_max": M.SETUPS_PIN_MAX}

    def pin_setup(self, setup_id: str, pinned: bool) -> dict[str, Any]:
        try:
            item = self._mem.update(lambda mem: M.pin(mem, setup_id, pinned))
        except M.UnknownSetupError:
            raise NotFound(f"no recent setup {setup_id!r}") from None
        except M.PinLimitError:
            raise BadRequest(f"at most {M.SETUPS_PIN_MAX} setups can be pinned: unpin one first") from None
        except OSError as e:
            raise BadRequest(f"could not save the memory: {e}") from None
        return {"ok": True, "item": dict(item)}

    def forget_setups(self, setup_id: str = "", everything: bool = False, pinned_too: bool = False) -> dict[str, Any]:
        if not setup_id and not everything:
            raise BadRequest("forget: an id, or all")
        try:
            n = self._mem.update(lambda mem: M.forget(mem, [setup_id] if setup_id else None, everything=everything,
                                                      pinned_too=pinned_too))
        except OSError as e:
            raise BadRequest(f"could not save the memory: {e}") from None
        self._roots_memo = None
        return {"ok": True, "removed": n}

    def import_sources(self, sources: object) -> dict[str, Any]:
        """One-time migration of a browser's own 'Source per config' memory into the memory file."""
        if not isinstance(sources, dict) or len(sources) > M.SOURCE_MAX:
            raise BadRequest(f"source_by_config: an object with at most {M.SOURCE_MAX} entries")
        clean = {k: v for k, v in sources.items() if isinstance(k, str) and isinstance(v, str)}
        try:
            n = self._mem.update(lambda mem: M.import_sources(mem, clean, MIGRATED_SOURCES))
        except OSError as e:
            raise BadRequest(f"could not save the memory: {e}") from None
        return {"ok": True, "imported": n}

    def catalog(self) -> dict:
        env = self.env_local()
        mem = self.form_memory()
        ok, why = posix_ok()
        cmds = []
        for c in CATALOG:
            if not os.path.isfile(os.path.join(self.commands_dir, c.script)):
                continue
            ps = []
            for p in c.params:
                from_set = setting_default(p.name)
                from_env = env.get(p.name) if from_set is None else from_set
                ps.append({"name": p.name, "label": p.label, "kind": p.kind, "required": p.required, "help": p.help,
                           "choices": list(p.choices), "advanced": p.advanced, "labels": list(p.labels),
                           "replaces": list(p.replaces),
                           "default": from_env if from_env is not None else p.default,
                           "default_source": "Settings" if from_set is not None else
                           "env.local.sh" if from_env is not None else "script",
                           "setting": PARAM_SETTINGS.get(p.name),
                           "role": p.role, "when": p.when, "browse": p.browse, "by_run": p.by_run,
                           "minus_one": p.minus_one, "min_value": p.min_value, "max_value": p.max_value,
                           "last": (mem["last"].get(c.id) or {}).get(p.name),
                           "recent": list(mem["recent"].get(p.name) or [])[:RECENT_MAX] if p.kind in RECENT_KINDS else []})
            cmds.append({"id": c.id, "script": c.script, "title": c.title, "group": c.group,
                         "description": c.description, "needs": list(c.needs), "duration": c.duration,
                         "opens": c.opens, "hidden": c.hidden, "last_at": mem["last_at"].get(c.id), "params": ps})
        runs = []
        with contextlib.suppress(OSError):
            runs = sorted(n for n in os.listdir(self.export_runs_dir())
                          if os.path.isfile(os.path.join(self.export_runs_dir(), n, "manifest.json")))
        return {"commands": cmds, "can_launch": ok, "reason": why, "env_local": os.path.isfile(
            os.path.join(self.commands_dir, "env.local.sh")), "runs_root": self.runs_root(), "export_runs": runs,
            "grace_s": self.grace_s, "source_by_config": mem["source_by_config"], "migrated": mem["migrated"]}

    # ------------------------------------------------------------ validation
    def check_value(self, p: Param, raw) -> str:
        v = "" if raw is None else str(raw).strip()
        if any(ch in v for ch in "\0\n\r"):
            raise BadRequest(f"{p.label}: control characters are not allowed")
        if not v:
            if p.required:
                raise BadRequest(f"{p.label} is required")
            return ""
        k = p.kind
        if k == "config":
            if not re.fullmatch(r"[A-Za-z0-9_.-]{1,120}", v):
                raise BadRequest(f"{p.label}: letters, digits, _ . - only")
        elif k == "split":
            if not re.fullmatch(r"[A-Za-z0-9_]{1,40}", v):
                raise BadRequest(f"{p.label}: letters, digits and _ only")
        elif k == "int":
            if not re.fullmatch(r"-1|\d{1,6}" if p.minus_one else r"\d{1,10}" if p.max_value else r"\d{1,6}", v):
                raise BadRequest(f"{p.label}: a whole number" + (" (or -1 = all)" if p.minus_one else ""))
            if p.max_value and int(v) > p.max_value:
                raise BadRequest(f"{p.label}: at most {p.max_value}")
            if p.min_value and 0 <= int(v) < p.min_value:
                raise BadRequest(f"{p.label}: at least {p.min_value}")
        elif k == "sequences":
            if not re.fullmatch(r"[A-Za-z0-9_.,:-]{1,2000}", v):
                raise BadRequest(f"{p.label}: a number or comma-separated sequence names")
        elif k == "bool":
            v = "1" if v.lower() in ("1", "true", "yes", "on") else ""
        elif k == "preset":
            if v not in p.choices:
                raise BadRequest(f"{p.label}: one of {', '.join(x for x in p.choices if x) or 'none'}")
        elif k == "json":
            if len(v) > 8000:
                raise BadRequest(f"{p.label}: at most 8000 characters")
            try:
                if not isinstance(json.loads(v), list):
                    raise ValueError
            except ValueError:
                raise BadRequest(f"{p.label}: a JSON list, e.g. [{{\"op\": \"top_k\", \"value\": 100}}]") from None
        elif k == "name":
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,119}", v):
                raise BadRequest(f"{p.label}: letters, digits, _ . - only")
        elif k == "parallel":
            v = v.lower()
            if v != "auto" and not (re.fullmatch(r"\d{1,2}", v) and 1 <= int(v) <= 32):
                raise BadRequest(f"{p.label}: auto or a number 1-32")
        elif k == "choice":
            if v not in p.choices:
                raise BadRequest(f"{p.label}: one of {', '.join(p.choices)}")
        elif k == "radar_filter":
            try:
                v = PF.to_text(PF.parse(v))
            except PF.FilterError as e:
                raise BadRequest(f"{p.label}: {e}") from None
        elif k == "sha":
            items = [x.strip() for x in v.replace(";", ",").replace(" ", ",").split(",") if x.strip()]
            if not items or not all(re.fullmatch(r"[0-9A-Za-z_-]{7,128}", x) for x in items):
                raise BadRequest(f"{p.label}: comma-separated SHAs (7-128 letters, digits, - or _)")
            v = ",".join(dict.fromkeys(items))
        elif k == "stages":
            v = v.upper().replace(" ", "")
            if not re.fullmatch(r"S\d{1,2}(,S\d{1,2}){0,15}", v):
                raise BadRequest(f"{p.label}: e.g. S3 or S3,S5")
        elif k == "run":
            if not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", v) or v.startswith((".", "_")) or not os.path.isdir(
                    os.path.join(self.export_runs_dir(), v)):
                raise BadRequest(f"{p.label}: no exported run {v!r} in artifacts/runs")
        elif k in ("file", "dir", "python", "path"):
            if len(v) > 4096:
                raise BadRequest(f"{p.label}: path too long")
            full = _expand(v, self.ws)
            if k == "dir" and not os.path.isdir(full):
                raise BadRequest(f"{p.label}: folder not found: {full}")
            if k == "file" and not os.path.isfile(full):
                raise BadRequest(f"{p.label}: file not found: {full}")
            if k == "python" and not (os.path.isfile(full) and os.access(full, os.X_OK)):
                raise BadRequest(f"{p.label}: not an executable file: {full}")
            v = full
        else:  # pragma: no cover - catalog error
            raise BadRequest(f"unknown parameter kind {k!r}")
        return v

    def _export_model(self, run: str) -> dict | None:
        """``manifest.model`` of an exported run (artifacts/runs/<run>); None when it cannot be read."""
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", run or "") or run.startswith((".", "_")):
            return None
        try:
            with open(os.path.join(self.export_runs_dir(), run, "manifest.json"), encoding="utf-8") as fh:
                model = json.load(fh).get("model")
        except (OSError, ValueError, AttributeError):
            return None
        return model if isinstance(model, dict) else None

    def replay_presets(self, run: str) -> dict:
        """Which head-only re-run presets the run's sensors allow ({groups, presets: {name: {ok, reason}}})."""
        for c in CATALOG:
            for p in c.params:
                if p.by_run:
                    return {"run": run, **RP.for_run(self._export_model(run), p.choices)}
        raise NotFound("no command filters its choices by run")

    def build(self, command_id: str, values: dict) -> tuple[Command, list[str], dict[str, str]]:
        c = _BY_ID.get(command_id)
        if c is None or not os.path.isfile(os.path.join(self.commands_dir, c.script)):
            raise NotFound(f"unknown command {command_id!r}")
        if not isinstance(values, dict):
            raise BadRequest("params must be an object")
        unknown = set(values) - {p.name for p in c.params}
        if unknown:
            raise BadRequest(f"unknown parameter(s) for {c.id}: {', '.join(sorted(unknown))}")
        env_local = self.env_local()
        args: dict[int, str] = {}
        env: dict[str, str] = {}
        # either / or: a chosen preset sets the parameters it replaces; their form values never reach the script
        replaced: set[str] = set()
        for p in c.params:
            if p.kind == "preset" and str(values.get(p.name, env_local.get(p.name, p.default)) or "").strip():
                replaced |= set(p.replaces)
        for p in c.params:
            if p.name in replaced:
                env[p.name] = ""
                continue
            if p.when and not when_holds(p.when, env):   # a field of another Source: not sent, never required
                if p.name.startswith("ARG:"):
                    args[int(p.name[4:])] = ""
                else:
                    env[p.name] = ""
                continue
            from_set = setting_default(p.name)
            raw = values.get(p.name, from_set if from_set is not None else env_local.get(p.name, p.default))
            v = self.check_value(p, raw)
            if p.by_run and v:   # refused at start: the choice needs a sensor the chosen run does not have
                why = RP.problem(v, self._export_model(str(values.get(p.by_run, env_local.get(p.by_run, "")) or "").strip()))
                if why:
                    raise BadRequest(f"{p.label} {v}: {why}")
            if p.name.startswith("ARG:"):
                args[int(p.name[4:])] = v
            else:
                assert VAR_RE.match(p.name)
                env[p.name] = v
        if env.get("EVAL_DATA") == "scene" and "EVAL_SCENE" in env and not env["EVAL_SCENE"]:
            raise BadRequest("Recording is required when the Source is Recording (.scene)")
        argv = [args[i] for i in sorted(args)]
        while argv and argv[-1] == "":   # an empty optional trailing argument is left out (script default)
            argv.pop()
        return c, argv, env

    def preview(self, command_id: str, values: dict) -> dict:
        c, argv, env = self.build(command_id, values)
        return {"command": c.id, "terminal": shell_line(c.script, argv, env)}

    # ------------------------------------------------------------ start
    def running_runs(self) -> list[dict]:
        return [r for r in self.runs(limit=200)["runs"] if r["status"] in ("running", "stopping")]

    def start(self, command_id: str, values: dict, force: bool = False) -> dict:
        ok, why = posix_ok()
        if not ok:
            raise Forbidden(why)
        c, argv, env = self.build(command_id, values)
        if "gpu" in c.needs and not force:
            busy = [r for r in self.running_runs() if r.get("gpu")]
            if busy:
                raise BadRequest(f"a GPU command is already running ({busy[0]['name']}); stop it first or start "
                                 f"with force")
        out_dir = os.path.join(self.runs_root(), "_launcher")
        os.makedirs(out_dir, exist_ok=True)
        jid = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
        out_path = os.path.join(out_dir, jid + ".out")
        full_env = {k: v for k, v in os.environ.items() if k not in _INHERITED_RUN_VARS}
        full_env.update(env)
        full_env.update(perf_launch_env(full_env))   # perf.mode -> GTDEBUG_PROFILE (the environment wins)
        full_env.update(config_launch_env(os.path.join(out_dir, jid + ".config.json")))
        full_env["GTWB_LAUNCH_VARS"] = " ".join(sorted(env))
        full_env["GTWB_LAUNCHED_BY"] = "workbench"
        full_env["GTWB_LAUNCH_JOB"] = jid
        full_env["PYTHONUNBUFFERED"] = "1"
        params = {**env, **{f"ARG:{i + 1}": a for i, a in enumerate(argv)}}
        # what was started, for "Re-run" (the run folder's env.txt names the job)
        with contextlib.suppress(OSError), open(os.path.join(out_dir, jid + ".json"), "w", encoding="utf-8") as fh:
            json.dump({"job": jid, "command": c.id, "params": params, "started": time.time()}, fh, indent=1)

        def _child_setup():   # Ctrl-C (SIGINT) must reach the run even if the backend was started with it ignored
            signal.signal(signal.SIGINT, signal.SIG_DFL)

        with open(out_path, "wb") as out:
            proc = subprocess.Popen(["sh", os.path.join(self.commands_dir, c.script), *argv], cwd=self.ws,
                                    env=full_env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                    start_new_session=True, preexec_fn=_child_setup, close_fds=True)
        job = Job(jid, c.id, c.script, params, proc.pid, time.time(), out_path, proc)
        with self._lock:
            self.jobs[jid] = job
        threading.Thread(target=self._reap, args=(job,), daemon=True, name=f"launcher-{jid}").start()
        try:   # the run is going: remembering it (next form's values, its setup) must never fail the Start
            self.remember(c.id, values, env)
        except Exception:
            log.exception("form memory: remembering the start of %s failed", c.id)
        return {"job": jid, "pid": proc.pid, "group": proc.pid, "terminal": shell_line(c.script, argv, env)}

    def _reap(self, job: Job) -> None:
        if job.proc is not None:
            job.proc.wait()

    def _job_run_dir(self, job: Job) -> str:
        if job.run_dir:
            return job.run_dir
        m = re.search(r"^run folder: (\S+)", _read_head(job.out_path, 65536), re.M)
        if m and os.path.isdir(m.group(1)):
            job.run_dir = m.group(1)
        return job.run_dir

    # ------------------------------------------------------------ runs
    def _run_row(self, d: str, name: str) -> dict:
        m = RUN_NAME_RE.match(name)
        script = m.group(3) if m else name
        started = None
        if m:
            try:
                started = time.mktime(time.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S"))
            except ValueError:
                started = None
        row: dict = {"name": name, "script": script, "started": started, "path": d}
        cmd = next((c for c in CATALOG if c.script.rsplit(".", 1)[0] == script), None)
        row["command"] = cmd.id if cmd else None
        row["title"] = cmd.title if cmd else script
        row["gpu"] = bool(cmd and "gpu" in cmd.needs)
        row["opens"] = (cmd.opens if cmd else "") or "player"
        pid = pgid = None
        try:
            with open(os.path.join(d, "pid"), encoding="utf-8") as f:
                parts = f.read().split()
            pid, pgid = int(parts[0]), int(parts[1])
        except (OSError, ValueError, IndexError):
            pass
        row["pid"], row["group"] = pid, pgid
        rc = None
        try:
            with open(os.path.join(d, "exit_code"), encoding="utf-8") as f:
                rc = int(f.read().strip() or "1")
        except (OSError, ValueError):
            pass
        row["exit_code"] = rc
        log = os.path.join(d, "log.txt")
        try:
            st = os.stat(log)
            row["log_bytes"], row["updated"] = st.st_size, st.st_mtime
        except OSError:
            row["log_bytes"], row["updated"] = 0, None
        group_alive = bool(pgid and _alive_group(pgid))
        alive = bool(group_alive and pid and _alive_pid(pid))
        if name in self.stopping and group_alive:
            status = "stopping"
        elif rc is not None:
            status = {0: "ok", 130: "interrupted", 143: "stopped"}.get(rc, "failed")
        elif alive:
            status = "running"
        elif pgid:
            status = "lost"        # no exit code and nothing running: killed hard or machine restarted
        else:
            status = "unknown"     # a run folder from before pid files existed
        row["status"] = status
        row["is_workbench"] = bool(pgid and pgid == self.own_pgid and alive)
        tail = _tail(log, 8192)
        lines = [ln for ln in tail.splitlines() if ln.strip()]
        row["last_line"] = lines[-1][-300:] if lines else ""
        hb = [ln for ln in lines if "[heartbeat]" in ln]
        row["heartbeat"] = hb[-1] if hb else ""
        prog = [ln for ln in lines if _FRAME_LINE.search(ln)]
        row["progress_line"] = _short_progress(prog[-1]) if prog else ""
        plans = [ln for ln in lines if "plan: " in ln]
        row["plan"] = plans[-1].split("plan: ", 1)[1][:200] if plans else ""
        fm = re.findall(r"frames written: (\d+)", tail)
        row["frames_written"] = int(fm[-1]) if fm else None
        om = re.findall(r"open it: .*? tab, run (\S+)", tail)
        row["export_run"] = om[-1] if om else None
        if row["export_run"] is None:
            lm = re.findall(r"--run_id (\S+)|--run-id (\S+)", _read_head(os.path.join(d, "command.txt")))
            for a, b in lm:
                cand = a or b
                if cand and os.path.isfile(os.path.join(self.export_runs_dir(), cand, "manifest.json")):
                    row["export_run"] = cand
        caps = self.validation_captures(d)
        row["captures"] = [c["name"] for c in caps]
        row["capture_info"] = [{k: c[k] for k in ("name", "label", "about", "opens", "frames", "sequences", "state")}
                               for c in caps]
        row["capture_pick"] = caps[0]["name"] if caps else None
        lj = re.search(r"^launch_job:\s+(\S+)", _read_head(os.path.join(d, "env.txt")), re.M)
        if lj:
            row["job"] = lj.group(1)
        row["rerun"] = bool(row.get("job") and self._launch_record(row["job"]) and row["command"] in _BY_ID)
        rep = os.path.join(d, "report")
        files = []
        if os.path.isdir(rep):
            for root, _dirs, fns in os.walk(rep):
                for fn in fns:
                    if fn.lower().endswith((".md", ".txt", ".json", ".html", ".log", ".csv")):
                        files.append(os.path.relpath(os.path.join(root, fn), d).replace(os.sep, "/"))
                if len(files) > 50:
                    break
        row["report_files"] = sorted(files)[:50]
        return row

    def runs(self, limit: int = 50) -> dict:
        root = self.runs_root()
        rows = []
        try:
            names = sorted((n for n in os.listdir(root) if RUN_NAME_RE.match(n)), reverse=True)
        except OSError:
            names = []
        for n in names[:max(1, min(limit, 500))]:
            d = os.path.join(root, n)
            if os.path.isdir(d) and not os.path.islink(d):
                rows.append(self._run_row(d, n))
        # jobs started here that never reached a run folder (e.g. a missing setting), still listed with their output
        claimed = {r["path"] for r in rows}
        jobs = []
        with self._lock:
            js = list(self.jobs.values())
        for j in js:
            rd = self._job_run_dir(j)
            if rd and rd in claimed:
                for r in rows:
                    if r["path"] == rd:
                        r["job"] = j.id
                continue
            rc = j.proc.poll() if j.proc is not None else None
            out = _tail(j.out_path, 4000)
            last = next((ln for ln in reversed(out.splitlines()) if ln.strip()), "")
            cmd = _BY_ID.get(j.command)
            status = ("stopping" if j.stopping else "starting") if rc is None else ("ok" if rc == 0 else "failed")
            jobs.append({"job": j.id, "command": j.command, "script": j.script, "started": j.started,
                         "title": cmd.title if cmd is not None else j.script, "status": status, "exit_code": rc,
                         "group": j.pid if rc is None else None, "last_line": last[-300:], "output": out})
        return {"runs": rows, "jobs": jobs, "root": root, "now": time.time()}

    # ------------------------------------------------------------ re-run, sizes, delete
    def _launch_record(self, jid: str) -> dict | None:
        if not re.fullmatch(r"[0-9]{8}_[0-9]{6}_[0-9a-f]{6}", str(jid or "")):
            return None
        try:
            with open(os.path.join(self.runs_root(), "_launcher", jid + ".json"), encoding="utf-8") as fh:
                rec = json.load(fh)
        except (OSError, ValueError):
            return None
        return rec if isinstance(rec, dict) else None

    def rerun(self, name: str, force: bool = False) -> dict:
        """Start the command of a run again with the same options (runs started from Run Control)."""
        d = self.resolve_run(name)
        row = self._run_row(d, name)
        rec = self._launch_record(row.get("job") or "")
        if rec is None or rec.get("command") not in _BY_ID:
            raise BadRequest("this run was not started from Run Control (no saved options); start it from the form")
        return self.start(str(rec["command"]), dict(rec.get("params") or {}), force=force)

    def _data_items(self, d: str, row: dict) -> list[dict]:
        """What a run produced outside its run folder: the exported bundle, a validation's work folder and the links
        Run Control made for its captures. Only paths inside <workspace>/artifacts (never the runs folder itself)."""
        arts = os.path.realpath(os.path.join(self.ws, "artifacts"))
        runs_dir = os.path.realpath(self.export_runs_dir())
        out: list[dict] = []

        def add(path: str, kind: str, label: str) -> None:
            real = os.path.realpath(path)
            if os.path.islink(path):
                out.append({"path": path, "kind": "link", "label": label, "bytes": 0})
                return
            if not os.path.isdir(real) or not real.startswith(arts + os.sep) or real in (arts, runs_dir):
                return
            out.append({"path": real, "kind": kind, "label": label, "bytes": None})

        if row.get("export_run"):
            add(os.path.join(self.export_runs_dir(), row["export_run"]), "bundle", f"exported run {row['export_run']}")
        m = re.search(r"work folder:\s+(\S+)", _read_head(os.path.join(d, "log.txt"), 65536))
        if m and os.path.isdir(m.group(1)):
            work = os.path.realpath(m.group(1))
            add(work, "captures", f"validation captures {os.path.basename(work)}")
            base = os.path.basename(work) + "."
            with contextlib.suppress(OSError):
                for n in os.listdir(self.export_runs_dir()):
                    p = os.path.join(self.export_runs_dir(), n)
                    if n.startswith(base) and os.path.islink(p):
                        add(p, "link", f"workbench link {n}")
        return out

    def run_sizes(self, name: str) -> dict:
        d = self.resolve_run(name)
        row = self._run_row(d, name)
        items = self._data_items(d, row)
        for it in items:
            if it["bytes"] is None:
                it["bytes"] = _dir_bytes(it["path"])
        shared = 0
        if row.get("export_run"):
            shared = sum(1 for r in self.runs(limit=500)["runs"]
                         if r["name"] != name and r.get("export_run") == row["export_run"])
        return {"run": name, "status": row["status"], "run_folder_bytes": _dir_bytes(d), "data": items,
                "export_shared_with": shared,
                "protected": row["status"] in ("running", "stopping") or bool(row.get("is_workbench"))}

    def delete(self, names: list[str], include_data: bool = False, dry_run: bool = True) -> dict:
        """Delete run folders (and with include_data what they produced). Dry run first: same answer, nothing
        removed. Running runs and the workbench's own run are never deleted."""
        if not isinstance(names, list) or not names or len(names) > 500:
            raise BadRequest("runs: a list of 1..500 run names")
        done, skipped = [], []
        total = 0
        for name in names:
            try:
                info = self.run_sizes(str(name))
            except NotFound as e:
                skipped.append({"run": name, "reason": str(e)})
                continue
            if info["protected"]:
                skipped.append({"run": name, "reason": f"{info['status']} (or the workbench itself): stop it first"})
                continue
            items = [{"path": self.resolve_run(name), "kind": "run_folder", "label": "run folder",
                      "bytes": info["run_folder_bytes"]}]
            if include_data:
                items += info["data"]
            size = sum(int(it["bytes"] or 0) for it in items)
            total += size
            if not dry_run:
                for it in items:
                    p = it["path"]
                    if it["kind"] == "link" or os.path.islink(p):
                        with contextlib.suppress(OSError):
                            os.unlink(p)
                    else:
                        shutil.rmtree(p, ignore_errors=True)
            done.append({"run": name, "bytes": size, "items": [{k: it[k] for k in ("kind", "label", "bytes")}
                                                               for it in items],
                         "export_shared_with": info["export_shared_with"] if include_data else 0})
        return {"dry_run": dry_run, "include_data": include_data, "runs": done, "skipped": skipped,
                "total_bytes": total}

    # ------------------------------------------------------------ validation captures in the workbench
    def validation_captures(self, d: str) -> list[dict]:
        """Bundles a validation run wrote to its work folder (logged as "work folder: <path>"), newest layout:
        <work>/<capture>/manifest.json; internal ones (``_*``) are left out."""
        m = re.search(r"work folder:\s+(\S+)", _read_head(os.path.join(d, "log.txt"), 65536))
        if not m or not os.path.isdir(m.group(1)):
            return []
        work = os.path.realpath(m.group(1))
        out = []
        try:
            names = sorted(os.listdir(work))
        except OSError:
            return []
        for n in names:
            if n.startswith(("_", ".")) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,60}", n):
                continue
            if os.path.isfile(os.path.join(work, n, "manifest.json")):
                label, about, opens = VALIDATION_CAPTURES.get(n, (n.replace("_", " ").capitalize(), "", "detections"))
                out.append({"name": n, "path": os.path.join(work, n), "work": work, "label": label, "about": about,
                            "opens": opens, **self._capture_stats(os.path.join(work, n))})
        # the one to open first (an everyday level that finished), then the known ones in order, then the rest
        rank = {n: i for i, n in enumerate(CAPTURE_PREFERENCE)}
        known = list(VALIDATION_CAPTURES)
        out.sort(key=lambda c: (c["state"] == "failed" or not c["frames"],
                                rank.get(c["name"], len(rank)),
                                known.index(c["name"]) if c["name"] in known else len(known), c["name"]))
        return out

    def _capture_stats(self, path: str) -> dict:
        """Frames / sequences / state of a capture (cached by the manifest's mtime: the runs list polls)."""
        man = os.path.join(path, "manifest.json")
        try:
            mt = os.path.getmtime(man)
        except OSError:
            return {"frames": 0, "sequences": 0, "state": "missing"}
        hit = self._capinfo.get(path)
        if hit and hit[0] == mt:
            return hit[1]
        frames = seqs = 0
        state = "finished"
        try:
            with open(man, encoding="utf-8") as fh:
                m = json.load(fh)
            for s in (m.get("sequences") or []) if isinstance(m, dict) else []:
                seqs += 1
                frames += len(s.get("frames") or []) if isinstance(s, dict) else 0
        except (OSError, ValueError, AttributeError):
            state = "unreadable"
        try:
            with open(os.path.join(path, "progress.json"), encoding="utf-8") as fh:
                st = (json.load(fh) or {}).get("state")
            if isinstance(st, str) and st:
                state = st
        except (OSError, ValueError, AttributeError):
            pass
        info = {"frames": frames, "sequences": seqs, "state": state}
        self._capinfo[path] = (mt, info)
        return info

    def open_capture(self, name: str, capture: str) -> dict:
        """Make a validation capture a workbench run: a link artifacts/runs/<work folder name>.<capture> -> the
        capture (nothing is copied; the link is skipped by the store once the capture is deleted)."""
        d = self.resolve_run(name)
        cap = next((c for c in self.validation_captures(d) if c["name"] == capture), None)
        if cap is None:
            raise NotFound(f"run {name} has no capture {capture!r}")
        run_id = f"{os.path.basename(cap['work'])}.{capture}"[:128]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", run_id):
            raise BadRequest(f"cannot name the capture {run_id!r}")
        runs = self.export_runs_dir()
        os.makedirs(runs, exist_ok=True)
        link = os.path.join(runs, run_id)
        target = os.path.realpath(cap["path"])
        if os.path.realpath(link) == target and os.path.isfile(os.path.join(link, "manifest.json")):
            return {"run_id": run_id, "linked": False}
        if os.path.lexists(link):
            if not os.path.islink(link):
                raise BadRequest(f"artifacts/runs/{run_id} exists and is not a link; not replacing it")
            os.unlink(link)
        if os.path.realpath(os.path.dirname(target)) == os.path.realpath(runs) and os.path.basename(target) == run_id:
            return {"run_id": run_id, "linked": False}
        try:
            os.symlink(target, link, target_is_directory=True)
        except OSError as e:
            raise BadRequest(f"could not link the capture into artifacts/runs ({e}); use "
                             f"sh commands/61_workbench_validation.sh instead") from e
        return {"run_id": run_id, "linked": True}

    def resolve_run(self, name: str) -> str:
        if not isinstance(name, str) or not RUN_NAME_RE.match(name):
            raise NotFound(f"unknown run {name!r}")
        d = os.path.join(self.runs_root(), name)
        if not os.path.isdir(d):
            raise NotFound(f"unknown run {name!r}")
        return d

    def log(self, name: str, offset: int = -1, max_bytes: int = MAX_LOG_CHUNK) -> dict:
        d = self.resolve_run(name)
        path = os.path.join(d, "log.txt")
        max_bytes = max(1024, min(int(max_bytes), MAX_LOG_CHUNK))
        try:
            size = os.path.getsize(path)
        except OSError:
            return {"run": name, "text": "", "offset": 0, "size": 0, "truncated": False}
        start = size - max_bytes if offset < 0 else min(offset, size)
        start = max(0, start)
        with open(path, "rb") as f:
            f.seek(start)
            data = f.read(max_bytes)
        end = start + len(data)
        if end < size and b"\n" in data:   # whole lines only, the rest comes with the next call
            cut = data.rfind(b"\n") + 1
            data, end = data[:cut], start + cut
        return {"run": name, "text": data.decode("utf-8", errors="replace"), "offset": end, "size": size,
                "truncated": start > 0 and offset < 0}

    def job_output(self, jid: str) -> dict:
        j = self._job(jid)
        return {"job": jid, "text": _tail(j.out_path, MAX_LOG_CHUNK),
                "exit_code": j.proc.poll() if j.proc is not None else None}

    def file(self, name: str, rel: str) -> tuple[bytes, str]:
        d = self.resolve_run(name)
        if not isinstance(rel, str) or not re.fullmatch(r"[A-Za-z0-9_./-]{1,300}", rel) or ".." in rel.split("/"):
            raise BadRequest("bad file path")
        full = os.path.realpath(os.path.join(d, rel))
        if not full.startswith(os.path.realpath(d) + os.sep) or not os.path.isfile(full):
            raise NotFound(f"no file {rel!r} in run {name}")
        ext = rel.rsplit(".", 1)[-1].lower()
        ctype = {"json": "application/json", "html": "text/html; charset=utf-8", "csv": "text/csv; charset=utf-8"}.get(
            ext, "text/plain; charset=utf-8")
        if ext not in ("md", "txt", "json", "html", "log", "csv"):
            raise BadRequest("only text report files can be shown")
        if os.path.getsize(full) > 20 * 1024 * 1024:
            raise BadRequest("file too large to show (> 20 MB)")
        with open(full, "rb") as f:
            return f.read(), ctype

    # ------------------------------------------------------------ stop
    def stop(self, name: str) -> dict:
        ok, why = posix_ok()
        if not ok:
            raise Forbidden(why)
        if name.startswith("job:"):
            return self._stop_job(name[4:])
        d = self.resolve_run(name)
        row = self._run_row(d, name)
        pgid = row.get("group")
        if not pgid:
            raise BadRequest("this run has no process group recorded (started before pid files existed); "
                             "use the Processes panel (95_processes.sh) to stop it")
        if pgid == self.own_pgid or pgid <= 1:
            raise Forbidden("this is the workbench's own process group - it is not stopped from here")
        if row["status"] not in ("running", "stopping"):
            return {"run": name, "status": row["status"], "message": "not running"}
        with self._lock:
            if name in self.stopping:
                return {"run": name, "status": "stopping"}
            self.stopping.add(name)
        threading.Thread(target=self._stop_group, args=(name, d, pgid), daemon=True,
                         name=f"launcher-stop-{pgid}").start()
        return {"run": name, "status": "stopping", "group": pgid, "grace_s": self.grace_s}

    def _job(self, jid: str) -> Job:
        with self._lock:
            j = self.jobs.get(jid)
        if j is None:
            raise NotFound(f"unknown job {jid!r}")
        return j

    def _stop_job(self, jid: str) -> dict:
        """A job started here that has no run folder (yet): its group is its pid (start_new_session)."""
        j = self._job(jid)
        if j.proc is not None and j.proc.poll() is not None:
            return {"run": "job:" + jid, "status": "ended", "message": "not running"}
        if j.pid == self.own_pgid or j.pid <= 1:
            raise Forbidden("this is the workbench's own process group - it is not stopped from here")
        with self._lock:
            if j.stopping:
                return {"run": "job:" + jid, "status": "stopping"}
            j.stopping = True
        d = self._job_run_dir(j)
        threading.Thread(target=self._stop_group, args=("job:" + jid, d, j.pid), daemon=True,
                         name=f"launcher-stop-{j.pid}").start()
        return {"run": "job:" + jid, "status": "stopping", "group": j.pid, "grace_s": self.grace_s}

    def dismiss_job(self, jid: str) -> dict:
        """Forget a finished job that never got a run folder (its console output file stays in _launcher/)."""
        j = self._job(jid)
        if j.proc is not None and j.proc.poll() is None:
            raise BadRequest("the job is still running - stop it first")
        with self._lock:
            self.jobs.pop(jid, None)
        return {"job": jid, "dismissed": True}

    def _stop_group(self, name: str, d: str, pgid: int) -> None:
        try:
            for sig, wait in ((signal.SIGINT, self.grace_s), (signal.SIGTERM, 3.0), (_SIGKILL, 1.0)):
                if not _alive_group(pgid):
                    break
                if _killpg is None:
                    return
                try:
                    _killpg(pgid, sig)
                except ProcessLookupError:
                    break
                except PermissionError:
                    return
                t_end = time.time() + wait
                while time.time() < t_end and _alive_group(pgid):
                    time.sleep(0.2)
            if not d:  # a job without a run folder: nothing to mark
                return
            try:
                open(os.path.join(d, ".done"), "a").close()
                ec = os.path.join(d, "exit_code")
                if not os.path.exists(ec):
                    with open(ec, "w") as f:
                        f.write("143\n")
                with open(os.path.join(d, "log.txt"), "a", encoding="utf-8") as f:
                    f.write(time.strftime("%H:%M:%S") + " stopped from the workbench (Run Control)\n")
            except OSError:
                pass
        finally:
            with self._lock:
                self.stopping.discard(name)

    # ------------------------------------------------------------ processes (95_processes.sh)
    def processes(self, action: str = "list") -> dict:
        ok, why = posix_ok()
        if not ok:
            return {"text": why, "exit_code": None}
        args = {"list": [], "stop_stale": ["stop", "stale"]}.get(action)
        if args is None:
            raise BadRequest(f"unknown action {action!r}")
        script = os.path.join(self.commands_dir, "95_processes.sh")
        if not os.path.isfile(script):
            raise NotFound("commands/95_processes.sh is missing")
        env = dict(os.environ, STOP_GRACE_S=str(int(self.grace_s)))
        try:
            r = subprocess.run(["sh", script, *args], cwd=self.ws, env=env, capture_output=True, text=True,
                               timeout=self.grace_s * 4 + 30 if args else 30, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return {"text": "95_processes.sh timed out", "exit_code": None}
        return {"text": (r.stdout + r.stderr).strip(), "exit_code": r.returncode}

    # ------------------------------------------------------------ data sources (17_data_source.sh)
    def data_source(self, config: str, data_root: str = "", split_sha: str = "", refresh: bool = False) -> dict:
        """The remote / local / mirror data of a config, for the form's Source panel (as loomy_browser's azure /
        local switch). Building a config takes the model environment and some seconds, so the lookup runs in the
        background: the first call answers {"state": "probing"}, later calls the result, kept DATA_SOURCE_TTL_S.
        ``split_sha``: the form's Split SHA(s), so the Mirror row shows the mirror a Start would use."""
        config, data_root, split_sha = (str(x or "").strip() for x in (config, data_root, split_sha))
        if not _CONFIG_NAME_RE.match(config):
            raise BadRequest("config: letters, digits, _ . - only")
        if len(data_root) > 4096 or any(ord(ch) < 32 for ch in data_root):
            raise BadRequest("data_root: not a usable path")
        if split_sha and not _SHA_LIST_RE.match(split_sha):
            raise BadRequest("split_sha: SHAs (letters, digits, - _) separated by commas")
        ok, why = posix_ok()
        if not ok:
            return {"state": "unavailable", "config": config, "reason": why}
        script = os.path.join(self.commands_dir, DATA_SOURCE_SCRIPT)
        if not os.path.isfile(script):
            return {"state": "unavailable", "config": config, "reason": f"commands/{DATA_SOURCE_SCRIPT} is missing"}
        key = "\n".join((config, data_root, split_sha))
        now = time.time()
        with self._lock:
            # forget old answers; a probe that never answered counts as failed after its timeout (never stuck)
            for k in [k for k, e in self._ds.items() if e["state"] != "probing"
                      and now - e.get("finished", 0) > DATA_SOURCE_TTL_S]:
                del self._ds[k]
            cur = self._ds.get(key)
            if cur is not None and cur["state"] == "probing" and now - cur["started"] > DATA_SOURCE_TIMEOUT_S + 60:
                cur = None
            if cur is not None and (cur["state"] == "probing" or not refresh):
                return dict(cur)
            entry = {"state": "probing", "config": config, "data_root": data_root, "split_sha": split_sha,
                     "started": now}
            self._ds[key] = entry
        threading.Thread(target=self._probe_data_source, args=(key, script, entry), daemon=True).start()
        return dict(entry)

    def _probe_data_source(self, key: str, script: str, entry: dict) -> None:
        # the form's values, as a Start passes them: an empty Local data root means the config's own path
        # (env.local.sh's LOCAL_DATA_ROOT is already the form's default, so it is not read a second time)
        env = {k: v for k, v in os.environ.items() if k not in _INHERITED_RUN_VARS}
        env.update(DS_CONFIG=entry["config"], LOCAL_DATA_ROOT=entry["data_root"], SPLIT_SHA=entry["split_sha"],
                   GTWB_LAUNCH_VARS="DS_CONFIG LOCAL_DATA_ROOT SPLIT_SHA")
        res: dict = {"state": "error", "config": entry["config"], "data_root": entry["data_root"],
                     "split_sha": entry["split_sha"]}
        try:
            with _DATA_SOURCE_SLOTS:   # at most a few config builds at once (a typed folder asks per pause)
                # own process group: a timeout stops the model python too, not only sh
                proc = subprocess.Popen(["sh", script], cwd=self.ws, env=env, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, start_new_session=True)
                try:
                    out, err = proc.communicate(timeout=DATA_SOURCE_TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(OSError):
                        if _killpg is not None:
                            _killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.communicate(timeout=10)
                    except subprocess.TimeoutExpired:
                        with contextlib.suppress(OSError):
                            if _killpg is not None:
                                _killpg(proc.pid, _SIGKILL)
                        proc.communicate()
                    raise
            res.update(parse_data_source(out.decode("utf-8", "replace"), err.decode("utf-8", "replace"),
                                         proc.returncode))
        except subprocess.TimeoutExpired:
            res["error"] = f"{DATA_SOURCE_SCRIPT} took longer than {DATA_SOURCE_TIMEOUT_S} s (stopped)"
        except Exception as e:   # whatever happens, the entry leaves "probing"
            res["error"] = f"{DATA_SOURCE_SCRIPT}: {type(e).__name__}: {e}"
        res["finished"] = time.time()
        with self._lock:
            if self._ds.get(key) is entry:   # a newer probe of the same key (Check again) wins
                self._ds[key] = res


_FRAME_LINE = re.compile(r"\] frame \d+(?:/\d+)?: ")


def _short_progress(line: str) -> str:
    """'... [S2] capture_standard | [capture 10:01:02 +  31.0s] frame 12/40: seqA/11 (sequence 1/2, ...)'
    -> 'capture_standard · frame 12/40: seqA/11 (sequence 1/2, ...)'."""
    step = ""
    m = re.search(r"\]\s+(\S+) \| \[capture", line)
    if m:
        step = m.group(1) + " · "
    i = line.find("] frame ")
    return (step + line[i + 2:])[:220] if i >= 0 else line[-220:]


# variables of the process that started a run that must not leak into it (its own run folder etc.)
_INHERITED_RUN_VARS = ("RUN_DIR", "LOG", "BUNDLE_DIR", "EXPORT_RUN_ID", "GTWB_LAUNCH_JOB", "GTWB_LAUNCH_VARS",
                       "GTWB_DETACHED", "GTWB_COLOR", "GTDEBUG_CONFIG")   # the last two: a workbench started detached (gtsession)


def _dir_bytes(path: str) -> int:
    total = 0
    for root, _dirs, files in os.walk(path, followlinks=False):
        for f in files:
            with contextlib.suppress(OSError):
                total += os.lstat(os.path.join(root, f)).st_size
    return total


def _read_head(path: str, n: int = 8192) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read(n)
    except OSError:
        return ""


def shell_line(script: str, argv: list[str], env: dict[str, str]) -> str:
    """The same run as a terminal command (for copy / reproduction)."""
    def q(s: str) -> str:
        return s if re.fullmatch(r"[A-Za-z0-9_./:,=@+-]+", s) else "'" + s.replace("'", "'\\''") + "'"
    parts = [f"{k}={q(v) if v else chr(39) * 2}" for k, v in sorted(env.items())]
    return " ".join(parts + ["sh", f"commands/{script}"] + [q(a) for a in argv])


def get(app) -> Launcher:
    st = app.ext_state.setdefault("launcher", {})
    if "launcher" not in st:
        st["launcher"] = Launcher(app.workspace_root)
    return st["launcher"]
