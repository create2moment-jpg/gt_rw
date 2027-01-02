"""Run Control: start the commands/ scripts from the workbench, follow their logs, stop them (W34).

Only the scripts in the command table (the integration plugin's ``CATALOG``) can be started, with parameters checked against their kind (no free command line,
no shell: the script gets its parameters as environment variables and checked positional arguments). The scripts
are the same ones the terminal uses, so a run started here also writes <command runs>/<date_time>_<script>/
(log.txt, command.txt, env.txt, pid, exit_code) and appears in the terminal tools (95_processes.sh) and vice
versa: the runs list shows every run folder, whoever started it.

Values chosen here win over commands/env.local.sh (GTWB_LAUNCH_VARS, see commands/_common.sh); the form shows
env.local.sh's values as defaults. The variables of Settings > Paths & variables (paths_page) fill what the form leaves empty. Started runs live in their own process group / session, so they keep running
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
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from . import added_results as AR
from . import launcher_browse as B
from . import launcher_memory as M
from . import launcher_stop as ST
from . import night_compare as NC
from . import night_results as NR
from . import plugins, procrun
from . import replay_presets as RP
from .paths_page import variables as PV
from .store import BadRequest, Forbidden, NotFound

log = logging.getLogger(__name__)

LOOPBACK_HOSTS = ("127.0.0.1", "::1", "localhost")
# 2026_12_30_174639_<script>; older runs have the date in one piece (20261230_174639_<script>). By name, the new ones come after the old
RUN_NAME_RE = re.compile(r"^(\d{4}_\d\d_\d\d|\d{8})_(\d{6})_([A-Za-z0-9_.-]{1,80})$")
VAR_RE = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")
_EXPORT_RE = re.compile(r"""^\s*export\s+([A-Z][A-Z0-9_]*)=(?:"([^"]*)"|'([^']*)'|([^\s#]*))""")
MAX_LOG_CHUNK = 256 * 1024
_DEBUG_LINE = re.compile(r"(?:\d\d:\d\d:\d\d\s+)*DEBUG\b")
START_WAIT_S = 15.0   # a Start on a results store waits this long for another one that is still being prepared
PROC = "/proc"
# POSIX-only APIs, looked up so the module imports (and type-checks) on Windows too, where launching is off
_killpg = getattr(os, "killpg", None)
_getpgid = getattr(os, "getpgid", None)
_SIGKILL = getattr(signal, "SIGKILL", signal.SIGTERM)


@dataclass(frozen=True)
class Param:
    name: str            # environment variable (or ARG:<n> for a positional argument)
    label: str
    kind: str            # config | split | int | preset (one of choices or empty; replaces others) | parallel (auto | 1-32) | json (a JSON list) | name (run name) | sequences | file | dir | path | bool | stages | run | python |
                         # choice (one of choices) | sha (dataset split SHAs, comma-separated) | radar_filter (point_filter rules)
    default: str = ""
    required: bool = False
    help: str = ""
    choices: tuple[str, ...] = ()
    advanced: bool = False
    labels: tuple[str, ...] = ()      # readable text per choice (same order); empty = the choice itself. A checkpoint field: what empty means
    replaces: tuple[str, ...] = ()    # kind preset: these parameters are set by a chosen preset (either / or)
    role: str = ""                    # what the value is in a Recent setup: config | checkpoint | source | split |
                                      # data_root | split_sha | scene_file (see SETUP_ROLES); empty = not part of a setup.
                                      # mode ("What to do") and store (the results store folder) only shape the form's card
    when: str = ""                    # shown / used only when "NAME=a|b" (or "NAME!=a|b") holds for the form's value of
                                      # NAME (a parameter named earlier); otherwise the value is not sent to the script
    browse: str = ""                  # file browser filter for a file field (launcher_browse.ONLY, e.g. "scene")
    by_run: str = ""                  # kind choice: the choices are filtered by the sensors of the run chosen in this
                                      # (kind run) parameter (replay_presets); a choice the run cannot do is refused
    minus_one: bool = False           # kind int: -1 is accepted too (meaning "no limit": EVAL_FRAMES of the eval capture only)
    min_value: int = 0                # kind int: numeric lower bound (the live server's EVAL_FRAMES: 1, it caches that many frames)
    was: tuple[tuple[str, str], ...] = ()   # values of older versions and what they are now: a saved run starts again, an old env.local.sh still counts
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
    goal: str = ""                     # one short plain line: what you get (shown under the title in the command list)
    keywords: str = ""                 # words people type for it, separated by spaces (the search of the command list)
    daily: bool = False                # listed in user mode too; the others need developer mode or a search by name (display only, no gate)

    @property
    def stem(self) -> str:
        """The name its run folders carry: the script without folder and ending (``debug/01_x.sh`` -> ``01_x``)."""
        return os.path.splitext(os.path.basename(self.script))[0]


PARALLEL_CHOICES = ("auto", "1", "2", "3", "4", "5", "6", "8", "10", "12", "16", "24", "32")

# what the launcher offers when no plugin supplies a command table: nothing can be started
_NO_COMMANDS = SimpleNamespace(CATALOG=(), BY_ID={}, FIXED_SOURCE={}, SOURCE_NAMES={}, VALIDATION_CAPTURES={},
                               CAPTURE_PREFERENCE=(), DATA_SOURCE_SCRIPT="", DATA_SOURCE_TAG="", PARAM_SETTINGS={},
                               VALUE_CHECKS={}, LIVE_CHOICES={}, RUN_FACTS={}, RUN_FACTS_LINE={})


def commands_data() -> Any:
    """The command table the integration plugin contributes (``[provides.data] launch``, module contract in
    ``integ_ref/launch_commands.py``); an empty one when no plugin does."""
    return plugins.registry().data_module("launch") or _NO_COMMANDS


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
CARD_ROLES = ("mode", "store", "runs", "training_run", "profile", "run_name")   # roles that are not part of a setup: "What to do", the results store, what happens to earlier runs in it, the training run, and the profiler (a line of its own)



def setting_default(name: str, param_settings: dict[str, str] | None = None) -> str | None:
    """The Settings value for a form parameter, only when you changed it (not the built-in default). ``param_settings``: the
    command table's own map, when the caller already has it (the lookup evaluates every plugin)."""
    key = (commands_data().PARAM_SETTINGS if param_settings is None else param_settings).get(name)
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


BROWSE_ROOTS_TTL_S = 5.0
BROWSE_KINDS = ("file", "python", "dir", "path")   # Param kinds the file browser can fill



DATA_SOURCE_TTL_S = 600        # a lookup is kept this long (the local folder may change); Refresh asks again
DATA_SOURCE_TIMEOUT_S = 300
_CONFIG_NAME_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,200}$")
_SHA_LIST_RE = re.compile(r"^[A-Za-z0-9_\-]{1,128}(,\s*[A-Za-z0-9_\-]{1,128}){0,63}$")
_DATA_SOURCE_SLOTS = threading.BoundedSemaphore(2)


def parse_data_source(stdout: str, stderr: str, code: int) -> dict:
    """The answer line of 17_data_source.sh -> {"state": "ready", "result": {...}} or {"state": "error", ...}."""
    for line in reversed(stdout.splitlines()):
        if line.startswith(commands_data().DATA_SOURCE_TAG):
            try:
                data = json.loads(line[len(commands_data().DATA_SOURCE_TAG):])
            except ValueError:
                break
            if not isinstance(data, dict):
                break
            if data.get("error"):
                return {"state": "error", "error": str(data["error"])}
            return {"state": "ready", "result": data}
    tail = " | ".join((stdout + "\n" + stderr).strip().splitlines()[-3:])
    return {"state": "error", "error": f"no answer from {commands_data().DATA_SOURCE_SCRIPT} (exit {code}): {tail}"[:600]}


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
    source = roles.get("source") or commands_data().FIXED_SOURCE.get(c.id, "")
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
    fixed = commands_data().FIXED_SOURCE.get(c.id)
    src = s["source"]
    why = ""
    if src and src_p is not None and src not in src_p.choices:
        why = f"'{c.title}' has no {commands_data().SOURCE_NAMES.get(src, src)} source"
    elif src and src_p is None and fixed and src != fixed:
        why = f"'{c.title}' always reads {commands_data().SOURCE_NAMES.get(fixed, fixed)} data"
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


EXIT_STATUS = {0: "ok", 130: "interrupted", 143: "stopped"}   # any other code: failed
LIVE_RUNS = 200        # as many runs as the page GT quality asks for: the form never misses one that stands there
DONE_ROWS_MAX = 1000


def _started(name: str) -> float | None:
    """When a run started, from the name of its folder."""
    m = RUN_NAME_RE.match(name)
    with contextlib.suppress(ValueError, OverflowError):
        return time.mktime(time.strptime(m.group(1).replace("_", "") + m.group(2), "%Y%m%d%H%M%S")) if m else None
    return None


def _exit_code(d: str) -> int | None:
    try:
        with open(os.path.join(d, "exit_code"), encoding="utf-8") as f:
            return int(f.read().strip() or "1")
    except (OSError, ValueError):
        return None


def _launch_job(d: str) -> str:
    """The start of Run Control a run folder belongs to; "" = started in a terminal."""
    m = re.search(r"^launch_job:\s+(\S+)", _read_head(os.path.join(d, "env.txt")), re.M)
    return m.group(1) if m else ""


def _true_as_1(value: str) -> str:
    """A bool variable as the scripts read it: "true" / "yes" / "on" -> "1"; anything else is kept."""
    return "1" if value.strip().lower() in ("true", "yes", "on") else value


def _real(path: str) -> str:
    """A path to compare with another one ("" stays "")."""
    return os.path.normcase(os.path.realpath(path)) if path else ""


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


def _pid_reused(pid: int) -> bool:
    """True when the process with this number is surely not the run: a run is ``sh <script>.sh``, and this one names no script. Unknown (no
    /proc, not readable, a zombie) counts as the run itself. Not the start time: a corrected clock would make a live run look dead."""
    try:
        with open(os.path.join(PROC, str(pid), "cmdline"), "rb") as f:
            words = [w for w in f.read(65536).split(b"\0") if w]
    except OSError:
        return False
    return bool(words) and not any(w.endswith(b".sh") for w in words)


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
    proc: procrun.Popen | None = field(default=None, repr=False)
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
        self._done_rows: dict[str, dict] = {}   # run folder -> the short row of a finished run (_finished)
        self._start_lock = threading.Lock()   # one start on a results store at a time: a double click must see the first run (_store_in_use)
        self._capinfo: dict[str, tuple[float, dict]] = {}   # capture folder -> (manifest mtime, frames / state)
        self._ds: dict[str, dict] = {}   # "config\ndata_root" -> data source lookup (data_source)
        self._ckscan = B.CheckpointScanner()   # newest checkpoints (checkpoints)
        self._roots_memo: tuple[float, B.BrowseRoots] | None = None   # browse_roots(), a few seconds
        self._mem = M.MemoryStore(self._memory_path)   # form_memory.json: every change under its own lock
        self._path_status = M.PathStatus()             # do the files of the setups still exist (setups)
        self.grace_s = float(os.environ.get("STOP_GRACE_S") or self.env_local().get("STOP_GRACE_S") or 20)

    # ------------------------------------------------------------ Paths & variables
    def path_states(self, items: list[tuple[str, str]]) -> dict[tuple[str, str], str]:
        """``PathStatus.check``: files and folders within one time budget (a hung network mount costs the budget)."""
        return self._path_status.check(items)

    def is_file(self, path: str) -> bool:
        return self.path_states([("file", path)])[("file", path)] == "ok"

    def own_variables(self) -> dict[str, str]:
        """The variables of Settings > Paths & variables that hold for this workspace."""
        return PV.own_values(workspace=self.ws, isfile=self.is_file)

    def _own_for(self, c: Command, own: dict[str, str] | None = None) -> dict[str, str]:
        """Those a command gets: the Model Python only when it needs the model environment."""
        own = self.own_variables() if own is None else own
        return {k: v for k, v in own.items() if k != "GTVAL_PYTHON" or "model_env" in c.needs}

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
        params = {(p.name, p.kind) for c in commands_data().CATALOG for p in c.params if p.kind in BROWSE_KINDS}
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
        c = commands_data().BY_ID.get(command_id)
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
        c = commands_data().BY_ID.get(command_id)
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

    def _params(self, c: Command, live: dict[str, Any]) -> tuple[Param, ...]:
        """The fields of a command; one that offers earlier runs (``live``: LIVE_CHOICES of the command table) has them as its choices, the first as default."""
        def filled(p: Param) -> Param:
            if p.name not in live:
                return p
            command, choose = live[p.name]
            got = choose(self._finished(command))
            return replace(p, default=got[0][0], choices=tuple(v for v, _ in got), labels=tuple(t for _, t in got)) if got else p

        return tuple(filled(p) for p in c.params)

    def _finished(self, command: str, limit: int = LIVE_RUNS) -> list[dict]:
        """The newest finished runs of one command, newest first: ``name``, ``path``, ``started``, ``status``, ``facts``. Opening the form asks for them each time,
        so only the files these need are read, and once per run: a finished run no longer changes."""
        root, stem, names, rows = self.runs_root(), commands_data().BY_ID[command].stem, [], []
        with contextlib.suppress(OSError):
            names = sorted((n for n in os.listdir(root) if (m := RUN_NAME_RE.match(n)) and m.group(3) == stem), reverse=True)[:limit]
        for n in names:
            d = os.path.join(root, n)
            with self._lock:
                row = self._done_rows.get(d)
            if row is None:
                rc = _exit_code(d)
                if rc is None:   # still running, or killed hard: looked at again next time
                    continue
                job = _launch_job(d)
                row = {"name": n, "path": d, "started": _started(n), "status": EXIT_STATUS.get(rc, "failed"), "facts": self._facts_of(command, self._launch_record(job) if job else None, d)}
                with self._lock:
                    self._done_rows[d] = row
                    while len(self._done_rows) > DONE_ROWS_MAX:
                        self._done_rows.pop(next(iter(self._done_rows)))
            rows.append(row)
        return rows

    def catalog(self) -> dict:
        env = self.env_local()
        mem = self.form_memory()
        ok, why = posix_ok()
        cmds = []
        data = commands_data()      # once: the lookup evaluates every plugin
        live = getattr(data, "LIVE_CHOICES", None) or {}
        all_own = self.own_variables()
        ran: set[str] = set()       # scripts with a run folder (also terminal runs): used, so user mode keeps them listed
        with contextlib.suppress(OSError):
            ran = {m.group(3) for m in map(RUN_NAME_RE.match, os.listdir(self.runs_root())) if m}
        for c in data.CATALOG:
            if not os.path.isfile(os.path.join(self.commands_dir, c.script)):
                continue
            ps = []
            own = self._own_for(c, all_own)
            for p in self._params(c, live):
                from_set = own[p.name] if p.name in own else setting_default(p.name, data.PARAM_SETTINGS)
                from_env = env.get(p.name) if from_set is None else from_set
                if p.kind == "bool" and from_env is not None:
                    from_env = _true_as_1(str(from_env))
                ps.append({"name": p.name, "label": p.label, "kind": p.kind, "required": p.required, "help": p.help,
                           "choices": list(p.choices), "advanced": p.advanced, "labels": list(p.labels),
                           "replaces": list(p.replaces),
                           "default": from_env if from_env is not None else p.default,
                           "default_source": "Settings" if from_set is not None else
                           "env.local.sh" if from_env is not None else "script",
                           "setting": data.PARAM_SETTINGS.get(p.name),
                           "role": p.role, "when": p.when, "browse": p.browse, "by_run": p.by_run,
                           "minus_one": p.minus_one, "min_value": p.min_value, "max_value": p.max_value,
                           "last": None if p.name in own or p.name in live else (mem["last"].get(c.id) or {}).get(p.name),   # Paths & variables is the default
                           "recent": list(mem["recent"].get(p.name) or [])[:RECENT_MAX] if p.kind in RECENT_KINDS else []})
            cmds.append({"id": c.id, "script": c.script, "title": c.title, "group": c.group,
                         "description": c.description, "needs": list(c.needs), "duration": c.duration,
                         "opens": c.opens, "hidden": c.hidden, "goal": c.goal, "keywords": c.keywords,
                         "daily": c.daily, "used": c.stem in ran, "last_at": mem["last_at"].get(c.id), "params": ps,
                         "given": sorted(set(own) - {p.name for p in c.params})})
        if not data.CATALOG:
            ok, why = False, "the integration that brings the commands did not load; the Solution tab shows the error"
        elif not cmds:
            ok, why = False, f"no command scripts in {self.commands_dir} (they come with the integration's checkout)"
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
        elif k in commands_data().VALUE_CHECKS:    # kinds the command table brings (e.g. the radar point filter)
            try:
                v = commands_data().VALUE_CHECKS[k](v)
            except ValueError as e:
                raise BadRequest(f"{p.label}: {e}") from None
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
        for c in commands_data().CATALOG:
            for p in c.params:
                if p.by_run:
                    return {"run": run, **RP.for_run(self._export_model(run), p.choices)}
        raise NotFound("no command filters its choices by run")

    def build(self, command_id: str, values: dict) -> tuple[Command, list[str], dict[str, str]]:
        c = commands_data().BY_ID.get(command_id)
        if c is None or not os.path.isfile(os.path.join(self.commands_dir, c.script)):
            raise NotFound(f"unknown command {command_id!r}")
        if not isinstance(values, dict):
            raise BadRequest("params must be an object")
        unknown = set(values) - {p.name for p in c.params}
        if unknown:
            raise BadRequest(f"unknown parameter(s) for {c.id}: {', '.join(sorted(unknown))}")
        env_local = self.env_local()
        own = self._own_for(c)
        args: dict[int, str] = {}
        env: dict[str, str] = {}
        # either / or: a chosen preset sets the parameters it replaces; their form values never reach the script
        replaced: set[str] = set()
        for p in c.params:
            if p.kind == "preset" and str(values.get(p.name, env_local.get(p.name, p.default)) or "").strip():
                replaced |= set(p.replaces)
        for p in self._params(c, getattr(commands_data(), "LIVE_CHOICES", None) or {}):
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
            # Settings stands in for a field that was not sent. An empty value is the form's choice (cleared, unticked), except
            # for Model Python, where empty means "as in Settings".
            if p.name in own and (p.name not in values or (p.name == "GTVAL_PYTHON" and not str(values[p.name] or "").strip())):
                raw = own[p.name]
            v = self.check_value(p, dict(p.was).get(str(raw), raw))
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
        return {"command": c.id, "terminal": shell_line(c.script, argv, {**self._extra_env(c, env), **env})}

    def results_folder(self, command_id: str, values: dict) -> dict[str, str]:
        """Which folder a run with these options would write to, in words (``results_folder`` of the command table); {} = nothing to say."""
        c, _argv, env = self.build(command_id, values)
        ask = getattr(commands_data(), "results_folder", None)
        return ask(c.id, env) if ask is not None else {}

    @staticmethod
    def speeds() -> dict[str, Any]:
        """The best speed known of every config (``speeds`` of the command table)."""
        ask = getattr(commands_data(), "speeds", None)
        return ask() if ask is not None else {"rows": [], "problem": ""}

    def _extra_env(self, c: Command, env: dict[str, str]) -> dict[str, str]:
        """The own variables that are no field of this form. The launch record keeps their names (``extra``), not values."""
        bools = {p.name for x in commands_data().CATALOG for p in x.params if p.kind == "bool"}
        return {k: _true_as_1(v) if k in bools else v for k, v in self._own_for(c).items() if k not in env}

    # ------------------------------------------------------------ start
    def running_runs(self) -> list[dict]:
        return [r for r in self.runs(limit=200)["runs"] if r["status"] in ("running", "stopping")]

    def _written_store(self, command_id: str, params: dict[str, str]) -> str:
        """The results store a run with these options writes to ("" = none; ``written_store`` of the command table), as a path to compare."""
        written = getattr(commands_data(), "written_store", None)
        facts = self._run_facts(command_id, {"command": command_id, "params": params})
        return _real(written(command_id, facts)) if written is not None and facts is not None else ""

    def _night_folders(self) -> list[tuple[str, str]]:
        """(run, its results folder) of the overnight runs, newest first: the one it says it wrote, or the one made for its rehearsal."""
        return [(str(r["name"]), f) for r in self._night_rows() if (f := self._results_of(r["facts"]))]

    @staticmethod
    def _results_of(facts: dict[str, str]) -> str:
        return str(facts.get("folder") or "") or (commands_data().written_store("overnight", facts) if facts.get("mode") == "rehearse" else "")

    def _night_facts(self, run: str) -> dict[str, str]:
        return next((r["facts"] for r in self._night_rows() if str(r["name"]) == run), {})

    def _night_rows(self) -> list[dict[str, Any]]:
        return [r for r in self.runs(limit=500)["runs"] if r.get("command") == "overnight" and r.get("facts") and not r.get("is_workbench")]

    def _night_folder(self, run: str) -> str:
        folder = next((f for name, f in self._night_folders() if name == run), "")
        if not folder:
            raise NotFound(f"no overnight run {run!r} with a results folder of its own")
        return folder

    def _night_refusal(self, folder: str, live: set[str], facts: dict[str, str]) -> str:
        if _real(folder) in live:
            return "it is running: stop it first"
        return NR.refusal(folder) if facts.get("folder") else NR.rehearsal_refusal(folder, facts)

    def _live_nights(self) -> set[str]:
        return {_real(f) for r in self._night_rows() if r["status"] in ("running", "stopping") and (f := self._results_of(r["facts"]))}

    def _added_path(self) -> str:
        return os.path.join(self.runs_root(), "_launcher", "added_results.json")

    def _fact_stores(self, rows: list[dict[str, Any]]) -> list[str]:
        """Where scene facts are on this computer: the store of the settings, then those of the nights."""
        return list(dict.fromkeys(f for f in (setting_text("sensor_state.store_folder").strip(), *(str(r["facts"].get("folder_base") or "") for r in rows)) if f))

    def night_add(self, folder: str) -> dict[str, Any]:
        """A results folder that was copied from another computer joins the nights (``added_results.py``)."""
        if not folder.strip():
            raise BadRequest("choose the folder of the results")
        return {"added": AR.add(self._added_path(), B.expand_user_path(folder.strip(), self.ws))}

    def night_forget(self, item: str) -> dict[str, Any]:
        """Takes an added folder off the list; its files stay."""
        AR.forget(self._added_path(), item)
        return {"forgotten": item}

    def nights(self, recording: str = "") -> dict[str, Any]:
        """What each overnight run has evaluated and where it is, and whether it can go to the trash; ``added``: the folders added by hand.
        recording: its key; each then also says whether it ``has`` this recording and the ids of its model ``runs``."""
        rows, out = self._night_rows(), {}
        live = {_real(f) for r in rows if r["status"] in ("running", "stopping") and (f := self._results_of(r["facts"]))}
        for r in rows:
            facts = r["facts"]
            if facts.get("mode") not in ("night", "rehearse"):
                continue
            own = str(facts.get("folder") or "")
            folder = own or commands_data().written_store("overnight", facts)
            why = self._night_refusal(folder, live, facts) if self._results_of(facts) else "it has no results folder of its own: delete it by hand"
            sums = NR.summary(folder, facts)
            no = "it is running" if folder and _real(folder) in live else NC.refusal(folder)
            ids = [] if no else [x["id"] for x in NC.night_runs(folder, self._names_of(facts, sums))]
            judged = NC.Facts("", "") if no else NC.facts_of(folder, self._fact_stores([r, *rows]), ids)
            out[str(r["name"])] = {**sums, "shared": not self._results_of(facts), "can_delete": not why, "why": why,
                                   "compare": {"facts": judged.version if judged.base else "", "why": no}}
        added = AR.rows(self._added_path(), self._fact_stores(rows), {os.path.normcase(_real(x["folder"])) for x in out.values() if x["folder"]})
        if recording:
            facts_by_run = {str(r["name"]): r["facts"] for r in rows}
            for name, x in (*out.items(), *added.items()):
                runs = [] if x["compare"]["why"] else NC.night_runs(x["folder"], self._names_of(facts_by_run.get(name, {}), x))
                x.update(has=any(recording in r["recordings"] for r in runs), runs=[r["id"] for r in runs])
        opened = self._open_results()
        judged = NC.facts_of(opened, self._fact_stores(rows)) if opened and os.path.isdir(opened) else NC.Facts("", "")
        return {"nights": out, "added": added, "open": {"folder": opened, "facts": judged.version if judged.base else ""}}

    @staticmethod
    def _open_results() -> str:
        """The store whose results are on screen: the results folder of the settings, else the store that holds the scene facts too."""
        return setting_text("sensor_state.results_folder").strip() or setting_text("sensor_state.store_folder").strip()

    @staticmethod
    def _names_of(facts: dict[str, str], summary: dict[str, Any]) -> set[str]:
        """How a night called its model runs in the store: what its state says, and the name typed in the form."""
        return {*summary["models"], *(n for n in (str(facts.get("run") or ""),) if n)}

    def _night_place(self, run: str) -> tuple[str, set[str]]:
        """(results folder, names of its model runs) of a night, an added folder, or ``open:<run id>``, a model on screen that is of neither; refused while it is running."""
        if run.startswith("open:"):
            folder = self._open_results()
            if run[5:] not in {r["id"] for r in (NC.runs_of(Path(folder)) if folder else [])}:
                raise NotFound("this model is not in the results that are open")
            return folder, {run[5:]}
        if run.startswith(AR.PREFIX):
            folder = AR.load(self._added_path()).get(run, "")
            if not folder:
                raise NotFound("this folder is not on the list")
            return folder, self._names_of({}, NR.summary(folder))
        facts = next((r["facts"] for r in self._night_rows() if str(r["name"]) == run), None)
        if facts is None:
            raise NotFound(f"no overnight run {run!r}")
        folder = str(facts.get("folder") or "") or commands_data().written_store("overnight", facts)
        if folder and _real(folder) in self._live_nights():
            raise BadRequest("This night cannot be compared: it is running")
        return folder, self._names_of(facts, NR.summary(folder, facts))

    def night_compare(self, run: str, beside: str = "") -> dict[str, Any]:
        """The results of this night, copied beside those of other nights (``night_compare.py``). beside: the night they are compared with, whose scene
        facts judge them all."""
        folder, names = self._night_place(run)
        target, its_names = self._night_place(beside) if beside and beside != run else (folder, names)
        rows = self._night_rows()
        known = NC.Facts("", "") if NC.refusal(target) else NC.facts_of(target, self._fact_stores([*(r for r in rows if str(r["name"]) == beside), *rows]), [x["id"] for x in NC.night_runs(target, its_names)])
        return NC.collect(folder, names, target, known)

    def night_trash(self, run: str, dry_run: bool = True) -> dict[str, Any]:
        folder = self._night_folder(run)
        facts = self._night_facts(run)
        if why := self._night_refusal(folder, self._live_nights(), facts):
            raise BadRequest(why)
        if user := self._store_in_use(_real(folder)):   # also a run that was started a moment ago
            raise BadRequest(f"{user} is writing to it: stop it first")
        return {"run": run, **NR.trash(folder, dry_run, NR.work_beside(facts))}

    def night_restore(self, run: str, trash_id: str) -> dict[str, Any]:
        facts = self._night_facts(run)
        return NR.restore(self._night_folder(run), trash_id, NR.work_folders("", facts)[-1] if facts.get("mode") == "rehearse" else "")

    def night_trash_list(self) -> dict[str, Any]:
        items = NR.listing(self._night_folders())
        return {"items": items, "count": len(items), "bytes": sum(x["bytes"] for x in items)}

    def night_trash_empty(self, confirm: str = "") -> dict[str, Any]:
        return NR.empty(self._night_folders(), confirm)

    def store_user(self, folder: str) -> str | None:
        """The live run that writes to this results store, for the parts of the workbench that write one small entry there themselves."""
        return self._store_in_use(_real(folder))

    def _store_in_use(self, store: str) -> str | None:
        """The live run that writes to this results store (its name, else its title); a second one would share its work files."""
        with self._lock:
            jobs = [j for j in self.jobs.values() if j.proc is not None and j.proc.poll() is None]
        for j in jobs:   # started here: live from its first moment, also before its run folder has a pid file
            if self._written_store(j.command, j.params) == store:
                cmd = commands_data().BY_ID.get(j.command)
                return os.path.basename(self._job_run_dir(j)) or (cmd.title if cmd is not None else j.script)
        for r in self.runs(limit=200)["runs"]:
            if r["status"] in ("running", "stopping") and r.get("facts") and _real(commands_data().written_store(r["command"], r["facts"])) == store:
                return str(r["name"])
        return None

    def start(self, command_id: str, values: dict, force: bool = False) -> dict:
        ok, why = posix_ok()
        if not ok:
            raise Forbidden(why)
        c, argv, env = self.build(command_id, values)
        store = self._written_store(c.id, env)
        if not store:
            return self._start(c, argv, env, values, force)
        # the folders of the user are read before the lock, and the wait is bounded: a hung mount must not block every later Start
        if not self._start_lock.acquire(timeout=START_WAIT_S):
            raise BadRequest("another start is still being prepared (a folder may not answer): nothing was started, try again in a moment")
        try:
            used = self._store_in_use(store)
            if used:   # never with force: that is about sharing the GPU
                raise BadRequest(f"the results store {store} is in use by {used}: wait until it ends or stop it, or choose another store")
            return self._start(c, argv, env, values, force)
        finally:
            self._start_lock.release()

    def _start(self, c: Command, argv: list[str], env: dict[str, str], values: dict, force: bool) -> dict:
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
        extra = self._extra_env(c, env)
        full_env.update(extra)
        full_env.update(env)
        full_env.update(perf_launch_env(full_env))   # perf.mode -> GTDEBUG_PROFILE (the environment wins)
        full_env.update(config_launch_env(os.path.join(out_dir, jid + ".config.json")))
        full_env["GTWB_LAUNCH_VARS"] = " ".join(sorted({*env, *extra}))
        full_env["GTWB_LAUNCHED_BY"] = "workbench"
        full_env["GTWB_LAUNCH_JOB"] = jid
        full_env["PYTHONUNBUFFERED"] = "1"
        params = {**env, **{f"ARG:{i + 1}": a for i, a in enumerate(argv)}}
        # what was started, for "Re-run" (the run folder's env.txt names the job)
        with contextlib.suppress(OSError), open(os.path.join(out_dir, jid + ".json"), "w", encoding="utf-8") as fh:
            json.dump({"job": jid, "command": c.id, "params": params, "extra": sorted(extra), "started": time.time()}, fh, indent=1)

        def _child_setup():   # Ctrl-C (SIGINT) must reach the run even if the backend was started with it ignored
            signal.signal(signal.SIGINT, signal.SIG_DFL)

        with open(out_path, "wb") as out:
            proc = procrun.start(["sh", os.path.join(self.commands_dir, c.script), *argv], cwd=self.ws, env=full_env,
                                 stdout=out, stderr=procrun.STDOUT, new_session=True, child_setup=_child_setup)
        job = Job(jid, c.id, c.script, params, proc.pid, time.time(), out_path, proc)
        with self._lock:
            self.jobs[jid] = job
        threading.Thread(target=self._reap, args=(job,), daemon=True, name=f"launcher-{jid}").start()
        try:   # the run is going: remembering it (next form's values, its setup) must never fail the Start
            self.remember(c.id, values, env)
        except Exception:
            log.exception("form memory: remembering the start of %s failed", c.id)
        return {"job": jid, "pid": proc.pid, "group": proc.pid, "terminal": shell_line(c.script, argv, {**extra, **env})}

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
        row: dict = {"name": name, "script": script, "started": _started(name), "path": d}
        cmd = next((c for c in commands_data().CATALOG if c.stem == script), None)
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
        rc = row["exit_code"] = _exit_code(d)
        row["ended"] = None
        if rc is not None:
            with contextlib.suppress(OSError):
                row["ended"] = os.stat(os.path.join(d, "exit_code")).st_mtime   # written once, by the end of the run
        log = os.path.join(d, "log.txt")
        try:
            st = os.stat(log)
            row["log_bytes"], row["updated"] = st.st_size, st.st_mtime
        except OSError:
            row["log_bytes"], row["updated"] = 0, None
        group_alive = bool(pgid and _alive_group(pgid))
        alive = bool(group_alive and pid and _alive_pid(pid))
        # after a restart of the machine another process can have the number of a dead run: it would keep its results store blocked
        if alive and pid and cmd is not None and cmd.id in (getattr(commands_data(), "RUN_FACTS", None) or {}) and _pid_reused(pid):
            group_alive = alive = False
        if name in self.stopping:   # until every process of it is gone, also the ones outside its group
            status = "stopping"
        elif rc is not None:
            status = EXIT_STATUS.get(rc, "failed")
        elif alive:
            status = "running"
        elif pgid:
            status = "lost"        # no exit code and nothing running: killed hard or machine restarted
        else:
            status = "unknown"     # a run folder from before pid files existed
        row["status"] = status
        row["outcome"] = self._outcome(d) if rc is not None else None
        row["progress"] = self._progress(d) if status == "running" else None
        row["is_workbench"] = bool(pgid and pgid == self.own_pgid and alive)
        tail = _tail(log, 16384)
        lines = [ln for ln in tail.splitlines() if ln.strip()]
        lines = [ln for ln in lines if not _DEBUG_LINE.match(ln)] or lines   # passed on from another program: not what the run says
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
        if job := _launch_job(d):
            row["job"] = job
        rec = self._launch_record(row["job"]) if row.get("job") else None
        row["rerun"] = bool(rec and row["command"] in commands_data().BY_ID)
        facts = self._facts_of(row["command"], rec, d)
        if facts is not None:
            row["facts"] = {**facts, **self._own_folder(d)}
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
        # which report the page "Performance" can draw; asked for by name, because the list above is cut
        row["performance"] = next((f"report/{f}" for f in ("performance.json", "tuning.json") if os.path.isfile(os.path.join(rep, f))), "")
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
            cmd = commands_data().BY_ID.get(j.command)
            status = ("stopping" if j.stopping else "starting") if rc is None else ("ok" if rc == 0 else "failed")
            facts = self._run_facts(j.command, {"command": j.command, "params": j.params})
            jobs.append({**({"facts": facts} if facts is not None else {}),
                         "job": j.id, "command": j.command, "script": j.script, "started": j.started,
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

    def _facts_of(self, command: str | None, rec: dict | None, d: str) -> dict[str, str] | None:
        """The options of a run its row carries, wherever it was started."""
        return self._run_facts(command, rec) or self._line_facts(command, d)

    @staticmethod
    def _run_facts(command: str | None, rec: dict | None) -> dict[str, str] | None:
        """The few options of a run its row carries (``RUN_FACTS`` of the command table: name on the row -> parameter), from
        the launch record; None for other commands and for a run started in a terminal (nothing recorded)."""
        names = (getattr(commands_data(), "RUN_FACTS", None) or {}).get(command)
        params = rec.get("params") if rec is not None and rec.get("command") == command else None
        if not names or not isinstance(params, dict):
            return None
        return {k: str(params.get(p) or "") for k, p in names.items()}

    @staticmethod
    def _outcome(d: str) -> dict[str, str] | None:
        """How the run itself says it ended (``outcome.json`` in its run folder: ``kind`` and ``headline``); None when it says nothing."""
        try:
            doc = json.loads(_read_head(os.path.join(d, "outcome.json")) or "{}")
        except ValueError:
            return None
        kind, head = (doc.get("kind"), doc.get("headline")) if isinstance(doc, dict) else (None, None)
        return {"kind": kind, "headline": head[:200]} if isinstance(kind, str) and isinstance(head, str) and head else None

    @staticmethod
    def _progress(d: str) -> dict[str, Any] | None:
        """Where a running night stands (``progress.json``, tools/sensor_state/night_progress.py); None when the run writes none."""
        try:
            doc = json.loads(_read_head(os.path.join(d, "progress.json"), 16384) or "null")
        except ValueError:
            return None
        return doc if isinstance(doc, dict) and doc.get("version") == 1 and isinstance(doc.get("steps"), list) else None

    @staticmethod
    def _own_folder(d: str) -> dict[str, str]:
        """Where the run itself says it writes (``results_folder.json`` in its run folder: a folder below the chosen one); {} when it says nothing."""
        try:
            doc = json.loads(_read_head(os.path.join(d, "results_folder.json")) or "{}")
        except ValueError:   # being written just now, or damaged
            return {}
        store, base = (doc.get("store"), doc.get("base")) if isinstance(doc, dict) else (None, None)
        return {"folder": store, "folder_base": base if isinstance(base, str) else ""} if isinstance(store, str) and store else {}

    @staticmethod
    def _line_facts(command: str | None, d: str) -> dict[str, str] | None:
        """The same for a run started in a terminal, from the command line in its folder (``RUN_FACTS_LINE``: a pattern with the
        names of the row as groups); None when the command has no pattern or the line does not fit."""
        pattern = (getattr(commands_data(), "RUN_FACTS_LINE", None) or {}).get(command)
        m = pattern.search(_read_head(os.path.join(d, "command.txt"))) if pattern is not None else None
        return {k: v.strip() for k, v in m.groupdict().items() if v is not None} if m else None

    def run_values(self, name: str) -> dict:
        """The options a run was started with, for the form: only parameters its command still has."""
        d = self.resolve_run(name)
        rec = self._launch_record(_launch_job(d))
        c = commands_data().BY_ID.get(str(rec.get("command"))) if rec is not None else None
        params = rec.get("params") if rec is not None else None
        if c is None or not isinstance(params, dict):
            raise BadRequest("this run was not started from Run Control (no saved options); set the options in the form")
        return {"run": name, "command": c.id, "values": {p.name: str(params[p.name]) for p in c.params if params.get(p.name) is not None}}

    def rerun(self, name: str, force: bool = False) -> dict:
        """Start the command of a run again with the same options (runs started from Run Control)."""
        d = self.resolve_run(name)
        row = self._run_row(d, name)
        rec = self._launch_record(row.get("job") or "")
        if rec is None or rec.get("command") not in commands_data().BY_ID:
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
                label, about, opens = commands_data().VALIDATION_CAPTURES.get(n, (n.replace("_", " ").capitalize(), "", "detections"))
                out.append({"name": n, "path": os.path.join(work, n), "work": work, "label": label, "about": about,
                            "opens": opens, **self._capture_stats(os.path.join(work, n))})
        # the one to open first (an everyday level that finished), then the known ones in order, then the rest
        rank = {n: i for i, n in enumerate(commands_data().CAPTURE_PREFERENCE)}
        known = list(commands_data().VALIDATION_CAPTURES)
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
            seen: ST.Seen = {}
            for sig, wait in ((signal.SIGINT, self.grace_s), (signal.SIGTERM, 3.0), (_SIGKILL, 1.0)):
                if not _alive_group(pgid):
                    break
                if _killpg is None:
                    return
                seen.update(ST.below(pgid, PROC))   # while it is alive: afterwards nobody knows whose they were
                try:
                    _killpg(pgid, sig)
                except ProcessLookupError:
                    break
                except PermissionError:
                    return
                t_end = time.time() + wait
                while time.time() < t_end and _alive_group(pgid):
                    time.sleep(0.2)
            left = ST.end_leftovers(seen, PROC)
            if not d:  # a job without a run folder: nothing to mark
                return
            try:
                open(os.path.join(d, ".done"), "a").close()
                ec = os.path.join(d, "exit_code")
                if not os.path.exists(ec):
                    with open(ec, "w") as f:
                        f.write("143\n")
                with open(os.path.join(d, "log.txt"), "a", encoding="utf-8") as f:
                    f.write(time.strftime("%H:%M:%S") + " stopped from the workbench (Run Control)" + (f"; {left} process(es) outside its group ended too" if left else "") + "\n")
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
            r = procrun.run(["sh", script, *args], cwd=self.ws, env=env, timeout=self.grace_s * 4 + 30 if args else 30)
        except procrun.TimeoutExpired:
            return {"text": "95_processes.sh timed out", "exit_code": None}
        return {"text": (r.stdout + r.stderr).strip(), "exit_code": r.returncode}

    # ------------------------------------------------------------ data sources (17_data_source.sh)
    def data_source(self, config: str, data_root: str = "", split_sha: str = "", refresh: bool = False) -> dict:
        """The remote / local / mirror data of a config, for the form's Source panel (as the dataset browser's azure /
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
        script = os.path.join(self.commands_dir, commands_data().DATA_SOURCE_SCRIPT)
        if not os.path.isfile(script):
            return {"state": "unavailable", "config": config, "reason": f"commands/{commands_data().DATA_SOURCE_SCRIPT} is missing"}
        key = "\n".join((config, data_root, split_sha, *(f"{n}={v}" for n, v in sorted(self.own_variables().items()))))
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

    def _last_model_python(self) -> str:
        """The "Model Python" of the newest Start that needs the model environment ("" = none, or it is gone). The lookup
        uses what a Start used; it is read from the form memory, never taken from the request."""
        own = self.own_variables().get("GTVAL_PYTHON", "")
        if own:
            return own
        mem = self._mem.read()
        ids = [c.id for c in commands_data().CATALOG if "model_env" in c.needs and c.id in mem["last_at"]]
        if not ids:
            return ""
        value = mem["last"].get(max(ids, key=lambda i: mem["last_at"][i]), {}).get("GTVAL_PYTHON", "").strip()
        full = _expand(value, self.ws) if value else ""
        return full if full and os.path.isfile(full) and os.access(full, os.X_OK) else ""

    def _probe_data_source(self, key: str, script: str, entry: dict) -> None:
        # the form's values, as a Start passes them: an empty Local data root means the config's own path
        # (env.local.sh's LOCAL_DATA_ROOT is already the form's default, so it is not read a second time)
        env = {k: v for k, v in os.environ.items() if k not in _INHERITED_RUN_VARS}
        own = self.own_variables()   # as a Start gives them; the looked-up values below win
        env.update(own)
        env.update(DS_CONFIG=entry["config"], LOCAL_DATA_ROOT=entry["data_root"], SPLIT_SHA=entry["split_sha"],
                   GTWB_LAUNCH_VARS=" ".join(dict.fromkeys(("DS_CONFIG", "LOCAL_DATA_ROOT", "SPLIT_SHA",
                                                            *(n for n in own if n != "GTVAL_PYTHON")))))
        python = self._last_model_python()
        if python:
            env.update(GTVAL_PYTHON=python, GTWB_LAUNCH_VARS=env["GTWB_LAUNCH_VARS"] + " GTVAL_PYTHON")
        res: dict = {"state": "error", "config": entry["config"], "data_root": entry["data_root"],
                     "split_sha": entry["split_sha"]}
        try:
            with _DATA_SOURCE_SLOTS:   # at most a few config builds at once (a typed folder asks per pause)
                # own process group: a timeout stops the model python too, not only sh
                proc = procrun.start(["sh", script], cwd=self.ws, env=env, stdout=procrun.PIPE, stderr=procrun.PIPE,
                                     new_session=True)
                try:
                    out, err = proc.communicate(timeout=DATA_SOURCE_TIMEOUT_S)
                except procrun.TimeoutExpired:
                    with contextlib.suppress(OSError):
                        if _killpg is not None:
                            _killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.communicate(timeout=10)
                    except procrun.TimeoutExpired:
                        with contextlib.suppress(OSError):
                            if _killpg is not None:
                                _killpg(proc.pid, _SIGKILL)
                        proc.communicate()
                    raise
            res.update(parse_data_source(out.decode("utf-8", "replace"), err.decode("utf-8", "replace"),
                                         proc.returncode))
        except procrun.TimeoutExpired:
            res["error"] = f"{commands_data().DATA_SOURCE_SCRIPT} took longer than {DATA_SOURCE_TIMEOUT_S} s (stopped)"
        except Exception as e:   # whatever happens, the entry leaves "probing"
            res["error"] = f"{commands_data().DATA_SOURCE_SCRIPT}: {type(e).__name__}: {e}"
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
