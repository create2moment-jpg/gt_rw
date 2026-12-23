"""Variables given to the commands of Run Control: the names allowed, their storage and the list of the variables the tool knows.

Precedence for a started command: a value typed in the form > Settings (this list) > commands/env.local.sh > the shell that started the
workbench > the script's default. Guard variables are never stored here, secrets are never stored at all.
"""
from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable, Collection, Mapping
from typing import Any

from ..plugins import registry as plugins
from ..settings import registry as R
from . import rows as PR

log = logging.getLogger("gtdebug.paths")

PREFIX = R.PRIVATE_PREFIX
NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")
MAX_VALUE = 4096
MAX_VARIABLES = 100
MASK = "••••••"
REFERENCE_ENV = "GTDEBUG_REFERENCE_PATH"   # stored by the Model project field, never typed as a variable

# The rule: a name is allowed when the tool declares it, when it starts like one of the tool's own variables, or when it is listed
# here. The names refused below are refused on top of that.
_OWN_PREFIX = ("AEB_", "BENCH_", "CAPTURE_", "EVAL_", "FACTS_", "HR_", "LIVE_", "METRICS_", "MIRROR_", "NIGHT_", "PROBE_",
               "SENSOR_", "STDLIB_", "VAL_")
_ALLOWED = frozenset(("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                      "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER",
                      "PYTORCH_CUDA_ALLOC_CONF", "TOKENIZERS_PARALLELISM", "NO_COLOR"))

# Names that change how programs are found, loaded or run.
_LOADING = frozenset(("PATH", "ENV", "IFS", "SHELL", "HOME", "CDPATH", "GLOBIGNORE", "SHELLOPTS", "PROMPT_COMMAND", "PS4", "PWD", "OLDPWD",
                      "USER", "LOGNAME", "PERL5LIB", "PERL5OPT", "RUBYOPT", "JAVA_TOOL_OPTIONS", "GCONV_PATH", "LOCPATH", "NLSPATH",
                      "HOSTALIASES", "COMSPEC", "PATHEXT", "WINDIR", "SYSTEMROOT"))
_LOADING_PREFIX = ("LD_", "DYLD_", "PYTHON", "BASH", "GIT_", "NODE_", "UV_", "PIP_")
_PROGRAM_SUFFIX = ("_PYTHON", "_PYTHONPATH", "_EVALUATOR", "_CMD", "_COMMAND", "_BIN")
# Guards and the workbench's own run state.
_GUARD_PREFIX = ("GTWB_", "GTDEBUG_", "MF_")
_GUARD = frozenset(("RUN_DIR", "LOG", "BUNDLE_DIR", "EXPORT_RUN_ID", "WS", "COMMAND_RUNS_ROOT"))
_SET_ELSEWHERE = {"GTVAL_PYTHON": "set it in the Model Python field above", "NIGHT_REFERENCE": "set it in the Model project field above",
                  "GTDEBUG_REFERENCE_PATH": "set the Model project field above",
                  "STOP_GRACE_S": "read when the workbench starts: set it in commands/env.local.sh and restart",
                  "WORKBENCH_PORT": "the port is chosen before the workbench starts: set it in commands/env.local.sh and restart"}
_SECRET_PART = ("TOKEN", "SECRET", "PASSWORD", "PASSWD", "APIKEY", "CREDENTIAL", "CONNECTION_STRING", "ACCOUNTKEY",
                "SHAREDACCESSSIGNATURE")
_SECRET_WORD = frozenset(("KEY", "KEYS", "PWD", "SAS", "PAT", "AUTH"))
_URL_LOGIN = re.compile(r"://[^/\s:@]+:[^/\s@]+@|[?&]sig=|accountkey=|sharedaccesssignature=", re.IGNORECASE)

# The variables of the workbench itself; the command table adds its parameters and the integration its own (``paths_info.KNOWN``).
KNOWN: tuple[tuple[str, str], ...] = (
    ("GTVAL_PYTHON", "Python of the model environment"),
    ("HEARTBEAT_S", "Seconds between progress lines of a run (0 = off)"),
    ("STOP_GRACE_S", "Seconds a stopped run gets before it is ended"),
    ("FORCE_EXPORT", "1 = export again although an identical export exists"),
    ("WORKBENCH_PORT", "Port the workbench starts on"),
    ("CUDA_VISIBLE_DEVICES", "Which GPUs a command may use"),
    ("COMMAND_RUNS_ROOT", "Folder of the run logs"),
    ("GTDEBUG_REFERENCE_PATH", "Model project folder as the commands get it"),
    ("GTWB_ALLOW_LAUNCH", "1 = commands may be started although the workbench is not on loopback"),
    ("GTWB_SETTINGS_FILE", "The settings file"),
    ("GTWB_MF_PATH", "Model Forensic folder"),
    ("GTWB_MF_COMMAND", "Program that starts Model Forensic"),
    ("GTWB_DETACH", "Whether a long run from a terminal is detached"),
)


def secret_name(name: str) -> bool:
    return any(p in name for p in _SECRET_PART) or bool(_SECRET_WORD.intersection(name.split("_")))


def declared_names() -> frozenset[str]:
    """Every variable the tool declares: this list, the integration's (``paths_info``) and the parameters of its commands."""
    reg = plugins()
    info, data = reg.data_module("paths_info"), reg.data_module("launch")
    names = {n for n, _text in (*KNOWN, *(info.KNOWN if info else ()))}
    names.update(p.name for c in (data.CATALOG if data else ()) for p in c.params if not p.name.startswith("ARG:"))
    return frozenset(names)


def name_problem(name: str, declared: Collection[str] | None = None) -> str:
    """Why ``name`` cannot be an own variable ('' = it can). ``declared``: ``declared_names()``, when the caller has it."""
    if not NAME_RE.match(name):
        return "a name has capital letters, digits and _ only, and starts with a letter"
    if name in _SET_ELSEWHERE:
        return _SET_ELSEWHERE[name]
    if name in _LOADING or name.startswith(_LOADING_PREFIX) or name.endswith(_PROGRAM_SUFFIX):
        return f"{name} changes which programs run or what they load: it cannot be set here"
    if name in _GUARD or name.startswith(_GUARD_PREFIX):
        return f"{name} belongs to the workbench or its safety checks: it is read-only here"
    if secret_name(name):
        return f"{name} looks like a secret: secrets are not stored. Set it where the workbench is started"
    if name in _ALLOWED or name.startswith(_OWN_PREFIX) or name in (declared_names() if declared is None else declared):
        return ""
    return (f"{name} is not a variable of this tool: its own variables and proxy, thread and GPU settings can be set here; "
            "set others where the workbench is started")


def value_problem(value: str) -> str:
    if len(value) > MAX_VALUE:
        return f"a value has at most {MAX_VALUE} characters"
    if "\0" in value:
        return "a value cannot hold the NUL character"
    if _URL_LOGIN.search(value):
        return "the value holds a password or an access signature: secrets are not stored"
    return ""


def shown(name: str, value: str) -> str:
    """The value as it may be shown: secrets (by name, or a URL with a login) masked."""
    return MASK if value and (secret_name(name) or _URL_LOGIN.search(value)) else value


def own_values(reg: Any = None, workspace: str = "", isfile: Callable[[str], bool] = os.path.isfile) -> dict[str, str]:
    """The stored variables that pass the rules (a hand-edited file is checked again).

    GTVAL_PYTHON (the Model Python field) is kept only while it is a python program. GTDEBUG_REFERENCE_PATH (saved with the
    Model project field) is kept only with a ``workspace``, while it equals the folder in that workspace's config file and
    evaluate.py is still there. ``isfile``: the caller's file test with a time limit.
    """
    try:
        raw = (reg or R.registry()).private_values(PREFIX)
    except Exception:
        log.warning("the stored variables could not be read", exc_info=True)
        return {}
    declared = declared_names() if raw else frozenset()
    out: dict[str, str] = {}
    for n, v in raw.items():
        if not isinstance(v, str) or not NAME_RE.match(n) or value_problem(v):
            continue
        if n == "GTVAL_PYTHON":
            ok = isfile(v) and PR.check_python(v)["state"] == "found"
        elif n == REFERENCE_ENV:
            info = plugins().data_module("paths_info")
            ok = bool(info and workspace and v == PR.file_value(workspace) and isfile(os.path.join(v, info.PROJECT_MARKER)))
        else:
            ok = not name_problem(n, declared)
        if ok:
            out[n] = v
    return out


def set_variable(name: str, value: str, reg: Any = None) -> None:
    """Store one own variable; ValueError says why not."""
    why = name_problem(name) or value_problem(value)
    if why:
        raise ValueError(why)
    reg = reg or R.registry()
    have = own_values(reg)
    if name not in have and len(have) >= MAX_VARIABLES:
        raise ValueError(f"at most {MAX_VARIABLES} variables")
    reg.edit_private({PREFIX + name: value})


def remove_variable(name: str, reg: Any = None) -> None:
    if not NAME_RE.match(name):
        raise ValueError("no such variable")
    (reg or R.registry()).edit_private({PREFIX + name: None})


def listing(declared: list[tuple[str, str]], own: Mapping[str, str], settings: Mapping[str, str], env_local: Mapping[str, str],
            shell: Mapping[str, str], defaults: Mapping[str, str]) -> list[dict]:
    """One row per declared or own variable: the winning value and source, and every place that sets it (winner first)."""
    names: dict[str, str] = {}
    for n, text in declared:
        if NAME_RE.match(n):
            names.setdefault(n, text)
    for n in own:
        names.setdefault(n, "Your own variable")
    out = []
    for n, text in names.items():
        layers = [{"source": s, "value": shown(n, m[n])} for s, m in (("Settings", own), ("Settings", settings), ("env.local.sh", env_local),
                                                                      ("shell", shell)) if n in m]
        if n in own and n in settings:
            del layers[1]
        top = layers[0] if layers else {"source": "default", "value": shown(n, defaults.get(n, ""))}
        why = name_problem(n)
        out.append({"name": n, "help": text, "value": top["value"], "source": top["source"], "layers": layers,
                    "own": n in own and n not in _SET_ELSEWHERE,   # those two are changed in their field above
                    "editable": not why, "why": why})
    return sorted(out, key=lambda r: (not r["own"], r["name"]))
