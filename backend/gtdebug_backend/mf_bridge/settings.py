"""Setting declarations of the Model Forensic bridge (named in settings/registry.py DECLARING_MODULES). Stdlib only."""
from __future__ import annotations

OWNER = "backend/gtdebug_backend/mf_bridge (Model Forensic bridge, decision 0010)"
_G = "advanced"


def _s(key: str, typ: str, default, label: str, desc: str, **kw) -> dict:
    return {"key": key, "type": typ, "default": default, "label": label, "description": desc, "group": _G, "owner": OWNER, **kw}


SETTINGS: list[dict] = [
    _s("mf.enabled", "bool", True, "Model Forensic bridge", "Show the Model Forensic tab when a Model Forensic folder is found "
       "(mf.path, GTDEBUG_MF_PATH or the folder model_forensic_pipeline_v2 next to this workspace). Off: the routes answer 'not found' "
       "and no process is ever started."),
    _s("mf.path", "str", "", "Model Forensic folder", "The Model Forensic checkout (the folder with backend/pyproject.toml). Empty: the "
       "environment variable GTDEBUG_MF_PATH, then the sibling folder model_forensic_pipeline_v2, then off. Read-only here: set "
       "GTWB_MF_PATH (or GTDEBUG_MF_PATH) where the backend runs, or path in config/mf.local.toml.", readonly=True, repo=("mf.local.toml", "path")),
    _s("mf.command", "str", "", "Model Forensic command", "How to start it: a command line (split at spaces, never run through a shell) or a "
       "JSON list. Empty: the 'mf' program in the Model Forensic folder's own .venv, else 'mf' on the PATH. Only the 'download' sub-command "
       "is ever run with it. Read-only here (it decides which program the backend starts): set GTWB_MF_COMMAND where the backend runs, "
       "or command in config/mf.local.toml.", readonly=True, repo=("mf.local.toml", "command")),
    _s("mf.cache_dir", "str", "", "Model Forensic download folder", "Where Model Forensic keeps downloaded files (its artifacts folder, with "
       "runs/<workspace>/<run id>/ inside). Empty: read from its config/storage.local.yaml, MF_DATA_DIR or model-forensic.yaml, else <folder>/.mf/artifacts. Read-only here: GTWB_MF_CACHE_DIR or cache_dir in config/mf.local.toml.", readonly=True,
       repo=("mf.local.toml", "cache_dir")),
    _s("mf.timeout_s", "int", 7200, "Download time limit", "A download is stopped after this many seconds (checkpoints are large).",
       min=30, max=86400, unit="s"),
]
