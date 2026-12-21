"""Setting declarations of the Model Forensic bridge (named in a manifest, builtin_plugins/*.toml). Stdlib only."""
from __future__ import annotations

OWNER = "integrations/gtwb_integ_ref/mf_bridge (Model Forensic bridge, decision 0010)"
_G = "advanced"
_ACTION = {"tab": "mf_bridge", "label": "Open Model Forensic setup", "state": {"setupOpen": True}}


def _s(key: str, typ: str, default, label: str, desc: str, **kw) -> dict:
    return {"key": key, "type": typ, "default": default, "label": label, "description": desc, "group": _G, "owner": OWNER, "locked": True, **kw}


SETTINGS: list[dict] = [
    _s("mf.enabled", "bool", True, "Model Forensic bridge", "Show the Model Forensic tab when a Model Forensic folder is found "
       "(mf.path, GTDEBUG_MF_PATH or the folder model_forensic_pipeline_v2 next to this workspace). Off: the routes answer 'not found' "
       "and no process is ever started."),
    _s("mf.path", "str", "", "Model Forensic folder", "The Model Forensic checkout (the folder with backend/pyproject.toml). Empty: the "
       "environment variable GTDEBUG_MF_PATH, then the sibling folder model_forensic_pipeline_v2, then off. Set it in the "
       "Model Forensic tab (Setup): the tab checks the folder and writes config/mf.local.toml. Not editable in this list (a wrong value would make the "
       "backend read another folder). Or, where the backend runs: GTWB_MF_PATH / GTDEBUG_MF_PATH.", readonly=True, repo=("mf.local.toml", "path"), action=_ACTION),
    _s("mf.command", "str", "", "Model Forensic command", "How to start it: a command line (split at spaces, never run through a shell) or a "
       "JSON list. Empty: the 'mf' program in the Model Forensic folder's own .venv, else 'mf' on the PATH. Only the 'download' sub-command "
       "is ever run with it. Not editable in this list (it decides which program the backend starts): "
       "choose it from the detected programs in the Model Forensic tab (Setup). Or, where the backend runs: GTWB_MF_COMMAND.", readonly=True,
       repo=("mf.local.toml", "command"), action=_ACTION),
    _s("mf.cache_dir", "str", "", "Model Forensic download folder", "Where Model Forensic keeps downloaded files (its artifacts folder, with "
       "runs/<workspace>/<run id>/ inside). Empty: read from its config/storage.local.yaml, MF_DATA_DIR or model-forensic.yaml, else <folder>/.mf/artifacts. Set it in the Model Forensic tab (Setup); or, where the backend runs: GTWB_MF_CACHE_DIR.", readonly=True,
       repo=("mf.local.toml", "cache_dir"), action=_ACTION),
    _s("mf.checkpoint_dir", "str", "", "Checkpoint folder", "Where \"Export to checkpoint folder\" puts a downloaded checkpoint as <run name>_<file name> "
       "(for example keen_chaconia_19q243r203_last.ckpt), flat, for recompute. Empty: nothing is exported. Model Forensic's own download folder is not "
       "changed by it. Set it in the Model Forensic tab (Setup); or, where the backend runs: GTWB_MF_CHECKPOINT_DIR.", readonly=True,
       repo=("mf.local.toml", "checkpoint_dir"), action=_ACTION),
    _s("mf.timeout_s", "int", 7200, "Download time limit", "A download is stopped after this many seconds (checkpoints are large).",
       min=30, max=86400, unit="s"),
]
