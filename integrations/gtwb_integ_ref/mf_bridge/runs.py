"""Run ids, MF's download manifest and the files of a downloaded run (decision 0010). Read-only, stdlib only.

MF keeps a download at ``<artifacts>/runs/<workspace>/<run id>/`` with ``download_manifest.json`` next to the files. Each manifest entry has
``rel_path`` (relative to that folder; a pipeline's stage files sit under ``stages/<stage>/``, a link into the stage's own run folder) and
``local_path`` (an absolute path of the machine that downloaded: not trusted, never read here). Every path handed out is resolved and must
stay inside ``<artifacts>/runs``, and the file must exist.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from .venv import is_special

RUN_ID_RE = re.compile(r"(?:[A-Za-z0-9][A-Za-z0-9_.-]{0,63}:)?[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,191}")
# what the tab may ask for: MF profile names (domain/downloads.py DownloadProfile); "both" = checkpoint_only then configs
PROFILES: dict[str, tuple[str, ...]] = {"checkpoint_only": ("checkpoint_only",), "configs": ("configs",),
                                        "both": ("checkpoint_only", "configs")}
MANIFEST = "download_manifest.json"
MAX_MANIFEST_BYTES = 16 * 1024 * 1024
MAX_ENTRIES = 20000
MAX_RUNS = 300
CONFIG_NAME = "composed_config.yaml"
NAME_LINE = re.compile(r"^config_name:[ \t]*['\"]?([A-Za-z0-9_.-]{1,200})['\"]?[ \t]*$", re.M)
MAX_CONFIG_CHARS = 4_000_000
CONFIG_ORDER = ("train", "evaluate_torch_offline")
CKPT_SUFFIX = ".ckpt"
MAX_CKPTS = 500               # checkpoints listed per run (MF's checkpoint_only fetches every epoch)
SCAN_BUDGET_S = 5.0           # time for the whole listing; a cut listing says ``truncated``
MAX_STAGES = 50
# the first folders inside a stage's own files; a path "<x>/stage_output/..." is stage x of the layout <run>/<stage>/... (the old layout is stages/<stage>/...)
STAGE_CONTENT = ("stage_output", "user_logs", "outputs", "summaries")
_EPOCH = re.compile(r"epoch=(\d+)")
_STEP = re.compile(r"step=(\d+)")


class NotDownloaded(LookupError):
    """The run has no usable download in MF's cache (a 404)."""


def validate_run_id(value: Any) -> str:
    """``<run id>`` or ``<workspace>:<run id>``: letters, digits, ``_ . -`` (first character a letter or digit), so it can never be an option."""
    if not isinstance(value, str) or not RUN_ID_RE.fullmatch(value):
        raise ValueError("run_id: letters, digits, _ . - (optionally <workspace>:<run id>), at most 128 characters, starting with a letter or digit")
    return value


def split_run(run: str) -> tuple[str, str]:
    backend, sep, rid = run.partition(":")
    return (backend, rid) if sep else ("", run)


def runs_root(cache_dir: str) -> Path:
    return Path(cache_dir) / "runs"


def contained(root: Path, p: Path) -> Path | None:
    """``p`` resolved (symlinks followed) when it is ``root`` or below it, else None."""
    try:
        base, full = root.resolve(), p.resolve()
    except (OSError, RuntimeError, ValueError):
        return None
    return full if full == base or base in full.parents else None


def _read_manifest(run_dir: Path, root: Path) -> dict | None:
    m = contained(root, run_dir / MANIFEST)
    if m is None or not m.is_file():
        return None
    try:
        if m.stat().st_size > MAX_MANIFEST_BYTES:
            return None
        with open(m, encoding="utf-8") as fh:
            doc = json.load(fh)
    except (OSError, ValueError, RecursionError):
        return None
    return doc if isinstance(doc, dict) and isinstance(doc.get("files"), list) else None


def _file(entry: Any, run_dir: Path, root: Path) -> dict | None:
    """``{rel_path, path, run_path, size}`` of an existing file inside the cache, else None. Only ``rel_path`` is used. ``path`` is resolved
    (a stage file lies in the stage's uuid folder); ``run_path`` is the same file under the run's name (``<run>/stages/<stage>/...``), as
    Model Forensic's download prints it: the one shown to the user."""
    rel = entry.get("rel_path") if isinstance(entry, dict) else None
    if not isinstance(rel, str) or not rel or len(rel) > 1024 or "\0" in rel:
        return None
    if _not_relative(rel):                          # before any filesystem call: resolving a network path contacts that host
        return None
    full = contained(root, run_dir / rel)
    if full is None or not full.is_file():
        return None
    try:
        size = full.stat().st_size
    except OSError:
        return None
    rel = rel.replace("\\", "/")
    return {"rel_path": rel, "path": str(full), "run_path": os.path.normpath(run_dir / rel), "size": size, "mtime": _mtime(full)}


def _not_relative(rel: str) -> bool:
    """Absolute, drive-qualified, rooted, UNC or device paths (``\\\\host\\share``, ``//host``, ``\\??\\``): never a manifest ``rel_path``."""
    w = PureWindowsPath(rel)
    return is_special(rel) or PurePosixPath(rel).is_absolute() or w.is_absolute() or bool(w.drive) or bool(w.root)


def _mtime(p: Path) -> float:
    try:
        return round(p.stat().st_mtime, 3)
    except OSError:
        return 0.0


def parse_ckpt_name(rel_path: str) -> dict[str, Any]:
    """``{name, epoch, step, stage}`` of a checkpoint path: ``epoch=N-step=M.ckpt`` gives N and M (None when absent), the stage comes from
    ``stages/<stage>/...``."""
    parts = rel_path.replace("\\", "/").split("/")
    name = parts[-1]
    e, st = _EPOCH.search(name), _STEP.search(name)
    stage = parts[1] if len(parts) > 2 and parts[0] == "stages" else parts[0] if len(parts) > 2 and parts[0] not in STAGE_CONTENT and parts[1] in STAGE_CONTENT else ""
    return {"name": name, "epoch": int(e.group(1)) if e else None, "step": int(st.group(1)) if st else None, "stage": stage}


def _ckpt_rank(f: dict) -> tuple:
    """``last.ckpt`` first (the training stage's before another stage's), then the highest step, then the highest epoch, then the newest file, then the path."""
    last = os.path.basename(f["rel_path"]) == "last.ckpt"
    step = f.get("step")
    return (0 if last else 1, 0 if str(f.get("stage") or "").lower() == "train" else 1, -(step if step is not None else -1), -(f.get("epoch") if f.get("epoch") is not None else -1), -float(f.get("mtime") or 0), f["rel_path"])


def _config_rank(f: dict) -> tuple[int, str]:
    name = f["name"]
    return (CONFIG_ORDER.index(name) if name in CONFIG_ORDER else len(CONFIG_ORDER), f["rel_path"])


def files_of(run_dir: Path, root: Path, deadline: float | None = None) -> dict | None:
    """The checkpoints (all of them, at most MAX_CKPTS) and composed configs of a downloaded run (None without a readable manifest), best first.
    ``checkpoint`` is the default pick: ``last.ckpt``, else the highest step. ``deadline`` (time.monotonic) cuts the scan: ``truncated``."""
    doc = _read_manifest(run_dir, root)
    if doc is None:
        return None
    ckpts: list[dict] = []
    configs: list[dict] = []
    seen: set[str] = set()
    truncated = len(doc["files"]) > MAX_ENTRIES
    for entry in doc["files"][:MAX_ENTRIES]:
        if deadline is not None and time.monotonic() > deadline:
            truncated = True
            break
        rel = entry.get("rel_path") if isinstance(entry, dict) else None
        if not isinstance(rel, str) or rel in seen:
            continue
        base = rel.replace("\\", "/").rsplit("/", 1)[-1]
        if not (base.endswith(CKPT_SUFFIX) or base == CONFIG_NAME):
            continue
        seen.add(rel)
        f = _file(entry, run_dir, root)
        if f is None:
            continue
        if base == CONFIG_NAME:
            parts = f["rel_path"].split("/")
            configs.append({**f, "name": parts[-2] if len(parts) > 1 else "run"})
        else:
            ckpts.append({**f, **parse_ckpt_name(f["rel_path"])})
    ckpts.sort(key=_ckpt_rank)
    configs.sort(key=_config_rank)
    return {"checkpoint": ckpts[0] if ckpts else None, "checkpoints": ckpts[:MAX_CKPTS], "checkpoints_total": len(ckpts), "configs": configs[:20],
            "updated_at": doc.get("updated_at") if isinstance(doc.get("updated_at"), str) else "", "entries": len(doc["files"]), "truncated": truncated,
            "stages": stages_of(run_dir, root)}


def stages_of(run_dir: Path, root: Path) -> list[dict]:
    """The stage run folders a pipeline run links to (``stages/<stage>`` is a link into the stage's own run folder, often a uuid):
    ``{stage, folder, backend}`` for those that resolve to another run folder inside the cache."""
    out: list[dict] = []
    try:
        kids = sorted(d for d in (run_dir / "stages").iterdir() if _NAME_RE.fullmatch(d.name))[:MAX_STAGES]
    except OSError:
        return out
    for d in kids:
        try:
            link = os.readlink(d)
        except OSError:
            link = None                                  # not a link (or not readable): a plain folder
        if link is not None and is_special(link):
            continue                                     # a link to a network path: resolving it would contact the host
        target = contained(root, d)
        if target is not None and target.is_dir() and target.parent.parent == root.resolve() and target != run_dir.resolve():
            out.append({"stage": d.name, "folder": target.name, "backend": target.parent.name})
    return out


def _dirs(p: Path) -> list[Path]:
    try:
        return sorted(d for d in p.iterdir() if _NAME_RE.fullmatch(d.name) and d.is_dir())
    except OSError:
        return []


def _inside(path: str, folder: Path) -> bool:
    try:
        return folder in Path(path).parents
    except (OSError, ValueError):
        return False


def list_runs_doc(cache_dir: str) -> dict:
    """``{runs, truncated}``: the runs that have a download manifest in MF's cache, newest first. ``truncated`` when the time budget, MAX_RUNS or a
    run's own limits cut the listing."""
    root = runs_root(cache_dir)
    deadline = time.monotonic() + SCAN_BUDGET_S
    out: list[dict] = []
    truncated = False
    for b in _dirs(root):
        if truncated:
            break
        for r in _dirs(b):
            if time.monotonic() > deadline or len(out) >= MAX_RUNS:
                truncated = True
                break
            got = files_of(r, root, deadline)
            if got is not None:
                truncated = truncated or got["truncated"]
                out.append({"run": f"{b.name}:{r.name}", "backend": b.name, "run_id": r.name, **got})
    # A pipeline run's stage folders (uuid names) hold the files its manifest links to: show them under the run's name, the uuid as a detail.
    # Only when one of the run's listed checkpoints really lies in that folder (a stray link must not hide an unrelated run).
    base = root.resolve()
    folded = {(st["backend"], st["folder"]) for row in out for st in row["stages"]
              if any(_inside(c["path"], base / st["backend"] / st["folder"]) for c in row["checkpoints"])}
    out = [row for row in out if (row["backend"], row["run_id"]) not in folded]
    out.sort(key=lambda x: x["updated_at"], reverse=True)
    return {"runs": out, "truncated": truncated}


def list_runs(cache_dir: str) -> list[dict]:
    return list_runs_doc(cache_dir)["runs"]


def run_dir(cache_dir: str, run: str) -> Path:
    """The folder of a run in the cache; without a workspace prefix the one workspace that holds the run id."""
    root = runs_root(cache_dir)
    backend, rid = split_run(validate_run_id(run))
    if backend:
        return root / backend / rid
    hits = [b / rid for b in _dirs(root) if (b / rid / MANIFEST).is_file()]
    if len(hits) > 1:
        raise ValueError(f"run id {rid!r} is downloaded under several workspaces ({', '.join(h.parent.name for h in hits)}): use <workspace>:<run id>")
    if not hits:
        raise NotDownloaded(f"run {rid!r} is not in the Model Forensic download folder")
    return hits[0]


def config_name_of(path: str) -> str:
    """The name of the model config a composed_config.yaml was made from: its own top-level ``config_name`` (fields of that name further in mean other
    things). "" = it does not say. No yaml library: one line is looked for."""
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            found = NAME_LINE.search(fh.read(MAX_CONFIG_CHARS))
    except OSError:
        return ""
    return found.group(1) if found else ""


def resolve(cache_dir: str, run: str) -> dict:
    """``{run, checkpoint, checkpoints, configs, config_name}`` of a downloaded run, every path checked to exist inside the cache. ``config_name``: the model
    config it was trained with, from the best composed config that says it (the one of the training first); "" = not known."""
    root = runs_root(cache_dir)
    d = run_dir(cache_dir, run)
    got = files_of(d, root, time.monotonic() + SCAN_BUDGET_S)
    if got is None:
        raise NotDownloaded(f"run {run!r} has no readable download manifest in the Model Forensic download folder")
    name = next((x for c in got["configs"] if (x := config_name_of(c["path"]))), "")
    return {"run": f"{d.parent.name}:{d.name}", "backend": d.parent.name, "run_id": d.name, **got, "config_name": name}
