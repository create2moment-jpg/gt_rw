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
from pathlib import Path
from typing import Any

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
CONFIG_ORDER = ("train", "evaluate_torch_offline")
CKPT_SUFFIX = ".ckpt"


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
    """``{rel_path, path, size}`` of an existing file inside the cache, else None. Only ``rel_path`` is used."""
    rel = entry.get("rel_path") if isinstance(entry, dict) else None
    if not isinstance(rel, str) or not rel or len(rel) > 1024 or "\0" in rel:
        return None
    full = contained(root, run_dir / rel)           # an absolute rel_path replaces run_dir: still has to be inside the cache
    if full is None or not full.is_file():
        return None
    try:
        size = full.stat().st_size
    except OSError:
        return None
    return {"rel_path": rel.replace("\\", "/"), "path": str(full), "size": size}


def _ckpt_rank(f: dict) -> tuple[int, str]:
    return (0 if os.path.basename(f["rel_path"]) == "last.ckpt" else 1, f["rel_path"])


def _config_rank(f: dict) -> tuple[int, str]:
    name = f["name"]
    return (CONFIG_ORDER.index(name) if name in CONFIG_ORDER else len(CONFIG_ORDER), f["rel_path"])


def files_of(run_dir: Path, root: Path) -> dict | None:
    """The checkpoints and composed configs of a downloaded run (None without a readable manifest), best first."""
    doc = _read_manifest(run_dir, root)
    if doc is None:
        return None
    ckpts: list[dict] = []
    configs: list[dict] = []
    seen: set[str] = set()
    for entry in doc["files"][:MAX_ENTRIES]:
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
            ckpts.append(f)
    ckpts.sort(key=_ckpt_rank)
    configs.sort(key=_config_rank)
    return {"checkpoint": ckpts[0] if ckpts else None, "checkpoints": ckpts[:20], "configs": configs[:20],
            "updated_at": doc.get("updated_at") if isinstance(doc.get("updated_at"), str) else "", "entries": len(doc["files"])}


def _dirs(p: Path) -> list[Path]:
    try:
        return sorted(d for d in p.iterdir() if _NAME_RE.fullmatch(d.name) and d.is_dir())
    except OSError:
        return []


def list_runs(cache_dir: str) -> list[dict]:
    """The runs that have a download manifest in MF's cache, newest first."""
    root = runs_root(cache_dir)
    out: list[dict] = []
    for b in _dirs(root):
        for r in _dirs(b):
            got = files_of(r, root)
            if got is not None:
                out.append({"run": f"{b.name}:{r.name}", "backend": b.name, "run_id": r.name, **got})
            if len(out) >= MAX_RUNS:
                break
    out.sort(key=lambda x: x["updated_at"], reverse=True)
    return out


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


def resolve(cache_dir: str, run: str) -> dict:
    """``{run, checkpoint, checkpoints, configs}`` of a downloaded run, every path checked to exist inside the cache."""
    root = runs_root(cache_dir)
    d = run_dir(cache_dir, run)
    got = files_of(d, root)
    if got is None:
        raise NotDownloaded(f"run {run!r} has no readable download manifest in the Model Forensic download folder")
    return {"run": f"{d.parent.name}:{d.name}", "backend": d.parent.name, "run_id": d.name, **got}
