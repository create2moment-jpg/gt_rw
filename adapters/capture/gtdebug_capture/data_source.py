"""The data sources of one config: remote (Azure), local folder and local mirrors (owner request 2026-12-06: "select the
local dataset / remote dataset for a given config", as loomy_browser's Source switch).

Runs in the MODEL environment, like ``run_capture`` (reference packages on PYTHONPATH)::

    python -B -m gtdebug_capture.data_source --config_name <cfg> [--data_root <local folder>] [--mirror_root <dir>]

It builds the config with ``run_capture.build_config`` (remote data selected, so no local-path check), reads the raw
``loomy_data_config`` fields, looks at the local folder on THIS machine (which splits have a ``dataset_index``, as
loomy_browser does for a local base path) and lists the complete mirrors per split. It prints one line
``GTDEBUG_DATA_SOURCE {json}`` and exits 0; on failure ``GTDEBUG_DATA_SOURCE {"error": ...}`` and exit 2. Nothing is
downloaded, no index is read and Azure is not contacted. The pure helpers below are stdlib (unit-tested).
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

from . import mirror as mr
from . import safety
from .split_filter import parse_shas

TAG = "GTDEBUG_DATA_SOURCE "


# ----------------------------------------------------------------------------------------------------------------
# pure helpers (stdlib; unit-tested)
# ----------------------------------------------------------------------------------------------------------------

def versions_by_split(versions: Any) -> dict[str, int | None]:
    """``{Usage.TEST: 3}`` -> ``{"TEST": 3}`` (None stays None = latest in the index)."""
    if not versions:
        return {}
    return {mr.enum_name(k): (None if v is None else int(v)) for k, v in dict(versions).items()}


def local_splits(basepath: str | None) -> dict[str, Any]:
    """What a local base path holds on this machine: ``{"exists", "splits", "flat"}``.

    ``splits``: the splits whose Loomy folder has a ``dataset_index`` (``<basepath>/<usage folder>/dataset_index``,
    ``get_dataset_index_location``); ``flat``: the base path itself holds a ``dataset_index`` (a dataset without split
    folders, as loomy_browser distinguishes)."""
    if not basepath:
        return {"exists": False, "splits": [], "flat": False}
    p = Path(os.path.expanduser(str(basepath)))
    if not p.is_dir():
        return {"exists": False, "splits": [], "flat": False}
    splits = [s for s, folder in mr.USAGE_FOLDERS.items() if (p / folder / "dataset_index").is_dir()]
    return {"exists": True, "splits": splits, "flat": (p / "dataset_index").is_dir()}


def _mirror_row(d: Path, m: dict) -> dict:
    loc = m.get("local") or {}
    sel = m.get("selection") or {}
    return {"dir": str(d), "version": loc.get("version"), "recordings": loc.get("recordings"),
            "split_shas": list((m.get("request") or {}).get("split_shas") or []),
            "selection": sel.get("key"), "finished_utc": m.get("finished_utc")}


def mirrors_by_split(root: Path, config_name: str, shas: list[str] | None = None,
                     mirror_dir: Path | None = None) -> dict[str, list[dict]]:
    """The mirrors a capture with Source = mirror would use, per split, newest first: the one in ``mirror_dir``
    (MIRROR_DIR, as 25_eval_capture.sh) or the complete mirrors of this config under ``root`` that hold ``shas``
    (SPLIT_SHA; none = the whole split, mirror.find_mirrors as ``--capture-args-for``)."""
    if mirror_dir is not None:
        m = mr.read_manifest(mirror_dir)
        if not m or m.get("state") != "complete":
            return {}
        return {str((m.get("request") or {}).get("split") or ""): [{**_mirror_row(mirror_dir, m), "from": "MIRROR_DIR"}]}
    out: dict[str, list[dict]] = {}
    for split in mr.USAGE_FOLDERS:
        found = mr.find_mirrors(root, config_name, split, list(shas or []))
        if not found:
            continue
        out[split] = [_mirror_row(d, m) for d, m in found]
    return out


def describe(ldc: Any, config_name: str, data_root: str | None, mirror_root: Path | None,
             shas: list[str] | None = None, mirror_dir: Path | None = None) -> dict:
    """The three sources of a built config's ``loomy_data_config`` (raw fields, not the effective ones)."""
    if ldc is None:
        raise ValueError("this config has no loomy_data_config (not a Loomy config)")
    local_base = data_root or getattr(ldc, "local_dataset_basepath", None)
    local_base = None if local_base is None else str(local_base)
    out = {
        "config": config_name,
        "remote": {"basepath": str(getattr(ldc, "dataset_basepath", "") or ""),
                   "name": str(getattr(ldc, "dataset_name", "") or ""),
                   "versions": versions_by_split(getattr(ldc, "dataset_version", None))},
        "local": {"basepath": local_base, "from": "data_root" if data_root else "config",
                  "config_basepath": getattr(ldc, "local_dataset_basepath", None),
                  "name": getattr(ldc, "local_dataset_name", None) or str(getattr(ldc, "dataset_name", "") or ""),
                  "versions": versions_by_split(getattr(ldc, "local_dataset_version", None)),
                  "relative": bool(local_base) and not os.path.isabs(os.path.expanduser(local_base)),
                  **local_splits(local_base)},
        "mirrors": (mirrors_by_split(mirror_root or Path("."), config_name, shas, mirror_dir)
                    if mirror_root is not None or mirror_dir is not None else {}),
        "mirror_root": None if mirror_root is None else str(mirror_root),
        "mirror_dir": None if mirror_dir is None else str(mirror_dir),
        "split_shas": list(shas or []),
    }
    if out["local"]["relative"]:
        out["local"]["note"] = ("a relative path: the capture runs in its own run folder, so give an absolute Local "
                                "data root")
    return out


# ----------------------------------------------------------------------------------------------------------------
# model-environment glue
# ----------------------------------------------------------------------------------------------------------------

def _build_ldc(config_name: str, work: Path, reference: Path) -> Any:
    from . import run_capture as rc

    args = rc.parse_args(["--config_name", config_name, "--split", "TEST",
                          "--overrides", "loomy_data_config.use_local_dataset=False"])
    config, _notes = rc.build_config(args, work, reference)
    return getattr(config, "loomy_data_config", None)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="gtdebug_capture.data_source", description=__doc__.split("\n")[0])
    p.add_argument("--config_name", "--config-name", dest="config_name", required=True)
    p.add_argument("--data_root", "--data-root", dest="data_root", default=None,
                   help="the Local data root to look at (default: the config's local_dataset_basepath)")
    p.add_argument("--mirror_root", "--mirror-root", dest="mirror_root", default=None,
                   help="root of the mirrors (default $GTDEBUG_MIRROR_ROOT or <workspace>/artifacts/data_mirror)")
    p.add_argument("--split_sha", "--split-sha", dest="split_sha", default=None,
                   help="only mirrors that hold these split SHAs (as the capture picks one with SPLIT_SHA)")
    p.add_argument("--mirror_dir", "--mirror-dir", dest="mirror_dir", default=None,
                   help="the mirror a capture would use (MIRROR_DIR), instead of searching --mirror_root")
    return p.parse_args(argv)


def sweep_stale(probe_root: Path, max_age_s: float = 3600.0) -> None:
    """Remove the work folders of earlier probes that were killed before their own cleanup."""
    if not probe_root.is_dir():
        return
    now = dt.datetime.now().timestamp()
    for d in probe_root.glob("data_source_*"):
        with contextlib.suppress(OSError):
            if d.is_dir() and now - d.stat().st_mtime > max_age_s:
                shutil.rmtree(d, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    opts = parse_args(argv)
    work: Path | None = None
    try:
        shas = parse_shas(opts.split_sha)
        layout = safety.resolve_layout()
        ws, reference = layout.output_root, layout.reference
        root = Path(opts.mirror_root or os.environ.get("GTDEBUG_MIRROR_ROOT") or ws / "artifacts" / mr.MIRROR_DIRNAME)
        sweep_stale(ws / "artifacts" / "_probe")
        work = ws / "artifacts" / "_probe" / f"data_source_{dt.datetime.now():%Y%m%dT%H%M%S}_{os.getpid()}"
        safety.apply_isolation(work, reference=reference, workspace_root=ws)
        cwd = work / "_env" / "cwd"
        cwd.mkdir(parents=True, exist_ok=True)
        os.chdir(cwd)
        res = describe(_build_ldc(opts.config_name, work, reference), opts.config_name, opts.data_root, root, shas,
                       Path(opts.mirror_dir) if opts.mirror_dir else None)
    except (Exception, SystemExit) as e:   # one answer line for the workbench, whatever failed
        print(TAG + json.dumps({"config": opts.config_name, "error": f"{type(e).__name__}: {e}"}), flush=True)
        return 2
    finally:
        if work is not None:
            os.chdir(Path.home())
            shutil.rmtree(work, ignore_errors=True)
    print(TAG + json.dumps(res), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
