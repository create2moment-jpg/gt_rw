"""Helpers shared by the stage modules: model-environment commands, JSON results, the explain report, settings."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from ..core import FAIL, PASS, SKIP, WARN, Runner, StageCtx
from ..env import PROBES, WS

# Default = the online 1v5r trifocal config (camera + radar); the lidar GT config is an explicit extra
# (--config-gt / --checkpoint-gt) that runs only the lidar parts (F-58, GT explain).
DEFAULT_CONFIG = "sparse_detection_temporal_1v5r_loomy_trifocal"
GT_CONFIG = "sparse_detection_temporal_ground_truth_loomy"


def opt(r: Runner, name: str, default: Any = None) -> Any:
    return getattr(r.s, name, default)


def py(r: Runner) -> str:
    """The model environment's interpreter (``--python``, default: the one running the validator)."""
    return str(opt(r, "python") or sys.executable)


def work(r: Runner) -> Path:
    """Model-side output root (inside the workspace: run_capture / the live server refuse anything else)."""
    return Path(r.shared["work_dir"])


def frames(r: Runner, cap: int | None = None, quick: int | None = None) -> int:
    """``--frames`` (default 20), at most ``cap``, and at most ``quick`` with --quick."""
    n = int(opt(r, "frames") or 20)
    if cap is not None:
        n = min(n, cap)
    if r.quick and quick is not None:
        n = min(n, quick)
    return max(1, n)


def seqs(r: Runner) -> str:
    """``--sequences`` for the data captures (default "1": the first sequence)."""
    v = str(opt(r, "sequences") or "1").strip()
    return v or "1"


def data_argv(r: Runner, *, config: str | None = None, checkpoint: str | bool | None = True) -> list[str]:
    """run_capture options for data / weights / config (shared by every capture, equivalence and live command)."""
    argv = ["--config_name", config or opt(r, "config_name") or DEFAULT_CONFIG, "--split", opt(r, "split") or "TINY_VAL"]
    ck = opt(r, "checkpoint") if checkpoint is True else checkpoint
    if ck:
        argv += ["--checkpoint", str(ck)]
    if opt(r, "data_root"):
        argv += ["--data_root", str(opt(r, "data_root"))]
    if opt(r, "dataset_name"):
        argv += ["--dataset_name", str(opt(r, "dataset_name"))]
    if opt(r, "allow_data_read_from_reference"):
        argv += ["--allow_data_read_from_reference"]
    if opt(r, "split_sha"):
        argv += ["--split_sha", str(opt(r, "split_sha"))]
    if int(opt(r, "num_workers") or 0) > 0:
        argv += ["--num_workers", str(int(opt(r, "num_workers")))]
    if opt(r, "overrides"):
        argv += ["--overrides", *opt(r, "overrides")]
    return argv


def is_1v5r_config(name: object) -> bool:
    return "1v5r" in str(name or "")


def model_1v5r(r: Runner) -> tuple[str, str] | None:
    """(config, checkpoint) of the 1v5r model for the 1v5r checks (E4, R3, S1 rate, S6): the explicit
    ``--config-1v5r`` / ``--checkpoint-1v5r`` pair, else the main config when it is a 1v5r config."""
    c, k = opt(r, "config_1v5r"), opt(r, "checkpoint_1v5r")
    if c and k:
        return (c, k)
    main_c, main_k = opt(r, "config_name") or DEFAULT_CONFIG, opt(r, "checkpoint")
    if is_1v5r_config(main_c) and main_k:
        return (str(main_c), str(main_k))
    return None


def lidar_model(r: Runner) -> tuple[str, str | None] | None:
    """(config, checkpoint) the lidar-only checks run on: ``--config-gt`` / ``--checkpoint-gt`` when given, else the
    main config when it has the reference lidar (``--config-name`` GT), else None (the lidar checks SKIP)."""
    from .data import config_has_lidar  # local import: data imports this module

    gc = opt(r, "config_gt")
    if gc:
        return (str(gc), opt(r, "checkpoint_gt"))
    if config_has_lidar(r):
        return (str(opt(r, "config_name") or DEFAULT_CONFIG), opt(r, "checkpoint"))
    return None


def capture_cmd(r: Runner, out: Path, *extra: str, config: str | None = None, checkpoint: Any = True) -> list[str]:
    return [py(r), "-B", "-m", "gtdebug_capture.run_capture", *data_argv(r, config=config, checkpoint=checkpoint),
            "--out", str(out), *extra]


def equiv_cmd(r: Runner, out: Path, *extra: str) -> list[str]:
    return [py(r), "-B", "-m", "gtdebug_capture.equivalence", *data_argv(r), "--out", str(out), *extra]


def probe_cmd(r: Runner, script: str, json_out: Path, *extra: str) -> list[str]:
    return [py(r), "-B", str(PROBES / script), "--json_out", str(json_out), *extra]


def probe_out(r: Runner, name: str) -> Path:
    p = Path(r.out_dir) / "probes" / f"{name}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def read_json(path: str | os.PathLike) -> dict | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def last_json(text: str) -> dict | None:
    """The last top-level JSON object printed to a log (tools print a report and exit)."""
    end = text.rfind("}")
    while end != -1:
        start = text.rfind("\n{", 0, end)
        cand = text[(start + 1 if start != -1 else 0): end + 1]
        try:
            v = json.loads(cand)
            if isinstance(v, dict):
                return v
        except ValueError:
            pass
        if start == -1:
            return None
        end = text.rfind("}", 0, start)
    return None


def explain_report(sc: StageCtx, run_dir: Path, name: str, *, autocast: bool | None = None,
                   max_frames: int | None = None) -> dict | None:
    """``python -B -m gtdebug_capture.explain.report <run>`` (stdlib) -> its JSON, or None."""
    cmd = [py(sc.runner), "-B", "-m", "gtdebug_capture.explain.report", str(run_dir)]
    if autocast:
        cmd.append("--autocast")
    if max_frames:
        cmd += ["--max_frames", str(max_frames)]
    res = sc.run(f"report_{name}", cmd, timeout_s=900, cwd=str(WS))
    rep = last_json(res.text())
    if rep is not None:
        p = probe_out(sc.runner, f"report_{name}")
        p.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return rep


def status_for(cond: bool | None, fail: str = FAIL) -> str:
    return SKIP if cond is None else PASS if cond else fail


def fmt_worst(rep: dict | None, keys: list[str]) -> dict:
    w = ((rep or {}).get("capture_checks") or {}).get("worst") or {}
    return {k: w.get(k) for k in keys}


def bundle_or_none(r: Runner, name: str) -> Path | None:
    p = (r.shared.get("bundles") or {}).get(name)
    return Path(p) if p and (Path(p) / "manifest.json").is_file() else None


def remember_bundle(r: Runner, name: str, path: Path) -> None:
    if (path / "manifest.json").is_file():
        r.shared.setdefault("bundles", {})[name] = str(path)


__all__ = ["FAIL", "PASS", "SKIP", "WARN"]
