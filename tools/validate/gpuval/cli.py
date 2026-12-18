"""Command line of the GPU validation (``tools/validate/validate_gpu.py``); runbook docs/runbooks/GPU_VALIDATION.md."""
from __future__ import annotations

import argparse
import contextlib
import os
import platform
import shlex
import signal
import sys
import time
from pathlib import Path
from typing import Any

from . import report as REP
from .core import FAIL, Runner, Stage
from .env import WS, child_env, is_inside, reference_config
from .stages import build, estimate

EPILOG = """examples (from the workspace root, model environment active):
  tools/validate/run_validation.sh --checkpoint /ckpt/gt.ckpt --data-root ~/data/dyo_ground_truth_loomy
  tools/validate/run_validation.sh --checkpoint ... --quick --bundle-report
  python tools/validate/validate_gpu.py --dry-run                 # dev box: S0 + non-torch parts, plan of the rest
  python tools/validate/validate_gpu.py --stages S5,S6 --checkpoint ...
  python tools/validate/validate_gpu.py --bundle-report-from <report dir> [--no-images]
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="validate_gpu.py", description="GT Research Workspace: one-command GPU / Linux "
                                "validation with one report (S0-S9).", epilog=EPILOG,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("what to run")
    g.add_argument("--stages", default=None, help="comma list of stage ids to run (S0,S2 or 0,2); default all")
    g.add_argument("--skip", default=None, help="comma list of stage ids to skip")
    g.add_argument("--quick", action="store_true", help="fewer frames / variants (about 1 h instead of 2 h)")
    g.add_argument("--dry-run", dest="dry_run", action="store_true",
                   help="run S0 and the non-torch stages only, print what the others would run and why they skip")
    g.add_argument("--list", action="store_true", help="list the stages with their checks and estimates, then exit")
    g.add_argument("--frames", type=int, default=20, help="frames per capture (default 20; S1 reads >= 200)")
    g.add_argument("--num-workers", dest="num_workers", type=int, default=0,
                   help="DataLoader workers of every capture (W33; frames are kept in sequence order); default 0")
    g.add_argument("--sequences", default="1",
                   help="sequences per data capture (S2 standard/detailed, S3 explain, S5 r0/r1): a number (the first "
                        "N) or comma-separated names; default 1. Fixed-size checks (recorder, Ctrl-C, patches) keep 1. "
                        "Time grows with sequences x frames; the stage time boxes still apply (--budget-minutes)")
    g.add_argument("--integrity-timeout-min", dest="integrity_timeout_min", type=float, default=30.0,
                   help="time box of one integrity scan of the reference (S0 snapshot + verify, S9 verify)")
    g.add_argument("--budget-minutes", dest="budget_minutes", type=float, default=0.0,
                   help="overall time budget; stages that would start after it are SKIP (0 = per-stage boxes only)")
    m = p.add_argument_group("model and data")
    m.add_argument("--checkpoint", default=None, help="checkpoint (.ckpt) of the main config")
    m.add_argument("--config-name", dest="config_name", default="sparse_detection_temporal_1v5r_loomy_trifocal",
                   help="main config (default: the online 1v5r trifocal config; the GT lidar config also works here)")
    m.add_argument("--config-gt", dest="config_gt", default=None,
                   help="optional lidar GT config for the lidar-only checks (F-58, GT explain) next to a 1v5r main config")
    m.add_argument("--checkpoint-gt", dest="checkpoint_gt", default=None, help="checkpoint of --config-gt")
    m.add_argument("--data-root", dest="data_root", default=None, help="local Loomy dataset base path (copied into "
                   "the workspace, adapters/capture/README.md setup step 4)")
    m.add_argument("--dataset-name", dest="dataset_name", default=None)
    m.add_argument("--split", default="TINY_VAL", help="xtorch Usage member (TINY_VAL = tiny_test)")
    m.add_argument("--split-sha", dest="split_sha", default=None,
                   help="evaluate only recordings of these Loomy split SHAs (split_hash; comma-separated, full or a "
                        "unique prefix of >= 7 chars); passed to every capture and data probe")
    m.add_argument("--allow-data-read-from-reference", dest="allow_data_read_from_reference", action="store_true")
    m.add_argument("--config-1v5r", dest="config_1v5r", default=None,
                   help="a 1v5r config (E4, R3, S6, S1 rate); default: the main config when it is a 1v5r one")
    m.add_argument("--checkpoint-1v5r", dest="checkpoint_1v5r", default=None)
    lid = m.add_mutually_exclusive_group()
    lid.add_argument("--has-lidar", dest="has_lidar", action="store_true", default=None,
                     help="the main config has the reference lidar (default: guessed from the config name)")
    lid.add_argument("--no-lidar", dest="has_lidar", action="store_false",
                     help="the main config is camera + radar only (lidar checks SKIP)")
    m.add_argument("--python", default=None, help="model environment interpreter for the children (default: this one)")
    m.add_argument("--overrides", nargs="*", action="extend", default=[],
                   help="extra key=value config overrides (all captures); added to the defaults file's overrides")
    t = p.add_argument_group("training probe (S7)")
    t.add_argument("--with-train", dest="with_train", action="store_true", help="T3 smoke run (2 GPUs, 300 steps)")
    t.add_argument("--train-args", dest="train_args", default=None, help="multimodal/train.py arguments for T3")
    t.add_argument("--t2-metrics", dest="t2_metrics", nargs=2, default=None, metavar=("A", "B"))
    t.add_argument("--t2-ckpt", dest="t2_ckpt", nargs=2, default=None, metavar=("A", "B"))
    o = p.add_argument_group("output")
    o.add_argument("--out", default=None, help="report folder (default <cache_root>/bundles/_gpu_validation/<id>, "
                   "the W24 cache resolver)")
    o.add_argument("--work-dir", dest="work_dir", default=None,
                   help="captures / live server output (default <workspace>/artifacts/runs/<id>; must be inside the "
                        "workspace: the capture safety layer refuses anything else)")
    o.add_argument("--no-write-measured", dest="no_write_measured", action="store_true",
                   help="keep the S6 measured values in the report only (no config/hardware.measured.json)")
    o.add_argument("--bundle-report", dest="bundle_report", action="store_true", help="zip the report folder at the end")
    o.add_argument("--bundle-report-from", dest="bundle_report_from", default=None, metavar="DIR",
                   help="only zip an existing report folder")
    o.add_argument("--no-images", dest="no_images", action="store_true", help="leave the contact sheet out of the zip")
    o.add_argument("--rss-limit-mb", dest="rss_limit_mb", type=float, default=8192.0,
                   help="S8 backend RSS bound when the hardware RAM budget is unknown")
    o.add_argument("--no-defaults-file", dest="no_defaults_file", action="store_true",
                   help="ignore config/validation.toml and config/validation.local.toml")
    argv = normalise_option_spelling(p, sys.argv[1:] if argv is None else list(argv))
    files: list[str] = []
    if "--no-defaults-file" not in argv:
        file_defaults, files = load_defaults_files(p)
        p.set_defaults(**file_defaults)
    a = p.parse_args(argv)
    a.defaults_files = files
    return a


def normalise_option_spelling(p: argparse.ArgumentParser, argv: list[str]) -> list[str]:
    """Accept underscore spellings of the dashed options (``--config_name`` = ``--config-name``), as used by
    run_capture; values (e.g. ``--overrides a_b=1``) are never touched, only option names known to the parser."""
    known = {s for act in p._actions for s in act.option_strings}
    out: list[str] = []
    for tok in argv:
        if tok.startswith("--") and "_" in tok:
            name, eq, val = tok.partition("=")
            dashed = name.replace("_", "-")
            if name not in known and dashed in known:
                tok = dashed + eq + val
        out.append(tok)
    return out


DEFAULTS_FILES = ("validation.toml", "validation.local.toml")   # repo defaults, then this machine (git-ignored)


def load_defaults_files(p: argparse.ArgumentParser, config_dir: Path | None = None) -> tuple[dict[str, Any], list[str]]:
    """Defaults for any option from ``config/validation.toml`` and the git-ignored ``config/validation.local.toml``
    (``[defaults]`` table, keys = option names with ``-`` or ``_``). Precedence: built-in < repo file < local file <
    command line. ``overrides`` lists are concatenated (repo, local, then command line)."""
    import tomllib

    known = {act.dest: act for act in p._actions if act.dest not in ("help",)}
    merged: dict[str, Any] = {}
    used: list[str] = []
    for name in DEFAULTS_FILES:
        f = (config_dir or WS / "config") / name
        if not f.is_file():
            continue
        with open(f, "rb") as fh:
            table = tomllib.load(fh).get("defaults") or {}
        for raw_key, value in table.items():
            key = str(raw_key).replace("-", "_")
            if key not in known:
                raise SystemExit(f"{f}: unknown option {raw_key!r} in [defaults]")
            if key == "overrides":
                if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                    raise SystemExit(f"{f}: [defaults] overrides must be a list of 'key=value' strings")
                merged["overrides"] = [*merged.get("overrides", []), *value]
            else:
                merged[key] = value
        used.append(str(f))
    return merged, used


def norm_ids(spec: str | None, valid: list[str]) -> set[str] | None:
    if not spec:
        return None
    out = set()
    for tok in spec.replace(" ", "").split(","):
        if not tok:
            continue
        sid = tok.upper() if tok.upper().startswith("S") else f"S{tok}"
        if sid not in valid:
            raise SystemExit(f"unknown stage {tok!r}; valid: {', '.join(valid)}")
        out.add(sid)
    return out


def store_python_virtualises(path: Path, exe: str | None = None, env: dict[str, str] | None = None) -> bool:
    """Windows: the Microsoft Store Python (WindowsApps) writes below %LOCALAPPDATA% land in its private package
    folder (MSIX file-system virtualisation), so other programs would not find them."""
    exe = exe if exe is not None else sys.executable
    env = dict(os.environ) if env is None else env
    lad = env.get("LOCALAPPDATA")
    return "windowsapps" in exe.lower() and bool(lad) and is_inside(path, lad or "")


def default_out(run_id: str) -> tuple[Path, str]:
    """<cache_root>/bundles/_gpu_validation/<run_id> (W24 resolver; '_' keeps it out of the run listing), else
    <workspace>/artifacts/validation/<run_id> when the cache root is refused."""
    sys.path.insert(0, str(WS / "backend"))
    try:
        from gtdebug_backend.resources.config import load_config  # pyrefly: ignore[missing-import]

        cfg = load_config()
        root = Path(cfg["cache"]["root"])
        if cfg["cache"]["problems"]:
            why = "; ".join(cfg["cache"]["problems"])
        elif store_python_virtualises(root):
            why = ("Microsoft Store Python redirects writes below %LOCALAPPDATA% into its package folder; use the "
                   ".venv python or --out to get the report at the cache root")
        else:
            return root / "bundles" / "_gpu_validation" / run_id, "W24 cache resolver (bundles)"
    except Exception as e:
        why = f"{type(e).__name__}: {e}"
    return WS / "artifacts" / "validation" / run_id, f"workspace fallback ({why})"


def list_stages(stages: list[Stage]) -> str:
    lines = [f"{'id':<4} {'title':<52} {'est min':>7} {'quick':>5} {'box':>5}  needs"]
    for s in stages:
        lines.append(f"{s.id:<4} {s.title[:52]:<52} {s.estimate_min:>7.0f} {s.quick_estimate_min or 0:>5.0f} "
                     f"{s.budget_min:>5.0f}  {','.join(s.needs) or '-'}{' (dry-run ok)' if s.dry_ok else ''}")
        lines.append(f"     {s.describe}")
    lines.append(f"total estimate on the A6000: {estimate(stages, False):.0f} min (full), "
                 f"{estimate(stages, True):.0f} min (--quick)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    stages = build()
    if a.list:
        print(list_stages(stages))
        return 0
    if a.bundle_report_from:
        info = REP.bundle_report(a.bundle_report_from, images=not a.no_images)
        print(f"report zip: {info['zip']} ({info['files']} files, {info['bytes'] / 1024:.0f} KB)")
        return 0
    stamp = time.strftime("%Y%m%dT%H%M%S")
    run_id = f"gpuval_{stamp}{'_dry' if a.dry_run else ''}"
    out, out_why = (Path(a.out).resolve(), "--out") if a.out else default_out(run_id)
    work = Path(a.work_dir).resolve() if a.work_dir else WS / "artifacts" / "runs" / run_id
    ref = reference_config(WS)
    if ref["exists"] and (is_inside(out, ref["path"]) or is_inside(work, ref["path"])):
        raise SystemExit(f"refusing: --out / --work-dir inside the read-only reference {ref['path']}")
    if not is_inside(work, WS):
        raise SystemExit(f"--work-dir {work} must be inside the workspace {WS} (capture / live safety layer)")
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    selected = norm_ids(a.stages, [s.id for s in stages])
    skipped = norm_ids(a.skip, [s.id for s in stages]) or set()
    if selected is None:
        selected = {s.id for s in stages}
    selected -= skipped
    selected |= {s.id for s in stages if s.final}
    if "S0" not in selected and any(s in selected for s in ("S1", "S2", "S3", "S4", "S5", "S6", "S7")):
        selected.add("S0")       # capabilities and the integrity snapshot come from S0

    holder: dict[str, Any] = {}

    def env_fn() -> dict[str, str]:
        r = holder["runner"]
        return child_env(r.shared.get("reference") or (ref["path"] if ref["exists"] else None))

    meta: dict[str, Any] = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "out_dir": str(out),
                            "command": " ".join(shlex.quote(x) for x in [sys.executable, *sys.argv]),
                            "args": {k: v for k, v in vars(a).items()}}

    def on_progress(r: Runner) -> None:
        meta["environment"] = _environment(r)
        meta["writes"] = _writes(r, out, out_why, work)
        REP.write(r, meta)

    runner = Runner(a, out_dir=str(out), child_env=env_fn, on_progress=on_progress)
    holder["runner"] = runner
    runner.shared["work_dir"] = str(work)
    runner.log(f"report folder: {out} ({out_why})")
    runner.log(f"work folder:   {work}")
    est = estimate([s for s in stages if s.id in selected], a.quick)
    runner.log(f"stages: {', '.join(s.id for s in stages if s.id in selected)}; A6000 estimate {est:.0f} min"
               f"{' (dry-run: S0, S8, S9 only)' if a.dry_run else ''}")
    runner.log(f"data: config {a.config_name}, split {a.split}"
               f"{f', split SHA(s) {a.split_sha}' if a.split_sha else ''}; per data capture {a.sequences} "
               f"sequence(s) x up to "
               f"{a.frames} frames{' (--quick caps the frames per stage)' if a.quick else ''}")
    runner.log("note: every step (▶) runs in its own process and reads its frames from the data source again: the "
               "same frames appear several times (data check, equivalence, captures). There is no shared cache "
               "between steps yet (BACKLOG W33 step 4)")
    with contextlib.suppress(ValueError, AttributeError):   # SIGTERM behaves like Ctrl-C (partial report)
        signal.signal(signal.SIGTERM, _sigterm)
    try:
        runner.run_all(stages, selected)
    except KeyboardInterrupt:
        runner.interrupted.set()
        runner.registry.kill_all()
    on_progress(runner)
    doc = REP.write(runner, meta)
    print(_console_summary(doc, a.dry_run))
    print(f"\nreport: {out / 'report.md'}\n        {out / 'report.json'}")
    with contextlib.suppress(OSError):      # nothing model-side ran (dry-run, S0/S8 only): no empty folder left
        if work.is_dir() and not any(work.iterdir()):
            work.rmdir()
    if a.bundle_report:
        info = REP.bundle_report(out, images=not a.no_images)
        print(f"zip:    {info['zip']} ({info['files']} files, {info['bytes'] / 1024:.0f} KB) <- send this back")
    if runner.interrupted.is_set():
        return 130
    if a.dry_run:
        return 0
    return 1 if doc.get("blocking") or any(st["status"] == FAIL for st in doc["stages"]) else 0


def _sigterm(_signum: int, _frame: Any) -> None:
    raise KeyboardInterrupt


def _environment(r: Runner) -> dict:
    me = r.shared.get("model_env") or {}
    hw = r.shared.get("hardware") or {}
    gpus = hw.get("gpus") or []
    return {"platform": platform.platform(), "python": platform.python_version(),
            "gpu": ", ".join(str(g.get("name")) for g in gpus) or None, "tier": hw.get("tier"),
            "torch": (me.get("torch") or {}).get("version"), "cuda": (me.get("cuda") or {}).get("version"),
            "cudnn": (me.get("cuda") or {}).get("cudnn"), "reference": r.shared.get("reference"),
            "git": r.shared.get("git") or {}}


def _writes(r: Runner, out: Path, out_why: str, work: Path) -> dict:
    w = {"report (this folder)": f"{out} ({out_why})",
         "captures, live server, probe run dirs": str(work) if work.exists() and any(work.iterdir()) else
         f"{work} (nothing written)",
         "integrity snapshot + verify reports": str(out / "integrity")}
    for x in r.shared.get("extra_writes") or []:
        w["measured values (hardware policy)"] = x
    return w


def _console_summary(doc: dict, dry: bool) -> str:
    lines = ["", f"== {doc['verdict']} ==", f"{'stage':<5} {'status':<12} {'min':>5}  key numbers / reason"]
    for st in doc["stages"]:
        r = REP.StageResult(**{k: v for k, v in st.items() if k != "checks"})
        info = REP.key_numbers(r) or st.get("reason") or ""
        lines.append(f"{st['id']:<5} {st['status']:<12} {st['duration_s'] / 60:>5.1f}  {info[:110]}")
        if dry and st["status"] == "SKIP" and st.get("plan"):
            for pl in st["plan"]:
                lines.append(f"{'':<25}would run: {pl[:120]}")
    for b in doc.get("blocking") or []:
        lines.append(f"BLOCKER {b['stage']} {b['check']}: {b['title']}")
    for m in doc.get("manual") or []:
        lines.append(f"MANUAL  {m['stage']} {m['check']}: {str(m.get('value') or '')[:100]}")
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
