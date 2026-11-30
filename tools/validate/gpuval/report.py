"""report.json (machine-readable) + report.md (summary table first, then details) + the --bundle-report zip."""
from __future__ import annotations

import json
import os
import time
import zipfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from . import SCHEMA, VERSION
from .core import FAIL, INTERRUPTED, MANUAL, NOT_RUN, PASS, SKIP, WARN, Runner, StageResult

ICON = {PASS: "PASS", FAIL: "**FAIL**", WARN: "WARN", SKIP: "SKIP", MANUAL: "MANUAL", "INFO": "INFO",
        INTERRUPTED: "**INTERRUPTED**", NOT_RUN: "NOT RUN"}
LOG_CAP = 2 << 20        # bytes per log file in the zip (the tail is kept)
ZIP_EXT = (".json", ".md", ".log", ".txt")
IMG_EXT = (".png",)


def verdict(results: list[StageResult], dry_run: bool) -> dict:
    blocking = [(r.id, c) for r in results for c in r.checks if c.status == FAIL and c.blocks_pilot]
    failed = [r.id for r in results if r.status == FAIL]
    interrupted = any(r.status in (INTERRUPTED, NOT_RUN) and "interrupt" in (r.reason or "").lower()
                      for r in results)
    if dry_run:
        v = "DRY-RUN (nothing validated on the GPU)"
    elif interrupted:
        v = "INCOMPLETE (interrupted)"
    elif blocking:
        v = f"BLOCKED: {len(blocking)} pilot-blocking failure(s)"
    elif failed:
        v = "READY WITH ISSUES (failures that do not block the pilot)"
    else:
        skipped = [r.id for r in results if r.status == SKIP]
        v = "READY FOR PILOT" if not skipped else f"READY FOR PILOT (skipped: {', '.join(skipped)})"
    return {"verdict": v, "blocking": [{"stage": s, "check": c.id, "title": c.title, "value": c.value}
                                       for s, c in blocking], "failed_stages": failed}


def manual_items(results: list[StageResult]) -> list[dict]:
    return [{"stage": r.id, "check": c.id, "title": c.title, "detail": c.detail, "value": c.value}
            for r in results for c in r.checks if c.status == MANUAL]


def to_dict(runner: Runner, meta: dict) -> dict:
    res = runner.results
    return {"schema": SCHEMA, "validator_version": VERSION, **meta,
            "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "duration_s": round(time.time() - runner.started_wall, 1),
            "dry_run": runner.dry_run, "quick": runner.quick,
            **verdict(res, runner.dry_run), "manual": manual_items(res),
            "stages": [r.to_dict() for r in res]}


def _fmt(v: Any, n: int = 60) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        s = f"{v:.4g}"
    elif isinstance(v, (dict, list)):
        s = json.dumps(v, default=str)
    else:
        s = str(v)
    s = s.replace("|", "/").replace("\n", " ")
    return s if len(s) <= n else s[: n - 3] + "..."


def key_numbers(r: StageResult, limit: int = 4, width: int = 140) -> str:
    items = list(r.numbers.items())[:limit]
    return _fmt("; ".join(f"{k}={_fmt(v, 28)}" for k, v in items), width)


def to_markdown(doc: dict) -> str:
    L: list[str] = []
    L.append(f"# GPU validation report: {doc['verdict']}")
    L.append("")
    env = doc.get("environment") or {}
    L.append(f"- started {doc.get('started')}, finished {doc.get('finished')}, {doc.get('duration_s', 0) / 60:.1f} min"
             f"{' (dry-run)' if doc.get('dry_run') else ''}{' (quick)' if doc.get('quick') else ''}")
    L.append(f"- workspace commit `{(env.get('git') or {}).get('commit')}`"
             f"{' (dirty)' if (env.get('git') or {}).get('dirty') else ''}; host {env.get('platform')}; "
             f"GPU {env.get('gpu') or 'none'}; torch {env.get('torch') or 'n/a'}")
    L.append(f"- command: `{doc.get('command')}`")
    L.append("")
    L.append("| Stage | Status | Key numbers | Time |")
    L.append("|---|---|---|---|")
    for st in doc["stages"]:
        r = StageResult(**{k: v for k, v in st.items() if k != "checks"})
        nums = key_numbers(r) or _fmt(st.get("reason"), 70)
        L.append(f"| {st['id']} {st['title']} | {ICON.get(st['status'], st['status'])} | {nums} | "
                 f"{st['duration_s'] / 60:.1f} min |")
    L.append("")
    if doc.get("blocking"):
        L.append("## Pilot blockers")
        for b in doc["blocking"]:
            L.append(f"- {b['stage']} `{b['check']}`: {b['title']} ({_fmt(b['value'], 120)})")
        L.append("")
    if doc.get("manual"):
        L.append("## Manual checks (look at these files)")
        for m in doc["manual"]:
            L.append(f"- {m['stage']} `{m['check']}`: {m['title']}. {m['detail']}")
        L.append("")
    L.append("## Details")
    for st in doc["stages"]:
        L.append("")
        L.append(f"### {st['id']} {st['title']}: {ICON.get(st['status'], st['status'])}")
        if st.get("reason"):
            L.append(f"_{st['reason']}_")
        if st.get("checks"):
            L.append("")
            L.append("| Check | Status | Value | Criterion |")
            L.append("|---|---|---|---|")
            for c in st["checks"]:
                flag = " (blocks pilot)" if c.get("blocks_pilot") and c["status"] == FAIL else ""
                L.append(f"| `{c['id']}` {_fmt(c['title'], 70)} | {ICON.get(c['status'], c['status'])}{flag} | "
                         f"{_fmt(c.get('value'), 50)} | {_fmt(c.get('criterion'), 60)} |")
            notes = [c for c in st["checks"] if c.get("detail") and c["status"] in (FAIL, WARN, MANUAL)]
            for c in notes:
                L.append(f"- `{c['id']}`: {_fmt(c['detail'], 600)}")
        if st.get("numbers"):
            L.append("")
            L.append("Numbers: " + "; ".join(f"`{k}` = {_fmt(v, 80)}" for k, v in st["numbers"].items()))
        if st.get("plan") and st["status"] in (SKIP, NOT_RUN):
            L.append("")
            L.append("Would run:")
            L.extend(f"- `{p}`" for p in st["plan"][:20])
        if st.get("excerpt") and st["status"] in (FAIL, WARN, INTERRUPTED):
            L.append("")
            L.append("```")
            L.append(st["excerpt"][-3000:])
            L.append("```")
        if st.get("logs"):
            L.append("")
            L.append("Logs: " + ", ".join(f"`{os.path.relpath(p, doc.get('out_dir') or '.')}`" for p in st["logs"]))
    writes = doc.get("writes") or {}
    if writes:
        L.append("")
        L.append("## Where this run wrote")
        for k, v in writes.items():
            L.append(f"- {k}: `{v}`")
    L.append("")
    return "\n".join(L)


def write(runner: Runner, meta: dict) -> dict:
    doc = to_dict(runner, meta)
    out = Path(runner.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "report.json.tmp"
    tmp.write_text(json.dumps(doc, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, out / "report.json")
    (out / "report.md").write_text(to_markdown(doc), encoding="utf-8")
    (out / "validator.log").write_text("\n".join(runner.log_lines) + "\n", encoding="utf-8")
    return doc


def _members(root: Path, images: bool) -> Iterable[Path]:
    for dirpath, dirnames, files in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith((".", "_tmp"))]
        if Path(dirpath) == root:
            dirnames[:] = [d for d in dirnames if d != "backend"]      # the S8 backend's cache / sessions: data
        for f in sorted(files):
            p = Path(dirpath) / f
            low = f.lower()
            if low.endswith(".zip"):
                continue
            if low.endswith(ZIP_EXT) or (images and low.endswith(IMG_EXT)):
                yield p


def bundle_report(report_dir: str | os.PathLike, *, images: bool = True, zip_path: str | os.PathLike | None = None
                  ) -> dict:
    """Zip the report folder only: report.json/.md, logs (tail-capped), probe JSONs, contact sheets (unless
    ``images`` is False). No bundles, no data. -> {zip, files, bytes}."""
    root = Path(report_dir)
    if not (root / "report.json").is_file():
        raise FileNotFoundError(f"{root} has no report.json")
    zp = Path(zip_path) if zip_path else root / f"{root.name}_report.zip"
    n = 0
    with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in _members(root, images):
            arc = str(p.relative_to(root)).replace(os.sep, "/")
            if p.suffix.lower() == ".log" and p.stat().st_size > LOG_CAP:
                with open(p, "rb") as fh:
                    fh.seek(-LOG_CAP, os.SEEK_END)
                    z.writestr(arc, b"[... truncated to the last 2 MB ...]\n" + fh.read())
            else:
                z.write(p, arc)
            n += 1
    return {"zip": str(zp), "files": n, "bytes": zp.stat().st_size}
