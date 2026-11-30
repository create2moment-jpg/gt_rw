"""Training & Loss extension: training-log folders under ``artifacts/training/`` -> series and loss-balancing analyses.

Routes (all GET, JSON):
    /api/x/training/logs                              list log folders with a summary each
    /api/x/training/logs/<name>                       summary + column classification
    /api/x/training/logs/<name>/series?cols=a,b&max_points=800
                                                      raw per-step columns (downsampled)
    /api/x/training/logs/<name>/analysis?profile=auto|gt|1v5r&max_points=600&smooth=5
                                                      full analysis (analysis.analyze)
    /api/x/training/doc[?section=<slug or alert id>]  study document sections (markdown text)

Log folders: every sub-folder of ``<workspace>/artifacts/training`` containing ``metrics.csv`` (Lightning),
other ``*.csv`` or ``*.jsonl``; optional ``training_meta.json`` sidecar. Parsed logs are cached by file mtimes.
"""
from __future__ import annotations

import os
import re

from ..store import BadRequest, NotFound, safe_join
from ..training_logs import analysis as A
from ..training_logs import parser as P

NAME = "training"
DESCRIPTION = "Loss balancing study: sub-losses, uncertainty weights, effective weights, schedule"
DOC_REL = os.path.join("docs", "research", "loss_balancing_study.md")
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def _root(app) -> str:
    return os.path.join(app.workspace_root, "artifacts", "training")


def _state(app) -> dict:
    st = app.ext_state.setdefault(NAME, {"logs": {}, "analyses": {}})
    if "_reg" not in st:
        from ..resources.registry import MappingCache
        st["_reg"] = {"logs": MappingCache("training.logs", st["logs"], max_items=32),
                      "analyses": MappingCache("training.analyses", st["analyses"], max_items=33)}
    return st


def _sig(path: str) -> tuple:
    files = P.find_files(path)
    sig = []
    for k in ("metrics", "csv", "jsonl", "text"):
        for f in files[k]:
            try:
                st = os.stat(f)
                sig.append((f, st.st_mtime_ns, st.st_size))
            except OSError:
                pass
    meta = os.path.join(path, "training_meta.json")
    if os.path.isfile(meta):
        sig.append((meta, os.stat(meta).st_mtime_ns, 0))
    return tuple(sig)


def _get_log(app, name: str) -> P.TrainingLog:
    if not _NAME_RE.match(name or ""):
        raise BadRequest(f"invalid log name {name!r}")
    root = _root(app)
    path = safe_join(root, name)
    if not os.path.isdir(path) or not P.is_log_dir(path):
        raise NotFound(f"no training log {name!r} under artifacts/training")
    st = _state(app)
    sig = _sig(path)
    hit = st["logs"].get(name)
    if hit and hit[0] == sig:
        return hit[1]
    log = P.load_log(path, name)
    st["logs"][name] = (sig, log)
    for k in [k for k in st["analyses"] if k[0] == name]:
        del st["analyses"][k]
    st["_reg"]["logs"].added(name)
    return log


def _q(query: dict, key: str, default=None):
    """Query value; the server passes the last value as a string (lists are accepted too)."""
    v = (query or {}).get(key)
    if isinstance(v, (list, tuple)):
        v = v[-1] if v else None
    return default if v in (None, "") else v


def _int(query, key, default, lo, hi):
    v = _q(query, key)
    if v is None:
        return default
    try:
        x = int(v)
    except ValueError:
        raise BadRequest(f"{key} must be an integer") from None
    return max(lo, min(hi, x))


def list_logs(app) -> list[dict]:
    out = []
    for n in P.discover_logs(_root(app)):
        try:
            out.append(_get_log(app, n).summary())
        except Exception as e:  # one broken folder must not hide the others
            out.append({"name": n, "error": f"{type(e).__name__}: {e}"})
    return out


def series(app, name: str, query: dict) -> dict:
    log = _get_log(app, name)
    cols_q = _q(query, "cols")
    cols = [c for c in (cols_q.split(",") if cols_q else []) if c]
    unknown = [c for c in cols if c not in log.cols]
    if not cols:
        cl = log.classification
        cols = list(cl.get("totals", {}).values()) + cl.get("lr", []) + cl.get("grad_norm", [])
    max_points = _int(query, "max_points", 800, 10, 20000)
    idx = A.downsample_idx(len(log.steps), max_points)
    return {"log": name, "steps": [log.steps[i] for i in idx],
            "series": {c: [A._r(log.cols[c][i]) if log.cols[c][i] is not None else None for i in idx]
                       for c in cols if c in log.cols},
            "unknown": unknown, "rows": len(log.steps)}


def analysis(app, name: str, query: dict) -> dict:
    log = _get_log(app, name)
    profile = _q(query, "profile", "auto")
    if profile not in ("auto", "gt", "1v5r"):
        raise BadRequest("profile must be auto, gt or 1v5r")
    mp = _int(query, "max_points", 600, 20, 5000)
    sm = _int(query, "smooth", 5, 1, 51)
    key = (name, profile, mp, sm)
    st = _state(app)
    if key not in st["analyses"]:
        if len(st["analyses"]) > 32:
            st["analyses"].clear()
        st["analyses"][key] = A.analyze(log, profile=profile, max_points=mp, smooth_k=sm)
        st["_reg"]["analyses"].added(key)
    return st["analyses"][key]


# ---------------------------------------------------------------------------------------------- study doc
def slugify(text: str) -> str:
    s = re.sub(r"[^\w\- ]", "", text.strip().lower())
    return re.sub(r"\s+", "-", s)


def doc_sections(text: str) -> list[dict]:
    """Split markdown into heading sections: [{level, title, slug, start, end}] (fenced code aware)."""
    lines = text.splitlines()
    heads = []
    fence = False
    for i, line in enumerate(lines):
        if line.lstrip().startswith("```"):
            fence = not fence
            continue
        if fence:
            continue
        m = re.match(r"^(#{1,6})\s+(.*?)\s*#*\s*$", line)
        if m:
            heads.append((i, len(m.group(1)), m.group(2)))
    out = []
    for k, (i, lvl, title) in enumerate(heads):
        end = len(lines)
        for j, lvl2, _ in heads[k + 1:]:
            if lvl2 <= lvl:
                end = j
                break
        out.append({"level": lvl, "title": title, "slug": slugify(title), "start": i, "end": end})
    return out


def doc(app, query: dict) -> dict:
    path = os.path.join(app.workspace_root, DOC_REL)
    if not os.path.isfile(path):
        raise NotFound("study document not found")
    with open(path, encoding="utf-8") as f:
        text = f.read()
    secs = doc_sections(text)
    want = _q(query, "section")
    if not want:
        return {"path": DOC_REL.replace(os.sep, "/"),
                "sections": [{"level": s["level"], "title": s["title"], "slug": s["slug"]} for s in secs]}
    w = want.strip().lower()
    hit = next((s for s in secs if s["slug"] == w), None) or next(
        (s for s in secs if s["title"].lower().startswith(w) or s["slug"].startswith(slugify(w))), None)
    if not hit:
        raise NotFound(f"no section {want!r} in {DOC_REL}")
    lines = text.splitlines()
    return {"path": DOC_REL.replace(os.sep, "/"), "slug": hit["slug"], "title": hit["title"],
            "markdown": "\n".join(lines[hit["start"]:hit["end"]]).strip()}


# ---------------------------------------------------------------------------------------------- dispatch
def handle(app, method: str, parts: list[str], query: dict, body: bytes | None):
    if method not in ("GET", "HEAD"):
        raise BadRequest(f"{method} not allowed on /api/x/training")
    if not parts or parts == [""]:
        return {"name": NAME, "description": DESCRIPTION,
                "routes": ["logs", "logs/<name>", "logs/<name>/series", "logs/<name>/analysis", "doc"],
                "root": os.path.relpath(_root(app), app.workspace_root).replace(os.sep, "/")}
    if parts[0] == "doc" and len(parts) == 1:
        return doc(app, query)
    if parts[0] != "logs":
        raise NotFound(f"no route /api/x/training/{'/'.join(parts)}")
    if len(parts) == 1:
        return {"root": "artifacts/training", "logs": list_logs(app)}
    name = parts[1]
    if len(parts) == 2:
        log = _get_log(app, name)
        cl = log.classification
        return {"summary": log.summary(), "meta": log.meta,
                "classification": {**{k: v for k, v in cl.items() if k != "sublosses"},
                                   "sublosses": {sid: d["cols"] for sid, d in cl.get("sublosses", {}).items()}},
                "epoch_columns": sorted(log.epoch_cols)}
    if len(parts) == 3 and parts[2] == "series":
        return series(app, name, query)
    if len(parts) == 3 and parts[2] == "analysis":
        return analysis(app, name, query)
    raise NotFound(f"no route /api/x/training/{'/'.join(parts)}")
