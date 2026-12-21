"""Extension 'insights': studies engine (no AI) + local AI assistant proxy + prompt library.

Routes (/api/x/insights/...):
  GET  studies                         catalogue {count, categories, studies[]}
  GET  studies/{id}                    one study definition
  GET  applicable/{run}[?run_b=]       per study: applicable / skip reason (no computation)
  POST run                             {run, run_b?, ids?, categories?, query?, params?, study_params?, force?,
                                       wait?} -> result document (results, ranked_findings, summary, content_key);
                                       W32: a background job, 202 + job status while computing (jobs/http.py)
  GET  results/{run}[?run_b=&dist_thr=&score_thr=]   cached result document (404 if nothing ran yet)
  GET  export/{run}[?run_b=...]        the same document as a JSON download (all cached results)
  GET  labels/{run}[?limit=500&min_score=1&format=csv]
                                       label review: the suspicious GT boxes of the run (studies/labels.py), computed
                                       on demand and cached per run content (no matching threshold is involved). JSON {run, n_gt, n_flagged, share,
                                       frames_affected, by_reason, unavailable, min_score, limit, n_rows, truncated,
                                       rows[{seq, index, gt_id, track_id, cls, cls_name, range_m, score,
                                       reasons[{code, detail, weight}], link}]}; rows with score >= min_score,
                                       best first, at most limit (0 = all; CSV default: all). format=csv: a
                                       text/csv download (score, seq, index, gt_id, track_id, cls, range_m, reasons =
                                       reason codes joined by ';')
  GET  prompts                         prompt library {categories[], placeholders, count}
  POST prompts/render                  {prompt_id, values} -> {text, missing}
  GET  docs/search?q=&k=               keyword retrieval over workspace docs (debug)
  GET  config                          AI config (sanitised) and its validation state
  GET  health                          AI endpoint status (never raises; {ok: false, error} when down)
  POST context                         {run?, question?, prompt_id?, values?, selection?, study_ids?,
                                        include?: [run, summary, findings, selection, docs, compare], run_b?}
                                       -> {context, parts[], chars, max_context_chars}
  POST chat                            {question | messages, context? (string, used verbatim), ...same as context}
                                       -> {answer, context_used, messages_sent, model, base_url, usage, ms}

Configuration: settings ai.* of the W25 registry (``SETTINGS``): defaults < config/ai.toml < user settings file < env
GTWB_AI_<KEY>; edited in the Settings tab.
Privacy: the AI base_url must be a loopback host unless config/ai.toml sets allow_remote = true; requests go
through a proxy-less opener that refuses redirects, so nothing is sent to another host.
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import threading
import time
import tomllib
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from .. import workspace
from ..analysis import analyze_frame, params_from_query
from ..hypotheses import Params
from ..store import BadRequest, NotFound, StoreError
from . import ExtResponse

NAME = "insights"
DESCRIPTION = "Automated studies with ranked findings; local AI assistant (OpenAI-compatible, localhost only) " \
              "with a prompt library"

LOOPBACK = {"localhost", "127.0.0.1", "::1", "[::1]"}
DEFAULT_AI = {"base_url": "http://127.0.0.1:8081/v1", "model": "local-model", "timeout_s": 120,
              "health_timeout_s": 3, "max_context_chars": 24000, "temperature": 0.2, "max_tokens": 1500,
              "allow_remote": False}
DEFAULT_RETRIEVAL = {"roots": ["docs", "features", "scenario_study", "AGENTS.md"], "max_excerpts": 6,
                     "excerpt_chars": 1400}


def _check_base_url(value, get) -> str | None:
    ok, why = validate_base_url(value, bool(get("ai.allow_remote")))
    return None if ok else why


# Settings registry (W25): config/ai.toml is the repo layer; the user file and env GTWB_AI_* override it.
_AI_DOC = {
    "base_url": ("str", "Base URL", "", "OpenAI-compatible endpoint (/chat/completions, /models). Loopback only "
                 "unless allow_remote.", None, None),
    "model": ("str", "Model", "", "Sent as \"model\"; many local servers ignore it.", None, None),
    "timeout_s": ("float", "Chat timeout", "s", "Timeout of one chat request.", 1.0, 3600.0),
    "health_timeout_s": ("float", "Health timeout", "s", "GET <base_url>/models timeout (status badge, diagnostics).",
                         0.2, 60.0),
    "max_context_chars": ("int", "Context budget", "chars", "Budget for the assembled context (run, findings, "
                          "selection, docs).", 1000, 1_000_000),
    "temperature": ("float", "Temperature", "", "Sampling temperature.", 0.0, 2.0),
    "max_tokens": ("int", "Max tokens", "tokens", "Answer length limit.", 16, 32768),
    "allow_remote": ("bool", "Allow a remote endpoint", "", "Permit a non-loopback base_url (data leaves the "
                     "machine). Keep off.", None, None),
}
SETTINGS: list[dict] = [
    {"key": f"ai.{k}", "type": t, "default": DEFAULT_AI[k], "label": lab, "unit": unit, "description": desc,
     "min": lo, "max": hi, "repo": ("ai.toml", f"ai.{k}"), "owner": "backend/gtdebug_backend/ext/insights.py",
     **({"validate": _check_base_url, "depends": ("ai.allow_remote",)} if k == "base_url" else {})}
    for k, (t, lab, unit, desc, lo, hi) in _AI_DOC.items()
] + [
    {"key": "ai.retrieval.max_excerpts", "type": "int", "default": DEFAULT_RETRIEVAL["max_excerpts"], "min": 0,
     "max": 50, "label": "Doc excerpts", "description": "Doc excerpts retrieved into the context.",
     "repo": ("ai.toml", "retrieval.max_excerpts"), "owner": "backend/gtdebug_backend/ext/insights.py"},
    {"key": "ai.retrieval.excerpt_chars", "type": "int", "default": DEFAULT_RETRIEVAL["excerpt_chars"], "min": 100,
     "max": 20000, "unit": "chars", "label": "Excerpt length", "description": "Characters per doc excerpt.",
     "repo": ("ai.toml", "retrieval.excerpt_chars"), "owner": "backend/gtdebug_backend/ext/insights.py"},
]


def _settings_overlay() -> tuple[dict, dict]:
    """(ai, retrieval) values set in the W25 user file or env (layers above config/ai.toml)."""
    try:
        from ..settings import registry as R
        res = R.registry().resolve()
    except Exception:  # the assistant keeps working from ai.toml alone
        return {}, {}
    ai, ret = {}, {}
    for key, row in res.items():
        if not key.startswith("ai.") or row["source"] not in ("user", "env"):
            continue
        name = key[3:]
        if name.startswith("retrieval."):
            ret[name[len("retrieval."):]] = row["value"]
        else:
            ai[name] = row["value"]
    return ai, ret
SYSTEM_PROMPT = """You are the analysis assistant of the GT Observability Workbench for a multimodal sparse 3D \
detection and tracking model (offline DYO ground-truth model "GT" and the online 1 camera + 5 radar model "1v5r").
Rules:
- Ground every claim in the provided context: run data, study findings, selection evidence and doc excerpts. \
Cite doc paths and code locations (path:line) as given in the excerpts; never invent line numbers.
- If you infer, write "(inference)". If the context does not contain the answer, say so and name the doc or \
capture that would answer it.
- Label claims as observation, correlation or hypothesis. Study findings are deterministic rules, not causes.
- Reuse the ids F-xx (findings), DC-xx (design records), OPP-xx (opportunities), FM-xx (failure modes).
- For an improvement give: the change, the expected effect (hypothesis), cost, risk, an experiment and how to \
observe it in the workbench, and its effect on GT and on 1v5r (static shapes, QNN-friendly ops).
- Be concise. Use short sections and bullet lists."""

_lock = threading.Lock()


class AIUnavailable(StoreError):
    status = 503
    code = "ai_unavailable"


class AIRefused(StoreError):
    status = 403
    code = "ai_refused"


# ----------------------------------------------------------------------------- state / config

def _state(app) -> dict:
    st = app.ext_state.setdefault(NAME, {})
    if "cache" not in st:
        from ..resources.registry import MappingCache, ValueCache
        from ..studies import ResultCache
        st["cache"] = ResultCache()
        st["last"] = {}
        # registered with the RAM ResourceRegistry (W24): last study documents, the doc index, the prompt library
        st["labels"] = {}
        st["_reg"] = [MappingCache("insights.last_documents", st["last"], max_items=16, lock=_lock),
                      ValueCache("insights.doc_index", lambda: st.get("_docs"), lambda: st.pop("_docs", None)),
                      ValueCache("insights.prompts", lambda: st.get("_prompts"), lambda: st.pop("_prompts", None)),
                      MappingCache("insights.labels", st["labels"], max_items=4, lock=_lock)]
    return st


def config_path(app) -> str:
    st = app.ext_state.setdefault(NAME, {})
    return st.get("config_path") or str(workspace.data_path("config", "ai.toml", root=app.workspace_root))


def load_config(app) -> dict:
    """Merged config {ai, retrieval, valid, error, path}. A dict in ext_state['insights']['ai_config'] overrides
    the file (tests)."""
    st = app.ext_state.setdefault(NAME, {})
    ai = dict(DEFAULT_AI)
    ret = dict(DEFAULT_RETRIEVAL)
    path = config_path(app)
    err = None
    raw = None
    if os.path.isfile(path):
        mt = os.path.getmtime(path)
        cached = st.get("_cfg_file")
        if cached and cached[0] == (path, mt):
            raw = cached[1]
        else:
            try:
                with open(path, "rb") as f:
                    raw = tomllib.load(f)
                st["_cfg_file"] = ((path, mt), raw)
            except (OSError, tomllib.TOMLDecodeError) as e:
                err = f"cannot read {path}: {e}"
    if raw:
        ai.update(raw.get("ai") or {})
        ret.update(raw.get("retrieval") or {})
    if "config_path" not in st:   # an injected file (tests) is used alone; otherwise the W25 user file / env win
        sai, sret = _settings_overlay()
        ai.update(sai)
        ret.update(sret)
    if isinstance(st.get("ai_config"), dict):
        ai.update(st["ai_config"])
    ok, why = validate_base_url(ai.get("base_url"), bool(ai.get("allow_remote") is True))
    if not ok:
        err = err or why
    return {"ai": ai, "retrieval": ret, "valid": err is None, "error": err, "path": path}


def validate_base_url(url, allow_remote: bool = False) -> tuple[bool, str]:
    if not isinstance(url, str) or not url:
        return False, "base_url missing"
    try:
        u = urlsplit(url)
    except ValueError:
        return False, f"base_url {url!r} is not a URL"
    if u.scheme not in ("http", "https"):
        return False, f"base_url scheme must be http or https, got {u.scheme!r}"
    host = (u.hostname or "").lower()
    if not host:
        return False, "base_url has no host"
    if u.username or u.password:
        return False, "base_url must not contain credentials"
    loop = host in LOOPBACK or re.fullmatch(r"127(\.\d{1,3}){3}", host) is not None
    if not loop and not allow_remote:
        return False, (f"refusing non-localhost AI endpoint host {host!r}: set allow_remote = true in "
                       f"config/ai.toml to allow it deliberately")
    return True, ""


def public_config(cfg: dict) -> dict:
    ai = cfg["ai"]
    return {"base_url": ai.get("base_url"), "model": ai.get("model"), "timeout_s": ai.get("timeout_s"),
            "max_context_chars": ai.get("max_context_chars"), "allow_remote": bool(ai.get("allow_remote") is True),
            "temperature": ai.get("temperature"), "max_tokens": ai.get("max_tokens"),
            "valid": cfg["valid"], "error": cfg["error"], "path": cfg["path"], "retrieval": cfg["retrieval"]}


# ----------------------------------------------------------------------------- HTTP to the local model

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401
        raise urllib.error.HTTPError(req.full_url, code, f"redirect to {newurl!r} refused", headers, fp)


def _opener():
    # No proxies (environment proxies could forward loopback traffic elsewhere) and no redirects.
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


def _ai_request(cfg: dict, method: str, path: str, payload: dict | None, timeout: float):
    ai = cfg["ai"]
    ok, why = validate_base_url(ai.get("base_url"), bool(ai.get("allow_remote") is True))
    if not ok:
        raise AIRefused(why)
    url = ai["base_url"].rstrip("/") + path
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json", "Accept": "application/json",
                                          "User-Agent": "gtdebug-workbench"})
    if ai.get("api_key"):
        req.add_header("Authorization", f"Bearer {ai['api_key']}")
    try:
        with _opener().open(req, timeout=timeout) as r:
            body = r.read()
            status = r.status
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = e.read().decode("utf-8", "replace")[:500]
        except Exception:  # noqa: BLE001
            pass
        raise AIUnavailable(f"AI endpoint {url} returned HTTP {e.code}: {e.reason}", {"body": detail})
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
        reason = getattr(e, "reason", e)
        raise AIUnavailable(f"AI endpoint {url} is not reachable: {reason}. Start the local server or fix "
                            f"base_url in config/ai.toml.")
    try:
        return status, json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise AIUnavailable(f"AI endpoint {url} returned non-JSON content", {"body": body[:300].decode("utf-8", "replace")})


def ai_health(app) -> dict:
    cfg = load_config(app)
    ai = cfg["ai"]
    out = {"base_url": ai.get("base_url"), "model": ai.get("model"), "config_valid": cfg["valid"],
           "config_error": cfg["error"]}
    if not cfg["valid"]:
        return dict(out, ok=False, error=cfg["error"], kind="refused")
    t0 = time.perf_counter()
    try:
        _st, body = _ai_request(cfg, "GET", "/models", None, float(ai.get("health_timeout_s") or 3))
        models = [m.get("id") for m in (body.get("data") or []) if isinstance(m, dict)] if isinstance(body, dict) else []
        return dict(out, ok=True, models=models, ms=round((time.perf_counter() - t0) * 1000, 1))
    except StoreError as e:
        return dict(out, ok=False, error=e.message, kind=e.code, ms=round((time.perf_counter() - t0) * 1000, 1))


# ----------------------------------------------------------------------------- prompt library

def load_prompts(app) -> dict:
    st = _state(app)
    d = os.path.join(app.workspace_root, "knowledge", "prompts")
    files = sorted(f for f in os.listdir(d) if f.endswith(".json")) if os.path.isdir(d) else []
    sig = tuple((f, os.path.getmtime(os.path.join(d, f))) for f in files)
    if st.get("_prompts_sig") == sig and "_prompts" in st:
        return st["_prompts"]
    cats, placeholders, ctx_keys, problems = [], {}, {}, []
    for f in files:
        try:
            with open(os.path.join(d, f), encoding="utf-8") as fh:
                doc = json.load(fh)
        except (OSError, json.JSONDecodeError) as e:
            problems.append(f"{f}: {e}")
            continue
        if doc.get("schema") == "gtdebug.prompt_placeholders":
            placeholders = doc.get("placeholders") or {}
            ctx_keys = doc.get("context_keys") or {}
            continue
        cats.append({"category": doc.get("category"), "title": doc.get("title"), "description": doc.get("description"),
                     "file": f, "prompts": doc.get("prompts") or []})
    lib = {"categories": cats, "placeholders": placeholders, "context_keys": ctx_keys,
           "count": sum(len(c["prompts"]) for c in cats), "problems": problems}
    st["_prompts"], st["_prompts_sig"] = lib, sig
    return lib


def find_prompt(app, pid: str) -> dict:
    for c in load_prompts(app)["categories"]:
        for p in c["prompts"]:
            if p.get("id") == pid:
                return p
    raise NotFound(f"unknown prompt {pid!r}")


def render_template(template: str, values: dict) -> tuple[str, list]:
    missing = []

    def sub(m):
        k = m.group(1)
        v = values.get(k)
        if v is None or v == "":
            missing.append(k)
            return m.group(0)
        return str(v)
    return re.sub(r"\{([a-z_]+)\}", sub, template), sorted(set(missing))


# ----------------------------------------------------------------------------- doc retrieval (BM25 over sections)

_WORD = re.compile(r"[A-Za-z][A-Za-z0-9_]+|[A-Z]{1,3}-[A-Z]?-?\d+|\d+")
_ID = re.compile(r"\b(?:F|FM-[SQTLD]|OPP|SC|DC-[A-Z]|DD|P)-?\d+\b")
STOP = set("the a an and or of to in is are be for on with as by at it this that from not no but can its which "
           "what why how does do there their than then into per vs via all any each one two use used".split())


def _tokens(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text) if w.lower() not in STOP and len(w) > 1]


def _md_files(root: str, rels) -> list[str]:
    out = []
    for rel in rels:
        p = os.path.join(root, rel)
        if os.path.isfile(p) and p.endswith(".md"):
            out.append(p)
        elif os.path.isdir(p):
            for dp, _dn, fn in os.walk(p):
                for f in fn:
                    if f.endswith(".md"):
                        out.append(os.path.join(dp, f))
    return sorted(out)


def doc_index(app, cfg: dict) -> dict:
    st = _state(app)
    root = app.workspace_root
    files = _md_files(root, cfg["retrieval"].get("roots") or DEFAULT_RETRIEVAL["roots"])
    sig = (len(files), round(max((os.path.getmtime(f) for f in files), default=0), 3))
    if st.get("_docs_sig") == sig and "_docs" in st:
        return st["_docs"]
    chunks = []
    size = int(cfg["retrieval"].get("excerpt_chars") or 1400)
    for f in files:
        try:
            with open(f, encoding="utf-8") as fh:
                text = fh.read()
        except (OSError, UnicodeDecodeError):
            continue
        rel = os.path.relpath(f, root).replace(os.sep, "/")
        heading = ""
        buf: list[str] = []

        def flush():
            body = "\n".join(buf).strip()
            if not body:
                return
            for k in range(0, len(body), size):
                part = body[k:k + size]
                toks = _tokens(heading + " " + part)
                chunks.append({"path": rel, "heading": heading, "text": part, "tf": _counts(toks), "len": len(toks),
                               "ids": set(_ID.findall(heading + " " + part))})
        for line in text.splitlines():
            if line.startswith("#"):
                flush()
                buf = []
                heading = line.lstrip("#").strip()
            else:
                buf.append(line)
        flush()
    df: dict = {}
    for c in chunks:
        for t in c["tf"]:
            df[t] = df.get(t, 0) + 1
    avg = sum(c["len"] for c in chunks) / max(1, len(chunks))
    idx = {"chunks": chunks, "df": df, "avg": avg, "n": len(chunks), "files": len(files)}
    st["_docs"], st["_docs_sig"] = idx, sig
    return idx


def _counts(toks):
    d: dict = {}
    for t in toks:
        d[t] = d.get(t, 0) + 1
    return d


def search_docs(app, cfg: dict, query: str, k: int = 6, prefer_paths=()) -> list[dict]:
    idx = doc_index(app, cfg)
    q = _tokens(query)
    ids = set(_ID.findall(query))
    if not q and not ids:
        return []
    N, avg, df = idx["n"], idx["avg"] or 1, idx["df"]
    k1, b = 1.4, 0.75
    scored = []
    prefer = set(prefer_paths or ())
    for c in idx["chunks"]:
        s = 0.0
        for t in q:
            f = c["tf"].get(t)
            if not f:
                continue
            idf = math.log(1 + (N - df.get(t, 0) + 0.5) / (df.get(t, 0) + 0.5))
            s += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * c["len"] / avg))
        if ids:
            s += 6.0 * len(ids & c["ids"])
        if c["path"] in prefer:
            s *= 1.5
        if s > 0:
            scored.append((s, c))
    scored.sort(key=lambda x: -x[0])
    out, seen = [], set()
    for s, c in scored:
        key = (c["path"], c["heading"])
        if key in seen:
            continue
        seen.add(key)
        out.append({"path": c["path"], "heading": c["heading"], "score": round(s, 3), "text": c["text"]})
        if len(out) >= k:
            break
    return out


# ----------------------------------------------------------------------------- context assembly

def _params(body: dict) -> Params:
    q = {k: str(body[k]) for k in ("dist_thr", "score_thr", "dup_dist", "loc_max", "bg_dist", "fov_max_valid")
         if body.get(k) is not None}
    return params_from_query(q)


def run_context_text(app, run_key: str) -> dict:
    run = app.store.get(run_key)
    p = run.resolved_profile()
    m = run.manifest
    return {"run_id": run.key, "created": m.get("created"), "source": {k: (m.get("source") or {}).get(k) for k in
                                                                        ("kind", "capture_level", "checkpoint", "notes")},
            "config_name": p["config_name"], "task_id": p["task_id"], "head_type": p["head_type"],
            "slot_groups": p["slot_groups"], "capabilities": p["capabilities"], "unavailable": p["unavailable"],
            "num_layers": p["num_layers"], "classes": run.classes, "cameras": p["camera_ids"],
            "feature_maps": p["feature_map_ids"], "notes": p["notes"],
            "sequences": {s: len(v) for s, v in run.seq_frames.items()}}


def summary_text(app, run_key: str, params: Params) -> dict:
    from ..summary import run_summary
    s = run_summary(app.store.get(run_key), params)
    out = {k: s[k] for k in ("params", "per_class", "totals", "fp_hypotheses", "unavailable_hypotheses")} | \
        {"worst_frames": s["worst_frames"][:5]}
    # a run without ground truth (raw recording) has null TP/FP/FN: say so, so the reader does not guess
    for k in ("has_gt", "no_gt_label"):
        if k in s:
            out[k] = s[k]
    return out


def selection_evidence(app, run_key: str, sel: dict, params: Params) -> dict:
    """Evidence JSON for the current selection: frame counts, detection + analysis, query record (trimmed), GT,
    track summary."""
    from ..lineage import query_record
    from ..tracks import compute_tracks
    run = app.store.get(run_key)
    seq = sel.get("seq")
    if seq is None or sel.get("frame") is None:
        return {}
    index = int(sel["frame"])
    run.check_frame(seq, index)
    fr = run.frame(seq, index)
    a = analyze_frame(run, seq, index, params)
    out = {"seq": seq, "frame": index, "frame_counts": a["counts"], "params": a["params"]}
    det_id = sel.get("det")
    slot = sel.get("q")
    if det_id is not None:
        for d, ad in zip(fr["detections"], a["det"]):
            if d["id"] == int(det_id):
                out["detection"] = d
                out["detection_analysis"] = ad
                if slot is None:
                    slot = d["query"]
                break
    if slot is not None:
        try:
            qr = query_record(run, seq, index, int(slot))
            layers = qr["layers"]
            keep = {0, len(layers) - 1} if layers else set()
            qr["layers"] = [dict(l, layer=i) for i, l in enumerate(layers) if i in keep or sel.get("layer") == i]
            qr["layer_scores"] = [l.get("score") for l in layers]
            qr["lineage"] = {"back_len": len(qr["lineage"]["back"]), "forward_len": len(qr["lineage"]["forward"]),
                             "birth": qr["lineage"]["back"][-1] if qr["lineage"]["back"] else None}
            out["query"] = qr
        except StoreError as e:
            out["query_error"] = e.message
    gt_id = sel.get("gt")
    if gt_id is not None:
        for g, ag in zip(fr["gt"], a["gt"]):
            if g["id"] == int(gt_id):
                out["gt"] = g
                out["gt_analysis"] = ag
    tid = sel.get("trk")
    if tid is not None and run.temporal:
        for t in compute_tracks(run, seq, params):
            if t["track_id"] == int(tid):
                out["track"] = {k: t[k] for k in ("track_id", "birth", "end", "end_reason", "end_reason_source",
                                                  "last_num_misses", "birth_slot_type", "gt_track_id", "num_matched",
                                                  "id_switch_frames")} | {"length": len(t["frames"]),
                                                                          "scores": t["scores"][-12:]}
    return out


def findings_text(app, run_key: str, params: Params, study_ids, run_b=None, limit: int = 15) -> list:
    st = _state(app)
    doc = st["last"].get((run_key, run_b, params.key()))
    if doc is None:
        return []
    out = []
    ids = set(study_ids or [])
    for f in doc["ranked_findings"]:
        if ids and f["study_id"] not in ids:
            continue
        out.append({"study": f["study_id"], "severity": f["severity"], "level": f["level"], "title": f["title"],
                    "metrics": f["metrics"], "examples": [e["label"] for e in f["examples"][:3]]})
        if len(out) >= limit:
            break
    return out


def _clip(s: str, n: int) -> tuple[str, bool]:
    return (s, False) if len(s) <= n else (s[:max(0, n - 20)] + "\n…[truncated]", True)


def assemble_context(app, body: dict) -> dict:
    cfg = load_config(app)
    budget = int(cfg["ai"].get("max_context_chars") or 24000)
    include = set(body.get("include") or ["run", "summary", "findings", "selection", "docs", "compare"])
    params = _params(body)
    run_key = body.get("run")
    run_b = body.get("run_b")
    parts = []
    question = body.get("question") or ""
    prompt = None
    if body.get("prompt_id"):
        prompt = find_prompt(app, body["prompt_id"])
        filled, _missing = render_template(prompt["template"], dict(body.get("values") or {}))
        question = question or filled
    shares = {"run": 0.12, "summary": 0.12, "selection": 0.22, "findings": 0.22, "compare": 0.07, "docs": 0.25}

    def add(name, obj, share):
        txt = obj if isinstance(obj, str) else json.dumps(obj, indent=1, default=str)
        txt, cut = _clip(txt, int(budget * share))
        parts.append({"name": name, "text": txt, "chars": len(txt), "truncated": cut})
    if run_key and "run" in include:
        add("run", run_context_text(app, run_key), shares["run"])
    if run_key and "summary" in include:
        try:
            sm = summary_text(app, run_key, params)
            if sm["totals"]["gt"]:
                add("summary", sm, shares["summary"])
        except StoreError:
            pass
    if run_key and "selection" in include and body.get("selection"):
        ev = selection_evidence(app, run_key, body["selection"], params)
        if ev:
            add("selection", ev, shares["selection"])
    if run_key and "findings" in include:
        f = findings_text(app, run_key, params, body.get("study_ids"), run_b)
        if f:
            add("findings", f, shares["findings"])
    if run_b and "compare" in include:
        try:
            add("compare", {"run_b": run_context_text(app, run_b)["config_name"],
                            "totals_b": summary_text(app, run_b, params)["totals"]}, shares["compare"])
        except StoreError:
            pass
    if "docs" in include:
        q = question + " " + " ".join(prompt.get("refs") or []) if prompt else question
        exc = search_docs(app, cfg, q or "workbench", int(cfg["retrieval"].get("max_excerpts") or 6),
                          prefer_paths=(prompt or {}).get("docs") or ())
        used = sum(p["chars"] for p in parts)
        left = max(500, budget - used - len(question) - 200)
        txt = ""
        for e in exc:
            block = f"--- {e['path']} § {e['heading']}\n{e['text'].strip()}\n"
            if len(txt) + len(block) > left:
                break
            txt += block
        if txt:
            parts.append({"name": "docs", "text": txt, "chars": len(txt), "truncated": False,
                          "sources": [f"{e['path']} § {e['heading']}" for e in exc]})
    context = "\n\n".join(f"## {p['name']}\n{p['text']}" for p in parts)
    context, cut = _clip(context, budget)
    return {"context": context, "parts": [{k: v for k, v in p.items() if k != "text"} for p in parts],
            "chars": len(context), "truncated": cut, "max_context_chars": budget, "question": question,
            "system_prompt": SYSTEM_PROMPT}


def chat(app, body: dict) -> dict:
    cfg = load_config(app)
    if not cfg["valid"]:
        raise AIRefused(cfg["error"])
    ai = cfg["ai"]
    if isinstance(body.get("context"), str):
        context = body["context"][: int(ai.get("max_context_chars") or 24000) * 2]
        question = body.get("question") or ""
        if body.get("prompt_id") and not question:
            question, _ = render_template(find_prompt(app, body["prompt_id"])["template"], dict(body.get("values") or {}))
    else:
        asm = assemble_context(app, body)
        context, question = asm["context"], asm["question"]
    history = [m for m in (body.get("messages") or []) if isinstance(m, dict) and m.get("role") in ("user", "assistant")
               and isinstance(m.get("content"), str)][-12:]
    if not question and history and history[-1]["role"] == "user":
        question = history.pop()["content"]
    if not question:
        raise BadRequest("question (or a prompt_id, or messages ending with a user message) is required")
    system = SYSTEM_PROMPT + ("\n\nContext (workbench data and doc excerpts):\n" + context if context else "")
    messages = [{"role": "system", "content": system}] + history + [{"role": "user", "content": question}]
    payload = {"model": ai.get("model"), "messages": messages, "temperature": ai.get("temperature"),
               "max_tokens": ai.get("max_tokens"), "stream": False}
    t0 = time.perf_counter()
    try:
        _st, resp = _ai_request(cfg, "POST", "/chat/completions", payload, float(ai.get("timeout_s") or 120))
    except AIUnavailable as e:
        e.details = dict(e.details or {}, context_used=context, question=question)
        raise
    try:
        answer = resp["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise AIUnavailable("AI endpoint returned no choices[0].message.content", {"response": str(resp)[:500]})
    return {"answer": answer, "context_used": context, "question": question, "messages_sent": messages,
            "model": resp.get("model") or ai.get("model"), "base_url": ai.get("base_url"), "usage": resp.get("usage"),
            "ms": round((time.perf_counter() - t0) * 1000, 1)}


# ----------------------------------------------------------------------------- studies

def _q1(query: dict, k: str, default=None):
    """One query value; the server passes {k: str} (last value), the ext contract documents lists: accept both."""
    v = query.get(k)
    if isinstance(v, list):
        return v[-1] if v else default
    return default if v is None else v


def _body(body: bytes | None) -> dict:
    if not body:
        return {}
    try:
        d = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise BadRequest(f"body is not JSON: {e}")
    if not isinstance(d, dict):
        raise BadRequest("body must be a JSON object")
    return d


def _run_studies(app, body: dict, query: dict | None = None) -> dict:
    """W32: the selected studies as a background job (det3d_jobs.StudiesSpec; per-study results shared with
    studies.run_studies); raises jobs.http.Pending (-> 202 + job status) while it runs longer than ``wait``."""
    from ..det3d_jobs import StudiesSpec
    from ..jobs.http import run_job
    from ..studies.runner import select
    rk = body.get("run")
    if not rk:
        raise BadRequest("run is required")
    run = app.store.get(rk)
    rb = app.store.get(body["run_b"]) if body.get("run_b") else None
    params = _params(body.get("params") or body)
    ids = body.get("ids")
    if ids is not None and not isinstance(ids, list):
        raise BadRequest("ids must be a list")
    st = _state(app)
    spec = StudiesSpec(run, params, rb, select(ids, body.get("categories"), body.get("query")),
                       body.get("study_params"), st["cache"])
    doc, _info = run_job(spec, {k: _q1(query or {}, k) for k in ("wait", "force")}, body)
    key = (run.key, rb.key if rb else None, params.key())
    with _lock:
        prev = st["last"].get(key)
        if prev and prev["content_key"] == doc["content_key"]:
            merged = {r["study_id"]: r for r in prev["results"]}
            merged.update({r["study_id"]: r for r in doc["results"]})
            from ..studies.runner import export_document
            doc_all = export_document(run, rb, params, doc["content_key"], list(merged.values()))
        else:
            doc_all = doc
        st["last"][key] = doc_all
    st["_reg"][0].added(key)
    return doc


def _cached_doc(app, run_key, query) -> dict:
    st = _state(app)
    params = params_from_query({k: _q1(query, k) for k in query})
    app.store.get(run_key)
    doc = st["last"].get((run_key, _q1(query, "run_b"), params.key()))
    if doc is None:
        raise NotFound(f"no study results cached for run {run_key!r} (POST /api/x/insights/run first)")
    return doc


CSV_COLUMNS = ["score", "seq", "index", "gt_id", "track_id", "cls", "range_m", "reasons"]


def _csv_cell(v):
    """A CSV cell; text starting with = + - @ tab or CR gets a leading ' (spreadsheet formula injection). Numbers are
    written as they are (a negative track id stays -1)."""
    if isinstance(v, str) and v[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + v
    return v


def labels_csv(rows: list[dict]) -> bytes:
    """CSV of review rows (columns CSV_COLUMNS; reasons = codes joined by ';'; text cells guarded against formulas)."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\r\n")
    w.writerow(CSV_COLUMNS)
    for r in rows:
        w.writerow([_csv_cell(v) for v in (r["score"], r["seq"], r["index"], r["gt_id"], r["track_id"], r["cls_name"],
                                           r["range_m"], ";".join(x["code"] for x in r["reasons"]))])
    return buf.getvalue().encode("utf-8")


def _num(query: dict, key: str, default: float, kind=float):
    raw = _q1(query, key)
    if raw is None or raw == "":
        return default
    try:
        v = kind(raw)
    except (TypeError, ValueError):
        raise BadRequest(f"{key} must be a number, got {raw!r}") from None
    if not math.isfinite(v) or v < 0:
        raise BadRequest(f"{key} must be >= 0, got {raw!r}")
    return v


def labels_document(app, run_key: str) -> dict:
    """The label-review table of a run (all rows), cached per run content (the checks use labels, poses and sensor
    points only, so no matching threshold is part of the key)."""
    from ..studies import RunContext
    from ..studies.labels import suspicious_labels
    from ..studies.runner import content_key
    st = _state(app)
    run = app.store.get(run_key)
    key = content_key(run, Params())
    with _lock:
        doc = st["labels"].get(key)
    st["_reg"][3].touch(doc is not None)
    if doc is None:
        doc = dict(suspicious_labels(RunContext(run, Params())), run=run.key)
        with _lock:
            st["labels"][key] = doc
        st["_reg"][3].added(key)
    return doc


def labels_response(app, run_key: str, query: dict):
    fmt = str(_q1(query, "format", "json") or "json").lower()
    if fmt not in ("json", "csv"):
        raise BadRequest(f"format must be json or csv, got {fmt!r}")
    min_score = _num(query, "min_score", 1.0)
    limit = int(_num(query, "limit", 0 if fmt == "csv" else 500, int))
    doc = labels_document(app, run_key)
    rows = [r for r in doc["rows"] if r["score"] >= min_score]
    shown = rows[:limit] if limit else rows
    if fmt == "csv":
        return ExtResponse(200, labels_csv(shown), "text/csv; charset=utf-8")
    out = {k: v for k, v in doc.items() if k != "rows"}
    return dict(out, min_score=min_score, limit=limit, n_rows=len(rows), truncated=len(shown) < len(rows), rows=shown)


def handle(app, method: str, parts: list[str], query: dict, body: bytes | None):
    from ..studies import REGISTRY, RunContext, applicability, catalogue
    p0 = parts[0] if parts else ""
    if method in ("GET", "HEAD"):
        if not parts:
            return {"name": NAME, "description": DESCRIPTION,
                    "routes": ["studies", "studies/{id}", "applicable/{run}", "run (POST)", "results/{run}",
                               "export/{run}", "labels/{run}", "prompts", "prompts/render (POST)", "docs/search", "config", "health",
                               "context (POST)", "chat (POST)"]}
        if p0 == "studies" and len(parts) == 1:
            return catalogue()
        if p0 == "studies" and len(parts) == 2:
            s = REGISTRY.get(parts[1])
            if s is None:
                raise NotFound(f"unknown study {parts[1]!r}")
            return s.meta()
        if p0 == "applicable" and len(parts) == 2:
            run = app.store.get(parts[1])
            rb = _q1(query, "run_b")
            ctx = RunContext(run, Params(), app.store.get(rb) if rb else None)
            out = {}
            for s in REGISTRY.values():
                ok, why = applicability(ctx, s)
                out[s.id] = {"applicable": ok, "reason": why}
            return {"run": run.key, "run_b": rb, "studies": out,
                    "applicable": sum(1 for v in out.values() if v["applicable"]), "count": len(out)}
        if p0 == "results" and len(parts) == 2:
            return _cached_doc(app, parts[1], query)
        if p0 == "export" and len(parts) == 2:
            doc = _cached_doc(app, parts[1], query)
            return ExtResponse(200, json.dumps(doc, indent=1, default=str).encode("utf-8"),
                               "application/json; charset=utf-8")
        if p0 == "labels" and len(parts) == 2:
            return labels_response(app, parts[1], query)
        if p0 == "prompts" and len(parts) == 1:
            return load_prompts(app)
        if p0 == "docs" and parts[1:] == ["search"]:
            cfg = load_config(app)
            k = int(_q1(query, "k", "6") or 6)
            return {"query": _q1(query, "q", ""), "results": search_docs(app, cfg, _q1(query, "q", "") or "", min(k, 20)),
                    "indexed_chunks": doc_index(app, cfg)["n"]}
        if p0 == "config" and len(parts) == 1:
            return public_config(load_config(app))
        if p0 == "health" and len(parts) == 1:
            return ai_health(app)
        raise NotFound(f"no insights route GET /{'/'.join(parts)}")
    if method == "POST":
        b = _body(body)
        if parts == ["run"]:
            from ..jobs.http import Pending
            try:
                return _run_studies(app, b, query)
            except Pending as pending:   # W32: still computed by a background job
                return ExtResponse(pending.status, pending.body(), "application/json; charset=utf-8")
        if parts == ["prompts", "render"]:
            pr = find_prompt(app, str(b.get("prompt_id")))
            text, missing = render_template(pr["template"], dict(b.get("values") or {}))
            return {"prompt_id": pr["id"], "text": text, "missing": missing, "context": pr.get("context"),
                    "docs": pr.get("docs")}
        if parts == ["context"]:
            return assemble_context(app, b)
        if parts == ["chat"]:
            return chat(app, b)
        raise NotFound(f"no insights route POST /{'/'.join(parts)}")
    raise BadRequest(f"{method} not allowed on /api/x/insights/{'/'.join(parts)}")
