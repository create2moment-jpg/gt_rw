"""Related findings (F-ids) for backtrace factors: curated map (knowledge/explain_factors.json) + title keyword search
over docs/ground_truth/11_findings.md. Linked as context, never as proof."""
from __future__ import annotations

import json
import os
import re
import threading

from ..resources.registry import MappingCache

FINDINGS_REL = "docs/ground_truth/11_findings.md"
KB_REL = "knowledge/explain_factors.json"
_ROW = re.compile(r"^\|\s*(F-\d+)\s*\|\s*([^|]*)\|\s*([^|]*)\|\s*([^|]*)\|")
_lock = threading.Lock()
_cache: dict = {}
_reg = MappingCache("explain.findings", _cache, max_items=2, lock=_lock)


def _mtime(p):
    try:
        return os.path.getmtime(p)
    except OSError:
        return None


def load(workspace_root: str) -> dict:
    """{findings: {F-xx: {id, category, title, status}}, kb: {...}, problems: [...]} (cached by mtime)."""
    fp, kp = os.path.join(workspace_root, FINDINGS_REL), os.path.join(workspace_root, KB_REL)
    key = (workspace_root, _mtime(fp), _mtime(kp))
    with _lock:
        if key in _cache:
            return _cache[key]
    problems = []
    findings = {}
    try:
        with open(fp, "r", encoding="utf-8") as f:
            for line in f:
                m = _ROW.match(line)
                if m and m.group(1) not in findings:
                    title = re.sub(r"\s+", " ", m.group(3)).strip()
                    findings[m.group(1)] = {"id": m.group(1), "category": m.group(2).strip(), "title": title[:220],
                                            "status": re.sub(r"\*", "", m.group(4)).strip()[:80]}
    except OSError as e:
        problems.append(f"{FINDINGS_REL}: {e}")
    kb = {"factors": {}}
    try:
        with open(kp, "r", encoding="utf-8") as f:
            kb = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        problems.append(f"{KB_REL}: {e}")
    for code, e in (kb.get("factors") or {}).items():
        for fid in e.get("findings", []):
            if findings and fid not in findings:
                problems.append(f"{KB_REL}: factor {code} links unknown {fid}")
    val = {"findings": findings, "kb": kb, "problems": problems}
    with _lock:
        _cache.clear()
        _cache[key] = val
    _reg.added(key)
    return val


def related(workspace_root: str, codes: list[str], limit: int = 6) -> list[dict]:
    res = load(workspace_root)
    fs, kb = res["findings"], (res["kb"].get("factors") or {})
    out, seen = [], set()
    for code in codes:
        e = kb.get(code) or {}
        for fid in e.get("findings", []):
            if fid in seen:
                continue
            f = fs.get(fid)
            seen.add(fid)
            out.append({"id": fid, "title": f["title"] if f else None, "status": f["status"] if f else None,
                        "ref": f"{FINDINGS_REL}#{fid.lower()}", "factor": code, "source": "curated"})
        for kw in e.get("keywords", []):
            for fid, f in fs.items():
                if fid in seen or kw.lower() not in f["title"].lower():
                    continue
                seen.add(fid)
                out.append({"id": fid, "title": f["title"], "status": f["status"], "ref": f"{FINDINGS_REL}#{fid.lower()}",
                            "factor": code, "source": f"keyword '{kw}'"})
                break
    return out[:limit]


def next_checks(workspace_root: str, code: str) -> list[str]:
    e = ((load(workspace_root)["kb"].get("factors") or {}).get(code)) or {}
    return list(e.get("next_checks", []))


def factor_label(workspace_root: str, code: str) -> str:
    e = ((load(workspace_root)["kb"].get("factors") or {}).get(code)) or {}
    return e.get("label") or code.replace("_", " ")
