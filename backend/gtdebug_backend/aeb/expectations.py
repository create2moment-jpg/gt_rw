"""What each sequence is expected to do, and the verdict of a run against it. Python stdlib only.

Expectation kinds: ``none`` (known-negative: AEB must never activate), ``activation`` with an optional window [t0_s, t1_s]
(seconds from the sequence start), ``unknown`` (just report whether it activated). Precedence, later wins:
1. default ``unknown``;
2. campaign rules ``config/aeb/expectations/*.toml`` (``[[rule]] campaign / expect / match = ["field:pattern", ...]``,
   fnmatch on run, seq, seq_name, scene_id, scene_file, drive; the first matching rule of the alphabetically first file wins);
3. the per-run setting (``none`` | ``unknown`` | ``activation`` | ``activation:t0-t1``; job parameter, never stored in the bundle);
4. a per-sequence sidecar CSV (columns ``sequence, expect, t0_s, t1_s, note``).
Every :class:`Expectation` carries the source that set it; the report states it.

Verdict of a sequence (``verdict``): none + 0 events -> PASS; none + n >= 1 -> FALSE_ACTIVATION (n); activation + an event
starting within ``classify.match_window_s`` of the window -> PASS (offset = event start - t0; extra events -> PASS_WITH_EXTRA);
activation + no event -> MISSED; unknown -> ACTIVATED / NOT_ACTIVATED. No event where the function could not have reacted at all
(no ego motion, no track ids, ...; judge.py) -> NOT_TESTABLE with the reason: never a PASS, never a MISSED. An activation at the
expected time counts only when its check is true: with labels its place must be right too.
"""
from __future__ import annotations

import csv
import fnmatch
import hashlib
import json
import os
import re
import tomllib
from collections.abc import Mapping
from dataclasses import asdict, dataclass

from .classify import in_time
from .model import Event
from .params import ClassifyCfg

KINDS = ("none", "activation", "unknown")
CAMPAIGN_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
                            "config", "aeb", "expectations")
_PACKAGED = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "gtwb_data", "config", "aeb", "expectations")
if not os.path.isdir(CAMPAIGN_DIR) and os.path.isdir(_PACKAGED):       # an installed gtwb ships it next to the package (path rule: no import out of this package)
    CAMPAIGN_DIR = _PACKAGED
FIELDS = ("run", "seq", "seq_name", "scene_id", "scene_file", "drive")
_RUN_RE = re.compile(r"^(none|unknown|activation)(?::(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?))?$")


class ExpectationError(ValueError):
    """A malformed expectation setting, rule file or sidecar (the message names the file and the problem)."""


@dataclass(frozen=True)
class Expectation:
    kind: str = "unknown"
    t0_s: float | None = None
    t1_s: float | None = None
    note: str = ""
    source: str = "default"
    campaign: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def parse_setting(text: str | None) -> Expectation | None:
    """``none`` | ``unknown`` | ``activation`` | ``activation:12.5-14`` -> Expectation (source ``run``); '' / None -> None."""
    if text is None or not text.strip():
        return None
    m = _RUN_RE.match(text.strip().lower())
    if not m:
        raise ExpectationError(f"expectation {text!r}: use none, unknown, activation or activation:<t0_s>-<t1_s>")
    t0 = float(m.group(2)) if m.group(2) else None
    t1 = float(m.group(3)) if m.group(3) else None
    if m.group(1) != "activation" and (t0 is not None or t1 is not None):
        raise ExpectationError(f"expectation {text!r}: a time window only goes with activation")
    if t0 is not None and t1 is not None and t1 < t0:
        raise ExpectationError(f"expectation {text!r}: t1 < t0")
    return Expectation(m.group(1), t0, t1, source="run")


def load_campaign_rules(campaign_dir: str | None = None) -> list[dict]:
    d = campaign_dir or CAMPAIGN_DIR
    rules: list[dict] = []
    if not os.path.isdir(d):
        return rules
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".toml"):
            continue
        path = os.path.join(d, fn)
        try:
            with open(path, "rb") as f:
                doc = tomllib.load(f)
        except (OSError, tomllib.TOMLDecodeError) as e:
            raise ExpectationError(f"{path}: {e}") from e
        for i, r in enumerate(doc.get("rule", [])):
            where = f"{fn} rule {i + 1}"
            if not isinstance(r, dict) or r.get("expect") not in KINDS or not isinstance(r.get("match"), list) \
                    or not r["match"] or not all(isinstance(m, str) and ":" in m for m in r["match"]):
                raise ExpectationError(f"{path}: {where}: need expect in {KINDS} and match = [\"field:pattern\", ...]")
            for m in r["match"]:
                if m.split(":", 1)[0] not in FIELDS:
                    raise ExpectationError(f"{path}: {where}: unknown field in {m!r} (fields: {', '.join(FIELDS)})")
            rules.append({"file": fn, "n": i + 1, "campaign": str(r.get("campaign", "")), "expect": r["expect"],
                          "match": list(r["match"])})
    return rules


def load_sidecar(path: str | None) -> dict[str, Expectation]:
    """``sequence, expect, t0_s, t1_s, note`` per row; ``expect`` as in :func:`parse_setting`."""
    out: dict[str, Expectation] = {}
    if not path:
        return out
    try:
        with open(path, newline="", encoding="utf-8") as f:
            rd = csv.DictReader(f)
            if not rd.fieldnames or "sequence" not in rd.fieldnames or "expect" not in rd.fieldnames:
                raise ExpectationError(f"{path}: the header needs the columns sequence and expect (t0_s, t1_s, note optional)")
            for n, row in enumerate(rd, start=2):
                seq = (row.get("sequence") or "").strip()
                kind = (row.get("expect") or "").strip().lower()
                if not seq or kind not in KINDS:
                    raise ExpectationError(f"{path} line {n}: sequence missing or expect {kind!r} not in {KINDS}")
                try:
                    t0 = float(row["t0_s"]) if (row.get("t0_s") or "").strip() else None
                    t1 = float(row["t1_s"]) if (row.get("t1_s") or "").strip() else None
                except ValueError as e:
                    raise ExpectationError(f"{path} line {n}: t0_s / t1_s must be numbers") from e
                if t0 is not None and t1 is not None and t1 < t0:
                    raise ExpectationError(f"{path} line {n}: t1_s < t0_s")
                out[seq] = Expectation(kind, t0, t1, (row.get("note") or "").strip(), f"sidecar:{os.path.basename(path)}")
    except OSError as e:
        raise ExpectationError(f"{path}: {e}") from e
    return out


def resolve(ctx: Mapping[str, str | None], run_setting: Expectation | None = None, rules: list[dict] | None = None,
            sidecar: dict[str, Expectation] | None = None) -> Expectation:
    """Expectation of one sequence. ``ctx``: run, seq, seq_name, scene_id, scene_file, drive (None / '' = unknown)."""
    exp = Expectation()
    for r in rules or []:
        if any(_matches(m, ctx) for m in r["match"]):
            exp = Expectation(r["expect"], source=f"campaign:{r['file']}#{r['n']}", campaign=r["campaign"])
            break
    if run_setting is not None:
        exp = run_setting
    sc = (sidecar or {}).get(str(ctx.get("seq")))
    return sc if sc is not None else exp


def _matches(spec: str, ctx: Mapping[str, str | None]) -> bool:
    field, pat = spec.split(":", 1)
    v = ctx.get(field)
    if not v:
        return False
    return fnmatch.fnmatchcase(v, pat) or (field == "scene_file" and fnmatch.fnmatchcase(os.path.basename(v), pat))


def digest(expectations: Mapping[str, Expectation]) -> str:
    """sha256 over the expectations per sequence (part of the report cache key)."""
    doc = {k: v.to_dict() for k, v in sorted(expectations.items())}
    return hashlib.sha256(json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def verdict(exp: Expectation, events: list[Event], cfg: ClassifyCfg, untestable: str = "",
            checks: Mapping[str, str] | None = None) -> dict:
    """{"verdict", "n_events", "offset_s", "matched", "unexpected", "detail"} (see the module doc). ``untestable``: why the function could not
    react in the sequence or the expected window ("" = it could). ``checks``: event id -> class of its check (judge.check_events);
    None = the time alone decides."""
    n = len(events)
    blind = {"verdict": "NOT_TESTABLE", "n_events": n, "offset_s": None, "matched": [], "unexpected": [e.event_id for e in events], "detail": untestable}
    if untestable and not n:
        return blind
    if exp.kind == "none":
        return {"verdict": "PASS" if n == 0 else "FALSE_ACTIVATION", "n_events": n, "offset_s": None, "matched": [],
                "unexpected": [e.event_id for e in events],
                "detail": "no activation, as expected" if n == 0 else f"{n} activation(s) on a known-negative sequence"}
    if exp.kind == "unknown":
        return {"verdict": "ACTIVATED" if n else "NOT_ACTIVATED", "n_events": n, "offset_s": None, "matched": [],
                "unexpected": [], "detail": "no expectation set"}
    t0 = exp.t0_s if exp.t0_s is not None else float("-inf")
    t1 = exp.t1_s if exp.t1_s is not None else float("inf")
    at = {e.event_id: (checks or {}).get(e.event_id, "true") for e in events if in_time(e, t0, t1, cfg)}
    hit = [e for e in events if at.get(e.event_id) == "true"]
    extra = [e.event_id for e in events if e not in hit]
    if not hit and untestable:
        return blind
    if not hit and "not_judged" in at.values():
        return {**blind, "detail": "there is an activation at the expected time, but the labels cannot say if the object is right (see its check). "
                                   "Fix: use labels with speeds and track ids in every frame"}
    if not hit:
        return {"verdict": "MISSED", "n_events": n, "offset_s": None, "matched": [], "unexpected": extra,
                "detail": "activation expected, none within the window" + (" on the right object" if at else "")}
    off = round(hit[0].t_start_s - exp.t0_s, 3) if exp.t0_s is not None else None
    late = off is not None and off > cfg.late_tol_s
    return {"verdict": "PASS_WITH_EXTRA" if extra else "PASS", "n_events": n, "offset_s": off,
            "matched": [e.event_id for e in hit], "unexpected": extra,
            "detail": "activated" + (f", {off:+.2f} s from the window start" if off is not None else "")
                      + (" (late)" if late else "")}
