"""The report: numbers over all splits, never a split id. ``build`` gives the JSON, the other functions its words."""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict
from typing import Any

from .decide import Decision, Evidence, SplitVerdict
from .policy import Policy
from .records import Count, Expected, Usage, schema
from .spread import PARTS, spread

LIMITS = (0.001, 0.005, 0.01, 0.02, 0.05, 0.10)
TRY_MIN_CHECKED = 50  # for the limit tables, when no rule of the policy names a number
NAMES = {"train": "TRAIN", "val": "VALIDATION (only reported, never filtered)"}
NOTE = """How to read this
- "worst 20%": share of all faults that lies in the worst 20% of the splits, then the share expected if all splits were equally good.
- "piles up": clearly more than chance, by at least 10 points and 3 standard deviations. It can mean bad splits, or one bad track per split that fires many times. Then ignoring the track is enough. Only the cases show which.
- "spread evenly": no clear difference between the splits. A smaller difference may go unseen.
- "too few to tell": with these splits and faults, chance alone could hide or make a difference of 10 points.
- A fault in most splits has a cause of its own: repair how the labels are made.
- Group tables do not count splits that are not applicable. A split with two values, e.g. day and dusk, counts in both rows.
- A rule that fires is a suspicion. Look at cases before a limit goes into a policy."""


def build(evidence: Evidence, policy: Policy, decision: Decision) -> dict[str, Any]:
    pairs = list(zip(evidence.population, decision.verdicts, strict=True))
    usages: tuple[Usage, ...] = ("train", "val")
    return {
        "schema": schema("report"), "tool_version": decision.tool_version, "decision": decision.digest, "policy": policy.name, "mode": policy.mode,
        "source": asdict(evidence.source), "splits": len(pairs),
        "missing": sum(v.has("missing") for _, v in pairs), "failed": sum(v.has("failed") for _, v in pairs),
        "measured": sum(v.measured and v.verdict != "not_applicable" for _, v in pairs),
        "blocked": list(decision.blocked), "list_written": decision.has_list,
        "usages": {u: _section(evidence, policy, [p for p in pairs if p[0].usage == u]) for u in usages if any(s.usage == u for s, _ in pairs)},
    }


def _section(evidence: Evidence, policy: Policy, pairs: Sequence[tuple[Expected, SplitVerdict]]) -> dict[str, Any]:
    splits = [s for s, _ in pairs]
    groups = ["label_kind", *sorted({g for s in splits for g in s.groups})]
    out: dict[str, Any] = {"splits": len(splits), "verdicts": dict(Counter(v.verdict for _, v in pairs)), "review": sum(any(r.action == "review" for r in v.reasons) for _, v in pairs),
                           "left_out": sum(not v.use for _, v in pairs), "label_kind_unknown": sum(v.has("label_kind_unknown") for _, v in pairs), "checks": {}, "spread": [], "limits": [], "policy_by_group": []}
    for check, info in evidence.checks.items():
        out["checks"][check] = {"version": info.version, **_status(evidence, check, splits)}
        concerned = [s for s in splits if (r := evidence.records.get((s.split_id, check))) is None or r.status != "not_applicable"]
        places = [_places(s, groups) for s in concerned]
        for count in evidence.counts[check]:
            found = [r.counts[count] if (r := evidence.records.get((s.split_id, check))) and r.status == "ok" else None for s in concerned]
            kinds: defaultdict[str, list[Count]] = defaultdict(list)
            for s, c in zip(concerned, found, strict=True):
                if c is not None:
                    kinds[s.values("label_kind")[0]].append(c)
            out["spread"] += [{"check": check, "count": count, "labels": kind, **asdict(spread(kinds[kind]))} for kind in sorted(kinds)]
            smallest = min((r.min_checked for r in policy.rules if (r.check, r.count) == (check, count)), default=TRY_MIN_CHECKED)
            if any(c and c.fired for c in found):
                out["limits"].append({"check": check, "count": count, "min_checked": smallest, "limits": LIMITS, "rows": _limit_rows(places, found, smallest)})
    if policy.rules:
        gone: defaultdict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
        for s, v in pairs:
            for place in _places(s, groups) if v.verdict != "not_applicable" else ():
                gone[place][0] += 1
                gone[place][1] += not v.use
        out["policy_by_group"] = [{"group": g, "value": value, "splits": n, "left_out": lost} for (g, value), (n, lost) in sorted(gone.items(), key=_order)]
    return out


def _status(evidence: Evidence, check: str, splits: Sequence[Expected]) -> dict[str, Any]:
    """How many splits have which status, and why."""
    status: Counter[str] = Counter()
    why: defaultdict[str, Counter[str]] = defaultdict(Counter)
    for s in splits:
        r = evidence.records.get((s.split_id, check))
        status[r.status if r else "missing"] += 1
        if r and r.why:
            why[r.status][r.why] += 1
    return {"status": dict(status), "why": {k: dict(v.most_common()) for k, v in why.items()}}


def _places(split: Expected, groups: Sequence[str]) -> tuple[tuple[str, str], ...]:
    """Every (group, value) the split counts for."""
    return (("all", ""), *((g, v) for g in groups for v in split.values(g)))


def _order(item: tuple[tuple[str, str], Any]) -> tuple[bool, bool, str, bool, str]:
    """All, then the label kind, then the other groups; unknown comes last in its group."""
    group, value = item[0]
    return group != "all", group != "label_kind", group, value == "unknown", value


def _limit_rows(places: Sequence[tuple[tuple[str, str], ...]], found: Sequence[Count | None], min_checked: int) -> list[dict[str, Any]]:
    """Per group value: splits, splits with enough cases, and for every limit the splits above it."""
    same: Counter[tuple[tuple[tuple[str, str], ...], int]] = Counter()  # most splits share their groups, so add up those first
    for where, c in zip(places, found, strict=True):
        same[where, bisect_left(LIMITS, c.fired / c.checked) if c and c.checked >= min_checked else -1] += 1
    rows: defaultdict[tuple[str, str], list[int]] = defaultdict(lambda: [0] * (2 + len(LIMITS)))
    for (where, above), n in same.items():
        for place in where:
            row = rows[place]
            row[0] += n
            row[1] += n if above >= 0 else 0
            for i in range(above):
                row[2 + i] += n
    return [{"group": g, "value": v, "splits": row[0], "judged": row[1], "left_out": row[2:]} for (g, v), row in sorted(rows.items(), key=_order)]


def headline(doc: dict[str, Any]) -> str:
    train = doc["usages"].get("train", {"splits": 0, "left_out": 0})
    gone = f"{train['left_out']} of {train['splits']} train splits"
    gaps = [f"{doc[k]} {k}" for k in ("missing", "failed") if doc[k]]
    start = f"PARTIAL, {' and '.join(gaps)} of {doc['splits']} splits. " if gaps else ""
    if not doc["measured"]:
        start += "NOTHING MEASURED. "
    if doc["list_written"]:
        return f"{start}LIST WRITTEN: {train['splits'] - train['left_out']} train splits to use, {train['left_out']} left out."
    if doc["mode"] == "select":
        return f"{start}NO LIST WRITTEN: {'; '.join(doc['blocked'])}."
    would = f" This policy would leave out {gone}." if train["splits"] and any(u["policy_by_group"] for u in doc["usages"].values()) else ""
    return f"{start}REPORT ONLY: nothing was left out and no list was written.{would}"


def next_step(doc: dict[str, Any]) -> str:
    gaps = doc["missing"] or doc["failed"]
    again = "start the check again with the same settings (it continues), make the records again"
    if doc["list_written"]:
        return "next: give selection.txt to the training. After a new dataset is built, compare its ids with the command verify."
    if doc["mode"] == "select":
        return f"next: solve the reasons in the first line: change the policy{f', or {again}' if gaps else ''}. Then decide again in a new folder."
    if gaps:
        return f"next: {again}, then decide again in a new folder."
    if not doc["measured"]:
        return "next: no split could be measured; the reasons are in the table. Look at the label stream and the dataset version."
    if doc["blocked"]:
        return f"next: with mode select this policy would get no list: {'; '.join(doc['blocked'])}."
    rows = [r for u in doc["usages"].values() for r in u["spread"]]
    piles = sorted({r["count"] for r in rows if r["verdict"] == "piles up"})
    if piles:
        return f"next: look at 30 cases each of {', '.join(piles)}. One bad track per split can cause this too; then ignore the track. Think about a limit only if whole splits are bad; report.txt shows what it would cost."
    if any(r["verdict"] == "spread evenly" for r in rows):
        return "next: nothing here speaks for a limit, the splits do not differ clearly. A smaller difference may go unseen. Look at single labels: correct or ignore them."
    if any(r["verdict"] == "too few to tell" for r in rows):
        return "next: measure more splits; these are too few, or have too few faults, to see where the faults lie."
    return "next: nothing to do, these checks found no faults."


def _table(head: Sequence[str], rows: Sequence[Sequence[str]], left: int) -> list[str]:
    """Columns as wide as needed; the first ``left`` are aligned to the left."""
    widths = [max(len(r[i]) for r in (head, *rows)) for i in range(len(head))]
    return ["  " + "  ".join(c.ljust(w) if i < left else c.rjust(w) for i, (c, w) in enumerate(zip(r, widths, strict=True))).rstrip() for r in (head, *rows)]


def _percent(part: float, whole: float = 1) -> str:
    share = f"{100 * part / whole:.1f}%" if whole else "-"
    return "<0.1%" if part and share == "0.0%" else share


def summary(doc: dict[str, Any]) -> list[str]:
    """What was measured and how the faults are spread: the part that fits into a log."""
    out: list[str] = []
    for usage, u in doc["usages"].items():
        out += ["", f"{NAMES[usage]}: {u['splits']} splits"]
        for check, c in u["checks"].items():
            words = {"ok": "measured", "not_applicable": "not applicable", "not_measurable": "cannot judge", "failed": "failed", "missing": "missing"}
            out.append(f"  {check} (version {c['version']}): " + ", ".join(f"{c['status'].get(k, 0)} {w}" for k, w in words.items()))
            out += [f"    {words[k]}: {n} x {why}" for k, reasons in c["why"].items() for why, n in reasons.items()]
        if u["spread"]:
            head = ("fault", "labels", "splits", "with fault", "faults", "of cases", *(f"worst {p:.0%} / chance" for p in PARTS), "reading")
            rows = [(r["count"], r["labels"], str(r["splits"]), _percent(r["with_faults"], r["splits"]), str(r["fired"]), f"{100 * r['fired'] / r['checked']:.2f}%" if r["checked"] else "-",
                     *([f"{_percent(a)} / {_percent(b)}" for a, b in zip(r["real"], r["chance"], strict=True)] or ["-"] * len(PARTS)), r["verdict"]) for r in u["spread"]]
            out += ["", "  Where the faults lie", *_table(head, rows, 2)]
    return out


def text(doc: dict[str, Any]) -> str:
    """``report.txt``."""
    src = doc["source"]
    out = [f"RESULT: {headline(doc)}", f"dataset {src['dataset']} version {src['version']}, labels {src['label_stream']}, policy {doc['policy']}", *summary(doc)]
    for usage, u in doc["usages"].items():
        if u["policy_by_group"]:
            v = u["verdicts"]
            rows = [(f"{r['group']} {r['value']}".strip(), str(r["splits"]), str(r["left_out"]), _percent(r["left_out"], r["splits"])) for r in u["policy_by_group"]]
            unknown = f" ({u['label_kind_unknown']} because the label kind is unknown)" if u["label_kind_unknown"] else ""
            out += ["", f"{NAMES[usage]}: verdicts of the policy", f"  {v.get('keep', 0)} keep, {v.get('leave_out', 0)} leave out, {v.get('cannot_judge', 0)} cannot judge{unknown}, "
                    f"{v.get('not_applicable', 0)} not applicable; {u['review']} to review", *_table(("group", "splits", "left out", "share"), rows, 1)]
        for t in u["limits"]:
            if not any(t["rows"][0]["left_out"]):
                out += ["", f"{NAMES[usage]}: no limit of {100 * t['limits'][0]:g}% or more on {t['count']} would leave out a split"]
                continue
            head = ("group", "splits", "judged", *(f">{100 * x:g}%" for x in t["limits"]))
            rows = [(f"{r['group']} {r['value']}".strip(), str(r["splits"]), str(r["judged"]), *(_percent(n, r["splits"]) for n in r["left_out"])) for r in t["rows"]]
            out += ["", f"{NAMES[usage]}: splits that a limit on {t['count']} would leave out (judged: at least {t['min_checked']} cases)", *_table(head, rows, 1)]
    return "\n".join([*out, "", NOTE, "", next_step(doc)]) + "\n"
