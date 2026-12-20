"""Bottleneck verdict from a summary (section 6 of the design). At L0 only data / write / cpu_postproc /
forward_undetermined / balanced exist: the gpu and sync classes need L1/L2 measurements that are not built yet."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

# stage -> class group. "other" (unattributed time inside a forward) belongs to no group.
GROUPS: dict[str, tuple[str, ...]] = {
    "data": ("data", "transfer", "skip"),   # skip = reading that kept nothing; its own item in the report
    "write": ("sink", "manifest_flush"),
    "cpu_postproc": ("extract", "frame_record", "explain", "cameras"),
    "forward": ("forward", "decode"),
}
# threshold on the share of steady-state wall time at which a class becomes a candidate (all adjustable)
DEFAULTS: dict[str, float] = {"data": 0.35, "write": 0.30, "cpu_postproc": 0.30, "forward": 0.50}
CLASS_OF = {"data": "data", "write": "write", "cpu_postproc": "cpu_postproc", "forward": "forward_undetermined"}


def group_shares(summary: Mapping[str, Any]) -> dict[str, float]:
    stages = summary.get("stages") or {}
    return {g: sum(float((stages.get(s) or {}).get("share", 0.0)) for s in names) for g, names in GROUPS.items()}


def _detail(cls: str, summary: Mapping[str, Any], shares: Mapping[str, float]) -> str:
    stages = summary.get("stages") or {}
    env = summary.get("env") or {}
    if cls == "data":
        why = []
        if str(env.get("workers", "")) in ("0", "None", ""):
            why.append("no data workers (--num_workers 0)")
        if "remote" in str(env.get("data_source", "")).lower():
            why.append("remote data source (use the local mirror)")
        return "waiting for the loader / transfer takes the time" + (": " + "; ".join(why) if why else "")
    if cls == "write":
        io = summary.get("io") or {}
        bits = [f"{shares['write']:.0%} of the time is writing the bundle"]
        if io.get("retries"):
            bits.append(f"{io['retries']} replace retries (a reader holds files open)")
        mf = float((stages.get("manifest_flush") or {}).get("share", 0.0))
        if mf >= 0.10:
            bits.append(f"manifest_flush alone is {mf:.0%}: the manifest is rewritten every 10 frames and grows")
        return "; ".join(bits)
    if cls == "cpu_postproc":
        top = max(GROUPS["cpu_postproc"], key=lambda s: float((stages.get(s) or {}).get("share", 0.0)))
        return f"host-side post-processing dominates, mostly {top}"
    if cls == "forward_undetermined":
        return ("the model forward (incl. decode) dominates; L0 cannot tell GPU compute from syncs, hook copies or "
                "compile time (needs the L1 / L2 levels, not built yet)")
    return ""


def classify(summary: Mapping[str, Any], th: Mapping[str, float] | None = None) -> dict[str, Any]:
    """The class with the largest share among those at or above their threshold; the others are listed as
    runners-up. No candidate: ``balanced`` with the top 3 shares."""
    thr = {**DEFAULTS, **(th or {})}
    shares = group_shares(summary)
    cands = sorted(((shares[g], g) for g in GROUPS if shares[g] >= thr[g]), reverse=True)
    ranked = [{"class": CLASS_OF[g], "share": round(s, 4)} for s, g in sorted(((v, k) for k, v in shares.items()),
                                                                            reverse=True)]
    if not cands:
        return {"class": "balanced", "share": 0.0, "confidence": "n/a", "runners_up": [], "top_shares": ranked[:3],
                "detail": "no class reaches its threshold; the time is spread over " +
                          ", ".join(f"{r['class']} {r['share']:.0%}" for r in ranked[:3]),
                "thresholds": thr, "shares": {k: round(v, 4) for k, v in shares.items()}}
    top_s, top_g = cands[0]
    others = [(s, g) for g, s in shares.items() if g != top_g]
    second_s, second_g = max(others) if others else (0.0, "")   # the largest other group, candidate or not
    conf = "low" if top_g == "forward" else ("high" if top_s - second_s >= 0.15 else "medium")
    detail = _detail(CLASS_OF[top_g], summary, shares)
    if second_s > 0 and not any(g == second_g for _s, g in cands) and top_s - second_s < 0.15:
        detail += f"; note: {CLASS_OF[second_g]} is close at {second_s:.0%} (below its own threshold)"
    return {"class": CLASS_OF[top_g], "share": round(top_s, 4), "confidence": conf,
            "runners_up": [{"class": CLASS_OF[g], "share": round(s, 4)} for s, g in cands[1:]],
            "top_shares": ranked[:3], "detail": detail,
            "headroom_x": round(1.0 / (1.0 - top_s), 3) if top_s < 1.0 else None,
            "thresholds": thr, "shares": {k: round(v, 4) for k, v in shares.items()}}
