"""The start check of a training ledger, and the small number helpers both ledger modules use (standard library only).

Every sentence states only what ``start.json`` and the counts of the batches record.
"""
from __future__ import annotations

import math
from typing import Any, TypeGuard


def finite(v: Any) -> TypeGuard[int | float]:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def rounded(v: Any) -> float | None:
    return float(f"{v:.5g}") if finite(v) else None


def div(a: float, b: float) -> float | None:
    return rounded(a / b) if b > 0 else None


def planned_kinds(kinds: Any) -> list[dict[str, Any]]:
    if not isinstance(kinds, dict):
        return []
    rows = [(str(k), v) for k, v in kinds.items() if isinstance(v, dict)]
    total = sum(v["planned"] for _, v in rows if finite(v.get("planned")))
    out = []
    for name, v in rows:
        low = name.lower()
        match = [k for k in ("manual", "auto") if k in low]
        out.append({"name": name, "share": (div(v["planned"], total) if total > 0 else 0.0) if finite(v.get("planned")) else None,
                    "recordings": v.get("recordings") if finite(v.get("recordings")) else None, "kind": match[0] if len(match) == 1 else None})
    return out


def _check(level: str, text: str, fix: str = "") -> dict[str, str]:
    return {"level": level, "text": text, "fix": fix}


def _weights(start: dict[str, Any], checkpoint: Any) -> list[dict[str, str]]:
    w = start.get("weights") if isinstance(start.get("weights"), dict) else {}
    assert isinstance(w, dict)
    if not w.get("compared"):
        if not checkpoint:
            return [_check("info", "No checkpoint was named for this training, so there was nothing to compare the weights with.")]
        return [_check("look", f"The weights were not compared with the checkpoint: {w.get('why') or 'no reason was recorded'}.",
                       "Read the training log to see whether the checkpoint was loaded.")]
    parts = {k: v for k, v in (w.get("parts") or {}).items() if isinstance(v, dict)}

    def n(v: dict[str, Any], key: str) -> int:
        return int(v[key]) if finite(v.get(key)) else 0
    total, same = sum(n(v, "weights") for v in parts.values()), sum(n(v, "same") for v in parts.values())
    out = []
    if checkpoint and not same:
        out.append(_check("bad", f"A checkpoint is named, but not one of {total} compared weights equals it.",
                          "Stop and check the checkpoint file and the config: the training probably starts from new weights."))
    for name, v in parts.items():
        said = [f"{n(v, k)} {words}" for k, words in (("missing", "not in the checkpoint"), ("shape", "of another shape"), ("changed", "with other values"))
                if n(v, k)]
        if said:
            out.append(_check("look", f"{name}: of {n(v, 'weights')} weights, {', '.join(said)}.",
                              "Check that this is meant, for example a new part. Otherwise the checkpoint or the config does not fit."))
    return out or [_check("fine", f"{same} of {total} compared weights equal the checkpoint.")]


def _last_may_count(start: dict[str, Any], settings: dict[str, Any], status: str) -> bool:
    """The last epoch is normally cut by the planned steps or the time limit. It counts only when neither can have done
    it: the training finished well before its planned steps and had no time limit."""
    planned, steps = settings.get("planned_steps"), start.get("steps")
    return (status == "finished" and finite(planned) and planned > 0 and finite(steps) and steps < 0.95 * planned
            and settings.get("time_limit") is not True)


def _warmup(start: dict[str, Any], st: dict[str, Any], status: str) -> list[dict[str, str]]:
    """The warm-up against where the run ends: the steps done once it has ended, else the planned ones."""
    warm, planned, steps = st.get("warmup_steps"), st.get("planned_steps"), start.get("steps")
    if not finite(warm):
        return [_check("info", "The length of the warm-up was not recorded.")]
    if warm <= 0:
        return []
    ended = status in ("finished", "training stopped", "stopped without an end")
    if ended:
        end, said, never = steps, f"The run ended after {steps} steps", "it never passed"
    elif st.get("time_limit") is True:
        return [_check("info", f"The warm-up takes {warm} steps. The run has a time limit: where it ends is not known yet.")]
    else:
        end, said, never = planned, f"The run is planned for {planned} steps", "it never passes"
    if not finite(end) or end <= 0:
        return []
    if end < warm:
        share = round(100 * (0.1 + 0.9 * end / warm))
        return [_check("look", f"{said}, the warm-up takes {warm}: {never} {share} % of the planned rate (computed for a linear warm-up from 10 %).",
                       "Train longer or shorten the warm-up.")]
    return [_check("fine", f"{said}: the warm-up of {warm} steps ends within them.")]


def checks(start: dict[str, Any], counts: dict[str, int], status: str) -> list[dict[str, str]]:
    """What is known about this training, each with "fine", "look" or "bad". Sentences state only what was recorded."""
    st = start.get("settings") if isinstance(start.get("settings"), dict) else {}
    assert isinstance(st, dict)
    batches = counts["batches"]
    out = _weights(start, st.get("checkpoint"))
    out += _warmup(start, st, status)
    limit = st.get("nan_limit")
    if not finite(limit):
        out.append(_check("look", "No protection against broken gradients was recorded: it is off, or the setting could not be read.",
                          "Check the training config."))
    elif limit < 0:                                       # -1 is the code default of the training: no check
        out.append(_check("look", "The protection against broken gradients is off.", "Switch it on in the training config."))
    else:
        out.append(_check("fine", f"Protection against broken gradients is on; the limit is {limit} per epoch."))
    if counts["bad_batches"]:
        worst = counts["bad_epoch_max"]
        reached = finite(limit) and limit >= 0 and worst >= limit
        out.append(_check("bad" if reached else "look", f"{counts['bad_batches']} of {batches} batches had broken gradient values; the most in one epoch: {worst}"
                          + (f", the limit is {limit}." if finite(limit) and limit >= 0 else "."),
                          "Find the batches under the jumps and the recordings behind them, or lower the learning rate."))
    elif counts["bad_unknown"]:
        some = "" if counts["bad_unknown"] >= batches else f" in {counts['bad_unknown']} of {batches} batches"
        out.append(_check("info", f"Broken gradient values were not recorded{some}."))
    elif batches:
        out.append(_check("fine", f"No broken gradient value in {batches} batches."))
    if counts["bad_out"]:
        out.append(_check("look", f"Batches with broken numbers in the raw output of the last layer: {counts['bad_out']}.",
                          "A broken loss is replaced by 0, so the curves do not show it."))
    if counts["zero"]:
        out.append(_check("look", f"Batches in which the class loss of the last layer was exactly 0: {counts['zero']}.",
                          "A broken loss is replaced by 0: check these batches."))
    frozen = [str(p) for p in (st.get("frozen") or [])]
    head, enc = [p for p in frozen if "encoder" not in p.lower()], [p for p in frozen if "encoder" in p.lower()]
    if head:
        out.append(_check("look", f"Not trained: {', '.join(head)}.", "Check that this is meant."))
    if enc:
        out.append(_check("info", f"Not trained (encoders): {', '.join(enc)}."))
    size = st.get("epoch_batches") if finite(st.get("epoch_batches")) else st.get("epoch_steps")
    epochs = start.get("epochs") if isinstance(start.get("epochs"), list) else []
    assert isinstance(epochs, list)
    if finite(size) and size > 0:
        # only ended epochs are listed; one that the end of the run cut can only be the last of a run that has ended
        cut = status in ("finished", "training stopped") and not _last_may_count(start, st, status)
        judged = epochs[:-1] if cut else epochs
        short = [(i + 1, b) for i, b in enumerate(judged) if finite(b) and b < 0.95 * size]
        if short:
            no, got = short[0]
            out.append(_check("bad", f"{len(short)} of {len(judged)} judged epochs ended early; epoch {no} had {got} of {size} planned batches.",
                              "Check that every kind of label has recordings; the sampler ends the epoch when it draws an empty kind."))
    for p in planned_kinds(start.get("kinds")):
        if p["recordings"] == 0 and (p["share"] is None or p["share"] > 0):
            out.append(_check("bad", f"The kind \"{p['name']}\" has 0 recordings: the epoch ends when it is drawn, and every later one repeats the same data.",
                              "Add recordings of this kind or set its share to 0."))
    ranks = start.get("ranks")
    if finite(ranks) and ranks > 1:
        out.append(_check("look", f"The training ran on {ranks} GPUs (ranks); the ledger saw rank 0 only, a part of the data.", "Read the counts below as a sample."))
    problems = [str(p) for p in (start.get("problems") or [])]
    if status == "ledger stopped" or problems:
        why = f": {problems[0]}" if problems else ""
        out.append(_check("bad" if status == "ledger stopped" else "look", f"The ledger {'stopped' if status == 'ledger stopped' else 'reported a problem'}{why}.",
                          "What comes after that point is not in this page."))
    if status == "training stopped":
        out.append(_check("look", "The training stopped before its end.", "Read the training log for the reason."))
    elif status == "stopped without an end":
        out.append(_check("look", "No news from the training for over 30 minutes and no end was recorded.", "Read the training log."))
    if not batches:
        out.append(_check("look", "No batch has been recorded yet.", "Wait for the first step, then press Read again."))
    return out
