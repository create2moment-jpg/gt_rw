"""Comparison of the results of one contract: JSON and markdown.

Only results with the contract's current sha, this evaluator version and this source fingerprint are compared; the
others are listed as excluded. Results with partial coverage or drift are never ranked: they appear under "not
comparable". Per model the newest clean result is ranked. Models are grouped into leagues by (sensor set, causal).
A ranked result whose model has a newer flagged run says so in its row. Published numbers are from other datasets and
are kept in their own table.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from . import EVALUATOR_VERSION
from . import contract as contracts
from .curves import TP_ERRORS
from .evaluate import SCHEMA as RESULT_SCHEMA
from .evaluate import source_fingerprint
from .registry import Model

PUBLISHED_LABEL = "other dataset, not comparable"
NOT_COMPARABLE_FLAGS = ("drift", "partial_coverage")


def load_results(results_dir: Path, name: str, contract_sha: str) -> tuple[list[dict], list[dict], list[dict]]:
    """(newest clean result per model, newest flagged result per model, excluded files with the reason)."""
    clean: dict[str, dict] = {}
    flagged: dict[str, dict] = {}
    excluded: list[dict] = []
    fingerprint = source_fingerprint()
    for path in sorted((results_dir / name).glob("*/*.json")):
        try:
            r = json.loads(path.read_text(encoding="utf-8"))
            if r["schema"] != RESULT_SCHEMA:
                raise ValueError("not a result file")
            model, sha, version = r["model"]["id"], r["contract"]["sha256"], r["evaluator_version"]
            created = r["created"]
            bad = [f for f in r["flags"] if f in NOT_COMPARABLE_FLAGS]
        except (OSError, ValueError, KeyError, TypeError) as e:
            excluded.append({"file": path.name, "reason": f"unreadable: {e}"})
            continue
        if sha != contract_sha:
            excluded.append({"file": path.name, "model": model, "reason": "another contract sha"})
        elif version != EVALUATOR_VERSION:
            excluded.append({"file": path.name, "model": model, "reason": f"evaluator {version}"})
        elif r.get("source_sha256") != fingerprint:
            excluded.append({"file": path.name, "model": model, "reason": "evaluator source differs: run eval again"})
        else:
            target = flagged if bad else clean
            if model not in target or created > target[model]["created"]:
                target[model] = r
    return [clean[m] for m in sorted(clean)], [flagged[m] for m in sorted(flagged)], excluded


def checkpoint_of(result: Mapping[str, Any]) -> str | None:
    """sha256 of the weights: from the capture, or as stated by the producer of a predictions file."""
    return result["input"].get("checkpoint_sha256") or (result.get("producer") or {}).get("checkpoint_sha256")


def _shared_weights(results: list[dict]) -> list[list[str]]:
    """Models ranked from the same (config, checkpoint): probably one capture under two names."""
    seen: dict[tuple[str, str], list[str]] = {}
    for r in results:
        config, weights = r["input"].get("config_name"), checkpoint_of(r)
        if config and weights:
            seen.setdefault((config, weights), []).append(r["model"]["id"])
    return [names for names in seen.values() if len(names) > 1]


def build_report(name: str, config_dir: Path, results_dir: Path, models: Mapping[str, Model]) -> dict[str, Any]:
    contract = contracts.load_contract(config_dir, name)
    sha = contracts.contract_sha256(contract)
    results, flagged, excluded = load_results(results_dir, name, sha)
    leagues: dict[tuple[tuple[str, ...], bool], list[dict]] = {}
    newest_flagged = {r["model"]["id"]: r for r in flagged}
    for r in results:
        later = newest_flagged.get(r["model"]["id"])
        if later and later["created"] > r["created"]:
            r = {**r, "newer_flagged": {"created": later["created"], "flags": later["flags"]}}
        leagues.setdefault((tuple(r["model"]["sensors"]), r["model"]["causal"]), []).append(r)
    published = [{"model": m.id, **row} for m in models.values() for row in m.published]
    protocol = contracts.protocol_of(contract)
    return {
        "contract": {"name": name, "sha256": sha, "protocol_sha256": contract["protocol_sha256"],
                     "frames": contract["frames"]["count"], "classes": contract["eval_classes"],
                     "superseded_by": contracts.superseded_by(config_dir, name),
                     "acknowledgements": len(contract["acknowledgements"])},
        "evaluator_version": EVALUATOR_VERSION,
        "tp_distance_m": protocol.tp_error_distance_m,
        "operating_score": protocol.operating_score,
        "leagues": [{"sensors": list(sensors), "causal": causal,
                     "results": sorted(rows, key=lambda r: -(r["metrics"]["all"]["mAP"] or 0.0))}
                    for (sensors, causal), rows in sorted(leagues.items())],
        "not_comparable": flagged,
        "shared_weights": _shared_weights(results),
        "published": {"label": PUBLISHED_LABEL, "rows": published},
        "excluded": excluded,
    }


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.4f}"


def _flags_cell(result: Mapping[str, Any]) -> str:
    text = ", ".join(result["flags"]) or "-"
    later = result.get("newer_flagged")
    if later:
        bad = ", ".join(f for f in later["flags"] if f in NOT_COMPARABLE_FLAGS)
        text += f"; OLDER RUN SHOWN: the newest ({later['created'][:19]}) is not comparable ({bad})"
    return text


def _table(head: list[str], rows: list[list[str]]) -> list[str]:
    def line(cells: list[str]) -> str:
        return "| " + " | ".join(c.replace("|", "\\|").replace("\n", " ") for c in cells) + " |"
    return [line(head), line(["---"] * len(head)), *[line(r) for r in rows], ""]


def to_markdown(report: Mapping[str, Any]) -> str:
    c = report["contract"]
    dist = f"{report['tp_distance_m']:g}"
    score = f"{report['operating_score']:g}"
    out = [f"# Benchmark report: contract {c['name']}", "",
           f"Contract sha `{c['sha256'][:16]}`, protocol sha `{c['protocol_sha256'][:16]}`, evaluator "
           f"{report['evaluator_version']}, {c['frames']} frames, {c['acknowledgements']} acknowledged reference "
           "change(s). `nds_ws` is a workspace composite, not the nuScenes NDS.", "",
           "As in the reference metric, a class without labels counts as AP 0 and errors 1 in the overall numbers "
           "(flag `classes_without_gt`), and AVE is 1 for a class whose labels carry no velocity.", ""]
    if c["superseded_by"]:
        out += [f"**This contract is superseded by: {', '.join(c['superseded_by'])}.**", ""]
    if not report["leagues"]:
        out += ["No comparable results yet.", ""]
    for league in report["leagues"]:
        results = league["results"]
        names = [r["model"]["id"] for r in results]
        out += [f"## League: {' + '.join(league['sensors'])}, {'causal' if league['causal'] else 'non-causal'}", ""]
        # one composite per league: without velocity for everybody as soon as one model has none
        composite = "nds_ws"
        if any(r["metrics"]["all"]["nds_ws"] is None for r in results):
            composite = "nds_ws_no_ave"
        out += ["### Summary", ""]
        out += _table(["model", "mAP", composite, *[e.upper() for e in TP_ERRORS], "max det/frame", "tied", "checkpoint", "flags"],
                      [[r["model"]["id"], _fmt(r["metrics"]["all"]["mAP"]), _fmt(r["metrics"]["all"][composite]),
                        *[_fmt(r["metrics"]["all"]["tp_errors"][e]) for e in TP_ERRORS],
                        str(r["coverage"]["max_detections_per_frame"]), _fmt(r["coverage"]["tied_score_share"]),
                        (checkpoint_of(r) or "-")[:12], _flags_cell(r)] for r in results])
        noted = [f"{r['model']['id']}: {r['model']['status']}" for r in results if r["model"]["status"]]
        if noted:
            out += ["Registry status: " + "; ".join(noted) + ".", ""]
        out += ["### AP per class", ""]
        out += _table(["class", "labels", *names],
                      [[cls, str(results[0]["metrics"]["all"]["classes"][cls]["num_gt"]),
                        *[_fmt(r["metrics"]["all"]["classes"][cls]["mean_ap"]) for r in results]]
                       for cls in c["classes"]])
        out += [f"### Operating point: score >= {score}, match distance {dist} m", ""]
        rows = []
        for cls in [*c["classes"], "all classes"]:
            for r in results:
                scope = r["metrics"]["all"]
                op = scope["operating"] if cls == "all classes" else scope["classes"][cls]["operating"]
                counts = op["by_distance"][dist]
                rows.append([cls, r["model"]["id"], _fmt(counts["precision"]), _fmt(counts["recall"]),
                             _fmt(counts["f1"]), *[_fmt(op["tp_errors"][e]) for e in TP_ERRORS]])
        out += _table(["class", "model", "precision", "recall", "F1", *[e.upper() for e in TP_ERRORS]], rows)
        if results[0]["metrics"]["bins"]:
            out += [f"### By range (all classes; P / R / F1 at the operating point, {dist} m)", ""]
            rows = []
            for i, b in enumerate(results[0]["metrics"]["bins"]):
                for r in results:
                    scope = r["metrics"]["bins"][i]
                    counts = scope["operating"]["by_distance"][dist]
                    rows.append([f"{b['range_m'][0]:g}-{b['range_m'][1]:g} m", r["model"]["id"], str(scope["num_gt"]),
                                 _fmt(scope["mAP"]), _fmt(counts["precision"]), _fmt(counts["recall"]),
                                 _fmt(counts["f1"]),
                                 *[_fmt(scope["operating"]["tp_errors"][e]) for e in TP_ERRORS]])
            out += _table(["range", "model", "labels", "mAP", "precision", "recall", "F1",
                           *[e.upper() for e in TP_ERRORS]], rows)
            out += ["Per class and range: see the result JSON files.", ""]
    for names in report["shared_weights"]:
        out += [f"**Same config and checkpoint ranked under several names: {', '.join(names)}.** One of them is probably "
                "mislabelled.", ""]
    if report["not_comparable"]:
        out += ["## Not comparable (partial coverage or drift; not ranked)", ""]
        out += _table(["model", "flags", "frames scored", "mAP", "created"],
                      [[r["model"]["id"], ", ".join(r["flags"]),
                        f"{r['coverage']['frames_scored']} of {r['coverage']['frames_contract']}",
                        _fmt(r["metrics"]["all"]["mAP"]), r["created"]] for r in report["not_comparable"]])
    published = report["published"]
    out += [f"## Published numbers ({published['label']})", ""]
    out += _table(["model", "dataset", "split", "metric", "value", "verified", "retrieved", "source"],
                  [[p["model"], p["dataset"], p["split"], p["metric"], f"{p['value']:g}",
                    "yes" if p["verified"] else "no", p["retrieved"] or "-", p["source"]] for p in published["rows"]])
    if report["excluded"]:
        out += ["## Excluded result files", ""]
        out += _table(["file", "model", "reason"],
                      [[e["file"], e.get("model", "-"), e["reason"]] for e in report["excluded"]])
    return "\n".join(out)
