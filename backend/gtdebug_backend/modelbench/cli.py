"""Command line interface of the model benchmark.

    python -I -B backend/gtdebug_backend/modelbench/__main__.py <command> ...

Commands:
  contract freeze       --gt-run R --name N [--supersede OLD] [--protocol protocol_v1.toml]
  contract check        --name N [--gt-run R]
  contract acknowledge  --name N --file F --reason TEXT
  eval                  --contract N --model M (--run R | --predictions F --gt-run R)
                        [--allow-drift] [--allow-partial]
  report                --contract N [--format markdown|json] [--out FILE]
  registry check        [--max-age-days 90] [--strict] [--today YYYY-MM-DD]

Runs are run ids under --runs-dir, or bundle directories.
Exit codes: 0 ok, 1 error, 2 usage, 3 drift / conflict, 4 stale registry under --strict.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

from . import BenchError
from . import contract as contracts
from .evaluate import EvalRequest, run_eval, write_result
from .gtdata import load_gt, open_bundle
from .registry import load_registry, staleness
from .report import build_report, to_markdown

EXIT_STALE = 4


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="gtdebug_backend.modelbench", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config-dir", type=Path, default=contracts.WS / "config" / "modelbench")
    ap.add_argument("--results-dir", type=Path, default=contracts.WS / "artifacts" / "modelbench" / "results")
    ap.add_argument("--runs-dir", default=str(contracts.WS / "artifacts" / "runs"))
    ap.add_argument("--reference", help="override the reference path (tests only)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    contract = sub.add_parser("contract", help="freeze / check / acknowledge").add_subparsers(dest="action",
                                                                                           required=True)
    f = contract.add_parser("freeze")
    f.add_argument("--gt-run", required=True)
    f.add_argument("--name", required=True)
    f.add_argument("--supersede")
    f.add_argument("--protocol", default="protocol_v1.toml", help="file name in the config directory")
    c = contract.add_parser("check")
    c.add_argument("--name", required=True)
    c.add_argument("--gt-run")
    a = contract.add_parser("acknowledge")
    a.add_argument("--name", required=True)
    a.add_argument("--file", required=True, help="watched path, relative to the reference")
    a.add_argument("--reason", required=True)

    e = sub.add_parser("eval", help="score one model against a contract")
    e.add_argument("--contract", required=True)
    e.add_argument("--model", required=True, help="registry id")
    e.add_argument("--run", help="our bundle: ground truth and detections")
    e.add_argument("--predictions", help="gtbench.predictions JSONL")
    e.add_argument("--gt-run", help="bundle with the ground truth for --predictions")
    e.add_argument("--allow-drift", action="store_true")
    e.add_argument("--allow-partial", action="store_true")

    r = sub.add_parser("report", help="compare the results of one contract")
    r.add_argument("--contract", required=True)
    r.add_argument("--format", choices=["markdown", "json"], default="markdown")
    r.add_argument("--out", type=Path)

    reg = sub.add_parser("registry", help="model registry").add_subparsers(dest="action", required=True)
    rc = reg.add_parser("check")
    rc.add_argument("--max-age-days", type=int, default=90)
    rc.add_argument("--strict", action="store_true", help=f"exit {EXIT_STALE} when anything is stale")
    rc.add_argument("--today", type=dt.date.fromisoformat)
    return ap


def _contract(args: argparse.Namespace) -> int:
    reference = contracts.reference_path(args.reference)
    if args.action == "acknowledge":
        entry = contracts.acknowledge(args.name, args.file, args.reason, args.config_dir, reference)
        print(f"acknowledged {entry['file']} in contract {args.name} ({entry['date']})")
        return 0
    gt = load_gt(open_bundle(args.gt_run, args.runs_dir)) if args.gt_run else None
    if args.action == "freeze":
        assert gt is not None
        made = contracts.freeze(args.name, gt, args.config_dir, reference, args.protocol, args.supersede)
        print(f"frozen contract {args.name}: {made['frames']['count']} frames, "
              f"classes {', '.join(made['eval_classes'])}, sha {contracts.contract_sha256(made)[:16]}")
        return 0
    contract = contracts.load_contract(args.config_dir, args.name)
    differences = contracts.check(contract, args.config_dir, reference, gt)
    newer = contracts.superseded_by(args.config_dir, args.name)
    if newer:
        print(f"note: superseded by {', '.join(newer)}")
    if not differences:
        print(f"contract {args.name}: no drift" + ("" if gt else " (reference and protocol only; no --gt-run)"))
        return 0
    print(f"contract {args.name}: {len(differences)} difference(s)")
    for d in differences:
        print(f"  {d.item}\n    frozen:  {json.dumps(d.frozen)}\n    current: {json.dumps(d.current)}")
    return 3


def _eval(args: argparse.Namespace) -> int:
    reference = contracts.reference_path(args.reference)
    request = EvalRequest(args.contract, args.model, args.run, args.predictions, args.gt_run, args.allow_drift,
                          args.allow_partial)
    result = run_eval(request, load_registry(args.config_dir / "models.toml"), args.config_dir, args.runs_dir,
                      reference)
    path = write_result(result, args.results_dir, reference)
    scope = result["metrics"]["all"]
    name = "nds_ws" if scope["nds_ws"] is not None else "nds_ws_no_ave"
    print(f"{args.model} on {args.contract}: mAP {scope['mAP']:.4f}, {name} {scope[name]:.4f}, "
          f"flags {result['flags'] or 'none'}\nresult: {path}")
    return 0


def _report(args: argparse.Namespace) -> int:
    report = build_report(args.contract, args.config_dir, args.results_dir,
                          load_registry(args.config_dir / "models.toml"))
    text = (json.dumps(report, indent=1, sort_keys=True) + "\n") if args.format == "json" else to_markdown(report)
    if args.out is None:
        sys.stdout.write(text)
    else:
        contracts.write_text(args.out, text, contracts.reference_path(args.reference))
        print(f"report: {args.out}")
    return 0


def _registry(args: argparse.Namespace) -> int:
    models = load_registry(args.config_dir / "models.toml")
    warnings = staleness(models, args.today or dt.date.today(), args.max_age_days)
    for w in warnings:
        print(f"warning: {w}")
    print(f"registry: {len(models)} model(s), {len(warnings)} warning(s)")
    return EXIT_STALE if warnings and args.strict else 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {"contract": _contract, "eval": _eval, "report": _report, "registry": _registry}
    try:
        return handlers[args.cmd](args)
    except BenchError as e:
        print(f"error: {e}", file=sys.stderr)
        return e.exit_code
    except OSError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
