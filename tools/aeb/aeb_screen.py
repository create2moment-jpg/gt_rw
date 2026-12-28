"""AEB SURROGATE screening over many runs (no server, no GT needed): how often does an AEB activate on the model's predictions?

    python tools/aeb/aeb_screen.py <run id or bundle folder> [...] [--folder <dir of runs>] [--profile default]
                                   [--expect none|unknown|...] [--sidecar f.csv] [--gt auto|on|off] [--runs-dir artifacts/runs]
                                   [--out artifacts/aeb] [--name screen] [--fail-on-false]

Every run (a folder with manifest.json) is simulated like ``aeb_report.py`` does; the result is one aggregate: hours and km,
activations by stage, the false-activation rate per hour and per km of the known-negative sequences (``--expect none`` for a
normal labelling drive) with a Poisson interval (rule of three at zero), counts by triage category / class / birth slot /
sector / range / minimal suppressor / MI hint, and the review queue (full brake first, then the lowest TTC).
Writes screen.json / screen.md / screen.html / review_queue.csv / review_session.json (a workbench session: open it in the
Sessions tab) to ``<out>/_screen/<name>_<key8>/``; the run bundles are only read and never written to. Prints the line
``GTDEBUG_AEB_SCREEN {json}``. Exit 0 = done, 1 = ``--fail-on-false`` and a known-negative sequence activated, 2 = bad input.

The simulator is a surrogate (labelled so in every output), not the production AEB. Stdlib + the backend package; no torch.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(os.path.dirname(HERE))
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(WS, "backend"))

from gtdebug_backend.aeb import expectations as EX  # noqa: E402
from gtdebug_backend.aeb import params as PM  # noqa: E402
from gtdebug_backend.aeb import report as RP  # noqa: E402
from gtdebug_backend.aeb import screen as SC  # noqa: E402
from gtdebug_backend.aeb import settings as AS  # noqa: E402
from gtdebug_backend.aeb.render import missed_count  # noqa: E402
from gtdebug_backend.store import Run, Store  # noqa: E402

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def open_run(arg: str, runs_dir: str) -> Run:
    if os.path.isfile(os.path.join(arg, "manifest.json")):
        return Run(arg, os.path.basename(os.path.normpath(arg)))
    return Store(runs_dir).get(arg)


def folder_runs(folder: str) -> list[str]:
    """The bundles in ``folder`` (its sub-folders with a manifest.json, sorted; the folder itself when it is a bundle)."""
    if os.path.isfile(os.path.join(folder, "manifest.json")):
        return [folder]
    return [os.path.join(folder, n) for n in sorted(os.listdir(folder))
            if os.path.isfile(os.path.join(folder, n, "manifest.json"))]


def _inside(path: str, root: str) -> bool:
    a, b = os.path.realpath(path), os.path.realpath(root)
    try:
        return os.path.commonpath([a, b]) == b
    except ValueError:
        return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="aeb_screen", description=(__doc__ or "").split("\n")[0])
    ap.add_argument("runs", nargs="*", help="run ids (folders in --runs-dir) or bundle folders")
    ap.add_argument("--folder", action="append", default=[], help="a folder whose sub-folders are runs (repeatable)")
    ap.add_argument("--runs-dir", default=os.path.join(WS, "artifacts", "runs"))
    ap.add_argument("--profile", default="default", help="config/aeb/<profile>.toml")
    ap.add_argument("--expect", default="", help="none | unknown | activation[:t0-t1] for every sequence (none = known-negative)")
    ap.add_argument("--sidecar", default="", help="CSV sequence,expect,t0_s,t1_s,note (sequence ids; wins over --expect)")
    ap.add_argument("--campaign-dir", default="", help="folder of campaign rules (default config/aeb/expectations)")
    ap.add_argument("--gt", default="auto", choices=("auto", "on", "off"))
    ap.add_argument("--include-coarse", action="store_true",
                    help="count sequences with a median frame spacing > 0.25 s in the headline false-activation rate (default: a separate row)")
    ap.add_argument("--out", default=os.path.join(WS, "artifacts", "aeb"), help="output root (default artifacts/aeb)")
    ap.add_argument("--name", default="screen", help="name of the output folder <out>/_screen/<name>_<key8>")
    ap.add_argument("--fail-on-false", action="store_true", help="exit 1 when a known-negative sequence activated")
    a = ap.parse_args(argv)
    try:
        profile = PM.load_profile(a.profile)
        params = AS.apply_settings(profile)      # the class groups of the Settings page, as in the AEB tab
        if params != profile:
            print(f"aeb_screen: class groups from Settings: {AS.describe_overrides(profile, params)}", file=sys.stderr)
        setting = EX.parse_setting(a.expect)
        rules = EX.load_campaign_rules(a.campaign_dir or None)
        sidecar = EX.load_sidecar(a.sidecar or None)
        if not NAME_RE.match(a.name):
            raise ValueError(f"--name {a.name!r}: use letters, digits, _ . - (max 64)")
        names = list(a.runs)
        for f in a.folder:
            if not os.path.isdir(f):
                raise ValueError(f"--folder {f!r} is not a folder")
            names += folder_runs(f)
        if not names:
            raise ValueError("no runs: give run ids / bundle folders or --folder <dir>")
    except (PM.ParamError, EX.ExpectationError, ValueError, OSError) as e:
        print(f"aeb_screen: {e}", file=sys.stderr)
        return 2
    from gtdebug_backend.studies.runner import run_signature
    reports: list[dict] = []
    errors: list[dict] = []
    paths: list[str] = []
    for name in dict.fromkeys(names):
        try:
            run = open_run(name, a.runs_dir)
            paths.append(run.path)
            reports.append(RP.run_report(run, params, run_setting=setting, rules=rules, sidecar=sidecar, gt=a.gt,
                                         run_signature=run_signature(run),
                                         include_coarse=a.include_coarse))
        except Exception as e:      # any failure of one run is recorded in the aggregate; the next run goes on
            errors.append({"run": name, "error": f"{type(e).__name__}: {e}"})
            print(f"aeb_screen: {name}: {type(e).__name__}: {e}", file=sys.stderr)
    if not reports:
        print("aeb_screen: no run could be simulated", file=sys.stderr)
        return 2
    doc = SC.screen_document(reports, errors, profile={"name": params.name, "key8": params.key8(),
                                                      "description": params.description, "label": params.label()},
                             expect=a.expect, include_coarse=a.include_coarse)
    dest = os.path.abspath(os.path.join(a.out, "_screen", f"{a.name}_{doc['key'][:8]}"))
    for p in paths:
        if _inside(dest, p):
            print(f"aeb_screen: refusing to write into the run bundle {p}", file=sys.stderr)
            return 2
    os.makedirs(dest, exist_ok=True)
    for fname, data in SC.screen_files(doc, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())).items():
        tmp = os.path.join(dest, fname + ".tmp")
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, os.path.join(dest, fname))
    s = doc["summary"]
    kn = s["known_negative"]
    line = {"runs": len(reports), "failed_runs": len(errors), "profile": params.name, "label": doc["label"],
            "events": s["events"], "false_activations": kn["false_activations"], "missed": s["missed"]["total"], "missed_judged_s": s["missed"]["judged_s"],
            "not_testable": s["not_testable"], "per_hour": kn["per_hour"],
            "per_km": kn["per_km"], "queue": doc["queue_total"], "dir": dest}
    print(f"AEB surrogate screening: {len(reports)} run(s), {s['hours']} h, {s['km']} km, {s['events']} activation(s), "
          f"{kn['false_activations']} false on known-negative, missed {missed_count(s['missed'])}, {s['not_testable']} sequence(s) not testable; review queue {doc['queue_total']} -> {dest}")
    print("GTDEBUG_AEB_SCREEN " + json.dumps(line), flush=True)
    return 1 if a.fail_on_false and (kn["false_activations"] or s["unexpected_activations"]) else 0


if __name__ == "__main__":
    sys.exit(main())
