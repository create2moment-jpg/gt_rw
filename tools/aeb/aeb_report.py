"""AEB SURROGATE report of one or more runs (no server, no GT needed): does an AEB activate on the model's predictions?

    python tools/aeb/aeb_report.py <run id or bundle folder> [...] [--profile default] [--expect none|unknown|activation[:t0-t1]]
                                   [--sidecar expectations.csv] [--gt auto|on|off] [--sequences seq_0001,...]
                                   [--runs-dir artifacts/runs] [--out artifacts/aeb]
                                   [--review [--batch NAME] [--night YYYY-MM-DD] [--recording NAME] [--no-clips]
                                    [--clip-pre 4.0] [--clip-post 1.5] [--clip-fps 10]] [--sanity-clips [all]]

For a known-negative drive (a normal labelling run) use ``--expect none``: every activation is then a false activation and the
report traces it to the responsible prediction (evidence card, triage category, counterfactuals, minimal suppressor, MI hint).
--review also builds a short clip (self-contained HTML player + thumbnail, from the bundle's camera images and detections) of every
event under <out>/clips/<run>/ and upserts the events into the review store <out>/review.sqlite (the AEB tab's Review view; the
morning workflow of features/aeb_simulator.md). A clip that cannot be built is noted and skipped; the report is written either way.
Writes report.json / report.md / events.csv / sequences.csv / report.html to ``<out>/<run>/<profile>_<key8>/``; the run bundle
is never written. Prints one line ``GTDEBUG_AEB_REPORT {json}`` per run. Exit 0 = reports written, 1 = ``--fail-on-false``
and a known-negative sequence activated, 2 = bad input.

The simulator is a surrogate (labelled so in every output), not the production AEB. Stdlib + the backend package; no torch.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(os.path.dirname(HERE))
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(WS, "backend"))

from gtdebug_backend.aeb import clip as CP  # noqa: E402
from gtdebug_backend.aeb import expectations as EX  # noqa: E402
from gtdebug_backend.aeb import params as PM  # noqa: E402
from gtdebug_backend.aeb import report as RP  # noqa: E402
from gtdebug_backend.aeb import review as RV  # noqa: E402
from gtdebug_backend.aeb import review_store as RS  # noqa: E402
from gtdebug_backend.aeb import settings as AS  # noqa: E402
from gtdebug_backend.aeb.render import missed_count  # noqa: E402
from gtdebug_backend.store import Run, Store  # noqa: E402


def open_run(arg: str, runs_dir: str) -> Run:
    if os.path.isfile(os.path.join(arg, "manifest.json")):
        return Run(arg, os.path.basename(os.path.normpath(arg)))
    return Store(runs_dir).get(arg)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="aeb_report", description=(__doc__ or "").split("\n")[0])
    ap.add_argument("runs", nargs="+", help="run ids (folders in --runs-dir) or bundle folders")
    ap.add_argument("--runs-dir", default=os.path.join(WS, "artifacts", "runs"))
    ap.add_argument("--profile", default="default", help="config/aeb/<profile>.toml (default, gated, evaluator_corridor, ...)")
    ap.add_argument("--expect", default="", help="none | unknown | activation | activation:<t0_s>-<t1_s> for every sequence")
    ap.add_argument("--sidecar", default="", help="CSV sequence,expect,t0_s,t1_s,note: per-sequence expectations (win over --expect)")
    ap.add_argument("--campaign-dir", default="", help="folder of campaign rules (default config/aeb/expectations)")
    ap.add_argument("--include-coarse", action="store_true",
                    help="count sequences with a median frame spacing > 0.25 s in the headline false-activation rate (default: a separate row)")
    ap.add_argument("--gt", default="auto", choices=("auto", "on", "off"), help="also run the surrogate on GT boxes (auto = when the run has GT)")
    ap.add_argument("--sequences", default="", help="comma-separated sequence ids (default all)")
    ap.add_argument("--out", default=os.path.join(WS, "artifacts", "aeb"), help="output root (default artifacts/aeb)")
    ap.add_argument("--fail-on-false", action="store_true", help="exit 1 when a known-negative sequence activated")
    rv = ap.add_argument_group("review store and clips (the morning workflow)")
    rv.add_argument("--review", action="store_true", help="build the clips and upsert the events into <out>/review.sqlite")
    rv.add_argument("--batch", default="", help="batch name (default adhoc_<date>)")
    rv.add_argument("--night", default="", help="night / date of the recording batch, YYYY-MM-DD (default today)")
    rv.add_argument("--recording", default="", help="recording name for the table (default the run id; one recording per run)")
    rv.add_argument("--no-clips", action="store_true", help="with --review: events only, no clips")
    rv.add_argument("--clip-pre", type=float, default=4.0, help="seconds before the event start (default 4.0)")
    rv.add_argument("--clip-post", type=float, default=1.5, help="seconds after the event start (default 1.5)")
    rv.add_argument("--clip-fps", type=float, default=10.0, help="frames per second of the clip (default 10)")
    rv.add_argument("--sanity-clips", nargs="?", const="quiet", default="", choices=("quiet", "all"),
                    help="sanity check (opt-in, works without --review): also a clip of every sequence WITHOUT an activation, around its "
                         "closest call (lowest TTC), in <out>/clips/<run>/<key8>_sanity_<seq>/; 'all' = every sequence. Not events: "
                         "never in the review store")
    a = ap.parse_args(argv)
    if a.review and len(a.runs) > 1 and a.recording:
        print("aeb_report: --recording names one recording: use --review with one run", file=sys.stderr)
        return 2
    try:
        profile = PM.load_profile(a.profile)
        params = AS.apply_settings(profile)      # the class groups of the Settings page, as in the AEB tab
        if params != profile:
            print(f"aeb_report: class groups from Settings: {AS.describe_overrides(profile, params)}", file=sys.stderr)
        setting = EX.parse_setting(a.expect)
        rules = EX.load_campaign_rules(a.campaign_dir or None)
        sidecar = EX.load_sidecar(a.sidecar or None)
    except (PM.ParamError, EX.ExpectationError) as e:
        print(f"aeb_report: {e}", file=sys.stderr)
        return 2
    seqs = [s for s in a.sequences.split(",") if s] or None
    rc = 0
    for name in a.runs:
        try:
            run = open_run(name, a.runs_dir)
            from gtdebug_backend.studies.runner import run_signature
            rep = RP.run_report(run, params, run_setting=setting, rules=rules, sidecar=sidecar, gt=a.gt, seqs=seqs,
                                run_signature=run_signature(run),
                                include_coarse=a.include_coarse)
            paths = RP.write_report(rep, a.out, run.path)
        except Exception as e:      # any failure of one run is reported and the next run goes on (exit code 2 at the end)
            print(f"aeb_report: {name}: {type(e).__name__}: {e}", file=sys.stderr)
            rc = 2
            continue
        s = rep["summary"]
        line = {"run": rep["run"]["id"], "profile": params.name, "profile_key8": params.key8(), "report_key8": RP.report_key(rep)[:8], "label": rep["label"],
                "verdicts": s["verdicts"], "events": s["events"], "false_activations": s["known_negative"]["false_activations"],
                "missed": s["missed"]["total"], "missed_judged_s": s["missed"]["judged_s"], "not_testable": s["not_testable"],
                "report": paths["report.md"], "dir": os.path.dirname(paths["report.md"])}
        if a.review:
            day = a.night or time.strftime("%Y-%m-%d")
            try:
                with RS.open_store(os.path.join(a.out, "review.sqlite")) as store:
                    ing = RV.ingest_run(run, params, rep, store, os.path.join(a.out, "clips"), batch=a.batch or f"adhoc_{day}",
                                        night=day, recording=a.recording or rep["run"]["id"], clips=not a.no_clips,
                                        opts=CP.ClipOptions(pre_s=a.clip_pre, post_s=a.clip_post, fps=a.clip_fps))
            except (RS.StoreError, OSError, sqlite3.Error) as e:
                print(f"aeb_report: {name}: review store: {type(e).__name__}: {e}", file=sys.stderr)
                rc = 2
                continue
            line["review"] = ing
            print(f"  review: {ing['events']} event(s), {ing['clips']} clip(s)" + (f", {len(ing['clip_errors'])} clip error(s)" if ing["clip_errors"] else "")
                  + (f", {ing['removed_stale']} stale event(s) removed" if ing["removed_stale"] else "")
                  + (f", {ing['marked_stale']} reviewed event(s) marked stale" if ing["marked_stale"] else "")
                  + (", partial report: exposure kept" if ing["partial"] else ""))
        if a.sanity_clips:
            san = CP.write_sanity_clips(run, params, rep, os.path.join(a.out, "clips"),
                                        CP.ClipOptions(pre_s=a.clip_pre, post_s=a.clip_post, fps=a.clip_fps), every=a.sanity_clips == "all")
            line["sanity_clips"] = san
            for c in san["clips"]:
                print(f"  sanity clip {c['seq']} ({c['why']}): {c['clip']}")
            for e in san["errors"]:
                print(f"  sanity clip {e['seq']}: not built: {e['error']}", file=sys.stderr)
        print(f"AEB surrogate report {line['run']}: verdicts {s['verdicts']}, {s['events']} activation(s), missed {missed_count(s['missed'])} -> {line['dir']}")
        for q in rep["sequences"]:
            if q["verdict"]["verdict"] == "NOT_TESTABLE":
                print(f"  NOT TESTABLE {q['seq']}: {q['verdict']['detail']}")
        print("GTDEBUG_AEB_REPORT " + json.dumps(line), flush=True)
        if a.fail_on_false and (s["known_negative"]["false_activations"] or s["unexpected_activations"]):
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
