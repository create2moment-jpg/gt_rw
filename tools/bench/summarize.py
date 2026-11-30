"""Print the result JSONs of tools/bench/results as Markdown tables (used for docs/research/scale_benchmark.md).

    python -I -B tools/bench/summarize.py [results_dir]
"""
from __future__ import annotations

import glob
import json
import os
import sys
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(path: str) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _top_stages(st: dict | None, n: int = 3) -> str:
    if not st:
        return ""
    return ", ".join(f"{k} {v:.0f}" for k, v in list(st.items())[:n])


def b1(d: dict) -> None:
    print(f"\n### B1 frame switching ({d['tag']})\n")
    print("| run | frames | pass | switch p50 / p95 / max ms | slowest route p95 (stages, mean ms) | MB | RSS peak MB | guard | errors |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in d["runs"]:
        for name, p in r.get("passes", {}).items():
            routes = p["routes"]
            worst = max(routes.items(), key=lambda kv: kv[1].get("p95") or 0) if routes else ("", {})
            sw = p["switch_ms"]
            print(f"| {r['run']} | {r.get('frames')} | {name} | {sw['p50']} / {sw['p95']} / {sw['max']} | "
                  f"{worst[0]} {worst[1].get('p95')} ({_top_stages(worst[1].get('stages_mean_ms'))}) | {p['mb']} | "
                  f"{p['rss_peak_mb']} | {p['guard'].get('level')} | {p['error_count']} |")
    for r in d["runs"]:
        print(f"\nroutes of {r['run']} (cold / restart_tier p95 ms; mean stages cold):\n")
        print("| route | cold p50 | cold p95 | warm p95 | restart p95 | cold stages (mean ms) |")
        print("|---|---|---|---|---|---|")
        ps = r.get("passes", {})
        for k, v in ps.get("cold", {}).get("routes", {}).items():
            w = ps.get("warm", {}).get("routes", {}).get(k, {})
            t = ps.get("restart_tier", {}).get("routes", {}).get(k, {})
            print(f"| {k} | {v['p50']} | {v['p95']} | {w.get('p95')} | {t.get('p95')} | {_top_stages(v.get('stages_mean_ms'), 4)} |")


def b2(d: dict) -> None:
    print(f"\n### B2 sequence-wide operations ({d['tag']})\n")
    for r in d["runs"]:
        print(f"\n{r['run']}: {r['frames']} frames, {r['sequences']} sequences\n")
        cfgs = list(r["configs"])
        print("| op | " + " | ".join(f"{c} s" for c in cfgs) + " | RSS MB (" + cfgs[0] + ") | top stages (" + cfgs[0] + ", ms) |")
        print("|---|" + "---|" * (len(cfgs) + 2))
        ops = [k for k in r["configs"][cfgs[0]] if not k.startswith("_")]
        for op in ops:
            cells = []
            for c in cfgs:
                x = r["configs"][c].get(op)
                if not x:
                    cells.append("-")
                    continue
                bad = [s for s in x.get("status", {}) if int(s) >= 400]
                cells.append(f"{x['wall_ms'] / 1000:.2f}" + (f" (HTTP {','.join(bad)})" if bad else ""))
            x0 = r["configs"][cfgs[0]][op]
            print(f"| {op} | " + " | ".join(cells) + f" | {x0.get('rss_peak_mb')} | {_top_stages(x0.get('stages_ms'))} |")
        for c in cfgs:
            s = r["configs"][c].get("studies", {}).get("slowest_studies")
            if s:
                print(f"\nslowest studies ({c}): " + ", ".join(f"{x['id']} {x['ms'] / 1000:.1f} s" for x in s))
        if r.get("trainprobe_step_summary"):
            t = r["trainprobe_step_summary"]
            print(f"\ntrainprobe step_summary: {t.get('wall_ms')} ms, RSS {t.get('child_rss_peak_mb')} MB, stages {t.get('stages_ms')}")


def b3(d: dict) -> None:
    print(f"\n### B3 evidence store ({d['tag']})\n")
    print("| run | workers | materialise s | SQLite MB | RSS MB | rows (object / prediction / eval) |")
    print("|---|---|---|---|---|---|")
    for x in d["datasets"]:
        t = x.get("tables") or {}
        rows = " / ".join(str(t.get(k, "?")) for k in ("object_state", "prediction", "evaluation_record")) if isinstance(t, dict) else ""
        print(f"| {x['run']} | {x['workers']} | {x['materialize_s']} | {round((x['db_bytes'] or 0) / 2**20, 1)} | "
              f"{x['rss_peak_mb']} | {rows} |")
    for x in d["datasets"]:
        q = x.get("queries")
        if not q or "steps" not in q:
            continue
        print(f"\nscale-up of {x['dataset_version']}:\n")
        print("| factor | frames | objects | SQLite MB | example query p50 / p95 / max ms | slowest query | cohort-eval p50 / p95 / max ms |")
        print("|---|---|---|---|---|---|---|")
        for s in q["steps"]:
            slow = max(s["queries"].items(), key=lambda kv: kv[1]["ms"])
            qd, cd = s["query_ms"], s["cohort_eval_ms"]
            print(f"| {s['factor']} | {s['rows']['frame_state']} | {s['rows']['object_state']} | "
                  f"{s['db_bytes'] / 2**20:.0f} | {qd['p50']} / {qd['p95']} / {qd['max']} | {slow[0]} {slow[1]['ms']} | "
                  f"{cd['p50']} / {cd['p95']} / {cd['max']} |")


def b4(d: dict) -> None:
    print(f"\n### B4 run listing ({d['tag']}, manifest {d['manifest_bytes']} B)\n")
    print("| runs | startup s | /api/runs cold ms | warm p50 ms | resources/status ms | RSS MB |")
    print("|---|---|---|---|---|---|")
    for x in d["counts"]:
        print(f"| {x['runs']} | {x['startup_s']} | {x['api_runs_cold_ms']} | {x['api_runs_warm_ms']['p50']} | "
              f"{x['resources_status_ms']} | {x['rss_mb']} |")


def main() -> int:
    rd = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results")
    for p in sorted(glob.glob(os.path.join(rd, "b*.json"))):
        d = _load(p)
        fn = {"b1": b1, "b2": b2, "b3": b3, "b4": b4}.get(d.get("scenario", ""))
        if fn:
            print(f"\n<!-- {os.path.basename(p)} -->")
            fn(d)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
