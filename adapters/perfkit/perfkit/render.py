"""Rendering a summary: Markdown, one self-contained HTML page (inline CSS and SVG, no script, no external URL) and
the short console lines printed at the end of a run."""
from __future__ import annotations

import html
from collections.abc import Mapping
from typing import Any

PALETTE = ("#2a6fb0", "#c9742a", "#3a8f5c", "#8a5fb5", "#b5445a", "#7a7a7a", "#b59a2a", "#2a9a9a", "#a05a2a",
           "#5a6fa0", "#999")


def _fmt_ms(v: float | None) -> str:
    if v is None:
        return "n/a"
    return f"{v / 1000:.1f} s" if v >= 10_000 else f"{v:.1f} ms"


def _fmt_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} GB"


def verdict_line(s: Mapping[str, Any]) -> str:
    v = s.get("verdict") or {}
    if v.get("class") == "balanced":
        return "balanced: no single stage dominates (" + v.get("detail", "") + ")"
    runners = ", ".join(f"{r['class']} {r['share']:.0%}" for r in v.get("runners_up") or [])
    return (f"{v.get('class')} ({v.get('share', 0):.0%} of steady-state time, confidence {v.get('confidence')})"
            + (f"; also {runners}" if runners else ""))


def console_lines(s: Mapping[str, Any], n: int = 8) -> list[str]:
    """Up to ``n`` short lines: verdict, time breakdown, closure and the top bottlenecks with their file:function."""
    v = s.get("verdict") or {}
    cl = s.get("closure") or {}
    shares = v.get("shares") or {}
    lines = [f"perf {s.get('mode')}: {s.get('frames')} forward(s), {_fmt_ms(s.get('wall_ms'))} wall"
             + (f", {s['fps']:.2f} fwd/s" if s.get("fps") else "") + f"; verdict: {verdict_line(s)}"]
    if shares:
        lines.append("  steady-state split: " + ", ".join(f"{k} {x:.0%}" for k, x in sorted(shares.items(),
                                                                                             key=lambda kv: -kv[1])))
    lines.append(f"  closure: {cl.get('pct')}% of the wall time is attributed" if cl.get("pct") is not None
                 else "  closure: n/a (run did not finish)")
    for i, a in enumerate(s.get("actions") or []):
        if len(lines) >= n:
            break
        lines.append(f"  {i + 1}. {a['name']} {a['share']:.0%} ({_fmt_ms(a['ms'])}): {a['where']}")
    return lines[:n]


def _rows_stages(s: Mapping[str, Any]) -> list[list[str]]:
    rows = []
    for name, st in sorted((s.get("stages") or {}).items(), key=lambda kv: -kv[1]["steady_ms"]):
        rows.append([name, f"{st['mean_ms']:.2f}", f"{st['p50_ms']:.2f}", f"{st['p95_ms']:.2f}",
                     f"{st['share']:.1%}", _fmt_ms(st["total_ms"])])
    return rows


def _rows_phases(s: Mapping[str, Any]) -> list[list[str]]:
    return [[p["name"], str(p["n"]), _fmt_ms(p["ms"]), f"{p.get('wall_share', 0):.1%}"] for p in s.get("phases") or []]


def _rows_actions(s: Mapping[str, Any]) -> list[list[str]]:
    return [[str(i + 1), a["name"], f"{a['share']:.1%}", f"{a['headroom_x']}x" if a.get("headroom_x") else "",
             a["where"], a["hint"]] for i, a in enumerate(s.get("actions") or [])]


T_STAGES = ["stage", "mean ms", "p50 ms", "p95 ms", "share (steady)", "total"]
T_PHASES = ["phase", "n", "time", "share of wall"]
T_ACTIONS = ["#", "item", "share of wall", "headroom", "where to optimise", "why / what"]


def _facts(s: Mapping[str, Any]) -> list[tuple[str, str]]:
    io, cl, ov = s.get("io") or {}, s.get("closure") or {}, s.get("overhead") or {}
    env = s.get("env") or {}
    facts = [("mode", f"{s.get('mode')} (set by {s.get('origin')})"), ("forwards", f"{s.get('frames')} ({s.get('slots')} frames)"),
             ("warm-up skipped", str(s.get("warmup"))), ("wall time", _fmt_ms(s.get("wall_ms"))),
             ("closure", f"{cl.get('pct')} %" if cl.get("pct") is not None else "n/a"),
             ("bundle writes", f"{io.get('files', 0)} files, {_fmt_bytes(io.get('bytes', 0))}, {_fmt_ms(io.get('ms'))}, "
                               f"{io.get('retries', 0)} replace retries"),
             ("profiler overhead", f"{_fmt_ms(ov.get('total_ms'))}" + (f" ({ov['share']:.2%} of wall)" if ov.get("share") is not None else ""))]
    if s.get("inject"):
        facts.append(("fault injection", f"{s['inject']} (a test run, not a real bottleneck)"))
    facts += [(str(k), str(v)) for k, v in env.items()]
    return facts


def _md_table(head: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(c.replace("|", "\\|") for c in r) + " |" for r in rows]
    return "\n".join(out)


def render_md(s: Mapping[str, Any]) -> str:
    parts = [f"# Performance report: {s.get('run_id')}", "", f"**Verdict:** {verdict_line(s)}", ""]
    if (s.get("verdict") or {}).get("detail"):
        parts += [str(s["verdict"]["detail"]), ""]
    parts += ["## Where to optimise (biggest items by share of wall time)", "",
              _md_table(T_ACTIONS, _rows_actions(s)), "", "## Per-forward stages (steady state)", "",
              _md_table(T_STAGES, _rows_stages(s)), "", "## Setup and generator phases", "",
              _md_table(T_PHASES, _rows_phases(s)), ""]
    if s.get("parts"):
        parts += ["## Parts", "", _md_table(["part", "state", "forwards", "wall", "fwd/s"],
                  [[str(p.get("part")), str(p.get("state")), str(p.get("frames")), _fmt_ms(p.get("wall_ms")),
                    f"{p['fps']:.2f}" if p.get("fps") else ""] for p in s["parts"]]), ""]
    if s.get("counters"):
        parts += ["## Counters", "", _md_table(["counter", "value"], [[k, f"{v:g}"] for k, v in s["counters"].items()]), ""]
    parts += ["## Run facts", "", _md_table(["", ""], [[k, v] for k, v in _facts(s)]), ""]
    srcs = s.get("sources") or {}
    if srcs:
        parts += ["## Measurement sources not collected", "",
                  *[f"- {k}: {v.get('reason')}" for k, v in srcs.items() if not v.get("available")], ""]
    if s.get("notes"):
        parts += ["## Notes", "", *[f"- {n}" for n in s["notes"]], ""]
    return "\n".join(parts)


CSS = ("body{font:14px/1.45 system-ui,Segoe UI,sans-serif;margin:24px auto;max-width:1100px;color:#222;padding:0 12px}"
       "h1{font-size:20px}h2{font-size:16px;margin-top:26px;border-bottom:1px solid #ddd;padding-bottom:3px}"
       "table{border-collapse:collapse;width:100%;margin:8px 0}th,td{border:1px solid #ddd;padding:3px 7px;"
       "text-align:left;vertical-align:top}th{background:#f3f3f3}.v{background:#fff6e0;border:1px solid #e6c97a;"
       "padding:8px 12px;border-radius:4px}.mut{color:#666}code{font-size:12px}")


def _svg_bar(s: Mapping[str, Any]) -> str:
    stages = sorted(((n, st["steady_ms"]) for n, st in (s.get("stages") or {}).items() if st["steady_ms"] > 0),
                    key=lambda kv: -kv[1])
    total = sum(v for _n, v in stages)
    if total <= 0:
        return ""
    w, x, cells, legend = 1000.0, 0.0, [], []
    for i, (n, v) in enumerate(stages):
        col = PALETTE[i % len(PALETTE)]
        wd = w * v / total
        cells.append(f'<rect x="{x:.1f}" y="0" width="{wd:.1f}" height="26" fill="{col}"><title>{html.escape(n)}: '
                     f'{v / total:.1%}</title></rect>')
        legend.append(f'<span style="color:{col}">&#9632;</span> {html.escape(n)} {v / total:.0%}')
        x += wd
    return ('<svg viewBox="0 0 1000 26" width="100%" height="26" role="img" aria-label="stage shares">'
            + "".join(cells) + "</svg><p class=\"mut\">" + " &nbsp; ".join(legend) + "</p>")


def _html_table(head: list[str], rows: list[list[str]]) -> str:
    th = "".join(f"<th>{html.escape(h)}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><tr>{th}</tr>{body}</table>"


def render_html(s: Mapping[str, Any]) -> str:
    """Self-contained page: inline CSS and SVG only, every value escaped, no script, no link, no external URL."""
    e = html.escape
    v = s.get("verdict") or {}
    parts = [f"<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><title>Performance report: "
             f"{e(str(s.get('run_id')))}</title><style>{CSS}</style></head><body>",
             f"<h1>Performance report: {e(str(s.get('run_id')))}</h1>",
             f"<div class=\"v\"><b>Verdict:</b> {e(verdict_line(s))}" + (f"<br>{e(str(v['detail']))}" if v.get("detail") else "")
             + "</div>", "<h2>Where the steady-state time goes</h2>", _svg_bar(s),
             "<h2>Where to optimise (biggest items by share of wall time)</h2>", _html_table(T_ACTIONS, _rows_actions(s)),
             "<h2>Per-forward stages (steady state)</h2>", _html_table(T_STAGES, _rows_stages(s)),
             "<h2>Setup and generator phases</h2>", _html_table(T_PHASES, _rows_phases(s))]
    if s.get("parts"):
        parts += ["<h2>Parts</h2>", _html_table(["part", "state", "forwards", "wall", "fwd/s"],
                  [[str(p.get("part")), str(p.get("state")), str(p.get("frames")), _fmt_ms(p.get("wall_ms")),
                    f"{p['fps']:.2f}" if p.get("fps") else ""] for p in s["parts"]])]
    if s.get("counters"):
        parts += ["<h2>Counters</h2>", _html_table(["counter", "value"], [[k, f"{x:g}"] for k, x in s["counters"].items()])]
    parts += ["<h2>Run facts</h2>", _html_table(["", ""], [[k, x] for k, x in _facts(s)])]
    srcs = [f"{k}: {x.get('reason')}" for k, x in (s.get("sources") or {}).items() if not x.get("available")]
    if srcs:
        parts += ["<h2>Measurement sources not collected</h2><ul>" + "".join(f"<li>{e(x)}</li>" for x in srcs) + "</ul>"]
    if s.get("notes"):
        parts += ["<h2>Notes</h2><ul>" + "".join(f"<li>{e(str(n))}</li>" for n in s["notes"]) + "</ul>"]
    parts.append("</body></html>")
    return "".join(parts)
