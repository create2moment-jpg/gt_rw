"""Bench result -> ``bench.md`` and a self-contained ``bench.html`` (inline CSS and SVG, no script, no external URL;
the links to the cells' reports are relative paths)."""
from __future__ import annotations

import html
from collections.abc import Mapping, Sequence
from typing import Any

from .bench import NOISY_SPREAD_PCT, STAGE_ORDER, label
from .render import CSS, PALETTE

CAVEATS = (
    "Batching amortises the per-frame forward time (ms/frame falls) but one sample waits for the whole forward "
    "(ms/forward grows): pick by what the use needs, throughput or latency.",
    "Each batch slot is one sequence stream: with fewer sequences than the batch size some slots hold no kept frame "
    "(fill below 100%), the model still runs them, and ms/frame looks worse. Fill below 100% is normal (partly filled "
    "last wave, short recordings, tails); only a cell with fewer sequences than its batch, with fewer than 5 steady "
    "forwards, or with a failed repeat is shown but never recommended. Frames are per sequence: a run "
    "processes sequences x max_frames frames.",
    "Reading frames that are not kept (tails beyond max_frames, other recordings) is the capture's `skip` stage: it is "
    "left out of fps, ms/frame and the stage tables (\"fps incl. skip\" keeps it). A capture without that stage charges it "
    "to `data`, which makes small batches look slower; such runs get an outlier note.",
    "With data workers, ms/forward is the steady interval between results (the loader works ahead), not the latency of "
    "one isolated request.",
    "Numbers are host-side wall time of the capture's own loop (profile L0), steady state only: the warm-up forwards "
    "and the setup phases (model build, checkpoint load) are left out.",
    "Remote data, other jobs on the GPU or the disk, and a cold cache change the result: compare cells of one bench "
    "run only, and rerun a noisy cell.",
    "Workers help only while the data wait is a visible share of the cost per frame.",
)


def _f(v: float | None, nd: int = 1) -> str:
    return "n/a" if v is None else f"{v:.{nd}f}"


def _med(cell: Mapping[str, Any], key: str) -> float | None:
    s = (cell.get("agg") or {}).get(key)
    return s["median"] if s else None


def _spread(cell: Mapping[str, Any]) -> str:
    s = (cell.get("agg") or {}).get("fps")
    if not s:
        return ""
    return "1 run" if s["spread_pct"] is None else f"{s['spread_pct']:.0f}%" + (" !" if s["spread_pct"] > NOISY_SPREAD_PCT else "")


def _status(cell: Mapping[str, Any]) -> str:
    st = str(cell.get("status"))
    if st == "skipped":
        return f"skipped: {cell.get('reason')}"
    if st == "failed":
        errs = [str(r.get("error")) for r in cell.get("repeats") or [] if r.get("error")]
        return "failed: " + (errs[0] if errs else "no repeat worked")
    ok = sum(1 for r in cell.get("repeats") or [] if r.get("status") == "ok")
    return st if st == "ok" else f"{st} ({ok}/{len(cell.get('repeats') or [])} repeats)"


def _stage_names(cells: Sequence[Mapping[str, Any]]) -> list[str]:
    seen = {n for c in cells for n in (c.get("agg") or {}).get("stages", {})}
    return [n for n in STAGE_ORDER if n in seen] + sorted(seen - set(STAGE_ORDER))


def _links(cell: Mapping[str, Any]) -> list[tuple[str, str]]:
    return [(f"r{r['rep']}", str(r["report"])) for r in cell.get("repeats") or [] if r.get("report")]


T_MAIN = ["cell", "profile", "status", "fill (best possible)", "not kept", "steady fwds", "fps excl. skip", "fps incl. skip",
          "ms/frame", "ms/forward", "reading not-kept ms/frame", "forward share", "verdict", "closure %", "fps spread"]


def _main_rows(cells: Sequence[Mapping[str, Any]]) -> list[list[str]]:
    rows = []
    for c in cells:
        a = c.get("agg") or {}
        fs = a.get("forward_share")
        fill = _med(c, "fill")
        flag = " (not recommended)" if c.get("flags") and a.get("fps") else ""
        rows.append([f"{label(c)}, {c['level']}", str(c["profile"]), _status(c) + flag,
                     "" if fill is None else f"{fill:.0%}" + (f" ({a['fill_achievable']:.0%})" if a.get("fill_achievable") else ""),
                     "" if "not_kept" not in a else f"{a['not_kept']:g}", str(a.get("steady_forwards", "")), _f(_med(c, "fps"), 2),
                     _f(_med(c, "fps_incl_skip"), 2),
                     _f(_med(c, "ms_per_frame")), _f(_med(c, "ms_per_forward")),
                     _f(_med(c, "skip_ms_per_frame")) if a.get("has_skip") else "n/a (no skip stage)",
                     "" if not fs else f"{fs['median']:.0%}", str(a.get("verdict", "")),
                     _f(_med(c, "closure_pct")), _spread(c)])
    return rows


def _delay_rows(cells: Sequence[Mapping[str, Any]], names: Sequence[str], key: str = "stages") -> list[list[str]]:
    """Stage ms per frame (key ``stages``, the amortised cost) or per forward (``stages_per_forward``, the latency view)."""
    rows = []
    for c in cells:
        st = (c.get("agg") or {}).get(key)
        if not st:
            continue
        rows.append([f"{label(c)}, {c['level']}", *[_f(st.get(n), 2) for n in names], _f(sum(st.values()), 2)])
    return rows


def _rec_lines(rec: Mapping[str, Any]) -> list[str]:
    lines: list[str] = []
    for r in rec.get("levels") or []:
        b, lt, sg = r["best_throughput"], r["best_latency"], r["suggested"]
        lines += [f"Level {r['level']}:",
                  f"- best throughput: **{b['label']}**, {b['fps']:.2f} fps ({b['ms_per_frame']:.1f} ms/frame)",
                  f"- best latency: **{lt['label']}**, {lt['ms_per_forward']:.1f} ms per forward",
                  f"- suggested: **{sg['label']}** ({sg['fps']:.2f} fps, {sg['ms_per_forward']:.1f} ms/forward)"]
        lines += [f"- note: {n}" for n in r["notes"]]
    lines += [f"- note: {n}" for n in rec.get("notes") or []]
    return lines


T_COST = "Cost per frame (amortised): ms per stage per frame, the last column is their sum"
T_LAT = "Time per forward (latency view): ms per stage per forward, the last column is their sum"


def _env_line(res: Mapping[str, Any]) -> str:
    env = res.get("env") or {}
    keys = ("git_commit", "gpu", "torch", "cpu_count", "python", "platform", "device")
    return ", ".join(f"{k} {env[k]}" for k in keys if env.get(k) not in (None, ""))


def _settings_line(res: Mapping[str, Any]) -> str:
    s = res.get("settings") or {}
    return ", ".join(f"{k} {s[k]}" for k in ("config", "checkpoint", "sequences", "max_frames", "warmup", "repeats",
                                               "timeout_s", "device", "extra_args") if s.get(k) not in (None, "", []))


def _md_table(head: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(c.replace("|", "\\|") for c in r) + " |" for r in rows]
    return "\n".join(out)


def render_md(res: Mapping[str, Any]) -> str:
    cells = res.get("cells") or []
    names = _stage_names(cells)
    parts = [f"# Capture bench: {res.get('tag')}", "", f"- environment: {_env_line(res)}",
             f"- settings: {_settings_line(res)}", "", "## Recommendation", "",
             *_rec_lines(res.get("recommendation") or {}), "", "## Results (medians over the repeats, steady state)", "",
             _md_table(T_MAIN, _main_rows(cells)), ""]
    if names:
        parts += [f"## {T_COST}", "", _md_table(["cell", *names, "sum"], _delay_rows(cells, names)), "",
                  f"## {T_LAT}", "", _md_table(["cell", *names, "sum"], _delay_rows(cells, names, "stages_per_forward")), ""]
    notes = [f"- {label(c)}, {c['level']}: {n}" for c in cells for n in c.get("notes") or []]
    if notes:
        parts += ["## Notes on cells", "", *notes, ""]
    ovh = res.get("profile_overhead") or []
    if ovh:
        parts += ["## Profiling cost (process time with the profile against off)", "",
                  _md_table(["cell", "off s", "profiled s", "overhead"],
                            [[f"{o['label']}, {o['level']}", _f(o["off_s"], 2), _f(o["profiled_s"], 2),
                              "n/a" if o["overhead_pct"] is None else f"{o['overhead_pct']:+.1f}%"] for o in ovh]), ""]
    links = [(c, _links(c)) for c in cells if _links(c)]
    if links:
        parts += ["## Reports", "", *[f"- {label(c)}, {c['level']}, {c['profile']}: "
                                      + ", ".join(f"[{n}]({p})" for n, p in ls) for c, ls in links], ""]
    parts += ["## Caveats", "", *[f"- {c}" for c in CAVEATS], ""]
    return "\n".join(parts)


def _html_table(head: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    th = "".join(f"<th>{html.escape(h)}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><tr>{th}</tr>{body}</table>"


def _svg_delay(cells: Sequence[Mapping[str, Any]], names: Sequence[str]) -> str:
    """One horizontal stacked bar per cell: ms per frame by stage, on one common scale."""
    rows = [c for c in cells if (c.get("agg") or {}).get("stages")]
    if not rows:
        return ""
    top = max(sum(c["agg"]["stages"].values()) for c in rows) or 1.0
    bar_w, row_h, left = 640.0, 22, 190
    h = row_h * len(rows) + 6
    out = [f'<svg viewBox="0 0 {left + int(bar_w) + 90} {h}" width="100%" role="img" aria-label="cost per frame by stage">']
    for i, c in enumerate(rows):
        y = i * row_h + 3
        out.append(f'<text x="0" y="{y + 14}" font-size="12">{html.escape(label(c) + ", " + str(c["level"]))}</text>')
        x = float(left)
        for n in names:
            v = c["agg"]["stages"].get(n, 0.0)
            if v <= 0:
                continue
            wd = bar_w * v / top
            col = PALETTE[names.index(n) % len(PALETTE)]
            out.append(f'<rect x="{x:.1f}" y="{y}" width="{wd:.1f}" height="{row_h - 6}" fill="{col}">'
                       f'<title>{html.escape(n)}: {v:.2f} ms/frame</title></rect>')
            x += wd
        out.append(f'<text x="{x + 5:.1f}" y="{y + 14}" font-size="12">{sum(c["agg"]["stages"].values()):.1f} ms</text>')
    out.append("</svg>")
    legend = " &nbsp; ".join(f'<span style="color:{PALETTE[i % len(PALETTE)]}">&#9632;</span> {html.escape(n)}'
                             for i, n in enumerate(names))
    return "".join(out) + f'<p class="mut">{legend}</p>'


def render_html(res: Mapping[str, Any]) -> str:
    """Self-contained page: inline CSS and SVG only, every value escaped, no script, no external URL."""
    e = html.escape
    cells = res.get("cells") or []
    names = _stage_names(cells)
    rec_items = "".join(f"<li>{e(x[2:])}</li>" if x.startswith("- ") else f"<li><b>{e(x)}</b></li>"
                        for x in _rec_lines(res.get("recommendation") or {}))
    rec_items = rec_items.replace("**", "")
    parts = [f"<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><title>Capture bench: {e(str(res.get('tag')))}"
             f"</title><style>{CSS}</style></head><body>", f"<h1>Capture bench: {e(str(res.get('tag')))}</h1>",
             f"<p class=\"mut\">{e(_env_line(res))}<br>{e(_settings_line(res))}</p>",
             f"<h2>Recommendation</h2><div class=\"v\"><ul>{rec_items}</ul></div>",
             "<h2>Results (medians over the repeats, steady state)</h2>", _html_table(T_MAIN, _main_rows(cells))]
    if names:
        parts += [f"<h2>{e(T_COST)}</h2>", _svg_delay(cells, names),
                  _html_table(["cell", *names, "sum"], _delay_rows(cells, names)), f"<h2>{e(T_LAT)}</h2>",
                  _html_table(["cell", *names, "sum"], _delay_rows(cells, names, "stages_per_forward"))]
    notes = [f"{label(c)}, {c['level']}: {n}" for c in cells for n in c.get("notes") or []]
    if notes:
        parts.append("<h2>Notes on cells</h2><ul>" + "".join(f"<li>{e(n)}</li>" for n in notes) + "</ul>")
    ovh = res.get("profile_overhead") or []
    if ovh:
        parts += ["<h2>Profiling cost (process time with the profile against off)</h2>",
                  _html_table(["cell", "off s", "profiled s", "overhead"],
                              [[f"{o['label']}, {o['level']}", _f(o["off_s"], 2), _f(o["profiled_s"], 2),
                                "n/a" if o["overhead_pct"] is None else f"{o['overhead_pct']:+.1f}%"] for o in ovh])]
    links = [(c, _links(c)) for c in cells if _links(c)]
    if links:
        parts.append("<h2>Reports</h2><ul>" + "".join(
            f"<li>{e(label(c))}, {e(str(c['level']))}, {e(str(c['profile']))}: "
            + ", ".join(f'<a href="{e(p, quote=True)}">{e(n)}</a>' for n, p in ls) + "</li>" for c, ls in links) + "</ul>")
    parts.append("<h2>Caveats</h2><ul>" + "".join(f"<li>{e(c)}</li>" for c in CAVEATS) + "</ul></body></html>")
    return "".join(parts)
