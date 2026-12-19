"""The self-contained HTML player of an AEB review clip (one file, no external assets). Python stdlib only.

``render_html(data)`` embeds the clip data (clip.py) as JSON inside ``<script type="application/json">`` with every ``<``,
``>``, ``&`` and the U+2028 / U+2029 line separators escaped, so no value can end the script element; the page script reads it
with ``JSON.parse`` and builds all text with ``textContent`` (never ``innerHTML``). A meta Content-Security-Policy forbids
every network request: only ``data:`` images (the embedded camera frames) and the inline script / style are allowed.
The workbench embeds the file in an ``<iframe sandbox="allow-scripts">`` (no same-origin access), so even a bug here cannot
reach the workbench. "Open clip in a tab" loads the same file as a normal page of the workbench origin: there the sandbox does not apply
(an ExtResponse cannot set a ``Content-Security-Policy`` header and the server is not changed for it), so the meta policy above is the
only barrier: ``default-src 'none'`` also forbids ``connect-src``, so the page cannot call the workbench API, and the data is escaped.

The player: camera frame, a bird's-eye view (ego-centred, x forward) or a 3D wireframe view (drag to rotate) of the boxes,
the driven and the predicted ego path and the corridor with the target highlighted, and a signal strip (ego speed, accel,
yaw rate; target range, closing speed, TTC; stage bands) synchronised with the playhead. Play / pause, frame step, speed
0.5 / 1 / 2x, seek by slider or by a click into the strip; keys: space, left / right, V (view).
"""
from __future__ import annotations

import json

_CSP = "default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'"

_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="__CSP__">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AEB clip</title>
<style>
body{margin:0;font:13px system-ui,sans-serif;background:#14171c;color:#dde2ea}
.bar{padding:6px 10px;background:#1d222a;display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.warn{color:#f0b429;font-weight:600}.dim{color:#8b95a5}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:6px;padding:6px}
.pane{background:#0d0f13;border:1px solid #2a303a;min-height:200px;position:relative}
.pane img{width:100%;display:block}.pane canvas{width:100%;display:block}
.nocam{padding:40px 10px;text-align:center;color:#8b95a5}
button,select{background:#2a313c;color:#dde2ea;border:1px solid #3a4250;border-radius:3px;padding:3px 8px}
input[type=range]{flex:1;min-width:160px}
#strip{width:100%;height:230px;display:block;background:#0d0f13;border:1px solid #2a303a;cursor:crosshair}
table{border-collapse:collapse;margin:6px}td{padding:1px 8px;border-bottom:1px solid #2a303a}
@media(max-width:700px){.grid{grid-template-columns:1fr}}
</style></head><body>
<div class="bar"><span class="warn" id="label"></span><span id="title"></span></div>
<div class="grid"><div class="pane" id="cam"></div><div class="pane"><canvas id="bev" width="640" height="480"></canvas></div></div>
<div class="bar"><button id="play">Play</button><button id="prev">&lt;</button><button id="next">&gt;</button>
<select id="speed"><option value="0.5">0.5x</option><option value="1" selected>1x</option><option value="2">2x</option></select>
<button id="view">3D</button><input type="range" id="seek" min="0" value="0"><span id="clock" class="dim"></span></div>
<div style="padding:0 6px"><canvas id="strip" width="1280" height="230"></canvas></div>
<table id="props"></table>
<script id="clip-data" type="application/json">__DATA__</script>
<script>
"use strict";
const D = JSON.parse(document.getElementById("clip-data").textContent);
const F = D.frames, $ = (id) => document.getElementById(id);
const STAGE = {none: "#3a4250", fcw: "#d9a406", partial: "#e8741a", full: "#d22b2b"};
let cur = F.findIndex((f) => f.i === D.peak_index); if (cur < 0) cur = 0;
let playing = false, view = "bev", az = 0.6, timer = null;
$("label").textContent = D.label;
$("title").textContent = D.run + " / " + D.seq + " / " + D.event_id + " / peak " + D.peak_stage + (D.triage ? " / " + D.triage : "");
const fmt = (v, d) => (v === null || v === undefined) ? "-" : Number(v).toFixed(d === undefined ? 1 : d);
// ---- camera
function drawCam() {
  const host = $("cam"), f = F[cur]; host.textContent = "";
  const uri = f.img >= 0 ? D.images[f.img] : "";
  if (uri.startsWith("data:image/")) { const im = document.createElement("img"); im.src = uri; im.alt = "front camera"; host.appendChild(im); }
  else { const d = document.createElement("div"); d.className = "nocam"; d.textContent = "no camera image for this frame" + (D.notes.length ? " (" + D.notes[0] + ")" : ""); host.appendChild(d); }
}
// ---- bird's eye / 3D
function box(o) {
  const c = Math.cos(o.yaw), s = Math.sin(o.yaw), l = o.l / 2, w = o.w / 2, pts = [];
  for (const [a, b] of [[l, w], [l, -w], [-l, -w], [-l, w]]) pts.push([o.x + c * a - s * b, o.y + s * a + c * b]);
  return pts;
}
function color(o) { return o.tgt ? "#ff4d4d" : o.rel ? "#f0a030" : "#8b95a5"; }
function drawBev(ctx, W, H, f) {
  const sc = Math.min(W / 36, H / 80), cx = W / 2, cy = H - 14 * sc;
  const P = (x, y) => [cx - y * sc, cy - x * sc];
  const poly = (pts, close) => { ctx.beginPath(); pts.forEach((p, k) => { const q = P(p[0], p[1]); k ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1]); }); if (close) ctx.closePath(); };
  ctx.strokeStyle = "#232a34"; ctx.lineWidth = 1;
  for (let x = -10; x <= 70; x += 10) { poly([[x, -18], [x, 18]]); ctx.stroke(); }
  poly(f.cor, true); ctx.fillStyle = "rgba(60,120,200,.18)"; ctx.fill(); ctx.strokeStyle = "#3c78c8"; ctx.stroke();
  poly(f.past); ctx.strokeStyle = "#8b95a5"; ctx.setLineDash([4, 3]); ctx.stroke(); ctx.setLineDash([]);
  poly(f.path); ctx.strokeStyle = "#5ac8fa"; ctx.lineWidth = 2; ctx.stroke(); ctx.lineWidth = 1;
  for (const o of f.obj) { poly(box(o), true); ctx.fillStyle = o.tgt ? "rgba(255,77,77,.45)" : "rgba(240,160,48,.18)"; ctx.fill(); ctx.strokeStyle = color(o); ctx.lineWidth = o.tgt ? 2 : 1; ctx.stroke();
    const q = P(o.x, o.y); ctx.fillStyle = color(o); ctx.font = "11px sans-serif"; ctx.fillText(o.cls + (o.tr >= 0 ? " #" + o.tr : ""), q[0] + 6, q[1] - 4); }
  poly([[-(D.ego_len - D.ego_front), -D.ego_wid / 2], [D.ego_front, -D.ego_wid / 2], [D.ego_front, D.ego_wid / 2], [-(D.ego_len - D.ego_front), D.ego_wid / 2]], true);
  ctx.fillStyle = "rgba(90,200,250,.5)"; ctx.fill(); ctx.strokeStyle = "#5ac8fa"; ctx.stroke();
}
function draw3d(ctx, W, H, f) {
  const ca = Math.cos(az), sa = Math.sin(az), el = 0.55, ce = Math.cos(el), se = Math.sin(el), dist = 55, f0 = W * 0.9;
  const P = (x, y, z) => { const X = x - 12, Y = y; const a = X * ca - Y * sa, b = X * sa + Y * ca;      // rotate about the vertical axis
    const depth = dist + b * ce + z * se, vy = z * ce - b * se; const k = f0 / Math.max(depth, 5); return [W / 2 + a * k, H * 0.62 - vy * k]; };
  const line = (a, b) => { const p = P(a[0], a[1], a[2]), q = P(b[0], b[1], b[2]); ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]); };
  ctx.strokeStyle = "#232a34"; ctx.beginPath();
  for (let x = -10; x <= 70; x += 10) line([x, -12, 0], [x, 12, 0]);
  for (let y = -12; y <= 12; y += 6) line([-10, y, 0], [70, y, 0]);
  ctx.stroke();
  const wire = (pts, h, col, wd) => { ctx.strokeStyle = col; ctx.lineWidth = wd; ctx.beginPath();
    for (let k = 0; k < 4; k++) { const a = pts[k], b = pts[(k + 1) % 4]; line([a[0], a[1], 0], [b[0], b[1], 0]); line([a[0], a[1], h], [b[0], b[1], h]); line([a[0], a[1], 0], [a[0], a[1], h]); } ctx.stroke(); };
  ctx.strokeStyle = "#3c78c8"; ctx.beginPath(); f.cor.forEach((p, k) => { const q = P(p[0], p[1], 0); k ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1]); }); ctx.closePath(); ctx.stroke();
  ctx.strokeStyle = "#8b95a5"; ctx.beginPath(); f.past.forEach((p, k) => { const q = P(p[0], p[1], 0.05); k ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1]); }); ctx.stroke();
  ctx.strokeStyle = "#5ac8fa"; ctx.lineWidth = 2; ctx.beginPath(); f.path.forEach((p, k) => { const q = P(p[0], p[1], 0.05); k ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1]); }); ctx.stroke();
  for (const o of f.obj) wire(box(o), o.h, color(o), o.tgt ? 2 : 1);
  wire([[-(D.ego_len - D.ego_front), -D.ego_wid / 2], [D.ego_front, -D.ego_wid / 2], [D.ego_front, D.ego_wid / 2], [-(D.ego_len - D.ego_front), D.ego_wid / 2]], 1.5, "#5ac8fa", 2);
  ctx.lineWidth = 1;
}
function drawView() {
  const cv = $("bev"), ctx = cv.getContext("2d"), f = F[cur];
  ctx.clearRect(0, 0, cv.width, cv.height); ctx.fillStyle = "#0d0f13"; ctx.fillRect(0, 0, cv.width, cv.height);
  view === "bev" ? drawBev(ctx, cv.width, cv.height, f) : draw3d(ctx, cv.width, cv.height, f);
  ctx.fillStyle = STAGE[f.stage]; ctx.fillRect(0, 0, cv.width, 6);
  ctx.fillStyle = "#dde2ea"; ctx.font = "13px sans-serif"; ctx.fillText(view === "bev" ? "top view (ego-centred)" : "3D view (drag to rotate)", 8, 22);
}
// ---- signal strip
const ROWS = [["ego speed m/s", (f) => f.ego.v, "#5ac8fa"], ["ego accel m/s2", (f) => f.ego.ax, "#f0a030"], ["yaw rate deg/s", (f) => f.ego.yr * 57.2958, "#b48cf0"],
  ["target range m", (f) => f.tgt && f.tgt.range, "#7bd88f"], ["closing speed m/s", (f) => f.tgt && f.tgt.closing, "#ff8a65"], ["TTC s (<=6)", (f) => f.ttc === null ? null : Math.min(f.ttc, 6), "#ff4d4d"]];
function drawStrip() {
  const cv = $("strip"), ctx = cv.getContext("2d"), W = cv.width, H = cv.height, rh = H / ROWS.length, t0 = F[0].t, t1 = F[F.length - 1].t, X = (t) => 60 + (t - t0) / Math.max(t1 - t0, 1e-6) * (W - 70);
  ctx.clearRect(0, 0, W, H); ctx.fillStyle = "#0d0f13"; ctx.fillRect(0, 0, W, H);
  F.forEach((f, k) => { const x0 = X(f.t), x1 = k + 1 < F.length ? X(F[k + 1].t) : x0 + 2; ctx.fillStyle = STAGE[f.stage]; ctx.fillRect(x0, 0, Math.max(x1 - x0, 1), 4); });
  ROWS.forEach(([name, get, col], r) => {
    const vals = F.map(get).map((v) => (v === null || v === undefined || !isFinite(v)) ? null : v), ok = vals.filter((v) => v !== null);
    const lo = ok.length ? Math.min(...ok) : 0, hi = ok.length ? Math.max(...ok) : 1, span = Math.max(hi - lo, 1e-6), y0 = r * rh + 8, y1 = (r + 1) * rh - 4;
    ctx.fillStyle = "#8b95a5"; ctx.font = "11px sans-serif"; ctx.fillText(name, 4, y0 + 8); ctx.fillText(fmt(hi, 1), 4, y0 + 22); ctx.fillText(fmt(lo, 1), 4, y1);
    ctx.strokeStyle = col; ctx.beginPath(); let pen = false;
    vals.forEach((v, k) => { if (v === null) { pen = false; return; } const x = X(F[k].t), y = y1 - (v - lo) / span * (y1 - y0); pen ? ctx.lineTo(x, y) : ctx.moveTo(x, y); pen = true; });
    ctx.stroke();
  });
  ctx.strokeStyle = "#fff"; ctx.beginPath(); ctx.moveTo(X(F[cur].t), 0); ctx.lineTo(X(F[cur].t), H); ctx.stroke();
}
function drawProps() {
  const f = F[cur], t = $("props"); t.textContent = "";
  const rows = [["frame", f.i], ["t from event start (s)", fmt(f.t, 2)], ["stage", f.stage], ["TTC (s)", fmt(f.ttc, 2)], ["ego speed (m/s)", fmt(f.ego.v, 2)],
    ["ego accel (m/s2)", fmt(f.ego.ax, 2)], ["ego yaw rate (rad/s)", fmt(f.ego.yr, 4)], ["target range (m)", f.tgt ? fmt(f.tgt.range) : "-"], ["closing speed (m/s)", f.tgt ? fmt(f.tgt.closing, 2) : "-"]];
  for (const [k, v] of rows) { const tr = document.createElement("tr"), a = document.createElement("td"), b = document.createElement("td"); a.className = "dim"; a.textContent = k; b.textContent = String(v); tr.append(a, b); t.appendChild(tr); }
}
function show(k) {
  cur = Math.max(0, Math.min(F.length - 1, k)); $("seek").value = String(cur);
  $("clock").textContent = "frame " + F[cur].i + "  t " + fmt(F[cur].t, 2) + " s  (" + (cur + 1) + "/" + F.length + ")";
  drawCam(); drawView(); drawStrip(); drawProps();
}
function tick() {
  if (!playing) return; if (cur >= F.length - 1) { setPlay(false); return; }
  show(cur + 1); const dt = (F[cur].t - F[cur - 1].t) * 1000 / Number($("speed").value); timer = setTimeout(tick, Math.max(20, dt));
}
function setPlay(on) { playing = on; $("play").textContent = on ? "Pause" : "Play"; clearTimeout(timer); if (on) { if (cur >= F.length - 1) show(0); timer = setTimeout(tick, 10); } }
$("seek").max = String(F.length - 1);
$("seek").addEventListener("input", (e) => show(Number(e.target.value)));
$("play").addEventListener("click", () => setPlay(!playing));
$("prev").addEventListener("click", () => { setPlay(false); show(cur - 1); });
$("next").addEventListener("click", () => { setPlay(false); show(cur + 1); });
$("view").addEventListener("click", toggleView);
function toggleView() { view = view === "bev" ? "3d" : "bev"; $("view").textContent = view === "bev" ? "3D" : "BEV"; drawView(); }
$("strip").addEventListener("click", (e) => { const r = e.target.getBoundingClientRect(), x = (e.clientX - r.left) / r.width * 1280;
  const t0 = F[0].t, t1 = F[F.length - 1].t, t = t0 + (x - 60) / 1210 * (t1 - t0); let b = 0; F.forEach((f, k) => { if (Math.abs(f.t - t) < Math.abs(F[b].t - t)) b = k; }); show(b); });
let drag = null; const bev = $("bev");
bev.addEventListener("pointerdown", (e) => { drag = e.clientX; bev.setPointerCapture(e.pointerId); });
bev.addEventListener("pointerup", () => { drag = null; });
bev.addEventListener("pointermove", (e) => { if (drag !== null && view === "3d") { az += (e.clientX - drag) * 0.01; drag = e.clientX; drawView(); } });
document.addEventListener("keydown", (e) => { if (e.key === " ") { e.preventDefault(); setPlay(!playing); } else if (e.key === "ArrowLeft") { setPlay(false); show(cur - 1); }
  else if (e.key === "ArrowRight") { setPlay(false); show(cur + 1); } else if (e.key === "v" || e.key === "V") toggleView(); });
show(cur);
</script></body></html>
"""


def _embed(data: dict) -> str:
    """JSON that cannot leave a ``<script>`` element: ``<``, ``>``, ``&`` and the JS line separators are escaped."""
    s = json.dumps(data, separators=(",", ":"), ensure_ascii=True)
    return s.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def render_html(data: dict) -> str:
    """The player page for ``data`` (clip.py's data plus ``images``: a list of ``data:image/...`` URIs)."""
    return _PAGE.replace("__CSP__", _CSP).replace("__DATA__", _embed(data))


__all__ = ["render_html"]
