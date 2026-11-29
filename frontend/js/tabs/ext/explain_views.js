// @ts-check
/**
 * Small views for the FP backtrace and Sparse Internals tabs: a canvas host with tooltips, a signed waterfall,
 * signed horizontal bars (ablations), a score sparkline, the top-k funnel diagram, the Hungarian margin table,
 * the clickable lineage chain and a factor list. Every canvas view returns a dispose function.
 */
import { h, fmt, rafCoalesce } from '../../core/util.js';
import { palette, withAlpha, statusColor } from '../../core/colors.js';
import { funnelGeometry, marginRows } from './explain_logic.js';

/** @typedef {{x: number, y: number, w: number, h: number, text: string}} Hit */

/** Colour of a sensor group. @param {string} g @param {any} pal */
export function groupColor(g, pal) {
  return g === 'camera' ? pal.sensors[0] : g === 'lidar' ? pal.sensors[2] : g === 'radar' ? pal.radar : g === 'memory' ? pal.memory : pal.textDim;
}

/**
 * Canvas with DPR handling, resize redraw and hit-region tooltips.
 * @param {HTMLElement} parent @param {number} height
 * @param {(ctx: CanvasRenderingContext2D, W: number, H: number) => Hit[]} draw
 * @returns {() => void} dispose
 */
export function canvasView(parent, height, draw) {
  const canvas = /** @type {HTMLCanvasElement} */ (h('canvas', { class: 'chart-canvas', role: 'img' }));
  const tip = h('div', { class: 'canvas-tip', hidden: true });
  const root = h('div', { class: 'chart', style: `height:${height}px` }, canvas, tip);
  parent.appendChild(root);
  const ctx = canvas.getContext('2d');
  /** @type {Hit[]} */ let hits = [];
  let W = 0;
  const redraw = rafCoalesce(() => {
    if (!ctx) return;
    const r = root.getBoundingClientRect();
    W = Math.max(10, Math.floor(r.width));
    const H = Math.max(10, Math.floor(r.height));
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
    canvas.style.width = W + 'px';
    canvas.style.height = H + 'px';
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    ctx.font = '10px ui-monospace, Consolas, monospace';
    hits = draw(ctx, W, H) || [];
  });
  const ro = new ResizeObserver(() => redraw());
  ro.observe(root);
  canvas.addEventListener('mousemove', (e) => {
    const r = canvas.getBoundingClientRect();
    const x = e.clientX - r.left, y = e.clientY - r.top;
    const hit = hits.find((q) => x >= q.x && x <= q.x + q.w && y >= q.y && y <= q.y + q.h);
    if (hit) {
      tip.textContent = hit.text;
      tip.hidden = false;
      const left = x + 12 + 200 > W ? x - 210 : x + 12;
      tip.style.transform = `translate(${Math.max(0, left)}px, ${Math.max(0, y - 24)}px)`;
    } else tip.hidden = true;
  });
  canvas.addEventListener('mouseleave', () => { tip.hidden = true; });
  redraw();
  return () => { ro.disconnect(); root.remove(); };
}

/**
 * Signed waterfall: one floating bar per (layer, map) step from the running total; layers separated.
 * @param {HTMLElement} parent @param {NonNullable<ReturnType<typeof import('./explain_logic.js').waterfallSteps>>} w
 */
export function waterfallView(parent, w) {
  const pal = palette();
  return canvasView(parent, 190, (ctx, W, H) => {
    /** @type {Hit[]} */ const hits = [];
    const steps = w.layers.flatMap((l) => l.steps.map((s) => ({ ...s, layer: l.layer })));
    if (!steps.length) return hits;
    let lo = 0, hi = 0;
    for (const s of steps) { lo = Math.min(lo, s.start, s.end); hi = Math.max(hi, s.start, s.end); }
    if (hi - lo < 1e-9) hi = lo + 1;
    const left = 40, right = 6, top = 8, bottom = 20;
    const gap = 6;
    const nL = w.layers.length;
    const plotW = W - left - right - gap * (nL - 1);
    const bw = plotW / steps.length;
    const y = (/** @type {number} */ v) => top + (hi - v) / (hi - lo) * (H - top - bottom);
    ctx.strokeStyle = pal.grid;
    ctx.fillStyle = pal.textDim;
    ctx.textAlign = 'right';
    for (let k = 0; k <= 4; k++) {
      const v = lo + (hi - lo) * k / 4;
      ctx.beginPath(); ctx.moveTo(left, Math.round(y(v)) + 0.5); ctx.lineTo(W - right, Math.round(y(v)) + 0.5); ctx.stroke();
      ctx.fillText(fmt(v, 2), left - 3, y(v) + 3);
    }
    ctx.strokeStyle = pal.textDim;
    ctx.beginPath(); ctx.moveTo(left, Math.round(y(0)) + 0.5); ctx.lineTo(W - right, Math.round(y(0)) + 0.5); ctx.stroke();
    let x = left;
    let prevLayer = -1;
    let prevEnd = null;
    steps.forEach((s) => {
      if (s.layer !== prevLayer) {
        if (prevLayer >= 0) x += gap;
        ctx.fillStyle = pal.textDim;
        ctx.textAlign = 'left';
        ctx.fillText(`L${s.layer}`, x + 2, H - 6);
        prevLayer = s.layer;
      }
      const y0 = y(Math.max(s.start, s.end)), y1 = y(Math.min(s.start, s.end));
      const c = groupColor(s.group, pal);
      ctx.fillStyle = s.value >= 0 ? c : withAlpha(c, 0.35);
      ctx.fillRect(x + 1, y0, Math.max(1, bw - 2), Math.max(1, y1 - y0));
      if (s.value < 0) { ctx.strokeStyle = pal.fp; ctx.strokeRect(x + 1.5, y0 + 0.5, Math.max(1, bw - 3), Math.max(1, y1 - y0 - 1)); }
      if (prevEnd !== null) {
        ctx.strokeStyle = withAlpha(pal.textDim, 0.5);
        ctx.beginPath(); ctx.moveTo(x - 1, Math.round(y(s.start)) + 0.5); ctx.lineTo(x + 1, Math.round(y(s.start)) + 0.5); ctx.stroke();
      }
      prevEnd = s.end;
      hits.push({ x, y: y0, w: bw, h: Math.max(4, y1 - y0), text: `L${s.layer} ${s.map} (${s.group}): ${s.value >= 0 ? '+' : ''}${fmt(s.value, 3)} ${w.unit} → running ${fmt(s.end, 3)}` });
      x += bw;
    });
    return hits;
  });
}

/**
 * Horizontal signed bars around zero (e.g. Δscore per ablation).
 * @param {HTMLElement} parent @param {{label: string, value: number, note?: string, emphasis?: boolean}[]} rows
 * @param {{fmt?: (v: number) => string, height?: number}} [o]
 */
export function signedBarsView(parent, rows, o = {}) {
  const pal = palette();
  const f = o.fmt || ((/** @type {number} */ v) => (v >= 0 ? '+' : '') + v.toFixed(3));
  return canvasView(parent, o.height ?? Math.max(60, 16 * rows.length + 12), (ctx, W, H) => {
    /** @type {Hit[]} */ const hits = [];
    if (!rows.length) return hits;
    const labelW = Math.min(150, Math.max(...rows.map((r) => ctx.measureText(r.label).width)) + 10);
    const valW = 52;
    const plotW = W - labelW - valW;
    const max = Math.max(1e-6, ...rows.map((r) => Math.abs(r.value)));
    const zx = labelW + plotW / 2;
    const rowH = (H - 6) / rows.length;
    ctx.strokeStyle = pal.grid;
    ctx.beginPath(); ctx.moveTo(Math.round(zx) + 0.5, 2); ctx.lineTo(Math.round(zx) + 0.5, H - 2); ctx.stroke();
    rows.forEach((r, i) => {
      const y = 3 + i * rowH;
      const bh = Math.max(3, Math.min(12, rowH * 0.7));
      const w = (Math.abs(r.value) / max) * (plotW / 2 - 4);
      ctx.fillStyle = r.emphasis ? pal.text : pal.textDim;
      ctx.textAlign = 'right';
      ctx.fillText(r.label, labelW - 6, y + rowH / 2 + 3);
      ctx.fillStyle = r.value < 0 ? pal.fp : pal.tp;
      const x0 = r.value < 0 ? zx - w : zx;
      ctx.fillRect(x0, y + (rowH - bh) / 2, Math.max(1, w), bh);
      ctx.fillStyle = pal.textDim;
      ctx.textAlign = 'left';
      ctx.fillText(f(r.value), labelW + plotW + 4, y + rowH / 2 + 3);
      hits.push({ x: 0, y, w: W, h: rowH, text: `${r.label}: ${f(r.value)}${r.note ? ' · ' + r.note : ''}` });
    });
    return hits;
  });
}

/**
 * Score per layer with the threshold, plus optional bars for cross/self-attention deltas.
 * @param {HTMLElement} parent @param {(number | null)[]} scores @param {number} thr
 * @param {{xattn?: (number | null)[] | null, sattn?: (number | null)[] | null, cross?: number | null}} [o]
 */
export function sparkView(parent, scores, thr, o = {}) {
  const pal = palette();
  return canvasView(parent, 120, (ctx, W, H) => {
    /** @type {Hit[]} */ const hits = [];
    const n = scores.length;
    const left = 30, right = 8, top = 8, bottom = 18;
    const pw = W - left - right, ph = H - top - bottom;
    const X = (/** @type {number} */ i) => left + (n > 1 ? (i / (n - 1)) * pw : pw / 2);
    const Y = (/** @type {number} */ v) => top + (1 - v) * ph;
    ctx.strokeStyle = pal.grid;
    ctx.fillStyle = pal.textDim;
    ctx.textAlign = 'right';
    for (const v of [0, 0.5, 1]) { ctx.beginPath(); ctx.moveTo(left, Y(v) + 0.5); ctx.lineTo(W - right, Y(v) + 0.5); ctx.stroke(); ctx.fillText(String(v), left - 4, Y(v) + 3); }
    // deltas as bars (scaled to the max delta)
    const xa = o.xattn || [], sa = o.sattn || [];
    const dmax = Math.max(1e-6, ...xa.map((v) => v || 0), ...sa.map((v) => v || 0));
    for (let i = 0; i < n; i++) {
      const bw = Math.min(14, pw / n / 3);
      if (xa[i] !== undefined && xa[i] !== null) {
        const hh = ((xa[i] || 0) / dmax) * ph * 0.5;
        ctx.fillStyle = withAlpha(pal.sensors[0], 0.45);
        ctx.fillRect(X(i) - bw - 1, top + ph - hh, bw, hh);
        hits.push({ x: X(i) - bw - 1, y: top + ph - hh, w: bw, h: Math.max(4, hh), text: `L${i} cross-attn Δ ${fmt(xa[i], 3)}` });
      }
      if (sa[i] !== undefined && sa[i] !== null) {
        const hh = ((sa[i] || 0) / dmax) * ph * 0.5;
        ctx.fillStyle = withAlpha(pal.memory, 0.55);
        ctx.fillRect(X(i) + 1, top + ph - hh, bw, hh);
        hits.push({ x: X(i) + 1, y: top + ph - hh, w: bw, h: Math.max(4, hh), text: `L${i} self-attn Δ ${fmt(sa[i], 3)}` });
      }
    }
    ctx.setLineDash([4, 3]);
    ctx.strokeStyle = pal.warn;
    ctx.beginPath(); ctx.moveTo(left, Y(thr) + 0.5); ctx.lineTo(W - right, Y(thr) + 0.5); ctx.stroke();
    ctx.setLineDash([]);
    ctx.strokeStyle = pal.accent;
    ctx.lineWidth = 2;
    ctx.beginPath();
    let started = false;
    scores.forEach((v, i) => {
      if (v === null || v === undefined) return;
      if (!started) { ctx.moveTo(X(i), Y(v)); started = true; } else ctx.lineTo(X(i), Y(v));
    });
    ctx.stroke();
    ctx.lineWidth = 1;
    scores.forEach((v, i) => {
      if (v === null || v === undefined) return;
      ctx.fillStyle = o.cross === i ? pal.select : pal.accent;
      ctx.beginPath(); ctx.arc(X(i), Y(v), o.cross === i ? 4.5 : 3, 0, Math.PI * 2); ctx.fill();
      hits.push({ x: X(i) - 6, y: Y(v) - 6, w: 12, h: 12, text: `L${i} score ${fmt(v, 3)}${o.cross === i ? ' (crosses the threshold)' : ''}` });
      ctx.fillStyle = pal.textDim;
      ctx.textAlign = 'center';
      ctx.fillText(`L${i}`, X(i), H - 5);
    });
    return hits;
  });
}

/**
 * Funnel diagram (HTML): one bar per stage, width log-compressed.
 * @param {{stage: string, label: string, n: number}[]} stages @param {{highlight?: string | null}} [o]
 */
export function funnelView(stages, o = {}) {
  const geo = funnelGeometry(stages);
  return h('div', { class: 'xp-funnel' }, ...geo.map((s) => h('div', { class: `xp-funnel-row ${o.highlight === s.stage ? 'on' : ''}` },
    h('span', { class: 'xp-funnel-label' }, s.label),
    h('span', { class: 'xp-funnel-bar', style: `width:${s.width}%` }, h('span', { class: 'mono' }, String(s.n))))));
}

/**
 * Position of a detection between the score threshold and its own score (HTML strip).
 * @param {ReturnType<typeof import('./explain_logic.js').cutPosition>} cp
 */
export function cutStrip(cp) {
  if (!cp) return h('span', { class: 'dim' }, 'no score');
  return h('div', { class: 'xp-cut' },
    h('div', { class: 'xp-cut-axis' },
      h('span', { class: 'xp-cut-thr', style: `left:${(100 * cp.thr).toFixed(1)}%`, title: 'score threshold' }),
      h('span', { class: 'xp-cut-det', style: `left:${(100 * cp.det).toFixed(1)}%`, title: 'this detection (logit)' })),
    h('div', { class: 'hint' }, `logit margin to the threshold ${cp.margin === null ? '—' : (cp.margin >= 0 ? '+' : '') + cp.margin.toFixed(3)}`
      + (cp.rank !== null && cp.k ? ` · rank ${cp.rank} of k=${cp.k} (${cp.rankMargin} places inside the cut)` : '')));
}

/**
 * Hungarian margin table: this slot vs the winner per cost term.
 * @param {any} matching @param {number} slot
 */
export function marginTable(matching, slot) {
  const rows = marginRows(matching);
  if (!rows.length) return null;
  const pal = palette();
  const maxAbs = Math.max(1e-6, ...rows.filter((r) => r.term !== 'total').map((r) => Math.abs(r.delta || 0)));
  return h('table', { class: 'tbl compact num-right' },
    h('thead', null, h('tr', null, h('th', null, 'cost term'), h('th', null, `slot ${slot}`), h('th', null, `winner ${matching.winner_slot}`), h('th', null, 'Δ (slot − winner)'), h('th', null, 'favours'))),
    h('tbody', null, ...rows.map((r) => h('tr', { class: r.term === 'total' ? 'row-active' : '' },
      h('td', { class: 'mono' }, r.term), h('td', null, fmt(r.slot, 3)), h('td', null, fmt(r.winner, 3)),
      h('td', null, h('span', { class: 'bar-cell' }, r.term !== 'total' ? h('span', { class: 'bar-fill', style: `width:${(100 * Math.abs(r.delta || 0)) / maxAbs}%;background:${(r.delta || 0) > 0 ? pal.tp : pal.fp}` }) : null, fmt(r.delta, 3))),
      h('td', null, r.favours === 'winner' ? 'winner' : r.favours === 'slot' ? 'this slot' : '—')))));
}

/**
 * Clickable lineage chain (oldest first).
 * @param {ReturnType<typeof import('./explain_logic.js').lineageNodes>} nodes @param {(n: any) => void} onJump
 */
export function lineageChain(nodes, onJump) {
  const pal = palette();
  const el = h('div', { class: 'chain' });
  nodes.forEach((n, i) => {
    if (i) el.append(h('span', { class: 'chain-arrow' }, '→'));
    const cls = n.kind === 'memory' ? 'mem' : n.kind;
    el.append(h('button', {
      class: `chain-node ${cls} ${n.current ? 'current' : ''}`,
      title: `frame ${n.index}, slot ${n.slot} (${n.kind})${n.status ? ', ' + n.status : ''}${n.score !== null && n.score !== undefined ? ', score ' + fmt(n.score) : ''}${n.boost ? ', kept only by the active-track boost' : ''}`,
      style: n.status ? `box-shadow: inset 0 -2px 0 ${statusColor(n.status, pal)}` : '',
      onclick: () => !n.current && onJump(n),
    }, `f${n.index}`, h('small', null, ` s${n.slot}`), n.boost ? h('small', { class: 'xp-boost' }, ' ⇡boost') : null));
  });
  return el;
}

/**
 * Ranked factor list with weight bars, basis and measured/hypothesis styling.
 * @param {ReturnType<typeof import('./explain_logic.js').factorRows>} rows @param {number} [limit]
 */
export function factorList(rows, limit = 6) {
  return h('div', { class: 'xp-factors' }, ...rows.slice(0, limit).map((f) => h('div', { class: `xp-factor ${f.measured ? 'xp-measured' : 'xp-hypothesis'}` },
    h('span', { class: 'xp-factor-rank' }, `#${f.rank}`),
    h('span', { class: 'xp-factor-name' }, f.label),
    h('span', { class: 'xp-factor-bar' }, h('span', { style: `width:${f.pct}%` })),
    h('span', { class: 'mono xp-factor-w' }, (f.weight ?? 0).toFixed(2)),
    h('span', { class: `kind kind-${f.measured ? 'observation' : 'hypothesis'}`, title: `basis: ${f.basis}` }, f.measured ? `measured · ${f.basis}` : `hypothesis · ${f.basis}`),
    h('div', { class: 'xp-factor-sum hint' }, f.summary))));
}
