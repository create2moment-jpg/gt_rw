// @ts-check
/**
 * Pure logic of the Ref points tab (backend ext/refpoints.py, features/refpoints.md): request parameters and keys, sparse bird's-eye
 * cells and their view / colour scale, histogram bars and the sequence-against-run overlay, stats / FOV / per-sequence rows with
 * robust outlier flags, the states of the tab. No DOM, no network: tests/frontend/test_refpoints.js.
 */

export const LABEL = 'Reference points of the queries in the ego frame (q.ref_point), per slot group';
export const GROUP_ORDER = ['all', 'learned', 'tracked', 'tracked_any', 'memory_idle', 'radar'];
export const HIST_KEYS = ['range', 'az', 'x', 'y', 'z'];
export const HIST_TITLES = /** @type {Record<string, {title: string, unit: string}>} */ ({
  range: { title: 'Range', unit: 'm' }, az: { title: 'Azimuth', unit: '°' }, x: { title: 'x (forward)', unit: 'm' },
  y: { title: 'y (left)', unit: 'm' }, z: { title: 'z (height)', unit: 'm' },
});
export const STAT_KEYS = ['range', 'x', 'y', 'z'];
export const MAX_BARS = 72;
export const OUTLIER_K = 3.5;

/** @typedef {{lo: number, hi: number, n: number, w: number}} HistSpec */
/** @typedef {{counts: number[], under: number, over: number}} Hist */
/** @typedef {{x: number, y: number, c: number}} Cell */
/** @typedef {{x0: number, x1: number, y0: number, y1: number}} View */

/** @param {number | null | undefined} v @param {number} [d] */
export function num(v, d = 1) {
  return v === null || v === undefined || !Number.isFinite(v) ? '—' : v.toFixed(d);
}

/** @param {number | null | undefined} v */
export function pct(v) {
  return v === null || v === undefined || !Number.isFinite(v) ? '—' : `${(v * 100).toFixed(1)} %`;
}

// ------------------------------------------------------------------------------------------------ request

/**
 * The score filter as the backend wants it: null = every query, else the smallest final-layer score kept.
 * @param {string} mode 'all' | 'run' | 'custom' @param {number} runThr the header's score threshold @param {number} custom
 * @returns {number | null}
 */
export function scoreMin(mode, runThr, custom) {
  const v = mode === 'run' ? Number(runThr) : mode === 'custom' ? Number(custom) : NaN;
  return Number.isFinite(v) ? Math.min(1, Math.max(0, Math.round(v * 10000) / 10000)) : null;
}

/** @param {{run: string, seq: string | null, scoreMode: string, runThr: number, customScore: number, includeParked: boolean}} st */
export function dataParams(st) {
  const sm = scoreMin(st.scoreMode, st.runThr, st.customScore);
  return { run: st.run, seq: st.seq || '', score_min: sm === null ? '' : sm, include_parked: st.includeParked ? 1 : '' };
}

/** Same data <=> same key; the scope is part of it (one response per scope). @param {ReturnType<typeof dataParams>} p */
export function dataKey(p) {
  return `${p.run}|${p.seq}|${p.score_min}|${p.include_parked}`;
}

/** What identifies the background job of a request: the scope (sequence) is not part of it. @param {ReturnType<typeof dataParams>} p */
export function jobKey(p) {
  return `${p.run}|${p.score_min}|${p.include_parked}`;
}

/**
 * The sequence a "sequence" scope shows: the global selection when it is a sequence of the run, else the first one.
 * @param {'run' | 'seq'} scope @param {string | null} globalSeq @param {string[]} seqs @returns {string | null}
 */
export function scopeSeq(scope, globalSeq, seqs) {
  if (scope !== 'seq' || !seqs.length) return null;
  return globalSeq && seqs.includes(globalSeq) ? globalSeq : seqs[0];
}

/** The group to show: the wanted one when the run has it, else "all". @param {string} want @param {Array<{id: string}>} groups */
export function pickGroup(want, groups) {
  return groups.some((g) => g.id === want) ? want : 'all';
}

// ------------------------------------------------------------------------------------------------ bird's-eye cells

/**
 * Sparse counts to cells: x / y are the lower corner of the cell in metres (x forward, y left).
 * @param {{i: number[], c: number[]} | null | undefined} bev @param {{x: number[], y: number[], bin_m: number, ny: number}} grid @returns {Cell[]}
 */
export function sparseCells(bev, grid) {
  if (!bev || !bev.i) return [];
  const out = [];
  for (let k = 0; k < bev.i.length; k++) {
    const i = bev.i[k];
    out.push({ x: grid.x[0] + Math.floor(i / grid.ny) * grid.bin_m, y: grid.y[0] + (i % grid.ny) * grid.bin_m, c: bev.c[k] });
  }
  return out;
}

/** @param {Cell[]} cells */
export function maxCount(cells) {
  let m = 0;
  for (const c of cells) if (c.c > m) m = c.c;
  return m;
}

/** The whole grid. @param {{x: number[], y: number[]}} grid @returns {View} */
export function fullView(grid) {
  return { x0: grid.x[0], x1: grid.x[1], y0: grid.y[0], y1: grid.y[1] };
}

/**
 * The box around the cells of several groups (plus a margin and the ego car), never smaller than ``minSpan`` metres, never outside the grid.
 * @param {Cell[][]} sets @param {{x: number[], y: number[], bin_m: number}} grid @param {number} [pad] @param {number} [minSpan] @returns {View}
 */
export function fitView(sets, grid, pad = 4, minSpan = 30) {
  let x0 = 0, x1 = 0, y0 = 0, y1 = 0;           // the ego car is always inside
  let any = false;
  for (const cells of sets) for (const c of cells) {
    any = true;
    x0 = Math.min(x0, c.x); x1 = Math.max(x1, c.x + grid.bin_m);
    y0 = Math.min(y0, c.y); y1 = Math.max(y1, c.y + grid.bin_m);
  }
  if (!any) return fullView(grid);
  x0 -= pad; x1 += pad; y0 -= pad; y1 += pad;
  const grow = (/** @type {number} */ a, /** @type {number} */ b) => (b - a >= minSpan ? [a, b] : [(a + b) / 2 - minSpan / 2, (a + b) / 2 + minSpan / 2]);
  [x0, x1] = grow(x0, x1);
  [y0, y1] = grow(y0, y1);
  return { x0: Math.max(grid.x[0], x0), x1: Math.min(grid.x[1], x1), y0: Math.max(grid.y[0], y0), y1: Math.min(grid.y[1], y1) };
}

/**
 * Colour position 0..1 of a cell count; 0 stays 0 (empty). 'log' keeps rare cells visible next to the anchors that every frame hits.
 * @param {number} c @param {number} vmax @param {'log' | 'linear'} mode
 */
export function intensity(c, vmax, mode) {
  if (!(c > 0) || !(vmax > 0)) return 0;
  const t = mode === 'log' ? Math.log1p(c) / Math.log1p(vmax) : c / vmax;
  return Math.min(1, Math.max(0, t));
}

/**
 * The colour scale maximum: of one group, or the largest share of points per cell over several groups ('shared': one scale for the
 * small multiples, so a group with few points does not look as dense as one with many).
 * @param {Array<{cells: Cell[], n: number}>} groups @param {'group' | 'shared'} scale @returns {number[]} one maximum per group, in the unit of ``scaled``
 */
export function scaleMaxima(groups, scale) {
  if (scale === 'group') return groups.map((g) => maxCount(g.cells));
  const shared = Math.max(0, ...groups.map((g) => (g.n > 0 ? maxCount(g.cells) / g.n : 0)));
  return groups.map(() => shared);
}

/**
 * Counts of the cells as drawn: raw counts for a group scale, shares of the group's points for a shared scale.
 * @param {Cell[]} cells @param {number} n @param {'group' | 'shared'} scale @returns {Cell[]}
 */
export function scaled(cells, n, scale) {
  return scale === 'group' || !(n > 0) ? cells : cells.map((c) => ({ ...c, c: c.c / n }));
}

/** @param {Record<string, [number, number]>} sectors @returns {Array<{angle: number, names: string[]}>} one ray per distinct edge angle */
export function sectorRays(sectors) {
  /** @type {Map<number, string[]>} */ const m = new Map();
  for (const [name, [a, b]] of Object.entries(sectors || {})) {
    for (const ang of [a, b]) {
      const k = Math.round(ang * 100) / 100;
      m.set(k, [...(m.get(k) || []).filter((n) => n !== name), name]);
    }
  }
  return [...m.entries()].map(([angle, names]) => ({ angle, names })).sort((p, q) => p.angle - q.angle);
}

/**
 * The cell under a point (in metres) as a tooltip text.
 * @param {Cell[]} cells @param {number} x @param {number} y @param {number} bin @param {number} n
 */
export function cellTip(cells, x, y, bin, n) {
  const cx = Math.floor(x / bin) * bin, cy = Math.floor(y / bin) * bin;
  const hit = cells.find((c) => Math.abs(c.x - cx) < 1e-6 && Math.abs(c.y - cy) < 1e-6);
  const where = `x ${cx.toFixed(1)}..${(cx + bin).toFixed(1)} m, y ${cy.toFixed(1)}..${(cy + bin).toFixed(1)} m`;
  return hit ? `${where}: ${hit.c} point(s)${n > 0 ? ` (${((hit.c / n) * 100).toFixed(2)} % of the group)` : ''}` : `${where}: no point`;
}

// ------------------------------------------------------------------------------------------------ 1D histograms

/** @param {number} v @param {number} w */
function edgeLabel(v, w) {
  return w >= 1 ? v.toFixed(0) : v.toFixed(w >= 0.1 ? 1 : 2);
}

/**
 * Bars of one histogram, bins merged by an integer factor down to ``maxBars`` bars. ``share`` is a percentage of all points of the
 * group (under- and overflow included), so histograms of different scopes compare.
 * @param {Hist} hist @param {HistSpec} spec @param {number} [maxBars]
 * @returns {{labels: string[], counts: number[], share: number[], total: number, under: number, over: number, factor: number}}
 */
export function histBars(hist, spec, maxBars = MAX_BARS) {
  const factor = Math.max(1, Math.ceil(spec.n / maxBars));
  const nb = Math.ceil(spec.n / factor);
  const counts = new Array(nb).fill(0);
  for (let i = 0; i < hist.counts.length; i++) counts[Math.floor(i / factor)] += hist.counts[i];
  const total = hist.counts.reduce((a, b) => a + b, 0) + hist.under + hist.over;
  const w = spec.w * factor;
  return { labels: counts.map((_, j) => edgeLabel(spec.lo + j * w, w)), counts, share: counts.map((c) => (total > 0 ? (c / total) * 100 : 0)),
    total, under: hist.under, over: hist.over, factor };
}

/**
 * Bars of a sequence and of the run on the same axis, as a percentage of each one's points.
 * @param {Hist} seqHist @param {Hist} runHist @param {HistSpec} spec @param {number} [maxBars]
 */
export function overlayBars(seqHist, runHist, spec, maxBars = MAX_BARS) {
  const a = histBars(seqHist, spec, maxBars);
  const b = histBars(runHist, spec, maxBars);
  return { labels: a.labels, seq: a.share, run: b.share, seqTotal: a.total, runTotal: b.total };
}

/**
 * Total variation distance between two histograms of shares (0 = the same distribution, 1 = disjoint): one number to rank how much a
 * sequence differs from the run.
 * @param {number[]} p percentages @param {number[]} q percentages
 */
export function shareDistance(p, q) {
  let d = 0;
  for (let i = 0; i < Math.max(p.length, q.length); i++) d += Math.abs((p[i] || 0) - (q[i] || 0));
  return d / 200;
}

// ------------------------------------------------------------------------------------------------ tables

/**
 * One row per group of the stats table (x, y, range, z: mean, std, p5 / p50 / p95).
 * @param {Record<string, any>} detail groups of one scope @param {Array<{id: string, label: string}>} groups
 */
export function statsRows(detail, groups) {
  const rows = [];
  for (const g of groups) {
    const d = detail && detail[g.id];
    if (!d) continue;
    for (const k of STAT_KEYS) {
      const s = d.stats && d.stats[k];
      rows.push({ id: `${g.id}/${k}`, group: g.label, groupId: g.id, metric: k === 'range' ? 'range (m)' : `${k} (m)`, n: d.n,
        mean: s ? s.mean : null, std: s ? s.std : null, p5: s ? s.p5 : null, p50: s ? s.p50 : null, p95: s ? s.p95 : null });
    }
  }
  return rows;
}

/** @param {ReturnType<typeof statsRows>} rows */
export function statsCsv(rows) {
  const head = ['group', 'metric', 'n', 'mean', 'std', 'p5', 'p50', 'p95'];
  const cell = (/** @type {any} */ v) => (v === null || v === undefined ? '' : typeof v === 'number' ? String(Math.round(v * 1e4) / 1e4) : `"${String(v).replace(/"/g, '""')}"`);
  return [head.join(','), ...rows.map((r) => [r.group, r.metric, r.n, r.mean, r.std, r.p5, r.p50, r.p95].map(cell).join(','))].join('\n');
}

/**
 * The share of points per FOV sector of every group (fc1 against radar-only).
 * @param {Record<string, any>} detail @param {Array<{id: string, label: string}>} groups @param {string[]} sectorNames
 */
export function fovRows(detail, groups, sectorNames) {
  return groups.filter((g) => detail && detail[g.id]).map((g) => ({ id: g.id, group: g.label, n: detail[g.id].n,
    shares: sectorNames.map((s) => (detail[g.id].fov[s] ? detail[g.id].fov[s].share : null)) }));
}

/**
 * Median-absolute-deviation outlier flags (modified z-score above ``k``, the spread at least 1 % of the median); nothing is flagged for fewer than 4 values.
 * @param {Array<number | null>} values @param {number} [k] @returns {boolean[]}
 */
export function robustOutliers(values, k = OUTLIER_K) {
  const xs = values.filter((v) => v !== null && Number.isFinite(v)).map(Number).sort((a, b) => a - b);
  if (xs.length < 4) return values.map(() => false);
  const med = quant(xs, 0.5);
  const mad = quant(xs.map((v) => Math.abs(v - med)).sort((a, b) => a - b), 0.5) * 1.4826;
  const iqr = (quant(xs, 0.75) - quant(xs, 0.25)) / 1.349;
  // a floor of 1 % of the median: sequences that differ by float noise are not outliers, and one different value among identical ones is
  const scale = Math.max(mad > 0 ? mad : iqr, 0.01 * Math.max(Math.abs(med), 1));
  return values.map((v) => v !== null && Number.isFinite(v) && Math.abs(Number(v) - med) / scale > k);
}

/** @param {number[]} sorted @param {number} q */
function quant(sorted, q) {
  const i = (sorted.length - 1) * q, lo = Math.floor(i), hi = Math.ceil(i);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (i - lo);
}

/**
 * The per-sequence overview of one group and one metric: p5 / p50 / p95 (and the run's) with outlier flags by the median.
 * @param {Array<{seq: string, frames: number, groups: Record<string, any>}>} overview
 * @param {{frames: number, groups: Record<string, any>} | null} runOverview
 * @param {string} gid @param {string} metric 'range' | 'x' | 'y' | 'z'
 */
export function overviewRows(overview, runOverview, gid, metric) {
  const rows = (overview || []).map((o) => {
    const g = o.groups[gid];
    const s = g && g.stats && g.stats[metric];
    return { seq: o.seq, frames: o.frames, n: g ? g.n : 0, p5: s ? s.p5 : null, p50: s ? s.p50 : null, p95: s ? s.p95 : null, mean: s ? s.mean : null,
      fov: g ? g.fov : {}, outlier: false, isRun: false };
  });
  const flags = robustOutliers(rows.map((r) => r.p50));
  rows.forEach((r, i) => { r.outlier = flags[i]; });
  if (runOverview && runOverview.groups[gid]) {
    const g = runOverview.groups[gid];
    const s = g.stats && g.stats[metric];
    rows.unshift({ seq: 'whole run', frames: runOverview.frames, n: g.n, p5: s ? s.p5 : null, p50: s ? s.p50 : null, p95: s ? s.p95 : null, mean: s ? s.mean : null,
      fov: g.fov, outlier: false, isRun: true });
  }
  return rows;
}

/**
 * Position of the p5..p95 strip of a row on a shared axis, in percent of the axis width.
 * @param {{p5: number | null, p50: number | null, p95: number | null}} r @param {number} lo @param {number} hi
 * @returns {{left: number, width: number, mid: number} | null}
 */
export function stripPos(r, lo, hi) {
  if (r.p5 === null || r.p50 === null || r.p95 === null || !(hi > lo)) return null;
  const f = (/** @type {number} */ v) => Math.min(100, Math.max(0, ((v - lo) / (hi - lo)) * 100));
  return { left: f(r.p5), width: Math.max(0.5, f(r.p95) - f(r.p5)), mid: f(r.p50) };
}

/** The shared axis of the strips. @param {Array<{p5: number | null, p95: number | null}>} rows @returns {[number, number]} */
export function stripAxis(rows) {
  let lo = Infinity, hi = -Infinity;
  for (const r of rows) {
    if (r.p5 !== null) lo = Math.min(lo, r.p5);
    if (r.p95 !== null) hi = Math.max(hi, r.p95);
  }
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [0, 1];
  const pad = (hi - lo) * 0.05 || 1;
  return [lo - pad, hi + pad];
}

// ------------------------------------------------------------------------------------------------ states

/**
 * What the tab shows instead of plots.
 * @param {{run: string | null, enabled: boolean | null, status: any, data: any, error: any, busy: boolean}} s
 * @returns {{kind: 'no_run' | 'off' | 'loading' | 'error' | 'no_tensors' | 'ready', text: string}}
 */
export function viewState(s) {
  if (!s.run) return { kind: 'no_run', text: 'Choose a run in the header.' };
  if (s.enabled === false) return { kind: 'off', text: 'The reference-point distribution is switched off (setting refpoints.enabled).' };
  if (s.error) return { kind: 'error', text: String((s.error && s.error.message) || s.error) };
  if (s.status && s.status.tensors === false) return { kind: 'no_tensors', text: 'No tensors in this run: q.ref_point is stored with the tensors (a slimmed run, or a capture without tensors).' };
  if (s.data && s.data.no_tensors) return { kind: 'no_tensors', text: 'No tensors in this run: q.ref_point is stored with the tensors (a slimmed run, or a capture without tensors).' };
  if (s.busy || !s.data) return { kind: 'loading', text: 'Computing the distribution…' };
  return { kind: 'ready', text: '' };
}

/** The lines under the plots: what was aggregated and what was missing. @param {any} doc @returns {string[]} */
export function dataLines(doc) {
  if (!doc || !doc.frames) return [];
  const f = doc.frames;
  const out = [`${f.with_ref} of ${f.total} frames aggregated${doc.params && doc.params.stride > 1 ? ` (every ${doc.params.stride}. frame)` : ''}, bin ${doc.params ? doc.params.bin_m : '?'} m.`];
  if (doc.params && doc.params.score_min !== null && doc.params.score_min !== undefined) out.push(`Only queries with a final-layer score of at least ${Number(doc.params.score_min).toFixed(2)}.`);
  if (doc.params && doc.params.include_parked) out.push('Parked radar slots are included (they sit at the origin).');
  return [...out, ...(doc.notes || [])];
}
