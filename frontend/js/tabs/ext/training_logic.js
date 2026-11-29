// @ts-check
/**
 * Training & Loss tab: pure helpers (no DOM), unit-tested in tests/frontend/test_training.js.
 * Axis ticks (linear / log), number formatting, sub-loss labels and families, filters, alert ordering,
 * series selection from an analysis payload (backend/gtdebug_backend/training_logs/analysis.py) and a
 * tiny safe markdown tokenizer for study-doc sections.
 */

/** Distinct series colours (dark theme friendly). */
export const COLORS = ['#4ea1ff', '#ffa94d', '#3ecf8e', '#ff6b9a', '#c58cff', '#ffd166', '#5ad1e6', '#b0b8c4',
  '#ff5c5c', '#a3d977', '#e7a6ff', '#7cc4ff', '#f78c6c', '#89ddff', '#c3e88d', '#ffcb6b'];

/** @param {number} i */
export function colorAt(i) { return COLORS[((i % COLORS.length) + COLORS.length) % COLORS.length]; }

/** @param {any} v @returns {v is number} */
export function isNum(v) { return typeof v === 'number' && Number.isFinite(v); }

/**
 * Compact number: 3 significant digits, exponent for very small / large values.
 * @param {number | null | undefined} v
 */
export function fmtNum(v) {
  if (!isNum(v)) return '—';
  if (v === 0) return '0';
  const a = Math.abs(v);
  if (a < 1e-3 || a >= 1e5) return v.toExponential(2).replace('e+', 'e');
  return String(Number(v.toPrecision(3)));
}

/** Step label: 12500 -> "12.5k". @param {number} s */
export function fmtStep(s) {
  if (!isNum(s)) return '—';
  const a = Math.abs(s);
  if (a >= 1e6) return `${Number((s / 1e6).toPrecision(3))}M`;
  if (a >= 1e3) return `${Number((s / 1e3).toPrecision(3))}k`;
  return String(Math.round(s));
}

/** @param {number | null | undefined} v @param {number} [d] */
export function fmtShare(v, d = 1) { return isNum(v) ? `${(v * 100).toFixed(d)}%` : '—'; }

/**
 * Finite extent of several series; for log axes only positive values count.
 * @param {Array<ArrayLike<number | null>>} arrays
 * @param {boolean} [log]
 * @returns {[number, number] | null}
 */
export function extent(arrays, log = false) {
  let lo = Infinity, hi = -Infinity;
  for (const a of arrays) for (let i = 0; i < a.length; i++) {
    const v = a[i];
    if (!isNum(v) || (log && v <= 0)) continue;
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  if (!Number.isFinite(lo)) return null;
  if (lo === hi) {
    if (log) return [lo / 2, hi * 2];
    const pad = Math.abs(lo) * 0.1 || 1;
    return [lo - pad, hi + pad];
  }
  return [lo, hi];
}

/**
 * "Nice" linear ticks covering [lo, hi].
 * @param {number} lo @param {number} hi @param {number} [n] target count
 * @returns {number[]}
 */
export function linTicks(lo, hi, n = 4) {
  if (!(hi > lo)) return [lo];
  const raw = (hi - lo) / Math.max(1, n);
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const norm = raw / mag;
  const step = (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
  const out = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step) out.push(Number(v.toPrecision(12)));
  return out;
}

/**
 * Log ticks: powers of ten inside [lo, hi]; adds 2x and 5x when fewer than 3 decades.
 * @param {number} lo @param {number} hi
 * @returns {number[]}
 */
export function logTicks(lo, hi) {
  if (!(lo > 0) || !(hi > lo)) return lo > 0 ? [lo] : [];
  const a = Math.floor(Math.log10(lo)), b = Math.ceil(Math.log10(hi));
  const out = [];
  const mults = b - a < 3 ? [1, 2, 5] : [1];
  for (let e = a; e <= b; e++) for (const m of mults) {
    const v = m * Math.pow(10, e);
    if (v >= lo * (1 - 1e-9) && v <= hi * (1 + 1e-9)) out.push(Number(v.toPrecision(12)));
  }
  if (out.length < 2) return [lo, hi];
  return out;
}

/**
 * Short label for a sub-loss row: "d2 dn_cls", "cam0 centerness", "radar z_center", "occ mid_semantic".
 * @param {{name: string, task?: string}} row
 */
export function subLabel(row) {
  const n = row.name || '';
  let m = /^d(\d+)_(dn_)?loss_(\w+)$/.exec(n);
  if (m) return `d${m[1]} ${m[2] ? 'dn_' : ''}${m[3]}`;
  m = /^camera_head_(\d+)_(\w+?)(_loss)?$/.exec(n);
  if (m) return `cam${m[1]} ${m[2]}`;
  m = /^radar_head_(\w+?)(_loss)?$/.exec(n);
  if (m) return `radar ${m[1]}`;
  const base = n.replace(/_loss$/, '');
  return row.task && row.task !== 'multiviewbox3d_embd' && row.task !== 'task' ? `${row.task.slice(0, 3)} ${base}` : base;
}

/**
 * Family key used for filtering: the loss kind for SD per-layer terms, 'camera_head' / 'radar_head', else the task.
 * @param {{name: string, task: string, kind?: string, layer?: number | null}} row
 */
export function familyOf(row) {
  if (row.layer !== null && row.layer !== undefined && row.kind) return row.kind;
  if (row.kind === 'camera_head' || row.kind === 'radar_head') return row.kind;
  return row.task;
}

/**
 * Families present in the rows, in a stable order.
 * @param {Array<any>} rows
 * @returns {string[]}
 */
export function families(rows) {
  const order = ['loss_cls', 'loss_bbox', 'dn_loss_cls', 'dn_loss_bbox', 'loss_proj', 'camera_head', 'radar_head'];
  const set = new Set(rows.map(familyOf));
  return [...order.filter((f) => set.has(f)), ...[...set].filter((f) => !order.includes(f)).sort()];
}

/**
 * Filter sub-loss rows by family / layer ('all' passes everything).
 * @param {Array<any>} rows @param {{family?: string, layer?: string}} f
 */
export function filterRows(rows, f) {
  return rows.filter((r) => (!f.family || f.family === 'all' || familyOf(r) === f.family)
    && (!f.layer || f.layer === 'all' || String(r.layer) === f.layer));
}

/** Severity order high > warn > info, then id. @param {Array<{severity: string, id: string}>} alerts */
export function sortAlerts(alerts) {
  const rank = /** @type {Record<string, number>} */ ({ high: 0, warn: 1, info: 2 });
  return [...alerts].sort((a, b) => (rank[a.severity] ?? 3) - (rank[b.severity] ?? 3) || a.id.localeCompare(b.id));
}

/** Badge kind for an alert severity. @param {string} sev */
export function severityKind(sev) { return sev === 'high' ? 'fp' : sev === 'warn' ? 'warn' : 'info'; }

/**
 * Line-chart series of one derived quantity for the given rows.
 * @param {any} analysis payload of /api/x/training/logs/<name>/analysis
 * @param {'L' | 's' | 's_eq' | 'eff' | 'share' | 'q_smooth'} key
 * @param {Array<any>} rows sub-loss rows (filtered)
 * @param {{dash?: number[], suffix?: string}} [o]
 * @returns {Array<{name: string, values: Array<number | null>, color: string, dash?: number[]}>}
 */
export function seriesFor(analysis, key, rows, o = {}) {
  const src = (analysis && analysis.series && analysis.series[key]) || {};
  const all = (analysis && analysis.sublosses) || [];
  return rows.filter((r) => src[r.id]).map((r) => ({
    name: subLabel(r) + (o.suffix || ''),
    values: src[r.id],
    color: colorAt(all.findIndex((/** @type {any} */ x) => x.id === r.id)),
    dash: o.dash,
  }));
}

/**
 * Family share series plus the equilibrium share of each family (for the legend).
 * @param {any} analysis
 */
export function familyShareSeries(analysis) {
  const gs = (analysis && analysis.series && analysis.series.group_share) || {};
  const gt = (analysis && analysis.group_tail) || {};
  return Object.keys(gs).map((g, i) => ({
    name: `${g} (eq ${fmtShare(gt[g] && gt[g].share_at_equilibrium, 0)})`,
    values: gs[g], color: colorAt(i), eq: gt[g] ? gt[g].share_at_equilibrium : null,
  }));
}

/**
 * Equilibrium status of a sub-loss row: 'eq' (q within the band), 'low' (q below), 'high' (q above), 'na'.
 * @param {{tail: {q: number | null}}} row @param {[number, number]} [band]
 */
export function eqStatus(row, band = [0.4, 0.625]) {
  const q = row && row.tail ? row.tail.q : null;
  if (!isNum(q)) return 'na';
  if (q < band[0]) return 'low';
  if (q > band[1]) return 'high';
  return 'eq';
}

/**
 * Index of the x position nearest to px in a sorted numeric array.
 * @param {ArrayLike<number>} xs @param {number} x
 */
export function nearestIndex(xs, x) {
  let lo = 0, hi = xs.length - 1;
  if (hi < 0) return -1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (xs[mid] < x) lo = mid; else hi = mid;
  }
  return Math.abs(xs[lo] - x) <= Math.abs(xs[hi] - x) ? lo : hi;
}

/**
 * Minimal markdown tokenizer for study sections -> blocks rendered with textContent (no HTML injection).
 * Supports headings, fenced code, tables (kept as rows of cells), list items, paragraphs, `code` and **bold** spans.
 * @param {string} md
 * @returns {Array<{type: 'h' | 'code' | 'table' | 'li' | 'p', level?: number, text?: string, rows?: string[][]}>}
 */
export function mdBlocks(md) {
  /** @type {Array<any>} */
  const out = [];
  const lines = String(md || '').split(/\r?\n/);
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (/^\s*```/.test(line)) {
      const buf = [];
      i++;
      while (i < lines.length && !/^\s*```/.test(lines[i])) buf.push(lines[i++]);
      i++;
      out.push({ type: 'code', text: buf.join('\n') });
      continue;
    }
    let m = /^(#{1,6})\s+(.*)$/.exec(line);
    if (m) { out.push({ type: 'h', level: m[1].length, text: m[2] }); i++; continue; }
    if (/^\s*\|/.test(line)) {
      const rows = [];
      while (i < lines.length && /^\s*\|/.test(lines[i])) {
        const cells = lines[i].trim().replace(/^\||\|$/g, '').split('|').map((c) => c.trim());
        if (!cells.every((c) => /^:?-{2,}:?$/.test(c))) rows.push(cells);
        i++;
      }
      out.push({ type: 'table', rows });
      continue;
    }
    m = /^\s*(?:[-*]|\d+\.)\s+(.*)$/.exec(line);
    if (m) { out.push({ type: 'li', text: m[1] }); i++; continue; }
    if (!line.trim()) { i++; continue; }
    const buf = [line.trim()];
    i++;
    while (i < lines.length && lines[i].trim() && !/^(#{1,6}\s|\s*```|\s*\||\s*(?:[-*]|\d+\.)\s)/.test(lines[i])) buf.push(lines[i++].trim());
    out.push({ type: 'p', text: buf.join(' ') });
  }
  return out;
}

/**
 * Split inline text into spans: plain, `code`, **bold**.
 * @param {string} text
 * @returns {Array<{t: 'text' | 'code' | 'b', v: string}>}
 */
export function inlineSpans(text) {
  /** @type {Array<{t: 'text' | 'code' | 'b', v: string}>} */
  const out = [];
  const re = /`([^`]+)`|\*\*([^*]+)\*\*/g;
  let last = 0;
  let m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push({ t: 'text', v: text.slice(last, m.index) });
    out.push(m[1] !== undefined ? { t: 'code', v: m[1] } : { t: 'b', v: m[2] });
    last = re.lastIndex;
  }
  if (last < text.length) out.push({ t: 'text', v: text.slice(last) });
  return out;
}
