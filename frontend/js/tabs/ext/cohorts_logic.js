// @ts-check
/**
 * Pure logic of the Query & Cohorts tab (no DOM): deep links, result shaping, metric tables, formatting.
 * Tested in tests/frontend/test_cohorts.js.
 */

/**
 * @typedef {Object} LinkDefaults
 * @property {string | null} [model]     run id used when the row has no model column
 * @property {number | null} [scoreThr]
 * @property {number | null} [distThr]
 */

/** Columns that name the run of a row, in priority order. */
export const MODEL_COLUMNS = ['model_id', 'tp_model', 'fn_model', 'run'];

/**
 * Workbench deep link (#/investigation?run=..&seq=..&frame=..&det=..) for a result row, or null when the row has no
 * sequence/frame or no run can be determined.
 * @param {Record<string, any>} row
 * @param {LinkDefaults} [d]
 * @returns {string | null}
 */
export function linkForRow(row, d = {}) {
  if (!row) return null;
  const seq = row.seq_id ?? row.seq;
  const frame = row.frame_index ?? row.frame;
  if (seq === undefined || seq === null || frame === undefined || frame === null || !Number.isFinite(Number(frame))) return null;
  let run = null;
  for (const c of MODEL_COLUMNS) if (row[c] !== undefined && row[c] !== null && row[c] !== '') { run = String(row[c]); break; }
  if (!run) run = d.model || null;
  if (!run) return null;
  return investigationLink({ run, seq: String(seq), frame: Number(frame), det: numOrNull(row.det_id), gt: row.det_id === undefined || row.det_id === null ? numOrNull(row.gt_id) : null, scoreThr: d.scoreThr ?? null, distThr: d.distThr ?? null });
}

/** @param {any} v */
function numOrNull(v) {
  if (v === undefined || v === null || v === '') return null;
  const n = Number(v);
  return Number.isInteger(n) ? n : null;
}

/**
 * @param {{run: string, seq: string, frame: number, det?: number | null, gt?: number | null, runB?: string | null, scoreThr?: number | null, distThr?: number | null}} o
 */
export function investigationLink(o) {
  const p = [`run=${encodeURIComponent(o.run)}`, `seq=${encodeURIComponent(o.seq)}`, `frame=${Math.trunc(o.frame)}`];
  if (o.det !== null && o.det !== undefined) p.push(`det=${o.det}`);
  if (o.gt !== null && o.gt !== undefined) p.push(`gt=${o.gt}`);
  if (o.runB) p.push(`runB=${encodeURIComponent(o.runB)}`);
  if (o.scoreThr !== null && o.scoreThr !== undefined) p.push(`score=${o.scoreThr}`);
  if (o.distThr !== null && o.distThr !== undefined) p.push(`dist=${o.distThr}`);
  return `#/investigation?${p.join('&')}`;
}

/**
 * @param {string[]} columns
 * @param {any[][]} rows
 * @returns {Record<string, any>[]}
 */
export function rowsToObjects(columns, rows) {
  return rows.map((r) => {
    /** @type {Record<string, any>} */
    const o = {};
    columns.forEach((c, i) => { o[c] = r[i]; });
    return o;
  });
}

/** True when rows of this result can carry deep links. @param {string[]} columns */
export function hasLinkColumns(columns) {
  const s = new Set(columns);
  return (s.has('seq_id') || s.has('seq')) && (s.has('frame_index') || s.has('frame'));
}

/** @param {any} v @param {number} [digits] */
export function fmtCell(v, digits = 4) {
  if (v === null || v === undefined) return 'NULL';
  if (typeof v === 'number') {
    if (Number.isInteger(v)) return String(v);
    if (!Number.isFinite(v)) return String(v);
    const a = Math.abs(v);
    if (a !== 0 && (a < 1e-3 || a >= 1e6)) return v.toExponential(2);
    return String(Number(v.toFixed(digits)));
  }
  return String(v);
}

/** @param {number | null | undefined} v @param {number} [digits] */
export function fmtNum(v, digits = 3) {
  return v === null || v === undefined || !Number.isFinite(v) ? '—' : v.toFixed(digits);
}

/** @param {number[] | null | undefined} ci @param {number} [digits] */
export function fmtCI(ci, digits = 3) {
  if (!ci || ci.length !== 2) return '—';
  return `[${ci[0].toFixed(digits)}, ${ci[1].toFixed(digits)}]`;
}

/** @param {number | null | undefined} v */
export function fmtSigned(v, digits = 3) {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  return (v > 0 ? '+' : '') + v.toFixed(digits);
}

/**
 * Comparison table of a cohort-eval response: [{metric, values: [string per model], delta: string | null, better}].
 * `better` is 'up' / 'down' for the candidate (last model) vs the baseline (first model), or null.
 * @param {any} res cohort-eval response
 */
export function metricRows(res) {
  const ms = (res && res.models) || [];
  /** @type {Array<[string, (m: any) => number | null, (m: any) => string, 'high' | 'low' | null]>} */
  const defs = [
    ['GT boxes', (m) => m.n_gt, (m) => String(m.n_gt), null],
    ['TP', (m) => m.tp, (m) => String(m.tp), 'high'],
    ['FN', (m) => m.fn, (m) => String(m.fn), 'low'],
    ['FP (restricted)', (m) => m.fp, (m) => String(m.fp), 'low'],
    ['Recall', (m) => m.recall, (m) => `${fmtNum(m.recall)} ${fmtCI(m.recall_ci95)}`, 'high'],
    ['Precision', (m) => m.precision, (m) => `${fmtNum(m.precision)} ${fmtCI(m.precision_ci95)}`, 'high'],
    ['FP per frame', (m) => m.fp_per_frame, (m) => fmtNum(m.fp_per_frame), 'low'],
    ['Loc. error mean / p90 (m)', (m) => m.loc_err_m.mean, (m) => `${fmtNum(m.loc_err_m.mean)} / ${fmtNum(m.loc_err_m.p90)}`, 'low'],
    ['Vel. error mean (m/s)', (m) => m.vel_err_m_s.mean, (m) => fmtNum(m.vel_err_m_s.mean), 'low'],
    ['Yaw error mean (deg)', (m) => m.yaw_err_deg.mean, (m) => fmtNum(m.yaw_err_deg.mean, 2), 'low'],
    ['Size error mean (1 - IoU)', (m) => m.size_err.mean, (m) => fmtNum(m.size_err.mean), 'low'],
    ['Tracks MT / PT / ML', (m) => m.tracking.mostly_tracked, (m) => `${m.tracking.mostly_tracked} / ${m.tracking.partially_tracked} / ${m.tracking.mostly_lost}`, 'high'],
    ['Track coverage (mean)', (m) => m.tracking.mean_coverage, (m) => fmtNum(m.tracking.mean_coverage), 'high'],
    ['Fragmentations', (m) => m.tracking.fragmentations, (m) => String(m.tracking.fragmentations), 'low'],
    ['ID switches', (m) => m.tracking.id_switches, (m) => String(m.tracking.id_switches), 'low'],
  ];
  return defs.map(([metric, num, txt, dir]) => {
    const vals = ms.map((m) => { try { return txt(m); } catch { return '—'; } });
    let delta = null;
    /** @type {'up' | 'down' | null} */
    let better = null;
    if (ms.length >= 2) {
      const a = safe(() => num(ms[0]));
      const b = safe(() => num(ms[ms.length - 1]));
      if (a !== null && b !== null) {
        const dd = b - a;
        delta = Number.isInteger(a) && Number.isInteger(b) ? fmtSigned(dd, 0) : fmtSigned(dd);
        if (dir && dd !== 0) better = (dir === 'high') === dd > 0 ? 'up' : 'down';
      }
    }
    return { metric, values: vals, delta, better };
  });
}

/** @param {() => any} f */
function safe(f) {
  try {
    const v = f();
    return typeof v === 'number' && Number.isFinite(v) ? v : null;
  } catch {
    return null;
  }
}

/**
 * Category counts -> sorted bars with shares.
 * @param {Record<string, number>} cats
 * @returns {Array<{key: string, n: number, share: number}>}
 */
export function categoryBars(cats) {
  const entries = Object.entries(cats || {});
  const total = entries.reduce((a, [, n]) => a + n, 0);
  return entries.map(([key, n]) => ({ key, n, share: total ? n / total : 0 })).sort((a, b) => b.n - a.n || a.key.localeCompare(b.key));
}

/** SQL that lists the cohort's objects. @param {string} where */
export function cohortSql(where) {
  const w = (where || '').trim() || '1';
  return `SELECT obj_key, seq_id, frame_index, gt_id, class, distance_m, azimuth_deg, side, cams_visible\nFROM object_state\nWHERE ignore = 0 AND (${w})\nORDER BY seq_id, frame_index, gt_id`;
}

/**
 * Pull a cohort predicate out of `SELECT ... FROM object_state WHERE <expr> [ORDER BY|LIMIT|GROUP BY ...]`, or null.
 * @param {string} sql
 */
export function whereFromSql(sql) {
  const m = /\bfrom\s+object_state\s+(?:as\s+)?(?:o\s+)?where\s+([\s\S]+)$/i.exec(sql || '');
  if (!m) return null;
  let w = m[1];
  const cut = /\b(order\s+by|group\s+by|limit|having|union|window)\b/i.exec(w);
  if (cut) w = w.slice(0, cut.index);
  w = w.replace(/;\s*$/, '').trim();
  w = w.replace(/^ignore\s*=\s*0\s+and\s+/i, '');
  return w || null;
}

/** Saved-cohort id from a title (backend rule ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$). @param {string} title */
export function cohortId(title) {
  const s = (title || '').toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_+|_+$/g, '').slice(0, 60);
  return s ? (/^[a-z0-9]/.test(s) ? s : 'c' + s) : 'cohort';
}

/**
 * Insert text into a string at a selection; returns the new value and caret.
 * @param {string} value @param {number} start @param {number} end @param {string} text
 */
export function insertAt(value, start, end, text) {
  const s = Math.max(0, Math.min(start, value.length));
  const e = Math.max(s, Math.min(end, value.length));
  return { value: value.slice(0, s) + text + value.slice(e), caret: s + text.length };
}

/** CSV text of a result. @param {string[]} columns @param {any[][]} rows */
export function toCsv(columns, rows) {
  /** @param {any} v */
  const q = (v) => {
    if (v === null || v === undefined) return '';
    const s = String(v);
    return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  return [columns.map(q).join(','), ...rows.map((r) => r.map(q).join(','))].join('\n') + '\n';
}

/**
 * Group example queries by category, keeping order.
 * @param {Array<{id: string, category?: string, title: string, sql: string, where?: string}>} examples
 */
export function groupExamples(examples) {
  /** @type {Map<string, typeof examples>} */
  const m = new Map();
  for (const e of examples || []) {
    const c = e.category || 'other';
    if (!m.has(c)) m.set(c, []);
    /** @type {any} */ (m.get(c)).push(e);
  }
  return [...m.entries()].map(([category, items]) => ({ category, items }));
}

/**
 * Concentration bins worth showing: lift > 1 with at least `minFp` FPs, sorted by lift.
 * @param {any} conc forensics.concentrations
 * @param {number} [minFp]
 */
export function topConcentrations(conc, minFp = 3) {
  const out = [];
  for (const f of (conc && conc.features) || []) {
    for (const b of f.bins || []) if (b.fp >= minFp && b.lift !== null && b.lift > 1) out.push({ feature: f.feature, ...b });
  }
  return out.sort((a, b) => b.lift - a.lift || b.fp - a.fp);
}
