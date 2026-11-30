// @ts-check
/**
 * Pure helpers of the Training timeline tab (js/tabs/ext/trainprobe.js): metric-over-steps series from the
 * /api/x/trainprobe timeline, step scrubber mapping, object-table sorting / filtering, recall sparklines, event
 * filtering, and the store patches that open a probe bundle in the normal tabs or start the W21 trace diff.
 * No DOM access here (unit-tested in tests/frontend/test_trainprobe.js).
 */

/** @param {any} v */
export function isNum(v) { return typeof v === 'number' && Number.isFinite(v); }

/** @param {any} obj @param {string} path */
export function getPath(obj, path) {
  let cur = obj;
  for (const k of path.split('.')) {
    if (cur === null || cur === undefined || typeof cur !== 'object') return null;
    cur = cur[k];
  }
  return cur === undefined ? null : cur;
}

/**
 * Series of a summary field over the probe steps.
 * @param {any[]} steps timeline rows ({step, summary})
 * @param {string} path e.g. 'recall', 'box.err_mean', 'contrib.shares.lidar'
 * @returns {Array<number | null>}
 */
export function seriesOf(steps, path) {
  return steps.map((r) => { const v = getPath(r.summary, path); return isNum(v) ? v : null; });
}

/**
 * All chart specs of the tab (title, series paths), resolved against the timeline.
 * @param {any} timeline {steps, classes}
 */
export function metricCharts(timeline) {
  const steps = timeline.steps || [];
  const x = steps.map((/** @type {any} */ r) => r.step);
  const classes = [...new Set(steps.flatMap((/** @type {any} */ r) => Object.keys((r.summary || {}).per_class || {})))];
  const kinds = [...new Set(steps.flatMap((/** @type {any} */ r) => Object.keys(getPath(r.summary, 'slots.by_kind') || {})))].sort();
  const groups = [...new Set(steps.flatMap((/** @type {any} */ r) => Object.keys(getPath(r.summary, 'contrib.shares') || {})))].sort();
  /** @param {string} name @param {string} path */
  const s = (name, path) => ({ name, values: seriesOf(steps, path) });
  return [
    { id: 'pr', title: 'Recall and precision', yMin: 0, yMax: 1, series: [s('recall', 'recall'), s('precision', 'precision')] },
    { id: 'errors', title: 'FP / FN count (probe set)', yMin: 0, series: [s('FP', 'fp'), s('FN', 'fn')] },
    { id: 'class', title: 'Recall per class', yMin: 0, yMax: 1, series: classes.map((c) => s(c, `per_class.${c}.recall`)) },
    { id: 'box', title: 'TP centre error (m) and mean TP score', yMin: 0,
      series: [s('err mean', 'box.err_mean'), s('err p90', 'box.err_p90'), s('TP score', 'box.score_mean')] },
    { id: 'slots', title: 'Slot usage: detections above threshold per slot group', yMin: 0,
      series: kinds.flatMap((k) => [s(`${k} TP`, `slots.by_kind.${k}.tp`), s(`${k} FP`, `slots.by_kind.${k}.fp`)]) },
    { id: 'contrib', title: 'Per-sensor contribution share of TP slots (last layer)', yMin: 0, yMax: 1,
      series: groups.map((g) => s(g, `contrib.shares.${g}`)),
      note: contribNote(steps) },
  ].map((c) => ({ ...c, x }));
}

/** @param {any[]} steps */
export function contribNote(steps) {
  const src = steps.map((r) => getPath(r.summary, 'contrib.source')).find((v) => v);
  if (!src) return 'no contribution tensors in these probes (needs explain contrib or level detailed)';
  return src === 'q.layer.contrib' ? 'exact q.layer.contrib on the explain frames (measured)'
    : 'normalised q.layer.sensor_norm (hypothesis, not an attribution)';
}

/**
 * Loss series of the linked training log restricted to totals (and LR on its own chart).
 * @param {any} losses /losses response
 */
export function lossSeries(losses) {
  if (!losses || !losses.log || !losses.series) return null;
  const lr = new Set(losses.lr || []);
  const names = Object.keys(losses.series);
  const main = names.filter((n) => !lr.has(n));
  return {
    x: losses.steps || [],
    loss: main.map((n) => ({ name: n.replace(/^train_/, ''), values: losses.series[n] })),
    lr: names.filter((n) => lr.has(n)).map((n) => ({ name: n, values: losses.series[n] })),
  };
}

/**
 * Index of the probe step nearest to `step` (ties -> earlier); -1 for an empty list.
 * @param {number[]} steps sorted
 * @param {number} step
 */
export function nearestStepIndex(steps, step) {
  if (!steps.length) return -1;
  let best = 0;
  for (let i = 1; i < steps.length; i++) if (Math.abs(steps[i] - step) < Math.abs(steps[best] - step)) best = i;
  return best;
}

export const TRACK_SORTS = {
  learned_late: 'learned late first',
  never: 'never learned first',
  flicker: 'most flicker first',
  final_recall: 'lowest final recall first',
  key: 'object id',
};

/**
 * Client-side sort (the backend sorts too; this keeps a re-sort instant).
 * @param {any[]} rows @param {string} sort
 */
export function sortTracks(rows, sort) {
  const r = [...rows];
  const key = (/** @type {any} */ x) => x.key || '';
  /** @type {Record<string, (a: any, b: any) => number>} */
  const cmp = {
    learned_late: (a, b) => (Number(a.learned_step == null) - Number(b.learned_step == null)) || ((b.learned_step || 0) - (a.learned_step || 0)) || key(a).localeCompare(key(b)),
    never: (a, b) => (Number(a.category !== 'never') - Number(b.category !== 'never')) || ((b.frames || 0) - (a.frames || 0)) || key(a).localeCompare(key(b)),
    flicker: (a, b) => ((b.crossings || 0) - (a.crossings || 0)) || key(a).localeCompare(key(b)),
    final_recall: (a, b) => ((isNum(a.final_recall) ? a.final_recall : 2) - (isNum(b.final_recall) ? b.final_recall : 2)) || key(a).localeCompare(key(b)),
    key: (a, b) => key(a).localeCompare(key(b)),
  };
  return r.sort(cmp[sort] || cmp.key);
}

/**
 * @param {any[]} rows
 * @param {{category?: string, cls?: string, text?: string}} f
 */
export function filterTracks(rows, f) {
  const t = (f.text || '').trim().toLowerCase();
  return rows.filter((x) => (!f.category || f.category === 'all' || x.category === f.category)
    && (!f.cls || f.cls === 'all' || x.cls_name === f.cls)
    && (!t || String(x.key).toLowerCase().includes(t)));
}

const BLOCKS = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

/**
 * Unicode sparkline of values in [0, 1] (null -> ·).
 * @param {Array<number | null>} values
 */
export function sparkline(values) {
  return values.map((v) => (isNum(v) ? BLOCKS[Math.max(0, Math.min(7, Math.round(/** @type {number} */ (v) * 7)))] : '·')).join('');
}

/** @param {any} row track row @returns {Array<number | null>} */
export function recallValues(row) { return (row.series || []).map((/** @type {any} */ s) => (isNum(s.recall) ? s.recall : null)); }

/** @param {any} site FP-site row: presence per step (1 present, 0 absent) */
export function presenceValues(site) { return (site.series || []).map((/** @type {any} */ s) => (s.n ? 1 : 0)); }

export const EVENT_KINDS = ['learned', 'fp_appeared', 'fp_disappeared', 'forgotten', 'never_learned'];

/**
 * @param {any[]} events
 * @param {{kinds?: Set<string>, lateOnly?: boolean, maxStep?: number | null}} f
 */
export function filterEvents(events, f) {
  return events.filter((e) => (!f.kinds || f.kinds.has(e.kind))
    && (!f.lateOnly || e.kind !== 'learned' || e.late || e.flicker)
    && (f.maxStep == null || e.step <= f.maxStep));
}

/**
 * Store patch that opens one probe bundle (run switch) at a frame, optionally selecting a GT or detection.
 * @param {{run: string, seq?: string | null, frame?: number | null, det?: number | null, gt?: number | null}} link
 */
export function openPatch(link) {
  /** @type {Record<string, any>} */
  const p = { run: link.run };
  if (link.seq) p.seq = link.seq;
  if (isNum(link.frame)) p.frame = link.frame;
  if (isNum(link.det)) { p.selectedDet = link.det; p.selectedGt = null; p.selectedQuery = null; p.selectedTrack = null; }
  else if (isNum(link.gt)) { p.selectedGt = link.gt; p.selectedDet = null; p.selectedQuery = null; p.selectedTrack = null; }
  return p;
}

/**
 * Patch for FP Backtrace in "diff vs run B" mode (W21): run A = the bundle where the object is detected.
 * Needs a detection id in run A; for a GT target the caller resolves the A-side detection first.
 * @param {{run_a: string, run_b: string, seq: string, frame: number, det: number}} t
 */
export function traceDiffPatch(t) {
  return { run: t.run_a, runB: t.run_b, seq: t.seq, frame: t.frame, selectedDet: t.det, selectedGt: null,
    selectedQuery: null, selectedTrack: null };
}

/**
 * Bundle (run key) of a step for a task from the /runs/<id> info.
 * @param {any} info @param {number} step @param {string} task
 */
export function runKeyOf(info, step, task) {
  const s = (info.steps || []).find((/** @type {any} */ x) => x.step === step);
  if (!s) return null;
  return s.bundles[task] || Object.values(s.bundles)[0] || null;
}

/** @param {number | null | undefined} v @param {number} [d] */
export function fmt(v, d = 3) { return isNum(v) ? Number(/** @type {number} */ (v).toFixed(d)).toString() : '—'; }

/** @param {number | null | undefined} a @param {number | null | undefined} b @param {number} [d] */
export function fmtDelta(a, b, d = 3) {
  if (!isNum(a) || !isNum(b)) return '—';
  const x = /** @type {number} */ (b) - /** @type {number} */ (a);
  return `${x > 0 ? '+' : ''}${Number(x.toFixed(d))}`;
}
