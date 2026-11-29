// @ts-check
/**
 * Sparse Internals: pure logic (no DOM). Assignment-matrix cells, histogram normalisation, layer x map grids,
 * DN error rows, factor distribution and planted-cause recovery rows. Unit-tested in tests/frontend/test_explain.js.
 */

/**
 * Heat cells of the Hungarian cost matrix (rows = slots, cols = GTs): normalised cost (0 = cheapest) and the
 * assigned flag. Missing (not stored) cells are null.
 * @param {any} matrix frame matching payload `.matrix`
 * @returns {{rows: any[], cols: any[], cells: ({v: number, t: number, assigned: boolean, terms: Record<string, number>} | null)[][], lo: number, hi: number}}
 */
export function assignmentCells(matrix) {
  const rows = (matrix && matrix.slots) || [];
  const cols = (matrix && matrix.gts) || [];
  let lo = Infinity, hi = -Infinity;
  for (const r of rows) for (const c of r.costs || []) if (c && Number.isFinite(c.total)) { lo = Math.min(lo, c.total); hi = Math.max(hi, c.total); }
  if (!Number.isFinite(lo)) { lo = 0; hi = 1; }
  if (hi - lo < 1e-9) hi = lo + 1;
  const cells = rows.map((r) => (r.costs || []).map((/** @type {any} */ c, /** @type {number} */ j) => {
    if (!c || !Number.isFinite(c.total)) return null;
    return { v: c.total, t: (c.total - lo) / (hi - lo), assigned: r.assigned !== null && r.assigned === cols[j].id, terms: c.terms || {} };
  }));
  return { rows, cols, cells, lo, hi };
}

/**
 * Histogram counts -> shares (per group), keeping the edges.
 * @param {Record<string, number[]>} byGroup
 * @returns {Record<string, number[]>}
 */
export function normaliseHists(byGroup) {
  /** @type {Record<string, number[]>} */
  const out = {};
  for (const [g, c] of Object.entries(byGroup || {})) {
    const n = c.reduce((a, b) => a + b, 0) || 1;
    out[g] = c.map((v) => v / n);
  }
  return out;
}

/**
 * Layer x map grid values (row-major) from a [L][M] array.
 * @param {number[][]} grid
 */
export function flattenGrid(grid) {
  const L = (grid || []).length;
  const M = L ? grid[0].length : 0;
  const values = [];
  let lo = Infinity, hi = -Infinity;
  for (let l = 0; l < L; l++) for (let m = 0; m < M; m++) {
    const v = Number(grid[l][m]);
    values.push(v);
    if (Number.isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  }
  return { rows: L, cols: M, values, lo: Number.isFinite(lo) ? lo : 0, hi: Number.isFinite(hi) ? hi : 1 };
}

/**
 * DN error table rows: one per class, error per noise bin and the error / noise ratio.
 * @param {any} dn run or frame DN summary {bins, by_class}
 */
export function dnRows(dn) {
  if (!dn || !dn.by_class) return [];
  return dn.by_class.map((/** @type {any} */ c) => ({
    cls: c.class_name ?? String(c.cls),
    cells: (c.bins || []).map((/** @type {any} */ b) => ({ n: b.n, err: b.err_m, noise: b.noise_m, ratio: b.err_m !== null && b.noise_m ? b.err_m / b.noise_m : null })),
    perLayer: c.per_layer_err_m || [],
  }));
}

/**
 * Top-factor distribution rows with shares and the measured fraction.
 * @param {{code: string, n: number, measured: number}[]} top
 */
export function factorDistribution(top) {
  const tot = (top || []).reduce((a, b) => a + b.n, 0) || 1;
  return (top || []).map((x) => ({ ...x, share: x.n / tot, measuredShare: x.n ? x.measured / x.n : 0 }));
}

/**
 * Planted-cause recovery rows (synthetic runs).
 * @param {any} planted internals `.planted`
 */
export function plantedRows(planted) {
  if (!planted || !planted.available) return [];
  return (planted.by_cause || []).map((/** @type {any} */ e) => ({
    cause: e.cause, factor: e.expected_factor, n: e.n, top1: e.top1, top2: e.top2,
    rate: e.n ? e.top1 / e.n : null,
    confused: Object.entries(e.confused_with || {}).map(([k, v]) => `${k} ×${v}`).join(', '),
  }));
}

/**
 * DN BEV items: noisy reference -> prediction segments with error, filtered by class / negative flag.
 * @param {any[]} queries frame DN queries @param {{cls?: number | null, negatives?: boolean}} [o]
 */
export function dnSegments(queries, o = {}) {
  return (queries || []).filter((q) => (o.negatives || !q.negative) && (o.cls === null || o.cls === undefined || q.cls === o.cls) && q.noisy_center && q.pred_center)
    .map((q) => ({ from: q.noisy_center, to: q.pred_center, group: q.group, negative: q.negative, err: q.err_m ? q.err_m[q.err_m.length - 1] : null, gt: q.gt_id, noise: q.noise_m }));
}
