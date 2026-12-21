// @ts-check
/**
 * manifest.reference_metrics (schema 1.5, `run_capture --reference-metrics`): the reference's own DetectionMetric
 * (nuScenes protocol) on the captured frames, per FOV sector. Pure helpers for the Overview card; the numbers are shown
 * labelled "reference evaluator" next to the workbench's own matcher, which is a separate implementation.
 */

/**
 * Headline columns, the keys the reference's DetectionEval.run() really returns per evaluation subset
 * (the reference detection metric, S7 in integrations/gtwb_integ_ref/SOURCES.md: `all.mAP`, `all.m<ERR>` with ERR in ATE ASE AOE AVE AAE
 * (+ the state errors), `<class>.AP`, `<class>.num_samples`). There is no NDS key. Metric values are not per class here:
 * `all.*` is the mean over classes.
 */
export const HEADLINE = [['all.mAP', 'mAP'], ['all.mATE', 'mATE'], ['all.mASE', 'mASE'], ['all.mAOE', 'mAOE'],
  ['all.mAVE', 'mAVE'], ['all.mAAE', 'mAAE'], ['all.num_samples', 'GT boxes']];

/** @param {any} v */
const isNum = (v) => typeof v === 'number' && Number.isFinite(v);

/**
 * @typedef {{sector: string, subset: string, values: Record<string, number | null>, n: number}} RefRow
 * @typedef {{columns: {key: string, label: string}[], rows: RefRow[], errors: string[], forwards: number | null, threshold: number | null}} RefTable
 */

/**
 * Rows (sector x evaluation subset) and the columns to show. Sectors in manifest order, `all` first.
 * @param {any} rm manifest.reference_metrics @returns {RefTable | null} null when the run has none
 */
export function referenceTable(rm) {
  if (!rm || typeof rm !== 'object' || !rm.sectors || typeof rm.sectors !== 'object') return null;
  /** @type {RefRow[]} */ const rows = [];
  const names = Object.keys(rm.sectors).sort((a, b) => (a === 'all' ? -1 : b === 'all' ? 1 : 0));
  for (const sector of names) {
    const subsets = rm.sectors[sector];
    if (!subsets || typeof subsets !== 'object') continue;
    for (const [subset, metrics] of Object.entries(subsets)) {
      if (!metrics || typeof metrics !== 'object') continue;
      const values = /** @type {Record<string, number | null>} */ ({});
      for (const [k, v] of Object.entries(metrics)) if (isNum(v)) values[k] = /** @type {number} */ (v);
      rows.push({ sector, subset, values, n: Object.keys(values).length });
    }
  }
  const have = new Set(rows.flatMap((r) => Object.keys(r.values)));
  /** @type {{key: string, label: string}[]} */ let columns = [];
  for (const [key, label] of HEADLINE) if (have.has(key) && !columns.some((c) => c.label === label)) columns.push({ key, label });
  if (!columns.length) columns = [...have].sort().slice(0, 6).map((key) => ({ key, label: key }));
  const errors = rm.errors && typeof rm.errors === 'object' ? Object.entries(rm.errors).map(([k, v]) => `${k}: ${v}`) : [];
  return { columns, rows, errors, forwards: isNum(rm.forwards) ? rm.forwards : null, threshold: isNum(rm.score_threshold) ? rm.score_threshold : null };
}

/** A metric value for a cell. @param {number | null | undefined} v */
export function fmtMetric(v) {
  return isNum(v) ? (Math.abs(/** @type {number} */ (v)) >= 100 ? /** @type {number} */ (v).toFixed(0) : /** @type {number} */ (v).toFixed(3)) : '—';
}
