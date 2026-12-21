// @ts-check
/**
 * Run difference finder (Compare panel): pure logic, no DOM. Tested in tests/frontend/test_run_diff.js.
 * Backend: ext/run_diff.py, features/run_diff.md.
 */

export const BUTTON = 'Find the frames that differ most';
export const NOTE = 'Shows how much the detections of the two runs differ, not which run is better.';
export const HELP = /** @type {Record<string, string>} */ ({
  only_a: 'Detections of run A that run B has no detection near (same class, within the distance threshold)',
  only_b: 'Detections of run B that run A has no detection near',
  moved: 'Objects both runs detect, but with centres more than 5 cm apart',
  score: 'Only A + only B + class changes + for each matched object its centre distance divided by the distance threshold. Every object adds 0 to 1; 0 = identical detections',
});

/** Request body: the two runs and the header's thresholds (empty = the settings'). @param {string} a @param {string} b @param {{scoreThr?: any, distThr?: any}} [thr] */
export function requestBody(a, b, thr) {
  /** @type {Record<string, any>} */ const body = { a, b };
  if (thr && thr.scoreThr !== undefined && thr.scoreThr !== null && thr.scoreThr !== '') body.score_thr = thr.scoreThr;
  if (thr && thr.distThr !== undefined && thr.distThr !== null && thr.distThr !== '') body.dist_thr = thr.distThr;
  return body;
}

/** The table rows (already ranked by the backend). @param {any} doc */
export function rowsOf(doc) {
  return ((doc && doc.top) || []).map((/** @type {any} */ r) => ({
    key: `${r.seq}#${r.frame}`, seq: r.seq, frame: r.frame, only_a: r.only_a, only_b: r.only_b,
    moved: r.moved, class_changed: r.class_changed || 0, moved_mean: r.moved_mean || 0, score: r.score,
  }));
}

/** What a click on a row (or a timeline bar) does to the store: show that frame. @param {{seq: string, frame: number}} r */
export function framePatch(r) { return { seq: r.seq, frame: r.frame }; }

/** Bars of one sequence: height 0..1 relative to the largest score of the whole result. @param {any} doc */
export function timelines(doc) {
  const max = Math.max(0, ...((doc && doc.sequences) || []).flatMap((/** @type {any} */ s) => s.series.map((/** @type {number[]} */ p) => p[1])));
  return ((doc && doc.sequences) || []).map((/** @type {any} */ s) => ({
    seq: s.seq, bars: s.series.map((/** @type {number[]} */ p) => ({ frame: p[0], score: p[1], height: max > 0 ? p[1] / max : 0 })),
  }));
}

/** One line over the whole run. @param {any} doc */
export function totalsLine(doc) {
  const t = doc && doc.totals;
  if (!t) return '';
  if (!t.differing) return `The detections are identical in all ${t.frames} shared frames.`;
  return `${t.differing} of ${t.frames} shared frames differ: ${t.only_a} only in A, ${t.only_b} only in B, ${t.moved} moved, ${t.class_changed} changed class.`;
}

/** Plain words for a failed request. @param {any} err */
export function errorText(err) {
  const msg = err && err.message ? String(err.message) : String(err);
  if (err && err.status === 404 && /switched off|run_diff/.test(msg)) return 'This feature is switched off (setting run_diff.enabled).';
  return msg;
}
