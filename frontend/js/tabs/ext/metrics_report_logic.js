// @ts-check
/** The button "Report" of the metrics (Query & Cohorts, data source "sensor state"), without a DOM. Tests: tests/frontend/test_metrics_report.js. */

/**
 * What is asked: a page about run A alone, or, with two runs, about B compared with A (the workbench reads every difference as B minus A).
 * @param {{a: string, b: string, set?: string}} st @param {string} client
 */
export function reportRequest(st, client) {
  return { ...(st.b ? { run: st.b, baseline: st.a } : { run: st.a, baseline: '' }), sensor_set: st.set || '', client };
}

/** What the answer depends on: another choice makes a page that is shown an old one. @param {{a: string, b: string, set?: string}} st */
export const reportKey = (st) => JSON.stringify([st.a, st.b, st.set || '']);

/** @param {{match_set_id: string, run_name: string}[]} sets @param {string} id */
const nameOf = (sets, id) => { const m = /** @type {any} */ (sets.find((x) => x.match_set_id === id)); return m ? m.label || m.run_name : 'this run'; };

/** The run the page is about. @param {{a: string, b: string}} st @param {any[]} sets */
export const reportRun = (st, sets) => nameOf(sets, st.b || st.a);

/** The tooltip. @param {{a: string, b: string}} st @param {any[]} sets */
export function reportTitle(st, sets) {
  return st.b ? `Report of ${nameOf(sets, st.b)}, compared with ${nameOf(sets, st.a)}`
    : 'One page about this run: what was evaluated, the numbers with their intervals, weak spots and causes. For a colleague; you can save or print it.';
}
