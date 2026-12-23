// @ts-check
/**
 * The weak spot finder (Query & Cohorts, sensor state): everything without a DOM. The module ranks and confirms; here the answer is shaped for
 * reading: which rows a tab shows, bar sizes, plain-English marks, the next step of a click. Tests: tests/frontend/test_metrics_weak.js.
 */
import { whyParts, num } from './metrics_logic.js';

/** Tabs in the order they are offered; a tab with nothing to show is left out. @param {any} doc the answer @returns {{id: string, label: string, n: number}[]} */
export function tabsOf(doc) {
  const cmp = doc.compare;
  const out = [];
  if (doc.misses) out.push({ id: 'misses', label: 'Missed', n: doc.misses.rows.length });
  if (doc.false) out.push({ id: 'false', label: 'False boxes', n: doc.false.rows.length });
  if (cmp && cmp.misses) out.push({ id: 'changed', label: 'Better or worse', n: cmp.misses.rows.filter((/** @type {any} */ r) => r.verdict !== 'no clear change').length });
  if (cmp && cmp.misses) out.push({ id: 'fixed', label: 'Fixed and broken', n: cmp.misses.fixed_broken.fixed.total + cmp.misses.fixed_broken.broken.total });
  return out;
}

/** Why a list has no row, in the words of both views. @param {any} doc the answer @param {'misses' | 'false'} kind */
export function noRowsText(doc, kind) {
  return `No situation has enough ${kind === 'misses' ? 'labels' : 'boxes'} (the minimum is ${doc.settings.min_labels} in ${doc.data.hint_only ? 'any' : doc.settings.min_recordings} recordings) and costs something.`;
}

/** The largest cost of a list, the length of a full bar. @param {any[]} rows */
export function costScale(rows) {
  return Math.max(1, ...rows.map((r) => (Number.isFinite(r.cost) ? r.cost : 0)));
}

/** Width of a cost bar from 0 to 1; a cost under 0 is an empty bar. @param {number | null} cost @param {number} scale */
export function barShare(cost, scale) {
  return typeof cost === 'number' && Number.isFinite(cost) && cost > 0 ? Math.min(1, cost / scale) : 0;
}

/** The mark of a row, in words and a sign (never colour alone). @param {boolean | null} confirmed */
export function mark(confirmed) {
  if (confirmed === true) return { sign: '✓', text: 'confirmed', title: 'The second half of the recordings shows it too (interval above 0).' };
  if (confirmed === false) return { sign: '?', text: 'not confirmed', title: 'The second half of the recordings does not show it clearly. Treat it as a guess.' };
  return { sign: '–', text: 'only a hint', title: 'Too few recordings to split them in two halves: nothing is confirmed.' };
}

/** @param {any} r a row of the misses or false list */
export function costText(r) {
  const unit = r.false_boxes !== undefined ? 'false boxes' : 'misses';
  const iv = r.cost_interval ? ` (${num(r.cost_interval[0], 0)} to ${num(r.cost_interval[1], 0)})` : '';
  return `${num(r.cost, 0)} ${unit} more than similar objects${iv}`;
}

/** The second line of a miss row, or of a false-box row. @param {any} r */
export function detailText(r) {
  const where = `${r.n.toLocaleString('en-US')} ${r.false_boxes !== undefined ? 'boxes' : 'labels'} in ${r.recordings} recordings`;
  if (r.false_boxes !== undefined) {
    return `${r.per_100_frames === null ? '–' : num(r.per_100_frames, 1)} false boxes per 100 frames · ${num(100 * (r.share_of_all_false || 0), 0)} % of all false boxes · `
      + `${r.episodes === null ? 'no track ids' : `${r.episodes} track episodes`} · ${where}`;
  }
  return `recall ${num(100 * r.recall, 0)} % against ${num(100 * r.recall_similar, 0)} % for similar objects · ${num(100 * (r.share_of_class || 0), 0)} % of the misses of ${r.class} · ${where}`;
}

/** The reasons of a miss row as bar parts (same words and colours as the metrics view). @param {any} r */
export function whyOf(r) {
  const missed = Object.values(r.why || {}).reduce((/** @type {number} */ s, /** @type {any} */ x) => s + Number(x), 0);
  return missed ? whyParts({ ...r.why, missed }) : [];
}

/** The most frequent reason in words, for a reader who does not see the colours. @param {any} r */
export function whyLine(r) {
  const parts = whyOf(r).sort((a, b) => b.n - a.n);
  return parts.length ? `mostly ${parts[0].label} (${Math.round(100 * parts[0].share)} %)` : '';
}

/** What a click does: the condition of the row goes into the query view, with the list of its objects. @param {any} r @param {'misses' | 'false'} tab */
export function clickStep(r, tab) {
  return { text: r.condition, list: tab, run: 'a' };
}

/** A change between two runs in words. @param {any} r a row of compare.misses.rows */
export function changeText(r) {
  const d = r.change;
  const what = r.verdict === 'better' ? 'better' : r.verdict === 'worse' ? 'worse' : 'no clear change';
  return { what, text: `${r.events_a} → ${r.events_b} misses (${d > 0 ? '+' : d < 0 ? '−' : ''}${Math.abs(d)})`, interval: r.interval ? `${num(r.interval[0], 0)} to ${num(r.interval[1], 0)}` : '' };
}

/** The request for the backend. @param {{a: string, b: string, kind: string, score: number | null, distance: number}} st @param {number} top @param {string} client */
export function requestOf(st, top, client) {
  return { runs: st.b ? [st.a, st.b] : [st.a], kind: 'both', top, label_kind: st.kind || '', score: st.score, distance: st.distance, sensor_set: st.set || '', client };
}

/** The notes of an answer, each once: with two runs the module says some of them per run. @param {any} doc @returns {{level: string, text: string}[]} */
export function messagesOf(doc) {
  const all = doc.messages || [];
  return all.filter((/** @type {any} */ m, /** @type {number} */ i) => all.findIndex((/** @type {any} */ x) => x.text === m.text) === i);
}

/** The data line above the list. @param {any} doc */
export function summaryText(doc) {
  const d = doc.data;
  const split = d.hint_only ? `${d.recordings} recordings: too few to confirm anything, so this is only a hint` : `${d.recordings} recordings, ranked on ${d.find_recordings}, confirmed on the other ${d.confirm_recordings}`;
  return `${d.labels.toLocaleString('en-US')} labels, ${d.misses.toLocaleString('en-US')} missed${d.false_boxes === null ? '' : `, ${d.false_boxes.toLocaleString('en-US')} false boxes`} · ${split}`;
}
