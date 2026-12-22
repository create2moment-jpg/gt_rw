// @ts-check
/**
 * "Why missed" and "why false" (module command `why`, backend route metrics/why): everything without a DOM. The module counts and decides; here its
 * answer is shaped for reading: which part of the answer belongs to a run, the groups with their causes, the sentence that says what is special
 * for this selection, the request, and what the list of one cause is called. Tests: tests/frontend/test_metrics_why.js.
 */

/** The four coarse groups of the metrics view, in the order of the bar, with the colour slot of PALETTE (-1: grey). */
export const GROUPS = [
  { id: 'score', label: 'score too low', slot: 4, hint: 'A box of the right class is close enough, but its score is under the limit.' },
  { id: 'class', label: 'wrong class', slot: 1, hint: 'A box of another class is within 2 m.' },
  { id: 'position', label: 'too far off', slot: 2, hint: 'A box of the same class is within 4 m, but not close enough. It may belong to a neighbour.' },
  { id: 'nothing', label: 'nothing near', slot: -1, hint: 'No box of the class near it. This group says why: label, sensor, tracking or model.' },
];

/** Who has to act, in words (the module sends the same table in `areas`). */
export const AREAS = { label: 'label', sensor: 'sensor', model: 'model', tracking: 'tracking', unknown: 'cannot be said' };

/** @param {string} id is it one of the four coarse groups? */
export const isGroup = (id) => GROUPS.some((g) => g.id === id);

/**
 * The part of an answer of `why` for one run and one kind (misses | false); null when the answer has none, so the coarse bar stays.
 * @param {any} doc the answer of metrics/why @param {number} run 0 or 1 @param {'misses' | 'false'} kind
 */
export function fineOf(doc, run, kind) {
  const a = doc && doc.answers && doc.answers[run];
  return a && a[kind] ? a[kind] : null;
}

/**
 * What is special about a cause in this selection, in words: the share here against the share among all misses of the same class(es).
 * Nothing is said when the two are about the same, or when there is nothing to compare. @param {any} c one cause of the answer
 */
export function special(c) {
  if (typeof c.ratio !== 'number' || c.share === null || c.share_all_same_class === null) return null;
  const all = `${Math.round(100 * c.share_all_same_class)} %`;
  if (c.ratio >= 1.5) return { level: 'more', text: `${Math.round(10 * c.ratio) / 10} times as often as among all of the class (${all})` };
  if (c.ratio <= 0.67) return { level: 'less', text: `${Math.round(10 / c.ratio) / 10} times less often than among all of the class (${all})` };
  return { level: 'same', text: `as often as among all of the class (${all})` };
}

/**
 * The groups of the metrics view with their causes under them, in the order of the bar; a group without a cause is left out.
 * @param {any} fine misses of one answer @returns {{id: string, label: string, hint: string, slot: number, n: number, share: number, causes: any[]}[]}
 */
export function groupsOf(fine) {
  if (!fine || !fine.total) return [];
  return GROUPS.map((g) => {
    const causes = fine.causes.filter((/** @type {any} */ c) => c.coarse === g.id).sort((/** @type {any} */ a, /** @type {any} */ b) => b.n - a.n);
    const n = causes.reduce((/** @type {number} */ s, /** @type {any} */ c) => s + c.n, 0);
    return { ...g, n, share: n / fine.total, causes };
  }).filter((g) => g.n);
}

/** The two largest causes of a weak spot row in words, or ''. @param {any} r a row of the weak spot list */
export function causeLine(r) {
  const c = r.causes || [];
  return c.length ? c.map((/** @type {any} */ x) => `${x.title} ${Math.round(100 * x.share)} % (${AREAS[/** @type {keyof typeof AREAS} */ (x.area)] || x.area})`).join(', ') : '';
}

/** The fix area of a cause in words. @param {any} c */
export const areaWord = (c) => AREAS[/** @type {keyof typeof AREAS} */ (c.area)] || c.area;

/**
 * The request for metrics/why: the same selection, runs, score limit and distance as the numbers on screen (so the counts are the same ones).
 * @param {{text: string, runs: string[], score: number | null, distance: number, label_kind: string}} b the body of the metrics request @param {string} client @param {string} [list] a cause, a group, misses or false
 */
export function whyBody(b, client, list = '') {
  return { text: b.text, runs: b.runs, kind: 'both', score: b.score, distance: b.distance, label_kind: b.label_kind, client, ...(list ? { list } : {}) };
}

/**
 * The change per cause of two runs as lines, largest change first; a cause that did not change is left out.
 * @param {any} doc the answer of metrics/why @param {'misses' | 'false'} kind
 */
export function changeRows(doc, kind) {
  const c = doc && doc.compare && doc.compare[kind];
  return c ? c.causes.filter((/** @type {any} */ r) => r.change !== 0) : [];
}
