// @ts-check
/**
 * Pure logic of the AEB review view (aeb_review.js): the filter state and its query string, facet options, sorting, paging,
 * keyboard navigation across the filtered table, safe URLs of the clip files, verdicts, CSV and chart data. No DOM, no network:
 * tests/frontend/test_aeb_review.js. The simulator behind it is a SURROGATE (not the production AEB).
 */

export const API = 'api/x/aeb_review/';
/** sandbox of the clip frame: the clip's script runs, but in an opaque origin, so it cannot reach the workbench API. */
export const CLIP_SANDBOX = 'allow-scripts';
export const VERDICTS = [
  { value: 'real', label: 'Real', key: 'r', kind: 'tp', help: 'a real situation: the AEB was right to activate' },
  { value: 'false', label: 'False', key: 'f', kind: 'fp', help: 'a false activation: something is wrong with the predictions' },
  { value: 'unsure', label: 'Unsure', key: 'u', kind: 'warn', help: 'cannot tell from the clip' },
  { value: '', label: 'Clear', key: 'c', kind: 'neutral', help: 'back to not reviewed' },
];
export const FACET_LABELS = /** @type {Record<string, string>} */ ({
  night: 'Night', batch: 'Batch', run: 'Run', stage: 'Stage', triage: 'Triage', target_class: 'Target', suppressor: 'Suppressor',
  mi_hint: 'MI hint', verdict: 'Verdict', expectation: 'Expectation', stale: 'Stale',
});
export const FACET_ORDER = ['night', 'batch', 'triage', 'stage', 'target_class', 'suppressor', 'mi_hint', 'verdict', 'run', 'stale'];
export const COLUMNS = [
  { key: 'thumb', label: '', sort: '' },
  { key: 'night', label: 'Night', sort: 'night' },
  { key: 'recording', label: 'Recording', sort: 'recording' },
  { key: 't_start_s', label: 't (s)', sort: 't_start_s' },
  { key: 'stage', label: 'Stage', sort: 'stage' },
  { key: 'ego_speed_m_s', label: 'Ego v (m/s)', sort: 'ego_speed_m_s' },
  { key: 'target_class', label: 'Target', sort: 'target_class' },
  { key: 'target_range_m', label: 'Range (m)', sort: 'target_range_m' },
  { key: 'target_rel_speed_m_s', label: 'Closing (m/s)', sort: 'target_rel_speed_m_s' },
  { key: 'ttc_s', label: 'TTC (s)', sort: 'ttc_s' },
  { key: 'triage', label: 'Triage', sort: 'triage' },
  { key: 'suppressor', label: 'Suppressor', sort: 'suppressor' },
  { key: 'verdict', label: 'Verdict', sort: 'verdict' },
];
export const PAGE_SIZE = 50;

/** @typedef {{facets: Record<string, string[]>, ranges: Record<string, string>, q: string, sort: string, desc: boolean, page: number}} ReviewState */

/** @returns {ReviewState} */
export function initialState() {
  return { facets: {}, ranges: {}, q: '', sort: 'night', desc: true, page: 0 };
}

/**
 * The query string of a state (filters only, or with sort / paging). Facet values are comma-joined (a value never contains one
 * in practice; a comma inside a value is dropped from the filter rather than splitting it).
 * @param {ReviewState} st @param {{paging?: boolean}} [o]
 */
export function queryString(st, o = {}) {
  const p = new URLSearchParams();
  for (const [k, vs] of Object.entries(st.facets || {})) {
    const vals = (vs || []).filter((v) => !String(v).includes(','));
    if (vals.length) p.set(k, vals.join(','));
  }
  for (const [k, v] of Object.entries(st.ranges || {})) if (v !== '' && v !== null && v !== undefined && Number.isFinite(Number(v))) p.set(k, String(Number(v)));
  if (st.q) p.set('q', st.q);
  p.set('sort', st.sort || 'night');
  p.set('desc', st.desc ? '1' : '0');
  if (o.paging) { p.set('limit', String(PAGE_SIZE)); p.set('offset', String(Math.max(0, st.page || 0) * PAGE_SIZE)); }
  return p.toString();
}

/** Toggle one facet value (multi-select). @param {ReviewState} st @param {string} facet @param {string} value @returns {ReviewState} */
export function toggleFacet(st, facet, value) {
  const cur = new Set((st.facets && st.facets[facet]) || []);
  if (cur.has(value)) cur.delete(value); else cur.add(value);
  const facets = { ...st.facets };
  if (cur.size) facets[facet] = [...cur]; else delete facets[facet];
  return { ...st, facets, page: 0 };
}

/** Sort by a column: the same column flips the direction. @param {ReviewState} st @param {string} sort @returns {ReviewState} */
export function sortBy(st, sort) {
  if (!sort) return st;
  return st.sort === sort ? { ...st, desc: !st.desc, page: 0 } : { ...st, sort, desc: sort === 'night' || sort === 'ttc_s' ? st.desc : false, page: 0 };
}

/**
 * Options of one facet for the filter chips, ordered by count; a selected value that is no longer in the counts stays visible.
 * The empty verdict is the filterable value "unreviewed"; other empty values cannot be filtered and are left out.
 * @param {string} facet @param {{value: string | null, n: number}[]} counts @param {string[]} selected
 */
export function facetOptions(facet, counts, selected) {
  const rows = [];
  for (const c of counts || []) {
    const empty = c.value === '' || c.value === null || c.value === undefined;
    if (empty && facet !== 'verdict') continue;
    const value = empty ? 'unreviewed' : String(c.value);
    rows.push({ value, label: facet === 'stale' ? (value === '1' ? 'stale (no longer found)' : 'current') : value, n: c.n, on: selected.includes(value) });
  }
  for (const s of selected) if (!rows.some((r) => r.value === s)) rows.push({ value: s, label: s, n: 0, on: true });
  return rows;
}

/** @param {number | null | undefined} v @param {number} [d] */
export function fmt(v, d = 1) {
  return v === null || v === undefined || !Number.isFinite(Number(v)) ? '-' : Number(v).toFixed(d);
}

/** Clip file URL under the review extension; null for anything that is not a plain relative path. @param {string} base @param {string | null | undefined} rel */
export function clipUrl(base, rel) {
  if (!rel || typeof rel !== 'string') return null;
  const parts = rel.split('/');
  if (rel.startsWith('/') || rel.includes('\\') || rel.includes(':') || parts.some((p) => p === '' || p === '.' || p === '..')) return null;
  return `${(base || '').replace(/\/+$/, '')}/${API}clips/${parts.map(encodeURIComponent).join('/')}`;
}

/** Display values of one table row. @param {any} r @param {string} base */
export function rowView(r, base) {
  return {
    key: r.ukey, night: r.night || '-', recording: r.recording || r.run, t: fmt(r.t_start_s, 1), stage: r.stage || '-', ego: fmt(r.ego_speed_m_s, 1),
    target: r.target_class || '-', range: fmt(r.target_range_m, 1), closing: fmt(r.target_rel_speed_m_s, 1), ttc: fmt(r.ttc_s, 2),
    triage: r.triage || '-', suppressor: r.suppressor || '-', mi: r.mi_hint || '', verdict: r.verdict || '', note: r.note || '',
    thumb: clipUrl(base, r.thumb_path), clip: clipUrl(base, r.clip_path), link: typeof r.link === 'string' && r.link.startsWith('#/') ? r.link : '',
  };
}

/** Badge kind of a verdict. @param {string} v */
export function verdictKind(v) {
  return (VERDICTS.find((x) => x.value === v) || { kind: 'neutral' }).kind;
}

/**
 * The key to select after a step in the filtered order (keyboard next / previous); stays put at the ends.
 * @param {string[]} keys @param {string | null} cur @param {number} step
 */
export function stepKey(keys, cur, step) {
  if (!keys.length) return null;
  const i = cur === null ? -1 : keys.indexOf(cur);
  if (i < 0) return keys[step < 0 ? keys.length - 1 : 0];
  return keys[Math.max(0, Math.min(keys.length - 1, i + step))];
}

/** The page (0-based) that holds position ``i`` of the filtered order. @param {number} i */
export function pageOf(i) {
  return Math.max(0, Math.floor(i / PAGE_SIZE));
}

/** Verdict shortcut of a key press, ignoring typing in a field. @param {string} key @param {boolean} typing */
export function verdictForKey(key, typing) {
  if (typing) return null;
  const v = VERDICTS.find((x) => x.key === String(key).toLowerCase());
  return v ? v.value : null;
}

/** Bars of the false activations per hour per night (the hours of known-negative recordings). @param {any[]} nights */
export function nightBars(nights) {
  const vals = (nights || []).map((n) => (Number.isFinite(n.per_hour) ? n.per_hour : null));
  const max = Math.max(0, ...vals.filter((v) => v !== null));
  return (nights || []).map((n, i) => ({
    label: (n.night || '-') + (n.coarse ? ' (coarse, timing approximate)' : ''), value: vals[i], share: vals[i] === null || max <= 0 ? 0 : vals[i] / max, events: n.events, hours: n.hours,
    text: vals[i] === null ? 'n/a' : `${vals[i].toFixed(2)} / h`, title: `${n.events} activation(s) in ${fmt(n.hours, 2)} h (${n.confirmed_false} confirmed false, ${n.real} real, ${n.open} not reviewed)`,
  }));
}

/** Request path of the per-night rates: one profile at a time (empty = the profile of the latest ingest). @param {string} profile */
export function nightsPath(profile) {
  return profile ? `nights?profile=${encodeURIComponent(profile)}` : 'nights';
}

/** Options of the profile picker of the per-night chart and the key of the profile the chart uses.
 * @param {{key8: string, name: string, recordings: number}[]} profiles @param {any[]} nights @param {string} chosen */
export function profileChoice(profiles, nights, chosen) {
  const list = profiles || [];
  const used = chosen || ((nights || []).find((n) => n.profile_key8) || {}).profile_key8 || (list[0] ? list[0].key8 : '');
  return {
    used,
    options: list.map((p) => ({ value: p.key8, label: `${p.name || 'profile'} (${p.key8}), ${p.recordings} recording${p.recordings === 1 ? '' : 's'}` })),
    label: (list.find((p) => p.key8 === used) || { name: '' }).name ? `${(list.find((p) => p.key8 === used) || {}).name} (${used})` : used,
  };
}

/** Bars of the cause breakdown. @param {{cause: string, n: number}[]} causes */
export function causeBars(causes) {
  const max = Math.max(1, ...(causes || []).map((c) => c.n));
  return (causes || []).slice(0, 12).map((c) => ({ label: c.cause, n: c.n, share: c.n / max }));
}

/** Export file name. @param {ReviewState} st */
export function exportName(st) {
  const bits = Object.entries(st.facets || {}).flatMap(([k, v]) => v.map((x) => `${k}-${x}`)).join('_').replace(/[^A-Za-z0-9_.-]+/g, '-').slice(0, 60);
  return `aeb_events${bits ? '_' + bits : ''}.csv`;
}
