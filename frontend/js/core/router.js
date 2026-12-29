// @ts-check
/**
 * Hash routing: `#/<tab>?run=..&runB=..&seq=..&frame=..&det=..&q=..&trk=..&gt=..&layer=..&score=..&dist=..`
 * Switching tabs keeps every other parameter, so linked selections survive navigation and
 * the URL is a shareable pointer to an investigation state.
 */
import { defaultFilters } from './filters.js';

/** @typedef {import('./store.js').AppState} AppState */
/** @typedef {import('./store.js').Store} Store */

const INT_KEYS = /** @type {const} */ ([
  ['frame', 'frame'],
  ['det', 'selectedDet'],
  ['q', 'selectedQuery'],
  ['trk', 'selectedTrack'],
  ['gt', 'selectedGt'],
  ['layer', 'layer'],
]);
const STR_KEYS = /** @type {const} */ ([
  ['run', 'run'],
  ['runB', 'runB'],
  ['seq', 'seq'],
]);

/** @param {string | null} s */
function toInt(s) {
  if (s === null || s === '') return undefined;
  if (!/^-?\d+$/.test(s)) return undefined;
  return parseInt(s, 10);
}
/** @param {string | null} s */
function toFloat(s) {
  if (s === null || s === '') return undefined;
  const v = Number(s);
  return Number.isFinite(v) ? v : undefined;
}

/**
 * Parse a location hash into a tab id and a state patch. Unknown tabs fall back to `defaultTab`.
 * @param {string} hash e.g. "#/detections?run=r1&frame=12"
 * @param {string[]} validTabs
 * @param {string} defaultTab
 * @returns {{tab: string, patch: Partial<AppState>, filters: Partial<import('./filters.js').Filters>}}
 */
export function parseHash(hash, validTabs, defaultTab) {
  const raw = (hash || '').replace(/^#\/?/, '');
  const qi = raw.indexOf('?');
  const path = qi >= 0 ? raw.slice(0, qi) : raw;
  const query = qi >= 0 ? raw.slice(qi + 1) : '';
  const tab = validTabs.includes(path) ? path : defaultTab;
  const p = new URLSearchParams(query);
  /** @type {any} */
  const patch = { tab };
  if (tab === 'docs') patch.doc = p.get('doc') || '';     // the open document belongs to that tab only
  for (const [k, key] of STR_KEYS) {
    const v = p.get(k);
    if (v !== null && v !== '') patch[key] = v;
  }
  for (const [k, key] of INT_KEYS) {
    const v = toInt(p.get(k));
    if (v !== undefined) patch[key] = v;
  }
  /** @type {any} */
  const filters = {};
  const score = toFloat(p.get('score'));
  if (score !== undefined) filters.scoreThr = score;
  const dist = toFloat(p.get('dist'));
  if (dist !== undefined) filters.distThr = dist;
  const min = toFloat(p.get('min'));
  if (min !== undefined) filters.minScore = min;
  const cls = p.get('cls');
  if (cls) {
    const xs = cls.split(',').map((x) => toInt(x)).filter((x) => x !== undefined);
    if (xs.length) filters.classes = xs;
  }
  const st = p.get('st');
  if (st) filters.statuses = st.split(',').filter(Boolean);
  const slot = p.get('slot');
  if (slot === 'learned' || slot === 'memory' || slot === 'radar' || slot === 'other' || slot === 'all') filters.slotType = slot;
  const s = p.get('s');
  if (s) filters.search = s;
  const range = toFloat(p.get('range'));
  if (range !== undefined) filters.maxRange = range;
  return { tab, patch, filters };
}

/**
 * Build the hash for a state. Defaults are omitted to keep URLs short.
 * @param {AppState} s
 * @param {string} [tab] override tab
 */
export function buildHash(s, tab) {
  const p = new URLSearchParams();
  for (const [k, key] of STR_KEYS) {
    const v = s[key];
    if (v) p.set(k, v);
  }
  for (const [k, key] of INT_KEYS) {
    const v = s[key];
    if (v !== null && v !== undefined && !(k === 'frame' && !s.seq)) p.set(k, String(v));
  }
  if ((tab || s.tab) === 'docs' && s.doc) p.set('doc', s.doc);
  const d = defaultFilters();
  const f = s.filters;
  if (f.scoreThr !== d.scoreThr) p.set('score', String(f.scoreThr));
  if (f.distThr !== d.distThr) p.set('dist', String(f.distThr));
  if (f.minScore !== d.minScore) p.set('min', String(f.minScore));
  if (f.classes && f.classes.length) p.set('cls', f.classes.join(','));
  if (f.statuses.join(',') !== d.statuses.join(',')) p.set('st', f.statuses.join(','));
  if (f.slotType !== 'all') p.set('slot', f.slotType);
  if (f.search) p.set('s', f.search);
  if (f.maxRange !== null) p.set('range', String(f.maxRange));
  const qs = p.toString();
  return `#/${tab || s.tab}${qs ? '?' + qs : ''}`;
}

/**
 * Two-way bind store <-> location.hash. Tab changes and opening a document push history entries (Back switches tabs / documents);
 * everything else replaces the current entry.
 * @param {Store} store
 * @param {{validTabs: string[], defaultTab: string}} opts
 * @returns {() => void} stop
 */
export function startRouter(store, opts) {
  const apply = () => {
    const { patch, filters } = parseHash(location.hash, opts.validTabs, opts.defaultTab);
    const cur = store.getState();
    /** @type {any} */
    const sel = { selectedDet: null, selectedQuery: null, selectedTrack: null, selectedGt: null };
    store.set({ ...sel, ...patch, filters: { ...cur.filters, ...filters } });
    // The store may have corrected the URL's state (a frame the sequence lacks) without changing its own state, so no subscriber fires: the
    // address bar is rewritten here, or it would keep naming the invalid frame.
    const t = buildHash(store.getState());
    if (t !== location.hash) history.replaceState(null, '', location.pathname + location.search + t);
  };
  apply();
  const onHash = () => {
    if (buildHash(store.getState()) !== location.hash) apply();
  };
  window.addEventListener('hashchange', onHash);
  window.addEventListener('popstate', onHash);
  let lastTab = store.getState().tab;
  let lastDoc = store.getState().doc;
  /** @type {any} */ let timer = null;
  const unsub = store.subscribe(
    (s) => {
      const target = buildHash(s);
      if (target === location.hash) {
        lastTab = s.tab;
        lastDoc = s.doc;
        return;
      }
      if (s.tab !== lastTab || s.doc !== lastDoc) {
        lastTab = s.tab;
        lastDoc = s.doc;
        if (timer) clearTimeout(timer);
        history.pushState(null, '', location.pathname + location.search + target);
      } else {
        // Coalesce rapid changes (playback, slider drags).
        if (timer) clearTimeout(timer);
        timer = setTimeout(() => {
          timer = null;
          const t = buildHash(store.getState());
          if (t !== location.hash) history.replaceState(null, '', location.pathname + location.search + t);
        }, 120);
      }
    },
    (s) => buildHash(s),
  );
  return () => {
    window.removeEventListener('hashchange', onHash);
    window.removeEventListener('popstate', onHash);
    unsub();
    if (timer) clearTimeout(timer);
  };
}
