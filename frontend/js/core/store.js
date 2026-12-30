// @ts-check
/**
 * Single linked-selection store. Every view subscribes with a selector; a listener fires only
 * when its selected slice changes (shallow comparison).
 */
import { shallowEqual } from './util.js';
import { defaultFilters } from './filters.js';

/** @typedef {import('./filters.js').Filters} Filters */

/**
 * @typedef {Object} SessionMeta
 * @property {string | null} id
 * @property {string} title
 * @property {string} notes
 * @property {Bookmark[]} bookmarks
 * @property {Record<string, 'confirmed' | 'rejected' | 'unsure'>} verdicts  key: `${run}/${seq}/${frame}/${det}/${code}`
 */
/**
 * @typedef {Object} Bookmark
 * @property {string} run
 * @property {string} seq
 * @property {number} frame
 * @property {number | null} det
 * @property {number | null} query
 * @property {number | null} track
 * @property {string} tab
 * @property {string} note
 * @property {string} created
 */
/**
 * @typedef {Object} AppState
 * @property {string | null} run
 * @property {string | null} runB
 * @property {string | null} seq
 * @property {number} frame           frame index (as in the manifest, not a position)
 * @property {number | null} selectedDet
 * @property {number | null} selectedQuery
 * @property {number | null} selectedTrack
 * @property {number | null} selectedGt
 * @property {Filters} filters
 * @property {number} layer           decoder layer 0..L-1 (default: last)
 * @property {string} tab
 * @property {string} doc              open document of the Docs tab, "path#anchor"; '' = its start page
 * @property {'dark' | 'light'} theme
 * @property {boolean} playing
 * @property {SessionMeta} session
 */

/** @typedef {'det' | 'query' | 'track' | 'gt'} SelectKind */

export const SELECTION_KEYS = /** @type {const} */ (['selectedDet', 'selectedQuery', 'selectedTrack', 'selectedGt']);

/** @type {Record<SelectKind, 'selectedDet' | 'selectedQuery' | 'selectedTrack' | 'selectedGt'>} */
export const KIND_TO_KEY = { det: 'selectedDet', query: 'selectedQuery', track: 'selectedTrack', gt: 'selectedGt' };

/** @returns {AppState} */
export function initialState() {
  return {
    run: null,
    runB: null,
    seq: null,
    frame: 0,
    selectedDet: null,
    selectedQuery: null,
    selectedTrack: null,
    selectedGt: null,
    filters: defaultFilters(),
    layer: 3,
    tab: 'scorecard',
    doc: '',
    theme: 'dark',
    playing: false,
    session: { id: null, title: 'Untitled investigation', notes: '', bookmarks: [], verdicts: {} },
  };
}

/**
 * @template T
 * @typedef {Object} Subscription
 * @property {(s: AppState) => T} selector
 * @property {(state: AppState, prev: AppState) => void} fn
 * @property {T} last
 */

/**
 * @typedef {Object} Store
 * @property {() => AppState} getState
 * @property {(patch: Partial<AppState> | ((s: AppState) => Partial<AppState> | null | undefined)) => void} set
 * @property {(kind: SelectKind, id: number | null, links?: Partial<Pick<AppState, 'selectedDet' | 'selectedQuery' | 'selectedTrack' | 'selectedGt'>>) => void} select
 * @property {() => void} clearSelection
 * @property {(patch: Partial<Filters>) => void} setFilters
 * @property {<T>(fn: (state: AppState, prev: AppState) => void, selector?: (s: AppState) => T, opts?: {immediate?: boolean}) => () => void} subscribe
 * @property {(patch: Partial<SessionMeta>) => void} setSession
 * @property {(fn: ((next: AppState, prev: AppState) => Partial<AppState> | null | undefined) | null) => void} setNormalizer
 */

/**
 * @param {Partial<AppState>} [initial]
 * @returns {Store}
 */
export function createStore(initial) {
  /** @type {AppState} */
  let state = { ...initialState(), ...(initial || {}) };
  /** @type {Set<Subscription<any>>} */
  const subs = new Set();
  /** Corrects a new state before it is committed (e.g. a frame that the sequence does not have), so no listener ever sees the invalid one. @type {((next: AppState, prev: AppState) => Partial<AppState> | null | undefined) | null} */
  let normalizer = null;

  /** @param {AppState} prev */
  function emit(prev) {
    for (const s of Array.from(subs)) {
      if (!subs.has(s)) continue;
      const v = s.selector(state);
      if (!shallowEqual(v, s.last)) {
        s.last = v;
        try {
          s.fn(state, prev);
        } catch (e) {
          console.error('store listener failed', e);
        }
      }
    }
  }

  /** @type {Store['set']} */
  function set(patch) {
    const p = typeof patch === 'function' ? patch(state) : patch;
    if (!p) return;
    let next = { ...state, ...p };
    if (normalizer) {
      try {
        const fix = normalizer(next, state);
        if (fix) next = { ...next, ...fix };
      } catch (e) {
        console.error('store normalizer failed', e);
      }
    }
    if (shallowEqual(next, state)) return;
    const prev = state;
    state = next;
    emit(prev);
  }

  /** @type {Store['select']} */
  function select(kind, id, links = {}) {
    const key = KIND_TO_KEY[kind];
    if (!key) throw new Error(`unknown selection kind ${kind}`);
    /** @type {Partial<AppState>} */
    const patch = { selectedDet: null, selectedQuery: null, selectedTrack: null, selectedGt: null };
    patch[key] = id;
    for (const [k, v] of Object.entries(links)) {
      if (k !== key && SELECTION_KEYS.includes(/** @type {any} */ (k))) /** @type {any} */ (patch)[k] = v ?? null;
    }
    set(patch);
  }

  return {
    getState: () => state,
    set,
    select,
    clearSelection: () => set({ selectedDet: null, selectedQuery: null, selectedTrack: null, selectedGt: null }),
    setFilters: (p) => set({ filters: { ...state.filters, ...p } }),
    setSession: (p) => set({ session: { ...state.session, ...p } }),
    setNormalizer: (fn) => { normalizer = fn; },
    subscribe(fn, selector, opts = {}) {
      const sel = selector || ((/** @type {AppState} */ s) => s);
      /** @type {Subscription<any>} */
      const sub = { selector: sel, fn, last: sel(state) };
      subs.add(sub);
      if (opts.immediate) fn(state, state);
      return () => {
        subs.delete(sub);
      };
    },
  };
}

/**
 * Serializable snapshot of the investigation-relevant state (for sessions).
 * @param {AppState} s
 */
export function snapshotState(s) {
  return {
    run: s.run,
    runB: s.runB,
    seq: s.seq,
    frame: s.frame,
    selectedDet: s.selectedDet,
    selectedQuery: s.selectedQuery,
    selectedTrack: s.selectedTrack,
    selectedGt: s.selectedGt,
    filters: { ...s.filters },
    layer: s.layer,
    tab: s.tab,
  };
}

/**
 * Restore a snapshot, tolerating missing keys.
 * @param {any} snap
 * @returns {Partial<AppState>}
 */
export function restoreSnapshot(snap) {
  if (!snap || typeof snap !== 'object') return {};
  /** @type {Partial<AppState>} */
  const out = {};
  for (const k of ['run', 'runB', 'seq', 'tab']) if (typeof snap[k] === 'string' || snap[k] === null) /** @type {any} */ (out)[k] = snap[k];
  for (const k of ['frame', 'layer']) if (Number.isFinite(snap[k])) /** @type {any} */ (out)[k] = snap[k];
  for (const k of SELECTION_KEYS) if (snap[k] === null || Number.isFinite(snap[k])) /** @type {any} */ (out)[k] = snap[k];
  if (snap.filters && typeof snap.filters === 'object') out.filters = { ...defaultFilters(), ...snap.filters };
  return out;
}
