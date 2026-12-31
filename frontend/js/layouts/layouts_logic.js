// @ts-check
/**
 * Layouts, pure logic (no DOM, no network): which tabs a layout shows and in what order, start tab, panel and split state,
 * copy-on-write forks, re-base. The backend (backend/gtdebug_backend/layouts) validates and stores; this module only reads a validated
 * document and returns new documents (never mutates its input).
 *
 * @typedef {{panels: Record<string, boolean>, splits: Record<string, number>, gadgets?: string[]}} TabLayout  gadgets: "<id>[:s|m|l]" strings (js/gadgets), at most MAX_GADGETS
 * @typedef {Object} Layout
 * @property {string} id
 * @property {string} title
 * @property {string} [description]
 * @property {string[] | null} [tabs]  tabs shown, in order; null / absent = every tab
 * @property {string} [start_tab]
 * @property {Record<string, any>} [values]  allowlisted settings (appearance / camera / plot)
 * @property {Record<string, TabLayout>} [tab]
 * @property {string} [based_on]
 * @property {string} [based_on_sha]
 * @property {'repo' | 'local'} [source]
 * @property {string} [sha]
 * @property {boolean} [repo_changed]
 * @property {boolean} [repo_missing]
 */

/** Settings is always shown: a layout can never lock the user out of the place where layouts are changed. */
export const PINNED_TAB = 'settings';
export const SPLIT_MIN = 0.05;
export const SPLIT_MAX = 0.95;
export const ID_RE = /^[a-z0-9][a-z0-9_-]{0,39}$/;
/** Same limit as the backend (layouts/model.py MAX_GADGETS); the gadget syntax itself is checked by js/gadgets/host_logic.js. */
export const MAX_GADGETS = 4;

/** @param {number} f @param {number} [lo] @param {number} [hi] */
export function clampFraction(f, lo = SPLIT_MIN, hi = SPLIT_MAX) {
  const v = Number(f);
  if (!Number.isFinite(v)) return Math.min(hi, Math.max(lo, 0.5));
  return Math.min(hi, Math.max(lo, Math.round(v * 10000) / 10000));
}

/**
 * Tab ids shown by a layout, in order. No layout (or no ``tabs``) = every tab in its usual order. Unknown ids of the layout are dropped
 * (an old layout may name a tab that no longer exists); the pinned Settings tab is always present (kept where the layout puts it, else last).
 * @param {Layout | null | undefined} layout @param {string[]} allTabs usual order @returns {string[]}
 */
export function visibleTabs(layout, allTabs) {
  if (!layout || !Array.isArray(layout.tabs)) return allTabs.slice();
  const known = new Set(allTabs);
  /** @type {string[]} */ const out = [];
  for (const t of layout.tabs) if (known.has(t) && !out.includes(t)) out.push(t);
  if (known.has(PINNED_TAB) && !out.includes(PINNED_TAB)) out.push(PINNED_TAB);
  return out;
}

/** @param {Layout | null | undefined} layout @param {string} tab @param {string[]} allTabs */
export function isHidden(layout, tab, allTabs) {
  return !visibleTabs(layout, allTabs).includes(tab);
}

/** Tab to open when the URL names none: the layout's start tab if it is shown, else its first tab, else ``fallback``.
 * @param {Layout | null | undefined} layout @param {string[]} allTabs @param {string} fallback @param {string[]} [unavailable] tabs an add-on probe found unavailable */
export function startTab(layout, allTabs, fallback, unavailable = []) {
  if (!layout) return fallback;
  const vis = visibleTabs(layout, allTabs).filter((t) => !unavailable.includes(t) || t === PINNED_TAB);
  if (layout.start_tab && vis.includes(layout.start_tab)) return layout.start_tab;
  if (!Array.isArray(layout.tabs)) return fallback;
  return vis.find((t) => t !== PINNED_TAB) || vis[0] || fallback;
}

/** Sort key for a tab: position in the layout, tabs the layout does not name keep their usual place after it.
 * @param {Layout | null | undefined} layout @param {string[]} allTabs @returns {Map<string, number>} */
export function tabRanks(layout, allTabs) {
  const vis = visibleTabs(layout, allTabs);
  const m = new Map();
  vis.forEach((t, i) => m.set(t, i));
  return m;
}

// ------------------------------------------------------------------------------------------------ edits (immutable)

/** The shown tabs in the order of ``order``; hidden ones stay hidden. @param {Layout} l @param {string[]} order @param {string[]} allTabs @returns {Layout} */
export function withTabOrder(l, order, allTabs) {
  const shown = visibleTabs(l, allTabs), at = (/** @type {string} */ t) => { const i = order.indexOf(t); return i < 0 ? order.length : i; };
  return { ...l, tabs: shown.slice().sort((a, b) => at(a) - at(b)) };
}

/** @param {Layout} l @param {string[]} allTabs @returns {string[]} */
function tabsOf(l, allTabs) {
  return Array.isArray(l.tabs) ? l.tabs.slice() : allTabs.slice();
}

/** @param {Layout} l @param {string} tab @param {boolean} shown @param {string[]} allTabs @returns {Layout} */
export function withTabShown(l, tab, shown, allTabs) {
  if (tab === PINNED_TAB && !shown) return l;
  const tabs = tabsOf(l, allTabs);
  const at = tabs.indexOf(tab);
  if (shown && at < 0) tabs.push(tab);
  else if (!shown && at >= 0) tabs.splice(at, 1);
  else return l;
  const start = l.start_tab && !tabs.includes(l.start_tab) ? '' : l.start_tab;
  return { ...l, tabs, start_tab: start || '' };
}

/** Move a shown tab up (-1) or down (+1) in the order. @param {Layout} l @param {string} tab @param {number} delta @param {string[]} allTabs @returns {Layout} */
export function withTabMoved(l, tab, delta, allTabs) {
  const tabs = tabsOf(l, allTabs);
  const i = tabs.indexOf(tab);
  const j = i + delta;
  if (i < 0 || j < 0 || j >= tabs.length) return l;
  [tabs[i], tabs[j]] = [tabs[j], tabs[i]];
  return { ...l, tabs };
}

/** Put ``tab`` where ``before`` is (drag and drop); ``before`` null = at the end. @param {Layout} l @param {string} tab @param {string | null} before @param {string[]} allTabs @returns {Layout} */
export function withTabDropped(l, tab, before, allTabs) {
  const tabs = tabsOf(l, allTabs).filter((t) => t !== tab);
  if (tab === before) return l;
  const k = before === null ? -1 : tabs.indexOf(before);
  if (k < 0) tabs.push(tab); else tabs.splice(k, 0, tab);
  return { ...l, tabs };
}

/** @param {Layout} l @param {string} tab @returns {Layout} */
export function withStartTab(l, tab) {
  return { ...l, start_tab: tab };
}

/** @param {Layout} l @param {string} tab @param {string} name @param {boolean} shown @returns {Layout} */
export function withPanel(l, tab, name, shown) {
  if (l.tab && l.tab[tab] && l.tab[tab].panels[name] === !!shown) return l;
  const cur = (l.tab && l.tab[tab]) || { panels: {}, splits: {} };
  return { ...l, tab: { ...(l.tab || {}), [tab]: { ...cur, panels: { ...cur.panels, [name]: !!shown }, splits: { ...cur.splits } } } };
}

/** @param {Layout} l @param {string} tab @param {string} name @param {number} fraction @returns {Layout} */
export function withSplit(l, tab, name, fraction) {
  if (l.tab && l.tab[tab] && l.tab[tab].splits[name] === clampFraction(fraction)) return l;
  const cur = (l.tab && l.tab[tab]) || { panels: {}, splits: {} };
  return { ...l, tab: { ...(l.tab || {}), [tab]: { ...cur, panels: { ...cur.panels }, splits: { ...cur.splits, [name]: clampFraction(fraction) } } } };
}

/** Gadgets docked on a tab (strings "<id>[:s|m|l]"). Emptying a list that had gadgets keeps an explicit ``gadgets = []`` ("none here"), so a later
 * re-base does not bring back the gadgets of a repo layout; a tab that never had any stays without the key. The list is copied; no change returns ``l`` itself.
 * @param {Layout} l @param {string} tab @param {string[]} list @returns {Layout} */
export function withGadgets(l, tab, list) {
  const next = Array.isArray(list) ? list.slice(0, MAX_GADGETS) : [];
  const cur = l.tab && l.tab[tab];
  const old = (cur && cur.gadgets) || [];
  if (old.length === next.length && old.every((g, i) => g === next[i])) return l;
  const base = cur || { panels: {}, splits: {} };
  const { gadgets: _g, ...rest } = base;
  void _g;
  return { ...l, tab: { ...(l.tab || {}), [tab]: next.length || old.length ? { ...rest, gadgets: next } : rest } };
}

/** @param {Layout | null | undefined} l @param {string} tab @returns {string[]} */
export function gadgetsOf(l, tab) {
  const g = l && l.tab && l.tab[tab] && l.tab[tab].gadgets;
  return Array.isArray(g) ? g.slice() : [];
}

/** Forget every panel and split of the layout (or of one tab). @param {Layout} l @param {string} [tab] @returns {Layout} */
export function withPanelsReset(l, tab) {
  const keep = (/** @type {TabLayout | undefined} */ x) => (x && Array.isArray(x.gadgets) ? { panels: {}, splits: {}, gadgets: x.gadgets.slice() } : null);   // placement (also an explicit "none") is not a size
  if (!tab) {
    /** @type {Record<string, TabLayout>} */ const t = {};
    for (const [k, v] of Object.entries(l.tab || {})) { const kept = keep(v); if (kept) t[k] = kept; }
    return { ...l, tab: t };
  }
  const t = { ...(l.tab || {}) };
  const kept = keep(t[tab]);
  if (kept) t[tab] = kept; else delete t[tab];
  return { ...l, tab: t };
}

/** @param {Layout} l @param {string} key @param {any} value @returns {Layout} */
export function withValue(l, key, value) {
  return { ...l, values: { ...(l.values || {}), [key]: value } };
}

/** @param {Layout} l @param {string} key @returns {Layout} */
export function withoutValue(l, key) {
  const values = { ...(l.values || {}) };
  delete values[key];
  return { ...l, values };
}

/** @param {Layout | null | undefined} l @param {string} tab @param {string} name @param {boolean} dflt */
export function panelShown(l, tab, name, dflt = true) {
  const v = l && l.tab && l.tab[tab] && l.tab[tab].panels[name];
  return typeof v === 'boolean' ? v : dflt;
}

/** The resizable splits the tabs offer (tab -> splits): what Settings > Layouts lists under "Panel sizes". Keep in step with the createSplit calls of the
 * tabs (default and limits are the ones the tab passes). ``axis`` is 'width' for a side-by-side split and 'height' for a stacked one.
 * @type {Record<string, Array<{name: string, label: string, axis: 'width' | 'height', dflt: number, min: number, max: number}>>} */
export const SPLIT_CATALOG = {
  detections: [
    { name: 'main', label: 'BEV | cameras (BEV share)', axis: 'width', dflt: 0.625, min: 0.25, max: 0.85 },
    { name: 'rows', label: 'Views | table (views share)', axis: 'height', dflt: 0.63, min: 0.2, max: 0.85 },
  ],
  player: [{ name: 'main', label: 'Views | inspector (views share)', axis: 'width', dflt: 0.72, min: 0.3, max: 0.9 }],
  insights: [
    { name: 'studies', label: 'Studies list | detail', axis: 'width', dflt: 0.55, min: 0.2, max: 0.8 },
    { name: 'prompts', label: 'Prompts list | detail', axis: 'width', dflt: 0.5, min: 0.2, max: 0.8 },
    { name: 'chat', label: 'Chat | context', axis: 'width', dflt: 0.5, min: 0.2, max: 0.8 },
  ],
  launcher: [
    { name: 'main', label: 'Start a command | log (form share)', axis: 'width', dflt: 0.42, min: 0.2, max: 0.75 },
    { name: 'rows', label: 'Command and log | runs (upper share)', axis: 'height', dflt: 0.55, min: 0.25, max: 0.85 },
  ],
  cohorts: [{ name: 'sql', label: 'Schema | editor (schema share)', axis: 'width', dflt: 0.2, min: 0.1, max: 0.5 }],
};

/** Splits every tab can have (not listed per tab above): the gadget rail (js/gadgets/host.js, ``splits.gadgets``). Settings shows them for
 * the tabs that have gadgets placed. Default and limits are the ones host.js passes to createSplit. */
export const GENERIC_SPLITS = [{ name: 'gadgets', label: 'Tab | gadget rail (tab share)', axis: /** @type {'width'} */ ('width'), dflt: 0.7, min: 0.4, max: 0.92 }];

/** Resizable splits of one tab: its catalogue entries plus the generic ones that apply (gadget rail only while the tab has gadgets).
 * @param {Layout | null | undefined} l @param {string} tab */
export function splitsFor(l, tab) {
  return [...(SPLIT_CATALOG[tab] || []), ...(gadgetsOf(l, tab).length ? GENERIC_SPLITS : [])];
}

/** Forget one saved split of a tab (the tab falls back to its default). @param {Layout} l @param {string} tab @param {string} name @returns {Layout} */
export function withSplitReset(l, tab, name) {
  const cur = l.tab && l.tab[tab];
  if (!cur || !(name in cur.splits)) return l;
  const splits = { ...cur.splits };
  delete splits[name];
  return { ...l, tab: { ...l.tab, [tab]: { ...cur, panels: { ...cur.panels }, splits } } };
}

/** @param {Layout | null | undefined} l @param {string} tab @param {string} name @param {number} dflt */
export function splitFraction(l, tab, name, dflt) {
  const v = l && l.tab && l.tab[tab] && l.tab[tab].splits[name];
  return typeof v === 'number' && Number.isFinite(v) ? clampFraction(v) : dflt;
}

// ------------------------------------------------------------------------------------------------ ids, copy-on-write

/** A free id: ``base``, else ``base-2``, ``base-3``... (at most 40 characters). @param {string} base @param {Iterable<string>} taken */
export function uniqueId(base, taken) {
  const used = new Set(taken);
  const root = slug(base) || 'layout';
  if (!used.has(root)) return root;
  for (let n = 2; n < 1000; n++) {
    const suffix = `-${n}`;
    const id = root.slice(0, 40 - suffix.length) + suffix;
    if (!used.has(id)) return id;
  }
  return root.slice(0, 30) + '-' + Date.now().toString(36).slice(-6);
}

/** Layout id from a title: lower case, letters digits - _, at most 40. @param {string} text */
export function slug(text) {
  return String(text || '').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 40).replace(/-+$/, '');
}

/** The local copy made when a repo layout is first changed: "<title> (mine)", remembers the repo file (copy-on-write).
 * @param {Layout} repo @param {Iterable<string>} taken ids in use @returns {Layout} */
export function forkOf(repo, taken) {
  const { source: _s, sha: _h, repo_changed: _c, repo_missing: _m, warnings: _w, ...rest } = /** @type {any} */ (repo);
  void _s; void _h; void _c; void _m; void _w;
  return { ...rest, id: uniqueId(`${repo.id}-mine`, taken), title: `${repo.title} (mine)`.slice(0, 80), based_on: repo.id, based_on_sha: repo.sha || '' };
}

/** "Save as...": a new local layout from the current one. @param {Layout} cur @param {string} title @param {Iterable<string>} taken @returns {Layout} */
export function saveAs(cur, title, taken) {
  const { source: _s, sha: _h, repo_changed: _c, repo_missing: _m, warnings: _w, ...rest } = /** @type {any} */ (cur);
  void _s; void _h; void _c; void _m; void _w;
  const t = String(title || '').trim().slice(0, 80) || `${cur.title} copy`;
  return { ...rest, id: uniqueId(t, taken), title: t, based_on: cur.based_on || '', based_on_sha: cur.based_on_sha || '' };
}

/** "Re-base": take the repo layout's current tabs, start tab and values, keep what the user set for panels and splits, and remember the new
 * repo sha. @param {Layout} local @param {Layout} repo @returns {Layout} */
export function rebase(local, repo) {
  /** @type {Record<string, TabLayout>} */
  const tab = { ...(repo.tab || {}) };
  for (const [k, v] of Object.entries(local.tab || {})) {
    const gadgets = Array.isArray(v.gadgets) ? v.gadgets.slice() : tab[k] && tab[k].gadgets;      // the user's own gadget placement wins over the repo one
    tab[k] = { panels: { ...(tab[k] ? tab[k].panels : {}), ...v.panels }, splits: { ...(tab[k] ? tab[k].splits : {}), ...v.splits }, ...(gadgets ? { gadgets } : {}) };   // an explicit [] stays: removed means removed
  }
  return { ...local, tabs: repo.tabs ? repo.tabs.slice() : null, start_tab: repo.start_tab || '', values: { ...(repo.values || {}) }, tab, based_on_sha: repo.sha || '' };
}

/** "Keep mine": accept the repo change without taking it. @param {Layout} local @param {Layout} repo @returns {Layout} */
export function keepMine(local, repo) {
  return { ...local, based_on_sha: repo.sha || '' };
}

/** The document sent to the backend (no read-only fields). @param {Layout} l */
export function toSave(l) {
  return { id: l.id, title: l.title, description: l.description || '', tabs: Array.isArray(l.tabs) ? l.tabs : undefined, start_tab: l.start_tab || '',
    based_on: l.based_on || '', based_on_sha: l.based_on_sha || '', values: l.values || {}, tab: l.tab || {} };
}

/** Does the layout differ from ``other`` in what the user sees (ignores bookkeeping)? @param {Layout} a @param {Layout} b */
export function sameContent(a, b) {
  return JSON.stringify(toSave({ ...a, id: '', title: '' })) === JSON.stringify(toSave({ ...b, id: '', title: '' }));
}

/** Settings of ``values`` the layout overlays on the user's settings (key -> value). @param {Layout | null | undefined} l */
export function overlay(l) {
  return l && l.values ? { ...l.values } : {};
}

/** Text for the banner shown on a tab the active layout hides. @param {Layout} l @param {string} label */
export function hiddenText(l, label) {
  return `${label} is hidden in layout "${l.title}".`;
}
