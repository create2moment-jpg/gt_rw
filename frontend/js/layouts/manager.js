// @ts-check
/**
 * Layouts manager (loaded lazily by main.js only when the setting layouts.enabled is on; an error here leaves the workbench as it was).
 * Holds the layouts from the backend and the active one (setting ui.layout.active), applies it to the sidebar (tabs hidden with the class
 * nav-off-layout, order), the settings overlay (allowlisted display settings), the start tab, the banner for a hidden tab and the quick
 * switcher, and serves ``ctx.layout(tabId)`` to the tabs: their panel and split state, saved (debounced) into the active local layout.
 * Editing a repo layout first forks a local copy "<title> (mine)" (copy-on-write); editing with no layout makes "My layout".
 */
import { h, clear } from '../core/util.js';
import { bus } from '../core/events.js';
import { settings } from '../core/settings.js';
import { TABS, TAB_IDS } from '../tabs/registry.js';
import * as L from './layouts_logic.js';
import * as API from './layouts_api.js';

/** @typedef {import('./layouts_logic.js').Layout} Layout */

const ACTIVE_KEY = 'ui.layout.active';
const SAVE_DELAY_MS = 500;

/**
 * @param {any} ctx AppContext
 * @returns {Promise<LayoutManager>}
 */
export async function createManager(ctx) {
  const m = new LayoutManager(ctx);
  await m.load();
  return m;
}

export class LayoutManager {
  /** @param {any} ctx @param {{settings?: {get: Function, put: Function, setOverlay: Function}}} [deps] tests inject a stand-in for the settings client */
  constructor(ctx, deps = {}) {
    this.ctx = ctx;
    this.settings = deps.settings || settings;
    /** @type {Layout[]} */ this.layouts = [];
    /** @type {string[]} */ this.problems = [];
    /** @type {Array<{id: string, title: string}>} local layouts whose id a repo layout now uses */ this.collisions = [];
    /** @type {Set<() => void>} */ this.switchSubs = new Set();
    this.localDir = '';
    this.activeId = '';
    /** @type {Set<() => void>} */ this.subs = new Set();
    /** @type {HTMLElement | null} */ this.nav = null;
    /** @type {HTMLElement | null} */ this.bannerHost = null;
    /** @type {HTMLElement | null} */ this.banner = null;
    /** @type {ReturnType<typeof setTimeout> | null} */ this.timer = null;
    /** @type {Promise<any>} */ this.chain = Promise.resolve();
    /** @type {Set<string>} ids with changes not yet saved */ this.dirty = new Set();
    /** @type {string | null} */ this.saveError = null;
    /** @type {(() => void) | null} */ this.offTab = null;
  }

  // ------------------------------------------------------------------ state
  async load() {
    const st = await API.loadState(this.ctx.client);
    this.layouts = st.layouts;
    this.problems = st.problems;
    this.collisions = st.collisions;
    this.localDir = st.local_dir;
    this.activeId = String(this.settings.get(ACTIVE_KEY, '') || '');
    if (this.activeId && !this.layouts.some((l) => l.id === this.activeId)) this.activeId = '';
    this.settings.setOverlay(L.overlay(this.active()));
  }

  /** @returns {Layout | null} */
  active() { return this.layouts.find((l) => l.id === this.activeId) || null; }

  /** @param {string} id @returns {Layout | undefined} */
  byId(id) { return this.layouts.find((l) => l.id === id); }

  /** @param {() => void} fn */
  onChange(fn) { this.subs.add(fn); return () => { this.subs.delete(fn); }; }

  _emit() {
    this.applyNav();
    this.renderBanner();
    for (const fn of Array.from(this.subs)) { try { fn(); } catch (e) { console.error('layout listener', e); } }
  }

  /** @param {string} tab */
  isHidden(tab) { return L.isHidden(this.active(), tab, TAB_IDS); }

  /** @param {string} fallback @param {string[]} [unavailable] */
  startTab(fallback, unavailable = []) { return L.startTab(this.active(), TAB_IDS, fallback, unavailable); }

  /** Called after the active layout was switched (open tabs rebuild their panels and splits from the new layout). @param {() => void} fn */
  onSwitch(fn) { this.switchSubs.add(fn); return () => { this.switchSubs.delete(fn); }; }

  get allTabs() { return TAB_IDS; }

  /** @param {string} id */
  tabLabel(id) { return (TABS.find((t) => t.id === id) || { label: id }).label; }

  // ------------------------------------------------------------------ nav
  /** @param {HTMLElement} nav */
  attachNav(nav) {
    this.nav = nav;
    Array.from(nav.querySelectorAll('.nav-btn')).forEach((b, i) => { const el = /** @type {HTMLElement} */ (b); if (!el.dataset.navI) el.dataset.navI = String(i); });
    this.applyNav();
  }

  applyNav() {
    const nav = this.nav;
    if (!nav) return;
    const lay = this.active();
    const ranks = L.tabRanks(lay, TAB_IDS);
    for (const items of Array.from(nav.querySelectorAll('.nav-sec-items'))) {
      const btns = /** @type {HTMLElement[]} */ (Array.from(items.querySelectorAll('.nav-btn')));
      const key = (/** @type {HTMLElement} */ b) => {
        const r = ranks.get(b.dataset.tab || '');
        return lay && Array.isArray(lay.tabs) && r !== undefined ? r : 1e6 + Number(b.dataset.navI || 0);
      };
      const sorted = btns.slice().sort((a, b) => key(a) - key(b));
      if (sorted.some((b, i) => b !== btns[i])) for (const b of sorted) items.appendChild(b);
      for (const b of btns) b.classList.toggle('nav-off-layout', L.isHidden(lay, b.dataset.tab || '', TAB_IDS));
    }
    for (const sec of Array.from(nav.querySelectorAll('.nav-sec'))) {
      const any = Array.from(sec.querySelectorAll('.nav-btn')).some((b) => !b.classList.contains('nav-off-layout'));
      sec.classList.toggle('nav-off-layout', !any);
    }
  }

  // ------------------------------------------------------------------ switching
  /** @param {string} id '' = no layout */
  async activate(id) {
    await this.flush();
    this.activeId = id && this.byId(id) ? id : '';
    try { await this.settings.put({ [ACTIVE_KEY]: this.activeId }); } catch (e) { console.warn('layout: active layout not saved', e); }
    this.settings.setOverlay(L.overlay(this.active()));
    this._emit();
    const s = this.ctx.store.getState();
    if (this.isHidden(s.tab)) { this.ctx.navigate(this.startTab('scorecard')); return; }   // the navigation builds the new tab from the new layout
    this.notifySwitch();
  }

  /** Ask the open tab to rebuild itself from the active layout (after a switch, or a size typed in Settings). */
  notifySwitch() {
    for (const fn of Array.from(this.switchSubs)) { try { fn(); } catch (e) { console.error('layout switch listener', e); } }
  }

  // ------------------------------------------------------------------ editing (copy-on-write, debounced save)
  /** The layout edits go to: a local one. A repo layout is forked ("<title> (mine)"), no layout becomes "My layout".
   * @returns {Layout} */
  ensureLocal() {
    const cur = this.active();
    if (cur && cur.source === 'local') return cur;
    const taken = this.layouts.map((l) => l.id);
    /** @type {Layout} */
    const fork = cur ? { ...L.forkOf(cur, taken), source: 'local' } : { id: L.uniqueId('my-layout', taken), title: 'My layout', tabs: null, start_tab: '', values: {}, tab: {}, source: 'local' };
    this.layouts.push(fork);
    this.activeId = fork.id;
    this.dirty.add(fork.id);
    this.settings.put({ [ACTIVE_KEY]: fork.id }).catch(() => {});
    bus.emit('toast', { message: cur ? `"${cur.title}" is a repo layout: your changes go to your own copy "${fork.title}".` : `Saved as your layout "${fork.title}".` });
    return fork;
  }

  /** Apply ``fn`` to the active local layout (forking first) and schedule the save. @param {(l: Layout) => Layout} fn @param {{quiet?: boolean}} [o] */
  edit(fn, o = {}) {
    const before = this.activeId;
    const now = this.active();
    if (now && fn(now) === now) return now;                     // nothing changes: no fork, no save
    const cur = this.ensureLocal();
    const next = fn(cur);
    if (next === cur && this.activeId === before) return cur;
    this.layouts = this.layouts.map((l) => (l.id === cur.id ? { ...next, source: 'local' } : l));
    this.dirty.add(cur.id);
    this.saveError = null;
    this.schedule();
    if (!o.quiet || this.activeId !== before) { this.settings.setOverlay(L.overlay(this.active())); this._emit(); }
    return next;
  }

  schedule() {
    if (this.timer) clearTimeout(this.timer);
    this.timer = setTimeout(() => { this.timer = null; this.flush().catch(() => {}); }, SAVE_DELAY_MS);
  }

  /** Save every layout with unsaved changes now. */
  flush() {
    if (this.timer) { clearTimeout(this.timer); this.timer = null; }
    this.chain = this.chain.then(async () => {
      for (const id of Array.from(this.dirty)) {
        const l = this.byId(id);
        this.dirty.delete(id);
        if (!l) continue;
        try {
          let rep = await API.saveLocal(this.ctx.client, L.toSave(l));
          if (rep && rep.schema_registered === false && Object.keys(l.values || {}).length && typeof this.settings.registerSchema === 'function') {
            await this.settings.registerSchema();            // the backend forgot the browser-only settings (restart): tell it, then save again so they are checked
            rep = await API.saveLocal(this.ctx.client, L.toSave(l));
          }
          if (rep && rep.warnings && rep.warnings.length) bus.emit('toast', { kind: 'warn', message: `Layout "${l.title}": ${rep.warnings.slice(0, 3).join('; ')}${rep.warnings.length > 3 ? ` (+${rep.warnings.length - 3} more)` : ''}` });
          if (!this.dirty.has(id)) this.layouts = this.layouts.map((x) => (x.id === id ? { ...rep.layout, source: 'local' } : x));   // not over a newer edit
          this.saveError = null;
        } catch (e) {
          this.saveError = String(/** @type {any} */ (e).message || e);
          this.dirty.add(id);
          bus.emit('toast', { kind: 'error', message: `Layout "${l.title}" was not saved: ${this.saveError}` });
          break;
        }
      }
      for (const fn of Array.from(this.subs)) { try { fn(); } catch (e) { console.error('layout listener', e); } }
    });
    return this.chain;
  }

  // ------------------------------------------------------------------ operations of the Settings section
  /** @param {string} title */
  async saveAs(title) {
    const cur = this.active() || { id: 'my-layout', title: 'My layout', tabs: null, start_tab: '', values: {}, tab: {} };
    const doc = { ...L.saveAs(cur, title, this.layouts.map((l) => l.id)), source: /** @type {'local'} */ ('local') };
    this.layouts.push(doc);
    this.dirty.add(doc.id);
    await this.flush();
    if (this.saveError) { this.layouts = this.layouts.filter((l) => l.id !== doc.id); this.dirty.delete(doc.id); throw new Error(this.saveError); }
    await this.activate(doc.id);
    return doc;
  }

  /** @param {string} id @param {string} title */
  async rename(id, title) {
    const l = this.byId(id);
    if (!l || l.source !== 'local') return;
    this.layouts = this.layouts.map((x) => (x.id === id ? { ...x, title: String(title).trim().slice(0, 80) || x.title } : x));
    this.dirty.add(id);
    await this.flush();
    this._emit();
  }

  /** @param {string} id */
  async remove(id) {
    const l = this.byId(id);
    if (!l || l.source !== 'local') return;
    await this.flush();
    await API.deleteLocal(this.ctx.client, id);
    this.layouts = this.layouts.filter((x) => x.id !== id);
    this.dirty.delete(id);
    if (this.activeId === id) await this.activate('');
    else this._emit();
  }

  /** A local layout whose id a pulled repo layout now uses: saved under a free id, the old file removed. @param {string} id */
  async renameCollision(id) {
    const rep = await API.renameCollision(this.ctx.client, id);
    this.collisions = this.collisions.filter((c) => c.id !== id);
    this.layouts.push({ ...rep.layout, source: 'local' });
    if (this.activeId === id) await this.activate(rep.layout.id); else this._emit();
    return rep.layout;
  }

  /** @param {string} text TOML @returns {Promise<{layout: Layout, warnings: string[]}>} */
  async importText(text) {
    const rep = await API.importText(this.ctx.client, text);
    this.layouts.push({ ...rep.layout, source: 'local' });
    this._emit();
    return rep;
  }

  /** @param {string} id */
  exportText(id) { return API.exportText(this.ctx.client, id); }

  /** @param {'rebase' | 'keep'} how */
  async resolveRepoChange(how) {
    const cur = this.active();
    const repo = cur && cur.based_on ? this.byId(cur.based_on) : undefined;
    if (!cur || cur.source !== 'local' || !repo) return;
    this.edit((l) => (how === 'rebase' ? L.rebase(l, repo) : L.keepMine(l, repo)));
    await this.flush();
    // the backend recomputes repo_changed from the saved sha
  }

  // ------------------------------------------------------------------ ctx.layout(tabId)
  /** The panel and split state of one tab, for the tab's mount. @param {string} tabId */
  forTab(tabId) {
    const self = this;
    const lay = this.active();
    const t = (lay && lay.tab && lay.tab[tabId]) || { panels: {}, splits: {} };
    return {
      enabled: true,
      panels: { ...t.panels },
      splits: { ...t.splits },
      /** @param {string} name @param {boolean} [dflt] */
      panel: (name, dflt = true) => L.panelShown(self.active(), tabId, name, dflt),
      /** @param {string} name @param {number} dflt */
      split: (name, dflt) => L.splitFraction(self.active(), tabId, name, dflt),
      /** @param {string} name @param {boolean} shown */
      setPanel(name, shown) { self.edit((l) => L.withPanel(l, tabId, name, shown), { quiet: true }); },
      /** @param {string} name @param {number} fraction */
      setSplit(name, fraction) { self.edit((l) => L.withSplit(l, tabId, name, fraction), { quiet: true }); },
      /** Gadgets docked on this tab ("<id>[:s|m|l]" strings, js/gadgets). */
      gadgets: () => L.gadgetsOf(self.active(), tabId),
      /** @param {string[]} list */
      setGadgets(list) { self.edit((l) => L.withGadgets(l, tabId, list), { quiet: true }); },
      /** @param {{panels?: Record<string, boolean>, splits?: Record<string, number>}} patch */
      set(patch) {
        self.edit((l) => {
          let n = l;
          for (const [k, v] of Object.entries(patch.panels || {})) n = L.withPanel(n, tabId, k, v);
          for (const [k, v] of Object.entries(patch.splits || {})) n = L.withSplit(n, tabId, k, v);
          return n;
        }, { quiet: true });
      },
    };
  }

  // ------------------------------------------------------------------ banner for a hidden tab
  /** @param {HTMLElement} host the existing #banner element (it may carry the MOCK text) */
  mountBanner(host) {
    this.bannerHost = host;
    this.banner = h('div', { class: 'layout-banner', hidden: true, role: 'status' });
    host.append(this.banner);
    this.offTab = this.ctx.store.subscribe(() => this.renderBanner(), (/** @type {any} */ s) => [s.tab]);
    this.renderBanner();
  }

  renderBanner() {
    const b = this.banner;
    const host = this.bannerHost;
    if (!b || !host) return;
    clear(b);
    const lay = this.active();
    const tab = this.ctx.store.getState().tab;
    if (lay && this.isHidden(tab)) {
      const full = this.byId('full');
      b.append(h('span', null, L.hiddenText(lay, this.tabLabel(tab))), h('span', { class: 'spacer' }),
        h('button', { class: 'btn', type: 'button', title: 'Add this tab to the layout (your own copy if it is a repo layout)',
          onclick: () => this.edit((l) => L.withTabShown(l, tab, true, TAB_IDS)) }, 'Show this tab'),
        h('button', { class: 'btn', type: 'button', onclick: () => { this.activate(full && full.id !== lay.id ? 'full' : '').catch(() => {}); } }, full && full.id !== lay.id ? 'Switch to full' : 'Switch off layout'));
    }
    if (lay && lay.source === 'local' && lay.repo_changed) {
      b.append(h('span', null, `The repo layout "${lay.based_on}" changed since "${lay.title}" was copied from it.`), h('span', { class: 'spacer' }),
        h('button', { class: 'btn', type: 'button', title: 'Take the repo tabs, start tab and settings; keep your panel sizes', onclick: () => { this.resolveRepoChange('rebase').catch(() => {}); } }, 'Re-base'),
        h('button', { class: 'btn', type: 'button', title: 'Keep your layout as it is and stop asking', onclick: () => { this.resolveRepoChange('keep').catch(() => {}); } }, 'Keep mine'));
    }
    b.hidden = b.childNodes.length === 0;
    const own = Array.from(host.childNodes).some((n) => n.nodeType === 3 && (n.textContent || '').trim());
    host.hidden = b.hidden && !own;
  }

  // ------------------------------------------------------------------ top bar quick switcher
  /** @returns {HTMLElement} */
  switcher() {
    const sel = /** @type {HTMLSelectElement} */ (h('select', { class: 'select', 'aria-label': 'Layout', title: 'Layout: which tabs are shown (Settings > Layouts)' }));
    const wrap = h('label', { class: 'layout-switch' }, h('span', { class: 'fb-label' }, 'layout'), sel);
    const fill = () => {
      clear(sel);
      sel.append(h('option', { value: '' }, '(none)'));
      for (const l of this.layouts) sel.append(h('option', { value: l.id }, `${l.title}${l.source === 'repo' ? '' : ' •'}`));
      sel.value = this.activeId;
    };
    fill();
    sel.addEventListener('change', () => { this.activate(sel.value).catch((e) => bus.emit('toast', { kind: 'error', message: String(e && e.message || e) })); });
    this.onChange(fill);
    return wrap;
  }
}
