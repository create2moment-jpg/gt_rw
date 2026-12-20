// @ts-check
/**
 * Gadget host: a right-hand rail on a tab with small views ("gadgets", e.g. the camera image) that follow the global run / sequence / frame.
 * Loaded lazily by main.js (only while ui.gadgets.enabled is on and layouts are on); tabs do not know about it.
 *
 *   const host = createGadgetHost(ctx);
 *   const mountEl = host.wrap(workspaceEl, tabId);   // the element the tab mounts into; the rail sits next to it
 *   ...                                              // tab.unmount()
 *   host.release();                                  // stops every gadget; the DOM is cleared by the caller as before
 *
 * Placement is the active layout's ``[tab.<id>] gadgets = ["camera:m"]`` (through ctx.layout(tabId).gadgets() / setGadgets()), the rail width
 * ``splits.gadgets`` and its collapse ``panels.gadgets``. Pacing is the camera dock's (cameraDock_logic.js): idle debounce, a minimum gap
 * while playing, one update in flight per gadget with one trailing update, a newer frame aborts the older update's signal. No update
 * while the rail is collapsed, a view is maximised or the tab is gone. A gadget never emits 'frame-rendered' (playback does not wait for it).
 * Every mount, update and unmount is isolated: a failing gadget gets an error card (Retry / Remove) and the others and the tab carry on;
 * after three failures in a row it waits for Retry. If the host itself fails the tab mounts as without it.
 */
import { h, clear, isAbortError } from '../core/util.js';
import { createSplit } from '../components/SplitPane.js';
import { loadDelay, createLoadGate, canApply } from '../components/cameraDock_logic.js';
import { gadgetDef, gadgetsFor, tabSupportsGadgets } from './registry.js';
import * as HL from './host_logic.js';
import { menuItems, openMenu } from './menu.js';

/** @typedef {import('./registry.js').GadgetDef} GadgetDef */
/** @typedef {import('./registry.js').GadgetInstance} GadgetInstance */

/** Default rail share (the tab's share of the width) and limits; the same numbers as layouts_logic GENERIC_SPLITS. */
const SPLIT = { dflt: 0.7, min: 0.4, max: 0.92 };
/** An update that has not settled after this long is a failure (error card, the slot is freed). */
const UPDATE_TIMEOUT_MS = 15000;
/** How long the camera dock waits for a new rail to announce a camera gadget before it comes back. */
const DOCK_GRACE_MS = 250;

/** Stylesheet of the rail, added once (index.html stays as it is). */
function ensureCss() {
  if (document.getElementById('gadgets-css')) return;
  document.head.append(h('link', { id: 'gadgets-css', rel: 'stylesheet', href: new URL('../../css/gadgets.css', import.meta.url).href }));
}

/**
 * @typedef {Object} Gadget  one placed gadget
 * @property {GadgetDef} def
 * @property {HL.Size} size
 * @property {HTMLElement} section
 * @property {HTMLElement} body
 * @property {HTMLElement} errEl
 * @property {HTMLElement} titleEl
 * @property {HTMLElement[]} sizeBtns
 * @property {GadgetInstance | null} inst
 * @property {boolean} dead  removed: late results are ignored
 * @property {number} fails  consecutive failures
 * @property {boolean} halted  failed too often: waits for Retry
 * @property {string} shownKey
 * @property {string | null} inFlightKey
 * @property {any} timer
 * @property {number} lastAt
 * @property {AbortController | null} ctl
 * @property {ReturnType<typeof createLoadGate>} gate
 */

/**
 * @param {import('../tabs/registry.js').AppContext} ctx
 * @param {{lookup?: (id: string) => GadgetDef | undefined, list?: (tabId: string) => GadgetDef[], updateTimeoutMs?: number}} [opts]  tests inject their own gadget table and timeout
 */
export function createGadgetHost(ctx, opts = {}) {
  const lookup = opts.lookup || gadgetDef;
  const list = opts.list || gadgetsFor;
  const updateTimeoutMs = opts.updateTimeoutMs || UPDATE_TIMEOUT_MS;
  // What the camera dock was told last. It lives here, not in a tab's rail, so a tab switch (release, then a new rail) does not flash the dock:
  // "camera on screen" is announced at once, "gone" only after DOCK_GRACE_MS without a new rail announcing it again.
  let announced = false;
  /** @type {any} */ let graceTimer = null;
  /** @param {boolean} now */
  function announce(now) {
    if (now) {
      if (graceTimer) { clearTimeout(graceTimer); graceTimer = null; }
      if (announced) return;
    } else if (!announced || graceTimer) return;
    const send = (/** @type {boolean} */ v) => { announced = v; try { ctx.bus.emit('gadgets-shown', { camera: v }); } catch { /* a listener must not break the rail */ } };
    if (now) send(true);
    else graceTimer = setTimeout(() => { graceTimer = null; send(false); }, DOCK_GRACE_MS);
  }
  /** @type {{release: () => void, openMenu: (anchor?: HTMLElement) => void, toggle: () => void} | null} */
  let cur = null;

  /** @param {HTMLElement} workspaceEl @param {string} tabId @returns {HTMLElement} the element the tab mounts into */
  function wrap(workspaceEl, tabId) {
    release();
    const tabHost = h('div', { class: 'tab-host' });
    /** @type {HTMLElement | null} */ let railEl = null;
    try {
      const b = build(tabId, tabHost);
      if (b) { cur = b; railEl = b.el; workspaceEl.append(b.el); return tabHost; }
    } catch (e) {
      console.error('gadgets: the host failed, the tab mounts without a rail', e);
      release();
      if (railEl) railEl.remove();
    }
    workspaceEl.append(tabHost);
    return tabHost;
  }

  function release() {
    if (!cur) return;
    const c = cur;
    cur = null;
    try { c.release(); } catch (e) { console.error('gadgets: release failed', e); }
  }

  /** @param {string} tabId @param {HTMLElement} tabHost */
  function build(tabId, tabHost) {
    if (!ctx.layout || !ctx.layoutManager || !tabSupportsGadgets(tabId)) return null;     // gadgets live in the layout: without layouts there is no rail
    const layoutOf = () => /** @type {any} */ (ctx.layout(tabId));
    const first = layoutOf();
    if (!first || !first.enabled || typeof first.gadgets !== 'function' || typeof first.setGadgets !== 'function') return null;
    ensureCss();
    /** @type {Map<string, Gadget>} */ const gadgets = new Map();
    let disposed = false;
    let active = false;
    /** @type {null | (() => void)} */ let unsub = null;
    const isMax = () => document.documentElement.classList.contains('has-maximized');

    const countEl = h('span', { class: 'gad-count' });
    const btnAdd = h('button', { class: 'btn btn-sm', type: 'button', title: 'Add a gadget to this tab', 'aria-haspopup': 'menu' }, '+ gadget');
    const btnFold = h('button', { class: 'btn btn-icon', type: 'button', title: 'Collapse the gadget rail', 'aria-label': 'Collapse the gadget rail', 'aria-expanded': 'true' }, '»');
    const strip = h('button', { class: 'gad-strip', type: 'button', title: 'Show the gadget rail' });
    const listEl = h('div', { class: 'gad-list' });
    const rail = h('aside', { class: 'gad-rail', 'aria-label': 'Gadgets' },
      h('header', { class: 'gad-rail-head' }, countEl, h('span', { class: 'spacer' }), btnAdd, btnFold), listEl, strip);
    const tabPane = h('div', { class: 'gad-tab' }, tabHost);
    const split = createSplit({ first: tabPane, second: rail, direction: 'row', fraction: layoutOf().split('gadgets', SPLIT.dflt), defaultFraction: SPLIT.dflt,
      min: SPLIT.min, max: SPLIT.max, label: 'Tab and gadget rail: resize', onCommit: (f) => layoutOf().setSplit('gadgets', f) });
    split.el.classList.add('gad-split');

    const collapsed = () => gadgets.size === 0 || !layoutOf().panel('gadgets', true);

    // ---------------------------------------------------------------- pacing (one gadget)
    /** @param {Gadget} g */
    function stopLoading(g) {
      if (g.timer) { clearTimeout(g.timer); g.timer = null; }
      if (g.ctl) g.ctl.abort();
      g.gate.cancel();
    }

    /** @param {Gadget} g */
    function schedule(g) {
      if (g.dead || disposed || !active || !g.inst) return;
      const s = ctx.store.getState();
      const plan = HL.planUpdate({ curKey: HL.keyFor(s, g.def.needs), shownKey: g.shownKey, inFlightKey: g.inFlightKey, playing: s.playing, halted: g.halted });
      if (plan === 'halted' || plan === 'keep' || plan === 'defer') return;
      if (plan === 'settle') { if (g.timer) { clearTimeout(g.timer); g.timer = null; } if (g.ctl) g.ctl.abort(); return; }
      if (plan === 'abort') { if (g.timer) { clearTimeout(g.timer); g.timer = null; } if (g.ctl) g.ctl.abort(); return; }   // its end schedules the next one
      if (g.timer && s.playing) return;                    // playing: a throttle, keep the pending timer
      if (g.timer) clearTimeout(g.timer);                  // idle: a debounce, restart it
      g.timer = setTimeout(() => { g.timer = null; void run(g); }, loadDelay({ now: performance.now(), lastLoadAt: g.lastAt, playing: s.playing }));
    }

    /** @param {Gadget} g */
    async function run(g) {
      if (g.dead || disposed || !active || !g.inst || g.halted || g.inFlightKey !== null) return;   // never two in flight
      const s = ctx.store.getState();
      const key = HL.keyFor(s, g.def.needs);
      g.lastAt = performance.now();
      const ctl = new AbortController();
      g.ctl = ctl;
      g.inFlightKey = key;
      const token = g.gate.begin();
      let timedOut = false;
      /** @type {any} */ let timer = null;
      try {
        const work = Promise.resolve(g.inst.update(HL.snapshotFor(s, g.def.needs), ctl.signal));
        work.catch(() => {});                                  // a late rejection of an update we stopped waiting for is not ours to report
        const limit = new Promise((_, reject) => { timer = setTimeout(() => { timedOut = true; ctl.abort(); reject(new Error(`update did not finish in ${Math.round(updateTimeoutMs / 1000)} s`)); }, updateTimeoutMs); });
        await Promise.race([work, limit]);
        const now = ctx.store.getState();
        if (!ctl.signal.aborted && g.gate.isCurrent(token) && !g.dead && canApply({ curKey: HL.keyFor(now, g.def.needs), key, playing: now.playing })) {
          g.shownKey = key;
          g.fails = 0;
          hideError(g);
        }
      } catch (e) {
        if (timedOut ? !g.dead : !ctl.signal.aborted && !isAbortError(e) && !g.dead && g.gate.isCurrent(token)) { g.shownKey = key; fail(g, e, 'update'); }
      } finally {
        if (timer) clearTimeout(timer);
        if (g.ctl === ctl) g.ctl = null;
        g.inFlightKey = null;
        schedule(g);                                       // the newest state moved on meanwhile: one trailing update
      }
    }

    // ---------------------------------------------------------------- failure
    /** @param {Gadget} g @param {unknown} e @param {'mount' | 'update'} phase */
    function fail(g, e, phase) {
      const f = HL.afterFailure(g.fails);
      g.fails = f.fails;
      g.halted = phase === 'mount' || f.halted;
      showError(g, e);
      emitShown();
      if (f.first) {
        console.error(`gadget ${g.def.id}: ${phase} failed`, e);
        try { ctx.bus.emit('toast', { kind: 'error', message: `Gadget ${g.def.title} failed: ${HL.errorText(e)}` }); } catch { /* a toast must not break the rail */ }
      }
    }

    /** @param {Gadget} g @param {unknown} e */
    function showError(g, e) {
      clear(g.errEl);
      g.errEl.append(h('span', { class: 'gad-err-text' }, `Gadget ${g.def.title} failed: ${HL.errorText(e)}${g.halted ? ' (stopped)' : ''}`),
        h('button', { class: 'btn btn-sm', type: 'button', onclick: () => retry(g) }, 'Retry'),
        h('button', { class: 'btn btn-sm', type: 'button', onclick: () => edit((l) => HL.removeGadget(l, g.def.id)) }, 'Remove'));
      g.errEl.hidden = false;
    }

    /** @param {Gadget} g */
    function hideError(g) {
      if (g.errEl.hidden) return;
      clear(g.errEl);
      g.errEl.hidden = true;
    }

    /** @param {Gadget} g */
    function retry(g) {
      g.fails = 0;
      g.halted = false;
      hideError(g);
      emitShown();
      if (!g.inst) { void startMount(g); return; }
      g.shownKey = '';
      schedule(g);
    }

    // ---------------------------------------------------------------- one gadget: mount, drop
    /** @param {Gadget} g */
    async function startMount(g) {
      try {
        const mod = await g.def.load();
        if (g.dead) return;
        const inst = await mod.mount(g.body, ctx, {
          tabId, size: g.size,
          setTitle: (text) => { g.titleEl.textContent = String(text).slice(0, 80); },
          openTab: (tab) => { if (ctx.store.getState().tab !== tab) ctx.navigate(tab); },
        });
        if (g.dead) { try { inst.unmount(); } catch (e) { console.error('gadget unmount failed', e); } return; }
        g.inst = inst;
        emitShown();
        schedule(g);
      } catch (e) {
        if (!g.dead) fail(g, e, 'mount');
      }
    }

    /** @param {Gadget} g */
    function drop(g) {
      g.dead = true;
      stopLoading(g);
      const inst = g.inst;
      g.inst = null;
      if (inst) { try { inst.unmount(); } catch (e) { console.error(`gadget ${g.def.id}: unmount failed`, e); } }
      g.section.remove();
    }

    /** @param {Gadget} g @param {HL.Size} size */
    function applySize(g, size) {
      g.size = size;
      g.body.style.height = `${HL.SIZE_PX[size]}px`;
      g.sizeBtns.forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.size === size)));
      if (g.inst && typeof g.inst.resize === 'function') { try { g.inst.resize(); } catch (e) { console.error(`gadget ${g.def.id}: resize failed`, e); } }
    }

    /** @param {GadgetDef} def @param {HL.Size} size @returns {Gadget} */
    function create(def, size) {
      const t = def.title;
      const btn = (/** @type {string} */ text, /** @type {string} */ label, /** @type {() => void} */ fn, /** @type {string} */ cls = 'btn btn-icon') =>
        h('button', { class: cls, type: 'button', 'aria-label': label, title: label, onclick: fn }, text);
      const sizeBtns = HL.SIZES.map((s) => h('button', { class: 'btn btn-sm gad-size', type: 'button', 'data-size': s, 'aria-pressed': 'false', 'aria-label': `${t}: height ${s.toUpperCase()}`,
        title: `Height ${HL.SIZE_PX[s]} px`, onclick: () => edit((l) => HL.resizeGadget(l, def.id, s)) }, s.toUpperCase()));
      const titleEl = h('span', { class: 'gad-title' }, t);
      const head = h('header', { class: 'gad-head' }, h('span', { class: 'gad-ico', 'aria-hidden': 'true' }, def.icon), titleEl, h('span', { class: 'spacer' }), ...sizeBtns,
        btn('▲', `Move ${t} up`, () => edit((l) => HL.moveGadget(l, def.id, -1))), btn('▼', `Move ${t} down`, () => edit((l) => HL.moveGadget(l, def.id, 1))),
        btn('×', `Remove ${t}`, () => edit((l) => HL.removeGadget(l, def.id))));
      const errEl = h('div', { class: 'gad-err', role: 'alert', hidden: true });
      const body = h('div', { class: 'gad-body' });
      const section = h('section', { class: 'gad', 'data-gadget': def.id, 'aria-label': t }, head, errEl, body);
      /** @type {Gadget} */
      const g = { def, size, section, body, errEl, titleEl, sizeBtns, inst: null, dead: false, fails: 0, halted: false, shownKey: '', inFlightKey: null, timer: null, lastAt: -1e9, ctl: null, gate: createLoadGate() };
      applySize(g, size);
      return g;
    }

    // ---------------------------------------------------------------- the rail follows the layout
    /** @param {(l: string[]) => string[]} fn */
    function edit(fn) {
      const lay = layoutOf();
      const before = lay.gadgets ? lay.gadgets() : [];
      const next = fn(before);
      if (next === before) return;
      /** @type {Function} */ (lay.setGadgets)(next);
      sync();
    }

    function sync() {
      if (disposed) return;
      const want = HL.parseList(layoutOf().gadgets()).flatMap((p) => {
        const def = lookup(p.id);
        return def && (!def.compatible || def.compatible(tabId)) ? [{ p, def }] : [];
      });
      for (const [id, g] of Array.from(gadgets)) if (!want.some((x) => x.p.id === id)) { drop(g); gadgets.delete(id); }
      for (const { p, def } of want) {
        const size = HL.sizeOrDefault(p.size, def.defaultSize);
        const have = gadgets.get(def.id);
        if (!have) {
          const g = create(def, size);
          gadgets.set(def.id, g);
          void startMount(g);
        } else if (have.size !== size) applySize(have, size);
      }
      want.forEach(({ def }, i) => {
        const g = /** @type {Gadget} */ (gadgets.get(def.id));
        if (listEl.children[i] !== g.section) listEl.insertBefore(g.section, listEl.children[i] || null);
      });
      resubscribe();
      paint();
    }

    function resubscribe() {
      if (unsub) { unsub(); unsub = null; }
      const defs = Array.from(gadgets.values()).map((g) => g.def);
      if (!defs.length) return;
      unsub = ctx.store.subscribe(() => { for (const g of Array.from(gadgets.values())) schedule(g); }, HL.selectorFor(HL.unionNeeds(defs)));
    }

    function paint() {
      const n = gadgets.size;
      const off = collapsed();
      countEl.textContent = `gadgets (${n})`;
      strip.textContent = `gadgets (${n})${n ? '' : ' +'}`;
      strip.setAttribute('aria-label', n ? `Show the gadget rail, ${n} gadgets` : 'Add a gadget');
      split.el.classList.toggle('gad-collapsed', off);
      btnFold.setAttribute('aria-expanded', String(!off));
      refreshActive();
    }

    /** Start or stop all gadgets when the rail is shown / hidden, a view is maximised or the tab goes. */
    function refreshActive() {
      const now = HL.isActive({ collapsed: collapsed(), maximized: isMax(), released: disposed, count: gadgets.size });
      if (now !== active) {
        active = now;
        for (const g of Array.from(gadgets.values())) {
          if (now) { g.shownKey = ''; schedule(g); } else stopLoading(g);
        }
      }
      emitShown();
    }

    /** Tell the camera dock whether a camera gadget is on screen (it steps aside: the same image twice is noise). */
    function emitShown() {
      announce(active && Array.from(gadgets.values()).some((g) => g.def.showsCamera && !g.dead && g.inst !== null && !g.halted));   // a gadget that failed shows no image
    }

    function toggle() {
      const lay = layoutOf();
      lay.setPanel('gadgets', !lay.panel('gadgets', true));
      paint();
    }

    /** @param {HTMLElement} [from] the button that asked (the top-bar one); default: the rail's own */
    function showMenu(from) {
      const anchor = from instanceof HTMLElement ? from : gadgets.size ? btnAdd : strip;
      openMenu(anchor, menuItems(tabId, layoutOf().gadgets(), list), (id) => {
        const def = lookup(id);
        if (!def) return;
        const lay = layoutOf();
        const before = lay.gadgets();
        const next = HL.addGadget(before, id, def.defaultSize);
        if (next === before) { ctx.bus.emit('toast', { kind: 'warn', message: `Gadget ${def.title} cannot be added (already on this tab, or ${HL.MAX_GADGETS} gadgets).` }); return; }
        /** @type {Function} */ (lay.setGadgets)(next);
        if (!lay.panel('gadgets', true)) lay.setPanel('gadgets', true);
        sync();
      });
    }

    btnAdd.addEventListener('click', () => showMenu());
    btnFold.addEventListener('click', toggle);
    strip.addEventListener('click', () => { if (gadgets.size === 0) showMenu(); else toggle(); });
    const mo = new MutationObserver(() => refreshActive());
    let offLayout = () => {};
    const handle = {
      el: split.el,
      openMenu: showMenu,
      toggle,
      release() {
        disposed = true;
        active = false;
        mo.disconnect();
        offLayout();
        if (unsub) { unsub(); unsub = null; }
        for (const g of Array.from(gadgets.values())) drop(g);
        gadgets.clear();
        emitShown();
      },
    };
    try {
      mo.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });
      if (typeof ctx.layoutManager.onChange === 'function') offLayout = ctx.layoutManager.onChange(() => sync());
      sync();
    } catch (e) {
      handle.release();
      throw e;
    }
    return handle;
  }

  return {
    wrap,
    release,
    /** Open the "+ gadget" menu of the open tab (top-bar button). */
    openMenu: (/** @type {HTMLElement} [anchor] */ anchor) => { if (cur) cur.openMenu(anchor); },
    /** Collapse / expand the rail of the open tab. */
    toggle: () => { if (cur) cur.toggle(); },
    /** Is there a rail on the open tab? */
    hasRail: () => cur !== null,
    /** Settings > Gadgets (loaded on demand). ``isStale`` is asked once the module has loaded: true = the Settings page moved on, draw nothing.
     * @param {HTMLElement} pane @param {() => void} rerender @param {() => boolean} [isStale] */
    settingsSection: (pane, rerender, isStale) => import('./settings_section.js').then((m) => { if (!isStale || !isStale()) m.renderGadgets(pane, /** @type {any} */ (ctx.layoutManager), rerender); }),
  };
}
