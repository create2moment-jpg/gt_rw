// @ts-check
/**
 * Settings > Gadgets: per tab, the gadgets docked on its rail: add, remove, reorder, S / M / L. Edits go through the layouts manager
 * (a repo layout is forked into the user's own copy first), the same way the rail's own buttons do.
 */
import { h, clear } from '../core/util.js';
import { withGadgets, gadgetsOf } from '../layouts/layouts_logic.js';
import { gadgetDef, gadgetsFor, tabSupportsGadgets } from './registry.js';
import * as HL from './host_logic.js';

/**
 * @param {HTMLElement} pane
 * @param {import('../layouts/manager.js').LayoutManager | null} mgr
 * @param {() => void} rerender
 */
export function renderGadgets(pane, mgr, rerender) {
  clear(pane);
  const head = h('header', { class: 'sx-head' }, h('div', { class: 'sx-head-row' }, h('h2', null, 'Gadgets')),
    h('p', null, `Small views on a tab's right-hand rail that follow the run, sequence and frame, for example the camera image next to the reference points. At most ${HL.MAX_GADGETS} per tab. The placement is saved in the active layout (a repo layout is copied first).`));
  if (!mgr) {
    pane.append(head, h('p', { class: 'lay-note' }, 'Gadgets need Layouts (Settings > Advanced > layouts.enabled).'));
    return;
  }
  const lay = mgr.active();
  /** @param {string} tab @param {(l: string[]) => string[]} fn */
  const edit = (tab, fn) => {
    const before = gadgetsOf(mgr.active(), tab);
    const next = fn(before);
    if (next !== before) mgr.edit((l) => withGadgets(l, tab, next));
    rerender();
  };
  const rows = mgr.allTabs.filter(tabSupportsGadgets).map((tab) => {
    const placed = HL.parseList(gadgetsOf(lay, tab));
    const chips = placed.map((p) => {
      const def = gadgetDef(p.id);
      const t = def ? def.title : `${p.id} (unknown)`;
      const size = HL.sizeOrDefault(p.size, def ? def.defaultSize : 'm');
      const hidden = !!def && !!def.compatible && !def.compatible(tab);          // placed, but the tab does not show it
      const btn = (/** @type {string} */ text, /** @type {string} */ label, /** @type {() => void} */ fn, /** @type {Record<string, any>} */ extra = {}) =>
        h('button', { class: 'btn btn-sm', type: 'button', 'aria-label': `${label} (${mgr.tabLabel(tab)})`, title: label, onclick: fn, ...extra }, text);
      return h('span', { class: 'lay-row gad-set-item', 'data-gadget': p.id },
        h('span', null, t, hidden ? h('span', { class: 'lay-note' }, ' (not shown on this tab)') : null),
        ...HL.SIZES.map((s) => btn(s.toUpperCase(), `${t}: height ${s.toUpperCase()}`, () => edit(tab, (l) => HL.resizeGadget(l, p.id, s)), { 'aria-pressed': String(s === size) })),
        btn('▲', `Move ${t} up`, () => edit(tab, (l) => HL.moveGadget(l, p.id, -1))),
        btn('▼', `Move ${t} down`, () => edit(tab, (l) => HL.moveGadget(l, p.id, 1))),
        btn('Remove', `Remove ${t}`, () => edit(tab, (l) => HL.removeGadget(l, p.id))));
    });
    const options = gadgetsFor(tab).filter((d) => !placed.some((p) => p.id === d.id));
    const add = /** @type {HTMLSelectElement} */ (h('select', { class: 'select', 'aria-label': `Add a gadget to ${mgr.tabLabel(tab)}`, disabled: placed.length >= HL.MAX_GADGETS || !options.length },
      h('option', { value: '' }, '+ add…'), ...options.map((d) => h('option', { value: d.id }, d.title))));
    add.addEventListener('change', () => {
      const def = gadgetDef(add.value);
      if (def) edit(tab, (l) => HL.addGadget(l, def.id, def.defaultSize));
    });
    return h('div', { class: 'lay-row', 'data-gadget-tab': tab }, h('strong', { style: 'min-width:9em' }, mgr.tabLabel(tab)), ...chips, add);
  });
  pane.append(head, h('section', { class: 'sx-card-wrap' }, h('div', { class: 'sx-card lay-sec', style: 'padding:12px' }, rows)));
}
