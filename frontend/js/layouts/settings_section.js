// @ts-check
/**
 * Settings > Layouts: choose the active layout, save a copy, rename, delete, show / hide / reorder tabs, the start tab, reset panel and
 * split state, import / export. Everything goes through the manager (layouts/manager.js); editing a repo layout forks a local copy.
 * Sharing is manual: Export, then commit the file into config/layouts/.
 */
import { h, clear } from '../core/util.js';
import { bus } from '../core/events.js';
import * as L from './layouts_logic.js';
import { TABS } from '../tabs/registry.js';
import { TAB_ORDERS, findTabs, sectionLabel, sortTabs } from '../tabs/tab_list.js';

/** What the list of tabs shows now; kept while the page draws itself again after an edit. */
const view = { q: '', by: 'sidebar' };

/** @typedef {import('./manager.js').LayoutManager} LayoutManager */

/** @param {string} filename @param {string} text */
function download(filename, text) {
  const url = URL.createObjectURL(new Blob([text], { type: 'text/plain;charset=utf-8' }));
  const a = h('a', { href: url, download: filename });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/** @param {any} e */
const say = (e) => bus.emit('toast', { kind: 'error', message: String((e && e.message) || e) });

/**
 * @param {HTMLElement} pane @param {LayoutManager} mgr @param {() => void} rerender
 */
export function renderLayouts(pane, mgr, rerender) {
  clear(pane);
  const lay = mgr.active();
  const sel = /** @type {HTMLSelectElement} */ (h('select', { class: 'select', 'aria-label': 'Active layout' }));
  sel.append(h('option', { value: '' }, '(none: every tab)'));
  for (const l of mgr.layouts) sel.append(h('option', { value: l.id }, `${l.title}  [${l.source}]`));
  sel.value = mgr.activeId;
  sel.addEventListener('change', () => { mgr.activate(sel.value).then(rerender).catch(say); });
  const nameIn = /** @type {HTMLInputElement} */ (h('input', { type: 'text', class: 'input', maxlength: '80', placeholder: 'name', 'aria-label': 'Layout name', value: lay && lay.source === 'local' ? lay.title : '' }));
  const act = (/** @type {string} */ label, /** @type {string} */ title, /** @type {() => Promise<any>} */ fn, /** @type {boolean} */ disabled = false) =>
    h('button', { class: 'btn', type: 'button', title, disabled, onclick: () => { fn().then(rerender).catch(say); } }, label);

  const head = h('header', { class: 'sx-head' }, h('div', { class: 'sx-head-row' }, h('h2', null, 'Layouts')),
    h('p', null, 'Which tabs the sidebar shows, in what order, where the workbench starts, and the size of panels. Features stay switched on and off in the other categories; a layout only hides tabs. Settings is always shown.'));
  /** @type {any[]} */
  const blocks = [head];

  // ---- choose / save
  const rows = [h('div', { class: 'lay-row' }, h('label', null, 'Active layout', sel),
    lay ? h('span', { class: 'lay-note' }, lay.source === 'repo' ? 'repo layout (read-only: a change makes your own copy)' : lay.based_on ? `your copy of "${lay.based_on}"` : 'your layout') : null)];
  rows.push(h('div', { class: 'lay-row' }, nameIn,
    act('Save as…', 'Save the current layout under this name as your own layout', async () => { await mgr.saveAs(nameIn.value); }),
    act('Rename', 'Rename your layout', async () => { if (lay) await mgr.rename(lay.id, nameIn.value); }, !lay || lay.source !== 'local'),
    act('Delete', 'Delete your layout file (repo layouts cannot be deleted)', async () => { if (lay && window.confirm(`Delete your layout "${lay.title}"?`)) await mgr.remove(lay.id); }, !lay || lay.source !== 'local'),
    act('Export', 'Download the layout as a .toml file; to share it, commit it into config/layouts/', async () => { if (lay) download(`${lay.id}.toml`, await mgr.exportText(lay.id)); }, !lay)));
  if (lay && lay.source === 'local' && lay.repo_changed) {
    rows.push(h('div', { class: 'lay-row lay-warn' }, `The repo layout "${lay.based_on}" changed since this copy was made. `,
      act('Re-base', 'Take the repo tabs, start tab and settings; keep your panel sizes', () => mgr.resolveRepoChange('rebase')),
      act('Keep mine', 'Keep this layout as it is', () => mgr.resolveRepoChange('keep'))));
  }
  if (lay && lay.source === 'local' && lay.repo_missing) rows.push(h('div', { class: 'lay-note' }, `The repo layout "${lay.based_on}" no longer exists; this copy stands on its own.`));
  if (mgr.saveError) rows.push(h('div', { class: 'lay-warn' }, `Not saved: ${mgr.saveError}`));
  for (const w of (lay && /** @type {any} */ (lay).warnings) || []) rows.push(h('div', { class: 'lay-warn' }, `warning: ${w}`));
  blocks.push(card(null, rows));

  // ---- tabs
  const all = mgr.allTabs;
  const shown = L.visibleTabs(lay, all);
  const order = [...shown, ...all.filter((t) => !shown.includes(t))];
  const list = h('ul', { class: 'lay-tabs', 'aria-label': 'Tabs of the layout' });
  /** @type {string | null} */ let dragging = null;
  const infos = order.map((id) => { const d = TABS.find((x) => x.id === id); return { id, label: mgr.tabLabel(id), section: d ? d.section : '', title: d ? d.title : '' }; });
  const listed = () => findTabs(sortTabs(infos, view.by, (id) => shown.includes(id)), view.q);
  const search = /** @type {HTMLInputElement} */ (h('input', { type: 'search', class: 'input', placeholder: 'Find a tab', 'aria-label': 'Find a tab in this list', value: view.q, spellcheck: 'false', oninput: () => { view.q = search.value; drawTabs(); } }));
  const orderSel = /** @type {HTMLSelectElement} */ (h('select', { class: 'select', 'aria-label': 'Order of this list', onchange: () => { view.by = orderSel.value; drawTabs(); } }, TAB_ORDERS.map((x) => h('option', { value: x.id }, x.label))));
  orderSel.value = view.by;
  const useOrder = h('button', { class: 'btn', type: 'button', title: 'The tabs of the sidebar take this order, inside each section', onclick: () => {
    const ids = sortTabs(infos, view.by, (id) => shown.includes(id)).map((x) => x.id);
    view.by = 'sidebar';
    mgr.edit((l) => L.withTabOrder(l, ids, all));
    rerender();
  } }, 'Use in the sidebar');
  const drawTabs = () => {
    const plain = view.by === 'sidebar' && !view.q.trim();                   // only then does a move mean what it looks like
    clear(list);
    for (const { id, section } of listed()) {
      const on = shown.includes(id);
      const pinned = id === L.PINNED_TAB;
      const cb = /** @type {HTMLInputElement} */ (h('input', { type: 'checkbox', checked: on, disabled: pinned, 'aria-label': `Show ${mgr.tabLabel(id)}` }));
      cb.addEventListener('change', () => { mgr.edit((l) => L.withTabShown(l, id, cb.checked, all)); rerender(); });
      const i = shown.indexOf(id);
      const li = h('li', { class: `lay-tab${on ? '' : ' off'}`, draggable: on && plain ? 'true' : null, dataset: { tab: id } },
        h('span', { class: 'lay-grip', 'aria-hidden': 'true', title: 'Drag to reorder' }, on && plain ? '⋮⋮' : ''), cb,
        h('span', { class: 'lay-label' }, mgr.tabLabel(id), pinned ? h('span', { class: 'lay-note' }, '  always shown') : null), h('span', { class: 'lay-id' }, sectionLabel({ id, label: '', section })),
        h('button', { class: 'btn btn-icon', type: 'button', title: 'Move up', 'aria-label': `Move ${mgr.tabLabel(id)} up`, disabled: !on || i <= 0, hidden: !plain, onclick: () => { mgr.edit((l) => L.withTabMoved(l, id, -1, all)); rerender(); } }, '↑'),
        h('button', { class: 'btn btn-icon', type: 'button', title: 'Move down', 'aria-label': `Move ${mgr.tabLabel(id)} down`, hidden: !plain, disabled: !on || i < 0 || i >= shown.length - 1, onclick: () => { mgr.edit((l) => L.withTabMoved(l, id, 1, all)); rerender(); } }, '↓'));
      li.addEventListener('dragstart', (e) => { dragging = id; if (e.dataTransfer) { e.dataTransfer.effectAllowed = 'move'; e.dataTransfer.setData('text/plain', id); } });
      li.addEventListener('dragover', (e) => { if (dragging && on) { e.preventDefault(); li.classList.add('dragover'); } });
      li.addEventListener('dragleave', () => li.classList.remove('dragover'));
      li.addEventListener('drop', (e) => {
        e.preventDefault();
        li.classList.remove('dragover');
        if (dragging && on && dragging !== id) { const t = dragging; mgr.edit((l) => L.withTabDropped(l, t, id, all)); rerender(); }
        dragging = null;
      });
      li.addEventListener('dragend', () => { dragging = null; });
      list.append(li);
    }
    if (!list.children.length) list.append(h('li', { class: 'lay-note', role: 'status' }, `No tab for "${view.q.trim()}"`));
    useOrder.hidden = view.by === 'sidebar';
  };
  drawTabs();
  const startSel = /** @type {HTMLSelectElement} */ (h('select', { class: 'select', 'aria-label': 'Start tab' }));
  startSel.append(h('option', { value: '' }, '(first tab)'));
  for (const id of shown) startSel.append(h('option', { value: id }, mgr.tabLabel(id)));
  startSel.value = lay && lay.start_tab && shown.includes(lay.start_tab) ? lay.start_tab : '';
  startSel.addEventListener('change', () => { mgr.edit((l) => L.withStartTab(l, startSel.value)); rerender(); });
  blocks.push(card('Tabs', [h('p', { class: 'lay-note' }, 'Tick the tabs to show; drag the rows or use the arrows to reorder, or sort the list and take that order. A hidden tab can still be opened by its link (a banner offers to show it) and is found with Ctrl+K.'),
    h('div', { class: 'lay-row lay-tools' }, search, h('label', null, 'Sort', orderSel), useOrder), list, h('div', { class: 'lay-row' }, h('label', null, 'Start tab', startSel))]));

  // ---- panels and splits
  const saved = Object.keys((lay && lay.tab) || {});
  blocks.push(card('Panels and splits', [h('p', { class: 'lay-note' }, 'Drag the dividers inside a tab; the sizes are saved in the active layout. '
    + (saved.length ? `Saved for: ${saved.map((t) => mgr.tabLabel(t)).join(', ')}.` : 'Nothing saved yet.')),
  h('div', { class: 'lay-row' }, act('Reset all panels and splits', 'Forget the saved sizes and panels of every tab', async () => { mgr.edit((l) => L.withPanelsReset(l)); }, !saved.length),
    ...saved.map((t) => act(`Reset ${mgr.tabLabel(t)}`, 'Forget the saved sizes and panels of this tab', async () => { mgr.edit((l) => L.withPanelsReset(l, t)); })))]));

  // ---- panel sizes: the same splits as the dividers, as numbers
  /** @param {string} tab @param {(typeof L.SPLIT_CATALOG)[string][number]} sp */
  const sizeRow = (tab, sp) => {
    const cur = L.splitFraction(lay, tab, sp.name, sp.dflt);
    const input = /** @type {HTMLInputElement} */ (h('input', { type: 'number', class: 'input', style: 'width:5.5em', step: '1', min: String(Math.round(sp.min * 100)), max: String(Math.round(sp.max * 100)),
      value: String(Math.round(cur * 100)), 'aria-label': `${mgr.tabLabel(tab)}: ${sp.label}, percent`, 'data-split': `${tab}.${sp.name}` }));
    const apply = () => {
      const v = Number(input.value);
      if (!Number.isFinite(v) || input.value.trim() === '') { input.value = String(Math.round(cur * 100)); return; }
      const f = Math.min(sp.max, Math.max(sp.min, v / 100));
      mgr.edit((l) => L.withSplit(l, tab, sp.name, f));
      rerender();
    };
    input.addEventListener('change', apply);
    input.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); apply(); } });
    const isSet = !!(lay && lay.tab && lay.tab[tab] && sp.name in lay.tab[tab].splits);
    return h('div', { class: 'lay-row', 'data-split-row': `${tab}.${sp.name}` }, h('span', { class: 'lay-grow' }, `${sp.label} (${sp.axis})`), input, h('span', null, '%'),
      act('Reset', `Back to the default (${Math.round(sp.dflt * 100)} %)`, async () => { mgr.edit((l) => L.withSplitReset(l, tab, sp.name)); }, !isSet));
  };
  blocks.push(card('Panel sizes', [h('p', { class: 'lay-note' }, 'The same sizes as the dividers, typed in: the share of the first pane in percent (width for side by side, height for stacked). A change goes to your own copy of a repo layout.'),
    ...[...new Set([...Object.keys(L.SPLIT_CATALOG), ...Object.keys((lay && lay.tab) || {})])].map((tab) => [tab, L.splitsFor(lay, tab)]).filter(([, sps]) => sps.length)
      .flatMap(([tab, sps]) => [h('h4', { class: 'lay-sub' }, mgr.tabLabel(String(tab))), ...sps.map((sp) => sizeRow(String(tab), sp))])]));

  // ---- import
  const ta = /** @type {HTMLTextAreaElement} */ (h('textarea', { class: 'input', rows: '5', style: 'width:100%;max-width:560px;font-family:monospace', placeholder: 'paste the TOML of a layout, or choose a .toml file', 'aria-label': 'Layout TOML' }));
  const file = /** @type {HTMLInputElement} */ (h('input', { type: 'file', accept: '.toml,text/plain', 'aria-label': 'Layout file' }));
  file.addEventListener('change', () => { const f = file.files && file.files[0]; if (f) f.text().then((t) => { ta.value = t; }).catch(say); });
  blocks.push(card('Import', [ta, h('div', { class: 'lay-row' }, file, act('Import', 'Store the layout as your own (a taken id gets a suffix)', async () => {
    const rep = await mgr.importText(ta.value);
    ta.value = '';
    bus.emit('toast', { message: `Imported "${rep.layout.title}" as ${rep.layout.id}${rep.warnings.length ? ` (${rep.warnings.length} warning(s))` : ''}` });
  }))]));

  for (const c of mgr.collisions) {
    blocks.push(card(null, [h('div', { class: 'lay-row lay-warn' }, `Your layout "${c.title}" uses the id "${c.id}", which a repo layout now has, so it is not shown. `,
      act('Rename my copy', 'Save it under a free id and remove the old file', async () => { await mgr.renameCollision(c.id); }))]));
  }

  // ---- where
  const info = [h('div', { class: 'lay-note' }, `Repo layouts: config/layouts/*.toml. Your layouts: ${mgr.localDir || '(unknown)'} (survives a pull).`)];
  for (const p of mgr.problems) info.push(h('div', { class: 'lay-warn' }, p));
  blocks.push(card(null, info));
  pane.append(...blocks);
}

/** @param {string | null} title @param {any[]} rows */
function card(title, rows) {
  return h('section', { class: 'sx-card-wrap' }, title ? h('h3', { class: 'sx-card-title' }, title) : null, h('div', { class: 'sx-card lay-sec', style: 'padding:12px' }, rows));
}
