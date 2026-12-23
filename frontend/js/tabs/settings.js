// @ts-check
/**
 * Settings tab (W25; redesigned 2026-12-05 after the owner's "modern, Apple philosophy" request).
 *
 * Two panes like System Settings: a sidebar (search, "Changed", categories with an icon) and one category at a time
 * on the right. Each category shows its everyday settings in one rounded card; the rest is in a folded "Advanced"
 * card, sub-grouped. Every row is: label + one line of explanation on the left, the right control on the right
 * (switch, segmented buttons, menu, number with unit, tags, text). A changed value gets a blue dot and "Reset".
 * Technical details (key, which layer set the value, when it applies, the running value, the hardware
 * recommendation) are one ⓘ away. Per-run overrides: "This run" in the header of categories with run settings.
 * Layout rules: tabs/settings_logic.js. Values: core/settings.js (backend /api/settings).
 */
import { h, clear, debounce, downloadBlob } from '../core/util.js';
import { settings, parseInput, sourceText } from '../core/settings.js';
import { empty, errorBox } from '../components/ui.js';
import { TAB_IDS } from './registry.js';
import * as SL from './settings_logic.js';
import { bus } from '../core/events.js';
import { renderUpdate } from './settings_update.js';
import { badgeState } from './update_logic.js';
import { createPathsPage } from './settings_paths.js';

/** @param {HTMLElement} root @param {import('./registry.js').AppContext} ctx */
export function mount(root, ctx) {
  const ts = ctx.tabState('settings');
  ts.q = ts.q ?? '';
  ts.cat = ts.cat || 'appearance';
  ts.scope = ts.scope ?? 'all';            // all | run (per-run overrides of the current run)
  ts.adv = ts.adv || {};                   // category -> Advanced card open
  ts.info = ts.info || {};                 // key -> details open
  /** @type {string[]} */ let configNames = [];
  /** @type {any} */ let updateSt = null;   // Software Update status (top bar check, bus 'update-status')

  const paths = createPathsPage(ctx, () => render());

  const searchIn = /** @type {HTMLInputElement} */ (h('input', { type: 'search', class: 'sx-search', placeholder: 'Search', value: ts.q, 'aria-label': 'Search settings' }));
  const nav = h('nav', { class: 'sx-nav', 'aria-label': 'Settings categories' });
  const pane = h('div', { class: 'sx-pane tab-scroll' });
  const fileIn = /** @type {HTMLInputElement} */ (h('input', { type: 'file', accept: 'application/json,.json', hidden: true }));
  const foot = h('div', { class: 'sx-foot' },
    h('button', { class: 'sx-link', title: 'Download your settings as JSON (no data)', onclick: () => doExport() }, 'Export…'),
    h('button', { class: 'sx-link', title: 'Merge settings from a JSON export', onclick: () => fileIn.click() }, 'Import…'),
    h('button', { class: 'sx-link', title: 'Look at this machine again and refresh the automatic (hardware) values', onclick: () => act(() => ctx.client._send('POST', '/api/settings/hardware/refresh', undefined, {}, 'json')) }, 'Re-detect hardware'),
    h('button', { class: 'sx-link danger', onclick: (/** @type {Event} */ e) => confirmThen(/** @type {HTMLElement} */ (e.currentTarget), 'Click again to reset everything', () => act(() => settings.reset({ all: true }))) }, 'Reset all…'),
    fileIn);
  root.append(h('div', { class: 'tab settings sx' }, h('aside', { class: 'sx-side' }, h('div', { class: 'sx-search-wrap' }, searchIn), nav, foot), pane));

  /** @param {HTMLElement} btn @param {string} q @param {() => void} fn */
  const confirmThen = (btn, q, fn) => {
    if (btn.dataset.armed === '1') { btn.dataset.armed = ''; btn.textContent = btn.dataset.label || ''; fn(); return; }
    btn.dataset.label = btn.textContent || '';
    btn.dataset.armed = '1';
    btn.textContent = q;
    setTimeout(() => { if (btn.dataset.armed === '1') { btn.dataset.armed = ''; btn.textContent = btn.dataset.label || ''; } }, 4000);
  };
  /** @param {() => Promise<any>} fn */
  const act = async (fn) => {
    try {
      const rep = await fn();
      if (rep && rep.restart_required && rep.restart_required.length) ctx.bus.emit('toast', { kind: 'warn', message: 'Saved. Restart the workbench to apply it.' });
      else if (rep && rep.reload_required && rep.reload_required.length) ctx.bus.emit('toast', { kind: 'info', message: 'Saved. Reload the page to apply it.' });
      await settings.refresh().catch(() => {});
      render();
    } catch (e) {
      ctx.bus.emit('toast', { kind: 'error', message: `${/** @type {any} */ (e).message}` });
      render(/** @type {any} */ (e).details);
    }
  };
  const doExport = async () => {
    const doc = await settings.exportDoc();
    downloadBlob(`gt_workbench_settings_${new Date().toISOString().slice(0, 10)}.json`, JSON.stringify(doc, null, 2), 'application/json');
  };
  fileIn.addEventListener('change', async () => {
    const f = fileIn.files && fileIn.files[0];
    if (!f) return;
    try {
      const doc = JSON.parse(await f.text());
      await act(() => settings.importDoc(doc, 'merge'));
    } catch (e) {
      ctx.bus.emit('toast', { kind: 'error', message: `import failed: ${/** @type {any} */ (e).message}` });
    }
    fileIn.value = '';
  });
  searchIn.addEventListener('input', debounce(() => { ts.q = searchIn.value; render(); }, 120));

  const runId = () => (ts.scope === 'run' ? ctx.store.getState().run : null);

  /** @param {any} r @param {any} raw @param {HTMLElement} el */
  const save = async (r, raw, el) => {
    let v;
    try { v = parseInput(r, raw); } catch (e) { el.classList.add('invalid'); el.title = /** @type {any} */ (e).message; return; }
    el.classList.remove('invalid');
    await act(() => settings.put({ [r.key]: v }, { run: runId() }));
  };

  // ------------------------------------------------------------------ controls
  /** @param {any} r */
  const control = (r) => {
    const kind = SL.controlKind(r);
    const v = r.value;
    // read-only over HTTP (the backend refuses a write): shown, not editable
    if (r.readonly) return h('code', { class: 'sx-text sx-ro', title: 'Read-only here: set it where the backend runs (environment variable or config file)' }, v === null || v === undefined || v === '' ? '(not set)' : String(v));
    if (kind === 'switch') {
      const el = /** @type {HTMLInputElement} */ (h('input', { type: 'checkbox', role: 'switch', class: 'sx-switch', checked: !!v, 'aria-label': r.label || r.key }));
      el.addEventListener('change', () => save(r, el.checked, el));
      return el;
    }
    if (kind === 'segmented') {
      const seg = h('div', { class: 'sx-seg', role: 'radiogroup', 'aria-label': r.label || r.key });
      for (const c of r.choices || []) {
        const on = String(c) === String(v);
        const b = h('button', { type: 'button', role: 'radio', 'aria-checked': on ? 'true' : 'false', class: on ? 'on' : '' }, SL.choiceText(r.key, c));
        b.addEventListener('click', () => { if (!on) save(r, String(c), seg); });
        seg.append(b);
      }
      return seg;
    }
    if (kind === 'menu') {
      const el = /** @type {HTMLSelectElement} */ (h('select', { class: 'sx-menu', 'aria-label': r.label || r.key },
        ...(r.choices || []).map((/** @type {any} */ c) => h('option', { value: String(c), selected: String(c) === String(v) }, SL.choiceText(r.key, c)))));
      el.addEventListener('change', () => save(r, el.value, el));
      return el;
    }
    if (kind === 'number') {
      const el = /** @type {HTMLInputElement} */ (h('input', {
        type: 'number', class: 'sx-num', 'aria-label': r.label || r.key, value: v === null || v === undefined ? '' : String(v),
        placeholder: r.nullable ? 'Off' : '', step: r.type === 'int' ? '1' : 'any', min: r.min ?? null, max: r.max ?? null,
      }));
      el.addEventListener('change', () => save(r, el.value, el));
      return h('span', { class: 'sx-numwrap' }, el, r.unit ? h('span', { class: 'sx-unit' }, r.unit) : null);
    }
    if (kind === 'tags') return tags(r);
    const el = /** @type {HTMLInputElement} */ (h('input', {
      type: 'text', class: 'sx-text', 'aria-label': r.label || r.key, spellcheck: 'false',
      value: v === null || v === undefined ? '' : Array.isArray(v) ? v.join(', ') : String(v),
      placeholder: r.nullable ? 'Off' : r.type === 'list' ? 'comma separated' : 'Not set',
    }));
    el.addEventListener('change', () => save(r, el.value, el));
    return el;
  };

  /** Tag list (chips with ×, a field to add; My configs suggests the registry's configs). @param {any} r */
  const tags = (r) => {
    const list = Array.isArray(r.value) ? r.value.map(String) : [];
    const box = h('div', { class: 'sx-tags' });
    const put = (/** @type {string[]} */ next) => act(() => settings.put({ [r.key]: next }, { run: runId() }));
    for (const t of list) {
      box.append(h('span', { class: 'sx-tag' }, t,
        h('button', { type: 'button', class: 'sx-tag-x', 'aria-label': `Remove ${t}`, title: 'Remove', onclick: () => put(SL.toggleTag(list, t, false)) }, '×')));
    }
    const listId = `sx-dl-${r.key.replace(/[^a-z0-9]/gi, '_')}`;
    const add = /** @type {HTMLInputElement} */ (h('input', { type: 'text', class: 'sx-tag-in', placeholder: list.length ? 'Add…' : 'Add one…', spellcheck: 'false', list: r.key === 'configs.favorites' ? listId : null, 'aria-label': `Add to ${r.label || r.key}` }));
    const commit = () => { if (add.value.trim()) put(SL.toggleTag(list, add.value, true)); };
    add.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); commit(); } });
    add.addEventListener('change', () => { if (r.key === 'configs.favorites' && configNames.includes(add.value.trim())) commit(); });
    box.append(add);
    if (r.key === 'configs.favorites') box.append(h('datalist', { id: listId }, configNames.map((n) => h('option', { value: n }))));
    return box;
  };

  // ------------------------------------------------------------------ rows and cards
  /** @param {any} r @param {any} [problems] */
  let layoutsTok = 0;   // a render that starts while the Layouts section loads makes the late result stale
  /** Layouts add-on: a row whose value the active layout overlays says so (the overlay beats the saved value while the layout is active). @param {string} key */
  const overlaidBy = (key) => {
    const lm = /** @type {any} */ (ctx).layoutManager;
    const lay = lm && lm.active();
    if (!lay || !Object.prototype.hasOwnProperty.call(settings.overlay || {}, key)) return null;
    return h('div', { class: 'sx-note warn', 'data-layout-overlay': key }, `Set by layout "${lay.title}" while it is active; a value saved here applies after you switch layout. `,
      h('button', { type: 'button', class: 'sx-link sm', onclick: () => { ts.cat = 'layouts'; ts.q = ''; searchIn.value = ''; render(); } }, 'Open Layouts'));
  };
  const row = (r, problems) => {
    const err = (problems && problems.problems && problems.problems[r.key]) || (r.problems ? Object.values(r.problems).join('; ') : '');
    const note = SL.applyNote(r);
    const open = !!ts.info[r.key];
    const infoBtn = h('button', { type: 'button', class: `sx-i ${open ? 'on' : ''}`, 'aria-expanded': open ? 'true' : 'false', 'aria-label': `Details of ${r.label || r.key}`, title: 'Details' }, 'ⓘ');
    infoBtn.addEventListener('click', () => { ts.info[r.key] = !open; render(); });
    const reset = !r.readonly && (r.modified || (ts.scope === 'run' && r.source === 'run'))
      ? h('button', { type: 'button', class: 'sx-link sm', title: 'Back to the default', onclick: () => act(() => settings.reset({ keys: [r.key], run: runId() })) }, 'Reset') : null;
    return h('div', { class: `sx-row ${r.modified ? 'changed' : ''}`, dataset: { key: r.key } },
      h('div', { class: 'sx-text-col' },
        h('div', { class: 'sx-label' }, r.modified ? h('span', { class: 'sx-dot', title: 'Changed by you' }) : null, r.label || r.key,
          r.auto ? h('span', { class: 'sx-cap', title: r.auto_reason || 'set for this machine' }, 'Auto') : null),
        r.description ? h('div', { class: 'sx-desc' }, r.description) : null,
        note ? h('div', { class: 'sx-note' }, note) : null,
        overlaidBy(r.key),
        r.action && r.action.tab && TAB_IDS.includes(r.action.tab) ? h('div', null, h('button', { type: 'button', class: 'btn btn-sm btn-primary', 'data-action': r.action.tab, onclick: () => {
          if (r.action.state) for (const [k, v] of Object.entries(r.action.state)) if (!['__proto__', 'constructor', 'prototype'].includes(k)) ctx.tabState(r.action.tab)[k] = v;
          ctx.navigate(r.action.tab);
        } }, r.action.label || 'Open')) : null,
        r.pending_restart ? h('div', { class: 'sx-note warn' }, `Restart pending (running: ${JSON.stringify(r.runtime)})`) : null,
        err ? h('div', { class: 'sx-err' }, err) : null,
        open ? h('div', { class: 'sx-details' },
          h('div', null, h('span', { class: 'dim' }, 'Key '), h('code', null, r.key)),
          h('div', null, h('span', { class: 'dim' }, 'Set by '), sourceText(r)),
          r.runtime !== undefined ? h('div', null, h('span', { class: 'dim' }, 'Running value '), JSON.stringify(r.runtime)) : null,
          r.auto_reason && !r.auto ? h('div', null, h('span', { class: 'dim' }, 'Recommended for this machine '), JSON.stringify(r.layers && r.layers.hardware), ' ',
            h('button', { type: 'button', class: 'sx-link sm', onclick: () => act(() => settings.useAuto([r.key])) }, 'Use it')) : null,
          r.scope === 'run' ? h('div', { class: 'dim' }, 'Can be set per run (This run, at the top).') : null) : null),
      h('div', { class: 'sx-ctl' }, control(r), reset, infoBtn));
  };
  /** @param {string | null} title @param {any[]} rows @param {any} [problems] */
  const card = (title, rows, problems) => h('section', { class: 'sx-card-wrap' },
    title ? h('h3', { class: 'sx-card-title' }, title) : null,
    h('div', { class: 'sx-card' }, rows.map((r) => row(r, problems))));

  // ------------------------------------------------------------------ render
  /** @param {any} [problems] */
  function render(problems) {
    layoutsTok++;
    const doc = settings.doc;
    clear(nav);
    clear(pane);
    if (!doc) { pane.append(empty('Settings are not loaded', 'The workbench backend did not answer.')); return; }
    let rows = settings.rows();
    const curRun = ctx.store.getState().run;
    if (ts.scope === 'run' && !curRun) ts.scope = 'all';
    const side = SL.sidebar(rows);
    const lm = /** @type {any} */ (ctx).layoutManager || null;   // the Layouts add-on (js/layouts), only while layouts.enabled is on
    const gd = /** @type {any} */ (ctx).gadgets || null;                   // the Gadgets add-on (js/gadgets), only while ui.gadgets.enabled and layouts are on
    const gdWanted = !gd && settings.get('ui.gadgets.enabled', false) === true;   // switched on, but Layouts is off: say what is missing
    if (ts.cat === 'layouts' && !lm) ts.cat = 'appearance';
    if (ts.cat === 'gadgets' && !gd && !gdWanted) ts.cat = 'appearance';
    if (ts.cat !== 'paths' && ts.cat !== 'update' && ts.cat !== 'layouts' && ts.cat !== 'gadgets' && !side.some((c) => c.id === ts.cat) && side.length) ts.cat = side[0].id;
    const ub = badgeState(updateSt);
    nav.append(h('button', { type: 'button', class: `sx-item ${!ts.q && ts.cat === 'paths' ? 'on' : ''}`, 'aria-current': !ts.q && ts.cat === 'paths' ? 'page' : null,
      onclick: () => { ts.cat = 'paths'; ts.q = ''; searchIn.value = ''; paths.forget(); render(); pane.scrollTop = 0; } },
    h('span', { class: 'sx-ico', style: 'background:#34c759' }, '⌂'), h('span', { class: 'sx-item-t' }, 'Paths & variables')));
    nav.append(h('button', { type: 'button', class: `sx-item ${!ts.q && ts.cat === 'update' ? 'on' : ''}`, 'aria-current': !ts.q && ts.cat === 'update' ? 'page' : null,
      onclick: () => { ts.cat = 'update'; ts.q = ''; searchIn.value = ''; render(); pane.scrollTop = 0; } },
    h('span', { class: 'sx-ico', style: 'background:#0a84ff' }, '↓'), h('span', { class: 'sx-item-t' }, 'Software Update'),
    ub.show ? h('span', { class: 'sx-badge up-dot', title: ub.title }, ub.kind === 'restart' ? '↻' : String(updateSt.behind)) : null));
    if (lm) {   // Layouts add-on
      nav.append(h('button', { type: 'button', class: `sx-item ${!ts.q && ts.cat === 'layouts' ? 'on' : ''}`, 'aria-current': !ts.q && ts.cat === 'layouts' ? 'page' : null,
        onclick: () => { ts.cat = 'layouts'; ts.q = ''; searchIn.value = ''; render(); pane.scrollTop = 0; } },
      h('span', { class: 'sx-ico', style: 'background:#ff9f0a' }, '▦'), h('span', { class: 'sx-item-t' }, 'Layouts')));
    }
    if (gd || gdWanted) {   // Gadgets add-on
      nav.append(h('button', { type: 'button', class: `sx-item ${!ts.q && ts.cat === 'gadgets' ? 'on' : ''}`, 'aria-current': !ts.q && ts.cat === 'gadgets' ? 'page' : null,
        onclick: () => { ts.cat = 'gadgets'; ts.q = ''; searchIn.value = ''; render(); pane.scrollTop = 0; } },
      h('span', { class: 'sx-ico', style: 'background:#30b0c7' }, '▤'), h('span', { class: 'sx-item-t' }, 'Gadgets')));
    }
    nav.append(h('div', { class: 'sx-sep' }));
    const changed = rows.filter((r) => r.modified).length;
    if (changed) {
      nav.append(h('button', { type: 'button', class: `sx-item ${ts.q === 'changed' ? 'on' : ''}`, onclick: () => { ts.q = ts.q === 'changed' ? '' : 'changed'; searchIn.value = ts.q; render(); } },
        h('span', { class: 'sx-ico', style: 'background:#0a84ff' }, '●'), h('span', { class: 'sx-item-t' }, 'Changed by you'), h('span', { class: 'sx-badge' }, String(changed))));
      nav.append(h('div', { class: 'sx-sep' }));
    }
    for (const c of side) {
      nav.append(h('button', { type: 'button', class: `sx-item ${!ts.q && c.id === ts.cat ? 'on' : ''}`, 'aria-current': !ts.q && c.id === ts.cat ? 'page' : null,
        onclick: () => { ts.cat = c.id; ts.q = ''; searchIn.value = ''; render(); pane.scrollTop = 0; } },
      h('span', { class: 'sx-ico', style: `background:${c.tint}` }, c.icon), h('span', { class: 'sx-item-t' }, c.title),
      c.changed ? h('span', { class: 'sx-badge', title: `${c.changed} changed` }, String(c.changed)) : null));
    }
    if (doc.user_file_error) pane.append(errorBox(new Error(doc.user_file_error)));
    if ((doc.declaration_errors || []).length) pane.append(h('div', { class: 'note warn' }, `declaration errors: ${doc.declaration_errors.map((/** @type {any} */ e) => `${e.module}: ${e.error}`).join('; ')}`));

    if (!ts.q && ts.cat === 'layouts' && lm) {
      const tok = layoutsTok;
      import('../layouts/settings_section.js').then((m) => { if (tok === layoutsTok && ts.cat === 'layouts' && !ts.q) m.renderLayouts(pane, lm, () => render()); })
        .catch((e) => pane.append(errorBox(e)));
      return;
    }
    if (!ts.q && ts.cat === 'gadgets' && (gd || gdWanted)) {
      if (gd) {
        const tok = layoutsTok;
        // the same guard as the Layouts section: a render that started meanwhile (another category, a search) makes this late result stale
        const stale = () => tok !== layoutsTok || ts.cat !== 'gadgets' || !!ts.q;
        gd.settingsSection(pane, () => render(), stale).catch((/** @type {any} */ e) => { if (!stale()) pane.append(errorBox(e)); });
      } else {   // Gadgets are on, Layouts is off: one click turns Layouts on too (both apply after a reload)
        pane.append(h('header', { class: 'sx-head' }, h('div', { class: 'sx-head-row' }, h('h2', null, 'Gadgets')),
          h('p', null, 'Gadgets are switched on, but they are placed in the active layout, so Layouts must be on too.')),
        h('div', { class: 'sx-card-wrap' }, h('div', { class: 'sx-card', style: 'padding:12px' },
          h('button', { class: 'btn', type: 'button', onclick: () => {
            settings.put({ 'layouts.enabled': true }).then(() => bus.emit('toast', { message: 'Layouts switched on: reload the page to apply.' }))
              .catch((/** @type {any} */ e) => bus.emit('toast', { kind: 'error', message: `layouts.enabled: ${e && e.message ? e.message : e}` }));
          } }, 'Turn on Layouts too'))));
      }
      return;
    }
    if (!ts.q && ts.cat === 'paths') {
      paths.render(pane);
      return;
    }
    if (!ts.q && ts.cat === 'update') {
      renderUpdate(pane, ctx, () => render());
      return;
    }
    if (ts.q) {   // search results across every category
      const hits = SL.search(rows, ts.q);
      pane.append(h('header', { class: 'sx-head' }, h('h2', null, ts.q === 'changed' ? 'Changed by you' : 'Search'),
        h('p', null, hits.length ? `${hits.length} setting${hits.length === 1 ? '' : 's'}` : `Nothing matches “${ts.q}”.`)));
      for (const c of SL.CATEGORIES) {
        const rs = hits.filter((r) => SL.categoryOf(r) === c.id);
        if (rs.length) pane.append(card(c.title, rs, problems));
      }
    } else {
      const cat = SL.CATEGORIES.find((c) => c.id === ts.cat) || SL.CATEGORIES[0];
      let cr = rows.filter((r) => SL.categoryOf(r) === cat.id);
      const hasRun = cr.some((r) => r.scope === 'run');
      if (ts.scope === 'run') cr = cr.filter((r) => r.scope === 'run');
      const scopeSeg = hasRun ? h('div', { class: 'sx-seg sm', role: 'radiogroup', 'aria-label': 'Applies to' },
        ...[['all', 'All runs'], ['run', 'This run']].map(([v, t]) => {
          const b = h('button', { type: 'button', role: 'radio', 'aria-checked': ts.scope === v ? 'true' : 'false', class: ts.scope === v ? 'on' : '', disabled: v === 'run' && !curRun,
            title: v === 'run' ? `Only for run ${curRun || '(none open)'}` : 'Your settings for every run' }, t);
          b.addEventListener('click', () => { ts.scope = v; render(); });
          return b;
        })) : null;
      pane.append(h('header', { class: 'sx-head' },
        h('div', { class: 'sx-head-row' }, h('span', { class: 'sx-ico lg', style: `background:${cat.tint}` }, cat.icon), h('h2', null, cat.title), h('span', { class: 'spacer' }), scopeSeg),
        h('p', null, cat.blurb)));
      const lay = SL.layout(cr);
      if (lay.main.length) pane.append(card(null, lay.main, problems));
      if (lay.advanced.length) {
        const open = !!ts.adv[cat.id];
        const n = lay.advanced.reduce((a, s) => a + s.rows.length, 0);
        const tog = h('button', { type: 'button', class: 'sx-adv', 'aria-expanded': open ? 'true' : 'false' },
          h('span', { class: `sx-chev ${open ? 'open' : ''}` }, '›'), `Advanced`, h('span', { class: 'sx-adv-n' }, `${n} setting${n === 1 ? '' : 's'}`));
        tog.addEventListener('click', () => { ts.adv[cat.id] = !open; render(); });
        pane.append(tog);
        if (open) for (const s of lay.advanced) pane.append(card(s.title, s.rows, problems));
      }
      if (!cr.length) pane.append(empty('Nothing to set here', ts.scope === 'run' ? 'No per-run settings in this category.' : undefined));
    }
    pane.append(h('p', { class: 'sx-file' }, doc.local ? 'Saved in this browser (no backend).' : `Saved to ${doc.user_file}`));
    if (Object.keys(doc.orphans || {}).length) pane.append(h('p', { class: 'sx-file' }, `Unknown keys kept in the file: ${Object.keys(doc.orphans).join(', ')}`));
  }

  render();
  // config names for the My configs suggestions (Run Control's list of config_collection.py)
  ctx.client._send('GET', '/api/x/launcher/configs', undefined, undefined, 'json')
    .then((/** @type {any} */ r) => { configNames = (r && r.names) || []; if (ts.cat === 'model') render(); }).catch(() => {});
  const off = settings.on('', () => {
    const a = /** @type {HTMLElement | null} */ (document.activeElement);
    if (!root.contains(a) || !a || a.tagName === 'BUTTON' || a.getAttribute('role') === 'switch') render();
  });
  const unsub = ctx.store.subscribe(() => render(), (s) => [s.run]);
  const offSt = bus.on('update-status', (/** @type {any} */ st) => { updateSt = st; render(); });
  bus.emit('update-check');   // the sidebar badge of Software Update
  const offOpen = bus.on('settings-open', (/** @type {any} */ cat) => { ts.cat = String(cat); ts.q = ''; searchIn.value = ''; render(); });
  return { unmount() { paths.unmount(); off(); unsub(); if (typeof offSt === 'function') offSt(); if (typeof offOpen === 'function') offOpen(); } };
}
