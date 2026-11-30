// @ts-check
/**
 * Settings tab (W25): every tunable parameter of the workbench in one place (core/settings.js, backend
 * /api/settings). Search, groups, "modified" badges, the layer that set each value (default, auto: <hardware
 * reason>, config/*.toml, user file, env, this run), per-key reset and "use auto", the apply mode (live / reload /
 * restart), export / import JSON. Per-run overrides for scope=run keys of the current run.
 */
import { h, clear, debounce, downloadBlob } from '../core/util.js';
import { settings, groupRows, parseInput, sourceText } from '../core/settings.js';
import { badge, empty, errorBox } from '../components/ui.js';
import { labelNode } from '../core/labels.js';

const APPLY_TEXT = { live: 'applies immediately', reload: 'applies after reloading the page / reopening the run', restart: 'applies after a backend restart' };

/** @param {HTMLElement} root @param {import('./registry.js').AppContext} ctx */
export function mount(root, ctx) {
  const ts = ctx.tabState('settings');
  ts.q = ts.q ?? '';
  ts.scope = ts.scope ?? 'all';     // all | run
  const search = /** @type {HTMLInputElement} */ (h('input', { type: 'search', class: 'input', placeholder: 'search settings: key, label, value … ("modified", "auto")', value: ts.q, 'data-search': '1', 'aria-label': 'Search settings', style: 'min-width:320px' }));
  const status = h('span', { class: 'dim settings-file' });
  const fileIn = /** @type {HTMLInputElement} */ (h('input', { type: 'file', accept: 'application/json,.json', hidden: true }));
  const scopeSeg = h('span', { class: 'seg' });
  const head = h('div', { class: 'tab-head settings-head' }, h('h2', null, labelNode('settings', 'Settings')), search, scopeSeg,
    h('span', { class: 'spacer' }),
    h('button', { class: 'btn', title: 'Download the user layer as JSON (no data content)', onclick: () => doExport() }, labelNode('export', 'Export')),
    h('button', { class: 'btn', title: 'Merge settings from a JSON export', onclick: () => fileIn.click() }, labelNode('import', 'Import')),
    h('button', { class: 'btn', title: 'Re-detect hardware recommendations (auto layer)', onclick: () => run(() => ctx.client._send('POST', '/api/settings/hardware/refresh', undefined, {}, 'json')) }, labelNode('refresh', 'Re-detect hardware')),
    h('button', { class: 'btn btn-danger', title: 'Reset every setting to its default / config value', onclick: (/** @type {Event} */ e) => confirmThen(/** @type {HTMLElement} */ (e.currentTarget), 'Reset all?', () => run(() => settings.reset({ all: true }))) }, labelNode('reset', 'Reset all')),
    fileIn);
  const body = h('div', { class: 'tab-scroll settings-body' });
  root.append(h('div', { class: 'tab settings' }, head, h('div', { class: 'tab-toolbar' }, status), body));

  /** @param {HTMLElement} btn @param {string} q @param {() => void} fn */
  const confirmThen = (btn, q, fn) => {
    if (btn.dataset.armed === '1') { btn.dataset.armed = ''; btn.textContent = btn.dataset.label || ''; fn(); return; }
    btn.dataset.label = btn.textContent || '';
    btn.dataset.armed = '1';
    btn.textContent = q;
    setTimeout(() => { if (btn.dataset.armed === '1') { btn.dataset.armed = ''; btn.textContent = btn.dataset.label || ''; } }, 4000);
  };
  /** @param {() => Promise<any>} fn */
  const run = async (fn) => {
    try {
      const rep = await fn();
      if (rep && rep.restart_required && rep.restart_required.length) ctx.bus.emit('toast', { kind: 'warn', message: `Saved; restart the backend for: ${rep.restart_required.join(', ')}` });
      else if (rep && rep.reload_required && rep.reload_required.length) ctx.bus.emit('toast', { kind: 'info', message: `Saved; reload the page for: ${rep.reload_required.join(', ')}` });
      await settings.refresh().catch(() => {});
      render();
    } catch (e) {
      const det = /** @type {any} */ (e).details;
      ctx.bus.emit('toast', { kind: 'error', message: `${/** @type {any} */ (e).message}` });
      render(det);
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
      await run(() => settings.importDoc(doc, 'merge'));
    } catch (e) {
      ctx.bus.emit('toast', { kind: 'error', message: `import failed: ${/** @type {any} */ (e).message}` });
    }
    fileIn.value = '';
  });
  const applyQ = debounce(() => { ts.q = search.value; render(); }, 150);
  search.addEventListener('input', applyQ);

  /** @param {any} row */
  const control = (row) => {
    const run_ = ts.scope === 'run' ? ctx.store.getState().run : null;
    const save = async (/** @type {any} */ raw, /** @type {HTMLElement} */ el) => {
      let v;
      try { v = parseInput(row, raw); } catch (e) { el.classList.add('invalid'); el.title = /** @type {any} */ (e).message; return; }
      el.classList.remove('invalid');
      await run(() => settings.put({ [row.key]: v }, { run: run_ }));
    };
    const value = row.value;
    if (row.type === 'bool') {
      const el = /** @type {HTMLInputElement} */ (h('input', { type: 'checkbox', checked: !!value, 'aria-label': row.label }));
      el.addEventListener('change', () => save(el.checked, el));
      return el;
    }
    if (row.type === 'enum') {
      const el = /** @type {HTMLSelectElement} */ (h('select', { class: 'select', 'aria-label': row.label }, ...(row.choices || []).map((/** @type {any} */ c) => h('option', { value: String(c), selected: String(c) === String(value) }, String(c)))));
      el.addEventListener('change', () => save(el.value, el));
      return el;
    }
    const isNum = row.type === 'int' || row.type === 'float';
    const el = /** @type {HTMLInputElement} */ (h('input', {
      type: isNum ? 'number' : 'text', class: isNum ? 'num' : 'input', 'aria-label': row.label,
      value: value === null || value === undefined ? '' : Array.isArray(value) ? value.join(', ') : String(value),
      placeholder: row.nullable ? 'off' : row.type === 'list' ? 'comma separated' : '',
      step: row.type === 'int' ? '1' : 'any', min: row.min ?? null, max: row.max ?? null, style: isNum ? 'width:110px' : 'min-width:240px',
    }));
    el.addEventListener('change', () => save(el.value, el));
    return el;
  };

  /** @param {any} [problems] */
  function render(problems) {
    clear(scopeSeg);
    const curRun = ctx.store.getState().run;
    for (const [v, lab] of /** @type {const} */ ([['all', 'user'], ['run', `run ${curRun || '—'}`]])) {
      scopeSeg.append(h('button', { class: `seg-btn ${ts.scope === v ? 'on' : ''}`, disabled: v === 'run' && !curRun, title: v === 'run' ? 'Per-run overrides (scope = run keys only) of the current run' : 'User settings file', onclick: () => { ts.scope = v; render(); } }, lab));
    }
    const doc = settings.doc;
    clear(body);
    if (!doc) { body.append(empty('Settings not loaded', 'The backend did not answer /api/settings.')); return; }
    status.textContent = `${doc.local ? 'mock mode: browser localStorage' : `user file ${doc.user_file}${doc.user_file_exists ? '' : ' (created on the first change)'}`}`
      + (doc.hardware ? ` · hardware layer: ${doc.hardware.available ? `${doc.hardware.keys.length} recommendations` : doc.hardware.note || 'none'}` : '')
      + ` · precedence: ${(doc.layers || []).join(' < ')}`;
    if (doc.user_file_error) body.append(errorBox(new Error(doc.user_file_error)));
    if ((doc.declaration_errors || []).length) body.append(h('div', { class: 'note warn' }, `declaration errors: ${doc.declaration_errors.map((/** @type {any} */ e) => `${e.module}: ${e.error}`).join('; ')}`));
    let rows = settings.rows();
    if (ts.scope === 'run') rows = rows.filter((/** @type {any} */ r) => r.scope === 'run');
    const groups = groupRows(rows, doc.groups || [], ts.q);
    if (!groups.length) body.append(empty('No setting matches', ts.q ? `Search: ${ts.q}` : undefined));
    for (const g of groups) {
      const gd = (doc.groups || []).find((/** @type {any} */ x) => x.id === g.id);
      const tbl = h('div', { class: 'set-rows' });
      for (const r of g.rows) {
        const err = problems && problems.problems && problems.problems[r.key];
        const src = sourceText(r);
        tbl.append(h('div', { class: `set-row ${r.modified ? 'modified' : ''}`, dataset: { key: r.key } },
          h('div', { class: 'set-name' },
            h('div', { class: 'set-label' }, r.label || r.key, r.modified ? badge('modified', 'warn', 'Set above the defaults / config (user file, env or run)') : null,
              r.auto ? badge('auto', 'tp', r.auto_reason || '') : null, r.pending_restart ? badge('restart pending', 'fp', `running value ${JSON.stringify(r.runtime)}`) : null),
            h('div', { class: 'set-key mono' }, r.key, r.unit ? ` [${r.unit}]` : ''),
            r.description ? h('div', { class: 'set-desc' }, r.description) : null,
            r.problems ? h('div', { class: 'set-err' }, Object.values(r.problems).join('; ')) : null,
            err ? h('div', { class: 'set-err' }, err) : null),
          h('div', { class: 'set-ctl' }, control(r)),
          h('div', { class: 'set-meta' },
            h('span', { class: `src src-${r.auto ? 'hardware' : r.source}`, title: `layers: ${JSON.stringify(r.layers)}` }, src),
            h('span', { class: `apply apply-${r.apply}`, title: APPLY_TEXT[/** @type {keyof typeof APPLY_TEXT} */ (r.apply)] || '' }, r.apply),
            r.runtime !== undefined && !r.pending_restart ? h('span', { class: 'dim', title: 'value in use by the running backend' }, `running ${JSON.stringify(r.runtime)}`) : null),
          h('div', { class: 'set-act' },
            r.auto_reason && !r.auto ? h('button', { class: 'btn btn-sm', title: `use the hardware recommendation: ${JSON.stringify(r.layers && r.layers.hardware)} (${r.auto_reason})`, onclick: () => run(() => settings.useAuto([r.key])) }, labelNode('auto', 'use auto')) : null,
            r.modified || (ts.scope === 'run' && r.source === 'run') ? h('button', { class: 'btn btn-sm', title: 'Reset to the next layer below', onclick: () => run(() => settings.reset({ keys: [r.key], run: ts.scope === 'run' ? ctx.store.getState().run : null })) }, '↩ reset') : null)));
      }
      body.append(h('section', { class: 'set-group' },
        h('div', { class: 'set-group-head' }, h('h3', null, g.title), gd ? h('span', { class: 'dim' }, gd.description) : null, h('span', { class: 'spacer' }),
          h('button', { class: 'btn btn-ghost btn-sm', title: `Reset every ${g.title} setting`, onclick: () => run(() => settings.reset({ group: g.id, run: ts.scope === 'run' ? ctx.store.getState().run : null })) }, 'reset group')),
        tbl));
    }
    if (Object.keys(doc.orphans || {}).length) body.append(h('div', { class: 'note' }, `Unknown keys kept in the user file: ${Object.keys(doc.orphans).join(', ')}`));
  }
  render();
  const off = settings.on('', () => { if (!root.contains(document.activeElement) || /** @type {HTMLElement} */ (document.activeElement).tagName === 'BUTTON') render(); });
  const unsub = ctx.store.subscribe(() => render(), (s) => [s.run]);
  return { unmount() { off(); unsub(); } };
}
