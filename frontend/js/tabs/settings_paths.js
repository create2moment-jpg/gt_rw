// @ts-check
/**
 * Settings > Paths & variables: the folders that matter as plain fields with a check, and (developer mode) every variable the tool knows.
 * The backend checks and stores (/api/x/paths); dataset folder and results store are the ordinary settings sensor_state.*.
 */
import { h, clear } from '../core/util.js';
import { badge, errorBox } from '../components/ui.js';
import { settings } from '../core/settings.js';
import { developerMode, DEVELOPER_KEY } from '../core/mode.js';
import { LauncherApi } from './ext/launcher_api.js';
import { openBrowser } from './ext/launcher_browse.js';
import { checkBadge, filterVariables, losingText, mfCheck, saveStore } from './settings_paths_logic.js';

/** @typedef {import('./registry.js').AppContext} AppContext */

/** @param {AppContext} ctx @param {() => void} rerender the Settings tab draws itself again */
export function createPathsPage(ctx, rerender) {
  /** @type {any} */ let data = null;
  /** @type {any} */ let mf = null;
  /** @type {unknown} */ let failed = null;
  let loading = false;
  let gone = false;
  let open = false;
  let query = '';
  const add = { name: '', value: '' };
  /** @type {Record<string, string>} */ const draft = {};
  /** @type {(() => void) | null} */ let closeBrowser = null;

  const call = (/** @type {string} */ method, /** @type {string} */ path, /** @type {any} */ body) =>
    ctx.client._send(method, `/api/x/paths/${path}`, undefined, body, 'json');
  const say = (/** @type {string} */ message, kind = 'error') => ctx.bus.emit('toast', { kind, message });

  const load = async () => {
    loading = true;
    failed = null;
    try {
      data = await call('GET', 'status', undefined);
      mf = await ctx.client._send('GET', '/api/x/mf_bridge/status', undefined, undefined, 'json').catch(() => null);   // the add-on may be off
    } catch (e) { failed = e; }
    loading = false;
    if (!gone) rerender();
  };
  /** @param {() => Promise<any>} fn @param {() => void} [done] */
  const save = async (fn, done) => {
    try {
      const answer = await fn();
      if (answer && answer.allowed !== undefined) data = answer; else await load();
      if (done) done();
    } catch (e) { say(/** @type {any} */ (e).message); }
    if (!gone) rerender();
  };

  /**
   * One path: label, what it is for, the field with Save / Browse, the check, the suggestion.
   * @param {{key: string, label: string, about: string, row: any, kind: 'dir' | 'python', put: (value: string) => Promise<any>}} o
   */
  const pathRow = (o) => {
    const { key, row } = o;
    const value = draft[key] ?? row.value ?? '';
    const input = /** @type {HTMLInputElement} */ (h('input', { type: 'text', class: 'sx-text sx-path-in', value, spellcheck: 'false', placeholder: 'Not set', 'aria-label': o.label }));
    const commit = (/** @type {string} */ v) => save(() => o.put(v), () => { delete draft[key]; say(`${o.label} saved.`, 'info'); });
    input.addEventListener('input', () => { draft[key] = input.value; });
    input.addEventListener('keydown', (e) => { if (e.key === 'Enter') commit(input.value); });
    const b = checkBadge(row.check, row.value || '');
    const browse = h('button', { type: 'button', class: 'btn btn-sm', onclick: () => {
      closeBrowser = openBrowser({ api: new LauncherApi(ctx.client.base || ''), ctx, param: { name: `PATHS_${key}`, label: o.label, kind: o.kind }, value: input.value, onPick: commit });
    } }, 'Browse…');
    return h('div', { class: 'sx-row sx-path', dataset: { path: key } },
      h('div', null, h('div', { class: 'sx-label' }, o.label, badge(b.label, b.kind)), h('div', { class: 'sx-desc' }, o.about)),
      h('div', { class: 'sx-path-line' }, input, h('button', { type: 'button', class: 'btn btn-sm', onclick: () => commit(input.value) }, 'Save'), browse),
      h('div', { class: 'sx-note' }, row.check.text, row.source ? ` Set by ${row.source}.` : ''),
      row.note ? h('div', { class: 'sx-note warn' }, row.note) : null,
      row.suggested ? h('div', { class: 'sx-suggest' }, h('button', { type: 'button', class: 'btn btn-sm btn-primary', onclick: () => commit(row.suggested) }, 'Use suggested'),
        h('code', null, row.suggested)) : null);
  };

  const mfRow = () => {
    const c = mfCheck(mf), b = checkBadge(c);
    return h('div', { class: 'sx-row sx-path', dataset: { path: 'mf' } },
      h('div', null, h('div', { class: 'sx-label' }, 'Model Forensic', badge(b.label, b.kind)), h('div', { class: 'sx-desc' }, 'Downloads checkpoints of training runs. Its folder and program are set on its own card.')),
      h('div', { class: 'sx-path-line' }, mf.path ? h('code', { class: 'sx-path-in' }, mf.path) : h('span', { class: 'sx-path-in dim' }, 'Not set'),
        h('button', { type: 'button', class: 'btn btn-sm', onclick: () => ctx.navigate('mf_bridge') }, 'Open Model Forensic')),
      h('div', { class: 'sx-note' }, c.text));
  };

  const rows = () => {
    const post = (/** @type {string} */ route) => (/** @type {string} */ path) => call('POST', route, { path });
    const setting = (/** @type {string} */ k) => (/** @type {string} */ v) => settings.put({ [k]: v.trim() });
    return h('div', { class: 'sx-card' },
      data.project ? pathRow({ key: 'project', label: 'Model project', about: 'The folder of the model code; evaluations run its evaluate.py.', row: data.project, kind: 'dir', put: post('project') }) : null,
      pathRow({ key: 'python', label: 'Model Python', about: 'python of the model environment (bin/python of its venv).', row: data.python, kind: 'python', put: post('python') }),
      mf ? mfRow() : null,
      data.dataset && pathRow({ key: 'dataset', label: 'Dataset folder', about: 'The original dataset the Sensor Player reads.', row: data.dataset, kind: 'dir', put: setting(data.dataset.setting) }),
      data.store && pathRow({ key: 'store', label: 'Results store', about: 'The store that the Sensor Player and Weak spots & queries read.', row: data.store, kind: 'dir', put: async (v) => {
        const also = await saveStore(v, { key: data.store.setting, put: (patch) => settings.put(patch), status: () => call('GET', 'status', undefined) });
        if (also) say(also, 'info');
      } }));
  };

  const variables = () => {
    const list = h('div', { class: 'sx-card' });
    const nameIn = /** @type {HTMLInputElement} */ (h('input', { type: 'text', class: 'sx-text mono', placeholder: 'NAME', value: add.name, spellcheck: 'false', 'aria-label': 'Variable name' }));
    const valueIn = /** @type {HTMLInputElement} */ (h('input', { type: 'text', class: 'sx-text sx-path-in', placeholder: 'Value', value: add.value, spellcheck: 'false', 'aria-label': 'Variable value' }));
    nameIn.addEventListener('input', () => { add.name = nameIn.value; });
    valueIn.addEventListener('input', () => { add.value = valueIn.value; });
    const commit = () => save(() => call('POST', 'variable', { name: add.name.trim(), value: add.value }), () => { add.name = ''; add.value = ''; });
    valueIn.addEventListener('keydown', (e) => { if (e.key === 'Enter') commit(); });
    const draw = () => {
      clear(list);
      const hits = filterVariables(data.variables, query);
      if (!hits.length) list.append(h('div', { class: 'sx-row' }, h('span', { class: 'dim' }, `Nothing matches “${query}”.`)));
      for (const r of hits) {
        const edit = () => { add.name = nameIn.value = r.name; add.value = valueIn.value = r.own ? r.value : ''; valueIn.focus(); valueIn.scrollIntoView({ block: 'center' }); };
        list.append(h('div', { class: 'sx-row sx-var', dataset: { var: r.name } },
          h('div', null, h('div', { class: 'sx-label' }, h('code', null, r.name)), h('div', { class: 'sx-desc' }, r.help),
            losingText(r) ? h('div', { class: 'sx-note' }, losingText(r)) : null, r.why ? h('div', { class: 'sx-note' }, `Read-only: ${r.why}`) : null),
          h('div', { class: 'sx-ctl' }, h('code', { class: 'sx-var-val', title: r.value }, r.value || '(not set)'), h('span', { class: 'sx-cap sx-src' }, r.source),
            r.editable ? h('button', { type: 'button', class: 'sx-link sm', onclick: edit }, r.own ? 'Change' : 'Set') : null,
            r.own ? h('button', { type: 'button', class: 'sx-link sm danger', onclick: () => save(() => call('POST', 'variable/remove', { name: r.name })) }, 'Remove') : null)));
      }
    };
    const search = /** @type {HTMLInputElement} */ (h('input', { type: 'search', class: 'sx-search', placeholder: 'Search variables', value: query, 'aria-label': 'Search variables' }));
    search.addEventListener('input', () => { query = search.value; draw(); });
    const toggle = h('button', { type: 'button', class: 'sx-adv', 'aria-expanded': open ? 'true' : 'false', onclick: () => { open = !open; rerender(); } },
      h('span', { class: `sx-chev ${open ? 'open' : ''}` }, '›'), 'All variables', h('span', { class: 'sx-adv-n' }, `${data.variables.length}`));
    if (!open) return [toggle];
    draw();
    return [toggle, h('section', { class: 'sx-card-wrap' }, search,
      h('p', { class: 'sx-note' }, 'Your variables are given to commands started from Run Control. A value typed in a form wins over them. Only this tool’s own variables and proxy, thread and GPU settings can be set. Secrets are not stored.'),
      h('div', { class: 'sx-var-add' }, nameIn, valueIn, h('button', { type: 'button', class: 'btn btn-sm btn-primary', onclick: commit }, 'Save variable')), list)];
  };

  return {
    /** @param {HTMLElement} pane */
    render(pane) {
      pane.append(h('header', { class: 'sx-head' }, h('h2', null, 'Paths & variables'), h('p', null, 'The folders the workbench needs. Each one is checked here.')));
      if (failed) { pane.append(errorBox(failed, load)); return; }
      if (!data) { pane.append(h('p', { class: 'dim' }, 'Checking…')); if (!loading) load(); return; }
      if (!data.allowed) { pane.append(h('div', { class: 'note warn' }, data.reason)); return; }
      pane.append(h('section', { class: 'sx-card-wrap' }, rows()));
      if (developerMode()) pane.append(...variables());
      else pane.append(h('p', { class: 'sx-file' }, 'All variables are listed in developer mode. ',
        h('button', { type: 'button', class: 'sx-link sm', onclick: () => save(() => settings.put({ [DEVELOPER_KEY]: true })) }, 'Turn it on')));
    },
    /** The next visit checks again. */
    forget: () => { data = null; failed = null; },
    unmount: () => { gone = true; if (closeBrowser) closeBrowser(); },
  };
}
