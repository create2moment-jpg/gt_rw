// @ts-check
/**
 * Solution page (backend ext/solution.py, features/solutions.md): which solution is active, the plugins and their switches, the
 * settings in effect with the layer each comes from, and every problem with a button that fixes it. The backend does the
 * work and answers each action with the whole document; this file only draws it. Pure logic: solution_logic.js.
 */
import { h, clear, debounce, isAbortError } from '../../core/util.js';
import { settings } from '../../core/settings.js';
import { badge, card, empty, errorBox, loading, simpleTable, toast } from '../../components/ui.js';
import { configGroups, idFromTitle, pluginState, sortPlugins, sourceLabel, valueText } from './solution_logic.js';

const PATH = '/api/x/solution';

/** @param {HTMLElement} root @param {import('../registry.js').AppContext} ctx */
export function mount(root, ctx) {
  const ts = ctx.tabState('solution');
  ts.changed = ts.changed ?? true;
  ts.q = ts.q ?? '';
  /** @type {any} */ let doc = null;
  let busy = false;
  let disposed = false;
  const ctl = new AbortController();
  const body = h('div', { class: 'sol-main' });
  root.append(h('div', { class: 'tab' }, h('div', { class: 'tab-body tab-scroll' }, body)));

  /** @param {any} e */
  const msg = (e) => (e instanceof Error ? e.message : String(e));

  async function load() {
    try {
      doc = await ctx.client._send('GET', PATH, undefined, undefined, 'json', ctl.signal);
      if (!disposed) draw();
    } catch (e) {
      if (!disposed && !isAbortError(e)) clear(body).append(errorBox(e, load));
    }
  }

  const usable = () => doc.plugins.filter((/** @type {any} */ p) => p.usable).map((/** @type {any} */ p) => p.id).join();

  /** Send one action, show the new state. @param {string} action @param {any} payload @param {string} done */
  async function act(action, payload, done) {
    if (busy) return;
    busy = true;
    const before = usable();
    try {
      if (action === 'save') await settings.registerSchema();       // a restarted backend no longer knows the browser's settings
      doc = await ctx.client._send('POST', `${PATH}/${action}`, undefined, payload, 'json');
      if (usable() !== before) ts.reload = true;      // tabs come and go only with a new page
      toast(done);
      await settings.refresh();
    } catch (e) {
      toast(msg(e), 'error');
    } finally {
      busy = false;
    }
    if (!disposed) await load();
  }

  async function dropOverrides() {
    try {
      await settings.reset({ keys: doc.overridden });
      toast('The values of the solution are used');
    } catch (e) { toast(msg(e), 'error'); }
    if (!disposed) await load();
  }

  /** @param {string} label @param {() => void} fn @param {Record<string, any>} [attrs] */
  const button = (label, fn, attrs = {}) => h('button', { type: 'button', class: 'btn btn-sm', onclick: fn, ...attrs }, label);

  const problemsCard = () => card('Problems', doc.problems.length
    ? h('ul', { class: 'sol-problems' }, doc.problems.map((/** @type {any} */ p) => h('li', { 'data-problem': p.id },
      badge(p.severity, p.severity === 'error' ? 'fp' : 'warn'), h('span', { class: 'sol-grow' }, p.message),
      button(p.fix.label, () => { if (p.fix.tab) ctx.navigate(p.fix.tab); else act('fix', { problem: p.id }, 'Fixed'); }))))
    : h('div', { class: 'hint' }, 'None.'));

  const solutionsCard = () => {
    const rows = [{ id: '', title: 'No solution', description: 'Built-in defaults and your own settings only.', origin: '', keys: 0, plugins: [] }, ...doc.solutions.filter((/** @type {any} */ s) => !s.error)];
    const from = (/** @type {any} */ s) => ({ shipped: 'comes with the workbench', plugin: `from ${s.plugin}`, user: 'yours' })[/** @type {'user'} */ (s.origin)] || '';
    return card('Solution', [
      doc.active_env ? h('div', { class: 'hint' }, `Chosen by the environment variable ${doc.active_env} where the backend runs; it cannot be changed here.`) : null,
      h('div', { class: 'sol-list', role: 'radiogroup', 'aria-label': 'Active solution' }, rows.map((s) => h('div', { class: 'sol-item', 'data-solution': s.id },
        h('label', null,
          h('input', { type: 'radio', name: 'sol-active', checked: s.id === doc.active, disabled: !!doc.active_env, onchange: () => act('activate', { id: s.id }, s.id ? `${s.title} is active` : 'No solution is active') }),
          h('span', { class: 'sol-grow' }, h('b', null, s.title), s.origin ? h('span', { class: 'hint' }, ` ${from(s)}, ${s.keys} settings`) : null,
            s.description ? h('div', { class: 'hint' }, s.description) : null)),
        s.origin === 'user' ? button('Remove…', () => { if (window.confirm(`Remove "${s.title}" from the list? The file stays in ${doc.user_dir} as ${s.id}.toml.removed.`)) act('remove', { id: s.id }, `${s.title} removed`); }) : null))),
      doc.overridden.length ? h('div', { class: 'sol-note' }, h('span', { class: 'sol-grow' }, `Your own settings hide ${doc.overridden.length} value(s) of this solution: ${doc.overridden.join(', ')}.`),
        button("Use the solution's values", dropOverrides, { title: 'Resets these keys of your own settings' })) : null,
    ]);
  };

  const saveCard = () => {
    const title = /** @type {HTMLInputElement} */ (h('input', { class: 'input', type: 'text', maxlength: 100, placeholder: 'Title', 'aria-label': 'Title of the solution' }));
    const id = h('span', { class: 'hint mono' });
    const save = /** @type {HTMLButtonElement} */ (button('Save', () => act('save', { id: idFromTitle(title.value), title: title.value.trim(), activate: !doc.active_env }, 'Saved'), { disabled: true }));
    title.oninput = () => { const s = idFromTitle(title.value); id.textContent = s ? `${s}.toml` : ''; save.disabled = !s; };
    return card('Save as my solution', [h('div', { class: 'sol-row' }, title, save, id),
      h('div', { class: 'hint' }, `Writes every changed setting that is not tied to this machine to a file in ${doc.user_dir}. Shipped solutions are never changed.`)]);
  };

  const pluginsCard = () => card('Plugins', simpleTable(['On', 'Plugin', 'Version', 'State', 'What it does'], sortPlugins(doc.plugins).map((p) => {
    const st = pluginState(p);
    return [
      h('input', { type: 'checkbox', class: 'sx-switch', checked: p.state !== 'disabled', disabled: !!p.required, 'aria-label': `Plugin ${p.id}`, title: p.required ? 'The workbench cannot run without it' : 'Switch on or off',
        onchange: (/** @type {any} */ e) => act('plugin', { id: p.id, on: e.target.checked }, `${p.id} switched ${e.target.checked ? 'on' : 'off'}`) }),
      h('span', { class: 'mono' }, p.id), p.version || '', badge(st.text, st.kind, p.reason || undefined),
      h('span', null, p.description || '', p.origin !== 'builtin' ? h('span', { class: 'hint' }, ` (${p.origin})`) : null, p.reason ? h('div', { class: 'hint' }, p.reason) : null)];
  }), { cls: 'sol-plugins' }));

  const configCard = () => {
    const list = h('div');
    const fill = () => {
      const groups = configGroups(doc.config, ts);
      clear(list).append(...(groups.length ? groups.map((g) => h('div', { class: 'sol-group' }, h('h4', { class: 'mono' }, g.plugin),
        simpleTable(['Setting', 'Value', 'From'], g.rows.map((r) => [h('button', { type: 'button', class: 'sx-link', title: 'Open in Settings', onclick: () => { ctx.tabState('settings').q = r.key; ctx.navigate('settings'); } }, r.key),
          valueText(r.value), badge(sourceLabel(r.source), r.source === 'solution' ? 'info' : 'neutral')]))))
        : [empty(ts.changed ? 'Every value is a default.' : 'No setting matches.')]));
    };
    fill();
    const q = /** @type {HTMLInputElement} */ (h('input', { class: 'input', type: 'search', placeholder: 'Search', value: ts.q, 'aria-label': 'Search the configuration', oninput: debounce(() => { ts.q = q.value; fill(); }, 120) }));
    const only = h('label', { class: 'hint' }, h('input', { type: 'checkbox', checked: ts.changed, onchange: (/** @type {any} */ e) => { ts.changed = e.target.checked; fill(); } }), ' only changed');
    return card('Configuration in effect', list, { actions: [q, only], subtitle: `recorded with every run started here, id ${String(doc.hash).slice(0, 8)}` });
  };

  function draw() {
    clear(body).append(
      ts.reload ? h('div', { class: 'sol-note', role: 'status' }, h('span', { class: 'sol-grow' }, 'Reload the page to show or hide the tabs of changed plugins.'), button('Reload page', () => { ts.reload = false; location.reload(); })) : '',
      problemsCard(), solutionsCard(), saveCard(), pluginsCard(), configCard());
  }

  body.append(loading());
  settings.registerSchema().catch(() => {}).then(load);
  return { unmount() { disposed = true; ctl.abort(); } };
}
