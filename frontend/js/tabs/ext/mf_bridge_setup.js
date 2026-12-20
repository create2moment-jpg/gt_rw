// @ts-check
/**
 * Setup card of the Model Forensic tab (features/mf_bridge.md, "Setup from the tab"): choose the MF folder (typed, detected or browsed), pick the
 * command from the programs the backend detected (never typed), choose the download folder, test, run "mf doctor --live", clear, and read the
 * environment the backend sees. Every write goes to POST /api/x/mf_bridge/setup (validated server-side). DOM nodes only.
 */
import { h, clear } from '../../core/util.js';
import { card, badge } from '../../components/ui.js';
import { commandRows, confirmNeeded, lanView, locationLines, shadowText, testView } from './mf_bridge_logic.js';

/**
 * @param {{api: import('./mf_bridge_api.js').MfBridgeApi, status: any, ts: Record<string, any>, onChanged: () => Promise<void> | void, onDoctor: () => void, prefillCache?: string}} o
 * @returns {{el: HTMLElement, reload: () => Promise<void>}}
 */
export function setupCard(o) {
  const { api, ts } = o;
  /** @type {any} */ let setup = null;
  /** @type {any} */ let detected = null;
  /** @type {any} */ let picker = null;          // {mode: 'folder' | 'cache' | 'venv', data}
  /** @type {any} */ let testOut = null;
  /** @type {string} */ let msg = ts.setupMsg || '';
  /** @type {string} */ let msgKind = ts.setupMsgKind || '';
  let busy = false;
  let folderText = ts.setupFolder ?? '';
  let cacheText = o.prefillCache || ts.setupCache || '';
  let ckptText = ts.setupCkpt || '';
  let venvText = ts.setupVenv ?? '';
  const body = h('div', { class: 'mfb-setup' });
  const wrap = card('Setup', [body], { subtitle: 'choose the Model Forensic folder, its program and download folder: no terminal, no environment variables' });
  wrap.dataset.role = 'setup';

  const lan = () => lanView(o.status);
  /** @param {string} t @param {string} [k] */
  const say = (t, k = '') => { msg = t; msgKind = k; ts.setupMsg = t; ts.setupMsgKind = k; };
  /** @param {unknown} e */
  const errText = (e) => (e instanceof Error ? e.message : String(e));

  /** @param {() => Promise<any>} fn @param {string} ok */
  async function act(fn, ok) {
    if (busy) return;
    busy = true;
    say('Working...');
    draw();
    try {
      const r = await fn();
      if (r && r.local !== undefined) { setup = r; }
      say(ok, 'ok');
      if (r && r.local !== undefined) await o.onChanged();
      return r;
    } catch (e) {
      say(errText(e), 'err');
    } finally {
      busy = false;
      draw();
    }
  }

  async function reload() {
    try { setup = await api.setup(); } catch (e) { say(errText(e), 'err'); }
    draw();
  }

  /** @param {string} path */
  async function browse(path, mode = picker ? picker.mode : 'folder') {
    try { picker = { mode, data: await api.browse(path) }; } catch (e) { say(errText(e), 'err'); }
    draw();
  }

  /** @param {string} label @param {() => void} fn @param {{primary?: boolean, disabled?: boolean, title?: string}} [x] */
  const btn = (label, fn, x = {}) => h('button', { class: `btn btn-sm${x.primary ? ' btn-primary' : ''}`, disabled: busy || !!lan() || !!x.disabled, title: x.title || null, onclick: fn }, label);

  const pickerView = () => {
    if (!picker) return null;
    const d = picker.data;
    const choose = picker.mode === 'venv'
      ? btn('Use as Python environment', () => { venvText = d.path; ts.setupVenv = d.path; save({ venv: d.path }); }, { primary: true, title: 'The folder is checked on the server: it needs pyvenv.cfg and bin/mf' })
      : picker.mode === 'folder'
      ? btn('Use this folder', () => { folderText = d.path; ts.setupFolder = d.path; save({ path: d.path }); }, { primary: true, disabled: !d.is_mf, title: d.is_mf ? '' : 'This is not a Model Forensic folder' })
      : picker.mode === 'ckpt'
      ? btn('Use as checkpoint folder', () => { ckptText = d.path; ts.setupCkpt = d.path; save({ checkpoint_dir: d.path }); }, { primary: true, title: 'The folder is checked on the server: local, existing and writable' })
      : btn('Use as download folder', () => { cacheText = d.path; ts.setupCache = d.path; save({ cache_dir: d.path }); }, { primary: true });
    return h('div', { class: 'mfb-picker' },
      h('div', null, h('b', { class: 'mono' }, d.path), ' ', d.is_mf ? badge('Model Forensic folder', 'tp') : null),
      h('div', { class: 'mfb-actions' }, btn('Up', () => browse(d.parent), { disabled: !d.parent }), ' ', choose, ' ', btn('Close', () => { picker = null; draw(); })),
      h('div', { class: 'mfb-dirs', role: 'listbox', 'aria-label': 'folders' }, ...d.dirs.map((/** @type {any} */ x) =>
        h('div', null, h('button', { class: 'btn btn-ghost btn-sm mono', onclick: () => browse(x.path) }, x.name), x.mf ? [' ', badge('MF', 'tp')] : null))),
      d.dirs.length ? null : h('div', { class: 'hint' }, 'no sub-folders'), d.truncated ? h('div', { class: 'hint' }, 'list truncated: this folder has too many entries or was slow to read; type the path instead') : null);
  };

  /** @param {Record<string, string>} b */
  const save = (b) => act(() => api.save(b), 'Saved. The result below is what the backend uses now.');

  async function runDetect() {
    if (busy) return;
    busy = true; say('Searching (a few seconds at most)...'); draw();
    try {
      detected = await api.detect();
      say(detected.folders.length ? `${detected.folders.length} folder(s) found.` : 'No Model Forensic folder found in the searched places.', detected.folders.length ? 'ok' : '');
    } catch (e) { say(errText(e), 'err'); } finally { busy = false; draw(); }
  }

  /** @param {string} [cid] */
  async function runTest(cid) {
    if (busy) return;
    busy = true; testOut = null; say('Starting the program (up to 30 s)...'); draw();
    try { testOut = await api.test(cid); say(''); } catch (e) { say(errText(e), 'err'); } finally { busy = false; draw(); }
  }

  /** Append, leaving out empty slots (a null would show as the text "null"). @param {...any} xs */
  const add = (...xs) => body.append(...xs.filter((x) => x !== null && x !== undefined && x !== false));

  /** @param {string} cid */
  async function confirmAndTest(cid) {
    if (busy) return;
    try { await api.confirm(cid); await o.onChanged(); } catch (e) { say(errText(e), 'err'); draw(); return; }
    await runTest(cid);
  }

  function draw() {
    clear(body);
    const st = o.status || {};
    const l = lan();
    if (l) add(h('div', { class: 'mfb-error', role: 'alert' }, l));
    if (msg) add(h('div', { class: `mfb-msg mfb-msg-${msgKind}`, role: msgKind === 'err' ? 'alert' : 'status' }, msg));
    if (!setup) { add(h('div', { class: 'hint' }, 'Loading...')); return; }

    // 1. where it looked
    const lines = locationLines(setup);
    add(h('h4', null, '1. Model Forensic folder'),
      st.found ? h('div', null, badge('in use', 'tp'), ' ', h('span', { class: 'mono' }, st.path), h('span', { class: 'hint' }, ` (${st.source})`)) : h('div', null, badge('not found', 'warn'), ' ', st.reason || ''),
      h('div', { class: 'hint' }, 'Where the backend looked, highest first (the first one with a value decides):'),
      h('ul', { class: 'mfb-loc' }, ...lines.map((x) => h('li', null, badge(x.state, x.kind), ' ', h('span', { class: 'mono' }, x.text)))),
      h('div', { class: 'hint' }, `Workspace: ${setup.workspace}. Model Forensic is expected next to it: ${setup.sibling}`),
      ...shadowText(setup).map((t) => h('div', { class: 'mfb-error', role: 'alert' }, t)));
    const input = /** @type {HTMLInputElement} */ (h('input', { class: 'input mfb-pathin', value: folderText || setup.local.path || '', placeholder: 'folder of Model Forensic (contains backend/pyproject.toml)', 'aria-label': 'Model Forensic folder', spellcheck: 'false' }));
    input.addEventListener('input', () => { folderText = input.value; ts.setupFolder = input.value; });
    input.addEventListener('keydown', (e) => { if (e.key === 'Enter') save({ path: input.value.trim() }); });
    add(h('div', { class: 'mfb-form' }, input,
      btn('Use this folder', () => save({ path: input.value.trim() }), { primary: true }),
      btn('Browse...', () => browse(input.value.trim() ? input.value.trim() : '', 'folder')),
      btn('Detect folders', runDetect, { title: 'Looks for model_forensic* folders next to the workspace, in your home folder and in the checkpoint folders' })));
    if (picker && picker.mode === 'folder') add(pickerView());
    if (detected) {
      add(h('div', { class: 'mfb-detected' },
        ...detected.folders.map((/** @type {any} */ f) => h('div', null, h('span', { class: 'mono' }, f.path), f.version ? h('span', { class: 'hint' }, ` v${f.version}`) : null, ' ',
          f.current ? badge('in use', 'tp') : btn('Use', () => { folderText = f.path; ts.setupFolder = f.path; save({ path: f.path }); }))),
        detected.folders.length ? null : h('div', { class: 'hint' }, `Searched ${detected.searched.length} folder(s)${detected.timed_out ? ' (time budget reached)' : ''}: none holds a Model Forensic checkout. Use Browse or type the path.`)));
    }

    // 2. command
    const rows = commandRows(setup);
    add(h('h4', null, '2. Program (mf)'));
    if (!st.found) add(h('div', { class: 'hint' }, 'Choose the folder first.'));
    else {
      if (confirmNeeded(st)) add(h('div', { class: 'mfb-error', role: 'alert' }, 'Not confirmed yet. This program would run as you, from this full path: ', h('b', { class: 'mono' }, confirmNeeded(st)), ' ',
        btn('Confirm and allow', () => act(() => api.confirm(), 'Confirmed.'), { primary: true })));
      add(st.runnable ? h('div', null, badge('in use', 'tp'), ' ', h('span', { class: 'mono' }, (st.command || []).join(' ')), h('span', { class: 'hint' }, ` (${st.command_source})`))
        : h('div', { class: 'mfb-error', role: 'alert' }, `Cannot be started: ${st.reason}`));
      if (st.reason && st.runnable) add(h('div', { class: 'mfb-error', role: 'alert' }, st.reason));
      add(h('div', { class: 'mfb-cands' }, ...rows.map((r) => h('div', { class: 'mfb-cand' },
        h('span', null, r.label, ' ', r.exists ? badge('found', 'tp') : badge('not found', 'neutral'), r.broken ? [' ', badge(`broken (${r.broken})`, 'fp')] : null, r.selected ? [' ', badge('in use', 'tp')] : null),
        h('div', { class: 'mono hint' }, r.program),
        h('div', { class: 'mfb-actions' }, btn('Use', () => save({ command_id: r.id }), { disabled: !r.exists || !!r.broken || r.selected, primary: r.exists && !r.broken && !r.selected, title: r.broken ? `Cannot start: ${r.broken}` : '' }), ' ',
          st.needs_confirm ? btn('Confirm and test', () => confirmAndTest(r.id), { disabled: !r.exists || !!r.broken, title: `Allows ${r.program} to be run, then starts it with --help` })
            : btn('Test', () => runTest(r.id), { disabled: !r.exists || !!r.broken }))))));
      const vin = /** @type {HTMLInputElement} */ (h('input', { class: 'input mfb-pathin', value: venvText || setup.local.venv || '', placeholder: 'Python environment folder (uv / venv): the folder with pyvenv.cfg, e.g. <repo>/.venv', 'aria-label': 'Python environment folder', spellcheck: 'false' }));
      vin.addEventListener('input', () => { venvText = vin.value; ts.setupVenv = vin.value; });
      vin.addEventListener('keydown', (e) => { if (e.key === 'Enter') save({ venv: vin.value.trim() }); });
      add(h('h5', null, 'Python environment folder (uv / venv)'),
        h('div', { class: 'hint' }, 'Where Model Forensic is installed, when it is not the .venv of its own folder (for example the .venv at the root of a monorepo). The program used is that folder\'s own mf; it is checked on the server and confirmed once.'),
        setup.local.venv ? h('div', null, badge('chosen here', 'tp'), ' ', h('span', { class: 'mono' }, setup.local.venv), setup.venv_problem ? [' ', badge(setup.venv_problem, 'fp')] : null) : null,
        h('div', { class: 'mfb-form' }, vin,
          btn('Use this environment', () => save({ venv: vin.value.trim() }), { primary: true }),
          btn('Browse...', () => browse(vin.value.trim() || st.path || '', 'venv')),
          btn('Forget it', () => save({ venv: '' }), { disabled: !setup.local.venv })));
      if (picker && picker.mode === 'venv') add(pickerView());
      const none = rows.every((r) => !r.exists);
      if (none) add(h('div', { class: 'hint' }, 'No mf program found. This needs the shell once: create the Model Forensic environment in its folder (see its README: "uv venv" and "uv pip install -e backend[dev]"), then press "Check again" above.'));
      add(h('div', { class: 'mfb-actions' }, btn('Use automatic choice', () => save({ command_id: 'auto' }), { disabled: !setup.local.command }), ' ', btn('Test current program', () => runTest(), { disabled: !st.runnable })));
      if (testOut) {
        const tv = testView(testOut);
        add(h('div', { class: `mfb-test mfb-job-${tv.kind}`, role: 'status' }, badge(testOut.ok ? 'ok' : 'failed', tv.kind), ' ', tv.text, ' ', h('span', { class: 'hint mono' }, (testOut.command || []).join(' '))),
          h('pre', { class: 'mfb-log mono', tabindex: '0', 'aria-label': 'program output' }, testOut.output || '(no output)'));
      }
    }

    // 3. download folder
    const cin = /** @type {HTMLInputElement} */ (h('input', { class: 'input mfb-pathin', value: cacheText || setup.local.cache_dir || '', placeholder: 'existing folder where Model Forensic keeps downloads (its artifacts folder)', 'aria-label': 'download folder', spellcheck: 'false' }));
    cin.addEventListener('input', () => { cacheText = cin.value; ts.setupCache = cin.value; });
    add(h('h4', null, '3. Where this tab looks for downloads (advanced)'),
      st.found ? h('div', null, h('span', { class: 'fb-label' }, 'the bridge reads '), h('span', { class: 'mono' }, st.cache_dir), h('span', { class: 'hint' }, ` (${st.cache_source})`), ' ', setup.cache_dir_exists ? badge('exists', 'tp') : badge('does not exist yet', 'warn')) : null,
      setup.cache_auto && setup.cache_auto.path ? h('div', { class: 'hint' }, `What Model Forensic itself would use: ${setup.cache_auto.path} (${setup.cache_auto.source})${setup.cache_auto.exists ? '' : ', not created yet'}`) : null,
      h('div', { class: 'mfb-form' }, cin,
        btn('Use this folder', () => save({ cache_dir: cin.value.trim() }), { primary: true }),
        btn('Browse...', () => browse(cin.value.trim(), 'cache')),
        btn('Use what MF uses', () => save({ cache_dir: '' }), { disabled: !setup.local.cache_dir })));
    if (picker && picker.mode === 'cache') add(pickerView());

    // 3b. checkpoint folder (where "Export to checkpoint folder" puts <run name>_last.ckpt)
    const kin = /** @type {HTMLInputElement} */ (h('input', { class: 'input mfb-pathin', value: ckptText || setup.local.checkpoint_dir || '', placeholder: 'existing, writable folder for recompute checkpoints (e.g. .../checkpoints/dev/...)', 'aria-label': 'checkpoint folder', spellcheck: 'false' }));
    kin.addEventListener('input', () => { ckptText = kin.value; ts.setupCkpt = kin.value; });
    add(h('h4', null, '3b. Checkpoint folder (optional)'),
      h('div', { class: 'hint' }, 'A downloaded checkpoint can be placed here as <run name>_last.ckpt (a symbolic link to Model Forensic\'s downloaded file, so no extra disk space; a copy where links are not allowed). Clearing Model Forensic\'s cache breaks the link. Model Forensic\'s own download folder above is not changed by it: evaluations, logs and configs stay there.'),
      st.checkpoint_dir ? h('div', null, h('span', { class: 'fb-label' }, 'exports go to '), h('span', { class: 'mono' }, st.checkpoint_dir)) : null,
      h('div', { class: 'mfb-form' }, kin,
        btn('Use this folder', () => save({ checkpoint_dir: kin.value.trim() }), { primary: true }),
        btn('Browse...', () => browse(kin.value.trim(), 'ckpt')),
        btn('Forget it', () => save({ checkpoint_dir: '' }), { disabled: !setup.local.checkpoint_dir })));
    if (picker && picker.mode === 'ckpt') add(pickerView());

    // 4. checks, reset, environment
    add(h('h4', null, '4. Check and reset'),
      h('div', { class: 'mfb-actions' },
        btn('Check Azure sign-in (mf doctor --live)', () => o.onDoctor(), { disabled: !st.runnable, title: 'Runs "mf doctor --live": calls Azure with the login Model Forensic uses. The output appears in the log of the download card.' }), ' ',
        btn('Clear values written here', () => act(() => api.clear(), 'Cleared: back to automatic detection.'), { disabled: !Object.values(setup.local).some(Boolean), title: `Removes path, command, Python environment and download folder from ${setup.local_file}` })),
      h('div', { class: 'hint' }, 'Azure sign-in itself needs a shell: "az login" in the environment of Model Forensic. The doctor button only checks it.'),
      setup.local_error ? h('div', { class: 'mfb-error', role: 'alert' }, `${setup.local_error} (saving is refused while it cannot be read)`, ' ',
        btn('Move the unreadable file aside', () => act(() => api.repair(), 'The unreadable file was renamed to mf.local.toml.broken-<time>; nothing was deleted.'))) : null,
      h('div', { class: 'hint' }, `Saved to ${setup.local_file} (git-ignored). Environment variables GTWB_MF_* still win over it.`));
    add(h('details', { class: 'mfb-env' },
      h('summary', null, 'Environment (read-only: what the backend sees)'),
      h('div', { class: 'hint' }, 'Environment variables are not editable from the GUI, on purpose: a writable environment would let any page of the workbench change which programs the backend starts. The GUI writes the specific, validated settings above instead.'),
      h('table', { class: 'mfb-envtab' }, ...(setup.env || []).map((/** @type {any} */ e) => h('tr', null,
        h('td', { class: 'mono' }, e.name), h('td', null, e.set ? h('span', { class: 'mono' }, e.value) : h('span', { class: 'hint' }, '(not set)')), h('td', { class: 'hint' }, e.note))))));
  }

  draw();
  reload();
  return { el: wrap, reload };
}
