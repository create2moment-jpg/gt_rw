// @ts-check
/**
 * Setup view of the Model Forensic tab (features/mf_bridge.md, "Setup from the tab"; layout: worklog/mf_page_design.md). Three cards: the Model
 * Forensic folder (typed, detected or browsed), the Python environment (its own folder, the project root or another .venv: chosen, never typed as a
 * command) and the folders for downloads and checkpoints. Rarely needed things are under "Advanced": where the backend looked, other programs, clear,
 * the environment the backend sees. Every write goes to POST /api/x/mf_bridge/setup (validated server-side). DOM nodes only.
 */
import { h, clear } from '../../core/util.js';
import { badge } from '../../components/ui.js';
import { confirmNeeded, envChoice, envStateView, environmentRows, lanView, locationLines, otherPrograms, pathRoots, shadowText, stateView, testView } from './mf_bridge_logic.js';
import { copyPath, fold, notice, panel, pathEl, row } from './mf_bridge_parts.js';

/** @typedef {import('./mf_bridge_logic.js').EnvRow} EnvRow */

/**
 * @param {{api: import('./mf_bridge_api.js').MfBridgeApi, status: any, ts: Record<string, any>, onChanged: () => Promise<void> | void}} o
 * @returns {{el: HTMLElement, reload: () => Promise<void>}}
 */
export function setupView(o) {
  const { api, ts } = o;
  /** @type {any} */ let setup = null;
  /** @type {any} */ let detected = null;
  /** @type {any} */ let picker = null;          // {mode: 'folder' | 'cache' | 'ckpt' | 'venv', data}
  /** The answer of the last Test and what was tested ('' = the program in use). @type {{id: string, out: any} | null} */
  let tested = null;
  /** A program that must be allowed before it can be tested: shown with its full path. @type {{id: string, cid: string, program: string} | null} */
  let toConfirm = null;
  /** @type {string} */ let msg = ts.setupMsg || '';
  /** @type {string} */ let msgKind = ts.setupMsgKind || '';
  let busy = false;
  let loadFailed = false;
  let folderText = ts.setupFolder ?? '';
  let cacheText = ts.setupCache || '';
  let ckptText = ts.setupCkpt || '';
  let venvText = ts.setupVenv ?? '';
  /** Which editors are open: folder, venv, cache, ckpt. @type {Record<string, boolean>} */
  const edit = ts.setupEdit || (ts.setupEdit = {});
  const body = h('div', { class: 'mfb-setup', 'data-role': 'setup' });

  const lan = () => lanView(o.status);
  /** @param {string} t @param {string} [k] */
  const say = (t, k = '') => { msg = t; msgKind = k; ts.setupMsg = t; ts.setupMsgKind = k; };
  /** @param {unknown} e */
  const errText = (e) => (e instanceof Error ? e.message : String(e));
  const mfRoot = () => pathRoots(o.status).filter((x) => x.name === 'Model Forensic');

  /** @param {() => Promise<any>} fn @param {string} ok */
  async function act(fn, ok) {
    if (busy) return;
    busy = true;
    say('Working…');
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
    loadFailed = false;
    try { setup = await api.setup(); } catch (e) { loadFailed = true; say(errText(e), 'err'); }
    draw();
  }

  /** @param {string} path */
  async function browse(path, mode = picker ? picker.mode : 'folder') {
    try { picker = { mode, data: await api.browse(path) }; } catch (e) { say(errText(e), 'err'); }
    draw();
  }

  /** @param {string} label @param {() => void} fn @param {{primary?: boolean, ghost?: boolean, disabled?: boolean, title?: string, role?: string}} [x] */
  const btn = (label, fn, x = {}) => h('button', { class: `btn btn-sm${x.primary ? ' btn-primary' : ''}${x.ghost ? ' btn-ghost' : ''}`, type: 'button', disabled: busy || !!lan() || !!x.disabled, title: x.title || null, 'data-role': x.role || null, onclick: fn }, label);

  /** @param {Record<string, string>} b @param {string} [key] the editor to close after it */
  const save = (b, key) => act(async () => { const r = await api.save(b); if (key) edit[key] = false; picker = null; return r; }, 'Saved.');

  /** @param {string} key @param {string} [label] */
  const changeBtn = (key, label = 'Change') => h('button', { class: 'btn btn-ghost btn-sm', type: 'button', 'aria-expanded': String(!!edit[key]), 'data-role': `edit-${key}`, onclick: () => { edit[key] = !edit[key]; if (!edit[key] && picker) picker = null; draw(); } }, edit[key] ? 'Close' : label);

  /** A text field for a folder path. @param {string} value @param {string} label @param {string} placeholder @param {(v: string) => void} onText @param {(v: string) => void} onEnter */
  const pathInput = (value, label, placeholder, onText, onEnter) => {
    const el = /** @type {HTMLInputElement} */ (h('input', { class: 'input mfb-pathin', value, placeholder, 'aria-label': label, spellcheck: 'false', autocomplete: 'off' }));
    el.addEventListener('input', () => onText(el.value));
    el.addEventListener('keydown', (e) => { if (e.key === 'Enter') onEnter(el.value.trim()); });
    return el;
  };

  /** @param {string} mode */
  const pickerView = (mode) => {
    if (!picker || picker.mode !== mode) return null;
    const d = picker.data;
    const choose = mode === 'venv'
      ? btn('Use as Python environment', () => { venvText = d.path; ts.setupVenv = d.path; save({ venv: d.path }, 'venv'); }, { primary: true, title: 'The folder is checked on the server: it needs pyvenv.cfg and Model Forensic' })
      : mode === 'folder'
        ? btn('Use this folder', () => { folderText = d.path; ts.setupFolder = d.path; save({ path: d.path }, 'folder'); }, { primary: true, disabled: !d.is_mf, title: d.is_mf ? '' : 'This is not a Model Forensic folder' })
        : mode === 'ckpt'
          ? btn('Use as checkpoint folder', () => { ckptText = d.path; ts.setupCkpt = d.path; save({ checkpoint_dir: d.path }, 'ckpt'); }, { primary: true, title: 'The folder is checked on the server: local, existing and writable' })
          : btn('Use as download folder', () => { cacheText = d.path; ts.setupCache = d.path; save({ cache_dir: d.path }, 'cache'); }, { primary: true });
    return h('div', { class: 'mfb-browse', 'data-role': 'browse' },
      h('div', { class: 'mfb-line' }, pathEl(d.path, { copy: false, max: 64 }), d.is_mf ? badge('Model Forensic folder', 'tp') : null, h('span', { class: 'mfb-grow' }),
        btn('Up', () => browse(d.parent), { disabled: !d.parent }), choose, btn('Close', () => { picker = null; draw(); }, { ghost: true })),
      h('div', { class: 'mfb-dirs', role: 'list', 'aria-label': 'folders' }, ...d.dirs.map((/** @type {any} */ x) =>
        h('button', { class: 'mfb-dir mono', type: 'button', role: 'listitem', onclick: () => browse(x.path) }, x.name, x.mf ? badge('MF', 'tp') : null))),
      d.dirs.length ? null : h('div', { class: 'mfb-quiet' }, 'No sub-folders.'), d.truncated ? h('div', { class: 'mfb-quiet' }, 'The list is cut: this folder has too many entries or was slow to read. Type the path instead.') : null);
  };

  async function runDetect() {
    if (busy) return;
    busy = true; say('Searching (a few seconds at most)…'); draw();
    try {
      detected = await api.detect();
      say(detected.folders.length ? `${detected.folders.length} folder(s) found.` : 'No Model Forensic folder found in the searched places.', detected.folders.length ? 'ok' : '');
    } catch (e) { say(errText(e), 'err'); } finally { busy = false; draw(); }
  }

  /**
   * Start a program with --help. A program that is not allowed yet is not started: its full path is shown first (toConfirm).
   * @param {string} id what the result belongs to: an environment id, "other:<candidate id>", '' = the program in use
   * @param {string} [cid] the candidate to start; none = the program in use @param {string} [program] its full path, for the confirmation
   */
  async function runTest(id, cid, program) {
    if (busy) return;
    busy = true; tested = null; toConfirm = null; say('Starting the program (up to 30 s)…'); draw();
    try { tested = { id, out: await api.test(cid) }; say(''); } catch (e) {
      if (cid && /** @type {any} */ (e).status === 409 && program) { toConfirm = { id, cid, program }; say(''); } else say(errText(e), 'err');
    } finally { busy = false; draw(); }
  }

  async function confirmAndTest() {
    if (busy || !toConfirm) return;
    const { id, cid, program } = toConfirm;
    try { await api.confirm(cid); toConfirm = null; await o.onChanged(); } catch (e) { say(errText(e), 'err'); draw(); return; }
    await runTest(id, cid, program);
  }

  /** The answer of a Test, or the question before it. @param {string} id */
  const testResult = (id) => {
    if (toConfirm && toConfirm.id === id) {
      return h('div', { class: 'mfb-inline-confirm', role: 'alert', 'data-role': 'confirm-test' }, 'It has to be allowed before it is tested. It would run as you, from this full path:',
        h('div', { class: 'mono mfb-fullpath' }, toConfirm.program),
        h('div', { class: 'mfb-actions' }, btn('Confirm and test', () => { confirmAndTest(); }, { primary: true }), btn('Cancel', () => { toConfirm = null; draw(); }, { ghost: true }),
          h('span', { class: 'mfb-quiet' }, 'This replaces the program confirmed before.')));
    }
    if (!tested || tested.id !== id) return null;
    const tv = testView(tested.out);
    return h('div', { class: 'mfb-test', 'data-role': 'test-result' },
      h('div', { class: 'mfb-line', role: 'status' }, badge(tested.out.ok ? 'works' : 'failed', tv.kind), h('span', null, tv.text)),
      fold('Output', { open: !tested.out.ok }, h('pre', { class: 'mfb-log mono', tabindex: '0', 'aria-label': 'program output' }, tested.out.output || '(no output)')));
  };

  // ------------------------------------------------------------------ cards
  function folderCard() {
    const st = o.status || {};
    const open = !st.found || !!edit.folder;
    /** @type {(Node | null)[]} */
    const lines = st.found
      ? [h('div', { class: 'mfb-line mfb-line-one' }, pathEl(st.path, { max: 60 }), h('span', { class: 'mfb-grow' }), changeBtn('folder'))]
      : [h('div', { class: 'mfb-line', 'data-role': 'no-folder' }, stateView(st).text)];
    if (open) {
      const input = pathInput(folderText || setup.local.path || '', 'Model Forensic folder', 'folder of Model Forensic (contains backend/pyproject.toml)', (v) => { folderText = v; ts.setupFolder = v; }, (v) => save({ path: v }, 'folder'));
      lines.push(h('div', { class: 'mfb-form' }, input,
        btn('Use this folder', () => save({ path: input.value.trim() }, 'folder'), { primary: true }),
        btn('Browse…', () => browse(input.value.trim() ? input.value.trim() : '', 'folder')),
        btn('Detect folders', runDetect, { title: 'Looks for model_forensic* folders next to the workspace, in your home folder and in the checkpoint folders' })),
      pickerView('folder'));
      if (detected) {
        lines.push(h('div', { class: 'mfb-detected', 'data-role': 'detected' },
          ...detected.folders.map((/** @type {any} */ f) => h('div', { class: 'mfb-line' }, pathEl(f.path, { copy: false, max: 60 }), f.version ? h('span', { class: 'mfb-quiet' }, `version ${f.version}`) : null, h('span', { class: 'mfb-grow' }),
            f.current ? badge('in use', 'info') : btn('Use', () => { folderText = f.path; ts.setupFolder = f.path; save({ path: f.path }, 'folder'); }))),
          detected.folders.length ? null : h('div', { class: 'mfb-quiet' }, `Searched ${detected.searched.length} folder(s)${detected.timed_out ? ' (time limit reached)' : ''}: none holds Model Forensic. Browse or type the path.`)));
      }
    }
    return panel('Model Forensic folder', { role: 'setup-folder', sub: st.found && st.source ? String(st.source) : '' }, ...lines);
  }

  /** One of the three environments: the row is the choice (a radio), its state is one word, the reason one sentence. @param {EnvRow} r */
  function envRow(r) {
    const st = o.status || {};
    const choice = envChoice(r);
    const sv = envStateView(r);
    const pending = r.selected && !!confirmNeeded(st);
    const radio = h('input', { type: 'radio', name: 'mfb-env', checked: r.selected, disabled: busy || !!lan() || (!choice && !r.selected), 'aria-label': r.title,
      onchange: () => { if (choice && !r.selected) save(choice); } });
    const main = h('div', { class: 'mfb-env-main' },
      h('div', { class: 'mfb-env-title' }, r.title, r.selected ? badge(r.automatic ? 'in use · automatic' : 'in use', 'info') : null),
      r.path ? pathEl(r.path, { max: 60, roots: mfRoot() }) : r.id === 'custom' ? h('div', { class: 'mfb-quiet' }, 'A .venv folder of your choice.') : null,
      r.detail ? h('div', { class: 'mfb-env-why', 'data-full': r.detail, tabindex: '0' }, r.detail) : null);
    const acts = h('div', { class: 'mfb-env-acts' },
      r.path || r.id !== 'custom' ? badge(sv.word, sv.kind, r.missing.length ? `Not installed there: ${r.missing.join(', ')}` : undefined) : null,
      r.fix ? h('button', { class: 'btn btn-ghost btn-sm', type: 'button', 'data-role': 'copy-fix', title: `Copies a command for a terminal:\n${r.fix}`, onclick: () => { copyPath(r.fix, 'Command'); } }, 'Copy fix command') : null,
      r.selected || choice ? btn('Test', () => { if (r.selected) runTest(r.id); else runTest(r.id, r.commandId, r.program || r.path); }, { ghost: true, role: 'test', disabled: pending || (!r.selected && !r.commandId),
        title: pending ? 'Confirm the program first (the notice above)' : !r.selected && !r.commandId ? 'Choose it first, then test' : 'Starts the program with --help: nothing is downloaded' }) : null,
      r.id === 'custom' ? changeBtn('venv', r.path ? 'Change' : 'Choose folder…') : null);
    /** @type {(Node | null)[]} */ const more = [];
    if (r.id === 'custom' && edit.venv) {
      const vin = pathInput(venvText || setup.local.venv || '', 'Python environment folder', 'folder with pyvenv.cfg, for example /home/user/dev/project/.venv', (v) => { venvText = v; ts.setupVenv = v; }, (v) => save({ venv: v }, 'venv'));
      more.push(h('div', { class: 'mfb-form' }, vin,
        btn('Use this environment', () => save({ venv: vin.value.trim() }, 'venv'), { primary: true }),
        btn('Browse…', () => browse(vin.value.trim() || st.path || '', 'venv')),
        btn('Forget it', () => save({ venv: '' }, 'venv'), { disabled: !setup.local.venv })), pickerView('venv'));
    }
    more.push(testResult(r.id));
    return h('div', { class: `mfb-env${r.selected ? ' on' : ''}`, 'data-env': r.id, 'data-state': r.state },
      h('label', { class: 'mfb-env-pick' }, radio, main), acts, more.some(Boolean) ? h('div', { class: 'mfb-env-more' }, ...more) : null);
  }

  function envCard() {
    const st = o.status || {};
    if (!st.found) return panel('Python environment', { role: 'setup-env' }, h('div', { class: 'mfb-quiet' }, 'Choose the Model Forensic folder first.'));
    const rows = environmentRows(setup);
    const sel = rows.find((r) => r.selected);
    const v = stateView(st);
    const byHand = !!(setup.local.command || setup.local.venv) || (!!sel && !sel.automatic && Array.isArray(setup.environments) && setup.environments.length > 0);
    const other = !sel && !!st.runnable && Array.isArray(st.command) && st.command.length > 0;
    return panel('Python environment', { role: 'setup-env' },
      h('div', { class: 'mfb-quiet' }, 'The code that runs is always Model Forensic\'s own. The environment only supplies Python and packages.'),
      !sel && (v.state === 'no_program' || v.state === 'broken') ? h('div', { class: 'mfb-line mfb-bad', role: 'alert', 'data-role': 'env-problem' }, v.text) : null,
      other ? h('div', { class: 'mfb-line', 'data-role': 'env-other' }, badge('in use', 'info'), h('span', { class: 'mfb-quiet' }, 'another program:'), pathEl(st.command[0], { max: 52 }), h('span', { class: 'mfb-grow' }),
        btn('Test', () => { runTest(''); }, { ghost: true, title: 'Starts the program in use with --help' })) : null,
      testResult(''),
      h('div', { class: 'mfb-envs', role: 'radiogroup', 'aria-label': 'Python environment' }, ...rows.map(envRow)),
      rows.every((r) => r.state !== 'ready') ? h('div', { class: 'mfb-quiet', 'data-role': 'env-none' }, 'No environment has Model Forensic installed. That needs a terminal once: copy the fix command of a row, run it, then press Refresh.') : null,
      byHand ? h('div', { class: 'mfb-actions' }, btn('Back to automatic', () => save({ command_id: 'auto' }), { ghost: true, role: 'env-auto', title: 'Forget the choice: the first environment that works is used' })) : null);
  }

  function foldersCard() {
    const st = o.status || {};
    /** @type {(Node | null)[]} */ const out = [];
    out.push(row('Downloads', h('div', { class: 'mfb-line mfb-line-one' }, st.cache_dir ? pathEl(st.cache_dir, { max: 60, roots: mfRoot() }) : h('span', { class: 'mfb-quiet' }, 'not known yet'),
      st.cache_dir && !setup.cache_dir_exists ? badge('not created yet', 'neutral') : null, h('span', { class: 'mfb-grow' }), changeBtn('cache'))));
    if (edit.cache) {
      const cin = pathInput(cacheText || setup.local.cache_dir || '', 'download folder', 'existing folder where Model Forensic keeps its downloads', (v) => { cacheText = v; ts.setupCache = v; }, (v) => save({ cache_dir: v }, 'cache'));
      out.push(h('div', { class: 'mfb-form' }, cin,
        btn('Use this folder', () => save({ cache_dir: cin.value.trim() }, 'cache'), { primary: true }),
        btn('Browse…', () => browse(cin.value.trim(), 'cache')),
        btn('Use what MF uses', () => save({ cache_dir: '' }, 'cache'), { disabled: !setup.local.cache_dir })),
      setup.cache_auto && setup.cache_auto.path ? h('div', { class: 'mfb-line mfb-quiet' }, 'Model Forensic itself would use', pathEl(setup.cache_auto.path, { max: 52 }), setup.cache_auto.exists ? null : '(not created yet)') : null,
      pickerView('cache'));
    }
    out.push(row('Checkpoints', h('div', { class: 'mfb-line mfb-line-one' }, st.checkpoint_dir ? pathEl(st.checkpoint_dir, { max: 60 }) : h('span', { class: 'mfb-quiet' }, 'not set (optional)'), h('span', { class: 'mfb-grow' }), changeBtn('ckpt', st.checkpoint_dir ? 'Change' : 'Choose…'))));
    if (edit.ckpt) {
      const kin = pathInput(ckptText || setup.local.checkpoint_dir || '', 'checkpoint folder', 'existing, writable folder for recompute checkpoints', (v) => { ckptText = v; ts.setupCkpt = v; }, (v) => save({ checkpoint_dir: v }, 'ckpt'));
      out.push(h('div', { class: 'mfb-form' }, kin,
        btn('Use this folder', () => save({ checkpoint_dir: kin.value.trim() }, 'ckpt'), { primary: true }),
        btn('Browse…', () => browse(kin.value.trim(), 'ckpt')),
        btn('Forget it', () => save({ checkpoint_dir: '' }, 'ckpt'), { disabled: !setup.local.checkpoint_dir })),
      h('div', { class: 'mfb-quiet' }, 'A downloaded checkpoint can be placed here as <run name>_last.ckpt: a link to Model Forensic\'s file, so no extra disk space (a copy where links are not allowed). Clearing Model Forensic\'s downloads breaks the link.'),
      pickerView('ckpt'));
    }
    return panel('Folders', { role: 'setup-folders' }, ...out);
  }

  function advanced() {
    const st = o.status || {};
    const others = st.found ? otherPrograms(setup) : [];
    const lines = locationLines(setup);
    return fold('Advanced', { role: 'advanced', open: !!ts.setupAdv, cls: 'mfb-adv', onToggle: (on) => { ts.setupAdv = on; } },
      h('div', { class: 'mfb-adv-grid' },
        h('div', { class: 'mfb-adv-part' }, h('h4', null, 'Where the folder was looked for'),
          !st.found && st.reason ? h('div', { class: 'mfb-quiet' }, String(st.reason)) : null,
          h('ul', { class: 'mfb-loc' }, ...lines.map((x) => h('li', null, badge(x.state, x.kind), h('span', { class: 'mfb-loc-text mono', 'data-full': x.text, tabindex: '0' }, x.text)))),
          h('div', { class: 'mfb-line mfb-quiet' }, 'Expected next to the workspace:', pathEl(setup.sibling, { copy: false, max: 52 }))),
        others.length ? h('div', { class: 'mfb-adv-part', 'data-role': 'other-programs' }, h('h4', null, 'Other programs found'),
          ...others.map((c) => h('div', { class: 'mfb-cand', 'data-cand': c.id },
            h('div', { class: 'mfb-line' }, h('span', null, c.label), c.exists ? null : badge('not found', 'neutral'), c.broken ? badge('broken', 'fp', c.broken) : null, c.selected ? badge('in use', 'info') : null, h('span', { class: 'mfb-grow' }),
              btn('Use', () => save({ command_id: c.id }), { disabled: !c.exists || !!c.broken || c.selected }),
              btn('Test', () => { runTest(`other:${c.id}`, c.id, c.program); }, { ghost: true, disabled: !c.exists || !!c.broken })),
            pathEl(c.program, { max: 60, copy: false }), testResult(`other:${c.id}`)))) : null,
        h('div', { class: 'mfb-adv-part' }, h('h4', null, 'What was chosen here'),
          h('div', { class: 'mfb-line mfb-quiet' }, 'Saved in', pathEl(setup.local_file, { max: 52 })),
          h('div', { class: 'mfb-quiet' }, 'Environment variables GTWB_MF_* win over it. Azure sign-in itself needs a terminal ("az login" in the environment of Model Forensic); "Check Azure sign-in" only checks it.'),
          h('div', { class: 'mfb-actions' }, btn('Clear what was chosen here', () => act(() => api.clear(), 'Cleared: back to automatic detection.'), { disabled: !Object.values(setup.local).some(Boolean), title: 'Removes folder, environment, download and checkpoint folder from that file' }))),
        h('div', { class: 'mfb-adv-part mfb-adv-wide' }, h('h4', null, 'Environment the backend sees (read-only)'),
          h('div', { class: 'mfb-quiet' }, 'Not editable here on purpose: a writable environment would let any page change which programs the backend starts.'),
          h('div', { class: 'mfb-tablebox' }, h('table', { class: 'mfb-envtab' }, h('tbody', null, ...(setup.env || []).map((/** @type {any} */ e) => h('tr', null,
            h('th', { class: 'mono', scope: 'row' }, e.name), h('td', null, e.set ? h('span', { class: 'mono' }, e.value) : h('span', { class: 'mfb-quiet' }, 'not set')), h('td', { class: 'mfb-quiet' }, e.note)))))))));
  }

  /** Append, leaving out empty slots. @param {...any} xs */
  const add = (...xs) => body.append(...xs.filter((x) => x !== null && x !== undefined && x !== false));

  function draw() {
    clear(body);
    if (msg) add(h('div', { class: `mfb-msg mfb-msg-${msgKind}`, role: msgKind === 'err' ? 'alert' : 'status', 'data-role': 'setup-msg' }, msg));
    if (!setup) {
      add(loadFailed ? panel('Setup could not be read', { role: 'setup-failed' }, h('div', { class: 'mfb-quiet' }, stateView(o.status).text), h('div', { class: 'mfb-actions' }, btn('Try again', () => { say(''); reload(); }, { primary: true })))
        : h('div', { class: 'mfb-quiet', role: 'status' }, 'Loading…'));
      return;
    }
    if (setup.local_error) {
      add(notice('err', 'unreadable', h('span', { 'data-full': String(setup.local_error), tabindex: '0' }, 'The file that keeps what was chosen here cannot be read, so nothing can be saved.'),
        btn('Move the unreadable file aside', () => act(() => api.repair(), 'The unreadable file was renamed to mf.local.toml.broken-<time>; nothing was deleted.'), { primary: true })));
    }
    for (const t of shadowText(setup)) add(notice('warn', 'shadow', t));
    add(h('div', { class: 'mfb-setup-grid' }, folderCard(), envCard(), foldersCard()), advanced());
  }

  draw();
  reload();
  return { el: body, reload };
}
