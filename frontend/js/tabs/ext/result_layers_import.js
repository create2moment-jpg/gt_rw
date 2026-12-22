// @ts-check
/**
 * Add results (RESULT_LAYERS.md section 5): one compact dialog in three steps that adds a finished folder of the project's
 * prediction saver (the A6000 night run, or a download from Azure) to the sensor state store, where it becomes a layer.
 *   1 Folder   pick it below the allowed roots (names only, the backend never trusts a path of the page)
 *   2 Details  name, role, optional checkpoint hash / config name / note, the limits the files do not tell
 *   3 Check    what is in the folder and what would happen (nothing is written); then Import, with progress and Stop.
 *
 * FOR THE PANEL (ext/result_layers.js): the one function that opens the dialog is
 *     openImportDialog({ base, onDone })      -> returns close()
 * `base` is the backend origin ('' = same origin); `onDone(result)` runs once when an import finished completely
 * (result = {run_id, match_set_id, name, role, recordings, ...}): reload the list of layers there. The routes it calls are the
 * ones listed in backend/gtdebug_backend/result_layers/import_job.py, below `<base>/api/x/result_layers/import/`:
 * browse, check, start, state, cancel. Logic that needs no page (checks of the form, texts, request bodies) is exported for
 * tests/frontend/test_result_layers_import.js.
 *
 * ALSO FOR THE PANEL: the end of an import must reach the panel when the dialog is closed (or the page was reloaded during the run).
 *     watchImport({ base, onDone })           -> returns stop()
 * Call it once when the panel mounts: if an import is running it polls the state outside any dialog and calls `onDone(result)` once
 * when the import finished completely. The dialog calls it itself when an import starts, with the `onDone` it was opened with.
 * The dialog keeps the form of the last import, so reopening it after the end shows the result and "Import again" works.
 */
import { h, clear } from '../../core/util.js';

/** @typedef {{level: 'error' | 'warning' | 'info', code: string, text: string, fix: string}} Problem */
/** @typedef {{name: string, role: string, sha: string, config: string, note: string, limits: Record<string, string>, sameModel?: boolean, adopt?: string}} Form */

export const LIMIT_FIELDS = [
  ['max_boxes', 'Most boxes per frame'], ['range_x_min_m', 'Range x from (m)'], ['range_x_max_m', 'Range x to (m)'],
  ['range_y_min_m', 'Range y from (m)'], ['range_y_max_m', 'Range y to (m)'],
];
export const ROLES = [['online', 'Online'], ['offline', 'Offline'], ['reference', 'Reference'], ['', 'Not set']];
const NAME_RE = /^[A-Za-z0-9][A-Za-z0-9 ._()+-]{0,63}$/;
const CONFIG_RE = /^[A-Za-z0-9][A-Za-z0-9._/+ -]{0,119}$/;
const SHA_RE = /^[0-9a-f]{64}$/i;

// ------------------------------------------------------------------------------------------------ logic (no page needed)
/** Names for the breadcrumb of the picked folder. @param {string[]} parts @returns {{label: string, parts: string[]}[]} */
export function crumbsOf(parts) {
  return [{ label: 'Folders', parts: [] }, ...parts.map((p, i) => ({ label: p, parts: parts.slice(0, i + 1) }))];
}

/** A first name for the model from the folder: not "dump" or "chunks", no chunk number. @param {string[]} parts */
export function defaultName(parts) {
  for (let i = parts.length - 1; i >= 0; i--) {
    const p = parts[i].replace(/_c\d+$/, '');
    if (p && !['dump', 'chunks', 'out', 'predictions'].includes(p.toLowerCase())) return p.replace(/[^A-Za-z0-9 ._()+-]+/g, '_').replace(/^[^A-Za-z0-9]+/, '').slice(0, 64);
  }
  return '';
}

/** The first problem of each field (plain words), as the backend would refuse it. @param {Form} f @returns {Record<string, string>} */
export function validateForm(f) {
  /** @type {Record<string, string>} */ const e = {};
  if (!NAME_RE.test(f.name.trim())) e.name = 'Give a name: letters, digits, spaces and . _ ( ) + - (up to 64, starting with a letter or digit).';
  if (f.sha.trim() && !SHA_RE.test(f.sha.trim())) e.sha = 'The checkpoint hash is 64 characters, 0-9 and a-f.';
  if (f.config.trim() && !CONFIG_RE.test(f.config.trim())) e.config = 'The config name may use letters, digits and . _ / + - only.';
  if (f.note.length > 300 || /[\r\n]/.test(f.note)) e.note = 'One line of at most 300 characters.';
  for (const [k, label] of LIMIT_FIELDS) {
    const v = (f.limits[k] || '').trim();
    if (!v) continue;
    const n = Number(v);
    if (!Number.isFinite(n) || Math.abs(n) > 100000) e[k] = `${label}: a number.`;
    else if (k === 'max_boxes' && (n < 1 || !Number.isInteger(n))) e[k] = `${label}: a whole number from 1.`;
  }
  for (const a of ['x', 'y']) {
    const lo = (f.limits[`range_${a}_min_m`] || '').trim(), hi = (f.limits[`range_${a}_max_m`] || '').trim();
    if (lo && hi && !e[`range_${a}_min_m`] && !e[`range_${a}_max_m`] && Number(lo) >= Number(hi)) e[`range_${a}_max_m`] = `Range ${a}: "to" must be larger than "from".`;
  }
  return e;
}

/**
 * The request body of check and start. Limits the user left empty are filled from `prefill` (the model that is already in the
 * store: the module appends only when the limits are the same).
 * @param {{root: string, parts: string[]}} sel @param {Form} f @param {Record<string, number>} [prefill]
 */
export function buildBody(sel, f, prefill = {}) {
  /** @type {Record<string, number>} */ const limits = {};
  for (const [k] of LIMIT_FIELDS) {
    const v = (f.limits[k] || '').trim();
    if (v) limits[k] = Number(v);
    else if (typeof prefill[k] === 'number') limits[k] = prefill[k];
  }
  return { root: sel.root, rel: sel.parts.join('/'), name: f.name.trim(), role: f.role, checkpoint_sha256: f.sha.trim().toLowerCase(),
    config_name: f.config.trim(), change_note: f.note.trim(), limits, same_model: f.sameModel === true, adopt: f.adopt || '' };
}

/** @param {number} n */
export const fmtCount = (n) => String(Math.round(n)).replace(/\B(?=(\d{3})+(?!\d))/g, ',');
/** @param {number} s */
export function fmtSeconds(s) {
  const t = Math.max(0, Math.round(s));
  return t < 60 ? `${t} s` : `${Math.floor(t / 60)} min ${String(t % 60).padStart(2, '0')} s`;
}

/** The report of a check as short lines for people. @param {any} r @returns {{label: string, value: string}[]} */
export function checkFacts(r) {
  /** @type {{label: string, value: string}[]} */ const out = [];
  const f = r && r.found;
  if (r && r.kind === 'chunks') out.push({ label: 'Folder', value: `${r.chunks.length} chunk folders, taken as one result` });
  if (f) {
    out.push({ label: 'Recordings', value: r.store ? `${fmtCount(f.recordings)} (${fmtCount(r.store.known)} of them in the store, which has ${fmtCount(r.store.recordings)})` : fmtCount(f.recordings) });
    out.push({ label: 'Frames and boxes', value: `${fmtCount(f.frames)} frames, ${fmtCount(f.boxes)} boxes` });
    const low = f.threshold ?? f.lowest_score;
    out.push({ label: 'Lowest stored score', value: low === null || low === undefined ? 'not known' : String(Number(low.toFixed(4))) });
  }
  if (r && r.link && r.link.frames) {
    const ok = r.link.frames - r.link.unlinked;
    out.push({ label: 'Frames link by time', value: r.link.unlinked ? `${fmtCount(ok)} of ${fmtCount(r.link.frames)} sampled frames` : `all ${fmtCount(r.link.frames)} sampled frames` });
  }
  const m = r && r.model;
  if (m) {
    out.push({ label: 'Model', value: m.mode === 'append' ? `already in the store as "${m.run_name || m.run_id}" (same ${m.by}): ${fmtCount(m.new)} new recordings are added` : 'a new model' });
  }
  if (r && r.plan && r.plan.steps) out.push({ label: 'The import', value: `${r.plan.steps - 1} step(s) to add, then matching at 0.5, 1, 2 and 4 m` });
  return out;
}

/** @param {Problem[]} list @returns {{errors: Problem[], warnings: Problem[], notes: Problem[]}} */
export function groupProblems(list) {
  const p = list || [];
  return { errors: p.filter((x) => x.level === 'error'), warnings: p.filter((x) => x.level === 'warning'), notes: p.filter((x) => x.level === 'info') };
}

/** Line under the progress bar. @param {any} s */
export function progressText(s) {
  if (!s || s.state !== 'running') return '';
  return `Step ${Math.min(s.steps, (s.step || 0) + 1)} of ${s.steps}: ${s.text || 'working'} (${fmtSeconds(s.seconds || 0)})`;
}

/** What the end state of a job says, and whether the list of layers should reload. @param {any} s */
export function endText(s) {
  if (!s) return { text: '', tone: 'info', reload: false };
  if (s.state === 'done') {
    const r = s.result || {};
    return { text: `Done. "${r.name || 'The model'}" has ${fmtCount(r.recordings || 0)} recordings and is now a layer.`, tone: 'ok', reload: true };
  }
  if (s.state === 'incomplete') return { text: s.message || 'The match is not complete. Press Import again.', tone: 'warn', reload: true };
  if (s.state === 'cancelled') return { text: s.message || 'Stopped.', tone: 'warn', reload: true };
  if (s.state === 'failed') return { text: s.message || 'The import failed.', tone: 'err', reload: false };
  return { text: '', tone: 'info', reload: false };
}

// ------------------------------------------------------------------------------------------------ backend
export class ImportApi {
  /** @param {string} base @param {typeof fetch} [fetchImpl] */
  constructor(base, fetchImpl) {
    this.base = (base || '').replace(/\/+$/, '');
    this.fetch = fetchImpl || ((/** @type {any} */ u, /** @type {any} */ o) => fetch(u, o));
  }

  /** @param {string} method @param {string} route @param {any} [body] @param {Record<string, string>} [q] */
  async call(method, route, body, q) {
    const qs = q ? Object.entries(q).map(([k, v]) => `${encodeURIComponent(k)}=${encodeURIComponent(v)}`).join('&') : '';
    const url = `${this.base}/api/x/result_layers/import/${route}${qs ? `?${qs}` : ''}`;
    /** @type {any} */ const init = { method, cache: 'no-store' };
    if (body !== undefined) { init.body = JSON.stringify(body); init.headers = { 'Content-Type': 'application/json' }; }
    const res = await this.fetch(url, init);
    const text = await res.text();
    /** @type {any} */ let data = null;
    try { data = text ? JSON.parse(text) : null; } catch { data = null; }
    if (!res.ok) throw new Error(data && data.error ? data.error.message : `${res.status} ${res.statusText}`);
    return data;
  }

  /** @param {string} root @param {string[]} parts */
  browse(root, parts) { return this.call('GET', 'browse', undefined, root ? { root, rel: parts.join('/') } : {}); }
  /** @param {any} body */
  check(body) { return this.call('POST', 'check', body); }
  /** @param {any} body */
  start(body) { return this.call('POST', 'start', body); }
  state() { return this.call('GET', 'state'); }
  cancel() { return this.call('POST', 'cancel', {}); }
}

// ------------------------------------------------------------------------------------------------ the dialog
const CSS = `
.rli { width: min(640px, 94vw); }
.rli[open] { display: flex; flex-direction: column; gap: 10px; }
.rli h3 { margin: 0; }
.rli-steps { display: flex; gap: 14px; font-size: var(--fs-sm); color: var(--text-faint); }
.rli-steps .on { color: var(--text); font-weight: 600; }
.rli-body { min-height: 240px; max-height: 60vh; overflow: auto; display: flex; flex-direction: column; gap: 8px; }
.rli-crumbs { display: flex; flex-wrap: wrap; gap: 2px; font-size: var(--fs-sm); align-items: center; }
.rli-crumb { border: 0; background: transparent; color: var(--accent); font: inherit; cursor: pointer; padding: 1px 4px; border-radius: 4px; }
.rli-crumb:hover, .rli-crumb:focus-visible { background: var(--bg-3); outline: none; }
.rli-list { display: flex; flex-direction: column; border: 1px solid var(--border); border-radius: var(--radius-sm); overflow: auto; flex: 1 1 auto; min-height: 120px; }
.rli-row { text-align: left; border: 0; border-bottom: 0.5px solid var(--border); background: transparent; color: var(--text); font: inherit; padding: 5px 10px; cursor: pointer; display: flex; gap: 8px; }
.rli-row:hover, .rli-row:focus-visible { background: var(--bg-3); outline: none; }
.rli-row .tag { margin-left: auto; color: var(--text-dim); font-size: var(--fs-sm); }
.rli-grid { display: grid; grid-template-columns: 11em 1fr; gap: 6px 10px; align-items: center; }
.rli-grid label { color: var(--text-dim); font-size: var(--fs-sm); }
.rli-err { grid-column: 2; color: var(--err); font-size: var(--fs-sm); }
.rli-facts { display: grid; grid-template-columns: 11em 1fr; gap: 3px 10px; font-size: var(--fs-sm); }
.rli-facts dt { color: var(--text-dim); } .rli-facts dd { margin: 0; }
.rli-p { font-size: var(--fs-sm); padding: 4px 8px; border-left: 3px solid var(--border-strong); border-radius: 2px; }
.rli-p.error { border-color: var(--err); } .rli-p.warning { border-color: var(--warn); }
.rli-p b { font-weight: 600; } .rli-p .fix { color: var(--text-dim); display: block; }
.rli-end.ok { color: var(--ok); } .rli-end.warn { color: var(--warn); } .rli-end.err { color: var(--err); }
.rli progress { width: 100%; }
.rli-foot { display: flex; gap: 8px; align-items: center; }
.rli-foot .spacer { flex: 1; }
.rli-note { font-size: var(--fs-sm); color: var(--text-dim); }
`;

// ------------------------------------------------------------------------------------------------ the watcher (outside the dialog)
/** @type {{timer: ReturnType<typeof setTimeout> | null, stopped: boolean, onDone?: (r: any) => void} | null} */ let watching = null;
/** @type {Set<(s: any) => void>} */ const listeners = new Set();
let lastReported = '';
/** What the dialog remembers of the last import, so a reopened dialog can show its end and import again. */
const memory = { /** @type {{root: string, parts: string[]} | null} */ sel: null, /** @type {Form | null} */ form: null, dismissed: '' };

/** The key of one ended import. @param {any} s */
export const endKey = (s) => `${s && s.started}:${s && s.state}`;

/**
 * Poll the import state until it ends and report a complete end once. Without `afterStart` it reports only an import it saw running.
 * @param {{base?: string, fetchImpl?: typeof fetch, onDone?: (result: any) => void, afterStart?: boolean}} o @returns {() => void} stop
 */
export function watchImport(o = {}) {
  if (watching) { if (o.onDone) watching.onDone = o.onDone; return () => {}; }
  const api = new ImportApi(o.base || '', o.fetchImpl);
  const w = { timer: /** @type {ReturnType<typeof setTimeout> | null} */ (null), stopped: false, onDone: o.onDone };
  watching = w;
  let saw = !!o.afterStart;
  const tick = async () => {
    if (w.stopped) return;
    /** @type {any} */ let s = null;
    try { s = await api.state(); } catch { s = null; }
    if (w.stopped) return;
    for (const fn of [...listeners]) fn(s);
    if (s && s.state === 'running') { saw = true; w.timer = setTimeout(tick, 1000); return; }
    if (s && saw && endText(s).reload && s.result && endKey(s) !== lastReported) { lastReported = endKey(s); if (w.onDone) w.onDone(s.result); }
    watching = null;
  };
  tick();
  return () => { w.stopped = true; if (w.timer) clearTimeout(w.timer); if (watching === w) watching = null; };
}

/**
 * Open the dialog. @param {{base?: string, fetchImpl?: typeof fetch, onDone?: (result: any) => void}} [o]
 * @returns {() => void} close
 */
export function openImportDialog(o = {}) {
  const api = new ImportApi(o.base || '', o.fetchImpl);
  if (!document.getElementById('rli-style')) document.head.appendChild(h('style', { id: 'rli-style' }, CSS));
  const dlg = /** @type {HTMLDialogElement} */ (h('dialog', { class: 'lc-dialog rli', 'aria-labelledby': 'rli-title' }));
  dlg.addEventListener('keydown', (e) => e.stopPropagation());        // the shortcuts of the workbench stay out, and Esc closes the dialog
  const stepsEl = h('div', { class: 'rli-steps' });
  const body = h('div', { class: 'rli-body' });
  const foot = h('div', { class: 'rli-foot' });
  dlg.append(h('h3', { id: 'rli-title' }, 'Add results'), stepsEl, body, foot);
  document.body.appendChild(dlg);

  let step = 1;
  let closed = false;
  const sel = { root: '', parts: /** @type {string[]} */ ([]) };
  /** @type {Form} */ const form = { name: '', role: 'online', sha: '', config: '', note: '', limits: {}, sameModel: false, adopt: '' };
  /** @type {any} */ let listing = null;
  /** @type {any} */ let report = null;
  /** @type {any} */ let job = null;
  let busy = false;
  let message = '';
  /** @type {Record<string, string>} */ let errors = {};

  const close = () => { closed = true; listeners.delete(onState); if (dlg.open) dlg.close(); dlg.remove(); };
  dlg.addEventListener('close', () => { closed = true; listeners.delete(onState); dlg.remove(); });
  const btn = (/** @type {string} */ text, /** @type {() => any} */ fn, /** @type {{primary?: boolean, disabled?: boolean}} */ x = {}) =>
    h('button', { type: 'button', class: `btn${x.primary ? ' btn-primary' : ''}`, disabled: x.disabled || busy, onclick: fn }, text);
  const guard = async (/** @type {() => Promise<any>} */ fn) => {
    busy = true; message = ''; render();
    try { await fn(); } catch (e) { message = /** @type {any} */ (e).message || String(e); } finally { busy = false; if (!closed) render(); }
  };

  const loadFolder = (/** @type {string} */ root, /** @type {string[]} */ parts) => guard(async () => {
    const got = await api.browse(root, parts);
    listing = got;
    sel.root = root;
    sel.parts = root ? got.parts : [];
  });

  /** The watcher asks the state every second; the dialog only shows it. @param {any} st */
  function onState(st) {
    if (closed || !st) return;
    if (st.state !== 'idle') job = st;
    render();
  }
  listeners.add(onState);

  const stepsBar = () => {
    clear(stepsEl);
    ['1 Folder', '2 Details', '3 Check and import'].forEach((t, i) => stepsEl.appendChild(h('span', { class: i + 1 === step ? 'on' : '', 'aria-current': i + 1 === step ? 'step' : null }, t)));
  };

  const renderFolder = () => {
    const crumbs = h('div', { class: 'rli-crumbs', role: 'navigation', 'aria-label': 'Folder' });
    const list = h('div', { class: 'rli-list', role: 'list' });
    if (listing && sel.root) {
      crumbsOf(sel.parts).forEach((c, i, all) => {
        crumbs.append(h('button', { type: 'button', class: 'rli-crumb', onclick: () => (i === 0 ? loadFolder('', []) : loadFolder(sel.root, c.parts)) }, c.label), i < all.length - 1 ? '/' : '');
      });
      if (!listing.dirs.length) list.append(h('div', { class: 'rli-note', style: 'padding:8px' }, 'No folders here.'));
      for (const d of listing.dirs) {
        list.append(h('button', { type: 'button', class: 'rli-row', role: 'listitem', onclick: () => loadFolder(sel.root, [...sel.parts, d.name]) }, d.name, d.saver ? h('span', { class: 'tag' }, 'results') : null));
      }
    } else if (listing) {
      crumbs.append(h('span', { class: 'rli-note' }, 'Choose where the results are:'));
      for (const r of listing.roots) list.append(h('button', { type: 'button', class: 'rli-row', role: 'listitem', title: r.path, onclick: () => loadFolder(r.id, []) }, r.label, h('span', { class: 'tag' }, r.path)));
      if (!listing.roots.length) list.append(h('div', { class: 'rli-note', style: 'padding:8px' }, 'No folder is allowed yet. Add one in Run Control or in the settings (model.checkpoint_roots).'));
    }
    const here = listing && listing.here;
    const what = !here ? '' : here.kind === 'saver' ? 'This folder holds a result.' : here.kind === 'chunks' ? `This folder holds ${here.chunks} chunk folders: they are taken as one result.` : 'No result in this folder or just below it.';
    list.addEventListener('keydown', (ev) => {
      const rows = /** @type {HTMLElement[]} */ ([...list.querySelectorAll('.rli-row')]);
      const i = rows.indexOf(/** @type {HTMLElement} */ (document.activeElement));
      if (ev.key === 'ArrowDown' && rows.length) { rows[Math.min(rows.length - 1, i + 1)].focus(); ev.preventDefault(); }
      else if (ev.key === 'ArrowUp' && rows.length) { rows[Math.max(0, i - 1)].focus(); ev.preventDefault(); }
      else if (ev.key === 'Backspace' && sel.root) { if (sel.parts.length) loadFolder(sel.root, sel.parts.slice(0, -1)); else loadFolder('', []); ev.preventDefault(); }
    });
    body.append(crumbs, list, h('div', { class: 'rli-note', role: 'status' }, what));
    foot.append(btn('Cancel', close), h('span', { class: 'spacer' }),
      btn('Use this folder', () => { if (!form.name) form.name = defaultName(sel.parts); report = null; step = 2; render(); }, { primary: true, disabled: !(here && here.kind !== 'none') }));
  };

  const field = (/** @type {string} */ key, /** @type {string} */ label, /** @type {Node} */ input) => [
    h('label', { for: `rli-${key}` }, label), input, errors[key] ? h('div', { class: 'rli-err', id: `rli-${key}-err`, role: 'alert' }, errors[key]) : null,
  ];
  const text = (/** @type {string} */ key, /** @type {() => string} */ get, /** @type {(v: string) => void} */ set, /** @type {string} */ ph = '') =>
    h('input', { id: `rli-${key}`, class: 'input', type: 'text', value: get(), placeholder: ph, 'aria-invalid': errors[key] ? 'true' : null, 'aria-describedby': errors[key] ? `rli-${key}-err` : null,
      oninput: (/** @type {any} */ e) => set(e.target.value) });

  const renderDetails = () => {
    const prefill = (report && report.prefill) || {};
    const role = h('select', { id: 'rli-role', class: 'input', onchange: (/** @type {any} */ e) => { form.role = e.target.value; } },
      ROLES.map(([v, t]) => h('option', { value: v, selected: v === form.role }, t)));
    const limits = LIMIT_FIELDS.flatMap(([k, label]) => field(k, label, text(k, () => form.limits[k] || '', (v) => { form.limits[k] = v; }, prefill[k] !== undefined ? `${prefill[k]} (as the model in the store)` : 'unknown')));
    body.append(
      h('div', { class: 'rli-grid' }, ...field('name', 'Name of the model', text('name', () => form.name, (v) => { form.name = v; })), ...field('role', 'Role', role),
        ...field('sha', 'Checkpoint hash', text('sha', () => form.sha, (v) => { form.sha = v; form.adopt = ''; }, 'optional; keeps one colour for this model')),
        ...field('config', 'Config name', text('config', () => form.config, (v) => { form.config = v; form.adopt = ''; }, 'optional')),
        ...field('note', 'What changed', text('note', () => form.note, (v) => { form.note = v; }, 'optional'))),
      h('details', null, h('summary', null, 'Limits the files do not tell'),
        h('p', { class: 'rli-note' }, 'Leave empty when you do not know them: they stay unknown and are shown as such.'), h('div', { class: 'rli-grid' }, ...limits)));
    foot.append(btn('Back', () => { step = 1; render(); }), h('span', { class: 'spacer' }),
      btn('Check', () => { errors = validateForm(form); if (Object.keys(errors).length) { render(); return; } step = 3; runCheck(); }, { primary: true }));
  };

  const runCheck = () => { report = null; job = null; return guard(async () => { report = await api.check(buildBody(sel, form)); }); };

  const renderCheck = () => {
    const running = job && job.state === 'running';
    const ended = job && job.state !== 'idle' && !running;
    if (running) {
      body.append(h('p', null, `Importing "${job.name || form.name}". You can close this window: it continues in the background.`),
        h('progress', { max: job.steps, value: job.step || 0, 'aria-label': 'Import progress' }), h('div', { class: 'rli-note', role: 'status' }, progressText(job)));
      foot.append(h('span', { class: 'spacer' }), btn('Stop', () => guard(async () => { job = await api.cancel(); }), {}), btn('Close', close));
      return;
    }
    if (ended) {
      const end = endText(job);
      body.append(h('p', { class: `rli-end ${end.tone}`, role: 'status' }, end.text));
      for (const w of job.warnings || []) body.append(h('div', { class: 'rli-p warning' }, w));
      const again = job.state !== 'done' && !!sel.root && !!form.name;      // the form is kept, also when the dialog was closed meanwhile
      foot.append(h('span', { class: 'spacer' }), btn('New import', () => { memory.dismissed = endKey(job); job = null; report = null; step = 1; render(); }),
        ...(again ? [btn('Import again', () => startImport(), { primary: true })] : []), btn('Close', close));
      return;
    }
    if (!report) { body.append(h('p', { class: 'rli-note', role: 'status' }, busy ? 'Looking at the folder...' : '')); foot.append(btn('Back', () => { step = 2; render(); })); return; }
    const g = groupProblems(report.problems);
    body.append(h('p', { role: 'status' }, report.ok ? 'Ready to import.' : 'This cannot be imported yet.'),
      h('dl', { class: 'rli-facts' }, ...checkFacts(report).flatMap((f) => [h('dt', null, f.label), h('dd', null, f.value)])),
      ...[...g.errors.map((p) => ['error', 'Problem', p]), ...g.warnings.map((p) => ['warning', 'Check', p]), ...g.notes.map((p) => ['info', 'Note', p])].map(([lv, word, p]) =>
        h('div', { class: `rli-p ${lv}` }, h('b', null, `${word}: `), p.text, p.fix ? h('span', { class: 'fix' }, p.fix) : null)));
    if (report.candidates && report.candidates.length) {
      body.append(h('div', { class: 'rli-note' }, 'Pick one of these folders:'), h('div', { class: 'rli-list', role: 'list' },
        ...report.candidates.map((/** @type {any} */ c) => h('button', { type: 'button', class: 'rli-row', role: 'listitem', onclick: () => { sel.parts = c.parts; form.sameModel = false; runCheck(); } }, c.label))),
        h('label', { class: 'lc-check' }, h('input', { type: 'checkbox', checked: !!form.sameModel, onchange: (/** @type {any} */ e) => { form.sameModel = e.target.checked; runCheck(); } }),
          ' These folders are parts of one model'));
    }
    for (const x of report.similar || []) {
      body.append(h('div', { class: 'rli-p warning' }, `"${x.run_name || x.run_id}" differs in the ${x.differs.join(' and ')}. `,
        btn('Use its values', () => { form.adopt = x.run_id; form.sha = x.checkpoint_sha256 || ''; form.config = x.config_name || ''; runCheck(); })));
    }
    foot.append(btn('Back', () => { step = 2; render(); }), btn('Check again', runCheck), h('span', { class: 'spacer' }), btn('Import', () => startImport(), { primary: true, disabled: !report.ok }));
  };

  const startImport = () => guard(async () => {
    job = await api.start(buildBody(sel, form, (report && report.prefill) || {}));
    memory.sel = { root: sel.root, parts: [...sel.parts] };
    memory.form = { ...form, limits: { ...form.limits } };
    watchImport({ base: o.base, fetchImpl: o.fetchImpl, onDone: o.onDone, afterStart: true });
  });

  function render() {
    if (closed) return;
    stepsBar(); clear(body); clear(foot);
    if (message) body.append(h('div', { class: 'rli-p error', role: 'alert' }, message));
    if (step === 1) renderFolder(); else if (step === 2) renderDetails(); else renderCheck();
    const first = /** @type {HTMLElement | null} */ (body.querySelector('input, select, .rli-row, button'));
    if (first && !dlg.contains(document.activeElement)) first.focus();
  }

  if (typeof dlg.showModal !== 'function') { dlg.remove(); return () => {}; }
  dlg.showModal();
  render();
  api.state().then((s) => {
    if (closed || !s || s.state === 'idle') return;
    const fresh = s.state !== 'running' && endKey(s) === memory.dismissed;
    if (fresh || (s.state !== 'running' && !memory.sel)) return;                    // an end the user already left, or one of an earlier page
    if (memory.sel && memory.form) { Object.assign(sel, memory.sel, { parts: [...memory.sel.parts] }); Object.assign(form, memory.form); }
    job = s; step = 3; render();
    if (s.state === 'running') watchImport({ base: o.base, fetchImpl: o.fetchImpl, onDone: o.onDone });
  }).catch(() => {});
  loadFolder('', []);
  return close;
}
