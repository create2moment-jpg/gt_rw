// @ts-check
/**
 * Result layers, what the picker (result_layers_picker.js) and the card "Results store" (storage_results.js) say about a model in the same way:
 * names, dates, what is recorded and what is not, the editor of name, role and "about", "Prepare" (connect the boxes with the labels), and the
 * explanation of the store in one minute (docs/architecture/STORAGE.md section 1). The first part is pure and needs no page.
 */
import { h, clear } from '../../core/util.js';
import { checkpointWords, nameLayers, otherFileWords, plainName } from './result_layers_logic.js';
import { SensorStateApi } from './sensor_state_api.js';

export const NOT_RECORDED = 'not recorded';
export const MAX_ABOUT = 300;
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
const ROLES = [['', 'no role'], ['online', 'online'], ['offline', 'offline'], ['reference', 'reference']];

/** What is recorded about a model, in the order shown. `row`: in the row of the model, when it is known; everything is in Details. */
export const META_FIELDS = /** @type {const} */ ([
  { key: 'created_utc', label: 'Imported', row: true }, { key: 'config_name', label: 'Config', row: true }, { key: 'checkpoint_sha256', label: 'Checkpoint', row: true },
  { key: 'training_run', label: 'Training run', row: false }, { key: 'checkpoint_name', label: 'Checkpoint file', row: false }, { key: 'tags', label: 'Tags', row: true }, { key: 'remark', label: 'Remark', row: false },
  { key: 'model_family', label: 'Model family', row: false }, { key: 'change_note', label: 'What changed', row: false }, { key: 'lowest_score', label: 'Lowest score', row: false },
  { key: 'max_boxes', label: 'Most boxes per frame', row: false }, { key: 'sensors', label: 'Sensors', row: false }, { key: 'training_step', label: 'Training step', row: false },
  { key: 'training_data', label: 'Training data', row: false }, { key: 'source_kind', label: 'Source', row: false },
]);

/** The one-minute text (the same as in README.txt of the store; a test compares them). */
export const ONE_MINUTE = [
  'Your original data stays where it is. It is only read, never copied.',
  'Beside it you have one results store. It contains no images, lidar or radar. It holds two things:',
  'scene facts – what is true in each sequence, including the labels, computed once from your data;',
  'model boxes – what each model produced when it ran on the same sequences.',
  'Matching connects the boxes of a model with the labels. After that the model is ready to compare with other models.',
  'All data files are together in one folder, objects/. The other folders only describe them. Keep or copy the whole store, never single folders.',
  'If something is lost: model boxes need a new GPU run. Everything else is computed again on the CPU while the original data is there.',
];

/** @param {number} n @param {string} one @param {string} [many] */
export const plural = (n, one, many = `${one}s`) => `${n.toLocaleString('en-US')} ${n === 1 ? one : many}`;

/** "23 Dec 2026", in the local time zone; '' when it is not a time. @param {any} iso */
export function shortDate(iso) {
  const d = new Date(typeof iso === 'string' && iso ? iso : NaN);
  return Number.isNaN(d.getTime()) ? '' : `${d.getDate()} ${MONTHS[d.getMonth()]} ${d.getFullYear()}`;
}

/** A sequence is told by its first 8 characters; the title carries the whole key. @param {string} key */
export const sequenceName = (key) => `sequence ${key.slice(0, 8)}`;

/** Text of one recorded value, "not recorded" when there is none: never guessed. @param {any} m a model of the catalogue @param {string} key */
export function metaText(m, key) {
  const v = (m.meta || {})[key];
  if (v === null || v === undefined || v === '') return NOT_RECORDED;
  if (key === 'created_utc') return shortDate(v) || NOT_RECORDED;
  return typeof v === 'number' ? String(Number(v.toPrecision(6))) : String(v);
}

/** What the row of a model says: only what is known, and not again what its name says already. @param {any} m @returns {{key: string, text: string}[]} */
export function rowMeta(m) {
  const short = (/** @type {string} */ k, /** @type {string} */ v) => (k === 'checkpoint_sha256' ? checkpointWords(m.meta, 8) : k === 'config_name' ? `config ${v}` : v);
  const told = plainName(m) !== String(m.name || '').trim();                 // a name like "night" is shown as config + checkpoint
  const said = META_FIELDS.filter((f) => f.row && !(told && ['config_name', 'checkpoint_sha256'].includes(f.key))).map((f) => ({ key: f.key, text: metaText(m, f.key) })).filter((x) => x.text !== NOT_RECORDED)
    .map((x) => ({ key: x.key, text: short(x.key, x.text) }));
  return otherFileWords(m.meta) ? [...said, { key: 'other_file', text: otherFileWords(m.meta) }] : said;
}

/**
 * Names of the models by id. Two imports of one model are told apart by the limit that differs, as in the list of the player.
 * @param {any[]} models @returns {Map<string, {name: string, line: string, apart: string}>} apart: only the part that differs, '' for a single import
 */
export function modelNames(models) {
  const names = nameLayers(models);
  return new Map(models.map((m, i) => { const base = plainName(m); return [m.id, { ...names[i], apart: names[i].name === base ? '' : names[i].name.slice(base.length + 2, -1) }]; }));
}

/** Rows of "Details": what is known, one line each; then once, together, what is not recorded. @param {any} m @returns {[string, string, string][]} [label, text, key] */
export function detailRows(m) {
  /** @type {[string, string, string][]} */ const rows = [];
  /** @type {string[]} */ const none = [];
  for (const f of META_FIELDS) { const t = metaText(m, f.key); if (t === NOT_RECORDED) none.push(f.label.toLowerCase()); else rows.push([f.label, t, f.key]); }
  const cap = m.release_limit;
  if (cap !== null && cap !== undefined) rows.push(['Score limit', `${Number(cap.toFixed(4))}${m.release_limit_per_class ? ' (other limits for some classes)' : ''}`, 'limit']);
  rows.push(['Ready to compare', m.state !== 'ready' ? 'no: its boxes are not connected with the labels yet' : `${plural(m.n_recordings, 'sequence')}${m.distances.length ? `, matched within ${m.distances.join(', ')} m` : ''}`, 'ready']);
  if (outsideText(m)) rows.push(['Not comparable', outsideText(m), 'outside']);
  if (m.synthetic) rows.push(['Note', 'made from the labels with known noise, not a real model', 'synthetic']);
  if (none.length) rows.push([NOT_RECORDED[0].toUpperCase() + NOT_RECORDED.slice(1), none.join(', '), 'none']);
  return rows;
}

/** Sequences of an import that "Prepare" can make ready: they are in the scene facts and not matched yet. @param {any} m @returns {number} */
export const waitingOf = (m) => m.waiting ?? 0;

/** Why the other sequences of an import are not ready although nothing can be prepared, '' when there are none. @param {any} m */
export function outsideText(m) {
  const out = m.not_in_facts ?? 0, rest = m.state === 'ready' ? (m.imported ?? 0) - m.n_recordings - waitingOf(m) - out : 0;
  return [out ? `${out} not in the scene facts` : '', rest > 0 ? `${rest} without a common frame` : ''].filter(Boolean).join(', ');
}

// ------------------------------------------------------------------------------------------------ elements
/** Line of a model: hue and dash. @param {string} color @param {string} line */
export function lineSwatch(color, line) {
  const dash = { dashed: '6 3', dotted: '1.6 2.8', dashdot: '7 2.6 1.6 2.6' }[line];
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  for (const [k, v] of Object.entries({ width: '24', height: '10', viewBox: '0 0 24 10', class: 'rl-swatch', 'aria-hidden': 'true' })) svg.setAttribute(k, v);
  const l = document.createElementNS('http://www.w3.org/2000/svg', 'line');
  for (const [k, v] of Object.entries({ x1: '1', x2: '23', y1: '5', y2: '5', stroke: color, 'stroke-width': '3', ...(dash ? { 'stroke-dasharray': dash } : {}) })) l.setAttribute(k, v);
  svg.append(l);
  return svg;
}

/** @param {any} m @param {Set<string>} [differs] keys to mark */
export function detailList(m, differs) {
  return h('dl', { class: 'rlm-details' }, detailRows(m).flatMap(([label, text, key]) => [h('dt', null, label), h('dd', { class: differs && differs.has(key) ? 'diff' : '' }, text)]));
}

/** The store explained in one minute. */
export function explanation() {
  const [stays, beside, facts, boxes, ...rest] = ONE_MINUTE;
  const item = (/** @type {string} */ t) => { const [what, why] = t.split(' – '); return h('li', null, h('b', null, what), ` – ${why}`); };
  return h('div', { class: 'rlm-explain', role: 'note' }, h('p', null, stays), h('p', null, beside), h('ul', null, item(facts), item(boxes)), rest.map((t) => h('p', null, t)));
}

export class ModelApi extends SensorStateApi {
  /** @param {string} path @param {any} [params] */
  url(path, params) { return path === 'display' ? super.url(path, params).replace('/api/x/sensor_state', '/api/x/result_layers') : super.url(path, params); }
}

/**
 * Name, role and "about" of a model; they belong to the model, so they are the same for all its imports. Kept on this computer.
 * @param {any} m @param {{base?: string, fetchImpl?: typeof fetch, saved: (look: any) => void, close: () => void}} o
 */
export function lookEditor(m, o) {
  const api = new ModelApi(o.base || '', o.fetchImpl);
  const name = /** @type {HTMLInputElement} */ (h('input', { class: 'input', type: 'text', value: m.name, maxlength: '120', required: true }));
  const role = /** @type {HTMLSelectElement} */ (h('select', { class: 'select' }, ROLES.map(([v, t]) => h('option', { value: v, selected: v === m.role }, t))));
  const about = /** @type {HTMLTextAreaElement} */ (h('textarea', { class: 'input', rows: '2', maxlength: String(MAX_ABOUT), placeholder: 'What is special about this model, in your words', value: m.about || '' }));
  const first = { name: m.name, role: m.role || '', about: m.about || '' };
  const left = h('small', null), problem = h('div', { class: 'rlm-problem', role: 'alert' });
  const count = () => { left.textContent = `${about.value.length} of ${MAX_ABOUT} characters. Kept on this computer, not in the store.`; };
  about.addEventListener('input', count);
  count();
  const form = h('form', { class: 'rlm-edit', onsubmit: async (/** @type {Event} */ e) => {
    e.preventDefault();
    if (!name.value.trim()) { problem.textContent = 'Give the model a name.'; return; }
    /** @type {Record<string, string>} only what was changed here: another page may have changed the rest */ const now = {};
    if (name.value.trim() !== first.name) now.name = name.value.trim();
    if (role.value !== first.role) now.role = role.value;
    if (about.value !== first.about) now.about = about.value;
    if (!Object.keys(now).length) { o.close(); return; }
    try {
      const got = await api.post('display', { models: { [m.model_key]: now } });
      o.saved(got.models[m.model_key]);
    } catch (err) { problem.textContent = /** @type {any} */ (err).message; }
  } },
  h('div', { class: 'rlm-edit-row' }, h('label', null, 'Name', name), h('label', null, 'Role', role)), h('label', null, 'About', about, left), problem,
  h('div', { class: 'rlm-edit-row' }, h('button', { class: 'btn btn-sm btn-primary', type: 'submit' }, 'Save'), h('button', { class: 'btn btn-sm', type: 'button', onclick: () => o.close() }, 'Cancel')));
  form.addEventListener('keydown', (e) => { if (e.key === 'Escape') { e.preventDefault(); o.close(); } e.stopPropagation(); });
  return form;
}

/**
 * One open editor that lives through the redraws of a list: what is being typed, the focus and the selection stay. The list puts `el` where the
 * model is now, between `hold()` before it is cleared and `restore()` after it is built.
 */
export class EditorSlot {
  constructor() {
    /** @type {HTMLElement | null} */ this.el = null;
    this.key = '';
    /** @type {{el: any, from: number | null, to: number | null} | null} */ this.focus = null;
    this.fresh = false;
  }

  /** @param {string} key @param {HTMLElement} el */
  open(key, el) { this.key = key; this.el = el; this.fresh = true; }
  close() { this.key = ''; this.el = null; this.focus = null; }

  hold() {
    const at = /** @type {any} */ (document.activeElement);
    this.focus = this.el && at && this.el.contains(at) ? { el: at, from: at.selectionStart ?? null, to: at.selectionEnd ?? null } : null;
  }

  restore() {
    if (!this.el || !this.el.isConnected) return;
    if (this.fresh) { this.fresh = false; const box = /** @type {HTMLElement | null} */ (this.el.querySelector('textarea')); if (box) box.focus(); return; }
    if (!this.focus) return;
    this.focus.el.focus({ preventScroll: true });
    if (this.focus.from !== null && this.focus.el.setSelectionRange) this.focus.el.setSelectionRange(this.focus.from, this.focus.to);
  }
}

/**
 * "Prepare": connect the boxes of an import with the labels, so that it can be compared (the matching of the sensor state). Asks first, shows how
 * far it is, and tells when it is done; a matching that runs already is followed. `el` is empty while there is nothing to say.
 * @param {{base?: string, fetchImpl?: typeof fetch, done: () => void, pollMs?: number}} o
 */
export function createPrepare(o) {
  const api = new ModelApi(o.base || '', o.fetchImpl), life = new AbortController(), el = h('div', { class: 'rlm-prepare', 'aria-live': 'polite' });
  let what = '', running = false;
  const button = (/** @type {string} */ text, /** @type {() => void} */ onclick, cls = '') => h('button', { class: `btn btn-sm ${cls}`, type: 'button', onclick }, text);
  const say = (/** @type {any[]} */ ...xs) => { clear(el).append(...xs); };

  /** @param {any} first */
  async function follow(first) {
    let s = first;
    running = true;
    while (s.state === 'running') {
      say(h('span', null, `Preparing${what ? ` ${what}` : ''}: connecting the boxes with the labels … ${Math.round(s.seconds || 0)} s`), button('Stop', () => { api.post('metrics/match/cancel', {}).catch(() => {}); }));
      await new Promise((r) => setTimeout(r, o.pollMs || 800));
      if (life.signal.aborted) return;
      try { s = await api.get('metrics/match', undefined, life.signal); } catch { if (life.signal.aborted) return; }
    }
    running = false;
    if (s.state === 'done') {
      if (s.note) say(h('span', null, h('b', null, 'Prepared, with a note: '), s.note), button('Close', () => say())); else say();
      o.done();
    } else say(h('span', null, s.message || 'It stopped.'), button('Close', () => say()));
  }

  return {
    el,
    /** @param {string} runId @param {string} name */
    ask(runId, name) {
      if (running) return;
      const go = button('Prepare', async () => {
        what = name;
        try { await follow(await api.post('metrics/match', { run_id: runId })); } catch (err) { say(h('span', { role: 'alert' }, /** @type {any} */ (err).message), button('Close', () => say())); }
      }, 'btn-primary');
      say(h('span', null, h('b', null, `Prepare ${name}? `), 'Its boxes are connected with the labels, on the CPU. This adds to the store and changes nothing in it. If a night run is still adding sequences, wait until it has finished.'), go, button('Cancel', () => say()));
      go.focus();
      el.scrollIntoView({ block: 'nearest' });
    },
    /** A matching that was started elsewhere, or before the page was opened. */
    async watch() { try { const s = await api.get('metrics/match', undefined, life.signal); if (s.state === 'running') await follow(s); } catch { /* the sensor state is off: nothing runs */ } },
    destroy() { life.abort(); },
  };
}

const STYLE_ID = 'result-layers-model-styles';
export function injectModelStyles() {
  if (document.getElementById(STYLE_ID)) return;
  document.head.append(h('style', { id: STYLE_ID }, `
.rlm-details { display: grid; grid-template-columns: max-content minmax(0, 1fr); gap: 3px 14px; margin: 6px 0 2px; font-size: var(--fs-sm); }
.rlm-details dt { color: var(--text-dim); } .rlm-details dd { margin: 0; overflow-wrap: anywhere; }
.rlm-details .diff { font-weight: 600; text-decoration: underline dotted; text-underline-offset: 3px; }
.rlm-explain { background: var(--fill); border-radius: 10px; padding: 10px 14px; font-size: var(--fs-sm); line-height: 1.5; max-width: 100ch; }
.rlm-explain p { margin: 0 0 4px; } .rlm-explain ul { margin: 0 0 4px; padding-left: 18px; }
.rlm-role, .rlm-tag { color: var(--text-dim); font-size: var(--fs-xs); font-weight: 400; border: 0.5px solid var(--border-strong); border-radius: 999px; padding: 0 7px; line-height: 16px; white-space: nowrap; }
.rlm-edit { display: flex; flex-direction: column; gap: 8px; margin: 8px 0 4px; padding: 10px 12px; background: var(--fill); border-radius: 10px; font-size: var(--fs-sm); }
.rlm-edit label { display: flex; flex-direction: column; gap: 3px; color: var(--text-dim); } .rlm-edit label:first-child:not(:only-child) { flex: 1; }
.rlm-edit .input { width: 100%; box-sizing: border-box; font: inherit; color: var(--text); } .rlm-edit textarea { height: auto; resize: vertical; padding: 5px 8px; }
.rlm-edit-row { display: flex; gap: 8px; } .rlm-problem { color: var(--err); } .rlm-problem:empty { display: none; }
.rlm-prepare { display: flex; align-items: center; gap: 8px; padding: 9px 12px; background: var(--fill); border-radius: 10px; font-size: var(--fs-sm); line-height: 1.45; } .rlm-prepare:empty { display: none; }
.rlm-prepare > span { flex: 1; }
.rlm-help { width: 20px; min-width: 20px; height: 20px; padding: 0; border-radius: 50%; }
`));
}
