// @ts-check
/**
 * Run difference finder: a collapsed panel of the Compare tab (backend ext/run_diff.py, features/run_diff.md). Ranks the frames both runs
 * share by how much their detections differ (no ground truth); a click shows that frame in Compare. Visible only when the setting
 * run_diff.enabled is on: otherwise nothing is added to the page. Pure logic: run_diff_logic.js.
 */
import { h, clear, isAbortError } from '../../core/util.js';
import { empty, errorBox, loading } from '../../components/ui.js';
import { DataTable } from '../../components/DataTable.js';
import { ApiError } from '../../api/client.js';
import { fetchJobOps, withJobs } from '../../api/jobs.js';
import { BUTTON, HELP, NOTE, errorText, framePatch, requestBody, rowsOf, timelines, totalsLine } from './run_diff_logic.js';

/** @typedef {import('../registry.js').AppContext} AppContext */

/** @param {string} base @param {string} method @param {string} path @param {any} body @param {{signal?: AbortSignal, onJob?: (j: any) => void, cancelOnAbort?: boolean}} o */
function request(base, method, path, body, o) {
  const f = (/** @type {any} */ u, /** @type {any} */ i) => fetch(u, i);
  const url = `${base}/api/x/run_diff${path}`;
  const send = async () => {
    const res = await f(url, { method, signal: o.signal, headers: body ? { 'Content-Type': 'application/json' } : undefined, body: body ? JSON.stringify(body) : undefined });
    const text = await res.text();
    /** @type {any} */ let data = null;
    try { data = text ? JSON.parse(text) : null; } catch { data = null; }
    if (!res.ok) throw new ApiError(data && data.error ? data.error.message : `${res.status} ${res.statusText}`, res.status, url);
    return { status: res.status, body: data };
  };
  return withJobs(send, { ...fetchJobOps(f, base), signal: o.signal, onProgress: o.onJob, cancelOnAbort: o.cancelOnAbort });
}

/**
 * Add the panel to ``host`` when the feature is on. @param {HTMLElement} host @param {AppContext} ctx
 * @returns {{destroy: () => void}}
 */
export function mountRunDiff(host, ctx) {
  const base = (ctx.client && ctx.client.base) || '';
  let disposed = false;
  /** @type {AbortController | null} */ let ctl = null;
  /** @type {any} */ let table = null;
  const out = h('div', { class: 'rd-out' });
  const progress = h('span', { class: 'hint' });
  const button = h('button', { class: 'btn btn-sm', title: 'Ranks the frames both runs share by how much their detections differ. No ground truth needed.', onclick: () => run() }, BUTTON);
  const cancel = h('button', { class: 'btn btn-ghost btn-sm', hidden: true, onclick: () => { if (ctl) ctl.abort(); } }, 'Cancel');
  const panel = h('details', { class: 'panel rd-panel', style: 'padding:6px 10px' }, h('summary', { title: NOTE }, 'Where do these two runs differ most?'),
    h('div', { class: 'hint' }, NOTE), h('div', { class: 'tab-toolbar' }, button, cancel, progress), out);

  const runs = () => { const s = ctx.store.getState(); return { a: s.run, b: s.runB, f: s.filters || {} }; };
  const reset = () => { if (ctl) ctl.abort(); clear(out); progress.textContent = ''; };

  async function run() {
    const { a, b, f } = runs();
    clear(out);
    if (!a || !b || a === b) { out.append(empty('Choose two different runs in the header first')); return; }
    if (ctl) ctl.abort();
    const mine = (ctl = new AbortController());
    button.disabled = true;
    cancel.hidden = false;
    out.append(loading('Comparing the detections of both runs'));
    try {
      const doc = await request(base, 'POST', '/frames', requestBody(a, b, { scoreThr: f.scoreThr, distThr: f.distThr }), {
        signal: mine.signal, cancelOnAbort: true,
        onJob: (j) => { const p = j.progress || {}; progress.textContent = `${p.sequences_done || 0} / ${p.sequences_total || 0} sequences`; },
      });
      if (disposed || ctl !== mine) return;
      draw(doc);
    } catch (e) {
      if (disposed || ctl !== mine) return;
      clear(out);
      if (isAbortError(e) || /cancel/i.test(String(/** @type {any} */ (e).code || ''))) out.append(empty('Cancelled'));
      else out.append(errorBox(new Error(errorText(e)), () => run()));
    } finally {
      if (ctl === mine) { button.disabled = false; cancel.hidden = true; progress.textContent = ''; }
    }
  }

  /** @param {any} doc */
  function draw(doc) {
    clear(out);
    if (table) { table.destroy(); table = null; }
    const rows = rowsOf(doc);
    out.append(h('div', null, totalsLine(doc)));
    if (doc.errors && doc.errors.length) out.append(h('div', { class: 'warn-box', role: 'note' }, `${doc.errors.length} sequence(s) could not be read: ${doc.errors.map((/** @type {any} */ e) => e.seq).join(', ')}`));
    if (doc.params && doc.classes_differ) out.append(h('div', { class: 'warn-box', role: 'note' }, 'The class lists of the two runs differ: classes are compared by index.'));
    if (!rows.length) { out.append(empty('No frame differs', 'With these thresholds both runs detect the same objects in the same places.')); return; }
    for (const t of timelines(doc)) {
      out.append(h('div', { class: 'rd-line', style: 'display:flex;align-items:center;gap:6px' }, h('span', { class: 'hint', style: 'min-width:80px' }, t.seq),
        h('span', { style: 'display:flex;align-items:flex-end;gap:1px;height:28px;flex:1' }, ...t.bars.map((b) => h('span', {
          title: `frame ${b.frame}: score ${b.score}`, role: 'button', onclick: () => ctx.store.set(framePatch({ seq: t.seq, frame: b.frame })),
          style: `flex:1;min-width:2px;cursor:pointer;background:currentColor;opacity:${b.score > 0 ? 0.7 : 0.15};height:${Math.max(4, Math.round(b.height * 100))}%`,
        })))));
    }
    const host = h('div', { class: 'table-host', style: 'max-height:260px' });
    out.append(host);
    table = new DataTable(host, {
      columns: [
        { key: 'seq', label: 'sequence', width: 'minmax(80px,1fr)' },
        { key: 'frame', label: 'frame', width: 64, align: 'right' },
        { key: 'only_a', label: 'only A', width: 64, align: 'right', title: HELP.only_a },
        { key: 'only_b', label: 'only B', width: 64, align: 'right', title: HELP.only_b },
        { key: 'moved', label: 'moved', width: 64, align: 'right', title: HELP.moved },
        { key: 'score', label: 'score', width: 64, align: 'right', title: doc.score_help || HELP.score },
      ],
      getId: (/** @type {any} */ r) => r.key, ariaLabel: 'Frames that differ most', sort: { key: 'score', dir: -1 },
      onSelect: (/** @type {any} */ r) => { if (r) ctx.store.set(framePatch(r)); },
    });
    table.setRows(rows);
  }

  /** The panel exists only when the backend says the feature is on. */
  (async () => {
    try {
      const info = await request(base, 'GET', '', null, {});
      if (!disposed && info && info.enabled) host.append(panel);
    } catch { /* off, or an older backend: show nothing */ }
  })();
  const unsub = ctx.store.subscribe(() => reset(), (s) => [s.run, s.runB]);
  return { destroy() { disposed = true; unsub(); reset(); if (table) table.destroy(); panel.remove(); } };
}
