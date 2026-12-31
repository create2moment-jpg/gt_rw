// @ts-check
/**
 * Storage tab (backend ext/storage.py, features/storage.md): what uses disk space, and a safe way to give it back. The results store (read only, its
 * card is storage_results.js); captures (the run bundles of the workbench; "run" in the code) with a size bar per part,
 * pin / move to trash / restore / slim, the trash with "Empty trash" (explicit confirmation naming count and size), totals, free space and the
 * read-only caches and checkpoint folders. Built with DOM nodes and text nodes only. Pure logic: storage_logic.js; client: storage_api.js.
 */
import { h, clear, isAbortError } from '../../core/util.js';
import { card, empty, errorBox, loading, badge, toast } from '../../components/ui.js';
import { LauncherApi } from './launcher_api.js';
import { StorageApi } from './storage_api.js';
import { mountResultsStore } from './storage_results.js';
import { PARTS, ageText, breakdown, diskView, emptyConfirm, locationRows, rowActions, runRows, scanText, sizeText, slimConfirm, sortRows } from './storage_logic.js';

/** @typedef {import('../registry.js').AppContext} AppContext */

const POLL_MS = 1500;

/** @param {HTMLElement} root @param {AppContext} ctx */
export function mount(root, ctx) {
  const ts = ctx.tabState('storage');
  ts.sortKey = ts.sortKey || 'size';
  ts.desc = ts.desc !== false;
  const api = new StorageApi(ctx.client.base || '');
  /** @type {any} */ let doc = null;
  /** @type {any} */ let failure = null;
  /** @type {ReturnType<typeof setTimeout> | null} */ let timer = null;
  /** @type {AbortController | null} */ let ctl = null;
  let disposed = false;
  const launcher = new LauncherApi(ctx.client.base || '');
  /** @type {{items: any[], count: number, bytes: number} | null} results of nights in their own trash; null = not known here */ let nights = null;

  const top = h('div', null), resultsHost = h('div', null), body = h('div', null);        // the card in the middle keeps its state when the rest is drawn again
  const dialog = /** @type {HTMLDialogElement} */ (h('dialog', { class: 'st-dialog', 'aria-label': 'Confirm' }));
  root.append(h('div', { class: 'tab st-tab' }, h('div', { class: 'tab-body tab-scroll' }, h('div', { class: 'st-main' }, top, resultsHost, body), dialog)));

  const stopTimer = () => { if (timer) { clearTimeout(timer); timer = null; } };
  const results = mountResultsStore(resultsHost, { ctx, scan: () => (doc && doc.inventory && doc.inventory.results_store) || null, rescan: () => { startScan(); } });
  /** @param {any} e */
  const msg = (e) => (e instanceof Error ? e.message : String(e));
  const refreshOthers = () => { if (ctx.bus && ctx.bus.emit) ctx.bus.emit('runs-refresh', {}); };

  /** A modal confirmation. @param {string} title @param {string} text @param {string} okLabel @param {() => Promise<void>} onOk */
  function confirmDialog(title, text, okLabel, onOk) {
    const ok = /** @type {HTMLButtonElement} */ (h('button', { class: 'btn rs-danger', type: 'button' }, okLabel));
    ok.onclick = async () => { ok.disabled = true; try { await onOk(); } finally { dialog.close(); } };
    clear(dialog).append(h('h3', null, title), h('p', { role: 'alert' }, text),
      h('div', { class: 'st-row' }, h('button', { class: 'btn', type: 'button', onclick: () => dialog.close() }, 'Cancel'), ok));
    if (typeof dialog.showModal === 'function') dialog.showModal(); else dialog.setAttribute('open', '');
  }

  /** @param {() => Promise<any>} fn @param {string} done */
  async function act(fn, done) {
    try {
      await fn();
      if (done) toast(done);
      refreshOthers();
    } catch (e) {
      toast(msg(e), 'error');
    }
    await load();
  }

  /** @param {any} r a runRows() row @param {boolean} [force] */
  async function slim(r, force = false) {
    let prev;
    try { prev = await api.slimPreview(r.id); } catch (e) { toast(msg(e), 'error'); return; }
    const c = slimConfirm(r.id, prev);
    if (!c.ok) { toast('Nothing to remove from this capture.', 'warn'); return; }
    confirmDialog('Slim this capture?', c.text, `Slim, free ${sizeText(prev.bytes)}`, () => act(() => api.slim(r.id, c.token, force), `${r.id} slimmed`));
  }

  async function emptyTrash() {
    let p;
    try { p = await api.emptyPreview(null); } catch (e) { toast(msg(e), 'error'); return; }
    const c = emptyConfirm(p);
    if (!c.ok) { toast(c.text, p && p.count ? 'warn' : 'info'); return; }
    confirmDialog('Empty the trash?', c.text, `Delete ${p.count} for good`, () => act(() => api.empty(c.token, c.ids), 'Trash emptied'));
  }

  /** A run that looks live: only after an explicit warning. @param {any} r @param {boolean} [doSlim] */
  function forceAct(r, doSlim = false) {
    const warn = `${r.id} looks like a capture that is still writing (${r.protected.join('; ')}). Only continue if you know that capture has stopped; removing a running capture breaks it.`;
    if (doSlim) { confirmDialog('Force: slim this capture?', warn, 'Continue to the slim confirmation', async () => { setTimeout(() => { slim(r, true); }, 0); }); return; }   // next tick: confirmDialog's finally closes this dialog first
    confirmDialog('Force: move to the trash?', warn, 'Move to trash anyway', () => act(() => api.trash(r.id, true), `${r.id} moved to the trash`));
  }

  /** @param {any} r */
  const barOf = (r) => {
    const segs = breakdown(r.parts);
    return h('div', { class: 'st-bar', role: 'img', 'aria-label': segs.map((s) => `${s.label} ${sizeText(s.bytes)}`).join(', ') || 'not measured' },
      segs.map((s) => h('span', { class: `st-seg st-seg-${s.id}`, style: `width:${s.pct.toFixed(2)}%`, title: `${s.label}: ${sizeText(s.bytes)}` })));
  };

  const runsCard = () => {
    const rows = sortRows(runRows(doc), ts.sortKey, ts.desc);
    const sel = /** @type {HTMLSelectElement} */ (h('select', { class: 'input', 'aria-label': 'sort captures', onchange: () => { ts.sortKey = sel.value; draw(); } },
      [['size', 'size'], ['created', 'created'], ['opened', 'last opened'], ['name', 'name']].map(([v, l]) => h('option', { value: v, selected: v === ts.sortKey }, l))));
    const dir = h('button', { class: 'btn btn-sm', type: 'button', title: 'reverse the order', onclick: () => { ts.desc = !ts.desc; draw(); } }, ts.desc ? 'descending' : 'ascending');
    const legendRow = h('div', { class: 'st-legend' }, PARTS.map((p) => h('span', { class: 'st-legend-item', title: p.title }, h('span', { class: `st-swatch st-seg-${p.id}` }), p.label)));
    const list = h('div', { class: 'st-runs' });
    if (!rows.length) list.append(empty('No captures measured yet.', 'Press "Scan now" to measure their folder.'));
    for (const r of rows) {
      const a = rowActions(r);
      list.append(h('div', { class: 'st-run', 'data-run': r.id },
        h('div', { class: 'st-run-head' }, h('b', { class: 'mono' }, r.id), ' ', h('span', { class: 'st-size' }, r.measured ? sizeText(r.bytes) : 'not measured'),
          r.pinned ? badge('pinned', 'tp') : null, r.slimmed ? badge('slimmed', 'neutral', `removed ${(r.slimmed.removed || []).join(', ')}`) : null,
          r.protected.filter((/** @type {string} */ w) => w !== 'pinned').map((/** @type {string} */ w) => badge(w, 'warn'))),
        barOf(r),
        h('div', { class: 'hint st-meta' }, `created ${ageText(r.created)} · opened ${r.lastOpened ? ageText(r.lastOpened) : 'not recorded'} · ${r.level || '?'} · ${r.frames ?? '?'} frames, ${r.sequences ?? '?'} sequences · checkpoint ${r.checkpoint || '—'}${r.config ? ` · ${r.config}` : ''}`),
        h('div', { class: 'st-actions' },
          h('button', { class: 'btn btn-sm', type: 'button', onclick: () => { act(() => api.pin(r.id, !r.pinned), r.pinned ? `${r.id} unpinned` : `${r.id} pinned`); } }, r.pinned ? 'Unpin' : 'Pin'),
          h('button', { class: 'btn btn-sm', type: 'button', disabled: !a.trash, title: a.why || 'Move to the trash (restorable until the trash is emptied)', onclick: () => { act(() => api.trash(r.id), `${r.id} moved to the trash`); } }, 'Move to trash'),
          a.force ? h('button', { class: 'btn btn-sm rs-danger', type: 'button', title: 'The capture looks live. Only if you know that it has stopped.', onclick: () => { forceAct(r); } }, 'Force trash…') : null,
          a.force && r.saves ? h('button', { class: 'btn btn-sm rs-danger', type: 'button', title: 'The capture looks live. Only if you know that it has stopped.', onclick: () => { forceAct(r, true); } }, 'Force slim…') : null,
          h('button', { class: 'btn btn-sm', type: 'button', disabled: !a.slim, title: a.why || (r.saves ? `Remove tensors and camera images, keep detections and GT: frees ${sizeText(r.saves)}` : 'Nothing to slim'), onclick: () => { slim(r); } }, r.saves ? `Slim (frees ${sizeText(r.saves)})` : 'Slim'))));
    }
    return card('Captures', [h('p', { class: 'hint' }, 'Deep recordings of one model on a few sequences, made with this tool: boxes, and what happened inside the model.'), h('div', { class: 'st-sortrow' }, 'Sort by ', sel, ' ', dir), legendRow, list], { subtitle: `${rows.length} capture${rows.length === 1 ? '' : 's'}` });
  };

  const checkpointCard = () => {
    const inv = doc && doc.inventory;
    const cps = inv ? inv.by_checkpoint || [] : [];
    return card('By checkpoint', cps.length ? h('div', null, cps.map((/** @type {any} */ c) => h('div', { class: 'st-cp' }, h('span', { class: 'mono' }, c.checkpoint), ` ${sizeText(c.bytes)} in ${c.runs} capture${c.runs === 1 ? '' : 's'}`))) : empty('No captures.'),
      { subtitle: 'which checkpoint the captures came from' });
  };

  const trashCard = () => {
    const t = (doc && doc.trash) || { items: [], count: 0, bytes: 0 };
    const list = h('div', { class: 'st-trash' });
    if (!t.items.length) list.append(empty('The trash is empty.'));
    for (const i of t.items) {
      list.append(h('div', { class: 'st-trash-row' }, h('b', { class: 'mono' }, i.run_id), ` ${sizeText(i.bytes)} · trashed ${ageText(i.trashed)} `,
        h('button', { class: 'btn btn-sm', type: 'button', onclick: () => { act(() => api.restore(i.trash_id), `${i.run_id} restored`); } }, 'Restore')));
    }
    return card('Trash', [list, h('div', { class: 'hint' }, 'A trashed capture is not listed by the other tabs. Emptying the trash deletes it permanently.')],
      { subtitle: `${t.count} item(s), ${sizeText(t.bytes)}`, actions: [h('button', { class: 'btn btn-sm rs-danger', type: 'button', disabled: !t.count, onclick: () => { emptyTrash(); } }, 'Empty trash…')] });
  };

  /** Results of nights lie beside their results folder, so they have a trash of their own; the card is there only when something is in it. */
  const nightTrashCard = () => {
    const t = nights;
    if (!t || !t.count) return null;
    const list = h('div', { class: 'st-trash' }, t.items.map((i) => h('div', { class: 'st-trash-row', title: i.folder }, h('b', { class: 'mono' }, i.folder.split(/[\\/]/).pop()), ` ${sizeText(i.bytes)} · trashed ${ageText(i.trashed)} `,
      h('button', { class: 'btn btn-sm', type: 'button', onclick: () => { act(async () => { await launcher.nightRestore(i.run, i.trash_id); await loadNights(); }, 'Results restored'); } }, 'Restore'))));
    return card('Trash: results of nights', [list, h('div', { class: 'hint' }, 'The boxes and scores of these overnight runs. Emptying deletes them for good: getting them back means a new GPU run.')],
      { subtitle: `${t.count} item(s), ${sizeText(t.bytes)}`, actions: [h('button', { class: 'btn btn-sm rs-danger', type: 'button', onclick: () => { emptyNights(); } }, 'Delete for good…')] });
  };

  async function emptyNights() {
    let p;
    try { p = await launcher.nightTrashEmpty(); } catch (e) { toast(msg(e), 'error'); return; }
    if (!p.count) { nights = p; draw(); return; }
    if (!p.complete) { toast('The size could not be measured completely: nothing can be deleted now.', 'warn'); return; }
    const names = p.items.map((/** @type {any} */ i) => i.folder.split(/[\\/]/).pop()).join(', ');
    confirmDialog('Delete these results for good?', `Permanently delete the results of ${p.count} overnight run${p.count === 1 ? '' : 's'} (${sizeText(p.bytes)}): ${names}? This cannot be undone.`, `Delete ${p.count} for good`,
      () => act(async () => { const r = await launcher.nightTrashEmpty(p.token); await loadNights(); if (r.failed.length) throw new Error(`Not deleted: ${r.failed.join('; ')}`); }, 'Results deleted'));
  }

  const locationsCard = () => {
    const rows = locationRows(doc && doc.inventory);
    const list = h('div', { class: 'st-locs' });
    if (!rows.length) list.append(empty('Nothing measured yet.'));
    for (const r of rows) {
      list.append(h('div', { class: 'st-loc' }, h('b', null, `${r.kind}: ${r.name}`), ` ${sizeText(r.bytes)}${r.partial ? ' (partial)' : ''} `, h('span', { class: 'mono st-path' }, r.path), h('div', { class: 'hint' }, r.what),
        r.clear ? h('button', { class: 'btn btn-sm', type: 'button', title: 'Regenerable: recomputed on demand', onclick: () => { act(() => api.clearCache(r.clear), 'Cache cleared'); } }, 'Clear cache') : null));
    }
    return card('Caches and checkpoints', [list, h('div', { class: 'hint' }, 'Listed for information. Checkpoints and Model Forensic downloads are never deleted here; only the data cache named "Clear cache" can be cleared (it is recomputed on demand).')],
      { subtitle: 'read-only locations' });
  };

  const headCard = () => {
    const inv = doc && doc.inventory;
    const d = diskView(doc);
    const scan = doc && doc.scan;
    const running = scan && scan.state === 'running';
    const parts = inv ? inv.totals.parts : {};
    return card('Storage', [
      h('div', { class: d.low ? 'st-status st-low' : 'st-status', role: 'status' }, d.text, d.low ? ` — ${d.warn}` : ''),
      inv ? h('div', null, `${inv.totals.runs} capture${inv.totals.runs === 1 ? '' : 's'} use ${sizeText(inv.totals.bytes)}`, inv.totals.unmeasured ? ` (${inv.totals.unmeasured} not measured)` : '') : null,
      inv ? h('div', { class: 'st-legend' }, PARTS.filter((p) => parts[p.id]).map((p) => h('span', { class: 'st-legend-item', title: p.title }, h('span', { class: `st-swatch st-seg-${p.id}` }), `${p.label} ${sizeText(parts[p.id])}`))) : null,
      h('div', { class: 'hint' }, scanText(scan, inv)),
      h('div', null, h('button', { class: 'btn btn-sm btn-primary', type: 'button', disabled: !!running, onclick: () => { startScan(); } }, running ? 'Scanning…' : 'Scan now')),
    ], { kind: 'measured', subtitle: 'sizes are measured by a background scan, never while you wait' });
  };

  function draw() {
    clear(top);
    clear(body);
    results.update();
    if (failure) { body.append(errorBox(failure, () => { load(); })); return; }
    if (!doc) { body.append(loading('Reading the storage inventory')); return; }
    top.append(headCard());
    body.append(runsCard(), checkpointCard(), trashCard(), ...[nightTrashCard()].filter((c) => !!c), locationsCard());
  }

  function follow() {
    stopTimer();
    if (disposed || !doc || !doc.scan || doc.scan.state !== 'running') return;
    timer = setTimeout(() => { load(); }, ts.pollMs || POLL_MS);
  }

  async function load() {
    if (ctl) ctl.abort();
    ctl = new AbortController();
    try {
      doc = await api.inventory(ctl.signal);
      failure = null;
    } catch (e) {
      if (isAbortError(e) || disposed) return;
      failure = e;
    }
    if (disposed) return;
    draw();
    follow();
  }

  /** Apart from load(): the folders are measured now, which takes its time on a slow disk. */
  async function loadNights() {
    const got = await launcher.nightTrashList().catch(() => null);      // refused, or an older server: no card
    if (disposed) return;
    nights = got;
    if (doc && !dialog.open) draw();
  }

  async function startScan() {
    try { await api.scan(); } catch (e) { toast(msg(e), 'error'); }
    await load();
  }

  void loadNights();
  (async () => {
    await load();
    if (!disposed && !failure && doc && doc.scan && doc.scan.state === 'idle') startScan();     // the first visit measures once
  })();

  return {
    unmount() {
      disposed = true;
      stopTimer();
      if (ctl) ctl.abort();
      results.destroy();
      clear(root);
    },
  };
}
