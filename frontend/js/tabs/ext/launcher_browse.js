// @ts-check
/**
 * Run Control file browser dialog (owner request 2026-12-06: "a file explorer view for the checkpoint selection so
 * that I can pick the checkpoint fast"). Opened by the Browse… button of a checkpoint / Python / folder field.
 * Left: Newest checkpoints, the current value's folder and the allowed roots. Right: breadcrumb + a DataTable of the
 * folder (sort by a header, type to filter). Keyboard: Up/Down/Home/End/PageUp/PageDown move, Enter opens a folder or
 * picks a file, Backspace goes up, typing filters, Esc clears the filter and then closes. Logic: launcher_browse_logic.js.
 */
import { h, clear } from '../../core/util.js';
import { DataTable } from '../../components/DataTable.js';
import {
  baseName, browseMode, crumbs, dirToRemember, entryIcon, fmtSize, infoText, isEnterable, isInterpreter, isPickable, lastDirOf, relTime,
  startFolders, withLastDir,
} from './launcher_browse_logic.js';

/** @typedef {import('../registry.js').AppContext} AppContext */
/** @typedef {import('./launcher_browse_logic.js').BrowseEntry} BrowseEntry */
/** @typedef {import('./launcher_browse_logic.js').BrowseRoot} BrowseRoot */
/** @typedef {import('./launcher_api.js').LauncherApi} LauncherApi */

const BROWSE_MEMORY = 'gtwb.launcher.browseDir';   // the folder last picked per field (this browser)
const PAGE = 1000;
const POLL_MS = 700;
/** @returns {Record<string, string>} */
const memory = () => {
  try { const m = JSON.parse(localStorage.getItem(BROWSE_MEMORY) || '{}'); return m && typeof m === 'object' ? m : {}; } catch { return {}; }
};
/** @param {Record<string, string>} m */
const saveMemory = (m) => { try { localStorage.setItem(BROWSE_MEMORY, JSON.stringify(m)); } catch { /* private window: no memory */ } };

/**
 * @param {{api: LauncherApi, ctx: AppContext, param: any, value: string, onPick: (path: string) => void}} o
 * @returns {() => void} closes the dialog (the tab calls it when it is unmounted)
 */
export function openBrowser(o) {
  /** @type {() => void} */ let closeNow = () => {};
  const { api, ctx, param, onPick } = o;
  const mode = browseMode(param.kind) || 'file';
  const wantsNewest = param.kind === 'file' && !param.browse;   // a checkpoint field (not the Python interpreter, not a recording)
  const dlg = /** @type {HTMLDialogElement} */ (h('dialog', { class: 'lc-dialog lc-browse', 'aria-label': `Choose ${param.label}` }));
  if (typeof dlg.showModal !== 'function') return closeNow;
  const what = String(param.label || param.name).replace(/\s*\(.*\)\s*$/, '');   // "Local data root (empty = ...)" -> "Local data root"
  const title = h('h3', null, `Choose ${what}`);
  const crumbHost = h('div', { class: 'lcb-crumbs', 'aria-label': 'Folder' });
  const note = h('div', { class: 'lcb-note', role: 'status' });
  const tableHost = h('div', { class: 'lcb-table' });
  const rootsHost = h('div', { class: 'lcb-roots', role: 'list' });
  const moreBtn = /** @type {HTMLButtonElement} */ (h('button', { type: 'button', class: 'btn btn-sm', hidden: true }, 'Load more'));
  const hiddenBox = /** @type {HTMLInputElement} */ (h('input', { type: 'checkbox', checked: param.kind === 'python' }));   // an interpreter is often in a hidden .venv
  const onlyBox = /** @type {HTMLInputElement} */ (h('input', { type: 'checkbox', checked: true }));
  const chooseBtn = /** @type {HTMLButtonElement} */ (h('button', { type: 'button', class: 'btn btn-primary', disabled: true }, mode === 'dir' ? 'Use this folder' : 'Choose'));
  const cancelBtn = h('button', { type: 'button', class: 'btn' }, 'Cancel');
  const rescanBtn = /** @type {HTMLButtonElement} */ (h('button', { type: 'button', class: 'btn btn-sm', hidden: true, title: 'Search the folders again' }, 'Rescan'));
  const toggles = h('div', { class: 'lcb-toggles' },
    h('label', { class: 'lc-check' }, hiddenBox, ' hidden files'),
    wantsNewest ? h('label', { class: 'lc-check', title: 'show only checkpoint files (and folders)' }, onlyBox, ' only checkpoints') : null);
  dlg.append(title,
    h('div', { class: 'lcb-head' }, crumbHost, toggles),
    h('div', { class: 'lcb-body' }, rootsHost, h('div', { class: 'lcb-main' }, tableHost, note)),
    h('div', { class: 'lcb-foot' }, moreBtn, rescanBtn, h('span', { class: 'spacer' }), cancelBtn, chooseBtn));
  document.body.appendChild(dlg);

  /** @type {{allowed?: boolean, reason?: string, roots: BrowseRoot[], sep?: string, home?: string, workspace?: string} | null} */ let rootsInfo = null;
  /** @type {'folder' | 'newest'} */ let view = 'folder';
  let cwd = '';
  /** @type {string | null} */ let parent = null;
  let rootPath = '';
  /** @type {BrowseEntry[]} */ let rows = [];
  let total = 0;
  let nextOffset = 0;
  /** @type {any} */ let selected = null;
  /** @type {DataTable<any> | null} */ let dt = null;
  let seq = 0;   // only the newest request's answer is used
  /** @type {ReturnType<typeof setTimeout> | null} */ let pollTimer = null;
  let closed = false;

  const stopPoll = () => { if (pollTimer) { clearTimeout(pollTimer); pollTimer = null; } };
  const setNote = (/** @type {string} */ text, bad = false) => { note.textContent = text; note.classList.toggle('bad', bad); };

  /** @param {string} path */
  const finish = (path) => {
    saveMemory(withLastDir(memory(), param.name, dirToRemember(path, mode)));
    dlg.close();
    onPick(path);
  };

  const updateChoose = () => {
    if (mode === 'dir') { chooseBtn.disabled = view !== 'folder' || !cwd; return; }
    chooseBtn.disabled = !(selected && (view === 'newest' || isPickable(selected, 'file')));
  };

  /** @param {any} r */
  const activate = (r) => {
    if (view === 'newest') { finish(r.path); return; }
    if (isEnterable(r)) { load(r.path); return; }
    if (isPickable(r, mode)) finish(r.path);
  };

  /** @param {'folder' | 'newest'} v */
  const buildTable = (v) => {
    if (dt) dt.destroy();
    clear(tableHost);
    selected = null;
    const folder = v === 'folder';
    const interp = param.kind === 'python';   // interpreters (executables named python*) are listed after the folders and highlighted
    /** @type {any[]} */ const cols = folder ? [
      { key: 'name', label: 'Name', width: 'minmax(160px, 2fr)', value: (/** @type {BrowseEntry} */ r) => (isEnterable(r) ? '0' : (interp && isInterpreter(r) ? '1' : '2')) + r.name.toLowerCase(),
        render: (/** @type {BrowseEntry} */ r) => h('span', { class: 'lcb-name', title: r.error || r.path }, h('span', { class: 'lcb-icon', 'aria-hidden': 'true' }, entryIcon(r)), r.name) },
      { key: 'mtime', label: 'Modified', width: 110, align: 'right', value: (/** @type {BrowseEntry} */ r) => r.mtime ?? 0, format: (/** @type {any} */ x) => relTime(x, Date.now() / 1000) },
      { key: 'size', label: 'Size', width: 80, align: 'right', value: (/** @type {BrowseEntry} */ r) => r.size ?? -1, format: (/** @type {any} */ x) => (x < 0 ? '' : fmtSize(x)) },
      { key: 'info', label: interp ? 'Kind' : 'Checkpoint', width: 'minmax(120px, 1.4fr)', sortable: false, value: (/** @type {BrowseEntry} */ r) => (interp && isInterpreter(r) ? 'interpreter' : infoText(r)) },
    ] : [
      { key: 'name', label: 'Checkpoint', width: 'minmax(160px, 2fr)', value: (/** @type {any} */ r) => r.name.toLowerCase(),
        render: (/** @type {any} */ r) => h('span', { class: 'lcb-name', title: r.path }, h('span', { class: 'lcb-icon', 'aria-hidden': 'true' }, r.link ? '🔗' : '💾'), r.name) },
      { key: 'experiment', label: 'Run', width: 'minmax(100px, 1fr)', value: (/** @type {any} */ r) => r.experiment.toLowerCase(), render: (/** @type {any} */ r) => h('span', { title: r.dir }, r.experiment) },
      { key: 'info', label: 'Step / metric', width: 'minmax(120px, 1.3fr)', sortable: false, value: (/** @type {any} */ r) => infoText(r) },
      { key: 'mtime', label: 'Modified', width: 100, align: 'right', value: (/** @type {any} */ r) => r.mtime, format: (/** @type {any} */ x) => relTime(x, Date.now() / 1000) },
      { key: 'size', label: 'Size', width: 76, align: 'right', value: (/** @type {any} */ r) => r.size, format: (/** @type {any} */ x) => fmtSize(x) },
    ];
    dt = new DataTable(tableHost, {
      columns: cols, rowHeight: 26, getId: (/** @type {any} */ r) => r.path, searchable: true, ariaLabel: folder ? 'Folder contents' : 'Newest checkpoints',
      searchPlaceholder: 'type to filter…', sort: interp ? { key: 'name', dir: 1 } : { key: 'mtime', dir: -1 },
      emptyText: folder ? 'This folder is empty' : 'No checkpoints found yet',
      filter: (/** @type {any} */ r, /** @type {string} */ q) => `${r.name} ${r.experiment || ''}`.toLowerCase().includes(q.toLowerCase()),
      rowClass: (/** @type {any} */ r) => (folder ? `${r.ckpt || r.ckpt_dir ? 'ckpt' : ''} ${r.escapes ? 'escapes' : ''} ${!isEnterable(r) && !isPickable(r, mode) ? 'dim' : ''} ${interp && isInterpreter(r) ? 'interp' : ''}` : 'ckpt'),
      onSelect: (/** @type {any} */ r) => { selected = r; updateChoose(); },
      onActivate: activate,
    });
    const table = dt;
    table.search.addEventListener('keydown', (e) => {   // Enter in the filter: open / pick the selected (else the first) row
      if (e.key !== 'Enter') return;
      e.preventDefault();
      e.stopPropagation();
      table.setQuery(table.search.value.trim());   // the filter is debounced: apply what is typed before reading the rows
      const r = table.view.find((x) => x.path === (selected && selected.path)) || table.view[0];
      if (r) activate(r);
    });
  };

  /** Select the first row (or ``pathToSelect``) and focus the list so the arrow keys work at once. @param {string} [pathToSelect] */
  const focusList = (pathToSelect) => {
    if (!dt) return;
    const r = dt.view.find((x) => x.path === pathToSelect) || dt.view[0];
    if (r) { dt.setSelected(r.path); selected = r; }
    updateChoose();
    dt.body.focus();
  };

  const paintCrumbs = () => {
    clear(crumbHost);
    if (view === 'newest') { crumbHost.append(h('strong', null, 'Newest checkpoints')); return; }
    for (const c of crumbs(cwd, rootPath)) {
      crumbHost.append(c.clickable
        ? h('button', { type: 'button', class: 'lcb-crumb', onclick: () => load(c.path) }, c.label)
        : h('span', { class: 'lcb-crumb off' }, c.label), h('span', { class: 'lcb-sep', 'aria-hidden': 'true' }, '›'));
    }
    crumbHost.lastChild?.remove();
  };

  const paintFoot = () => {
    moreBtn.hidden = !(view === 'folder' && rows.length < total);
    rescanBtn.hidden = view !== 'newest';
    updateChoose();
  };

  /**
   * Show a folder. Resolves true when it opened, false on an error (shown), 'stale' when a newer request replaced it.
   * @param {string} path @param {{selectPath?: string, keepError?: boolean, more?: boolean}} [opt]
   */
  const load = async (path, opt = {}) => {
    stopPoll();
    const my = ++seq;
    if (!opt.more) setNote('loading…');
    /** @type {any} */ let res;
    try {
      res = await api.browse(path, { sort: 'mtime', dir: 'desc', only: param.browse ? String(param.browse) : wantsNewest && onlyBox.checked ? 'ckpt' : '', hidden: hiddenBox.checked, offset: opt.more ? nextOffset : 0, limit: PAGE });
    } catch (err) {
      if (my !== seq || closed) return 'stale';
      setNote(/** @type {any} */ (err).message || String(err), true);
      return false;
    }
    if (my !== seq || closed) return 'stale';
    if (view !== 'folder' || !opt.more) { view = 'folder'; buildTable('folder'); }
    cwd = res.path;
    parent = res.parent;
    rootPath = res.root || '';
    rows = opt.more ? [...rows, ...res.entries] : res.entries;
    total = res.total;
    nextOffset = res.offset + res.entries.length;
    if (dt) dt.setRows(rows);
    paintCrumbs();
    paintFoot();
    paintRoots();
    const bits = [`${rows.length}${total > rows.length ? ` of ${total}` : ''} item(s)`];
    if (res.hidden_count) bits.push(`${res.hidden_count} hidden`);
    if (res.scan_capped) bits.push('very large folder: only the first entries are listed');
    setNote(bits.join(' · '));
    if (!opt.more) focusList(opt.selectPath);
    return true;
  };

  /** @param {boolean} [refresh] */
  const loadNewest = async (refresh = false) => {
    stopPoll();
    const my = ++seq;
    if (view !== 'newest') { view = 'newest'; cwd = ''; buildTable('newest'); paintCrumbs(); paintFoot(); paintRoots(); setNote('searching the checkpoint folders…'); }
    /** @type {any} */ let res;
    try {
      res = await api.checkpoints(refresh);
    } catch (err) {
      if (my !== seq || closed) return;
      setNote(/** @type {any} */ (err).message || String(err), true);
      return;
    }
    if (my !== seq || closed || view !== 'newest') return;
    if (res.state === 'unavailable') { setNote(res.reason || 'the file browser is not available here', true); return; }
    const first = !dt || dt.rows.length === 0;
    if (dt && (res.items.length || res.state !== 'scanning')) dt.setRows(res.items);
    if (first && dt && res.items.length) focusList();
    if (res.state === 'scanning') {
      setNote(res.items.length ? `${res.items.length} found, searching on…` : 'searching the checkpoint folders…');
      pollTimer = setTimeout(() => { if (!closed) loadNewest(false); }, POLL_MS);
      return;
    }
    if (res.state === 'error') { setNote(`search failed: ${res.error}`, true); rescanBtn.disabled = false; return; }
    const bits = [`${res.items.length}${res.total_found > res.items.length ? ` newest of ${res.total_found}` : ''} checkpoint(s) in ${res.dirs_scanned} folders`];
    if (res.partial) bits.push(`partial: ${res.why_partial}; add your experiments folder in Settings > Model configs`);
    if ((res.roots || []).length === 0) bits.push('no folders to search yet');
    setNote(bits.join(' · '), !!res.partial);
    rescanBtn.disabled = false;
    updateChoose();
  };

  const paintRoots = () => {
    clear(rootsHost);
    const item = (/** @type {string} */ text, /** @type {string} */ sub, /** @type {boolean} */ on, /** @type {() => void} */ fn, /** @type {string} */ tip) =>
      h('button', { type: 'button', class: `lcb-root ${on ? 'on' : ''}`, role: 'listitem', title: tip, onclick: fn }, h('span', { class: 'lcb-root-t' }, text), sub ? h('span', { class: 'lcb-root-s' }, sub) : null);
    if (wantsNewest && mode === 'file') rootsHost.append(item('Newest checkpoints', 'across all folders', view === 'newest', () => loadNewest(false), 'the most recent checkpoint files, searched in the background'));
    const info = rootsInfo;
    if (!info) return;
    const cur = startFolders((o.value || '').trim(), mode, '', [], info.workspace || '')[0];
    if (cur) rootsHost.append(item('Folder of the current value', baseName(cur), view === 'folder' && cwd === cur, () => load(cur, { selectPath: (o.value || '').trim() }), cur));
    const known = info.roots.filter((r) => r.exists);
    for (const r of known) rootsHost.append(item(r.label, r.source.replace(/^env\.local\.sh:/, 'env.local.sh ').replace(/^recent:/, 'recent '), view === 'folder' && cwd === r.path, () => load(r.path), r.path));
  };

  /** @param {string[]} cands @param {string} [selectPath] */
  const openFirst = async (cands, selectPath) => {
    for (const c of cands) {
      const r = await load(c, { selectPath });
      if (r === true || r === 'stale') return true;   // opened, or the user went elsewhere meanwhile: stop trying
    }
    return false;
  };

  const goUp = () => { if (view === 'folder' && parent) load(parent, { selectPath: cwd }); };

  // ------------------------------------------------------------------ events
  closeNow = () => { if (dlg.open) dlg.close(); else dlg.remove(); };
  cancelBtn.onclick = () => dlg.close();
  chooseBtn.onclick = () => {
    if (mode === 'dir') { if (cwd) finish(cwd); return; }
    if (selected) finish(selected.path);
  };
  moreBtn.onclick = () => { if (cwd) load(cwd, { more: true }); };
  rootsHost.addEventListener('keydown', (e) => {   // Up / Down walk the quick list
    if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
    const items = /** @type {HTMLElement[]} */ ([...rootsHost.querySelectorAll('button')]);
    const i = items.indexOf(/** @type {HTMLElement} */ (document.activeElement));
    const n = items[Math.max(0, Math.min(items.length - 1, i + (e.key === 'ArrowDown' ? 1 : -1)))];
    if (n) { e.preventDefault(); n.focus(); }
  });
  rescanBtn.onclick = () => { rescanBtn.disabled = true; loadNewest(true); };
  hiddenBox.onchange = () => { if (view === 'folder' && cwd) load(cwd, { selectPath: selected && selected.path }); };
  onlyBox.onchange = hiddenBox.onchange;
  dlg.addEventListener('close', () => { closed = true; stopPoll(); if (dt) dt.destroy(); dlg.remove(); });
  dlg.addEventListener('keydown', (e) => {
    const t = /** @type {HTMLElement} */ (e.target);
    const typing = t instanceof HTMLInputElement && t.type !== 'checkbox';
    if (e.key === 'Escape' && dt && dt.search.value) {   // first Esc clears the filter, the next one closes
      e.preventDefault(); e.stopPropagation();
      dt.setQuery('');
      dt.body.focus();
      return;
    }
    if (e.key === 'Backspace' && !e.ctrlKey && !e.altKey && !e.metaKey && (!typing || !(/** @type {HTMLInputElement} */ (t)).value)) {
      e.preventDefault();
      goUp();
      return;
    }
    if (dt && t === dt.body && e.key.length === 1 && !e.ctrlKey && !e.metaKey && !e.altKey && e.key !== ' ') {   // type to filter
      dt.search.focus();
    }
  }, true);
  // a modal swallows the keys: the workbench's own shortcuts (digits switch tabs, Space plays) must not fire behind it
  dlg.addEventListener('keydown', (e) => e.stopPropagation());

  // ------------------------------------------------------------------ start
  dlg.showModal();
  if (ctx.client && ctx.client.mode === 'mock') {
    setNote('The file browser needs the workbench backend: mock mode has no file system.', true);
    return closeNow;
  }
  (async () => {
    setNote('loading…');
    try {
      rootsInfo = /** @type {any} */ (await api.browseRoots());
    } catch (err) {
      setNote(/** @type {any} */ (err).message || String(err), true);
      return;
    }
    if (closed || !rootsInfo) return;
    if (!rootsInfo.allowed) { setNote(rootsInfo.reason || 'the file browser is not available here', true); return; }
    paintRoots();
    const value = (o.value || '').trim();
    const ws = rootsInfo.workspace || '';
    const cands = startFolders(value, mode, lastDirOf(memory(), param.name), rootsInfo.roots, ws);
    const valueDir = startFolders(value, mode, '', [], ws)[0];
    if (wantsNewest && !valueDir) { await loadNewest(false); return; }
    const opened = await openFirst(cands, value || undefined);
    if (!opened && !closed) { setNote('Choose a folder on the left.'); }
  })();
  return closeNow;
}
