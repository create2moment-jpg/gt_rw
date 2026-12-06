// @ts-check
/**
 * Run Control file browser: pure logic (no DOM) - which fields get a Browse button, paths and breadcrumbs for
 * POSIX and Windows, where the dialog starts, what a checkpoint file name says, and which rows can be picked.
 * The dialog is launcher_browse.js; the backend is launcher_browse.py (/api/x/launcher/browse*, checkpoints).
 */
export { fmtSize, relTime } from './launcher_logic.js';

/**
 * @typedef {Object} BrowseEntry
 * @property {string} name @property {string} path @property {'dir' | 'file' | 'symlink'} kind
 * @property {'dir' | 'file' | 'broken' | null} target_kind @property {number | null} size @property {number | null} mtime
 * @property {boolean} ckpt @property {boolean} ckpt_dir @property {boolean} exec @property {boolean} hidden
 * @property {boolean} escapes @property {string | null} error
 */
/** @typedef {{path: string, label: string, source: string, exists: boolean, scan_depth: number}} BrowseRoot */

/** Param kind -> what the picker chooses ('file' = a file, 'dir' = a folder; 'path' may not exist yet). */
export const BROWSE_KINDS = /** @type {Record<string, 'file' | 'dir'>} */ ({ file: 'file', python: 'file', dir: 'dir', path: 'dir' });

/** @param {string} kind @returns {'file' | 'dir' | null} */
export function browseMode(kind) {
  return BROWSE_KINDS[kind] || null;
}

/** Windows style path (drive letter or UNC)? @param {string} p */
const isWin = (p) => /^[A-Za-z]:([\\/]|$)/.test(p) || p.startsWith('\\\\');

/** An absolute POSIX or Windows path. @param {string} p */
export function isAbs(p) {
  return p.startsWith('/') || isWin(p);
}

/** @param {string} p */
const trimSep = (p) => (p.length > 1 && /[\\/]$/.test(p) && !/^[A-Za-z]:[\\/]$/.test(p) ? p.replace(/[\\/]+$/, '') : p);

/** The folder above a path; null at the top ('/', 'C:\\'). @param {string} p @returns {string | null} */
export function parentOf(p) {
  const s = trimSep(p);
  if (s === '/' || /^[A-Za-z]:[\\/]?$/.test(s)) return null;
  const i = Math.max(s.lastIndexOf('/'), s.lastIndexOf('\\'));
  if (i < 0) return null;
  if (i === 0) return '/';
  if (/^[A-Za-z]:$/.test(s.slice(0, i))) return s.slice(0, i) + s[i];
  return s.slice(0, i);
}

/** @param {string} p */
export function baseName(p) {
  const s = trimSep(p);
  return s.slice(Math.max(s.lastIndexOf('/'), s.lastIndexOf('\\')) + 1);
}

/** @param {string} p @param {string} root case-insensitive on Windows paths */
export function insideRoot(p, root) {
  if (!root) return true;
  const ci = isWin(root);
  const norm = (/** @type {string} */ x) => { const y = trimSep(x).replace(/\\/g, '/'); return ci ? y.toLowerCase() : y; };
  const a = norm(p), b = norm(root);
  return a === b || a.startsWith(b.endsWith('/') ? b : b + '/');
}

/**
 * Breadcrumbs of an absolute path; crumbs above ``rootPath`` are not clickable.
 * @param {string} path @param {string} [rootPath]
 * @returns {{label: string, path: string, clickable: boolean}[]}
 */
export function crumbs(path, rootPath = '') {
  /** @type {{label: string, path: string}[]} */ const out = [];
  const s = trimSep(path);
  const unc = /^\\\\([^\\/]+)[\\/]+([^\\/]+)(.*)$/.exec(s);   // \\server\share\a\b: the share is the top
  if (unc) {
    const top = `\\\\${unc[1]}\\${unc[2]}`;
    const out = [{ label: top, path: top }];
    let acc = top;
    for (const part of unc[3].split(/[\\/]+/).filter(Boolean)) { acc = `${acc}\\${part}`; out.push({ label: part, path: acc }); }
    return out.map((c) => ({ ...c, clickable: insideRoot(c.path, rootPath) }));
  }
  const win = isWin(s);
  const sep = win && s.includes('\\') ? '\\' : '/';
  const parts = s.split(/[\\/]+/).filter((x, i) => x || i === 0);
  let acc = '';
  parts.forEach((part, i) => {
    if (i === 0) {
      if (!part) { acc = '/'; out.push({ label: '/', path: '/' }); return; }   // POSIX root
      acc = win && /^[A-Za-z]:$/.test(part) ? part + sep : part;
      out.push({ label: part, path: acc });
      return;
    }
    acc = acc.endsWith('/') || acc.endsWith('\\') ? acc + part : acc + sep + part;
    out.push({ label: part, path: acc });
  });
  return out.map((c) => ({ ...c, clickable: insideRoot(c.path, rootPath) }));
}

/**
 * Folders to try when the dialog opens, in order (the dialog falls through on 403 / 404).
 * @param {string} value the field's text @param {'file' | 'dir'} mode @param {string} lastDir the folder last picked for this field
 * @param {{path: string, exists?: boolean}[]} roots
 * @param {string} [ws] the workspace folder, to resolve a relative value; without it a relative value is skipped
 */
export function startFolders(value, mode, lastDir, roots, ws = '') {
  /** @type {string[]} */ const out = [];
  const add = (/** @type {string | null | undefined} */ p) => { if (p && isAbs(p) && !out.includes(p)) out.push(p); };
  const v = (value || '').trim();
  const abs = v && !isAbs(v) && ws && !v.startsWith('~') ? `${trimSep(ws)}${ws.includes('\\') ? '\\' : '/'}${v.replace(/^\.?[\\/]+/, '')}` : v;
  if (abs && isAbs(abs)) add(mode === 'file' ? parentOf(abs) : trimSep(abs));
  add(lastDir);
  for (const r of roots) if (r.exists !== false) add(r.path);
  return out;
}

/**
 * What a checkpoint file name says (reference layout "step=1000-min-val_total_loss_epoch=1.023.ckpt", "last.ckpt").
 * @param {string} name @returns {{step?: number, mode?: string, metric?: string, value?: string, last?: boolean, epoch?: number}}
 */
export function ckptInfo(name) {
  if (/^last(-v\d+)?\.ckpt$/i.test(name)) return { last: true };
  const m = /step=(\d+)-(min|max)-([A-Za-z0-9_]+)=([-+\d.eE]+?)\.ckpt$/.exec(name);
  if (m) return { step: Number(m[1]), mode: m[2], metric: m[3], value: m[4] };
  const e = /epoch=(\d+)/.exec(name);
  return e ? { epoch: Number(e[1]) } : {};
}

/** A short text for the info column. @param {BrowseEntry | {name: string}} e */
export function infoText(e) {
  if (/** @type {any} */ (e).escapes) return 'outside the allowed folders';
  const i = ckptInfo(e.name);
  if (i.last) return 'last';
  if (i.step !== undefined) return `step ${i.step} · ${i.metric} ${i.value} (${i.mode})`;
  if (i.epoch !== undefined) return `epoch ${i.epoch}`;
  return '';
}

/** A Python interpreter row (an executable, or a file named python / python3 / python.exe). @param {BrowseEntry} e */
export function isInterpreter(e) {
  return e.kind !== 'dir' && (e.exec || /^python[\d.]*(\.exe)?$/i.test(e.name));
}

/** @param {BrowseEntry} e */
export function entryIcon(e) {
  if (e.kind === 'symlink') return e.target_kind === 'dir' ? '🔗📁' : '🔗';
  if (e.kind === 'dir') return e.ckpt_dir ? '📦' : '📁';
  return e.ckpt ? '💾' : '📄';
}

/** A folder that can be opened (a folder, or a link to a folder that stays inside the allowed folders). @param {BrowseEntry} e */
export function isEnterable(e) {
  return !e.escapes && (e.kind === 'dir' || (e.kind === 'symlink' && e.target_kind === 'dir'));
}

/** Can this row be chosen? File mode: a file (or a link to one) inside the allowed folders; folder mode: a folder.
 * @param {BrowseEntry} e @param {'file' | 'dir'} mode */
export function isPickable(e, mode) {
  if (e.escapes) return false;
  if (mode === 'dir') return isEnterable(e);
  return e.kind === 'file' || (e.kind === 'symlink' && e.target_kind === 'file');
}

/** @template {{name: string}} R @param {R[]} rows @param {string} q @returns {R[]} */
export function filterEntries(rows, q) {
  const s = q.trim().toLowerCase();
  return s ? rows.filter((r) => r.name.toLowerCase().includes(s)) : rows;
}

/** The folder last picked per field (a plain map; the dialog stores it in localStorage).
 * @param {Record<string, string>} mem @param {string} param */
export function lastDirOf(mem, param) {
  return (mem && typeof mem[param] === 'string' && mem[param]) || '';
}

/** @param {Record<string, string>} mem @param {string} param @param {string} dir @returns {Record<string, string>} */
export function withLastDir(mem, param, dir) {
  return dir ? { ...(mem || {}), [param]: dir } : { ...(mem || {}) };
}

/** The folder to remember after a pick. @param {string} picked @param {'file' | 'dir'} mode */
export function dirToRemember(picked, mode) {
  return mode === 'file' ? parentOf(picked) || '' : trimSep(picked);
}
