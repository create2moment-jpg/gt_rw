// @ts-check
/**
 * Pure logic of the Storage tab (storage.js, features/storage.md): sizes and ages as text, the part breakdown of a run, sorting, what a button may
 * do, and the exact wording and tokens of the two irreversible confirmations (empty trash, slim). The backend repeats every rule; nothing here decides alone.
 */

/** Parts of a bundle in the order they are drawn, with the colour class suffix and what they hold. */
export const PARTS = [
  { id: 'tensors', label: 'tensors', title: 'Per-frame model tensors (query scores, boxes, attention, ...)' },
  { id: 'sensor_points', label: 'sensor points', title: 'Lidar / radar point clouds stored in the tensor blobs (estimated from a sample of the tensor indexes)' },
  { id: 'patches', label: 'patches', title: 'Feature patches stored in the tensor blobs (estimated)' },
  { id: 'images', label: 'camera images', title: 'Camera images of the frames' },
  { id: 'frames', label: 'frames', title: 'Frame JSON: detections, GT, camera calibration' },
  { id: 'manifest', label: 'manifest', title: 'manifest.json: run description, profile, sequences' },
  { id: 'recorder', label: 'recorder', title: 'Flight recorder events and progress files' },
  { id: 'other', label: 'other', title: 'Everything else in the run folder' },
];

/** Never removed by "slim": detections, GT, metrics inputs, manifest. */
export const SLIM_PARTS = ['tensors', 'sensor_points', 'patches', 'images'];

/** @param {any} n bytes */
export function sizeText(n) {
  const v = Number(n);
  if (n === null || n === undefined || !Number.isFinite(v) || v < 0) return '—';
  const u = ['B', 'KB', 'MB', 'GB', 'TB'];
  let i = 0;
  let x = v;
  while (x >= 1000 && i < u.length - 1) { x /= 1000; i++; }
  return `${i === 0 ? x : x >= 100 ? x.toFixed(0) : x.toFixed(1)} ${u[i]}`;
}

/** Age of an ISO time as text. @param {any} iso @param {number} [now] ms */
export function ageText(iso, now = Date.now()) {
  const t = typeof iso === 'string' && iso ? Date.parse(iso) : NaN;
  if (!Number.isFinite(t)) return '—';
  const s = Math.max(0, Math.floor((now - t) / 1000));
  if (s < 90) return 'just now';
  if (s < 5400) return `${Math.round(s / 60)} min ago`;
  if (s < 129600) return `${Math.round(s / 3600)} h ago`;
  return `${Math.round(s / 86400)} d ago`;
}

/** Widths (percent of the run's own total, summing to at most 100) of the breakdown bar segments. @param {any} parts */
export function breakdown(parts) {
  const total = PARTS.reduce((a, p) => a + (Number(parts && parts[p.id]) || 0), 0);
  if (!total) return [];
  return PARTS.map((p) => ({ id: p.id, label: p.label, bytes: Number(parts[p.id]) || 0, pct: (100 * (Number(parts[p.id]) || 0)) / total })).filter((s) => s.bytes > 0);
}

/** @param {any} doc GET inventory -> table rows (unmeasured runs have bytes null and sort last by size) */
export function runRows(doc) {
  const inv = doc && doc.inventory;
  if (!inv || !Array.isArray(inv.runs)) return [];
  return inv.runs.map((/** @type {any} */ r) => ({
    id: r.run_id, bytes: typeof r.bytes === 'number' ? r.bytes : null, parts: r.parts || null, created: r.created || r.mtime || '', lastOpened: r.last_opened || '',
    checkpoint: r.checkpoint || '', config: r.config_name || '', level: r.capture_level || '', frames: r.frames ?? null, sequences: r.sequences ?? null,
    pinned: !!r.pinned, protected: Array.isArray(r.protected) ? r.protected : [], slimmed: r.slimmed || null, saves: typeof r.slim_saves === 'number' ? r.slim_saves : 0,
    measured: r.measured !== false,
  }));
}

/** @param {any[]} rows @param {string} key size | created | opened | name @param {boolean} desc */
export function sortRows(rows, key, desc) {
  const get = (/** @type {any} */ r) => (key === 'size' ? (r.bytes === null ? -1 : r.bytes) : key === 'created' ? Date.parse(r.created) || 0 : key === 'opened' ? Date.parse(r.lastOpened) || 0 : r.id);
  const out = rows.slice().sort((a, b) => {
    const x = get(a);
    const y = get(b);
    return x < y ? -1 : x > y ? 1 : a.id < b.id ? -1 : 1;
  });
  return desc ? out.reverse() : out;
}

/** What the buttons of one row may do (the backend refuses the same cases). @param {any} row */
export function rowActions(row) {
  const blocked = row.protected.length > 0;
  return {
    pin: true,
    trash: !blocked,
    slim: !blocked && row.saves > 0,
    // only "live" reasons (a capture that may have stopped) can be overridden; a pin or a session never can
    force: blocked && row.protected.every((/** @type {string} */ w) => w.startsWith('live: ')),
    why: blocked ? `protected: ${row.protected.join('; ')}` : '',
  };
}

/** @param {any} doc the GET inventory document (its `disk` block) */
export function diskView(doc) {
  const d = doc && doc.disk;
  if (!d || typeof d.free !== 'number') return { text: 'free space unknown', low: false };
  const used = typeof d.total === 'number' && d.total > 0 ? ` of ${sizeText(d.total)}` : '';
  return { text: `free on the drive of the captures: ${sizeText(d.free)}${used}`, low: !!d.low, warn: `below the warning threshold of ${d.warn_free_gb} GB` };
}

/** @param {any} scan the scan block */
export function scanText(scan, inv) {
  if (!scan || scan.state === 'idle') return 'not scanned yet';
  if (scan.state === 'running') return `scanning ${scan.progress ? `${scan.progress.done}/${scan.progress.total} captures` : ''}`.trim();
  if (scan.state === 'failed') return `scan failed: ${scan.error}`;
  if (inv) return `scanned ${ageText(inv.scanned)} in ${inv.elapsed_s} s${inv.complete ? '' : ' (time limit reached: some sizes are not measured)'}`;
  return 'done';
}

/** @param {any} p the empty_trash preview {items, count, bytes, complete, token} */
export function emptyConfirm(p) {
  if (!p || !p.count) return { ok: false, text: 'The trash is empty.', token: '', ids: [] };
  const names = (p.items || []).map((/** @type {any} */ i) => i.run_id).join(', ');
  const ids = (p.items || []).map((/** @type {any} */ i) => i.trash_id);
  if (p.complete === false) return { ok: false, token: '', ids, text: `The size of some of ${p.count} trashed captures (${names}) could not be measured completely: nothing can be deleted now.` };
  return { ok: true, token: p.token, ids, text: `Permanently delete ${p.count} trashed capture${p.count === 1 ? '' : 's'} (${sizeText(p.bytes)}): ${names}? This cannot be undone.` };
}

/** @param {string} runId @param {any} prev slim_preview */
export function slimConfirm(runId, prev) {
  const bytes = prev && typeof prev.bytes === 'number' ? prev.bytes : 0;
  const incomplete = !!prev && prev.complete === false;
  const left = prev && prev.leftovers && prev.leftovers.length ? ' (includes leftovers of an interrupted slim)' : '';
  return { ok: bytes > 0 && !incomplete, token: `${runId}:${bytes}`, text: `${incomplete ? 'The size could not be measured completely: slimming is refused. ' : ''}Slim ${runId}: remove ${(prev && prev.removes || []).join(' and ')} and free ${sizeText(bytes)}${left}. Detections, ground truth, manifest and metrics stay; camera images, attention and tensor views are gone for good. This cannot be undone.` };
}

/** Groups of the read-only locations. @param {any} inv */
export function locationRows(inv) {
  if (!inv) return [];
  const rows = (inv.caches || []).map((/** @type {any} */ c) => ({ kind: c.kind, name: c.name, path: c.path, bytes: c.bytes, partial: !c.complete, clear: c.clear_scope || '', what: c.what }));
  for (const c of inv.checkpoint_roots || []) rows.push({ kind: 'checkpoint folder', name: c.exists ? 'weights found' : 'missing', path: c.path, bytes: c.bytes, partial: !c.complete, clear: '', what: `${c.files} weight file(s) (read-only)` });
  if (inv.mf) rows.push({ kind: 'Model Forensic', name: 'download folder', path: inv.mf.path, bytes: inv.mf.bytes, partial: !inv.mf.complete, clear: '', what: 'managed by Model Forensic (read-only)' });
  return rows;
}
