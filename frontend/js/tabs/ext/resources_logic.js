// @ts-check
/**
 * Resources tab pure logic (W24): usage bars per layer / namespace / run, warning levels, dry-run summaries,
 * limits editing, the L3 client report. No DOM here (tests/frontend/test_resources.js).
 */

export const WARN = 0.9;
export const NAMESPACES = ['raw', 'bundles', 'derived', 'thumbs'];
export const SCOPES = ['ram', 'disk', 'all', 'derived'];

/** @param {number | null | undefined} n */
export function fmtBytes(n) {
  if (n === null || n === undefined || !Number.isFinite(n)) return '—';
  const a = Math.abs(n);
  if (a < 1024) return `${n} B`;
  const u = ['KB', 'MB', 'GB', 'TB'];
  let v = n / 1024;
  let i = 0;
  while (Math.abs(v) >= 1024 && i < u.length - 1) { v /= 1024; i++; }
  return `${v.toFixed(Math.abs(v) >= 100 ? 0 : Math.abs(v) >= 10 ? 1 : 2)} ${u[i]}`;
}

/** @param {number | null | undefined} r */
export function fmtRate(r) {
  return r === null || r === undefined || !Number.isFinite(r) ? '—' : `${(100 * r).toFixed(0)} %`;
}

/** used / max clamped to [0, 1]; null when max is unknown. @param {number} used @param {number | null | undefined} max */
export function frac(used, max) {
  if (!max || max <= 0 || !Number.isFinite(max)) return null;
  return Math.max(0, Math.min(1, (used || 0) / max));
}

/** 'ok' | 'warn' | 'crit' for a fill fraction. @param {number | null} f */
export function level(f) {
  if (f === null || f === undefined) return 'ok';
  if (f >= 1) return 'crit';
  if (f >= WARN) return 'warn';
  return 'ok';
}

/**
 * Bars for the layer overview.
 * @param {any} st status payload of /api/x/resources/status
 * @returns {Array<{id: string, layer: string, label: string, used: number, max: number | null, frac: number | null, level: string, note?: string}>}
 */
export function layerBars(st) {
  /** @type {any[]} */ const out = [];
  const add = (/** @type {string} */ id, /** @type {string} */ layer, /** @type {string} */ label, /** @type {number} */ used, /** @type {number|null} */ max, /** @type {string} */ note = '') => {
    const f = frac(used, max);
    out.push({ id, layer, label, used: used || 0, max: max ?? null, frac: f, level: level(f), note });
  };
  const l1 = st && st.l1;
  if (l1) {
    add('l1', 'L1', 'disk cache (all namespaces)', l1.total_bytes, l1.max_bytes);
    for (const ns of NAMESPACES) {
      const v = (l1.namespaces || {})[ns];
      if (v) add(`l1.${ns}`, 'L1', `  ${ns}`, v.bytes, v.quota_bytes, `${v.items} items`);
    }
  }
  const l2 = st && st.l2;
  if (l2 && l2.available) add('l2', 'L2', 'backend RAM caches', l2.used_bytes || 0, l2.budget_bytes || null, `${(l2.caches || []).length} caches`);
  const l3 = st && st.l3;
  if (l3) {
    const fresh = (l3.clients || []).filter((/** @type {any} */ c) => !c.stale && c.frame_buffer);
    if (fresh.length) {
      const used = fresh.reduce((/** @type {number} */ s, /** @type {any} */ c) => s + (c.frame_buffer.bytes || 0), 0);
      add('l3', 'L3', 'browser frame buffer', used, l3.budget_bytes || null, `${fresh.length} client(s)`);
    }
  }
  const sys = (st && st.system) || {};
  if (sys.ram) {
    const tot = sys.ram.total_bytes ?? sys.ram.total;
    const av = sys.ram.available_bytes ?? sys.ram.available;
    if (tot) add('sys.ram', 'system', 'system RAM in use', tot - (av || 0), tot, `${fmtBytes(av)} free`);
  }
  if (sys.disk && sys.disk.total) {
    const floor = l1 ? l1.min_free_bytes : 0;
    add('sys.disk', 'system', 'cache drive in use', sys.disk.used, sys.disk.total - floor, `${fmtBytes(sys.disk.free)} free, floor ${fmtBytes(floor)}`);
  }
  return out;
}

/**
 * Runs in the bundles namespace, largest first, with their protection.
 * @param {any} st
 */
export function runRows(st) {
  const runs = (st && st.l1 && st.l1.runs) || [];
  return runs.map((/** @type {any} */ r) => {
    const live = r.live || {};
    const protectedBy = r.pinned ? 'pinned' : live.protected ? (live.stale ? 'running (stale)' : 'running') : null;
    return {
      run_id: r.run_id, bytes: (r.bytes || 0) + (r.object_bytes || 0), bundle_bytes: r.bytes || 0,
      object_bytes: r.object_bytes || 0, pinned: !!r.pinned, running: !!live.protected, stale: !!live.stale,
      regenerable: !!r.regenerable, kind: r.source_kind || null, protectedBy,
      autoPinned: !!live.protected && !r.pinned,
    };
  }).sort((/** @type {any} */ a, /** @type {any} */ b) => b.bytes - a.bytes || a.run_id.localeCompare(b.run_id));
}

/** Namespace table rows. @param {any} st */
export function namespaceRows(st) {
  const ns = (st && st.l1 && st.l1.namespaces) || {};
  return NAMESPACES.filter((n) => ns[n]).map((n) => {
    const v = ns[n];
    const f = frac(v.bytes, v.quota_bytes);
    return { ns: n, bytes: v.bytes, items: v.items, quota: v.quota_bytes, frac: f, level: level(f),
      hitRate: v.hit_rate ?? null, hits: v.hits || 0, misses: v.misses || 0, evictions: v.evictions || 0,
      uncached: v.uncached || 0 };
  });
}

/** Human label of a clear scope. @param {string} scope */
export function scopeLabel(scope) {
  if (scope === 'ram') return 'all backend RAM caches (and the prefetch queue)';
  if (scope === 'disk') return 'the whole disk cache';
  if (scope === 'all') return 'RAM and the whole disk cache';
  if (scope.startsWith('run:')) return `run ${scope.slice(4)} (RAM + its cache bundle and exclusive objects)`;
  if (scope.startsWith('namespace:')) return `disk namespace ${scope.slice(10)}`;
  if (scope === 'derived') return "every persisted result (derived tier: disk + the producers' RAM caches)";
  if (scope.startsWith('derived:run:')) return `persisted results of run ${scope.slice(12)}`;
  if (scope.startsWith('derived:producer:')) return `persisted results of ${scope.slice(17)}`;
  return scope;
}

/**
 * Persistent results tier (W30): one row per producer (disk bytes / items / hit rate / writes / queue / skips).
 * @param {any} st status payload of /api/x/resources/status
 * @returns {Array<{name: string, kind: string, bytes: number, items: number, hits: number, misses: number,
 *   hitRate: number | null, writes: number, queued: number, skipped: number, ramCaches: string[], description: string}>}
 */
export function derivedRows(st) {
  const d = st && st.derived;
  if (!d || !d.available) return [];
  return (d.producers || []).map((/** @type {any} */ p) => {
    const k = p.disk || {};
    const skipped = Object.values(k.skipped || {}).reduce((/** @type {number} */ a, /** @type {any} */ b) => a + (b || 0), 0);
    return {
      name: p.name, kind: p.kind || '', bytes: k.bytes || 0, items: k.items || 0, hits: k.hits || 0,
      misses: k.misses || 0, hitRate: k.hit_rate ?? null, writes: k.writes || 0, queued: k.queued || 0,
      skipped, ramCaches: p.ram_caches || [], description: p.description || '',
    };
  }).sort((/** @type {any} */ a, /** @type {any} */ b) => b.bytes - a.bytes || a.name.localeCompare(b.name));
}

/**
 * One-line summary of the derived tier (size, read mode, disk class, write-behind queue).
 * @param {any} st
 */
export function derivedSummary(st) {
  const d = st && st.derived;
  if (!d) return 'persistent results tier: not reported by this backend';
  if (!d.available) return `persistent results tier off: ${d.reason || d.note || 'disabled'}`;
  const q = d.queue || {};
  return `${fmtBytes(d.bytes || 0)} in ${d.items || 0} result(s)${d.quota_bytes ? ` of ${fmtBytes(d.quota_bytes)} quota` : ''}` +
    ` · reads ${d.io_mode || '?'} (${d.disk_class || 'unknown'} disk) · write-behind ${q.items || 0}/${q.max_items ?? '?'} queued`;
}

/**
 * Summary of a clear response (dry run or real) for the confirmation dialog / toast.
 * @param {any} res
 * @returns {{total: number, lines: string[], skipped: string[], nothing: boolean}}
 */
export function clearSummary(res) {
  /** @type {string[]} */ const lines = [];
  /** @type {string[]} */ const skipped = [];
  const dry = !!(res && res.dry_run);
  if (res && res.ram) {
    if (res.ram.available === false) lines.push(`RAM: ${res.ram.reason || 'registry not available'}`);
    else {
      const n = (res.ram.caches || []).filter((/** @type {any} */ c) => (c.freed_bytes || 0) > 0).length;
      lines.push(`RAM: ${fmtBytes(res.ram.freed_bytes || 0)} in ${n} cache(s)`);
    }
  }
  if (res && res.prefetch) {
    const q = res.prefetch.queued ?? res.prefetch.cancelled ?? 0;
    lines.push(`prefetch: ${q} queued task(s) ${dry ? 'would be' : ''} dropped`.replace('  ', ' '));
  }
  if (res && res.disk) {
    const d = res.disk;
    const sel = d.selected || { bytes: 0, items: 0, by_namespace: {}, runs: [] };
    const byp = Object.entries(sel.by_producer || {});
    if (byp.length) lines.push(`results: ${byp.map(([k, v]) => `${k} ${fmtBytes(/** @type {any} */ (v).bytes)} (${/** @type {any} */ (v).items})`).join(', ')}`);
    const pend = d.pending_writes ?? d.pending_dropped;
    if (pend) lines.push(`${pend} queued write(s) ${dry ? 'would be ' : ''}dropped`);
    const bytes = dry ? sel.bytes : (d.result ? d.result.freed_bytes : 0);
    const parts = Object.entries(sel.by_namespace || {}).map(([k, v]) => `${k} ${fmtBytes(/** @type {any} */ (v).bytes)} (${/** @type {any} */ (v).items})`);
    lines.push(`disk: ${fmtBytes(bytes)} in ${sel.items} item(s)${parts.length ? ` — ${parts.join(', ')}` : ''}`);
    if ((sel.runs || []).length) lines.push(`runs deleted from the cache: ${sel.runs.join(', ')}`);
    if (d.result && (d.result.busy || []).length) lines.push(`${d.result.busy.length} file(s) busy (open elsewhere), kept`);
    const why = {};
    for (const s of d.skipped || []) /** @type {any} */ (why)[s.reason] = (/** @type {any} */ (why)[s.reason] || 0) + 1;
    for (const [k, n] of Object.entries(why)) skipped.push(`${n} kept: ${k}`);
  }
  const total = res ? (res.total_bytes || 0) : 0;
  return { total, lines, skipped, nothing: total === 0 && !lines.some((l) => l.startsWith('prefetch')) };
}

/**
 * Changed limits only (numbers), for PUT /limits.
 * @param {Record<string, number>} current @param {Record<string, number>} edited
 */
export function limitsPatch(current, edited) {
  /** @type {Record<string, number>} */ const out = {};
  for (const [k, v] of Object.entries(edited || {})) {
    if (typeof v !== 'number' || !Number.isFinite(v)) continue;
    if (!current || current[k] !== v) out[k] = v;
  }
  return out;
}

/**
 * Problems with edited limits (client-side check; the backend validates again).
 * @param {Record<string, number>} edited @param {Record<string, [number, number]>} ranges
 */
export function limitsProblems(edited, ranges) {
  /** @type {string[]} */ const p = [];
  for (const [k, v] of Object.entries(edited || {})) {
    if (typeof v !== 'number' || !Number.isFinite(v)) { p.push(`${k}: not a number`); continue; }
    const r = (ranges || {})[k];
    if (r && (v < r[0] || v > r[1])) p.push(`${k}: ${v} outside [${r[0]}, ${r[1]}]`);
    if (!r && k.startsWith('disk.quota_gb.') && v < 0) p.push(`${k}: must be >= 0`);
  }
  const max = edited['disk.max_gb'];
  for (const ns of NAMESPACES) {
    const q = edited[`disk.quota_gb.${ns}`];
    if (typeof max === 'number' && typeof q === 'number' && q > max) p.push(`disk.quota_gb.${ns} (${q}) exceeds disk.max_gb (${max})`);
  }
  return p;
}

/**
 * The frame buffer of this page, if the app exposes one (ctx.frameBuffer, ctx.data.frameBuffer or
 * globalThis.gtwbFrameBuffer with stats() / clear()).
 * @param {any} ctx
 */
export function resolveFrameBuffer(ctx) {
  const cands = [ctx && ctx.frameBuffer, ctx && ctx.data && ctx.data.frameBuffer,
    /** @type {any} */ (globalThis).gtwbFrameBuffer, /** @type {any} */ (globalThis).frameBuffer];
  for (const c of cands) if (c && typeof c.stats === 'function') return c;
  return null;
}

/**
 * Body for POST /client (L3 report).
 * @param {string} clientId @param {any} fb frame buffer (or null) @param {any} [perf] performance-like
 */
export function clientReport(clientId, fb, perf) {
  /** @type {any} */ let stats = null;
  if (fb) {
    try { stats = fb.stats(); } catch { stats = null; }
  }
  const mem = perf && perf.memory ? perf.memory.usedJSHeapSize : null;
  return { client_id: clientId, frame_buffer: stats, js_heap_bytes: typeof mem === 'number' ? mem : null };
}

/**
 * GPU memory rows (W29): one per GPU with used / total MB, fill fraction and level; [] without a GPU.
 * @param {any} st status payload @returns {Array<{index: number, name: string, used_mb: number | null, total_mb: number | null, frac: number | null, level: string, util: number | null}>}
 */
export function gpuRows(st) {
  const g = (st && st.l2 && st.l2.gpu) || {};
  return (g.gpus || []).map((/** @type {any} */ x) => {
    const f = frac(x.memory_used_mb, x.memory_total_mb);
    return { index: x.index ?? 0, name: x.name || 'GPU', used_mb: x.memory_used_mb ?? null, total_mb: x.memory_total_mb ?? null,
      frac: f, level: level(f), util: x.utilization_pct ?? null };
  });
}

/** Guard levels (memory + hang guard, W29) -> badge kind and a plain-language line. */
const GUARD_TEXT = {
  ok: ['tp', 'memory OK: nothing is being shed'],
  soft: ['warn', 'memory getting tight: caches are trimmed first'],
  high: ['warn', 'memory high: caches evicted, new heavy jobs wait'],
  hard: ['fp', 'memory critical: heavy requests are refused (503) until memory frees up'],
};

/**
 * Guard summary for the Resources tab: level badge, text, counters worth showing (non-zero ones first).
 * @param {any} st status payload @returns {{level: string, kind: string, text: string, mode: string, counters: Array<[string, number]>, thresholds: Record<string, number>, watchdog: boolean} | null}
 */
export function guardSummary(st) {
  const g = st && st.l2 && st.l2.guard;
  if (!g || !g.level) return null;
  const [kind, text] = /** @type {any} */ (GUARD_TEXT)[g.level] || ['neutral', `level ${g.level}`];
  const c = g.counts || {}, r = g.rejections || {};
  /** @type {Array<[string, number]>} */
  const counters = [['evictions', c.evictions || 0], ['evicted MB', Math.round((c.evicted_bytes || 0) / 2 ** 20)],
    ['sheds', c.sheds || 0], ['cancelled jobs', c.cancelled_jobs || 0], ['hangs', c.hangs || 0],
    ['refused (memory)', r.memory || 0], ['refused (busy)', r.busy || 0], ['queue', g.queue_depth || 0]];
  return { level: g.level, kind, text, mode: g.mode || 'auto', counters, thresholds: g.thresholds_mb || {}, watchdog: !!g.watchdog };
}
