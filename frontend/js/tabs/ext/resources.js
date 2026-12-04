// @ts-check
/**
 * Resources tab (W24): what the workbench holds on disk (L1 cache per namespace and run), in backend RAM (L2,
 * ResourceRegistry) and in this browser (L3 frame buffer), the system's free RAM / disk, the prefetch queue, and
 * the limits. Every clear first shows the backend's dry run (exactly what would be freed) in a confirmation dialog.
 * Backend: /api/x/resources/ (ext/resources.py). Contract: docs/architecture/DATA_CACHE_RESOURCES_DESIGN.md.
 */
import { h, clear, isAbortError } from '../../core/util.js';
import { card, empty, errorBox, loading, badge, toast, simpleTable } from '../../components/ui.js';
import { ResourcesApi } from './resources_api.js';
import {
  clearSummary, clientReport, derivedRows, derivedSummary, fmtBytes, fmtRate, gpuRows, guardSummary, layerBars, limitsPatch,
  limitsProblems, namespaceRows, resolveFrameBuffer, runRows, scopeLabel,
} from './resources_logic.js';

/** @typedef {import('../registry.js').AppContext} AppContext */

const POLL_MS = 2000;
/** DOM append without the native 'null' text for skipped parts. @param {HTMLElement} host @param {...(Node | string | null | undefined)} parts */
const put = (host, ...parts) => host.append(.../** @type {(Node | string)[]} */ (parts.filter((x) => x !== null && x !== undefined)));
const CLIENT_ID = `tab-${Math.random().toString(36).slice(2, 8)}`;

/** @param {HTMLElement} root @param {AppContext} ctx */
export function mount(root, ctx) {
  const ts = ctx.tabState('resources');
  ts.auto = ts.auto ?? true;
  const api = new ResourcesApi(ctx.client.base || '');
  /** @type {any} */ let st = null;
  /** @type {any} */ let lim = null;
  /** @type {Record<string, number>} */ let edited = {};
  /** @type {AbortController | null} */ let ctl = null;
  /** @type {ReturnType<typeof setTimeout> | null} */ let timer = null;
  let disposed = false;
  let busy = false;

  const toolbar = h('div', { class: 'tab-toolbar' });
  const warnHost = h('div', { class: 'rs-warnings' });
  const barsHost = h('div', { class: 'rs-bars' });
  const nsHost = h('div');
  const runsHost = h('div');
  const pfHost = h('div');
  const sysHost = h('div');
  const limHost = h('div');
  const srcHost = h('div');
  const derivedHost = h('div');
  const gpuHost = h('div');
  const dialog = /** @type {HTMLDialogElement} */ (h('dialog', { class: 'rs-dialog', 'aria-label': 'Confirm clear' }));
  const body = h('div', { class: 'tab-body tab-scroll' },
    warnHost,
    card('Usage by layer', barsHost, { kind: 'observation', subtitle: 'L1 disk · L2 backend RAM · L3 browser · system',
      actions: [
        h('button', { class: 'btn btn-sm', title: 'Clear every backend RAM cache (dry run first)', onclick: () => confirmClear('ram') }, 'Clear RAM'),
        h('button', { class: 'btn btn-sm', title: 'Clear the whole disk cache (dry run first)', onclick: () => confirmClear('disk') }, 'Clear disk cache'),
        h('button', { class: 'btn btn-sm rs-danger', title: 'RAM and disk (dry run first)', onclick: () => confirmClear('all') }, 'Clear all'),
      ] }),
    card('GPU memory and memory guard', gpuHost, { kind: 'observation',
      subtitle: 'GPU memory from nvidia-smi; the guard sheds caches / refuses heavy work before the machine runs out of RAM' }),
    h('div', { class: 'rs-grid' },
      card('Disk cache namespaces (L1)', nsHost, { kind: 'observation' }),
      card('Prefetch (read-ahead)', pfHost, { kind: 'observation' })),
    card('Persistent results (derived tier)', derivedHost, { kind: 'observation',
      subtitle: 'computed results kept on disk across restarts until wiped here (dry run first)',
      actions: [
        h('button', { class: 'btn btn-sm rs-danger', title: "Delete every persisted result (disk) and the producers' RAM caches (dry run first)", onclick: () => confirmClear('derived') }, 'Wipe all results…'),
      ] }),
    card('Runs in the cache (bundles namespace)', runsHost, { kind: 'observation',
      subtitle: 'artifacts/runs is never touched by a clear' }),
    h('div', { class: 'rs-grid' },
      card('Limits', limHost, { kind: 'observation', subtitle: 'saved to settings.json in the cache root' }),
      card('System and sources', h('div', null, sysHost, srcHost), { kind: 'observation' })),
    dialog);
  root.append(h('div', { class: 'tab resources' }, toolbar, body));

  // ------------------------------------------------------------------ data
  const stop = () => { if (timer) { clearTimeout(timer); timer = null; } };
  const schedule = () => { stop(); if (ts.auto && !disposed) timer = setTimeout(() => load(true), POLL_MS); };

  const report = async () => {
    const fb = resolveFrameBuffer(ctx);
    try { await api.client(clientReport(CLIENT_ID, fb, /** @type {any} */ (globalThis).performance)); } catch { /* optional */ }
  };

  /** @param {boolean} [quiet] */
  const load = async (quiet = false) => {
    if (ctl) ctl.abort();
    ctl = new AbortController();
    const signal = ctl.signal;
    if (!st && !quiet) { clear(barsHost); barsHost.append(loading('Reading resource status…')); }
    try {
      await report();
      const [s, l] = await Promise.all([api.status({ signal }), lim ? Promise.resolve(lim) : api.limits()]);
      if (disposed || signal.aborted) return;
      const firstAttach = st && !st.runs_search.attached && s.runs_search.attached;
      st = s;
      lim = l;
      if (firstAttach) ctx.client.invalidate('/api/runs');
      renderAll();
    } catch (err) {
      if (isAbortError(err)) return;
      clear(barsHost);
      barsHost.append(errorBox(err, () => load()));
    } finally {
      schedule();
    }
  };

  // ------------------------------------------------------------------ clear with dry run
  /** @param {string} scope @param {{include_pinned?: boolean, include_stale_running?: boolean}} [opts] */
  const confirmClear = async (scope, opts = {}) => {
    if (busy) return;
    busy = true;
    let dry;
    try {
      dry = await api.clear(scope, true, opts);
    } catch (err) {
      busy = false;
      toast(`dry run failed: ${/** @type {any} */ (err).message || err}`, 'error');
      return;
    }
    const sum = clearSummary(dry);
    clear(dialog);
    put(dialog,
      h('h3', null, `Clear ${scopeLabel(scope)}?`),
      h('p', { class: 'hint' }, `Dry run: this frees ${fmtBytes(sum.total)}. Only files inside the cache root ${st ? st.cache.root : ''} are deleted; source data and artifacts/runs are never touched.`),
      h('ul', { class: 'rs-list' }, sum.lines.map((l) => h('li', null, l))),
      sum.skipped.length ? h('div', { class: 'hint' }, `Kept: ${sum.skipped.join('; ')}`) : null,
      h('div', { class: 'rs-dialog-btns' },
        h('button', { class: 'btn', onclick: () => { dialog.close(); busy = false; } }, 'Cancel'),
        h('button', { class: 'btn rs-danger', onclick: async () => {
          dialog.close();
          if (sum.nothing) { busy = false; return; }
          try {
            const res = await api.clear(scope, false, opts);
            const s2 = clearSummary(res);
            if (scope === 'ram' || scope === 'all' || scope.startsWith('run:')) {
              const fb = resolveFrameBuffer(ctx);
              if (fb && typeof fb.clear === 'function') { try { fb.clear(); } catch { /* ignore */ } }
            }
            toast(`freed ${fmtBytes(s2.total)} (${s2.lines.join('; ')})`, 'info');
            if (scope.startsWith('run:') || scope === 'disk' || scope === 'all') ctx.client.invalidate('/api/runs');
          } catch (err) {
            toast(`clear failed: ${/** @type {any} */ (err).message || err}`, 'error');
          } finally {
            busy = false;
            load(true);
          }
        } }, sum.nothing ? 'Nothing to free (close)' : `Free ${fmtBytes(sum.total)}`)));
    dialog.addEventListener('close', () => { busy = false; }, { once: true });
    if (typeof dialog.showModal === 'function') dialog.showModal();
  };

  // ------------------------------------------------------------------ rendering
  const bar = (/** @type {any} */ b) => h('div', { class: `rs-bar-row rs-${b.level}` },
    h('span', { class: 'rs-bar-layer' }, b.layer),
    h('span', { class: 'rs-bar-label', title: b.note || null }, b.label),
    h('span', { class: 'rs-bar' }, h('span', { class: 'rs-bar-fill', style: `width:${((b.frac ?? 0) * 100).toFixed(1)}%` })),
    h('span', { class: 'rs-bar-num mono' }, `${fmtBytes(b.used)}${b.max ? ` / ${fmtBytes(b.max)}` : ''}`),
    h('span', { class: 'rs-bar-note' }, b.note || ''));

  const renderToolbar = () => {
    clear(toolbar);
    const autoCb = h('input', { type: 'checkbox', checked: ts.auto, onchange: (/** @type {Event} */ ev) => {
      ts.auto = /** @type {HTMLInputElement} */ (ev.target).checked;
      if (ts.auto) load(true); else stop();
    } });
    const c = st ? st.cache : null;
    put(toolbar,
      h('span', { class: 'fb-label' }, 'cache root'),
      h('span', { class: 'mono', title: c ? (c.config_file || 'built-in defaults') : '' }, c ? c.root : '—'),
      c ? badge(c.state, c.state === 'ok' ? 'tp' : 'fp', c.problems.join('\n') || 'usable') : null,
      h('label', { class: 'field', title: `Refresh every ${POLL_MS / 1000} s` }, autoCb, h('span', null, 'live')),
      h('button', { class: 'btn btn-sm', onclick: () => load() }, '↻'),
      h('button', { class: 'btn btn-sm', title: 'Evict what exceeds the limits (LRU, unpinned, never running / capture bundles); preview first', onclick: () => gcPreview() }, 'GC…'),
      h('button', { class: 'btn btn-sm', title: 'Re-hash the 200 most recently used objects against their digests', onclick: async () => {
        try {
          const v = await api.verify(200);
          toast(`integrity: ${v.ok} ok, ${v.corrupt.length} corrupt (removed), ${v.missing.length} missing, ${v.orphans_removed} orphans removed`, v.corrupt.length ? 'warn' : 'info');
        } catch (err) { toast(`verify failed: ${/** @type {any} */ (err).message || err}`, 'error'); }
      } }, 'Verify'),
      h('span', { class: 'spacer' }),
      st ? h('span', { class: 'hint mono' }, `runs from cache ${st.runs_search.attached ? 'listed' : 'not listed'}`) : null);
  };

  const gcPreview = async () => {
    try {
      const g = await api.gc(true);
      const wf = g.would_free || { bytes: 0, items: 0 };
      if (!wf.items) { toast(`within limits${g.satisfied ? '' : ` — still short: ${JSON.stringify(g.short)}`}`, 'info'); return; }
      if (!window.confirm(`GC would free ${fmtBytes(wf.bytes)} in ${wf.items} item(s)${wf.runs.length ? ` incl. runs ${wf.runs.join(', ')}` : ''}. Proceed?`)) return;
      const r = await api.gc(false);
      toast(`gc freed ${fmtBytes(r.result ? r.result.freed_bytes : 0)}`, 'info');
      load(true);
    } catch (err) { toast(`gc failed: ${/** @type {any} */ (err).message || err}`, 'error'); }
  };

  const renderWarnings = () => {
    clear(warnHost);
    for (const w of st.warnings || []) {
      warnHost.append(h('div', { class: `note rs-warn-${w.level}` }, badge(w.layer, w.level === 'error' ? 'fp' : w.level === 'warn' ? 'warn' : 'neutral'), ' ', w.text));
    }
  };

  const renderBars = () => {
    clear(barsHost);
    const bars = layerBars(st);
    if (!bars.length) barsHost.append(empty('No usage data', 'The disk cache is refused and the RAM registry is not available.'));
    barsHost.append(...bars.map(bar));
    if (!(st.l2 && st.l2.available)) barsHost.append(h('div', { class: 'hint' }, `L2: ${(st.l2 && st.l2.reason) || 'RAM registry not available'}`));
    if (!resolveFrameBuffer(ctx)) barsHost.append(h('div', { class: 'hint' }, 'L3: this page exposes no frame buffer (frameBuffer.stats()); nothing reported.'));
    // GPU memory and the guard (registry status, W25 / guard): one line each
    const gpu = st.l2 && st.l2.gpu;
    if (gpu) {
      barsHost.append(h('div', { class: 'hint rs-gpu' }, gpu.available && (gpu.gpus || []).length
        ? `GPU: ${gpu.gpus.map((/** @type {any} */ g) => `${g.name || 'GPU ' + g.index} ${fmtBytes((g.memory_used_mb ?? g.used_mb ?? 0) * 2 ** 20)} / ${fmtBytes((g.memory_total_mb ?? g.total_mb ?? 0) * 2 ** 20)}`).join(' · ')}`
        : `GPU: ${gpu.reason || 'none detected'}`));
    }
    const guard = st.l2 && st.l2.guard;
    if (guard) {
      const sum = guard.summary || {};
      barsHost.append(h('div', { class: 'hint rs-guard' }, `Guard: level ${guard.level} (mode ${guard.mode})${sum.advisories ? ` · ${sum.advisories} advisories (header ⚠ tray)` : ''}${guard.queue_depth ? ` · queue ${guard.queue_depth}` : ''}`));
    }
    if (st.l2 && st.l2.available && (st.l2.caches || []).length) {
      const top = st.l2.caches.slice(0, 8);
      barsHost.append(h('details', { class: 'rs-details' }, h('summary', null, `RAM caches (${st.l2.caches.length})`),
        simpleTable(['cache', 'run', 'items', 'bytes', 'max', 'hit rate', 'evictions', 'disk tier'], top.map((/** @type {any} */ c) => {
          const look = (c.hits || 0) + (c.misses || 0);
          const d = c.disk;
          return [c.name, c.run || '', c.items ?? '', fmtBytes(c.bytes), c.max_bytes ? fmtBytes(c.max_bytes) : '', look ? fmtRate(c.hits / look) : '—', c.evictions ?? '',
            d ? `${fmtBytes(d.bytes)} · ${d.hits} hits${d.queued ? ` · ${d.queued} queued` : ''}` : ''];
        }), { cls: 'tbl-compact' })));
    }
  };

  const renderNamespaces = () => {
    clear(nsHost);
    if (!st.l1) { nsHost.append(empty('Disk cache refused', (st.cache.problems || []).join('; '))); return; }
    nsHost.append(simpleTable(['namespace', 'used / quota', 'items', 'hit rate', 'evictions', 'uncached', ''],
      namespaceRows(st).map((r) => [
        h('b', null, r.ns),
        h('span', { class: `rs-${r.level}` }, `${fmtBytes(r.bytes)} / ${fmtBytes(r.quota)}`),
        r.items, `${fmtRate(r.hitRate)} (${r.hits}/${r.hits + r.misses})`, r.evictions, r.uncached,
        h('button', { class: 'btn btn-sm', disabled: !r.items, onclick: () => confirmClear(`namespace:${r.ns}`) }, 'clear…'),
      ]), { cls: 'tbl-compact' }));
    if (st.l1.partial_bytes) nsHost.append(h('div', { class: 'hint' }, `${fmtBytes(st.l1.partial_bytes)} of partial (resumable) downloads in tmp/`));
    const groups = st.l1.groups || [];
    if (groups.length) {
      nsHost.append(h('div', { class: 'hint' }, 'Datasets / groups:'), simpleTable(['group', 'bytes', 'items', ''], groups.map((/** @type {any} */ g) => [
        g.group, fmtBytes(g.bytes), g.items, pinBtn(g.group, g.pinned)]), { cls: 'tbl-compact' }));
    }
  };

  /** @param {string} group @param {boolean} pinned */
  const pinBtn = (group, pinned) => h('button', { class: `btn btn-sm ${pinned ? 'rs-pinned' : ''}`, 'aria-pressed': pinned ? 'true' : 'false',
    title: pinned ? 'Pinned: never evicted or cleared. Click to unpin.' : 'Pin: keep in the cache regardless of LRU and clears',
    onclick: async () => {
      try { await (pinned ? api.unpin(group) : api.pin(group)); load(true); } catch (err) { toast(`${/** @type {any} */ (err).message || err}`, 'error'); }
    } }, pinned ? 'pinned' : 'pin');

  const renderRuns = () => {
    clear(runsHost);
    const rows = runRows(st);
    if (!rows.length) {
      runsHost.append(empty('No runs in the cache', 'Captures written with the cache as output root and dataset exports (run_export.py --cache --to-cache) appear here.'));
      return;
    }
    runsHost.append(simpleTable(['run', 'kind', 'size', 'state', 'pin', ''], rows.map((r) => [
      h('a', { href: '#', class: 'mono', onclick: (/** @type {Event} */ ev) => { ev.preventDefault(); ctx.store.set({ run: r.run_id }); } }, r.run_id),
      h('span', { title: r.regenerable ? 'dataset export: regenerable, gc may evict it' : 'capture: not regenerable, never auto-evicted' }, `${r.kind || '?'}${r.regenerable ? '' : ' · capture'}`),
      `${fmtBytes(r.bytes)}${r.object_bytes ? ` (+${fmtBytes(r.object_bytes)} objects)` : ''}`,
      r.running ? badge(r.stale ? 'running (stale)' : 'running · auto-pinned', r.stale ? 'warn' : 'tp', r.stale ? 'progress.json not updated for hours: crashed capture? Clear with "include stale running".' : 'still being written: protected from eviction and clearing') : '',
      pinBtn(`run:${r.run_id}`, r.pinned),
      h('button', { class: 'btn btn-sm', disabled: r.running && !r.stale,
        title: r.running && !r.stale ? 'a running capture cannot be cleared' : 'RAM + disk of this run (dry run first)',
        onclick: () => confirmClear(`run:${r.run_id}`, r.stale ? { include_stale_running: true } : {}) }, 'clear…'),
    ]), { cls: 'tbl-compact' }));
  };

  const renderDerived = () => {
    clear(derivedHost);
    derivedHost.append(h('div', { class: 'hint' }, derivedSummary(st)));
    const rows = derivedRows(st);
    if (!rows.length) return;
    derivedHost.append(simpleTable(['producer', 'on disk', 'items', 'disk hits', 'writes', 'queued', 'skipped', ''], rows.map((r) => [
      h('span', { class: 'mono', title: `${r.description}${r.ramCaches.length ? ` (RAM: ${r.ramCaches.join(', ')})` : ''}` }, r.name),
      fmtBytes(r.bytes), r.items, `${fmtRate(r.hitRate)} (${r.hits}/${r.hits + r.misses})`, r.writes, r.queued || '', r.skipped || '',
      h('button', { class: 'btn btn-sm', disabled: !r.items, title: "Delete this producer's persisted results (dry run first)",
        onclick: () => confirmClear(`derived:producer:${r.name}`) }, 'wipe…'),
    ]), { cls: 'tbl-compact' }));
    const runs = (st.derived && st.derived.runs) || [];
    if (runs.length) {
      derivedHost.append(h('div', { class: 'hint' }, 'Per run:'), simpleTable(['run', 'on disk', 'items', ''], runs.map((/** @type {any} */ r) => [
        h('span', { class: 'mono' }, r.run), fmtBytes(r.bytes), r.items,
        h('button', { class: 'btn btn-sm', title: 'Delete the results computed from this run (dry run first)',
          onclick: () => confirmClear(`derived:run:${r.run}`) }, 'wipe…'),
      ]), { cls: 'tbl-compact' }));
    }
  };

  const renderGpuGuard = () => {
    clear(gpuHost);
    const rows = gpuRows(st);
    const gpu = (st.l2 && st.l2.gpu) || {};
    if (rows.length) {
      for (const r of rows) {
        const pct = r.frac === null ? '—' : `${Math.round(r.frac * 100)} %`;
        put(gpuHost, h('div', { class: `rs-bar-row rs-${r.level}` },
          h('span', { class: 'rs-bar-layer' }, `GPU${r.index}`),
          h('span', { class: 'rs-bar-label', title: r.name }, r.name),
          h('span', { class: 'rs-bar' }, h('span', { class: 'rs-bar-fill', style: `width:${((r.frac ?? 0) * 100).toFixed(1)}%` })),
          h('span', { class: 'rs-bar-num mono' }, `${r.used_mb ?? '?'} / ${r.total_mb ?? '?'} MB`),
          h('span', { class: 'rs-bar-note' }, `${pct} used${r.util !== null ? ` · utilisation ${r.util} %` : ''}`)));
      }
    } else {
      put(gpuHost, h('div', { class: 'hint' }, `no GPU: ${gpu.reason || 'not detected'}`));
    }
    const g = guardSummary(st);
    if (!g) { put(gpuHost, h('div', { class: 'hint' }, 'memory guard: not running')); return; }
    put(gpuHost, h('div', { class: 'rs-kv' }, badge(`guard: ${g.level}`, g.kind), h('span', null, ` ${g.text}`),
      h('span', { class: 'hint' }, ` · mode ${g.mode}${g.watchdog ? '' : ' · watchdog off'}`)),
    simpleTable(g.counters.map(([k]) => k), [g.counters.map(([, v]) => v)], { cls: 'tbl-compact' }),
    Object.keys(g.thresholds).length ? h('div', { class: 'hint mono' }, `thresholds (MB available): ${Object.entries(g.thresholds).map(([k, v]) => `${k} ${v}`).join(' · ')}`) : null);
  };

  const renderPrefetch = () => {
    clear(pfHost);
    const p = st.prefetch || {};
    put(pfHost, h('div', { class: 'rs-kv' },
      h('span', null, `window +${p.frames_ahead} / −${p.frames_behind}, ${p.workers} worker(s), queue ${p.queue_len}/${p.queue_max}`),
      p.enabled ? null : badge('disabled', 'warn')),
    simpleTable(['done', 'items', 'fetched', 'cancelled', 'dropped', 'errors', 'yielded'], [[p.done, p.items, p.items_fetched, p.cancelled, p.dropped, p.errors, p.yielded_to_foreground]], { cls: 'tbl-compact' }),
    (p.running || []).length || (p.queue || []).length
      ? h('div', { class: 'hint mono' }, `running: ${(p.running || []).map((/** @type {any} */ r) => `${r.context}#${r.frame}`).join(', ') || '—'} · queued: ${(p.queue || []).map((/** @type {any} */ r) => `${r.context}#${r.frame}`).join(', ') || '—'}`)
      : h('div', { class: 'hint' }, 'idle'),
    p.last_error ? h('div', { class: 'hint' }, `last error: ${p.last_error}`) : null);
  };

  const renderSystem = () => {
    clear(sysHost);
    const s = st.system || {};
    const ram = s.ram || {};
    sysHost.append(simpleTable(['', 'total', 'free', ''], [
      ['RAM', fmtBytes(ram.total_bytes ?? ram.total), fmtBytes(ram.available_bytes ?? ram.available), ram.source || (s.ram ? '' : 'no probe')],
      ['cache drive', fmtBytes(s.disk && s.disk.total), fmtBytes(s.disk && s.disk.free), st.l1 ? `floor ${fmtBytes(st.l1.min_free_bytes)}` : ''],
      ['backend process', '', '', `RSS ${fmtBytes(s.process_rss_bytes)}`],
    ], { cls: 'tbl-compact' }));
  };

  const renderSources = () => {
    clear(srcHost);
    const src = st.sources || [];
    if (!src.length) { srcHost.append(h('div', { class: 'hint' }, 'No L0 sources configured ([sources.<name>] in config/cache.toml).')); return; }
    srcHost.append(simpleTable(['source', 'kind', 'read-through', 'state'], src.map((/** @type {any} */ s) => {
      const rt = s.read_through;
      return [s.name, s.kind, rt ? `${fmtRate(rt.hit_rate)} hits, ${fmtBytes(rt.fetched_bytes || 0)} fetched` : '—',
        s.configured ? badge('ok', 'tp', s.base_path || '') : badge('not configured', 'warn', (s.needs || []).join('\n'))];
    }), { cls: 'tbl-compact' }));
  };

  const renderLimits = () => {
    clear(limHost);
    if (!lim) return;
    const cur = lim.limits || {};
    const ranges = lim.ranges || {};
    const keys = Object.keys(cur).sort();
    const fields = keys.map((k) => {
      const input = /** @type {HTMLInputElement} */ (h('input', { type: 'number', class: 'num', step: 'any', value: String(edited[k] ?? cur[k]), 'aria-label': k,
        onchange: () => { const v = Number(input.value); if (Number.isFinite(v)) edited[k] = v; renderLimitState(); } }));
      return h('label', { class: 'field rs-limit' }, h('span', { class: 'field-label mono' }, k), input,
        ranges[k] ? h('span', { class: 'hint' }, `${ranges[k][0]}…${ranges[k][1]}`) : null);
    });
    const stateEl = h('div', { class: 'hint rs-limit-state' });
    const save = h('button', { class: 'btn btn-sm', onclick: async () => {
      const patch = limitsPatch(cur, edited);
      const probs = limitsProblems({ ...cur, ...edited }, ranges);
      if (probs.length) { toast(probs.join('; '), 'error'); return; }
      if (!Object.keys(patch).length) { toast('no changes', 'info'); return; }
      try {
        const res = await api.putLimits(patch);
        lim = { ...lim, limits: res.limits };
        edited = {};
        const gp = res.gc_preview && res.gc_preview.would_free;
        toast(`limits saved to ${res.saved_to}${gp && gp.items ? ` — now over the limits by ${fmtBytes(gp.bytes)}: use GC…` : ''}`, gp && gp.items ? 'warn' : 'info');
        load(true);
      } catch (err) { toast(`saving limits failed: ${/** @type {any} */ (err).message || err}`, 'error'); }
    } }, 'Save limits');
    const reset = h('button', { class: 'btn btn-sm', onclick: () => { edited = {}; renderLimits(); } }, 'Reset');
    const renderLimitState = () => {
      const patch = limitsPatch(cur, edited);
      const probs = limitsProblems({ ...cur, ...edited }, ranges);
      stateEl.textContent = probs.length ? probs.join('; ') : Object.keys(patch).length ? `${Object.keys(patch).length} change(s) not saved` : 'saved';
    };
    limHost.append(h('div', { class: 'rs-limits' }, ...fields), h('div', { class: 'rs-dialog-btns' }, save, reset, stateEl));
    renderLimitState();
  };

  const renderAll = () => {
    renderToolbar();
    if (!st) return;
    renderWarnings();
    renderBars();
    renderNamespaces();
    renderDerived();
    renderRuns();
    renderGpuGuard();
    renderPrefetch();
    renderSystem();
    renderSources();
    // the limits editor is rebuilt only when nothing is being edited (live refresh must not eat input)
    if (!Object.keys(edited).length && !limHost.contains(document.activeElement)) renderLimits();
  };

  renderToolbar();
  load();
  return {
    unmount() {
      disposed = true;
      stop();
      if (ctl) ctl.abort();
      if (dialog.open) dialog.close();
    },
  };
}
