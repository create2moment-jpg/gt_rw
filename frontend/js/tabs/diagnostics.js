// @ts-check
/**
 * Diagnostics tab (W26): live health of the backend, extensions, settings, runs, real data, resources, performance,
 * integrations, the guard (level, rejections, timeouts, OOM retries, hang reports with thread stacks) and this
 * browser (JS errors, long tasks, request timeouts, WebGL2, frame-switch timings, automatic adjustments, advisory
 * history). One-click self-test (backend per run: load a frame, analysis, project one point, sensor points; evidence
 * query; settings; browser: frame fetch and a WebGL render check) with progress and Cancel; export JSON without
 * data content.
 */
import { h, clear, downloadBlob } from '../core/util.js';
import { badge, empty, errorBox, loading } from '../components/ui.js';
import { monitor, p50p95 } from '../core/monitor.js';
import { longOp } from '../components/LongOp.js';
import { tray, adjuster } from '../components/AdvisoryTray.js';
import { adjustmentText } from '../core/health.js';
import { createGuardPanel } from './diagnostics_guard.js';
import { GLPoints } from '../components/ext/glPoints.js';
import { labelNode, emojiOn } from '../core/labels.js';
import { stageHistory, STAGES, FAMILIES, stageFamily } from '../core/stages.js';

const GROUP_TITLES = { backend: 'Backend', extensions: 'Extensions', settings: 'Settings', runs: 'Run store', real_data: 'Real data (sample frame per run)',
  resources: 'Resources', performance: 'Performance', integrations: 'Integrations', guard: 'Guard', frontend: 'This browser (as reported)' };
const ICON = { ok: '●', warn: '▲', fail: '✖', skip: '○' };

/** Pure: group checks in display order, failures first inside a group. @param {any[]} checks */
export function groupChecks(checks) {
  const order = Object.keys(GROUP_TITLES);
  /** @type {Map<string, any[]>} */
  const by = new Map();
  for (const c of checks || []) {
    if (!by.has(c.group)) by.set(c.group, []);
    /** @type {any[]} */ (by.get(c.group)).push(c);
  }
  const rank = { fail: 0, warn: 1, ok: 2 };
  return [...by.entries()].sort((a, b) => (order.indexOf(a[0]) + 99) % 99 - (order.indexOf(b[0]) + 99) % 99)
    .map(([id, rows]) => ({ id, title: GROUP_TITLES[/** @type {keyof typeof GROUP_TITLES} */ (id)] || id,
      status: rows.some((r) => r.status === 'fail') ? 'fail' : rows.some((r) => r.status === 'warn') ? 'warn' : 'ok',
      rows: rows.slice().sort((x, y) => (rank[/** @type {keyof typeof rank} */ (x.status)] ?? 3) - (rank[/** @type {keyof typeof rank} */ (y.status)] ?? 3)) }));
}

/** Browser render check: one point through the WebGL2 renderer into a 4x4 canvas, read back. */
export function renderCheck() {
  const t0 = performance.now();
  const gl = GLPoints.get();
  if (!gl) return { step: 'WebGL render', status: 'warn', detail: 'WebGL2 unavailable or disabled: Canvas 2D fallback', ms: 0 };
  const c = document.createElement('canvas');
  c.width = 4; c.height = 4;
  const ctx = /** @type {CanvasRenderingContext2D} */ (c.getContext('2d', { willReadFrequently: true }));
  const ok = gl.render(ctx, 4, 4, [{ xs: new Float32Array([0]), ys: new Float32Array([0]), zs: null, colors: new Uint32Array([0xff0000ff]), visible: new Uint8Array([1]), size: 4 }],
    { mode: 'bev', cx: 0, cy: 0, scale: 1 });
  const px = ctx.getImageData(1, 1, 2, 2).data;
  const red = px[0] > 200 || px[4] > 200 || px[8] > 200 || px[12] > 200;
  return { step: 'WebGL render', status: ok && red ? 'ok' : 'fail', detail: ok && red ? 'one point rendered and read back' : `render ${ok ? 'returned no red pixel' : 'failed (context lost)'}`, ms: Math.round((performance.now() - t0) * 10) / 10 };
}

/** @param {HTMLElement} root @param {import('./registry.js').AppContext} ctx */
export function mount(root, ctx) {
  const ts = ctx.tabState('diagnostics');
  const summary = h('div', { class: 'diag-summary' });
  const opHost = h('div', { class: 'diag-ops' });
  const body = h('div', { class: 'tab-scroll diag-body' });
  const local = h('div', { class: 'diag-local' });
  const guardHost = h('div', { class: 'diag-guard' });
  const guard = createGuardPanel(guardHost, ctx);
  const selfHost = h('div', { class: 'diag-self' });
  const head = h('div', { class: 'tab-head' }, h('h2', null, labelNode('diagnostics', 'Diagnostics')), summary, h('span', { class: 'spacer' }),
    h('button', { class: 'btn', title: 'Run every check (real-data checks read one frame per run)', onclick: () => load(true) }, labelNode('refresh', 'Run checks')),
    h('button', { class: 'btn', title: 'Shallow checks only (no sample frames)', onclick: () => load(false) }, 'Quick'),
    h('button', { class: 'btn', title: 'Load a frame of each run, project one point, query the evidence store, render check', onclick: () => selftest() }, labelNode('selftest', 'Self-test')),
    h('button', { class: 'btn', title: 'Diagnostics bundle for a bug report (no data content)', onclick: () => exportDiag() }, labelNode('export', 'Export JSON')));
  root.append(h('div', { class: 'tab diagnostics' }, head, h('div', { class: 'tab-toolbar' }, opHost), body));
  /** @type {AbortController | null} */ let ctl = null;

  const report = () => ctx.client._send('POST', '/api/diagnostics/client', undefined, monitor.report(), 'json').catch(() => null);

  /** @param {any} c */
  const checkRow = (c) => {
    const extra = c.data && c.data.hangs ? h('details', null, h('summary', null, `${c.data.hangs.length} hang reports (thread stacks)`),
      ...c.data.hangs.map((/** @type {any} */ x) => h('pre', { class: 'mono diag-stack' }, typeof x === 'string' ? x : JSON.stringify(x, null, 2)))) : null;
    const slow = c.id === 'perf.latency' && c.data && c.data.slowest_routes && c.data.slowest_routes.length
      ? h('details', null, h('summary', null, 'slowest routes'), h('table', { class: 'tbl compact' }, h('thead', null, h('tr', null, ...['route', 'n', 'p50 ms', 'p95 ms', 'max ms', '5xx'].map((x) => h('th', null, x)))),
        h('tbody', null, ...c.data.slowest_routes.map((/** @type {any} */ r) => h('tr', null, h('td', { class: 'mono' }, r.route), h('td', null, String(r.count)), h('td', null, String(r.p50_ms)), h('td', null, String(r.p95_ms)), h('td', null, String(r.max_ms)), h('td', null, String(r.errors)))))))
      : null;
    return h('div', { class: `diag-row st-${c.status}`, dataset: { id: c.id } },
      h('span', { class: `diag-icon st-${c.status}`, 'aria-label': c.status }, ICON[/** @type {keyof typeof ICON} */ (c.status)] || '?'),
      h('div', { class: 'diag-main' }, h('div', { class: 'diag-title' }, c.title, c.ms !== undefined ? h('span', { class: 'dim mono' }, ` ${c.ms} ms`) : null),
        h('div', { class: 'diag-detail' }, c.detail), c.hint ? h('div', { class: 'diag-hint' }, `→ ${c.hint}`) : null, extra, slow));
  };

  /** @param {any} d */
  const render = (d) => {
    clear(body);
    clear(summary);
    if (d) {
      summary.append(badge(d.overall.toUpperCase(), d.overall === 'ok' ? 'tp' : d.overall === 'warn' ? 'warn' : 'fp'),
        h('span', { class: 'dim' }, ` ${d.counts.ok} ok · ${d.counts.warn} warn · ${d.counts.fail} fail · ${d.ms} ms · ${d.generated}${d.deep ? '' : ' (quick)'}`));
      ctx.bus.emit('diagnostics-updated', { overall: d.overall });
    }
    body.append(local);
    renderLocal();
    body.append(guardHost);
    guard.render();
    body.append(selfHost);
    if (!d) return;
    for (const g of groupChecks(d.checks)) {
      body.append(h('section', { class: `diag-group st-${g.status}` }, h('h3', null, h('span', { class: `diag-icon st-${g.status}` }, ICON[/** @type {keyof typeof ICON} */ (g.status)]), ` ${g.title}`),
        ...g.rows.map(checkRow)));
    }
  };

  const renderLocal = () => {
    clear(local);
    const fs = p50p95(monitor.frameSwitch);
    const lt = monitor.longtasks;
    const items = [
      ['JS errors', `${monitor.errors.length} errors, ${monitor.rejections.length} unhandled rejections`],
      ['Long tasks (> 50 ms)', `${lt.count} since load, ${monitor.longtasksRecent()} in the last minute, max ${Math.round(lt.max_ms)} ms, total ${Math.round(lt.total_ms)} ms${monitor.PO ? '' : ' (no PerformanceObserver)'}`],
      ['Requests', `${monitor.failed.length} failed, ${monitor.timeouts} client timeouts, ${monitor.retries503} retries after 503, ${monitor.inflight} in flight`],
      ['Frame switch', fs.p50 === null ? 'no frame switch measured yet' : `p50 ${Math.round(fs.p50)} ms, p95 ${Math.round(/** @type {number} */ (fs.p95))} ms (${monitor.frameSwitch.length} switches)`],
      ['WebGL2', monitor.detectWebGL() ? `available (${monitor.webglRenderer}); context lost ${monitor.contextLost}×` : 'not available'],
      ['JS heap', monitor.heap.length ? `${(monitor.heap[monitor.heap.length - 1].bytes / 2 ** 20).toFixed(0)} MB, trend ${((monitor.heapTrend() || 0) / 2 ** 20).toFixed(1)} MB/min` : 'not exposed by this browser'],
    ];
    local.append(h('section', { class: 'diag-group' }, h('h3', null, 'This browser (live)'),
      h('dl', { class: 'kv' }, ...items.flatMap(([k, v]) => [h('dt', null, k), h('dd', null, v)])),
      monitor.errors.length || monitor.rejections.length ? h('details', null, h('summary', null, 'last errors'),
        ...[...monitor.errors, ...monitor.rejections].slice(-8).map((e) => h('div', { class: 'mono diag-stack' }, `${e.message} ${/** @type {any} */ (e).source || ''}`))) : null,
      monitor.failed.length ? h('details', null, h('summary', null, 'failed requests'), ...monitor.failed.slice(-10).map((f) => h('div', { class: 'mono' }, `${f.status} ${f.code || ''} ${f.path}`))) : null));
    // per-stage timing of frame loads (Server-Timing + client stages, core/stages.js)
    const sum = stageHistory.summary();
    const runs = Object.keys(sum);
    const fam = (/** @type {string} */ n) => { const f = /** @type {keyof typeof FAMILIES} */ (stageFamily(n)); return `${emojiOn() ? FAMILIES[f].emoji + ' ' : ''}${(STAGES[n] && STAGES[n].label) || n}`; };
    local.append(h('section', { class: 'diag-group' }, h('h3', null, 'Performance (per stage of each frame: core load + the tab\'s own requests, last frames per run)'),
      runs.length ? h('table', { class: 'tbl compact stage-tbl' },
        h('thead', null, h('tr', null, ...['run', 'frames', 'bottleneck (most frequent)', 'stages p50 / p95 ms'].map((x) => h('th', null, x)))),
        h('tbody', null, ...runs.map((run) => {
          const r = sum[run];
          const top = (/** @type {Record<string, any>} */ m) => Object.entries(m).sort((a, b) => b[1].p50 - a[1].p50).slice(0, 7)
            .map(([n, v]) => `${fam(n)} ${Math.round(v.p50)}/${Math.round(v.p95)}`).join(' · ');
          const ahead = top(r.ahead || {});
          return h('tr', null, h('td', { class: 'mono' }, run), h('td', { class: 'num' }, String(r.frames)),
            h('td', null, r.bottleneck ? `${fam(r.bottleneck)} (${Math.round(100 * r.bottleneck_share)} % of frames)` : '—'),
            h('td', { class: 'mono' }, top(r.stages), ahead ? h('div', { class: 'dim', title: 'read-ahead of other frames while this frame loaded (not part of the frame or its bottleneck)' }, `read-ahead: ${ahead}`) : null));
        })))
        : h('div', { class: 'dim' }, 'No frame load measured yet: switch frames in a tab (stages come from Server-Timing headers and the browser).')));
    const adj = adjuster.events.slice(-12).reverse();
    const hist = tray.history.slice(0, 20);
    local.append(h('section', { class: 'diag-group' }, h('h3', null, 'Advisories and automatic adjustments'),
      h('div', { class: 'dim' }, `guard mode ${adjuster.mode}; ${tray.list().length} open advisories`),
      adj.length ? h('div', null, ...adj.map((e) => h('div', { class: 'mono' }, `${e.when.slice(11, 19)} ${e.state}: ${adjustmentText(e)}`))) : h('div', { class: 'dim' }, 'no automatic adjustment in this browser'),
      hist.length ? h('details', null, h('summary', null, `history (${tray.history.length})`), ...hist.map((a) => h('div', { class: 'mono' },
        `${new Date(a.resolved_at || a.first_seen || Date.now()).toLocaleTimeString()} ${a.resolved_at ? 'resolved' : 'raised'} [${a.severity || 'info'}] ${a.kind === 'adjustment' ? adjustmentText(a) : a.title || a.id}`))) : null));
  };

  /** @param {boolean} deep */
  async function load(deep) {
    if (ctx.client.mode !== 'api') { clear(body); body.append(empty('Diagnostics need the backend', 'Mock mode has no /api/diagnostics.')); return; }
    if (ctl) ctl.abort();
    ctl = new AbortController();
    const signal = ctl.signal;
    if (!ts.last) { clear(body); body.append(loading('Running diagnostics…')); }
    await report();
    try {
      const d = await ctx.client._send('GET', '/api/diagnostics', { deep: deep ? 1 : 0 }, undefined, 'json', signal);
      ts.last = d;
      render(d);
      guard.load();
    } catch (e) {
      if (/** @type {any} */ (e).name === 'AbortError') return;
      clear(body);
      body.append(errorBox(e, () => load(deep)));
    }
  }

  async function selftest() {
    if (ctx.client.mode !== 'api') return;
    clear(selfHost);
    const runs = ((await ctx.client.runs().catch(() => [])) || []).filter((/** @type {any} */ r) => !r.error).map((/** @type {any} */ r) => r.run_id);
    const op = longOp(opHost, 'Self-test', async (signal, progress) => {
      /** @type {any[]} */
      const results = [];
      const total = runs.length + 2;
      for (let i = 0; i < runs.length; i++) {
        if (signal.aborted) throw new DOMException('Aborted', 'AbortError');
        progress(i, total, runs[i]);
        const t0 = performance.now();
        const r = await ctx.client._send('POST', '/api/diagnostics/selftest', undefined, { runs: [runs[i]] }, 'json', signal);
        const run = (r.runs || [])[0];
        if (run) {
          // browser side: fetch the same frame through the API client (JSON decode, cache)
          const f0 = performance.now();
          let fstep;
          try {
            const m = await ctx.client.manifest(runs[i], { signal });
            const seq = (m.sequences || [])[0];
            const fr = seq && seq.frames && seq.frames[0];
            if (fr) await ctx.client.frame(runs[i], seq.id, fr.index, {}, { signal, cache: false });
            fstep = { step: 'browser frame fetch', status: 'ok', detail: seq ? `${seq.id}/${fr && fr.index}` : 'no sequence', ms: Math.round(performance.now() - f0) };
          } catch (e) {
            if (/** @type {any} */ (e).name === 'AbortError') throw e;
            fstep = { step: 'browser frame fetch', status: 'fail', detail: String(/** @type {any} */ (e).message), ms: Math.round(performance.now() - f0) };
          }
          run.steps.push(fstep);
          run.ms = Math.round(performance.now() - t0);
          results.push(run);
        }
        if (i === 0) results.services = r.services;
      }
      progress(runs.length, total, 'render check');
      const rc = renderCheck();
      progress(total, total, 'done');
      return { results, services: /** @type {any} */ (results).services || [], render: rc };
    });
    try {
      const res = await op.done;
      const all = [...res.results.flatMap((/** @type {any} */ r) => r.steps), ...res.services, res.render];
      const failed = all.filter((s) => s.status === 'fail').length;
      monitor.selftest = { at: new Date().toISOString(), failed, steps: all.length };
      report();
      selfHost.append(h('section', { class: `diag-group st-${failed ? 'fail' : 'ok'}` }, h('h3', null, `Self-test: ${failed ? `${failed} failed` : 'all passed'} (${all.length} steps)`),
        h('table', { class: 'tbl compact' }, h('thead', null, h('tr', null, ...['run', 'step', 'status', 'detail', 'ms'].map((x) => h('th', null, x)))),
          h('tbody', null,
            ...res.results.flatMap((/** @type {any} */ r) => r.steps.map((/** @type {any} */ s) => h('tr', { class: `st-${s.status}` }, h('td', { class: 'mono' }, r.run), h('td', null, s.step), h('td', null, s.status), h('td', { class: 'mono' }, s.detail), h('td', null, String(s.ms))))),
            ...[...res.services, res.render].map((s) => h('tr', { class: `st-${s.status}` }, h('td', null, '—'), h('td', null, s.step), h('td', null, s.status), h('td', { class: 'mono' }, s.detail), h('td', null, String(s.ms))))))));
    } catch (e) {
      selfHost.append(h('div', { class: 'note' }, /** @type {any} */ (e).name === 'AbortError' ? 'Self-test cancelled.' : `Self-test failed: ${/** @type {any} */ (e).message}`));
    }
  }

  async function exportDiag() {
    await report();
    const op = longOp(opHost, 'Export', (signal) => ctx.client._send('GET', '/api/diagnostics/export', undefined, undefined, 'json', signal));
    try {
      const doc = await op.done;
      doc.browser_live = monitor.report();
      downloadBlob(`gt_workbench_diagnostics_${new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19)}.json`, JSON.stringify(doc, null, 2), 'application/json');
    } catch (e) {
      if (/** @type {any} */ (e).name !== 'AbortError') ctx.bus.emit('toast', { kind: 'error', message: `export failed: ${/** @type {any} */ (e).message}` });
    }
  }

  if (ts.last) render(ts.last);
  load(true);
  const timer = setInterval(() => { if (!document.hidden) renderLocal(); }, 3000);
  return { unmount() { clearInterval(timer); if (ctl) ctl.abort(); } };
}
