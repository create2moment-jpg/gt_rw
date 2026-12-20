// @ts-check
/**
 * Ref points tab (backend ext/refpoints.py, features/refpoints.md): where do the queries sit in the ego frame? The distribution of
 * q.ref_point per slot group (all / learned / tracked / radar) for the whole run or one sequence: a bird's-eye heatmap with the metric FOV
 * sector edges, range / azimuth / x / y / z histograms (a sequence overlaid on the run), a stats table, the four groups side by side and
 * a per-sequence overview in which outlier sequences stand out. The score filter shows where the confident queries are.
 * Built with DOM nodes and text nodes only (no markup strings). Pure logic: refpoints_logic.js; client: refpoints_api.js; canvas: refpoints_bev.js.
 */
import { h, clear, debounce, downloadBlob, isAbortError } from '../../core/util.js';
import { card, empty, errorBox, loading, segmented, selectEl, simpleTable, badge } from '../../components/ui.js';
import { createChart } from '../../components/charts.js';
import { palette } from '../../core/colors.js';
import { RefPointsApi } from './refpoints_api.js';
import { bevCanvas } from './refpoints_bev.js';
import {
  HIST_KEYS, HIST_TITLES, LABEL, dataKey, jobKey, dataLines, dataParams, fitView, fovRows, fullView, histBars, maxCount, num, overlayBars, overviewRows, pct, pickGroup,
  scaled, scaleMaxima, scopeSeq, shareDistance, sparseCells, statsCsv, statsRows, stripAxis, stripPos, viewState,
} from './refpoints_logic.js';

/** @typedef {import('../registry.js').AppContext} AppContext */

const MAX_DOCS = 6;

/** @param {HTMLElement} root @param {AppContext} ctx */
export function mount(root, ctx) {
  const ts = ctx.tabState('refpoints');
  ts.scope = ts.scope || 'run';
  ts.group = ts.group || 'all';
  ts.scoreMode = ts.scoreMode || 'all';
  ts.customScore = ts.customScore ?? 0.5;
  ts.includeParked = !!ts.includeParked;
  ts.fit = ts.fit ?? true;
  ts.scale = ts.scale || 'group';
  ts.mode = ts.mode || 'log';
  ts.metric = ts.metric || 'range';
  const api = new RefPointsApi(ctx.client.base || '');
  /** @type {Map<string, any>} */ const docs = new Map();
  /** @type {boolean | null} */ let enabled = null;
  /** @type {any} */ let status = null;
  /** @type {any} */ let doc = null;
  /** @type {any} */ let failure = null;
  let busy = false;
  /** @type {AbortController | null} */ let ctl = null;
  /** @type {Array<{destroy?: () => void}>} */ let live = [];
  let disposed = false;
  let gen = 0;

  const toolbar = h('div', { class: 'tab-toolbar rp-toolbar', style: 'flex-wrap:wrap;gap:8px;align-items:center' });
  const main = h('div', { class: 'rp-main' });
  root.append(h('div', { class: 'tab rp-tab' }, toolbar, h('div', { class: 'tab-body tab-scroll' }, main)));

  /** The job of the request in flight (its key and the last status the server sent): cancelled only when the next request needs another job. */
  /** @type {{key: string, job: any} | null} */ let inflight = null;
  /** @param {string | null} nextKey the job key of the next request (null: none) */
  const supersede = (nextKey) => {
    const f = inflight;
    inflight = null;
    if (f && f.job && f.job.cancel_url && f.key !== nextKey && !['done', 'failed', 'cancelled'].includes(f.job.state)) {
      api.fetch(`${api.base}${f.job.cancel_url}`, { method: 'POST' }).catch(() => {});
    }
  };
  /** Aborts the polling of the old request only (never the job: that is supersede()). */
  const abortAll = () => { if (ctl) ctl.abort(); ctl = new AbortController(); return ctl.signal; };
  const destroyLive = () => { for (const l of live) if (l.destroy) l.destroy(); live = []; };
  const st = () => ctx.store.getState();
  const seqs = () => (status && status.sequences) || [];
  const seqNow = () => scopeSeq(ts.scope, st().seq, seqs());
  const params = () => dataParams({ run: st().run || '', seq: seqNow(), scoreMode: ts.scoreMode, runThr: (st().filters || {}).scoreThr ?? 0.3,
    customScore: ts.customScore, includeParked: ts.includeParked });

  const drawToolbar = () => {
    clear(toolbar);
    const hasRadar = !!(status && status.has_radar);
    const thr = (st().filters || {}).scoreThr ?? 0.3;
    toolbar.append(...[
      h('span', { class: 'fb-label' }, 'Run '), h('b', null, st().run || '—'),
      segmented([{ value: 'run', label: 'Whole run' }, { value: 'seq', label: 'One sequence', title: 'The sequence chosen in the header' }], ts.scope,
        (v) => { ts.scope = v; drawToolbar(); load(false); }, 'scope'),
      ts.scope === 'seq' && seqs().length ? selectEl(seqs().map((/** @type {string} */ s) => ({ value: s, label: s })), seqNow(), (v) => ctx.store.set({ seq: v }), { 'aria-label': 'sequence' }) : null,
      h('span', { class: 'fb-label' }, 'Score '),
      segmented([{ value: 'all', label: 'all queries', title: 'Every query, whatever its score' }, { value: 'run', label: `>= ${Number(thr).toFixed(2)}`, title: 'Queries whose final-layer score reaches the run threshold of the header' },
        { value: 'custom', label: 'custom' }], ts.scoreMode, (v) => { ts.scoreMode = v; drawToolbar(); load(false); }, 'score filter'),
      ts.scoreMode === 'custom' ? scoreInput() : null,
      hasRadar ? h('label', { class: 'hint', title: 'Radar slots parked by the radar head (r.prop.parked) sit at the origin; they are left out unless this is on', style: 'margin:0' },
        h('input', { type: 'checkbox', checked: ts.includeParked, onchange: (/** @type {Event} */ e) => { ts.includeParked = /** @type {HTMLInputElement} */ (e.target).checked; load(false); } }), ' include parked radar slots') : null,
      h('button', { class: 'btn btn-sm', disabled: !doc || busy, title: 'Recompute, ignoring the cached result', onclick: () => load(true) }, 'Recompute'),
      h('button', { class: 'btn btn-ghost btn-sm', disabled: !doc || !doc.detail, title: 'The stats table of this scope as CSV',
        onclick: () => doc && downloadBlob(`refpoints_${doc.run}${doc.scope ? `_${doc.scope}` : ''}.csv`, statsCsv(statsRows(doc.detail, doc.groups)), 'text/csv') }, 'Export stats (CSV)')].filter(Boolean));
  };

  const scoreInput = () => {
    const el = /** @type {HTMLInputElement} */ (h('input', { type: 'number', class: 'num', min: 0, max: 1, step: 0.05, value: String(ts.customScore), 'aria-label': 'minimum score', style: 'width:64px' }));
    el.addEventListener('change', () => { const v = Number(el.value); if (Number.isFinite(v)) { ts.customScore = Math.min(1, Math.max(0, v)); load(false); } });
    return el;
  };

  /** @param {string} msg */
  const busyView = (msg) => { destroyLive(); clear(main); main.append(h('div', null, loading(msg), h('div', { class: 'hint rp-progress' }))); };

  const groupBar = () => segmented(doc.groups.map((/** @type {any} */ g) => ({ value: g.id, label: g.label, title: g.hint })), pickGroup(ts.group, doc.groups),
    (v) => { ts.group = v; render(); }, 'slot group');

  const optionsBar = () => h('span', { class: 'rp-options', style: 'display:inline-flex;gap:8px;align-items:center;flex-wrap:wrap' },
    h('label', { class: 'hint', style: 'margin:0' }, 'view ', segmented([{ value: 'fit', label: 'fit to data' }, { value: 'full', label: 'full range' }], ts.fit ? 'fit' : 'full', (v) => { ts.fit = v === 'fit'; render(); }, 'view')),
    h('label', { class: 'hint', style: 'margin:0' }, 'colour ', segmented([{ value: 'log', label: 'log' }, { value: 'linear', label: 'linear' }], ts.mode, (v) => { ts.mode = v; render(); }, 'colour scale')),
    h('label', { class: 'hint', style: 'margin:0' }, 'compare groups ', segmented([{ value: 'group', label: 'own scale' }, { value: 'shared', label: 'share of points, one scale', title: 'Colour = share of the group\'s points per cell on one scale for all groups' }], ts.scale, (v) => { ts.scale = v; render(); }, 'multiples scale')));

  /** @param {string} seq */
  const goSeq = (seq) => {
    ts.scope = 'seq';
    if (st().seq === seq) { drawToolbar(); load(false); } else ctx.store.set({ seq });   // the subscription below loads it
  };

  const scopeName = () => (doc.scope ? `sequence ${doc.scope}` : 'whole run');

  /** @param {any} g the group entry @param {number} maxW @param {number} maxH @param {any} view @param {number} vmax @param {boolean} shared */
  const bevOf = (g, maxW, maxH, view, vmax, shared) => {
    const d = doc.detail[g.id];
    const raw = sparseCells(d.bev, doc.grid);
    return bevCanvas({ cells: shared ? scaled(raw, d.n, 'shared') : raw, rawCells: raw, n: d.n, bin: doc.grid.bin_m, view, vmax, mode: ts.mode, sectors: doc.sectors,
      title: g.label, maxW, maxH });
  };

  const viewFor = (/** @type {string[]} */ ids) => (ts.fit ? fitView(ids.map((id) => sparseCells(doc.detail[id].bev, doc.grid)), doc.grid) : fullView(doc.grid));

  const mainCard = () => {
    const gid = pickGroup(ts.group, doc.groups);
    const g = doc.groups.find((/** @type {any} */ x) => x.id === gid);
    const d = doc.detail[gid];
    const cells = sparseCells(d.bev, doc.grid);
    const view = viewFor([gid]);
    const sectorNames = Object.keys(doc.sectors || {});
    const fov = fovRows(doc.detail, [g], sectorNames)[0];
    const stat = simpleTable(['metric', 'mean', 'std', 'p5', 'p50', 'p95'], statsRows(doc.detail, [g]).map((r) => [r.metric, num(r.mean), num(r.std), num(r.p5), num(r.p50), num(r.p95)]));
    const body = d.n > 0 && !d.bev ? empty('No heatmap stored for this sequence', 'The stored result is limited (setting refpoints.max_bev_entries); the histograms and stats of this sequence are complete, the whole-run heatmap is shown with "Whole run".')
      : d.n === 0 ? empty('No reference point in this group', 'The filters leave no query here (score filter, parked radar slots, or the group is empty in this scope).')
      : h('div', { style: 'display:flex;gap:16px;flex-wrap:wrap;align-items:flex-start' },
        bevOf(g, 560, 620, view, Math.max(maxCount(cells), 1), false),
        h('div', { style: 'flex:1;min-width:280px' },
          h('div', null, h('b', null, d.n.toLocaleString()), ` points${d.outside ? `, ${d.outside.toLocaleString()} outside the grid (counted in the histograms only)` : ''}`),
          stat,
          sectorNames.length ? h('div', { class: 'hint' }, 'Inside the FOV sectors: ', ...sectorNames.flatMap((s, i) => [i ? ', ' : '', h('b', null, s), ` ${pct(fov.shares[i])}`])) : null,
          h('div', { class: 'hint' }, 'Percentiles are interpolated inside a histogram bin (error below the bin width); mean and std are exact. Dashed amber lines: edges of the metric FOV sectors.')));
    return card(`Where the queries are: ${g.label}`, [h('div', { style: 'margin-bottom:6px' }, groupBar(), ' ', optionsBar()), h('div', { class: 'hint' }, g.hint), body],
      { kind: 'measured', subtitle: `${scopeName()}, ${doc.frames.with_ref} frames` });
  };

  const multiplesCard = () => {
    const ids = doc.groups.map((/** @type {any} */ g) => g.id);
    const view = viewFor(ids);
    const sets = ids.map((/** @type {string} */ id) => ({ cells: sparseCells(doc.detail[id].bev, doc.grid), n: doc.detail[id].n }));
    const maxima = scaleMaxima(sets, ts.scale);
    const grid = h('div', { style: 'display:flex;gap:12px;flex-wrap:wrap;align-items:flex-start' });
    doc.groups.forEach((/** @type {any} */ g, k) => {
      const d = doc.detail[g.id];
      grid.append(h('div', null, h('div', { class: 'fb-label' }, `${g.label} (${d.n.toLocaleString()})`),
        d.n && d.bev ? bevOf(g, 300, 520, view, Math.max(maxima[k], 1e-9), ts.scale === 'shared') : empty(d.n ? 'no heatmap stored' : 'no points')));
    });
    return card('Groups side by side', [grid, h('div', { class: 'hint' }, ts.scale === 'shared' ? 'One colour scale: the share of a group\'s points per cell, so a sparse group is not drawn as dense as a big one.' : 'Each group has its own colour scale (the busiest cell of the group is the brightest).')],
      { kind: 'measured', subtitle: scopeName() });
  };

  const histCard = () => {
    const gid = pickGroup(ts.group, doc.groups);
    const g = doc.groups.find((/** @type {any} */ x) => x.id === gid);
    const d = doc.detail[gid];
    const ref = doc.reference && doc.reference[gid];
    const pal = palette();
    const host = h('div', { style: 'display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:8px' });
    const dists = [];
    for (const key of HIST_KEYS) {
      const spec = doc.grid.hists[key];
      const t = HIST_TITLES[key];
      const cell = h('div');
      host.append(cell);
      if (!d.n) continue;
      if (ref) {
        const o = overlayBars(d.hist[key], ref.hist[key], spec);
        dists.push(`${t.title.split(' ')[0].toLowerCase()} ${(shareDistance(o.seq, o.run) * 100).toFixed(0)} %`);
        live.push(createChart(cell, 'bar', { labels: o.labels, series: [{ name: doc.scope, values: o.seq, color: pal.accent }, { name: 'whole run', values: o.run, color: pal.textDim }],
          fmt: (v) => `${v.toFixed(1)} %` }, { height: 150, title: `${t.title} (${t.unit}), % of points` }));
      } else {
        const b = histBars(d.hist[key], spec);
        live.push(createChart(cell, 'bar', { labels: b.labels, series: [{ name: g.label, values: b.share, color: pal.accent }], fmt: (v) => `${v.toFixed(1)} %` },
          { height: 150, title: `${t.title} (${t.unit}), % of points`, legend: false }));
      }
    }
    return card(`Histograms: ${g.label}`, [host, ref && d.n ? h('div', { class: 'hint' }, `Bars: ${doc.scope} against the whole run, each as a share of its own points. Distance between the two distributions (half the summed absolute difference, 0 % = same, 100 % = disjoint): ${dists.join(', ')}.`)
      : h('div', { class: 'hint' }, 'Bars are the share of the group\'s points per bin; points outside the plotted range count in the share but are not drawn. Choose "One sequence" to overlay a sequence on the run.')],
    { kind: 'measured', subtitle: scopeName() });
  };

  const overviewCard = () => {
    const gid = pickGroup(ts.group, doc.groups);
    const metric = ts.metric;
    const rows = overviewRows(doc.overview, doc.run_overview, gid, metric);
    const [lo, hi] = stripAxis(rows);
    const unit = 'm';
    const strip = (/** @type {any} */ r) => {
      const p = stripPos(r, lo, hi);
      return h('div', { style: 'position:relative;height:12px;min-width:220px;background:var(--bg-3);border-radius:2px' }, p ? [
        h('div', { title: `p5 ${num(r.p5)} .. p95 ${num(r.p95)} ${unit}`, style: `position:absolute;top:3px;height:6px;left:${p.left}%;width:${p.width}%;background:${r.outlier ? 'var(--warn)' : 'var(--accent)'};opacity:.7;border-radius:2px` }),
        h('div', { title: `median ${num(r.p50)} ${unit}`, style: `position:absolute;top:0;height:12px;width:2px;left:${p.mid}%;background:var(--text)` })] : null);
    };
    const sectorNames = Object.keys(doc.sectors || {});
    const table = simpleTable(['sequence', 'frames', 'points', `${metric} p5 .. p95 (median |)`, 'p5', 'p50', 'p95', ...sectorNames.map((s) => `in ${s}`), ''],
      rows.map((r) => [r.isRun ? h('b', null, r.seq) : h('button', { class: 'link', title: 'Show this sequence', onclick: () => goSeq(r.seq) }, r.seq),
        r.frames, r.n.toLocaleString(), strip(r), num(r.p5), num(r.p50), num(r.p95), ...sectorNames.map((s) => pct(r.fov[s])), r.outlier ? badge('outlier', 'fn', 'Median far from the other sequences (median absolute deviation rule)') : '']));
    return card('Per sequence', [h('div', { style: 'margin-bottom:6px' }, h('span', { class: 'fb-label' }, 'metric '),
      segmented(['range', 'x', 'y', 'z'].map((k) => ({ value: k, label: k })), metric, (v) => { ts.metric = v; render(); }, 'overview metric'), ' ', h('span', { class: 'hint' }, `group: ${doc.groups.find((/** @type {any} */ g) => g.id === gid).label}`)),
    table, h('div', { class: 'hint' }, 'Bar: p5 to p95 of the metric of the sequence, tick: median, all on one axis. "outlier": the sequence median is more than 3.5 robust deviations from the median of the sequences (needs at least 4 sequences). Click a sequence to look at it.')],
    { kind: 'measured', subtitle: `${doc.overview.length} sequences` });
  };

  function render() {
    destroyLive();
    clear(main);
    const vs = viewState({ run: st().run, enabled, status, data: doc, error: failure, busy });
    if (vs.kind === 'no_run') { main.append(empty('Choose a run', vs.text)); return; }
    if (vs.kind === 'off') { main.append(empty('Switched off', vs.text)); return; }
    if (vs.kind === 'error') { main.append(errorBox(failure, () => load(false))); return; }
    if (vs.kind === 'no_tensors') { main.append(empty('No tensors in this run', vs.text)); return; }
    if (vs.kind === 'loading') { main.append(loading(vs.text)); return; }
    main.append(h('div', { class: 'hint', style: 'margin:0 0 6px' }, LABEL, '. ', ...dataLines(doc).map((l) => h('div', null, l))),
      mainCard(), multiplesCard(), histCard(), overviewCard());
  }

  /** @param {boolean} force */
  async function load(force) {
    const run = st().run;
    if (!run || !status || status.tensors === false || enabled === false) { drawToolbar(); render(); return; }
    const p = params();
    const key = dataKey(p);
    drawToolbar();
    if (!force && docs.has(key)) {
      // a cached answer: a slower request still in flight must not overwrite it (bump gen, stop it)
      ++gen; supersede(jobKey(p)); abortAll(); inflight = null;
      doc = docs.get(key); failure = null; busy = false; drawToolbar(); render(); return;
    }
    const my = ++gen;
    supersede(jobKey(p) + (force ? '|force' : ''));
    const signal = abortAll();
    const mine = { key: jobKey(p) + (force ? '|force' : ''), job: null };
    inflight = mine;
    failure = null;
    busy = true;
    doc = null;
    busyView('Reference points');
    try {
      const res = await api.data(force ? { ...p, force: 1 } : p, { signal, onJob: (/** @type {any} */ job) => {
        mine.job = job;
        const pr = (job && job.progress) || {};
        const el = main.querySelector('.rp-progress');
        if (el) el.textContent = `${job.state}${pr.total ? ` ${pr.done}/${pr.total} chunks` : ''}`;
      } });
      if (my !== gen || disposed) return;
      if (inflight === mine) inflight = null;
      doc = res;
      docs.set(key, res);
      while (docs.size > MAX_DOCS) docs.delete(/** @type {string} */ (docs.keys().next().value));
    } catch (e) {
      if (my !== gen || isAbortError(e) || disposed) return;
      failure = e;
    }
    busy = false;
    drawToolbar();
    render();
  }

  /** The run changed: ask what it can show (cheap), then load. */
  async function reset() {
    const run = st().run;
    doc = null; failure = null; status = null; docs.clear();
    const my = ++gen;
    supersede(null);
    const signal = abortAll();
    drawToolbar();
    if (!run) { render(); return; }
    busyView('Checking the run');
    try {
      const info = await api.info({ signal });
      if (my !== gen || disposed) return;
      enabled = !(info && info.enabled === false);
      if (enabled) status = await api.status(run, { signal });
    } catch (e) {
      if (my !== gen || isAbortError(e) || disposed) return;
      failure = e;
    }
    if (my !== gen || disposed) return;
    drawToolbar();
    if (failure || !enabled) { render(); return; }
    await load(false);
  }

  const unsubRun = ctx.store.subscribe(() => { if (!disposed) reset(); }, (s) => s.run);
  const unsubSeq = ctx.store.subscribe(() => { if (!disposed && status && ts.scope === 'seq') { drawToolbar(); load(false); } }, (s) => s.seq);
  const thrChanged = debounce(() => { if (!disposed && status && ts.scoreMode === 'run') { drawToolbar(); load(false); } }, 400);   // a slider drag is many changes
  const unsubThr = ctx.store.subscribe(() => thrChanged(), (s) => (s.filters || {}).scoreThr);
  reset();
  return {
    unmount() {
      disposed = true;
      gen++;
      thrChanged.cancel();
      if (ctl) ctl.abort();      // stops the polling only; the job runs on (nothing is cancelled here)
      for (const u of [unsubRun, unsubSeq, unsubThr]) if (typeof u === 'function') u();
      destroyLive();
      clear(root);
    },
  };
}
