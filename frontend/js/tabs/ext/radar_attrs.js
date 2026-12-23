// @ts-check
/**
 * Radar attributes tab (backend ext/radar_attrs.py, features/radar_attributes.md): which radar attributes separate water
 * spray and vegetation false positives from real objects? Compares two groups of boxes (default FP vs TP pedestrians; without
 * ground truth a selection vs the other detections) over the whole run: ranking by separability with a sequence-bootstrap
 * interval, distributions (CDF / histogram) per range bin, scatter and per-track time series that open the Sensor Player at
 * the frame, and hypothesis presets (provisional thresholds, always shown next to the control group's hit rate).
 * Debug fields are capture-only (not model input) and are labelled so. Built with DOM nodes and text nodes only (no markup strings).
 * Pure logic: radar_attrs_logic.js; client: radar_attrs_api.js.
 */
import { h, clear, downloadBlob, isAbortError } from '../../core/util.js';
import { card, empty, errorBox, loading, badge, selectEl, segmented, simpleTable } from '../../components/ui.js';
import { createChart } from '../../components/charts.js';
import { DataTable } from '../../components/DataTable.js';
import { ScatterPlot } from '../../components/ext/ScatterPlot.js';
import { RadarAttrsApi } from './radar_attrs_api.js';
import { nextEmpty } from '../_shared.js';
import {
  DEBUG_LABEL, DEFAULT_VIEWS, HYPOTHESIS_LABEL, binRows, distAttrs, distSpec, fmt, groupOptions, candidateLines, noteItems, parseSelection, pct,
  featureTitle, playerPatch, pointsQuery, presetRows, rankingMarkdown, rankingRows, scatterData, summaryBody, summaryKey, trackNames, trackSpec,
} from './radar_attrs_logic.js';

/** @typedef {import('../registry.js').AppContext} AppContext */

/** @param {HTMLElement} root @param {AppContext} ctx */
export function mount(root, ctx) {
  const ts = ctx.tabState('radar_attrs');
  ts.view = ts.view || 'ranking';
  ts.unit = ts.unit || 'boxes';
  ts.a = ts.a ?? '';
  ts.b = ts.b ?? '';
  ts.where = ts.where ?? '';
  ts.selText = ts.selText ?? '';
  ts.selection = ts.selection || [];
  const api = new RadarAttrsApi(ctx.client.base || '');
  /** @type {any} */ let cat = null;
  /** @type {any} */ let doc = null;
  /** @type {string | null} */ let docKey = null;
  /** @type {AbortController | null} */ let ctl = null;
  /** @type {Array<{destroy?: () => void}>} */
  let live = [];
  let disposed = false;
  let gen = 0;
  let trackGen = 0;   // newest track request; bumped by every re-render too, so a late answer never draws

  const toolbar = h('div', { class: 'tab-toolbar radar-attrs-toolbar' });
  const main = h('div', { class: 'radar-attrs-main' });
  root.append(h('div', { class: 'tab radar-attrs' }, toolbar, h('div', { class: 'tab-body tab-scroll' }, main)));

  const abortAll = () => { if (ctl) ctl.abort(); ctl = new AbortController(); return ctl.signal; };
  const destroyLive = () => { trackGen++; for (const l of live) if (l.destroy) l.destroy(); live = []; trackChart = null; };
  /** @type {{destroy?: () => void} | null} the Track-view series chart (also in `live`); replaced on every track load */
  let trackChart = null;
  const dropTrackChart = () => { if (trackChart && trackChart.destroy) trackChart.destroy(); live = live.filter((l) => l !== trackChart); trackChart = null; };
  /** @param {string} msg */
  const busy = (msg) => { destroyLive(); clear(main); main.append(h('div', null, loading(msg), h('div', { class: 'hint radar-attrs-progress' }))); };
  /** @param {any} err */
  const fail = (err) => { destroyLive(); clear(main); main.append(errorBox(err, load)); };
  const run = () => ctx.store.getState().run;

  // ------------------------------------------------------------------ toolbar
  const drawToolbar = () => {
    clear(toolbar);
    const sensors = (cat && cat.sensors) || [];
    const opts = doc ? groupOptions(doc) : [];
    const groupSel = (/** @type {string} */ key, /** @type {string} */ label) => h('label', { class: 'field' }, h('span', { class: 'fb-label' }, label),
      selectEl(opts.length ? opts : [{ value: ts[key], label: ts[key] || 'default' }], ts[key] || (doc && doc.params[key === 'a' ? 'a' : 'b']) || '',
        (v) => { ts[key] = v; load(); }, { 'aria-label': `group ${label}` }));
    const where = /** @type {HTMLInputElement} */ (h('input', { class: 'input input-sm', value: ts.where, placeholder: 'where: n_pts:3:;range_m::40', 'aria-label': 'box filter', title: 'field:min:max;... over the per-box features (applies to the box tables)' }));
    where.addEventListener('change', () => { ts.where = where.value; load(); });
    toolbar.append(...[
      segmented(DEFAULT_VIEWS, ts.view, (v) => { ts.view = v; render(); }, 'Radar attributes view'),
      sensors.length > 1 ? h('label', { class: 'field' }, h('span', { class: 'fb-label' }, 'sensor'),
        selectEl(sensors.map((/** @type {any} */ s) => ({ value: s.id, label: s.id })), ts.sensor || sensors[0].id, (v) => { ts.sensor = v; load(); })) : null,
      groupSel('a', 'A'), groupSel('b', 'B'), where,
      h('button', { class: 'btn btn-sm', title: 'Recompute with the current parameters', onclick: () => load(true) }, 'Recompute')].filter((x) => x));
  };

  // ------------------------------------------------------------------ shared pieces
  const labels = () => h('div', { class: 'radar-attrs-labels' },
    badge('hypothesis', 'hyp', HYPOTHESIS_LABEL), ' ', badge('debug', 'neutral', DEBUG_LABEL), ' ',
    h('span', { class: 'hint' }, `A = ${doc.params.a}, B = ${doc.params.b}; ${doc.params.unit} compared. Separation 0.5 = none, 1 = perfect.`));

  const noteBlock = () => {
    const items = noteItems(doc, cat);
    if (!items.length) return null;
    return h('div', { class: 'radar-attrs-notes', role: 'note' }, items.map((n) => h('div', { class: n.kind === 'warn' ? 'player-warn' : 'hint' }, n.text)));
  };

  const selectionEditor = () => {
    if (!doc || doc.mode !== 'nogt') return null;
    const ta = /** @type {HTMLTextAreaElement} */ (h('textarea', { class: 'input', rows: '3', 'aria-label': 'selection', placeholder: 'seq_0001:0-39:10   (sequence:first-last frame:track id)' }));
    ta.value = ts.selText;
    const bad = h('span', { class: 'hint' });
    return card('Selection (no ground truth in this run)', [ta, h('button', { class: 'btn btn-sm', onclick: () => {
      const p = parseSelection(ta.value);
      bad.textContent = p.bad.length ? `not understood: ${p.bad.join(' | ')}` : '';
      if (p.bad.length) return;
      ts.selText = ta.value; ts.selection = p.items; ts.a = ''; load(true);
    } }, 'Apply'), bad], { kind: 'observation', subtitle: 'tracks of interest, e.g. a suspected vegetation FP' });
  };

  // ------------------------------------------------------------------ views
  const rankingView = () => {
    const rows = rankingRows(doc, { debugOnly: !!ts.debugOnly });
    const host = h('div', { class: 'radar-attrs-table' });
    const table = new DataTable(host, {
      columns: [
        { key: 'rank', label: '#', width: 40, align: 'right' },
        { key: 'attr', label: 'attribute', width: 'minmax(180px, 2fr)', render: (/** @type {any} */ r) => h('span', { title: featureTitle(r.attr) }, r.attr, ' ', r.model_input ? badge('model input', 'ok', 'a column of the radar points the model reads') : badge('debug', 'neutral', DEBUG_LABEL)) },
        { key: 'sep', label: 'separation', width: 90, align: 'right', format: (/** @type {any} */ v) => fmt(v) },
        { key: 'auroc', label: 'AUROC', width: 70, align: 'right', format: (/** @type {any} */ v) => fmt(v) },
        { key: 'ci', label: 'CI (sequences)', width: 120, align: 'right', sortable: false },
        { key: 'ks', label: 'KS', width: 60, align: 'right', format: (/** @type {any} */ v) => fmt(v) },
        { key: 'direction', label: 'direction', width: 90 },
        { key: 'best_bin', label: 'best range bin', width: 120, sortable: false },
        { key: 'n_a', label: 'n A', width: 60, align: 'right' }, { key: 'n_b', label: 'n B', width: 60, align: 'right' },
      ],
      getId: (/** @type {any} */ r) => r.attr, ariaLabel: 'attribute ranking', sort: { key: 'sep', dir: -1 }, searchPlaceholder: 'Filter attributes…',
      onActivate: (/** @type {any} */ r) => { ts.distAttr = r.attr; ts.view = 'dist'; drawToolbar(); render(); },
      toolbar: [h('label', { class: 'field' }, h('input', { type: 'checkbox', checked: !!ts.debugOnly, onchange: (/** @type {Event} */ e) => { ts.debugOnly = /** @type {HTMLInputElement} */ (e.target).checked; render(); } }), ' debug fields only')],
    });
    live.push(table);
    table.setRows(rows);
    const lines = candidateLines(doc);
    return h('div', null,
      card('Ranking by separability', [labels(), host,
        h('div', { class: 'hint' }, 'Double-click (Enter) a row for its distribution. The interval resamples whole sequences; with fewer than 5 sequences it is n/a and a "stable" mark cannot be given.')], { kind: 'hypothesis', subtitle: `${doc.separability.ci.available ? `${doc.separability.ci.sequences} sequences` : 'CI n/a'}` }),
      card('Candidates for a new dataset', lines.length ? h('ul', null, lines.map((l) => h('li', null, l))) : h('div', { class: 'dim' }, 'No debug field separates these groups stably (needs >= 5 sequences and a stable interval).'),
        { kind: 'hypothesis', subtitle: 'debug fields only; the model does not read them today' }),
      h('div', null, h('button', { class: 'btn btn-ghost', onclick: () => downloadBlob(`radar_attrs_${doc.run}.md`, rankingMarkdown(doc), 'text/markdown') }, 'Export ranking (Markdown)')));
  };

  const distView = () => {
    const attrs = distAttrs(doc, ts.unit);
    if (!attrs.length) return empty('No distributions', 'The groups have no rows for this unit.');
    const attr = attrs.includes(ts.distAttr) ? ts.distAttr : attrs[0];
    ts.distAttr = attr;
    const mode = ts.distMode || 'cdf';
    const spec = distSpec(doc, ts.unit, attr, mode);
    const bins = binRows(doc, attr);
    const chartHost = h('div');
    const body = h('div', null, labels(),
      h('div', { class: 'tab-toolbar' },
        selectEl(attrs.map((a) => ({ value: a, label: a })), attr, (v) => { ts.distAttr = v; render(); }, { 'aria-label': 'attribute' }),
        segmented([{ value: 'cdf', label: 'CDF' }, { value: 'hist', label: 'Histogram' }], mode, (v) => { ts.distMode = v; render(); }, 'chart type'),
        segmented([{ value: 'boxes', label: 'per box' }, { value: 'points', label: 'per point' }], ts.unit, (v) => { ts.unit = v; render(); }, 'unit')),
      chartHost);
    if (spec) {
      const kind = mode === 'cdf' && !spec.integer ? 'line' : 'bar';
      const cs = kind === 'line' ? { xLabels: spec.labels, series: spec.series, yMin: 0, yMax: 1 } : { labels: spec.labels, series: spec.series };
      live.push(createChart(chartHost, kind, /** @type {any} */ (cs), { height: 240, title: `${attr} (${ts.unit}); ${mode === 'cdf' ? 'cumulative share' : 'share per bin'}` }));
    }
    body.append(bins.length ? simpleTable(['range bin', 'n A', 'n B', 'AUROC', 'separation', 'KS', 'CI', 'direction'],
      bins.map((/** @type {any} */ r) => [r.bin, r.n_a, r.n_b, fmt(r.auroc), fmt(r.sep), fmt(r.ks), r.ci ? `${fmt(r.ci[0])} .. ${fmt(r.ci[1])}` : 'n/a', r.direction])) : null);
    return card(`Distribution of ${attr}`, body, { kind: 'observation' });
  };

  /** @type {Array<{seq: string, frame: number, id: number, group: string}>} */
  let scatterMeta = [];
  const scatterView = () => {
    const attrs = (doc.scatter && doc.scatter[ts.unit === 'points' ? 'point_cols' : 'box_cols']) || [];
    const names = attrs.filter((/** @type {string} */ c) => !['seq', 'frame', 'track', 'id', 'idx'].includes(c));
    ts.sx = names.includes(ts.sx) ? ts.sx : (names.includes('range_m') ? 'range_m' : names[0]);
    ts.sy = names.includes(ts.sy) ? ts.sy : (doc.snr_field && names.includes(doc.snr_field) ? doc.snr_field : names[1] || names[0]);
    const host = h('div');
    const status = h('div', { class: 'hint' }, 'Loading points…');
    const sel = (/** @type {string} */ key, /** @type {string} */ label) => h('label', { class: 'field' }, h('span', { class: 'fb-label' }, label),
      selectEl(names.map((/** @type {string} */ a) => ({ value: a, label: a })), ts[key], (v) => { ts[key] = v; render(); }, { 'aria-label': label }));
    const body = h('div', null, labels(),
      h('div', { class: 'tab-toolbar' }, sel('sx', 'x'), sel('sy', 'y'),
        segmented([{ value: 'boxes', label: 'per box' }, { value: 'points', label: 'per point' }], ts.unit, (v) => { ts.unit = v; render(); }, 'unit')),
      host, status, h('div', { class: 'hint' }, 'Click a point to open the Sensor Player at that frame.'));
    const plot = new ScatterPlot(host, { height: 320, onPick: (p) => {
      const m = scatterMeta[p.i];
      if (m && m.seq) ctx.navigate('player', playerPatch(m.seq, m.frame));
    } });
    live.push(plot);
    const sig = ctl ? ctl.signal : undefined;
    const my = gen;
    api.points(/** @type {string} */ (run()), pointsQuery(ts, { x: ts.sx, y: ts.sy, unit: ts.unit, max: 3000 }), { signal: sig })
      .then((res) => {
        if (disposed || my !== gen) return;
        const sc = scatterData(res);
        scatterMeta = sc.meta;
        plot.setData(sc.data);
        status.textContent = sc.data ? `${sc.data.n} points shown` : 'no points';
      }).catch((e) => { if (!isAbortError(e) && !disposed) status.textContent = `points failed: ${e && e.message ? e.message : e}`; });
    return card(`${ts.sy} vs ${ts.sx}`, body, { kind: 'observation' });
  };

  const presetView = () => {
    const rows = presetRows(doc);
    if (!rows.length) return empty('No hypothesis presets', 'This run offers none.');
    return h('div', null, labels(), ...rows.map((p) => card(p.label, [
      h('p', null, p.hypothesis),
      h('div', { class: 'radar-attrs-verdict' }, p.applicable ? p.verdict : 'not applicable to this run'),
      p.applicable ? simpleTable(['group', 'boxes', 'hit', 'rate'], p.hits.map((x) => [x.group + (p.target && x.group === p.target.group ? ' (target)' : p.control && x.group === p.control.group ? ' (control)' : ''), x.n, x.hit, pct(x.rate)])) : null,
      h('div', { class: 'mono hint' }, `where ${p.where}`),
      ...p.notes.map((n) => h('div', { class: 'hint' }, n)),
      h('div', null, h('button', { class: 'btn btn-sm', title: 'Use this rule as the box filter of the other views', onclick: () => { ts.where = p.where; drawToolbar(); load(); } }, 'Apply as filter')),
    ], { kind: 'hypothesis', subtitle: HYPOTHESIS_LABEL })));
  };

  const trackView = () => {
    const host = h('div');
    const seqIn = /** @type {HTMLInputElement} */ (h('input', { class: 'input input-sm', value: ts.trSeq || (doc.sequences[0] || ''), 'aria-label': 'sequence' }));
    const idIn = /** @type {HTMLInputElement} */ (h('input', { class: 'input input-sm', value: ts.trId ?? '', placeholder: 'track id', 'aria-label': 'track id' }));
    const kindSel = selectEl([{ value: 'det', label: 'detection track' }, { value: 'gt', label: 'ground-truth track (FN)' }], ts.trKind || 'det', (v) => { ts.trKind = v; go(); }, { 'aria-label': 'track kind' });
    const go = () => { ts.trSeq = seqIn.value.trim(); ts.trId = idIn.value.trim(); loadTrack(host); };
    idIn.addEventListener('change', go);
    seqIn.addEventListener('change', go);
    const body = h('div', null, labels(), h('div', { class: 'tab-toolbar' }, h('label', { class: 'field' }, 'sequence ', seqIn), h('label', { class: 'field' }, 'track ', idIn), kindSel,
      h('button', { class: 'btn btn-sm', onclick: go }, 'Show')), host,
    h('div', { class: 'hint' }, 'Per-frame box features and the median of every radar field inside the track\'s box; a frame without points has no value.'));
    if (ts.trId !== undefined && ts.trId !== '') loadTrack(host);
    else host.append(h('div', { class: 'dim' }, 'Enter a sequence and a track id (a FP track from the ranking or the Sensor Player).'));
    return card('Track time series', body, { kind: 'observation' });
  };

  /** @param {HTMLElement} host */
  const loadTrack = (host) => {
    dropTrackChart();
    clear(host); host.append(loading('Loading track…'));
    const my = ++trackGen;
    api.track(/** @type {string} */ (run()), { sensor: doc.sensor, seq: ts.trSeq, track: ts.trId, kind: ts.trKind || 'det', dist_thr: doc.params.dist_thr, score_thr: doc.params.score_thr }, { signal: ctl ? ctl.signal : undefined })
      .then((tr) => {
        if (disposed || my !== trackGen) return;
        dropTrackChart();
        clear(host);
        const names = trackNames(tr);
        const pick = names.includes(ts.trName) ? ts.trName : (doc.snr_field && names.includes(doc.snr_field) ? doc.snr_field : names[0]);
        ts.trName = pick;
        host.append(h('div', { class: 'tab-toolbar' }, selectEl(names.map((n) => ({ value: n, label: n })), pick, (v) => { ts.trName = v; loadTrack(host); }, { 'aria-label': 'series' }),
          h('span', { class: 'hint' }, `groups: ${Array.from(new Set(tr.groups || [])).join(', ') || '—'}`),
          h('button', { class: 'btn btn-sm', onclick: () => ctx.navigate('player', playerPatch(ts.trSeq, (tr.frames || [0])[0])) }, 'Open in Sensor Player')));
        const spec = trackSpec(tr, pick);
        if (spec) { trackChart = createChart(host, 'line', /** @type {any} */ (spec), { height: 220, title: `${pick} per frame (${ts.trSeq}, track ${ts.trId})` }); live.push(trackChart); }
      }).catch((e) => { if (!isAbortError(e) && !disposed && my === trackGen) { clear(host); host.append(errorBox(e)); } });
  };

  // ------------------------------------------------------------------ load / render
  function render() {
    destroyLive();
    clear(main);
    if (!run()) { main.append(nextEmpty(ctx, 'capture')); return; }
    if (cat && !cat.sensors.length) { main.append(empty('No radar sensor', 'This run has no radar point sensor to analyse.')); return; }
    if (!doc) return;
    const views = /** @type {Record<string, () => Node>} */ ({ ranking: rankingView, dist: distView, scatter: scatterView, presets: presetView, track: trackView });
    main.append(...[noteBlock(), selectionEditor(), (views[ts.view] || rankingView)()].filter((x) => x));
  }

  /** @param {boolean} [force] */
  async function load(force = false) {
    const r = run();
    if (!r) { render(); return; }
    const my = ++gen;
    const signal = abortAll();
    try {
      if (!cat || cat.run !== r) {
        busy('Reading the run');
        cat = await api.catalogue(r, { signal });
        if (my !== gen || disposed) return;
        ts.sensor = (cat.sensors[0] || {}).id || '';
      }
      if (!cat.sensors.length) { drawToolbar(); render(); return; }
      const key = summaryKey(r, ts);
      if (!force && doc && docKey === key) { drawToolbar(); render(); return; }
      busy('Radar attribute analysis');
      const body = { ...summaryBody(ts), ...(force ? { force: true } : {}) };
      doc = await api.summary(r, body, { signal, onJob: (/** @type {any} */ job) => {
        const p = (job && job.progress) || {};
        const el = main.querySelector('.radar-attrs-progress');
        if (el) el.textContent = `${job.state}${p.total ? ` ${p.done}/${p.total} chunks` : ''}`;
      } });
      if (my !== gen || disposed) return;
      docKey = key;
      drawToolbar();
      render();
    } catch (e) {
      if (my === gen && !isAbortError(e) && !disposed) { doc = null; drawToolbar(); fail(e); }
    }
  }

  const unsub = ctx.store.subscribe(() => { if (!disposed) { cat = null; doc = null; docKey = null; load(); } }, (s) => [s.run]);
  drawToolbar();
  load();
  return {
    unmount() {
      disposed = true;
      gen++;
      if (ctl) ctl.abort();
      if (typeof unsub === 'function') unsub();
      destroyLive();
      clear(root);
    },
  };
}
