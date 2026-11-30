// @ts-check
/**
 * Training timeline tab (W27; extension 'trainprobe', backend routes /api/x/trainprobe/...).
 * A step scrubber over the probe bundles of one training run, the Training & Loss curves of the linked log on the
 * same step axis, metric-over-steps charts (recall / precision, FP / FN, per-class recall, box error, slot usage,
 * per-sensor contribution shares), "when learned / when an FP appeared" events, a sortable per-object evolution
 * table (GT objects and FP sites), and step A vs step B (metric deltas, learned / lost objects, FP sites gained /
 * removed, W21 trace diff of one object). A step opens its probe bundle in the normal tabs (run switch).
 * Pure helpers: trainprobe_logic.js. Feature page: features/training_timeline.md.
 */
import { h, clear } from '../../core/util.js';
import { card, kv, badge, empty, asyncRegion, selectEl, segmented } from '../../components/ui.js';
import { createStepChart } from './training_chart.js';
import {
  metricCharts, lossSeries, nearestStepIndex, sortTracks, filterTracks, sparkline, recallValues, presenceValues,
  filterEvents, openPatch, traceDiffPatch, fmt, fmtDelta, TRACK_SORTS, EVENT_KINDS, isNum,
} from './trainprobe_logic.js';

/** @typedef {import('../registry.js').AppContext} AppContext */

const API = '/api/x/trainprobe';
const CATS = ['all', 'early', 'mid', 'late', 'never', 'flicker', 'forgotten'];
const SITE_CATS = ['all', 'appeared_mid', 'new', 'resolved', 'persistent'];
const CAT_KIND = { early: 'ok', mid: 'info', late: 'warn', never: 'fp', flicker: 'warn', forgotten: 'fp', unseen: 'neutral' };

/** @param {string} s */
const enc = (s) => encodeURIComponent(s);

/**
 * @param {HTMLElement} root
 * @param {AppContext} ctx
 */
export function mount(root, ctx) {
  const st = ctx.tabState('trainprobe');
  st.objKind = st.objKind || 'tracks';
  st.sort = st.sort || 'learned_late';
  st.cat = st.cat || 'all';
  st.cls = st.cls || 'all';
  st.text = st.text || '';
  st.lateOnly = st.lateOnly ?? true;
  /** @type {Set<string>} */
  const kinds = new Set(st.kinds || EVENT_KINDS);
  const bar = h('div', { class: 'tp-bar' });
  const body = h('div', { class: 'tp-body' });
  root.append(h('div', { class: 'tab tp-root' }, bar, body));
  const region = asyncRegion(body, { keepContentWhileLoading: true, loadingText: 'Reading probe bundles…' });
  /** @type {Array<{destroy: () => void, update: (s: any) => void}>} */
  let charts = [];
  /** @type {Array<{chart: any, spec: any}>} */
  let chartSpecs = [];
  /** @type {any[]} */ let runs = [];
  /** @type {any} */ let info = null;
  /** @type {any} */ let timeline = null;
  /** @type {any} */ let losses = null;
  /** @type {any} */ let objects = { tracks: null, fp: null };
  /** @type {any[]} */ let events = [];
  let disposed = false;
  const scrub = h('div');
  const evHost = h('div');
  const objHost = h('div');
  const diffHost = h('div');

  const steps = () => (timeline ? timeline.steps.map((/** @type {any} */ r) => r.step) : []);
  const task = () => st.task || (info && info.tasks[0]) || 'sparse_detection';
  const rowOf = (/** @type {number} */ step) => (timeline ? timeline.steps.find((/** @type {any} */ r) => r.step === step) : null);
  const get = (/** @type {string} */ path, /** @type {any} */ params, /** @type {AbortSignal} */ signal) =>
    ctx.client.get(`${API}/${path}`, params, { signal, cache: false });

  // ------------------------------------------------------------------ toolbar
  const renderBar = () => {
    clear(bar);
    bar.append(h('span', { class: 'lbl' }, 'Training run'),
      selectEl(runs.map((r) => ({ value: r.training_run_id, label: `${r.training_run_id} (${r.n_steps} probes${r.synthetic ? ', synthetic' : ''})` })),
        st.run || '', (v) => { st.run = v; st.step = null; st.a = null; st.b = null; load(); }, { 'aria-label': 'Training run', style: 'max-width:340px' }));
    if (info && info.tasks.length > 1) {
      bar.append(h('span', { class: 'lbl' }, 'Task'),
        selectEl(info.tasks.map((/** @type {string} */ t) => ({ value: t, label: t })), task(), (v) => { st.task = v; load(); }, { 'aria-label': 'Task' }));
    }
    if (info) {
      bar.append(h('span', { class: 'tp-small' }, `${info.n_steps} probes, steps ${info.first_step}–${info.last_step}, ${info.checkpoints} at checkpoints, `
        + `${(info.bytes / 1e6).toFixed(1)} MB${info.training_log ? ` · log ${losses && losses.log ? losses.log : `${info.training_log} (not found)`}` : ''}`));
    }
    bar.append(h('button', { class: 'btn btn-sm', onclick: () => init() }, 'Reload'));
  };

  // ------------------------------------------------------------------ loading
  const init = () => region.run(async (signal) => {
    if (ctx.client.mode !== 'api') return empty('Training timeline needs the backend', 'Start backend/run_backend.py; probe bundles are read from the runs folder.');
    const res = await get('runs', undefined, signal);
    runs = res.runs || [];
    if (!runs.length) {
      renderBar();
      return empty('No training runs with probe bundles', 'Generate one: py -3.13 -I -B tools\\synth\\training_probe_synth.py — or copy probe bundles and <runs>/_trainprobe/<id>/ from a training machine.');
    }
    if (!st.run || !runs.some((r) => r.training_run_id === st.run)) st.run = runs[0].training_run_id;
    return loadRun(signal);
  });
  const load = () => region.run((signal) => loadRun(signal));

  /** @param {AbortSignal} signal */
  const loadRun = async (signal) => {
    const id = enc(st.run);
    info = await get(`runs/${id}`, undefined, signal);
    const t = { task: task() };
    const [tl, lo, ev, tr, fp] = await Promise.all([
      get(`runs/${id}/timeline`, t, signal), get(`runs/${id}/losses`, { max_points: 800 }, signal),
      get(`runs/${id}/events`, t, signal), get(`runs/${id}/objects`, { ...t, kind: 'tracks', limit: 5000 }, signal),
      get(`runs/${id}/objects`, { ...t, kind: 'fp', limit: 2000 }, signal)]);
    timeline = tl; losses = lo; events = ev.events || []; objects = { tracks: tr, fp };
    const s = steps();
    if (!isNum(st.step) || !s.includes(st.step)) st.step = s[s.length - 1];
    if (!isNum(st.a) || !s.includes(st.a)) st.a = s[0];
    if (!isNum(st.b) || !s.includes(st.b)) st.b = s[s.length - 1];
    renderBar();
    return renderAll();
  };

  // ------------------------------------------------------------------ rendering
  const destroyCharts = () => { for (const c of charts) c.destroy(); charts = []; chartSpecs = []; };

  const vlines = () => {
    const out = [];
    for (const s of (info ? info.steps : [])) if (s.checkpoint_path) out.push({ x: s.step, color: 'rgba(138,150,166,0.45)', dash: [2, 4] });
    if (st.diff) {
      out.push({ x: st.a, color: '#c58cff', label: 'A', dash: [4, 3] });
      out.push({ x: st.b, color: '#5ad1e6', label: 'B', dash: [4, 3] });
    }
    out.push({ x: st.step, color: '#ffb020', label: `step ${st.step}` });
    return out;
  };
  const redrawLines = () => { for (const c of chartSpecs) c.chart.update({ ...c.spec, vLines: vlines() }); };

  const renderAll = () => {
    destroyCharts();
    const grid = h('div', { class: 'tp-grid' });
    const node = h('div', null, scrub, grid, h('div', { class: 'tp-cols' }, evHost, diffHost), objHost);
    /** @param {string} title @param {any} spec @param {string} [note] */
    const chart = (title, spec, note) => {
      const el = h('div', { class: 'card tp-chart' });
      grid.append(el);
      const full = { ...spec, vLines: vlines() };
      const c = createStepChart(el, full, { height: 170, title, note });
      charts.push(c);
      chartSpecs.push({ chart: c, spec });
    };
    const ls = lossSeries(losses);
    if (ls && ls.loss.length) chart('Training loss (Training & Loss log, same step axis)', { x: ls.x, series: ls.loss, log: true }, losses.log);
    else grid.append(card('Training loss', empty('No linked training log', `Expected artifacts/training/${(info && info.training_log) || st.run}/ (Lightning metrics.csv).`)));
    if (ls && ls.lr.length) chart('Learning rate', { x: ls.x, series: ls.lr });
    for (const c of metricCharts(timeline)) chart(c.title, { x: c.x, series: c.series, yMin: c.yMin, yMax: c.yMax }, c.note);
    renderScrub();
    renderEvents();
    renderObjects();
    renderDiff();
    return node;
  };

  const selectStep = (/** @type {number} */ s) => {
    st.step = s;
    renderScrub();
    redrawLines();
    renderEvents();
    renderObjects();
  };

  const renderScrub = () => {
    clear(scrub);
    const s = steps();
    if (!s.length) return;
    const i = Math.max(0, s.indexOf(st.step));
    const row = rowOf(st.step) || {};
    const sum = row.summary || {};
    const slider = /** @type {HTMLInputElement} */ (h('input', { type: 'range', min: '0', max: String(s.length - 1), value: String(i), class: 'tp-slider',
      'aria-label': 'Probe step', oninput: (/** @type {Event} */ e) => selectStep(s[Number(/** @type {HTMLInputElement} */ (e.target).value)]) }));
    const ticks = h('div', { class: 'tp-ticks' }, s.map((x, k) => h('button', {
      class: `tp-tick ${k === i ? 'on' : ''} ${(info.steps[k] || {}).checkpoint_path ? 'ck' : ''}`, title: `step ${x}${(info.steps[k] || {}).checkpoint_path ? ' (checkpoint)' : ''}`,
      onclick: () => selectStep(x) }, String(x))));
    const run = row.run;
    const open = (/** @type {string} */ tab) => ctx.navigate(tab, openPatch({ run }));
    const ab = h('span', { class: 'tp-ab' },
      h('span', { class: 'lbl' }, 'A'), selectEl(s.map((x) => ({ value: String(x), label: String(x) })), String(st.a), (v) => { st.a = Number(v); if (st.diff) loadDiff(); }, { 'aria-label': 'Step A' }),
      h('span', { class: 'lbl' }, 'B'), selectEl(s.map((x) => ({ value: String(x), label: String(x) })), String(st.b), (v) => { st.b = Number(v); if (st.diff) loadDiff(); }, { 'aria-label': 'Step B' }),
      h('button', { class: 'btn btn-sm', onclick: () => { st.diff = true; loadDiff(); redrawLines(); } }, 'Compare A ↔ B'));
    const contrib = sum.contrib ? Object.entries(sum.contrib.shares).map(([g, v]) => `${g} ${fmt(/** @type {number} */ (v), 2)}`).join(' · ') : '—';
    scrub.append(card(`Probe step ${st.step}`, h('div', null,
      h('div', { class: 'tp-scrub' }, h('button', { class: 'btn btn-sm', title: 'previous probe', onclick: () => i > 0 && selectStep(s[i - 1]) }, '◀'), slider,
        h('button', { class: 'btn btn-sm', title: 'next probe', onclick: () => i < s.length - 1 && selectStep(s[i + 1]) }, '▶')),
      ticks,
      h('div', { class: 'tp-row' },
        kv([['epoch', row.epoch], ['trigger', row.trigger], ['checkpoint', row.checkpoint_path || '—'], ['bundle', run]]),
        kv([['recall', fmt(sum.recall)], ['precision', fmt(sum.precision)], ['TP / FP / FN', `${sum.tp} / ${sum.fp} / ${sum.fn}`],
          ['box err (m)', fmt(getBox(sum, 'err_mean'))], ['memory TP share', fmt(sum.slots && sum.slots.memory_tp_share)], ['contribution', contrib]])),
      h('div', { class: 'tp-row' },
        h('button', { class: 'btn btn-sm', title: 'Switch the workbench to this probe bundle', onclick: () => open('overview') }, 'Open in Overview ›'),
        h('button', { class: 'btn btn-sm', onclick: () => open('detections') }, 'Detections ›'),
        h('button', { class: 'btn btn-sm', onclick: () => open('investigation') }, 'FP / FN ›'),
        ab)), { subtitle: `${s.length} probes` }));
  };
  /** @param {any} sum @param {string} k */
  const getBox = (sum, k) => (sum.box ? sum.box[k] : null);

  // ------------------------------------------------------------------ events
  const goLink = (/** @type {any} */ link, /** @type {string} */ tab = 'detections') => {
    if (link && link.run) ctx.navigate(tab, openPatch(link));
  };
  const renderEvents = () => {
    clear(evHost);
    const list = filterEvents(events, { kinds, lateOnly: st.lateOnly, maxStep: null });
    const chipsEl = h('div', { class: 'tp-row' }, ...EVENT_KINDS.map((k) => h('label', { class: 'field' },
      h('input', { type: 'checkbox', checked: kinds.has(k), onchange: () => { if (kinds.has(k)) kinds.delete(k); else kinds.add(k); st.kinds = [...kinds]; renderEvents(); } }),
      h('span', { class: 'lbl' }, k.replace('_', ' ')))),
    h('label', { class: 'field', title: 'Only late or flickering learning events (all FP / never / forgotten events stay)' },
      h('input', { type: 'checkbox', checked: st.lateOnly, onchange: () => { st.lateOnly = !st.lateOnly; renderEvents(); } }), h('span', { class: 'lbl' }, 'late / flicker only')));
    const items = list.slice(0, 300).map((e) => h('div', { class: `tp-ev tp-ev-${e.kind} ${e.step === st.step ? 'on' : ''}` },
      h('button', { class: 'link tp-ev-step', title: 'select this step', onclick: () => selectStep(nearest(e.step)) }, String(e.step)),
      badge(e.kind.replace('_', ' '), e.kind.startsWith('fp') ? 'fp' : e.kind === 'learned' ? (e.late ? 'warn' : 'ok') : 'fn'),
      h('span', null, ` ${e.text} `),
      e.link ? h('button', { class: 'btn btn-sm btn-ghost', title: `open ${e.link.run} at ${e.link.seq}/${e.link.frame}`, onclick: () => goLink(e.link) }, 'open ›') : null));
    evHost.append(card('When learned / when an FP appeared', h('div', null, chipsEl,
      items.length ? h('div', { class: 'tp-evlist' }, ...items) : h('div', { class: 'tp-small' }, 'no events with these filters'),
      list.length > 300 ? h('div', { class: 'tp-small' }, `${list.length - 300} more`) : null), { subtitle: `${list.length} events` }));
  };
  const nearest = (/** @type {number} */ x) => { const s = steps(); const k = nearestStepIndex(s, x); return k < 0 ? x : s[k]; };

  // ------------------------------------------------------------------ objects
  const renderObjects = () => {
    clear(objHost);
    const isT = st.objKind === 'tracks';
    const data = isT ? objects.tracks : objects.fp;
    if (!data) return;
    const s = steps();
    const si = s.indexOf(st.step);
    const classes = [...new Set((data.rows || []).map((/** @type {any} */ r) => r.cls_name))].sort();
    const tools = h('div', { class: 'tp-row' },
      segmented([{ value: 'tracks', label: 'GT objects' }, { value: 'fp', label: 'FP sites' }], st.objKind, (v) => { st.objKind = v; st.cat = 'all'; renderObjects(); }, 'Object kind'),
      h('span', { class: 'lbl' }, 'category'),
      selectEl((isT ? CATS : SITE_CATS).map((c) => ({ value: c, label: c === 'all' ? 'all' : `${c} (${isT ? (data.counts || {})[c] || 0 : (data.rows || []).filter((/** @type {any} */ r) => r.category === c).length})` })), st.cat, (v) => { st.cat = v; renderObjects(); }, { 'aria-label': 'Category' }),
      h('span', { class: 'lbl' }, 'class'),
      selectEl([{ value: 'all', label: 'all' }, ...classes.map((c) => ({ value: c, label: c }))], st.cls, (v) => { st.cls = v; renderObjects(); }, { 'aria-label': 'Class' }),
      isT ? h('span', { class: 'lbl' }, 'sort') : null,
      isT ? selectEl(Object.entries(TRACK_SORTS).map(([value, label]) => ({ value, label })), st.sort, (v) => { st.sort = v; renderObjects(); }, { 'aria-label': 'Sort' }) : null,
      h('input', { class: 'input', placeholder: 'filter id…', value: st.text, 'aria-label': 'Filter object id', oninput: (/** @type {Event} */ e) => { st.text = /** @type {HTMLInputElement} */ (e.target).value; renderTable(); } }));
    const tableHost = h('div', { class: 'tp-tbl-wrap' });
    const renderTable = () => {
      clear(tableHost);
      let rows = filterTracks(data.rows || [], { category: st.cat, cls: st.cls, text: st.text });
      if (isT) rows = sortTracks(rows, st.sort);
      const head = isT ? ['object', 'class', 'category', 'learned at', 'crossings', 'final recall', `recall over ${s.length} steps`, `at ${st.step}`, '']
        : ['FP site', 'class', 'category', 'first', 'last', 'frames', `present over ${s.length} steps`, 'max score', ''];
      const tbody = h('tbody');
      for (const r of rows.slice(0, 400)) {
        const line = isT ? sparkline(recallValues(r)) : sparkline(presenceValues(r));
        const spark = h('span', { class: 'tp-spark' }, si >= 0 ? [line.slice(0, si), h('b', null, line.slice(si, si + 1)), line.slice(si + 1)] : line);
        const cur = isT ? (r.series || [])[si] : null;
        const actions = h('span', { class: 'tp-actions' },
          h('button', { class: 'btn btn-sm btn-ghost', title: `open at step ${st.step}`, onclick: () => openAt(r, isT) }, 'open'),
          h('button', { class: 'btn btn-sm btn-ghost', title: 'W21 trace diff between steps A and B for this object', onclick: () => traceObject(r, isT) }, 'A↔B'));
        tbody.append(h('tr', null, isT
          ? [h('td', { class: 'mono' }, r.key), h('td', null, r.cls_name), h('td', null, badge(r.category, /** @type {any} */ (CAT_KIND)[r.category] || 'neutral')),
            h('td', null, r.learned_step ?? '—'), h('td', null, String(r.crossings)), h('td', null, fmt(r.final_recall, 2)), h('td', null, spark),
            h('td', null, cur && isNum(cur.recall) ? `${fmt(cur.recall, 2)}${isNum(cur.score) ? ` · s ${fmt(cur.score, 2)}` : ''}` : '—'), h('td', null, actions)]
          : [h('td', { class: 'mono' }, `#${r.id} ${r.seq}`), h('td', null, r.cls_name + (r.class_confusion ? ' (confusion)' : '')), h('td', null, badge(r.category, r.category === 'appeared_mid' ? 'warn' : 'neutral')),
            h('td', null, String(r.first_step)), h('td', null, String(r.last_step)), h('td', null, String(r.frames.length)), h('td', null, spark),
            h('td', null, fmt(r.max_score, 2)), h('td', null, actions)]));
      }
      tableHost.append(h('table', { class: 'tbl tp-tbl' }, h('thead', null, h('tr', null, head.map((x) => h('th', null, x)))), tbody),
        rows.length > 400 ? h('div', { class: 'tp-small' }, `${rows.length - 400} more rows (narrow the filters)`) : null);
    };
    renderTable();
    objHost.append(card(isT ? 'Per-object evolution (GT objects aligned by id)' : 'FP sites (FPs aligned by world position across steps)',
      h('div', null, tools, tableHost), { subtitle: isT ? `${data.n} objects` : `${data.n} notable sites of ${(data.info || {}).sites}` }));
  };

  /** @param {any} r @param {boolean} isT */
  const openAt = (r, isT) => {
    const row = rowOf(st.step);
    if (!row) return;
    if (isT) {
      const ser = (r.series || []).find((/** @type {any} */ x) => x.step === st.step);
      const link = r.link || {};
      ctx.navigate('detections', openPatch({ run: row.run, seq: link.seq, frame: link.frame, gt: ser && ser.n ? link.gt : null }));
    } else {
      const ex = (r.examples || {})[String(st.step)];
      ctx.navigate('detections', openPatch({ run: row.run, seq: r.seq, frame: ex ? ex.frame : (r.frames || [])[0], det: ex ? ex.det : null }));
    }
  };

  // ------------------------------------------------------------------ diff
  /** @param {any} r @param {boolean} isT */
  const traceObject = (r, isT) => {
    st.diff = true;
    if (isT) {
      const sa = (r.series || []).find((/** @type {any} */ x) => x.step === st.a);
      const sb = (r.series || []).find((/** @type {any} */ x) => x.step === st.b);
      const aFirst = !sb || !sa || (sa.recall ?? 0) >= (sb.recall ?? 0);
      runTrace({ a: aFirst ? st.a : st.b, b: aFirst ? st.b : st.a, seq: r.link && r.link.seq, frame: r.link && r.link.frame, gt: r.link && r.link.gt });
    } else {
      const inA = (r.present || []).includes(st.a);
      const a = inA ? st.a : st.b, b = inA ? st.b : st.a;
      const ex = (r.examples || {})[String(a)] || r.link;
      if (!ex) return;
      runTrace({ a, b, seq: r.seq, frame: ex.frame, det: ex.det });
    }
  };

  /** @type {AbortController | null} */
  let diffCtl = null;
  /** @type {any} */
  let traceRes = null;
  const loadDiff = async () => {
    if (diffCtl) diffCtl.abort();
    diffCtl = new AbortController();
    clear(diffHost);
    diffHost.append(card(`Step ${st.a} ↔ ${st.b}`, h('div', { class: 'tp-small' }, 'Comparing…')));
    try {
      const d = await get(`runs/${enc(st.run)}/diff`, { task: task(), a: st.a, b: st.b }, diffCtl.signal);
      if (!disposed) renderDiff(d);
    } catch (e) {
      if (/** @type {any} */ (e).name === 'AbortError') return;
      clear(diffHost);
      diffHost.append(card('Step diff', h('div', { class: 'tp-small' }, `Diff failed: ${/** @type {any} */ (e).message || e}`)));
    }
  };

  /** @param {{a: number, b: number, seq: string, frame: number, gt?: number, det?: number}} t */
  const runTrace = async (t) => {
    traceRes = { loading: true, t };
    renderTrace();
    try {
      const res = await get(`runs/${enc(st.run)}/trace_diff`, { task: task(), ...t }, new AbortController().signal);
      traceRes = { t, res };
    } catch (e) {
      traceRes = { t, error: /** @type {any} */ (e).message || String(e) };
    }
    renderTrace();
  };
  const traceHost = h('div');
  const renderTrace = () => {
    clear(traceHost);
    if (!traceRes) return;
    const { t, res, error, loading } = traceRes;
    const head = `Trace diff: step ${t.a} → step ${t.b} · ${t.seq}/${t.frame} ${isNum(t.gt) ? `GT ${t.gt}` : `det ${t.det}`}`;
    if (loading) { traceHost.append(card(head, h('div', { class: 'tp-small' }, 'Aligning the object and diffing the evidence chains…'))); return; }
    if (error) { traceHost.append(card(head, h('div', { class: 'tp-small' }, error))); return; }
    const aDet = res.alignment && res.alignment.a ? res.alignment.a.det : null;
    traceHost.append(card(head, h('div', null,
      h('p', null, res.headline || ''),
      h('ol', { class: 'tp-ranked' }, (res.ranked || []).slice(0, 6).map((/** @type {any} */ x) => h('li', null, `${x.summary} (${fmt(x.magnitude, 2)})`))),
      isNum(aDet) ? h('button', { class: 'btn btn-sm', title: 'FP Backtrace in "diff vs run B" mode with these two probe bundles',
        onclick: () => { ctx.tabState('explain').mode = 'diff'; ctx.navigate('explain', traceDiffPatch({ run_a: res.run_a, run_b: res.run_b, seq: t.seq, frame: t.frame, det: aDet })); } }, 'Open in FP Backtrace (diff) ›')
        : h('div', { class: 'tp-small' }, `No detection in step ${t.a} for this object: open FP Backtrace on the other step.`)),
    { subtitle: res.version }));
  };

  /** @param {any} [d] */
  const renderDiff = (d) => {
    clear(diffHost);
    if (!st.diff) {
      diffHost.append(card('Step A ↔ B', h('div', { class: 'tp-small' }, 'Pick steps A and B in the scrubber and press "Compare A ↔ B", or use A↔B on an object row.')));
      return;
    }
    if (!d) { loadDiff(); return; }
    const mrow = (/** @type {any} */ m) => h('tr', null, h('td', null, m.key || m.cls || m.group), h('td', null, fmt(m.a)), h('td', null, fmt(m.b)), h('td', { class: isNum(m.delta) && m.delta !== 0 ? (m.delta > 0 ? 'tp-up' : 'tp-down') : '' }, fmtDelta(m.a, m.b)));
    const tbl = (/** @type {string} */ title, /** @type {any[]} */ rows) => h('table', { class: 'tbl tp-tbl' }, h('thead', null, h('tr', null, [title, `A ${d.a}`, `B ${d.b}`, 'Δ'].map((x) => h('th', null, x)))), h('tbody', null, rows.map(mrow)));
    const lst = (/** @type {string} */ title, /** @type {any[]} */ rows, /** @type {(r: any) => string} */ label) => h('div', null, h('h4', { class: 'tp-h4' }, `${title} (${rows.length})`),
      rows.length ? h('ul', { class: 'tp-list' }, rows.slice(0, 30).map((r) => h('li', null, label(r), ' ',
        r.trace ? h('button', { class: 'btn btn-sm btn-ghost', onclick: () => runTrace({ a: stepOfRun(r.trace.run_a), b: stepOfRun(r.trace.run_b), seq: r.trace.seq, frame: r.trace.frame, gt: r.trace.gt, det: r.trace.det }) }, 'trace diff ›') : null)))
        : h('div', { class: 'tp-small' }, 'none'));
    diffHost.append(card(`Step ${d.a} ↔ ${d.b}`, h('div', null,
      h('div', { class: 'tp-cols' }, tbl('metric', d.metrics), h('div', null, tbl('recall per class', d.per_class), d.contrib.length ? tbl('contribution share', d.contrib) : null)),
      h('div', { class: 'tp-cols' },
        lst('Learned between A and B', d.learned, (r) => `${r.cls_name} ${r.key}: ${fmt(r.recall_a, 2)} → ${fmt(r.recall_b, 2)}`),
        lst('Lost between A and B', d.lost, (r) => `${r.cls_name} ${r.key}: ${fmt(r.recall_a, 2)} → ${fmt(r.recall_b, 2)}`)),
      h('div', { class: 'tp-cols' },
        lst('FP sites gained', d.fp_gained, (r) => `#${r.site} ${r.cls_name} ${r.seq} (${r.frames} frames, max ${fmt(r.max_score, 2)})`),
        lst('FP sites removed', d.fp_removed, (r) => `#${r.site} ${r.cls_name} ${r.seq} (${r.frames} frames, max ${fmt(r.max_score, 2)})`)),
      traceHost), { actions: [h('button', { class: 'btn btn-sm btn-ghost', onclick: () => { st.diff = false; renderDiff(); redrawLines(); } }, 'close')] }));
    renderTrace();
  };
  const stepOfRun = (/** @type {string} */ runKey) => {
    const s = (info ? info.steps : []).find((/** @type {any} */ x) => Object.values(x.bundles).includes(runKey));
    return s ? s.step : NaN;
  };

  init();
  return {
    unmount() {
      disposed = true;
      if (diffCtl) diffCtl.abort();
      destroyCharts();
      root.innerHTML = '';
    },
  };
}
