// @ts-check
/**
 * AEB simulator tab (backend ext/aeb.py, ADR 0007): does an AEB activate on the model's predictions, and why?
 * The AEB function is a SURROGATE (not the production AEB); it needs no ground truth. On a known-negative drive (a normal
 * labelling campaign) every activation points at a wrong prediction.
 *
 * Four views, one toolbar (profile, expectation; the Review view reads the stored events and ignores both):
 *  - Screening: many runs -> KPI card (hours, km, false activations per hour / km with an interval), cause breakdowns and
 *    the review queue (full brake first, then lowest TTC) with a tag and a note per item (stored as session bookmarks).
 *  - Run: verdict per sequence, the sequence timeline (stage bands, activations, hard braking, bus signals) and the events.
 *  - Event / frame: the evidence card (target, origin, gates, minimal suppressor, counterfactuals, MI hint, triage rules,
 *    jump links) and the BEV with the corridor and the predicted paths of the frame.
 *  - Review (aeb_review.js, loaded on demand): the events of all nights from the review store, clips, verdicts.
 * Everything is built with DOM nodes and text nodes (no innerHTML). Pure logic: aeb_logic.js.
 */
import { h, clear, downloadBlob, isAbortError } from '../../core/util.js';
import { palette } from '../../core/colors.js';
import { card, empty, errorBox, loading, badge, kv, selectEl, segmented, simpleTable, toast } from '../../components/ui.js';
import { DataTable } from '../../components/DataTable.js';
import { Timeline } from '../../components/Timeline.js';
import { BevCanvas } from '../../components/BevCanvas.js';
import { AebApi } from './aeb_api.js';
import { askedNote, missedCard, oldRuleNote } from './aeb_judge.js';
import {
  DEFAULT_PROFILE, EXPECT_CHOICES, SURROGATE_LABEL, TAGS, breakdownSections, cardLinks, checkText, eventAtFrame, eventRows, exportName, findMark,
  fmtNum, fmtTtc, gateLine, kpis, missedText, objectTip, overlayItems, parseRunList, queueRows, runOpts, screenBody, sequenceRows, stageKind,
  timelineRows, triageInfo, upsertMark, verdictKind,
} from './aeb_logic.js';

/** @typedef {import('../registry.js').AppContext} AppContext */

/** @param {HTMLElement} root @param {AppContext} ctx */
export function mount(root, ctx) {
  const ts = ctx.tabState('aeb');
  ts.view = ts.view || 'screen';
  ts.profile = ts.profile || DEFAULT_PROFILE;
  ts.expect = ts.expect ?? '';
  ts.selected = ts.selected instanceof Set ? ts.selected : new Set();
  ts.runFilter = ts.runFilter || '';
  const api = new AebApi(ctx.client.base || '');
  /** @type {any} */ let profiles = null;
  /** @type {any[] | null} */ let runList = null;
  /** @type {any} */ let screen = null;
  /** @type {any} */ let report = null;
  /** @type {string | null} */ let reportKey = null;
  /** @type {any} */ let queueTable = null;
  /** @type {AbortController | null} */ let ctl = null;
  /** @type {{tl: Timeline | null, bev: BevCanvas | null}} */
  const live = { tl: null, bev: null };
  let disposed = false;
  let gen = 0;
  let quiet = false;   // our own store.set must not trigger a second render

  // A link #/aeb?run=..&seq=..&frame=.. (exported reports) only sets the run / sequence / frame in the store (the router drops
  // other parameters): the Event / frame view then shows the event around that frame (eventAtFrame).

  const toolbar = h('div', { class: 'tab-toolbar aeb-toolbar' });
  const banner = h('div', { class: 'aeb-banner', role: 'note' }, h('b', null, SURROGATE_LABEL),
    '. Provisional thresholds: an activation here is a question about the predictions, not a statement about the vehicle.');
  const main = h('div', { class: 'aeb-main' });
  root.append(h('div', { class: 'tab aeb' }, toolbar, h('div', { class: 'tab-body tab-scroll' }, banner, main)));

  const abortAll = () => { if (ctl) ctl.abort(); ctl = new AbortController(); return ctl.signal; };
  const destroyLive = () => {
    if (live.tl) { live.tl.destroy(); live.tl = null; }
    if (live.bev) { live.bev.destroy(); live.bev = null; }
  };
  /** @param {string} msg */
  const jobText = (msg) => (/** @type {any} */ job) => {
    const p = (job && job.progress) || {};
    const el = main.querySelector('.aeb-progress');
    if (el) el.textContent = `${msg}: ${job.state}${p.total ? ` ${p.done}/${p.total} chunks` : ''}`;
  };
  /** @param {string} msg */
  const busy = (msg) => { clear(main); main.append(h('div', null, loading(msg), h('div', { class: 'hint aeb-progress' }))); };
  /** @param {any} err */
  const fail = (err) => { clear(main); main.append(errorBox(err, render)); };

  // ------------------------------------------------------------------ toolbar
  const drawToolbar = () => {
    clear(toolbar);
    const profs = (profiles && profiles.profiles) || [{ name: DEFAULT_PROFILE, description: '' }];
    toolbar.append(
      segmented([{ value: 'screen', label: 'Screening' }, { value: 'run', label: 'Run' }, { value: 'event', label: 'Event / frame' }, { value: 'review', label: 'Review' }], ts.view,
        (v) => { ts.view = v; ts.asked = null; drawToolbar(); render(); }, 'AEB view'),
      h('label', { class: 'aeb-field' }, 'Profile ',
        selectEl(profs.map((/** @type {any} */ p) => ({ value: p.name, label: p.name })), ts.profile,
          (v) => { ts.profile = v; report = null; screen = null; drawToolbar(); render(); }, { 'aria-label': 'AEB profile', title: (profs.find((/** @type {any} */ p) => p.name === ts.profile) || {}).description || '' })),
      h('label', { class: 'aeb-field' }, 'Expectation ',
        selectEl(EXPECT_CHOICES, ts.expect, (v) => { ts.expect = v; report = null; screen = null; render(); }, { 'aria-label': 'AEB expectation' })),
      h('span', { class: 'hint' }, 'Profile and expectation apply to Screening, Run and Event; none = a known-negative drive. Review shows the stored events of all nights.'));
  };

  // ------------------------------------------------------------------ shared pieces
  /** @param {string} text @param {() => void} fn @param {string} [cls] */
  const btn = (text, fn, cls = 'btn') => h('button', { class: cls, onclick: fn }, text);

  /** @param {any} summary */
  const kpiCard = (summary) => card('Does the AEB activate?', [
    h('div', { class: 'aeb-kpis' }, kpis(summary).map((k) => h('div', { class: `aeb-kpi aeb-kpi-${k.kind || 'neutral'}` },
      h('div', { class: 'aeb-kpi-label' }, k.label), h('div', { class: 'aeb-kpi-value' }, k.value), k.hint ? h('div', { class: 'hint' }, k.hint) : null))),
    h('div', { class: 'hint' }, `Rates count the activations of the known-negative sequences (expectation none) per hour / km of driving, with an exact Poisson interval; with zero events only the upper bound is known (rule of three). ${SURROGATE_LABEL}.`)],
  { kind: 'observation', subtitle: 'surrogate' });

  /** @param {any} summary */
  const causeCards = (summary) => {
    const secs = breakdownSections(summary);
    if (!secs.length) return empty('No activation', 'Nothing to break down.');
    return h('div', { class: 'aeb-grid' }, secs.map((s) => card(s.title, h('div', { class: 'aeb-bars' }, s.rows.map((r) => {
      const info = s.key === 'by_category' ? triageInfo(r.key) : null;
      return h('div', { class: 'aeb-bar', title: info ? info.help : '' },
        h('span', { class: 'aeb-bar-key' }, info ? info.label : r.key),
        h('span', { class: 'aeb-bar-track' }, h('span', { class: 'aeb-bar-fill', style: `width:${Math.round(r.share * 100)}%` })),
        h('span', { class: 'aeb-bar-n' }, String(r.n)));
    })), { kind: 'observation' })));
  };

  /** @param {{run: string, seq: string, event_id: string, peak_frame: number, det_id?: number | null, slot?: number | null, track_id?: number | null}} item */
  const markEditor = (item) => {
    const s = ctx.store.getState();
    const cur = findMark(s.session.bookmarks, item.run, item.seq, item.event_id);
    const tag = selectEl(TAGS, cur ? cur.tag || '' : '', (v) => save({ tag: v }), { 'aria-label': 'Review tag' });
    const note = /** @type {HTMLInputElement} */ (h('input', { class: 'input input-sm', placeholder: 'note', value: cur ? cur.note || '' : '', 'aria-label': 'Review note' }));
    /** @param {{tag?: string, note?: string}} patch */
    function save(patch) {
      const bms = upsertMark(ctx.store.getState().session.bookmarks, item, patch, new Date().toISOString());
      ctx.store.setSession({ bookmarks: bms });
    }
    note.addEventListener('change', () => save({ note: note.value.trim() }));
    return h('span', { class: 'aeb-mark' }, tag, note);
  };

  // ------------------------------------------------------------------ screening view
  const loadRunList = async () => {
    if (runList) return runList;
    try {
      const r = await ctx.client.runs();
      runList = (Array.isArray(r) ? r : []).filter((/** @type {any} */ x) => x && !x.error).map((/** @type {any} */ x) => x.run_id);
    } catch { runList = []; }
    return runList;
  };

  /** @param {HTMLElement} host */
  const runPicker = async (host) => {
    const all = await loadRunList();
    const list = h('div', { class: 'aeb-runs', role: 'group', 'aria-label': 'Runs to screen' });
    const count = h('span', { class: 'hint' });
    const filter = /** @type {HTMLInputElement} */ (h('input', { class: 'input input-sm', placeholder: 'filter runs', value: ts.runFilter, 'aria-label': 'Filter runs' }));
    const extra = /** @type {HTMLTextAreaElement} */ (h('textarea', { class: 'input aeb-extra', rows: '2', placeholder: 'or run ids, one per line / comma separated', 'aria-label': 'Run ids' }));
    const draw = () => {
      clear(list);
      const q = ts.runFilter.toLowerCase();
      for (const r of all.filter((/** @type {string} */ x) => !q || x.toLowerCase().includes(q))) {
        const cb = /** @type {HTMLInputElement} */ (h('input', { type: 'checkbox', checked: ts.selected.has(r) }));
        cb.addEventListener('change', () => { if (cb.checked) ts.selected.add(r); else ts.selected.delete(r); count.textContent = `${ts.selected.size} selected`; });
        list.append(h('label', { class: 'aeb-run' }, cb, ' ', r));
      }
      if (!list.firstChild) list.append(h('span', { class: 'hint' }, all.length ? 'no run matches' : 'no runs found'));
      count.textContent = `${ts.selected.size} selected`;
    };
    filter.addEventListener('input', () => { ts.runFilter = filter.value; draw(); });
    draw();
    host.append(h('div', { class: 'aeb-picker' }, h('div', { class: 'aeb-picker-bar' }, filter,
      btn('Select shown', () => { const q = ts.runFilter.toLowerCase(); for (const r of all) if (!q || r.toLowerCase().includes(q)) ts.selected.add(r); draw(); }, 'btn btn-sm'),
      btn('Clear', () => { ts.selected.clear(); draw(); }, 'btn btn-sm'), count), list, extra,
    h('div', { class: 'row' }, btn('Screen the selected runs', async () => {
      const runs = parseRunList([...ts.selected, ...parseRunList(extra.value)].join(' '));
      if (!runs.length) { toast('Select at least one run', 'warn'); return; }
      await runScreen(runs);
    }, 'btn btn-primary'), h('span', { class: 'hint' }, 'One background job: every run is simulated once (cached); a normal labelling drive should use expectation none.'))));
  };

  /** @param {string[]} runs */
  const runScreen = async (runs) => {
    const my = ++gen;
    const signal = abortAll();
    const body = screenBody({ runs, profile: ts.profile, expect: ts.expect });
    ts.lastBody = body;
    busy(`Screening ${runs.length} run(s)`);
    try {
      screen = await api.screen(body, { signal, onJob: jobText(`Screening ${runs.length} run(s)`) });
    } catch (e) { if (my === gen && !isAbortError(e)) fail(e); return; }
    if (my === gen) renderScreen();
  };

  const renderScreen = async () => {
    destroyLive();
    clear(main);
    const pickerHost = h('div');
    main.append(card('Runs', pickerHost, { kind: 'action', subtitle: 'screening set' }));
    runPicker(pickerHost);
    if (!screen) { main.append(empty('No screening yet', 'Select runs and press Screen. The result is cached; the run bundles are never written.')); return; }
    const s = screen.summary;
    main.append(kpiCard(s));
    if (screen.errors && screen.errors.length) {
      main.append(card('Runs that could not be simulated', simpleTable(['run', 'error'], screen.errors.map((/** @type {any} */ e) => [e.run, e.error])), { kind: 'observation' }));
    }
    main.append(causeCards(s));
    main.append(card('Runs', simpleTable(['run', 'sequences', 'hours', 'km', 'activations', 'false activations', 'missed', 'not testable'],
      screen.per_run.map((/** @type {any} */ r) => [h('a', { href: '#/aeb', onclick: (/** @type {Event} */ ev) => { ev.preventDefault(); openRun(r.run); } }, r.run), r.sequences, fmtNum(r.hours, 3), fmtNum(r.km, 2), r.events, r.false_activations, missedText(r.missed), r.not_testable ?? '?'])),
    { kind: 'observation' }));
    const host = h('div', { class: 'aeb-queue' });
    const exports = [
      btn('Queue CSV', () => exportScreen('csv', 'review_queue', 'csv', 'text/csv'), 'btn btn-sm'),
      btn('Session JSON', () => exportScreen('session', 'review_session', 'json', 'application/json'), 'btn btn-sm'),
      btn('Markdown', () => exportScreen('md', 'screen', 'md', 'text/markdown'), 'btn btn-sm'),
      btn('HTML', () => exportScreen('html', 'screen', 'html', 'text/html'), 'btn btn-sm')];
    main.append(card(`Review queue (${screen.queue_total}${screen.queue_truncated ? ', truncated' : ''}): full brake first, then the lowest TTC`, host,
      { kind: 'observation', actions: exports, subtitle: 'tag and note are kept as session bookmarks' }));
    const columns = [
      { key: 'rank', label: '#', width: 44, align: /** @type {'right'} */ ('right') },
      { key: 'run', label: 'run', width: 'minmax(120px, 1.2fr)' },
      { key: 'event_id', label: 'event', width: 'minmax(90px, 0.8fr)' },
      { key: 'peak_stage', label: 'peak', width: 74, render: (/** @type {any} */ r) => badge(r.peak_stage, stageKind(r.peak_stage)) },
      { key: 'min_ttc_s', label: 'min TTC', width: 70, align: /** @type {'right'} */ ('right'), format: (/** @type {any} */ v) => fmtNum(v) },
      { key: 'triage', label: 'triage', width: 130, render: (/** @type {any} */ r) => { const i = triageInfo(r.triage); return badge(i.label, i.kind, i.help); } },
      { key: 'class', label: 'class', width: 80 },
      { key: 'range_m', label: 'range m', width: 66, align: /** @type {'right'} */ ('right') },
      { key: 'minimal_suppressor', label: 'suppressor', width: 100 },
      { key: 'mi_hint', label: 'MI', width: 60 },
      { key: 'tagnote', label: 'tag / note', width: 'minmax(250px, 1.6fr)', sortable: false,
        render: (/** @type {any} */ r) => markEditor({ run: r.run, seq: r.seq, event_id: r.event_id, peak_frame: r.peak_frame, det_id: r.det_id, slot: r.slot, track_id: r.track_id }) },
    ];
    queueTable = new DataTable(host, {
      columns, getId: (/** @type {any} */ r) => r.id, emptyText: 'No unexpected activation', ariaLabel: 'AEB review queue',
      onActivate: (/** @type {any} */ r) => openEvent(r.run, r.seq, r.peak_frame, r.event_id),
    });
    host.style.height = '360px';
    queueTable.setRows(queueRows(screen, ctx.store.getState().session.bookmarks));
    host.append(h('div', { class: 'hint' }, 'Double-click or Enter opens the event (evidence card, BEV with the corridor and the predicted paths).'));
  };

  /** @param {string} fmt @param {string} stem @param {string} ext @param {string} mime */
  const exportScreen = async (fmt, stem, ext, mime) => {
    try {
      const text = await api.screenExport(ts.lastBody, fmt);
      downloadBlob(exportName(stem, ext), text, mime);
    } catch (e) { toast(`Export failed: ${/** @type {any} */ (e).message}`, 'error'); }
  };

  // ------------------------------------------------------------------ run view
  /** @param {string} run */
  const loadReport = async (run) => {
    const key = [run, ts.profile, ts.expect].join('|');
    if (report && reportKey === key) return report;
    const signal = abortAll();
    report = await api.report(run, runOpts(ts), { signal, onJob: jobText(`AEB report of ${run}`) });
    reportKey = key;
    return report;
  };

  /** @param {string} run */
  const openRun = (run) => {
    quiet = true;
    try { ctx.store.set({ run }); } finally { quiet = false; }
    ts.view = 'run';
    ts.seqSel = null;
    drawToolbar();
    render();
  };

  /** @param {string} run @param {string} seq @param {number} frame @param {string} [eventId] @param {{missed: boolean}} [asked] an expected activation without an event: no event card (the nearest event is another object) */
  const openEvent = (run, seq, frame, eventId, asked) => {
    quiet = true;
    try { ctx.store.set({ run, seq, frame }); } finally { quiet = false; }
    ts.view = 'event';
    ts.eventId = eventId || null;
    ts.asked = asked ? { run, seq, frame, missed: asked.missed } : null;
    drawToolbar();
    render();
  };

  const renderRun = async () => {
    destroyLive();
    const s = ctx.store.getState();
    if (!s.run) { clear(main); main.append(empty('No run selected', 'Choose a run in the header, or open one from the screening table.')); return; }
    const my = ++gen;
    busy(`AEB report of ${s.run}`);
    let rep;
    try { rep = await loadReport(s.run); } catch (e) { if (my === gen && !isAbortError(e)) fail(e); return; }
    if (my !== gen || disposed) return;
    clear(main);
    const rows = sequenceRows(rep);
    const old = oldRuleNote(rep);
    if (old) main.append(old);
    main.append(kpiCard(rep.summary));
    main.append(card(`Verdict per sequence: ${rep.run.id}`, [
      h('div', { class: 'hint' }, `Profile ${rep.profile.name} (${rep.profile.key8}); GT side ${rep.run.has_gt ? 'on' : 'off (no ground truth used)'}.`),
      simpleTable(['sequence', 'expectation (source)', 'verdict', 'events', 'missed', 'max stage', 'duration s', 'distance m', 'hard braking w/o activation'],
        rows.map((/** @type {any} */ r) => [
          h('a', { href: '#/aeb', onclick: (/** @type {Event} */ ev) => { ev.preventDefault(); ts.seqSel = r.seq; renderTimeline(rep, r.seq); } }, r.seq),
          `${r.expect} (${r.expect_source})`, h('span', null, badge(r.verdict, verdictKind(r.verdict, r.full), r.detail), ' ', r.tested), r.events, r.missed ? badge(r.missed_text, 'fp') : r.missed_text,
          badge(r.max_stage, stageKind(r.max_stage)), fmtNum(r.duration_s, 1), fmtNum(r.distance_m, 0), r.hard])),
      rows.some((/** @type {any} */ r) => r.warnings.length) ? h('div', { class: 'hint' }, rows.flatMap((/** @type {any} */ r) => r.warnings.map((/** @type {string} */ w) => `${r.seq}: ${w}`)).join(' | ')) : null,
      h('div', { class: 'row' }, btn('Markdown', () => exportRun(rep, 'md', 'text/markdown'), 'btn btn-sm'), btn('Events CSV', () => exportRun(rep, 'csv', 'text/csv'), 'btn btn-sm'),
        btn('HTML', () => exportRun(rep, 'html', 'text/html'), 'btn btn-sm'))], { kind: 'observation', subtitle: 'surrogate' }));
    main.append(missedCard(rep, (r) => openEvent(rep.run.id, r.seq, r.index, undefined, r)));
    main.append(causeCards(rep.summary));
    const tlHost = h('div', { class: 'aeb-tl-host' });
    main.append(card('Timeline of a sequence', tlHost, { kind: 'observation', subtitle: 'click a sequence above' }));
    const evHost = h('div', { class: 'aeb-events' });
    main.append(card('Activations', evHost, { kind: 'observation' }));
    const evs = eventRows(rep);
    const et = new DataTable(evHost, {
      columns: [
        { key: 'id', label: 'event', width: 'minmax(100px, 1fr)' }, { key: 'seq', label: 'sequence', width: 100 },
        { key: 'peak_stage', label: 'peak', width: 74, render: (/** @type {any} */ r) => badge(r.peak_stage, stageKind(r.peak_stage)) },
        { key: 'min_ttc_s', label: 'min TTC', width: 70, align: /** @type {'right'} */ ('right'), format: (/** @type {any} */ v) => fmtNum(v) },
        { key: 'triage', label: 'triage', width: 130, render: (/** @type {any} */ r) => { const i = triageInfo(r.triage); return badge(i.label, i.kind, i.help); } },
        { key: 'cls', label: 'class', width: 80 }, { key: 'range_m', label: 'range m', width: 66, align: /** @type {'right'} */ ('right') },
        { key: 'suppressor', label: 'suppressor', width: 100 }, { key: 'mi', label: 'MI', width: 60 },
        { key: 'expect', label: 'expect', width: 80 }, { key: 'check', label: 'check', width: 90, format: (/** @type {any} */ v) => String(v ?? '—').replace(/_/g, ' ') },
      ],
      getId: (/** @type {any} */ r) => r.id, emptyText: 'No activation in this run', ariaLabel: 'AEB events',
      onActivate: (/** @type {any} */ r) => openEvent(rep.run.id, r.seq, r.event.peak_index, r.id),
    });
    evHost.style.height = '260px';
    et.setRows(evs);
    const first = ts.seqSel && rows.some((/** @type {any} */ r) => r.seq === ts.seqSel) ? ts.seqSel : (rows.find((/** @type {any} */ r) => r.events) || rows[0] || {}).seq;
    if (first) renderTimeline(rep, first);
    else tlHost.append(empty('No sequence'));
  };

  /** @param {any} rep @param {string} fmt @param {string} mime */
  const exportRun = async (rep, fmt, mime) => {
    try {
      const text = await api.reportExport(rep.run.id, runOpts(ts), fmt);
      downloadBlob(exportName(`aeb_${rep.run.id}`, fmt), text, mime);
    } catch (e) { toast(`Export failed: ${/** @type {any} */ (e).message}`, 'error'); }
  };

  /** @param {any} rep @param {string} seq */
  const renderTimeline = async (rep, seq) => {
    const host = main.querySelector('.aeb-tl-host');
    if (!host) return;
    clear(host);
    if (live.tl) { live.tl.destroy(); live.tl = null; }
    host.append(loading(`Timeline of ${seq}`));
    try {
      const tl = await api.timeline(rep.run.id, seq, { profile: ts.profile }, { signal: abortAll() });
      if (disposed) return;
      clear(host);
      const pal = palette();
      const rows = timelineRows(tl, pal);
      const wrap = h('div', { class: 'aeb-tl', style: `height:${24 + rows.length * 18}px` });
      host.append(h('div', { class: 'hint' }, `${seq}: ${fmtNum(tl.duration_s, 1)} s, ${tl.index.length} frames; radar ${tl.has_radar ? 'present' : 'absent'}. Click a lane to jump to the frame in the Event / frame view.`), wrap);
      const t = new Timeline(wrap, {
        mode: 'lanes', rowHeight: 18, labelWidth: 120, ariaLabel: `AEB timeline ${seq}`,
        onSeek: (f) => { t.setCursor(f); },
        onPickRow: (_id, f) => { openEvent(rep.run.id, seq, f); },
      });
      t.setFrames(tl.index);
      t.setRows(rows.map((/** @type {any} */ r) => ({ ...r, events: r.events || [] })));
      live.tl = t;
    } catch (e) { if (!isAbortError(e)) { clear(host); host.append(errorBox(e)); } }
  };

  // ------------------------------------------------------------------ event / frame view
  const renderEvent = async () => {
    destroyLive();
    const s = ctx.store.getState();
    if (!s.run || !s.seq) { clear(main); main.append(empty('No frame selected', 'Open an event from the review queue or the run view, or follow an evidence-card link.')); return; }
    const my = ++gen;
    busy(`AEB report of ${s.run}`);
    let rep;
    try { rep = await loadReport(s.run); } catch (e) { if (my === gen && !isAbortError(e)) fail(e); return; }
    if (my !== gen || disposed) return;
    const asked = ts.asked && ts.asked.run === s.run && ts.asked.seq === s.seq ? ts.asked : null;
    const row = asked ? null : (ts.eventId && eventRows(rep).find((/** @type {any} */ r) => r.id === ts.eventId)) || eventAtFrame(rep, s.seq, s.frame);
    clear(main);
    if (row) ts.eventId = row.id;
    const frame = s.frame ?? (row ? row.event.peak_index : 0);
    const left = h('div', { class: 'aeb-ev-card' });
    const bevHost = h('div', { class: 'aeb-bev' });
    const ctl2 = h('div', { class: 'aeb-frame-ctl' });
    main.append(h('div', { class: 'aeb-ev-grid' }, left, card('BEV at the frame: corridor, ego path, predicted paths', [ctl2, bevHost,
      h('div', { class: 'legend' }, h('span', { class: 'legend-item' }, 'blue dashed: corridor'), ' ', h('span', { class: 'legend-item' }, 'green: ego path'), ' ',
        h('span', { class: 'legend-item' }, 'red: target'), ' ', h('span', { class: 'legend-item' }, 'amber: collision predicted'), ' ', h('span', { class: 'legend-item' }, 'grey: not a target'))],
    { kind: 'observation', subtitle: 'surrogate' })));
    if (row) left.append(eventCard(rep, row)); else if (asked) left.append(askedNote(asked));
    else left.append(empty('No activation here', `Sequence ${s.seq} has no activation around frame ${frame}; the BEV still shows what the surrogate sees.`));
    // BEV
    const bev = new BevCanvas(bevHost, { ariaLabel: 'AEB BEV overlay', range: { x: [-20, 80], y: [-25, 25] }, rings: true,
      tooltip: (p) => (p && p.kind === 'aeb' ? objectTip(lastOverlay && (lastOverlay.objects || []).find((/** @type {any} */ o) => o.id === p.id)) : null) });
    live.bev = bev;
    /** @type {any} */ let lastOverlay = null;
    const hud = h('span', { class: 'aeb-hud' });
    const showFrame = async (/** @type {number} */ f) => {
      try {
        const ov = await api.frame(s.run, s.seq, f, { profile: ts.profile }, { signal: abortAll() });
        if (disposed || !live.bev) return;
        lastOverlay = ov;
        bev.setItems(overlayItems(ov, palette()));
        bev.fit({ x: [-5, 50], y: [-10, 10] }, { silent: true });
        hud.textContent = `frame ${ov.index}, t ${fmtNum(ov.t_s, 2)} s: stage ${ov.decision.stage}, TTC ${fmtTtc(ov.decision.ttc_s)}, ego ${fmtNum(ov.ego.speed_m_s, 1)} m/s`;
        ctx.store.set({ frame: f });
      } catch (e) { if (!isAbortError(e)) toast(`Overlay failed: ${/** @type {any} */ (e).message}`, 'error'); }
    };
    const step = (/** @type {number} */ d) => showFrame(Math.max(0, (ctx.store.getState().frame ?? frame) + d));
    ctl2.append(btn('-5', () => step(-5), 'btn btn-sm'), btn('-1', () => step(-1), 'btn btn-sm'), btn('+1', () => step(1), 'btn btn-sm'), btn('+5', () => step(5), 'btn btn-sm'),
      row ? btn('peak frame', () => showFrame(row.event.peak_index), 'btn btn-sm') : '', hud);
    showFrame(frame);
  };

  /** @param {any} rep @param {any} row */
  const eventCard = (rep, row) => {
    const e = row.event;
    const c = e.card;
    const t = c.target || {};
    const o = c.origin || {};
    const info = triageInfo(e.triage);
    const sup = c.minimal_suppressor || {};
    const hint = c.mi_hint || {};
    const links = cardLinks(c.links);
    return card(`Event ${e.event_id}`, [
      h('div', { class: 'row' }, badge(info.label, info.kind, info.help), badge(`peak ${e.peak_stage}`, stageKind(e.peak_stage)), badge(`min TTC ${fmtTtc(e.min_ttc_s)}`, 'neutral'),
        badge(`expect ${row.expect}: ${row.verdict}, ${row.tested}`, verdictKind(row.verdict, row.full))),
      h('div', { class: 'hint' }, info.help),
      kv([
        ['time', `${fmtNum(e.t_start_s)} to ${fmtNum(e.t_end_s)} s, frames ${e.start_index} to ${e.end_index}, peak frame ${e.peak_index}`],
        ['target', t.det_id === undefined ? 'unknown' : `det ${t.det_id}, track ${t.track_id}, ${t.class}, score ${t.score}, ${t.range_m} m, speed ${t.speed_m_s} m/s, track age ${t.track_age_frames} frames`],
        ['first seen', t.first_index === null || t.first_index === undefined ? '—' : `frame ${t.first_index} (t ${fmtNum(t.first_t_s)} s)`],
        ['origin', `slot ${o.slot_type} (born in ${o.birth_slot_type} slot), FOV sector ${o.sector}`],
        ['radar support', c.sensor_support ? (c.sensor_support.radar_available ? `${c.sensor_support.radar_points} point(s), RCS ${fmtNum(c.sensor_support.rcs_mean, 1)}, Doppler residual ${fmtNum(c.sensor_support.doppler_residual_m_s)} m/s` : 'no radar data in this run') : '—'],
        ['yaw flips > 30 deg', (c.yaw_flips || []).length ? c.yaw_flips.map((/** @type {any} */ f) => `frame ${f.index}: ${f.delta_deg} deg`).join(', ') : 'none'],
        ['minimal suppressor', sup.gate ? `${sup.gate} (the first gate that would have removed it in enforce mode)` : `none${sup.all_gates_remove ? '; all gates together would remove it' : ''}`],
        ['MI hint', h('span', null, badge(hint.id || 'none', 'hyp', 'hypothesis, not a diagnosis'), ' ', hint.text || '', hint.rule ? h('span', { class: 'hint' }, ` [${hint.rule}]`) : null)],
        ['check', checkText(e.classify)],
      ]),
      h('h4', null, 'Gates'),
      (c.gates || []).length ? h('ul', { class: 'aeb-list' }, c.gates.map((/** @type {any} */ g) => h('li', null, badge(g.passed === null ? 'n/a' : g.passed ? 'pass' : 'FAIL', g.passed === false ? 'fp' : g.passed ? 'tp' : 'neutral'), ' ', gateLine(g)))) : h('div', { class: 'hint' }, 'No gate evaluated.'),
      h('h4', null, 'Counterfactuals'),
      Object.keys(c.counterfactuals || {}).length ? h('ul', { class: 'aeb-list' }, Object.entries(c.counterfactuals).map(([k, v]) => h('li', null, `${k}: ${/** @type {any} */ (v).removed ? 'REMOVES the event' : 'keeps the event'}`))) : h('div', { class: 'hint' }, 'none'),
      h('h4', null, 'Triage rules (first that applies wins)'),
      h('ul', { class: 'aeb-list' }, (e.rules || []).map((/** @type {any} */ r) => h('li', null, badge(r.applies ? 'YES' : 'no', r.applies ? 'warn' : 'neutral'), ` ${r.rule}: ${r.detail}`))),
      e.signals_note ? h('div', { class: 'hint' }, e.signals_note) : null,
      c.attribution ? h('div', { class: 'hint' }, `Camera vs radar: ${c.attribution.camera_vs_radar}. ${c.attribution.explain}`) : null,
      h('h4', null, 'Jump'),
      h('div', { class: 'row aeb-links' }, links.map((l) => h('a', { class: 'btn btn-sm', href: l.href }, l.label))),
      h('h4', null, 'Review'),
      markEditor({ run: rep.run.id, seq: e.seq, event_id: e.event_id, peak_frame: e.peak_index, det_id: t.det_id, slot: o.slot, track_id: t.track_id }),
    ], { kind: 'observation', subtitle: 'evidence card' });
  };

  // ------------------------------------------------------------------ dispatch
  // The review view (events across nights, clips, verdicts) is loaded on demand and has its own failure handling.
  /** @type {{destroy: () => void} | null} */ let reviewView = null;
  const destroyReview = () => { if (reviewView) { reviewView.destroy(); reviewView = null; } };
  async function renderReview() {
    destroyLive();
    clear(main);
    const host = h('div', { class: 'aeb-review' });
    main.append(host);
    try {
      const mod = await import('./aeb_review.js');
      if (disposed || ts.view !== 'review') return;
      reviewView = mod.mountReview(host, ctx, ts);
    } catch (e) { clear(main); main.append(errorBox(e, renderReview)); }
  }

  function render() {
    if (disposed) return;
    destroyReview();
    if (ts.view === 'review') renderReview();
    else if (ts.view === 'run') renderRun();
    else if (ts.view === 'event') renderEvent();
    else renderScreen();
  }

  drawToolbar();
  api.profiles().then((p) => { profiles = p; if (!disposed) drawToolbar(); }).catch(() => { /* the default profile list is enough */ });
  // another run chosen in the header: the run / event view follows it (the report is per run)
  const unsubRun = ctx.store.subscribe(() => { if (!quiet && !disposed && ts.view !== 'screen' && ts.view !== 'review') { report = null; reportKey = null; render(); } }, (s) => [s.run]);
  // another sequence of the same run: the event view must not keep the verdict of the old one
  const unsubSeq = ctx.store.subscribe((s, prev) => { if (!quiet && !disposed && ts.view === 'event' && s.run === prev.run) { ts.eventId = null; ts.asked = null; render(); } }, (s) => [s.seq]);
  render();

  return {
    unmount() {
      disposed = true;
      if (ctl) ctl.abort();
      unsubRun();
      unsubSeq();
      destroyReview();
      destroyLive();
      clear(root);
    },
  };
}
