// @ts-check
/**
 * Flight Recorder tab (W22): the trigger events of a (long, possibly GT-less) run on one timeline across all
 * sequences, the persisted windows around them, per-trigger statistics, and "follow live" for a run that is still
 * being written (polls /api/x/recorder/runs/{run}/tail and appends new frames and events).
 *
 * Click an event (timeline tick or table row) to jump to its frame and select its slot / track in every tab; the
 * buttons next to the selected event open it in FP Backtrace, Sampling Microscope, Tracking or Detections.
 * Backend: /api/x/recorder/ (ext/recorder.py). Contract: docs/architecture/RECORDER_PATCHES_DESIGN.md section 1.
 */
import { h, clear, isAbortError } from '../../core/util.js';
import { palette, withAlpha } from '../../core/colors.js';
import { card, empty, errorBox, loading, badge, chips, toast } from '../../components/ui.js';
import { RecorderApi } from './recorder_api.js';
import { nextEmpty } from '../_shared.js';
import {
  TRIGGER_LABEL, buildAxis, emptyFollow, eventPatch, filterEvents, fmtValue, laneIds, levelRuns, mergeTail,
  nearestEvent, newestFrame, posOf, posToPx, pxToPos, statsRows, triggerColor, triggerCounts, windowSpans,
} from './recorder_logic.js';

/** @typedef {import('../registry.js').AppContext} AppContext */

const LANE_H = 15;
const X0 = 132;
const POLL_CHOICES = [1000, 2000, 5000];
const MAX_ROWS = 400;

/** @param {HTMLElement} root @param {AppContext} ctx */
export function mount(root, ctx) {
  const ts = ctx.tabState('recorder');
  ts.enabled = ts.enabled instanceof Set ? ts.enabled : null;   // null = all triggers
  ts.follow = !!ts.follow;
  ts.jumpNewest = ts.jumpNewest ?? false;
  ts.poll = ts.poll || 2000;
  const api = new RecorderApi(ctx.client.base || '');
  let st = emptyFollow();
  /** @type {any} */ let info = null;
  /** @type {any} */ let stats = null;
  /** @type {string | null} */ let run = null;
  /** @type {any} */ let selected = null;
  /** @type {AbortController | null} */ let ctl = null;
  /** @type {ReturnType<typeof setTimeout> | null} */ let timer = null;
  let polling = false;
  let lastPoll = '';
  let disposed = false;

  const toolbar = h('div', { class: 'tab-toolbar' });
  const head = h('div', { class: 'rc-head' });
  const tlHost = h('div', { class: 'rc-timeline' });
  const canvas = /** @type {HTMLCanvasElement} */ (h('canvas', { class: 'rc-canvas', 'aria-label': 'Recorder event timeline' }));
  tlHost.append(canvas);
  const filterHost = h('div', { class: 'rc-filters' });
  const selHost = h('div', { class: 'rc-selected' });
  const winHost = h('div', { class: 'rc-table-host' });
  const evHost = h('div', { class: 'rc-table-host' });
  const statsHost = h('div');
  const body = h('div', { class: 'tab-body tab-scroll' },
    head,
    card('Event timeline (all sequences)', [filterHost, tlHost, selHost,
      h('div', { class: 'hint' }, 'One lane per trigger; shaded spans are the persisted windows; the strip below marks frames written at full level (bright) and background level (dim). Click a tick to jump to the event and select its slot / track; click elsewhere to jump to that frame.')],
    { kind: 'observation', subtitle: 'W22 flight recorder' }),
    h('div', { class: 'rc-grid' },
      card('Windows', winHost, { kind: 'observation' }),
      card('Events', evHost, { kind: 'observation' })),
    card('Per-trigger statistics', statsHost, { kind: 'observation' }));
  root.append(h('div', { class: 'tab recorder' }, toolbar, body));

  // ------------------------------------------------------------------ data
  const stopTimer = () => { if (timer) { clearTimeout(timer); timer = null; } };
  const schedule = () => {
    stopTimer();
    if (!ts.follow || disposed) return;
    timer = setTimeout(() => { poll(); }, ts.poll);
  };

  const loadAll = async () => {
    stopTimer();
    if (ctl) ctl.abort();
    ctl = new AbortController();
    const signal = ctl.signal;
    st = emptyFollow();
    info = null;
    stats = null;
    selected = null;
    run = ctx.store.getState().run;
    renderToolbar();
    clear(head);
    if (!run) {
      head.append(nextEmpty(ctx, 'capture'));
      draw();
      return;
    }
    head.append(loading('Loading recorder events…'));
    try {
      const myRun = run;
      const [inf, ...rest] = await Promise.all([api.info(myRun, { signal }), api.stats(myRun, { signal })]);
      info = inf;
      stats = rest[0];
      // full tail (paged when the run is very long)
      for (let guard = 0; guard < 50; guard++) {
        const t = await api.tail(myRun, st.cursor, st.ecursor, { signal });
        if (signal.aborted || run !== myRun) return;
        mergeTail(st, t);
        if (!t.frames_truncated) break;
      }
    } catch (err) {
      if (isAbortError(err)) return;
      clear(head);
      head.append(errorBox(err, () => loadAll()));
      return;
    }
    renderAll();
    schedule();
  };

  const poll = async () => {
    if (!ts.follow || polling || !run || disposed) return;
    polling = true;
    const myRun = run;
    try {
      const t = await api.tail(myRun, st.cursor, st.ecursor);
      if (disposed || run !== myRun) return;
      const { addedFrames, addedEvents } = mergeTail(st, t);
      lastPoll = new Date().toLocaleTimeString();
      if (addedFrames || addedEvents || t.reset) {
        // other tabs re-read the manifest / summary of this run on their next load
        ctx.client.invalidate(`/api/runs/${encodeURIComponent(myRun)}/`);
        if (addedEvents) stats = await api.stats(myRun).catch(() => stats);
        if (ts.jumpNewest) {
          const nf = newestFrame(st);
          if (nf) ctx.store.set({ seq: nf.seq_id, frame: nf.index });
        }
        renderAll();
      } else {
        renderToolbar();
      }
    } catch (err) {
      if (!isAbortError(err)) {
        lastPoll = `error: ${/** @type {any} */ (err).message || err}`;
        renderToolbar();
      }
    } finally {
      polling = false;
      schedule();
    }
  };

  // ------------------------------------------------------------------ navigation
  /** @param {any} e @param {string} [tab] */
  const goEvent = (e, tab) => {
    selected = e;
    const patch = eventPatch(e);
    if (tab) ctx.navigate(tab, patch);
    else ctx.store.set(patch);
    renderSelected();
    draw();
  };

  // ------------------------------------------------------------------ rendering
  const renderToolbar = () => {
    clear(toolbar);
    const s = ctx.store.getState();
    const followCb = h('input', { type: 'checkbox', checked: ts.follow, onchange: (/** @type {Event} */ ev) => {
      ts.follow = /** @type {HTMLInputElement} */ (ev.target).checked;
      if (ts.follow) poll(); else stopTimer();
      renderToolbar();
    } });
    const jumpCb = h('input', { type: 'checkbox', checked: ts.jumpNewest, onchange: (/** @type {Event} */ ev) => { ts.jumpNewest = /** @type {HTMLInputElement} */ (ev.target).checked; } });
    const pollSel = /** @type {HTMLSelectElement} */ (h('select', { class: 'select', 'aria-label': 'Poll interval', onchange: (/** @type {Event} */ ev) => { ts.poll = Number(/** @type {HTMLSelectElement} */ (ev.target).value); schedule(); } },
      ...POLL_CHOICES.map((ms) => h('option', { value: String(ms), selected: ms === ts.poll }, `${ms / 1000} s`))));
    const prog = info && info.progress ? info.progress : null;
    const state = st.state || (prog ? prog.state : null);
    toolbar.append(
      h('span', { class: 'fb-label' }, 'run'), h('span', { class: 'mono' }, s.run || '—'),
      state ? badge(state, state === 'running' ? 'warn' : state === 'failed' ? 'fp' : 'tp', 'capture state (progress.json)') : null,
      h('label', { class: 'field', title: 'Poll the tail of the run and append new frames and events' }, followCb, h('span', null, 'follow live')),
      pollSel,
      h('label', { class: 'field', title: 'While following, jump the global frame to the newest written frame' }, jumpCb, h('span', null, 'jump to newest')),
      h('button', { class: 'btn btn-sm', title: 'Reload everything', onclick: () => loadAll() }, '↻'),
      h('span', { class: 'spacer' }),
      h('span', { class: 'hint mono rc-status' }, `${st.frames.length} frames · ${st.events.length} events${ts.follow ? ` · polled ${lastPoll || '…'}` : ''}`),
    );
  };

  const renderHead = () => {
    clear(head);
    if (!info) return;
    const rec = info.recorder;
    if (!info.available) {
      head.append(h('div', { class: 'note' }, badge('no recorder data', 'warn'),
        ' This run has no flight-recorder block (manifest.source.recorder) and no events.jsonl. Capture with --recorder (schema 1.4) or generate a synthetic run with make_synthetic_run.py --recorder. "follow live" still works: it tails new frames of any run.'));
      return;
    }
    const fr = stats ? stats.frames : null;
    head.append(h('div', { class: 'rc-summary' },
      h('span', null, h('b', null, String(st.events.length)), ' events'),
      h('span', null, h('b', null, String(st.windows.length)), ' windows'),
      fr ? h('span', null, h('b', null, String(fr.full)), ' full + ', h('b', null, String(fr.background)), ' background frames',
        fr.dropped ? ` · ${fr.dropped} dropped` : '', fr.simulated ? ` · ${fr.simulated} simulated` : '') : null,
      stats && stats.coverage_full !== null ? h('span', null, `coverage ${(100 * stats.coverage_full).toFixed(0)} % at full level`) : null,
      rec ? h('span', { class: 'dim' }, `pre ${rec.pre ?? '?'} · post ${rec.post ?? '?'} · background ${rec.background ?? '?'}${rec.max_mb ? ` · ring ≤ ${rec.max_mb} MB` : ''}`) : null,
      stats && stats.window_source === 'derived' ? badge('windows derived from events', 'warn', 'the manifest does not list windows for every event yet (run still being written?)') : null,
      info.partial_tail ? badge('events.jsonl: last line still being written', 'warn') : null));
    if (stats && stats.problems && stats.problems.length) head.append(h('div', { class: 'note' }, badge('events.jsonl', 'warn'), ` ${stats.problems.length} problem(s): ${stats.problems.slice(0, 3).join('; ')}`));
  };

  const pal = () => palette();
  const colors = () => pal().sensors;

  const renderFilters = () => {
    clear(filterHost);
    const configured = info && info.recorder && Array.isArray(info.recorder.triggers) ? info.recorder.triggers.map((/** @type {any} */ t) => t.id) : [];
    const lanes = laneIds(st.events, configured);
    const counts = triggerCounts(st.events);
    const sel = ts.enabled || new Set(lanes);
    filterHost.append(chips(lanes.map((t) => ({ value: t, label: `${TRIGGER_LABEL[t] || t} (${counts[t] || 0})`, color: triggerColor(t, colors()) })), sel, (next) => {
      ts.enabled = next.size === lanes.length ? null : next;
      renderAll();
    }, 'Trigger filter'),
    h('button', { class: 'btn btn-sm', onclick: () => { ts.enabled = null; renderAll(); } }, 'all'),
    h('button', { class: 'btn btn-sm', onclick: () => { ts.enabled = new Set(); renderAll(); } }, 'none'));
  };

  /** @type {{axis: ReturnType<typeof buildAxis>, lanes: string[], width: number} | null} */
  let geom = null;
  const draw = () => {
    const p = pal();
    const axis = buildAxis(st.frames);
    const configured = info && info.recorder && Array.isArray(info.recorder.triggers) ? info.recorder.triggers.map((/** @type {any} */ t) => t.id) : [];
    const lanes = laneIds(st.events, configured);
    const dpr = window.devicePixelRatio || 1;
    const W = Math.max(320, tlHost.clientWidth || 800);
    const H = 18 + Math.max(1, lanes.length) * LANE_H + 26;
    canvas.style.width = `${W}px`;
    canvas.style.height = `${H}px`;
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
    const g = /** @type {CanvasRenderingContext2D} */ (canvas.getContext('2d'));
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.fillStyle = p.bg;
    g.fillRect(0, 0, W, H);
    const width = W - X0 - 8;
    geom = { axis, lanes, width };
    const n = axis.n;
    const top = 18;
    const lanesBottom = top + lanes.length * LANE_H;
    g.font = '11px system-ui, sans-serif';
    if (!n) {
      g.fillStyle = p.textDim;
      g.fillText('no frames', X0, top + 12);
      return;
    }
    // sequence bands
    axis.bands.forEach((b, k) => {
      const xa = posToPx(b.start - 0.5, X0, width, n), xb = posToPx(b.end + 0.5, X0, width, n);
      if (k % 2) { g.fillStyle = withAlpha(p.gridStrong, 0.25); g.fillRect(xa, top, xb - xa, lanesBottom - top); }
      g.fillStyle = p.textDim;
      g.fillText(b.seq_id, xa + 3, 12);
      g.strokeStyle = p.gridStrong;
      g.beginPath(); g.moveTo(xa + 0.5, 0); g.lineTo(xa + 0.5, H); g.stroke();
    });
    // windows
    for (const w of windowSpans(axis, st.windows)) {
      const xa = posToPx(w.a - 0.5, X0, width, n), xb = posToPx(w.b + 0.5, X0, width, n);
      g.fillStyle = withAlpha(p.accent, 0.13);
      g.fillRect(xa, top, Math.max(1, xb - xa), lanesBottom - top);
      g.strokeStyle = withAlpha(p.accent, 0.5);
      g.strokeRect(xa + 0.5, top + 0.5, Math.max(1, xb - xa) - 1, lanesBottom - top - 1);
    }
    // lanes
    lanes.forEach((l, i) => {
      const y = top + i * LANE_H;
      g.strokeStyle = p.grid;
      g.beginPath(); g.moveTo(X0, y + LANE_H - 0.5); g.lineTo(X0 + width, y + LANE_H - 0.5); g.stroke();
      const on = !ts.enabled || ts.enabled.has(l);
      g.fillStyle = on ? triggerColor(l, colors()) : p.textDim;
      g.fillRect(6, y + 4, 8, 8);
      g.fillStyle = on ? p.text : p.textDim;
      g.fillText(TRIGGER_LABEL[l] || l, 18, y + 11);
    });
    // events
    const shown = filterEvents(st.events, ts.enabled);
    for (const e of shown) {
      const li = lanes.indexOf(e.trigger);
      if (li < 0) continue;
      const pos = posOf(axis, e.seq_id, e.index);
      if (pos < 0) continue;
      const x = posToPx(pos, X0, width, n);
      const y = top + li * LANE_H;
      g.fillStyle = triggerColor(e.trigger, colors());
      g.fillRect(Math.round(x) - 1, y + 2, 3, LANE_H - 4);
      if (e.synthetic_planted) { g.strokeStyle = p.text; g.strokeRect(Math.round(x) - 2.5, y + 1.5, 5, LANE_H - 3); }
      if (selected && selected.event_id === e.event_id) { g.strokeStyle = p.select; g.lineWidth = 2; g.strokeRect(Math.round(x) - 4, y + 0.5, 8, LANE_H - 1); g.lineWidth = 1; }
    }
    // level strip
    const ly = lanesBottom + 4;
    for (const r of levelRuns(axis)) {
      const xa = posToPx(r.start - 0.5, X0, width, n), xb = posToPx(r.end + 0.5, X0, width, n);
      g.fillStyle = r.level === 'full' ? p.accent : r.level === 'background' ? withAlpha(p.textDim, 0.35) : withAlpha(p.textDim, 0.15);
      g.fillRect(xa, ly, Math.max(1, xb - xa), 7);
    }
    g.fillStyle = p.textDim;
    g.fillText('level', 18, ly + 7);
    g.fillText(`${n} written frames`, X0, ly + 21);
    // cursor (global frame)
    const s = ctx.store.getState();
    if (s.seq) {
      const cp = axis.pos.get(`${s.seq}/${s.frame}`);
      if (cp !== undefined) {
        const x = posToPx(cp, X0, width, n);
        g.strokeStyle = p.select;
        g.lineWidth = 1.5;
        g.beginPath(); g.moveTo(x, top - 4); g.lineTo(x, ly + 9); g.stroke();
        g.lineWidth = 1;
      }
    }
  };

  /** @param {MouseEvent} ev */
  const hit = (ev) => {
    if (!geom || !geom.axis.n) return null;
    const r = canvas.getBoundingClientRect();
    const px = ev.clientX - r.left, py = ev.clientY - r.top;
    if (px < X0) return null;
    const pos = pxToPos(px, X0, geom.width, geom.axis.n);
    const li = Math.floor((py - 18) / LANE_H);
    const lane = li >= 0 && li < geom.lanes.length ? geom.lanes[li] : undefined;
    const tol = Math.max(1.5, (geom.axis.n / geom.width) * 5);
    const shown = filterEvents(st.events, ts.enabled);
    const e = lane ? nearestEvent(geom.axis, shown, pos, tol, lane) : null;
    return { pos, e };
  };
  canvas.addEventListener('click', (ev) => {
    const r = hit(ev);
    if (!r) return;
    if (r.e) goEvent(r.e);
    else {
      const f = geom && geom.axis.frames[r.pos];
      if (f) ctx.store.set({ seq: f.seq_id, frame: f.index });
    }
  });
  canvas.addEventListener('mousemove', (ev) => {
    const r = hit(ev);
    if (!r || !geom) { canvas.title = ''; return; }
    const f = geom.axis.frames[r.pos];
    canvas.title = r.e ? `${r.e.event_id} · ${r.e.trigger} · ${r.e.seq_id}/${r.e.index}\n${r.e.summary || ''}\nvalue ${fmtValue(r.e.value)} (threshold ${fmtValue(r.e.threshold)})`
      : f ? `${f.seq_id}/${f.index} · ${f.level || 'level unknown'}` : '';
  });

  const deepButtons = (/** @type {any} */ e) => [
    h('button', { class: 'btn btn-sm', onclick: () => goEvent(e, 'explain'), title: 'Explain the selected slot / detection' }, 'FP Backtrace →'),
    h('button', { class: 'btn btn-sm', onclick: () => goEvent(e, 'microscope') }, 'Microscope →'),
    h('button', { class: 'btn btn-sm', onclick: () => goEvent(e, 'tracking') }, 'Tracking →'),
    h('button', { class: 'btn btn-sm', onclick: () => goEvent(e, 'detections') }, 'Detections →'),
  ];

  const renderSelected = () => {
    clear(selHost);
    if (!selected) return;
    const e = selected;
    selHost.append(h('div', { class: 'rc-sel' },
      h('span', { class: 'rc-swatch', style: `background:${triggerColor(e.trigger, colors())}` }),
      h('b', null, TRIGGER_LABEL[e.trigger] || e.trigger), ` ${e.event_id} · ${e.seq_id}/${e.index}`,
      Number.isInteger(e.slot) ? ` · slot ${e.slot}` : '', Number.isInteger(e.track_id) ? ` · track ${e.track_id}` : '',
      ` · value ${fmtValue(e.value)} (thr ${fmtValue(e.threshold)}) `,
      e.synthetic_planted ? badge(`planted: ${e.synthetic_planted}`, 'neutral', 'synthetic run: this anomaly was planted') : null,
      h('span', { class: 'rc-sel-sum' }, e.summary || ''),
      h('span', { class: 'rc-sel-btns' }, ...deepButtons(e))));
  };

  const renderWindows = () => {
    clear(winHost);
    if (!st.windows.length) {
      winHost.append(empty('No windows', info && info.available ? 'No trigger fired yet.' : 'No recorder data in this run.'));
      return;
    }
    const byId = new Map(st.events.map((e) => [e.event_id, e]));
    const rows = st.windows.map((/** @type {any} */ w) => {
      const first = (w.events || []).map((/** @type {string} */ id) => byId.get(id)).find(Boolean);
      const trig = triggerCounts((w.events || []).map((/** @type {string} */ id) => byId.get(id)).filter(Boolean));
      return h('tr', { class: 'clickable', title: 'Jump to the first event of this window', onclick: () => { if (first) goEvent(first); else ctx.store.set({ seq: w.seq_id, frame: w.start }); } },
        h('td', { class: 'mono' }, w.window_id || ''), h('td', { class: 'mono' }, w.seq_id), h('td', { class: 'mono' }, `${w.start}–${w.end}`),
        h('td', { class: 'num' }, String(w.frames_written ?? w.end - w.start + 1)),
        h('td', null, ...Object.entries(trig).map(([t, c]) => h('span', { class: 'rc-chip', style: `--c:${triggerColor(t, colors())}` }, `${TRIGGER_LABEL[t] || t}${c > 1 ? ` ×${c}` : ''}`))));
    });
    winHost.append(h('table', { class: 'tbl compact' },
      h('thead', null, h('tr', null, h('th', null, 'window'), h('th', null, 'seq'), h('th', null, 'frames'), h('th', null, 'written'), h('th', null, 'events'))),
      h('tbody', null, rows)));
  };

  const renderEvents = () => {
    clear(evHost);
    const shown = filterEvents(st.events, ts.enabled);
    if (!shown.length) {
      evHost.append(empty(st.events.length ? 'No event matches the trigger filter' : 'No events', st.events.length ? 'Enable more triggers above.' : ''));
      return;
    }
    const rows = shown.slice(0, MAX_ROWS).map((e) => h('tr', { class: `clickable ${selected && selected.event_id === e.event_id ? 'row-active' : ''}`, onclick: () => goEvent(e) },
      h('td', { class: 'mono' }, e.event_id), h('td', null, h('span', { class: 'rc-chip', style: `--c:${triggerColor(e.trigger, colors())}` }, TRIGGER_LABEL[e.trigger] || e.trigger)),
      h('td', { class: 'mono' }, `${e.seq_id}/${e.index}`), h('td', { class: 'num' }, Number.isInteger(e.slot) ? String(e.slot) : '—'),
      h('td', { class: 'num' }, Number.isInteger(e.track_id) ? String(e.track_id) : '—'),
      h('td', { class: 'num mono' }, `${fmtValue(e.value)} / ${fmtValue(e.threshold)}`),
      h('td', { class: 'rc-sum' }, e.summary || '', e.synthetic_planted ? h('span', { class: 'dim' }, ` (planted: ${e.synthetic_planted})`) : '')));
    evHost.append(h('table', { class: 'tbl compact' },
      h('thead', null, h('tr', null, h('th', null, 'event'), h('th', null, 'trigger'), h('th', null, 'frame'), h('th', null, 'slot'), h('th', null, 'track'), h('th', null, 'value / thr'), h('th', null, 'summary'))),
      h('tbody', null, rows)),
    shown.length > MAX_ROWS ? h('div', { class: 'hint' }, `showing ${MAX_ROWS} of ${shown.length}`) : '');
  };

  const renderStats = () => {
    clear(statsHost);
    const rows = statsRows(stats);
    if (!rows.length) {
      statsHost.append(empty('No trigger statistics', info && info.available ? '' : 'No recorder data in this run.'));
      return;
    }
    statsHost.append(h('table', { class: 'tbl compact' },
      h('thead', null, h('tr', null, h('th', null, 'trigger'), h('th', null, 'events'), h('th', null, 'frames'), h('th', null, 'windows'), h('th', null, 'per 1000 frames'), h('th', null, 'value min / median / max'), h('th', null, 'threshold'), h('th', null, 'planted'), h('th', null, 'fires when'))),
      h('tbody', null, rows.map((r) => h('tr', { class: 'clickable', title: 'Show only this trigger', onclick: () => { ts.enabled = new Set([r.trigger]); renderAll(); } },
        h('td', null, h('span', { class: 'rc-chip', style: `--c:${triggerColor(r.trigger, colors())}` }, TRIGGER_LABEL[r.trigger] || r.trigger), r.configured ? '' : h('span', { class: 'dim' }, ' (not configured)')),
        h('td', { class: 'num' }, String(r.count)), h('td', { class: 'num' }, String(r.frames)), h('td', { class: 'num' }, String(r.windows)),
        h('td', { class: 'num' }, r.rate === null || r.rate === undefined ? '—' : String(r.rate)), h('td', { class: 'mono' }, r.value),
        h('td', { class: 'mono' }, r.threshold), h('td', { class: 'num' }, String(r.planted)), h('td', { class: 'dim' }, r.description))))),
    h('div', { class: 'hint' }, 'Thresholds and parameters as configured in the run (manifest.source.recorder.triggers). "planted" counts synthetic anomalies with a known cause.'));
  };

  const renderAll = () => {
    renderToolbar();
    renderHead();
    renderFilters();
    draw();
    renderSelected();
    renderWindows();
    renderEvents();
    renderStats();
  };

  const ro = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(() => draw()) : null;
  if (ro) ro.observe(tlHost);
  const unsubRun = ctx.store.subscribe(() => loadAll(), (s) => [s.run]);
  const unsubFrame = ctx.store.subscribe(() => draw(), (s) => [s.seq, s.frame]);
  loadAll().catch((err) => { if (!isAbortError(err)) toast(String(err), 'error'); });
  return {
    unmount() {
      disposed = true;
      stopTimer();
      if (ctl) ctl.abort();
      if (ro) ro.disconnect();
      unsubRun();
      unsubFrame();
    },
  };
}
