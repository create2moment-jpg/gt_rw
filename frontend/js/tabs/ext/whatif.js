// @ts-check
/**
 * What-if tab (W19, live what-if replay): open a session on the current run/frame (follows the global selection;
 * arrives from the FP backtrace through the store's selected detection), build interventions (presets: drop each
 * sensor for this detection, clear memory, inject a query by clicking the BEV, move the selected slot; sliders for
 * threshold / top-k / memory / stride; ego motion relative to the recorded one (shown automatically with a
 * per-sequence ego strip) and Δt presets; calibration perturbation; attention blocks), run them and inspect
 * the result: BEV with baseline (dashed) vs intervened boxes, diff table, per-layer score chart of the selected slot,
 * history (undo, compare two entries) and JSON export. Backend: /api/x/live/ (ext/live.py), engine "synthetic" on
 * any run or "model" through the localhost model server (adapters/live).
 */
import { h, clear, fmt, isAbortError, downloadBlob } from '../../core/util.js';
import { palette, statusColor, withAlpha } from '../../core/colors.js';
import { card, empty, errorBox, loading, badge, kv, simpleTable, toast } from '../../components/ui.js';
import { BevCanvas } from '../../components/BevCanvas.js';
import { createChart } from '../../components/charts.js';
import { className, frameList } from '../../core/frameIndex.js';
import { watchFrame, stateOverlay, nextEmpty, applyPick } from '../_shared.js';
import { LiveApi } from './whatif_api.js';
import * as W from './whatif_logic.js';

/** @type {W.SessionKeeper | null} the session outlives the tab (one per page) */
let KEEPER = null;
const keeperFor = (/** @type {LiveApi} */ api) => {
  if (!KEEPER) {
    /** @type {any} */ let storage = null;
    try { storage = globalThis.sessionStorage || null; } catch { storage = null; }
    KEEPER = new W.SessionKeeper((sid) => api.close(sid), storage);
  }
  return KEEPER;
};

/** @typedef {import('../registry.js').AppContext} AppContext */
/** @typedef {import('../../api/data.js').FrameBundle} FrameBundle */

/** @param {HTMLElement} root @param {AppContext} ctx */
export function mount(root, ctx) {
  const ts = ctx.tabState('whatif');
  ts.engine = ts.engine || 'synthetic';
  ts.preroll = ts.preroll ?? 0;
  /** @type {any[]} */
  ts.pending = ts.pending || [];
  const api = new LiveApi(ctx.client.base || '');
  const keeper = keeperFor(api);
  let alive = true;
  let openGen = 0;
  /** @type {FrameBundle | null} */ let bundle = null;
  /** @type {any} */ let session = null;
  /** @type {any} */ let result = null;
  /** @type {any} */ let sweep = null;
  /** @type {any[]} */ let history = [];
  /** @type {string[]} */ let compareSel = [];
  /** @type {any} */ let compareRes = null;
  /** @type {'inject' | 'move' | null} */ let clickMode = null;
  let sessKey = '';
  let busy = false;
  /** @type {any} */ let sessErr = null;
  /** @type {Array<() => void>} */ let bag = [];
  /** @type {Array<() => void>} */ let egoBag = [];
  /** @type {BevCanvas | null} */ let bev = null;
  let bevFitted = false;

  const toolbar = h('div', { class: 'tab-toolbar' });
  const left = h('div', { class: 'wi-left' });
  const right = h('div', { class: 'wi-right' });
  const body = h('div', { class: 'tab-body tab-scroll' }, h('div', { class: 'wi-grid' }, left, right));
  root.append(h('div', { class: 'tab whatif' }, toolbar, body));
  const overlay = stateOverlay(body, () => watcher.reload(), () => nextEmpty(ctx, 'capture'));
  const bevHost = h('div', { class: 'wi-bev' });
  bev = new BevCanvas(bevHost, {
    ariaLabel: 'What-if BEV: baseline (dashed) vs intervened boxes',
    onPick: (p, ev) => onBevPick(p, ev),
    tooltip: (p) => (p ? `slot ${p.slot}${p.det_id !== null && p.det_id !== undefined ? ` · det ${p.det_id}` : ''} · ${p.role} · ${p.status || ''} ${p.score !== undefined ? fmt(p.score, 3) : ''}` : null),
  });

  const selectedSlot = () => {
    const s = ctx.store.getState();
    if (!bundle) return null;
    const bySel = W.slotOfDet(bundle.frame, s.selectedDet);
    if (bySel !== null) return bySel;
    if (s.selectedQuery !== null && s.selectedQuery >= 0 && s.selectedQuery < (bundle.model.numSlots || Infinity)) return s.selectedQuery;
    return null;
  };
  const unsupported = () => W.unsupportedOps(session);
  const reasonFor = (/** @type {string} */ op) => {
    const u = unsupported();
    if (u[op]) return u[op];
    if (['clear_memory', 'reset_memory_slot', 'memory', 'stride', 'ego_motion', 'ego_perturb', 'dt_override'].includes(op) && session && !W.isTemporal(session)) return 'the model has no temporal memory';
    if (op === 'block_attention' && session && !session.model.self_attention) return 'no self-attention weights for this run';
    return null;
  };

  // ------------------------------------------------------------------ session lifecycle
  const ensureSession = async (force = false) => {
    if (!bundle) return;
    const b = bundle;
    const frames = frameList(b.manifest, b.seq);
    const range = W.sessionRange(frames, b.index, ts.preroll);
    const key = JSON.stringify([ts.engine, b.run, b.seq, range]);
    if (key === sessKey && session && !force) { renderAll(); return; }
    if (sessKey && key !== sessKey) ts.pending = W.portablePending(ts.pending);
    sessKey = key;
    const gen = ++openGen;
    const old = session;
    session = null; result = null; sweep = null; history = []; compareSel = []; compareRes = null; sessErr = null;
    if (old) { keeper.closed(old.id); api.close(old.id).catch(() => {}); }
    // back on the tab: the session (and what was shown) kept while the tab was away
    const kept = force ? null : keeper.take(key);
    if (kept) {
      ({ session, result, history, sweep, compareSel } = kept);
      renderAll();
      return;
    }
    renderAll();
    try {
      let r = null;
      const recalled = force ? null : keeper.recalled();
      if (recalled && recalled.key === key && !keeper.pending(key)) r = await reattach(recalled.sid);
      if (gen !== openGen || !alive) return;
      if (r) {
        keeper.keep(key, r);
        keeper.take(key);
        ({ session, result, history } = r);
      } else {
        const slot = selectedSlot();
        const spec = { engine: ts.engine, run: b.run, seq: b.seq, ...range };
        // not aborted when the tab is left: the model keeps computing and the result waits in the keeper
        const p = (!force && keeper.pending(key)) || keeper.start(key, async () => {
          const s = await api.open(spec);
          return { session: s, result: await api.baseline(s.id, { watch: slot !== null ? [slot] : [] }) };
        });
        const done = await p;
        if (gen !== openGen || !alive) return;
        keeper.take(key);
        session = done.session;
        result = done.result;
      }
      renderAll();
    } catch (err) {
      if (gen !== openGen || !alive || isAbortError(err)) return;
      sessErr = err;
      renderAll();
    }
  };

  /** After a page reload: the server session of the remembered key, with its history (null when it is gone). @param {string} sid */
  const reattach = async (sid) => {
    try {
      const s = await api.get(sid);
      const rows = Array.isArray(s.history) ? s.history : [];
      const hist = rows.map((/** @type {any} */ x) => ({ id: x.id, label: x.label || (x.interventions && x.interventions.length ? '' : 'baseline'), counts: x.counts, diff_n: x.diff_n, timing_ms: x.timing_ms, frame: x.frame }));
      const res = hist.length ? await api.entry(sid, hist[hist.length - 1].id) : await api.baseline(sid, {});
      return { session: s, result: res, history: hist, sweep: null, compareSel: [] };
    } catch {
      keeper.forget();
      return null;
    }
  };

  const run = async (/** @type {any[]} */ ivs, /** @type {string | undefined} */ label) => {
    if (!session || busy) return;
    busy = true;
    renderToolbar();
    const slot = selectedSlot();
    try {
      result = await api.intervene(session.id, { interventions: ivs, watch: slot !== null ? [slot] : [], label });
      history = [...history, { id: result.history_id, label: label || result.described.join('; ') || 'baseline', counts: result.counts, diff_n: result.diff.n, timing_ms: result.timing_ms, frame: result.frame.index }];
      sweep = null;
    } catch (err) {
      showError(err);
    } finally {
      busy = false;
      renderAll();
    }
  };

  const runSweep = async () => {
    const slot = selectedSlot();
    if (!session || slot === null || busy) return;
    busy = true;
    renderToolbar();
    try {
      sweep = await api.sweep(session.id, { variants: W.sweepVariants(session.model, slot), slot });
    } catch (err) {
      showError(err);
    } finally {
      busy = false;
      renderAll();
    }
  };

  /** @param {any} err */
  const showError = (err) => {
    const d = err && err.details;
    toast(d && d.reason ? `Not supported: ${d.reason}` : (err && err.message) || String(err), 'error');
  };

  // ------------------------------------------------------------------ BEV
  /** @param {any} p @param {MouseEvent} ev */
  const onBevPick = (p, ev) => {
    if (clickMode && bev && bundle) {
      const r = bev.canvas.getBoundingClientRect();
      const [x, y] = bev.s2w(ev.clientX - r.left, ev.clientY - r.top);
      const z = 0.8;
      if (clickMode === 'inject') ts.pending = W.addPending(ts.pending, W.injectQuery([x, y, z]));
      else {
        const slot = selectedSlot();
        if (slot !== null) ts.pending = W.addPending(ts.pending, W.moveRef(slot, [x, y, z]));
      }
      clickMode = null;
      renderAll();
      return;
    }
    if (!p || !bundle) return;
    if (p.role === 'gt') { applyPick(ctx, bundle, { type: 'gt', id: p.id }); return; }
    if (p.det_id !== null && p.det_id !== undefined && bundle.fi.detById.has(p.det_id)) applyPick(ctx, bundle, { type: 'det', id: p.det_id });
    else ctx.store.set({ selectedQuery: p.slot, selectedDet: null, selectedTrack: null, selectedGt: null });
  };

  const renderBev = () => {
    if (!bev || !bundle) return;
    const pal = palette();
    const slot = selectedSlot();
    const plan = W.bevPlan(result, { selectedSlot: slot, gt: bundle.frame.gt || [] });
    /** @type {any[]} */ const items = [];
    for (const bx of plan.boxes) {
      if (bx.role === 'gt') {
        items.push({ kind: 'box', center: bx.center, size: bx.size, yaw: bx.yaw, stroke: withAlpha(pal.gt, bx.ignore ? 0.35 : 0.8), width: 1, pick: { role: 'gt', id: bx.id, slot: null }, priority: 0 });
        continue;
      }
      const col = statusColor(bx.status, pal);
      const pick = { role: bx.role, slot: bx.slot, det_id: bx.det_id, status: bx.status, score: bx.score };
      if (bx.role === 'base' || bx.role === 'vanished') {
        items.push({ kind: 'box', center: bx.center, size: bx.size, yaw: bx.yaw, stroke: withAlpha(col, bx.role === 'vanished' ? 0.9 : 0.45), dash: [4, 3], width: bx.role === 'vanished' ? 1.6 : 1, label: bx.role === 'vanished' ? '×' : undefined, pick, priority: 1 });
      } else {
        items.push({ kind: 'box', center: bx.center, size: bx.size, yaw: bx.yaw, stroke: col, fill: withAlpha(col, bx.role === 'appeared' ? 0.25 : 0.08), width: bx.role === 'appeared' ? 2.4 : 1.6, heading: true, selected: bx.selected, label: bx.role === 'appeared' ? '+' : undefined, pick, priority: 2 });
      }
    }
    for (const a of plan.refShifts) items.push({ kind: 'line', points: [a.from, a.to], stroke: withAlpha(pal.textDim, 0.7), width: 1, dash: [2, 2], arrow: true });
    for (const a of plan.arrows) items.push({ kind: 'line', points: [a.from, a.to], stroke: pal.select, width: 1.4, arrow: true });
    for (const m of plan.markers) items.push({ kind: 'point', x: m.x, y: m.y, r: 6, shape: m.kind === 'inject_query' ? 'diamond' : 'cross', fill: pal.select, stroke: pal.select, label: m.kind === 'inject_query' ? `inj s${m.slot}` : `s${m.slot}` });
    bev.range = bundle.model.bevRange;
    bev.setItems(items);
    if (!bevFitted) {  // the canvas is created detached; fit once it has its real size
      requestAnimationFrame(() => { if (bev && bev.width > 50 && bev.height > 50 && !bevFitted) { bev.fit(); bevFitted = true; } });
    }
    bev.setHud(clickMode ? `click the BEV to ${clickMode === 'inject' ? 'inject a query' : 'move the selected slot'} (Esc cancels)` :
      'dashed = baseline · solid = intervened · + appeared · × vanished · arrows = moved' + (plan.refShifts.length ? ' · dotted = memory ref shift' : ''));
  };

  // ------------------------------------------------------------------ rendering
  const renderToolbar = () => {
    clear(toolbar);
    const b = bundle;
    const eng = /** @type {HTMLSelectElement} */ (h('select', { class: 'select', 'aria-label': 'Engine', title: 'synthetic: additive logit model on the bundle; model: the real model via the localhost live server (config/live.toml)', onchange: (/** @type {Event} */ e) => { ts.engine = /** @type {HTMLSelectElement} */ (e.target).value; ensureSession(true); } },
      h('option', { value: 'synthetic' }, 'engine: synthetic'), h('option', { value: 'model' }, 'engine: model server')));
    eng.value = ts.engine;
    const pre = /** @type {HTMLInputElement} */ (h('input', { type: 'number', class: 'num', min: '0', max: '30', step: '1', value: String(ts.preroll), style: 'width:56px', 'aria-label': 'Pre-roll frames', title: 'frames before the focus frame in the session (temporal effects: memory, stride)' }));
    pre.addEventListener('change', () => { const v = Math.max(0, Math.min(30, Math.round(Number(pre.value) || 0))); ts.preroll = v; ensureSession(true); });
    const slot = selectedSlot();
    toolbar.append(...[
      h('span', { class: 'fb-label' }, 'what-if'), eng,
      h('span', { class: 'fb-label' }, 'pre-roll'), pre,
      b ? h('span', { class: 'hint' }, `${b.run} · ${b.seq}/${b.index}`) : null,
      slot !== null ? badge(`slot ${slot}${session ? ' · ' + (session.model.slot_groups.find((/** @type {any} */ g) => slot >= g.start && slot < g.start + g.count) || { kind: '?' }).kind : ''}`, 'neutral', 'selected slot (store selection)') : h('span', { class: 'hint' }, 'select a detection (BEV / FP backtrace) to target a slot'),
      h('span', { class: 'spacer' }),
      busy ? h('span', { class: 'hint' }, 'running…') : null,
      session ? h('span', { class: 'hint', title: (session.notes || []).join('\n') }, `session ${session.id} · ${session.engine}`) : null,
      h('button', { class: 'btn btn-sm', title: 'Export the session (interventions + results) as JSON', disabled: !session, onclick: () => doExport() }, 'Export JSON'),
    ].filter((x) => x !== null));
  };

  const doExport = async () => {
    if (!session) return;
    try {
      const doc = await api.exportSession(session.id);
      downloadBlob(W.exportName(session), JSON.stringify(doc, null, 1), 'application/json');
    } catch (err) { showError(err); }
  };

  /** @param {string} label @param {string} op @param {() => void} fn @param {string} [title] */
  const opBtn = (label, op, fn, title) => {
    const why = reasonFor(op);
    return h('button', { class: 'btn btn-sm', disabled: !!why || !session, title: why ? `Not supported: ${why}` : (title || label), onclick: fn }, label);
  };

  /**
   * Ego-motion interventions: presets relative to the recorded motion (nothing is the default) and an "advanced
   * delta" disclosure for extra motion on top. Poses are never typed in.
   * @param {(iv: any) => void} add @param {boolean} range
   * @param {HTMLInputElement} ex @param {HTMLInputElement} ey @param {HTMLInputElement} eyaw
   */
  const egoControls = (add, range, ex, ey, eyaw) => {
    const av = W.egoAvailability(session);
    const scope = () => (range && ts.egoScope === 'all' ? 'all' : 'focus');
    const scopeSel = range ? /** @type {HTMLSelectElement} */ (h('select', { class: 'select', 'aria-label': 'Ego intervention scope', title: 'apply to the focus frame only or to every replayed frame of the range', onchange: (/** @type {Event} */ e) => { ts.egoScope = /** @type {HTMLSelectElement} */ (e.target).value; } },
      h('option', { value: 'focus' }, 'focus frame'), h('option', { value: 'all' }, 'all replayed frames'))) : null;
    if (scopeSel) scopeSel.value = ts.egoScope === 'all' ? 'all' : 'focus';
    const btns = W.EGO_PRESETS.map((p) => {
      const why = !av.ok ? av.reason : (p.relative && !av.relativeOk ? av.relativeReason : null);
      return h('button', { class: 'btn btn-sm', disabled: !!why || !session, title: why ? `Not available: ${why}` : p.title, onclick: () => add(p.make(scope())) }, p.label);
    });
    const adv = /** @type {HTMLDetailsElement} */ (h('details', { class: 'wi-adv' }, h('summary', { class: 'hint' }, 'advanced delta (extra motion on top of the recording)'),
      h('div', { class: 'wi-row' }, h('span', { class: 'hint' }, 'dx m'), ex, h('span', { class: 'hint' }, 'dy m'), ey, h('span', { class: 'hint' }, 'Δyaw °'), eyaw,
        h('button', { class: 'btn btn-sm', disabled: !av.ok, title: av.ok ? 'rel\' = P(dx, dy, Δyaw) · rel: extra ego motion on top of the recorded one' : `Not available: ${av.reason}`, onclick: () => {
          const t = [Number(ex.value) || 0, Number(ey.value) || 0, 0], yaw = Number(eyaw.value) || 0;
          if (!t[0] && !t[1] && !yaw) return toast('the delta is zero (as recorded): nothing to add', 'info');
          add(W.egoMotion('delta', { translation: t, yaw_deg: yaw, scope: scope() }));
        } }, 'Add'))));
    adv.open = !!ts.egoAdvOpen;
    adv.addEventListener('toggle', () => { ts.egoAdvOpen = adv.open; });
    return h('div', { class: 'wi-ego' }, h('div', { class: 'wi-row' }, ...btns),
      h('div', { class: 'wi-row' }, scopeSel, h('span', { class: 'hint' }, av.ok ? 'default: as recorded (no change); taken from the data' : `Not available: ${av.reason}`)), adv);
  };

  /** Recorded ego motion of the focus frame (automatic, from the data) and the per-sequence strip. */
  const renderEgo = () => {
    egoBag.forEach((fn) => fn()); egoBag = [];
    if (!session || !bundle) return;
    const e = session.ego;
    const rEgo = result && result.ego && result.frame && result.frame.index === bundle.index ? result.ego : null;
    const rec = (rEgo && rEgo.recorded) || (e && e.focus);
    if (!rec && !e) {
      if (W.isTemporal(session)) left.append(card('Recorded ego motion', h('div', { class: 'hint' }, 'this engine reports no ego motion for the session')));
      return;
    }
    const pal = palette();
    const rowsKv = (/** @type {Array<[string, string, string?]>} */ rows) => kv(/** @type {any} */ (rows.map(([k, v, t]) => [k, t ? h('span', { title: t }, v) : v])));
    /** @type {any[]} */ const parts = [rowsKv(W.egoReadoutRows(rec))];
    if (rEgo && rEgo.applied) {
      parts.push(h('div', { class: 'section-title' }, 'Intervened (this result)'), rowsKv(W.egoReadoutRows(rEgo.applied).filter((r) => r[0] !== 'source' && r[0] !== 'speed / yaw rate')
        .map((r) => (r[0] === 'Δt' ? ['Δt the head sees', r[1], 'target-motion prediction: predicted = points + v·Δt'] : r))));
    }
    if (!W.isTemporal(session)) parts.push(h('div', { class: 'hint' }, 'not a temporal model: the ego motion does not enter the head'));
    else if (e && e.has_motion === false) parts.push(h('div', { class: 'hint' }, 'this run has no recorded ego motion (identity ego poses): only the advanced delta changes anything'));
    const st = W.egoStrip(e ? e.strip : [], bundle.index);
    if (st.n > 1) {
      const host = h('div');
      parts.push(host);
      const ch = createChart(host, 'line', { xLabels: st.labels, series: [{ name: 'speed m/s', values: st.speed, color: pal.accent }], right: [{ name: 'yaw rate °/s', values: st.yawRate, color: pal.fp }],
        highlightX: st.focusIdx >= 0 ? st.focusIdx : undefined, fmt: (v) => v.toFixed(1), fmtRight: (v) => v.toFixed(1) }, { height: 110, title: 'ego strip (speed, yaw rate; line = this frame)' });
      egoBag.push(() => ch.destroy());
      const jump = (/** @type {number} */ f) => h('button', { class: 'link', title: `go to frame ${f}`, onclick: () => ctx.store.set({ frame: f }) }, `#${f}`);
      parts.push(h('div', { class: 'hint' }, 'fastest rotation: ', ...st.fastest.flatMap((x) => [jump(x.index), ` ${x.yaw_rate_dps > 0 ? '+' : ''}${fmt(x.yaw_rate_dps, 1)}°/s  `])),
        st.medianDt ? h('div', { class: 'hint' }, `median Δt ${fmt(st.medianDt, 3)} s` + (st.gaps.length ? '; Δt gaps at ' : ''), ...st.gaps.slice(0, 8).flatMap((f) => [jump(f), ' '])) : null);
    }
    left.append(card('Recorded ego motion', parts.filter(Boolean), { subtitle: `frame ${bundle.index} · ${session.engine === 'model' ? 'rel_odometry the head received' : 'from the bundle'}` }));
  };

  const renderBuilder = () => {
    if (!session) return;
    const slot = selectedSlot();
    const m = session.model;
    const add = (/** @type {any} */ iv) => { ts.pending = W.addPending(ts.pending, iv); renderAll(); };
    const targets = W.sensorTargets(m);
    const tSel = /** @type {HTMLSelectElement} */ (h('select', { class: 'select', 'aria-label': 'Sensor target' }, ...targets.map((t) => h('option', { value: t.value }, t.label))));
    const scope = /** @type {HTMLSelectElement} */ (h('select', { class: 'select', 'aria-label': 'Scope' }, h('option', { value: 'slot' }, 'this slot'), h('option', { value: 'all' }, 'all slots')));
    if (slot === null) scope.value = 'all';
    const scale = /** @type {HTMLInputElement} */ (h('input', { type: 'number', class: 'num', min: '0', max: '4', step: '0.1', value: '0', style: 'width:56px', 'aria-label': 'Scale (0 = drop)' }));
    const thr = /** @type {HTMLInputElement} */ (h('input', { type: 'range', min: '0', max: '1', step: '0.01', value: String(m.score_threshold), 'aria-label': 'Score threshold' }));
    const thrV = h('span', { class: 'mono' }, fmt(m.score_threshold, 2));
    thr.addEventListener('input', () => { thrV.textContent = Number(thr.value).toFixed(2); });
    const topk = /** @type {HTMLInputElement} */ (h('input', { type: 'range', min: '1', max: String(m.top_k), step: '1', value: String(m.top_k), 'aria-label': 'Top-k' }));
    const topkV = h('span', { class: 'mono' }, String(m.top_k));
    topk.addEventListener('input', () => { topkV.textContent = topk.value; });
    const memSize = /** @type {HTMLInputElement} */ (h('input', { type: 'range', min: '0', max: String(m.memory_size), step: '1', value: String(m.memory_size), 'aria-label': 'Memory size' }));
    const memV = h('span', { class: 'mono' }, String(m.memory_size));
    memSize.addEventListener('input', () => { memV.textContent = memSize.value; });
    const boost = /** @type {HTMLInputElement} */ (h('input', { type: 'checkbox', checked: true, 'aria-label': 'Active-track boost' }));
    const strideIn = /** @type {HTMLInputElement} */ (h('input', { type: 'range', min: '1', max: '10', step: '1', value: '1', 'aria-label': 'Stride' }));
    const strideV = h('span', { class: 'mono' }, '1');
    strideIn.addEventListener('input', () => { strideV.textContent = strideIn.value; });
    const num = (/** @type {string} */ lbl, /** @type {number} */ v, /** @type {number} */ step) => /** @type {HTMLInputElement} */ (h('input', { type: 'number', class: 'num', value: String(v), step: String(step), style: 'width:58px', 'aria-label': lbl, title: lbl }));
    const ex = num('extra ego dx m', 0, 0.1), ey = num('extra ego dy m', 0, 0.1), eyaw = num('extra ego yaw deg', 0, 0.1);
    const cSel = /** @type {HTMLSelectElement} */ (h('select', { class: 'select', 'aria-label': 'Calibration target' }, ...targets.map((t) => h('option', { value: t.value }, t.label))));
    const cyaw = num('calib yaw deg', 0.5, 0.1), cdx = num('calib dx m', 0, 0.05);
    const partner = num('partner slot', 0, 1);
    partner.value = '';
    // fewer queries: a slot group and how many of its slots stay on
    const qGroups = (m.slot_groups || []).filter((/** @type {any} */ g) => g.count > 1);
    const qSel = /** @type {HTMLSelectElement} */ (h('select', { class: 'select', 'aria-label': 'Slot group' },
      ...qGroups.map((/** @type {any} */ g) => h('option', { value: g.id || g.kind }, `${g.id || g.kind} (${g.count})`))));
    if (qGroups.some((/** @type {any} */ g) => g.kind === 'learned')) qSel.value = qGroups.find((/** @type {any} */ g) => g.kind === 'learned').id || 'learned';
    const qKeep = num('slots kept', Math.max(1, Math.floor(((qGroups.find((/** @type {any} */ g) => (g.id || g.kind) === qSel.value) || { count: 2 }).count) / 2)), 1);
    qSel.addEventListener('change', () => { const g = qGroups.find((/** @type {any} */ x) => (x.id || x.kind) === qSel.value); if (g) qKeep.value = String(Math.max(1, Math.floor(g.count / 2))); });
    const range = session.frames && session.frames.length > 1;

    const presets = h('div', { class: 'wi-row' },
      h('button', { class: 'btn btn-sm btn-primary', disabled: slot === null || busy, title: slot === null ? 'select a detection first' : 'one replay per sensor group with the sensor dropped for this slot only (not stored in the history)', onclick: () => runSweep() }, 'Drop each sensor for this detection'),
      opBtn('Clear memory', 'clear_memory', () => add(W.clearMemory())),
      opBtn(clickMode === 'inject' ? 'Click the BEV…' : 'Inject query here', 'inject_query', () => { clickMode = clickMode === 'inject' ? null : 'inject'; renderBev(); renderBuilderOnly(); }, 'then click the BEV: replaces the lowest-score learned slot'),
      opBtn(clickMode === 'move' ? 'Click the BEV…' : 'Move this slot', 'move_ref', () => { if (slot === null) return toast('select a slot first', 'info'); clickMode = clickMode === 'move' ? null : 'move'; renderBev(); renderBuilderOnly(); }, 'then click the BEV: moves the selected slot\'s reference point'),
      slot !== null && session.model.memory_size && slot >= m.memory_start && slot < m.memory_start + m.memory_size ? opBtn('Reset this memory slot', 'reset_memory_slot', () => add(W.resetMemorySlot([slot]))) : null);
    const rows = [
      ['Sensor / map', h('div', { class: 'wi-row' }, tSel, scope, h('span', { class: 'hint' }, 'scale'), scale,
        opBtn('Add', 'scale_input', () => add(W.scaleInput(tSel.value, scope.value === 'slot' && slot !== null ? [slot] : null, Math.max(0, Number(scale.value) || 0)))))],
      ['Score threshold', h('div', { class: 'wi-row' }, thr, thrV, opBtn('Add', 'score_threshold', () => add(W.scoreThreshold(Number(thr.value)))))],
      ['Top-k', h('div', { class: 'wi-row' }, topk, topkV, opBtn('Add', 'top_k', () => add(W.topK(Number(topk.value)))))],
      ['Memory', W.isTemporal(session) ? h('div', { class: 'wi-row' }, memSize, memV, h('label', { class: 'hint' }, boost, ' boost'),
        opBtn('Add', 'memory', () => add(W.memoryOp({ size: Number(memSize.value), boost: boost.checked })))) : h('span', { class: 'hint' }, 'not a temporal model')],
      ['Stride', h('div', { class: 'wi-row' }, strideIn, strideV, opBtn('Add', 'stride', () => {
        if (Number(strideIn.value) > 1 && !range) return toast('stride needs a frame range: set pre-roll > 0', 'info');
        add(W.stride(Number(strideIn.value)));
      }, 'replay the sequence every k-th frame (needs pre-roll)'), range ? null : h('span', { class: 'hint' }, 'needs pre-roll'))],
      ['Ego motion', egoControls(add, range, ex, ey, eyaw)],
      ['Calibration', h('div', { class: 'wi-row' }, cSel, cdx, cyaw, opBtn('Add', 'calib_perturb', () => add(W.calibPerturb(cSel.value, [Number(cdx.value) || 0, 0, 0], [0, 0, Number(cyaw.value) || 0])), 'dx (m), yaw (deg) of a sensor extrinsic'))],
      ['Fewer queries', qGroups.length ? h('div', { class: 'wi-row' }, qSel, h('span', { class: 'hint' }, 'keep first'), qKeep,
        opBtn('Add', 'disable_slots', () => {
          const g = qGroups.find((/** @type {any} */ x) => (x.id || x.kind) === qSel.value);
          const k = Math.round(Number(qKeep.value));
          if (!g || !Number.isInteger(k) || k < 0 || k >= g.count) return toast(`keep 0-${g ? g.count - 1 : 0} of the ${qSel.value} slots`, 'info');
          add(W.fewerQueries(qSel.value, k));
        }, 'run the head with only the first N slots of the group; the others are switched off (masked out of self-attention, no output) on every replayed frame')) : h('span', { class: 'hint' }, 'no slot groups')],
      ['Self-attention', h('div', { class: 'wi-row' }, h('span', { class: 'hint' }, slot !== null ? `block ${slot} ↔` : 'select a slot'), partner,
        opBtn('Add', 'block_attention', () => { const p = Math.round(Number(partner.value)); if (slot === null || !Number.isInteger(p) || p === slot || partner.value === '') return toast('give a partner slot', 'info'); add(W.blockAttention([[slot, p]])); }))],
    ];
    const pend = h('div', { class: 'wi-pending' }, ...(ts.pending.length ? ts.pending.map((/** @type {any} */ iv, /** @type {number} */ i) => h('span', { class: 'wi-chip' }, W.describe(iv),
      h('button', { class: 'wi-x', title: 'remove', 'aria-label': 'remove intervention', onclick: () => { ts.pending = ts.pending.filter((/** @type {any} */ _x, /** @type {number} */ k) => k !== i); renderAll(); } }, '×'))) : [h('span', { class: 'hint' }, 'no pending interventions')]));
    left.append(card('Intervention builder', [presets, kv(/** @type {any} */ (rows)), h('div', { class: 'section-title' }, 'Pending'), pend,
      h('div', { class: 'wi-row' },
        h('button', { class: 'btn btn-primary', disabled: !ts.pending.length || busy, onclick: () => run(ts.pending) }, `Run ${ts.pending.length || ''}`),
        h('button', { class: 'btn btn-sm', disabled: !ts.pending.length, onclick: () => { ts.pending = []; renderAll(); } }, 'Clear'),
        h('button', { class: 'btn btn-sm', disabled: !session || busy, title: 'Show the baseline (no intervention)', onclick: () => showBaseline() }, 'Baseline')),
      Object.keys(unsupported()).length ? h('div', { class: 'hint' }, 'Not supported by this engine/model: ', Object.entries(unsupported()).map(([k, v]) => `${k} (${v})`).join('; ')) : null,
    ], { subtitle: `${session.engine} · ${session.frames.length} frame(s)` }));
  };

  const showBaseline = async () => {
    if (!session) return;
    const slot = selectedSlot();
    try { result = await api.baseline(session.id, { watch: slot !== null ? [slot] : [] }); renderAll(); } catch (err) { showError(err); }
  };

  const renderHistory = () => {
    if (!session) return;
    const rows = history.slice().reverse().map((hr) => {
      const cb = /** @type {HTMLInputElement} */ (h('input', { type: 'checkbox', checked: compareSel.includes(hr.id), 'aria-label': `compare ${hr.id}`, onchange: () => { compareSel = W.toggleCompare(compareSel, hr.id); doCompare(); } }));
      const c = hr.counts || {};
      return [cb, h('button', { class: 'link', title: 'show this result', onclick: async () => { try { result = await api.entry(session.id, hr.id); renderAll(); } catch (err) { showError(err); } } }, hr.id),
        h('span', { title: hr.label }, hr.label.length > 48 ? hr.label.slice(0, 47) + '…' : hr.label), `${c.tp ?? '—'}/${c.fp ?? '—'}/${c.fn ?? '—'}`, `${fmt(hr.timing_ms, 0)} ms`];
    });
    const parts = [rows.length ? simpleTable(['A/B', 'id', 'interventions', 'TP/FP/FN', 'time'], rows, { cls: 'compact' }) : empty('No interventions yet', 'Add interventions and press Run.'),
      h('div', { class: 'wi-row' },
        h('button', { class: 'btn btn-sm', disabled: !history.length || busy, onclick: async () => {
          try {
            const r = await api.undo(session.id);
            const gone = r.undone;
            history = history.filter((x) => x.id !== gone);
            compareSel = compareSel.filter((x) => x !== gone);
            if (result && result.history_id === gone) result = history.length ? await api.entry(session.id, history[history.length - 1].id) : await api.baseline(session.id, {});
            compareRes = null;
            renderAll();
          } catch (err) { showError(err); }
        } }, 'Undo last'),
        h('span', { class: 'hint' }, 'tick two entries to compare them'))];
    if (compareRes) {
      parts.push(h('div', { class: 'section-title' }, `Compare ${compareRes.a} → ${compareRes.b}`), h('div', { class: 'hint' }, W.diffSummary(compareRes.diff)), diffTable(compareRes.diff, 12));
    }
    left.append(card('History', parts, { subtitle: `${history.length} entr${history.length === 1 ? 'y' : 'ies'}` }));
  };

  const doCompare = async () => {
    compareRes = null;
    if (compareSel.length === 2 && session) {
      try { compareRes = await api.compare(session.id, compareSel[0], compareSel[1]); } catch (err) { showError(err); }
    }
    renderAll();
  };

  /** @param {any} diff @param {number} [limit] */
  const diffTable = (diff, limit = 40) => {
    const rows = W.diffRows(diff);
    if (!rows.length) return h('div', { class: 'hint' }, 'no detection changed');
    const pal = palette();
    const classes = bundle ? bundle.model.classes : [];
    const st = (/** @type {string | null} */ s) => (s ? h('span', { style: `color:${statusColor(s, pal)}` }, s) : '—');
    return simpleTable(['change', 'slot', 'class', 'score base → new', 'Δ', 'shift m', 'status', 'GT'], rows.slice(0, limit).map((r) => [
      h('span', { class: `wi-kind wi-${r.kind}` }, r.kind.replace('_', ' ')),
      h('button', { class: 'link', onclick: () => ctx.store.set({ selectedQuery: r.slot, selectedDet: bundle ? (bundle.fi.detBySlot.get(r.slot) || { id: null }).id : null, selectedTrack: null, selectedGt: null }) }, `s${r.slot}`),
      className(classes, r.cls), `${r.scoreBase === null ? '—' : fmt(r.scoreBase, 3)} → ${r.scoreNew === null ? '—' : fmt(r.scoreNew, 3)}`,
      `${r.delta > 0 ? '+' : ''}${fmt(r.delta, 3)}`, r.shift === null ? '—' : fmt(r.shift, 2),
      h('span', null, st(r.statusBase), ' → ', st(r.statusNew)), `${r.gtBase ?? '—'} → ${r.gtNew ?? '—'}`]), { cls: 'compact num-right' });
  };

  /** Memory slots whose propagated reference point the ego / Δt intervention moved. @param {any} r */
  const memShiftBlock = (r) => {
    const ms = r.memory_shift;
    if (!ms) return null;
    if (!ms.n) return h('div', { class: 'hint' }, 'memory reference points: unchanged by this intervention');
    const rows = W.memoryShiftRows(ms, 12);
    const p = (/** @type {number[]} */ v) => (v ? `(${fmt(v[0], 1)}, ${fmt(v[1], 1)})` : '—');
    return h('div', null, h('div', { class: 'section-title' }, `Memory reference points moved: ${ms.n} slot(s), max ${fmt(ms.max_m, 2)} m, mean ${fmt(ms.mean_m, 2)} m`),
      simpleTable(['slot', 'score base', 'ref base', 'ref new', 'shift m'], rows.map((x) => [
        h('button', { class: 'link', onclick: () => ctx.store.set({ selectedQuery: x.slot, selectedDet: bundle ? (bundle.fi.detBySlot.get(x.slot) || { id: null }).id : null, selectedTrack: null, selectedGt: null }) }, `s${x.slot}`),
        x.score === null ? '—' : fmt(x.score, 3), p(x.from), p(x.to), fmt(x.shift, 2)]), { cls: 'compact num-right' }),
      h('div', { class: 'hint' }, `propagated ref = rel·p_last + v·Δt (TemporalPrediction); ${ms.order || ''}`));
  };

  const renderResult = () => {
    if (!session) {
      right.append(sessErr ? card('What-if session', errorBox(sessErr, () => ensureSession(true))) : loading('Opening what-if session…'));
      return;
    }
    if (!result) { right.append(loading('Baseline…')); return; }
    const r = result;
    const pal = palette();
    const slot = selectedSlot();
    right.append(card(`Result · ${r.described.length ? r.described.join('; ') : 'baseline'}`, [bevHost,
      h('div', { class: 'wi-legend' }, h('span', { style: `color:${pal.tp}` }, '■ TP'), h('span', { style: `color:${pal.fp}` }, '■ FP'), h('span', { style: `color:${pal.gt}` }, '□ GT'), h('span', { class: 'hint' }, 'dashed = baseline, solid = intervened')),
    ], { kind: r.engine === 'model' ? 'observation' : 'hypothesis', subtitle: `${r.engine} · ${fmt(r.timing_ms, 0)} ms` }));
    renderBev();
    const f = r.funnel, bf = r.baseline.funnel, mem = r.memory, bmem = r.baseline.memory;
    right.append(card('Diff vs baseline', [h('div', { class: 'wi-summary' }, W.diffSummary(r.diff)),
      kv([['detections (top-k ∩ thr)', `${bf.above_threshold} → ${f.above_threshold}`], ['top-k / threshold', `${f.top_k} / ${fmt(f.score_threshold, 2)}`],
        ...(mem ? [['memory kept (by boost)', `${bmem ? bmem.kept : '—'} (${bmem ? bmem.kept_by_boost : '—'}) → ${mem.kept} (${mem.kept_by_boost})`],
          ['memory keep changes', r.diff.memory ? `+${r.diff.memory.n_added} / −${r.diff.memory.n_removed}` : '—']] : []),
        ['GT status changes', r.diff.gt_changes.length ? r.diff.gt_changes.slice(0, 8).map((/** @type {any} */ g) => `gt ${g.id}: ${g.status_base}${g.slot_base !== null ? ' s' + g.slot_base : ''} → ${g.status_new}${g.slot_new !== null ? ' s' + g.slot_new : ''}`).join(', ') : 'none']]),
      diffTable(r.diff),
      memShiftBlock(r),
      (r.records || []).length ? h('div', null, h('div', { class: 'section-title' }, 'Records'), h('ul', { class: 'xp-list' }, ...r.records.slice(0, 12).map((/** @type {any} */ x) => h('li', null, `${x.op} slot ${x.slot}` + (x.replaced_score !== undefined ? ` (replaced score ${fmt(x.replaced_score, 4)})` : '') + (x.evidence ? ` · evidence: ${x.evidence}${x.evidence_slot !== null && x.evidence_slot !== undefined ? ' s' + x.evidence_slot : ''}` : '') + (x.suppressed_by !== null && x.suppressed_by !== undefined ? ` · suppressed by s${x.suppressed_by}` : '') + (x.share !== undefined ? ` · partner share ${fmt(x.share, 2)}` : ''))))) : null,
      (r.sequence || []).length ? h('div', { class: 'hint' }, 'replayed before focus: ', r.sequence.map((/** @type {any} */ s) => `#${s.index}${s.counts_new ? ` FP ${s.counts_base.fp}→${s.counts_new.fp}` : ''}`).join(' · ')) : null,
      (r.notes || []).length ? h('ul', { class: 'xp-list hint' }, ...r.notes.map((/** @type {string} */ n) => h('li', null, n))) : null,
      r.guard ? h('div', { class: 'hint' }, `weights unchanged: ${r.guard.weights_unchanged} (${r.guard.checks} checks)`) : null,
    ], { subtitle: `frame ${r.frame.seq}/${r.frame.index}` }));
    // per-layer chart
    const entry = slot !== null ? r.slots[String(slot)] : null;
    const ser = W.layerSeries(entry);
    if (ser) {
      const host = h('div');
      right.append(card(`Slot ${slot}: score per layer`, [host, h('div', { class: 'hint' }, `kind ${entry.kind}; memory keep ${entry.kept_base === null ? '—' : entry.kept_base ? 'yes' : 'no'} → ${entry.kept_new === null ? '—' : entry.kept_new ? 'yes' : 'no'}`)], { subtitle: 'dashed = threshold' }));
      const ch = createChart(host, 'line', { xLabels: ser.labels, series: [{ name: 'baseline', values: ser.base, color: pal.textDim, dash: [4, 3] }, { name: 'intervened', values: ser.now, color: pal.accent }], refLine: r.params.score_threshold, yMin: 0, yMax: 1, points: true, fmt: (v) => v.toFixed(3) }, { height: 150, title: 'score' });
      bag.push(() => ch.destroy());
    } else if (slot !== null) {
      right.append(card(`Slot ${slot}: score per layer`, empty('Slot not traced in this result', 'The chart follows the slot selected when the result was computed: press Run (or Baseline) again.')));
    }
    if (sweep) {
      const rows = W.sweepRows(sweep);
      right.append(card(`Drop each sensor · slot ${sweep.slot}`, simpleTable(['variant', 'score', 'Δ vs baseline', 'status'], rows.map((x) => [x.label, x.score === null ? '—' : fmt(x.score, 3),
        x.delta === null ? '—' : h('span', { style: `color:${x.delta < -0.05 ? pal.fp : pal.textDim}` }, `${x.delta > 0 ? '+' : ''}${fmt(x.delta, 3)}`), `${x.statusBase || '—'} → ${x.status || '—'}`]), { cls: 'compact num-right' }),
      { kind: session.engine === 'model' ? 'observation' : 'hypothesis', subtitle: 'one replay per sensor, this slot only' }));
    }
  };

  const renderBuilderOnly = () => { clear(left); renderEgo(); renderBuilder(); renderHistory(); };
  const renderAll = () => {
    bag.forEach((fn) => fn()); bag = [];
    renderToolbar();
    clear(left); clear(right);
    if (!bundle) return;
    renderEgo();
    renderBuilder();
    renderHistory();
    renderResult();
  };

  /** @param {KeyboardEvent} e */
  const onKey = (e) => { if (e.key === 'Escape' && clickMode) { clickMode = null; renderAll(); } };
  window.addEventListener('keydown', onKey);

  const watcher = watchFrame(ctx, (b) => {
    bundle = b;
    ensureSession();
  }, { tensors: false, onState: (st, err) => overlay.set(st, err) });
  const unsub = ctx.store.subscribe(() => renderAll(), (s) => [s.selectedDet, s.selectedQuery]);
  return {
    unmount() {
      watcher.dispose();
      unsub();
      window.removeEventListener('keydown', onKey);
      alive = false;
      bag.forEach((fn) => fn());
      egoBag.forEach((fn) => fn());
      if (bev) bev.destroy();
      // the session stays open (and an open in flight keeps running): coming back restores it without a recompute
      if (session) keeper.keep(sessKey, { session, result, history, sweep, compareSel });
    },
  };
}
