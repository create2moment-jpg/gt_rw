// @ts-check
/**
 * Slot groups (tab id 'learned-vs-tracked', kept for URL compatibility): synchronised side-by-side
 * views and statistics for two slot groups of the run's profile, by default the learned group vs
 * the memory group (GT-like configs) or the next group (e.g. radar). Any two groups can be picked.
 * Both BEVs share pan/zoom; every chart overlays both groups on the same axes.
 */
import { h, clear, fmt, fmtPct, mean } from '../core/util.js';
import { egoDistance } from '../core/geometry.js';
import { palette, slotColor } from '../core/colors.js';
import { BevCanvas } from '../components/BevCanvas.js';
import { createChart, histogram } from '../components/charts.js';
import { card, kv, empty, selectEl } from '../components/ui.js';
import { frameBevItems, queryPoints, pickTooltip } from '../components/scene.js';
import { defaultGroupPair, groupRangeText, perPoint, reducePoints, sensorView } from '../core/profile.js';
import { tabGate } from './registry.js';
import { watchFrame, stateOverlay, nextEmpty, applyPick } from './_shared.js';

/** @typedef {import('./registry.js').AppContext} AppContext */
/** @typedef {import('../api/data.js').FrameBundle} FrameBundle */
/** @typedef {import('../core/profile.js').SlotGroup} SlotGroup */

/**
 * Pure: the two groups to compare given the tab state (ids may be stale after a run switch).
 * @param {import('../core/profile.js').Profile} p
 * @param {{a?: string, b?: string}} ts
 * @returns {[SlotGroup | null, SlotGroup | null]}
 */
export function pickGroups(p, ts) {
  const [da, db] = defaultGroupPair(p);
  const a = p.slotGroups.find((g) => g.id === ts.a) || da;
  let b = p.slotGroups.find((g) => g.id === ts.b && g !== a) || null;
  if (!b) b = db && db !== a ? db : p.slotGroups.find((g) => g !== a) || null;
  return [a, b];
}

/**
 * @param {HTMLElement} root
 * @param {AppContext} ctx
 */
export function mount(root, ctx) {
  const ts = ctx.tabState('learned-vs-tracked');
  /** @type {FrameBundle | null} */
  let bundle = null;
  /** @type {Array<() => void>} */
  let bag = [];
  const hostA = h('div', { class: 'bev-host' });
  const hostB = h('div', { class: 'bev-host' });
  const titleA = h('div', { class: 'lvt-title' });
  const titleB = h('div', { class: 'lvt-title' });
  const statsA = h('div');
  const statsB = h('div');
  const charts = h('div', { class: 'grid-cards' });
  const gatedHost = h('div');
  const cols = h('div', { class: 'lvt-cols' },
    h('div', { class: 'panel lvt-col' }, titleA, h('div', { class: 'lvt-bev' }, hostA), statsA),
    h('div', { class: 'panel lvt-col' }, titleB, h('div', { class: 'lvt-bev' }, hostB), statsB));
  const body = h('div', { class: 'tab-body lvt-body' }, gatedHost, cols, h('div', { class: 'lvt-charts' }, charts));
  root.append(h('div', { class: 'tab lvt tab-scroll' }, body));
  const overlay = stateOverlay(body, () => watcher.reload(), () => nextEmpty(ctx, 'capture'));

  let syncing = false;
  /** @type {BevCanvas} */
  let bevB;
  const bevA = new BevCanvas(hostA, {
    onPick: (p) => applyPick(ctx, bundle, p), tooltip: (p) => (bundle ? pickTooltip(bundle, p) : null),
    onViewChange: (v) => { ts.view = v; if (!syncing) { syncing = true; bevB.setView(v, { silent: true }); syncing = false; } },
  });
  bevB = new BevCanvas(hostB, {
    onPick: (p) => applyPick(ctx, bundle, p), tooltip: (p) => (bundle ? pickTooltip(bundle, p) : null),
    onViewChange: (v) => { ts.view = v; if (!syncing) { syncing = true; bevA.setView(v, { silent: true }); syncing = false; } },
  });
  if (ts.view) { bevA.setView(ts.view, { silent: true }); bevB.setView(ts.view, { silent: true }); }

  /** @returns {[SlotGroup | null, SlotGroup | null]} */
  const groups = () => (bundle ? pickGroups(bundle.model.profile, ts) : [null, null]);

  /** @param {HTMLElement} el @param {SlotGroup | null} g @param {'a' | 'b'} side */
  const renderTitle = (el, g, side) => {
    clear(el);
    if (!bundle || !g) return;
    el.className = `lvt-title ${g.kind}`;
    const opts = bundle.model.slotGroups.map((x) => ({ value: x.id, label: `${x.label} ${groupRangeText(x)}` }));
    el.append(`${g.label} slots ${groupRangeText(g)}`,
      selectEl(opts, g.id, (v) => { ts[side] = v; refreshBev(); render(); }, { 'aria-label': `Slot group ${side.toUpperCase()}` }));
  };

  const refreshBev = () => {
    if (!bundle) return;
    const b = bundle;
    const s = ctx.store.getState();
    const [ga, gb] = groups();
    if (!ga || !gb) return;
    const ctxItems = frameBevItems(b, { ...s, filters: { ...s.filters, showDet: false } }, { dim: true, dupLinks: false });
    const inG = (/** @type {SlotGroup} */ g) => (/** @type {any} */ d) => d.query >= g.start && d.query < g.end;
    const f = { ...s, filters: { ...s.filters, showGt: false } };
    /** @param {SlotGroup} g */
    const items = (g) => [...ctxItems, ...queryPoints(b, s, { range: [g.start, g.end], minScore: g.kind === 'memory' ? 0 : 0.02 }),
      ...frameBevItems(b, f, { dets: (b.frame.detections || []).filter(inG(g)).filter((/** @type {any} */ d) => d.score >= s.filters.minScore), gts: [], dupLinks: false })];
    bevA.setItems(items(ga));
    bevB.setItems(items(gb));
  };

  const render = () => {
    bag.forEach((x) => x());
    bag = [];
    clear(statsA);
    clear(statsB);
    clear(charts);
    clear(gatedHost);
    if (!bundle) return;
    const b = bundle;
    const gate = tabGate(b.model.profile, 'learned-vs-tracked');
    cols.hidden = !gate.available;
    if (!gate.available) {
      gatedHost.append(empty('Nothing to compare for this model', gate.reason || undefined));
      return;
    }
    const s = ctx.store.getState();
    const pal = palette();
    const N = b.model.numSlots;
    const L = b.model.numLayers;
    const T = b.tensors;
    const lay = Math.min(s.layer, L - 1);
    const [ga, gb] = groups();
    if (!ga || !gb) return;
    renderTitle(titleA, ga, 'a');
    renderTitle(titleB, gb, 'b');
    const temporal = b.model.caps.temporal_memory;
    const stats = [ga, gb].map((g) => {
      const color = slotColor(g.kind, pal);
      const dets = (b.frame.detections || []).filter((/** @type {any} */ d) => d.query >= g.start && d.query < g.end);
      let tp = 0, fp = 0, below = 0;
      for (const d of dets) {
        const a = b.fi.detAna.get(d.id);
        if (!a) continue;
        if (a.status === 'TP') tp++;
        else if (a.status === 'FP') fp++;
        else below++;
      }
      const scores = [];
      let active = 0;
      const tracks = new Set();
      const sc = T ? T.get('q.layer.score') : null;
      const tid = T ? T.get('q.track_id') : null;
      for (let i = g.start; i < g.end; i++) {
        const v = sc ? sc[lay * N + i] : NaN;
        scores.push(v);
        if (v >= s.filters.scoreThr) active++;
        if (tid && tid[i] >= 0) tracks.add(tid[i]);
      }
      return { g: { name: g.id, lo: g.start, hi: g.end, color }, dets, tp, fp, below, scores, active, tracks: tracks.size };
    });
    const kvFor = (/** @type {any} */ st) => kv([
      ['slots', `${st.g.hi - st.g.lo} [${st.g.lo}, ${st.g.hi})`],
      [`score ≥ ${s.filters.scoreThr} @ L${lay}`, T ? String(st.active) : '—'],
      ['decoded (top-K)', String(st.dets.length)],
      ['TP / FP / below', `${st.tp} / ${st.fp} / ${st.below}`],
      ['precision', fmtPct(st.tp + st.fp ? st.tp / (st.tp + st.fp) : null)],
      ['mean decoded score', fmt(mean(st.dets.map((/** @type {any} */ d) => d.score)))],
      ...(temporal ? [/** @type {[string, any]} */ (['active track ids', T ? String(st.tracks) : '—'])] : []),
    ]);
    statsA.append(kvFor(stats[0]));
    statsB.append(kvFor(stats[1]));

    /** @param {string} title @param {string} kind @param {any} spec @param {string} [hint] */
    const addChart = (title, kind, spec, hint) => {
      const host = h('div');
      charts.append(card(title, [host, hint ? h('div', { class: 'hint' }, hint) : null], { kind: 'correlation' }));
      const c = createChart(host, /** @type {any} */ (kind), spec, { height: 150 });
      bag.push(() => c.destroy());
    };
    if (!T) {
      charts.append(empty('Query tensors not captured', 'Slot-level statistics need q.layer.* tensors.'));
      return;
    }
    // score histogram (share of slots, log-ish bins)
    const edges = [0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001];
    const hist = (/** @type {number[]} */ xs) => {
      const c = new Array(edges.length - 1).fill(0);
      for (const v of xs) {
        for (let k = 0; k < edges.length - 1; k++) if (v >= edges[k] && v < edges[k + 1]) { c[k]++; break; }
      }
      const tot = xs.length || 1;
      return c.map((x) => x / tot);
    };
    addChart(`Score distribution @ L${lay} (share of slots)`, 'bar', {
      labels: edges.slice(0, -1).map((e) => e.toFixed(2)),
      series: stats.map((st) => ({ name: st.g.name, values: hist(st.scores), color: st.g.color })),
      fmt: (/** @type {number} */ v) => (v * 100).toFixed(1) + '%',
    });
    // per-layer mean score of decoded detections
    const sc = T.get('q.layer.score');
    addChart('Mean score per layer (decoded detections)', 'line', {
      xLabels: Array.from({ length: L }, (_, l) => `L${l}`),
      series: stats.map((st) => ({
        name: st.g.name, color: st.g.color,
        values: Array.from({ length: L }, (_, l) => mean(st.dets.map((/** @type {any} */ d) => (sc ? sc[l * N + d.query] : NaN)))),
      })),
      yMin: 0, yMax: 1, refLine: s.filters.scoreThr,
    }, ga.kind === 'learned' && gb.kind === 'memory' ? 'Memory queries usually start high at L0 (they carry content); learned queries rise over the layers.' : undefined);
    // range distribution of TP/FP
    const rng = (/** @type {any} */ st, /** @type {string} */ status) => st.dets.filter((/** @type {any} */ d) => b.fi.detAna.get(d.id)?.status === status).map((/** @type {any} */ d) => egoDistance(d.center));
    const hb = { bins: 12, min: 0, max: 200 };
    const hA = histogram(rng(stats[0], 'TP'), hb), hAf = histogram(rng(stats[0], 'FP'), hb);
    const hB = histogram(rng(stats[1], 'TP'), hb), hBf = histogram(rng(stats[1], 'FP'), hb);
    addChart('Ego range of TP / FP (m)', 'bar', {
      labels: hA.edges.slice(0, -1).map((e) => e.toFixed(0)),
      series: [
        { name: `${ga.id} TP`, values: hA.counts, color: stats[0].g.color }, { name: `${ga.id} FP`, values: hAf.counts, color: pal.fp },
        { name: `${gb.id} TP`, values: hB.counts, color: stats[1].g.color }, { name: `${gb.id} FP`, values: hBf.counts, color: pal.fn },
      ], fmt: (/** @type {number} */ v) => v.toFixed(0),
    });
    // sensor contributions: model weights when present, else norms (mean over sampling points)
    const mode = sensorView(b.model.profile, T);
    const name = mode === 'weights' ? 'q.layer.xattn_w' : 'q.layer.sensor_norm';
    const shape = T.shape(name);
    if (shape) {
      const M = shape[shape.length - 1];
      const labels = b.model.featureMaps.length === M ? b.model.featureMaps.map((m) => m.id) : Array.from({ length: M }, (_, i) => `map${i}`);
      const vec = (/** @type {number} */ slot) => reducePoints(perPoint(T, name, lay, slot), mode === 'weights' ? 'sum' : 'mean');
      addChart(`Mean sensor ${mode === 'weights' ? 'weight (model)' : 'norm'} @ L${lay} (decoded detections)`, 'bar', {
        labels,
        series: stats.map((st) => {
          const vs = st.dets.map((/** @type {any} */ d) => vec(d.query)).filter(Boolean);
          return { name: st.g.name, color: st.g.color, values: labels.map((_, m) => mean(vs.map((/** @type {any} */ v) => v[m]))) };
        }),
      }, mode === 'weights'
        ? 'Observation: head-averaged cross-attention weights of the model, summed over sampling points.'
        : 'Observation: norms of the sampled vectors per feature map (this model has no cross-attention weights).');
    }
    // centre shift from reference
    const ref = T.get('q.ref_point');
    const cen = T.get('q.layer.center');
    if (ref && cen) {
      const shift = (/** @type {any} */ st) => st.dets.map((/** @type {any} */ d) => {
        const o = (lay * N + d.query) * 3;
        return Math.hypot(cen[o] - ref[d.query * 3], cen[o + 1] - ref[d.query * 3 + 1]);
      });
      const hs = { bins: 10, min: 0, max: 10 };
      const s0 = histogram(shift(stats[0]), hs), s1 = histogram(shift(stats[1]), hs);
      addChart(`|centre − reference| @ L${lay} (m)`, 'bar', {
        labels: s0.edges.slice(0, -1).map((e) => e.toFixed(0)),
        series: [{ name: ga.id, values: s0.counts, color: stats[0].g.color }, { name: gb.id, values: s1.counts, color: stats[1].g.color }],
        fmt: (/** @type {number} */ v) => v.toFixed(0),
      }, 'Predictions are a residual clipped at ±10 m around the reference point.');
    }
  };

  const watcher = watchFrame(ctx, (b) => {
    bundle = b;
    render();
    refreshBev();
  }, { tensors: true, onState: (st, err) => overlay.set(st, err) });
  const unsubSel = ctx.store.subscribe(() => refreshBev(), (s) => [s.selectedDet, s.selectedQuery, s.selectedGt, s.filters.minScore]);
  const unsubLayer = ctx.store.subscribe(() => { refreshBev(); render(); }, (s) => [s.layer]);

  return {
    unmount() {
      watcher.dispose();
      unsubSel();
      unsubLayer();
      bag.forEach((x) => x());
      bevA.destroy();
      bevB.destroy();
    },
  };
}
