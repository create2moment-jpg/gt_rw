// @ts-check
/**
 * Learned vs Tracked: synchronised side-by-side views and statistics for learned slots
 * [0, num_learned) and memory/tracked slots [num_learned, num_learned + num_memory).
 * Both BEVs share pan/zoom; every chart overlays both groups on the same axes.
 */
import { h, clear, fmt, fmtPct, mean } from '../core/util.js';
import { egoDistance } from '../core/geometry.js';
import { palette } from '../core/colors.js';
import { BevCanvas } from '../components/BevCanvas.js';
import { createChart, histogram } from '../components/charts.js';
import { card, kv, empty } from '../components/ui.js';
import { frameBevItems, queryPoints, pickTooltip } from '../components/scene.js';
import { watchFrame, stateOverlay, applyPick } from './_shared.js';

/** @typedef {import('./registry.js').AppContext} AppContext */
/** @typedef {import('../api/data.js').FrameBundle} FrameBundle */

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
  const statsA = h('div');
  const statsB = h('div');
  const charts = h('div', { class: 'grid-cards' });
  const body = h('div', { class: 'tab-body lvt-body' },
    h('div', { class: 'lvt-cols' },
      h('div', { class: 'panel lvt-col' }, h('div', { class: 'lvt-title learned' }, 'Learned slots'), h('div', { class: 'lvt-bev' }, hostA), statsA),
      h('div', { class: 'panel lvt-col' }, h('div', { class: 'lvt-title memory' }, 'Memory / tracked slots'), h('div', { class: 'lvt-bev' }, hostB), statsB)),
    h('div', { class: 'lvt-charts' }, charts));
  root.append(h('div', { class: 'tab lvt tab-scroll' }, body));
  const overlay = stateOverlay(body, () => watcher.reload());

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

  const refreshBev = () => {
    if (!bundle) return;
    const b = bundle;
    const s = ctx.store.getState();
    const NL = b.model.numLearned;
    const N = b.model.numSlots;
    const ctxItems = frameBevItems(b, { ...s, filters: { ...s.filters, showDet: false } }, { dim: true, dupLinks: false });
    const detsA = (b.frame.detections || []).filter((/** @type {any} */ d) => d.query < NL);
    const detsB = (b.frame.detections || []).filter((/** @type {any} */ d) => d.query >= NL);
    const f = { ...s, filters: { ...s.filters, showGt: false } };
    bevA.setItems([...ctxItems, ...queryPoints(b, s, { range: [0, NL], minScore: 0.02 }), ...frameBevItems(b, f, { dets: detsA.filter((/** @type {any} */ d) => d.score >= s.filters.minScore), gts: [], dupLinks: false })]);
    bevB.setItems([...ctxItems, ...queryPoints(b, s, { range: [NL, N], minScore: 0.0 }), ...frameBevItems(b, f, { dets: detsB.filter((/** @type {any} */ d) => d.score >= s.filters.minScore), gts: [], dupLinks: false })]);
  };

  const render = () => {
    bag.forEach((x) => x());
    bag = [];
    clear(statsA);
    clear(statsB);
    clear(charts);
    if (!bundle) return;
    const b = bundle;
    const s = ctx.store.getState();
    const pal = palette();
    const NL = b.model.numLearned;
    const N = b.model.numSlots;
    const L = b.model.numLayers;
    const T = b.tensors;
    const lay = Math.min(s.layer, L - 1);
    const groups = [{ name: 'learned', lo: 0, hi: NL, color: pal.learned }, { name: 'memory', lo: NL, hi: N, color: pal.memory }];
    const stats = groups.map((g) => {
      const dets = (b.frame.detections || []).filter((/** @type {any} */ d) => d.query >= g.lo && d.query < g.hi);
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
      for (let i = g.lo; i < g.hi; i++) {
        const v = sc ? sc[lay * N + i] : NaN;
        scores.push(v);
        if (v >= s.filters.scoreThr) active++;
        if (tid && tid[i] >= 0) tracks.add(tid[i]);
      }
      return { g, dets, tp, fp, below, scores, active, tracks: tracks.size };
    });
    const kvFor = (/** @type {any} */ st) => kv([
      ['slots', `${st.g.hi - st.g.lo} [${st.g.lo}, ${st.g.hi})`],
      [`score ≥ ${s.filters.scoreThr} @ L${lay}`, T ? String(st.active) : '—'],
      ['decoded (top-K)', String(st.dets.length)],
      ['TP / FP / below', `${st.tp} / ${st.fp} / ${st.below}`],
      ['precision', fmtPct(st.tp + st.fp ? st.tp / (st.tp + st.fp) : null)],
      ['mean decoded score', fmt(mean(st.dets.map((/** @type {any} */ d) => d.score)))],
      ['active track ids', T ? String(st.tracks) : '—'],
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
    }, 'Memory queries usually start high at L0 (they carry content); learned queries rise over the layers.');
    // range distribution of TP/FP
    const rng = (/** @type {any} */ st, /** @type {string} */ status) => st.dets.filter((/** @type {any} */ d) => b.fi.detAna.get(d.id)?.status === status).map((/** @type {any} */ d) => egoDistance(d.center));
    const hb = { bins: 12, min: 0, max: 200 };
    const hA = histogram(rng(stats[0], 'TP'), hb), hAf = histogram(rng(stats[0], 'FP'), hb);
    const hB = histogram(rng(stats[1], 'TP'), hb), hBf = histogram(rng(stats[1], 'FP'), hb);
    addChart('Ego range of TP / FP (m)', 'bar', {
      labels: hA.edges.slice(0, -1).map((e) => e.toFixed(0)),
      series: [
        { name: 'learned TP', values: hA.counts, color: pal.learned }, { name: 'learned FP', values: hAf.counts, color: pal.fp },
        { name: 'memory TP', values: hB.counts, color: pal.memory }, { name: 'memory FP', values: hBf.counts, color: pal.fn },
      ], fmt: (/** @type {number} */ v) => v.toFixed(0),
    });
    // sensor norms
    const shape = T.shape('q.layer.sensor_norm');
    const norm = T.get('q.layer.sensor_norm');
    if (shape && norm) {
      const M = shape[2];
      const labels = b.model.featureMaps.length === M ? b.model.featureMaps.map((m) => m.id) : Array.from({ length: M }, (_, i) => `map${i}`);
      addChart(`Mean sensor norm @ L${lay} (decoded detections)`, 'bar', {
        labels,
        series: stats.map((st) => ({
          name: st.g.name, color: st.g.color,
          values: labels.map((_, m) => mean(st.dets.map((/** @type {any} */ d) => norm[(lay * N + d.query) * M + m]))),
        })),
      }, 'Observation: norms of the sampled vectors that enter the fixed sum (no learned weights).');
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
        series: [{ name: 'learned', values: s0.counts, color: pal.learned }, { name: 'memory', values: s1.counts, color: pal.memory }],
        fmt: (/** @type {number} */ v) => v.toFixed(0),
      }, 'Predictions are a residual clipped at ±10 m around the reference point.');
    }
  };

  const watcher = watchFrame(ctx, (b) => {
    bundle = b;
    refreshBev();
    render();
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
