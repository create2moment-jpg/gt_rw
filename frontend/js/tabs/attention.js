// @ts-check
/**
 * Self-attention: head-averaged top-K partners of the selected query per layer (BEV with weighted
 * links, layer x rank heat, partner persistence) and mutual attention within duplicate pairs.
 * Per-head weights are not captured (top-K of the head average only).
 */
import { h, clear, fmt } from '../core/util.js';
import { palette, layerColor, rampColor } from '../core/colors.js';
import { BevCanvas } from '../components/BevCanvas.js';
import { createChart } from '../components/charts.js';
import { card, empty, segmented } from '../components/ui.js';
import { frameBevItems, pickTooltip } from '../components/scene.js';
import { attentionCard } from '../components/evidence.js';
import { watchFrame, stateOverlay, nextEmpty, applyPick } from './_shared.js';
import { tabGate } from './registry.js';

/** @typedef {import('./registry.js').AppContext} AppContext */
/** @typedef {import('../api/data.js').FrameBundle} FrameBundle */

/**
 * Weight that slot `a` gives slot `b` at layer l (0 when b is not in a's captured top-K).
 * @param {import('../core/tensors.js').TensorBundle} T @param {number} l @param {number} a @param {number} b
 */
export function attnWeight(T, l, a, b) {
  const idx = T.sub('q.layer.attn_topk_idx', l, a);
  const w = T.sub('q.layer.attn_topk_w', l, a);
  if (!idx || !w) return 0;
  for (let k = 0; k < idx.length; k++) if (idx[k] === b) return w[k];
  return 0;
}

/**
 * @param {HTMLElement} root
 * @param {AppContext} ctx
 */
export function mount(root, ctx) {
  const ts = ctx.tabState('attention');
  ts.layers = ts.layers ?? 'selected';
  /** @type {FrameBundle | null} */
  let bundle = null;
  /** @type {Array<() => void>} */
  let bag = [];
  const toolbar = h('div', { class: 'tab-toolbar' });
  const bevHost = h('div', { class: 'bev-host' });
  const side = h('div', { class: 'side-scroll' });
  const bottom = h('div', { class: 'grid-cards' });
  const body = h('div', { class: 'tab-body att-body' },
    h('div', { class: 'att-top' }, h('div', { class: 'panel att-bev' }, bevHost), h('div', { class: 'panel att-side' }, side)),
    h('div', { class: 'att-bottom' }, bottom));
  root.append(h('div', { class: 'tab attention' }, toolbar, body));
  const overlay = stateOverlay(body, () => watcher.reload(), () => nextEmpty(ctx, 'capture'));
  const bev = new BevCanvas(bevHost, {
    onPick: (p) => applyPick(ctx, bundle, p), tooltip: (p) => (bundle ? pickTooltip(bundle, p) : null),
    onViewChange: (v) => { ts.view = v; },
  });
  if (ts.view) bev.setView(ts.view, { silent: true });

  const renderToolbar = () => {
    clear(toolbar);
    const s = ctx.store.getState();
    toolbar.append(
      h('span', { class: 'fb-label' }, 'links'),
      segmented([{ value: 'selected', label: `L${s.layer}` }, { value: 'all', label: 'all layers' }], ts.layers, (v) => { ts.layers = v; renderToolbar(); render(); }, 'Layers shown'),
      h('span', { class: 'spacer' }),
      h('span', { class: 'hint' }, 'Head-averaged self-attention, top-K per query as captured. Line width ∝ weight.'),
    );
  };

  const render = () => {
    bag.forEach((f) => f());
    bag = [];
    clear(side);
    clear(bottom);
    if (!bundle) return;
    const b = bundle;
    const s = ctx.store.getState();
    const T = b.tensors;
    const pal = palette();
    const L = b.model.numLayers;
    const ctxItems = frameBevItems(b, s, { dim: true, dupLinks: false });
    const gate = tabGate(b.model.profile, 'attention');
    if (!gate.available) {
      bev.setItems(ctxItems);
      side.append(empty('Self-attention not available for this model', gate.reason || undefined));
      return;
    }
    if (!T || !T.has('q.layer.attn_topk_idx')) {
      bev.setItems(ctxItems);
      side.append(empty('Self-attention top-K not captured', 'Needs capture level "detailed" (q.layer.attn_topk_idx / _w).'));
      return;
    }
    const slot = s.selectedQuery;
    /** @type {import('../components/BevCanvas.js').BevItem[]} */
    const items = [...ctxItems];
    if (slot === null) {
      bev.setItems(items);
      side.append(empty('Select a query or detection', 'Its attention partners are drawn here.'));
    } else {
      const layers = ts.layers === 'all' ? Array.from({ length: L }, (_, l) => l) : [Math.min(s.layer, L - 1)];
      const N = b.model.numSlots;
      const cen = T.get('q.layer.center');
      let focus = null;
      for (const l of layers) {
        const idx = T.sub('q.layer.attn_topk_idx', l, slot);
        const w = T.sub('q.layer.attn_topk_w', l, slot);
        if (!idx || !w || !cen) continue;
        const o = (l * N + slot) * 3;
        const me = [cen[o], cen[o + 1]];
        focus = me;
        let wmax = 0;
        for (let k = 0; k < w.length; k++) wmax = Math.max(wmax, w[k]);
        for (let k = 0; k < idx.length; k++) {
          const p = idx[k];
          if (p < 0 || p >= N) continue;
          const po = (l * N + p) * 3;
          const pt = [cen[po], cen[po + 1]];
          const t = w[k] / (wmax || 1);
          if (p !== slot) items.push({ kind: 'line', points: [me, pt], stroke: layerColor(l, pal), width: 0.5 + 4 * t, alpha: 0.35 + 0.6 * t, arrow: true });
          items.push({ kind: 'point', x: pt[0], y: pt[1], r: 3 + 4 * t, fill: rampColor(t), stroke: layerColor(l, pal), pick: { type: 'query', id: p }, label: p === slot ? 'self' : `${p}`, priority: 5 });
        }
      }
      if (focus) items.push({ kind: 'point', x: focus[0], y: focus[1], r: 6, shape: 'ring', stroke: pal.select, selected: true });
      bev.setItems(items);
      if (focus && !ts.centred) {
        ts.centred = true;
        bev.centerOn(focus[0], focus[1], Math.max(bev.getView().scale, 6));
      }
      const onPick = (/** @type {any} */ p) => applyPick(ctx, b, p);
      side.append(attentionCard(b, slot, { layer: s.layer, onPick }));

      // layer x rank heat
      const K = T.shape('q.layer.attn_topk_idx')?.[2] ?? 0;
      const vals = [];
      /** @type {number[][]} */
      const slots = [];
      for (let l = 0; l < L; l++) {
        const idx = T.sub('q.layer.attn_topk_idx', l, slot);
        const w = T.sub('q.layer.attn_topk_w', l, slot);
        slots.push(idx ? Array.from(idx) : []);
        for (let k = 0; k < K; k++) vals.push(w ? w[k] : NaN);
      }
      const heatHost = h('div');
      bottom.append(card('Weight by layer x rank', [heatHost, h('div', { class: 'hint' }, 'Hover a cell for the partner slot.')], { kind: 'observation' }));
      const heat = createChart(heatHost, 'heat', {
        rows: L, cols: K, values: vals, color: (/** @type {number} */ t) => rampColor(t), showValues: true, fmt: (/** @type {number} */ v) => v.toFixed(2),
        rowLabels: Array.from({ length: L }, (_, l) => `L${l}`), colLabels: Array.from({ length: K }, (_, k) => `#${k + 1}`),
        tip: (/** @type {number} */ r, /** @type {number} */ c, /** @type {number} */ v) => `L${r} rank ${c + 1}: slot ${slots[r][c]} w=${fmt(v, 3)}`,
      }, { height: 30 * L + 24 });
      bag.push(() => heat.destroy());

      // persistence
      /** @type {Map<number, number[]>} */
      const seen = new Map();
      slots.forEach((arr, l) => arr.forEach((p) => { if (p !== slot) seen.set(p, [...(seen.get(p) || []), l]); }));
      const persist = Array.from(seen.entries()).sort((x, y) => y[1].length - x[1].length).slice(0, 12);
      bottom.append(card('Partner persistence across layers', persist.length ? h('ul', { class: 'sim-list' }, ...persist.map(([p, ls]) => {
        const det = b.fi.detBySlot.get(p);
        return h('li', null, h('button', { class: 'link', onclick: () => onPick({ type: 'query', id: p }) }, `slot ${p}`),
          ` ${b.model.kindOf(p)} · layers ${ls.map((l) => 'L' + l).join(' ')}${det ? ` · det ${det.id} (${b.fi.detAna.get(det.id)?.status ?? '?'})` : ''}`);
      })) : empty('No partners'), { kind: 'observation' }));
    }

    // duplicates mutual attention
    const dups = b.frame.analysis?.duplicates || [];
    const rows = dups.slice(0, 20).map((/** @type {any} */ pr) => {
      const da = b.fi.detById.get(pr[0]);
      const db = b.fi.detById.get(pr[1]);
      if (!da || !db) return null;
      const cells = [];
      for (let l = 0; l < L; l++) cells.push(h('td', { class: 'mono num' }, `${fmt(attnWeight(T, l, da.query, db.query), 3)} / ${fmt(attnWeight(T, l, db.query, da.query), 3)}`));
      return h('tr', { class: 'clickable', tabindex: '0', onclick: () => applyPick(ctx, b, { type: 'det', id: da.id }) },
        h('td', null, `det ${da.id} (s${da.query}) ↔ det ${db.id} (s${db.query})`), h('td', { class: 'num' }, fmt(pr[2])), ...cells);
    }).filter(Boolean);
    bottom.append(card('Mutual attention within duplicate pairs', rows.length ? h('table', { class: 'tbl compact' },
      h('thead', null, h('tr', null, h('th', null, 'pair'), h('th', null, 'dist m'), ...Array.from({ length: L }, (_, l) => h('th', null, `L${l} a→b / b→a`)))),
      h('tbody', null, rows)) : empty('No duplicate pairs in this frame'),
    { kind: 'observation', subtitle: '0 = partner not in the captured top-K' }));
  };

  const watcher = watchFrame(ctx, (b) => {
    bundle = b;
    renderToolbar();
    render();
  }, { tensors: true, onState: (st, err) => overlay.set(st, err) });
  const unsub = ctx.store.subscribe(() => { ts.centred = false; renderToolbar(); render(); }, (s) => [s.selectedQuery, s.layer, s.selectedDet]);
  return {
    unmount() {
      watcher.dispose();
      unsub();
      bag.forEach((f) => f());
      bev.destroy();
    },
  };
}
