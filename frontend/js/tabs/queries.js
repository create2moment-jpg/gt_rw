// @ts-check
/**
 * Queries: all query slots (every slot group of the profile) in BEV (reference points or per-layer centres, coloured by score or
 * slot type), coverage of learned reference points vs GT density (+-10 m residual), a virtualised
 * slot table, and the selected query's history (layer evolution + lineage).
 */
import { h, clear, fmt } from '../core/util.js';
import { egoDistance } from '../core/geometry.js';
import { className } from '../core/frameIndex.js';
import { palette, rampColor } from '../core/colors.js';
import { BevCanvas } from '../components/BevCanvas.js';
import { DataTable } from '../components/DataTable.js';
import { createChart } from '../components/charts.js';
import { card, kv, empty, segmented, legend, badge } from '../components/ui.js';
import { frameBevItems, queryPoints, queryTrajectory, pickTooltip } from '../components/scene.js';
import { decoderEvolutionCard, queryOriginCard } from '../components/evidence.js';
import { watchFrame, stateOverlay, applyPick } from './_shared.js';
import { groupRangeText } from '../core/profile.js';
import { slotColor } from '../core/colors.js';

/** Non-learned slot group ids, e.g. "memory / radar". @param {import('../api/data.js').FrameBundle} b */
const otherGroups = (b) => b.model.slotGroups.filter((g) => g.kind !== 'learned').map((g) => g.id).join(' / ');

/** @typedef {import('./registry.js').AppContext} AppContext */
/** @typedef {import('../api/data.js').FrameBundle} FrameBundle */

const RESIDUAL_M = 10;

/**
 * @param {HTMLElement} root
 * @param {AppContext} ctx
 */
export function mount(root, ctx) {
  const ts = ctx.tabState('queries');
  ts.colorBy = ts.colorBy ?? 'score';
  ts.position = ts.position ?? 'ref';
  ts.range = ts.range ?? 'all';
  ts.minScore = ts.minScore ?? 0;
  /** @type {FrameBundle | null} */
  let bundle = null;
  /** @type {Array<() => void>} */
  let bag = [];
  /** @type {Array<() => void>} */
  let covBag = [];

  const toolbar = h('div', { class: 'tab-toolbar' });
  const bevHost = h('div', { class: 'bev-host' });
  const tableHost = h('div', { class: 'table-host' });
  const side = h('div', { class: 'side-scroll' });
  const covHost = h('div');
  const detailHost = h('div');
  side.append(covHost, detailHost);
  const body = h('div', { class: 'tab-body q-body' },
    h('div', { class: 'q-left' }, h('div', { class: 'panel q-bev' }, bevHost), h('div', { class: 'panel q-table' }, tableHost)),
    h('div', { class: 'panel q-side' }, side));
  root.append(h('div', { class: 'tab queries' }, toolbar, body));
  const overlay = stateOverlay(body, () => watcher.reload());

  const bev = new BevCanvas(bevHost, {
    onPick: (p) => applyPick(ctx, bundle, p),
    tooltip: (p) => (bundle ? pickTooltip(bundle, p) : null),
    onViewChange: (v) => { ts.view = v; },
    ariaLabel: 'Query slots bird’s-eye view',
  });
  if (ts.view) bev.setView(ts.view, { silent: true });

  /** @type {DataTable<any>} */
  const table = new DataTable(tableHost, {
    columns: [
      { key: 'slot', label: 'slot', width: 56, align: 'right' },
      { key: 'type', label: 'type', width: 66 },
      { key: 'score', label: 'score', width: 60, align: 'right', format: (v) => fmt(v, 3) },
      { key: 'clsName', label: 'class', width: 84 },
      { key: 'track', label: 'track', width: 56, align: 'right' },
      { key: 'misses', label: 'miss', width: 44, align: 'right' },
      { key: 'refRange', label: 'ref range', width: 70, align: 'right', format: (v) => fmt(v, 0) },
      { key: 'shift', label: '|c−ref|', width: 62, align: 'right', format: (v) => fmt(v, 1), title: 'distance from reference point to the predicted centre at the selected layer' },
      { key: 'det', label: 'det', width: 48, align: 'right' },
      { key: 'status', label: 'status', width: 'minmax(60px,1fr)' },
    ],
    getId: (r) => r.slot,
    onSelect: (r) => r && applyPick(ctx, bundle, { type: 'query', id: r.slot }),
    sort: { key: 'score', dir: -1 },
    searchPlaceholder: 'filter slots… (/)',
    ariaLabel: 'Query slots',
    rowHeight: 22,
  });

  const renderToolbar = () => {
    clear(toolbar);
    const pal = palette();
    toolbar.append(
      h('span', { class: 'fb-label' }, 'colour'),
      segmented([{ value: 'score', label: 'score' }, { value: 'type', label: 'slot type' }], ts.colorBy, (v) => { ts.colorBy = v; renderToolbar(); refresh(); }, 'Colour by'),
      h('span', { class: 'fb-label' }, 'position'),
      segmented([{ value: 'ref', label: 'reference point' }, { value: 'center', label: 'centre @ layer' }], ts.position, (v) => { ts.position = v; renderToolbar(); refresh(); }, 'Position'),
      h('span', { class: 'fb-label' }, 'slots'),
      segmented([
        { value: 'all', label: bundle ? `all ${bundle.model.numSlots}` : 'all' },
        ...(bundle ? bundle.model.slotGroups : []).map((g) => ({ value: g.id, label: `${g.id} ${g.count}`, title: `${g.label} slots ${groupRangeText(g)}` })),
      ], ts.range, (v) => { ts.range = v; renderToolbar(); refresh(); }, 'Slot range'),
      h('label', { class: 'field' }, h('span', { class: 'fb-label' }, 'min score'),
        h('input', { type: 'number', class: 'num', min: '0', max: '1', step: '0.05', value: String(ts.minScore), style: 'width:64px', onchange: (/** @type {Event} */ e) => { ts.minScore = Number(/** @type {HTMLInputElement} */ (e.target).value) || 0; refresh(); } })),
      h('span', { class: 'spacer' }),
      ts.colorBy === 'type'
        ? legend((bundle ? bundle.model.slotGroups : []).map((g) => ({ label: g.id, color: slotColor(g.kind, pal) })))
        : h('span', { class: 'ramp-legend' }, 'score 0', h('span', { class: 'ramp', style: `background:linear-gradient(90deg, ${[0, 0.25, 0.5, 0.75, 1].map((t) => rampColor(t)).join(',')})` }), '1 (√ scale)'),
    );
  };
  renderToolbar();

  const refresh = () => {
    if (!bundle) return;
    const b = bundle;
    const s = ctx.store.getState();
    if (!b.tensors) {
      bev.setItems(frameBevItems(b, s, { dim: true }));
      bev.setHud('query tensors not captured for this frame');
      return;
    }
    const grp = b.model.slotGroups.find((g) => g.id === ts.range);
    const range = /** @type {[number, number]} */ (grp ? [grp.start, grp.end] : [0, b.model.numSlots]);
    const gtItems = frameBevItems(b, { ...s, filters: { ...s.filters, showDet: false } }, { dim: true, dupLinks: false });
    const pts = queryPoints(b, s, { colorBy: /** @type {any} */ (ts.colorBy), position: /** @type {any} */ (ts.position), range, minScore: ts.minScore });
    const traj = s.selectedQuery !== null ? queryTrajectory(b, s.selectedQuery, { layer: s.layer, showBoxes: true }) : [];
    bev.setItems([...gtItems, ...pts, ...traj]);
    bev.setHud(`${pts.length} slots shown · layer L${s.layer} · ${ts.position === 'ref' ? 'reference points' : 'predicted centres'}`);
    table.setSelected(s.selectedQuery);
  };

  const rebuildTable = () => {
    if (!bundle || !bundle.tensors) {
      table.setRows([]);
      return;
    }
    const b = bundle;
    const T = /** @type {import('../core/tensors.js').TensorBundle} */ (b.tensors);
    const s = ctx.store.getState();
    const L = b.model.numLayers;
    const lay = Math.min(s.layer, L - 1);
    const N = b.model.numSlots;
    const score = T.get('q.layer.score');
    const cls = T.get('q.layer.cls');
    const center = T.get('q.layer.center');
    const ref = T.get('q.ref_point');
    const track = T.get('q.track_id');
    const misses = T.get('q.num_misses');
    const rows = new Array(N);
    for (let i = 0; i < N; i++) {
      const det = b.fi.detBySlot.get(i);
      const a = det ? b.fi.detAna.get(det.id) : null;
      const ci = (lay * N + i) * 3;
      rows[i] = {
        slot: i, type: b.model.kindOf(i),
        score: score ? score[lay * N + i] : null,
        clsName: cls ? className(b.model.classes, cls[lay * N + i]) : '—',
        track: track ? track[i] : null, misses: misses ? misses[i] : null,
        refRange: ref ? Math.hypot(ref[i * 3], ref[i * 3 + 1]) : null,
        shift: ref && center ? Math.hypot(center[ci] - ref[i * 3], center[ci + 1] - ref[i * 3 + 1]) : null,
        det: det ? det.id : null, status: a ? a.status : det ? '?' : '—',
      };
    }
    table.setRows(rows);
  };

  const renderCoverage = () => {
    covBag.forEach((f) => f());
    covBag = [];
    clear(covHost);
    if (!bundle) return;
    const b = bundle;
    const T = b.tensors;
    const ref = T ? T.get('q.ref_point') : null;
    if (!ref) {
      covHost.append(card('Learned reference-point coverage', empty('q.ref_point not captured'), { kind: 'correlation' }));
      return;
    }
    const pal = palette();
    // Learned slots of every learned group (fixed reference points per checkpoint).
    /** @type {number[]} */
    const learned = [];
    for (const grp of b.model.slotGroups) if (grp.kind === 'learned') for (let i = grp.start; i < grp.end; i++) learned.push(i);
    const gts = (b.frame.gt || []).filter((/** @type {any} */ g) => !g.ignore);
    const bins = [0, 25, 50, 75, 100, 150, 200, 300];
    const covered = new Array(bins.length - 1).fill(0);
    const total = new Array(bins.length - 1).fill(0);
    /** @type {any[]} */
    const gaps = [];
    for (const g of gts) {
      let best = Infinity;
      for (const i of learned) {
        const d = Math.hypot(ref[i * 3] - g.center[0], ref[i * 3 + 1] - g.center[1]);
        if (d < best) best = d;
      }
      const r = egoDistance(g.center);
      let bi = bins.findIndex((x, k) => r >= x && r < bins[k + 1]);
      if (bi < 0) bi = bins.length - 2;
      total[bi]++;
      if (best <= RESIDUAL_M) covered[bi]++;
      else gaps.push({ g, best });
    }
    const labels = bins.slice(0, -1).map((x, k) => `${x}-${bins[k + 1]}`);
    // Density along x (range) for learned refs vs GT centres.
    const xb = b.model.bevRange.x;
    const nb = 24;
    const step = (xb[1] - xb[0]) / nb;
    const refHist = new Array(nb).fill(0);
    const gtHist = new Array(nb).fill(0);
    for (const i of learned) {
      const k = Math.floor((ref[i * 3] - xb[0]) / step);
      if (k >= 0 && k < nb) refHist[k]++;
    }
    for (const g of gts) {
      const k = Math.floor((g.center[0] - xb[0]) / step);
      if (k >= 0 && k < nb) gtHist[k]++;
    }
    const refTot = refHist.reduce((x, y) => x + y, 0) || 1;
    const gtTot = gtHist.reduce((x, y) => x + y, 0) || 1;
    const h1 = h('div');
    const h2 = h('div');
    const ncov = covered.reduce((x, y) => x + y, 0);
    covHost.append(card('Learned reference-point coverage', [
      kv([
        ['GT (non-ignored) this frame', String(gts.length)],
        [`covered (learned ref within ${RESIDUAL_M} m)`, gts.length ? `${ncov} / ${gts.length} (${((100 * ncov) / gts.length).toFixed(1)}%)` : '—'],
      ]),
      h('div', { class: 'section-title' }, 'coverage by ego range (m)'),
      h1,
      h('div', { class: 'section-title' }, 'density along x: learned refs vs GT (share per bin)'),
      h2,
      gaps.length ? h('div', null, h('div', { class: 'section-title' }, 'GT with no learned reference point within 10 m'),
        h('ul', { class: 'sim-list' }, ...gaps.slice(0, 12).map((x) => h('li', null,
          h('button', { class: 'link', onclick: () => applyPick(ctx, b, { type: 'gt', id: x.g.id }) }, `gt ${x.g.id}`),
          ` ${className(b.model.classes, x.g.cls)} · nearest learned ref ${fmt(x.best, 1)} m · range ${fmt(egoDistance(x.g.center), 0)} m `,
          badge('coverage gap', 'hyp', 'hypothesis: unreachable by a learned query'))))) : null,
      h('div', { class: 'hint' }, `Learned reference points are fixed per checkpoint (no data-dependent query selection). Current frame only.${otherGroups(b) ? ` ${otherGroups(b)} queries can still cover objects outside the learned coverage.` : ''}`),
    ], { kind: 'correlation' }));
    const c1 = createChart(h1, 'bar', {
      labels, series: [
        { name: 'covered', values: covered, color: pal.tp },
        { name: 'not covered', values: total.map((t, i) => t - covered[i]), color: pal.fn },
      ], stacked: true, fmt: (/** @type {number} */ v) => v.toFixed(0),
    }, { height: 120 });
    const c2 = createChart(h2, 'bar', {
      labels: refHist.map((_, k) => `${Math.round(xb[0] + k * step)}`),
      series: [
        { name: 'learned refs', values: refHist.map((v) => v / refTot), color: pal.learned },
        { name: 'GT', values: gtHist.map((v) => v / gtTot), color: pal.gt },
      ], fmt: (/** @type {number} */ v) => (v * 100).toFixed(0) + '%',
    }, { height: 120 });
    covBag.push(() => c1.destroy(), () => c2.destroy());
  };

  const renderDetail = () => {
    bag.forEach((f) => f());
    bag = [];
    clear(detailHost);
    if (!bundle) return;
    const s = ctx.store.getState();
    if (s.selectedQuery === null) {
      detailHost.append(empty('Select a query slot', 'Click a point in the BEV or a table row.'));
      return;
    }
    detailHost.append(
      decoderEvolutionCard(bundle, s.selectedQuery, { gt: null, bag, scoreThr: s.filters.scoreThr, layer: s.layer }),
      queryOriginCard(bundle, s.selectedQuery, { bag, data: ctx.data, store: ctx.store }),
    );
  };

  const watcher = watchFrame(ctx, (b) => {
    bundle = b;
    refresh();
    rebuildTable();
    renderCoverage();
    renderDetail();
  }, { tensors: true, onState: (st, err) => overlay.set(st, err) });

  const unsub = ctx.store.subscribe(() => {
    refresh();
    renderDetail();
  }, (s) => [s.selectedQuery, s.selectedDet, s.selectedGt]);
  const unsubLayer = ctx.store.subscribe(() => {
    refresh();
    rebuildTable();
    renderDetail();
  }, (s) => [s.layer]);

  return {
    unmount() {
      watcher.dispose();
      unsub();
      unsubLayer();
      bag.forEach((f) => f());
      covBag.forEach((f) => f());
      bev.destroy();
      table.destroy();
    },
  };
}
