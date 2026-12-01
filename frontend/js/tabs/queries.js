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
import { groupRangeText, groupOfSlot } from '../core/profile.js';
import { SLOT_STATES, filterSlots, selectedGroups, slotCounts, toggleGroup } from './queries_logic.js';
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
  ts.state = ts.state ?? 'any';
  /** @type {FrameBundle | null} */
  let bundle = null;
  /** @type {import('./queries_logic.js').SlotRow[]} */
  let allRows = [];
  /** @type {Set<number> | null} slots that pass the filter (null = no tensors yet) */
  let shown = null;
  const knownGroups = () => (bundle ? bundle.model.slotGroups.map((g) => g.id) : []);
  const filterSpec = () => ({ groups: selectedGroups(ts, knownGroups()), state: ts.state, minScore: ts.minScore });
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
      { key: 'score', label: 'score', width: 60, align: 'right', format: (v) => fmt(v, 3), title: 'objectness score at the selected layer (sigmoid of the best class logit)' },
      { key: 'final', label: 'final', width: 60, align: 'right', format: (v) => fmt(v, 3), title: 'score at the last decoder layer (what decides the output)' },
      { key: 'best', label: 'peak L', width: 54, align: 'right', format: (v) => (v === null ? '—' : `L${v}`), title: 'layer with the highest score' },
      { key: 'conf', label: 'conf', width: 60, align: 'right', format: (v) => fmt(v, 3), title: 'confidence of the decoded detection (empty: not decoded)' },
      { key: 'clsName', label: 'class', width: 84, title: 'class at the selected layer' },
      { key: 'finalCls', label: 'final class', width: 90, title: 'class at the last layer' },
      { key: 'track', label: 'track', width: 56, align: 'right' },
      { key: 'misses', label: 'miss', width: 44, align: 'right' },
      { key: 'refRange', label: 'ref range', width: 70, align: 'right', format: (v) => fmt(v, 0) },
      { key: 'shift', label: '|c−ref|', width: 62, align: 'right', format: (v) => fmt(v, 1), title: 'distance from reference point to the predicted centre at the selected layer' },
      { key: 'det', label: 'det', width: 48, align: 'right' },
      { key: 'kept', label: 'kept', width: 44, align: 'center', format: (v) => (v ? '✓' : ''), title: 'selected into the memory for the next frame' },
      { key: 'gt', label: 'GT', width: 48, align: 'right', title: 'GT box the detection was matched / compared with' },
      { key: 'dist', label: 'dist', width: 50, align: 'right', format: (v) => fmt(v, 1), title: 'BEV centre distance to that GT (m)' },
      { key: 'iou', label: 'IoU', width: 48, align: 'right', format: (v) => fmt(v, 2), title: 'BEV IoU with that GT' },
      { key: 'x', label: 'x', width: 52, align: 'right', format: (v) => fmt(v, 1), title: 'x of the shown position (reference point or centre at the layer), m' },
      { key: 'y', label: 'y', width: 52, align: 'right', format: (v) => fmt(v, 1), title: 'y of the shown position, m' },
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
      segmented([{ value: 'ref', label: 'reference point' }, { value: 'center', label: 'centre @ layer' }], ts.position, (v) => { ts.position = v; rebuildTable(); }, 'Position'),
      h('span', { class: 'fb-label' }, 'slots'),
      groupChips(pal),
      h('span', { class: 'fb-label' }, 'state'),
      stateChips(),
      h('label', { class: 'field' }, h('span', { class: 'fb-label' }, 'min score'),
        h('input', { type: 'number', class: 'num', min: '0', max: '1', step: '0.05', value: String(ts.minScore), style: 'width:64px', title: 'score at the selected layer', onchange: (/** @type {Event} */ e) => { ts.minScore = Number(/** @type {HTMLInputElement} */ (e.target).value) || 0; applyFilter(); } })),
      h('span', { class: 'spacer' }),
      ts.colorBy === 'type'
        ? legend((bundle ? bundle.model.slotGroups : []).map((g) => ({ label: g.id, color: slotColor(g.kind, pal) })))
        : h('span', { class: 'ramp-legend' }, 'score 0', h('span', { class: 'ramp', style: `background:linear-gradient(90deg, ${[0, 0.25, 0.5, 0.75, 1].map((t) => rampColor(t)).join(',')})` }), '1 (√ scale)'),
    );
  };
  /** Slot-group chips (several at once; none or all = every slot) with the count each would show. @param {any} pal */
  const groupChips = (pal) => {
    const wrap = h('div', { class: 'chips', role: 'group', 'aria-label': 'Slot groups' });
    if (!bundle) return wrap;
    const known = knownGroups();
    const sel = selectedGroups(ts, known);
    const counts = allRows.length ? slotCounts(allRows, filterSpec()) : null;
    const set = (/** @type {string[]} */ next) => { ts.groups = next; delete ts.range; applyFilter(); };
    wrap.append(h('button', { class: `chip ${sel.length ? '' : 'on'}`, 'aria-pressed': sel.length ? 'false' : 'true', title: 'every slot group',
      onclick: () => set([]) }, `all ${bundle.model.numSlots}`));
    for (const g of bundle.model.slotGroups) {
      const on = sel.includes(g.id);
      const n = counts ? counts.groups[g.id] || 0 : g.count;
      wrap.append(h('button', { class: `chip ${on ? 'on' : ''}`, 'aria-pressed': on ? 'true' : 'false', style: `--chip-color:${slotColor(g.kind, pal)}`,
        title: `${g.label} slots ${groupRangeText(g)}${counts ? ` · ${n} match the state / score filter` : ''}; click to add / remove (several groups at once)`,
        onclick: () => set(toggleGroup(sel, g.id, known)) }, `${g.id} ${counts ? `${n}/${g.count}` : g.count}`));
    }
    return wrap;
  };

  /** Slot-state chips (one at a time) with counts. */
  const stateChips = () => {
    const wrap = h('div', { class: 'chips', role: 'radiogroup', 'aria-label': 'Slot state' });
    const counts = allRows.length ? slotCounts(allRows, filterSpec()).states : null;
    const temporal = !!(bundle && bundle.model.slotGroups.some((g) => g.kind === 'memory'));
    for (const st of SLOT_STATES) {
      if ((st.id === 'kept' || st.id === 'tracked') && !temporal) continue;
      const on = ts.state === st.id;
      wrap.append(h('button', { class: `chip ${on ? 'on' : ''}`, role: 'radio', 'aria-checked': on ? 'true' : 'false', title: st.title,
        onclick: () => { ts.state = st.id; applyFilter(); } }, counts ? `${st.label} ${counts[st.id]}` : st.label));
    }
    return wrap;
  };

  /** One filter for the BEV and the table. */
  const applyFilter = () => {
    const rows = filterSlots(allRows, filterSpec());
    shown = allRows.length ? new Set(rows.map((r) => r.slot)) : null;
    table.setRows(rows);
    renderToolbar();
    refresh();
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
    const gtItems = frameBevItems(b, { ...s, filters: { ...s.filters, showDet: false } }, { dim: true, dupLinks: false });
    const pts = queryPoints(b, s, { colorBy: /** @type {any} */ (ts.colorBy), position: /** @type {any} */ (ts.position), only: shown || undefined, minScore: ts.minScore });
    const traj = s.selectedQuery !== null ? queryTrajectory(b, s.selectedQuery, { layer: s.layer, showBoxes: true }) : [];
    bev.setItems([...gtItems, ...pts, ...traj]);
    bev.setHud(`${pts.length} of ${b.model.numSlots} slots shown · layer L${s.layer} · ${ts.position === 'ref' ? 'reference points' : 'predicted centres'}`);
    table.setSelected(s.selectedQuery);
  };

  const rebuildTable = () => {
    if (!bundle || !bundle.tensors) {
      allRows = [];
      shown = null;
      table.setRows([]);
      renderToolbar();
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
    const kept = new Set(b.frame.memory_selected_slots || []);
    const last = L - 1;
    const rows = new Array(N);
    for (let i = 0; i < N; i++) {
      const det = b.fi.detBySlot.get(i);
      const a = det ? b.fi.detAna.get(det.id) : null;
      const ci = (lay * N + i) * 3;
      let best = null, bestV = -Infinity;
      if (score) for (let l = 0; l < L; l++) { const v = score[l * N + i]; if (v > bestV) { bestV = v; best = l; } }
      const pos = ts.position === 'center' && center ? [center[ci], center[ci + 1]] : ref ? [ref[i * 3], ref[i * 3 + 1]] : [null, null];
      rows[i] = {
        slot: i, type: b.model.kindOf(i), group: (groupOfSlot(b.model, i) || { id: b.model.kindOf(i) }).id, kept: kept.has(i),
        score: score ? score[lay * N + i] : null,
        clsName: cls ? className(b.model.classes, cls[lay * N + i]) : '—',
        track: track ? track[i] : null, misses: misses ? misses[i] : null,
        refRange: ref ? Math.hypot(ref[i * 3], ref[i * 3 + 1]) : null,
        shift: ref && center ? Math.hypot(center[ci] - ref[i * 3], center[ci + 1] - ref[i * 3 + 1]) : null,
        det: det ? det.id : null, status: a ? a.status : det ? '?' : '—',
        final: score ? score[last * N + i] : null, best,
        finalCls: cls ? className(b.model.classes, cls[last * N + i]) : '—',
        conf: det && typeof det.score === 'number' ? det.score : null,
        gt: a && a.gt_id !== null && a.gt_id !== undefined ? a.gt_id : null,
        dist: a && typeof a.dist === 'number' ? a.dist : null, iou: a && typeof a.iou_bev === 'number' ? a.iou_bev : null,
        x: pos[0], y: pos[1],
      };
    }
    allRows = rows;
    applyFilter();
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
    rebuildTable();   // also applies the filter and draws the BEV
    renderCoverage();
    renderDetail();
  }, { tensors: true, onState: (st, err) => overlay.set(st, err) });

  const unsub = ctx.store.subscribe(() => {
    refresh();
    renderDetail();
  }, (s) => [s.selectedQuery, s.selectedDet, s.selectedGt]);
  const unsubLayer = ctx.store.subscribe(() => {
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
