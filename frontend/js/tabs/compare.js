// @ts-check
/**
 * Compare: run A vs run B on the same frame. Synchronised BEVs coloured by change
 * (improved / regressed / same / moved / disappeared / appeared), counts, and lists.
 * The store selection refers to run A; picks in B highlight locally (and select the paired A det).
 */
import { h, clear, fmt } from '../core/util.js';
import { egoDistance } from '../core/geometry.js';
import { indexFrame, className } from '../core/frameIndex.js';
import { palette, withAlpha } from '../core/colors.js';
import { BevCanvas } from '../components/BevCanvas.js';
import { DataTable } from '../components/DataTable.js';
import { empty, segmented, legend, asyncRegion, isMissingFrame } from '../components/ui.js';
import { applyPick, statusBadge, nextEmpty } from './_shared.js';
import { configLabel, runConfigDiff, sameConfig } from '../core/profile.js';
import { mountRunDiff } from './ext/run_diff.js';

/** @typedef {import('./registry.js').AppContext} AppContext */

/** Normalise an only_a/only_b entry (id or object). @param {any} x */
const idOf = (x) => (typeof x === 'object' && x !== null ? x.id : x);

/**
 * Pure: per-detection change label maps for both runs.
 * @param {any} cmp compare response
 * @returns {{a: Map<number, string>, b: Map<number, string>, pairOfA: Map<number, number>, pairOfB: Map<number, number>}}
 */
export function changeMaps(cmp) {
  const a = new Map(), b = new Map(), pairOfA = new Map(), pairOfB = new Map();
  for (const p of cmp.pairs || []) {
    a.set(p.a, p.change);
    b.set(p.b, p.change);
    pairOfA.set(p.a, p.b);
    pairOfB.set(p.b, p.a);
  }
  for (const x of cmp.only_a || []) a.set(idOf(x), 'disappeared');
  for (const x of cmp.only_b || []) b.set(idOf(x), 'appeared');
  return { a, b, pairOfA, pairOfB };
}

/**
 * Pure: warning text when runs A and B come from different configs (or class lists), else null.
 * Compare stays detection-level (boxes, classes, scores, matching), which is meaningful across
 * configs; slot-level views are per run.
 * @param {import('../core/profile.js').Profile | null} pa
 * @param {import('../core/profile.js').Profile | null} pb
 * @param {string[]} [classesA] @param {string[]} [classesB]
 * @returns {string | null}
 */
export function compareWarning(pa, pb, classesA, classesB) {
  const parts = [];
  if (!sameConfig(pa, pb)) parts.push(`Runs come from different configs (A: ${configLabel(pa || {}) || '?'}, B: ${configLabel(pb || {}) || '?'}). The comparison is detection-level only: slot ids, layers and tensors are not comparable.`);
  const ka = pa && pa.radarAccumulation ? pa.radarAccumulation.k : null;
  const kb = pb && pb.radarAccumulation ? pb.radarAccumulation.k : null;
  if (ka !== null && kb !== null && ka !== kb) parts.push(`Radar scans per sensor differ (A: k=${ka}, B: k=${kb}): the radar input of the two runs is not the same, so score and box differences can come from that.`);
  const fa = (pa && pa.radarFilter) || null;
  const fb = (pb && pb.radarFilter) || null;
  if (pa && pb && fa !== fb) parts.push(`Radar point filter differs (A: ${fa || 'none'}, B: ${fb || 'none'}): radar points were removed before the model in ${fa && fb ? 'both runs, by different rules' : 'one run'}, so score and box differences can come from that.`);
  const cfg = runConfigDiff(pa && pa.runConfig, pb && pb.runConfig);
  if (cfg.length) parts.push(`The runs were started with different workbench settings: ${cfg.slice(0, 6).join(', ')}${cfg.length > 6 ? ` and ${cfg.length - 6} more` : ''}.`);
  if (classesA && classesB && classesA.join('|') !== classesB.join('|')) parts.push('The class lists differ: pairs are matched by class index.');
  return parts.length ? parts.join(' ') : null;
}

/**
 * @param {HTMLElement} root
 * @param {AppContext} ctx
 */
export function mount(root, ctx) {
  const ts = ctx.tabState('compare');
  ts.filter = ts.filter ?? 'changed';
  /** @type {any} */
  let state = null;
  const head = h('div', { class: 'tab-toolbar' });
  const hostA = h('div', { class: 'bev-host' });
  const hostB = h('div', { class: 'bev-host' });
  const titleA = h('div', { class: 'lvt-title' });
  const titleB = h('div', { class: 'lvt-title' });
  const tableHost = h('div', { class: 'table-host' });
  const gtHost = h('div', { class: 'side-scroll' });
  const statusHost = h('div');
  const body = h('div', { class: 'tab-body cmp-body' },
    statusHost,
    h('div', { class: 'lvt-cols' }, h('div', { class: 'panel lvt-col' }, titleA, h('div', { class: 'lvt-bev' }, hostA)), h('div', { class: 'panel lvt-col' }, titleB, h('div', { class: 'lvt-bev' }, hostB))),
    h('div', { class: 'cmp-lists' }, h('div', { class: 'panel cmp-table' }, tableHost), h('div', { class: 'panel cmp-gt' }, gtHost)));
  const runDiffHost = h('div', { class: 'rd-host', style: 'flex:none;max-height:45vh;overflow:auto;padding:0 8px' });
  root.append(h('div', { class: 'tab compare' }, head, runDiffHost, body));
  const runDiff = mountRunDiff(runDiffHost, ctx);   // optional (setting run_diff.enabled): adds nothing while the feature is off

  const COLORS = () => {
    const p = palette();
    return { improved: p.tp, regressed: p.fp, same_tp: p.gt, same_fp: p.fn, moved: p.warn, disappeared: p.memory, appeared: p.accent };
  };
  let syncing = false;
  /** @type {BevCanvas} */
  let bevB;
  const tip = (/** @type {'a' | 'b'} */ side) => (/** @type {any} */ p) => {
    if (!state || !p) return null;
    const fr = side === 'a' ? state.fa : state.fb;
    const fi = indexFrame(fr);
    if (p.type === 'gt') return `gt ${p.id}`;
    const d = fi.detById.get(p.id);
    const an = fi.detAna.get(p.id);
    const ch = (side === 'a' ? state.maps.a : state.maps.b).get(p.id) || 'below thr';
    return d ? `${side.toUpperCase()} det ${d.id} ${className(side === 'a' ? state.classes : state.classesB, d.cls)} ${fmt(d.score)} ${an ? an.status : ''} · ${ch}` : null;
  };
  const bevA = new BevCanvas(hostA, {
    tooltip: tip('a'),
    onPick: (p) => { ts.selB = null; if (p && p.type === 'det' && state) applyPick(ctx, state.bundleA, p); else if (p && state) applyPick(ctx, state.bundleA, p); },
    onViewChange: (v) => { ts.view = v; if (!syncing) { syncing = true; bevB.setView(v, { silent: true }); syncing = false; } },
  });
  bevB = new BevCanvas(hostB, {
    tooltip: tip('b'),
    onPick: (p) => {
      if (!state || !p || p.type !== 'det') return;
      ts.selB = p.id;
      const pa = state.maps.pairOfB.get(p.id);
      if (pa !== undefined) applyPick(ctx, state.bundleA, { type: 'det', id: pa });
      else drawAll();
    },
    onViewChange: (v) => { ts.view = v; if (!syncing) { syncing = true; bevA.setView(v, { silent: true }); syncing = false; } },
  });
  if (ts.view) { bevA.setView(ts.view, { silent: true }); bevB.setView(ts.view, { silent: true }); }

  /** @type {DataTable<any>} */
  const table = new DataTable(tableHost, {
    columns: [
      { key: 'change', label: 'change', width: 96, render: (r) => h('span', null, h('span', { class: `chg chg-${r.change}` }, r.change), (r.change === 'improved' || r.change === 'regressed') && state ? h('button', { class: 'link', title: 'Explain diff: why A and B differ on this object (FP Backtrace, diff vs run B)', onclick: (/** @type {Event} */ e) => { e.stopPropagation(); const s = ctx.store.getState(); Object.assign(ctx.tabState('explain'), { mode: 'diff', bDet: r.b, bFor: { run: s.run, runB: s.runB, seq: s.seq, frame: s.frame, det: r.a } }); ctx.navigate('explain', { selectedDet: r.a, selectedQuery: null, selectedTrack: null, selectedGt: null }); } }, ' diff') : null) },
      { key: 'a', label: 'A det', width: 56, align: 'right' },
      { key: 'b', label: 'B det', width: 56, align: 'right' },
      { key: 'clsName', label: 'class', width: 84 },
      { key: 'aScore', label: 'A score', width: 64, align: 'right', format: (v) => fmt(v) },
      { key: 'bScore', label: 'B score', width: 64, align: 'right', format: (v) => fmt(v) },
      { key: 'aStatus', label: 'A', width: 56 },
      { key: 'bStatus', label: 'B', width: 56 },
      { key: 'range', label: 'range', width: 'minmax(56px,1fr)', align: 'right', format: (v) => fmt(v, 0) },
    ],
    getId: (r) => r.key,
    onSelect: (r) => {
      if (!r || !state) return;
      ts.selB = r.b;
      if (r.a !== null) applyPick(ctx, state.bundleA, { type: 'det', id: r.a });
      else drawAll();
    },
    sort: { key: 'change', dir: 1 },
    ariaLabel: 'A/B detection changes',
  });

  const drawAll = () => {
    if (!state) return;
    const s = ctx.store.getState();
    const C = COLORS();
    const pal = palette();
    const mk = (/** @type {any} */ fr, /** @type {Map<number, string>} */ m, /** @type {'a' | 'b'} */ side) => {
      /** @type {import('../components/BevCanvas.js').BevItem[]} */
      const items = [];
      const fi = indexFrame(fr);
      for (const g of fr.gt || []) {
        const st = fi.gtAna.get(g.id)?.status;
        items.push({ kind: 'box', center: g.center, size: g.size, yaw: g.yaw, stroke: st === 'FN' ? pal.fn : pal.gt, dash: [5, 3], width: 1, alpha: 0.7, pick: { type: 'gt', id: g.id } });
      }
      for (const d of fr.detections || []) {
        const ch = m.get(d.id);
        if (!ch || (ts.filter === 'changed' && (ch === 'same_tp' || ch === 'same_fp'))) continue;
        const col = /** @type {any} */ (C)[ch] || pal.below;
        const selected = side === 'a' ? s.selectedDet === d.id : ts.selB === d.id || (s.selectedDet !== null && state.maps.pairOfA.get(s.selectedDet) === d.id);
        items.push({ kind: 'box', center: d.center, size: d.size, yaw: d.yaw, stroke: col, fill: withAlpha(col, 0.2), width: 1.6, selected, pick: { type: 'det', id: d.id }, priority: 2 });
      }
      return items;
    };
    bevA.setItems(mk(state.fa, state.maps.a, 'a'));
    bevB.setItems(mk(state.fb, state.maps.b, 'b'));
    table.setSelected(s.selectedDet !== null ? `p:${s.selectedDet}` : ts.selB !== null && ts.selB !== undefined ? `b:${ts.selB}` : null);
  };

  const renderHead = () => {
    clear(head);
    const C = COLORS();
    head.append(
      segmented([{ value: 'changed', label: 'changed only' }, { value: 'all', label: 'all (≥ thr)' }], ts.filter, (v) => { ts.filter = v; renderHead(); drawAll(); }, 'Show'),
      h('span', { class: 'spacer' }),
      legend(Object.entries(C).map(([k, c]) => ({ label: k, color: c }))),
    );
  };
  renderHead();

  const region = asyncRegion(statusHost);
  /** The runs with the same frames as buttons, instead of a dead end. @param {string} run @param {string | null} why @param {AbortSignal} signal */
  const chooseB = async (run, why, signal) => {
    const list = await ctx.data.client.comparable(run, { signal });
    if (!list.length && !why) {
      const only = nextEmpty(ctx, 'second-capture');
      only.setAttribute('data-role', 'choose-b');
      return only;
    }
    return h('div', { class: 'state', 'data-role': 'choose-b' },
      h('div', { class: 'state-title' }, why || 'Choose a second capture'),
      h('div', { class: 'state-hint' }, list.length ? `These runs have frames in common with ${run}:` : `No other run has frames in common with ${run}. Capture the same recording with the other checkpoint or setting first.`),
      ...list.slice(0, 8).map((/** @type {any} */ r) => h('button', { class: 'btn', title: r.config_name || '', onclick: () => ctx.store.set({ runB: r.run_id, ...(r.sequences.includes(ctx.store.getState().seq) ? {} : { seq: r.sequences[0] }) }) },
        `${r.run_id} · ${r.frames} frames${r.same_task ? '' : ' · other task'}`)));
  };

  const load = () => region.run(async (signal) => {
    const s = ctx.store.getState();
    body.classList.toggle('cmp-none', !s.run);
    head.hidden = !s.run;
    if (!s.run || !s.seq) return nextEmpty(ctx, 'capture');
    if (!s.runB || s.runB === s.run) {
      state = null;
      bevA.setItems([]);
      bevB.setItems([]);
      table.setRows([]);
      clear(gtHost);
      return chooseB(s.run, null, signal);
    }
    const parts = await Promise.all([
      ctx.data.compare(s.run, s.runB, s.seq, s.frame, signal),
      ctx.data.bundle(s.run, s.seq, s.frame, { signal, tensors: false }),
      ctx.data.frame(s.runB, s.seq, s.frame, signal),
      ctx.data.model(s.runB, signal),
    ]).catch((err) => {
      if (isMissingFrame(err) && String(err.message).includes(`'${s.runB}'`)) return null;   // run B, not run A
      throw err;
    });
    if (!parts) return chooseB(s.run, `Run B (${s.runB}) has no frame ${s.seq}/${s.frame}`, signal);
    const [cmp, bundleA, fb, modelB] = parts;
    const classes = bundleA.model.classes;
    const classesB = modelB.classes.length ? modelB.classes : classes;
    const maps = changeMaps(cmp);
    state = { cmp, bundleA, fa: bundleA.frame, fb, maps, classes, classesB };
    const pa = bundleA.model.profile, pb = modelB.profile;
    titleA.textContent = `A: ${s.run}${configLabel(pa) ? ` · ${configLabel(pa)}` : ''}`;
    titleB.textContent = `B: ${s.runB}${configLabel(pb) ? ` · ${configLabel(pb)}` : ''}`;
    const warn = compareWarning(pa, pb, classes, classesB);
    const fia = indexFrame(bundleA.frame);
    const fib = indexFrame(fb);
    /** @type {any[]} */
    const rows = [];
    for (const p of cmp.pairs || []) {
      const da = fia.detById.get(p.a);
      const db = fib.detById.get(p.b);
      rows.push({
        key: `p:${p.a}`, change: p.change, a: p.a, b: p.b, clsName: className(classes, (da || db || {}).cls ?? p.cls),
        aScore: p.a_score ?? da?.score, bScore: p.b_score ?? db?.score,
        aStatus: p.a_status ?? fia.detAna.get(p.a)?.status, bStatus: p.b_status ?? fib.detAna.get(p.b)?.status,
        range: da ? egoDistance(da.center) : null,
      });
    }
    for (const x of cmp.only_a || []) {
      const id = idOf(x);
      const d = fia.detById.get(id);
      rows.push({ key: `p:${id}`, change: 'disappeared', a: id, b: null, clsName: className(classes, d?.cls ?? x.cls), aScore: d?.score ?? x.score, bScore: null, aStatus: fia.detAna.get(id)?.status ?? x.status, bStatus: null, range: d ? egoDistance(d.center) : null });
    }
    for (const x of cmp.only_b || []) {
      const id = idOf(x);
      const d = fib.detById.get(id);
      rows.push({ key: `b:${id}`, change: 'appeared', a: null, b: id, clsName: className(classesB, d?.cls ?? x.cls), aScore: null, bScore: d?.score ?? x.score, aStatus: null, bStatus: fib.detAna.get(id)?.status ?? x.status, range: d ? egoDistance(d.center) : null });
    }
    table.setRows(rows);
    // counts + GT changes
    clear(gtHost);
    /** @type {Record<string, number>} */
    const counts = {};
    for (const r of rows) counts[r.change] = (counts[r.change] || 0) + 1;
    const C = COLORS();
    gtHost.append(h('div', { class: 'stats' }, ...Object.keys(C).map((k) => h('div', { class: 'stat' },
      h('div', { class: 'stat-label', style: `color:${/** @type {any} */ (C)[k]}` }, k), h('div', { class: 'stat-value' }, String(counts[k] || 0))))));
    const gc = cmp.gt_changes || [];
    gtHost.append(h('div', { class: 'section-title' }, `GT status changes (${gc.length})`),
      gc.length ? h('table', { class: 'tbl compact clickable' },
        h('thead', null, h('tr', null, ['gt', 'track', 'A', 'B'].map((x) => h('th', null, x)))),
        h('tbody', null, ...gc.map((/** @type {any} */ g) => h('tr', { tabindex: '0', onclick: () => applyPick(ctx, bundleA, { type: 'gt', id: g.gt_id }) },
          h('td', null, String(g.gt_id)), h('td', null, String(g.track_id ?? '—')), h('td', null, statusBadge(g.a_status)), h('td', null, statusBadge(g.b_status)))))) : empty('No GT status changes'));
    drawAll();
    return warn ? h('div', { class: 'warn-box', role: 'note' }, warn) : null;
  });
  load();
  const unsubLoad = ctx.store.subscribe(() => load(), (s) => [s.run, s.runB, s.seq, s.frame, s.filters.scoreThr, s.filters.distThr]);
  const unsubSel = ctx.store.subscribe(() => drawAll(), (s) => [s.selectedDet, s.selectedGt]);
  return {
    unmount() {
      unsubLoad();
      unsubSel();
      runDiff.destroy();
      region.abort();
      bevA.destroy();
      bevB.destroy();
      table.destroy();
    },
  };
}
