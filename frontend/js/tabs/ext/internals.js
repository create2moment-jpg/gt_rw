// @ts-check
/**
 * Sparse Internals tab: what the sparse-detection head did with this frame and over the whole run.
 * Frame view: top-k funnel (N → top-k → output → score threshold) with memory keep incl. kept-by-boost, Hungarian
 * assignment matrix (slots near GTs × GTs, total cost, assigned cells outlined, per-term tooltip) and layer switches,
 * DN noisy vs predicted centres in BEV with error per noise level and class, score histogram per slot group.
 * Run view (cached server aggregate): funnel per frame, score / logit histograms per slot group, contribution shares
 * per map/layer/class/distance, OOB rates, assignment switches, cost-term histograms, DN error vs noise per class,
 * kept-by-boost rate and FP share, top factor per FP and (synthetic) planted-cause recovery, and the FP clusters by
 * trace signature (W20: counts, share, cohort context, examples, open as cohort).
 * Backend: /api/x/explain/ (ext/explain.py). Missing capabilities render as explained empty states.
 */
import { h, clear, fmt, fmtPct, isAbortError } from '../../core/util.js';
import { palette, withAlpha, classColor } from '../../core/colors.js';
import { card, empty, errorBox, loading, segmented, kv, simpleTable, badge, toast } from '../../components/ui.js';
import { createChart } from '../../components/charts.js';
import { BevCanvas } from '../../components/BevCanvas.js';
import { frameBevItems } from '../../components/scene.js';
import { watchFrame, stateOverlay, nextEmpty, applyPick } from '../_shared.js';
import { ExplainApi } from './explain_api.js';
import { jobLabel, jobProgressText } from '../../api/jobs.js';
import { funnelView, groupColor } from './explain_views.js';
import { assignmentCells, dnRows, dnSegments, factorDistribution, flattenGrid, normaliseHists, plantedRows } from './internals_logic.js';
import { clusterRows, cohortFromFps, cohortIdFor, datasetForRun } from './explain_population.js';
import { EvidenceApi } from './cohorts_api.js';

/** @typedef {import('../registry.js').AppContext} AppContext */
/** @typedef {import('../../api/data.js').FrameBundle} FrameBundle */

/** @param {any} x @param {string} title */
function missingCard(x, title) {
  const why = x && x.needs ? `Needs ${x.needs}${x.needs.startsWith('explain_') ? ' (capture level "explain")' : x.needs === 'gt' ? ': GT labels' : ''}.` : (x && x.reason) || '';
  return card(title, empty('Not captured for this run', why), { kind: 'observation' });
}

/** @param {HTMLElement} root @param {AppContext} ctx */
export function mount(root, ctx) {
  const ts = ctx.tabState('internals');
  ts.view = ts.view || 'frame';
  const api = new ExplainApi(ctx.client.base || '');
  /** @type {FrameBundle | null} */
  let bundle = null;
  /** @type {Array<() => void>} */
  let bag = [];
  /** @type {AbortController | null} */
  let ctl = null;
  const toolbar = h('div', { class: 'tab-toolbar' });
  const content = h('div', { class: 'xi-grid' });
  const body = h('div', { class: 'tab-body tab-scroll' }, content);
  root.append(h('div', { class: 'tab internals' }, toolbar, body));
  const overlay = stateOverlay(body, () => watcher.reload(), () => nextEmpty(ctx, 'capture'));
  const th = () => { const f = ctx.store.getState().filters; return { score_thr: f.scoreThr, dist_thr: f.distThr }; };

  const renderToolbar = () => {
    clear(toolbar);
    toolbar.append(h('span', { class: 'fb-label' }, 'view'),
      segmented([{ value: 'frame', label: 'this frame' }, { value: 'run', label: 'run aggregates' }], ts.view, (v) => { ts.view = v; renderToolbar(); load(); }, 'Internals view'),
      h('span', { class: 'spacer' }),
      h('span', { class: 'hint' }, ts.view === 'frame' ? 'Per-frame head internals from the schema-1.3 explain tensors.' : 'Aggregated over the run (cached by content key; first load computes).'));
  };

  const reset = () => { bag.forEach((f) => f()); bag = []; clear(content); };

  const load = () => {
    if (!bundle) return;
    const b = bundle;
    if (ctl) ctl.abort();
    ctl = new AbortController();
    const signal = ctl.signal;
    reset();
    content.append(loading(ts.view === 'run' ? 'Aggregating the run…' : 'Loading internals…'));
    const q = th();
    const p = ts.view === 'run'
      ? api.internals(b.run, q, { signal }).then((x) => ({ run: x }))
      : Promise.all([api.funnel(b.run, b.seq, b.index, q, { signal }), api.matching(b.run, b.seq, b.index, q, { signal }), api.dn(b.run, b.seq, b.index, q, { signal })])
        .then(([funnel, matching, dn]) => ({ funnel, matching, dn }));
    p.then((d) => {
      if (signal.aborted || bundle !== b) return;
      reset();
      if (d.run) renderRun(b, d.run); else renderFrame(b, d);
    }).catch((err) => {
      if (isAbortError(err)) return;
      reset();
      content.append(errorBox(err, () => load()));
    });
  };

  // ------------------------------------------------------------------ frame view
  /** @param {FrameBundle} b @param {any} d */
  const renderFrame = (b, d) => {
    const pal = palette();
    const f = d.funnel;
    const mem = f.memory || {};
    const near = (f.near_threshold || []).map((/** @type {any} */ x) => [
      h('button', { class: 'link', onclick: () => { applyPick(ctx, b, { type: 'det', id: x.det_id }); ctx.navigate('explain'); } }, `det ${x.det_id}`),
      `s${x.slot}`, fmt(x.score, 3), x.status, (x.logit_margin_to_thr >= 0 ? '+' : '') + fmt(x.logit_margin_to_thr, 3)]);
    content.append(card('Top-k funnel', [
      funnelView(f.stages),
      kv([['score threshold (analysis / model)', `${f.score_threshold} / ${f.model_score_threshold ?? '—'}`], ['k', String(f.k)],
        ...(f.status_counts ? [['TP / FP / FN', `${f.status_counts.tp} / ${f.status_counts.fp} / ${f.status_counts.fn}`]] : []),
        ['memory kept', mem.available ? `${mem.kept} of ${mem.memory_size}` : 'no temporal memory'],
        ['kept only by the active-track boost', mem.kept_by_boost !== undefined ? `${mem.kept_by_boost} (FP now: ${mem.kept_by_boost_fp_now})` : 'not captured (explain_topk)'],
        ...(mem.track_decisions ? [['track decisions', Object.entries(mem.track_decisions).map(([k, v]) => `${k} ${v}`).join(' · ')]] : [])]),
      near.length ? h('div', null, h('div', { class: 'section-title' }, 'Detections nearest the score threshold'), simpleTable(['det', 'slot', 'score', 'status', 'logit margin'], near, { cls: 'compact num-right' })) : null,
      h('div', { class: 'hint' }, f.measured ? 'Measured from post.topk_keep / mem.* (explain_topk).' : 'Top-k derived from the decoded detections; memory from memory_selected_slots. Capture explain_topk for the measured funnel and the boost.'),
    ], { kind: 'observation', subtitle: `${b.seq}/${b.index}` }));

    if (f.score_hist_by_group) {
      const host = h('div');
      const sh = normaliseHists(f.score_hist_by_group);
      content.append(card('Final score distribution per slot group', [host, h('div', { class: 'hint' }, 'Share of slots per score bin (all N slots).')], { kind: 'observation' }));
      const c = createChart(host, 'line', { xLabels: f.hist_edges.slice(0, -1).map((/** @type {number} */ e) => e.toFixed(2)), series: Object.entries(sh).map(([g, v], k) => ({ name: g, values: v, color: [pal.learned, pal.memory, pal.radar, pal.otherSlot][k % 4] })), yMin: 0, fmt: (/** @type {number} */ v) => fmtPct(v, 0) }, { height: 150 });
      bag.push(() => c.destroy());
    }

    // Hungarian
    const m = d.matching;
    if (!m.available) content.append(missingCard(m, 'Hungarian assignment'));
    else {
      const A = assignmentCells(m.matrix);
      const tbl = h('table', { class: 'xi-heat' },
        h('thead', null, h('tr', null, h('th', null, 'slot \\ GT'), ...A.cols.map((/** @type {any} */ g) => h('th', { title: `gt ${g.id} (${b.model.classes[g.cls] || g.cls}); winner per layer ${g.winner_per_layer.join(', ')}`, style: `color:${classColor(g.cls ?? 0, pal)}` }, String(g.id))))),
        h('tbody', null, ...A.rows.map((/** @type {any} */ r, /** @type {number} */ i) => h('tr', null,
          h('th', { class: 'mono', title: `${r.kind} slot; status ${r.status || 'not decoded'}; score ${fmt(r.score)}` },
            h('button', { class: 'link', onclick: () => applyPick(ctx, b, { type: 'query', id: r.slot }) }, `s${r.slot}`), r.status ? h('span', { class: `badge badge-${r.status.toLowerCase()}` }, r.status) : null),
          ...A.cells[i].map((c) => h('td', {
            class: c && c.assigned ? 'xi-assigned' : '',
            style: c ? `background:${withAlpha(pal.accent, 0.08 + 0.75 * (1 - c.t))}` : '',
            title: c ? `total ${fmt(c.v, 3)}${c.assigned ? ' (assigned)' : ''}\n` + Object.entries(c.terms).map(([k, v]) => `${k} ${fmt(/** @type {number} */ (v), 3)}`).join('\n') : 'not stored',
          }, c ? fmt(c.v, 1) : ''))))));
      const sw = m.switches || {};
      content.append(card(`Hungarian assignment (last layer L${m.matrix.layer})`, [
        h('div', { class: 'xi-heat-wrap' }, tbl),
        h('div', { class: 'hint' }, `Cells: total matching cost (darker = cheaper), outlined = assigned. Terms: ${m.term_names.join(', ')} + bias. ${m.note || ''}`),
        simpleTable(['layers', 'slots whose assignment changed'], (sw.per_layer_pair || []).map((/** @type {any} */ p) => [`L${p.from} → L${p.to}`, String(p.changed)]), { cls: 'compact num-right' }),
        h('div', { class: 'hint' }, `${sw.gts_with_winner_change ?? 0} of ${sw.num_gts ?? 0} GTs change their winning slot across layers.`),
      ], { kind: 'observation', subtitle: `${A.rows.length} slots × ${A.cols.length} GTs` }));
    }

    // DN
    const dn = d.dn;
    if (!dn.available) content.append(missingCard(dn, 'DN replay'));
    else {
      const host = h('div', { class: 'mini-bev', style: 'height:320px' });
      const rows = dnRows(dn.summary);
      content.append(card('DN replay: noisy reference → prediction (BEV)', [host,
        h('div', { class: 'hint' }, 'Segments from the noisy DN reference (dot) to the last-layer prediction (ring), coloured by noise group; GT boxes outlined. Negatives (rejection queries) hidden.'),
        rows.length ? simpleTable(['class', ...dn.summary.bins, 'per layer (m)'], rows.map((r) => [r.cls, ...r.cells.map((c) => (c.n ? `${fmt(c.err, 2)} m (n=${c.n})` : '—')), r.perLayer.map((/** @type {number} */ v) => fmt(v, 2)).join(' → ')]), { cls: 'compact num-right' }) : null,
        h('div', { class: 'hint' }, `Error = BEV centre distance of the prediction to its source GT, per noise bin of the input. Negatives: ${dn.summary.negatives.n}, mean last-layer score ${fmt(dn.summary.negatives.mean_score_last, 3)}.`),
      ], { kind: 'observation', subtitle: `${dn.num_queries} DN queries` }));
      const bev = new BevCanvas(host, { rings: false });
      bag.push(() => bev.destroy());
      const s = ctx.store.getState();
      const items = /** @type {any[]} */ (frameBevItems(b, s, { dim: true, dupLinks: false }));
      const gcol = [pal.tp, pal.warn, pal.fp];
      for (const sg of dnSegments(dn.queries)) {
        const c = gcol[sg.group % gcol.length];
        items.push({ kind: 'line', points: [sg.from, sg.to], stroke: c, width: 1.2, alpha: 0.8 });
        items.push({ kind: 'point', x: sg.from[0], y: sg.from[1], r: 2.5, fill: c });
        items.push({ kind: 'point', x: sg.to[0], y: sg.to[1], r: 3, stroke: c, shape: 'ring', pick: { type: 'gt', id: sg.gt }, label: '' });
      }
      bev.setItems(items);
      requestAnimationFrame(() => bev.setView({ cx: 30, cy: 0, scale: 4 }, { silent: true }));
    }
  };

  // ------------------------------------------------------------------ FP clusters (W20)
  /** @param {string} run @param {any} row */
  const clusterCohort = async (run, row) => {
    const eapi = new EvidenceApi(ctx.client);
    try {
      const dv = datasetForRun(await eapi.datasets(), run);
      if (!dv) { toast(`Run ${run} is not in any evidence dataset: materialise it in Weak spots & queries first`, 'error'); return; }
      const title = `FP cluster ${row.rank}: ${row.label}`;
      const body = cohortFromFps(row.members, run, title);
      const c = await eapi.saveCohort(dv, cohortIdFor('fp_cluster', `${run}_${row.id}`), body);
      Object.assign(ctx.tabState('cohorts'), { source: 'evidence', dv, view: 'metrics', where: body.where, fpWhere: body.fp_where, fpMode: 'predicate', cohortTitle: title, models: [run, ''] });
      toast(`Saved cohort ${c.id} (${body.n} FPs${body.truncated ? ', truncated' : ''}) in ${dv}`);
      ctx.navigate('cohorts');
    } catch (e) {
      toast(String(/** @type {any} */ (e).message || e), 'error');
    }
  };

  /** @param {FrameBundle} b */
  const clusterCard = (b) => {
    const ld = loading('Clustering the FPs by trace signature…');
    const host = h('div', null, ld);
    const c = card('FP clusters by trace signature', host, { kind: 'correlation', subtitle: 'W20' });
    c.style.gridColumn = '1 / -1';
    // W32: signatures and clusters are background jobs; show their progress in the loading line
    const onJob = (/** @type {any} */ j) => { if (ld.lastChild) ld.lastChild.textContent = `${jobLabel(j)}: ${jobProgressText(j)}`; };
    api.clusters(b.run, th(), { onJob }).then((res) => {
      if (bundle !== b) return;
      clear(host);
      const rows = clusterRows(res);
      const P = res.planted;
      host.append(...[
        h('div', { class: `xp-verdict ${res.explain_captured ? 'xp-measured' : 'xp-hypothesis'}` },
          `${res.n_fp} FPs in ${res.n_clusters} clusters (merge threshold ${res.threshold}); ${res.kind_counts.measured} measured, ${res.kind_counts.hypothesis} hypothesis-only top factors.`,
          P ? ` Planted causes: min purity ${Math.round(100 * P.min_purity)}%, mean completeness ${Math.round(100 * P.mean_completeness)}%.` : ''),
        res.explain_captured ? null : h('div', { class: 'hint xp-hypothesis-text' }, res.label),
        rows.length ? h('div', { class: 'xi-heat-wrap' }, simpleTable(['#', 'cluster', 'FPs', 'share', 'measured', 'context', 'examples', ...(P ? ['planted'] : []), ''], rows.map((r) => [
          String(r.rank), h('span', { title: r.id }, r.label), String(r.n),
          h('span', { class: 'xp-sim' }, h('span', { class: 'xp-sim-bar' }, h('span', { style: `width:${r.pct}%` })), `${r.pct}%`),
          `${Math.round(100 * (r.measured || 0))}%`, h('span', { class: 'hint' }, r.context),
          h('span', { style: 'display:inline-flex;flex-wrap:wrap;gap:2px 8px' }, ...r.examples.map((/** @type {any} */ e) => h('button', { class: 'link', title: `${e.why}: open in FP Backtrace`, onclick: () => ctx.navigate('explain', e.patch) }, e.why.split(' ')[0]))),
          ...(P ? [r.planted ? `${r.planted}${r.purity !== null ? ` (purity ${Math.round(100 * r.purity)}%)` : ''}` : '—'] : []),
          h('button', { class: 'btn btn-sm', title: 'Save the cluster\'s FPs as a cohort (Weak spots & queries)', onclick: () => clusterCohort(b.run, r) }, 'cohort')]), { cls: 'compact' })) : empty('No FPs'),
        h('div', { class: 'hint' }, `Signatures: ${res.signature_version}, ${res.cache && res.cache.hit ? 'cached' : 'computed'}. Clusters = (top factor, dominant sensor, slot group, near-GT bucket) groups merged by average signature distance; examples: highest score, longest-lived, median score, typical. features/fp_population.md.`)].filter(Boolean));
    }).catch((err) => {
      if (isAbortError(err)) return;
      clear(host);
      host.append(errorBox(err));
    });
    return c;
  };

  // ------------------------------------------------------------------ run view
  /** @param {FrameBundle} b @param {any} R */
  const renderRun = (b, R) => {
    const pal = palette();
    const F = R.funnel;
    content.append(card('Run funnel (per frame)', [
      funnelView([{ stage: 'slots', label: 'slots', n: Math.round(F.per_frame.slots) }, { stage: 'topk', label: 'top-k', n: Math.round(F.per_frame.topk) },
        { stage: 'output', label: 'output', n: Math.round(F.per_frame.output) }, { stage: 'above_thr', label: `score ≥ ${R.params.score_thr}`, n: Math.round(F.per_frame.above_thr) }]),
      kv([['frames', `${R.frames_used} of ${R.frames_total}`], ...(R.has_gt ? [['TP / FP / FN per frame', `${F.per_frame.tp} / ${F.per_frame.fp} / ${F.per_frame.fn}`]] : []),
        ['computed', `${R.compute_s} s${R.cache && R.cache.hit ? ' (cached)' : ''}`]]),
    ], { kind: 'correlation' }));
    const M = R.memory;
    content.append(card('Memory keep and the active-track boost', M.available ? kv([
      ['memory kept (total)', String(M.kept)], ['kept only by the boost', M.measured ? `${M.kept_by_boost} (${fmtPct(M.kept_by_boost_rate)})` : 'not captured (explain_topk)'],
      ...(R.has_gt ? [['FPs from memory slots', `${M.fp_memory} of ${M.fp_total}`], ['FPs whose parent was kept by boost', M.measured ? `${M.fp_parent_kept_by_boost} (${fmtPct(M.kept_by_boost_fp_share)} of all FPs)` : '—'],
        ['boost-kept slots that are FPs next frame', M.measured ? `${M.boosted_next_frame_fp} (${fmtPct(M.boosted_next_frame_fp_rate)})` : '—']] : []),
    ]) : empty('No temporal memory'), { kind: 'correlation' }));

    // factors + planted
    const FF = R.fp_factors;
    if (FF.available && FF.top_factor.length) {
      const rows = factorDistribution(FF.top_factor);
      const host = h('div');
      content.append(card('What drives the FPs: top factor per FP', [host, h('div', { class: 'hint' }, `${FF.traced} FPs traced (light traces, no sensor evidence). Bar = share of FPs; dark part = measured top factor, light = rule-based (hypothesis).`)], { kind: 'correlation' }));
      const c = createChart(host, 'bar', { labels: rows.map((r) => r.code), horizontal: true, stacked: true, fmt: (/** @type {number} */ v) => String(Math.round(v)),
        series: [{ name: 'measured', values: rows.map((r) => r.measured), color: pal.accent }, { name: 'hypothesis', values: rows.map((r) => r.n - r.measured), color: withAlpha(pal.warn, 0.7) }] }, { height: 18 * rows.length + 20 });
      bag.push(() => c.destroy());
    } else content.append(missingCard(FF, 'Top factor per FP'));
    if (R.has_gt) content.append(clusterCard(b));
    const P = plantedRows(R.planted);
    if (P.length) {
      content.append(card('Planted causes recovered by the backtrace (synthetic)', [
        h('div', { class: 'xp-verdict xp-measured' }, `${R.planted.top1} of ${R.planted.n} planted FPs (${fmtPct(R.planted.top1_rate)}) have the planted cause as top factor; top-2: ${R.planted.top2}.`),
        simpleTable(['planted cause', 'expected factor', 'n', 'top-1', 'top-2', 'rate', 'confused with'], P.map((r) => [r.cause, r.factor, String(r.n), String(r.top1), String(r.top2), fmtPct(r.rate), r.confused || '—']), { cls: 'compact num-right' }),
      ], { kind: 'observation' }));
    }

    // scores / logits
    const host = h('div');
    content.append(card('Final score per slot group (share of slots)', [host], { kind: 'correlation' }));
    const sh = normaliseHists(R.scores.by_group);
    const c1 = createChart(host, 'line', { xLabels: R.scores.edges.slice(0, -1).map((/** @type {number} */ e) => e.toFixed(2)), series: Object.entries(sh).map(([g, v], k) => ({ name: g, values: v, color: [pal.learned, pal.memory, pal.radar, pal.otherSlot][k % 4] })), yMin: 0, fmt: (/** @type {number} */ v) => fmtPct(v, 0) }, { height: 150 });
    bag.push(() => c1.destroy());
    if (R.scores.logits_by_group) {
      const hl = h('div');
      content.append(card('Final max logit per slot group (share of slots)', [hl], { kind: 'correlation' }));
      const lh = normaliseHists(R.scores.logits_by_group);
      const c2 = createChart(hl, 'line', { xLabels: R.scores.logit_edges.slice(0, -1).map((/** @type {number} */ e) => e.toFixed(1)), series: Object.entries(lh).map(([g, v], k) => ({ name: g, values: v, color: [pal.learned, pal.memory, pal.radar, pal.otherSlot][k % 4] })), yMin: 0, fmt: (/** @type {number} */ v) => fmtPct(v, 0) }, { height: 150 });
      bag.push(() => c2.destroy());
    } else content.append(missingCard({ needs: 'explain_logits' }, 'Logit distribution'));

    // contributions
    const C = R.contrib;
    if (C.available) {
      for (const [st, x] of Object.entries(C.by_status)) {
        const hh = h('div');
        const g = flattenGrid(x.mean);
        content.append(card(`Contribution share per layer × map · ${st} (n=${x.n})`, [hh, h('div', { class: 'legend' }, ...Object.entries(x.groups.mean).map(([k, v]) => h('span', { class: 'legend-item' }, h('span', { class: 'legend-swatch', style: `background:${groupColor(k, pal)}` }), `${k} ${fmtPct(/** @type {number} */ (v), 0)}`)))],
          { kind: 'correlation', subtitle: 'mean signed share of the cross-attention update (q.layer.contrib)' }));
        const ch = createChart(hh, 'heat', { rows: g.rows, cols: g.cols, values: g.values, vmin: Math.min(0, g.lo), vmax: g.hi, showValues: true, fmt: (/** @type {number} */ v) => (100 * v).toFixed(0),
          color: (/** @type {number} */ t) => withAlpha(pal.accent, 0.1 + 0.85 * t), rowLabels: Array.from({ length: g.rows }, (_, l) => `L${l}`), colLabels: R.maps,
          tip: (/** @type {number} */ r, /** @type {number} */ c, /** @type {number} */ v) => `L${r} ${R.maps[c]}: ${(100 * v).toFixed(1)}%` }, { height: 26 * g.rows + 30 });
        bag.push(() => ch.destroy());
      }
      const grp = C.groups;
      content.append(card('Contribution share by class and distance (last layer, sensor groups)', [
        simpleTable(['status', 'class', 'n', ...grp], C.by_class.map((/** @type {any} */ r) => [r.status, r.key, String(r.n), ...grp.map((/** @type {string} */ k) => fmtPct(r[k], 0))]), { cls: 'compact num-right' }),
        simpleTable(['status', 'distance', 'n', ...grp], C.by_distance.map((/** @type {any} */ r) => [r.status, r.key, String(r.n), ...grp.map((/** @type {string} */ k) => fmtPct(r[k], 0))]), { cls: 'compact num-right' }),
      ], { kind: 'correlation' }));
    } else content.append(missingCard(C, 'Contribution shares'));
    if (R.oob.available) {
      const hh = h('div');
      const g = flattenGrid(R.oob.rate);
      content.append(card(`Out-of-map sampling rate per layer × map (n=${R.oob.n} detections ≥ thr)`, [hh, h('div', { class: 'hint' }, 'Share of sampling points outside the map (zero padding). For cameras: projection outside the image (F-10: out-of-view cameras still add a constant).')], { kind: 'correlation' }));
      const ch = createChart(hh, 'heat', { rows: g.rows, cols: g.cols, values: g.values, vmin: 0, vmax: 1, showValues: true, fmt: (/** @type {number} */ v) => (100 * v).toFixed(0),
        color: (/** @type {number} */ t) => withAlpha(pal.warn, 0.08 + 0.85 * t), rowLabels: Array.from({ length: g.rows }, (_, l) => `L${l}`), colLabels: R.maps }, { height: 26 * g.rows + 30 });
      bag.push(() => ch.destroy());
    } else content.append(missingCard(R.oob, 'OOB rates'));

    // matching
    const Mt = R.matching;
    if (Mt.available) {
      const hh = h('div');
      content.append(card('Hungarian: assignment switches and cost terms', [
        kv([['slots changing assignment per frame', String(Mt.slots_changed_per_frame)], ['GTs whose winner changes across layers', fmtPct(Mt.gts_with_winner_change_share)],
          ['switches per layer pair (run total)', Mt.switches_per_layer_pair.map((/** @type {number} */ v, /** @type {number} */ i) => `L${i}→L${i + 1}: ${v}`).join(' · ')]]),
        hh, h('div', { class: 'hint' }, 'Histograms of each weighted cost term over the assigned (slot, GT) pairs at the last layer.')], { kind: 'correlation' }));
      for (const [nm, x] of Object.entries(Mt.cost_hist_assigned_last_layer)) {
        const e = /** @type {any} */ (x);
        const w = (e.hi - e.lo) / e.counts.length;
        const ch = createChart(hh, 'bar', { labels: e.counts.map((/** @type {number} */ _c, /** @type {number} */ i) => fmt(e.lo + (i + 0.5) * w, 2)), series: [{ name: nm, values: e.counts, color: pal.accent }] }, { height: 90, title: `${nm} (mean ${fmt(e.mean, 3)}, n=${e.n})` });
        bag.push(() => ch.destroy());
      }
    } else content.append(missingCard(Mt, 'Hungarian matching'));

    // DN
    const D = R.dn;
    if (D.available) {
      const hh = h('div');
      const rows = dnRows(D);
      content.append(card('DN: prediction error vs input noise per class', [hh,
        simpleTable(['class', ...D.bins, 'per layer (m)'], rows.map((r) => [r.cls, ...r.cells.map((c) => (c.n ? `${fmt(c.err, 2)} (n=${c.n})` : '—')), r.perLayer.map((/** @type {number} */ v) => fmt(v, 2)).join(' → ')]), { cls: 'compact num-right' }),
        h('div', { class: 'hint' }, `Last-layer BEV centre error (m) of positive DN queries per noise bin. Negatives: ${D.negatives.n}, mean last-layer score ${fmt(D.negatives.mean_score_last, 3)}.`)], { kind: 'correlation' }));
      const ch = createChart(hh, 'line', { xLabels: D.bins, series: rows.map((r, k) => ({ name: r.cls, values: r.cells.map((c) => c.err), color: classColor(k, pal) })), yMin: 0, points: true, fmt: (/** @type {number} */ v) => v.toFixed(2) }, { height: 160 });
      bag.push(() => ch.destroy());
    } else content.append(missingCard(D, 'DN error vs noise'));
    const caps = R.capability_frames || {};
    content.append(card('Capabilities seen in the aggregated frames', kv(Object.entries(caps).map(([k, v]) => [k, v ? badge(`${v} frames`, 'tp') : badge('not captured', 'neutral')])), { kind: 'observation' }));
  };

  const watcher = watchFrame(ctx, (b) => {
    const runChanged = !bundle || bundle.run !== b.run;
    bundle = b;
    renderToolbar();
    if (ts.view === 'frame' || runChanged || !content.childElementCount) load();
  }, { tensors: false, onState: (st, err) => overlay.set(st, err) });
  return {
    unmount() {
      watcher.dispose();
      if (ctl) ctl.abort();
      bag.forEach((f) => f());
    },
  };
}
