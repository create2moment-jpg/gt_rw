// @ts-check
/**
 * Explain (FP backtrace) tab: for one detection, the ordered evidence chain of design section 3 (links 1-11) as a
 * vertical timeline, the ranked contributing factors, and the views that support them: contribution waterfall,
 * ablation bars, layer sparkline, BEV mini-map + camera thumbnails with the sample points, Hungarian panel (this slot
 * vs the winner of the nearest GT), funnel position, clickable memory lineage and sensor evidence.
 *
 * Target: the store's selected detection of this frame, else the selected query slot, else the highest-score FP.
 * Measured evidence (captured tensors, ablations, metric matching) and hypotheses (rules) are styled differently;
 * missing links say which capture flag would provide them. Backend: /api/x/explain/ (ext/explain.py).
 *
 * W20 "Similar FPs" card: FPs of the run ranked by trace-signature distance, the target's FP cluster, "open as cohort"
 * (saved cohort in Query & Cohorts). W21 "Diff vs run B" mode: the same object aligned in the global run B and the
 * evidence chain diffed link by link ("what changed", ranked by magnitude). Compare's improved / regressed rows hand
 * over to this mode (tab state: mode 'diff', bDet + bFor).
 */
import { h, clear, fmt, fmtVec, isAbortError } from '../../core/util.js';
import { palette, statusColor } from '../../core/colors.js';
import { card, empty, errorBox, loading, badge, kv, simpleTable, segmented, toast } from '../../components/ui.js';
import { samplingCard } from '../../components/evidence.js';
import { className } from '../../core/frameIndex.js';
import { watchFrame, stateOverlay, nextEmpty, applyPick, slotBadge } from '../_shared.js';
import { ExplainApi } from './explain_api.js';
import {
  ablationRows, cutPosition, deepLinkPatch, factorRows, fpList, groupTotals, kindClass, kindCounts, lineageNodes,
  needsText, pickDetection, stepFp, waterfallSteps,
} from './explain_logic.js';
import { cutStrip, factorList, funnelView, groupColor, lineageChain, marginTable, signedBarsView, sparkView, waterfallView } from './explain_views.js';
import { cohortFromFps, cohortIdFor, datasetForRun, diffQuery, diffRows, similarRows } from './explain_population.js';
import { EvidenceApi } from './cohorts_api.js';
import { patchStripCard, patchesRelevant } from './patches.js';

/** @typedef {import('../registry.js').AppContext} AppContext */
/** @typedef {import('../../api/data.js').FrameBundle} FrameBundle */

const LINK_NUM = { outcome: 1, output: 2, origin: 3, layers: 4, looked: 5, saw: 6, talked: 7, matching: 8, memory: 9, sensors: 10, verdict: 11 };

/** @param {HTMLElement} root @param {AppContext} ctx */
export function mount(root, ctx) {
  const ts = ctx.tabState('explain');
  ts.mode = ts.mode || 'trace';
  const api = new ExplainApi(ctx.client.base || '');
  /** @type {FrameBundle | null} */
  let bundle = null;
  /** @type {any} */
  let trace = null;
  /** @type {Array<() => void>} */
  let bag = [];
  /** @type {AbortController | null} */
  let ctl = null;
  const toolbar = h('div', { class: 'tab-toolbar' });
  const head = h('div', { class: 'xp-head' });
  const timeline = h('div', { class: 'xp-timeline' });
  const side = h('div', { class: 'xp-side' });
  const grid = h('div', { class: 'xp-grid' }, timeline, side);
  const body = h('div', { class: 'tab-body tab-scroll' }, head, grid);
  root.append(h('div', { class: 'tab explain' }, toolbar, body));
  const overlay = stateOverlay(body, () => watcher.reload(), () => nextEmpty(ctx, 'capture'));

  const th = () => {
    const f = ctx.store.getState().filters;
    return { score_thr: f.scoreThr, dist_thr: f.distThr };
  };
  const hasGtGuess = () => !!(bundle && ((bundle.frame.gt || []).length || (trace && trace.has_gt)));

  /** Which detection / slot to explain. */
  const target = () => {
    const s = ctx.store.getState();
    if (!bundle) return null;
    const dets = bundle.frame.detections || [];
    if (s.selectedDet !== null && dets.some((/** @type {any} */ d) => d.id === s.selectedDet)) return { det: s.selectedDet, slot: null };
    if (s.selectedQuery !== null && s.selectedQuery >= 0 && s.selectedQuery < bundle.model.numSlots) {
      const d = bundle.fi.detBySlot.get(s.selectedQuery);
      return d ? { det: d.id, slot: null } : { det: null, slot: s.selectedQuery };
    }
    const id = pickDetection(bundle.frame, null, s.filters.scoreThr, hasGtGuess());
    return id === null ? null : { det: id, slot: null };
  };

  const renderToolbar = () => {
    clear(toolbar);
    if (!bundle) return;
    const s = ctx.store.getState();
    const b = bundle;
    const fps = fpList(b.frame, s.filters.scoreThr, hasGtGuess());
    const cur = trace && trace.detection ? trace.detection.id : null;
    const sel = /** @type {HTMLSelectElement} */ (h('select', { class: 'select', 'aria-label': 'Detection to explain', onchange: (/** @type {Event} */ e) => {
      const v = /** @type {HTMLSelectElement} */ (e.target).value;
      if (v !== '') applyPick(ctx, b, { type: 'det', id: Number(v) });
    } },
    h('option', { value: '' }, fps.length ? `${hasGtGuess() ? 'FPs' : 'detections ≥ thr'} (${fps.length})` : 'no FPs in this frame'),
    ...fps.slice(0, 200).map((/** @type {any} */ d) => h('option', { value: String(d.id), selected: d.id === cur }, `det ${d.id} · ${className(b.model.classes, d.cls)} · ${d.score.toFixed(3)} · slot ${d.query}`))));
    const detIn = /** @type {HTMLInputElement} */ (h('input', { type: 'number', class: 'num', min: '0', step: '1', style: 'width:70px', placeholder: 'det', value: cur ?? '', 'aria-label': 'Detection id' }));
    detIn.addEventListener('change', () => { const v = Number(detIn.value); if (Number.isInteger(v) && b.fi.detById.has(v)) applyPick(ctx, b, { type: 'det', id: v }); });
    const go = (/** @type {number} */ dlt) => { const id = stepFp(fps, cur, dlt); if (id !== null) applyPick(ctx, b, { type: 'det', id }); };
    const rb = s.runB && s.runB !== b.run ? s.runB : null;
    toolbar.append(
      segmented([{ value: 'trace', label: 'trace' }, { value: 'diff', label: rb ? `diff vs ${rb}` : 'diff vs run B' }], ts.mode, (v) => {
        if (v === 'diff' && !rb) { toast('Pick a run B in the header (global run B) to diff against', 'error'); renderToolbar(); return; }
        ts.mode = v; renderToolbar(); load();
      }, 'Explain mode'),
      h('span', { class: 'fb-label' }, 'explain'), sel, detIn,
      h('button', { class: 'btn btn-sm', title: 'Previous FP (higher score)', onclick: () => go(-1) }, '◀ FP'),
      h('button', { class: 'btn btn-sm', title: 'Next FP (lower score)', onclick: () => go(1) }, 'FP ▶'),
      h('button', { class: 'btn btn-sm', title: 'Explain the highest-score FP of the frame', onclick: () => { const id = pickDetection(b.frame, null, s.filters.scoreThr, hasGtGuess()); if (id !== null) applyPick(ctx, b, { type: 'det', id }); } }, 'top FP'),
      h('span', { class: 'spacer' }),
      h('span', { class: 'xp-legend' }, h('span', { class: 'xp-chip xp-measured' }, 'measured'), h('span', { class: 'xp-chip xp-hypothesis' }, 'hypothesis'), h('span', { class: 'xp-chip xp-missing' }, 'missing')),
    );
  };

  const load = () => {
    if (!bundle) return;
    const b = bundle;
    const t = target();
    bag.forEach((f) => f()); bag = [];
    clear(head); clear(timeline); clear(side);
    if (!t) {
      trace = null;
      renderToolbar();
      timeline.append(empty('Nothing to explain', 'This frame has no detections. Step to another frame.'));
      return;
    }
    if (ctl) ctl.abort();
    ctl = new AbortController();
    const signal = ctl.signal;
    const st = ctx.store.getState();
    const runB = st.runB && st.runB !== b.run ? st.runB : null;
    if (ts.mode === 'diff' && runB) {
      timeline.append(loading(`Aligning the object in ${runB} and diffing the evidence chains…`));
      const hand = ts.bFor && ts.bFor.run === b.run && ts.bFor.runB === runB && ts.bFor.seq === b.seq && ts.bFor.frame === b.index && ts.bFor.det === t.det ? ts.bDet : null;
      api.diff(b.run, b.seq, b.index, diffQuery(t, runB, hand, th()), { signal }).then((d) => {
        if (signal.aborted || bundle !== b) return;
        trace = null;
        renderToolbar();
        renderDiff(d);
      }).catch((err) => {
        if (isAbortError(err)) return;
        clear(timeline);
        timeline.append(errorBox(err, () => load()));
      });
      return;
    }
    if (ts.mode === 'diff') ts.mode = 'trace';
    timeline.append(loading('Tracing back…'));
    api.trace(b.run, b.seq, b.index, { ...(t.det !== null ? { det: t.det } : { slot: t.slot }), ...th() }, { signal }).then((tr) => {
      if (signal.aborted || bundle !== b) return;
      trace = tr;
      renderToolbar();
      render();
    }).catch((err) => {
      if (isAbortError(err)) return;
      clear(timeline);
      timeline.append(errorBox(err, () => load()));
    });
  };

  /** @param {any} dl */
  const deepBtn = (dl) => h('button', { class: 'btn btn-sm', title: `Open ${dl.label}`, onclick: () => ctx.navigate(dl.tab, deepLinkPatch(dl)) }, `${dl.label} →`);

  const render = () => {
    bag.forEach((f) => f()); bag = [];
    clear(head); clear(timeline); clear(side);
    if (!bundle || !trace) return;
    const b = bundle, tr = trace;
    const pal = palette();
    const s = ctx.store.getState();
    const links = tr.links || [];
    const by = Object.fromEntries(links.map((/** @type {any} */ l) => [l.id, l]));
    const kc = kindCounts(links);
    const det = tr.detection;
    // ---- header: what is being explained + verdict
    const top = (tr.factors || [])[0];
    head.append(h('div', { class: 'xp-target' },
      h('span', { class: 'xp-title' }, det ? `Detection ${det.id}` : `Slot ${tr.slot} (not decoded)`),
      badge(tr.status, (tr.status || 'neutral').toLowerCase()),
      det ? h('span', null, `${className(b.model.classes, det.cls)} · score ${fmt(det.score, 3)} · `) : null,
      slotBadge(tr.slot, b.model.profile),
      h('span', { class: 'hint' }, ` frame ${b.seq}/${b.index} · ${kc.measured} measured, ${kc.hypothesis} hypothesis, ${kc.missing} missing links`),
      tr.planted ? h('span', { class: `badge ${tr.planted.recovered ? 'badge-tp' : 'badge-fp'}`, title: `synthetic run: this FP was planted with cause "${tr.planted.cause}" (${tr.planted.note})` },
        `planted: ${tr.planted.cause} · ${tr.planted.recovered ? 'recovered' : 'not top-1'}`) : null));
    head.append(card('Verdict: contributing factors', [
      top ? h('div', { class: `xp-verdict ${kindClass(top.kind)}` }, h('b', null, top.label), ` — ${top.summary}`) : empty('No factor computed'),
      factorList(factorRows(tr.factors || []), 6),
      tr.next_checks && tr.next_checks.length ? h('div', null, h('div', { class: 'section-title' }, 'Next checks'), h('ul', { class: 'xp-list' }, ...tr.next_checks.map((/** @type {string} */ c) => h('li', null, c)))) : null,
      tr.findings && tr.findings.length ? h('div', null, h('div', { class: 'section-title' }, 'Related findings (context, not proof)'),
        h('ul', { class: 'xp-list' }, ...tr.findings.map((/** @type {any} */ f) => h('li', { title: f.ref }, h('span', { class: 'mono' }, f.id), ` ${f.title || ''} `, h('span', { class: 'dim' }, `(${f.source}${f.status ? ', ' + f.status : ''})`))))) : null,
      h('div', { class: 'hint' }, 'Weights compare factors within this trace. Measured = ablation / contribution / matching / captured tensors; hypothesis = a rule on observations.'),
    ], { kind: top && top.kind === 'measured' ? 'observation' : 'hypothesis', subtitle: `${(tr.factors || []).length} factor(s)` }));

    if (det) head.append(similarCard(b, tr));

    // ---- timeline
    for (const l of links) {
      if (l.id === 'verdict') continue;
      const extra = linkBody(l, tr, b, s, pal);
      timeline.append(h('section', { class: `xp-link ${kindClass(l.kind)}` },
        h('div', { class: 'xp-num' }, String(LINK_NUM[/** @type {keyof typeof LINK_NUM} */ (l.id)] || '')),
        h('div', { class: 'xp-link-body' },
          h('div', { class: 'xp-link-head' }, h('span', { class: 'xp-link-title' }, l.title), h('span', { class: `xp-chip ${kindClass(l.kind)}` }, l.kind),
            ...(l.deep_links || []).map(deepBtn)),
          h('div', { class: 'xp-summary' }, l.summary),
          extra,
          l.needs && l.needs.length ? h('div', { class: 'xp-needs hint' }, 'needs: ', needsText(l.needs)) : null)));
    }

    // ---- side views
    const saw = by.saw ? by.saw.data : null;
    const w = waterfallSteps(saw);
    if (w) {
      const host = h('div');
      const tot = groupTotals(w);
      side.append(card('Contribution waterfall (per layer and map)', [host,
        h('div', { class: 'legend' }, ...Object.keys(tot).map((g) => h('span', { class: 'legend-item' }, h('span', { class: 'legend-swatch', style: `background:${groupColor(g, pal)}` }), `${g} ${tot[g] >= 0 ? '+' : ''}${fmt(tot[g], 2)}`))),
        h('div', { class: 'hint' }, `Source: ${w.source}. Bars float from the running total; hatched/red-outlined bars are negative (the map pushed against the detection).`)],
      { kind: w.kind === 'measured' ? 'observation' : 'hypothesis', subtitle: w.unit }));
      bag.push(waterfallView(host, w));
    } else {
      side.append(card('Contribution waterfall', empty('No per-map data', 'Needs explain_contrib (exact shares) or capture level "detailed" (norms).'), { kind: 'observation' }));
    }
    const ab = saw ? saw.ablation : null;
    const rows = ablationRows(ab);
    if (rows.length) {
      const host = h('div');
      side.append(card('Ablations: Δscore', [host, h('div', { class: 'hint' }, `Base score ${fmt(ab.base_score, 3)}. Each ablation removes one input for this slot only and re-runs the head (x.ablate_score): measured.`)],
        { kind: 'observation', subtitle: `${rows.length} ablations` }));
      bag.push(signedBarsView(host, rows.map((r) => ({ label: r.name, value: r.delta, emphasis: r.group, note: r.shift !== null ? `centre shift ${fmt(r.shift, 2)} m` : '' }))));
    } else {
      side.append(card('Ablations', empty(ab && ab.reason ? ab.reason : 'No ablation capture', 'Needs explain_attrib (head-only replay for selected detections).'), { kind: 'observation' }));
    }
    // BEV mini-map + camera thumbnails (shared evidence component)
    if (b.tensors && b.tensors.has('q.layer.sample_point')) {
      const focus = [];
      const box = tr.box;
      focus.push({ center: box.center, size: box.size, yaw: box.yaw, color: statusColor(tr.status, pal) });
      const near = (by.outcome && by.outcome.data.nearest_gts) || [];
      for (const g of near.slice(0, 2)) {
        const gg = b.fi.gtById.get(g.id);
        if (gg && g.dist < 12) focus.push({ center: gg.center, size: gg.size, yaw: gg.yaw, color: pal.gt });
      }
      const mt = by.matching ? by.matching.data : null;
      if (mt && mt.winner_slot !== null && mt.winner_slot !== undefined && mt.winner_slot !== tr.slot) {
        const wd = b.fi.detBySlot.get(mt.winner_slot);
        if (wd && mt.gt && mt.gt.dist < 12) focus.push({ center: wd.center, size: wd.size, yaw: wd.yaw, color: pal.accent });
      }
      side.append(samplingCard(b, tr.slot, { layer: null, bag, store: ctx.store, client: ctx.client, focus, onPick: (p) => applyPick(ctx, b, p), allCameras: false, bevHeight: 300,
        title: 'Where it looked: sample points per layer (BEV + cameras)' }));
    } else {
      side.append(card('Where it looked', empty('No sample points', 'Needs capture level "detailed".'), { kind: 'observation' }));
    }
    // W23 "What it saw": feature patches at the sample points (layer x sensor), when the run has them
    if (patchesRelevant(b)) side.append(patchStripCard(ctx, b, tr.slot));
  };

  /**
   * Link-specific visual inside a timeline card.
   * @param {any} l @param {any} tr @param {FrameBundle} b @param {any} s @param {any} pal
   */
  const linkBody = (l, tr, b, s, pal) => {
    const d = l.data || {};
    switch (l.id) {
      case 'outcome': {
        const near = d.nearest_gts || [];
        if (!near.length) return null;
        return simpleTable(['GT', 'class', 'dist m', 'BEV IoU', ''], near.map((/** @type {any} */ g) => [
          h('button', { class: 'link', onclick: () => applyPick(ctx, b, { type: 'gt', id: g.id }) }, `gt ${g.id}`), g.class_name + (g.same_class ? '' : ' (other class)'),
          fmt(g.dist, 2), fmt(g.iou_bev, 2), g.ignore ? badge('ignore', 'ignored') : '']), { cls: 'compact num-right' });
      }
      case 'output':
        return h('div', null, cutStrip(cutPosition(d)), d.logits ? h('div', { class: 'hint' }, 'last-layer logits: ', b.model.classes.map((c, k) => `${c} ${fmt(d.logits[k], 2)}`).join(' · ')) : null);
      case 'origin': {
        const lin = by(tr, 'memory');
        const nodes = lineageNodes(d, lin, tr.index, tr.slot);
        const parts = [];
        if (nodes.length > 1) parts.push(lineageChain(nodes, (n) => ctx.store.set({ frame: n.index, selectedQuery: n.slot, selectedDet: null, selectedTrack: null, selectedGt: null })));
        parts.push(kv([['reference point', fmtVec(d.ref_point, 2)], ['track id', d.track_id === null || d.track_id === undefined ? '—' : String(d.track_id)],
          ...(d.lineage ? [['GT matched along lineage', d.lineage.gt_matched_along ? `yes (last at frame ${d.lineage.last_tp_frame})` : 'no'],
            ['kept by boost at', d.lineage.kept_by_boost_frames && d.lineage.kept_by_boost_frames.length ? d.lineage.kept_by_boost_frames.join(', ') : 'never']] : [])]));
        return h('div', null, ...parts);
      }
      case 'layers': {
        const ls = d.layers || [];
        const host = h('div');
        bag.push(sparkView(host, ls.map((/** @type {any} */ x) => x.score), s.filters.scoreThr, {
          xattn: ls.some((/** @type {any} */ x) => x.xattn_delta !== null && x.xattn_delta !== undefined) ? ls.map((/** @type {any} */ x) => x.xattn_delta) : null,
          sattn: ls.some((/** @type {any} */ x) => x.sattn_delta !== null && x.sattn_delta !== undefined) ? ls.map((/** @type {any} */ x) => x.sattn_delta) : null,
          cross: d.cross_layer }));
        return h('div', null, host, h('div', { class: 'hint' }, 'Line: score per layer (dashed = threshold). Bars: cross-attention (blue) and self-attention (purple) update size per layer.'));
      }
      case 'looked': {
        const pts = d.points || [];
        return simpleTable(['layer', 'sample (ego m)', 'valid cams', 'OOB maps'], pts.map((/** @type {any} */ p) => [
          `L${p.layer}`, fmtVec(p.point, 1), p.valid_cameras ?? '—', p.oob ? String(p.oob.reduce((/** @type {number} */ a, /** @type {number} */ v) => a + v, 0)) : '—']), { cls: 'compact' });
      }
      case 'saw': {
        const gd = d.group_drops || {};
        const gs = d.contrib && d.contrib.group_shares ? d.contrib.group_shares.mean : null;
        const ne = d.norm_excess_shares;
        const groups = Array.from(new Set([...Object.keys(gd), ...Object.keys(gs || {}), ...Object.keys(ne || {})]));
        if (!groups.length) return null;
        return simpleTable(['sensor', 'ablation drop', 'contribution share', 'norm excess (hyp.)'], groups.map((g) => [
          h('span', { style: `color:${groupColor(g, pal)}` }, g), gd[g] !== undefined ? fmt(gd[g], 3) : '—', gs && gs[g] !== undefined ? `${fmt(100 * gs[g], 0)}%` : '—', ne && ne[g] !== undefined ? `${fmt(100 * ne[g], 0)}%` : '—']), { cls: 'compact num-right' });
      }
      case 'talked': {
        const ps = (d.partners || []).filter((/** @type {any} */ p) => !p.self).slice(0, 6);
        if (!ps.length) return null;
        return simpleTable(['slot', 'weight', 'detection'], ps.map((/** @type {any} */ p) => [
          h('button', { class: 'link', onclick: () => applyPick(ctx, b, { type: 'query', id: p.slot }) }, `s${p.slot}${p.slot === d.competitor_slot ? ' (competitor)' : ''}`),
          fmt(p.w, 3), p.det_id !== null ? h('span', { style: `color:${statusColor(p.status, pal)}` }, `det ${p.det_id} ${p.status || ''} ${fmt(p.score)}`) : '—']), { cls: 'compact' });
      }
      case 'matching': {
        if (!d.available) return null;
        const parts = [];
        if (d.assignment_per_layer) parts.push(h('div', { class: 'hint' }, 'assigned GT per layer: ', d.assignment_per_layer.map((/** @type {any} */ a, /** @type {number} */ i) => `L${i} ${a === null ? '—' : 'gt ' + a}`).join(' · ')));
        const far = d.gt && d.gt.dist > 8;
        const t = far ? null : marginTable(d, tr.slot);
        if (t) parts.push(t, h('div', { class: 'hint' }, `Positive Δ = the winner was cheaper on that term. Decided by: ${d.margin && d.margin.decided_by ? d.margin.decided_by : '—'}.`));
        else if (d.self_won) parts.push(h('div', { class: 'hint' }, 'This slot itself wins the nearest GT.'));
        if (d.winner_detection) parts.push(h('div', { class: 'hint' }, `winner slot ${d.winner_slot} → det ${d.winner_detection.id} (${d.winner_detection.status}, score ${fmt(d.winner_detection.score)})`));
        return h('div', null, ...parts);
      }
      case 'memory': {
        const nx = d.next || [];
        return nx.length ? h('div', null, kv([['kept', d.kept ? `yes (position ${d.memory_position})` : 'no'], ['kept by boost', d.kept_by_boost === null || d.kept_by_boost === undefined ? '—' : d.kept_by_boost ? 'yes' : 'no'], ['boosted score', fmt(d.boosted_score, 3)]]),
          lineageChain(nx.map((/** @type {any} */ x) => ({ ...x, kind: 'memory', boost: false, current: false })), (n) => ctx.store.set({ frame: n.index, selectedQuery: n.slot, selectedDet: null, selectedTrack: null, selectedGt: null }))) : null;
      }
      case 'sensors': {
        const ss = d.sensors || {};
        const parts = [];
        if (Object.keys(ss).length) parts.push(simpleTable(['sensor', 'points', 'expected ≤', 'Doppler consistent', 'RCS max'], Object.entries(ss).map(([sid, v]) => [
          sid, String(v.points), v.expected_upper_bound !== undefined && v.expected_upper_bound !== null ? fmt(v.expected_upper_bound, 0) : '—',
          v.doppler_consistent_frac !== undefined && v.doppler_consistent_frac !== null ? `${fmt(100 * v.doppler_consistent_frac, 0)}%` : '—', v.rcs_max !== undefined ? fmt(v.rcs_max, 1) : '—']), { cls: 'compact num-right' }));
        if (d.hints && d.hints.length) parts.push(h('ul', { class: 'xp-list' }, ...d.hints.map((/** @type {any} */ x) => h('li', { class: 'xp-hypothesis-text' }, h('b', null, x.title), ` — ${x.text || ''}`, h('span', { class: 'dim' }, ` (hint, ${x.confidence || 'low'} confidence)`)))));
        return parts.length ? h('div', null, ...parts) : null;
      }
      default:
        return null;
    }
  };
  /** @param {any} tr @param {string} id */
  const by = (tr, id) => { const l = (tr.links || []).find((/** @type {any} */ x) => x.id === id); return l ? l.data : null; };

  /**
   * Save a set of FPs as a cohort in the first evidence dataset that contains the run, then open Query & Cohorts.
   * @param {string} run @param {{seq_id: string, index: number, det_id: number}[]} items @param {string} title @param {string} idKey
   */
  const openCohort = async (run, items, title, idKey) => {
    const eapi = new EvidenceApi(ctx.client);
    try {
      const dv = datasetForRun(await eapi.datasets(), run);
      if (!dv) { toast(`Run ${run} is not in any evidence dataset: materialise it in Weak spots & queries (Materialise) first`, 'error'); return; }
      const body = cohortFromFps(items, run, title);
      const c = await eapi.saveCohort(dv, cohortIdFor('fp', idKey), body);
      Object.assign(ctx.tabState('cohorts'), { source: 'evidence', dv, view: 'metrics', where: body.where, fpWhere: body.fp_where, fpMode: 'predicate', cohortTitle: title, models: [run, ''] });
      toast(`Saved cohort ${c.id} (${body.n} FPs${body.truncated ? ', truncated' : ''}) in ${dv}`);
      ctx.navigate('cohorts');
    } catch (e) {
      toast(String(/** @type {any} */ (e).message || e), 'error');
    }
  };

  /** "Similar FPs" card (W20): loads asynchronously. @param {FrameBundle} b @param {any} tr */
  const similarCard = (b, tr) => {
    const host = h('div', null, loading('Ranking the run\'s FPs by trace signature (first call traces every FP)…'));
    const c = card('Similar FPs (trace signature)', host, { kind: 'correlation', subtitle: 'W20' });
    const det = tr.detection;
    api.similar(b.run, b.seq, b.index, { det: det.id, n: 60, ...th() }).then((res) => {
      if (bundle !== b || !trace || trace.detection !== det) return;
      clear(host);
      const rows = similarRows(res).slice(0, 12);
      const within = (res.similar || []).filter((/** @type {any} */ x) => x.distance <= res.threshold);
      const cohortItems = [{ seq_id: b.seq, index: b.index, det_id: det.id }, ...(within.length ? within : (res.similar || []).slice(0, 12))];
      const cl = res.cluster;
      host.append(...[
        h('div', { class: `xp-verdict ${res.explain_captured ? 'xp-measured' : 'xp-hypothesis'}` },
          h('b', null, `${res.n_within} similar FP(s)`), ` within distance ${res.threshold} of ${res.n_total} other FPs in ${b.run}`,
          cl ? h('span', null, ` · cluster `, h('b', null, cl.label), ` (${cl.n} FPs, ${Math.round(100 * (cl.share || 0))}% of all)`) : null),
        res.explain_captured ? null : h('div', { class: 'hint xp-hypothesis-text' }, `${res.label}.`),
        rows.length ? simpleTable(['FP', 'distance', 'top factor', 'shared factors', 'sensor', 'slots', ...(rows.some((r) => r.planted) ? ['planted'] : [])], rows.map((r) => [
          h('button', { class: 'link', title: 'Explain this FP', onclick: () => ctx.store.set(r.patch) }, r.label + (r.sameFrame ? ' (this frame)' : '')),
          h('span', { class: 'xp-sim' }, h('span', { class: 'xp-sim-bar' }, h('span', { style: `width:${r.pct}%` })), r.distance.toFixed(3)),
          h('span', { class: r.kind === 'measured' ? '' : 'xp-hypothesis-text' }, r.top), r.shared.join(', ') || '—', r.sensor, r.group,
          ...(rows.some((x) => x.planted) ? [r.planted || '—'] : [])]), { cls: 'compact' }) : empty('No other FPs in this run'),
        h('div', { class: 'xp-sim-actions' },
          h('button', { class: 'btn btn-sm btn-primary', title: 'Save this FP and its similar FPs as a cohort (Weak spots & queries)', onclick: () => openCohort(b.run, cohortItems, `FPs similar to ${b.seq}/${b.index} det ${det.id}`, `similar_${b.seq}_${b.index}_${det.id}`) },
            `Open as cohort (${cohortItems.length})`),
          h('button', { class: 'btn btn-sm', title: 'FP clusters of the run (Sparse Internals, run aggregates)', onclick: () => { ctx.tabState('internals').view = 'run'; ctx.navigate('internals'); } }, 'FP clusters →')),
        h('div', { class: 'hint' }, `Distance = weighted factor-vector cosine, top-factor match, sensor shares and key measured values (weights ${Object.entries(res.weights || {}).map(([k, v]) => `${k} ${v}`).join(', ')}); features/fp_population.md.`)].filter(Boolean));
    }).catch((err) => {
      if (isAbortError(err)) return;
      clear(host);
      host.append(errorBox(err));
    });
    return c;
  };

  /** Diff view (W21). @param {any} d */
  const renderDiff = (d) => {
    bag.forEach((f) => f()); bag = [];
    clear(head); clear(timeline); clear(side);
    if (!bundle) return;
    const b = bundle;
    const al = d.alignment || {};
    const sideTxt = (/** @type {any} */ x, /** @type {string} */ run) => x ? `${run}: ${x.det_id !== null ? `det ${x.det_id}` : 'not decoded'} · slot ${x.slot} · ${x.status} · score ${fmt(x.score, 3)} · top factor ${x.top_factor || '—'}` : `${run}: no counterpart`;
    head.append(h('div', { class: 'xp-target' }, h('span', { class: 'xp-title' }, 'Trace diff'), badge(al.method || 'none', al.aligned ? 'tp' : 'fp'),
      h('span', { class: 'hint' }, `frame ${b.seq}/${b.index} · aligned ${al.aligned ? `by ${al.method}${al.dist_m !== null && al.dist_m !== undefined ? ` (${fmt(al.dist_m, 2)} m)` : ''}` : 'failed'} · radius ${al.radius_m} m · GT paired by ${al.gt_paired_by}`)));
    head.append(card('What changed A → B', [
      h('div', { class: 'xp-verdict xp-measured' }, d.headline || ''),
      kv([['A', sideTxt(d.a, d.run_a)], ['B', sideTxt(d.b, d.run_b)]]),
    ], { kind: 'observation', subtitle: d.version }));
    const R = diffRows(d);
    if (R.ranked.length) {
      timeline.append(card('Evidence chain links ranked by change magnitude', h('div', { class: 'xp-diff' }, ...R.ranked.map((x) => h('div', { class: 'xp-diff-row' },
        h('span', { class: 'xp-diff-title' }, x.title), h('span', { class: 'xp-factor-bar' }, h('span', { style: `width:${Math.max(2, x.pct)}%` })),
        h('span', { class: 'xp-factor-w' }, fmt(x.magnitude, 2)), h('span', { class: 'xp-diff-sum' }, x.summary)))),
      { kind: 'observation', subtitle: `${R.ranked.length} link(s) changed${R.unchanged.length ? `; unchanged: ${R.unchanged.join(', ')}` : ''}` }));
      timeline.append(card('Top changes', simpleTable(['link', 'what', 'A', 'B', 'Δ', 'magnitude'], R.changes.map((c) => [c.link, c.label, c.a, c.b, c.delta, fmt(c.magnitude, 2)]), { cls: 'compact' }),
        { kind: 'observation', subtitle: 'magnitude = |Δ| / scale or a fixed weight for flips (reading order, not a statistic)' }));
    } else if (al.aligned) {
      timeline.append(empty('No difference', 'The evidence chains of A and B agree on every link.'));
    } else {
      timeline.append(empty('No counterpart in run B', d.headline || ''));
    }
    for (const x of [['A', d.a, d.run_a], ['B', d.b, d.run_b]]) {
      const sd = /** @type {any} */ (x[1]);
      if (!sd) continue;
      side.append(card(`${x[0]}: ${x[2]}`, [factorList(factorRows(sd.factors || []), 5),
        h('ul', { class: 'xp-list' }, ...(sd.links || []).filter((/** @type {any} */ l) => l.id !== 'verdict').map((/** @type {any} */ l) => h('li', { class: l.kind === 'hypothesis' ? 'xp-hypothesis-text' : '' }, h('b', null, `${LINK_NUM[/** @type {keyof typeof LINK_NUM} */ (l.id)] || ''} `), l.summary)))],
      { kind: 'observation', subtitle: sd.planted ? `planted: ${sd.planted.cause}` : sd.status }));
    }
    side.append(h('div', { class: 'hint' }, 'Switch back to "trace" for the full evidence chain of A. Run B is the global run B (header).'));
  };

  const watcher = watchFrame(ctx, (b) => {
    bundle = b;
    trace = null;
    renderToolbar();
    load();
  }, { tensors: true, onState: (st, err) => overlay.set(st, err) });
  const unsub = ctx.store.subscribe(() => { renderToolbar(); load(); }, (s) => [s.selectedDet, s.selectedQuery, s.runB]);
  return {
    unmount() {
      watcher.dispose();
      unsub();
      if (ctl) ctl.abort();
      bag.forEach((f) => f());
    },
  };
}
