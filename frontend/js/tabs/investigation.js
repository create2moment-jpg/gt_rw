// @ts-check
/**
 * FP / FN Investigation (centerpiece).
 * Left: ranked error list (FPs by score, FNs by proximity to the ego).
 * Right: evidence cards for the selected error:
 *   match (nearest GT + IoU), hypotheses (labelled "hypothesis", with verdicts), decoder-layer
 *   evolution, query origin + lineage mini-timeline, sensor contributions per layer, sampling
 *   points per layer (BEV + cameras), self-attention partners, similar FPs / TPs.
 * For FNs: nearby candidates (incl. below-threshold), learned reference-point coverage within the
 * +-10 m residual, the best candidate query's evolution, and the previous-frame status of the GT track.
 */
import { h, clear, fmt, fmtVec, isAbortError } from '../core/util.js';
import { dist2d, egoDistance, iouBev } from '../core/geometry.js';
import { className, frameList, indexFrame } from '../core/frameIndex.js';
import { errorSimilarity } from '../core/filters.js';
import { palette, statusColor } from '../core/colors.js';
import { DataTable } from '../components/DataTable.js';
import { card, kv, empty, badge, hypBadge, segmented, selectEl, loading, errorBox, evidenceText, noteBadge } from '../components/ui.js';
import { decoderEvolutionCard, sensorContributionCard, samplingCard, attentionCard, queryOriginCard } from '../components/evidence.js';
import { watchFrame, stateOverlay, nextEmpty, applyPick, setVerdict, verdictKey, statusBadge, slotBadge } from './_shared.js';
import { memorySlot, noteFor, hasLineage } from '../core/profile.js';

/** @typedef {import('./registry.js').AppContext} AppContext */
/** @typedef {import('../api/data.js').FrameBundle} FrameBundle */

const HYP_CODES = ['duplicate', 'localization', 'class_confusion', 'background', 'temporal_carryover', 'fov_border', 'late_layer_rise', 'ignore_region'];

/**
 * @param {HTMLElement} root
 * @param {AppContext} ctx
 */
export function mount(root, ctx) {
  const ts = ctx.tabState('investigation');
  ts.mode = ts.mode ?? 'FP';
  ts.hyp = ts.hyp ?? 'all';
  /** @type {FrameBundle | null} */
  let bundle = null;
  /** @type {Array<() => void>} */
  let bag = [];

  const head = h('div', { class: 'tab-toolbar' });
  const listHost = h('div', { class: 'table-host' });
  const evHost = h('div', { class: 'evidence', 'aria-live': 'polite' });
  const body = h('div', { class: 'tab-body inv-body' }, h('div', { class: 'inv-list panel' }, listHost), h('div', { class: 'inv-evidence panel' }, evHost));
  root.append(h('div', { class: 'tab investigation' }, head, body));
  const overlay = stateOverlay(body, () => watcher.reload(), () => nextEmpty(ctx, 'capture'));

  /** @type {DataTable<any>} */
  const table = new DataTable(listHost, {
    columns: [
      { key: 'rank', label: '#', width: 36, align: 'right' },
      { key: 'kind', label: 'err', width: 38, render: (r) => h('span', { class: `st st-${r.kind.toLowerCase()}` }, r.kind) },
      { key: 'id', label: 'id', width: 44, align: 'right' },
      { key: 'clsName', label: 'class', width: 80 },
      { key: 'score', label: 'score', width: 52, align: 'right', format: (v) => fmt(v) },
      { key: 'range', label: 'range', width: 52, align: 'right', format: (v) => fmt(v, 0), title: 'ego distance (m)' },
      { key: 'dist', label: 'Δ', width: 46, align: 'right', format: (v) => fmt(v, 1), title: 'FP: distance to nearest GT; FN: nearest detection of the same class' },
      { key: 'type', label: 'slot', width: 52 },
      { key: 'hyps', label: 'hypotheses', width: 'minmax(90px,1fr)', value: (r) => r.hyps.join(' '), sortable: false },
    ],
    getId: (r) => r.key,
    onSelect: (r) => r && applyPick(ctx, bundle, { type: r.kind === 'FN' ? 'gt' : 'det', id: r.id }),
    sort: { key: 'rank', dir: 1 },
    searchPlaceholder: 'filter errors… (/)',
    ariaLabel: 'Ranked errors',
    emptyText: 'No errors at the current thresholds',
  });

  const renderHead = () => {
    clear(head);
    head.append(
      segmented([{ value: 'FP', label: 'False positives' }, { value: 'FN', label: 'False negatives' }, { value: 'ALL', label: 'Both' }], ts.mode, (v) => { ts.mode = v; renderHead(); rebuildList(); }, 'Error kind'),
      h('label', { class: 'field' }, h('span', { class: 'fb-label' }, 'hypothesis'),
        selectEl([{ value: 'all', label: 'any' }, { value: 'none', label: '(none fired)' }, ...HYP_CODES.map((c) => ({ value: c, label: c }))], ts.hyp, (v) => { ts.hyp = v; rebuildList(); }, { 'aria-label': 'Filter by hypothesis code' })),
      h('span', { class: 'spacer' }),
      h('span', { class: 'hint' }, 'Ranking: FPs by score (confident errors first), FNs by ego distance (near misses first). Thresholds in the top bar.'),
    );
  };
  renderHead();

  const rebuildList = () => {
    if (!bundle) return;
    const b = bundle;
    const s = ctx.store.getState();
    const classes = s.filters.classes ? new Set(s.filters.classes) : null;
    /** @type {any[]} */
    const rows = [];
    if (ts.mode !== 'FN') {
      for (const a of b.frame.analysis?.det || []) {
        if (a.status !== 'FP') continue;
        const d = b.fi.detById.get(a.id);
        if (!d || (classes && !classes.has(d.cls))) continue;
        const codes = (a.hypotheses || []).map((/** @type {any} */ x) => x.code);
        if (ts.hyp === 'none' ? codes.length : ts.hyp !== 'all' && !codes.includes(ts.hyp)) continue;
        rows.push({ key: `det:${d.id}`, kind: 'FP', id: d.id, clsName: className(b.model.classes, d.cls), score: d.score, range: egoDistance(d.center), dist: a.dist, type: b.model.kindOf(d.query) ?? '—', hyps: codes, sortKey: -d.score });
      }
    }
    if (ts.mode !== 'FP' && (ts.hyp === 'all' || ts.hyp === 'none')) {
      for (const a of b.frame.analysis?.gt || []) {
        if (a.status !== 'FN') continue;
        const g = b.fi.gtById.get(a.id);
        if (!g || (classes && !classes.has(g.cls))) continue;
        rows.push({ key: `gt:${g.id}`, kind: 'FN', id: g.id, clsName: className(b.model.classes, g.cls), score: null, range: egoDistance(g.center), dist: a.nearest_det_dist, type: '—', hyps: [], sortKey: egoDistance(g.center) / 1000 + (ts.mode === 'ALL' ? 0.5 : 0) });
      }
    }
    rows.sort((x, y) => x.sortKey - y.sortKey);
    rows.forEach((r, i) => { r.rank = i + 1; });
    table.setRows(rows);
    syncTableSelection();
  };

  const syncTableSelection = () => {
    const s = ctx.store.getState();
    table.setSelected(s.selectedDet !== null ? `det:${s.selectedDet}` : s.selectedGt !== null ? `gt:${s.selectedGt}` : null);
  };

  const renderEvidence = () => {
    bag.forEach((f) => f());
    bag = [];
    clear(evHost);
    if (!bundle) return;
    const b = bundle;
    const s = ctx.store.getState();
    if (s.selectedDet !== null && b.fi.detById.has(s.selectedDet)) evHost.append(...detEvidence(ctx, b, s.selectedDet, bag));
    else if (s.selectedGt !== null && b.fi.gtById.has(s.selectedGt)) evHost.append(...gtEvidence(ctx, b, s.selectedGt, bag));
    else if (s.selectedQuery !== null) evHost.append(...queryOnlyEvidence(ctx, b, s.selectedQuery, bag));
    else evHost.append(empty('Select an error from the list', 'Or click a detection / GT box in any view. Up/Down moves through the list.'));
  };

  const watcher = watchFrame(ctx, (b) => {
    bundle = b;
    rebuildList();
    renderEvidence();
  }, { tensors: true, onState: (st, err) => overlay.set(st, err) });

  const unsubSel = ctx.store.subscribe(() => {
    syncTableSelection();
    renderEvidence();
  }, (s) => [s.selectedDet, s.selectedGt, s.selectedQuery, s.layer, s.session.verdicts]);
  const unsubF = ctx.store.subscribe(() => rebuildList(), (s) => [s.filters.classes]);

  return {
    unmount() {
      watcher.dispose();
      unsubSel();
      unsubF();
      bag.forEach((f) => f());
      table.destroy();
    },
  };
}

/**
 * @param {AppContext} ctx @param {FrameBundle} b @param {number} detId @param {Array<() => void>} bag
 * @returns {HTMLElement[]}
 */
function detEvidence(ctx, b, detId, bag) {
  const s = ctx.store.getState();
  const pal = palette();
  const d = b.fi.detById.get(detId);
  const a = b.fi.detAna.get(detId) || {};
  const gt = a.gt_id !== null && a.gt_id !== undefined ? b.fi.gtById.get(a.gt_id) : null;
  const onPick = (/** @type {any} */ p) => applyPick(ctx, b, p);
  const out = [];

  // Match
  const dups = b.fi.dupPartners.get(detId) || [];
  out.push(card(`Detection ${detId}`, kv([
    ['status', statusBadge(a.status || '?')],
    ['class / score', `${className(b.model.classes, d.cls)} · ${fmt(d.score, 3)}`],
    ['centre / size / yaw', `${fmtVec(d.center, 1)} · ${fmtVec(d.size, 1)} · ${fmt(d.yaw)}`],
    ['ego range', `${fmt(egoDistance(d.center), 1)} m`],
    ['slot', slotBadge(d.query, b.model.profile)],
    ['track', d.track_id >= 0 ? String(d.track_id) : 'none'],
    [a.status === 'TP' ? 'matched GT' : 'nearest GT', gt ? h('button', { class: 'link', onclick: () => onPick({ type: 'gt', id: gt.id }) }, `gt ${gt.id} (${className(b.model.classes, gt.cls)}${gt.cls !== d.cls ? ', other class' : ''})`) : 'none'],
    ['distance / BEV IoU', gt ? `${fmt(a.dist)} m · IoU ${fmt(a.iou_bev ?? iouBev(d, gt))}` : '—'],
    ['backtrace', h('button', { class: 'link', onclick: () => ctx.navigate('explain', { selectedDet: detId }) }, 'Explain this detection →')],
    ['duplicates (<1 m, same class)', dups.length ? h('span', null, ...dups.map((x) => h('button', { class: 'link', onclick: () => onPick({ type: 'det', id: x.other }) }, `det ${x.other} (${fmt(x.dist)} m) `))) : 'none'],
  ]), { kind: 'observation' }));

  // Hypotheses
  const hyps = a.hypotheses || [];
  out.push(card('Hypotheses', hyps.length ? h('div', { class: 'hyp-list' }, ...hyps.map((/** @type {any} */ x) => h('div', { class: 'hyp-row' },
    hypBadge(x, { verdict: s.session.verdicts[verdictKey(s, detId, x.code)] || null, onVerdict: (v) => setVerdict(ctx, detId, x.code, v) }),
    h('div', { class: 'hyp-evidence' }, evidenceText(x.evidence))))) : empty(a.status === 'FP' ? 'No hypothesis rule fired for this FP' : 'Hypotheses are only computed for FPs'),
  { kind: 'hypothesis', subtitle: 'rule-based suggestions with the evidence that triggered them' }));

  out.push(decoderEvolutionCard(b, d.query, { gt, bag, scoreThr: s.filters.scoreThr, layer: s.layer }));
  out.push(queryOriginCard(b, d.query, { bag, data: ctx.data, store: ctx.store }));
  out.push(sensorContributionCard(b, d.query, { layer: s.layer, bag }));
  const focus = [{ center: d.center, size: d.size, yaw: d.yaw, color: statusColor(a.status || 'BELOW', pal) }];
  if (gt) focus.push({ center: gt.center, size: gt.size, yaw: gt.yaw, color: pal.gt });
  out.push(samplingCard(b, d.query, { layer: s.layer, bag, store: ctx.store, client: ctx.client, focus, onPick }));
  out.push(attentionCard(b, d.query, { layer: s.layer, onPick }));
  out.push(similarCard(ctx, b, d, a));
  return out;
}

/**
 * Similar FPs and TPs in this frame (same class; nearest in score, range, slot type, top hypothesis).
 * @param {AppContext} ctx @param {FrameBundle} b @param {any} d @param {any} a
 */
function similarCard(ctx, b, d, a) {
  const pal = palette();
  const feat = (/** @type {any} */ x, /** @type {any} */ xa) => ({
    score: x.score, dist: egoDistance(x.center), cls: x.cls, slotType: b.model.kindOf(x.query),
    hyp: xa && xa.hypotheses && xa.hypotheses[0] ? xa.hypotheses[0].code : null,
  });
  const me = feat(d, a);
  /** @type {any[]} */
  const fps = [];
  /** @type {any[]} */
  const tps = [];
  for (const x of b.frame.detections || []) {
    if (x.id === d.id) continue;
    const xa = b.fi.detAna.get(x.id);
    if (!xa || (xa.status !== 'FP' && xa.status !== 'TP')) continue;
    const sim = errorSimilarity(me, feat(x, xa));
    if (!Number.isFinite(sim)) continue;
    (xa.status === 'FP' ? fps : tps).push({ x, xa, sim });
  }
  fps.sort((p, q) => p.sim - q.sim);
  tps.sort((p, q) => p.sim - q.sim);
  const list = (/** @type {any[]} */ arr) => arr.length ? h('ul', { class: 'sim-list' }, ...arr.slice(0, 6).map((e) => h('li', null,
    h('button', { class: 'link', onclick: () => applyPick(ctx, b, { type: 'det', id: e.x.id }) }, `det ${e.x.id}`),
    h('span', { style: `color:${statusColor(e.xa.status, pal)}` }, ` ${e.xa.status}`),
    ` · ${fmt(e.x.score)} · ${fmt(egoDistance(e.x.center), 0)} m · ${b.model.kindOf(e.x.query)}`,
    e.xa.hypotheses && e.xa.hypotheses.length ? h('span', { class: 'dim' }, ` · ${e.xa.hypotheses.map((/** @type {any} */ y) => y.code).join(',')}`) : null,
    h('span', { class: 'dim' }, ` (d=${fmt(e.sim, 2)})`)))) : empty('none of the same class');
  return card('Similar errors and TPs (this frame)', h('div', { class: 'two-col' },
    h('div', null, h('div', { class: 'section-title' }, 'Similar FPs'), list(fps)),
    h('div', null, h('div', { class: 'section-title' }, 'Similar TPs'), list(tps))),
  { kind: 'correlation', subtitle: 'same class; distance over score, log-range, slot type, top hypothesis' });
}

/**
 * @param {AppContext} ctx @param {FrameBundle} b @param {number} gtId @param {Array<() => void>} bag
 * @returns {HTMLElement[]}
 */
function gtEvidence(ctx, b, gtId, bag) {
  const s = ctx.store.getState();
  const pal = palette();
  const g = b.fi.gtById.get(gtId);
  const a = b.fi.gtAna.get(gtId) || {};
  const onPick = (/** @type {any} */ p) => applyPick(ctx, b, p);
  const out = [];
  out.push(card(`Ground truth ${gtId}`, kv([
    ['status', statusBadge(a.status || '?')],
    ['class', className(b.model.classes, g.cls)],
    ['GT track', g.track_id],
    ['centre / size / yaw', `${fmtVec(g.center, 1)} · ${fmtVec(g.size, 1)} · ${fmt(g.yaw)}`],
    ['ego range', `${fmt(egoDistance(g.center), 1)} m`],
    ['label', `${g.manual ? 'manual' : 'auto'}${g.ignore ? ' · ignore' : ''}`],
    ['matched detection', a.det_id !== null && a.det_id !== undefined ? h('button', { class: 'link', onclick: () => onPick({ type: 'det', id: a.det_id }) }, `det ${a.det_id}`) : 'none'],
    ['nearest same-class det (≥ thr)', a.nearest_det_dist !== null && a.nearest_det_dist !== undefined ? `${fmt(a.nearest_det_dist)} m${a.nearest_det_id !== undefined && a.nearest_det_id !== null ? ` (det ${a.nearest_det_id})` : ''}` : 'none'],
    ['nearest det (any class / score)', a.nearest_any_det_id !== undefined && a.nearest_any_det_id !== null ? h('button', { class: 'link', onclick: () => onPick({ type: 'det', id: a.nearest_any_det_id }) }, `det ${a.nearest_any_det_id} · ${fmt(a.nearest_any_det_dist)} m · score ${fmt(a.nearest_any_det_score)}`) : '—'],
  ]), { kind: 'observation' }));

  // Candidates near the GT, including below threshold.
  const cands = (b.frame.detections || []).map((/** @type {any} */ d) => ({ d, dist: dist2d(d.center, g.center), a: b.fi.detAna.get(d.id) }))
    .filter((/** @type {any} */ c) => c.dist <= 6).sort((/** @type {any} */ x, /** @type {any} */ y) => x.dist - y.dist).slice(0, 8);
  out.push(card('Nearby decoded detections (any score)', cands.length ? h('table', { class: 'tbl compact clickable' },
    h('thead', null, h('tr', null, ['det', 'class', 'score', 'status', 'dist m', 'IoU', 'slot'].map((x) => h('th', null, x)))),
    h('tbody', null, ...cands.map((/** @type {any} */ c) => h('tr', { tabindex: '0', onclick: () => onPick({ type: 'det', id: c.d.id }) },
      h('td', null, String(c.d.id)), h('td', null, className(b.model.classes, c.d.cls)), h('td', { class: 'num' }, fmt(c.d.score)),
      h('td', { style: `color:${statusColor(c.a ? c.a.status : 'BELOW', pal)}` }, c.a ? c.a.status : '?'), h('td', { class: 'num' }, fmt(c.dist)),
      h('td', { class: 'num' }, fmt(iouBev(c.d, g))), h('td', null, slotBadge(c.d.query, b.model.profile)))))) : empty('No decoded detection within 6 m', 'The miss is not a threshold problem: nothing in the top-K came close.'),
  { kind: 'observation', subtitle: 'below-threshold candidates point to scoring, far ones to localisation or coverage' }));

  // Learned reference-point coverage (the +-10 m residual).
  const T = b.tensors;
  if (T && T.has('q.ref_point')) {
    const refs = T.get('q.ref_point');
    const L = b.model.numLayers;
    /** @type {Array<{slot: number, d: number}>} */
    const near = [];
    if (refs) {
      for (const grp of b.model.slotGroups) {
        if (grp.kind !== 'learned') continue;
        for (let i = grp.start; i < grp.end; i++) near.push({ slot: i, d: Math.hypot(refs[i * 3] - g.center[0], refs[i * 3 + 1] - g.center[1]) });
      }
    }
    near.sort((x, y) => x.d - y.d);
    const top = near.slice(0, 6);
    const within = near.filter((x) => x.d <= 10).length;
    // Best candidate query: highest last-layer score whose last-layer centre is within 4 m of the GT.
    let best = -1, bestScore = -1;
    const centers = T.get('q.layer.center');
    const scores = T.get('q.layer.score');
    const NS = b.model.numSlots;
    if (centers && scores) {
      for (let i = 0; i < NS; i++) {
        const o = ((L - 1) * NS + i) * 3;
        if (Math.hypot(centers[o] - g.center[0], centers[o + 1] - g.center[1]) > 4) continue;
        const sc = scores[(L - 1) * NS + i];
        if (sc > bestScore) { bestScore = sc; best = i; }
      }
    }
    out.push(card('Learned reference-point coverage', [
      kv([
        ['learned refs within 10 m', within === 0 ? h('span', null, '0 ', badge('coverage gap', 'hyp', 'hypothesis: no learned query can reach this object through the ±10 m residual')) : String(within)],
        ['nearest learned refs', h('span', null, ...top.map((x) => h('button', { class: 'link', onclick: () => onPick({ type: 'query', id: x.slot }) }, `s${x.slot} (${fmt(x.d, 1)} m, ${fmt(T.at('q.layer.score', L - 1, x.slot))}) `)))],
        ['best query near GT (≤ 4 m, last layer)', best >= 0 ? h('button', { class: 'link', onclick: () => onPick({ type: 'query', id: best }) }, `slot ${best} · score ${fmt(bestScore)}`) : 'none'],
      ]),
      h('div', { class: 'hint' }, `Learned queries start at fixed reference points and predict a clipped ±10 m residual, so an object with no learned reference point within 10 m ${coverageFallback(b.model.profile)}.`),
    ], { kind: 'observation' }));
    if (best >= 0) {
      out.push(decoderEvolutionCard(b, best, { gt: g, bag, scoreThr: s.filters.scoreThr, layer: s.layer }));
      out.push(samplingCard(b, best, { layer: s.layer, bag, store: ctx.store, client: ctx.client, focus: [{ center: g.center, size: g.size, yaw: g.yaw, color: pal.fn }], onPick, title: `Sampling of best candidate slot ${best}` }));
      out.push(sensorContributionCard(b, best, { layer: s.layer, bag }));
    }
  } else {
    out.push(card('Learned reference-point coverage', empty('Query tensors not captured for this frame'), { kind: 'observation' }));
  }
  out.push(previousFrameCard(ctx, b, g, bag));
  return out;
}

/**
 * Which other slot groups can still reach an object outside the learned coverage.
 * @param {import('../core/profile.js').Profile} p
 */
export function coverageFallback(p) {
  const kinds = Array.from(new Set(p.slotGroups.filter((g) => g.kind !== 'learned').map((g) => g.kind)));
  if (!kinds.length) return 'cannot be found by any query of this model';
  return `can only be found by a ${kinds.join(' or ')} query`;
}

/**
 * Status of the same GT track in the previous frame (temporal context: eviction, carry-over).
 * @param {AppContext} ctx @param {FrameBundle} b @param {any} g @param {Array<() => void>} bag
 */
function previousFrameCard(ctx, b, g, bag) {
  const host = h('div', null, loading('Loading previous frame…'));
  const ctl = new AbortController();
  bag.push(() => ctl.abort());
  const frames = frameList(b.manifest, b.seq);
  const pos = frames.indexOf(b.index);
  if (pos <= 0) {
    host.textContent = '';
    host.append(empty('First frame of the sequence'));
  } else {
    const prevIdx = frames[pos - 1];
    ctx.data.frame(b.run, b.seq, prevIdx, ctl.signal).then((pf) => {
      host.textContent = '';
      const pfi = indexFrame(pf);
      const pg = (pf.gt || []).find((/** @type {any} */ x) => x.track_id === g.track_id);
      if (!pg) {
        host.append(empty(`GT track ${g.track_id} not present in frame ${prevIdx}`, 'Object entered the range or the label starts here.'));
        return;
      }
      const pa = pfi.gtAna.get(pg.id) || {};
      const pd = pa.det_id !== null && pa.det_id !== undefined ? pfi.detById.get(pa.det_id) : null;
      const kept = pd ? (pf.memory_selected_slots || []).indexOf(pd.query) : -1;
      const temporal = hasLineage(b.model.profile);
      host.append(kv([
        [`frame ${prevIdx}`, statusBadge(pa.status || '?')],
        ['detected by', pd ? `det ${pd.id}, slot ${pd.query} (${b.model.kindOf(pd.query)}), track ${pd.track_id}, score ${fmt(pd.score)}` : 'nothing'],
        ...(temporal ? [/** @type {[string, any]} */ (['kept into memory', pd ? (kept >= 0 ? `yes → memory slot ${memorySlot(b.model.profile, kept)} in this frame` : `no (dropped from the top-${b.model.caps.memory_size} memory)`) : '—'])] : []),
      ]));
      if (!temporal) {
        host.append(h('div', { class: 'hint' }, 'This model has no temporal memory: each frame is decoded independently.'));
      } else if (pd && kept >= 0) {
        const memSlot = memorySlot(b.model.profile, kept);
        const sc = b.tensors ? b.tensors.at('q.layer.score', b.model.numLayers - 1, memSlot) : null;
        host.append(h('div', { class: 'hint' }, 'The track’s memory query exists in this frame but scored ', h('b', null, fmt(sc)), ' → ',
          h('button', { class: 'link', onclick: () => applyPick(ctx, b, { type: 'query', id: memSlot }) }, `inspect memory slot ${memSlot}`)));
      } else if (pd) {
        const ev = noteFor(b.model.profile, 'investigation.eviction');
        host.append(h('div', { class: 'hint' }, badge('hypothesis', 'hyp'), ` Detected last frame but not carried in memory: possible eviction from the top-${b.model.caps.memory_size} memory selection.`,
          ev ? h('span', null, ' ', noteBadge(ev)) : null));
      }
    }).catch((err) => {
      if (isAbortError(err)) return;
      host.textContent = '';
      host.append(errorBox(err));
    });
  }
  return card('Previous frame (temporal context)', host, { kind: 'observation' });
}

/**
 * Evidence for a bare query selection (no detection).
 * @param {AppContext} ctx @param {FrameBundle} b @param {number} slot @param {Array<() => void>} bag
 */
function queryOnlyEvidence(ctx, b, slot, bag) {
  const s = ctx.store.getState();
  const onPick = (/** @type {any} */ p) => applyPick(ctx, b, p);
  return [
    queryOriginCard(b, slot, { bag, data: ctx.data, store: ctx.store }),
    decoderEvolutionCard(b, slot, { gt: null, bag, scoreThr: s.filters.scoreThr, layer: s.layer }),
    sensorContributionCard(b, slot, { layer: s.layer, bag }),
    samplingCard(b, slot, { layer: s.layer, bag, store: ctx.store, client: ctx.client, onPick }),
    attentionCard(b, slot, { layer: s.layer, onPick }),
  ];
}
