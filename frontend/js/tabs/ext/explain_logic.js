// @ts-check
/**
 * FP backtrace: pure logic (no DOM). Detection picking, evidence-kind classes, waterfall steps, ablation bars,
 * factor rows, Hungarian margin rows, funnel geometry, lineage nodes and deep-link state patches.
 * Unit-tested in tests/frontend/test_explain.js.
 */

export const KINDS = /** @type {const} */ (['measured', 'hypothesis', 'missing']);
export const GROUP_ORDER = ['camera', 'lidar', 'radar', 'other'];

/**
 * FPs of a frame, highest score first. With no analysis (or no GT) all detections above the threshold.
 * @param {any} frame frame JSON with `analysis`
 * @param {number} scoreThr
 * @param {boolean} [hasGt]
 * @returns {any[]} detections
 */
export function fpList(frame, scoreThr, hasGt = true) {
  const dets = (frame && frame.detections) || [];
  const ana = new Map(((frame && frame.analysis && frame.analysis.det) || []).map((/** @type {any} */ a) => [a.id, a]));
  const out = dets.filter((/** @type {any} */ d) => {
    if (!hasGt) return d.score >= scoreThr;
    const a = ana.get(d.id);
    return a ? a.status === 'FP' : false;
  });
  return out.sort((/** @type {any} */ a, /** @type {any} */ b) => b.score - a.score || a.id - b.id);
}

/**
 * Detection to explain: the store's selection when it is a detection of this frame, else the highest-score FP,
 * else the highest-score detection.
 * @param {any} frame @param {number | null} selectedDet @param {number} scoreThr @param {boolean} [hasGt]
 * @returns {number | null}
 */
export function pickDetection(frame, selectedDet, scoreThr, hasGt = true) {
  const dets = (frame && frame.detections) || [];
  if (selectedDet !== null && selectedDet !== undefined && dets.some((/** @type {any} */ d) => d.id === selectedDet)) return selectedDet;
  const fps = fpList(frame, scoreThr, hasGt);
  if (fps.length) return fps[0].id;
  if (!dets.length) return null;
  return dets.slice().sort((/** @type {any} */ a, /** @type {any} */ b) => b.score - a.score || a.id - b.id)[0].id;
}

/** Step to the previous / next FP in score order. @param {any[]} fps @param {number | null} cur @param {number} delta */
export function stepFp(fps, cur, delta) {
  if (!fps.length) return null;
  const i = fps.findIndex((d) => d.id === cur);
  if (i < 0) return fps[0].id;
  const j = Math.min(fps.length - 1, Math.max(0, i + delta));
  return fps[j].id;
}

/** CSS modifier for an evidence kind. @param {string} kind */
export function kindClass(kind) {
  return KINDS.includes(/** @type {any} */ (kind)) ? `xp-${kind}` : 'xp-missing';
}

/** Counts of link kinds. @param {any[]} links */
export function kindCounts(links) {
  /** @type {Record<string, number>} */
  const c = { measured: 0, hypothesis: 0, missing: 0 };
  for (const l of links || []) c[l.kind] = (c[l.kind] || 0) + 1;
  return c;
}

/**
 * Waterfall steps per layer and map. Source priority: x.grad_contrib (logit units, measured) > contrib share x
 * xattn_delta (update units, measured) > sensor_norm (inputs, hypothesis).
 * @param {any} saw link 6 data: {maps, map_groups, contrib, ablation}
 * @returns {{source: string, kind: string, unit: string, layers: {layer: number, steps: {map: string, group: string, value: number, start: number, end: number}[], total: number}[], maps: string[], groups: string[]} | null}
 */
export function waterfallSteps(saw) {
  if (!saw) return null;
  const maps = saw.maps || [];
  const groups = saw.map_groups || maps.map(() => 'other');
  const con = saw.contrib || {};
  const ab = saw.ablation || {};
  /** @type {number[][] | null} */
  let vals = null;
  let source = '', kind = 'measured', unit = '';
  if (ab.available && Array.isArray(ab.grad_contrib)) {
    vals = ab.grad_contrib;
    source = 'x.grad_contrib (gradient × input of the final max logit)';
    unit = 'logit';
  } else if (Array.isArray(con.contrib)) {
    const xd = con.xattn_delta || [];
    vals = con.contrib.map((/** @type {number[]} */ row, /** @type {number} */ l) => row.map((v) => (v || 0) * (xd[l] ?? 1)));
    source = 'q.layer.contrib × q.layer.xattn_delta (share of the cross-attention update)';
    unit = '‖Δq‖/‖q‖';
  } else if (Array.isArray(con.sensor_norm)) {
    vals = con.sensor_norm;
    source = 'q.layer.sensor_norm (sampled-vector norms; inputs, not an attribution)';
    kind = 'hypothesis';
    unit = 'norm';
  }
  if (!vals) return null;
  let run = 0;
  const layers = vals.map((row, l) => {
    const steps = row.map((v, m) => {
      const value = Number(v) || 0;
      const start = run;
      run += value;
      return { map: maps[m] ?? `map${m}`, group: groups[m] ?? 'other', value, start, end: run };
    });
    return { layer: l, steps, total: row.reduce((a, b) => a + (Number(b) || 0), 0) };
  });
  return { source, kind, unit, layers, maps, groups };
}

/** Sum of waterfall values per sensor group. @param {ReturnType<typeof waterfallSteps>} w */
export function groupTotals(w) {
  /** @type {Record<string, number>} */
  const out = {};
  if (!w) return out;
  for (const l of w.layers) for (const s of l.steps) out[s.group] = (out[s.group] || 0) + s.value;
  return out;
}

/**
 * Ablation rows sorted by score change (largest drop first).
 * @param {any} ab ablation payload
 * @returns {{name: string, delta: number, score: number, rel: number | null, shift: number | null, group: boolean}[]}
 */
export function ablationRows(ab) {
  if (!ab || !ab.available) return [];
  return (ab.ablations || []).filter((/** @type {any} */ a) => a.score !== null && a.score !== undefined).map((/** @type {any} */ a) => ({
    name: a.name, delta: Number(a.delta) || 0, score: Number(a.score) || 0, rel: a.rel_drop ?? null,
    shift: a.center_shift_m ?? null, group: !/^drop:/.test(a.name) || /^drop:(camera_all|lidar|radar)$/.test(a.name),
  })).sort((/** @type {any} */ a, /** @type {any} */ b) => a.delta - b.delta || a.name.localeCompare(b.name));
}

/**
 * Factor rows for display: width share of the strongest weight.
 * @param {any[]} factors
 */
export function factorRows(factors) {
  const fs = factors || [];
  const max = fs.reduce((m, f) => Math.max(m, f.weight || 0), 0) || 1;
  return fs.map((f) => ({ ...f, pct: Math.round((100 * (f.weight || 0)) / max), measured: f.kind === 'measured' }));
}

/**
 * Hungarian margin rows: per term this slot's cost, the winner's cost and the difference (positive = winner cheaper).
 * @param {any} matching link 8 data (slot_matching payload)
 * @returns {{term: string, slot: number | null, winner: number | null, delta: number | null, favours: 'winner' | 'slot' | 'tie'}[]}
 */
export function marginRows(matching) {
  if (!matching || !matching.margin) return [];
  const m = matching.margin;
  const names = matching.term_names || Object.keys(m.terms || {});
  /** @param {number | null} d @returns {'winner' | 'slot' | 'tie'} */
  const fav = (d) => (d === null ? 'tie' : d > 1e-3 ? 'winner' : d < -1e-3 ? 'slot' : 'tie');
  const rows = names.map((/** @type {string} */ t) => {
    const d = m.terms ? m.terms[t] ?? null : null;
    return { term: t, slot: m.slot ? m.slot.terms[t] ?? null : null, winner: m.winner ? m.winner.terms[t] ?? null : null, delta: d, favours: fav(d) };
  });
  rows.push({ term: 'bias', slot: m.slot ? m.slot.bias : null, winner: m.winner ? m.winner.bias : null, delta: m.bias ?? null, favours: fav(m.bias ?? null) });
  rows.push({ term: 'total', slot: m.slot ? m.slot.total : null, winner: m.winner ? m.winner.total : null, delta: m.total ?? null, favours: fav(m.total ?? null) });
  return rows;
}

/**
 * Funnel stage widths (share of the first stage, log-compressed so small stages stay visible).
 * @param {{stage: string, n: number}[]} stages
 */
export function funnelGeometry(stages) {
  const n0 = Math.max(1, (stages && stages[0] && stages[0].n) || 1);
  return (stages || []).map((s) => {
    const lin = s.n / n0;
    const w = s.n <= 0 ? 0 : Math.max(0.04, Math.log1p(9 * lin) / Math.log(10));
    return { ...s, share: lin, width: Math.round(w * 1000) / 10 };
  });
}

/**
 * Where a detection sits relative to the cuts: 0..1 positions of the score threshold and the detection on a logit
 * axis spanning the frame's output scores.
 * @param {any} output link 2 data
 */
export function cutPosition(output) {
  if (!output || output.logit === null || output.logit === undefined) return null;
  const thrL = output.logit - (output.logit_margin_to_thr ?? 0);
  const lo = Math.min(thrL, output.logit) - 1.5;
  const hi = Math.max(thrL, output.logit) + 1.5;
  const pos = (/** @type {number} */ v) => (v - lo) / (hi - lo);
  return { thr: pos(thrL), det: pos(output.logit), margin: output.logit_margin_to_thr ?? null, lo, hi,
    rank: output.rank ?? null, k: output.k ?? null, rankMargin: output.rank_margin_to_k ?? null };
}

/**
 * Lineage nodes (oldest first) for the clickable chain: ancestors + the current slot + following frames.
 * @param {any} origin link 3 data @param {any} memory link 9 data @param {number} index current frame @param {number} slot
 */
export function lineageNodes(origin, memory, index, slot) {
  const anc = ((origin && origin.lineage && origin.lineage.ancestors) || []).slice().reverse();
  const nodes = anc.map((/** @type {any} */ a) => ({ index: a.index, slot: a.slot, kind: a.kind, status: a.status, score: a.score, boost: !!a.kept_by_boost, current: false }));
  nodes.push({ index, slot, kind: origin ? origin.kind : 'other', status: null, score: null, boost: !!(memory && memory.kept_by_boost), current: true });
  for (const x of (memory && memory.next) || []) nodes.push({ index: x.index, slot: x.slot, kind: 'memory', status: x.status, score: x.score, boost: false, current: false });
  return nodes;
}

/**
 * Store patch for a deep link {tab, state}. Unknown/null state keys are dropped; selection keys not given are cleared
 * only when a detection or query is selected.
 * @param {{tab: string, state?: Record<string, any>}} dl
 */
export function deepLinkPatch(dl) {
  /** @type {Record<string, any>} */
  const patch = {};
  const st = dl.state || {};
  for (const k of ['selectedDet', 'selectedQuery', 'selectedTrack', 'selectedGt', 'layer', 'frame', 'seq']) {
    if (st[k] !== undefined && st[k] !== null) patch[k] = st[k];
  }
  if ('selectedDet' in patch || 'selectedQuery' in patch) {
    for (const k of ['selectedDet', 'selectedQuery', 'selectedTrack', 'selectedGt']) if (!(k in patch)) patch[k] = null;
  }
  return patch;
}

/** One-line text for missing capabilities. @param {any[] | undefined} needs */
export function needsText(needs) {
  if (!needs || !needs.length) return '';
  return needs.map((n) => `${n.flag}: ${n.provides} (${n.how})`).join('; ');
}

/**
 * Score sparkline geometry: points in [0,1]^2 for layer scores plus the threshold height.
 * @param {(number | null)[]} scores @param {number} thr
 */
export function sparkPoints(scores, thr) {
  const n = scores.length;
  const pts = scores.map((v, i) => ({ x: n > 1 ? i / (n - 1) : 0.5, y: v === null || v === undefined ? null : Math.max(0, Math.min(1, v)) }));
  return { pts, thr: Math.max(0, Math.min(1, thr)) };
}
