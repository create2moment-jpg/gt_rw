// @ts-check
/**
 * FP population search (W20) and trace diff (W21): pure logic, no DOM. Rows for the "Similar FPs" card, saved-cohort
 * predicates for "open as cohort", the FP cluster table, and the ranked "what changed" list of a trace diff.
 * Backend: /api/x/explain/runs/{run}/(fp-clusters|frames/{seq}/{i}/similar|frames/{seq}/{i}/diff).
 * Unit-tested in tests/frontend/test_explain_population.js.
 */

/** Max characters of a cohort predicate (backend MAX_PREDICATE_CHARS = 4000, keep a margin). */
export const MAX_PREDICATE = 3800;

/** SQL string literal. @param {string} s */
export const sqlStr = (s) => `'${String(s).replace(/'/g, "''")}'`;

/**
 * Rows of the "Similar FPs" card.
 * @param {any} res similar payload
 * @returns {{key: string, label: string, distance: number, pct: number, shared: string[], top: string, kind: string, sensor: string, group: string, sameFrame: boolean, planted: string | null, patch: Record<string, any>}[]}
 */
export function similarRows(res) {
  return ((res && res.similar) || []).map((/** @type {any} */ s) => ({
    key: s.key, label: `${s.seq_id}/${s.index} · det ${s.det_id}`, distance: s.distance, pct: Math.round(100 * Math.max(0, 1 - (s.distance || 0))),
    shared: s.shared_factors || [], top: s.top_factor || '—', kind: s.kind || 'hypothesis', sensor: s.dominant_sensor || '—',
    group: s.slot_group || '—', sameFrame: !!s.same_frame, planted: s.planted_cause || null,
    patch: { seq: s.seq_id, frame: s.index, selectedDet: s.det_id, selectedQuery: null, selectedTrack: null, selectedGt: null },
  }));
}

/**
 * Saved-cohort body for a set of FPs (similar list or a cluster): `where` selects the GT objects of the frames that
 * contain them (object_state), `fp_where` selects exactly these predictions (pred_as_object), fp_mode 'predicate'.
 * Keys beyond the predicate budget are dropped (truncated = true).
 * @param {{seq_id: string, index: number, det_id: number}[]} items @param {string} run @param {string} title
 */
export function cohortFromFps(items, run, title) {
  const seen = new Set();
  /** @type {string[]} */ const keys = [];
  /** @type {string[]} */ const frames = [];
  const fseen = new Set();
  let truncated = false;
  const sorted = (items || []).slice().sort((a, b) => (a.seq_id < b.seq_id ? -1 : a.seq_id > b.seq_id ? 1 : a.index - b.index || a.det_id - b.det_id));
  const build = () => ({
    where: frames.length ? `(seq_id || '/' || frame_index) IN (${frames.map(sqlStr).join(', ')})` : '0',
    fp: `model_id = ${sqlStr(run)} AND (seq_id || '/' || frame_index || '/' || det_id) IN (${keys.map(sqlStr).join(', ')})`,
  });
  for (const it of sorted) {
    const k = `${it.seq_id}/${it.index}/${it.det_id}`;
    if (seen.has(k)) continue;
    const f = `${it.seq_id}/${it.index}`;
    keys.push(k);
    const newFrame = !fseen.has(f);
    if (newFrame) frames.push(f);
    const b = build();
    if (b.where.length > MAX_PREDICATE || b.fp.length > MAX_PREDICATE) {
      keys.pop();
      if (newFrame) frames.pop();
      truncated = true;
      break;
    }
    seen.add(k);
    if (newFrame) fseen.add(f);
  }
  const b = build();
  return { title, where: b.where, fp_where: b.fp, fp_mode: 'predicate', models: [run], n: keys.length, truncated,
    description: `${keys.length} FP(s) of ${run} selected by trace-signature similarity${truncated ? ' (truncated to fit the predicate size)' : ''}` };
}

/**
 * Evidence dataset version that contains a run as a model (first listed), or null.
 * @param {any[]} datasets GET /api/x/evidence/datasets @param {string} run
 */
export function datasetForRun(datasets, run) {
  const d = (datasets || []).find((x) => !x.error && Array.isArray(x.models) && x.models.includes(run));
  return d ? d.dataset_version : null;
}

/** Cohort id (backend rule ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$). @param {string} prefix @param {string} key */
export function cohortIdFor(prefix, key) {
  const s = `${prefix}_${key}`.toLowerCase().replace(/[^a-z0-9_-]+/g, '_').replace(/_+/g, '_').replace(/^[^a-z0-9]+/, '').slice(0, 64);
  return s || 'fp_cohort';
}

/** Short text for a list of {group|class|code, n}. @param {any[]} xs @param {string} k @param {number} [n] */
export function topList(xs, k, n = 2) {
  return (xs || []).slice(0, n).map((x) => `${x[k]} ${x.n}`).join(', ');
}

/**
 * FP cluster table rows.
 * @param {any} res fp-clusters payload
 */
export function clusterRows(res) {
  const pl = new Map(((res && res.planted && res.planted.by_cause) || []).map((/** @type {any} */ p) => [p.cluster, p]));
  return ((res && res.clusters) || []).map((/** @type {any} */ c) => {
    const ego = c.ego || {};
    const nearDist = (c.distance_m && c.distance_m.median !== null && c.distance_m.median !== undefined) ? `${Math.round(c.distance_m.median)} m` : '—';
    return {
      id: c.id, rank: c.rank, label: c.label, n: c.n, share: c.share, pct: Math.round(100 * (c.share || 0)),
      measured: c.measured_share, top: c.top_factor,
      context: [`class ${topList(c.classes, 'class')}`, `median ${nearDist}`, `slots ${topList(c.slot_group, 'group')}`,
        ego.speed_median_m_s !== null && ego.speed_median_m_s !== undefined ? `ego ${ego.speed_median_m_s.toFixed(1)} m/s` : null,
        ego.turning_share !== null && ego.turning_share !== undefined ? `turning ${Math.round(100 * ego.turning_share)}%` : null].filter(Boolean).join(' · '),
      examples: (c.examples || []).map((/** @type {any} */ e) => ({ why: e.why, label: `${e.seq_id}/${e.index} det ${e.det_id}`,
        patch: { seq: e.seq_id, frame: e.index, selectedDet: e.det_id, selectedQuery: null, selectedTrack: null, selectedGt: null } })),
      planted: c.planted ? Object.entries(c.planted).map(([k, v]) => `${k} ${v}`).join(', ') : '',
      purity: pl.get(c.id) ? pl.get(c.id).purity : null,
      members: (c.members || []).map((/** @type {string} */ m) => { const [seq, idx, det] = m.split('/'); return { seq_id: seq, index: Number(idx), det_id: Number(det) }; }),
    };
  });
}

/**
 * Trace diff for display: ranked links (bar = magnitude) and the top changes.
 * @param {any} d diff payload
 */
export function diffRows(d) {
  if (!d) return { ranked: [], changes: [], unchanged: [] };
  const ranked = (d.ranked || []).map((/** @type {any} */ x) => ({ id: x.id, title: x.title, magnitude: x.magnitude, pct: Math.round(100 * (x.magnitude || 0)), summary: x.summary }));
  const changed = new Set(ranked.map((/** @type {any} */ x) => x.id));
  const unchanged = (d.links || []).filter((/** @type {any} */ l) => !changed.has(l.id)).map((/** @type {any} */ l) => l.title);
  const changes = (d.what_changed || []).map((/** @type {any} */ c) => ({ link: c.link_title, label: c.label, a: fmtVal(c.a), b: fmtVal(c.b),
    delta: c.delta === null || c.delta === undefined ? '' : (c.delta > 0 ? '+' : '') + fmtVal(c.delta), magnitude: c.magnitude, pct: Math.round(100 * (c.magnitude || 0)) }));
  return { ranked, changes, unchanged };
}

/** Compact value text. @param {any} v */
export function fmtVal(v) {
  if (v === null || v === undefined) return '—';
  if (typeof v === 'boolean') return v ? 'yes' : 'no';
  if (typeof v === 'number') return Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 1 ? v.toFixed(2) : v.toFixed(3);
  if (Array.isArray(v)) return '[' + v.map((x) => (typeof x === 'number' ? x.toFixed(1) : String(x))).join(', ') + ']';
  return String(v);
}

/**
 * Query for the diff route from the explained target and the Compare hand-off.
 * @param {{det: number | null, slot: number | null}} t @param {string} runB @param {number | null | undefined} bDet
 * @param {Record<string, any>} th thresholds
 */
export function diffQuery(t, runB, bDet, th) {
  /** @type {Record<string, any>} */
  const q = { run_b: runB, ...th };
  if (t.det !== null && t.det !== undefined) q.det = t.det; else if (t.slot !== null && t.slot !== undefined) q.slot = t.slot;
  if (bDet !== null && bDet !== undefined) q.b_det = bDet;
  return q;
}
