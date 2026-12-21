// @ts-check
/**
 * Radar attributes tab: pure logic (no DOM). Rankings, distribution chart specs, the hypothesis presets, the scatter data
 * of the points route, the per-track series, the notes (including "radar debug disabled by common_transforms") and the
 * hand-over to the Sensor Player. Tested in tests/frontend/test_radar_attrs.js.
 */

export const HYPOTHESIS_LABEL = 'hypothesis (provisional thresholds, not a classifier)';
export const DEBUG_LABEL = 'debug fields (not model input)';
export const DEFAULT_VIEWS = [{ value: 'ranking', label: 'Ranking' }, { value: 'dist', label: 'Distributions' }, { value: 'scatter', label: 'Scatter' },
  { value: 'presets', label: 'Hypotheses' }, { value: 'track', label: 'Track' }];

/** Per-box features added by the radar scan analysis (backend radar_scans): label for tables and tooltips. */
export const FEATURE_LABELS = /** @type {Record<string, string>} */ ({
  used_share: "share of the box's radar points that pass the model's scan / validity filter (grid crop and voxel caps not replicated)",
  fresh_share: 'share of the box radar points from the newest scans of their sensor (scan_age at most the setting radar_scans.fresh_max_age)',
});

/** Tooltip of a ranking attribute (empty for fields without a label). @param {string} attr */
export function featureTitle(attr) { return FEATURE_LABELS[attr] || ''; }

/** @param {any} v @param {number} [d] */
export function fmt(v, d = 2) {
  if (v === null || v === undefined || (typeof v === 'number' && !Number.isFinite(v))) return '—';
  if (typeof v !== 'number') return String(v);
  return Number.isInteger(v) ? String(v) : v.toFixed(d);
}

/** @param {number | null | undefined} r @param {number} [d] */
export function pct(r, d = 0) { return r === null || r === undefined || !Number.isFinite(r) ? '—' : `${(r * 100).toFixed(d)} %`; }

/** Group choices for the A / B selectors, with the sizes. @param {any} doc */
export function groupOptions(doc) {
  return ((doc && doc.groups) || []).map((/** @type {any} */ g) => ({ value: g.id, label: `${g.label} (${g.n_boxes} boxes, ${g.n_points} points)` }));
}

/** Request body of the summary job from the tab state. @param {any} ts */
export function summaryBody(ts) {
  return { sensor: ts.sensor || '', a: ts.a || '', b: ts.b || '', where: (ts.where || '').trim(), selection: ts.selection || [], dist_thr: ts.distThr || '', score_thr: ts.scoreThr || '' };
}

/**
 * Query of GET points: exactly the question of the summary request (the server finds the finished summary by it), plus the plot
 * columns. The selection travels as JSON.
 * @param {any} ts @param {Record<string, any>} extra
 */
export function pointsQuery(ts, extra) {
  const b = summaryBody(ts);
  const { selection, ...rest } = b;
  return { ...rest, selection: selection && selection.length ? JSON.stringify(selection) : '', ...extra };
}

/** Same key = same server result: the tab re-requests only when this changes. @param {string} run @param {any} ts */
export function summaryKey(run, ts) { return JSON.stringify([run, summaryBody(ts)]); }

/**
 * Rows of the separability ranking (best first). `sep` = max(AUROC, 1 - AUROC) in [0.5, 1]; the direction says which group has
 * the higher values; `ci` is the sequence bootstrap interval of the AUROC (null when fewer than 5 sequences).
 * @param {any} doc @param {{debugOnly?: boolean, search?: string}} [o]
 */
export function rankingRows(doc, o = {}) {
  const q = (o.search || '').toLowerCase();
  return (((doc && doc.separability && doc.separability.ranking) || []))
    .filter((/** @type {any} */ r) => (!o.debugOnly || r.kind === 'debug') && (!q || String(r.attr).toLowerCase().includes(q)))
    .map((/** @type {any} */ r, /** @type {number} */ k) => ({
      rank: k + 1, attr: r.attr, kind: r.kind, model_input: !!r.model_input, sep: r.sep, auroc: r.auroc, ks: r.ks, direction: r.direction,
      ci: r.ci ? `${fmt(r.ci[0], 2)} .. ${fmt(r.ci[1], 2)}` : 'n/a', stable: r.stable, integer: !!r.integer, n_a: r.n_a, n_b: r.n_b,
      best_bin: r.best_bin ? `${r.best_bin} (${fmt(r.best_bin_sep)})` : '—',
      candidate: !r.model_input && r.kind === 'debug' && r.stable === true,
    }));
}

/** Per-range-bin rows of one attribute. @param {any} doc @param {string} attr */
export function binRows(doc, attr) {
  return (((doc && doc.separability && doc.separability.rows) || [])).filter((/** @type {any} */ r) => r.attr === attr);
}

/**
 * Chart spec of one attribute: `cdf` = a line per group over the shared bin edges, `hist` = per-group share per bin (bars).
 * Integer-valued attributes (quality flags, device role) have one bin per value.
 * @param {any} doc @param {'boxes' | 'points'} unit @param {string} attr @param {'cdf' | 'hist'} mode
 */
export function distSpec(doc, unit, attr, mode) {
  const d = doc && doc.dist && doc.dist[unit] && doc.dist[unit][attr];
  if (!d) return null;
  const names = Object.keys(d.groups);
  const labels = d.integer ? d.values.map((/** @type {number} */ v) => fmt(v)) : (mode === 'cdf' ? d.edges : d.edges.slice(0, -1)).map((/** @type {number} */ v) => fmt(v, 2));
  const series = names.map((g) => {
    const e = d.groups[g];
    const n = e.n || 1;
    const values = mode === 'cdf' ? e.cdf : e.hist.map((/** @type {number} */ c) => c / n);
    return { name: `${g} (${e.n})`, values };
  });
  return { integer: !!d.integer, labels, series, groups: names };
}

/** Attributes that have a distribution for this unit, best separator first. @param {any} doc @param {'boxes' | 'points'} unit */
export function distAttrs(doc, unit) {
  const have = new Set(Object.keys((doc && doc.dist && doc.dist[unit]) || {}));
  const order = (((doc && doc.separability && doc.separability.ranking) || [])).map((/** @type {any} */ r) => r.attr).filter((/** @type {string} */ a) => have.has(a));
  return [...order, ...Array.from(have).filter((a) => !order.includes(a))];
}

/** Presets as table rows: hit rate on the target group next to the control group, plus every other group. @param {any} doc */
export function presetRows(doc) {
  return ((doc && doc.presets) || []).map((/** @type {any} */ p) => {
    const hl = p.headline || {};
    return {
      id: p.id, label: p.label, applicable: p.applicable !== false, where: p.where, hypothesis: p.hypothesis, notes: p.notes || [],
      target: hl.target || null, control: hl.control || null,
      hits: Object.entries(p.hits || {}).map(([g, v]) => ({ group: g, ...(/** @type {any} */ (v)) })),
      verdict: presetVerdict(hl),
    };
  });
}

/** One plain sentence: how many of the target group the rule catches and how many of the control it wrongly catches. @param {any} hl */
export function presetVerdict(hl) {
  if (!hl || !hl.target) return 'no target group in this run';
  const t = hl.target, c = hl.control;
  const base = `catches ${pct(t.rate)} of ${t.group} (${t.hit} / ${t.n})`;
  return c ? `${base}, and ${pct(c.rate)} of ${c.group} (${c.hit} / ${c.n})` : base;
}

/** Notes shown above the results; the common_transforms note is flagged as a warning. @param {any} doc @param {any} cat */
export function noteItems(doc, cat) {
  /** @type {Array<{text: string, kind: 'warn' | 'info'}>} */
  const out = [];
  const seen = new Set();
  for (const n of [...((cat && cat.notes) || []), ...((doc && doc.notes) || [])]) {
    const t = String(n);
    if (seen.has(t)) continue;
    seen.add(t);
    out.push({ text: t, kind: /disabled by common_transforms|debug fields off|no capture-only/i.test(t) ? 'warn' : 'info' });
  }
  for (const e of (doc && doc.errors) || []) out.push({ text: `sequence ${e.seq} skipped: ${e.error}`, kind: 'warn' });
  return out;
}

/** True when the run has no debug fields (only the model's raw radar columns can be analysed). @param {any} cat */
export function lacksDebug(cat) { return !cat || !cat.has_debug; }

/**
 * ScatterPlot input from the points route. Every point keeps its (seq, frame) in `meta`; the plot's `i` is the index into it.
 * @param {any} res body of GET points @param {number} [bins]
 */
export function scatterData(res, bins = 40) {
  /** @type {Array<{seq: string, frame: number, id: number, group: string}>} */
  const meta = [];
  /** @type {Array<[number, number, string, number, number]>} */
  const points = [];
  /** @type {Record<string, number>} */
  const groups = {};
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const [g, rows] of Object.entries((res && res.groups) || {})) {
    for (const r of /** @type {any[]} */ (rows)) {
      if (!Number.isFinite(r[0]) || !Number.isFinite(r[1])) continue;
      x0 = Math.min(x0, r[0]); x1 = Math.max(x1, r[0]); y0 = Math.min(y0, r[1]); y1 = Math.max(y1, r[1]);
      meta.push({ seq: (res.seqs || [])[r[2]] || '', frame: r[3], id: r[4], group: g });
      points.push([r[0], r[1], g, meta.length - 1, r[3]]);
      groups[g] = (groups[g] || 0) + 1;
    }
  }
  if (!points.length) return { data: null, meta };
  if (x1 === x0) x1 = x0 + 1;
  if (y1 === y0) y1 = y0 + 1;
  const edges = (/** @type {number} */ a, /** @type {number} */ b) => Array.from({ length: bins + 1 }, (_v, k) => a + ((b - a) * k) / bins);
  const counts = new Array(bins * bins).fill(0);
  for (const p of points) {
    const ix = Math.min(bins - 1, Math.floor(((p[0] - x0) / (x1 - x0)) * bins));
    const iy = Math.min(bins - 1, Math.floor(((p[1] - y0) / (y1 - y0)) * bins));
    counts[iy * bins + ix] += 1;
  }
  return { data: { x_edges: edges(x0, x1), y_edges: edges(y0, y1), counts, nx: bins, ny: bins, points, groups, x: res.x, y: res.y, n: points.length }, meta };
}

/** Navigation patch that opens the Sensor Player at a frame (the player reads run, seq and frame from the store). @param {string} seq @param {number} frame */
export function playerPatch(seq, frame) { return { seq, frame: Math.max(0, Math.floor(frame)) }; }

/** Line chart spec of one per-frame series of a track (null = no value in that frame). @param {any} tr body of GET track @param {string} name */
export function trackSpec(tr, name) {
  const src = (tr && (tr.features && name in tr.features ? tr.features[name] : tr.fields && tr.fields[name])) || null;
  if (!src) return null;
  return { xLabels: (tr.frames || []).map((/** @type {number} */ f) => String(f)), series: [{ name, values: src }], points: true };
}

/** Names offered for the track view: features first, then fields. @param {any} tr */
export function trackNames(tr) {
  return [...Object.keys((tr && tr.features) || {}), ...Object.keys((tr && tr.fields) || {})];
}

/** Candidate list for a new dataset: stable separators that are not model inputs. @param {any} doc */
export function candidateLines(doc) {
  const by = new Map((((doc && doc.separability && doc.separability.ranking) || [])).map((/** @type {any} */ r) => [r.attr, r]));
  return ((doc && doc.dataset_candidates) || []).map((/** @type {string} */ a) => {
    const r = /** @type {any} */ (by.get(a));
    return r ? `${a}: separation ${fmt(r.sep)} (${r.direction}), CI ${r.ci ? `${fmt(r.ci[0])}..${fmt(r.ci[1])}` : 'n/a'}` : a;
  });
}

/** Markdown of the ranking for a report / ticket. @param {any} doc */
export function rankingMarkdown(doc) {
  const rows = rankingRows(doc);
  const head = `# Radar attribute ranking: ${doc.run} (${doc.params.a} vs ${doc.params.b})\n\n${HYPOTHESIS_LABEL}\n\n| # | attribute | kind | separation | AUROC | CI | direction |\n|---|---|---|---|---|---|---|\n`;
  return head + rows.map((r) => `| ${r.rank} | ${r.attr} | ${r.model_input ? 'model input' : r.kind} | ${fmt(r.sep)} | ${fmt(r.auroc)} | ${r.ci} | ${r.direction} |`).join('\n') + '\n';
}

/**
 * Selection text "seq:first-last:track" (one per line or comma separated) -> backend selection list. Lines that do not parse
 * are returned in `bad` (the tab shows them; nothing is guessed).
 * @param {string} text
 */
export function parseSelection(text) {
  /** @type {Array<{seq: string, start_index: number, end_index: number, track_id: number}>} */
  const items = [];
  /** @type {string[]} */
  const bad = [];
  for (const raw of String(text || '').split(/[\n,;]+/)) {
    const line = raw.trim();
    if (!line) continue;
    const m = /^([A-Za-z0-9_.-]+):(\d+)-(\d+):(\d+)$/.exec(line);
    if (!m || Number(m[2]) > Number(m[3])) { bad.push(line); continue; }
    items.push({ seq: m[1], start_index: Number(m[2]), end_index: Number(m[3]), track_id: Number(m[4]) });
  }
  return { items, bad };
}
