// @ts-check
/**
 * Pure helpers of the Insights & AI tab (no DOM): study filtering, finding ranking/filtering, prompt placeholder
 * filling from the current run/selection, health interpretation. Unit-tested in tests/frontend/test_insights.js.
 */

export const SEVERITIES = /** @type {const} */ (['high', 'medium', 'low', 'info']);
export const LEVELS = /** @type {const} */ (['observation', 'correlation', 'hypothesis']);

/** @param {string} s */
export function severityRank(s) {
  const i = SEVERITIES.indexOf(/** @type {any} */ (s));
  return i < 0 ? SEVERITIES.length : i;
}

/**
 * @typedef {Object} StudyMeta
 * @property {string} id
 * @property {string} title
 * @property {string} category
 * @property {string} description
 * @property {string[]} requires
 * @property {string | null} template
 */

/**
 * Filter the study catalogue.
 * @param {StudyMeta[]} studies
 * @param {{category?: string, text?: string, requirement?: string, applicability?: Record<string, {applicable: boolean, reason: string}> | null, onlyApplicable?: boolean, kind?: 'all' | 'hand' | 'template'}} f
 * @returns {StudyMeta[]}
 */
export function filterStudies(studies, f) {
  const text = (f.text || '').trim().toLowerCase();
  const words = text ? text.split(/\s+/) : [];
  return studies.filter((s) => {
    if (f.category && f.category !== 'all' && s.category !== f.category) return false;
    if (f.requirement && f.requirement !== 'all') {
      if (f.requirement === 'none') { if (s.requires.length) return false; } else if (!s.requires.includes(f.requirement)) return false;
    }
    if (f.kind === 'hand' && s.template) return false;
    if (f.kind === 'template' && !s.template) return false;
    if (f.onlyApplicable && f.applicability) {
      const a = f.applicability[s.id];
      if (a && !a.applicable) return false;
    }
    if (words.length) {
      const hay = `${s.id} ${s.title} ${s.description}`.toLowerCase();
      if (!words.every((w) => hay.includes(w))) return false;
    }
    return true;
  });
}

/**
 * Ranked findings filtered by severity set, category, level and text; keeps the backend order (already ranked).
 * @param {any[]} ranked
 * @param {{severities?: Set<string>, category?: string, level?: string, text?: string, hideInfo?: boolean}} f
 */
export function filterFindings(ranked, f) {
  const text = (f.text || '').trim().toLowerCase();
  return (ranked || []).filter((x) => {
    if (f.severities && f.severities.size && !f.severities.has(x.severity)) return false;
    if (f.hideInfo && x.severity === 'info') return false;
    if (f.category && f.category !== 'all' && x.category !== f.category) return false;
    if (f.level && f.level !== 'all' && x.level !== f.level) return false;
    if (text && !`${x.study_id} ${x.title}`.toLowerCase().includes(text)) return false;
    return true;
  });
}

/** Stable re-rank (used when merging results client-side). @param {any[]} findings */
export function rankFindings(findings) {
  const lv = { hypothesis: 0, correlation: 1, observation: 2 };
  return findings.map((f, i) => ({ f, i })).sort((a, b) => (severityRank(a.f.severity) - severityRank(b.f.severity))
    || ((b.f.score || 0) - (a.f.score || 0))
    || ((/** @type {any} */ (lv)[a.f.level] ?? 3) - (/** @type {any} */ (lv)[b.f.level] ?? 3))
    || (a.i - b.i)).map((x) => x.f);
}

/** Count findings per severity. @param {any[]} findings */
export function severityCounts(findings) {
  /** @type {Record<string, number>} */
  const out = { high: 0, medium: 0, low: 0, info: 0 };
  for (const f of findings || []) out[f.severity] = (out[f.severity] || 0) + 1;
  return out;
}

/** Placeholder names in a template ({name}). @param {string} template */
export function extractPlaceholders(template) {
  const out = new Set();
  for (const m of String(template).matchAll(/\{([a-z_]+)\}/g)) out.add(m[1]);
  return Array.from(out).sort();
}

/**
 * Fill {placeholders}; unknown/empty ones stay as {name} and are reported as missing.
 * @param {string} template
 * @param {Record<string, any>} values
 * @returns {{text: string, missing: string[]}}
 */
export function fillTemplate(template, values) {
  const missing = new Set();
  const text = String(template).replace(/\{([a-z_]+)\}/g, (all, k) => {
    const v = values[k];
    if (v === undefined || v === null || v === '') { missing.add(k); return all; }
    return String(v);
  });
  return { text, missing: Array.from(missing).sort() };
}

/**
 * Placeholder values from the app state (run, selection, filters) plus optional extras (finding, study, frame data).
 * @param {any} s AppState
 * @param {{frame?: any, finding?: any, profile?: any, classes?: string[]}} [extra]
 * @returns {Record<string, any>}
 */
export function placeholderValues(s, extra = {}) {
  /** @type {Record<string, any>} */
  const v = {
    run: s.run || null,
    run_b: s.runB || null,
    seq: s.seq || null,
    frame: s.seq ? s.frame : null,
    det_id: s.selectedDet,
    slot: s.selectedQuery,
    track_id: s.selectedTrack,
    gt_id: s.selectedGt,
    layer: s.layer,
    score_thr: s.filters ? s.filters.scoreThr : null,
    dist_thr: s.filters ? s.filters.distThr : null,
  };
  if (extra.profile) v.config_name = extra.profile.config_name || extra.profile.configName || null;
  const fr = extra.frame;
  const classes = extra.classes || [];
  if (fr && s.selectedDet !== null && s.selectedDet !== undefined) {
    const d = (fr.detections || []).find((/** @type {any} */ x) => x.id === s.selectedDet);
    if (d) {
      if (v.slot === null || v.slot === undefined) v.slot = d.query;
      v.cls = classes[d.cls] ?? String(d.cls);
    }
  } else if (fr && s.selectedGt !== null && s.selectedGt !== undefined) {
    const g = (fr.gt || []).find((/** @type {any} */ x) => x.id === s.selectedGt);
    if (g) v.cls = classes[g.cls] ?? String(g.cls);
  }
  if (extra.profile && v.slot !== null && v.slot !== undefined) {
    const g = (extra.profile.slot_groups || []).find((/** @type {any} */ x) => v.slot >= x.start && v.slot < x.start + x.count);
    if (g) v.slot_kind = g.kind;
  }
  if (extra.finding) {
    v.study_id = extra.finding.study_id;
    v.finding_title = extra.finding.title;
  }
  for (const k of Object.keys(v)) if (v[k] === undefined) v[k] = null;
  return v;
}

/** Selection object sent to the backend context builder. @param {any} s */
export function selectionFromState(s) {
  if (!s.seq) return null;
  /** @type {Record<string, any>} */
  const out = { seq: s.seq, frame: s.frame };
  if (s.selectedDet !== null && s.selectedDet !== undefined) out.det = s.selectedDet;
  if (s.selectedQuery !== null && s.selectedQuery !== undefined) out.q = s.selectedQuery;
  if (s.selectedTrack !== null && s.selectedTrack !== undefined) out.trk = s.selectedTrack;
  if (s.selectedGt !== null && s.selectedGt !== undefined) out.gt = s.selectedGt;
  if (s.layer !== null && s.layer !== undefined) out.layer = s.layer;
  return out;
}

/**
 * Status of the AI endpoint for the badge.
 * @param {any} health response of GET /api/x/insights/health (or null while loading / on error)
 * @returns {{kind: 'tp' | 'fp' | 'warn' | 'neutral', text: string, title: string}}
 */
export function healthStatus(health) {
  if (!health) return { kind: 'neutral', text: 'AI: checking…', title: 'Probing the local AI endpoint' };
  if (health.ok) return { kind: 'tp', text: 'AI: online', title: `${health.base_url} · models: ${(health.models || []).join(', ') || '—'}` };
  if (health.kind === 'refused' || health.kind === 'ai_refused') return { kind: 'fp', text: 'AI: refused', title: health.error || 'base_url refused' };
  return { kind: 'warn', text: 'AI: offline', title: health.error || 'endpoint not reachable' };
}

/**
 * Prompts of the library flattened with their category, filtered by category and text.
 * @param {any} lib GET /prompts response
 * @param {{category?: string, text?: string}} f
 */
export function filterPrompts(lib, f) {
  const out = [];
  const text = (f.text || '').trim().toLowerCase();
  for (const c of (lib && lib.categories) || []) {
    if (f.category && f.category !== 'all' && c.category !== f.category) continue;
    for (const p of c.prompts || []) {
      if (text && !`${p.id} ${p.title} ${p.template} ${(p.refs || []).join(' ')}`.toLowerCase().includes(text)) continue;
      out.push({ ...p, category: c.category });
    }
  }
  return out;
}

/** True when a link is an internal workbench deep link (#/tab?...). @param {string} link */
export function isDeepLink(link) {
  return typeof link === 'string' && /^#\/[a-z-]+(\?|$)/.test(link);
}

// ---------------------------------------------------------------------------------------------- label review

/** Columns of the review CSV (same as GET /api/x/insights/labels/{run}?format=csv). */
export const LABEL_CSV_COLUMNS = ['score', 'seq', 'index', 'gt_id', 'track_id', 'cls', 'range_m', 'reasons'];

/**
 * Review rows (rows of GET /api/x/insights/labels/{run}) with at least one of the chosen reason codes (none chosen =
 * all) and a score of at least ``minScore``; keeps the backend order (best first).
 * @param {any[]} rows
 * @param {{reasons?: Iterable<string> | null, minScore?: number | null}} [f]
 */
export function filterLabelRows(rows, f = {}) {
  const want = new Set(f.reasons || []);
  const min = Number.isFinite(Number(f.minScore)) ? Number(f.minScore) : 0;
  return (rows || []).filter((r) => r.score >= min && (!want.size || (r.reasons || []).some((/** @type {any} */ x) => want.has(x.code))));
}

/**
 * CSV field: text starting with = + - @ tab or CR gets a leading ' (spreadsheet formula injection; numbers are left
 * alone, so a track id -1 stays -1); quoted when it holds a comma, quote or line break.
 * @param {any} v
 */
export function csvField(v) {
  let s = v === null || v === undefined ? '' : String(v);
  if (typeof v === 'string' && /^[=+\-@\t\r]/.test(s)) s = `'${s}`;
  return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

/**
 * CSV text of review rows: LABEL_CSV_COLUMNS, reasons = codes joined by ';', CRLF line ends (as the backend export).
 * @param {any[]} rows
 */
export function labelsCsv(rows) {
  const lines = [LABEL_CSV_COLUMNS.join(',')];
  for (const r of rows || []) {
    lines.push([r.score, r.seq, r.index, r.gt_id, r.track_id, r.cls_name ?? r.cls, r.range_m,
      (r.reasons || []).map((/** @type {any} */ x) => x.code).join(';')].map(csvField).join(','));
  }
  return `${lines.join('\r\n')}\r\n`;
}

/**
 * Reason chips of the review: [{value, label 'code (n)'}] in the order of ``byReason`` (backend: weight order).
 * @param {Record<string, number> | null | undefined} byReason
 */
export function reasonChips(byReason) {
  return Object.entries(byReason || {}).map(([code, n]) => ({ value: code, label: `${code} (${n})` }));
}

/**
 * One-line summary of a review document.
 * @param {{n_flagged?: number, n_gt?: number, frames_affected?: number} | null | undefined} doc
 */
export function labelSummary(doc) {
  if (!doc) return '';
  const n = doc.n_flagged || 0;
  const tot = doc.n_gt || 0;
  const pct = tot ? ` (${(100 * n / tot).toFixed(1)}%)` : '';
  return `${n} of ${tot} GT boxes${pct} in ${doc.frames_affected || 0} frames fail a label check`;
}
