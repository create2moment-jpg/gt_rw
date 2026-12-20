// @ts-check
/**
 * Regression check (negative effects) tab: pure logic (no DOM). Verdict, recall rows with colour classes and intervals, new misses with their
 * frame links, first-detection rows, false-positive rows, request bodies and the Markdown export. Tested in tests/frontend/test_negative_effects.js.
 */

export const LABEL = 'negative-effect report: variant B against baseline A on the same frames';
export const STATUS_TEXT = /** @type {Record<string, {text: string, kind: string, title: string}>} */ ({
  worse: { text: 'worse', kind: 'fp', title: 'the whole bootstrap interval of the recall difference is below the margin (fails the verdict: class, group and overall rows)' },
  review: { text: 'review', kind: 'warn', title: 'a single cell whose whole interval is below the margin: screened, not tested, does not fail the verdict' },
  better: { text: 'better', kind: 'tp', title: 'the whole interval is above the margin' },
  ok: { text: 'within noise', kind: 'neutral', title: 'the interval contains 0' },
  too_few: { text: 'too few', kind: 'warn', title: 'too few GT objects (or sequences) to judge this row: not judged' },
  no_interval: { text: 'no interval', kind: 'warn', title: 'too few common sequences for a bootstrap interval' },
});
export const VERDICT_KIND = /** @type {Record<string, string>} */ ({ pass: 'tp', fail: 'fp', inconclusive: 'warn' });

/** @param {any} v @param {number} [d] */
export function fmt(v, d = 2) {
  if (v === null || v === undefined || (typeof v === 'number' && !Number.isFinite(v))) return '—';
  if (typeof v !== 'number') return String(v);
  return Number.isInteger(v) ? String(v) : v.toFixed(d);
}

/** Recall as a percentage. @param {number | null | undefined} r @param {number} [d] */
export function pct(r, d = 1) { return r === null || r === undefined || !Number.isFinite(r) ? '—' : `${(r * 100).toFixed(d)} %`; }

/** A recall difference in percentage points with its sign ("−3.2 pp"). @param {number | null | undefined} d */
export function pp(d) {
  if (d === null || d === undefined || !Number.isFinite(d)) return '—';
  const v = d * 100;
  if (Math.abs(v) < 0.05) return '0.0 pp';
  return `${v < 0 ? '−' : '+'}${Math.abs(v).toFixed(1)} pp`;
}

/** @param {number[] | null | undefined} ci */
export function ciText(ci) { return ci ? `${pp(ci[0])} .. ${pp(ci[1])}` : 'n/a'; }

/** CSS class of a delta: red when the interval is wholly below 0, green when wholly above, else neutral. @param {any} row */
export function deltaClass(row) {
  if (row.status === 'worse') return 'ne-neg';
  if (row.status === 'review') return 'ne-review';
  if (row.status === 'better') return 'ne-pos';
  return row.status === 'too_few' || row.status === 'no_interval' ? 'ne-dim' : '';
}

/** @param {string} status */
export function statusInfo(status) { return STATUS_TEXT[status] || { text: status, kind: 'neutral', title: '' }; }

/** Headline and reasons of the verdict. @param {any} doc */
export function verdictView(doc) {
  const v = (doc && doc.verdict) || { status: 'inconclusive', reasons: [] };
  const head = { pass: 'PASS: no negative effect found', fail: 'FAIL: negative effect found', inconclusive: 'INCONCLUSIVE: cannot be judged' }[/** @type {'pass'} */ (v.status)] || String(v.status);
  return { status: v.status, kind: VERDICT_KIND[v.status] || 'neutral', headline: head, reasons: v.reasons || [] };
}

/** Where the compared frames come from, as lines. @param {any} doc */
export function comparabilityLines(doc) {
  const c = doc && doc.comparability;
  if (!c) return [];
  const lines = [`${c.sequences.length} common sequences, ${c.frames_common} common frames compared`];
  const d = c.frames_dropped || {};
  if (d.a_only || d.b_only) lines.push(`dropped (not in both runs): ${d.a_only} frames only in A, ${d.b_only} only in B${c.dropped_share ? ` (${(c.dropped_share * 100).toFixed(0)} %)` : ''}`);
  const s = c.sequences_dropped || {};
  if ((s.a_only || []).length) lines.push(`sequences only in A: ${s.a_only.join(', ')}`);
  if ((s.b_only || []).length) lines.push(`sequences only in B: ${s.b_only.join(', ')}`);
  return lines;
}

/**
 * Rows of the recall table for the chosen scope.
 * @param {any} doc @param {{scope?: 'cells' | 'rollups' | 'flagged' | 'all', search?: string}} [o]
 */
export function recallRows(doc, o = {}) {
  const scope = o.scope || 'cells';
  const q = (o.search || '').trim().toLowerCase();
  return ((doc && doc.recall && doc.recall.rows) || [])
    .filter((/** @type {any} */ r) => scope === 'all' || (scope === 'cells' && r.level === 'cell') || (scope === 'rollups' && r.level !== 'cell')
      || (scope === 'flagged' && (r.status === 'worse' || r.status === 'review' || r.status === 'better')))
    .filter((/** @type {any} */ r) => !q || `${r.class} ${r.range} ${r.motion} ${r.sector}`.toLowerCase().includes(q))
    .map((/** @type {any} */ r) => ({ ...r, id: `${r.level}|${r.class}|${r.range}|${r.motion}|${r.sector}`, delta_text: pp(r.delta), ci_text: ciText(r.ci),
      recall_a_text: pct(r.recall_a), recall_b_text: pct(r.recall_b), cls_name: deltaClass(r) }));
}

/** Counts of the recall rows by status (cells only). @param {any} doc */
export function statusCounts(doc) {
  /** @type {Record<string, number>} */ const out = {};
  for (const r of (doc && doc.recall && doc.recall.rows) || []) if (r.level === 'cell') out[r.status] = (out[r.status] || 0) + 1;
  return out;
}

/** Navigation patch that opens a frame in the Compare or Detections tab (the run A / run B of the header stay). @param {{seq: string, frame: number}} row */
export function framePatch(row) { return { seq: row.seq, frame: Math.max(0, Math.floor(row.frame)) }; }

/** Rows of a new-miss / new-hit list. @param {any} doc @param {'new_misses' | 'new_hits'} kind */
export function changeRows(doc, kind) {
  return (((doc && doc.changes && doc.changes[kind]) || []).map((/** @type {any} */ r) => ({ ...r, id: `${r.seq}|${r.frame}|${r.gt_id}`, where: r.control ? 'control' : '' })));
}

/** The pass / fail line of the control set (the rule counts GT tracks). @param {any} doc */
export function controlLine(doc) {
  const c = doc && doc.changes && doc.changes.control;
  if (!c || !c.given) return { kind: 'neutral', text: 'No control set given: the rule "zero lost, degraded or late GT tracks in the control set" was not checked.' };
  if (c.errored && c.errored.length) return { kind: 'fp', text: `FAIL: control sequence(s) could not be scanned: ${c.errored.join(', ')}.` };
  if (c.new_misses > 0) return { kind: 'fp', text: `FAIL: ${c.new_misses} control GT track(s) lost or degraded in B (kept under ${fmt((c.keep_share ?? 0.5) * 100, 0)} % of A's frames) or detected more than ${c.later_frames} frames later (within ${fmt(c.max_range_m, 0)} m); the rule is zero.` };
  if (c.sequences_found === 0) return { kind: 'warn', text: `Control set not checked: none of its ${c.sequences.length} sequence(s) is among the compared sequences.` };
  if (c.missing && c.missing.length) return { kind: 'warn', text: `Partly checked, so not a pass: ${c.missing.join(', ')} not among the compared sequences (${c.n_tracks} track(s) in the others, none lost, degraded or late).` };
  return { kind: 'tp', text: `PASS: no control GT track lost, degraded or late (${c.n_tracks} track(s) in ${c.sequences_found} sequence(s) checked${c.frame_misses ? `; ${c.frame_misses} single-frame miss(es) are listed below as information` : ''}).` };
}

/** Rows of the control tracks that fail the rule. @param {any} doc */
export function controlTrackRows(doc) {
  return ((doc && doc.changes && doc.changes.control && doc.changes.control.tracks) || []).map((/** @type {any} */ t) => ({ ...t,
    id: `${t.seq}|${t.track}`, what: t.kind === 'lost' ? `lost: A ${t.a_frames} frames, B none` : t.kind === 'degraded' ? `degraded: A ${t.a_frames} frames, B only ${t.b_frames}` : `late: B ${t.delay_frames} frames after A` }));
}

/** The thresholds the report used, as one line. @param {any} doc */
export function paramsLine(doc) {
  const p = (doc && doc.params) || {};
  return `Score threshold ${fmt(p.score_thr)}, match distance ${fmt(p.dist_thr)} m (the header's values, the same for A and B).`;
}

/** The speed sources of the GT objects, as one line (derived speeds are marked). @param {any} doc */
export function velocityLine(doc) {
  const v = doc && doc.velocity;
  if (!v) return '';
  return `Speed of GT objects: ${v.stored} from the label, ${v.derived} derived from track positions and timestamps, ${v.unknown} unknown.`;
}

/** @param {any} d one side of a first-detection row ({delay_frames, delay_s, range}) */
function delayText(d) {
  if (!d) return 'never';
  return `${d.delay_frames} fr${d.delay_s !== null && d.delay_s !== undefined ? ` / ${fmt(d.delay_s)} s` : ''} @ ${fmt(d.range, 1)} m`;
}

/** Rows of the "B detects later" list. @param {any} doc */
export function lateRows(doc) {
  return (((doc && doc.first_detection && doc.first_detection.later) || []).map((/** @type {any} */ t) => ({
    ...t, id: `${t.seq}|${t.track}`, a_text: delayText(t.a), b_text: delayText(t.b),
    delta_text: t.delta_frames === null || t.delta_frames === undefined ? (t.b ? '—' : 'lost') : `+${t.delta_frames} fr${t.delta_s !== null && t.delta_s !== undefined ? ` / +${fmt(t.delta_s)} s` : ''}` })));
}

/** Rows of the per-group and per-class first-detection summary. @param {any} doc */
export function firstDetectionSummary(doc) {
  return (((doc && doc.first_detection && doc.first_detection.summary) || []).filter((/** @type {any} */ s) => s.tracks > 0).map((/** @type {any} */ s) => ({
    ...s, name_text: s.scope === 'group' ? `★ ${s.name}` : s.name, delay_a_text: fmt(s.median_delay_a, 1), delay_b_text: fmt(s.median_delay_b, 1),
    delta_text: s.median_delta_frames === null || s.median_delta_frames === undefined ? '—' : `${s.median_delta_frames > 0 ? '+' : ''}${fmt(s.median_delta_frames, 1)} fr${s.median_delta_s === null || s.median_delta_s === undefined ? '' : ` / ${s.median_delta_s > 0 ? '+' : ''}${fmt(s.median_delta_s)} s`}`,
    range_text: `${fmt(s.median_range_a, 1)} -> ${fmt(s.median_range_b, 1)} m` })));
}

/** Rows of the false-positive table with the flag as a colour kind. @param {any} doc */
export function fpRows(doc) {
  return (((doc && doc.fp && doc.fp.rows) || []).map((/** @type {any} */ r) => ({ ...r, delta_text: `${r.delta > 0 ? '+' : ''}${r.delta}`,
    kind: r.flag === 'more FP' ? 'fp' : r.flag === 'fewer FP' ? 'tp' : 'neutral' })));
}

/** Sequence ids typed into the control box (comma / space / newline separated, unique, sorted). @param {string} text */
export function parseControl(text) {
  return Array.from(new Set(String(text || '').split(/[\s,;]+/).map((s) => s.trim()).filter(Boolean))).sort();
}

/** Body of POST report: the runs, the control set and the header's thresholds. @param {string} a @param {string} b @param {{controlText?: string}} ts @param {{scoreThr?: any, distThr?: any}} [thr] */
export function reportBody(a, b, ts, thr = {}) {
  return { a, b, control: parseControl(ts.controlText || ''), dist_thr: thr.distThr ?? '', score_thr: thr.scoreThr ?? '' };
}

/** Key under which a finished report is kept in the tab. @param {string} a @param {string} b @param {any} ts @param {{scoreThr?: any, distThr?: any}} [thr] */
export function reportKey(a, b, ts, thr = {}) { return JSON.stringify(reportBody(a, b, ts, thr)); }

/** A Markdown table cell. @param {any} v */
export function mdCell(v) { return String(v === null || v === undefined ? '' : v).replace(/\|/g, '\\|').replace(/\r?\n/g, ' '); }

/** Markdown export of the decision tables. @param {any} doc */
export function reportMarkdown(doc) {
  const v = verdictView(doc);
  const out = [`# Regression check: ${mdCell(doc.run_b)} against ${mdCell(doc.run_a)}`, '', `**${v.headline}**`, '', ...v.reasons.map((/** @type {string} */ r) => `- ${mdCell(r)}`), '',
    paramsLine(doc), '', ...comparabilityLines(doc).map((l) => `- ${mdCell(l)}`), '', velocityLine(doc), '', '## Recall', '',
    '| level | class | range | motion | sector | n | A | B | delta | interval | status |', '|---|---|---|---|---|---|---|---|---|---|---|'];
  for (const r of recallRows(doc, { scope: 'all' })) out.push(`| ${r.level} | ${mdCell(r.class)} | ${r.range} | ${r.motion} | ${r.sector} | ${r.n} | ${r.recall_a_text} | ${r.recall_b_text} | ${r.delta_text} | ${r.ci_text} | ${statusInfo(r.status).text} |`);
  out.push('', '## Control set', '', mdCell(controlLine(doc).text), '', `New misses (object-frames, information): ${doc.changes.n_new_misses}, new hits: ${doc.changes.n_new_hits}`, '', '## False positives', '', '| class | A | B | delta | flag |', '|---|---|---|---|---|');
  for (const r of fpRows(doc)) out.push(`| ${mdCell(r.class)} | ${r.fp_a} | ${r.fp_b} | ${r.delta_text} | ${r.flag || ''} |`);
  return out.join('\n');
}
