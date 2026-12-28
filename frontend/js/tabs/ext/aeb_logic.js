// @ts-check
/**
 * Pure logic of the AEB tab (aeb.js): labels, formatting, breakdown tables, review-queue marks (tag / note stored as
 * session bookmarks), timeline lanes, BEV overlay items and deep links. No DOM, no network: tests/frontend/test_aeb.js.
 *
 * The simulator behind it is a SURROGATE (backend gtdebug_backend/aeb, ADR 0007), not the production AEB: every view
 * shows ``SURROGATE_LABEL``.
 */

export const SURROGATE_LABEL = 'surrogate AEB (gtdebug), not the production AEB';
export const STAGES = ['none', 'fcw', 'partial', 'full'];
export const DEFAULT_PROFILE = 'default';
export const EXPECT_CHOICES = [
  { value: '', label: 'campaign rules, else unknown' },
  { value: 'none', label: 'none: known-negative drive, every activation is false' },
  { value: 'unknown', label: 'unknown: just report' },
];
export const TAGS = [
  { value: '', label: '(no tag)' },
  { value: 'prediction_error', label: 'prediction error' },
  { value: 'real', label: 'real situation' },
  { value: 'surrogate', label: 'surrogate too sensitive' },
  { value: 'unclear', label: 'unclear' },
];

/** @param {string | null | undefined} s */
export function stageRank(s) {
  const i = STAGES.indexOf(String(s));
  return i < 0 ? 0 : i;
}

/** Triage categories of backend aeb/triage.py with the meaning shown next to the count. */
export const TRIAGE = /** @type {Record<string, {label: string, kind: string, help: string}>} */ ({
  real_critical: { label: 'real, critical', kind: 'tp', help: 'a recorded bus AEB / FCW / brake request, or the GT side activates on the same object' },
  likely_real: { label: 'likely real', kind: 'info', help: 'the ego braked hard within 1 s, no bus signal to confirm' },
  ignore_region: { label: 'object in an ignore region', kind: 'neutral', help: 'the target is inside an ignore region of the labels: they say nothing about it, so this is not counted as a model error' },
  not_judged: { label: 'label cannot tell', kind: 'neutral', help: 'there is a label at this place, but without a speed or a track id, or it is missing in these frames: it neither confirms nor refutes the activation' },
  prediction_error: { label: 'prediction error', kind: 'fp', help: 'a plausibility gate fails or a counterfactual (zero velocity, heading from velocity) removes the event; with GT: the GT side does not activate' },
  surrogate_sensitive: { label: 'surrogate sensitive', kind: 'warn', help: 'a plausible object (all gates pass) and no recorded braking: the surrogate thresholds may be too sensitive' },
  undetermined: { label: 'undetermined', kind: 'neutral', help: 'no GT, gates unavailable or passing, no recorded signal' },
});

/** @param {string | null | undefined} cat */
export function triageInfo(cat) {
  return TRIAGE[String(cat)] || { label: String(cat ?? '?'), kind: 'neutral', help: '' };
}

/** Badge kind of a sequence verdict; a PASS is green only when everything was tested. @param {string | null | undefined} v @param {boolean} [full] the whole sequence was tested */
export function verdictKind(v, full = true) {
  switch (v) {
    case 'PASS': return full ? 'tp' : 'neutral';
    case 'PASS_WITH_EXTRA': case 'NOT_TESTABLE': return 'warn';
    case 'FALSE_ACTIVATION': case 'MISSED': return 'fp';
    case 'ACTIVATED': return 'warn';
    default: return 'neutral';
  }
}

/** Badge kind of a stage. @param {string | null | undefined} s */
export function stageKind(s) {
  return s === 'full' ? 'fp' : s === 'partial' ? 'warn' : s === 'fcw' ? 'info' : 'neutral';
}

/** @param {number | null | undefined} v @param {number} [d] */
export function fmtNum(v, d = 2) {
  return v === null || v === undefined || !Number.isFinite(v) ? '—' : v.toFixed(d);
}

/** Time to collision text. @param {number | null | undefined} v */
export function fmtTtc(v) {
  return v === null || v === undefined || !Number.isFinite(v) ? 'no collision' : `${v.toFixed(2)} s`;
}

/** Rate with its 95 % interval (backend report.rate_interval). @param {{rate: number | null, lo: number | null, hi: number | null} | null | undefined} x @param {string} unit */
export function fmtRate(x, unit) {
  if (!x || x.rate === null || x.rate === undefined) return 'n/a';
  const g = (/** @type {number} */ v) => (v >= 100 ? v.toFixed(0) : v >= 1 ? v.toFixed(2) : v.toPrecision(2));
  const zero = x.rate === 0;
  return `${g(x.rate)} ${unit}  (95%: ${zero ? 'at most' : `${g(/** @type {number} */ (x.lo))} to`} ${g(/** @type {number} */ (x.hi))}${zero ? ', rule of three' : ''})`;
}

/** Counts {key: n} as rows [{key, n, share}] sorted by count (then key). @param {Record<string, number> | null | undefined} counts */
export function breakdownRows(counts) {
  const entries = Object.entries(counts || {});
  const total = entries.reduce((a, [, n]) => a + n, 0);
  return entries.sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1)).map(([key, n]) => ({ key, n, share: total ? n / total : 0 }));
}

export const BREAKDOWNS = [
  { key: 'by_stage', title: 'Activations by stage' },
  { key: 'by_category', title: 'Triage category' },
  { key: 'by_class', title: 'Object class' },
  { key: 'by_birth_slot', title: 'Birth slot (where the track started)' },
  { key: 'by_sector', title: 'FOV sector' },
  { key: 'by_range', title: 'Range' },
  { key: 'by_minimal_suppressor', title: 'Minimal suppressor (gate)' },
  { key: 'by_mi_hint', title: 'MI hint (hypothesis)' },
];

/** @param {any} summary a report / screening summary @returns {Array<{key: string, title: string, rows: ReturnType<typeof breakdownRows>}>} */
export function breakdownSections(summary) {
  return BREAKDOWNS.map((b) => ({ ...b, rows: breakdownRows(summary && summary[b.key]) })).filter((s) => s.rows.length);
}

// ------------------------------------------------------------------------------------------------ judging (backend aeb/judge.py)
export const REPORT_SCHEMA = 'gtdebug.aeb.report/2';
export const OLD_RULE = 'Judged by the old rule: late activations, labels without speed and untestable sequences can have a wrong verdict. Fix: run the report again.';

/** True for a report judged before version 2. @param {any} report */
export function isOldRule(report) {
  return !!report && report.schema !== REPORT_SCHEMA;
}

/** "26.1 of 28.0 s"; a part is rounded down, so it never reads as everything. @param {number | null | undefined} part @param {number} all */
export function ofTime(part, all) {
  if (part === null || part === undefined) return '?';
  return `${(isAll(part, all) ? all : Math.floor(part * 10) / 10).toFixed(1)} of ${all.toFixed(1)} s`;
}

/** @param {number | null | undefined} part @param {number} all */
const isAll = (part, all) => part !== null && part !== undefined && part >= all - 1e-3;

/** Missed activations of a summary with the judged time, "not known" when nothing was judged, "?" for the old rule. @param {any} m */
export function missedText(m) {
  if (!m) return '?';
  return m.judged_s ? `${m.total} in the judged ${ofTime(m.judged_s, m.duration_s)}` : m.total ? String(m.total) : `not known${m.judged_s === 0 ? ` (judged ${ofTime(0, m.duration_s)})` : ''}`;
}

/** Tiles: missed, late, not judged, not testable; [] for a summary of the old rule. @param {any} s @returns {Array<{label: string, value: string, hint?: string, kind?: string}>} */
export function judgementKpis(s) {
  if (!s.missed) return [];
  const m = s.missed;
  const c = s.checks || {};
  const u = s.label_speed_unknown || {};
  const known = !!(m.total || m.judged_s);
  const kinds = Object.entries(m.by_kind || {}).map(([k, n]) => `${k} ${n}`).join(', ');
  return [
    { label: 'Missed activations', value: known ? String(m.total) : 'not known', kind: m.total ? 'fp' : m.judged_s && isAll(m.judged_s, m.duration_s) ? 'tp' : 'neutral',
      hint: known ? `in the judged ${ofTime(m.judged_s, m.duration_s)}; ${kinds ? `${kinds}; ` : ''}judged in ${m.judged_sequences} of ${s.sequences} sequence(s)` : 'needs labels with speeds and track ids in every frame, or an expected activation' },
    { label: 'Right, but late', value: String(c.late ?? 0), hint: `of ${c.true ?? 0} confirmed activation(s)` },
    { label: 'Not judged', value: String((c.not_judged || 0) + (m.not_judged || 0)), kind: 'neutral',
      hint: u.boxes ? `${u.boxes} label boxes have no speed: they neither confirm nor refute` : 'activations no label or expectation can confirm or refute' },
    { label: 'Not testable', value: String(s.not_testable ?? 0), kind: s.not_testable ? 'warn' : 'neutral', hint: 'sequence(s) in which the function could not react: not a pass' },
  ];
}

const REASONS = /** @type {Record<string, string>} */ ({
  no_label: 'no labelled object there', label_no_activation: 'the label there is no reason to brake', ignore_region: 'object in an ignore region',
  no_speed: 'the label there has no speed', no_track: 'the label there has no track id', no_ego: 'no ego motion there',
  label_gap: 'the label there is missing in some frames', no_label_frame: 'no labels in some or all of these frames', no_reference: 'no labels and no expectation to compare with',
});
const BASIS = /** @type {Record<string, string>} */ ({ same_time: 'compared at the same moment', time: 'compared by time only' });

/** The comparison of one activation with its reference, in words. @param {any} c event.classify */
export function checkText(c) {
  if (!c || !c.class) return '—';
  const parts = [`${String(c.class).replace(/_/g, ' ')}${c.ref_kind ? ` (${c.ref_kind})` : ''}`];
  if (c.offset_s !== null && c.offset_s !== undefined) parts.push(`${c.offset_s >= 0 ? '+' : ''}${c.offset_s.toFixed(2)} s${c.late ? ' late' : c.early ? ' early' : ''}`);
  if (BASIS[c.basis]) parts.push(BASIS[c.basis] + (c.distance_m !== null && c.distance_m !== undefined ? `, ${c.distance_m} m apart` : ''));
  return parts.join(', ') + (c.note ? ` (${c.note})` : '') + (c.reason ? `: ${REASONS[c.reason] || c.reason}` : '');
}

/** Missed activations first, then the expected ones nobody can judge. @param {any} report */
export function missedRows(report) {
  const of = (/** @type {string} */ key, /** @type {boolean} */ missed) => ((report && report.sequences) || []).flatMap((/** @type {any} */ q) => (q[key] || []).map((/** @type {any} */ m) => ({
    seq: q.seq, missed, kind: (m.sources || [m.kind]).join(', '), t0_s: m.t0_s, t1_s: m.t1_s, index: m.index ?? null, reason: m.reason || '',
    object: m.class ? `${m.class}, track ${m.track_id}, ${fmtNum(m.range_m, 1)} m` : '—' })));
  return [...of('missed_references', true), ...of('not_judged_references', false)];
}

/** KPI tiles of a summary (report or screening). @param {any} s @returns {Array<{label: string, value: string, hint?: string, kind?: string}>} */
export function kpis(s) {
  if (!s) return [];
  const kn = s.known_negative || {};
  return [
    { label: 'Exposure', value: `${fmtNum(s.hours, 2)} h, ${fmtNum(s.km, 1)} km`, hint: `${s.sequences} sequence(s)` },
    { label: 'Activations', value: String(s.events), hint: `${s.activated_sequences} sequence(s) activated`, kind: s.events ? 'warn' : s.untested_s === 0 ? 'tp' : 'neutral' },
    { label: 'False activations (known-negative)', value: String(kn.false_activations ?? 0), kind: kn.false_activations ? 'fp' : kn.hours && kn.untested_s === 0 ? 'tp' : 'neutral',
      hint: `${kn.sequences ?? 0} known-negative sequence(s), ${fmtNum(kn.hours, 2)}${kn.all_hours === undefined ? '' : ` of ${fmtNum(kn.all_hours, 2)}`} h, ${fmtNum(kn.km, 1)} km tested` },
    { label: 'per hour', value: fmtRate(kn.per_hour, '/h') },
    { label: 'per km', value: fmtRate(kn.per_km, '/km') },
    { label: 'Hard braking without activation', value: String(s.hard_braking_without_activation ?? 0), hint: 'a proxy from the ego speed' },
    ...judgementKpis(s),
  ];
}

/** One table row per sequence of a run report. @param {any} report */
export function sequenceRows(report) {
  return ((report && report.sequences) || []).map((/** @type {any} */ q) => ({
    seq: q.seq, name: q.name, verdict: q.verdict.verdict, detail: q.verdict.detail, offset_s: q.verdict.offset_s,
    expect: q.expectation.kind, expect_source: q.expectation.source, events: q.events.length, max_stage: q.max_stage,
    duration_s: q.duration_s, distance_m: q.distance_m, hard: (q.hard_braking_without_activation || []).length,
    warnings: q.warnings || [], tested: `tested ${ofTime(q.tested_s, q.duration_s)}`, full: isAll(q.tested_s, q.duration_s),
    missed: (q.missed_references || []).length, missed_text: missedText({ total: (q.missed_references || []).length, judged_s: q.judged_s, duration_s: q.duration_s }),
  }));
}

/** One table row per activation of a run report. @param {any} report */
export function eventRows(report) {
  /** @type {any[]} */ const out = [];
  for (const q of (report && report.sequences) || []) {
    for (const e of q.events) {
      const c = e.card || {};
      const t = c.target || {};
      const o = c.origin || {};
      out.push({
        id: e.event_id, seq: q.seq, event: e, peak_stage: e.peak_stage, min_ttc_s: e.min_ttc_s, t_start_s: e.t_start_s,
        triage: e.triage, cls: t.class ?? null, track_id: t.track_id ?? null, range_m: t.range_m ?? null, sector: o.sector ?? null,
        birth: o.birth_slot_type ?? null, suppressor: (c.minimal_suppressor || {}).gate || null, mi: (c.mi_hint || {}).id || null,
        check: (e.classify || {}).class || null, expect: q.expectation.kind, verdict: q.verdict.verdict, full: isAll(q.tested_s, q.duration_s), tested: `tested ${ofTime(q.tested_s, q.duration_s)}`,
      });
    }
  }
  return out;
}

/** The event of a run report whose frame range contains ``frame`` (else the nearest peak) in ``seq``; null when none. @param {any} report @param {string | null} seq @param {number | null} frame */
export function eventAtFrame(report, seq, frame) {
  const evs = eventRows(report).filter((r) => !seq || r.seq === seq);
  if (!evs.length) return null;
  if (frame === null || frame === undefined) return evs[0];
  const inside = evs.find((r) => frame >= r.event.start_index && frame <= r.event.end_index);
  if (inside) return inside;
  return evs.reduce((a, b) => (Math.abs(a.event.peak_index - frame) <= Math.abs(b.event.peak_index - frame) ? a : b));
}

// ------------------------------------------------------------------------------------------------ review marks
/** Key of a review item. @param {string} run @param {string} seq @param {string} eventId */
export function markKey(run, seq, eventId) {
  return `${run}\u0000${seq}\u0000${eventId}`;
}

/** @param {any[]} bookmarks @param {string} run @param {string} seq @param {string} eventId */
export function findMark(bookmarks, run, seq, eventId) {
  const k = markKey(run, seq, eventId);
  return (bookmarks || []).find((b) => b && b.tab === 'aeb' && markKey(b.run, b.seq, b.event || '') === k) || null;
}

/**
 * The bookmark list with the tag / note of one review item set (created when missing, removed when both are empty).
 * Marks are ordinary session bookmarks (tab 'aeb', extra fields ``event`` and ``tag``): the Sessions tab saves and lists them.
 * @param {any[]} bookmarks @param {{run: string, seq: string, event_id: string, peak_frame: number, det_id?: number | null, slot?: number | null, track_id?: number | null}} item
 * @param {{tag?: string, note?: string}} patch @param {string} now ISO time
 */
export function upsertMark(bookmarks, item, patch, now) {
  const list = (bookmarks || []).slice();
  const i = list.findIndex((b) => b && b.tab === 'aeb' && markKey(b.run, b.seq, b.event || '') === markKey(item.run, item.seq, item.event_id));
  const cur = i >= 0 ? list[i] : null;
  const tag = patch.tag !== undefined ? patch.tag : (cur ? cur.tag || '' : '');
  const note = patch.note !== undefined ? patch.note : (cur ? cur.note || '' : '');
  if (!tag && !note) {
    if (i >= 0) list.splice(i, 1);
    return list;
  }
  const next = {
    run: item.run, seq: item.seq, frame: item.peak_frame, det: item.det_id ?? null, query: item.slot ?? null,
    track: item.track_id !== undefined && item.track_id !== null && item.track_id >= 0 ? item.track_id : null,
    tab: 'aeb', event: item.event_id, tag, note, created: cur ? cur.created : now,
  };
  if (i >= 0) list[i] = next;
  else list.push(next);
  return list;
}

/** Queue rows with their marks attached. @param {any} screen @param {any[]} bookmarks */
export function queueRows(screen, bookmarks) {
  return ((screen && screen.queue) || []).map((/** @type {any} */ r) => {
    const m = findMark(bookmarks, r.run, r.seq, r.event_id);
    return { ...r, id: markKey(r.run, r.seq, r.event_id), tag: m ? m.tag || '' : '', note: m ? m.note || '' : '' };
  });
}

// ------------------------------------------------------------------------------------------------ timeline
/** Frame indices of ``tl`` whose time lies in [t0, t1]. @param {any} tl @param {number} t0 @param {number} t1 */
export function framesBetween(tl, t0, t1) {
  /** @type {number[]} */ const out = [];
  for (let i = 0; i < tl.index.length; i++) if (tl.t_s[i] >= t0 - 1e-9 && tl.t_s[i] <= t1 + 1e-9) out.push(tl.index[i]);
  return out;
}

/**
 * Lanes of the sequence timeline (components/Timeline.js mode lanes): one lane per stage with the frames at that stage, the
 * activations (with a mark at the start), hard braking and the recorded bus signals.
 * @param {any} tl backend timeline @param {{warn: string, err: string, accent: string, ok: string, textDim: string}} pal
 */
export function timelineRows(tl, pal) {
  if (!tl || !Array.isArray(tl.index)) return [];
  const byStage = (/** @type {string} */ s) => tl.index.filter((/** @type {number} */ _f, /** @type {number} */ i) => tl.stage[i] === s);
  /** @type {any[]} */
  const rows = [
    { id: 'activation', label: 'activation', color: pal.err,
      frames: (tl.events || []).flatMap((/** @type {any} */ e) => tl.index.filter((/** @type {number} */ f) => f >= e.start_index && f <= e.end_index)),
      events: (tl.events || []).map((/** @type {any} */ e) => ({ frame: e.start_index, kind: 'mark', color: pal.err,
        title: `${e.event_id}: ${e.peak_stage}, min TTC ${fmtTtc(e.min_ttc_s)}` })) },
    { id: 'full', label: 'full brake', color: pal.err, frames: byStage('full') },
    { id: 'partial', label: 'partial brake', color: pal.warn, frames: byStage('partial') },
    { id: 'fcw', label: 'FCW', color: pal.accent, frames: byStage('fcw') },
    { id: 'hard', label: 'hard ego braking', color: pal.ok,
      frames: (tl.hard_braking || []).flatMap((/** @type {any} */ h) => tl.index.filter((/** @type {number} */ f) => f >= h.start_index && f <= h.end_index)),
      events: (tl.hard_braking || []).map((/** @type {any} */ h) => ({ frame: h.start_index, kind: 'mark', color: pal.ok,
        title: `hard braking, ax down to ${fmtNum(h.min_ax_m_s2, 1)} m/s2` })) },
  ];
  /** @type {Record<string, any>} */ const roles = {};
  for (const b of tl.bus || []) {
    const r = roles[b.role] || (roles[b.role] = { id: `bus:${b.role}`, label: `bus ${b.role}`, color: pal.accent, frames: [], events: [] });
    const fr = framesBetween(tl, b.t0_s, b.t1_s);
    r.frames.push(...fr);
    if (fr.length) r.events.push({ frame: fr[0], kind: 'mark', color: pal.accent, title: `${b.role} active` });
  }
  rows.push(...Object.values(roles));
  return rows.map((r) => ({ ...r, frames: Array.from(new Set(r.frames)).sort((/** @type {number} */ a, /** @type {number} */ b) => a - b) }));
}

// ------------------------------------------------------------------------------------------------ BEV overlay
/**
 * BevCanvas items of a frame overlay (backend aeb/overlay.frame_overlay): the corridor outline, the sampled ego path, every
 * object's box (target red, relevant amber, others dim) with its predicted path and TTC.
 * @param {any} ov @param {{err: string, warn: string, accent: string, ok: string, textDim: string, text: string}} pal
 */
export function overlayItems(ov, pal) {
  /** @type {any[]} */ const items = [];
  if (!ov) return items;
  const poly = (ov.corridor && ov.corridor.polygon) || [];
  if (poly.length > 2) items.push({ kind: 'line', points: [...poly, poly[0]], stroke: pal.accent, width: 1.5, dash: [6, 4], alpha: 0.9 });
  if ((ov.ego_path || []).length > 1) items.push({ kind: 'line', points: ov.ego_path, stroke: pal.ok, width: 2, alpha: 0.9 });
  for (const o of ov.objects || []) {
    const color = o.is_target ? pal.err : o.relevant || o.ttc_s !== null ? pal.warn : pal.textDim;
    items.push({ kind: 'box', center: [o.x_m, o.y_m, 0], size: [o.length_m, o.width_m, 1.5], yaw: o.yaw_rad, stroke: color,
      fill: o.is_target ? color : undefined, alpha: o.is_target ? 0.35 : 1, width: o.is_target ? 2.5 : 1.2, heading: true,
      pick: { kind: 'aeb', id: o.id }, priority: o.is_target ? 3 : o.relevant ? 2 : 1 });
    if (o.is_target || o.relevant || o.in_corridor || o.ttc_s !== null) {
      if ((o.predicted_path || []).length > 1) items.push({ kind: 'line', points: o.predicted_path, stroke: color, width: 1.5, dash: [3, 3], alpha: 0.9, arrow: true });
    }
    if (o.ttc_s !== null && o.ttc_s !== undefined) items.push({ kind: 'text', x: o.x_m + 1.2, y: o.y_m, text: `TTC ${o.ttc_s.toFixed(2)} s`, color });
  }
  return items;
}

/** Tooltip text of a picked overlay object. @param {any} o */
export function objectTip(o) {
  if (!o) return '';
  const gates = (o.gates || []).map((/** @type {any} */ g) => `${g.name} [${g.mode}] ${g.passed === null ? 'unavailable' : g.passed ? 'pass' : 'FAIL'}`).join(', ');
  return [`${o.class} #${o.id}${o.track_id >= 0 ? ` track ${o.track_id}` : ''} score ${fmtNum(o.score)}`,
    `at (${fmtNum(o.x_m, 1)}, ${fmtNum(o.y_m, 1)}) m, v (${fmtNum(o.vx_m_s, 1)}, ${fmtNum(o.vy_m_s, 1)}) m/s over ground`,
    `TTC ${fmtTtc(o.ttc_s)}${o.t_enter_s !== null && o.t_enter_s !== undefined ? `, enters corridor in ${fmtNum(o.t_enter_s)} s` : ''}`,
    o.reasons && o.reasons.length ? `not a target: ${o.reasons.join(', ')}` : o.relevant ? 'relevant target' : '',
    gates].filter(Boolean).join('\n');
}

// ------------------------------------------------------------------------------------------------ links
const LINK_LABELS = /** @type {Record<string, string>} */ ({
  detections: 'Detections (frame, BEV)', player: 'Sensor Player (frame)', explain: 'FP Backtrace', queries: 'Queries (slot at the event)',
  birth_queries: 'Queries (slot at track birth)', aeb: 'This event',
});

/** Ordered jump links of an evidence card. @param {Record<string, string> | null | undefined} links @returns {Array<{key: string, label: string, href: string}>} */
export function cardLinks(links) {
  const order = ['detections', 'queries', 'birth_queries', 'player', 'explain', 'aeb'];
  return order.filter((k) => links && typeof links[k] === 'string' && links[k].startsWith('#/')).map((k) => ({ key: k, label: LINK_LABELS[k], href: /** @type {any} */ (links)[k] }));
}

/** Runs of a free-text list (space, comma or newline separated), unique and in order. @param {string} text */
export function parseRunList(text) {
  return Array.from(new Set(String(text || '').split(/[\s,;]+/).filter(Boolean)));
}

/** Body of POST /api/x/aeb/screen. @param {{runs: string[], profile?: string, expect?: string, gt?: string}} p */
export function screenBody(p) {
  /** @type {Record<string, any>} */ const b = { runs: p.runs, profile: p.profile || DEFAULT_PROFILE };
  if (p.expect) b.expect = p.expect;
  if (p.gt && p.gt !== 'auto') b.gt = p.gt;
  return b;
}

/** Query options of the run routes. @param {{profile?: string, expect?: string, gt?: string}} p */
export function runOpts(p) {
  /** @type {Record<string, string>} */ const o = { profile: p.profile || DEFAULT_PROFILE };
  if (p.expect) o.expect = p.expect;
  if (p.gt && p.gt !== 'auto') o.gt = p.gt;
  return o;
}

/** Evidence-card lines for the gates. @param {any} g */
export function gateLine(g) {
  const st = g.passed === null ? 'unavailable' : g.passed ? 'pass' : 'FAIL';
  return `${g.name} [${g.mode}]: ${st}${g.value !== null && g.value !== undefined ? `, value ${g.value} vs ${g.threshold}` : ''}: ${g.reason}`;
}

/** File name of an export. @param {string} stem @param {string} ext */
export function exportName(stem, ext) {
  return `${String(stem).replace(/[^A-Za-z0-9_.-]+/g, '_').slice(0, 80) || 'aeb'}.${ext}`;
}
