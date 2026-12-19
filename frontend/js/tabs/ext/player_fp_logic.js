// @ts-check
/**
 * Sensor Player, false-positive analysis: pure logic (no DOM). UI: player_fp.js (focus, FP navigation, "why FP",
 * track history) and player_fp_table.js (boxes table with the det / GT toggle). Backend: GET /api/x/player/runs/{run}/
 * track/{seq} and fp/{seq} (sensors/track_history.py).
 */

import { filterDetections } from '../../core/filters.js';

export const FOCUS_PAD = 3;
export const FOCUS_MIN_SPAN_M = 15;
const ORBIT_FOV_DEG = 50;

/** @typedef {{center: number[], size: number[], yaw?: number}} BoxLike */

/**
 * Side of the square region (m) shown when a box is focused: FOCUS_PAD x the longer horizontal side, at least 15 m.
 * @param {number[] | null | undefined} size
 */
export function focusSpan(size) {
  const s = Math.max(Math.abs(Number(size && size[0]) || 0), Math.abs(Number(size && size[1]) || 0));
  return Math.max(FOCUS_MIN_SPAN_M, FOCUS_PAD * s);
}

/**
 * BEV view (BevCanvas.setView: cx = world x, cy = world y, scale = px per metre) centred on the box.
 * @param {BoxLike} box @param {number} width @param {number} height canvas size in CSS px
 */
export function bevFocusView(box, width, height) {
  const px = Math.max(80, Math.min(width || 0, height || 0) || 400);
  return { cx: box.center[0], cy: box.center[1], scale: px / focusSpan(box.size) };
}

/**
 * Orbit camera target and distance (OrbitView.cam) showing the focus region.
 * @param {BoxLike} box @param {number} [fovDeg]
 */
export function orbitFocus(box, fovDeg = ORBIT_FOV_DEG) {
  const half = focusSpan(box.size) / 2;
  const dist = Math.max(8, half / Math.tan((fovDeg * Math.PI) / 360));
  return { target: /** @type {[number, number, number]} */ ([box.center[0], box.center[1], (box.center[2] ?? 0)]), dist };
}

/**
 * Which kind of box the user selected. A click on a TP sets both the detection and its matched GT box, so the kind the
 * user last picked decides (`last`, kept in the tab state by the pick handlers); a selection set elsewhere (a link, a
 * frame step) falls back to the detection, else the GT box.
 * @param {{selectedDet: number | null, selectedGt: number | null}} s @param {'det' | 'gt' | null | undefined} [last]
 * @returns {'det' | 'gt' | null}
 */
export function selectedKind(s, last) {
  const det = s.selectedDet !== null && s.selectedDet !== undefined;
  const gt = s.selectedGt !== null && s.selectedGt !== undefined;
  if (det && gt) return last === 'gt' ? 'gt' : 'det';
  return det ? 'det' : gt ? 'gt' : null;
}

/**
 * The box a focus acts on (see selectedKind).
 * @param {{selectedDet: number | null, selectedGt: number | null}} s @param {any} fi FrameIndex @param {'det' | 'gt' | null} [last]
 * @returns {{kind: 'det' | 'gt', id: number, box: any} | null}
 */
export function pickFocusBox(s, fi, last) {
  if (!fi) return null;
  const k = selectedKind(s, last);
  const order = k === 'gt' ? ['gt', 'det'] : ['det', 'gt'];
  for (const kind of order) {
    const id = kind === 'det' ? s.selectedDet : s.selectedGt;
    if (id === null || id === undefined) continue;
    const box = kind === 'det' ? fi.detById.get(id) : fi.gtById.get(id);
    if (box) return { kind: /** @type {'det' | 'gt'} */ (kind), id: box.id, box };
  }
  return null;
}

/**
 * What the focus does after a frame was drawn or the selection changed. Tracked boxes (track id >= 0) are followed
 * across frames; an untracked box has no identity in another frame, so after a frame step it is neither followed nor
 * focused again (`jumped` = the selection was just chosen, e.g. by the FP buttons).
 * @param {{base: string, tracked: boolean, frame: number}} sel the selected box
 * @param {{last: {base: string, frame: number} | null, focused: string | null}} st
 * @param {boolean} auto setting player.focus.auto
 * @returns {'focus' | 'follow' | 'drop' | 'none'}
 */
export function focusAction(sel, st, auto) {
  const last = st.last;
  if (last && last.base === sel.base) {
    if (!sel.tracked && last.frame !== sel.frame) return 'drop';
    return st.focused === sel.base ? 'follow' : 'none';
  }
  return auto ? 'focus' : 'none';
}

// ---------------------------------------------------------------------------------------------------- table

/** FP / FN first: the rows an FP analysis starts with. */
export const STATUS_RANK = /** @type {Record<string, number>} */ ({ FP: 0, FN: 0, TP: 1, BELOW: 2, IGNORED: 2 });

/**
 * Which table (det / GT) the boxes card shows: the user's choice, else detections when a detection is selected or the
 * frame has no GT, else GT.
 * @param {'gt' | 'det' | null | undefined} chosen @param {{selectedDet: number | null, selectedGt: number | null}} s @param {number} nGt
 * @param {'gt' | 'det' | null} [last] the kind the user last picked
 * @returns {'gt' | 'det'}
 */
export function tableKind(chosen, s, nGt, last) {
  if (chosen === 'gt' || chosen === 'det') return chosen;
  return selectedKind(/** @type {any} */ (s), last) || (nGt > 0 ? 'gt' : 'det');
}

/**
 * Backend rows + analysis status + a sort key (FP first, then by descending score).
 * @param {any[]} rows /boxes rows @param {any} fi FrameIndex @param {'gt' | 'det'} kind @param {boolean} [labelled]
 */
export function tableRows(rows, fi, kind, labelled = true) {
  return rows.map((r) => {
    const a = labelled ? (kind === 'det' ? fi.detAna.get(r.id) : fi.gtAna.get(r.id)) : null;
    // a run without labels has no TP / FP: no status, rows ordered by score only
    const status = !labelled ? '' : a ? String(a.status) : kind === 'det' ? 'BELOW' : 'TP';
    const rank = (labelled ? (STATUS_RANK[status] ?? 2) : 0) + (1 - Math.min(1, Math.max(0, Number(r.score) || 0))) * 0.5;
    return { ...r, status, rank, nHints: (r.hints || []).length };
  });
}

/** Whether TP / FP status means anything for this run (the frame analysis says so; no GT = not labelled). @param {any} b FrameBundle */
export function isLabelled(b) {
  const a = b && b.frame && b.frame.analysis;
  return !(a && a.labelled === false);
}

/** @param {any[]} rows @param {string} status 'all' or a status */
export function filterByStatus(rows, status) {
  return status && status !== 'all' ? rows.filter((r) => r.status === status) : rows;
}

/** @param {number[]} v */
export function median(v) {
  const a = v.filter((x) => typeof x === 'number' && Number.isFinite(x)).sort((x, y) => x - y);
  if (!a.length) return null;
  const m = a.length >> 1;
  return a.length % 2 ? a[m] : (a[m - 1] + a[m]) / 2;
}

/** Columns of the compare row: [key, label, how a low value reads]. */
export const COMPARE_FIELDS = /** @type {Array<[string, string]>} */ ([
  ['lidar_points', 'lidar pts'], ['lidar_observed_ratio', 'obs/exp'], ['radar_points', 'radar pts'],
  ['rcs_max', 'RCS max'], ['snr_max', 'SNR max'], ['doppler_consistent_frac', 'Doppler ok'],
  ['radar_used_pts', 'radar used'], ['used_share', 'used share'],
]);

/**
 * The selected row against the median of the TP boxes of the same class in the frame.
 * `flag` marks a clearly lower value: below half the median (counts, ratio), 0.3 lower (Doppler fraction), 6 dB lower (RCS, SNR).
 * @param {any[]} rows tableRows output (det) @param {number} selectedId
 */
export function compareRow(rows, selectedId) {
  const sel = rows.find((r) => r.id === selectedId);
  if (!sel) return null;
  const peers = rows.filter((r) => r.id !== selectedId && r.status === 'TP' && r.class_name === sel.class_name);
  const cells = COMPARE_FIELDS.map(([key, label]) => {
    const med = median(peers.map((r) => r[key]));
    const v = typeof sel[key] === 'number' && Number.isFinite(sel[key]) ? sel[key] : null;
    return { key, label, selected: v, median: med, flag: v !== null && med !== null && lowerThan(key, v, med) };
  });
  return { id: selectedId, class_name: sel.class_name, status: sel.status, n: peers.length, cells };
}

/** @param {string} key @param {number} v @param {number} med */
function lowerThan(key, v, med) {
  if (key === 'doppler_consistent_frac' || key === 'used_share') return med - v >= 0.3;
  if (key === 'rcs_max' || key === 'snr_max') return med - v >= 6;
  return med > 0 && v < 0.5 * med;
}

/**
 * Why a column is empty (null in every row): the data the value needs, not a bug of the table.
 * @param {any[]} rows /boxes rows @param {'gt' | 'det'} kind @param {any[]} sensors player sensor specs
 * @returns {string[]}
 */
export function emptyColumnNotes(rows, kind, sensors) {
  if (!rows.length) return [];
  const allNull = (/** @type {string} */ k) => rows.every((r) => r[k] === null || r[k] === undefined);
  const lidar = (sensors || []).find((s) => s.kind === 'lidar');
  const radar = (sensors || []).some((s) => s.kind === 'radar');
  /** @type {string[]} */
  const notes = [];
  if (allNull('speed_mps')) notes.push(`speed and Doppler ok are empty: ${kind === 'gt' ? 'the GT of this run carries no velocity (manual labels), so v_box · u cannot be formed' : 'the detections carry no velocity'}.`);
  else if (radar && allNull('doppler_consistent_frac')) notes.push('Doppler ok is empty: no radar point with a Doppler value inside any box.');
  if (radar && rows.some((r) => 'radar_used_pts' in r) && allNull('radar_used_pts')) notes.push('radar used and used share are empty: the radar scan analysis is off (setting radar_scans.enabled), the radar points lack delta_t / device fields, or no box holds a radar point.');
  const scanStatus = [...new Set(rows.map((r) => r.scan_status).filter(Boolean))];
  if (radar && scanStatus.length) notes.push(`radar scan filter: ${scanStatus.join(', ')} (model_used / used columns are not meaningful for those boxes).`);
  if (lidar && allNull('lidar_points_expected')) notes.push('expected and obs/exp are empty: the lidar sensor spec in the manifest has no resolution (sensors[].resolution.azimuth_deg / elevation_deg), so the geometric upper bound cannot be computed.');
  else if (!lidar && allNull('lidar_points_expected')) notes.push('expected and obs/exp are empty: this run has no lidar sensor.');
  return notes;
}

// ---------------------------------------------------------------------------------------------------- tracks

/**
 * Columns of the track strip (one per frame of the window) and the scales of its bar rows.
 * @param {any} resp /track/{seq} answer @param {number} current frame on screen
 */
export function trackModel(resp, current) {
  const frames = (resp && resp.frames) || [];
  const labelled = !(resp && resp.labelled === false);
  const cols = frames.map((/** @type {any} */ r) => ({
    index: r.index, present: !!r.present, current: r.index === current, status: !r.present ? 'none' : labelled && r.status ? String(r.status) : 'unlabelled',
    score: r.score ?? null, lidar: r.lidar_points ?? null, radar: r.radar_points ?? null, obs: r.obs_ratio ?? null, doppler: r.doppler_ok ?? null,
    detId: r.det_id ?? null, range: r.range_m ?? null,
  }));
  const max = (/** @type {string} */ k) => Math.max(1, ...cols.map((/** @type {any} */ c) => (typeof c[k] === 'number' ? c[k] : 0)));
  const fp = cols.filter((/** @type {any} */ c) => c.status === 'FP').length;
  const present = cols.filter((/** @type {any} */ c) => c.present).length;
  return { labelled, cols, maxLidar: max('lidar'), maxRadar: max('radar'), maxObs: Math.max(1.2, max('obs')), fp, present,
    summary: `${present} of ${cols.length} frames${resp && resp.truncated ? ` (window ${resp.window[0]}-${resp.window[1]} of ${resp.total_frames})` : ''} ${labelled ? ` · ${fp} FP` : ' · no labels: no TP / FP status'}` };
}

/** @param {number | null} v @param {number} maxV bar height 0..1 */
export function barHeight(v, maxV) {
  if (v === null || v === undefined || !Number.isFinite(v) || maxV <= 0) return 0;
  return Math.max(0, Math.min(1, v / maxV));
}

// ---------------------------------------------------------------------------------------------------- FP navigation

/**
 * FPs of one frame that the views would draw: the same filter as the scene (core/filters.js filterDetections: class,
 * minimum score, status, search, slot type, maximum range), and only when detections are shown. The FP index carries no
 * hypotheses, so `hyp:` / `iou` / `gt` search terms cannot be evaluated for it (such a term then hides the frame's FPs).
 * @param {any[]} fps frame row `fps` of /fp/{seq}
 * @param {Partial<import('../../core/filters.js').Filters> & {classNames?: string[], layout?: any}} f store filters, class names, profile
 */
export function visibleFps(fps, f) {
  if (f.showDet === false) return [];
  const dets = (fps || []).map((/** @type {any} */ d) => ({ id: d.id, cls: d.cls, score: d.score ?? 0, center: d.center || [0, 0, 0], query: f.layout ? d.query ?? null : null, track_id: d.track_id }));
  const ana = new Map(dets.map((/** @type {any} */ d) => [d.id, { status: 'FP' }]));
  const full = { scoreThr: 0.3, distThr: 2, classes: null, statuses: ['FP'], minScore: 0, search: '', slotType: 'all', maxRange: null, showGt: true, showDet: true, ...f };
  const keep = new Set(filterDetections(dets, ana, /** @type {any} */ (full), f.classNames || [], f.layout || null).map((/** @type {any} */ d) => d.id));
  return (fps || []).filter((/** @type {any} */ d) => keep.has(d.id));
}

/**
 * Previous / next frame of the sequence with a visible FP.
 * @param {any} fpResp /fp/{seq} answer @param {number} current @param {-1 | 1} dir @param {Parameters<typeof visibleFps>[1]} f
 * @returns {{frame: number, detId: number} | null}
 */
export function fpNeighbour(fpResp, current, dir, f) {
  const frames = ((fpResp && fpResp.frames) || []).map((/** @type {any} */ r) => ({ index: r.index, fps: visibleFps(r.fps, f) })).filter((/** @type {any} */ r) => r.fps.length);
  const cand = dir > 0 ? frames.filter((/** @type {any} */ r) => r.index > current) : frames.filter((/** @type {any} */ r) => r.index < current).reverse();
  const hit = cand[0];
  if (!hit) return null;
  const best = hit.fps.reduce((/** @type {any} */ a, /** @type {any} */ b) => ((b.score ?? 0) > (a.score ?? 0) ? b : a));
  return { frame: hit.index, detId: best.id };
}

/**
 * Timeline markers of the FP frames (height = FP count of the frame over the sequence maximum).
 * @param {any} fpResp @param {Parameters<typeof visibleFps>[1]} f @param {string} color
 */
export function fpMarkers(fpResp, f, color) {
  const rows = ((fpResp && fpResp.frames) || []).map((/** @type {any} */ r) => ({ index: r.index, n: visibleFps(r.fps, f).length })).filter((/** @type {any} */ r) => r.n > 0);
  const mx = Math.max(1, ...rows.map((/** @type {any} */ r) => r.n));
  return rows.map((/** @type {any} */ r) => ({ frame: r.index, value: 0.25 + 0.75 * (r.n / mx), color, title: `${r.n} FP` }));
}

/**
 * The next sequence (in manifest order) after `seq`, or before it.
 * @param {string[]} seqs @param {string} seq @param {-1 | 1} dir
 */
export function neighbourSequences(seqs, seq, dir) {
  const i = seqs.indexOf(seq);
  if (i < 0) return [];
  return dir > 0 ? seqs.slice(i + 1) : seqs.slice(0, i).reverse();
}

/**
 * First / last visible FP of a whole sequence (for a jump into the next sequence).
 * @param {any} fpResp @param {-1 | 1} dir @param {Parameters<typeof visibleFps>[1]} f
 */
export function fpEdge(fpResp, dir, f) {
  const fr = ((fpResp && fpResp.frames) || []).filter((/** @type {any} */ r) => visibleFps(r.fps, f).length);
  if (!fr.length) return null;
  const hit = dir > 0 ? fr[0] : fr[fr.length - 1];
  const best = visibleFps(hit.fps, f).reduce((/** @type {any} */ a, /** @type {any} */ b) => ((b.score ?? 0) > (a.score ?? 0) ? b : a));
  return { frame: hit.index, detId: best.id };
}

// ---------------------------------------------------------------------------------------------------- "why FP"

/**
 * Entries of the one "Why might this be FP?" section: the analysis hypotheses of the detection (localisation error,
 * temporal carry-over, ...; from frame.analysis) and the sensor hints of the box (knowledge base). No new taxonomy: both
 * lists are the existing ones, each entry keeps its source.
 * @param {any} ana frame.analysis.det entry @param {any[]} hints box hints
 */
export function whyEntries(ana, hints) {
  const hyps = ((ana && ana.hypotheses) || []).map((/** @type {any} */ x) => ({ source: 'analysis', code: x.code, label: x.label || x.code, evidence: x.evidence }));
  const sensor = (hints || []).map((/** @type {any} */ x) => ({ source: 'sensor', code: x.id, label: x.title, hint: x }));
  return { hyps, sensor, count: hyps.length + sensor.length };
}
