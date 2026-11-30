// @ts-check
/**
 * Pure filtering of detections / GT / queries plus a small search language.
 *
 * Search syntax (space separated, all terms must match):
 *   free text            matches class name, status, hypothesis codes
 *   id:12  q:903  trk:17  gt:4
 *   cls:car | cls:0      class by name or index
 *   status:fp            TP / FP / BELOW / FN / IGNORED (case-insensitive)
 *   hyp:duplicate        has hypothesis code (prefix match)
 *   type:memory          slot kind learned | memory | radar | other
 *   score>0.5  dist<=40  iou<0.3   numeric comparisons (dist = ego range in metres)
 */
import { egoDistance } from './geometry.js';
import { slotKind } from './profile.js';

/**
 * @typedef {Object} Filters
 * @property {number} scoreThr     analysis threshold (sent to the backend)
 * @property {number} distThr      matching distance threshold in metres (sent to the backend)
 * @property {number[] | null} classes visible class indices, null = all
 * @property {string[]} statuses   visible statuses (det: TP/FP/BELOW, gt: TP/FN/IGNORED)
 * @property {number} minScore     display-only score floor for detections
 * @property {string} search
 * @property {'all' | import('./profile.js').SlotKind} slotType
 * @property {number | null} maxRange  max ego distance in metres, null = no limit
 * @property {boolean} showGt
 * @property {boolean} showDet
 */

export const DET_STATUSES = ['TP', 'FP', 'BELOW'];
export const GT_STATUSES = ['TP', 'FN', 'IGNORED'];

/** @type {Partial<Filters>} defaults from the settings (W25 eval.*); the URL still overrides (router.js) */
let overrides = {};

/** Settings-driven defaults (main.js): eval.score_thr, eval.match_dist, eval.classes, eval.ignore_handling. @param {Partial<Filters>} patch */
export function setFilterDefaults(patch) {
  overrides = { ...patch };
}

/** @returns {Filters} */
export function defaultFilters() {
  return {
    scoreThr: 0.3,
    distThr: 2.0,
    classes: null,
    statuses: ['TP', 'FP', 'FN', 'IGNORED'],
    ...overrides,
    minScore: 0.3,
    search: '',
    slotType: 'all',
    maxRange: null,
    showGt: true,
    showDet: true,
  };
}

/**
 * @typedef {{field: string, op: string, value: string}} SearchTerm
 * @typedef {{terms: SearchTerm[], text: string[]}} ParsedSearch
 */

const FIELD_ALIASES = /** @type {Record<string, string>} */ ({
  id: 'id', det: 'id', q: 'query', query: 'query', slot: 'query', trk: 'track', track: 'track',
  cls: 'cls', class: 'cls', status: 'status', st: 'status', hyp: 'hyp', type: 'type',
  score: 'score', dist: 'dist', range: 'dist', iou: 'iou', gt: 'gt',
});

/**
 * @param {string} q
 * @returns {ParsedSearch}
 */
export function parseSearch(q) {
  /** @type {ParsedSearch} */
  const out = { terms: [], text: [] };
  if (!q) return out;
  for (const tok of q.trim().split(/\s+/)) {
    if (!tok) continue;
    const m = /^([a-zA-Z]+)(>=|<=|!=|:|=|>|<)(.+)$/.exec(tok);
    if (m && FIELD_ALIASES[m[1].toLowerCase()]) {
      out.terms.push({ field: FIELD_ALIASES[m[1].toLowerCase()], op: m[2] === '=' ? ':' : m[2], value: m[3] });
    } else {
      out.text.push(tok.toLowerCase());
    }
  }
  return out;
}

/**
 * @param {number} a @param {string} op @param {number} b
 */
export function compareNum(a, op, b) {
  if (!Number.isFinite(a) || !Number.isFinite(b)) return false;
  switch (op) {
    case ':': return Math.abs(a - b) < 1e-9;
    case '!=': return Math.abs(a - b) >= 1e-9;
    case '>': return a > b;
    case '<': return a < b;
    case '>=': return a >= b;
    case '<=': return a <= b;
    default: return false;
  }
}

/**
 * Searchable view of a detection or GT row.
 * @typedef {Object} SearchRow
 * @property {number} id
 * @property {number | null} [query]
 * @property {number | null} [track]
 * @property {number} cls
 * @property {string} [clsName]
 * @property {string} status
 * @property {number | null} [score]
 * @property {number} dist
 * @property {number | null} [iou]
 * @property {string[]} [hyps]
 * @property {string | null} [type]
 * @property {number | null} [gt]
 */

/**
 * @param {SearchRow} row
 * @param {ParsedSearch} ps
 */
export function rowMatchesSearch(row, ps) {
  for (const t of ps.terms) {
    const v = t.value.toLowerCase();
    switch (t.field) {
      case 'id':
      case 'query':
      case 'track':
      case 'gt':
      case 'score':
      case 'dist':
      case 'iou': {
        const key = /** @type {keyof SearchRow} */ (t.field);
        const val = /** @type {any} */ (row[key]);
        if (val === null || val === undefined) return false;
        if (!compareNum(Number(val), t.op, Number(v))) return false;
        break;
      }
      case 'cls': {
        const isNum = /^\d+$/.test(v);
        const ok = isNum ? row.cls === Number(v) : (row.clsName || '').toLowerCase().startsWith(v);
        if ((t.op === '!=') === ok) return false;
        break;
      }
      case 'status': {
        const ok = row.status.toLowerCase() === v;
        if ((t.op === '!=') === ok) return false;
        break;
      }
      case 'hyp': {
        const ok = (row.hyps || []).some((c) => c.toLowerCase().startsWith(v));
        if ((t.op === '!=') === ok) return false;
        break;
      }
      case 'type': {
        const ok = (row.type || '').toLowerCase().startsWith(v);
        if ((t.op === '!=') === ok) return false;
        break;
      }
      default:
        break;
    }
  }
  if (ps.text.length) {
    const hay = [row.clsName || '', row.status, ...(row.hyps || []), row.type || '', String(row.id)].join(' ').toLowerCase();
    for (const w of ps.text) if (!hay.includes(w)) return false;
  }
  return true;
}

/**
 * Build the searchable row for a detection.
 * @param {any} det frame detection
 * @param {any} ana analysis.det entry (may be undefined)
 * @param {string[]} classNames
 * @param {import('./profile.js').LayoutLike} layout Profile, or legacy numLearned
 * @returns {SearchRow}
 */
export function detSearchRow(det, ana, classNames, layout) {
  return {
    id: det.id,
    query: det.query ?? null,
    track: det.track_id ?? null,
    cls: det.cls,
    clsName: classNames[det.cls] || String(det.cls),
    status: ana ? ana.status : 'UNKNOWN',
    score: det.score,
    dist: egoDistance(det.center),
    iou: ana ? ana.iou_bev ?? null : null,
    hyps: ana && ana.hypotheses ? ana.hypotheses.map((/** @type {any} */ x) => x.code) : [],
    type: slotKind(layout, det.query),
    gt: ana ? ana.gt_id ?? null : null,
  };
}

/**
 * @param {any} gt frame GT entry
 * @param {any} ana analysis.gt entry
 * @param {string[]} classNames
 * @returns {SearchRow}
 */
export function gtSearchRow(gt, ana, classNames) {
  return {
    id: gt.id,
    track: gt.track_id ?? null,
    cls: gt.cls,
    clsName: classNames[gt.cls] || String(gt.cls),
    status: ana ? ana.status : gt.ignore ? 'IGNORED' : 'UNKNOWN',
    score: null,
    dist: egoDistance(gt.center),
    iou: null,
    hyps: [],
    type: null,
    gt: gt.id,
  };
}

/**
 * Filter detections of a frame. Status filter: a detection passes if its status is listed;
 * BELOW detections additionally need `minScore` <= score.
 * @param {any[]} dets
 * @param {Map<number, any>} anaById
 * @param {Filters} f
 * @param {string[]} classNames
 * @param {import('./profile.js').LayoutLike} layout Profile, or legacy numLearned
 * @returns {any[]}
 */
export function filterDetections(dets, anaById, f, classNames, layout) {
  const ps = parseSearch(f.search);
  const classSet = f.classes ? new Set(f.classes) : null;
  const statusSet = new Set(f.statuses);
  /** @type {any[]} */
  const out = [];
  for (const d of dets) {
    if (d.score < f.minScore) continue;
    if (classSet && !classSet.has(d.cls)) continue;
    const ana = anaById.get(d.id);
    const st = ana ? ana.status : null;
    if (st && !statusSet.has(st) && !(st === 'BELOW' && statusSet.has('BELOW'))) continue;
    if (f.slotType !== 'all' && d.query !== null && d.query !== undefined) {
      if (slotKind(layout, d.query) !== f.slotType) continue;
    }
    if (f.maxRange !== null && egoDistance(d.center) > f.maxRange) continue;
    if ((ps.terms.length || ps.text.length) && !rowMatchesSearch(detSearchRow(d, ana, classNames, layout), ps)) continue;
    out.push(d);
  }
  return out;
}

/**
 * @param {any[]} gts
 * @param {Map<number, any>} anaById
 * @param {Filters} f
 * @param {string[]} classNames
 * @returns {any[]}
 */
export function filterGt(gts, anaById, f, classNames) {
  const ps = parseSearch(f.search);
  const classSet = f.classes ? new Set(f.classes) : null;
  const statusSet = new Set(f.statuses);
  const gtFields = ps.terms.filter((t) => ['id', 'gt', 'track', 'cls', 'status', 'dist'].includes(t.field));
  const ps2 = { terms: gtFields, text: ps.text };
  /** @type {any[]} */
  const out = [];
  for (const g of gts) {
    if (classSet && !classSet.has(g.cls)) continue;
    const ana = anaById.get(g.id);
    const st = ana ? ana.status : g.ignore ? 'IGNORED' : null;
    if (st && !statusSet.has(st)) continue;
    if (f.maxRange !== null && egoDistance(g.center) > f.maxRange) continue;
    if ((ps2.terms.length || ps2.text.length) && !rowMatchesSearch(gtSearchRow(g, ana, classNames), ps2)) continue;
    out.push(g);
  }
  return out;
}

/**
 * Similarity used by "similar FPs / TPs": same class required; distance in a small feature space
 * (score, log ego range, top hypothesis, slot type). Smaller is more similar.
 * @param {{score: number, dist: number, slotType: string|null, hyp: string|null, cls: number}} a
 * @param {{score: number, dist: number, slotType: string|null, hyp: string|null, cls: number}} b
 */
export function errorSimilarity(a, b) {
  if (a.cls !== b.cls) return Infinity;
  let d = Math.abs(a.score - b.score) * 2;
  d += Math.abs(Math.log1p(a.dist) - Math.log1p(b.dist));
  if (a.slotType !== b.slotType) d += 0.5;
  if (a.hyp !== b.hyp) d += 0.75;
  return d;
}
