// @ts-check
/**
 * The page "Scenarios" without a DOM: the fields of a situation and their SQL conditions, the units (the page shows km/h, the store knows m/s), what each
 * measure means, and how a number of the answer reads in words. Design: docs/improvement_plans/topics/designs/SC-1_scenarios.md.
 * Tests: tests/frontend/test_scenarios.js.
 */
import { count, num, plain as plainWords, signed } from './metrics_logic.js';

const KMH = 3.6;

// ---------------------------------------------------------------------------------------------- the situation

export const CLASSES = [['PassengerCar', 'Cars', 'Car'], ['LargeVehicle', 'Large vehicles', 'Large vehicle'], ['RidableVehicle', 'Two-wheelers', 'Two-wheeler'], ['Pedestrian', 'Pedestrians', 'Pedestrian']];
export const DIRECTIONS = [['', 'any'], ['oncoming', 'oncoming'], ['same', 'same way as we'], ['crossing', 'crossing'], ['standing', 'standing']];

/** The from-to fields. `sql`: the stored fact; `scale`: shown value per stored value. Turn rates count without their sign: left and right together.
 * @typedef {{id: RangeId, label: string, unit: string, sql: string, scale: number, most: number, title: string}} RangeField */
/** @typedef {'speed' | 'distance' | 'ourTurn' | 'ourSpeed' | 'turn'} RangeId */
/** @type {RangeField[]} */
export const RANGES = [
  { id: 'speed', label: 'Target speed', unit: 'km/h', sql: 'speed_m_s', scale: KMH, most: 400, title: 'Over ground, from the labels' },
  { id: 'distance', label: 'Distance', unit: 'm', sql: 'distance_m', scale: 1, most: 1000, title: 'From our car to the object' },
  { id: 'ourTurn', label: 'Our turn rate', unit: '°/s', sql: 'abs(ego_yaw_rate_deg_s)', scale: 1, most: 180, title: 'How fast our car turns in this frame, left and right together' },
  { id: 'ourSpeed', label: 'Our speed', unit: 'km/h', sql: 'ego_speed_m_s', scale: KMH, most: 400, title: 'Of our car in this frame' },
  { id: 'turn', label: 'Target turn rate', unit: '°/s', sql: 'abs(turn_rate_deg_s)', scale: 1, most: 360, title: 'How fast the object turns, left and right together' },
];

/** What the bands are made of. `scale`, `unit`: as above; `name`: in a sentence. */
export const SPLITS = [
  { id: 'distance', label: 'Distance', name: 'distance', unit: 'm', scale: 1 },
  { id: 'target_speed', label: 'Target speed', name: 'speed of the target', unit: 'km/h', scale: KMH },
  { id: 'closing_speed', label: 'Coming closer', name: 'how fast it comes closer', unit: 'km/h', scale: KMH },
  { id: 'target_turn', label: 'Target turn rate', name: 'turn rate of the target', unit: '°/s', scale: 1 },
  { id: 'our_turn', label: 'Our turn rate', name: 'our turn rate', unit: '°/s', scale: 1 },
  { id: 'our_speed', label: 'Our speed', name: 'our speed', unit: 'km/h', scale: KMH },
  { id: 'none', label: 'No bands', name: '', unit: '', scale: 1 },
];
export const splitOf = (/** @type {string} */ id) => SPLITS.find((s) => s.id === id) || SPLITS[0];

/** What the user typed, as it stands in the fields ('' = no limit). `edges`: where the bands begin, in shown units; the last one is open; '' = the usual ones.
 * @typedef {{classes: string[], direction: string, sql: string, split: string, edges: string} & Record<RangeId, [string, string]>} Fields */
/** @returns {Fields} */
const everything = () => ({ classes: [], direction: '', speed: ['', ''], distance: ['', ''], ourTurn: ['', ''], ourSpeed: ['', ''], turn: ['', ''], sql: '', split: 'distance', edges: '' });

/** The situations of the page; choosing one fills the fields, changing a field makes it "own". @type {{id: string, label: string, title: string, fields: () => Fields}[]} */
export const SITUATIONS = [
  { id: 'oncoming', label: 'Oncoming', title: 'Moving objects that come towards us, by distance. Parked cars that face us do not count', fields: () => ({ ...everything(), direction: 'oncoming' }) },
  { id: 'turning', label: 'We turn', title: 'Everything around us while our car turns, by how fast it turns', fields: () => ({ ...everything(), ourTurn: ['2', ''], split: 'our_turn', edges: '2, 6, 12' }) },
  { id: 'slow', label: 'Slow target', title: 'Objects that move with 5 to 10 km/h, by distance', fields: () => ({ ...everything(), speed: ['5', '10'] }) },
  { id: 'own', label: 'Own', title: 'Your own fields', fields: everything },
];

/** @param {string} id @returns {Fields} */
export const fieldsOf = (id) => (SITUATIONS.find((s) => s.id === id) || SITUATIONS[0]).fields();

/** A typed number; null when there is none, NaN when it is not one. @param {string} t */
const typed = (t) => (t.trim() === '' ? null : Number(t.trim().replace(',', '.')));
/** A number for SQL, never with an exponent or a comma. @param {number} v */
const plain = (v) => String(Number(v.toFixed(4)));

/** @param {Fields} f @returns {number[]} where the bands begin, in shown units; NaN for what is not a number */
const typedEdges = (f) => (f.edges.trim() === '' ? [] : f.edges.trim().split(/[\s,;]+/).filter(Boolean).map(Number));

/** What is wrong with the fields, by field id; empty: the question can be asked. @param {Fields} f @returns {Record<string, string>} */
export function problems(f) {
  /** @type {Record<string, string>} */ const out = {};
  for (const r of RANGES) {
    const [lo, hi] = f[r.id].map(typed);
    if ([lo, hi].some((v) => v !== null && !(v >= 0 && v <= r.most))) out[r.id] = `a number from 0 to ${r.most}`;
    else if (lo !== null && hi !== null && lo >= hi) out[r.id] = 'the second number must be larger';
  }
  const e = typedEdges(f);
  if (f.split !== 'none' && e.length) {
    if (e.some((v) => !Number.isFinite(v) || Math.abs(v) > 1e4)) out.edges = 'numbers with a comma between them, for example 0, 5, 10';
    else if (e.length > 19) out.edges = 'at most 19 numbers';
    else if (e.some((v, i) => i > 0 && v <= e[i - 1])) out.edges = 'each number must be larger than the one before';
  }
  if (/^\(*\s*(select|with|from|values)\b/i.test(f.sql.trim())) out.sql = 'a condition as after WHERE, not a complete SELECT';
  return out;
}

/** The conditions in SQL, one per part. Only `sql` is text of the user; everything else is chosen from a list or a checked number. @param {Fields} f @returns {string[]} */
export function conditions(f) {
  const out = [], known = CLASSES.map(([id]) => id).filter((c) => f.classes.includes(c));
  if (known.length) out.push(known.length === 1 ? `class = '${known[0]}'` : `class IN (${known.map((c) => `'${c}'`).join(', ')})`);
  if (f.direction && DIRECTIONS.some(([id]) => id === f.direction)) out.push(`direction = '${f.direction}'`);
  for (const r of RANGES) {
    const [lo, hi] = f[r.id].map(typed);
    if (lo !== null && Number.isFinite(lo)) out.push(`${r.sql} >= ${plain(lo / r.scale)}`);
    if (hi !== null && Number.isFinite(hi)) out.push(`${r.sql} < ${plain(hi / r.scale)}`);
  }
  if (f.sql.trim()) out.push(f.sql.trim());
  return out;
}

/** The request (POST metrics/scenarios) without `client`. @param {Fields} f @param {{runs: string[], kind: string, at: string}} o */
export function requestOf(f, o) {
  const s = splitOf(f.split), e = s.id === 'none' ? [] : typedEdges(f);
  return { runs: o.runs, where: conditions(f), split: s.id, edges: e.length ? [...e.map((v) => Number((v / s.scale).toFixed(4))), null] : null, label_kind: o.kind, at: o.at, case: null };
}

/** The situation in one line, for the heading of the answer. @param {Fields} f */
export function situationText(f) {
  const who = CLASSES.filter(([id]) => f.classes.includes(id)).map(([, t]) => t.toLowerCase()), parts = [who.length ? who.join(', ') : 'all objects'];
  const way = DIRECTIONS.find(([id]) => id === f.direction);
  if (f.direction && way) parts.push(way[1]);
  for (const r of RANGES) {
    const [lo, hi] = f[r.id].map((t) => t.trim());
    if (lo || hi) parts.push(`${r.label.toLowerCase()} ${lo && hi ? `${lo} to ${hi}` : lo ? `from ${lo}` : `under ${hi}`}${r.unit === '°/s' ? '' : ' '}${r.unit}`);
  }
  if (f.sql.trim()) parts.push('and your SQL condition');
  const text = parts.join(', ');
  return text[0].toUpperCase() + text.slice(1);
}

// ---------------------------------------------------------------------------------------------- the measures

/** `kind`: how a value reads. `lead`: shown first, the others under "Details". `late`: of the whole situation only, from `late` of the answer.
 * @typedef {{key: string, label: string, kind: 'share' | 'per100' | 'seconds' | 'metres' | 'speed' | 'degrees' | 'ms', words?: [string, string], lead?: boolean, late?: 'turn' | 'motion', title: string}} Measure */
/** In the order that counts when a separate tracker runs after the model: what it gets in every frame first; `quiet`: last and closed, it does not take these. @type {{id: string, title: string, text: string, quiet?: boolean, measures: Measure[]}[]} */
export const GROUPS = [
  { id: 'found', title: 'Found', text: 'what the tracker gets in a frame', measures: [
    { key: 'found', label: 'Found', kind: 'share', lead: true, title: 'Share of the labels with a box of the right class within 2 m' },
    { key: 'not_seen', label: 'Not seen at all', kind: 'share', lead: true, title: 'Share of the labels without a box of the right class within 4 m and without any box within 2 m' },
    { key: 'wrong_class', label: 'Only with another class', kind: 'share', title: 'Share of the labels with a box within 2 m, but only of another class' }] },
  { id: 'steady', title: 'Steady', text: 'one object over time', measures: [
    { key: 'every_frame', label: 'Seen in every frame', kind: 'share', lead: true, title: 'Share of the objects that are seen in every judged frame of the situation' },
    { key: 'long_hole', label: 'Lost for 2 frames or more', kind: 'share', lead: true, title: 'Share of the objects that are missed at least twice in a row after the first find. A tracker can bridge one missed frame, not several' },
    { key: 'never', label: 'Never seen', kind: 'share', lead: true, title: 'Share of the objects that are not seen in any frame. They do not count as lost: a model that never finds an object cannot lose it' },
    { key: 'delay_s', label: 'Found after', kind: 'seconds', title: 'Median time from the first label to the first find, of the objects that were found' },
    { key: 'with_holes', label: 'Seen with misses', kind: 'share', title: 'Share of the objects that are seen, but not in every frame. Also counts misses before the first find' },
    { key: 'not_again', label: 'Lost and not seen again', kind: 'share', title: 'Share of the objects that are lost after a find and stay lost for 2 frames or more, up to the end' },
    { key: 'misses_after_first', label: 'Misses after the first find', kind: 'per100', title: 'Per 100 judged frames' },
    { key: 'box_below_limit', label: 'Misses with a box under the limit', kind: 'share', title: 'Of the missed frames after the first find: share where a box is there, but under the score limit. The limit repairs these, not training' }] },
  { id: 'place', title: 'Place', text: 'the tracker makes the speed from the places', measures: [
    { key: 'position_m', label: 'Position error', kind: 'metres', lead: true, title: 'Median distance from box to label over all labels. A label that is not seen counts as over 4 m, so nobody wins by losing the hard ones' },
    { key: 'spread_m', label: 'Noise around the offset', kind: 'metres', lead: true, title: 'Median distance from the usual offset. The offline tracker makes the speed from the places, so noise of the place becomes noise of the speed' },
    { key: 'along_m', label: 'Offset along its way', kind: 'metres', words: ['ahead', 'behind'], lead: true, title: 'Median along the way the object drives. A tracker cannot repair an offset' },
    { key: 'across_m', label: 'Offset across its way', kind: 'metres', words: ['left', 'right'], title: 'Median to the side, seen in the direction the object drives. A tracker cannot repair an offset' },
    { key: 'late_motion', label: 'Late on its way', kind: 'ms', late: 'motion', words: ['late', 'early'], title: 'How late the boxes are, from offsets that grow with the speed. For the whole situation only; needs 20 recordings' }] },
  { id: 'heading', title: 'Heading', text: 'which way it points', measures: [
    { key: 'heading_deg', label: 'Heading error', kind: 'degrees', lead: true, title: 'Median size of the error. A box that is turned around by half a turn counts as right here' },
    { key: 'behind_turn_deg', label: 'In a turn', kind: 'degrees', words: ['ahead of it', 'behind it'], lead: true, title: 'Median error in the direction of the turn. Behind: the box has turned less than the object. Only from 3°/s' },
    { key: 'turned_around', label: 'Turned around', kind: 'share', title: 'Share of the seen ones that point more than 90° away' },
    { key: 'late_turn', label: 'Late in turns', kind: 'ms', late: 'turn', words: ['late', 'early'], title: 'How late the heading is, from errors that grow with the turn rate. For the whole situation only; needs 20 recordings' }] },
  { id: 'motion', title: 'Speed of the model', text: 'Not used by the offline tracker', quiet: true, measures: [
    { key: 'speed_m_s', label: 'Speed error', kind: 'speed', title: 'Median size of the difference between the two speed vectors' },
    { key: 'speed_bias_m_s', label: 'Too fast or too slow', kind: 'speed', words: ['too fast', 'too slow'], title: 'Median difference along the way the object drives' },
    { key: 'speed_across_m_s', label: 'Speed to the side', kind: 'speed', words: ['left', 'right'], title: 'Median difference across the way the object drives: right speed, wrong direction' }] },
];
export const MEASURES = GROUPS.flatMap((g) => g.measures);
export const measureOf = (/** @type {string} */ key) => MEASURES.find((m) => m.key === key) || MEASURES[0];

/** One number of the answer. @typedef {{value: number | null, n?: number, interval?: number[] | null, diff?: number | null, diff_interval?: number[] | null, over?: boolean}} M */
const FORMAT = {
  share: { by: 100, digits: 1, unit: ' %' }, per100: { by: 1, digits: 1, unit: '' }, seconds: { by: 1, digits: 2, unit: ' s' }, metres: { by: 1, digits: 2, unit: ' m' },
  speed: { by: KMH, digits: 1, unit: ' km/h' }, degrees: { by: 1, digits: 1, unit: '°' }, ms: { by: 1, digits: 0, unit: ' ms' },
};
/** Scale and unit in which a measure is shown. @param {Measure} m */
export const formatOf = (m) => FORMAT[m.kind];

/** A value in words: "91.2 %", "0.35 m behind", "> 4 m", "–" when it is not in the answer. @param {Measure} m @param {M | null | undefined} x */
export function valueText(m, x) {
  if (x && x.over) return '> 4 m';
  if (!x || typeof x.value !== 'number') return '–';
  const f = FORMAT[m.kind], v = x.value * f.by;
  if (!m.words) return `${num(v, f.digits)}${f.unit}`;
  const size = num(Math.abs(v), f.digits);
  return Number(size) === 0 ? `0${f.unit}` : `${size}${f.unit} ${m.words[v > 0 ? 0 : 1]}`;
}

/** The difference to the first model, '' without one. `sure`: its interval leaves out 0. @param {Measure} m @param {M | null | undefined} x @returns {{text: string, range: string, sure: boolean}} */
export function diffText(m, x) {
  if (!x || typeof x.diff !== 'number') return { text: '', range: '', sure: false };
  const f = FORMAT[m.kind], i = x.diff_interval;
  return { text: signed(x.diff * f.by, f.digits), range: i ? `${signed(i[0] * f.by, f.digits)} to ${signed(i[1] * f.by, f.digits)}` : '', sure: !!i && (i[0] > 0 || i[1] < 0) };
}

/** What stands behind a value, for its tooltip and for a screen reader. @param {Measure} m @param {M | null | undefined} x @param {string} first name of the first model */
export function valueTitle(m, x, first) {
  if (!x || (typeof x.value !== 'number' && !x.over)) return `${m.label}: not in the answer, or nothing to measure it on`;
  const f = FORMAT[m.kind], d = diffText(m, x), points = m.kind === 'share' ? ' percentage points' : f.unit;
  return [`${m.label}: ${valueText(m, x)}${x.over ? ', more than half are not seen or farther off' : ''}`, typeof x.n === 'number' ? `from ${x.n.toLocaleString('en-US')}${!x.interval && !x.over ? ', too few recordings for a range: it can be chance' : ''}` : '',
    x.interval ? `95 % range ${signed(x.interval[0] * f.by, f.digits)} to ${signed(x.interval[1] * f.by, f.digits)}${f.unit}`.replace(/\+/g, '') : '',
    d.text ? `${d.text}${points} against ${first}${d.range ? `, 95 % range ${d.range}${d.sure ? '' : ': contains 0, no proven difference'}` : ', no range'}` : ''].filter(Boolean).join('\n');
}

/** A measure of one model in the whole situation or in a band. @param {any} doc @param {Measure} m @param {number} run @param {any} part `whole` or one of `bands` @returns {M | null} */
export function valueOf(doc, m, run, part) {
  if (m.late) {
    const fit = part === doc.whole && ((doc.late || []).find((/** @type {any} */ l) => l.run === run) || {})[m.late];
    return fit && typeof fit.ms === 'number' ? { value: fit.ms, n: fit.recordings, interval: fit.interval } : null;
  }
  const of = part && (part.models || []).find((/** @type {any} */ x) => x.run === run);
  return (of && of.measures && of.measures[m.key]) || null;
}

/** The situation has enough recordings, this value of this model has not: a model that finds little has its place and heading from a handful of boxes. @param {any} part @param {M | null | undefined} x */
export const thin = (part, x) => !part.few && !!x && typeof x.value === 'number' && !x.interval;

// ---------------------------------------------------------------------------------------------- the answer in words

/** "20 to 40 m", "from 40 m"; speeds are turned into km/h. @param {{from: number | null, to: number | null}} b @param {{name: string}} split of the answer */
export function bandText(b, split) {
  const s = splitOf(split.name), v = (/** @type {number} */ x) => String(Number((x * s.scale).toFixed(1))).replace('-', '−'), unit = s.unit === '°/s' ? s.unit : ` ${s.unit}`;
  if (b.from === null && b.to === null) return 'all';
  if (b.from === null) return `under ${v(/** @type {number} */ (b.to))}${unit}`;
  return b.to === null ? `from ${v(b.from)}${unit}` : `${v(b.from)} to ${v(b.to)}${unit}`;
}

const NEED_RECORDINGS = 20, NEED_LABELS = 50;
/** Why a band has no range, '' when it has one. @param {any} b */
export const fewText = (b) => (!b.labels ? 'no label' : b.few ? `few: ${[b.recordings < NEED_RECORDINGS ? count(b.recordings, 'recording') : '', b.labels < NEED_LABELS ? count(b.labels, 'label') : ''].filter(Boolean).join(', ') || count(b.recordings, 'recording')}` : '');

/** What was counted. @param {any} doc */
export function countedText(doc) {
  const s = doc.scenario, n = (/** @type {number} */ v) => v.toLocaleString('en-US');
  return `${count(s.labels, 'label')} of ${count(s.tracks, 'object')} in ${count(s.recordings, 'recording')}, out of ${n(doc.ground.labels)} labels that all models were judged on.`
    + `${s.short_episodes ? ` ${n(s.short_episodes)} of ${n(s.episodes)} appearances are too short (under 3 frames) to say anything over time.` : ''}`
    + `${s.split_unknown ? ` ${count(s.split_unknown, 'label')} ${s.split_unknown === 1 ? 'is' : 'are'} in no band (not known: ${splitOf(doc.split.name).name}).` : ''}`;
}

const SAID = /fewer than \d+ judged frames|^intervals:|no known value for the split|^no label that counts|labels count; the two kinds/;
/** The notes of the command in the words of this page; what the page says itself is left out. `range`: these models have no evaluation range. @param {any} doc @returns {{level: string, text: string, range?: number[]}[]} */
export function notesOf(doc) {
  const all = (doc.messages || []).filter((/** @type {any} */ m) => !SAID.test(m.text)), unknown = /^(?:run ([A-D]): )?evaluation range unknown/;
  const range = all.flatMap((/** @type {any} */ m) => { const x = unknown.exec(m.text); return x ? [x[1] ? 'ABCD'.indexOf(x[1]) : 0] : []; });
  const out = all.filter((/** @type {any} */ m) => !unknown.test(m.text)).map((/** @type {any} */ m) => ({ level: m.level, text: plainWords(m.text).replace(/they are in the whole, in no band/, 'they count in the whole situation only').replace('lie outside the edges', 'lie outside the bands').replace('they are in no episode', 'nothing over time can be said about them') }));
  if (range.length) out.unshift({ level: 'warning', text: `No evaluation range is set${doc.runs.length > 1 ? ` for ${range.map((/** @type {number} */ i) => 'ABCD'[i]).join(', ')}` : ''}: labels farther away than the model looks count as missed.`, range });
  return out;
}

/** The false boxes of one model. @param {any} doc @param {number} run @returns {{all: M | null, stay: M | null, here: M | null, length: string, shared: string}} */
export function falseOf(doc, run) {
  const f = (doc.false_boxes || []).find((/** @type {any} */ x) => x.run === run) || {};
  return { all: f.per_100_frames || null, stay: f.staying_per_100_frames || null, here: f.scenario_per_100_frames || null,
    length: typeof f.staying_length_s === 'number' ? `${num(f.staying_length_s, 1)} s` : '–', shared: typeof f.staying_shared === 'number' ? `${num(100 * f.staying_shared, 0)} %` : '–' };
}
/** False boxes read like any other measure. @type {Measure} */
export const FALSE_BOXES = { key: 'false', label: 'False boxes per 100 frames', kind: 'per100', title: '' };

/** A scale for the values and their ranges: shares never leave 0 to 100 %, sizes begin at 0, signed offsets show their 0.
 * @param {Measure} m @param {number[]} values in shown units @returns {{lo: number, hi: number, ticks: number[]}} */
export function scaleOf(m, values) {
  const signedOne = !!m.words, low = Math.min(...values, m.kind === 'share' ? 100 : 0), high = Math.max(...values, 0);
  let lo = signedOne ? low : m.kind === 'share' && low >= 50 ? Math.floor(low / 10) * 10 : 0, hi = Math.max(high, lo + (m.kind === 'share' ? 10 : 1e-3));
  const raw = (hi - lo) / 4, e = 10 ** Math.floor(Math.log10(raw)), step = ([1, 2, 2.5, 5, 10].find((k) => k * e >= raw - 1e-12) || 10) * e;
  lo = Math.floor(lo / step + 1e-9) * step;
  hi = Math.ceil(hi / step - 1e-9) * step;
  if (m.kind === 'share') hi = Math.min(100, hi);
  const ticks = [];
  for (let t = lo; t <= hi + step / 1e6; t += step) ticks.push(Number(t.toFixed(6)));
  return { lo, hi, ticks };
}

// ---------------------------------------------------------------------------------------------- the cases

/** One line of the list. @param {any} e an episode */
export function caseText(e) {
  const hole = e.longest_hole ? `longest hole ${count(e.longest_hole, 'frame')}` : 'no hole', away = typeof e.position_m === 'number' ? `, ${num(e.position_m, 1)} m off` : ', over 4 m off or not seen';
  return { what: (CLASSES.find(([id]) => id === e.class) || [0, 0, e.class || 'Object'])[2], text: `${e.missed} of ${e.judged} missed, ${hole}${away}` };
}

/**
 * The path of a case for `label_path_view.js`: the label, and the boxes of each model in its colour. Points are [s, m, m, degrees], the first heading along +y; the picture is wide, so that way goes to the right.
 * The place shown first is where the longest hole of the asked model begins, else its largest error.
 * @param {any} e an episode @param {number} run the model whose cases are listed @param {(run: number) => number} slotOf colour @param {boolean} near only around that place
 * @returns {import('./label_path.js').Path | {why: string}}
 */
export function casePath(e, run, slotOf, near = false) {
  const spot = (/** @type {number[]} */ p, /** @type {number} */ i, track = '') => ({ x: p[1], y: p[2], time: p[0], frame: i, yaw: typeof p[3] === 'number' ? (p[3] * Math.PI) / 180 : null, length: null, width: null, cls: e.class || '', track, key: `${track}${i}` });
  const own = ((e.path && e.path.label) || []).map((/** @type {number[]} */ p, /** @type {number} */ i) => spot(p, i, 'label'));
  if (!own.length) return { why: 'No path for this case: the place of our car is not known there.' };
  const models = (e.path.models || []).map((/** @type {any} */ m) => ({ run: m.run, slot: slotOf(m.run), boxes: m.points.map((/** @type {any} */ p, /** @type {number} */ i) => (p ? spot(p, i, `m${m.run}`) : null)) }));
  const mine = models.find((/** @type {any} */ m) => m.run === run), at = mine ? worstAt(own, mine.boxes) : 0;
  return { now: own[at], own, second: [], others: [], mark: null, direction: Math.PI / 2, text: '', fit: near ? 'near' : 'whole', withLabel: true,
    models: models.map((/** @type {any} */ m) => ({ slot: m.slot, boxes: m.boxes.filter(Boolean), missed: own.filter((/** @type {any} */ _, /** @type {number} */ i) => !m.boxes[i]) })),
    alt: `The way of the object from above, driving to the right at first: ${count(own.length, 'label')}. ${models.map((/** @type {any} */ m) => `Model ${'ABCD'[m.run]}: ${count(m.boxes.filter(Boolean).length, 'box', 'boxes')}`).join(', ')}.` };
}

/** Where the longest hole begins, else the largest distance. @param {any[]} own @param {any[]} boxes null = not seen */
function worstAt(own, boxes) {
  let best = -1, most = 0;
  for (let i = 0; i < boxes.length; i++) {
    if (boxes[i] || (i && !boxes[i - 1])) continue;
    let n = 0;
    while (i + n < boxes.length && !boxes[i + n]) n++;
    if (n > most) { most = n; best = i; }
  }
  if (best >= 0) return Math.min(best, own.length - 1);
  const off = own.map((s, i) => (boxes[i] ? Math.hypot(s.x - boxes[i].x, s.y - boxes[i].y) : 0));
  return off.indexOf(Math.max(...off));
}
