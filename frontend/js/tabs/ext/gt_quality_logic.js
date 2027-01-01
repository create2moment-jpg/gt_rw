// @ts-check
/** The page "GT quality" in words: what each rule means, how often it fired, who is off in turns, and what has no check yet. Pure functions. Tests: tests/frontend/test_gt_quality.js. */
import { timeText } from './turning_card.js';

/** @typedef {{id: string, name: string, why: string}} Rule */
/** @type {{title: string, rules: Rule[]}[]} */
export const GROUPS = [
  { title: 'Time', rules: [
    { id: 'frame_gap', name: 'Frames are missing in between', why: 'The step to the frame before is more than 1.5 times the usual one. Speeds and tracks suffer there.' },
    { id: 'frame_fault', name: 'All tracks jump in one frame', why: 'At least half of the objects of a frame are beside their path: our own position or the time of this frame is wrong, not the single labels.' },
    { id: 'lidar_moment', name: 'Lidar sample from another moment', why: 'The lidar was recorded so far from the frame time, while we turned, that something 25 m away moves by more than 0.5 m, if nobody corrected the points.' },
    { id: 'pose_moment', name: 'Our position from another moment', why: 'The same for the sample of our own position.' }] },
  { title: 'Tracks', rules: [
    { id: 'jump', name: 'Jumps beside its path', why: 'The object is farther from the line between its neighbour frames than any vehicle can accelerate (10 m/s²), about 1.1 m.' },
    { id: 'turn_around', name: 'Turns around between two frames', why: 'The heading of a vehicle changes by more than 120° from one frame to the next: front and back are mixed up.' },
    { id: 'class_change', name: 'Class changes', why: 'The class is not the one most frames of the track have.' },
    { id: 'size_change', name: 'Length changes', why: 'The length is more than 0.5 m and 10 % from the usual one of the track.' },
    { id: 'hole', name: 'Track has a hole', why: 'The object has no label in some frames between its first and last one. Shown where it is back. It can be right: an object can be hidden.' },
    { id: 'broken', name: 'Track ends, a new one goes on', why: 'Within two frames another track of the same class starts where this one would be: one object with two numbers.' }] },
  { title: 'Boxes', rules: [
    { id: 'double', name: 'Two boxes on one place', why: 'The centres of two boxes of a frame are closer than 0.5 m (people left out).' },
    { id: 'empty', name: 'No lidar point in the box', why: 'Within 50 m, and not hidden behind something. The box is at the wrong place or time, or nothing is there.' }] },
];

/** What is doubted and has no check in this page: never shown as fine. */
export const OPEN = [
  ['D2', 'Are test drives also in the training?'], ['D7', 'Real objects nobody labelled: no rule on labels alone can find them'], ['D8', 'Do automatic labels repeat the errors of the model that made them?'],
  ['D10', 'Ghost labels that are cleaned only partly'], ['D14', 'Manual and automatic labels mixed in one recording'],
];

/** The checks over the original files of the training. @type {{id: string, name: string, question: string}[]} */
export const CHECKS = [
  { id: 'lidar_turn', name: 'Lidar, labels and our position in turns', question: 'Do lidar points fit the labels of parked cars while we turn, and if not, who is late?' },
  { id: 'label_quality', name: 'Labels that contradict themselves', question: 'The track and box rules of this page, on the training labels.' },
  { id: 'lidar_clock', name: 'Lidar point time of moving objects', question: 'Do points and labels of moving objects belong to the same moment?' },
  { id: 'basic_counts', name: 'Counts', question: 'What does the training lose: box limit, unknown classes, gaps, labels without points?' },
];

const n = (/** @type {number} */ v) => v.toLocaleString('en-US');

/** A share that never hides a few cases behind 0 %. @param {number} fired @param {number} checked */
export function share(fired, checked) {
  if (!checked) return '–';
  const p = 100 * fired / checked;
  return !fired ? '0 %' : p < 0.01 ? '< 0.01 %' : `${p < 1 ? p.toFixed(2) : p.toFixed(1)} %`;
}

/** @param {any} r a rule of the answer */
export const fired = (r) => (!r.checked ? 'not measurable here' : !r.fired ? 'none' : `${n(r.fired)} of ${n(r.checked)}`);

const band = (/** @type {any} */ b, /** @type {string} */ unit) => (b.to === null ? `${b.from}${unit} and more` : `${b.from} to ${b.to}${unit}`);

/** By distance and by our turn rate, as one line each; bands without a label are left out. @param {any} r @returns {string[]} */
export function splits(r) {
  const line = (/** @type {any[]} */ bands, /** @type {string} */ unit) => bands.filter((b) => b.checked).map((b) => `${band(b, unit)}: ${share(b.fired, b.checked)}`).join(' · ');
  return [r.by_distance ? `By distance: ${line(r.by_distance, ' m')}` : '', `While we turn: ${line(r.by_turn, '°/s')}`].filter((t) => !t.endsWith(': '));
}

const UNIT = /** @type {Record<string, string>} */ ({ deg: '°' });
/** By how much a rule fired, '' without a number. @param {number | null} value @param {string} unit */
export const sizeText = (value, unit) => (value === null ? '' : `${Number.isInteger(value) ? value : value.toFixed(1)}${UNIT[unit] || (unit ? ` ${unit}` : '')}`);
/** One case in words. @param {any} c @param {string} unit */
export function caseText(c, unit) {
  return [sizeText(c.value, unit), c.note, c.class ? `${c.class} at ${Math.round(c.distance_m)} m` : '', `frame ${c.frame_index}`].filter(Boolean).join(' · ');
}

/** Labels against our own position. @param {any} t label_time of the answer @param {any} settings */
export function labelTimeText(t, settings) {
  if (t.verdict === 'fixed') return 'Cannot be measured: the parked labels were placed once in the world with this same position';
  if (t.verdict === 'too_few') return `Cannot be said: ${t.time.turning_recordings} sequences with turning and parked vehicles, ${settings.min_recordings} are needed`;
  if (t.verdict === 'unclear') return 'Cannot be said: the range is too wide';
  if (t.verdict === 'some_recordings') return `Off in ${t.by_recording.off} of ${t.by_recording.measured} sequences, not in all`;
  if (t.verdict === 'time_error') return `The labels are ${Math.abs(Math.round(t.time.ms))} ms ${t.time.ms > 0 ? 'older' : 'newer'} than our position`;
  return `No common time error above ${settings.harmless_ms} ms`;
}

/** Near and far: the same time in both is a time; else it is something else. @param {any} t */
export const nearFar = (t) => (t.near.ms === null || t.far.ms === null ? '' : `near ${timeText({ ms: t.near.ms })}, far ${timeText({ ms: t.far.ms })}`);

/** Lidar points in parked vehicles by our turn rate. @param {any[]} bands @returns {string} */
export function pointsText(bands) {
  const have = bands.filter((b) => b.labels >= 20);
  return have.length < 2 ? '' : have.map((b) => `${band(b, '°/s')}: ${Math.round(b.median_points)} points, ${share(b.empty * b.labels, b.labels)} empty`).join(' · ');
}

/** The first line of the page. @param {any} kind one kind of labels of the answer @param {any} settings @returns {string} */
export function headline(kind, settings) {
  const seen = kind.rules.filter((/** @type {any} */ r) => r.fired), names = new Map(GROUPS.flatMap((g) => g.rules).map((r) => [r.id, r.name.toLowerCase()]));
  const top = [...seen].sort((a, b) => b.fired / b.checked - a.fired / a.checked).slice(0, 2).map((r) => `${names.get(r.rule)} (${share(r.fired, r.checked)})`);
  const time = ['time_error', 'some_recordings'].includes(kind.label_time.verdict) ? `${labelTimeText(kind.label_time, settings)}. ` : '';
  return `${time}${seen.length ? `${seen.length} of ${kind.rules.length} rules found something to look at; most often: ${top.join(', ')}.` : 'No rule found a contradiction.'}`;
}

/**
 * The newest run of every check, and whether it is a try. @param {any[]} runs rows of Run Control, newest first
 * @returns {Record<string, any>}
 */
export function newestOf(runs) {
  const out = /** @type {Record<string, any>} */ ({});
  for (const r of runs) {
    const id = r.command === 'dataset_check' && r.facts && r.facts.check;
    if (!id) continue;
    const has = (r.report_files || []).includes('report/dataset_check.json'), at = out[id] || (out[id] = { last: r, report: null });
    if (has && (!at.report || (at.report.facts.mode === 'try' && r.facts.mode === 'run'))) at.report = r;      // a full run counts more than a later try
  }
  return out;
}

/** State of a check in words. @param {any} found one entry of newestOf, or nothing @returns {{text: string, live: boolean}} */
export function checkState(found) {
  if (!found) return { text: 'Not run yet', live: false };
  const { last, report } = found;
  if (['running', 'stopping', 'starting'].includes(last.status)) return { text: `Running${last.progress_line ? `: ${last.progress_line}` : ''}`, live: true };
  if (report !== last && ['failed', 'lost'].includes(last.status)) return { text: 'The last start failed', live: false };
  if (!report) return { text: 'Stopped before it had a result', live: false };
  const day = report.started ? new Date(report.started * 1000).toLocaleDateString([], { day: 'numeric', month: 'short' }) : '';
  return { text: [report.facts.mode === 'try' ? 'Only tried, a few recordings' : 'Result', day].filter(Boolean).join(', '), live: false };
}
