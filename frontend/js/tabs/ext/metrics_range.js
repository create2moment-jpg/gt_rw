// @ts-check
/**
 * The evaluation range beside a result: how far away an object may be and still count, in the evaluation the model is judged by. It says which range the
 * numbers follow, warns when none is known (then far objects count as missed), and sets one: the run is matched again, without the GPU.
 */
import { h } from '../../core/util.js';

const MAX_M = 1000, LETTERS = 'ABCD';
/** The open form: the card is drawn again when a slower answer arrives, and what was typed must stay. @type {{id: string, text: string} | null} */
let draft = null;

/** `100 m (Pedestrian 60 m), 48 m to each side`; a side of the grid beyond the range is not named. @param {any} r {all_m, by_class, grid?} */
export function rangeWords(r) {
  if (!r) return 'not known';
  const own = Object.entries(r.by_class || {}).map(([k, x]) => `${k} ${x} m`).join(', ');
  const g = r.grid, far = Math.max(r.all_m, ...Object.values(r.by_class || {}).map(Number));
  const ahead = g && (g.x_min > -far || g.x_max < far) ? `, x ${g.x_min} to ${g.x_max} m` : '';
  const beside = g && (g.y_min > -far || g.y_max < far) ? `, ${g.y_min === -g.y_max ? `${g.y_max} m to each side` : `y ${g.y_min} to ${g.y_max} m`}` : '';
  return `${r.all_m} m${own ? ` (${own})` : ''}${ahead}${beside}`;
}

/**
 * The items of the line, one per run that says something of its own. @param {any[]} runs the runs of an answer
 * @returns {{run: number, warn: boolean, text: string, title: string, ask: 'set' | 'again' | 'change' | 'none'}[]}
 */
export function rangeItems(runs) {
  return [...areaItems(runs), ...rangesOf(runs)];
}

/** Ignore areas: left out (how much lies in them), or the run was matched before they were. @param {any[]} runs @returns {ReturnType<typeof rangeItems>} */
function areaItems(runs) {
  const all = runs.map((r, run) => ({ run, r: r && r.ignore_areas })).filter((x) => x.r);
  const old = all.filter((x) => !x.r.left_out), who = (/** @type {number} */ run) => (all.length > 1 ? `${LETTERS[run]}: ` : '');
  if (old.length) return old.map(({ run }) => ({ run, warn: true, ask: 'again', text: `${who(run)}ignore areas still count`, title: 'These boxes were matched before ignore areas were left out: a box in such an area counts as false. Match again; no GPU is needed.' }));
  const n = all.length ? all[0].r : { labels: 0, boxes: 0 };
  return n.labels || n.boxes ? [{ run: 0, warn: false, ask: 'none', text: 'ignore areas left out', title: `${n.labels} objects and ${n.boxes} boxes lie in ignore areas. They count nowhere.` }] : [];
}

/** @param {any[]} runs @returns {ReturnType<typeof rangeItems>} */
function rangesOf(runs) {
  const all = runs.map((r, run) => ({ run, r: r && r.evaluation_range })).filter((x) => x.r), several = all.length > 1, joined = several && all.some((x) => x.r.to_compare);
  const known = all.filter((x) => x.r.state === 'known'), same = several && known.length === all.length && new Set(all.map((x) => rangeWords(x.r.match_set))).size === 1;
  return (same ? all.slice(0, 1) : all).map(({ run, r }) => {
    if (joined && r.state === 'known') return { run, warn: false, ask: 'none', text: `${same ? (all.length === 2 ? 'both' : 'all') : `${LETTERS[run]}:`} judged within ${rangeWords(r.match_set)}, to compare them`,
      title: all.filter((x) => x.r.to_compare).map((x) => `${LETTERS[x.run]} alone is judged ${x.r.noted ? `within ${rangeWords(x.r.noted)}` : 'without a range'}.`).join(' ') };
    const who = several && !same ? `${LETTERS[run]}: ` : '';
    const outside = `${r.labels_outside} objects and ${r.boxes_outside} boxes lie outside. They count nowhere.${r.match_set && !r.match_set.grid ? ' The grid of the model is not known: objects far to the side can count as missed.' : ''}`;
    if (r.state === 'match_again') return { run, warn: true, ask: 'again', text: `${who}range ${rangeWords(r.noted)} not in the numbers yet`, title: 'It was set after the boxes were matched. Match again to use it; no GPU is needed.' };
    if (r.state === 'unknown') return { run, warn: true, ask: 'set', text: `${who}evaluation range unknown`, title: 'Labels far away count as missed.' };
    return { run, warn: false, ask: 'change', text: `${who}judged within ${rangeWords(r.match_set)}${r.labels_outside && !same ? ` · ${r.labels_outside} objects out of range, not counted` : ''}`, title: outside };
  });
}

/**
 * @param {any} doc the answer
 * @param {{range?: (metres: number | null, run: number) => void, again?: (run: number) => void, match: () => void}} act again: a page without the form matches a run again itself. range: match a run again (null: with the range that is set). Without it the
 *   page has no matching of its own, and a click opens the one that has (`match`).
 */
export function rangeLine(doc, act) {
  return rangeItems(doc.runs || []).map((x) => {
    const words = { set: 'Set the evaluation range', again: 'Match again', change: 'change', none: '' }[x.ask];
    const host = h('span', { class: 'mx-evalrange' });
    const id = `${x.run} ${doc.runs[x.run].match_set_id || ''}`, send = act.range;
    const start = () => {
      if (x.ask === 'again' && act.again) act.again(x.run);
      else if (!send) act.match();
      else if (x.ask === 'again') send(null, x.run);
      else { draft = { id, text: '' }; edit(); }
    };
    const edit = () => { if (draft && send) host.replaceChildren(form(draft, doc.runs[x.run].evaluation_range, (m) => { draft = null; draw(); send(m, x.run); }, () => { draft = null; draw(); })); };
    const draw = () => host.replaceChildren(h('span', { class: x.warn ? 'badge badge-warn' : '', title: x.title }, x.text), ' ', words ? h('button', { class: 'mx-link', type: 'button', onclick: start }, words) : '');
    draw();
    if (draft && draft.id === id) edit();
    return host;
  });
}

/** @param {{id: string, text: string}} typed kept while the form is open @param {any} r the range of the run now @param {(metres: number) => void} send @param {() => void} close */
function form(typed, r, send, close) {
  const now = [r.noted, r.match_set].find((x) => x && Object.keys(x.by_class || {}).length);
  const input = /** @type {HTMLInputElement} */ (h('input', { class: 'input', type: 'number', min: '1', max: String(MAX_M), step: 'any', required: true, style: 'width:6em', 'aria-label': 'Evaluation range in metres' }));
  const el = h('form', { class: 'mx-row', title: 'As in the evaluation of the model\'s own project. One number for all classes.' }, h('span', null, 'Objects count up to'), input, h('span', null, 'm from the car'),
    h('button', { class: 'btn btn-sm btn-primary', type: 'submit' }, 'Match again (no GPU)'), h('button', { class: 'btn btn-sm', type: 'button', onclick: close }, 'Cancel'),
    now ? h('span', { class: 'mx-rangenow', role: 'note' }, `One number for all classes: it replaces the ranges per class used now, ${rangeWords(now)}. To keep them, cancel.`) : '');
  el.addEventListener('submit', (e) => { e.preventDefault(); const m = input.valueAsNumber; if (m > 0 && m <= MAX_M) send(m); });
  input.value = typed.text;
  input.addEventListener('input', () => { typed.text = input.value; });
  el.addEventListener('keydown', (e) => e.stopPropagation());
  setTimeout(() => input.focus(), 0);
  return el;
}
