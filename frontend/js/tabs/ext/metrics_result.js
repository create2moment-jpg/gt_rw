// @ts-check
/**
 * The answer of a selection as cards: one line that says what was counted, the main numbers, why objects are missed, what a looser match changes,
 * the groups; or two runs side by side; or one table of three or four (metrics_many.js); or the table of a SELECT. Draws only; what a click does is the view's (`Actions`).
 */
import { h } from '../../core/util.js';
import { segmented } from '../../components/ui.js';
import { PALETTE, UNKNOWN_COLOR } from './sensor_state_model.js';
import { pairBar, rangeBar, relaxCharts, theme } from './metrics_charts.js';
import { fineCard, changeCard } from './metrics_why.js';
import { changeRows, fineOf } from './metrics_why_logic.js';
import { rangeLine } from './metrics_range.js';
import { manyTable } from './metrics_many.js';
import { chip, noDot, selectionLine } from './sets_ui.js';
import { compareLines, count, detectionLines, detectionOf, emptyReason, isEmpty, labelOnlyFact, notes, num, rangeText, relaxRows, signed, unknownShare, whyParts } from './metrics_logic.js';

/**
 * @typedef {Object} Actions
 * @property {(kind: string, why?: string, run?: string) => void} list show the misses, false boxes ... of run a or b
 * @property {(d: number) => void} distance
 * @property {() => void} near only what is closer than 40 m
 * @property {(by: string) => void} by
 * @property {(text: string) => void} text run another query
 * @property {() => void} match match again with the four distances
 * @property {(metres: number | null, run: number) => void} [range] match run 0 or 1 again with an evaluation range (null: the one that is set)
 * @property {(run: number) => void} [again] match run 0 or 1 again as it is, on a page without the form for a range
 * @property {(row: any) => void} open open a recording in the player
 * @property {(run: number) => void} [pair] three or more runs: open one against the first
 * @property {(run: number) => void} [first] three or more runs: make one the first
 */
/** @typedef {{doc: any, synthetic: string[], kind: string, by: string, list: string, why: string, run: string, act: Actions, fine?: any, fineNote?: string, setChosen?: boolean, who?: string[], names?: string[], roles?: string[]}} View doc: the module's answer; fine: the answer of `why` for the same selection, when it is there; who / names: identity line and name of the runs (identity.js); setChosen: the sensor set was chosen on the page; roles: what A and B are ("reference", "selected") */

/** @param {string} text @param {() => void} fn */
const link = (text, fn) => h('button', { class: 'mx-link', type: 'button', onclick: fn }, text);
/** @param {any} text @param {string} [cls] */
const cell = (text, cls = 'r') => h('td', { class: cls }, text === null || text === undefined ? '–' : text);
/** @param {string} text @param {string} [title] */
const right = (text, title) => h('th', { class: 'r', title: title || null }, text);
/** @param {string} title @param {any} sub @param {...any} kids */
const card = (title, sub, ...kids) => h('section', { class: 'mx-card' }, title ? h('h3', null, title, sub ? (typeof sub === 'string' ? h('small', null, sub) : sub) : null) : null, kids);

/** @param {View} v @returns {HTMLElement[]} */
export function resultCards(v) {
  const { doc } = v, a = doc.answers[0], boxes = a.counts.fp !== null;
  if (doc.many) return [card('', null, truth(v), doc.answers.every(isEmpty) ? emptyNote(v) : manyTable(doc, v.names || [], v.act, v.setChosen), noteLines(doc))];
  if (isEmpty(a)) return [card('', null, who(v), truth(v), emptyNote(v))];
  if (doc.comparison) return /** @type {HTMLElement[]} */ ([card('', null, who(v), truth(v), compareTable(v)),
    h('div', { class: 'mx-two mx-even' }, whyCard(a, v, 'a'), whyCard(doc.answers[1] || a, v, 'b')), whyFalse(a, v, 'a'), whyFalse(doc.answers[1] || a, v, 'b'), changes(v), relaxCard(v, boxes), groupsCard(a, v, boxes)].filter(Boolean));
  const top = card('', null, who(v), truth(v), tiles(a, v), edge(a, v));
  if (doc.partial) return /** @type {HTMLElement[]} */ ([top, relaxCard(v, boxes)].filter(Boolean));
  return /** @type {HTMLElement[]} */ ([top, relaxCard(v, boxes), h('div', { class: 'mx-two' }, whyCard(a, v), errorsCard(a)), whyFalse(a, v), groupsCard(a, v, boxes)].filter(Boolean));
}

/** The line of what was counted and the five numbers, as the Overview shows them too: the page says the matching rule in its own identity line. @param {View} v */
export function headline(v) {
  const a = v.doc.answers[0];
  return isEmpty(a) ? [truth(v, false), emptyNote(v)] : [truth(v, false), tiles(a, v)];
}

/** Two runs side by side, for a page that shows the comparison outside this view. @param {View} v */
export function comparisonTable(v) {
  return h('div', null, h('div', { class: 'mx-truth' }, rangeLine(v.doc, v.act)), compareTable(v));
}

/** Which model the numbers are of; a second line for the one compared with. @param {View} v */
function who(v) {
  return (v.who || []).filter(Boolean).map((text, i) => h('p', { class: 'mx-identity' }, i ? 'compared with ' : '', text));
}

/** What was counted, in one line. @param {View} v @param {boolean} [rule] say the matching rule and the label kind */
function truth(v, rule = true) {
  const { doc } = v, a = doc.answers[0], op = doc.operating_point, share = unknownShare(a), classes = Object.entries(op.score_by_class || {});
  return h('div', { class: 'mx-truth' },
    rule ? h('span', null, op.any_class ? 'any class' : 'same class', ' within ', h('b', null, `${op.distance_m} m`)) : null,
    rule ? h('span', { title: classes.map(([k, x]) => `${k}: ${x}`).join('\n') || null }, 'score ', h('b', null, `≥ ${num(op.score_limit)}`), op.score_given ? '' : classes.length ? ' (own limits per class)' : ' (release limit)') : null,
    doc.many ? h('span', { title: 'Only frames, objects and boxes that every model covers are in the numbers.' }, h('b', null, count(doc.many.ground.labels, 'object')), ` in ${count(doc.many.ground.frames, 'frame')} of ${count(doc.many.ground.recordings, 'recording')}, covered by all ${doc.runs.length} models`)
      : h('span', null, h('b', null, count(a.counts.labels, 'object')), ` in ${count(a.counts.recordings, 'recording')}`),
    h('span', { title: 'Objects for which the store cannot say whether they belong to the selection. They are in no number, only in the ranges.' },
      share > 0 ? [h('b', null, `${Math.round(100 * share) || '< 1'} %`), ` unknown (${a.unknown.labels} more)`] : 'nothing unknown'),
    rule && v.kind ? h('span', null, `${v.kind === 'auto' ? 'automatic' : v.kind} labels`) : null,
    ...rangeLine(doc, v.act),
    chip(doc.sensor_set), doc.many ? null : selectionLine(doc.sensor_set),
    ...(((doc.sensor_set && doc.sensor_set.notes) || []).map((/** @type {string} */ n) => h('span', { class: 'dim st-setnote' }, noDot(n)))),
    v.synthetic.length ? h('span', null, h('span', { class: 'badge badge-warn', title: `${v.synthetic.join(' and ')}: made from the labels plus noise, not by a model. The numbers show how this page behaves, not how good a model is.` }, 'synthetic boxes')) : null);
}

/** @param {any} a @param {View} v */
function tiles(a, v) {
  const only = labelOnlyFact(v.doc), fb = a.false_boxes, ap = a.ap;
  /** @param {string} name @param {import('./metrics_logic.js').Ratio} r @param {string} title @param {string} none */
  const ratio = (name, r, title, none) => h('div', { class: 'mx-tile', title }, h('header', null, name), h('div', { class: `mx-big${r.value === null ? ' none' : ''}` }, num(r.value)),
    r.value === null ? h('small', null, none) : [rangeBar(r), h('small', null, rangeText(r) ? `${rangeText(r)} if unknown counted` : 'nothing unknown')]);
  const falseBoxes = fb.value === null ? '–' : fb.value ? h('button', { class: 'mx-link', type: 'button', style: 'letter-spacing:inherit;font-weight:inherit', title: 'List them', onclick: () => v.act.list('false') }, String(fb.value)) : '0';
  const recall = ratio('Recall', a.recall, 'Of the labelled objects in the selection, the share that was found.', 'No objects here.');
  if (only) {
    return h('div', null, foundTiles(a, v), h('p', { class: 'mx-tilehead' }, 'Counted only with the right class'), h('div', { class: 'mx-tiles mx-tiles-one' }, recall, h('div', { class: 'mx-tile' }, h('header', null, 'Only recall'),
      h('p', { class: 'mx-foot', style: 'margin:4px 0 0;font-size:var(--fs-sm);max-width:62ch' }, 'Precision, F1, false boxes and AP are not defined here: they need the false boxes of the selection, and a false box has no ', h('span', { class: 'mono' }, only), '. Facts marked "Objects and boxes" give all numbers.'))));
  }
  const mean = !v.doc.partial && ap && ap.available ? ap.map : null;
  /** @type {any} */ let apText = 'being calculated';
  if (!v.doc.partial) {
    if (mean !== null) apText = [ap.distances.map((/** @type {string} */ d) => num(ap.map_by_distance[d])).join(' · '), h('br'), `at ${ap.distances.join(' / ')} m, scores from ${ap.scores_from}`];
    else if (v.doc.operating_point.any_class) apText = 'Not given for "any class".';
    else if (/no lane or path facts/.test(ap.reason)) apText = ['Boxes with low scores have no lane facts in this match set. ', link('Match again', v.act.match)];
    else apText = ap.available ? `Shown from ${ap.min_labels} objects of one class.` : ap.reason;
  }
  return h('div', null, foundTiles(a, v), h('p', { class: 'mx-tilehead' }, 'Counted only with the right class'), h('div', { class: 'mx-tiles' },
    ratio('Precision', a.precision, 'Of the boxes in the selection, the share that is right.', 'No boxes here.'),
    recall,
    ratio('F1', a.f1, 'Precision and recall in one number (harmonic mean).', 'No objects here.'),
    h('div', { class: 'mx-tile', title: 'Boxes in the selection that belong to no object.' }, h('header', null, 'False boxes'), h('div', { class: `mx-big${fb.value === null ? ' none' : ''}` }, falseBoxes),
      h('small', null, [typeof fb.per_100_frames === 'number' ? `${num(fb.per_100_frames, 0)} per 100 frames` : '', fb.high > fb.value ? [h('br'), `up to ${fb.high} if unknown counted`] : null])),
    h('div', { class: 'mx-tile', title: 'Average precision over all stored scores, with the formula of the project; mean of classes and distances.' }, h('header', null, 'AP'),
      h('div', { class: `mx-big${mean === null ? ' none' : ''}` }, num(mean)), h('small', null, apText))));
}

/** Found or not comes first: to miss an object is worse than to name it wrongly. Then the class, then the place. @param {any} a @param {View} v */
function foundTiles(a, v) {
  const d = detectionOf(a);
  if (!d) return null;
  /** @param {string} name @param {string} value @param {string} title @param {any} sub */
  const tile = (name, value, title, sub) => h('div', { class: 'mx-tile', title }, h('header', null, name), h('div', { class: `mx-big${value === '–' ? ' none' : ''}` }, value), h('small', null, sub));
  const metres = v.doc.operating_point.distance_m, n = d.n, missed = n.labels - n.found;
  return h('div', null, h('p', { class: 'mx-tilehead' }, 'Is the object found, and is it named right?'), h('div', { class: 'mx-tiles mx-tiles-four' },
    tile('Object found', num(d.found), `Of the labelled objects, the share with a box within ${metres} m, whatever its class.`, n.labels ? `${missed.toLocaleString('en-US')} of ${count(n.labels, 'object')} not seen at all` : 'No objects here.'),
    tile('Right class', num(d.right), 'Of the found objects, the share whose box has the right class.', n.found ? `${n.wrong_class.toLocaleString('en-US')} found, but as another class` : 'None was found.'),
    tile('Position error', d.position === null ? '–' : `${num(d.position)} m`, 'How far the box is from the object, seen from above: half of the found ones are nearer. Of the objects with the right class.', d.position90 === null ? 'None was found.' : `90 % are below ${num(d.position90)} m`),
    tile('Boxes on an object', num(d.onObject), 'Of the boxes, the share that is at an object, whatever its class.', n.boxes_on_nothing === null ? 'Not defined for this selection.' : `${count(n.boxes_on_nothing, 'box', 'boxes')} on nothing`)));
}

/** @param {any} a @param {View} v */
function edge(a, v) {
  if (v.doc.partial) return h('div', { class: 'mx-edge', role: 'status' }, 'Details for this distance are being calculated …');
  if (!v.doc.selection.parts.some((/** @type {any} */ p) => !/^label_kind = /.test(p.text))) return null;       // everything is selected: there is no edge
  if (a.counts.fp === null) return null;                                                         // boxes do not know the fact: no box is inside or outside
  const e = a.edge, item = (/** @type {number} */ n, /** @type {string} */ t) => h('span', null, h('b', null, String(n)), ` ${t}`);
  return h('div', { class: 'mx-edge', title: 'Pairs that cross the edge of the selection. The object decides: the first kind counts as found, the others count nowhere.' },
    h('span', null, 'At the edge of the selection:'), item(e.found_box_outside, 'found, but the box is outside'), item(e.box_inside_object_outside, 'box inside, the object outside'), item(e.box_inside_object_unknown, 'box inside, the object unknown'),
    e.found_box_outside + e.box_inside_object_outside + e.box_inside_object_unknown ? link('Show them', () => v.act.list('edge')) : null,
    // far objects lie beyond the path we drove, so their lane is unknown: nearer ones have an answer
    (v.doc.messages || []).some((/** @type {any} */ m) => /^TRY: near/.test(m.text)) && !v.doc.selection.parts.some((/** @type {any} */ p) => /\bdistance_m\b/.test(p.text)) ? link('Fewer unknown: only up to 40 m', v.act.near) : null);
}

/**
 * The finer split of the answer of `why` for one run, or null: it is used only when its numbers are exactly the ones of the metrics on screen (same
 * count of missed objects, or of false boxes), so a stale or differently selected answer never replaces the coarse bar.
 * @param {any} a @param {View} v @param {'misses' | 'false'} kind @param {string} [run]
 */
function fineFor(a, v, kind, run) {
  const f = v.fine ? fineOf(v.fine, run === 'b' ? 1 : 0, kind) : null;
  const want = kind === 'misses' ? a.counts.fn : a.counts.fp;
  return f && f.total === want && !v.doc.partial ? f : null;
}

/** @param {any} a @param {View} v @param {string} [run] a or b, when two are compared */
function whyCard(a, v, run) {
  const fine = fineFor(a, v, 'misses', run);
  if (fine) return fineCard({ fine, kind: 'misses', run, border: v.fine && v.fine.border, on: (id) => v.list === 'misses' && v.why === id && (!run || run === v.run), pick: (id) => v.act.list('misses', v.list === 'misses' && v.why === id && (!run || run === v.run) ? '' : id, run) });
  const w = a.why_missed, parts = whyParts(w), th = theme();
  const color = (/** @type {number} */ slot) => `--c:${slot < 0 ? UNKNOWN_COLOR[th] : PALETTE[th][slot]}`;
  const on = (/** @type {string} */ id) => v.list === 'misses' && v.why === id && (!run || run === v.run), title = run ? `Why ${run.toUpperCase()} missed` : 'Why missed';
  const pick = (/** @type {string} */ id) => () => v.act.list('misses', on(id) ? '' : id, run);
  if (!w.missed) return card(title, 'nothing was missed');
  return card(title, `${count(w.missed, 'object')}${run ? '' : ', each counted once'}; click to list`,
    h('div', { class: `mx-why${parts.some((p) => on(p.id)) ? ' pick' : ''}` }, parts.map((p) => h('button', { type: 'button', class: on(p.id) ? 'on' : '', style: `${color(p.slot)};flex:${p.share} 1 0`, title: `${p.n} ${p.label}: ${p.hint}`, 'aria-label': `${p.n} ${p.label}`, onclick: pick(p.id) }))),
    h('div', { class: 'mx-keys' }, parts.map((p) => h('button', { type: 'button', class: on(p.id) ? 'on' : '', style: color(p.slot), title: p.hint, onclick: pick(p.id) }, h('i', null), h('b', null, String(p.n)), p.label, h('span', null, `${Math.round(100 * p.share)} %`)))),
    v.fineNote ? h('p', { class: 'mx-foot' }, v.fineNote) : null);
}

/** Why boxes are false: only with the finer answer (there is no coarse form of it). @param {any} a @param {View} v @param {string} [run] */
function whyFalse(a, v, run) {
  const fine = fineFor(a, v, 'false', run);
  if (!fine || !fine.total) return null;
  const on = (/** @type {string} */ id) => v.list === 'false' && v.why === id && (!run || run === v.run);
  return fineCard({ fine, kind: 'false', run, border: v.fine && v.fine.border, on, pick: (id) => v.act.list('false', on(id) ? '' : id, run) });
}

/** The change per cause when two runs are compared. @param {View} v */
function changes(v) {
  const rows = v.fine ? changeRows(v.fine, 'misses') : [];
  return rows.length ? changeCard(rows, 'What changed, by cause') : null;
}

/** @param {any} a */
function errorsCard(a) {
  const e = a.errors, dim = (/** @type {string} */ t) => h('span', { class: 'dim' }, t);
  if (!e.hits) return card('Errors of the found ones', 'none found');
  const row = (/** @type {string} */ name, /** @type {any} */ q, /** @type {string} */ unit, /** @type {number} */ digits) => (q && q.n ? [h('span', null, name), h('b', null, `${num(q.median, digits)} ${unit}`), dim(`${num(q.p90, digits)} ${unit}`)] : null);
  const turned = Math.round((e.sideways_share || 0) * (e.n_with_heading || 0));
  return card('Errors of the found ones', count(e.hits, 'object'),
    h('div', { class: 'mx-errs' }, dim(''), dim('median'), dim('90 % are below'), row('Position', e.position_m, 'm', 2), row('Heading', e.heading_deg, '°', 1), row('Velocity', e.velocity_m_s, 'm/s', 2)),
    h('p', { class: 'mx-foot' }, e.n_flipped || turned ? `Heading turned round: ${e.n_flipped}, sideways: ${turned}. The median hides them.` : 'No heading is turned round or sideways.'));
}

/** @param {View} v @param {boolean} boxes */
function relaxCard(v, boxes) {
  const rows = relaxRows(v.doc), title = 'What a looser match changes';
  if (!rows.length) return v.doc.operating_point.any_class ? card(title, 'needs "same class"') : null;
  const missing = rows.filter((r) => !r.available).map((r) => r.distance_m);
  return card(title, `click a distance to use it${v.doc.comparison ? '; run A' : ''}`, relaxCharts(rows, v.doc.operating_point.distance_m, v.act.distance, boxes),
    missing.length ? h('p', { class: 'mx-foot' }, `Not matched with ${missing.join(' and ')} m yet. `, link('Match again with these distances', v.act.match)) : null,
    h('details', null, h('summary', null, 'As a table, with the new pairs'),
      h('div', { class: 'mx-scroll' }, h('table', { class: 'mx-tbl' },
        h('thead', null, h('tr', null, h('th', null, 'within'), ['found', 'missed', 'false', 'precision', 'recall', 'F1', 'position error', 'newly found', 'in another lane', 'lane unknown', 'changed its box'].map((x) => right(x)))),
        h('tbody', null, rows.filter((r) => r.available).map((r) => h('tr', null, cell(`${r.distance_m} m`, ''), cell(r.tp), cell(r.fn), cell(boxes ? r.fp : null), cell(num(r.precision)), cell(num(r.recall)), cell(num(r.f1)),
          cell(r.position_error_m === null ? null : `${num(r.position_error_m)} m`), cell(r.new_hits), cell(r.new_hits_other_lane), cell(r.new_hits_lane_unknown), cell(r.label_changed_box)))))),
      h('p', { class: 'mx-foot' }, 'A box that only fits a wider limit may belong to the neighbour: 4 m is wider than a lane. "In another lane" and "changed its box" show how often that is so.')));
}

/** @param {string} by @param {string} g */
function groupName(by, g) {
  if (by === 'recording_key') return `${g.slice(0, 10)}…`;
  const m = by === 'distance' ? /^([\d.]+)-([\d.]+|inf)$/.exec(g) : null;
  return m ? (m[2] === 'inf' ? `${m[1]} m and more` : `${m[1]} to ${m[2]} m`) : g;
}

/** @param {any} a @param {View} v @param {boolean} boxes */
function groupsCard(a, v, boxes) {
  const all = (a.by || []).filter((/** @type {any} */ r) => r.labels || r.fp), ap = v.by === 'class' && a.ap && a.ap.available ? a.ap.classes : null, recs = v.by === 'recording_key';
  const rows = v.by === 'distance' ? all.sort((/** @type {any} */ x, /** @type {any} */ y) => (parseFloat(x.group) || 0) - (parseFloat(y.group) || 0)) : all;
  const bar = (/** @type {number | null} */ x) => cell(x === null ? '–' : [h('span', { class: 'mx-bar', 'aria-hidden': 'true' }, h('i', { style: `width:${100 * x}%` })), num(x)]);
  return h('section', { class: 'mx-card' },
    h('h3', null, 'By', segmented([{ value: 'class', label: 'Class' }, { value: 'distance', label: 'Distance' }, { value: 'recording_key', label: 'Recording' }], v.by, v.act.by, 'Group by'), v.doc.comparison ? h('small', null, 'run A') : null),
    h('div', { class: 'mx-scroll' }, h('table', { class: 'mx-tbl' },
      h('thead', null, h('tr', null, h('th', null, ''), right('objects'), right('found'), right('missed'), boxes ? right('false') : null, right('recall'), boxes ? [right('precision'), right('F1')] : null, ap ? right('AP', 'Mean over the matched distances') : null)),
      h('tbody', null, rows.map((/** @type {any} */ r) => {
        const open = () => v.act.open({ recording_key: r.group });
        return h('tr', recs ? { class: 'go', tabindex: '0', title: `${r.group}: open in the player`, onclick: open, onkeydown: (/** @type {KeyboardEvent} */ e) => { if (e.key === 'Enter') open(); } } : null,
          cell(groupName(v.by, r.group), ''), cell(r.labels), cell(r.tp), cell(r.fn), boxes ? cell(r.fp) : null, bar(r.recall), boxes ? [bar(r.precision), cell(num(r.f1))] : null,
          ap ? h('td', { class: 'r', title: ap[r.group] && ap[r.group].mean === null ? `Shown from ${a.ap.min_labels} objects.` : null }, num(ap[r.group] && ap[r.group].mean)) : null);
      })))),
    noteLines(v.doc));
}

/** What the module adds to the numbers, folded. @param {any} doc */
function noteLines(doc) {
  const n = notes(doc);
  return n.length ? h('details', null, h('summary', null, count(n.length, 'note')), n.map((t) => h('p', { class: 'mx-foot' }, t))) : null;
}

/** @param {View} v */
function compareTable(v) {
  const cmp = v.doc.comparison, [ra, rb] = v.doc.runs, rows = cmp.rows, only = labelOnlyFact(v.doc), iv = rows[0].interval || {}, few = !iv.interval;
  /** @param {any} row @param {any} extra @param {string} head */
  const block = (row, extra, head) => [h('tr', null, h('td', { colspan: 6, style: 'padding-top:10px;white-space:normal' }, h('b', null, head), row.note ? h('span', { class: 'dim' }, ` ${row.note}.`) : '')),
    ...[...(extra ? detectionLines(v.doc.answers[0], v.doc.answers[1]) : []), ...compareLines(row, extra)].filter((l) => l.a !== null || l.b !== null).map((l) => h('tr', null, cell(l.label, ''),
      cell(`${num(l.a, l.digits)} ${l.unit}`, `r${l.better === 'a' ? ' mx-better' : ''}`), cell(`${num(l.b, l.digits)} ${l.unit}`, `r${l.better === 'b' ? ' mx-better' : ''}`), cell(signed(l.difference, l.digits)), cell(l.share ? pairBar(l.a, l.b) : '', ''), few ? null : cell(l.interval ? `${signed(l.interval[0], l.digits)} to ${signed(l.interval[1], l.digits)}` : '', '')))];
  const foot = [`Both on the same ${count(cmp.common.frames, 'frame')} and ${count(cmp.common.labels, 'object')} of the store; errors only where both found the object.`,
    only ? `Precision is not defined: a false box has no ${only}.` : '',
    few ? `No interval: it needs ${iv.needed || 20} recordings, here are ${iv.recordings || 0}. Do not read small differences as an improvement.` : 'An interval that contains 0 is no proven difference.',
    rows[1] ? '"Equal false boxes" moves the score limit of B until it has no more false boxes than A over everything, so a model that only scores higher gains nothing.' : ''];
  const side = (/** @type {number} */ i) => `${'AB'[i]}${v.roles ? ` · ${v.roles[i]}` : ''}`;
  return h('div', null, h('p', { class: 'mx-names' }, `○ ${side(0)} `, h('b', null, (v.names && v.names[0]) || ra.run_name), h('span', null, `● ${side(1)} `), h('b', null, (v.names && v.names[1]) || rb.run_name), h('small', null, 'the better value is bold')),
    h('div', { class: 'mx-scroll', style: 'max-height:none' }, h('table', { class: 'mx-tbl' },
    h('thead', null, h('tr', null, h('th', null, ''), right(side(0)), right(side(1)), right('B − A'), h('th', null, '0 to 1'), few ? null : h('th', null, '95 % interval of B − A'))),
    h('tbody', null, block(rows[0], cmp, 'Same score limit'), rows[1] ? block(rows[1], null, `Equal false boxes (B from score ${num(rows[1].b_limit)})`) : null))),
  h('p', { class: 'mx-foot' }, foot.filter(Boolean).join(' ')));
}

/** @param {View} v */
function emptyNote(v) {
  const e = emptyReason(v.doc);
  return h('div', { class: 'mx-note', style: 'padding:6px 0 2px' }, h('h3', null, e.title), h('p', null, e.text),
    h('div', { class: 'mx-row' }, e.without.map((w) => h('button', { class: 'btn', type: 'button', title: w.text || 'everything', onclick: () => v.act.text(w.text) }, 'Run without ', h('span', { class: 'mono' }, w.part.length > 40 ? `${w.part.slice(0, 40)}…` : w.part)))));
}

/** The table of a complete SELECT; a row that names a recording opens it. @param {any} t @param {(row: any) => void} open */
export function selectCard(t, open) {
  const at = (/** @type {string} */ c) => t.columns.indexOf(c), go = at('recording_key') >= 0;
  const time = t.columns.findIndex((/** @type {string} */ c) => /_ns$/.test(c));                  // a time of a frame leads to that frame
  const number = t.columns.map((/** @type {string} */ _c, /** @type {number} */ i) => t.rows.some((/** @type {any[]} */ r) => typeof r[i] === 'number'));
  const pick = (/** @type {any[]} */ r) => { /** @type {Record<string, any>} */ const o = {}; for (const c of ['recording_key', 'frame_index', 'object_key', 'prediction_key', 'score', 'class']) if (at(c) >= 0) o[c] = r[at(c)]; if (time >= 0) o.time_ns = r[time]; return o; };
  const text = (/** @type {any} */ x) => (x === null ? h('span', { class: 'dim' }, 'unknown') : typeof x === 'number' && !Number.isInteger(x) ? String(Number(x.toPrecision(5))) : typeof x === 'string' && /^[0-9a-f]{24,}$/.test(x) ? `${x.slice(0, 10)}…` : String(x));
  return card(count(t.n_rows, 'row'), `${t.truncated ? 'the first ones: add a condition or ORDER BY for others. ' : ''}${go && t.rows.length ? 'Click a row to open it in the player.' : ''}`,
    t.rows.length ? h('div', { class: 'mx-scroll', style: 'max-height:60vh' }, h('table', { class: 'mx-tbl' },
      h('thead', null, h('tr', null, t.columns.map((/** @type {string} */ c, /** @type {number} */ i) => h('th', { class: number[i] ? 'r' : '' }, c)))),
      h('tbody', null, t.rows.map((/** @type {any[]} */ r) => h('tr', go ? { class: 'go', tabindex: '0', onclick: () => open(pick(r)), onkeydown: (/** @type {KeyboardEvent} */ e) => { if (e.key === 'Enter') open(pick(r)); } } : null,
        r.map((x, i) => h('td', { class: number[i] ? 'r' : '', title: typeof x === 'string' ? x : null }, text(x)))))))) : null);
}
