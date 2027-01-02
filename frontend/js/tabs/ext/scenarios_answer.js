// @ts-check
/** The answer of the page "Scenarios", drawn: what was counted, the false boxes, the measures of the whole situation, one measure over the bands. Numbers and words: scenarios_logic.js. */
import { h } from '../../core/util.js';
import { badge } from '../../components/ui.js';
import { LETTERS } from './metrics_many_logic.js';
import { bandChart, who } from './scenarios_chart.js';
import { FALSE_BOXES, GROUPS, bandText, countedText, diffText, falseOf, fewText, measureOf, notesOf, splitOf, thin, valueOf, valueText, valueTitle } from './scenarios_logic.js';

/** @typedef {import('./scenarios_chart.js').Model} Model */
/**
 * @typedef {{measure: string, details: Record<string, boolean>}} View what is looked at, kept by the page
 * @typedef {{cases: ((run: number, band: number | null) => void) | null, first: ((run: number) => void) | null, range: (run: number) => void, redraw: (measure?: boolean) => void, asked: {run: number, band: number | null} | null}} Act
 *   cases, first: null while the numbers are old; range: where the evaluation range of a model is set; redraw(true): another measure was chosen
 */

/** One value with its difference to the first model. @param {any} doc @param {import('./scenarios_logic.js').Measure} m @param {number} run @param {any} part @param {number | null} band @param {Act} act @param {boolean} ranges */
function cell(doc, m, run, part, band, act, ranges) {
  const x = valueOf(doc, m, run, part), text = valueText(m, x), d = diffText(m, x), title = valueTitle(m, x, LETTERS[0]), go = act.cases, on = !!act.asked && act.asked.run === run && act.asked.band === band;
  const value = text === '–' || m.late ? h('span', { class: `sc-v${text === '–' ? ' sc-none' : ''}`, title }, text)
    : h('button', { type: 'button', class: `sc-v${on ? ' on' : ''}`, title: `${title}\nClick: its cases`, disabled: !go, 'aria-label': `${LETTERS[run]}, ${m.label}: ${text}. Show the cases`, onclick: () => go && go(run, band) }, text);
  return h('td', { class: thin(part, x) ? 'sc-few' : '' }, value, thin(part, x) ? h('span', { class: 'sc-d', title }, 'few boxes') : '', d.text ? h('span', { class: `sc-d${d.sure ? ' sure' : ''}`, title }, d.text, ranges && d.range ? [' ', h('small', null, d.range)] : '') : '');
}

/** The names over the columns. @param {Model[]} models @param {Act} act @param {boolean} choose with "Make first" */
const heads = (models, act, choose) => models.map((m, run) => h('th', { scope: 'col' }, who(m, run), choose && run ? h('button', { type: 'button', class: 'mx-link', disabled: !act.first, title: 'The differences then refer to this model. Calculates again', 'aria-label': `Make ${m.name} first`, onclick: () => act.first && act.first(run) }, 'Make first') : ''));
/** @param {string} label @param {string} cls @param {...any} kids */
const table = (label, cls, ...kids) => h('div', { class: 'sc-scroll', tabindex: '0', role: 'region', 'aria-label': label }, h('table', { class: `sc-tbl${cls}` }, ...kids));

/** @param {any} doc @param {Model[]} models @param {Act} act */
function falseBoxes(doc, models, act) {
  const rows = models.map((_, run) => falseOf(doc, run)), some = rows.some((r) => r.here);
  /** @param {string} label @param {string} title @param {(r: ReturnType<typeof falseOf>) => any} of */
  const line = (label, title, of) => h('tr', null, h('th', { scope: 'row', title }, label), rows.map((r) => {
    const x = of(r);
    if (typeof x === 'string') return h('td', { class: x === '–' ? 'sc-none' : '' }, x);
    const d = diffText(FALSE_BOXES, x);
    return h('td', { title: valueTitle(FALSE_BOXES, x, LETTERS[0]) }, h('span', { class: `sc-v${x ? '' : ' sc-none'}` }, valueText(FALSE_BOXES, x)), d.text ? h('span', { class: `sc-d${d.sure ? ' sure' : ''}` }, d.text) : '');
  }));
  return h('section', { class: 'ov-card' }, h('div', { class: 'sc-title' }, h('h3', null, 'False boxes'), h('span', { class: 'sc-dim' }, 'per 100 frames, over all frames of these models')),
    h('p', { class: 'sc-dim' }, 'Read this first: a model that gives more boxes also finds more. A false box ', h('b', null, 'stays'), ' when it goes on over 3 labelled frames or more; the tracker makes an object of it.'),
    table('False boxes per model', ' sc-short', h('thead', null, h('tr', null, h('td'), heads(models, act, true))), h('tbody', null,
      line('All', 'Boxes that belong to no label, per 100 frames', (r) => r.all), some ? line('In this situation', 'The same, only in the frames of this situation. Possible when the condition is about our car or the scene alone', (r) => r.here) : '',
      line('That stay', 'Counted once each, however long they stay', (r) => r.stay), line('They stay for', 'Median time', (r) => r.length), models.length > 1 ? line('Another model has them too', 'Share of the staying ones', (r) => r.shared) : '')),
    models.length > 1 ? h('p', { class: 'mx-foot' }, 'Staying boxes that another model has too are more likely a missing label than a fault of the model.') : '');
}

/** @param {any} doc @param {Model[]} models @param {View} view @param {Act} act */
function whole(doc, models, view, act) {
  const bands = doc.bands.length > 0;
  /** @param {(typeof GROUPS)[number]} g */
  const group = (g) => {
    const open = !!view.details[g.id], list = g.measures.filter((m) => m.lead || open);
    return h('tbody', { class: g.quiet ? 'sc-quiet' : '' }, h('tr', { class: 'sc-group' }, h('th', { scope: 'rowgroup', colspan: String(models.length + 1) }, g.title, h('small', null, g.text),
      h('button', { type: 'button', class: 'mx-link', dataset: { details: g.id }, 'aria-expanded': String(open), 'aria-label': `${g.title}: ${open ? 'fewer' : 'more'} measures`, onclick: () => { view.details[g.id] = !open; act.redraw(); } }, open ? 'Less' : 'Details'))),
    list.map((m) => h('tr', { class: bands && m.key === view.measure ? 'on' : '' }, h('th', { scope: 'row', title: m.title }, bands && !m.late ? h('button', { type: 'button', class: 'sc-pick', dataset: { measure: m.key }, 'aria-pressed': String(m.key === view.measure), title: `${m.title}\nClick: over the bands`, onclick: () => { view.measure = m.key; act.redraw(true); } }, m.label) : m.label),
      models.map((_, run) => cell(doc, m, run, doc.whole, null, act, false)))));
  };
  return h('section', { class: 'ov-card' }, h('div', { class: 'sc-title' }, h('h3', null, 'The whole situation'), fewText(doc.whole) ? h('span', { class: 'sc-dim' }, `${fewText(doc.whole)}. No range is given, the values can be chance`) : ''),
    table('All measures, one column per model', doc.whole.few ? ' sc-few' : '', h('thead', null, h('tr', null, h('td'), heads(models, act, false))), GROUPS.map(group)),
    h('p', { class: 'mx-foot' }, `Click a value for its cases${bands ? ', a name to see it over the bands' : ''}. A dash: nothing to measure it on. Few boxes: from under 20 recordings, it can be chance.${models.length > 1 ? ' Small number: difference to A, for shares in percentage points; bold when its 95 % range leaves out 0. Hold the mouse over a value for its range. The ranges are not corrected for the number of models or values, so some leave out 0 by chance.' : ''}`));
}

/** @param {any} doc @param {Model[]} models @param {View} view @param {Act} act */
function overBands(doc, models, view, act) {
  if (!doc.bands.length) return h('section', { class: 'ov-card', dataset: { bands: '1' } }, h('h3', null, 'Bands'), h('p', { class: 'sc-dim' }, 'Choose "Split by" above to see how a measure changes, for example with the distance.'));
  const m = measureOf(view.measure), few = doc.bands.some((/** @type {any} */ b) => b.few);
  return h('section', { class: 'ov-card', dataset: { bands: '1' } }, h('div', { class: 'sc-title' }, h('h3', null, `${m.label} by ${splitOf(doc.split.name).name}`)), h('p', { class: 'sc-dim' }, `${m.title}.`), bandChart(doc, m, models),
    table(`${m.label}, one row per band`, '', h('thead', null, h('tr', null, h('td'), heads(models, act, false))),
      h('tbody', null, doc.bands.map((/** @type {any} */ b, /** @type {number} */ i) => h('tr', { class: b.few ? 'sc-few' : '' }, h('th', { scope: 'row', title: `${b.labels.toLocaleString('en-US')} labels, ${b.recordings} recordings, ${b.episodes} appearances` }, bandText(b, doc.split), b.few ? h('small', null, fewText(b)) : ''),
        models.map((_, run) => cell(doc, m, run, b, i, act, true)))))),
    h('p', { class: 'mx-foot' }, `Compare the models within a band, not the bands with each other.${few ? ' Few: under 20 recordings or 50 labels, so no range is given and the value can be chance.' : ''}`));
}

/** @param {any} out the answer of the route @param {string} title the situation in words @param {Model[]} models @param {View} view @param {Act} act @returns {HTMLElement[]} */
export function answerCards(out, title, models, view, act) {
  const doc = out.answer, notes = notesOf(doc).map((m) => h('p', { class: m.level === 'warning' ? 'sc-warn' : 'sc-dim', role: 'note' }, m.text, m.range ? [' ', h('button', { type: 'button', class: 'mx-link', onclick: () => act.range(/** @type {number[]} */ (m.range)[0]) }, 'Set it')] : ''));
  const n = (/** @type {number} */ v) => v.toLocaleString('en-US');
  const head = h('section', { class: 'ov-card' }, h('div', { class: 'sc-title' }, h('h3', null, title), doc.label_kind ? h('span', { class: 'sc-dim' }, `${doc.label_kind === 'auto' ? 'automatic' : doc.label_kind} labels`) : '', (out.synthetic || []).length ? badge('made-up boxes', 'warn', `Synthetic: ${out.synthetic.join(', ')}`) : ''),
    doc.scenario.labels ? h('p', { class: 'sc-dim' }, countedText(doc)) : [h('p', null, h('b', null, 'No label fits this situation.')), h('p', { class: 'sc-dim' }, `${n(doc.ground.labels)} labels in ${n(doc.ground.recordings)} recordings were looked at. Take a limit away or choose another kind of labels, then press Show.`)], notes);
  return doc.scenario.labels ? [head, falseBoxes(doc, models, act), h('div', { class: `sc-two n${models.length}` }, whole(doc, models, view, act), overBands(doc, models, view, act))] : [head];
}
