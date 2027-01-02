// @ts-check
/** The question of the page "Scenarios": the situation, its fields, the bands. Keeps what was typed in `st.fields` and says when it changed; the conditions come from scenarios_logic.js. */
import { h, clear } from '../../core/util.js';
import { chips, segmented, selectEl } from '../../components/ui.js';
import { CLASSES, DIRECTIONS, RANGES, SITUATIONS, SPLITS, fieldsOf, problems, splitOf } from './scenarios_logic.js';

/**
 * @param {{st: {situation: string, fields: import('./scenarios_logic.js').Fields, at: string}, changed: () => void, show: () => void}} o changed: after every edit; show: Enter in a field
 * @returns {{el: HTMLElement, draw: () => void}} `draw`: again from `st` (an offered fix changed it)
 */
export function createScenarioForm(o) {
  const { st } = o, el = h('div', { class: 'sc-form' });
  /** @type {Map<string, {say: HTMLElement, inputs: HTMLElement[]}>} */ const checked = new Map();
  let named = h('span');

  /** Only the row of situations and the messages: a field keeps its focus while it is typed in. */
  function tell() {
    const wrong = problems(st.fields);
    for (const [id, { say, inputs }] of checked) {
      say.textContent = wrong[id] || '';
      for (const i of inputs) if (wrong[id]) i.setAttribute('aria-invalid', 'true'); else i.removeAttribute('aria-invalid');
    }
    const next = situations();
    named.replaceWith(next);
    named = next;
  }
  function edited() {
    st.situation = 'own';
    tell();
    o.changed();
  }
  /** No shortcuts of the workbench while typing; Enter asks. @param {KeyboardEvent} e */
  const keys = (e) => { e.stopPropagation(); if (e.key === 'Enter' && (!(e.target instanceof HTMLTextAreaElement) || e.ctrlKey || e.metaKey)) { e.preventDefault(); o.show(); } };

  const situations = () => segmented(SITUATIONS.map((s) => ({ value: s.id, label: s.label, title: s.title })), st.situation, (v) => {
    if (v !== 'own') st.fields = fieldsOf(v);                   // "Own" goes on from what is there
    st.situation = v;
    draw();
    /** @type {HTMLElement | null} */ (named.querySelector('[aria-checked=true]'))?.focus();
    o.changed();
  }, 'Situation');

  /** @param {string} id @param {HTMLElement[]} inputs */
  const message = (id, inputs) => { const say = h('span', { class: 'sc-bad', role: 'status' }); checked.set(id, { say, inputs }); return say; };

  /** @param {import('./scenarios_logic.js').RangeField} r */
  function range(r) {
    const end = (/** @type {0 | 1} */ i) => h('input', { class: 'num', type: 'text', inputmode: 'decimal', value: st.fields[r.id][i], 'aria-label': `${r.label} ${i ? 'to' : 'from'}, ${r.unit}`, placeholder: i ? 'max' : '0', onkeydown: keys,
      oninput: (/** @type {Event} */ e) => { st.fields[r.id][i] = /** @type {HTMLInputElement} */ (e.target).value; edited(); } });
    const inputs = [end(0), end(1)];
    return h('fieldset', { class: 'sc-field', title: r.title }, h('legend', null, r.label), h('div', { class: 'sc-range' }, inputs[0], 'to', inputs[1], r.unit), message(r.id, inputs));
  }

  function classes() {
    const host = h('div', { class: 'sc-field sc-wide', title: 'None chosen: all objects' }), fill = () => {
      clear(host).append(h('span', null, 'Who'), chips(CLASSES.map(([value, label]) => ({ value, label })), new Set(st.fields.classes), (next) => {
        const at = [...host.querySelectorAll('button')].indexOf(/** @type {HTMLButtonElement} */ (document.activeElement));
        st.fields.classes = [...next];
        fill();
        if (at >= 0) host.querySelectorAll('button')[at].focus();
        edited();
      }, 'Who; none chosen means all'));
    };
    fill();
    return host;
  }

  function bands() {
    const s = splitOf(st.fields.split), edges = h('input', { class: 'input', type: 'text', value: st.fields.edges, placeholder: s.id === 'none' ? '' : 'the usual ones', 'aria-label': `Bands begin at, ${s.unit}`, disabled: s.id === 'none', onkeydown: keys,
      oninput: (/** @type {Event} */ e) => { st.fields.edges = /** @type {HTMLInputElement} */ (e.target).value; edited(); } });
    return [h('label', { class: 'sc-field', title: 'The answer is cut into bands of this. Compare the models within a band, not the bands with each other' }, h('span', null, 'Split by'),
      selectEl(SPLITS.map((x) => ({ value: x.id, label: x.label })), s.id, (v) => { st.fields.split = v; st.fields.edges = ''; edited(); draw(); /** @type {HTMLElement | null} */ (el.querySelector('[data-split]'))?.focus(); }, { 'data-split': '1' })),
    h('label', { class: 'sc-field', title: 'Where each band begins, for example 0, 5, 10. The last one is open' }, h('span', null, `Bands begin at${s.unit ? ` (${s.unit})` : ''}`), edges, message('edges', [edges]))];
  }

  function draw() {
    checked.clear();
    const sql = h('textarea', { class: 'mx-sql', spellcheck: 'false', 'aria-label': 'One more condition in SQL', placeholder: "road_place = 'lane' AND abs(lane_rel) = 1", onkeydown: keys,
      oninput: (/** @type {Event} */ e) => { st.fields.sql = /** @type {HTMLTextAreaElement} */ (e.target).value; edited(); } });
    /** @type {HTMLTextAreaElement} */ (sql).value = st.fields.sql;
    named = situations();
    clear(el).append(h('div', null, named),
      h('div', { class: 'sc-fields' }, classes(), h('label', { class: 'sc-field', title: 'Which way the object drives against our path, estimated from the path we drove' }, h('span', null, 'Direction'),
        selectEl(DIRECTIONS.map(([value, label]) => ({ value, label })), st.fields.direction, (v) => { st.fields.direction = v; edited(); })), RANGES.map(range), bands()),
      h('details', { class: 'sc-more', open: !!st.fields.sql.trim() || st.at !== 'own' }, h('summary', null, 'More: a condition in SQL, score limits'), sql, message('sql', [sql]),
        h('label', { class: 'sc-field', style: 'margin-top:8px;max-width:360px', title: 'A model that gives more boxes finds more. At the same number of false boxes that no longer helps it' }, h('span', null, 'Score limit'),
          selectEl([{ value: 'own', label: 'each model its own' }, { value: 'equal', label: 'same number of false boxes as the first' }], st.at, (v) => { st.at = v; o.changed(); }))));
    tell();
  }
  draw();
  return { el, draw };
}
