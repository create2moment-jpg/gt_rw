// @ts-check
/** Page "Head in training": the cards of the closer looks. What they say: head_training_slices_logic.js. Uses LEDGER_CSS. */
import { h, clear } from '../../core/util.js';
import { card, empty, segmented } from '../../components/ui.js';
import { table, recording } from './head_training_ledger.js';
import { kindName } from './head_training_ledger_logic.js';
import * as L from './head_training_slices_logic.js';

export const SLICES_CSS = `
.ht-cells td { min-width: 6.5em; } .ht-cells small { display: block; color: var(--text-dim); white-space: nowrap; }
.ht-cells .grey { color: var(--text-dim); font-style: italic; background: var(--bg-2); }
.ht-switch { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 8px; }`;

const dim = (/** @type {string} */ text) => h('p', { class: 'ht-dim' }, text);

/** @param {string} name @param {ReturnType<typeof L.sliceTable>} t @param {string} otherName */
function cells(name, t, otherName) {
  return h('div', { class: 'ht-scroll', tabindex: '0', role: 'region', 'aria-label': name }, h('table', { class: 'tbl ht-cells' },
    h('thead', null, h('tr', null, t.head.map((x) => h('th', { scope: 'col' }, x)))),
    h('tbody', null, t.rows.map((r) => h('tr', null, h('th', { scope: 'row' }, r.name), r.cells.map((c) => (c
      ? h('td', { class: c.grey ? 'grey' : '', title: c.note }, c.grey ? 'few' : c.found, h('small', null, `${c.labels} labels`),
        c.other ? h('small', null, `${otherName}: ${c.other}`) : null)
      : h('td', { class: 'grey' }, '—'))))))));
}

/** Class x distance or size, the kind of label as a switch. @param {any} ledger @param {any} other ledger of the other training or null
 * @param {string} otherName @param {{kind?: string, view?: 'distance' | 'size'}} chosen kept by the page */
export function slicesCard(ledger, other, otherName, chosen) {
  const slices = ledger.slices;
  if (!slices) return dim(L.notRecorded(ledger, 'Loss and hits by class, distance and size'));
  const kinds = L.sliceKinds(slices);
  const title = 'What is found, by class and distance (last half)';
  if (!kinds.length) return card(title, empty('Nothing summed up yet', 'The first sums come after some batches. Press Read again.'));
  const host = h('div');
  const draw = (/** @type {string} */ focus = '') => {
    const kind = chosen.kind && kinds.includes(chosen.kind) ? chosen.kind : kinds[0], view = chosen.view || 'distance';
    clear(host);
    host.append(h('div', { class: 'ht-switch' },
      segmented(kinds.map((k) => ({ value: k, label: kindName(k) })), kind, (k) => { chosen.kind = k; draw('Kind of label'); }, 'Kind of label'),
      segmented([{ value: 'distance', label: 'by distance' }, { value: 'size', label: 'by length' }], view, (v) => { chosen.view = /** @type {any} */ (v); draw('Columns'); }, 'Columns')),
      cells(title, L.sliceTable(slices, view, kind, other && other.slices), otherName),
      dim('Large number: share of the labels found. "few": under 200 labels, too few to read. Far and small objects are always harder: compare a cell with the same cell of another training, not with its neighbour. Loss, distance and false boxes are in the tooltip of a cell.'),
      other && !other.slices ? dim(`${otherName}: ${L.notRecorded(other, 'by class and distance')}`) : '');
    if (focus) /** @type {HTMLElement | null} */ (host.querySelector(`[aria-label="${focus}"] .on`))?.focus();
  };
  draw();
  return card(title, host);
}

/** "What did it see": class mix and sensor signal. @param {any} ledger */
export function seenExtras(ledger) {
  const { slices, signal } = ledger;
  const mix = slices ? L.classMix(slices) : { head: [], rows: [] };
  const out = [];
  if (!slices && !signal) return [dim(L.notRecorded(ledger, 'Class mix and sensor signal'))];
  if (!slices) out.push(dim(L.notRecorded(ledger, 'Class mix')));
  else if (mix.rows.length) out.push(card('Classes in the labels', h('div', null, table('Classes in the labels', mix.head, mix.rows), dim('Share of the labels of that kind, and their number. "none": the training never saw this class with that kind of label.'))));
  if (!signal) out.push(dim(L.notRecorded(ledger, 'Sensor signal')));
  else if (signal.rows.length) {
    out.push(card('Sensor signal', h('div', null, table('Sensor signal', ['Kind', 'Sensor', 'Frames', 'Switched off by the training', 'Almost no signal'], L.signalRows(signal)),
      signal.examples.length ? table('Frames with almost no signal', ['Recording', 'Frame', 'Sensor'], signal.examples.map((/** @type {any} */ e) => [recording(e), String(e.frame), e.sensor])) : null,
      dim('Switched off: the training does this on purpose. Almost no signal: under 5 % of the usual of that sensor in this run.'))));
  }
  return out;
}

/** The frames behind the time lines of the start check. @param {any} ledger */
export function timeExamples(ledger) {
  if (!ledger || !ledger.time || !ledger.time.examples.length) return null;
  return card('Time and own motion: examples', table('Time and own motion', ['Recording', 'Frame', 'What', 'Value'],
    ledger.time.examples.map((/** @type {any} */ e) => [recording(e), String(e.frame), ...L.timeExample(e)])));
}

/** Section 5: the pair and what unseen recordings said. @param {any} pair @param {Array<[string, any]>} unseen */
export function pairBody(pair, unseen) {
  const said = L.unseenSentences(unseen);
  return [
    pair && pair.said.length > 1 ? card('Same start, same data?', h('ul', { class: 'ht-said' }, pair.said.slice(1).map((/** @type {string} */ s) => h('li', null, s)))) : null,
    said.length ? card('On unseen recordings', h('ul', { class: 'ht-said' }, said.map((s) => h('li', null, s)))) : null,
  ];
}
