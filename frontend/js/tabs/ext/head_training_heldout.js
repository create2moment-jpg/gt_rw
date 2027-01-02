// @ts-check
/**
 * Page "Head in training", the card "Check on unseen recordings": picture over the steps, table, sentences, and an empty
 * state that names the command. What it says: head_training_heldout_logic.js. Uses the classes of the page (LEDGER_CSS).
 * The element has ``destroy()``: call it before the card is thrown away.
 */
import { h } from '../../core/util.js';
import { card, empty } from '../../components/ui.js';
import { createStepChart } from './training_chart.js';
import { colorAt } from './training_logic.js';
import { table } from './head_training_ledger.js';
import * as L from './head_training_heldout_logic.js';

const TITLE = 'Check on unseen recordings';

/** @param {L.Answer} answer @returns {HTMLElement & {destroy: () => void}} */
export function heldoutCard(answer) {
  const d = answer.heldout;
  if (!d || !d.rows.length) {
    return Object.assign(card(TITLE, empty(answer.why || 'No step has been checked yet.', L.COMMAND)), { destroy() {} });
  }
  /** @type {L.Row[]} */
  const rows = d.rows;
  const keys = L.groupKeys(rows), warn = L.warning(d);
  const body = rows.map((r) => [
    L.stepName(r, d.reference_step),
    h('span', { title: r.why }, L.note(r)),
    ...keys.map((k) => {
      const c = L.cell(r.groups?.[k], r.step === d.reference_step);
      return h('span', { title: c.title }, h('div', null, c.value),
        c.change ? h('small', { style: `display:block;white-space:nowrap;color:var(${c.level === 'up' ? '--ok' : c.level === 'down' ? '--err' : '--text-dim'})` }, c.change) : null);
    }),
    r.false_per_frame === null ? '—' : r.false_per_frame.toFixed(2),
  ]);
  const picture = L.lines(rows), host = h('div');
  const el = card(TITLE, h('div', { style: 'display:flex;flex-direction:column;gap:10px' },
    warn ? h('p', { class: 'ht-answer look', role: 'status' }, warn) : null,
    d.sentences.length ? h('ul', { class: 'ht-said' }, d.sentences.map((/** @type {string} */ s) => h('li', null, s))) : null,
    h('p', { class: 'ht-dim' }, `${L.basis(d)} Found = share of the labels with a box of the right class. Under each share: points more or less than the reference, with the range.`),
    picture.x.length > 1 ? host : null,
    table('What each step finds', ['Step', 'Note', ...keys.map(L.groupName), 'False per frame'], body),
    d.notes.length ? h('ul', { class: 'ht-said' }, d.notes.map((/** @type {string} */ s) => h('li', null, s))) : null));
  const chart = picture.x.length > 1
    ? createStepChart(host, { x: picture.x, series: picture.series.map((s, i) => ({ ...s, color: colorAt(i) })), fmt: (v) => `${v.toFixed(0)} %`, empty: 'Nothing measured yet' },
      { height: 190, title: 'Found on unseen recordings, by training step' })
    : null;
  return Object.assign(el, { destroy() { chart?.destroy(); } });
}
