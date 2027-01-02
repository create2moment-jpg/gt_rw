// @ts-check
/** Page "Head in training", the ledger part: tables, checks and pictures. What they say: head_training_ledger_logic.js. */
import { h, copyText } from '../../core/util.js';
import { card, empty, simpleTable, toast } from '../../components/ui.js';
import * as L from './head_training_ledger_logic.js';

export const LEDGER_CSS = `
.ht-start { display: flex; flex-direction: column; gap: 4px; font-size: var(--fs-sm); color: var(--text-dim); } .ht-start > div { display: flex; flex-wrap: wrap; gap: 2px 18px; } .ht-start b { color: var(--text); font-weight: 600; overflow-wrap: anywhere; }
.ht { overflow-y: auto; } .ht > * { flex-shrink: 0; }
.ht-nav { position: sticky; top: -12px; z-index: 3; display: flex; flex-wrap: wrap; gap: 6px; padding: 6px 0; background: var(--bg); border-bottom: 1px solid var(--border); }
.ht-sec { display: flex; flex-direction: column; gap: 12px; min-width: 0; scroll-margin-top: 52px; }
.ht-sec > h2 { margin: 8px 0 0; font-size: 16px; } .ht-answer { font-size: var(--fs-md, 14px); line-height: 1.5; max-width: 90ch; }
.ht-answer.bad { border-left: 3px solid var(--err); padding-left: 9px; } .ht-answer.look { border-left: 3px solid var(--warn); padding-left: 9px; } .ht-answer.fine { border-left: 3px solid var(--ok); padding-left: 9px; }
.ht-checks { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 8px; font-size: var(--fs-sm); line-height: 1.5; }
.ht-checks li { display: flex; gap: 9px; } .ht-checks b { flex: 0 0 3.2em; font-weight: 650; } .ht-checks .bad b { color: var(--err); } .ht-checks .look b { color: var(--warn); } .ht-checks .fine b { color: var(--ok); } .ht-checks .info b { color: var(--text-dim); }
.ht-checks span { min-width: 0; overflow-wrap: anywhere; } .ht-checks small { display: block; color: var(--text-dim); font-size: inherit; }
.ht-scroll { overflow-x: auto; max-width: 100%; } .ht-scroll .tbl td { padding: 4px 8px; vertical-align: top; } .ht-scroll .tbl th { padding: 3px 8px; }
.ht-id { font-family: var(--font-mono, monospace); white-space: nowrap; } .ht-id button { margin-left: 6px; }
@media (max-width: 600px) { .ht-nav { flex-wrap: nowrap; overflow-x: auto; } .ht-nav .btn { flex: 0 0 auto; } }`;

/** A table that scrolls sideways on its own, reachable with the keyboard. @param {string} name @param {string[]} head @param {any[][]} rows */
export const table = (name, head, rows) => h('div', { class: 'ht-scroll', tabindex: '0', role: 'region', 'aria-label': name }, simpleTable(head, rows));

/** A short id of a recording, its full hash as title and a button to copy it. @param {{id: string, hash: string}} r */
export function recording(r) {
  const full = r.hash || r.id;
  return h('span', { class: 'ht-id', title: full }, r.id, h('button', {
    class: 'btn btn-sm', 'aria-label': `Copy the full id of recording ${r.id}`,
    onclick: async () => toast(await copyText(full) ? 'Recording id copied' : 'Could not copy: select the text in the tooltip', 'info'),
  }, 'Copy'));
}

const MARK = { bad: 'Fault', look: 'Look', info: 'Info', fine: 'Fine' };

/** @param {L.Answer} a */
export function startCheck(a) {
  if (!a.ledger) return card('Start check', empty('No ledger for this training', a.why));
  return card('Start check', h('ul', { class: 'ht-checks' }, L.checkRows(a).map((c) => h('li', { class: c.level }, h('b', null, MARK[c.level]),
    h('span', null, c.text, c.level === 'fine' || c.level === 'info' || !c.fix ? null : h('small', null, c.fix))))));
}

/** The line at the top: how each training was started. @param {Array<[string, L.Answer]>} trainings name and answer */
export function startLine(trainings) {
  const lines = trainings.flatMap(([name, a]) => { const f = L.startFacts(a); return f ? [h('div', null, h('b', null, name), ...f.map(([what, value]) => h('span', null, `${what}: `, h('b', null, value))))] : []; });
  return lines.length ? h('div', { class: 'ht-start', 'aria-label': 'How the training was started' }, lines) : null;
}

/** "What did it see?": facts, kinds of label and pictures. @param {L.Answer} a @param {(pictures: any[]) => HTMLElement} grid */
export function seenBody(a, grid) {
  if (!a.ledger) return [];                          // the sentence above says why and what to do
  const led = a.ledger;
  if (!led.seen.frames) return [empty('No batch recorded yet', 'The first batch appears after the first step. Press Read again.')];
  const planned = led.planned.map((/** @type {any} */ p) => [p.name, L.percent(p.share, 1), p.recordings === null ? '—' : String(p.recordings)]);
  return [
    card('Counts', h('div', null, table('Counts', ['What', 'Number'], L.factRows(led)))),
    card('Kinds of label', h('div', null, table('Kinds of label', ['Kind', 'Frames', 'Share of frames', 'Recordings', 'Share of recordings', 'Planned share'], L.kindRows(led)),
      planned.length ? h('details', null, h('summary', { class: 'ht-dim' }, 'What the sampler was set to'), table('Sampler settings', ['Kind in the config', 'Planned share', 'Recordings'], planned)) : null,
      h('p', { class: 'ht-dim' }, 'Manual labels are often few, from other places and other times than the automatic ones: differences between the kinds can come from that.'))),
    grid(L.seenPictures(led)),
  ];
}

/** "From whom does it learn?": by kind of label, by place in the clip, time lag, jumps, recordings. @param {L.Answer} a @param {(pictures: any[]) => HTMLElement} grid */
export function learnBody(a, grid) {
  if (!a.ledger) return [];
  const led = a.ledger, place = L.placeTable(led), lags = L.lagRows(led);
  if (!led.seen.frames) return [];
  return [
    grid(L.learnPictures(led)),
    card('Last half of the training, by kind of label', h('div', null,
      led.learn.compare.length ? h('ul', { class: 'ht-said' }, led.learn.compare.map((/** @type {string} */ s) => h('li', null, s))) : null,
      table('Last half by kind of label', ['Kind', 'Recordings', 'Labels', 'Objects loss per label', 'Background loss per query', 'Found', 'Distance, m'], L.lastRows(led)),
      h('p', { class: 'ht-dim' }, `"few": under ${L.FEW} recordings of that kind. Labels of one recording resemble each other, so nothing is compared then.`))),
    card('By place in the clip (last half)', place.rows.length ? table('By place in the clip', place.head, place.rows) : empty('No place in the clip was recorded')),
    card('Time lag of the boxes (experimental)', lags.length
      ? h('div', null, table('Time lag', ['Kind', 'Result', 'Range offset', 'Labels', 'Recordings'], lags),
        h('p', { class: 'ht-dim' }, 'Worked out from moving objects in the last half, with a range offset estimated beside it. If two kinds differ, one of them may be off in time; which one is not known. The true offset is usually larger than this number.'))
      : empty('No time lag could be worked out', 'It needs moving objects close to a box; few or only similar motions are not enough.')),
    card('Jumps of the loss', led.jumps.length
      ? table('Jumps of the loss', ['Step', 'Size', 'Goes with', 'What was seen', 'Recording, frame'], led.jumps.map((/** @type {any} */ j) => [
        String(j.step), L.times(j.size), j.goes_with, j.text,
        h('span', null, j.recordings.map((/** @type {any} */ r) => h('div', null, recording(r), ` frame ${r.frame}`)), j.more ? h('div', { class: 'ht-dim' }, `and ${j.more} more`) : null)]))
      : empty('No jump found', 'No batch lies far above the loss of the batches around it.')),
    card('Recordings worth a look', led.recordings.length
      ? h('div', null, table('Recordings worth a look', ['Recording', 'Kind', 'Frames', 'Labels', 'Loss against the usual', 'Also seen'], led.recordings.map((/** @type {any} */ r) => [
        recording(r), L.kindName(r.kind), String(r.frames), String(r.labels), L.times(r.ratio), r.reason || '—'])),
      h('p', { class: 'ht-dim' }, `Each frame's objects loss per label is held against the middle value of the same kind of label in the batches around it (at least ${L.FEW} other recordings). Listed: 1.3 times the usual or more, and far outside the spread of the recordings of its kind. A recording here can be hard or wrongly labelled.`))
      : empty(led.recordings_why ? 'No recording is judged' : 'No recording stands out', led.recordings_why || 'None with at least 5 judged frames lies both 1.3 times above the usual of its kind and outside its spread.')),
  ];
}

/** "Is a difference real?" @param {L.Answer} a @param {L.Answer | null} b @param {string} run @param {string} other */
export function differenceBody(a, b, run, other) {
  if (!b) return [];
  const rows = L.differences(a, b);
  return [
    rows && rows.length ? card('Settings that differ', table('Settings that differ', ['Setting', run, other], rows)) : null,
    h('p', { class: 'ht-dim' }, L.SEED_RULE),
  ];
}
