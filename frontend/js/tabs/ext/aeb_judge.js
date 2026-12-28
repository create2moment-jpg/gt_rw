// @ts-check
/**
 * AEB tab, view Run: what was missed and what could not be judged (backend aeb/judge.py). DOM only; the logic is in aeb_logic.js.
 */
import { h } from '../../core/util.js';
import { badge, card, empty, simpleTable } from '../../components/ui.js';
import { OLD_RULE, fmtNum, isOldRule, missedRows, ofTime } from './aeb_logic.js';

/** The note on a report of the old rule, else null. @param {any} rep */
export function oldRuleNote(rep) {
  return isOldRule(rep) ? h('div', { class: 'aeb-banner', role: 'note' }, OLD_RULE) : null;
}

/** The Event / frame view at an expected activation that has no event. @param {{seq: string, frame: number, missed: boolean}} a */
export function askedNote(a) {
  return empty(a.missed ? 'Missed activation' : 'Expected activation, not judged',
    `${a.seq}: an activation is asked for from frame ${a.frame} on. ${a.missed ? 'The predictions give none.' : 'It could not be tested here; the reason is in the view Run.'} Step through the frames to see what the function saw.`);
}

/**
 * The card "Missed activations": the labels, a recorded signal or the expectation ask for an activation, the predictions give none.
 * @param {any} rep a run report @param {(row: {seq: string, index: number, missed: boolean}) => void} open opens the frame in the Event / frame view
 */
export function missedCard(rep, open) {
  const rows = missedRows(rep);
  const m = (rep.summary || {}).missed;
  const none = m && m.judged_s
    ? empty(`Nothing missed in the judged ${ofTime(m.judged_s, m.duration_s)}`, 'Every expected activation there has one from the predictions.')
    : empty('Not known', 'Nothing here says where an activation is right. Fix: use a run whose labels have speeds and track ids in every frame.');
  return card('Missed activations', rows.length ? simpleTable(['sequence', 'time s', 'result', 'asked by', 'object', 'why not judged'], rows.map((r) => [
    r.index === null ? r.seq : h('a', { href: '#/aeb', title: 'Open this frame', onclick: (/** @type {Event} */ ev) => { ev.preventDefault(); open(r); } }, r.seq),
    `${fmtNum(r.t0_s)} to ${fmtNum(r.t1_s)}`, badge(r.missed ? 'missed' : 'not judged', r.missed ? 'fp' : 'neutral'), r.kind, r.object, r.reason])) : none,
  { kind: 'observation', subtitle: 'asked for, but no activation' });
}
