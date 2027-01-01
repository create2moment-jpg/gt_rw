// @ts-check
/**
 * Judging label suspicions in words (no DOM): the case, how far the judging is, the range at the end of a block, and which case comes next.
 * The counting is the backend's (backend/gtdebug_backend/label_review/core.py); here nothing is estimated.
 */
import { sizeText } from './gt_quality_logic.js';

/** The answers with their keys. */
export const ANSWERS = [
  { verdict: 'label_wrong', key: 'w', name: 'Label wrong' },
  { verdict: 'label_fine', key: 'r', name: 'Label fine' },
  { verdict: 'unsure', key: 'u', name: 'Unsure' },
];
export const BLOCK = 30;
const MANY = 0.2;          // one sequence with more than this share of all cases is worth a word
/** The rules with a label kind, in the backend's list SOURCES['gt_quality']. */
export const LABEL_RULES = new Set(['jump', 'turn_around', 'class_change', 'size_change', 'hole', 'broken', 'double', 'empty']);
/** What a correct label can look like under a rule that cannot see that an object is hidden. */
const HIDDEN = /** @type {Record<string, string>} */ ({ hole: 'A hidden object is right without a label.', empty: 'A hidden object is right without a point.' });

/** @typedef {{order: string, of: number, judged: number, new_before: number, changed_before: number, skipped_before: number, found_wrong: number, goal: number, in_block: number, block_end: boolean,
 *   next_case_id: string | null, no_range: string | null, range: null | {judged: number, wrong: number, fine: number, unsure: number, low_percent: number, high_percent: number}}} Summary */

const n = (/** @type {number} */ k, /** @type {string} */ one, many = `${one}s`) => `${k} ${k === 1 ? one : many}`;

/** @param {any} c a case @param {Summary} s */
export const caseNumber = (c, s) => `Case ${c.position} of ${Math.max(c.position, s.goal)}`;
/** What made the rule fire, with its value. @param {any} c @param {{what: string, unit: string}} list */
export const reasonText = (c, list) => [list.what, sizeText(c.value, list.unit)].filter(Boolean).join(': ');
/** @param {any} c @param {string} rule */
export const objectText = (c, rule) => [c.class && c.distance_m !== null ? `${c.class} at ${Math.round(c.distance_m)} m` : c.class, c.rule_note, HIDDEN[rule]].filter(Boolean).join(' · ');

/** @param {string} verdict */
export const answerName = (verdict) => (verdict === 'skipped' ? 'skipped' : (ANSWERS.find((a) => a.verdict === verdict)?.name || '').toLowerCase());
/** After an answer. @param {any} c @param {string} verdict */
export const saidText = (c, verdict) => `Case ${c.position}: ${answerName(verdict)}. z to undo`;

/** @param {NonNullable<Summary['range']>} r */
export function rangeText(r) {
  const share = r.low_percent === r.high_percent ? `${r.low_percent}` : `${r.low_percent} to ${r.high_percent}`;
  return `label wrong in ${share} % of the sequences with this suspicion`;
}

/** What is missing before the last judged case. @param {Summary} s */
export const gapText = (s) => [s.new_before ? n(s.new_before, 'new case') : '', s.changed_before ? n(s.changed_before, 'changed label') : '', s.skipped_before ? n(s.skipped_before, 'skipped case') : ''].filter(Boolean).join(', ');

/** The state of one rule in one line. @param {Summary} s */
export function stateText(s) {
  if (!s.of) return 'No case can be judged: the track numbers are not unique in their frames';
  const gap = gapText(s), open = gap ? `, ${gap} before this point` : '';
  if (s.range) return `Judged ${s.range.judged}: ${rangeText(s.range)}${s.judged > s.range.judged ? ` · ${s.judged} judged by now${open}` : ''}`;
  if (s.no_range === 'too_few') return `${s.judged} judged, too few for a range`;
  return s.judged ? `${s.in_block} of ${s.goal} judged${open}` : 'Not judged';
}

/** The text of the button that goes on with the fair draw, '' when every case is judged. @param {Summary} s */
export function goOnText(s) {
  if (!s.next_case_id) return '';
  if (s.block_end) return `Judge ${Math.min(BLOCK, s.of - s.goal)} more`;
  if (s.judged) return `Continue, ${s.in_block} of ${s.goal}`;
  return s.of < BLOCK ? `Judge ${s.of === 1 ? 'the only case' : `all ${s.of} cases`}` : `Judge ${BLOCK} random cases`;
}

/** What somebody must know who reads the numbers. @param {{usage: string, sequences: number, unclear: number, largest_sequence_share: number | null, summary: Summary}} r */
export function limitsOf(r) {
  const top = r.largest_sequence_share || 0;
  return [
    r.summary.order === 'random' && r.summary.of > 0 && r.summary.of < BLOCK ? `Only ${n(r.summary.of, 'sequence has', 'sequences have')} this case: ${r.summary.of} is all there is.` : '',
    r.sequences > 1 && top > MANY ? `One sequence has ${Math.round(100 * top)} % of all cases; it counts once here.` : '',
    r.unclear ? `${n(r.unclear, 'case')} left out: the track number is not unique in its frame.` : '',
  ].filter(Boolean);
}

/** Stands beside every rate. @param {string} usage */
export const usageText = (usage) => (usage === 'train' ? 'Training sequences, the first by time: not yet a rate for all training data.' : 'These are test sequences: use the rate to correct labels, never to set a limit or to choose training data.');

/** What the earlier answer of a case means for judging it now. @param {{state: string} | undefined} a */
export const earlierText = (a) => (a?.state === 'skipped' ? 'You skipped this case; Unsure is fine' : a?.state === 'changed' ? 'The label has changed since your answer. Please judge again.' : '');

/** The end of a block, or of the list. @param {Summary} s @param {string} justSkipped @returns {{title: string, text: string}} */
export function endText(s, justSkipped) {
  if (justSkipped || (s.next_case_id && !s.block_end)) {
    return { title: `${s.in_block} of ${s.goal} judged`, text: `Only skipped cases are left here. Answer them to get a result; Unsure is fine.` };
  }
  if (s.no_range === 'largest_first') return { title: `All ${s.of} judged`, text: `Found ${n(s.found_wrong, 'wrong label')}. The largest cases are not a fair choice, so they give no share.` };
  if (s.range) {
    const r = s.range;
    return { title: `${r.judged} cases judged`, text: `${rangeText(r)[0].toUpperCase()}${rangeText(r).slice(1)}. ${r.wrong} wrong, ${r.fine} fine, ${r.unsure} unsure${r.unsure ? ' (counted both ways)' : ''}.` };
  }
  return s.of ? { title: `${s.judged} judged`, text: 'Too few for a range.' } : { title: 'Nothing to judge', text: 'This rule has no case that can be judged.' };
}

/** The case that will most likely follow, to load it ahead: the first one after this without an answer that counts. @param {any[]} cases @param {Record<string, any>} answers @param {string} id */
export function likelyNext(cases, answers, id) {
  const open = cases.filter((c) => c.case_id !== id && !['counts', 'skipped'].includes(answers[c.case_id]?.state));
  return open[0] || null;
}
