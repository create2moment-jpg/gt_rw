// @ts-check
/**
 * Where a running night stands: the bar that stays under the log in Run Control, whatever the log shows. The numbers come with the row of the run
 * (`progress`, written by tools/sensor_state/night_progress.py). `progressWords` has no DOM; `createNightProgress` draws it and is patched on every poll.
 */
import { h } from '../../core/util.js';
import { fmtDuration } from './launcher_logic.js';

const PHASES = [
  ['start', 'Start-up', 'The evaluator starts and loads the model'],
  ['data', 'Read', 'Until the first sequences are read from the disk. Later ones are read beside the inference'],
  ['predict', 'Inference', 'The model runs on the GPU; the next sequences are read at the same time'],
  ['write', 'Write', 'The boxes of this part are written to the disk'],
  ['metrics', 'Own metrics', "The project's own metrics, on the CPU"],
];
const n = (/** @type {any} */ v) => (Number.isFinite(Number(v)) ? Math.max(0, Number(v)) : 0);

/**
 * @param {any} p `progress` of a run, null = it writes none
 * @returns {{head: string, unit: string, frac: number, side: string[], togo: string, steps: {label: string, state: 'done' | 'now' | 'next'}[],
 *   part: {label: string, title: string, phases: {id: string, label: string, title: string, time: string, state: 'done' | 'now' | 'next'}[]} | null, spent: string} | null}
 */
export function progressWords(p) {
  if (!p || !Array.isArray(p.steps)) return null;
  const at = p.steps.findIndex((/** @type {any} */ s) => s.id === p.step), part = p.part || null;
  const facts = p.step === 'facts', total = facts && p.facts ? n(p.facts.of) : n(p.total);
  const done = Math.min(total, facts ? n(p.facts && p.facts.done) : n(p.done) + (part && !part.second ? n(part.done) : 0));
  const side = [];
  if (!facts && n(p.without)) side.push(`${n(p.without)} without a result`);
  if (p.again && p.step === 'again') side.push(`second time: ${Math.min(n(p.again.total), n(p.again.done) + (part && part.second ? n(part.done) : 0))} of ${n(p.again.total)}`);
  const spent = PHASES.filter(([id]) => n((p.spent || {})[id]) >= 1), sum = spent.reduce((s, [id]) => s + n(p.spent[id]), 0);
  const now = part ? PHASES.findIndex(([id]) => id === part.phase) : -1;
  return {
    head: `${done} of ${total}`, unit: facts ? 'sequences have scene facts' : 'sequences evaluated', frac: total ? done / total : 0, side,
    togo: p.to_go_s ? `about ${fmtDuration(n(p.to_go_s))} to go for this step` : '',
    steps: p.steps.map((/** @type {any} */ s, /** @type {number} */ i) => ({ label: String(s.label), state: i < at ? 'done' : i === at ? 'now' : 'next' })),
    part: !part ? null : {
      label: `${part.number ? `Part ${part.number} of ${part.of}` : part.second ? 'Second time' : 'Second try'}: ${Math.min(n(part.done), n(part.total))} of ${n(part.total)}`,
      title: 'The evaluator works on a part of the sequences at a time. A sequence counts as soon as the model is through with it',
      phases: PHASES.filter(([id]) => id !== 'metrics' || part.phase === 'metrics').map(([id, label, title], i) => ({ id, label, title,
        time: (part.phases || {})[id] === undefined ? '' : fmtDuration(n(part.phases[id])), state: i < now ? 'done' : i === now ? 'now' : 'next' })),
    },
    spent: sum ? `Time so far: ${spent.map(([id, label]) => `${label.toLowerCase()} ${Math.round((100 * n(p.spent[id])) / sum)} %`).join(', ')}` : '',
  };
}

/** The bar; hidden while there is nothing to say. @returns {{el: HTMLElement, show: (p: any) => void}} */
export function createNightProgress() {
  const el = h('section', { class: 'lc-night', 'aria-label': 'Progress of this run', hidden: true });
  let before = '';
  return { el, show: (p) => {
    const w = progressWords(p), sig = JSON.stringify(w);
    if (sig === before) return;
    before = sig;
    el.hidden = !w;
    if (!w) { el.replaceChildren(); return; }
    const pct = Math.floor(100 * w.frac), word = { done: 'done', now: 'now', next: 'to come' };
    el.replaceChildren(
      h('div', { class: 'lc-night-row' }, h('b', null, w.head), h('span', null, w.unit), ...w.side.map((t) => h('span', { class: 'lc-night-side' }, t)), h('span', { class: 'spacer' }), w.togo ? h('span', null, w.togo) : '', h('b', null, `${pct} %`)),
      h('div', { class: 'lc-night-bar', role: 'progressbar', 'aria-valuemin': '0', 'aria-valuemax': '100', 'aria-valuenow': String(pct), 'aria-label': `${w.head} ${w.unit}` }, h('div', { style: `width:${100 * w.frac}%` })),
      h('div', { class: 'lc-night-row' },
        h('ol', { class: 'lc-night-steps', 'aria-label': 'Steps of the run' }, w.steps.map((s) => h('li', { class: s.state, title: word[s.state] }, s.label))),
        h('span', { class: 'spacer' }),
        w.part ? h('div', { class: 'lc-night-row' }, h('span', { class: 'lc-night-part', title: [w.part.title, w.spent].filter(Boolean).join('\n') }, w.part.label), h('ol', { class: 'lc-night-steps', 'aria-label': 'Where this part is' }, w.part.phases.map((s) => h('li', { class: s.state, title: s.title }, s.label, s.time ? h('small', null, s.time) : '')))) : ''));
  } };
}
