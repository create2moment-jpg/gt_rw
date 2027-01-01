// @ts-check
/**
 * The block "Data quality: what would we lose?" of the page GT quality (Training data): the result of the command data_quality of Run Control. Do the faults pile up in a few
 * splits, and what would a limit leave out? It reads only the report of that run, which has no split id. No colour judges anything: no limit has been agreed.
 * Words and choices: data_quality_logic.js. Tests: tests/frontend/test_data_quality.js.
 */
import { h } from '../../core/util.js';
import { badge, segmented } from '../../components/ui.js';
import { openCommand } from './open_command.js';
import { dayOf, faultName, faults, gaps, groupName, labelForm, labelsNewer, lossState, nextStep, partOf, percent } from './data_quality_logic.js';

const GUIDE = 'modules/split_quality/docs/USE_IN_XFLOW.md', POLICY = 'features/gt_quality.md#write-a-policy';
const FORM = 'Opens the form with the newest finished label check. Nothing is started yet';
const n = (/** @type {number} */ v) => v.toLocaleString('en-US');
const dim = (/** @type {any[]} */ ...text) => h('p', { class: 'cg-dim' }, ...text);
const right = (/** @type {any} */ x) => h('td', { class: 'r' }, x);
const heads = (/** @type {string[]} */ names, left = 1) => h('thead', null, h('tr', null, names.map((x, i) => h('th', i < left ? null : { class: 'r' }, x))));

/**
 * @param {import('../registry.js').AppContext} ctx
 * @param {{kind?: string, fault?: string}} ts what is chosen and open, kept for the tab
 * @param {ReturnType<typeof import('./data_quality_logic.js').lossRuns>} found @param {any} page the report file of `found.shown`, or nothing
 * @param {{toDoc: (doc: string) => void, toLog: (run: string) => void}} go
 * @returns {HTMLElement}
 */
export function lossBlock(ctx, ts, found, page, go) {
  const box = h('div', { class: 'gq-check', dataset: { check: 'data_quality' } });
  const button = (/** @type {string} */ text, /** @type {string} */ title, /** @type {() => void} */ onclick) => h('button', { type: 'button', class: 'btn', title, onclick }, text);
  const more = (/** @type {string} */ text, /** @type {() => void} */ onclick) => h('button', { type: 'button', class: 'lc-more', onclick }, text);
  const toLabels = () => openCommand(ctx, 'dataset_check', labelForm(found, page));
  // '' = the newest finished label check of the training data; a result of validation stays with its own; the policy stays the one of the result on the page
  const toForm = () => openCommand(ctx, 'data_quality', { DQ_RESULTS: page && !partOf(page.report).train ? found.shown.facts.results : '', DQ_POLICY: (found.shown && found.shown.facts && found.shown.facts.policy) || '' });
  const actions = {
    labels: () => button(page.rules === 'older' ? 'Run the label check again' : 'Continue the label check', 'Opens the form with this check filled in. Nothing is started yet', toLabels),
    form: () => button('Decide again', FORM, toForm),
    policy: () => more('How to write a policy', () => go.toDoc(POLICY)),
    guide: () => more('How to use the list', () => go.toDoc(GUIDE)),
  };

  function draw() {
    const state = lossState(found, page), { last, shown, labels, labelsLive } = found;
    const below = page && nextStep(page).go.includes('form');      // the next step has the button then
    const start = state.live || below ? '' : labels ? button(shown ? 'Decide again' : 'Open the form', FORM, toForm)
      : labelsLive ? '' : button('Start the label check', 'Opens the form with this check filled in. Nothing is started yet', toLabels);
    box.replaceChildren(h('div', { class: 'dbg-head' }, h('div', { class: 'dbg-what' }, h('h4', null, 'Data quality: what would we lose?', ' ', badge(state.text, state.live ? 'info' : '')),
      h('p', null, 'Do the faults of the label check pile up in a few splits, and what would a limit leave out? A split is one piece of a drive.')),
    last ? more('Log', () => go.toLog(last.name)) : '', start),
    ...(!labels && !shown && !labelsLive ? [dim(found.selection ? 'The finished label check ran on a selection. This block needs all labels and all recordings; in the same result folder the check keeps what is there.'
      : 'It needs a finished run of "Labels that contradict themselves" over all labels and all recordings. A Try is not enough.')] : []),
    ...(last && last !== shown && last.outcome && !state.live ? [h('p', { class: 'gq-verdict' }, last.outcome.headline)] : []),
    ...(page ? result(last !== shown, labelsNewer(found, page)) : []));
  }

  /** @param {boolean} earlier a later start has no result @param {boolean} old the label check has run since */
  function result(earlier, old) {
    const doc = page.report, { part, train } = partOf(doc), src = doc.source, next = nextStep(page);
    const measured = Object.values(part.checks).reduce((a, c) => a + (c.status.ok || 0), 0), missing = gaps(part);
    return [
      earlier ? h('h4', { class: 'gq-earlier' }, `Earlier result, ${dayOf(found.shown.started)}`) : '',
      h('p', { class: 'gq-head' }, page.headline),
      dim(`${n(measured)} of ${n(part.splits)} ${train ? 'training' : 'validation'} splits measured · ${src.dataset}, version ${src.version} · ${src.label_stream} · policy: ${doc.policy}`, train ? '' : ' · validation is only reported, never filtered'),
      missing.length ? h('ul', { class: 'gq-open gq-gaps' }, missing.map((t) => h('li', null, t))) : '',
      old ? dim('The label check has run again since then. Decide again to see the newest numbers.') : '',
      page.rules_note ? dim(page.rules_note) : '',
      doc.list_written ? h('div', { class: 'gq-time' }, h('h4', null, 'The list'), h('p', null, h('b', null, `${n(part.splits - part.left_out)} of ${n(part.splits)}`), ' training splits are used. One id per line in'),
        h('code', { class: 'gq-path' }, `${shownPath()}/${page.list}`), dim('It belongs to this run: whoever deletes the run in Run Control deletes the list.')) : '',
      doc.mode === 'select' && !doc.list_written ? h('div', { class: 'gq-time' }, h('h4', null, 'Why there is no list'), h('ul', { class: 'gq-open' }, doc.blocked.map((/** @type {string} */ t) => h('li', null, t)))) : '',
      h('div', { class: 'gq-time' }, h('h4', null, 'What to do now'), h('p', null, next.text), next.go.length ? h('div', { class: 'gq-cases gq-acts' }, next.go.map((a) => actions[a]())) : ''),
      part.policy_by_group.length ? policyTable(part, doc) : '',
      spreadTable(part),
    ];
  }

  const shownPath = () => String(found.shown.path || '').replace(/[\\/]+$/, '');

  /** @param {any} part */
  function spreadTable(part) {
    const kinds = /** @type {string[]} */ ([...new Set(part.spread.map((/** @type {any} */ r) => r.labels))]);
    if (!kinds.length) return '';
    const kind = ts.kind && kinds.includes(ts.kind) ? ts.kind : kinds[0], { rows, none } = faults(part, kind);
    const pick = kinds.length > 1 ? segmented(kinds.map((k) => ({ value: k, label: `${k} labels` })), kind, (v) => { ts.kind = v; draw(); /** @type {HTMLElement | null} */ (box.querySelector('.seg-btn.on'))?.focus({ preventScroll: true }); }, 'Kind of labels') : '';
    const pair = (/** @type {any} */ r, /** @type {number} */ i) => right([h('b', null, percent(r.real[i])), h('span', { class: 'cg-dim' }, ` / ${percent(r.chance[i])}`)]);
    return h('div', { class: 'gq-time' }, h('div', { class: 'dbg-head' }, h('div', { class: 'dbg-what' }, h('h4', null, 'Where the faults lie'),
      h('p', null, 'The share of all faults that lies in the worst 5, 10 and 20 % of the splits. Behind it: the share there by chance, if all splits were equally good.')), pick),
    rows.length ? h('div', { class: 'gq-wide' }, h('table', { class: 'mx-tbl gq-loss' }, heads(['', 'faults', 'of cases', 'splits with it', 'worst 5 % / chance', '10 % / chance', '20 % / chance', 'reading']),
      h('tbody', null, rows.map((r) => {
        const on = ts.fault === r.count;
        const toggle = () => { ts.fault = on ? '' : r.count; draw(); /** @type {HTMLElement | null} */ (box.querySelector(`[data-fault="${r.count}"]`))?.focus({ preventScroll: true }); };
        const line = h('tr', { class: 'go', tabindex: '0', role: 'button', 'aria-expanded': String(on), dataset: { fault: r.count }, title: 'What a limit on this fault would leave out', onclick: toggle,
          onkeydown: (/** @type {KeyboardEvent} */ e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); toggle(); } } },
        h('td', null, `${on ? '▾' : '▸'} ${faultName(r.count)}`), right(n(r.fired)), right(percent(r.fired, r.checked)), right(`${n(r.with_faults)} of ${n(r.splits)}`), [0, 1, 2].map((i) => pair(r, i)), right(r.verdict));
        return on ? [line, h('tr', { class: 'gq-more' }, h('td', { colspan: '8' }, limits(part, r)))] : line;
      })))) : '',
    none.length ? dim(`No faults: ${none.join(', ')}.`) : '',
    dim('"Piles up" = clearly more than chance: only then can leaving out splits help. It can also be one bad track per split, so look at cases first. The exact rule is in the report of the run.'));
  }

  /** What each limit on one fault would leave out. @param {any} part @param {any} r */
  function limits(part, r) {
    const t = part.limits.find((/** @type {any} */ x) => x.check === r.check && x.count === r.count);
    if (!t || !t.rows[0].left_out.some((/** @type {number} */ x) => x)) return h('p', null, `No limit of ${t ? 100 * t.limits[0] : 0.1} % or more would leave out a split.`);
    return [h('p', null, `If a split had to go when more than this share of its cases are faults, so many splits would be lost. With fewer than ${t.min_checked} cases a split is not judged and stays.`),
      h('div', { class: 'gq-wide' }, h('table', { class: 'mx-tbl' }, heads(['', 'splits', 'judged', ...t.limits.map((/** @type {number} */ x) => `more than ${100 * x} %`)]),
        h('tbody', null, t.rows.map((/** @type {any} */ g) => h('tr', null, h('td', null, groupName(g)), right(n(g.splits)), right(n(g.judged)), g.left_out.map((/** @type {number} */ x) => h('td', { class: 'r', title: `${n(x)} of ${n(g.splits)}` }, percent(x, g.splits)))))))),
      dim('A split with two values, for example day and dusk, counts in both rows. This table holds both kinds of labels.')];
  }

  /** @param {any} part @param {any} doc */
  function policyTable(part, doc) {
    const v = part.verdicts;
    return h('details', { class: 'gq-time', open: true }, h('summary', null, doc.list_written ? 'What this policy leaves out, by group' : 'What this policy would leave out, by group'),
      h('p', null, `${n(v.keep || 0)} keep · ${n(v.leave_out || 0)} leave out · ${n(v.cannot_judge || 0)} cannot judge · ${n(v.not_applicable || 0)} not concerned${part.review ? ` · ${n(part.review)} to review` : ''}`),
      h('div', { class: 'gq-wide' }, h('table', { class: 'mx-tbl gq-narrow' }, heads(['', 'splits', 'left out', 'share']),
        h('tbody', null, part.policy_by_group.map((/** @type {any} */ g) => h('tr', null, h('td', null, groupName(g)), right(n(g.splits)), right(n(g.left_out)), right(percent(g.left_out, g.splits))))))));
  }

  draw();
  return box;
}
