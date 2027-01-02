// @ts-check
/**
 * The group "Missing" of the page GT quality: objects that several models see and nobody labelled. The search takes minutes, so only its button starts it; it runs on the
 * server and goes on when the page is left. This module asks for its state and shows it. Empty while the plug-in label_review is off.
 * Words: missing_labels_logic.js. Search: backend sensor_state_view/metrics_missing.py. Tests: tests/frontend/test_missing_labels.js.
 */
import { h, isAbortError } from '../../core/util.js';
import { LabelReviewApi } from './label_review_api.js';
import { reviewState } from './label_review_line.js';
import { followMatch, runningMatch } from './metrics_match.js';
import { SOURCE, leftOutText, matchText, modelsText, resultOf, searchedText } from './missing_labels_logic.js';

const POLL_MS = 1000;
const WHY = 'At least two models see an object in three or more labelled frames, and no label explains it. It is a suspicion: models that learned from the same labels can share a mistake.';

/**
 * @param {import('../registry.js').AppContext} ctx
 * @param {{signal: AbortSignal, state: Pick<import('./sensor_state_api.js').SensorStateApi, 'get' | 'post'>, api?: LabelReviewApi, pollMs?: number, view?: {missing?: boolean}}} o `state`: to match a run again; `view`: what the page keeps, here whether the row is open
 * @returns {{parts: HTMLElement[], show(label_kind: string | null): void}} `parts`: two parts of the table, always the same ones
 */
export function missingLabels(ctx, { signal, state, api = new LabelReviewApi(ctx.client.base || ''), pollMs = POLL_MS, view = {} }) {
  const head = h('thead', { hidden: true }, h('tr', null, h('th', null, 'Missing'), h('th', { class: 'r' }, 'found'), h('th'), h('th', { class: 'r' }, 'sequences')));
  const found = h('td', { class: 'r', role: 'status' }), sequences = h('td', { class: 'r' }), name = h('td'), line = h('tr', { title: WHY, 'data-rule': 'several_models' }, name, found, h('td'), sequences);
  const text = h('div'), actions = h('div', { class: 'gq-cases' }), more = h('tr', { class: 'gq-more' }, h('td', { colspan: '4' }, text, actions)), body = h('tbody', { hidden: true }, line, more);
  /** @type {any} the last answer of `summary` */ let now = null;
  /** @type {any} a matching that runs or failed */ let job = null;
  let kind = /** @type {string | null} */ (null), problem = '', turn = 0;

  const button = (/** @type {string} */ label, /** @type {() => void} */ fn, first = false, title = '') => h('button', { type: 'button', class: `btn${first ? ' btn-primary' : ''}`, ...(title ? { title } : {}), onclick: fn }, label);
  const p = (/** @type {string} */ t, dim = true) => h('p', dim ? { class: 'cg-dim' } : null, t);
  const again = () => [...(now.not_chosen || []).map((/** @type {any} */ m) => p(leftOutText(m))), ...now.match_again.map((/** @type {any} */ m) => h('div', { class: 'gq-again' }, p(matchText(m)), job?.state === 'running' ? '' : h('button', { type: 'button', class: 'btn btn-sm', title: 'No GPU needed', onclick: () => { void match(m.run_id); } }, 'Match again')))];

  function toggle() { view.missing = !view.missing; draw(); line.focus({ preventScroll: true }); }

  function draw() {
    if (!now) return;
    const open = !!view.missing, s = now.state, r = s === 'ready' ? resultOf(now, kind) : null, can = !!r && r.fired > 0, opened = !can || open;
    name.textContent = `${can ? `${open ? '▾' : '▸'} ` : ''}Several models see it, no label`;
    line.className = can ? 'go' : '';
    for (const [k, v] of Object.entries({ tabindex: '0', role: 'button', 'aria-expanded': String(open) })) if (can) line.setAttribute(k, v); else line.removeAttribute(k);
    line.onclick = can ? toggle : null;
    line.onkeydown = can ? (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); toggle(); } } : null;
    const state_ = problem ? 'not known' : r ? r.word : s === 'calculating' ? `searching … ${Math.round(now.seconds)} s` : s === 'failed' ? 'failed' : 'not searched';
    if (found.textContent !== state_) found.textContent = state_;
    sequences.textContent = r && r.fired ? `${r.fired_recordings.toLocaleString('en-US')} of ${r.recordings_checked.toLocaleString('en-US')}` : '';
    more.hidden = !opened;
    if (!opened) return;
    /** @type {(Node | string)[]} */ let says = [], does = [];
    const note = job ? [h('div', { class: 'gq-again', role: 'status' }, ...(job.state === 'running' ? runningMatch(state, job) : [p(job.message, false)]))] : [];
    if (problem) { says = [h('p', { role: 'alert' }, problem)]; does = [button('Try again', () => { void look(); }, true)]; }
    else if (s === 'needs_two_models') {
      says = [p(`Needs the results of two models with different configs. ${now.models.length ? `Here now: ${modelsText(now.models)}.` : now.match_again.length || now.not_chosen?.length ? '' : 'This folder has no model results.'}${now.match_again.length ? '' : ' Run another model, or take over an earlier run.'}`, false), ...again(), ...note];
      does = now.match_again.length ? [] : [button('Open Run Control', () => ctx.navigate('launcher'), true)];
    } else if (s === 'not_calculated') {
      says = [p(`Compares ${modelsText(now.models)} with the labels.`, false), p('The first search can take long, and other numbers wait while it runs. You can leave this page meanwhile.'), ...again(), ...note];
      does = [button('Find them', () => { void send('start'); }, true)];
    } else if (s === 'calculating') {
      says = [p(`Comparing ${modelsText(now.models)} with the labels. Other numbers wait until this is done; you can leave this page.`, false)];
      does = [button('Cancel', () => { void send('cancel'); })];
    } else if (s === 'failed') {
      says = [h('p', { role: 'alert' }, now.message)];
      does = [button('Try again', () => { void send('start'); }, true)];
    } else if (r) {
      says = [p(r.says, false), ...(r.fired ? [p(WHY)] : []), ...searchedText(now.about, r).map((t) => p(t)), ...again(), ...note];
      if (r.rule) says.splice(1, 0, h('div', { class: 'gq-judge' }, ...reviewState(ctx, SOURCE, r.rule)));
    }
    // the focus of the keyboard stays on the same action while the seconds count
    const same = actions.dataset.of === `${s}|${problem}` && does.length > 0 && actions.childElementCount === does.length;
    text.replaceChildren(...says);
    if (!same) actions.replaceChildren(...does);
    actions.dataset.of = `${s}|${problem}`;
  }

  /** @param {any} got */
  function take(got) { now = got; problem = ''; head.hidden = false; body.hidden = false; draw(); }

  /** Ask for the state, and again while the search runs. Never starts it. */
  async function look() {
    const my = ++turn;
    for (;;) {
      try {
        const got = await api.ask('summary', { source: SOURCE }, signal);
        if (my !== turn || signal.aborted) return;
        take(got);
      } catch (err) {
        if (my !== turn || signal.aborted || isAbortError(err) || /** @type {any} */ (err).status === 404) return;          // 404: switched off, the page is as without it
        now ||= { state: '', models: [], match_again: [] };
        head.hidden = false; body.hidden = false;
        problem = `The state of the search cannot be read: ${/** @type {any} */ (err).message || err}`;
        draw();
        return;
      }
      if (now.state !== 'calculating') return;
      await new Promise((done) => setTimeout(done, pollMs));
      if (my !== turn || signal.aborted) return;
    }
  }

  /** @param {'start' | 'cancel'} what */
  async function send(what) {
    turn++;          // an answer that was asked for before this is old
    try { await api.ask(what, { source: SOURCE }, signal); } catch (err) {
      if (signal.aborted || isAbortError(err)) return;
      problem = `${what === 'start' ? 'Not started' : 'Not stopped'}: ${/** @type {any} */ (err).message || err}`;
      draw();
      return;
    }
    await look();
  }

  /** @param {string} run_id */
  async function match(run_id) {
    try {
      const end = await followMatch(state, await state.post('metrics/match', { run_id }, signal), (j) => { job = j; draw(); }, signal);
      if (!end) return;
      if (end.state === 'done') job = null;
    } catch (err) {
      if (signal.aborted || isAbortError(err)) return;
      job = { state: 'failed', message: `Not matched: ${/** @type {any} */ (err).message || err}` };
    }
    await look();
  }

  void look();
  return { parts: [head, body], show(label_kind) { kind = label_kind; draw(); } };
}
