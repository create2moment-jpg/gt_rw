// @ts-check
/**
 * Scenarios: how well do up to four models follow the objects of one driving situation (POST metrics/scenarios, command `sensor_state scenarios`)? This file asks and keeps what was
 * chosen; fields: scenarios_form.js, words and numbers: scenarios_logic.js, the answer: scenarios_answer.js and scenarios_chart.js, the cases: scenarios_cases.js.
 * A calculation can take a minute or two, so it starts on "Show" only; coming back to the page asks the same question again, which the server still knows.
 * Design: docs/improvement_plans/topics/designs/SC-1_scenarios.md. Tests: tests/frontend/test_scenarios.js.
 */
import { h, clear, isAbortError } from '../../core/util.js';
import { loading, segmented, selectEl, toast } from '../../components/ui.js';
import { labelSets, modelOfSet } from './identity.js';
import { importCommand, refusal, runLabel } from './metrics_logic.js';
import { LETTERS, MAX_MODELS } from './metrics_many_logic.js';
import { followMatch, runningMatch } from './metrics_match.js';
import { injectMetricsStyles } from './metrics_style.js';
import { playModel } from './play_model.js';
import { CatalogueApi } from './result_layers_picker.js';
import { applyToLauncher as openFactsForm } from './scene_facts_logic.js';
import { SensorStateApi } from './sensor_state_api.js';
import { setupForm } from './sensor_state_setup.js';
import { injectSensorStateStyles } from './sensor_state_style.js';
import { openCohorts } from '../scorecard_go.js';
import { answerCards } from './scenarios_answer.js';
import { createCases } from './scenarios_cases.js';
import { colourOf } from './scenarios_chart.js';
import { createScenarioForm } from './scenarios_form.js';
import { fieldsOf, problems, requestOf, situationText } from './scenarios_logic.js';
import { injectScenariosStyles } from './scenarios_style.js';

const BUSY_MS = 2000, GUIDE = 'features/scenarios.md';
const LIMITS = ['Compare the models within a band, not the bands with each other: much turning also means junctions, low speed and crossing traffic.',
  'Everything is measured against the label. When all models are late by the same amount, look at the labels first.',
  'Labels are about half a second apart and their speed covers about one second: a sudden turn or stop is smoothed. A hole of two frames here is about one second; the tracker in the car sees more frames.',
  'Our turn rate is that of the frame, not that of the seconds the model remembers.',
  'Lane and direction are estimates from the path we drove. For vehicles that bend, the heading says little.'];

/**
 * @param {HTMLElement} root @param {import('../registry.js').AppContext} ctx
 * @param {{api?: any, models?: any, play?: typeof playModel, busyMs?: number}} [o] for tests
 * @returns {{unmount(): void}}
 */
export function mount(root, ctx, o = {}) {
  injectMetricsStyles();
  injectSensorStateStyles();
  injectScenariosStyles();
  const base = ctx.client.base || '', api = o.api || new SensorStateApi(base), play = o.play || playModel, life = new AbortController(), me = `scenarios_${Math.random().toString(36).slice(2, 10)}`;
  const tab = ctx.tabState('scenarios');
  /** What was chosen; it survives a change of tab. @type {{situation: string, fields: import('./scenarios_logic.js').Fields, at: string, runs: string[], kind: string, measure: string, details: Record<string, boolean>, asked: string}} */
  const st = (tab.st ||= { situation: 'oncoming', fields: fieldsOf('oncoming'), at: 'own', runs: [], kind: '', measure: 'found', details: {}, asked: '' });

  /** @type {any} */ let status = null;
  /** @type {any[]} the match sets of the store */ let sets = [];
  /** @type {any[]} runs without one */ let waiting = [];
  /** @type {any} names and colours of the player */ let catalogue = null;
  /** @type {string[]} */ let kinds = [];
  /** @type {{out: any, key: string, request: any, title: string, models: import('./scenarios_chart.js').Model[]} | null} the answer on screen */ let last = null;
  /** @type {AbortController | null} the question on its way */ let ctl = null;

  const page = h('div', { class: 'sc' });
  root.append(h('div', { class: 'tab' }, h('div', { class: 'tab-scroll' }, page)));
  const title = () => [h('div', { class: 'ov-title' }, h('h2', null, 'Scenarios')), h('p', { class: 'sc-intro' }, 'How well do the models follow the objects of one driving situation? What a tracker behind the model gets comes first: is the object there in every frame, and in the right place.')];
  const jobHost = h('div', { role: 'status' }), modelRow = h('div', { class: 'sc-models' }), goRow = h('div', { class: 'sc-go' }), progress = h('div', { class: 'mx-prog' }), refused = h('div', null), answer = h('div', { class: 'sc-out' });
  const form = createScenarioForm({ st, changed, show: () => { void show(); } });
  const cases = createCases({ ask: async (c, signal) => (await post({ .../** @type {any} */ (last).request, case: c }, `${me}_cases`, signal)).answer, play: openCase, closed: () => drawAnswer(), cancel: () => cancel(`${me}_cases`) });

  // ---------------------------------------------------------------- what is there
  async function start() {
    clear(page).append(...title(), loading('Looking at the results …'));
    if (ctx.client.mode !== 'api') { note('This page needs the workbench server', 'The numbers are calculated there. This page runs without it.'); return; }
    try {
      status = await api.status(life.signal);
      if (!status.enabled || !status.store || status.store.state !== 'ok') { needSetup(); return; }
      const models = o.models || new CatalogueApi(base, (/** @type {any} */ u, /** @type {any} */ x) => fetch(u, { ...x, signal: life.signal }));
      const [have, values, cat, job] = await Promise.all([api.get('metrics', undefined, life.signal), api.get('values', { column: 'label_kind' }, life.signal).catch(() => ({ values: [] })), models.catalogue().catch(() => null), api.get('metrics/match', undefined, life.signal)]);
      if (life.signal.aborted) return;
      if (!have.module) { note('The module that calculates is missing', have.module_message); return; }
      [sets, waiting, catalogue] = [have.match_sets, have.unmatched || [], cat];
      if (cat) labelSets(sets, cat);
      kinds = (values.values || []).map((/** @type {any} */ x) => x.value).filter((/** @type {any} */ x) => typeof x === 'string' && x);
      if (job.state === 'running') void follow(job);
    } catch (err) {
      if (!life.signal.aborted && !isAbortError(err)) note('This cannot be shown', refusal(/** @type {any} */ (err), '').message, again());
      return;
    }
    if (!sets.length) { noModel(); return; }
    st.runs = st.runs.filter((id) => sets.some((m) => m.match_set_id === id));
    if (!st.runs.length) st.runs = [sets[0].match_set_id];
    st.kind = kinds.length > 1 ? (kinds.includes(st.kind) ? st.kind : kinds[0]) : '';
    form.draw();
    clear(page).append(...title(), jobHost, h('section', { class: 'ov-card sc-form', 'aria-label': 'The situation and the models' }, form.el, modelRow, goRow), progress, refused, answer, cases.el,
      h('details', { class: 'ov-card sc-read' }, h('summary', null, 'How to read this'), h('ul', null, LIMITS.map((t) => h('li', null, t))),
        h('button', { type: 'button', class: 'mx-link', style: 'margin-top:8px', onclick: () => { ctx.store.set({ doc: GUIDE }); ctx.navigate('docs'); } }, 'Guide with three worked examples')));
    drawModels();
    changed();
    if (st.asked && st.asked === key()) void show();                  // the page was left: the same question, which the server still knows
    else hint();
  }

  const again = () => h('button', { type: 'button', class: 'btn', onclick: () => { void start(); } }, 'Try again');
  /** @param {string} head @param {string} text @param {...any} more */
  const note = (head, text, ...more) => { clear(page).append(...title(), jobHost, h('section', { class: 'ov-card', role: 'note' }, h('h3', null, head), h('p', null, text), h('div', { class: 'sc-go', style: 'margin-top:10px' }, more))); };
  const hint = () => { clear(answer).append(h('p', { class: 'sc-dim' }, 'Press Show. With many sequences the first answer takes a minute or two; the same question again is there at once.')); };
  const matchButton = (/** @type {any} */ r, main = false) => h('button', { type: 'button', class: main ? 'btn btn-primary' : 'btn btn-sm', onclick: () => { void match({ run_id: r.run_id }); } }, `Match ${r.run_name}`);

  function needSetup() {
    clear(page).append(...title(), h('section', { class: 'ov-card' }, h('p', null, 'This needs a results store with a model in it. ', status.enabled ? (status.store && status.store.message) || '' : 'Sensor state is switched off.'),
      setupForm({ status, api, buildFacts: (known) => { openFactsForm(ctx.tabState('launcher'), known); ctx.navigate('launcher'); }, close: null, saved: () => { ctx.bus.emit('reload-data'); void start(); } })));
  }
  function noModel() {
    if (waiting.length) note('No model is matched with the labels yet', 'Matching compares every box with the labelled objects. It needs no GPU, adds to the store and changes nothing in it.', waiting.map((r) => matchButton(r, true)));
    else note('No model in this results store yet', `Run a model in Run Control (Evaluate overnight), or import saved boxes: ${importCommand(status.settings)}`, h('button', { type: 'button', class: 'btn btn-primary', onclick: () => ctx.navigate('launcher') }, 'Open Run Control'), again());
  }

  // ---------------------------------------------------------------- the models
  const setOf = (/** @type {string} */ id) => sets.find((m) => m.match_set_id === id) || {};
  /** The colour a model has in the player, whatever its place here. @param {string} id @returns {import('./scenarios_chart.js').Model} */
  const modelOf = (id) => { const m = setOf(id), known = modelOfSet(catalogue, m); return { name: runLabel(m, sets), slot: known && typeof known.slot === 'number' ? known.slot : Math.max(0, sets.indexOf(m)) }; };

  function drawModels() {
    const free = sets.filter((m) => !st.runs.includes(m.match_set_id));
    const put = (/** @type {string[]} */ ids) => { st.runs = ids; drawModels(); changed(); };
    clear(modelRow).append(...st.runs.map((id, i) => h('span', { class: 'sc-model' }, h('i', { class: 'sc-key', style: colourOf(modelOf(id).slot), 'aria-hidden': 'true' }), h('b', null, LETTERS[i]),
      selectEl(sets.filter((m) => m.match_set_id === id || !st.runs.includes(m.match_set_id)).map((m) => ({ value: m.match_set_id, label: runLabel(m, sets) })), id, (v) => put(st.runs.map((x, n) => (n === i ? v : x))), { 'aria-label': `Model ${LETTERS[i]}`, title: modelOf(id).name }),
      st.runs.length > 1 ? h('button', { type: 'button', class: 'btn btn-sm', 'aria-label': `Remove model ${LETTERS[i]}`, title: 'Remove', onclick: () => put(st.runs.filter((x) => x !== id)) }, '×') : '')),
    free.length && st.runs.length < MAX_MODELS ? h('button', { type: 'button', class: 'btn btn-sm', onclick: () => put([...st.runs, free[0].match_set_id]) }, '+ Model') : '',
    kinds.length > 1 ? segmented(kinds.map((k) => ({ value: k, label: `${k === 'auto' ? 'automatic' : k} labels` })), st.kind, (v) => { st.kind = v; drawModels(); changed(); }, 'Kind of labels') : '',
    waiting.length ? h('details', { class: 'sc-more' }, h('summary', null, `${waiting.length} not matched yet`), h('div', { class: 'sc-go' }, waiting.map((r) => matchButton(r)))) : '');
  }

  // ---------------------------------------------------------------- ask
  const key = () => JSON.stringify(requestOf(st.fields, st));
  const old = () => !last || last.key !== key();

  /** After every edit: what is on screen may not fit the fields any more. */
  function changed() {
    const busy = !!ctl, wrong = Object.keys(problems(st.fields)).length > 0;
    clear(goRow).append(busy ? h('button', { type: 'button', class: 'btn', onclick: stop }, 'Stop') : h('button', { type: 'button', class: 'btn btn-primary', disabled: wrong, onclick: () => { void show(); } }, 'Show'),
      h('span', { class: 'sc-dim', role: 'status' }, busy ? 'Calculating …' : wrong ? 'One field cannot be read.' : last && old() ? 'Changed. The numbers below belong to the earlier question; press Show.' : ''));
    progress.classList.toggle('on', busy);
    if (last) drawAnswer();
  }

  /** One question; while another page calculates it waits. @param {any} request @param {string} client @param {AbortSignal} signal */
  async function post(request, client, signal) {
    for (;;) {
      try { return await api.post('metrics/scenarios', { ...request, client }, signal); } catch (err) {
        if (signal.aborted || isAbortError(err) || /** @type {any} */ (err).code !== 'busy') throw err;
        const say = goRow.querySelector('[role=status]');
        if (say && ctl) say.textContent = 'Waiting: another page is calculating …';
        await new Promise((done) => setTimeout(done, o.busyMs || BUSY_MS));
        if (signal.aborted) throw err;
      }
    }
  }
  const cancel = (/** @type {string} */ client) => { void api.post('metrics/cancel', { client }).catch(() => {}); };
  function stop() { if (ctl) ctl.abort(); ctl = null; cancel(me); changed(); }

  async function show() {
    if (Object.keys(problems(st.fields)).length) { /** @type {HTMLElement | null} */ (form.el.querySelector('[aria-invalid=true]'))?.focus(); return; }
    if (ctl) { ctl.abort(); cancel(me); }
    const mine = (ctl = new AbortController()), request = requestOf(st.fields, st), asked = JSON.stringify(request), text = situationText(st.fields), models = st.runs.map(modelOf);
    clear(refused);
    cases.close();
    if (!last) clear(answer);
    changed();
    try {
      const out = await post(request, me, mine.signal);
      if (mine.signal.aborted) return;
      last = { out, key: asked, request, title: text, models };
      st.asked = asked;
    } catch (err) {
      if (mine.signal.aborted || isAbortError(err)) return;
      st.asked = '';
      drawRefusal(/** @type {any} */ (err), models);
    } finally {
      if (ctl === mine) { ctl = null; if (!life.signal.aborted) changed(); }
    }
  }

  /** @param {any} err @param {import('./scenarios_chart.js').Model[]} models */
  function drawRefusal(err, models) {
    if (err.code === 'cancelled') return;
    const r = refusal(err, st.fields.sql, models.map((m, i) => `${LETTERS[i]} (${m.name})`)), match_ = (err.code === 'distance_missing' && err.details && err.details.match) || [];
    const steps = match_.length ? match_.map((/** @type {any} */ m) => h('button', { type: 'button', class: 'btn btn-primary', onclick: () => { const { index, ...what } = m; void match(what); } }, `Match ${LETTERS[m.index]} (${models[m.index].name}) again`))
      : r.steps.map((s) => (s.do === 'match' ? h('button', { type: 'button', class: 'btn btn-primary', onclick: () => { void match(s.value); } }, s.label)
        : s.do === 'text' ? h('button', { type: 'button', class: 'btn btn-primary', title: 'Changes the condition in SQL and calculates', onclick: () => { st.fields.sql = s.value; form.draw(); void show(); } }, s.label)
        : s.do === 'run' ? h('button', { type: 'button', class: 'btn', onclick: () => { void show(); } }, s.label) : s.do === 'settings' ? h('button', { type: 'button', class: 'btn', onclick: () => ctx.navigate('settings') }, s.label) : ''));
    clear(refused).append(h('section', { class: 'ov-card', role: 'alert' }, h('p', null, r.message), steps.some((/** @type {any} */ s) => s) ? h('div', { class: 'sc-go', style: 'margin-top:10px' }, steps) : ''));
  }

  function drawAnswer() {
    if (!last) return;
    const { out, models } = last, stale = old() || !!ctl, at = document.activeElement, on = at instanceof HTMLElement && answer.contains(at) ? Object.entries(at.dataset)[0] : null;
    answer.classList.toggle('mx-old', stale);
    clear(answer).append(...answerCards(out, last.title, models, st, { asked: cases.asked(), cases: stale ? null : (run, band) => { const now = /** @type {any} */ (last); void cases.show({ run, band }, now.out.answer, now.models); drawAnswer(); },
      first: stale ? null : (run) => { st.runs = [st.runs[run], ...st.runs.filter((_, i) => i !== run)]; drawModels(); void show(); },
      range: (run) => openCohorts(ctx, { a: /** @type {any} */ (last).request.runs[run], mode: 'query' }), redraw: (measure) => { drawAnswer(); if (measure) answer.querySelector('[data-bands]')?.scrollIntoView({ block: 'nearest' }); } }));
    if (on) /** @type {HTMLElement | null} */ (answer.querySelector(`[data-${on[0]}="${on[1]}"]`))?.focus({ preventScroll: true });        // drawn again: the keyboard stays where it was
  }

  /** The player at the frame of a case, with all these models. @param {any} e @param {number} run */
  async function openCase(e, run) {
    const now = /** @type {any} */ (last), ids = now.request.runs;
    try {
      await play(ctx, ids[run], { title: now.models[run].name, recording: e.recording_key, frame: e.frame_index, object: e.object_key, beside: ids.filter((/** @type {string} */ id) => id !== ids[run]) });
    } catch (err) { toast(`Cannot open it in the player: ${/** @type {any} */ (err).message || err}`, 'error'); }
  }

  // ---------------------------------------------------------------- match again
  /** @param {any} what */
  async function match(what) {
    try { await follow(await api.post('metrics/match', what)); } catch (err) { if (!life.signal.aborted) toast(refusal(/** @type {any} */ (err), '').message, 'error'); }
  }
  /** Until it ends; then its match set takes the place of the one of the same run. @param {any} first */
  async function follow(first) {
    const end = await followMatch(api, first, (j) => { clear(jobHost).append(j.state === 'running' ? h('section', { class: 'ov-card sc-go' }, runningMatch(api, j)) : ''); }, life.signal);
    if (!end) return;
    if (end.state !== 'done') { clear(jobHost).append(h('section', { class: 'ov-card' }, end.message || 'The matching was stopped.')); return; }
    toast(end.note ? `Matched, with a note: ${end.note}` : 'Matched.', end.note ? 'warn' : 'info');
    const before = sets, next = await api.get('metrics', undefined, life.signal).catch(() => null), made = next && next.match_sets.find((/** @type {any} */ m) => m.match_set_id === end.match_set_id);
    if (life.signal.aborted) return;
    const again_ = refused.childElementCount > 0;
    if (made) st.runs = st.runs.map((id) => ((before.find((m) => m.match_set_id === id) || {}).run_id === made.run_id ? made.match_set_id : id));
    clear(refused);
    await start();
    if (again_ && !life.signal.aborted && !ctl) void show();            // it was the answer to a refused question
  }

  void start();
  return { unmount() { const busy = !!ctl; life.abort(); if (ctl) ctl.abort(); if (busy) cancel(me); cases.destroy(); } };
}
