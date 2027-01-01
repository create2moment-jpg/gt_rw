// @ts-check
/**
 * Scorecard, the page: nothing yet, scene facts without a model, or the identity of a model (and of a second one to compare with) and what to
 * do next. Every button lands on the page that does it. Rules and sentences: scorecard_logic.js.
 */
import { h, clear } from '../core/util.js';
import { badge } from '../components/ui.js';
import { factsLine, notReady, notReadyLine } from './scorecard_logic.js';
import { applyToLauncher as openFactsForm, formSplit } from './ext/scene_facts_logic.js';
import { modelFolders } from './ext/overnight_logic.js';
import { openPaths } from './settings_paths_logic.js';
import { openCommand } from './ext/open_command.js';
import { showRecording } from './ext/scene_facts_open.js';
import { identityText, modelName } from './ext/identity.js';
import { openCohorts, openWorstSequence, playAll } from './scorecard_go.js';
import { createNumbers } from './scorecard_numbers.js';
import { openCompareNights } from './ext/compare_nights.js';
import { chosenModels, hiddenLine } from './ext/compare_nights_logic.js';
import { createGroupTable } from './ext/compare_group.js';
import { createTurningCard } from './ext/turning_card.js';
import { createReportButton } from './ext/metrics_report.js';
import { SensorStateApi } from './ext/sensor_state_api.js';

/** @typedef {import('./registry.js').AppContext} AppContext */
/** @typedef {import('./scorecard_logic.js').ScorecardState} ScorecardState */

/** @param {string} text @param {() => void} go @param {boolean} [primary] */
export const button = (text, go, primary = false) => h('button', { class: `btn${primary ? ' btn-primary' : ''}`, type: 'button', onclick: go }, text);

/** A button whose work takes a while: it says so and cannot be clicked twice. @param {string} text @param {string} busy @param {() => Promise<any>} go @param {boolean} [primary] */
export function slowButton(text, busy, go, primary = false) {
  const el = /** @type {HTMLButtonElement} */ (button(text, async () => {
    el.disabled = true;
    el.textContent = busy;
    try { await go(); } finally { el.disabled = false; el.textContent = text; }
  }, primary));
  return el;
}

/** Why the results store is not shown, with the way to repair it. @param {AppContext} ctx @param {import('./scorecard_logic.js').Problem} problem @param {() => void} reload */
export function problemBox(ctx, problem, reload) {
  return h('div', { class: 'ov-problem', role: 'alert' }, h('span', null, problem.message),
    problem.action === 'folder' ? button('Check its folder', () => openPaths(ctx)) : null, button('Try again', reload));
}

/** The form of "a model over the whole dataset" with the folders of the facts that are shown. @param {AppContext} ctx @param {any} settings @param {any} facts */
function runModel(ctx, settings, facts) {
  /** @type {Record<string, string>} */ const values = {};
  const put = (/** @type {string} */ k, /** @type {string | undefined} */ v) => { if (v) values[k] = v; };
  if (settings.store_folder) Object.assign(values, modelFolders(settings.store_folder));
  put('NIGHT_DATA', settings.dataset_folder);
  put('NIGHT_SPLIT', formSplit(settings.split || ''));
  put('NIGHT_DATASET_NAME', facts && facts.dataset_name);
  openCommand(ctx, 'overnight', values);
}

/**
 * @param {HTMLElement} host
 * @param {{ctx: AppContext, view: ScorecardState, input: any, choose: (patch: Record<string, any>) => void, reload: () => void}} o
 * @returns {{unmount(): void}}
 */
export function drawStore(host, o) {
  const { ctx, view, input } = o;
  const catalogue = input.catalogue, settings = (input.status && input.status.settings) || {};
  const page = h('div', { class: 'ov-page' });
  host.append(page);
  if (view.problem) page.append(problemBox(ctx, view.problem, o.reload));
  if (view.state === 'nothing') { nothing(ctx, page, settings, !!view.problem); return { unmount() {} }; }
  const all = catalogue.models, facts = catalogue.store.facts;
  const nameOf = (/** @type {import('./ext/result_layers_picker.js').Model} */ m) => modelName(m, all);
  const late = () => notReady(catalogue).map((m) => h('div', { class: 'ov-late' }, h('span', null, notReadyLine(m, nameOf(m))), button('Prepare now', () => ctx.navigate('storage'))));
  if (view.state === 'facts') {
    page.append(h('section', { class: 'ov-card' }, h('p', { class: 'ov-lead' }, factsLine(catalogue)),
      facts.complete === false ? h('p', { class: 'ov-warn' }, 'Not complete: some sequences were left out') : null,
      h('p', null, all.length ? 'No model is ready to show yet.' : 'No model has been evaluated on them yet.'),
      h('div', { class: 'ov-actions' }, button('Run a model over the dataset', () => runModel(ctx, settings, facts), true),
        button('Look at the scenes', () => { showRecording(ctx); }), button('Add results from a folder', () => ctx.navigate('storage')))), ...late());
    return { unmount() {} };
  }
  return models(o, page, nameOf, late);
}

/** @param {AppContext} ctx @param {HTMLElement} page @param {any} settings @param {boolean} broken the store is there but cannot be shown */
function nothing(ctx, page, settings, broken) {
  const line = (/** @type {string} */ text, /** @type {HTMLElement} */ action) => h('div', { class: 'ov-line' }, h('span', null, text), action);
  page.append(h('section', { class: 'ov-card ov-nothing' }, broken ? null : h('h3', null, 'Nothing to show yet'),
    line('Scene facts are the labelled objects of your sequences. They are computed once.', button('Build scene facts', () => {
      openFactsForm(ctx.tabState('launcher'), { store: settings.store_folder, data: settings.dataset_folder, split: settings.split });
      ctx.navigate('launcher');
    }, true)),
    line('A results store exists already?', button('Choose its folder', () => openPaths(ctx))),
    line('Only a look inside a model on a few sequences?', button('Evaluate a checkpoint', () => openCommand(ctx, 'eval_capture')))));
}

/**
 * One model or a comparison: who (identity), then what to do next.
 * @param {Parameters<typeof drawStore>[1]} o @param {HTMLElement} page @param {(m: any) => string} nameOf @param {() => HTMLElement[]} late
 */
function models(o, page, nameOf, late) {
  const { ctx, view, input } = o, catalogue = input.catalogue, all = catalogue.models;
  const a = /** @type {any} */ (view.models.find((m) => m.id === view.a)), b = /** @type {any} */ (view.models.find((m) => m.id === view.b)) || null;
  const data = (/** @type {any} */ m) => ({ dataset_name: catalogue.store.facts.dataset_name, version: catalogue.dataset_version, sequences: m.n_recordings });
  // the matching rule is that of the numbers once they are there; until then the one the model was matched with
  const who = (/** @type {any} */ m, /** @type {any} */ op = { distance_m: 2, score_limit: m.release_limit }) => identityText(m, data(m), op, all);
  const synthetic = (/** @type {any} */ m) => (m.synthetic ? badge('Synthetic boxes', 'warn', 'Made from the labels with known noise, not by a model') : null);

  const pick = (/** @type {string} */ label, /** @type {string} */ value, /** @type {HTMLElement[]} */ options, /** @type {(v: string) => void} */ set) => {
    const select = /** @type {HTMLSelectElement} */ (h('select', { class: 'select', 'aria-label': label, onchange: () => set(select.value) }, options));
    select.value = value;
    return { select, el: h('label', { class: 'ov-field' }, label, select) };
  };
  const option = (/** @type {any} */ m) => h('option', { value: m.id }, nameOf(m));
  const first = pick('Model', a.id, view.models.map(option), (v) => o.choose({ a: v }));
  const second = view.models.length > 1 || view.other.length ? pick('compared with', b ? b.id : '',
    [h('option', { value: '' }, 'none'), ...view.models.filter((m) => m.id !== a.id).map(option),
      ...view.other.map((m) => h('option', { value: m.id, disabled: true }, `${nameOf(m)} (other data version)`))], (v) => o.choose({ b: v || null })) : null;

  const identity = h('p', { class: 'ov-identity' }, who(a), ' ', synthetic(a));
  const identityB = b ? h('p', { class: 'ov-identity' }, 'compared with ', who(b), ' ', synthetic(b)) : null;
  const next = h('div', { class: 'ov-actions' });
  let kind = '';
  // two models: the one "compared with" is the reference and stands first (A), the selected one second (B)
  const runs = b ? [b, a] : [a];
  const numbers = createNumbers({ ctx, model: a.id, reference: b ? b.id : null, kind: ctx.tabState('scorecard').kind || '', running: !!view.running,
    synthetic: runs.filter((m) => m.synthetic).map(nameOf), names: runs.map(nameOf),
    rematched: (old, made) => { Object.assign(ctx.tabState('scorecard'), old === a.id ? { a: made, b: b ? b.id : null } : { a: a.id, b: made }); o.reload(); }, setKind: (k) => o.choose({ kind: k }),
    shown: (op, k) => {
      kind = k;
      const rule = { kind: k, distance_m: op.distance_m, score_limit: op.score_limit, any_class: op.any_class };
      identity.replaceChildren(who(a, rule), ' ', synthetic(a) || '');
      if (identityB && b) identityB.replaceChildren('compared with ', who(b, rule), ' ', synthetic(b) || '');
    } });
  page.append(h('div', { class: 'ov-pick' }, first.el, second ? second.el : null), identity, ...(identityB ? [identityB] : []), ...late(), numbers.el, next);
  const sets = runs.map((m) => ({ match_set_id: m.id, run_name: nameOf(m) }));
  const report = createReportButton({ api: new SensorStateApi(ctx.client.base || ''), st: { a: runs[0].id, b: b ? a.id : '', set: '' }, sets: () => sets, me: `scorecard_report_${Math.random().toString(36).slice(2, 10)}` });
  report.el.classList.add('ov-report');
  const n = a.n_recordings;
  // the models that were chosen together ("Compare nights"); two of them are what the page shows anyway
  const settings = /** @type {any} */ ((o.input.status && o.input.status.settings) || {});
  const chosen = chosenModels(/** @type {any[]} */ (view.models), ctx.tabState('scorecard').group, String(settings.results_folder || '')).map((m) => String(m.id));
  const group = b && chosen.length > 2 && chosen.includes(a.id) && chosen.includes(b.id) ? createGroupTable({ base: ctx.client.base || '', reference: b.id, selected: a.id, kind: ctx.tabState('scorecard').kind || '', waiting: !!view.running,
    models: chosen.map((/** @type {string} */ id) => ({ id, name: nameOf(/** @type {any} */ (view.models.find((m) => m.id === id))) })), choose: (id) => o.choose({ a: id }) }) : null;
  if (group) page.insertBefore(group.el, numbers.el);          // all of them first, then the chosen pair in detail
  const hidden = hiddenLine(all, ctx.tabState('scorecard').group);
  if (hidden) page.insertBefore(h('p', { class: 'cn-dim' }, hidden), numbers.el);
  const turning = createTurningCard({ base: ctx.client.base || '', kind: ctx.tabState('scorecard').kind || '',
    play: (id, recording) => playAll(ctx, id, nameOf(/** @type {any} */ (view.models.find((m) => m.id === id))), [], recording),
    models: (group ? chosen : runs.map((m) => m.id)).map((/** @type {string} */ id) => ({ id, name: nameOf(/** @type {any} */ (view.models.find((m) => m.id === id))) })) });
  page.append(turning.el);
  const beside = b ? [...new Set([b.id, ...(group ? chosen : [])])].filter((id) => id !== a.id) : [];
  const together = () => slowButton(`▶ Play ${beside.length + 1} models together`, 'Opening the player …', () => playAll(ctx, a.id, [a, ...beside.map((id) => view.models.find((m) => m.id === id))].map((m) => nameOf(/** @type {any} */ (m))).join(' + '), beside));
  const nights = button('Compare nights …', () => { openCompareNights(ctx, { done: o.reload }); });
  nights.title = 'Tick two or more nights and see them here together';
  const play = (/** @type {boolean} */ primary) => slowButton(typeof n === 'number' && n > 1 ? `▶ Play all ${n.toLocaleString('en-US')} sequences` : '▶ Play', 'Opening the player …', () => playAll(ctx, a.id, nameOf(a)), primary);
  const worst = slowButton('Start at the worst sequence', 'Looking for it in all sequences …', () => openWorstSequence(ctx, a.id, nameOf(a), kind));
  if (b) next.append(button('Show what got worse', () => openCohorts(ctx, { a: b.id, b: a.id, mode: 'weak', kind, weakTab: 'changed' }), true), together(), report.el, play(false), worst, nights);
  else {
    next.append(play(true), nights, report.el, worst);
    if (view.state === 'many' && second) next.append(button('Compare with another model', () => second.select.focus()));
  }
  return { unmount() { numbers.unmount(); report.unmount(); turning.unmount(); if (group) group.unmount(); } };
}
