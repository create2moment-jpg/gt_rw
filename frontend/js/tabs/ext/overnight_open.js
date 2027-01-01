// @ts-check
/**
 * The buttons after a run of the night (what they are: nightNext in overnight_logic.js). "Show results" sets the results store, the dataset folder
 * and the split, then opens the weak spots of that model run in Query & Cohorts. "Report" sets the same and is the button of Query & Cohorts
 * (metrics_report.js) for that run. Every failure says why.
 */
import { h } from '../../core/util.js';
import { toast } from '../../components/ui.js';
import { SensorStateApi } from './sensor_state_api.js';
import { useSettings } from './scene_facts_logic.js';
import { createReportButton } from './metrics_report.js';
import { oneAtATime } from './scene_facts_open.js';
import { matchSetOf, nightNext } from './overnight_logic.js';
import { takeNext } from './take_run_logic.js';
import { CatalogueApi } from './result_layers_picker.js';
import { playModel } from './play_model.js';

/** @typedef {import('./overnight_logic.js').NightUse} NightUse */

const TITLES = { night: 'Starts the night with the options of this rehearsal, on all recordings', rehearse: 'Starts the rehearsal with the options of this check: a few recordings, own folders',
  use: 'Fills the form for a night with this config, checkpoint and data, and the best settings Tune found. Nothing is started', continue: 'Starts the same run again: what is finished is not repeated', match: 'Compares the boxes of this run with the scene facts of the folder. No GPU, the model does not run again' };

/**
 * @param {import('../registry.js').AppContext} ctx
 * @param {{canStart: () => {ok: boolean, why: string}, night: (run: any, mode: string, goOn: boolean) => Promise<void>, useTuning: (run: any) => Promise<void>, showLine: (text: string) => void,
 *   logText: (name: string) => Promise<string>, openFile: (name: string, path: string) => void}} host Run Control: may commands be
 * started, start the command of a run again in another mode, bring a line of the log into view, and read the end of a log
 * @param {SensorStateApi} [api]
 */
export function createNightNext(ctx, host, api = new SensorStateApi(ctx.client.base || '')) {
  const once = oneAtATime();
  const open = (/** @type {NightUse} */ use) => once(() => openResults(ctx, use, api));
  /** @type {{key: string, button: ReturnType<typeof createReportButton>} | null} */ let report = null;   // of one run: the bar is drawn again and again, its page stays
  const dropReport = () => { if (report) report.button.unmount(); report = null; };
  /** @param {any} run @param {NightUse} use */
  const reportOf = (run, use) => {
    const key = JSON.stringify([run.name, use]);
    if (!report || report.key !== key) { dropReport(); report = { key, button: nightReport(ctx, use, api) }; }
    return report.button.el;
  };
  return {
    /** The open icon of a row: several checkpoints and kept results have other run names than the options say, so its log is asked first. @param {any} run @param {NightUse} use from its options */
    openRow: (run, use) => once(async () => {
      const text = await host.logText(run.name).catch(() => '');   // no log: the name of the options; openResults says when it is not there
      const next = nightNext(run, text) || takeNext(run, text);
      if (next && 'empty' in next && next.empty) { toast('Nothing was evaluated in this run: choose it to see why', 'warn'); return; }
      await openResults(ctx, (next && next.open) || use, api);
    }),
    /** "Play" of the run menu: the same run in the Sensor Player. @param {any} run @param {NightUse} use from its options */
    playRow: (run, use) => once(async () => {
      const text = await host.logText(run.name).catch(() => '');
      const next = nightNext(run, text) || takeNext(run, text);
      if (next && 'empty' in next && next.empty) { toast('Nothing was evaluated in this run, so there is nothing to play. Its log in Run Control says why', 'warn'); return; }
      await playResults(ctx, (next && next.open) || use, api, undefined, { key: `night:${run.name}`, title: String((run.facts && run.facts.config) || use.runs[0]) });
    }),
    /** @param {any} run @param {import('./overnight_logic.js').NightNext} next @returns {HTMLElement[]} */
    actions(run, next) {
      const can = host.canStart();
      return [
        ...next.steps.flatMap(({ step, label }, i) => (step === 'results'
          ? [h('button', { type: 'button', class: 'btn btn-primary', title: 'Opens the Scorecard of this model: how good it is, where it is weak and why', onclick: () => open(/** @type {NightUse} */ (next.open)) }, label),
            reportOf(run, /** @type {NightUse} */ (next.open))]
          : h('button', { type: 'button', class: `btn ${i ? '' : 'btn-primary'}`, disabled: step !== 'use' && !can.ok, title: can.ok || step === 'use' ? TITLES[step] : can.why,
            onclick: () => once(() => step === 'use' ? host.useTuning(run) : host.night(run, step === 'continue' ? next.mode : step, step === 'continue')) }, label))),
        ...(next.hint ? [h('span', { class: 'lc-why' }, next.hint)] : []),
        ...(next.problem ? [h('button', { type: 'button', class: 'lc-more lc-problem', title: 'Show this line in the log', onclick: () => host.showLine(next.problem) }, `First problem: ${next.problem.replace(/^WARNING /, '').replace(/\. Full log: .*$/, '')}`)] : []),
        ...(evaluatorLog(run) ? [h('button', { type: 'button', class: 'lc-more', title: 'The end of the log of the part that failed, in a new tab', onclick: () => host.openFile(run.name, evaluatorLog(run)) }, 'Evaluator log')] : [])];
    },
    /** The tab closes, or another run is shown: a page being made is stopped. */
    unmount: dropReport,
  };
}

/** The copy of the log of the first part that failed (overnight.py: show_failure); '' = none. @param {any} run @returns {string} */
function evaluatorLog(run) {
  return (run.report_files || []).find((/** @type {string} */ f) => /(^|\/)evaluator_[^/]+\.txt$/.test(f)) || '';
}

const STORE_KEYS = ['enabled', 'store_folder', 'results_folder', 'dataset_folder', 'split'];

/**
 * The store of the run is set and its match set found; throws the reason when that is not possible. The store that was open before is set again
 * then: one run that cannot be shown must not leave the other pages without their results.
 * @param {NightUse} use @param {SensorStateApi} api
 */
async function findResults(use, api) {
  const before = (await api.status(new AbortController().signal).catch(() => null))?.settings;
  try {
    return await setStore(use, api);
  } catch (err) {
    const old = Object.fromEntries(STORE_KEYS.filter((k) => before && before[k] !== undefined).map((k) => [`sensor_state.${k}`, before[k]]));
    if (Object.keys(old).length) await api.saveSettings(old).catch((/** @type {any} */ e) => console.warn('the store that was open before cannot be set again', e));
    throw err;
  }
}

/** @param {NightUse} use @param {SensorStateApi} api */
async function setStore(use, api) {
  const never = new AbortController().signal;
  await api.saveSettings(useSettings(use));
  const st = await api.status(never);
  if (!st.store || st.store.state !== 'ok') throw new Error((st.store && st.store.message) || 'the store cannot be read');
  const have = await api.get('metrics', undefined, never);
  const set = matchSetOf(have.match_sets, use.runs, use.ids);
  if (!set) throw new Error(`the store ${use.store} has no matched results of the run '${use.runs.join("', '")}'${have.match_sets.length ? `, only of '${[...new Set(have.match_sets.map((/** @type {any} */ m) => m.run_name))].join("', '")}'. Open Weak spots & queries to see them` : ''}`);
  return set;
}

/** The run original.<split> may have been another dataset a moment ago. @param {import('../registry.js').AppContext} ctx */
function forgetOldData(ctx) {
  ctx.data.clearCaches();
  ctx.client.invalidate();
  ctx.bus.emit('runs-refresh', {});
}

/** The button "Report" of Query & Cohorts for the model run of this night. @param {import('../registry.js').AppContext} ctx @param {NightUse} use @param {SensorStateApi} api */
function nightReport(ctx, use, api) {
  const st = { a: '', b: '', set: '' };
  /** @type {any[]} */ let sets = [];
  return createReportButton({ api, st, sets: () => sets, me: `night_${Math.random().toString(36).slice(2, 10)}`, prepare: async () => {
    const set = await findResults(use, api);
    forgetOldData(ctx);
    sets = [set];
    st.a = set.match_set_id;
  } });
}

/**
 * @param {import('../registry.js').AppContext} ctx @param {NightUse} use @param {SensorStateApi} [api]
 * @returns {Promise<boolean>} true = the results are asked to open
 */
export async function openResults(ctx, use, api = new SensorStateApi(ctx.client.base || '')) {
  try {
    const set = await findResults(use, api);
    Object.assign(ctx.tabState('scorecard'), { a: set.match_set_id, b: null, kind: '', group: null });     // this run alone, not what was compared before
    forgetOldData(ctx);
    ctx.navigate('scorecard');
    return true;
  } catch (err) {
    toast(`Cannot show the results: ${/** @type {any} */ (err).message || err}`, 'error');
    return false;
  }
}

/**
 * The Sensor Player on the original data of this run, at the recording with most of its results, with the sensor state on and the boxes of this model run alone
 * (the player takes both from its tab state, as "Compare selected" of the results store does). Every failure says why.
 * @param {import('../registry.js').AppContext} ctx @param {NightUse} use @param {SensorStateApi} [api] @param {Pick<CatalogueApi, 'catalogue'>} [models]
 * @param {{key: string, title: string}} [name] how the top bar calls it
 * @returns {Promise<boolean>} true = the player is asked to open
 */
export async function playResults(ctx, use, api = new SensorStateApi(ctx.client.base || ''), models = new CatalogueApi(ctx.client.base || ''), name = { key: '', title: use.runs[0] }) {
  try {
    const set = await findResults(use, api);
    return await playModel(ctx, String(set.match_set_id), name, api, models);
  } catch (err) {
    ctx.tabState('player').resultLayersOpen = null;
    toast(`Cannot play the results: ${/** @type {any} */ (err).message || err}`, 'error');
    return false;
  }
}
