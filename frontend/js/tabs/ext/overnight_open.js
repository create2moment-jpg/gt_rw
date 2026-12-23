// @ts-check
/**
 * The buttons after a run of the night (what they are: nightNext in overnight_logic.js). "Show results" sets the results store, the dataset folder
 * and the split, then opens the weak spots of that model run in Query & Cohorts. Every failure says why.
 */
import { h } from '../../core/util.js';
import { toast } from '../../components/ui.js';
import { SensorStateApi } from './sensor_state_api.js';
import { useSettings } from './scene_facts_logic.js';
import { oneAtATime } from './scene_facts_open.js';
import { matchSetOf, nightNext } from './overnight_logic.js';

/** @typedef {import('./overnight_logic.js').NightUse} NightUse */

const TITLES = { night: 'Starts the night with the options of this rehearsal, on all recordings', rehearse: 'Starts the rehearsal with the options of this check: a few recordings, own folders',
  continue: 'Starts the same run again: what is finished is not repeated' };

/**
 * @param {import('../registry.js').AppContext} ctx
 * @param {{canStart: () => {ok: boolean, why: string}, night: (run: any, mode: string) => Promise<void>, showLine: (text: string) => void,
 *   logText: (name: string) => Promise<string>}} host Run Control: may commands be
 * started, start the command of a run again in another mode, bring a line of the log into view, and read the end of a log
 */
export function createNightNext(ctx, host) {
  const once = oneAtATime();
  const open = (/** @type {NightUse} */ use) => once(() => openResults(ctx, use));
  return {
    /** The open icon of a row: several checkpoints and kept results have other run names than the options say, so its log is asked first. @param {any} run @param {NightUse} use from its options */
    openRow: (run, use) => once(async () => {
      const text = await host.logText(run.name).catch(() => '');   // no log: the name of the options; openResults says when it is not there
      const next = nightNext(run, text);
      await openResults(ctx, (next && next.open) || use);
    }),
    /** @param {any} run @param {import('./overnight_logic.js').NightNext} next @returns {HTMLElement[]} */
    actions(run, next) {
      const can = host.canStart();
      return [
        ...next.steps.map(({ step, label }, i) => (step === 'results'
          ? h('button', { type: 'button', class: 'btn btn-primary', title: 'Opens the situations that cost this model the most, in Query & Cohorts', onclick: () => open(/** @type {NightUse} */ (next.open)) }, label)
          : h('button', { type: 'button', class: `btn ${i ? '' : 'btn-primary'}`, disabled: !can.ok, title: can.ok ? TITLES[step] : can.why,
            onclick: () => once(() => host.night(run, step === 'continue' ? next.mode : step)) }, label))),
        ...(next.hint ? [h('span', { class: 'lc-why' }, next.hint)] : []),
        ...(next.problem ? [h('button', { type: 'button', class: 'lc-more lc-problem', title: 'Show this line in the log', onclick: () => host.showLine(next.problem) }, `First problem: ${next.problem.replace(/^WARNING /, '')}`)] : [])];
    },
  };
}

/**
 * @param {import('../registry.js').AppContext} ctx @param {NightUse} use @param {SensorStateApi} [api]
 * @returns {Promise<boolean>} true = the results are asked to open
 */
export async function openResults(ctx, use, api = new SensorStateApi(ctx.client.base || '')) {
  const never = new AbortController().signal;
  try {
    await api.saveSettings(useSettings(use));
    const st = await api.status(never);
    if (!st.store || st.store.state !== 'ok') throw new Error((st.store && st.store.message) || 'the store cannot be read');
    const have = await api.get('metrics', undefined, never);
    const set = matchSetOf(have.match_sets, use.runs, use.ids);
    if (!set) throw new Error(`the store ${use.store} has no matched results of the run '${use.runs.join("', '")}'${have.match_sets.length ? `, only of '${[...new Set(have.match_sets.map((/** @type {any} */ m) => m.run_name))].join("', '")}'. Open Query & Cohorts to see them` : ''}`);
    const tab = ctx.tabState('cohorts');
    tab.source = 'sensor_state';
    // the weak spots of this run, not what was asked about another store
    tab.metrics = { ...(tab.metrics || {}), a: set.match_set_id, b: '', mode: 'weak', text: '', name: '', list: '', why: '', run: 'a', page: 0, score: null, kind: '', set: '' };
    ctx.data.clearCaches();          // the run original.<split> may have been another dataset a moment ago
    ctx.client.invalidate();
    ctx.bus.emit('runs-refresh', {});
    ctx.navigate('cohorts');
    return true;
  } catch (err) {
    toast(`Cannot show the results: ${/** @type {any} */ (err).message || err}`, 'error');
    return false;
  }
}
