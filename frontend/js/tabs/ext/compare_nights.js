// @ts-check
/**
 * "Compare nights": a dialog to tick two or more nights. Their results are copied into one folder (backend night_compare.py, one night after the
 * other), which is then the open results store, and the Scorecard shows them together: two in detail, all of them in one table (compare_group.js).
 *
 *     openCompareNights(ctx, { ticked: ['<run of Run Control>'], done })     done(run ids): called when they are ready (default: go to the Scorecard)
 *     addRunsToPlayer(ctx, recording)     the same dialog, and then the player draws all of them, on this recording when they all have it
 */
import { h, clear } from '../../core/util.js';
import { toast } from '../../components/ui.js';
import { LauncherApi } from './launcher_api.js';
import { SensorStateApi } from './sensor_state_api.js';
import { nightList } from './night_menu.js';
import { playModel } from './play_model.js';
import { CatalogueApi } from './result_layers_picker.js';
import { useSettings } from './scene_facts_logic.js';
import { MAX_NIGHTS, blocked, nightOfFolder, nightRows, setsOf } from './compare_nights_logic.js';

/** @typedef {import('./compare_nights_logic.js').Row} Row */
/** @typedef {Pick<LauncherApi, 'runs' | 'nights' | 'nightCompare' | 'nightTrashList'>} Nights */
/** @typedef {Pick<SensorStateApi, 'status' | 'get' | 'saveSettings'>} Store */

/**
 * @param {import('../registry.js').AppContext} ctx
 * @param {{ticked?: string[], done?: (runs: string[]) => unknown, api?: Nights, store?: Store}} [o] ticked: nights ticked at the start; none = those that are open now
 * @returns {{el: HTMLDialogElement, ready: Promise<void>}}
 */
export function openCompareNights(ctx, o = {}) {
  const api = o.api || new LauncherApi(ctx.client.base || ''), store = o.store || new SensorStateApi(ctx.client.base || '');
  /** @type {Row[]} */ let rows = [];
  /** @type {Row[]} in the order they were ticked */ let ticked = [];
  let working = false, gone = false;
  const list = h('div', { class: 'cn-list', role: 'group', 'aria-label': 'Nights' }, h('p', { class: 'cn-dim', role: 'status' }, 'Reading the nights …'));
  const say = h('span', { class: 'cn-dim cn-say', role: 'status' });
  const cancel = h('button', { class: 'btn', type: 'button', onclick: () => el.close() }, 'Cancel');
  const go = /** @type {HTMLButtonElement} */ (h('button', { class: 'btn btn-primary', type: 'button', disabled: true, onclick: () => { void compare(); } }, 'Compare'));
  const el = /** @type {HTMLDialogElement} */ (h('dialog', { class: 'st-dialog cn-dialog', 'aria-label': 'Compare nights' }, h('h3', null, 'Compare nights'),
    h('p', { class: 'cn-dim' }, `Tick 2 to ${MAX_NIGHTS}. Their results are copied into one folder, without the GPU; the nights stay as they are.`), list, h('div', { class: 'cn-foot' }, say, cancel, go)));
  el.addEventListener('close', () => { gone = true; el.remove(); });
  document.body.append(el);
  if (typeof el.showModal === 'function') el.showModal(); else el.setAttribute('open', '');

  function draw() {
    const focus = document.activeElement instanceof HTMLInputElement && list.contains(document.activeElement) ? document.activeElement.value : '';
    clear(list);
    if (!rows.length) list.append(h('p', { class: 'cn-dim' }, 'No finished night yet. Start one in Run Control.'));
    for (const row of rows) {
      const why = blocked(row, ticked), on = ticked.includes(row);
      const box = /** @type {HTMLInputElement} */ (h('input', { type: 'checkbox', value: row.name, checked: on, disabled: working || !!why,
        onchange: () => { ticked = on ? ticked.filter((x) => x !== row) : [...ticked, row]; draw(); } }));
      list.append(h('label', { class: `cn-row${why ? ' cn-off' : ''}` }, box, h('span', { class: 'cn-when' }, row.when),
        h('span', { class: 'cn-what' }, h('b', null, row.title), h('small', null, why ? `Not possible: ${why}` : row.facts))));
      if (focus === row.name) box.focus();
    }
    go.disabled = working || ticked.length < 2;
    if (!working) { go.textContent = ticked.length > 1 ? `Compare ${ticked.length} nights` : 'Compare'; say.textContent = ticked.length === 1 ? 'Tick one more' : ''; }
  }

  async function compare() {
    working = true;
    const chosen = rows.filter((r) => ticked.includes(r));        // newest first
    draw();
    try {
      /** @type {any[]} */ const copied = [];
      for (const [i, row] of chosen.entries()) {
        say.textContent = `Copying ${i + 1} of ${chosen.length}: ${row.when}. A large night takes a few minutes the first time.`;
        copied.push(await api.nightCompare(row.name));
        if (gone) return;                                         // cancelled: what was copied stays and is not copied again
      }
      const group = [...new Set(copied.flatMap((c) => c.run_ids))];
      if (group.length < 2) throw new Error('these nights hold the same results, there is nothing to compare');
      say.textContent = 'Opening …';
      const use = chosen[0].night.use;
      await store.saveSettings(useSettings({ store: copied[0].store, base: copied[0].base, data: use.data, split: use.split }));
      // a night that is not matched with the labels yet has no match set: the Scorecard names it with "Prepare now"; what cannot be read it says too
      const [a = null, b = null] = setsOf((await store.get('metrics', undefined, new AbortController().signal).catch(() => ({}))).match_sets, group);
      Object.assign(ctx.tabState('scorecard'), { a, b, kind: '', group, nights: chosen.map((r) => r.name) });
      ctx.data.clearCaches();
      ctx.client.invalidate();
      ctx.bus.emit('runs-refresh', {});
      el.close();
      el.remove();            // the browser reports the close late when the page is in the background
      if (o.done) await o.done(group); else ctx.navigate('scorecard');
    } catch (err) {
      working = false;
      if (gone) { toast(`The nights are not compared: ${/** @type {any} */ (err).message || err}`, 'error'); return; }
      draw();
      say.textContent = `Not compared: ${/** @type {any} */ (err).message || err}`;
    }
  }

  const ready = (async () => {
    try {
      const [runs, infos, trash, status] = await Promise.all([api.runs(), api.nights(), api.nightTrashList().catch(() => ({ items: [] })), store.status(new AbortController().signal).catch(() => null)]);
      rows = nightRows(nightList(runs.runs || []), infos.nights || {}, (trash.items || []).map((/** @type {any} */ x) => String(x.folder)));
      const open = nightOfFolder(rows, infos.nights, String((status && status.settings && status.settings.results_folder) || ''));
      const names = o.ticked && o.ticked.length ? o.ticked : open.length ? open : ctx.tabState('scorecard').nights || [];
      for (const r of rows) if (names.includes(r.name) && !blocked(r, ticked)) ticked.push(r);
      draw();
    } catch (err) {
      clear(list).append(h('p', { class: 'cn-dim' }, `The nights cannot be read: ${/** @type {any} */ (err).message || err}`));
    }
  })();
  return { el, ready };
}

/**
 * @param {import('../registry.js').AppContext} ctx @param {string} recording on screen now
 * @param {{api?: Nights, store?: Store, play?: typeof playModel, models?: Pick<CatalogueApi, 'catalogue'>}} [o] for the tests
 */
export function addRunsToPlayer(ctx, recording, { play = playModel, models = new CatalogueApi(ctx.client.base || ''), ...o } = {}) {
  return openCompareNights(ctx, { ...o, done: async (runs) => {
    try {
      const listed = (await models.catalogue()).models.filter((m) => runs.includes(m.run_id));
      if (!listed.length || listed.some((m) => m.state !== 'ready')) {      // no judged boxes yet: the Scorecard names the run and has the button for it
        toast('Not every run you ticked is matched with the labels yet: press "Prepare now" here, then play them', 'warn');
        ctx.navigate('scorecard');
        return;
      }
      if (listed.length < runs.length) toast('The same checkpoint with the same settings was run more than once: it is drawn once', 'warn');
      const [first, ...beside] = listed.map((m) => m.id);
      await play(ctx, first, { title: beside.length ? `${listed.length} runs` : listed[0].name, recording, beside });
    } catch (err) { toast(`The runs cannot be played together: ${/** @type {any} */ (err).message || err}`, 'error'); }
  } });
}
