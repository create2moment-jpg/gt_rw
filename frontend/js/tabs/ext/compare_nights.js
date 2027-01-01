// @ts-check
/**
 * "Compare nights": a dialog to tick two or more nights. Their results are copied into one folder (backend night_compare.py, one night after the
 * other), which is then the open results store, and the Scorecard shows them together: two in detail, all of them in one table (compare_group.js).
 *
 *     openCompareNights(ctx, { ticked: ['<run of Run Control>'], done })     done(run ids): called when they are ready (default: go to the Scorecard)
 * A results folder that was copied from another computer is added here by its path and is a row like a night then (backend added_results.py).
 *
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
import { openBrowser } from './launcher_browse.js';
import { MAX_NIGHTS, allRows, blocked, judgeOf, nightOfFolder, rematchLine, screenRows, setsOf } from './compare_nights_logic.js';

/** @typedef {import('./compare_nights_logic.js').Row} Row */
/** @typedef {Pick<LauncherApi, 'runs' | 'nights' | 'nightCompare' | 'nightTrashList'> & Partial<Pick<LauncherApi, 'nightAdd' | 'nightForget'>>} Nights */
/** @typedef {Pick<SensorStateApi, 'status' | 'get' | 'saveSettings'> & Partial<Pick<SensorStateApi, 'post'>>} Store */

/**
 * @param {import('../registry.js').AppContext} ctx
 * @param {{ticked?: string[], start?: string, screen?: {run_id: string, name: string}[], player?: boolean, done?: (runs: string[]) => unknown, api?: Nights, store?: Store, models?: Pick<CatalogueApi, 'catalogue'>}} [o] ticked: nights ticked at the start; none = those that are open now;
 *   screen: models on screen that are of no night, they get a row too; start: go on at once when this one could be ticked; player: one is enough, it is shown and not compared
 * @returns {{el: HTMLDialogElement, ready: Promise<void>}}
 */
export function openCompareNights(ctx, o = {}) {
  const api = o.api || new LauncherApi(ctx.client.base || ''), store = o.store || new SensorStateApi(ctx.client.base || ''), models = o.models || new CatalogueApi(ctx.client.base || '');
  /** @type {Row[]} */ let rows = [];
  /** @type {Row[]} in the order they were ticked */ let ticked = [];
  let working = false, gone = false;
  const least = o.player ? 1 : 2, title = o.player ? 'Runs to show together' : 'Compare nights', verb = o.player ? 'Show' : 'Compare';
  /** @type {any} GET launcher/nights */ let got = {};
  const list = h('div', { class: 'cn-list', role: 'group', 'aria-label': 'Nights' }, h('p', { class: 'cn-dim', role: 'status' }, 'Reading the nights …'));
  const say = h('span', { class: 'cn-dim cn-say', role: 'status' });
  const cancel = h('button', { class: 'btn', type: 'button', onclick: () => el.close() }, 'Cancel');
  const go = /** @type {HTMLButtonElement} */ (h('button', { class: 'btn btn-primary', type: 'button', disabled: true, onclick: () => { void compare(); } }, verb));
  const path = /** @type {HTMLInputElement} */ (h('input', { type: 'text', class: 'input', placeholder: 'Folder of the results', 'aria-label': 'Folder of the results', spellcheck: false, onkeydown: (/** @type {KeyboardEvent} */ e) => { if (e.key === 'Enter') { e.preventDefault(); void addFolder(); } } }));
  const addSay = h('p', { class: 'cn-dim', role: 'status' }, 'For a night that ran on another computer: copy its whole folder here, then choose it. It is only read.');
  const adder = h('details', { class: 'cn-add' }, h('summary', null, 'Add a results folder …'),
    h('div', { class: 'cn-add-row' }, path, h('button', { class: 'btn', type: 'button', onclick: () => browse() }, 'Browse …'), h('button', { class: 'btn', type: 'button', onclick: () => { void addFolder(); } }, 'Add')), addSay);
  const el = /** @type {HTMLDialogElement} */ (h('dialog', { class: 'st-dialog cn-dialog', 'aria-label': title }, h('h3', null, title),
    h('p', { class: 'cn-dim' }, `Tick ${least === 1 ? 'up' : '2'} to ${MAX_NIGHTS}. Their results are copied into one folder, without the GPU; the nights stay as they are.`), list, adder, h('div', { class: 'cn-foot' }, say, cancel, go)));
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
        h('span', { class: 'cn-what' }, h('b', null, row.title), h('small', null, why ? `Not possible: ${why}` : [row.facts, rematchLine(row, ticked)].filter(Boolean).join(' · '))),
        row.added ? h('button', { class: 'btn btn-sm', type: 'button', disabled: working, title: 'Take it off this list. Its files stay', 'aria-label': `Take ${row.title} off the list`, onclick: (/** @type {Event} */ e) => { e.preventDefault(); void forget(row); } }, '✕') : null));
      if (focus === row.name) box.focus();
    }
    const noFacts = ticked.length > 0 && !judgeOf(ticked);
    go.disabled = working || ticked.length < least || noFacts;
    if (!working) { go.textContent = ticked.length >= least ? `${verb} ${ticked.length} ${o.player ? ticked.length === 1 ? 'run' : 'runs' : 'nights'}` : verb; say.textContent = noFacts ? 'The scene facts of these are not on this computer: tick one that has them too' : ticked.length === 1 && least === 2 ? 'Tick one more' : ''; }
  }

  async function read() {
    const [runs, infos, trash] = await Promise.all([api.runs(), api.nights(), api.nightTrashList().catch(() => ({ items: [] }))]);
    got = infos;
    rows = [...screenRows(o.screen || [], infos), ...allRows(nightList(runs.runs || []), infos, (trash.items || []).map((/** @type {any} */ x) => String(x.folder)))];
    ticked = ticked.map((t) => rows.find((r) => r.name === t.name)).filter((r) => !!r);
  }

  function browse() {
    openBrowser({ api: /** @type {LauncherApi} */ (api), ctx, param: { name: 'results_folder', label: 'the folder of the results', kind: 'dir' }, value: path.value, onPick: (p) => { path.value = p; void addFolder(); } });
  }

  async function addFolder() {
    if (!path.value.trim() || working || !api.nightAdd) { path.focus(); return; }
    addSay.textContent = 'Reading the folder …';
    try {
      const { added } = await api.nightAdd(path.value.trim());
      await read();
      if (gone) return;
      const now = rows.filter((r) => added.includes(r.name)), no = now.map((r) => blocked(r, ticked)).find(Boolean);
      for (const r of now) if (!ticked.includes(r) && !blocked(r, ticked)) ticked.push(r);
      path.value = '';
      addSay.textContent = !now.length ? 'It is a night of this computer and in the list already.' : `Added: ${now.map((r) => r.title).join(', ')}.${no ? ` Not ticked: ${no}.` : ''}`;
      draw();
    } catch (err) { addSay.textContent = `Not added: ${/** @type {any} */ (err).message || err}`; }
  }

  /** @param {Row} row */
  async function forget(row) {
    try {
      if (api.nightForget) await api.nightForget(row.name);
      ticked = ticked.filter((x) => x !== row);
      await read();
      draw();
    } catch (err) { addSay.textContent = `Still on the list: ${/** @type {any} */ (err).message || err}`; }
  }

  async function compare() {
    working = true;
    const chosen = rows.filter((r) => ticked.includes(r));        // newest first
    draw();
    try {
      /** @type {any[]} */ const copied = [], place = /** @type {Row} */ (judgeOf(ticked)).name;       // all copies go beside this night and are judged with its scene facts
      for (const [i, row] of chosen.entries()) {
        say.textContent = `Copying ${i + 1} of ${chosen.length}: ${row.when}. A large night takes a few minutes the first time.`;
        copied.push(await api.nightCompare(row.name, place));
        if (gone) return;                                         // cancelled: what was copied stays and is not copied again
      }
      const group = [...new Set(copied.flatMap((c) => c.run_ids))];
      if (group.length < least) throw new Error('these nights hold the same results, there is nothing to compare');
      const use = chosen.map((r) => r.night.use).find(Boolean), set = use ? null : ((await store.status(new AbortController().signal)) || {}).settings || {};      // an added folder does not know where the data is here
      await store.saveSettings(useSettings({ store: copied[0].store, base: copied[0].base, data: use ? use.data : String(set.dataset_folder || ''), split: use ? use.split : String(set.split || '') }));
      await matchAll(group);
      if (gone) return;
      say.textContent = 'Opening …';
      // one that could not be matched with the labels has no match set: the Scorecard names it with "Prepare now"; what cannot be read it says too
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
      if (gone) { toast(`${o.player ? 'The runs are not shown' : 'The nights are not compared'}: ${/** @type {any} */ (err).message || err}`, 'error'); return; }
      draw();
      say.textContent = `${o.player ? 'Not shown' : 'Not compared'}: ${/** @type {any} */ (err).message || err}`;
    }
  }

  /** Connects the boxes of every chosen run that is not matched with these labels yet; one that fails is left to "Prepare now" of the Scorecard. @param {string[]} runs */
  async function matchAll(runs) {
    if (!store.post) return;
    const never = new AbortController().signal;
    const listed = await models.catalogue().then((c) => c.models, () => []);
    const todo = listed.filter((/** @type {any} */ m) => runs.includes(m.run_id) && m.waiting > 0);
    for (const [i, m] of todo.entries()) {
      try {
        let s = await store.post('metrics/match', { run_id: m.run_id });
        while (s.state === 'running') {
          say.textContent = `Matching ${i + 1} of ${todo.length} with the labels: ${m.name} … ${Math.round(s.seconds || 0)} s. Only the first time`;
          await new Promise((r) => setTimeout(r, 800));
          if (gone) { store.post('metrics/match/cancel', {}).catch(() => {}); return; }
          s = await store.get('metrics/match', undefined, never);
        }
        if (s.state !== 'done') toast(`${m.name} is not matched: ${s.message || 'it stopped'}`, 'error');
      } catch (err) { toast(`${m.name} is not matched: ${/** @type {any} */ (err).message || err}`, 'error'); }
    }
  }

  const ready = (async () => {
    try {
      const [, status] = await Promise.all([read(), store.status(new AbortController().signal).catch(() => null)]);
      const open = nightOfFolder(rows, { ...got.nights, ...got.added }, String((status && status.settings && status.settings.results_folder) || ''));
      const names = o.ticked && o.ticked.length ? o.ticked : open.length ? open : ctx.tabState('scorecard').nights || [];
      for (const n of names) { const r = rows.find((x) => x.name === n); if (r && !ticked.includes(r) && !blocked(r, ticked)) ticked.push(r); }      // in this order: the first judges
      if (!rows.length) /** @type {HTMLDetailsElement} */ (adder).open = true;
      draw();
      // never without one that is on screen: then the dialog stays open and its row says why
      if (o.start && names.every((n) => ticked.some((r) => r.name === n))) void compare();
    } catch (err) {
      clear(list).append(h('p', { class: 'cn-dim' }, `The nights cannot be read: ${/** @type {any} */ (err).message || err}`));
    }
  })();
  return { el, ready };
}

/**
 * @param {import('../registry.js').AppContext} ctx @param {string} recording on screen now
 * @param {{frame?: number | null, ticked?: string[], start?: string, screen?: {run_id: string, name: string}[], api?: Nights, store?: Store, play?: typeof playModel, models?: Pick<CatalogueApi, 'catalogue'>}} [o] frame: on screen now (stored index); ticked, start: as above; the rest for the tests
 */
export function addRunsToPlayer(ctx, recording, { frame = null, play = playModel, models = new CatalogueApi(ctx.client.base || ''), ...o } = {}) {
  return openCompareNights(ctx, { ...o, models, player: true, done: async (runs) => {
    try {
      const listed = (await models.catalogue()).models.filter((m) => runs.includes(m.run_id));
      const ready = listed.filter((m) => m.state === 'ready'), late = listed.filter((m) => m.state !== 'ready').map((m) => m.name).join(', ');
      if (!ready.length) {                 // no judged boxes yet: the Scorecard names the run and has the button for it
        toast('These runs are not matched with the labels yet: press "Prepare now" here, then play them', 'warn');
        ctx.navigate('scorecard');
        return;
      }
      if (late) toast(`Not shown, as it is not matched with the labels yet: ${late}. "Prepare now" in the Scorecard does that`, 'warn');
      if (listed.length < runs.length) toast('The same checkpoint with the same settings was run more than once: it is drawn once', 'warn');
      const [first, ...beside] = ready.map((m) => m.id);
      await play(ctx, first, { title: beside.length ? `${ready.length} runs` : ready[0].name, recording, frame, beside });
    } catch (err) { toast(`The runs cannot be played together: ${/** @type {any} */ (err).message || err}`, 'error'); }
  } });
}
