// @ts-check
/**
 * "n more of your runs have this sequence", below the list of models (one line, opened on a click) in the Sensor Player: the other nights, rehearsals and added folders that have the recording
 * on screen, each with a button that draws it beside the models shown now. The list of models itself holds only the results folder that is open.
 * The rows are calculated in compare_nights_logic.js, "+ Add" goes through the dialog of compare_nights.js.
 */
import { h } from '../../core/util.js';
import { patchRegion } from './sensor_state_patch.js';
import { LauncherApi } from './launcher_api.js';
import { nightList } from './night_menu.js';
import { allRows, otherRows } from './compare_nights_logic.js';

/**
 * @param {{base?: string, add: (o: {ticked: string[], start: string, screen: {run_id: string, name: string}[]}) => void, together?: () => string[], api?: Pick<LauncherApi, 'runs' | 'nights' | 'nightTrashList'>}} o
 *   together: names of the runs that were put together last; add: show `ticked` together (those on screen, and the new one `start`); screen: models on screen that are of no night
 */
export function createOtherRuns(o) {
  const api = o.api || new LauncherApi(o.base || ''), el = h('div', { class: 'rl-others', hidden: true });
  let asked = '', gone = false, open = false;
  /** @type {{rows: import('./compare_nights_logic.js').Row[], infos: Record<string, any>} | null} */ let have = null;
  /** @type {{listed: string[], shown: string[]}} run ids */ let now = { listed: [], shown: [] };
  /** @type {Map<string, string>} run id -> name */ let names = new Map();

  /** What is on screen, for the dialog: adding must never take one of these away. @param {{open: string[], alone: string[]}} w @param {string} [start] */
  const screen = (w, start = '') => ({ ticked: [...w.alone.map((i) => `open:${i}`), ...w.open, ...(start ? [start] : [])], start, screen: w.alone.map((i) => ({ run_id: i, name: names.get(i) || i })) });
  const state = () => (have ? otherRows(have.rows, have.infos, { ...now, together: o.together ? o.together() : [] }) : { rows: [], open: [], alone: now.shown.filter(Boolean) });

  function draw() {
    const w = state(), { rows } = w;
    el.hidden = !have || !have.rows.length;
    patchRegion(el, [rows.length ? h('button', { class: 'rl-others-head', type: 'button', 'aria-expanded': String(open), onclick: () => { open = !open; draw(); } }, `${rows.length} more of your runs ${rows.length === 1 ? 'has' : 'have'} this sequence`) : h('div', { class: 'rl-others-head' }, 'None of your other runs has this sequence'),
      ...(open ? rows : []).map((r) => h('div', { class: 'rl-other' }, h('div', null, h('b', null, r.title), h('small', null, r.why ? `Not possible here: ${r.why}` : [r.when, r.facts].filter(Boolean).join(' · '))),
        h('button', { class: 'btn btn-sm', type: 'button', disabled: !!r.why, 'aria-label': `Add ${r.title}, ${r.when}`, title: 'Draw this run beside the models shown now', onclick: () => o.add(screen(w, r.name)) }, '+ Add')))],
    JSON.stringify([open, rows.map((r) => [r.name, r.title, r.when, r.facts, r.why]), w.open, w.alone]));
  }
  return {
    el,
    /** The models on screen, to open the dialog with them ticked. */
    onScreen: () => screen(state()),
    /** What is on screen; asks the backend only for another recording. @param {string} recording @param {{run_id?: string}[]} listed @param {{run_id?: string, title?: string, name?: string}[]} shown */
    update(recording, listed, shown) {
      const ids = (/** @type {{run_id?: string}[]} */ l) => l.map((i) => String(i.run_id || ''));
      now = { listed: ids(listed), shown: ids(shown) };
      names = new Map(shown.map((i) => [String(i.run_id || ''), String(i.title || i.name || '')]));
      if (recording && recording !== asked) { asked = recording; have = null; void this.load(recording); }
      draw();
    },
    /** @param {string} recording */
    async load(recording) {
      try {
        const [runs, got, trash] = await Promise.all([api.runs(), api.nights(recording), api.nightTrashList().catch(() => ({ items: [] }))]);
        if (gone || recording !== asked) return;
        have = { rows: allRows(nightList(runs.runs || []), got, (trash.items || []).map((/** @type {any} */ x) => String(x.folder))), infos: { ...got.nights, ...got.added } };
      } catch { have = null; }              // Run Control is off or not for this computer: the player goes on without the list
      if (!gone) draw();
    },
    destroy() { gone = true; },
  };
}
