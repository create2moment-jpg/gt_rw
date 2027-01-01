// @ts-check
/**
 * "Also computed for this sequence", below the list of models in the Sensor Player: the other nights, rehearsals and added folders that have the recording
 * on screen, each with a button that draws it beside the models shown now. The list of models itself holds only the results folder that is open.
 * The rows are calculated in compare_nights_logic.js, "+ Add" goes through the dialog of compare_nights.js.
 */
import { h } from '../../core/util.js';
import { patchRegion } from './sensor_state_patch.js';
import { LauncherApi } from './launcher_api.js';
import { nightList } from './night_menu.js';
import { allRows, otherRows } from './compare_nights_logic.js';

/**
 * @param {{base?: string, add: (names: string[], last: string) => void, together?: () => string[], api?: Pick<LauncherApi, 'runs' | 'nights' | 'nightTrashList'>}} o
 *   together: names of the runs that were put together last; add: show `names` together (those on screen, and the new one `last`)
 */
export function createOtherRuns(o) {
  const api = o.api || new LauncherApi(o.base || ''), el = h('div', { class: 'rl-others', hidden: true });
  let asked = '', gone = false;
  /** @type {{rows: import('./compare_nights_logic.js').Row[], infos: Record<string, any>, facts: string} | null} */ let have = null;
  /** @type {{listed: string[], shown: string[]}} run ids */ let now = { listed: [], shown: [] };

  function draw() {
    const { rows, open } = have ? otherRows(have.rows, have.infos, have.facts, { ...now, together: o.together ? o.together() : [] }) : { rows: [], open: [] };
    el.hidden = !have || !have.rows.length;
    patchRegion(el, [h('div', { class: 'rl-others-head' }, rows.length ? 'Also computed for this sequence' : 'None of your other runs has this sequence'),
      ...rows.map((r) => h('div', { class: 'rl-other' }, h('div', null, h('b', null, r.title), h('small', null, r.why ? `Not possible here: ${r.why}` : [r.when, r.facts].filter(Boolean).join(' · '))),
        h('button', { class: 'btn btn-sm', type: 'button', disabled: !!r.why, 'aria-label': `Add ${r.title}, ${r.when}`, title: 'Draw this run beside the models shown now', onclick: () => o.add([...open, r.name], r.name) }, '+ Add')))],
    JSON.stringify([rows.map((r) => [r.name, r.title, r.when, r.facts, r.why]), open]));
  }
  return {
    el,
    /** What is on screen; asks the backend only for another recording. @param {string} recording @param {{run_id?: string}[]} listed @param {{run_id?: string}[]} shown */
    update(recording, listed, shown) {
      const ids = (/** @type {{run_id?: string}[]} */ l) => l.map((i) => String(i.run_id || ''));
      now = { listed: ids(listed), shown: ids(shown) };
      if (recording && recording !== asked) { asked = recording; have = null; void this.load(recording); }
      draw();
    },
    /** @param {string} recording */
    async load(recording) {
      try {
        const [runs, got, trash] = await Promise.all([api.runs(), api.nights(recording), api.nightTrashList().catch(() => ({ items: [] }))]);
        if (gone || recording !== asked) return;
        have = { rows: allRows(nightList(runs.runs || []), got, (trash.items || []).map((/** @type {any} */ x) => String(x.folder))), infos: { ...got.nights, ...got.added }, facts: String(got.open_facts || '') };
      } catch { have = null; }              // Run Control is off or not for this computer: the player goes on without the list
      if (!gone) draw();
    },
    destroy() { gone = true; },
  };
}
