// @ts-check
/** Sensor sets (js/tabs/ext/sets_logic.js, sets_ui.js): the words, the chip, the dropdown, the lines per sensor of an object, an old store. */
import { describe, it, expect } from './runner.js';

const LIST = {
  sets: [{ name: 'all', origin: 'packaged', values: { cameras: 'all', radars: 'all', lidar: true } }, { name: '1v5r', origin: 'packaged', values: { cameras: ['fc1'], radars: 'all', lidar: false } }],
  runs: [{ run_id: 'r1', run_name: 'm1', config_name: 'x_1v5r', set: '1v5r', source: 'config_name', notes: [] }, { run_id: 'r2', run_name: 'm2', config_name: null, set: 'all', source: 'default', notes: ['no rule'] }],
  parts: true, help: 'BORDER',
};

/** @param {string} base */
export async function register(base) {
  const L = await import(base + 'js/tabs/ext/sets_logic.js');
  const U = await import(base + 'js/tabs/ext/sets_ui.js');

  describe('sensor sets: words', () => {
    it('what a set contains, in one line', () => {
      expect(L.contentOf(LIST.sets[1].values)).toBe('camera fc1 · all radars · no lidar');
      expect(L.contentOf({ cameras: 'all', radars: [1, 3], lidar: true, camera_range_m: 60, radar_max_age_ms: 200 })).toBe('all cameras · radar 1, 3 · lidar · cameras up to 60 m · radar points up to 200 ms old');
    });
    it('the chip names the set and says in the hover where it came from', () => {
      const c = L.chipOf({ name: '1v5r', cameras: ['fc1'], radars: 'all', lidar: false, source: 'assigned', notes: ['n1'] });
      expect(c.text).toBe('seen with: 1v5r');
      expect(c.title).toBe('camera fc1 · all radars · no lidar\nchosen by you\nn1');
      expect(L.chipOf(null)).toBe(null);
    });
    it('a comparison says which set chose the objects, and when the runs differ', () => {
      const s = L.selectionOf({ name: 'all', selection: { chosen_by: 'first_run', same: false, text: 'b uses 1v5r' } });
      expect(s).toEqual({ text: 'Objects chosen with: all (the set of the first run)', differs: true });
      expect(L.selectionOf({ name: 'all', selection: null })).toBe(null);
    });
    it('the dropdown offers the own set first and as built last; the set of a run with its source', () => {
      expect(L.options(/** @type {any} */ (LIST)).map((o) => o.value)).toEqual(['', 'all', '1v5r', 'as-built']);
      const r = L.runSet(/** @type {any} */ (LIST), 'r1');
      expect([r.set, r.text]).toEqual(['1v5r', "from the name of the model's config (x_1v5r)"]);
      expect(L.runSet(/** @type {any} */ (LIST), 'nope')).toBe(null);
    });
    it('the help is the sentence of the border', () => {
      expect(L.helpText(/** @type {any} */ (LIST), '')).toBe('BORDER');
      expect(L.helpText(null, '')).toContain('never changes what the model computed');
    });
  });

  describe('sensor sets: the lines of one object', () => {
    const lines = [
      { sensor_kind: 'camera', sensor: 'fc1', in_set: true, status: 'ok', centre_in_image: true, image_share: 0.8, hidden_share: 0.25, hidden_by_object_key: 'k' },
      { sensor_kind: 'camera', sensor: 'fl', in_set: false, status: 'ok', centre_in_image: false, image_share: 0 },
      { sensor_kind: 'radar', sensor: 2, in_set: true, status: 'ok', points: 5, points_in_set: 5, newest_age_ms: 40 },
      { sensor_kind: 'radar', sensor: 3, in_set: true, status: 'no_sensor', points: null },
      { sensor_kind: 'lidar', sensor: 'lidar', in_set: false, status: 'ok', points: 12 },
    ];
    it('a camera says its share and what hides it, a radar its points and age, a silent sensor "no data in this frame", not 0', () => {
      const rows = L.sensorRows(lines, () => 'Car, 12.0 m');
      expect(rows[0].text).toBe('80 % of the box in the image, 25 % of that hidden by Car, 12.0 m');
      expect(rows[2].text).toBe('5 points, newest 40 ms old');
      expect(rows[3].text).toBe('no data in this frame');
      expect(rows[1].text).toBe('not in its image (not in this set)');
    });
    it('the sensors the set counts are shown, the others and lidar are folded', () => {
      const p = L.splitRows(L.sensorRows(lines));
      expect(p.on.map((r) => r.sensor)).toEqual(['camera fc1', 'radar 2', 'radar 3']);
      expect(p.rest.map((r) => r.sensor)).toEqual(['camera fl', 'lidar']);
    });
  });

  describe('sensor sets: the parts', () => {
    it('the dropdown keeps the value and reports a change; without the own choice it lists the sets only', () => {
      /** @type {string[]} */ const got = [];
      const sel = U.setSelect(/** @type {any} */ (LIST), '1v5r', (v) => got.push(v));
      expect(sel.value).toBe('1v5r');
      sel.value = 'all';
      sel.dispatchEvent(new Event('change'));
      expect(got).toEqual(['all']);
      expect([...U.setSelect(/** @type {any} */ (LIST), '', () => {}, { own: false }).options].map((o) => o.value)).toEqual(['all', '1v5r']);
    });
    it('the chip shows nothing for an answer without the field, the old store gets a sentence and a button', () => {
      expect(U.chip(undefined)).toBe(null);
      expect(U.chip({ name: 'all', notes: [] }).textContent).toBe('seen with: all');
      let built = 0;
      const note = U.oldStoreNote(() => { built++; });
      expect(note.textContent).toContain('as built');
      /** @type {HTMLButtonElement} */ (note.querySelector('button')).click();
      expect(built).toBe(1);
      expect(note.querySelector('button').textContent).toBe('Build scene facts …');
    });
    it('the help button shows and hides the sentence', () => {
      const h = U.helpButton(/** @type {any} */ (LIST), '');
      expect(h.box.hidden).toBe(true);
      h.button.click();
      expect(h.box.hidden).toBe(false);
      expect(h.button.getAttribute('aria-expanded')).toBe('true');
    });
  });

  describe('sensor sets: one screen, one set', async () => {
    const M = await import(base + 'js/tabs/ext/sensor_state_model.js');
    const doc = (/** @type {number} */ vis, /** @type {any} */ set) => ({ columns: ['object_key', 'frame_index', 'camera_visibility'], rows: [['a', 0, vis === 1 ? 'visible' : 'hidden']], ...(set ? { sensor_set: set } : {}) });
    const ONE = { name: '1v5r', cameras: ['fc1'], radars: 'all', lidar: false };
    it('the rows, the name and the "of ..." come from the one answer', () => {
      const v = M.sceneView(doc(0, ONE), '1v5r');
      expect(v.facts.byKey.get('a').camera_visibility).toBe('hidden');
      expect([v.asked, v.name]).toEqual(['1v5r', '1v5r']);
      expect(M.ofText(v.info, ['fc1'])).toBe('of 1v5r');
    });
    it('an answer without the set is as built: no name, the cameras the store judged', () => {
      const v = M.sceneView(doc(1, null), '1v5r');
      expect([v.asked, v.name, v.info]).toEqual(['', '', null]);
      expect(M.ofText(v.info, ['fc_1'])).toBe('of fc 1');
      expect(M.ofText(null, [])).toBe('');
    });
    it('a sensor outside the set is not counted; as built counts all', () => {
      expect(M.inSet(ONE, 'lidar', 'l')).toBe(false);
      expect(M.inSet(ONE, 'radar', '3')).toBe(true);
      expect(M.inSet(ONE, 'camera', 'fc2')).toBe(false);
      expect(M.inSet(ONE, 'camera', 'fc1')).toBe(true);
      expect(M.inSet(null, 'lidar', 'l')).toBe(true);
    });
    it('cameras that do not see the object are one folded line', () => {
      const rows = L.sensorRows([{ sensor_kind: 'camera', sensor: 'fc2', in_set: true, status: 'ok', centre_in_image: false, image_share: 0 }, { sensor_kind: 'camera', sensor: 'rc1', in_set: true, status: 'ok', centre_in_image: false, image_share: 0 },
        { sensor_kind: 'camera', sensor: 'fc1', in_set: true, status: 'ok', image_share: 0.5, hidden_share: 0 }], () => '');
      const p = L.splitRows(rows);
      expect(p.absent).toEqual(['fc2', 'rc1']);
      expect(p.on.length).toBe(1);
    });
    it('the table of all recordings is as built and says so only while a set is chosen', async () => {
      const T = await import(base + 'js/tabs/ext/sensor_state_table.js');
      const Lg = await import(base + 'js/tabs/ext/sensor_state_logic.js');
      expect(T.scopeNote('all', '1v5r')).toBe('values as built; for a sensor set use Weak spots & queries');
      expect([T.scopeNote('all', ''), T.scopeNote('recording', '1v5r'), T.scopeNote('frame', '1v5r')]).toEqual(['', '', '']);
      expect(Lg.rowsQuery({ cols: ['a'], offset: 0 }).some(([k]) => k === 'sensor_set')).toBe(false);
    });
    it('a set the store does not list, or an old store, is no set; before the list is there the name stays', () => {
      expect([L.usableSet(/** @type {any} */ (LIST), '1v5r'), L.usableSet(/** @type {any} */ (LIST), 'gone'), L.usableSet(/** @type {any} */ (LIST), ''), L.usableSet(null, 'x')]).toEqual(['1v5r', '', '', 'x']);
      expect(L.usableSet(/** @type {any} */ ({ ...LIST, parts: false }), '1v5r')).toBe('');
    });
    it('an answer of a set change that comes after the sequence changed does not swap the view', () => {
      expect(L.applyOutcome('A', 'A', '1v5r')).toEqual({ swap: true, reload: false, set: '1v5r' });
      expect(L.applyOutcome('A', 'B', '1v5r')).toEqual({ swap: false, reload: true, set: '1v5r' });
    });
    it('only a refused set falls back to as built, not a column limit or a server fault', () => {
      expect([L.setRefused({ status: 400, message: 'unknown set' }), L.setRefused({ status: 400, message: 'at most 32 columns per bundle' }), L.setRefused({ status: 500, message: 'x' }), L.setRefused(new Error('x'))]).toEqual([true, false, false, false]);
    });
    it('a kept result is stale when the set or a run changed, not when only the text did', () => {
      const b = (/** @type {string} */ t, /** @type {string} */ set) => JSON.stringify([t, 'a', '', 0.3, false, '', set]);
      expect([L.setOrRunChanged(b('q', ''), b('q', '1v5r')), L.setOrRunChanged(b('q', '1v5r'), b('q2', '1v5r')), L.setOrRunChanged('bad', b('q', ''))]).toEqual([true, false, true]);
    });
    it('a set that is gone shows as itself, disabled, never as another set', () => {
      const el = U.setSelect(/** @type {any} */ (LIST), 'mine', () => {});
      expect(el.value).toBe('mine');
      expect(el.options[0].disabled).toBe(true);
      expect(el.options[0].textContent).toBe('mine (not usable)');
    });
    it('the combined radar cloud stays under a list of radars and is marked; ids are compared as text', () => {
      const set = { cameras: ['fc1'], radars: ['1', '3'], lidar: true };
      expect([M.inSet(set, 'radar', 'radar'), M.partialRadar(set, 'radar'), M.partialRadar({ ...set, radars: 'all' }, 'radar'), M.inSet({ ...set, radars: [1] }, 'radar', '1'), M.inSet(set, 'radar', '2')]).toEqual([true, true, false, true, false]);
    });
    it('no dot at the end of a header note', () => { expect(L.noDot('A set was not found. ')).toBe('A set was not found'); });
  });
}
