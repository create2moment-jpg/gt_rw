// @ts-check
/**
 * Gadgets (js/gadgets), pure parts: placement strings and limits, what a gadget listens to, pacing and failure rules, the registry and the menu.
 * The host with fake gadgets and the gadget modules are in test_gadgets_host.js.
 */
import { describe, it, expect } from './runner.js';

export async function register(/** @type {string} */ base) {
  const HL = await import(base + 'js/gadgets/host_logic.js');
  const REG = await import(base + 'js/gadgets/registry.js');
  const MENU = await import(base + 'js/gadgets/menu.js');

  describe('gadgets logic: placement strings', () => {
    it('parses "<id>[:s|m|l]" and refuses everything else', () => {
      expect(HL.parseGadget('camera:m')).toEqual({ id: 'camera', size: 'm' });
      expect(HL.parseGadget('camera')).toEqual({ id: 'camera', size: null });
      for (const bad of ['Camera', '1cam', 'cam:x', 'cam:', ':m', '', 'a'.repeat(33), 'cam:m:s', '../x', 'a b', 5, null, undefined, {}]) expect(HL.parseGadget(bad)).toBeNull();
      expect(HL.parseGadget('a'.repeat(32))?.id.length).toBe(32);
      expect(HL.formatGadget('camera', 'l')).toBe('camera:l');
      expect(HL.formatGadget('camera', null)).toBe('camera');
    });
    it('a list keeps valid entries in order, drops repeats and bad ones and stops at four', () => {
      expect(HL.formatList(HL.parseList(['a:s', 'B', 'a:l', 'b', 'c:m', 'd', 'e']))).toEqual(['a:s', 'b', 'c:m', 'd']);
      expect(HL.parseList('camera')).toEqual([]);
      expect(HL.parseList(null)).toEqual([]);
    });
    it('add, remove, move and resize return new lists, or the same array when nothing changes', () => {
      const a = ['camera:m'];
      const b = HL.addGadget(a, 'bev', 's');
      expect(b).toEqual(['camera:m', 'bev:s']);
      expect(a).toEqual(['camera:m']);
      expect(HL.addGadget(b, 'bev', 'l')).toBe(b);                       // duplicate
      expect(HL.addGadget(b, 'Bad Id', 'l')).toBe(b);
      const full = ['a:s', 'b:s', 'c:s', 'd:s'];
      expect(HL.addGadget(full, 'e', 's')).toBe(full);                    // limit
      expect(HL.canAdd(full, 'e').reason).toBe('limit');
      expect(HL.canAdd(b, 'camera').reason).toBe('duplicate');
      expect(HL.canAdd(b, '../x').reason).toBe('invalid');
      expect(HL.removeGadget(b, 'camera')).toEqual(['bev:s']);
      expect(HL.removeGadget(b, 'zzz')).toBe(b);
      expect(HL.moveGadget(b, 'bev', -1)).toEqual(['bev:s', 'camera:m']);
      expect(HL.moveGadget(b, 'camera', -1)).toBe(b);
      expect(HL.moveGadget(b, 'bev', 1)).toBe(b);
      expect(HL.resizeGadget(b, 'bev', 'l')).toEqual(['camera:m', 'bev:l']);
      expect(HL.resizeGadget(b, 'bev', 's')).toBe(b);
      expect(HL.resizeGadget(b, 'zzz', 'l')).toBe(b);
    });
    it('sizes: 180 / 280 / 420 px, a missing size is the gadget default', () => {
      expect([HL.SIZE_PX.s, HL.SIZE_PX.m, HL.SIZE_PX.l]).toEqual([180, 280, 420]);
      expect(HL.sizeOrDefault(null, 'm')).toBe('m');
      expect(HL.sizeOrDefault('l', 'm')).toBe('l');
      expect(HL.nextSize('l')).toBe('s');
    });
  });

  describe('gadgets logic: what a gadget listens to, pacing, failures', () => {
    const state = (/** @type {any} */ o = {}) => ({ run: 'r', seq: 's', frame: 3, selectedDet: 1, selectedGt: null, selectedQuery: null, selectedTrack: null, filters: { a: 1 }, playing: false, ...o });
    it('needs are merged in a fixed order and the selector only follows what was asked', () => {
      expect(HL.unionNeeds([{ needs: ['frame'] }, { needs: ['run', 'selection'] }])).toEqual(['run', 'frame', 'selection']);
      expect(HL.unionNeeds([])).toEqual([]);
      const sel = HL.selectorFor(['frame']);
      expect(sel(state())).toEqual([false, 3]);
      expect(sel(state({ selectedDet: 9, filters: {} }))).toEqual([false, 3]);
      expect(HL.selectorFor(['selection'])(state())).toEqual([false, 1, null, null, null]);
    });
    it('the snapshot and key carry only the needed fields', () => {
      const snap = HL.snapshotFor(state(), ['run', 'frame']);
      expect(snap.run).toBe('r');
      expect(snap.seq).toBeNull();
      expect(snap.frame).toBe(3);
      expect(snap.selection).toBeNull();
      expect(snap.filters).toBeNull();
      expect(HL.keyFor(state({ selectedDet: 5 }), ['run', 'frame'])).toBe(HL.keyFor(state(), ['run', 'frame']));
      expect(HL.keyFor(state({ selectedDet: 5 }), ['run', 'frame', 'selection']) === HL.keyFor(state(), ['run', 'frame', 'selection'])).toBe(false);
      expect(HL.keyFor(state(), ['run']).includes('\u0000')).toBe(true);        // the camera dock's frame key, so its stale-load rule applies
    });
    it('active only with gadgets, an expanded rail, no maximised view and a live tab', () => {
      const ok = { collapsed: false, maximized: false, released: false, count: 1 };
      expect(HL.isActive(ok)).toBe(true);
      for (const k of ['collapsed', 'maximized', 'released']) expect(HL.isActive({ ...ok, [k]: true })).toBe(false);
      expect(HL.isActive({ ...ok, count: 0 })).toBe(false);
    });
    it('the plan is the camera dock one, never starts a second update and stops when halted', () => {
      const s = { curKey: 'b', shownKey: 'a', inFlightKey: null, playing: false, halted: false };
      expect(HL.planUpdate(s)).toBe('timer');
      expect(HL.planUpdate({ ...s, shownKey: 'b' })).toBe('settle');
      expect(HL.planUpdate({ ...s, inFlightKey: 'b' })).toBe('keep');
      expect(HL.planUpdate({ ...s, inFlightKey: 'a' })).toBe('abort');       // idle: abort the old one, its end starts the next
      expect(HL.planUpdate({ ...s, inFlightKey: 'a', playing: true })).toBe('defer');
      expect(HL.planUpdate({ ...s, halted: true })).toBe('halted');
    });
    it('three failures in a row halt; only the first is reported', () => {
      expect(HL.afterFailure(0)).toEqual({ fails: 1, first: true, halted: false });
      expect(HL.afterFailure(1)).toEqual({ fails: 2, first: false, halted: false });
      expect(HL.afterFailure(2)).toEqual({ fails: 3, first: false, halted: true });
      expect(HL.errorText(new Error('boom'))).toBe('boom');
      expect(HL.errorText('x')).toBe('x');
    });
  });

  describe('gadgets registry and menu', () => {
    it('ids resolve through the static table only', () => {
      expect(REG.gadgetDef('camera')?.id).toBe('camera');
      for (const bad of ['../camera', 'camera.js', 'Camera', 'constructor', '__proto__', 'toString', '', null, 5]) expect(REG.gadgetDef(bad)).toBe(undefined);
      for (const d of REG.allGadgets()) {
        expect(typeof d.load).toBe('function');
        expect(HL.isGadgetId(d.id)).toBe(true);
        expect(d.needs.length > 0).toBe(true);
        expect(['s', 'm', 'l'].includes(d.defaultSize)).toBe(true);
      }
    });
    it('the camera gadget fits tabs without their own camera image, such as the reference points; Settings never gets a rail', () => {
      expect(REG.gadgetsFor('refpoints').map((d) => d.id)).toEqual(['camera', 'bev_mini', 'frame']);
      expect(REG.gadgetsFor('detections').map((d) => d.id)).toEqual(['frame']);
      expect(REG.gadgetsFor('player').map((d) => d.id)).toEqual(['frame']);
      expect(REG.gadgetsFor('settings')).toEqual([]);
      expect(REG.tabSupportsGadgets('settings')).toBe(false);
      expect(REG.tabSupportsGadgets('refpoints')).toBe(true);
    });
    it('the menu lists the compatible gadgets and greys out placed ones and the fifth', () => {
      const defs = ['a', 'b', 'c', 'd', 'e'].map((id) => ({ id, title: id, icon: '-', needs: ['frame'], defaultSize: 's', load: async () => ({}) }));
      const src = () => /** @type {any} */ (defs);
      expect(MENU.menuItems('x', [], src).every((i) => !i.disabled)).toBe(true);
      const some = MENU.menuItems('x', ['a:s'], src);
      expect(some[0].disabled).toBe(true);
      expect(some[0].reason).toContain('already');
      expect(some[1].disabled).toBe(false);
      const full = MENU.menuItems('x', ['a:s', 'b:s', 'c:s', 'd:s'], src);
      expect(full.every((i) => i.disabled)).toBe(true);
      expect(full[4].reason).toContain('at most 4');
    });
  });
}
