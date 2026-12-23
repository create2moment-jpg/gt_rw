// @ts-check
/** Camera dock rules (components/cameraDock_logic.js): camera choice, visibility per tab, throttle, stale loads. */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const L = await import(base + 'js/components/cameraDock_logic.js');
  const kb = await import(base + 'js/core/keyboard.js');
  const { FRONTEND_SETTINGS } = await import(base + 'js/core/settingsSchema.js');
  const cam = (/** @type {string} */ id, /** @type {any} */ image = `images/s/000000/${id}.jpeg`) => ({ id, image });

  describe('cameraDock.camera', () => {
    it('uses fc1 when the frame has it', () => {
      const c = L.chooseCamera([cam('tv_front'), cam('fc1')], '');
      expect(c.id).toBe('fc1');
      expect(c.preferred).toBe(false);
    });
    it('uses the wide crop of a trifocal run', () => {
      const cams = [cam('fc1_trifocal_cnn_far'), cam('fc1_trifocal_cnn_mid'), cam('fc1_trifocal_cnn_wide')];
      expect(L.chooseCamera(cams, null).id).toBe('fc1_trifocal_cnn_wide');
      expect(L.cameraChoices(cams).length).toBe(3);
    });
    it('falls back to another fc1 crop, then to any camera with an image', () => {
      expect(L.chooseCamera([cam('tv_rear'), cam('fc1_trifocal_cnn_mid')], '').id).toBe('fc1_trifocal_cnn_mid');
      expect(L.chooseCamera([cam('tv_rear'), cam('tv_front')], '').id).toBe('tv_rear');
    });
    it('honours the remembered camera only when this frame has it', () => {
      const cams = [cam('fc1_trifocal_cnn_far'), cam('fc1_trifocal_cnn_wide')];
      const far = L.chooseCamera(cams, 'fc1_trifocal_cnn_far');
      expect(far.id).toBe('fc1_trifocal_cnn_far');
      expect(far.preferred).toBe(true);
      expect(L.chooseCamera(cams, 'tv_front').id).toBe('fc1_trifocal_cnn_wide');
    });
    it('is null without any image (missing, empty or null paths)', () => {
      expect(L.chooseCamera([], '')).toBeNull();
      expect(L.chooseCamera(null, '')).toBeNull();
      expect(L.chooseCamera([cam('fc1', null), cam('tv_front', '')], '')).toBeNull();
    });
    it('recognises synthetic fc1 ids', () => {
      expect(L.chooseCamera([cam('tv_front'), cam('camera_fc1_0')], '').id).toBe('camera_fc1_0');
      expect(L.isFc1('fc1x')).toBe(false);
    });
    it('lists the FC1 family first', () => {
      expect(L.cameraChoices([cam('tv_front'), cam('fc1_x_wide'), cam('fc1')]).map((/** @type {any} */ c) => c.id).join()).toBe('fc1,fc1_x_wide,tv_front');
    });
  });

  describe('cameraDock.visibility', () => {
    const base0 = { enabled: true, tab: 'overview', run: 'r', seq: 's', maximized: false };
    it('shows on frame tabs (BEV, tensors, feature maps, labels)', () => {
      for (const tab of ['overview', 'queries', 'featuremaps', 'microscope', 'attention', 'compare', 'investigation']) {
        expect(L.dockVisibility({ ...base0, tab }).show).toBe(true);
      }
    });
    it('hides where the images are already shown', () => {
      expect(L.dockVisibility({ ...base0, tab: 'detections' }).reason).toBe('own-camera');
      expect(L.dockVisibility({ ...base0, tab: 'player' }).reason).toBe('own-camera');
    });
    it('hides where the dock would cover inputs or clash with keys', () => {
      for (const tab of ['sessions', 'mf_bridge', 'training', 'trainprobe', 'cohorts', 'insights', 'aeb']) {
        expect(L.dockVisibility({ ...base0, tab }).show).toBe(false);
      }
    });
    it('hides on tabs without a frame, when off, without run, and while maximised', () => {
      expect(L.dockVisibility({ ...base0, tab: 'settings' }).reason).toBe('no-frame');
      expect(L.dockVisibility({ ...base0, tab: 'launcher' }).show).toBe(false);
      expect(L.dockVisibility({ ...base0, noFrames: true }).reason).toBe('no-frame');   // the shell shows no frame on this tab
      expect(L.dockVisibility({ ...base0, enabled: false }).reason).toBe('off');
      expect(L.dockVisibility({ ...base0, run: null }).reason).toBe('no-run');
      expect(L.dockVisibility({ ...base0, seq: null }).reason).toBe('no-run');
      expect(L.dockVisibility({ ...base0, maximized: true }).reason).toBe('maximized');
    });
  });

  describe('cameraDock.follow', () => {
    it('debounces when idle and throttles while playing', () => {
      expect(L.loadDelay({ now: 1000, lastLoadAt: 999, playing: false })).toBe(L.IDLE_DEBOUNCE_MS);
      expect(L.loadDelay({ now: 1000, lastLoadAt: 950, playing: true })).toBe(L.PLAY_MIN_GAP_MS - 50);
      expect(L.loadDelay({ now: 2000, lastLoadAt: 950, playing: true })).toBe(0);
    });
    it('ignores stale loads: only the newest token is current', () => {
      const g = L.createLoadGate();
      const a = g.begin();
      const b = g.begin();
      expect(g.isCurrent(a)).toBe(false);
      expect(g.isCurrent(b)).toBe(true);
      g.cancel();
      expect(g.isCurrent(b)).toBe(false);
    });
    it('frame keys differ per run, sequence and frame', () => {
      expect(L.frameKey('r', 's', 1)).toBe(L.frameKey('r', 's', 1));
      expect(L.frameKey('r', 's', 1) === L.frameKey('r', 's', 2)).toBe(false);
      expect(L.frameKey('r', 's', 1) === L.frameKey('r2', 's', 1)).toBe(false);
    });
  });

  describe('cameraDock.races', () => {
    it('right then left quickly: back on the shown frame settles and drops the load in flight', () => {
      expect(L.planSchedule({ curKey: 'f10', shownKey: 'f10', inFlightKey: 'f11', playing: false })).toBe('settle');
    });
    it('plans: timer for a new frame, keep for the load already running, defer while playing', () => {
      expect(L.planSchedule({ curKey: 'f11', shownKey: 'f10', inFlightKey: null, playing: false })).toBe('timer');
      expect(L.planSchedule({ curKey: 'f11', shownKey: 'f10', inFlightKey: 'f11', playing: false })).toBe('keep');
      expect(L.planSchedule({ curKey: 'f12', shownKey: 'f10', inFlightKey: 'f11', playing: false })).toBe('timer');
      expect(L.planSchedule({ curKey: 'f12', shownKey: 'f10', inFlightKey: 'f11', playing: true })).toBe('defer');
    });
    it('applies a finished load only for the current frame, or while playing', () => {
      expect(L.canApply({ curKey: 'f10', key: 'f11', playing: false })).toBe(false);
      expect(L.canApply({ curKey: 'f11', key: 'f11', playing: false })).toBe(true);
      expect(L.canApply({ curKey: 'f15', key: 'f11', playing: true })).toBe(true);
      expect(L.canApply({ curKey: L.frameKey('r', 's2', 3), key: L.frameKey('r', 's1', 9), playing: true })).toBe(false);
      expect(L.canApply({ curKey: L.frameKey('r', 's1', 12), key: L.frameKey('r', 's1', 9), playing: true })).toBe(true);
    });
    it('slow loader during playback still updates (no superseding, catches up)', async () => {
      // simulate the component loop: playback advances every 150 ms, one image takes 400 ms
      let cur = 0; let playing = true; let shown = -1; let inFlight = /** @type {number | null} */ (null); let started = 0;
      const key = (/** @type {number} */ n) => `f${n}`;
      const pending = /** @type {Array<() => void>} */ ([]);
      const schedule = () => {
        const plan = L.planSchedule({ curKey: key(cur), shownKey: shown < 0 ? '' : key(shown), inFlightKey: inFlight === null ? null : key(inFlight), playing });
        if (plan !== 'timer') return;
        inFlight = cur; started += 1;
        const mine = cur;
        pending.push(() => {
          if (L.canApply({ curKey: key(cur), key: key(mine), playing })) shown = mine;
          inFlight = null;
          schedule();
        });
      };
      for (cur = 0; cur < 24; cur++) {
        schedule();
        if (cur % 3 === 2 && pending.length) /** @type {() => void} */ (pending.shift())();   // an image finishes every ~3 frames (450 ms)
      }
      playing = false;
      cur = 23;
      schedule();
      while (pending.length) /** @type {() => void} */ (pending.shift())();
      expect(shown).toBe(23);
      expect(started < 12).toBe(true);
      expect(started > 2).toBe(true);   // never one load per frame
    });
    it('camera selector is rebuilt only when the id list changes', () => {
      expect(L.sameIds(['fc1', 'tv_front'], ['fc1', 'tv_front'])).toBe(true);
      expect(L.sameIds(['fc1'], ['fc1', 'tv_front'])).toBe(false);
    });
  });

  describe('cameraDock.layout and messages', () => {
    it('size and corner cycles, unknown values fall back', () => {
      expect(L.sizeWidth('s')).toBe(200);
      expect(L.sizeWidth('zzz')).toBe(320);
      expect(L.nextSize('l')).toBe('s');
      expect(L.nextCorner('tl')).toBe('br');
      expect(L.nextCorner('nope')).toBe('bl');
    });
    it('says run or frame depending on whether the run ever had an image', () => {
      expect(L.dockMessage('no-images', false)).toBe('no camera images in this run');
      expect(L.dockMessage('no-images', true)).toBe('no camera image for this frame');
    });
    it('title names sequence and frame', () => {
      expect(L.dockTitle('seq_1', 7)).toBe('seq_1 · f7');
    });
  });

  describe('cameraDock.wiring', () => {
    it('key c is the dock toggle, other keys unchanged', () => {
      expect(kb.actionForKey({ key: 'c' })).toBe('camera');
      expect(kb.actionForKey({ key: 'c', ctrlKey: true })).toBeNull();
      expect(kb.actionForKey({ key: 't' })).toBe('theme');
    });
    it('settings are declared with defaults (dock on, medium, bottom-right, not collapsed)', () => {
      const by = Object.fromEntries(FRONTEND_SETTINGS.map((/** @type {any} */ s) => [s.key, s.default]));
      expect(by['ui.camera_dock.enabled']).toBe(true);
      expect(by['ui.camera_dock.size']).toBe('m');
      expect(by['ui.camera_dock.corner']).toBe('br');
      expect(by['ui.camera_dock.collapsed']).toBe(false);
      expect(by['ui.camera_dock.camera']).toBe('');
    });
  });
}
