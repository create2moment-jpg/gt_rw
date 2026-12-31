// @ts-check
/** Lidar of the original data for a run without lidar (js/tabs/ext/player_ref_lidar.js). */
import { describe, it, expect } from './runner.js';

const S = 1e9;
const frames = (/** @type {number[]} */ ts) => ts.map((t, index) => ({ index, timestamp_ns: t * S }));

/** @param {string} base */
export async function register(base) {
  const M = await import(base + 'js/tabs/ext/player_ref_lidar.js');
  const { settings } = await import(base + 'js/core/settings.js');
  const capture = { sequences: [{ id: 'a', split_sha: 'k1', frames: frames([10, 10.5, 11]) }, { id: 'old', frames: frames([1]) }, { id: 'other', split_sha: 'k9', frames: frames([1]) }] };
  const original = { run_id: 'original.test', model: { sensors: [{ id: 'lidar', kind: 'lidar', fields: [] }] },
    sequences: [{ id: 'r7', split_sha: 'k1', frames: frames([9.5, 10.001, 10.4, 11.04]) }] };
  const bundle = (/** @type {string} */ seq) => ({ run: 'cap', seq, index: 0, manifest: capture });
  const meta = { sensors: [{ id: 'radar', kind: 'radar' }] };

  describe('player.refLidar', () => {
    it('the recording by its split hash, each frame by the nearest time within 50 ms', () => {
      const m = M.matchRecording(capture, 'a', original);
      expect(m.seq).toBe('r7');
      expect([...m.frames.entries()]).toEqual([[0, 1], [2, 3]]);      // 10.5 has nothing near: 10.4 is 100 ms away
      expect(m.back.get(3)).toBe(2);
    });
    it('says why a recording cannot be found', () => {
      expect(M.matchRecording(capture, 'old', original).reason).toContain('Capture it again');
      expect(M.matchRecording(capture, 'other', original).reason).toContain('not in the original data');
    });
    it('only for runs without lidar, never for the original data', () => {
      expect(M.offered(bundle('a'), meta)).toBe(true);
      expect(M.offered(bundle('a'), { sensors: [{ id: 'l', kind: 'lidar' }] })).toBe(false);
      expect(M.offered({ manifest: { source: { kind: 'original' } } }, meta)).toBe(false);
    });
    it('off asks for nothing; on adds one sensor with the address of the original data', async () => {
      const get = settings.get;
      let on = false, asked = 0;
      settings.get = (/** @type {string} */ k, /** @type {any} */ d) => (k === M.SETTING ? on : get.call(settings, k, d));
      try {
        const ctx = { client: { base: '' }, bus: { emit() {} }, data: { manifest: async () => original } };
        const api = { status: async () => { asked++; return { original_run: 'original.test' }; } };
        const r = M.createRefLidar({ ctx, api, reload() {} });
        const sig = new AbortController().signal;
        await r.sync(bundle('a'), meta, sig);
        expect(asked).toBe(0);
        expect(r.specs().length).toBe(0);
        on = true;
        await r.sync(bundle('a'), meta, sig);
        await r.sync(bundle('a'), meta, sig);
        expect(asked).toBe(1);
        expect(r.specs()[0].id).toBe('ref_lidar');
        expect(r.address('cap', 'a', 2, 'ref_lidar')).toEqual({ run: 'original.test', seq: 'r7', index: 3, sensor: 'lidar' });
        expect(r.address('cap', 'a', 1, 'ref_lidar')).toBe(null);
        expect(r.address('cap', 'a', 2, 'radar')).toEqual({ run: 'cap', seq: 'a', index: 2, sensor: 'radar' });
        expect(r.frameOf('ref_lidar', 1)).toBe(0);
        await r.sync(bundle('old'), meta, sig);                       // the reason, and the run still shows
        expect(r.specs().length).toBe(0);
        expect(r.reason()).toContain('Capture it again');
        api.status = async () => { throw new Error('offline'); };
        await r.sync(bundle('other'), meta, sig);
        expect(r.reason()).toContain('offline');
      } finally { settings.get = get; }
    });
  });
}
