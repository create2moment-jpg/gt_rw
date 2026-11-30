// @ts-check
/** Tensor bundle, API client (cache / cancellation / errors), mock backend contract, frame index, selection. */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const tensors = await import(base + 'js/core/tensors.js');
  const f16 = await import(base + 'js/core/f16.js');
  const { ApiClient, ApiError } = await import(base + 'js/api/client.js');
  const { MockBackend } = await import(base + 'js/api/mock.js');
  const fidx = await import(base + 'js/core/frameIndex.js');
  const sel = await import(base + 'js/core/selection.js');
  const data = await import(base + 'js/api/data.js');

  describe('tensors', () => {
    const packed = tensors.packTensors([
      { name: 'a.u8', dtype: 'u8', shape: [3], data: [1, 2, 3] },
      { name: 'b.i32', dtype: 'i32', shape: [2, 2], data: [-1, 2, 3, 4] },
      { name: 'c.f32', dtype: 'f32', shape: [2, 3, 2], data: Array.from({ length: 12 }, (_, i) => i / 2) },
      { name: 'd.f16', dtype: 'f16', shape: [2, 2], data: f16.encodeF16([1, -2, 0.5, 1024]) },
    ]);
    it('pack: 8-byte aligned offsets', () => {
      for (const e of Object.values(packed.idx.tensors)) expect(e.offset % 8).toBe(0);
    });
    it('typed views by name, f16 decoded, missing -> null', () => {
      const T = new tensors.TensorBundle(packed.idx, packed.buffer);
      expect(T.get('a.u8')).toEqual(new Uint8Array([1, 2, 3]));
      expect(T.get('b.i32') instanceof Int32Array).toBe(true);
      expect(Array.from(/** @type {any} */ (T.get('d.f16')))).toEqual([1, -2, 0.5, 1024]);
      expect(T.get('nope')).toBeNull();
      expect(T.at('nope', 0)).toBeNull();
      expect(T.has('c.f32')).toBe(true);
      expect(T.shape('c.f32')).toEqual([2, 3, 2]);
    });
    it('at() and sub() index row-major', () => {
      const T = new tensors.TensorBundle(packed.idx, packed.buffer);
      expect(T.at('b.i32', 1, 0)).toBe(3);
      expect(T.at('c.f32', 1, 2, 1)).toBe(11 / 2);
      expect(Array.from(/** @type {any} */ (T.sub('c.f32', 1, 1)))).toEqual([4, 4.5]);
      expect(/** @type {any} */ (T.sub('c.f32', 0)).length).toBe(6);
      expect(T.sub('c.f32', 5)).toBeNull();
      expect(tensors.strides([4, 1152, 3])).toEqual([3456, 3, 1]);
    });
    it('misaligned offsets are copied, bad ranges reported', () => {
      const buf = new ArrayBuffer(16);
      new Float32Array(buf.slice(0), 0, 1);
      const raw = new Uint8Array(buf);
      const f = new Float32Array([3.5]);
      raw.set(new Uint8Array(f.buffer), 2);
      const T = new tensors.TensorBundle({ tensors: { x: { dtype: 'f32', shape: [1], offset: 2, nbytes: 4 }, y: { dtype: 'f32', shape: [4], offset: 8, nbytes: 16 } } }, buf);
      expect(T.at('x', 0)).toBe(3.5);
      expect(T.validate().length).toBe(1);
    });
  });

  describe('frame index & selection', () => {
    const frame = {
      index: 5,
      detections: [{ id: 0, query: 900, cls: 0, score: 0.9, center: [1, 0, 0], track_id: 7 }, { id: 1, query: 12, cls: 0, score: 0.5, center: [9, 0, 0], track_id: -1 }],
      gt: [{ id: 0, track_id: 100, cls: 0, center: [1, 0, 0] }],
      memory_selected_slots: [900, 12, 3],
      analysis: { det: [{ id: 0, status: 'TP', gt_id: 0 }, { id: 1, status: 'FP', gt_id: 0 }], gt: [{ id: 0, status: 'TP', det_id: 0 }], duplicates: [[0, 1, 0.5]] },
    };
    it('indexFrame builds lookups and counts', () => {
      const fi = fidx.indexFrame(frame);
      expect(fi.detBySlot.get(900).id).toBe(0);
      expect(fi.detByTrack.get(7).length).toBe(1);
      expect(fi.counts.tp).toBe(1);
      expect(fi.counts.fp).toBe(1);
      expect(fi.dupPartners.get(1)[0].other).toBe(0);
      expect(fidx.indexFrame(frame)).toBe(fi); // memoised
    });
    it('stepFrame clamps and snaps', () => {
      expect(fidx.stepFrame([0, 1, 2, 5], 2, 1)).toBe(5);
      expect(fidx.stepFrame([0, 1, 2, 5], 5, 1)).toBe(5);
      expect(fidx.stepFrame([0, 1, 2, 5], 4, 0)).toBe(5);
      expect(fidx.stepFrame([], 3, 1)).toBe(3);
    });
    it('linked selection from det / gt / query / track', () => {
      expect(sel.linkFromDetection(frame, 0)).toEqual({ selectedDet: 0, selectedQuery: 900, selectedTrack: 7, selectedGt: 0 });
      expect(sel.linkFromDetection(frame, 1).selectedGt).toBeNull(); // FP: nearest GT is not linked
      expect(sel.linkFromGt(frame, 0).selectedDet).toBe(0);
      expect(sel.linkFromQuery(frame, 12).selectedDet).toBe(1);
      expect(sel.linkFromQuery(frame, 77)).toEqual({ selectedDet: null, selectedQuery: 77, selectedTrack: null, selectedGt: null });
      expect(sel.linkFromTrack(frame, 7).selectedDet).toBe(0);
    });
    it('followSlot uses memory_selected_slots', () => {
      const next = { index: 6, memory_selected_slots: [] };
      expect(sel.followSlot(12, frame, next, 896)).toBe(897); // position 1 -> memory slot 896+1
      expect(sel.followSlot(400, frame, next, 896)).toBe(400); // learned, not kept: same learned slot
      expect(sel.followSlot(1000, frame, next, 896)).toBeNull(); // memory, not kept
      const prev = { index: 4, memory_selected_slots: [55, 66] };
      expect(sel.followSlot(897, frame, prev, 896)).toBe(66); // backward: memory slot 1 came from prev slot 66
      expect(sel.followSlot(10, frame, { index: 9 }, 896)).toBe(10);
    });
    it('carrySelection follows the track first', () => {
      const nf = { index: 6, detections: [{ id: 3, query: 896, cls: 0, score: 0.8, center: [1, 0, 0], track_id: 7 }], gt: [], analysis: { det: [], gt: [] } };
      const out = sel.carrySelection({ selectedDet: 0, selectedQuery: 900, selectedTrack: 7, selectedGt: null }, frame, nf, 896, 1);
      expect(out.selectedDet).toBe(3);
      expect(out.selectedQuery).toBe(896);
      expect(out.selectedTrack).toBe(7);
    });
  });

  describe('api client', () => {
    it('mock mode: caches JSON and de-duplicates in-flight requests', async () => {
      const c = new ApiClient({ mock: new MockBackend() });
      const [a, b] = await Promise.all([c.runs(), c.runs()]);
      expect(a).toBe(b);
      const again = await c.runs();
      expect(again).toBe(a);
    });
    it('channel() aborts the previous request with AbortError', async () => {
      const c = new ApiClient({ mock: new MockBackend() });
      const s1 = c.channel('frame');
      const p1 = c.manifest('mock_baseline', { signal: s1 });
      const s2 = c.channel('frame');
      const p2 = c.manifest('mock_baseline', { signal: s2, cache: false });
      await expect(p1).toReject('AbortError');
      expect((await p2).run_id).toBe('mock_baseline');
    });
    it('maps mock 404 to ApiError', async () => {
      const c = new ApiClient({ mock: new MockBackend() });
      let err = null;
      try { await c.manifest('does_not_exist'); } catch (e) { err = e; }
      expect(err instanceof ApiError).toBe(true);
      expect(/** @type {any} */ (err).status).toBe(404);
    });
    it('parses the backend error envelope', async () => {
      const fetchImpl = /** @type {any} */ (async () => new Response(JSON.stringify({ error: { status: 404, code: 'not_found', message: 'no frame 999', details: null } }), { status: 404, statusText: 'Not Found' }));
      const c = new ApiClient({ base: 'http://x', fetchImpl });
      let err = null;
      try { await c.frame('r', 's', 999, {}); } catch (e) { err = e; }
      expect(/** @type {any} */ (err).code).toBe('not_found');
      expect(/** @type {any} */ (err).message).toContain('no frame 999');
    });
    it('builds sorted query strings and encoded paths', () => {
      const c = new ApiClient({ base: 'http://h:1/' });
      expect(c.url('/api/runs/a%20b/summary', { score_thr: 0.3, dist_thr: 2 })).toBe('http://h:1/api/runs/a%20b/summary?dist_thr=2&score_thr=0.3');
      expect(c.artifactUrl('r 1', 'images/s/000001/cam.png')).toBe('http://h:1/artifacts/r%201/images/s/000001/cam.png');
    });
  });

  describe('api client start-up (remote / SSH tunnel safety)', () => {
    const ok = async () => ({ ok: true, json: async () => ({ ok: true, version: 't' }) });
    const down = async () => { throw new Error('ECONNREFUSED'); };
    const noSleep = async () => {};
    const createMock = async () => new MockBackend();
    it('served page: retries the same origin and never falls back to mock or 127.0.0.1:8765', async () => {
      /** @type {string[]} */
      const urls = [];
      const c = new ApiClient({ fetchImpl: async (u) => { urls.push(String(u)); return down(); } });
      const mode = await c.init({ createMock, served: true, retries: 3, sleep: noSleep });
      expect(mode).toBe('api');
      expect(c.unreachable).toBe(true);
      expect(c.mock).toBe(null);
      expect(urls.length).toBe(3);
      expect(urls.every((u) => u === '/api/health')).toBe(true);
    });
    it('served page: a slow first answer still connects on retry', async () => {
      let n = 0;
      const c = new ApiClient({ fetchImpl: async () => (++n < 3 ? down() : ok()) });
      expect(await c.init({ createMock, served: true, retries: 5, sleep: noSleep })).toBe('api');
      expect(c.unreachable).toBe(false);
      expect(c.health.version).toBe('t');
    });
    it('explicit ?api= base is pinned too', async () => {
      /** @type {string[]} */
      const urls = [];
      const c = new ApiClient({ base: 'http://gpu-box:9000', fetchImpl: async (u) => { urls.push(String(u)); return down(); } });
      expect(await c.init({ createMock, served: false, retries: 2, sleep: noSleep })).toBe('api');
      expect(urls.every((u) => u.startsWith('http://gpu-box:9000/'))).toBe(true);
    });
    it('page not served over http: tries 127.0.0.1:8765 once, then mock', async () => {
      /** @type {string[]} */
      const urls = [];
      const c = new ApiClient({ fetchImpl: async (u) => { urls.push(String(u)); return down(); } });
      expect(await c.init({ createMock, served: false, sleep: noSleep })).toBe('mock');
      expect(urls).toEqual(['/api/health', 'http://127.0.0.1:8765/api/health']);
    });
  });

  describe('mock backend (contract shape)', () => {
    const m = new MockBackend();
    m.latencyMs = 0;
    it('manifest follows schema v1', async () => {
      const man = await m.handle('GET', '/api/runs/mock_baseline/manifest', new URLSearchParams());
      expect(man.schema).toBe('gtdebug.artifact');
      expect(man.model.num_learned_queries).toBe(896);
      expect(man.model.num_memory_tokens).toBe(256);
      expect(man.model.num_layers).toBe(4);
      expect(man.sequences.length).toBeGreaterThan(0);
    });
    it('frame: 256 detections = memory selection, analysis present', async () => {
      const f = await m.handle('GET', '/api/runs/mock_baseline/frames/seq_0001/3', new URLSearchParams('score_thr=0.3&dist_thr=2'));
      expect(f.detections.length).toBe(256);
      expect(f.memory_selected_slots.length).toBe(256);
      expect(f.detections.map((/** @type {any} */ d) => d.query)).toEqual(f.memory_selected_slots);
      expect(f.analysis.det.length).toBe(256);
      expect(f.analysis.gt.length).toBe(f.gt.length);
      for (const d of f.analysis.det) expect(['TP', 'FP', 'BELOW']).toContain(d.status);
    });
    it('tensors: idx + blob decode with contract shapes', async () => {
      const idx = await m.handle('GET', '/api/runs/mock_baseline/frames/seq_0001/3/tensors', new URLSearchParams());
      const blob = await m.handle('GET', '/api/runs/mock_baseline/frames/seq_0001/3/blob', new URLSearchParams());
      const T = new tensors.TensorBundle(idx, blob);
      expect(T.validate()).toEqual([]);
      expect(T.shape('q.layer.score')).toEqual([4, 1152]);
      expect(T.shape('q.layer.cam_uv')).toEqual([4, 1152, 5, 2]);
      expect(T.shape('q.layer.sensor_norm')).toEqual([4, 1152, 7]);
      expect(T.at('q.slot_type', 0)).toBe(0);
      expect(T.at('q.slot_type', 1151)).toBe(1);
      const emb = /** @type {Float32Array} */ (T.get('q.layer.embedding'));
      expect(emb instanceof Float32Array).toBe(true);
      const q = data.queryFromTensors(T, 900, 4);
      expect(/** @type {any} */ (q).layers.length).toBe(4);
    });
    it('query lineage is consistent with memory_selected_slots', async () => {
      const f4 = await m.handle('GET', '/api/runs/mock_baseline/frames/seq_0001/4', new URLSearchParams());
      const q = await m.handle('GET', '/api/runs/mock_baseline/queries/seq_0001/5/896', new URLSearchParams());
      expect(q.lineage.back[0].index).toBe(4);
      expect(q.lineage.back[0].slot).toBe(f4.memory_selected_slots[0]);
      expect(q.layers.length).toBe(4);
    });
    it('unknown route -> 404', async () => {
      let st = 0;
      try { await m.handle('GET', '/api/nope', new URLSearchParams()); } catch (e) { st = /** @type {any} */ (e).status; }
      expect(st).toBe(404);
    });
  });
}
