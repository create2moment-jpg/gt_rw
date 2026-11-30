// @ts-check
/** W25 settings in the browser: schema, client (mock / local mode), grouping and input parsing, filter defaults with
 * the URL still overriding, label map (emoji), decimation strategies and filters, rectified camera maths. */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const { FRONTEND_SETTINGS, frontendDefaults } = await import(base + 'js/core/settingsSchema.js');
  const S = await import(base + 'js/core/settings.js');
  const F = await import(base + 'js/core/filters.js');
  const { parseHash, buildHash } = await import(base + 'js/core/router.js');
  const { initialState } = await import(base + 'js/core/store.js');
  const L = await import(base + 'js/core/labels.js');
  const D = await import(base + 'js/core/decimate.js');
  const RX = await import(base + 'js/core/rectify.js');
  const G = await import(base + 'js/core/geometry.js');

  describe('settings.schema', () => {
    it('frontend declarations are well formed', () => {
      const groups = ['appearance', 'plot', 'camera', 'eval', 'ai', 'resources', 'gpu', 'guard', 'server', 'advanced'];
      const keys = new Set();
      for (const s of FRONTEND_SETTINGS) {
        expect(keys.has(s.key)).toBe(false);
        keys.add(s.key);
        expect(groups.includes(s.group)).toBe(true);
        expect(['bool', 'int', 'float', 'str', 'enum', 'list'].includes(s.type)).toBe(true);
        expect(!!s.owner).toBe(true);
        if (s.type === 'enum') expect(s.choices.includes(s.default)).toBe(true);
        if ((s.type === 'int' || s.type === 'float') && s.default !== null) {
          if (s.min !== undefined) expect(s.default >= s.min).toBe(true);
          if (s.max !== undefined) expect(s.default <= s.max).toBe(true);
        }
      }
      for (const k of ['appearance.theme', 'appearance.density', 'appearance.emoji', 'player.lidar.max_points', 'player.decimation',
        'player.point_size', 'camera.view', 'camera.virtual_fov_deg', 'eval.classes', 'eval.ignore_handling', 'advanced.perf_overlay']) expect(keys.has(k)).toBe(true);
      expect(frontendDefaults()['player.decimation']).toBe('range-stratified');
    });
  });

  describe('settings.client', () => {
    it('local mode persists in localStorage and notifies listeners', async () => {
      try { localStorage.removeItem('gtwb.settings.local'); } catch { /* ignore */ }
      const c = new S.SettingsClient();
      await c.init({ mode: 'mock' });
      expect(c.local).toBe(true);
      expect(c.get('player.point_size')).toBe(2);
      /** @type {any[]} */ const seen = [];
      const off = c.on('player.', (k, v) => seen.push([k, v]));
      await c.put({ 'player.point_size': 4 });
      expect(c.get('player.point_size')).toBe(4);
      expect(seen).toEqual([['player.point_size', 4]]);
      expect(c.rows().find((/** @type {any} */ r) => r.key === 'player.point_size').source).toBe('user');
      await c.reset({ keys: ['player.point_size'] });
      expect(c.get('player.point_size')).toBe(2);
      off();
      await c.put({ 'player.point_size': 3 });
      expect(seen.length).toBe(2);
      await c.reset({ all: true });
      try { localStorage.removeItem('gtwb.settings.local'); } catch { /* ignore */ }
    });
    it('api mode: registers the schema, GET / PUT / reset / auto', async () => {
      /** @type {any[]} */ const calls = [];
      let value = 2;
      const doc = () => ({ settings: [{ key: 'player.point_size', value, source: value === 2 ? 'default' : 'user', group: 'plot' },
        { key: 'gpu.precision', value: 'bf16', source: 'hardware', auto_reason: 'Ampere', group: 'gpu' }], groups: [{ id: 'plot', title: 'Plot' }] });
      const client = { mode: 'api', unreachable: false, _send: async (/** @type {string} */ m, /** @type {string} */ p, /** @type {any} */ _q, /** @type {any} */ body) => {
        calls.push([m, p, body]);
        if (p === '/api/settings' && m === 'PUT') { value = body.values['player.point_size']; return { ok: true, settings: doc() }; }
        if (p === '/api/settings/reset') { value = 2; return { ok: true, settings: doc() }; }
        if (p === '/api/settings/auto') return { ok: true, settings: doc() };
        if (p.startsWith('/api/settings')) return doc();
        return { registered: 1 };
      } };
      const c = new S.SettingsClient();
      await c.init(client);
      expect(calls[0][1]).toBe('/api/settings/schema');
      expect(calls[0][2].settings.length).toBe(FRONTEND_SETTINGS.length);
      expect(c.get('gpu.precision')).toBe('bf16');
      await c.put({ 'player.point_size': 5 });
      expect(c.get('player.point_size')).toBe(5);
      await c.reset({ keys: ['player.point_size'] });
      expect(c.get('player.point_size')).toBe(2);
      await c.useAuto(['gpu.precision']);
      expect(calls.some((x) => x[1] === '/api/settings/auto' && x[2].keys[0] === 'gpu.precision')).toBe(true);
      await c.setRun('r1');
      expect(calls[calls.length - 1][1]).toBe('/api/settings?run=r1');
    });
    it('backend down: falls back to defaults', async () => {
      const c = new S.SettingsClient();
      await c.init({ mode: 'api', unreachable: false, _send: async () => { throw new Error('down'); } });
      expect(c.local).toBe(true);
      expect(c.get('camera.view')).toBe('native');
    });
  });

  describe('settings.tab logic', () => {
    const rows = [
      { key: 'player.point_size', label: 'Point size', group: 'plot', type: 'int', min: 1, max: 6, value: 2, source: 'default' },
      { key: 'appearance.theme', label: 'Theme', group: 'appearance', type: 'enum', choices: ['dark', 'light', 'auto'], value: 'dark', source: 'user', modified: true },
      { key: 'gpu.precision', label: 'Precision', group: 'gpu', type: 'enum', choices: ['auto', 'bf16'], value: 'bf16', source: 'hardware', auto: true, auto_reason: 'Ampere GPU' },
      { key: 'player.filter.roi', label: 'ROI', group: 'plot', type: 'list', items: 'float', lengths: [0, 4], value: [], source: 'default' },
    ];
    const groups = [{ id: 'appearance', title: 'Appearance' }, { id: 'plot', title: 'Plot' }, { id: 'gpu', title: 'GPU' }];
    it('groups in schema order, search, "modified" and "auto"', () => {
      expect(S.groupRows(rows, groups, '').map((g) => g.id)).toEqual(['appearance', 'plot', 'gpu']);
      expect(S.groupRows(rows, groups, 'roi')[0].rows.map((r) => r.key)).toEqual(['player.filter.roi']);
      expect(S.groupRows(rows, groups, 'modified').flatMap((g) => g.rows.map((r) => r.key))).toEqual(['appearance.theme']);
      expect(S.groupRows(rows, groups, 'auto').flatMap((g) => g.rows.map((r) => r.key))).toContain('gpu.precision');
    });
    it('parses inputs by type', () => {
      expect(S.parseInput(rows[0], '4')).toBe(4);
      expect(() => S.parseInput(rows[0], '9')).toThrow();
      expect(() => S.parseInput(rows[0], '2.5')).toThrow();
      expect(S.parseInput(rows[3], '1, 2, 3, 4')).toEqual([1, 2, 3, 4]);
      expect(S.parseInput(rows[3], '')).toEqual([]);
      expect(() => S.parseInput(rows[3], '1,2')).toThrow();
      expect(S.parseInput({ type: 'float', nullable: true }, '')).toBeNull();
      expect(S.parseInput({ type: 'bool' }, true)).toBe(true);
      expect(S.parseInput(rows[1], 'light')).toBe('light');
    });
    it('source text names the layer', () => {
      expect(S.sourceText(rows[2])).toBe('auto: Ampere GPU');
      expect(S.sourceText({ source: 'env', layers: { env_var: 'GTWB_PORT' } })).toBe('env GTWB_PORT');
      expect(S.sourceText({ source: 'repo', repo: { file: 'config/cache.toml' } })).toBe('config/cache.toml');
      expect(S.sourceText({ source: 'user', store: 'cache_root' })).toBe('user (cache settings.json)');
      expect(S.sourceText({ source: 'run' })).toBe('this run');
    });
  });

  describe('settings.eval defaults vs URL', () => {
    it('setting defaults apply, the URL overrides, defaults stay out of the URL', () => {
      F.setFilterDefaults({ scoreThr: 0.45, distThr: 3, statuses: ['TP', 'FP', 'FN'] });
      try {
        const d = F.defaultFilters();
        expect(d.scoreThr).toBe(0.45);
        expect(d.statuses).toEqual(['TP', 'FP', 'FN']);
        const s = { ...initialState(), run: 'r', seq: 's', tab: 'detections', filters: F.defaultFilters() };
        expect(buildHash(s).includes('score=')).toBe(false);
        const { filters } = parseHash('#/detections?score=0.2', ['detections'], 'overview');
        expect({ ...d, ...filters }.scoreThr).toBe(0.2);
        expect(buildHash({ ...s, filters: { ...d, scoreThr: 0.2 } }).includes('score=0.2')).toBe(true);
      } finally {
        F.setFilterDefaults({});
      }
      expect(F.defaultFilters().scoreThr).toBe(0.3);
    });
  });

  describe('labels.emoji', () => {
    it('one map; off by default; aria-hidden emoji', () => {
      expect(L.labelText('diagnostics', 'Diagnostics')).toBe('Diagnostics');
      expect(L.labelText('diagnostics', 'Diagnostics', true)).toBe('🩺 Diagnostics');
      for (const k of ['inspect', 'explain-fp', 'what-if', 'clear-cache', 'pin', 'play', 'cameras', 'radar', 'lidar', 'advisories', 'diagnostics', 'settings']) expect(!!L.EMOJI[k]).toBe(true);
      L.setEmoji(true);
      try {
        const n = /** @type {HTMLElement} */ (L.labelNode('settings', 'Settings'));
        expect(n.textContent).toBe('⚙️ Settings');
        expect(/** @type {HTMLElement} */ (n.querySelector('.lbl-emoji')).getAttribute('aria-hidden')).toBe('true');
        expect(L.labelText('unknown-id', 'X')).toBe('X');
      } finally {
        L.setEmoji(false);
      }
      expect(L.labelNode('settings', 'Settings').nodeType).toBe(3);
    });
  });

  describe('decimate', () => {
    const n = 10000;
    const xs = new Float32Array(n), ys = new Float32Array(n), zs = new Float32Array(n);
    for (let i = 0; i < n; i++) { const r = i < 9000 ? 2 + (i % 8) : 100 + (i % 50); const a = i * 0.37; xs[i] = r * Math.cos(a); ys[i] = r * Math.sin(a); zs[i] = 0.5; }
    const all = () => new Uint8Array(n).fill(1);
    it('no-op under the budget', () => {
      const r = D.decimate(all(), xs, ys, zs, 20000, 'uniform');
      expect(r.decimated).toBe(false);
      expect(r.kept).toBe(n);
    });
    it('uniform keeps exactly the budget', () => {
      const r = D.decimate(all(), xs, ys, zs, 1000, 'uniform');
      expect(r.kept).toBe(1000);
      expect(D.count(r.mask)).toBe(1000);
    });
    it('range-stratified keeps far points', () => {
      const u = D.decimate(all(), xs, ys, zs, 1000, 'uniform');
      const s = D.decimate(all(), xs, ys, zs, 1000, 'range-stratified');
      const far = (/** @type {Uint8Array} */ m) => { let c = 0; for (let i = 9000; i < n; i++) c += m[i]; return c; };
      expect(D.count(s.mask) <= 1000).toBe(true);
      expect(far(s.mask)).toBeGreaterThan(far(u.mask));
      expect(far(s.mask) >= 400).toBe(true);
    });
    it('keep-in-boxes keeps every point inside a box', () => {
      const box = { center: [100, 0, 0.5], size: [6, 6, 2], yaw: 0 };
      let inBox = 0;
      for (let i = 0; i < n; i++) if (Math.abs(xs[i] - 100) <= 3.2 && Math.abs(ys[i]) <= 3.2) inBox++;
      const r = D.decimate(all(), xs, ys, zs, 500, 'keep-in-boxes', [box]);
      let kept = 0;
      for (let i = 0; i < n; i++) if (r.mask[i] && Math.abs(xs[i] - 100) <= 3.2 && Math.abs(ys[i]) <= 3.2) kept++;
      expect(inBox).toBeGreaterThan(0);
      expect(kept).toBe(Math.min(inBox, 500));
      expect(D.count(r.mask) <= 500).toBe(true);
    });
    it('settings filters: range, ROI, height, intensity', () => {
      const cols = { x: xs, y: ys, z: zs, intensity: new Float32Array(n).map((_, i) => i % 10) };
      expect(D.count(D.applyFilters(all(), cols, { maxRange: 50 }))).toBe(9000);
      expect(D.count(D.applyFilters(all(), cols, { minZ: 1 }))).toBe(0);
      expect(D.count(D.applyFilters(all(), cols, { minIntensity: 5 }))).toBe(5000);
      const roi = D.count(D.applyFilters(all(), cols, { roi: [0, 200, -200, 200] }));
      expect(roi > 0 && roi < n).toBe(true);
      expect(D.count(D.applyFilters(all(), { x: xs, y: ys }, { minIntensity: 5 }))).toBe(n);
    });
  });

  describe('rectify', () => {
    // a Loomy-like deformed-cylinder TV camera looking along vehicle +x
    const cam = { id: 'tv', image_size: [2304, 1280], R: [[0, 0, 1], [-1, 0, 0], [0, -1, 0]], t: [1.5, 0, 1.6],
      intrinsics: { fu: 420, fv: 420, u0: 1152, v0: 640, cut_angle: 0.5 } };
    it('virtual pinhole: square pixels, FOV clamped to the native one', () => {
      const v = RX.virtualPinhole(cam, { fovDeg: 100, width: 960 });
      expect(v.image_size[0]).toBe(960);
      expect(v.intrinsics.model).toBe('pinhole');
      expect(v.intrinsics.fx).toBeCloseTo(v.intrinsics.fy, 1e-9);
      expect(v.hfovDeg).toBeCloseTo(100, 1e-6);
      const wide = RX.virtualPinhole(cam, { fovDeg: 160, width: 960 });
      expect(wide.hfovDeg <= 160 + 1e-9).toBe(true);
    });
    it('straight 3D lines are straight in the rectified image, curved in the native one', () => {
      const v = RX.virtualPinhole(cam, { fovDeg: 90, width: 960 });
      /** @type {Array<[number, number]>} */ const nat = [];
      /** @type {Array<[number, number]>} */ const rect = [];
      for (let k = 0; k <= 20; k++) {
        const p = [12, -8 + (16 * k) / 20, 3.0];        // a horizontal edge 12 m ahead, 1.4 m above the camera
        const a = G.projectCylindrical(p, cam), b = G.projectCylindrical(p, v);
        nat.push([a.u, a.v]);
        rect.push([b.u, b.v]);
      }
      expect(RX.lineResidual(rect) < 1e-6 * 960).toBe(true);
      expect(RX.lineResidual(nat)).toBeGreaterThan(5);
    });
    it('the warp samples the native pixel of the same ray', () => {
      const v = RX.virtualPinhole(cam, { fovDeg: 90, width: 960 });
      const p = [15, 2, 1.0];
      const a = G.projectCylindrical(p, cam), b = G.projectCylindrical(p, v);
      const [su, sv] = RX.sourceUV(b.u, b.v, v);
      expect(su).toBeCloseTo(a.u, 1e-3);
      expect(sv).toBeCloseTo(a.v, 1e-3);
      const map = RX.buildMap(v, 48, 24);
      expect(map.length).toBe(48 * 24 * 2);
      expect(Number.isFinite(map[2 * (12 * 48 + 24)])).toBe(true);      // the centre sees the native image
    });
    it('pinhole intrinsics go through geometry.cameraUV', () => {
      const [u, v] = G.cameraUV(1, 0.5, 10, { model: 'pinhole', fx: 100, fy: 100, cx: 50, cy: 40, fu: 0, fv: 0, u0: 0, v0: 0 });
      expect(u).toBeCloseTo(60, 1e-9);
      expect(v).toBeCloseTo(45, 1e-9);
    });
  });
}
