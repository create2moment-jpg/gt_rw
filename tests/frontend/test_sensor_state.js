// @ts-check
/** Sensor state in the player: requests, "unknown" cells, camera ranking, points in the box, claim check, the API client with a stubbed fetch
 *  (sensor_state_logic.js, sensor_state_api.js); colour modes, filters, pairing, ego path (sensor_state_model.js); names (sensor_state_facts.js); box drawing helpers. */
import { describe, it, expect } from './runner.js';

const CAM = (/** @type {string} */ id, /** @type {number} */ yawSign) => ({
  id, image_size: [1000, 600], intrinsics: { fu: 500, fv: 500, u0: 500, v0: 300 },
  // camera looks along +x (front) or -x (rear); camera x = right, y = down
  R: yawSign > 0 ? [[0, 0, 1], [-1, 0, 0], [0, -1, 0]] : [[0, 0, -1], [1, 0, 0], [0, -1, 0]], t: [0, 0, 1.5],
});

/** @param {any} base */
export async function register(base) {
  const L = await import(base + 'js/tabs/ext/sensor_state_logic.js');
  const A = await import(base + 'js/tabs/ext/sensor_state_api.js');
  const M = await import(base + 'js/tabs/ext/sensor_state_model.js');
  const F = await import(base + 'js/tabs/ext/sensor_state_facts.js');
  const D = await import(base + 'js/components/ext/boxDraw.js');
  const PB = await import(base + 'js/core/playback.js');

  describe('sensor state requests', () => {
    it('the rows query carries sort, paging and repeated filters', () => {
      const q = L.rowsQuery({ version: 'v', cols: ['a', 'b'], filters: [{ column: 'a', op: 'ge', value: '1' }, { column: 'b', op: 'known' }], sort: 'a', dir: 'desc', offset: 100 });
      expect(JSON.stringify(q)).toBe('[["version","v"],["cols","a,b"],["f","a:ge:1"],["f","b:known"],["sort","a"],["dir","desc"],["offset","100"],["limit","100"]]');
    });
    it('a header click cycles ascending, descending, off', () => {
      let s = L.nextSort({}, 'a');
      expect(JSON.stringify(s)).toBe('{"sort":"a","dir":"asc"}');
      s = L.nextSort(s, 'a');
      expect(s.dir).toBe('desc');
      expect(L.nextSort(s, 'a').sort).toBe('');
      expect(L.nextSort(s, 'b').sort).toBe('b');
    });
    it('arrow keys move the selection inside the page', () => {
      expect(L.keyStep('ArrowDown')).toBe(1);
      expect(L.keyStep('x')).toBe(0);
      expect(L.moveIndex(-1, 1, 5)).toBe(0);
      expect(L.moveIndex(4, 1, 5)).toBe(4);
      expect(L.moveIndex(2, -10, 5)).toBe(0);
      expect(L.moveIndex(0, 1, 0)).toBe(-1);
    });
  });

  describe('sensor state cells', () => {
    const col = { name: 'speed_m_s', type: 'real', group: 'object_motion', level: 'object', unit: 'm/s', meaning: '', unknown_share: 0.2, not_computed: false, reason_column: 'speed_status' };
    it('a missing value is "unknown", never 0, and says why', () => {
      expect(L.formatCell(null, col)).toBe('unknown');
      expect(L.formatCell(undefined, col)).toBe('unknown');
      expect(L.formatCell(NaN, col)).toBe('unknown');
      expect(L.formatCell(0, col)).toBe('0.000');
      expect(L.unknownReason(col, { speed_status: 'no_track' })).toBe('speed_status is no_track');
      expect(/does not compute/.test(L.unknownReason({ ...col, not_computed: true }, {}))).toBe(true);
      expect(/every row/.test(L.unknownReason({ ...col, reason_column: null, unknown_share: 1 }, {}))).toBe(true);
    });
    it('numbers keep useful digits and long keys are shortened', () => {
      expect(L.formatCell(12.345, col)).toBe('12.35');
      expect(L.formatCell(7, { ...col, type: 'int' })).toBe('7');
      expect(L.formatCell('a'.repeat(64), { ...col, type: 'text' })).toBe('aaaaaaaa…');
      expect(L.formatCell(true, col)).toBe('yes');
    });
    it('facts of an object: unknown ones carry the reason', () => {
      const g = L.factGroups({ groups: [{ group: 'object', level: 'object', facts: [{ name: 'x_m', value: 1.5, unit: 'm', unknown: false }, { name: 'speed', value: null, unknown: true, reason: 'no_track' }] }] });
      expect(g[0].facts[0].text).toBe('1.50');
      expect(g[0].facts[1].text).toBe('unknown');
      expect(g[0].facts[1].reason).toBe('no_track');
      expect(L.factGroups(null).length).toBe(0);
    });
  });

  describe('sensor state scene', () => {
    it('the camera that sees the box comes first', () => {
      const b = { center: [20, 0, 0.8], size: [4, 2, 1.6], yaw: 0 };
      const r = L.rankCameras(b, [CAM('rear', -1), CAM('front', 1)]);
      expect(r[0].id).toBe('front');
      expect(r[0].sees).toBe(true);
      expect(r[1].sees).toBe(false);
      expect(L.rankCameras(null, [CAM('a', 1)])[0].sees).toBe(false);
    });
    it('points inside the box are counted exactly and with the store margin and ground clearance', () => {
      const box = { center: [0, 0, 1], size: [4, 2, 2], yaw: 0 };
      // inside; inside; in the margin only (x 2.05); near the ground (z 0.1 above the bottom -> below the 0.15 clearance); far away
      const pts = { x: [0, 1.5, 2.05, 0, 30], y: [0, 0.5, 0, 0, 0], z: [1, 1.5, 1, 0.1, 1] };
      const r = L.pointsInBox(pts, box, { margin: 0.1, clearance: 0.15, z: true });
      expect(r.count).toBe(3);                       // the exact box holds points 0, 1 and the one at z 0.1 (inside the drawn box)
      expect(r.ruleCount).toBe(3);                   // margin adds point 2, clearance drops point 3
      expect(r.inside[3]).toBe(1);
      expect(r.ruleMask[3]).toBe(0);
      expect(r.ruleMask[2]).toBe(1);
      expect(r.inside[2]).toBe(0);
      expect(L.pointsInBox(pts, box).ruleCount).toBe(null);
    });
    it('a rotated box is respected', () => {
      const box = { center: [0, 0, 0], size: [4, 1, 1], yaw: Math.PI / 2 };   // long side along y
      const r = L.pointsInBox({ x: [0, 1.5], y: [1.8, 0], z: [0, 0] }, box);
      expect(r.inside.join()).toBe('1,0');
    });
    it('radar counts ignore height', () => {
      const box = { center: [0, 0, 1], size: [4, 2, 1], yaw: 0 };
      expect(L.pointsInBox({ x: [0], y: [0], z: [30] }, box, { margin: 0.3, z: false }).ruleCount).toBe(1);
    });
  });

  describe('sensor state claim check', () => {
    it('equal counts match; a difference is shown with both numbers and the known reasons', () => {
      const ok = L.claimCheck('lidar', 5, { count: 5, ruleCount: 5 }, { margin: 0.1, clearance: 0.15 });
      expect(ok.match).toBe(true);
      expect(ok.reasons.length).toBe(0);
      const d = L.claimCheck('lidar', 8, { count: 5, ruleCount: 8 }, { margin: 0.1, clearance: 0.15 }, { shown: 100, total: 400 });
      expect(d.match).toBe(false);
      expect(/stored 8/.test(d.text)).toBe(true);
      expect(/drawn inside the box 5/.test(d.text)).toBe(true);
      expect(/same as stored/.test(d.text)).toBe(true);
      const why = d.reasons.join(' ');
      expect(/enlarged by 0.1 m/.test(why)).toBe(true);
      expect(/0.15 m above the box bottom/.test(why)).toBe(true);
      expect(/100 of 400/.test(why)).toBe(true);
    });
    it('an unknown stored count is shown as unknown and the points are not hidden', () => {
      const r = L.claimCheck('radar', null, { count: 3, ruleCount: 3 }, { margin: 0.3 });
      expect(r.match).toBe(null);
      expect(/unknown/.test(r.text)).toBe(true);
      expect(/3/.test(r.text)).toBe(true);
      expect(/not loaded/.test(L.claimCheck('lidar', 4, null, null).text)).toBe(true);
    });
    it('the margin and clearance come from the group that holds the claim', () => {
      const p = L.ruleParams([{ group: 'object_lidar', columns: ['lidar_points'], params: { margin_m: 0.1, ground_clearance_m: 0.15 } }, { group: 'object_radar', columns: ['radar_points'], params: { margin_m: 0.3 } }], 'radar_points');
      expect(p.margin).toBe(0.3);
      expect(p.clearance).toBe(undefined);
    });
  });

  describe('sensor state api client', () => {
    it('sends keys only, as GET, and turns the backend message into the error', async () => {
      /** @type {string[]} */ const seen = [];
      const f = /** @type {any} */ (async (/** @type {string} */ url, /** @type {any} */ init) => {
        seen.push(`${init.method} ${url}`);
        if (url.includes('/rows')) return { ok: false, status: 400, statusText: 'Bad', text: async () => JSON.stringify({ error: { code: 'bad_request', message: 'there is no column foo' } }) };
        return { ok: true, status: 200, json: async () => ({ enabled: true }) };
      });
      const api = new A.SensorStateApi('http://127.0.0.1:1/', f);
      expect(JSON.stringify(await api.status())).toBe('{"enabled":true}');
      let msg = '';
      try { await api.rows([['f', 'foo:eq:1']]); } catch (e) { msg = /** @type {any} */ (e).message; }
      expect(msg).toBe('there is no column foo');
      expect(seen[0]).toBe('GET http://127.0.0.1:1/api/x/sensor_state');
      expect(seen[1]).toBe('GET http://127.0.0.1:1/api/x/sensor_state/rows?f=foo%3Aeq%3A1');
    });
  });

  describe('sensor state colours', () => {
    const vis = M.MODES.find((/** @type {any} */ m) => m.id === 'visibility');
    const road = M.MODES.find((/** @type {any} */ m) => m.id === 'road');
    it('every pair of category colours and the unknown grey stays apart, also for colour-blind eyes', () => {
      for (const th of ['dark', 'light']) {
        const list = [...M.PALETTE[th], M.UNKNOWN_COLOR[th]].map(linear);
        for (const kind of ['normal', 'protan', 'deutan', 'tritan']) {
          let worst = 1e9;
          for (let i = 0; i < list.length; i++) for (let j = 0; j < i; j++) worst = Math.min(worst, distance(see(list[i], kind), see(list[j], kind)));
          expect(`${th} ${kind} ${worst >= (kind === 'normal' ? 13 : 8) ? 'ok' : worst.toFixed(1)}`).toBe(`${th} ${kind} ok`);
        }
      }
    });
    it('a mode never uses one colour for two categories', () => {
      for (const m of M.MODES) expect(new Set(m.cats.map((/** @type {any} */ c) => c.color)).size).toBe(m.cats.length);
    });
    it('unknown has its own look and is never a category or a number', () => {
      for (const row of [null, {}, { camera_visibility: null }]) {
        const l = M.boxLook(vis, row, 'dark');
        expect(`${l.unknown} ${l.id} ${l.color}`).toBe(`true ? ${M.UNKNOWN_COLOR.dark}`);
      }
      const n = { id: 'n:x', label: 'x', columns: ['x'] };
      expect(M.boxLook(n, { x: null }, 'dark', [0, 1]).unknown).toBe(true);
      expect(M.boxLook(n, { x: 0 }, 'dark', [0, 1]).unknown).toBe(false);
      expect(M.boxLook(vis, { camera_visibility: 'new_value' }, 'dark').id).toBe('new_value');      // named, but no made-up colour
    });
    it('the lane is a category only along our road; a car across it has none', () => {
      const id = (/** @type {any} */ r) => M.categoryOf(road, r).id;
      expect([id({ road_place: 'lane', lane_rel: 0 }), id({ road_place: 'lane', lane_rel: 2 }), id({ road_place: 'lane', lane_rel: -1 }), id({ road_place: 'across', lane_rel: null }), id({ road_place: 'lane', lane_rel: null })].join()).toBe('own,left,right,across,?');
    });
    it('the legend keeps its order, shows zero counts, and unknown only when there is some', () => {
      const l = M.legendOf(vis, [{ camera_visibility: 'visible' }, { camera_visibility: 'visible' }]);
      expect(l.map((/** @type {any} */ e) => e.count).join()).toBe('2,0,0,0');
      expect(M.legendOf(vis, [{ camera_visibility: 'hidden_by_other' }]).some((/** @type {any} */ e) => e.id === 'hidden_by_other')).toBe(true);       // older stores have it
      expect(M.legendOf(vis, [null]).pop().id).toBe('?');
    });
    it('the store decides which modes exist; every number of an object can colour', () => {
      const c = (/** @type {string} */ name, type = 'real', level = 'object') => ({ name, type, level, unit: 'm' });
      expect(M.modesFor([c('seen_by', 'text'), c('distance_m'), c('x_m'), c('ego_speed_m_s', 'real', 'frame')]).map((/** @type {any} */ m) => m.id).join()).toBe('seen_by,n:distance_m');
    });
  });

  describe('sensor state filters', () => {
    it('legend, facets and range become the filters the backend understands, and the page agrees with them', () => {
      const s = { facets: { road: 'left', class: 'Car', visibility: '' }, range: { column: 'distance_m', min: '', max: '40' } };
      const f = M.activeFilters(s, M.MODES);
      expect(f.map(L.filterText).join('|')).toBe('road_place:eq:lane|lane_rel:gt:0|class:eq:Car|distance_m:le:40');
      const row = { road_place: 'lane', lane_rel: 1, class: 'Car', distance_m: 40 };
      const all = (/** @type {any} */ r) => f.every((/** @type {any} */ x) => M.passes(r, x));
      expect(all(row)).toBe(true);
      expect(all({ ...row, distance_m: null })).toBe(false);          // unknown is not "at most 40 m"
      expect(all({ ...row, lane_rel: -1 })).toBe(false);
      expect(M.passes({ a: true }, { column: 'a', op: 'eq', value: 'true' })).toBe(true);
      expect(M.passes({ a: null }, { column: 'a', op: 'unknown' })).toBe(true);
      expect(M.activeFilters({ facets: { road: '?' }, range: { column: '', min: '', max: 'x' } }, M.MODES).map(L.filterText).join()).toBe('road_place:unknown');
    });
    it('unknown values sort last in both directions', () => {
      const r = [{ a: 2 }, { a: null }, { a: 1 }];
      expect(M.sortRows(r, 'a', 'asc').map((/** @type {any} */ x) => x.a).join()).toBe('1,2,');
      expect(M.sortRows(r, 'a', 'desc').map((/** @type {any} */ x) => x.a).join()).toBe('2,1,');
    });
  });

  describe('sensor state on a recording', () => {
    const facts = M.indexFacts({ columns: ['object_key', 'frame_index', 'track_id', 'x_m', 'y_m'], rows: [['a0', 0, '9007199254740993', 10, 0], ['b0', 0, null, 5, 5], ['a2', 2, '9007199254740993', 12, 0]] });
    it('boxes and rows meet by the original track number, without one by the same place', () => {
      const gts = [{ id: 7, source_track_id: '9007199254740993', center: [10.4, 0, 1] }, { id: 8, source_track_id: null, center: [5.01, 5, 1] }, { id: 9, source_track_id: 'x', center: [50, 0, 1] }];
      const p = M.pairRows(gts, facts.byFrame.get(0));
      expect([p.rowOf.get(7).object_key, p.rowOf.get(8).object_key, p.rowOf.has(9), p.gtOf.get('b0')].join()).toBe('a0,b0,false,8');
    });
    it('the extension of the path is separate from the path, short, follows the curve, and is absent for older stores', () => {
      const E = { min_m: 12, max_m: 60, time_s: 1.5, turn_deg: 10, path_min_m: 2 };
      const line = [0, 1, 2].map((i) => ({ ego_x_m: i * 5, ego_y_m: 0, ego_yaw_deg: 0, frame_time_ns: i * 5e8 }));       // 10 m/s: 15 m
      const x = M.extensions(line, E);
      const last = (/** @type {number[][]} */ l) => l[l.length - 1].map((v) => Math.round(v * 10) / 10 + 0).join();
      expect(`${last(x.after)} ${last(x.before)}`).toBe('25,0 -15,0');
      const p = M.pathInFrame(line, 1, x);
      expect(`${p.points.length} ${last(p.points)} ${last(p.after)}`).toBe('3 5,0 20,0');                             // the driven path itself is not longer
      const bend = [0, 1, 2].map((i) => ({ ego_x_m: 100 * Math.sin(i * 0.05), ego_y_m: 100 * (1 - Math.cos(i * 0.05)), ego_yaw_deg: (i * 0.05 * 180) / Math.PI, frame_time_ns: i * 5e8 }));   // radius 100 m
      expect(M.extensions(bend, E).after.every((/** @type {number[]} */ q) => Math.abs(Math.hypot(q[0], q[1] - 100) - 100) < 0.05)).toBe(true);
      const stand = [0, 1].map((i) => ({ ego_x_m: 0, ego_y_m: 0, ego_yaw_deg: 90, frame_time_ns: i * 5e8 }));
      expect(last(M.extensions(stand, E).after)).toBe('0,12');
      expect(M.extensions(line, null).after.length + M.extensions([], E).after.length).toBe(0);
    });
    it('a value on the extension is dashed where the mode rests on the path, not elsewhere', () => {
      const get = (/** @type {string} */ id, /** @type {any} */ row) => !!M.boxLook(M.MODES.find((/** @type {any} */ m) => m.id === id), row, 'dark').dash;
      const row = { road_place: 'lane', lane_rel: 0, in_ego_path: true, seen_by: 'radar', path_beyond_m: 3.7 };
      expect([get('road', row), get('in_path', row), get('seen_by', row), get('road', { ...row, path_beyond_m: 0 }), get('road', { ...row, path_beyond_m: null })].join()).toBe('true,true,false,false,false');
    });
    it('a track has a gap where it has no label', () => {
      expect(M.trackSeries(facts, '9007199254740993', [0, 1, 2]).map((/** @type {any} */ r) => (r ? r.object_key : '-')).join()).toBe('a0,-,a2');
    });
    it('the ego path turns into the axes of the frame and ends with the recording', () => {
      const poses = [{ ego_x_m: 0, ego_y_m: 0, ego_yaw_deg: 90 }, { ego_x_m: 0, ego_y_m: 5, ego_yaw_deg: 90 }, { ego_x_m: -1, ego_y_m: 10, ego_yaw_deg: 90 }];
      const p = M.pathInFrame(poses, 1);
      expect(p.here).toBe(1);
      expect(p.points.map((/** @type {number[]} */ q) => q.map((v) => Math.round(v) + 0).join()).join(' ')).toBe('-5,0 0,0 5,1');      // forward along the path, the bend is to the left
      const b = M.band(p.points.slice(p.here), 1.75);
      expect(b.mid[b.mid.length - 1].map((/** @type {number} */ v) => Math.round(v)).join()).toBe('5,1');                          // never extended
      expect(b.left.every((/** @type {number[]} */ l, /** @type {number} */ i) => Math.abs(Math.hypot(l[0] - b.right[i][0], l[1] - b.right[i][1]) - 3.5) < 1e-6)).toBe(true);
      expect(M.pathInFrame([{ ego_x_m: null, ego_y_m: null, ego_yaw_deg: null }], 0)).toBe(null);
      expect(M.band([[0, 0], [0, 0]], 1).mid.length).toBe(0);
    });
  });

  describe('sensor state names', () => {
    it('a meaning of the store wins; an unlisted fact keeps its stored name', () => {
      expect(F.factMeaning('radar_points', 'From the store.').startsWith('From the store.')).toBe(true);
      expect(F.factName('brand_new_fact')).toBe('brand new fact');
      expect(F.factName('constructor')).toBe('constructor');
      expect(F.fullName('radar_points', 'object_radar')).toBe('radar points');
      expect([F.laneText(0), F.laneText(1), F.laneText(-2), F.laneText(null)].join('|')).toBe('our lane|next lane to the left|2 lanes to the right|no lane');
    });
  });

  describe('box drawing helpers', () => {
    const sq = (/** @type {number} */ x, /** @type {number} */ s) => /** @type {any} */ ([[x, 0], [x + s, 0], [x + s, s], [x, s], [x + s / 2, s / 2]]);
    it('a click inside nested boxes picks the smaller one', () => {
      const list = [{ hull: D.hull(sq(0, 100)), pick: 'big' }, { hull: D.hull(sq(40, 20)), pick: 'small' }];
      expect(list[0].hull.length).toBe(4);
      expect([D.pickHull(list, 50, 10), D.pickHull(list, 90, 90), D.pickHull(list, 150, 50)].join()).toBe('small,big,');
    });
  });

  describe('buffering before playing', () => {
    it('loads just enough frames to reach the end without a stop', () => {
      expect(PB.framesToBuffer(9, 100, 467)).toBe(1);                // loading is much faster than playing
      expect(PB.framesToBuffer(9, 1000, 467) >= 7).toBe(true);       // slow: most of them first
      expect(PB.framesToBuffer(3, 5000, 467)).toBe(3);               // never more than there are
      expect(PB.framesToBuffer(9, 1000, 0)).toBe(1);                 // speed "max": no slots to keep
    });
  });
}

// ---- colour distance as colour-blind eyes see it (Machado 2009, severity 1; OKLab distance x 100)
/** @param {string} hex */
function linear(hex) {
  return [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255).map((v) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4));
}
/** @type {Record<string, number[][]>} */
const EYES = {
  protan: [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]],
  deutan: [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.01182, 0.04294, 0.968881]],
  tritan: [[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.3039]],
};
const mul = (/** @type {number[][]} */ m, /** @type {number[]} */ v) => m.map((r) => r[0] * v[0] + r[1] * v[1] + r[2] * v[2]);
/** @param {number[]} c linear RGB @param {string} kind */
function see(c, kind) {
  const v = EYES[kind] ? mul(EYES[kind], c).map((x) => Math.min(1, Math.max(0, x))) : c;
  const l = mul([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]], v).map(Math.cbrt);
  return mul([[0.2104542553, 0.793617785, -0.0040720468], [1.9779984951, -2.428592205, 0.4505937099], [0.0259040371, 0.7827717662, -0.808675766]], l);
}
const distance = (/** @type {number[]} */ a, /** @type {number[]} */ b) => 100 * Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
