// @ts-check
/**
 * Result layers: pure logic (js/tabs/ext/result_layers_logic.js) and the strip helpers (result_layers_strip.js) on a hand-made contract fixture.
 *
 * Fixture (3 frames, 10 labels, 3 layers A, B, C; limits A 0.5, B 0.5, C 0.4; C floor 0.3, C did not evaluate frame 2):
 *   labels   L0 car f0 | L1 car f0 | L2 ped f0 | L3 car f1 | L4 car f1 | L5 car f1 (ignore) | L6 car f2 | L7 ped f2 | L8 car f0 | L9 car f2
 *   A  evaluated f0 f1 f2   L0 hit .9, L1 low .4, L2 hit .7, L3 hit .5 (= limit), L4 none, L5 ignored (box .9), L6 hit .95, L7 none, L8 hit .9, L9 none
 *      false boxes: f0 c100 .8, f1 c101 .6
 *   B  evaluated f0 f1 f2   L0 hit .6, L1 hit .8, L2 none, L3 low .3, L4 hit .7, L6 low .45, L7 hit .9, L8 hit .8, L9 none
 *      false boxes: f0 c100 .9, f1 c102 .55, f2 c103 .5 (= limit)
 *   C  evaluated f0 f1      L0 low .35, L1 hit .9, L2 unsupported (box .8 is out), L3 hit .6, L4 hit .5, L8 hit .7; L6 L7 L9 not evaluated
 *      false boxes: f0 c100 .85, f1 c101 .45
 * Hand counts at the limits above, own range:    A tp 5 fn 4 fp 2 | B tp 5 fn 4 fp 3 | C tp 4 fn 1 fp 2
 * Hand counts on the common ground (f0 f1; labels L0 L1 L3 L4 L8): A tp 3 fn 2 fp 2 | B tp 4 fn 1 fp 2 | C tp 4 fn 1 fp 2
 */
import { describe, it, expect } from './runner.js';

/** @param {{f: number, l?: number, s: number, c?: number, x?: number, y?: number, yaw?: number, sup?: number}[]} rows */
function boxCols(rows) {
  const col = (/** @type {(r: any, i: number) => any} */ g) => rows.map(g);
  return {
    key: col((r, i) => `p${i}`), frame: col((r) => r.f), class: col(() => 'car'), score: col((r) => r.s), x: col((r) => r.x ?? 0), y: col((r) => r.y ?? 0), z: col(() => 0),
    l: col(() => 4), w: col(() => 2), h: col(() => 1.6), yaw: col((r) => r.yaw ?? 0), track: col(() => -1), label: col((r) => r.l ?? -1), cluster: col((r) => r.c ?? -1), supported: col((r) => r.sup ?? 1),
  };
}

const INFOS = [
  { id: 'A', name: 'Model A', slot: 0, line: 'solid', score_floor: 0.05, release_score: 0.5, role: 'online' },
  { id: 'B', name: 'Model B', slot: 1, line: 'dashed', score_floor: 0.05, release_score: 0.5, role: 'offline' },
  { id: 'C', name: 'Model C', slot: 2, line: 'dotted', score_floor: 0.3, release_score: { car: 0.4, ped: 0.6 } },
];
const LIM = [0.5, 0.5, 0.4];
const ALL = 7;

function fixture() {
  const labels = {
    object_key: ['o0', 'o1', 'o2', 'o3', 'o4', 'o5', 'o6', 'o7', 'o8', 'o9'],
    frame: [0, 0, 0, 1, 1, 1, 2, 2, 0, 2],
    class: ['car', 'car', 'ped', 'car', 'car', 'car', 'car', 'ped', 'car', 'car'],
    track: [1, 2, 3, 1, 2, 4, 1, 3, 5, 5], ignore: [0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
    x: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], y: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], yaw: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  };
  labels.x[0] = 0; labels.y[0] = 0; labels.yaw[0] = 0;
  const A = [
    { f: 0, l: 0, s: 0.9, x: 3, y: 4, yaw: 0.2 }, { f: 0, l: 1, s: 0.4 }, { f: 0, l: 2, s: 0.7 }, { f: 0, s: 0.8, c: 100, x: 10, y: 0, yaw: 3.1 },
    { f: 1, l: 3, s: 0.5 }, { f: 1, l: 5, s: 0.9 }, { f: 1, s: 0.6, c: 101 }, { f: 2, l: 6, s: 0.95 }, { f: 0, l: 8, s: 0.9 },
  ];
  const B = [
    { f: 0, l: 0, s: 0.6, x: 3, y: 0, yaw: 0.5 }, { f: 0, l: 1, s: 0.8 }, { f: 0, s: 0.9, c: 100, x: 13, y: 4, yaw: -3.1 }, { f: 1, l: 3, s: 0.3 }, { f: 1, l: 4, s: 0.7 },
    { f: 1, s: 0.55, c: 102 }, { f: 2, l: 6, s: 0.45 }, { f: 2, l: 7, s: 0.9 }, { f: 2, s: 0.5, c: 103 }, { f: 0, l: 8, s: 0.8 },
  ];
  const C = [
    { f: 0, l: 0, s: 0.35 }, { f: 0, l: 1, s: 0.9 }, { f: 0, s: 0.85, c: 100, x: 10, y: 0, yaw: 3.0 }, { f: 0, l: 2, s: 0.8 }, { f: 1, l: 3, s: 0.6 },
    { f: 1, l: 4, s: 0.5 }, { f: 1, s: 0.45, c: 101 }, { f: 0, l: 8, s: 0.7 },
  ];
  const sup = (/** @type {number[]} */ off) => labels.frame.map((_, l) => (off.includes(l) ? 0 : 1));
  return {
    version: 1, recording_key: 'K', distance: 2, truncated: false,
    frames: [0, 1, 2].map((i) => ({ frame_key: `f${i}`, index: i, time_ns: i * 100_000_000 })),
    labels,
    layers: {
      A: { evaluated: [1, 1, 1], boxes: boxCols(A), label_state: { supported: sup([]) } },
      B: { evaluated: [1, 1, 1], boxes: boxCols(B), label_state: { supported: sup([]) } },
      C: { evaluated: [1, 1, 0], boxes: boxCols(C), label_state: { supported: sup([2]) } },
    },
  };
}

/** Label-free fixture: 2 frames, 3 layers, clusters only. f0 c1 (A B C) c2 (A C); f1 c3 (A B) c4 (B). */
function freeFixture() {
  const mk = (/** @type {any[]} */ rows) => ({ evaluated: [1, 1], boxes: boxCols(rows), label_state: { supported: [] } });
  return {
    frames: [{ frame_key: 'g0', index: 0 }, { frame_key: 'g1', index: 1 }], labels: { object_key: [], frame: [], class: [], track: [], ignore: [] },
    layers: {
      A: mk([{ f: 0, s: 0.9, c: 1 }, { f: 0, s: 0.8, c: 2 }, { f: 1, s: 0.7, c: 3 }, { f: 1, s: 0.2, c: 4 }]),
      B: mk([{ f: 0, s: 0.6, c: 1 }, { f: 1, s: 0.5, c: 3 }, { f: 1, s: 0.9, c: 4 }]),
      C: mk([{ f: 0, s: 0.9, c: 1 }, { f: 0, s: 0.7, c: 2 }]),
    },
  };
}

/** @param {any} row */
const pr = (row) => [row.tp, row.fn, row.fp];

/** @param {string} base */
export async function register(base) {
  const logicOfScene = await import(base + 'js/tabs/ext/result_layers_logic.js');
  const L = await import(base + 'js/tabs/ext/result_layers_logic.js');
  const S = await import(base + 'js/tabs/ext/result_layers_strip.js');
  const D = await import(base + 'js/tabs/ext/result_layers_draw.js');
  const mk = () => L.makeLayerSet(fixture(), INFOS);

  describe('result_layers.scene', () => {
    it('the boxes of the models replace the stored ones; our path and the lanes stay in every view, under the boxes', () => {
      const road = { bev: [{ kind: 'area' }], bands: ['band'], lines: ['centre'], ground: ['border'] };
      const own = { kind: 'box', pick: { type: 'gt', id: 1 }, tag: 'covered' }, asked = { kind: 'box', tag: 'asked for' };
      const s = logicOfScene.replaceBoxes({ bev: [...road.bev, own, asked], boxes: [own], cam: [own, asked], bands: road.bands, lines: ['centre', 'sight line'], ground: road.ground, road }, { bev: ['m'], boxes: ['m'], cam: ['m'] });
      expect(s).toEqual({ bev: [{ kind: 'area' }, 'm', asked], boxes: ['m'], cam: ['m', asked], bands: ['band'], lines: ['centre'], ground: ['border'], road });
      expect(logicOfScene.replaceBoxes({ bev: [], boxes: [], cam: [] }, { bev: [], boxes: [], cam: [] }).bands).toEqual([]);
    });
  });

  describe('result layers: layer set', () => {
    it('reads columns, per-frame index, floors and default limits', () => {
      const set = mk();
      expect(set.nFrames).toBe(3);
      expect(set.labels.n).toBe(10);
      expect(set.labelFree).toBe(false);
      expect(set.layers.map((l) => l.name)).toEqual(['Model A', 'Model B', 'Model C']);
      expect(set.layers.map((l) => l.floor)).toEqual([0.05, 0.05, 0.3]);
      expect(L.defaultLimits(set)).toEqual([0.5, 0.5, { base: 0.4, by: { car: 0.4, ped: 0.6 } }]);      // a limit per class stays one per class
      const a = set.layers[0];
      expect(a.n).toBe(9);
      expect(Array.from(a.order.slice(a.start[0], a.start[1])).sort()).toEqual([0, 1, 2, 3, 8]);  // boxes of frame 0 although stored out of order
      expect(a.pairBox[0]).toBe(0);
      expect(a.pairBox[4]).toBe(-1);
    });
    it('layer order follows infos; a missing layer is an empty layer that evaluated nothing', () => {
      const set = L.makeLayerSet(fixture(), [{ id: 'C' }, { id: 'Z' }, { id: 'A' }]);
      expect(set.layers.map((l) => l.id)).toEqual(['C', 'Z', 'A']);
      expect(set.layers[1].n).toBe(0);
      expect(Array.from(set.layers[1].evaluated)).toEqual([0, 0, 0]);
      expect(set.layers[1].floor).toBe(0);
    });
    it('without infos the layers follow the recording', () => {
      expect(L.makeLayerSet(fixture()).layers.map((l) => l.id)).toEqual(['A', 'B', 'C']);
    });
    it('a column of the wrong length is refused with a clear error', () => {
      const r = fixture();
      /** @type {any} */ (r.layers.A.boxes).score = [0.1];
      let msg = '';
      try { L.makeLayerSet(r, INFOS); } catch (e) { msg = String(/** @type {any} */ (e).message); }
      expect(msg.includes('boxes.score')).toBe(true);
    });
    it('mask helpers', () => {
      expect(L.maskOf([0, 2])).toBe(5);
      expect(L.popcount(7)).toBe(3);
      expect(L.hasBit(5, 1)).toBe(false);
      expect(L.bitsOf(6)).toEqual([1, 2]);
    });
  });

  describe('result layers: status under the limit', () => {
    it('labels: hit, score too low, nothing, ignored, unsupported, not evaluated (A, B, C)', () => {
      const ev = L.evaluate(mk(), LIM);
      const N = L.LABEL;
      expect(Array.from(ev.layers[0].label)).toEqual([N.HIT, N.MISS_LOW, N.HIT, N.HIT, N.MISS_NONE, N.IGNORED, N.HIT, N.MISS_NONE, N.HIT, N.MISS_NONE]);
      expect(Array.from(ev.layers[1].label)).toEqual([N.HIT, N.HIT, N.MISS_NONE, N.MISS_LOW, N.HIT, N.IGNORED, N.MISS_LOW, N.HIT, N.HIT, N.MISS_NONE]);
      expect(Array.from(ev.layers[2].label)).toEqual([N.MISS_LOW, N.HIT, N.UNSUPPORTED, N.HIT, N.HIT, N.IGNORED, N.NOT_EVAL, N.NOT_EVAL, N.HIT, N.NOT_EVAL]);
    });
    it('boxes: hit, false, below, out (ignored or unsupported pair)', () => {
      const ev = L.evaluate(mk(), LIM), X = L.BOX;
      expect(Array.from(ev.layers[0].box)).toEqual([X.HIT, X.BELOW, X.HIT, X.FALSE, X.HIT, X.OUT, X.FALSE, X.HIT, X.HIT]);
      expect(Array.from(ev.layers[1].box)).toEqual([X.HIT, X.HIT, X.FALSE, X.BELOW, X.HIT, X.FALSE, X.BELOW, X.HIT, X.FALSE, X.HIT]);
      expect(Array.from(ev.layers[2].box)).toEqual([X.BELOW, X.HIT, X.FALSE, X.OUT, X.HIT, X.HIT, X.FALSE, X.HIT]);
    });
    it('a score equal to the limit counts as found, and a false box at the limit counts as false', () => {
      const ev = L.evaluate(mk(), LIM);
      expect(ev.layers[0].label[3]).toBe(L.LABEL.HIT);        // A L3 .5 at limit .5
      expect(ev.layers[1].box[8]).toBe(L.BOX.FALSE);          // B c103 .5 at limit .5
    });
    it('moving a limit down turns a "score too low" into a hit, up turns hits into misses', () => {
      const set = mk();
      expect(L.evaluate(set, [0.35, 0.5, 0.4]).layers[0].label[1]).toBe(L.LABEL.HIT);
      const hi = L.evaluate(set, [0.96, 0.5, 0.4]);
      expect(Array.from(hi.layers[0].label).filter((s) => s === L.LABEL.HIT).length).toBe(0);
      expect(hi.layers[0].label[0]).toBe(L.LABEL.MISS_LOW);
      expect(hi.layers[0].box[3]).toBe(L.BOX.BELOW);          // the false box drops under the limit
    });
    it('a previous evaluation is reused for layers whose limit did not move', () => {
      const set = mk(), a = L.evaluate(set, LIM), b = L.evaluate(set, [0.3, 0.5, 0.4], a);
      expect(b.layers[1]).toBe(a.layers[1]);
      expect(b.layers[2]).toBe(a.layers[2]);
      expect(b.layers[0] === a.layers[0]).toBe(false);
    });
    it('no misses in a frame the layer did not evaluate', () => {
      const r = fixture();
      r.layers.A.evaluated = [1, 0, 1];
      const ev = L.evaluate(L.makeLayerSet(r, INFOS), LIM);
      expect(ev.layers[0].label[3]).toBe(L.LABEL.NOT_EVAL);
      expect(ev.layers[0].label[4]).toBe(L.LABEL.NOT_EVAL);
      expect(ev.layers[0].box[6]).toBe(L.BOX.OUT);
    });
  });

  describe('result layers: counts', () => {
    it('own range, hand counts', () => {
      const c = L.sequenceCounts(mk(), LIM, ALL, 'own');
      expect(c.scope).toBe('own');
      expect(c.ground).toBeNull();
      expect(c.rows.map(pr)).toEqual([[5, 4, 2], [5, 4, 3], [4, 1, 2]]);
      const [a, b, cc] = c.rows;
      expect(a.precision).toBeCloseTo(5 / 7);
      expect(a.recall).toBeCloseTo(5 / 9);
      expect(a.missLow).toBe(1);
      expect(a.missNone).toBe(3);
      expect(a.falseBoxes).toBe(2);
      expect(cc.labels).toBe(5);
      expect(cc.frames).toBe(2);
      expect([a.onlyHit, a.onlyMiss]).toEqual([2, 3]);       // only A: L2 L6 | only missed by A: L1 L4 L7
      expect([b.onlyHit, b.onlyMiss]).toEqual([1, 3]);       // only B: L7 | L2 L3 L6
      expect([cc.onlyHit, cc.onlyMiss]).toEqual([0, 1]);     // none | L0
    });
    it('common ground, hand counts', () => {
      const c = L.sequenceCounts(mk(), LIM, ALL, 'common');
      expect(c.rows.map(pr)).toEqual([[3, 2, 2], [4, 1, 2], [4, 1, 2]]);
      const [a, b, cc] = c.rows;
      expect(a.precision).toBeCloseTo(3 / 5);
      expect(a.recall).toBeCloseTo(3 / 5);
      expect(a.f1).toBeCloseTo(0.6);
      expect(b.precision).toBeCloseTo(4 / 6);
      expect(b.f1).toBeCloseTo(8 / 11);
      expect([a.onlyHit, a.onlyMiss]).toEqual([0, 2]);
      expect([b.onlyHit, b.onlyMiss]).toEqual([0, 1]);
      expect([cc.onlyHit, cc.onlyMiss]).toEqual([0, 1]);
      expect(a.labels).toBe(5);
      expect(a.frames).toBe(2);
    });
    it('limit moved down and up', () => {
      const set = mk();
      expect(pr(L.sequenceCounts(set, [0.35, 0.5, 0.4], ALL, 'own').rows[0])).toEqual([6, 3, 2]);     // L1 .4 now found
      const hi = L.sequenceCounts(set, [0.95, 0.5, 0.4], ALL, 'own').rows[0];                          // only L6 .95 (= limit) is found, the false boxes drop out
      expect(pr(hi)).toEqual([1, 8, 0]);
      expect(hi.precision).toBe(1);
      const top = L.sequenceCounts(set, [1.01, 0.5, 0.4], ALL, 'own').rows[0];
      expect(pr(top)).toEqual([0, 9, 0]);
      expect(top.precision).toBeNull();
      expect(top.recall).toBe(0);
      expect(top.f1).toBeNull();
    });
    it('common ground: frames, labels, floor and what was left out', () => {
      const g = L.commonGround(mk(), LIM, ALL);
      expect(Array.from(g.frames)).toEqual([1, 1, 0]);
      expect(Array.from(g.labels)).toEqual([1, 1, 0, 1, 1, 0, 0, 0, 1, 0]);      // L2 (C unsupported), L5 ignored, f2 labels out
      expect(g.floor).toBe(0.3);
      expect(g.left.frames).toBe(1);
      expect(g.left.labels).toBe(4);
      expect(g.left.labelsTotal).toBe(9);
      expect(g.left.byLayer).toEqual([{ layer: 0, notEvaluated: 0, unsupported: 0, falseBoxes: 0 }, { layer: 1, notEvaluated: 0, unsupported: 0, falseBoxes: 0 }, { layer: 2, notEvaluated: 1, unsupported: 1, falseBoxes: 0 }]);
    });
    it('common ground raises limits to the highest floor, selection narrows the ground', () => {
      const g = L.commonGround(mk(), [0.2, 0.2, 0.2], ALL);
      expect(g.limits).toEqual([0.3, 0.3, 0.3]);
      expect(g.ev.layers[0].label[1]).toBe(L.LABEL.HIT);                         // A L1 .4 >= .3
      const ab = L.commonGround(mk(), LIM, 3);                                    // A and B only: frame 2 comes back
      expect(Array.from(ab.frames)).toEqual([1, 1, 1]);
      expect(ab.floor).toBe(0.05);
      expect(ab.left.labels).toBe(0);
    });
    it('nothing selected leaves everything out', () => {
      const g = L.commonGround(mk(), LIM, 0);
      expect(Array.from(g.frames)).toEqual([0, 0, 0]);
      expect(L.sequenceCounts(mk(), LIM, 0, 'common').rows).toEqual([]);
    });
    it('empty layer: no frames, no labels, no ratios; with it selected the common ground is empty', () => {
      const set = L.makeLayerSet(fixture(), [...INFOS, { id: 'D', name: 'Empty' }]);
      const own = L.sequenceCounts(set, [...LIM, 0.5], 15, 'own').rows[3];
      expect(own.labels).toBe(0);
      expect(own.precision).toBeNull();
      expect(own.recall).toBeNull();
      const com = L.sequenceCounts(set, [...LIM, 0.5], 15, 'common');
      expect(com.rows.every((r) => r.labels === 0 && r.frames === 0)).toBe(true);
      expect(com.ground.left.frames).toBe(3);
    });
    it('equal scores everywhere: every label is found at the limit', () => {
      const r = fixture();
      for (const id of ['A', 'B', 'C']) r.layers[/** @type {'A'} */ (id)].boxes.score = r.layers[/** @type {'A'} */ (id)].boxes.score.map(() => 0.5);
      const rows = L.sequenceCounts(L.makeLayerSet(r, INFOS), [0.5, 0.5, 0.5], ALL, 'own').rows;
      expect(rows[0].tp).toBe(6);                                                 // A pairs L0 L1 L2 L3 L6 L8 (L5 is ignored): all found at the limit
      expect(rows[0].fn).toBe(3);
    });
    it('no labels in the sequence: label-free, counts are zero and every box above the limit is false by rule', () => {
      const set = L.makeLayerSet(freeFixture(), [{ id: 'A' }, { id: 'B' }, { id: 'C' }]);
      expect(set.labelFree).toBe(true);
      const c = L.sequenceCounts(set, [0.5, 0.5, 0.5], ALL, 'own');
      expect(c.rows[0].labels).toBe(0);
      expect(c.rows[0].recall).toBeNull();
      expect(c.rows[0].fp).toBe(3);                                               // every box above the limit is "false" by rule; the UI uses labelFreeSummary instead
    });
    it('is fast: 60 frames x 8 layers x 224 boxes, one limit moved', () => {
      const nF = 60, nB = 224, nLab = 150, frames = Array.from({ length: nF }, (_, i) => ({ frame_key: `f${i}`, index: i }));
      const lab = { object_key: /** @type {string[]} */ ([]), frame: /** @type {number[]} */ ([]), class: /** @type {string[]} */ ([]), track: /** @type {number[]} */ ([]), ignore: /** @type {number[]} */ ([]) };
      for (let i = 0; i < nLab; i++) { lab.object_key.push(`o${i}`); lab.track.push(i); lab.frame.push(i % nF); lab.class.push('car'); lab.ignore.push(0); }
      /** @type {any} */ const layers = {}, infos = [];
      for (let k = 0; k < 8; k++) {
        const rows = [];
        for (let f = 0; f < nF; f++) for (let j = 0; j < nB; j++) rows.push({ f, l: j < 2 ? ((f + j * nF) % nLab) : -1, s: ((f * 7 + j * 13 + k) % 100) / 100, c: f * 10 + (j % 5) });
        layers[`L${k}`] = { evaluated: new Array(nF).fill(1), boxes: boxCols(rows), label_state: { supported: new Array(nLab).fill(1) } };
        infos.push({ id: `L${k}`, score_floor: 0 });
      }
      const set = L.makeLayerSet({ frames, labels: lab, layers }, infos);
      const lim = new Array(8).fill(0.5);
      let ev = L.evaluate(set, lim);
      const t0 = performance.now();
      lim[3] = 0.4;
      ev = L.evaluate(set, lim, ev);
      L.sequenceCounts(set, lim, 255, 'own', ev);
      L.disagreements(set, ev, 255);
      for (let f = 0; f < nF; f++) L.frameDraw(set, ev, 255, f, 'diff');
      expect(performance.now() - t0).toBeLessThan(40);
    });
  });

  describe('result layers: drawing a frame', () => {
    it('normal: label with found-by mask, boxes of labels found by some, shared false boxes with count tag', () => {
      const set = mk(), ev = L.evaluate(set, LIM), d = L.frameDraw(set, ev, ALL, 0, 'normal');
      expect(d.evalMask).toBe(7);
      expect(d.labels.map((x) => [x.label, x.mask, x.evalMask, x.state, x.missLowMask])).toEqual([[0, 3, 7, 'some', 4], [1, 6, 7, 'some', 1], [2, 1, 3, 'some', 0], [8, 7, 7, 'all', 0]]);
      expect(d.boxes.map((b) => [b.layer, b.box, b.status])).toEqual([[0, 0, 0], [0, 2, 0], [0, 3, 1], [1, 0, 0], [1, 1, 0], [1, 2, 1], [2, 1, 0], [2, 2, 1]]);
      const shared = d.boxes.filter((b) => b.status === L.BOX.FALSE);
      expect(shared.every((b) => b.shared === 3 && b.mask === 7 && b.cluster === 100)).toBe(true);
    });
    it('the outline of a range: a circle cut by the sides of the grid, and why a label is not judged', () => {
      const p = L.rangeOutline({ all_m: 192, by_class: { Pedestrian: 60 }, grid: { x_min: -96, x_max: 192, y_min: -48, y_max: 48 } });
      const xs = p.map((q) => q[0]), ys = p.map((q) => q[1]);
      expect([Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)].map(Math.round)).toEqual([-96, 192, -48, 48]);
      expect(p.some(([x, y]) => Math.abs(x + 96) < 1e-6 && Math.abs(y - 48) < 1e-6)).toBe(true);     // the corner is there
      expect(p.every(([x, y]) => Math.hypot(x, y) < 192.001)).toBe(true);
      const round = L.rangeOutline({ all_m: 50, by_class: {} }, 1);
      expect(round.every(([x, y]) => Math.abs(Math.hypot(x, y) - 49) < 1e-6)).toBe(true);
      const front = L.rangeOutline({ all_m: 100, by_class: {}, grid: { x_min: 0, x_max: 128, y_min: -64, y_max: 64 } });
      expect(Math.min(...front.map((q) => q[0])) > -1e-6 && front.every((q) => q.every(Number.isFinite))).toBe(true);
      expect(L.rangeOutline(null)).toBe(null);
      const ly = { labelWhy: [0, 1, 2, 3], region: { classes: new Set(['PassengerCar']) } };
      expect([L.notJudgedWords(ly, 0, 'PassengerCar'), L.notJudgedWords(ly, 1, 'Animal'), L.notJudgedWords(ly, 2, 'PassengerCar'), L.notJudgedWords(ly, 3, 'PassengerCar')])
        .toEqual(['not counted', 'a class it does not know', 'in an ignore area of the labels', 'outside the range it is judged in']);
    });
    it('the tag "out of range": per model, only for the range, and it can be switched off', () => {
      const set = mk(), A = set.layers[0], B = set.layers[1];
      for (const ly of [A, B]) { ly.labelSupported[0] = 0; ly.labelWhy[0] = 3; }
      B.labelWhy[0] = 2;                                                  // for B it lies in an ignore area: no tag of B
      const ev = L.evaluate(set, LIM), at = (/** @type {any} */ o) => D.buildScene({ set, ev, mask: ALL, frame: 0, mode: 'normal', sel: null, theme: 'light', labelBox: (/** @type {number} */ l) => ({ center: [l, 0, 0], size: [4, 2, 1.6], yaw: 0 }),
        color: (/** @type {number} */ i) => `#00000${i}`, dash: () => undefined, ...o }).marks.flatMap((/** @type {any} */ m) => (m.far && m.far.length ? [[m.center[0], ...m.far]] : []));
      expect(at({ outside: true })).toEqual([[0, '#000000']]);
      expect(at({ outside: false })).toEqual([]);
      expect(at({ outside: true, mode: 'solo', solo: 1 })).toEqual([]);
      for (const scope of ['common', 'own']) expect(L.sequenceCounts(set, LIM, ALL, scope).rows.map((/** @type {any} */ r) => r.outside)).toEqual([1, 0, 0]);
    });
    it('brighter points, and the points of a box in words', async () => {
      const M = await import(`${base}js/tabs/ext/sensor_state_model.js`), one = new Uint32Array([M.packRGB([40, 50, 200])]);
      const ch = (/** @type {number} */ v) => [v & 255, (v >>> 8) & 255, (v >>> 16) & 255].sort((a, b) => a - b);
      expect(ch(M.brighten(one, 2, 'dark')[0])).toEqual([51, 64, 255]);        // the colour stays, no channel is cut
      expect(ch(M.brighten(one, 2, 'light')[0])).toEqual([0, 12, 190]);
      expect(M.brighten(one, 1, 'dark')).toBe(one);
      expect([M.countWords({ lidar_points: 37, radar_points: 120 }), M.countWords({ lidar_points: 0, radar_points: null }), M.countWords(null)]).toEqual(['L 37 · R 120', 'L 0', '']);
    });
    it('the ground truth has a colour of its own, automatic by itself', async () => {
      const C = await import(`${base}js/core/colors.js`);
      C.setGtColor('red');
      expect(C.SLOT_COLORS.light.includes(C.gtColor('light')) && C.SLOT_COLORS.dark.includes(C.gtColor('dark'))).toBe(true);
      C.setGtColor('no such colour');
      expect(!!C.gtColor('light')).toBe(false);
      C.setGtColor('auto');
      expect(!!C.gtColor('dark')).toBe(false);
    });
    it('under the name of a model: its config and checkpoint, the range it was judged in and its classes', () => {
      const meta = { config_name: 'gt_light', checkpoint_sha256: 'da391a8933fc' };
      expect(L.modelBeside({ name: 'full_run', meta })).toBe('gt_light · checkpoint da391a89');
      expect(L.modelBeside({ name: 'nightly_gt_light_v2', meta: { ...meta, training_run: 'sleepy_1', checkpoint_name: 'last.ckpt' } })).toBe('training sleepy_1, last.ckpt (da391a89)');
      expect(L.modelBeside({ name: 'night', meta })).toBe('');                // the name is made of both already
      expect(L.rangeWords({ judged: { all_m: 144, by_class: { Pedestrian: 60 }, grid: { x_min: -48, x_max: 144, y_min: -48, y_max: 48 } } })).toBe('144 m (Pedestrian 60 m), x -48 to 144 m, 48 m to each side');
      expect(L.rangeWords({ judged: { all_m: 100, by_class: {} } })).toBe('100 m');
      expect(`${L.rangeWords({})}|${L.classesOf({ limits: {} }).length}|${L.classesOf({ limits: { classes: ['b', 'a'] } })}`).toBe('|0|a,b');
    });
    it('GT and Predictions each on or off: with one model every box of it is drawn beside the labels, also the found ones', () => {
      const set = mk(), ev = L.evaluate(set, LIM);
      const at = (/** @type {number} */ mask, /** @type {any} */ o = {}) => D.buildScene({ set, ev, mask, frame: 0, mode: 'normal', sel: null, theme: 'light', labelBox: () => ({ center: [0, 0, 0], size: [4, 2, 1.6], yaw: 0 }),
        color: () => '#112233', dash: () => undefined, ...o });
      const n = (/** @type {any} */ s) => [s.draw.labels.length, s.draw.boxes.length, s.boxes.length, s.marks.length].join();
      expect(n(at(1))).toBe('4,4,8,5');                                   // A in frame 0: 4 labels; found L0, L2, L8 and one false box
      expect(n(at(1, { gt: false }))).toBe('4,4,4,1');                    // the boxes, and the mark of the false one
      expect(n(at(1, { pred: false }))).toBe('4,0,4,0');
      expect(n(at(1, { gt: false, pred: false }))).toBe('4,0,0,0');
      expect(at(ALL).draw.boxes.some((/** @type {any} */ b) => b.label === 8)).toBe(false);              // all three agree: only the label
      expect(at(ALL, { gt: false }).draw.boxes.filter((/** @type {any} */ b) => b.label === 8).length).toBe(3);
    });
    it('normal: a label missed by all is drawn as a label only; a false box of one layer has count 1', () => {
      const set = mk(), ev = L.evaluate(set, LIM), d = L.frameDraw(set, ev, ALL, 2, 'normal');
      const l9 = d.labels.find((x) => x.label === 9);
      expect(l9 && [l9.state, l9.mask, l9.evalMask]).toEqual(['none', 0, 3]);
      const f = d.boxes.filter((b) => b.status === L.BOX.FALSE);
      expect(f.map((b) => [b.layer, b.shared])).toEqual([[1, 1]]);
    });
    it('diff: hides what all agree on (all found, all false)', () => {
      const set = mk(), ev = L.evaluate(set, LIM), d = L.frameDraw(set, ev, ALL, 0, 'diff');
      expect(d.labels.map((x) => x.label)).toEqual([0, 1, 2]);                                // L8 found by all is hidden
      expect(d.boxes.every((b) => b.status === L.BOX.HIT)).toBe(true);                        // c100 false box is held by all three: hidden
      expect(d.boxes.length).toBe(5);
      const f1 = L.frameDraw(set, ev, ALL, 1, 'diff');
      expect(f1.boxes.filter((b) => b.status === L.BOX.FALSE).map((b) => [b.layer, b.cluster])).toEqual([[0, 101], [1, 102], [2, 101]]);
    });
    it('diff with one visible layer shows its false boxes (nothing to agree on)', () => {
      const set = mk(), ev = L.evaluate(set, LIM), d = L.frameDraw(set, ev, 2, 0, 'diff');
      expect(d.boxes.filter((b) => b.status === L.BOX.FALSE).length).toBe(1);
    });
    it('solo: one layer, all its hits and false boxes, own state of every label', () => {
      const set = mk(), ev = L.evaluate(set, LIM), d = L.frameDraw(set, ev, ALL, 0, 'solo', { solo: 1 });
      expect(d.labels.map((x) => [x.label, x.state, x.mask])).toEqual([[0, 'all', 2], [1, 'all', 2], [2, 'none', 0], [8, 'all', 2]]);
      expect(d.boxes.map((b) => [b.layer, b.box, b.status])).toEqual([[1, 0, 0], [1, 1, 0], [1, 2, 1], [1, 9, 0]]);
    });
    it('solo on a frame the layer did not evaluate: only the labels, not judged, flagged', () => {
      const set = mk(), ev = L.evaluate(set, LIM), d = L.frameDraw(set, ev, ALL, 2, 'solo', { solo: 2 });
      expect(d.notEvaluated).toBe(true);
      expect(d.boxes.length).toBe(0);
      expect(d.labels.map((x) => x.state)).toEqual(['open', 'open', 'open']);
    });
    it('a layer that did not evaluate the frame does not count in the mask', () => {
      const set = mk(), ev = L.evaluate(set, LIM), d = L.frameDraw(set, ev, ALL, 2, 'normal');
      expect(d.evalMask).toBe(3);
      expect(d.labels.every((x) => x.evalMask === 3)).toBe(true);
    });
    it('showBelow adds boxes under the limit', () => {
      const set = mk(), ev = L.evaluate(set, LIM), d = L.frameDraw(set, ev, 1, 0, 'solo', { solo: 0, showBelow: true });
      expect(d.boxes.map((b) => [b.box, b.status])).toEqual([[0, 0], [1, 2], [2, 0], [3, 1], [8, 0]]);
    });
    it('no labels at all: false boxes only, no label rows', () => {
      const set = L.makeLayerSet(freeFixture(), [{ id: 'A' }, { id: 'B' }, { id: 'C' }]);
      const d = L.frameDraw(set, L.evaluate(set, [0.5, 0.5, 0.5]), ALL, 0, 'normal');
      expect(d.labels.length).toBe(0);
      expect(d.boxes.length).toBe(5);
    });
    it('frame out of range gives an empty draw', () => {
      const set = mk(), ev = L.evaluate(set, LIM);
      expect(L.frameDraw(set, ev, ALL, 9, 'normal').notEvaluated).toBe(true);
    });
  });

  describe('result layers: disagreements', () => {
    it('all three layers: ordered events with masks', () => {
      const set = mk(), ev = L.evaluate(set, LIM), dis = L.disagreements(set, ev, ALL);
      expect(dis.events.map((e) => `${e.frame}:${e.kind}:${e.ref}`)).toEqual(['0:label:0', '0:label:1', '0:label:2', '1:label:3', '1:label:4', '1:false:101', '1:false:102', '2:label:6', '2:label:7', '2:false:103']);
      expect(Array.from(dis.perFrame)).toEqual([3, 4, 3]);
      expect(dis.frames).toEqual([0, 1, 2]);
      expect(dis.events[5].mask).toBe(5);
      expect(dis.events[5].evalMask).toBe(7);
    });
    it('two layers: labels found by both and shared false boxes are not disagreements', () => {
      const set = mk(), dis = L.disagreements(set, L.evaluate(set, LIM), 3);
      expect(dis.events.length).toBe(9);
      expect(dis.events.some((e) => e.kind === 'label' && (e.ref === 8 || e.ref === 9))).toBe(false);   // found by both / missed by both
      expect(dis.events.some((e) => e.kind === 'false' && e.ref === 100)).toBe(false);
    });
    it('moving the limit changes the events', () => {
      const set = mk();
      const a = L.disagreements(set, L.evaluate(set, [0.35, 0.5, 0.4]), 3);
      expect(a.events.some((e) => e.kind === 'label' && e.ref === 1)).toBe(false);     // A now finds L1 as B does
    });
    it('one layer selected: the model against the labels; one of two layers evaluating: none', () => {
      const set = mk(), ev = L.evaluate(set, LIM);
      expect(L.disagreements(set, ev, 1).events.map((e) => [e.kind, e.why, e.ref])).toEqual([['label', 'missed', 1], ['false', 'false', 100], ['label', 'missed', 4], ['false', 'false', 101], ['label', 'missed', 7], ['label', 'missed', 9]]);
      expect(L.disagreements(set, ev, 5).perFrame[2]).toBe(0);                          // A and C: C did not evaluate f2
    });
    it('step next / previous from a frame and from an event', () => {
      const set = mk(), dis = L.disagreements(set, L.evaluate(set, LIM), ALL);
      expect(L.stepDisagreement(dis, 0, 1)).toBe(3);                                    // first event after frame 0
      expect(L.stepDisagreement(dis, 2, -1)).toBe(3);                                   // first event of the previous frame (frame 1)
      expect(L.stepDisagreement(dis, 0, -1)).toBe(-1);
      expect(L.stepDisagreement(dis, 2, 1)).toBe(-1);
      expect(L.stepDisagreement(dis, 0, 1, 1)).toBe(2);                                 // from event 1 to 2
      expect(L.stepDisagreement(dis, 0, -1, 0)).toBe(-1);
      expect(L.stepDisagreement(dis, 0, 1, 9)).toBe(-1);
    });
    it('no events: stepping gives -1', () => {
      const set = L.makeLayerSet(fixture(), INFOS), dis = L.disagreements(set, L.evaluate(set, LIM), 0);
      expect(L.stepDisagreement(dis, 0, 1)).toBe(-1);
    });
  });

  describe('result layers: label-free view', () => {
    const set = () => L.makeLayerSet(freeFixture(), [{ id: 'A' }, { id: 'B' }, { id: 'C' }]);
    it('agree, partial, single by clusters', () => {
      const s = set(), ev = L.evaluate(s, [0.5, 0.5, 0.5]);       // A c4 .2 drops below the limit
      const r = L.labelFreeSummary(s, ev, ALL);
      expect([r.agree, r.partial, r.single]).toEqual([1, 2, 1]);   // c1 agree | c2 (A C) c3 (A B) partial | c4 (B) single
      expect(r.perLayer.map((p) => [p.boxes, p.agree, p.partial, p.single])).toEqual([[3, 1, 2, 0], [3, 1, 1, 1], [2, 1, 1, 0]]);
    });
    it('disagreements are the partial and single clusters', () => {
      const s = set(), dis = L.disagreements(s, L.evaluate(s, [0.5, 0.5, 0.5]), ALL);
      expect(dis.events.map((e) => `${e.frame}:${e.kind}:${e.ref}`)).toEqual(['0:cluster:2', '1:cluster:3', '1:cluster:4']);
      expect(L.stepDisagreement(dis, 0, 1)).toBe(1);
      expect(L.stepDisagreement(dis, 1, -1)).toBe(0);
    });
    it('a lower limit makes a box count: c4 of A joins B', () => {
      const s = set(), r = L.labelFreeSummary(s, L.evaluate(s, [0.1, 0.5, 0.5]), ALL);
      expect([r.agree, r.partial, r.single]).toEqual([1, 3, 0]);
    });
    it('only ignored labels counts as label-free', () => {
      const r = fixture();
      r.labels.ignore = r.labels.ignore.map(() => 1);
      expect(L.makeLayerSet(r, INFOS).labelFree).toBe(true);
    });
  });

  describe('result layers: pair facts', () => {
    it('cluster: distance and yaw difference between models, yaw wrapped', () => {
      const set = mk(), f = L.pairFacts(set, L.evaluate(set, LIM), 0, { cluster: 100 });
      expect(f.members.map((m) => [m.layer, m.status])).toEqual([[0, 1], [1, 1], [2, 1]]);
      const ab = f.pairs.find((p) => p.a === 0 && p.b === 1), ac = f.pairs.find((p) => p.a === 0 && p.b === 2), bc = f.pairs.find((p) => p.a === 1 && p.b === 2);
      expect(ab && ab.dist).toBeCloseTo(5);
      expect(ab && ab.dyaw).toBeCloseTo(-3.1 - 3.1 + 2 * Math.PI);                    // across the +-pi seam: small
      expect(ac && ac.dist).toBeCloseTo(0);
      expect(ac && ac.dyaw).toBeCloseTo(-0.1);
      expect(bc && bc.dyaw).toBeCloseTo(6.1 - 2 * Math.PI);
      expect(f.members[0].dLabel).toBeNull();
    });
    it('label: every layer pair with the score and status, distance to the label when it has geometry', () => {
      const set = mk(), f = L.pairFacts(set, L.evaluate(set, LIM), 0, { label: 0 });
      expect(f.members.map((m) => [m.layer, m.box, m.status])).toEqual([[0, 0, 0], [1, 0, 0], [2, 0, 2]]);   // C is below its limit but still listed
      expect(f.members[0].dLabel).toBeCloseTo(5);
      expect(f.members[0].dyawLabel).toBeCloseTo(0.2);
      expect(f.pairs.length).toBe(3);
    });
    it('label without geometry: distances to the label are null; unknown cluster: no members', () => {
      const r = fixture();
      delete (/** @type {any} */ (r.labels)).x;
      const set = L.makeLayerSet(r, INFOS), ev = L.evaluate(set, LIM);
      expect(L.pairFacts(set, ev, 0, { label: 0 }).members[0].dLabel).toBeNull();
      expect(L.pairFacts(set, ev, 0, { cluster: 999 }).members.length).toBe(0);
    });
  });

  describe('result layers: strip data and strip', () => {
    it('frame summary per layer and the disagreement row', () => {
      const set = mk(), ev = L.evaluate(set, LIM), sm = L.frameSummary(set, ev, ALL);
      expect(sm.rows.length).toBe(3);
      expect(Array.from(sm.rows[0].hit)).toEqual([3, 1, 1]);        // A: f0 L0 L2 L8 | f1 L3 | f2 L6
      expect(Array.from(sm.rows[0].miss)).toEqual([1, 1, 2]);       // L1 | L4 | L7 L9
      expect(Array.from(sm.rows[0].fals)).toEqual([1, 1, 0]);
      expect(Array.from(sm.rows[2].evaluated)).toEqual([1, 1, 0]);
      expect(Array.from(sm.rows[2].miss)).toEqual([1, 0, 0]);       // C: no miss in f2
      expect(Array.from(sm.disagree)).toEqual([3, 4, 3]);
    });
    it('summary follows the selection', () => {
      const set = mk(), ev = L.evaluate(set, LIM), sm = L.frameSummary(set, ev, 5);
      expect(sm.rows.map((r) => r.layer)).toEqual([0, 2]);
    });
    it('frame under the pointer, height and info text', () => {
      const w = 84 + 300;
      expect(S.stripFrameAt(84 + 1, w, 3)).toBe(0);
      expect(S.stripFrameAt(84 + 101, w, 3)).toBe(1);
      expect(S.stripFrameAt(10, w, 3)).toBe(-1);
      expect(S.stripFrameAt(w + 5, w, 3)).toBe(-1);
      expect(S.stripFrameAt(100, w, 0)).toBe(-1);
      expect(S.stripHeight(2)).toBe(3 * 18 - 4 + 2);
      const set = mk(), sm = L.frameSummary(set, L.evaluate(set, LIM), ALL);
      const data = { nFrames: 3, rows: sm.rows.map((r, i) => ({ name: `M${i}`, color: '#fff', evaluated: r.evaluated, hit: r.hit, miss: r.miss, fals: r.fals })), disagree: sm.disagree };
      expect(S.stripInfo(data, 2)).toBe('frame 2 · M0: 1 found, 2 not detected, 0 false · M1: 1 found, 2 not detected, 1 false · M2: not evaluated · 3 differ');
      expect(S.stripInfo(data, 7)).toBe('');
    });
    it('drawStrip sizes the canvas and does not throw (also with no frames)', () => {
      const set = mk(), sm = L.frameSummary(set, L.evaluate(set, LIM), ALL);
      const data = { nFrames: 3, rows: sm.rows.map((r) => ({ name: 'Model', color: '#4ea1ff', line: 'dashed', evaluated: r.evaluated, hit: r.hit, miss: r.miss, fals: r.fals })), disagree: sm.disagree };
      const cv = document.createElement('canvas');
      S.drawStrip(cv, data, { width: 300, now: 1, hover: 2 });
      expect(parseInt(cv.style.height, 10)).toBe(S.stripHeight(3));
      expect(cv.style.width).toBe('300px');
      S.drawStrip(cv, { nFrames: 0, rows: [], disagree: [] }, { width: 300 });
    });
    it('click on the strip seeks to the frame', () => {
      const cv = document.createElement('canvas');
      document.body.appendChild(cv);
      cv.style.cssText = 'display:block;width:384px;height:20px';
      /** @type {number[]} */ const seen = [];
      const off = S.attachStripEvents(cv, () => ({ nFrames: 3, rows: [], disagree: [0, 0, 0] }), { seek: (f) => seen.push(f) });
      const r = cv.getBoundingClientRect();
      cv.dispatchEvent(new MouseEvent('click', { clientX: r.left + 84 + 250, clientY: r.top + 5, bubbles: true }));
      cv.dispatchEvent(new MouseEvent('click', { clientX: r.left + 10, clientY: r.top + 5, bubbles: true }));
      off();
      cv.dispatchEvent(new MouseEvent('click', { clientX: r.left + 84 + 10, clientY: r.top + 5, bubbles: true }));
      cv.remove();
      expect(seen).toEqual([2]);
    });
  });
  describe('result layers: numbers that must be true', () => {
    /** One frame; labels as [x, class], boxes as rows of boxCols (with `cls`). @param {[number, string][]} labels @param {Record<string, any[]>} rows @param {Record<string, number[]>} [sup] */
    const one = (labels, rows, sup = {}) => ({
      frames: [{ frame_key: 'f0', index: 0 }],
      labels: { object_key: labels.map((_, i) => `o${i}`), frame: labels.map(() => 0), class: labels.map((l) => l[1]), track: labels.map(() => 1), ignore: labels.map(() => 0), x: labels.map((l) => l[0]), y: labels.map(() => 0), yaw: labels.map(() => 0) },
      layers: Object.fromEntries(Object.entries(rows).map(([id, r]) => [id, { evaluated: [1], boxes: { ...boxCols(r), class: r.map((x) => x.cls || 'car') }, label_state: { supported: sup[id] || labels.map(() => 1) } }])),
    });
    const wide = { range_x_max_m: 100, classes: ['car', 'ped', 'bike'] }, narrow = { range_x_max_m: 50, classes: ['car', 'ped'] };
    const infos = [{ id: 'A', limits: wide, score_floor: 0.1 }, { id: 'B', limits: narrow, score_floor: 0.1 }];
    /** A found both labels and has false boxes at 30 m, 80 m and one bike at 20 m; B found the near label. */
    const two = () => L.makeLayerSet(one([[10, 'car'], [70, 'car']], {
      A: [{ f: 0, l: 0, s: 0.9, x: 10 }, { f: 0, l: 1, s: 0.9, x: 70 }, { f: 0, s: 0.9, x: 30, c: 5 }, { f: 0, s: 0.9, x: 80, c: 6 }, { f: 0, s: 0.9, x: 20, c: 7, cls: 'bike' }],
      B: [{ f: 0, l: 0, s: 0.9, x: 10 }],
    }, { B: [1, 0] }), infos);

    it('common ground: a false box outside the shared range or classes does not count, and is reported as left out', () => {
      const set = two(), com = L.sequenceCounts(set, [0.5, 0.5], 3, 'common'), own = L.sequenceCounts(set, [0.5, 0.5], 3, 'own');
      expect(pr(com.rows[0])).toEqual([1, 0, 1]);
      expect(pr(com.rows[1])).toEqual([1, 0, 0]);
      expect(com.ground.left.falseBoxes).toBe(2);
      expect(com.ground.left.byLayer.map((b) => b.falseBoxes)).toEqual([2, 0]);
      expect(pr(own.rows[0])).toEqual([2, 0, 3]);
      expect(L.inRegion(L.regionOf(narrow), 50, 0, 'car')).toBe(true);              // the border belongs to the range, as in the store
    });
    it('a model that cannot have a box there does not differ from one that has', () => {
      const set = two(), ev = L.evaluate(set, [0.5, 0.5]);
      expect(L.disagreements(set, ev, 3).events.map((e) => [e.kind, e.ref])).toEqual([['false', 5]]);
      expect(L.clusterFacts(set, ev, 0, 6, [0, 1]).rows.map((r) => r.state)).toEqual(['false', 'range']);
    });
    it('a box of another class on a label is a wrong class, not "not detected" and not a plain false box', () => {
      const set = L.makeLayerSet(one([[10, 'ped'], [30, 'car'], [50, 'car']], { A: [{ f: 0, s: 0.9, x: 10.2, c: 1, cls: 'bike' }, { f: 0, s: 0.8, x: 10.9, c: 2, cls: 'car' }, { f: 0, s: 0.9, x: 33, c: 3, cls: 'bike' }, { f: 0, l: 2, s: 0.9, x: 50 }] }), [{ id: 'A' }]);
      const ev = L.evaluate(set, [0.5]), dis = L.disagreements(set, ev, 1);
      expect(Array.from(ev.layers[0].other)).toEqual([0, -1, -1]);                             // the nearest box, one per label; 3 m is too far
      expect(dis.events.map((e) => [e.why, e.ref])).toEqual([['class', 0], ['missed', 1], ['false', 2], ['false', 3]]);
      expect(L.whyCounts(dis)).toEqual({ missed: 1, class: 1, false: 2, cluster: 0 });
      expect(Array.from(L.onlyWhy(dis, 'class').perFrame)).toEqual([1]);
      const s = L.frameSummary(set, ev, 1, dis).rows[0], c = L.sequenceCounts(set, [0.5], 1, 'own').rows[0];
      expect([s.hit[0], s.miss[0], s.other[0], s.fals[0]]).toEqual([1, 1, 1, 2]);
      expect([c.tp, c.fn, c.fp, c.wrongClass]).toEqual([1, 2, 3, 1]);                          // precision and recall count as before
      const only = L.frameDraw(set, ev, 1, 0, 'diff', { why: 'class' });
      expect([only.labels.map((l) => l.label), only.boxes.map((b) => b.box)]).toEqual([[0], [0]]);
      expect(L.pairFacts(set, ev, 0, { label: 0 }).members.map((m) => m.box)).toEqual([0]);
      expect(Array.from(L.evaluate(set, [0.95]).layers[0].other)).toEqual([-1, -1, -1]);       // under the limit it is no detection
    });
    it('a limit per class: each box by its own class until one limit is set for all; the common floor raises only what is under it', () => {
      const release = { car: 0.5, ped: 0.2 };
      const set = L.makeLayerSet(one([[10, 'car'], [20, 'ped']], { A: [{ f: 0, l: 0, s: 0.4, x: 10 }, { f: 0, l: 1, s: 0.25, x: 20, cls: 'ped' }, { f: 0, s: 0.35, x: 30, cls: 'bike' }, { f: 0, s: 0.45, x: 40 }], B: [] }),
        [{ id: 'A', score_floor: 0.1, release_score: release, release_base: 0.3 }, { id: 'B', score_floor: 0.3 }]);
      const first = L.defaultLimits(set), ev = L.evaluate(set, first);
      expect(Array.from(ev.layers[0].box)).toEqual([L.BOX.BELOW, L.BOX.HIT, L.BOX.FALSE, L.BOX.BELOW]);
      expect(Array.from(ev.layers[0].label)).toEqual([L.LABEL.MISS_LOW, L.LABEL.HIT]);
      expect(L.evaluate(set, L.defaultLimits(set), ev).layers[0]).toBe(ev.layers[0]);                      // not judged again
      expect(Array.from(L.evaluate(set, [0.2, 0.3]).layers[0].box)).toEqual([L.BOX.HIT, L.BOX.HIT, L.BOX.FALSE, L.BOX.FALSE]);
      const g = L.commonGround(set, first, 3);
      expect(g.limits[0]).toEqual({ base: 0.3, by: { car: 0.5, ped: 0.3 } });
      expect(g.raised).toEqual([0]);
      expect(L.commonGround(set, first, 1).limits[0]).toBe(first[0]);
    });
    it('a chosen false box next to the correct box of another model: that model found the label', () => {
      const set = L.makeLayerSet(one([[10, 'car']], { A: [{ f: 0, l: 0, s: 0.9, x: 11.5, c: 1 }], B: [{ f: 0, s: 0.8, x: 12.2, c: 1 }], C: [{ f: 0, s: 0.7, x: 12.3, c: 1, sup: 0 }] }), [{ id: 'A' }, { id: 'B' }, { id: 'C' }]);
      const c = L.clusterFacts(set, L.evaluate(set, [0.5, 0.5, 0.5]), 0, 1, [0, 1, 2]);
      expect(c.rows.map((r) => r.state)).toEqual(['hit', 'false', 'out']);
      expect([c.falses, c.hits, c.shared]).toEqual([1, 1, false]);
      expect(c.at[0]).toBe(12.2);
    });
    it('a frame no shown model evaluated keeps its labels, marked as not judged; difference mode stays empty', () => {
      const set = mk(), ev = L.evaluate(set, LIM), d = L.frameDraw(set, ev, 4, 2, 'normal');
      expect(d.notEvaluated).toBe(true);
      expect(d.labels.map((x) => [x.label, x.state])).toEqual([[6, 'open'], [7, 'open'], [9, 'open']]);
      expect(d.boxes).toEqual([]);
      expect(L.frameDraw(set, ev, 0, 2, 'normal').labels.length).toBe(3);                                  // no model is shown
      expect(L.frameDraw(set, ev, 4, 0, 'normal').labels.find((x) => x.label === 2).state).toBe('open');   // out of the range of the only one
      expect(L.frameDraw(set, ev, 4, 2, 'diff').labels).toEqual([]);
    });
  });

  describe('result layers: decisions of the player', () => {
    it('ten results, the oldest is chosen: it is loaded; else what was shown, then the newest', () => {
      const all = Array.from({ length: 10 }, (_, i) => ({ id: `m${i}`, family: `f${i}` })), ids = (/** @type {any} */ o) => L.chooseLayers(all, { max: 8, ...o });
      const a = ids({ wanted: ['m0', 'm9'] });
      expect(a.list.map((x) => x.id)).toEqual(['m0', 'm3', 'm4', 'm5', 'm6', 'm7', 'm8', 'm9']);
      expect([a.left, a.missing]).toEqual([2, 0]);
      expect(ids({ shown: { f1: true } }).list.map((x) => x.id)).toEqual(['m1', 'm3', 'm4', 'm5', 'm6', 'm7', 'm8', 'm9']);
      expect(ids({ wanted: ['m0', 'gone'] }).missing).toBe(1);
    });
    it('two results of one model: chosen one by one, and told apart by what differs', () => {
      const all = [{ id: 'old', family: 'f1', model_key: 'k', name: 'M', line: 'solid', limits: { range_x_max_m: 50 } }, { id: 'new', family: 'f2', model_key: 'k', name: 'M', line: 'solid', limits: { range_x_max_m: 100 } }, { id: 'x', family: 'f3', model_key: 'y', name: 'Y', line: 'dotted' }];
      expect(L.chooseLayers(all, { max: 2, wanted: ['old', 'x'] }).list.map((i) => i.id)).toEqual(['old', 'x']);
      const n = L.nameLayers(all);
      expect(n[0].name === n[1].name || n[0].line === n[1].line).toBe(false);
      expect(n[0].name.includes('50')).toBe(true);
      expect(n[2]).toEqual({ name: 'Y', line: 'dotted' });
      expect(L.nameLayers(all.slice(0, 2).map((i) => ({ ...i, limits: {} }))).map((x) => x.name)).toEqual(['M (import 1)', 'M (import 2)']);
    });
    it('answers in the reversed order: only the one to the newest request counts', async () => {
      const latest = new L.Latest();
      /** @type {string[]} */ const applied = [];
      /** @param {string} what @param {number} ms */
      const ask = async (what, ms) => { const newest = latest.start(); await new Promise((r) => setTimeout(r, ms)); if (newest()) applied.push(what); };
      await Promise.all([ask('0.5 m', 30), ask('2 m', 1)]);
      expect(applied).toEqual(['2 m']);
    });
    it('a limit is raised after stepping: the same difference is found again, a gone one is none', () => {
      const set = mk(), before = L.disagreements(set, L.evaluate(set, LIM), ALL), last = before.events.length - 1;
      const after = L.disagreements(set, L.evaluate(set, [0.5, 0.95, 0.4]), ALL);
      before.events.forEach((e, i) => {
        const k = L.keepEvent(before, i, after);
        if (k >= 0) expect([after.events[k].frame, after.events[k].kind, after.events[k].ref]).toEqual([e.frame, e.kind, e.ref]);
      });
      expect(L.keepEvent(before, last, { events: [], perFrame: new Int32Array(3), frames: [] })).toBe(-1);
      expect(L.keepEvent(null, 3, after)).toBe(-1);
    });
  });
}
