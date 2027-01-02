// @ts-check
/** Head in training: which pictures are drawn and which faults are named (js/tabs/ext/head_training_logic.js). */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const H = await import(base + 'js/tabs/ext/head_training_logic.js');
  const col = (/** @type {Array<number | null>} */ v, n = 10) => ({ v, n: v.map((q) => (q === null ? 0 : n)) });
  /** @param {Record<string, any>} [look] @param {Record<string, any>} [all] @param {Record<string, any>} [meta] */
  const run = (look = {}, all = {}, meta = {}) => ({
    meta: { layers: 2, looks: 30, limit: 0.3, memory: 4, clip: 35, parts: {}, ...meta },
    look: { x: [1, 2, 3, 4, 5, 6], series: { 'memory/used': col([0.1, 0.1, 0.1, 0.2, 0.2, 0.2]), ...look } },
    all: { x: [1, 2, 3, 4, 5, 6], series: all },
  });
  const texts = (/** @type {any} */ t) => H.signs(t).map((/** @type {any} */ s) => s.text).join(' | ');

  describe('head_training.pictures', () => {
    it('adds the losses of one layer and keeps a gap a gap', () => {
      const p = H.pictures(run({}, { 'loss/det/d0_loss_cls': col([1, 1, 1, 1, 1, 1]), 'loss/det/d0_loss_bbox': col([2, null, 2, 2, 2, 2]), 'loss/det/d1_loss_cls': col([1, 1, 1, 1, 1, 1]), 'loss/det/d1_dn_loss_cls': col([5, 5, 5, 5, 5, 5]) })).find((/** @type {any} */ q) => q.id === 'loss');
      expect(p.series[0].values).toEqual([3, null, 3, 3, 3, 3]);
      expect(p.series.map((/** @type {any} */ s) => s.name)).toEqual(['labels, first layer', 'labels, last layer', 'denoising, first layer', 'denoising, last layer']);
    });
    it('leaves a picture without data out', () => {
      expect(H.pictures(run()).map((/** @type {any} */ p) => p.id)).toEqual(['memory']);
    });
    it('draws the strongest layer of each part', () => {
      const p = H.pictures(run({ 'move/cross attention 0': col([1, 1, 1, 1, 1, 1]), 'move/cross attention 1': col([2, null, 2, 2, 2, 2]) })).find((/** @type {any} */ q) => q.id === 'move');
      expect(p.series).toEqual([{ name: 'cross attention', values: [2, 1, 2, 2, 2, 2] }]);
    });
    it('lays a second training over the same picture with its own steps', () => {
      const a = H.pictures(run())[0], b = { ...a, x: [10, 20] };
      const s = H.overlay(a, b, 'two');
      expect(s.length).toBe(a.series.filter((/** @type {any} */ q) => !q.dash).length * 2);
      expect([s[s.length - 1].x, s[s.length - 1].name.endsWith('(two)')]).toEqual([[10, 20], true]);
      expect(H.overlay(a, undefined, '')).toEqual(a.series);
    });
  });

  describe('head_training.signs', () => {
    it('says nothing about a training without faults', () => {
      expect(texts(run({ 'sensor/lidar/layer0': col([0, 0, 0.3, 0.3, 0.3, 0.3]) }, { 'loss/det/d1_loss_cls': col([5, 4, 3, 2, 1, 1]) }))).toBe('');
    });
    it('names a dead sensor, an empty memory, a rising loss, broken numbers and an untrained part', () => {
      const t = texts(run({ 'sensor/lidar/layer0': col([0.3, 0.3, 0, 0, 0, 0]), 'sensor/lidar/layer1': col([0.3, 0.3, 0.01, 0, 0, 0]), 'sensor/camera/layer0': col([1, 1, 1, 1, 1, 1]), 'memory/used': col([null, null, null, null, null, null]) },
        { 'loss/det/d1_loss_cls': col([1, 1, 2, 3, 4, 5]), 'broken/boxes and classes': col([0, 1, 0, 0, 0, 0]) },
        { parts: { 'start points': { weights: 300, trained: 0 }, 'lidar encoder': { weights: 9, trained: 0 } } }));
      for (const w of ['The lidar changes almost nothing', 'No tracked query was ever alive', 'loss is higher at the end', 'gradients of boxes and classes', 'Not trained at all: start points.']) expect(t).toContain(w);
      expect(t.includes('The camera')).toBe(false);
    });
    it('names steps that are too large, and start points that left the area', () => {
      const t = texts(run({ 'move/cross attention 0': col([0.1, 0.02, 0.02, 0.02, 0.02, 0.02]), 'move/loss weights': col([1, 1, 1, 1, 1, 1]), 'points/outside': col([0, 0.5, 0.5, 0.5, 0.5, 0.5]) }));
      expect(t).toContain('more than 1 % in every step: cross attention.');
      expect(t).toContain('50 % of the learned start points');
    });
    it('does not judge a handful of batches', () => {
      expect(texts(run({ 'sensor/lidar/layer0': col([0, 0, 0, 0, 0, 0]) }, { 'loss/det/d1_loss_cls': col([1, 1, 2, 3, 4, 5]) }, { looks: 4 }))).toBe('');
    });
  });
}
