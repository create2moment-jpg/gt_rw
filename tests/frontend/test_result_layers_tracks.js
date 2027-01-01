// @ts-check
/** Same track or new detection (result_layers_tracks.js). */
import { describe, it, expect } from './runner.js';

/** One object over the frames, one box per entry: a track number, -1 = a box without one, null = no box, 'x' = frame not evaluated. Object 2 stands beside it with `beside`. @param {(number | null | string)[]} ids @param {(number | null)[]} [beside] */
function recording(ids, beside = []) {
  const both = [...ids.map((id, f) => ({ id, f, o: 1 })), ...beside.map((id, f) => ({ id, f, o: 2 }))], boxes = both.map((r, l) => ({ ...r, l })).filter((r) => typeof r.id === 'number');
  const col = (/** @type {(r: any) => any} */ g) => boxes.map(g);
  return { frames: ids.map((_, i) => ({ frame_key: `f${i}`, index: i + 10 })), distance: 2,
    labels: { object_key: both.map((r) => `o${r.o}_${r.f}`), frame: both.map((r) => r.f), class: both.map(() => 'car'), track: both.map((r) => `t${r.o}`), ignore: both.map(() => 0) },
    layers: { A: { evaluated: ids.map((x) => (x === 'x' ? 0 : 1)), boxes: { key: col((r) => `b${r.l}`), frame: col((r) => r.f), class: col(() => 'car'), score: col(() => 0.9), ...Object.fromEntries(['x', 'y', 'z', 'l', 'w', 'h', 'yaw'].map((k) => [k, col(() => 1)])),
      track: col((r) => r.id), label: col((r) => r.l), cluster: col(() => -1), supported: col(() => 1) } } } };
}

/** @param {string} base */
export async function register(base) {
  const T = await import(`${base}js/tabs/ext/result_layers_tracks.js`), L = await import(`${base}js/tabs/ext/result_layers_logic.js`);
  const say = (/** @type {any[]} */ ids, /** @type {number} */ at, /** @type {any[]} */ beside = []) => {
    const set = L.makeLayerSet(recording(ids, beside), [{ id: 'A', name: 'A', score_floor: 0.1, release_score: 0.5 }]), ev = L.evaluate(set, [0.5]);
    return T.trackWords(T.trackLine(set, ev, 0, at), (/** @type {number} */ f) => f + 10).text;
  };
  describe('same track or new detection', () => {
    it('one track, also over frames without a box', () => {
      expect(say([4, 4, 4], 2)).toBe('same track 4 since frame 10');
      expect(say([4, null, null, 4], 3)).toBe('same track 4 since frame 10, held over 2 frames without a box');
      expect(say([4, null, 4], 1)).toBe('no box here; track 4 until frame 10, the same track is back at frame 12');
    });
    it('another number is a new track, and the old one is named', () => {
      expect(say([4, 4, 9, 9], 3)).toBe('new track 9 since frame 12; before that track 4, until frame 11');
      expect(say([4, -1, 9], 1)).toBe('new detection, no track yet; track 4 was lost after frame 10');
      expect(say([4, null, 9], 1)).toBe('no box here; track 4 until frame 10, a new track starts at frame 12');
      expect(say([null, 9], 0)).toBe('no box here, the first track starts at frame 11');
    });
    it('a track that came from another object says so; not judged and no numbers are no answer', () => {
      expect(say([4, 7, 7], 2, [7, null, null])).toBe('new track 7 since frame 11; before that track 4, until frame 10; it was on another object until frame 10');
      expect(say([4, 'x', 4], 1)).toBe('not judged in this frame');
      expect(say([-1, -1], 1)).toBe('this run stored no track numbers');
    });
    it('a box of the same track too far from the label is not lost', () => {
      const rec = recording([4, 4, 4]), at = { x: [1, 1, 1], y: [1, 1, 1], yaw: [0, 0, 0] };
      Object.assign(rec.labels, at);
      rec.layers.A.boxes.label[1] = -1;
      rec.layers.A.boxes.x[1] = 3.6;
      const set = L.makeLayerSet(rec, [{ id: 'A', name: 'A', score_floor: 0.1, release_score: 0.5 }]), ev = L.evaluate(set, [0.5]), words = (/** @type {number} */ l) => T.trackWords(T.trackLine(set, ev, 0, l), (/** @type {number} */ f) => f).text;
      expect(words(1)).toBe('track 4 is still here, but its box is 2.6 m from the label: over the 2 m that count, so it is not lost');
      expect(words(2)).toBe('same track 4 since frame 0');
      rec.layers.A.boxes.x[1] = 30;
      const far = L.makeLayerSet(rec, [{ id: 'A', name: 'A', score_floor: 0.1, release_score: 0.5 }]);
      expect(T.trackWords(T.trackLine(far, L.evaluate(far, [0.5]), 0, 1), (/** @type {number} */ f) => f).text).toContain('no box here');
    });
    it('the bar has a part per track, and a click goes to its first frame', () => {
      const set = L.makeLayerSet(recording([4, 4, null, 9]), [{ id: 'A', name: 'A', score_floor: 0.1, release_score: 0.5 }]);
      /** @type {number[]} */ const went = [];
      const el = T.trackSection({ set, ev: L.evaluate(set, [0.5]), label: 1, layers: [0], color: () => 'red', jump: (/** @type {number} */ l) => went.push(l) });
      const parts = [...el.querySelectorAll('button')];
      expect(parts.map((b) => b.getAttribute('aria-label'))).toEqual(['track 4, frame 10 to 11', 'no box, frame 12', 'track 9, frame 13']);
      parts[2].click();
      expect(went).toEqual([3]);
      expect(el.querySelector('.rl-track-now').style.left).toBe('37.5%');
    });
  });
}
