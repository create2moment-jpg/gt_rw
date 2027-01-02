// @ts-check
/** The path of a suspicious label: geometry on numbers worked out by hand (label_path.js) and the drawing (label_path_view.js). Made-up labels only. */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const P = await import(base + 'js/tabs/ext/label_path.js'), V = await import(base + 'js/tabs/ext/label_path_view.js'), Y = await import(base + 'js/tabs/ext/label_review_style.js');

  const TIMES = [0, 0.4, 1, 1.4, 1.8, 2.2, 2.6, 3];
  /** We stand still at the origin, so a place in the car is the place in the world. */
  const still = TIMES.map((t, i) => ({ frame_index: i, frame_time_ns: t * 1e9, ego_x_m: 0, ego_y_m: 0, ego_yaw_deg: 0 }));
  /** @param {string} track @param {number} frame @param {number} x @param {number} y @param {any} [o] */
  const label = (track, frame, x, y, o = {}) => ({ object_key: `${track}@${frame}`, track_id: track, frame_index: frame, x_m: x, y_m: y, class: 'PassengerCar', length_m: 4, width_m: 2, yaw_deg: 0, ...o });
  /** @param {any[]} rows @param {string} key @param {string} rule @param {number | null} value @param {any} [o] */
  const path = (rows, key, rule, value, o = {}) => P.pathOf({ rows, ego: o.ego || still }, { object_key: key, value, rule_note: o.note || '' }, rule, o.unit === undefined ? 'm' : o.unit);
  const apart = (/** @type {any} */ a, /** @type {any} */ b) => Math.hypot(a.x - b.x, a.y - b.y);
  /** The marked distance as it is drawn, in metres. @param {any} p */
  const drawn = (p, w = 400, h = 80) => { const f = P.fitPath(p, w, h), a = f.to(p.mark.from), b = f.to(p.mark.to); return Math.hypot(a[0] - b[0], a[1] - b[1]) / f.scale; };
  const jump = [label('a', 0, 0, 0), label('a', 1, 4, 2), label('a', 2, 10, 0), label('a', 3, 14, 0)];          // after 0.4 of 1.0 s it belongs at (4, 0)

  describe('Label path: geometry', () => {
    it('a place in the car becomes a place in the world with our position and heading', () => {
      const ego = still.map((e) => ({ ...e, ego_x_m: 100, ego_y_m: 50, ego_yaw_deg: 90 }));
      const p = path([label('a', 0, 10, 2), label('a', 1, 20, 2)], 'a@0', 'empty', null, { ego });
      expect([p.now.x, p.now.y, (p.now.yaw * 180) / Math.PI].map((v) => v.toFixed(6)).join()).toBe('98.000000,60.000000,90.000000');
      expect(p.direction).toBeCloseTo(Math.PI / 2, 1e-9);
    });
    it('jump: the offset from the line between the neighbours, weighted by time, is the value of the rule, also when drawn', () => {
      const p = path(jump, 'a@1', 'jump', 2);
      expect([p.mark.from.x.toFixed(6), p.mark.from.y.toFixed(6), p.text].join()).toBe('4.000000,0.000000,2 m beside the line');
      expect(apart(p.mark.from, p.mark.to)).toBeCloseTo(2, 1e-9);
      expect(drawn(p)).toBeCloseTo(2, 1e-9);
      expect(p.alt).toBe('The object from above: 1 label before and 2 after this frame. Marked: 2 m beside the line. No other object within 20 m.');
    });
    it('another value than the one of the rule is never marked', () => {
      const p = path(jump, 'a@1', 'jump', 3.1);
      expect([String(p.mark), p.text].join()).toBe('null,path only, no such value here');
      expect(path(jump, 'a@3', 'jump', 2).mark).toBeNull();          // no label after it
    });
    it('turns around: the heading against the frame before, over the 180 degree line', () => {
      const p = path([label('a', 0, 0, 0, { yaw_deg: 170 }), label('a', 1, -5, 0, { yaw_deg: -20 }), label('a', 2, -10, 0, { yaw_deg: 170 })], 'a@1', 'turn_around', 170, { unit: 'deg' });
      expect([p.mark.kind, p.text].join()).toBe('heading,turned by 170°');
      const start = path([label('a', 0, 0, 0, { yaw_deg: 180 }), label('a', 1, 5, 0), label('a', 2, 10, 0)], 'a@0', 'turn_around', 180, { unit: 'deg' });
      expect([start.mark?.kind, start.text].join()).toBe('heading,turned by 180°');          // wrong from the first label on: against the one after it
    });
    it('length and class: the box with what it usually is', () => {
      const rows = [4, 4.2, 7, 4.2].map((l, i) => label('a', i, 5 * i, 0, { length_m: l }));
      expect(path(rows, 'a@2', 'size_change', 2.8).text).toBe('7.0 m long, else 4.2 m');
      expect(path(rows, 'a@2', 'class_change', null, { unit: '', note: 'LargeVehicle, else PassengerCar' }).text).toBe('LargeVehicle, else PassengerCar');
    });
    it('hole: from the last label before it, however long ago, to this one', () => {
      const rows = [label('a', 0, 0, 0), label('a', 7, 30, 0), ...TIMES.map((_, i) => label('b', i, 5 * i, 6))];
      const p = path(rows, 'a@7', 'hole', 6, { unit: 'frames' });
      expect([p.mark.from.x, p.mark.to.x, p.text].join()).toBe('0,30,6 frames without a label');
      expect(path([rows[0], label('a', 2, 9, 0), label('b', 1, 5, 6)], 'a@2', 'hole', 1, { unit: 'frames' }).text).toBe('1 frame without a label');
    });
    it('a new track goes on: the distance from where the old one would be', () => {
      const rows = [label('a', 0, 0, 0), label('a', 1, 4, 0), label('n', 2, 10, 1.5), label('n', 3, 14, 1.5), label('van', 2, 10, 0.1, { class: 'LargeVehicle' }), label('old', 0, 10, 0), label('old', 2, 10, 0.2)];
      const p = path(rows, 'a@1', 'broken', 1.5);          // 10 m/s for 0.6 s: expected at (10, 0)
      expect([p.mark.from.x.toFixed(6), p.second[0].track, p.text].join()).toBe('10.000000,n,new track, 1.5 m beside');
      expect(drawn(p)).toBeCloseTo(1.5, 1e-9);
      expect(p.others.length).toBe(2);
    });
    it('two boxes: the one at the distance of the rule, never a person', () => {
      const rows = [label('a', 0, 10, 0), label('a', 1, 15, 0), label('b', 0, 10.3, 0.4), label('c', 0, 10.1, 0), label('p', 0, 10.5, 0, { class: 'Pedestrian' })];
      const p = path(rows, 'a@0', 'double', 0.5);
      expect([p.second[0].track, p.text].join()).toBe('b,two boxes, 0.5 m apart');
      expect(path([rows[0], rows[2]], 'a@0', 'double', 0.5).second.length).toBe(1);          // two boxes in one frame are worth a picture
    });
    it('at most five frames before and after; the other tracks stay as they are', () => {
      const rows = Array.from({ length: 14 }, (_, i) => [label('a', i, 5 * i, 0), label('b', i, 5 * i, 4)]).flat();
      const ego = Array.from({ length: 14 }, (_, i) => ({ ...still[0], frame_index: i, frame_time_ns: i * 4e8 }));
      const p = path(rows, 'a@7', 'empty', null, { ego });
      expect([p.own[0].frame, p.own[p.own.length - 1].frame, p.others[0].length, p.text].join()).toBe('2,12,11,');
      expect(p.alt).toContain('1 other object within 20 m');
    });
    it('what is missing is said', () => {
      const why = (/** @type {any[]} */ rows, /** @type {any} */ o) => path(rows, 'a@1', 'jump', 2, o).why;
      const none = (/** @type {number[]} */ at) => ({ ego: still.map((e, i) => (at.includes(i) ? { ...e, ego_x_m: null } : e)) });
      expect(why(jump, none([1]))).toBe('No path: our own position is missing in this frame.');
      expect(why(jump, none([0, 2, 3]))).toBe('No path: our own position is missing in the frames beside this one.');
      expect(why([jump[1]])).toBe('No path: this object has a label in this frame only.');
      expect(why([jump[0]])).toBe('No path: this label is not in the stored facts.');
      expect(path(jump, 'a@1', 'jump', 2, none([2])).text).toBe('path only, no such value here');
    });
    it('fast objects: the marked part stays readable and in the picture, the rest runs out of it', () => {
      const ego = still.map((e, i) => ({ ...e, frame_time_ns: i * 4e8 })), rows = TIMES.map((_, i) => label('a', i, 14 * i, i === 3 ? 1.5 : 0));
      const p = path(rows, 'a@3', 'jump', 1.5, { ego }), f = P.fitPath(p, 400, 80);
      expect(f.scale).toBeGreaterThan(8.9);
      for (const q of [p.mark.from, p.mark.to, p.own[2], p.own[4]]) { const [x, y] = f.to(q); expect(x >= 0 && x <= 400 && y >= 0 && y <= 80).toBe(true); }
      expect(f.to(p.own[7])[0]).toBeGreaterThan(400);
      expect(P.barMetres(f.scale, 80)).toBe(5);
    });
  });

  describe('Label path: a case without a label', () => {
    const c = { frame_index: 2, seen_by: ['A', 'B'], boxes: [1, 2, 3].flatMap((f) => [['A', f, 10, 2, 0.8, 4, 2, 1.5, 90, 0.8], ['B', f, 10.2, 2, 0.8, 4, 2, 1.5, 90, 0.6]]) };
    const ego = still.map((e, i) => ({ ...e, ego_x_m: 5 * i }));
    it('the boxes of each model in the world, and the labels around them', () => {
      const p = P.pathOfBoxes({ rows: [label('row', 2, 10, 4.5), label('row', 7, 0, 0), label('far', 2, 60, 0)], ego }, c);
      expect(p.models.map((/** @type {any} */ m) => `${m.slot}: ${m.boxes.map((/** @type {any} */ s) => s.x.toFixed(1)).join(' ')}`).join()).toBe('0: 15.0 20.0 25.0,1: 15.2 20.2 25.2');
      expect([p.own.length, p.own.includes(p.now), p.now.frame, p.mark, p.others.length].join()).toBe('3,true,2,,2');
      expect(p.alt).toBe('The place from above: the boxes of 2 models in 3 frames, no label. 1 labelled object within 20 m.');
    });
    it('no labels at all is a picture too; without our position it says so', () => {
      expect(P.pathOfBoxes({ rows: [], ego }, c).alt).toContain('No labelled object within 20 m.');
      expect(P.pathOfBoxes({ rows: [], ego: [] }, c).why).toContain('our own position is missing');
    });
    it('each model has its colour, and nothing is drawn as a label of the case', () => {
      const host = document.createElement('div'); host.style.cssText = 'width:400px;height:94px;display:grid'; document.body.append(host);
      const v = V.createPathView(); v.el.hidden = false; v.el.style.height = '94px'; host.append(v.el);
      v.show(P.pathOfBoxes({ rows: [label('row', 2, 10, 4.5)], ego }, c));
      expect([...v.el.querySelectorAll('.lp-model')].map((g) => /** @type {SVGElement} */ (g).style.getPropertyValue('--dark')).join()).toBe('#56B4E9,#E69F00');
      expect([v.el.querySelectorAll('.lp-now').length, v.el.querySelectorAll('.lp-model .lp-now').length].join()).toBe('2,2');
      v.destroy(); host.remove();
    });
  });

  describe('Label path: drawing', () => {
    /** @param {any} p */
    const show = (p) => {
      Y.injectLabelReviewStyles();
      const view = V.createPathView(), host = document.createElement('div');
      host.style.width = '400px'; view.el.style.height = '120px'; host.append(view.el); document.body.append(host);
      view.el.hidden = false; view.show(p);
      return { view, end: () => { view.destroy(); host.remove(); } };
    };
    it('a picture with words for a screen reader, the mark and a scale bar', () => {
      const p = path(jump, 'a@1', 'jump', 2), s = show(p), svg = s.view.el.querySelector('svg');
      expect([svg?.getAttribute('role'), svg?.getAttribute('aria-label')].join()).toBe(`img,${p.alt}`);
      const [a, b] = (s.view.el.querySelector('.lp-mark')?.getAttribute('points') || '').split(' ').map((q) => q.split(',').map(Number));
      const scale = P.fitPath(p, s.view.el.clientWidth, s.view.el.clientHeight - 26).scale;
      expect(Math.hypot(a[0] - b[0], a[1] - b[1]) / scale).toBeCloseTo(2, 0.02);
      expect(s.view.el.querySelector('text.lp-scale')?.textContent).toBe('5 m');
      expect(parseFloat(getComputedStyle(/** @type {Element} */ (s.view.el.querySelector('text'))).fontSize) >= 14).toBe(true);
      s.view.show(null);
      expect(s.view.el.childNodes.length).toBe(0);
      s.view.show({ why: 'No path: made up.' });
      expect([s.view.el.textContent, !!s.view.el.querySelector('svg')].join()).toBe('No path: made up.,false');
      s.end();
    });
    it('each rule has its own marks', () => {
      const has = (/** @type {any} */ p, /** @type {string} */ q) => { const s = show(p), n = s.view.el.querySelectorAll(q).length; s.end(); return n; };
      const two = [label('a', 0, 10, 0), label('a', 1, 15, 0), label('b', 0, 10.3, 0.4)];
      expect(has(path(two, 'a@0', 'double', 0.5), 'polygon.lp-now')).toBe(2);
      expect(has(path([label('a', 0, 0, 0), label('a', 2, 9, 0), label('b', 1, 5, 6)], 'a@2', 'hole', 1), '.lp-gap')).toBe(1);
      expect(has(path([label('a', 0, 0, 0), label('a', 1, 5, 0, { yaw_deg: 180 })], 'a@1', 'turn_around', 180), 'polyline.lp-mark')).toBe(1);
      expect(has(path([label('a', 0, 0, 0, { yaw_deg: null }), label('a', 1, 5, 0, { length_m: null })], 'a@1', 'empty', null), 'circle')).toBe(2);          // an older store without sizes
    });
  });
}
