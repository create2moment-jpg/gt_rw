// @ts-check
/** Flight recorder pure logic (js/tabs/ext/recorder_logic.js). */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const R = await import(base + 'js/tabs/ext/recorder_logic.js');
  const frames = [
    ...[0, 1, 2, 3, 4, 5].map((i) => ({ seq_id: 's1', index: i, level: i >= 2 && i <= 4 ? 'full' : 'background' })),
    ...[0, 2, 3].map((i) => ({ seq_id: 's2', index: i, level: 'full' })),   // s2/1 dropped
  ];

  describe('recorder.axis', () => {
    it('orders frames by sequence then index and maps positions', () => {
      const ax = R.buildAxis([...frames].reverse());
      expect(ax.n).toBe(9);
      expect(ax.frames.map((/** @type {any} */ f) => `${f.seq_id}/${f.index}`).slice(0, 2)).toEqual(['s2/0', 's2/2']);
      const ax2 = R.buildAxis(frames);
      expect(R.posOf(ax2, 's1', 3)).toBe(3);
      expect(R.posOf(ax2, 's2', 0)).toBe(6);
      expect(R.posOf(ax2, 's2', 1)).toBe(7);          // dropped frame -> next written one
      expect(R.posOf(ax2, 's2', 99)).toBe(8);         // past the end -> last of the sequence
      expect(R.posOf(ax2, 'nope', 0)).toBe(-1);
      expect(R.posAtOrBefore(ax2, 's2', 1)).toBe(6);
      expect(ax2.bands).toEqual([{ seq_id: 's1', start: 0, end: 5 }, { seq_id: 's2', start: 6, end: 8 }]);
    });
    it('drops duplicates and keeps a known level', () => {
      const ax = R.buildAxis([{ seq_id: 'a', index: 1, level: null }, { seq_id: 'a', index: 1, level: 'full' }]);
      expect(ax.n).toBe(1);
      expect(ax.frames[0].level).toBe('full');
    });
    it('level runs and window spans', () => {
      const ax = R.buildAxis(frames);
      expect(R.levelRuns(ax)).toEqual([{ start: 0, end: 1, level: 'background' }, { start: 2, end: 4, level: 'full' }, { start: 5, end: 5, level: 'background' }, { start: 6, end: 8, level: 'full' }]);
      const sp = R.windowSpans(ax, [{ seq_id: 's1', start: 2, end: 4 }, { seq_id: 's2', start: 1, end: 2 }, { seq_id: 'x', start: 0, end: 1 }]);
      expect(sp.map((/** @type {any} */ s) => [s.a, s.b])).toEqual([[2, 4], [7, 7]]);
    });
    it('pixel <-> position round trip', () => {
      for (const p of [0, 3, 8]) expect(R.pxToPos(R.posToPx(p, 100, 400, 9), 100, 400, 9)).toBe(p);
      expect(R.pxToPos(0, 100, 400, 9)).toBe(0);
      expect(R.pxToPos(10000, 100, 400, 9)).toBe(8);
      expect(R.pxToPos(50, 0, 100, 0)).toBe(-1);
    });
  });

  describe('recorder.events', () => {
    const ev = [
      { event_id: 'e1', trigger: 'fp_burst', seq_id: 's1', index: 3, value: 5, threshold: 4 },
      { event_id: 'e2', trigger: 'score_spike', seq_id: 's1', index: 4, slot: 12, track_id: 7 },
      { event_id: 'e3', trigger: 'my_trigger', seq_id: 's2', index: 2 },
      { event_id: 'e4', trigger: 'fp_burst', seq_id: 's2', index: 3 },
    ];
    it('lanes, counts, filter', () => {
      expect(R.laneIds(ev, ['ego_yaw_spike'])).toEqual(['score_spike', 'ego_yaw_spike', 'fp_burst', 'my_trigger']);
      expect(R.triggerCounts(ev)).toEqual({ fp_burst: 2, score_spike: 1, my_trigger: 1 });
      expect(R.filterEvents(ev, new Set(['fp_burst'])).map((/** @type {any} */ e) => e.event_id)).toEqual(['e1', 'e4']);
      expect(R.filterEvents(ev, null).length).toBe(4);
      expect(R.triggerColor('fp_burst')).toBe(R.triggerColor('fp_burst'));
      expect(typeof R.triggerColor('my_trigger')).toBe('string');
    });
    it('nearest event in a lane within the tolerance', () => {
      const ax = R.buildAxis(frames);
      expect(R.nearestEvent(ax, ev, 3.4, 1).event_id).toBe('e1');
      expect(R.nearestEvent(ax, ev, 3.6, 1, 'score_spike').event_id).toBe('e2');
      expect(R.nearestEvent(ax, ev, 0, 1)).toBeNull();
    });
    it('navigation patch selects slot and track', () => {
      expect(R.eventPatch(ev[1])).toEqual({ seq: 's1', frame: 4, selectedQuery: 12, selectedTrack: null, selectedDet: null, selectedGt: null });
      expect(R.eventPatch({ seq_id: 's', index: 1, track_id: 5 }).selectedTrack).toBe(5);
      expect(R.eventPatch(ev[0]).selectedQuery).toBeNull();
    });
    it('formats values', () => {
      expect(R.fmtValue(null)).toBe('—');
      expect(R.fmtValue(4)).toBe('4');
      expect(R.fmtValue(0.12345)).toBe('0.123');
      expect(R.fmtValue(21.27)).toBe('21.3');
    });
    it('stats rows', () => {
      const rows = R.statsRows({ triggers: [{ trigger: 'fp_burst', count: 2, frames: 2, windows: 1, per_1000_frames: 3.5, value: { min: 4, median: 4.5, max: 5 }, threshold: 4, configured: true }] });
      expect(rows[0].value).toBe('4 / 4.500 / 5');
      expect(rows[0].threshold).toBe('4');
      expect(R.statsRows(null)).toEqual([]);
    });
  });

  describe('recorder.mergeTail', () => {
    it('appends new frames and events once, follows cursors, resets', () => {
      const st = R.emptyFollow();
      const a = R.mergeTail(st, { frames: frames.slice(0, 4), events: [{ event_id: 'e1' }], frame_count: 4, event_count: 1, windows: [], state: 'running', cursor_source: 'frames.jsonl' });
      expect(a).toEqual({ addedFrames: 4, addedEvents: 1 });
      const b = R.mergeTail(st, { frames: frames.slice(2, 6), events: [{ event_id: 'e1' }, { event_id: 'e2' }], frame_count: 6, event_count: 2, windows: [], cursor_source: 'frames.jsonl' });
      expect(b).toEqual({ addedFrames: 2, addedEvents: 1 });
      expect([st.cursor, st.ecursor, st.state]).toEqual([6, 2, 'running']);
      expect(R.newestFrame(st)).toEqual(frames[5]);
      R.mergeTail(st, { reset: true, frames: frames.slice(0, 1), events: [], frame_count: 1, event_count: 0, windows: [] });
      expect(st.frames.length).toBe(1);
      expect(st.events.length).toBe(0);
    });
    it('re-derives levels from growing windows without frames.jsonl', () => {
      const st = R.emptyFollow();
      R.mergeTail(st, { frames: [{ seq_id: 's', index: 0, level: 'background' }, { seq_id: 's', index: 1, level: 'background' }, { seq_id: 'p', index: 0, level: null }], frame_count: 3, windows: [], cursor_source: 'frame_order' });
      R.mergeTail(st, { frames: [], frame_count: 3, windows: [{ seq_id: 's', start: 1, end: 5 }], cursor_source: 'frame_order' });
      expect(st.frames.map((/** @type {any} */ f) => f.level)).toEqual(['background', 'full', null]);
    });
  });
}
