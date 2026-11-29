// @ts-check
/** Pure logic exported by UI modules: histogram, colours, sessions, compare, tracking. */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const charts = await import(base + 'js/components/charts.js');
  const colors = await import(base + 'js/core/colors.js');
  const sessions = await import(base + 'js/tabs/sessions.js');
  const compare = await import(base + 'js/tabs/compare.js');
  const tracking = await import(base + 'js/tabs/tracking.js');
  const store = await import(base + 'js/core/store.js');
  const ui = await import(base + 'js/components/ui.js');

  describe('charts.histogram', () => {
    it('bins values, last bin inclusive, ignores NaN and out-of-range', () => {
      const r = charts.histogram([0, 0.1, 0.5, 0.99, 1, NaN, 2], { bins: 2, min: 0, max: 1 });
      expect(r.counts).toEqual([2, 3]);
      expect(r.edges).toEqual([0, 0.5, 1]);
    });
    it('auto range and degenerate input', () => {
      expect(charts.histogram([3, 3, 3], { bins: 4 }).counts.reduce((a, b) => a + b, 0)).toBe(3);
      expect(charts.histogram([], { bins: 3 }).counts).toEqual([0, 0, 0]);
    });
  });

  describe('colors', () => {
    it('ramp endpoints and alpha', () => {
      expect(colors.rampColor(0)).toBe('rgb(68,1,84)');
      expect(colors.rampColor(1)).toBe('rgb(253,231,37)');
      expect(colors.rampRGB(2)).toEqual([253, 231, 37]);
      expect(colors.withAlpha('#ff0000', 0.5)).toBe('rgba(255,0,0,0.5)');
      expect(colors.withAlpha('rgb(1, 2, 3)', 0.2)).toBe('rgba(1,2,3,0.2)');
    });
  });

  describe('ui.evidenceText', () => {
    it('formats backend evidence objects and passes strings through', () => {
      expect(ui.evidenceText('x')).toBe('x');
      expect(ui.evidenceText({ gt_id: 2, dist: 2.4752 })).toBe('gt_id=2, dist=2.475');
      expect(ui.evidenceText({ layer_scores: [0.1, 0.62] })).toBe('layer_scores=[0.10, 0.62]');
      expect(ui.evidenceText(null)).toBe('');
    });
  });

  describe('sessions', () => {
    it('session ids satisfy the backend rule', () => {
      const id = sessions.makeSessionId('FP at frame 12 / car!', new Date('2026-11-29T10:11:12Z'));
      expect(/^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/.test(id)).toBe(true);
      expect(id.endsWith('20261129101112')).toBe(true);
      expect(/^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/.test(sessions.makeSessionId('---'))).toBe(true);
    });
    it('JSON + Markdown export', () => {
      const st = store.createStore({ run: 'ra', runB: 'rb', seq: 's1', frame: 3, selectedDet: 5 });
      st.setSession({ title: 'My | inv', notes: 'n1', bookmarks: [{ run: 'ra', seq: 's1', frame: 3, det: 5, query: 900, track: null, tab: 'investigation', note: 'dup?', created: 'x' }], verdicts: { 'ra/s1/3/5/duplicate': 'confirmed' } });
      const j = sessions.buildSessionJson(st.getState());
      expect(j.schema).toBe('gtdebug.session');
      expect(j.state.selectedDet).toBe(5);
      const md = sessions.sessionToMarkdown(j);
      expect(md).toContain('# My | inv');
      expect(md).toContain('| ra/s1/3/5 | duplicate | confirmed |');
      expect(md).toContain('dup?');
    });
  });

  describe('compare.changeMaps', () => {
    it('labels pairs and unpaired detections (ids or objects)', () => {
      const m = compare.changeMaps({ pairs: [{ a: 1, b: 2, change: 'improved' }], only_a: [3], only_b: [{ id: 4 }] });
      expect(m.a.get(1)).toBe('improved');
      expect(m.b.get(2)).toBe('improved');
      expect(m.a.get(3)).toBe('disappeared');
      expect(m.b.get(4)).toBe('appeared');
      expect(m.pairOfB.get(2)).toBe(1);
    });
  });

  describe('tracking.filterTracks', () => {
    const tracks = [
      { track_id: 1, frames: [0, 1, 2], birth: 0, end_reason: 'evicted', num_matched: 3, id_switch_frames: [] },
      { track_id: 2, frames: [1], birth: 1, end_reason: 'explicit', num_matched: 0, id_switch_frames: [] },
      { track_id: 13, frames: [2, 3, 4, 5], birth: 2, end_reason: 'sequence_end', num_matched: 4, id_switch_frames: [3], gt_track_id: 99 },
    ];
    const f = { reason: 'all', minLen: 1, minMatched: 0, query: '', sort: 'birth' };
    it('filters by reason, length, num_matched and id', () => {
      expect(tracking.filterTracks(tracks, f).map((t) => t.track_id)).toEqual([1, 2, 13]);
      expect(tracking.filterTracks(tracks, { ...f, minMatched: 1 }).map((t) => t.track_id)).toEqual([1, 13]);
      expect(tracking.filterTracks(tracks, { ...f, reason: 'evicted' }).map((t) => t.track_id)).toEqual([1]);
      expect(tracking.filterTracks(tracks, { ...f, minLen: 2, query: '1' }).map((t) => t.track_id)).toEqual([1, 13]);
      expect(tracking.filterTracks(tracks, { ...f, query: '99' }).map((t) => t.track_id)).toEqual([13]);
    });
    it('sorts', () => {
      expect(tracking.filterTracks(tracks, { ...f, sort: 'length' })[0].track_id).toBe(13);
      expect(tracking.filterTracks(tracks, { ...f, sort: 'switches' })[0].track_id).toBe(13);
    });
  });
}
