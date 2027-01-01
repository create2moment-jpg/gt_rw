// @ts-check
/** The card "Error while we turn" of the Scorecard: what it says for one and for several models. */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const C = await import(`${base}js/tabs/ext/turning_card.js`);
  const fit = (/** @type {number | null} */ ms, /** @type {number} */ by = 5) => ({ ms, interval: ms === null ? null : [ms - by, ms + by], frames: 9, recordings: 30, turning_recordings: ms === null ? 3 : 30 });
  const answer = (/** @type {string} */ verdict, /** @type {number | null} */ ms) => ({ verdict, time: fit(ms), heading: fit(ms), by_recording: { measured: 30, off: verdict === 'some_recordings' ? 6 : 0, worst: verdict === 'some_recordings' || ms === 52 ? [{ recording_key: 'rec_9', ms: 61, se_ms: 3 }] : [] }, settings: { min_recordings: 20, harmless_ms: 20, found_distance_m: 2 },
    bins: [{ from: 0, to: 2, frames: 4, recordings: 2, error_m: 0, spread_m: 0.1, found: 0.9 }, { from: 15, to: null, frames: 0, recordings: 0, error_m: null, spread_m: null, found: null }] });
  describe('turning_card', () => {
    it('says what a result means and what to look at next', () => {
      const late = answer('time_error', 52), early = answer('time_error', -52), none = answer('none', 1), few = answer('too_few', null);
      expect([late, early, none, few].map(C.verdictText).join('|')).toBe('Boxes are late against the labels|Boxes are early against the labels|No common time error above 20 ms|Cannot be said: 3 sequences with turning and parked vehicles, 20 are needed');
      expect(`${C.timeText(late.time)}|${C.timeText(early.time)}|${C.timeText(few.time)}`).toBe('+52 ms (+47 to +57)|−52 ms (−57 to −47)|–');
      expect(C.nextLine([late, answer('time_error', 50)])).toContain('look at the labels');
      expect(C.nextLine([late, none])).toContain('models differ');
      expect(C.nextLine([late])).toContain('add a second model');
      expect(C.nextLine([none, none])).toContain('not where');
      expect(C.nextLine([few])).toBe('');
      const some = answer('some_recordings', 4), drift = answer('position_only', 40);
      expect(`${C.verdictText(some)}|${C.verdictText(drift)}`).toBe('Off in 6 of 30 sequences, not in all|Position drifts, heading does not: no time error');
      expect(C.nextLine([some, none])).toContain('Play the worst');
      expect(C.nextLine([drift])).toContain('not at its clock');
    });
    it('asks only when pressed, one model after the other, waits while another answer is calculated, and a refusal stays in its row', async () => {
      /** @type {string[]} */ const asked = [];
      let busy = true;
      const api = { post: async (/** @type {string} */ path, /** @type {any} */ b) => {
        if (path === 'metrics/cancel') return {};
        asked.push(`${path} ${b.runs.join()} ${b.label_kind}`);
        if (busy) { busy = false; throw Object.assign(new Error('busy'), { code: 'busy' }); }
        if (b.runs[0] === 'y') throw Object.assign(new Error('match it again'), { code: 'bad_request' });
        return { answer: answer('time_error', 52) };
      } };
      const t = C.createTurningCard({ base: '', models: [{ id: 'x', name: 'X' }, { id: 'y', name: 'Y' }], kind: 'manual', play: (/** @type {string} */ id, /** @type {string} */ rec) => asked.push(`play ${id} ${rec}`), api: /** @type {any} */ (api) });
      expect(asked.length).toBe(0);
      await t.run();
      expect(asked.join('|')).toBe('metrics/turning x manual|metrics/turning x manual|metrics/turning y manual');
      const rows = [...t.el.querySelectorAll('tbody tr')].map((r) => r.textContent || '');
      expect(rows[0]).toContain('+52 ms (+47 to +57)');
      expect(rows[0]).toContain('0.00 m · 90 %–');
      expect(rows[1]).toContain('match it again');
      expect(/** @type {HTMLButtonElement} */ (t.el.querySelector('button')).hidden).toBe(false);
      /** @type {HTMLElement} */ (t.el.querySelector('tbody button')).click();
      expect(asked[asked.length - 1]).toBe('play x rec_9');
      t.unmount();
    });
  });
}
