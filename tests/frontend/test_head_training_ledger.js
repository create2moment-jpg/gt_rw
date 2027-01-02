// @ts-check
/** Head in training, the ledger part: the sentences, tables and lines (js/tabs/ext/head_training_ledger_logic.js). */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const L = await import(base + 'js/tabs/ext/head_training_ledger_logic.js');
  const kind = (/** @type {any} */ over = {}) => ({
    recordings: 30, frames: 200, labels: 900, few: false, last: { obj: 0.5, bg: 0.01, found: 0.6, dist: 1.2 },
    bins: { obj: [1, 0.5], bg: [0.02, 0.01], found: [0.2, 0.6], dist: [2, 1.2] },
    place: { frames: [5, 0, 0, 0, 0, 0, 0, 0, 0, 2], obj: [1, null, null, null, null, null, null, null, null, 2], bg: [], found: [0.5, null, null, null, null, null, null, null, null, 0.1], dist: [] },
    lag: { lag_s: 0.2, se_s: 0.02, offset_m: 0.5, labels: 800, recordings: 25 }, ...over,
  });
  const answer = (/** @type {any} */ over = {}, /** @type {any} */ settings = {}) => ({
    ledger: {
      start: { settings: { seed: 1, frozen: [], ...settings }, checks: [{ level: 'fine', text: 'f', fix: '' }, { level: 'look', text: 'l', fix: '' }] },
      seen: { batches: 10, frames: 80, recordings: 40, kinds: { manual: { frames: 4, frame_share: 0.05, recordings: 2, recording_share: 0.05 }, auto: { frames: 76, frame_share: 0.95, recordings: 38, recording_share: 0.95 } }, x: [1, 2], share: { auto: [0.9, 1], manual: [0.1, 0] }, wait: [0.5, 0.1], labels_per_frame: [10, 11] },
      learn: { x: [1, 2], kinds: { auto: kind(), manual: kind() }, compare: [] },
      planned: [{ name: 'manual', kind: 'manual', share: 0.05, recordings: 60 }], ...over,
    },
  });
  const none = { ledger: null, why: 'This training has no ledger.' };

  describe('head_training_ledger.sentences', () => {
    it('never says a run is fine, only that no known fault was found', () => {
      const clean = answer();
      clean.ledger.start.checks = [{ level: 'fine', text: 'f', fix: '' }];
      expect(L.trustSentence([], clean, 30)).toEqual({ level: 'fine', text: 'No known fault found.' });
      expect(L.trustSentence([], clean, 3).level).toBe('look');
      expect(L.trustSentence([], none, 30).text).toContain('only half of the answer');
    });
    it('counts faults and points of the start check and of the pictures, the worst first', () => {
      expect(L.trustSentence([{ level: 'bad' }, { level: 'warn' }], answer(), 30)).toEqual({ level: 'bad', text: '1 fault found and 2 points to look at.' });
      expect(L.checkRows(answer()).map((/** @type {any} */ r) => r.level)).toEqual(['look', 'fine']);
      expect(L.checkRows(none)).toEqual([]);
    });
    it('says what was seen, and why not without a ledger', () => {
      expect(L.seenSentence(answer())).toBe('It saw 80 frames from 40 recordings in 10 batches; 5.0 % of the frames have manual labels.');
      expect(L.seenSentence(none)).toBe('This training has no ledger.');
      expect(L.seenSentence(answer({ seen: { frames: 0, kinds: {} } }))).toBe('No batch has been recorded yet.');
    });
    it('compares kinds only with enough recordings', () => {
      const few = answer({ learn: { x: [], compare: [], kinds: { manual: kind({ recordings: 3, few: true }), auto: kind() } } });
      expect(L.learnSentence(few)).toContain('manual 3, automatic 30');
      expect(L.learnSentence(answer({ learn: { x: [], compare: ['A against B.'], kinds: {} } }))).toBe('A against B.');
      expect(L.learnSentence(answer({ learn: { x: [], compare: [], kinds: { auto: kind() } } }))).toContain('Only automatic labels seen');
    });
    it('the line at the top has both seeds, and says when one was not recorded', async () => {
      const facts = (/** @type {any} */ settings) => Object.fromEntries(L.startFacts(answer({}, settings)) || []);
      expect(facts({ seed: 0, data_seed: 7 }).Seed).toBe('0');
      expect(facts({ seed: 0, data_seed: 7 })['Seed of the data order']).toBe('7');
      expect(facts({ seed: 1 })['Seed of the data order']).toBe('not recorded');
      expect(L.startFacts(none)).toBe(null);
      const { startLine } = await import(base + 'js/tabs/ext/head_training_ledger.js');
      const line = startLine([['a', answer({}, { data_seed: 7 })], ['old', none]]);
      expect(line.textContent).toContain('Seed of the data order: 7');
      expect(line.children.length).toBe(1);
      expect(startLine([['old', none]])).toBe(null);
    });
    it('names what differs between two trainings and that one pair proves nothing', () => {
      const a = answer({}, { seed: 1, frozen: ['b', 'a'] }), b = answer({}, { seed: 2, frozen: ['a', 'b'], validation: true });
      expect(L.differences(a, b)).toEqual([['Seed', '1', '2'], ['Validation', 'not recorded', 'on']]);
      expect(L.differenceSentence(a, b)).toBe('2 recorded settings differ.');
      expect(L.differenceSentence(a, a)).toBe('No recorded setting differs.');
      expect(L.differenceSentence(a, null)).toContain('Choose a second training');
      expect(L.differences(a, none)).toBe(null);
      expect(L.SEED_RULE).toContain('proves nothing');
    });
  });

  describe('head_training_ledger.pictures and tables', () => {
    it('tells the kinds apart by dashes, not by colour alone', () => {
      const p = L.learnPictures(answer().ledger)[0];
      expect(p.series.map((/** @type {any} */ s) => s.name)).toEqual(['manual labels', 'automatic labels']);
      expect([p.series[0].dash, p.series[1].dash]).toEqual([undefined, [6, 3]]);
    });
    it('draws the planned share beside what came, and leaves out a picture without values', () => {
      const p = L.seenPictures(answer().ledger);
      expect(p.map((/** @type {any} */ q) => q.id)).toEqual(['kinds', 'wait', 'labels']);
      expect(p[0].refLines).toEqual([{ y: 0.05, label: 'planned manual' }]);
      expect(L.learnPictures(answer({ learn: { x: [], kinds: {}, compare: [] } }).ledger)).toEqual([]);
    });
    it('keeps only places that were seen and counts the later ones together', () => {
      const t = L.placeTable(answer().ledger);
      expect(t.rows.map((/** @type {any} */ r) => r[0])).toEqual(['1', '10 and later']);
      expect(t.head.length).toBe(7);
    });
    it('words the lag as behind or ahead with its uncertainty', () => {
      const rows = L.lagRows(answer({ learn: { x: [], compare: [], kinds: { manual: kind(), auto: kind({ lag: { lag_s: -0.1, se_s: 0.01, offset_m: 0, labels: 900, recordings: 25 } }), both: kind({ lag: null }) } } }).ledger);
      expect(rows).toEqual([['manual labels', 'boxes lie 0.20 s ± 0.02 behind the labels', '0.50 m', '800', '25'], ['automatic labels', 'boxes lie 0.10 s ± 0.01 ahead of the labels', '0.00 m', '900', '25']]);
    });
    it('says no lag under 0.02 s or twice the uncertainty, and nothing with too few objects', () => {
      const said = (/** @type {any} */ lag) => L.lagRows(answer({ learn: { x: [], compare: [], kinds: { auto: kind({ lag: { offset_m: 0.3, labels: 900, recordings: 25, ...lag } }) } } }).ledger)[0][1];
      expect(said({ lag_s: -0.019, se_s: 0.001 })).toBe('no lag measurable');
      expect(said({ lag_s: 0.1, se_s: 0.06 })).toBe('no lag measurable');
      expect(said({ lag_s: null, se_s: null })).toBe('too few moving objects');
    });
    it('calls the time limit a setting', () => {
      expect(L.differences(answer({}, { time_limit: true }), answer({}, { time_limit: false }))).toEqual([['Time limit set', 'yes', 'no']]);
    });
  });
}
