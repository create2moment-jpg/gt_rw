// @ts-check
/**
 * Judging label suspicions: the words and ranges (label_review_logic.js), the bar with every key and state (label_review.js), opening one case (player_case.js),
 * the line on the page GT quality (label_review_line.js). Made-up cases only.
 */
import { describe, it, expect } from './runner.js';

const tick = (n = 6) => (async () => { for (let i = 0; i < n; i++) await new Promise((r) => setTimeout(r, 0)); })();

/** A promise that is settled by hand. */
function gate() {
  /** @type {(v?: any) => void} */ let open = () => {};
  /** @type {(e: any) => void} */ let fail = () => {};
  const p = new Promise((res, rej) => { open = res; fail = rej; });
  return { p, open, fail };
}
const failure = (/** @type {string} */ code, /** @type {string} */ message, status = 409) => Object.assign(new Error(message), { code, status });

/** @param {string} base */
export async function register(base) {
  const L = await import(base + 'js/tabs/ext/label_review_logic.js'), R = await import(base + 'js/tabs/ext/label_review.js'), C = await import(base + 'js/tabs/ext/player_case.js');
  const N = await import(base + 'js/tabs/ext/label_review_line.js'), A = await import(base + 'js/tabs/ext/label_review_api.js'), S = await import(base + 'js/core/store.js'), K = await import(base + 'js/components/ext/SensorCamera.js');

  /** @param {any} [o] */
  const summary = (o = {}) => ({ order: 'random', of: 50, judged: 0, new_before: 0, changed_before: 0, skipped_before: 0, found_wrong: 0, goal: 30, in_block: 0, block_end: false, next_case_id: 'c1', range: null, no_range: 'block_open', ...o });
  const range = { judged: 30, wrong: 18, fine: 8, unsure: 4, low_percent: 42, high_percent: 86 };
  const cases = Array.from({ length: 4 }, (_, i) => ({ case_id: `c${i + 1}`, position: i + 1, recording_key: `rec_${i + 1}`, frame_index: 5, object_key: `o${i + 1}`, class: 'PassengerCar', distance_m: 23.4, value: 2.44, rule_note: '' }));

  // ------------------------------------------------------------------ words
  describe('Label review: words', () => {
    it('a range only at the end of a block, and what is missing is said', () => {
      expect(L.stateText(summary())).toBe('Not judged');
      expect(L.stateText(summary({ judged: 12, in_block: 12 }))).toBe('12 of 30 judged');
      expect(L.stateText(summary({ judged: 30, block_end: true, range }))).toBe('Judged 30: label wrong in 42 to 86 % of the sequences with this suspicion');
      expect(L.stateText(summary({ judged: 30, in_block: 25, new_before: 5 }))).toBe('25 of 30 judged, 5 new cases before this point');
      expect(L.stateText(summary({ of: 4, judged: 4, no_range: 'too_few' }))).toBe('4 judged, too few for a range');
      expect(L.stateText(summary({ of: 0 }))).toContain('No case can be judged');
      expect(L.rangeText({ ...range, low_percent: 100, high_percent: 100 })).toContain('in 100 %');
    });
    it('the button names what follows', () => {
      const t = (/** @type {any} */ o) => L.goOnText(summary(o));
      expect([t({}), t({ of: 11 }), t({ of: 1 }), t({ judged: 12, in_block: 12 }), t({ judged: 30, block_end: true }), t({ judged: 50, next_case_id: null })].join('|'))
        .toBe('Judge 30 random cases|Judge all 11 cases|Judge the only case|Continue, 12 of 30|Judge 20 more|');
    });
    it('test data, few cases and one dominant sequence are said beside the numbers', () => {
      expect(L.usageText('train')).toBe('Training sequences, the first by time: not yet a rate for all training data.');
      expect(L.usageText('test')).toContain('never to set a limit');
      expect(L.limitsOf({ usage: 'test', sequences: 11, unclear: 2, largest_sequence_share: 0.35, summary: summary({ of: 11 }) }).join('|'))
        .toBe('Only 11 sequences have this case: 11 is all there is.|One sequence has 35 % of all cases; it counts once here.|2 cases left out: the track number is not unique in its frame.');
      expect(L.limitsOf({ usage: 'test', sequences: 1, unclear: 0, largest_sequence_share: 1, summary: summary({ of: 1 }) }).join()).toBe('Only 1 sequence has this case: 1 is all there is.');
    });
    it('the largest cases never give a share, and their number is not the number of sequences', () => {
      expect(L.limitsOf({ usage: 'test', sequences: 22, unclear: 0, largest_sequence_share: 0.1, summary: summary({ order: 'largest', of: 20 }) }).length).toBe(0);
      const t = L.endText(summary({ order: 'largest', of: 20, goal: 20, judged: 20, found_wrong: 14, block_end: true, next_case_id: null, no_range: 'largest_first' }), '');
      expect(t.text).toContain('Found 14 wrong labels');
      expect(t.text.includes('%')).toBe(false);
    });
  });

  // ------------------------------------------------------------------ the bar
  /** The bar over a small backend in memory. @param {any} [o] */
  async function page(o = {}) {
    const log = /** @type {string[]} */ ([]), asked = /** @type {any[]} */ ([]), ahead = /** @type {string[]} */ ([]), early = /** @type {any[]} */ ([]), closed = /** @type {string[]} */ ([]);
    const answers = /** @type {Record<string, any>} */ (o.answers || {}), order = o.order || 'random';
    const sum = () => {
      const st = cases.map((c) => answers[c.case_id]?.state), open = cases.find((c, i) => !st[i] || ['changed', 'other_models'].includes(st[i])) || cases.find((c, i) => st[i] === 'skipped'), judged = st.filter((x) => x === 'counts').length;
      return summary({ order, of: 4, goal: 4, judged, in_block: judged, block_end: judged === 4, next_case_id: open ? open.case_id : null, found_wrong: Object.values(answers).filter((a) => a.verdict === 'label_wrong').length, ...(o.summary || {}),
        range: judged === 4 && order === 'random' ? { ...range, judged: 4 } : null, no_range: order === 'largest' ? 'largest_first' : null });
    };
    const api = { ask: async (/** @type {string} */ path, /** @type {any} */ doc) => {
      asked.push([path, doc]);
      if (o.ask) { const r = await o.ask(path, doc, asked.length); if (r) return r; }
      if (path === 'queue') return { rule: doc.rule, usage: o.usage || 'test', file: '/made/up/judgements.jsonl', unit: 'm', what: 'The box is beside the line', fired: 9, sequences: 4, unclear: 0, largest_sequence_share: 0.1, cases: o.cases || cases, answers, summary: o.cases ? summary({ of: 0, next_case_id: null, no_range: 'no_cases' }) : sum(), damaged_lines: [] };
      if (doc.verdict === 'withdrawn') delete answers[doc.case_id]; else answers[doc.case_id] = { verdict: doc.verdict, note: doc.note, state: doc.verdict === 'skipped' ? 'skipped' : 'counts' };
      return { case_id: doc.case_id, answer: answers[doc.case_id] || null, summary: sum() };
    }, csv: o.csv || (async () => new Blob(['a'])) };
    const store = S.createStore({ run: 'r', seq: 's1', frame: 5 });
    const ctx = /** @type {any} */ ({ client: { base: '' }, store, navigate: (/** @type {string} */ t) => log.push(`go ${t}`) });
    const ts = { labelReview: { source: o.source || 'gt_quality', rule: 'jump', label_kind: 'manual', order } };
    const openCase = o.openCase || (async (/** @type {any} */ c) => { const at = { run: 'r', seq: `s${c.position}`, index: 5 }; store.set({ run: at.run, seq: at.seq, frame: at.index }); return { state: 'drawn', why: '', at }; });
    const view = R.createLabelReview({ ctx, ts, api, openCase, ahead: async (/** @type {any} */ c) => { ahead.push(c.case_id); return o.ahead ? o.ahead(c) : null; }, early: (/** @type {any} */ at) => early.push(at), stored: o.stored, closeCase: () => { closed.push('end'); }, showEveryBox: () => log.push('every box'), settings: () => log.push('settings') });
    document.body.append(view.bar);
    await tick();
    const key = async (/** @type {string} */ k, /** @type {any} */ more = {}, target = /** @type {EventTarget} */ (document.body)) => { const e = new KeyboardEvent('keydown', { key: k, bubbles: true, cancelable: true, ...more }); target.dispatchEvent(e); await tick(); return e; };
    const button = (/** @type {string} */ t) => /** @type {HTMLButtonElement} */ ([...view.bar.querySelectorAll('button')].find((b) => (b.textContent || '').includes(t)));
    return { view, store, ts, log, closed, asked, ahead, early, answers, key, button, text: () => view.bar.innerText || view.bar.textContent || '', line: () => view.bar.querySelector('.lr-case').textContent,
      judged: () => asked.filter((a) => a[0] === 'judge').map((a) => `${a[1].case_id} ${a[1].verdict}`), off: (/** @type {string} */ t) => button(t).getAttribute('aria-disabled') === 'true', end: () => view.destroy() };
  }

  describe('Label review: bar', () => {
    it('without a start nothing is there', () => {
      expect(R.createLabelReview(/** @type {any} */ ({ ctx: { client: {} }, ts: {} }))).toBeNull();
    });
    it('w, r, u, s answer and open the next case; the end shows the range and what test data may be used for', async () => {
      const p = await page();
      expect(p.line()).toBe('Case 1 of 4 · The box is beside the line: 2.4 m');
      expect(p.text()).toContain('PassengerCar at 23 m');
      expect(p.ahead.join()).toBe('c2');
      await p.key('w');
      expect(p.text()).toContain('Case 1: label wrong. z to undo');
      await p.key('r'); await p.key('u'); await p.key('s');
      expect(p.line()).toContain('Only skipped cases are left');
      p.button('Answer the skipped cases').click(); await tick();
      expect(p.text()).toContain('You skipped this case');
      await p.key('w');
      expect(p.judged().join()).toBe('c1 label_wrong,c2 label_fine,c3 unsure,c4 skipped,c4 label_wrong');
      expect(p.line()).toContain('Label wrong in 42 to 86 % of the sequences with this suspicion');
      expect(p.text()).toContain('never to set a limit');
      expect(document.activeElement?.textContent).toBe('Back to GT quality');
      p.button('Back to GT quality').click();
      expect([p.log.join(), String(p.ts.labelReview)].join()).toBe('go gt_quality,null');
      p.end();
    });
    it('z takes answers back, one after the other, and brings the note along; x leaves', async () => {
      const p = await page();
      await p.key('z');
      expect(p.judged().length).toBe(0);
      await p.key('e');
      const field = /** @type {HTMLInputElement} */ (p.view.bar.querySelector('input'));
      expect(document.activeElement === field).toBe(true);
      field.value = 'beside the car';
      await p.key('w', {}, field);                              // typing is never an answer
      expect(p.judged().length).toBe(0);
      await p.key('Enter', {}, field);
      await p.key('w'); await p.key('r');
      expect(p.asked.find((a) => a[0] === 'judge')[1].note).toBe('beside the car');
      await p.key('z'); await p.key('z');
      expect(p.judged().slice(2).join()).toBe('c2 withdrawn,c1 withdrawn');
      expect(p.line()).toContain('Case 1 of 4');
      expect(p.button('Note, written')).toBeTruthy();
      await p.key('e'); field.value = 'other'; await p.key('Escape', {}, field);
      await p.key('w');
      expect(p.asked[p.asked.length - 1][1].note).toBe('beside the car');      // Escape keeps what was there
      await p.key('x');
      expect(p.log.join()).toBe('go gt_quality');
      p.end();
    });
    it('z on the end screen opens the last case again; when that is not saved the end stays', async () => {
      let full = false;
      const p = await page({ ask: async (/** @type {string} */ path) => { if (path === 'judge' && full) throw failure('label_review_file', 'The answer was not saved.'); } });
      for (const k of 'wwww') await p.key(k);
      full = true;
      await p.key('z');
      expect([p.line().includes('42 to 86 %'), p.text().includes('The answer was not saved.')].join()).toBe('true,true');
      full = false;
      await p.key('z');
      expect([p.line().slice(0, 6), p.off('Label wrong')].join()).toBe('Case 4,false');
      p.end();
    });
    it('a held key, a key with Ctrl and a handled key do nothing', async () => {
      const p = await page();
      await p.key('w', { repeat: true }); await p.key('w', { ctrlKey: true }); await p.key('R', { shiftKey: true });
      const stop = (/** @type {Event} */ e) => e.preventDefault();
      document.body.addEventListener('keydown', stop); await p.key('w'); document.body.removeEventListener('keydown', stop);
      expect(p.judged().length).toBe(0);
      expect((await p.key('Enter', { repeat: true }, p.button('Label wrong'))).defaultPrevented).toBe(true);
      p.end();
    });
    it('no answer before the case is drawn; a late opening of an earlier case changes nothing', async () => {
      const gates = /** @type {any} */ ({}), signals = /** @type {any} */ ({});
      const p = await page({ openCase: (/** @type {any} */ c, /** @type {AbortSignal} */ signal) => { signals[c.case_id] = signal; return (gates[c.case_id] = gate()).p; } });
      const drawn = { state: 'drawn', why: '', at: { run: 'r', seq: 's1', index: 5 } };
      expect(p.text()).toContain('Opening');
      await p.key('w');
      expect(p.judged().length).toBe(0);
      gates.c1.open(drawn); await tick();
      await p.key('w');                                       // c2 is on its way now
      const late = gates.c2;
      await p.key('z');                                       // back to c1 before c2 came
      expect(signals.c2.aborted).toBe(true);
      late.open({ ...drawn }); await tick();
      expect([p.line().slice(0, 6), p.off('Label wrong')].join()).toBe('Case 1,true');
      p.end();
    });
    it('an answer that was not saved keeps the case open and can be sent again', async () => {
      let full = true;
      const p = await page({ ask: async (/** @type {string} */ path) => { if (path === 'judge' && full) throw failure('label_review_file', 'The answer was not saved (disk full).'); } });
      await p.key('w');
      expect(p.line()).toContain('Case 1');
      expect(p.text()).toContain('The answer was not saved');
      full = false;
      p.button('Try again').click(); await tick();
      expect(p.line()).toContain('Case 2');
      expect(p.text().includes('not saved')).toBe(false);
      p.end();
    });
    it('a second key while an answer is being saved is not an answer to the next case', async () => {
      const g = gate();
      const p = await page({ ask: async (/** @type {string} */ path) => { if (path === 'judge') await g.p; } });
      void p.key('w'); await tick(); await p.key('r');
      g.open(); await tick();
      expect([p.judged().join(), p.line().slice(0, 6)].join()).toBe('c1 label_wrong,Case 2');
      p.end();
    });
    it('the list changed: it is read again and the answers go on', async () => {
      let n = 0;
      const p = await page({ ask: async (/** @type {string} */ path) => { if (path === 'judge' && !n++) throw failure('list_changed', 'x'); } });
      await p.key('w');
      expect(p.asked.filter((a) => a[0] === 'queue').length).toBe(2);
      expect(p.text()).toContain('read again');
      await p.key('w');
      expect(p.line()).toContain('Case 2');
      p.end();
    });
    it('a case that cannot be looked at: only Skip and Unsure, with the reason and the fix', async () => {
      const at = { run: 'r', seq: 's1', index: 5 };
      let result = /** @type {any} */ ({ state: 'no_recording', why: 'No run here shows this recording.', at: null });
      const p = await page({ openCase: async () => result });
      await p.key('w'); await p.key('r');
      expect(p.judged().length).toBe(0);
      expect(p.text()).toContain('No run here shows this recording. The picture is still the one before.');
      p.button('Player settings').click();
      result = { state: 'no_box', why: 'The filters of the workbench hide this object.', at, hidden: true };
      await p.key('u');
      p.button('Show every box').click(); await tick();
      expect(p.log.join()).toBe('settings,every box');
      await p.key('s');
      expect(p.judged().join()).toBe('c1 unsure,c2 skipped');
      p.end();
    });
    it('another sequence on screen: no answer until the case is back; another frame of it is fine', async () => {
      const p = await page();
      p.store.set({ frame: 6 });
      expect([p.off('Label wrong'), !!p.button('Back to the frame of the case')].join()).toBe('false,true');
      p.store.set({ seq: 'elsewhere' });
      await p.key('w');
      expect(p.judged().length).toBe(0);
      p.button('Back to the case').click(); await tick();
      await p.key('w');
      expect(p.judged().join()).toBe('c1 label_wrong');
      p.end();
    });
    it('no cases, a list that cannot be read, and the plug-in switched off all say so', async () => {
      const none = await page({ cases: [] });
      expect(none.line()).toContain('Nothing to judge');
      none.end();
      let broken = true;
      const p = await page({ ask: async () => { if (broken) throw failure('x', 'the store cannot be read', 400); } });
      expect(p.text()).toContain('the store cannot be read');
      broken = false;
      p.button('Try again').click(); await tick();
      expect(p.line()).toContain('Case 1');
      p.end();
      const off = await page({ ask: async () => { throw Object.assign(new Error('404'), { status: 404, code: null }); } });
      expect(off.text()).toContain('switched off');
      off.end();
    });
    it('the download says when there is no file; the largest give a count', async () => {
      const p = await page({ order: 'largest', csv: async () => { throw new Error('the sensor state is off'); } });
      for (const k of 'wwrw') await p.key(k);
      expect(p.line()).toContain('Found 3 wrong labels');
      expect(p.text().includes('%')).toBe(false);
      p.button('Download for the label team').click(); await tick();
      expect(p.text()).toContain('No file: the sensor state is off');
      p.end();
    });
    it('undo brings an earlier answer back: a skip with its note, never an answer to a label that changed since', async () => {
      const p = await page({ answers: { c1: { verdict: 'skipped', note: 'far away', state: 'skipped' }, c2: { verdict: 'label_wrong', note: '', state: 'changed' }, c3: { verdict: 'unsure', note: '', state: 'counts' }, c4: { verdict: 'unsure', note: '', state: 'counts' } } });
      expect(p.line()).toContain('Case 2');
      expect(p.text()).toContain('The label has changed since your answer. Please judge again.');
      await p.key('r');
      expect(p.text()).toContain('You skipped this case');
      await p.key('w'); await p.key('z');
      expect(JSON.stringify(p.answers.c1)).toBe('{"verdict":"skipped","note":"far away","state":"skipped"}');
      expect(p.text()).toContain('Case 1: back to skipped');
      await p.key('z');
      expect(p.judged().join()).toBe('c2 label_fine,c1 label_wrong,c1 skipped,c2 withdrawn');
      p.end();
    });
    it('a next case that is not in the list: the list is read again; when it still does not fit, that is said', async () => {
      const o = /** @type {any} */ ({ summary: null });
      o.ask = async (/** @type {string} */ path) => { o.summary = path === 'judge' || o.stuck ? { next_case_id: 'gone' } : null; };
      const p = await page(o);
      await p.key('w');
      expect([p.line().slice(0, 6), p.asked.filter((a) => a[0] === 'queue').length, p.text().includes('read again')].join()).toBe('Case 2,2,true');
      o.stuck = true;
      await p.key('w');
      expect([p.line(), p.asked.filter((a) => a[0] === 'queue').length, !!p.button('Try again')].join()).toBe('The cases cannot be read,3,true');
      p.end();
    });
    it('the end says what a training rate is worth and where the answers are stored', async () => {
      const p = await page({ usage: 'train' }), stored = /** @type {HTMLElement} */ (p.view.bar.querySelector('.lr-file'));
      expect(stored.hidden).toBe(true);
      for (const k of 'wwww') await p.key(k);
      expect(p.text()).toContain('Training sequences, the first by time: not yet a rate for all training data.');
      expect([stored.hidden, stored.querySelector('code')?.textContent].join()).toBe('false,/made/up/judgements.jsonl');
      p.button('Copy path').click(); await tick();
      expect(/^(Path copied|The browser does not allow copying here)/.test(p.view.bar.querySelector('.lr-said')?.textContent || '')).toBe(true);
      p.end();
    });
    it('the path of the case stands in the bar, or why there is none; never the one of the case before', async () => {
      const ego = [0, 1, 2].map((i) => ({ frame_index: i, frame_time_ns: i * 4e8, ego_x_m: 0, ego_y_m: 0, ego_yaw_deg: 0 }));
      const rows = [0, 1, 2].map((i) => ({ object_key: i === 1 ? 'o1' : `x${i}`, track_id: 't', frame_index: i, x_m: 5 * i, y_m: i === 1 ? 2.44 : 0, class: 'PassengerCar', length_m: 4, width_m: 2, yaw_deg: 0 }));
      const gates = /** @type {any} */ ({});
      const p = await page({ stored: () => ({ rows, ego }), openCase: (/** @type {any} */ c) => (gates[c.case_id] = gate()).p });
      const slot = /** @type {HTMLElement} */ (p.view.bar.querySelector('.lr-path')), at = { run: 'r', seq: 's1', index: 5 };
      gates.c1.open({ state: 'drawn', why: '', at }); await tick();
      expect(slot.querySelector('svg')?.getAttribute('aria-label')).toContain('Marked: 2.4 m beside the line');
      await p.key('w');
      expect([slot.hidden, slot.childNodes.length].join()).toBe('false,0');
      gates.c2.open({ state: 'drawn', why: '', at }); await tick();
      expect(slot.textContent).toBe('No path: this label is not in the stored facts.');
      await p.key('w'); gates.c3.open({ state: 'no_recording', why: 'nowhere', at: null }); await tick();
      expect(slot.hidden).toBe(true);
      p.end();
    });
    it('the frame of the next case is loaded early, but not after the player was left', async () => {
      const g = gate(), at = { run: 'r', seq: 's2', index: 5 };
      const p = await page({ ahead: () => at });
      expect(p.early.length).toBe(1);
      p.end();
      const q = await page({ ahead: () => g.p });
      q.end(); g.open(at); await tick();
      expect([q.ahead.length, q.early.length].join()).toBe('1,0');
    });
    it('after leaving no key answers and a late answer is ignored', async () => {
      const g = gate();
      const p = await page({ ask: async (/** @type {string} */ path) => { if (path === 'judge') await g.p; } });
      await p.key('w');
      p.end();
      g.open(); await tick();
      await p.key('r');
      expect([p.judged().length, document.querySelectorAll('.lr-bar').length].join()).toBe('1,0');
    });
  });

  // ------------------------------------------------------------------ one case on the screen
  describe('Label review: cases without a label', () => {
    const seen = cases.map((c) => ({ ...c, object_key: '', value: 9, seen_by: ['night A', 'night B'], boxes: [] }));
    it('the words for the same counting', () => {
      const M = 'missing_labels';
      expect(L.answersOf(M).map((/** @type {any} */ a) => `${a.key} ${a.name} ${a.verdict}`).join()).toBe('w Label missing label_wrong,r No label needed label_fine,u Unsure unsure');
      expect(L.answersOf().map((/** @type {any} */ a) => a.name).join()).toBe('Label wrong,Label fine,Unsure');
      expect(L.reasonText({ ...seen[0], distance_m: 31.2 }, { what: 'x', unit: 'frames' })).toBe('2 models see a PassengerCar at 31 m in 9 frames, no label');
      expect(L.stateText(summary({ judged: 30, block_end: true, range }), M)).toBe('Judged 30: a label is really missing in 42 to 86 % of the sequences with such a suspicion');
      expect(L.endText(summary({ judged: 30, block_end: true, range }), '', M).text).toContain('18 missing, 8 not needed, 4 unsure');
      expect(L.limitsOf({ usage: 'test', sequences: 40, unclear: 1, largest_sequence_share: 0.1, summary: summary({ other_models: 12 }) }, M).join('|'))
        .toBe('1 case left out: an earlier answer fits more than one of them.|12 answers were given with other models and do not count here.');
    });
    it('the bar asks whether a label is missing; an answer about other models is asked again and undo never brings it back as one about these', async () => {
      const p = await page({ source: 'missing_labels', answers: { c1: { verdict: 'label_wrong', note: '', state: 'other_models' } }, ask: async (/** @type {string} */ path) => { if (path === 'queue') for (const [i, c] of cases.entries()) Object.assign(c, seen[i]); } });
      try {
        expect(p.line()).toBe('Case 1 of 4 · 2 models see a PassengerCar at 23 m in 9 frames, no label');
        expect(p.text()).toContain('You answered this with other models. Please judge again.');
        expect(p.text()).toContain('Look at camera and lidar first');
        await p.key('r');
        expect(p.text()).toContain('Case 1: no label needed. z to undo');
        await p.key('z');
        expect(p.judged().join()).toBe('c1 label_fine,c1 withdrawn');
        for (const k of 'wwww') await p.key(k);
        expect(p.line()).toContain('A label is really missing in');
        expect(p.closed.length).toBe(1);
      } finally { p.end(); for (const c of cases) { delete (/** @type {any} */ (c)).seen_by; delete (/** @type {any} */ (c)).boxes; Object.assign(c, { value: 2.44, object_key: `o${c.position}` }); } }
    });
    it('no answer of the search any more: the way back, not "Try again"', async () => {
      for (const [state, text] of [['not_calculated', 'Start it on the page'], ['calculating', 'is still running']]) {
        const p = await page({ source: 'missing_labels', ask: async () => { throw Object.assign(failure('not_calculated', 'The search was not run. Start it on the page GT quality.'), { details: { state } }); } });
        expect(p.line()).toBe('The cases are not there yet');
        expect(p.text()).toContain(text);
        expect(p.button('Try again')).toBe(undefined);
        p.button('Back to GT quality').click();
        expect(p.log.join()).toBe('go gt_quality');
        p.end();
      }
    });
  });

  describe('Label review: opening a case', () => {
    /** @param {any} [o] */
    function screen(o = {}) {
      const on = /** @type {Record<string, Set<(e: any) => void>>} */ ({}), st = { facts: 'waiting', key: '', found: /** @type {any} */ ({ box: { center: [20, 1, 1], size: [4, 2, 1.5], yaw: 0 }, shown: true }) }, log = /** @type {string[]} */ ([]);
      const bus = { on: (/** @type {string} */ n, /** @type {any} */ f) => { (on[n] ||= new Set()).add(f); return () => on[n].delete(f); }, emit: (/** @type {string} */ n, /** @type {any} */ e) => [...(on[n] || [])].forEach((f) => f(e)) };
      const store = S.createStore({ run: 'x', seq: 'x', frame: 0 });
      const ss = { locate: async () => o.at || { at: { run: 'r', seq: 's', index: 3 }, why: '' }, placed: () => st.facts, missing: () => 'No stored facts for this sequence.', boxOf: () => st.found, selectObject: (/** @type {string} */ k) => log.push(`select ${k}`), showModelBoxes: (/** @type {any} */ c) => { if (c) log.push(`boxes of ${c.case_id}`); } };
      const orbit = { cam: { target: [0, 0, 0], dist: 1 } };
      const opener = C.createCaseOpener({ ctx: /** @type {any} */ ({ store, bus }), ss, rendered: () => st.key, longestMs: o.longestMs, views: () => ({ bev: { width: 400, height: 400, setView: (/** @type {any} */ v) => log.push(`bev ${v.cx} ${v.cy}`) }, orbit, camera: { focusBox: () => log.push('camera') }, draw: () => log.push('draw') }) });
      return { st, bus, store, orbit, log, left: () => Object.values(on).reduce((n, s) => n + s.size, 0), open: (signal = new AbortController().signal, c = /** @type {any} */ ({ recording_key: 'k', frame_index: 7, object_key: 'o' })) => opener.openCase(c, signal) };
    }
    it('waits for the picture and the facts, then selects the object and puts it in the middle of every view', async () => {
      const s = screen(), p = s.open();
      let ended = false; void p.then(() => { ended = true; });
      await tick();
      expect(s.store.getState().frame).toBe(3);
      s.st.key = 'r/s/3'; s.bus.emit('frame-rendered', {}); await tick();
      expect(ended).toBe(false);                                // drawn, but the facts are not there
      s.st.facts = 'yes'; s.bus.emit('facts-settled', {});
      expect((await p).state).toBe('drawn');
      expect(s.log.join()).toBe('select o,bev 20 1,camera,draw');
      expect([s.orbit.cam.target[0], s.left()].join()).toBe('20,0');
    });
    it('a case without a label: what the models see is drawn from the start, its box is in the middle and nothing is selected', async () => {
      const s = screen({ at: { at: { run: 'r', seq: 's', index: 3 }, why: '' } });
      s.store.set({ selectedGt: 4 });
      Object.assign(s.st, { facts: 'yes', key: 'r/s/3', found: null });
      const got = await s.open(undefined, { case_id: 'm1', recording_key: 'k', frame_index: 7, object_key: '', x_m: 31, y_m: -3, z_m: 0.8, length_m: 4.5, width_m: 1.9, height_m: 1.6, yaw_deg: 90, boxes: [['A', 7]] });
      expect([got.state, s.log.join(), s.orbit.cam.target.join(), String(s.store.getState().selectedGt)].join('|')).toBe('drawn|boxes of m1,bev 31 -3,camera,draw|31,-3,0.8|null');
    });
    it('no box, a hidden box, no recording, no facts, a failed frame and a frame that never comes', async () => {
      const ready = (/** @type {any} */ found) => { const s = screen(); Object.assign(s.st, { facts: 'yes', key: 'r/s/3', found }); return s.open(); };
      expect((await ready(null)).state).toBe('no_box');
      expect((await ready({ box: {}, shown: false })).hidden).toBe(true);
      expect((await screen({ at: { at: null, why: 'nowhere' } }).open()).why).toBe('nowhere');
      const none = screen(); none.st.facts = 'none';
      expect((await none.open()).why).toBe('No stored facts for this sequence.');
      const bad = screen(), p = bad.open(); await tick(); bad.bus.emit('frame-failed', { message: 'the file is gone' });
      expect([(await p).why, bad.left()].join()).toBe('the file is gone,0');
      expect((await screen({ longestMs: 5 }).open()).why).toContain('was not drawn within');
    });
    it('another case ends the wait', async () => {
      const s = screen(), ctl = new AbortController(), p = s.open(ctl.signal);
      await tick(); ctl.abort();
      let name = ''; try { await p; } catch (e) { name = /** @type {any} */ (e).name; }
      expect([name, s.left()].join()).toBe('AbortError,0');
    });
    it('the camera zooms to the box and keeps the place when its pane gets another size; behind the camera it shows everything', () => {
      const host = document.createElement('div'); host.style.width = '400px'; document.body.append(host);
      const cam = new K.SensorCamera(host), forward = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]];
      cam.setCamera({ id: 'c', R: forward, t: [0, 0, 1.5], intrinsics: { fu: 500, fv: 500, u0: 500, v0: 300 }, image_size: [1000, 600] }, null);
      cam.focusBox({ center: [30, 6, 1], size: [4, 2, 1.5], yaw: 0 });
      const middle = () => (cam.pan.x + cam.baseW / 2) / cam.width;          // share of the picture in the middle of the view
      const want = (500 - 500 * Math.atan2(6, 30)) / 1000;
      expect(cam.zoom).toBeGreaterThan(2);
      expect(middle()).toBeCloseTo(want, 0.02);
      host.style.width = '300px'; cam._resize();
      expect(middle()).toBeCloseTo(want, 0.02);
      cam.focusBox({ center: [-30, 0, 1], size: [4, 2, 1.5], yaw: 0 });
      expect(cam.zoom).toBe(1);
      cam.destroy(); host.remove();
    });
  });

  // ------------------------------------------------------------------ the line on the page GT quality
  describe('Label review: line on GT quality', () => {
    const line = async (/** @type {any} */ answer, rule = 'jump') => {
      const states = /** @type {any} */ ({}), log = /** @type {string[]} */ ([]);
      const api = { ask: async () => { log.push('asked'); if (answer instanceof Error) throw answer; return { rules: [{ rule: 'jump', label_kind: 'manual', usage: 'test', fired: 9, sequences: 50, unclear: 0, largest_sequence_share: 0.1, summary: answer }] }; } };
      const el = N.reviewLine(/** @type {any} */ ({ client: { base: '' }, store: S.createStore({ tab: 'gt_quality' }), tabState: (/** @type {string} */ t) => (states[t] ||= {}), navigate: (/** @type {string} */ t) => log.push(t) }), { rule, label_kind: 'manual' }, new AbortController().signal, api);
      await tick();
      return { el, states, log };
    };
    it('shows the state and starts the player with what is judged', async () => {
      const a = await line(summary({ judged: 12, in_block: 12 }));
      expect(a.el.textContent).toBe('12 of 30 judgedContinue, 12 of 30Largest first');
      /** @type {HTMLButtonElement} */ (a.el.querySelectorAll('button')[1]).click();
      expect(JSON.stringify(a.states.player.labelReview)).toBe('{"source":"gt_quality","rule":"jump","label_kind":"manual","order":"largest"}');
      expect(a.log.join()).toBe('asked,player');
      expect((await line(summary({ judged: 30, block_end: true, range }))).el.textContent).toContain('never to set a limit');
    });
    it('another tab ends the judging, also before the player was there; a rebuilt player goes on', async () => {
      const store = S.createStore({ tab: 'gt_quality' }), player = /** @type {any} */ ({});
      const ctx = /** @type {any} */ ({ client: { base: '' }, store, tabState: () => player, navigate: (/** @type {string} */ tab) => store.set({ tab }) });
      const el = N.reviewLine(ctx, { rule: 'jump', label_kind: 'manual' }, new AbortController().signal, { ask: async () => ({ rules: [{ rule: 'jump', label_kind: 'manual', usage: 'test', fired: 9, sequences: 50, unclear: 0, largest_sequence_share: 0.1, summary: summary() }] }) });
      await tick();
      const [random, largest] = /** @type {any} */ (el.querySelectorAll('button'));
      random.click();
      store.set({ seq: 's', frame: 3 });
      expect(player.labelReview?.order).toBe('random');
      store.set({ tab: 'docs' });
      expect(player.labelReview).toBeNull();
      store.set({ tab: 'gt_quality' }); largest.click();
      expect(player.labelReview?.order).toBe('largest');
    });
    it('the plug-in is off: nothing; another failure is said; other rules ask nothing', async () => {
      expect((await line(Object.assign(new Error('x'), { status: 404 }))).el.hidden).toBe(true);
      const bad = await line(new Error('the file cannot be read'));
      expect([bad.el.hidden, bad.el.textContent?.includes('the file cannot be read')].join()).toBe('false,true');
      expect((await line(summary(), 'missing_frames')).log.length).toBe(0);
    });
    it('the client speaks to its own routes and waits while another page calculates', async () => {
      const urls = /** @type {string[]} */ ([]);
      const api = new A.LabelReviewApi('', /** @type {any} */ (async (/** @type {string} */ u, /** @type {any} */ o) => { urls.push(`${u} ${o.body || ''}`); return new Response(u.includes('export') ? 'a,b' : '{}'); }));
      await api.ask('summary', { source: 'gt_quality' }, new AbortController().signal);
      expect(urls[0]).toContain('/api/x/label_review/summary {"source":"gt_quality","client":"label_review_');
      expect(await (await api.csv('test', new AbortController().signal)).text()).toBe('a,b');
      expect(urls[1]).toContain('/api/x/label_review/export?usage=test');
    });
  });
}
