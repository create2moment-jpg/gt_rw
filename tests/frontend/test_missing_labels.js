// @ts-check
/** The group "Missing" on the page GT quality (missing_labels_group.js, missing_labels_logic.js): every state, and that only its button starts the search. Made-up answers only. */
import { describe, it, expect } from './runner.js';

const wait = (ms = 0) => new Promise((r) => setTimeout(r, ms));

/** @param {string} base */
export async function register(base) {
  const G = await import(base + 'js/tabs/ext/missing_labels_group.js'), L = await import(base + 'js/tabs/ext/missing_labels_logic.js');
  const two = [{ name: 'night A', config: 'a' }, { name: 'night B', config: 'b' }], rest = { models: two, match_again: [], not_chosen: [], rules: [] };
  const kind = (/** @type {any} */ o = {}) => ({ label_kind: 'manual', recordings: 40, recordings_checked: 12, frames_checked: 1200, frames_without_pose: 0, fired: 9, fired_recordings: 5, continues_label: 0, ...o });
  const ready = (/** @type {any} */ k) => ({ ...rest, state: 'ready', about: { models: ['night A', 'night B'], searched: '100 m', range_unknown: [], kinds: [k, kind({ label_kind: 'auto', fired: 0 })] },
    rules: k.fired ? [{ rule: 'several_models', label_kind: 'manual', usage: 'test', fired: k.fired, sequences: 5, unclear: 0, largest_sequence_share: 0.1, summary: { order: 'random', of: 5, judged: 0, goal: 5, in_block: 0, block_end: false, next_case_id: 'c', range: null, no_range: 'block_open' } }] : [] });

  /** @param {any[]} answers of `summary`, the last one stays; an Error is thrown @param {any} [o] */
  async function group(answers, o = {}) {
    const asked = /** @type {string[]} */ ([]), log = /** @type {string[]} */ ([]), ctl = new AbortController(), states = /** @type {any} */ ({}), view = o.view || {};
    const api = /** @type {any} */ ({ ask: async (/** @type {string} */ path) => {
      asked.push(path);
      if (o.ask) { const r = await o.ask(path); if (r) return r; }
      const a = path !== 'summary' ? {} : answers.length > 1 ? answers.shift() : answers[0];
      if (a instanceof Error) throw a;
      return a;
    } });
    const ctx = /** @type {any} */ ({ client: { base: '' }, tabState: (/** @type {string} */ id) => (states[id] ||= {}), navigate: (/** @type {string} */ t) => log.push(`go ${t}`), store: { subscribe: () => () => {} } });
    const g = G.missingLabels(ctx, { signal: ctl.signal, api, view, pollMs: 5, state: o.state || { get: async () => ({}), post: async () => ({}) } });
    g.show('manual');
    const table = document.createElement('table'); table.append(...g.parts); document.body.append(table);
    await wait(2);
    const button = (/** @type {string} */ t) => /** @type {HTMLButtonElement} */ ([...table.querySelectorAll('button')].find((b) => (b.textContent || '').includes(t)));
    return { g, table, asked, log, states, button, text: () => table.innerText, row: () => /** @type {HTMLElement} */ (table.querySelector('[data-rule]')), end: () => { ctl.abort(); table.remove(); } };
  }

  describe('GT quality: missing labels', () => {
    it('opening the page asks for the state only; the button starts the search and the seconds count until the result', async () => {
      const p = await group([{ ...rest, state: 'not_calculated' }, { ...rest, state: 'calculating', seconds: 1.2 }, { ...rest, state: 'calculating', seconds: 2.4 }, ready(kind())]);
      await wait(20);
      expect(p.asked.join()).toBe('summary');
      expect(p.text()).toContain('other numbers wait while it runs');
      p.button('Find them').click();
      await wait(3);
      expect(p.row().innerText).toContain('searching … 1 s');
      const cancel = p.button('Cancel'); cancel.focus();
      await wait(6);
      expect(document.activeElement === cancel || !cancel.isConnected).toBe(true);          // the same button while the seconds count
      await wait(30);
      expect(p.row().innerText).toContain('5 of 12');
      expect(p.asked.join()).toBe('summary,start,summary,summary,summary');
      p.end();
    });
    it('a search that runs already is followed, also after coming back; Cancel stops it', async () => {
      let on = true;
      const p = await group([{}], { ask: async (/** @type {string} */ path) => { if (path === 'cancel') on = false; return { ...rest, state: on ? 'calculating' : 'not_calculated', seconds: 84 }; } });
      expect(p.row().innerText).toContain('84 s');
      p.button('Cancel').click();
      await wait(10);
      expect(p.button('Find them')).toBeTruthy();
      const n = p.asked.length; await wait(30);
      expect(p.asked.length).toBe(n);                                // nothing is asked any more
      expect(p.asked.includes('start')).toBe(false);
      p.end();
    });
    it('leaving the page ends the asking', async () => {
      const p = await group([{ ...rest, state: 'calculating', seconds: 3 }]);
      p.end(); await wait(8);
      const n = p.asked.length; await wait(30);
      expect(p.asked.length).toBe(n);
    });
    it('one model is not enough: which one is there, why another does not fit, and the way to put it right', async () => {
      const posts = /** @type {any[]} */ ([]);
      const need = { ...rest, state: 'needs_two_models', models: two.slice(0, 1), match_again: [{ run_id: 'r7', name: 'night C', reason: 'ignore_areas' }], not_chosen: [{ run_id: 'r8', name: 'night D', reason: 'no_config_name' }] };
      const p = await group([need, { ...rest, state: 'not_calculated' }], { state: { post: async (/** @type {string} */ path, /** @type {any} */ doc) => { posts.push([path, doc.run_id]); return { state: 'done' }; }, get: async () => ({}) } });
      for (const t of ['Here now: night A.', 'night C was matched before ignore areas were left out', 'night D does not name its config']) expect(p.text()).toContain(t);
      p.button('Match again').click(); await wait(5);
      expect(posts.join()).toBe('metrics/match,r7');
      expect(p.button('Find them')).toBeTruthy();
      expect(p.asked.includes('start')).toBe(false);
      p.end();
      const none = await group([{ ...need, models: [], match_again: [], not_chosen: [] }]);
      expect(none.text()).toContain('This folder has no model results.');
      none.button('Open Run Control').click();
      expect(none.log.join()).toBe('go launcher');
      none.end();
    });
    it('a matching that failed says so and leaves the button', async () => {
      const p = await group([{ ...rest, state: 'not_calculated', match_again: [{ run_id: 'r7', name: 'night C', reason: 'distance' }] }], { state: { post: async () => { throw new Error('the disk is full'); }, get: async () => ({}) } });
      p.button('Match again').click(); await wait(5);
      expect(p.text()).toContain('Not matched: the disk is full');
      expect(p.button('Match again')).toBeTruthy();
      p.end();
    });
    it('a failed search shows why and can be started again; so does a state that cannot be read', async () => {
      const p = await group([{ ...rest, state: 'failed', message: 'Stopped after 900 s without an answer.' }]);
      expect(/** @type {HTMLElement} */ (p.table.querySelector('[role=alert]')).textContent).toBe('Stopped after 900 s without an answer.');
      p.button('Try again').click(); await wait(5);
      expect(p.asked.join()).toBe('summary,start,summary');
      p.end();
      const q = await group([new Error('no connection'), ready(kind())]);
      expect(q.text()).toContain('cannot be read: no connection');
      q.button('Try again').click(); await wait(5);
      expect([q.row().innerText.includes('5 of 12'), q.asked.includes('start')].join()).toBe('true,false');
      q.end();
    });
    it('the result: closed like the other rules, opened with models, place and the judging; the page remembers that it was open', async () => {
      const view = {}, p = await group([ready(kind({ continues_label: 3 }))], { view });
      expect(p.button('Judge')?.offsetParent || null).toBeNull();
      p.row().dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
      for (const t of ['Found by night A and night B.', 'can share a mistake', 'Searched: 12 of 40 sequences, 1,200 frames, within 100 m.', '3 more start or end at a label']) expect(p.text()).toContain(t);
      p.button('Judge all 5 cases').click();
      expect([JSON.stringify(p.states.player.labelReview), p.log.join()].join()).toBe('{"source":"missing_labels","rule":"several_models","label_kind":"manual","order":"random"},go player');
      p.g.show('auto');
      expect(p.text()).toContain('does not prove that the labels are complete');
      p.end();
      const back = await group([ready(kind())], { view });
      expect(back.button('Judge all 5 cases').offsetParent !== null).toBe(true);
      back.end();
    });
    it('nothing searched is never "none"', () => {
      const r = L.resultOf(ready(kind({ fired: 0, frames_checked: 0, recordings_checked: 0 })), 'manual');
      expect([r.word, L.searchedText(ready(kind()).about, r).length].join()).toBe('nothing searched,0');
      expect(L.resultOf(ready(kind()), 'unknown kind').word).toBe('nothing searched');
      expect(L.resultOf(ready(kind({ fired: 0 })), 'manual').word).toBe('none');
    });
    it('the plug-in is off: nothing is shown', async () => {
      const p = await group([Object.assign(new Error('not found'), { status: 404 })]);
      expect(p.text().trim()).toBe('');
      p.end();
    });
  });
}
