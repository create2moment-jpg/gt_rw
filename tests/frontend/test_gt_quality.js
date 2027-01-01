// @ts-check
/** GT quality (tabs/ext/gt_quality.js, gt_quality_logic.js): wording that never turns "not measured" into "fine", cases that open the player, the newest report of a check. */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const P = await import(base + 'js/tabs/ext/gt_quality.js'), L = await import(base + 'js/tabs/ext/gt_quality_logic.js');
  const until = async (/** @type {() => any} */ ok) => { for (let i = 0; i < 100 && !ok(); i++) await new Promise((r) => setTimeout(r, 10)); expect(!!ok()).toBe(true); };
  const settings = { min_recordings: 20, harmless_ms: 20 };
  const fit = (/** @type {number | null} */ ms) => ({ ms, interval: ms === null ? null : [ms - 2, ms + 2], turning_recordings: ms === null ? 3 : 60 });
  const time = (/** @type {string} */ verdict, /** @type {number | null} */ ms = null) => ({ verdict, time: fit(ms), near: fit(ms), far: fit(ms), by_recording: { measured: 50, off: verdict === 'some_recordings' ? 7 : 0, worst: ms ? [{ recording_key: 'rec_w', ms: 90, se_ms: 2 }] : [] } });
  const rule = (/** @type {string} */ id, /** @type {number} */ fired = 0, /** @type {number} */ checked = 1000) => ({ rule: id, of: 'labels', unit: id === 'jump' ? 'm' : '', checked, fired, recordings: fired ? 3 : 0, recordings_checked: 9,
    by_distance: [{ from: 0, to: 50, checked, fired }, { from: 50, to: null, checked: 0, fired: 0 }], by_turn: [{ from: 0, to: 2, checked, fired }],
    cases: fired ? [{ recording_key: 'rec_1', frame_index: 12, value: 2.34, note: '', class: 'PassengerCar', distance_m: 23.4, object_key: 'car_1' }] : [] });
  const kind = (/** @type {any} */ o = {}) => ({ label_kind: 'manual', recordings: 9, frames: 90, labels: 1000, without_track: 0, rules: L.GROUPS.flatMap((/** @type {any} */ g) => g.rules).map((/** @type {any} */ r) => rule(r.id, r.id === 'jump' ? 4 : 0, r.id === 'empty' ? 0 : 1000)),
    label_time: time('too_few'), moments: { lidar: { median_ms: 3, max_ms: 9, without: 0 } }, points_by_turn: [], ...o });
  const run = (/** @type {string} */ name, /** @type {string} */ check, /** @type {string} */ mode, /** @type {string} */ status = 'ok', report = true) => ({ name, command: 'dataset_check', status, started: 1, facts: { check, mode }, report_files: report ? ['report/dataset_check.json'] : [] });

  /** @param {any} [o] */
  function page(o = {}) {
    const root = document.createElement('div'), states = /** @type {any} */ ({}), log = /** @type {string[]} */ ([]);
    document.body.append(root);
    const ctx = /** @type {any} */ ({ client: { base: '', mode: 'api' }, tabState: (/** @type {string} */ id) => (states[id] ||= {}), navigate: (/** @type {string} */ t) => log.push(`go ${t}`), store: { set: (/** @type {any} */ v) => log.push(`doc ${v.doc}`) } });
    const view = P.mount(root, ctx, { pollMs: 10, play: (/** @type {string} */ r, /** @type {number} */ f, /** @type {string} */ object) => log.push(`play ${r} ${f}${object ? ` ${object}` : ''}`), state: { post: o.post || (async () => ({ answer: { kinds: [kind(), kind({ label_kind: 'auto', labels: 77 })], settings } })) },
      launcher: { call: async () => ({ runs: o.runs || [] }), file: async (/** @type {string} */ name) => JSON.stringify({ verdict: `verdict of ${name}`, recordings_done: 5, lines: ['a', 'b'] }) } });
    const button = (/** @type {string} */ t) => /** @type {HTMLButtonElement} */ ([...root.querySelectorAll('button')].find((b) => (b.textContent || '').includes(t)));
    return { root, states, log, button, text: () => root.textContent || '', end: () => { view.unmount(); root.remove(); } };
  }

  describe('GT quality: words', () => {
    it('a few cases are never 0 %, and what was not measured is never fine', () => {
      expect([L.share(0, 10), L.share(1, 1e6), L.share(5, 1000), L.share(0, 0)].join('|')).toBe('0 %|< 0.01 %|0.50 %|–');
      expect(L.fired(rule('empty', 0, 0))).toBe('not measurable here');
      for (const v of ['fixed', 'too_few', 'unclear']) expect(L.labelTimeText(time(v), settings)).toContain('Cannot be');
      expect(L.labelTimeText(time('time_error', 48), settings)).toBe('The labels are 48 ms older than our position');
      expect(L.labelTimeText(time('time_error', -48), settings)).toContain('newer');
      expect(L.splits(rule('jump', 4)).join('|')).toBe('By distance: 0 to 50 m: 0.40 %|While we turn: 0 to 2°/s: 0.40 %');
      expect(L.headline(kind({ label_time: time('some_recordings', 3) }), settings)).toBe('Off in 7 of 50 sequences, not in all. 1 of 12 rules found something to look at; most often: jumps beside its path (0.40 %).');
    });
    it('the newest full run counts more than a later try, and a failed start is said', () => {
      const got = L.newestOf([run('t2', 'lidar_turn', 'try'), run('r1', 'lidar_turn', 'run'), run('r0', 'lidar_turn', 'run'), run('f', 'basic_counts', 'run', 'failed', false), { name: 'x', command: 'overnight' }]);
      expect([got.lidar_turn.report.name, got.lidar_turn.last.name].join()).toBe('r1,t2');
      expect(L.checkState(got.basic_counts).text).toBe('The last start failed');
      expect([L.checkState(undefined).text, L.checkState({ last: run('a', 'x', 'run', 'running', false), report: null }).live].join()).toBe('Not run yet,true');
      expect(L.checkState(got.basic_counts && { last: run('t', 'x', 'try'), report: null }).text).toContain('before it had a result');
    });
  });

  describe('GT quality: page', () => {
    it('a rule opens its cases, a case opens the player at its frame', async () => {
      const p = page();
      await until(() => p.root.querySelector('[data-rule="jump"]'));
      expect(p.text()).toContain('not measurable here');
      expect(p.root.querySelector('[data-rule="hole"]')?.getAttribute('role')).toBe(null);      // nothing to open
      /** @type {HTMLElement} */ (p.root.querySelector('[data-rule="jump"]')).click();
      p.button('2.3 m').click();
      expect(p.log.join()).toBe('play rec_1 12 car_1');
      p.button('auto labels').click();
      expect(p.text()).toContain('77 labels');
      p.button('All doubts').click();
      expect(p.log.slice(1).join()).toBe('doc docs/improvement_plans/CONCERNS.md,go docs');
      p.end();
    });
    it('a check shows its report; Try fills the form and starts nothing', async () => {
      const p = page({ runs: [run('r1', 'label_quality', 'run')] });
      await until(() => p.text().includes('verdict of r1'));
      const card = /** @type {HTMLElement} */ (p.root.querySelector('[data-check="lidar_turn"]'));
      expect(card.textContent).toContain('Not run yet');
      /** @type {HTMLButtonElement} */ ([...card.querySelectorAll('button')].find((b) => b.textContent === 'Try')).click();
      expect(JSON.stringify(p.states.launcher.values.dataset_check)).toBe('{"DCHECK_NAME":"lidar_turn","DCHECK_MODE":"try"}');
      expect(p.log.join()).toBe('go launcher');
      p.end();
    });
    it('a refusal says why and can be tried again; the training part stays usable', async () => {
      let n = 0;
      const p = page({ post: async (/** @type {string} */ path) => { if (path.endsWith('cancel')) return {}; if (n++) return { answer: { kinds: [], settings } }; throw Object.assign(new Error('the store cannot be read'), { status: 400, code: 'x' }); } });
      await until(() => p.root.querySelector('[role=alert]'));
      expect(p.root.querySelectorAll('[data-check]').length).toBe(5);      // four checks and the block Data quality
      p.button('Try again').click();
      await until(() => p.text().includes('no labelled frames'));
      p.end();
    });
  });
}
