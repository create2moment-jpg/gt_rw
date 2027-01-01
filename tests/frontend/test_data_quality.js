// @ts-check
/** The block "Data quality: what would we lose?" of the page GT quality (data_quality_block.js, data_quality_logic.js): every state says what it is and what to do next, and nothing judges. */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const P = await import(base + 'js/tabs/ext/gt_quality.js'), L = await import(base + 'js/tabs/ext/data_quality_logic.js');
  const until = async (/** @type {() => any} */ ok) => { for (let i = 0; i < 100 && !ok(); i++) await new Promise((r) => setTimeout(r, 10)); expect(!!ok()).toBe(true); };
  const LIMITS = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1];
  const spread = (/** @type {string} */ count, /** @type {string} */ labels, /** @type {string} */ verdict, fired = 90) => ({ check: 'label_quality', count, labels, splits: 1000, with_faults: fired ? 60 : 0, checked: 9000, fired, real: fired ? [0.62, 0.8, 0.95] : [], chance: fired ? [0.14, 0.27, 0.48] : [], verdict });
  const row = (/** @type {string} */ group, /** @type {string} */ value, /** @type {number} */ splits, /** @type {number[]} */ out) => ({ group, value, splits, judged: splits - 1, left_out: out });
  const limits = (/** @type {string} */ count, /** @type {number[]} */ out) => ({ check: 'label_quality', count, min_checked: 50, limits: LIMITS, rows: [row('all', '', 1000, out), row('label_kind', 'auto', 900, out), row('time_of_day', 'night', 100, out), row('time_of_day', 'unknown', 40, out)] });
  /** A report as split_quality writes it. @param {any} [o] @param {any} [part] */
  const report = (o = {}, part = {}) => ({ mode: 'report', policy: 'report_only', source: { dataset: 'made_up', version: 3, label_stream: 'label_x' }, splits: 1000, missing: 0, failed: 0, measured: 990, blocked: [], list_written: false,
    usages: { train: { splits: 1000, verdicts: { keep: 1000 }, review: 0, left_out: 0, checks: { label_quality: { version: 1, status: { ok: 990, not_applicable: 10 }, why: { not_applicable: { 'no labels of this task': 10 } } } },
      spread: [spread('hole', 'auto', 'spread evenly'), spread('jump', 'auto', 'piles up'), spread('double', 'auto', 'no faults', 0), spread('jump', 'manual', 'too few to tell', 3)], limits: [limits('hole', [0, 0, 0, 0, 0, 0]), limits('jump', [300, 200, 100, 50, 20, 1])], policy_by_group: [], ...part } }, ...o });
  const page = (/** @type {any} */ doc, o = {}) => ({ headline: 'REPORT ONLY: nothing was left out and no list was written.', next: 'nothing to do, these checks found no faults.', rules: 'today', rules_note: '', list: '', report: doc, ...o });
  const label = (/** @type {any} */ o = {}) => ({ name: 'label1', command: 'dataset_check', status: 'ok', started: 100, ended: 150, facts: { check: 'label_quality', mode: 'run', split: 'TRAIN', labels: 'all', recordings: '', out: '/out/a' }, report_files: ['report/dataset_check.json'], ...o });
  const mine = (/** @type {any} */ o = {}) => ({ name: 'dq1', command: 'data_quality', status: 'ok', started: 200, path: '/runs/dq1', facts: { results: '/out/a/label_quality', policy: '' }, report_files: ['report/data_quality.json'], ...o });

  /** The page with these runs; `file` is the report of the run data_quality. @param {any[]} runs @param {any} [file] */
  async function open(runs, file) {
    const root = document.createElement('div'), states = /** @type {any} */ ({}), log = /** @type {string[]} */ ([]), feed = { runs };
    document.body.append(root);
    const ctx = /** @type {any} */ ({ client: { base: '', mode: 'api' }, tabState: (/** @type {string} */ id) => (states[id] ||= {}), navigate: (/** @type {string} */ t) => log.push(`go ${t}`), store: { set: (/** @type {any} */ v) => log.push(`doc ${v.doc}`) } });
    const view = P.mount(root, ctx, { pollMs: 10, state: { post: async () => ({ answer: { kinds: [], settings: {} } }) },
      launcher: { call: async () => ({ runs: feed.runs }), file: async (/** @type {string} */ _run, /** @type {string} */ path) => JSON.stringify(path.includes('data_quality') ? file : { verdict: 'v', recordings_done: 5, lines: [] }) } });
    const box = () => /** @type {HTMLElement} */ (root.querySelector('[data-check="data_quality"]'));
    await until(box);
    const button = (/** @type {string} */ t) => /** @type {HTMLButtonElement} */ ([...box().querySelectorAll('button')].find((b) => (b.textContent || '').includes(t)));
    return { box, button, states, log, feed, text: () => box().textContent || '', form: () => states.launcher.values, end: () => { view.unmount(); root.remove(); } };
  }

  describe('Data quality block: words', () => {
    it('only a Run of the label check that came to its end counts', () => {
      const ids = (/** @type {any[]} */ runs) => { const f = L.lossRuns(runs); return [f.last, f.shown, f.labels].map((r) => r && r.name).join() + `,${f.labelsLive}`; };
      expect(ids([label({ facts: { check: 'label_quality', mode: 'try' } }), label({ status: 'interrupted' }), label({ facts: { check: 'lidar_turn', mode: 'run' } })])).toBe(',,,false');
      expect(ids([mine({ name: 'dq2', status: 'failed', report_files: [] }), label({ name: 'b', status: 'running', report_files: [] }), mine(), label()])).toBe('dq2,dq1,label1,true');
    });
    it('a few are never 0 %, and groups and reasons are words', () => {
      expect([L.percent(0), L.percent(1, 5000), L.percent(0.034), L.percent(0.62), L.percent(1, 0)].join('|')).toBe('0 %|< 0.1 %|3.4 %|62 %|–');
      expect([L.groupName({ group: 'all', value: '' }), L.groupName({ group: 'label_kind', value: 'auto' }), L.groupName({ group: 'time_of_day', value: 'unknown' })].join('|')).toBe('All splits|Labels: auto|Time of day: unknown');
      expect(L.gaps({ checks: { c: { status: { ok: 5, failed: 2, missing: 1200, not_measurable: 3 }, why: { failed: { OSError: 2 }, not_measurable: { 'no labelled frames': 3 } } } } }).join('|'))
        .toBe('3 cannot be judged: 3 × no labelled frames|2 failed to read: 2 × OSError|1,200 missing, not measured yet');
      expect(L.faults(report().usages.train, 'auto').rows.map((/** @type {any} */ r) => r.count).join()).toBe('jump,hole');
      expect(L.faults(report().usages.train, 'auto').none.join()).toBe('Two boxes on one place');
    });
  });

  describe('Data quality block: states', () => {
    it('no finished label check: says so and opens that form', async () => {
      const p = await open([label({ facts: { check: 'label_quality', mode: 'try' } })]);
      expect(p.text()).toContain('Needs the label check first');
      expect(p.text()).toContain('A Try is not enough');
      p.button('Start the label check').click();
      expect(JSON.stringify(p.form())).toBe('{"dataset_check":{"DCHECK_NAME":"label_quality","DCHECK_MODE":"run","DCHECK_LABELS":"all","DCHECK_RECORDINGS":""}}');
      expect(p.log.join()).toBe('go launcher');
      p.end();
    });
    it('a label check on a selection is not enough, and the page says that before anything starts', async () => {
      for (const more of [{ labels: 'manual', recordings: '' }, { labels: 'all', recordings: '1000' }]) {
        const p = await open([label({ facts: { check: 'label_quality', mode: 'run', ...more } })]);
        expect(p.text()).toContain('ran on a selection');
        expect(!!p.button('Start the label check')).toBe(true);
        p.end();
      }
    });
    it('the label check runs: nothing to press yet', async () => {
      const p = await open([label({ status: 'running', report_files: [] })]);
      expect(p.text()).toContain('The label check is still running');
      expect(p.box().querySelectorAll('button').length).toBe(0);
      p.end();
    });
    it('never run: opens the form with the newest label check, without a policy', async () => {
      const p = await open([label()]);
      expect(p.text()).toContain('Not run yet');
      p.button('Open the form').click();
      expect(JSON.stringify(p.form())).toBe('{"data_quality":{"DQ_RESULTS":"","DQ_POLICY":""}}');
      p.end();
    });
    it('while it runs the page follows, and a failed start says why', async () => {
      const p = await open([mine({ status: 'running', report_files: [] }), label()]);
      expect(p.text()).toContain('Running');
      p.feed.runs = [mine({ status: 'failed', report_files: [], outcome: { kind: 'failed', headline: 'CONVERSION FAILED: the dataset has moved' } }), label()];
      await until(() => p.text().includes('The last start failed'));
      expect(p.text()).toContain('the dataset has moved');
      p.button('Log').click();
      expect(p.states.launcher.run).toBe('dq1');
      p.end();
    });
    it('report only: the spread beside chance, a fault opens what a limit costs, by keyboard too', async () => {
      const p = await open([mine(), label()], page(report()));
      expect(p.text()).toContain('Report only');
      expect(p.text()).toContain('990 of 1,000 training splits measured');
      const line = () => /** @type {HTMLElement} */ (p.box().querySelector('[data-fault="jump"]'));
      expect(line().textContent).toContain('62 % / 14 %80 % / 27 %95 % / 48 %piles up');
      expect(p.text()).toContain('No faults: Two boxes on one place.');
      expect(p.text()).toContain('Look at 30 cases each of: Jumps beside its path.');
      line().dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
      expect(line().getAttribute('aria-expanded')).toBe('true');
      expect(document.activeElement === line()).toBe(true);
      expect(p.text()).toContain('Time of day: unknown');
      expect(p.text()).toContain('30 %');
      /** @type {HTMLElement} */ (p.box().querySelector('[data-fault="hole"]')).click();
      expect(p.text()).toContain('No limit of 0.1 % or more would leave out a split.');
      p.button('manual labels').click();
      expect(p.text()).toContain('too few to tell');
      p.button('How to write a policy').click();
      expect(p.log.join()).toBe('doc features/gt_quality.md#write-a-policy,go docs');
      expect(p.box().querySelectorAll('.badge-tp, .badge-fp, .badge-warn, .badge-fn').length).toBe(0);      // nothing is called good or bad
      p.end();
    });
    it('partial: what is missing and why, the label check goes on, and an older result says so', async () => {
      const doc = report({ missing: 7, failed: 2 }, { checks: { label_quality: { version: 1, status: { ok: 991, missing: 7, failed: 2 }, why: { failed: { OSError: 2 } } } } });
      const p = await open([label({ started: 300, ended: 350 }), mine()], page(doc, { headline: 'PARTIAL, 7 missing and 2 failed of 1000 splits.', rules: 'not_recorded', rules_note: 'did not record its rules' }));
      for (const t of ['Partial · Report only', '7 missing, not measured yet', '2 failed to read: 2 × OSError', 'it continues', 'The label check has run again since then', 'did not record its rules']) expect(p.text()).toContain(t);
      expect([...p.box().querySelectorAll('button')].filter((b) => b.textContent === 'Decide again').length).toBe(1);
      p.button('Continue the label check').click();
      expect([p.form().dataset_check.DCHECK_MODE, p.form().dataset_check.DCHECK_OUT, p.form().dataset_check.DCHECK_SPLIT].join()).toBe('run,/out/a,TRAIN');      // the same folder: only so it continues
      p.end();
    });
    it('the hint compares when the label check ended, of the same split only', () => {
      const old = page(report()), newer = (/** @type {any} */ o, file = old) => L.labelsNewer(L.lossRuns([mine(), label(o), label()]), file);
      expect(newer({ started: 90, ended: 250 })).toBe(true);           // started before the result, finished after it
      expect(newer({ started: 90, ended: 190 })).toBe(false);
      expect(newer({ started: 210, ended: 250 })).toBe(true);          // the same folder, continued
      expect(newer({ started: 210, ended: null, status: 'running' })).toBe(false);
      const val = { started: 300, ended: 350, facts: { ...label().facts, split: 'VAL', out: '/out/val' } };
      expect(newer(val)).toBe(false);
      expect(newer(val, page({ ...report(), usages: { val: report().usages.train } }))).toBe(true);
    });
    it('the label check goes on in the folder of the shown result, never in that of a newer one', async () => {
      const doc = report({ missing: 7 });
      for (const facts of [{ split: 'VAL', out: '/out/val' }, { split: 'TRAIN', out: '/out/b' }]) {
        const p = await open([label({ started: 300, ended: 350, facts: { ...label().facts, ...facts } }), mine(), label()], page(doc));
        p.button('Continue the label check').click();
        expect([p.form().dataset_check.DCHECK_OUT, p.form().dataset_check.DCHECK_SPLIT].join()).toBe('/out/a,TRAIN');
        p.end();
      }
      const p = await open([mine({ facts: { results: 'D:\\out\\a\\label_quality', policy: '' } }), label()], page({ ...doc, usages: { val: doc.usages.train } }));
      p.button('Continue the label check').click();
      expect([p.form().dataset_check.DCHECK_OUT, p.form().dataset_check.DCHECK_SPLIT].join()).toBe('D:\\out\\a,VAL');
      p.button('Decide again').click();
      expect(p.form().data_quality.DQ_RESULTS).toBe('D:\\out\\a\\label_quality');
      p.end();
    });
    it('older rules: said, and the label check needs a new folder', async () => {
      const p = await open([mine(), label()], page(report({ missing: 7 }), { rules: 'older', rules_note: 'Measured with an older version of the rules.' }));
      expect(p.text()).toContain('Measured with an older version of the rules.');
      expect(p.text()).toContain('in a new result folder');
      expect(p.text().includes('it continues')).toBe(false);
      p.button('Run the label check again').click();
      expect(p.form().dataset_check.DCHECK_OUT).toBe('');
      p.end();
    });
    it('a later start without a result: the one below is called an earlier result', async () => {
      for (const status of ['failed', 'stopped', 'running']) {
        const p = await open([mine({ name: 'dq2', status, started: 400, report_files: [] }), mine(), label()], page(report()));
        const head = /** @type {HTMLElement} */ (p.box().querySelector('.gq-earlier'));
        expect(head.textContent).toBe(`Earlier result, ${L.dayOf(200)}`);
        expect(/** @type {HTMLElement} */ (head.nextElementSibling).textContent).toContain('REPORT ONLY');
        p.end();
      }
      const p = await open([mine(), label()], page(report()));
      expect(p.text().includes('Earlier result')).toBe(false);
      p.end();
    });
    it('a list: where it is, how many are used, and the guide', async () => {
      const doc = report({ mode: 'select', policy: 'example', list_written: true }, { left_out: 50, verdicts: { keep: 940, leave_out: 50, not_applicable: 10 }, policy_by_group: [{ group: 'all', value: '', splits: 990, left_out: 50 }, { group: 'time_of_day', value: 'night', splits: 100, left_out: 9 }] });
      const p = await open([mine({ facts: { results: '/out/a/label_quality', policy: '/p/example.toml' } }), label()], page(doc, { headline: 'LIST WRITTEN', list: 'decision/selection.txt' }));
      for (const t of ['List written', '950 of 1,000 training splits are used', '/runs/dq1/decision/selection.txt', 'deletes the list', 'What this policy leaves out', '940 keep · 50 leave out', 'Time of day: night1009']) expect(p.text()).toContain(t);
      p.button('How to use the list').click();
      expect(p.log.join()).toBe('doc modules/split_quality/docs/USE_IN_XFLOW.md,go docs');
      p.button('Decide again').click();
      expect(p.form().data_quality.DQ_POLICY).toBe('/p/example.toml');
      p.end();
    });
    it('a refused list: every reason, what to change, and no path', async () => {
      const doc = report({ mode: 'select', policy: 'example', blocked: ['reason one', 'reason two'] }, { left_out: 50, policy_by_group: [{ group: 'all', value: '', splits: 990, left_out: 50 }] });
      const p = await open([mine({ status: 'failed' }), label()], page(doc, { headline: 'NO LIST WRITTEN: reason one; reason two.' }));
      for (const t of ['No list written', 'Why there is no list', 'reason two', 'Change the policy', 'What this policy would leave out']) expect(p.text()).toContain(t);
      expect(p.text().includes('selection.txt')).toBe(false);
      expect(p.text().includes('The last start failed')).toBe(false);
      p.end();
    });
    it('only validation was measured: shown as reported, never filtered', async () => {
      const doc = report();
      const p = await open([mine(), label()], page({ ...doc, usages: { val: doc.usages.train } }));
      expect(p.text()).toContain('validation is only reported, never filtered');
      p.end();
    });
  });
}
