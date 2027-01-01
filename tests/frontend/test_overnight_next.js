// @ts-check
/** "Overnight" in Run Control: from the scene facts to its form, the next step after a run, "Show results" (js/tabs/ext/overnight_logic.js, overnight_open.js, next_steps.js). */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const N = await import(base + 'js/tabs/ext/overnight_logic.js');
  const O = await import(base + 'js/tabs/ext/overnight_open.js');
  const F = await import(base + 'js/tabs/ext/scene_facts_logic.js');
  const S = await import(base + 'js/tabs/ext/next_steps.js');
  const L = await import(base + 'js/tabs/ext/launcher_logic.js');

  const FACTS = { mode: 'build', store: '/s', data: '/d', split: 'TRAIN', sequences: '', name: 'release', version: '3' };
  const NIGHT = { mode: 'night', store: '/s', data: '/d', split: 'TEST', name: 'release', version: '3', run: 'night' };
  const run = (/** @type {string} */ mode, /** @type {any} */ o = {}) => ({ name: 'n1', command: 'overnight', status: 'ok', exit_code: 0, ...o, facts: { ...NIGHT, mode, ...(o.facts || {}) } });
  const log = (/** @type {any} */ o = {}) => [
    '10:00:00 10:00:00 plan: 5 recordings, 2 chunk(s) of about 4 per model, batch 2, 1 model(s), facts first', ...(o.warn ? [`10:00:01 10:00:01 WARNING ${o.warn}`] : []),
    '10:00:02 overnight summary (night)  elapsed 0m35s', `10:00:02 frames evaluated: ${o.frames ?? 50}, boxes: 1915`,
    `10:00:02 RECORDINGS night: 5 complete, 0 caught up with batch 1, ${o.fewer ?? 0} with fewer frames, ${o.failed ?? 0} failed; labelled frames not evaluated: 0 (plus those of the failed recordings)`,
    ...(o.kept ? [`10:00:02 night: ${o.kept} recordings were already in the store for this checkpoint and were kept, not evaluated again`] : []),
    `10:00:02 night: {"frames_linked": ${o.linked ?? 50}, "frames_not_linked": 0, "run_name": "night"}`,
    ...(o.warn ? [`10:00:02 WARNING ${o.warn}`] : []),
    ...(o.end === '' ? [] : [`10:00:03 10:00:03 STATUS finished${o.end || ''}`])].join('\n');
  const steps = (/** @type {any} */ n) => n.steps.map((/** @type {any} */ s) => s.label).join();

  describe('overnight.from facts', () => {
    it('only a finished build offers "Add a model"', () => {
      const f = (/** @type {string} */ mode) => F.factsNext({ command: 'scene_facts', status: 'ok', facts: { ...FACTS, mode } }, '');
      expect(!!f('build').model).toBe(true);
      expect(!!f('try').model).toBe(false);
      expect(!!f('check').model).toBe(false);
    });
    it('the values of the build go into the form, set to Rehearse; config and checkpoint stay', () => {
      const m = N.modelValues({ NIGHT_MODE: 'night', NIGHT_CONFIG: 'c', NIGHT_CHECKPOINT: '/k', NIGHT_BATCH: '4', NIGHT_DATASET_NAME: 'old' }, FACTS, null);
      expect(m.values).toEqual({ NIGHT_MODE: 'rehearse', NIGHT_CONFIG: 'c', NIGHT_CHECKPOINT: '/k', NIGHT_BATCH: '4', NIGHT_DATASET_NAME: 'release', NIGHT_DATA: '/d', NIGHT_BASE: '/s', NIGHT_STORE: '/s_results', NIGHT_RUNS: 'resume', NIGHT_SPLIT: 'TRAIN', NIGHT_DATASET_VERSION: '3', NIGHT_LABELS: 'auto' });
      expect(N.modelValues({ NIGHT_LABELS: 'auto' }, { ...FACTS, labels: 'label_dyo' }, null).values.NIGHT_LABELS).toBe('label_dyo');
      expect(m.missing).toEqual([]);
      expect(N.modelValues({}, { ...FACTS, store: '/s/' }, null).values.NIGHT_STORE).toBe('/s_results');
    });
    it('a run that says less: what its log knows, and what is missing by name', () => {
      const m = N.modelValues({ NIGHT_DATASET_NAME: 'old' }, undefined, { store: '/s', data: '/d', split: 'val' });
      expect(`${m.values.NIGHT_BASE}|${m.values.NIGHT_SPLIT}|${m.values.NIGHT_DATASET_NAME}`).toBe('/s|VAL|old');
      expect(m.missing).toEqual(['Dataset name', 'Dataset version']);
    });
  });

  describe('overnight.next', () => {
    it('a rehearsal: what came out, its own store, then the night', () => {
      const n = N.nightNext(run('rehearse'), log());
      expect(n.said).toBe('5 sequences · 50 frames · 50 linked to the facts · none failed');
      expect(`${n.status}|${n.kind}|${steps(n)}|${n.problem}`).toBe('rehearsed|tp|Show results,Run the night|');
      expect(n.open).toEqual({ store: '/s_rehearsal', data: '/d', split: 'test', runs: ['night'] });
      expect(N.nightStore({ ...NIGHT, mode: 'rehearse', run: 'model_b' }).store).toBe('/s_model_b_rehearsal');
      expect(N.nightStore({ ...NIGHT, run: 'model_b' }).store).toBe('/s');
      expect(N.nightStore({ ...NIGHT, run: 'model_b' }).runs).toEqual(['nightly_model_b', 'model_b']);
      expect(N.nightStore({ ...NIGHT, mode: 'rehearse', run: 'model_b' }).runs[0]).toBe('rehearse_model_b');
      expect(N.matchSetOf([{ run_name: 'model_b' }, { run_name: 'nightly_model_b' }], ['nightly_model_b', 'model_b']).run_name).toBe('nightly_model_b');
      expect(N.nightStore({ ...NIGHT, mode: 'rehearse', store: '/s/' }).store).toBe('/s_rehearsal');
    });
    it('a results folder: its name is the run, the scene facts stay where they are', () => {
      const f = { ...NIGHT, store: '/s_results/model_b', base: '/s' };
      expect(N.nightStore(f)).toEqual({ store: '/s_results/model_b', base: '/s', data: '/d', split: 'test', runs: ['model_b'] });
      expect(N.nightStore({ ...f, mode: 'rehearse' })).toEqual({ store: '/s_results/model_b_rehearsal', base: '/s', data: '/d', split: 'test', runs: ['model_b'] });
    });
    it('a run with a folder of its own: the folder it named itself is opened, not the one of the form', () => {
      const f = { ...NIGHT, store: '/r', folder: '/r/20260101_000000', folder_base: '/r/scene_facts' };
      expect(N.nightStore(f)).toEqual({ store: '/r/20260101_000000', base: '/r/scene_facts', data: '/d', split: 'test', runs: ['20260101_000000'] });
      expect(N.nightStore({ ...f, folder: '/r', folder_base: '' })).toEqual({ store: '/r', data: '/d', split: 'test', runs: ['night'] });   // one that began before
    });
    it('a night: only its results; a check: nothing evaluated yet, then Rehearse', () => {
      expect(steps(N.nightNext(run('night'), log()))).toBe('Show results');
      const c = N.nightNext(run('check'), '10:00:00 check passed');
      expect(`${c.status}|${steps(c)}|${c.open}`).toBe('checked, nothing evaluated yet|Rehearse|null');
    });
    it('a tuning: what holds it up and the fastest, no results to open', () => {
      const n = N.nightNext(run('tune'), '10:00:00 WHAT HOLDS IT UP: the disk.\n10:00:00 FASTEST: 6 loader processes, 30% faster than now.');
      expect(`${n.status}|${n.said}|${steps(n)}|${n.open}`).toBe('tuned|WHAT HOLDS IT UP: the disk. FASTEST: 6 loader processes, 30% faster than now|Use in the night run|null');
      expect(N.nightOpen(run('tune'))).toBe(null);
      expect(N.nightNext(run('tune', { status: 'stopped', exit_code: 130 }), '').status).toBe('tuning stopped');
      const bad = N.nightNext(run('tune', { status: 'failed', exit_code: 2 }), '10:00:00 WARNING CHECK FAILED: the checkpoint is not there');
      expect(`${bad.status}|${bad.problem}`).toBe('not started: a check failed|WARNING CHECK FAILED: the checkpoint is not there');
    });
    it('ended with problems: says so, names the first one, continues, and does not offer the night', () => {
      const n = N.nightNext(run('rehearse', { status: 'failed', exit_code: 1 }), log({ warn: 'night_c001: failed (exit 1, see log)', failed: 2, end: ' WITH PROBLEMS: see summary.txt' }));
      expect(`${n.status}|${steps(n)}`).toBe('rehearsed, finished, 2 without a result|Show results,Continue');
      expect(n.problem).toBe('WARNING night_c001: failed (exit 1, see log)');
      expect(n.said).toContain('3 of 5 sequences have results');
    });
    it('one of 340 without a result is no failed night: its results are shown, and nothing has to run again', () => {
      const text = log({ failed: 1, end: ' WITH PROBLEMS: see summary.txt' }).replace(/plan: \d+ recordings/, 'plan: 340 recordings');
      const n = N.nightNext(run('night', { status: 'failed', exit_code: 1 }), text);
      expect([n.status, n.kind, steps(n), n.hint]).toEqual(['finished, 1 without a result', 'warn', 'Show results', 'The results can be used: nothing has to run again']);
      expect(n.said).toContain('339 of 340 sequences have results');
    });
    it('nothing evaluated: the reason before any other warning, no results, the log of the evaluator one click away', () => {
      const text = ['10:00:00 10:00:00 WARNING disk is nearly full', '10:00:01 10:00:01 WARNING night_c000: failed: it did not accept its options: x (exit 2). 24 of 24 recordings missing. Full log: /w/log.txt',
        '10:00:01 10:00:01   | KeyError: quoted', '10:00:02 10:00:02 STATUS stopped: NOTHING WAS EVALUATED: it did not accept its options: x (exit 2).'].join('\n');
      const n = N.nightNext(run('night', { status: 'failed', exit_code: 1 }), text);
      expect(`${n.status}|${steps(n)}|${n.open}|${n.empty}`).toBe('nothing was evaluated|Try again|null|true');
      expect(n.problem).toContain('it did not accept its options: x (exit 2)');
      expect(N.firstProblem('10:00:01   | KeyError: quoted')).toBe('');
      // a progress line quotes the evaluator; the run's own list at its end knows what was solved meanwhile
      expect(N.firstProblem('10:00:01 progress: part 1 of 1, 2m so far; its last line: x WARNING no plot')).toBe('');
      const end = '10:00:00 WARNING c0: out of memory\n10:00:09 WHAT WENT WRONG\n10:00:09   1. match failed: x';
      expect(N.nightNext(run('night', { status: 'failed', exit_code: 1 }), `${log()}\n${end}`).problem).toBe('match failed: x');
      const warned = { ...run('night', { status: 'failed', exit_code: 1 }), outcome: { kind: 'warning', headline: 'finished, 1 warning' } };
      expect(`${N.nightPill(warned).label}|${L.progressText({ ...warned, last_line: '10:00:09 finished: exit 1' })}`).toBe('finished, 1 warning|finished, 1 warning');
    });
    it('lines passed on from the evaluator are not what the run says: no first problem, no colour, no result', () => {
      const dbg = '10:00:01 10:00:01 DEBUG evaluator | ';
      expect(N.firstProblem(`${dbg}KeyError: harmless\n${dbg}WARNING deprecated`)).toBe('');
      expect(`${L.logLineKind(`${dbg}Traceback`)}|${L.logLineKind(`${dbg}done`)}`).toBe('|');
      const n = N.nightNext(run('night'), `${log()}\n${dbg}STATUS stopped: NOTHING WAS EVALUATED\n${dbg}plan: 9 recordings, x`);
      expect(`${n.empty}|${n.said.slice(0, 11)}`).toBe('undefined|5 sequences');
    });
    it('missing work is never green in the log', () => {
      const kind = (/** @type {string} */ l) => L.logLineKind(l);
      expect(kind('chunks: 0 done, 15 not done of 15')).toBe('err');
      expect(kind('10:00:00 STATUS evaluation: chunk night_c002 (0/15 done, 2 failed)')).toBe('err');
      expect(kind('10:00:00 WARNING night_c000: failed: KeyError (exit 1).')).toBe('err');
      expect(kind('10:00:00 STATUS evaluation: chunk night_c000 (0/15 done, 0 failed)')).toBe('');
      expect(kind('chunks: 15 done, 0 not done of 15')).toBe('ok');
      expect(kind('10:00:00 STATUS evaluation: chunk night_c002 (2/15 done, 0 failed)')).toBe('ok');
      expect(kind('RECORDINGS night: 340 complete, 0 caught up with batch 1, 0 with fewer frames, 0 failed; labelled frames not evaluated: 0 (plus those of the failed recordings)')).toBe('');
    });
    it('a warning alone (exit 1): the results and the night stay; when no frame is linked there is nothing to show', () => {
      const n = N.nightNext(run('rehearse', { status: 'failed', exit_code: 1 }), log({ warn: 'some groups are incomplete' }));
      expect(`${n.status}|${steps(n)}`).toBe('rehearsed, finished with a warning|Show results,Run the night');
      expect(steps(N.nightNext(run('rehearse', { status: 'failed', exit_code: 1 }), log({ warn: 'NO frame links', linked: 0 })))).toBe('');
    });
    it('kept recordings are named; when parts failed, "none failed" is not said', () => {
      expect(N.nightNext(run('night'), log({ kept: 3 })).said).toContain('3 kept from an earlier run · none failed');
      expect(N.nightNext(run('night', { status: 'failed', exit_code: 1 }), log({ end: ' WITH PROBLEMS: see summary.txt' })).said).toBe('5 sequences · 50 frames · 50 linked to the facts');
    });
    it('a stopped night says how far it came, not what was planned', () => {
      const plan = '10:00:00 10:00:00 plan: 340 recordings, 14 chunk(s) of about 25 per model, batch 8, 1 model(s), facts first';
      const said = (/** @type {string[]} */ ...more) => N.nightNext(run('night', { status: 'interrupted', exit_code: 130 }), [plan, ...more].join('\n')).said;
      expect(said()).toBe('Stopped before the end');
      const at = '10:00:01 10:00:01 STATUS evaluation: chunk night_c002 (2/14 done, 0 failed)';
      expect(said(at)).toBe('Stopped before the end, 2 of 14 parts done');
      expect(said(at, '10:09:01 10:09:01 night_c002: done in 9m00s, 50 frames, peak GPU 0 MB')).toBe('Stopped before the end, 3 of 14 parts done');
    });
    it('stopped or lost: Continue; a wrong setting: no Continue', () => {
      const s = N.nightNext(run('night', { status: 'interrupted', exit_code: 130 }), log({ end: '' }));
      expect(`${s.status}|${steps(s)}|${s.open}`).toBe('stopped before the end|Continue|null');
      expect(steps(N.nightNext(run('night', { status: 'lost', exit_code: null }), ''))).toBe('Continue');
      const w = N.nightNext(run('night', { status: 'failed', exit_code: 2 }), '10:00:00 10:00:00 WARNING CHECK FAILED: no checkpoint file');
      expect(`${steps(w)}|${w.problem}`).toBe('|WARNING CHECK FAILED: no checkpoint file');
      expect(w.hint).toContain('form');
    });
    it('a run of a terminal: results when its store is known, else what to do by hand', () => {
      const t = N.nightNext(run('rehearse', { rerun: false }), log());
      expect(steps(t)).toBe('Show results');
      expect(t.hint).toContain('Night');
      const old = N.nightNext({ name: 'x', command: 'overnight', status: 'ok', exit_code: 0 }, `+ python tools/sensor_state/overnight.py --rehearse\n${log()}`);
      expect(`${old.mode}|${steps(old)}`).toBe('rehearse|');
    });
    it('while the night of this store runs, no second one is offered', () => {
      const n = N.nightNext(run('rehearse'), log(), [{ name: 'live1', command: 'overnight', status: 'running', facts: { ...NIGHT, store: '/s/' } }]);
      expect(steps(n)).toBe('Show results');
      expect(n.hint).toContain('live1');
      expect(steps(N.nightNext(run('rehearse'), log(), [{ name: 'o', command: 'overnight', status: 'running', facts: { ...NIGHT, store: '/other' } }]))).toBe('Show results,Run the night');
    });
    it('a live run, another command, a log without its end: nothing', () => {
      expect(N.nightNext(run('night', { status: 'running' }), log())).toBe(null);
      expect(N.nightNext({ command: 'metrics', status: 'ok' }, log())).toBe(null);
      expect(N.nightNext(run('night'), '')).toBe(null);
    });
    it('the row: "checked", and the open icon for a run that came to its end', () => {
      expect(N.nightPill(run('check')).label).toBe('checked');
      expect(N.nightPill(run('night'))).toBe(null);
      expect(N.nightOpen(run('rehearse')).store).toBe('/s_rehearsal');
      expect(N.nightOpen(run('night', { status: 'failed', exit_code: 1 })).store).toBe('/s');
      for (const r of [run('check'), run('night', { status: 'failed', exit_code: 2 }), run('night', { status: 'running', exit_code: null })]) expect(N.nightOpen(r)).toBe(null);
    });
    it('hours are asked about for the night only', () => {
      const cmd = /** @type {any} */ ({ title: 'T', duration: 'hours', params: [{ name: 'M', role: 'mode' }] });
      expect(L.startQuestion(cmd, { M: 'night' })).toContain('hours');
      expect(L.startQuestion(cmd, { M: 'rehearse' })).toBe('');
      expect(L.startQuestion({ ...cmd, duration: 'minutes to 2 h', params: [] }, {})).toContain('2 h');
      expect(L.startQuestion({ ...cmd, duration: 'minutes', params: [] }, {})).toBe('');
    });
  });

  describe('overnight.open', () => {
    /** @param {any} [o] */
    const fake = (o = {}) => {
      /** @type {any[]} */ const done = [];
      /** @type {Record<string, any>} */ const tabs = { scorecard: { a: 'm2', b: 'm1', kind: 'auto' }, player: {} };
      const ctx = /** @type {any} */ ({ client: { base: '', invalidate: () => {} }, tabState: (/** @type {string} */ id) => tabs[id], data: { clearCaches: () => {} }, bus: { emit: () => {} }, navigate: (/** @type {string} */ t) => done.push(t) });
      const api = /** @type {any} */ ({ saveSettings: async (/** @type {any} */ v) => { done.push(v['sensor_state.store_folder']); }, status: async () => ({ store: { state: 'ok' } }),
        get: async () => ({ match_sets: [{ match_set_id: 'm2', run_name: 'model_b' }, { match_set_id: 'm1', run_name: 'night' }] }), ...o });
      return { done, tabs, ctx, api };
    };
    const use = { store: '/s', data: '/d', split: 'test', runs: ['night'] };
    it('sets the store, then opens the Scorecard of that run, not of the newest one', async () => {
      const f = fake();
      expect(await O.openResults(f.ctx, use, f.api)).toBe(true);
      expect(f.done).toEqual(['/s', 'scorecard']);
      expect(f.tabs.scorecard).toEqual({ a: 'm1', b: null, kind: '', group: null });      // nothing of what was compared before
    });
    it('the row asks the log for the run: several checkpoints, or results kept from a run with another name', async () => {
      const line = (/** @type {string} */ name, /** @type {string} */ id) => `10:00:02 ${name}: {"match": "was already done", "run_id": "${id}", "run_name": "${name}"}`;
      const text = [line('night_a', 'r7'), '10:00:03 10:00:03 STATUS finished'].join('\n');
      const next = N.nightNext(run('night'), text);
      expect(`${next.open.runs}|${next.open.ids}`).toBe('night_a|r7');
      const sets = [{ match_set_id: 'm3', run_id: 'r9', run_name: 'night_a' }, { match_set_id: 'm1', run_id: 'r7', run_name: 'old' }];
      expect(N.matchSetOf(sets, next.open.runs, next.open.ids).match_set_id).toBe('m1');
      expect(N.matchSetOf(sets, ['night_a']).match_set_id).toBe('m3');
      expect(N.matchSetOf(sets, ['night'])).toBe(null);          // a run with a similar name is not guessed
      const f = fake(), /** @type {string[]} */ asked = [];
      f.ctx.client.base = 'http://127.0.0.1:1';                  // nothing answers: only what is read first matters here
      await O.createNightNext(f.ctx, /** @type {any} */ ({ logText: async (/** @type {string} */ n) => { asked.push(n); throw new Error('gone'); } })).openRow(run('night'), use);
      expect(asked).toEqual(['n1']);
    });
    it('no results of that run, or a store that cannot be read: stays, with the reason', async () => {
      for (const o of [{ get: async () => ({ match_sets: [{ match_set_id: 'm2', run_name: 'night_b' }] }) }, { status: async () => ({ store: { state: 'problem', message: 'gone' } }) }]) {
        const f = fake(o);
        expect(await O.openResults(f.ctx, use, f.api)).toBe(false);
        expect(f.done.includes('scorecard')).toBe(false);
      }
    });
    it('"Report" beside "Show results": the page of that run by the route of Query & Cohorts; it survives a redraw; a failure says why; not for a check', async () => {
      /** @type {any[]} */ const asked = [];
      const until = async (/** @type {() => any} */ c) => { for (let i = 0; i < 200 && !c(); i++) await new Promise((r) => { setTimeout(r, 10); }); expect(!!c()).toBe(true); };
      const f = fake({ post: async (/** @type {string} */ path, /** @type {any} */ body) => { asked.push([path, body.run, body.baseline]); return { html: '<p>x</p>', name: 'report_night.html' }; } });
      const night = O.createNightNext(f.ctx, /** @type {any} */ ({ canStart: () => ({ ok: true, why: '' }) }), f.api);
      const r = run('rehearse'), next = N.nightNext(r, log());
      const [show, el, more] = night.actions(r, next);
      expect(`${show.textContent}|${el.textContent}|${more.textContent}|${el.querySelector('.btn-primary')}`).toBe('Show results|Report|Run the night|null');
      el.querySelector('button').click();
      await until(() => el.querySelector('a'));
      expect(`${f.done}|${JSON.stringify(asked)}`).toBe('/s_rehearsal|[["metrics/report","m1",""]]');
      expect(el.textContent).toContain('Report of night is ready.');
      expect(night.actions(r, next)[1]).toBe(el);
      const other = night.actions({ ...r, name: 'n2' }, next)[1];
      expect(other === el).toBe(false);
      f.api.status = async () => ({ store: { state: 'problem', message: 'gone' } });
      other.querySelector('button').click();
      await until(() => other.querySelector('[role=alert]'));
      expect(`${other.querySelector('[role=alert]').textContent}|${asked.length}`).toBe('gone|1');
      expect(night.actions(run('check'), N.nightNext(run('check'), '')).map((/** @type {any} */ x) => x.textContent).join()).toBe('Rehearse');
      night.unmount();
    });
    it('the buttons start the run in the right mode; the problem leads to its line', async () => {
      const f = fake();
      /** @type {string[]} */ const got = [];
      const host = { canStart: () => ({ ok: true, why: '' }), build: async () => {}, night: async (/** @type {any} */ _r, /** @type {string} */ m) => { got.push(m); }, showLine: (/** @type {string} */ t) => { got.push(t); } };
      const all = S.createNextSteps(f.ctx, host);
      const press = async (/** @type {any} */ r, /** @type {string} */ text, /** @type {string} */ label) => {
        const b = all.of(r, () => text, []).actions().find((/** @type {any} */ x) => x && x.textContent.startsWith(label));
        b.click();
        await new Promise((done) => { setTimeout(done, 0); });      // one action at a time
      };
      await press(run('check'), '', 'Rehearse');
      await press(run('night', { status: 'stopped', exit_code: 143 }), '10:00:00 WARNING disk', 'Continue');
      await press(run('night', { status: 'stopped', exit_code: 143 }), '10:00:00 WARNING disk', 'First problem');
      expect(got).toEqual(['rehearse', 'night', 'WARNING disk']);
    });
  });
}
