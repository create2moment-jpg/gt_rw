// @ts-check
/** The run menu of the top bar: its logic (js/tabs/ext/run_menu_logic.js), the list with its keys (run_menu.js), and Play of a night (overnight_open.js). */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const L = await import(base + 'js/tabs/ext/run_menu_logic.js');
  const M = await import(base + 'js/tabs/ext/run_menu.js');
  const O = await import(base + 'js/tabs/ext/overnight_open.js');
  const S = await import(base + 'js/tabs/ext/shown_model.js');
  const { bus } = await import(base + 'js/core/events.js');

  const at = (/** @type {number} */ y, /** @type {number} */ mo, /** @type {number} */ d, hh = 12, mi = 0) => new Date(y, mo - 1, d, hh, mi).getTime();   // local time, as shown
  const NOW = at(2026, 12, 31, 9);
  const cap = (/** @type {string} */ id, /** @type {number | null} */ t, /** @type {any} */ o = {}) => ({ run_id: id, created: t === null ? null : new Date(t).toISOString(), source_kind: 'export', capture_level: 'full',
    config_name: 'cfg_a', task_id: 'det', num_sequences: 2, num_frames: 20, storage: 'runs', ...o });
  const original = { run_id: 'original.train', created: null, source_kind: 'original', capture_level: 'sensors', config_name: null, task_id: 'sensor_view', num_sequences: 300, num_frames: 9000, storage: 'original' };
  const night = (/** @type {string} */ name, /** @type {number} */ t, /** @type {any} */ o = {}) => ({ name, started: t / 1000, config: 'cfg_n', rehearsal: false, run: { name, facts: {} }, use: { store: `/r/${name}`, data: '/d', split: 'test', runs: ['night'] }, ...o });
  const info = (/** @type {any} */ o = {}) => ({ folder: '/r/2026_12_30_220000', recordings: 120, evaluated: 118, left_out: 2, frames: 23400, boxes: 1200000, models: ['night'], can_delete: true, why: '', ...o });
  const keys = (/** @type {any[]} */ es) => es.map((e) => e.key).join();
  const find = (/** @type {any[]} */ es, /** @type {string} */ text, kind = '') => keys(L.sortEntries(L.filterEntries(es, L.parseQuery(text, NOW), kind)));

  const SET = () => L.runEntries(
    [cap('eval_a', at(2026, 12, 31, 8)), cap('eval_b', at(2026, 12, 30, 23), { config_name: 'december_model' }), cap('sens_c', at(2026, 12, 5, 1, 56), { capture_level: 'sensors', config_name: 'streams', task_id: 'sensor_export' }),
      cap('eval_20261210T120000', null), cap('old_d', null, { config_name: null, task_id: null }), cap('broken_e', at(2025, 3, 1), { error: 'manifest.json: unexpected end' }), original],
    [night('n_new', at(2026, 12, 30, 22)), night('n_reh', at(2026, 12, 29, 18), { rehearsal: true })],
    { n_new: info(), n_reh: info({ folder: '/r/2026_12_29_180000_rehearsal', recordings: 4, evaluated: 4, left_out: 0 }) }, { root: 'D:/runs/' });

  describe('run menu: entries', () => {
    it('one entry per capture and night, with its kind, a title a person can read, and what is in it', () => {
      const es = SET(), by = Object.fromEntries(es.map((/** @type {any} */ e) => [e.key, e]));
      expect(es.map((/** @type {any} */ e) => e.kind).join()).toBe('night,rehearsal,capture,capture,sensors,capture,capture,capture,original');
      expect(`${by.eval_a.title}|${by.eval_a.facts}|${by.eval_a.folder}`).toBe('cfg_a · det|2 seq · 20 frames|D:/runs/eval_a');
      expect(`${by['night:n_new'].title}|${by['night:n_new'].facts}|${by['night:n_new'].folder}`).toBe('cfg_n|118 of 120 recordings|/r/2026_12_30_220000');
      expect(by['night:n_new'].details[0]).toBe('Night · 118 of 120 recordings evaluated · 2 left out · 23,400 frames · 1,200,000 boxes');
      expect(`${by['original.train'].title}|${by['original.train'].time}|${by['original.train'].folder}`).toBe('Original data · train|null|');
      expect(`${by.old_d.title}|${by.old_d.time}`).toBe('old_d|null');
      expect(L.runEntries([cap('x', NOW)], [], null, { root: 'C:\\runs\\' })[0].folder).toBe('C:\\runs\\x');
    });
    it('the time is `created`; without it the time in the id (UTC); a wrong one is no time', () => {
      expect(L.timeOfRun({ run_id: 'eval_20261205T015619', created: '2026-12-06T10:00:00+00:00' })).toBe(Date.parse('2026-12-06T10:00:00Z'));
      expect(L.timeOfRun({ run_id: 'eval_20261205T015619', created: null })).toBe(Date.UTC(2026, 11, 5, 1, 56, 19));
      expect(`${L.timeInId('eval_20261305T015619')}|${L.timeInId('x_120261205T0156190')}|${L.timeInId('plain')}`).toBe('null|null|null');
    });
    it('an invalid manifest stays in the list with its reason and no numbers', () => {
      const e = SET().find((/** @type {any} */ x) => x.key === 'broken_e');
      expect(`${e.error}|${e.facts}|${e.details.length}`).toBe('manifest.json: unexpected end||0');
    });
    it('a night without numbers (an older backend) is listed with its store as folder', () => {
      const [e] = L.runEntries([], [night('n', NOW)], null);
      expect(`${e.facts}|${e.folder}|${e.info}|${e.details.join()}`).toBe('|/r/n|null|Night');
    });
    it('runs that share a results folder are one entry, the newest, which names them; a folder in the trash is not listed', () => {
      const es = L.runEntries([], [night('second', at(2026, 12, 31)), night('first', at(2026, 12, 30)), night('gone', at(2026, 12, 1))],
        { second: info({ folder: 'C:\\r\\2026_12_30_220000' }), first: info({ folder: 'C:/r/2026_12_30_220000/' }), gone: info({ folder: '/r/2026_12_01_220000', recordings: null, evaluated: null, can_delete: false, why: 'its results folder is not there' }) },
        { trashed: ['/r/2026_12_01_220000'] });
      expect(`${keys(es)}|${es[0].night.names.join()}|${es[0].details[2]}`).toBe('night:second|second,first|Continued: 2 runs wrote these results (second, first)');
      expect(L.deleteWords(es[0], { bytes: 5 }, NOW).lines[1]).toBe('2 runs wrote to this folder (second, first): the results of all of them go.');
    });
  });

  describe('run menu: search', () => {
    const days = (/** @type {string} */ t) => JSON.stringify(L.parseQuery(t, NOW).days.map((/** @type {any} */ d) => [d.y ?? null, d.m ?? null, d.d ?? null]));
    it('reads a day in the ways people write it', () => {
      expect(days('2026-12-31')).toBe('[[2026,12,31]]');
      expect(days('20261231')).toBe('[[2026,12,31]]');
      expect(days('31 dec')).toBe('[[null,12,31]]');
      expect(days('31 Dec 2026')).toBe('[[2026,12,31]]');
      expect(days('dec 31')).toBe('[[null,12,31]]');
      expect(days('31. December')).toBe('[[null,12,31]]');
      expect(days('31.12.')).toBe('[[null,12,31]]');
      expect(days('31.12.2026')).toBe('[[2026,12,31]]');
      expect(days('31/12')).toBe('[[null,12,31]]');
      expect(days('today')).toBe('[[2026,12,31]]');
      expect(days('Yesterday')).toBe('[[2026,12,30]]');
      expect(days('2026-12')).toBe('[[2026,12,null]]');
      expect(days('december')).toBe('[[null,12,null]]');
      expect(days('dec 2026')).toBe('[[2026,12,null]]');
    });
    it('yesterday of the first day of a year is the last of the year before', () => {
      expect(JSON.stringify(L.parseQuery('yesterday', at(2027, 1, 1, 0, 30)).days[0])).toBe('{"y":2026,"m":12,"d":31,"raw":["yesterday"]}');
    });
    it('other words stay words: a number, a name, an impossible date', () => {
      expect(JSON.stringify(L.parseQuery('  cfg_a  31 2026-13-01 decoder 99.99 ', NOW))).toBe('{"days":[],"words":["cfg_a","31","2026-13-01","decoder","99.99"]}');
      expect(JSON.stringify(L.parseQuery('', NOW))).toBe('{"days":[],"words":[]}');
    });
    it('a day lists what was made on it, in local time', () => {
      const es = SET();
      expect(find(es, 'today')).toBe('eval_a');
      expect(find(es, '2026-12-30')).toBe('eval_b,night:n_new');
      expect(find(es, '30 dec')).toBe('eval_b,night:n_new');
      expect(find(es, 'yesterday', 'night')).toBe('night:n_new');
      expect(find(es, '2025')).toBe('');                                    // a year alone is a word, and no id has it
      expect(find(es, 'mar 2025')).toBe('broken_e');
    });
    it('a month word also finds a name that has it; a day and a word together narrow', () => {
      const es = SET();
      expect(find(es, 'december').includes('eval_b')).toBe(true);
      expect(find(es, 'dec').split(',').length).toBe(6);                    // everything of December with a date, also by the id's date
      expect(find(es, 'today cfg_a')).toBe('eval_a');
      expect(find(es, 'today streams')).toBe('');
    });
    it('part of a name, a config, a kind, a folder or a model; every word must be there; what has no date is not found by a day', () => {
      const es = SET();
      expect(find(es, 'STREAMS')).toBe('sens_c');
      expect(find(es, 'eval_ det')).toBe('eval_a,eval_b,eval_20261210T120000');
      expect(find(es, 'rehearsal')).toBe('night:n_reh');
      expect(find(es, '2026_12_30_220000')).toBe('night:n_new');
      expect(find(es, 'd:/runs/sens')).toBe('sens_c');
      expect(find(es, 'original')).toBe('original.train');
      expect(find(es, 'today original')).toBe('');
      expect(find(es, 'nothing_like_this')).toBe('');
    });
    it('the chips are the kinds that are there, with what the search leaves of each; one kind needs no chips', () => {
      const es = SET(), chips = (/** @type {string} */ t) => L.kindChips(es, L.parseQuery(t, NOW)).map((/** @type {any} */ c) => `${c.label} ${c.n}`).join('|');
      expect(chips('')).toBe('All 9|Nights 1|Rehearsals 1|Captures 5|Sensor data 1|Original data 1');
      expect(chips('2026-12-30')).toBe('All 2|Nights 1|Rehearsals 0|Captures 1|Sensor data 0|Original data 0');
      expect(L.kindChips(L.runEntries([cap('a', NOW)], [], null), L.parseQuery('', NOW)).length).toBe(0);
    });
  });

  describe('run menu: order and groups', () => {
    it('newest first or oldest first; without a date after them in both, original data last', () => {
      const es = SET();
      expect(keys(L.sortEntries(es, 'new'))).toBe('eval_a,eval_b,night:n_new,night:n_reh,eval_20261210T120000,sens_c,broken_e,old_d,original.train');
      expect(keys(L.sortEntries(es, 'old'))).toBe('broken_e,sens_c,eval_20261210T120000,night:n_reh,night:n_new,eval_b,eval_a,old_d,original.train');
    });
    it('groups by day with words for today and yesterday, and the year when it is another one', () => {
      const g = L.groupByDay(L.sortEntries(SET()), NOW).map((/** @type {any} */ x) => `${x.label}:${x.entries.length}`).join('|');
      expect(g).toBe('Today:1|Yesterday:2|Tue 29 Dec:1|Thu 10 Dec:1|Sat 5 Dec:1|Sat 1 Mar 2025:1|No date:1|Original data:1');
      expect(`${L.dayLabel(at(2026, 12, 31, 0, 0), NOW)}|${L.dayLabel(at(2026, 12, 30, 23, 59), NOW)}|${L.timeLabel(at(2026, 1, 2, 7, 5))}|${L.whenLabel(at(2026, 1, 2, 7, 5))}`).toBe('Today|Yesterday|07:05|2026-01-02 07:05');
    });
    it('the button names the run on screen by day, time and config', () => {
      const by = Object.fromEntries(SET().map((/** @type {any} */ e) => [e.key, e]));
      expect(L.buttonLabel(by.eval_a, 'eval_a', NOW)).toBe('Today 08:00 · cfg_a · det');
      expect(L.buttonLabel(by.sens_c, 'sens_c', NOW)).toBe('5 Dec 01:56 · streams · sensor_export');
      expect(L.buttonLabel(by.broken_e, 'broken_e', NOW)).toBe('1 Mar 2025 12:00 · cfg_a · det');
      expect(L.buttonLabel(by['original.train'], 'original.train', NOW)).toBe('Original data · train');
      expect(`${L.buttonLabel(undefined, 'gone_run', NOW)}|${L.buttonLabel(undefined, null, NOW)}`).toBe('gone_run|No run');
    });
    it('the arrow keys stop at the ends; the first key goes to the first or the last row', () => {
      const k = ['a', 'b', 'c'];
      expect([L.moveActive(k, '', 1), L.moveActive(k, '', -1), L.moveActive(k, 'a', 1), L.moveActive(k, 'c', 1), L.moveActive(k, 'a', -1), L.moveActive(k, 'a', 8), L.moveActive(k, 'b', -Infinity), L.moveActive(k, 'b', Infinity), L.moveActive([], 'a', 1)].join())
        .toBe('a,c,b,c,a,c,a,c,');
    });
  });

  describe('run menu: delete', () => {
    const on = { onScreen: ['eval_a', 'eval_b'], storage: null, storageOn: true, nightsOn: true };
    const of = (/** @type {string} */ key, /** @type {any} */ s = on, es = SET()) => { const d = L.deletable(es.find((/** @type {any} */ e) => e.key === key), s); return `${d.ok}|${d.why}`; };
    it('never original data, never the runs on screen (A and B), never a protected one', () => {
      expect(of('original.train')).toBe('false|');
      expect(of('eval_a')).toBe('false|It is on screen now: choose another run to delete this one.');
      expect(of('eval_b')).toBe('false|It is on screen now: choose another run to delete this one.');
      expect(of('sens_c')).toBe('true|');
      expect(of('broken_e')).toBe('true|');
      expect(of('sens_c', { ...on, storage: new Map([['sens_c', { protected: ['pinned', 'live: written 5 s ago'], bytes: 1 }]]) })).toBe('false|Cannot be deleted: it is pinned; live: written 5 s ago');
    });
    it('no Storage routes: no Delete for captures; no night routes: none for nights; a capture of another storage: none', () => {
      expect(of('sens_c', { ...on, storageOn: false })).toBe('false|');
      expect(of('night:n_new', { ...on, nightsOn: false })).toBe('false|');
      expect(of('night:n_new')).toBe('true|');
      expect(of('x', on, L.runEntries([cap('x', NOW, { storage: 'archive' })], [], null))).toBe('false|');
      expect(of('night:n', on, L.runEntries([], [night('n', NOW)], {}))).toBe('false|');           // the backend does not know its folder
    });
    it('a night that cannot be deleted says why in the words of the backend', () => {
      const es = L.runEntries([], [night('n', NOW)], { n: info({ can_delete: false, why: 'a run is writing to it' }) });
      expect(of('night:n', on, es)).toBe('false|Cannot be deleted here: a run is writing to it');
    });
    it('the confirmation names it, says what goes, its size, and that it can be restored', () => {
      const es = SET(), by = Object.fromEntries(es.map((/** @type {any} */ e) => [e.key, e]));
      const n = L.deleteWords(by['night:n_new'], { bytes: 1234567890, complete: true, folder: '/r/x' }, NOW);
      expect(`${n.title}|${n.name}|${n.ok}|${n.folder}`).toBe('Delete the results of this night?|Yesterday 22:00 · cfg_n|Move to trash, 1.2 GB|/r/x');
      expect(n.lines.join('\n')).toBe('Its results folder goes to the trash: the boxes of the model, the matches and the tables (118 of 120 recordings). The scene facts, the original data and the log in Run Control stay.\nSize: 1.2 GB.\nYou can restore it on the Storage page until the trash is emptied.');
      const c = L.deleteWords(by.sens_c, { bytes: null }, NOW);
      expect(`${c.title}|${c.ok}|${c.folder}|${c.lines[1]}`).toBe('Delete this capture?|Move to trash|D:/runs/sens_c|Size: not measured yet (Storage page, Scan now).');
      expect(L.deleteWords(by['night:n_reh'], { bytes: 10, complete: false }, NOW).lines[1]).toBe('Size: 10 B or more (not everything could be measured).');
      expect(L.deleteWords(by['night:n_reh'], {}, NOW).title).toBe('Delete the results of this rehearsal?');
      expect(L.deleteWords(by['night:n_reh'], {}, NOW).lines[0]).toContain('its own scene facts');
    });
  });

  describe('run menu: play a night', () => {
    const cat = (/** @type {any} */ o = {}) => ({ models: [{ id: 'm1', state: 'ready' }, { id: 'm2', state: 'not_matched' }],
      recordings: [{ recording_key: 'b', layers: { m1: 40 } }, { recording_key: 'a', layers: { m1: 40, m3: 99 } }, { recording_key: 'c', layers: { m1: 12 } }, { recording_key: 'd', layers: { m3: 50 } }], ...o });
    it('a night whose numbers are not known says why; runs that share a folder stay apart', () => {
      const night = (/** @type {string} */ name) => ({ name, started: 1, config: 'c', rehearsal: false, run: {}, use: { store: '/s' } });
      const none = { folder: '/s', evaluated: null, note: 'no state.json', shared: true };
      const two = L.runEntries([], [night('a'), night('b')], { a: none, b: none });
      expect(two.length).toBe(2);
      expect(two[0].facts).toBe('numbers not known');
      expect(two[0].details.includes('no state.json')).toBe(true);
      expect(L.runEntries([], [night('a')], null, { problem: 'restart' })[0].details.includes('restart')).toBe(true);
      expect(L.runEntries([], [night('a')], null)[0].facts).toBe('');
    });
    it('starts with the recording that has most evaluated frames, the first by key among equals', () => {
      expect(JSON.stringify(L.firstRecording(cat(), 'm1'))).toBe('{"recording":"a","n":3,"why":""}');
    });
    it('says why there is none: not in the store, not matched, nothing evaluated', () => {
      expect(L.firstRecording(cat(), 'zz').why).toBe('its results are not in the list of models of this store');
      expect(L.firstRecording(cat(), 'm2').why.startsWith('its boxes are in the store, but not matched with the labels yet')).toBe(true);
      expect(L.firstRecording(cat({ recordings: [] }), 'm1').why).toBe('no recording was evaluated in this run');
      expect(L.firstRecording(null, 'm1').recording).toBe('');
    });
    /** The page around Play: settings route, sensor state routes, the list of models, the original data. */
    const world = (/** @type {any} */ o = {}) => {
      /** @type {string[]} */ const said = [], calls = [];
      const state = /** @type {Record<string, any>} */ ({});
      const api = /** @type {any} */ ({
        saveSettings: async (/** @type {any} */ v) => { calls.push(`save ${v['sensor_state.store_folder']}|${v['sensor_state.results_folder']}`); },
        status: async () => ({ settings: o.settings, store: { state: 'ok' }, original_run: o.noOriginal ? '' : 'original.test', dataset: { state: 'unset', message: 'set the dataset folder' } }),
        get: async () => ({ match_sets: o.noSet ? [] : [{ match_set_id: 'm1', run_name: 'night', run_id: 'r1' }] }) });
      const ctx = /** @type {any} */ ({ client: { base: '', invalidate() {} }, data: { clearCaches() {}, manifest: async () => ({ sequences: [{ id: 's7', split_sha: 'a' }] }) },
        tabState: () => state, navigate: (/** @type {string} */ t) => calls.push(`go ${t}`), bus: { emit: (/** @type {string} */ ev, /** @type {any} */ e) => calls.push(`${ev} ${e.run || ''} ${e.seq || ''} ${e.tab || ''}`.trim()) } });
      const off = bus.on('toast', (/** @type {any} */ t) => said.push(t.message));
      return { ctx, api, said, calls, state, off, models: { catalogue: async () => { if (o.noModels) throw new Error('the sensor state is switched off'); return cat(o.cat); } } };
    };
    const use = { store: '/r/2026_12_30_220000', base: '/facts', data: '/d', split: 'test', runs: ['night'] };
    it('Play sets the store of the run, then opens the player on the original data with the sensor state and this model alone', async () => {
      const w = world();
      const ok = await O.playResults(w.ctx, use, w.api, w.models);
      w.off();
      expect(`${ok}|${w.calls.join(';')}`).toBe('true|save /facts|/r/2026_12_30_220000;runs-refresh original.test s7 player');
      expect(JSON.stringify(w.state)).toBe('{"resultLayersOpen":{"recording":"a","ids":["m1"]},"sensorStateOpen":{"recording_key":"a"}}');
      expect(w.said.join()).toBe('3 sequences of this run: choose one in the sequence list at the top');
    });
    it('a run that cannot be shown leaves the store that was open before', async () => {
      const w = world({ noSet: true, settings: { enabled: true, store_folder: '/old', results_folder: '/old/r' } });
      expect(await O.playResults(w.ctx, use, w.api, w.models)).toBe(false);
      w.off();
      expect(w.calls.filter((c) => c.startsWith('save')).join(';')).toBe('save /facts|/r/2026_12_30_220000;save /old|/old/r');
    });
    it('the player then lists only the sequences with results, under the name of the run; a run chosen in the menu ends that', async () => {
      const w = world();
      await O.playResults(w.ctx, use, w.api, w.models, { key: 'night:n1', title: 'cfg' });
      w.off();
      const all = [{ id: 's1', split_sha: 'z' }, { id: 's2', split_sha: 'b' }, { id: 's7', split_sha: 'a' }], ids = (/** @type {any[]} */ l) => l.map((x) => x.id).join();
      expect(JSON.stringify(S.shownOn('original.test'))).toBe('{"key":"night:n1","title":"cfg","recordings":["b","a","c"]}');
      expect(ids(S.sequencesOf(all, 'original.test', 's7'))).toBe('s2,s7');
      expect(ids(S.sequencesOf(all, 'original.test', 's1'))).toBe('s1,s2,s7');          // the one on screen stays in the list
      expect(`${S.shownOn('eval_a')}|${ids(S.sequencesOf(all, 'eval_a', 's1'))}`).toBe('null|s1,s2,s7');
      S.setShown(null);
      expect(ids(S.sequencesOf(all, 'original.test', 's7'))).toBe('s1,s2,s7');
    });
    it('every way it cannot play says why in plain words and leaves nothing behind for the player', async () => {
      for (const [o, words] of /** @type {[any, string][]} */ ([
        [{ noSet: true }, "Cannot play the results: the store /r/2026_12_30_220000 has no matched results of the run 'night'"],
        [{ noModels: true }, 'Cannot play the results: the sensor state is switched off'],
        [{ cat: { recordings: [] } }, 'Cannot play the results: no recording was evaluated in this run'],
        [{ noOriginal: true }, 'Cannot open it in the player: set the dataset folder']])) {
        const w = world(o);
        const ok = await O.playResults(w.ctx, use, w.api, w.models);
        w.off();
        expect(`${ok}|${w.said.join()}|${w.state.resultLayersOpen}|${w.calls.some((/** @type {string} */ c) => c.startsWith('runs-refresh'))}`).toBe(`false|${words}|null|false`);
      }
    });
  });

  describe('run menu: the list on the page', () => {
    /** A menu with its own world; the nights and Storage are stand-ins. */
    const mount = (/** @type {any} */ o = {}) => {
      /** @type {string[]} */ const did = [];
      const state = { run: 'eval_a', runB: null, tab: o.tab || 'overview' };
      let rows = o.rows || [cap('eval_a', NOW - 3600e3), cap('eval_b', NOW - 86400e3, { config_name: 'other' }), cap('broken_e', NOW - 3 * 86400e3, { error: 'bad manifest' }), original];
      let list = o.nights || [night('n_new', NOW - 2 * 3600e3)];
      /** @type {any} */ let infos = 'infos' in o ? o.infos : { n_new: info() };
      const nights = /** @type {any} */ ({ list: () => list, infos: () => infos, trashed: () => [], refresh: async () => {}, play: async (/** @type {any} */ n) => { did.push(`play ${n.name}`); },
        scorecard: async (/** @type {any} */ n) => { did.push(`scorecard ${n.name}`); },
        trash: async (/** @type {string} */ name, /** @type {boolean} */ dry) => { did.push(`night_trash ${name} ${dry}`); if (!dry) { list = []; infos = {}; } return { run: name, folder: '/r/2026_12_30_220000', bytes: 2500000, complete: true, dry_run: dry, ...(dry ? {} : { trash_id: 'T1' }) }; },
        restore: async (/** @type {string} */ name, /** @type {string} */ id) => { did.push(`night_restore ${name} ${id}`); } });
      const storage = /** @type {any} */ ({
        inventory: async () => { if (o.noStorage) throw new Error('404'); return { inventory: { root: 'D:/runs', runs: [{ run_id: 'eval_b', bytes: 3000000, protected: o.protect || [] }] }, disk: { path: 'D:/runs' } }; },
        trash: async (/** @type {string} */ id) => { did.push(`trash ${id}`); rows = rows.filter((/** @type {any} */ r) => r.run_id !== id); return { trash_id: `${id}__x` }; },
        restore: async (/** @type {string} */ id) => { did.push(`restore ${id}`); } });
      const ctx = /** @type {any} */ ({ client: { base: '' }, store: { getState: () => state }, navigate: (/** @type {string} */ t) => did.push(`go ${t}`), bus: { emit: (/** @type {string} */ ev, /** @type {any} */ e) => did.push(ev === 'toast' ? `toast ${e.message}${e.action ? ` [${e.action.label}]` : ''}` : ev) } });
      /** @type {any[]} */ const toasts = [];
      const realEmit = ctx.bus.emit;
      ctx.bus.emit = (/** @type {string} */ ev, /** @type {any} */ e) => { if (ev === 'toast') toasts.push(e); realEmit(ev, e); };
      const menu = M.createRunMenu(ctx, { runs: () => rows, pick: (/** @type {string} */ id) => { did.push(`pick ${id}`); state.run = id; }, nights, storage });
      const host = document.createElement('div');
      host.append(menu.button);
      document.body.append(host);
      menu.update();
      const search = () => /** @type {HTMLInputElement} */ (menu.el.querySelector('.rm-search'));
      const key = (/** @type {string} */ k, /** @type {any} */ extra = {}) => search().dispatchEvent(new KeyboardEvent('keydown', { key: k, bubbles: true, cancelable: true, ...extra }));
      const type = (/** @type {string} */ t) => { search().value = t; search().dispatchEvent(new Event('input', { bubbles: true })); };
      const shown = () => [...menu.el.querySelectorAll('.rm-item')].map((el) => /** @type {HTMLElement} */ (el).dataset.key).join();
      const active = () => { const el = /** @type {HTMLElement | null} */ (menu.el.querySelector('.rm-item.active')); return el ? el.dataset.key : ''; };
      const tick = () => new Promise((r) => setTimeout(r, 0));
      const end = () => { menu.close(); host.remove(); menu.el.remove(); document.querySelectorAll('dialog.rm-dialog').forEach((d) => d.remove()); };
      return { menu, did, state, toasts, search, key, type, shown, active, tick, end, setRows: (/** @type {any[]} */ r) => { rows = r; } };
    };

    it('the button names the run on screen; opening focuses the search, marks that run and lists the newest first by day, from the top', async () => {
      const m = mount();
      expect(/ · cfg_a · det$/.test(m.menu.button.textContent.replace('▾', ''))).toBe(true);
      m.menu.button.click();
      await m.tick();
      expect(`${document.activeElement === m.search()}|${m.menu.button.getAttribute('aria-expanded')}|${m.shown()}|${m.active()}`).toBe('true|true|eval_a,night:n_new,eval_b,broken_e,original.train|');
      m.key('ArrowDown');
      expect(`${menu_selected(m)}|${m.search().getAttribute('aria-activedescendant') === menu_row(m, 'eval_a').id}`).toBe('eval_a|true');
      expect([...m.menu.el.querySelectorAll('.rm-chip')].map((c) => c.textContent).join('|')).toBe('All5|Nights1|Captures3|Original data1');
      expect(m.menu.el.querySelector('.rm-count').textContent).toBe('5 runs');
      m.end();
    });
    const menu_row = (/** @type {any} */ m, /** @type {string} */ key) => m.menu.el.querySelector(`.rm-item[data-key="${key}"] [role="option"]`);
    const menu_selected = (/** @type {any} */ m) => [...m.menu.el.querySelectorAll('[role="option"][aria-selected="true"]')].map((el) => el.closest('.rm-item').dataset.key).join();

    it('arrows choose, Enter shows the run, the menu closes and the focus is back on the button', async () => {
      const m = mount();
      m.menu.open();
      m.key('ArrowDown'); m.key('ArrowDown'); m.key('ArrowDown');
      expect(m.active()).toBe('eval_b');
      m.key('Enter');
      expect(`${m.did.join()}|${m.menu.isOpen()}|${document.activeElement === m.menu.button}|${m.menu.el.hidden}`).toBe('pick eval_b|false|true|true');
      m.menu.update();
      expect(/ · other · det$/.test(m.menu.button.textContent.replace('▾', ''))).toBe(true);
      m.end();
    });
    it('Esc closes without a choice; ArrowDown on the button opens', async () => {
      const m = mount();
      m.menu.button.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown', bubbles: true, cancelable: true }));
      expect(m.menu.isOpen()).toBe(true);
      m.key('Escape');
      expect(`${m.menu.isOpen()}|${m.did.length}|${document.activeElement === m.menu.button}`).toBe('false|0|true');
      m.end();
    });
    it('typing filters, the first match is chosen, a chip narrows to a kind, and no match offers the way back', async () => {
      const m = mount();
      m.menu.open();
      m.type('other');
      expect(`${m.shown()}|${m.active()}|${m.menu.el.querySelector('.rm-count').textContent}`).toBe('eval_b|eval_b|1 of 5 runs');
      m.type('');
      /** @type {HTMLElement} */ ([...m.menu.el.querySelectorAll('.rm-chip')].find((c) => c.textContent.startsWith('Nights'))).click();
      expect(`${m.shown()}|${m.menu.el.querySelector('.rm-chip.on').getAttribute('aria-checked')}`).toBe('night:n_new|true');
      m.type('zzz');
      expect(`${m.shown()}|${m.menu.el.querySelector('.rm-empty b').textContent}`).toBe('|Nothing matches “zzz”');
      /** @type {HTMLElement} */ (m.menu.el.querySelector('.rm-empty .btn')).click();
      expect(m.shown().split(',').length).toBe(5);
      m.end();
    });
    it('the sort switch turns the order', async () => {
      const m = mount();
      m.menu.open();
      /** @type {HTMLElement} */ (m.menu.el.querySelector('.rm-sort')).click();
      expect(`${m.shown()}|${m.menu.el.querySelector('.rm-sort').textContent}`).toBe('broken_e,eval_b,night:n_new,eval_a,original.train|Oldest first');
      m.end();
    });
    it('a night: the row plays it, from every page, as its Play button does', async () => {
      const m = mount();
      m.menu.open();
      menu_row(m, 'night:n_new').click();
      expect(`${m.did.join()}|${m.menu.isOpen()}`).toBe('play n_new|false');
      m.state.tab = 'player';
      m.menu.open();
      menu_row(m, 'night:n_new').click();
      m.state.tab = 'overview';
      m.menu.open();
      /** @type {HTMLElement} */ (m.menu.el.querySelector('.rm-item[data-key="night:n_new"] .rm-play')).click();
      expect(m.did.filter((d) => !d.startsWith('toast')).join()).toBe('play n_new,play n_new,play n_new');
      expect(m.menu.el.querySelectorAll('.rm-play').length).toBe(1);                 // captures have no Play
      m.end();
    });
    it('→ opens the details of the chosen row: id, folder with Copy, and what can be done; ← closes them', async () => {
      const m = mount();
      m.menu.open();
      await m.tick(); await m.tick();
      m.key('ArrowDown'); m.key('ArrowDown');
      m.key('ArrowRight');
      const d = m.menu.el.querySelector('.rm-details');
      expect([...d.querySelectorAll('.rm-value')].map((v) => v.textContent).join('|')).toBe('n_new|/r/2026_12_30_220000');
      expect([...d.querySelectorAll('button')].map((b) => b.textContent).join('|')).toBe('Copy|Copy|▶ Play|Scorecard|Compare …|Delete…');
      expect(m.menu.el.querySelector('.rm-item.open .rm-more').getAttribute('aria-expanded')).toBe('true');
      m.key('ArrowLeft');
      expect(m.menu.el.querySelector('.rm-details')).toBe(null);
      m.end();
    });
    it('a run that cannot be read is not opened: its row shows why', async () => {
      const m = mount();
      m.menu.open();
      await m.tick(); await m.tick();
      menu_row(m, 'broken_e').click();
      expect(`${m.did.length}|${m.menu.isOpen()}|${menu_row(m, 'broken_e').getAttribute('aria-disabled')}|${m.menu.el.querySelector('.rm-details .rm-bad').textContent}`).toBe('0|true|true|It cannot be opened: bad manifest');
      expect([...m.menu.el.querySelectorAll('.rm-details .rm-actions button')].map((b) => b.textContent).join()).toBe('Delete…');
      m.end();
    });
    const details = async (/** @type {any} */ m, /** @type {string} */ key) => {
      m.menu.open();
      await m.tick(); await m.tick();
      /** @type {HTMLElement} */ (m.menu.el.querySelector(`.rm-item[data-key="${key}"] .rm-more`)).click();
      return [...m.menu.el.querySelectorAll('.rm-details .rm-actions > *')].map((b) => b.textContent).filter(Boolean).join('|');
    };
    it('Delete is not offered for original data or the run on screen, and not without the routes', async () => {
      let m = mount();
      expect(await details(m, 'original.train')).toBe('Show');
      m.end();
      m = mount();
      expect(await details(m, 'eval_a')).toBe('On screen|It is on screen now: choose another run to delete this one.');
      m.end();
      m = mount({ noStorage: true, infos: null });
      expect(`${await details(m, 'eval_b')}`).toBe('Show');
      m.end();
      m = mount({ noStorage: true, infos: null });
      expect(await details(m, 'night:n_new')).toBe('▶ Play|Scorecard|Compare …');
      m.end();
      m = mount({ protect: ['pinned'] });
      expect(await details(m, 'eval_b')).toBe('Show|Cannot be deleted: it is pinned');
      m.end();
    });
    it('deleting a capture asks first with its name, size and the way back; Cancel has the focus and removes nothing', async () => {
      const m = mount();
      await details(m, 'eval_b');
      /** @type {HTMLElement} */ (m.menu.el.querySelector('.rm-delete')).click();
      await m.tick();
      const dlg = /** @type {HTMLDialogElement} */ (document.querySelector('dialog.rm-dialog[open]'));
      expect(`${dlg.querySelector('h3').textContent}|${/ · other · det$/.test(dlg.querySelector('.rm-dialog-name').textContent)}|${dlg.textContent.includes('Size: 3.0 MB.')}|${dlg.textContent.includes('You can restore it on the Storage page')}|${dlg.textContent.includes('D:/runs/eval_b')}`)
        .toBe('Delete this capture?|true|true|true|true');
      expect(`${document.activeElement.textContent}|${dlg.querySelector('.rs-danger').textContent}`).toBe('Cancel|Move to trash, 3.0 MB');
      /** @type {HTMLElement} */ (document.activeElement).click();
      expect(`${dlg.open}|${m.did.filter((d) => d.startsWith('trash')).length}|${m.menu.isOpen()}`).toBe('false|0|true');
      m.end();
    });
    it('confirmed: the capture goes to the trash, the list is read again, and the toast has Undo, which restores it', async () => {
      const m = mount();
      await details(m, 'eval_b');
      /** @type {HTMLElement} */ (m.menu.el.querySelector('.rm-delete')).click();
      await m.tick();
      /** @type {HTMLElement} */ (document.querySelector('dialog.rm-dialog[open] .rs-danger')).click();
      await m.tick(); await m.tick(); await m.tick();
      expect(m.did.slice(0, 3).join(';').replace(/trash: .* · other/, 'trash: X · other')).toBe('trash eval_b;toast Moved to the trash: X · other · det. Restore it on the Storage page. [Undo];runs-refresh');
      expect(m.shown().includes('eval_b')).toBe(false);
      await m.toasts[0].action.run();
      expect(m.did.includes('restore eval_b__x')).toBe(true);
      m.end();
    });
    it('a night: its size is measured first, then its results folder goes to the trash, with Undo', async () => {
      const m = mount();
      await details(m, 'night:n_new');
      /** @type {HTMLElement} */ (m.menu.el.querySelector('.rm-delete')).click();
      await m.tick(); await m.tick();
      const dlg = /** @type {HTMLDialogElement} */ (document.querySelector('dialog.rm-dialog[open]'));
      expect(`${dlg.querySelector('h3').textContent}|${dlg.querySelector('.rs-danger').textContent}`).toBe('Delete the results of this night?|Move to trash, 2.5 MB');
      /** @type {HTMLElement} */ (dlg.querySelector('.rs-danger')).click();
      await m.tick(); await m.tick(); await m.tick();
      expect(m.did.filter((d) => d.startsWith('night_')).join()).toBe('night_trash n_new true,night_trash n_new false');
      expect(m.shown().includes('night:n_new')).toBe(false);
      await m.toasts[0].action.run();
      expect(m.did.includes('night_restore n_new T1')).toBe(true);
      m.end();
    });
    it('Select: ticks captures only, never a night, original data or the run on screen; one confirmation moves them all, Undo brings all back', async () => {
      const m = mount();
      m.menu.open();
      await m.tick();
      const button = (/** @type {string} */ t) => /** @type {HTMLButtonElement} */ ([...m.menu.el.querySelectorAll('button')].find((x) => (x.textContent || '').startsWith(t)));
      button('Select').click();
      for (const key of ['night:n_new', 'original.train', 'eval_a']) /** @type {HTMLElement} */ (menu_row(m, key)).click();
      expect(menu_selected(m)).toBe('');
      expect(button('Move to trash').disabled).toBe(true);
      expect(!!m.menu.el.querySelector('.rm-play, .rm-more')).toBe(false);
      button('Select all 2').click();
      expect(`${menu_selected(m)}|${m.menu.el.querySelector('.rm-count').textContent}`).toBe('eval_b,broken_e|2 captures, 3.0 MB or more');
      button('Move to trash').click();
      expect(document.activeElement && document.activeElement.textContent).toBe('Cancel');
      expect(m.did.some((/** @type {string} */ d) => d.startsWith('trash'))).toBe(false);
      /** @type {HTMLElement} */ (document.querySelector('dialog.rm-dialog[open] .rs-danger')).click();
      for (let i = 0; i < 6; i++) await m.tick();
      expect(m.did.filter((/** @type {string} */ d) => d.startsWith('trash')).join()).toBe('trash eval_b,trash broken_e');
      expect(m.shown()).toBe('eval_a,night:n_new,original.train');
      await m.toasts[m.toasts.length - 1].action.run();
      expect(m.did.filter((/** @type {string} */ d) => d.startsWith('restore')).join()).toBe('restore eval_b__x,restore broken_e__x');
      m.end();
    });
    it('Esc leaves the selection first, then the menu', async () => {
      const m = mount();
      m.menu.open();
      await m.tick();
      /** @type {HTMLElement} */ (m.menu.el.querySelector('.rm-pick')).click();
      m.key('Escape');
      expect(`${m.menu.isOpen()}|${!!m.menu.el.querySelector('.rm-tick')}`).toBe('true|false');
      m.key('Escape');
      expect(m.menu.isOpen()).toBe(false);
      m.end();
    });
    it('hundreds of captures: a page of rows is drawn, the rest on request, and a search goes through all', async () => {
      const rows = Array.from({ length: 700 }, (_, i) => cap(`run_${String(i).padStart(3, '0')}`, NOW - i * 3600e3, { config_name: i === 650 ? 'needle' : 'cfg' }));
      const m = mount({ rows, nights: [] });
      const t0 = performance.now();
      m.menu.open();
      m.type('needle');
      const ms = performance.now() - t0;
      expect(`${m.shown()}|${ms < 500}`).toBe('run_650|true');
      m.type('');
      expect(`${m.menu.el.querySelectorAll('.rm-item').length}|${m.menu.el.querySelector('.rm-all').textContent}`).toBe('150|Show more (550 older or later ones are not listed)');
      /** @type {HTMLElement} */ (m.menu.el.querySelector('.rm-all')).click();
      expect(m.menu.el.querySelectorAll('.rm-item').length).toBe(700);
      m.end();
    });
    it('no runs at all: says so and leads to Run Control; one kind only: no chips', async () => {
      let m = mount({ rows: [], nights: [] });
      m.state.run = /** @type {any} */ (null);
      m.menu.update(true);
      m.menu.open();
      expect(`${m.menu.button.textContent.replace('▾', '')}|${m.menu.el.querySelector('.rm-empty b').textContent}|${m.menu.el.querySelectorAll('.rm-chip').length}`).toBe('No run|No runs yet|0');
      /** @type {HTMLElement} */ (m.menu.el.querySelector('.rm-empty .btn')).click();
      expect(`${m.did.join()}|${m.menu.isOpen()}`).toBe('go launcher|false');
      m.end();
      m = mount({ rows: [], nights: [night('only', NOW)], infos: { only: info() } });
      m.menu.open();
      expect(`${m.shown()}|${m.menu.el.querySelectorAll('.rm-chip').length}`).toBe('night:only|0');
      m.end();
    });
    it('updating on every frame costs nothing while the runs and the run on screen are the same', () => {
      const m = mount();
      const before = m.menu.button.title;
      m.menu.button.title = 'untouched';
      m.menu.update(); m.menu.update();
      expect(m.menu.button.title).toBe('untouched');
      m.state.run = 'eval_b';
      m.menu.update();
      expect(m.menu.button.title !== 'untouched' && m.menu.button.title !== before).toBe(true);
      m.end();
    });
  });
}
