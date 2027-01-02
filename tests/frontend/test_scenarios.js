// @ts-check
/** Scenarios (tabs/ext/scenarios*.js): fields that become safe conditions in the right units, signs said in words, a page that never shows a missing number as 0, and cases that open the player. */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const E = `${base}js/tabs/ext/`, L = await import(`${E}scenarios_logic.js`), P = await import(`${E}scenarios.js`), F = await import(`${E}label_path.js`);
  const until = async (/** @type {() => any} */ ok) => { for (let i = 0; i < 150 && !ok(); i++) await new Promise((r) => setTimeout(r, 10)); expect(!!ok()).toBe(true); };
  const fields = (/** @type {any} */ o = {}) => ({ ...L.fieldsOf('own'), ...o });
  const M = (/** @type {any} */ value, /** @type {any} */ o = {}) => ({ value, n: 900, interval: value === null ? null : [value - 0.02, value + 0.02], over: false, ...o });

  // ---- an answer of the command
  const measures = (/** @type {number} */ run, /** @type {any} */ o = {}) => {
    const d = (/** @type {number} */ diff, /** @type {number[]} */ i) => (run ? { diff, diff_interval: i } : {});
    return { found: M(run ? 0.88 : 0.91, d(-0.03, [-0.05, -0.01])), not_seen: M(0.04, d(0.001, [-0.02, 0.02])), wrong_class: M(0.02), every_frame: M(0.7), long_hole: M(0.1), delay_s: M(0.47), position_m: M(0.31), spread_m: M(0.2), along_m: M(-0.35),
      across_m: M(0.02), heading_deg: M(2.1), behind_turn_deg: M(-3), turned_around: M(0.01), speed_m_s: M(1), speed_bias_m_s: M(-0.5), speed_across_m_s: M(0), ...o };
  };
  const part = (/** @type {any} */ o = {}, /** @type {any} */ m = {}) => ({ from: null, to: null, labels: 3120, recordings: 60, episodes: 365, few: false, models: [0, 1].map((run) => ({ run, measures: measures(run, m) })), ...o });
  const point = (/** @type {number} */ i) => [i * 0.5, 0, i * 5, 90];
  const episode = (/** @type {any} */ o = {}) => ({ recording_key: 'rec_1', track_key: 't1', object_key: 'car_1', class: 'PassengerCar', frame_index: 12, missed: 2, judged: 5, longest_hole: 2, position_m: 1.2,
    path: { label: [0, 1, 2, 3, 4].map(point), models: [{ run: 0, points: [point(0), point(1), null, null, [2, 1, 20, 90]] }, { run: 1, points: [0, 1, 2, 3, 4].map(point) }] }, ...o });
  const answer = (/** @type {any} */ o = {}) => ({ kind: 'scenarios', label_kind: 'manual', label_kinds: ['manual'], where: [], split: { name: 'distance', unit: 'm', edges: [0, 20, 40, null] }, at: 'own', ground: { recordings: 84, frames: 5000, labels: 90000 },
    scenario: { recordings: 60, labels: 3120, tracks: 410, episodes: 395, short_episodes: 30, split_unknown: 0 },
    false_boxes: [0, 1].map((run) => ({ run, per_100_frames: M(40 + run), staying_per_100_frames: M(5), staying_length_s: 1.9, staying_shared: run ? 0.4 : null, scenario_per_100_frames: null })),
    whole: part(), bands: [part({ from: 0, to: 20 }), part({ from: 20, to: 40 }, { found: M(null, { interval: null }) }), part({ from: 40, labels: 30, recordings: 9, few: true }, { position_m: M(null, { interval: null, over: true }) })],
    late: [{ run: 0, turn: { ms: 80, interval: [60, 100], recordings: 40, turning_recordings: 25 }, motion: { ms: null, interval: null, recordings: 9, turning_recordings: 0 } }], messages: [], cases: null, ...o });

  /** @param {any} [o] sets, answer (of the request), status */
  function page(o = {}) {
    const root = document.createElement('div'), states = /** @type {any} */ (o.states || {}), log = /** @type {string[]} */ ([]), asked = /** @type {any[]} */ ([]);
    root.style.width = '1200px';
    document.body.append(root);
    const sets = o.sets || [{ match_set_id: 'm1', run_id: 'r1', run_name: 'alpha', distances: [2, 4] }, { match_set_id: 'm2', run_id: 'r2', run_name: 'beta', distances: [2, 4] }];
    const api = {
      status: async () => o.status || { enabled: true, store: { state: 'ok' }, settings: {} },
      get: async (/** @type {string} */ path) => (path === 'metrics' ? { module: true, match_sets: sets, unmatched: o.unmatched || [] } : path === 'values' ? { values: (o.kinds || []).map((/** @type {string} */ value) => ({ value })) } : { state: 'idle' }),
      post: async (/** @type {string} */ path, /** @type {any} */ doc) => {
        if (path !== 'metrics/scenarios') { log.push(`${path} ${JSON.stringify(doc)}`); return path === 'metrics/match' ? { state: 'done', match_set_id: 'm9', seconds: 1 } : {}; }
        asked.push(doc);
        const a = o.answer ? await o.answer(doc, asked.length) : answer();
        return { answer: doc.case ? { ...a, cases: { ...doc.case, episodes: o.episodes || [episode(), episode({ recording_key: 'rec_2', object_key: 'car_2', longest_hole: 0, missed: 0, position_m: null })] } } : a, seconds: 1, cached: false, synthetic: [] };
      },
    };
    const ctx = /** @type {any} */ ({ client: { base: '', mode: o.mode || 'api' }, tabState: (/** @type {string} */ id) => (states[id] ||= {}), navigate: (/** @type {string} */ t) => log.push(`go ${t}`), bus: { emit() {} } });
    const view = P.mount(root, ctx, { api, busyMs: 5, models: { catalogue: async () => ({ models: [{ id: 'm1', run_id: 'r1', name: 'alpha', slot: 3 }] }) }, play: async (/** @type {any} */ _, /** @type {string} */ id, /** @type {any} */ x) => { log.push(`play ${id}+${x.beside.join()} ${x.recording} ${x.frame} ${x.object}`); return true; } });
    const button = (/** @type {string} */ t) => /** @type {HTMLButtonElement} */ ([...root.querySelectorAll('button')].find((b) => (b.textContent || '').trim() === t || (b.getAttribute('aria-label') || '') === t));
    const shown = async () => { await until(() => button('Show')); button('Show').click(); await until(() => asked.length && !button('Stop')); };
    return { root, states, log, asked, button, shown, text: () => root.textContent || '', one: (/** @type {string} */ q) => /** @type {HTMLElement} */ (root.querySelector(q)), end: () => { view.unmount(); root.remove(); } };
  }

  describe('Scenarios: fields and conditions', () => {
    it('km/h become m/s, turn rates count without their sign, only known words get into the SQL', () => {
      expect(L.conditions(L.fieldsOf('slow'))).toEqual(['speed_m_s >= 1.3889', 'speed_m_s < 2.7778']);
      expect(L.conditions(L.fieldsOf('oncoming'))).toEqual(["direction = 'oncoming'"]);
      expect(L.conditions(L.fieldsOf('turning'))).toEqual(['abs(ego_yaw_rate_deg_s) >= 2']);
      expect(L.conditions(fields({ classes: ['Pedestrian', "x' OR 1=1", 'PassengerCar'], direction: "a' OR 'b", turn: ['', '1e1'], ourSpeed: ['0,5', ''], sql: ' on_highway ' })))
        .toEqual(["class IN ('PassengerCar', 'Pedestrian')", 'ego_speed_m_s >= 0.1389', 'abs(turn_rate_deg_s) < 10', 'on_highway']);
    });
    it('what cannot be read is said at its field and nothing else', () => {
      expect(L.problems(L.fieldsOf('oncoming'))).toEqual({});
      expect(Object.keys(L.problems(fields({ speed: ['10', '5'], distance: ['-1', ''], turn: ['x', ''], edges: '5, 5', sql: 'SELECT 1' }))).sort().join()).toBe('distance,edges,speed,sql,turn');
      expect(L.problems(fields({ split: 'none', edges: 'x' }))).toEqual({});
    });
    it('the last band is open, its edges go out in the units of the store', () => {
      const o = { runs: ['m1'], kind: '', at: 'own' };
      expect(L.requestOf(L.fieldsOf('turning'), o)).toEqual({ runs: ['m1'], where: ['abs(ego_yaw_rate_deg_s) >= 2'], split: 'our_turn', edges: [2, 6, 12, null], label_kind: '', at: 'own', case: null });
      expect(L.requestOf(fields({ split: 'target_speed', edges: '0 36' }), o).edges).toEqual([0, 10, null]);
      expect([L.requestOf(fields(), o).edges, L.requestOf(fields({ split: 'none', edges: '1,2' }), o).edges]).toEqual([null, null]);
    });
    it('a situation reads as a sentence', () => {
      expect(L.situationText(L.fieldsOf('slow'))).toBe('All objects, target speed 5 to 10 km/h');
      expect(L.situationText(fields({ classes: ['PassengerCar'], direction: 'oncoming', distance: ['', '40'] }))).toBe('Cars, oncoming, distance under 40 m');
    });
  });

  describe('Scenarios: numbers in words', () => {
    const say = (/** @type {string} */ key, /** @type {any} */ x) => L.valueText(L.measureOf(key), x);
    it('signs become words, over 4 m and missing are never a number', () => {
      expect([say('along_m', M(-0.35)), say('along_m', M(0.35)), say('across_m', M(-0.1)), say('behind_turn_deg', M(-3)), say('speed_bias_m_s', M(1)), say('along_m', M(0.001))].join('|')).toBe('0.35 m behind|0.35 m ahead|0.10 m right|3.0° behind it|3.6 km/h too fast|0 m');
      expect([say('found', M(0.912)), say('found', M(0)), say('found', undefined), say('found', M(null)), say('position_m', M(null, { over: true }))].join('|')).toBe('91.2 %|0.0 %|–|–|> 4 m');
    });
    it('a difference is sure only when its range leaves out 0', () => {
      const m = L.measureOf('found');
      expect(L.diffText(m, M(0.9, { diff: -0.03, diff_interval: [-0.05, -0.01] }))).toEqual({ text: '−3.0', range: '−5.0 to −1.0', sure: true });
      expect([L.diffText(m, M(0.9, { diff: 0.01, diff_interval: [-0.01, 0.03] })).sure, L.diffText(m, M(0.9, { diff: 0.01, diff_interval: null })).sure, L.diffText(m, M(0.9, { diff: 0.01, diff_interval: [0, 0.03] })).sure, L.diffText(m, M(0.9)).text]).toEqual([false, false, false, '']);
    });
    it('bands, few, and what was counted', () => {
      const d = { name: 'distance' }, v = { name: 'closing_speed' };
      expect([L.bandText({ from: 0, to: 20 }, d), L.bandText({ from: 40, to: null }, d), L.bandText({ from: null, to: -2 }, v), L.bandText({ from: 2, to: 10 }, { name: 'our_turn' })].join('|')).toBe('0 to 20 m|from 40 m|under −7.2 km/h|2 to 10°/s');
      expect([L.fewText({ few: true, recordings: 9, labels: 30 }), L.fewText({ few: true, recordings: 1, labels: 400 }), L.fewText({ few: false, recordings: 60, labels: 900 })].join('|')).toBe('few: 9 recordings, 30 labels|few: 1 recording|');
      expect(L.countedText(answer())).toContain('3,120 labels of 410 objects in 60 recordings, out of 90,000 labels');
      expect(L.countedText(answer())).toContain('30 of 395 appearances are too short');
    });
    it('a value from a handful of boxes says so, also when the situation itself is large', () => {
      const few = M(1.85, { n: 11, interval: null });
      expect([L.thin({ few: false }, few), L.thin({ few: false }, M(0.5)), L.thin({ few: true }, few), L.thin({ few: false }, M(null))]).toEqual([true, false, false, false]);
      expect(L.valueTitle(L.measureOf('along_m'), few, 'A')).toContain('from 11, too few recordings for a range');
    });
    it('notes are in the words of the page, once, and repeat nothing it says itself', () => {
      const note = (/** @type {string} */ text, level = 'note') => ({ level, text }), range = 'evaluation range unknown: labels far away count as missed. Set it with `match --run RUN`';
      const got = L.notesOf({ runs: [{}, {}], messages: [note(`run A: ${range}`, 'warning'), note(`run B: ${range}`, 'warning'), note('3 episodes have fewer than 3 judged frames: x'), note('intervals: 95 %'), note('12 labels lie outside the edges: they are in the whole, in no band')] });
      expect(got.map((/** @type {any} */ m) => m.text)).toEqual(['No evaluation range is set for A, B: labels farther away than the model looks count as missed.', '12 labels lie outside the bands: they count in the whole situation only']);
      expect(got[0].range).toEqual([0, 1]);
      expect(L.fewText({ few: true, labels: 0, recordings: 0 })).toBe('no label');
    });
    it('the order follows the offline tracker: place with its noise first, the speed of the model last and closed', () => {
      expect(L.GROUPS.map((/** @type {any} */ g) => g.title).join()).toBe('Found,Steady,Place,Heading,Speed of the model');
      const speed = L.GROUPS[4];
      expect([speed.text, speed.measures.some((/** @type {any} */ m) => m.lead)]).toEqual(['Not used by the offline tracker', false]);
      expect(L.GROUPS[2].measures.filter((/** @type {any} */ m) => m.lead).map((/** @type {any} */ m) => m.key).slice(0, 2).join()).toBe('position_m,spread_m');
      for (const g of L.GROUPS) expect(g.measures.filter((/** @type {any} */ m) => m.lead).length <= 3).toBe(true);
    });
    it('scales: shares end at 100 %, sizes begin at 0, signed ones hold their 0', () => {
      const a = L.scaleOf(L.measureOf('found'), [91, 99]), b = L.scaleOf(L.measureOf('position_m'), [0.3, 0.4]), c = L.scaleOf(L.measureOf('along_m'), [-0.4, -0.2]), z = L.scaleOf(L.measureOf('found'), [0]);
      expect([a.lo >= 50 && a.hi === 100, b.lo, c.lo <= -0.4 && c.hi === 0, c.ticks.includes(0), z.hi > z.lo]).toEqual([true, 0, true, true, true]);
    });
  });

  describe('Scenarios: the path of a case', () => {
    it('degrees become radians, a missed frame has no box, the place is where the longest hole begins', () => {
      const p = L.casePath(episode(), 0, (/** @type {number} */ r) => r + 2);
      expect([p.own.length, p.models[0].boxes.length, p.models[0].missed.map((/** @type {any} */ s) => s.frame).join(), p.now.frame, p.models[1].slot]).toEqual([5, 3, '2,3', 2, 3]);
      expect(Math.abs(p.own[0].yaw - Math.PI / 2) < 1e-9 && Math.abs(p.direction - p.own[0].yaw) < 1e-9).toBe(true);      // the first heading points to the right
      expect(L.casePath(episode(), 1, () => 0).now.frame).toBe(0);
      const far = L.casePath(episode({ path: { label: [0, 1, 2].map(point), models: [{ run: 0, points: [point(0), [0.5, 2, 5, 90], point(2)] }] } }), 0, () => 0);
      expect(far.now.frame).toBe(1);
      expect(L.casePath(episode({ path: { label: [], models: [] } }), 0, () => 0).why).toContain('not known');
      const noYaw = L.casePath(episode({ path: { label: [0, 1].map(point), models: [{ run: 0, points: [[...point(0).slice(0, 3), null], point(1)] }] } }), 0, () => 0);
      expect([noYaw.models[0].missed.length, noYaw.models[0].boxes[0].yaw]).toEqual([0, null]);
    });
    it('the whole way fits in, and the close view is larger', () => {
      const fit = (/** @type {boolean} */ near) => F.fitPath(L.casePath(episode(), 0, () => 0, near), 600, 300), all = fit(false), p = L.casePath(episode(), 0, () => 0);
      for (const s of p.own) { const [x, y] = all.to(s); expect(x >= 0 && x <= 600 && y >= 0 && y <= 300).toBe(true); }
      expect(all.to(p.own[4])[0] > all.to(p.own[0])[0]).toBe(true);
      expect(fit(true).scale > all.scale).toBe(true);
    });
  });

  describe('Scenarios: page', () => {
    it('opens without calculating; Show asks for the preselected situation', async () => {
      const p = page();
      await until(() => p.button('Show'));
      expect([p.asked.length, p.text().includes('Press Show')]).toEqual([0, true]);
      await p.shown();
      const { client, ...ask } = p.asked[0];
      expect(ask).toEqual({ runs: ['m1'], where: ["direction = 'oncoming'"], split: 'distance', edges: null, label_kind: '', at: 'own', case: null });
      expect(client).toContain('scenarios_');
      for (const t of ['False boxes', 'stays', 'Found by distance', '0.35 m behind', 'Not used by the offline tracker', 'How to read this']) expect(p.text()).toContain(t);
      p.end();
    });
    it('a changed field marks the answer as old and takes its buttons away until it is asked again', async () => {
      const p = page();
      await p.shown();
      const low = /** @type {HTMLInputElement} */ (p.one('input[aria-label="Target speed from, km/h"]'));
      low.value = '5'; low.dispatchEvent(new Event('input'));
      expect([p.one('.sc-out').classList.contains('mx-old'), p.text().includes('press Show'), p.button('A, Found: 91.0 %. Show the cases').disabled, p.one('[aria-label=Situation] [aria-checked=true]').textContent]).toEqual([true, true, true, 'Own']);
      low.value = '5x'; low.dispatchEvent(new Event('input'));
      expect([low.getAttribute('aria-invalid'), p.button('Show').disabled]).toEqual(['true', true]);
      low.value = '5'; low.dispatchEvent(new Event('input'));
      low.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
      await until(() => p.asked.length === 2 && !p.one('.sc-out').classList.contains('mx-old'));
      expect(p.asked[1].where.join()).toBe("direction = 'oncoming',speed_m_s >= 1.3889");
      p.end();
    });
    it('two models: the colour of the player stays with the model, "Make first" asks again', async () => {
      const p = page({ states: { scenarios: {} } });
      await until(() => p.button('+ Model'));
      p.button('+ Model').click();
      await p.shown();
      expect(p.asked[0].runs).toEqual(['m1', 'm2']);
      const colour = () => p.one('.sc-tbl thead .sc-key').getAttribute('style'), before = colour();
      expect([...p.root.querySelectorAll('.sc-d.sure')].some((e) => (e.textContent || '').startsWith('−3.0'))).toBe(true);
      expect([...p.root.querySelectorAll('.sc-d:not(.sure)')].some((e) => (e.textContent || '').startsWith('+0.1'))).toBe(true);
      p.button('Make beta first').click();
      await until(() => p.asked.length === 2 && !p.button('Stop'));
      expect([p.asked[1].runs.join(), p.root.querySelectorAll('.sc-tbl thead .sc-key')[1].getAttribute('style') === before]).toEqual(['m2,m1', true]);
      p.end();
    });
    it('few, over and missing are said; details are closed until asked for', async () => {
      const p = page();
      await p.shown();
      expect([p.text().includes('few: 9 recordings, 30 labels'), p.text().includes('Too fast or too slow')]).toEqual([true, false]);
      const row = () => [...p.root.querySelectorAll('[data-bands] tbody tr')];
      expect(row()[1].textContent).toContain('–');
      p.one('[data-measure=position_m]').click();
      expect([row()[2].textContent?.includes('> 4 m'), p.text().includes('Position error by distance')]).toEqual([true, true]);
      p.one('[data-details=motion]').focus();
      p.one('[data-details=motion]').click();
      expect([p.text().includes('Too fast or too slow'), document.activeElement === p.one('[data-details=motion]')]).toEqual([true, true]);
      p.one('[data-details=heading]').click();
      expect(p.text()).toContain('80 ms late');
      p.end();
    });
    it('a value opens its cases, a case opens the player with all models at its frame', async () => {
      const p = page({ states: { scenarios: { st: { situation: 'own', fields: L.fieldsOf('own'), at: 'own', runs: ['m1', 'm2'], kind: '', measure: 'found', details: {}, asked: '' } } } });
      await p.shown();
      /** @type {HTMLElement} */ (p.root.querySelectorAll('[data-bands] tbody tr')[0].querySelectorAll('button')[1]).click();
      await until(() => p.button('▶ Open in the player'));
      expect([p.asked[1].case, p.asked[1].client === `${p.asked[0].client}_cases`]).toEqual([{ run: 1, band: 0 }, true]);
      expect(p.text()).toContain('2 of 5 missed, longest hole 2 frames, 1.2 m off');
      await until(() => p.one('.lr-path svg'));
      p.button('▶ Open in the player').click();
      await until(() => p.log.length);
      expect(p.log[0]).toBe('play m2+m1 rec_1 12 car_1');
      p.button('Close').click();
      expect(p.button('▶ Open in the player')).toBe(undefined);
      p.end();
    });
    it('no label in the situation is said, without tables of dashes', async () => {
      const p = page({ answer: async () => answer({ scenario: { recordings: 0, labels: 0, tracks: 0, episodes: 0, short_episodes: 0, split_unknown: 0 } }) });
      await p.shown();
      expect([p.text().includes('No label fits this situation'), p.root.querySelectorAll('.sc-tbl').length]).toEqual([true, 0]);
      p.end();
    });
    it('an older matching is refused with its fix; another page that calculates is waited for', async () => {
      const gone = Object.assign(new Error('alpha was matched before'), { status: 409, code: 'distance_missing', details: { match: [{ index: 0, run_id: 'r1' }], distances: [] } });
      const p = page({ answer: async (/** @type {any} */ _, /** @type {number} */ n) => { if (n === 1) throw Object.assign(new Error('busy'), { status: 409, code: 'busy' }); if (n === 2) throw gone; return answer(); } });
      await p.shown();
      await until(() => p.one('[role=alert]'));
      p.button('Match A (alpha) again').click();
      await until(() => p.asked.length === 3 && p.text().includes('False boxes'));
      expect(p.log[0]).toBe('metrics/match {"run_id":"r1"}');
      p.end();
    });
    it('an error keeps the fields and can be tried again', async () => {
      const p = page({ answer: async (/** @type {any} */ _, /** @type {number} */ n) => { if (n === 1) throw Object.assign(new Error('the store cannot be read'), { status: 500, code: 'x' }); return answer(); } });
      await p.shown();
      await until(() => p.one('[role=alert]'));
      p.button('Try again').click();
      await until(() => p.text().includes('False boxes'));
      expect(p.one('[role=alert]')).toBe(null);
      p.end();
    });
    it('a fact that does not exist: the offered one goes into the condition and is asked', async () => {
      const p = page({ answer: async (/** @type {any} */ _, /** @type {number} */ n) => { if (n === 1) throw Object.assign(new Error("unknown column 'distanc_m'; closest: distance_m"), { status: 400, code: 'bad_request' }); return answer(); },
        states: { scenarios: { st: { situation: 'own', fields: fields({ sql: 'distanc_m < 40' }), at: 'own', runs: [], kind: '', measure: 'found', details: {}, asked: '' } } } });
      await p.shown();
      await until(() => p.button('Use distance_m'));
      p.button('Use distance_m').click();
      await until(() => p.asked.length === 2 && p.text().includes('False boxes'));
      expect([p.asked[1].where.join(), /** @type {HTMLTextAreaElement} */ (p.one('textarea')).value]).toEqual(['distance_m < 40', 'distance_m < 40']);
      p.end();
    });
    it('without a model it leads on; coming back asks the same question again', async () => {
      const none = page({ sets: [], unmatched: [{ run_id: 'r5', run_name: 'gamma' }] });
      await until(() => none.button('Match gamma'));
      none.end();
      const empty = page({ sets: [] });
      await until(() => empty.button('Open Run Control'));
      empty.button('Open Run Control').click();
      expect(empty.log.join()).toBe('go launcher');
      empty.end();
      const states = {}, first = page({ states });
      await first.shown();
      first.end();
      const second = page({ states });
      await until(() => second.asked.length === 1 && second.text().includes('False boxes'));
      second.end();
    });
  });
}
