// @ts-check
/** AEB simulator tab (js/tabs/ext/aeb_*.js): logic (rates, breakdowns, review marks, timeline lanes, BEV overlay items, links) and the API client. */
import { describe, it, expect } from './runner.js';

const PAL = { warn: 'W', err: 'E', accent: 'A', ok: 'O', textDim: 'D', text: 'T' };

/** A small run report as the backend sends it. */
function report() {
  const card = (cat, gate) => ({
    target: { det_id: 3, track_id: 7, class: 'car', score: 0.9, range_m: 18.2, speed_m_s: 0, track_age_frames: 12 },
    origin: { slot_type: 'memory', birth_slot_type: 'radar', sector: 'fc1', slot: 40, birth_slot: 5 },
    minimal_suppressor: { gate }, mi_hint: { id: 'MI-02' }, gates: [], counterfactuals: {},
    links: { detections: '#/detections?run=r&seq=s1&frame=30', queries: '#/queries?run=r&seq=s1&frame=30&q=40', evil: 'javascript:alert(1)', aeb: '#/aeb?run=r&seq=s1&frame=30' },
  });
  const ev = (id, a, b, peak, stage, ttc, cat) => ({ event_id: id, seq: id.split(':')[0], start_index: a, end_index: b, peak_index: peak, t_start_s: a / 10, t_end_s: b / 10,
    peak_stage: stage, min_ttc_s: ttc, triage: cat, card: card(cat, 'radar_support'), classify: { class: 'false' }, rules: [] });
  return {
    summary: {},
    sequences: [
      { seq: 's1', name: 'a', verdict: { verdict: 'FALSE_ACTIVATION', detail: 'x', offset_s: null }, expectation: { kind: 'none', source: 'run' }, events: [ev('s1:28', 28, 34, 31, 'partial', 1.2, 'prediction_error'), ev('s1:80', 80, 82, 81, 'full', 0.5, 'surrogate_sensitive')],
        max_stage: 'full', duration_s: 10, distance_m: 100, hard_braking_without_activation: [], warnings: [] },
      { seq: 's2', name: 'b', verdict: { verdict: 'PASS', detail: 'ok', offset_s: null }, expectation: { kind: 'none', source: 'run' }, events: [], max_stage: 'none', duration_s: 5, distance_m: 50,
        hard_braking_without_activation: [{}], warnings: ['w'] },
    ],
  };
}

/** @param {string} base */
export async function register(base) {
  const L = await import(base + 'js/tabs/ext/aeb_logic.js');
  const A = await import(base + 'js/tabs/ext/aeb_api.js');
  const tab = await import(base + 'js/tabs/ext/aeb.js');
  const R = await import(base + 'js/tabs/registry.js');
  const J = await import(base + 'js/tabs/ext/aeb_judge.js');

  describe('aeb registration', () => {
    it('the tab is registered and mounts a function', () => {
      expect(R.TAB_IDS.includes('aeb')).toBe(true);
      expect(typeof tab.mount).toBe('function');
      expect(R.tabDef('aeb').section).toBe('debug');
    });
    it('the surrogate label is fixed', () => {
      expect(L.SURROGATE_LABEL).toBe('surrogate AEB (gtdebug), not the production AEB');
    });
  });

  describe('aeb formatting', () => {
    it('numbers, TTC and rates', () => {
      expect(L.fmtNum(null)).toBe('—');
      expect(L.fmtNum(1.2345)).toBe('1.23');
      expect(L.fmtTtc(null)).toBe('no collision');
      expect(L.fmtTtc(0.5)).toBe('0.50 s');
      expect(L.fmtRate({ rate: 0, lo: 0, hi: 37.5 }, '/h')).toBe('0.0 /h  (95%: at most 37.50, rule of three)');
      expect(L.fmtRate({ rate: 2, lo: 0.5, hi: 7 }, '/h')).toBe('2.00 /h  (95%: 0.50 to 7.00)');
      expect(L.fmtRate({ rate: null, lo: null, hi: null }, '/km')).toBe('n/a');
      expect(L.fmtRate(null, '/km')).toBe('n/a');
    });
    it('stages rank and kinds', () => {
      expect(L.stageRank('full')).toBeGreaterThan(L.stageRank('partial'));
      expect(L.stageRank('bogus')).toBe(0);
      expect(L.stageKind('full')).toBe('fp');
      expect(L.verdictKind('PASS')).toBe('tp');
      expect(L.verdictKind('FALSE_ACTIVATION')).toBe('fp');
      expect(L.verdictKind('NOT_ACTIVATED')).toBe('neutral');
    });
    it('triage categories carry help text, unknown ones pass through', () => {
      expect(L.triageInfo('prediction_error').kind).toBe('fp');
      expect(L.triageInfo('prediction_error').help.length).toBeGreaterThan(10);
      expect(L.triageInfo('x').label).toBe('x');
    });
  });

  describe('aeb breakdowns and KPIs', () => {
    it('rows sort by count then key and sum to one', () => {
      const rows = L.breakdownRows({ b: 1, a: 1, c: 3 });
      expect(rows.map((r) => r.key)).toEqual(['c', 'a', 'b']);
      expect(rows[0].share).toBeCloseTo(0.6);
      expect(L.breakdownRows(null)).toEqual([]);
    });
    it('sections skip empty breakdowns', () => {
      const secs = L.breakdownSections({ by_stage: { partial: 2 }, by_class: {}, by_category: { prediction_error: 1 } });
      expect(secs.map((s) => s.key)).toEqual(['by_stage', 'by_category']);
    });
    it('KPI tiles show false activations with the interval', () => {
      const k = L.kpis({ hours: 2, km: 80, sequences: 4, events: 3, activated_sequences: 2, hard_braking_without_activation: 1,
        known_negative: { sequences: 4, hours: 2, km: 80, false_activations: 3, per_hour: { rate: 1.5, lo: 0.3, hi: 4.4 }, per_km: { rate: 0.04, lo: 0.008, hi: 0.11 } } });
      expect(k[2].value).toBe('3');
      expect(k[2].kind).toBe('fp');
      expect(k[3].value).toContain('1.50 /h');
      expect(L.kpis(null)).toEqual([]);
    });
  });

  describe('aeb run report tables', () => {
    it('sequence and event rows', () => {
      const rep = report();
      const seqs = L.sequenceRows(rep);
      expect(seqs.map((r) => r.verdict)).toEqual(['FALSE_ACTIVATION', 'PASS']);
      expect(seqs[1].hard).toBe(1);
      const evs = L.eventRows(rep);
      expect(evs.length).toBe(2);
      expect(evs[0].suppressor).toBe('radar_support');
      expect(evs[0].birth).toBe('radar');
    });
    it('eventAtFrame picks the event containing the frame, else the nearest peak', () => {
      const rep = report();
      expect(L.eventAtFrame(rep, 's1', 30).id).toBe('s1:28');
      expect(L.eventAtFrame(rep, 's1', 80).id).toBe('s1:80');
      expect(L.eventAtFrame(rep, 's1', 60).id).toBe('s1:80');
      expect(L.eventAtFrame(rep, 's2', 3)).toBeNull();
      expect(L.eventAtFrame(rep, 's1', null).id).toBe('s1:28');
    });
  });

  describe('aeb judging: missed, not judged, not testable', () => {
    const summary = { sequences: 3, not_testable: 1, missed: { total: 2, by_kind: { gt: 2 }, judged_sequences: 2, judged_s: 26.19, duration_s: 28, not_judged: 1 },
      checks: { true: 4, false: 1, not_judged: 3, late: 2 }, label_speed_unknown: { objects: 1, boxes: 41 } };
    const by = (/** @type {any} */ s) => Object.fromEntries(L.kpis(s).map((/** @type {any} */ k) => [k.label, k]));
    it('missed activations have a tile of their own, red when there are some', () => {
      const k = by(summary);
      expect(k['Missed activations'].value).toBe('2');
      expect(k['Missed activations'].kind).toBe('fp');
      expect(k['Missed activations'].hint).toContain('in the judged 26.1 of 28.0 s');
      expect(k['Right, but late'].value).toBe('2');
      expect(k['Not judged'].value).toBe('4');                    // 3 activations and 1 expected one
      expect(k['Not judged'].hint).toContain('41 label boxes have no speed');
      expect(k['Not testable'].kind).toBe('warn');
    });
    it('nothing to judge with reads "not known", never 0; an old summary has no such tiles', () => {
      const k = by({ ...summary, missed: { total: 0, by_kind: {}, judged_sequences: 0, judged_s: 0, duration_s: 28, not_judged: 0 } });
      expect(k['Missed activations'].value).toBe('not known');
      expect(k['Missed activations'].kind).toBe('neutral');
      expect(by({ sequences: 1 })['Missed activations']).toBe(undefined);
      expect(L.missedText(undefined)).toBe('?');
    });
    it('zero missed is green only when everything was judged', () => {
      const kind = (/** @type {number} */ s) => by({ ...summary, missed: { total: 0, by_kind: {}, judged_sequences: 2, judged_s: s, duration_s: 28, not_judged: 0 } })['Missed activations'].kind;
      expect([kind(28), kind(26.1), kind(0)]).toEqual(['tp', 'neutral', 'neutral']);
      expect(L.missedText({ total: 0, judged_s: 27.99, duration_s: 28 })).toBe('0 in the judged 27.9 of 28.0 s');
      expect(L.missedText({ total: 0, judged_s: 0, duration_s: 28 })).toBe('not known (judged 0.0 of 28.0 s)');
    });
    it('a PASS and zero false activations are green only when everything was tested', () => {
      expect(L.verdictKind('PASS', false)).toBe('neutral');
      expect(L.verdictKind('MISSED', false)).toBe('fp');
      expect(L.kpis({ known_negative: { false_activations: 0, hours: 0.5, untested_s: 0.1 } })[2].kind).toBe('neutral');
      expect(L.kpis({ known_negative: { false_activations: 0, hours: 0, untested_s: 9 } })[2].kind).toBe('neutral');
      expect(L.kpis({ known_negative: { false_activations: 0, hours: 0.5, untested_s: 0 } })[2].kind).toBe('tp');
    });
    it('NOT_TESTABLE is not green', () => {
      expect(L.verdictKind('NOT_TESTABLE')).toBe('warn');
    });
    it('an ignore region is not called a prediction error', () => {
      expect(L.triageInfo('ignore_region').label).toBe('object in an ignore region');
      expect(L.triageInfo('ignore_region').kind).toBe('neutral');
      expect(L.triageInfo('not_judged').kind).toBe('neutral');
    });
    it('the check says how it was compared, and why it could not be', () => {
      expect(L.checkText({ class: 'true', ref_kind: 'gt', offset_s: 0.4, late: true, basis: 'same_time', distance_m: 0.3 })).toBe('true (gt), +0.40 s late, compared at the same moment, 0.3 m apart');
      expect(L.checkText({ class: 'not_judged', offset_s: null, reason: 'no_speed' })).toBe('not judged: the label there has no speed');
      expect(L.checkText({ class: 'false' })).toBe('false');
      expect(L.checkText({ class: 'true', offset_s: -0.8, early: true })).toBe('true, -0.80 s early');
      expect(L.checkText({ class: 'false', note: 'the bus braked, the labels show no reason', reason: 'label_no_activation' })).toBe('false (the bus braked, the labels show no reason): the label there is no reason to brake');
    });
    const rep = () => {
      const r = /** @type {any} */ (report());
      r.schema = L.REPORT_SCHEMA;
      r.summary = summary;
      r.sequences[1].missed_references = [{ kind: 'gt', t0_s: 2.1, t1_s: 4, label: 's2:21', index: 21, class: 'car', track_id: 5, range_m: 28.5, reason: '' }];
      r.sequences[0].not_judged_references = [{ kind: 'gt', t0_s: 1, t1_s: 2, label: 's1:10', index: 10, class: null, track_id: null, range_m: null, reason: 'no track ids' }];
      return r;
    };
    it('the card lists missed first and opens the frame', () => {
      /** @type {any[]} */ const opened = [];
      const el = J.missedCard(rep(), (/** @type {any} */ r) => opened.push([r.seq, r.index, r.missed]));
      const rows = [...el.querySelectorAll('tbody tr')].map((r) => r.textContent);
      expect(rows.length).toBe(2);
      expect(rows[0]).toContain('car, track 5, 28.5 m');
      expect(rows[1]).toContain('no track ids');
      el.querySelector('a').click();
      expect(opened).toEqual([['s2', 21, true]]);
      expect(J.askedNote({ seq: 's2', frame: 21, missed: true }).textContent).toContain('Missed activation');
      expect(J.askedNote({ seq: 's1', frame: 10, missed: false }).textContent).toContain('not judged');
      expect(L.sequenceRows(rep()).map((/** @type {any} */ r) => r.missed)).toEqual([0, 1]);
      expect(L.sequenceRows(rep())[0].missed_text).toBe('not known');
      const part = rep();
      Object.assign(part.sequences[1], { duration_s: 28, tested_s: 26.13, judged_s: 26.13, missed_references: [] });
      const row = L.sequenceRows(part)[1];
      expect([row.tested, row.full, row.missed_text]).toEqual(['tested 26.1 of 28.0 s', false, '0 in the judged 26.1 of 28.0 s']);
    });
    it('without anything to compare the card names the fix; an old report gets a note', () => {
      const r = { ...report(), schema: L.REPORT_SCHEMA, summary: { missed: { total: 0, judged_sequences: 0 } } };
      expect(J.missedCard(r, () => {}).textContent).toContain('Fix: use a run whose labels');
      expect(J.oldRuleNote(r)).toBeNull();
      expect(J.oldRuleNote({ ...r, schema: 'gtdebug.aeb.report/1' }).textContent).toContain('run the report again');
    });
  });

  describe('aeb review marks (session bookmarks)', () => {
    const item = { run: 'r', seq: 's1', event_id: 's1:28', peak_frame: 31, det_id: 3, slot: 40, track_id: 7 };
    it('creates, updates and removes a mark; empty tag and note remove it', () => {
      let bms = L.upsertMark([{ run: 'x', seq: 'y', frame: 1, tab: 'detections', note: 'keep' }], item, { tag: 'prediction_error' }, 't0');
      expect(bms.length).toBe(2);
      const m = L.findMark(bms, 'r', 's1', 's1:28');
      expect(m.tag).toBe('prediction_error');
      expect(m.tab).toBe('aeb');
      expect(m.frame).toBe(31);
      expect(m.track).toBe(7);
      expect(m.created).toBe('t0');
      bms = L.upsertMark(bms, item, { note: 'spray ghost' }, 't1');
      expect(bms.length).toBe(2);
      const m2 = L.findMark(bms, 'r', 's1', 's1:28');
      expect(m2.tag).toBe('prediction_error');
      expect(m2.note).toBe('spray ghost');
      expect(m2.created).toBe('t0');
      bms = L.upsertMark(bms, item, { tag: '', note: '' }, 't2');
      expect(bms.length).toBe(1);
      expect(bms[0].note).toBe('keep');
    });
    it('does not mutate its input and ignores other tabs', () => {
      const src = [{ run: 'r', seq: 's1', event: 's1:28', tab: 'detections', note: 'n' }];
      const out = L.upsertMark(src, item, { note: 'z' }, 't');
      expect(src.length).toBe(1);
      expect(out.length).toBe(2);
      expect(L.findMark(src, 'r', 's1', 's1:28')).toBeNull();
    });
    it('a negative track id is stored as null; queue rows pick their marks up', () => {
      const bms = L.upsertMark([], { ...item, track_id: -1 }, { tag: 'real' }, 't');
      expect(bms[0].track).toBeNull();
      const rows = L.queueRows({ queue: [{ run: 'r', seq: 's1', event_id: 's1:28' }, { run: 'r', seq: 's1', event_id: 's1:80' }] }, bms);
      expect(rows[0].tag).toBe('real');
      expect(rows[1].tag).toBe('');
      expect(rows[0].id === rows[1].id).toBe(false);
    });
  });

  describe('aeb timeline lanes', () => {
    const tl = {
      index: [0, 1, 2, 3, 4, 5, 6, 7], t_s: [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
      stage: ['none', 'fcw', 'partial', 'partial', 'full', 'none', 'none', 'none'],
      events: [{ event_id: 's:2', start_index: 2, end_index: 4, peak_stage: 'full', min_ttc_s: 0.8 }],
      hard_braking: [{ start_index: 5, end_index: 6, min_ax_m_s2: -6 }], bus: [{ t0_s: 0.2, t1_s: 0.3, role: 'aeb_active' }],
    };
    it('one lane per stage plus activation, hard braking and bus roles', () => {
      const rows = L.timelineRows(tl, PAL);
      const by = Object.fromEntries(rows.map((r) => [r.id, r]));
      expect(by.fcw.frames).toEqual([1]);
      expect(by.partial.frames).toEqual([2, 3]);
      expect(by.full.frames).toEqual([4]);
      expect(by.activation.frames).toEqual([2, 3, 4]);
      expect(by.activation.events[0].frame).toBe(2);
      expect(by.hard.frames).toEqual([5, 6]);
      expect(by['bus:aeb_active'].frames).toEqual([2, 3]);
    });
    it('is empty for a missing timeline', () => {
      expect(L.timelineRows(null, PAL)).toEqual([]);
    });
    it('framesBetween is inclusive', () => {
      expect(L.framesBetween(tl, 0.2, 0.4)).toEqual([2, 3, 4]);
    });
  });

  describe('aeb BEV overlay items', () => {
    const ov = {
      corridor: { polygon: [[0, 1], [10, 1], [10, -1], [0, -1]] }, ego_path: [[0, 0], [5, 0], [10, 0]],
      objects: [
        { id: 1, x_m: 20, y_m: 0, yaw_rad: 0, length_m: 4, width_m: 2, is_target: true, relevant: true, ttc_s: 1.1, predicted_path: [[20, 0], [18, 0]], in_corridor: true },
        { id: 2, x_m: 30, y_m: 8, yaw_rad: 0, length_m: 4, width_m: 2, is_target: false, relevant: false, ttc_s: null, predicted_path: [[30, 8], [30, 7]], in_corridor: false },
      ],
    };
    it('draws the corridor closed, the ego path and boxes with predicted paths and TTC text', () => {
      const items = L.overlayItems(ov, PAL);
      const lines = items.filter((i) => i.kind === 'line');
      expect(lines[0].points.length).toBe(5);
      expect(lines[0].points[0]).toEqual(lines[0].points[4]);
      expect(items.filter((i) => i.kind === 'box').length).toBe(2);
      const boxes = items.filter((i) => i.kind === 'box');
      expect(boxes[0].stroke).toBe('E');
      expect(boxes[1].stroke).toBe('D');
      expect(lines.length).toBe(3);                              // corridor, ego path, the target's path (the grey object has none)
      expect(items.filter((i) => i.kind === 'text')[0].text).toBe('TTC 1.10 s');
      expect(L.overlayItems(null, PAL)).toEqual([]);
    });
    it('tooltip lists reasons and gates', () => {
      const tip = L.objectTip({ id: 2, track_id: 4, class: 'car', score: 0.5, x_m: 1, y_m: 2, vx_m_s: 0, vy_m_s: 0, ttc_s: null, reasons: ['not_closing'], relevant: false,
        gates: [{ name: 'motion', mode: 'observe', passed: false }] });
      expect(tip).toContain('track 4');
      expect(tip).toContain('not a target: not_closing');
      expect(tip).toContain('motion [observe] FAIL');
    });
  });

  describe('aeb links and requests', () => {
    it('card links keep only workbench hash routes, in a fixed order', () => {
      const links = L.cardLinks(report().sequences[0].events[0].card.links);
      expect(links.map((l) => l.key)).toEqual(['detections', 'queries', 'aeb']);
      expect(links.every((l) => l.href.startsWith('#/'))).toBe(true);
      expect(L.cardLinks(null)).toEqual([]);
    });
    it('run lists, request bodies and export names', () => {
      expect(L.parseRunList('a, b\nb  c;a')).toEqual(['a', 'b', 'c']);
      expect(L.screenBody({ runs: ['a'], profile: '', expect: 'none', gt: 'auto' })).toEqual({ runs: ['a'], profile: 'default', expect: 'none' });
      expect(L.screenBody({ runs: ['a'], gt: 'off' }).gt).toBe('off');
      expect(L.runOpts({ profile: 'gated', expect: '' })).toEqual({ profile: 'gated' });
      expect(L.exportName('aeb run/../x', 'csv')).toBe('aeb_run_.._x.csv');
    });
    it('gate lines read pass, FAIL and unavailable', () => {
      expect(L.gateLine({ name: 'motion', mode: 'observe', passed: false, value: 2.5, threshold: 1, reason: 'r' })).toBe('motion [observe]: FAIL, value 2.5 vs 1: r');
      expect(L.gateLine({ name: 'doppler', mode: 'observe', passed: null, value: null, threshold: 1, reason: 'no radar' })).toBe('doppler [observe]: unavailable: no radar');
    });
  });

  describe('aeb api client', () => {
    it('builds the routes, encodes ids and surfaces error envelopes', async () => {
      /** @type {string[]} */ const urls = [];
      /** @type {any[]} */ const bodies = [];
      const fake = async (/** @type {string} */ url, /** @type {any} */ init) => {
        urls.push(url);
        bodies.push(init && init.body ? JSON.parse(init.body) : null);
        if (url.includes('/frames/seq%201/9')) return { ok: false, status: 404, statusText: 'Not Found', text: async () => JSON.stringify({ error: { message: 'no frame', code: 'not_found' } }) };
        return { ok: true, status: 200, statusText: 'OK', text: async () => '{"ok":true}' };
      };
      const api = new A.AebApi('http://x/', /** @type {any} */ (fake));
      await api.profiles();
      await api.report('run a', { profile: 'gated', expect: 'none' });
      await api.timeline('r', 's', { profile: 'default' });
      await api.screen({ runs: ['a', 'b'], profile: 'default', expect: 'none' });
      expect(urls[0]).toBe('http://x/api/x/aeb/profiles');
      expect(urls[1]).toBe('http://x/api/x/aeb/runs/run%20a/report?profile=gated&expect=none');
      expect(urls[2]).toBe('http://x/api/x/aeb/runs/r/timeline/s?profile=default');
      expect(urls[3]).toBe('http://x/api/x/aeb/screen');
      expect(bodies[3]).toEqual({ runs: ['a', 'b'], profile: 'default', expect: 'none' });
      let err = null;
      try { await api.frame('r', 'seq 1', 9, { profile: 'default' }); } catch (e) { err = e; }
      expect(/** @type {any} */ (err).code).toBe('not_found');
      expect(/** @type {any} */ (err).message).toBe('no frame');
    });
    it('polls a pending job and repeats the request', async () => {
      let n = 0;
      const fake = async (/** @type {string} */ url) => {
        if (url.endsWith('/api/x/jobs/j1')) return { ok: true, status: 200, statusText: 'OK', text: async () => JSON.stringify({ id: 'j1', state: 'done', progress: { done: 1, total: 1 }, status_url: '/api/x/jobs/j1' }) };
        n++;
        if (n === 1) return { ok: true, status: 202, statusText: 'Accepted', text: async () => JSON.stringify({ status: 'pending', job: { id: 'j1', kind: 'aeb', state: 'running', progress: { done: 0, total: 1 }, status_url: '/api/x/jobs/j1' } }) };
        return { ok: true, status: 200, statusText: 'OK', text: async () => '{"summary":{"events":1}}' };
      };
      const api = new A.AebApi('', /** @type {any} */ (fake));
      const rep = await api.req('GET', 'runs/r/report');
      expect(rep.summary.events).toBe(1);
      expect(n).toBe(2);
    });
  });
}
