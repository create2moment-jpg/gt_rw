// @ts-check
/** Regression check tab (js/tabs/ext/negative_effects*.js): pure logic, the API client and the mounted tab with a stubbed backend. */
import { describe, it, expect } from './runner.js';

/** A small report as the backend sends it. */
function doc() {
  const row = (/** @type {any} */ o) => ({ level: 'cell', cls: 2, class: 'pedestrian', range: '0-30', motion: 'moving', sector: 'fc1', n: 240, n_sequences: 6, tp_a: 240, tp_b: 240,
    recall_a: 1, recall_b: 1, delta: 0, ci: [0, 0], status: 'ok', ...o });
  return {
    version: 1, run_a: 'base', run_b: 'var', label: 'x', params: {},
    comparability: { sequences: ['s1', 's2'], frames_common: 80, dropped_share: 0.04, frames_dropped: { a_only: 3, b_only: 0 }, sequences_dropped: { a_only: ['s9'], b_only: [] }, errors: [] },
    params: { score_thr: 0.3, dist_thr: 2 }, velocity: { stored: 100, derived: 20, unknown: 5 },
    verdict: { status: 'fail', worse_rows: 2, reasons: ['1 recall row(s) are worse', '1 control-set GT track(s) lost or detected too late in B'] },
    recall: { intervals: true, level: 0.95, resamples: 1000, min_n: 30, min_sequences: 5, margin: 0.02, rows: [
      row({ range: '30-50', recall_b: 0.2, tp_b: 48, delta: -0.8, ci: [-0.9, -0.7], status: 'review' }),
      row({ class: '<b>car</b>', cls: 0, range: '0-30', delta: 0.01, ci: [0.005, 0.02], status: 'better', recall_b: 0.99 }),
      row({ class: 'cyclist', cls: 3, n: 12, status: 'too_few', ci: [0, 0] }),
      row({ level: 'class', range: 'all', motion: 'all', sector: 'all', status: 'worse', delta: -0.2, ci: [-0.3, -0.1] }),
      row({ level: 'group', class: 'moving pedestrian', range: 'all', motion: 'all', sector: 'all', status: 'worse', delta: -0.3, ci: [-0.4, -0.2] }),
      row({ level: 'overall', class: 'all', range: 'all', motion: 'all', sector: 'all', status: 'ok' }),
    ] },
    changes: { n_new_misses: 3, n_new_hits: 1, listed: 500,
      control: { given: true, sequences: ['s1'], sequences_found: 1, missing: [], errored: [], new_misses: 1, n_tracks: 7, frame_misses: 2, new_hits: 0, min_frames: 3, later_frames: 5, max_range_m: 80,
        tracks: [{ seq: 's1', track: 4, cls: 0, class: 'car', kind: 'lost', frame: 0, a_frames: 40, b_frames: 0, delay_frames: null }] },
      new_misses: [{ seq: 's1', frame: 5.9, cls: 0, class: 'car', range: 30.5, track: 4, gt_id: 3, control: true }, { seq: 's2', frame: 7, cls: 0, class: 'car', range: 40, track: 4, gt_id: 3, control: false }],
      new_hits: [{ seq: 's2', frame: 9, cls: 2, class: 'pedestrian', range: 12, track: 1, gt_id: 0, control: false }] },
    first_detection: { has_tracks: true, n_tracks: 2, n_later: 2,
      summary: [{ scope: 'group', name: 'moving pedestrian', tracks: 2, detected_a: 2, detected_b: 1, lost: 1, gained: 0, later: 2, median_delay_a: 0, median_delay_b: 5, median_delta_frames: 5, median_delta_s: 0.5, median_range_a: 20, median_range_b: 18.5 },
        { scope: 'group', name: 'in-lane vehicle', tracks: 0, detected_a: 0, detected_b: 0, lost: 0, gained: 0, later: 0, median_delay_a: null, median_delay_b: null, median_delta_frames: null, median_delta_s: null, median_range_a: null, median_range_b: null }],
      later: [{ seq: 's1', track: 2, cls: 2, class: 'pedestrian', group: 'moving pedestrian', first_frame: 0, range: 20, n_frames: 40, a: { frame: 0, delay_frames: 0, delay_s: 0, range: 20 }, b: { frame: 5, delay_frames: 5, delay_s: 0.5, range: 20.6 }, later: true, delta_frames: 5, delta_s: 0.5, delta_range: 0.6 },
        { seq: 's2', track: 3, cls: 2, class: 'pedestrian', group: 'other', first_frame: 0, range: 60, n_frames: 40, a: { frame: 1, delay_frames: 1, delay_s: 0.1, range: 60 }, b: null, later: true, delta_frames: null, delta_s: null, delta_range: null }] },
    fp: { frames: 80, rows: [{ class: 'car', fp_a: 4, fp_b: 20, per_frame_a: 0.05, per_frame_b: 0.25, delta: 16, flag: 'more FP' }, { class: 'all', fp_a: 4, fp_b: 4, per_frame_a: 0.05, per_frame_b: 0.05, delta: 0, flag: '' }] },
    notes: ['velocity is the label stored velocity'],
  };
}

/** @param {any} body @param {number} [status] */
function jsonRes(body, status = 200) {
  return { ok: status < 400, status, statusText: 'x', headers: { get: () => 'application/json' }, text: async () => JSON.stringify(body) };
}

/** @param {string} base */
export async function register(base) {
  const L = await import(base + 'js/tabs/ext/negative_effects_logic.js');
  const A = await import(base + 'js/tabs/ext/negative_effects_api.js');
  const tab = await import(base + 'js/tabs/ext/negative_effects.js');
  const R = await import(base + 'js/tabs/registry.js');

  describe('regression check registration', () => {
    it('the tab is registered in Results right after Compare and mounts a function', () => {
      expect(R.TAB_IDS.includes('negative_effects')).toBe(true);
      expect(typeof tab.mount).toBe('function');
      expect(R.tabDef('negative_effects').section).toBe('results');
      const res = R.navSections().find((/** @type {any} */ g) => g.section.id === 'results').tabs.map((/** @type {any} */ t) => t.id);
      expect(res.indexOf('negative_effects')).toBe(res.indexOf('compare') + 1);
    });
  });

  describe('regression check logic', () => {
    it('formats recall differences in signed percentage points', () => {
      expect(L.pp(-0.032)).toBe('−3.2 pp');
      expect(L.pp(0.1)).toBe('+10.0 pp');
      expect(L.pp(0)).toBe('0.0 pp');
      expect(L.pp(null)).toBe('—');
      expect(L.pct(0.5)).toBe('50.0 %');
      expect(L.ciText([-0.9, -0.7])).toBe('−90.0 pp .. −70.0 pp');
      expect(L.ciText(null)).toBe('n/a');
    });
    it('the verdict maps to a headline and a colour kind', () => {
      const v = L.verdictView(doc());
      expect(v.kind).toBe('fp');
      expect(v.headline).toContain('FAIL');
      expect(v.reasons.length).toBe(2);
      expect(L.verdictView({ verdict: { status: 'pass', reasons: [] } }).kind).toBe('tp');
      expect(L.verdictView({ verdict: { status: 'inconclusive', reasons: [] } }).kind).toBe('warn');
    });
    it('recall rows: cells by default, roll-ups, flagged only, search; delta colours follow the status', () => {
      const d = doc();
      expect(L.recallRows(d).length).toBe(3);
      expect(L.recallRows(d, { scope: 'rollups' }).length).toBe(3);
      expect(L.recallRows(d, { scope: 'all' }).length).toBe(6);
      expect(L.recallRows(d, { scope: 'flagged' }).map((/** @type {any} */ r) => r.status)).toEqual(['review', 'better', 'worse', 'worse']);
      expect(L.recallRows(d, { search: '30-50' }).length).toBe(1);
      const worse = L.recallRows(d, { search: '30-50' })[0];
      expect(worse.cls_name).toBe('ne-review');                           // a single cell is under review, it does not fail
      expect(L.recallRows(d, { scope: 'rollups', search: 'moving pedestrian' })[0].cls_name).toBe('ne-neg');
      expect(worse.delta_text).toBe('−80.0 pp');
      expect(L.recallRows(d, { search: 'cyclist' })[0].cls_name).toBe('ne-dim');
      expect(L.recallRows(d, { search: 'car' })[0].cls_name).toBe('ne-pos');
      expect(L.statusCounts(d)).toEqual({ review: 1, better: 1, too_few: 1 });
    });
    it('status badges: too few is a warning and says it is not judged', () => {
      expect(L.statusInfo('too_few').kind).toBe('warn');
      expect(L.statusInfo('worse').kind).toBe('fp');
      expect(L.statusInfo('review').kind).toBe('warn');
      expect(L.statusInfo('zzz').text).toBe('zzz');
    });
    it('comparability lines report common and dropped frames and sequences', () => {
      const lines = L.comparabilityLines(doc());
      expect(lines[0]).toBe('2 common sequences, 80 common frames compared');
      expect(lines[1]).toContain('3 frames only in A');
      expect(lines[1]).toContain('(4 %)');
      expect(lines[2]).toBe('sequences only in A: s9');
    });
    it('new misses list control rows and the frame link floors the frame', () => {
      const rows = L.changeRows(doc(), 'new_misses');
      expect(rows.map((/** @type {any} */ r) => r.where)).toEqual(['control', '']);
      expect(L.framePatch(rows[0])).toEqual({ seq: 's1', frame: 5 });
      expect(L.changeRows({}, 'new_hits')).toEqual([]);
    });
    it('the control line counts GT tracks: fail, partly checked (not a pass), not checked, pass, not given', () => {
      const f = L.controlLine(doc());
      expect(f.kind).toBe('fp');
      expect(f.text).toContain('1 control GT track(s) lost or degraded in B (kept under 50 % of A');
      const d = doc();
      d.changes.control.new_misses = 0;
      expect(L.controlLine(d).kind).toBe('tp');
      expect(L.controlLine(d).text).toContain('PASS: no control GT track lost, degraded or late (7 track(s) in 1 sequence(s) checked; 2 single-frame miss(es)');
      d.changes.control.missing = ['zz'];
      expect(L.controlLine(d).kind).toBe('warn');
      expect(L.controlLine(d).text).toContain('not a pass');
      d.changes.control.errored = ['s3'];
      expect(L.controlLine(d).kind).toBe('fp');
      d.changes.control.errored = [];
      d.changes.control.sequences_found = 0;
      expect(L.controlLine(d).kind).toBe('warn');
      d.changes.control.given = false;
      expect(L.controlLine(d).text).toContain('No control set given');
      const t = L.controlTrackRows(doc());
      expect(t.length).toBe(1);
      expect(t[0].what).toBe('lost: A 40 frames, B none');
      expect(L.controlTrackRows({ changes: { control: { tracks: [{ seq: 's', track: 1, kind: 'degraded', a_frames: 40, b_frames: 1 }] } } })[0].what).toBe('degraded: A 40 frames, B only 1');
    });
    it('the thresholds and the speed sources are shown', () => {
      expect(L.paramsLine(doc())).toBe("Score threshold 0.30, match distance 2 m (the header's values, the same for A and B).");
      expect(L.velocityLine(doc())).toContain('20 derived from track positions and timestamps');
    });
    it('first detection: late rows with the delay in frames and seconds, lost tracks, priority groups first in the summary', () => {
      const late = L.lateRows(doc());
      expect(late[0].delta_text).toBe('+5 fr / +0.50 s');
      expect(late[0].a_text).toBe('0 fr / 0 s @ 20 m');
      expect(late[0].b_text).toBe('5 fr / 0.50 s @ 20.6 m');
      expect(late[1].delta_text).toBe('lost');
      expect(late[1].b_text).toBe('never');
      const sum = L.firstDetectionSummary(doc());
      expect(sum.length).toBe(1);                                          // the empty group is left out
      expect(sum[0].name_text).toBe('★ moving pedestrian');
      expect(sum[0].delta_text).toBe('+5 fr / +0.50 s');
      expect(sum[0].range_text).toBe('20 -> 18.5 m');
    });
    it('false positive rows colour the flag', () => {
      const rows = L.fpRows(doc());
      expect(rows[0].kind).toBe('fp');
      expect(rows[0].delta_text).toBe('+16');
      expect(rows[1].kind).toBe('neutral');
    });
    it('the control text becomes a unique list and is part of the request and its key', () => {
      expect(L.parseControl('s1, s2\ns1;  s3')).toEqual(['s1', 's2', 's3']);
      expect(L.parseControl('')).toEqual([]);
      const body = L.reportBody('a', 'b', { controlText: 's1 s2' });
      expect(body).toEqual({ a: 'a', b: 'b', control: ['s1', 's2'], dist_thr: '', score_thr: '' });
      expect(L.reportBody('a', 'b', {}, { scoreThr: 0.4, distThr: 2.5 })).toEqual({ a: 'a', b: 'b', control: [], dist_thr: 2.5, score_thr: 0.4 });
      expect(L.reportKey('a', 'b', {}, { scoreThr: 0.4, distThr: 2 }) === L.reportKey('a', 'b', {}, { scoreThr: 0.5, distThr: 2 })).toBe(false);
      expect(L.reportKey('a', 'b', {}, { scoreThr: 0.4, distThr: 2 }) === L.reportKey('a', 'b', {}, { scoreThr: 0.4, distThr: 3 })).toBe(false);
      expect(L.reportKey('a', 'b', { controlText: 's1' }) === L.reportKey('a', 'b', { controlText: 's2' })).toBe(false);
      expect(L.reportKey('a', 'b', { controlText: 's1 s2' })).toBe(L.reportKey('a', 'b', { controlText: 's2, s1, s2' }));
    });
    it('the Markdown export names the verdict, the recall rows and the control line', () => {
      const md = L.reportMarkdown(doc());
      expect(md).toContain('# Regression check: var against base');
      expect(md).toContain('FAIL: negative effect found');
      expect(md).toContain('| cell | pedestrian | 30-50 | moving | fc1 | 240 | 100.0 % | 20.0 % | −80.0 pp |');
      expect(md).toContain('FAIL: 1 control GT track(s) lost or degraded in B');
      expect(md).toContain('Score threshold 0.30, match distance 2 m');
      const odd = doc();
      odd.recall.rows[0].class = 'a|b';
      expect(L.reportMarkdown(odd)).toContain('| cell | a\\|b |');
      expect(L.mdCell('x|y\nz')).toBe('x\\|y z');
    });
  });

  describe('regression check api', () => {
    it('builds the query string without empty values', () => {
      expect(A.qs({ a: 'x y', b: '', c: null, d: 0 })).toBe('?a=x+y&d=0');
    });
    it('GETs check with both runs, POSTs the report as JSON and turns an error envelope into an ApiError', async () => {
      /** @type {any[]} */ const calls = [];
      const ok = new A.NegativeEffectsApi('http://h/', async (/** @type {string} */ u, /** @type {any} */ o) => { calls.push([u, o]); return jsonRes({ ok: 1 }); });
      await ok.info();
      await ok.check('r 1', 'r2', { scoreThr: 0.4, distThr: 2 });
      await ok.report({ a: 'x', b: 'y' });
      expect(calls[0][0]).toBe('http://h/api/x/negative_effects');
      expect(calls[1][0]).toBe('http://h/api/x/negative_effects/check?a=r+1&b=r2&score_thr=0.4&dist_thr=2');
      expect(calls[2][0]).toBe('http://h/api/x/negative_effects/report');
      expect(calls[2][1].method).toBe('POST');
      expect(calls[2][1].body).toBe('{"a":"x","b":"y"}');
      const bad = new A.NegativeEffectsApi('', async () => jsonRes({ error: { code: 'bad_request', message: 'the runs share no sequence' } }, 400));
      let err = null;
      try { await bad.check('a', 'b', {}); } catch (e) { err = e; }
      expect(/** @type {any} */ (err).message).toBe('the runs share no sequence');
      expect(/** @type {any} */ (err).code).toBe('bad_request');
    });
  });

  describe('regression check tab', () => {
    /** @param {any} state @param {(u: string) => any} responder @param {(root: HTMLElement) => Promise<void>} body */
    async function withTab(state, responder, body) {
      const orig = globalThis.fetch;
      globalThis.fetch = /** @type {any} */ (async (/** @type {string} */ u) => responder(u));
      const root = document.createElement('div');
      document.body.append(root);
      /** @type {any} */
      const ctx = { client: { base: '' }, tabState: (/** @type {string} */ _id) => ctx._ts || (ctx._ts = {}), navigate(/** @type {string} */ t, /** @type {any} */ p) { ctx.nav = [t, p]; },
        store: { getState: () => state, subscribe: () => () => {} } };
      try {
        const inst = tab.mount(root, ctx);
        await body(root);
        inst.unmount();
        expect(root.childNodes.length).toBe(0);
        return ctx;
      } finally {
        globalThis.fetch = orig;
        root.remove();
      }
    }
    const wait = async (/** @type {() => boolean} */ cond) => { for (let k = 0; k < 60 && !cond(); k++) await new Promise((r) => setTimeout(r, 40)); };

    it('shows the comparability check, then the verdict, tables and notes as text after "Run check"', async () => {
      await withTab({ run: 'base', runB: 'var' }, (u) => {
        if (u.endsWith('/negative_effects')) return jsonRes({ enabled: true });
        if (u.includes('/check')) return jsonRes({ sequences: ['s1', 's2'], frames_common: 80 });
        if (u.includes('/report')) return jsonRes(doc());
        return jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      }, async (root) => {
        await wait(() => (root.textContent || '').includes('Press "Run check"'));
        expect(root.textContent).toContain('2 common sequences, 80 common frames');
        const btn = /** @type {HTMLButtonElement} */ (Array.from(root.querySelectorAll('button')).find((b) => b.textContent === 'Run check'));
        btn.click();
        await wait(() => !!root.querySelector('.ne-verdict'));
        const text = root.textContent || '';
        expect(text).toContain('FAIL: negative effect found');
        expect(text).toContain('1 control-set GT track(s) lost or detected too late');
        expect(text).toContain('Score threshold 0.30');
        expect(text).toContain('Recall per class x range');
        expect(text).toContain('New misses');
        expect(text).toContain('False positives per class');
        expect(root.querySelector('script')).toBeNull();
      });
    });

    it('a failed report keeps "Run check" enabled and sends the header thresholds', async () => {
      /** @type {string[]} */ const urls = [];
      /** @type {any[]} */ const bodies = [];
      let fail = true;
      const orig = globalThis.fetch;
      globalThis.fetch = /** @type {any} */ (async (/** @type {string} */ u, /** @type {any} */ o) => {
        urls.push(u);
        if (u.endsWith('/negative_effects')) return jsonRes({ enabled: true });
        if (u.includes('/check')) return jsonRes({ sequences: ['s1'], frames_common: 40 });
        bodies.push(JSON.parse(o.body));
        return fail ? jsonRes({ error: { code: 'internal', message: 'boom' } }, 500) : jsonRes(doc());
      });
      const root = document.createElement('div');
      document.body.append(root);
      const ctx = { client: { base: '' }, tabState: () => ({}), navigate() {},
        store: { getState: () => ({ run: 'base', runB: 'var', filters: { scoreThr: 0.4, distThr: 2.5 } }), subscribe: () => () => {} } };
      try {
        const inst = tab.mount(root, /** @type {any} */ (ctx));
        await wait(() => (root.textContent || '').includes('Press "Run check"'));
        expect(urls.some((u) => u.includes('score_thr=0.4') && u.includes('dist_thr=2.5'))).toBe(true);
        const find = () => /** @type {HTMLButtonElement} */ (Array.from(root.querySelectorAll('button')).find((b) => b.textContent === 'Run check'));
        find().click();
        await wait(() => (root.textContent || '').includes('boom'));
        expect(root.textContent).toContain('boom');
        expect(find().disabled).toBe(false);
        expect(bodies[0].score_thr).toBe(0.4);
        expect(bodies[0].dist_thr).toBe(2.5);
        fail = false;
        find().click();
        await wait(() => !!root.querySelector('.ne-verdict'));
        expect(!!root.querySelector('.ne-verdict')).toBe(true);
        inst.unmount();
      } finally {
        globalThis.fetch = orig;
        root.remove();
      }
    });

    it('shows the refusal message of incomparable runs and offers no run button action', async () => {
      await withTab({ run: 'base', runB: 'var' }, (u) => {
        if (u.endsWith('/negative_effects')) return jsonRes({ enabled: true });
        return jsonRes({ error: { code: 'bad_request', message: 'the runs share no sequence with common frames' } }, 400);
      }, async (root) => {
        await wait(() => (root.textContent || '').includes('share no sequence'));
        expect(root.textContent).toContain('the runs share no sequence with common frames');
        const btn = /** @type {HTMLButtonElement} */ (Array.from(root.querySelectorAll('button')).find((b) => b.textContent === 'Run check'));
        expect(btn.disabled).toBe(true);
      });
    });

    it('says so when the feature is switched off, and asks for two runs when one is missing', async () => {
      await withTab({ run: 'base', runB: 'var' }, () => jsonRes({ enabled: false }), async (root) => {
        await wait(() => (root.textContent || '').includes('switched off'));
        expect(root.textContent).toContain('negative_effects.enabled');
      });
      await withTab({ run: 'base', runB: null }, () => jsonRes({ enabled: true }), async (root) => {
        await wait(() => (root.textContent || '').includes('Choose two runs'));
        expect(root.textContent).toContain('Choose two runs');
      });
    });
  });
}
