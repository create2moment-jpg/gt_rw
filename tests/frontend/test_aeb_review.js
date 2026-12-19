// @ts-check
/** AEB review view (js/tabs/ext/aeb_review*.js): filter state and query strings, facet options, sorting, keyboard navigation across the
 *  filtered table, safe clip URLs, verdict shortcuts, chart data and the lazily loaded view. Pure logic; no server. */
import { describe, it, expect } from './runner.js';

const ROW = (/** @type {number} */ i, /** @type {any} */ kw = {}) => ({
  ukey: `run|k|seq:${i}`, night: '2026-01-02', recording: `rec${i}`, run: `run${i}`, t_start_s: 12.34, stage: 'partial', ego_speed_m_s: 13.88, target_class: 'car',
  target_range_m: 21.04, target_rel_speed_m_s: 12.5, ttc_s: 1.234, triage: 'prediction_error', suppressor: 'radar_support', mi_hint: 'MI-02', verdict: '', note: '',
  clip_path: `run${i}/abcd_ev${i}/clip.html`, thumb_path: `run${i}/abcd_ev${i}/thumb.jpg`, link: '#/aeb?run=r&seq=s&frame=3', ...kw });

/** @param {string} base */
export async function register(base) {
  const L = await import(base + 'js/tabs/ext/aeb_review_logic.js');
  const V = await import(base + 'js/tabs/ext/aeb_review.js');
  const T = await import(base + 'js/tabs/ext/aeb.js');

  describe('aeb review: state and query', () => {
    it('the initial state has no filter and sorts by night, newest first', () => {
      const s = L.initialState();
      expect(L.queryString(s)).toBe('sort=night&desc=1');
      expect(L.queryString(s, { paging: true })).toBe('sort=night&desc=1&limit=50&offset=0');
    });
    it('facets are multi-select, joined by comma, and a change goes back to page 0', () => {
      let s = { ...L.initialState(), page: 3 };
      s = L.toggleFacet(s, 'triage', 'prediction_error');
      s = L.toggleFacet(s, 'triage', 'undetermined');
      s = L.toggleFacet(s, 'stage', 'full');
      expect(s.page).toBe(0);
      expect(L.queryString(s)).toBe('triage=prediction_error%2Cundetermined&stage=full&sort=night&desc=1');
      s = L.toggleFacet(s, 'triage', 'prediction_error');
      s = L.toggleFacet(s, 'triage', 'undetermined');
      expect(s.facets.triage).toBe(undefined);
      expect(L.queryString(s)).toBe('stage=full&sort=night&desc=1');
    });
    it('a comma inside a facet value never splits the filter; ranges must be numbers; the search text is encoded', () => {
      const s = { ...L.initialState(), facets: { run: ['a,b', 'c'] }, ranges: { ttc_s__max: '1.5', target_range_m__max: 'abc', ego_speed_m_s__min: '' }, q: 'a&b=c' };
      expect(L.queryString(s)).toBe('run=c&ttc_s__max=1.5&q=a%26b%3Dc&sort=night&desc=1');
    });
    it('paging sets the offset; sorting flips the direction of the same column and resets the page', () => {
      const s = { ...L.initialState(), page: 2 };
      expect(L.queryString(s, { paging: true })).toContain('offset=100');
      const t = L.sortBy(s, 'night');
      expect(t.desc).toBe(false);
      expect(t.page).toBe(0);
      const u = L.sortBy(t, 'target_range_m');
      expect([u.sort, u.desc]).toEqual(['target_range_m', false]);
      expect(L.sortBy(u, '')).toBe(u);
    });
    it('the clip frame is sandboxed for scripts only, never same-origin', () => {
      expect(L.CLIP_SANDBOX).toBe('allow-scripts');
    });
    it('the CSV name follows the filter and stays a safe file name', () => {
      expect(L.exportName(L.initialState())).toBe('aeb_events.csv');
      expect(L.exportName({ ...L.initialState(), facets: { run: ['a/../b c'] } })).toBe('aeb_events_run-a-..-b-c.csv');
    });
  });

  describe('aeb review: facets, rows, navigation', () => {
    it('facet options are ordered as given, the empty verdict is "unreviewed", a selected value that vanished stays', () => {
      const o = L.facetOptions('verdict', [{ value: '', n: 7 }, { value: 'false', n: 2 }], ['false', 'real']);
      expect(o.map((x) => [x.value, x.n, x.on])).toEqual([['unreviewed', 7, false], ['false', 2, true], ['real', 0, true]]);
      expect(L.facetOptions('suppressor', [{ value: null, n: 3 }, { value: 'motion', n: 1 }], []).map((x) => x.value)).toEqual(['motion']);
    });
    it('a row view formats numbers and keeps only safe links', () => {
      const v = L.rowView(ROW(1, { link: 'javascript:alert(1)', target_range_m: null }), 'http://x/');
      expect([v.t, v.ego, v.range, v.ttc]).toEqual(['12.3', '13.9', '-', '1.23']);
      expect(v.link).toBe('');
      expect(v.thumb).toBe('http://x/api/x/aeb_review/clips/run1/abcd_ev1/thumb.jpg');
      expect(L.rowView(ROW(1), '').link).toBe('#/aeb?run=r&seq=s&frame=3');
    });
    it('clip URLs refuse traversal, absolute and drive paths and encode every segment', () => {
      for (const bad of ['../x/clip.html', 'a/../../b', '/etc/passwd', 'C:/x/clip.html', 'a\\b', 'a//b', './a', '', null, undefined]) expect(L.clipUrl('', /** @type {any} */ (bad))).toBe(null);
      expect(L.clipUrl('http://h', 'run 1/ev#1/clip.html')).toBe('http://h/api/x/aeb_review/clips/run%201/ev%231/clip.html');
    });
    it('next / previous step through the filtered keys, stay at the ends, start at an end when nothing is selected', () => {
      const keys = ['a', 'b', 'c'];
      expect(L.stepKey(keys, 'a', 1)).toBe('b');
      expect(L.stepKey(keys, 'c', 1)).toBe('c');
      expect(L.stepKey(keys, 'a', -1)).toBe('a');
      expect(L.stepKey(keys, null, 1)).toBe('a');
      expect(L.stepKey(keys, null, -1)).toBe('c');
      expect(L.stepKey(keys, 'gone', 1)).toBe('a');
      expect(L.stepKey([], 'a', 1)).toBe(null);
    });
    it('a position maps to its page', () => {
      expect([L.pageOf(0), L.pageOf(49), L.pageOf(50), L.pageOf(120)]).toEqual([0, 0, 1, 2]);
    });
    it('verdict shortcuts work only outside a text field', () => {
      expect(L.verdictForKey('r', false)).toBe('real');
      expect(L.verdictForKey('F', false)).toBe('false');
      expect(L.verdictForKey('u', false)).toBe('unsure');
      expect(L.verdictForKey('c', false)).toBe('');
      expect(L.verdictForKey('r', true)).toBe(null);
      expect(L.verdictForKey('x', false)).toBe(null);
      expect(L.verdictKind('false')).toBe('fp');
      expect(L.verdictKind('')).toBe('neutral');
    });
  });

  describe('aeb review: charts', () => {
    it('night bars scale to the largest rate and keep n/a for a night without hours', () => {
      const b = L.nightBars([{ night: 'n1', per_hour: 2, events: 4, hours: 2, confirmed_false: 1, real: 0, open: 3 }, { night: 'n2', per_hour: 1, events: 1, hours: 1, confirmed_false: 0, real: 0, open: 1 },
        { night: 'n3', per_hour: null, events: 0, hours: 0, confirmed_false: 0, real: 0, open: 0 }]);
      expect(b.map((x) => x.share)).toEqual([1, 0.5, 0]);
      expect(b[0].text).toBe('2.00 / h');
      expect(b[2].text).toBe('n/a');
      expect(b[0].title).toContain('1 confirmed false');
      expect(L.nightBars([])).toEqual([]);
    });
    it('the per-night chart names its profile and lets the user pick another one', () => {
      expect(L.nightsPath('')).toBe('nights');
      expect(L.nightsPath('ab cd12')).toBe('nights?profile=ab%20cd12');
      const profiles = [{ key8: 'aaaa1111', name: 'default', recordings: 3 }, { key8: 'bbbb2222', name: 'gated', recordings: 1 }];
      const latest = L.profileChoice(profiles, [{ night: 'n1', profile_key8: 'bbbb2222' }], '');
      expect(latest.used).toBe('bbbb2222');
      expect(latest.label).toBe('gated (bbbb2222)');
      expect(latest.options.map((o) => o.value)).toEqual(['aaaa1111', 'bbbb2222']);
      expect(latest.options[1].label).toBe('gated (bbbb2222), 1 recording');
      expect(L.profileChoice(profiles, [], 'aaaa1111').used).toBe('aaaa1111');
      expect(L.profileChoice(profiles, [], '').used).toBe('aaaa1111');
      expect(L.profileChoice([], [], '').options).toEqual([]);
    });
    it('the stale facet is listed and labelled', () => {
      expect(L.FACET_ORDER).toContain('stale');
      expect(L.FACET_LABELS.stale).toBe('Stale');
    });
    it('cause bars scale to the largest count and are capped', () => {
      const b = L.causeBars(Array.from({ length: 15 }, (_, i) => ({ cause: `c${i}`, n: 15 - i })));
      expect(b.length).toBe(12);
      expect(b[0].share).toBe(1);
      expect(L.causeBars([])).toEqual([]);
    });
  });

  describe('aeb review: the view', () => {
    it('is a lazily loaded module with a mount function; the tab registers a Review view', () => {
      expect(typeof V.mountReview).toBe('function');
      expect(typeof T.mount).toBe('function');
    });
    it('shows the empty state without a store, rows with a sandboxed clip frame, and saves a verdict', async () => {
      /** @type {{method: string, url: string, body: any}[]} */ const calls = [];
      let store = false;
      const rows = [ROW(1), ROW(2)];
      const fake = async (/** @type {string} */ url, /** @type {any} */ init) => {
        const method = (init && init.method) || 'GET';
        calls.push({ method, url, body: init && init.body ? JSON.parse(init.body) : null });
        const ok = (/** @type {any} */ d) => ({ ok: true, status: 200, statusText: 'OK', text: async () => JSON.stringify(d) });
        if (url.includes('/events?')) return ok({ store, total: rows.length, rows: store ? rows : [] });
        if (url.includes('/facets?')) return ok({ store, facets: { stage: [{ value: 'partial', n: 2 }, { value: 'full', n: 1 }] }, causes: [{ cause: 'MI-02', n: 2 }] });
        if (url.includes('/keys?')) return ok({ store, keys: rows.map((r) => r.ukey) });
        if (url.includes('/nights')) return ok({ store, nights: [{ night: '2026-01-02', per_hour: 1.5, events: 2, hours: 1.3, confirmed_false: 0, real: 0, open: 2 }], batches: [] });
        if (url.includes('/clips/')) return { ok: true, status: 200, statusText: 'OK', text: async () => '<p id="c">clip</p>' };
        if (url.endsWith('/verdict')) { const b = JSON.parse(init.body); return ok({ row: { ...rows[0], verdict: b.verdict, reviewed_at: 'now' } }); }
        return { ok: false, status: 404, statusText: 'x', text: async () => '{}' };
      };
      const ctx = /** @type {any} */ ({ client: { base: '' } });
      const prev = window.fetch;
      window.fetch = /** @type {any} */ (fake);
      const host = document.createElement('div');
      document.body.append(host);
      const ts = {};
      try {
        const v = V.mountReview(host, ctx, ts);
        await new Promise((r) => setTimeout(r, 60));
        expect(host.textContent).toContain('No review store yet');
        v.destroy();
        store = true;
        const w = V.mountReview(host, ctx, {});
        await new Promise((r) => setTimeout(r, 60));
        expect(host.querySelectorAll('.aeb-rv-row').length).toBe(2);
        expect(host.querySelectorAll('img.aeb-rv-thumb').length).toBe(2);
        expect(host.textContent).toContain('MI-02');
        /** @type {HTMLElement} */ (host.querySelector('.aeb-rv-row')).click();
        await new Promise((r) => setTimeout(r, 20));
        const frame = /** @type {HTMLIFrameElement} */ (host.querySelector('iframe.aeb-rv-clip'));
        expect(frame.getAttribute('sandbox')).toBe('allow-scripts');
        await new Promise((r) => setTimeout(r, 40));
        expect(frame.getAttribute('srcdoc')).toBe('<p id="c">clip</p>');
        expect(frame.hasAttribute('src')).toBe(false);
        expect(calls.some((c) => c.url.endsWith('/clips/run1/abcd_ev1/clip.html'))).toBe(true);
        const falseBtn = [...host.querySelectorAll('button')].find((b) => (b.textContent || '').startsWith('False'));
        /** @type {HTMLElement} */ (falseBtn).click();
        await new Promise((r) => setTimeout(r, 40));
        const post = calls.find((c) => c.method === 'POST');
        expect(post && post.body).toEqual({ key: 'run|k|seq:1', verdict: 'false' });
        w.destroy();
        expect(host.childNodes.length).toBe(0);
      } finally {
        window.fetch = prev;
        host.remove();
      }
    });
  });
}
