// @ts-check
/** The button "Report" (js/tabs/ext/metrics_report*.js): what is asked with one and with two runs, and the button on a fake backend. */
import { describe, it, expect } from './runner.js';

const wait = (/** @type {number} */ ms) => new Promise((r) => setTimeout(r, ms));
/** @param {() => any} cond */
async function until(cond) {
  for (let i = 0; i < 300; i++) { if (cond()) return; await wait(10); }
  throw new Error(`did not happen: ${cond}`);
}
const SETS = [{ match_set_id: 'm1', run_name: 'one' }, { match_set_id: 'm2', run_name: 'two' }];

/** @param {string} base */
export async function register(base) {
  const L = await import(base + 'js/tabs/ext/metrics_report_logic.js');
  const R = await import(base + 'js/tabs/ext/metrics_report.js');

  describe('report: what is asked', () => {
    it('one run: about it alone; two runs: about B compared with A', () => {
      expect(L.reportRequest({ a: 'm1', b: '' }, 'c')).toEqual({ run: 'm1', baseline: '', sensor_set: '', client: 'c' });
      expect(L.reportRequest({ a: 'm1', b: 'm2', set: '1v5r' }, 'c')).toEqual({ run: 'm2', baseline: 'm1', sensor_set: '1v5r', client: 'c' });
    });
    it('the tooltip and the name say which run', () => {
      expect(L.reportTitle({ a: 'm1', b: '' }, SETS)).toContain('One page about this run');
      expect(L.reportTitle({ a: 'm1', b: 'm2' }, SETS)).toBe('Report of two, compared with one');
      expect([L.reportRun({ a: 'm1', b: '' }, SETS), L.reportRun({ a: 'm1', b: 'm2' }, SETS), L.reportRun({ a: 'x', b: '' }, SETS)]).toEqual(['one', 'two', 'this run']);
    });
  });

  describe('report: the button', () => {
    /** @param {(body: any) => any} answer */
    function button(answer) {
      /** @type {any[]} */ const asked = [];
      const api = { post: async (/** @type {string} */ path, /** @type {any} */ body) => { asked.push([path, body]); return path === 'metrics/cancel' ? {} : answer(body); } };
      const st = { a: 'm1', b: '', set: '' };
      const r = R.createReportButton({ api, st, sets: () => SETS, me: 'tab_r' });
      document.body.append(r.el);
      const press = (/** @type {string} */ t) => /** @type {HTMLElement} */ ([...r.el.querySelectorAll('button')].find((b) => b.textContent === t)).click();
      return { r, st, asked, press, end: () => { r.unmount(); r.el.remove(); } };
    }
    it('gives the page as two links, and another run takes them away', async () => {
      const b = button(() => ({ html: '<!DOCTYPE html><p>page</p>', name: 'report_one.html' }));
      b.press('Report');
      expect(b.r.el.textContent).toContain('Making the report');
      await until(() => b.r.el.querySelector('a'));
      expect(b.asked).toEqual([['metrics/report', { run: 'm1', baseline: '', sensor_set: '', client: 'tab_r' }]]);
      const [open, save] = /** @type {HTMLAnchorElement[]} */ ([...b.r.el.querySelectorAll('a')]);
      expect([open.textContent, open.target, open.rel, save.textContent, save.download]).toEqual(['Open', '_blank', 'noopener', 'Save', 'report_one.html']);
      expect(b.r.el.textContent).toContain('Report of one is ready.');
      expect(await (await fetch(open.href)).text()).toContain('<p>page</p>');
      b.st.b = 'm2';
      b.r.draw();
      expect(b.r.el.querySelector('a')).toBe(null);
      expect(b.r.el.textContent).toBe('Report');
      b.end();
    });
    it('the same page for an AI agent: a Markdown file, and only when the server gives one', async () => {
      const b = button(() => ({ html: '<p>page</p>', markdown: '# one', name: 'report_one.html' }));
      b.press('Report');
      await until(() => b.r.el.querySelector('a[download$=".md"]'));
      const file = /** @type {HTMLAnchorElement} */ (b.r.el.querySelector('a[download$=".md"]'));
      expect([file.download, await (await fetch(file.href)).text()]).toEqual(['report_one.md', '# one']);
      expect(b.r.el.textContent).toContain('Copy for AI agent');
      b.end();
    });
    it('Stop cancels the calculation and an answer that comes later is dropped', async () => {
      /** @type {(v: any) => void} */ let give = () => {};
      const b = button(() => new Promise((ok) => { give = ok; }));
      b.press('Report');
      b.press('Stop');
      expect(b.asked[1]).toEqual(['metrics/cancel', { client: 'tab_r' }]);
      give({ html: 'x', name: 'x.html' });
      await wait(20);
      expect(b.r.el.textContent).toBe('Report');
      b.end();
    });
    it('an error is said in words, with Try again', async () => {
      const b = button(() => { throw Object.assign(new Error('The report took longer than 600 s.'), { code: 'timeout' }); });
      b.press('Report');
      await until(() => (b.r.el.textContent || '').includes('Try again'));
      expect(b.r.el.querySelector('[role=alert]')?.textContent).toContain('longer than 600 s');
      b.end();
    });
  });
}
