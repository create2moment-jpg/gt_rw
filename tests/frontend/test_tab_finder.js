// @ts-check
/** Finding and ordering tabs: the ranking, the orders, the window of the sidebar, and the list in Settings > Layouts. */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const T = await import(base + 'js/tabs/tab_list.js'), F = await import(base + 'js/tabs/tab_finder.js'), L = await import(base + 'js/layouts/layouts_logic.js');
  const TABS = [{ id: 'launcher', label: 'Run Control', section: 'run', title: 'Start commands' }, { id: 'debug_runs', label: 'Debug', section: 'run', title: 'why a run failed' },
    { id: 'scorecard', label: 'Scorecard', section: 'results', title: 'precision and recall' }, { id: 'docs', label: 'Docs', section: 'workbench', title: 'read' }, { id: 'rec', label: 'Data records', section: 'data', title: '' }];
  const ids = (/** @type {any[]} */ x) => x.map((t) => t.id).join();

  describe('tab list', () => {
    it('best fit first: start of the name, a word in it, the inside, the section, the description', () => {
      expect(ids(T.findTabs(TABS, 'rec'))).toBe('rec,scorecard');
      expect(ids(T.findTabs(TABS, 'run'))).toBe('launcher,debug_runs');
      expect(ids(T.findTabs(TABS, 'RECALL'))).toBe('scorecard');
      expect(ids(T.findTabs(TABS, 'pr'))).toBe('');                 // too short for the descriptions
      expect(ids(T.findTabs(TABS, 'run fail'))).toBe('debug_runs');
      expect(ids(T.findTabs(TABS, 'zzz')) + ids(T.findTabs(TABS, ' ')).length).toBe(String(ids(TABS).length));
    });
    it('orders with a second criterion and leaves the input alone', () => {
      const before = ids(TABS);
      expect(ids(T.sortTabs(TABS, 'name'))).toBe('rec,debug_runs,docs,launcher,scorecard');
      expect(ids(T.sortTabs(TABS, 'section')).startsWith('debug_runs,launcher,scorecard')).toBe(true);
      expect(ids(T.sortTabs(TABS, 'shown', (/** @type {string} */ id) => id !== 'rec'))).toBe('debug_runs,docs,launcher,scorecard,rec');
      expect(ids(T.sortTabs(TABS, 'sidebar')) + ids(TABS)).toBe(before + before);
    });
    it('an order for the sidebar keeps hidden tabs hidden', () => {
      expect(L.withTabOrder({ id: 'x', title: 'x', tabs: ['launcher', 'docs'] }, ['docs', 'rec', 'launcher'], ['launcher', 'docs', 'rec']).tabs).toEqual(['docs', 'launcher']);
    });
  });
  describe('tab finder', () => {
    it('opens on all tabs A to Z, moves with the arrows, opens with Enter, says what is not in the sidebar', () => {
      const went = /** @type {string[]} */ ([]);
      const f = F.tabFinder({ tabs: () => TABS, current: () => 'docs', hidden: (/** @type {string} */ id) => id === 'rec', icon: () => 'x', open: (/** @type {string} */ id) => went.push(id) });
      f.open();
      const rows = () => [...f.el.querySelectorAll('.tf-row')], input = /** @type {HTMLInputElement} */ (f.el.querySelector('input'));
      const key = (/** @type {string} */ k) => input.dispatchEvent(new KeyboardEvent('keydown', { key: k, bubbles: true, cancelable: true }));
      expect(rows().length).toBe(5);
      expect((rows()[0].textContent || '').includes('not in the sidebar')).toBe(true);
      expect((rows()[2].textContent || '').includes('open now')).toBe(true);
      key('ArrowUp');
      expect(rows()[4].getAttribute('aria-selected')).toBe('true');
      input.value = 'deb'; input.dispatchEvent(new Event('input'));
      key('Enter');
      expect(went.join()).toBe('debug_runs');
      expect(document.querySelector('.tab-finder')).toBe(null);
      f.open();
      expect(input.value).toBe('');
      input.value = 'zzz'; input.dispatchEvent(new Event('input'));
      key('Enter');
      expect((f.el.textContent || '').includes('No tab for "zzz"') && went.length === 1).toBe(true);
      key('Escape');
      expect(document.querySelector('.tab-finder')).toBe(null);
    });
  });
}
