// @ts-check
/**
 * Training & Loss tab: pure helpers (ticks, formatting, labels, families, filters, alert order, series
 * selection, equilibrium status, markdown tokenizer), chart scales, and a mount smoke test with a fake API.
 */
import { describe, it, expect } from './runner.js';

/** Minimal analysis payload in the shape of /api/x/training/logs/<name>/analysis. */
export function fixture() {
  const T = 'multiviewbox3d_embd';
  const row = (/** @type {string} */ name, /** @type {number} */ layer, /** @type {string} */ kind, /** @type {number} */ q) => ({
    id: `${T}/${name}`, task: T, name, layer, kind, type: 'classification', c: 1, W: 0.04, W_source: 'profile', c_source: 'SD',
    s_source: 'logged', columns: {}, first: { L: 2, s: 0 },
    tail: { L: 0.6, s: 0.1, q, eff: 0.03, share: 0.25, s_eq: 0.09, implied_fixed_weight: 0.033, share_at_equilibrium: 0.25 },
    at_equilibrium: q > 0.4 && q < 0.625, steps_to_equilibrium: 1000, zero_fraction: 0, nonfinite: 0,
  });
  const rows = [row('d0_loss_cls', 0, 'loss_cls', 0.5), row('d1_loss_cls', 1, 'loss_cls', 0.5),
    row('d0_dn_loss_bbox', 0, 'dn_loss_bbox', 1.7), row('d1_dn_loss_bbox', 1, 'dn_loss_bbox', 0.3)];
  const steps = [0, 100, 200, 300];
  const per = (/** @type {number} */ k) => Object.fromEntries(rows.map((r, i) => [r.id, steps.map((_, j) => k * (i + 1) / (j + 1))]));
  return {
    log: 'fx', summary: { rows: 4, first_step: 0, last_step: 300, tasks: [T], has_log_sigma: true, has_lr: true, has_grad_norm: false, synthetic: true },
    meta: { note: 'fixture' }, profile: { name: 'gt', label: 'GT', refs: [], tasks: {}, trainer: {} },
    sublosses: rows, groups: { loss_cls: [rows[0].id, rows[1].id], dn_loss_bbox: [rows[2].id, rows[3].id] },
    group_tail: { loss_cls: { share_tail: 0.3, share_at_equilibrium: 0.5, n: 2 }, dn_loss_bbox: { share_tail: 0.7, share_at_equilibrium: 0.5, n: 2 } },
    series: { steps, L: per(1), s: per(0.1), s_eq: per(0.1), eff: per(0.01), share: per(0.1), q_smooth: per(0.5),
      group_share: { loss_cls: [0.5, 0.4, 0.3, 0.3], dn_loss_bbox: [0.5, 0.6, 0.7, 0.7] } },
    equilibrium: { target_q: 0.5, band: [0.4, 0.625], at_equilibrium: 2, n: 4, explanation: 'q = L e^{-2s}/c' },
    task_balance: { [T]: { task_weight: 1, W_sum: 0.16, share_tail: 1, share_at_equilibrium: 1, emitted: 4, registered: 27, emitted_w_bar_mass: 0.16 } },
    correlation: { ids: rows.map((r) => r.id), matrix: rows.map((_, i) => rows.map((__, j) => (i === j ? 1 : -0.4))), method: 'Pearson' },
    dynamics: {}, schedule: { available: true, lr_column: 'lr-AdamW', log_interval: 100, epoch_length: 1000, epoch_boundaries: [200],
      peak_lr: 1e-3, peak_step: 100, warmup: { detected: true, estimate: 60, lower_bound: 0, upper_bound: 100, start_factor: 0.1, method: 'fit' },
      warmup_frac_of_epoch: 0.06, expected_warmup_frac: 0.15 },
    clipping: { available: false, clip_val: 1 }, nan: {}, constants_check: [],
    alerts: [
      { id: 'TL-PLATEAU', severity: 'info', title: 'flat', observation: 'o', explanation: 'e', hint: 'h', label: 'observation', refs: [], doc: 'TL-PLATEAU', subjects: [] },
      { id: 'TL-DOMINANT', severity: 'warn', title: 'Family dn_loss_bbox dominates', observation: 'o', explanation: 'e', hint: 'h', label: 'derived', refs: ['DC-T-10'], doc: 'TL-DOMINANT', subjects: [] },
    ],
    notes: [],
  };
}

/** @param {string} base */
export async function register(base) {
  const L = await import(base + 'js/tabs/ext/training_logic.js');
  const C = await import(base + 'js/tabs/ext/training_chart.js');
  const TAB = await import(base + 'js/tabs/ext/training.js');

  describe('training logic', () => {
    it('formats numbers, steps and shares', () => {
      expect(L.fmtNum(0.000123)).toBe('1.23e-4');
      expect(L.fmtNum(0.04054)).toBe('0.0405');
      expect(L.fmtNum(123456)).toBe('1.23e5');
      expect(L.fmtNum(null)).toBe('—');
      expect(L.fmtStep(12500)).toBe('12.5k');
      expect(L.fmtStep(761)).toBe('761');
      expect(L.fmtShare(0.25)).toBe('25.0%');
    });
    it('computes linear and log ticks', () => {
      expect(L.linTicks(0, 1, 4)).toEqual([0, 0.2, 0.4, 0.6, 0.8, 1]);
      expect(L.logTicks(0.01, 10)).toEqual([0.01, 0.1, 1, 10]);
      expect(L.logTicks(1, 9)).toEqual([1, 2, 5]);
      expect(L.extent([[1, null, 3], [-2, NaN]], false)).toEqual([-2, 3]);
      expect(L.extent([[0, 2, 4], [-1]], true)).toEqual([2, 4]);
      expect(L.extent([[null]], true)).toBe(null);
    });
    it('labels sub-losses and families', () => {
      expect(L.subLabel({ name: 'd2_dn_loss_cls' })).toBe('d2 dn_cls');
      expect(L.subLabel({ name: 'd0_loss_bbox' })).toBe('d0 bbox');
      expect(L.subLabel({ name: 'camera_head_0_centerness_loss' })).toBe('cam0 centerness');
      expect(L.subLabel({ name: 'radar_head_z_center_loss' })).toBe('radar z_center');
      expect(L.subLabel({ name: 'mid_semantic_loss', task: 'occupancy' })).toBe('occ mid_semantic');
      const a = fixture();
      expect(L.families(a.sublosses)).toEqual(['loss_cls', 'dn_loss_bbox']);
      expect(L.filterRows(a.sublosses, { family: 'dn_loss_bbox', layer: 'all' }).length).toBe(2);
      expect(L.filterRows(a.sublosses, { family: 'all', layer: '1' }).map((/** @type {any} */ r) => r.name)).toEqual(['d1_loss_cls', 'd1_dn_loss_bbox']);
    });
    it('orders alerts and maps severities', () => {
      const s = L.sortAlerts([{ id: 'B', severity: 'info' }, { id: 'A', severity: 'high' }, { id: 'C', severity: 'warn' }]);
      expect(s.map((x) => x.id)).toEqual(['A', 'C', 'B']);
      expect(L.severityKind('warn')).toBe('warn');
      expect(L.severityKind('high')).toBe('fp');
    });
    it('selects series and equilibrium status', () => {
      const a = fixture();
      const rows = L.filterRows(a.sublosses, { family: 'loss_cls' });
      const ser = L.seriesFor(a, 'L', rows, { suffix: ' L' });
      expect(ser.map((x) => x.name)).toEqual(['d0 cls L', 'd1 cls L']);
      expect(ser[1].values[0]).toBe(2);
      expect(ser[0].color).toBe(L.colorAt(0));
      const fs = L.familyShareSeries(a);
      expect(fs[0].name).toBe('loss_cls (eq 50%)');
      expect(L.eqStatus(a.sublosses[0])).toBe('eq');
      expect(L.eqStatus(a.sublosses[2])).toBe('high');
      expect(L.eqStatus(a.sublosses[3])).toBe('low');
      expect(L.eqStatus({ tail: { q: null } })).toBe('na');
      expect(L.nearestIndex([0, 10, 20, 30], 14)).toBe(1);
      expect(L.nearestIndex([0, 10, 20, 30], 16)).toBe(2);
    });
    it('tokenizes markdown safely', () => {
      const b = L.mdBlocks('#### TL-X: title\nSome `code` and **bold**\ntext.\n\n- item\n| a | b |\n|---|---|\n| 1 | 2 |\n```\nx < y\n```');
      expect(b.map((x) => x.type)).toEqual(['h', 'p', 'li', 'table', 'code']);
      expect(b[0].level).toBe(4);
      expect(b[1].text).toBe('Some `code` and **bold** text.');
      expect(b[3].rows).toEqual([['a', 'b'], ['1', '2']]);
      expect(L.inlineSpans('a `c` **b**').map((s) => s.t)).toEqual(['text', 'code', 'text', 'b']);
      const el = TAB.renderMarkdown('<img src=x onerror=alert(1)> `<b>`');
      expect(el.querySelector('img')).toBe(null);
      expect(el.textContent.includes('<img')).toBe(true);
    });
    it('chart scales map log values monotonically', () => {
      const sc = C.scales({ x: [0, 100], series: [{ name: 'a', values: [0.01, 1] }], log: true }, { left: 0, top: 0, w: 100, h: 100 });
      expect(sc.X(0)).toBe(0);
      expect(sc.X(100)).toBe(100);
      expect(sc.Y(0.01) > sc.Y(0.1)).toBe(true);
      expect(Math.abs((sc.Y(0.01) - sc.Y(0.1)) - (sc.Y(0.1) - sc.Y(1))) < 1e-9).toBe(true);
      expect(sc.ticks).toEqual([0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1]);
    });
  });

  describe('training tab mount (fake API)', () => {
    it('renders alerts, panels and unmounts', async () => {
      const a = fixture();
      /** @type {string[]} */
      const calls = [];
      const client = {
        mode: 'api',
        invalidate() {},
        /** @param {string} path */
        async get(path) {
          calls.push(path);
          if (path.endsWith('/logs')) return { logs: [{ name: 'fx', synthetic: true }] };
          if (path.endsWith('/analysis')) return JSON.parse(JSON.stringify(a));
          if (path.endsWith('/series')) return { steps: [0, 100, 200, 300], series: { 'lr-AdamW': [1e-4, 1e-3, 9e-4, 8e-4], train_total_loss: [3, 2, 1.5, 1.2] } };
          if (path.endsWith('/doc')) return { path: 'docs/research/loss_balancing_study.md', title: 'TL-DOMINANT: x', markdown: '#### TL-DOMINANT: x\ntext' };
          throw new Error('unexpected ' + path);
        },
      };
      const state = {};
      const ctx = /** @type {any} */ ({ client, tabState: () => state });
      const host = document.createElement('div');
      host.style.cssText = 'position:absolute;left:-10000px;top:0;width:1200px;height:800px';
      document.body.appendChild(host);
      const inst = TAB.mount(host, ctx);
      for (let i = 0; i < 40 && !host.textContent?.includes('Equilibrium table'); i++) await new Promise((r) => setTimeout(r, 25));
      const text = host.textContent || '';
      expect(text.includes('Family dn_loss_bbox dominates')).toBe(true);
      expect(text.includes('Equilibrium table')).toBe(true);
      expect(text.includes('LR schedule vs epoch length')).toBe(true);
      expect(host.querySelectorAll('canvas').length >= 6).toBe(true);
      expect(calls.some((c) => c.endsWith('/analysis'))).toBe(true);
      expect(/** @type {any} */ (state).log).toBe('fx');
      inst.unmount();
      host.remove();
    });
    it('explains that the backend is needed in mock mode', async () => {
      const host = document.createElement('div');
      document.body.appendChild(host);
      const inst = TAB.mount(host, /** @type {any} */ ({ client: { mode: 'mock', get: async () => ({}) }, tabState: () => ({}) }));
      for (let i = 0; i < 20 && !host.textContent?.includes('backend'); i++) await new Promise((r) => setTimeout(r, 25));
      expect((host.textContent || '').includes('needs the backend')).toBe(true);
      inst.unmount();
      host.remove();
    });
  });
}
