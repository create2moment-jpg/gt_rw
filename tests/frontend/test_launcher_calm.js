// @ts-check
/** Run Control, calm form (js/tabs/ext/launcher_calm_logic.js): the command that opens first, what stays in sight, what a closed part says. */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const C = await import(base + 'js/tabs/ext/launcher_calm_logic.js');
  const P = (/** @type {any} */ o) => ({ label: o.name, kind: 'text', required: false, help: '', choices: [], advanced: false, default: '', ...o });
  const cmd = (/** @type {string} */ id, /** @type {any} */ o = {}) => ({ id, title: id, group: 'G', params: [], ...o });
  const ids = (/** @type {any[]} */ l) => l.map((x) => x.id || x.name).join();

  describe('launcher.calm', () => {
    it('last started first, then the suggested ones; hidden commands never', () => {
      const list = [cmd('dry_run'), cmd('sensors_local', { last_at: 5 }), cmd('eval_capture'), cmd('mirror', { last_at: 9 }), cmd('old', { last_at: 99, hidden: true })];
      const t = C.topCommands(list);
      expect(t.label).toBe('Recently used');
      expect(ids(t.commands)).toBe('mirror,sensors_local,eval_capture');
      expect(C.firstCommand(list)).toBe('mirror');
    });
    it('without a history: suggested; with neither: the first one', () => {
      expect(C.topCommands([cmd('a'), cmd('eval_capture')]).label).toBe('Suggested');
      expect(C.firstCommand([cmd('a'), cmd('eval_capture')])).toBe('eval_capture');
      expect(C.firstCommand([cmd('a'), cmd('b')])).toBe('a');
      expect(C.firstCommand([])).toBe('');
    });
    it('a long form keeps what the run is about; a required field is never folded; a short form folds nothing', () => {
      const ps = [P({ name: 'CFG', kind: 'config' }), P({ name: 'CK', kind: 'file' }), P({ name: 'SRC', kind: 'choice', role: 'source' }), P({ name: 'SPLIT', kind: 'split' }),
        P({ name: 'EVAL_FRAMES', kind: 'int' }), P({ name: 'SHA', kind: 'sha' }), P({ name: 'LEVEL', kind: 'choice' }), P({ name: 'NOTE', required: true })];
      const s = C.splitFields(ps);
      expect(ids(s.main)).toBe('CFG,CK,SRC,SPLIT,EVAL_FRAMES,NOTE');
      expect(ids(s.options)).toBe('SHA,LEVEL');
      expect(C.splitFields(ps.slice(0, 7)).options.length).toBe(0);
    });
    it('a closed part names only what differs from the default; compute names everything', () => {
      const ps = [P({ name: 'A', label: 'Keep points', kind: 'bool', default: '0' }), P({ name: 'B', label: 'Level', kind: 'choice', choices: ['x', 'y'], labels: ['Ex', 'Why'], default: 'x' }),
        P({ name: 'D', label: 'Python', kind: 'python' })];
      const c = cmd('c', { params: ps });
      expect(C.foldSummary(c, ps, { A: '', B: 'x', D: '' })).toBe('');
      expect(C.foldSummary(c, ps, { A: '1', B: 'y', D: '/env/bin/python' })).toBe('Keep points: on · Level: Why · Python: python');
      expect(C.foldSummary(c, ps, { A: '1', B: 'y', D: '/e/py' }, { max: 1 })).toBe('Keep points: on · 2 more');
      expect(C.foldSummary(c, ps.slice(0, 2), { A: '0', B: 'x' }, { all: true })).toBe('Keep points: off · Level: Ex');
    });
  });
}
