// @ts-check
/** Result layers picker: sequence filters, model rows per sequence, the remembered selection, metadata differences, and the page (keyboard, compare). */
import { describe, it, expect } from './runner.js';

/** @param {string} id @param {string} name @param {Record<string, any>} [meta] @param {Record<string, any>} [more] */
const model = (id, name, meta = {}, more = {}) => ({ id, run_id: `r${id}`, model_key: `k${id}`, name, role: '', slot: 0, line: 'solid', state: 'ready', note: null, n_recordings: 2, distances: [2],
  release_limit: 0.5, release_limit_per_class: false, meta: { model_family: null, config_name: null, checkpoint_sha256: null, change_note: null, created_utc: null, source_kind: null,
    lowest_score: null, max_boxes: null, sensors: null, training_step: null, training_data: null, ...meta }, ...more });
/** Sequences: s1 has A B C, s2 has A B, s3 has A, s4 has none. B is imported twice? no: D is not matched. */
const CAT = {
  models: [model('A', 'Model A', { config_name: 'cfg1', checkpoint_sha256: 'aaaa' }, { slot: 0 }), model('B', 'Model B', { config_name: 'cfg1', checkpoint_sha256: 'bbbb' }, { slot: 1 }),
    model('C', 'Model C', {}, { slot: 2 }), model('D', 'Model D', {}, { state: 'not_matched', note: 'not matched yet', slot: 3 })],
  recordings: [
    { recording_key: 'seq-3-only-a', frames: 10, labelled: true, layers: { A: 10 } },
    { recording_key: 'seq-1-all', frames: 10, labelled: true, layers: { A: 10, B: 8, C: 10 } },
    { recording_key: 'seq-2-ab', frames: 12, labelled: false, layers: { A: 12, B: 12 } },
    { recording_key: 'seq-4-none', frames: 5, labelled: true, layers: {} },
  ],
};

/** @param {string} base */
export async function register(base) {
  const P = await import(base + 'js/tabs/ext/result_layers_picker.js');

  describe('result layers picker: sequences', () => {
    it('most models first, then by key', () => {
      expect(P.sequenceRows(CAT).map((s) => [s.rec.recording_key, s.n])).toEqual([['seq-1-all', 3], ['seq-2-ab', 2], ['seq-3-only-a', 1], ['seq-4-none', 0]]);
    });
    it('search by part of the key, any case', () => {
      expect(P.sequenceRows(CAT, { query: 'SEQ-2' }).map((s) => s.rec.recording_key)).toEqual(['seq-2-ab']);
      expect(P.sequenceRows(CAT, { query: '  ' }).length).toBe(4);
    });
    it('computed by at least 2 models', () => {
      expect(P.sequenceRows(CAT, { minModels: 2 }).map((s) => s.rec.recording_key)).toEqual(['seq-1-all', 'seq-2-ab']);
    });
    it('reverse filter: only sequences all ticked models have', () => {
      expect(P.sequenceRows(CAT, { mustHave: ['A', 'B'] }).map((s) => s.rec.recording_key)).toEqual(['seq-1-all', 'seq-2-ab']);
      expect(P.sequenceRows(CAT, { mustHave: ['B', 'C'] }).map((s) => s.rec.recording_key)).toEqual(['seq-1-all']);
      expect(P.sequenceRows(CAT, { mustHave: ['C', 'D'] })).toEqual([]);          // D is not matched: no sequence
      expect(P.sequenceRows(CAT, { mustHave: [] }).length).toBe(4);
    });
    it('texts', () => {
      expect(P.shortKey('0123456789abcdef0123456789')).toBe('01234567…6789');
      expect(P.shortKey('short')).toBe('short');
      const s = P.sequenceRows(CAT)[1];
      expect(P.sequenceText(s, 3)).toBe('2 of 3 models · 12 frames · no labels');
    });
  });

  describe('result layers picker: models of a sequence and the selection', () => {
    it('models that computed it first, then absent, then not matched', () => {
      const rows = P.modelRows(CAT, 'seq-2-ab', new Set(['A']));
      expect(rows.map((r) => [r.model.id, r.here, r.evaluated, r.selected])).toEqual([['A', 'here', 12, true], ['B', 'here', 12, false], ['C', 'absent', 0, false], ['D', 'unmatched', 0, false]]);
      expect(P.hereText(rows[0])).toBe('12 of 12 frames');
      expect(P.hereText(rows[2])).toBe('not computed for this sequence');
      expect(P.hereText(rows[3])).toBe('not matched yet');
    });
    it('an unknown sequence: no model has it', () => {
      expect(P.modelRows(CAT, 'nope', new Set()).map((r) => r.here)).toEqual(['absent', 'absent', 'absent', 'unmatched']);
    });
    it('compare choice: the ticked models that have the sequence, and which are missing', () => {
      const sel = new Set(['A', 'B', 'C']);
      expect(P.compareChoice(CAT, 'seq-1-all', sel)).toEqual({ ids: ['A', 'B', 'C'], missing: [], ready: true });
      const c = P.compareChoice(CAT, 'seq-2-ab', sel);
      expect(c.ids).toEqual(['A', 'B']);
      expect(c.missing.map((m) => m.name)).toEqual(['Model C']);
      expect(c.ready).toBe(true);
      const few = P.compareChoice(CAT, 'seq-3-only-a', sel);                      // the selection stays, but only one model is there
      expect(few.ids).toEqual(['A']);
      expect(few.ready).toBe(false);
      expect(P.compareChoice(CAT, 'seq-1-all', new Set()).ready).toBe(false);
    });
    it('a selection forgets models that are gone or not matched', () => {
      expect([...P.keepKnown(CAT, ['A', 'D', 'Z'])]).toEqual(['A']);
    });
  });

  describe('result layers picker: metadata', () => {
    it('missing is "not recorded", numbers are trimmed', () => {
      const m = CAT.models[2];
      expect(P.metaText(m, 'config_name')).toBe('not recorded');
      expect(P.metaText(model('X', 'X', { lowest_score: 0.1 + 0.2 }), 'lowest_score')).toBe('0.3');
      expect(P.metaText(model('X', 'X', { change_note: '' }), 'change_note')).toBe('not recorded');
    });
    it('differences between the chosen models', () => {
      const [a, b, c] = CAT.models;
      expect([...P.metaDiff([a, b])]).toEqual(['checkpoint_sha256']);            // same config, other checkpoint
      expect([...P.metaDiff([a, c])].sort()).toEqual(['checkpoint_sha256', 'config_name']);   // a value against "not recorded" differs
      expect([...P.metaDiff([c, c])]).toEqual([]);                                // not recorded in all: no difference
      expect([...P.metaDiff([a])]).toEqual([]);
    });
    it('the score limit line says when some classes have another limit', () => {
      expect(P.limitText(CAT.models[0])).toBe('Release score 0.5');
      expect(P.limitText(model('X', 'X', {}, { release_limit_per_class: true }))).toBe('Release score 0.5 (other limits for some classes)');
      expect(P.limitText(model('X', 'X', {}, { release_limit: null }))).toBe('Release score: not known');
    });
  });

  describe('result layers picker: the page', () => {
    /** @param {any} doc @param {number} [status] */
    const fetchOf = (doc, status = 200) => /** @type {any} */ (async () => ({ ok: status < 400, status, statusText: 'x', text: async () => JSON.stringify(doc) }));
    const settle = () => new Promise((r) => setTimeout(r, 20));

    it('loads the list, starts at the current sequence, remembers ticks across sequences, compares', async () => {
      const host = document.createElement('div');
      document.body.appendChild(host);
      /** @type {any[]} */ const calls = [];
      const p = P.mountPicker(host, { current: 'seq-2-ab', selected: ['A', 'C'], onCompare: (/** @type {string} */ k, /** @type {string[]} */ ids) => calls.push([k, ids]), fetchImpl: fetchOf(CAT) });
      await settle();
      expect(host.querySelector('[aria-selected="true"]')?.getAttribute('title')).toBe('seq-2-ab');
      expect(host.textContent).toContain('Missing here: Model C.');
      /** @type {HTMLButtonElement} */ const go = /** @type {any} */ ([...host.querySelectorAll('button')].find((b) => b.textContent === 'Compare selected'));
      expect(go.disabled).toBe(true);                                             // only A of the ticked models is on this sequence
      /** @type {HTMLInputElement} */ const cb = /** @type {any} */ (host.querySelector('#rlp-B'));
      cb.click();
      expect(p.selection().sort()).toEqual(['A', 'B', 'C']);
      p.setCurrent('seq-1-all');
      expect((host.textContent || '').includes('Missing here')).toBe(false);
      /** @type {HTMLButtonElement} */ const go2 = /** @type {any} */ ([...host.querySelectorAll('button')].find((b) => b.textContent === 'Compare selected'));
      expect(go2.disabled).toBe(false);
      go2.click();
      expect(calls).toEqual([['seq-1-all', ['A', 'B', 'C']]]);
      p.destroy();
      host.remove();
    });
    it('the not matched model is listed and cannot be ticked; the search narrows the list', async () => {
      const host = document.createElement('div');
      document.body.appendChild(host);
      const p = P.mountPicker(host, { current: 'seq-1-all', onCompare: () => {}, fetchImpl: fetchOf(CAT) });
      await settle();
      expect(host.textContent).toContain('not matched yet');
      expect(/** @type {HTMLInputElement} */ (host.querySelector('#rlp-D')).disabled).toBe(true);
      const q = /** @type {HTMLInputElement} */ (host.querySelector('input[type=search]'));
      q.value = 'only-a';
      q.dispatchEvent(new Event('input'));
      expect(host.querySelectorAll('.rlp-seq').length).toBe(1);
      p.destroy();
      host.remove();
    });
    it('the differing metadata is marked, and arrow keys move between sequences', async () => {
      const host = document.createElement('div');
      document.body.appendChild(host);
      const p = P.mountPicker(host, { current: 'seq-1-all', selected: ['A', 'B'], onCompare: () => {}, fetchImpl: fetchOf(CAT) });
      await settle();
      expect(host.querySelectorAll('.rlp-meta .diff').length).toBe(2);           // the checkpoint line of A and of B
      expect(host.textContent).toContain('Differs between the chosen models: checkpoint');
      const first = /** @type {HTMLElement} */ (host.querySelector('.rlp-seq'));
      first.focus();
      first.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown', bubbles: true }));
      expect(document.activeElement?.getAttribute('data-key')).toBe('seq-2-ab');
      p.destroy();
      host.remove();
    });
    it('a failed request shows the reason, an empty store says what to do', async () => {
      const host = document.createElement('div');
      document.body.appendChild(host);
      const bad = /** @type {any} */ (async () => ({ ok: false, status: 404, statusText: 'x', text: async () => JSON.stringify({ error: { message: 'store folder not set' } }) }));
      const p = P.mountPicker(host, { onCompare: () => {}, fetchImpl: bad });
      await settle();
      expect(host.textContent).toContain('store folder not set');
      p.destroy();
      const q = P.mountPicker(host, { onCompare: () => {}, fetchImpl: fetchOf({ models: [], recordings: [] }) });
      await settle();
      expect(host.textContent).toContain('No model results in the store yet');
      q.destroy();
      host.remove();
    });
  });
}
