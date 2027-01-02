// @ts-check
/** The cases behind a value of the page "Scenarios": the list at the left, the way of the object from above at the right, and the way into the player. */
import { h, clear, isAbortError } from '../../core/util.js';
import { loading, segmented } from '../../components/ui.js';
import { createPathView } from './label_path_view.js';
import { injectLabelReviewStyles } from './label_review_style.js';
import { LETTERS } from './metrics_many_logic.js';
import { refusal } from './metrics_logic.js';
import { who } from './scenarios_chart.js';
import { bandText, casePath, caseText } from './scenarios_logic.js';

/** @typedef {{run: number, band: number | null}} Asked */

/**
 * @param {{ask: (c: Asked, signal: AbortSignal) => Promise<any>, play: (e: any, run: number) => Promise<unknown>, closed: () => void, cancel: () => void}} o ask: the answer with `cases`; play: open an episode in the player; cancel: nobody waits for the answer any more
 * @returns {{el: HTMLElement, asked: () => Asked | null, show: (c: Asked, doc: any, models: import('./scenarios_chart.js').Model[]) => Promise<void>, close: () => void, destroy: () => void}}
 */
export function createCases(o) {
  injectLabelReviewStyles();
  const el = h('section', { class: 'ov-card', 'aria-label': 'Cases', hidden: true }), path = createPathView();
  path.el.hidden = false;
  /** @type {Asked | null} */ let now = null;
  /** @type {AbortController | null} */ let ctl = null;
  let at = 0, near = false;

  function close() { if (ctl) { ctl.abort(); o.cancel(); } ctl = null; now = null; el.hidden = true; clear(el); path.show(null); }

  /** @param {Asked} c @param {any} doc the answer on screen @param {import('./scenarios_chart.js').Model[]} models */
  async function show(c, doc, models) {
    if (ctl) ctl.abort();
    const mine = (ctl = new AbortController());
    now = c;
    at = 0;
    el.hidden = false;
    const head = () => h('div', { class: 'sc-title' }, h('h3', null, `Cases, ${c.band === null ? 'the whole situation' : bandText(doc.bands[c.band], doc.split)}`), who(models[c.run], c.run), h('span', { style: 'flex:1' }),
      h('button', { type: 'button', class: 'btn btn-sm', onclick: () => { close(); o.closed(); } }, 'Close'));
    clear(el).append(head(), loading('Looking for the cases …'));
    el.scrollIntoView({ block: 'nearest' });
    try {
      const got = (await o.ask(c, mine.signal)).cases, list = (got && got.episodes) || [];
      if (mine.signal.aborted) return;
      ctl = null;
      if (list.length) draw(list);
      else clear(el).append(head(), h('p', { class: 'sc-dim' }, 'No case to list: no object is there for 3 judged frames or more.'));
    } catch (err) {
      if (mine.signal.aborted || isAbortError(err)) return;
      clear(el).append(head(), h('p', { role: 'alert' }, refusal(/** @type {any} */ (err), '').message), h('button', { type: 'button', class: 'btn', style: 'margin-top:8px', onclick: () => { void show(c, doc, models); } }, 'Try again'));
    }

    /** @param {any[]} list */
    function draw(list) {
      const items = list.map((e, i) => { const t = caseText(e); return h('button', { type: 'button', title: e.recording_key, onclick: () => pick(i) }, h('b', null, `${i + 1}. ${t.what}`), h('small', null, t.text)); });
      const bar = h('div', { class: 'sc-bar' });
      const go = /** @type {HTMLButtonElement} */ (h('button', { type: 'button', class: 'btn btn-primary', title: 'At the frame where the longest hole begins, or the largest error', onclick: async () => { go.disabled = true; try { await o.play(list[at], c.run); } finally { go.disabled = false; } } }, '▶ Open in the player'));
      const draws = () => {
        path.show(casePath(list[at], c.run, (run) => models[run].slot, near));
        clear(bar).append(segmented([{ value: 'whole', label: 'Whole way' }, { value: 'near', label: 'Where it fails' }], near ? 'near' : 'whole', (v) => { near = v === 'near'; draws(); /** @type {HTMLElement | null} */ (bar.querySelector('[aria-checked=true]'))?.focus(); }, 'Part of the way'), h('span', { class: 'spacer' }), go);
      };
      const pick = (/** @type {number} */ i) => { at = i; items.forEach((b, n) => b.setAttribute('aria-current', String(n === i))); draws(); };
      const letters = models.map((_, n) => LETTERS[n]);
      clear(el).append(head(), h('p', { class: 'sc-dim' }, `${list.length} ${list.length === 1 ? 'object' : 'objects'}, at most two per recording: the longest hole first, then the largest distance. The order is the same for every measure.`),
        h('div', { class: 'sc-cases' }, h('ul', { class: 'sc-list' }, items.map((b) => h('li', null, b))), h('div', { class: 'sc-show' }, bar, path.el,
          h('div', { class: 'sc-legend' }, models.map((m, n) => who(m, n))), h('p', { class: 'sc-dim' }, `Broad line: the label, driving to the right at first. Coloured dots: the boxes of ${letters.length > 1 ? `${letters.slice(0, -1).join(', ')} and ${letters[letters.length - 1]}` : letters[0]} with their heading. Dashed ring: not seen by this model.`))));
      pick(0);
      el.scrollIntoView({ block: 'nearest', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' });
    }
  }
  return { el, asked: () => now, show, close, destroy() { close(); path.destroy(); } };
}
