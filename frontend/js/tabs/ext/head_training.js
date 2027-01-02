// @ts-check
/**
 * Page "Head in training": what the detection head did while it was trained, with a second training beside it.
 * Data: /api/x/headstats (written by the training recorder and its ledger). Five sections, one question each; what the
 * pictures draw: head_training_logic.js; the ledger part: head_training_ledger.js and its _logic.js; the closer looks
 * (class and distance, sensors, time, pair): head_training_slices.js and its _logic.js; unseen recordings: _heldout.js.
 * Feature page: features/training_recorder.md.
 */
import { h, clear } from '../../core/util.js';
import { card, empty, asyncRegion, selectEl } from '../../components/ui.js';
import { openCommand } from './open_command.js';
import { createStepChart } from './training_chart.js';
import { colorAt } from './training_logic.js';
import { pictures, overlay, signs } from './head_training_logic.js';
import { LEDGER_CSS, startLine, startCheck, seenBody, learnBody, differenceBody } from './head_training_ledger.js';
import { trustSentence, seenSentence, learnSentence, headSentence, differenceSentence } from './head_training_ledger_logic.js';
import { SLICES_CSS, slicesCard, seenExtras, timeExamples, pairBody } from './head_training_slices.js';
import { pairSentence } from './head_training_slices_logic.js';
import { heldoutCard } from './head_training_heldout.js';

/** @typedef {import('../registry.js').AppContext} AppContext */

const API = '/api/x/headstats/runs';
/** The pictures that answer "does it learn"; all others show how the head works. */
const LEARNS = ['found', 'loss', 'error', 'score', 'lr'];
const SECTIONS = ['Can I trust this run?', 'What did it see?', 'Does it learn, and from whom?', 'How does the head work?', 'Is a difference real?'];
const CSS = `
.ht { display: flex; flex-direction: column; gap: 12px; padding: 12px 14px 28px; }
.ht p { margin: 0; } .ht-dim { color: var(--text-dim); font-size: var(--fs-sm); line-height: 1.5; max-width: 100ch; }
.ht-bar { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 14px; } .ht-bar label { display: inline-flex; align-items: center; gap: 6px; color: var(--text-dim); font-size: var(--fs-sm); min-width: 0; }
.ht-bar .select { max-width: min(320px, 70vw); }
.ht-signs { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 8px; font-size: var(--fs-sm); line-height: 1.5; }
.ht-signs li { border-left: 3px solid var(--warn); padding-left: 9px; } .ht-signs li.bad { border-left-color: var(--err); } .ht-signs li.good { border-left-color: var(--ok); }
.ht-signs button { background: none; border: 0; padding: 0 0 0 6px; font: inherit; color: var(--accent-text, var(--accent)); cursor: pointer; } .ht-signs button:hover { text-decoration: underline; }
.ht-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 430px), 1fr)); gap: 12px; }
.ht-pic { display: flex; flex-direction: column; gap: 6px; min-width: 0; padding: 14px 16px 12px; scroll-margin-top: 12px; } .ht-pic h3 { margin: 0; font-size: var(--fs-md, 14px); font-weight: 650; }
.ht-pic > :last-child { margin-top: auto; } .ht-pic:focus { outline: 3px solid var(--ring); outline-offset: 2px; }
.ht-map { width: 100%; max-width: 420px; height: auto; align-self: center; } .ht-map rect { fill: none; stroke: var(--border-strong); } .ht-map .from { fill: none; stroke: var(--text-dim); } .ht-map .now { fill: var(--accent); } .ht-map line { stroke: var(--text-dim); opacity: 0.5; } .ht-map text { fill: var(--text-dim); font-size: 10px; }
.ht-said { margin: 6px 0 0; padding-left: 18px; font-size: var(--fs-sm); line-height: 1.6; color: var(--text-dim); }
${LEDGER_CSS}${SLICES_CSS}`;

/** One colour per thing; without a hue the order gives it, the same for a line and its dotted twin. @param {any[]} series */
const paint = (series) => { const names = [...new Set(series.map((s) => s.key || s.name))]; return series.map((s) => ({ ...s, color: colorAt(s.hue ?? names.indexOf(s.key || s.name)) })); };
/** @param {number} v */
const percent = (v) => `${Math.round(v * 100)} %`;

/** Learned start points from above: ring = start, dot = now, line = the way. @param {any} t */
function map(t) {
  const p = t.points, r = t.meta.range;
  if (!p || !r || p.start.step === p.now.step) return null;
  const [lo, hi] = r, W = 400, k = W / (hi[1] - lo[1]), H = (hi[0] - lo[0]) * k, NS = 'http://www.w3.org/2000/svg';
  // forward is up, left is left: x ahead, y to the left
  const at = (/** @type {number[]} */ q) => [(hi[1] - q[1]) * k, (hi[0] - q[0]) * k];
  const el = (/** @type {string} */ n, /** @type {Record<string, any>} */ a) => { const e = document.createElementNS(NS, n); for (const [x, v] of Object.entries(a)) e.setAttribute(x, String(v)); return e; };
  const svg = el('svg', { viewBox: `-6 -6 ${W + 12} ${H + 12}`, class: 'ht-map', role: 'img', 'aria-label': `Start points of the learned queries from above, step ${p.start.step} and step ${p.now.step}` });
  svg.append(el('rect', { x: 0, y: 0, width: W, height: H }));
  p.start.points.forEach((/** @type {number[]} */ q, /** @type {number} */ i) => {
    const a = at(q), b = at(p.now.points[i] || q);
    svg.append(el('line', { x1: a[0], y1: a[1], x2: b[0], y2: b[1] }), el('circle', { cx: a[0], cy: a[1], r: 2, class: 'from' }), el('circle', { cx: b[0], cy: b[1], r: 2, class: 'now' }));
  });
  return h('section', { class: 'card ht-pic', id: 'ht-map' }, h('h3', null, 'Where the learned queries start'),
    h('p', { class: 'ht-dim' }, `From above, ahead is up. Ring: step ${p.start.step}. Dot: step ${p.now.step}. Empty areas have no learned query near them.`), svg);
}

/** @param {HTMLElement} root @param {AppContext} ctx */
export function mount(root, ctx) {
  const st = ctx.tabState('head_training');
  const bar = h('div', { class: 'ht-bar' }), body = h('div');
  root.append(h('style', null, CSS), h('div', { class: 'tab ht' }, bar, body));
  const region = asyncRegion(body, { keepContentWhileLoading: true, loadingText: 'Reading the recording… a whole night can take some seconds.' });
  /** @type {Array<{destroy: () => void}>} */
  let charts = [];
  /** @type {any[]} */
  let runs = [];
  const drop = () => { for (const c of charts) c.destroy(); charts = []; };
  const get = (/** @type {string} */ path, /** @type {AbortSignal} */ signal) => ctx.client.get(path, undefined, { signal, cache: false });
  const word = (/** @type {any} */ r) => `${r.id} · ${r.step} steps · ${r.status}`;

  const renderBar = () => {
    clear(bar);
    if (!runs.length) return;
    const pick = (/** @type {string} */ label, /** @type {any[]} */ list, /** @type {string} */ value, /** @type {(v: string) => void} */ set) => h('label', null, label, selectEl(list, value, (v) => { set(v); show(); }, { 'aria-label': label }));
    bar.append(pick('Training', runs.map((r) => ({ value: r.id, label: word(r) })), st.run, (v) => { st.run = v; if (st.other === v) st.other = ''; }),
      pick('Compare with', [{ value: '', label: 'nothing' }, ...runs.filter((r) => r.id !== st.run).map((r) => ({ value: r.id, label: word(r) }))], st.other || '', (v) => { st.other = v; }),
      h('button', { class: 'btn btn-sm', onclick: () => init() }, 'Read again'));
  };

  const jump = (/** @type {string} */ id) => {
    const el = /** @type {HTMLElement | null} */ (root.querySelector(`#ht-${id}`));
    if (!el) return;
    el.scrollIntoView({ block: 'start', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' });
    // a section hands the focus to its heading: a frame around the whole section would only be noise
    const target = el.classList.contains('ht-sec') ? /** @type {HTMLElement} */ (el.querySelector('h2')) : el;
    target.focus({ preventScroll: true });
  };

  /** A ledger that cannot be read is a reason on the page, not an error page. @param {string} run @param {AbortSignal} signal */
  const ledgerOf = async (run, signal) => {
    try {
      return await get(`${API}/${encodeURIComponent(run)}/ledger?bins=30`, signal);
    } catch (err) {
      if (signal.aborted) throw err;
      return { ledger: null, why: `The ledger could not be read: ${err instanceof Error ? err.message : err}` };
    }
  };

  /** The closer looks have their own routes; one that fails says so where it belongs. @param {string} path @param {any} otherwise
   * @param {AbortSignal} signal */
  const maybe = async (path, otherwise, signal) => {
    try {
      return await get(path, signal);
    } catch (err) {
      if (signal.aborted) throw err;
      return otherwise(err instanceof Error ? err.message : String(err));
    }
  };

  /** @param {any} answer @param {string} run */
  const unseenCard = (answer, run) => {
    const el = heldoutCard(answer);
    charts.push(el);
    if (answer.heldout) return el;
    return h('div', null, el, h('button', { class: 'btn btn-sm', onclick: () => openCommand(ctx, 'check_checkpoints', { HO_TRAINING: run }) }, 'Check checkpoints on unseen recordings…'));
  };

  /** Cards with one chart each. @param {any[]} pics @param {(p: any) => any[]} [lines] */
  const grid = (pics, lines = (p) => p.series) => {
    const el = h('div', { class: 'ht-grid' });
    for (const p of pics) {
      const host = h('div');
      el.append(h('section', { class: 'card ht-pic', id: `ht-${p.id}`, tabindex: '-1' }, h('h3', null, p.title), h('p', { class: 'ht-dim' }, p.read), host));
      charts.push(createStepChart(host, { ...p, series: paint(lines(p)), fmt: p.percent ? percent : undefined }, { height: 190 }));
    }
    return el;
  };

  /** One question with its answer in one sentence. @param {number} no @param {{level?: string, text: string}} answer @param {any[]} children */
  const section = (no, answer, children) => h('section', { class: 'ht-sec', id: `ht-s${no}`, 'aria-labelledby': `ht-h${no}` },
    h('h2', { id: `ht-h${no}`, tabindex: '-1' }, `${no}. ${SECTIONS[no - 1]}`), h('p', { class: `ht-answer ${answer.level || ''}` }, answer.text), children);

  /** @param {any} t @param {any} other @param {any} led @param {any} led2 @param {{unseen: any, unseen2: any, pair: any}} closer */
  const page = (t, other, led, led2, closer) => {
    drop();
    const found = signs(t), m = t.meta, pics = pictures(t), pics2 = other ? pictures(other) : [];
    const short = (m.looks || 0) < 9;
    const both = (/** @type {any} */ p) => overlay(p, pics2.find((q) => q.id === p.id), other ? other.id : '');
    const learns = pics.filter((p) => LEARNS.includes(p.id)), works = pics.filter((p) => !LEARNS.includes(p.id));
    const how = grid(works, both);
    const ledger = led.ledger, full = ledger && ledger.seen.frames;
    const finds = learns.filter((p) => p.id === 'found'), rest = learns.filter((p) => p.id !== 'found');
    const where = map(t);
    if (where) how.append(where);
    const nothing = () => empty('Nothing recorded yet', 'The first values come with the first weight update. The sentences under question 1 say what the recorder has found.');
    const dotted = () => (other ? h('p', { class: 'ht-dim' }, `Dotted lines: ${other.id}.`) : null);
    const signsCard = card('Signs to look at', h('div', null,
        h('ul', { class: 'ht-signs' }, found.length
          ? found.map((s) => h('li', { class: s.level }, s.text, pics.some((p) => p.id === s.see) ? h('button', { onclick: () => jump(s.see) }, 'Show') : null))
          : h('li', { class: short ? '' : 'good' }, short ? `Only ${m.looks || 0} batches were looked at: enough to see that it works, too few to judge anything.` : 'None of the usual faults in the pictures. That does not say the training is good.')),
        h('details', null, h('summary', { class: 'ht-dim' }, `About this recording: ${m.status}, ${m.step} steps, ${t.checkpoints.length} checkpoints`),
          h('ul', { class: 'ht-said' }, [...(m.said || []), ...(m.problems || []).map((/** @type {string} */ p) => `Problem: ${p}`),
            ...(m.groups || []).slice(0, 4).map((/** @type {any} */ g) => `Learning rate now ${Number(g.lr).toExponential(2)}, weight decay ${g.weight_decay}.`),
            ...(t.checkpoints.length ? [`Checkpoints: ${t.checkpoints.join(', ')}.`] : [])].map((s) => h('li', null, s))))));
    return h('div', { style: 'display:flex;flex-direction:column;gap:12px' },
      startLine([[t.id, led], ...(other ? [/** @type {[string, any]} */ ([other.id, led2])] : [])]),
      h('nav', { class: 'ht-nav', 'aria-label': 'Sections of this page' }, SECTIONS.map((name, i) => h('button', { class: 'btn btn-sm', type: 'button', onclick: () => jump(`s${i + 1}`) }, `${i + 1} ${name}`))),
      section(1, trustSentence(found, led, m.looks || 0), [startCheck(led), timeExamples(ledger), signsCard]),
      section(2, { text: seenSentence(led) }, [...seenBody(led, grid), ...(full ? seenExtras(ledger) : [])]),
      section(3, { text: learnSentence(led) }, [learns.length ? dotted() : nothing(), finds.length ? grid(finds, both) : null, unseenCard(closer.unseen, t.id),
        rest.length ? grid(rest, both) : null, full ? slicesCard(ledger, led2 && led2.ledger, other ? other.id : '', (st.slices ||= {})) : null, ...learnBody(led, grid)]),
      section(4, { text: headSentence(how.childElementCount, m.looks || 0) }, [how.childElementCount ? [dotted(), how] : nothing()]),
      section(5, { text: pairSentence(closer.pair, differenceSentence(led, led2)) }, [
        ...pairBody(closer.pair, other ? [[t.id, closer.unseen], [other.id, closer.unseen2]] : [[t.id, closer.unseen]]),
        ...differenceBody(led, led2, t.id, other ? other.id : '')]));
  };

  const read = async (/** @type {AbortSignal} */ signal) => {
    const one = (/** @type {string} */ run) => get(`${API}/${encodeURIComponent(run)}`, signal);
    const url = (/** @type {string} */ run) => `${API}/${encodeURIComponent(run)}`;
    const unseenOf = (/** @type {string} */ run) => maybe(`${url(run)}/heldout`, (why) => ({ heldout: null, why }), signal);
    const pairOf = (/** @type {string} */ a, /** @type {string} */ b) => maybe(`${url(a)}/pair/${encodeURIComponent(b)}`,
      (why) => ({ said: [`Not known whether this is a fair pair: ${why}`] }), signal);
    const [t, other, led, led2, unseen, unseen2, pair] = await Promise.all([one(st.run), st.other ? one(st.other) : null, ledgerOf(st.run, signal),
      st.other ? ledgerOf(st.other, signal) : null, unseenOf(st.run), st.other ? unseenOf(st.other) : null, st.other ? pairOf(st.run, st.other) : null]);
    return page(t, other, led, led2, { unseen, unseen2, pair });
  };

  const show = () => region.run((signal) => {
    renderBar();
    return read(signal);
  });

  const init = () => region.run(async (signal) => {
    if (ctx.client.mode !== 'api') return empty('This page needs the workbench server', 'Start the workbench; recordings are read from its folder.');
    runs = (await get(API, signal)).runs || [];
    if (!runs.some((r) => r.id === st.run)) st.run = runs.length ? runs[0].id : '';
    if (!runs.some((r) => r.id === st.other)) st.other = '';
    renderBar();
    if (!runs.length) {
      return h('div', null, empty('No recorded training yet', 'Start a short one: 20 steps show whether everything works, then a short fine-tune or one night.'),
        h('div', { style: 'text-align:center' }, h('button', { class: 'btn btn-primary', onclick: () => openCommand(ctx, 'record_training') }, 'Start a training…')));
    }
    return read(signal);
  });

  init();
  return { unmount() { drop(); root.innerHTML = ''; } };
}
