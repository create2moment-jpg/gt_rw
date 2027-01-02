// @ts-check
/**
 * Page "Head in training": what the detection head did while it was trained, with a second training beside it.
 * Data: /api/x/headstats (written by the training recorder); what is drawn: head_training_logic.js.
 * Feature page: features/training_recorder.md.
 */
import { h, clear } from '../../core/util.js';
import { card, empty, asyncRegion, selectEl } from '../../components/ui.js';
import { openCommand } from './open_command.js';
import { createStepChart } from './training_chart.js';
import { colorAt } from './training_logic.js';
import { pictures, overlay, signs } from './head_training_logic.js';

/** @typedef {import('../registry.js').AppContext} AppContext */

const API = '/api/x/headstats/runs';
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
.ht-said { margin: 6px 0 0; padding-left: 18px; font-size: var(--fs-sm); line-height: 1.6; color: var(--text-dim); }`;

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
  const region = asyncRegion(body, { keepContentWhileLoading: true, loadingText: 'Reading the recording…' });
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
    if (el) { el.scrollIntoView({ block: 'start', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' }); el.focus({ preventScroll: true }); }
  };

  /** @param {any} t @param {any} other */
  const page = (t, other) => {
    drop();
    const found = signs(t), m = t.meta, pics = pictures(t), pics2 = other ? pictures(other) : [];
    const short = (m.looks || 0) < 9;
    const grid = h('div', { class: 'ht-grid' });
    for (const p of pics) {
      const host = h('div');
      grid.append(h('section', { class: 'card ht-pic', id: `ht-${p.id}`, tabindex: '-1' }, h('h3', null, p.title), h('p', { class: 'ht-dim' }, p.read), host));
      charts.push(createStepChart(host, { ...p, series: paint(overlay(p, pics2.find((q) => q.id === p.id), other ? other.id : '')), fmt: p.percent ? percent : undefined }, { height: 190 }));
    }
    const where = map(t);
    if (where) grid.append(where);
    return h('div', { style: 'display:flex;flex-direction:column;gap:12px' },
      card('Signs to look at', h('div', null,
        h('ul', { class: 'ht-signs' }, found.length
          ? found.map((s) => h('li', { class: s.level }, s.text, pics.some((p) => p.id === s.see) ? h('button', { onclick: () => jump(s.see) }, 'Show') : null))
          : h('li', { class: short ? '' : 'good' }, short ? `Only ${m.looks || 0} batches were looked at: enough to see that it works, too few to judge anything.` : 'None of the usual faults. That does not say the training is good.')),
        h('details', null, h('summary', { class: 'ht-dim' }, `About this recording: ${m.status}, ${m.step} steps, ${t.checkpoints.length} checkpoints`),
          h('ul', { class: 'ht-said' }, [...(m.said || []), ...(m.problems || []).map((/** @type {string} */ p) => `Problem: ${p}`),
            ...(m.groups || []).slice(0, 4).map((/** @type {any} */ g) => `Learning rate now ${Number(g.lr).toExponential(2)}, weight decay ${g.weight_decay}.`),
            ...(t.checkpoints.length ? [`Checkpoints: ${t.checkpoints.join(', ')}.`] : [])].map((s) => h('li', null, s)))))),
      other ? h('p', { class: 'ht-dim' }, `Dotted lines: ${other.id}. Each line is one training: a difference counts only when it stays over many steps, and a second start with another random seed would differ as well.`) : null,
      grid.childElementCount ? grid : empty('Nothing recorded yet', 'The first values come with the first weight update. The sentences above say what the recorder has found.'));
  };

  const show = () => region.run(async (signal) => {
    renderBar();
    const [t, other] = await Promise.all([get(`${API}/${encodeURIComponent(st.run)}`, signal), st.other ? get(`${API}/${encodeURIComponent(st.other)}`, signal) : null]);
    return page(t, other);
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
    const [t, other] = await Promise.all([get(`${API}/${encodeURIComponent(st.run)}`, signal), st.other ? get(`${API}/${encodeURIComponent(st.other)}`, signal) : null]);
    return page(t, other);
  });

  init();
  return { unmount() { drop(); root.innerHTML = ''; } };
}
