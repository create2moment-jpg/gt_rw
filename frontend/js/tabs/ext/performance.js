// @ts-check
/**
 * Performance: where the time of a night, a rehearsal or a Tune goes. Draws ``report/performance.json`` of a run of Run Control (an older Tune: ``tuning.json``); a second
 * run can be laid beside it. Everything is read once, on opening or with Refresh. What was not measured is left out, and the page says how to get it.
 */
import { h, clear, copyText } from '../../core/util.js';
import { empty, errorBox, loading, toast } from '../../components/ui.js';
import { LauncherApi } from './launcher_api.js';
import { openCommand } from './open_command.js';
import { addStyle } from './performance_style.js';
import { asText, boardValues, boxesOf, compareStages, fromTuning, KIND_OF_RUN, KINDS, linePath, ms, n, nameParts, pct, reported, secs, top, WHO } from './performance_logic.js';

const FEW = 60, MANY = 500, ROW = 26, SVG = 'http://www.w3.org/2000/svg';
const dot = (/** @type {string} */ kind) => h('span', { class: `pf-${kind} pf-legend`, style: 'display:inline;margin:0' }, h('i', { 'aria-hidden': 'true' }));
const cardOf = (/** @type {string} */ title, /** @type {string} */ about, /** @type {any[]} */ ...body) => h('section', { class: 'ov-card', 'aria-label': title },
  h('div', { class: 'pf-card-head' }, h('h3', null, title), about ? h('span', { class: 'pf-dim' }, about) : null), ...body);
const table = (/** @type {any[]} */ head, /** @type {any[][]} */ rows, /** @type {number[]} */ nums = []) => h('div', { class: 'pf-wide' }, h('table', { class: 'pf-table' },
  h('thead', null, h('tr', null, head.map((x, i) => h('th', { class: nums.includes(i) ? 'pf-num' : null, scope: 'col' }, x)))),
  h('tbody', null, rows.map((r) => h('tr', null, r.map((x, i) => h('td', { class: nums.includes(i) ? 'pf-num' : null }, x)))))));
const fnName = (/** @type {string} */ name) => { const p = nameParts(name); return [p.what, p.where ? h('small', null, p.where) : null]; };
const hbar = (/** @type {any} */ name, /** @type {number} */ share, /** @type {string} */ value, /** @type {{kind?: string, on?: boolean, open?: boolean}} */ o = {}) => h('div', { class: `pf-hbar pf-${o.kind || 'model'}${o.on ? ' on' : ''}` },
  h('span', null, name), h('span', { class: 't', 'aria-hidden': 'true' }, h('i', { class: o.open ? 'open' : null, style: `width:${(100 * Math.max(0, Math.min(1, share))).toFixed(1)}%` })), h('span', { class: 'v' }, value));

/** @param {any} d @param {any} ctx */
function answerCard(d, ctx) {
  const s = d.speed || {}, gpu = (d.capacity || []).find((/** @type {any} */ c) => c.who === 'gpu');
  const tile = (/** @type {string} */ v, /** @type {string} */ unit, /** @type {string} */ what) => h('div', { class: 'pf-tile' }, h('b', null, v, unit ? h('small', null, ` ${unit}`) : null), h('span', null, what));
  return h('section', { class: 'ov-card', 'aria-label': 'The answer' }, h('p', { class: 'pf-answer' }, d.answer.sentence),
    h('p', { class: 'pf-dim' }, d.answer.sure ? 'Measured in this run.' : d.answer.doubts.length ? `Likely, not certain: ${d.answer.doubts.join('; ')}.` : 'Likely, not certain.'),
    h('div', { class: 'pf-tiles' },
      typeof s.frames_s === 'number' ? tile(n(s.frames_s, 1), 'frames/s', s.with_profiler ? 'speed, a little lower because of the profiler' : 'speed of the predictions') : null,
      typeof s.gpu_pct === 'number' ? tile(n(s.gpu_pct), '%', 'of the time the GPU computes') : null,
      typeof s.frame_ms === 'number' ? tile(n(s.frame_ms, 1), 'ms', `per frame (batch of ${d.batch.size})`) : null,
      gpu ? tile(`~${n(gpu.frames_s)}`, 'frames/s', 'if only the GPU were the limit') : null),
    d.next.length ? h('div', { style: 'margin-top:16px' }, h('div', { class: 'pf-card-head' }, h('h3', null, 'What to change next')),
      h('ul', { class: 'pf-next' }, d.next.map((/** @type {any} */ x) => h('li', null, h('span', null, x.text),
        x.set ? h('button', { type: 'button', class: 'btn', title: `Opens Overnight with ${Object.entries(x.set).map(([k, v]) => `${k}=${v}`).join(', ')}. Nothing is started`, onclick: () => openCommand(ctx, 'overnight', x.set) }, 'Set in the form') : null)))) : null);
}

/** @param {any} d */
function batchCard(d) {
  const b = d.batch, whole = d.speed.batch_ms, kinds = KINDS.filter((k) => b.ms[k.id] > 0);
  const busy = d.speed.gpu_busy_ms;
  return cardOf('Where the time of a batch goes', `${b.size} frames, ${ms(whole)}, mean of ${b.counted} batches`,
    h('div', { class: 'pf-stack', role: 'img', 'aria-label': kinds.map((k) => `${k.label} ${pct(b.ms[k.id] / whole)}`).join(', ') }, kinds.map((k) => h('span', { class: `pf-${k.id}`, style: `flex:${b.ms[k.id]}`, title: `${k.label}: ${ms(b.ms[k.id])}` }))),
    h('div', { class: 'pf-legend' }, kinds.map((k) => h('span', { class: `pf-${k.id}`, title: k.about }, h('i', { 'aria-hidden': 'true' }), `${k.label} `, h('b', null, pct(b.ms[k.id] / whole))))),
    table(['Stage', 'ms', 'Share'], b.stages.filter((/** @type {any} */ s) => s.share >= 0.001).map((/** @type {any} */ s) => [h('span', null, dot(s.kind), s.name), n(s.ms, 1), pct(s.share)]), [1, 2]),
    typeof busy === 'number' ? h('p', { class: 'pf-dim', style: 'margin-top:8px' }, `The GPU computes about ${ms(busy)} of a batch. The model stage is longer when Python code has to start many small pieces of work.`) : null);
}

/** @param {any} d */
function capacityCard(d) {
  const most = Math.max(...d.capacity.map((/** @type {any} */ c) => c.frames_s)), sure = d.capacity.filter((/** @type {any} */ c) => !c.at_least), least = sure.length ? Math.min(...sure.map((/** @type {any} */ c) => c.frames_s)) : 0;
  const kind = /** @type {Record<string, string>} */ ({ loaders: 'wait', main: 'main', gpu: 'model' });
  return cardOf('How fast each part could be', 'frames per second; the slowest one sets the speed',
    ...d.capacity.map((/** @type {any} */ c) => hbar(WHO[c.who], c.frames_s / most, `${c.at_least ? 'at least ' : ''}${n(c.frames_s, 1)}`, { kind: kind[c.who], open: c.at_least, on: !c.at_least && c.frames_s === least })),
    h('p', { class: 'pf-dim', style: 'margin-top:8px' }, d.capacity.some((/** @type {any} */ c) => c.at_least) ? 'Striped: the loader processes keep up, so how fast they could be is not known. ' : '', 'The GPU value is rough: it comes from how busy the GPU was.'));
}

/** @param {any} d */
function functionsCard(d) {
  const f = d.functions, view = h('div', { class: 'pf-ice' }), path = h('div', { class: 'pf-path' }), read = h('div', { class: 'pf-read' });
  /** @type {string[]} */ let at = [];
  const hint = () => { clear(read).append(h('small', null, 'Each row is called by the row above it. Point at a part to read it, click to go in.')); };
  const show = () => {
    const { boxes, depth, total } = boxesOf(f.tree, at);
    clear(path).append(...['One batch', ...at].map((name, i) => h('span', null, i ? ' › ' : '', i === at.length ? h('b', null, nameParts(name).what) : h('button', { type: 'button', onclick: () => { at = at.slice(0, i); show(); } }, nameParts(name).what))));
    view.style.height = `${depth * ROW}px`;
    clear(view).append(...boxes.map((b) => {
      const p = nameParts(b.node.name), tell = () => { clear(read).append(h('b', null, p.what), ` ${ms(b.node.total_ms)}, ${pct(b.node.total_ms / d.speed.batch_ms)} of a batch; ${ms(b.node.self_ms)} in itself`, h('small', null, p.where || (b.node.own === false ? 'a call into a library' : ''))); };
      return h('button', { type: 'button', class: `${b.kind ? `pf-${b.kind}` : ''}${b.node.own === false ? ' lib' : ''}`, style: `left:${(100 * b.x).toFixed(3)}%;width:calc(${(100 * b.w).toFixed(3)}% - 2px);top:${b.depth * ROW}px;--mix:${b.depth % 2 ? 30 : 42}%`,
        'aria-label': `${p.what}, ${ms(b.node.total_ms)}`, onmouseenter: tell, onfocus: tell, onclick: () => { if (b.node.children.length && b.path.length !== at.length) { at = b.path; show(); } } }, p.what);
    }));
    if (!total) view.append(h('p', { class: 'pf-dim' }, 'Nothing was seen.'));
    hint();
  };
  show();
  const late = typeof f.late_share === 'number' && f.late_share > 0.01 ? ` ${pct(f.late_share)} of the time could not be seen.` : '';
  return [cardOf('Which code it is', `the main process, looked at ${f.looks} times in ${secs(f.seconds)}`, path, view, read),
    cardOf('The functions that cost the most', 'own time per batch', table(['Function', 'In stage', 'ms', 'Share', 'Mostly in the call'],
      f.top.slice(0, 12).map((/** @type {any} */ x) => [h('div', null, ...fnName(x.name)), x.stage, n(x.ms, 1), pct(x.share), x.call ? `${nameParts(x.call).what} (${ms(x.call_ms)})` : '']), [2, 3]),
    h('p', { class: 'pf-dim', style: 'margin-top:8px' }, `The time of a stage is exact, the split into functions comes from samples: small ones are rough.${late}`))];
}

/** Lines over the same time, read together. @param {string} title @param {string} about @param {any[][]} rows
 * @param {{column: number, name: string, unit: string, digits: number, max?: number, kind: string}[]} lines */
function linesCard(title, about, rows, lines) {
  const used = lines.filter((l) => rows.some((r) => typeof r[l.column] === 'number'));
  if (rows.length < 3 || !used.length) return null;
  const from = rows[0][0], span = rows[rows.length - 1][0] - from || 1;
  const drawn = used.map((l) => {
    const have = rows.map((r) => r[l.column]).filter((v) => typeof v === 'number'), max = l.max || top(Math.max(...have)), mean = have.reduce((a, v) => a + v, 0) / have.length;
    const svg = document.createElementNS(SVG, 'svg'), line = document.createElementNS(SVG, 'path'), value = h('b'), cross = h('span', { class: 'cross', hidden: true });
    for (const [k, v] of Object.entries({ viewBox: '0 0 100 100', preserveAspectRatio: 'none', role: 'img', 'aria-label': `${l.name}: on average ${n(mean, l.digits)} ${l.unit}` })) svg.setAttribute(k, v);
    line.setAttribute('d', linePath(rows, l.column, max));
    svg.append(line);
    const rest = () => { value.textContent = `on average ${n(mean, l.digits)} ${l.unit}`; cross.hidden = true; };
    rest();
    return { l, value, cross, rest, box: h('div', { class: `pf-line pf-${l.kind}` }, h('div', null, h('span', null, l.name, h('span', { class: 'pf-dim' }, ` 0 to ${max} ${l.unit}`)), value), svg, cross) };
  });
  const move = (/** @type {MouseEvent} */ e) => {
    const r = drawn[0].box.getBoundingClientRect(), x = Math.max(0, Math.min(1, (e.clientX - r.left) / (r.width || 1))), t = from + x * span;
    const row = rows.reduce((a, b) => (Math.abs(b[0] - t) < Math.abs(a[0] - t) ? b : a));
    for (const q of drawn) { q.value.textContent = `${secs(row[0])}: ${n(row[q.l.column], q.l.digits)} ${q.l.unit}`; q.cross.hidden = false; q.cross.style.left = `${(100 * (row[0] - from)) / span}%`; }
  };
  return cardOf(title, about, h('div', { onmousemove: move, onmouseleave: () => drawn.forEach((q) => q.rest()) }, drawn.map((q) => q.box)));
}

/** @param {number} g */
const gain = (g) => (Math.abs(g) < 0.005 ? 'same' : `${g > 0 ? '+' : '−'}${Math.round(100 * Math.abs(g))} %`);

/** Every config with the best speed known on this machine, the fastest first. @param {{rows: any[], problem: string}} b @param {any} ctx @returns {HTMLElement | null} */
export function boardCard(b, ctx) {
  if (b.problem) return cardOf('Best speed of every config', '', h('p', { class: 'pf-dim' }, `${b.problem[0].toUpperCase()}${b.problem.slice(1)}`));
  if (!b.rows.length) return null;
  const name = (/** @type {string} */ path) => path.split(/[\\/]/).filter(Boolean).pop() || path;
  return cardOf('Best speed of every config', 'on this machine, from Tune and whole nights; predictions only',
    table(['', 'Config', 'Frames/s', 'Last', 'Batch', 'Loaders', 'GPU busy', 'Start-up', 'Measured', ''], b.rows.map((r, i) => [String(i + 1), h('span', null, r.config, h('small', { title: r.data }, name(r.data))), h('b', null, n(r.best.frames_s, 1)),
      r.last.frames_s < 0.9 * r.best.frames_s ? h('span', { class: 'pf-worse', title: `${r.last.date}, ${r.last.version}: more than 10 % slower than the best` }, n(r.last.frames_s, 1)) : n(r.last.frames_s, 1),
      String(r.best.batch), String(r.best.workers), typeof r.best.gpu_pct === 'number' ? `${n(r.best.gpu_pct)} %` : '?', secs(r.best.startup_s), h('span', { title: r.best.version }, `${r.best.date}, ${KIND_OF_RUN[r.best.kind] || r.best.kind}`),
      h('button', { type: 'button', class: 'btn', title: 'Fills the form for a night with this config and its best settings. Choose the checkpoint there. Nothing is started', onclick: () => openCommand(ctx, 'overnight', boardValues(r)) }, 'Use in the night run')]), [2, 3, 4, 5, 6, 7]));
}

/** @param {any} d */
function trialsCard(d) {
  const t = d.trials, most = Math.max(1, ...t.rows.map((/** @type {any} */ r) => r.frames_s || 0));
  return cardOf('What Tune tried', `frames per second${t.base ? `; only more than ${pct(t.limit)} against now counts` : ''}`, ...t.rows.map((/** @type {any} */ r) => (r.frames_s === null ? h('p', { class: 'pf-dim' }, `${r.label}: no rate. ${r.note}`)
    : hbar(r.label, r.frames_s / most, `${n(r.frames_s, 1)}${t.base && !r.id.startsWith('now') ? ` (${gain(r.frames_s / t.base - 1)})` : ''}`, { on: r.id === 'now' }))));
}

/** @param {any} d */
function partsCard(d) {
  const all = d.parts.reduce((/** @type {number} */ a, /** @type {any} */ p) => a + (p.total_s || 0), 0), sum = (/** @type {string} */ k) => d.parts.reduce((/** @type {number} */ a, /** @type {any} */ p) => a + (p[k] || 0), 0);
  const start = sum('startup_s') + sum('warmup_s'), predict = sum('predict_s'), bits = [{ k: 'wait', name: 'Starting the evaluator', v: start }, { k: 'model', name: 'Predictions', v: predict }, { k: 'main', name: 'Writing, ending, not known', v: Math.max(0, all - start - predict) }].filter((x) => x.v > 0);
  return cardOf('The parts of this run', `${d.parts.length} evaluator runs, ${secs(all)}`, h('div', { class: 'pf-stack', role: 'img', 'aria-label': bits.map((x) => `${x.name} ${secs(x.v)}`).join(', ') }, bits.map((x) => h('span', { class: `pf-${x.k}`, style: `flex:${x.v}` }))),
    h('div', { class: 'pf-legend' }, bits.map((x) => h('span', { class: `pf-${x.k}` }, h('i', { 'aria-hidden': 'true' }), `${x.name} `, h('b', null, secs(x.v))))),
    h('details', null, h('summary', null, 'Every part'), table(['Part', 'Start', 'Predictions', 'All', 'Frames', 'GPU %'], d.parts.map((/** @type {any} */ p) => [`${p.id}${p.again ? ' (second time)' : ''}${p.status === 'done' ? '' : `: ${p.status}`}`, secs(p.startup_s), secs(p.predict_s), secs(p.total_s), p.frames ?? '?', n(p.gpu_pct)]), [1, 2, 3, 4, 5])));
}

/** @param {any} a before @param {any} b after @param {string} name of the run before */
function compareCard(a, b, name) {
  const fa = a.speed && a.speed.frames_s, fb = b.speed && b.speed.frames_s, both = typeof fa === 'number' && typeof fb === 'number' && fa > 0;
  const rows = a.batch && b.batch ? compareStages(a, b).filter((r) => Math.max(r.before || 0, r.after || 0) >= 0.05) : [];
  const say = both ? `${n(fa, 1)} → ${n(fb, 1)} frames/s: this run is ${fb >= fa ? `${n(fb / fa, 2)} times as fast` : `slower, ${n(fb / fa, 2)} of the speed`}.` : 'The speed of one of the two is not known.';
  const differ = ['config', 'batch', 'workers', 'lean'].filter((k) => a.settings && b.settings && a.settings[k] !== undefined && b.settings[k] !== undefined && a.settings[k] !== b.settings[k]).map((k) => `${k} ${a.settings[k]} → ${b.settings[k]}`);
  return cardOf('Against the other run', name, h('p', { class: 'pf-answer', style: 'font-size:16px' }, say), h('p', { class: 'pf-dim' }, differ.length ? `Different settings: ${differ.join(', ')}.` : 'Same settings, as far as both reports tell.', a.version && b.version && a.version !== b.version ? ` Version ${a.version} → ${b.version}.` : ''),
    rows.length ? table(['Stage, per frame', 'Before', 'Now', 'Difference'], rows.map((r) => [h('span', null, dot(r.kind), r.name), r.before === null ? 'not there' : ms(r.before), r.after === null ? 'not there' : ms(r.after),
      h('span', { class: Math.abs(r.diff || 0) < 0.3 ? null : (r.diff || 0) < 0 ? 'pf-better' : 'pf-worse' }, Math.abs(r.diff || 0) < 0.05 ? 'same' : `${(r.diff || 0) > 0 ? '+' : '−'}${ms(Math.abs(r.diff || 0))}`)]), [1, 2, 3])
      : h('p', { class: 'pf-dim' }, 'The stages can be compared when both runs looked inside the evaluator.'));
}

/** @param {any} d @param {any} ctx @param {{doc: any, name: string} | null} other @returns {HTMLElement[]} */
export function draw(d, ctx, other) {
  const load = d.series ? d.series.load : [], batches = d.series ? d.series.batches : [];
  const pair = (/** @type {(HTMLElement | null)[]} */ ...xs) => { const have = xs.filter((x) => x); return have.length ? h('div', { class: have.length > 1 ? 'pf-two' : null }, have) : null; };
  return /** @type {HTMLElement[]} */ ([answerCard(d, ctx), other ? compareCard(other.doc, d, other.name) : null,
    pair(d.batch ? batchCard(d) : null, d.capacity ? capacityCard(d) : null), ...(d.functions ? functionsCard(d) : []),
    pair(linesCard('GPU, processor and disk over time', 'while it was looked at', load, [{ column: 1, name: 'GPU computes', unit: '%', digits: 0, max: 100, kind: 'model' }, { column: 2, name: 'Main process', unit: 'threads', digits: 1, kind: 'main' },
      { column: 3, name: 'Evaluator with its loaders', unit: 'threads', digits: 1, kind: 'copy' }, { column: 4, name: 'Read from disk', unit: 'MB/s', digits: 0, kind: 'wait' }]),
    linesCard('Batch by batch', 'does it stay the same, or are there hangs?', batches, [{ column: 1, name: 'Whole batch', unit: 'ms', digits: 0, kind: 'main' }, { column: 3, name: 'Model and copy', unit: 'ms', digits: 0, kind: 'model' }, { column: 2, name: 'Waiting for data', unit: 'ms', digits: 0, kind: 'wait' }])),
    d.trials ? trialsCard(d) : null, d.parts ? partsCard(d) : null,
    d.blocks && d.blocks.length ? cardOf('Blocks of the model', 'measured one by one; a.b is a part of a, so do not add them up', ...d.blocks.slice(0, 14).map((/** @type {any} */ b) => hbar(b.name, b.ms / d.blocks[0].ms, ms(b.ms)))) : null].filter((x) => x));
}

/**
 * @param {HTMLElement} root @param {import('../registry.js').AppContext} ctx @param {any} [api]
 * @returns {{unmount(): void}}
 */
export function mount(root, ctx, api = new LauncherApi(ctx.client.base || '')) {
  addStyle();
  const bar = h('div', { class: 'pf-bar' }), body = h('div', { style: 'display:contents', 'aria-live': 'polite' }), board = h('div', { style: 'display:contents' }), page = h('div', { class: 'pf' }, h('div', { class: 'ov-title' }, h('h2', null, 'Performance')), board, bar, body);
  root.append(h('div', { class: 'tab' }, h('div', { class: 'tab-scroll' }, page)));
  const state = /** @type {{run?: string, other?: string, many?: boolean}} */ (ctx.tabState('performance'));
  let dead = false, turn = 0;
  /** @type {{name: string, file: string, label: string}[]} */ let runs = [];

  /** @param {{name: string, file: string}} r */
  async function read(r) {
    const doc = await api.call('GET', 'file', undefined, { q: { run: r.name, path: r.file } });
    if (doc && doc.schema === 'gtwb.performance/1') return doc;
    if (r.file.endsWith('tuning.json') && doc && doc.rows) return fromTuning(doc, await api.call('GET', 'file', undefined, { q: { run: r.name, path: 'report/tuning.txt' }, text: true }).catch(() => ''));
    throw new Error('This report was written by another version of the workbench. Update the workbench, then open it again.');
  }

  async function show() {
    const my = ++turn, run = runs.find((r) => r.name === state.run) || runs[0], other = runs.find((r) => r.name === state.other && r !== run);
    renderBar(run, null);
    if (!run) {
      clear(body).append(empty('No performance report yet', 'Every Tune, rehearsal and night writes one. Tune also looks inside the evaluator and names the code that takes the time.'),
        h('div', null, h('button', { type: 'button', class: 'btn btn-primary', onclick: () => openCommand(ctx, 'overnight', { NIGHT_MODE: 'tune' }) }, 'Go to Tune')));
      return;
    }
    clear(body).append(loading('Reading the report …'));
    try {
      const [doc, second] = await Promise.all([read(run), other ? read(other) : null]);
      if (dead || my !== turn) return;
      renderBar(run, doc);
      clear(body).append(...draw(doc, ctx, second && other ? { doc: second, name: other.label } : null));
    } catch (err) {
      if (!dead && my === turn) clear(body).append(errorBox(err, () => { void show(); }));
    }
  }

  /** @param {any} run @param {any} doc */
  function renderBar(run, doc) {
    clear(bar);
    if (!run) return;
    const pick = (/** @type {string} */ label, /** @type {string} */ value, /** @type {any[]} */ options, /** @type {(v: string) => void} */ on) => h('label', null, label,
      h('select', { class: 'select', value, onchange: (/** @type {Event} */ e) => { on(/** @type {HTMLSelectElement} */ (e.target).value); void show(); } }, options));
    const option = (/** @type {any} */ r) => h('option', { value: r.name }, r.label), rest = runs.filter((r) => r !== run);
    bar.append(pick('Run', run.name, runs.map(option), (v) => { state.run = v; }));
    if (rest.length) bar.append(pick('Compare with', rest.some((r) => r.name === state.other) ? String(state.other) : '', [h('option', { value: '' }, 'nothing'), ...rest.map(option)], (v) => { state.other = v; }));
    if (!state.many) bar.append(h('button', { type: 'button', class: 'lc-more', onclick: () => { state.many = true; void load(); } }, 'Older runs'));
    bar.append(h('button', { type: 'button', class: 'lc-more', onclick: () => { void load(); } }, 'Refresh'), h('span', { class: 'spacer' }));
    if (doc) {
      bar.append(h('span', { class: 'pf-dim' }, [KIND_OF_RUN[doc.kind] || '', doc.made, doc.version].filter((x) => x).join(' · ')),
        h('button', { type: 'button', class: 'btn', title: 'The whole report as text, to paste into Copilot or Claude', onclick: async () => {
          if (await copyText(asText(doc, run.name))) toast('Report copied'); else toast('The browser did not allow copying', 'error');
        } }, 'Copy for an AI assistant'));
    }
  }

  async function loadBoard() {
    const got = await api.call('GET', 'speeds').catch(() => null);   // an older server: the page works without it
    if (dead || !got || !got.rows) return;
    const card = boardCard(got, ctx);
    clear(board);
    if (card) board.append(card);
  }

  async function load() {
    const my = ++turn;
    void loadBoard();
    clear(body).append(loading('Looking for reports …'));
    try {
      const got = await api.call('GET', 'runs', undefined, { q: { limit: state.many ? MANY : FEW } });
      if (dead || my !== turn) return;
      runs = reported(got.runs);
      if (state.run && !runs.some((r) => r.name === state.run) && !state.many) { state.many = true; void load(); return; }   // chosen before, not among the newest any more
      void show();
    } catch (err) {
      if (!dead && my === turn) clear(body).append(errorBox(err, () => { void load(); }));
    }
  }
  if (ctx.client.mode !== 'api') body.append(empty('No reports here', 'They are read by the workbench server. This page runs without it.'));
  else void load();
  return { unmount() { dead = true; } };
}
