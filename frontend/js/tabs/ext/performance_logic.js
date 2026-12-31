// @ts-check
/**
 * The performance report without a page: documents of schema gtwb.performance/1 (tools/sensor_state/performance.py), the older tuning.json read as one, two reports
 * side by side, the boxes of the function chart, and the report as text for an AI assistant. Every section of a document can be missing.
 */

/** @typedef {{name: string, own?: boolean, self_ms: number, total_ms: number, children: Fn[], kind?: string}} Fn */
/** @typedef {{x: number, w: number, depth: number, node: Fn, kind: string, path: string[]}} Box */

import { BEST_OF_TUNE } from './overnight_logic.js';

/** What a batch is made of, in the order it is drawn. */
export const KINDS = [
  { id: 'model', label: 'Model', about: 'the step through the model: the GPU, and the code that starts its work' },
  { id: 'main', label: 'Other work of the main process', about: 'one frame after the other, while the GPU has nothing to do' },
  { id: 'copy', label: 'Copy to the GPU', about: 'moving a batch from memory to the GPU' },
  { id: 'wait', label: 'Waiting for data', about: 'the loader processes have no batch ready' },
];
export const WHO = /** @type {Record<string, string>} */ ({ loaders: 'Loader processes', main: 'Main process with the model', gpu: 'GPU alone' });
export const KIND_OF_RUN = /** @type {Record<string, string>} */ ({ night: 'Night', rehearsal: 'Rehearsal', tune: 'Tune' });

/** @param {any} v @param {number} [digits] */
export const n = (v, digits = 0) => (typeof v === 'number' && Number.isFinite(v) ? v.toFixed(digits) : '?');
/** @param {any} v */
export const ms = (v) => (typeof v !== 'number' ? '?' : v >= 100 ? `${v.toFixed(0)} ms` : v >= 1 ? `${v.toFixed(1)} ms` : `${v.toFixed(2)} ms`);
/** @param {any} v */
export const pct = (v) => (typeof v !== 'number' ? '?' : v > 0 && v < 0.01 ? '<1 %' : `${Math.round(100 * v)} %`);
/** @param {any} s */
export const secs = (s) => (typeof s !== 'number' ? '?' : s < 90 ? `${Math.round(s)} s` : `${Math.floor(s / 60)} min ${String(Math.round(s % 60)).padStart(2, '0')} s`);

/** "package/folder/file.py:Class.function" in two pieces. @param {string} name @returns {{what: string, where: string}} */
export function nameParts(name) {
  const at = name.lastIndexOf(':');
  return at > 0 && name.slice(0, at).endsWith('.py') ? { what: name.slice(at + 1), where: name.slice(0, at) } : { what: name, where: '' };
}

/** The runs that have a report, as Run Control lists them. @param {any[]} rows @returns {{name: string, file: string, label: string}[]} */
export const reported = (rows) => (rows || []).filter((r) => r.performance).map((r) => ({
  name: r.name, file: r.performance, label: `${r.started ? new Date(r.started * 1000).toLocaleString([], { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' }) : ''} ${r.name}`.trim(),
}));

/** What the button of a config on the board sets in the form of the night: what Tune saved is taken by "auto", a speed of a night by its numbers.
 * @param {any} row @returns {Record<string, string>} */
export function boardValues(row) {
  return { ...BEST_OF_TUNE, NIGHT_CONFIG: row.config, NIGHT_DATA: row.data, ...(row.best.kind === 'tune' ? {} : { NIGHT_BATCH: String(row.best.batch), NIGHT_WORKERS: String(row.best.workers) }) };
}

/** The result of a Tune of an older version as such a document. @param {any} t tuning.json @param {string} text tuning.txt @returns {any} */
export function fromTuning(t, text) {
  const v = t.verdict || {}, held = /^WHAT HOLDS IT UP: (.+)$/m.exec(text || ''), rows = (t.rows || []).map((/** @type {any} */ r) => ({
    id: r.trial.id, label: r.trial.label, batch: r.trial.batch, workers: r.trial.workers, frames_s: r.rate, note: r.note, gpu_mb: r.gpu_mb, startup_s: r.startup_s, ...(r.load || {}) }));
  const now = rows.find((/** @type {any} */ r) => r.id === 'now') || {};
  return { schema: 'gtwb.performance/1', kind: 'tune', old: true, settings: { batch: now.batch, workers: now.workers, threads: t.threads },
    ...(v.base ? { speed: { frames_s: v.base, gpu_pct: now.gpu_pct } } : {}),
    answer: { limit: 'unknown', sentence: held ? `The limit: ${held[1]}` : 'Tune gave no answer about the limit.', sure: false, doubts: ['this Tune is from a version that did not look inside the evaluator'] },
    next: [{ text: 'Start Tune again with this version: at its end it looks inside and names the code that takes the time.', set: { NIGHT_MODE: 'tune' } }],
    trials: { rows, base: v.base, limit: v.limit, noise: v.noise, disk_gain: v.disk } };
}

/** The function chart: one row per depth, widths as shares of ``root``. ``at`` = the names from the top to the part that is shown.
 * @param {Fn[]} tree @param {string[]} at @param {number} [least] smaller shares are left out @returns {{boxes: Box[], depth: number, total: number}} */
export function boxesOf(tree, at, least = 0.002) {
  /** @type {Fn} */ let root = { name: 'one batch', self_ms: 0, total_ms: tree.reduce((a, t) => a + t.total_ms, 0), children: tree };
  let kind = '';
  for (const name of at) {
    const next = root.children.find((c) => c.name === name);
    if (!next) break;
    kind = kind || next.kind || '';
    root = next;
  }
  /** @type {Box[]} */ const boxes = [];
  let depth = 0;
  const walk = (/** @type {Fn} */ node, /** @type {number} */ x, /** @type {number} */ d, /** @type {string} */ k, /** @type {string[]} */ path) => {
    const w = root.total_ms ? node.total_ms / root.total_ms : 0;
    if (w < least) return;
    depth = Math.max(depth, d + 1);
    boxes.push({ x, w, depth: d, node, kind: k, path });
    let left = x;
    for (const c of node.children) { walk(c, left, d + 1, k || c.kind || '', [...path, c.name]); left += root.total_ms ? c.total_ms / root.total_ms : 0; }
  };
  walk(root, 0, 0, kind, at);
  return { boxes, depth, total: root.total_ms };
}

/** Stages of two reports beside each other, per frame (the batches can differ). @param {any} a before @param {any} b after
 * @returns {{name: string, kind: string, before: number | null, after: number | null, diff: number | null}[]} */
export function compareStages(a, b) {
  const per = (/** @type {any} */ d) => new Map((d.batch ? d.batch.stages : []).map((/** @type {any} */ s) => [s.name, { ms: s.ms / d.batch.size, kind: s.kind }]));
  const x = per(a), y = per(b);
  return [...new Set([...x.keys(), ...y.keys()])].map((name) => {
    const p = x.get(name), q = y.get(name);
    return { name, kind: (q || p).kind, before: p ? p.ms : null, after: q ? q.ms : null, diff: (q ? q.ms : 0) - (p ? p.ms : 0) };
  }).sort((r, s) => Math.max(s.before || 0, s.after || 0) - Math.max(r.before || 0, r.after || 0));
}

/** A round upper end for a scale. @param {number} v */
export function top(v) {
  if (!(v > 0)) return 1;
  const e = 10 ** Math.floor(Math.log10(v)), m = v / e;
  return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * e;
}

/** A line in a box of 100 x 100; gaps where nothing was measured. @param {any[][]} rows @param {number} column @param {number} max @returns {string} */
export function linePath(rows, column, max) {
  const from = rows[0][0], span = rows[rows.length - 1][0] - from || 1;
  let d = '', pen = false;
  for (const r of rows) {
    if (typeof r[column] !== 'number') { pen = false; continue; }
    d += `${pen ? 'L' : 'M'}${((100 * (r[0] - from)) / span).toFixed(2)} ${(100 - (100 * Math.min(max, r[column])) / max).toFixed(2)}`;
    pen = true;
  }
  return d;
}

/** The report as text, for a colleague or an AI assistant. @param {any} d @param {string} run */
export function asText(d, run) {
  const s = d.settings || {}, sp = d.speed || {}, out = [`# Performance report: ${KIND_OF_RUN[d.kind] || d.kind} ${run}`, '',
    `**${d.answer.sentence}** ${d.answer.sure ? '(measured)' : '(likely)'}`, ...d.answer.doubts.map((/** @type {string} */ x) => `- not sure: ${x}`), '',
    `Workbench ${d.version || '?'}, config ${s.config || '?'}, batch ${s.batch ?? '?'}, ${s.workers ?? '?'} loader processes, lighter main process ${s.lean === undefined ? '?' : s.lean ? 'on' : 'off'}, ${s.threads ?? '?'} processor threads.`,
    `Speed: ${n(sp.frames_s, 1)} frames/s, GPU busy ${n(sp.gpu_pct)} %${sp.frame_ms ? `, ${n(sp.frame_ms, 1)} ms per frame` : ''}.`];
  if (d.capacity) out.push('', '## How fast each part could be', ...d.capacity.map((/** @type {any} */ c) => `- ${WHO[c.who]}: ${c.at_least ? 'at least ' : ''}${n(c.frames_s, 1)} frames/s`));
  if (d.batch) out.push('', `## One batch (${d.batch.size} frames, ${ms(sp.batch_ms)}, mean of ${d.batch.counted})`, '| Stage | Kind | ms | Share |', '|---|---|---|---|', ...d.batch.stages.map((/** @type {any} */ x) => `| ${x.name} | ${x.kind} | ${n(x.ms, 1)} | ${pct(x.share)} |`));
  if (d.functions) out.push('', '## Functions (own time, ms per batch; stage totals are exact, the split is sampled)', '| Function | In stage | ms | Share | Mostly in the call |', '|---|---|---|---|---|',
    ...d.functions.top.map((/** @type {any} */ f) => `| ${f.name} | ${f.stage} | ${n(f.ms, 1)} | ${pct(f.share)} | ${f.call ? `${f.call} (${n(f.call_ms, 1)} ms)` : ''} |`));
  if (d.blocks && d.blocks.length) out.push('', '## Blocks of the model (measured one by one; a.b is a part of a)', ...d.blocks.slice(0, 15).map((/** @type {any} */ b) => `- ${b.name}: ${ms(b.ms)}`));
  if (d.trials) out.push('', '## Trials of Tune', ...d.trials.rows.map((/** @type {any} */ r) => `- ${r.label}: ${r.frames_s === null ? `no rate (${r.note})` : `${n(r.frames_s, 1)} frames/s, GPU ${n(r.gpu_pct)} %`}`));
  if (d.parts) out.push('', '## Parts of the run', ...d.parts.map((/** @type {any} */ p) => `- ${p.id}: start ${secs(p.startup_s)}, predictions ${secs(p.predict_s)}, all ${secs(p.total_s)}, ${p.frames ?? '?'} frames`));
  if (d.next.length) out.push('', '## Next', ...d.next.map((/** @type {any} */ x) => `- ${x.text}`));
  return `${out.join('\n')}\n`;
}
