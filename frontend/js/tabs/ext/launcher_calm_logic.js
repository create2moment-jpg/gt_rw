// @ts-check
/**
 * Run Control, calm form: which command opens first, which commands the picker shows at the top, and which fields stay in sight. Everything
 * else is folded; a fold names the values in it that differ from their default, so nothing unusual is hidden. The run card (runRows, rowText):
 * one line per thing a run is about, with its value; a click opens the editor. Also the search of the command list. Pure logic
 * (launcher.js, launcher_card.js and launcher_picker.js draw it).
 */
import { changedParams, fieldShown, modeOf, typedName } from './launcher_logic.js';
import { SOURCE_NAMES } from './launcher_setups_logic.js';
import { trainingText } from './training_run_logic.js';

/** @typedef {import('./launcher_logic.js').LCommand} LCommand */

/** Shown at the top (and opened first) while nothing was started yet, and to fill up a short history. */
export const SUGGESTED = ['eval_capture', 'sensors_local', 'scene_facts'];
/** Forms with at most this many fields are short enough: nothing is folded. */
export const SHORT_FORM = 7;
/** What a run is about: these kinds always stay in sight. */
const MAIN_KINDS = new Set(['preset', 'config', 'file', 'dir', 'path', 'run', 'split', 'sequences']);
const MAIN_ROLES = new Set(['source', 'config', 'checkpoint', 'data_root', 'split', 'scene_file']);

const visible = (/** @type {LCommand[]} */ cmds) => (cmds || []).filter((c) => !(/** @type {any} */ (c).hidden));

/**
 * The commands listed without a search. User mode: the daily ones (``daily`` of the command table) and every command used before; developer
 * mode, or a table without daily commands: all. It only decides what is shown; the backend's gates are the same.
 * @param {LCommand[]} cmds @param {boolean} developer @returns {LCommand[]}
 */
export function listedCommands(cmds, developer) {
  const all = visible(cmds);
  if (developer || !all.some((c) => /** @type {any} */ (c).daily)) return all;
  return all.filter((c) => { const x = /** @type {any} */ (c); return x.daily || x.used || x.last_at > 0; });
}

/**
 * The commands at the top of the picker: the last started ones, newest first, then the suggested ones. Debug commands have their own tab and are
 * started there: one of them must not become the form Run Control opens with.
 * @param {LCommand[]} cmds @param {number} [max] @returns {{label: string, commands: LCommand[]}}
 */
export function topCommands(cmds, max = 3) {
  const at = (/** @type {LCommand} */ c) => Number(/** @type {any} */ (c).last_at) || 0;
  const used = visible(cmds).filter((c) => at(c) > 0 && c.group !== 'Debug').sort((a, b) => at(b) - at(a));
  const more = SUGGESTED.map((id) => visible(cmds).find((c) => c.id === id)).filter((c) => !!c && !used.includes(c));
  return { label: used.length ? 'Recently used' : 'Suggested', commands: /** @type {LCommand[]} */ ([...used, ...more]).slice(0, max) };
}

/** The command the tab opens with: the last started one, else a suggested one, else the first. @param {LCommand[]} cmds @returns {string} */
export function firstCommand(cmds) {
  const c = topCommands(cmds, 1).commands[0] || visible(cmds)[0] || (cmds || [])[0];
  return c ? c.id : '';
}

/** Is this field one of those a run is about (never folded)? @param {any} p @returns {boolean} */
export function isMainField(p) {
  return !!(p.required || MAIN_KINDS.has(p.kind) || MAIN_ROLES.has(p.role) || (/_FRAMES$/.test(p.name) && p.kind === 'int'));
}

/**
 * Split the plain fields of a form: ``main`` stays in sight, ``options`` is folded. A required field is never folded.
 * @param {any[]} params @returns {{main: any[], options: any[]}}
 */
export function splitFields(params) {
  if (params.length <= SHORT_FORM) return { main: params, options: [] };
  return { main: params.filter(isMainField), options: params.filter((p) => !isMainField(p)) };
}

/** One value in words: "Keep point clouds: on", "Checkpoint: a.ckpt" (a path by its last part). @param {any} p @param {string} value */
export function valueText(p, value) {
  const x = String(value ?? '').trim();
  if (p.kind === 'bool') return `${p.label}: ${x === '1' ? 'on' : 'off'}`;
  if (p.kind === 'choice') {
    const i = (p.choices || []).indexOf(x);
    return `${p.label}: ${(p.labels && p.labels[i]) || x || 'empty'}`;
  }
  return `${p.label}: ${(/[\\/]/.test(x) ? x.split(/[\\/]/).filter(Boolean).pop() : x) || 'empty'}`;
}

/**
 * The text beside a closed fold: with ``all`` every value, else the ones that differ from their default ('' = all defaults).
 * @param {LCommand} cmd @param {any[]} params the fields inside @param {Record<string, string>} v @param {{all?: boolean, max?: number}} [o]
 */
export function foldSummary(cmd, params, v, o = {}) {
  const max = o.max ?? 3;
  const changed = new Set(changedParams(cmd, v));
  // an unset switch is '' or '0': the same thing
  const same = (/** @type {any} */ p) => p.kind === 'bool' && (v[p.name] === '1') === (p.default === '1');
  const list = params.filter((p) => o.all || (changed.has(p.name) && !same(p))).map((p) => valueText(p, v[p.name] ?? ''));
  return list.slice(0, max).join(' · ') + (list.length > max ? ` · ${list.length - max} more` : '');
}

// ------------------------------------------------------------------ the run card: one line per thing a run is about
/** @typedef {{key: string, label: string, params: any[]}} Row */

const DATA_ROLES = new Set(['source', 'data_root', 'scene_file', 'split', 'split_sha']);
const PATH_KINDS = new Set(['file', 'dir', 'path', 'python']);

/**
 * The lines of a command's card, in order: What to do, Config, Run name, Checkpoint, Data, Results store, Amount, every other main field, Profiling, Options (all
 * the rest). null = the command keeps the plain form (neither a Config nor a results store, or a Config | Preset choice). Every field shown
 * for these values is in exactly one line.
 * @param {LCommand} cmd @param {Record<string, string>} v @returns {Row[] | null}
 */
export function runRows(cmd, v) {
  const all = /** @type {any[]} */ (cmd.params || []);
  const model = all.some((p) => p.role === 'config');
  if (!(model || all.some((p) => p.role === 'store')) || all.some((p) => p.kind === 'preset')) return null;
  const row = (/** @type {string} */ key, label = '') => /** @type {Row} */ ({ key, label, params: [] });
  const mode = row('mode'), config = row('config'), runName = row('run_name'), checkpoint = row('checkpoint'), data = row('data', model ? 'Data' : 'Original data');
  const store = row('store', 'Results store'), amount = row('amount', 'Amount'), profile = row('profile', 'Profiling');
  const head = [mode, config, runName, checkpoint, data, store, amount];
  /** @type {Row[]} */ const own = [];
  /** @type {Row} */ const options = { key: 'options', label: 'Options', params: [] };
  for (const p of all) {
    if (!fieldShown(p, v)) continue;
    const plain = !p.advanced && !p.setting;
    if (p.role === 'config' || p.role === 'checkpoint' || p.role === 'training_run' || p.role === 'mode' || p.role === 'run_name') {
      const line = p.role === 'config' ? config : p.role === 'run_name' ? runName : p.role === 'mode' ? mode : checkpoint;
      if (!line.params.length) line.label = p.label;
      line.params.push(p);
    } else if (p.role === 'profile' && plain) profile.params.push(p);
    else if (p.role === 'store' || p.role === 'runs') store.params.push(p);
    else if (DATA_ROLES.has(p.role)) data.params.push(p);
    else if (plain && (p.kind === 'sequences' || (p.kind === 'int' && /_(FRAMES|SEQUENCES)$/.test(p.name)))) amount.params.push(p);
    else if (plain && p.kind !== 'bool' && isMainField(p)) own.push({ key: `p:${p.name}`, label: p.label, params: [p] });
    else options.params.push(p);
  }
  return [...head, ...own, profile, options].filter((r) => r.params.length > 0);
}

/** The last n parts of a path, '' for an empty one: "/m/run_1/a.ckpt" -> "run_1/a.ckpt". @param {string} path */
export function pathTail(path, n = 2) {
  return String(path || '').split(/[\\/]/).filter(Boolean).slice(-n).join('/');
}

/**
 * How much a run reads, in words: "1 sequence · 20 frames each". ``frames`` undefined = the command has no such field.
 * @param {string} sequences a number, names with commas, or '' (all) @param {string | undefined} frames
 */
export function amountText(sequences, frames) {
  const s = String(sequences ?? '').trim();
  const many = (/** @type {number} */ n, /** @type {string} */ word) => `${n} ${word}${n === 1 ? '' : 's'}`;
  const seq = !s ? 'all sequences' : /^\d+$/.test(s) ? many(Number(s), 'sequence') : many(s.split(',').filter((x) => x.trim()).length, 'named sequence');
  if (frames === undefined) return seq;
  const f = String(frames).trim();
  return `${seq} · ${f === '-1' ? 'all frames' : f ? `${f} ${f === '1' ? 'frame' : 'frames'} each` : 'default frames'}`;
}

/** What the Data line says. @param {any[]} params @param {(p: any) => string} val */
function dataText(params, val) {
  const of = (/** @type {string} */ role) => params.find((p) => p.role === role);
  const src = of('source'), scene = of('scene_file'), split = of('split'), sha = of('split_sha'), root = of('data_root');
  const from = src ? val(src) || 'remote' : '';
  const shas = sha ? val(sha).split(/[\s,;]+/).filter(Boolean) : [];
  return [from ? SOURCE_NAMES[from] || from : '', scene ? pathTail(val(scene), 1) : '', split ? val(split) : '',
    shas.length > 1 ? `${shas.length} SHAs` : shas.length ? `SHA ${shas[0].slice(0, 10)}` : '',
    root && val(root) && (!src || from === 'local') ? `folder ${pathTail(val(root), 1)}` : ''].filter(Boolean).join(' · ') || 'From the config';
}

/** The value of a field that has a line of its own. @param {any} p @param {string} x */
function ownText(p, x) {
  if (p.kind === 'bool') return x === '1' ? 'on' : 'off';
  if (!x) return 'Not set';
  if (p.kind === 'choice') return (p.labels && p.labels[(p.choices || []).indexOf(x)]) || x;
  return PATH_KINDS.has(p.kind) ? pathTail(x, 1) : x;
}

/**
 * What a closed line says: ``text``, everything as a tooltip (``title``), and what is wrong with it (``warn``, '' = nothing).
 * @param {LCommand} cmd @param {Row} row @param {Record<string, string>} v
 * @param {Record<string, string>} [warns] per field name: a problem found elsewhere (a file that is gone, a source without the split)
 * @returns {{text: string, title: string, warn: string}}
 */
export function rowText(cmd, row, v, warns = {}) {
  const val = (/** @type {any} */ p) => String(v[p.name] ?? '').trim();
  const ps = row.params, first = ps[0], x = val(first);
  const missing = ps.some((p) => p.required && !val(p));
  const scene = ps.find((p) => p.role === 'scene_file');
  const warn = missing ? 'Required' : scene && !val(scene) ? 'Choose a recording' : [...new Set(ps.map((p) => warns[p.name]).filter(Boolean))].join(' · ');
  const every = () => ps.map((p) => `${p.label}: ${val(p) || '(empty)'}`).join('\n');
  let text, title;
  if (missing && ps.length === 1) { text = 'Required'; title = first.help || ''; }
  else if (row.key === 'config') { text = x || 'Choose a config'; title = text; }
  else if (row.key === 'run_name') { text = x ? typedName(modeOf(cmd, v), x) : 'Not set'; title = text; }
  else if (row.key === 'checkpoint') {
    const tr = ps.find((p) => p.role === 'training_run'), run = tr ? val(tr) : '';
    text = run ? trainingText(run, x) : pathTail(x, 2) || (ps[0].labels || [])[0] || 'Default checkpoint';
    title = run ? every() : x || first.help || '';
  }
  else if (row.key === 'data') { text = dataText(ps, val); title = every(); }
  else if (row.key === 'amount') {
    const isSeq = (/** @type {any} */ p) => p.kind === 'sequences' || /_SEQUENCES$/.test(p.name);
    const seq = ps.filter(isSeq), frames = ps.find((p) => !isSeq(p));
    // a try of the scene facts without a number takes a few, not all
    const few = seq.length === 1 && !val(seq[0]) && /** @type {any[]} */ (cmd.params).some((p) => p.role === 'mode' && val(p) === 'try');
    text = few ? 'a few sequences' : seq.length === 1 && ps.length <= 2 ? amountText(val(seq[0]), frames ? val(frames) : undefined) : foldSummary(cmd, ps, v, { all: true, max: 3 });
    title = every();
  } else if (row.key === 'options') { text = foldSummary(cmd, ps, v, { max: 3 }) || 'Defaults'; title = foldSummary(cmd, ps, v, { max: 99 }); }
  else {
    const runs = ps.find((p) => p.role === 'runs');   // said only when it is not the usual one
    text = [ownText(first, x), runs && val(runs) && val(runs) !== runs.default ? ownText(runs, val(runs)) : ''].filter(Boolean).join(' · ');
    title = x;
  }
  return { text, title, warn };
}

/**
 * The field a problem of formProblems belongs to: the first message that starts with a field's label; of several labels the longest one
 * ("Split SHA(s): ..." is not about Split). @param {any[]} params @param {string[]} problems @returns {{param: any, message: string} | null}
 */
export function problemParam(params, problems) {
  for (const message of problems) {
    const hits = params.filter((p) => p.label && message.startsWith(p.label)).sort((a, b) => b.label.length - a.label.length);
    if (hits.length) return { param: hits[0], message };
  }
  return null;
}

/**
 * The checkpoints to offer as buttons: not the current one, no duplicates, in the given order.
 * @param {string[]} paths @param {string} current @returns {{path: string, name: string, dir: string}[]}
 */
export function checkpointChoices(paths, current, max = 5) {
  return [...new Set(paths)].filter((p) => p && p !== current).slice(0, max).map((path) => {
    const name = pathTail(path, 1);
    return { path, name, dir: path.slice(0, path.lastIndexOf(name)).replace(/[\\/]+$/, '') };
  });
}

// ------------------------------------------------------------------ search in the command list
/** What is searched, and how much a hit there counts. */
const SEARCHED = /** @type {[string, number][]} */ ([['title', 8], ['goal', 5], ['keywords', 4], ['group', 2], ['script', 2]]);
const wordsOf = (/** @type {any} */ s) => String(s || '').toLowerCase().split(/[^\p{L}\p{N}]+/u).filter(Boolean);

/**
 * The commands that match what was typed, best first. Every typed word must be somewhere in the title, the goal, the search words, the group
 * or the script name; the start of a word counts more than its middle, an early word of the title or goal more than a late one. Equal ones keep
 * the catalog's order. Nothing typed: every visible command. @param {LCommand[]} cmds @param {string} q @returns {LCommand[]}
 */
export function searchCommands(cmds, q) {
  const words = wordsOf(q);
  if (!words.length) return String(q || '').trim() ? [] : visible(cmds);
  /** @type {{c: LCommand, score: number}[]} */ const hits = [];
  for (const c of visible(cmds)) {
    const fields = SEARCHED.map(([name, weight]) => ({ weight, order: name === 'title' || name === 'goal', words: wordsOf(/** @type {any} */ (c)[name]) }));
    let score = 0;
    const all = words.every((w) => {
      let sum = 0;
      for (const f of fields) {
        const best = Math.max(0, ...f.words.map((x, i) => (x.startsWith(w) ? 1 : x.includes(w) ? 0.4 : 0) * (1 + (f.order ? 0.5 / (1 + i) : 0))));
        sum += f.weight * best;
      }
      score += sum;
      return sum > 0;
    });
    if (all) hits.push({ c, score });
  }
  return hits.sort((a, b) => b.score - a.score).map((x) => x.c);
}
