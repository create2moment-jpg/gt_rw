// @ts-check
/**
 * Run Control, calm form: which command opens first, which commands the picker shows at the top, and which fields stay in sight. Everything
 * else is folded; a fold names the values in it that differ from their default, so nothing unusual is hidden. Pure logic (launcher.js draws it).
 */
import { changedParams } from './launcher_logic.js';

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
 * The commands at the top of the picker: the last started ones, newest first, then the suggested ones.
 * @param {LCommand[]} cmds @param {number} [max] @returns {{label: string, commands: LCommand[]}}
 */
export function topCommands(cmds, max = 3) {
  const at = (/** @type {LCommand} */ c) => Number(/** @type {any} */ (c).last_at) || 0;
  const used = visible(cmds).filter((c) => at(c) > 0).sort((a, b) => at(b) - at(a));
  const more = SUGGESTED.map((id) => visible(cmds).find((c) => c.id === id)).filter((c) => !!c && !used.includes(c));
  return { label: used.length ? 'Recently used' : 'Suggested', commands: /** @type {LCommand[]} */ ([...used, ...more]).slice(0, max) };
}

/** The command the tab opens with: the last started one, else a suggested one, else the first. @param {LCommand[]} cmds @returns {string} */
export function firstCommand(cmds) {
  const c = topCommands(cmds, 1).commands[0] || visible(cmds)[0] || (cmds || [])[0];
  return c ? c.id : '';
}

/**
 * Split the plain fields of a form: ``main`` stays in sight, ``options`` is folded. A required field is never folded.
 * @param {any[]} params @returns {{main: any[], options: any[]}}
 */
export function splitFields(params) {
  if (params.length <= SHORT_FORM) return { main: params, options: [] };
  const isMain = (/** @type {any} */ p) => p.required || MAIN_KINDS.has(p.kind) || MAIN_ROLES.has(p.role) || /_FRAMES$/.test(p.name) && p.kind === 'int';
  return { main: params.filter(isMain), options: params.filter((p) => !isMain(p)) };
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
