// @ts-check
/**
 * Run Control "Recent setups" (owner request 2026-12-06): pure logic, no DOM, no fetch
 * (tests/frontend/test_launcher_setups.js). A setup is the combination config + checkpoint + source + local data root
 * (with the split and split SHAs last used with it) that a Start used; the backend lists them per command
 * (GET setups?command=) and this module decides what Load fills into a form.
 */
import { replacedBy, withConfig } from './launcher_logic.js';

/**
 * @typedef {{id: string, config: string, checkpoint: string, checkpoint_role?: boolean, source: string, data_root: string, split: string, split_sha: string,
 *   commands: string[], first_at: number, last_at: number, uses: number, pinned: boolean,
 *   scene?: string, status?: {checkpoint?: string, data_root?: string, scene?: string}, fits?: boolean, why?: string, applies?: string[]}} Setup
 * @typedef {import('./launcher_logic.js').LCommand} LCommand
 */

export const SOURCE_NAMES = /** @type {Record<string, string>} */ ({ remote: 'Azure (remote)', local: 'Local folder', mirror: 'Mirror', scene: 'Recording (.scene)' });
const SOURCE_CHOICES = Object.keys(SOURCE_NAMES);
const CONFIG_RE = /^[A-Za-z0-9_.-]{1,200}$/;

/** The parameter of each role in a command (config, checkpoint, source, split, data_root, split_sha, preset).
 * @param {LCommand} cmd @returns {Record<string, any>} */
export function roleParams(cmd) {
  /** @type {Record<string, any>} */ const out = {};
  for (const p of (cmd && cmd.params) || []) {
    const role = /** @type {any} */ (p).role;
    if (role && !out[role]) out[role] = p;
    if (p.kind === 'preset' && !out.preset) out.preset = p;
  }
  return out;
}

/** Does the command have a Recent strip: a config or a checkpoint of its own. @param {LCommand} cmd */
export function hasSetups(cmd) {
  const r = roleParams(cmd);
  return !!(r.config || r.checkpoint);
}

/**
 * What Load fills into the form of ``cmd``. Never fills a checkpoint / data folder that no longer exists, a source
 * the command does not offer or a split it does not list; each skipped part says why. A chosen preset is switched
 * off when the setup fills a field the preset replaces (the setup is a config, not a preset). An empty checkpoint
 * means two things: the command had a checkpoint field and used the env.local.sh default (``checkpoint_role``: the field
 * is set to empty), or it had none (the field is left alone). With ``opts.auto`` (the form opens with the last setup,
 * nobody asked) an advanced checkpoint field is never filled: its empty value has a run-specific meaning (Head-only
 * re-run: the checkpoint of the full run).
 * @param {LCommand} cmd @param {Record<string, string>} values @param {Setup} setup @param {{auto?: boolean}} [opts]
 * @returns {{values: Record<string, string>, filled: {role: string, name: string}[], skipped: {role: string, why: string}[], notes: string[]}}
 */
export function applySetup(cmd, values, setup, opts = {}) {
  const r = roleParams(cmd);
  const v = r.config && setup.config ? { ...withConfig(cmd, values, setup.config) } : { ...values };
  /** @type {{role: string, name: string}[]} */ const filled = [];
  /** @type {{role: string, why: string}[]} */ const skipped = [];
  /** @type {string[]} */ const notes = [];
  const st = setup.status || {};
  /** @param {string} role @param {string} value */
  const put = (role, value) => { v[r[role].name] = value; filled.push({ role, name: r[role].name }); };
  if (r.config && setup.config) put('config', setup.config);
  if (r.checkpoint && !(opts.auto && r.checkpoint.advanced) && (setup.checkpoint || setup.checkpoint_role)) {
    if (setup.checkpoint && st.checkpoint === 'missing') skipped.push({ role: 'checkpoint', why: 'the file no longer exists' });
    else put('checkpoint', setup.checkpoint || '');
  }
  if (r.source && setup.source) {
    if ((r.source.choices || []).includes(setup.source)) put('source', setup.source);
    else skipped.push({ role: 'source', why: `${cmd.title} has no ${SOURCE_NAMES[setup.source] || setup.source} source` });
  }
  const effective = r.source ? (filled.some((f) => f.role === 'source') ? setup.source : v[r.source.name]) : setup.source;
  if (r.data_root && setup.source === 'local' && effective === 'local') {
    if (setup.data_root && st.data_root === 'missing') skipped.push({ role: 'data_root', why: 'the folder no longer exists' });
    else put('data_root', setup.data_root);
  }
  if (r.scene_file && setup.source === 'scene' && setup.scene && effective === 'scene') {
    if (st.scene === 'missing') skipped.push({ role: 'scene_file', why: 'the recording no longer exists' });
    else put('scene_file', setup.scene);
  }
  if (r.split && setup.split) {
    const choices = r.split.choices || [];
    if (!choices.length || choices.includes(setup.split)) put('split', setup.split);
    else skipped.push({ role: 'split', why: `${cmd.title} does not offer split ${setup.split}` });
  }
  if (r.split_sha) put('split_sha', setup.split_sha || '');
  if (r.preset && String(v[r.preset.name] || '').trim() && (r.preset.replaces || []).some((/** @type {string} */ n) => filled.some((f) => f.name === n))) {
    v[r.preset.name] = '';
    notes.push('switched Use from Preset to Config');
  }
  return { values: v, filled, skipped, notes };
}

/**
 * Do the form's current values already equal what Load would fill (the row is marked as the current setup)? The
 * fields a chosen preset replaces are ignored. @param {LCommand} cmd @param {Record<string, string>} values @param {Setup} setup
 */
export function setupMatches(cmd, values, setup) {
  const locked = replacedBy(cmd, values);
  const r = applySetup(cmd, values, setup);
  const roles = r.filled.filter((f) => !locked[f.name]);
  return roles.length > 0 && roles.every((f) => String(values[f.name] ?? '') === r.values[f.name])
    && r.skipped.every((s) => s.role !== 'config' && s.role !== 'checkpoint');
}

/** @param {string} path @param {number} max the path with its middle replaced by an ellipsis when longer than max */
export function shortenMiddle(path, max = 44) {
  const s = String(path || '');
  if (s.length <= max) return s;
  const keep = max - 1;
  const tail = Math.ceil(keep * 0.6);
  return `${s.slice(0, keep - tail)}…${s.slice(s.length - tail)}`;
}

/** The row text of a setup: ``text`` (shortened) and ``title`` (everything, for the tooltip). @param {Setup} s */
export function setupLabel(s) {
  const src = s.source ? SOURCE_NAMES[s.source] || s.source : '';
  const ck = s.checkpoint ? shortenMiddle(s.checkpoint) : '';
  const root = s.source === 'local' && s.data_root ? shortenMiddle(s.data_root, 32)
    : s.source === 'scene' && s.scene ? shortenMiddle(s.scene, 32) : '';
  const text = [s.config, ck, src && root ? `${src}: ${root}` : src].filter(Boolean).join(' · ');
  const full = [`config: ${s.config || '(none)'}`, s.checkpoint ? `checkpoint: ${s.checkpoint}`
    : s.checkpoint_role ? 'checkpoint: (empty: the default of env.local.sh; Load clears the field)' : 'checkpoint: (none: not used by the command)',
    `source: ${src || '(not recorded)'}`, s.source === 'local' ? `data root: ${s.data_root || "(the config's local path)"}` : '',
    s.source === 'scene' ? `recording: ${s.scene || '(none)'}` : '',
    s.split ? `split: ${s.split}` : '', s.split_sha ? `split SHA: ${s.split_sha}` : ''].filter(Boolean).join('\n');
  return { text: text || '(empty setup)', title: full };
}

/**
 * The setup to put into an untouched form when it opens: the newest setup that fits the command and is newer than
 * this command's own last Start (never started = older). Not when the command's last Start used a preset, not for a
 * setup whose checkpoint no longer exists, and not for a command whose only field is an advanced checkpoint.
 * @param {LCommand} cmd @param {Record<string, string> | null | undefined} last the values of the command's last Start
 * @param {number | null | undefined} lastAt when that was @param {Setup[]} setups
 * @returns {Setup | null}
 */
export function pickDefault(cmd, last, lastAt, setups) {
  const r = roleParams(cmd);
  if (r.preset && last && String(last[r.preset.name] || '').trim()) return null;
  if (!r.config && r.checkpoint && r.checkpoint.advanced) return null;
  let best = /** @type {Setup | null} */ (null);
  for (const s of setups || []) {
    if (s.fits === false || !(s.last_at > 0) || (s.checkpoint && s.status?.checkpoint === 'missing')) continue;
    if (!best || s.last_at > best.last_at) best = s;
  }
  if (!best) return null;
  return typeof lastAt === 'number' && best.last_at <= lastAt ? null : best;
}

/**
 * Checkpoints to offer in a checkpoint field's dropdown: those of the recent setups (same config first), shared by
 * every command; files that no longer exist are left out. @param {any} p @param {Setup[]} setups @param {string} config
 */
export function checkpointSuggestions(p, setups, config) {
  if (!p || p.role !== 'checkpoint') return [];
  const rows = (setups || []).filter((s) => s.checkpoint && s.status?.checkpoint !== 'missing');
  const same = rows.filter((s) => s.config === config);
  const other = rows.filter((s) => s.config !== config);
  return [...new Set([...same, ...other].map((s) => s.checkpoint))];
}

/**
 * The body of POST setups/import from the browser's old localStorage value ``{config: source}`` (null when there is
 * nothing usable to move). @param {string | null | undefined} stored
 * @returns {{source_by_config: Record<string, string>} | null}
 */
export function migrationPayload(stored) {
  if (!stored) return null;
  let data;
  try { data = JSON.parse(stored); } catch { return null; }
  if (!data || typeof data !== 'object' || Array.isArray(data)) return null;
  /** @type {Record<string, string>} */ const out = {};
  for (const [cfg, src] of Object.entries(data)) {
    if (Object.keys(out).length >= 200) break;
    if (CONFIG_RE.test(cfg) && typeof src === 'string' && SOURCE_CHOICES.includes(src)) out[cfg] = src;
  }
  return Object.keys(out).length ? { source_by_config: out } : null;
}

/**
 * Do the form's values still equal what the last Load made of them? No = something else wrote into the form since (a checkpoint handed over by
 * another tab): "Loaded ..." is no longer true and its Undo would drop that value.
 * @param {{after?: Record<string, string>} | undefined} undo @param {Record<string, string>} values
 */
export function loadStands(undo, values) {
  const after = undo && undo.after;
  return !after || Object.keys(after).every((k) => values[k] === after[k]);
}

/** Age of a setup in words ("2 h ago"). @param {number} at seconds @param {number} now seconds */
export function setupAge(at, now) {
  const d = Math.max(0, now - at);
  if (d < 90) return 'just now';
  if (d < 5400) return `${Math.round(d / 60)} min ago`;
  if (d < 129600) return `${Math.round(d / 3600)} h ago`;
  return `${Math.round(d / 86400)} d ago`;
}
