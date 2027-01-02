// @ts-check
/**
 * One central label map for the optional emoji prefixes (setting appearance.emoji = on). Unicode only; the emoji is
 * rendered in an aria-hidden span so screen readers read the plain label. `labelNode(id, text)` returns a node,
 * `labelText(id, text)` a string (for <option> / titles). Tabs use their tab id, actions an action id.
 */
import { h } from './util.js';

/** @type {Record<string, string>} */
export const EMOJI = {
  // tabs
  scorecard: '🏁', debug_runs: '🐞', gt_quality: '🩺', performance: '⏱️', overview: '🗺️', detections: '📦', investigation: '🔍', queries: '❓', 'learned-vs-tracked': '🧩', microscope: '🔬',
  attention: '👀', featuremaps: '🌡️', tracking: '🛤️', compare: '⚖️', sessions: '💾', docs: '📖', player: '🌫️', cohorts: '🧮', scenarios: '🛣️', insights: '💡',
  training: '📉', explain: '🎯', internals: '🔩', whatif: '🧪', recorder: '📼', trainprobe: '🎓', head_training: '🧠', resources: '🗄️',
  settings: '⚙️', solution: '🧰', diagnostics: '🩺', launcher: '🚀', aeb: '🛑', radar_attrs: '🛰️', negative_effects: '🧯', mf_bridge: '🧬', storage: '💽', refpoints: '📍',
  // actions
  inspect: '🔍', 'explain-fp': '🎯', 'what-if': '🧪', 'clear-cache': '🧹', pin: '📌', play: '⏯️', cameras: '📷',
  radar: '📡', lidar: '🌫️', advisories: '⚠️', fit: '🔲', reset: '↩️', export: '📤', import: '📥', selftest: '🧪',
  refresh: '🔄', search: '🔎', bookmark: '🔖', theme: '🌓', help: '❔', auto: '✨', undo: '↩️', cancel: '✖️',
  surround: '🧭', 'sensor-health': '🩻', 'display-health': '🖥️', ego: '🚗', 'gt-boxes': '📦',
};

let enabled = false;

/** @param {boolean} on */
export function setEmoji(on) { enabled = !!on; }
export function emojiOn() { return enabled; }

/** @param {string} id @param {string} text @param {boolean} [force] */
export function labelText(id, text, force) {
  const e = EMOJI[id];
  return (force ?? enabled) && e ? `${e} ${text}` : text;
}

/** @param {string} id @param {string} text @param {boolean} [force] */
export function labelNode(id, text, force) {
  const e = EMOJI[id];
  if (!((force ?? enabled) && e)) return document.createTextNode(text);
  return h('span', { class: 'lbl' }, h('span', { class: 'lbl-emoji', 'aria-hidden': 'true' }, e + ' '), text);
}
