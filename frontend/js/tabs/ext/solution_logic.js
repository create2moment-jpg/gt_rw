// @ts-check
/** Pure logic of the Solution page (solution.js). */

/** A file id from a title: lower case, digits and _ (backend solutions/model.py ID_RE). @param {string} title */
export function idFromTitle(title) {
  const s = String(title || '').toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^[_0-9]+|_+$/g, '').slice(0, 48);
  return s.replace(/_+$/, '');
}

/** One line for a setting value. @param {any} v */
export function valueText(v) {
  if (v === null || v === undefined) return 'off';
  if (v === true) return 'on';
  if (v === false) return 'off';
  if (Array.isArray(v)) return v.length ? v.join(', ') : '(empty list)';
  return v === '' ? '(empty)' : String(v);
}

/** Where a value comes from, in words. @param {string} source */
export function sourceLabel(source) {
  return /** @type {Record<string, string>} */ ({ default: 'default', solution: 'solution', hardware: 'auto (hardware)', repo: 'config/*.toml', user: 'your setting', env: 'environment' })[source] || String(source);
}

/**
 * Settings by plugin. `changed`: only values that are not a default. `q` searches key, label and plugin.
 * @param {any[]} config @param {{changed?: boolean, q?: string}} [o]
 * @returns {{plugin: string, rows: any[]}[]}
 */
export function configGroups(config, o = {}) {
  const needle = (o.q || '').trim().toLowerCase();
  /** @type {Map<string, any[]>} */ const by = new Map();
  for (const c of config || []) {
    if (o.changed && (c.source === 'default' || c.source === 'hardware')) continue;
    if (needle && !`${c.key} ${c.label} ${c.plugin}`.toLowerCase().includes(needle)) continue;
    if (!by.has(c.plugin)) by.set(c.plugin, []);
    /** @type {any[]} */ (by.get(c.plugin)).push(c);
  }
  return [...by.entries()].map(([plugin, rows]) => ({ plugin, rows }));
}

/** State badge of a plugin row. @param {any} p @returns {{text: string, kind: string}} */
export function pluginState(p) {
  if (p.state === 'error') return { text: 'error', kind: 'fp' };
  if (p.state === 'disabled') return { text: 'off', kind: 'neutral' };
  return { text: 'on', kind: 'tp' };
}

/** Plugins with trouble first, then the ones that can be switched, then the fixed ones; by id. @param {any[]} plugins */
export function sortPlugins(plugins) {
  const rank = (/** @type {any} */ p) => (p.state === 'error' ? 0 : p.required ? 2 : 1);
  return [...(plugins || [])].sort((a, b) => rank(a) - rank(b) || String(a.id).localeCompare(String(b.id)));
}
