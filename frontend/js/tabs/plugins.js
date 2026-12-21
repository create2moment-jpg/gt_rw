// @ts-check
/**
 * Plugins and the tab table (backend: gtdebug_backend/plugins, GET /api/plugins). At start the shell calls applyPlugins() once, before the
 * sidebar and the router are built: tabs of a switched-off plugin leave the table, tabs of installed / local plugins are added. When the
 * backend does not answer (mock mode, an older backend) the table stays as it is.
 *
 * A plugin tab is a module `static/<module>` of the plugin's package with the contract of every tab: mount(root, ctx) => {unmount()}.
 * It is always loaded from this page's own origin and only from the route of that plugin, whatever the listing says.
 */
import { h } from '../core/util.js';
import { SECTIONS, TABS, TAB_IDS } from './registry.js';

/** Version of the `ctx` a tab gets (ctx.api_version). Additions raise the minor, removals and changes the major. */
export const CTX_API_VERSION = '1.0';

const PLUGIN_ID = /^[a-z][a-z0-9_]{0,31}(\.[a-z][a-z0-9_]{0,31}){0,3}$/;
const TAB_ID = /^[a-z][a-z0-9_-]{0,31}$/;
const MODULE = /^[A-Za-z0-9_][A-Za-z0-9_-]*(\/[A-Za-z0-9_][A-Za-z0-9_-]*)*\.js$/;

/** Tab id -> plugin id, for the tabs that are switched off. @type {Map<string, string>} */
const offTabs = new Map();

/** URL of a browser file of a plugin, or null when a part is not allowed. @param {unknown} pluginId @param {unknown} module */
export function pluginUrl(pluginId, module) {
  return typeof pluginId === 'string' && typeof module === 'string' && PLUGIN_ID.test(pluginId) && MODULE.test(module)
    ? `/plugins/${pluginId}/static/${module}` : null;
}

/** Two letters for the collapsed sidebar. @param {string} label */
const shortOf = (label) => (label.replace(/[^A-Za-z0-9]/g, '').slice(0, 2) || '??').toUpperCase();

/**
 * Tab definition of a plugin tab, or null when the row is not usable.
 * @param {string} pluginId @param {any} t row of `tabs` in GET /api/plugins
 * @returns {import('./registry.js').TabDef | null}
 */
export function pluginTab(pluginId, t) {
  const url = pluginUrl(pluginId, t && t.module);
  if (!url || typeof t.id !== 'string' || !TAB_ID.test(t.id) || !t.label || !SECTIONS.some((s) => s.id === t.section)) return null;
  const label = String(t.label);
  return {
    id: t.id, section: t.section, label, short: shortOf(label), key: '', title: String(t.title || label),
    needs: Array.isArray(t.needs) ? t.needs.map(String) : [], load: () => import(url),
  };
}

/**
 * Bring the tab table in line with the plugin listing (changes `tabs`, `ids` and `off` in place).
 * @param {any} doc answer of GET /api/plugins
 * @param {{tabs?: import('./registry.js').TabDef[], ids?: string[], off?: Map<string, string>, external?: boolean}} [o] external: false = do
 *   not add plugin tabs (the page talks to a backend on another origin, whose plugin files this origin does not serve)
 * @returns {{added: string[], removed: string[]}}
 */
export function applyPlugins(doc, { tabs = TABS, ids = TAB_IDS, off = offTabs, external = true } = {}) {
  /** @type {{added: string[], removed: string[]}} */ const out = { added: [], removed: [] };
  for (const p of doc && Array.isArray(doc.plugins) ? doc.plugins : []) {
    for (const t of p && Array.isArray(p.tabs) ? p.tabs : []) {
      if (!t) continue;
      if (p.origin === 'builtin' || !t.module) {      // a tab the page already has (a plugin of the repository owns its switch only)
        const i = p.state === 'disabled' ? tabs.findIndex((x) => x.id === t.id) : -1;
        if (i < 0) continue;
        tabs.splice(i, 1);
        off.set(t.id, String(p.id));
        out.removed.push(t.id);
      } else if (p.usable === true && external) {
        const def = pluginTab(p.id, t);
        if (!def || off.has(def.id) || tabs.some((x) => x.id === def.id)) continue;   // a plugin never replaces a tab
        tabs.push(def);
        out.added.push(def.id);
      } else if (p.state === 'disabled' && typeof t.id === 'string' && !tabs.some((x) => x.id === t.id)) {
        off.set(t.id, String(p.id));
      }
    }
  }
  ids.splice(0, ids.length, ...tabs.map((t) => t.id));
  return out;
}

/** Plugin a switched-off tab belongs to, or null. @param {string} tabId */
export function offPlugin(tabId) {
  return offTabs.get(tabId) || null;
}

/** Ids the router accepts: the tabs, and the switched-off ones (their URL shows offCard, not another tab). */
export function routableTabs(ids = TAB_IDS, off = offTabs) {
  return [...ids, ...off.keys()];
}

/** What a link to a tab of a switched-off plugin shows. @param {string} plugin @param {() => void} openSolution */
export function offCard(plugin, openSolution) {
  return h('div', { class: 'empty', 'data-plugin-off': plugin },
    h('p', null, `This tab belongs to the plugin ${plugin}, which is switched off.`),
    h('p', null, 'To use it, switch the plugin on in Solution and reload the page.'),
    h('button', { type: 'button', class: 'btn btn-primary', onclick: openSolution }, 'Open Solution'));
}
