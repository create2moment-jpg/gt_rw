// @ts-check
/**
 * Settings client (W25): one place for every tunable value in the browser.
 *  - `settings.get(key)` effective value (backend registry: default < solution < hardware (auto) < config/*.toml < user file <
 *    env GTWB_<KEY> < per-run override); frontend-only keys come from core/settingsSchema.js.
 *  - `settings.on(prefix, fn)` live change notification (fn(key, value)); returns an unsubscribe function.
 *  - `put(values, {run})`, `reset(...)`, `useAuto(keys)`, `exportDoc()`, `importDoc(doc)` -> /api/settings.
 * In mock mode (no backend) values persist in localStorage only.
 */
import { FRONTEND_SETTINGS, frontendDefaults } from './settingsSchema.js';

const LS_KEY = 'gtwb.settings.local';

export class SettingsClient {
  constructor() {
    /** @type {Record<string, any>} */
    this.values = frontendDefaults();
    /** @type {any} last GET /api/settings body */
    this.doc = null;
    /** @type {any} */
    this.client = null;
    /** @type {string | null} */
    this.run = null;
    this.local = false;
    /** @type {Array<{prefix: string, fn: (key: string, value: any) => void}>} */
    this.subs = [];
    /** @type {Record<string, any>} values a layout (layouts/manager.js) puts over the user's settings; never saved */
    this.overlay = {};
    /** @type {Record<string, any>} effective values without the overlay */
    this.base = frontendDefaults();
  }

  /** @param {any} client ApiClient @param {{run?: string | null}} [o] */
  async init(client, o = {}) {
    this.client = client;
    this.run = o.run ?? null;
    this.local = !client || client.mode !== 'api' || client.unreachable;
    if (this.local) {
      this._apply(this._localDoc(), false);
      return this;
    }
    try {
      await client._send('POST', '/api/settings/schema', undefined, { settings: FRONTEND_SETTINGS }, 'json');
      await this.refresh();
    } catch (e) {
      console.warn('settings: backend not available, using defaults', e);
      this.local = true;
      this._apply(this._localDoc(), false);
    }
    return this;
  }

  /** Tell the backend the browser-only settings again (after a reconnect or a backend restart it forgets them). */
  async registerSchema() {
    if (this.local || !this.client) return;
    await this.client._send('POST', '/api/settings/schema', undefined, { settings: FRONTEND_SETTINGS }, 'json');
  }

  _localDoc() {
    /** @type {Record<string, any>} */
    let stored = {};
    try { stored = JSON.parse(localStorage.getItem(LS_KEY) || '{}') || {}; } catch { stored = {}; }
    const settings = FRONTEND_SETTINGS.map((s) => {
      const has = Object.prototype.hasOwnProperty.call(stored, s.key);
      return { ...s, label: s.label || s.key, value: has ? stored[s.key] : s.default, source: has ? 'user' : 'default', layers: { default: s.default, ...(has ? { user: stored[s.key] } : {}) }, modified: has, origin: 'frontend' };
    });
    return { settings, groups: null, layers: ['default', 'user'], local: true, user_file: 'browser localStorage' };
  }

  async refresh() {
    if (this.local) { this._apply(this._localDoc(), true); return this.doc; }
    const q = this.run ? `?run=${encodeURIComponent(this.run)}` : '';
    const doc = await this.client._send('GET', `/api/settings${q}`, undefined, undefined, 'json');
    this._apply(doc, true);
    return doc;
  }

  /** @param {string | null} run */
  async setRun(run) {
    if (run === this.run) return;
    this.run = run;
    if (!this.local) await this.refresh().catch(() => {});
  }

  /** @param {any} doc @param {boolean} notify */
  _apply(doc, notify) {
    const prev = this.values;
    /** @type {Record<string, any>} */
    const next = { ...frontendDefaults() };
    for (const r of (doc && doc.settings) || []) next[r.key] = r.value;
    this.doc = doc;
    this.base = next;
    this.values = { ...next, ...this.overlay };
    if (notify) this._notify(prev, this.values);
  }

  /** @param {Record<string, any>} prev @param {Record<string, any>} next */
  _notify(prev, next) {
    for (const k of Object.keys(next)) {
      if (JSON.stringify(prev[k]) === JSON.stringify(next[k])) continue;
      for (const s of this.subs.slice()) if (k.startsWith(s.prefix)) {
        try { s.fn(k, next[k]); } catch (e) { console.error('settings listener', e); }
      }
    }
  }

  /** Values a layout puts over the user's settings (live, not saved). Listeners hear every key that changes. @param {Record<string, any>} values */
  setOverlay(values) {
    const prev = this.values;
    this.overlay = { ...values };
    this.values = { ...this.base, ...this.overlay };
    this._notify(prev, this.values);
  }

  /** @param {string} key @param {any} [fallback] */
  get(key, fallback) {
    const v = this.values[key];
    return v === undefined ? fallback : v;
  }

  /** @param {string} prefix @param {(key: string, value: any) => void} fn */
  on(prefix, fn) {
    const e = { prefix, fn };
    this.subs.push(e);
    return () => { this.subs = this.subs.filter((x) => x !== e); };
  }

  /** Rows of the merged schema (Settings tab). */
  rows() { return (this.doc && this.doc.settings) || []; }

  /** @param {Record<string, any>} values @param {{run?: string | null}} [o] */
  async put(values, o = {}) {
    if (this.local) {
      /** @type {Record<string, any>} */
      let stored = {};
      try { stored = JSON.parse(localStorage.getItem(LS_KEY) || '{}') || {}; } catch { stored = {}; }
      Object.assign(stored, values);
      try { localStorage.setItem(LS_KEY, JSON.stringify(stored)); } catch { /* private mode */ }
      this._apply(this._localDoc(), true);
      return { ok: true, saved: Object.keys(values), restart_required: [], reload_required: [] };
    }
    const rep = await this.client._send('PUT', '/api/settings', undefined, { values, run: o.run || undefined }, 'json');
    if (rep && rep.settings) this._apply(o.run && o.run !== this.run ? this.doc : rep.settings, true);
    if (o.run && o.run === this.run) await this.refresh();
    return rep;
  }

  /** @param {{keys?: string[], group?: string, all?: boolean, run?: string | null}} what */
  async reset(what) {
    if (this.local) {
      /** @type {Record<string, any>} */
      let stored = {};
      try { stored = JSON.parse(localStorage.getItem(LS_KEY) || '{}') || {}; } catch { stored = {}; }
      for (const s of FRONTEND_SETTINGS) {
        if (what.all || (what.keys || []).includes(s.key) || (what.group && s.group === what.group)) delete stored[s.key];
      }
      try { localStorage.setItem(LS_KEY, JSON.stringify(stored)); } catch { /* ignore */ }
      this._apply(this._localDoc(), true);
      return { ok: true };
    }
    const rep = await this.client._send('POST', '/api/settings/reset', undefined, { ...what, run: what.run || undefined }, 'json');
    if (rep && rep.settings && !what.run) this._apply(rep.settings, true);
    else await this.refresh();
    return rep;
  }

  /** "use auto" (hardware layer) @param {string[]} keys */
  async useAuto(keys) {
    const rep = await this.client._send('POST', '/api/settings/auto', undefined, { keys }, 'json');
    if (rep && rep.settings) this._apply(rep.settings, true);
    return rep;
  }

  async exportDoc() {
    if (this.local) {
      /** @type {Record<string, any>} */
      let stored = {};
      try { stored = JSON.parse(localStorage.getItem(LS_KEY) || '{}') || {}; } catch { stored = {}; }
      return { schema: 'gtwb.settings.export/1', values: stored, run_overrides: {}, auto: [] };
    }
    return this.client._send('GET', '/api/settings/export', undefined, undefined, 'json');
  }

  /** @param {any} doc @param {'merge' | 'replace'} [mode] */
  async importDoc(doc, mode = 'merge') {
    if (this.local) return this.put((doc && doc.values) || {});
    const rep = await this.client._send('POST', '/api/settings/import', undefined, { ...doc, mode }, 'json');
    if (rep && rep.settings) this._apply(rep.settings, true);
    return rep;
  }
}

/** The app-wide instance (main.js calls init). */
export const settings = new SettingsClient();

/**
 * Pure: group rows for the Settings tab with a search filter (key, label, description, value).
 * @param {any[]} rows @param {Array<{id: string, title: string}>} groups @param {string} q
 */
export function groupRows(rows, groups, q) {
  const needle = (q || '').trim().toLowerCase();
  const match = (/** @type {any} */ r) => !needle || [r.key, r.label, r.description, r.group, JSON.stringify(r.value), r.source].join(' ').toLowerCase().includes(needle)
    || (needle === 'modified' && r.modified) || (needle === 'auto' && r.auto);
  const order = (groups || []).map((g) => g.id);
  /** @type {Map<string, any[]>} */
  const by = new Map();
  for (const r of rows) {
    if (!match(r)) continue;
    if (!by.has(r.group)) by.set(r.group, []);
    /** @type {any[]} */ (by.get(r.group)).push(r);
  }
  const ids = Array.from(by.keys()).sort((a, b) => (order.indexOf(a) === -1 ? 99 : order.indexOf(a)) - (order.indexOf(b) === -1 ? 99 : order.indexOf(b)));
  return ids.map((id) => ({ id, title: (groups || []).find((g) => g.id === id)?.title || id, rows: /** @type {any[]} */ (by.get(id)).sort((a, b) => a.key.localeCompare(b.key)) }));
}

/**
 * Pure: parse a form value for a schema row (strings from inputs). Throws Error with a message on invalid input.
 * @param {any} row @param {any} raw
 */
export function parseInput(row, raw) {
  if (row.type === 'bool') return raw === true || raw === 'true' || raw === 'on';
  if ((raw === '' || raw === null) && row.nullable) return null;
  if (row.type === 'int' || row.type === 'float') {
    const v = Number(raw);
    if (raw === '' || !Number.isFinite(v)) throw new Error('not a number');
    if (row.type === 'int' && !Number.isInteger(v)) throw new Error('not an integer');
    if (row.min !== undefined && row.min !== null && v < row.min) throw new Error(`below ${row.min}`);
    if (row.max !== undefined && row.max !== null && v > row.max) throw new Error(`above ${row.max}`);
    return v;
  }
  if (row.type === 'list') {
    const s = String(raw).trim();
    const xs = s ? s.split(',').map((x) => x.trim()).filter(Boolean) : [];
    const items = row.items === 'str' || !row.items ? xs : xs.map((x) => { const v = Number(x); if (!Number.isFinite(v)) throw new Error(`${x} is not a number`); return v; });
    if (row.lengths && !row.lengths.includes(items.length)) throw new Error(`needs ${row.lengths.join(' or ')} items`);
    return items;
  }
  if (row.type === 'enum' && row.choices && !row.choices.map(String).includes(String(raw))) throw new Error('not a choice');
  if (row.type === 'enum') return row.choices.find((/** @type {any} */ c) => String(c) === String(raw));
  return String(raw);
}

/** Pure: plain-words source of a row (Settings tab). @param {any} r */
export function sourceText(r) {
  if (r.auto) return `auto: ${r.auto_reason || 'hardware'}`;
  switch (r.source) {
    case 'default': return 'default';
    case 'hardware': return `auto: ${r.auto_reason || 'hardware'}`;
    case 'solution': return 'the active solution';
    case 'repo': return r.repo ? `${r.repo.file}` : 'config/*.toml';
    case 'user': return r.store === 'cache_root' ? 'user (cache settings.json)' : 'user file';
    case 'env': return `env ${(r.layers && r.layers.env_var) || r.env_var}`;
    case 'run': return 'this run';
    default: return String(r.source);
  }
}
