// @ts-check
/**
 * Liveness, advisories and automatic adjustments in the browser (pure logic, tested; UI in
 * components/AdvisoryTray.js).
 *
 *  - HealthPoller: GET /api/health every ~2 s (setting advanced.health_poll_s), exponential backoff while the backend
 *    does not answer (no request storms), "unreachable" after 3 consecutive failures; advisories
 *    (GET /api/guard/advisories) are fetched only when the health says level != ok or carries a top advisory.
 *  - TrayModel: merges backend advisories (kind advisory | adjustment) with the client's own, newest severity first;
 *    resolved items disappear from the tray and stay in the history (Diagnostics tab).
 *  - predictClient(): client-side predictors (JS heap growth, long-task frequency, frame render time trending up,
 *    request timeouts, WebGL context loss, backend unreachable) with local actions.
 *  - LocalAdjuster: the browser half of guard.mode (advise | auto | auto_aggressive): lowers drawn points, shrinks the
 *    frame buffer, switches WebGL -> 2D on context loss, restores when the pressure is gone; same event model as the
 *    backend adjustments {what, from, to, why, when, revert_condition}; Pin (restores the configured value and
 *    leaves the knob alone; the server has no per-adjustment undo).
 */

export const SEVERITY = { critical: 3, warn: 2, info: 1 };
export const RESTART_HINT = 'ssh <user>@<host>, then in the workspace:  .venv/bin/python -I -B backend/run_backend.py '
  + '(see features/remote_access.md; the tunnel: ssh -N -L 8765:127.0.0.1:8765 <user>@<host>)';

// ================================================================================================ poller

export class HealthPoller {
  /** @param {{baseMs?: number, maxMs?: number, failThreshold?: number}} [o] */
  constructor(o = {}) {
    this.baseMs = o.baseMs ?? 2000;
    this.maxMs = o.maxMs ?? 30000;
    this.failThreshold = o.failThreshold ?? 3;
    this.fails = 0;
    /** @type {any} */ this.last = null;
    this.lastOkAt = 0;
  }

  get unreachable() { return this.fails >= this.failThreshold; }

  /** Record a poll result; returns the delay before the next poll. @param {boolean} ok @param {any} [health] */
  record(ok, health) {
    if (ok) {
      this.fails = 0;
      this.last = health;
      this.lastOkAt = Date.now();
      return this.baseMs;
    }
    this.fails++;
    return Math.min(this.maxMs, this.baseMs * 2 ** Math.min(this.fails, 10));
  }

  /** Should the advisories be fetched after this health answer? @param {any} health */
  wantAdvisories(health) {
    if (!health) return false;
    const g = health.guard || {};
    const lvl = health.level || g.level;
    return (lvl && lvl !== 'ok') || !!(health.top_advisory || health.advisory || health.advisories_count || g.top_advisory || g.advisories);
  }
}

// ================================================================================================ tray

/** @param {any} a */
const sev = (a) => SEVERITY[/** @type {keyof typeof SEVERITY} */ (a.severity)] || 1;

export class TrayModel {
  constructor() {
    /** @type {Map<string, any>} */ this.items = new Map();
    /** @type {any[]} */ this.history = [];
  }

  /**
   * Replace the current set (backend + client). Returns {added, resolved} ids.
   * @param {any[]} backend @param {any[]} client
   */
  update(backend, client) {
    /** @type {Map<string, any>} */
    const next = new Map();
    for (const a of [...(backend || []), ...(client || [])]) {
      if (!a || !a.id) continue;
      const prev = next.get(a.id);
      if (!prev || sev(a) > sev(prev)) next.set(a.id, { ...a, kind: a.kind || 'advisory', first_seen: this.items.get(a.id)?.first_seen || Date.now() });
    }
    const added = [...next.keys()].filter((k) => !this.items.has(k));
    const resolved = [...this.items.keys()].filter((k) => !next.has(k));
    for (const k of resolved) {
      this.history.unshift({ ...this.items.get(k), resolved_at: Date.now() });
    }
    for (const k of added) this.history.unshift({ ...next.get(k), event: 'raised' });
    if (this.history.length > 200) this.history.length = 200;
    this.items = next;
    return { added, resolved };
  }

  /** Items sorted: critical first, then warn, info; adjustments after advisories of equal severity. */
  list() {
    return [...this.items.values()].sort((a, b) => sev(b) - sev(a) || (a.kind === 'adjustment' ? 1 : 0) - (b.kind === 'adjustment' ? 1 : 0) || String(a.id).localeCompare(String(b.id)));
  }

  /** Badge: {count, severity} of the advisories (adjustments counted separately). */
  badge() {
    const all = this.list();
    const adv = all.filter((a) => a.kind !== 'adjustment');
    const top = adv.length ? adv.reduce((m, a) => (sev(a) > sev(m) ? a : m), adv[0]) : null;
    return { count: adv.length, adjustments: all.length - adv.length, severity: top ? top.severity || 'info' : null };
  }

  critical() { return this.list().filter((a) => a.severity === 'critical'); }
}

/** Compact number for adjustment text: 400000 -> 400k. @param {any} v */
export function fmtCompact(v) {
  const n = Number(v);
  if (v === null || v === undefined || v === '' || !Number.isFinite(n)) return String(v ?? '—');
  if (Math.abs(n) >= 1e6) return `${+(n / 1e6).toFixed(1)}M`;
  if (Math.abs(n) >= 1e3) return `${+(n / 1e3).toFixed(n % 1000 === 0 ? 0 : 1)}k`;
  return String(+n.toFixed(2));
}

/** Plain words: "Lidar points reduced 400k → 150k — RAM high; restores automatically". @param {any} a */
export function adjustmentText(a) {
  const what = String(a.what || a.title || 'setting');
  const down = Number(a.to) < Number(a.from);
  const verb = a.from !== undefined && a.to !== undefined && Number.isFinite(Number(a.from)) && Number.isFinite(Number(a.to))
    ? (down ? 'reduced' : 'raised') : 'changed';
  const head = `${what.charAt(0).toUpperCase()}${what.slice(1)} ${verb} ${fmtCompact(a.from)} → ${fmtCompact(a.to)}`;
  const why = a.why ? ` — ${a.why}` : '';
  const tail = a.state === 'pinned' ? '; pinned (kept)' : a.revert_condition ? '; restores automatically' : '';
  return head + why + tail;
}

/**
 * Actions of a backend adjustment. The guard's POST /api/guard/pin reads {knob, pinned}; there is no per-adjustment
 * undo action (a knob is restored automatically or by pinning it, or by switching the mode to advise).
 * @param {any} a
 */
export function adjustmentActions(a) {
  if (Array.isArray(a.actions) && a.actions.length) return a.actions;
  return [{ id: 'pin', label: "Pin (don't auto-adjust)", effect: 'restore the configured value and never auto-adjust it', endpoint: '/api/guard/pin',
    payload: { knob: a.what || a.key, pinned: true } }];
}

/**
 * Tray items of a GET /api/guard/advisories document: its advisories plus the backend adjustments that are still in
 * force (a knob currently adjusted; the newest event of that knob, a partial restore included, so the text shows the knob's current step), as kind 'adjustment' items with a stable id.
 * Only events whose `what` is a knob id of the document qualify (pin needs one).
 * @param {any} doc
 * @returns {any[]}
 */
export function backendTrayItems(doc) {
  if (Array.isArray(doc)) return doc;
  if (!doc || typeof doc !== 'object') return [];
  const out = [...(doc.advisories || doc.items || [])];
  const adjusted = new Set((doc.knobs || []).filter((/** @type {any} */ k) => k.adjusted).map((/** @type {any} */ k) => k.id));
  /** @type {Map<string, any>} */ const newest = new Map();
  for (const e of doc.adjustments || []) {
    if (e && e.kind === 'adjustment' && adjusted.has(e.what) && (!newest.has(e.what) || Number(e.when) >= Number(newest.get(e.what).when))) newest.set(e.what, e);
  }
  for (const e of newest.values()) out.push({ ...e, id: `adj:${e.what}:${e.when}`, kind: 'adjustment', severity: 'info', source: 'backend' });
  return out;
}

/**
 * URL path of a guard action: backend advisories carry "POST /api/guard/actions/<id>", the fallback actions a bare path.
 * @param {any} action
 */
export function actionPath(action) {
  const ep = String(action.endpoint || '').replace(/^\s*(GET|POST|PUT|DELETE)\s+/i, '').trim();
  return ep || `/api/guard/actions/${encodeURIComponent(action.id)}`;
}

/** Destructive actions need a confirmation (cancel a job, clear caches, drop data). @param {any} action */
export function needsConfirm(action) {
  if (!action) return false;
  if (action.destructive === true || action.confirm === true) return true;
  return /cancel|clear|drop|kill|delete|evict|purge|abort/i.test(`${action.id} ${action.label} ${action.effect || ''}`) && action.local !== true;
}

// ================================================================================================ client predictors

/**
 * @param {{monitor: any, poller?: HealthPoller, glLost?: boolean, frameBufferBytes?: number, heapLimit?: number,
 *   drawnPoints?: number}} s
 * @returns {any[]} client advisories (kind advisory, severity, actions with local: true)
 */
export function predictClient(s) {
  const out = [];
  const m = s.monitor;
  const act = (/** @type {string} */ id, /** @type {string} */ label, /** @type {string} */ effect) => ({ id, label, effect, local: true });
  if (s.poller && s.poller.unreachable) {
    out.push({ id: 'client:backend-unreachable', severity: 'critical', source: 'browser', title: 'Backend not responding',
      detail: `/api/health failed ${s.poller.fails} times in a row${s.poller.lastOkAt ? `; last answer ${Math.round((Date.now() - s.poller.lastOkAt) / 1000)} s ago` : ''}. The SSH tunnel may have dropped or the backend stopped.`,
      actions: [act('retry-health', 'Retry now', 'poll /api/health immediately'), act('open-diagnostics', 'Open Diagnostics', 'see the last checks'),
        act('show-restart', 'How to restart', RESTART_HINT)] });
  }
  const trend = m.heapTrend ? m.heapTrend() : null;
  const last = m.heap && m.heap.length ? m.heap[m.heap.length - 1].bytes : 0;
  if (trend !== null && trend > 50 * 2 ** 20 && (!s.heapLimit || last > 0.5 * s.heapLimit)) {
    out.push({ id: 'client:heap-growth', severity: s.heapLimit && last > 0.8 * s.heapLimit ? 'critical' : 'warn', source: 'browser',
      title: 'Browser memory growing', detail: `JS heap +${(trend / 2 ** 20).toFixed(0)} MB/min (now ${(last / 2 ** 20).toFixed(0)} MB)`,
      actions: [act('drop-framebuffer', 'Drop frame buffer', `free ${((s.frameBufferBytes || 0) / 2 ** 20).toFixed(0)} MB of cached clouds`), act('reload-view', 'Reload view', 'remount the current tab')] });
  }
  const lt = m.longtasksRecent ? m.longtasksRecent(60000) : 0;
  if (lt >= 10) {
    out.push({ id: 'client:longtasks', severity: lt >= 30 ? 'critical' : 'warn', source: 'browser', title: 'Page is janky',
      detail: `${lt} main-thread tasks over 50 ms in the last minute (max ${Math.round(m.longtasks.max_ms)} ms)`,
      actions: [act('lower-points', 'Lower drawn points', `draw ${fmtCompact(Math.round((s.drawnPoints || 400000) * 0.4))} lidar points`), act('gl-off', 'Switch to 2D canvas', 'no WebGL')] });
  }
  const fs = m.frameSwitch || [];
  if (fs.length >= 12) {
    const a = fs.slice(0, 6).reduce((x, y) => x + y, 0) / 6, b = fs.slice(-6).reduce((x, y) => x + y, 0) / 6;
    if (b > 800 && b > 2 * a) {
      out.push({ id: 'client:render-trend', severity: 'warn', source: 'browser', title: 'Frame switches getting slower',
        detail: `recent ${Math.round(b)} ms vs ${Math.round(a)} ms at the start`, actions: [act('lower-points', 'Lower drawn points', 'fewer points per frame'), act('drop-framebuffer', 'Drop frame buffer', 'start from a clean cache')] });
    }
  }
  if ((m.timeouts || 0) >= 3) {
    out.push({ id: 'client:timeouts', severity: 'warn', source: 'browser', title: 'Requests time out', detail: `${m.timeouts} requests hit their client timeout`,
      actions: [act('open-diagnostics', 'Open Diagnostics', 'route latency and guard level')] });
  }
  if (s.glLost) {
    out.push({ id: 'client:webgl-lost', severity: 'warn', source: 'browser', title: 'WebGL context lost', detail: 'points are drawn with the 2D fallback until WebGL comes back',
      actions: [act('gl-off', 'Stay on 2D canvas', 'no WebGL this session'), act('reload-view', 'Reload view', 'remount the current tab')] });
  }
  return out;
}

// ================================================================================================ local adjustments

export class LocalAdjuster {
  /** @param {{now?: () => number, restoreAfterMs?: number}} [o] */
  constructor(o = {}) {
    this.now = o.now || (() => Date.now());
    this.restoreAfterMs = o.restoreAfterMs ?? 60000;
    this.mode = 'auto';
    /** @type {Set<string>} */ this.pinnedKeys = new Set();
    /** @type {Map<string, any>} key -> adjustment event */ this.active = new Map();
    /** @type {any[]} */ this.events = [];
    /** @type {Map<string, number>} key -> suppressed until */ this.suppress = new Map();
  }

  /** @param {string} mode @param {string[]} [pinned] */
  configure(mode, pinned) {
    this.mode = mode || 'auto';
    if (pinned) this.pinnedKeys = new Set(pinned);
    if (this.mode === 'advise') for (const k of [...this.active.keys()]) this.restore(k, 'guard.mode = advise');
  }

  /** Current override for a key, else `base`. @param {string} key @param {any} base */
  value(key, base) {
    const a = this.active.get(key);
    return a && a.state !== 'restored' ? a.to : base;
  }

  /**
   * Ask for an adjustment (applied only in auto modes, not for pinned / suppressed keys). Returns the event or null.
   * @param {{key: string, what: string, from: any, to: any, why: string, revert_condition: string}} r
   * @param {boolean} [force] the user asked for it (tray action): applies in advise mode too
   */
  propose(r, force = false) {
    if ((this.mode === 'advise' && !force) || this.pinnedKeys.has(r.key)) return null;
    if ((this.suppress.get(r.key) || 0) > this.now()) return null;
    const cur = this.active.get(r.key);
    if (cur && cur.state === 'active' && cur.to === r.to) { cur.last_pressure = this.now(); return null; }
    const ev = { id: `local:${r.key}`, kind: 'adjustment', source: 'browser', severity: 'info', key: r.key, what: r.what,
      from: cur && cur.state === 'active' ? cur.from : r.from, to: r.to, why: r.why, when: new Date(this.now()).toISOString(),
      revert_condition: r.revert_condition, state: 'active', last_pressure: this.now() };
    this.active.set(r.key, ev);
    this.events.push({ ...ev });
    return ev;
  }

  /** The pressure behind `key` is still there (keeps the adjustment). @param {string} key */
  pressure(key) { const a = this.active.get(key); if (a) a.last_pressure = this.now(); }

  /** Restore adjustments whose pressure has been gone for restoreAfterMs. Returns restored keys. */
  tick() {
    const out = [];
    for (const [k, a] of this.active) {
      if (a.state === 'active' && this.now() - a.last_pressure >= this.restoreAfterMs) {
        this.restore(k, 'pressure gone');
        out.push(k);
      }
    }
    return out;
  }

  /** @param {string} key @param {string} why */
  restore(key, why) {
    const a = this.active.get(key);
    if (!a) return null;
    this.active.delete(key);
    const ev = { ...a, state: 'restored', restored_why: why, when: new Date(this.now()).toISOString() };
    this.events.push(ev);
    return ev;
  }

  /** Pin: keep the current (adjusted) value, stop restoring. @param {string} key */
  pin(key) {
    const a = this.active.get(key);
    if (a) { a.state = 'pinned'; this.events.push({ ...a }); }
    return a || null;
  }

  /** Don't auto-adjust this key again (also restores it). @param {string} key */
  never(key) {
    this.pinnedKeys.add(key);
    return this.restore(key, "don't auto-adjust");
  }

  /** Undo now: restore and do not re-apply for `ms`. @param {string} key @param {number} [ms] */
  undo(key, ms = 5 * 60000) {
    this.suppress.set(key, this.now() + ms);
    return this.restore(key, 'undone by the user');
  }

  /** Tray items for the active adjustments. */
  trayItems() {
    return [...this.active.values()].map((a) => ({ ...a, actions: [
      { id: 'local-pin', label: 'Pin', effect: 'keep the current value', local: true, key: a.key },
      { id: 'local-never', label: "Don't auto-adjust this", effect: 'restore and never change it automatically', local: true, key: a.key },
      { id: 'local-undo', label: 'Undo now', effect: `back to ${fmtCompact(a.from)}`, local: true, key: a.key },
    ] }));
  }
}
