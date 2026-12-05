// @ts-check
/**
 * Header health area: diagnostics status dot (links to the Diagnostics tab), advisory tray (badge with count and
 * severity, dropdown with advisories and automatic adjustments, one-click actions with their effect, inline
 * confirmation for destructive ones), a chip for active automatic adjustments, and a banner for critical advisories
 * (e.g. "backend not responding"). Never blocks: every request has a short timeout, polling backs off.
 * Logic: core/health.js; browser counters: core/monitor.js.
 */
import { h, clear } from '../core/util.js';
import { HealthPoller, TrayModel, LocalAdjuster, predictClient, adjustmentText, adjustmentActions, needsConfirm, RESTART_HINT, fmtCompact } from '../core/health.js';
import { monitor } from '../core/monitor.js';
import { frameBuffer } from '../core/frameBuffer.js';
import { settings } from '../core/settings.js';
import { labelNode } from '../core/labels.js';
import { GLPoints } from './ext/glPoints.js';

/** The page-wide adjuster (player.js reads `adjuster.value(key, base)`). */
export const adjuster = new LocalAdjuster();
export const tray = new TrayModel();

/**
 * @param {HTMLElement} host topbar slot @param {HTMLElement} bannerHost @param {import('../tabs/registry.js').AppContext} ctx
 * @param {{reloadView: () => void}} hooks
 */
export function mountHealth(host, bannerHost, ctx, hooks) {
  const poller = new HealthPoller({ baseMs: Math.max(1000, Number(settings.get('advanced.health_poll_s', 2)) * 1000) });
  const dot = h('button', { class: 'diag-dot', title: 'Diagnostics: not checked yet', 'aria-label': 'Diagnostics status', onclick: () => ctx.navigate('diagnostics') });
  const badgeEl = h('span', { class: 'tray-count' }, '0');
  const trayBtn = h('button', { class: 'btn btn-icon tray-btn', title: 'Advisories', 'aria-haspopup': 'true', 'aria-expanded': 'false' }, labelNode('advisories', '⚠', false), badgeEl);
  const chip = h('button', { class: 'adj-chip', hidden: true, title: 'Automatic adjustments are active' });
  const panel = h('div', { class: 'tray-panel', hidden: true, role: 'dialog', 'aria-label': 'Advisories and automatic adjustments' });
  const wrap = h('div', { class: 'tray' }, dot, chip, trayBtn, panel);
  host.append(wrap);
  const banner = h('div', { class: 'adv-banner', hidden: true, role: 'alert' });
  document.body.append(banner);
  // the backend runs older Python than the code on disk (pulled, not restarted): say so until it restarts
  let staleShown = false;
  const showStale = (/** @type {any} */ code) => {
    const stale = !!(code && code.stale);
    if (!bannerHost || stale === staleShown) return;
    staleShown = stale;
    if (!stale) { bannerHost.hidden = true; bannerHost.textContent = ''; return; }
    const ver = code.legacy ? ' (its server predates Software Update)' : code.running_commit && code.disk_commit && code.running_commit !== code.disk_commit ? ` (running ${code.running_commit}, on disk ${code.disk_commit})` : '';
    bannerHost.textContent = '';
    bannerHost.append(
      h('strong', null, 'The workbench was updated on disk but still runs the old version'), `${ver}. `,
      'The page is new, Run Control and the server are not yet. ',
      code.legacy ? h('span', null, 'Restart it once from a terminal: ', h('code', null, 'sh commands/05_update.sh'), ' (tmux session) or Ctrl-C + ',
        h('code', null, 'sh commands/60_workbench.sh'), '. After that, updates work from Settings > Software Update.') :
      h('span', null,
        h('button', { type: 'button', class: 'btn btn-sm btn-primary', onclick: () => { ctx.tabState('settings').cat = 'update'; ctx.bus.emit('settings-open', 'update'); ctx.navigate('settings'); } }, 'Open Software Update'),
        ' to restart it, or in a terminal: ', h('code', null, 'sh commands/05_update.sh'), '.'));
    bannerHost.hidden = false;
  };
  /** @type {any[]} */ let backendItems = [];
  let advisoriesAvailable = true;
  let advisoriesRetryAt = 0;
  let glLost = false;
  /** @type {any} */ let timer = null;
  /** @type {string | null} */ let confirmId = null;
  let disposed = false;

  const toggle = (open = panel.hidden) => {
    panel.hidden = !open;
    trayBtn.setAttribute('aria-expanded', String(open));
    if (open) render();
  };
  trayBtn.addEventListener('click', () => toggle());
  chip.addEventListener('click', () => toggle(true));
  document.addEventListener('click', (e) => { if (!wrap.contains(/** @type {Node} */ (e.target))) toggle(false); });

  // ---------------------------------------------------------------- polling
  const schedule = (/** @type {number} */ ms) => {
    clearTimeout(timer);
    if (!disposed) timer = setTimeout(poll, document.hidden ? Math.max(ms, 10000) : ms);
  };
  const poll = async () => {
    if (ctx.client.mode !== 'api') return;
    let next;
    try {
      const hl = await ctx.client._send('GET', '/api/health', undefined, undefined, 'json');
      next = poller.record(true, hl);
      // a health answer without "code" comes from a server older than this page (pulled, not restarted)
      showStale(hl && hl.ok && !('code' in hl) ? { stale: true, legacy: true } : hl && hl.code);
      if (poller.wantAdvisories(hl) || backendItems.length) await fetchAdvisories();
    } catch {
      next = poller.record(false);
    }
    update();
    schedule(next);
  };
  const fetchAdvisories = async () => {
    if (!advisoriesAvailable && Date.now() < advisoriesRetryAt) return;
    try {
      const r = await ctx.client._send('GET', '/api/guard/advisories', undefined, undefined, 'json');
      backendItems = Array.isArray(r) ? r : (r && (r.advisories || r.items)) || [];
      advisoriesAvailable = true;
    } catch (e) {
      if (/** @type {any} */ (e).status === 404) { advisoriesAvailable = false; advisoriesRetryAt = Date.now() + 60000; backendItems = []; }
    }
  };

  // ---------------------------------------------------------------- client side: predictors and auto-adjust
  const autoAdjust = () => {
    const aggressive = adjuster.mode === 'auto_aggressive';
    const lt = monitor.longtasksRecent(60000);
    const base = Number(settings.get('player.lidar.max_points', 400000));
    if (lt >= (aggressive ? 5 : 10)) {
      adjuster.propose({ key: 'player.lidar.max_points', what: 'lidar points drawn', from: base, to: Math.max(50000, Math.round(base * 0.4)),
        why: `page janky (${lt} long tasks/min)`, revert_condition: 'no long-task burst for 60 s' });
      adjuster.pressure('player.lidar.max_points');
    }
    const trend = monitor.heapTrend();
    const fbMb = Number(settings.get('resources.browser.max_mb', 512));
    if (trend !== null && trend > (aggressive ? 25 : 50) * 2 ** 20) {
      const ev = adjuster.propose({ key: 'resources.browser.max_mb', what: 'browser frame buffer', from: fbMb, to: Math.max(64, Math.round(fbMb / 2)),
        why: `browser memory growing ${(trend / 2 ** 20).toFixed(0)} MB/min`, revert_condition: 'heap stable for 60 s' });
      if (ev) frameBuffer.setBudget(ev.to);
      adjuster.pressure('resources.browser.max_mb');
    }
    if (glLost) {
      const ev = adjuster.propose({ key: 'render.webgl', what: 'point renderer', from: 'WebGL', to: '2D canvas', why: 'WebGL context lost', revert_condition: 'WebGL context restored' });
      if (ev) ctx.bus.emit('adjustments-changed', ev);
      adjuster.pressure('render.webgl');
    }
    const restored = adjuster.tick();
    for (const k of restored) applyRestore(k);
    monitor.adjustments = adjuster.events.slice(-20).map((e) => ({ what: e.what, from: String(e.from), to: String(e.to), why: e.why, when: e.when, state: e.state }));
  };
  const applyRestore = (/** @type {string} */ key) => {
    if (key === 'resources.browser.max_mb') frameBuffer.setBudget(Number(settings.get('resources.browser.max_mb', 512)));
    ctx.bus.emit('adjustments-changed', { key });
  };
  let lastAdj = '';
  const update = () => {
    adjuster.configure(String(settings.get('guard.mode', 'auto')), settings.get('guard.pinned', []));
    autoAdjust();
    const sig = JSON.stringify([...adjuster.active.values()].map((a) => [a.key, a.to, a.state]));
    if (sig !== lastAdj) { lastAdj = sig; ctx.bus.emit('adjustments-changed', {}); }
    const client = predictClient({ monitor, poller, glLost, frameBufferBytes: frameBuffer.stats().used_bytes, heapLimit: /** @type {any} */ (performance).memory?.jsHeapSizeLimit, drawnPoints: adjuster.value('player.lidar.max_points', Number(settings.get('player.lidar.max_points', 400000))) });
    tray.update(backendItems, [...client, ...adjuster.trayItems()]);
    renderBadge();
    if (!panel.hidden) render();
  };
  const tickTimer = setInterval(() => { if (!document.hidden && poller.unreachable === false) update(); }, 5000);
  const offLost = ctx.bus.on('webgl-lost', () => { glLost = true; update(); });
  const offRest = ctx.bus.on('webgl-restored', () => { glLost = false; const ev = adjuster.restore('render.webgl', 'WebGL context restored'); if (ev) applyRestore('render.webgl'); update(); });

  // ---------------------------------------------------------------- rendering
  const renderBadge = () => {
    const b = tray.badge();
    badgeEl.textContent = String(b.count);
    trayBtn.dataset.sev = b.severity || 'none';
    trayBtn.title = b.count ? `${b.count} advisories (${b.severity})` : 'No advisories';
    const adj = [...adjuster.active.values()];
    const backendAdj = tray.list().filter((a) => a.kind === 'adjustment' && a.source !== 'browser');
    const n = adj.length + backendAdj.length;
    chip.hidden = !n;
    chip.textContent = n ? `auto ×${n}` : '';
    chip.title = [...backendAdj, ...adj].map(adjustmentText).join('\n');
    const crit = tray.critical();
    banner.hidden = !crit.length;
    if (crit.length) {
      const a = crit[0];
      banner.replaceChildren(h('strong', null, a.title || a.id), ' ', h('span', null, a.detail || ''), ' ',
        ...(a.actions || []).slice(0, 3).map((x) => actionButton(a, x)),
        h('button', { class: 'btn btn-ghost', onclick: () => ctx.navigate('diagnostics') }, 'Diagnostics'));
    }
  };
  /** @param {any} item @param {any} action */
  const actionButton = (item, action) => {
    const id = `${item.id}|${action.id}`;
    const confirming = confirmId === id;
    return h('button', { class: `btn ${confirming ? 'btn-danger' : ''}`, title: action.effect || '', onclick: (/** @type {Event} */ e) => {
      e.stopPropagation();
      if (needsConfirm(action) && !confirming) { confirmId = id; render(); renderBadge(); return; }
      confirmId = null;
      runAction(item, action);
    } }, confirming ? `Confirm: ${action.label}?` : action.label);
  };
  const render = () => {
    clear(panel);
    const items = tray.list();
    panel.append(h('div', { class: 'tray-head' }, h('strong', null, 'Advisories'), h('span', { class: 'dim' }, ` guard mode ${adjuster.mode}`),
      h('button', { class: 'btn btn-ghost', onclick: () => ctx.navigate('diagnostics') }, labelNode('diagnostics', 'Diagnostics'))));
    if (!items.length) panel.append(h('div', { class: 'dim tray-empty' }, poller.last ? 'All good: no advisories.' : 'Waiting for the first health answer…'));
    for (const a of items) {
      const adj = a.kind === 'adjustment';
      const actions = adj && a.source !== 'browser' ? adjustmentActions(a) : a.actions || [];
      panel.append(h('div', { class: `tray-item sev-${a.severity || 'info'} ${adj ? 'adj' : ''}` },
        h('div', { class: 'tray-title' }, h('span', { class: `sev-dot sev-${a.severity || 'info'}` }), adj ? adjustmentText(a) : (a.title || a.id),
          a.source === 'browser' ? h('span', { class: 'badge badge-neutral' }, 'browser') : null),
        !adj && a.detail ? h('div', { class: 'tray-detail' }, a.detail) : null,
        a.predicted_at ? h('div', { class: 'tray-detail dim' }, `predicted ${a.predicted_at}`) : null,
        actions.length ? h('div', { class: 'tray-actions' }, ...actions.map((x) => actionButton(a, x))) : null,
        a.id === 'client:backend-unreachable' ? h('div', { class: 'tray-detail mono' }, RESTART_HINT) : null));
    }
  };

  /** @param {any} item @param {any} action */
  const runAction = async (item, action) => {
    try {
      if (action.local) return localAction(item, action);
      await ctx.client._send('POST', action.endpoint || `/api/guard/actions/${encodeURIComponent(action.id)}`, undefined, action.payload || {}, 'json');
      ctx.bus.emit('toast', { message: `${action.label}: done${action.effect ? ` (${action.effect})` : ''}`, kind: 'info' });
      await fetchAdvisories();
      update();
    } catch (e) {
      ctx.bus.emit('toast', { message: `${action.label} failed: ${/** @type {any} */ (e).message}`, kind: 'error' });
    }
  };
  /** @param {any} item @param {any} action */
  const localAction = (item, action) => {
    const key = action.key || item.key;
    switch (action.id) {
      case 'retry-health': poll(); break;
      case 'open-diagnostics': ctx.navigate('diagnostics'); toggle(false); break;
      case 'show-restart': ctx.bus.emit('toast', { message: `Restart: ${RESTART_HINT}`, kind: 'info' }); break;
      case 'drop-framebuffer': frameBuffer.clear(); ctx.bus.emit('toast', { message: 'Browser frame buffer dropped', kind: 'info' }); break;
      case 'lower-points': {
        const base = Number(settings.get('player.lidar.max_points', 400000));
        adjuster.propose({ key: 'player.lidar.max_points', what: 'lidar points drawn', from: base, to: Math.max(50000, Math.round(base * 0.4)), why: 'asked in the advisory tray', revert_condition: 'no long-task burst for 60 s' }, true);
        break;
      }
      case 'gl-off': GLPoints.disable(); ctx.bus.emit('adjustments-changed', {}); hooks.reloadView(); break;
      case 'reload-view': hooks.reloadView(); break;
      case 'local-pin': adjuster.pin(key); break;
      case 'local-never': {
        adjuster.never(key);
        applyRestore(key);
        const pinned = Array.from(new Set([...(settings.get('guard.pinned', []) || []), key]));
        settings.put({ 'guard.pinned': pinned }).catch(() => {});
        break;
      }
      case 'local-undo': adjuster.undo(key); applyRestore(key); break;
      default: break;
    }
    update();
  };

  // ---------------------------------------------------------------- diagnostics dot
  const refreshDot = async () => {
    if (ctx.client.mode !== 'api' || disposed) return;
    try {
      const s = await ctx.client._send('GET', '/api/diagnostics/status', undefined, undefined, 'json');
      dot.dataset.status = s.overall;
      dot.title = `Diagnostics: ${s.overall} (${s.counts.ok} ok, ${s.counts.warn} warn, ${s.counts.fail} fail)${(s.issues || []).length ? '\n' + s.issues.map((/** @type {any} */ i) => `${i.status}: ${i.title}`).join('\n') : ''}`;
    } catch {
      dot.dataset.status = 'unknown';
    }
  };
  const offDiag = ctx.bus.on('diagnostics-updated', (/** @type {any} */ d) => { dot.dataset.status = d.overall; });
  const dotTimer = setInterval(() => { if (!document.hidden) refreshDot(); }, 60000);
  setTimeout(refreshDot, 3000);
  poll();
  return {
    poller, tray, adjuster,
    refresh: () => { refreshDot(); poll(); },
    dispose() { disposed = true; clearTimeout(timer); clearInterval(tickTimer); clearInterval(dotTimer); offLost(); offRest(); offDiag(); wrap.remove(); banner.remove(); },
  };
}

export { fmtCompact };
