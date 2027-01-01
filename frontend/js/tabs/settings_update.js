// @ts-check
/**
 * Settings > Software Update (owner request 2026-12-05), like macOS: what this workbench runs, what is new, update
 * and restart without a terminal. Backend: /api/x/update (status, run, restart); the update itself is
 * commands/05_update.sh as a Run Control job (its output is followed live), the restart re-executes the server.
 */
import { h, clear } from '../core/util.js';
import { bus } from '../core/events.js';
import * as U from './update_logic.js';

/** Page state kept across renders of the Settings tab (one per page). */
const S = {
  /** @type {any} */ st: null,
  loading: false,
  /** @type {string | null} */ err: null,
  stash: false,
  /** @type {{id: string, text: string, exit: number | null, running: boolean, done: boolean} | null} */ job: null,
  restarting: false,
  /** commit before the update */ /** @type {string | null} */ before: null,
};
/** @type {ReturnType<typeof setTimeout> | null} */ let jobTimer = null;

/** @param {any} ctx @param {boolean} fetch */
async function load(ctx, fetch) {
  S.loading = true;
  try {
    S.st = await ctx.client._send('GET', `/api/x/update/status${fetch ? '?fetch=1' : ''}`, undefined, undefined, 'json');
    S.err = null;
    bus.emit('update-check');
  } catch (e) {
    if (U.isOldServer(e)) {
      S.st = { available: false, old_server: true };
      S.err = null;
    } else {
      const m = String(/** @type {any} */ (e).message || e);
      S.err = m.length > 300 ? `${m.slice(0, 297)}…` : m;
    }
  } finally {
    S.loading = false;
  }
}

/**
 * Render the page into ``pane``; ``rerender`` redraws the Settings tab (called when something changes).
 * @param {HTMLElement} pane @param {any} ctx @param {() => void} rerender
 */
export function renderUpdate(pane, ctx, rerender) {
  if (!S.st && !S.loading && !S.err) load(ctx, false).then(rerender);
  const st = S.st;
  const job = S.job || {};
  const hl = U.headline(st, { running: !!job.running, restarting: S.restarting, auto: U.autoRestart(), done: !!job.done, exit: job.exit ?? null });
  const icon = { current: '✓', update: '↓', restart: '↻', running: '…', error: '!', failed: '!' }[hl.state];
  const tint = { current: '#30d158', update: '#0a84ff', restart: '#30d158', running: '#0a84ff', error: '#8e8e93', failed: '#ff453a' }[hl.state];

  const check = h('button', { type: 'button', class: 'sx-link', disabled: S.loading || !!job.running }, S.loading ? 'Checking…' : 'Check now');
  check.addEventListener('click', async () => { S.loading = true; rerender(); await load(ctx, true); rerender(); });

  const can = !!(st && st.can_update);
  const n = st ? Number(st.behind || 0) : 0;
  const stale = !!(st && st.running && st.running.stale);
  /** @type {HTMLElement[]} */ const actions = [];
  const auto = U.autoRestart();
  if (n && !job.running && !S.restarting) {
    const b = h('button', { type: 'button', class: 'btn btn-primary', disabled: !can, title: can ? `git pull, clean caches, uv sync${auto ? ', restart, reload this page' : ''}` : (st && st.reason) || '' }, auto ? 'Update and restart' : 'Update now');
    b.addEventListener('click', () => startUpdate(ctx, rerender));
    actions.push(b);
  }
  if ((stale || S.restarting || (job.done && job.exit === 0)) && !job.running) {
    const b = h('button', { type: 'button', class: 'btn btn-primary', disabled: !can || S.restarting, title: can ? 'Restart the workbench server with the new code; runs in Run Control keep going' : (st && st.reason) || '' },
      S.restarting ? 'Restarting…' : 'Restart workbench');
    b.addEventListener('click', () => restart(ctx, rerender));
    actions.push(b);
  }

  pane.append(h('header', { class: 'sx-head' },
    h('div', { class: 'sx-head-row' }, h('span', { class: 'sx-ico lg', style: 'background:#0a84ff' }, '↓'), h('h2', null, 'Software Update')),
    h('p', null, 'Keep this workbench on the newest version of its git branch, without a terminal.')));

  pane.append(h('section', { class: 'sx-card-wrap' }, h('div', { class: 'sx-card up-hero' },
    h('div', { class: 'up-hero-row' },
      h('span', { class: 'up-badge', style: `background:${tint}` }, icon),
      h('div', { class: 'up-hero-text' }, h('div', { class: 'up-title' }, hl.title), h('div', { class: 'sx-desc' }, hl.sub),
        st && st.available ? h('div', { class: 'sx-note' },
          `Version ${st.version ? `${st.version} (${st.head})` : st.head} on ${st.branch}${st.upstream ? ` · tracking ${st.upstream}` : ''} · checked ${U.ago(st.fetch && st.fetch.at)}`,
          st.fetch && st.fetch.error ? h('span', { class: 'up-warn' }, ` · last check failed: ${st.fetch.error}`) : null) : null),
      h('div', { class: 'up-actions' }, ...actions)),
    st && st.available && can ? autoBox(rerender, !!job.running || S.restarting) : null,
    h('div', { class: 'up-foot' }, check,
      st && st.available && !can ? h('span', { class: 'sx-note' }, ` · ${st.reason}. In a terminal on that machine: `, h('code', null, 'sh commands/05_update.sh')) : null),
    S.err ? h('div', { class: 'sx-err' }, S.err) : null,
    st && st.old_server ? h('div', { class: 'up-restart-help' }, U.RESTART_HELP.map(([where, cmd]) =>
      h('div', { class: 'sx-row' }, h('div', { class: 'sx-text-col' }, h('div', { class: 'sx-label' }, where), h('div', { class: 'sx-note' }, h('code', null, cmd)))))) : null)));

  if (job.id) {
    pane.append(h('section', { class: 'sx-card-wrap' }, h('h3', { class: 'sx-card-title' }, job.running ? 'Updating' : `Update log (exit ${job.exit})`),
      h('div', { class: 'sx-card' }, h('pre', { class: 'up-log' }, job.text || 'starting…'))));
  }

  if (st && st.available && (st.commits || []).length) {
    pane.append(h('section', { class: 'sx-card-wrap' }, h('h3', { class: 'sx-card-title' }, `What's new (${st.commits.length}${n > st.commits.length ? ` of ${n}` : ''})`),
      h('div', { class: 'sx-card' }, st.commits.map((/** @type {any} */ c) => h('div', { class: 'sx-row up-commit' },
        h('div', { class: 'sx-text-col' }, h('div', { class: 'sx-label' }, U.shortSubject(c.subject)),
          h('div', { class: 'sx-note' }, h('code', null, c.sha), ` · ${c.author} · ${U.ago(c.date)}`)))))));
  }

  const local = st && st.available ? U.localChanges(st.local_changes || []) : [];
  if (local.length) {
    const sw = /** @type {HTMLInputElement} */ (h('input', { type: 'checkbox', role: 'switch', class: 'sx-switch', checked: S.stash, 'aria-label': 'Put my edits aside during the update' }));
    sw.addEventListener('change', () => { S.stash = sw.checked; });
    pane.append(h('section', { class: 'sx-card-wrap' }, h('h3', { class: 'sx-card-title' }, `Your local changes (${local.length})`),
      h('div', { class: 'sx-card' },
        h('div', { class: 'sx-row' }, h('div', { class: 'sx-text-col' }, h('div', { class: 'sx-label' }, 'Put my edits aside during the update'),
          h('div', { class: 'sx-desc' }, 'Your edits are kept either way. Needed only when an update changes a file you edited: they are put aside for the pull and put back after it (git --autostash).')),
        h('div', { class: 'sx-ctl' }, sw)),
        ...local.slice(0, 12).map((c) => h('div', { class: 'sx-row' }, h('div', { class: 'sx-text-col' }, h('div', { class: 'sx-label' }, h('code', null, c.path))), h('div', { class: 'sx-ctl sx-note' }, c.what))),
        local.length > 12 ? h('div', { class: 'sx-row' }, h('div', { class: 'sx-note' }, `and ${local.length - 12} more`)) : null)));
  }
  if (st && st.available && Number(st.ahead || 0) > 0) {
    pane.append(h('div', { class: 'note warn' }, `This copy has ${st.ahead} commit${st.ahead === 1 ? '' : 's'} that ${st.upstream || 'the upstream'} does not have; an update can only fast-forward, so it will stop and say so.`));
  }
}

/** The tick box under the buttons. @param {() => void} rerender @param {boolean} busy */
function autoBox(rerender, busy) {
  const box = /** @type {HTMLInputElement} */ (h('input', { type: 'checkbox', checked: U.autoRestart(), disabled: busy }));
  box.addEventListener('change', () => { U.setAutoRestart(box.checked); rerender(); });
  return h('label', { class: 'up-auto' }, box, ' Restart and reload the workbench after an update');
}

/** @param {any} ctx @param {() => void} rerender */
async function startUpdate(ctx, rerender) {
  try {
    const r = await ctx.client._send('POST', '/api/x/update/run', undefined, { stash: S.stash }, 'json');
    S.err = null;
    S.before = S.st ? S.st.head : null;
    S.job = { id: r.job, text: '', exit: null, running: true, done: false };
    rerender();
    follow(ctx, rerender);
  } catch (e) {
    S.err = /** @type {any} */ (e).message || String(e);
    rerender();
  }
}

/** @param {any} ctx @param {() => void} rerender */
function follow(ctx, rerender) {
  if (jobTimer) clearTimeout(jobTimer);
  const tick = async () => {
    if (!S.job) return;
    try {
      const r = await ctx.client._send('GET', `/api/x/launcher/job?id=${encodeURIComponent(S.job.id)}`, undefined, undefined, 'json');
      S.job.text = r.text || '';
      if (r.exit_code !== null && r.exit_code !== undefined) {
        S.job.exit = r.exit_code;
        S.job.running = false;
        S.job.done = true;
        await load(ctx, false);
        if (U.restartsNow(S.st, r.exit_code, U.autoRestart(), S.before)) await restart(ctx, rerender); else rerender();
        return;
      }
      rerender();
    } catch { /* keep polling */ }
    jobTimer = setTimeout(tick, 1000);
  };
  tick();
}

/** @param {any} ctx @param {() => void} rerender */
async function restart(ctx, rerender) {
  S.restarting = true;
  S.err = null;
  rerender();
  const from = S.st && S.st.running && S.st.running.running_version || (S.st && S.st.version) || '';
  try {
    await ctx.client._send('POST', '/api/x/update/restart', undefined, {}, 'json');
  } catch (e) {
    S.restarting = false;
    S.err = /** @type {any} */ (e).message || String(e);
    rerender();
    return;
  }
  const started = S.st && S.st.running ? S.st.running.started : null;
  const t0 = Date.now();
  const wait = async () => {
    try {
      const r = await fetch('/api/health', { cache: 'no-store' });
      const hl = r.ok ? await r.json() : null;
      if (hl && hl.code && hl.code.started !== started) { U.noteRestart(from); reload(); return; }
    } catch { /* still restarting */ }
    if (Date.now() - t0 > 120000) { S.restarting = false; S.err = 'The workbench did not come back within 2 minutes: look at its terminal / tmux window.'; rerender(); return; }
    setTimeout(wait, 1000);
  };
  setTimeout(wait, 1500);
}

/** Replaced in tests. */
export const page = { reload: () => location.reload() };
const reload = () => page.reload();

/** For tests. */
export const _state = S;
