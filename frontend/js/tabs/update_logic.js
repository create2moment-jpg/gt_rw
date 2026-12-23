// @ts-check
/**
 * Software Update (owner request 2026-12-05): pure helpers for the top-bar badge and the Settings page
 * (backend ext/update.py, GET /api/x/update/status).
 */

/**
 * The server answering is older than this page (it was pulled, not restarted): a 404 for the Software Update
 * extension, or a health answer without the ``code`` field (added together with it). @param {any} err
 */
export function isOldServer(err) {
  if (!err) return false;
  const msg = String(err.message || err);
  return err.status === 404 && /no extension 'update'|\/api\/x\/update/.test(msg) || /no extension 'update'/.test(msg);
}

/** Commands to restart a workbench that cannot restart itself yet. */
export const RESTART_HELP = [
  ['In the tmux session (70_session.sh)', 'sh commands/05_update.sh'],
  ['Started in a terminal (60_workbench.sh)', 'Ctrl-C in that terminal, then: sh commands/60_workbench.sh'],
];

/** The top-bar badge: hidden, "N new", or "Restart". @param {any} st status (or null) */
export function badgeState(st) {
  if (!st || !st.available) return { show: false, text: '', title: '' };
  const n = Number(st.behind || 0);
  const stale = !!(st.running && st.running.stale);
  if (stale && !n) return { show: true, text: 'Restart', title: 'The workbench was updated: restart it to use the new version (Settings > Software Update)', kind: 'restart' };
  if (n) return { show: true, text: `Update · ${n}`, title: `${n} new commit${n === 1 ? '' : 's'} available (Settings > Software Update)`, kind: 'update' };
  return { show: false, text: '', title: '' };
}

/**
 * The headline of the Software Update page.
 * @param {any} st @param {{running?: boolean, done?: boolean, exit?: number | null}} [job]
 * @returns {{title: string, sub: string, state: 'error' | 'running' | 'restart' | 'update' | 'current' | 'failed'}}
 */
export function headline(st, job = {}) {
  if (st && st.old_server) return { title: 'Restart the workbench once', sub: 'This page is newer than the workbench server that answers it: the server was updated on disk but not restarted, so it has no Software Update yet. Restart it once from a terminal (below); after that, updates and restarts work from here.', state: 'restart' };
  if (!st || !st.available) return { title: 'Updates are not available here', sub: (st && st.reason) || 'This workspace is not a git checkout.', state: 'error' };
  if (job.running) return { title: 'Updating…', sub: 'Pulling the new version, cleaning caches and syncing the environment.', state: 'running' };
  const n = Number(st.behind || 0);
  if (job.done && job.exit !== 0) {
    return st.running && st.running.stale && !n
      ? { title: 'The new version is here, the last step failed', sub: 'Restart the workbench to use it. The log below says what failed (often the network while syncing the libraries); the next update tries that again.', state: 'restart' }
      : { title: 'The update stopped', sub: 'The log below says where and why.', state: 'failed' };
  }
  if (st.running && st.running.stale && !n) return { title: 'Restart to finish updating', sub: 'The new version is on disk; the workbench still runs the previous one.', state: 'restart' };
  if (n) return { title: `${n} update${n === 1 ? '' : 's'} available`, sub: st.new_version ? `Version ${st.new_version} is there; you have ${st.version || st.head}.` : `New commits on ${st.upstream || 'the upstream branch'}.`, state: 'update' };
  return { title: 'The workbench is up to date', sub: `Nothing new on ${st.upstream || 'the upstream branch'}.`, state: 'current' };
}

/** "3 min ago" style text. @param {number | string | null | undefined} t seconds (epoch) or ISO date @param {number} [now] ms */
export function ago(t, now = Date.now()) {
  if (t === null || t === undefined || t === '') return 'never';
  const ms = typeof t === 'number' ? t * 1000 : Date.parse(String(t));
  if (!Number.isFinite(ms)) return '';
  const s = Math.max(0, Math.round((now - ms) / 1000));
  if (s < 60) return 'just now';
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  const d = Math.round(s / 86400);
  return d === 1 ? 'yesterday' : `${d} days ago`;
}

/** First line of a commit subject without the trailing detail. @param {string} subject */
export function shortSubject(subject) {
  const s = String(subject || '').trim();
  return s.length > 110 ? `${s.slice(0, 107)}…` : s;
}

/** Local changes as {path, what}. @param {string[]} lines `git status --porcelain` */
export function localChanges(lines) {
  const what = /** @type {Record<string, string>} */ ({ M: 'changed', A: 'added', D: 'deleted', R: 'renamed', C: 'copied', U: 'conflict' });
  return (lines || []).map((l) => {
    const code = l.slice(0, 2).trim().charAt(0);
    return { path: l.slice(3), what: what[code] || code || 'changed' };
  });
}
