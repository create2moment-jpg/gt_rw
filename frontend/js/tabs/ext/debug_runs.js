// @ts-check
/**
 * Debug: one card per command of the group "Debug" in the catalogue (the scripts in commands/debug): its question, Start, and the answer under it.
 * A new script with its catalogue entry shows up here by itself. A card shows only what was started from it, never another run. The commands run as
 * in Run Control and stay listed there; leaving the page stops nothing.
 */
import { h, clear } from '../../core/util.js';
import { badge, empty, errorBox, loading } from '../../components/ui.js';
import { LauncherApi } from './launcher_api.js';
import { fmtDuration, logLineKind, runElapsed, runOfJob, statusInfo, withJobs } from './launcher_logic.js';
import { openCommand } from './open_command.js';

const POLL_MS = 1500;
export const DEBUG_GROUP = 'Debug';

/** @param {any[]} commands @returns {any[]} */
export const debugCommands = (commands) => (commands || []).filter((c) => c.group === DEBUG_GROUP && !c.hidden);

/** @param {string} text @returns {HTMLElement[]} */
const lines = (text) => text.split('\n').filter((l) => l !== '').map((l) => { const k = logLineKind(l); return h('span', { class: k ? `ll ll-${k}` : 'll' }, `${l}\n`); });

/**
 * @param {HTMLElement} root @param {import('../registry.js').AppContext} ctx @param {any} [api] @param {number} [pollMs]
 * @returns {{unmount(): void}}
 */
export function mount(root, ctx, api = new LauncherApi(ctx.client.base || ''), pollMs = POLL_MS) {
  const page = h('div', { class: 'dbg-page' });
  root.append(h('div', { class: 'tab' }, h('div', { class: 'tab-scroll' }, page)));
  const state = /** @type {{started?: Record<string, string>}} */ (ctx.tabState('debug_runs'));
  const started = state.started || (state.started = {});      // command id -> the run (or job:<id>) started from its card
  let dead = false;
  /** @type {Set<ReturnType<typeof setTimeout>>} */ const timers = new Set();
  const later = (/** @type {() => void} */ fn) => { const t = setTimeout(() => { timers.delete(t); fn(); }, pollMs); timers.add(t); };

  /** @param {any} c */
  function commandCard(c) {
    const status = h('span', { class: 'dbg-status', role: 'status' });
    const out = h('pre', { class: 'lc-log dbg-log', tabindex: '0', 'aria-label': `Answer of ${c.title}`, hidden: true });
    const start = /** @type {HTMLButtonElement} */ (h('button', { type: 'button', class: 'btn btn-primary', onclick: () => { void run(); } }, 'Start'));
    const openLog = h('button', { type: 'button', class: 'lc-more', hidden: true, onclick: () => { ctx.tabState('launcher').run = started[c.id]; ctx.navigate('launcher'); } }, 'Open in Run Control');
    let turn = 0;

    async function run() {
      const my = ++turn;
      start.disabled = true;
      clear(status).append('Starting …');
      clear(out);
      out.hidden = true;
      try {
        const got = await api.start(c.id, {});
        started[c.id] = `job:${got.job}`;
      } catch (err) {
        if (dead || my !== turn) return;
        start.disabled = false;
        clear(status).append(h('span', { class: 'dbg-err', role: 'alert' }, `Not started: ${/** @type {any} */ (err).message || err}`));
        return;
      }
      if (!dead && my === turn) void follow(my);
    }

    /** @param {number} my */
    async function follow(my) {
      try {
        const list = await api.runs();
        if (dead || my !== turn) return;
        const known = runOfJob(list.runs || [], started[c.id]);     // the run folder of the job is there now
        if (known) started[c.id] = known.name;
        const name = started[c.id], row = withJobs(list.runs || [], list.jobs || []).find((r) => r.name === name);
        const text = (name.startsWith('job:') ? await api.job(name.slice(4)) : await api.log(name, -1)).text || '';
        if (dead || my !== turn) return;
        const info = row ? statusInfo(row.status) : null, live = !row || (info && info.live);
        const at = row && row.started ? new Date(row.started * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) : '';
        clear(status).append(info ? badge(info.label, info.kind) : 'Running', at ? ` started ${at}` : '', !live && row ? `, took ${fmtDuration(runElapsed(row, Date.now() / 1000))}` : '');
        const end = out.scrollTop + out.clientHeight >= out.scrollHeight - 4;
        if (out.textContent !== text) clear(out).append(...lines(text));
        out.hidden = !text;
        if (live && end) out.scrollTop = out.scrollHeight;
        openLog.hidden = name.startsWith('job:');
        start.disabled = !!live;
        start.textContent = live ? 'Running …' : 'Start again';
        if (live) later(() => { if (!dead && my === turn) void follow(my); });
      } catch (err) {
        if (dead || my !== turn) return;
        const gone = /** @type {any} */ (err).status === 404;
        if (gone) delete started[c.id];
        start.disabled = false;
        start.textContent = 'Start';
        clear(status).append(gone ? 'The last answer is not kept any more.' : h('span', { class: 'dbg-err', role: 'alert' }, `Cannot read the answer: ${/** @type {any} */ (err).message || err}`));
      }
    }
    if (started[c.id]) { start.disabled = true; void follow(++turn); }
    return h('section', { class: 'ov-card dbg-card', dataset: { command: c.id } },
      h('div', { class: 'dbg-head' }, h('div', { class: 'dbg-what' }, h('h3', null, c.title), h('p', null, c.goal || c.description)),
        (c.params || []).length ? h('button', { type: 'button', class: 'lc-more', title: 'The same command with its options, in Run Control', onclick: () => openCommand(ctx, c.id) }, 'Options') : null, start),
      h('div', { class: 'dbg-foot' }, status, openLog), out);
  }

  async function load() {
    clear(page).append(loading('Reading the debug commands …'));
    try {
      const commands = debugCommands((await api.catalog()).commands);
      if (dead) return;
      clear(page).append(h('div', { class: 'ov-title' }, h('h2', null, 'Debug')),
        h('p', { class: 'dbg-intro' }, 'These commands only read, so you can start them at any time, also while a run is going.'),
        ...(commands.length ? commands.map(commandCard) : [empty('No debug command in this workbench', 'They come from the folder commands/debug.')]));
    } catch (err) {
      if (!dead) clear(page).append(errorBox(err, load));
    }
  }
  if (ctx.client.mode !== 'api') page.append(empty('No debug commands here', 'They run on the workbench server. This page runs without it.'));
  else void load();
  return { unmount() { dead = true; timers.forEach(clearTimeout); timers.clear(); } };
}
