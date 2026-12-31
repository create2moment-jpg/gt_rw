// @ts-check
/**
 * Scorecard: the results of the evaluated models. How good a model is, where it is weak and why, alone or against a second one. This file
 * loads the results store and follows the running commands; the page is scorecard_store.js, the rules are scorecard_logic.js. A capture (a
 * deep recording of a few sequences) has its own page, overview.js.
 */
import { h, clear } from '../core/util.js';
import { empty, loading } from '../components/ui.js';
import { scorecardState, runningLine } from './scorecard_logic.js';
import { drawStore } from './scorecard_store.js';
import { SensorStateApi } from './ext/sensor_state_api.js';
import { CatalogueApi } from './ext/result_layers_picker.js';
import { LauncherApi } from './ext/launcher_api.js';
import { statusInfo, withJobs } from './ext/launcher_logic.js';

/** @typedef {import('./registry.js').AppContext} AppContext */

const POLL_MS = 5000;
const SLOW_MS = 5000;
export const STORE_TIMEOUT_MS = 60000;

/** The commands that run and ran; an unreadable list counts as none. @param {LauncherApi} api @param {AbortSignal} signal */
async function runRows(api, signal) {
  try {
    const got = await api.runs({ signal });
    return withJobs(got.runs || [], got.jobs || []);
  } catch {
    return [];
  }
}
/** A run that uses the machine: not a workbench server (this one or another), which is always "running". @param {any} r */
export const isLive = (r) => statusInfo(r.status).live && !r.is_workbench && !/(^|_)(60_)?workbench$/.test(String(r.name || ''));

/**
 * What the page is drawn from. A part that cannot be read is null or says why; the store has a time limit, so a slow disk ends in words.
 * @param {AppContext} ctx @param {AbortSignal} signal
 */
async function loadInput(ctx, signal) {
  const base = ctx.client.base || '';
  const limit = new AbortController();
  const stop = () => limit.abort();
  signal.addEventListener('abort', stop);
  let late = false;
  const timer = setTimeout(() => { late = true; limit.abort(); }, STORE_TIMEOUT_MS);
  const slow = () => new Error(`it did not answer within ${STORE_TIMEOUT_MS / 1000} s`);
  try {
    const store = (async () => {
      /** @type {any} */ let status = null, statusError = null, catalogue = null, catalogueError = null;
      try {
        status = await new SensorStateApi(base).status(limit.signal);
      } catch (e) {
        if (late) statusError = slow();
        else if (/** @type {any} */ (e).status !== 404) statusError = e;      // 404: the plug-in is switched off
      }
      if (status && status.enabled && String((status.settings && status.settings.store_folder) || '').trim()) {
        try {
          catalogue = await new CatalogueApi(base, (u, o) => fetch(u, { ...o, signal: limit.signal })).catalogue();
        } catch (e) {
          catalogueError = late ? slow() : e;
        }
      }
      return { status, statusError, catalogue, catalogueError };
    })();
    const [got, rows] = await Promise.all([store, runRows(new LauncherApi(base), signal)]);
    return { ...got, rows, live: rows.filter(isLive) };
  } finally {
    clearTimeout(timer);
    signal.removeEventListener('abort', stop);
  }
}

/** @param {HTMLElement} root @param {AppContext} ctx */
export function mount(root, ctx) {
  const head = h('div', { class: 'ov-head' }), host = h('div', { class: 'ov-host' });
  root.append(h('div', { class: 'tab overview' }, head, host));
  if (ctx.client.mode !== 'api') {      // mock mode
    host.append(empty('No results here', 'The results of evaluated models come from the workbench server. This page runs without it.'));
    return { unmount() {} };
  }
  const state = ctx.tabState('scorecard');
  /** @type {{unmount(): void} | null} */ let view = null;
  /** @type {Awaited<ReturnType<typeof loadInput>> | null} */ let input = null;
  let turn = 0;
  /** @type {AbortController | null} */ let ctl = null;
  /** @type {ReturnType<typeof setTimeout> | null} */ let poll = null;
  /** @type {ReturnType<typeof setTimeout> | null} */ let slow = null;
  let disposed = false;

  const drop = () => { if (view) view.unmount(); view = null; };
  // the run of the top bar is a capture: beside the numbers of a model of the store it would name another run (css/layout.css)
  const storeSubject = (/** @type {boolean} */ on) => document.documentElement.toggleAttribute('data-store-subject', on);

  async function load() {
    const my = ++turn;
    if (ctl) ctl.abort();
    ctl = new AbortController();
    if (poll) clearTimeout(poll);
    if (slow) clearTimeout(slow);
    drop();
    clear(head);
    storeSubject(true);
    const wait = loading('Reading the results store …');
    clear(host).append(wait);
    slow = setTimeout(() => { wait.append(h('div', { class: 'state-hint' }, 'A large store, or one on a slow disk, takes a while.')); }, SLOW_MS);
    const got = await loadInput(ctx, ctl.signal);
    if (slow) clearTimeout(slow);
    if (disposed || my !== turn) return;            // a newer load is on its way
    input = got;
    draw();
    schedule();
  }

  function draw() {
    if (!input) return;
    const s = scorecardState({ ...input, choice: state });
    drop();
    clear(host);
    drawHead(s);
    const body = h('div', { class: 'tab-scroll' });
    host.append(body);
    view = drawStore(body, { ctx, view: s, input, choose: (patch) => { Object.assign(state, patch); draw(); }, reload: () => load() });
  }

  /** The running command above everything, then the title. @param {import('./scorecard_logic.js').ScorecardState} s */
  function drawHead(s) {
    clear(head);
    if (s.running) {
      const run = s.running;
      head.append(h('div', { class: 'ov-running', role: 'status' }, h('span', null, runningLine(run)),
        h('button', { class: 'btn', type: 'button', onclick: () => { ctx.tabState('launcher').run = run.name; ctx.navigate('launcher'); } }, 'Open the log')));
    }
    head.append(h('div', { class: 'ov-title' }, h('h2', null, 'Scorecard')));
  }

  /** While a command runs, and to see one start; when it ends the page is loaded once more. */
  function schedule() {
    if (disposed) return;
    poll = setTimeout(async () => {
      if (disposed || !input) return;
      if (typeof document !== 'undefined' && document.hidden) { schedule(); return; }
      const my = turn;
      const rows = await runRows(new LauncherApi(ctx.client.base || ''), /** @type {AbortController} */ (ctl).signal), live = rows.filter(isLive);
      if (disposed || my !== turn) return;
      const before = input.live;
      input = { ...input, rows, live };
      if (before.length && before.some((r) => !live.some((x) => x.name === r.name))) { load(); return; }
      if (!before.length && live.length) drawHead(scorecardState({ ...input, choice: state }));
      schedule();
    }, POLL_MS);
  }

  load();
  return {
    unmount() {
      disposed = true;
      turn++;
      storeSubject(false);
      if (ctl) ctl.abort();
      if (poll) clearTimeout(poll);
      if (slow) clearTimeout(slow);
      drop();
    },
  };
}
