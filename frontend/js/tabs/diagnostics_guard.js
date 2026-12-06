// @ts-check
/**
 * "Server guard" section of the Diagnostics tab (W26/W29). Pure helpers (`guardView`, the request builders,
 * `dryRunText`: no DOM, no network) and `createGuardPanel`, the DOM part that talks to the guard routes; tested in
 * tests/frontend/test_diagnostics.js. The guard routes take `dry_run` (answer what would happen, change nothing);
 * the UI always previews first and fires only on an explicit second click.
 */
import { h, clear } from '../core/util.js';
import { badge } from '../components/ui.js';
import { actionPath, adjustmentText, needsConfirm } from '../core/health.js';

export const GUARD_MODES = ['advise', 'auto', 'auto_aggressive'];
export const MODE_HELP = {
  advise: 'only advise: the guard never changes a setting by itself',
  auto: 'auto: steps knobs down under pressure and restores them when it clears',
  auto_aggressive: 'auto_aggressive: also acts one level earlier and may clear caches at "high"',
};

/**
 * View model of the advisories document; tolerant of missing fields.
 * @param {any} doc
 * @returns {{level: string, mode: string, advisories: any[], adjustments: any[], knobs: any[], events: any[], resolved: any[]}}
 */
export function guardView(doc) {
  const d = doc || {};
  const list = (/** @type {any} */ v) => (Array.isArray(v) ? v : []);
  const byWhen = (/** @type {any} */ a, /** @type {any} */ b) => Number(b.when || b.t || 0) - Number(a.when || a.t || 0);
  const sev = { critical: 3, warn: 2, info: 1 };
  const advisories = list(d.advisories).slice().sort((a, b) => (sev[/** @type {keyof typeof sev} */ (b.severity)] || 0) - (sev[/** @type {keyof typeof sev} */ (a.severity)] || 0));
  return {
    level: String(d.level || (d.summary && d.summary.level) || 'ok'),
    mode: String(d.mode || 'auto'),
    advisories,
    adjustments: list(d.adjustments).slice().sort(byWhen).slice(0, 20),
    knobs: list(d.knobs),
    events: list(d.events).slice().sort(byWhen).slice(0, 50),
    resolved: list(d.resolved).slice().reverse().slice(0, 20),
  };
}

/** Pin / unpin a knob (the backend reads `knob`, not `key`). @param {string} knobId @param {boolean} pinned @param {boolean} [dry] */
export function pinRequest(knobId, pinned, dry = false) {
  return { path: '/api/guard/pin', body: { knob: knobId, pinned: !!pinned, dry_run: dry } };
}

/** Change the guard mode. @param {string} mode @param {boolean} [dry] */
export function modeRequest(mode, dry = false) {
  return { path: '/api/guard/actions/set_mode', body: { mode, dry_run: dry } };
}

/** Run an advisory action; accepts the "POST /path" endpoint form of backend actions. @param {any} action @param {boolean} dry */
export function actionRequest(action, dry) {
  return { path: actionPath(action), body: { ...(action.payload || {}), dry_run: !!dry } };
}

/**
 * One-line plain words of an action's answer (a dry run or the real one).
 * @param {any} r response of POST /api/guard/actions/<id> or /api/guard/pin
 * @param {any} [body] the request body sent (the requested value of a cap, whether a pin pins)
 */
export function dryRunText(r, body) {
  if (!r || typeof r !== 'object') return 'no answer';
  const lead = r.dry_run ? 'Would: ' : 'Done: ';
  const res = r.result || {};
  const mb = (/** @type {any} */ n) => `${(Number(n) / 2 ** 20).toFixed(0)} MB`;
  const b = body || {};
  switch (r.action) {
    case 'clear_caches': return `${lead}free ${mb(res.freed_bytes || 0)} of regenerable RAM caches`;
    case 'disk_gc': return `${lead}garbage-collect the disk cache${res.freed_bytes !== undefined ? ` (${mb(res.freed_bytes)})` : ''}`;
    case 'pause': case 'resume': return `${lead}${r.action} (now paused: ${Object.entries(r.paused || {}).filter(([, v]) => /** @type {any} */ (v).length).map(([k]) => k).join(', ') || 'nothing'})`;
    case 'cancel_job': return `${lead}cancel ${r.job ? `${r.job.class || 'job'} ${r.job.label || ''}`.trim() : 'the job'} (partial result is discarded)`;
    case 'set_mode': return `${lead}${r.dry_run ? 'switch' : 'mode is now'} ${r.mode}${r.mode === 'advise' ? '; automatic adjustments are reverted' : ''}`;
    case 'pin': {
      if (!r.knob) return `${lead}pin`;
      const pins = body ? b.pinned !== false : !r.knob.pinned;
      const restore = r.dry_run && pins && r.knob.adjusted ? ` and restore it from ${r.knob.value} to the configured value` : '';
      return `${lead}${r.dry_run ? (pins ? 'pin' : 'unpin') : 'knob'} ${r.knob.id}${restore}${r.dry_run ? '' : ` (${r.knob.pinned ? 'pinned' : 'not pinned'} now)`}`;
    }
    case 'set_points_cap': case 'reduce_prefetch_depth': case 'reduce_replay_batch':
      return `${lead}${r.action} to ${b.value === undefined || b.value === null ? 'the configured value (no cap)' : b.value}`;
    case 'reset': return `${lead}restore every knob and re-enable stopped features`;
    default: return `${lead}${r.action || 'action'}`;
  }
}

/**
 * The "Server guard" section: level, mode, advisories with actions, knobs, adjustments, events. Every change is
 * previewed with dry_run first; only "Confirm" sends the real request. Nothing is sent on render.
 * @param {HTMLElement} host
 * @param {{client: any, bus: any}} ctx
 */
export function createGuardPanel(host, ctx) {
  /** @type {any} */ let doc = null;
  let seq = 0;
  /** @type {Map<string, {text: string, req: {path: string, body: any} | null, label: string, destructive: boolean}>} */
  const previews = new Map();
  /** @type {Set<string>} */ const busy = new Set();
  const post = (/** @type {string} */ path, /** @type {any} */ body) => ctx.client._send('POST', path, undefined, body, 'json');
  const toast = (/** @type {string} */ message, /** @type {string} */ kind) => ctx.bus.emit('toast', { message, kind });

  /** @param {string} key @param {string} label @param {{path: string, body: any}} req @param {boolean} [destructive] */
  async function preview(key, label, req, destructive = false) {
    if (busy.has(key)) return;
    busy.add(key);
    const started = seq;
    render();
    try {
      const r = await post(req.path, { ...req.body, dry_run: true });
      if (started !== seq) { busy.delete(key); render(); return; }   // a reload replaced the document meanwhile
      previews.set(key, { text: dryRunText(r, req.body), req, label, destructive });
    } catch (e) {
      if (started !== seq) { busy.delete(key); render(); return; }
      previews.set(key, { text: `preview failed: ${/** @type {any} */ (e).message}`, req: null, label, destructive });
    }
    busy.delete(key);
    render();
  }

  /** @param {string} key */
  async function confirm(key) {
    const pv = previews.get(key);
    if (!pv || !pv.req || busy.has(key)) return;
    busy.add(key);
    render();
    try {
      const r = await post(pv.req.path, { ...pv.req.body, dry_run: false });
      toast(dryRunText(r, pv.req.body), 'info');
    } catch (e) {
      toast(`${pv.label} failed: ${/** @type {any} */ (e).message}`, 'error');
    }
    busy.delete(key);
    previews.delete(key);
    await load();
  }

  /** @param {string} key */
  const previewNode = (key) => {
    const pv = /** @type {any} */ (previews.get(key));
    return h('span', { class: 'guard-confirm' }, h('span', { class: 'dim' }, pv.text),
      pv.req ? h('button', { class: `btn btn-sm ${pv.destructive ? 'btn-danger' : ''}`, disabled: busy.has(key), onclick: () => confirm(key) }, `Confirm: ${pv.label}`) : null,
      h('button', { class: 'btn btn-sm btn-ghost', onclick: () => { previews.delete(key); render(); } }, 'Cancel'));
  };

  /** @param {string} key @param {string} label @param {{path: string, body: any}} req @param {any} [action] */
  const step = (key, label, req, action) => previews.has(key) ? previewNode(key)
    : h('button', { class: 'btn btn-sm', disabled: busy.has(key), title: (action && action.effect) || 'preview first: nothing changes until you confirm',
      onclick: () => preview(key, label, req, !!action && needsConfirm(action)) }, label);

  function render() {
    clear(host);
    if (!doc) return;
    const v = guardView(doc);
    const help = MODE_HELP[/** @type {keyof typeof MODE_HELP} */ (v.mode)] || '';
    const modeSel = /** @type {HTMLSelectElement} */ (h('select', { class: 'input', 'aria-label': 'guard mode', title: help },
      ...GUARD_MODES.map((m) => h('option', { value: m, selected: m === v.mode }, m))));
    modeSel.onchange = () => {
      if (modeSel.value === v.mode) { previews.delete('mode'); render(); return; }
      preview('mode', `mode ${modeSel.value}`, modeRequest(modeSel.value));
    };
    host.append(h('section', { class: 'diag-group' }, h('h3', null, 'Server guard'),
      h('div', null, badge(v.level.toUpperCase(), v.level === 'ok' ? 'tp' : v.level === 'soft' ? 'warn' : 'fp'), ' mode ', modeSel,
        previews.has('mode') ? h('span', null, ' ', previewNode('mode')) : null, h('span', { class: 'dim' }, ` ${help}`)),
      v.advisories.length ? h('div', null, ...v.advisories.map((a) => h('div', { class: `diag-row ${a.severity === 'critical' ? 'st-fail' : a.severity === 'warn' ? 'st-warn' : ''}` },
        h('div', { class: 'diag-main' }, h('div', { class: 'diag-title' }, a.title || a.id), h('div', { class: 'diag-detail' }, a.detail || ''),
          (a.actions || []).length ? h('div', { class: 'tray-actions' }, ...a.actions.map((/** @type {any} */ x) =>
            step(`adv:${a.id}:${x.id}`, x.label || x.id, actionRequest(x, false), x))) : null)))) : h('div', { class: 'dim' }, 'no open advisory'),
      h('h4', null, 'Knobs'),
      v.knobs.length ? h('table', { class: 'tbl compact' }, h('thead', null, h('tr', null, ...['knob', 'value', 'step', 'from level', 'pin'].map((x) => h('th', null, x)))),
        h('tbody', null, ...v.knobs.map((k) => h('tr', { class: k.adjusted ? 'row-active' : '' }, h('td', null, k.label || k.id, h('span', { class: 'dim mono' }, ` ${k.id}`)),
          h('td', { class: 'mono' }, String(k.value)), h('td', { class: 'num' }, `${k.position}/${k.steps}`), h('td', null, k.min_level),
          h('td', null, step(`pin:${k.id}`, k.pinned ? 'Unpin' : 'Pin', pinRequest(k.id, !k.pinned)))))))
        : h('div', { class: 'dim' }, 'no knob'),
      h('h4', null, 'Recent backend adjustments'),
      v.adjustments.length ? h('div', null, ...v.adjustments.map((e) => h('div', { class: 'mono' },
        `${e.when ? new Date(e.when * 1000).toLocaleTimeString() : ''} ${adjustmentText(e)}${e.revert_condition ? ` (restores: ${e.revert_condition})` : ''}`)))
        : h('div', { class: 'dim' }, 'the guard has not adjusted anything'),
      h('details', null, h('summary', null, `events (${v.events.length})`), ...v.events.map((e) => h('div', { class: 'mono' }, `${e.kind} ${e.what || ''} ${e.dry_run ? '(dry run)' : ''} ${e.why || ''}`))),
      h('details', null, h('summary', null, `resolved advisories (${v.resolved.length})`), ...v.resolved.map((a) => h('div', { class: 'mono' }, `${a.severity || ''} ${a.title || a.id}`)))));
  }

  /** Fetch the document; only the latest response counts. A failed GET (404, guard off) hides the section. */
  async function load() {
    if (ctx.client.mode !== 'api') return;
    const mine = ++seq;
    let d = null;
    try {
      d = await ctx.client._send('GET', '/api/guard/advisories', undefined, undefined, 'json');
    } catch (e) {
      if (/** @type {any} */ (e).name === 'AbortError') return;
    }
    if (mine !== seq) return;
    doc = d;
    previews.clear();   // advisories, knobs and pin states may have changed: previews are re-asked
    render();
  }

  return { load, render, previews };
}
