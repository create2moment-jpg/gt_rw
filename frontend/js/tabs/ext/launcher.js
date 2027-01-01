// @ts-check
/**
 * Run Control tab (W34): start the commands/ scripts (sensor export, validation, checks) with their options, follow
 * every run's progress and live log, stop runs, open an exported run in the Sensor Player, read the validation
 * report, see every process of the workspace (95_processes.sh) and clear leftovers. Runs started in a terminal show
 * up here too (the list is built from the run folders). Backend: /api/x/launcher/ (ext/launcher.py, launcher.py).
 */
import { h, clear } from '../../core/util.js';
import { card, empty, errorBox, badge, toast } from '../../components/ui.js';
import { createSplit } from '../../components/SplitPane.js';
import { attachFullText } from '../../components/fullText.js';
import { settings } from '../../core/settings.js';
import { LauncherApi } from './launcher_api.js';
import { browseMode } from './launcher_browse_logic.js';
import { firstCommand, listedCommands, foldSummary, problemParam, rowText, runRows, splitFields } from './launcher_calm_logic.js';
import { closeLine, line, lineId, recentCheckpoints, showProblem } from './launcher_card.js';
import { commandPicker, goalLine } from './launcher_picker.js';
import { developerMode, DEVELOPER_KEY } from '../../core/mode.js';
import { FACTS_COMMAND, buildValues, liveBuild, valuesOfRun } from './scene_facts_logic.js';
import { BEST_OF_TUNE, NIGHT_COMMAND, modelValues } from './overnight_logic.js';
import { TAKE_COMMAND } from './take_run_logic.js';
import { createNextSteps } from './next_steps.js';
import { createTrainingRun } from './training_run.js';
import { createLogLevels, oneTime } from './log_levels.js';
import { createNightProgress } from './night_progress.js';
import { createLogSearch } from './log_search.js';
import { openBrowser } from './launcher_browse.js';
import {
  applySetup, checkpointSuggestions, hasSetups, loadStands, migrationPayload, pickDefault, roleParams, setupAge, setupLabel, setupMatches,
} from './launcher_setups_logic.js';
import {
  RUN_FILTERS, filterRuns, fmtSize, progressFrac, relTime, sortRuns, statusCounts,
  startQuestion, stopQuestion, stoppable, busyGpu, captureChoices, captureMeta, changedParams, configInfo, configOptions, crossesScene, defaultValues, fieldShown, fmtDuration, presetLabel, replacedBy, replayRunsToLoad, runChoices, shownChanges, suggestions, formProblems, initialValues, logLineKind, nameSuffix, onlyChoice, modeOf, needsText, runNamed, runNameOf, typedName, withConfig,
  progressText, runElapsed, runOfJob, sourceFields, sourceRows, statusInfo, withJobs,
} from './launcher_logic.js';

/** @typedef {import('../registry.js').AppContext} AppContext */
/** @typedef {import('./launcher_logic.js').LCommand} LCommand */

const RUNS_POLL_MS = 2000;
const LOG_POLL_MS = 1000;
const MAX_LOG_LINES = 6000;
const RECENT_RUNS = 5;   // the run history shows this many by default
/** DOM append without the native 'null' text for skipped parts. @param {HTMLElement} host @param {...(Node | string | null | undefined)} parts */
const put = (host, ...parts) => host.append(.../** @type {(Node | string)[]} */ (parts.filter((x) => x !== null && x !== undefined)));
// The Source last used with each config now lives on the workbench machine (form_memory.json, shown in the catalog as
// source_by_config); this browser's old copy is moved there once (migrateSources) and then removed.
const SOURCE_MEMORY = 'gtwb.launcher.sourceByConfig';
// the two dividers: form | log (width) and those two over the runs (height). ``memory``: the place in this browser, used while the Layouts
// add-on is off. Keep the shares in step with SPLIT_CATALOG.launcher (layouts_logic.js)
const FORM_SHARE = { name: 'main', memory: 'gtwb.launcher.split', dflt: 0.42, min: 0.2, max: 0.75 };
const TOP_SHARE = { name: 'rows', memory: 'gtwb.launcher.rows', dflt: 0.55, min: 0.25, max: 0.85 };
const RECENT_SHOWN = 3;   // Recent setups listed before "Show all"

/** @param {HTMLElement} root @param {AppContext} ctx */
export function mount(root, ctx) {
  const ts = ctx.tabState('launcher');
  ts.auto = ts.auto ?? true;
  ts.follow = ts.follow ?? true;
  ts.values = ts.values || {};            // per command: the form values typed before
  ts.setups = ts.setups || {};            // per command: the Recent setups answer {items, max, pin_max, at, error?}
  ts.touched = ts.touched || {};          // per command: the user changed the form (no automatic setup then)
  ts.overlaid = ts.overlaid || {};        // per command: the setup put into the untouched form (once)
  ts.undo = ts.undo || {};                // per command: the values before the last Load / automatic setup
  ts.recentNote = ts.recentNote || {};    // per command: the line above the Recent list
  ts.recentAll = ts.recentAll || {};      // per command: all setups shown
  ts.recentFocus = ts.recentFocus || {};  // per command: the setup row that is in the tab order
  const api = new LauncherApi(ctx.client.base || '');
  ts.folds = ts.folds || {};              // per command and part: this part of the form is open
  for (const k of Object.keys(ts.folds)) if (k.includes('.row.')) delete ts.folds[k];   // the card is at rest each time the tab opens
  ts.recentOpen = false;
  let pickerOpen = false;                 // the command list is shown instead of the form
  /** @type {any} */ let cat = null;
  /** @type {any} */ let runsData = null;
  /** @type {ReturnType<typeof setTimeout> | null} */ let runsTimer = null;
  /** @type {ReturnType<typeof setTimeout> | null} */ let logTimer = null;
  /** @type {AbortController | null} */ let logCtl = null;
  let disposed = false;
  /** @type {() => void} */ let browseClose = () => {};   // closes the open Browse… dialog
  let logOffset = 0;
  let logRun = '';

  // ------------------------------------------------------------------ layout
  const stateHost = h('div', { class: 'lc-state' });
  const autoBox = /** @type {HTMLInputElement} */ (h('input', { type: 'checkbox', checked: ts.auto, onchange: () => { ts.auto = autoBox.checked; scheduleRuns(); } }));
  const toolbar = h('div', { class: 'tab-toolbar' }, stateHost, h('span', { class: 'spacer' }),
    h('label', { class: 'lc-check', title: 'refresh the runs every 2 s' }, autoBox, ' live'),
    h('button', { class: 'btn btn-sm', onclick: () => { loadCatalog(); loadRuns(); } }, 'Refresh'));
  const cmdHost = h('div', { class: 'lc-commands' });
  const formHost = h('div', { class: 'lc-form' });
  const runsHost = h('div', { class: 'lc-runs' });
  // run manager state (kept while the tab is open)
  ts.runQ = ts.runQ ?? '';
  ts.runFilter = ts.runFilter ?? 'all';
  ts.runSort = ts.runSort ?? { key: 'started', dir: 'desc' };
  ts.runLimit = ts.runLimit ?? 100;
  /** @type {Set<string>} */ const picked = new Set(ts.picked || []);
  const savePicked = () => { ts.picked = [...picked]; };
  /** @type {Set<string>} */ const unfolded = new Set(ts.unfolded || []);   // rows showing their details
  const saveUnfolded = () => { ts.unfolded = [...unfolded]; };
  const foldAll = () => { unfolded.clear(); saveUnfolded(); renderRuns(); };
  const runSearch = /** @type {HTMLInputElement} */ (h('input', { class: 'input lc-search', type: 'search', placeholder: 'search runs (command, name, run id)…',
    value: ts.runQ, 'aria-label': 'search runs', oninput: () => { ts.runQ = runSearch.value; renderRuns(); } }));
  const chipHost = h('div', { class: 'lc-chips', role: 'radiogroup', 'aria-label': 'filter runs by status' });
  const bulkHost = h('div', { class: 'lc-bulk' });
  const foldBtn = h('button', { class: 'btn btn-sm', title: 'fold every unfolded row', onclick: () => foldAll() }, 'Fold all');
  const runsHead = h('div', { class: 'lc-runs-head' }, runSearch, chipHost, bulkHost, h('span', { class: 'spacer' }), foldBtn);
  const delDialog = /** @type {HTMLDialogElement} */ (h('dialog', { class: 'lc-dialog', 'aria-label': 'Delete runs' }));
  const logHead = h('div', { class: 'lc-loghead' });
  const logPre = h('pre', { class: 'lc-log', tabindex: '0', 'aria-label': 'run log', hidden: true });   // no empty black box before a run is chosen
  let logCut = false;                       // the log on the page lacks its older lines
  const toEnd = () => { if (ts.follow && !logSearch.active()) logPre.scrollTop = logPre.scrollHeight; };
  const logLevels = createLogLevels({ pre: logPre, state: ts, onChange: () => { logSearch.refresh(); toEnd(); } });
  const logSearch = createLogSearch({ pre: logPre, state: ts, cut: () => logCut, onClear: () => toEnd(), hides: logLevels.hides });
  const logNext = h('div', { class: 'lc-lognext', role: 'status', hidden: true });   // at the end of the log: what came out and the next step
  const nightBar = createNightProgress();   // stays under the log, whatever the log shows (owner request 2027-01-01)
  const followBox = /** @type {HTMLInputElement} */ (h('input', { type: 'checkbox', checked: ts.follow, onchange: () => { ts.follow = followBox.checked; toEnd(); } }));
  const procPre = h('pre', { class: 'lc-proc' }, 'open to list the processes');
  const procDetails = /** @type {HTMLDetailsElement} */ (h('details', { class: 'lc-procbox', ontoggle: () => { if (procDetails.open) loadProcesses(); } },
    h('summary', null, 'Processes of this workspace (95_processes.sh)'),
    h('div', { class: 'lc-row' },
      h('button', { class: 'btn btn-sm', onclick: () => loadProcesses() }, 'Refresh'),
      h('button', { class: 'btn btn-sm', title: 'stop every group marked STALE (leftovers with no real work, e.g. an old heartbeat)', onclick: () => stopStale() }, 'Stop stale leftovers')),
    procPre));

  // 2026-12-05: what you do most comes first: start a command and watch its log side by side; the run history
  // below shows the latest few (all of them on "Show all", a search or a filter)
  // The dividers are always there: their places are kept in the layout when layouts are on, else in this browser.
  const lay = ctx.layout ? ctx.layout('launcher') : null;
  const layoutOn = !!(lay && lay.enabled);
  /** Limits, start value and memory of a divider. @param {typeof FORM_SHARE} share */
  const kept = (share) => {
    let fraction = share.dflt;
    if (lay && layoutOn) fraction = lay.split(share.name, share.dflt);
    else try { fraction = Number(localStorage.getItem(share.memory)) || share.dflt; } catch { /* private window: the default */ }
    return { fraction, defaultFraction: share.dflt, min: share.min, max: share.max, onCommit: (/** @type {number} */ f) => {
      if (lay && layoutOn) lay.setSplit(share.name, f);
      else try { localStorage.setItem(share.memory, String(f)); } catch { /* private window: lasts until reload */ }
    } };
  };
  const top = createSplit({
    first: card('Start a command', h('div', null, cmdHost, formHost), {
      actions: [h('button', { type: 'button', class: 'lc-more', title: 'Open the Sensor Player tab', onclick: () => ctx.navigate('player') }, 'Sensor Player')] }),
    second: h('div', { class: 'lc-right' },
      card('Log', h('div', null, logHead, logLevels.el, logPre, nightBar.el, logNext), { kind: 'observation',
        actions: [logSearch.el, h('label', { class: 'lc-check', title: 'keep scrolled to the newest line' }, followBox, ' follow')] })),
    direction: 'row', label: 'Start a command and log: resize', ...kept(FORM_SHARE),
  });
  top.el.classList.add('lc-grid-top');
  const rows = createSplit({
    first: top.el,
    second: card('Runs', h('div', null, runsHead, runsHost, delDialog), { subtitle: 'started here or in a terminal' }),
    direction: 'column', label: 'Log and runs: resize the height', ...kept(TOP_SHARE), onChange: () => toEnd(),
  });
  rows.el.classList.add('lc-halves');
  const body = h('div', { class: 'tab-body tab-scroll' },
    rows.el,
    procDetails);
  root.append(h('div', { class: 'tab launcher' }, toolbar, body));
  const noFullText = attachFullText(root);   // shortened paths in full, on hover and focus
  // someone is working in the form (focus or keys): no automatic setup may replace it, whenever a late answer comes
  const touchForm = () => { const c = selected(); if (c) ts.touched[c.id] = true; };
  formHost.addEventListener('focusin', touchForm);
  formHost.addEventListener('keydown', touchForm);

  // ------------------------------------------------------------------ catalog + form
  const selected = () => (cat && cat.commands || []).find((/** @type {LCommand} */ c) => c.id === ts.command && !/** @type {any} */ (c).hidden) || null;

  const loadCatalog = async () => {
    try {
      cat = await api.catalog();
    } catch (err) {
      clear(cmdHost).append(errorBox(err, loadCatalog));
      return;
    }
    if (disposed) return;
    if (!selected() && cat.commands.length) ts.command = firstCommand(listedCommands(cat.commands, developerMode()));
    renderState();
    renderCommands();
    renderForm();
    renderLogHead();   // whether the next step of a run can be started here
    migrateSources();
  };

  /** Fresh memory values (last Start, recent, Source per config) into the catalog already shown, without redrawing the form. */
  const refreshMemory = async () => {
    try {
      const fresh = await api.catalog();
      if (disposed || !cat) return;
      cat.source_by_config = fresh.source_by_config;
      cat.migrated = fresh.migrated;
      for (const fc of fresh.commands || []) {
        const c = cat.commands.find((/** @type {any} */ x) => x.id === fc.id);
        if (!c) continue;
        c.last_at = fc.last_at;
        for (const fp of fc.params || []) {
          const p = c.params.find((/** @type {any} */ x) => x.name === fp.name);
          if (p) { p.last = fp.last; p.recent = fp.recent; }
        }
      }
    } catch { /* the next Refresh brings it */ }
  };

  /** Once: this browser's old Source-per-config memory moves to the workbench machine (shared by every browser). */
  const migrateSources = async () => {
    if (!cat || (cat.migrated && cat.migrated.source_by_config_local)) return;
    /** @type {string | null} */ let raw = null;
    try { raw = localStorage.getItem(SOURCE_MEMORY); } catch { /* no storage: nothing to move */ }
    const payload = migrationPayload(raw);
    if (!payload) return;
    try {
      await api.importSources(payload.source_by_config);
      try { localStorage.removeItem(SOURCE_MEMORY); } catch { /* keep: harmless */ }
      await refreshMemory();
    } catch { /* keep the old memory; the next visit tries again */ }
  };

  const renderState = () => {
    clear(stateHost);
    if (!cat) return;
    // user mode: nothing while commands can be started; else one plain sentence. The details are for developer mode.
    if (!developerMode()) {
      if (!cat.can_launch) stateHost.append(h('span', { class: 'lc-why' }, `Commands cannot be started from this page: ${cat.reason}`));
      return;
    }
    put(stateHost, cat.can_launch ? badge('starting commands: on', 'tp') : badge('starting commands: off', 'warn', cat.reason),
      cat.can_launch ? null : h('span', { class: 'lc-why' }, cat.reason),
      h('span', { class: 'lc-why', title: cat.runs_root }, cat.env_local ? ' · defaults from commands/env.local.sh' : ' · no commands/env.local.sh (script defaults)'));
  };

  /** @returns {ReturnType<typeof commandPicker> | null} the list, while it is open */
  const renderCommands = () => {
    // 2026-12-22 (owner: "options appear only if I select something"): one line with the chosen command; a click swaps the form for the
    // list with its search box (launcher_picker.js), a choice brings the form back
    clear(cmdHost);
    const cur = selected();
    const open = pickerOpen || !cur;
    formHost.hidden = open;
    const show = (/** @type {boolean} */ on) => {
      pickerOpen = on;
      const p = renderCommands();
      if (p) p.focus();
      else /** @type {HTMLElement | null} */ (cmdHost.querySelector('.lc-pick'))?.focus();
    };
    if (cur) {
      cmdHost.append(h('button', { type: 'button', class: 'lc-pick', 'aria-expanded': open ? 'true' : 'false', title: open ? 'Back to the form (Esc)' : 'Choose another command',
        onclick: () => show(!open) },
      h('span', { class: 'lc-cmd-main' }, h('span', { class: 'lc-pick-title' }, cur.title), goalLine(cur)), h('span', { class: 'lc-pick-act' }, open ? 'Cancel' : 'All commands')));
    }
    if (!open) return null;
    const picker = commandPicker({ commands: cat.commands, current: ts.command, developer: developerMode(), close: cur ? () => show(false) : null,
      choose: (id) => { ts.command = id; renderForm(); show(false); } });
    cmdHost.append(picker.el);
    return picker;
  };

  /**
   * A closed part of the form. Its line shows the values that matter while it is closed; open / closed is kept per command.
   * @param {LCommand} c @param {string} key @param {string} title @param {any[]} params @param {Record<string, string>} v
   * @param {{all?: boolean}} o @param {...(Node | null)} body
   */
  const fold = (c, key, title, params, v, o, ...body) => {
    const k = `${c.id}.${key}`;
    const sum = h('span', { class: 'lc-fold-sum' });
    const el = h('details', { class: 'lc-foldbox', open: !!ts.folds[k], ontoggle: (/** @type {Event} */ e) => {
      if (e.target === el) ts.folds[k] = /** @type {HTMLDetailsElement} */ (el).open;
    } }, h('summary', null, h('span', { class: 'lc-fold-title' }, title), sum), h('div', { class: 'lc-fold-body' }, ...body.filter((x) => !!x)));
    /** @type {any} */ (el)._sync = (/** @type {Record<string, string>} */ now) => { sum.textContent = foldSummary(c, params, now, o); sum.title = foldSummary(c, params, now, { ...o, max: 99 }); };
    /** @type {any} */ (el)._sync(v);
    return el;
  };

  /**
   * Every config of the reference's config_collection.py, grouped like the registry, with a filter box and the
   * builder / override registry of the chosen one (Settings > Model configs chooses the file).
   * @param {string} id @param {any} p @param {Record<string, string>} v @param {(x: string) => void} set
   * @param {{inline?: boolean, close?: () => void}} [o] inline: in a line of the card, which already shows the name: only the filter and the
   * list; ``close`` closes that line
   */
  const configPicker = (id, p, v, set, o = {}) => {
    const cf = cat.configs;
    const info = h('div', { class: 'lc-cfg-info' });
    // closed: one line with the full name; open: the filter and the list (favourites first). A click or Enter on a config closes it again.
    const select = /** @type {HTMLSelectElement} */ (h('select', { class: 'select lc-cfg-list', size: 10, 'aria-label': p.label }));
    const nameBtn = h('button', { id, type: 'button', class: 'lc-cfg-name', 'aria-expanded': 'false', title: 'Choose another config' });
    const panel = h('div', { class: 'lc-cfg-panel', hidden: !o.inline });
    const paintName = () => clear(nameBtn).append(h('span', { class: 'lc-cfg-cur' }, select.value || v[p.name] || 'choose a config…'), h('span', { class: 'lc-pick-act' }, panel.hidden ? 'Change' : 'Done'));
    const openList = (/** @type {boolean} */ on) => {
      if (o.inline) {
        if (!on) { if (o.close) o.close(); return; }
        search.value = '';
        fill('');
        select.selectedOptions[0]?.scrollIntoView({ block: 'nearest' });
        return;
      }
      panel.hidden = !on;
      nameBtn.setAttribute('aria-expanded', on ? 'true' : 'false');
      if (on) { search.value = ''; fill(''); }
      paintName();
      (on ? search : nameBtn).focus();
      if (on) select.selectedOptions[0]?.scrollIntoView({ block: 'nearest' });
    };
    nameBtn.addEventListener('click', () => openList(panel.hidden));
    panel.addEventListener('keydown', (e) => {
      if ((e.key !== 'Escape' && e.key !== 'Enter') || (e.key === 'Enter' && e.target === star)) return;
      e.preventDefault();
      const q = search.value.trim().toLowerCase();
      if (e.key === 'Enter' && e.target === search && q && !select.value.toLowerCase().includes(q)) {   // Enter after typing takes the first match
        const hit = [...select.options].find((o) => o.value !== v[p.name] && !o.disabled);   // (the list always keeps the current config too)
        if (!hit) return;
        select.value = hit.value;
        select.dispatchEvent(new Event('change'));
      }
      openList(false);
    });
    select.addEventListener('click', (e) => { if (e.target instanceof HTMLOptionElement) openList(false); });
    const favs = () => /** @type {string[]} */ (settings.get('configs.favorites', []) || []);
    const star = /** @type {HTMLButtonElement} */ (h('button', { type: 'button', class: 'btn lc-cfg-star' }));
    const paintStar = () => {
      const on = favs().includes(select.value);
      star.textContent = on ? '★' : '☆';
      star.title = on ? 'Remove from My configs' : 'Add to My configs (shown first in every Config picker; also in Settings > Model configs)';
      star.setAttribute('aria-pressed', on ? 'true' : 'false');
      star.setAttribute('aria-label', star.title);
    };
    star.addEventListener('click', async () => {
      const cur = select.value || v[p.name];
      if (!cur) return;
      const list = favs();
      const next = list.includes(cur) ? list.filter((x) => x !== cur) : [...list, cur];
      try {
        await settings.put({ 'configs.favorites': next });
        toast(list.includes(cur) ? `${cur} removed from My configs` : `${cur} added to My configs`);
      } catch (err) {
        toast(`could not save My configs: ${/** @type {any} */ (err).message || err}`, 'error');
      }
      fill(search.value);
    });
    const fill = (/** @type {string} */ filter) => {
      const cur = v[p.name] || p.default || '';
      clear(select);
      const groups = configOptions(cf, cur, filter, favs());
      for (const g of groups) {
        select.append(h('optgroup', { label: `${g.label} (${g.items.length})` },
          g.items.map((it) => h('option', { value: it.value, title: it.title, selected: it.value === cur }, it.label))));
      }
      select.value = cur;
      info.textContent = configInfo(cf, cur) || (cur ? '' : 'choose a config');
      paintStar();
      paintName();
    };
    select.addEventListener('change', () => { set(select.value); info.textContent = configInfo(cf, select.value); paintStar(); paintName(); });
    const search = /** @type {HTMLInputElement} */ (h('input', { class: 'input lc-cfg-filter', type: 'search', placeholder: `filter ${cf.configs.length} configs…`, spellcheck: 'false', 'aria-label': `${p.label}: filter` }));
    search.addEventListener('input', () => fill(search.value));
    fill('');
    const off = settings.on('configs.favorites', () => { if (select.isConnected) fill(search.value); else off(); });
    if (o.inline) {
      search.id = id;
      search.dataset.autofocus = '';
      panel.append(h('div', { class: 'lc-cfg-row' }, search, star), select);
    } else panel.append(search, select);
    const el = h('div', { class: 'lc-cfg' }, o.inline ? null : h('div', { class: 'lc-cfg-row' }, nameBtn, star), panel, info);
    /** @type {any} */ (el)._opened = () => openList(true);
    return el;
  };

  /**
   * @param {any} p @param {Record<string, string>} v @param {LCommand} c
   * @param {{close: () => void} | null} [inLine] the field stands in a line of the card: a choice closes it
   * @returns {HTMLElement}
   */
  const configOf = (/** @type {LCommand} */ c) => String((roleParams(c).config || {}).name || '');
  const field = (p, v, c, inLine = null) => {
    const id = `lc-${c.id}-${p.name.replace(/[^A-Za-z0-9]/g, '_')}`;
    const sf = sourceFields(c);
    const set = (/** @type {string} */ x) => {
      const was = { ...v };
      v[p.name] = x;
      ts.touched[c.id] = true;
      delete ts.recentNote[c.id];
      let redraw = false;
      if (p.role === 'config') {   // the run is named after it
        Object.assign(v, withConfig(c, was, x));
        for (const el of formHost.querySelectorAll('.lc-name-config')) el.textContent = `${x}_`;
      }
      if (p.role === 'training_run') training.typed();
      if (sf && p.name === sf.config) {   // a config brings back the Source (and local data root) last used with it (as the dataset browser)
        const before = v[sf.source];
        const mem = (cat.source_by_config || {})[x];
        if (mem && sf.choices.includes(mem.source)) {
          v[sf.source] = mem.source;
          redraw = crossesScene(before, mem.source);   // the Recording fields appear / disappear with this Source
          if (mem.source === 'local' && sf.root) {
            v[sf.root] = mem.data_root || '';
            const rootInput = formHost.querySelector(`.lc-field[data-name="${sf.root}"] input`);   // the field is on the page: show it
            if (rootInput instanceof HTMLInputElement) rootInput.value = v[sf.root];
          }
        }
      }
      ts.values[c.id] = { ...v };
      markChanged();
      if (redraw || shownChanges(c.params, was, v)) { renderForm(); return; }
      if (c.params.some((q) => /** @type {any} */ (q).by_run === p.name)) loadReplay(c, v, x);
      if (sf && [sf.config, sf.split, sf.root, sf.sha].includes(p.name)) sourceChanged(c, v, p.name === sf.root || p.name === sf.sha);
    };
    const lockedBy = replacedBy(c, v)[p.name];
    if (sf && p.name === sf.source && !lockedBy) return sourcePanel(p, v, c, sf, id);
    if (lockedBy) {   // either / or: a preset is chosen, so this value comes from the preset
      return h('div', { class: 'lc-field lc-locked', dataset: { name: p.name } },
        h('label', null, p.label),
        h('div', { class: 'lc-locked-v' }, `set by the preset: ${lockedBy}`));
    }
    /** @type {HTMLElement} */ let input;
    if (p.kind === 'preset') {   // Use: Config | Preset (either / or)
      const choices = (p.choices || []).filter((/** @type {string} */ x) => x);
      const cur = v[p.name] || '';
      const pick = /** @type {HTMLSelectElement} */ (h('select', { id, class: 'select', hidden: !cur },
        choices.map((/** @type {string} */ x) => h('option', { value: x, selected: x === cur }, presetLabel(p, x)))));
      pick.addEventListener('change', () => { set(pick.value); renderForm(); });
      const seg = h('div', { class: 'seg lc-use', role: 'radiogroup', 'aria-label': 'Use a config or a preset' },
        ...[['', 'Config'], ['preset', 'Preset']].map(([mode, text]) => {
          const on = mode ? !!cur : !cur;
          const b = h('button', { type: 'button', role: 'radio', 'aria-checked': on ? 'true' : 'false', class: `seg-btn ${on ? 'on' : ''}` }, text);
          b.addEventListener('click', () => { if (on) return; set(mode ? (ts.lastPreset && ts.lastPreset[c.id]) || choices[0] || '' : ''); renderForm(); });
          return b;
        }));
      if (cur) { ts.lastPreset = ts.lastPreset || {}; ts.lastPreset[c.id] = cur; }
      return h('div', { class: 'lc-field', dataset: { name: p.name } },
        h('div', { class: 'lc-label-row' }, h('label', { for: id }, 'Use')), h('div', { class: 'lc-use-row' }, seg, pick));
    }
    if (p.kind === 'bool') {
      input = h('input', { id, type: 'checkbox', role: 'switch', class: 'sx-switch', checked: v[p.name] === '1', onchange: (/** @type {Event} */ e) => set(/** @type {HTMLInputElement} */ (e.target).checked ? '1' : '') });
    } else if (p.role === 'run_name' && v[configOf(c)]) {
      const config = () => (ts.values[c.id] || v)[configOf(c)];
      input = h('span', { class: 'lc-name-row' }, h('span', { class: 'lc-name-config' }, `${typedName(modeOf(c, v), config())}_`),
        h('input', { id, class: 'input', type: 'text', value: nameSuffix(v[p.name] || '', config()), spellcheck: 'false', maxlength: 40, placeholder: 'your addition (optional)', 'aria-label': 'Your addition to the run name',
          oninput: (/** @type {Event} */ e) => set(runNameOf(config(), /** @type {HTMLInputElement} */ (e.target).value)) }));
    } else if (onlyChoice(p)) {
      input = h('div', { id, class: 'lc-fixed' }, (p.labels && p.labels[0]) || p.choices[0]);
    } else if (p.kind === 'choice') {
      const cur = v[p.name] || p.default || '';
      const byRun = /** @type {any} */ (p).by_run;
      const opts = byRun ? runChoices(p, ts.replay[v[byRun] || '']) : (p.choices || []).map((/** @type {string} */ x, /** @type {number} */ i) => ({ value: x, label: (p.labels && p.labels[i]) || x, ok: true, reason: '' }));
      input = h('select', { id, class: 'select', value: cur, onchange: (/** @type {Event} */ e) => set(/** @type {HTMLSelectElement} */ (e.target).value) },
        opts.map((o) => h('option', { value: o.value, selected: o.value === cur, disabled: !o.ok, title: o.reason || null }, o.ok ? o.label : `${o.label} (not for this run)`)));
    } else if (p.kind === 'config' && cat.configs && Array.isArray(cat.configs.configs) && cat.configs.configs.length) {
      input = configPicker(id, p, v, set, inLine ? { inline: true, close: inLine.close } : {});
    } else if (p.kind === 'run') {
      const runs = (cat.export_runs || []);
      input = h('select', { id, class: 'select', value: v[p.name] || '', onchange: (/** @type {Event} */ e) => set(/** @type {HTMLSelectElement} */ (e.target).value) },
        h('option', { value: '' }, runs.length ? 'choose a run…' : 'no exported runs'), runs.map((/** @type {string} */ r) => h('option', { value: r }, r)));
    } else {
      const sugg = [...new Set([...knownCheckpoints(p, v, c), ...suggestions(p)])];   // checkpoints of the recent setups + recent values (form memory) + the field's choices
      const listId = sugg.length ? `${id}-list` : null;
      input = h('input', {
        id, class: 'input', type: 'text', value: v[p.name] ?? '', spellcheck: 'false', list: listId,
        placeholder: p.required ? 'required' : (p.kind === 'sequences' ? 'empty = all sequences'
          : p.kind === 'radar_filter' ? 'empty = off; e.g. static_below_ground ; rcs < -20' : (/^empty = [^,;.(:]+/.exec(p.help || '') || [''])[0].trim()),
        inputmode: p.kind === 'int' && !(/** @type {any} */ (p).minus_one) ? 'numeric' : null,   // -1 needs the minus key
        oninput: (/** @type {Event} */ e) => set(/** @type {HTMLInputElement} */ (e.target).value),
        dataset: browseMode(p.kind) ? { fullValue: '' } : {},   // a path that does not fit is shown in full on hover and focus
      });
      const textInput = /** @type {HTMLInputElement} */ (input);
      if (listId) input = h('span', null, input, h('datalist', { id: listId }, sugg.map((x) => h('option', { value: x }))));
      if (browseMode(p.kind)) {   // Browse… : a file explorer of the model machine's folders (launcher_browse.js)
        const browseBtn = h('button', { type: 'button', class: 'btn btn-sm lc-browse-btn', 'aria-haspopup': 'dialog',
          title: "Browse the model machine's folders" }, 'Browse…');
        browseBtn.addEventListener('click', () => {
          browseClose();
          browseClose = openBrowser({ api, ctx, param: p, value: textInput.value,
            onPick: (path) => writePath(id, path, inLine && p.role === 'checkpoint' ? inLine.close : null) });
        });
        input = h('span', { class: 'lc-path-row' }, input, browseBtn);
      }
      if (p.kind === 'config' && cat.configs && cat.configs.error) input = h('span', null, input, h('div', { class: 'lc-cfg-info warn' }, `config list: ${cat.configs.error}`));
    }
    // calm form (2026-12-05): label + control; the explanation and the default are one click away (ⓘ)
    ts.help = ts.help || {};
    const hasHelp = !!(p.help || p.default);
    const open = !!ts.help[`${c.id}.${p.name}`];
    const info = hasHelp ? h('button', { id: `${id}-i`, type: 'button', class: `lc-i ${open ? 'on' : ''}`, 'aria-expanded': open ? 'true' : 'false',
      'aria-label': `About ${p.label}`, title: 'What is this?' }, 'ⓘ') : null;
    const helpBox = h('div', { class: 'lc-help', hidden: !open }, p.help || '',
      p.default && p.role !== 'run_name' ? h('div', { class: 'lc-def' }, `Default ${p.default} (${p.default_source === 'script' ? 'built in' : p.default_source})`) : null,
      typeof p.last === 'string' && p.last !== (p.default ?? '') ? h('div', { class: 'lc-def' }, `Last run: ${p.last || '(empty)'}`) : null);
    if (info) info.addEventListener('click', () => { ts.help[`${c.id}.${p.name}`] = !open; renderForm(); });
    const head = h('div', { class: 'lc-label-row' },
      h('label', { for: id }, p.label, p.required ? h('span', { class: 'lc-req' }, ' *') : null), info);
    const gone = p.role === 'checkpoint' || p.role === 'data_root'
      ? h('div', { class: 'lc-missing', hidden: true, role: 'status', dataset: { name: p.name, role: p.role } }) : null;
    const now = () => ts.values[c.id] || v;
    const recents = inLine && p.role === 'checkpoint' ? recentCheckpoints(() => knownCheckpoints(p, now(), c), () => String(now()[p.name] || '').trim(),
      (path) => writePath(id, path, inLine.close)) : null;
    return h('div', { class: `lc-field lc-k-${p.kind} ${browseMode(p.kind) ? 'lc-wide' : ''}`, dataset: { name: p.name } }, head, input, p.role === 'training_run' ? training.el : null, gone, helpBox,
      p.setting ? saveDefault(p, v) : null, recents);
  };

  /** The checkpoints of the recent setups for this field, those of the chosen config first. @param {any} p @param {Record<string, string>} v @param {LCommand} c */
  const knownCheckpoints = (p, v, c) => {
    const rp = roleParams(c);
    return checkpointSuggestions(p, setupsOf(c.id), rp.config ? v[rp.config.name] || '' : '');
  };

  // "Training run id": the checkpoint of the form is taken from that training run (training_run.js)
  const roleOf = (/** @type {string} */ role) => { const c = selected(); return c ? /** @type {any[]} */ (c.params).find((p) => p.role === role) : null; };
  const roleValue = (/** @type {string} */ role) => { const p = roleOf(role); return p ? String((ts.values[ts.command] || {})[p.name] || '').trim() : ''; };
  const training = createTrainingRun(ctx, {
    run: () => roleValue('training_run'),
    file: () => roleValue('checkpoint'),
    fill: (path) => {
      const p = roleOf('checkpoint'), input = p && formHost.querySelector(`.lc-field[data-name="${CSS.escape(p.name)}"] input`);
      if (!(input instanceof HTMLInputElement)) return;
      input.value = path;
      input.dispatchEvent(new Event('input', { bubbles: true }));
    },
    changed: () => { syncRows(); paintStart(); },
    config: () => roleValue('config'),
    hasConfig: (name) => { const p = roleOf('config'); return !!p && (!(p.choices || []).length || p.choices.includes(name)); },
    fillConfig: (name) => {
      const c = selected();
      if (!c || !roleOf('config')) return;
      ts.values[c.id] = withConfig(c, ts.values[c.id] || initialValues(c, undefined), name);
      ts.touched[c.id] = true;
      renderForm();
    },
  });
  /** Start is off while the checkpoint of the training run is not there. */
  const paintStart = () => {
    const b = /** @type {HTMLButtonElement | null} */ (formHost.querySelector('.lc-startbar .btn-primary')), c = selected();
    if (!b || !c || !cat || !cat.can_launch) return;
    const why = training.blocked();
    b.disabled = !!why;
    b.title = why ? `Training run id: ${why}` : `runs commands/${c.script}`;
  };

  /** A path chosen with a button goes the same way as typing: values, changed marker, Source. @param {string} id @param {string} path @param {(() => void) | null} close */
  const writePath = (id, path, close) => {
    const live = document.getElementById(id);   // the form may have been drawn again meanwhile: the input that is on the page now
    if (!(live instanceof HTMLInputElement)) return;
    live.value = path;
    live.dispatchEvent(new Event('input', { bubbles: true }));
    if (close) close(); else live.focus();
  };

  // ------------------------------------------------------------------ the run card
  /**
   * Problems of the values found outside the form: a checkpoint / data folder that is gone, a source that has not got the split.
   * @param {LCommand} c @param {Record<string, string>} v @returns {Record<string, string>}
   */
  const rowWarns = (c, v) => {
    /** @type {Record<string, string>} */ const out = {};
    const sf = sourceFields(c);
    const source = sf ? v[sf.source] || 'remote' : '';
    const tr = roleOf('training_run');
    if (tr && String(v[tr.name] || '').trim() && training.blocked()) out[tr.name] = 'Start is off until its checkpoint is here';
    for (const p of /** @type {any[]} */ (c.params)) {
      if (p.role === 'checkpoint' || (p.role === 'data_root' && (!sf || source === 'local'))) out[p.name] = missingText(c, v, p.name, p.role);
    }
    if (sf && cat && cat.can_launch) {
      const rows = sourceRows(sf.choices, ts.ds[dsKey(v, sf)], sf.split ? v[sf.split] || '' : '', sf.root ? v[sf.root] || '' : '');
      const on = rows.find((r) => r.value === source);
      if (on && on.tone === 'warn') out[sf.source] = on.detail;
    }
    return out;
  };

  /** One line of the card. @param {LCommand} c @param {import('./launcher_calm_logic.js').Row} row @param {Record<string, string>} v @param {(Node | null)[]} body */
  const rowBox = (c, row, v, body) => {
    const k = `${c.id}.row.${row.key}`;
    return line({ cmdId: c.id, key: row.key, label: row.label, cls: row.key === 'options' ? 'lc-row-quiet' : '', open: !!ts.folds[k], onToggle: (on) => { ts.folds[k] = on; },
      says: (now) => rowText(c, row, now, rowWarns(c, now)), enterCloses: row.key !== 'options',
      onOpen: () => { formHost.querySelectorAll(`[data-row="${CSS.escape(row.key)}"] .lc-cfg`).forEach((el) => /** @type {any} */ (el)._opened()); } }, v, ...body);
  };

  // Compute box: batch size first, then workers; rarely changed compute knobs stay under Advanced
  const isCompute = (/** @type {any} */ p) => !!p.setting && !p.advanced;
  const byParallel = (/** @type {any} */ a, /** @type {any} */ b) => Number(b.kind === 'parallel') - Number(a.kind === 'parallel');
  /** @param {LCommand} c @param {any[]} compute @param {Record<string, string>} v */
  const computeFold = (c, compute, v) => fold(c, 'compute', 'Compute', compute, v, { all: true },
    h('div', { class: 'lc-compute-sub' }, 'your defaults: Settings › Compute'),
    h('div', { class: 'lc-compute-grid' }, ...compute.map((p) => field(p, v, c))));

  /**
   * The editors inside a line. @param {LCommand} c @param {import('./launcher_calm_logic.js').Row} row @param {Record<string, string>} v @param {(p: any) => boolean} inPanel
   * @returns {(Node | null)[]}
   */
  const rowBody = (c, row, v, inPanel) => {
    if (row.key !== 'options') {
      const close = { close: () => closeLine(lineId(c.id, row.key)) };
      const order = row.key === 'checkpoint' ? [...row.params].sort((a, b) => Number(b.role === 'training_run') - Number(a.role === 'training_run')) : row.params;   // the training first, its file below
      const fields = order.filter((p) => !inPanel(p)).map((p) => field(p, v, c, close));
      return row.key === 'amount' ? [h('div', { class: 'lc-compute-grid' }, ...fields)] : fields;
    }
    const compute = row.params.filter(isCompute).sort(byParallel);
    const plain = row.params.filter((p) => !p.advanced && !isCompute(p));
    const adv = row.params.filter((p) => p.advanced);
    return [...plain.map((p) => field(p, v, c)), compute.length ? computeFold(c, compute, v) : null,
      adv.length ? fold(c, 'advanced', 'Advanced', adv, v, {}, ...adv.map((p) => field(p, v, c))) : null];
  };

  /** Bring the closed lines (and the recent checkpoints) up to date with the values and the late answers. */
  const syncRows = () => {
    const c = selected();
    if (!c) return;
    const v = ts.values[c.id] || {};
    formHost.querySelectorAll('.lc-rowbox').forEach((el) => /** @type {any} */ (el)._sync(v));
    formHost.querySelectorAll('.lc-ck-recents').forEach((el) => /** @type {any} */ (el)._sync());
  };

  // ------------------------------------------------------------------ Source panel (remote / local / mirror)
  // owner request 2026-12-06 ("select the local dataset / remote dataset for a given config", as the dataset browser's
  // azure / local switch): every source with where its data is for the chosen config and split, read from the config
  // itself (17_data_source.sh); the Local data root sits under Local; each config remembers its Source.
  ts.ds = ts.ds || {};
  // head-only re-run presets by the sensors of the chosen run (W38): {run: {groups, presets: {name: {ok, reason}}}}
  ts.replay = ts.replay || {};
  ts.replayTried = ts.replayTried || {};   // runs asked once (a failed answer is not asked again on every redraw)
  /** The run of a field that other fields' choices depend on changed: ask which choices its sensors allow, draw again.
   * @param {LCommand} c @param {Record<string, string>} v @param {string} run */
  const loadReplay = async (c, v, run) => {
    if (!run || ts.replay[run]) { fixByRun(c, v); renderForm(); return; }
    try {
      ts.replay[run] = await api.replayPresets(run);
    } catch { return; }   // unknown: every choice stays selectable, the backend refuses at Start
    if (disposed || v[/** @type {any} */ (c.params.find((p) => /** @type {any} */ (p).by_run) || {}).by_run] !== run) return;
    fixByRun(c, v);
    renderForm();
  };
  /** A choice the chosen run cannot do goes back to the parameter's default. @param {LCommand} c @param {Record<string, string>} v */
  const fixByRun = (c, v) => {
    for (const p of c.params) {
      const by = /** @type {any} */ (p).by_run;
      if (!by || !v[p.name]) continue;
      const bad = runChoices(p, ts.replay[v[by] || '']).find((o) => o.value === v[p.name] && !o.ok);
      if (bad) { v[p.name] = p.default || (p.choices || [])[0] || ''; ts.values[c.id] = { ...v }; }
    }
  };
  /** @type {{c: LCommand, v: Record<string, string>, sf: any, rows: HTMLElement, root: HTMLElement | null} | null} */
  let src = null;
  /** @type {ReturnType<typeof setTimeout> | null} */ let srcTimer = null;
  let srcSeq = 0;   // only the newest request's answer is used (a slow poll never overwrites a Check again)
  const DS_TTL_MS = 10 * 60 * 1000;   // as the backend keeps it
  const dsKey = (/** @type {Record<string, string>} */ v, /** @type {any} */ sf) => [v[sf.config] || '',
    sf.root ? (v[sf.root] || '').trim() : '', sf.sha ? (v[sf.sha] || '').trim() : ''].join('\n');

  /** @param {boolean} [refresh] */
  const loadSource = async (refresh = false) => {
    if (!src || !cat || !cat.can_launch) { paintSource(); return; }
    const { v, sf } = src;
    const key = dsKey(v, sf);
    const [config, root, sha] = key.split('\n');
    if (!config) { paintSource(); return; }
    const have = ts.ds[key];
    if (have && have.state !== 'probing' && !refresh && Date.now() - (have._at || 0) < DS_TTL_MS) { paintSource(); return; }
    if (!src.rows.childNodes.length) paintSource();   // a new panel: its buttons ("reading the config…") are there when the focus comes back
    const seq = ++srcSeq;
    /** @type {any} */ let got;
    try {
      got = await api.dataSource(config, root, sha, refresh);
    } catch (err) {
      got = { state: 'error', error: /** @type {any} */ (err).message || String(err) };
    }
    if (seq !== srcSeq) return;   // a newer request is on its way
    ts.ds[key] = { ...got, _at: Date.now() };
    if (disposed || !src || dsKey(src.v, src.sf) !== key) return;
    paintSource();
    if (ts.ds[key].state === 'probing') {
      if (srcTimer) clearTimeout(srcTimer);
      srcTimer = setTimeout(() => { if (src && src.rows.isConnected) loadSource(); }, 2000);
    }
  };

  const paintSource = () => {
    if (!src) return;
    const { c, v, sf, rows } = src;
    const key = dsKey(v, sf);
    const info = !cat || !cat.can_launch ? { state: 'unavailable', reason: cat ? cat.reason : '' } : ts.ds[key];
    const cur = v[sf.source] || 'remote';
    const focused = rows.contains(document.activeElement) ? /** @type {HTMLElement} */ (document.activeElement).id : '';   // a click or a late answer keeps the keyboard here
    clear(rows);
    for (const r of sourceRows(sf.choices, info, sf.split ? v[sf.split] || '' : '', sf.root ? v[sf.root] || '' : '')) {
      const on = r.value === cur;
      const b = h('button', { id: `${rows.id}-${r.value}`, type: 'button', role: 'radio', 'aria-checked': on ? 'true' : 'false', class: `lc-src-row ${on ? 'on' : ''}` },
        h('span', { class: 'lc-src-dot' }),
        h('span', { class: 'lc-src-main' },
          h('span', { class: 'lc-src-title' }, r.title),
          on && r.path ? h('span', { class: 'lc-src-path mono', dataset: { full: r.path } }, r.path) : null,
          on || r.tone === 'ok' ? h('span', { class: `lc-src-detail tone-${r.tone}` }, r.detail) : null));
      if (!on) b.title = [r.path, r.detail].filter(Boolean).join('\n');   // the others explain themselves on hover and once chosen
      b.addEventListener('click', () => {
        if (on) return;
        const redraw = crossesScene(cur, r.value);   // the Recording fields appear / disappear
        v[sf.source] = r.value;
        ts.touched[c.id] = true;
        delete ts.recentNote[c.id];
        ts.values[c.id] = { ...v };
        markChanged();
        if (redraw) renderForm();
        else paintSource();
      });
      rows.append(b);
    }
    if (src.root) src.root.hidden = cur !== 'local';
    if (focused) document.getElementById(focused)?.focus();
    syncRows();
  };

  /** @param {LCommand} c @param {Record<string, string>} v @param {boolean} typed */
  const sourceChanged = (c, v, typed) => {
    if (!src || src.c !== c) return;
    if (srcTimer) clearTimeout(srcTimer);
    paintSource();
    srcTimer = setTimeout(() => loadSource(), typed ? 1200 : 0);   // a typed folder / SHA: look once typing pauses
  };

  /** @param {any} p @param {Record<string, string>} v @param {LCommand} c @param {any} sf @param {string} id */
  const sourcePanel = (p, v, c, sf, id) => {
    const rows = h('div', { id, class: 'lc-src', role: 'radiogroup', 'aria-label': p.label });
    const rootP = sf.root ? c.params.find((x) => x.name === sf.root) : null;
    const root = rootP ? h('div', { class: 'lc-src-root' }, field({ ...rootP, advanced: false, label: 'Local data root (empty = the config\'s local path)' }, v, c)) : null;
    src = { c, v, sf, rows, root };
    const again = h('button', { type: 'button', class: 'lc-save-def', title: 'read the config and the folders again' }, 'Check again');
    again.addEventListener('click', () => loadSource(true));
    queueMicrotask(() => loadSource());
    return h('div', { class: 'lc-field lc-k-source', dataset: { name: p.name } },
      h('div', { class: 'lc-label-row' }, h('label', { for: id }, p.label), again), rows, root);
  };

  /**
   * Compute parameters (batch size, workers, ...) keep a default in Settings > Compute: "Save as my default" stores
   * the value in the form, and every form starts from it from then on.
   * @param {any} p @param {Record<string, string>} v
   */
  const saveDefault = (p, v) => {
    const link = h('button', { type: 'button', class: 'lc-save-def', title: `Store in Settings > Compute (${p.setting}); every Run Control form starts from it` }, 'Save as my default');
    const sync = () => { const x = String(v[p.name] ?? '').trim(); link.hidden = !x || x === String(p.default ?? ''); };
    link.addEventListener('click', async () => {
      const x = String(v[p.name] ?? '').trim();
      const val = /^\d+$/.test(x) && p.setting !== 'compute.batch' ? Number(x) : x;
      try {
        await settings.put({ [p.setting]: val });
        toast(`${p.label}: ${x} is now your default`);
        await loadCatalog();
      } catch (err) {
        toast(`could not save: ${/** @type {any} */ (err).message || err}`, 'error');
      }
    });
    sync();
    link.dataset.sync = '1';
    /** @type {any} */ (link)._sync = sync;
    return link;
  };

  const markChanged = () => {
    formHost.querySelectorAll('.lc-save-def').forEach((el) => { const f = /** @type {any} */ (el)._sync; if (f) f(); });
    const c = selected();
    if (!c) return;
    const v = ts.values[c.id] || initialValues(c, undefined);
    const ch = new Set(changedParams(c, v));
    for (const el of Array.from(formHost.querySelectorAll('.lc-field'))) {
      el.classList.toggle('changed', ch.has(/** @type {HTMLElement} */ (el).dataset.name || ''));
    }
    paintMissing();
    training.sync();
    paintStart();
    paintFolder();
    formHost.querySelectorAll('.lc-foldbox').forEach((el) => /** @type {any} */ (el)._sync(v));
    paintRecentOn();
  };

  // ------------------------------------------------------------------ Recent setups
  // owner request 2026-12-06: "store recent config / checkpoints / database path (local / azure) .. to load the last one".
  // The backend keeps the combinations of every Start (config + checkpoint + source + local data root, with the split
  // and SHAs); the strip above the fields loads one into the form, pins it or forgets it.
  /** @type {HTMLElement | null} */ let recentEl = null;
  /** @type {{el: HTMLElement, s: any}[]} */ let recentRows = [];
  let recentSeq = 0;
  const setupsOf = (/** @type {string} */ id) => /** @type {any[]} */ ((ts.setups[id] || {}).items || []);

  /** @param {LCommand} c */
  const lastValues = (c) => Object.fromEntries(c.params.map((p) => [p.name, /** @type {any} */ (p).last]).filter((e) => typeof e[1] === 'string'));

  /** What to say when the file / folder of a field is known to be gone, else ''. @param {LCommand} c @param {Record<string, string>} v @param {string} name @param {string} role */
  const missingText = (c, v, name, role) => {
    const val = String(v[name] || '').trim();
    const isCk = role === 'checkpoint';
    const gone = !!val && setupsOf(c.id).some((s) => (isCk ? s.checkpoint === val && s.status?.checkpoint === 'missing' : s.data_root === val && s.status?.data_root === 'missing'));
    return gone ? `This ${isCk ? 'file' : 'folder'} no longer exists on the model machine.` : '';
  };

  /** Keep the "no longer exists" notes under the checkpoint / data root fields in step with the values and the answer. */
  const paintMissing = () => {
    const c = selected();
    if (!c) return;
    const v = ts.values[c.id] || {};
    for (const el of Array.from(formHost.querySelectorAll('.lc-missing'))) {
      const e = /** @type {HTMLElement} */ (el);
      e.textContent = missingText(c, v, e.dataset.name || '', e.dataset.role || '');
      e.hidden = !e.textContent;
    }
    syncRows();
  };

  /** Mark the row that equals the current form values (typing moves it), and the note above the list. */
  const paintRecentOn = () => {
    const c = selected();
    if (!c || !recentEl) return;
    const v = ts.values[c.id] || {};
    for (const r of recentRows) {
      const on = setupMatches(c, v, r.s);
      r.el.classList.toggle('on', on);
      r.el.setAttribute('aria-selected', on ? 'true' : 'false');
    }
    const note = recentEl.querySelector('.lc-recent-note');
    if (note && !ts.recentNote[c.id]) note.remove();
  };

  const firstField = () => /** @type {HTMLElement | null} */ (formHost.querySelector('.lc-rows > .lc-rowbox > summary, .lc-fields .lc-cfg-name, .lc-fields input, .lc-fields select'));
  const focusRecent = (/** @type {LCommand} */ c) => document.getElementById(lineId(c.id, 'recent'))?.focus();

  /** @param {string} id */
  const focusRow = (id) => {
    const r = recentRows.find((x) => x.s.id === id) || recentRows[0];
    if (r) r.el.focus();
  };

  /** Put a setup into the form (what applies; the rest is said in a toast). @param {LCommand} c @param {any} s @param {boolean} [auto] */
  const loadSetup = (c, s, auto = false) => {
    const before = { ...(ts.values[c.id] || {}) };
    const r = applySetup(c, before, s, { auto });
    if (!r.filled.length) { if (!auto) toast(r.skipped.map((k) => `${k.role}: ${k.why}`).join('; ') || 'nothing in this setup applies here', 'warn'); return false; }
    ts.values[c.id] = r.values;
    ts.undo[c.id] = { before };
    ts.touched[c.id] = !auto;
    ts.recentFocus[c.id] = s.id;
    const lbl = setupLabel(s).text;
    ts.recentNote[c.id] = { text: auto ? `Loaded your last setup: ${lbl}` : `Loaded: ${lbl}`, notes: r.notes };
    if (!auto) {
      const left = r.skipped.map((k) => `${k.role} (${k.why})`);
      toast(left.length ? `Loaded, not filled: ${left.join('; ')}` : `Loaded ${lbl}${r.notes.length ? ` (${r.notes.join(', ')})` : ''}`, left.length ? 'warn' : 'info');
    }
    if (!auto) ts.recentOpen = false;
    renderForm();
    ts.undo[c.id].after = { ...ts.values[c.id] };
    if (!auto) focusRecent(c);   // not Start: a held Enter key must not start a run
    return true;
  };

  /** @param {LCommand} c */
  const undoLoad = (c) => {
    const u = ts.undo[c.id];
    if (!u) return;
    ts.values[c.id] = u.before;
    ts.touched[c.id] = true;
    delete ts.undo[c.id];
    delete ts.recentNote[c.id];
    renderForm();
    focusRecent(c);
  };

  /** The untouched form opens with the newest setup when it is newer than this command's own last Start. @param {LCommand} c */
  const maybeOverlay = (c) => {
    if (ts.touched[c.id] || !cat) return;
    const s = pickDefault(c, lastValues(c), /** @type {any} */ (c).last_at, setupsOf(c.id));
    if (!s) return;
    const key = `${s.id}:${s.last_at}`;
    if (ts.overlaid[c.id] === key) return;
    ts.overlaid[c.id] = key;
    loadSetup(c, s, true);
  };

  /** Ask for the setups of a command (a few seconds of cache; newest answer wins) and show them. @param {LCommand} c @param {boolean} [force] */
  const fetchSetups = async (c, force = false) => {
    const have = ts.setups[c.id];
    if (!force && have && Date.now() - have.at < 3000) return;
    const seq = ++recentSeq;
    /** @type {any} */ let res;
    try { res = await api.setups(c.id); } catch (err) { res = { items: [], error: /** @type {any} */ (err).message || String(err) }; }
    if (disposed || seq !== recentSeq) return;
    ts.setups[c.id] = { ...res, at: Date.now() };
    const cur = selected();
    if (!cur || cur.id !== c.id) return;
    if (!res.error) maybeOverlay(c);
    if (cur === selected() && recentEl && recentEl.isConnected) paintRecent();
    paintMissing();
  };

  /** @param {LCommand} c @param {any} s */
  const togglePin = async (c, s) => {
    try { await api.pinSetup(s.id, !s.pinned); } catch (err) { toast(/** @type {any} */ (err).message || String(err), 'error'); return; }
    ts.recentFocus[c.id] = s.id;
    await fetchSetups(c, true);
    focusRow(s.id);
  };

  /** @param {LCommand} c @param {any} s @param {string} [nextId] the row to focus afterwards */
  const forgetSetup = async (c, s, nextId) => {
    try { await api.forgetSetup(s.id); } catch (err) { toast(/** @type {any} */ (err).message || String(err), 'error'); return; }
    await fetchSetups(c, true);
    toast('setup forgotten');
    if (nextId) { ts.recentFocus[c.id] = nextId; focusRow(nextId); } else firstField()?.focus();
  };

  /** Why a row is greyed, in words. @param {any} s */
  const rowWhy = (s) => {
    /** @type {string[]} */ const out = [];
    const st = s.status || {};
    if (s.fits === false && s.why) out.push(s.why);
    if (st.checkpoint === 'missing') out.push(`checkpoint no longer exists: ${s.checkpoint}`);
    if (st.data_root === 'missing') out.push(`data folder no longer exists: ${s.data_root}`);
    if (st.scene === 'missing') out.push(`recording no longer exists: ${s.scene}`);
    if (st.checkpoint === 'unknown' || st.data_root === 'unknown') out.push('could not check (slow disk?)');
    return out;
  };

  const paintRecent = () => {
    const c = selected();
    if (!c || !recentEl) return;
    const host = recentEl;
    const hadFocus = host.contains(document.activeElement) && recentRows.some((r) => r.el === document.activeElement);   // a late answer must not take the keyboard away
    const onLine = !!document.activeElement && document.activeElement.id === lineId(c.id, 'recent');
    clear(host);
    recentRows = [];
    const ans = ts.setups[c.id];
    const items = setupsOf(c.id);
    const all = !!ts.recentAll[c.id];
    const shown = all ? items : items.slice(0, RECENT_SHOWN);
    const focusId = shown.some((s) => s.id === ts.recentFocus[c.id]) ? ts.recentFocus[c.id] : shown[0]?.id;
    const now = Date.now() / 1000;
    const note = ts.recentNote[c.id];
    const list = h('div', { class: 'lc-recent-list', role: 'listbox', 'aria-label': 'Recent setups: Enter loads, P pins, Delete forgets' });
    shown.forEach((s, i) => {
      const lbl = setupLabel(s);
      const why = rowWhy(s);
      const off = s.fits === false || s.status?.checkpoint === 'missing' || s.status?.data_root === 'missing' || s.status?.scene === 'missing';
      const tags = (s.commands || []).map((id) => (cat.commands.find((/** @type {any} */ x) => x.id === id) || { title: id }).title);
      const stop = (/** @type {Event} */ e) => e.stopPropagation();
      const pinBtn = h('button', { type: 'button', class: `lc-rs-pin ${s.pinned ? 'on' : ''}`, tabindex: '-1', 'aria-pressed': s.pinned ? 'true' : 'false',
        title: s.pinned ? 'Unpin' : 'Pin: keep this setup at the top (P)', 'aria-label': `${s.pinned ? 'Unpin' : 'Pin'} ${lbl.text}`,
        onclick: (/** @type {Event} */ e) => { stop(e); togglePin(c, s); } }, s.pinned ? '★' : '☆');
      const loadBtn = h('button', { type: 'button', class: 'btn btn-sm lc-rs-load', tabindex: '-1', title: 'Fill this setup into the form (Enter)',
        onclick: (/** @type {Event} */ e) => { stop(e); loadSetup(c, s); } }, 'Load');
      const forgetBtn = h('button', { type: 'button', class: 'lc-rs-forget', tabindex: '-1', title: 'Forget this setup (Delete)', 'aria-label': `Forget ${lbl.text}`,
        onclick: (/** @type {Event} */ e) => { stop(e); forgetSetup(c, s, (shown[i + 1] || shown[i - 1] || {}).id); } }, '×');
      const row = h('div', { class: `lc-recent-row ${off ? 'lc-recent-off' : ''}`, role: 'option', tabindex: s.id === focusId ? '0' : '-1',
        'aria-selected': 'false', 'aria-label': `${lbl.text}. ${setupAge(s.last_at, now)}, used ${s.uses} time${s.uses === 1 ? '' : 's'}${s.pinned ? ', pinned' : ''}${why.length ? `. ${why.join('. ')}` : ''}`,
        dataset: { setup: s.id, full: lbl.title, ...(s.id === focusId ? { autofocus: '' } : {}) } },
      pinBtn,
      h('span', { class: 'lc-rs-main' },
        h('span', { class: 'lc-rs-label mono' }, lbl.text),
        h('span', { class: 'lc-rs-meta' }, [setupAge(s.last_at, now), s.uses > 1 ? `×${s.uses}` : '', ...tags].filter(Boolean).join(' · ')),
        why.length ? h('span', { class: 'lc-rs-why' }, why.join(' · ')) : null),
      loadBtn, forgetBtn);
      row.addEventListener('click', () => loadSetup(c, s));
      row.addEventListener('focus', () => {
        ts.recentFocus[c.id] = s.id;
        for (const r of recentRows) r.el.tabIndex = r.el === row ? 0 : -1;
      });
      row.addEventListener('keydown', (/** @type {KeyboardEvent} */ e) => {
        if (e.target !== row || e.ctrlKey || e.metaKey || e.altKey) return;
        const at = recentRows.findIndex((r) => r.el === row);
        const go = (/** @type {number} */ k) => { e.preventDefault(); const r = recentRows[Math.max(0, Math.min(recentRows.length - 1, k))]; if (r) r.el.focus(); };
        if (e.key === 'ArrowDown') go(at + 1);
        else if (e.key === 'ArrowUp') go(at - 1);
        else if (e.key === 'Home') go(0);
        else if (e.key === 'End') go(recentRows.length - 1);
        else if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); loadSetup(c, s); }
        else if (e.key === 'p' || e.key === 'P') { e.preventDefault(); togglePin(c, s); }
        else if (e.key === 'Delete') { e.preventDefault(); forgetSetup(c, s, (shown[i + 1] || shown[i - 1] || {}).id); }
      });
      recentRows.push({ el: row, s });
      list.append(row);
    });
    host.hidden = !items.length && !note && !(ans && (ans.error || ans.reason));   // nothing remembered (or not known yet): no empty line
    const newest = Math.max(0, ...items.map((s) => Number(s.last_at) || 0));
    const says = { text: newest ? setupAge(newest, now) : '', title: `${items.length} remembered`, warn: ans && ans.error ? 'could not be loaded' : '' };
    const body = line({ cmdId: c.id, key: 'recent', label: 'Recent setups', cls: 'lc-recent', open: !!ts.recentOpen, onToggle: (on) => { ts.recentOpen = on; }, says: () => says }, {},
      ans && ans.error ? h('div', { class: 'lc-warn' }, `could not load the recent setups: ${ans.error}`) : null,
      ans && ans.reason ? h('div', { class: 'lc-why' }, ans.reason) : null,
      list,
      items.length > RECENT_SHOWN ? h('button', { type: 'button', class: 'lc-more', onclick: () => { ts.recentAll[c.id] = !all; paintRecent(); } },
        all ? 'Show fewer' : `Show all (${items.length})`) : null);
    host.append(body);
    if (note) {   // in sight while the line is closed
      host.append(h('div', { class: 'lc-recent-note', role: 'status' }, note.text, note.notes && note.notes.length ? ` (${note.notes.join(', ')})` : '', ' ',
        ts.undo[c.id] ? h('button', { type: 'button', class: 'lc-save-def', onclick: () => undoLoad(c) }, 'Undo') : null));
    }
    paintRecentOn();
    if (hadFocus) focusRow(ts.recentFocus[c.id]);
    else if (onLine) focusRecent(c);
  };

  const previewHost = h('div', { class: 'lc-preview' });

  // which folder this start would use (commands with a "runs" field: every run has a folder of its own)
  const folderHost = h('div', { class: 'lc-folder', role: 'status', hidden: true });
  /** @type {ReturnType<typeof setTimeout> | null} */ let folderTimer = null;
  let folderSeq = 0, folderKey = '';
  /** Asked again a moment after the last change; ``force``: a run began or ended, the folders are others now. @param {boolean} [force] */
  const paintFolder = (force = false) => {
    const c = selected(), v = c ? ts.values[c.id] || {} : {};
    const key = c && cat && cat.can_launch && c.params.some((p) => /** @type {any} */ (p).role === 'runs') && v[(roleOf('store') || {}).name] ? JSON.stringify([c.id, v]) : '';
    if (key === folderKey && !force) return;
    folderKey = key;
    const seq = ++folderSeq;
    if (folderTimer) clearTimeout(folderTimer);
    if (!key || !c) { folderHost.hidden = true; return; }
    folderTimer = setTimeout(async () => {
      /** @type {any} */ let got;
      try { got = await api.resultsFolder(c.id, v); } catch { got = null; }   // a value that is not valid yet: Start says what is wrong
      if (disposed || seq !== folderSeq) return;
      folderHost.hidden = !(got && got.text);
      folderHost.textContent = (got && got.text) || '';
      folderHost.classList.toggle('lc-warn', !!got && got.kind === 'problem');
    }, 400);
  };

  const gpuHost = h('div', { class: 'lc-gpu' });
  /**
   * Above Start: what runs now, with Stop. "GPU busy" when the chosen command needs it; another run only while the log shows something else.
   * Drawn again only when it says something new: the 2 s poll must not take a button from under the mouse.
   */
  const paintGpu = () => {
    const c = selected(), rows = allRows();
    const busy = c && c.needs.includes('gpu') ? busyGpu(rows) : null;
    const show = stoppable(rows).filter((r) => r.name === (busy && busy.name) || r.name !== ts.run);
    if (busy && !show.includes(busy)) show.unshift(busy);
    const sig = show.map((r) => [r.name, r.status, r.title, r === busy, r.name === ts.run].join()).join(';');
    if (gpuHost.dataset.sig === sig) return;
    gpuHost.dataset.sig = sig;
    paintFolder(true);
    clear(gpuHost);
    for (const r of show) {
      put(gpuHost, h('div', { class: `lc-live ${r === busy ? 'lc-warn' : ''}` },
        h('span', { class: 'lc-live-t' }, r === busy ? `GPU busy: ${r.title} is ${r.status === 'stopping' ? 'stopping' : 'running'}. Starting another GPU command asks first.` : `${r.status === 'stopping' ? 'Stopping' : 'Running'}: ${r.title}`),
        r.name === ts.run ? null : h('button', { type: 'button', class: 'btn btn-sm', onclick: () => { selectRun(r.name); renderRuns(); renderLogHead(); paintGpu(); } }, 'Show log'),
        stopButton(r)));
    }
  };

  /** "Stop" for a live run, "Stopping…" until its last process is gone; null = nothing to stop. @param {any} r */
  const stopButton = (r) => {
    if (!stoppable([r]).length) return null;
    const going = r.status === 'stopping';
    return h('button', { type: 'button', class: 'btn btn-sm lc-stop', disabled: going, title: going ? 'waiting until all its processes are gone' : `stop ${r.title}; it asks first`, onclick: () => stopRun(r) },
      going ? 'Stopping…' : '■ Stop');
  };

  /**
   * The form of a command without the card: the main fields, then what is folded.
   * @param {LCommand} c @param {Record<string, string>} v @param {(p: any) => boolean} inPanel @returns {(HTMLElement | null)[]}
   */
  const plainForm = (c, v, inPanel) => {
    const compute = c.params.filter(isCompute).sort(byParallel);
    const basic = c.params.filter((p) => !p.advanced && !isCompute(p) && !inPanel(p) && fieldShown(p, v));
    const { main, options } = splitFields(basic);
    const adv = c.params.filter((p) => p.advanced && !inPanel(p) && fieldShown(p, v));
    return [recentEl, h('div', { class: 'lc-fields' }, ...main.map((p) => field(p, v, c))),
      options.length || adv.length ? fold(c, 'options', 'Options', [...options, ...adv], v, {},
        ...options.map((p) => field(p, v, c)),
        options.length && adv.length ? fold(c, 'advanced', 'Advanced', adv, v, {}, ...adv.map((p) => field(p, v, c))) : null,
        ...(options.length ? [] : adv.map((p) => field(p, v, c)))) : null,
      compute.length ? computeFold(c, compute, v) : null];
  };

  const renderForm = () => {
    const focused = formHost.contains(document.activeElement) ? /** @type {HTMLElement} */ (document.activeElement).id : '';
    clear(formHost);
    const c = selected();
    if (!c) { formHost.append(empty('No commands found', 'commands/ is missing in this workspace')); return; }
    const v = initialValues(c, ts.values[c.id]);
    ts.values[c.id] = v;
    if (!loadStands(ts.undo[c.id], v)) { delete ts.undo[c.id]; delete ts.recentNote[c.id]; }
    const sf = sourceFields(c);
    // under Source > Local; with a preset that sets the Source, the Local data root stays a field of its own
    // (the GT local test data preset reads it)
    const inPanel = (/** @type {any} */ p) => !!sf && !!sf.root && p.name === sf.root && !replacedBy(c, v)[sf.source];
    src = null;
    const dot = c.description.indexOf('. ');
    const lead = dot > 0 ? c.description.slice(0, dot + 1) : c.description;
    const rest = dot > 0 ? c.description.slice(dot + 2) : '';
    recentEl = hasSetups(c) ? h('div', { class: 'lc-recent-wrap', hidden: true }) : null;
    const rows = runRows(c, v);
    if (rows && !ts.recentOpen && !rows.some((r) => ts.folds[`${c.id}.row.${r.key}`])) {
      const need = rows.find((r) => rowText(c, r, v).warn === 'Required');   // an empty required field: its line opens, the focus stays where it is
      if (need) ts.folds[`${c.id}.row.${need.key}`] = true;
    }
    const startBtn = h('button', { class: 'btn btn-primary', disabled: !cat.can_launch, title: cat.can_launch ? `runs commands/${c.script}` : cat.reason, onclick: () => start(c, v) }, '▶ Start');
    clear(previewHost);
    put(formHost,
      ...(rows ? [h('div', { class: 'lc-rows' }, recentEl, ...rows.map((r) => rowBox(c, r, v, rowBody(c, r, v, inPanel))))] : plainForm(c, v, inPanel)),
      h('details', { class: 'lc-about' }, h('summary', null, 'About this command', c.duration ? h('span', { class: 'lc-dur' }, ` · ${c.duration}`) : null),
        h('p', null, lead),
        rest ? h('p', null, rest) : null,
        h('div', { class: 'lc-needs' }, needsText(c.needs).map((n) => badge(n, 'neutral')),
          h('span', { class: 'lc-script mono' }, `commands/${c.script}`))),
      gpuHost,
      cat.can_launch ? null : h('div', { class: 'lc-off-note' }, `Starting is switched off here: ${cat.reason}`),
      previewHost,
      c.given && c.given.length ? h('div', { class: 'lc-given dim' }, `Also given from Settings: ${c.given.join(', ')}`) : null,
      h('div', { class: 'lc-row lc-startbar' }, folderHost, startBtn,
        h('button', { id: `lc-${c.id}-reset`, type: 'button', class: 'lc-more', title: 'back to the defaults (Settings / env.local.sh / built in), not the last run\'s values', onclick: () => { ts.values[c.id] = defaultValues(c); ts.touched[c.id] = true; delete ts.recentNote[c.id]; renderForm(); } }, 'Reset'),
        h('button', { type: 'button', class: 'lc-more', title: 'the same run as a terminal command (also checks the options)', onclick: () => preview(c, v) }, 'Terminal command')));
    paintGpu();
    markChanged();
    if (recentEl) { paintRecent(); fetchSetups(c); }
    // the control that had the keyboard is a new element now: give it back, unless something else took the focus
    if (focused) queueMicrotask(() => { if (document.activeElement === document.body) document.getElementById(focused)?.focus(); });
    // a run already in the form (remembered values, a link into this form): its sensors decide the presets right away,
    // not only after the run field is changed by hand
    for (const run of replayRunsToLoad(c, v, ts.replay, ts.replayTried)) { ts.replayTried[run] = true; loadReplay(c, v, run); }
  };

  /** @param {LCommand} c @param {Record<string, string>} v */
  const preview = async (c, v) => {
    clear(previewHost);
    try {
      const r = await api.preview(c.id, v);
      previewHost.append(h('code', { class: 'lc-code' }, r.terminal),
        h('button', { class: 'btn btn-sm', onclick: () => navigator.clipboard && navigator.clipboard.writeText(r.terminal).then(() => toast('copied')) }, 'Copy'));
    } catch (err) {
      previewHost.append(h('div', { class: 'lc-warn' }, /** @type {any} */ (err).message));
    }
  };

  /** @param {LCommand} c @param {Record<string, string>} v @param {boolean} [force] */
  const start = async (c, v, force = false) => {
    const probs = formProblems(c, v, ts.replay), notYet = roleOf('training_run') ? training.blocked() : '';
    if (notYet) probs.push(`Training run id: ${notYet}`);
    if (probs.length) {   // the field to correct may be in a closed part: open the form there
      toast(probs.join('; '), 'warn');
      const hit = problemParam(c.params.filter((p) => fieldShown(p, v)), probs);
      if (hit) showProblem(formHost, hit.param.name, hit.message);
      return;
    }
    const ask = force ? '' : startQuestion(c, v);
    if (ask && !confirm(ask)) return;
    try {
      const r = await api.start(c.id, v, force);
      toast(`started ${c.title} (group ${r.group})`);
      ts.pendingJob = r.job;
      ts.pendingSince = Date.now();
      if (ts.runFilter !== 'all' && ts.runFilter !== 'live') ts.runFilter = 'all';   // keep the new row visible
      selectRun(`job:${r.job}`);
      await loadRuns();
      await refreshMemory();      // the Start is remembered: its setup, last values, Source of the config
      for (const k of Object.keys(ts.setups)) ts.setups[k].at = 0;
      const cur = selected();
      if (cur) fetchSetups(cur, true);
    } catch (err) {
      const e = /** @type {any} */ (err);
      if (!force && e.status === 400 && /already running/.test(e.message) && confirm(`${e.message}\n\nStart anyway? Two GPU runs share the GPU memory.`)) {
        await start(c, v, true);
        return;
      }
      toast(e.message || String(e), 'error');
    }
  };

  // ------------------------------------------------------------------ runs
  const scheduleRuns = () => {
    if (runsTimer) clearTimeout(runsTimer);
    runsTimer = null;
    if (ts.auto && !disposed) runsTimer = setTimeout(loadRuns, RUNS_POLL_MS);
  };

  const loadRuns = async () => {
    try {
      runsData = await api.runsPage(ts.runLimit);
    } catch (err) {
      clear(runsHost).append(errorBox(err, loadRuns));
      scheduleRuns();
      return;
    }
    if (disposed) return;
    // a job started here: select its run as soon as its folder exists
    // the log follows a job into its run folder as soon as that exists
    const moved = runOfJob(runsData.runs, logRun);
    if (moved) {
      if (unfolded.delete(logRun)) unfolded.add(moved.name);
      selectRun(moved.name);
    }
    if (ts.pendingJob) {
      const r = runsData.runs.find((/** @type {any} */ x) => x.job === ts.pendingJob);
      if (r) { selectRun(r.name); ts.pendingJob = null; }
      else if (Date.now() - (ts.pendingSince || 0) > 120000) ts.pendingJob = null;
    }
    const rowsNow = allRows();
    if (!logRun && rowsNow.length) {
      const keep = ts.run && rowsNow.some((/** @type {any} */ x) => x.name === ts.run);
      selectRun(keep ? ts.run : (stoppable(rowsNow)[0] || rowsNow[0]).name);
    }
    renderRuns();
    renderLogHead();
    paintGpu();
    scheduleRuns();
  };

  /** Run folders plus the jobs started here that have no run folder yet (they are rows too). */
  const allRows = () => (runsData ? withJobs(runsData.runs, runsData.jobs) : []);

  const renderRuns = () => {
    if (!runsData) return;
    const now = runsData.now || Date.now() / 1000;
    const all = allRows();
    // filter chips with counts
    const counts = statusCounts(all);
    clear(chipHost);
    for (const f of RUN_FILTERS) {
      chipHost.append(h('button', { class: `lc-chip ${ts.runFilter === f.id ? 'on' : ''}`, role: 'radio', 'aria-checked': ts.runFilter === f.id ? 'true' : 'false',
        onclick: () => { ts.runFilter = f.id; renderRuns(); } }, f.label, h('span', { class: 'lc-chip-n' }, String(counts[f.id] || 0))));
    }
    for (const n of [...picked]) if (!all.some((r) => r.name === n)) picked.delete(n);
    savePicked();
    for (const n of [...unfolded]) if (!all.some((r) => r.name === n)) unfolded.delete(n);
    saveUnfolded();
    foldBtn.toggleAttribute('disabled', unfolded.size === 0);
    const matching = sortRuns(filterRuns(all, { q: ts.runQ, status: ts.runFilter }), ts.runSort.key, ts.runSort.dir, now);
    // compact history: the latest RECENT_RUNS plus anything running and the selected run; everything on "Show all",
    // a search or a filter
    const compact = !ts.runsAll && !ts.runQ && ts.runFilter === 'all' && matching.length > RECENT_RUNS;
    const rows = compact
      ? matching.filter((/** @type {any} */ r, /** @type {number} */ i) => i < RECENT_RUNS || statusInfo(r.status).live || r.name === ts.run)
      : matching;
    // bulk actions
    clear(bulkHost);
    if (picked.size) {
      bulkHost.append(h('span', { class: 'lc-why' }, `${picked.size} selected`),
        h('button', { class: 'btn btn-sm rs-danger', onclick: () => openDelete([...picked]) }, `Delete ${picked.size}…`),
        h('button', { class: 'btn btn-sm', onclick: () => { picked.clear(); savePicked(); renderRuns(); } }, 'Clear'));
    }
    clear(runsHost);
    if (!all.length) {
      runsHost.append(empty('No runs yet', developerMode() ? `run folders appear in ${runsData.root}` : 'The commands you start, and their logs, are listed here.'));
      return;
    }
    const sortTh = (/** @type {string} */ key, /** @type {string} */ label, /** @type {string} */ cls = '') => {
      const on = ts.runSort.key === key;
      return h('th', { class: `lc-sort ${cls} ${on ? 'on' : ''}`, 'aria-sort': on ? (ts.runSort.dir === 'asc' ? 'ascending' : 'descending') : 'none',
        onclick: () => { ts.runSort = { key, dir: on && ts.runSort.dir === 'desc' ? 'asc' : 'desc' }; renderRuns(); } },
      label, on ? (ts.runSort.dir === 'asc' ? ' ▲' : ' ▼') : '');
    };
    const selectable = rows.filter((r) => deletable(r));
    const allBox = /** @type {HTMLInputElement} */ (h('input', { type: 'checkbox', 'aria-label': 'select all shown', title: 'select all shown (deletable) runs',
      checked: selectable.length > 0 && selectable.every((r) => picked.has(r.name)),
      onchange: () => { for (const r of selectable) { if (allBox.checked) picked.add(r.name); else picked.delete(r.name); } savePicked(); renderRuns(); } }));
    const icon = (/** @type {string} */ label, /** @type {string} */ title, /** @type {() => void} */ fn, /** @type {string} */ cls = '') =>
      h('button', { class: `lc-icon ${cls}`, type: 'button', title, 'aria-label': title, onclick: (/** @type {Event} */ e) => { e.stopPropagation(); fn(); } }, label);
    const body = rows.flatMap((/** @type {any} */ r) => {
      const si = statusInfo(r.status);
      const pill = steps.pill(r) || { label: si.label, kind: si.kind, title: r.exit_code !== null && r.exit_code !== undefined ? `exit ${r.exit_code}` : si.label };
      const stored = steps.icon(r);
      const open = unfolded.has(r.name);
      const fold = h('button', { class: 'lc-fold', type: 'button', 'aria-expanded': open ? 'true' : 'false', title: open ? 'fold' : 'unfold: details of this run',
        'aria-label': `${open ? 'fold' : 'unfold'} ${r.name}`,
        onclick: (/** @type {Event} */ e) => { e.stopPropagation(); if (open) unfolded.delete(r.name); else unfolded.add(r.name); saveUnfolded(); renderRuns(); } }, open ? '▾' : '▸');
      const st = r.started ? new Date(r.started * 1000) : null;
      const frac = progressFrac(r);
      const box = deletable(r) ? h('input', { type: 'checkbox', 'aria-label': `select ${r.name}`, checked: picked.has(r.name),
        onclick: (/** @type {Event} */ e) => e.stopPropagation(),
        onchange: (/** @type {Event} */ e) => { if (/** @type {HTMLInputElement} */ (e.target).checked) picked.add(r.name); else picked.delete(r.name); savePicked(); renderRuns(); } }) : null;
      const outputs = [];
      if (r.export_run) outputs.push(icon('▶', `open ${r.export_run} in ${tabName(r.opens)}`, () => openRun(r.export_run, r.opens), 'lc-icon-go'));
      if (stored) outputs.push(icon('▶', stored.title, stored.go, 'lc-icon-go'));
      outputs.push(...captureButtons(r, true));
      const acts = [];
      if (r.rerun && !si.live) acts.push(icon('↻', 'run again with the same options', () => rerunRun(r)));
      if (si.live && !r.is_workbench && r.group) acts.push(icon('■', 'stop this run', () => stopRun(r), 'lc-icon-stop'));
      if (deletable(r)) acts.push(icon('🗑', 'delete this run (shows what is removed first)', () => openDelete([r.name]), 'lc-icon-del'));
      if (r.is_job && !si.live) acts.push(icon('✕', 'remove this job from the list (it never got a run folder; its output stays in _launcher/)', () => dismissJob(r)));
      const tr = h('tr', { class: `lc-runrow ${r.name === ts.run ? 'on' : ''} ${open ? 'open' : ''} st-${r.status}`, tabindex: '0',
        onclick: () => { selectRun(r.name); renderRuns(); renderLogHead(); },
        onkeydown: (/** @type {KeyboardEvent} */ e) => { if (e.key === 'Enter') { selectRun(r.name); renderRuns(); renderLogHead(); } } },
        h('td', { class: 'lc-cbox' }, fold, box),
        h('td', null, h('span', { class: `lc-pill lc-pill-${pill.kind}`, title: pill.title }, h('span', { class: `lc-dot ${si.live ? 'live' : ''}` }), pill.label)),
        h('td', { class: 'lc-runcell', title: r.name },
          h('div', { class: 'lc-runtitle' }, r.title, r.is_workbench ? h('span', { class: 'lc-tag' }, 'this workbench') : null,
            r.is_job ? h('span', { class: 'lc-tag lc-tag-job', title: 'started here; the run folder appears when the script has set itself up' }, si.live ? 'starting…' : 'no run folder') : null),
          h('div', { class: 'lc-runname mono' }, r.is_job ? `commands/${r.script}` : r.name)),
        h('td', { class: 'lc-when', title: st ? st.toLocaleString() : '' }, relTime(r.started, now)),
        h('td', { class: 'mono lc-dur' }, fmtDuration(runElapsed(r, now))),
        h('td', { class: 'lc-prog', title: r.last_line || '' },
          frac !== null && si.live ? h('div', { class: 'lc-bar' }, h('div', { class: 'lc-bar-fill', style: `width:${Math.round(frac * 100)}%` })) : null,
          h('div', { class: 'lc-prog-text' }, progressText(r))),
        h('td', { class: 'lc-out' }, ...outputs),
        h('td', { class: 'lc-actions' }, ...acts));
      return open ? [tr, h('tr', { class: 'lc-detailrow' }, h('td', { colspan: '8' }, runDetails(r, now)))] : [tr];
    });
    const scroll = h('div', { class: 'lc-runs-scroll' }, h('table', { class: 'tbl lc-table' },
      h('thead', null, h('tr', null, h('th', { class: 'lc-cbox' }, selectable.length ? allBox : null), sortTh('status', 'Status'), sortTh('title', 'Run'),
        sortTh('started', 'Started'), sortTh('time', 'Time'), h('th', null, 'Progress'), h('th', null, 'Open'), h('th', null, ''))),
      h('tbody', null, body.length ? body : h('tr', null, h('td', { colspan: '8', class: 'lc-none' }, 'no run matches the search / filter')))));
    const more = compact
      ? h('button', { type: 'button', class: 'lc-more', onclick: () => { ts.runsAll = true; renderRuns(); } }, `Show all ${matching.length} runs`)
      : (ts.runsAll && !ts.runQ && ts.runFilter === 'all' && matching.length > RECENT_RUNS
        ? h('button', { type: 'button', class: 'lc-more', onclick: () => { ts.runsAll = false; renderRuns(); } }, 'Show fewer') : null);
    runsHost.append(scroll,
      h('div', { class: 'lc-runs-foot' }, h('span', { class: 'lc-why' }, `${rows.length} of ${all.length} shown${all.length >= ts.runLimit ? ` (newest ${ts.runLimit})` : ''}`),
        h('span', { class: 'lc-foot-acts' }, more,
          all.length >= ts.runLimit && !compact ? h('button', { class: 'btn btn-sm', onclick: () => { ts.runLimit += 100; loadRuns(); } }, 'Load older runs') : null)));
  };

  /** Unfolded row: where it lives, how it ended, what it produced, the last lines. @param {any} r @param {number} now */
  const runDetails = (r, now) => {
    const kv = (/** @type {string} */ k, /** @type {any} */ v) => (v === null || v === undefined || v === '' ? null
      : h('div', { class: 'lc-kv' }, h('span', { class: 'lc-k' }, k), h('span', { class: 'lc-v mono', title: String(v) }, String(v))));
    const tail = r.is_job ? String(r.output || '').split('\n').filter(Boolean).slice(-15)
      : [r.progress_line, r.last_line, r.heartbeat].filter(Boolean);
    return h('div', { class: 'lc-detail' },
      h('div', { class: 'lc-kvs' },
        kv('folder', r.is_job ? 'none yet' : r.path || r.name),
        kv('command', r.script ? `commands/${r.script}` : r.command),
        kv('started', r.started ? new Date(r.started * 1000).toLocaleString() : ''),
        kv('time', fmtDuration(runElapsed(r, now))),
        kv('exit code', r.exit_code),
        kv('process group', r.group),
        kv('plan', r.plan),
        kv('frames written', r.frames_written),
        kv('exported run', r.export_run),
        kv('captures', (r.captures || []).join(', ')),
        kv('report files', (r.report_files || []).length || '')),
      tail.length ? h('pre', { class: 'lc-detail-tail' }, tail.map((/** @type {string} */ ln) => {
        const k = logLineKind(ln);
        return h('span', { class: k ? `ll ll-${k}` : 'll' }, `${ln}\n`);
      })) : null,
      h('div', { class: 'lc-row' }, h('button', { class: 'btn btn-sm', onclick: () => {
        selectRun(r.name); renderRuns(); renderLogHead(); logPre.scrollIntoView({ block: 'nearest' });
      } }, 'Show full log')));
  };

  /** @param {any} r */
  const dismissJob = async (r) => {
    try {
      await api.dismissJob(r.job);
      unfolded.delete(r.name);
      if (ts.run === r.name) { ts.run = null; logRun = ''; clear(logPre); logLevels.reset(); logSearch.reset(); renderLogHead(); }
      loadRuns();
    } catch (err) {
      toast(/** @type {any} */ (err).message, 'error');
    }
  };

  /** Runs that may be deleted: finished ones (never a running run, a job without folder or the workbench itself). @param {any} r */
  const deletable = (r) => !statusInfo(r.status).live && !r.is_workbench && !r.is_job;

  /** @param {any} r */
  const rerunRun = async (r) => {
    try {
      const res = await api.rerun(r.name);
      toast(`started ${r.title} again (group ${res.group})`);
      ts.pendingJob = res.job;
      ts.pendingSince = Date.now();
      loadRuns();
      refreshMemory().then(() => { for (const k of Object.keys(ts.setups)) ts.setups[k].at = 0; const cur = selected(); if (cur) fetchSetups(cur, true); });
    } catch (err) {
      const e = /** @type {any} */ (err);
      if (e.status === 400 && /already running/.test(e.message) && confirm(`${e.message}\n\nStart anyway?`)) {
        try { const res = await api.rerun(r.name, true); ts.pendingJob = res.job; ts.pendingSince = Date.now(); loadRuns(); } catch (e2) { toast(/** @type {any} */ (e2).message, 'error'); }
        return;
      }
      toast(e.message || String(e), 'error');
    }
  };

  /** Delete dialog: the backend's dry run first (exactly what goes, with sizes), then the real delete. @param {string[]} names */
  const openDelete = async (names) => {
    let includeData = false;
    const listHost = h('div', { class: 'lc-del-list' }, 'checking…');
    const totalHost = h('div', { class: 'lc-del-total' });
    const confirmBtn = /** @type {HTMLButtonElement} */ (h('button', { class: 'btn rs-danger', disabled: true }, 'Delete'));
    const dataBox = /** @type {HTMLInputElement} */ (h('input', { type: 'checkbox', onchange: () => { includeData = dataBox.checked; preview(); } }));
    const preview = async () => {
      confirmBtn.disabled = true;
      clear(listHost).append('checking…');
      try {
        const res = await api.deleteRuns(names, includeData, true);
        clear(listHost);
        for (const r of res.runs) {
          listHost.append(h('div', { class: 'lc-del-run' }, h('strong', { class: 'mono' }, r.run), ` ${fmtSize(r.bytes)}`,
            h('ul', null, r.items.map((/** @type {any} */ it) => h('li', null, `${it.label}: ${it.kind === 'link' ? 'link only' : fmtSize(it.bytes)}`))),
            r.export_shared_with ? h('div', { class: 'lc-warn' }, `the exported run is also used by ${r.export_shared_with} other run folder(s) (export reuse)`) : null));
        }
        for (const sk of res.skipped) listHost.append(h('div', { class: 'lc-warn' }, `${sk.run}: not deleted (${sk.reason})`));
        totalHost.textContent = `${res.runs.length} run(s), ${fmtSize(res.total_bytes)} freed`;
        confirmBtn.disabled = res.runs.length === 0;
      } catch (err) {
        clear(listHost).append(h('div', { class: 'lc-warn' }, /** @type {any} */ (err).message));
      }
    };
    confirmBtn.onclick = async () => {
      confirmBtn.disabled = true;
      try {
        const res = await api.deleteRuns(names, includeData, false);
        toast(`deleted ${res.runs.length} run(s), ${fmtSize(res.total_bytes)} freed`);
        for (const r of res.runs) picked.delete(r.run);
        savePicked();
        if (names.includes(ts.run)) { ts.run = null; logRun = ''; clear(logPre); logLevels.reset(); logSearch.reset(); renderLogHead(); }
        delDialog.close();
        loadRuns();
        if (includeData) ctx.bus.emit('runs-refresh', {});
      } catch (err) {
        toast(/** @type {any} */ (err).message, 'error');
        confirmBtn.disabled = false;
      }
    };
    clear(delDialog).append(
      h('h3', null, names.length === 1 ? 'Delete this run?' : `Delete ${names.length} runs?`),
      h('p', { class: 'lc-why' }, 'The run folder (log, report, exit code) is removed. Running runs and the workbench itself are never deleted.'),
      h('label', { class: 'lc-check lc-del-data' }, dataBox, ' also delete what the run produced (exported bundle, validation captures and their links)'),
      listHost, totalHost,
      h('div', { class: 'lc-row lc-del-btns' }, h('button', { class: 'btn', onclick: () => delDialog.close() }, 'Cancel'), confirmBtn));
    delDialog.showModal();
    preview();
  };

  /** @param {any} r */
  const stopRun = async (r) => {
    if (!confirm(stopQuestion(r, cat ? cat.grace_s : 20))) return;
    try {
      await api.stop(r.name);
      toast(`stopping ${r.title}`);
      loadRuns();
    } catch (err) {
      toast(/** @type {any} */ (err).message, 'error');
    }
  };

  /** @param {string} run */
  /** @param {string} run @param {string} [tab] the tab the command's result belongs to (catalog `opens`) */
  const openRun = (run, tab) => { ctx.bus.emit('runs-refresh', { run, tab: tab || 'player' }); };
  /** @param {string} [tab] */
  const tabName = (tab) => ({ player: 'Sensor Player', detections: 'Detections' })[/** @type {'player'} */ (tab || 'player')] || tab || 'Sensor Player';
  /** A validation capture becomes a workbench run (a link in artifacts/runs), then opens in its tab. @param {any} r @param {string} capture @param {string} [tab] */
  const openCapture = async (r, capture, tab) => {
    try {
      const res = await api.openCapture(r.name, capture);
      toast(`opening ${res.run_id} in ${tabName(tab || 'detections')}`);
      openRun(res.run_id, tab || 'detections');
    } catch (err) {
      toast(/** @type {any} */ (err).message, 'error');
    }
  };

  /**
   * A validation's test captures: one button opens the best one, a second lists all of them in words. The list is a
   * popover outside the runs table, so the 2 s refresh of the table cannot close it (the old dropdown closed under
   * the mouse). @param {any} r @param {boolean} compact
   */
  const captureButtons = (r, compact) => {
    const caps = captureChoices(r);
    if (!caps.length) return [];
    const best = caps[0];
    const stop = (/** @type {Event} */ e) => e.stopPropagation();
    const go = h('button', { class: compact ? 'lc-icon lc-icon-go lc-capgo' : 'btn btn-sm', type: 'button',
      title: `open the ${best.label} capture of this validation in ${tabName(best.opens)}${best.about ? `: ${best.about}` : ''}`,
      onclick: (/** @type {Event} */ e) => { stop(e); openCapture(r, best.name, best.opens); } },
    compact ? `▶ ${best.label}` : `Open the ${best.label} capture`);
    if (caps.length === 1) return [go];
    const more = h('button', { class: compact ? 'lc-icon lc-capmore' : 'btn btn-sm', type: 'button', 'aria-haspopup': 'dialog',
      title: `all ${caps.length} test captures of this validation, what each is`,
      onclick: (/** @type {Event} */ e) => { stop(e); capturePopover(r, caps, /** @type {HTMLElement} */ (e.currentTarget)); } },
    compact ? `+${caps.length - 1}` : `All ${caps.length} captures…`);
    return [go, more];
  };

  /** @type {HTMLElement | null} */ let pop = null;
  const closePop = () => { if (pop) { pop.remove(); pop = null; document.removeEventListener('mousedown', popOutside, true); document.removeEventListener('keydown', popKey, true); } };
  const popOutside = (/** @type {Event} */ e) => { if (pop && !pop.contains(/** @type {Node} */ (e.target))) closePop(); };
  const popKey = (/** @type {KeyboardEvent} */ e) => { if (e.key === 'Escape') closePop(); };
  /** @param {any} r @param {ReturnType<typeof captureChoices>} caps @param {HTMLElement} anchor */
  const capturePopover = (r, caps, anchor) => {
    closePop();
    pop = h('div', { class: 'lc-pop', role: 'dialog', 'aria-label': 'captures of this validation' },
      h('div', { class: 'lc-pop-head' }, 'Test captures of this validation'),
      h('div', { class: 'lc-pop-lead' }, 'While it checks the capture tool, a validation writes a few small bundles, one per check (a few frames each). '
        + 'They are test data, not results; open one to look at it.'),
      h('div', { class: 'lc-pop-list' }, caps.map((c, i) => h('button', { class: `lc-pop-item ${i === 0 ? 'best' : ''}`, type: 'button',
        onclick: () => { closePop(); openCapture(r, c.name, c.opens); } },
      h('div', { class: 'lc-pop-title' }, c.label, i === 0 ? h('span', { class: 'lc-tag' }, 'opens with ▶') : null,
        h('span', { class: 'lc-pop-tab' }, tabName(c.opens))),
      c.about ? h('div', { class: 'lc-pop-about' }, c.about) : null,
      h('div', { class: 'lc-pop-meta mono' }, [c.name, captureMeta(c)].filter(Boolean).join(' · '))))));
    document.body.append(pop);
    const a = anchor.getBoundingClientRect();
    const w = pop.offsetWidth;
    const hgt = pop.offsetHeight;
    const left = Math.max(8, Math.min(a.right - w, window.innerWidth - w - 8));
    const top = a.bottom + 4 + hgt > window.innerHeight - 8 ? Math.max(8, a.top - 4 - hgt) : a.bottom + 4;
    pop.style.left = `${left}px`;
    pop.style.top = `${top}px`;
    document.addEventListener('mousedown', popOutside, true);
    document.addEventListener('keydown', popKey, true);
    const first = /** @type {HTMLElement | null} */ (pop.querySelector('.lc-pop-item'));
    if (first) first.focus();
  };

  // ------------------------------------------------------------------ log
  /** @param {string} name */
  const selectRun = (name) => {
    if (logRun === name) return;
    ts.run = name;
    logRun = name;
    logOffset = -1;
    logCut = false;
    clear(logPre);
    logLevels.reset();
    logSearch.reset();
    if (logCtl) logCtl.abort();
    if (logTimer) clearTimeout(logTimer);
    loadLog();
  };

  const currentRow = () => allRows().find((/** @type {any} */ x) => x.name === ts.run) || null;

  const renderLogHead = () => {
    const r = currentRow();
    logPre.hidden = !r;
    nightBar.show(r && statusInfo(r.status).live ? r.progress : null);
    // rebuilt only when it changes: the 2 s poll must not close the report menu or move a button under the mouse
    const next = steps.of(r, () => logPre.textContent || '', allRows());   // what a scene facts run or a night leads to
    const sig = r ? [r.name, r.status, r.group, r.export_run, r.plan, next ? `${next.sig}${!!(cat && cat.can_launch)}` : '', (r.report_files || []).join('|'), r.performance, JSON.stringify(r.capture_info || r.captures || [])].join(';') : '';
    if (logHead.dataset.sig === sig && logHead.childNodes.length) return;
    logHead.dataset.sig = sig;
    clear(logHead);
    clear(logNext).hidden = true;
    if (!r) { logHead.append(h('span', { class: 'lc-why' }, 'Choose a run to see its log')); return; }
    const si = statusInfo(r.status);
    put(logHead, next && next.status ? badge(next.status, next.kind) : badge(si.label, si.kind), h('span', { class: 'mono lc-runname' }, ` ${r.name}`),
      r.group ? h('span', { class: 'lc-why' }, ` · group ${r.group}`) : null,
      r.plan ? h('span', { class: 'lc-why', title: 'what the capture will process' }, ` · plan: ${r.plan}`) : null,
      (r.report_files || []).length ? h('select', { class: 'select', title: 'validation report files', onchange: (/** @type {Event} */ e) => {
        const p = /** @type {HTMLSelectElement} */ (e.target).value;
        if (p) window.open(api.url('file', { run: r.name, path: p }), '_blank', 'noopener');
        /** @type {HTMLSelectElement} */ (e.target).value = '';
      } }, h('option', { value: '' }, `report (${r.report_files.length} files)…`), r.report_files.map((/** @type {string} */ f) => h('option', { value: f }, f))) : null,
      stopButton(r));
    // the next step stands where the eye is when a run ends: under its last line (owner request 2026-12-23)
    const buttons = [r.performance ? h('button', { class: 'btn', type: 'button', title: 'Where the time of this run went', onclick: () => { ctx.tabState('performance').run = r.name; ctx.navigate('performance'); } }, 'Performance report') : null,
      r.export_run ? h('button', { class: 'btn btn-primary', type: 'button', title: r.export_run, onclick: () => openRun(r.export_run, r.opens) }, `Open in ${tabName(r.opens)}`) : null,
      ...captureButtons(r, false), ...(next ? next.actions() : [])].filter((x) => !!x);
    if (buttons.length || (next && next.said)) {
      const said = next ? next.said : si.live ? 'The run so far' : r.status === 'ok' ? 'The result is ready' : `The run is ${si.label}; what it wrote so far`;
      put(logNext, h('span', { class: 'lc-lognext-t' }, said), ...buttons);
      logNext.hidden = false;
    }
    toEnd();
  };

  // ------------------------------------------------------------------ the next step after "Build scene facts" and after a night
  const steps = createNextSteps(ctx, { canStart: () => ({ ok: !!(cat && cat.can_launch), why: cat ? cat.reason : '' }), build: (r) => buildFacts(r),
    addModel: (r, use) => addModel(r, use), night: (r, mode, goOn) => startNight(r, mode, goOn), useTuning: (r) => useTuning(r), showLine: (text) => showLogLine(text),
    logText: async (name) => (await api.log(name, -1)).text || '', openFile: (name, path) => { window.open(api.url('file', { run: name, path }), '_blank', 'noopener'); } });

  /** Show a command's form with these values; nothing is started. @param {string} id @param {(c: LCommand) => Record<string, string>} values @returns {LCommand | null} */
  const fillForm = (id, values) => {
    const c = cat && cat.commands.find((/** @type {LCommand} */ x) => x.id === id);
    if (!c || disposed) return null;
    ts.command = c.id;
    ts.values[c.id] = values(c);
    ts.touched[c.id] = true;
    delete ts.undo[c.id];
    delete ts.recentNote[c.id];
    pickerOpen = false;
    renderCommands();
    renderForm();
    return c;
  };

  /** From the scene facts to a model: the form of the night with the values of that build. @param {any} r @param {import('./scene_facts_logic.js').FactsUse} use */
  const addModel = (r, use) => {
    /** @type {string[]} */ let missing = [];
    const c = fillForm(NIGHT_COMMAND, (cmd) => {
      const m = modelValues(initialValues(cmd, ts.values[cmd.id]), r.facts, use);
      missing = m.missing;
      return m.values;
    });
    if (!c) { toast('The command "Overnight" is not there', 'error'); return; }
    ts.recentNote[c.id] = { text: `Filled from your scene facts. Choose the config and the checkpoint, then Start.${missing.length ? ` That run does not say: ${missing.join(', ')}. Check ${missing.length === 1 ? 'it' : 'them'} here.` : ''}` };
    renderForm();
    formHost.scrollIntoView({ block: 'nearest' });
    document.getElementById(lineId(c.id, 'config'))?.focus();
  };

  /** The command of that run (the night, or taking a run over) once more, in this mode, through the form's own Start (its checks and questions). @param {any} r @param {string} mode */
  const startNight = async (r, mode, goOn = false) => {
    /** @type {any} */ let got;
    try { got = await api.runValues(r.name); } catch (err) { toast(/** @type {any} */ (err).message || String(err), 'error'); return; }
    const take = r.command === TAKE_COMMAND;
    // a run that goes on keeps its name; a new one is named after its config, also when the run before had a name of its own
    const again = (/** @type {LCommand} */ cmd) => valuesOfRun(defaultValues(cmd), got.values, { [take ? 'TAKE_MODE' : 'NIGHT_MODE']: mode, ...(goOn && !take ? { NIGHT_RUNS: 'resume' } : {}) });
    const c = fillForm(take ? TAKE_COMMAND : NIGHT_COMMAND, (cmd) => (goOn ? again(cmd) : runNamed(cmd, again(cmd))));
    if (!c) return;
    const asked = JSON.stringify(ts.values[c.id]), why = await training.ready();   // after a reload nothing is known about its training run yet
    if (disposed) return;
    if (why) { toast(`Not started. Training run id: ${why}`, 'warn'); return; }
    if (ts.command !== c.id || JSON.stringify(ts.values[c.id]) !== asked) { toast('Not started: the form was changed meanwhile. Check it, then press Start.', 'warn'); return; }
    await start(c, ts.values[c.id]);
  };

  /** The night with the config, checkpoint and data of this Tune; what it found is taken by the fields on Automatic. The results folder stays as it is in the form. @param {any} r */
  const useTuning = async (r) => {
    /** @type {any} */ let got;
    try { got = await api.runValues(r.name); } catch (err) { toast(/** @type {any} */ (err).message || String(err), 'error'); return; }
    const c = fillForm(NIGHT_COMMAND, (cmd) => { const now = initialValues(cmd, ts.values[cmd.id]); return runNamed(cmd, valuesOfRun(now, got.values, { ...BEST_OF_TUNE, NIGHT_STORE: now.NIGHT_STORE, NIGHT_RUNS: now.NIGHT_RUNS })); });
    if (!c) return;
    ts.recentNote[c.id] = { text: 'Filled from this Tune. Batch and Loader processes are on Automatic: they take the best it found. Check the results folder, then Start.' };
    renderForm();
    formHost.scrollIntoView({ block: 'nearest' });
  };

  /** Bring the first line with this text into view; only the log scrolls. @param {string} text */
  const showLogLine = (text) => {
    const el = /** @type {HTMLElement[]} */ ([...logPre.children]).find((x) => (x.textContent || '').includes(text));
    if (!el) return;
    logLevels.reveal(el);
    logPre.querySelectorAll('.lc-here').forEach((x) => x.classList.remove('lc-here'));
    el.classList.add('lc-here');
    logPre.scrollTop += el.getBoundingClientRect().top - logPre.getBoundingClientRect().top - logPre.clientHeight / 3;
  };

  /** The values of that run go into the form with What to do = Build, and the form's own Start follows (its checks and questions). @param {any} r */
  const buildFacts = async (r) => {
    /** @type {any} */ let got;
    /** @type {any} */ let live;
    try {
      got = await api.runValues(r.name);
      const now = await api.runsPage(Math.max(ts.runLimit, 200));   // asked again: the rows on the page may be old
      live = liveBuild(got.values.FACTS_STORE, withJobs(now.runs, now.jobs));
    } catch (err) { toast(/** @type {any} */ (err).message || String(err), 'error'); return; }
    if (live) {   // two builds of one store use the same work files
      toast(`A build of this store is running already: ${live.name}`, 'warn');
      loadRuns();
      return;
    }
    const c = fillForm(FACTS_COMMAND, (cmd) => buildValues(defaultValues(cmd), got.values));
    if (c) await start(c, ts.values[c.id]);
  };

  /** @param {string} text */
  const appendLines = (text) => {
    if (!text) return;
    const frag = document.createDocumentFragment();
    for (const line of text.split('\n')) {
      if (line === '') continue;
      const k = logLineKind(line);
      frag.append(h('span', { class: k ? `ll ll-${k}` : 'll' }, `${oneTime(line)}\n`));   // with its line end: a hidden line leaves no gap
    }
    const lines = /** @type {HTMLElement[]} */ ([...frag.children]);
    logPre.append(frag);
    if (logPre.childNodes.length > MAX_LOG_LINES) logCut = true;
    while (logPre.childNodes.length > MAX_LOG_LINES) { logPre.removeChild(/** @type {Node} */ (logPre.firstChild)); }
    logLevels.add(lines);
    logSearch.add(lines);
    toEnd();
  };

  const loadLog = async () => {
    if (disposed || !logRun) return;
    const run = logRun;
    logCtl = new AbortController();
    if (run.startsWith('job:')) {   // no run folder yet: the job's console output (replaced on every poll)
      try {
        const r = await api.job(run.slice(4));
        if (disposed || run !== logRun) return;
        clear(logPre);
        logLevels.reset();
        logSearch.reset(true);
        appendLines(r.text || '(no output yet)');
      } catch (err) {
        if (run === logRun) clear(logPre).append(h('span', { class: 'll ll-err' }, String(/** @type {any} */ (err).message)));
      }
      const jr = currentRow();
      if (!disposed && run === logRun) logTimer = setTimeout(loadLog, !jr || statusInfo(jr.status).live ? LOG_POLL_MS : LOG_POLL_MS * 5);
      return;
    }
    try {
      const r = await api.log(run, logOffset, { signal: logCtl.signal });
      if (disposed || run !== logRun) return;
      if (r.truncated) logCut = true;
      if (r.truncated) appendLines('… (older lines not shown)');
      appendLines(r.text);
      logOffset = r.offset;
      renderLogHead();   // the next step of a run is read from its log
    } catch (err) {
      if (/** @type {any} */ (err).name === 'AbortError') return;
      if (run === logRun && !logPre.childNodes.length) logPre.append(h('span', { class: 'll ll-err' }, String(/** @type {any} */ (err).message)));
    }
    const row = currentRow();
    const live = !row || statusInfo(row.status).live;
    if (!disposed && run === logRun) logTimer = setTimeout(loadLog, live ? LOG_POLL_MS : LOG_POLL_MS * 5);
  };

  // ------------------------------------------------------------------ processes
  const loadProcesses = async () => {
    procPre.textContent = 'loading…';
    try {
      const r = await api.processes();
      procPre.textContent = r.text || '(no output)';
    } catch (err) {
      procPre.textContent = String(/** @type {any} */ (err).message);
    }
  };

  const stopStale = async () => {
    if (!confirm('Stop every process group marked STALE (leftovers with no real work running)?')) return;
    procPre.textContent = 'stopping stale groups…';
    try {
      const r = await api.stopStale();
      procPre.textContent = r.text || '(no output)';
      toast('stale leftovers stopped');
    } catch (err) {
      procPre.textContent = String(/** @type {any} */ (err).message);
    }
  };

  renderLogHead();
  const offMode = settings.on(DEVELOPER_KEY, () => { renderState(); if (runsData) renderRuns(); });
  loadCatalog();
  loadRuns();

  return {
    unmount() {
      disposed = true;
      offMode();
      steps.unmount();
      training.unmount();
      browseClose();
      noFullText();
      if (srcTimer) clearTimeout(srcTimer);
      if (folderTimer) clearTimeout(folderTimer);
      if (runsTimer) clearTimeout(runsTimer);
      if (logTimer) clearTimeout(logTimer);
      if (logCtl) logCtl.abort();
    },
  };
}
