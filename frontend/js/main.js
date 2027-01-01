// @ts-check
/**
 * App shell: API client (real or mock), store, router, top bar (run / run B / sequence / frame
 * transport / layer / thresholds), left navigation, lazily mounted tabs, right inspector, bottom
 * frame timeline, keyboard shortcuts, playback and selection-follow on frame change.
 */
import { emptyRunsPatch } from './core/nav_valid.js';
import { developerMode, DEVELOPER_KEY } from './core/mode.js';
import { h, clear, debounce, isAbortError, copyText } from './core/util.js';
import { createStore } from './core/store.js';
import { startRouter } from './core/router.js';
import { bus } from './core/events.js';
import { badgeState, restartedText } from './tabs/update_logic.js';
import { meters as loadMeters, details as loadDetails } from './core/meters.js';
import { frameList, stepFrame, modelInfo, normalizeNav } from './core/frameIndex.js';
import { reloadData, firstFrameOf, createRunPicker } from './core/reload.js';
import { createNightMenu } from './tabs/ext/night_menu.js';
import { createRunMenu } from './tabs/ext/run_menu.js';
import { createSeqFinder } from './tabs/ext/seq_finder.js';
import { filterNow, sequencesOf, setShown, shownOn, withResults } from './tabs/ext/shown_model.js';
import { SPEEDS, PlayMeter, RENDER_TIMEOUT_MS, playInterval, waitRendered } from './core/playback.js';
import { carrySelection, linkFromDetection, linkFromQuery } from './core/selection.js';
import { tabLabel, configLabel, sameConfig, radarKLabel } from './core/profile.js';
import { invalidatePalette, palette, setGtColor } from './core/colors.js';
import { installShortcuts } from './core/keyboard.js';
import { createClientFromLocation } from './api/client.js';
import { DataService } from './api/data.js';
import { TABS, TAB_IDS, DEFAULT_TAB, tabDef, navSections, tabGate, usesFrames } from './tabs/registry.js';
import { probeTabs } from './tabs/probe.js';
import { tabFinder } from './tabs/tab_finder.js';
import { navFold } from './components/navFold.js';
import { sortTabs } from './tabs/tab_list.js';
import { CTX_API_VERSION, applyPlugins, offCard, offPlugin, routableTabs } from './tabs/plugins.js';
import { mountInspector } from './components/Inspector.js';
import { Timeline } from './components/Timeline.js';
import { loading, errorBox, badge } from './components/ui.js';
import { settings } from './core/settings.js';
import { setEgoOptions } from './components/egoModel.js';
import { setFilterDefaults, defaultFilters } from './core/filters.js';
import { setEmoji, EMOJI } from './core/labels.js';
import { monitor, installMonitor, p50p95 } from './core/monitor.js';
import { redrawViews } from './core/redraw.js';
import { frameBuffer } from './core/frameBuffer.js';
import { netEvents } from './api/client.js';
import { ProgressBar } from './components/ProgressBar.js';
import { mountJobsTray } from './components/JobsTray.js';
import { mountHealth } from './components/AdvisoryTray.js';
import { mountCameraDock } from './components/cameraDock.js';

/** @typedef {import('./tabs/registry.js').AppContext} AppContext */
/** @typedef {import('./core/store.js').AppState} AppState */

const THEME_KEY = 'gtwb.theme';

function loadTheme() {
  try {
    const t = localStorage.getItem(THEME_KEY);
    if (t === 'light' || t === 'dark') return t;
  } catch {
    /* ignore */
  }
  return 'dark';
}

/** 'auto' follows prefers-color-scheme. @param {string} pref @returns {'dark' | 'light'} */
function resolveTheme(pref) {
  if (pref === 'light' || pref === 'dark') return pref;
  try { return matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark'; } catch { return 'dark'; }
}

/** W25 appearance.*: density on <html>, emoji labels; developer mode also shows the technical chips (css/layout.css). */
function applyAppearance() {
  document.documentElement.toggleAttribute('data-developer', developerMode());
  setEgoOptions({ style: String(settings.get('appearance.ego_style', 'car')), dims: settings.get('appearance.ego_dims', []), origin: String(settings.get('appearance.ego_origin', 'rear_axle')) });
  setGtColor(String(settings.get('appearance.gt_color', 'auto')));
  document.documentElement.dataset.density = String(settings.get('appearance.density', 'normal'));
  setEmoji(settings.get('appearance.emoji', 'off') === 'on');
  document.documentElement.dataset.emoji = String(settings.get('appearance.emoji', 'off'));
}

/** W25 eval.*: defaults of the analysis filters (the URL still overrides them). */
function evalDefaults() {
  const cls = settings.get('eval.classes', []) || [];
  /** @type {any} */
  const d = { scoreThr: Number(settings.get('eval.score_thr', 0.3)), distThr: Number(settings.get('eval.match_dist', 2.0)), classes: cls.length ? cls.slice() : null };
  if (settings.get('eval.ignore_handling', 'show') === 'hide') d.statuses = ['TP', 'FP', 'FN'];
  return d;
}

/** @param {'dark' | 'light'} t */
function applyTheme(t) {
  document.documentElement.dataset.theme = t;
  try {
    localStorage.setItem(THEME_KEY, t);
  } catch {
    /* ignore */
  }
  invalidatePalette();
}

/** @param {string} id */
function $(id) {
  const el = document.getElementById(id);
  if (!el) throw new Error(`#${id} missing in index.html`);
  return el;
}

async function boot() {
  const { client, forceMock, mockProfile } = createClientFromLocation();
  const store = createStore({ theme: /** @type {'dark' | 'light'} */ (loadTheme()) });
  applyTheme(store.getState().theme);
  const data = new DataService(client, store);
  // A run / sequence / frame that does not exist is corrected before any view sees it (a capture may start at frame 37 while the URL says
  // frame=0; switching to a run whose sequence has other frames): only when the run's manifest is already known, ensureValid covers the rest.
  store.setNormalizer((next, prev) => (next.run === prev.run && next.seq === prev.seq && next.frame === prev.frame ? null : normalizeNav(data.peekManifest(next.run), next)));
  /** @type {Map<string, Record<string, any>>} */
  const tabStates = new Map();
  /** @type {AppContext} */
  const ctx = {
    api_version: CTX_API_VERSION,
    store, data, client, bus,
    navigate: (tab, patch = {}) => store.set({ ...patch, tab }),
    tabState: (id) => {
      let s = tabStates.get(id);
      if (!s) tabStates.set(id, (s = {}));
      return s;
    },
  };
  // Layouts add-on (js/layouts, off by default): tabs ask ctx.layout(tabId) for their panel / split state; inert until the add-on is loaded below.
  const INERT_LAYOUT = Object.freeze({ enabled: false, panels: {}, splits: {}, panel: (/** @type {string} */ _n, d = true) => d, split: (/** @type {string} */ _n, /** @type {number} */ d) => d, set() {}, setPanel() {}, setSplit() {} });
  ctx.layout = () => INERT_LAYOUT;
  /** @type {import('./layouts/manager.js').LayoutManager | null} */
  let layoutMgr = null;
  /** @type {any} */ (window).gtwb = ctx; // debugging handle

  const workspace = $('workspace');
  workspace.append(loading('Connecting to the backend…'));
  /** @type {any} */ (window).gtwbStarted?.();   // the start screen of index.html goes
  await client.init({
    forceMock,
    createMock: async () => new (await import('./api/mock.js')).MockBackend({ profile: mockProfile }),
  });
  bus.emit('mode', client.mode);
  // ---------------- W25 settings (before the router: settings give the defaults, the URL overrides them)
  installMonitor({ netEvents, bus });
  bus.on('webgl-restored', redrawViews);
  await settings.init(client);
  client.requestTimeoutS = Number(settings.get('advanced.request_timeout_s', 30));
  applyAppearance();
  frameBuffer.setBudget(Number(settings.get('resources.browser.max_mb', 512)));
  setFilterDefaults(evalDefaults());
  {
    const pref = String(settings.get('appearance.theme', '') || '');
    // a theme toggled before W25 (localStorage) is kept until the setting is changed
    const theme = settings.rows().some((/** @type {any} */ r) => r.key === 'appearance.theme' && r.source !== 'default') ? resolveTheme(pref) : loadTheme();
    store.set({ theme, filters: { ...store.getState().filters, ...defaultFilters() } });
  }
  const banner = $('banner');
  if (client.mode === 'mock') {
    banner.hidden = false;
    banner.textContent = forceMock
      ? `MOCK mode: synthetic data generated in the browser (?mock=1, profile ${mockProfile || 'gt'}; also &profile=release | nontemporal | legacy | all). Nothing shown is model output.`
      : 'Backend unreachable at /api/health: showing synthetic MOCK data generated in the browser. Start backend/run_backend.py and reload.';
  }

  // Plugins: tabs of switched-off plugins leave the tab table, tabs of installed ones join it. No answer = the built-in tabs.
  if (client.mode === 'api') {
    try {
      const sameOrigin = new URL(client.base || '/', location.href).origin === location.origin;
      applyPlugins(await client._send('GET', '/api/plugins', undefined, undefined, 'json'), { external: sameOrigin });
    } catch (err) {
      console.warn('plugin list not available; showing the built-in tabs', err);
    }
  }

  // Layouts (setting layouts.enabled, default off): loaded lazily; any failure leaves the workbench exactly as without layouts.
  if (settings.get('layouts.enabled', false) === true && client.mode === 'api') {
    try {
      layoutMgr = await (await import('./layouts/manager.js')).createManager(ctx);
      ctx.layout = (tabId) => /** @type {any} */ (layoutMgr).forTab(tabId);
      ctx.layoutManager = layoutMgr;
    } catch (err) {
      console.error('layouts failed to start; the workbench runs without them', err);
      layoutMgr = null;
      settings.setOverlay({});
    }
  }
  // Gadgets (setting ui.gadgets.enabled, default off; they live in the active layout, so they need Layouts): a rail of small views next to a tab.
  // Loaded lazily; any failure leaves the tabs exactly as without gadgets.
  if (layoutMgr && settings.get('ui.gadgets.enabled', false) === true) {
    try {
      ctx.gadgets = (await import('./gadgets/host.js')).createGadgetHost(ctx);
    } catch (err) {
      console.error('gadgets failed to start; the tabs run without them', err);
      ctx.gadgets = undefined;
    }
  }

  const explicitTab = /^#\/[a-z]/.test(location.hash);   // the URL names a tab: the layout start tab is not used
  // One purpose (a solution sets ui.single_tab, e.g. the standalone Sensor Player): that tab without the sidebar, settings behind a gear
  const single = TAB_IDS.includes(String(settings.get('ui.single_tab', ''))) ? String(settings.get('ui.single_tab', '')) : '';
  document.documentElement.toggleAttribute('data-single-tab', !!single);
  startRouter(store, { validTabs: routableTabs(), defaultTab: single || (layoutMgr ? layoutMgr.startTab(DEFAULT_TAB) : DEFAULT_TAB) });

  // ---------------- top bar ----------------
  const topbar = $('topbar');
  // run A: a button that opens the run menu (tabs/ext/run_menu.js: search, kinds, play a night, delete); run B and the sequence are plain selects
  const pickRun = createRunPicker({ data, store });      // known manifest: the frame is corrected in the same update; the latest pick wins
  const nights = createNightMenu(ctx, () => { runMenu.invalidate(); syncFrames(); });
  const runMenu = createRunMenu(ctx, { runs: () => runs, pick: (id) => { setShown(null); void pickRun(id); updateTopbar(); }, nights });
  const runBSel = /** @type {HTMLSelectElement} */ (h('select', { class: 'select', 'aria-label': 'Run B', title: 'Run B for comparison' }));
  const seqSel = /** @type {HTMLSelectElement} */ (h('select', { class: 'select', 'aria-label': 'Sequence' }));
  const seqFinder = createSeqFinder(ctx, { sequences: () => { const s = store.getState(); return manifest ? withResults(manifest.sequences, s.run, s.seq) : []; }, changed: () => updateTopbar() });
  const slider = /** @type {HTMLInputElement} */ (h('input', { type: 'range', class: 'range frame-slider', min: '0', max: '0', step: '1', value: '0', 'aria-label': 'Frame' }));
  const frameInput = /** @type {HTMLInputElement} */ (h('input', { type: 'number', class: 'num', min: '0', step: '1', style: 'width:64px', 'aria-label': 'Frame index' }));
  const frameInfo = h('span', { class: 'frame-info mono' });
  const playBtn = h('button', { class: 'btn btn-icon', title: 'Play / pause (Space)', 'aria-label': 'Play' }, '▶');
  const speedSel = /** @type {HTMLSelectElement} */ (h('select', { class: 'select', 'aria-label': 'Play speed', title: 'Play speed: recorded frame interval x speed; max = as fast as every frame renders' }));
  for (const o of SPEEDS) speedSel.append(h('option', { value: o.value }, o.label));
  speedSel.value = String(settings.get('player.play_speed', '1'));
  if (!speedSel.value) speedSel.value = '1';
  speedSel.addEventListener('change', () => { settings.put({ 'player.play_speed': speedSel.value }).catch(() => {}); });
  const playInfo = h('span', { class: 'frame-info mono play-info', title: 'achieved play rate; "behind" = frames that took longer than their recorded slot (shown late, never skipped)' });
  const layerSeg = h('div', { class: 'seg', role: 'radiogroup', 'aria-label': 'Decoder layer ([ ])' });
  const scoreInput = /** @type {HTMLInputElement} */ (h('input', { type: 'number', class: 'num', min: '0', max: '1', step: '0.05', style: 'width:58px', 'aria-label': 'Score threshold', title: 'score_thr: analysis threshold sent to the backend' }));
  const distInput = /** @type {HTMLInputElement} */ (h('input', { type: 'number', class: 'num', min: '0.1', max: '10', step: '0.5', style: 'width:52px', 'aria-label': 'Distance threshold', title: 'dist_thr: centre-distance matching threshold (m)' }));
  const cfgChip = h('span', { class: 'cfg-chip needs-model', title: 'config_name · task_id of run A' }, '');
  const modeBadge = client.mode === 'mock' ? badge('MOCK', 'warn', 'Synthetic data generated in the browser') : badge('API', 'tp', `Backend ${client.base || location.origin} ${client.health && client.health.version ? 'v' + client.health.version : ''}`);
  const themeBtn = h('button', { class: 'btn btn-icon', title: 'Toggle theme (t)', 'aria-label': 'Toggle theme' }, '◐');
  const camDockBtn = h('button', { class: 'btn btn-icon needs-frames', title: 'Camera dock: FC1 image of the current frame on every tab (c)', 'aria-label': 'Toggle camera dock' }, '📷');
  const reloadBtn = h('button', { class: 'btn btn-icon', title: 'Reload data: scan the runs again and reload the current view (Shift+R). The backend keeps running; the selected run, sequence and frame stay.', 'aria-label': 'Reload data', 'data-role': 'reload-data', onclick: () => { reloadAll(); } }, '⟳');
  const helpBtn = h('button', { class: 'btn btn-icon', title: 'Keyboard shortcuts (?)', 'aria-label': 'Keyboard shortcuts' }, '?');
  const healthSlot = h('span', { class: 'health-slot' });
  // machine load (hardware/live.py): CPU %, GPU %, GPU memory % in every tab; click: Resources
  const meterBox = h('button', { class: 'load-meters', type: 'button', hidden: true, 'aria-label': 'Machine load: CPU, GPU, GPU memory',
    onclick: () => ctx.navigate('resources') });
  // Software Update (ext/update.py): a badge in every tab when new commits wait or a restart is pending
  const updateBtn = h('button', { class: 'update-pill', hidden: true, type: 'button',
    onclick: () => { ctx.tabState('settings').cat = 'update'; bus.emit('settings-open', 'update'); ctx.navigate('settings'); } });
  const btn = (/** @type {string} */ label, /** @type {string} */ title, /** @type {() => void} */ fn) => h('button', { class: 'btn btn-icon', title, 'aria-label': title, onclick: fn }, label);
  // copy the current sequence's recording name (Evaluate a checkpoint > Sequences takes it) or its dataset split SHA (SPLIT_SHA)
  const curSeq = () => { const id = store.getState().seq; return manifest && id ? (manifest.sequences || []).find((/** @type {any} */ x) => x.id === id) : null; };
  const copySeq = async (/** @type {'name' | 'sha'} */ what) => {
    const q = curSeq();
    const text = q ? String(what === 'sha' ? (q.split_sha || '') : (q.name || q.id)) : '';
    if (!text) { bus.emit('toast', { message: what === 'sha' ? 'This run does not know the split SHA of this sequence (captured before it was recorded)' : 'No sequence selected', kind: 'warn' }); return; }
    const ok = await copyText(text);
    bus.emit('toast', ok ? { message: `${what === 'sha' ? 'Split SHA' : 'Sequence'} copied: ${text}` } : { message: `Copy not available here, select it: ${text}`, kind: 'warn' });
  };
  const seqCopyBtn = btn('⧉', 'Copy this sequence (recording name): paste it into Evaluate a checkpoint > Sequences to recompute only this one', () => { copySeq('name'); });
  const shaCopyBtn = h('button', { class: 'btn btn-icon seq-sha', hidden: true, 'data-role': 'copy-split-sha', onclick: () => { copySeq('sha'); } }, 'SHA');

  // the version of the running server, always in sight: a screenshot then says which state it shows (owner request 2026-12-23)
  const code = client.health && client.health.code, version = (code && code.running_version) || '';
  // back / forward through the pages and documents visited (core/router.js puts them into the browser's history); grey where the browser says there is nothing
  const backBtn = /** @type {HTMLButtonElement} */ (btn('←', 'Back to the page before (Alt+←)', () => history.back()));
  const forwardBtn = /** @type {HTMLButtonElement} */ (btn('→', 'Forward again (Alt+→)', () => history.forward()));
  const visited = /** @type {any} */ (window).navigation;
  if (visited) {
    const syncVisited = () => { backBtn.disabled = !visited.canGoBack; forwardBtn.disabled = !visited.canGoForward; };
    visited.addEventListener('currententrychange', syncVisited);
    syncVisited();
  }
  const runField = h('div', { class: 'field run-field' }, h('span', { class: 'fb-label', 'aria-hidden': 'true' }, 'run'), runMenu.button);
  topbar.append(navFold().button,
    h('div', { class: 'brand', title: `GT Observability Workbench${version ? ` ${version} (${code.running_commit})` : ''}` }, h('span', { class: 'brand-mark' }, 'GT'), h('span', { class: 'brand-name' }, single ? tabDef(single).label : 'Observability Workbench'), version ? h('span', { class: 'brand-ver' }, version) : null),
    h('span', { class: 'page-nav', role: 'group', 'aria-label': 'Pages visited' }, backBtn, forwardBtn),
    healthSlot,
    runField,
    cfgChip,
    h('label', { class: 'field needs-model needs-frames' }, h('span', { class: 'fb-label' }, 'B'), runBSel),
    h('label', { class: 'field needs-frames' }, h('span', { class: 'fb-label' }, 'seq'), seqSel),
    seqFinder.root,
    h('span', { class: 'seq-nav needs-frames' },
      btn('‹', 'Previous sequence', () => stepSeq(-1)),
      btn('›', 'Next sequence', () => stepSeq(1)),
      btn('🎲', 'Random sequence (another scene each click)', () => stepSeq(0)),
      seqCopyBtn, shaCopyBtn),
    h('div', { class: 'transport needs-frames' },
      btn('⏮', 'First frame (Home)', () => stepTo('first')),
      btn('◀', 'Previous frame (←)', () => step(-1)),
      playBtn,
      speedSel,
      btn('▶▏', 'Next frame (→)', () => step(1)),
      btn('⏭', 'Last frame (End)', () => stepTo('last')),
      slider, frameInput, frameInfo, playInfo),
    h('label', { class: 'field needs-model needs-frames' }, h('span', { class: 'fb-label' }, 'layer'), layerSeg),
    h('label', { class: 'field needs-model needs-frames' }, h('span', { class: 'fb-label' }, 'score≥'), scoreInput),
    h('label', { class: 'field needs-model needs-frames' }, h('span', { class: 'fb-label' }, 'dist<'), distInput),
    h('span', { class: 'spacer' }),
  );
  if (layoutMgr) { try { topbar.append(layoutMgr.switcher()); } catch (err) { console.error('layout switcher failed', err); } }
  if (ctx.gadgets) {   // "+ gadget": the menu of the open tab (a tab without a rail, such as Settings, says so)
    const gadgets = ctx.gadgets;
    topbar.append(h('button', { class: 'btn btn-icon', type: 'button', title: 'Add a gadget to this tab (small views on a right-hand rail; Settings > Gadgets)', 'aria-label': 'Add a gadget', 'aria-haspopup': 'menu',
      onclick: (/** @type {Event} */ ev) => { if (gadgets.hasRail()) gadgets.openMenu(/** @type {HTMLElement} */ (ev.currentTarget)); else bus.emit('toast', { message: 'This tab has no gadget rail.' }); } }, '▤+'));
  }
  const devMark = h('button', { class: 'dev-mark', type: 'button', hidden: !developerMode(), title: 'Developer mode is on (Settings > Appearance)',
    onclick: () => { Object.assign(ctx.tabState('settings'), { cat: 'appearance', q: '' }); store.set({ tab: 'settings' }); bus.emit('settings-open', 'appearance'); } }, 'Developer');
  settings.on(DEVELOPER_KEY, () => { devMark.hidden = !developerMode(); });
  topbar.append(
    devMark, ...(single ? [] : [meterBox, updateBtn]), ...(single && client.mode === 'api' ? [h('span', { hidden: true }, modeBadge)] : [modeBadge]), ...(single ? [] : [camDockBtn]), reloadBtn, themeBtn, helpBtn,
    ...(single ? [h('button', { class: 'btn btn-icon', title: 'Settings (again: back)', 'aria-label': 'Settings', onclick: () => store.set({ tab: store.getState().tab === 'settings' ? single : 'settings' }) }, '⚙')] : []),
  );
  const progressBar = new ProgressBar(topbar, { bus, store, before: modeBadge, enabled: () => settings.get('appearance.progress_bar', true) !== false });
  void progressBar;
  mountJobsTray(document.body);   // W32: progress + Cancel of background jobs (summary, tracks, FP signatures, studies)

  /** @type {any[]} */
  let runs = [];
  let runsListed = false;      // the list was read at least once: only then does "empty" say that a remembered run is gone
  /** Hide the frame controls on a tab without a frame, and everywhere while there is no capture (css/layout.css, data-no-frames). */
  const syncFrames = () => {
    document.documentElement.toggleAttribute('data-no-frames', !usesFrames(store.getState().tab) || runs.length === 0);
    runField.hidden = runs.length === 0 && nights.list().length === 0;     // a night can be played and deleted without a capture
  };
  /** @type {any} */
  let manifest = null;
  let runBDefaulted = false;
  const frames = () => frameList(manifest, store.getState().seq);
  /** The run on screen is original sensor data read on demand: no model output, nothing to summarise. */
  const isOriginal = () => !!(manifest && manifest.source && manifest.source.kind === 'original');

  /** @param {number} delta */
  const step = (delta) => {
    const s = store.getState();
    const fl = frames();
    if (!fl.length) return;
    store.set({ frame: stepFrame(fl, s.frame, delta) });
  };
  /** @param {'first' | 'last'} where */
  const stepTo = (where) => {
    const fl = frames();
    if (fl.length) store.set({ frame: where === 'first' ? fl[0] : fl[fl.length - 1] });
  };

  runBSel.addEventListener('change', () => store.set({ runB: runBSel.value || null }));
  seqSel.addEventListener('change', () => store.set({ seq: seqSel.value || null }));
  /** Sequence by position: -1 / +1 = previous / next (wraps), 0 = a random other one. @param {number} d */
  function stepSeq(d) {
    const now = store.getState();
    const ids = manifest ? sequencesOf(manifest.sequences, now.run, now.seq).map((/** @type {any} */ x) => String(x.id)) : [];
    if (!ids.length) return;
    const cur = Math.max(0, ids.indexOf(String(store.getState().seq)));
    let k = (cur + d + ids.length) % ids.length;
    if (d === 0) {
      if (ids.length === 1) { bus.emit('toast', { message: 'this run has a single sequence' }); return; }
      k = Math.floor(Math.random() * (ids.length - 1));
      if (k >= cur) k += 1;                       // never the one on screen
    }
    store.set({ seq: ids[k] });
  }
  const sliderSet = debounce((/** @type {number} */ pos) => {
    const fl = frames();
    if (fl[pos] !== undefined) store.set({ frame: fl[pos] });
  }, 30);
  slider.addEventListener('input', () => sliderSet(Number(slider.value)));
  frameInput.addEventListener('change', () => {
    const v = Number(frameInput.value);
    const fl = frames();
    if (fl.includes(v)) store.set({ frame: v });
    else if (fl.length) store.set({ frame: stepFrame(fl, v, 0) });
  });
  playBtn.addEventListener('click', () => store.set({ playing: !store.getState().playing }));
  scoreInput.addEventListener('change', () => {
    const v = Number(scoreInput.value);
    if (Number.isFinite(v) && v >= 0 && v <= 1) store.setFilters({ scoreThr: v });
  });
  distInput.addEventListener('change', () => {
    const v = Number(distInput.value);
    if (Number.isFinite(v) && v > 0) store.setFilters({ distThr: v });
  });
  const toggleTheme = () => {
    const t = store.getState().theme === 'dark' ? 'light' : 'dark';
    store.set({ theme: t });
    settings.put({ 'appearance.theme': t }).catch(() => {});
  };
  themeBtn.addEventListener('click', toggleTheme);
  const help = /** @type {HTMLDialogElement} */ ($('help'));
  helpBtn.addEventListener('click', () => help.showModal());

  /**
   * @param {HTMLSelectElement} sel
   * @param {Array<{value: string, label: string, disabled?: boolean, group?: string}>} opts  those of one group follow each other
   * @param {string | null} value
   */
  const fillSelect = (sel, opts, value) => {
    const sig = opts.map((o) => `${o.value}|${o.label}|${o.disabled ? 1 : 0}|${o.group || ''}`).join(';');
    if (sel.dataset.sig !== sig) {
      clear(sel);
      /** @type {HTMLElement} */ let into = sel;
      for (const o of opts) {
        if (!o.group) into = sel;
        else if (into === sel || into.getAttribute('label') !== o.group) sel.append(into = h('optgroup', { label: o.group }));
        into.append(h('option', { value: o.value, disabled: o.disabled || false }, o.label));
      }
      sel.dataset.sig = sig;
    }
    sel.value = value ?? '';
  };

  const updateTopbar = () => {
    const s = store.getState();
    const runOpts = runs.map((r) => {
      const cfg = configLabel(r) || configLabel(profiles.get(r.run_id) || {});
      if (r.source_kind === 'original') return { value: r.run_id, label: `Original data · ${r.run_id.replace(/^original\./, '')} (read only)` };
      return { value: r.run_id, label: r.error ? `${r.run_id} (invalid manifest)` : (cfg ? `${r.run_id} — ${cfg}` : r.run_id) + radarKLabel(r), disabled: !!r.error };
    });
    runMenu.update();
    fillSelect(runBSel, [{ value: '', label: '—' }, ...runOpts.filter((o) => o.value !== s.run)], s.runB);
    const offered = manifest ? sequencesOf(manifest.sequences, s.run, s.seq) : [], shown = shownOn(s.run);
    const found = !!filterNow() && offered.some((/** @type {any} */ x) => x.split_sha);
    const group = shown || found ? `${offered.length} ${offered.length === 1 ? 'sequence' : 'sequences'}${shown ? ` with results of ${shown.title}` : ''}${found ? ' from Find' : ''}` : '';
    seqFinder.update();
    const seqs = offered.map((/** @type {any} */ x, /** @type {number} */ i) => ({ value: x.id, group, label: `#${i + 1} ${x.name ? `${x.id} · ${x.name}` : x.id}` }));
    fillSelect(seqSel, seqs.length ? seqs : [{ value: '', label: '—' }], s.seq);
    const cq = curSeq();
    shaCopyBtn.hidden = !(cq && cq.split_sha);
    shaCopyBtn.title = cq && cq.split_sha ? `Copy the dataset split SHA of this sequence (${cq.split_sha}): paste it into Evaluate a checkpoint > Split SHA` : '';
    // the compact top bar cuts long names: the full one on hover
    for (const [sel, what] of /** @type {[HTMLSelectElement, string][]} */ ([[runBSel, 'Run B'], [seqSel, 'Sequence']])) {
      const o = sel.selectedOptions && sel.selectedOptions[0];
      sel.title = o && o.textContent ? `${what}: ${o.textContent}` : what;
    }
    const fl = frames();
    slider.max = String(Math.max(0, fl.length - 1));
    const pos = fl.indexOf(s.frame);
    if (document.activeElement !== slider) slider.value = String(Math.max(0, pos));
    if (document.activeElement !== frameInput) frameInput.value = String(s.frame);
    frameInfo.textContent = fl.length ? `${pos + 1}/${fl.length}` : '—';
    playBtn.textContent = s.playing ? '⏸' : '▶';
    playBtn.setAttribute('aria-label', s.playing ? 'Pause' : 'Play');
    playBtn.classList.toggle('on', s.playing);
    const L = manifest ? modelInfo(manifest).numLayers : 4;
    if (layerSeg.childElementCount !== L || layerSeg.dataset.layer !== String(s.layer)) {
      clear(layerSeg);
      for (let l = 0; l < L; l++) {
        layerSeg.append(h('button', { class: `seg-btn ${l === s.layer ? 'on' : ''}`, role: 'radio', 'aria-checked': l === s.layer ? 'true' : 'false', onclick: () => store.set({ layer: l }) }, `L${l}`));
      }
      layerSeg.dataset.layer = String(s.layer);
    }
    if (document.activeElement !== scoreInput) scoreInput.value = String(s.filters.scoreThr);
    if (document.activeElement !== distInput) distInput.value = String(s.filters.distThr);
    // config_name · task_id of run A, warning when run B is a different config.
    const pa = s.run ? profiles.get(s.run) || null : null;
    const pb = s.runB ? profiles.get(s.runB) || null : null;
    document.documentElement.toggleAttribute('data-no-model', isOriginal());     // no layers, scores or second run to compare
    const label = pa ? configLabel(pa) : '';
    const differs = !!(pa && pb && !sameConfig(pa, pb));
    cfgChip.textContent = label ? (differs ? `⚠ ${label}` : label) : '';
    cfgChip.hidden = !label;
    cfgChip.classList.toggle('cfg-warn', differs);
    cfgChip.title = differs
      ? `Run A: ${configLabel(pa || {})}\nRun B: ${configLabel(pb || {})}\nRuns come from different configs: only detection-level comparisons are meaningful.`
      : `config_name · task_id of run A${pa && pa.headType ? ` (head ${pa.headType})` : ''}`;
  };
  /** Resolved profiles of runs whose manifest was loaded (run selector labels, gating, B warning). @type {Map<string, import('./core/profile.js').Profile>} */
  const profiles = new Map();
  /** Set once the navigation exists (avoids a TDZ error when a profile arrives during boot). @type {() => void} */
  let refreshNav = () => {};
  /** @param {string | null} run */
  const learnProfile = async (run) => {
    if (!run || profiles.has(run)) return;
    try {
      const mi = await data.model(run);
      profiles.set(run, mi.profile);
      updateTopbar();
      refreshNav();
    } catch {
      /* manifest errors are reported by ensureValid */
    }
  };
  store.subscribe(updateTopbar, (s) => [s.run, s.runB, s.seq, s.frame, s.layer, s.playing, s.filters.scoreThr, s.filters.distThr]);

  // ---------------- runs / manifest validation ----------------
  const ensureValid = async () => {
    const s = store.getState();
    if (!runs.length) {
      const gone = emptyRunsPatch(s, runsListed);
      if (gone) { manifest = null; store.set(gone); updateTopbar(); }
      return;
    }
    const valid = runs.filter((r) => !r.error);
    if (!s.run || !valid.some((r) => r.run_id === s.run)) {
      if (valid.length) store.set({ run: valid[0].run_id });
      return; // the subscription re-enters
    }
    try {
      manifest = await data.manifest(s.run);
    } catch (err) {
      manifest = null;
      bus.emit('toast', { message: `Manifest of ${s.run} failed: ${/** @type {any} */ (err).message}`, kind: 'error' });
      updateTopbar();
      return;
    }
    const cur = store.getState();
    if (cur.run !== s.run) return;
    /** @type {Partial<AppState>} */
    const patch = {};
    const seqs = (manifest.sequences || []).map((/** @type {any} */ x) => x.id);
    let seq = cur.seq;
    if (!seq || !seqs.includes(seq)) {
      seq = seqs[0] ?? null;
      patch.seq = seq;
    }
    const fl = frameList(manifest, seq);
    if (fl.length && !fl.includes(cur.frame)) patch.frame = stepFrame(fl, cur.frame, 0);
    const L = modelInfo(manifest).numLayers;
    if (cur.layer > L - 1 || cur.layer < 0) patch.layer = L - 1;
    if (cur.runB && (cur.runB === cur.run || !valid.some((r) => r.run_id === cur.runB))) patch.runB = null;
    if (!runBDefaulted) {
      runBDefaulted = true;
      // run B starts as a run of the same task on the same frames; none = the user chooses
      if (!patch.runB && !cur.runB) {
        data.client.comparable(cur.run).then((/** @type {any[]} */ list) => {
          const best = list.find((r) => r.same_task);
          const now = store.getState();
          if (best && !now.runB && now.run === cur.run) store.set({ runB: best.run_id });
        }).catch(() => {});
      }
    }
    if (Object.keys(patch).length) store.set(patch);
    updateTopbar();
    requestMarkers();
    learnProfile(cur.run);
    learnProfile(store.getState().runB);
  };
  // Timeline markers are set up further below; until then this is a no-op (avoids a TDZ error
  // when ensureValid runs during boot before `loadMarkers` is initialised).
  /** @type {() => void} */
  let requestMarkers = () => {};
  store.subscribe(() => { ensureValid(); }, (s) => [s.run, s.seq, s.runB]);

  try {
    runs = await client.runs();
    if (!Array.isArray(runs)) runs = [];
    else runsListed = true;
  } catch (err) {
    runs = [];
    clear(workspace);
    workspace.append(errorBox(err, () => location.reload()));
  }
  // ensureValid also defaults run B once to another valid run (handy for Compare / Overview deltas).
  await ensureValid();
  updateTopbar();
  void nights.refresh();

  // ---------------- navigation + tabs ----------------
  // Sidebar: sections (registry SECTIONS) with a small header each, collapsible (remembered in this browser; the
  // section of the open tab always stays open); each tab = icon (emoji or 2-letter tile, appearance.nav_icons),
  // label, shortcut key on the right. The narrow sidebar (<= 1280 px) shows only the icons with thin dividers.
  const nav = $('nav');
  const NAV_CLOSED_KEY = 'gtwb.nav.closed';
  /** @type {Set<string>} */ let navClosed = new Set();
  try { navClosed = new Set(JSON.parse(localStorage.getItem(NAV_CLOSED_KEY) || '[]')); } catch { /* private window etc. */ }
  const saveNavClosed = () => { try { localStorage.setItem(NAV_CLOSED_KEY, JSON.stringify([...navClosed])); } catch { /* optional */ } };
  const keyHint = (/** @type {string} */ k) => (k ? ` (${k})` : '');
  // "More tools" (user mode) starts closed; opening it is remembered
  const NAV_MORE_KEY = 'gtwb.nav.more';
  let moreOpen = false;
  try { moreOpen = localStorage.getItem(NAV_MORE_KEY) === 'open'; } catch { /* private window etc. */ }
  const isClosed = (/** @type {string} */ id) => (id === 'more' ? !moreOpen : navClosed.has(id));
  const toggleSection = (/** @type {string} */ id) => {
    if (id === 'more') { moreOpen = !moreOpen; try { localStorage.setItem(NAV_MORE_KEY, moreOpen ? 'open' : 'closed'); } catch { /* optional */ } } else {
      if (navClosed.has(id)) navClosed.delete(id); else navClosed.add(id);
      saveNavClosed();
    }
    updateNav();
  };
  /** One button per tab, made once: moving it keeps what probes and layouts put on it. @type {Map<string, HTMLElement>} */
  const navButtons = new Map(navSections(true).flatMap((g) => g.tabs).map((t, i) => [t.id,
    h('button', { class: 'nav-btn', dataset: { tab: t.id, navI: String(i) }, title: `${t.title}${keyHint(t.key)}`, onclick: () => store.set({ tab: t.id }) },
      h('span', { class: 'nav-ico', 'aria-hidden': 'true' }), h('span', { class: 'nav-label' }, t.label),
      t.key ? h('kbd', { class: 'nav-key' }, t.key) : null)]));
  const navIcon = (/** @type {string} */ id) => (settings.get('appearance.nav_icons', 'emoji') !== 'letters' && EMOJI[id] ? EMOJI[id] : tabDef(id).short);
  const finder = tabFinder({
    tabs: () => TABS.filter((t) => navButtons.get(t.id)?.style.display !== 'none'),   // an add-on that is not there is not offered
    current: () => store.getState().tab, icon: navIcon, open: (id) => store.set({ tab: id }),
    hidden: (id) => { const b = navButtons.get(id); return !b || b.classList.contains('nav-off-layout') || !!b.closest('.nav-sec.closed'); },
  });
  const findBtn = h('button', { class: 'nav-find', type: 'button', title: 'Find a tab (Ctrl+K)', 'aria-label': 'Find a tab', 'aria-haspopup': 'dialog', onclick: () => finder.open() },
    h('span', { class: 'nav-ico is-emoji', 'aria-hidden': 'true' }, '🔍'), h('span', { class: 'nav-label' }, 'Find a tab'), h('kbd', { class: 'nav-key' }, 'Ctrl K'));
  window.addEventListener('keydown', (e) => { if ((e.ctrlKey || e.metaKey) && !e.altKey && !e.shiftKey && e.key.toLowerCase() === 'k') { e.preventDefault(); finder.open(); } });
  /** Sections for the mode. A layout that lists its own tabs has made the choice already: no "More tools" then. */
  const arrangeNav = () => {
    const own = layoutMgr && Array.isArray(layoutMgr.active()?.tabs);
    const by = !own && settings.get('appearance.nav_order', 'usual') === 'name' ? 'name' : 'sidebar';
    const boxes = navSections(developerMode() || !!own).map(({ section, tabs }) => {
      const head = h('button', { class: 'nav-sec-head', 'aria-expanded': 'true', title: `${section.label}: show / hide`, onclick: () => toggleSection(section.id) },
        h('span', { class: 'nav-sec-emoji', 'aria-hidden': 'true' }, section.emoji), h('span', { class: 'nav-sec-label' }, section.label),
        h('span', { class: 'nav-sec-chev', 'aria-hidden': 'true' }, '›'));
      const items = h('div', { class: 'nav-sec-items', role: 'group', 'aria-label': section.label }, sortTabs(tabs, by).map((t) => navButtons.get(t.id)));
      return h('div', { class: `nav-sec${section.bottom ? ' nav-sec-bottom' : ''}`, dataset: { sec: section.id } }, head, items);
    });
    nav.replaceChildren(findBtn, ...boxes);
    nav.querySelectorAll('.nav-btn').forEach((b, i) => { /** @type {HTMLElement} */ (b).dataset.navI = String(i); });   // the usual place, for a layout without an order
  };
  arrangeNav();
  // Optional add-ons (TabDef.probe): hidden until the backend says they are available (tabs/probe.js)
  probeTabs(nav, TABS, client).then((shown) => {
    // a layout's start tab that an add-on probe found unavailable: open the first usable tab of the layout instead
    if (!layoutMgr || explicitTab) return;
    const off = TABS.filter((t) => t.probe && !shown.includes(t.id)).map((t) => t.id);
    if (off.includes(store.getState().tab)) store.set({ tab: layoutMgr.startTab(DEFAULT_TAB, off) });
  }).catch(() => {});
  if (layoutMgr) {   // layouts: hide / order the tabs of the active layout (class nav-off-layout), banner for a hidden tab
    try { layoutMgr.attachNav(nav); layoutMgr.mountBanner($('banner')); } catch (err) { console.error('layouts: sidebar not adapted', err); }
  }
  const updateNav = () => {
    const s = store.getState();
    const p = s.run ? profiles.get(s.run) || null : null;
    for (const b of Array.from(nav.querySelectorAll('.nav-btn'))) {
      const el = /** @type {HTMLElement} */ (b);
      const id = el.dataset.tab || '';
      const def = tabDef(id);
      const on = id === s.tab;
      b.classList.toggle('on', on);
      b.setAttribute('aria-current', on ? 'page' : 'false');
      // Capability gating: unavailable tabs stay reachable (URL compatibility) but are dimmed and explain why.
      const gate = tabGate(p, id);
      b.classList.toggle('gated', !gate.available);
      el.title = gate.available ? `${def.title}${keyHint(def.key)}` : `${gate.reason}${keyHint(def.key)}`;
      const lab = /** @type {HTMLElement | null} */ (el.querySelector('.nav-label'));
      const txt = tabLabel(p, id, def.label);
      if (lab && lab.textContent !== txt) lab.textContent = txt;
      const ico = /** @type {HTMLElement | null} */ (el.querySelector('.nav-ico'));
      const useEmoji = settings.get('appearance.nav_icons', 'emoji') !== 'letters' && Boolean(EMOJI[id]);
      const icoTxt = useEmoji ? EMOJI[id] : def.short;
      if (ico && ico.textContent !== icoTxt) {
        ico.textContent = icoTxt;
        ico.classList.toggle('is-emoji', useEmoji);
      }
    }
    for (const box of Array.from(nav.querySelectorAll('.nav-sec'))) {
      const el = /** @type {HTMLElement} */ (box);
      const holdsOpenTab = Boolean(el.querySelector(`.nav-btn[data-tab="${CSS.escape(s.tab)}"]`));
      const closed = isClosed(el.dataset.sec || '') && !holdsOpenTab;
      el.classList.toggle('closed', closed);
      el.querySelector('.nav-sec-head')?.setAttribute('aria-expanded', closed ? 'false' : 'true');
    }
    syncFrames();
    document.title = `${offPlugin(s.tab) ? 'Switched off' : tabLabel(p, s.tab, tabDef(s.tab).label)} · Workbench`;
  };
  refreshNav = updateNav;
  store.subscribe(() => updateNav(), (s) => [s.run]);
  const rearrangeNav = () => {
    arrangeNav();
    if (layoutMgr) { try { layoutMgr.applyNav(); } catch (err) { console.error('layouts: sidebar not adapted', err); } }
    updateNav();
  };
  settings.on(DEVELOPER_KEY, () => rearrangeNav());
  /** @type {{id: string, inst: import('./tabs/registry.js').TabInstance} | null} */
  let current = null;
  let token = 0;
  /** @param {string} id */
  const showTab = async (id) => {
    const my = ++token;
    syncFrames();
    if (current) {
      try { current.inst.unmount(); } catch (e) { console.error(e); }
      current = null;
    }
    if (ctx.gadgets) { try { ctx.gadgets.release(); } catch (e) { console.error(e); } }
    clear(workspace);
    const off = offPlugin(id);
    if (off) {   // a link into a switched-off plugin
      workspace.append(offCard(off, () => store.set({ tab: 'solution' })));
      updateNav();
      return;
    }
    workspace.append(loading(`Loading ${tabDef(id).label}…`));
    try {
      const mod = await tabDef(id).load();
      if (my !== token) return;
      clear(workspace);
      /** @type {HTMLElement | null} */ let host = null;
      if (ctx.gadgets) { try { host = ctx.gadgets.wrap(workspace, id); } catch (e) { console.error('gadgets: no rail on this tab', e); } }   // wrap appends the host itself
      if (!host) { clear(workspace); host = h('div', { class: 'tab-host' }); workspace.append(host); }
      current = { id, inst: mod.mount(host, ctx) };
    } catch (err) {
      if (my !== token || isAbortError(err)) return;
      console.error(err);
      if (ctx.gadgets) { try { ctx.gadgets.release(); } catch (e) { console.error(e); } }
      clear(workspace);
      workspace.append(errorBox(err, () => showTab(id)));
    }
    updateNav();
  };
  store.subscribe(() => showTab(store.getState().tab), (s) => [s.tab]);
  if (layoutMgr) layoutMgr.onSwitch(() => { rearrangeNav(); showTab(store.getState().tab); });   // open tabs rebuild their panels and splits from the new layout
  updateNav();
  showTab(store.getState().tab);

  // ---------------- camera dock (isolated: a failure here never stops the app) ----------------
  /** @type {{toggle: () => void, isShown: () => boolean} | null} */
  let camDock = null;
  try {
    const appEl = document.querySelector('.app');
    if (appEl && !single) camDock = mountCameraDock(/** @type {HTMLElement} */ (appEl), ctx);
  } catch (err) { console.error('camera dock failed to start', err); }
  // lit only while the dock is on screen (it is hidden on some tabs even when enabled)
  const syncCamBtn = (/** @type {boolean} */ shown) => { camDockBtn.classList.toggle('on', shown); camDockBtn.setAttribute('aria-pressed', String(shown)); };
  syncCamBtn(!!camDock && camDock.isShown());
  bus.on('camera-dock-visible', (/** @type {any} */ v) => syncCamBtn(!!v));
  camDockBtn.addEventListener('click', () => { if (camDock) camDock.toggle(); });

  // ---------------- inspector ----------------
  const inspector = mountInspector($('inspector'), ctx);

  // ---------------- bottom timeline ----------------
  const tl = new Timeline($('bottombar'), { height: 44, onSeek: (f) => store.set({ frame: f }), ariaLabel: 'Frame timeline (worst frames and bookmarks)' });
  /** @type {any[]} */
  let worst = [];
  const drawMarkers = () => {
    const s = store.getState();
    const pal = palette();
    const fl = frames();
    tl.setFrames(fl);
    tl.setCursor(s.frame);
    const mine = worst.filter((w) => w.seq_id === s.seq);
    const mx = Math.max(1, ...mine.map((w) => (w.fp || 0) + (w.fn || 0)));
    const marks = mine.map((w) => ({ frame: w.index, value: ((w.fp || 0) + (w.fn || 0)) / mx, color: (w.fp || 0) >= (w.fn || 0) ? pal.fp : pal.fn, title: `FP ${w.fp} FN ${w.fn} (worst frames)` }));
    for (const b of s.session.bookmarks) if (b.run === s.run && b.seq === s.seq) marks.push({ frame: b.frame, value: 0.35, color: pal.select, title: `bookmark${b.note ? ': ' + b.note : ''}` });
    tl.setMarkers(marks);
  };
  /** @type {AbortController | null} */
  let markCtl = null;
  const loadMarkers = debounce(async () => {
    const s = store.getState();
    if (isOriginal()) worst = [];
    drawMarkers();
    if (!s.run || isOriginal()) return;
    if (markCtl) markCtl.abort();
    markCtl = new AbortController();
    try {
      const sum = await data.summary(s.run, markCtl.signal);
      worst = (sum && sum.worst_frames) || [];
      drawMarkers();
    } catch (e) {
      if (!isAbortError(e)) worst = [];
    }
  }, 200);
  requestMarkers = () => loadMarkers();
  store.subscribe(() => loadMarkers(), (s) => [s.run, s.filters.scoreThr, s.filters.distThr]);
  store.subscribe(() => drawMarkers(), (s) => [s.seq, s.frame, s.session.bookmarks]);
  loadMarkers();

  // ---------------- selection follows frame changes ----------------
  store.subscribe((s, prev) => {
    const selKeys = /** @type {const} */ (['selectedDet', 'selectedQuery', 'selectedTrack', 'selectedGt']);
    const selChanged = selKeys.some((k) => s[k] !== prev[k]);
    if (selChanged) return; // the same update chose a selection for the new frame
    if (s.run !== prev.run || s.seq !== prev.seq) {
      if (prev.run !== null) store.clearSelection();
      return;
    }
    if (s.frame === prev.frame) return;
    const sel = { selectedDet: s.selectedDet, selectedQuery: s.selectedQuery, selectedTrack: s.selectedTrack, selectedGt: s.selectedGt };
    if (selKeys.every((k) => sel[k] === null) || !s.run || !s.seq) return;
    const run = s.run, seq = s.seq, from = prev.frame, to = s.frame;
    const fl = frames();
    const stepN = fl.indexOf(to) - fl.indexOf(from);
    Promise.all([data.frame(run, seq, from), data.frame(run, seq, to)]).then(([oldF, newF]) => {
      const cur = store.getState();
      if (cur.run !== run || cur.seq !== seq || cur.frame !== to) return;
      if (selKeys.some((k) => cur[k] !== sel[k])) return;
      if (!manifest) return;
      store.set(carrySelection(sel, oldF, newF, modelInfo(manifest).profile, stepN));
    }).catch(() => {});
  }, (s) => [s.run, s.seq, s.frame]);

  // ---------------- complete partial selections (deep links such as #/microscope?...&det=3) ----------------
  // A click fills det, query, track and gt together; a hand-written or shared URL may carry only one of them.
  // Fill in the missing ones with the same linking rules, never overwriting a field that is already set.
  let completedKey = '';
  const completeSelection = () => {
    const s = store.getState();
    if (!s.run || !s.seq || s.frame === null || s.frame === undefined) return;
    const needDet = s.selectedDet !== null && s.selectedQuery === null;
    const needQuery = s.selectedQuery !== null && s.selectedDet === null && s.selectedTrack === null;
    if (!needDet && !needQuery) return;
    const key = `${s.run}|${s.seq}|${s.frame}|${s.selectedDet}|${s.selectedQuery}`;
    if (key === completedKey) return; // already completed (or nothing to add) for this exact state
    completedKey = key;
    const { run, seq, frame } = s;
    data.frame(run, seq, frame).then((f) => {
      const cur = store.getState();
      if (cur.run !== run || cur.seq !== seq || cur.frame !== frame) return;
      const patch = needDet ? linkFromDetection(f, /** @type {number} */ (cur.selectedDet))
        : linkFromQuery(f, /** @type {number} */ (cur.selectedQuery));
      /** @type {Record<string, any>} */
      const fill = {};
      for (const [k, v] of Object.entries(patch)) if (/** @type {any} */ (cur)[k] === null && v !== null) fill[k] = v;
      if (Object.keys(fill).length) store.set(fill);
    }).catch(() => {});
  };
  store.subscribe(() => completeSelection(),
    (s) => [s.run, s.seq, s.frame, s.selectedDet, s.selectedQuery, s.selectedTrack]);
  completeSelection();

  // ---------------- playback ----------------
  // core/playback.js: preload the next frame, wait for its recorded slot, show it, wait until the active tab has
  // rendered it ('frame-rendered'); never skips a frame, reports the achieved rate and late frames.
  let playing = false;
  /** @type {Set<string>} */
  const renderReporters = new Set();
  /** @type {any} */
  let lastRendered = null;
  bus.on('frame-rendered', (/** @type {any} */ e) => { renderReporters.add(e.tab); lastRendered = e; });
  const meter = new PlayMeter();
  const showPlayInfo = () => {
    const hz = meter.hz();
    playInfo.textContent = store.getState().playing || meter.shown
      ? `${hz ? hz.toFixed(2) + ' Hz' : '…'}${meter.behind ? ` · ${meter.behind} behind` : ''}` : '';
    playInfo.classList.toggle('warn', meter.behind > 0);
  };
  const playLoop = async () => {
    if (playing) return;
    playing = true;
    meter.reset();
    let slotStart = performance.now();
    let retries = 0;
    while (store.getState().playing) {
      const s = store.getState();
      const fl = frames();
      const next = stepFrame(fl, s.frame, 1);
      if (!s.run || !s.seq || next === s.frame) {
        store.set({ playing: false });
        break;
      }
      const run = s.run, seq = s.seq;
      const interval = playInterval(manifest, seq, s.frame, next, Number(speedSel.value));
      try {
        const pre = { run, seq, index: next, promises: /** @type {Promise<any>[]} */ ([]) };
        bus.emit('play-preload', pre);
        await Promise.all([data.frame(run, seq, next), Promise.allSettled(pre.promises)]); // next frame loaded
        retries = 0;
      } catch (err) {
        // a shared in-flight frame request cancelled by a tab's frame switch: load it again
        if (isAbortError(err) && ++retries <= 3) continue;
        store.set({ playing: false });
        bus.emit('toast', { kind: 'warn', message: `play stopped: frame ${next} could not be loaded (${err && /** @type {any} */ (err).message || err})` });
        break;
      }
      const wait = slotStart + interval - performance.now();
      if (wait > 0) await new Promise((r) => setTimeout(r, wait));
      const cur = store.getState();
      if (!cur.playing) break;
      if (cur.run !== run || cur.seq !== seq) { store.set({ playing: false }); break; }   // nothing plays the new sequence: show it as paused
      if (cur.frame !== s.frame) { slotStart = performance.now(); continue; }              // a seek during the wait: go on from the new frame, not back to the old one
      const late = interval > 0 && wait < -Math.max(30, interval * 0.1);   // 'max' has no slot to miss
      slotStart = performance.now();
      store.set({ frame: next });
      data.prefetchAround(false);
      if (renderReporters.has(cur.tab)) await waitRendered(bus, { run, seq, index: next }, RENDER_TIMEOUT_MS, lastRendered);
      meter.step(performance.now(), late);
      showPlayInfo();
      if (interval === 0) await new Promise((r) => setTimeout(r, 0));
    }
    playing = false;
    showPlayInfo();
  };
  store.subscribe(() => { if (store.getState().playing) playLoop(); }, (s) => [s.playing]);
  store.subscribe(() => data.prefetchAround(false), (s) => [s.run, s.seq, s.frame]);

  // ---------------- theme ----------------
  store.subscribe(() => {
    applyTheme(store.getState().theme);
    bus.emit('theme', store.getState().theme);
    showTab(store.getState().tab); // canvases read the palette when drawing
    inspector.refresh();
    drawMarkers();
  }, (s) => [s.theme]);

  // ---------------- W25 live settings, W26 health, progress, monitor ----------------
  store.subscribe(() => { settings.setRun(store.getState().run); }, (s) => [s.run]);
  settings.setRun(store.getState().run);
  settings.on('appearance.', (k) => {
    applyAppearance();
    if (k === 'appearance.theme') store.set({ theme: resolveTheme(String(settings.get('appearance.theme', 'dark'))) });
    if (k === 'appearance.gt_color') showTab(store.getState().tab);   // canvases read the palette when drawing
    if (k === 'appearance.nav_order') rearrangeNav();
    if (k === 'appearance.emoji' || k === 'appearance.nav_icons') updateNav();
  });
  try {
    matchMedia('(prefers-color-scheme: light)').addEventListener('change', () => {
      if (settings.get('appearance.theme') === 'auto') store.set({ theme: resolveTheme('auto') });
    });
  } catch { /* old browsers */ }
  settings.on('eval.', () => {
    const prevD = defaultFilters();
    setFilterDefaults(evalDefaults());
    const nd = defaultFilters();
    const f = store.getState().filters;
    /** @type {any} */
    const patch = {};
    // follow the new default only where the current value still is the old default (not set by the URL / the user)
    if (f.scoreThr === prevD.scoreThr) patch.scoreThr = nd.scoreThr;
    if (f.distThr === prevD.distThr) patch.distThr = nd.distThr;
    if (JSON.stringify(f.classes) === JSON.stringify(prevD.classes)) patch.classes = nd.classes;
    if (f.statuses.join() === prevD.statuses.join()) patch.statuses = nd.statuses;
    store.setFilters(patch);
  });
  settings.on('resources.browser.max_mb', (_k, v) => { try { frameBuffer.setBudget(Number(v)); } catch { /* invalid */ } });
  settings.on('advanced.request_timeout_s', (_k, v) => { client.requestTimeoutS = Number(v); });
  settings.on('player.play_speed', (_k, v) => { speedSel.value = String(v); });
  const health = mountHealth(healthSlot, banner, ctx, { reloadView: () => showTab(store.getState().tab) });
  // Software Update status: at start and every 5 minutes (the backend fetches the remote itself, in the background)
  const checkUpdates = async () => {
    if (client.mode !== 'api') return;
    try {
      const st = await client._send('GET', '/api/x/update/status', undefined, undefined, 'json');
      const b = badgeState(st);
      updateBtn.hidden = !b.show;
      updateBtn.textContent = b.text;
      updateBtn.title = b.title;
      updateBtn.dataset.kind = b.kind || '';
      bus.emit('update-status', st);
      const back = restartedText(st);
      if (back) bus.emit('toast', { message: back });
    } catch { updateBtn.hidden = true; }
  };
  bus.on('update-check', () => { checkUpdates(); });
  const readLoad = async () => {
    if (client.mode !== 'api' || document.hidden) return;
    try {
      const u = await client._send('GET', '/api/hardware/live', undefined, undefined, 'json');
      const ms = loadMeters(u);
      meterBox.hidden = !ms.length;
      meterBox.title = loadDetails(u);
      meterBox.replaceChildren(...ms.map((m) => h('span', { class: `meter meter-${m.level}`, dataset: { key: m.key } },
        h('span', { class: 'meter-label' }, m.label),
        h('span', { class: 'meter-bar' }, h('span', { class: 'meter-fill', style: `width:${Math.max(2, Math.min(100, m.pct))}%` })),
        h('span', { class: 'meter-val' }, `${m.pct}%`))));
    } catch { meterBox.hidden = true; }
  };
  readLoad();
  setInterval(readLoad, 3000);
  checkUpdates();
  setInterval(checkUpdates, 5 * 60 * 1000);
  /** @type {any} */ (window).gtwbHealth = health;
  // frame-switch timing (frame change -> 'frame-rendered' of that frame)
  store.subscribe((s) => { if (s.run && s.seq) monitor.frameRequested(`${s.run}/${s.seq}/${s.frame}`); }, (s) => [s.run, s.seq, s.frame]);
  // 503 / 504 from the backend guard: say why, without a toast storm
  let lastGuardToast = 0;
  netEvents.on('done', (/** @type {any} */ e) => {
    if ((e.status === 503 || e.status === 504 || e.timeout) && Date.now() - lastGuardToast > 10000 && e.cls !== 'light') {
      lastGuardToast = Date.now();
      bus.emit('toast', { kind: 'warn', message: e.timeout ? `A request timed out (${e.path.split('?')[0]}); the last good view stays on screen.`
        : e.status === 503 ? `Backend under memory pressure (503${e.guard ? `, guard ${e.guard}` : ''}): retrying shortly; the last good view stays on screen.`
          : `Backend deadline exceeded (504) for ${e.path.split('?')[0]}: try a smaller request or see Diagnostics.` });
    }
  });
  // CSS animations (spinner, progress stripe) pause while the page is hidden
  const onVis = () => document.documentElement.classList.toggle('page-hidden', document.hidden);
  document.addEventListener('visibilitychange', onVis);
  onVis();
  // periodic browser report for the Diagnostics checks (small JSON; skipped while hidden)
  setInterval(() => {
    if (client.mode === 'api' && !document.hidden) client._send('POST', '/api/diagnostics/client', undefined, monitor.report(), 'json').catch(() => {});
  }, 60000);
  // performance overlay (advanced.perf_overlay)
  const perf = h('div', { class: 'perf-overlay mono', hidden: true, 'aria-hidden': 'true' });
  document.body.append(perf);
  setInterval(() => {
    const on = settings.get('advanced.perf_overlay', false) === true;
    perf.hidden = !on;
    if (!on || document.hidden) return;
    const fs = p50p95(monitor.frameSwitch);
    const heap = /** @type {any} */ (performance).memory;
    perf.textContent = `frame p50 ${fs.p50 === null ? '—' : Math.round(fs.p50)} ms p95 ${fs.p95 === null ? '—' : Math.round(fs.p95)} ms · long tasks ${monitor.longtasksRecent()}/min · `
      + `req ${monitor.inflight} in flight, ${monitor.timeouts} timeouts${heap ? ` · heap ${(heap.usedJSHeapSize / 2 ** 20).toFixed(0)} MB` : ''} · fb ${(frameBuffer.stats().used_bytes / 2 ** 20).toFixed(0)} MB`;
  }, 1000);

  // ---------------- toasts ----------------
  const toasts = $('toasts');
  bus.on('toast', (/** @type {any} */ t) => {
    // {action: {label, run}}: one button in the toast (Undo of a delete); it stays longer so that it can be reached
    const act = t.action && typeof t.action.run === 'function' ? t.action : null;
    const el = h('div', { class: `toast toast-${t.kind || 'info'}`, role: t.kind === 'error' ? 'alert' : 'status' }, t.message,
      act ? h('button', { class: 'toast-action', type: 'button', onclick: () => { el.remove(); act.run(); } }, act.label || 'Undo') : null);
    toasts.append(el);
    // an error is a sentence to read and act on: it stays, and a click takes it away
    if (t.kind === 'error') { el.title = 'Click to close'; el.addEventListener('click', () => el.remove()); }
    setTimeout(() => el.remove(), act ? 12000 : t.kind === 'error' ? 20000 : 3500);
  });

  // Run Control (tabs/ext/launcher.js): a finished export appears in the run selector without a reload;
  // {run, tab} also selects it and switches tab, {seq} its sequence; {fresh}: the data folders were changed, so every cache of the browser is dropped first.
  bus.on('runs-refresh', async (/** @type {any} */ e) => {
    const fresh = !!(e && e.fresh);
    try {
      const r = fresh ? await reloadData({ client, data, frameBuffer }) : await client.runs({ cache: false });
      if (Array.isArray(r)) { runs = r; runsListed = true; }
    } catch (err) {
      if (e && e.run) bus.emit('toast', { kind: 'error', message: `Cannot open ${e.run}: ${/** @type {any} */ (err).message || err}` });
      return;
    }
    if (fresh) profiles.clear();
    if (!runs.length) await ensureValid();
    syncFrames();
    updateTopbar();
    const row = e && e.run ? runs.find((x) => x.run_id === e.run) : null;
    if (row && !row.error) {
      const same = e.tab && e.tab === store.getState().tab;      // that page is open already: it is built again, else it keeps the results it had
      store.set({ run: e.run, ...(e.seq ? { seq: e.seq, frame: 0 } : {}), ...(e.tab ? { tab: e.tab } : {}) });
      if (fresh && same) showTab(e.tab);
      if (fresh) bus.emit('data-reloaded', {});
    } else if (row) bus.emit('toast', { kind: 'error', message: `Run ${e.run} cannot be opened: ${row.error}` });
    else if (e && e.run) bus.emit('toast', { kind: 'warn', message: `Run ${e.run} does not exist (yet): the export probably failed or is still running. Its log in Run Control says why.` });
  });

  // "Reload data" (top bar, Shift+R): new runs appear, the current run's manifest is read again, every cache of the browser is dropped and the
  // open tab is rebuilt. The URL state (run, sequence, frame, selection) is kept where it is still valid (ensureValid / the store normalizer).
  let reloading = false;
  const reloadAll = async () => {
    if (reloading) return;
    reloading = true;
    reloadBtn.setAttribute('disabled', '');
    try {
      runs = await reloadData({ client, data, frameBuffer });
      runsListed = true;
      profiles.clear();
      await ensureValid();
      syncFrames();
      updateTopbar();
      refreshNav();
      learnProfile(store.getState().run);
      learnProfile(store.getState().runB);
      showTab(store.getState().tab);
      inspector.refresh();
      requestMarkers();
      bus.emit('data-reloaded', {});            // the camera dock (and anything else outside the tab) loads again
      bus.emit('toast', { message: `Reloaded: ${runs.length} run(s).` });
    } catch (err) {
      bus.emit('toast', { kind: 'error', message: `Reload failed: ${/** @type {any} */ (err).message || err}` });
    } finally {
      reloading = false;
      reloadBtn.removeAttribute('disabled');
    }
  };
  bus.on('reload-data', () => { reloadAll(); });
  // errorBox "Go to first frame": the first frame this sequence has
  bus.on('goto-first-frame', async () => {
    const s = store.getState();
    if (!s.run) return;
    try {
      const target = firstFrameOf(await data.manifest(s.run), s.seq);
      if (target) store.set(target);
      else bus.emit('toast', { kind: 'warn', message: 'This run has no frames.' });
    } catch (err) {
      bus.emit('toast', { kind: 'error', message: `Cannot read the frames of ${s.run}: ${/** @type {any} */ (err).message || err}` });
    }
  });

  // ---------------- keyboard ----------------
  installShortcuts({
    reload: () => { reloadAll(); },
    step,
    jump: stepTo,
    togglePlay: () => store.set({ playing: !store.getState().playing }),
    layer: (d) => {
      const L = manifest ? modelInfo(manifest).numLayers : 4;
      store.set({ layer: Math.max(0, Math.min(L - 1, store.getState().layer + d)) });
    },
    focusSearch: () => {
      const el = /** @type {HTMLInputElement | null} */ (workspace.querySelector('[data-search]'));
      if (el) {
        el.focus();
        el.select();
      }
    },
    clearSelection: () => {
      if (help.open) help.close();
      else store.clearSelection();
    },
    tabKey: (k) => {
      const t = TABS.find((x) => x.key === k);
      if (t && layoutMgr && layoutMgr.isHidden(t.id)) return;   // a tab the layout hides has no number shortcut
      if (t) store.set({ tab: t.id });
    },
    bookmark: async () => {
      const m = await import('./tabs/sessions.js');
      m.addBookmark(ctx);
    },
    toggleTheme,
    cameraDock: () => { if (camDock) camDock.toggle(); },
    help: () => (help.open ? help.close() : help.showModal()),
  });
}

boot().catch((err) => {
  console.error(err);
  const ws = document.getElementById('workspace');
  if (ws) {
    clear(ws);
    ws.append(errorBox(err, () => location.reload()));
  }
});
