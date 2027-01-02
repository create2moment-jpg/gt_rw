// @ts-check
/**
 * Tab registry. Each tab is a lazily imported ES module exporting
 *   mount(root: HTMLElement, ctx: AppContext) => { unmount(): void }
 * To add a tab: create js/tabs/<name>.js with `export function mount(root, ctx)` and add an entry
 * here, and its id to the plugin it belongs to (backend/gtdebug_backend/builtin_plugins/*.toml). The id becomes the hash route
 * (#/<id>), `key` the number shortcut. Tabs of installed plugins are added at start (tabs/plugins.js), which changes TABS and
 * TAB_IDS in place: read them when needed, do not copy them at import time.
 */

/**
 * @typedef {Object} AppContext
 * @property {string} api_version  version of this object (tabs/plugins.js CTX_API_VERSION)
 * @property {import('../core/store.js').Store} store
 * @property {import('../api/data.js').DataService} data
 * @property {import('../api/client.js').ApiClient} client
 * @property {import('../core/events.js').Emitter} bus
 * @property {(tab: string, patch?: Partial<import('../core/store.js').AppState>) => void} navigate
 * @property {(tabId: string) => Record<string, any>} tabState  per-tab view state that survives tab switches
 * @property {(tabId: string) => LayoutApi} layout  panel / split state of a tab in the active layout (js/layouts; inert while layouts are off: enabled false, defaults returned, nothing saved)
 * @property {import('../layouts/manager.js').LayoutManager} [layoutManager]  only while layouts are on
 * @property {ReturnType<typeof import('../gadgets/host.js').createGadgetHost>} [gadgets]  only while ui.gadgets.enabled and layouts are on (js/gadgets)
 */

/**
 * What a tab gets from `ctx.layout(tabId)` (layouts add-on). With layouts off `enabled` is false, `panel` / `split` return their
 * defaults and the setters do nothing, so a tab can call it unconditionally and only build a split when `enabled`.
 * @typedef {Object} LayoutApi
 * @property {boolean} enabled
 * @property {Record<string, boolean>} panels  saved panel visibility
 * @property {Record<string, number>} splits  saved split fractions
 * @property {(name: string, dflt?: boolean) => boolean} panel
 * @property {(name: string, dflt: number) => number} split
 * @property {(name: string, shown: boolean) => void} setPanel
 * @property {(name: string, fraction: number) => void} setSplit
 * @property {() => string[]} [gadgets]  gadgets docked on this tab in the active layout ("<id>[:s|m|l]", js/gadgets; absent while layouts are off)
 * @property {(list: string[]) => void} [setGadgets]  replace that list (copy-on-write fork on the first change; no change = no edit)
 * @property {(patch: {panels?: Record<string, boolean>, splits?: Record<string, number>}) => void} set
 */

/**
 * @typedef {Object} TabInstance
 * @property {() => void} unmount
 */

/**
 * @typedef {Object} TabModule
 * @property {(root: HTMLElement, ctx: AppContext) => TabInstance} mount
 */

import { gate } from '../core/profile.js';

/**
 * @typedef {Object} TabDef
 * @property {string} id
 * @property {string} label
 * @property {string} short   2-3 letter label for the collapsed nav
 * @property {string} key     keyboard shortcut
 * @property {string} title   tooltip
 * @property {string} section id of the sidebar section (SECTIONS)
 * @property {() => Promise<TabModule>} load
 * @property {string} [probeKey]  which flag of the probe answer must be true (default 'available')
 * @property {{panels?: string[], splits?: string[]}} [layout]  panel and split names this tab saves through ctx.layout (documentation for the Layouts section; the tab decides what it draws)
 * @property {string[]} [needs]  capability tokens the run's profile must provide (core/profile.js CAPABILITY_REASONS); missing ones dim the nav entry and the tab shows why
 * @property {string} [probe]  optional add-on: a GET url answering {available: boolean}; the nav entry stays hidden until it says true (main.js)
 * @property {boolean} [daily]  true: part of the daily path, shown in user mode; the other tabs sit in "More tools" (navSections)
 * @property {boolean} [frames]  false: the tab shows no single frame, so the frame controls, inspector, timeline and camera dock are hidden (default true)
 */

/**
 * Sidebar sections, top to bottom (the last one sits at the bottom of the sidebar). Grouped by what you do:
 * run things, look at results, debug one detection, look inside the model, data, training, the workbench itself.
 * @typedef {{id: string, label: string, emoji: string, bottom?: boolean}} SectionDef
 * @type {SectionDef[]}
 */
export const SECTIONS = [
  { id: 'run', label: 'Run', emoji: '🚀' },
  { id: 'results', label: 'Results', emoji: '📊' },
  { id: 'debug', label: 'Investigate', emoji: '🔎' },
  { id: 'model', label: 'Inside the model', emoji: '🧠' },
  { id: 'data', label: 'Data', emoji: '🛰️' },
  { id: 'training', label: 'Training', emoji: '📈' },
  { id: 'workbench', label: 'Workbench', emoji: '🧰', bottom: true },
];

/**
 * Order inside each sidebar section (2026-12-05 redesign): the way you work, not the order the tabs were built.
 * Tabs not listed keep their place after the listed ones.
 */
export const NAV_ORDER = [
  'launcher', 'performance', 'debug_runs',
  'scorecard', 'cohorts', 'scenarios', 'overview', 'detections', 'tracking', 'compare', 'negative_effects', 'recorder',
  'investigation', 'explain', 'whatif', 'internals', 'insights', 'aeb',
  'queries', 'learned-vs-tracked', 'refpoints', 'microscope', 'attention', 'featuremaps',
  'player', 'gt_quality', 'radar_attrs',
  'training', 'head_training', 'trainprobe', 'mf_bridge',
  'docs', 'settings', 'solution', 'resources', 'storage', 'diagnostics', 'sessions',
];

/** @type {TabDef[]} */
export const TABS = [
  { id: 'scorecard', daily: true, frames: false, section: 'results', label: 'Scorecard', short: 'SC', key: '1', title: 'The results of your evaluated models: how good, where weak and why; two models side by side; a report for a colleague or an AI agent', load: () => import('./scorecard.js') },
  { id: 'overview', daily: true, frames: false, section: 'results', label: 'Capture overview', short: 'OV', key: '', title: 'Summary of one capture (a deep recording of a model on a few sequences): totals, per class, calibration, worst frames', load: () => import('./overview.js') },
  { id: 'detections', daily: true, section: 'results', label: 'Detections', short: 'DT', key: '2', title: 'BEV + camera views with TP/FP/FN colouring and filters', load: () => import('./detections.js') },
  { id: 'investigation', section: 'debug', label: 'FP / FN Investigation', short: 'FX', key: '3', title: 'Ranked errors with evidence cards', load: () => import('./investigation.js') },
  { id: 'queries', section: 'model', label: 'Queries', short: 'QY', key: '4', title: 'All query slots by slot group, coverage of learned reference points', load: () => import('./queries.js') },
  // The id stays 'learned-vs-tracked' for URL compatibility; the nav label comes from the run's slot groups (profile.tabLabel).
  { id: 'learned-vs-tracked', needs: ['slot_groups'], section: 'model', label: 'Slot groups', short: 'SG', key: '5', title: 'Two slot groups side by side (e.g. learned vs memory)', load: () => import('./learnedVsTracked.js') },
  { id: 'microscope', section: 'model', label: 'Sampling Microscope', short: 'SM', key: '6', title: 'One query x layer: sample points in BEV and cameras, sensor contributions', load: () => import('./microscope.js') },
  { id: 'attention', needs: ['self_attention'], section: 'model', label: 'Self-attention', short: 'SA', key: '7', title: 'Top-K self-attention partners per layer (head-averaged)', load: () => import('./attention.js') },
  { id: 'featuremaps', section: 'model', label: 'Feature maps', short: 'FM', key: '', title: 'Encoder feature-map norms (fm.*) per sensor: camera overlays, BEV maps, multiscale, change vs previous frame, sequence statistics', load: () => import('./ext/featuremaps.js') },
  { id: 'tracking', needs: ['temporal_memory'], section: 'results', label: 'Tracking', short: 'TR', key: '8', title: 'Tracks x frames: births, deaths, evictions, ID switches', load: () => import('./tracking.js') },
  { id: 'compare', section: 'results', label: 'Compare', short: 'CP', key: '9', title: 'Run A vs run B on the same frame', load: () => import('./compare.js') },
  { id: 'sessions', frames: false, section: 'workbench', label: 'Sessions', short: 'SS', key: '0', title: 'Save / load / export investigations', load: () => import('./sessions.js') },
  // Extension tabs (one module per feature in js/tabs/ext/, built independently; backend routes under /api/x/<name>/)
  { id: 'mf_bridge', frames: false, section: 'training', label: 'Model Forensic', short: 'MF', key: '', probe: '/api/x/mf_bridge/status', probeKey: 'enabled', title: 'Optional add-on: download an Azure ML run\'s checkpoint and composed config with your Model Forensic tool and use them for a recompute; when Model Forensic is not found the tab is its Setup (hidden only when switched off in Settings)', load: () => import('./ext/mf_bridge.js') },
  { id: 'docs', daily: true, frames: false, section: 'workbench', label: 'Docs', short: 'DO', key: '', title: 'Read and search the documents of this repository: improvement plans, prompts, dataset checks, feature pages', load: () => import('./ext/docs.js') },
  { id: 'storage', daily: true, frames: false, section: 'workbench', label: 'Storage', short: 'ST', key: '', probe: '/api/x/storage', title: 'What uses disk space: the results store with its models, captures by part, caches and checkpoint folders (read-only); pin, move to trash, restore, slim a capture, empty the trash', load: () => import('./ext/storage.js') },
  { id: 'launcher', daily: true, frames: false, section: 'run', label: 'Run Control', short: 'RC', key: '', title: 'Start the commands (sensor export, validation, checks) with their options, follow progress and logs, stop runs, see every workspace process - no terminal needed', load: () => import('./ext/launcher.js') },
  { id: 'performance', daily: true, frames: false, section: 'run', label: 'Performance', short: 'PF', key: '', title: 'Where the time of a night, a rehearsal or a Tune goes: what holds it up, which code it is, and what to change next', load: () => import('./ext/performance.js') },
  { id: 'debug_runs', daily: true, frames: false, section: 'run', label: 'Debug', short: 'DB', key: '', title: 'One click finds out why a run failed or what it is doing now; the answer stands beside the button', load: () => import('./ext/debug_runs.js') },
  { id: 'player', daily: true, section: 'data', label: 'Sensor Player', short: 'SP', key: '', title: 'Sensor data player: radar/lidar points, properties, 3D labels, interpretation hints', load: () => import('./ext/player.js') },
  { id: 'gt_quality', daily: true, frames: false, section: 'data', label: 'GT quality', short: 'GQ', key: '', title: 'Is the ground truth itself right: labels that jump or change, frames and lidar from another moment, and the checks over the training data', load: () => import('./ext/gt_quality.js') },
  { id: 'radar_attrs', section: 'data', label: 'Radar attributes', short: 'RA', key: '', title: 'Which radar attributes separate water spray and vegetation false positives from real objects: ranking, distributions, scatter, per-track series, hypothesis presets (capture-only debug fields included)', load: () => import('./ext/radar_attrs.js') },
  { id: 'cohorts', daily: true, frames: false, section: 'results', label: 'Weak spots & queries', short: 'QC', key: '', title: 'Where the models are weak, metrics for any selection, SQL and cohorts', load: () => import('./ext/cohorts.js') },
  { id: 'scenarios', daily: true, frames: false, section: 'results', label: 'Scenarios', short: 'SN', key: '', title: 'How well up to four models follow the objects of one driving situation: oncoming traffic, while we turn, slow targets', load: () => import('./ext/scenarios.js') },
  { id: 'insights', section: 'debug', label: 'Insights & AI', short: 'AI', key: '', title: 'Automated studies with findings and hints; local AI assistant with a prompt library', load: () => import('./ext/insights.js') },
  { id: 'aeb', section: 'debug', label: 'AEB simulator', short: 'AB', key: '', title: 'AEB SURROGATE simulator (not the production AEB): run an AEB on the model predictions without ground truth, report whether it activates and why; screening of many runs with false activations per hour / km and a review queue', load: () => import('./ext/aeb.js') },
  { id: 'training', frames: false, section: 'training', label: 'Training & Loss', short: 'TL', key: '', title: 'Loss balancing study: sub-losses, uncertainty weights, effective weights, schedule', load: () => import('./ext/training.js') },
  { id: 'explain', section: 'debug', label: 'FP Backtrace', short: 'FB', key: '', title: 'Explain one detection: evidence chain from outcome back to queries, sensors, matching and memory; ranked contributing factors', load: () => import('./ext/explain.js') },
  { id: 'internals', section: 'debug', label: 'Sparse Internals', short: 'SI', key: '', title: 'Sparse-head internals: Hungarian assignment, top-k funnel, memory keep, DN replay; run aggregates', load: () => import('./ext/internals.js') },
  { id: 'whatif', section: 'debug', label: 'What-if', short: 'WI', key: '', title: 'Live what-if replay: drop sensors, clear memory, move/inject queries, thresholds, stride, pose/calibration, attention blocks; result + diff vs baseline', load: () => import('./ext/whatif.js') },
  { id: 'negative_effects', section: 'results', label: 'Regression check', short: 'RG', key: '', title: 'Regression check (negative effects): does variant run B hurt anything baseline run A got right? Recall per class x range x static / moving x sector with intervals, new misses with a control-set rule, first-detection delay, false positives and a pass / fail verdict', load: () => import('./ext/negative_effects.js') },
  { id: 'refpoints', section: 'model', label: 'Ref points', short: 'RP', key: '', title: 'Where the queries sit in the ego frame: distribution of the reference points (q.ref_point) per slot group (all, learned, tracked, radar) for the whole run or one sequence; bird\'s-eye heatmap with the FOV sectors, range / azimuth / z histograms, percentiles, per-sequence overview', load: () => import('./ext/refpoints.js') },
  { id: 'recorder', section: 'results', label: 'Flight Recorder', short: 'FR', key: '', title: 'Flight recorder: trigger events across a long or GT-less run, windows, per-trigger stats; follow a run that is still being written', load: () => import('./ext/recorder.js') },
  { id: 'head_training', frames: false, section: 'training', label: 'Head in training', short: 'HT', key: '', title: 'What the detection head does while it learns: matching, tracked and learned queries, denoising, sensors, loss weights, start points', load: () => import('./ext/head_training.js') },
  { id: 'trainprobe', section: 'training', label: 'Training timeline', short: 'TT', key: '', title: 'Training probe: probe bundles over training steps with the loss curves, metric-over-steps, per-object evolution, when learned / when an FP appeared, step A vs B trace diff', load: () => import('./ext/trainprobe.js') },
  { id: 'solution', frames: false, section: 'workbench', label: 'Solution', short: 'SO', key: '', title: 'Active solution, plugins on / off, the settings in effect and where each comes from, problems with their fixes', load: () => import('./ext/solution.js') },
  { id: 'resources', frames: false, section: 'workbench', label: 'Resources', short: 'RS', key: '', title: 'Data cache and resource management: disk / RAM / browser usage per layer and run, prefetch, limits, clear with dry run, pins', load: () => import('./ext/resources.js') },
  { id: 'settings', daily: true, frames: false, section: 'workbench', label: 'Settings', short: 'ST', key: '', title: 'Every tunable parameter in one place: search, groups, source layer (default / auto hardware / config / user / env / run), reset, use auto, export / import', load: () => import('./settings.js') },
  { id: 'diagnostics', frames: false, section: 'workbench', label: 'Diagnostics', short: 'DG', key: '', title: 'Live health: backend, extensions, runs, real-data sanity, resources, latency, integrations, guard, this browser; self-test and export', load: () => import('./diagnostics.js') },
];

export const TAB_IDS = TABS.map((t) => t.id);

/** Whether a tab works on one frame (TabDef.frames); a tab that is not in the table (a plugin tab added later is) counts as one that does. @param {string} id */
export function usesFrames(id) {
  return TABS.find((t) => t.id === id)?.frames !== false;
}

/** The section of user mode that holds every tab outside the daily path; it starts closed. @type {SectionDef} */
export const MORE_SECTION = { id: 'more', label: 'More tools', emoji: '🗂️' };

/**
 * Tabs of each section in sidebar order (sections without tabs are left out). In user mode only the daily tabs stay in their sections; all
 * others, plugin tabs included, follow in one last section "More tools". It only decides what is shown. @param {boolean} [developer]
 * @returns {{section: SectionDef, tabs: TabDef[]}[]}
 */
export function navSections(developer = true) {
  const rank = (/** @type {TabDef} */ t) => { const i = NAV_ORDER.indexOf(t.id); return i < 0 ? 1e6 + TABS.indexOf(t) : i; };
  const all = SECTIONS.map((section) => ({ section, tabs: TABS.filter((t) => t.section === section.id).sort((a, b) => rank(a) - rank(b)) }));
  if (developer) return all.filter((g) => g.tabs.length);
  const shown = all.map((g) => ({ section: g.section, tabs: g.tabs.filter((t) => t.daily) }));
  const rest = all.flatMap((g) => g.tabs.filter((t) => !t.daily));
  return [...shown, { section: MORE_SECTION, tabs: rest }].filter((g) => g.tabs.length);
}
export const DEFAULT_TAB = 'scorecard';

/**
 * Whether a tab can show content for this model, with the explanation shown otherwise.
 * Unavailable tabs stay reachable (URL compatibility) and render the reason as an empty state.
 * @param {import('../core/profile.js').Profile | null} p @param {string} tabId
 * @returns {import('../core/profile.js').Gate}
 */
export function tabGate(p, tabId) {
  return gate(p, TABS.find((t) => t.id === tabId)?.needs);
}

/** @param {string} id */
export function tabDef(id) {
  return TABS.find((t) => t.id === id) || TABS[0];
}
