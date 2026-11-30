// @ts-check
/**
 * Tab registry. Each tab is a lazily imported ES module exporting
 *   mount(root: HTMLElement, ctx: AppContext) => { unmount(): void }
 * To add a tab: create js/tabs/<name>.js with `export function mount(root, ctx)` and add an entry
 * here. The id becomes the hash route (#/<id>), `key` the number shortcut.
 */

/**
 * @typedef {Object} AppContext
 * @property {import('../core/store.js').Store} store
 * @property {import('../api/data.js').DataService} data
 * @property {import('../api/client.js').ApiClient} client
 * @property {import('../core/events.js').Emitter} bus
 * @property {(tab: string, patch?: Partial<import('../core/store.js').AppState>) => void} navigate
 * @property {(tabId: string) => Record<string, any>} tabState  per-tab view state that survives tab switches
 */

/**
 * @typedef {Object} TabInstance
 * @property {() => void} unmount
 */

/**
 * @typedef {Object} TabModule
 * @property {(root: HTMLElement, ctx: AppContext) => TabInstance} mount
 */

/**
 * @typedef {Object} TabDef
 * @property {string} id
 * @property {string} label
 * @property {string} short   2-3 letter label for the collapsed nav
 * @property {string} key     keyboard shortcut
 * @property {string} title   tooltip
 * @property {() => Promise<TabModule>} load
 */

/** @type {TabDef[]} */
export const TABS = [
  { id: 'overview', label: 'Overview', short: 'OV', key: '1', title: 'Run metadata, per-class TP/FP/FN, calibration, worst frames', load: () => import('./overview.js') },
  { id: 'detections', label: 'Detections', short: 'DT', key: '2', title: 'BEV + camera views with TP/FP/FN colouring and filters', load: () => import('./detections.js') },
  { id: 'investigation', label: 'FP / FN Investigation', short: 'FX', key: '3', title: 'Ranked errors with evidence cards', load: () => import('./investigation.js') },
  { id: 'queries', label: 'Queries', short: 'QY', key: '4', title: 'All query slots by slot group, coverage of learned reference points', load: () => import('./queries.js') },
  // The id stays 'learned-vs-tracked' for URL compatibility; the nav label comes from the run's slot groups (profile.tabLabel).
  { id: 'learned-vs-tracked', label: 'Slot groups', short: 'SG', key: '5', title: 'Two slot groups side by side (e.g. learned vs memory)', load: () => import('./learnedVsTracked.js') },
  { id: 'microscope', label: 'Sampling Microscope', short: 'SM', key: '6', title: 'One query x layer: sample points in BEV and cameras, sensor contributions', load: () => import('./microscope.js') },
  { id: 'attention', label: 'Self-attention', short: 'SA', key: '7', title: 'Top-K self-attention partners per layer (head-averaged)', load: () => import('./attention.js') },
  { id: 'tracking', label: 'Tracking', short: 'TR', key: '8', title: 'Tracks x frames: births, deaths, evictions, ID switches', load: () => import('./tracking.js') },
  { id: 'compare', label: 'Compare', short: 'CP', key: '9', title: 'Run A vs run B on the same frame', load: () => import('./compare.js') },
  { id: 'sessions', label: 'Sessions', short: 'SS', key: '0', title: 'Save / load / export investigations', load: () => import('./sessions.js') },
  // Extension tabs (one module per feature in js/tabs/ext/, built independently; backend routes under /api/x/<name>/)
  { id: 'launcher', label: 'Run Control', short: 'RC', key: '', title: 'Start the commands (sensor export, validation, checks) with their options, follow progress and logs, stop runs, see every workspace process - no terminal needed', load: () => import('./ext/launcher.js') },
  { id: 'player', label: 'Sensor Player', short: 'SP', key: '', title: 'Loomy sensor data player: radar/lidar points, properties, 3D labels, interpretation hints', load: () => import('./ext/player.js') },
  { id: 'cohorts', label: 'Query & Cohorts', short: 'QC', key: '', title: 'SQL over object/frame/track state and evaluation records; cohort metrics; FP forensics', load: () => import('./ext/cohorts.js') },
  { id: 'insights', label: 'Insights & AI', short: 'AI', key: '', title: 'Automated studies with findings and hints; local AI assistant with a prompt library', load: () => import('./ext/insights.js') },
  { id: 'training', label: 'Training & Loss', short: 'TL', key: '', title: 'Loss balancing study: sub-losses, uncertainty weights, effective weights, schedule', load: () => import('./ext/training.js') },
  { id: 'explain', label: 'FP Backtrace', short: 'FB', key: '', title: 'Explain one detection: evidence chain from outcome back to queries, sensors, matching and memory; ranked contributing factors', load: () => import('./ext/explain.js') },
  { id: 'internals', label: 'Sparse Internals', short: 'SI', key: '', title: 'Sparse-head internals: Hungarian assignment, top-k funnel, memory keep, DN replay; run aggregates', load: () => import('./ext/internals.js') },
  { id: 'whatif', label: 'What-if', short: 'WI', key: '', title: 'Live what-if replay: drop sensors, clear memory, move/inject queries, thresholds, stride, pose/calibration, attention blocks; result + diff vs baseline', load: () => import('./ext/whatif.js') },
  { id: 'recorder', label: 'Flight Recorder', short: 'FR', key: '', title: 'Flight recorder: trigger events across a long or GT-less run, windows, per-trigger stats; follow a run that is still being written', load: () => import('./ext/recorder.js') },
  { id: 'trainprobe', label: 'Training timeline', short: 'TT', key: '', title: 'Training probe: probe bundles over training steps with the loss curves, metric-over-steps, per-object evolution, when learned / when an FP appeared, step A vs B trace diff', load: () => import('./ext/trainprobe.js') },
  { id: 'resources', label: 'Resources', short: 'RS', key: '', title: 'Data cache and resource management: disk / RAM / browser usage per layer and run, prefetch, limits, clear with dry run, pins', load: () => import('./ext/resources.js') },
  { id: 'settings', label: 'Settings', short: 'ST', key: '', title: 'Every tunable parameter in one place: search, groups, source layer (default / auto hardware / config / user / env / run), reset, use auto, export / import', load: () => import('./settings.js') },
  { id: 'diagnostics', label: 'Diagnostics', short: 'DG', key: '', title: 'Live health: backend, extensions, runs, real-data sanity, resources, latency, integrations, guard, this browser; self-test and export', load: () => import('./diagnostics.js') },
];

export const TAB_IDS = TABS.map((t) => t.id);
export const DEFAULT_TAB = 'overview';

/** @param {string} id */
export function tabDef(id) {
  return TABS.find((t) => t.id === id) || TABS[0];
}
