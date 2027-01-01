// @ts-check
/**
 * Settings tab layout (pure, owner request 2026-12-05: "modern, Apple philosophy"): which categories the sidebar shows
 * and how they are named, which settings are the everyday ones (always visible) and which go into the folded
 * "Advanced" card, how the advanced ones are sub-grouped, which control each setting gets (switch, segmented
 * buttons, menu, number, text, tags) and how choice values read.
 */

/** Sidebar categories in order: backend group id -> name, icon, tint, one-line description. */
export const CATEGORIES = [
  { id: 'appearance', title: 'Appearance', icon: '◐', tint: '#5e5ce6', blurb: 'Theme, text size and the sidebar.' },
  { id: 'plot', title: 'Player & Points', icon: '◉', tint: '#0a84ff', blurb: 'How many points are drawn, their size, the BEV range and play speed.' },
  { id: 'camera', title: 'Cameras', icon: '◎', tint: '#30b0c7', blurb: 'Native or rectified images and what is drawn on them.' },
  { id: 'eval', title: 'Evaluation', icon: '✓', tint: '#34c759', blurb: 'Score threshold, matching distance and classes used for TP / FP / FN.' },
  { id: 'model', title: 'Model Configs', icon: '★', tint: '#ff9f0a', blurb: 'Your configs and where the config list comes from.' },
  { id: 'compute', title: 'Compute', icon: '⚡', tint: '#30d158', blurb: 'Batch size and data workers of the runs you start in Run Control. Try values on a run, then keep the ones that work for your machine.' },
  { id: 'ai', title: 'Local AI', icon: '✦', tint: '#bf5af2', blurb: 'The local assistant of Insights & AI.' },
  { id: 'resources', title: 'Memory & Disk', icon: '▤', tint: '#64d2ff', blurb: 'RAM and disk budgets, the data cache and read-ahead.' },
  { id: 'gpu', title: 'GPU', icon: '▣', tint: '#ff375f', blurb: 'GPU memory, precision and live replay on the model machine.' },
  { id: 'guard', title: 'Protection', icon: '⛨', tint: '#ff453a', blurb: 'What happens when memory runs low.' },
  { id: 'server', title: 'Server & Jobs', icon: '⇄', tint: '#8e8e93', blurb: 'Port, workers and background jobs.' },
  { id: 'advanced', title: 'Developer', icon: '⌘', tint: '#636366', blurb: 'Logging, the performance overlay and test data.' },
];

/** Everyday settings: always visible in their category. Everything else is in "Advanced". */
export const ESSENTIAL = new Set([
  'appearance.developer_mode', 'appearance.theme', 'appearance.gt_color', 'appearance.ego_style', 'appearance.density', 'appearance.nav_order', 'appearance.nav_icons', 'appearance.emoji', 'appearance.progress_bar',
  'player.lidar.max_points', 'player.radar.max_points', 'player.point_size', 'player.bev_range_m', 'player.play_speed',
  'player.decimation',
  'camera.view', 'camera.overlay.boxes', 'camera.overlay.points', 'camera.overlay.lidar', 'camera.overlay.radar',
  'camera.overlay.queries', 'player.camera.primary',
  'eval.score_thr', 'eval.match_dist', 'eval.ignore_handling', 'eval.classes',
  'configs.favorites', 'configs.collection_path', 'configs.show_deprecated',
  'ai.base_url', 'ai.model', 'ai.allow_remote',
  'resources.cache_root', 'resources.ram.max_mb', 'resources.disk.max_gb', 'resources.prefetch.enabled',
  'gpu.vram_budget_mb', 'gpu.precision', 'gpu.device',
  'compute.batch', 'compute.workers',
  'guard.mode', 'guard.pinned',
  'server.port', 'server.offload_cpu',
  'advanced.perf_overlay', 'advanced.debug_logging',
]);

/** Sub-groups of the Advanced card, longest prefix first wins. */
export const SECTIONS = [
  ['player.filter.', 'Filters'], ['player.health.', 'Sensor health'], ['player.prefetch.', 'Read-ahead'],
  ['player.warm.', 'Read-ahead'], ['player.color_field.', 'Colours'], ['player.sensors.', 'Sensors'],
  ['camera.virtual_', 'Rectified view'], ['ai.retrieval.', 'Retrieval'], ['resources.disk.', 'Disk'],
  ['resources.ram.', 'Memory'], ['resources.prefetch.', 'Read-ahead'], ['resources.', 'Data cache'],
  ['live.', 'Live replay'], ['gpu.', 'GPU work'], ['jobs.', 'Background jobs'], ['synth.', 'Synthetic data'],
];

/** Readable choice values. */
const CHOICE_TEXT = /** @type {Record<string, Record<string, string>>} */ ({
  'player.play_speed': { 0: 'Max', 0.5: '½×', 1: '1×', 2: '2×', 4: '4×' },
  'appearance.emoji': { off: 'Off', on: 'On' },
  'appearance.gt_color': { auto: 'Automatic', sky: 'Sky blue', orange: 'Orange', pink: 'Pink', green: 'Green', yellow: 'Yellow', red: 'Red', blue: 'Blue', violet: 'Violet' },
  'appearance.ego_style': { car: 'Car', marker: 'Simple marker' },
  'appearance.ego_origin': { rear_axle: 'Rear axle', center: 'Box centre' },
  'guard.mode': { advise: 'Advise', auto: 'Automatic', auto_aggressive: 'Aggressive' },
  'gpu.precision': { auto: 'Auto', bf16: 'bf16', fp16: 'fp16', fp32: 'fp32' },
});

/** @param {string} key @param {any} v */
export function choiceText(key, v) {
  const m = CHOICE_TEXT[key];
  if (m && m[String(v)] !== undefined) return m[String(v)];
  const s = String(v).replace(/[_-]+/g, ' ');
  return s.charAt(0).toUpperCase() + s.slice(1);
}

/** The category of a row (unknown groups go to Developer). @param {any} r */
export function categoryOf(r) {
  return CATEGORIES.some((c) => c.id === r.group) ? r.group : 'advanced';
}

/** Category entries for the sidebar with the number of changed settings each. @param {any[]} rows */
export function sidebar(rows) {
  return CATEGORIES.map((c) => {
    const rs = rows.filter((r) => categoryOf(r) === c.id);
    return { ...c, count: rs.length, changed: rs.filter((r) => r.modified).length };
  }).filter((c) => c.count > 0);
}

/** Section title of an advanced row. @param {string} key */
export function sectionOf(key) {
  const hit = SECTIONS.find(([p]) => key.startsWith(p));
  return hit ? hit[1] : 'More';
}

/**
 * The cards of one category: the everyday settings, then Advanced sub-groups. Small categories (<= 6 settings)
 * show everything in one card.
 * @param {any[]} rows rows of one category
 * @returns {{main: any[], advanced: Array<{title: string, rows: any[]}>}}
 */
export function layout(rows) {
  const byLabel = (/** @type {any} */ a, /** @type {any} */ b) => String(a.label || a.key).localeCompare(String(b.label || b.key));
  if (rows.length <= 6) return { main: [...rows].sort(byLabel), advanced: [] };
  const order = [...ESSENTIAL];
  const main = rows.filter((r) => ESSENTIAL.has(r.key)).sort((a, b) => order.indexOf(a.key) - order.indexOf(b.key));
  /** @type {Map<string, any[]>} */ const sec = new Map();
  for (const r of rows.filter((x) => !ESSENTIAL.has(x.key))) {
    const t = sectionOf(r.key);
    if (!sec.has(t)) sec.set(t, []);
    /** @type {any[]} */ (sec.get(t)).push(r);
  }
  const advanced = [...sec].map(([title, rs]) => ({ title, rows: rs.sort(byLabel) }))
    .sort((a, b) => (a.title === 'More' ? 1 : b.title === 'More' ? -1 : a.title.localeCompare(b.title)));
  return { main, advanced };
}

/**
 * The control of a row: switch | segmented | menu | number | tags | text.
 * @param {any} r
 */
export function controlKind(r) {
  if (r.type === 'bool') return 'switch';
  if (r.type === 'enum') {
    const ch = (r.choices || []).map((/** @type {any} */ c) => choiceText(r.key, c));
    return ch.length <= 5 && ch.join('').length <= 30 ? 'segmented' : 'menu';
  }
  if (r.type === 'int' || r.type === 'float') return 'number';
  if (r.type === 'list' && (r.items === 'str' || !r.items) && !r.lengths) return 'tags';
  return 'text';
}

/** Search across every category: label, key, description, value; "changed" / "auto" are filters. @param {any[]} rows @param {string} q */
export function search(rows, q) {
  const n = String(q || '').trim().toLowerCase();
  if (!n) return [];
  if (n === 'changed' || n === 'modified') return rows.filter((r) => r.modified);
  if (n === 'auto') return rows.filter((r) => r.auto);
  const words = n.split(/\s+/);
  return rows.filter((r) => {
    const hay = [r.label, r.key, r.description, JSON.stringify(r.value), (CATEGORIES.find((c) => c.id === categoryOf(r)) || {}).title].join(' ').toLowerCase();
    return words.every((w) => hay.includes(w));
  });
}

/** When the change takes effect, in words ('' = immediately). @param {any} r */
export function applyNote(r) {
  if (r.readonly && r.action && r.action.label) return `Not editable in this list. Use "${r.action.label}"; or, where the backend runs: ${r.env_var || ''} / config/${r.repo ? String(r.repo.file).replace(/^config\//, '') : 'a repo file'}.`;
  if (r.readonly) return `Read-only here. Set it with the environment variable ${r.env_var || ''} or in config/${r.repo ? String(r.repo.file).replace(/^config\//, '') : 'a repo file'} where the backend runs.`;
  if (r.apply === 'restart') return 'Takes effect after the workbench restarts';
  if (r.apply === 'reload') return 'Takes effect after reloading the page';
  return '';
}

/** Add / remove an item of a tag list (no duplicates, trimmed). @param {string[]} list @param {string} item @param {boolean} on */
export function toggleTag(list, item, on) {
  const x = String(item || '').trim();
  const cur = (Array.isArray(list) ? list : []).map(String);
  if (!x) return cur;
  return on ? (cur.includes(x) ? cur : [...cur, x]) : cur.filter((y) => y !== x);
}
