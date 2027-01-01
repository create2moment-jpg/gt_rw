// @ts-check
/**
 * Frontend-only settings (W25). Declared here once, registered with the backend (POST /api/settings/schema) and
 * merged into the one schema the Settings tab shows; values live in the same user settings file. Same declaration
 * fields as the Python registry (backend/gtdebug_backend/settings/registry.py): key, type, default, label,
 * description, group, unit, min, max, choices, items, lengths, nullable, scope (user | run), apply (live | reload |
 * restart), owner. Where each key is applied is the `owner`.
 */

const PLAYER = 'frontend/js/tabs/ext/player.js';
const SCAM = 'frontend/js/components/ext/SensorCamera.js';
const MAIN = 'frontend/js/main.js';
const EGO = 'frontend/js/components/egoModel.js';
const DOCK = 'frontend/js/components/cameraDock.js';

/** @type {Array<Record<string, any>>} */
export const FRONTEND_SETTINGS = [
  // ---- appearance
  { key: 'appearance.theme', type: 'enum', default: 'dark', choices: ['dark', 'light', 'auto'], group: 'appearance', label: 'Theme', description: 'auto follows the operating system (prefers-color-scheme). Key t toggles dark / light.', owner: MAIN },
  { key: 'appearance.developer_mode', type: 'bool', default: false, locked: true, group: 'appearance', label: 'Developer mode', description: 'Shows every command in Run Control and the list of variables in Paths & variables. Off: the daily path. It only changes what is shown; it protects nothing.', owner: 'frontend/js/core/mode.js' },
  { key: 'appearance.density', type: 'enum', default: 'normal', choices: ['compact', 'normal', 'comfortable'], group: 'appearance', label: 'Density', description: 'Font size and row height of the whole UI.', owner: 'frontend/css/tokens.css' },
  { key: 'appearance.emoji', type: 'enum', default: 'off', choices: ['off', 'on'], group: 'appearance', label: 'Emoji labels', description: 'Prefix tab names, toolbar buttons and key actions with an emoji (core/labels.js). Screen readers skip them.', owner: 'frontend/js/core/labels.js' },
  { key: 'appearance.nav_order', type: 'enum', default: 'usual', choices: ['usual', 'name'], group: 'appearance', label: 'Tab order', description: 'Order of the tabs inside each section of the sidebar: usual (the daily ones first) or name (A to Z). A layout with its own order comes first. Find a tab: Ctrl+K.', owner: MAIN },
  { key: 'appearance.nav_icons', type: 'enum', default: 'emoji', choices: ['emoji', 'letters'], group: 'appearance', label: 'Sidebar icons', description: 'Icons in front of the tab names in the left sidebar: an emoji per tab, or the two-letter tab code on a tile. The narrow sidebar shows only the icons.', owner: MAIN },
  { key: 'appearance.progress_bar', type: 'bool', default: true, group: 'appearance', label: 'Loading progress bar', description: 'Slim bar with bytes, MB/s, ETA and the source tier (RAM / disk / computed) for loads over ~150 ms.', owner: 'frontend/js/components/ProgressBar.js' },
  { key: 'appearance.gt_color', type: 'enum', default: 'auto', choices: ['auto', 'sky', 'orange', 'pink', 'green', 'yellow', 'red', 'blue', 'violet'], group: 'appearance', label: 'Colour of the labels (GT)', description: 'Colour of the labelled boxes in every view. Automatic: light on the dark theme, dark on the light one. Also in the Sensor Player: Models, the row GT.', owner: 'frontend/js/core/colors.js' },
  { key: 'appearance.ego_style', type: 'enum', default: 'car', choices: ['car', 'marker'], group: 'appearance', label: 'Ego vehicle', description: 'car: large premium coupé-SUV silhouette in the BEV views and the 3D orbit view (points behind it are hidden in 3D); marker: the old triangle / dot.', owner: EGO },
  { key: 'appearance.ego_dims', type: 'list', items: 'float', lengths: [0, 4], default: [], unit: 'm', group: 'appearance', label: 'Ego size', description: 'length, width, height, wheelbase in metres; empty = 4.99, 2.00, 1.71, 3.00. Length, width and height outside 2-12, 1-4 and 1-4 m fall back to the defaults; the wheelbase is limited to what fits the car.', owner: EGO },
  { key: 'appearance.ego_origin', type: 'enum', default: 'rear_axle', choices: ['rear_axle', 'center'], group: 'appearance', label: 'Ego origin', description: 'Where the ego frame origin sits on the car: the rear axle (about 1 m behind and 4 m ahead of the BEV ring centre) or the middle of the box.', owner: EGO },
  // ---- plot and performance
  { key: 'player.lidar.max_points', type: 'int', default: 400000, min: 1000, max: 5000000, unit: 'points', group: 'plot', label: 'Max lidar points drawn', description: 'Per frame and sensor; more are decimated with the strategy below (the cloud itself stays complete for statistics and picking).', owner: PLAYER },
  { key: 'player.radar.max_points', type: 'int', default: 50000, min: 100, max: 1000000, unit: 'points', group: 'plot', label: 'Max radar points drawn', owner: PLAYER },
  { key: 'player.decimation', type: 'enum', default: 'range-stratified', choices: ['uniform', 'range-stratified', 'keep-in-boxes'], group: 'plot', label: 'Decimation', description: 'uniform: every k-th point; range-stratified: equal share per range band (far points survive); keep-in-boxes: every point inside a GT / detection box, the rest uniform.', owner: 'frontend/js/core/decimate.js' },
  { key: 'player.point_size', type: 'int', default: 2, min: 1, max: 6, unit: 'px', group: 'plot', label: 'Point size', owner: PLAYER },
  { key: 'player.point_brightness', type: 'float', default: 1.5, min: 1, max: 5, group: 'plot', label: 'Brightness of the points', description: 'Of the grey points of the sensor state view; 1 = quiet.', owner: PLAYER },
  { key: 'player.color_field.lidar', type: 'str', default: '', group: 'plot', label: 'Default lidar colour field', description: 'Empty = automatic (height / intensity).', owner: PLAYER },
  { key: 'player.color_field.radar', type: 'str', default: '', group: 'plot', label: 'Default radar colour field', description: 'Empty = automatic (Doppler).', owner: PLAYER },
  { key: 'player.filter.max_range_m', type: 'float', default: null, nullable: true, min: 1, max: 2000, unit: 'm', group: 'plot', label: 'Max range', description: 'Hide points farther than this from the ego origin (empty = off).', owner: PLAYER },
  { key: 'player.filter.min_height_m', type: 'float', default: null, nullable: true, min: -50, max: 50, unit: 'm', group: 'plot', label: 'Min height (z)', owner: PLAYER },
  { key: 'player.filter.max_height_m', type: 'float', default: null, nullable: true, min: -50, max: 50, unit: 'm', group: 'plot', label: 'Max height (z)', owner: PLAYER },
  { key: 'player.filter.min_intensity', type: 'float', default: null, nullable: true, min: -1e9, max: 1e9, group: 'plot', label: 'Min intensity', description: 'Lidar points with intensity below are hidden (sensors without intensity unaffected).', owner: PLAYER },
  { key: 'player.filter.roi', type: 'list', items: 'float', lengths: [0, 4], default: [], group: 'plot', label: 'ROI box', description: 'x_min, x_max, y_min, y_max in metres (ego frame); empty = off.', owner: PLAYER },
  { key: 'player.sensors.disabled', type: 'list', items: 'str', default: [], group: 'plot', label: 'Sensors off by default', description: 'Sensor ids hidden when a run opens (e.g. lidar).', owner: PLAYER },
  { key: 'player.ref_lidar', type: 'bool', default: false, group: 'plot', label: 'Lidar for runs without lidar', description: 'Sensor Player: show the lidar of the same recording from the original data with a 1v5r run, only for looking (the model does not use it). Also a button in the player. Off = not loaded.', owner: 'frontend/js/tabs/ext/player_ref_lidar.js' },
  { key: 'player.bev_range_m', type: 'float', default: 110, min: 10, max: 1000, unit: 'm', group: 'plot', label: 'BEV range', description: 'Forward extent of the BEV fit (Fit button, first frame).', owner: PLAYER },
  { key: 'player.focus.auto', type: 'bool', default: true, group: 'plot', label: 'Auto-focus selected box', description: 'Sensor Player: centre and zoom BEV and 3D on a det / GT box when it is selected (also from a link with det= / gt=). The Focus button and Fit work either way.', owner: PLAYER },
  { key: 'player.prefetch.frames_ahead', locked: true, type: 'int', default: 1, min: 0, max: 10, unit: 'frames', group: 'plot', label: 'Browser read-ahead (ahead)', description: 'Clouds and images fetched ahead of the current frame (core/frameBuffer.js).', owner: 'frontend/js/core/frameBuffer.js' },
  { key: 'player.prefetch.frames_behind', locked: true, type: 'int', default: 1, min: 0, max: 10, unit: 'frames', group: 'plot', label: 'Browser read-ahead (behind)', owner: 'frontend/js/core/frameBuffer.js' },
  { key: 'player.play_speed', type: 'enum', default: '1', choices: ['0.5', '1', '2', '4', '0'], group: 'plot', label: 'Play speed', description: 'x recorded frame interval; 0 = as fast as every frame renders.', owner: MAIN },
  // ---- camera
  { key: 'camera.view', type: 'enum', default: 'native', choices: ['native', 'rectified'], group: 'camera', label: 'Camera view', description: 'rectified: reproject the cylinder / deformed-cylinder image to a virtual pinhole from the calibration (straight lines look straight); points and boxes use the same virtual camera.', owner: SCAM },
  { key: 'camera.virtual_fov_deg', type: 'float', default: 100, min: 20, max: 160, unit: 'deg', group: 'camera', label: 'Virtual horizontal FOV', description: 'Clamped to the native field of view.', owner: 'frontend/js/core/rectify.js' },
  { key: 'camera.virtual_width_px', type: 'int', default: 960, min: 160, max: 3840, unit: 'px', group: 'camera', label: 'Virtual image width', owner: 'frontend/js/core/rectify.js' },
  { key: 'camera.overlay.points', type: 'bool', default: true, group: 'camera', label: 'Project points', owner: SCAM },
  { key: 'camera.overlay.boxes', type: 'bool', default: true, group: 'camera', label: 'Project boxes', owner: SCAM },
  { key: 'player.camera.primary', type: 'str', default: 'fc1', group: 'camera', label: 'Primary camera', description: 'Camera shown large (2 x 2 cells) first in the Sensor Player camera grid: an exact id, else the first id starting with it; empty = all the same size.', owner: PLAYER },
  { key: 'camera.overlay.lidar', type: 'bool', default: true, group: 'camera', label: 'Project lidar points', description: 'Lidar points on the camera images (with Project points on); also in the Sensor Player camera bar.', owner: SCAM },
  { key: 'camera.overlay.radar', type: 'bool', default: true, group: 'camera', label: 'Project radar points', description: 'Radar points on the camera images (with Project points on); also in the Sensor Player camera bar.', owner: SCAM },
  { key: 'camera.overlay.queries', type: 'bool', default: true, group: 'camera', label: 'Project queries', description: 'Query slots (Sensor Player toolbar "queries") on the camera images.', owner: SCAM },
  { key: 'ui.camera_dock.enabled', type: 'bool', default: true, group: 'camera', label: 'Camera dock', description: 'Small FC1 camera image of the current frame in a corner of every tab (key c, or the camera button in the top bar). Hidden on Detections and Sensor Player (they show the images themselves), on tabs without a frame, and while a view is maximised. No requests while hidden.', owner: DOCK },
  { key: 'ui.camera_dock.size', type: 'enum', default: 'm', choices: ['s', 'm', 'l'], group: 'camera', label: 'Camera dock size', description: 's / m / l = 200 / 320 / 480 px wide.', owner: DOCK },
  { key: 'ui.camera_dock.corner', type: 'enum', default: 'br', choices: ['br', 'bl', 'tr', 'tl'], group: 'camera', label: 'Camera dock corner', description: 'bottom-right, bottom-left, top-right, top-left of the workspace.', owner: DOCK },
  { key: 'ui.camera_dock.collapsed', type: 'bool', default: false, group: 'camera', label: 'Camera dock collapsed', description: 'Only the thin title bar (no image requests).', owner: DOCK },
  { key: 'ui.camera_dock.camera', type: 'str', default: '', group: 'camera', label: 'Camera dock camera', description: 'Remembered camera id; empty = automatic (fc1, else the fc1 wide crop of trifocal runs, else the first camera with an image). Used only when the frame has that camera.', owner: DOCK },
  { key: 'ui.camera_layout', type: 'enum', default: 'list', choices: ['list', 'ring', 'strip'], group: 'camera', label: 'Camera layout', description: 'How the views that show camera images arrange them, for runs with surround (tv_*) cameras: list = the normal arrangement of each view; ring = the surround cameras around FC1; strip = left, front, right, rear in one row. Also set by the "cameras" switch in those views; one choice for all of them.', owner: 'frontend/js/components/cameraLayout.js' },
  { key: 'ui.gadgets.enabled', type: 'bool', default: false, group: 'advanced', label: 'Gadgets', apply: 'reload', description: 'Switch for gadgets: small views (camera image, mini BEV, frame card) on a right-hand rail of any tab, placed per tab in the active layout (Settings > Gadgets, or "+ gadget" in the top bar). Needs Layouts (layouts.enabled). Off: no rail, no button, every tab mounted as before.', owner: 'frontend/js/gadgets/host.js' },
  { key: 'ui.layout.active', type: 'str', default: '', group: 'advanced', label: 'Active layout', description: 'Id of the active layout (Layouts add-on, setting layouts.enabled): which tabs the sidebar shows. Set from the top bar switcher or Settings > Layouts; empty = every tab.', owner: 'frontend/js/layouts/manager.js' },
  // ---- evaluation (frontend part; thresholds are backend settings)
  { key: 'eval.classes', type: 'list', items: 'int', default: [], scope: 'run', group: 'eval', label: 'Classes shown', description: 'Class indices shown by default (empty = all). URL cls= overrides.', owner: 'frontend/js/core/filters.js' },
  { key: 'eval.ignore_handling', type: 'enum', default: 'show', choices: ['show', 'hide'], scope: 'run', group: 'eval', label: 'Ignored GT', description: 'show: ignored GT boxes are drawn (status IGNORED); hide: filtered out by default. URL st= overrides.', owner: 'frontend/js/core/filters.js' },
  // ---- advanced
  { key: 'advanced.perf_overlay', type: 'bool', default: false, group: 'advanced', label: 'Performance overlay', description: 'Small corner HUD: frame switch ms, long tasks, JS heap, requests in flight.', owner: 'frontend/js/core/monitor.js' },
  { key: 'advanced.request_timeout_s', locked: true, type: 'float', default: 30, min: 2, max: 600, unit: 's', group: 'advanced', label: 'Request timeout (data)', description: 'Client timeout of frame / point requests; light routes use a quarter, long jobs ten times this.', owner: 'frontend/js/api/client.js' },
  { key: 'advanced.health_poll_s', locked: true, type: 'float', default: 2, min: 1, max: 60, unit: 's', group: 'advanced', label: 'Health poll interval', description: 'GET /api/health for the advisory tray (backs off when the backend does not answer).', owner: 'frontend/js/core/health.js' },
];

/** Defaults by key (also used before the backend answered and in mock mode). */
export function frontendDefaults() {
  /** @type {Record<string, any>} */
  const out = {};
  for (const s of FRONTEND_SETTINGS) out[s.key] = s.default;
  return out;
}
