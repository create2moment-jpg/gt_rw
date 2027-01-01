// @ts-check
/**
 * Surround layout of the Detections camera panel (pure; unit-tested in tests/frontend/test_surround.js).
 *
 * A capture with `--surround-cameras` (features/model_capture.md, Surround view) or a ground-truth config has the four
 * surround (TV) cameras `tv_front`, `tv_left`, `tv_right`, `tv_rear` next to FC1. This module decides where each camera
 * goes in a 360 degree arrangement. It never changes what is drawn in a camera (projection, boxes: components/CameraView.js):
 * only the order and the grid cell. A run without `tv_*` cameras gets the normal list, whatever was asked for.
 *
 *   ring   (3 columns)            strip  (4 columns, one 360 degree row)
 *          [ front ]                     [ left ][ front ][ right ][ rear ]
 *   [ left ][ fc1 ][ right ]                  [      fc1      ]
 *          [ rear  ]
 *
 * Cameras that have no place (the other trifocal crops, other cameras) follow below in the same grid.
 */
import { isFc1 } from '../components/cameraDock_logic.js';

/** Capture ids of the surround cameras (adapters/capture/gtdebug_capture/cameras.py TV_VIEW_NAMES). */
export const TV_ORDER = ['tv_front', 'tv_left', 'tv_right', 'tv_rear'];
export const LAYOUTS = ['list', 'ring', 'strip'];

/** @type {Array<{value: string, label: string, title: string}>} */
export const LAYOUT_OPTIONS = [
  { value: 'list', label: 'normal', title: 'The usual one-column list of cameras' },
  { value: 'ring', label: 'surround', title: 'The four surround cameras around FC1: front above, rear below, left and right at the sides' },
  { value: 'strip', label: '360° strip', title: 'Left, front, right, rear in one row, FC1 below' },
];

/**
 * @typedef {Object} Cell
 * @property {string} id camera id
 * @property {string} role front | left | right | rear | center | extra
 * @property {number} row 1-based grid row
 * @property {number} col 1-based grid column
 * @property {number} colSpan
 */
/**
 * @typedef {Object} SurroundLayout
 * @property {'list' | 'ring' | 'strip'} layout
 * @property {number} cols
 * @property {Cell[]} cells
 * @property {string[]} missing surround cameras this frame does not have (e.g. ['rear'])
 */

/** `front` for `tv_front`, null for any other id. @param {string} id @returns {string | null} */
export function tvRole(id) {
  const i = TV_ORDER.indexOf(String(id));
  return i < 0 ? null : TV_ORDER[i].slice(3);
}

/** @param {Array<{id: string}> | null | undefined} cameras */
export function hasSurround(cameras) {
  return (cameras || []).some((c) => tvRole(c.id) !== null);
}

/**
 * The layout to use: the remembered one only when this frame has surround cameras (else the normal list).
 * @param {unknown} want @param {Array<{id: string}> | null | undefined} cameras
 * @returns {'list' | 'ring' | 'strip'}
 */
export function effectiveLayout(want, cameras) {
  const w = typeof want === 'string' && LAYOUTS.includes(want) ? want : 'list';
  return w !== 'list' && hasSurround(cameras) ? /** @type {'ring' | 'strip'} */ (w) : 'list';
}

/**
 * The camera shown in the middle: fc1, else a wide trifocal crop, else any FC1-family camera.
 * @param {Array<{id: string}>} cameras @returns {string | null}
 */
export function centerCamera(cameras) {
  const ids = cameras.map((c) => c.id);
  return ids.find((i) => i === 'fc1') ?? ids.find((i) => isFc1(i) && /wide/.test(i)) ?? ids.find((i) => isFc1(i)) ?? null;
}

/**
 * Grid cells for the cameras of a frame. `list` returns no cells (the caller keeps its normal order).
 * @param {Array<{id: string}> | null | undefined} cameras @param {unknown} want
 * @returns {SurroundLayout}
 */
export function surroundLayout(cameras, want) {
  const cams = cameras || [];
  const layout = effectiveLayout(want, cams);
  if (layout === 'list') return { layout, cols: 1, cells: [], missing: [] };
  const have = new Set(cams.map((c) => c.id));
  const center = centerCamera(cams);
  /** @type {Cell[]} */
  const cells = [];
  const used = new Set();
  /** @param {string} id @param {string} role @param {number} row @param {number} col @param {number} [colSpan] */
  const put = (id, role, row, col, colSpan = 1) => { cells.push({ id, role, row, col, colSpan }); used.add(id); };
  const ring = layout === 'ring';
  /** @type {Record<string, [number, number]>} */
  const at = ring
    ? { front: [1, 2], left: [2, 1], right: [2, 3], rear: [3, 2] }
    : { left: [1, 1], front: [1, 2], right: [1, 3], rear: [1, 4] };
  for (const id of TV_ORDER) {
    const role = id.slice(3);
    if (have.has(id)) put(id, role, at[role][0], at[role][1]);
  }
  if (center) {
    if (ring) put(center, 'center', 2, 2);
    else put(center, 'center', 2, 2, 2);
  }
  const cols = ring ? 3 : 4;
  const firstFree = ring ? 4 : 3;
  const rest = cams.map((c) => c.id).filter((id) => !used.has(id));
  rest.sort((a, b) => Number(isFc1(b)) - Number(isFc1(a)));   // the other trifocal crops first (stable: frame order inside)
  rest.forEach((id, i) => put(id, 'extra', firstFree + Math.floor(i / cols), 1 + (i % cols)));
  const missing = TV_ORDER.filter((id) => !have.has(id)).map((id) => id.slice(3));
  return { layout, cols, cells, missing };
}

/** Inline CSS of the camera grid. @param {SurroundLayout} l */
export function gridStyle(l) {
  return l.layout === 'list' ? '' : `grid-template-columns: repeat(${l.cols}, minmax(0, 1fr));`;
}

/** Inline CSS of one camera in the grid. @param {Cell} c */
export function cellStyle(c) {
  return `grid-row: ${c.row}; grid-column: ${c.col} / span ${c.colSpan};`;
}

/**
 * A ring in which every picture has the same height: the square surround views stay small, the wide one in the middle gets its width.
 * @param {SurroundLayout} l @param {(id: string) => number | null} aspect width : height of a camera's picture
 * @returns {{aspect: number, columns: number[], share: Map<string, number>} | null} width : height of the whole, widths of the columns
 *   (relative), and the part of its column a picture fills; null without a picture
 */
export function ringShape(l, aspect) {
  const columns = new Array(l.cols).fill(0), rows = new Set();
  for (const c of l.cells) {
    const a = aspect(c.id);
    if (!a) continue;
    columns[c.col - 1] = Math.max(columns[c.col - 1], a);
    rows.add(c.row);
  }
  if (!rows.size) return null;
  return { aspect: columns.reduce((x, y) => x + y, 0) / rows.size, columns,
    share: new Map(l.cells.map((c) => [c.id, (aspect(c.id) || columns[c.col - 1] || 1) / (columns[c.col - 1] || 1)])) };
}

/** One line for the toolbar when surround cameras are missing. @param {SurroundLayout} l */
export function missingText(l) {
  return l.missing.length ? `no ${l.missing.map((m) => `tv_${m}`).join(', ')} in this frame` : '';
}
