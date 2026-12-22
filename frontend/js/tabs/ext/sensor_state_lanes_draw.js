// @ts-check
/**
 * What the views draw for the estimated lanes of one frame (sensor_state_lanes.js has the geometry): thin dashed borders in a neutral
 * colour, full strength where we really drove and faint on the extension of the path; the lane of the selected car a little stronger and
 * lightly filled; a small label per lane where there is room. The same lines go to the BEV, the 3D view (on the ground) and the cameras.
 */
import { withAlpha } from '../../core/colors.js';
import { frameWindow, borderRuns, laneStrips, lanePoint } from './sensor_state_lanes.js';

const DASH = [7, 6];
const Z = 0.03;                            // on the ground, just above it
const LABEL_AHEAD_M = 26;                  // the labels stand this far along the path ahead of the car
const LABEL_CLEAR_M = 3.5;                 // ... and not where a box is this close
const LABEL_MIN_SCALE = 6;                 // ... and only when a lane is wide enough on screen (pixels per metre) for its label

/**
 * @param {Object} o
 * @param {import('./sensor_state_lanes.js').LaneSheet} o.sheet
 * @param {number} o.at index of the frame's pose in the sheet
 * @param {{left: number, right: number}} o.choice lanes to draw on each side
 * @param {number | null} o.emphasis lane_rel of the lane to stress (the selected car's), null = none
 * @param {string} o.ink the neutral colour @param {string} o.strong the colour of the stressed lane and its label
 * @param {ArrayLike<number>[]} o.boxes centres of the boxes on screen (labels keep clear of them)
 * @returns {{bev: any[], lines: any[], ground: any[], bands: any[]}}
 */
export function laneItems({ sheet, at, choice, emphasis, ink, strong, boxes }) {
  /** @type {any[]} */ const bev = [];
  /** @type {any[]} */ const lines = [];
  /** @type {any[]} */ const ground = [];
  /** @type {any[]} */ const bands = [];
  const win = frameWindow(sheet, at);
  if (!win) return { bev, lines, ground, bands };
  for (const side of /** @type {const} */ ([1, -1])) {
    const n = side > 0 ? choice.left : choice.right;
    const lane = emphasis !== null && Math.sign(emphasis) === side && Math.abs(emphasis) <= n ? Math.abs(emphasis) : 0;
    for (let j = lane === 1 ? 0 : 1; j <= n; j++) {
      const stress = lane > 0 && (j === lane || j === lane - 1);
      for (const run of borderRuns(sheet, side, j, win)) {
        const color = stress ? withAlpha(strong, run.ext ? 0.4 : 0.85) : withAlpha(ink, run.ext ? 0.26 : 0.6);
        const width = stress ? 1.8 : 1;
        bev.push({ kind: 'line', points: run.points, stroke: color, width, dash: DASH });
        const up = run.points.map((p) => [p[0], p[1], Z]);
        lines.push({ points: up, color, width: stress ? 1.8 : 1.1, dash: DASH });
        ground.push({ points: up, color, width: stress ? 2.4 : 1.6, dash: [8, 6] });
      }
    }
    if (lane) {
      for (const strip of laneStrips(sheet, side, lane, win)) {
        const fill = withAlpha(strong, strip.ext ? 0.03 : 0.07);
        bev.push({ kind: 'area', points: strip.points, fill });
        bands.push({ left: strip.left, right: strip.right, fill });
      }
    }
  }
  for (let k = -choice.right; k <= choice.left; k++) {
    const p = lanePoint(sheet, k, at, LABEL_AHEAD_M);
    if (!p || boxes.some((c) => Math.hypot(c[0] - p[0], c[1] - p[1]) < LABEL_CLEAR_M)) continue;
    bev.push({ kind: 'text', x: p[0] - 0.7, y: p[1], align: 'center', text: k > 0 ? `+${k}` : String(k), color: k === emphasis ? strong : withAlpha(ink, 0.85), top: true, reserve: true, minScale: LABEL_MIN_SCALE });
  }
  return { bev, lines, ground, bands };
}
