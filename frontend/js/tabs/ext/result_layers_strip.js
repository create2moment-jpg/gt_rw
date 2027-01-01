// @ts-check
/**
 * Result layers, strips under the player timeline: one row per layer (hit / miss / false per frame, a gap where the layer did not evaluate the frame)
 * and one disagreement row. Drawing only: `drawStrip` takes data and a canvas and keeps no state; the caller owns redraw (ResizeObserver, play head
 * changes). Look follows sensor_state_card.js (TrackStrip): label column on the left, one column per frame, play head outline, hover tint, click = seek.
 * Data comes from result_layers_logic.js (frameSummary + the layer colours of the caller).
 */
import { palette, withAlpha } from '../../core/colors.js';

export const STRIP_LABEL_W = 84;
export const STRIP_ROW_H = 14;
export const STRIP_GAP = 4;

/**
 * @typedef {object} StripRow
 * @property {string} name
 * @property {string} [no] the number of the model in the list, kept when the name is cut
 * @property {string} color                 model colour (slot) of the layer, used for the label swatch
 * @property {string} [line]                'solid' | 'dashed' | 'dotted' | 'dashdot', the swatch uses the same dash
 * @property {ArrayLike<number>} evaluated  per frame, 0 = gap
 * @property {ArrayLike<number>} hit
 * @property {ArrayLike<number>} miss
 * @property {ArrayLike<number>} [other]    detected with the wrong class, not part of miss and fals
 * @property {ArrayLike<number>} fals
 */
/**
 * @typedef {object} StripData
 * @property {number} nFrames
 * @property {StripRow[]} rows
 * @property {ArrayLike<number>} disagree   per frame number of disagreements (0 = none)
 * @property {string} [disagreeLabel]       default 'differ'
 */
/** @typedef {{width?: number, now?: number, hover?: number}} StripOptions  width in CSS px (default: canvas parent width), now / hover = frame index or -1 */

/** @param {number} nRows @returns {number} canvas height in CSS px for the rows plus the disagreement row */
export function stripHeight(nRows) { return (nRows + 1) * (STRIP_ROW_H + STRIP_GAP) - STRIP_GAP + 2; }

/**
 * Frame index under a pointer x (CSS px from the left edge of the canvas), -1 outside the frame columns.
 * @param {number} x @param {number} width @param {number} nFrames @returns {number}
 */
export function stripFrameAt(x, width, nFrames) {
  if (nFrames <= 0 || width <= STRIP_LABEL_W) return -1;
  const i = Math.floor(((x - STRIP_LABEL_W) / (width - STRIP_LABEL_W)) * nFrames);
  return i >= 0 && i < nFrames ? i : -1;
}

/** @param {string | undefined} line @returns {number[]} */
function dash(line) { return line === 'dashed' ? [6, 3] : line === 'dotted' ? [1.5, 3] : line === 'dashdot' ? [6, 3, 1.5, 3] : []; }

/**
 * Text for the info line under the strips for one frame (hover or play head).
 * @param {StripData} data @param {number} i frame index @returns {string}
 */
export function stripInfo(data, i) {
  if (i < 0 || i >= data.nFrames) return '';
  const parts = data.rows.map((r) => (r.evaluated[i] ? `${r.name}: ${r.hit[i]} found, ${r.miss[i]} not detected, ${r.other && r.other[i] ? `${r.other[i]} wrong class, ` : ''}${r.fals[i]} false` : `${r.name}: not evaluated`));
  const d = data.disagree[i] | 0;
  parts.push(`${d} ${data.disagreeLabel || 'differ'}`);
  return `frame ${i} · ${parts.join(' · ')}`;
}

/**
 * Draw the strips into a canvas (sets its size and pixel ratio).
 * @param {HTMLCanvasElement} canvas @param {StripData} data @param {StripOptions} [opts]
 */
export function drawStrip(canvas, data, opts = {}) {
  const W = Math.max(120, Math.floor(opts.width || (canvas.parentElement ? canvas.parentElement.clientWidth : 0) || 360));
  const H = stripHeight(data.rows.length), dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(W * dpr);
  canvas.height = Math.round(H * dpr);
  canvas.style.width = `${W}px`;
  canvas.style.height = `${H}px`;
  const c = /** @type {CanvasRenderingContext2D} */ (canvas.getContext('2d'));
  const pal = palette(), n = data.nFrames;
  c.setTransform(dpr, 0, 0, dpr, 0, 0);
  c.clearRect(0, 0, W, H);
  if (n <= 0) return;
  const cw = (W - STRIP_LABEL_W) / n, x = (/** @type {number} */ i) => STRIP_LABEL_W + i * cw, pad = cw > 6 ? 1 : 0, bw = Math.max(1, cw - 2 * pad);
  c.font = '11px system-ui, "Segoe UI", sans-serif';
  c.textBaseline = 'middle';
  let y = 1;
  for (const r of data.rows) {
    c.strokeStyle = r.color;
    c.lineWidth = 2;
    c.setLineDash(dash(r.line));
    c.beginPath();
    c.moveTo(0, y + STRIP_ROW_H / 2);
    c.lineTo(14, y + STRIP_ROW_H / 2);
    c.stroke();
    c.setLineDash([]);
    c.fillStyle = pal.textDim;
    const no = r.no ? `${r.no} ` : '';
    c.fillText(no + clip(c, r.name, STRIP_LABEL_W - 20 - c.measureText(no).width, true), 18, y + STRIP_ROW_H / 2);
    for (let i = 0; i < n; i++) {
      if (!r.evaluated[i]) { c.fillStyle = withAlpha(pal.textDim, 0.35); c.fillRect(x(i), y + STRIP_ROW_H / 2 - 0.5, cw, 1); continue; }   // gap: not evaluated, never a miss
      const h = r.hit[i], m = r.miss[i], f = r.fals[i], o = r.other ? r.other[i] : 0, tot = h + m + o + f;
      if (!tot) { c.fillStyle = withAlpha(pal.grid, 0.9); c.fillRect(x(i) + pad, y + STRIP_ROW_H - 2, bw, 2); continue; }
      let yy = y + STRIP_ROW_H;
      for (const [v, col] of /** @type {[number, string][]} */ ([[h, pal.tp], [o, pal.memory], [m, pal.fn], [f, pal.fp]])) {
        if (!v) continue;
        const hh = Math.max(2, (v / tot) * STRIP_ROW_H);
        yy -= hh;
        c.fillStyle = col;
        c.fillRect(x(i) + pad, yy, bw, hh);
      }
    }
    y += STRIP_ROW_H + STRIP_GAP;
  }
  c.fillStyle = pal.textDim;
  c.fillText(data.disagreeLabel || 'differ', 0, y + STRIP_ROW_H / 2);
  let mx = 1;
  for (let i = 0; i < n; i++) if (data.disagree[i] > mx) mx = data.disagree[i];
  c.fillStyle = pal.accent;
  for (let i = 0; i < n; i++) {
    const d = data.disagree[i];
    if (!d) continue;
    const hh = Math.max(3, (d / mx) * STRIP_ROW_H);
    c.fillRect(x(i) + pad, y + STRIP_ROW_H - hh, bw, hh);
  }
  const now = opts.now ?? -1, hover = opts.hover ?? -1;
  if (now >= 0 && now < n) { c.strokeStyle = pal.select; c.lineWidth = 1.5; c.strokeRect(x(now) + 0.5, 0.75, Math.max(2, cw - 1), H - 1.5); }
  if (hover >= 0 && hover < n && hover !== now) { c.fillStyle = withAlpha(pal.hover, 0.08); c.fillRect(x(hover), 0, cw, H); }
}

/** @param {CanvasRenderingContext2D} c @param {string} s @param {number} w @param {boolean} [front] cut the front: the end is what differs @returns {string} text cut with an ellipsis to fit w px */
function clip(c, s, w, front = false) {
  if (c.measureText(s).width <= w) return s;
  let t = s;
  while (t.length > 1 && c.measureText(`${t}…`).width > w) t = front ? t.slice(1) : t.slice(0, -1);
  return front ? `…${t}` : `${t}…`;
}

/**
 * Wire click = seek and hover on a strip canvas. The caller keeps the data; `getData` is read on every event.
 * @param {HTMLCanvasElement} canvas @param {() => StripData | null} getData
 * @param {{seek: (frame: number) => void, hover?: (frame: number) => void}} cb
 * @returns {() => void} detach
 */
export function attachStripEvents(canvas, getData, cb) {
  /** @param {MouseEvent} e */
  const at = (e) => { const d = getData(), r = canvas.getBoundingClientRect(); return d ? stripFrameAt(e.clientX - r.left, r.width, d.nFrames) : -1; };
  const click = (/** @type {MouseEvent} */ e) => { const i = at(e); if (i >= 0) cb.seek(i); };
  const move = (/** @type {MouseEvent} */ e) => { if (cb.hover) cb.hover(at(e)); };
  const leave = () => { if (cb.hover) cb.hover(-1); };
  canvas.addEventListener('click', click);
  canvas.addEventListener('mousemove', move);
  canvas.addEventListener('mouseleave', leave);
  return () => { canvas.removeEventListener('click', click); canvas.removeEventListener('mousemove', move); canvas.removeEventListener('mouseleave', leave); };
}
