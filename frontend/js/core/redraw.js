// @ts-check
/**
 * Views that draw on a canvas are drawn again when the browser has thrown their picture away. It does so when the graphics driver or its own graphics
 * process starts again, and a hidden page can lose its canvases too: the canvas is then empty until somebody draws, which for a view that only follows
 * changes can be never.
 *
 *   keepDrawn(canvas, draw)   draw() is called after such a loss; returns the function that ends it (call it when the view goes)
 *   redrawViews()             draw all of them now (main.js calls it when WebGL is back)
 */
import { rafCoalesce } from './util.js';

/** @type {Map<HTMLCanvasElement, () => void>} */
const views = new Map();

/** One loss hits every canvas, and not each of them is told: one that comes back is the sign for all. */
export const redrawViews = rafCoalesce(() => {
  for (const draw of [...views.values()]) {
    try { draw(); } catch (err) { console.error('a view could not be drawn again', err); }        // one broken view must not leave the others empty
  }
}, (/** @type {() => void} */ cb) => setTimeout(cb, 50));                                          // not an animation frame: after a loss those can take long, and the views wait for theirs anyway

/** @param {HTMLCanvasElement} canvas @param {() => void} draw @returns {() => void} */
export function keepDrawn(canvas, draw) {
  views.set(canvas, draw);
  canvas.addEventListener('contextrestored', redrawViews);
  return () => { views.delete(canvas); canvas.removeEventListener('contextrestored', redrawViews); };
}

if (typeof document !== 'undefined') document.addEventListener('visibilitychange', () => { if (!document.hidden) redrawViews(); });
