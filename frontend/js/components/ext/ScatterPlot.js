// @ts-check
/**
 * 2D scatter of two point fields from the player's stats/scatter route: binned density (log colour) under a point
 * subsample coloured by group, plus reference curves (e.g. the static-world Doppler curve). Hover shows values,
 * click reports the point (index + frame) to the caller.
 */
import { h, rafCoalesce } from '../../core/util.js';
import { keepDrawn } from '../../core/redraw.js';
import { palette, rampColor } from '../../core/colors.js';
import { categoryRGB, legendTicks } from '../../tabs/ext/player_logic.js';

/**
 * @typedef {Object} ScatterData
 * @property {number[]} x_edges @property {number[]} y_edges @property {number[]} counts @property {number} nx @property {number} ny
 * @property {Array<[number, number, string | null, number, number]>} points  x, y, group, i, frame
 * @property {Record<string, number>} [groups]
 * @property {Array<{name: string, points: number[][]}>} [curves]
 * @property {string} x @property {string} y @property {string} [x_unit] @property {string} [y_unit] @property {number} n
 */

export class ScatterPlot {
  /**
   * @param {HTMLElement} parent
   * @param {{height?: number, onPick?: (p: {i: number, frame: number, group: string | null}) => void}} [opts]
   */
  constructor(parent, opts = {}) {
    this.opts = opts;
    this.canvas = /** @type {HTMLCanvasElement} */ (h('canvas', { class: 'chart-canvas', role: 'img', 'aria-label': 'scatter plot' }));
    this.tip = h('div', { class: 'canvas-tip', hidden: true });
    this.legend = h('div', { class: 'chart-legend' });
    this.box = h('div', { class: 'chart', style: `height:${opts.height ?? 260}px` }, this.canvas, this.tip);
    this.root = h('div', { class: 'chart-wrap' }, this.box, this.legend);
    parent.appendChild(this.root);
    const ctx = this.canvas.getContext('2d');
    if (!ctx) throw new Error('Canvas 2D not available');
    this.ctx = ctx;
    /** @type {ScatterData | null} */
    this.data = null;
    /** @type {Map<string, string>} */
    this.groupColors = new Map();
    /** @type {(g: string) => string} */
    this.groupLabel = (g) => g;
    /** @type {Array<{x: number, y: number, p: any}>} */
    this.hits = [];
    this.W = 0;
    this.H = 0;
    this.requestDraw = rafCoalesce(() => this.draw());
    this.ro = new ResizeObserver(() => this.requestDraw());
    this.ro.observe(this.box);
    this._undraw = keepDrawn(this.canvas, () => this.requestDraw());
    this.canvas.addEventListener('mousemove', (e) => this._hover(e));
    this.canvas.addEventListener('mouseleave', () => { this.tip.hidden = true; });
    this.canvas.addEventListener('click', (e) => {
      const p = this._nearest(e);
      if (p && this.opts.onPick) this.opts.onPick({ i: p[3], frame: p[4], group: p[2] });
    });
  }

  /** @param {ScatterData | null} d @param {(g: string) => string} [label] */
  setData(d, label) {
    this.data = d;
    if (label) this.groupLabel = label;
    this.groupColors = new Map();
    const names = d && d.groups ? Object.keys(d.groups).sort() : [];
    names.forEach((g, k) => {
      const [r, gg, b] = /outside|no GT|NaN/.test(g) ? [140, 140, 140] : categoryRGB(k);
      this.groupColors.set(g, `rgb(${r},${gg},${b})`);
    });
    this.legend.textContent = '';
    for (const g of names) {
      this.legend.append(h('span', { class: 'legend-item' }, h('span', { class: 'legend-swatch', style: `background:${this.groupColors.get(g)}` }), `${this.groupLabel(g)} (${d && d.groups ? d.groups[g] : 0})`));
    }
    for (const c of (d && d.curves) || []) {
      this.legend.append(h('span', { class: 'legend-item' }, h('span', { class: 'legend-swatch', style: 'background:transparent;border-color:#ffd166' }), c.name));
    }
    this.requestDraw();
  }

  destroy() {
    this.ro.disconnect();
    this._undraw();
    this.root.remove();
  }

  _layout() {
    const left = 46, right = 8, top = 8, bottom = 30;
    return { left, top, pw: Math.max(10, this.W - left - right), ph: Math.max(10, this.H - top - bottom) };
  }

  /** @param {MouseEvent} e */
  _nearest(e) {
    const r = this.canvas.getBoundingClientRect();
    const x = e.clientX - r.left, y = e.clientY - r.top;
    let best = null, bd = 36;
    for (const q of this.hits) {
      const d = (q.x - x) ** 2 + (q.y - y) ** 2;
      if (d < bd) { bd = d; best = q.p; }
    }
    return best;
  }

  /** @param {MouseEvent} e */
  _hover(e) {
    const p = this._nearest(e);
    const d = this.data;
    if (!p || !d) { this.tip.hidden = true; return; }
    this.tip.textContent = `${d.x} ${(+p[0]).toFixed(2)} · ${d.y} ${(+p[1]).toFixed(2)}${p[2] !== null ? ' · ' + this.groupLabel(p[2]) : ''} · point ${p[3]} (frame ${p[4]}) · click to inspect`;
    this.tip.hidden = false;
    const r = this.canvas.getBoundingClientRect();
    const x = e.clientX - r.left, y = e.clientY - r.top;
    this.tip.style.transform = `translate(${Math.max(0, x + 220 > this.W ? x - 230 : x + 12)}px, ${Math.max(0, y - 26)}px)`;
  }

  draw() {
    const rect = this.box.getBoundingClientRect();
    this.W = Math.max(10, Math.floor(rect.width));
    this.H = Math.max(10, Math.floor(rect.height));
    const dpr = window.devicePixelRatio || 1;
    this.canvas.width = Math.round(this.W * dpr);
    this.canvas.height = Math.round(this.H * dpr);
    this.canvas.style.width = this.W + 'px';
    this.canvas.style.height = this.H + 'px';
    const ctx = this.ctx;
    const pal = palette();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, this.W, this.H);
    this.hits = [];
    const d = this.data;
    if (!d) return;
    const { left, top, pw, ph } = this._layout();
    const x0 = d.x_edges[0], x1 = d.x_edges[d.x_edges.length - 1];
    const y0 = d.y_edges[0], y1 = d.y_edges[d.y_edges.length - 1];
    const X = (/** @type {number} */ v) => left + ((v - x0) / (x1 - x0 || 1)) * pw;
    const Y = (/** @type {number} */ v) => top + ph - ((v - y0) / (y1 - y0 || 1)) * ph;
    // density
    let mx = 0;
    for (const c of d.counts) mx = Math.max(mx, c);
    const cw = pw / d.nx, ch = ph / d.ny;
    for (let b = 0; b < d.ny; b++) {
      for (let a = 0; a < d.nx; a++) {
        const c = d.counts[b * d.nx + a];
        if (!c) continue;
        ctx.fillStyle = rampColor(Math.log1p(c) / Math.log1p(mx || 1), 0.55);
        ctx.fillRect(left + a * cw, top + ph - (b + 1) * ch, Math.ceil(cw), Math.ceil(ch));
      }
    }
    // axes
    ctx.strokeStyle = pal.grid;
    ctx.fillStyle = pal.textDim;
    ctx.font = '10px var(--font-mono, monospace)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.textAlign = 'center';
    for (const t of legendTicks(x0, x1, 7)) {
      const xx = Math.round(X(t)) + 0.5;
      ctx.moveTo(xx, top); ctx.lineTo(xx, top + ph);
      ctx.fillText(String(t), xx, top + ph + 12);
    }
    ctx.textAlign = 'right';
    for (const t of legendTicks(y0, y1, 6)) {
      const yy = Math.round(Y(t)) + 0.5;
      ctx.moveTo(left, yy); ctx.lineTo(left + pw, yy);
      ctx.fillText(String(t), left - 4, yy + 3);
    }
    ctx.stroke();
    ctx.textAlign = 'center';
    ctx.fillText(`${d.x}${d.x_unit ? ' [' + d.x_unit + ']' : ''}`, left + pw / 2, this.H - 3);
    ctx.save();
    ctx.translate(10, top + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(`${d.y}${d.y_unit ? ' [' + d.y_unit + ']' : ''}`, 0, 0);
    ctx.restore();
    // points
    for (const p of d.points) {
      const xx = X(p[0]), yy = Y(p[1]);
      ctx.fillStyle = p[2] !== null ? this.groupColors.get(p[2]) || pal.text : pal.text;
      ctx.fillRect(xx - 1.5, yy - 1.5, 3, 3);
      this.hits.push({ x: xx, y: yy, p });
    }
    // curves
    ctx.lineWidth = 1.5;
    ctx.setLineDash([5, 3]);
    (d.curves || []).forEach((c, k) => {
      ctx.strokeStyle = k === 0 ? pal.select : pal.warn;
      ctx.beginPath();
      let pen = false;
      for (const [cx, cy] of c.points) {
        if (cx < x0 || cx > x1) { pen = false; continue; }
        const xx = X(cx), yy = Y(Math.max(y0, Math.min(y1, cy)));
        if (!pen) ctx.moveTo(xx, yy); else ctx.lineTo(xx, yy);
        pen = true;
      }
      ctx.stroke();
    });
    ctx.setLineDash([]);
    ctx.fillStyle = pal.textDim;
    ctx.textAlign = 'right';
    ctx.fillText(`n = ${d.n}`, left + pw - 2, top + 10);
  }
}
