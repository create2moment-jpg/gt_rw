// @ts-check
/**
 * Bird's-eye-view canvas: ego frame with x forward (screen up) and y left (screen left).
 * Zoom (wheel, +/-), pan (drag), fit (double-click or 0), hit-testing via a spatial grid,
 * hover tooltips, rotated boxes / points / polylines / text. Only visible items are drawn and
 * redraws are coalesced to one per animation frame.
 */
import { h, rafCoalesce, clamp } from '../core/util.js';
import { keepDrawn } from '../core/redraw.js';
import { boxCornersBev, pointInBox } from '../core/geometry.js';
import { palette, withAlpha } from '../core/colors.js';
import { drawEgoBev, egoOptions, onEgoOptions } from './egoModel.js';
import { Tags } from './ext/boxDraw.js';

/**
 * @typedef {Object} BevBox
 * @property {'box'} kind
 * @property {ArrayLike<number>} center
 * @property {ArrayLike<number>} size
 * @property {number} yaw
 * @property {string} [stroke]
 * @property {string} [fill]
 * @property {number} [width]
 * @property {number[]} [dash]
 * @property {boolean} [heading]
 * @property {string} [label]
 * @property {boolean} [selected]
 * @property {number} [alpha]
 * @property {any} [pick]      payload passed to onPick/tooltip; omit to make the item non-pickable
 * @property {number} [priority] higher wins when several items are under the cursor
 * @property {boolean} [halo]   selected: keep the own colour and put a light halo around it (default: the selection colour)
 * @property {string} [tag]     short text on a plate above the box, drawn over everything
 * @property {boolean} [top]    draw above the overlay (the points)
 */
/**
 * @typedef {Object} BevArea
 * @property {'area'} kind closed ground area, e.g. a band
 * @property {Array<ArrayLike<number>>} points
 * @property {string} fill
 */
/**
 * @typedef {Object} BevPoint
 * @property {'point'} kind
 * @property {number} x
 * @property {number} y
 * @property {number} [r]       radius in pixels
 * @property {string} [fill]
 * @property {string} [stroke]
 * @property {'circle' | 'square' | 'diamond' | 'cross' | 'ring' | 'triangle'} [shape]
 * @property {boolean} [selected]
 * @property {string} [label]
 * @property {number} [alpha]
 * @property {any} [pick]
 * @property {number} [priority]
 */
/**
 * @typedef {Object} BevLine
 * @property {'line'} kind
 * @property {Array<ArrayLike<number>>} points
 * @property {string} [stroke]
 * @property {number} [width]
 * @property {number[]} [dash]
 * @property {number} [alpha]
 * @property {boolean} [arrow]
 * @property {boolean} [top]    draw above the overlay (the points)
 */
/**
 * @typedef {Object} BevText
 * @property {'text'} kind
 * @property {number} x
 * @property {number} y
 * @property {string} text
 * @property {string} [color]
 * @property {CanvasTextAlign} [align]
 * @property {boolean} [top]    draw above the overlay (the points)
 * @property {boolean} [reserve]    the box tags keep clear of this text
 * @property {number} [minScale]  drawn only when the view shows at least this many pixels per metre (a label that needs room)
 */
/** @typedef {BevBox | BevPoint | BevLine | BevText | BevArea} BevItem */
/** @typedef {{cx: number, cy: number, scale: number}} BevView */
/**
 * @typedef {Object} BevOptions
 * @property {{x: number[], y: number[]}} [range]
 * @property {(pick: any, ev: MouseEvent) => void} [onPick]
 * @property {(pick: any | null) => void} [onHover]
 * @property {(view: BevView) => void} [onViewChange]
 * @property {(pick: any) => string | null} [tooltip]
 * @property {(ctx: CanvasRenderingContext2D, bev: BevCanvas) => void} [underlay]
 * @property {(ctx: CanvasRenderingContext2D, bev: BevCanvas) => void} [overlay]
 * @property {(ctx: CanvasRenderingContext2D, bev: BevCanvas) => void} [decorate]  draws over the boxes
 * @property {boolean} [rings]
 * @property {boolean} [ego] draw the ego vehicle (default: same as rings)
 * @property {string} [ariaLabel]
 */

const CELL = 4;

export class BevCanvas {
  /**
   * @param {HTMLElement} parent
   * @param {BevOptions} [opts]
   */
  constructor(parent, opts = {}) {
    this.opts = opts;
    this.range = opts.range || { x: [-96, 192], y: [-48, 48] };
    this.canvas = /** @type {HTMLCanvasElement} */ (h('canvas', { class: 'bev-canvas', tabindex: '0', role: 'img', 'aria-label': opts.ariaLabel || 'Bird’s-eye view' }));
    this.tip = h('div', { class: 'canvas-tip', hidden: true });
    this.hud = h('div', { class: 'bev-hud' });
    this.root = h('div', { class: 'bev' }, this.canvas, this.tip, this.hud);
    parent.appendChild(this.root);
    const ctx = this.canvas.getContext('2d');
    if (!ctx) throw new Error('Canvas 2D not available');
    this.ctx = ctx;
    /** @type {BevView} */
    this.view = { cx: 0, cy: 0, scale: 3 };
    this.width = 0;
    this.height = 0;
    this.dpr = 1;
    this.fitted = false;
    /** @type {BevItem[]} */
    this.items = [];
    /** @type {Map<string, number[]>} */
    this.grid = new Map();
    /** @type {any} */
    this.hoverPick = null;
    this.requestDraw = rafCoalesce(() => this.draw());
    /** @type {number | undefined} */
    this._hintTimer = undefined;
    this._unEgo = onEgoOptions(() => this.requestDraw());
    this._bindEvents();
    this.ro = new ResizeObserver(() => this._resize());
    this.ro.observe(this.root);
    this._undraw = keepDrawn(this.canvas, () => this.requestDraw());
    this._resize();
  }

  // ---- coordinate transforms ----
  /** @param {number} x @param {number} y @returns {[number, number]} */
  w2s(x, y) {
    return [this.width / 2 - (y - this.view.cy) * this.view.scale, this.height / 2 - (x - this.view.cx) * this.view.scale];
  }
  /** @param {number} sx @param {number} sy @returns {[number, number]} world [x, y] */
  s2w(sx, sy) {
    return [this.view.cx - (sy - this.height / 2) / this.view.scale, this.view.cy - (sx - this.width / 2) / this.view.scale];
  }
  /** Visible world bounds. */
  bounds() {
    const [x0, y0] = this.s2w(this.width, this.height);
    const [x1, y1] = this.s2w(0, 0);
    return { xmin: Math.min(x0, x1), xmax: Math.max(x0, x1), ymin: Math.min(y0, y1), ymax: Math.max(y0, y1) };
  }

  // ---- public API ----
  /** @param {BevItem[]} items */
  setItems(items) {
    this.items = items;
    this._buildGrid();
    this.requestDraw();
  }

  /** @param {Partial<BevView>} v @param {{silent?: boolean}} [o] */
  setView(v, o = {}) {
    this.view = { ...this.view, ...v };
    this.view.scale = clamp(this.view.scale, 0.2, 200);
    this.fitted = true;
    this.requestDraw();
    if (!o.silent && this.opts.onViewChange) this.opts.onViewChange({ ...this.view });
  }

  getView() {
    return { ...this.view };
  }

  /** Fit the BEV range (or a custom one). @param {{x: number[], y: number[]}} [r] @param {{silent?: boolean}} [o] */
  fit(r, o = {}) {
    const rr = r || this.range;
    if (!this.width || !this.height) return;
    const sx = this.width / (rr.y[1] - rr.y[0]);
    const sy = this.height / (rr.x[1] - rr.x[0]);
    this.setView({ cx: (rr.x[0] + rr.x[1]) / 2, cy: (rr.y[0] + rr.y[1]) / 2, scale: Math.min(sx, sy) * 0.96 }, o);
  }

  /** @param {number} x @param {number} y @param {number} [scale] */
  centerOn(x, y, scale) {
    this.setView({ cx: x, cy: y, scale: scale ?? this.view.scale });
  }

  /** @param {string} text */
  setHud(text) {
    this.hud.textContent = text;
  }

  toDataURL() {
    return this.canvas.toDataURL('image/png');
  }

  destroy() {
    this.ro.disconnect();
    this._undraw();
    this._unEgo();
    if (this._onWinMove) window.removeEventListener('mousemove', this._onWinMove);
    if (this._onWinUp) window.removeEventListener('mouseup', this._onWinUp);
    this.root.remove();
  }

  // ---- internals ----
  _resize() {
    const r = this.root.getBoundingClientRect();
    const w = Math.max(10, Math.floor(r.width));
    const hgt = Math.max(10, Math.floor(r.height));
    const dpr = window.devicePixelRatio || 1;
    if (w === this.width && hgt === this.height && dpr === this.dpr) return;
    this.width = w;
    this.height = hgt;
    this.dpr = dpr;
    this.canvas.width = Math.round(w * dpr);
    this.canvas.height = Math.round(hgt * dpr);
    this.canvas.style.width = w + 'px';
    this.canvas.style.height = hgt + 'px';
    if (!this.fitted) this.fit(undefined, { silent: true });
    this.requestDraw();
  }

  _buildGrid() {
    this.grid = new Map();
    for (let i = 0; i < this.items.length; i++) {
      const it = this.items[i];
      if (!('pick' in it) || it.pick === undefined) continue;
      let x, y, r;
      if (it.kind === 'box') {
        x = it.center[0]; y = it.center[1]; r = Math.hypot(it.size[0], it.size[1]) / 2;
      } else if (it.kind === 'point') {
        x = it.x; y = it.y; r = 0;
      } else continue;
      const i0 = Math.floor((x - r) / CELL), i1 = Math.floor((x + r) / CELL);
      const j0 = Math.floor((y - r) / CELL), j1 = Math.floor((y + r) / CELL);
      for (let a = i0; a <= i1; a++) {
        for (let b = j0; b <= j1; b++) {
          const k = a + ',' + b;
          const arr = this.grid.get(k);
          if (arr) arr.push(i);
          else this.grid.set(k, [i]);
        }
      }
    }
  }

  /**
   * Item under a screen position.
   * @param {number} sx @param {number} sy
   * @returns {BevItem | null}
   */
  hitTest(sx, sy) {
    const [x, y] = this.s2w(sx, sy);
    const pad = 10 / this.view.scale;
    const i0 = Math.floor((x - pad) / CELL), i1 = Math.floor((x + pad) / CELL);
    const j0 = Math.floor((y - pad) / CELL), j1 = Math.floor((y + pad) / CELL);
    /** @type {Set<number>} */
    const seen = new Set();
    let best = -1;
    let bestScore = -Infinity;
    for (let a = i0; a <= i1; a++) {
      for (let b = j0; b <= j1; b++) {
        const arr = this.grid.get(a + ',' + b);
        if (!arr) continue;
        for (const idx of arr) {
          if (seen.has(idx)) continue;
          seen.add(idx);
          const it = this.items[idx];
          let hit = false;
          let closeness = 0;
          if (it.kind === 'box') {
            const sz = [it.size[0] + 4 / this.view.scale, it.size[1] + 4 / this.view.scale];
            hit = pointInBox(x, y, it.center, sz, it.yaw);
            closeness = -Math.hypot(x - it.center[0], y - it.center[1]) * this.view.scale * 0.2;
          } else if (it.kind === 'point') {
            const dpx = Math.hypot(x - it.x, y - it.y) * this.view.scale;
            hit = dpx <= (it.r ?? 3) + 4;
            closeness = -dpx;
          }
          if (!hit) continue;
          const score = (it.kind === 'box' || it.kind === 'point' ? it.priority ?? 0 : 0) * 1000 + closeness + idx * 1e-6;
          if (score > bestScore) {
            bestScore = score;
            best = idx;
          }
        }
      }
    }
    return best >= 0 ? this.items[best] : null;
  }

  /**
   * Show a short transient hint in the canvas tooltip area.
   * @param {string} text
   */
  _flashHint(text) {
    this.tip.textContent = text;
    this.tip.style.left = '8px';
    this.tip.style.top = '8px';
    this.tip.hidden = false;
    window.clearTimeout(this._hintTimer);
    this._hintTimer = window.setTimeout(() => { this.tip.hidden = true; }, 1200);
  }

  _bindEvents() {
    const c = this.canvas;
    /** @type {{x: number, y: number, view: BevView, moved: boolean} | null} */
    let drag = null;
    c.addEventListener('mousedown', (e) => {
      if (e.button !== 0) return;
      drag = { x: e.clientX, y: e.clientY, view: { ...this.view }, moved: false };
      e.preventDefault();
      c.focus({ preventScroll: true });
    });
    /** @param {MouseEvent} e */
    this._onWinMove = (e) => {
      if (!drag) return;
      const dx = e.clientX - drag.x;
      const dy = e.clientY - drag.y;
      if (!drag.moved && Math.hypot(dx, dy) < 3) return;
      drag.moved = true;
      this.root.classList.add('is-panning');
      // screen dx -> world -y, screen dy -> world -x
      this.setView({ cx: drag.view.cx + dy / this.view.scale, cy: drag.view.cy + dx / this.view.scale });
    };
    /** @param {MouseEvent} e */
    this._onWinUp = (e) => {
      if (!drag) return;
      const wasMoved = drag.moved;
      drag = null;
      this.root.classList.remove('is-panning');
      if (!wasMoved && e.target === c) {
        const r = c.getBoundingClientRect();
        const it = this.hitTest(e.clientX - r.left, e.clientY - r.top);
        if (this.opts.onPick) this.opts.onPick(it && 'pick' in it ? it.pick : null, e);
      }
    };
    window.addEventListener('mousemove', this._onWinMove);
    window.addEventListener('mouseup', this._onWinUp);
    const hover = rafCoalesce(() => {
      if (!this._lastMouse) return;
      const { x, y } = this._lastMouse;
      const it = this.hitTest(x, y);
      const pick = it && 'pick' in it ? it.pick : null;
      if (pick !== this.hoverPick) {
        this.hoverPick = pick;
        if (this.opts.onHover) this.opts.onHover(pick);
        c.style.cursor = pick ? 'pointer' : '';
      }
      const text = pick && this.opts.tooltip ? this.opts.tooltip(pick) : null;
      if (text) {
        this.tip.textContent = text;
        this.tip.hidden = false;
        const tw = this.tip.offsetWidth;
        const left = x + 14 + tw > this.width ? x - tw - 10 : x + 14;
        this.tip.style.transform = `translate(${Math.max(0, left)}px, ${Math.max(0, y + 12)}px)`;
      } else this.tip.hidden = true;
    });
    /** @type {{x: number, y: number} | null} */
    this._lastMouse = null;
    c.addEventListener('mousemove', (e) => {
      const r = c.getBoundingClientRect();
      this._lastMouse = { x: e.clientX - r.left, y: e.clientY - r.top };
      if (!drag || !drag.moved) hover();
    });
    c.addEventListener('mouseleave', () => {
      this._lastMouse = null;
      this.tip.hidden = true;
      if (this.hoverPick !== null) {
        this.hoverPick = null;
        if (this.opts.onHover) this.opts.onHover(null);
      }
    });
    c.addEventListener('wheel', (e) => {
      // Do not trap page scrolling: zoom only when the canvas is focused (any click focuses it),
      // with Ctrl/Cmd held, or when the owner opts into always-zoom (opts.wheelZoom === 'always').
      const zoomIntended = this.opts.wheelZoom === 'always' || e.ctrlKey || e.metaKey || document.activeElement === c;
      if (!zoomIntended) {
        this._flashHint('Click the view or hold Ctrl to zoom with the wheel');
        return;
      }
      e.preventDefault();
      const r = c.getBoundingClientRect();
      const sx = e.clientX - r.left;
      const sy = e.clientY - r.top;
      const [wx, wy] = this.s2w(sx, sy);
      const factor = Math.pow(1.0015, -e.deltaY * (e.deltaMode === 1 ? 30 : 1));
      const scale = clamp(this.view.scale * factor, 0.2, 200);
      // keep the world point under the cursor fixed
      const cx = wx + (sy - this.height / 2) / scale;
      const cy = wy + (sx - this.width / 2) / scale;
      this.setView({ cx, cy, scale });
    }, { passive: false });
    c.addEventListener('dblclick', () => this.fit());
    c.addEventListener('keydown', (e) => {
      if (e.key === '+' || e.key === '=') { this.setView({ scale: this.view.scale * 1.25 }); e.preventDefault(); e.stopPropagation(); }
      else if (e.key === '-' || e.key === '_') { this.setView({ scale: this.view.scale / 1.25 }); e.preventDefault(); e.stopPropagation(); }
      else if (e.key === '0') { this.fit(); e.preventDefault(); e.stopPropagation(); }
    });
  }

  draw() {
    const ctx = this.ctx;
    const pal = palette();
    const W = this.width;
    const H = this.height;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.fillStyle = pal.bg;
    ctx.fillRect(0, 0, W, H);
    if (this.opts.underlay) {
      ctx.save();
      this.opts.underlay(ctx, this);
      ctx.restore();
    }
    this._drawGrid(ctx, pal);
    this._drawItems(ctx, pal, false);
    if (this.opts.overlay) {
      ctx.save();
      this.opts.overlay(ctx, this);
      ctx.restore();
    }
    this._drawItems(ctx, pal, true);
    if (this.opts.decorate) {
      ctx.save();
      this.opts.decorate(ctx, this);
      ctx.restore();
    }
    const tags = new Tags(ctx, W, H);
    for (const it of this.items) {
      if (it.kind !== 'text' || !it.reserve) continue;
      const [sx, sy] = this.w2s(it.x, it.y);
      ctx.save();
      ctx.font = '11px var(--font-mono, monospace)';
      const w = Math.ceil(ctx.measureText(it.text).width);
      ctx.restore();
      tags.used.push({ x: it.align === 'right' ? sx - w : it.align === 'center' ? sx - w / 2 : sx, y: sy - 11, w, h: 14 });
    }
    for (const it of this.items) {
      if (it.kind !== 'box' || !it.tag) continue;
      const ys = boxCornersBev(it.center, it.size, it.yaw).map(([x, y]) => this.w2s(x, y));
      const [cx] = this.w2s(it.center[0], it.center[1]);
      if (cx > -40 && cx < W + 40) tags.draw(cx, Math.min(...ys.map((p) => p[1])) - 5, it.tag, it.stroke || pal.text);
    }
  }

  /** @param {CanvasRenderingContext2D} ctx @param {import('../core/colors.js').Palette} pal @param {boolean} top the items above the overlay, else the others */
  _drawItems(ctx, pal, top) {
    const W = this.width, H = this.height;
    const b = this.bounds();
    const margin = 2;
    for (const it of this.items) {
      if (!!(/** @type {any} */ (it).top) !== top) continue;
      if (it.kind === 'box') {
        const r = Math.hypot(it.size[0], it.size[1]) / 2 + margin;
        if (it.center[0] + r < b.xmin || it.center[0] - r > b.xmax || it.center[1] + r < b.ymin || it.center[1] - r > b.ymax) continue;
        this._drawBox(ctx, it, pal);
      } else if (it.kind === 'point') {
        if (it.x < b.xmin - margin || it.x > b.xmax + margin || it.y < b.ymin - margin || it.y > b.ymax + margin) continue;
        this._drawPoint(ctx, it, pal);
      } else if (it.kind === 'line') {
        this._drawLine(ctx, it, pal);
      } else if (it.kind === 'text') {
        if (it.minScale && this.view.scale < it.minScale) continue;
        const [sx, sy] = this.w2s(it.x, it.y);
        if (sx < -50 || sx > W + 50 || sy < -20 || sy > H + 20) continue;
        ctx.fillStyle = it.color || pal.text;
        ctx.font = '11px var(--font-mono, monospace)';
        ctx.textAlign = it.align || 'left';
        ctx.fillText(it.text, sx, sy);
      } else if (it.kind === 'area') {
        ctx.fillStyle = it.fill;
        ctx.beginPath();
        it.points.forEach((p, i) => { const [sx, sy] = this.w2s(p[0], p[1]); if (i) ctx.lineTo(sx, sy); else ctx.moveTo(sx, sy); });
        ctx.closePath();
        ctx.fill();
      }
    }
  }

  /** @param {CanvasRenderingContext2D} ctx @param {import('../core/colors.js').Palette} pal */
  _drawGrid(ctx, pal) {
    const b = this.bounds();
    const steps = [1, 2, 5, 10, 20, 50, 100];
    const step = steps.find((s) => s * this.view.scale >= 40) || 200;
    ctx.lineWidth = 1;
    ctx.strokeStyle = pal.grid;
    ctx.beginPath();
    for (let x = Math.ceil(b.xmin / step) * step; x <= b.xmax; x += step) {
      const [, sy] = this.w2s(x, 0);
      ctx.moveTo(0, Math.round(sy) + 0.5);
      ctx.lineTo(this.width, Math.round(sy) + 0.5);
    }
    for (let y = Math.ceil(b.ymin / step) * step; y <= b.ymax; y += step) {
      const [sx] = this.w2s(0, y);
      ctx.moveTo(Math.round(sx) + 0.5, 0);
      ctx.lineTo(Math.round(sx) + 0.5, this.height);
    }
    ctx.stroke();
    // axis labels
    ctx.fillStyle = pal.textDim;
    ctx.font = '10px var(--font-mono, monospace)';
    ctx.textAlign = 'left';
    for (let x = Math.ceil(b.xmin / step) * step; x <= b.xmax; x += step) {
      const [, sy] = this.w2s(x, 0);
      ctx.fillText(`x ${x}`, 4, sy - 2);
    }
    // range rectangle
    const r = this.range;
    const [ax, ay] = this.w2s(r.x[1], r.y[1]);
    const [bx, by] = this.w2s(r.x[0], r.y[0]);
    ctx.strokeStyle = pal.gridStrong;
    ctx.setLineDash([4, 4]);
    ctx.strokeRect(ax, ay, bx - ax, by - ay);
    ctx.setLineDash([]);
    if (this.opts.rings !== false) {
      const [ex, ey] = this.w2s(0, 0);
      ctx.strokeStyle = pal.gridStrong;
      ctx.globalAlpha = 0.6;
      for (const rad of [25, 50, 100, 150]) {
        ctx.beginPath();
        ctx.arc(ex, ey, rad * this.view.scale, 0, Math.PI * 2);
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
    }
    if (this.opts.ego ?? this.opts.rings !== false) {
      // ego vehicle (egoModel.js); x up the screen
      drawEgoBev(ctx, (x, y) => this.w2s(x, y), this.view.scale, pal, egoOptions());
    }
  }

  /** @param {CanvasRenderingContext2D} ctx @param {BevBox} it @param {import('../core/colors.js').Palette} pal */
  _drawBox(ctx, it, pal) {
    const corners = boxCornersBev(it.center, it.size, it.yaw).map(([x, y]) => this.w2s(x, y));
    ctx.globalAlpha = it.alpha ?? 1;
    ctx.beginPath();
    ctx.moveTo(corners[0][0], corners[0][1]);
    for (let i = 1; i < 4; i++) ctx.lineTo(corners[i][0], corners[i][1]);
    ctx.closePath();
    if (it.fill) {
      ctx.fillStyle = it.fill;
      ctx.fill();
    }
    if (it.selected) {
      ctx.lineWidth = (it.width ?? 1.5) + 4;
      ctx.strokeStyle = it.halo ? withAlpha(pal.hover, 0.9) : withAlpha(pal.select, 0.45);
      ctx.setLineDash([]);
      ctx.stroke();
      if (it.halo) {               // a gap between the halo and the coloured line keeps the dash readable
        ctx.lineWidth = (it.width ?? 1.5) + 2;
        ctx.strokeStyle = pal.bg;
        ctx.stroke();
      }
    }
    ctx.lineWidth = it.selected ? (it.width ?? 1.5) + 1 : it.width ?? 1.5;
    ctx.strokeStyle = it.selected && !it.halo ? pal.select : it.stroke || pal.text;
    ctx.setLineDash(it.dash || []);
    ctx.stroke();
    ctx.setLineDash([]);
    if (it.heading !== false) {
      const [cx, cy] = this.w2s(it.center[0], it.center[1]);
      const fx = (corners[0][0] + corners[3][0]) / 2;
      const fy = (corners[0][1] + corners[3][1]) / 2;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(fx, fy);
      ctx.stroke();
    }
    if (it.label && this.view.scale > 4) {
      const [cx, cy] = this.w2s(it.center[0], it.center[1]);
      ctx.fillStyle = it.selected ? pal.select : it.stroke || pal.text;
      ctx.font = '10px var(--font-mono, monospace)';
      ctx.textAlign = 'left';
      ctx.fillText(it.label, cx + 6, cy - 6);
    }
    ctx.globalAlpha = 1;
  }

  /** @param {CanvasRenderingContext2D} ctx @param {BevPoint} it @param {import('../core/colors.js').Palette} pal */
  _drawPoint(ctx, it, pal) {
    const [sx, sy] = this.w2s(it.x, it.y);
    const r = it.r ?? 3;
    ctx.globalAlpha = it.alpha ?? 1;
    ctx.beginPath();
    switch (it.shape) {
      case 'square':
        ctx.rect(sx - r, sy - r, r * 2, r * 2);
        break;
      case 'diamond':
        ctx.moveTo(sx, sy - r); ctx.lineTo(sx + r, sy); ctx.lineTo(sx, sy + r); ctx.lineTo(sx - r, sy); ctx.closePath();
        break;
      case 'triangle':
        ctx.moveTo(sx, sy - r); ctx.lineTo(sx + r, sy + r * 0.8); ctx.lineTo(sx - r, sy + r * 0.8); ctx.closePath();
        break;
      case 'cross':
        ctx.moveTo(sx - r, sy - r); ctx.lineTo(sx + r, sy + r); ctx.moveTo(sx + r, sy - r); ctx.lineTo(sx - r, sy + r);
        break;
      default:
        ctx.arc(sx, sy, r, 0, Math.PI * 2);
    }
    if (it.shape === 'cross' || it.shape === 'ring') {
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = it.stroke || it.fill || pal.text;
      ctx.stroke();
    } else {
      if (it.fill) {
        ctx.fillStyle = it.fill;
        ctx.fill();
      }
      if (it.stroke) {
        ctx.lineWidth = 1;
        ctx.strokeStyle = it.stroke;
        ctx.stroke();
      }
    }
    if (it.selected) {
      ctx.beginPath();
      ctx.arc(sx, sy, r + 4, 0, Math.PI * 2);
      ctx.lineWidth = 2;
      ctx.strokeStyle = pal.select;
      ctx.stroke();
    }
    if (it.label) {
      ctx.fillStyle = pal.text;
      ctx.font = '10px var(--font-mono, monospace)';
      ctx.textAlign = 'left';
      ctx.fillText(it.label, sx + r + 3, sy + 3);
    }
    ctx.globalAlpha = 1;
  }

  /** @param {CanvasRenderingContext2D} ctx @param {BevLine} it @param {import('../core/colors.js').Palette} pal */
  _drawLine(ctx, it, pal) {
    if (it.points.length < 2) return;
    ctx.globalAlpha = it.alpha ?? 1;
    ctx.lineWidth = it.width ?? 1;
    ctx.strokeStyle = it.stroke || pal.textDim;
    ctx.setLineDash(it.dash || []);
    ctx.beginPath();
    const pts = it.points.map((p) => this.w2s(p[0], p[1]));
    ctx.moveTo(pts[0][0], pts[0][1]);
    for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
    ctx.stroke();
    ctx.setLineDash([]);
    if (it.arrow) {
      const a = pts[pts.length - 2];
      const b = pts[pts.length - 1];
      const ang = Math.atan2(b[1] - a[1], b[0] - a[0]);
      const s = 6 + (it.width ?? 1);
      ctx.beginPath();
      ctx.moveTo(b[0], b[1]);
      ctx.lineTo(b[0] - s * Math.cos(ang - 0.4), b[1] - s * Math.sin(ang - 0.4));
      ctx.lineTo(b[0] - s * Math.cos(ang + 0.4), b[1] - s * Math.sin(ang + 0.4));
      ctx.closePath();
      ctx.fillStyle = it.stroke || pal.textDim;
      ctx.fill();
    }
    ctx.globalAlpha = 1;
  }
}
