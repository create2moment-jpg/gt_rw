// @ts-check
/**
 * Timeline canvas. Two uses:
 *  - frame strip: per-frame markers (e.g. FP+FN counts, bookmarks) with a cursor, click to seek;
 *  - track lanes: rows (tracks) x frames with segments and events (birth, death, eviction,
 *    id switch); rows are virtualised (only visible rows are drawn), wheel scrolls rows,
 *    ctrl+wheel zooms the frame axis, shift+wheel pans it.
 */
import { h, rafCoalesce, clamp } from '../core/util.js';
import { keepDrawn } from '../core/redraw.js';
import { palette } from '../core/colors.js';

/**
 * @typedef {Object} TimelineEvent
 * @property {number} frame
 * @property {'birth' | 'explicit' | 'evicted' | 'sequence_end' | 'id_switch' | 'mark'} kind
 * @property {string} [color]
 * @property {string} [title]
 */
/**
 * @typedef {Object} TimelineRow
 * @property {any} id
 * @property {string} label
 * @property {number[]} frames frame indices where present (drawn as runs)
 * @property {string} [color]
 * @property {TimelineEvent[]} [events]
 * @property {boolean} [selected]
 * @property {Float32Array | number[]} [values] optional per-present-frame value 0..1 (opacity)
 */
/**
 * @typedef {Object} TimelineMarker
 * @property {number} frame
 * @property {number} value 0..1 bar height
 * @property {string} [color]
 * @property {string} [title]
 */

export class Timeline {
  /**
   * @param {HTMLElement} parent
   * @param {{height?: number, rowHeight?: number, labelWidth?: number, onSeek?: (frame: number) => void, onPickRow?: (id: any, frame: number) => void, mode?: 'strip' | 'lanes', ariaLabel?: string}} [opts]
   */
  constructor(parent, opts = {}) {
    this.opts = { height: 48, rowHeight: 14, labelWidth: 0, mode: 'strip', ...opts };
    this.canvas = /** @type {HTMLCanvasElement} */ (h('canvas', { class: 'tl-canvas', tabindex: '0', role: 'slider', 'aria-label': opts.ariaLabel || 'Timeline' }));
    this.tip = h('div', { class: 'canvas-tip', hidden: true });
    this.root = h('div', { class: `tl tl-${this.opts.mode}` }, this.canvas, this.tip);
    if (this.opts.mode === 'strip') this.root.style.height = this.opts.height + 'px';
    parent.appendChild(this.root);
    const ctx = this.canvas.getContext('2d');
    if (!ctx) throw new Error('Canvas 2D not available');
    this.ctx = ctx;
    /** @type {number[]} */
    this.frames = [];
    this.cursor = 0;
    /** @type {TimelineMarker[]} */
    this.markers = [];
    /** @type {TimelineRow[]} */
    this.rows = [];
    this.scrollRow = 0;
    this.f0 = 0;
    this.f1 = 1;
    this.width = 0;
    this.height = 0;
    this.dpr = 1;
    this.requestDraw = rafCoalesce(() => this.draw());
    this.ro = new ResizeObserver(() => this._resize());
    this.ro.observe(this.root);
    this._undraw = keepDrawn(this.canvas, () => this.requestDraw());
    this._bind();
  }

  /** @param {number[]} frames frame indices in order */
  setFrames(frames) {
    const same = frames.length === this.frames.length && frames[0] === this.frames[0];
    this.frames = frames;
    if (!same) {
      this.f0 = frames.length ? frames[0] : 0;
      this.f1 = frames.length ? frames[frames.length - 1] + 1 : 1;
    }
    this.canvas.setAttribute('aria-valuemin', String(this.f0));
    this.canvas.setAttribute('aria-valuemax', String(this.f1 - 1));
    this.requestDraw();
  }

  /** @param {number} frame */
  setCursor(frame) {
    this.cursor = frame;
    this.canvas.setAttribute('aria-valuenow', String(frame));
    this.requestDraw();
  }

  /** @param {TimelineMarker[]} m */
  setMarkers(m) {
    this.markers = m;
    this.requestDraw();
  }

  /** @param {TimelineRow[]} rows */
  setRows(rows) {
    this.rows = rows;
    this.scrollRow = clamp(this.scrollRow, 0, Math.max(0, rows.length - 1));
    this.requestDraw();
  }

  /** Scroll so that a row is visible. @param {any} id */
  revealRow(id) {
    const i = this.rows.findIndex((r) => r.id === id);
    if (i < 0) return;
    const vis = this._visibleRows();
    if (i < this.scrollRow || i >= this.scrollRow + vis) this.scrollRow = Math.max(0, i - Math.floor(vis / 2));
    this.requestDraw();
  }

  destroy() {
    this.ro.disconnect();
    this._undraw();
    if (this._onMove) window.removeEventListener('mousemove', this._onMove);
    if (this._onUp) window.removeEventListener('mouseup', this._onUp);
    this.root.remove();
  }

  _visibleRows() {
    const top = 18;
    return Math.max(1, Math.floor((this.height - top) / (this.opts.rowHeight || 14)));
  }

  _resize() {
    const r = this.root.getBoundingClientRect();
    const w = Math.max(10, Math.floor(r.width));
    const hh = Math.max(10, Math.floor(r.height));
    const dpr = window.devicePixelRatio || 1;
    if (w === this.width && hh === this.height && dpr === this.dpr) return;
    this.width = w;
    this.height = hh;
    this.dpr = dpr;
    this.canvas.width = Math.round(w * dpr);
    this.canvas.height = Math.round(hh * dpr);
    this.canvas.style.width = w + 'px';
    this.canvas.style.height = hh + 'px';
    this.requestDraw();
  }

  /** @param {number} f */
  _fx(f) {
    const lw = this.opts.labelWidth || 0;
    return lw + ((f - this.f0) / Math.max(1e-9, this.f1 - this.f0)) * (this.width - lw - 4);
  }
  /** @param {number} x */
  _xf(x) {
    const lw = this.opts.labelWidth || 0;
    return this.f0 + ((x - lw) / Math.max(1, this.width - lw - 4)) * (this.f1 - this.f0);
  }

  /** Snap to the nearest existing frame index. @param {number} f */
  _snap(f) {
    if (!this.frames.length) return Math.round(f);
    let best = this.frames[0];
    let bd = Infinity;
    // frames are sorted: binary search
    let lo = 0, hi = this.frames.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (this.frames[mid] < f) lo = mid + 1;
      else hi = mid;
    }
    for (const i of [lo - 1, lo, lo + 1]) {
      const v = this.frames[i];
      if (v === undefined) continue;
      const d = Math.abs(v - f);
      if (d < bd) { bd = d; best = v; }
    }
    return best;
  }

  _bind() {
    const c = this.canvas;
    let dragging = false;
    /** @param {MouseEvent} e */
    const pos = (e) => {
      const r = c.getBoundingClientRect();
      return { x: e.clientX - r.left, y: e.clientY - r.top };
    };
    c.addEventListener('mousedown', (e) => {
      const p = pos(e);
      const f = this._snap(this._xf(p.x));
      if (this.opts.mode === 'lanes' && p.y > 18) {
        const row = this.rows[this.scrollRow + Math.floor((p.y - 18) / (this.opts.rowHeight || 14))];
        if (row && this.opts.onPickRow) this.opts.onPickRow(row.id, f);
        else if (this.opts.onSeek) this.opts.onSeek(f);
        return;
      }
      dragging = true;
      if (this.opts.onSeek) this.opts.onSeek(f);
    });
    this._onMove = (/** @type {MouseEvent} */ e) => {
      if (!dragging) return;
      const p = pos(e);
      if (this.opts.onSeek) this.opts.onSeek(this._snap(this._xf(p.x)));
    };
    this._onUp = () => { dragging = false; };
    window.addEventListener('mousemove', this._onMove);
    window.addEventListener('mouseup', this._onUp);
    c.addEventListener('mousemove', (e) => {
      const p = pos(e);
      const f = this._snap(this._xf(p.x));
      let text = `frame ${f}`;
      if (this.opts.mode === 'strip') {
        const m = this.markers.find((x) => x.frame === f);
        if (m && m.title) text += ` · ${m.title}`;
      } else if (p.y > 18) {
        const row = this.rows[this.scrollRow + Math.floor((p.y - 18) / (this.opts.rowHeight || 14))];
        if (row) {
          text = `${row.label} · frame ${f}`;
          const ev = (row.events || []).find((x) => x.frame === f);
          if (ev) text += ` · ${ev.title || ev.kind}`;
        }
      }
      this.tip.textContent = text;
      this.tip.hidden = false;
      const left = p.x + 12 + 160 > this.width ? p.x - 170 : p.x + 12;
      this.tip.style.transform = `translate(${Math.max(0, left)}px, ${Math.max(0, p.y - 26)}px)`;
    });
    c.addEventListener('mouseleave', () => { this.tip.hidden = true; });
    c.addEventListener('wheel', (e) => {
      if (e.ctrlKey || e.metaKey) {
        e.preventDefault();
        const p = pos(e);
        const fc = this._xf(p.x);
        const k = Math.pow(1.002, e.deltaY);
        const span = clamp((this.f1 - this.f0) * k, 5, Math.max(5, this._fullSpan()));
        const t = (fc - this.f0) / (this.f1 - this.f0);
        this.f0 = fc - t * span;
        this.f1 = this.f0 + span;
        this._clampRange();
        this.requestDraw();
      } else if (e.shiftKey) {
        e.preventDefault();
        const span = this.f1 - this.f0;
        const d = (e.deltaY || e.deltaX) * span * 0.002;
        this.f0 += d;
        this.f1 += d;
        this._clampRange();
        this.requestDraw();
      } else if (this.opts.mode === 'lanes') {
        e.preventDefault();
        this.scrollRow = clamp(this.scrollRow + Math.sign(e.deltaY) * 3, 0, Math.max(0, this.rows.length - this._visibleRows()));
        this.requestDraw();
      }
    }, { passive: false });
  }

  _fullSpan() {
    if (!this.frames.length) return 1;
    return this.frames[this.frames.length - 1] + 1 - this.frames[0];
  }

  _clampRange() {
    if (!this.frames.length) return;
    const lo = this.frames[0];
    const hi = this.frames[this.frames.length - 1] + 1;
    const span = Math.min(this.f1 - this.f0, hi - lo);
    if (this.f0 < lo) { this.f0 = lo; this.f1 = lo + span; }
    if (this.f1 > hi) { this.f1 = hi; this.f0 = hi - span; }
  }

  draw() {
    const ctx = this.ctx;
    const pal = palette();
    const W = this.width;
    const H = this.height;
    if (!W || !H) return;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.fillStyle = pal.panel;
    ctx.fillRect(0, 0, W, H);
    const lw = this.opts.labelWidth || 0;
    // axis
    const span = this.f1 - this.f0;
    const pxPerFrame = (W - lw) / Math.max(1, span);
    const steps = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000];
    const step = steps.find((s) => s * pxPerFrame >= 50) || 5000;
    ctx.font = '10px var(--font-mono, monospace)';
    ctx.fillStyle = pal.textDim;
    ctx.strokeStyle = pal.grid;
    ctx.lineWidth = 1;
    ctx.textAlign = 'left';
    ctx.beginPath();
    for (let f = Math.ceil(this.f0 / step) * step; f < this.f1; f += step) {
      const x = Math.round(this._fx(f)) + 0.5;
      ctx.moveTo(x, 12);
      ctx.lineTo(x, H);
      ctx.fillText(String(f), x + 2, 10);
    }
    ctx.stroke();
    if (this.opts.mode === 'strip') this._drawStrip(ctx, pal, W, H);
    else this._drawLanes(ctx, pal, W, H, lw);
    // cursor
    const cx = Math.round(this._fx(this.cursor + 0.5)) + 0.5;
    ctx.strokeStyle = pal.select;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(cx, 0);
    ctx.lineTo(cx, H);
    ctx.stroke();
  }

  /** @param {CanvasRenderingContext2D} ctx @param {import('../core/colors.js').Palette} pal @param {number} W @param {number} H */
  _drawStrip(ctx, pal, W, H) {
    const top = 14;
    const bh = H - top - 2;
    // present frames as a thin band
    ctx.fillStyle = pal.gridStrong;
    if (this.frames.length) {
      const x0 = this._fx(this.frames[0]);
      const x1 = this._fx(this.frames[this.frames.length - 1] + 1);
      ctx.fillRect(x0, H - 3, x1 - x0, 2);
    }
    const bw = Math.max(1, (W / Math.max(1, this.f1 - this.f0)) - 1);
    for (const m of this.markers) {
      if (m.frame < this.f0 - 1 || m.frame > this.f1) continue;
      const x = this._fx(m.frame);
      const hh = Math.max(2, m.value * bh);
      ctx.fillStyle = m.color || pal.fp;
      ctx.fillRect(x, H - 3 - hh, bw, hh);
    }
    void W;
  }

  /** @param {CanvasRenderingContext2D} ctx @param {import('../core/colors.js').Palette} pal @param {number} W @param {number} H @param {number} lw */
  _drawLanes(ctx, pal, W, H, lw) {
    const top = 18;
    const rh = this.opts.rowHeight || 14;
    const vis = this._visibleRows();
    const end = Math.min(this.rows.length, this.scrollRow + vis);
    const pxf = (W - lw - 4) / Math.max(1, this.f1 - this.f0);
    for (let i = this.scrollRow; i < end; i++) {
      const row = this.rows[i];
      const y = top + (i - this.scrollRow) * rh;
      if (row.selected) {
        ctx.fillStyle = 'rgba(255, 209, 102, 0.12)';
        ctx.fillRect(0, y, W, rh);
      }
      if (lw) {
        ctx.fillStyle = row.selected ? pal.select : pal.textDim;
        ctx.font = '10px var(--font-mono, monospace)';
        ctx.textAlign = 'left';
        ctx.fillText(row.label, 4, y + rh - 4, lw - 8);
      }
      ctx.fillStyle = row.color || pal.accent;
      // draw contiguous runs
      const fr = row.frames;
      let runStart = fr.length ? fr[0] : 0;
      for (let k = 1; k <= fr.length; k++) {
        if (k === fr.length || fr[k] !== fr[k - 1] + 1) {
          const a = runStart;
          const b = fr[k - 1] + 1;
          if (b >= this.f0 && a <= this.f1) {
            const x0 = this._fx(a);
            const x1 = this._fx(b);
            ctx.fillRect(x0, y + 3, Math.max(1, x1 - x0 - (pxf > 4 ? 1 : 0)), rh - 6);
          }
          if (k < fr.length) runStart = fr[k];
        }
      }
      for (const ev of row.events || []) {
        if (ev.frame < this.f0 - 1 || ev.frame > this.f1) continue;
        const x = this._fx(ev.frame + 0.5);
        const cy = y + rh / 2;
        ctx.fillStyle = ev.color || pal.text;
        ctx.strokeStyle = ev.color || pal.text;
        ctx.beginPath();
        if (ev.kind === 'birth') {
          ctx.arc(x, cy, 3, 0, Math.PI * 2);
          ctx.fill();
        } else if (ev.kind === 'id_switch') {
          ctx.moveTo(x, cy - 5); ctx.lineTo(x + 4, cy); ctx.lineTo(x, cy + 5); ctx.lineTo(x - 4, cy); ctx.closePath();
          ctx.fill();
        } else if (ev.kind === 'evicted') {
          ctx.lineWidth = 2;
          ctx.moveTo(x - 3, cy - 3); ctx.lineTo(x + 3, cy + 3); ctx.moveTo(x + 3, cy - 3); ctx.lineTo(x - 3, cy + 3);
          ctx.stroke();
        } else if (ev.kind === 'explicit') {
          ctx.fillRect(x - 1, y + 1, 3, rh - 2);
        } else {
          ctx.fillRect(x - 1, y + 2, 2, rh - 4);
        }
      }
    }
    // scrollbar
    if (this.rows.length > vis) {
      const trackH = H - top;
      const bh = Math.max(12, (vis / this.rows.length) * trackH);
      const by = top + (this.scrollRow / Math.max(1, this.rows.length - vis)) * (trackH - bh);
      ctx.fillStyle = pal.gridStrong;
      ctx.fillRect(W - 4, by, 3, bh);
    }
  }
}
