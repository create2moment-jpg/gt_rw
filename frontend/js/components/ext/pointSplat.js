// @ts-check
/**
 * Fast point drawing for large clouds: points are written into an offscreen ImageData (one Uint32 per pixel, square
 * splats of 1-5 px, optional depth test) and composited with drawImage, so tens of thousands of points cost a few ms
 * and blend over boxes and grids drawn with the normal 2D API.
 */

export class PointSplatter {
  constructor() {
    /** @type {HTMLCanvasElement} */
    this.canvas = document.createElement('canvas');
    const ctx = this.canvas.getContext('2d');
    if (!ctx) throw new Error('Canvas 2D not available');
    this.ctx = ctx;
    /** @type {ImageData | null} */
    this.img = null;
    /** @type {Uint32Array | null} */
    this.px = null;
    /** @type {Float32Array | null} */
    this.depth = null;
  }

  /** @param {number} w device pixels @param {number} h device pixels */
  begin(w, h) {
    w = Math.max(1, Math.floor(w));
    h = Math.max(1, Math.floor(h));
    if (!this.img || this.img.width !== w || this.img.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
      this.img = this.ctx.createImageData(w, h);
      this.px = new Uint32Array(this.img.data.buffer);
      this.depth = new Float32Array(w * h);
    }
    /** @type {Uint32Array} */ (this.px).fill(0);
    /** @type {Float32Array} */ (this.depth).fill(Infinity);
  }

  /**
   * @param {Float32Array} sx device px @param {Float32Array} sy device px @param {Uint32Array} colors packed RGBA
   * @param {Uint8Array | null} sizes px (null -> size) @param {number} size @param {Uint8Array} visible
   * @param {Float32Array | null} [depth] smaller wins (null = draw order)
   */
  draw(sx, sy, colors, sizes, size, visible, depth = null) {
    const img = this.img;
    const px = this.px;
    const zb = this.depth;
    if (!img || !px || !zb) return;
    const W = img.width, H = img.height;
    for (let i = 0; i < sx.length; i++) {
      if (!visible[i]) continue;
      const x = sx[i], y = sy[i];
      if (!(x >= -4 && y >= -4 && x < W + 4 && y < H + 4)) continue;
      const s = sizes ? sizes[i] : size;
      const h0 = s >> 1;
      const x0 = Math.max(0, Math.round(x) - h0), y0 = Math.max(0, Math.round(y) - h0);
      const x1 = Math.min(W, x0 + s), y1 = Math.min(H, y0 + s);
      const c = colors[i];
      const z = depth ? depth[i] : 0;
      for (let yy = y0; yy < y1; yy++) {
        let o = yy * W + x0;
        for (let xx = x0; xx < x1; xx++, o++) {
          if (depth) {
            if (z >= zb[o]) continue;
            zb[o] = z;
          }
          px[o] = c;
        }
      }
    }
  }

  /** Composite onto a target 2D context (identity transform, device pixels). @param {CanvasRenderingContext2D} ctx */
  end(ctx) {
    if (!this.img) return;
    this.ctx.putImageData(this.img, 0, 0);
    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.drawImage(this.canvas, 0, 0);
    ctx.restore();
  }
}
