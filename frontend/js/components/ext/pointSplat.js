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

  /**
   * Write an occluder mesh into the depth buffer (call after begin(), before draw()): points behind it are hidden.
   * Triangles are scan-converted with perspective-correct depth (1/d is linear in screen space).
   * @param {Float32Array} tris device px: x, y, view depth per vertex, 9 floats per triangle @param {number} n triangles
   * @param {number} [bias] depth bias in the depth unit (m): points on the skin stay visible
   */
  occlude(tris, n, bias = 0.04) {
    const img = this.img;
    const zb = this.depth;
    if (!img || !zb) return;
    const W = img.width, H = img.height;
    for (let t = 0; t < n; t++) {
      const o = t * 9;
      const x0 = tris[o], y0 = tris[o + 1], x1 = tris[o + 3], y1 = tris[o + 4], x2 = tris[o + 6], y2 = tris[o + 7];
      const area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
      if (Math.abs(area) < 1e-6) continue;
      const i0 = 1 / tris[o + 2], i1 = 1 / tris[o + 5], i2 = 1 / tris[o + 8];
      const minX = Math.max(0, Math.floor(Math.min(x0, x1, x2))), maxX = Math.min(W - 1, Math.ceil(Math.max(x0, x1, x2)));
      const minY = Math.max(0, Math.floor(Math.min(y0, y1, y2))), maxY = Math.min(H - 1, Math.ceil(Math.max(y0, y1, y2)));
      const inv = 1 / area;
      // barycentric weights are linear in x on a row: w_k(px) = A_k * px + B_k; solve each row's span from the edges
      const a0 = (y1 - y2) * inv, b0 = (x2 - x1) * inv, c0 = (x1 * y2 - x2 * y1) * inv;
      const a1 = (y2 - y0) * inv, b1 = (x0 - x2) * inv, c1 = (x2 * y0 - x0 * y2) * inv;
      const a2 = (y0 - y1) * inv, b2 = (x1 - x0) * inv, c2 = (x0 * y1 - x1 * y0) * inv;
      for (let y = minY; y <= maxY; y++) {
        const py = y + 0.5;
        let lo = minX - 0.5, hi = maxX + 0.5;
        // each constraint: a * px + (c + b * py) >= 0
        const k0 = c0 + b0 * py, k1 = c1 + b1 * py, k2 = c2 + b2 * py;
        if (Math.abs(a0) < 1e-12) { if (k0 < 0) continue; } else if (a0 > 0) lo = Math.max(lo, -k0 / a0); else hi = Math.min(hi, -k0 / a0);
        if (Math.abs(a1) < 1e-12) { if (k1 < 0) continue; } else if (a1 > 0) lo = Math.max(lo, -k1 / a1); else hi = Math.min(hi, -k1 / a1);
        if (Math.abs(a2) < 1e-12) { if (k2 < 0) continue; } else if (a2 > 0) lo = Math.max(lo, -k2 / a2); else hi = Math.min(hi, -k2 / a2);
        const xs = Math.max(minX, Math.ceil(lo - 0.5)), xe = Math.min(maxX, Math.floor(hi - 0.5));
        for (let x = xs; x <= xe; x++) {
          const px = x + 0.5;
          const w0 = a0 * px + k0, w1 = a1 * px + k1, w2 = 1 - w0 - w1;
          const d = 1 / (w0 * i0 + w1 * i1 + w2 * i2) + bias;
          const k = y * W + x;
          if (d < zb[k]) zb[k] = d;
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
