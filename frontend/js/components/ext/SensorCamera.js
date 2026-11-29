// @ts-check
/**
 * Camera image with projected sensor points (cylindrical model of schemas/README.md) and projected 3D boxes.
 * Points are splatted (fast for tens of thousands); click picks the nearest projected point or box.
 */
import { h, rafCoalesce } from '../../core/util.js';
import { palette } from '../../core/colors.js';
import { cameraUV, projectBoxEdges, projectCylindrical, Z_MIN } from '../../core/geometry.js';
import { nearestScreenPoint } from '../../tabs/ext/player_logic.js';
import { PointSplatter } from './pointSplat.js';

/** @type {Map<string, HTMLImageElement>} */
const images = new Map();

/**
 * Project points into a camera.
 * @param {any} cam frame camera {R, t, intrinsics, image_size}
 * @param {Float32Array} xs @param {Float32Array} ys @param {Float32Array} zs @param {Uint8Array} mask
 * @returns {{u: Float32Array, v: Float32Array, valid: Uint8Array, depth: Float32Array, count: number}}
 */
export function projectPoints(cam, xs, ys, zs, mask) {
  const n = xs.length;
  const u = new Float32Array(n), v = new Float32Array(n), depth = new Float32Array(n);
  const valid = new Uint8Array(n);
  const R = cam.R, t = cam.t;
  const { fu, fv, u0, v0 } = cam.intrinsics;
  const cut = cam.intrinsics.cut_angle || 0;
  const [W, H] = cam.image_size;
  let count = 0;
  for (let i = 0; i < n; i++) {
    if (!mask[i]) continue;
    const dx = xs[i] - t[0], dy = ys[i] - t[1], dz = zs[i] - t[2];
    const cx = R[0][0] * dx + R[1][0] * dy + R[2][0] * dz;
    const cy = R[0][1] * dx + R[1][1] * dy + R[2][1] * dz;
    const cz = R[0][2] * dx + R[1][2] * dy + R[2][2] * dz;
    if (!(cz > Z_MIN)) continue;
    const rho = Math.sqrt(cx * cx + cz * cz);
    let uu, vv;
    if (cut > 0) {
      [uu, vv] = cameraUV(cx, cy, cz, cam.intrinsics);
    } else {
      uu = u0 + fu * Math.atan2(cx, cz);
      vv = v0 + fv * (rho > 1e-9 ? cy / rho : 0);
    }
    if (!(uu >= 0 && uu < W && vv >= 0 && vv < H)) continue;
    u[i] = uu; v[i] = vv; depth[i] = rho; valid[i] = 1;
    count++;
  }
  return { u, v, valid, depth, count };
}

export class SensorCamera {
  /**
   * @param {HTMLElement} parent
   * @param {{onPick?: (pick: any) => void}} [opts]
   */
  constructor(parent, opts = {}) {
    this.opts = opts;
    this.canvas = /** @type {HTMLCanvasElement} */ (h('canvas', { class: 'cam-canvas' }));
    this.title = h('div', { class: 'cam-title' });
    this.root = h('div', { class: 'cam' }, this.title, this.canvas);
    parent.appendChild(this.root);
    const ctx = this.canvas.getContext('2d');
    if (!ctx) throw new Error('Canvas 2D not available');
    this.ctx = ctx;
    /** @type {any} */
    this.cam = null;
    /** @type {HTMLImageElement | null} */
    this.img = null;
    /** @type {Array<{sensor: string, proj: ReturnType<typeof projectPoints>, colors: Uint32Array, size: number}>} */
    this.layers = [];
    /** @type {import('../CameraView.js').CamBox[]} */
    this.boxes = [];
    /** @type {{sensor: string, i: number} | null} */
    this.selected = null;
    this.splat = new PointSplatter();
    this.width = 0;
    this.height = 0;
    this.scale = 1;
    this.dpr = 1;
    /** @type {Array<{u: number, v: number, pick: any}>} */
    this.boxPicks = [];
    this.requestDraw = rafCoalesce(() => this.draw());
    this.ro = new ResizeObserver(() => this._resize());
    this.ro.observe(this.root);
    this.canvas.addEventListener('click', (e) => this._click(e));
  }

  /** @param {any} cam @param {string | null} url @param {string} [subtitle] */
  setCamera(cam, url, subtitle) {
    this.cam = cam;
    this.title.textContent = `${cam.id}${subtitle ? ' · ' + subtitle : ''}`;
    this.img = null;
    if (url) {
      let img = images.get(url);
      if (!img) {
        img = new Image();
        img.src = url;
        images.set(url, img);
        if (images.size > 60) images.delete(/** @type {string} */ (images.keys().next().value));
      }
      this.img = img;
      if (!img.complete) img.addEventListener('load', () => this.requestDraw(), { once: true });
    }
    this._resize();
    this.requestDraw();
  }

  /**
   * @param {Array<{sensor: string, proj: ReturnType<typeof projectPoints>, colors: Uint32Array, size: number}>} layers
   * @param {import('../CameraView.js').CamBox[]} boxes
   * @param {{sensor: string, i: number} | null} selected
   */
  setContent(layers, boxes, selected) {
    this.layers = layers;
    this.boxes = boxes;
    this.selected = selected;
    this.requestDraw();
  }

  destroy() {
    this.ro.disconnect();
    this.root.remove();
  }

  _resize() {
    if (!this.cam) return;
    const [W, H] = this.cam.image_size;
    const w = Math.max(50, this.root.clientWidth || 300);
    const hh = Math.round((w * H) / W);
    const dpr = window.devicePixelRatio || 1;
    if (w === this.width && hh === this.height && dpr === this.dpr) return;
    this.width = w; this.height = hh; this.scale = w / W; this.dpr = dpr;
    this.canvas.width = Math.round(w * dpr);
    this.canvas.height = Math.round(hh * dpr);
    this.canvas.style.width = w + 'px';
    this.canvas.style.height = hh + 'px';
    this.requestDraw();
  }

  /** @param {MouseEvent} e */
  _click(e) {
    if (!this.opts.onPick) return;
    const r = this.canvas.getBoundingClientRect();
    const x = e.clientX - r.left, y = e.clientY - r.top;
    let best = null;
    let bd = 7;
    for (const L of this.layers) {
      const sx = new Float32Array(L.proj.u.length), sy = new Float32Array(L.proj.u.length);
      for (let i = 0; i < sx.length; i++) { sx[i] = L.proj.u[i] * this.scale; sy[i] = L.proj.v[i] * this.scale; }
      const i = nearestScreenPoint(sx, sy, L.proj.valid, x, y, 7);
      if (i >= 0) {
        const d = Math.hypot(sx[i] - x, sy[i] - y);
        if (d < bd) { bd = d; best = { type: 'point', sensor: L.sensor, i }; }
      }
    }
    if (!best) {
      let bb = 18;
      for (const p of this.boxPicks) {
        const d = Math.hypot(p.u * this.scale - x, p.v * this.scale - y);
        if (d < bb) { bb = d; best = p.pick; }
      }
    }
    this.opts.onPick(best);
  }

  draw() {
    const ctx = this.ctx;
    const pal = palette();
    if (!this.cam || !this.width) return;
    const dpr = this.dpr, s = this.scale;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = pal.bg;
    ctx.fillRect(0, 0, this.width, this.height);
    if (this.img && this.img.complete && this.img.naturalWidth) {
      ctx.globalAlpha = 0.85;
      ctx.drawImage(this.img, 0, 0, this.width, this.height);
      ctx.globalAlpha = 1;
    } else {
      ctx.fillStyle = pal.textDim;
      ctx.font = '10px monospace';
      ctx.fillText('no image captured', 6, 14);
    }
    this.splat.begin(this.width * dpr, this.height * dpr);
    for (const L of this.layers) {
      const n = L.proj.u.length;
      const sx = new Float32Array(n), sy = new Float32Array(n);
      for (let i = 0; i < n; i++) { sx[i] = L.proj.u[i] * s * dpr; sy[i] = L.proj.v[i] * s * dpr; }
      this.splat.draw(sx, sy, L.colors, null, Math.max(1, Math.round(L.size * dpr)), L.proj.valid, L.proj.depth);
    }
    this.splat.end(ctx);
    this.boxPicks = [];
    ctx.save();
    ctx.scale(s, s);
    for (const b of this.boxes) {
      const runs = projectBoxEdges(b, this.cam, 5);
      if (!runs.length) continue;
      ctx.lineWidth = (b.selected ? 2.5 : b.width ?? 1.2) / s;
      ctx.strokeStyle = b.selected ? pal.select : b.color;
      ctx.setLineDash((b.dash || []).map((x) => x / s));
      ctx.beginPath();
      for (const run of runs) {
        ctx.moveTo(run[0][0], run[0][1]);
        for (let i = 1; i < run.length; i++) ctx.lineTo(run[i][0], run[i][1]);
      }
      ctx.stroke();
      ctx.setLineDash([]);
      const c = projectCylindrical(b.center, this.cam);
      if (c.front && b.pick !== undefined) this.boxPicks.push({ u: c.u, v: c.v, pick: b.pick });
    }
    ctx.restore();
    if (this.selected) {
      const L = this.layers.find((x) => x.sensor === this.selected?.sensor);
      const i = this.selected.i;
      if (L && L.proj.valid[i]) {
        ctx.strokeStyle = pal.select;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(L.proj.u[i] * s, L.proj.v[i] * s, 6, 0, Math.PI * 2);
        ctx.stroke();
      }
    }
    let n = 0;
    for (const L of this.layers) n += L.proj.count;
    ctx.fillStyle = pal.textDim;
    ctx.font = '10px monospace';
    ctx.fillText(`${n} points projected`, 6, this.height - 6);
  }
}
