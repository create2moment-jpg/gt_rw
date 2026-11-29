// @ts-check
/**
 * Feature-patch views (W23): what a query actually saw at each sampling point.
 *   patchStripCard  FP Backtrace "What it saw": layer rows x sensor columns (camera crop with the sample point
 *                   marked + its feature-norm patch, lidar BEV window + lidar map patches, radar points + radar map
 *                   patch); one colour scale for every norm patch of the slot
 *   patchPanelCard  Sampling Microscope: the selected slot at the selected layer, larger
 * Backend: /api/x/patches/ (ext/patches.py). Runs without patches show a short "needs --patches" note.
 */
import { h, clear, fmt } from '../../core/util.js';
import { palette } from '../../core/colors.js';
import { card, empty, errorBox, loading, badge } from '../../components/ui.js';
import { patchesApi } from './patches_api.js';
import { GHOST_TAGS, heatPixels, isBevMap, markerPx, normMax, patchHint, radarToCanvas, sawLines, stripColumns } from './patches_logic.js';

/** @typedef {import('../registry.js').AppContext} AppContext */
/** @typedef {import('../../api/data.js').FrameBundle} FrameBundle */

/**
 * Whether the patch views are relevant for this frame: the frame has p.slots, or the run declares feature patches
 * (then the card explains why this frame / slot has none). Runs without patches show nothing.
 * @param {FrameBundle} b
 */
export function patchesRelevant(b) {
  if (b.tensors && b.tensors.has('p.slots')) return true;
  const caps = b.manifest && b.manifest.model ? b.manifest.model.capabilities || {} : {};
  return !!caps.feature_patches;
}

/**
 * Canvas with a heat grid scaled to `size` px (nearest neighbour).
 * @param {number[][]} grid @param {{bev?: boolean, vmax?: number, size?: number, title?: string}} [o]
 */
export function heatCanvas(grid, o = {}) {
  const size = o.size || 48;
  const c = /** @type {HTMLCanvasElement} */ (h('canvas', { class: 'pt-heat', width: String(size), height: String(size), title: o.title || null }));
  const px = heatPixels(grid, { bev: o.bev, vmax: o.vmax });
  if (!px.w || !px.h) return c;
  const tmp = document.createElement('canvas');
  tmp.width = px.w;
  tmp.height = px.h;
  const tg = /** @type {CanvasRenderingContext2D} */ (tmp.getContext('2d'));
  tg.putImageData(new ImageData(px.data, px.w, px.h), 0, 0);
  const g = /** @type {CanvasRenderingContext2D} */ (c.getContext('2d'));
  g.imageSmoothingEnabled = false;
  g.drawImage(tmp, 0, 0, size, size);
  // centre cell outline (the sample cell)
  const cw = size / px.w, ch = size / px.h;
  g.strokeStyle = 'rgba(255,255,255,0.85)';
  g.lineWidth = 1;
  g.strokeRect(Math.floor(px.w / 2) * cw + 0.5, Math.floor(px.h / 2) * ch + 0.5, cw - 1, ch - 1);
  return c;
}

/**
 * Camera crop with the projected sample point marked.
 * @param {any} cam @param {number} size
 */
function cropView(cam, size) {
  if (!cam || !cam.valid || !cam.png) {
    return h('div', { class: 'pt-crop pt-invalid', style: `width:${size}px;height:${size}px`, title: cam ? `${cam.camera_id}: sample not in view` : '' }, 'out');
  }
  const m = markerPx(cam.marker, size);
  return h('div', { class: 'pt-crop', style: `width:${size}px;height:${size}px`, title: `${cam.camera_id} crop ${cam.box ? cam.box.map((/** @type {number} */ v) => v.toFixed(0)).join(',') : ''} (sample at u,v ${cam.uv ? cam.uv.map((/** @type {number} */ v) => v.toFixed(0)).join(',') : '?'})` },
    h('img', { src: cam.png, width: String(size), height: String(size), alt: `${cam.camera_id} crop`, draggable: 'false' }),
    m ? h('span', { class: 'pt-mark', style: `left:${m.x}px;top:${m.y}px` }) : null);
}

/**
 * Lidar BEV window (point counts), x up / y left.
 * @param {any} lid @param {number} size @param {number} vmax
 */
function lidarView(lid, size, vmax) {
  if (!lid) return h('div', { class: 'pt-crop pt-invalid', style: `width:${size}px;height:${size}px` }, '—');
  const el = h('div', { class: 'pt-win' }, heatCanvas(lid.grid, { bev: true, vmax: Math.max(1, vmax), size, title: `lidar ${lid.bev_m} m window: ${lid.total} point(s), ${lid.occupied} occupied cell(s)` }));
  if (!lid.total) el.append(h('span', { class: 'pt-empty-tag' }, 'empty'));
  return el;
}

/**
 * Radar points in the window, x up / y left; ghosts (synthetic tags) highlighted.
 * @param {any} rad @param {number} size
 */
function radarView(rad, size) {
  if (!rad) return h('div', { class: 'pt-crop pt-invalid', style: `width:${size}px;height:${size}px` }, '—');
  const pal = palette();
  const c = /** @type {HTMLCanvasElement} */ (h('canvas', { class: 'pt-heat', width: String(size), height: String(size) }));
  const g = /** @type {CanvasRenderingContext2D} */ (c.getContext('2d'));
  g.fillStyle = pal.bg;
  g.fillRect(0, 0, size, size);
  g.strokeStyle = pal.grid;
  g.beginPath(); g.moveTo(size / 2, 0); g.lineTo(size / 2, size); g.moveTo(0, size / 2); g.lineTo(size, size / 2); g.stroke();
  let ghosts = 0;
  for (const p of rad.points) {
    const q = radarToCanvas(p, rad.bev_m, size);
    if (!q) continue;
    const ghost = GHOST_TAGS.has(p.tag);
    if (ghost) ghosts++;
    g.fillStyle = ghost ? pal.fp : pal.radar;
    g.beginPath();
    g.arc(q.x, q.y, Math.max(1.5, size / 40), 0, Math.PI * 2);
    g.fill();
  }
  g.strokeStyle = pal.select;
  g.strokeRect(size / 2 - 2.5, size / 2 - 2.5, 5, 5);
  c.title = `radar ${rad.bev_m} m window: ${rad.n} point(s)${ghosts ? `, ${ghosts} tagged ghost (synthetic)` : ''}${rad.points[0] && rad.points[0].tag_name ? `\nnearest: ${rad.points[0].tag_name}` : ''}`;
  const el = h('div', { class: 'pt-win' }, c);
  if (!rad.n) el.append(h('span', { class: 'pt-empty-tag' }, 'empty'));
  return el;
}

/**
 * Small norm patch with its centre value.
 * @param {any} m @param {number} size @param {number} vmax
 */
function mapView(m, size, vmax) {
  if (!m || !m.valid || !m.grid) return h('div', { class: 'pt-map pt-invalid', style: `width:${size}px;height:${size}px`, title: m ? `${m.map_id}: not sampled` : '' }, '·');
  return h('div', { class: 'pt-map' },
    heatCanvas(m.grid, { bev: isBevMap(m), vmax, size, title: `${m.map_id}: norm ${fmt(m.scale[0], 2)}…${fmt(m.scale[1], 2)}, centre ${fmt(m.center_val, 2)}` }),
    h('span', { class: 'pt-val mono' }, fmt(m.center_val, 1)));
}

/**
 * Async card: runs the request and renders `build(resp)`; abort / staleness via the token.
 * @param {string} title @param {any} b @param {number} slot @param {(resp: any) => Array<Node | null>} build @param {{subtitle?: string}} [o]
 */
function asyncCard(title, b, slot, build, o = {}) {
  const host = h('div', { class: 'pt-host' }, loading('Loading feature patches…'));
  const el = card(title, host, { kind: 'observation', subtitle: o.subtitle || 'W23 feature patches' });
  const api = patchesApi(b.base || '');
  api.slot(b.run, b.seq, b.index, slot).then((resp) => {
    clear(host);
    if (!resp.available) {
      host.append(h('div', { class: 'hint pt-missing' }, badge('no patches', 'neutral'), ` ${resp.reason || 'No feature patches for this slot.'}`,
        resp.patch_slots && resp.patch_slots.length ? ` Slots with patches: ${resp.patch_slots.slice(0, 16).join(', ')}${resp.patch_slots.length > 16 ? ' …' : ''}.` : ''));
      return;
    }
    host.append(.../** @type {Node[]} */ (build(resp).filter((x) => x !== null && x !== undefined)));
  }).catch((err) => {
    clear(host);
    host.append(errorBox(err));
  });
  return el;
}

/**
 * FP Backtrace "What it saw": layer rows x sensor columns.
 * @param {AppContext} ctx @param {FrameBundle} b @param {number} slot @param {{size?: number}} [o]
 */
export function patchStripCard(ctx, b, slot, o = {}) {
  const size = o.size || 64;
  const mapSize = Math.round(size * 0.55);
  const bb = { run: b.run, seq: b.seq, index: b.index, base: ctx.client.base || '' };
  return asyncCard('What it saw: feature patches per layer', bb, slot, (resp) => {
    const cols = stripColumns(resp);
    if (!cols.length) return [empty('No sensor patches', 'The slot has patches but no camera, lidar or radar data was stored.')];
    const vmax = normMax(resp);
    const lidMax = Math.max(1, ...resp.layers.map((/** @type {any} */ L) => (L.lidar ? L.lidar.max : 0)));
    const head = h('tr', null, h('th', null, 'layer'), ...cols.map((c) => h('th', null, c.label)));
    const rows = resp.layers.map((/** @type {any} */ L) => h('tr', null,
      h('td', { class: 'mono pt-layer' }, `L${L.layer}`),
      ...cols.map((c) => {
        const maps = c.maps.map((i) => mapView(L.maps[i], mapSize, vmax));
        let main = null;
        if (c.kind === 'camera') main = cropView(L.cameras[/** @type {number} */ (c.camera)], size);
        else if (c.kind === 'lidar') main = L.lidar !== undefined ? lidarView(L.lidar, size, lidMax) : null;
        else if (c.kind === 'radar') main = radarView(L.radar, size);
        const sub = c.kind === 'lidar' && L.lidar ? `${L.lidar.total} pts` : c.kind === 'radar' && L.radar ? `${L.radar.n} pts` : '';
        return h('td', { class: 'pt-cell' }, main, h('div', { class: 'pt-maps' }, ...maps), sub ? h('div', { class: 'pt-sub mono' }, sub) : null);
      })));
    const hint = patchHint(resp);
    return [
      hint ? h('div', { class: 'pt-verdict' }, hint) : null,
      h('div', { class: 'pt-scroll' }, h('table', { class: 'pt-strip' }, h('thead', null, head), h('tbody', null, rows))),
      h('div', { class: 'hint' }, `Crops: ${resp.meta && resp.meta.cam_px ? resp.meta.cam_px + ' px' : ''} around the projected sample point (marker), shown at ${resp.layers[0] && resp.layers[0].cameras[0] ? resp.layers[0].cameras[0].R : '?'}² px. Small heat patches: feature-norm neighbourhood of every map (one colour scale, max ${fmt(vmax, 1)}; number = value at the sample). Lidar / radar: ${resp.meta && resp.meta.bev_m ? resp.meta.bev_m : 8} m window, x up, y left${resp.layers.some((/** @type {any} */ L) => L.radar && L.radar.points.some((/** @type {any} */ p) => GHOST_TAGS.has(p.tag))) ? '; red radar points are tagged ghosts (synthetic)' : ''}.`),
      h('details', { class: 'pt-details' }, h('summary', null, 'per-layer summary'), h('ul', { class: 'xp-list' }, ...sawLines(resp).map((s) => h('li', { class: 'mono' }, s)))),
    ];
  });
}

/**
 * Sampling Microscope panel: one slot at one layer, larger.
 * @param {AppContext} ctx @param {FrameBundle} b @param {number} slot @param {number} layer
 */
export function patchPanelCard(ctx, b, slot, layer) {
  const bb = { run: b.run, seq: b.seq, index: b.index, base: ctx.client.base || '' };
  return asyncCard(`Feature patches at the sample point · L${layer}`, bb, slot, (resp) => {
    const L = resp.layers.find((/** @type {any} */ x) => x.layer === layer) || resp.layers[resp.layers.length - 1];
    const vmax = normMax(resp);
    const cams = L.cameras.filter((/** @type {any} */ c) => c.valid);
    const lidMax = Math.max(1, L.lidar ? L.lidar.max : 0);
    const items = [];
    for (const c of cams) items.push(h('figure', { class: 'pt-fig' }, cropView(c, 128), h('figcaption', null, `${c.camera_id} crop`)));
    if (!cams.length) items.push(h('figure', { class: 'pt-fig' }, h('div', { class: 'pt-crop pt-invalid', style: 'width:128px;height:128px' }, 'no camera sees the sample'), h('figcaption', null, 'cameras')));
    if (L.lidar !== null && L.lidar !== undefined) items.push(h('figure', { class: 'pt-fig' }, lidarView(L.lidar, 128, lidMax), h('figcaption', null, `lidar ${L.lidar.total} pts`)));
    if (L.radar) items.push(h('figure', { class: 'pt-fig' }, radarView(L.radar, 128), h('figcaption', null, `radar ${L.radar.n} pts`)));
    const maps = L.maps.map((/** @type {any} */ m) => h('figure', { class: 'pt-fig' }, mapView(m, 64, vmax), h('figcaption', null, m.map_id)));
    const hint = patchHint({ layers: [L] });
    return [
      hint ? h('div', { class: 'pt-verdict' }, hint) : null,
      h('div', { class: 'pt-panel' }, ...items),
      h('div', { class: 'section-title' }, 'Feature-norm neighbourhood per map (value at the sample)'),
      h('div', { class: 'pt-panel' }, ...maps),
      h('div', { class: 'hint' }, `Layer from the header ([ ]). Patches exist for ${resp.layers.length} layer(s) of this slot. Camera maps: image orientation; BEV maps and windows: x up, y left.`),
    ];
  }, { subtitle: 'W23' });
}
