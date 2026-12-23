// @ts-check
/**
 * Feature-map explorer: the encoder feature-map norms (fm.<id>, u8, per-frame min-max) per sensor.
 *   modes     Overlay (map over BEV / camera image), Map only, Δ previous frame, Multiscale (all maps of a sensor)
 *   cameras   with surround (tv_*) cameras: normal (the selected map's camera) | surround | 360 strip (every camera with
 *             its map of the closest stride; cameraLayout.js)
 *   side      statistics card (histogram, mean / p95 / zero / saturated; BEV: contrast inside GT boxes vs background),
 *             hover readout (cell, value, world x,y or pixel u,v)
 *   bottom    thumbnail strip of every map of the frame, sequence chart (mean and contrast per frame, click = go to frame)
 * Backend: /api/x/featuremaps/ (ext/featuremaps.py) for the sequence statistics and the BEV contrast; everything else is
 * computed in the browser from the frame tensors, so mock mode works for the maps the mock provides.
 */
import { h, clear, fmt, isAbortError } from '../../core/util.js';
import { palette, rampRGB } from '../../core/colors.js';
import { BevCanvas } from '../../components/BevCanvas.js';
import { CameraView } from '../../components/CameraView.js';
import { applyGrid, gridKey, isSurround, layoutSwitch, onLayoutChange } from '../../components/cameraLayout.js';
import { createChart } from '../../components/charts.js';
import { card, empty, errorBox, kv, badge } from '../../components/ui.js';
import { frameBevItems, frameCameraBoxes, visibleObjects, featureMapUnderlay, pickTooltip } from '../../components/scene.js';
import { watchFrame, stateOverlay, nextEmpty, applyPick } from '../_shared.js';
import { featureMapsApi } from './featuremaps_api.js';
import {
  mapCatalog, pickDefaultMap, summarize, cameraGrid, cameraCellRect, cameraCellAt, bevGeometry, worldToBevCell, bevCellCenter, deltaReasonText,
  diffMaps, blockMean, multiscaleSet, prevIndex, sequenceSeries, slotFromX, cellReadout, SCALING_NOTE, DELTA_NOTE,
} from './featuremaps_logic.js';

/** @typedef {import('../registry.js').AppContext} AppContext */
/** @typedef {import('../../api/data.js').FrameBundle} FrameBundle */
/** @typedef {import('./featuremaps_logic.js').MapMeta} MapMeta */

const MODES = [
  { value: 'overlay', label: 'Overlay', title: 'The map over the BEV / camera image' },
  { value: 'map', label: 'Map only', title: 'The map alone, opaque' },
  { value: 'delta', label: 'Δ previous frame', title: DELTA_NOTE },
  { value: 'multi', label: 'Multiscale', title: 'All maps of the selected sensor side by side' },
];

/**
 * RGBA pixels of a u8 map through the colour ramp. `bev`: screen orientation (+x up, +y left), else image orientation.
 * @param {ArrayLike<number>} u8 @param {number} H @param {number} W @param {{bev?: boolean, vmax?: number, alpha?: 'ramp' | 'opaque'}} [o]
 */
function mapPixels(u8, H, W, o = {}) {
  const vmax = o.vmax && o.vmax > 0 ? o.vmax : 255;
  const img = new Uint8ClampedArray(W * H * 4);
  for (let i = 0; i < H; i++) {
    for (let j = 0; j < W; j++) {
      const v = Math.min(1, u8[i * W + j] / vmax);
      const px = o.bev ? W - 1 - j : j;
      const py = o.bev ? H - 1 - i : i;
      const k = (py * W + px) * 4;
      const [r, g, b] = rampRGB(v);
      img[k] = r; img[k + 1] = g; img[k + 2] = b;
      img[k + 3] = o.alpha === 'opaque' ? 255 : Math.round(255 * Math.min(1, 0.15 + v));
    }
  }
  return img;
}

/**
 * Offscreen canvas holding the coloured map (W x H canvas pixels).
 * @param {ArrayLike<number>} u8 @param {number} H @param {number} W @param {{bev?: boolean, vmax?: number, alpha?: 'ramp' | 'opaque'}} [o]
 */
function mapCanvas(u8, H, W, o = {}) {
  const c = document.createElement('canvas');
  c.width = W;
  c.height = H;
  const g = c.getContext('2d');
  if (g) g.putImageData(new ImageData(mapPixels(u8, H, W, o), W, H), 0, 0);
  return c;
}

/**
 * Display canvas for a map (thumbnail / multiscale), scaled to `w` x `h` CSS px, nearest neighbour.
 * @param {HTMLCanvasElement} src @param {number} w @param {number} hh @param {string} [title]
 */
function displayCanvas(src, w, hh, title) {
  const c = /** @type {HTMLCanvasElement} */ (h('canvas', { class: 'fm-canvas', width: String(Math.round(w)), height: String(Math.round(hh)), title: title || null }));
  const g = /** @type {CanvasRenderingContext2D} */ (c.getContext('2d'));
  g.imageSmoothingEnabled = false;
  g.fillStyle = palette().bg;
  g.fillRect(0, 0, c.width, c.height);
  g.drawImage(src, 0, 0, c.width, c.height);
  return c;
}

/**
 * @param {HTMLElement} root
 * @param {AppContext} ctx
 */
export function mount(root, ctx) {
  const ts = ctx.tabState('featuremaps');
  ts.map = ts.map ?? null;
  ts.mode = ts.mode ?? 'overlay';
  ts.opacity = ts.opacity ?? 0.55;
  ts.gt = ts.gt ?? true;
  const apiMode = ctx.client.mode === 'api';
  /** @type {FrameBundle | null} */
  let bundle = null;
  /** @type {ReturnType<typeof mapCatalog> | null} */
  let cat = null;
  /** @type {{key: string, data: ReturnType<typeof diffMaps>, prevIndex: number, reason: 'missing' | 'error' | 'shape' | null, prev?: any} | null} */
  let delta = null;
  /** @type {{kind: string, bev?: BevCanvas, cam?: CameraView, cams?: CameraView[], key?: string} | null} */
  let view = null;
  /** @type {{i: number, j: number} | null} */
  let hover = null;
  /** @type {AbortController | null} */
  let seqCtl = null;
  let seqKey = '';
  let disposed = false;

  const toolbarHost = h('div', { class: 'tab-toolbar fm-toolbar' });
  const viewHost = h('div', { class: 'fm-view panel' });
  const sideHost = h('div', { class: 'fm-side' });
  const stripHost = h('div', { class: 'fm-strip-host' });
  const seqHost = h('div', { class: 'fm-seq-host' });
  const body = h('div', { class: 'tab-body tab-scroll fm-body' },
    h('div', { class: 'fm-main' }, viewHost, sideHost), stripHost, seqHost);
  root.append(h('div', { class: 'tab featuremaps' }, toolbarHost, body));
  const overlay = stateOverlay(body, () => watcher.reload(), () => nextEmpty(ctx, 'capture'));

  const setView = (/** @type {typeof view} */ v) => {
    if (view) {
      if (view.bev) view.bev.destroy();
      if (view.cam) view.cam.destroy();
      if (view.cams) view.cams.forEach((c) => c.destroy());
    }
    clear(viewHost);
    view = v;
  };

  /** @returns {MapMeta | null} */
  const selected = () => (cat ? cat.maps.find((m) => m.id === ts.map) || null : null);

  /** Current u8 data of a map (diff in delta mode). @param {MapMeta} m */
  const currentData = (m) => {
    if (ts.mode === 'delta') return delta && delta.data ? delta.data.diff : null;
    return bundle && bundle.tensors ? bundle.tensors.get(m.name) : null;
  };

  // ---------------------------------------------------------------- toolbar
  const renderToolbar = () => {
    clear(toolbarHost);
    if (!cat) return;
    const c = cat;
    const groups = c.groups.map((g) => h('span', { class: 'field fm-group' },
      h('span', { class: 'fb-label' }, g.label),
      h('div', { class: 'seg', role: 'radiogroup', 'aria-label': `${g.label} feature maps` },
        g.maps.map((m) => {
          const missing = m.present === false || !!m.problem;
          return h('button', {
            class: `seg-btn ${m.id === ts.map ? 'on' : ''}`, role: 'radio', 'aria-checked': m.id === ts.map ? 'true' : 'false',
            disabled: missing, title: m.problem ? m.problem : missing ? `${m.name}: listed in the manifest but not stored in this frame` : `${m.name}${m.shape ? ` [${m.shape.join(' x ')}]` : ''}${m.stride ? ` · stride ${m.stride}` : ''}`,
            onclick: () => select(m.id),
          }, m.sensor && g.kind === 'camera' ? `${m.sensor} s${m.stride ?? '?'}` : m.id);
        }))));
    const opacity = /** @type {HTMLInputElement} */ (h('input', {
      type: 'range', min: '0.1', max: '1', step: '0.05', value: String(ts.opacity), 'aria-label': 'Overlay opacity', class: 'fm-opacity',
      disabled: ts.mode === 'map' || ts.mode === 'multi',
    }));
    opacity.addEventListener('input', () => { ts.opacity = Number(opacity.value); renderView(); });
    toolbarHost.append(
      ...groups,
      h('span', { class: 'field' }, h('span', { class: 'fb-label' }, 'Mode'),
        h('div', { class: 'seg', role: 'radiogroup', 'aria-label': 'View mode' }, MODES.map((m) => h('button', {
          class: `seg-btn ${m.value === ts.mode ? 'on' : ''}`, role: 'radio', 'aria-checked': m.value === ts.mode ? 'true' : 'false', title: m.title,
          onclick: () => { ts.mode = m.value; renderToolbar(); renderAll(); },
        }, m.label)))),
      h('label', { class: 'field' }, h('span', { class: 'fb-label' }, 'Opacity'), opacity),
      h('label', { class: 'field', title: 'Ground-truth boxes over the map (Overlay and Δ modes)' },
        h('input', { type: 'checkbox', checked: ts.gt, onchange: (/** @type {Event} */ e) => { ts.gt = /** @type {HTMLInputElement} */ (e.target).checked; renderView(); } }),
        h('span', null, 'GT boxes')),
      (bundle && ts.mode !== 'multi' && selected()?.kind === 'camera' && layoutSwitch(bundle.frame.cameras, 'Only the camera of the selected map')) || '',
    );
  };

  /** @param {string} id */
  const select = (id) => {
    ts.map = id;
    hover = null;
    renderToolbar();
    renderAll();
  };

  // ---------------------------------------------------------------- main view
  const bevUnderlayFromData = (/** @type {MapMeta} */ m, /** @type {ArrayLike<number>} */ data, /** @type {number} */ alpha, /** @type {number} */ vmax, /** @type {boolean} */ opaque = false) => {
    const [H, W] = /** @type {number[]} */ (m.shape);
    const off = mapCanvas(data, H, W, { bev: true, vmax, alpha: opaque ? 'opaque' : 'ramp' });
    const r = /** @type {FrameBundle} */ (bundle).model.bevRange;
    const g = bevGeometry(m, r, H, W);
    return (/** @type {CanvasRenderingContext2D} */ c, /** @type {BevCanvas} */ bev) => {
      const [x0, y0] = bev.w2s(g.x0 + H * g.cx, g.y0 + W * g.cy);
      const [x1, y1] = bev.w2s(g.x0, g.y0);
      c.globalAlpha = alpha;
      c.imageSmoothingEnabled = false;
      c.drawImage(off, x0, y0, x1 - x0, y1 - y0);
      c.globalAlpha = 1;
      if (hover && hover.i < H && hover.j < W) {
        const [ax, ay] = bev.w2s(g.x0 + (hover.i + 1) * g.cx, g.y0 + (hover.j + 1) * g.cy);
        const [bx, by] = bev.w2s(g.x0 + hover.i * g.cx, g.y0 + hover.j * g.cy);
        c.strokeStyle = palette().select;
        c.lineWidth = 1.5;
        c.strokeRect(ax, ay, bx - ax, by - ay);
      }
    };
  };

  const renderBev = (/** @type {FrameBundle} */ b, /** @type {MapMeta} */ m) => {
    if (!view || view.kind !== 'bev' || !view.bev) {
      setView({ kind: 'bev' });
      const bev = new BevCanvas(viewHost, {
        onPick: (p) => applyPick(ctx, bundle, p),
        tooltip: (p) => (bundle ? pickTooltip(bundle, p) : null),
        onViewChange: (v) => { ts.view = v; },
        ariaLabel: 'Feature map in bird’s-eye view',
      });
      bev.range = b.model.bevRange;
      if (ts.view) bev.setView(ts.view, { silent: true });
      else bev.fit();
      bev.canvas.addEventListener('mousemove', (e) => {
        const mm = selected();
        const data = mm ? currentData(mm) : null;
        if (!mm || !data || !bundle || !mm.shape) return;
        const r = bev.canvas.getBoundingClientRect();
        const [x, y] = bev.s2w(e.clientX - r.left, e.clientY - r.top);
        const cell = worldToBevCell(mm, bundle.model.bevRange, mm.shape[0], mm.shape[1], x, y);
        setHover(cell ? { i: cell[0], j: cell[1] } : null);
        bev.requestDraw();
      });
      bev.canvas.addEventListener('mouseleave', () => { setHover(null); bev.requestDraw(); });
      /** @type {any} */ (view).bev = bev;
    }
    const bev = /** @type {BevCanvas} */ (view.bev);
    const data = currentData(m);
    if (!data || !m.shape) { bev.opts.underlay = undefined; bev.setItems([]); return; }
    /** @type {((c: CanvasRenderingContext2D, bv: BevCanvas) => void) | undefined} */
    let fn;
    if (ts.mode === 'delta') {
      const vmax = delta && delta.data ? Math.max(16, delta.data.max_abs) : 255;
      fn = bevUnderlayFromData(m, data, ts.opacity, vmax);
    } else if (ts.mode === 'map') {
      fn = bevUnderlayFromData(m, data, 1, 255, true);
    } else {
      fn = featureMapUnderlay(b, m.name, Math.round(ts.opacity * 20) / 20);
    }
    const hoverFn = fn && ts.mode !== 'delta' && ts.mode !== 'map' ? withBevHover(fn, m, b) : fn;
    bev.opts.underlay = hoverFn;
    bev.setItems(ts.gt && ts.mode !== 'map' ? frameBevItems(b, ctx.store.getState(), { dets: [], gts: visibleObjects(b, ctx.store.getState()).gts, dupLinks: false }) : []);
    bev.setHud(`${b.seq} · frame ${b.index} · ${m.name}${ts.mode === 'delta' ? ' · Δ previous frame' : ''}`);
    bev.requestDraw();
  };

  /** Adds the hovered-cell outline to the shared scene underlay. */
  const withBevHover = (/** @type {(c: CanvasRenderingContext2D, bv: BevCanvas) => void} */ fn, /** @type {MapMeta} */ m, /** @type {FrameBundle} */ b) => (/** @type {CanvasRenderingContext2D} */ c, /** @type {BevCanvas} */ bev) => {
    fn(c, bev);
    if (!hover || !m.shape || hover.i >= m.shape[0] || hover.j >= m.shape[1]) return;
    const g = bevGeometry(m, b.model.bevRange, m.shape[0], m.shape[1]);
    const [ax, ay] = bev.w2s(g.x0 + (hover.i + 1) * g.cx, g.y0 + (hover.j + 1) * g.cy);
    const [bx, by] = bev.w2s(g.x0 + hover.i * g.cx, g.y0 + hover.j * g.cy);
    c.strokeStyle = palette().select;
    c.lineWidth = 1.5;
    c.strokeRect(ax, ay, bx - ax, by - ay);
  };

  const renderCamera = (/** @type {FrameBundle} */ b, /** @type {MapMeta} */ m) => {
    const cam = (b.frame.cameras || []).find((/** @type {any} */ c) => c.id === m.sensor);
    if (!cam) {
      setView(null);
      viewHost.append(empty(`Frame ${b.index} lists no camera "${m.sensor}"`, 'The map is stored but its camera is not part of this frame.'));
      return;
    }
    if (isSurround(b.frame.cameras)) { renderSurround(b, m); return; }
    if (!view || view.kind !== 'camera' || !view.cam) {
      setView({ kind: 'camera' });
      const cv = cameraView(viewHost);
      /** @type {any} */ (view).cam = cv;
    }
    drawCamera(/** @type {CameraView} */ (view.cam), b, m, cam, currentData(m), ts.mode === 'delta' && delta && delta.data ? delta.data.max_abs : null);
  };

  /** Camera view with picking and the cell readout of the selected map. @param {HTMLElement} host @param {() => void} [onClickTitle] */
  const cameraView = (host, onClickTitle) => {
    const cv = new CameraView(host, { onPick: (p) => applyPick(ctx, bundle, p), onClickTitle });
    cv.canvas.addEventListener('mousemove', (e) => {
      const mm = selected();
      if (!mm || !mm.shape || !currentData(mm) || !cv.cam || cv.cam.id !== mm.sensor) return;
      const r = cv.canvas.getBoundingClientRect();
      const cell = cameraCellAt({ stride: mm.stride, shape: mm.shape }, cv.cam.image_size, (e.clientX - r.left) / cv.scale, (e.clientY - r.top) / cv.scale);
      setHover(cell ? { i: cell[0], j: cell[1] } : null);
      cv.requestDraw();
    });
    cv.canvas.addEventListener('mouseleave', () => { setHover(null); cv.requestDraw(); });
    return cv;
  };

  /** The map drawn on a camera of the surround grid: the selected one, else that camera's map with the closest stride. @param {string} camId @returns {MapMeta | null} */
  const mapForCamera = (camId) => {
    const m = selected();
    if (!m || !cat || camId === m.sensor) return m;
    const off = (/** @type {MapMeta} */ x) => Math.abs((x.stride || 0) - (m.stride || 0));
    return cat.maps.filter((x) => x.kind === 'camera' && x.sensor === camId && x.present !== false && !!x.shape).sort((a, b) => off(a) - off(b))[0] || null;
  };

  /**
   * Every camera of the frame in its place, each with its own map (closest stride to the selected one). A title click selects that map.
   * @param {FrameBundle} b @param {MapMeta} m
   */
  const renderSurround = (b, m) => {
    const cams = /** @type {any[]} */ (b.frame.cameras);
    const key = gridKey(cams);
    if (!view || view.kind !== 'surround' || view.key !== key) {
      setView(null);
      const grid = h('div', { class: 'cam-grid' });
      const { place } = applyGrid(grid, cams);
      viewHost.append(grid);
      view = { kind: 'surround', key, cams: cams.map((c) => {
        const cv = cameraView(grid, () => { const x = mapForCamera(c.id); if (x) select(x.id); });
        place(cv.root, c.id);
        return cv;
      }) };
    }
    /** @type {CameraView[]} */ (view.cams).forEach((cv, i) => {
      const mm = mapForCamera(cams[i].id);
      let data = mm && b.tensors ? b.tensors.get(mm.name) : null;
      let vmax = null;
      if (ts.mode === 'delta' && mm) {
        const d = mm.id === m.id ? delta && delta.data : deltaOf(b, mm);
        data = d ? d.diff : null;
        vmax = d ? d.max_abs : null;
      }
      drawCamera(cv, b, mm, cams[i], data, vmax);
    });
  };

  /** Δ of another camera's map against the previous frame the selected map's Δ already loaded. @param {FrameBundle} b @param {MapMeta} mm */
  const deltaOf = (b, mm) => {
    const prev = delta && delta.prev && delta.prev.has(mm.name) ? delta.prev : null;
    const cur = b.tensors ? b.tensors.get(mm.name) : null;
    if (!prev || !cur || String(prev.shape(mm.name)) !== String(mm.shape)) return null;
    return diffMaps(cur, prev.get(mm.name));
  };

  /**
   * One camera: image, map (null = none stored), GT boxes, hovered cell.
   * @param {CameraView} cv @param {FrameBundle} b @param {MapMeta | null} m @param {any} cam @param {ArrayLike<number> | null | undefined} data @param {number | null} deltaMax
   */
  const drawCamera = (cv, b, m, cam, data, deltaMax) => {
    const shape = m ? m.shape : null;
    const grid = m && shape ? cameraGrid({ stride: m.stride, shape }, cam.image_size) : null;
    cv.setCamera(cam, ctx.client.artifactUrl(b.run, cam.image), m ? `${m.name}${grid && grid.scaled ? ' · scaled to image' : ''}${ts.mode === 'delta' ? (data ? ' · Δ previous frame' : ' · no Δ') : ''}` : 'no map');
    if (m && data && shape && grid) {
      const [H, W] = shape;
      const vmax = deltaMax !== null ? Math.max(16, deltaMax) : 255;
      const off = mapCanvas(data, H, W, { vmax, alpha: ts.mode === 'map' ? 'opaque' : 'ramp' });
      const alpha = ts.mode === 'map' ? 1 : ts.opacity;
      cv.setUnderlay((g) => {
        g.globalAlpha = alpha;
        g.imageSmoothingEnabled = false;
        g.drawImage(off, 0, 0, W, H, 0, 0, W * grid.sx, H * grid.sy);
        g.globalAlpha = 1;
        if (hover && m.id === ts.map && hover.i < H && hover.j < W) {
          const r = cameraCellRect({ stride: m.stride, shape }, cam.image_size, hover.i, hover.j);
          if (r) {
            g.strokeStyle = palette().select;
            g.lineWidth = 2 / cv.scale;
            g.strokeRect(r.u0, r.v0, r.u1 - r.u0, r.v1 - r.v0);
          }
        }
      });
    } else cv.setUnderlay(null);
    const s = ctx.store.getState();
    cv.setBoxes(ts.gt && ts.mode !== 'map' ? frameCameraBoxes(b, s, { dets: [], gts: visibleObjects(b, s).gts }) : []);
  };

  /** Multiscale: every map of the selected sensor, plus the finer maps pooled onto the coarsest grid. @param {FrameBundle} b @param {MapMeta} m */
  const renderMulti = (b, m) => {
    setView({ kind: 'multi' });
    const same = /** @type {ReturnType<typeof mapCatalog>} */ (cat).maps.filter((x) => x.sensor === m.sensor && x.kind === m.kind && x.present !== false && x.shape);
    const set = multiscaleSet(same);
    const wrap = h('div', { class: 'fm-multi' });
    const T = /** @type {NonNullable<FrameBundle['tensors']>} */ (b.tensors);
    const bev = m.kind === 'bev';
    const box = bev ? { w: 150, h: 300 } : { w: 300, h: 170 };
    for (const { map, factor } of set) {
      const [H, W] = /** @type {number[]} */ (map.shape);
      const data = T.get(map.name);
      if (!data) continue;
      const fig = h('figure', { class: 'fm-fig' }, displayCanvas(mapCanvas(data, H, W, { bev, alpha: 'opaque' }), box.w, box.h, `${map.name} [${H} x ${W}]`),
        h('figcaption', null, `${map.id} · ${H} x ${W}${map.stride ? ` · stride ${map.stride}` : ''}`));
      wrap.append(fig);
      if (factor && factor > 1) {
        const p = blockMean(data, H, W, factor);
        wrap.append(h('figure', { class: 'fm-fig' }, displayCanvas(mapCanvas(p.data, p.h, p.w, { bev, alpha: 'opaque' }), box.w, box.h, `${map.name} pooled x${factor}`),
          h('figcaption', null, `${map.id} pooled ×${factor} → ${p.h} x ${p.w}`)));
      }
    }
    viewHost.append(set.length > 1 ? wrap : h('div', null, wrap, h('div', { class: 'hint fm-note' }, `${m.sensor} has a single stored map; nothing to compare across scales.`)),
      h('div', { class: 'hint fm-note' }, 'Each map is min-max scaled on its own, so brightness compares shape, not magnitude. Pooled copies use the mean over blocks of the finer grid.'));
  };

  /** Map of an undeclared tensor (no kind / sensor): plain grid, no geometry. @param {MapMeta} m */
  const renderPlain = (m) => {
    const [H, W] = /** @type {number[]} */ (m.shape);
    const data = currentData(m);
    setView({ kind: 'plain' });
    if (!data) return;
    const scale = Math.max(1, Math.min(24, Math.floor(480 / Math.max(H, W))));
    const c = displayCanvas(mapCanvas(data, H, W, { alpha: 'opaque', vmax: ts.mode === 'delta' && delta && delta.data ? Math.max(16, delta.data.max_abs) : 255 }), W * scale, H * scale, `${m.name} [${H} x ${W}]`);
    c.addEventListener('mousemove', (e) => {
      const r = c.getBoundingClientRect();
      setHover({ i: Math.min(H - 1, Math.floor(((e.clientY - r.top) / r.height) * H)), j: Math.min(W - 1, Math.floor(((e.clientX - r.left) / r.width) * W)) });
    });
    c.addEventListener('mouseleave', () => setHover(null));
    viewHost.append(h('div', { class: 'fm-plain' }, c, h('div', { class: 'hint fm-note' }, `${m.name} is not declared in the manifest (no sensor or kind): shown as a plain grid, without geometry.`)));
  };

  /** Small note over the view (Δ state). @param {string | null} text */
  const setNote = (text) => {
    const old = viewHost.querySelector('.fm-delta-note');
    if (old) old.remove();
    if (text) viewHost.append(h('div', { class: 'fm-delta-note hint' }, text));
  };

  const deltaKey = (/** @type {FrameBundle} */ b, /** @type {MapMeta} */ m) => `${b.run}/${b.seq}/${b.index}/${m.id}`;
  /** True while the previous frame's tensors for the Δ view are still loading (the old view stays). */
  const deltaPending = () => {
    const b = bundle;
    const m = selected();
    if (!b || !m || ts.mode !== 'delta' || !m.shape) return false;
    return prevIndex(b.manifest, b.seq, b.index) !== null && !(delta && delta.key === deltaKey(b, m));
  };

  const renderView = () => {
    const b = bundle;
    const m = selected();
    if (!b || !m) return;
    if (!b.tensors || m.present === false || !m.shape) {
      setView(null);
      viewHost.append(empty(m.problem ? `${m.name} cannot be shown` : b.tensors ? `${m.name} is not stored in this frame` : 'No tensors for this frame', m.problem || b.tensorError || 'Feature maps need capture level full.'));
      return;
    }
    if (ts.mode === 'multi') { setNote(null); return renderMulti(b, m); }
    if (ts.mode === 'delta') {
      const pi = prevIndex(b.manifest, b.seq, b.index);
      if (pi === null) {
        setView(null);
        viewHost.append(empty(deltaReasonText('none', null, m.name), DELTA_NOTE));
        return;
      }
      if (!delta || delta.key !== deltaKey(b, m)) {      // loading: keep the current view, only say so
        setNote(`loading Δ vs frame ${pi}…`);
        return;
      }
      if (!delta.data) {
        setView(null);
        viewHost.append(empty(deltaReasonText(delta.reason, pi, m.name), DELTA_NOTE));
        return;
      }
    }
    if (m.kind === 'bev') renderBev(b, m);
    else if (m.kind === 'camera' && m.sensor) renderCamera(b, m);
    else renderPlain(m);
    setNote(ts.mode === 'delta' && delta && delta.data ? `Δ vs frame ${delta.prevIndex}: ${DELTA_NOTE}.` : null);
  };

  // ---------------------------------------------------------------- side: statistics, hover
  const hoverEl = h('div', { class: 'fm-hover mono', 'aria-live': 'polite' }, 'Hover the map for a cell readout.');
  const setHover = (/** @type {{i: number, j: number} | null} */ cell) => {
    hover = cell;
    const m = selected();
    const data = m ? currentData(m) : null;
    if (cell && m && m.shape && (cell.i >= m.shape[0] || cell.j >= m.shape[1])) { hover = null; cell = null; }
    if (!cell || !m || !data || !m.shape) { hoverEl.textContent = 'Hover the map for a cell readout.'; return; }
    const [H, W] = m.shape;
    const v = data[cell.i * W + cell.j];
    /** @type {any} */ let where = null;
    if (m.kind === 'bev' && bundle) {
      const [x, y] = bevCellCenter(m, bundle.model.bevRange, H, W, cell.i, cell.j);
      where = { x, y };
    } else if (m.kind === 'camera') {
      const cam = bundle ? (bundle.frame.cameras || []).find((/** @type {any} */ c) => c.id === m.sensor) : null;
      where = cam ? cameraCellRect({ stride: m.stride, shape: m.shape }, cam.image_size, cell.i, cell.j) : null;
    }
    hoverEl.textContent = cellReadout({ kind: m.kind, id: m.id }, cell.i, cell.j, v, where) + (ts.mode === 'delta' ? ' (|Δ|)' : '');
  };

  /** @type {any} */
  let histChart = null;
  const renderSide = () => {
    if (histChart) histChart.destroy();
    clear(sideHost);
    histChart = null;
    const m = selected();
    const data = m ? currentData(m) : null;
    if (!bundle || !m || !data || !m.shape) {
      sideHost.append(card('Statistics', empty('No map selected'), { subtitle: 'fm.*' }));
      return;
    }
    const [H, W] = m.shape;
    const s = summarize(data);
    const rows = /** @type {Array<[string, any]>} */ ([
      ['shape', `${H} x ${W}${m.stride ? ` · stride ${m.stride}` : ''}${m.cellM ? ` · ${m.cellM} m cells` : ''}`],
      ['mean', fmt(s.mean, 1)], ['median / p95', `${s.p50} / ${s.p95}`], ['max', s.max],
      ['zero cells', `${fmt(/** @type {number} */ (s.zero_frac) * 100, 1)} %`], ['saturated (≥250)', `${fmt(/** @type {number} */ (s.sat_frac) * 100, 1)} %`],
    ]);
    if (ts.mode === 'delta' && delta && delta.data) {
      rows.push(['mean |Δ|', fmt(delta.data.mean_abs, 2)], ['changed (≥16)', `${fmt(delta.data.changed_frac * 100, 1)} %`], ['vs frame', delta.prevIndex]);
    }
    const contrastEl = h('div', { class: 'fm-contrast hint' });
    if (m.kind === 'bev' && ts.mode !== 'delta') contrastEl.textContent = apiMode ? 'GT contrast: loading…' : 'GT contrast needs the backend.';
    const histHost = h('div', { class: 'fm-hist' });
    sideHost.append(
      card(m.name, [kv(rows), histHost, contrastEl, hoverEl], { subtitle: ts.mode === 'delta' ? 'Δ previous frame' : 'this frame', kind: 'observation' }),
      h('div', { class: 'hint fm-note' }, SCALING_NOTE + '.'),
    );
    histChart = createChart(histHost, 'bar', {
      labels: s.hist16.map((_, k) => String(k * 16)),
      series: [{ name: 'cells', values: s.hist16 }], fmt: (/** @type {number} */ v) => String(Math.round(v)),
    }, { height: 110, title: 'value histogram (16 bins)' });
    if (m.kind === 'bev' && ts.mode !== 'delta' && apiMode) loadContrast(m, contrastEl);
  };

  /** @param {MapMeta} m @param {HTMLElement} el */
  const loadContrast = (m, el) => {
    const b = bundle;
    if (!b) return;
    featureMapsApi(ctx.client.base || '').frameStats(b.run, b.seq, b.index, [m.id]).then((resp) => {
      if (disposed || bundle !== b || selected() !== m) return;
      const st = (resp.maps || [])[0];
      if (!st || st.contrast === null || st.contrast === undefined) {
        el.textContent = st && st.n_gt_cells === 0 ? 'No GT box covers a cell of this map in this frame.' : 'GT contrast unavailable.';
        return;
      }
      clear(el);
      el.append(badge(`contrast ${fmt(st.contrast, 2)}×`, st.contrast >= 1.5 ? 'tp' : 'warn', 'mean inside non-ignored GT boxes / mean elsewhere'),
        ` in-GT mean ${fmt(st.in_gt_mean, 1)} (${st.n_gt_cells} cells) vs background ${fmt(st.bg_mean, 1)}`);
    }).catch((err) => { if (!disposed) el.textContent = `GT contrast unavailable (${err && err.message ? err.message : err}).`; });
  };

  // ---------------------------------------------------------------- thumbnails
  const renderStrip = () => {
    clear(stripHost);
    if (!cat || !bundle || !bundle.tensors) return;
    const T = bundle.tensors;
    const tiles = cat.maps.map((m) => {
      const data = m.present && m.shape ? T.get(m.name) : null;
      const on = m.id === ts.map;
      if (!data || !m.shape) {
        return h('button', { class: 'fm-tile fm-tile-missing', disabled: true, title: m.problem || `${m.name}: not stored in this frame` }, h('div', { class: 'fm-tile-miss' }, m.problem ? 'not a u8 map' : 'no tensor'), h('div', { class: 'fm-tile-cap' }, m.id));
      }
      const [H, W] = m.shape;
      const bev = m.kind === 'bev';
      const cw = bev ? 48 : 120;
      const ch = bev ? 100 : 68;
      return h('button', { class: `fm-tile ${on ? 'on' : ''}`, 'aria-pressed': on ? 'true' : 'false', title: `${m.name} [${H} x ${W}]`, onclick: () => select(m.id) },
        displayCanvas(mapCanvas(data, H, W, { bev, alpha: 'opaque' }), cw, ch), h('div', { class: 'fm-tile-cap' }, m.id));
    });
    stripHost.append(card('All maps in this frame', h('div', { class: 'fm-strip' }, tiles), { subtitle: 'click to select · each min-max scaled per frame' }));
  };

  // ---------------------------------------------------------------- sequence chart
  const renderSeq = () => {
    const m = selected();
    const b = bundle;
    if (!b || !m) { if (seqCtl) seqCtl.abort(); if (seqChart) seqChart.chart.destroy(); seqChart = null; clear(seqHost); seqKey = ''; return; }
    const seqDef = b.manifest && b.manifest.sequences ? b.manifest.sequences.find((/** @type {any} */ x) => x.id === b.seq) : null;
    const key = `${b.run}/${b.seq}/${m.id}/${seqDef ? seqDef.frames.length : 0}`;   // a growing run refreshes
    if (key === seqKey && seqHost.firstChild) { highlightSeq(); return; }
    seqKey = key;
    if (seqCtl) seqCtl.abort();
    if (seqChart) seqChart.chart.destroy();
    seqChart = null;
    clear(seqHost);
    if (!apiMode) {
      seqHost.append(card('Over the sequence', h('div', { class: 'hint' }, 'The sequence statistics need the backend (not available in mock mode).'), { subtitle: m.name }));
      return;
    }
    const body = h('div', { class: 'fm-seq' }, h('div', { class: 'hint' }, 'Computing statistics over the sequence…'));
    seqHost.append(card(`Over the sequence · ${m.name}`, body, { subtitle: 'per-frame mean and GT contrast · click a point to go to that frame' }));
    seqCtl = new AbortController();
    const mine = seqCtl;
    featureMapsApi(ctx.client.base || '').sequenceStats(b.run, b.seq, [m.id], 200).then((resp) => {
      if (disposed || mine.signal.aborted) return;
      clear(body);
      const ser = sequenceSeries(resp, m.id);
      if (!ser.index.length || ser.mean.every((v) => v === null)) {
        body.append(h('div', { class: 'hint' }, ser.errors ? `${m.name} is stored in ${ser.errors} sampled frame(s) but is not a u8 [H, W] map there, so no statistics.` : 'No frame of this sequence stores this map.'));
        return;
      }
      const hasContrast = ser.contrast.some((v) => v !== null);
      const spec = {
        xLabels: ser.index.map(String), series: [{ name: 'mean', values: ser.mean }],
        right: hasContrast ? [{ name: 'GT contrast ×', values: ser.contrast, color: palette().warn }] : undefined,
        yMin: 0, highlightX: undefined, fmt: (/** @type {number} */ v) => v.toFixed(0),
        fmtRight: (/** @type {number} */ v) => v.toFixed(1),
      };
      const chart = createChart(body, 'line', /** @type {any} */ (spec), { height: 150 });
      seqChart = { chart, spec, indices: ser.index, hasContrast };
      highlightSeq();
      const canvas = /** @type {HTMLCanvasElement} */ (chart.root.querySelector('canvas'));
      canvas.style.cursor = 'pointer';
      canvas.addEventListener('click', (e) => {
        const r = canvas.getBoundingClientRect();
        const slot = slotFromX(e.clientX - r.left, r.width, ser.index.length, hasContrast);
        const idx = ser.index[Math.round(slot)];
        if (idx !== undefined && idx !== ctx.store.getState().frame) ctx.navigate('featuremaps', { frame: idx });
      });
      if (resp.sampled) body.append(h('div', { class: 'hint' }, `Sampled ${ser.index.length} of ${resp.frames_total} frames.`));
    }).catch((err) => {
      if (disposed || isAbortError(err)) return;
      if (seqKey === key && !(err && err.status >= 400 && err.status < 500)) seqKey = '';   // retry after 5xx / network errors only
      clear(body);
      body.append(errorBox(err));
    });
  };
  /** @type {{chart: any, spec: any, indices: number[], hasContrast: boolean} | null} */
  let seqChart = null;
  /** Mark the current frame (the nearest sampled one) from the live bundle, not from the request's frame. */
  const highlightSeq = () => {
    if (!seqChart || !bundle) return;
    const cur = bundle.index;
    let best = -1;
    seqChart.indices.forEach((ix, k) => { if (best < 0 || Math.abs(ix - cur) < Math.abs(/** @type {number[]} */ (seqChart).indices[best] - cur)) best = k; });
    seqChart.spec.highlightX = best >= 0 ? best : undefined;
    seqChart.chart.update(seqChart.spec);
  };

  // ---------------------------------------------------------------- orchestration
  const ensureDelta = () => {
    const b = bundle;
    const m = selected();
    if (!b || !m || ts.mode !== 'delta' || !m.shape) return;
    const pi = prevIndex(b.manifest, b.seq, b.index);
    if (pi === null) { delta = null; return; }
    const key = deltaKey(b, m);
    if (delta && delta.key === key) return;
    /** @param {ReturnType<typeof diffMaps>} data @param {'missing' | 'error' | 'shape' | null} reason */
    const done = (data, reason, /** @type {any} */ prev = null) => {
      if (disposed || bundle !== b || selected() !== m || ts.mode !== 'delta') return;
      delta = { key, data, prevIndex: pi, reason, prev };
      renderAll(true);
    };
    ctx.data.tensors(b.run, b.seq, pi).then((T) => {
      const cur = b.tensors ? b.tensors.get(m.name) : null;
      const prev = T && T.has(m.name) ? T.get(m.name) : null;
      if (!T || !prev || !cur) return done(null, 'missing');
      const ps = T.shape(m.name);
      if (!ps || ps.join() !== /** @type {number[]} */ (m.shape).join()) return done(null, 'shape');
      return done(diffMaps(cur, prev), null, T);
    }).catch(() => done(null, 'error'));
  };

  /** @param {boolean} [fromDelta] */
  const renderAll = (fromDelta) => {
    if (!fromDelta) ensureDelta();
    renderView();
    if (!deltaPending()) renderSide();
    renderStrip();
    renderSeq();
  };

  const watcher = watchFrame(ctx, (b) => {
    bundle = b;
    cat = mapCatalog(b);
    hover = null;
    ts.map = pickDefaultMap(cat.maps, ts.map);
    renderToolbar();
    if (!cat.maps.length) {
      setView(null);
      clear(sideHost); clear(stripHost); clear(seqHost);
      seqKey = '';
      viewHost.append(empty('This run declares no feature maps', 'The manifest has no model.feature_maps; capture level full stores fm.* tensors.'));
      return;
    }
    if (!b.tensors || !cat.anyPresent) {
      setView(null);
      clear(sideHost); clear(stripHost); clear(seqHost);
      seqKey = '';
      viewHost.append(empty('No fm.* tensors in this frame', b.tensorError || 'The run declares feature maps, but this frame stored none (capture level full needed).'));
      return;
    }
    renderAll();
  }, { tensors: true, onState: (st, err) => overlay.set(st, err) });

  const offLayout = onLayoutChange(() => { if (cat && cat.maps.length) { renderToolbar(); renderView(); } });

  return {
    unmount() {
      disposed = true;
      offLayout();
      watcher.dispose();
      if (seqCtl) seqCtl.abort();
      setView(null);
      if (histChart) histChart.destroy();
      if (seqChart) seqChart.chart.destroy();
    },
  };
}
