// @ts-check
/**
 * Result layers, what is drawn (Sensor Player: camera, 3D and bird's-eye view). A model is a hue and a line style, a result is a shape:
 *   found      plain box of the model            false     box with a cross at its corner
 *   too low    thin, faint box                   label     neutral, thicker, with one pip per model above it
 *   not judged a label in dashes: no shown model evaluated the frame or covers the label
 *   pip        filled = found, half = a box under the score limit, ring = nothing, short bar = not evaluated or out of the range of the model
 * Overlapping boxes would become mud, so a label that every model found is one quiet neutral outline; the boxes of the models appear only where the
 * models differ, for the solo model and for the selected object (everything else steps back then).
 *
 * `buildScene` makes the boxes for the views of player.js and the marks (pips, crosses); `drawMarks` draws the marks over the boxes. No state.
 */
import { withAlpha } from '../../core/colors.js';
import { SLOT_COLORS, gtColor } from '../../core/colors.js';
import { boxCorners3d, boxCornersBev } from '../../core/geometry.js';
import { hull } from '../../components/ext/boxDraw.js';
import { BOX, LABEL, bitsOf, frameDraw, groupCover, hasBit, outOfRange, pairFacts, popcount } from './result_layers_logic.js';

export { SLOT_COLORS };
export const DASHES = /** @type {Record<string, number[] | undefined>} */ ({ solid: undefined, dashed: [7, 4], dotted: [2.5, 2.5], dashdot: [8, 3, 2, 3] });
export const NEUTRAL = { dark: '#eef2f7', light: '#27313f' };
/** The colour of the labels: the chosen one, else the neutral one. @param {'dark' | 'light'} theme */
export const gtInk = (theme) => gtColor(theme) || NEUTRAL[theme];

/** other: a ring with a dot, something is there but with the wrong class. @typedef {'full' | 'half' | 'empty' | 'other' | 'none'} PipState */
/** @typedef {{color: string, state: PipState}} Pip */
/** @typedef {{center: number[], size: number[], yaw: number, pips: Pip[], cross: string | null, slash: boolean, quiet: boolean, alpha: number, note?: string, counts?: string, far?: string[]}} Mark  note: words under the box, counts: its points,
 *   far: the colours of the models whose range it is out of */
/** @typedef {{kind: 'label' | 'cluster', ref: number}} Selection */

/** Pips of a label in the order of the layers. @param {import('./result_layers_logic.js').Evaluation} ev @param {number[]} layers @param {number} label @param {(i: number) => string} color @returns {Pip[]} */
export function labelPips(ev, layers, label, color) {
  return layers.map((i) => {
    const s = ev.layers[i].label[label];
    return { color: color(i), state: ev.layers[i].other[label] >= 0 ? 'other' : s === LABEL.HIT ? 'full' : s === LABEL.MISS_LOW ? 'half' : s === LABEL.MISS_NONE ? 'empty' : 'none' };
  });
}

/**
 * @param {Object} o
 * @param {import('./result_layers_logic.js').LayerSet} o.set @param {import('./result_layers_logic.js').Evaluation} o.ev
 * @param {number} o.mask layers that are shown @param {number} o.frame position in the frames of the recording
 * @param {'normal' | 'solo' | 'diff'} o.mode @param {number} [o.solo] @param {Selection | null} o.sel
 * @param {(label: number) => {center: number[], size: number[], yaw: number}} o.labelBox
 * @param {import('./result_layers_logic.js').Why | ''} [o.why] 'diff': only this kind
 * @param {{labels: Set<number>, clusters: Set<number>} | null} [o.only] only these objects, with the box of every model
 * @param {boolean} [o.gt] the labels and their marks @param {boolean} [o.pred] the boxes of the models and what they found
 * @param {boolean} [o.outside] the tag "out of range" @param {(label: number) => string} [o.counts] points of a label in words
 * @param {(i: number) => string} o.color @param {(i: number) => number[] | undefined} o.dash @param {'dark' | 'light'} o.theme
 */
export function buildScene({ set, ev, mask, frame, mode, solo, sel, labelBox, color, dash, theme, why = '', only = null, gt = true, pred = true, outside = false, counts = () => '' }) {
  /** @type {any[]} */ const bev = [];
  /** @type {any[]} */ const boxes = [];
  /** @type {any[]} */ const cam = [];
  /** @type {Mark[]} */ const marks = [];
  const shown = mode === 'solo' && solo !== undefined ? 1 << solo : mask;
  const layers = bitsOf(shown), g = set.labels, ink = NEUTRAL[theme];
  // one model: its boxes beside the labels. Several: where all agree only the label is drawn, or their boxes when the labels are off
  const draw = frameDraw(set, ev, mask, frame, mode, { solo, why, only, showHits: layers.length === 1 || !gt || !!only });
  if (!pred) draw.boxes = [];
  const away = (/** @type {boolean} */ mine) => (sel && !mine ? 0.3 : 1);

  /** @param {{center: number[], size: number[], yaw: number}} b @param {string} stroke @param {any} look */
  const put = (b, stroke, look) => {
    const one = { center: b.center, size: b.size, yaw: b.yaw, width: look.width, dash: look.dash, selected: !!look.selected, halo: true, pick: look.pick };
    bev.push({ ...one, kind: 'box', stroke, fill: look.fill, top: true, priority: look.priority || 0, heading: look.heading });
    boxes.push({ ...one, color: stroke, fill: look.body });
    cam.push({ ...one, color: stroke, width: look.width * (look.camera || 1) });
  };
  const poseOf = (/** @type {number} */ layer, /** @type {number} */ box) => {
    const b = set.layers[layer].box;
    return { center: [b.x[box], b.y[box], b.z[box]], size: [b.l[box], b.w[box], b.h[box]], yaw: b.yaw[box] };
  };
  /** @param {number} layer @param {number} box @param {number} status @param {any} pick @param {number} a */
  const putBox = (layer, box, status, pick, a) => {
    const c = color(layer), low = status === BOX.BELOW || status === BOX.OUT, k = low ? 0.5 * a : a;
    put(poseOf(layer, box), withAlpha(c, k), { width: low ? 1 : 2, dash: low ? [2, 3] : dash(layer), fill: status === BOX.FALSE ? withAlpha(c, 0.16 * a) : undefined,
      body: status === BOX.FALSE ? withAlpha(c, a) : undefined, pick, priority: 1 });
  };

  // ---------------------------------------------------------------- labels: the quiet ones first, so that a difference is never covered
  const loud = (/** @type {{state: string}} */ l) => l.state === 'some' || l.state === 'none';
  const labels = draw.labels.slice().sort((a, b) => Number(loud(a)) - Number(loud(b)));
  if (sel && sel.kind === 'label' && !labels.some((l) => l.label === sel.ref) && g.frame[sel.ref] === frame) labels.push(/** @type {any} */ ({ label: sel.ref, state: 'some' }));
  for (const l of labels) {
    const b = labelBox(l.label), mine = !!sel && sel.kind === 'label' && sel.ref === l.label, a = away(mine);
    if (!gt && !mine) continue;
    const quiet = (!loud(l) || !pred) && !mine;
    const under = l.state === 'some' && !mine && pred;         // a soft wide band, so that the line of the model on it keeps its hue and dash
    put(b, withAlpha(gtInk(theme), (quiet ? 0.5 : under ? 0.34 : 0.85) * a), { width: quiet ? 1.2 : under ? 4.4 : mine ? 1.4 : 2.2, selected: mine, dash: l.state === 'open' ? [4, 4] : undefined, pick: { type: 'layer', label: l.label }, priority: mine ? 2 : 0, heading: true, camera: quiet ? 1 : 0.8 });
    if (!pred) { const text = counts(l.label); if (text) marks.push({ ...b, pips: [], cross: null, slash: false, quiet, alpha: a, counts: text }); continue; }
    const named = [...new Set(layers.filter((i) => ev.layers[i].other[l.label] >= 0).map((i) => set.layers[i].box.cls[ev.layers[i].other[l.label]]))];
    const far = outside ? layers.filter((i) => ev.layers[i].label[l.label] === LABEL.UNSUPPORTED && outOfRange(set.layers[i], l.label, g.cls[l.label])).map(color) : [];
    marks.push({ ...b, far, pips: labelPips(ev, layers, l.label, color), cross: null, slash: l.state === 'none' && layers.length > 0 && !named.length, quiet, alpha: a,
      note: named.length ? `model: ${named.join(', ')} · GT: ${g.cls[l.label]}` : undefined, counts: counts(l.label) });
  }

  // ---------------------------------------------------------------- boxes of the models
  /** @type {Map<number, {boxes: {layer: number, box: number}[], mask: number}>} */
  const groups = new Map();
  for (const d of draw.boxes) {
    if (d.label >= 0) {
      const mine = !!sel && sel.kind === 'label' && sel.ref === d.label;
      if (!mine) putBox(d.layer, d.box, d.status, { type: 'layer', label: d.label }, away(false));
      continue;
    }
    const e = groups.get(d.cluster) || { boxes: [], mask: 0 };
    e.boxes.push({ layer: d.layer, box: d.box });
    e.mask |= 1 << d.layer;
    groups.set(d.cluster, e);
  }
  const listed = new Set(gt ? labels.map((l) => l.label) : []);
  for (const [cluster, e] of groups) {
    const mine = !!sel && sel.kind === 'cluster' && sel.ref === cluster, a = away(mine), pick = { type: 'layer', cluster };
    if (mine) continue;
    const best = e.boxes.reduce((p, q) => (set.layers[q.layer].box.score[q.box] > set.layers[p.layer].box.score[p.box] ? q : p));
    const cover = groupCover(set, draw.evalMask, { mask: e.mask, items: e.boxes });
    // a false box: one pip per model that has it, no ring for the others, which are right not to have it
    const pips = /** @type {Pip[]} */ (layers.filter((i) => set.labelFree || hasBit(e.mask, i)).map((i) => ({ color: color(i), state: !hasBit(cover, i) ? 'none' : hasBit(e.mask, i) ? 'full' : 'empty' })));
    const agreed = set.labelFree && e.mask === cover && popcount(e.mask) > 1;
    if (agreed) put(poseOf(best.layer, best.box), withAlpha(ink, 0.5 * a), { width: 1.2, pick });
    else for (const x of e.boxes) putBox(x.layer, x.box, set.labelFree ? BOX.HIT : BOX.FALSE, pick, a);
    // boxes with the wrong class on a drawn label: the label carries the mark, a click selects it
    const names = e.boxes.map((x) => ev.layers[x.layer].otherOf[x.box]);
    if (names.every((l) => listed.has(l))) { bev.slice(-e.boxes.length).concat(boxes.slice(-e.boxes.length), cam.slice(-e.boxes.length)).forEach((x) => { x.pick = { type: 'layer', label: names[0] }; }); continue; }
    marks.push({ ...poseOf(best.layer, best.box), pips: set.labelFree || e.boxes.length > 1 ? pips : [], cross: set.labelFree ? null : color(best.layer), slash: false, quiet: agreed, alpha: a });
  }

  // ---------------------------------------------------------------- the selected object: the box of every model, also those under the limit
  if (sel && pred) {
    const facts = pairFacts(set, ev, frame, sel.kind === 'label' ? { label: sel.ref } : { cluster: sel.ref });
    const members = facts.members.filter((m) => hasBit(shown, m.layer) && set.layers[m.layer].box.frame[m.box] === frame);
    const pick = sel.kind === 'label' ? { type: 'layer', label: sel.ref } : { type: 'layer', cluster: sel.ref };
    for (const m of members) putBox(m.layer, m.box, set.labelFree && m.status === BOX.FALSE ? BOX.HIT : m.status, pick, 1);
    if (sel.kind === 'cluster' && members.length) {
      const m = members.reduce((p, q) => (q.score > p.score ? q : p)), f = members.filter((x) => x.status === BOX.FALSE), at = f[0] || m;
      const cover = groupCover(set, draw.evalMask, { mask: f.reduce((n, x) => n | (1 << x.layer), 0), items: [at] });
      const pips = /** @type {Pip[]} */ ([]);
      for (const i of layers) {
        const x = members.find((y) => y.layer === i);
        if (x && (x.status === BOX.FALSE || x.status === BOX.BELOW)) pips.push({ color: color(i), state: x.status === BOX.FALSE ? 'full' : 'half' });
        else if (set.labelFree) pips.push({ color: color(i), state: hasBit(cover, i) ? 'empty' : 'none' });
      }
      marks.push({ ...poseOf(at.layer, at.box), cross: set.labelFree || !f.length ? null : color(at.layer), slash: false, quiet: false, alpha: 1, pips });
    }
  }
  return { bev, boxes, cam, marks, draw };
}

/** Outline of a mark in the bird's-eye view. @param {any} bv BevCanvas @returns {(m: Mark) => [number, number][] | null} */
export const bevOutline = (bv) => (m) => boxCornersBev(m.center, m.size, m.yaw).map(([x, y]) => bv.w2s(x, y));

/** Outline of a mark in a projected view, null when a corner is behind the camera. @param {(p: number[]) => [number, number] | null} project @returns {(m: Mark) => [number, number][] | null} */
export const boxOutline = (project) => (m) => {
  const ps = boxCorners3d(m.center, m.size, m.yaw).map((c) => project(c));
  return ps.every(Boolean) ? hull(/** @type {[number, number][]} */ (ps)) : null;
};

/**
 * Close-up of the selected object from above, turned so that it heads to the right: how far the boxes are apart, which the views are too far away for.
 * @param {HTMLCanvasElement} canvas @param {{width: number, height: number, theme: 'dark' | 'light', bg: string, dim: string,
 *   labels: {box: {center: number[], size: number[], yaw: number}, mine: boolean}[], models: {box: {center: number[], size: number[], yaw: number}, color: string, dash?: number[], low: boolean}[]}} o
 */
export function drawCloseup(canvas, { width, height, theme, bg, dim, labels, models }) {
  const c = /** @type {CanvasRenderingContext2D} */ (canvas.getContext('2d')), dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  Object.assign(canvas.style, { width: `${width}px`, height: `${height}px` });
  const mine = labels.find((l) => l.mine), base = mine ? mine.box : models[0] && models[0].box;
  if (!base) return;
  const cos = Math.cos(base.yaw), sin = Math.sin(base.yaw), all = [...(mine ? [mine.box] : []), ...models.map((m) => m.box), ...(mine ? [] : labels.map((l) => l.box).filter((b) => Math.hypot(b.center[0] - base.center[0], b.center[1] - base.center[1]) < 5))];
  const turn = (/** @type {number[]} */ p) => { const dx = p[0] - base.center[0], dy = p[1] - base.center[1]; return [dx * cos + dy * sin, -dx * sin + dy * cos]; };
  const pts = all.flatMap((b) => boxCornersBev(b.center, b.size, b.yaw).map(turn)), xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  const mx = (Math.min(...xs) + Math.max(...xs)) / 2, my = (Math.min(...ys) + Math.max(...ys)) / 2;
  const s = Math.min((width - 28) / Math.max(3, Math.max(...xs) - Math.min(...xs)), (height - 34) / Math.max(2, Math.max(...ys) - Math.min(...ys)));
  const at = (/** @type {number[]} */ p) => { const [x, y] = turn(p); return [width / 2 + (x - mx) * s, height / 2 - 6 - (y - my) * s]; };
  c.setTransform(dpr, 0, 0, dpr, 0, 0);
  c.fillStyle = bg;
  c.fillRect(0, 0, width, height);
  /** @param {any} b @param {string} color @param {number} w @param {number[]} [dash] @param {boolean} [dot] */
  const box = (b, color, w, dash, dot) => {
    c.strokeStyle = color;
    c.lineWidth = w;
    c.setLineDash(dash || []);
    c.beginPath();
    const k = boxCornersBev(b.center, b.size, b.yaw).map(at), mid = at(b.center);
    k.forEach((p, i) => (i ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1])));
    c.closePath();
    c.stroke();
    c.setLineDash([]);
    c.beginPath();
    c.moveTo(mid[0], mid[1]);
    c.lineTo((k[0][0] + k[3][0]) / 2, (k[0][1] + k[3][1]) / 2);
    c.lineWidth = Math.min(1.2, w);
    c.stroke();
    if (dot) { c.fillStyle = color; c.beginPath(); c.arc(mid[0], mid[1], 3, 0, Math.PI * 2); c.fill(); }
  };
  for (const l of labels) box(l.box, withAlpha(gtInk(theme), l.mine ? 0.8 : 0.35), l.mine ? 3 : 1.2, undefined, l.mine);
  for (const m of models) box(m.box, withAlpha(m.color, m.low ? 0.65 : 1), m.low ? 1.2 : 2, m.dash, true);
  c.fillStyle = c.strokeStyle = dim;
  c.lineWidth = 1;
  c.beginPath();
  c.moveTo(8.5, height - 12); c.lineTo(8.5, height - 8.5); c.lineTo(8.5 + s, height - 8.5); c.lineTo(8.5 + s, height - 12);
  c.stroke();
  c.font = '10px system-ui, "Segoe UI", sans-serif';
  c.fillText('1 m', 14 + s, height - 6);
  c.textAlign = 'right';
  c.fillText('heads this way \u2192', width - 8, height - 6);
}

const R = 3.1, STEP = 9;

/**
 * Pips, crosses and the "missed by all" stroke over the boxes. Marks of a difference are drawn last and keep their place; quiet ones give way.
 * @param {CanvasRenderingContext2D} ctx @param {Mark[]} marks @param {(m: Mark) => [number, number][] | null} outline @param {number} W @param {number} H
 * @param {{bg: string, theme: 'dark' | 'light'}} o
 */
export function drawMarks(ctx, marks, outline, W, H, { bg, theme }) {
  /** @type {{x: number, y: number, w: number, h: number}[]} */
  const used = [];
  const ink = NEUTRAL[theme];
  ctx.lineCap = 'round';
  for (const m of marks.slice().sort((a, b) => Number(a.quiet) - Number(b.quiet) || b.alpha - a.alpha)) {
    const o = outline(m);
    if (!o || !o.length) continue;
    const xs = o.map((p) => p[0]), ys = o.map((p) => p[1]);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    if (x1 < 0 || x0 > W || y1 < 0 || y0 > H) continue;
    const size = Math.max(x1 - x0, y1 - y0);
    ctx.globalAlpha = m.alpha;
    if (m.slash) {
      const a = o.reduce((p, q) => (q[0] - q[1] > p[0] - p[1] ? q : p)), b = o.reduce((p, q) => (q[0] - q[1] < p[0] - p[1] ? q : p));
      ctx.strokeStyle = withAlpha(gtInk(theme), 0.8);
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(a[0], a[1]);
      ctx.lineTo(b[0], b[1]);
      ctx.stroke();
    }
    if (m.cross) {
      const p = o.reduce((q, r) => (r[0] - r[1] > q[0] - q[1] ? r : q)), k = 4;
      for (const [color, w] of /** @type {[string, number][]} */ ([[bg, 5.5], [m.cross, 2.4]])) {
        ctx.strokeStyle = color;
        ctx.lineWidth = w;
        ctx.beginPath();
        ctx.moveTo(p[0] - k, p[1] - k); ctx.lineTo(p[0] + k, p[1] + k);
        ctx.moveTo(p[0] + k, p[1] - k); ctx.lineTo(p[0] - k, p[1] + k);
        ctx.stroke();
      }
    }
    const far = m.far || [], text = [far.length ? 'out of range' : '', m.note, m.counts].filter(Boolean).join(' · '), lead = far.length ? far.length * STEP + 2 : 0;
    if (text && size >= (m.counts || far.length ? 7 : 14)) {
      ctx.font = '600 11px system-ui, "Segoe UI", sans-serif';
      ctx.textBaseline = 'middle';
      const tw = ctx.measureText(text).width + 10 + lead, tx = Math.min(Math.max(2, (x0 + x1) / 2 - tw / 2), W - tw - 2), ty = [y1 + 5, y1 + 23, y1 + 41].find((y) => !used.some((u) => tx < u.x + u.w && tx + tw > u.x && y < u.y + u.h && y + 17 > u.y));
      if (ty !== undefined) {
        used.push({ x: tx, y: ty, w: tw, h: 17 });
        ctx.fillStyle = withAlpha(bg, 0.85);
        ctx.beginPath();
        ctx.roundRect(tx, ty, tw, 17, 5);
        ctx.fill();
        ctx.fillStyle = ink;
        ctx.fillText(text, tx + 5 + lead, ty + 9);
        far.forEach((color, i) => { ctx.fillStyle = color; ctx.beginPath(); ctx.arc(tx + 5 + R + i * STEP, ty + 8.5, R, 0, Math.PI * 2); ctx.fill(); });
      }
    }
    if (!m.pips.length || (m.quiet && size < 16)) continue;
    const s = m.quiet ? 0.72 : 1, w = (m.pips.length - 1) * STEP * s + 2 * R * s + 6, hh = 2 * R * s + 6;
    const x = (x0 + x1) / 2 - w / 2, base = y0 - hh - 3;
    const free = (/** @type {number} */ y) => !used.some((u) => x < u.x + u.w && x + w > u.x && y < u.y + u.h && y + hh > u.y);
    const y = [base, base - hh - 1, y1 + 3, base - 2 * hh - 2].find(free);
    if (y === undefined && m.quiet) continue;
    const py = y ?? base;
    used.push({ x, y: py, w, h: hh });
    ctx.fillStyle = withAlpha(bg, m.quiet ? 0.5 : 0.8);
    ctx.beginPath();
    ctx.roundRect(x, py, w, hh, hh / 2);
    ctx.fill();
    m.pips.forEach((p, i) => pip(ctx, x + 3 + R * s + i * STEP * s, py + hh / 2, R * s, p, m.quiet ? 0.7 * m.alpha : m.alpha));
  }
  ctx.globalAlpha = 1;
}

/** @param {CanvasRenderingContext2D} ctx @param {number} x @param {number} y @param {number} r @param {Pip} p @param {number} alpha */
function pip(ctx, x, y, r, p, alpha) {
  ctx.globalAlpha = p.state === 'none' ? alpha * 0.6 : alpha;
  ctx.strokeStyle = p.color;
  ctx.fillStyle = p.color;
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  if (p.state === 'none') { ctx.moveTo(x - r * 0.8, y); ctx.lineTo(x + r * 0.8, y); ctx.stroke(); return; }
  ctx.arc(x, y, p.state === 'full' ? r + 0.4 : r - 0.3, 0, Math.PI * 2);
  if (p.state === 'full') { ctx.fill(); return; }
  ctx.stroke();
  if (p.state === 'other') { ctx.beginPath(); ctx.arc(x, y, r * 0.42, 0, Math.PI * 2); ctx.fill(); }
  if (p.state === 'half') { ctx.beginPath(); ctx.arc(x, y, r - 0.3, Math.PI / 2, (3 * Math.PI) / 2); ctx.fill(); }
}
