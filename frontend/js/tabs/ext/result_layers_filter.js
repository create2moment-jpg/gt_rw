// @ts-check
/**
 * Result layers: only the objects that fit. One wish per model and one for the labels: has the object, does not have it, or nothing (any). An object fits
 * when every wish holds, so a model without a wish changes nothing and the filter grows by one wish per model. Beside it three groups of the labelled
 * objects: found by all, some or none of the shown models. Pure logic and the section below the models; the state belongs to result_layers.js.
 *
 *   objectsOf(set, ev, sel)                 -> Objects  every labelled object and every box without a label, with what each shown model has there
 *   pickObjects(objects, want, group)       -> Picked   those that fit, in the order of time (also a `Disagreements`), and their tracks
 *   totalOf(objects, want, group)           -> number   of objects it chooses from
 *   onlyOf(picked, frame)                   -> what `frameDraw` draws in one frame
 *   shortNames(names, max)                  -> names for narrow places: the end stays, it is what differs
 *
 * States: full = a box with the right class from the score limit on, other = a box with the wrong class on the label, empty = none, none = the model cannot
 * have one there (out of its range, a class it does not know, a frame it did not evaluate): it fits neither wish.
 */
import { h } from '../../core/util.js';
import { BOX, LABEL, bitsOf, groupBoxes, groupCover, hasBit } from './result_layers_logic.js';
import { patchRegion } from './sensor_state_patch.js';

/** @typedef {'full' | 'other' | 'empty' | 'none'} HasState */
/** @typedef {'has' | 'not' | undefined} Wish */
/** @typedef {'all' | 'some' | 'none' | ''} Group */
/** layers: in the order of `Objects.layers` @typedef {{gt: Wish, layers: Wish[]}} Want */
/** @typedef {import('./result_layers_logic.js').DisagreementEvent & {obj: string, cls: string, far: number | null, states: HasState[]}} ObjectEvent  kind 'label' = labelled */
/** @typedef {{events: ObjectEvent[], layers: number[], nFrames: number}} Objects */
/** @typedef {{key: string, gt: boolean, cls: string, events: number[], first: number, last: number, near: number | null}} Track  events: indices into `events` */
/** @typedef {{events: ObjectEvent[], perFrame: Int32Array, frames: number[], objects: Track[]}} Picked */

const MAX_LISTED = 60;

/** @param {import('./result_layers_logic.js').LayerSet} set @param {import('./result_layers_logic.js').Evaluation} ev @param {number} sel the shown models @returns {Objects} */
export function objectsOf(set, ev, sel) {
  const layers = bitsOf(sel), lab = set.labels, g = lab.geom;
  /** @type {ObjectEvent[]} */ const events = [];
  for (let f = 0; f < set.nFrames && layers.length; f++) {
    for (let k = lab.start[f]; k < lab.start[f + 1]; k++) {
      const l = lab.order[k];
      if (lab.ignore[l]) continue;
      let mask = 0, seen = 0;
      const states = layers.map((i) => {
        const s = ev.layers[i].label[l];
        if (s === LABEL.HIT) { mask |= 1 << i; seen |= 1 << i; return 'full'; }
        if (s !== LABEL.MISS_LOW && s !== LABEL.MISS_NONE) return 'none';
        seen |= 1 << i;
        return ev.layers[i].other[l] >= 0 ? 'other' : 'empty';
      });
      const t = lab.track[l];
      events.push({ states: /** @type {HasState[]} */ (states), frame: f, kind: 'label', why: 'missed', ref: l, mask, evalMask: seen, obj: t === null || t === undefined || t === -1 ? `l${l}` : `t${t}`, cls: lab.cls[l], far: g ? Math.hypot(g.x[l], g.y[l]) : null });
    }
    let em = 0;
    for (const i of layers) if (set.layers[i].evaluated[f]) em |= 1 << i;
    for (const group of groupBoxes(set, ev, sel, f, set.labelFree ? (1 << BOX.FALSE) | (1 << BOX.HIT) : 1 << BOX.FALSE)) {
      if (group.items.every((it) => ev.layers[it.layer].otherOf[it.box] >= 0)) continue;                  // it stands on a label: told there
      const cover = groupCover(set, em, group), it = group.items[0], b = set.layers[it.layer].box, t = b.track[it.box];
      events.push({ states: layers.map((i) => (hasBit(group.mask, i) ? 'full' : hasBit(cover, i) ? 'empty' : 'none')), frame: f, kind: set.labelFree ? 'cluster' : 'false', why: 'false', ref: group.cluster, mask: group.mask, evalMask: cover,
        obj: t === null || t === undefined || t === -1 ? `c${f}:${group.cluster}` : `p${it.layer}:${t}`, cls: b.cls[it.box], far: Math.hypot(b.x[it.box], b.y[it.box]) });
    }
  }
  return { events, layers, nFrames: set.nFrames };
}

/** By how many of the shown models that can judge it a labelled object is found; '' without a label, or when nobody can judge it. @param {ObjectEvent} e @returns {Group} */
export function groupOf(e) {
  const judged = e.kind === 'label' ? e.states.filter((s) => s !== 'none') : [], found = judged.filter((s) => s === 'full').length;
  return !judged.length ? '' : found === judged.length ? 'all' : found ? 'some' : 'none';
}

/** @param {Objects} objects labels per frame, as "missed" counts them @returns {{all: number, some: number, none: number}} */
export function groupCounts(objects) {
  const n = { all: 0, some: 0, none: 0 };
  for (const e of objects.events) { const g = groupOf(e); if (g) n[g]++; }
  return n;
}

const holds = (/** @type {Wish} */ w, /** @type {HasState} */ s) => !w || (w === 'has' ? s === 'full' : s === 'empty' || s === 'other');

/** @param {ObjectEvent} e @param {Want} want @param {Group} [group] */
export const fits = (e, want, group = '') => (!want.gt || (want.gt === 'has') === (e.kind === 'label')) && e.states.every((s, n) => holds(want.layers[n], s)) && (!group || groupOf(e) === group);

/** @param {Objects} all @param {Want} want @param {Group} [group] @returns {Picked} */
export function pickObjects(all, want, group = '') {
  const events = all.events.filter((e) => fits(e, want, group)).sort((a, b) => a.frame - b.frame || (a.far ?? 0) - (b.far ?? 0));
  const perFrame = new Int32Array(all.nFrames);
  /** @type {Map<string, Track>} */ const objects = new Map();
  events.forEach((e, n) => {
    perFrame[e.frame]++;
    const o = objects.get(e.obj);
    if (!o) { objects.set(e.obj, { key: e.obj, gt: e.kind === 'label', cls: e.cls, events: [n], first: e.frame, last: e.frame, near: e.far }); return; }
    o.events.push(n);
    o.last = e.frame;
    if (e.far !== null && (o.near === null || e.far < o.near)) o.near = e.far;
  });
  return { events, perFrame, frames: [...new Set(events.map((e) => e.frame))], objects: [...objects.values()].sort((a, b) => b.events.length - a.events.length || (a.near ?? 0) - (b.near ?? 0)) };
}

/**
 * How many objects the filter chooses from: the labelled ones when it asks for a label, the false boxes when it asks for none, else both. An object counts
 * once, in however many frames it is. @param {Objects} all @param {Want} want @param {Group} [group]
 */
export const totalOf = (all, want, group = '') => new Set(all.events.filter((e) => fits(e, { gt: group ? 'has' : want.gt, layers: [] })).map((e) => e.obj)).size;

/** @param {Picked} picked @param {number} frame @returns {{labels: Set<number>, clusters: Set<number>}} */
export function onlyOf(picked, frame) {
  const here = picked.events.filter((e) => e.frame === frame);
  return { labels: new Set(here.filter((e) => e.kind === 'label').map((e) => e.ref)), clusters: new Set(here.filter((e) => e.kind !== 'label').map((e) => e.ref)) };
}

/** The event of an object to go to: the one of this frame, else the next, else its first. @param {Picked} picked @param {Track} o @param {number} frame */
export const eventOf = (picked, o, frame) => o.events.find((n) => picked.events[n].frame >= frame) ?? o.events[0];

/** So many models fit in the one table of the analysis (metrics_many_logic.js MAX_MODELS; the backend refuses more). */
export const ANALYSED = 4;
/**
 * The models for the analysis over all sequences: the shown ones, at most four. With "A has it, B does not" these two come first, so A is the one the others are compared with.
 * @param {number} n shown models @param {Wish[]} wishes of them @returns {number[]} places in the order of the shown models
 */
export function analysedOf(n, wishes) {
  const at = (/** @type {Wish} */ w) => Array.from({ length: n }, (_, i) => i).filter((i) => wishes[i] === w);
  return [...at('has'), ...at('not'), ...at(undefined)].slice(0, ANALYSED);
}

/** The button that opens the analysis. @param {number[]} nos the numbers of the models it takes @param {number} shown how many are on screen */
export const analyseWords = (nos, shown) => (nos.length < 2 ? 'Weak spots in all sequences' : nos.length > 2 && nos.length === shown ? `Analyse these ${shown} in all sequences`
  : `Analyse ${nos.slice(0, -1).join(', ')} and ${nos[nos.length - 1]} in all sequences`);

/** The filter in words. @param {Want} want @param {Group} group @param {string[]} names of the shown models in order @returns {string} '' without a filter */
export function wantWords(want, group, names) {
  const of = (/** @type {'has' | 'not'} */ w) => [want.gt === w ? 'GT' : '', ...names.filter((_, n) => want.layers[n] === w)].filter(Boolean), has = of('has'), not = of('not');
  return [group ? `labels found by ${group === 'all' ? 'all' : group} of the models` : '', has.join(' and '), not.length ? `${has.length ? 'but ' : ''}not ${not.join(', not ')}` : ''].filter(Boolean).join(', ');
}

/**
 * Names for a narrow place. The words that all share at the front go, then the front of what is still too long; the end stays. Two that would read the
 * same keep their full name. @param {string[]} names @param {number} max characters @returns {string[]}
 */
export function shortNames(names, max) {
  const parts = names.map((n) => n.split(/(?<=[_\s-])/));
  let same = 0;
  while (names.length > 1 && parts.every((p) => p.length > same + 1 && p[same] === parts[0][same])) same++;
  const out = names.map((n, k) => {
    if (n.length <= max) return n;
    const words = parts[k].slice(same);
    while (words.length > 1 && words.join('').length > max - 1) words.shift();
    const s = words.join('');
    return s.length < n.length || s.length > max ? `…${s.slice(-(max - 1))}` : s;
  });
  return out.map((s, k) => (out.indexOf(s) === k && out.lastIndexOf(s) === k ? s : names[k]));
}

const plural = (/** @type {number} */ n, /** @type {string} */ one) => `${n.toLocaleString('en-US')} ${one}${n === 1 ? '' : 's'}`;
const GROUPS = /** @type {[Exclude<Group, ''>, string, string, string][]} */ ([['all', 'by all', 'found', 'Every shown model that can judge the object found it'], ['some', 'by some', '', 'Some of the shown models found it, others did not'], ['none', 'by none', 'not found', 'No shown model found it: no box, a score under the limit, or the wrong class']]);

/**
 * The section "Labelled objects" below the models: the three groups, and the objects that fit the filter.
 * @param {{group: (g: Group) => void, clear: () => void, go: (object: number) => void}} o
 */
export function createFound(o) {
  const head = h('div', { class: 'rl-head' }), groups = h('div', { class: 'rl-groups', role: 'group', 'aria-label': 'Labelled objects, by how many models found them' }), list = h('div', { class: 'rl-found' });
  const el = h('section', { hidden: true }, head, groups, list);
  /** @type {any[]} */ let now = [];

  /** @param {{free: boolean, objects: Objects | null, group: Group, picked: Picked | null, event: number}} v picked: null without a filter; event: the one the steps stand on */
  function render(v) {
    const next = [v.objects, v.group, v.picked, v.event, v.free];
    if (next.every((x, i) => x === now[i])) return;
    now = next;
    const { objects, picked, free } = v;
    el.hidden = !objects || !objects.events.length || (free && !picked);
    if (!objects || el.hidden) return;
    const n = groupCounts(objects), one = objects.layers.length < 2;
    patchRegion(head, [h('b', null, free ? 'Objects' : 'Labelled objects found'), h('span', { class: 'spacer' }), h('button', { class: 'btn btn-sm', type: 'button', hidden: !picked, onclick: () => o.clear() }, 'Clear')], `${free}`);
    groups.hidden = free;
    patchRegion(groups, GROUPS.filter(([g]) => g !== 'some' || !one).map(([g, several, single, title]) => h('button', { type: 'button', class: `rl-group${v.group === g ? ' on' : ''}`, 'aria-pressed': String(v.group === g), disabled: !n[g] && v.group !== g,
      title: `${title}. Counted in every frame, as "missed" is. Click to see only these`, onclick: () => o.group(g) }, h('b', null, n[g].toLocaleString('en-US')), h('span', null, one ? single : several))), `${one}`);
    if (!picked) { list.replaceChildren(h('p', { class: 'rl-ground' }, 'Click a number, or the boxes "Only objects of" above the views: the views then show only these objects, and they are listed here.')); return; }
    const at = picked.events[v.event];
    list.replaceChildren(h('p', { class: 'rl-ground', role: 'status' }, picked.objects.length ? `${plural(picked.objects.length, 'object')} in ${plural(picked.frames.length, 'frame')}. Click one to go there.` : 'None in this recording with these score limits.'),
      h('div', { class: 'rl-found-list' }, picked.objects.slice(0, MAX_LISTED).map((x) => h('button', { type: 'button', class: at && at.obj === x.key ? 'on' : '', 'aria-pressed': String(!!at && at.obj === x.key), onclick: () => o.go(picked.objects.indexOf(x)) },
        h('b', null, x.cls), h('span', null, x.near === null ? '' : `from ${x.near.toFixed(0)} m`), h('span', null, x.first === x.last ? `frame ${x.first}` : `${plural(x.events.length, 'frame')}, ${x.first} to ${x.last}`)))),
      picked.objects.length > MAX_LISTED ? h('p', { class: 'rl-ground' }, `The ${MAX_LISTED} seen longest are listed; the step arrows go through all.`) : '');
  }
  return { el, render };
}
