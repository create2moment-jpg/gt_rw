// @ts-check
/**
 * Result layers: who has the object? Every object of the recording falls into one combination of "labelled or not" and "found, wrong class, not found" per
 * shown model. The list beside the player shows the combinations that occur, with a tick box each; the ticked ones are what the views draw and what
 * "next" steps through. Pure logic and the elements of the section; the state belongs to result_layers.js.
 *
 *   combosOf(set, ev, sel, famOf)   -> Combos   every combination with its events
 *   pickCombos(combos, picks)       -> Picked   the events of the ticked ones in the order of time (also a `Disagreements`), and their objects
 *   onlyOf(picked, frame)           -> what `frameDraw` draws in one frame
 *
 * States: full = a box with the right class from the score limit on, other = a box with the wrong class on the label, empty = none, none = the model cannot
 * have one there (out of its range, a class it does not know, a frame it did not evaluate).
 */
import { h } from '../../core/util.js';
import { BOX, LABEL, bitsOf, groupBoxes, groupCover, hasBit } from './result_layers_logic.js';
import { patchRegion } from './sensor_state_patch.js';

/** @typedef {'full' | 'other' | 'empty' | 'none'} ComboState */
/** @typedef {import('./result_layers_logic.js').DisagreementEvent & {obj: string, cls: string, far: number | null}} ComboEvent */
/** judged: no model with "none". objects: different tracks. @typedef {{key: string, gt: boolean, states: {layer: number, state: ComboState}[], judged: boolean, events: ComboEvent[], objects: number}} ComboRow */
/** @typedef {{rows: ComboRow[], nFrames: number}} Combos */
/** @typedef {{key: string, gt: boolean, cls: string, events: number[], first: number, last: number, near: number | null}} ComboObject  events: indices into `events` */
/** @typedef {{events: ComboEvent[], perFrame: Int32Array, frames: number[], objects: ComboObject[]}} Picked */

export const STATE_WORDS = Object.freeze({ full: 'found', other: 'wrong class', empty: 'not found', none: 'cannot judge it' });
const MAX_LISTED = 60;

/**
 * @param {import('./result_layers_logic.js').LayerSet} set @param {import('./result_layers_logic.js').Evaluation} ev @param {number} sel the shown models
 * @param {(info: any) => string} famOf what a model is called in a key, so that a tick outlives the recording @returns {Combos}
 */
export function combosOf(set, ev, sel, famOf) {
  const layers = bitsOf(sel), lab = set.labels, g = lab.geom;
  /** @type {Map<string, ComboRow & {tracks: Set<string>}>} */ const rows = new Map();
  /** @param {boolean} gt @param {ComboState[]} states @param {ComboEvent} e */
  const put = (gt, states, e) => {
    const key = [gt ? 'gt' : 'no', ...states.map((s, n) => `${famOf(set.layers[layers[n]].info)}=${s}`)].join('|');
    let r = rows.get(key);
    if (!r) rows.set(key, (r = { key, gt, states: states.map((state, n) => ({ layer: layers[n], state })), judged: !states.includes('none'), events: [], objects: 0, tracks: new Set() }));
    r.events.push(e);
    r.tracks.add(e.obj);
  };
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
      put(true, /** @type {ComboState[]} */ (states), { frame: f, kind: 'label', why: 'missed', ref: l, mask, evalMask: seen, obj: t === null || t === undefined || t === -1 ? `l${l}` : `t${t}`, cls: lab.cls[l], far: g ? Math.hypot(g.x[l], g.y[l]) : null });
    }
    let em = 0;
    for (const i of layers) if (set.layers[i].evaluated[f]) em |= 1 << i;
    for (const group of groupBoxes(set, ev, sel, f, set.labelFree ? (1 << BOX.FALSE) | (1 << BOX.HIT) : 1 << BOX.FALSE)) {
      if (group.items.every((it) => ev.layers[it.layer].otherOf[it.box] >= 0)) continue;                  // it stands on a label: told there
      const cover = groupCover(set, em, group), it = group.items[0], b = set.layers[it.layer].box, t = b.track[it.box];
      put(false, layers.map((i) => (hasBit(group.mask, i) ? 'full' : hasBit(cover, i) ? 'empty' : 'none')), { frame: f, kind: set.labelFree ? 'cluster' : 'false', why: 'false', ref: group.cluster, mask: group.mask, evalMask: cover,
        obj: t === null || t === undefined || t === -1 ? `c${f}:${group.cluster}` : `p${it.layer}:${t}`, cls: b.cls[it.box], far: Math.hypot(b.x[it.box], b.y[it.box]) });
    }
  }
  const out = [...rows.values()].map(({ tracks, ...r }) => ({ ...r, objects: tracks.size }));
  // labelled ones first, then what everybody could judge, then the many before the few
  out.sort((a, b) => Number(b.judged) - Number(a.judged) || Number(b.gt) - Number(a.gt) || b.events.length - a.events.length || (a.key < b.key ? -1 : 1));
  return { rows: out, nFrames: set.nFrames };
}

/** @param {Combos} combos @param {string[]} picks keys @returns {Picked} */
export function pickCombos(combos, picks) {
  const events = combos.rows.filter((r) => picks.includes(r.key)).flatMap((r) => r.events).sort((a, b) => a.frame - b.frame || (a.far ?? 0) - (b.far ?? 0));
  const perFrame = new Int32Array(combos.nFrames);
  /** @type {Map<string, ComboObject>} */ const objects = new Map();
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

/** @param {Picked} picked @param {number} frame @returns {{labels: Set<number>, clusters: Set<number>}} */
export function onlyOf(picked, frame) {
  const here = picked.events.filter((e) => e.frame === frame);
  return { labels: new Set(here.filter((e) => e.kind === 'label').map((e) => e.ref)), clusters: new Set(here.filter((e) => e.kind !== 'label').map((e) => e.ref)) };
}

/**
 * The rows that one tick box per "who" stands for: a ticked one has the object, an empty one does not (no box, a score under the limit, the wrong class).
 * All ticked is the overlap. Nothing ticked is no filter. A model that cannot judge the object fits neither. The keys also name rows that this recording
 * does not have, so the boxes mean the same in the next one.
 * @param {string[]} fams the shown models in order @param {boolean} gt @param {boolean[]} has per model @returns {string[]}
 */
export function boxKeys(fams, gt, has) {
  if (!gt && !has.some(Boolean)) return [];
  const no = gt ? ['empty', 'other'] : ['empty'];                 // without a label there is no wrong class
  return fams.reduce((/** @type {string[]} */ keys, fam, n) => keys.flatMap((k) => (has[n] ? ['full'] : no).map((s) => `${k}|${fam}=${s}`)), [gt ? 'gt' : 'no']);
}

/** Which boxes are ticked for these rows, null when the rows were ticked one by one and no boxes say the same. @param {string[]} fams @param {string[]} picks @returns {{gt: boolean, has: boolean[]} | null} */
export function boxesOf(fams, picks) {
  if (!picks.length) return { gt: false, has: fams.map(() => false) };
  const gt = picks[0].startsWith('gt'), has = fams.map((_, n) => picks[0].split('|')[n + 1].endsWith('=full')), want = boxKeys(fams, gt, has);
  return want.length === picks.length && want.every((k) => picks.includes(k)) ? { gt, has } : null;
}

/** The event of an object to go to: the one of this frame, else the next, else its first. @param {Picked} picked @param {ComboObject} o @param {number} frame */
export const eventOf = (picked, o, frame) => o.events.find((n) => picked.events[n].frame >= frame) ?? o.events[0];

/** @param {import('./result_layers_logic.js').LayerSet} set @param {ComboRow} r @returns {string} the row in words */
export const comboWords = (set, r) => [set.labelFree ? '' : r.gt ? 'labelled' : 'not labelled', ...r.states.map((s) => `${set.layers[s.layer].name}: ${s.state === 'full' && !r.gt ? 'has a box' : s.state === 'empty' && !r.gt ? 'has none' : STATE_WORDS[s.state]}`)].filter(Boolean).join(', ');

const pip = (/** @type {string} */ state, /** @type {string} */ color) => h('i', { class: `rl-pip ${state}`, style: `--rl:${color}`, 'aria-hidden': 'true' });
const plural = (/** @type {number} */ n, /** @type {string} */ one) => `${n.toLocaleString('en-US')} ${one}${n === 1 ? '' : 's'}`;

/**
 * The section "Who has the object?" of the column beside the player.
 * @param {{color: (i: number) => string, ink: () => string, pick: (keys: string[]) => void, go: (event: number) => void}} o
 */
export function createCombos(o) {
  const head = h('div', { class: 'rl-head' }), table = h('div', { class: 'rl-combos' }), list = h('div', { class: 'rl-found' });
  const el = h('section', { hidden: true }, head, table, list);
  let more = false;
  /** @type {any[]} */ let now = [];

  /** @param {{set: import('./result_layers_logic.js').LayerSet | null, combos: Combos | null, picks: string[], picked: Picked | null, event: number, look: string}} v event: the one the steps stand on */
  function render(v) {
    const next = [v.set, v.combos, v.picked, v.event, v.look, more, v.picks.join()];
    if (next.every((x, i) => x === now[i])) return;
    now = next;
    el.hidden = !(v.set && v.combos && v.combos.rows.length);
    if (!v.set || !v.combos || el.hidden) return;
    const { set, combos, picks, picked } = v, free = set.labelFree;
    const sure = combos.rows.filter((r) => r.judged), rest = combos.rows.filter((r) => !r.judged), open = more || !sure.length || rest.some((r) => picks.includes(r.key));
    patchRegion(head, [h('b', null, 'Who has the object?'), h('span', { class: 'spacer' }), picks.length ? h('button', { class: 'btn btn-sm', type: 'button', onclick: () => o.pick([]) }, 'Clear') : null].filter((x) => !!x), `${!!picks.length}`);
    const tick = (/** @type {ComboRow} */ r) => {
      const on = picks.includes(r.key), words = comboWords(set, r);
      return h('tr', { class: on ? 'on' : '', title: `${words}\n${plural(r.objects, 'object')}, seen ${r.events.length.toLocaleString('en-US')} times over all frames` },
        h('td', null, h('input', { type: 'checkbox', checked: on, 'aria-label': words, onchange: () => o.pick(on ? picks.filter((k) => k !== r.key) : [...picks, r.key]) })),
        free ? null : h('td', null, pip(r.gt ? 'full' : 'empty', o.ink())), r.states.map((s) => h('td', null, pip(s.state, o.color(s.layer)))), h('td', { class: 'n' }, r.objects.toLocaleString('en-US')));
    };
    const first = combos.rows[0].states;
    const body = h('table', null, h('thead', null, h('tr', null, h('th', null, ''), free ? null : h('th', { title: 'Labelled' }, 'GT'), first.map((s) => h('th', { title: set.layers[s.layer].name }, h('span', null, set.layers[s.layer].name))), h('th', { class: 'n' }, 'objects'))),
      h('tbody', { onclick: (/** @type {MouseEvent} */ e) => { const t = /** @type {HTMLElement} */ (e.target); if (t.tagName !== 'INPUT') /** @type {HTMLInputElement | null} */ (t.closest('tr')?.querySelector('input'))?.click(); } }, sure.map(tick), open ? rest.map(tick) : null));
    table.replaceChildren(body, ...(rest.length && sure.length ? [h('button', { class: 'rl-combos-more', type: 'button', 'aria-expanded': String(open), disabled: open && !more, onclick: () => { more = !more; render(v); } }, open ? 'Only where every model can judge' : `+ ${rest.length} more where a model cannot judge`)] : []));
    if (!picks.length || !picked) { list.replaceChildren(h('p', { class: 'rl-ground' }, 'Tick the boxes "Only objects of" above the views, or rows here: the views then show only these objects, and they are listed here.')); return; }
    const at = picked.events[v.event];
    list.replaceChildren(h('p', { class: 'rl-ground', role: 'status' }, picked.objects.length ? `${plural(picked.objects.length, 'object')} in ${plural(picked.frames.length, 'frame')}. Click one to go there.` : 'None in this recording with these score limits.'),
      h('div', { class: 'rl-found-list' }, picked.objects.slice(0, MAX_LISTED).map((x) => h('button', { type: 'button', class: at && at.obj === x.key ? 'on' : '', 'aria-pressed': String(!!at && at.obj === x.key), onclick: () => o.go(picked.objects.indexOf(x)) },
        h('b', null, x.cls), h('span', null, x.near === null ? '' : `from ${x.near.toFixed(0)} m`), h('span', null, x.first === x.last ? `frame ${x.first}` : `${plural(x.events.length, 'frame')}, ${x.first} to ${x.last}`)))),
      picked.objects.length > MAX_LISTED ? h('p', { class: 'rl-ground' }, `The ${MAX_LISTED} seen longest are listed; the step arrows go through all.`) : '');
  }
  return { el, render };
}
