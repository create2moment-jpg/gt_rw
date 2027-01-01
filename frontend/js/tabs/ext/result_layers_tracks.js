// @ts-check
/**
 * Did a model keep one track on the selected object, or is its box a new detection? The model gives a track a number and keeps it as long as the same
 * memory query follows the object, also through a few frames without a good score; a new query gets a new number (-1: none yet). The labels say which
 * boxes are the same object. Logic first (tests/frontend/test_result_layers_tracks.js), then the lines in the card of the object.
 */
import { h } from '../../core/util.js';
import { LABEL } from './result_layers_logic.js';

/** @typedef {import('./result_layers_logic.js').LayerSet} LayerSet @typedef {import('./result_layers_logic.js').Evaluation} Evaluation */
const FAR_M = 10;        // a track further off than this is no longer on the object

/** @typedef {'track' | 'far' | 'new' | 'none' | 'gap'} Kind  far: its track goes on, but the box is too far from the label to count; new: a box without a track number; none: judged, no box; gap: not judged */
/** @typedef {{kind: Kind, id: number, from: number, to: number, label: number, n: number, off: number}} Part  from, to: positions in `frames`; label: its first label; n: labelled frames; off: metres to the label, the most of a part that is far */
/** @typedef {{parts: Part[], at: number, ids: number[], other: number, numbered: boolean}} TrackLine  at: part of the frame on screen; other: the last frame its track stood on another object before, -1 = never */

/** What one model had on the object of label `l` over the recording; null = the label has no track. @param {LayerSet} set @param {Evaluation} ev @param {number} layer @param {number} l @returns {TrackLine | null} */
export function trackLine(set, ev, layer, l) {
  const g = set.labels, own = g.track[l], ly = set.layers[layer], judged = ev.layers[layer];
  if (own === null || own === undefined) return null;
  /** @type {number[]} */ const mine = [];
  for (let k = 0; k < g.n; k++) if (g.track[k] === own && g.frame[k] >= 0) mine.push(k);
  mine.sort((a, b) => g.frame[a] - g.frame[b]);
  const idOf = (/** @type {number} */ b) => { const t = ly.box.track[b]; return t === null || t === undefined || !(Number(t) >= 0) ? -1 : Number(t); };
  /** @type {Part[]} */ const parts = [];
  let at = -1, held = -1;
  /** The box of the track that was on the object before, when it stands near the label without being paired with it. @param {number} k @returns {number} metres, -1 = there is none */
  const farOff = (k) => {
    if (held < 0 || !g.geom) return -1;
    for (let i = ly.start[g.frame[k]]; i < ly.start[g.frame[k] + 1]; i++) {
      const b = ly.order[i], d = Math.hypot(ly.box.x[b] - g.geom.x[k], ly.box.y[b] - g.geom.y[k]);
      if (idOf(b) === held && ly.box.label[b] < 0 && d <= FAR_M) return d;
    }
    return -1;
  };
  for (const k of mine) {
    const b = judged.other[k] >= 0 ? judged.other[k] : ly.pairBox[k], off = judged.label[k] > LABEL.MISS_NONE;
    const metres = off || b >= 0 ? -1 : farOff(k), id = metres >= 0 ? held : off || b < 0 ? -1 : idOf(b), kind = /** @type {Kind} */ (off ? 'gap' : metres >= 0 ? 'far' : b < 0 ? 'none' : id < 0 ? 'new' : 'track'), last = parts[parts.length - 1];
    if (id >= 0) held = id;
    if (last && last.kind === kind && last.id === id) { last.to = g.frame[k]; last.n++; last.off = Math.max(last.off, metres); } else parts.push({ kind, id, from: g.frame[k], to: g.frame[k], label: k, n: 1, off: metres });
    if (k === l) at = parts.length - 1;
  }
  const ids = [...new Set(parts.filter((p) => p.kind === 'track').map((p) => p.id))], now = parts[at];
  let other = -1;
  if (now && now.kind === 'track') {
    const first = /** @type {Part} */ (parts.find((p) => p.id === now.id)).from;
    for (let b = 0; b < ly.n; b++) { const on = ly.box.label[b]; if (on >= 0 && g.track[on] !== own && ly.box.frame[b] < first && ly.box.frame[b] > other && idOf(b) === now.id) other = ly.box.frame[b]; }
  }
  let numbered = ids.length > 0;
  for (let b = 0; b < ly.n && !numbered; b++) numbered = idOf(b) >= 0;
  return { parts, at, ids, other, numbered };
}

/** The answer for the frame on screen, in words. @param {TrackLine} t @param {(f: number) => number} no the number of a frame @param {number} [within] metres a box may be off @returns {{text: string, kind: 'same' | 'changed' | 'none'}} */
export function trackWords(t, no, within = 2) {
  if (!t.numbered) return { text: 'this run stored no track numbers', kind: 'none' };
  const now = t.parts[t.at], before = t.parts.slice(0, t.at), after = t.parts.slice(t.at + 1);
  if (!now || now.kind === 'gap') return { text: 'not judged in this frame', kind: 'none' };
  const last = before.filter((p) => p.id >= 0).pop();
  if (now.kind === 'far') return { text: `track ${now.id} is still here, but its box is ${now.n > 1 ? 'up to ' : ''}${now.off.toFixed(1)} m from the label: over the ${within} m that count, so it is not lost`, kind: 'same' };
  if (now.kind === 'new') return { text: `new detection, no track yet${last ? `; track ${last.id} was lost after frame ${no(last.to)}` : ''}`, kind: last ? 'changed' : 'none' };
  if (now.kind === 'none') {
    const next = after.find((p) => p.kind === 'track');
    const then = !next ? '' : last && next.id === last.id ? `, the same track is back at frame ${no(next.from)}` : `, ${last ? 'a new' : 'the first'} track starts at frame ${no(next.from)}`;
    return { text: `no box here${last ? `; track ${last.id} until frame ${no(last.to)}` : ''}${then}`, kind: 'none' };
  }
  const first = before.find((p) => p.id === now.id) || now, came = t.other >= 0 ? `; it was on another object until frame ${no(t.other)}` : '';
  const older = before.filter((p) => p.kind === 'track' && p.id !== now.id && p.from < first.from).pop();
  if (older) return { text: `new track ${now.id} since frame ${no(first.from)}; before that track ${older.id}, until frame ${no(older.to)}${came}`, kind: 'changed' };
  const gaps = before.slice(before.indexOf(first) + 1).filter((p) => p.kind === 'none').reduce((n, p) => n + p.n, 0);
  return { text: `same track ${now.id} since frame ${no(first.from)}${gaps ? `, held over ${gaps} frame${gaps === 1 ? '' : 's'} without a box` : ''}${came}`, kind: 'same' };
}

const PART = { track: (/** @type {Part} */ p) => `track ${p.id}`, far: (/** @type {Part} */ p) => `track ${p.id}, too far from the label (${p.off.toFixed(1)} m)`, new: () => 'boxes without a track', none: () => 'no box', gap: () => 'not judged' };

/**
 * The lines of the shown models in the card of a labelled object; null = the label has no track. A click on a part goes to its first frame.
 * @param {{set: LayerSet, ev: Evaluation, label: number, layers: number[], color: (i: number) => string, jump: (label: number) => void}} o @returns {HTMLElement | null}
 */
export function trackSection(o) {
  const { set, label } = o, no = (/** @type {number} */ f) => set.frames[f].index ?? f;
  const rows = o.layers.flatMap((i) => {
    const t = trackLine(set, o.ev, i, label);
    if (!t) return [];
    const said = trackWords(t, no, set.distance), all = t.parts.reduce((n, p) => n + p.n, 0), now = t.parts[t.at];
    let done = 0;
    for (let k = 0; k < t.at; k++) done += t.parts[k].n;
    for (let k = 0; k < set.labels.n; k++) if (now && set.labels.track[k] === set.labels.track[label] && set.labels.frame[k] >= now.from && set.labels.frame[k] < set.labels.frame[label]) done++;
    return [h('div', { class: 'rl-track', style: `--rl:${o.color(i)}` },
      h('div', { class: `rl-track-say ${said.kind}` }, o.layers.length > 1 ? h('b', { title: set.layers[i].name }, set.layers[i].name) : null, h('span', null, said.text)),
      t.numbered ? h('div', { class: 'rl-track-bar' }, t.parts.map((p) => {
        const text = `${PART[p.kind](p)}, frame ${no(p.from)}${p.to > p.from ? ` to ${no(p.to)}` : ''}`;
        return h('button', { type: 'button', class: `rl-track-part ${p.kind}${p.id >= 0 && t.ids.indexOf(p.id) % 2 ? ' odd' : ''}`, style: `flex-grow:${p.n}`, title: `${text}. Click: go there`, 'aria-label': text, onclick: () => o.jump(p.label) });
      }), h('i', { class: 'rl-track-now', style: `left:${(100 * (done + 0.5)) / all}%`, 'aria-hidden': 'true' })) : null)];
  });
  return rows.length ? h('div', { class: 'rl-tracks' }, h('div', { class: 'rl-track-title', title: 'A model keeps the number of a track as long as the same memory query follows the object. A change of shade in the bar is another track, a striped part is the same track too far from the label, an empty part has no box' }, 'Same track or new detection'), rows) : null;
}
