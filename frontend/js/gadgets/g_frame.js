// @ts-check
/**
 * Gadget "Frame card": run / sequence / frame, TP / FP / FN of the frame, the selected object in one line, and a button that opens
 * the Detections tab at this frame. Text only, so it is cheap to keep next to any tab.
 */
import { h, clear } from '../core/util.js';
import { pickTooltip } from '../components/scene.js';

/** @type {import('./registry.js').GadgetModule['mount']} */
export function mount(el, ctx, api) {
  let disposed = false;
  const box = h('div', { class: 'gad-frame' });
  el.append(box);
  const row = (/** @type {string} */ k, /** @type {string} */ v) => h('div', { class: 'gad-frame-row' }, h('span', { class: 'dim' }, k), h('span', { class: 'mono' }, v));

  return {
    async update(snap, signal) {
      if (disposed) return;
      if (!snap.run || !snap.seq) { clear(box); box.append(h('div', { class: 'gad-msg' }, snap.run ? 'pick a sequence' : 'pick a run')); return; }
      const b = await ctx.data.bundle(snap.run, snap.seq, snap.frame, { signal, tensors: false });
      if (signal.aborted || disposed) return;
      const c = b.fi.counts;
      const sel = snap.selection;
      /** @type {{type: string, id: number} | null} */
      const pick = sel && sel.det !== null ? { type: 'det', id: sel.det } : sel && sel.gt !== null ? { type: 'gt', id: sel.gt } : null;
      const text = pick ? pickTooltip(b, pick) : null;
      clear(box);
      box.append(
        row('run', String(snap.run)), row('seq', `${snap.seq} · frame ${snap.frame}`),
        row('TP / FP / FN', `${c.tp} / ${c.fp} / ${c.fn}`),
        h('div', { class: 'gad-frame-sel' }, text || 'nothing selected'),
        h('button', { class: 'btn btn-sm', type: 'button', title: 'Open the Detections tab at this frame', onclick: () => api.openTab('detections') }, 'Open in Detections'));
    },
    unmount() { disposed = true; clear(box); el.replaceChildren(); },
  };
}
