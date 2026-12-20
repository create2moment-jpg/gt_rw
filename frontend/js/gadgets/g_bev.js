// @ts-check
/**
 * Gadget "BEV (mini)": a small bird's-eye view of the current frame with the detections and GT the filters let through, the selection
 * highlighted. A click is a linked selection (applyPick). Same scene builders as the Detections tab, so colours and filters agree.
 */
import { BevCanvas } from '../components/BevCanvas.js';
import { frameBevItems, visibleObjects } from '../components/scene.js';
import { h } from '../core/util.js';
import { applyPick } from '../tabs/_shared.js';

/** @type {import('./registry.js').GadgetModule['mount']} */
export function mount(el, ctx) {
  /** @type {any} */ let bundle = null;
  let disposed = false;
  let fitted = false;
  const msg = h('div', { class: 'gad-msg' }, 'loading…');
  const host = h('div', { class: 'gad-bev' });
  el.append(msg, host);
  host.hidden = true;
  const bev = new BevCanvas(host, { range: { x: [-20, 100], y: [-30, 30] }, onPick: (p) => applyPick(ctx, bundle, p), ariaLabel: 'Mini bird’s-eye view' });

  /** @param {string} text */
  const say = (text) => { msg.textContent = text; msg.hidden = !text; host.hidden = !!text; };

  return {
    async update(snap, signal) {
      if (disposed) return;
      if (!snap.run) { say('pick a run'); return; }
      if (!snap.seq) { say('pick a sequence'); return; }
      const b = await ctx.data.bundle(snap.run, snap.seq, snap.frame, { signal, tensors: false });
      if (signal.aborted || disposed) return;
      bundle = b;
      /** @type {Record<string, any>} */ const over = {};
      if (snap.filters) over.filters = snap.filters;
      if (snap.selection) { over.selectedDet = snap.selection.det; over.selectedGt = snap.selection.gt; }
      const s = { ...ctx.store.getState(), ...over };
      const vis = visibleObjects(b, s);
      say('');
      bev.setItems(frameBevItems(b, s, { ...vis, dupLinks: false }));
      bev.setHud(`${snap.seq} · f${snap.frame} · ${vis.dets.length} det / ${vis.gts.length} gt`);
      if (!fitted) { fitted = true; bev.fit(); }
    },
    resize() { bev.requestDraw(); },
    /** The BEV canvas (tests drive a pick through it). */
    bev,
    unmount() {
      disposed = true;
      bev.destroy();
      el.replaceChildren();
    },
  };
}
