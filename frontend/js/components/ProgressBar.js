// @ts-check
/**
 * Frame load status. While a frame loads: a thin determinate line under the top bar (only when the size is known; no
 * endless animation) and a chip in the top bar with bytes, MB/s, ETA and the source tier tags. When the frame's own
 * requests are done the line goes away and the chip keeps a still summary of the last frame: a mini stacked bar per
 * stage family, the time and the bottleneck; hover lists every request with its stages. Background requests (Run
 * Control polling, health) never keep it in a loading state.
 *
 * Former design notes: slim loading bar under the top bar (core/progress.js aggregates; core/stages.js names the stages): theme gradient,
 * CSS transitions (no animation with prefers-reduced-motion), bytes / MB/s / ETA and the source tier tags while
 * loading; when the load is done, a compact stacked bar per stage family (storage, CPU, GPU, network, render) with
 * short tags ("NVMe 12 ms · derive 38 ms · net 9 ms · render 14 ms") and the dominant stage marked "bottleneck";
 * hover shows the requests of the load with their stages. Updated at most once per animation frame while something
 * loads; nothing runs when idle. Never captures pointer events except the info chip (for the hover detail).
 * The summary is per FRAME (core/progress.js setFrame): the core frame load plus the tab's own requests of that frame
 * (Sensor Player points / stats / boxes); read-ahead of other frames gets its own "read-ahead" tag. One Diagnostics
 * history entry per rendered frame, taken once the frame's own requests are done (stats / boxes may finish after
 * the first draw).
 */
import { h } from '../core/util.js';
import { netEvents } from '../api/client.js';
import { LoadTracker, progressText, fmtBytes, frameKey } from '../core/progress.js';
import { bottleneck, familyTotals, stageText, stageHistory, STAGES, FAMILIES } from '../core/stages.js';
import { emojiOn } from '../core/labels.js';

const SUMMARY_MS = 2500;

export class ProgressBar {
  /** @param {HTMLElement} parent @param {{enabled?: () => boolean, bus?: any, store?: any, before?: Element | null}} [o] */
  constructor(parent, o = {}) {
    this.enabled = o.enabled || (() => true);
    this.tracker = new LoadTracker();
    this.fill = h('div', { class: 'pbar-fill' });
    this.text = h('span', { class: 'pbar-text mono' });
    this.tags = h('span', { class: 'pbar-tags' });
    this.stack = h('span', { class: 'pbar-stack', 'aria-hidden': 'true' });
    this.info = h('div', { class: 'pbar-info', tabindex: '0', role: 'status', hidden: true }, this.stack, this.text, this.tags);
    this.root = h('div', { class: 'pbar', 'aria-hidden': 'true', hidden: true }, this.fill);
    parent.appendChild(this.root);
    if (o.before && o.before.parentNode === parent) parent.insertBefore(this.info, o.before); else parent.appendChild(this.info);
    this.loading = false;
    this.raf = 0;
    this.shown = false;
    this.hideTimer = /** @type {any} */ (null);
    /** @type {{run: string, key: string} | null} a rendered frame whose own requests are still running */
    this.pending = null;
    this.offs = [
      netEvents.on('start', (/** @type {any} */ e) => { this.tracker.onStart(e); this.kick(); }),
      netEvents.on('progress', (/** @type {any} */ e) => { this.tracker.onProgress(e); this.kick(); }),
      netEvents.on('done', (/** @type {any} */ e) => { this.tracker.onDone(e); this.flushHistory(false); this.kick(); }),
      netEvents.on('stage', (/** @type {any} */ e) => { this.tracker.addStage(e.name, e.dur); }),
    ];
    if (o.store) {
      const st = o.store;
      const key = (/** @type {any} */ s) => (s.run && s.seq ? frameKey(s.run, s.seq, s.frame) : null);
      this.tracker.setFrame(key(st.getState()));
      this.offs.push(st.subscribe((/** @type {any} */ s) => {
        this.flushHistory(true);                 // the previous frame: what it got before the switch
        this.tracker.setFrame(key(s));
      }, (/** @type {any} */ s) => [s.run, s.seq, s.frame]));
    }
    if (o.bus) {
      // render stage: the frame drawn after its last request finished; one history entry per rendered frame, once
      // the frame's own requests (Sensor Player stats / boxes after the first draw) are done; read-ahead never waits
      this.offs.push(o.bus.on('frame-rendered', (/** @type {any} */ e) => {
        const t = this.tracker;
        if (!t.lastDoneAt) return;
        const k = frameKey(String(e.run), String(e.seq), Number(e.index));
        if (t.frameKey && t.frameKey !== k) return;      // a frame no longer on screen
        t.addStage('render', Math.max(0, t.now() - t.lastDoneAt));
        this.pending = { run: String(e.run || '?'), key: k };
        this.flushHistory(false);
        if (!this.loading && this.enabled()) { this.shown = true; this.renderSummary(); }   // every rendered frame, fast ones too
      }));
    }
  }

  /** Push the rendered frame to the Diagnostics history when its own requests are done (or `force`). @param {boolean} force */
  flushHistory(force) {
    const p = this.pending;
    const t = this.tracker;
    if (!p || (!force && t.currentActive())) return;
    this.pending = null;
    if (t.frameKey && t.frameKey !== p.key) return;
    stageHistory.push(p.run, t.frameStages(), t.aheadStages);
    if (this.shown) this.renderSummary();
  }

  kick() {
    if (!this.raf) this.raf = requestAnimationFrame(() => { this.raf = 0; this.render(); });
  }

  render() {
    if (!this.enabled()) {
      this.root.hidden = true;
      this.info.hidden = true;
      return;
    }
    const s = this.tracker.state();
    if (s.visible) {                          // a frame is loading (long enough to show)
      clearTimeout(this.hideTimer);
      this.loading = true;
      this.shown = false;
      this.info.hidden = false;
      this.info.classList.add('loading');
      const known = s.frac !== null;
      this.root.hidden = !known;              // no size yet: the chip says "loading", no moving line
      if (known) this.fill.style.transform = `scaleX(${Math.max(0.03, s.frac)})`;
      this.text.textContent = progressText(s);
      this.stack.replaceChildren();
      this.tags.replaceChildren(...s.tiers.slice(0, 3).map((t) => h('span', { class: `pbar-tag tier-${t.cls}`, title: `${t.label}: ${fmtBytes(t.bytes)} this load${t.typical ? ` (typical ${t.typical})` : ''}` }, t.short)));
      return;
    }
    if (this.loading) {                       // the frame's load is over (background requests may still run)
      this.loading = false;
      this.shown = true;
      this.info.classList.remove('loading');
      this.fill.style.transform = 'scaleX(1)';
      this.renderSummary();
      clearTimeout(this.hideTimer);
      this.hideTimer = setTimeout(() => { this.root.hidden = true; this.fill.style.transform = 'scaleX(0)'; }, Math.min(SUMMARY_MS, 500));
    }
  }

  renderSummary() {
    const t = this.tracker;
    const st = t.frameStages();          // this frame: core load + the tab's own requests of it (all bursts)
    const last = t.last;
    const total = Object.values(st).reduce((a, b) => a + b, 0);
    const fam = familyTotals(st);
    const emoji = emojiOn();
    this.stack.replaceChildren(...Object.entries(fam).filter(([, d]) => d > 0).map(([f, d]) =>
      h('span', { class: `pbar-seg fam-${f}`, style: `flex-grow:${d}`, title: `${FAMILIES[/** @type {keyof typeof FAMILIES} */ (f)]?.label || f} ${Math.round(d)} ms` })));
    const bn = bottleneck(st);
    this.text.textContent = last ? `${(last.elapsedMs / 1000).toFixed(2)} s · ${fmtBytes(last.loaded)}` : '';
    this.info.hidden = !last && !total;
    const ahead = t.aheadStages;
    const aheadTotal = Object.values(ahead).reduce((a, b) => a + b, 0);
    this.tags.replaceChildren(...[
      bn ? h('span', { class: `pbar-tag pbar-bn fam-${bn.family}`, title: `${Math.round(100 * bn.share)} % of this frame's stage time` },
        `bottleneck: ${(STAGES[bn.name] && STAGES[bn.name].label) || bn.name}`) : null,
      aheadTotal >= 1 ? h('span', { class: 'pbar-tag pbar-ahead', title: `read-ahead of other frames (${t.aheadCount} requests), not part of this frame: ${stageText(ahead, { max: 6 })}` },
        `read-ahead: ${stageText(ahead, { max: 2 })}`) : null,
    ].filter(Boolean));
    const line = (/** @type {any} */ r) => `${r.path}  ${Math.round(r.ms)} ms  ${fmtBytes(r.bytes)}${r.tier ? ' ' + r.tier : ''}\n   ${(r.stages || []).filter((/** @type {any} */ x) => x.dur >= 0.5).map((/** @type {any} */ x) => `${x.name} ${Math.round(x.dur)}${x.desc ? ` (${x.desc})` : ''}`).join(', ')}`;
    this.info.title = [`last frame ${t.frameKey || ''}${last ? `: ${fmtBytes(last.loaded)} in ${(last.elapsedMs / 1000).toFixed(2)} s` : ''}`,
      total ? `stages: ${stageText(st, { emoji: false, max: 8 })}` : '', ...t.detail.map(line),
      ...(t.aheadDetail.length ? ['read-ahead (other frames):', ...t.aheadDetail.map(line)] : [])].join('\n');
  }

  destroy() {
    for (const off of this.offs) off();
    cancelAnimationFrame(this.raf);
    this.root.remove();
  }
}
