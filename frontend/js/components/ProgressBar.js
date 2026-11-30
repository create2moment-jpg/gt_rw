// @ts-check
/**
 * Slim loading bar under the top bar (core/progress.js aggregates; core/stages.js names the stages): theme gradient,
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
  /** @param {HTMLElement} parent @param {{enabled?: () => boolean, bus?: any, store?: any}} [o] */
  constructor(parent, o = {}) {
    this.enabled = o.enabled || (() => true);
    this.tracker = new LoadTracker();
    this.fill = h('div', { class: 'pbar-fill' });
    this.text = h('span', { class: 'pbar-text mono' });
    this.tags = h('span', { class: 'pbar-tags' });
    this.stack = h('span', { class: 'pbar-stack', 'aria-hidden': 'true' });
    this.info = h('div', { class: 'pbar-info' }, this.stack, this.text, this.tags);
    this.root = h('div', { class: 'pbar', 'aria-hidden': 'true', hidden: true }, this.fill, this.info);
    parent.appendChild(this.root);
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
        if (this.shown) this.renderSummary();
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
    const s = this.tracker.state();
    if (!this.enabled() || (!s.visible && !this.shown)) return;
    if (s.visible) {
      clearTimeout(this.hideTimer);
      this.shown = true;
      this.root.hidden = false;
      this.root.classList.toggle('indeterminate', s.frac === null);
      this.fill.style.transform = `scaleX(${s.frac === null ? 0.35 : Math.max(0.03, s.frac)})`;
      this.text.textContent = progressText(s);
      this.stack.replaceChildren();
      this.tags.replaceChildren(...s.tiers.slice(0, 3).map((t) => h('span', { class: `pbar-tag tier-${t.cls}`, title: `${t.label}: ${fmtBytes(t.bytes)} this load${t.typical ? ` (typical ${t.typical})` : ''}` }, t.short)));
      return;
    }
    if (!s.active && this.shown) {          // finished: fill, show the stage summary, then fade out
      this.fill.style.transform = 'scaleX(1)';
      this.renderSummary();
      clearTimeout(this.hideTimer);
      this.hideTimer = setTimeout(() => { this.root.hidden = true; this.shown = false; this.fill.style.transform = 'scaleX(0)'; }, SUMMARY_MS);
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
    this.text.textContent = `${last ? `${fmtBytes(last.loaded)} in ${(last.elapsedMs / 1000).toFixed(2)} s` : ''}${total ? ' · ' + stageText(st, { emoji, max: 4 }) : ''}`;
    const ahead = t.aheadStages;
    const aheadTotal = Object.values(ahead).reduce((a, b) => a + b, 0);
    this.tags.replaceChildren(...[
      bn ? h('span', { class: `pbar-tag pbar-bn fam-${bn.family}`, title: `${Math.round(100 * bn.share)} % of this frame's stage time` },
        `bottleneck: ${(STAGES[bn.name] && STAGES[bn.name].label) || bn.name}`) : null,
      aheadTotal >= 1 ? h('span', { class: 'pbar-tag pbar-ahead', title: `read-ahead of other frames (${t.aheadCount} requests), not part of this frame: ${stageText(ahead, { max: 6 })}` },
        `read-ahead: ${stageText(ahead, { max: 2 })}`) : null,
    ].filter(Boolean));
    const line = (/** @type {any} */ r) => `${r.path}  ${Math.round(r.ms)} ms  ${fmtBytes(r.bytes)}${r.tier ? ' ' + r.tier : ''}\n   ${(r.stages || []).filter((/** @type {any} */ x) => x.dur >= 0.5).map((/** @type {any} */ x) => `${x.name} ${Math.round(x.dur)}${x.desc ? ` (${x.desc})` : ''}`).join(', ')}`;
    this.info.title = [`frame ${t.frameKey || ''}`, ...t.detail.map(line),
      ...(t.aheadDetail.length ? ['read-ahead (other frames):', ...t.aheadDetail.map(line)] : [])].join('\n');
  }

  destroy() {
    for (const off of this.offs) off();
    cancelAnimationFrame(this.raf);
    this.root.remove();
  }
}
