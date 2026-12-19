// @ts-check
/**
 * Sensor Player "Sensor health" + "Display health" widget (features/sensor_health.md): a collapsible card and a header
 * chip with a green / amber / red dot.
 *
 * - Sensor health (DATA, backend /api/x/player/runs/{run}/health[...]): per-sensor rows of the current frame (radar
 *   devices, cameras, ego, GT) and a sequence strip, one cell per frame per row; a click on a cell jumps to the frame.
 * - Display health (what is DRAWN vs AVAILABLE here): points per sensor through filters / decimation, cameras (image
 *   loaded / failed / hidden), boxes drawn, WebGL vs Canvas, last render time, stale-frame guard, frame buffer, last
 *   load stages (Server-Timing bottleneck). The player hands a snapshot through `displayState()`.
 */
import { h, clear, isAbortError } from '../../core/util.js';
import { labelText } from '../../core/labels.js';
import { chipState, frameStatus, knownFinding, rowStatus, stripModel, cellWidth, colAt, statusColorVar, displayAccounting, stagesLine, fmtValue } from './player_health_logic.js';

const API = '/api/x/player';
const enc = encodeURIComponent;
const KIND_EMOJI = /** @type {Record<string, string>} */ ({ lidar: 'lidar', radar: 'radar', radar_device: 'radar', camera: 'cameras', ego: 'ego', gt: 'gt-boxes' });

/** @param {string} name */
function cssVar(name) {
  try { return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || '#888'; } catch { return '#888'; }
}

export class HealthWidget {
  /**
   * @param {{ctx: any, ts: any, chipHost: HTMLElement, host: HTMLElement, displayState: () => any}} o
   */
  constructor(o) {
    this.ctx = o.ctx;
    this.ts = o.ts;
    this.ts.health = this.ts.health ?? { open: false, tab: 'sensor', collapse: false };
    this.displayState = o.displayState;
    /** @type {any} */ this.frame = null;
    /** @type {any} */ this.seq = null;
    /** @type {string} */ this.seqKey = '';
    /** @type {any} */ this.b = null;
    /** @type {AbortController | null} */ this.frameCtl = null;
    /** @type {AbortController | null} */ this.seqCtl = null;
    /** @type {any} */ this.error = null;
    this.chip = /** @type {HTMLButtonElement} */ (h('button', { class: 'chip health-chip', title: 'Sensor health', onclick: () => this.toggle(true) },
      h('span', { class: 'diag-dot health-dot', 'data-status': 'none' }), h('span', { class: 'health-chip-text' }, labelText('sensor-health', 'health'))));
    o.chipHost.append(this.chip);
    this.body = h('div', { class: 'health-body' });
    this.head = h('button', { class: 'health-head', 'aria-expanded': 'false', onclick: () => this.toggle() });
    this.root = h('section', { class: 'card health-card' }, this.head, this.body);
    o.host.append(this.root);
    this.canvas = /** @type {HTMLCanvasElement} */ (h('canvas', { class: 'health-strip-canvas' }));
    /** @type {ReturnType<typeof stripModel> | null} */ this.model = null;
    this.cw = 6;
    this.rowH = 14;
    this.canvas.addEventListener('click', (e) => this._click(e));
    this.canvas.addEventListener('mousemove', (e) => this._hover(e));
    this.render();
  }

  /** @param {boolean} [open] */
  toggle(open) {
    this.ts.health.open = open ?? !this.ts.health.open;
    this.render();
    if (this.ts.health.open && open) this.root.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  }

  /** A new frame bundle is on screen. @param {any} b */
  setFrame(b) {
    this.b = b;
    const sk = `${b.run}\u0000${b.seq}`;
    if (sk !== this.seqKey) { this.seqKey = sk; this.seq = null; this.loadSeq(); }
    this.loadFrame();
    this.render();
  }

  async loadFrame() {
    const b = this.b;
    if (!b) return;
    if (this.frameCtl) this.frameCtl.abort();
    const ctl = this.frameCtl = new AbortController();
    try {
      const r = await this.ctx.client.get(`${API}/runs/${enc(b.run)}/health`, { seq: b.seq, frame: b.index }, { signal: ctl.signal, cache: false });
      if (ctl.signal.aborted || this.b !== b) return;
      this.frame = r;
      this.error = null;
    } catch (err) {
      if (isAbortError(err)) return;
      this.frame = null;
      this.error = err;
    }
    this.render();
  }

  async loadSeq() {
    const b = this.b;
    if (!b) return;
    if (this.seqCtl) this.seqCtl.abort();
    const ctl = this.seqCtl = new AbortController();
    try {
      const r = await this.ctx.client.get(`${API}/runs/${enc(b.run)}/health/sequence`, { seq: b.seq }, { signal: ctl.signal, cache: false });
      if (ctl.signal.aborted || `${b.run}\u0000${b.seq}` !== this.seqKey) return;
      this.seq = r;
    } catch (err) {
      if (isAbortError(err)) return;
      this.seq = { error: String(/** @type {any} */ (err).message || err) };
    }
    this.render();
  }

  /** Display state changed (frame drawn, settings, toggles): cheap when the card is closed. */
  refreshDisplay() {
    this._chip();
    if (this.ts.health.open && this.ts.health.tab === 'display') this.render();
  }

  _chip() {
    const st = chipState(this.frame, this.seq && !this.seq.error ? this.seq : null);
    const dot = /** @type {HTMLElement} */ (this.chip.querySelector('.health-dot'));
    dot.dataset.status = this.error ? 'fail' : st.status;
    /** @type {HTMLElement} */ (this.chip.querySelector('.health-chip-text')).textContent = labelText('sensor-health', this.error ? 'health ?' : st.text);
    let disp = null;
    try { disp = displayAccounting({ ...this.displayState(), health: this.frame }); } catch { disp = null; }
    this.chip.title = (this.error ? `Sensor health failed: ${this.error.message || this.error}` : st.title)
      + (disp ? `\nDisplay: ${disp.dataIssues} missing in the data, ${disp.displayIssues} not shown` : '');
  }

  render() {
    this._chip();
    const open = !!this.ts.health.open;
    this.head.setAttribute('aria-expanded', String(open));
    clear(this.head);
    const s = this.frame && this.frame.summary ? frameStatus(this.frame) : null;
    this.head.append(h('span', { class: 'health-caret' }, open ? '▾' : '▸'),
      h('span', { class: 'diag-dot', 'data-status': this.error ? 'fail' : s ? s.status : 'none' }),
      h('b', null, labelText('sensor-health', 'Sensor health')), h('span', { class: 'dim' }, ' + '), h('b', null, labelText('display-health', 'Display health')),
      h('span', { class: 'dim health-head-sub' }, s ? ` · ${s.counts.fail} fail · ${s.counts.warn} warn · ${s.counts.ok} ok items in this frame${s.known.length ? ` · ${s.known.length} known (listed, not counted)` : ''}` : this.error ? ' · failed' : ' · loading'));
    clear(this.body);
    this.body.hidden = !open;
    if (!open) return;
    const tabs = h('div', { class: 'health-tabs', role: 'tablist' },
      ['sensor', 'display'].map((t) => h('button', { class: `btn btn-ghost ${this.ts.health.tab === t ? 'active' : ''}`, role: 'tab', 'aria-selected': String(this.ts.health.tab === t),
        onclick: () => { this.ts.health.tab = t; this.render(); } }, t === 'sensor' ? 'Sensor health (data)' : 'Display health (drawn vs available)')));
    this.body.append(tabs);
    if (this.ts.health.tab === 'display') { this.body.append(this._display()); return; }
    if (this.error) { this.body.append(h('div', { class: 'player-warn' }, `Sensor health failed: ${this.error.message || this.error}`)); }
    else if (!this.frame) this.body.append(h('div', { class: 'dim' }, 'Loading sensor health…'));
    else this.body.append(this._rows());
    this.body.append(this._strip());
  }

  _rows() {
    const f = this.frame;
    const tbody = h('tbody');
    for (const r of f.rows) {
      const bad = r.items.filter((/** @type {any} */ i) => i.status !== 'ok');
      const shown = bad.length ? bad : r.items.slice(0, 1);
      const rst = rowStatus(r);          // known findings (e.g. F-58) stay listed but do not light the row
      tbody.append(h('tr', { class: `health-row st-${rst} ${r.parent ? 'health-sub' : ''}` },
        h('td', null, h('span', { class: 'diag-dot', 'data-status': rst })),
        h('td', { class: 'mono' }, labelText(KIND_EMOJI[r.kind] || '', r.parent ? `↳ ${r.label}` : r.label)),
        h('td', null, shown.map((/** @type {any} */ i) => h('div', { title: `${i.title}: ${fmtValue(i.value)}\nexpected: ${fmtValue(i.expected)}${i.hint ? '\n' + i.hint : ''}` },
          h('span', { class: `health-item st-${knownFinding(i) ? 'known' : i.status}` }, i.title), ': ', fmtValue(i.value),
          knownFinding(i) ? h('span', { class: 'badge badge-neutral', title: 'a known finding (docs/ground_truth/11_findings.md): listed, not counted in the badge' }, `known ${knownFinding(i)}`) : null,
          i.expected !== null && i.expected !== undefined && i.status !== 'ok' ? h('span', { class: 'dim' }, ` (expected ${fmtValue(i.expected)})`) : null,
          i.hint && i.status !== 'ok' ? h('div', { class: 'dim health-hint' }, i.hint) : null))),
        h('td', { class: 'dim health-okcount' }, `${r.items.length - bad.length}/${r.items.length} ok`)));
    }
    return h('div', { class: 'health-table-wrap' }, h('table', { class: 'tbl compact health-table' },
      h('thead', null, h('tr', null, ['', 'sensor', 'items (worst first; hover for expected + hint)', ''].map((x) => h('th', null, x)))), tbody),
    h('div', { class: 'dim' }, `frame ${f.seq}#${f.index} · medians over ${f.baseline.frames} frames (devices: ${f.baseline.sampled} sampled) · observations about the bundle, not the drawing`));
  }

  _strip() {
    const wrap = h('div', { class: 'health-strip' });
    if (!this.seq) { wrap.append(h('div', { class: 'dim' }, 'Loading sequence strip…')); return wrap; }
    if (this.seq.error) { wrap.append(h('div', { class: 'player-warn' }, `Sequence strip failed: ${this.seq.error}`)); return wrap; }
    const cur = this.b ? this.b.index : -1;
    const m = this.model = stripModel(this.seq, cur, { collapse: !!this.ts.health.collapse });
    const sum = this.seq.summary;
    wrap.append(h('div', { class: 'health-strip-head' },
      h('b', null, 'Sequence strip'),
      h('span', { class: 'dim' }, ` ${m.frames.length} of ${this.seq.total_frames} frames${this.seq.stride > 1 ? ` (every ${this.seq.stride}.)` : ''} · click a cell to jump · `),
      h('label', { class: 'field' }, h('input', { type: 'checkbox', checked: !!this.ts.health.collapse, onchange: (/** @type {Event} */ e) => { this.ts.health.collapse = /** @type {HTMLInputElement} */ (e.target).checked; this.render(); } }), h('span', null, 'fold radar devices')),
      h('span', { class: 'health-legend' }, ['ok', 'warn', 'fail', 'skip'].map((st) => h('span', { class: 'legend-item' }, h('span', { class: 'legend-swatch', style: `background:var(${statusColorVar(st)})` }), st === 'skip' ? 'not captured' : st)))));
    const labels = h('div', { class: 'health-strip-labels' }, m.rows.map((r) => h('div', { class: `health-strip-label ${r.parent ? 'health-sub' : ''}`, title: `${r.id}: ${r.counts.fail} fail, ${r.counts.warn} warn frames`, style: `height:${this.rowH}px` },
      h('span', { class: 'diag-dot', 'data-status': r.status }), ' ', r.label)));
    const area = h('div', { class: 'health-strip-area' }, this.canvas);
    wrap.append(h('div', { class: 'health-strip-grid' }, labels, area));
    if (sum.worst && sum.worst.length) {
      wrap.append(h('div', { class: 'health-worst' }, h('b', null, 'Worst over the sequence: '),
        h('ul', null, sum.worst.slice(0, 6).map((/** @type {any} */ w) => h('li', null,
          h('span', { class: `health-item st-${w.status}` }, w.status), ` ${w.row} · ${w.example} — ${w.frames} frame${w.frames === 1 ? '' : 's'} `,
          h('button', { class: 'btn btn-ghost btn-xs', onclick: () => this.jump(w.first) }, `first: #${w.first}`))))));
    }
    requestAnimationFrame(() => this._drawStrip(area));
    return wrap;
  }

  /** @param {HTMLElement} area */
  _drawStrip(area) {
    const m = this.model;
    if (!m) return;
    const width = Math.max(120, area.clientWidth || 600);
    this.cw = cellWidth(width, m.frames.length);
    const dpr = window.devicePixelRatio || 1;
    const W = this.cw * m.frames.length, H = this.rowH * m.rows.length;
    this.canvas.width = Math.round(W * dpr);
    this.canvas.height = Math.round(H * dpr);
    this.canvas.style.width = `${W}px`;
    this.canvas.style.height = `${H}px`;
    const c = this.canvas.getContext('2d');
    if (!c) return;
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    /** @type {Record<string, string>} */
    const col = { ok: cssVar('--ok'), warn: cssVar('--warn'), fail: cssVar('--err'), skip: cssVar('--below'), none: cssVar('--bg-2') };
    const gap = this.cw >= 5 ? 1 : 0;
    m.rows.forEach((r, y) => {
      r.cells.forEach((cell, x) => {
        c.fillStyle = col[cell.status] || col.none;
        c.globalAlpha = cell.status === 'ok' ? 0.55 : 1;
        c.fillRect(x * this.cw, y * this.rowH + 1, this.cw - gap, this.rowH - 2);
      });
    });
    c.globalAlpha = 1;
    if (m.currentCol >= 0) {
      c.strokeStyle = cssVar('--select');
      c.lineWidth = 2;
      c.strokeRect(m.currentCol * this.cw + 1, 1, Math.max(2, this.cw - 2), H - 2);
    }
  }

  /** @param {MouseEvent} e */
  _cell(e) {
    const m = this.model;
    if (!m) return null;
    const r = this.canvas.getBoundingClientRect();
    const x = colAt(e.clientX - r.left, m.frames.length, this.cw);
    const y = Math.floor((e.clientY - r.top) / this.rowH);
    if (x < 0 || y < 0 || y >= m.rows.length) return null;
    return { row: m.rows[y], cell: m.rows[y].cells[x] };
  }

  /** @param {MouseEvent} e */
  _hover(e) {
    const got = this._cell(e);
    this.canvas.title = got ? `${got.row.label} · frame ${got.cell.frame}: ${got.cell.status === 'skip' ? 'not captured (recorder background frame)' : got.cell.status}${got.cell.reason ? '\n' + got.cell.reason : ''}` : '';
  }

  /** @param {MouseEvent} e */
  _click(e) {
    const got = this._cell(e);
    if (got) this.jump(got.cell.frame);
  }

  /** @param {number} frame */
  jump(frame) {
    if (Number.isFinite(frame)) this.ctx.store.set({ frame });
  }

  _display() {
    let st;
    try { st = this.displayState(); } catch (err) { return h('div', { class: 'player-warn' }, `display state unavailable: ${/** @type {any} */ (err).message}`); }
    const acc = displayAccounting({ ...st, health: this.frame });
    const verdict = (/** @type {{where: string, text: string}} */ v) => h('span', { class: `health-where where-${v.where}` }, v.where === 'ok' ? 'shown' : v.where === 'data' ? 'DATA' : 'DISPLAY', ' ', h('span', null, v.text));
    const sens = h('table', { class: 'tbl compact health-table num-right' },
      h('thead', null, h('tr', null, ['sensor', 'in bundle', 'received', 'tab filters −', 'settings filters −', 'decimation −', 'drawn', 'verdict'].map((x) => h('th', null, x)))),
      h('tbody', null, acc.sensors.map((x) => h('tr', null,
        h('td', { class: 'mono' }, labelText(KIND_EMOJI[x.kind] || '', x.id)), h('td', null, x.missing ? '—' : x.total), h('td', null, x.loaded ? x.received : '—'),
        h('td', null, x.removed.tab || ''), h('td', null, x.removed.settings || ''),
        h('td', { title: `${x.decimation.strategy}, cap ${x.decimation.cap}` }, x.removed.decimation ? `${x.removed.decimation} (${x.decimation.strategy}, cap ${x.decimation.cap})` : `cap ${x.decimation.cap}`),
        h('td', null, x.enabled ? x.drawn : 0), h('td', { style: 'text-align:left' }, verdict(x.verdict))))));
    const camRows = acc.cameras.map((c) => h('tr', null, h('td', { class: 'mono' }, labelText('cameras', c.id)), h('td', null, c.image ? 'yes' : 'no'),
      h('td', null, c.state), h('td', null, c.mode || '—'), h('td', null, c.drawnImage ? 'yes' : 'no'), h('td', null, c.boxes ?? '—'), h('td', null, verdict(c.verdict))));
    const cams = h('table', { class: 'tbl compact health-table' },
      h('thead', null, h('tr', null, ['camera', 'image in bundle', 'image', 'view', 'drawn', 'boxes', 'verdict'].map((x) => h('th', null, x)))), h('tbody', null, camRows));
    const fb = st.frameBuffer || {};
    const MB = 2 ** 20;
    const t = st.timing || {};
    const rows = [
      ['renderer', st.renderer ? `${st.renderer.webgl ? 'WebGL2' : 'Canvas 2D fallback'}${st.renderer.bevGl === false && st.renderer.webgl ? ' (BEV fell back to Canvas)' : ''}` : '—'],
      ['last frame', t.total !== undefined ? `${Math.round(t.total)} ms (data ${Math.round(t.data)} · draw ${Math.round(t.draw)} · images ${Math.round(t.images)})` : 'not rendered yet'],
      ['stale-frame guard', st.stale ? `${st.stale.dropped} stale loads dropped · view ${st.stale.state}` : '—'],
      ['frame buffer', `${(fb.used_bytes / MB || 0).toFixed(0)} / ${(fb.budget_bytes / MB || 0).toFixed(0)} MB · ${fb.items ?? 0} clouds · in flight ${fb.inflight ?? 0} · queued ${fb.queued ?? 0} · hits ${fb.hits ?? 0} / misses ${fb.misses ?? 0} · prefetch hits ${fb.prefetch_hits ?? 0} · ±${fb.ahead ?? 0}/${fb.behind ?? 0}`],
      ['last load stages', stagesLine(st.stages)],
      ['boxes', st.boxes ? `GT ${st.boxes.gtDrawn} of ${st.boxes.gtAvailable} drawn · detections ${st.boxes.detDrawn} of ${st.boxes.detAvailable} (score / class / status filters)` : '—'],
      ['backend decimation', st.serverDecimated || 'none'],
      ['camera overlays', st.cameras ? `${st.cameras.enabled ? 'cameras on' : 'cameras off'} · points ${st.cameras.overlayPoints ? 'on' : 'off'} · boxes ${st.cameras.overlayBoxes ? 'on' : 'off'} · ${st.cameras.mode}` : '—'],
    ];
    const kvEl = h('dl', { class: 'kv' });
    for (const [k, v] of rows) kvEl.append(h('dt', null, k), h('dd', null, v));
    return h('div', { class: 'health-display' },
      h('div', { class: 'health-summary' }, acc.issues.length ? `${acc.dataIssues} missing in the DATA · ${acc.displayIssues} available but not SHOWN` : 'everything available is drawn'),
      h('div', { class: 'section-title' }, 'Points'), sens,
      h('div', { class: 'section-title' }, 'Cameras'), acc.cameras.length ? cams : h('div', { class: 'dim' }, 'this frame has no cameras'),
      h('div', { class: 'section-title' }, 'Renderer and loading'), kvEl);
  }

  destroy() {
    if (this.frameCtl) this.frameCtl.abort();
    if (this.seqCtl) this.seqCtl.abort();
    this.chip.remove();
    this.root.remove();
  }
}

export const HEALTH_CSS = `
.health-card { padding: 0; }
.health-head { display: flex; align-items: center; gap: 6px; width: 100%; background: none; border: 0; color: inherit; padding: 6px 10px; cursor: pointer; text-align: left; font: inherit; }
.health-head .diag-dot { cursor: inherit; }
.health-body { padding: 4px 10px 10px; }
.health-body[hidden] { display: none; }
.health-tabs { display: flex; gap: 4px; margin-bottom: 6px; }
.health-tabs .active { border-color: var(--accent); color: var(--accent); }
.health-table td { vertical-align: top; }
.health-table-wrap { max-height: 360px; overflow: auto; }
.health-sub td:nth-child(2), .health-strip-label.health-sub { padding-left: 14px; }
.health-item { font-weight: 600; }
.health-item.st-warn { color: var(--warn); } .health-item.st-fail { color: var(--err); } .health-item.st-ok { color: var(--ok); }
.health-hint { font-size: var(--fs-xs); }
.health-okcount, .health-table td.mono { white-space: nowrap; }
.health-strip { margin-top: 8px; }
.health-strip-head { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 8px; margin-bottom: 4px; }
.health-legend { display: inline-flex; gap: 8px; font-size: var(--fs-xs); }
.health-strip-grid { display: grid; grid-template-columns: minmax(120px, 200px) minmax(0, 1fr); gap: 6px; }
.health-strip-label { font-size: 11px; line-height: 14px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; display: flex; align-items: center; gap: 3px; }
.health-strip-label .diag-dot { width: 8px; height: 8px; flex: none; }
.health-strip-area { min-width: 0; overflow-x: auto; }
.health-strip-canvas { display: block; cursor: pointer; }
.health-worst ul { margin: 2px 0 0 16px; padding: 0; font-size: var(--fs-xs); }
.health-where { font-size: var(--fs-xs); }
.health-where.where-data { color: var(--err); } .health-where.where-display { color: var(--warn); } .health-where.where-ok { color: var(--ok); }
.health-where > span { color: var(--text); }
.health-summary { font-weight: 600; margin-bottom: 4px; }
.health-chip .diag-dot { width: 9px; height: 9px; display: inline-block; vertical-align: middle; margin-right: 4px; }
.diag-dot[data-status="none"] { background: var(--below); }
`;
