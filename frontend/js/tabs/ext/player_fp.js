// @ts-check
/**
 * Sensor Player, false-positive analysis (hooks called from player.js):
 *  - Focus: centre and zoom BEV and 3D on the selected det / GT box (also when it arrives via the URL), Fit returns;
 *    auto-focus is the setting `player.focus.auto` (default on); the selected box is outlined in the camera views.
 *  - FP navigation: previous / next FP in the sequence (then the following sequences), FP marks on a timeline strip.
 *  - "Why might this be FP?": detection hypotheses (frame analysis) and sensor hints (knowledge base) in one card.
 *  - Track history of the selected detection: per-frame strip (status, score, lidar / radar points, obs/exp, Doppler ok).
 * Pure logic: player_fp_logic.js. Backend: .../track/{seq} and .../fp/{seq} (det3d_track_history.py).
 */
import { h, clear, isAbortError } from '../../core/util.js';
import { card, badge, hypBadge, evidenceText, loading, errorBox } from '../../components/ui.js';
import { Timeline } from '../../components/Timeline.js';
import { palette } from '../../core/colors.js';
import { frameList } from '../../core/frameIndex.js';
import { settings } from '../../core/settings.js';
import {
  bevFocusView, orbitFocus, pickFocusBox, focusAction, isLabelled, whyEntries, trackModel, barHeight, fpNeighbour, fpEdge, fpMarkers, neighbourSequences,
} from './player_fp_logic.js';

const API = '/api/x/player';
const enc = encodeURIComponent;
const STYLE_ID = 'player-fp-styles';
const TRACK_ROWS = /** @type {Array<[string, string, string]>} */ ([
  ['score', 'score', '0..1'], ['lidar', 'lidar pts', 'points in the box'], ['radar', 'radar pts', 'points in the box'],
  ['obs', 'obs/exp', 'observed / expected lidar points'], ['doppler', 'Doppler ok', 'fraction of radar points consistent with the box velocity'],
]);

/**
 * @typedef {Object} FpEnv
 * @property {import('../registry.js').AppContext} ctx
 * @property {any} bev BevCanvas
 * @property {any} orbit OrbitView
 * @property {any} ts tab state (ts.bevView = the view restored on a remount; ts.lastPick = 'det' | 'gt', the kind the user last picked)
 * @property {() => any} bundle current FrameBundle (or null)
 * @property {() => {x: number[], y: number[]}} bevExtent range used by Fit
 * @property {() => void} refreshViews redraw the views after the camera / selection changed
 * @property {() => boolean} [autoFocus] false: a new selection does not move the views (the setting player.focus.auto still applies)
 */

/** @param {FpEnv} env */
export function createFp(env) {
  injectStyles();
  const { ctx, bev, orbit } = env;
  const { ts } = env;
  /** the focused selection: base key of the box (kind + track or id), or null when the full view is shown */
  let focused = /** @type {string | null} */ (null);
  /** base key and frame of the box the focus last acted on (null after a jump: the next arrival focuses again) */
  let lastAuto = /** @type {{base: string, frame: number} | null} */ (null);
  /** FP search in flight: token (a newer click wins) and its abort controller */
  let goToken = 0;
  let goCtl = /** @type {AbortController | null} */ (null);
  /** @type {Map<string, any>} fp index per run|seq|thresholds */
  const fpCache = new Map();
  let fpData = /** @type {any} */ (null);
  let fpKey = '';
  /** @type {AbortController | null} */
  let fpCtl = null;
  /** @type {AbortController | null} */
  let trCtl = null;
  /** @type {{key: string, tid: number, resp: any} | null} */
  let trMemo = null;

  // ------------------------------------------------------------------ focus
  const autoBox = /** @type {HTMLInputElement} */ (h('input', { type: 'checkbox', checked: settings.get('player.focus.auto', true) !== false,
    onchange: (/** @type {Event} */ e) => {
      const v = /** @type {HTMLInputElement} */ (e.target).checked;
      settings.put({ 'player.focus.auto': v }).catch((err) => ctx.bus.emit('toast', { kind: 'error', message: `player.focus.auto: ${err.message}` }));
      if (v) sync();
    } }));
  const focusBtn = h('button', { class: 'btn btn-ghost', disabled: true, title: 'Centre and zoom BEV and 3D on the selected box (padding 3x the box, at least 15 m)', onclick: () => focus() }, 'Focus');
  const focusBar = h('span', { class: 'player-focus', role: 'group', 'aria-label': 'Focus on the selected box' },
    focusBtn,
    h('label', { class: 'field', title: 'Focus automatically when a box is selected (setting player.focus.auto)' }, autoBox, h('span', null, 'auto-focus')));
  const unSet = settings.on('player.focus.auto', (_k, v) => { autoBox.checked = v !== false; });

  /** Selected box of the frame on screen, or null (also null while the store is ahead of the drawn frame). */
  function selected() {
    const b = env.bundle();
    const s = ctx.store.getState();
    if (!b || s.seq !== b.seq || s.frame !== b.index) return null;
    const f = pickFocusBox(s, b.fi, ts.lastPick);
    if (!f) return null;
    const tracked = f.box.track_id !== null && f.box.track_id !== undefined && f.box.track_id >= 0;
    return { ...f, tracked, frame: b.index, base: `${f.kind}|${tracked ? 't' + f.box.track_id : 'i' + f.id}` };
  }

  /** Remember the current BEV view in the tab state so a remount restores it. */
  function saveView() { ts.bevView = bev.getView(); }

  /** The user panned / zoomed: the view is no longer the focused one. */
  function userMoved() {
    if (focused === null) return;
    focused = null;
    updateBar();
  }
  orbit.canvas.addEventListener('mousemove', (/** @type {MouseEvent} */ e) => { if (e.buttons) userMoved(); });
  orbit.canvas.addEventListener('wheel', () => userMoved(), { passive: true });
  /** Esc leaves a focused view (a click on empty space clears the selection but keeps the view). @param {KeyboardEvent} e */
  const onKey = (e) => {
    const t = /** @type {HTMLElement | null} */ (e.target);
    if (e.key !== 'Escape' || focused === null || (t && /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName))) return;
    fit();
  };
  window.addEventListener('keydown', onKey);

  function focus() {
    const sel = selected();
    if (!sel) return;
    bev.setView(bevFocusView(sel.box, bev.width, bev.height), { silent: true });
    const o = orbitFocus(sel.box);
    orbit.cam.target = o.target;
    orbit.cam.dist = o.dist;
    orbit.requestDraw();
    saveView();
    focused = sel.base;
    lastAuto = { base: sel.base, frame: sel.frame };
    updateBar();
  }

  /** Back to the full view: BEV fit and the default 3D camera. */
  function fit() {
    const was = focused;
    bev.fit(env.bevExtent());
    if (was) orbit.reset();
    focused = null;
    saveView();
    updateBar();
  }

  /** Keep a focused view on the box while stepping frames: pan only, the zoom stays. @param {{box: any}} sel */
  function follow(sel) {
    bev.setView({ cx: sel.box.center[0], cy: sel.box.center[1] }, { silent: true });
    saveView();
    lastAuto = { base: sel.base, frame: sel.frame };
    orbit.cam.target = [sel.box.center[0], sel.box.center[1], sel.box.center[2] ?? 0];
    orbit.requestDraw();
  }

  /**
   * Called after a frame was drawn and when the selection changed: auto-focus a newly selected box, follow a focused
   * one, drop the focus of an untracked box after a frame step. A cleared selection keeps the view (Esc / Fit leave it).
   */
  function sync() {
    const sel = selected();
    if (!sel) {
      const s = ctx.store.getState();
      const b = env.bundle();
      if (s.selectedDet === null && s.selectedGt === null) lastAuto = null;
      if (b && s.seq === b.seq && s.frame === b.index) updateBar();
      return;
    }
    updateBar();
    const act = focusAction(sel, { last: lastAuto, focused }, settings.get('player.focus.auto', true) !== false && (!env.autoFocus || env.autoFocus()));
    if (act === 'focus') requestAnimationFrame(() => { if (selected()?.base === sel.base) focus(); });
    else if (act === 'follow') follow(sel);
    else if (act === 'drop') { focused = null; updateBar(); }
  }

  function updateBar() {
    const sel = selected();
    /** @type {HTMLButtonElement} */ (focusBtn).disabled = !sel;
    focusBtn.classList.toggle('active', !!sel && focused === sel.base);
  }

  // ------------------------------------------------------------------ FP navigation + timeline strip
  const navPrev = h('button', { class: 'btn btn-ghost', title: 'Previous frame with an FP (class / score filters apply)', onclick: () => go(-1) }, '◀ prev FP');
  const navNext = h('button', { class: 'btn btn-ghost', title: 'Next frame with an FP (class / score filters apply)', onclick: () => go(1) }, 'next FP ▶');
  const navInfo = h('span', { class: 'dim player-fpbar-info' });
  const tlHost = h('div', { class: 'player-fpbar-tl' });
  const fpBar = h('div', { class: 'player-fpbar', role: 'group', 'aria-label': 'False-positive navigation', hidden: true }, navPrev, navNext, navInfo, tlHost);
  /** @type {Timeline | null} */
  let tl = null;

  /** The filters the views apply (class, score, status, search, slot type, range), plus the names the search needs. */
  function filters() {
    const b = env.bundle();
    return { ...ctx.store.getState().filters, classNames: b ? b.model.classes : [], layout: b ? b.model.profile : null };
  }

  /** Frames of a sequence in the manifest: a live run grows, and the FP index of a shorter sequence is stale. */
  const seqLen = (/** @type {any} */ b, /** @type {string} */ seq) => frameList(b.manifest, seq).length;

  /** @param {string} seq @param {AbortSignal} [signal] @returns {Promise<any>} */
  async function loadFp(seq, signal) {
    const b = env.bundle();
    const f = ctx.store.getState().filters;
    const n = seqLen(b, seq);
    const key = `${b.run}|${seq}|${f.scoreThr}|${f.distThr}|${n}`;
    if (fpCache.has(key)) return fpCache.get(key);
    const r = await ctx.client.get(`${API}/runs/${enc(b.run)}/fp/${enc(seq)}`, { score_thr: f.scoreThr, dist_thr: f.distThr, n_frames: n }, { signal: signal || (fpCtl ? fpCtl.signal : undefined), as: 'json', cache: true });
    if (fpCache.size > 24) fpCache.clear();
    fpCache.set(key, r);
    return r;
  }

  /** Load the FP index of the sequence on screen when the run / sequence / thresholds changed; redraw the bar. */
  function refreshFp() {
    const b = env.bundle();
    if (!b) { fpBar.hidden = true; return; }
    const f = ctx.store.getState().filters;
    const key = `${b.run}|${b.seq}|${f.scoreThr}|${f.distThr}|${seqLen(b, b.seq)}`;
    if (key === fpKey) { renderBar(); return; }
    fpKey = key;
    fpData = null;
    if (fpCtl) fpCtl.abort();
    fpCtl = new AbortController();
    renderBar();
    loadFp(b.seq).then((r) => { if (fpKey === key) { fpData = r; renderBar(); } })
      .catch((err) => { if (!isAbortError(err) && fpKey === key) { fpData = { error: err }; renderBar(); } });
  }

  function renderBar() {
    const b = env.bundle();
    if (!b) { fpBar.hidden = true; return; }
    const s = ctx.store.getState();
    fpBar.hidden = b.manifest?.model?.head_type === 'none';        // sensor data without a model: there are no detections to step through
    if (fpBar.hidden) return;
    if (!fpData) { navInfo.textContent = 'FP index …'; setNav(false); return; }
    if (fpData.error) { navInfo.textContent = `FP index failed: ${fpData.error.message || fpData.error}`; setNav(false); return; }
    if (!fpData.labelled) { navInfo.textContent = 'no labelled GT in this run: FP status is not evidence'; setNav(false); return; }
    const f = filters();
    const marks = fpMarkers(fpData, f, palette().fp);
    const n = marks.length;
    navInfo.textContent = `${n} frame${n === 1 ? '' : 's'} with FP in ${b.seq} (score ≥ ${s.filters.scoreThr}${f.classes ? ', class filter' : ''})${fpData.truncated ? ' · first frames only' : ''}`;
    setNav(true);
    if (!tl) tl = new Timeline(tlHost, { height: 30, onSeek: (fr) => ctx.store.set({ frame: fr }), ariaLabel: 'FP frames of the sequence (click to jump)' });
    tl.setFrames(frameList(b.manifest, b.seq));
    tl.setCursor(s.frame);
    tl.setMarkers(marks);
  }

  /** @param {boolean} on */
  function setNav(on) {
    for (const x of [navPrev, navNext]) /** @type {HTMLButtonElement} */ (x).disabled = !on;
    tlHost.hidden = !on;
  }

  /** Busy state of the buttons while a search into the following sequences runs; a new click cancels it. @param {string | null} text */
  function setBusy(text) {
    for (const x of [navPrev, navNext]) x.classList.toggle('busy', text !== null);
    if (text !== null) navInfo.textContent = text;
    else renderBar();
  }

  /** @param {-1 | 1} dir */
  async function go(dir) {
    const b = env.bundle();
    if (!b || !fpData || fpData.error || !fpData.labelled) return;
    if (goCtl) goCtl.abort();          // a newer click replaces a search still running
    const ctl = goCtl = new AbortController();
    const token = ++goToken;
    const stale = () => token !== goToken || ctl.signal.aborted;
    const s = ctx.store.getState();
    const f = filters();
    let hit = fpNeighbour(fpData, s.frame, dir, f);
    let seq = b.seq;
    if (!hit) {
      const seqs = (b.manifest.sequences || []).map((/** @type {any} */ x) => x.id);
      const next = neighbourSequences(seqs, b.seq, dir).slice(0, 8);
      for (const [k, sq] of next.entries()) {
        setBusy(`looking for the ${dir > 0 ? 'next' : 'previous'} FP in ${sq} (${k + 1} of ${next.length}) …`);
        try { hit = fpEdge(await loadFp(sq, ctl.signal), dir, f); } catch (err) { if (isAbortError(err) || stale()) { if (token === goToken) setBusy(null); return; } hit = null; }
        if (stale()) return;
        if (hit) { seq = sq; break; }
      }
    }
    if (stale()) return;
    goCtl = null;
    setBusy(null);
    if (!hit) { ctx.bus.emit('toast', { message: `no ${dir > 0 ? 'later' : 'earlier'} frame with a visible FP` }); return; }
    lastAuto = null;                   // arriving by the buttons always focuses, also when the detection id is unchanged
    ts.lastPick = 'det';
    ctx.store.set({ seq, frame: hit.frame, selectedDet: hit.detId, selectedQuery: null, selectedTrack: null, selectedGt: null });
    sync();
  }

  // ------------------------------------------------------------------ "why FP"
  /**
   * Cards for the hints of a box: for an FP detection the single "Why might this be FP?" card (analysis hypotheses and
   * sensor hints together), else the plain hints card.
   * @param {any} r /box answer @param {(hints: any[]) => Node} hintsBlock
   */
  function hintCards(r, hintsBlock) {
    const b = env.bundle();
    const ana = b && r.stats.kind === 'det' && isLabelled(b) ? b.fi.detAna.get(r.box.id) : null;   // no labels: no FP status, no why-FP
    if (!ana || ana.status !== 'FP') return [card(`Interpretation hints (${r.hints.length})`, hintsBlock(r.hints), { kind: 'hypothesis', subtitle: r.hint_label })];
    const w = whyEntries(ana, r.hints);
    const hyps = w.hyps.length
      ? h('div', { class: 'hyp-list' }, w.hyps.map((/** @type {any} */ x) => h('div', { class: 'hyp-row' }, hypBadge(x), h('div', { class: 'hyp-evidence' }, evidenceText(x.evidence)))))
      : h('div', { class: 'dim' }, 'No detection hypothesis rule fired for this FP.');
    return [card('Why might this be FP?', [
      h('div', { class: 'section-title' }, 'Detection analysis'), hyps,
      h('div', { class: 'section-title' }, `Sensor evidence (${r.hints.length})`), hintsBlock(r.hints),
      h('div', { class: 'dim player-fp-note' }, 'Suggested explanations, not findings: the detection analysis (localisation, carry-over, ...) and the sensor hints are the existing rule sets.'),
    ], { kind: 'hypothesis', subtitle: `${w.hyps.length} detection hypothes${w.hyps.length === 1 ? 'is' : 'es'} · ${r.hints.length} sensor hint${r.hints.length === 1 ? '' : 's'}` })];
  }

  // ------------------------------------------------------------------ track history
  /**
   * Track-history card of the selected detection (loads in the background); null for GT boxes and untracked detections.
   * @param {any} r /box answer
   */
  function trackCard(r) {
    const tid = r.box.track_id;
    if (r.stats.kind !== 'det' || tid === null || tid === undefined || tid < 0) return null;
    return trackCardFor(tid, '');
  }

  /** The track of a strip the user clicked is not drawn in this frame: keep its history card (selection stays on the track). @param {number | null} tid */
  function absentTrackCard(tid) {
    return tid !== null && tid !== undefined && trMemo && trMemo.tid === tid ? trackCardFor(tid, 'not present in this frame · ') : null;
  }

  /** @param {number} tid @param {string} note */
  function trackCardFor(tid, note) {
    const b = env.bundle();
    if (!b) return null;
    const body = h('div', null, loading('Loading track history…'));
    const host = card(`Track history · track ${tid}`, body, { kind: 'observation', subtitle: `${note}per frame of the sequence, same statistics as the box card` });
    if (trCtl) trCtl.abort();
    const ctl = trCtl = new AbortController();
    const s = ctx.store.getState();
    const key = `${b.run}|${b.seq}|${tid}|${s.filters.scoreThr}|${s.filters.distThr}|${seqLen(b, b.seq)}`;
    const done = (/** @type {any} */ resp) => { clear(body); body.append(trackBody(resp, b, tid)); };
    const m = trMemo;
    if (m && m.key === key && m.resp.window && b.index >= m.resp.window[0] && b.index <= m.resp.window[1]) { done(m.resp); return host; }
    ctx.client.get(`${API}/runs/${enc(b.run)}/track/${enc(b.seq)}`, { track: tid, frame: b.index, score_thr: s.filters.scoreThr, dist_thr: s.filters.distThr }, { signal: ctl.signal, as: 'json', cache: true })
      .then((resp) => { trMemo = { key, tid, resp }; done(resp); })
      .catch((err) => { if (isAbortError(err)) return; clear(body); body.append(errorBox(err)); });
    return host;
  }

  /** @param {any} resp @param {any} b @param {number} tid */
  function trackBody(resp, b, tid) {
    const m = trackModel(resp, b.index);
    const pal = palette();
    const n = m.cols.length;
    const colour = (/** @type {string} */ st) => (st === 'FP' ? pal.fp : st === 'TP' ? pal.tp : st === 'BELOW' ? pal.below : st === 'unlabelled' ? pal.below : 'transparent');
    const jump = (/** @type {number} */ fr) => ctx.store.set({ frame: fr });
    const cell = (/** @type {any} */ c, /** @type {string} */ inner, /** @type {string} */ title) => h('button', {
      class: `player-tr-cell ${c.current ? 'cur' : ''} ${c.present ? '' : 'absent'}`, title, 'aria-label': title, onclick: () => jump(c.index) }, inner ? h('span', { class: 'bar', style: inner }) : null);
    const status = h('div', { class: 'player-tr-cells', style: `grid-template-columns:repeat(${n}, minmax(4px, 1fr))` }, m.cols.map((/** @type {any} */ c) => {
      const t = `frame ${c.index}: ${c.present ? `${c.status === 'unlabelled' ? 'no status (no labels)' : c.status}, score ${c.score}${c.range !== null ? `, ${c.range} m` : ''}` : 'track not present'}`;
      return cell(c, c.present ? `height:100%;background:${colour(c.status)}` : '', t);
    }));
    const rows = TRACK_ROWS.map(([key, label, tip]) => {
      const max = key === 'lidar' ? m.maxLidar : key === 'radar' ? m.maxRadar : key === 'obs' ? m.maxObs : 1;
      return h('div', { class: 'player-tr-row' }, h('span', { class: 'player-tr-label', title: tip }, label),
        h('div', { class: 'player-tr-cells', style: `grid-template-columns:repeat(${n}, minmax(4px, 1fr))` }, m.cols.map((/** @type {any} */ c) => {
          const v = c[key];
          const t = `frame ${c.index}: ${label} ${v === null || v === undefined ? '—' : v}${c.present ? ` (${c.status})` : ''}`;
          return cell(c, v === null || v === undefined ? '' : `height:${Math.round(100 * barHeight(v, max))}%;background:${colour(c.status)}`, t);
        })));
    });
    const link = h('button', { class: 'btn btn-ghost', title: 'Open the radar attributes tab (track view) for this track', onclick: () => {
      Object.assign(ctx.tabState('radar_attrs'), { view: 'track', trSeq: b.seq, trId: String(tid), trKind: 'det' });
      ctx.navigate('radar_attrs');
    } }, 'Radar attributes of this track →');
    return h('div', { class: 'player-track' },
      h('div', { class: 'dim' }, m.summary, ' · click a frame to jump (the selection follows the track)'),
      h('div', { class: 'player-tr-row' }, h('span', { class: 'player-tr-label', title: m.labelled ? 'TP / FP / below the score threshold, per frame' : 'no labelled GT in this run: no status' }, m.labelled ? 'status' : 'present'), status),
      rows, link,
      m.cols.some((/** @type {any} */ c) => c.present && c.radar === null && c.lidar === null) ? h('div', { class: 'dim player-fp-note' }, badge('no points', 'neutral'), ' some frames have no point statistics (no sensor points in the frame).') : null);
  }

  function destroy() {
    unSet();
    window.removeEventListener('keydown', onKey);
    if (fpCtl) fpCtl.abort();
    if (goCtl) goCtl.abort();
    if (trCtl) trCtl.abort();
    if (tl) tl.destroy();
  }

  return { focusBar, fpBar, focus, fit, sync, userMoved, refreshFp, hintCards, trackCard, absentTrackCard, destroy };
}

function injectStyles() {
  if (document.getElementById(STYLE_ID)) return;
  document.head.append(h('style', { id: STYLE_ID }, `
.player-focus { display: inline-flex; align-items: center; gap: 6px; }
.player-focus .btn.active { border-color: var(--select); }
.player-fpbar { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 10px; }
.player-fpbar[hidden] { display: none; }
.player-fpbar-tl { flex: 1 1 260px; min-width: 200px; }
.player-fpbar-tl[hidden] { display: none; }
.player-fpbar-info { font-size: var(--fs-xs); }
.player-fpbar .btn.busy { opacity: 0.6; }
.player-fp-note { font-size: var(--fs-xs); margin-top: 4px; }
.player-fp-low { color: var(--fp); font-weight: 600; }
.player-fp-compare { margin-bottom: 6px; }
.player-track { display: flex; flex-direction: column; gap: 3px; }
.player-tr-row { display: grid; grid-template-columns: 74px minmax(0, 1fr); align-items: end; gap: 6px; }
.player-tr-label { font-size: var(--fs-xs); color: var(--text-dim); }
.player-tr-cells { display: grid; gap: 1px; height: 22px; align-items: end; }
.player-tr-cell { appearance: none; border: 0; padding: 0; margin: 0; background: var(--bg-2); height: 100%; display: flex; align-items: flex-end; cursor: pointer; min-width: 0; }
.player-tr-cell.absent { opacity: 0.35; }
.player-tr-cell.cur { outline: 2px solid var(--select); outline-offset: -1px; }
.player-tr-cell .bar { display: block; width: 100%; }
`));
}
