// @ts-check
/**
 * Tracking: tracks x frames timeline with births, explicit deaths, evictions (memory top-K) and ID
 * switches; end-reason statistics; selected-track detail (scores, misses, slots per frame).
 * Only for models with temporal memory (capabilities.temporal_memory); otherwise an empty state.
 */
import { h, clear, fmt, debounce } from '../core/util.js';
import { frameList } from '../core/frameIndex.js';
import { palette, slotColor } from '../core/colors.js';
import { Timeline } from '../components/Timeline.js';
import { createChart } from '../components/charts.js';
import { card, kv, empty, segmented, asyncRegion, noteBadge } from '../components/ui.js';
import { noteFor, slotKind } from '../core/profile.js';
import { tabGate } from './registry.js';
import { sectionTitle } from './_shared.js';

/** @typedef {import('./registry.js').AppContext} AppContext */

/**
 * Pure: filter and sort tracks.
 * @param {any[]} tracks
 * @param {{reason: string, minLen: number, minMatched: number, query: string, sort: string}} f
 */
export function filterTracks(tracks, f) {
  const q = f.query.trim();
  let out = tracks.filter((t) => {
    if (f.reason !== 'all' && t.end_reason !== f.reason) return false;
    if ((t.frames || []).length < f.minLen) return false;
    if (t.num_matched !== undefined && t.num_matched !== null && t.num_matched < f.minMatched) return false;
    if (q && !String(t.track_id).startsWith(q) && !String(t.gt_track_id ?? '').startsWith(q)) return false;
    return true;
  });
  const key = {
    birth: (/** @type {any} */ t) => t.birth,
    length: (/** @type {any} */ t) => -(t.frames || []).length,
    switches: (/** @type {any} */ t) => -(t.id_switch_frames || []).length,
    id: (/** @type {any} */ t) => t.track_id,
  }[f.sort] || ((/** @type {any} */ t) => t.birth);
  out = out.slice().sort((a, b) => key(a) - key(b) || a.track_id - b.track_id);
  return out;
}

/**
 * Pure: normalise the tracks route response. Backends return a plain list, or (no temporal memory)
 * an object `{unavailable: true, reason?, tracks?}`.
 * @param {any} resp
 * @returns {{tracks: any[], unavailable: boolean, reason: string | null}}
 */
export function normalizeTracks(resp) {
  if (Array.isArray(resp)) return { tracks: resp, unavailable: false, reason: null };
  if (resp && typeof resp === 'object') {
    const tracks = Array.isArray(resp.tracks) ? resp.tracks : [];
    const unavailable = !!resp.unavailable;
    return { tracks: unavailable ? [] : tracks, unavailable, reason: unavailable ? String(resp.reason || 'tracks unavailable for this run') : null };
  }
  return { tracks: [], unavailable: false, reason: null };
}

/**
 * @param {HTMLElement} root
 * @param {AppContext} ctx
 */
export function mount(root, ctx) {
  const ts = ctx.tabState('tracking');
  ts.reason = ts.reason ?? 'all';
  ts.minLen = ts.minLen ?? 2;
  ts.minMatched = ts.minMatched ?? 1;
  ts.query = ts.query ?? '';
  ts.sort = ts.sort ?? 'birth';
  /** @type {any[]} */
  let tracks = [];
  /** @type {any} */
  let manifest = null;
  /** @type {import('../core/profile.js').Profile | null} */
  let profile = null;
  /** @type {Array<() => void>} */
  let bag = [];
  const toolbar = h('div', { class: 'tab-toolbar' });
  const statsHost = h('div', { class: 'stats' });
  const tlHost = h('div', { class: 'tl-lanes-host' });
  const detail = h('div', { class: 'side-scroll' });
  const loadHost = h('div');
  const body = h('div', { class: 'tab-body trk-body' },
    h('div', { class: 'trk-main' }, statsHost, h('div', { class: 'panel trk-tl' }, tlHost)),
    h('div', { class: 'panel trk-side' }, detail));
  // loadHost sits outside `body` so the capability empty state stays visible when the body is hidden.
  root.append(h('div', { class: 'tab tracking' }, toolbar, loadHost, body));

  const tl = new Timeline(tlHost, {
    mode: 'lanes', labelWidth: 120, rowHeight: 14, ariaLabel: 'Track timeline',
    onSeek: (f) => ctx.store.set({ frame: f }),
    onPickRow: (id, f) => ctx.store.set({ frame: f, selectedTrack: id, selectedDet: null, selectedQuery: null, selectedGt: null }),
  });

  const renderToolbar = () => {
    clear(toolbar);
    const q = /** @type {HTMLInputElement} */ (h('input', { type: 'search', class: 'input', value: ts.query, placeholder: 'track / GT track id (/)', 'data-search': '1', style: 'width:170px', 'aria-label': 'Search tracks' }));
    const apply = debounce(() => { ts.query = q.value; renderTracks(); }, 200);
    q.addEventListener('input', apply);
    toolbar.append(
      h('span', { class: 'fb-label' }, 'end'),
      segmented([{ value: 'all', label: 'all' }, { value: 'explicit', label: 'explicit' }, { value: 'evicted', label: 'evicted' }, { value: 'sequence_end', label: 'sequence end' }], ts.reason, (v) => { ts.reason = v; renderToolbar(); renderTracks(); }, 'End reason'),
      h('label', { class: 'field' }, h('span', { class: 'fb-label' }, 'min frames'), h('input', { type: 'number', class: 'num', min: '1', value: String(ts.minLen), style: 'width:56px', onchange: (/** @type {Event} */ e) => { ts.minLen = Number(/** @type {HTMLInputElement} */ (e.target).value) || 1; renderTracks(); } })),
      h('label', { class: 'field', title: 'Hide short FP / duplicate tracks: minimum number of TP-matched frames' }, h('span', { class: 'fb-label' }, 'min matched'), h('input', { type: 'number', class: 'num', min: '0', value: String(ts.minMatched), style: 'width:56px', onchange: (/** @type {Event} */ e) => { ts.minMatched = Number(/** @type {HTMLInputElement} */ (e.target).value) || 0; renderTracks(); } })),
      h('span', { class: 'fb-label' }, 'sort'),
      segmented([{ value: 'birth', label: 'birth' }, { value: 'length', label: 'length' }, { value: 'switches', label: 'id switches' }, { value: 'id', label: 'id' }], ts.sort, (v) => { ts.sort = v; renderToolbar(); renderTracks(); }, 'Sort'),
      q,
      h('span', { class: 'spacer' }),
      h('span', { class: 'legend' },
        h('span', { class: 'legend-item' }, '● birth'), h('span', { class: 'legend-item c-fn' }, '▌ explicit death'),
        h('span', { class: 'legend-item c-fp' }, '✖ evicted'), h('span', { class: 'legend-item c-warn' }, '◆ id switch')),
    );
  };

  const renderStats = () => {
    clear(statsHost);
    const by = { explicit: 0, evicted: 0, sequence_end: 0 };
    let sw = 0, evLow = 0;
    const gtCount = new Map();
    for (const t of tracks) {
      if (t.end_reason in by) /** @type {any} */ (by)[t.end_reason]++;
      sw += (t.id_switch_frames || []).length;
      if (t.end_reason === 'evicted' && (t.last_num_misses ?? 0) <= 4) evLow++;
      if (t.gt_track_id !== null && t.gt_track_id !== undefined) gtCount.set(t.gt_track_id, (gtCount.get(t.gt_track_id) || 0) + 1);
    }
    const frag = Array.from(gtCount.values()).filter((c) => c > 1).length;
    const tile = (/** @type {string} */ l, /** @type {any} */ v, /** @type {string} */ title) => h('div', { class: 'stat', title }, h('div', { class: 'stat-label' }, l), h('div', { class: 'stat-value' }, String(v)));
    statsHost.append(
      tile('tracks', tracks.length, 'all tracks in this sequence (unfiltered)'),
      tile('explicit deaths', by.explicit, 'killed by the tracker (misses > tolerance)'),
      tile('evictions', by.evicted, `left the top-${profile ? profile.capabilities.memory_size : 'K'} memory selection while alive${noteFor(profile, 'tracking.eviction') ? ` (${noteFor(profile, 'tracking.eviction')?.id})` : ''}`),
      tile('evicted, misses ≤ 4', evLow, 'evictions within miss tolerance'),
      tile('sequence end', by.sequence_end, ''),
      tile('ID switches', sw, 'frames where a GT track changed its predicted track'),
      tile('fragmented GT tracks', frag, 'GT tracks matched by more than one predicted track'),
    );
  };

  const renderTracks = () => {
    const pal = palette();
    const s = ctx.store.getState();
    const list = filterTracks(tracks, { reason: ts.reason, minLen: ts.minLen, minMatched: ts.minMatched, query: ts.query, sort: ts.sort });
    tl.setFrames(frameList(manifest, s.seq));
    tl.setCursor(s.frame);
    tl.setRows(list.map((t) => {
      const fr = t.frames || [];
      const endKind = t.end_reason === 'explicit' ? 'explicit' : t.end_reason === 'evicted' ? 'evicted' : 'sequence_end';
      const matched = t.num_matched ?? null;
      const color = matched === null ? pal.accent : matched === 0 ? pal.fp : matched / Math.max(1, fr.length) > 0.5 ? pal.tp : pal.warn;
      return {
        id: t.track_id,
        label: `T${t.track_id}${t.gt_track_id !== null && t.gt_track_id !== undefined ? ' →g' + t.gt_track_id : ''}`,
        frames: fr,
        color,
        selected: s.selectedTrack === t.track_id,
        events: /** @type {import('../components/Timeline.js').TimelineEvent[]} */ ([
          { frame: t.birth ?? fr[0], kind: 'birth', color: slotColor(birthKind(t), pal), title: `birth (${birthKind(t)} slot)` },
          ...(endKind !== 'sequence_end' ? [{ frame: t.end ?? fr[fr.length - 1], kind: endKind, color: endKind === 'evicted' ? pal.fp : pal.fn, title: `${t.end_reason}${t.end_reason_source ? ' (' + t.end_reason_source + ')' : ''}` }] : []),
          ...(t.id_switch_frames || []).map((/** @type {number} */ f) => ({ frame: f, kind: 'id_switch', color: pal.warn, title: 'ID switch' })),
        ]),
      };
    }));
    if (s.selectedTrack !== null) tl.revealRow(s.selectedTrack);
  };

  const renderDetail = () => {
    bag.forEach((f) => f());
    bag = [];
    clear(detail);
    const s = ctx.store.getState();
    const t = tracks.find((x) => x.track_id === s.selectedTrack);
    if (!t) {
      detail.append(empty(s.selectedTrack !== null ? `Track ${s.selectedTrack} not found in this sequence` : 'Select a track', 'Click a lane, or select a detection anywhere.'));
      return;
    }
    const pal = palette();
    const fr = t.frames || [];
    const present = fr.includes(s.frame);
    detail.append(sectionTitle(`Track ${t.track_id}`, 'observation'), kv([
      ['frames', `${fr.length} (${t.birth} → ${t.end})`],
      ['birth slot', `${birthKind(t)}${t.slots && t.slots[0] !== undefined ? ` (slot ${t.slots[0]})` : ''}`],
      ['end', h('span', null, t.end_reason,
        t.end_reason === 'evicted' ? h('span', { class: 'dim' }, ` (left the top-${profile ? profile.capabilities.memory_size : 'K'} memory while alive) `) : null,
        t.end_reason === 'evicted' ? noteBadge(noteFor(profile, 'tracking.eviction')) : null,
        t.end_reason_source ? h('span', { class: 'dim' }, ` via ${t.end_reason_source}`) : null)],
      ['last misses', t.last_num_misses ?? '—'],
      ['GT track', t.gt_track_id ?? 'none'],
      ['matched frames', t.num_matched ?? '—'],
      ['ID switches at', (t.id_switch_frames || []).length ? h('span', null, ...(t.id_switch_frames || []).map((/** @type {number} */ f) => h('button', { class: 'link', onclick: () => ctx.store.set({ frame: f }) }, `f${f} `))) : 'none'],
      ['in current frame', present ? 'yes' : 'no'],
    ]));
    const host = h('div');
    detail.append(card('Score and misses over frames', host, { kind: 'observation' }));
    const c = createChart(host, 'line', {
      xLabels: fr.map(String),
      series: [{ name: 'score', values: t.scores || [], color: pal.accent }],
      right: t.num_misses ? [{ name: 'misses', values: t.num_misses, color: pal.fn }] : [],
      yMin: 0, yMax: 1, refLine: s.filters.scoreThr, highlightX: present ? fr.indexOf(s.frame) : undefined, points: fr.length <= 60,
      fmtRight: (/** @type {number} */ v) => v.toFixed(0),
    }, { height: 160 });
    bag.push(() => c.destroy());
    detail.append(card('Slot per frame', h('div', { class: 'chain' }, ...fr.map((/** @type {number} */ f, i) => {
      const sl = t.slots ? t.slots[i] : null;
      const k = sl !== null && sl !== undefined && profile ? slotKind(profile, sl) : null;
      return h('button', {
        class: `chain-node ${f === s.frame ? 'current' : ''} ${k === 'memory' ? 'mem' : k || ''}`,
        title: `frame ${f}, slot ${sl}, score ${fmt(t.scores ? t.scores[i] : null)}`,
        onclick: () => ctx.store.set({ frame: f, selectedTrack: t.track_id, selectedDet: null, selectedQuery: null, selectedGt: null }),
      }, `f${f}`, h('small', null, ` s${sl}`));
    })), { kind: 'observation', subtitle: 'non-memory slot at birth, memory slots afterwards' }));
  };

  /** Kind of the birth slot: backend label, else from the first slot and the profile. @param {any} t */
  const birthKind = (t) => t.birth_slot_type || (t.slots && t.slots[0] !== undefined && profile ? slotKind(profile, t.slots[0]) : 'learned');

  const region = asyncRegion(loadHost);
  /** Destroys the detail chart and empties the detail pane (the view is replaced by an empty or error box). */
  const dropDetail = () => { bag.forEach((f) => f()); bag = []; clear(detail); };
  const load = () => region.run(async (signal) => {
    try {
      return await loadView(signal);
    } catch (e) {
      if (!signal.aborted) dropDetail();   // the region shows an error box; an aborted load keeps the old view
      throw e;
    }
  });
  /** @param {AbortSignal} signal */
  const loadView = async (signal) => {
    const s = ctx.store.getState();
    if (!s.run || !s.seq) { dropDetail(); return empty('No sequence selected'); }
    const mi = await ctx.data.model(s.run, signal);
    manifest = await ctx.data.manifest(s.run, signal);
    profile = mi.profile;
    const gate = tabGate(profile, 'tracking');
    /** @param {string | null} reason */
    const unavailable = (reason) => {
      tracks = [];
      dropDetail();
      body.hidden = true;
      toolbar.hidden = true;
      return empty('Tracking is not available for this run', reason || undefined);
    };
    if (!gate.available) return unavailable(gate.reason);
    const nt = normalizeTracks(await ctx.data.tracks(s.run, s.seq, signal));
    if (nt.unavailable) return unavailable(`The backend reports no tracks: ${nt.reason}.`);
    if (signal.aborted) return null;   // superseded or unmounted while the tracks loaded: draw nothing
    body.hidden = false;
    toolbar.hidden = false;
    tracks = nt.tracks;
    renderStats();
    renderTracks();
    renderDetail();
    return null;
  };
  renderToolbar();
  load();
  const reload = debounce(load, 50);
  const unsubLoad = ctx.store.subscribe(() => reload(), (s) => [s.run, s.seq, s.filters.scoreThr, s.filters.distThr]);
  const unsubFrame = ctx.store.subscribe(() => { tl.setCursor(ctx.store.getState().frame); renderDetail(); }, (s) => [s.frame]);
  const unsubSel = ctx.store.subscribe(() => { renderTracks(); renderDetail(); }, (s) => [s.selectedTrack]);
  return {
    unmount() {
      unsubLoad();
      unsubFrame();
      unsubSel();
      reload.cancel();
      region.abort();
      bag.forEach((f) => f());
      tl.destroy();
    },
  };
}
