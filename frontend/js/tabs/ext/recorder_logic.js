// @ts-check
/**
 * Flight recorder (W22) pure logic: frame axis over the whole run, trigger colours and filters, merging tail
 * responses of a run that is still being written, hit testing on the event timeline, navigation patches.
 * No DOM access (unit tested in tests/frontend/test_recorder.js).
 */

/** Built-in triggers in display order (docs/architecture/RECORDER_PATCHES_DESIGN.md section 1). */
export const TRIGGERS = ['unsupported_birth', 'score_spike', 'sensor_disagreement', 'kept_by_boost_fp', 'ego_yaw_spike', 'track_flicker', 'fp_burst', 'custom'];

/** Short labels for the lanes. @type {Record<string, string>} */
export const TRIGGER_LABEL = {
  unsupported_birth: 'unsupported birth', score_spike: 'score spike', sensor_disagreement: 'sensor disagreement',
  kept_by_boost_fp: 'kept by boost', ego_yaw_spike: 'ego yaw spike', track_flicker: 'track flicker', fp_burst: 'FP burst', custom: 'custom',
};

const FALLBACK = ['#ff6b9a', '#ffd166', '#c58cff', '#5ad1e6', '#ff8f5c', '#3ecf8e', '#4ea1ff', '#b0b8c4'];

/**
 * Colour of a trigger (stable per id; unknown triggers hash into the palette).
 * @param {string} id @param {string[]} [colors]
 */
export function triggerColor(id, colors = FALLBACK) {
  const i = TRIGGERS.indexOf(id);
  if (i >= 0) return colors[i % colors.length];
  let h = 0;
  for (let k = 0; k < id.length; k++) h = (h * 31 + id.charCodeAt(k)) >>> 0;
  return colors[h % colors.length];
}

/**
 * Lanes: known triggers that are configured or occur, then unknown ones (sorted).
 * @param {Array<{trigger: string}>} events @param {string[]} [configured]
 * @returns {string[]}
 */
export function laneIds(events, configured = []) {
  const seen = new Set(events.map((e) => e.trigger));
  for (const c of configured) seen.add(c);
  const known = TRIGGERS.filter((t) => seen.has(t));
  const extra = [...seen].filter((t) => !TRIGGERS.includes(t)).sort();
  return [...known, ...extra];
}

/**
 * Count events per trigger.
 * @param {Array<{trigger: string}>} events
 * @returns {Record<string, number>}
 */
export function triggerCounts(events) {
  /** @type {Record<string, number>} */
  const c = {};
  for (const e of events) c[e.trigger] = (c[e.trigger] || 0) + 1;
  return c;
}

/**
 * @param {Array<{trigger: string}>} events @param {Set<string> | null} enabled null = all
 */
export function filterEvents(events, enabled) {
  if (!enabled) return events.slice();
  return events.filter((e) => enabled.has(e.trigger));
}

/** @param {string} seq @param {number} index */
export const frameKey = (seq, index) => `${seq}/${index}`;

/**
 * Frame axis: position = ordinal of the written frame over the run (sequences in order, indexes ascending).
 * @param {Array<{seq_id: string, index: number, level?: string | null}>} frames in run order
 */
export function buildAxis(frames) {
  /** @type {Map<string, number>} */
  const pos = new Map();
  /** @type {Map<string, number[]>} per sequence: sorted indexes */
  const bySeq = new Map();
  /** @type {Map<string, number>} first position of each sequence */
  const seqStart = new Map();
  /** @type {Array<{seq_id: string, start: number, end: number}>} */
  const bands = [];
  const ordered = orderFrames(frames);
  ordered.forEach((f, i) => {
    pos.set(frameKey(f.seq_id, f.index), i);
    let arr = bySeq.get(f.seq_id);
    if (!arr) {
      arr = [];
      bySeq.set(f.seq_id, arr);
      seqStart.set(f.seq_id, i);
      bands.push({ seq_id: f.seq_id, start: i, end: i });
    }
    arr.push(f.index);
    bands[bands.length - 1].end = i;
  });
  return { n: ordered.length, frames: ordered, pos, bySeq, seqStart, bands };
}

/**
 * Frames grouped by sequence (first appearance order), indexes ascending, duplicates dropped.
 * @param {Array<{seq_id: string, index: number, level?: string | null}>} frames
 */
export function orderFrames(frames) {
  /** @type {Map<string, Map<number, any>>} */
  const g = new Map();
  for (const f of frames) {
    let m = g.get(f.seq_id);
    if (!m) g.set(f.seq_id, (m = new Map()));
    if (!m.has(f.index) || (f.level && !m.get(f.index).level)) m.set(f.index, f);
  }
  const out = [];
  for (const m of g.values()) out.push(...[...m.values()].sort((a, b) => a.index - b.index));
  return out;
}

/**
 * Axis position of (seq, index): exact when written, else the nearest written frame at or after it (dropped
 * frames), else the last one of the sequence; -1 for an unknown sequence.
 * @param {ReturnType<typeof buildAxis>} axis @param {string} seq @param {number} index
 */
export function posOf(axis, seq, index) {
  const p = axis.pos.get(frameKey(seq, index));
  if (p !== undefined) return p;
  const arr = axis.bySeq.get(seq);
  if (!arr || !arr.length) return -1;
  let lo = 0, hi = arr.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (arr[mid] < index) lo = mid + 1;
    else hi = mid;
  }
  const k = Math.min(lo, arr.length - 1);
  return /** @type {number} */ (axis.seqStart.get(seq)) + k;
}

/**
 * Run-length segments of the frame level (full / background / unknown) along the axis.
 * @param {ReturnType<typeof buildAxis>} axis
 * @returns {Array<{start: number, end: number, level: string}>}
 */
export function levelRuns(axis) {
  /** @type {Array<{start: number, end: number, level: string}>} */
  const out = [];
  axis.frames.forEach((f, i) => {
    const lv = f.level || 'unknown';
    const last = out[out.length - 1];
    if (last && last.level === lv && last.end === i - 1) last.end = i;
    else out.push({ start: i, end: i, level: lv });
  });
  return out;
}

/**
 * Windows as axis spans.
 * @param {ReturnType<typeof buildAxis>} axis @param {Array<{seq_id: string, start: number, end: number}>} windows
 */
export function windowSpans(axis, windows) {
  return windows.map((w) => {
    const a = posOf(axis, w.seq_id, w.start);
    const b = posAtOrBefore(axis, w.seq_id, w.end);
    return { ...w, a, b: Math.max(a, b) };
  }).filter((s) => s.a >= 0);
}

/**
 * Axis position of the last written frame with index <= `index` in `seq` (-1 if none).
 * @param {ReturnType<typeof buildAxis>} axis @param {string} seq @param {number} index
 */
export function posAtOrBefore(axis, seq, index) {
  const arr = axis.bySeq.get(seq);
  if (!arr || !arr.length) return -1;
  let lo = 0, hi = arr.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (arr[mid] <= index) lo = mid + 1;
    else hi = mid;
  }
  return lo - 1 < 0 ? -1 : /** @type {number} */ (axis.seqStart.get(seq)) + lo - 1;
}

/**
 * Merge a /tail response into the follow state (mutates and returns what was added).
 * @param {{frames: any[], frameKeys: Set<string>, events: any[], eventIds: Set<string>, cursor: number, ecursor: number, windows: any[], state?: string | null}} st
 * @param {any} resp
 */
export function mergeTail(st, resp) {
  if (resp.reset) {
    st.frames = [];
    st.frameKeys = new Set();
    st.events = [];
    st.eventIds = new Set();
  }
  let addedFrames = 0, addedEvents = 0;
  for (const f of resp.frames || []) {
    const k = frameKey(f.seq_id, f.index);
    if (st.frameKeys.has(k)) continue;
    st.frameKeys.add(k);
    st.frames.push({ seq_id: f.seq_id, index: f.index, level: f.level ?? null });
    addedFrames++;
  }
  // levels of earlier frames can change while a window is still open (derived windows grow): refresh them
  if (Array.isArray(resp.windows)) {
    st.windows = resp.windows;
    if (resp.cursor_source !== 'frames.jsonl') {
      const spans = new Map();
      for (const w of resp.windows) {
        if (!spans.has(w.seq_id)) spans.set(w.seq_id, []);
        spans.get(w.seq_id).push([w.start, w.end]);
      }
      for (const f of st.frames) {
        if (f.level === null) continue;
        const sp = spans.get(f.seq_id) || [];
        f.level = sp.some((/** @type {number[]} */ s) => s[0] <= f.index && f.index <= s[1]) ? 'full' : 'background';
      }
    }
  }
  for (const e of resp.events || []) {
    if (st.eventIds.has(e.event_id)) continue;
    st.eventIds.add(e.event_id);
    st.events.push(e);
    addedEvents++;
  }
  st.cursor = typeof resp.frame_count === 'number' ? resp.frame_count : st.frames.length;
  st.ecursor = typeof resp.event_count === 'number' ? resp.event_count : st.events.length;
  st.state = resp.state ?? st.state ?? null;
  return { addedFrames, addedEvents };
}

/** @returns {{frames: any[], frameKeys: Set<string>, events: any[], eventIds: Set<string>, cursor: number, ecursor: number, windows: any[], state: string | null}} */
export function emptyFollow() {
  return { frames: [], frameKeys: new Set(), events: [], eventIds: new Set(), cursor: 0, ecursor: 0, windows: [], state: null };
}

/**
 * Nearest event to axis position x (lane given or any), within tol positions.
 * @param {ReturnType<typeof buildAxis>} axis @param {any[]} events @param {number} x @param {number} tol @param {string} [lane]
 */
export function nearestEvent(axis, events, x, tol, lane) {
  let best = null, bd = Infinity;
  for (const e of events) {
    if (lane && e.trigger !== lane) continue;
    const p = posOf(axis, e.seq_id, e.index);
    if (p < 0) continue;
    const d = Math.abs(p - x);
    if (d <= tol && d < bd) {
      bd = d;
      best = e;
    }
  }
  return best;
}

/**
 * Store patch that jumps to an event's frame and selects its slot (the main shell completes the detection and the
 * track from the frame) or, without a slot, its track.
 * @param {any} e
 */
export function eventPatch(e) {
  return {
    seq: e.seq_id, frame: e.index,
    selectedQuery: Number.isInteger(e.slot) ? e.slot : null,
    // with a slot the shell completes detection + track from the frame (linkFromQuery); else select the track
    selectedTrack: !Number.isInteger(e.slot) && Number.isInteger(e.track_id) ? e.track_id : null,
    selectedDet: null, selectedGt: null,
  };
}

/** @param {any} v */
export function fmtValue(v) {
  if (v === null || v === undefined) return '—';
  if (typeof v === 'number') return Number.isInteger(v) ? String(v) : Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(Math.abs(v) >= 10 ? 1 : 3);
  return String(v);
}

/**
 * Frame position under a pixel x (inverse of the timeline scale).
 * @param {number} px @param {number} x0 @param {number} width @param {number} n
 */
export function pxToPos(px, x0, width, n) {
  if (n <= 0) return -1;
  const t = (px - x0) / Math.max(1, width);
  return Math.max(0, Math.min(n - 1, Math.round(t * n - 0.5)));
}

/**
 * Pixel x of an axis position (centre of its slot).
 * @param {number} pos @param {number} x0 @param {number} width @param {number} n
 */
export function posToPx(pos, x0, width, n) {
  return x0 + ((pos + 0.5) / Math.max(1, n)) * width;
}

/**
 * Rows of the per-trigger stats table.
 * @param {any} stats
 */
export function statsRows(stats) {
  return (stats && stats.triggers ? stats.triggers : []).map((/** @type {any} */ t) => ({
    trigger: t.trigger, count: t.count, frames: t.frames, windows: t.windows, rate: t.per_1000_frames,
    value: t.value ? `${fmtValue(t.value.min)} / ${fmtValue(t.value.median)} / ${fmtValue(t.value.max)}` : '—',
    threshold: fmtValue(t.threshold), planted: t.planted || 0, configured: !!t.configured, description: t.description || '',
  }));
}

/**
 * Newest frame in the follow state (last of the last sequence), or null.
 * @param {{frames: any[]}} st
 */
export function newestFrame(st) {
  if (!st.frames.length) return null;
  const ord = orderFrames(st.frames);
  const lastSeq = st.frames[st.frames.length - 1].seq_id;
  const mine = ord.filter((f) => f.seq_id === lastSeq);
  return mine[mine.length - 1] || null;
}
